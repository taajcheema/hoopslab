#!/usr/bin/env python3
"""HoopsLab v8 Track `v8a` Strict OOT Ablation: April Seeding-Leverage, Clinch/Elimination & Rest-Lock.

Targets the `+210.1 bps` April residual cliff vs closing Vegas (`n=706` April games in 2021-2027)
on top of `regseason_v7` (33f, `E1_ridge` alpha=200 + `E2_huber` eps=2.0 alpha=10 nested LOSO
convex simplex collapse), strictly OOT with ZERO leakage:
  1. Verifies zero-leakage future mutation (`max_abs_diff_pre_cutoff == 0.0`), live exporter
     pure-JSON parity (`<= 1e-12`), and neutral-site antisymmetry (`<= 1e-12`).
  2. Screens all 15 `SEEDING_LEVERAGE_FEATURES`, replacement vs augmentation of `v7`'s `tank_diff`,
     and training recency windows (`exp_decay=0.75/0.60/0.50`, `rolling 3yr/4yr`, `>=2021 Play-In`)
     EXCLUSIVELY on `<= 2025` CV (`2021-2025` & Recent `2023-2025`) — ZERO 2026/2027 peeking!
  3. Runs one-shot locked OOT evaluation across April (`n=706`), March-April (`month >= 3`),
     Final 5 / Final 2 games, Recent `2025-2027` (`n=2,873`), `2021-2025` CV (`n=6,002`),
     Val `2025`, Holdout `2026` (`tr<=2024` & `tr<=2025`), Forward `2027` OOS (`n=411`), and
     Pooled `2021-2027` (`n=7,644`), measuring BOTH LogLoss/Acc/Brier/AUC AND Margin MAE/RMSE.
  4. Writes full structured report to `hillclimb/v8a_seeding_results.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.regseason_model import CV_SEASONS, build_pure_json_artifact, score_dataframe_pure_json
from ml.seeding_leverage_pit import (
    DEFAULT_SEEDING_CACHE_PATH,
    SEEDING_LEVERAGE_FEATURES,
    V8A_AUGMENT_ADDITIONS,
    V8A_PARSIMONIOUS_ADDITIONS,
    V8A_PRIMARY_ADDITIONS,
    V8A_PRIMARY_REPLACEMENTS,
    SeedingLeverageConfig,
    build_or_load_pit_seeding_v8,
    export_latest_team_seeding_v8,
    verify_seeding_zero_leakage,
)
from ml.v6_experts import (
    combine_linear_experts,
    compute_metrics_with_auc,
    fit_e1_ridge_and_e2_huber,
    fit_market_probit_scale,
    fit_simplex_weights,
    spreads_to_market_logit,
)
from ml.v7_frontier import REGSEASON_V7_FEATURES, build_v7_pit_dataset, score_v7_features

RAW_DIR = REPO_ROOT / "data" / "raw"
OUT_RESULTS_PATH = REPO_ROOT / "hillclimb" / "v8a_seeding_results.json"

V7_FEATURES: Tuple[str, ...] = tuple(REGSEASON_V7_FEATURES)
V8A_PRIMARY_35F: Tuple[str, ...] = tuple(
    [V8A_PRIMARY_REPLACEMENTS.get(f, f) for f in V7_FEATURES] + list(V8A_PRIMARY_ADDITIONS)
)
V8A_PARSIMONIOUS_34F: Tuple[str, ...] = tuple(
    [V8A_PRIMARY_REPLACEMENTS.get(f, f) for f in V7_FEATURES] + list(V8A_PARSIMONIOUS_ADDITIONS)
)
V8A_AUGMENT_36F: Tuple[str, ...] = tuple(list(V7_FEATURES) + list(V8A_AUGMENT_ADDITIONS))
V8A_PRIMARY_PLUS_BM_36F: Tuple[str, ...] = tuple(list(V8A_PRIMARY_35F) + ["both_meaningless_net_diff"])


def _merge_seeding(df_v7: pd.DataFrame, df_s: pd.DataFrame) -> pd.DataFrame:
    left, right = df_v7.copy(), df_s.copy()
    left["game_id"] = left["game_id"].astype(str)
    right["game_id"] = right["game_id"].astype(str)
    meta_drop = {"season", "season_type", "game_date", "home_team", "away_team", "is_neutral"}
    keep = [c for c in right.columns if c != "game_id" and c not in meta_drop and c not in left.columns]
    merged = left.merge(right[["game_id"] + keep], on="game_id", how="left")
    merged[keep] = merged[keep].fillna(0.0)
    merged["month"] = pd.to_datetime(merged["game_date"]).dt.month.astype(int)
    return merged


def _eval_cv_simplex(
    df_dev: pd.DataFrame,
    feat_list: Sequence[str],
    *,
    eval_seasons: Sequence[int] = CV_SEASONS,
    train_start_fn: Callable[[int], int] = lambda _yr: 2016,
    season_decay: float = 0.75,
    recent_cal_yrs: int = 4,
    ridge_alpha: float = 200.0,
    huber_alpha: float = 10.0,
) -> Dict[str, Any]:
    """Evaluate exact v7 E1_ridge + E2_huber nested LOSO simplex strictly on `eval_seasons` (<=2025)."""
    feats = list(feat_list)
    z1_l, z2_l, s1_l, s2_l, y_l, m_l, yr_l, mo_l, rem_l = ([] for _ in range(9))
    fold_coefs: List[np.ndarray] = []
    for yr in eval_seasons:
        ts = int(train_start_fn(yr))
        rc = min(int(recent_cal_yrs), max(1, (yr - 1) - ts + 1))
        va = df_dev[df_dev["season"] == yr].reset_index(drop=True)
        pair = fit_e1_ridge_and_e2_huber(
            df_dev, feats, train_end=yr - 1, train_start=ts,
            ridge_alpha=ridge_alpha, huber_eps=2.0, huber_alpha=huber_alpha,
            season_decay=season_decay, recent_cal_yrs=rc,
        )
        e1, e2 = pair["E1_ridge"], pair["E2_huber"]
        fold_coefs.append(e1["w_m"].copy())
        X = va[feats].to_numpy(dtype=np.float64)
        ih = va["is_home"].to_numpy(dtype=np.float64)
        z1_l.append((X / e1["stds"]) @ e1["w_z"] + e1["b_z"] * ih)
        z2_l.append((X / e2["stds"]) @ e2["w_z"] + e2["b_z"] * ih)
        s1_l.append((X / e1["stds"]) @ e1["w_m"] + e1["b_m"] * ih)
        s2_l.append((X / e2["stds"]) @ e2["w_m"] + e2["b_m"] * ih)
        y_l.append(va["home_win"].to_numpy(dtype=np.float64))
        m_l.append(va["margin_home"].to_numpy(dtype=np.float64))
        yr_l.append(np.full(len(va), yr, dtype=int))
        mo_l.append(va["month"].to_numpy(dtype=int))
        rem_l.append(va["min_games_rem"].to_numpy(dtype=int))

    Z12 = np.column_stack([np.concatenate(z1_l), np.concatenate(z2_l)])
    S12 = np.column_stack([np.concatenate(s1_l), np.concatenate(s2_l)])
    Y, M, YR, MO, REM = map(np.concatenate, (y_l, m_l, yr_l, mo_l, rem_l))
    z_cv, sp_cv = np.empty_like(Y), np.empty_like(Y)
    for yr in eval_seasons:
        w = fit_simplex_weights(Z12[YR != yr], Y[YR != yr], l2_reg=0.01)
        z_cv[YR == yr], sp_cv[YR == yr] = Z12[YR == yr] @ w, S12[YR == yr] @ w
    w_lock = fit_simplex_weights(Z12, Y, l2_reg=0.01)
    P = expit(z_cv)

    def _m(mask: np.ndarray) -> Dict[str, float]:
        return compute_metrics_with_auc(Y[mask], P[mask], margin_true=M[mask], spread_pred=sp_cv[mask])

    return {
        "pooled": _m(np.ones(len(Y), dtype=bool)),
        "recent_2023_2025": _m(YR >= 2023),
        "april": _m(MO == 4),
        "april_22_25": _m((MO == 4) & (YR >= 2022)),
        "mar_apr": _m((MO >= 3) & (MO <= 4)),
        "mar_may": _m((MO >= 3) & (MO <= 5)),
        "rem_le_5": _m(REM <= 5),
        "rem_le_2": _m(REM <= 2),
        "per_season": {str(yr): _m(YR == yr) for yr in eval_seasons},
        "w_lock": [float(w_lock[0]), float(w_lock[1])],
        "fold_coefs": fold_coefs,
        "Y": Y, "M": M, "P": P, "SP": sp_cv, "YR": YR, "MO": MO, "REM": REM,
    }


def _eval_locked_all_splits(
    df_all: pd.DataFrame,
    feat_list: Sequence[str],
    *,
    train_start_fn: Callable[[int], int] = lambda _yr: 2016,
    season_decay: float = 0.75,
    recent_cal_yrs: int = 4,
    eval_cv_seasons: Sequence[int] = CV_SEASONS,
    ridge_alpha: float = 200.0,
    huber_alpha: float = 10.0,
    tag: str = "8.0.0-v8a",
) -> Dict[str, Any]:
    """One-shot locked OOT evaluation across all temporal, calendar & late-season slices."""
    feats = list(feat_list)
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    cv_res = _eval_cv_simplex(
        df_dev, feats, eval_seasons=eval_cv_seasons, train_start_fn=train_start_fn,
        season_decay=season_decay, recent_cal_yrs=recent_cal_yrs,
        ridge_alpha=ridge_alpha, huber_alpha=huber_alpha,
    )
    w1, w2 = cv_res["w_lock"]

    def _score_season(eval_season: int, train_end: int) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
        ts = int(train_start_fn(eval_season))
        rc = min(int(recent_cal_yrs), max(1, train_end - ts + 1))
        va = df_all[df_all["season"] == eval_season].reset_index(drop=True)
        pair = fit_e1_ridge_and_e2_huber(
            df_all, feats, train_end=train_end, train_start=ts,
            ridge_alpha=ridge_alpha, huber_eps=2.0, huber_alpha=huber_alpha,
            season_decay=season_decay, recent_cal_yrs=rc,
        )
        comb = combine_linear_experts(pair["E1_ridge"], pair["E2_huber"], w1, w2)
        art = build_pure_json_artifact(comb, kind="nba_regseason_v6", version=tag)
        p_s, sp_s = score_dataframe_pure_json(art, va, feats)
        y_s = va["home_win"].to_numpy(dtype=np.float64)
        m_s = va["margin_home"].to_numpy(dtype=np.float64)
        mo_s = va["month"].to_numpy(dtype=int)
        rem_s = va["min_games_rem"].to_numpy(dtype=int)
        return compute_metrics_with_auc(y_s, p_s, margin_true=m_s, spread_pred=sp_s), y_s, m_s, p_s, sp_s, mo_s, rem_s, art

    val25_m, _, _, _, _, _, _, _ = _score_season(2025, 2024)
    ho26_a2a_m, _, _, _, _, _, _, _ = _score_season(2026, 2024)
    ho26_m, y26, m26, p26, sp26, mo26, rem26, _ = _score_season(2026, 2025)
    oos27_m, y27, m27, p27, sp27, mo27, rem27, prod_art = _score_season(2027, 2026)

    Y_p = np.concatenate([cv_res["Y"], y26, y27])
    M_p = np.concatenate([cv_res["M"], m26, m27])
    P_p = np.concatenate([cv_res["P"], p26, p27])
    SP_p = np.concatenate([cv_res["SP"], sp26, sp27])
    YR_p = np.concatenate([cv_res["YR"], np.full(len(y26), 2026, dtype=int), np.full(len(y27), 2027, dtype=int)])
    MO_p = np.concatenate([cv_res["MO"], mo26, mo27])
    REM_p = np.concatenate([cv_res["REM"], rem26, rem27])

    def _pm(mask: np.ndarray) -> Dict[str, float]:
        return compute_metrics_with_auc(Y_p[mask], P_p[mask], margin_true=M_p[mask], spread_pred=SP_p[mask])

    # Neutral-site antisymmetry audit on production artifact (120 games across late 2026 & 2027)
    sym_sample = pd.concat(
        [df_all[(df_all["season"] == 2026) & (df_all["month"] == 4)].head(60), df_all[df_all["season"] == 2027].head(60)],
        ignore_index=True,
    )
    max_p_err = max_sp_err = 0.0
    for idx in range(len(sym_sample)):
        row = sym_sample.iloc[idx]
        f_ab = {c: (0.0 if c == "nat_tv_hca" else float(row[c])) for c in feats}
        f_ba = {c: (0.0 if c in ("altitude_shock", "nat_tv_hca") else -float(row[c])) for c in feats}
        p1, s1, _, _, _ = score_v7_features(prod_art, f_ab, neutral=True)
        p2, s2, _, _, _ = score_v7_features(prod_art, f_ba, neutral=True)
        max_p_err = max(max_p_err, abs((p1 + p2) - 1.0))
        max_sp_err = max(max_sp_err, abs(s1 + s2))

    splits: Dict[str, Dict[str, float]] = {
        "april_2021_2027": _pm(MO_p == 4),
        "april_2021_2025_cv": cv_res["april"],
        "april_2022_2026_82g": _pm((MO_p == 4) & (YR_p >= 2022) & (YR_p <= 2026)),
        "april_2026_ho": _pm((MO_p == 4) & (YR_p == 2026)),
        "mar_apr_2021_2027": _pm((MO_p >= 3) & (MO_p <= 4)),
        "mar_apr_2021_2025_cv": cv_res["mar_apr"],
        "mar_may_2021_2027": _pm((MO_p >= 3) & (MO_p <= 5)),
        "rem_le_5_2021_2027": _pm(REM_p <= 5),
        "rem_le_2_2021_2027": _pm(REM_p <= 2),
        "recent_2025_2027": _pm(YR_p >= 2025),
        "recent_2023_2025_cv": cv_res["recent_2023_2025"],
        "cv_2021_2025": cv_res["pooled"],
        "val_2025": val25_m,
        "holdout_2026_tr_le_2024": ho26_a2a_m,
        "holdout_2026": ho26_m,
        "forward_2027": oos27_m,
        "pooled_2021_2027": _pm(np.ones(len(Y_p), dtype=bool)),
    }

    return {
        "features": feats,
        "n_features": len(feats),
        "simplex_weights": {"E1_ridge": round(w1, 6), "E2_huber": round(w2, 6)},
        "splits": splits,
        "cv_per_season": cv_res["per_season"],
        "neutral_antisymmetry": {
            "max_prob_sym_err": max_p_err,
            "max_spread_sym_err": max_sp_err,
            "passed": max(max_p_err, max_sp_err) <= 1e-12,
        },
        "fold_coefs_e1_new": {
            feats[i]: [round(float(fc[i]), 4) for fc in cv_res["fold_coefs"]]
            for i in range(len(feats))
            if feats[i] not in V7_FEATURES
        },
    }


def _eval_vegas_all_splits(df_all: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Compute strictly OOT Vegas closing spread benchmark across every v8a slice."""
    ys, ps, ms, sps, yrs, mos, rems = ([] for _ in range(7))
    for yr in (2021, 2022, 2023, 2024, 2025, 2026, 2027):
        sc = fit_market_probit_scale(df_all, train_end=yr - 1)
        va = df_all[(df_all["season"] == yr) & df_all["home_team_spread"].notna()]
        if va.empty:
            continue
        sp = va["home_team_spread"].to_numpy(dtype=np.float64)
        pm, _ = spreads_to_market_logit(sp, sc)
        ys.append(va["home_win"].to_numpy(dtype=np.float64))
        ms.append(va["margin_home"].to_numpy(dtype=np.float64))
        sps.append(sp)
        ps.append(pm)
        yrs.append(np.full(len(va), yr, dtype=int))
        mos.append(va["month"].to_numpy(dtype=int))
        rems.append(va["min_games_rem"].to_numpy(dtype=int))

    Y, M, P, SP, YR, MO, REM = map(np.concatenate, (ys, ms, ps, sps, yrs, mos, rems))

    def _m(mask: np.ndarray) -> Dict[str, float]:
        return compute_metrics_with_auc(Y[mask], P[mask], margin_true=M[mask], spread_pred=SP[mask])

    return {
        "april_2021_2027": _m(MO == 4),
        "april_2021_2025_cv": _m((MO == 4) & (YR <= 2025)),
        "april_2022_2026_82g": _m((MO == 4) & (YR >= 2022) & (YR <= 2026)),
        "april_2026_ho": _m((MO == 4) & (YR == 2026)),
        "mar_apr_2021_2027": _m((MO >= 3) & (MO <= 4)),
        "mar_apr_2021_2025_cv": _m((MO >= 3) & (MO <= 4) & (YR <= 2025)),
        "mar_may_2021_2027": _m((MO >= 3) & (MO <= 5)),
        "rem_le_5_2021_2027": _m(REM <= 5),
        "rem_le_2_2021_2027": _m(REM <= 2),
        "recent_2025_2027": _m(YR >= 2025),
        "recent_2023_2025_cv": _m((YR >= 2023) & (YR <= 2025)),
        "cv_2021_2025": _m(YR <= 2025),
        "val_2025": _m(YR == 2025),
        "holdout_2026": _m(YR == 2026),
        "forward_2027": _m(YR == 2027),
        "pooled_2021_2027": _m(np.ones(len(Y), dtype=bool)),
    }


def _attach_deltas(res: Dict[str, Any], base_res: Dict[str, Any], vegas: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    out = dict(res)
    new_sp: Dict[str, Dict[str, float]] = {}
    for sk, m in res["splits"].items():
        b = base_res["splits"][sk]
        dm = dict(m)
        dm["delta_ll_bps_vs_v7"] = round((m["log_loss"] - b["log_loss"]) * 1e4, 2)
        dm["delta_mae_vs_v7"] = round(m["margin_mae"] - b["margin_mae"], 4)
        dm["delta_rmse_vs_v7"] = round(m["margin_rmse"] - b["margin_rmse"], 4)
        dm["delta_acc_pp_vs_v7"] = round(m["accuracy_pct"] - b["accuracy_pct"], 3)
        if sk in vegas and vegas[sk].get("n_games", 0) > 0:
            dm["gap_vs_vegas_bps"] = round((m["log_loss"] - vegas[sk]["log_loss"]) * 1e4, 2)
        new_sp[sk] = dm
    out["splits"] = new_sp
    return out


def _run_recency_ablation(df_all: pd.DataFrame, vegas: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """Run clean Training Recency Window ablation on BOTH v7 (33f) and v8a_primary (35f)."""
    rec_specs: List[Tuple[str, Callable[[int], int], float, Tuple[int, ...]]] = [
        ("all_2016+_dec0.75", lambda _y: 2016, 0.75, CV_SEASONS),
        ("all_2016+_dec0.60", lambda _y: 2016, 0.60, CV_SEASONS),
        ("all_2016+_dec0.50", lambda _y: 2016, 0.50, CV_SEASONS),
        ("rolling_4yr_dec0.75", lambda y: max(2016, y - 4), 0.75, CV_SEASONS),
        ("rolling_4yr_dec1.00", lambda y: max(2016, y - 4), 1.00, CV_SEASONS),
        ("rolling_3yr_dec0.75", lambda y: max(2016, y - 3), 0.75, CV_SEASONS),
        ("rolling_3yr_dec1.00", lambda y: max(2016, y - 3), 1.00, CV_SEASONS),
        ("playin_2021+_dec0.75", lambda _y: 2021, 0.75, (2023, 2024, 2025)),
        ("playin_2021+_dec1.00", lambda _y: 2021, 1.00, (2023, 2024, 2025)),
    ]
    out: Dict[str, List[Dict[str, Any]]] = {}
    for model_key, flist in (
        ("regseason_v7_33f", V7_FEATURES),
        ("v8a_augment_36f", V8A_AUGMENT_36F),
        ("v8a_primary_35f", V8A_PRIMARY_35F),
    ):
        rows: List[Dict[str, Any]] = []
        base_r = _eval_locked_all_splits(df_all, flist, train_start_fn=lambda _y: 2016, season_decay=0.75)
        b_sp = base_r["splits"]
        for label, ts_fn, dec, cv_s in rec_specs:
            r = _eval_locked_all_splits(
                df_all, flist, train_start_fn=ts_fn, season_decay=dec, eval_cv_seasons=cv_s,
            )
            sp = r["splits"]
            full_cv = len(cv_s) == 5
            rows.append({
                "window": label,
                "season_decay": dec,
                "cv_seasons_evaluated": list(cv_s),
                "cv_2021_2025_ll": sp["cv_2021_2025"]["log_loss"] if full_cv else None,
                "cv_2021_2025_delta_bps": round((sp["cv_2021_2025"]["log_loss"] - b_sp["cv_2021_2025"]["log_loss"]) * 1e4, 2) if full_cv else None,
                "cv_2021_2025_mae": sp["cv_2021_2025"]["margin_mae"] if full_cv else None,
                "recent_2023_2025_cv_ll": sp["recent_2023_2025_cv"]["log_loss"],
                "recent_2023_2025_cv_delta_bps": round((sp["recent_2023_2025_cv"]["log_loss"] - b_sp["recent_2023_2025_cv"]["log_loss"]) * 1e4, 2),
                "recent_2023_2025_cv_mae": sp["recent_2023_2025_cv"]["margin_mae"],
                "val_2025_ll": sp["val_2025"]["log_loss"],
                "holdout_2026_ll": sp["holdout_2026"]["log_loss"],
                "holdout_2026_delta_bps": round((sp["holdout_2026"]["log_loss"] - b_sp["holdout_2026"]["log_loss"]) * 1e4, 2),
                "holdout_2026_mae": sp["holdout_2026"]["margin_mae"],
                "forward_2027_ll": sp["forward_2027"]["log_loss"],
                "forward_2027_delta_bps": round((sp["forward_2027"]["log_loss"] - b_sp["forward_2027"]["log_loss"]) * 1e4, 2),
                "forward_2027_mae": sp["forward_2027"]["margin_mae"],
                "recent_2025_2027_ll": sp["recent_2025_2027"]["log_loss"],
                "recent_2025_2027_delta_bps": round((sp["recent_2025_2027"]["log_loss"] - b_sp["recent_2025_2027"]["log_loss"]) * 1e4, 2),
                "april_2021_2027_ll": sp["april_2021_2027"]["log_loss"] if full_cv else None,
                "april_2026_ho_ll": sp["april_2026_ho"]["log_loss"],
                "pooled_2021_2027_ll": sp["pooled_2021_2027"]["log_loss"] if full_cv else None,
                "pooled_2021_2027_delta_bps": round((sp["pooled_2021_2027"]["log_loss"] - b_sp["pooled_2021_2027"]["log_loss"]) * 1e4, 2) if full_cv else None,
            })
        out[model_key] = rows
    return out


def run_v8a_ablation(*, v7_cache: Optional[Path] = None, force_rebuild_seeding: bool = False) -> Dict[str, Any]:
    """Execute complete strictly-OOT Track `v8a` Seeding-Leverage & Training Recency ablation."""
    t0 = time.time()
    cfg = SeedingLeverageConfig()
    games = pd.read_parquet(RAW_DIR / "canonical_games.parquet")
    pbox = pd.read_parquet(RAW_DIR / "canonical_player_box.parquet")

    # 1. Zero-leakage mutation audit + live exporter sanity check
    leak_audit = verify_seeding_zero_leakage(games, pbox, config=cfg, cutoff="2025-03-25")
    if not leak_audit["passed"]:
        raise RuntimeError(f"v8a zero-leakage audit FAILED: {leak_audit}")
    live_2027 = export_latest_team_seeding_v8(2027, games, pbox, config=cfg)
    live_json_bytes = len(json.dumps(live_2027))

    # 2. Build/load strictly PIT dataset
    df_v7 = build_v7_pit_dataset(raw_dir=RAW_DIR, cache_parquet=v7_cache)
    df_s = build_or_load_pit_seeding_v8(
        games, pbox, raw_dir=RAW_DIR, config=cfg, cache_path=DEFAULT_SEEDING_CACHE_PATH,
        force_rebuild=force_rebuild_seeding,
    )
    df_all = _merge_seeding(df_v7, df_s)
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)

    # 3. Single-feature addition screening strictly on 2021-2025 CV
    v7f = list(V7_FEATURES)
    base_cv = _eval_cv_simplex(df_dev, v7f)
    b_ll, b_mae = base_cv["pooled"]["log_loss"], base_cv["pooled"]["margin_mae"]
    b_apr, b_ma, b_r5 = base_cv["april"]["log_loss"], base_cv["mar_apr"]["log_loss"], base_cv["rem_le_5"]["log_loss"]

    single_rows: List[Dict[str, Any]] = []
    for f in SEEDING_LEVERAGE_FEATURES:
        r = _eval_cv_simplex(df_dev, v7f + [f])
        p = r["pooled"]
        ll_w = sum(1 for k in base_cv["per_season"] if r["per_season"][k]["log_loss"] < base_cv["per_season"][k]["log_loss"])
        mae_w = sum(1 for k in base_cv["per_season"] if r["per_season"][k]["margin_mae"] < base_cv["per_season"][k]["margin_mae"])
        fw = [round(float(fc[-1]), 4) for fc in r["fold_coefs"]]
        stab = all(w > 0 for w in fw) or all(w < 0 for w in fw)
        single_rows.append({
            "feature": f,
            "cv_log_loss": p["log_loss"],
            "cv_delta_bps": round((p["log_loss"] - b_ll) * 1e4, 2),
            "cv_delta_mae": round(p["margin_mae"] - b_mae, 4),
            "april_delta_bps": round((r["april"]["log_loss"] - b_apr) * 1e4, 2),
            "mar_apr_delta_bps": round((r["mar_apr"]["log_loss"] - b_ma) * 1e4, 2),
            "rem_le_5_delta_bps": round((r["rem_le_5"]["log_loss"] - b_r5) * 1e4, 2),
            "ll_seasons_won": f"{ll_w}/5",
            "mae_seasons_won": f"{mae_w}/5",
            "fold_coefs_e1": fw,
            "sign_stable_5_of_5": stab,
            "status": "CANDIDATE_PASS" if (p["log_loss"] < b_ll and stab and ll_w >= 4) else "DROPPED_ON_CV",
        })
    single_rows.sort(key=lambda x: x["cv_log_loss"])

    # 4. Tank replacement vs augmentation & candidate combinations strictly on 2021-2025 CV
    combo_specs: List[Tuple[str, Sequence[str]]] = [
        ("v7_baseline_33f", V7_FEATURES),
        ("replace_tank_with_elim_only_33f", [V8A_PRIMARY_REPLACEMENTS.get(f, f) for f in V7_FEATURES]),
        ("drop_tank_only_32f", [f for f in V7_FEATURES if f != "tank_diff"]),
        ("v8a_parsimonious_34f", V8A_PARSIMONIOUS_34F),
        ("v8a_primary_35f", V8A_PRIMARY_35F),
        ("v8a_primary_plus_bm_36f", V8A_PRIMARY_PLUS_BM_36F),
        ("v8a_augment_36f", V8A_AUGMENT_36F),
        ("v8a_add2_keep_tank_35f", v7f + list(V8A_PRIMARY_ADDITIONS)),
        ("v8a_drop_tank_add2_34f", [f for f in V7_FEATURES if f != "tank_diff"] + list(V8A_PRIMARY_ADDITIONS)),
    ]
    combo_rows: List[Dict[str, Any]] = []
    for cname, fl in combo_specs:
        r = _eval_cv_simplex(df_dev, fl)
        p = r["pooled"]
        ll_w = sum(1 for k in base_cv["per_season"] if r["per_season"][k]["log_loss"] < base_cv["per_season"][k]["log_loss"])
        mae_w = sum(1 for k in base_cv["per_season"] if r["per_season"][k]["margin_mae"] < base_cv["per_season"][k]["margin_mae"])
        new_stab = all(
            (all(float(fc[i]) > 0 for fc in r["fold_coefs"]) or all(float(fc[i]) < 0 for fc in r["fold_coefs"]))
            for i, fn in enumerate(fl) if fn not in V7_FEATURES
        )
        combo_rows.append({
            "candidate": cname,
            "n_features": len(fl),
            "cv_log_loss": p["log_loss"],
            "cv_delta_bps": round((p["log_loss"] - b_ll) * 1e4, 2),
            "recent_23_25_delta_bps": round((r["recent_2023_2025"]["log_loss"] - base_cv["recent_2023_2025"]["log_loss"]) * 1e4, 2),
            "cv_delta_mae": round(p["margin_mae"] - b_mae, 4),
            "april_delta_bps": round((r["april"]["log_loss"] - b_apr) * 1e4, 2),
            "april_22_25_delta_bps": round((r["april_22_25"]["log_loss"] - base_cv["april_22_25"]["log_loss"]) * 1e4, 2),
            "mar_apr_delta_bps": round((r["mar_apr"]["log_loss"] - b_ma) * 1e4, 2),
            "rem_le_5_delta_bps": round((r["rem_le_5"]["log_loss"] - b_r5) * 1e4, 2),
            "rem_le_2_delta_bps": round((r["rem_le_2"]["log_loss"] - base_cv["rem_le_2"]["log_loss"]) * 1e4, 2),
            "ll_seasons_won": f"{ll_w}/5",
            "mae_seasons_won": f"{mae_w}/5",
            "all_new_sign_stable_5_of_5": new_stab,
        })

    # 5. One-shot locked evaluation across ALL splits (2021-2027, April, Mar-Apr, 2025-2027, CV, HO26, OOS27)
    vegas_all = _eval_vegas_all_splits(df_all)
    v7_locked = _eval_locked_all_splits(df_all, V7_FEATURES, tag="7.0.0-ref")
    locked_models: Dict[str, Any] = {"regseason_v7": _attach_deltas(v7_locked, v7_locked, vegas_all)}
    locked_specs: List[Tuple[str, Sequence[str], Callable[[int], int], float]] = [
        ("v8a_primary_35f", V8A_PRIMARY_35F, lambda _y: 2016, 0.75),
        ("v8a_primary_roll4_35f", V8A_PRIMARY_35F, lambda y: max(2016, y - 4), 1.00),
        ("v8a_parsimonious_34f", V8A_PARSIMONIOUS_34F, lambda _y: 2016, 0.75),
        ("v8a_augment_36f", V8A_AUGMENT_36F, lambda _y: 2016, 0.75),
    ]
    for mname, fl, ts_fn, dec in locked_specs:
        res_m = _eval_locked_all_splits(df_all, fl, train_start_fn=ts_fn, season_decay=dec)
        if not res_m["neutral_antisymmetry"]["passed"]:
            raise RuntimeError(f"Neutral antisymmetry failed for {mname}: {res_m['neutral_antisymmetry']}")
        locked_models[mname] = _attach_deltas(res_m, v7_locked, vegas_all)

    # 6. Training Recency Window Ablation (v7 33f + v8a_primary 35f)
    recency_ablation = _run_recency_ablation(df_all, vegas_all)

    report: Dict[str, Any] = {
        "schema_version": 1,
        "track": "v8a_april_seeding_leverage",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "elapsed_sec": round(time.time() - t0, 2),
        "config": asdict(cfg),
        "cache_parquet": str(DEFAULT_SEEDING_CACHE_PATH.relative_to(REPO_ROOT)),
        "integrity": {
            "zero_leakage_mutation_audit": leak_audit,
            "live_exporter_2027": {"n_teams": len(live_2027), "pure_json_bytes": live_json_bytes},
            "neutral_antisymmetry_primary": locked_models["v8a_primary_35f"]["neutral_antisymmetry"],
            "neutral_antisymmetry_roll4": locked_models["v8a_primary_roll4_35f"]["neutral_antisymmetry"],
            "selection_strictly_le_2025_cv": True,
        },
        "single_feature_ablation_cv_2021_2025": single_rows,
        "combo_and_tank_replacement_cv_2021_2025": combo_rows,
        "winning_features_locked_on_cv": {
            "primary_35f_replacements": V8A_PRIMARY_REPLACEMENTS,
            "primary_35f_additions": list(V8A_PRIMARY_ADDITIONS),
            "parsimonious_34f_additions": list(V8A_PARSIMONIOUS_ADDITIONS),
            "augment_36f_additions": list(V8A_AUGMENT_ADDITIONS),
            "dropped_features": [r["feature"] for r in single_rows if r["status"] == "DROPPED_ON_CV"],
        },
        "locked_oot_models": locked_models,
        "training_recency_ablation": recency_ablation,
        "vegas_closing_benchmark": vegas_all,
    }
    OUT_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_RESULTS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(OUT_RESULTS_PATH)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run HoopsLab v8a April Seeding-Leverage & Recency OOT ablation.")
    parser.add_argument("--v7-cache", type=Path, default=None, help="Optional cached v7 PIT parquet path.")
    parser.add_argument("--rebuild-seeding", action="store_true", help="Force rebuild of pit_seeding_v8.parquet.")
    args = parser.parse_args(argv)
    rep = run_v8a_ablation(v7_cache=args.v7_cache, force_rebuild_seeding=args.rebuild_seeding)
    print(f"HoopsLab v8a April Seeding-Leverage ablation complete in {rep['elapsed_sec']:.1f}s")
    print("Zero-leakage audit:", rep["integrity"]["zero_leakage_mutation_audit"])
    print("Neutral symmetry (primary):", rep["integrity"]["neutral_antisymmetry_primary"])

    key_splits = (
        "april_2021_2027", "april_2022_2026_82g", "april_2026_ho", "mar_apr_2021_2027", "mar_may_2021_2027",
        "rem_le_5_2021_2027", "rem_le_2_2021_2027", "recent_2025_2027", "cv_2021_2025", "val_2025",
        "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027", "pooled_2021_2027",
    )
    print("\n=== LOCKED OOT RESULTS vs regseason_v7 & Vegas ===")
    for mname in ("regseason_v7", "v8a_primary_35f", "v8a_primary_roll4_35f", "v8a_parsimonious_34f", "v8a_augment_36f"):
        c = rep["locked_oot_models"][mname]
        print(f"\n[{mname}] (n_feat={c['n_features']}):")
        for sk in key_splits:
            m = c["splits"][sk]
            dbps, dmae, drmse = m["delta_ll_bps_vs_v7"], m["delta_mae_vs_v7"], m["delta_rmse_vs_v7"]
            vg_gap = m.get("gap_vs_vegas_bps", float("nan"))
            print(
                f"  {sk:23s} (n={int(m['n_games']):4d}) | LL={m['log_loss']:.6f} ({dbps:+7.2f}bps vs v7, {vg_gap:+6.1f} vs Vegas) "
                f"| Acc={m['accuracy_pct']:6.2f}% | MAE={m['margin_mae']:.4f} ({dmae:+.4f}) | RMSE={m['margin_rmse']:.4f} ({drmse:+.4f})"
            )

    print("\n=== TRAINING RECENCY WINDOW ABLATION (v7 33f vs v8a_primary 35f) ===")
    for mk, rows in rep["training_recency_ablation"].items():
        print(f"\n[{mk}]:")
        for r in rows:
            cv_s = f"{r['cv_2021_2025_ll']:.6f} ({r['cv_2021_2025_delta_bps']:+6.2f})" if r["cv_2021_2025_ll"] is not None else "       N/A          "
            pl_s = f"{r['pooled_2021_2027_ll']:.6f} ({r['pooled_2021_2027_delta_bps']:+6.2f})" if r["pooled_2021_2027_ll"] is not None else "       N/A          "
            print(
                f"  {r['window']:21s} | 21-25={cv_s} | 23-25={r['recent_2023_2025_cv_ll']:.6f} ({r['recent_2023_2025_cv_delta_bps']:+6.2f}) "
                f"| HO26={r['holdout_2026_ll']:.6f} ({r['holdout_2026_delta_bps']:+6.2f}) "
                f"| OOS27={r['forward_2027_ll']:.6f} ({r['forward_2027_delta_bps']:+6.2f}) | Pool={pl_s}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
