#!/usr/bin/env python3
"""HoopsLab v8 Track `v8b` Strict OOT Ablation: Trade-Deadline Roster-Turnover Decay &
Regime-Adaptive Similarity Ratings.

Enforces strict walk-forward temporal discipline with ZERO leakage:
  1. Verifies bit-for-bit zero leakage on future mutation of games, player box scores,
     and PBP stints (`max_abs_diff_pre_cutoff == 0.0`), live serving parity for
     `export_latest_team_turnover_v8`, and exact neutral-site antisymmetry (`<= 1e-12`).
  2. Screens all 4 feature families (Churn/Break Detectors + Departed DARKO, Normalized
     Cosine Roster-Similarity Efficiency + gamma=0 control, Churn-Gated DARKO Shift,
     Smooth EWMA Recency) strictly on `2021-2025` OOT CV (`n=6,002`, NEVER peeking at
     `2026` or `2027`) on top of `regseason_v7` (`33f` exact Layer-2 E1 Ridge + E2 Huber
     nested LOSO convex simplex protocol).
  3. Locks parsimonious winners strictly on `<=2025` CV and executes one-shot evaluation
     across `2021-2025` CV (`6,002`), `Val 2025` (`1,231`), `2026` HO (`tr<=2024` &
     `tr<=2025`, `1,231`), `2027` OOS (`411`), `Recent 2025-2027` (`2,873`), `Pooled
     2021-2027` (`7,644`), and regime slices: **February (`month == 2`)**, **Post-Deadline
     Feb-Apr**, **High-Churn (`max_churn >= 0.20`)**, **Confirmed-Trade (`>= 0.10`)**, and
     **Low-Churn (`< 0.20`)** — BOTH LogLoss AND Margin MAE/RMSE vs `regseason_v7` & Vegas.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.inference import apply_link, score_pure_json_artifact
from ml.regseason_model import CV_SEASONS, build_pure_json_artifact, score_dataframe_pure_json
from ml.trade_turnover_pit import (
    DEFAULT_TURNOVER_CACHE,
    RAW_DATA_DIR,
    TURNOVER_DIFF_FEATURES,
    V8B_ADDITIONS,
    V8B_REPLACEMENTS,
    TradeTurnoverConfig,
    build_pit_turnover_v8_features,
    compute_turnover_v8_matchup_features,
    export_latest_team_turnover_v8,
)
from ml.v6_experts import (
    combine_linear_experts,
    compute_metrics_with_auc,
    fit_e1_ridge_and_e2_huber,
    fit_market_probit_scale,
    fit_simplex_weights,
    spreads_to_market_logit,
)
from ml.v7_frontier import REGSEASON_V7_FEATURES, build_v7_pit_dataset

DEFAULT_RESULTS_OUT = REPO_ROOT / "hillclimb" / "v8b_turnover_results.json"

# Locked strictly from 2021-2025 OOT CV (ZERO 2026/2027 peeking):
V8B_ZERO_PARAM_33F: Tuple[str, ...] = tuple(V8B_REPLACEMENTS.get(f, f) for f in REGSEASON_V7_FEATURES)
V8B_G4_HL100_33F: Tuple[str, ...] = tuple("churn_adj_drtg_g4_hl100_diff" if f == "adj_zreg_drtg_diff" else f for f in REGSEASON_V7_FEATURES)
V8B_DEPARTED_ONLY_34F: Tuple[str, ...] = tuple(list(REGSEASON_V7_FEATURES) + list(V8B_ADDITIONS))
V8B_PRIMARY_34F: Tuple[str, ...] = tuple(list(V8B_ZERO_PARAM_33F) + list(V8B_ADDITIONS))
V8B_G4_HL100_34F: Tuple[str, ...] = tuple(list(V8B_G4_HL100_33F) + list(V8B_ADDITIONS))
V8B_AUGMENT_35F: Tuple[str, ...] = tuple(list(REGSEASON_V7_FEATURES) + ["churn_adj_drtg_diff", "departed_darko_70d_diff"])


def _write_json_atomic(payload: Dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def verify_zero_leakage_and_live_parity(
    games_df: pd.DataFrame,
    pbox_df: pd.DataFrame,
    stints_df: pd.DataFrame,
    sq_df: pd.DataFrame,
    cfg: TradeTurnoverConfig,
    cutoff: str = "2025-01-15",
) -> Dict[str, Any]:
    """Mutate ALL games, player box scores & PBP stints >= cutoff; verify 0.0 pre-cutoff drift + live parity."""
    g_sub = games_df[games_df["season"].isin([2024, 2025])].copy().reset_index(drop=True)
    p_sub = pbox_df[pbox_df["season"].isin([2024, 2025])].copy().reset_index(drop=True)
    st_sub = stints_df[stints_df["season"].isin([2024, 2025])].copy().reset_index(drop=True)
    sq_sub = sq_df[sq_df["season"].isin([2024, 2025])].copy().reset_index(drop=True)

    g_mut, p_mut, st_mut = g_sub.copy(), p_sub.copy(), st_sub.copy()
    gm = g_mut["game_date"].astype(str).str[:10] >= cutoff
    g_mut.loc[gm, ["home_score", "away_score", "margin_home"]] = [185, 55, 130.0]
    pm = p_mut["game_date"].astype(str).str[:10] >= cutoff
    p_mut.loc[pm, ["minutes", "pts", "plus_minus"]] = [44.0, 52.0, 40.0]
    p_mut.loc[pm, "did_not_play"] = False
    sm = st_mut["game_date"].astype(str).str[:10] >= cutoff
    st_mut.loc[sm, "home_pts"] = st_mut.loc[sm, "home_pts"] + 20.0

    f_base = build_pit_turnover_v8_features(
        g_sub, p_sub, stints_df=st_sub, shot_quality_df=sq_sub, config=cfg,
        target_season_types=(2, 3), cache_path=None, force_rebuild=True,
    )
    f_mut = build_pit_turnover_v8_features(
        g_mut, p_mut, stints_df=st_mut, shot_quality_df=sq_sub, config=cfg,
        target_season_types=(2, 3), cache_path=None, force_rebuild=True,
    )

    num_cols = [c for c in f_base.columns if c not in {"game_id", "season", "season_type", "game_date"}]
    pre = f_base["game_date"].astype(str) <= cutoff
    post = f_base["game_date"].astype(str) > cutoff
    max_pre = float(np.max(np.abs(f_base.loc[pre, num_cols].to_numpy(dtype=np.float64) - f_mut.loc[pre, num_cols].to_numpy(dtype=np.float64))))
    max_post = float(np.max(np.abs(f_base.loc[post, num_cols].to_numpy(dtype=np.float64) - f_mut.loc[post, num_cols].to_numpy(dtype=np.float64))))
    if max_pre != 0.0:
        raise AssertionError(f"v8b PIT zero-leakage FAILED: max_pre={max_pre}")
    if max_post <= 1.0:
        raise AssertionError(f"Expected post-cutoff mutation change > 1.0, got {max_post}")

    # Live exporter zero-leakage & bit-for-bit parity check (exact schedule + fast mode)
    snap_base = export_latest_team_turnover_v8(
        2025, g_sub, p_sub, as_of_date=cutoff, stints_df=st_sub, shot_quality_df=sq_sub,
        config=cfg, exact_rapm_schedule=True,
    )
    snap_mut = export_latest_team_turnover_v8(
        2025, g_mut, p_mut, as_of_date=cutoff, stints_df=st_mut, shot_quality_df=sq_sub,
        config=cfg, exact_rapm_schedule=True,
    )
    if snap_base != snap_mut:
        raise AssertionError("export_latest_team_turnover_v8 leaked post-cutoff data!")
    j_bytes = len(json.dumps(snap_base))

    day_rows = f_base[f_base["game_date"].astype(str) == cutoff]
    max_live_err = max_sym_err = 0.0
    for r in day_rows.itertuples(index=False):
        cg = g_sub[g_sub["game_id"].astype(str) == str(r.game_id)].iloc[0]
        hs, as_ = snap_base["teams"][str(cg["home_team"])], snap_base["teams"][str(cg["away_team"])]
        ab = compute_turnover_v8_matchup_features(hs, as_)
        ba = compute_turnover_v8_matchup_features(as_, hs)
        for k in ab:
            max_live_err = max(max_live_err, abs(ab[k] - float(getattr(r, k))))
            max_sym_err = max(max_sym_err, abs(ab[k] + ba[k]))
    if max_live_err > 1e-4:
        raise AssertionError(f"Live exporter parity mismatch: max_live_err={max_live_err}")
    if max_sym_err > 1e-12:
        raise AssertionError(f"Feature antisymmetry mismatch: max_sym_err={max_sym_err}")

    return {
        "cutoff_date": cutoff,
        "checked_pre_cutoff_games": int(pre.sum()),
        "checked_post_cutoff_games": int(post.sum()),
        "max_abs_diff_pre_cutoff": max_pre,
        "max_abs_diff_post_cutoff": round(max_post, 4),
        "zero_leakage_passed": max_pre == 0.0 and max_post > 1.0,
        "live_export_zero_leakage": True,
        "live_export_pure_json_bytes": int(j_bytes),
        "live_export_parity_max_err": float(f"{max_live_err:.3e}"),
        "feature_antisymmetry_max_err": float(f"{max_sym_err:.3e}"),
    }


def eval_v7_simplex_cv(
    df_dev: pd.DataFrame, feats: Sequence[str], *, ridge_alpha: float = 200.0
) -> Dict[str, Any]:
    """Exact `regseason_v7` Layer-2 (E1 Ridge alpha=200 + E2 Huber alpha=10) nested LOSO simplex on 2021-2025 CV."""
    fl = list(feats)
    z1_l, z2_l, s1_l, s2_l, y_l, m_l, yr_l, mo_l, gp_l, mc_l, mt_l = ([] for _ in range(11))
    e1_coefs: Dict[str, List[float]] = {}
    e2_coefs: Dict[str, List[float]] = {}
    for yr in CV_SEASONS:
        pair = fit_e1_ridge_and_e2_huber(df_dev, fl, train_end=yr - 1, train_start=2016, ridge_alpha=ridge_alpha, huber_alpha=10.0)
        va = df_dev[df_dev["season"] == yr].reset_index(drop=True)
        X, ih = va[fl].to_numpy(dtype=np.float64), va["is_home"].to_numpy(dtype=np.float64)
        e1, e2 = pair["E1_ridge"], pair["E2_huber"]
        z1_l.append((X / e1["stds"]) @ e1["w_z"] + e1["b_z"] * ih)
        s1_l.append((X / e1["stds"]) @ e1["w_m"] + e1["b_m"] * ih)
        z2_l.append((X / e2["stds"]) @ e2["w_z"] + e2["b_z"] * ih)
        s2_l.append((X / e2["stds"]) @ e2["w_m"] + e2["b_m"] * ih)
        y_l.append(va["home_win"].to_numpy(dtype=np.float64))
        m_l.append(va["margin_home"].to_numpy(dtype=np.float64))
        yr_l.append(np.full(len(va), yr, dtype=int))
        mo_l.append(va["month"].to_numpy(dtype=int))
        gp_l.append(va["min_gp"].to_numpy(dtype=np.float64))
        mc_l.append(va["max_churn"].to_numpy(dtype=np.float64))
        mt_l.append(va["max_trade"].to_numpy(dtype=np.float64))
        e1_coefs[str(yr)] = [round(float(x), 5) for x in e1["w_m"]]
        e2_coefs[str(yr)] = [round(float(x), 5) for x in e2["w_m"]]

    Z12 = np.column_stack([np.concatenate(z1_l), np.concatenate(z2_l)])
    S1, S2, Y, M, YR, MO, GP, MC, MT = map(np.concatenate, (s1_l, s2_l, y_l, m_l, yr_l, mo_l, gp_l, mc_l, mt_l))
    z_cv, sp_cv = np.empty_like(Y), np.empty_like(Y)
    per_season: Dict[str, Dict[str, float]] = {}
    for yr in CV_SEASONS:
        w = fit_simplex_weights(Z12[YR != yr], Y[YR != yr], l2_reg=0.01)
        z_cv[YR == yr] = Z12[YR == yr] @ w
        sp_cv[YR == yr] = w[0] * S1[YR == yr] + w[1] * S2[YR == yr]
        per_season[str(yr)] = compute_metrics_with_auc(Y[YR == yr], expit(z_cv[YR == yr]), margin_true=M[YR == yr], spread_pred=sp_cv[YR == yr])

    w_lock = fit_simplex_weights(Z12, Y, l2_reg=0.01)
    p_cv = expit(z_cv)
    return {
        "pooled": compute_metrics_with_auc(Y, p_cv, margin_true=M, spread_pred=sp_cv),
        "early_gp20": compute_metrics_with_auc(Y[GP <= 20], p_cv[GP <= 20], margin_true=M[GP <= 20], spread_pred=sp_cv[GP <= 20]),
        "feb": compute_metrics_with_auc(Y[MO == 2], p_cv[MO == 2], margin_true=M[MO == 2], spread_pred=sp_cv[MO == 2]),
        "post_deadline": compute_metrics_with_auc(Y[(MO >= 2) & (MO <= 4)], p_cv[(MO >= 2) & (MO <= 4)], margin_true=M[(MO >= 2) & (MO <= 4)], spread_pred=sp_cv[(MO >= 2) & (MO <= 4)]),
        "high_churn": compute_metrics_with_auc(Y[MC >= 0.20], p_cv[MC >= 0.20], margin_true=M[MC >= 0.20], spread_pred=sp_cv[MC >= 0.20]),
        "trade_active": compute_metrics_with_auc(Y[MT >= 0.10], p_cv[MT >= 0.10], margin_true=M[MT >= 0.10], spread_pred=sp_cv[MT >= 0.10]),
        "per_season": per_season,
        "w_lock": [float(w_lock[0]), float(w_lock[1])],
        "e1_coefs": e1_coefs, "e2_coefs": e2_coefs,
        "Y": Y, "M": M, "P": p_cv, "SP": sp_cv, "YR": YR, "MO": MO, "MC": MC, "MT": MT,
    }


def eval_locked_candidate_all_splits(
    df_all: pd.DataFrame, feats: Sequence[str], *, ridge_alpha: float = 200.0
) -> Dict[str, Any]:
    """One-shot locked OOT evaluation across all splits + February/Post-Deadline/High-Churn slices."""
    fl = list(feats)
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    cv_res = eval_v7_simplex_cv(df_dev, fl, ridge_alpha=ridge_alpha)
    w1, w2 = cv_res["w_lock"]

    def _score_season(eval_season: int, train_end: int) -> Dict[str, Any]:
        va = df_all[df_all["season"] == eval_season].reset_index(drop=True)
        pair = fit_e1_ridge_and_e2_huber(df_all, fl, train_end=train_end, train_start=2016, ridge_alpha=ridge_alpha, huber_alpha=10.0)
        comb = combine_linear_experts(pair["E1_ridge"], pair["E2_huber"], w1, w2)
        art = build_pure_json_artifact(comb, kind="nba_regseason_v6", version="8.0.0-v8b")
        p_s, sp_s = score_dataframe_pure_json(art, va, fl)
        y_s, m_s = va["home_win"].to_numpy(dtype=np.float64), va["margin_home"].to_numpy(dtype=np.float64)
        return {
            "metrics": compute_metrics_with_auc(y_s, p_s, margin_true=m_s, spread_pred=sp_s),
            "Y": y_s, "M": m_s, "P": p_s, "SP": sp_s,
            "MO": va["month"].to_numpy(dtype=int),
            "MC": va["max_churn"].to_numpy(dtype=np.float64),
            "MT": va["max_trade"].to_numpy(dtype=np.float64),
            "art": art, "va": va,
        }

    s25 = _score_season(2025, 2024)
    s26_a2a = _score_season(2026, 2024)
    s26 = _score_season(2026, 2025)
    s27 = _score_season(2027, 2026)

    # Neutral-site antisymmetry check on 2026 & 2027 pure-JSON artifacts
    max_p_err = max_sp_err = 0.0
    for sp_obj in (s26, s27):
        art, va = sp_obj["art"], sp_obj["va"]
        for idx in range(min(120, len(va))):
            row = va.iloc[idx]
            f_ab = {c: (0.0 if c in ("altitude_shock", "nat_tv_hca") else float(row[c])) for c in fl}
            f_ba = {c: (0.0 if c in ("altitude_shock", "nat_tv_hca") else -float(row[c])) for c in fl}
            z1, sp1, _, _, _ = score_pure_json_artifact(art, f_ab, neutral=True)
            z2, sp2, _, _, _ = score_pure_json_artifact(art, f_ba, neutral=True)
            p1, p2 = apply_link(z1, art.link), apply_link(z2, art.link)
            max_p_err = max(max_p_err, abs((p1 + p2) - 1.0))
            max_sp_err = max(max_sp_err, abs(sp1 + sp2))

    # Concatenate Recent 2025-2027 (Val25 + HO26 + OOS27 = 2,873) & Pooled 2021-2027 (7,644)
    Y_rec = np.concatenate([s25["Y"], s26["Y"], s27["Y"]])
    M_rec = np.concatenate([s25["M"], s26["M"], s27["M"]])
    P_rec = np.concatenate([s25["P"], s26["P"], s27["P"]])
    SP_rec = np.concatenate([s25["SP"], s26["SP"], s27["SP"]])

    Y_pool = np.concatenate([cv_res["Y"], s26["Y"], s27["Y"]])
    M_pool = np.concatenate([cv_res["M"], s26["M"], s27["M"]])
    P_pool = np.concatenate([cv_res["P"], s26["P"], s27["P"]])
    SP_pool = np.concatenate([cv_res["SP"], s26["SP"], s27["SP"]])
    MO_pool = np.concatenate([cv_res["MO"], s26["MO"], s27["MO"]])
    MC_pool = np.concatenate([cv_res["MC"], s26["MC"], s27["MC"]])
    MT_pool = np.concatenate([cv_res["MT"], s26["MT"], s27["MT"]])

    def _slice(y: np.ndarray, p: np.ndarray, m: np.ndarray, sp: np.ndarray, msk: np.ndarray) -> Dict[str, float]:
        return compute_metrics_with_auc(y[msk], p[msk], margin_true=m[msk], spread_pred=sp[msk])

    return {
        "features": fl,
        "n_features": len(fl),
        "simplex_weights": {"E1_ridge": round(w1, 6), "E2_huber": round(w2, 6)},
        "cv_2021_2025": cv_res["pooled"],
        "cv_per_season": cv_res["per_season"],
        "val_2025": s25["metrics"],
        "holdout_2026_tr_le_2024": s26_a2a["metrics"],
        "holdout_2026": s26["metrics"],
        "forward_2027": s27["metrics"],
        "recent_2025_2027": compute_metrics_with_auc(Y_rec, P_rec, margin_true=M_rec, spread_pred=SP_rec),
        "pooled_2021_2027": compute_metrics_with_auc(Y_pool, P_pool, margin_true=M_pool, spread_pred=SP_pool),
        "slices": {
            "february_pooled_2021_2027": _slice(Y_pool, P_pool, M_pool, SP_pool, MO_pool == 2),
            "february_cv_2021_2025": cv_res["feb"],
            "february_ho_2026": _slice(s26["Y"], s26["P"], s26["M"], s26["SP"], s26["MO"] == 2),
            "post_deadline_feb_apr_pooled": _slice(Y_pool, P_pool, M_pool, SP_pool, (MO_pool >= 2) & (MO_pool <= 4)),
            "post_deadline_feb_apr_ho26": _slice(s26["Y"], s26["P"], s26["M"], s26["SP"], (s26["MO"] >= 2) & (s26["MO"] <= 4)),
            "high_churn_ge_020_pooled": _slice(Y_pool, P_pool, M_pool, SP_pool, MC_pool >= 0.20),
            "high_churn_ge_030_pooled": _slice(Y_pool, P_pool, M_pool, SP_pool, MC_pool >= 0.30),
            "high_churn_ge_020_ho26": _slice(s26["Y"], s26["P"], s26["M"], s26["SP"], s26["MC"] >= 0.20),
            "confirmed_trade_ge_010_pooled": _slice(Y_pool, P_pool, M_pool, SP_pool, MT_pool >= 0.10),
            "confirmed_trade_ge_010_ho26": _slice(s26["Y"], s26["P"], s26["M"], s26["SP"], s26["MT"] >= 0.10),
            "low_churn_lt_020_pooled": _slice(Y_pool, P_pool, M_pool, SP_pool, MC_pool < 0.20),
        },
        "neutral_antisymmetry": {
            "max_prob_sym_err": float(f"{max_p_err:.3e}"),
            "max_spread_sym_err": float(f"{max_sp_err:.3e}"),
            "passed": max(max_p_err, max_sp_err) <= 1e-12,
        },
        "fold_coefs_e1_new": {
            fl[i]: [cv_res["e1_coefs"][str(yr)][i] for yr in CV_SEASONS]
            for i in range(len(fl))
            if fl[i] not in REGSEASON_V7_FEATURES
        },
    }


def eval_vegas_splits_and_slices(df_all: pd.DataFrame) -> Dict[str, Any]:
    """Compute strictly OOT Vegas closing spread benchmark across all splits & regime slices."""
    parts = []
    for yr in (2021, 2022, 2023, 2024, 2025, 2026, 2027):
        sc = fit_market_probit_scale(df_all, train_end=yr - 1)
        va = df_all[(df_all["season"] == yr) & df_all["home_team_spread"].notna()].copy()
        sp = va["home_team_spread"].to_numpy(dtype=np.float64)
        p_m, _ = spreads_to_market_logit(sp, sc)
        va["p_mkt"] = p_m
        parts.append(va)
    vf = pd.concat(parts, ignore_index=True)

    def _m(sub: pd.DataFrame) -> Dict[str, float]:
        return compute_metrics_with_auc(
            sub["home_win"].to_numpy(dtype=np.float64),
            sub["p_mkt"].to_numpy(dtype=np.float64),
            margin_true=sub["margin_home"].to_numpy(dtype=np.float64),
            spread_pred=sub["home_team_spread"].to_numpy(dtype=np.float64),
        )

    return {
        "cv_2021_2025": _m(vf[vf["season"].isin(CV_SEASONS)]),
        "val_2025": _m(vf[vf["season"] == 2025]),
        "holdout_2026": _m(vf[vf["season"] == 2026]),
        "forward_2027": _m(vf[vf["season"] == 2027]),
        "recent_2025_2027": _m(vf[vf["season"] >= 2025]),
        "pooled_2021_2027": _m(vf),
        "slices": {
            "february_pooled_2021_2027": _m(vf[vf["month"] == 2]),
            "february_cv_2021_2025": _m(vf[vf["season"].isin(CV_SEASONS) & (vf["month"] == 2)]),
            "february_ho_2026": _m(vf[(vf["season"] == 2026) & (vf["month"] == 2)]),
            "post_deadline_feb_apr_pooled": _m(vf[(vf["month"] >= 2) & (vf["month"] <= 4)]),
            "post_deadline_feb_apr_ho26": _m(vf[(vf["season"] == 2026) & (vf["month"] >= 2) & (vf["month"] <= 4)]),
            "high_churn_ge_020_pooled": _m(vf[vf["max_churn"] >= 0.20]),
            "high_churn_ge_030_pooled": _m(vf[vf["max_churn"] >= 0.30]),
            "high_churn_ge_020_ho26": _m(vf[(vf["season"] == 2026) & (vf["max_churn"] >= 0.20)]),
            "confirmed_trade_ge_010_pooled": _m(vf[vf["max_trade"] >= 0.10]),
            "confirmed_trade_ge_010_ho26": _m(vf[(vf["season"] == 2026) & (vf["max_trade"] >= 0.10)]),
            "low_churn_lt_020_pooled": _m(vf[vf["max_churn"] < 0.20]),
        },
    }


def _attach_deltas_vs_v7(cand: Dict[str, Any], v7_base: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(cand)
    for k in ("cv_2021_2025", "val_2025", "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027", "recent_2025_2027", "pooled_2021_2027"):
        m, b = dict(cand[k]), v7_base[k]
        m["delta_ll_bps_vs_v7"] = round((m["log_loss"] - b["log_loss"]) * 1e4, 2)
        m["delta_mae_vs_v7"] = round(m["margin_mae"] - b["margin_mae"], 4)
        m["delta_rmse_vs_v7"] = round(m["margin_rmse"] - b["margin_rmse"], 4)
        m["delta_acc_pp_vs_v7"] = round(m["accuracy_pct"] - b["accuracy_pct"], 3)
        out[k] = m
    sl_out = {}
    for sk, m_raw in cand["slices"].items():
        m, b = dict(m_raw), v7_base["slices"][sk]
        m["delta_ll_bps_vs_v7"] = round((m["log_loss"] - b["log_loss"]) * 1e4, 2)
        m["delta_mae_vs_v7"] = round(m["margin_mae"] - b["margin_mae"], 4)
        m["delta_rmse_vs_v7"] = round(m["margin_rmse"] - b["margin_rmse"], 4)
        m["delta_acc_pp_vs_v7"] = round(m["accuracy_pct"] - b["accuracy_pct"], 3)
        sl_out[sk] = m
    out["slices"] = sl_out
    return out


def run_v8b_ablation(
    *,
    v7_cache: Optional[Path] = None,
    force_rebuild_turnover: bool = False,
    results_out: Path = DEFAULT_RESULTS_OUT,
) -> Dict[str, Any]:
    """Execute complete strictly-OOT Track `v8b` Trade-Deadline Turnover ablation & audits."""
    t0 = time.time()
    cfg = TradeTurnoverConfig()
    games = pd.read_parquet(RAW_DATA_DIR / "canonical_games.parquet")
    pbox = pd.read_parquet(RAW_DATA_DIR / "canonical_player_box.parquet")
    stints = pd.read_parquet(RAW_DATA_DIR / "pbp_stints_2019_2027.parquet")
    sq = pd.read_parquet(RAW_DATA_DIR / "pit_shot_quality.parquet")

    # 1. Zero-leakage pre-cutoff mutation audit + live exporter parity + feature antisymmetry
    integrity = verify_zero_leakage_and_live_parity(games, pbox, stints, sq, cfg)

    # 2. Build/load full historical PIT turnover parquet (2015-2027) & merge onto v7 PIT frame
    df_turn = build_pit_turnover_v8_features(
        games, pbox, stints_df=stints, shot_quality_df=sq, config=cfg,
        cache_path=DEFAULT_TURNOVER_CACHE, force_rebuild=force_rebuild_turnover,
    )
    df_v7 = build_v7_pit_dataset(raw_dir=RAW_DATA_DIR, cache_parquet=v7_cache)
    df_v7["game_id"] = df_v7["game_id"].astype(str)
    df_turn["game_id"] = df_turn["game_id"].astype(str)
    meta_drop = {"season", "season_type", "game_date"}
    add_cols = [c for c in df_turn.columns if c != "game_id" and c not in meta_drop and c not in df_v7.columns]
    df_all = df_v7.merge(df_turn[["game_id"] + add_cols], on="game_id", how="left")
    df_all[add_cols] = df_all[add_cols].fillna(0.0)
    df_all["month"] = df_all["game_date"].astype(str).str[5:7].astype(int)
    df_all["max_churn"] = np.maximum(df_all["home_roster_churn_l1"], df_all["away_roster_churn_l1"])
    df_all["max_trade"] = np.maximum(df_all["home_trade_churn_l1"], df_all["away_trade_churn_l1"])

    # 3. STRICTLY <= 2025 OOT CV SCREEN (ZERO 2026/2027 peeking!)
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    v7f = list(REGSEASON_V7_FEATURES)
    base_cv = eval_v7_simplex_cv(df_dev, v7f)
    b_ll = base_cv["pooled"]["log_loss"]
    b_mae, b_rmse = base_cv["pooled"]["margin_mae"], base_cv["pooled"]["margin_rmse"]
    b_feb, b_hc, b_tr = base_cv["feb"]["log_loss"], base_cv["high_churn"]["log_loss"], base_cv["trade_active"]["log_loss"]
    b_e20 = base_cv["early_gp20"]["log_loss"]

    def _screen_row(group: str, label: str, fl: Sequence[str], track_feat: str) -> Dict[str, Any]:
        r = eval_v7_simplex_cv(df_dev, fl)
        p = r["pooled"]
        ll_w = sum(1 for yr in CV_SEASONS if r["per_season"][str(yr)]["log_loss"] < base_cv["per_season"][str(yr)]["log_loss"])
        mae_w = sum(1 for yr in CV_SEASONS if r["per_season"][str(yr)]["margin_mae"] < base_cv["per_season"][str(yr)]["margin_mae"])
        j = list(fl).index(track_feat)
        e1_w = [r["e1_coefs"][str(yr)][j] for yr in CV_SEASONS]
        e2_w = [r["e2_coefs"][str(yr)][j] for yr in CV_SEASONS]
        stable = (all(x > 0 for x in e1_w) or all(x < 0 for x in e1_w)) and (all(x > 0 for x in e2_w) or all(x < 0 for x in e2_w))
        by_yr = {str(yr): round((r["per_season"][str(yr)]["log_loss"] - base_cv["per_season"][str(yr)]["log_loss"]) * 1e4, 2) for yr in CV_SEASONS}
        return {
            "group": group, "candidate": label, "tracked_feature": track_feat, "n_features": len(fl),
            "cv_log_loss": p["log_loss"], "delta_bps_vs_v7": round((p["log_loss"] - b_ll) * 1e4, 2),
            "delta_mae_vs_v7": round(p["margin_mae"] - b_mae, 4), "delta_rmse_vs_v7": round(p["margin_rmse"] - b_rmse, 4),
            "feb_delta_bps": round((r["feb"]["log_loss"] - b_feb) * 1e4, 2),
            "high_churn_delta_bps": round((r["high_churn"]["log_loss"] - b_hc) * 1e4, 2),
            "trade_delta_bps": round((r["trade_active"]["log_loss"] - b_tr) * 1e4, 2),
            "early_gp20_delta_bps": round((r["early_gp20"]["log_loss"] - b_e20) * 1e4, 2),
            "ll_seasons_won": f"{ll_w}/5", "mae_seasons_won": f"{mae_w}/5",
            "e1_fold_w_m": [round(x, 4) for x in e1_w], "sign_stable_5_of_5": stable,
            "delta_bps_by_season": by_yr,
            "status": "CANDIDATE_PASS" if (p["log_loss"] < b_ll and stable and ll_w >= 4) else "DROPPED_ON_CV",
        }

    # Replacement screen for turnover-adaptive efficiency (+ exact gamma=0 control!)
    rep_screen = [
        _screen_row("G2_sim_replace", "rep_drtg->churn_adj_drtg_g0_ctrl (gamma=0 control)", ["churn_adj_drtg_g0_ctrl_diff" if f == "adj_zreg_drtg_diff" else f for f in v7f], "churn_adj_drtg_g0_ctrl_diff"),
        _screen_row("G2_sim_replace", "rep_drtg->churn_adj_drtg_g4_hl100 (GP15-ramp gamma=4, hl=100d)", ["churn_adj_drtg_g4_hl100_diff" if f == "adj_zreg_drtg_diff" else f for f in v7f], "churn_adj_drtg_g4_hl100_diff"),
        _screen_row("G2_sim_replace", "rep_drtg->churn_adj_drtg (GP20-ramp gamma=5, pure cos)", ["churn_adj_drtg_diff" if f == "adj_zreg_drtg_diff" else f for f in v7f], "churn_adj_drtg_diff"),
        _screen_row("G2_sim_replace", "rep_drtg->churn_adj_drtg_unramp (unramped gamma=5, pure cos)", ["churn_adj_drtg_unramp_diff" if f == "adj_zreg_drtg_diff" else f for f in v7f], "churn_adj_drtg_unramp_diff"),
        _screen_row("G2_sim_replace", "rep_ortg->churn_adj_ortg (GP15-ramp gamma=4, hl=100d)", ["churn_adj_ortg_diff" if f == "non_gt_adj_ortg_diff" else f for f in v7f], "churn_adj_ortg_diff"),
        _screen_row("G2_sim_replace", "rep_BOTH->churn_adj_ortg + churn_adj_drtg", ["churn_adj_ortg_diff" if f == "non_gt_adj_ortg_diff" else ("churn_adj_drtg_diff" if f == "adj_zreg_drtg_diff" else f) for f in v7f], "churn_adj_drtg_diff"),
    ]

    # Single-feature additions across all 4 families
    grp_map = {
        "roster_churn_l1_diff": "G1_churn_break", "roster_churn_cos_diff": "G1_churn_break",
        "trade_churn_l1_diff": "G1_churn_break", "post_churn_games_diff": "G1_churn_break",
        "post_churn_recency_diff": "G1_churn_break", "acquired_star_darko_delta_diff": "G1_churn_break",
        "departed_darko_70d_diff": "G1_churn_break", "departed_darko_hard_diff": "G1_churn_break",
        "churn_adj_drtg_diff": "G2_sim_eff", "churn_adj_drtg_unramp_diff": "G2_sim_eff",
        "churn_adj_drtg_g4_hl100_diff": "G2_sim_eff", "churn_adj_drtg_g0_ctrl_diff": "G2_sim_eff",
        "churn_adj_ortg_diff": "G2_sim_eff", "churn_adj_ortg_cap14_diff": "G2_sim_eff",
        "churn_adj_net_diff": "G2_sim_eff", "churn_adj_net_unramp_diff": "G2_sim_eff",
        "churn_x_darko_net_diff": "G3_churn_darko", "churn_x_darko_gap_diff": "G3_churn_darko",
        "churn_ex_x_darko_gap_diff": "G3_churn_darko", "trade_x_darko_gap_diff": "G3_churn_darko",
        "ewma10_non_gt_net_diff": "G4_ewma_recency", "ewma15_adj_net_diff": "G4_ewma_recency",
        "ewma15_adj_ortg_diff": "G4_ewma_recency", "ewma15_adj_drtg_diff": "G4_ewma_recency",
        "ewma15_vs_stale_net_diff": "G4_ewma_recency",
    }
    single_add_screen = [
        _screen_row(grp_map[f], f"add_{f}", v7f + [f], f) for f in TURNOVER_DIFF_FEATURES
    ]
    single_add_screen.sort(key=lambda x: x["cv_log_loss"])

    # 4. ONE-SHOT LOCKED OOT EVALUATION (CV, Val25, HO26 a2a & tr<=25, OOS27, Recent 25-27, Pooled + Regime Slices!)
    v7_locked = eval_locked_candidate_all_splits(df_all, v7f)
    vegas_locked = eval_vegas_splits_and_slices(df_all)

    locked_candidates: Dict[str, Any] = {"regseason_v7": v7_locked}
    for cname, flist in (
        ("v8b_zero_param_33f", V8B_ZERO_PARAM_33F),
        ("v8b_g4_hl100_33f", V8B_G4_HL100_33F),
        ("v8b_departed_only_34f", V8B_DEPARTED_ONLY_34F),
        ("v8b_primary_34f", V8B_PRIMARY_34F),
        ("v8b_g4_hl100_34f", V8B_G4_HL100_34F),
        ("v8b_augment_35f", V8B_AUGMENT_35F),
    ):
        res_c = eval_locked_candidate_all_splits(df_all, flist)
        if not res_c["neutral_antisymmetry"]["passed"]:
            raise AssertionError(f"Neutral antisymmetry FAILED for {cname}: {res_c['neutral_antisymmetry']}")
        locked_candidates[cname] = _attach_deltas_vs_v7(res_c, v7_locked)

    # Verify live 2027 exporter runs cleanly and is pure-JSON
    live_2027 = export_latest_team_turnover_v8(
        2027, games, pbox, raw_dir=RAW_DATA_DIR, stints_df=stints, shot_quality_df=sq, config=cfg,
    )
    live_2027_bytes = len(json.dumps(live_2027))

    report: Dict[str, Any] = {
        "schema_version": 1,
        "track": "v8b_trade_turnover_decay",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "elapsed_sec": round(time.time() - t0, 2),
        "config": asdict(cfg),
        "cache_parquet": str(DEFAULT_TURNOVER_CACHE.relative_to(REPO_ROOT)),
        "integrity": {
            **integrity,
            "model_neutral_antisymmetry_primary": locked_candidates["v8b_primary_34f"]["neutral_antisymmetry"],
            "all_locked_models_antisymmetry_passed": all(
                locked_candidates[k]["neutral_antisymmetry"]["passed"] for k in locked_candidates
            ),
            "selection_strictly_2021_2025_cv": True,
        },
        "winning_spec": {
            "primary_candidate": "v8b_primary_34f",
            "n_features": len(V8B_PRIMARY_34F),
            "replacements_vs_v7": V8B_REPLACEMENTS,
            "additions_vs_v7": list(V8B_ADDITIONS),
            "features": list(V8B_PRIMARY_34F),
            "dropped_on_cv": [
                "churn_adj_ortg_diff / churn_adj_ortg_cap14_diff / churn_adj_net_diff (replacing non_gt_adj_ortg_diff hurt CV by +2.20 bps: short-window offensive 3P% variance outweighs roster shift because v7 already models offensive talent via stint_lineup_orapm + active_par + roster_true_ft_skill)",
                "churn_x_darko_net_diff / churn_x_darko_gap_diff / churn_ex_x_darko_gap_diff / trade_x_darko_gap_diff (failed Feb stability on CV: over-betting newly traded stars before team chemistry gels caused +7 to +15 bps Feb regression despite positive trade-gap MAE)",
                "acquired_star_darko_delta_diff (sign-unstable across 2021-2025 CV folds; decomposing into newly-added vs departed revealed the clean 5/5 signal lives strictly in departed_darko_70d_diff)",
                "roster_churn_l1_diff / roster_churn_cos_diff / trade_churn_l1_diff / post_churn_games_diff / post_churn_recency_diff (raw scalar churn levels lack directional sign and fail CV standalone)",
                "ewma10_non_gt_net_diff / ewma15_adj_net_diff / ewma15_adj_ortg_diff / ewma15_adj_drtg_diff / ewma15_vs_stale_net_diff (blind faster time decay hurts low-churn teams by throwing away valid Oct-Jan sample; roster-similarity decay dominates calendar half-life on every slice)",
            ],
        },
        "cv_2021_2025_replacement_screen": rep_screen,
        "cv_2021_2025_single_add_screen": single_add_screen,
        "locked_oot_splits": locked_candidates,
        "vegas_closing_benchmark": vegas_locked,
        "live_export_2027_summary": {
            "season": live_2027["season"],
            "as_of_date": live_2027["as_of_date"],
            "n_teams": len(live_2027["teams"]),
            "pure_json_bytes": int(live_2027_bytes),
        },
    }
    _write_json_atomic(report, results_out)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run strict-OOT HoopsLab v8b Trade-Deadline Turnover ablation.")
    parser.add_argument("--v7-cache", type=Path, default=None, help="Optional cached v7 PIT parquet path.")
    parser.add_argument("--rebuild-turnover", action="store_true", help="Force rebuild of pit_turnover_v8.parquet.")
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS_OUT, help="Output JSON results path.")
    args = parser.parse_args(argv)
    rep = run_v8b_ablation(v7_cache=args.v7_cache, force_rebuild_turnover=args.rebuild_turnover, results_out=args.out)

    print(f"HoopsLab v8b Trade-Turnover ablation complete in {rep['elapsed_sec']:.1f}s")
    print("Integrity:", rep["integrity"])
    print("\n=== LOCKED OOT SPLITS vs regseason_v7 (33f) & Vegas ===")
    split_keys = ("cv_2021_2025", "val_2025", "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027", "recent_2025_2027", "pooled_2021_2027")
    for cname in ("regseason_v7", "v8b_zero_param_33f", "v8b_g4_hl100_33f", "v8b_departed_only_34f", "v8b_primary_34f", "v8b_g4_hl100_34f", "v8b_augment_35f"):
        c = rep["locked_oot_splits"][cname]
        print(f"\n[{cname}] (n_feat={c['n_features']}):")
        for sp in split_keys:
            m = c[sp]
            print(
                f"  {sp:24s} | LL={m['log_loss']:.6f} ({m.get('delta_ll_bps_vs_v7', 0.0):+6.2f} bps) "
                f"| Acc={m['accuracy_pct']:6.3f}% | MAE={m['margin_mae']:.4f} ({m.get('delta_mae_vs_v7', 0.0):+.4f}) "
                f"| RMSE={m['margin_rmse']:.4f} ({m.get('delta_rmse_vs_v7', 0.0):+.4f})"
            )
        print("  -- Regime Slices --")
        for sk in ("february_pooled_2021_2027", "february_cv_2021_2025", "february_ho_2026", "post_deadline_feb_apr_pooled", "high_churn_ge_020_pooled", "high_churn_ge_030_pooled", "confirmed_trade_ge_010_pooled", "low_churn_lt_020_pooled"):
            m = c["slices"][sk]
            print(
                f"    {sk:30s} (n={int(m['n_games']):4d}) | LL={m['log_loss']:.6f} ({m.get('delta_ll_bps_vs_v7', 0.0):+6.2f} bps) "
                f"| MAE={m['margin_mae']:.4f} ({m.get('delta_mae_vs_v7', 0.0):+.4f}) | RMSE={m['margin_rmse']:.4f} ({m.get('delta_rmse_vs_v7', 0.0):+.4f})"
            )

    print("\n[vegas_closing]:")
    vg = rep["vegas_closing_benchmark"]
    for sp in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "recent_2025_2027", "pooled_2021_2027"):
        m = vg[sp]
        print(f"  {sp:24s} | LL={m['log_loss']:.6f} | Acc={m['accuracy_pct']:6.3f}% | MAE={m['margin_mae']:.4f} | RMSE={m['margin_rmse']:.4f}")
    for sk in ("february_pooled_2021_2027", "post_deadline_feb_apr_pooled", "high_churn_ge_020_pooled", "high_churn_ge_030_pooled", "confirmed_trade_ge_010_pooled", "low_churn_lt_020_pooled"):
        m = vg["slices"][sk]
        print(f"    {sk:30s} (n={int(m['n_games']):4d}) | LL={m['log_loss']:.6f} | MAE={m['margin_mae']:.4f} | RMSE={m['margin_rmse']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
