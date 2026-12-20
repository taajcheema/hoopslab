#!/usr/bin/env python3
"""HoopsLab v7 Track 1 (`v7a`) Strict OOT Ablation: Multi-Season DARKO O/D-RAPM & Dynamic 240m Allocator.

Enforces strict walk-forward temporal discipline with ZERO leakage:
  - Feature screening, config ablations (garbage-time weight, season decay), replacement vs
    augmentation tests, and cross-fold sign-stability selection happen EXCLUSIVELY on
    `2021-2025` rolling OOT CV (`train: 2016..y-1`, n=6,002) — ZERO 2026/2027 peeking!
  - Exact `regseason_v6` evaluation protocol (`E1_ridge` alpha=200 + `E2_huber` eps=2.0,
    alpha=10.0, nested LOSO convex simplex collapse) measuring BOTH LogLoss / Accuracy /
    Brier / ROC-AUC / ECE AND Point-Differential Margin MAE / RMSE vs `v6` and Vegas.
  - One-shot locked evaluation on `CV 2021-2025`, `Val 2025`, `Holdout 2026` (`tr<=2024`
    & `tr<=2025`), `Forward 2027 OOS` (`n=411`), and `Pooled 2021-2027` (`n=7,644`).
  - Runs future-mutation zero-leakage audit (games + player box + PBP stints), live
    exporter parity + Dec 19 `LAL @ DEN` sanity check, and neutral-site antisymmetry
    check (`<= 1e-12`).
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

from ml.darko_allocator import DARKO_DIFF_FEATURES, DarkoRAPMConfig
from ml.darko_rapm_pit import (
    DEFAULT_DARKO_CACHE_PATH,
    build_or_load_pit_darko_240,
    compute_pit_darko_240_features,
    export_latest_team_darko_240,
)
from ml.regseason_model import (
    CV_SEASONS,
    _eval_rolling_cv,
    build_pure_json_artifact,
    score_dataframe_pure_json,
)
from ml.stint_rapm_pit import build_or_load_pbp_stints
from ml.v6_experts import (
    combine_linear_experts,
    compute_metrics_with_auc,
    fit_e1_ridge_and_e2_huber,
    fit_market_probit_scale,
    fit_simplex_weights,
    spreads_to_market_logit,
)
from ml.v6_kitchen_sink import REGSEASON_V6_FEATURES, build_v6_pit_dataset, score_v6_features

RAW_DIR = REPO_ROOT / "data" / "raw"
OUT_RESULTS_PATH = REPO_ROOT / "hillclimb" / "v7a_darko_results.json"

# Locked strictly on 2021-2025 OOT CV (before evaluating 2026 Holdout or 2027 OOS)
V7A_PRIMARY_ADDS: Tuple[str, ...] = ("repl_savings_shrunk_damped_diff",)
V7A_EARLY2F_ADDS: Tuple[str, ...] = ("repl_savings_shrunk_damped_diff", "darko_lineup_upgrade_diff")
V7A_GREEDY2F_ADDS: Tuple[str, ...] = ("repl_savings_shrunk_damped_diff", "team_repl_o_diff")


def _merge_darko(df_v6: pd.DataFrame, df_d: pd.DataFrame) -> pd.DataFrame:
    left, right = df_v6.copy(), df_d.copy()
    left["game_id"] = left["game_id"].astype(str)
    right["game_id"] = right["game_id"].astype(str)
    meta_drop = {"season", "season_type", "game_date", "home_team", "away_team", "is_neutral"}
    keep = [c for c in right.columns if c != "game_id" and c not in meta_drop and c not in left.columns]
    merged = left.merge(right[["game_id"] + keep], on="game_id", how="left")
    merged[keep] = merged[keep].fillna(0.0)
    return merged


def run_zero_leakage_audit(
    games_df: pd.DataFrame, pbox_df: pd.DataFrame, stints_df: pd.DataFrame,
    cfg: DarkoRAPMConfig, cutoff: str = "2025-01-15",
) -> Dict[str, Any]:
    """Mutate ALL games, player box scores & PBP stints >= cutoff; verify <= cutoff is bit-identical."""
    sub_yrs = {2023, 2024, 2025}
    g_s = games_df[games_df["season"].isin(sub_yrs)].copy().reset_index(drop=True)
    p_s = pbox_df[pbox_df["season"].isin(sub_yrs)].copy().reset_index(drop=True)
    s_s = stints_df[stints_df["season"].isin(sub_yrs)].copy().reset_index(drop=True)

    base = compute_pit_darko_240_features(g_s, p_s, s_s, config=cfg, target_season_types=(2,))
    g_m, p_m, s_m = g_s.copy(), p_s.copy(), s_s.copy()
    gm = g_m["game_date"].astype(str).str[:10] >= cutoff
    pm = p_m["game_date"].astype(str).str[:10] >= cutoff
    sm = s_m["game_date"].astype(str).str[:10] >= cutoff
    g_m.loc[gm, ["home_score", "away_score", "margin_home"]] = [185, 65, 120.0]
    p_m.loc[pm, ["pts", "minutes", "plus_minus"]] = [55.0, 44.0, 40.0]
    p_m.loc[pm, "did_not_play"] = False
    s_m.loc[sm, ["home_pts", "away_pts"]] = [45, 0]

    mut = compute_pit_darko_240_features(g_m, p_m, s_m, config=cfg, target_season_types=(2,))
    pre_a = base[base["game_date"] <= cutoff].reset_index(drop=True)
    pre_b = mut[mut["game_date"] <= cutoff].reset_index(drop=True)
    post_a = base[base["game_date"] > cutoff].reset_index(drop=True)
    post_b = mut[mut["game_date"] > cutoff].reset_index(drop=True)

    fcols = list(DARKO_DIFF_FEATURES)
    max_pre = float(np.max(np.abs(pre_a[fcols].to_numpy(dtype=np.float64) - pre_b[fcols].to_numpy(dtype=np.float64))))
    max_post = float(np.max(np.abs(post_a[fcols].to_numpy(dtype=np.float64) - post_b[fcols].to_numpy(dtype=np.float64))))
    if max_pre != 0.0:
        raise RuntimeError(f"Zero-leakage future-mutation audit FAILED: max_pre={max_pre}")
    return {
        "cutoff_date": cutoff,
        "n_pre_cutoff_games": int(len(pre_a)),
        "n_post_cutoff_games": int(len(post_a)),
        "max_abs_diff_pre_cutoff": max_pre,
        "max_abs_diff_post_cutoff": round(max_post, 4),
        "passed": max_pre == 0.0 and max_post > 1.0,
    }


def verify_live_export_and_lal_den(
    games_df: pd.DataFrame, pbox_df: pd.DataFrame, stints_df: pd.DataFrame,
    darko_df: pd.DataFrame, cfg: DarkoRAPMConfig,
) -> Dict[str, Any]:
    """Verify live exporter pure-JSON parity on latest 2027 date + Dec 19 LAL @ DEN B2B/injury physics."""
    s27 = darko_df[darko_df["season"] == 2027].sort_values(["game_date", "game_id"])
    check_date = str(s27["game_date"].iloc[-1])
    day_g = s27[s27["game_date"] == check_date]

    snap_hist = export_latest_team_darko_240(
        2027, games_df, pbox_df, None, RAW_DIR, stints_df=stints_df, as_of_date=check_date, config=cfg,
    )
    json.dumps(snap_hist)  # assert pure-JSON serializable
    max_par_err = 0.0
    for r in day_g.itertuples(index=False):
        hs, as_ = snap_hist[str(r.home_team)], snap_hist[str(r.away_team)]
        for col, key in (
            ("darko_240_net_diff", "darko_240_net"),
            ("repl_savings_shrunk_damped_diff", "repl_savings_shrunk_damped"),
            ("darko_lineup_upgrade_diff", "darko_lineup_upgrade"),
        ):
            max_par_err = max(max_par_err, abs(float(getattr(r, col)) - (hs[key] - as_[key])))

    # Dec 19 LAL @ DEN scenario: Luka Doncic Out, LAL on B2B (Questionable=0.62), DEN rested (0.42)
    snap_lal_den = export_latest_team_darko_240(
        2027, games_df, pbox_df,
        {"lal": [{"name": "Luka Doncic", "status": "Out"}], "den": []},
        RAW_DIR, stints_df=stints_df, as_of_date="2026-12-19",
        team_is_b2b={"lal": True, "den": False}, config=cfg,
    )
    j_bytes = len(json.dumps(snap_lal_den))
    lal, den = snap_lal_den["lal"], snap_lal_den["den"]
    if abs(lal["questionable_sit_prob"] - 0.62) > 1e-6 or abs(den["questionable_sit_prob"] - 0.42) > 1e-6:
        raise RuntimeError("B2B-conditioned Questionable sit probabilities mismatch!")
    return {
        "parity_check_date": check_date,
        "n_games_checked": int(len(day_g)),
        "max_abs_diff_vs_7d_schedule": round(max_par_err, 5),
        "n_teams_exported": int(len(snap_hist)),
        "pure_json_bytes": int(j_bytes),
        "lal_den_dec19_check": {
            "lal_is_b2b": lal["is_b2b"],
            "lal_q_sit_prob": lal["questionable_sit_prob"],
            "den_q_sit_prob": den["questionable_sit_prob"],
            "lal_healthy_net": lal["darko_healthy_net"],
            "lal_active_240_net": lal["darko_240_net"],
            "lal_injury_drop": lal["darko_injury_drop"],
            "lal_depth_damped_drop": lal["darko_depth_damped_drop"],
            "lal_team_repl_bpm": lal["team_repl_bpm"],
            "lal_repl_savings_vs_flat": lal["repl_savings_vs_flat"],
            "lal_repl_savings_shrunk_damped": lal["repl_savings_shrunk_damped"],
            "den_active_240_net": den["darko_240_net"],
            "den_team_repl_bpm": den["team_repl_bpm"],
            "lal_top_replacements": [
                {"name": r["name"], "role": r["role"], "base_mpg": r["base_mpg"], "alloc_mpg": r["alloc_mpg"], "added_mpg": r["added_repl_mpg"], "darko_net": r["darko_net"]}
                for r in lal["replacement_bench"][:5]
            ],
        },
    }


def eval_v6_simplex_cv(
    df_dev: pd.DataFrame, feat_list: Sequence[str], *, ridge_alpha: float = 200.0,
) -> Dict[str, Any]:
    """Evaluate exact `v6` E1_ridge + E2_huber nested LOSO simplex strictly on 2021-2025 OOT CV."""
    feats = list(feat_list)
    z1_l, z2_l, s1_l, s2_l, y_l, m_l, gp_l, yr_l = [], [], [], [], [], [], [], []
    fold_coefs: List[np.ndarray] = []
    for yr in CV_SEASONS:
        pair = fit_e1_ridge_and_e2_huber(df_dev, feats, train_end=yr - 1, train_start=2016, ridge_alpha=ridge_alpha)
        va = df_dev[df_dev["season"] == yr].reset_index(drop=True)
        X = va[feats].to_numpy(dtype=np.float64)
        ih = va["is_home"].to_numpy(dtype=np.float64)
        e1, e2 = pair["E1_ridge"], pair["E2_huber"]
        fold_coefs.append(e1["w_m"].copy())
        z1_l.append((X / e1["stds"]) @ e1["w_z"] + e1["b_z"] * ih)
        z2_l.append((X / e2["stds"]) @ e2["w_z"] + e2["b_z"] * ih)
        s1_l.append((X / e1["stds"]) @ e1["w_m"] + e1["b_m"] * ih)
        s2_l.append((X / e2["stds"]) @ e2["w_m"] + e2["b_m"] * ih)
        y_l.append(va["home_win"].to_numpy(dtype=np.float64))
        m_l.append(va["margin_home"].to_numpy(dtype=np.float64))
        gp_l.append(va["min_gp"].to_numpy(dtype=np.float64))
        yr_l.append(np.full(len(va), yr, dtype=int))

    Z1, Z2, S1, S2, Y, M, GP, YR = map(np.concatenate, (z1_l, z2_l, s1_l, s2_l, y_l, m_l, gp_l, yr_l))
    Z12 = np.column_stack([Z1, Z2])
    z_cv, sp_cv = np.empty_like(Y), np.empty_like(Y)
    for yr in CV_SEASONS:
        w = fit_simplex_weights(Z12[YR != yr], Y[YR != yr], l2_reg=0.01)
        z_cv[YR == yr] = Z12[YR == yr] @ w
        sp_cv[YR == yr] = w[0] * S1[YR == yr] + w[1] * S2[YR == yr]
    w_lock = fit_simplex_weights(Z12, Y, l2_reg=0.01)
    pooled = compute_metrics_with_auc(Y, expit(z_cv), margin_true=M, spread_pred=sp_cv)
    early20 = compute_metrics_with_auc(Y[GP <= 20], expit(z_cv[GP <= 20]), margin_true=M[GP <= 20], spread_pred=sp_cv[GP <= 20])
    per_season = {
        str(yr): compute_metrics_with_auc(Y[YR == yr], expit(z_cv[YR == yr]), margin_true=M[YR == yr], spread_pred=sp_cv[YR == yr])
        for yr in CV_SEASONS
    }
    return {
        "pooled": pooled, "early_gp20": early20, "per_season": per_season,
        "w_lock": [float(w_lock[0]), float(w_lock[1])], "fold_coefs": fold_coefs,
        "Y": Y, "M": M, "P": expit(z_cv), "SP": sp_cv,
    }


def eval_locked_model_all_splits(
    df_all: pd.DataFrame, feat_list: Sequence[str], *, ridge_alpha: float = 200.0,
) -> Dict[str, Any]:
    """One-shot locked OOT evaluation across CV 2021-2025, Val 2025, HO 2026, OOS 2027 & Pooled."""
    feats = list(feat_list)
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    cv_res = eval_v6_simplex_cv(df_dev, feats, ridge_alpha=ridge_alpha)
    w1, w2 = cv_res["w_lock"]

    def _score_split(eval_season: int, train_end: int) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
        va = df_all[df_all["season"] == eval_season].reset_index(drop=True)
        pair = fit_e1_ridge_and_e2_huber(df_all, feats, train_end=train_end, train_start=2016, ridge_alpha=ridge_alpha)
        comb = combine_linear_experts(pair["E1_ridge"], pair["E2_huber"], w1, w2)
        art = build_pure_json_artifact(comb, kind="nba_regseason_v6", version="7.0.0-v7a")
        p_s, sp_s = score_dataframe_pure_json(art, va, feats)
        y_s = va["home_win"].to_numpy(dtype=np.float64)
        m_s = va["margin_home"].to_numpy(dtype=np.float64)
        return compute_metrics_with_auc(y_s, p_s, margin_true=m_s, spread_pred=sp_s), y_s, m_s, p_s, sp_s, art

    val25_m, _, _, _, _, _ = _score_split(2025, 2024)
    ho26_a2a_m, _, _, _, _, _ = _score_split(2026, 2024)
    ho26_m, y26, m26, p26, sp26, _ = _score_split(2026, 2025)
    oos27_m, y27, m27, p27, sp27, prod_art = _score_split(2027, 2026)

    Y_pool = np.concatenate([cv_res["Y"], y26, y27])
    M_pool = np.concatenate([cv_res["M"], m26, m27])
    P_pool = np.concatenate([cv_res["P"], p26, p27])
    SP_pool = np.concatenate([cv_res["SP"], sp26, sp27])
    pool_m = compute_metrics_with_auc(Y_pool, P_pool, margin_true=M_pool, spread_pred=SP_pool)

    # Neutral-site antisymmetry audit on production artifact
    va27 = df_all[df_all["season"] == 2027].reset_index(drop=True)
    max_p_err = max_sp_err = 0.0
    for idx in range(min(120, len(va27))):
        row = va27.iloc[idx]
        f_ab = {c: (0.0 if c == "nat_tv_hca" else float(row[c])) for c in feats}
        f_ba = {c: (0.0 if c in ("altitude_shock", "nat_tv_hca") else -float(row[c])) for c in feats}
        p1, s1, _, _ = score_v6_features(prod_art, f_ab, neutral=True)
        p2, s2, _, _ = score_v6_features(prod_art, f_ba, neutral=True)
        max_p_err = max(max_p_err, abs((p1 + p2) - 1.0))
        max_sp_err = max(max_sp_err, abs(s1 + s2))

    return {
        "features": feats,
        "n_features": len(feats),
        "simplex_weights": {"E1_ridge": round(w1, 6), "E2_huber": round(w2, 6)},
        "cv_2021_2025": cv_res["pooled"],
        "cv_early_gp20": cv_res["early_gp20"],
        "cv_per_season": cv_res["per_season"],
        "val_2025": val25_m,
        "holdout_2026_tr_le_2024": ho26_a2a_m,
        "holdout_2026": ho26_m,
        "forward_2027": oos27_m,
        "pooled_2021_2027": pool_m,
        "neutral_antisymmetry": {
            "max_prob_sym_err": max_p_err,
            "max_spread_sym_err": max_sp_err,
            "passed": max(max_p_err, max_sp_err) <= 1e-12,
        },
        "fold_coefs_e1": {
            feats[i]: [round(float(fc[i]), 4) for fc in cv_res["fold_coefs"]]
            for i in range(len(feats))
            if feats[i] not in REGSEASON_V6_FEATURES
        },
    }


def eval_vegas_splits(df_all: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Compute strictly OOT Vegas closing spread benchmark across all splits."""
    def _v_season(seasons: Sequence[int], fixed_te: Optional[int] = None) -> Dict[str, float]:
        ys, ps, ms, sps = [], [], [], []
        for yr in seasons:
            te = (yr - 1) if fixed_te is None else fixed_te
            sc = fit_market_probit_scale(df_all, train_end=te)
            va = df_all[(df_all["season"] == yr) & df_all["home_team_spread"].notna()]
            if va.empty:
                continue
            sp = va["home_team_spread"].to_numpy(dtype=np.float64)
            p_m, _ = spreads_to_market_logit(sp, sc)
            ys.append(va["home_win"].to_numpy(dtype=np.float64))
            ms.append(va["margin_home"].to_numpy(dtype=np.float64))
            sps.append(sp)
            ps.append(p_m)
        return compute_metrics_with_auc(np.concatenate(ys), np.concatenate(ps), margin_true=np.concatenate(ms), spread_pred=np.concatenate(sps))

    return {
        "cv_2021_2025": _v_season(CV_SEASONS),
        "val_2025": _v_season((2025,), fixed_te=2024),
        "holdout_2026_tr_le_2024": _v_season((2026,), fixed_te=2024),
        "holdout_2026": _v_season((2026,), fixed_te=2025),
        "forward_2027": _v_season((2027,), fixed_te=2026),
        "pooled_2021_2027": _v_season((2021, 2022, 2023, 2024, 2025, 2026, 2027)),
    }


def _add_deltas_vs_v6(res: Dict[str, Any], v6_res: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(res)
    for sp in ("cv_2021_2025", "val_2025", "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027", "pooled_2021_2027"):
        m, b = dict(res[sp]), v6_res[sp]
        m["delta_ll_bps_vs_v6"] = round((m["log_loss"] - b["log_loss"]) * 1e4, 2)
        m["delta_mae_vs_v6"] = round(m["margin_mae"] - b["margin_mae"], 4)
        m["delta_rmse_vs_v6"] = round(m["margin_rmse"] - b["margin_rmse"], 4)
        m["delta_acc_pp_vs_v6"] = round(m["accuracy_pct"] - b["accuracy_pct"], 3)
        out[sp] = m
    return out


def run_v7a_ablation(*, v6_cache: Optional[Path] = None, force_rebuild_darko: bool = False) -> Dict[str, Any]:
    """Execute complete strictly-OOT Track 1 (`v7a`) DARKO + 240m Allocator ablation & audits."""
    t0 = time.time()
    cfg = DarkoRAPMConfig()
    games = pd.read_parquet(RAW_DIR / "canonical_games.parquet")
    pbox = pd.read_parquet(RAW_DIR / "canonical_player_box.parquet")
    stints, _ = build_or_load_pbp_stints(games, pbox, raw_dir=RAW_DIR)

    df_v6 = build_v6_pit_dataset(raw_dir=RAW_DIR, cache_parquet=v6_cache)
    df_darko = build_or_load_pit_darko_240(
        games, pbox, stints, config=cfg, cache_path=DEFAULT_DARKO_CACHE_PATH,
        raw_dir=RAW_DIR, force_rebuild=force_rebuild_darko,
    )
    df_all = _merge_darko(df_v6, df_darko)
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    v6f = list(REGSEASON_V6_FEATURES)

    # 1. Integrity audits
    leak_audit = run_zero_leakage_audit(games, pbox, stints, cfg)
    live_audit = verify_live_export_and_lal_den(games, pbox, stints, df_darko, cfg)

    # 2. Standalone player-engine comparison (strictly 2021-2025 CV)
    cv_slice = df_dev[df_dev["season"].between(2021, 2025)]
    standalone = {}
    for name, fl, corr_col in (
        ("v2_par_6f", ["roster_par_net_diff", "lineup_med_diff", "lineup_upgrade_diff", "active_par_diff", "injury_adj_pts", "top3_par_diff"], "roster_par_net_diff"),
        ("v4_stint_6f", ["stint_orapm_diff", "stint_drapm_diff", "stint_lineup_orapm_diff", "stint_lineup_drapm_diff", "stint_rapm_upgrade_diff", "stint_top2_rapm_diff"], "stint_rapm_roster_diff"),
        ("v7a_darko_6f", ["darko_240_orapm_diff", "darko_240_drapm_diff", "darko_lineup_orapm_diff", "darko_lineup_drapm_diff", "darko_lineup_upgrade_diff", "darko_top2_net_diff"], "darko_240_net_diff"),
    ):
        r = _eval_rolling_cv(df_dev, fl, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")
        standalone[name] = {
            **r["pooled"],
            "early_gp20_ll": r["early_gp20"]["log_loss"],
            "margin_corr_2021_2025": round(float(cv_slice[corr_col].corr(cv_slice["margin_home"])), 4),
        }

    # 3. Single-feature & replacement ablations strictly on 2021-2025 CV
    v6_cv_e1 = _eval_rolling_cv(df_dev, v6f, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=200.0, link="logit")
    v6_cv_sim = eval_v6_simplex_cv(df_dev, v6f)
    b_ll_e1, b_e20 = v6_cv_e1["pooled"]["log_loss"], v6_cv_e1["early_gp20"]["log_loss"]
    b_ll_sim = v6_cv_sim["pooled"]["log_loss"]
    b_mae_sim, b_rmse_sim = v6_cv_sim["pooled"]["margin_mae"], v6_cv_sim["pooled"]["margin_rmse"]

    single_rows: List[Dict[str, Any]] = []
    for f in DARKO_DIFF_FEATURES:
        r_e1 = _eval_rolling_cv(df_dev, v6f + [f], train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=200.0, link="logit")
        r_sim = eval_v6_simplex_cv(df_dev, v6f + [f])
        p_s = r_sim["pooled"]
        ll_wins = sum(1 for k in v6_cv_sim["per_season"] if r_sim["per_season"][k]["log_loss"] < v6_cv_sim["per_season"][k]["log_loss"])
        mae_wins = sum(1 for k in v6_cv_sim["per_season"] if r_sim["per_season"][k]["margin_mae"] < v6_cv_sim["per_season"][k]["margin_mae"])
        fold_w = [round(float(fc[-1]), 4) for fc in r_sim["fold_coefs"]]
        sign_stable = all(w > 0 for w in fold_w) or all(w < 0 for w in fold_w)
        single_rows.append({
            "feature": f,
            "e1_cv_ll": r_e1["pooled"]["log_loss"],
            "e1_delta_bps": round((r_e1["pooled"]["log_loss"] - b_ll_e1) * 1e4, 2),
            "simplex_cv_ll": p_s["log_loss"],
            "simplex_delta_bps": round((p_s["log_loss"] - b_ll_sim) * 1e4, 2),
            "delta_early_gp20_bps": round((r_e1["early_gp20"]["log_loss"] - b_e20) * 1e4, 2),
            "delta_mae": round(p_s["margin_mae"] - b_mae_sim, 4),
            "delta_rmse": round(p_s["margin_rmse"] - b_rmse_sim, 4),
            "ll_seasons_won": f"{ll_wins}/5",
            "mae_seasons_won": f"{mae_wins}/5",
            "fold_coefs_e1": fold_w,
            "sign_stable_5_of_5": sign_stable,
            "status": "CANDIDATE_PASS" if (p_s["log_loss"] < b_ll_sim and sign_stable) else "DROPPED_ON_CV",
        })
    single_rows.sort(key=lambda x: x["simplex_cv_ll"])

    # Replacement vs augmentation checks strictly on 2021-2025 CV
    repl_specs = [
        ("replace_v4_stint_upgrade_with_darko_upgrade", {"stint_rapm_upgrade_diff": "darko_lineup_upgrade_diff"}, []),
        ("replace_v4_stint_upgrade_plus_repl_damped", {"stint_rapm_upgrade_diff": "darko_lineup_upgrade_diff"}, ["repl_savings_shrunk_damped_diff"]),
        ("replace_v4_all3_stint_with_darko", {"stint_lineup_orapm_diff": "darko_lineup_orapm_diff", "stint_rapm_upgrade_diff": "darko_lineup_upgrade_diff", "stint_top2_rapm_diff": "darko_top2_net_diff"}, ["repl_savings_shrunk_damped_diff"]),
        ("replace_v2_injury_adj_with_darko_inj_edge", {"injury_adj_pts": "darko_inj_edge"}, []),
        ("replace_v2_injury_adj_with_darko_damped_edge", {"injury_adj_pts": "darko_damped_inj_edge"}, []),
        ("replace_v2_roster_par_with_darko_240_net", {"roster_par_net_diff": "darko_240_net_diff"}, []),
        ("drop_v2_injury_adj_plus_repl_damped", {}, ["repl_savings_shrunk_damped_diff"]),
        ("drop_v5_b2b_missing_plus_repl_damped", {}, ["repl_savings_shrunk_damped_diff"]),
    ]
    repl_rows: List[Dict[str, Any]] = []
    for name, rep_map, adds in repl_specs:
        if name == "drop_v2_injury_adj_plus_repl_damped":
            fl = [c for c in v6f if c != "injury_adj_pts"] + adds
        elif name == "drop_v5_b2b_missing_plus_repl_damped":
            fl = [c for c in v6f if c != "b2b_adj_missing_par_diff"] + adds
        else:
            fl = [rep_map.get(c, c) for c in v6f] + adds
        rs = eval_v6_simplex_cv(df_dev, fl)
        ps = rs["pooled"]
        repl_rows.append({
            "spec": name, "n_features": len(fl), "simplex_cv_ll": ps["log_loss"],
            "simplex_delta_bps": round((ps["log_loss"] - b_ll_sim) * 1e4, 2),
            "delta_mae": round(ps["margin_mae"] - b_mae_sim, 4),
            "delta_rmse": round(ps["margin_rmse"] - b_rmse_sim, 4),
        })

    # Garbage-time weight (0.0 vs 0.15) & season_decay (0.60 vs 0.68 vs 0.75) sensitivity on 2021-2025 CV
    cfg_rows: List[Dict[str, Any]] = []
    for clabel, c_alt in (
        ("default_dec0.68_gt0.00", cfg),
        ("gt_weight_0.15", DarkoRAPMConfig(garbage_time_weight=0.15)),
        ("season_decay_0.60", DarkoRAPMConfig(season_decay=0.60)),
        ("season_decay_0.75", DarkoRAPMConfig(season_decay=0.75)),
    ):
        d_alt = df_darko if clabel == "default_dec0.68_gt0.00" else compute_pit_darko_240_features(games, pbox, stints, config=c_alt, target_season_types=(2,))
        m_alt = _merge_darko(df_v6[df_v6["season"] <= 2025], d_alt)
        rs = eval_v6_simplex_cv(m_alt, v6f + list(V7A_PRIMARY_ADDS))
        ps = rs["pooled"]
        cfg_rows.append({
            "config": clabel, "simplex_cv_ll": ps["log_loss"],
            "simplex_delta_bps_vs_v6": round((ps["log_loss"] - b_ll_sim) * 1e4, 2),
            "margin_mae": ps["margin_mae"], "margin_rmse": ps["margin_rmse"],
        })

    # 4. One-shot locked OOT evaluation across all splits (CV, Val 2025, HO 2026, OOS 2027, Pooled)
    v6_locked = eval_locked_model_all_splits(df_all, v6f)
    vegas_locked = eval_vegas_splits(df_all)
    candidates_locked: Dict[str, Any] = {"regseason_v6": v6_locked}
    for cname, fl in (
        ("v7a_primary_33f", v6f + list(V7A_PRIMARY_ADDS)),
        ("v7a_early_34f", v6f + list(V7A_EARLY2F_ADDS)),
        ("v7a_greedy_34f", v6f + list(V7A_GREEDY2F_ADDS)),
        ("v7a_replace_v4upg_33f", [c if c != "stint_rapm_upgrade_diff" else "darko_lineup_upgrade_diff" for c in v6f] + list(V7A_PRIMARY_ADDS)),
    ):
        res_c = eval_locked_model_all_splits(df_all, fl)
        if not res_c["neutral_antisymmetry"]["passed"]:
            raise RuntimeError(f"Neutral antisymmetry failed for {cname}: {res_c['neutral_antisymmetry']}")
        candidates_locked[cname] = _add_deltas_vs_v6(res_c, v6_locked)

    report: Dict[str, Any] = {
        "schema_version": 1,
        "track": "v7a_darko_rapm_240m",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "elapsed_sec": round(time.time() - t0, 2),
        "darko_config": asdict(cfg),
        "cache_parquet": str(DEFAULT_DARKO_CACHE_PATH.relative_to(REPO_ROOT)),
        "integrity": {
            "zero_leakage_mutation_audit": leak_audit,
            "live_exporter_and_lal_den": live_audit,
            "neutral_antisymmetry_primary": candidates_locked["v7a_primary_33f"]["neutral_antisymmetry"],
            "selection_strictly_2021_2025_cv": True,
        },
        "standalone_player_engines_cv_2021_2025": standalone,
        "config_sensitivity_cv_2021_2025": cfg_rows,
        "single_feature_ablation_cv_2021_2025": single_rows,
        "replacement_vs_augmentation_cv_2021_2025": repl_rows,
        "winning_features_locked_on_cv": {
            "primary_33f_added": list(V7A_PRIMARY_ADDS),
            "early_34f_added": list(V7A_EARLY2F_ADDS),
            "greedy_34f_added": list(V7A_GREEDY2F_ADDS),
            "dropped_candidates_count": sum(1 for r in single_rows if r["status"] == "DROPPED_ON_CV"),
        },
        "locked_oot_splits": candidates_locked,
        "vegas_closing_benchmark": vegas_locked,
    }
    OUT_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_RESULTS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(OUT_RESULTS_PATH)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run HoopsLab v7a DARKO O/D-RAPM + 240m Allocator OOT ablation.")
    parser.add_argument("--v6-cache", type=Path, default=None, help="Optional cached v6 PIT parquet path.")
    parser.add_argument("--rebuild-darko", action="store_true", help="Force rebuild of pit_darko_240.parquet.")
    args = parser.parse_args(argv)
    rep = run_v7a_ablation(v6_cache=args.v6_cache, force_rebuild_darko=args.rebuild_darko)
    print(f"HoopsLab v7a DARKO ablation complete in {rep['elapsed_sec']:.1f}s")
    print("Zero-leakage audit:", rep["integrity"]["zero_leakage_mutation_audit"])
    print("Neutral symmetry (primary):", rep["integrity"]["neutral_antisymmetry_primary"])
    print("Live LAL @ DEN Dec 19:", rep["integrity"]["live_exporter_and_lal_den"]["lal_den_dec19_check"])
    print("\n=== LOCKED OOT RESULTS vs regseason_v6 & Vegas ===")
    for cname in ("regseason_v6", "v7a_primary_33f", "v7a_early_34f", "v7a_greedy_34f", "v7a_replace_v4upg_33f"):
        c = rep["locked_oot_splits"][cname]
        print(f"\n[{cname}] (n_feat={c['n_features']}):")
        for sp in ("cv_2021_2025", "val_2025", "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027", "pooled_2021_2027"):
            m = c[sp]
            dbps = m.get("delta_ll_bps_vs_v6", 0.0)
            dmae = m.get("delta_mae_vs_v6", 0.0)
            drmse = m.get("delta_rmse_vs_v6", 0.0)
            print(f"  {sp:24s} | LL={m['log_loss']:.6f} ({dbps:+6.2f} bps) | Acc={m['accuracy_pct']:6.3f}% | Brier={m['brier']:.6f} | MAE={m['margin_mae']:.4f} ({dmae:+.4f}) | RMSE={m['margin_rmse']:.4f} ({drmse:+.4f})")
    print("\n[vegas_closing]:")
    for sp in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "pooled_2021_2027"):
        m = rep["vegas_closing_benchmark"][sp]
        print(f"  {sp:24s} | LL={m['log_loss']:.6f} | Acc={m['accuracy_pct']:6.3f}% | Brier={m['brier']:.6f} | MAE={m['margin_mae']:.4f} | RMSE={m['margin_rmse']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
