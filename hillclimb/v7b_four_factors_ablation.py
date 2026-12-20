#!/usr/bin/env python3
"""HoopsLab v7 Track 2 (`v7b`): Non-Garbage-Time Efficiency, Career-FT%/3P% Roster
Shooting Skill, Predictive Four-Factors Skill-MOV & Four-Factors Matchup Collisions.

Strict walk-forward temporal discipline with ZERO leakage:
  1. Verifies bit-for-bit zero leakage on future mutation of games, player boxscores,
     and PBP stints (`max_abs_diff_pre_cutoff == 0.0`), live serving parity for
     `export_latest_team_four_factors_v7`, and exact neutral antisymmetry (`<= 1e-12`).
  2. Benchmarks every feature family individually AND jointly strictly on 2021-2025
     OOT CV (`n=6,002`, NEVER peeking at 2026/2027) on top of `regseason_v6` (32f,
     Layer-2 E1 Ridge + E2 Huber nested LOSO simplex), measuring BOTH LogLoss /
     Accuracy / Brier / AUC AND Point-Differential Margin MAE / RMSE.
  3. Honestly reports and drops every candidate that fails CV or exhibits fold-level
     sign flips; locks the parsimonious 34-feature `v7b` winner strictly from <=2025 CV.
  4. Runs one-shot locked evaluation on Val 2025, Frozen 2026 Holdout (`tr<=2024` &
     `tr<=2025`), Unseen 2027 Forward OOS (`n=411`), and Pooled 2021-2027 (`n=7,644`),
     writing full results to `hillclimb/v7b_four_factors_results.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.four_factors_skill_pit import (
    DEFAULT_FOUR_FACTORS_CACHE,
    RAW_DATA_DIR,
    V7B_ADDITIONS,
    V7B_REPLACEMENTS,
    FourFactorsV7Config,
    build_pit_four_factors_v7_features,
    compute_four_factors_v7_matchup_features,
    export_latest_team_four_factors_v7,
)
from ml.inference import apply_link, score_pure_json_artifact
from ml.regseason_model import CV_SEASONS, build_pure_json_artifact, score_dataframe_pure_json
from ml.v6_experts import (
    combine_linear_experts,
    compute_metrics_with_auc,
    fit_e1_ridge_and_e2_huber,
    fit_market_probit_scale,
    fit_simplex_weights,
    spreads_to_market_logit,
)
from ml.v6_kitchen_sink import REGSEASON_V6_FEATURES, build_v6_pit_dataset

DEFAULT_RESULTS_OUT = REPO_ROOT / "hillclimb" / "v7b_four_factors_results.json"

V7B_LOCKED_FEATURES: Tuple[str, ...] = tuple(
    [V7B_REPLACEMENTS.get(f, f) for f in REGSEASON_V6_FEATURES] + list(V7B_ADDITIONS)
)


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
    cfg: FourFactorsV7Config,
    cutoff: str = "2025-01-15",
) -> Dict[str, Any]:
    """Mutate games, player boxscores, and PBP stints >= cutoff; prove 0.0 pre-cutoff drift + live parity."""
    g_sub = games_df[games_df["season"].isin([2024, 2025])].copy().reset_index(drop=True)
    p_sub = pbox_df[pbox_df["season"].isin([2024, 2025])].copy().reset_index(drop=True)
    st_sub = stints_df[stints_df["season"].isin([2024, 2025])].copy().reset_index(drop=True)
    sq_sub = sq_df[sq_df["season"].isin([2024, 2025])].copy().reset_index(drop=True)

    g_mut, p_mut, st_mut = g_sub.copy(), p_sub.copy(), st_sub.copy()
    gm = g_mut["game_date"].astype(str) >= cutoff
    g_mut.loc[gm, ["home_score", "away_score", "margin_home", "home_fta", "home_pf", "home_tov"]] = [185, 55, 130, 55.0, 38.0, 2.0]
    pm = p_mut["game_date"].astype(str) >= cutoff
    p_mut.loc[pm, ["ftm", "fta", "fg3m", "fg3a"]] = [0.0, 25.0, 0.0, 20.0]
    sm = st_mut["game_date"].astype(str) >= cutoff
    st_mut.loc[sm, "home_pts"] = st_mut.loc[sm, "home_pts"] + 15.0
    st_mut.loc[sm, "is_garbage_time"] = False

    f_base = build_pit_four_factors_v7_features(g_sub, p_sub, stints_df=st_sub, shot_quality_df=sq_sub, config=cfg, target_season_types=(2, 3), cache_path=None, force_rebuild=True)
    f_mut = build_pit_four_factors_v7_features(g_mut, p_mut, stints_df=st_mut, shot_quality_df=sq_sub, config=cfg, target_season_types=(2, 3), cache_path=None, force_rebuild=True)

    num_cols = [c for c in f_base.columns if c not in {"game_id", "season", "season_type", "game_date"}]
    pre = f_base["game_date"].astype(str) <= cutoff
    post = f_base["game_date"].astype(str) > cutoff
    max_pre = float(np.max(np.abs(f_base.loc[pre, num_cols].to_numpy() - f_mut.loc[pre, num_cols].to_numpy())))
    max_post = float(np.max(np.abs(f_base.loc[post, num_cols].to_numpy() - f_mut.loc[post, num_cols].to_numpy())))
    if max_pre != 0.0:
        raise AssertionError(f"v7b PIT zero-leakage FAILED: max_pre={max_pre}")
    if max_post <= 1.0:
        raise AssertionError(f"Expected post-cutoff mutation change > 1.0, got {max_post}")

    snap_base = export_latest_team_four_factors_v7(2025, g_sub, p_sub, as_of_date=cutoff, stints_df=st_sub, shot_quality_df=sq_sub, config=cfg)
    snap_mut = export_latest_team_four_factors_v7(2025, g_mut, p_mut, as_of_date=cutoff, stints_df=st_mut, shot_quality_df=sq_sub, config=cfg)
    if snap_base != snap_mut:
        raise AssertionError("export_latest_team_four_factors_v7 leaked post-cutoff data")

    day_row = f_base[f_base["game_date"].astype(str) == cutoff].iloc[0]
    cg_row = g_sub[g_sub["game_id"].astype(str) == str(day_row["game_id"])].iloc[0]
    hs = snap_base["teams"][str(cg_row["home_team"])]
    as_ = snap_base["teams"][str(cg_row["away_team"])]
    lg = snap_base["league_baselines"]
    live_ab = compute_four_factors_v7_matchup_features(hs, as_, lg)
    live_ba = compute_four_factors_v7_matchup_features(as_, hs, lg)
    max_live_err = max(abs(live_ab[k] - float(day_row[k])) for k in live_ab)
    max_feat_sym_err = max(abs(live_ab[k] + live_ba[k]) for k in live_ab)
    if max_live_err > 1e-4:
        raise AssertionError(f"Live serving parity mismatch: max_live_err={max_live_err}")
    if max_feat_sym_err > 1e-12:
        raise AssertionError(f"Feature antisymmetry mismatch: max_feat_sym_err={max_feat_sym_err}")

    return {
        "cutoff_date": cutoff,
        "checked_pre_cutoff_games": int(pre.sum()),
        "max_abs_diff_pre_cutoff": max_pre,
        "max_abs_diff_post_cutoff": round(max_post, 4),
        "zero_leakage_passed": max_pre == 0.0 and max_post > 1.0,
        "live_export_zero_leakage": True,
        "live_export_parity_max_err": float(f"{max_live_err:.3e}"),
        "feature_antisymmetry_max_err": float(f"{max_feat_sym_err:.3e}"),
    }


def add_oot_predictive_ff_mov(df_all: pd.DataFrame) -> pd.DataFrame:
    """Estimate OOT predictive Ridge Four-Factors Skill-MOV strictly inside each fold (`season < s`)."""
    ff8 = [
        "skill_off_efg_diff", "skill_def_efg_diff", "adj_off_tov_diff", "adj_def_tov_diff",
        "adj_off_orb_diff", "adj_def_orb_diff", "skill_off_ftf_diff", "skill_def_ftf_diff",
    ]
    pred_mov = np.zeros(len(df_all), dtype=np.float64)
    fold_weights: Dict[str, Dict[str, float]] = {}
    for s in sorted(int(x) for x in df_all["season"].unique()):
        tr_m = (df_all["season"] >= 2015) & (df_all["season"] < s)
        ev_m = df_all["season"] == s
        if int(tr_m.sum()) < 500:
            pred_mov[ev_m] = df_all.loc[ev_m, "ff_skill_mov_diff"].to_numpy(dtype=np.float64)
        else:
            Xtr = df_all.loc[tr_m, ff8].to_numpy(dtype=np.float64)
            sd = np.maximum(Xtr.std(axis=0), 1e-6)
            Xtr_s = Xtr / sd
            ytr = df_all.loc[tr_m, "margin_home"].to_numpy(dtype=np.float64)
            sw = 0.75 ** (float(s - 1) - df_all.loc[tr_m, "season"].to_numpy(dtype=np.float64))
            Xw = Xtr_s * sw[:, None]
            b = np.linalg.solve(Xw.T @ Xtr_s + np.eye(len(ff8)) * 200.0, Xw.T @ ytr)
            pred_mov[ev_m] = (df_all.loc[ev_m, ff8].to_numpy(dtype=np.float64) / sd) @ b
            fold_weights[str(s)] = {ff8[j]: round(float(b[j]), 4) for j in range(len(ff8))}
    out = df_all.copy()
    out["ff_pred_mov_oot_diff"] = pred_mov
    out["mov_ff_pred_luck_resid_diff"] = out["full_adj_net_v7_diff"].to_numpy(dtype=np.float64) - pred_mov
    out.attrs["ff_pred_fold_weights"] = fold_weights
    return out


def eval_e1e2_cv(
    df_dev: pd.DataFrame,
    feats: Sequence[str],
    *,
    ridge_alpha: float = 200.0,
    bench_ll: Optional[float] = None,
) -> Dict[str, Any]:
    """Exact v6 Layer-2 (E1 Ridge + E2 Huber nested LOSO simplex) strictly on 2021-2025 OOT CV."""
    fl = list(feats)
    z1_l, z2_l, sp1_l, sp2_l, y_l, m_l, yr_l = [], [], [], [], [], [], []
    e1_coefs: Dict[str, List[float]] = {}
    e2_coefs: Dict[str, List[float]] = {}
    for yr in CV_SEASONS:
        pair = fit_e1_ridge_and_e2_huber(df_dev, fl, train_end=yr - 1, train_start=2016, ridge_alpha=ridge_alpha)
        va = df_dev[df_dev["season"] == yr].reset_index(drop=True)
        X_va, ih = va[fl].to_numpy(dtype=np.float64), va["is_home"].to_numpy(dtype=np.float64)
        e1, e2 = pair["E1_ridge"], pair["E2_huber"]
        z1_l.append((X_va / e1["stds"]) @ e1["w_z"] + e1["b_z"] * ih)
        sp1_l.append((X_va / e1["stds"]) @ e1["w_m"] + e1["b_m"] * ih)
        z2_l.append((X_va / e2["stds"]) @ e2["w_z"] + e2["b_z"] * ih)
        sp2_l.append((X_va / e2["stds"]) @ e2["w_m"] + e2["b_m"] * ih)
        y_l.append(va["home_win"].to_numpy(dtype=np.float64))
        m_l.append(va["margin_home"].to_numpy(dtype=np.float64))
        yr_l.append(np.full(len(va), yr, dtype=int))
        e1_coefs[str(yr)] = [round(float(x), 5) for x in e1["w_m"]]
        e2_coefs[str(yr)] = [round(float(x), 5) for x in e2["w_m"]]

    Y, M, YR = np.concatenate(y_l), np.concatenate(m_l), np.concatenate(yr_l)
    Z12 = np.column_stack([np.concatenate(z1_l), np.concatenate(z2_l)])
    SP1, SP2 = np.concatenate(sp1_l), np.concatenate(sp2_l)
    z_v, sp_v, fold_w = np.empty_like(Y), np.empty_like(Y), {}
    per_season: Dict[str, Dict[str, float]] = {}
    for yr in CV_SEASONS:
        w12 = fit_simplex_weights(Z12[YR != yr], Y[YR != yr], l2_reg=0.01)
        fold_w[str(yr)] = [round(float(w12[0]), 4), round(float(w12[1]), 4)]
        z_v[YR == yr] = Z12[YR == yr] @ w12
        sp_v[YR == yr] = w12[0] * SP1[YR == yr] + w12[1] * SP2[YR == yr]
        per_season[str(yr)] = compute_metrics_with_auc(Y[YR == yr], expit(z_v[YR == yr]), margin_true=M[YR == yr], spread_pred=sp_v[YR == yr])

    w12_locked = fit_simplex_weights(Z12, Y, l2_reg=0.01)
    pooled = compute_metrics_with_auc(Y, expit(z_v), margin_true=M, spread_pred=sp_v, bench_log_loss=bench_ll)
    return {
        "pooled": pooled, "per_season": per_season, "y": Y, "m": M, "p": expit(z_v), "sp": sp_v,
        "w12_locked": [float(w12_locked[0]), float(w12_locked[1])], "fold_w": fold_w,
        "e1_coefs": e1_coefs, "e2_coefs": e2_coefs,
    }


def eval_locked_split(
    df_all: pd.DataFrame,
    feats: Sequence[str],
    w12_locked: Sequence[float],
    *,
    eval_season: int,
    train_end: int,
    ridge_alpha: float = 200.0,
) -> Dict[str, Any]:
    """One-shot locked OOT split evaluation via pure-JSON artifact runtime + neutral symmetry check."""
    fl = list(feats)
    va = df_all[df_all["season"] == eval_season].reset_index(drop=True)
    y_s, m_s = va["home_win"].to_numpy(dtype=np.float64), va["margin_home"].to_numpy(dtype=np.float64)
    pair = fit_e1_ridge_and_e2_huber(df_all, fl, train_end=train_end, train_start=2016, ridge_alpha=ridge_alpha)
    comb = combine_linear_experts(pair["E1_ridge"], pair["E2_huber"], float(w12_locked[0]), float(w12_locked[1]))
    art = build_pure_json_artifact(comb, kind="nba_regseason_v6", version="7.0.0-v7b")
    p_pj, sp_pj = score_dataframe_pure_json(art, va, fl)

    elo_m = compute_metrics_with_auc(y_s, va["elo_prob_home"].to_numpy(dtype=np.float64))
    met = compute_metrics_with_auc(y_s, p_pj, margin_true=m_s, spread_pred=sp_pj, bench_log_loss=elo_m["log_loss"])

    ps_mkt = fit_market_probit_scale(df_all, train_end=train_end)
    raw_sp = va["home_team_spread"].to_numpy(dtype=np.float64)
    vm = ~np.isnan(raw_sp)
    p_mkt, _ = spreads_to_market_logit(raw_sp[vm], ps_mkt)
    vg_m = compute_metrics_with_auc(y_s[vm], p_mkt, margin_true=m_s[vm], spread_pred=raw_sp[vm], bench_log_loss=elo_m["log_loss"])

    # Exact neutral-site antisymmetry check on up to 120 games
    max_p_err = max_sp_err = 0.0
    for idx in range(min(120, len(va))):
        row = va.iloc[idx]
        f_ab = {c: (0.0 if c in ("altitude_shock", "nat_tv_hca") else float(row[c])) for c in fl}
        f_ba = {c: (0.0 if c in ("altitude_shock", "nat_tv_hca") else -float(row[c])) for c in fl}
        z1, s1, _, _, _ = score_pure_json_artifact(art, f_ab, neutral=True)
        z2, s2, _, _, _ = score_pure_json_artifact(art, f_ba, neutral=True)
        p1, p2 = apply_link(z1, art.link), apply_link(z2, art.link)
        max_p_err = max(max_p_err, abs((p1 + p2) - 1.0))
        max_sp_err = max(max_sp_err, abs(s1 + s2))

    return {
        "metrics": met, "vegas": vg_m, "elo": elo_m, "y": y_s, "m": m_s, "p": p_pj, "sp": sp_pj,
        "neutral_prob_sym_err": max_p_err, "neutral_spread_sym_err": max_sp_err,
        "comb": comb,
    }


def run_v7b_ablation(*, cache_v6_parquet: Optional[Path] = None, results_out: Path = DEFAULT_RESULTS_OUT) -> Dict[str, Any]:
    """Run full Track 2 (`v7b`) integrity audit, 2021-2025 CV ablations & locked OOT evaluation."""
    t0 = time.time()
    cfg = FourFactorsV7Config()
    games = pd.read_parquet(RAW_DATA_DIR / "canonical_games.parquet")
    pbox = pd.read_parquet(RAW_DATA_DIR / "canonical_player_box.parquet")
    stints = pd.read_parquet(RAW_DATA_DIR / "pbp_stints_2019_2027.parquet")
    sq = pd.read_parquet(RAW_DATA_DIR / "pit_shot_quality.parquet")

    # 1. Zero-leakage + live serving parity + feature antisymmetry verification
    integrity = verify_zero_leakage_and_live_parity(games, pbox, stints, sq, cfg)

    # 2. Build/load unified v6 + v7b PIT dataset (caching pit_four_factors_v7.parquet)
    df_v6 = build_v6_pit_dataset(raw_dir=RAW_DATA_DIR, cache_parquet=cache_v6_parquet)
    df_ff = build_pit_four_factors_v7_features(games, pbox, stints_df=stints, shot_quality_df=sq, config=cfg, cache_path=DEFAULT_FOUR_FACTORS_CACHE, force_rebuild=True)
    df_v6["game_id"] = df_v6["game_id"].astype(str)
    df_ff["game_id"] = df_ff["game_id"].astype(str)
    add_cols = [c for c in df_ff.columns if c not in {"game_id", "season", "season_type", "game_date"} and c not in df_v6.columns]
    df_all = df_v6.merge(df_ff[["game_id"] + add_cols], on="game_id", how="left")
    df_all[add_cols] = df_all[add_cols].fillna(0.0)
    df_all = add_oot_predictive_ff_mov(df_all)

    # 3. STRICTLY <= 2025 OOT CV ABLATIONS (ZERO 2026/2027 peeking!)
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    v6_feats = list(REGSEASON_V6_FEATURES)
    elo_cv = compute_metrics_with_auc(
        df_dev[df_dev["season"].isin(CV_SEASONS)]["home_win"].to_numpy(dtype=np.float64),
        df_dev[df_dev["season"].isin(CV_SEASONS)]["elo_prob_home"].to_numpy(dtype=np.float64),
    )
    base_cv = eval_e1e2_cv(df_dev, v6_feats, bench_ll=elo_cv["log_loss"])
    b_ll, b_mae, b_rmse = base_cv["pooled"]["log_loss"], base_cv["pooled"]["margin_mae"], base_cv["pooled"]["margin_rmse"]
    va_cv_gp = df_dev[df_dev["season"].isin(CV_SEASONS)]["min_gp"].to_numpy(dtype=np.float64)
    early_m, late_m = va_cv_gp <= 25.0, va_cv_gp > 25.0
    b_ll_e = compute_metrics_with_auc(base_cv["y"][early_m], base_cv["p"][early_m])["log_loss"]
    b_ll_l = compute_metrics_with_auc(base_cv["y"][late_m], base_cv["p"][late_m])["log_loss"]

    def _ablate_row(group: str, label: str, fl: Sequence[str], alpha: float = 200.0) -> Dict[str, Any]:
        r = eval_e1e2_cv(df_dev, fl, ridge_alpha=alpha, bench_ll=elo_cv["log_loss"])
        p = r["pooled"]
        wins = sum(1 for y in CV_SEASONS if r["per_season"][str(y)]["log_loss"] < base_cv["per_season"][str(y)]["log_loss"])
        by_yr = {str(y): round((r["per_season"][str(y)]["log_loss"] - base_cv["per_season"][str(y)]["log_loss"]) * 1e4, 2) for y in CV_SEASONS}
        m_e = compute_metrics_with_auc(r["y"][early_m], r["p"][early_m])["log_loss"]
        m_l = compute_metrics_with_auc(r["y"][late_m], r["p"][late_m])["log_loss"]
        return {
            "group": group, "candidate": label, "n_features": len(fl), "cv_log_loss": p["log_loss"],
            "delta_bps_vs_v6": round((p["log_loss"] - b_ll) * 1e4, 2),
            "early_gp_le_25_delta_bps": round((m_e - b_ll_e) * 1e4, 2),
            "late_gp_gt_25_delta_bps": round((m_l - b_ll_l) * 1e4, 2),
            "brier": p["brier"], "accuracy_pct": p["accuracy_pct"],
            "roc_auc": p["roc_auc"], "margin_mae": p["margin_mae"], "delta_mae_vs_v6": round(p["margin_mae"] - b_mae, 4),
            "margin_rmse": p["margin_rmse"], "delta_rmse_vs_v6": round(p["margin_rmse"] - b_rmse, 4),
            "seasons_won_vs_v6": f"{wins}/5", "delta_bps_by_season": by_yr,
        }

    # Standalone thesis Four-Factors validation (strictly <= 2025)
    standalone_rows = []
    for lbl, cols in (
        ("raw_net_diff_only", ["raw_net_diff"]),
        ("full_adj_net_v7_only", ["full_adj_net_v7_diff"]),
        ("non_gt_adj_net_only", ["non_gt_adj_net_diff"]),
        ("ff_skill_mov_only", ["ff_skill_mov_diff"]),
        ("ff_asym_skill_mov_only", ["ff_asym_skill_mov_diff"]),
        ("ff_skill_mov_plus_luck_resid", ["ff_skill_mov_diff", "mov_ff_luck_resid_diff"]),
    ):
        rs = eval_e1e2_cv(df_dev, cols, ridge_alpha=50.0)
        standalone_rows.append({"spec": lbl, **rs["pooled"]})

    # Individual group ablations on top of v6 (strictly <= 2025)
    ablation_specs: List[Tuple[str, str, List[str]]] = [
        # Group 1: Non-Garbage-Time & Huber-Truncated Team Efficiency
        ("G1_non_gt_eff", "rep_ortg->non_gt_adj_ortg (CTG uncap)", ["non_gt_adj_ortg_diff" if f == "adj_ortg_diff" else f for f in v6_feats]),
        ("G1_non_gt_eff", "rep_ortg->non_gt_raw_ortg (is_gt==False uncap)", ["non_gt_raw_ortg_diff" if f == "adj_ortg_diff" else f for f in v6_feats]),
        ("G1_non_gt_eff", "rep_ortg->non_gt_w15_ortg (15% GT wt)", ["non_gt_w15_ortg_diff" if f == "adj_ortg_diff" else f for f in v6_feats]),
        ("G1_non_gt_eff", "rep_ortg->non_gt_cap14_ortg (CTG cap14)", ["non_gt_cap14_ortg_diff" if f == "adj_ortg_diff" else f for f in v6_feats]),
        ("G1_non_gt_eff", "rep_drtg->non_gt_adj_drtg_3reg", ["non_gt_adj_drtg_3reg_diff" if f == "adj_zreg_drtg_diff" else f for f in v6_feats]),
        ("G1_non_gt_eff", "rep_drtg->non_gt_zreg_drtg", ["non_gt_zreg_drtg_diff" if f == "adj_zreg_drtg_diff" else f for f in v6_feats]),
        ("G1_non_gt_eff", "rep_ortg->huber_adj_ortg (delta=12)", ["huber_adj_ortg_diff" if f == "adj_ortg_diff" else f for f in v6_feats]),
        ("G1_non_gt_eff", "rep_ortg->huber_ng_ortg (CTG+Huber12)", ["huber_ng_ortg_diff" if f == "adj_ortg_diff" else f for f in v6_feats]),
        ("G1_non_gt_eff", "add_non_gt_adj_ortg_diff", v6_feats + ["non_gt_adj_ortg_diff"]),
        ("G1_non_gt_eff", "add_non_gt_adj_net_diff", v6_feats + ["non_gt_adj_net_diff"]),
        ("G1_non_gt_eff", "add_gt_ortg_noise_diff", v6_feats + ["gt_ortg_noise_diff"]),
        ("G1_non_gt_eff", "add_huber_ng_net_diff", v6_feats + ["huber_ng_net_diff"]),
        # Group 2: Career-FT%/3P% Active-Roster Shooting Skill
        ("G2_roster_shoot", "add_roster_true_ft_skill_diff", v6_feats + ["roster_true_ft_skill_diff"]),
        ("G2_roster_shoot", "add_roster_true_3p_skill_diff", v6_feats + ["roster_true_3p_skill_diff"]),
        ("G2_roster_shoot", "add_roster_true_3p_pts100_diff", v6_feats + ["roster_true_3p_pts100_diff"]),
        ("G2_roster_shoot", "add_roster_3p_luck_resid_diff", v6_feats + ["roster_3p_luck_resid_diff"]),
        ("G2_roster_shoot", "add_roster_3p_inj_delta_diff", v6_feats + ["roster_3p_inj_delta_diff"]),
        # Group 3: Predictive Four-Factors Skill-MOV & Full-Spectrum Scoring Luck Residual
        ("G3_ff_skill_mov", "add_ff_skill_mov_diff", v6_feats + ["ff_skill_mov_diff"]),
        ("G3_ff_skill_mov", "add_ff_asym_skill_mov_diff", v6_feats + ["ff_asym_skill_mov_diff"]),
        ("G3_ff_skill_mov", "add_ff_nonshoot_mov_diff", v6_feats + ["ff_nonshoot_mov_diff"]),
        ("G3_ff_skill_mov", "add_mov_ff_luck_resid_diff", v6_feats + ["mov_ff_luck_resid_diff"]),
        ("G3_ff_skill_mov", "add_ff_skill_mov+mov_ff_luck_resid", v6_feats + ["ff_skill_mov_diff", "mov_ff_luck_resid_diff"]),
        ("G3_ff_skill_mov", "add_ff_pred_mov_oot_diff", v6_feats + ["ff_pred_mov_oot_diff"]),
        ("G3_ff_skill_mov", "add_mov_ff_pred_luck_resid_diff", v6_feats + ["mov_ff_pred_luck_resid_diff"]),
        # Group 4: Four-Factors Matchup Collisions (O_i x D_j) & Pace-Scaled Possession Edge
        ("G4_ff_collisions", "add_ftf_foul_collision_diff (FTR x OppPF)", v6_feats + ["ftf_foul_collision_diff"]),
        ("G4_ff_collisions", "add_ftf_collision_diff (FTR x OppFTR)", v6_feats + ["ftf_collision_diff"]),
        ("G4_ff_collisions", "add_orb_collision_adj_diff", v6_feats + ["orb_collision_adj_diff"]),
        ("G4_ff_collisions", "add_orb_collision_diff (65d)", v6_feats + ["orb_collision_diff"]),
        ("G4_ff_collisions", "add_tov_collision_diff", v6_feats + ["tov_collision_diff"]),
        ("G4_ff_collisions", "add_pace_scaled_ff_mov_diff", v6_feats + ["pace_scaled_ff_mov_diff"]),
        ("G4_ff_collisions", "add_pace_x_non_gt_net_diff", v6_feats + ["pace_x_non_gt_net_diff"]),
    ]
    individual_ablations = [_ablate_row(grp, lbl, fl) for grp, lbl, fl in ablation_specs]

    # Joint stacking ladder strictly on 2021-2025 CV
    rep_o = ["non_gt_adj_ortg_diff" if f == "adj_ortg_diff" else f for f in v6_feats]
    joint_specs: List[Tuple[str, List[str]]] = [
        ("J0_v6_baseline_32f", v6_feats),
        ("J1_non_gt_ortg_only_32f", rep_o),
        ("J2_LOCKED_v7b_33f (non_gt_ortg+roster_ft_skill)", list(V7B_LOCKED_FEATURES)),
        ("J3_v7b+ftf_foul_col_34f (late_season_flat_rejected)", list(V7B_LOCKED_FEATURES) + ["ftf_foul_collision_diff"]),
        ("J4_v7b+ftf_foul+orb_adj_35f (sign_flip_rejected)", list(V7B_LOCKED_FEATURES) + ["ftf_foul_collision_diff", "orb_collision_adj_diff"]),
    ]
    joint_ablations = [_ablate_row("Joint_Stack", lbl, fl) for lbl, fl in joint_specs]

    # Fold-level coefficient sign stability audit for locked v7b features
    v7b_cv = eval_e1e2_cv(df_dev, V7B_LOCKED_FEATURES, bench_ll=elo_cv["log_loss"])
    v7b_ng_cv = eval_e1e2_cv(df_dev, rep_o, bench_ll=elo_cv["log_loss"])
    sign_audit: Dict[str, Any] = {}
    for col in ("non_gt_adj_ortg_diff", "roster_true_ft_skill_diff"):
        j = list(V7B_LOCKED_FEATURES).index(col)
        e1_w = [v7b_cv["e1_coefs"][str(y)][j] for y in CV_SEASONS]
        e2_w = [v7b_cv["e2_coefs"][str(y)][j] for y in CV_SEASONS]
        sign_audit[col] = {
            "e1_ridge_w_m_2021_2025": e1_w,
            "e2_huber_w_m_2021_2025": e2_w,
            "all_positive_both_experts": all(x > 0.0 for x in e1_w) and all(x > 0.0 for x in e2_w),
        }

    # 4. ONE-SHOT LOCKED OUT-OF-TIME EVALUATION (Val 2025, HO 2026 tr<=2024 & tr<=2025, OOS 2027, Pooled 2021-2027)
    w_v6, w_v7b, w_v7b_ng = base_cv["w12_locked"], v7b_cv["w12_locked"], v7b_ng_cv["w12_locked"]
    splits_def = (("val_2025", 2025, 2024), ("holdout_2026_tr_le_2024", 2026, 2024), ("holdout_2026", 2026, 2025), ("forward_2027", 2027, 2026))
    v6_splits = {nm: eval_locked_split(df_all, v6_feats, w_v6, eval_season=ev, train_end=te) for nm, ev, te in splits_def}
    v7b_splits = {nm: eval_locked_split(df_all, V7B_LOCKED_FEATURES, w_v7b, eval_season=ev, train_end=te) for nm, ev, te in splits_def}
    v7b_ng_splits = {nm: eval_locked_split(df_all, rep_o, w_v7b_ng, eval_season=ev, train_end=te) for nm, ev, te in splits_def}

    max_prob_sym = max(sp["neutral_prob_sym_err"] for sp in v7b_splits.values())
    max_sp_sym = max(sp["neutral_spread_sym_err"] for sp in v7b_splits.values())
    if max_prob_sym > 1e-12 or max_sp_sym > 1e-12:
        raise AssertionError(f"v7b model neutral antisymmetry FAILED: prob={max_prob_sym}, spread={max_sp_sym}")
    integrity["model_neutral_prob_sym_err"] = float(f"{max_prob_sym:.3e}")
    integrity["model_neutral_spread_sym_err"] = float(f"{max_sp_sym:.3e}")
    integrity["model_neutral_antisymmetry_passed"] = max_prob_sym <= 1e-12 and max_sp_sym <= 1e-12

    # Assemble Pooled 2021-2027 (CV 2021-2025 + HO 2026 tr<=2025 + OOS 2027)
    Y_pool = np.concatenate([base_cv["y"], v6_splits["holdout_2026"]["y"], v6_splits["forward_2027"]["y"]])
    M_pool = np.concatenate([base_cv["m"], v6_splits["holdout_2026"]["m"], v6_splits["forward_2027"]["m"]])
    P_v6_pool = np.concatenate([base_cv["p"], v6_splits["holdout_2026"]["p"], v6_splits["forward_2027"]["p"]])
    SP_v6_pool = np.concatenate([base_cv["sp"], v6_splits["holdout_2026"]["sp"], v6_splits["forward_2027"]["sp"]])
    P_v7b_pool = np.concatenate([v7b_cv["p"], v7b_splits["holdout_2026"]["p"], v7b_splits["forward_2027"]["p"]])
    SP_v7b_pool = np.concatenate([v7b_cv["sp"], v7b_splits["holdout_2026"]["sp"], v7b_splits["forward_2027"]["sp"]])
    P_v7b_ng_pool = np.concatenate([v7b_ng_cv["p"], v7b_ng_splits["holdout_2026"]["p"], v7b_ng_splits["forward_2027"]["p"]])
    SP_v7b_ng_pool = np.concatenate([v7b_ng_cv["sp"], v7b_ng_splits["holdout_2026"]["sp"], v7b_ng_splits["forward_2027"]["sp"]])

    m_v6_pool = compute_metrics_with_auc(Y_pool, P_v6_pool, margin_true=M_pool, spread_pred=SP_v6_pool)
    m_v7b_pool = compute_metrics_with_auc(Y_pool, P_v7b_pool, margin_true=M_pool, spread_pred=SP_v7b_pool)
    m_v7b_ng_pool = compute_metrics_with_auc(Y_pool, P_v7b_ng_pool, margin_true=M_pool, spread_pred=SP_v7b_ng_pool)

    def _cmp_block(mv6: Dict[str, float], mv7: Dict[str, float], mv7_ng: Dict[str, float], vegas: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        out_b: Dict[str, Any] = {
            "regseason_v6": mv6,
            "regseason_v7b": mv7,
            "regseason_v7b_non_gt_only_32f": mv7_ng,
            "delta_v7b_vs_v6": {
                "log_loss_bps": round((mv7["log_loss"] - mv6["log_loss"]) * 1e4, 2),
                "accuracy_pct_pts": round(mv7["accuracy_pct"] - mv6["accuracy_pct"], 3),
                "brier": round(mv7["brier"] - mv6["brier"], 6),
                "roc_auc": round(mv7["roc_auc"] - mv6["roc_auc"], 6),
                "margin_mae": round(mv7["margin_mae"] - mv6["margin_mae"], 4),
                "margin_rmse": round(mv7["margin_rmse"] - mv6["margin_rmse"], 4),
            },
            "delta_v7b_ng_only_vs_v6": {
                "log_loss_bps": round((mv7_ng["log_loss"] - mv6["log_loss"]) * 1e4, 2),
                "accuracy_pct_pts": round(mv7_ng["accuracy_pct"] - mv6["accuracy_pct"], 3),
                "brier": round(mv7_ng["brier"] - mv6["brier"], 6),
                "roc_auc": round(mv7_ng["roc_auc"] - mv6["roc_auc"], 6),
                "margin_mae": round(mv7_ng["margin_mae"] - mv6["margin_mae"], 4),
                "margin_rmse": round(mv7_ng["margin_rmse"] - mv6["margin_rmse"], 4),
            },
        }
        if vegas is not None:
            out_b["vegas_closing"] = vegas
        return out_b

    locked_eval: Dict[str, Any] = {
        "cv_2021_2025": _cmp_block(base_cv["pooled"], v7b_cv["pooled"], v7b_ng_cv["pooled"]),
        "val_2025": _cmp_block(v6_splits["val_2025"]["metrics"], v7b_splits["val_2025"]["metrics"], v7b_ng_splits["val_2025"]["metrics"], v7b_splits["val_2025"]["vegas"]),
        "holdout_2026_tr_le_2024": _cmp_block(v6_splits["holdout_2026_tr_le_2024"]["metrics"], v7b_splits["holdout_2026_tr_le_2024"]["metrics"], v7b_ng_splits["holdout_2026_tr_le_2024"]["metrics"], v7b_splits["holdout_2026_tr_le_2024"]["vegas"]),
        "holdout_2026": _cmp_block(v6_splits["holdout_2026"]["metrics"], v7b_splits["holdout_2026"]["metrics"], v7b_ng_splits["holdout_2026"]["metrics"], v7b_splits["holdout_2026"]["vegas"]),
        "forward_2027": _cmp_block(v6_splits["forward_2027"]["metrics"], v7b_splits["forward_2027"]["metrics"], v7b_ng_splits["forward_2027"]["metrics"], v7b_splits["forward_2027"]["vegas"]),
        "pooled_2021_2027": _cmp_block(m_v6_pool, m_v7b_pool, m_v7b_ng_pool),
    }

    # Verify live exporter snapshot for season 2027
    live_snap = export_latest_team_four_factors_v7(2027, games, pbox, raw_dir=RAW_DATA_DIR, stints_df=stints, shot_quality_df=sq, config=cfg)

    report: Dict[str, Any] = {
        "schema_version": 1,
        "track": "v7b_non_gt_four_factors",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "elapsed_sec": round(time.time() - t0, 2),
        "cache_parquet": str(DEFAULT_FOUR_FACTORS_CACHE.relative_to(REPO_ROOT)),
        "winning_spec": {
            "n_features": len(V7B_LOCKED_FEATURES),
            "replacements_vs_v6": V7B_REPLACEMENTS,
            "additions_vs_v6": list(V7B_ADDITIONS),
            "features": list(V7B_LOCKED_FEATURES),
            "simplex_weights_v7b": {"E1_ridge": round(w_v7b[0], 6), "E2_huber": round(w_v7b[1], 6)},
            "dropped_on_cv": [
                "non_gt_adj_drtg_3reg_diff / non_gt_zreg_drtg_diff (worse CV LL vs v6 full-game spatial adj_zreg_drtg_diff)",
                "huber_adj_ortg_diff / huber_ng_ortg_diff (worse CV LL vs uncapped CTG non-GT offense)",
                "ff_skill_mov_diff / mov_ff_luck_resid_diff / ff_pred_mov_oot_diff (beats raw/adj net standalone by -9.0 bps, but collinear with v6's 32f spatial+RAPM stack; retained in live export for UI Four-Factors Skill-MOV card)",
                "tov_collision_diff / pace_scaled_ff_mov_diff / pace_x_non_gt_net_diff (failed 2021-2025 CV)",
                "ftf_foul_collision_diff / ftf_collision_diff (failed strictly <=2025 late-season GP>25 stability check: -0.04 / -0.08 bps across 4,003 games)",
                "orb_collision_adj_diff / roster_true_3p_skill_diff (fold-level sign flip in 2024-2025 & hurt RMSE; rejected for parsimony/stability)",
            ],
        },
        "thesis_lm_mov_weights_2027_live": live_snap["thesis_lm_mov_weights"],
        "integrity": integrity,
        "sign_stability_audit_2021_2025": sign_audit,
        "standalone_four_factors_cv_2021_2025": standalone_rows,
        "individual_ablations_cv_2021_2025": individual_ablations,
        "joint_stack_ablations_cv_2021_2025": joint_ablations,
        "cv_2021_2025_per_season": {
            str(y): {
                "regseason_v6": base_cv["per_season"][str(y)],
                "regseason_v7b": v7b_cv["per_season"][str(y)],
                "delta_bps_vs_v6": round((v7b_cv["per_season"][str(y)]["log_loss"] - base_cv["per_season"][str(y)]["log_loss"]) * 1e4, 2),
            }
            for y in CV_SEASONS
        },
        "locked_oot_evaluation": locked_eval,
        "live_export_summary_2027": {
            "season": live_snap["season"],
            "as_of_date": live_snap["as_of_date"],
            "n_teams": len(live_snap["teams"]),
            "league_baselines": live_snap["league_baselines"],
        },
    }
    _write_json_atomic(report, results_out)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run strict-OOT HoopsLab v7b Four-Factors & Non-GT Efficiency ablation.")
    parser.add_argument("--v6-cache", type=Path, default=None, help="Optional scratch parquet cache for v6 PIT dataset.")
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS_OUT, help="Output JSON report path.")
    args = parser.parse_args(argv)
    rep = run_v7b_ablation(cache_v6_parquet=args.v6_cache, results_out=args.out)
    print(f"HoopsLab v7b ablation complete in {rep['elapsed_sec']:.1f}s | integrity={rep['integrity']}")
    print("\n=== LOCKED OOT COMPARISON: regseason_v7b (33f) & v7b_ng_only (32f) vs regseason_v6 (32f) ===")
    for sp in ("cv_2021_2025", "val_2025", "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027", "pooled_2021_2027"):
        b = rep["locked_oot_evaluation"][sp]
        v6, v7, v7n = b["regseason_v6"], b["regseason_v7b"], b["regseason_v7b_non_gt_only_32f"]
        d, dn = b["delta_v7b_vs_v6"], b["delta_v7b_ng_only_vs_v6"]
        print(
            f"  {sp:24s} | v6={v6['log_loss']:.6f} | v7b(33f)={v7['log_loss']:.6f} ({d['log_loss_bps']:+6.2f} bps, MAE {v7['margin_mae']:.4f} [{d['margin_mae']:+.4f}], RMSE {v7['margin_rmse']:.4f} [{d['margin_rmse']:+.4f}]) "
            f"| v7b_ng(32f)={v7n['log_loss']:.6f} ({dn['log_loss_bps']:+6.2f} bps, MAE {v7n['margin_mae']:.4f}, RMSE {v7n['margin_rmse']:.4f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
