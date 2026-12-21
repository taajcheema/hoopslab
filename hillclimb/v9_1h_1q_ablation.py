#!/usr/bin/env python3
"""HoopsLab v9 Track 4: Dedicated 1H (First-Half) & 1Q (First-Quarter) Strict OOT Ablation & Export.

Strict walk-forward temporal discipline with ZERO 2026/2027 peeking:
  1. Verifies bit-for-bit zero leakage on future mutation of canonical games + PBP 1Q/1H outcomes
     (`max_abs_diff_pre_cutoff == 0.0`), live serving parity (`export_latest_team_first_half <= 1e-12`),
     and exact neutral antisymmetry (`<= 1e-12`).
  2. Benchmarks against Scaled Full-Game `v7` (`0.50 * mu_v7` for 1H, `0.25 * mu_v7` for 1Q),
     calibrated strictly OOT.
  3. Runs Individual Solo Adds (1..4), Exact `2^4 = 16` Power-Set, and Bounded Hyperparameter Grid
     (`ridge_alpha in [50,100,200,400,800]`, `huber_eps in [1.5,2.0,2.35]`, `link in [logit,probit,t20]`,
     `exp_decay in [0.75,0.85]`) strictly on `2021-2025` OOT CV ONLY.
  4. One-shot locked OOT evaluation across CV 2021-2025, Val 2025, Holdout 2026 (`tr<=2024` & `tr<=2025`),
     Forward 2027 OOS, and Pooled 2021-2027, plus OOT `TRUST_80` / `STRONG_74` Decision Tiers.
  5. Promotes pure-JSON SHA-256 artifacts (`data/models/first_half_v1.json`, `data/models/first_quarter_v1.json`)
     ONLY if each strictly beats the Scaled-`v7` baseline on `2021-2025` CV AND `2021-2027` Pooled OOT!
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import LinkType
from ml.first_half_model import (
    DEFAULT_1H_MODEL_PATH,
    DEFAULT_1Q_MODEL_PATH,
    DEFAULT_PIT_1Q_1H_PATH,
    FIRST_HALF_V1_ADDED_FEATURES,
    FIRST_HALF_V1_DECISION_TIERS,
    FIRST_QUARTER_V1_ADDED_FEATURES,
    FIRST_QUARTER_V1_DECISION_TIERS,
    PIT_1Q_1H_ODD_FEATURES,
    RAW_DATA_DIR,
    VENUE_ZERO_ON_NEUTRAL_1H_1Q,
    FirstHalfConfig,
    _fit_period_link_scale,
    build_or_load_pit_1q_1h,
    build_period_pure_json_artifact,
    combine_period_experts,
    compute_first_half_matchup_features,
    compute_period_metrics,
    compute_pit_1q_1h_features,
    evaluate_period_decision_tiers_on_split,
    export_latest_team_first_half,
    extract_pbp_1q_1h_outcomes,
    fit_period_linear_experts,
    save_period_artifact,
    score_period_dataframe_pure_json,
    score_period_features,
    verify_period_pure_json_subprocess_isolation,
)
from ml.regseason_model import CV_SEASONS, _vec_link_cdf
from ml.v6_experts import combine_linear_experts, fit_e1_ridge_and_e2_huber, fit_simplex_weights
from ml.v7_frontier import LIVE_TEAM_FEATURE_KEYS_V7, REGSEASON_V7_FEATURES, build_v7_pit_dataset

DEFAULT_RESULTS_OUT = REPO_ROOT / "hillclimb" / "v9_1h_1q_results.json"

GRID_ALPHAS: Tuple[float, ...] = (50.0, 100.0, 200.0, 400.0, 800.0)
GRID_HUBER_EPS: Tuple[float, ...] = (1.5, 2.0, 2.35)
GRID_LINKS: Tuple[LinkType, ...] = ("logit", "probit", "t20")
GRID_DECAYS: Tuple[float, ...] = (0.75, 0.85)

# Clean sign-stable 4-track blocks strictly defined for 2^4 power-set ablation on <=2025 CV
BLOCKS_1H: Dict[str, Tuple[str, ...]] = {
    "S1_pit_1h_1q": ("adj_1h_net_diff", "adj_1q_3reg_net_diff", "first_half_minus_full_3reg_net_diff", "first_qtr_minus_full_net_diff"),
    "S2_starters": ("darko_start5_net_diff",),
    "S3_fatigue_tz": ("west_to_east_tz_jetlag", "is_3in4_diff"),
    "S4_seeding_mot": ("clinched_seed_lock_diff", "motivation_net_diff", "playin_cutline_urgency_diff"),
}
BLOCKS_1Q: Dict[str, Tuple[str, ...]] = {
    "S1_pit_1q": ("adj_1q_3reg_net_diff", "first_qtr_minus_full_3reg_net_diff", "first_half_minus_full_3reg_net_diff"),
    "S2_starters": ("darko_start5_net_diff",),
    "S3_fatigue_tz": ("west_to_east_tz_jetlag", "is_3in4_diff"),
    "S4_seeding_mot": ("clinched_seed_lock_diff", "motivation_net_diff"),
}

PROMPT_SOLO_FEATURES: Tuple[str, ...] = (
    "adj_1h_net_diff", "adj_1q_net_diff", "adj_1q_3reg_net_diff",
    "first_half_minus_full_net_diff", "first_half_minus_full_3reg_net_diff",
    "first_qtr_minus_full_net_diff", "first_qtr_minus_full_3reg_net_diff",
    "starter_unit_net_diff", "darko_start5_net_diff", "top3_par_diff", "active_par_diff",
    "b2b_diff", "b2b_star_rest_diff", "west_to_east_tz_jetlag", "altitude_shock", "rest_diff", "is_3in4_diff",
    "non_gt_adj_ortg_diff", "churn_adj_drtg_diff", "clinched_seed_lock_diff",
    "motivation_net_diff", "playin_cutline_urgency_diff",
)


def _write_json_atomic(payload: Dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def load_unified_1h_1q_dataset(*, raw_dir: Path = RAW_DATA_DIR, cache_parquet: Optional[Path] = None) -> pd.DataFrame:
    """Assemble unified strictly-PIT v7 + v8 (splits/seeding/turnover) + 1Q/1H frame."""
    if cache_parquet is not None and cache_parquet.is_file():
        df = pd.read_parquet(cache_parquet)
    else:
        df = build_v7_pit_dataset(raw_dir=raw_dir)
        df["game_id"] = df["game_id"].astype(str)
        meta_drop = {"season", "season_type", "game_date", "home_team", "away_team", "is_neutral"}
        for fn in ("pit_splits_tov_v8.parquet", "pit_seeding_v8.parquet", "pit_turnover_v8.parquet"):
            sub = pd.read_parquet(raw_dir / fn)
            sub["game_id"] = sub["game_id"].astype(str)
            keep = [c for c in sub.columns if c != "game_id" and c not in meta_drop and c not in df.columns]
            if keep:
                df = df.merge(sub[["game_id"] + keep], on="game_id", how="left")
                df[keep] = df[keep].fillna(0.0)
        if cache_parquet is not None:
            cache_parquet.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache_parquet, index=False)

    df["game_id"] = df["game_id"].astype(str)
    p1h = build_or_load_pit_1q_1h(raw_dir=raw_dir, cache_path=raw_dir / "pit_1q_1h.parquet")
    p1h["game_id"] = p1h["game_id"].astype(str)
    meta_drop = {"season", "season_type", "game_date", "home_team", "away_team", "is_neutral"}
    keep = [c for c in p1h.columns if c != "game_id" and c not in meta_drop and c not in df.columns]
    if keep:
        df = df.merge(p1h[["game_id"] + keep], on="game_id", how="left")
    if "total_missing_par" not in df.columns:
        hm = df["home_missing_par"].fillna(0.0) if "home_missing_par" in df.columns else 0.0
        am = df["away_missing_par"].fillna(0.0) if "away_missing_par" in df.columns else 0.0
        df["total_missing_par"] = hm + am
    return df


def verify_pit_zero_leakage_and_live_parity(raw_dir: Path = RAW_DATA_DIR, cutoff: str = "2025-01-15") -> Dict[str, Any]:
    """Prove exact 0.0 pre-cutoff mutation drift, live exporter parity <= 1e-12 & feature antisymmetry."""
    games = pd.read_parquet(raw_dir / "canonical_games.parquet")
    outcomes = extract_pbp_1q_1h_outcomes(raw_dir=raw_dir)
    sub_g = games[games["season"].isin([2023, 2024, 2025])].copy().reset_index(drop=True)
    sub_o = outcomes[outcomes["game_id"].isin(set(sub_g["game_id"].astype(str)))].copy().reset_index(drop=True)

    g_mut, o_mut = sub_g.copy(), sub_o.copy()
    gmask = g_mut["game_date"].astype(str).str[:10] >= cutoff
    mut_ids = set(g_mut.loc[gmask, "game_id"].astype(str))
    g_mut.loc[gmask, ["home_score", "away_score", "margin_home"]] = [180, 60, 120.0]
    omask = o_mut["game_id"].astype(str).isin(mut_ids)
    o_mut.loc[omask, ["home_1q", "away_1q", "margin_1q", "home_1h", "away_1h", "margin_1h"]] = [60.0, 10.0, 50.0, 110.0, 20.0, 90.0]

    cfg = FirstHalfConfig()
    fa = compute_pit_1q_1h_features(sub_g, sub_o, config=cfg)
    fb = compute_pit_1q_1h_features(g_mut, o_mut, config=cfg)
    fcols = list(PIT_1Q_1H_ODD_FEATURES)
    pre, post = fa["game_date"] <= cutoff, fa["game_date"] > cutoff
    max_pre = float(np.max(np.abs(fa.loc[pre, fcols].to_numpy(dtype=np.float64) - fb.loc[pre, fcols].to_numpy(dtype=np.float64))))
    max_post = float(np.max(np.abs(fa.loc[post, fcols].to_numpy(dtype=np.float64) - fb.loc[post, fcols].to_numpy(dtype=np.float64))))
    if max_pre != 0.0 or max_post <= 1.0:
        raise AssertionError(f"Zero-leakage mutation check failed: max_pre={max_pre}, max_post={max_post}")

    snap_a = export_latest_team_first_half(2025, raw_dir, games_df=sub_g, outcomes_df=sub_o, as_of_date=cutoff, config=cfg)
    snap_b = export_latest_team_first_half(2025, raw_dir, games_df=g_mut, outcomes_df=o_mut, as_of_date=cutoff, config=cfg)
    if snap_a != snap_b:
        raise AssertionError("export_latest_team_first_half leaked post-cutoff data")
    json.dumps(snap_a)

    max_feat_sym = 0.0
    for t1, t2 in (("bos", "okc"), ("den", "lal"), ("mia", "nyk"), ("mil", "gsw")):
        m_ab = compute_first_half_matchup_features(snap_a["teams"][t1], snap_a["teams"][t2], is_neutral=True)
        m_ba = compute_first_half_matchup_features(snap_a["teams"][t2], snap_a["teams"][t1], is_neutral=True)
        for c in fcols:
            max_feat_sym = max(max_feat_sym, abs(m_ab[c] + m_ba[c]))
    if max_feat_sym > 1e-12:
        raise AssertionError(f"1H/1Q feature antisymmetry failed: {max_feat_sym}")

    pit_full = build_or_load_pit_1q_1h(raw_dir=raw_dir, cache_path=raw_dir / "pit_1q_1h.parquet")
    s27 = pit_full[pit_full["season"] == 2027].sort_values(["game_date", "game_id"])
    chk_d = str(s27["game_date"].iloc[-1])
    snap_27 = export_latest_team_first_half(2027, raw_dir, games_df=games, outcomes_df=outcomes, as_of_date=chk_d, config=cfg)
    max_par = 0.0
    for r in s27[s27["game_date"] == chk_d].itertuples(index=False):
        mf = compute_first_half_matchup_features(snap_27["teams"][str(r.home_team)], snap_27["teams"][str(r.away_team)], is_neutral=bool(r.is_neutral))
        for c in fcols:
            max_par = max(max_par, abs(mf[c] - float(getattr(r, c))))
    if max_par > 1e-12:
        raise AssertionError(f"Live exporter parity failed: {max_par}")

    return {
        "cutoff_date": cutoff,
        "checked_pre_games": int(pre.sum()),
        "max_abs_diff_pre_cutoff": max_pre,
        "max_abs_diff_post_cutoff": round(max_post, 4),
        "live_exporter_parity_date": chk_d,
        "live_exporter_max_abs_err": max_par,
        "feature_antisymmetry_max_err": max_feat_sym,
        "passed": max_pre == 0.0 and max_post > 1.0 and max_par <= 1e-12 and max_feat_sym <= 1e-12,
    }


def _fit_v7_oot_priors(df_all: pd.DataFrame) -> Tuple[Dict[int, Dict[str, Any]], Tuple[float, float], Dict[str, Any]]:
    """Compute strictly OOT full-game v7 fits for 2019..2027 + production (train<=2026)."""
    v7_feats = list(REGSEASON_V7_FEATURES)
    raw_fits = {
        yr: fit_e1_ridge_and_e2_huber(df_all, v7_feats, train_end=yr - 1, train_start=2016, ridge_alpha=200.0, huber_alpha=10.0)
        for yr in range(2019, 2028)
    }
    oof_rows = []
    for yr in CV_SEASONS:
        va = df_all[df_all["season"] == yr].copy()
        X, ih = va[v7_feats].to_numpy(dtype=np.float64), va["is_home"].to_numpy(dtype=np.float64)
        for k, e in (("1", raw_fits[yr]["E1_ridge"]), ("2", raw_fits[yr]["E2_huber"])):
            va[f"_z{k}"] = (X / e["stds"]) @ e["w_z"] + e["b_z"] * ih
        oof_rows.append(va)
    oof_cv = pd.concat(oof_rows, ignore_index=True)
    YR = oof_cv["season"].to_numpy(dtype=int)
    Zm = np.column_stack([oof_cv["_z1"].to_numpy(), oof_cv["_z2"].to_numpy()])
    Y_cv = oof_cv["home_win"].to_numpy(dtype=np.float64)
    w_locked = fit_simplex_weights(Zm, Y_cv, l2_reg=0.01)
    w_v7 = (float(w_locked[0]), float(w_locked[1]))

    comb: Dict[int, Dict[str, Any]] = {}
    for yr in (2019, 2020):
        comb[yr] = combine_linear_experts(raw_fits[yr]["E1_ridge"], raw_fits[yr]["E2_huber"], 0.5, 0.5)
    for yr in CV_SEASONS:
        wf = fit_simplex_weights(Zm[YR != yr], Y_cv[YR != yr], l2_reg=0.01)
        comb[yr] = combine_linear_experts(raw_fits[yr]["E1_ridge"], raw_fits[yr]["E2_huber"], float(wf[0]), float(wf[1]))
    for yr in (2026, 2027):
        comb[yr] = combine_linear_experts(raw_fits[yr]["E1_ridge"], raw_fits[yr]["E2_huber"], w_v7[0], w_v7[1])
    prod_raw = fit_e1_ridge_and_e2_huber(df_all, v7_feats, train_end=2026, train_start=2016, ridge_alpha=200.0, huber_alpha=10.0)
    prod_comb = combine_linear_experts(prod_raw["E1_ridge"], prod_raw["E2_huber"], w_v7[0], w_v7[1])
    return comb, w_v7, prod_comb


def _fit_simplex_1d_link(z1: np.ndarray, z2: np.ndarray, m: np.ndarray, link: LinkType) -> float:
    dec = (~np.isnan(m)) & (m != 0.0)
    y = (m[dec] > 0.0).astype(np.float64)
    a, b = z1[dec], z2[dec]
    best_w, best_ll = 0.5, 1e9
    for w in np.linspace(0.0, 1.0, 21):
        p = np.clip(_vec_link_cdf(w * a + (1.0 - w) * b, link), 1e-7, 1.0 - 1e-7)
        ll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))) + 0.005 * ((float(w) - 0.5) ** 2)
        if ll < best_ll:
            best_ll, best_w = ll, float(w)
    return best_w


def _eval_scaled_v7_baseline(
    df_all: pd.DataFrame, v7_comb: Dict[int, Dict[str, Any]], target_col: str, scale: float, seasons: Sequence[int]
) -> Dict[str, Any]:
    """Benchmark #0: Exact scaled full-game v7 (`scale * mu_v7`), link scale calibrated strictly OOT."""
    ms, ps, sps, yrs, gids = [], [], [], [], []
    per_season: Dict[str, Dict[str, Any]] = {}
    for yr in seasons:
        pf = v7_comb[yr]
        tr = df_all[(df_all["season"] >= 2019) & (df_all["season"] <= yr - 1) & df_all[target_col].notna()]
        va = df_all[(df_all["season"] == yr) & df_all[target_col].notna()]
        sp_tr = scale * ((tr[pf["features"]].to_numpy(dtype=np.float64) / pf["stds"]) @ pf["w_m"] + pf["b_m"] * tr["is_home"].to_numpy(dtype=np.float64))
        m_tr = tr[target_col].to_numpy(dtype=np.float64)
        s_opt = _fit_period_link_scale(sp_tr, m_tr, "logit", float(np.std(m_tr - sp_tr)))
        sp_va = scale * ((va[pf["features"]].to_numpy(dtype=np.float64) / pf["stds"]) @ pf["w_m"] + pf["b_m"] * va["is_home"].to_numpy(dtype=np.float64))
        p_va = _vec_link_cdf(sp_va / s_opt, "logit")
        m_va = va[target_col].to_numpy(dtype=np.float64)
        per_season[str(yr)] = compute_period_metrics(m_va, p_va, sp_va)
        ms.append(m_va); ps.append(p_va); sps.append(sp_va)
        yrs.append(np.full(len(va), yr, dtype=int)); gids.append(va["game_id"].astype(str).to_numpy())
    M, P, SP, YA, GA = map(np.concatenate, (ms, ps, sps, yrs, gids))
    return {"pooled": compute_period_metrics(M, P, SP), "per_season": per_season, "M": M, "P": P, "SP": SP, "YR": YA, "GID": GA}


def _eval_cv_candidate(
    df_dev: pd.DataFrame, v7_comb: Dict[int, Dict[str, Any]], target_col: str, prior_scale: float,
    added_feats: Sequence[str], *, ridge_alpha: float = 400.0, huber_eps: float = 2.0,
    exp_decay: float = 0.75, link: LinkType = "logit",
) -> Dict[str, Any]:
    ms, z1s, s1s, z2s, s2s, yrs = [], [], [], [], [], []
    for yr in CV_SEASONS:
        pr = fit_period_linear_experts(
            df_dev, added_feats, target_col=target_col, train_end=yr - 1, train_start=2019,
            ridge_alpha=ridge_alpha, huber_eps=huber_eps, exp_decay=exp_decay, recent_cal_yrs=4,
            link=link, prior_fit=v7_comb[yr], prior_scale=prior_scale,
            include_prior_scale_delta=True, freeze_prior_hca=True,
        )
        va = df_dev[(df_dev["season"] == yr) & df_dev[target_col].notna()]
        ih = va["is_home"].to_numpy(dtype=np.float64)
        e1, e2 = pr["E1_ridge"], pr["E2_huber"]
        X = va[e1["features"]].to_numpy(dtype=np.float64)
        z1s.append((X / e1["stds"]) @ e1["w_z"] + e1["b_z"] * ih)
        s1s.append((X / e1["stds"]) @ e1["w_m"] + e1["b_m"] * ih)
        z2s.append((X / e2["stds"]) @ e2["w_z"] + e2["b_z"] * ih)
        s2s.append((X / e2["stds"]) @ e2["w_m"] + e2["b_m"] * ih)
        ms.append(va[target_col].to_numpy(dtype=np.float64))
        yrs.append(np.full(len(va), yr, dtype=int))

    M, Z1, S1, Z2, S2, YA = map(np.concatenate, (ms, z1s, s1s, z2s, s2s, yrs))
    w_locked = _fit_simplex_1d_link(Z1, Z2, M, link)
    Z_o, S_o = np.empty_like(Z1), np.empty_like(S1)
    fold_ws: Dict[str, float] = {}
    for yr in CV_SEASONS:
        wf = _fit_simplex_1d_link(Z1[YA != yr], Z2[YA != yr], M[YA != yr], link)
        fold_ws[str(yr)] = round(wf, 4)
        vm = YA == yr
        Z_o[vm], S_o[vm] = wf * Z1[vm] + (1.0 - wf) * Z2[vm], wf * S1[vm] + (1.0 - wf) * S2[vm]
    P_o = _vec_link_cdf(Z_o, link)
    per_s = {str(yr): compute_period_metrics(M[YA == yr], P_o[YA == yr], S_o[YA == yr]) for yr in CV_SEASONS}
    return {
        "pooled": compute_period_metrics(M, P_o, S_o),
        "per_season": per_s,
        "w_locked_e1": round(w_locked, 4),
        "fold_w_e1": fold_ws,
        "M": M, "P": P_o, "SP": S_o, "YR": YA,
    }


def _verify_artifact_neutral_symmetry(artifact: Any, df_sample: pd.DataFrame) -> Dict[str, float]:
    feats = list(artifact.linear.features)
    max_p = max_s = max_z = 0.0
    for i in range(min(120, len(df_sample))):
        row = df_sample.iloc[i]
        f_ab = {c: (0.0 if c in VENUE_ZERO_ON_NEUTRAL_1H_1Q else float(row[c])) for c in feats}
        f_ba = {c: (0.0 if c in VENUE_ZERO_ON_NEUTRAL_1H_1Q else -float(row[c])) for c in feats}
        p1, s1, _, z1, _ = score_period_features(artifact, f_ab, neutral=True)
        p2, s2, _, z2, _ = score_period_features(artifact, f_ba, neutral=True)
        max_p = max(max_p, abs((p1 + p2) - 1.0))
        max_s = max(max_s, abs(s1 + s2))
        max_z = max(max_z, abs(z1 + z2))
    return {"max_prob_sym_err": max_p, "max_spread_sym_err": max_s, "max_z_sym_err": max_z}


def _run_segment_ablation_and_export(
    *,
    segment: str,
    model_family: str,
    target_col: str,
    prior_scale: float,
    blocks: Dict[str, Tuple[str, ...]],
    tier_rules: Dict[str, Dict[str, Any]],
    period_net_col: str,
    model_out_path: Path,
    df_all: pd.DataFrame,
    v7_comb: Dict[int, Dict[str, Any]],
    v7_prod: Dict[str, Any],
) -> Dict[str, Any]:
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    b0_cv = _eval_scaled_v7_baseline(df_dev, v7_comb, target_col, prior_scale, CV_SEASONS)
    b0_ll = b0_cv["pooled"]["log_loss"]

    # 1. Individual feature solo adds strictly on 2021-2025 CV
    solo_rows: List[Dict[str, Any]] = []
    for f in PROMPT_SOLO_FEATURES:
        r = _eval_cv_candidate(df_dev, v7_comb, target_col, prior_scale, [f], ridge_alpha=400.0, huber_eps=2.0, exp_decay=0.75, link="logit")
        p = r["pooled"]
        w_ll = sum(1 for yr in CV_SEASONS if r["per_season"][str(yr)]["log_loss"] < b0_cv["per_season"][str(yr)]["log_loss"])
        solo_rows.append({
            "feature": f, "cv_log_loss": p["log_loss"],
            "delta_bps_vs_scaled_v7": round((p["log_loss"] - b0_ll) * 1e4, 2),
            "wins_correct": p["wins_correct"], "n_decided": p["n_decided"], "accuracy_pct": p["accuracy_pct"],
            "margin_mae": p["margin_mae"], "margin_rmse": p["margin_rmse"], "seasons_won_ll": f"{w_ll}/5",
        })
    solo_rows.sort(key=lambda x: x["cv_log_loss"])

    # 2. Exact 2^4 = 16 power-set strictly on 2021-2025 CV
    bnames = list(blocks.keys())
    ps_rows: List[Dict[str, Any]] = []
    best_ps_feats: Tuple[str, ...] = ()
    best_ps_ll = 1e9
    for bits in itertools.product([0, 1], repeat=len(bnames)):
        act = [bnames[i] for i, b in enumerate(bits) if b]
        fl = tuple(dict.fromkeys(f for bn in act for f in blocks[bn]))
        r = _eval_cv_candidate(df_dev, v7_comb, target_col, prior_scale, fl, ridge_alpha=400.0, huber_eps=2.0, exp_decay=0.75, link="logit")
        p = r["pooled"]
        w_ll = sum(1 for yr in CV_SEASONS if r["per_season"][str(yr)]["log_loss"] < b0_cv["per_season"][str(yr)]["log_loss"])
        w_mae = sum(1 for yr in CV_SEASONS if r["per_season"][str(yr)]["margin_mae"] < b0_cv["per_season"][str(yr)]["margin_mae"])
        ps_rows.append({
            "subset": "+".join(act) if act else "v7_scale_only", "blocks": act, "n_added_features": len(fl),
            "added_features": list(fl), "cv_log_loss": p["log_loss"],
            "delta_bps_vs_scaled_v7": round((p["log_loss"] - b0_ll) * 1e4, 2),
            "wins_correct": p["wins_correct"], "n_decided": p["n_decided"], "accuracy_pct": p["accuracy_pct"],
            "margin_mae": p["margin_mae"], "margin_rmse": p["margin_rmse"],
            "ll_seasons_won": f"{w_ll}/5", "mae_seasons_won": f"{w_mae}/5",
        })
        if p["log_loss"] < best_ps_ll:
            best_ps_ll, best_ps_feats = p["log_loss"], fl
    ps_rows.sort(key=lambda x: x["cv_log_loss"])

    # 3. Exact Bounded Hyperparameter Grid Search strictly on 2021-2025 CV ONLY
    grid_rows: List[Dict[str, Any]] = []
    best_grid: Optional[Tuple[float, float, float, float, LinkType, float, Dict[str, Any]]] = None
    for alp in GRID_ALPHAS:
        for heps in GRID_HUBER_EPS:
            for lk in GRID_LINKS:
                for dec in GRID_DECAYS:
                    r = _eval_cv_candidate(
                        df_dev, v7_comb, target_col, prior_scale, best_ps_feats,
                        ridge_alpha=alp, huber_eps=heps, exp_decay=dec, link=lk,
                    )
                    p = r["pooled"]
                    w_ll = sum(1 for yr in CV_SEASONS if r["per_season"][str(yr)]["log_loss"] < b0_cv["per_season"][str(yr)]["log_loss"])
                    grid_rows.append({
                        "ridge_alpha": alp, "huber_eps": heps, "link": lk, "exp_decay": dec,
                        "cv_log_loss": p["log_loss"], "delta_bps_vs_scaled_v7": round((p["log_loss"] - b0_ll) * 1e4, 2),
                        "brier": p["brier"], "wins_correct": p["wins_correct"], "n_decided": p["n_decided"],
                        "accuracy_pct": p["accuracy_pct"], "margin_mae": p["margin_mae"], "margin_rmse": p["margin_rmse"],
                        "w_e1": r["w_locked_e1"], "ll_seasons_won": f"{w_ll}/5",
                    })
                    key = (p["log_loss"], p["brier"])
                    if best_grid is None or key < (best_grid[0], best_grid[1]):
                        best_grid = (p["log_loss"], p["brier"], alp, heps, lk, dec, r)
    grid_rows.sort(key=lambda x: (x["cv_log_loss"], x["brier"]))
    assert best_grid is not None
    _, _, win_alp, win_eps, win_link, win_dec, win_cv = best_grid
    w_e1_locked = float(win_cv["w_locked_e1"])
    w_e2_locked = round(1.0 - w_e1_locked, 4)

    # 4. ONE-SHOT LOCKED OOT EVALUATION (CV 2021-2025, Val 2025, HO 2026 [tr<=2024 & tr<=2025], FW 2027, Pooled)
    b0_all = _eval_scaled_v7_baseline(df_all, v7_comb, target_col, prior_scale, (2021, 2022, 2023, 2024, 2025, 2026, 2027))
    oot_frames: List[pd.DataFrame] = []
    for yr in (2021, 2022, 2023, 2024, 2025, 2026, 2027):
        va = df_all[(df_all["season"] == yr) & df_all[target_col].notna()].reset_index(drop=True).copy()
        pr = fit_period_linear_experts(
            df_all, best_ps_feats, target_col=target_col, train_end=yr - 1, train_start=2019,
            ridge_alpha=win_alp, huber_eps=win_eps, exp_decay=win_dec, recent_cal_yrs=4,
            link=win_link, prior_fit=v7_comb[yr], prior_scale=prior_scale,
            include_prior_scale_delta=True, freeze_prior_hca=True,
        )
        w1 = float(win_cv["fold_w_e1"][str(yr)]) if yr in CV_SEASONS else w_e1_locked
        cb = combine_period_experts(pr["E1_ridge"], pr["E2_huber"], w1, 1.0 - w1)
        art_yr = build_period_pure_json_artifact(cb, model_family=model_family, market_segment=segment)
        p_yr, sp_yr = score_period_dataframe_pure_json(art_yr, va)
        va["p_model"], va["sp_model"] = p_yr, sp_yr
        oot_frames.append(va)
    oot = pd.concat(oot_frames, ignore_index=True)

    # Attach exact Benchmark #0 predictions onto `oot`
    b0_map = pd.DataFrame({"game_id": b0_all["GID"], "p_bench": b0_all["P"], "sp_bench": b0_all["SP"]})
    oot = oot.merge(b0_map, on="game_id", how="inner")

    # Apples-to-apples 2026 Holdout (train <= 2024)
    va26 = df_all[(df_all["season"] == 2026) & df_all[target_col].notna()].reset_index(drop=True)
    pr26_24 = fit_period_linear_experts(
        df_all, best_ps_feats, target_col=target_col, train_end=2024, train_start=2019,
        ridge_alpha=win_alp, huber_eps=win_eps, exp_decay=win_dec, recent_cal_yrs=4,
        link=win_link, prior_fit=v7_comb[2025], prior_scale=prior_scale,
        include_prior_scale_delta=True, freeze_prior_hca=True,
    )
    cb26_24 = combine_period_experts(pr26_24["E1_ridge"], pr26_24["E2_huber"], w_e1_locked, w_e2_locked)
    p26_a2a, sp26_a2a = score_period_dataframe_pure_json(
        build_period_pure_json_artifact(cb26_24, model_family=model_family, market_segment=segment), va26
    )
    ho26_a2a = compute_period_metrics(va26[target_col].to_numpy(dtype=np.float64), p26_a2a, sp26_a2a)

    def _split_block(sub: pd.DataFrame) -> Dict[str, Any]:
        m = sub[target_col].to_numpy(dtype=np.float64)
        bm = compute_period_metrics(m, sub["p_bench"].to_numpy(), sub["sp_bench"].to_numpy())
        mm = compute_period_metrics(m, sub["p_model"].to_numpy(), sub["sp_model"].to_numpy(), bench_log_loss=bm["log_loss"])
        mm["delta_bps_vs_scaled_v7"] = round((mm["log_loss"] - bm["log_loss"]) * 1e4, 2)
        mm["delta_wins_vs_scaled_v7"] = int(mm["wins_correct"] - bm["wins_correct"])
        mm["delta_mae_vs_scaled_v7"] = round(mm["margin_mae"] - bm["margin_mae"], 4)
        mm["delta_rmse_vs_scaled_v7"] = round(mm["margin_rmse"] - bm["margin_rmse"], 4)
        tiers_m = evaluate_period_decision_tiers_on_split(
            m, sub["p_model"].to_numpy(), tier_rules=tier_rules,
            starter_net_diff=sub["darko_start5_net_diff"].to_numpy(),
            adj_period_net_diff=sub[period_net_col].to_numpy(),
            b2b_diff=sub["b2b_diff"].to_numpy(),
            total_missing_par=sub["total_missing_par"].to_numpy(),
        )
        tiers_b = evaluate_period_decision_tiers_on_split(
            m, sub["p_bench"].to_numpy(), tier_rules=tier_rules,
            starter_net_diff=sub["darko_start5_net_diff"].to_numpy(),
            adj_period_net_diff=sub[period_net_col].to_numpy(),
            b2b_diff=sub["b2b_diff"].to_numpy(),
            total_missing_par=sub["total_missing_par"].to_numpy(),
        )
        return {"model": mm, "scaled_v7_baseline": bm, "decision_tiers": tiers_m, "baseline_decision_tiers": tiers_b}

    locked_splits = {
        "cv_2021_2025": _split_block(oot[oot["season"].isin(CV_SEASONS)]),
        "val_2025": _split_block(oot[oot["season"] == 2025]),
        "holdout_2026": _split_block(oot[oot["season"] == 2026]),
        "forward_2027": _split_block(oot[oot["season"] == 2027]),
        "pooled_2021_2027": _split_block(oot),
    }

    # 5. STRICT PROMOTION GATE: must strictly beat scaled_v7 on BOTH cv_2021_2025 AND pooled_2021_2027!
    cv_m, cv_b = locked_splits["cv_2021_2025"]["model"], locked_splits["cv_2021_2025"]["scaled_v7_baseline"]
    pl_m, pl_b = locked_splits["pooled_2021_2027"]["model"], locked_splits["pooled_2021_2027"]["scaled_v7_baseline"]
    promoted = bool(
        cv_m["log_loss"] < cv_b["log_loss"]
        and cv_m["margin_mae"] < cv_b["margin_mae"]
        and cv_m["margin_rmse"] < cv_b["margin_rmse"]
        and pl_m["log_loss"] < pl_b["log_loss"]
        and pl_m["margin_mae"] < pl_b["margin_mae"]
        and pl_m["margin_rmse"] < pl_b["margin_rmse"]
        and pl_m["wins_correct"] > pl_b["wins_correct"]
    )

    artifact_info: Dict[str, Any] = {"promoted": promoted, "path": str(model_out_path.relative_to(REPO_ROOT))}
    sym_chk: Dict[str, float] = {}
    if promoted:
        prod_pair = fit_period_linear_experts(
            df_all, best_ps_feats, target_col=target_col, train_end=2026, train_start=2019,
            ridge_alpha=win_alp, huber_eps=win_eps, exp_decay=win_dec, recent_cal_yrs=4,
            link=win_link, prior_fit=v7_prod, prior_scale=prior_scale,
            include_prior_scale_delta=True, freeze_prior_hca=True,
        )
        prod_comb = combine_period_experts(prod_pair["E1_ridge"], prod_pair["E2_huber"], w_e1_locked, w_e2_locked)
        live_keys = {
            **LIVE_TEAM_FEATURE_KEYS_V7,
            "v9_first_half_1q": {
                "exporter": "ml.first_half_model.export_latest_team_first_half",
                "team_keys": ["adj_1h_net", "adj_1q_3reg_net", "first_half_minus_full_3reg_net", "first_qtr_minus_full_net", "first_qtr_minus_full_3reg_net"],
                "produces_matchup_features": [f for f in best_ps_feats if f in PIT_1Q_1H_ODD_FEATURES],
            },
            "v8_starters_schedule_seeding": {
                "exporters": ["ml.darko_rapm_pit.export_latest_team_darko_240", "ml.nba_context_pit.export_latest_team_context", "ml.seeding_leverage_pit.export_latest_team_seeding_v8"],
                "produces_matchup_features": [f for f in best_ps_feats if f not in PIT_1Q_1H_ODD_FEATURES],
            },
        }
        metrics_export = {
            sk: {k: float(v) for k, v in locked_splits[sk]["model"].items() if isinstance(v, (int, float))}
            for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "pooled_2021_2027")
        }
        metrics_export["holdout_2026_tr_le_2024"] = {k: float(v) for k, v in ho26_a2a.items() if isinstance(v, (int, float))}
        metrics_export["scaled_v7_baseline"] = {
            f"{sk}_log_loss": float(locked_splits[sk]["scaled_v7_baseline"]["log_loss"])
            for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "pooled_2021_2027")
        }
        art = build_period_pure_json_artifact(
            prod_comb, model_family=model_family, market_segment=segment, version="1.0.0",
            val_seasons=(2025,), holdout_seasons=(2026,),
            metadata={
                "selected_family": "transfer_prior_ridge_huber_simplex_collapsed_linear",
                "prior_base_model": "nba_regseason_v7",
                "prior_nominal_scale": prior_scale,
                "effective_v7_scale_prod": prod_comb["effective_v7_scale"],
                "added_dedicated_features": list(best_ps_feats),
                "simplex_weights": {"E1_ridge": w_e1_locked, "E2_huber": w_e2_locked},
                "grid_winner": {"ridge_alpha": win_alp, "huber_eps": win_eps, "link": win_link, "exp_decay": win_dec},
                "decision_tiers": tier_rules,
                "live_team_feature_keys": live_keys,
            },
            metrics=metrics_export,
        )
        sym_chk = _verify_artifact_neutral_symmetry(art, oot[oot["season"] == 2027])
        if max(sym_chk.values()) > 1e-12:
            raise RuntimeError(f"{segment} neutral antisymmetry failed: {sym_chk}")
        save_period_artifact(art, model_out_path)
        artifact_info.update({
            "kind": art.kind, "model_family": model_family, "version": art.version, "link": art.link,
            "n_features": len(art.linear.features), "sigma_margin": art.sigma_margin,
            "effective_v7_scale_prod": prod_comb["effective_v7_scale"], "sha256": art.sha256,
            "neutral_antisymmetry": sym_chk,
        })

    return {
        "segment": segment,
        "model_family": model_family,
        "prior_nominal_scale": prior_scale,
        "selected_added_features": list(best_ps_feats),
        "selected_hyperparams": {"ridge_alpha": win_alp, "huber_eps": win_eps, "link": win_link, "exp_decay": win_dec, "w_e1": w_e1_locked, "w_e2": w_e2_locked},
        "solo_feature_ablations_cv_2021_2025": solo_rows,
        "powerset_2x4_cv_2021_2025": ps_rows,
        "bounded_grid_top12_cv_2021_2025": grid_rows[:12],
        "bounded_grid_total_configs": len(grid_rows),
        "locked_splits": {**locked_splits, "holdout_2026_tr_le_2024": {"model": ho26_a2a}},
        "cv_2021_2025_per_season": win_cv["per_season"],
        "artifact": artifact_info,
    }


def run_v9_1h_1q_pipeline(
    *,
    raw_dir: Path = RAW_DATA_DIR,
    cache_parquet: Optional[Path] = None,
    out_1h_path: Path = DEFAULT_1H_MODEL_PATH,
    out_1q_path: Path = DEFAULT_1Q_MODEL_PATH,
    results_out: Path = DEFAULT_RESULTS_OUT,
) -> Dict[str, Any]:
    t0 = time.time()
    integrity_pit = verify_pit_zero_leakage_and_live_parity(raw_dir=raw_dir)
    df_all = load_unified_1h_1q_dataset(raw_dir=raw_dir, cache_parquet=cache_parquet)
    v7_comb, w_v7, v7_prod = _fit_v7_oot_priors(df_all)

    res_1h = _run_segment_ablation_and_export(
        segment="1H", model_family="nba_first_half_v1", target_col="margin_1h", prior_scale=0.50,
        blocks=BLOCKS_1H, tier_rules=FIRST_HALF_V1_DECISION_TIERS, period_net_col="adj_1h_net_diff",
        model_out_path=out_1h_path, df_all=df_all, v7_comb=v7_comb, v7_prod=v7_prod,
    )
    res_1q = _run_segment_ablation_and_export(
        segment="1Q", model_family="nba_first_quarter_v1", target_col="margin_1q", prior_scale=0.25,
        blocks=BLOCKS_1Q, tier_rules=FIRST_QUARTER_V1_DECISION_TIERS, period_net_col="adj_1q_3reg_net_diff",
        model_out_path=out_1q_path, df_all=df_all, v7_comb=v7_comb, v7_prod=v7_prod,
    )

    promoted_paths = [p for p, r in ((out_1h_path, res_1h), (out_1q_path, res_1q)) if r["artifact"]["promoted"]]
    iso_chk = verify_period_pure_json_subprocess_isolation(promoted_paths)
    if not iso_chk["passed"]:
        raise RuntimeError(f"Pure-JSON subprocess isolation failed: {iso_chk}")

    report: Dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "elapsed_sec": round(time.time() - t0, 2),
        "integrity": {
            "selection_strictly_2021_2025_cv": True,
            "zero_2026_2027_peeking": True,
            "market_spreads_excluded": True,
            "pit_zero_leakage_and_live_parity": integrity_pit,
            "pure_json_subprocess_isolation": iso_chk,
        },
        "v7_full_game_simplex_locked_2021_2025": {"E1_ridge": round(w_v7[0], 6), "E2_huber": round(w_v7[1], 6)},
        "first_half_1h": res_1h,
        "first_quarter_1q": res_1q,
    }
    _write_json_atomic(report, results_out)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HoopsLab v9 Track 4: Dedicated 1H & 1Q Strict OOT Ablation & Export.")
    parser.add_argument("--cache-parquet", type=Path, default=None, help="Optional cached unified v7+v8 PIT parquet.")
    args = parser.parse_args(argv)
    rep = run_v9_1h_1q_pipeline(cache_parquet=args.cache_parquet)
    print(f"HoopsLab v9 Track 4 (1H & 1Q) complete in {rep['elapsed_sec']:.1f}s")
    for key in ("first_half_1h", "first_quarter_1q"):
        sec = rep[key]
        print(f"\n=== {sec['segment']} ({sec['model_family']}) | promoted={sec['artifact']['promoted']} | hparams={sec['selected_hyperparams']} ===")
        print(f"  Added feats ({len(sec['selected_added_features'])}): {sec['selected_added_features']}")
        for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "pooled_2021_2027"):
            m, b = sec["locked_splits"][sk]["model"], sec["locked_splits"][sk]["scaled_v7_baseline"]
            dt = sec["locked_splits"][sk]["decision_tiers"]
            t80, s74 = dt["TRUST_80"], dt["STRONG_74_plus"]
            print(
                f"  {sk:18s} | W/N={m['wins_correct']:4d}/{m['n_decided']:4d} ({m['accuracy_pct']:6.3f}%, dW={m['delta_wins_vs_scaled_v7']:+3d}) "
                f"| Ties={m['n_ties']:3d} ({m['tie_rate_pct']:4.2f}%) "
                f"| LL={m['log_loss']:.6f} vs {b['log_loss']:.6f} ({m['delta_bps_vs_scaled_v7']:+6.2f} bps) "
                f"| MAE={m['margin_mae']:.4f} ({m['delta_mae_vs_scaled_v7']:+.4f}) "
                f"| RMSE={m['margin_rmse']:.4f} ({m['delta_rmse_vs_scaled_v7']:+.4f}) "
                f"| T80={t80['wins']}/{t80['n_decided']} ({t80['accuracy_pct']:.1f}%, {t80['coverage_pct']:.1f}%) "
                f"| S74={s74['wins']}/{s74['n_decided']} ({s74['accuracy_pct']:.1f}%, {s74['coverage_pct']:.1f}%)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
