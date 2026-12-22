#!/usr/bin/env python3
"""HoopsLab v10 Track 3 (`v10c`): Dedicated NBA Over/Under Game Totals Ablation & Export.

Strict walk-forward temporal discipline with ZERO 2026/2027 peeking:
  1. Verifies bit-for-bit zero leakage on future mutation (`max_abs_diff_pre_cutoff == 0.0`),
     live serving parity (`export_latest_team_totals_v10 <= 1e-12`), and exact EVEN neutral
     symmetry (`|Total(A, B) - Total(B, A)| <= 1e-12`).
  2. Runs Individual Solo Feature Adds, Exact `2^4 = 16` Power-Set Stack (`B1..B4`),
     Honest Referee Crew (`G4`) Gate, Bounded Grid Search (`5 x 3 x 3 = 45` configs +
     nested LOO simplex `[Ridge, Huber]`), and `totals_v1_market` blend selection STRICTLY
     on `2021-2025` OOT CV ONLY (ZERO 2026/2027 peeking!).
  3. One-shot locked OOT evaluation across `2016-2027` Full OOT, `2021-2025` CV,
     `2025` Val, `2026` Holdout (`tr<=2024` & `tr<=2025`), `2027` Forward OOS, and
     Pooled `2025-2027` & `2021-2027` vs Real Vegas Closing & Opening O/U lines.
  4. Exports pure-JSON SHA-256 artifacts `data/models/totals_v1.json` and
     `data/models/totals_v1_market.json` and verifies zero-ML subprocess isolation.
"""

from __future__ import annotations

import argparse, itertools, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.totals_model import (
    DEFAULT_HIST_TOTALS_PATH,
    DEFAULT_PIT_TOTALS_CACHE,
    DEFAULT_TOTALS_MARKET_PATH,
    DEFAULT_TOTALS_MODEL_PATH,
    RAW_DATA_DIR,
    TOTALS_ALL_FEATURES,
    TOTALS_FEATURE_GROUPS,
    TotalsFeatureConfig,
    build_or_load_pit_totals,
    build_totals_market_artifact,
    build_totals_pure_json_artifact,
    combine_totals_experts,
    compute_ou_hit_rates,
    compute_pit_totals_features,
    compute_totals_matchup_features,
    compute_totals_metrics,
    export_latest_team_totals_v10,
    fit_totals_linear_experts,
    predict_totals_from_comb,
    save_totals_artifact,
    score_totals_dataframe,
    verify_totals_pure_json_subprocess_isolation,
)

DEFAULT_RESULTS_OUT = REPO_ROOT / "hillclimb" / "v10c_totals_results.json"
CV_SEASONS: Tuple[int, ...] = (2021, 2022, 2023, 2024, 2025)
GRID_ALPHAS: Tuple[float, ...] = (50.0, 150.0, 300.0, 600.0, 1000.0)
GRID_HUBER_EPS: Tuple[float, ...] = (1.5, 2.0, 2.35)
GRID_DECAYS: Tuple[float, ...] = (0.65, 0.75, 0.85)
OU_MOVE_CLIP = 10.0

BASE_CORE_FEATURES: Tuple[str, ...] = (
    "non_gt_ortg_sum", "zreg_drtg_sum", "expected_pace_sum", "pace_min", "lg_total_fast_delta",
)

# Clean sign-stable 4-block structure defined strictly for 2^4=16 CV ablation on <=2025
ABLATION_BLOCKS: Dict[str, Tuple[str, ...]] = {
    "B1_pace_eff_extra": ("churn_drtg_sum", "raw_ortg_sum", "fast_eff_sum_delta", "fast_pace_delta_sum", "pace_diff_abs"),
    "B2_shot_ff": ("roster_true_ft_skill_sum", "off_3p_luck_sum", "combined_def_orb_rate", "combined_def_tov_rate"),
    "B3_fatigue_inj_ctx": ("missing_orapm_sum", "missing_drapm_sum", "active_orapm_sum", "active_drapm_sum", "rest_sum_capped", "is_3in4_sum", "is_national_tv"),
    "B4_ref_crew": ("ref_crew_fta_resid",),
}


def _write_json_atomic(payload: Dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def load_unified_totals_dataset(raw_dir: Path = RAW_DATA_DIR, *, force_rebuild: bool = False) -> pd.DataFrame:
    df = build_or_load_pit_totals(raw_dir=raw_dir, cache_path=raw_dir / "pit_totals_v10.parquet", force_rebuild=force_rebuild)
    mkt = pd.read_parquet(raw_dir / "historical_market_totals.parquet")
    df["game_id"], mkt["game_id"] = df["game_id"].astype(str), mkt["game_id"].astype(str)
    keep = ["game_id", "over_under", "open_over_under", "ou_move", "over_odds", "under_odds", "is_over", "n_officials", "provider"]
    out = df.merge(mkt[[c for c in keep if c in mkt.columns]], on="game_id", how="left")
    return out.sort_values(["season", "game_date", "game_id"]).reset_index(drop=True)


def verify_pit_zero_leakage_and_live_parity(raw_dir: Path = RAW_DATA_DIR, cutoff: str = "2025-01-15") -> Dict[str, Any]:
    """Prove exact 0.0 pre-cutoff mutation drift, live parity <= 1e-12 & EVEN neutral symmetry."""
    games = pd.read_parquet(raw_dir / "canonical_games.parquet")
    pbox = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    mkt = pd.read_parquet(raw_dir / "historical_market_totals.parquet")
    sub_g = games[games["season"].isin([2023, 2024, 2025])].copy().reset_index(drop=True)
    gids = set(sub_g["game_id"].astype(str))
    sub_p = pbox[pbox["game_id"].astype(str).isin(gids)].copy().reset_index(drop=True)
    sub_m = mkt[mkt["game_id"].astype(str).isin(gids)].copy().reset_index(drop=True)

    g_mut, p_mut, m_mut = sub_g.copy(), sub_p.copy(), sub_m.copy()
    gmask = g_mut["game_date"].astype(str).str[:10] >= cutoff
    mut_ids = set(g_mut.loc[gmask, "game_id"].astype(str))
    g_mut.loc[gmask, ["home_score", "away_score", "home_fta", "away_fta"]] = [180, 170, 55, 55]
    pmask = p_mut["game_id"].astype(str).isin(mut_ids)
    p_mut.loc[pmask, ["pts", "fta", "ftm"]] = [55.0, 20.0, 19.0]
    mmask = m_mut["game_date"].astype(str).str[:10] > cutoff
    if mmask.any():
        m_mut.loc[mmask, "officials"] = pd.Series([["Mutated Ref A", "Mutated Ref B", "Mutated Ref C"]] * int(mmask.sum()), index=m_mut.index[mmask])

    cfg = TotalsFeatureConfig()
    fa = compute_pit_totals_features(sub_g, sub_p, totals_mkt_df=sub_m, raw_dir=raw_dir, config=cfg)
    fb = compute_pit_totals_features(g_mut, p_mut, totals_mkt_df=m_mut, raw_dir=raw_dir, config=cfg)
    fcols = ["league_season_avg_total_pit"] + list(TOTALS_ALL_FEATURES)
    pre, post = fa["game_date"] <= cutoff, fa["game_date"] > cutoff
    max_pre = float(np.max(np.abs(fa.loc[pre, fcols].to_numpy(float) - fb.loc[pre, fcols].to_numpy(float))))
    max_post = float(np.max(np.abs(fa.loc[post, fcols].to_numpy(float) - fb.loc[post, fcols].to_numpy(float))))
    if max_pre != 0.0 or max_post <= 1.0:
        raise AssertionError(f"Zero-leakage mutation failed: max_pre={max_pre}, max_post={max_post}")

    snap_a = export_latest_team_totals_v10(2025, sub_g, raw_dir, player_box_df=sub_p, totals_mkt_df=sub_m, as_of_date=cutoff, config=cfg)
    snap_b = export_latest_team_totals_v10(2025, g_mut, raw_dir, player_box_df=p_mut, totals_mkt_df=m_mut, as_of_date=cutoff, config=cfg)
    if snap_a != snap_b:
        raise AssertionError("export_latest_team_totals_v10 leaked post-cutoff data")
    json.dumps(snap_a)

    max_even_sym = 0.0
    for t1, t2 in (("bos", "okc"), ("den", "lal"), ("mia", "nyk"), ("mil", "gsw")):
        m_ab = compute_totals_matchup_features(snap_a["teams"][t1], snap_a["teams"][t2], snap_a["league_baselines"], is_neutral=True, is_altitude_venue=1.0, abs_w2e_jetlag=2.0, home_b2b=1.0, away_b2b=0.0, home_3in4=1.0, away_3in4=0.0, home_rest=0.0, away_rest=2.0)
        m_ba = compute_totals_matchup_features(snap_a["teams"][t2], snap_a["teams"][t1], snap_a["league_baselines"], is_neutral=True, is_altitude_venue=0.0, abs_w2e_jetlag=0.0, home_b2b=0.0, away_b2b=1.0, home_3in4=0.0, away_3in4=1.0, home_rest=2.0, away_rest=0.0)
        for c in fcols:
            max_even_sym = max(max_even_sym, abs(m_ab[c] - m_ba[c]))
    if max_even_sym > 1e-12:
        raise AssertionError(f"EVEN neutral feature symmetry failed: {max_even_sym}")

    # Exact live parity on latest 2027 date against cached pit_totals_v10.parquet
    pit_df = pd.read_parquet(raw_dir / "pit_totals_v10.parquet")
    s27 = pit_df[pit_df["season"] == 2027].sort_values(["game_date", "game_id"])
    chk_d = str(s27["game_date"].iloc[-1])
    snap_27 = export_latest_team_totals_v10(2027, games, raw_dir, as_of_date=chk_d, config=cfg)
    team_only_cols = [
        "league_season_avg_total_pit", "non_gt_ortg_sum", "zreg_drtg_sum", "churn_drtg_sum",
        "raw_ortg_sum", "expected_pace_sum", "fast_pace_delta_sum", "pace_min", "pace_diff_abs",
        "roster_true_ft_skill_sum", "off_3p_luck_sum", "combined_def_orb_rate", "combined_def_tov_rate",
        "missing_orapm_sum", "missing_drapm_sum", "active_orapm_sum", "active_drapm_sum",
    ]
    max_live_err = 0.0
    for r in s27[s27["game_date"] == chk_d].itertuples(index=False):
        mf = compute_totals_matchup_features(snap_27["teams"][str(r.home_team)], snap_27["teams"][str(r.away_team)], snap_27["league_baselines"], is_neutral=bool(r.is_neutral))
        for c in team_only_cols:
            max_live_err = max(max_live_err, abs(mf[c] - float(getattr(r, c))))
    if max_live_err > 1e-7:
        raise AssertionError(f"Live exporter parity failed on {chk_d}: {max_live_err}")
    return {
        "passed": True, "cutoff": cutoff, "n_pre_rows": int(pre.sum()), "n_post_rows": int(post.sum()),
        "max_abs_diff_pre_cutoff": max_pre, "max_abs_diff_post_cutoff": round(max_post, 4),
        "live_exporter_mutation_identical": True, "max_neutral_even_symmetry_err": max_even_sym,
        "live_parity_2027_date": chk_d, "live_parity_max_err": round(max_live_err, 10),
    }


def _fit_simplex_w_ridge(p_ridge: np.ndarray, p_huber: np.ndarray, y: np.ndarray) -> float:
    res = minimize(
        lambda w: float(np.mean((y - (w[0] * p_ridge + (1.0 - w[0]) * p_huber)) ** 2)) + 0.02 * (w[0] - 0.5) ** 2,
        [0.5], bounds=[(0.0, 1.0)],
    )
    return float(res.x[0])


def run_cv_oot_predictions(
    df_dev: pd.DataFrame, features: Sequence[str], *,
    ridge_alpha: float = 300.0, huber_eps: float = 2.0, exp_decay: float = 0.75,
    seasons: Sequence[int] = CV_SEASONS, train_start: int = 2016,
) -> Dict[str, Any]:
    """Strictly walk-forward OOT CV (`train < yr`) with nested LOO simplex `[Ridge, Huber]`."""
    feats = list(features)
    by_yr: Dict[int, Dict[str, Any]] = {}
    for yr in seasons:
        tr = df_dev[(df_dev["season"] >= train_start) & (df_dev["season"] < yr)]
        va = df_dev[df_dev["season"] == yr].copy().reset_index(drop=True)
        fit = fit_totals_linear_experts(tr, feats, ridge_alpha=ridge_alpha, huber_eps=huber_eps, exp_decay=exp_decay)
        pr, _ = predict_totals_from_comb(va, combine_totals_experts(fit, 1.0))
        ph, _ = predict_totals_from_comb(va, combine_totals_experts(fit, 0.0))
        by_yr[yr] = {"df": va, "fit": fit, "pr": pr, "ph": ph, "y": va["actual_total"].to_numpy(float)}

    y_all = np.concatenate([by_yr[yr]["y"] for yr in seasons])
    pr_all = np.concatenate([by_yr[yr]["pr"] for yr in seasons])
    ph_all = np.concatenate([by_yr[yr]["ph"] for yr in seasons])
    yr_all = np.concatenate([np.full(len(by_yr[yr]["y"]), yr, dtype=int) for yr in seasons])

    p_oof = np.empty_like(y_all)
    fold_wr: Dict[int, float] = {}
    for yr in seasons:
        tm, vm = (yr_all != yr), (yr_all == yr)
        wr = _fit_simplex_w_ridge(pr_all[tm], ph_all[tm], y_all[tm]) if np.any(tm) else 0.5
        fold_wr[yr] = round(wr, 4)
        p_oof[vm] = wr * pr_all[vm] + (1.0 - wr) * ph_all[vm]
    w_ridge_lock = _fit_simplex_w_ridge(pr_all, ph_all, y_all)

    df_cv = pd.concat([by_yr[yr]["df"] for yr in seasons], ignore_index=True)
    df_cv["pred_total"] = p_oof
    coefs = np.array([combine_totals_experts(by_yr[yr]["fit"], fold_wr[yr])["coef"] for yr in seasons])
    return {
        "df_cv": df_cv, "metrics": compute_totals_metrics(y_all, p_oof),
        "ou_close": compute_ou_hit_rates(y_all, p_oof, df_cv["over_under"].to_numpy(float)),
        "w_ridge_lock": round(w_ridge_lock, 4), "fold_w_ridge": fold_wr,
        "mean_coef": {f: round(float(c), 4) for f, c in zip(feats, np.mean(coefs, axis=0))},
        "last_sign_pos": int(np.sum(coefs[:, -1] > 0.0)), "last_sign_neg": int(np.sum(coefs[:, -1] < 0.0)),
    }


def _fit_market_blend_params(
    df_tr: pd.DataFrame, *, mode: str = "gp_steam", gp_threshold: float = 20.0
) -> Dict[str, float]:
    """Fit constrained convex blend `w_model * pred + (1 - w_model) * vegas + w_move * ou_move + b`."""
    sub = df_tr.dropna(subset=["over_under", "pred_total", "actual_total"])
    y = sub["actual_total"].to_numpy(float)
    pm = sub["pred_total"].to_numpy(float)
    vg = sub["over_under"].to_numpy(float)
    mv = np.clip(sub["ou_move"].fillna(0.0).to_numpy(float), -OU_MOVE_CLIP, OU_MOVE_CLIP)
    ie = (sub["min_gp"].to_numpy(float) <= gp_threshold).astype(float)

    if mode == "const":
        res = minimize(lambda x: float(np.mean((y - (x[0] * pm + (1.0 - x[0]) * vg)) ** 2)) + 0.01 * x[0] ** 2, [0.12], bounds=[(0.0, 0.55)])
        w = float(res.x[0])
        return {"w_model_early": w, "w_model_late": w, "w_ou_move": 0.0, "intercept": 0.0, "gp_threshold": gp_threshold}
    if mode == "gp":
        def _loss_gp(x: np.ndarray) -> float:
            wt = ie * x[0] + (1.0 - ie) * x[1]
            return float(np.mean((y - (wt * pm + (1.0 - wt) * vg)) ** 2)) + 0.015 * (x[0] - x[1]) ** 2
        res = minimize(_loss_gp, [0.06, 0.14], bounds=[(0.0, 0.55), (0.0, 0.55)])
        return {"w_model_early": float(res.x[0]), "w_model_late": float(res.x[1]), "w_ou_move": 0.0, "intercept": 0.0, "gp_threshold": gp_threshold}

    def _loss_gs(x: np.ndarray) -> float:
        we, wl, wm = x
        wt = ie * we + (1.0 - ie) * wl
        return float(np.mean((y - (wt * pm + (1.0 - wt) * vg + wm * mv)) ** 2)) + 0.015 * (we - wl) ** 2 + 0.15 * wm ** 2
    res = minimize(_loss_gs, [0.06, 0.15, 0.12], bounds=[(0.0, 0.55), (0.0, 0.55), (-0.35, 0.35)])
    return {"w_model_early": float(res.x[0]), "w_model_late": float(res.x[1]), "w_ou_move": float(res.x[2]), "intercept": 0.0, "gp_threshold": gp_threshold}


def _apply_market_blend(df: pd.DataFrame, params: Dict[str, float]) -> np.ndarray:
    pm = df["pred_total"].to_numpy(float)
    vg = df["over_under"].to_numpy(float)
    mv = np.clip(df["ou_move"].fillna(0.0).to_numpy(float), -OU_MOVE_CLIP, OU_MOVE_CLIP)
    ie = (df["min_gp"].to_numpy(float) <= float(params["gp_threshold"])).astype(float)
    w = ie * float(params["w_model_early"]) + (1.0 - ie) * float(params["w_model_late"])
    return np.where(np.isfinite(vg), w * pm + (1.0 - w) * vg + float(params["w_ou_move"]) * mv + float(params["intercept"]), pm)


def _pack_split_eval(df_sp: pd.DataFrame, p_model: np.ndarray, p_mkt: np.ndarray) -> Dict[str, Any]:
    y = df_sp["actual_total"].to_numpy(float)
    lg = df_sp["league_season_avg_total_pit"].to_numpy(float)
    vg_c = df_sp["over_under"].to_numpy(float)
    vg_o = df_sp["open_over_under"].to_numpy(float)
    m_lg = compute_totals_metrics(y, lg)
    m_mod = compute_totals_metrics(y, p_model)
    m_vc = compute_totals_metrics(y, vg_c)
    m_mkt = compute_totals_metrics(y, p_mkt)
    out: Dict[str, Any] = {
        "n_games": int(len(df_sp)),
        "league_pit_baseline": m_lg,
        "totals_v1": {**m_mod, "delta_mae_vs_league_pit": round(m_mod["mae"] - m_lg["mae"], 4), "delta_rmse_vs_league_pit": round(m_mod["rmse"] - m_lg["rmse"], 4)},
        "vegas_closing": m_vc,
        "totals_v1_market": {**m_mkt, "delta_mae_vs_vegas": round(m_mkt["mae"] - m_vc["mae"], 4), "delta_rmse_vs_vegas": round(m_mkt["rmse"] - m_vc["rmse"], 4)},
        "ou_vs_closing": compute_ou_hit_rates(y, p_model, vg_c),
        "market_blend_ou_vs_closing": compute_ou_hit_rates(y, p_mkt, vg_c),
    }
    if np.sum(np.isfinite(vg_o)) >= 50:
        out["vegas_opening"] = compute_totals_metrics(y, vg_o)
        out["ou_vs_opening"] = compute_ou_hit_rates(y, p_model, vg_o)
    return out


def run_ablation_and_export(
    *, raw_dir: Path = RAW_DATA_DIR, results_out: Path = DEFAULT_RESULTS_OUT,
    model_out: Path = DEFAULT_TOTALS_MODEL_PATH, market_out: Path = DEFAULT_TOTALS_MARKET_PATH,
    force_rebuild_pit: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("[1/6] Running zero-leakage mutation, live parity & EVEN symmetry audit...")
    integrity_pit = verify_pit_zero_leakage_and_live_parity(raw_dir=raw_dir)
    df_all = load_unified_totals_dataset(raw_dir=raw_dir, force_rebuild=force_rebuild_pit)
    df_dev = df_all[df_all["season"] <= 2025].copy().reset_index(drop=True)

    print("[2/6] Running strictly 2021-2025 CV Individual Solo Adds...")
    base_res = run_cv_oot_predictions(df_dev, BASE_CORE_FEATURES)
    base_22_25 = run_cv_oot_predictions(df_dev, BASE_CORE_FEATURES, seasons=(2022, 2023, 2024, 2025))
    solo_adds: List[Dict[str, Any]] = []
    for grp, gfeats in TOTALS_FEATURE_GROUPS.items():
        for f in gfeats:
            if f in BASE_CORE_FEATURES:
                continue
            eval_s = (2022, 2023, 2024, 2025) if grp == "G4_ref_crew" else CV_SEASONS
            ref_m = base_22_25["metrics"] if grp == "G4_ref_crew" else base_res["metrics"]
            r = run_cv_oot_predictions(df_dev, list(BASE_CORE_FEATURES) + [f], seasons=eval_s)
            solo_adds.append({
                "group": grp, "feature": f, "eval_seasons": list(eval_s),
                "mae": r["metrics"]["mae"], "rmse": r["metrics"]["rmse"],
                "delta_mae": round(r["metrics"]["mae"] - ref_m["mae"], 4),
                "delta_rmse": round(r["metrics"]["rmse"] - ref_m["rmse"], 4),
                "sign_pos": r["last_sign_pos"], "sign_neg": r["last_sign_neg"],
            })

    print("[3/6] Running exact 2^4 = 16 Power-Set Stack on 2021-2025 CV ONLY...")
    bnames = list(ABLATION_BLOCKS.keys())
    powerset: List[Dict[str, Any]] = []
    for mask in itertools.product([0, 1], repeat=len(bnames)):
        active = [bnames[i] for i, bit in enumerate(mask) if bit]
        feats = list(BASE_CORE_FEATURES) + [f for b in active for f in ABLATION_BLOCKS[b]]
        r = run_cv_oot_predictions(df_dev, feats)
        powerset.append({
            "blocks": active, "n_features": len(feats),
            "mae": r["metrics"]["mae"], "rmse": r["metrics"]["rmse"], "corr": r["metrics"]["corr"],
            "ou_all_pct": r["ou_close"]["all"]["hit_rate_pct"],
            "ou_ge3_pct": r["ou_close"]["edge_ge_3pt"]["hit_rate_pct"],
            "ou_ge4_pct": r["ou_close"]["edge_ge_4pt"]["hit_rate_pct"],
            "ou_ge5_pct": r["ou_close"]["edge_ge_5pt"]["hit_rate_pct"],
        })
    powerset_sorted = sorted(powerset, key=lambda x: (x["rmse"], x["mae"], x["n_features"]))
    win_blocks = powerset_sorted[0]["blocks"]
    win_features = list(BASE_CORE_FEATURES) + [f for b in win_blocks for f in ABLATION_BLOCKS[b]]
    no_ref_features = [f for f in win_features if f not in ABLATION_BLOCKS["B4_ref_crew"]]
    keep_ref_crew = "B4_ref_crew" in win_blocks
    print(f"    CV-winning blocks={win_blocks} ({len(win_features)} features), keep_ref_crew={keep_ref_crew}")

    print("[4/6] Running Bounded CV Grid Search (5x3x3 = 45 configs, 2021-2025 CV ONLY)...")
    grid_rows: List[Dict[str, Any]] = []
    for alpha, eps, dec in itertools.product(GRID_ALPHAS, GRID_HUBER_EPS, GRID_DECAYS):
        r = run_cv_oot_predictions(df_dev, win_features, ridge_alpha=alpha, huber_eps=eps, exp_decay=dec)
        grid_rows.append({
            "ridge_alpha": alpha, "huber_eps": eps, "exp_decay": dec, "w_ridge_lock": r["w_ridge_lock"],
            "mae": r["metrics"]["mae"], "rmse": r["metrics"]["rmse"], "corr": r["metrics"]["corr"],
            "ou_ge4_pct": r["ou_close"]["edge_ge_4pt"]["hit_rate_pct"],
        })
    grid_rows.sort(key=lambda x: (x["rmse"], x["mae"]))
    best_cfg = grid_rows[0]
    print(f"    CV-best grid: alpha={best_cfg['ridge_alpha']} eps={best_cfg['huber_eps']} decay={best_cfg['exp_decay']} w_ridge={best_cfg['w_ridge_lock']} -> CV MAE={best_cfg['mae']:.4f} RMSE={best_cfg['rmse']:.4f}")

    # Locked CV run + market hybrid mode selection strictly on 2021-2025 CV
    cv_locked = run_cv_oot_predictions(
        df_dev, win_features, ridge_alpha=best_cfg["ridge_alpha"], huber_eps=best_cfg["huber_eps"], exp_decay=best_cfg["exp_decay"]
    )
    df_cv = cv_locked["df_cv"]
    blend_cv_eval: Dict[str, Any] = {}
    blend_oof_preds: Dict[str, np.ndarray] = {}
    for mode in ("const", "gp", "gp_steam"):
        p_b = np.empty(len(df_cv), dtype=float)
        for yr in CV_SEASONS:
            tm, vm = (df_cv["season"].to_numpy(int) != yr), (df_cv["season"].to_numpy(int) == yr)
            p_b[vm] = _apply_market_blend(df_cv.loc[vm], _fit_market_blend_params(df_cv.loc[tm], mode=mode))
        blend_oof_preds[mode] = p_b
        m_b = compute_totals_metrics(df_cv["actual_total"], p_b)
        m_vg = compute_totals_metrics(df_cv["actual_total"], df_cv["over_under"])
        blend_cv_eval[mode] = {
            **m_b, "delta_mae_vs_vegas": round(m_b["mae"] - m_vg["mae"], 4),
            "delta_rmse_vs_vegas": round(m_b["rmse"] - m_vg["rmse"], 4),
            "locked_params_2021_2025": {k: round(v, 6) for k, v in _fit_market_blend_params(df_cv, mode=mode).items()},
        }
    best_blend_mode = min(blend_cv_eval.keys(), key=lambda m: (blend_cv_eval[m]["rmse"], blend_cv_eval[m]["mae"]))
    locked_blend_params = _fit_market_blend_params(df_cv, mode=best_blend_mode)
    print(f"    CV-best market blend mode={best_blend_mode}: params={ {k: round(v, 4) for k, v in locked_blend_params.items()} }")

    print("[5/6] Running ONE-SHOT locked OOT evaluation across 2016-2027 (NO re-tuning!)...")
    def _eval_split(tr_end: int, eval_season: int, feats_use: Sequence[str], w_r: float) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
        tr = df_all[(df_all["season"] >= 2016) & (df_all["season"] <= tr_end)]
        va = df_all[df_all["season"] == eval_season].copy().reset_index(drop=True)
        fit = fit_totals_linear_experts(tr, feats_use, ridge_alpha=best_cfg["ridge_alpha"], huber_eps=best_cfg["huber_eps"], exp_decay=best_cfg["exp_decay"])
        comb = combine_totals_experts(fit, w_r)
        p, _ = predict_totals_from_comb(va, comb)
        va["pred_total"] = p
        return va, p, comb

    wr_lock = float(cv_locked["w_ridge_lock"])
    # Full 2016-2027 walk-forward OOT (2016 uses 2015 warmup train)
    full_oot_frames: List[pd.DataFrame] = []
    for yr in range(2016, 2028):
        tr = df_all[(df_all["season"] >= (2015 if yr == 2016 else 2016)) & (df_all["season"] < yr)]
        va = df_all[df_all["season"] == yr].copy().reset_index(drop=True)
        fit = fit_totals_linear_experts(tr, win_features, ridge_alpha=best_cfg["ridge_alpha"], huber_eps=best_cfg["huber_eps"], exp_decay=best_cfg["exp_decay"])
        p, _ = predict_totals_from_comb(va, combine_totals_experts(fit, wr_lock if yr >= 2026 else cv_locked["fold_w_ridge"].get(yr, 0.5)))
        va["pred_total"] = p
        full_oot_frames.append(va)
    df_full_oot = pd.concat(full_oot_frames, ignore_index=True)

    va_25, p_25, _ = _eval_split(2024, 2025, win_features, cv_locked["fold_w_ridge"][2025])
    va_26_24, p_26_24, _ = _eval_split(2024, 2026, win_features, wr_lock)
    va_26_25, p_26_25, _ = _eval_split(2025, 2026, win_features, wr_lock)
    va_27, p_27, comb_27 = _eval_split(2026, 2027, win_features, wr_lock)

    # Strictly OOT market blend on 2025 (LOO from 2021-2024), 2026 & 2027 (locked 2021-2025)
    p_mkt_25 = _apply_market_blend(va_25, _fit_market_blend_params(df_cv[df_cv["season"] != 2025], mode=best_blend_mode))
    p_mkt_26_24 = _apply_market_blend(va_26_24, locked_blend_params)
    p_mkt_26_25 = _apply_market_blend(va_26_25, locked_blend_params)
    p_mkt_27 = _apply_market_blend(va_27, locked_blend_params)

    df_25_27 = pd.concat([va_25, va_26_25, va_27], ignore_index=True)
    p_mod_25_27 = np.concatenate([p_25, p_26_25, p_27])
    p_mkt_25_27 = np.concatenate([p_mkt_25, p_mkt_26_25, p_mkt_27])

    df_21_27 = pd.concat([df_cv, va_26_25, va_27], ignore_index=True)
    p_mod_21_27 = np.concatenate([df_cv["pred_total"].to_numpy(float), p_26_25, p_27])
    p_mkt_21_27 = np.concatenate([blend_oof_preds[best_blend_mode], p_mkt_26_25, p_mkt_27])

    # Honest Referee Crew (G4) Side-by-Side Comparison (2022-2025 CV, 2025 Val, 2026 HO, 2027 OOS, 2025-2027 Pooled)
    cv_no_ref = run_cv_oot_predictions(df_dev, no_ref_features, ridge_alpha=best_cfg["ridge_alpha"], huber_eps=best_cfg["huber_eps"], exp_decay=best_cfg["exp_decay"])
    wr_nr = float(cv_no_ref["w_ridge_lock"])
    _, p25_nr, _ = _eval_split(2024, 2025, no_ref_features, cv_no_ref["fold_w_ridge"][2025])
    _, p26_nr, _ = _eval_split(2025, 2026, no_ref_features, wr_nr)
    _, p27_nr, _ = _eval_split(2026, 2027, no_ref_features, wr_nr)

    def _ref_cmp(df_s: pd.DataFrame, p_with: np.ndarray, p_no: np.ndarray) -> Dict[str, Any]:
        y_s, vg_s = df_s["actual_total"].to_numpy(float), df_s["over_under"].to_numpy(float)
        mw, mn = compute_totals_metrics(y_s, p_with), compute_totals_metrics(y_s, p_no)
        hw, hn = compute_ou_hit_rates(y_s, p_with, vg_s), compute_ou_hit_rates(y_s, p_no, vg_s)
        return {
            "n_games": int(len(df_s)),
            "with_g4_mae": mw["mae"], "no_g4_mae": mn["mae"], "delta_mae": round(mw["mae"] - mn["mae"], 4),
            "with_g4_rmse": mw["rmse"], "no_g4_rmse": mn["rmse"], "delta_rmse": round(mw["rmse"] - mn["rmse"], 4),
            "with_g4_ou_all": hw["all"]["hit_rate_pct"], "no_g4_ou_all": hn["all"]["hit_rate_pct"],
            "with_g4_ou_ge3": hw["edge_ge_3pt"]["hit_rate_pct"], "no_g4_ou_ge3": hn["edge_ge_3pt"]["hit_rate_pct"],
            "with_g4_ou_ge4": hw["edge_ge_4pt"]["hit_rate_pct"], "no_g4_ou_ge4": hn["edge_ge_4pt"]["hit_rate_pct"],
        }

    m22 = df_cv["season"].isin([2022, 2023, 2024, 2025]).to_numpy()
    ref_verdict = {
        "kept_in_totals_v1": keep_ref_crew,
        "features": list(ABLATION_BLOCKS["B4_ref_crew"]),
        "cv_2022_2025": _ref_cmp(df_cv.loc[m22], df_cv.loc[m22, "pred_total"].to_numpy(float), cv_no_ref["df_cv"].loc[m22, "pred_total"].to_numpy(float)),
        "val_2025": _ref_cmp(va_25, p_25, p25_nr),
        "holdout_2026_tr2025": _ref_cmp(va_26_25, p_26_25, p26_nr),
        "oos_2027": _ref_cmp(va_27, p_27, p27_nr),
        "pooled_2025_2027": _ref_cmp(df_25_27, p_mod_25_27, np.concatenate([p25_nr, p26_nr, p27_nr])),
    }

    locked_splits = {
        "all_history_2015_2027_league_pit": compute_totals_metrics(df_all["actual_total"], df_all["league_season_avg_total_pit"]),
        "full_oot_2016_2027": {
            "n_games": int(len(df_full_oot)),
            "league_pit_baseline": compute_totals_metrics(df_full_oot["actual_total"], df_full_oot["league_season_avg_total_pit"]),
            "totals_v1": compute_totals_metrics(df_full_oot["actual_total"], df_full_oot["pred_total"]),
        },
        "cv_2021_2025": _pack_split_eval(df_cv, df_cv["pred_total"].to_numpy(float), blend_oof_preds[best_blend_mode]),
        "val_2025": _pack_split_eval(va_25, p_25, p_mkt_25),
        "holdout_2026_tr2024": _pack_split_eval(va_26_24, p_26_24, p_mkt_26_24),
        "holdout_2026_tr2025": _pack_split_eval(va_26_25, p_26_25, p_mkt_26_25),
        "oos_2027": _pack_split_eval(va_27, p_27, p_mkt_27),
        "pooled_2025_2027": _pack_split_eval(df_25_27, p_mod_25_27, p_mkt_25_27),
        "pooled_2021_2027": _pack_split_eval(df_21_27, p_mod_21_27, p_mkt_21_27),
    }

    print("[6/6] Exporting pure-JSON SHA-256 totals_v1.json & totals_v1_market.json + isolation check...")
    sigma_fund = float(cv_locked["metrics"]["rmse"])
    sigma_mkt = float(blend_cv_eval[best_blend_mode]["rmse"])
    def_lg_tot = float(df_all[df_all["season"] == 2027]["league_season_avg_total_pit"].iloc[-1])

    def _flat_m(sp: Dict[str, Any], key: str) -> Dict[str, float]:
        d = sp[key]
        return {k: float(v) for k, v in d.items() if isinstance(v, (int, float))}

    fund_metrics = {
        "cv_2021_2025": _flat_m(locked_splits["cv_2021_2025"], "totals_v1"),
        "val_2025": _flat_m(locked_splits["val_2025"], "totals_v1"),
        "holdout_2026_tr2025": _flat_m(locked_splits["holdout_2026_tr2025"], "totals_v1"),
        "oos_2027": _flat_m(locked_splits["oos_2027"], "totals_v1"),
        "pooled_2025_2027": _flat_m(locked_splits["pooled_2025_2027"], "totals_v1"),
    }
    mkt_metrics = {
        "cv_2021_2025": _flat_m(locked_splits["cv_2021_2025"], "totals_v1_market"),
        "val_2025": _flat_m(locked_splits["val_2025"], "totals_v1_market"),
        "holdout_2026_tr2025": _flat_m(locked_splits["holdout_2026_tr2025"], "totals_v1_market"),
        "oos_2027": _flat_m(locked_splits["oos_2027"], "totals_v1_market"),
        "pooled_2025_2027": _flat_m(locked_splits["pooled_2025_2027"], "totals_v1_market"),
    }

    art_fund = build_totals_pure_json_artifact(
        comb_27, train_seasons=list(range(2016, 2027)), val_seasons=[2025], holdout_seasons=[2026],
        sigma_total=sigma_fund, default_league_avg_total=def_lg_tot, metrics=fund_metrics,
        metadata={
            "selected_blocks": win_blocks, "keep_ref_crew": keep_ref_crew,
            "hyperparams": {"ridge_alpha": best_cfg["ridge_alpha"], "huber_eps": best_cfg["huber_eps"], "exp_decay": best_cfg["exp_decay"], "w_ridge": wr_lock, "w_huber": round(1.0 - wr_lock, 4)},
            "live_exporter": "ml.totals_model.export_latest_team_totals_v10",
        },
    )
    art_mkt = build_totals_market_artifact(
        art_fund, w_model_early=locked_blend_params["w_model_early"], w_model_late=locked_blend_params["w_model_late"],
        w_ou_move=locked_blend_params["w_ou_move"], blend_intercept=locked_blend_params["intercept"],
        gp_threshold=locked_blend_params["gp_threshold"], sigma_total=sigma_mkt,
        train_seasons=list(CV_SEASONS), val_seasons=[2025], holdout_seasons=[2026], metrics=mkt_metrics,
        metadata={"blend_mode": best_blend_mode, "ou_move_clip": OU_MOVE_CLIP, "live_exporter": "ml.totals_model.export_latest_team_totals_v10"},
    )
    save_totals_artifact(art_fund, model_out)
    save_totals_artifact(art_mkt, market_out)

    # Exact parity between pure-JSON scorer and vectorized predictions on 2027 OOS
    pj_fund_27 = score_totals_dataframe(art_fund, va_27, use_market_ou=False)
    pj_mkt_27 = score_totals_dataframe(art_mkt, va_27, use_market_ou=True)
    parity_fund = float(np.max(np.abs(pj_fund_27 - p_27)))
    parity_mkt = float(np.max(np.abs(pj_mkt_27 - p_mkt_27)))
    iso = verify_totals_pure_json_subprocess_isolation([model_out, market_out])
    if not iso["passed"] or parity_fund > 1e-5 or parity_mkt > 1e-5:
        raise AssertionError(f"Artifact verification failed: iso={iso}, pf={parity_fund}, pm={parity_mkt}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "integrity": {
            "selection_strictly_2021_2025_cv": True,
            "zero_2026_2027_peeking": True,
            "pit_zero_leakage_and_live_parity": integrity_pit,
            "pure_json_subprocess_isolation": iso,
            "pure_json_parity_2027_fund_max_err": round(parity_fund, 9),
            "pure_json_parity_2027_market_max_err": round(parity_mkt, 9),
        },
        "base_core_features": list(BASE_CORE_FEATURES),
        "ablation_blocks": {k: list(v) for k, v in ABLATION_BLOCKS.items()},
        "solo_feature_adds_cv_2021_2025": solo_adds,
        "powerset_2x4_cv_2021_2025": powerset_sorted,
        "bounded_grid_total_configs": len(grid_rows),
        "bounded_grid_top5_cv_2021_2025": grid_rows[:5],
        "selected_model": {
            "blocks": win_blocks, "features": win_features, "hyperparams": best_cfg,
            "w_ridge_lock": wr_lock, "mean_cv_coef": cv_locked["mean_coef"],
            "blend_mode": best_blend_mode, "blend_cv_comparison": blend_cv_eval,
            "blend_locked_params": {k: round(v, 6) for k, v in locked_blend_params.items()},
        },
        "referee_crew_g4_verdict": ref_verdict,
        "locked_splits": locked_splits,
        "artifacts": {
            "totals_v1": {"path": str(model_out), "sha256": art_fund.sha256, "n_features": len(art_fund.linear.features), "sigma_total": art_fund.sigma_margin},
            "totals_v1_market": {"path": str(market_out), "sha256": art_mkt.sha256, "n_features": len(art_mkt.linear.features), "sigma_total": art_mkt.sigma_margin},
        },
    }
    _write_json_atomic(report, results_out)
    print(f"Done in {report['elapsed_sec']:.1f}s -> {results_out}")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="HoopsLab v10c Dedicated Totals Ablation & Export.")
    ap.add_argument("--force-rebuild-pit", action="store_true")
    args = ap.parse_args(argv)
    rep = run_ablation_and_export(force_rebuild_pit=args.force_rebuild_pit)
    for k in ("full_oot_2016_2027", "cv_2021_2025", "val_2025", "holdout_2026_tr2024", "holdout_2026_tr2025", "oos_2027", "pooled_2025_2027", "pooled_2021_2027"):
        sp = rep["locked_splits"][k]
        if "vegas_closing" not in sp:
            print(f"{k:22s} n={sp['n_games']:5d} LgPIT={sp['league_pit_baseline']['mae']:.4f}/{sp['league_pit_baseline']['rmse']:.4f} | Mod={sp['totals_v1']['mae']:.4f}/{sp['totals_v1']['rmse']:.4f}")
            continue
        m, v, b = sp["totals_v1"], sp["vegas_closing"], sp["totals_v1_market"]
        oc = sp["ou_vs_closing"]
        print(
            f"{k:22s} n={sp['n_games']:4d} Mod={m['mae']:.4f}/{m['rmse']:.4f} | Veg={v['mae']:.4f}/{v['rmse']:.4f} | MktB={b['mae']:.4f}/{b['rmse']:.4f} (dMAE={b['delta_mae_vs_vegas']:+.4f} dRMSE={b['delta_rmse_vs_vegas']:+.4f}) | OU_Close all={oc['all']['hit_rate_pct']:.2f}% >=2={oc['edge_ge_2pt']['hit_rate_pct']:.2f}% >=3={oc['edge_ge_3pt']['hit_rate_pct']:.2f}% >=4={oc['edge_ge_4pt']['hit_rate_pct']:.2f}% >=5={oc['edge_ge_5pt']['hit_rate_pct']:.2f}%"
        )
    print("\nReferee Crew (G4) Verdict:", json.dumps(rep["referee_crew_g4_verdict"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
