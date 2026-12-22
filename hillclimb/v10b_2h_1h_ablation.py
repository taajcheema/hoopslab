#!/usr/bin/env python3
"""HoopsLab v10 Track 2 (v10b): Dedicated 2H Halftime Model + 1H v2 Ablation & Pure-JSON Export.

Strict walk-forward temporal discipline with ZERO 2026/2027 peeking:
  1. Verifies exact 0.0 pre-cutoff mutation drift, live parity <= 1e-12 & neutral antisymmetry.
  2. Fits strictly OOT full-game v8 priors (2019..2027 + prod<=2026) and Scaled-v8 2H baseline.
  3. Runs Solo Adds, Exact 2^4=16 Power-Set, and Bounded CV Grid (`alpha in [50,150,300,600]`,
     `huber_eps in [1.5,2.0,2.35]`, `link in [logit,probit,t20]`, `exp_decay in [0.75,0.85]`)
     strictly on 2021-2025 OOT CV ONLY!
  4. Calibrates Halftime Full-Game Win Probability using honest OOT `mu_v8` stacking (2 params:
     `alpha_m1h`, `scale_s` with `pace_power=0.5`, zero in-sample stacking bias).
  5. Evaluates locked `second_half_v1` ONCE across CV 2021-2025, Val 2025, Holdout 2026
     (`tr<=2025` & `tr<=2024`), Forward 2027, Recent 2025-2027, and Pooled 2021-2027 vs BOTH
     Scaled-v8 (`2H`) AND `live_48m_v3` at Halftime (Full-Game Win Prob).
  6. Tests `first_half_v2` vs frozen `first_half_v1` strictly on 2021-2025 CV, promoting
     `data/models/first_half_v2.json` ONLY IF it strictly beats `first_half_v1` on CV + Pooled W & LL!
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import LinkType, LiveCalculateRequest
from ml.first_half_model import (
    FIRST_HALF_V1_ADDED_FEATURES, FIRST_HALF_V1_DECISION_TIERS, PIT_1Q_1H_ODD_FEATURES,
    _fit_period_link_scale, build_or_load_pit_1q_1h, build_period_pure_json_artifact,
    combine_period_experts, compute_period_metrics, evaluate_period_decision_tiers_on_split,
    fit_period_linear_experts, save_period_artifact, score_period_dataframe_pure_json,
    score_period_features, verify_period_pure_json_subprocess_isolation,
)
from ml.live_48m import calculate_live_win_prob, load_live_artifact
from ml.regseason_model import CV_SEASONS, _vec_link_cdf
from ml.second_half_model import (
    DEFAULT_1H_V2_MODEL_PATH, DEFAULT_2H_MODEL_PATH, DEFAULT_PIT_2H_PATH,
    HALFTIME_LIVE_ODD_FEATURES, PIT_2H_ODD_FEATURES, RAW_DATA_DIR,
    SECOND_HALF_V1_DECISION_TIERS, VENUE_ZERO_ON_NEUTRAL_2H, SecondHalfConfig,
    build_or_load_pit_2h_halftime, build_second_half_pure_json_artifact,
    compute_pit_2h_halftime_features, compute_second_half_matchup_features,
    evaluate_second_half_decision_tiers_on_split, export_latest_team_second_half,
    extract_pbp_halftime_and_2h, save_second_half_artifact, score_second_half_artifact,
    score_second_half_dataframe_pure_json, verify_second_half_pure_json_subprocess_isolation,
)
from ml.v6_experts import combine_linear_experts, fit_e1_ridge_and_e2_huber, fit_simplex_weights
from ml.v7_frontier import REGSEASON_V7_FEATURES
from ml.v8_frontier import (
    LIVE_TEAM_FEATURE_KEYS_V8, REGSEASON_V8_FEATURES, V8_LOCKED_CONFIG,
    _fit_v8_linear_experts, build_v8_pit_dataset,
)

DEFAULT_RESULTS_OUT = REPO_ROOT / "hillclimb" / "v10b_2h_1h_results.json"
GRID_2H_ALPHAS: Tuple[float, ...] = (50.0, 150.0, 300.0, 600.0)
GRID_1H_ALPHAS: Tuple[float, ...] = (100.0, 200.0, 400.0, 800.0)
GRID_HUBER_EPS: Tuple[float, ...] = (1.5, 2.0, 2.35)
GRID_LINKS: Tuple[LinkType, ...] = ("logit", "probit", "t20")
GRID_DECAYS: Tuple[float, ...] = (0.75, 0.85)

BLOCKS_2H: Dict[str, Tuple[str, ...]] = {
    "B1_rubber_band": ("margin_1h", "margin_1h_tanh12"),
    "B2_1h_process_luck": ("ht_xefg_qual_diff", "ht_orb_diff", "ht_q3_poss_home", "ht_ft_luck_diff"),
    "B3_foul_trouble": ("ht_foul_trouble_diff",),
    "B4_pit_2h_splits": ("fast_2h_net_delta_diff", "pace_2h_diff", "adj_2h_3reg_net_diff"),
}

PROMPT_SOLO_SPECS_2H: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("S1_rubber_band_both", ("margin_1h", "margin_1h_tanh12")),
    ("S1a_margin_1h", ("margin_1h",)), ("S1b_margin_1h_tanh12", ("margin_1h_tanh12",)),
    ("S2_luck_prompt4", ("ht_3p_luck_diff", "ht_efg_luck_diff", "ht_tov_luck_diff", "ht_fta_diff")),
    ("S2_process_luck_clean", ("ht_xefg_qual_diff", "ht_orb_diff", "ht_q3_poss_home", "ht_ft_luck_diff")),
    ("S2a_ht_3p_luck_diff", ("ht_3p_luck_diff",)), ("S2b_ht_efg_luck_diff", ("ht_efg_luck_diff",)),
    ("S2c_ht_tov_luck_diff", ("ht_tov_luck_diff",)), ("S2d_ht_fta_diff", ("ht_fta_diff",)),
    ("S2e_ht_xefg_qual_diff", ("ht_xefg_qual_diff",)), ("S2f_ht_orb_diff", ("ht_orb_diff",)),
    ("S2g_ht_q3_poss_home", ("ht_q3_poss_home",)), ("S2h_ht_ft_luck_diff", ("ht_ft_luck_diff",)),
    ("S3_foul_and_fatigue", ("ht_foul_trouble_diff", "b2b_diff", "west_to_east_tz_jetlag", "altitude_shock", "bench_gap_inj_b2b_diff")),
    ("S3a_ht_foul_trouble_diff", ("ht_foul_trouble_diff",)), ("S3b_bench_gap_inj_b2b_diff", ("bench_gap_inj_b2b_diff",)),
    ("S3c_b2b_diff", ("b2b_diff",)), ("S3d_west_to_east_tz_jetlag", ("west_to_east_tz_jetlag",)),
    ("S3e_altitude_shock", ("altitude_shock",)),
    ("S4_pit_2h_splits_prompt", ("adj_2h_net_diff", "second_half_minus_first_half_net_diff")),
    ("S4_pit_2h_splits_clean", ("fast_2h_net_delta_diff", "pace_2h_diff", "adj_2h_3reg_net_diff")),
    ("S4a_adj_2h_net_diff", ("adj_2h_net_diff",)), ("S4b_second_half_minus_first_half_net_diff", ("second_half_minus_first_half_net_diff",)),
    ("S4c_fast_2h_net_delta_diff", ("fast_2h_net_delta_diff",)), ("S4d_pace_2h_diff", ("pace_2h_diff",)),
)


def _write_json_atomic(payload: Dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def _compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, *, ref_ll: Optional[float] = None) -> Dict[str, Any]:
    y, p = np.asarray(y_true, dtype=np.float64), np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n = int(len(y))
    if n == 0:
        return {"n_games": 0, "wins_correct": 0, "accuracy_pct": 0.0, "log_loss": 0.0, "brier": 0.0, "ece": 0.0, "roc_auc": 0.5}
    w, ll, brier = int(np.sum((p >= 0.5) == (y >= 0.5))), float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))), float(np.mean((y - p) ** 2))
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) >= 2 else 0.5
    edges = np.linspace(0.0, 1.0, 11)
    ece = sum((int(np.sum(mk)) / float(n)) * abs(float(np.mean(y[mk])) - float(np.mean(p[mk]))) for i in range(10) if int(np.sum(mk := (p >= edges[i]) & (p <= edges[i + 1] if i == 9 else p < edges[i + 1]))) > 0)
    out: Dict[str, Any] = {"n_games": n, "wins_correct": w, "accuracy_pct": round(100.0 * w / n, 3), "log_loss": round(ll, 6), "brier": round(brier, 6), "ece": round(float(ece), 6), "roc_auc": round(auc, 6)}
    if ref_ll is not None:
        out["delta_bps_vs_live_48m_v3"] = round((ll - float(ref_ll)) * 1e4, 2)
    return out


def verify_pit_2h_zero_leakage_and_live_parity(raw_dir: Path = RAW_DATA_DIR, cutoff: str = "2025-01-15") -> Dict[str, Any]:
    """Prove exact 0.0 pre-cutoff mutation drift, live parity <= 1e-12 & feature antisymmetry."""
    games, pbox = pd.read_parquet(raw_dir / "canonical_games.parquet"), pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    outcomes, fouls_map = extract_pbp_halftime_and_2h(raw_dir=raw_dir, seasons=(2023, 2024, 2025))
    sub_g = games[games["season"].isin([2022, 2023, 2024, 2025])].copy().reset_index(drop=True)
    sub_pb = pbox[pbox["season"].isin([2022, 2023, 2024, 2025])].copy().reset_index(drop=True)
    sub_o = outcomes[outcomes["game_id"].isin(set(sub_g["game_id"].astype(str)))].copy().reset_index(drop=True)

    g_mut, pb_mut, o_mut = sub_g.copy(), sub_pb.copy(), sub_o.copy()
    gmask = g_mut["game_date"].astype(str).str[:10] >= cutoff
    mut_ids = set(g_mut.loc[gmask, "game_id"].astype(str))
    g_mut.loc[gmask, ["home_score", "away_score", "margin_home"]] = [180, 60, 120.0]
    pb_mut.loc[pb_mut["game_date"].astype(str).str[:10] >= cutoff, "pts"] *= 2.0
    o_mut.loc[o_mut["game_id"].astype(str).isin(mut_ids), ["home_1h", "away_1h", "margin_1h", "home_q4", "away_q4", "margin_2h_reg"]] = [110.0, 20.0, 90.0, 175.0, 55.0, 30.0]

    cfg = SecondHalfConfig()
    fa = compute_pit_2h_halftime_features(sub_g, sub_pb, sub_o, fouls_map, config=cfg)
    fb = compute_pit_2h_halftime_features(g_mut, pb_mut, o_mut, fouls_map, config=cfg)
    pit_cols, live_cols = list(PIT_2H_ODD_FEATURES), [c for c in HALFTIME_LIVE_ODD_FEATURES if c in fa.columns]
    pre_le, pre_lt, post_gt = (fa["game_date"] <= cutoff), (fa["game_date"] < cutoff) & fa["has_pbp_2h"], (fa["game_date"] > cutoff) & fa["has_pbp_2h"]
    max_pre_pit = float(np.max(np.abs(fa.loc[pre_le, pit_cols].to_numpy(float) - fb.loc[pre_le, pit_cols].to_numpy(float))))
    max_pre_live = float(np.max(np.abs(fa.loc[pre_lt, live_cols].to_numpy(float) - fb.loc[pre_lt, live_cols].to_numpy(float))))
    max_post_pit = float(np.max(np.abs(fa.loc[post_gt, pit_cols].to_numpy(float) - fb.loc[post_gt, pit_cols].to_numpy(float))))
    if max_pre_pit != 0.0 or max_pre_live != 0.0 or max_post_pit <= 1.0:
        raise AssertionError(f"2H zero-leakage check failed: pre_pit={max_pre_pit}, pre_live={max_pre_live}, post={max_post_pit}")

    snap_a = export_latest_team_second_half(2025, raw_dir, games_df=sub_g, pbox_df=sub_pb, outcomes_df=sub_o, as_of_date=cutoff, config=cfg)
    snap_b = export_latest_team_second_half(2025, raw_dir, games_df=g_mut, pbox_df=pb_mut, outcomes_df=o_mut, as_of_date=cutoff, config=cfg)
    if snap_a != snap_b:
        raise AssertionError("export_latest_team_second_half leaked post-cutoff data")
    json.dumps(snap_a)

    max_sym = max(
        abs(compute_second_half_matchup_features(snap_a["teams"][t1], snap_a["teams"][t2], is_neutral=True)[c]
            + compute_second_half_matchup_features(snap_a["teams"][t2], snap_a["teams"][t1], is_neutral=True)[c])
        for t1, t2 in (("bos", "okc"), ("den", "lal"), ("mia", "nyk"), ("mil", "gsw")) for c in pit_cols
    )
    if max_sym > 1e-12:
        raise AssertionError(f"2H feature antisymmetry failed: {max_sym}")

    pit_full = build_or_load_pit_2h_halftime(raw_dir=raw_dir, cache_path=DEFAULT_PIT_2H_PATH)
    s27 = pit_full[pit_full["season"] == 2027].sort_values(["game_date", "game_id"])
    chk_d = str(s27["game_date"].iloc[-1])
    snap_27 = export_latest_team_second_half(2027, raw_dir, games_df=games, pbox_df=pbox, as_of_date=chk_d, config=cfg)
    max_par = 0.0
    for r in s27[s27["game_date"] == chk_d].itertuples(index=False):
        mf = compute_second_half_matchup_features(snap_27["teams"][str(r.home_team)], snap_27["teams"][str(r.away_team)], is_neutral=bool(r.is_neutral))
        for c in pit_cols:
            max_par = max(max_par, abs(mf[c] - float(getattr(r, c))))
    if max_par > 1e-12:
        raise AssertionError(f"2H live exporter parity failed: {max_par}")
    return {
        "cutoff_date": cutoff, "checked_pre_games": int(pre_le.sum()),
        "max_abs_diff_pre_cutoff_pit": max_pre_pit, "max_abs_diff_pre_cutoff_live": max_pre_live,
        "max_abs_diff_post_cutoff": round(max_post_pit, 4), "live_exporter_parity_date": chk_d,
        "live_exporter_max_abs_err": max_par, "feature_antisymmetry_max_err": max_sym,
        "passed": max_pre_pit == 0.0 and max_pre_live == 0.0 and max_post_pit > 1.0 and max_par <= 1e-12 and max_sym <= 1e-12,
    }


def load_unified_v10b_dataset(*, raw_dir: Path = RAW_DATA_DIR, cache_parquet: Optional[Path] = None) -> pd.DataFrame:
    df = build_v8_pit_dataset(raw_dir=raw_dir, cache_parquet=cache_parquet)
    df["game_id"] = df["game_id"].astype(str)
    meta_drop = {"season", "season_type", "game_date", "home_team", "away_team", "is_neutral"}
    for sub in (build_or_load_pit_1q_1h(raw_dir=raw_dir, cache_path=raw_dir / "pit_1q_1h.parquet"), build_or_load_pit_2h_halftime(raw_dir=raw_dir, cache_path=DEFAULT_PIT_2H_PATH)):
        sub["game_id"] = sub["game_id"].astype(str)
        keep = [c for c in sub.columns if c != "game_id" and c not in meta_drop and c not in df.columns]
        if keep:
            df = df.merge(sub[["game_id"] + keep], on="game_id", how="left")
    if "total_missing_par" not in df.columns:
        df["total_missing_par"] = df.get("home_missing_par", 0.0).fillna(0.0) + df.get("away_missing_par", 0.0).fillna(0.0)
    return df


def _fit_v8_and_v7_oot_priors(df_all: pd.DataFrame) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any], Dict[int, Dict[str, Any]], Dict[str, Any]]:
    v8f, v7f = list(REGSEASON_V8_FEATURES), list(REGSEASON_V7_FEATURES)
    lk = {k: V8_LOCKED_CONFIG[k] for k in ("ridge_alpha", "huber_eps", "huber_alpha", "season_decay", "recent_cal_yrs", "link")}
    v8_oot = {yr: _fit_v8_linear_experts(df_all, v8f, train_end=yr - 1, **lk)["E2_huber"] for yr in range(2019, 2028)}
    v8_prod = _fit_v8_linear_experts(df_all, v8f, train_end=2026, **lk)["E2_huber"]

    # Attach strictly OOT `mu_v8_oot` for 2019..2027 (zero in-sample stacking bias!)
    mu8_arr = np.full(len(df_all), np.nan, dtype=np.float64)
    for yr in range(2019, 2028):
        mk = (df_all["season"] == yr).to_numpy()
        if mk.any():
            pf = v8_oot[yr]
            mu8_arr[mk] = (df_all.loc[mk, pf["features"]].to_numpy(float) / pf["stds"]) @ pf["w_m"] + pf["b_m"] * df_all.loc[mk, "is_home"].to_numpy(float)
    df_all["mu_v8_oot"] = mu8_arr

    raw7 = {yr: fit_e1_ridge_and_e2_huber(df_all, v7f, train_end=yr - 1, train_start=2016, ridge_alpha=200.0, huber_alpha=10.0) for yr in range(2019, 2028)}
    oof_rows = []
    for yr in CV_SEASONS:
        va = df_all[df_all["season"] == yr].copy()
        X, ih = va[v7f].to_numpy(float), va["is_home"].to_numpy(float)
        for k, e in (("1", raw7[yr]["E1_ridge"]), ("2", raw7[yr]["E2_huber"])):
            va[f"_z{k}"] = (X / e["stds"]) @ e["w_z"] + e["b_z"] * ih
        oof_rows.append(va)
    oof_cv = pd.concat(oof_rows, ignore_index=True)
    YR, Zm, Y_cv = oof_cv["season"].to_numpy(int), np.column_stack([oof_cv["_z1"].to_numpy(), oof_cv["_z2"].to_numpy()]), oof_cv["home_win"].to_numpy(float)
    w7 = fit_simplex_weights(Zm, Y_cv, l2_reg=0.01)
    v7_oot: Dict[int, Dict[str, Any]] = {yr: combine_linear_experts(raw7[yr]["E1_ridge"], raw7[yr]["E2_huber"], 0.5, 0.5) for yr in (2019, 2020)}
    for yr in CV_SEASONS:
        wf = fit_simplex_weights(Zm[YR != yr], Y_cv[YR != yr], l2_reg=0.01)
        v7_oot[yr] = combine_linear_experts(raw7[yr]["E1_ridge"], raw7[yr]["E2_huber"], float(wf[0]), float(wf[1]))
    for yr in (2026, 2027):
        v7_oot[yr] = combine_linear_experts(raw7[yr]["E1_ridge"], raw7[yr]["E2_huber"], float(w7[0]), float(w7[1]))
    p7_raw = fit_e1_ridge_and_e2_huber(df_all, v7f, train_end=2026, train_start=2016, ridge_alpha=200.0, huber_alpha=10.0)
    return v8_oot, v8_prod, v7_oot, combine_linear_experts(p7_raw["E1_ridge"], p7_raw["E2_huber"], float(w7[0]), float(w7[1]))


def _fit_simplex_1d_link(z1: np.ndarray, z2: np.ndarray, m: np.ndarray, link: LinkType, reg: float = 0.005) -> float:
    dec = (~np.isnan(m)) & (m != 0.0)
    y, a, b = (m[dec] > 0.0).astype(np.float64), z1[dec], z2[dec]
    best_w, best_ll = 0.5, 1e9
    for w in np.linspace(0.0, 1.0, 21):
        p = np.clip(_vec_link_cdf(w * a + (1.0 - w) * b, link), 1e-7, 1.0 - 1e-7)
        ll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))) + reg * ((float(w) - 0.5) ** 2)
        if ll < best_ll:
            best_ll, best_w = ll, float(w)
    return best_w


def _score_fitted_linear(cb: Mapping[str, Any], sub: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    X, ih = sub[cb["features"]].to_numpy(dtype=np.float64), sub["is_home"].to_numpy(dtype=np.float64)
    return (X / cb["stds"]) @ cb["w_z"] + float(cb["b_z"]) * ih, (X / cb["stds"]) @ cb["w_m"] + float(cb["b_m"]) * ih


def _fit_halftime_final_win_spec_honest(
    tr_df: pd.DataFrame, cb: Mapping[str, Any], prior_fit: Mapping[str, Any], *, fg_link: LinkType = "probit"
) -> Dict[str, Any]:
    """Fit 2-param Halftime Full-Game Win Prob spec using strictly-OOT `mu_v8_oot` (zero stacking bias)."""
    _, mu2_is = _score_fitted_linear(cb, tr_df)
    ih = tr_df["is_home"].to_numpy(dtype=np.float64)
    mu_v8_is = (tr_df[prior_fit["features"]].to_numpy(float) / prior_fit["stds"]) @ prior_fit["w_m"] + float(prior_fit["b_m"]) * ih
    mu2_hon = mu2_is + float(cb.get("effective_v7_scale", 0.5)) * (tr_df["mu_v8_oot"].to_numpy(float) - mu_v8_is)

    m1, y = tr_df["margin_1h"].to_numpy(float), tr_df["home_win"].to_numpy(float)
    pf = np.sqrt(np.maximum(140.0, np.minimum(250.0, tr_df["pace_sum_pit"].to_numpy(float))) / 198.0)
    Z = np.column_stack([m1 / pf, mu2_hon / pf])

    def _nll(w: np.ndarray) -> float:
        p = np.clip(_vec_link_cdf(np.clip(Z @ w, -35.0, 35.0), fg_link), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    init = np.array([0.10, 0.10], dtype=float) if fg_link != "logit" else np.array([0.17, 0.17], dtype=float)
    w_opt = minimize(_nll, init, method="BFGS").x
    w1, w2 = float(w_opt[0]), max(1e-4, float(w_opt[1]))
    return {"link": fg_link, "alpha_m1h": round(w1 / w2, 6), "beta_mu2h": 1.0, "gamma_tanh12": 0.0, "scale_s": round(1.0 / w2, 6), "pace_power": 0.5, "c_abs_m1h": 0.0, "c_ht_pace": 0.0}


def _score_live_48m_v3_at_halftime(df_sub: pd.DataFrame, spread_col: str, *, use_val24_for_2025: bool = True) -> np.ndarray:
    art_v3 = load_live_artifact(version="v3")
    assert art_v3 is not None, "data/models/live_48m_v3.json must exist"
    p24 = art_v3.metadata["params_val_2019_2024"]
    art_v3_24 = art_v3.model_copy(deep=True)
    art_v3_24.metadata["params"], art_v3_24.linear.coef = dict(p24), [float(p24[k]) for k in art_v3.linear.features]
    out = np.full(len(df_sub), np.nan, dtype=np.float64)
    for i, r in enumerate(df_sub.itertuples(index=False)):
        sp_v = getattr(r, spread_col)
        if pd.isna(sp_v): continue
        art_u = art_v3_24 if (use_val24_for_2025 and int(r.season) == 2025) else art_v3
        out[i] = calculate_live_win_prob(LiveCalculateRequest(
            pregame_spread_home=float(sp_v), score_diff_home=float(r.margin_1h), period=2, seconds_left_in_period=0.0,
            pace_sum=float(r.pace_sum_pit), live_fta_diff=float(r.ht_fta_diff), live_ftm_diff=float(r.live_ftm_diff_1h),
            live_pf_diff=float(r.live_all_foul_diff_1h), possession_home=0.0, next_quarter_poss_home=float(r.ht_q3_poss_home),
            live_xefg_qual_diff=float(r.ht_xefg_qual_diff), run_4m_diff=float(r.ht_run_4m_diff), is_playoffs=False,
        ), artifact=art_u).win_prob_home
    return out


def _eval_scaled_prior_baseline(df_all: pd.DataFrame, prior_map: Dict[int, Dict[str, Any]], target_col: str, scale: float, seasons: Sequence[int]) -> Dict[str, Any]:
    ms, ps, sps, yrs, gids, per_s = [], [], [], [], [], {}
    for yr in seasons:
        pf = prior_map[yr]
        tr = df_all[(df_all["season"] >= 2019) & (df_all["season"] <= yr - 1) & df_all[target_col].notna()]
        va = df_all[(df_all["season"] == yr) & df_all[target_col].notna()]
        sp_tr = scale * ((tr[pf["features"]].to_numpy(float) / pf["stds"]) @ pf["w_m"] + pf["b_m"] * tr["is_home"].to_numpy(float))
        m_tr = tr[target_col].to_numpy(float)
        s_opt = _fit_period_link_scale(sp_tr, m_tr, "logit", float(np.std(m_tr - sp_tr)))
        sp_va = scale * ((va[pf["features"]].to_numpy(float) / pf["stds"]) @ pf["w_m"] + pf["b_m"] * va["is_home"].to_numpy(float))
        p_va, m_va = _vec_link_cdf(sp_va / s_opt, "logit"), va[target_col].to_numpy(float)
        per_s[str(yr)] = compute_period_metrics(m_va, p_va, sp_va)
        ms.append(m_va); ps.append(p_va); sps.append(sp_va); yrs.append(np.full(len(va), yr, dtype=int)); gids.append(va["game_id"].astype(str).to_numpy())
    M, P, SP, YA, GA = map(np.concatenate, (ms, ps, sps, yrs, gids))
    return {"pooled": compute_period_metrics(M, P, SP), "per_season": per_s, "M": M, "P": P, "SP": SP, "YR": YA, "GID": GA}


def _eval_cv_period_candidate(
    df_dev: pd.DataFrame, prior_map: Dict[int, Dict[str, Any]], target_col: str, added_feats: Sequence[str], *,
    ridge_alpha: float = 300.0, huber_eps: float = 2.0, exp_decay: float = 0.85, link: LinkType = "logit",
    freeze_prior_hca: bool = True, simplex_reg: float = 0.005,
) -> Dict[str, Any]:
    ms, z1s, s1s, z2s, s2s, yrs = [], [], [], [], [], []
    for yr in CV_SEASONS:
        pr = fit_period_linear_experts(df_dev, added_feats, target_col=target_col, train_end=yr - 1, train_start=2019, ridge_alpha=ridge_alpha, huber_eps=huber_eps, exp_decay=exp_decay, recent_cal_yrs=4, link=link, prior_fit=prior_map[yr], prior_scale=0.50, include_prior_scale_delta=True, freeze_prior_hca=freeze_prior_hca)
        va = df_dev[(df_dev["season"] == yr) & df_dev[target_col].notna()]
        z1, s1 = _score_fitted_linear(pr["E1_ridge"], va); z2, s2 = _score_fitted_linear(pr["E2_huber"], va)
        z1s.append(z1); s1s.append(s1); z2s.append(z2); s2s.append(s2); ms.append(va[target_col].to_numpy(float)); yrs.append(np.full(len(va), yr, dtype=int))
    M, Z1, S1, Z2, S2, YA = map(np.concatenate, (ms, z1s, s1s, z2s, s2s, yrs))
    w_lock = _fit_simplex_1d_link(Z1, Z2, M, link, reg=simplex_reg)
    Z_o, S_o, fold_ws = np.empty_like(Z1), np.empty_like(S1), {}
    for yr in CV_SEASONS:
        wf = _fit_simplex_1d_link(Z1[YA != yr], Z2[YA != yr], M[YA != yr], link, reg=simplex_reg)
        fold_ws[str(yr)] = round(wf, 4); vm = YA == yr
        Z_o[vm], S_o[vm] = wf * Z1[vm] + (1.0 - wf) * Z2[vm], wf * S1[vm] + (1.0 - wf) * S2[vm]
    P_o = _vec_link_cdf(Z_o, link)
    return {"pooled": compute_period_metrics(M, P_o, S_o), "per_season": {str(yr): compute_period_metrics(M[YA == yr], P_o[YA == yr], S_o[YA == yr]) for yr in CV_SEASONS}, "w_locked_e1": round(w_lock, 4), "fold_w_e1": fold_ws}


def _verify_2h_neutral_symmetry(art: Any, df_sample: pd.DataFrame) -> Dict[str, float]:
    feats = list(art.linear.features)
    mp2 = ms2 = mz2 = mpf = msf = mzf = msig = 0.0
    for i in range(min(120, len(df_sample))):
        row = df_sample.iloc[i]
        f_ab = {c: (0.0 if c in VENUE_ZERO_ON_NEUTRAL_2H else float(row[c])) for c in feats}
        f_ba = {c: (0.0 if c in VENUE_ZERO_ON_NEUTRAL_2H else -float(row[c])) for c in feats}
        ev = {"pace_sum_pit": float(row["pace_sum_pit"]), "ht_total_pts_pace": float(row["ht_total_pts_pace"])}
        o1 = score_second_half_artifact(art, f_ab, margin_1h=float(row["margin_1h"]), even_features=ev, neutral=True)
        o2 = score_second_half_artifact(art, f_ba, margin_1h=-float(row["margin_1h"]), even_features=ev, neutral=True)
        mp2 = max(mp2, abs((o1["win_prob_2h_home"] + o2["win_prob_2h_home"]) - 1.0)); ms2 = max(ms2, abs(o1["fair_margin_2h_home"] + o2["fair_margin_2h_home"])); mz2 = max(mz2, abs(o1["z_2h"] + o2["z_2h"]))
        mpf = max(mpf, abs((o1["win_prob_final_home"] + o2["win_prob_final_home"]) - 1.0)); msf = max(msf, abs(o1["expected_final_margin"] + o2["expected_final_margin"])); mzf = max(mzf, abs(o1["z_final"] + o2["z_final"])); msig = max(msig, abs(o1["sigma_final"] - o2["sigma_final"]))
    return {"max_2h_prob_sym_err": mp2, "max_2h_margin_sym_err": ms2, "max_2h_z_sym_err": mz2, "max_final_prob_sym_err": mpf, "max_final_margin_sym_err": msf, "max_final_z_sym_err": mzf, "max_final_sigma_sym_err": msig}


def _run_second_half_2h_ablation(df_all: pd.DataFrame, v8_oot: Dict[int, Dict[str, Any]], v8_prod: Dict[str, Any], out_2h_path: Path) -> Dict[str, Any]:
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    b0_cv = _eval_scaled_prior_baseline(df_dev, v8_oot, "margin_2h_incl_ot", 0.50, CV_SEASONS)
    b0_ll = b0_cv["pooled"]["log_loss"]

    solo_rows: List[Dict[str, Any]] = []
    for name, fl in PROMPT_SOLO_SPECS_2H:
        r = _eval_cv_period_candidate(df_dev, v8_oot, "margin_2h_incl_ot", fl, ridge_alpha=300.0, huber_eps=2.0, exp_decay=0.85, link="logit")
        p = r["pooled"]; w_ll = sum(1 for yr in CV_SEASONS if r["per_season"][str(yr)]["log_loss"] < b0_cv["per_season"][str(yr)]["log_loss"])
        solo_rows.append({"name": name, "features": list(fl), "cv_log_loss": p["log_loss"], "delta_bps_vs_scaled_v8": round((p["log_loss"] - b0_ll) * 1e4, 2), "wins_correct": p["wins_correct"], "n_decided": p["n_decided"], "accuracy_pct": p["accuracy_pct"], "delta_wins_vs_scaled_v8": int(p["wins_correct"] - b0_cv["pooled"]["wins_correct"]), "margin_mae": p["margin_mae"], "margin_rmse": p["margin_rmse"], "seasons_won_ll": f"{w_ll}/5"})
    solo_rows.sort(key=lambda x: x["cv_log_loss"])

    bnames, ps_rows, best_feats, best_ps_ll = list(BLOCKS_2H.keys()), [], (), 1e9
    for bits in itertools.product([0, 1], repeat=len(bnames)):
        act = [bnames[i] for i, b in enumerate(bits) if b]
        fl = tuple(dict.fromkeys(f for bn in act for f in BLOCKS_2H[bn]))
        r = _eval_cv_period_candidate(df_dev, v8_oot, "margin_2h_incl_ot", fl, ridge_alpha=300.0, huber_eps=2.0, exp_decay=0.85, link="logit")
        p = r["pooled"]
        w_ll = sum(1 for yr in CV_SEASONS if r["per_season"][str(yr)]["log_loss"] < b0_cv["per_season"][str(yr)]["log_loss"])
        w_mae = sum(1 for yr in CV_SEASONS if r["per_season"][str(yr)]["margin_mae"] < b0_cv["per_season"][str(yr)]["margin_mae"])
        ps_rows.append({"subset": "+".join(act) if act else "v8_scale_only", "blocks": act, "n_added_features": len(fl), "added_features": list(fl), "cv_log_loss": p["log_loss"], "delta_bps_vs_scaled_v8": round((p["log_loss"] - b0_ll) * 1e4, 2), "wins_correct": p["wins_correct"], "n_decided": p["n_decided"], "accuracy_pct": p["accuracy_pct"], "delta_wins_vs_scaled_v8": int(p["wins_correct"] - b0_cv["pooled"]["wins_correct"]), "margin_mae": p["margin_mae"], "margin_rmse": p["margin_rmse"], "ll_seasons_won": f"{w_ll}/5", "mae_seasons_won": f"{w_mae}/5"})
        if p["log_loss"] < best_ps_ll:
            best_ps_ll, best_feats = p["log_loss"], fl
    ps_rows.sort(key=lambda x: x["cv_log_loss"])

    grid_rows: List[Dict[str, Any]] = []
    best_g: Optional[Tuple[float, float, float, float, LinkType, float, Dict[str, Any]]] = None
    for alp in GRID_2H_ALPHAS:
        for heps in GRID_HUBER_EPS:
            for lk in GRID_LINKS:
                for dec in GRID_DECAYS:
                    r = _eval_cv_period_candidate(df_dev, v8_oot, "margin_2h_incl_ot", best_feats, ridge_alpha=alp, huber_eps=heps, exp_decay=dec, link=lk)
                    p = r["pooled"]; w_ll = sum(1 for yr in CV_SEASONS if r["per_season"][str(yr)]["log_loss"] < b0_cv["per_season"][str(yr)]["log_loss"])
                    grid_rows.append({"ridge_alpha": alp, "huber_eps": heps, "link": lk, "exp_decay": dec, "cv_log_loss": p["log_loss"], "delta_bps_vs_scaled_v8": round((p["log_loss"] - b0_ll) * 1e4, 2), "brier": p["brier"], "wins_correct": p["wins_correct"], "n_decided": p["n_decided"], "accuracy_pct": p["accuracy_pct"], "margin_mae": p["margin_mae"], "margin_rmse": p["margin_rmse"], "w_e1": r["w_locked_e1"], "ll_seasons_won": f"{w_ll}/5"})
                    if best_g is None or (p["log_loss"], p["brier"]) < (best_g[0], best_g[1]):
                        best_g = (p["log_loss"], p["brier"], alp, heps, lk, dec, r)
    grid_rows.sort(key=lambda x: (x["cv_log_loss"], x["brier"]))
    assert best_g is not None
    _, _, win_alp, win_eps, win_link, win_dec, win_cv = best_g
    w_e1_lock, w_e2_lock = float(win_cv["w_locked_e1"]), round(1.0 - float(win_cv["w_locked_e1"]), 4)

    fg_link_cv, win_fg_link, best_fg_ll = [], "probit", 1e9
    for flk in GRID_LINKS:
        yf_l, pf_l = [], []
        for yr in CV_SEASONS:
            tr = df_dev[(df_dev["season"] >= 2019) & (df_dev["season"] <= yr - 1) & df_dev["margin_2h_incl_ot"].notna()]
            va = df_dev[(df_dev["season"] == yr) & df_dev["margin_2h_incl_ot"].notna()]
            pr = fit_period_linear_experts(df_dev, best_feats, target_col="margin_2h_incl_ot", train_end=yr - 1, train_start=2019, ridge_alpha=win_alp, huber_eps=win_eps, exp_decay=win_dec, recent_cal_yrs=4, link=win_link, prior_fit=v8_oot[yr], prior_scale=0.50, include_prior_scale_delta=True, freeze_prior_hca=True)
            w1 = float(win_cv["fold_w_e1"][str(yr)])
            cb = combine_period_experts(pr["E1_ridge"], pr["E2_huber"], w1, 1.0 - w1)
            fg_sp = _fit_halftime_final_win_spec_honest(tr, cb, v8_oot[yr], fg_link=flk)
            _, _, p_fg_y, _ = score_second_half_dataframe_pure_json(build_second_half_pure_json_artifact(cb, metadata={"halftime_final_win_spec": fg_sp}), va)
            yf_l.append(va["home_win"].to_numpy(float)); pf_l.append(p_fg_y)
        fm = _compute_binary_metrics(np.concatenate(yf_l), np.concatenate(pf_l))
        fg_link_cv.append({"fg_link": flk, **fm})
        if fm["log_loss"] < best_fg_ll:
            best_fg_ll, win_fg_link = fm["log_loss"], flk

    all_eval_seasons = (2021, 2022, 2023, 2024, 2025, 2026, 2027)
    b0_ot = _eval_scaled_prior_baseline(df_all, v8_oot, "margin_2h_incl_ot", 0.50, all_eval_seasons)
    b0_rg = _eval_scaled_prior_baseline(df_all, v8_oot, "margin_2h_reg", 0.50, all_eval_seasons)

    oot_frames: List[pd.DataFrame] = []
    for yr in all_eval_seasons:
        tr = df_all[(df_all["season"] >= 2019) & (df_all["season"] <= yr - 1) & df_all["margin_2h_incl_ot"].notna()]
        va = df_all[(df_all["season"] == yr) & df_all["margin_2h_incl_ot"].notna()].reset_index(drop=True).copy()
        pr = fit_period_linear_experts(df_all, best_feats, target_col="margin_2h_incl_ot", train_end=yr - 1, train_start=2019, ridge_alpha=win_alp, huber_eps=win_eps, exp_decay=win_dec, recent_cal_yrs=4, link=win_link, prior_fit=v8_oot[yr], prior_scale=0.50, include_prior_scale_delta=True, freeze_prior_hca=True)
        w1 = float(win_cv["fold_w_e1"][str(yr)]) if yr in CV_SEASONS else w_e1_lock
        cb = combine_period_experts(pr["E1_ridge"], pr["E2_huber"], w1, 1.0 - w1)
        fg_sp = _fit_halftime_final_win_spec_honest(tr, cb, v8_oot[yr], fg_link=win_fg_link)
        p2, mu2, pfg, expfg = score_second_half_dataframe_pure_json(build_second_half_pure_json_artifact(cb, metadata={"halftime_final_win_spec": fg_sp}), va)
        va["p_2h"], va["mu_2h"], va["p_fg"], va["exp_fg"] = p2, mu2, pfg, expfg
        oot_frames.append(va)
    oot = pd.concat(oot_frames, ignore_index=True)
    oot = oot.merge(pd.DataFrame({"game_id": b0_ot["GID"], "p_b0_ot": b0_ot["P"], "sp_b0_ot": b0_ot["SP"]}), on="game_id", how="inner")
    oot = oot.merge(pd.DataFrame({"game_id": b0_rg["GID"], "p_b0_rg": b0_rg["P"], "sp_b0_rg": b0_rg["SP"]}), on="game_id", how="inner")
    oot["p_live_v3_mu8"] = _score_live_48m_v3_at_halftime(oot, "mu_v8_oot", use_val24_for_2025=True)
    oot["p_live_v3_vegas"] = _score_live_48m_v3_at_halftime(oot, "home_team_spread", use_val24_for_2025=True)

    tr24 = df_all[(df_all["season"] >= 2019) & (df_all["season"] <= 2024) & df_all["margin_2h_incl_ot"].notna()]
    va26 = df_all[(df_all["season"] == 2026) & df_all["margin_2h_incl_ot"].notna()].reset_index(drop=True)
    pr26_24 = fit_period_linear_experts(df_all, best_feats, target_col="margin_2h_incl_ot", train_end=2024, train_start=2019, ridge_alpha=win_alp, huber_eps=win_eps, exp_decay=win_dec, recent_cal_yrs=4, link=win_link, prior_fit=v8_oot[2025], prior_scale=0.50, include_prior_scale_delta=True, freeze_prior_hca=True)
    cb26_24 = combine_period_experts(pr26_24["E1_ridge"], pr26_24["E2_huber"], w_e1_lock, w_e2_lock)
    fg26_24 = _fit_halftime_final_win_spec_honest(tr24, cb26_24, v8_oot[2025], fg_link=win_fg_link)
    p2_26a, mu2_26a, pfg_26a, _ = score_second_half_dataframe_pure_json(build_second_half_pure_json_artifact(cb26_24, metadata={"halftime_final_win_spec": fg26_24}), va26)
    ho26_a2a = {"model_2h_incl_ot": compute_period_metrics(va26["margin_2h_incl_ot"].to_numpy(float), p2_26a, mu2_26a), "halftime_final_win": _compute_binary_metrics(va26["home_win"].to_numpy(float), pfg_26a)}

    def _split_eval_2h(sub: pd.DataFrame) -> Dict[str, Any]:
        m_ot, m_rg = sub["margin_2h_incl_ot"].to_numpy(float), sub["margin_2h_reg"].to_numpy(float)
        bm_ot = compute_period_metrics(m_ot, sub["p_b0_ot"].to_numpy(), sub["sp_b0_ot"].to_numpy())
        mm_ot = compute_period_metrics(m_ot, sub["p_2h"].to_numpy(), sub["mu_2h"].to_numpy(), bench_log_loss=bm_ot["log_loss"])
        mm_ot.update({"delta_bps_vs_scaled_v8": round((mm_ot["log_loss"] - bm_ot["log_loss"]) * 1e4, 2), "delta_wins_vs_scaled_v8": int(mm_ot["wins_correct"] - bm_ot["wins_correct"]), "delta_mae_vs_scaled_v8": round(mm_ot["margin_mae"] - bm_ot["margin_mae"], 4), "delta_rmse_vs_scaled_v8": round(mm_ot["margin_rmse"] - bm_ot["margin_rmse"], 4)})
        bm_rg = compute_period_metrics(m_rg, sub["p_b0_rg"].to_numpy(), sub["sp_b0_rg"].to_numpy())
        mm_rg = compute_period_metrics(m_rg, sub["p_2h"].to_numpy(), sub["mu_2h"].to_numpy(), bench_log_loss=bm_rg["log_loss"])
        mm_rg.update({"delta_bps_vs_scaled_v8": round((mm_rg["log_loss"] - bm_rg["log_loss"]) * 1e4, 2), "delta_wins_vs_scaled_v8": int(mm_rg["wins_correct"] - bm_rg["wins_correct"]), "delta_mae_vs_scaled_v8": round(mm_rg["margin_mae"] - bm_rg["margin_mae"], 4)})
        tiers_m = evaluate_second_half_decision_tiers_on_split(m_ot, sub["p_2h"].to_numpy(), tier_rules=SECOND_HALF_V1_DECISION_TIERS, prior_mu_home=sub["mu_v8_oot"].to_numpy(), margin_1h=sub["margin_1h"].to_numpy(), b2b_diff=sub["b2b_diff"].to_numpy(), total_missing_par=sub["total_missing_par"].to_numpy())
        tiers_b = evaluate_second_half_decision_tiers_on_split(m_ot, sub["p_b0_ot"].to_numpy(), tier_rules=SECOND_HALF_V1_DECISION_TIERS, prior_mu_home=sub["mu_v8_oot"].to_numpy(), margin_1h=sub["margin_1h"].to_numpy(), b2b_diff=sub["b2b_diff"].to_numpy(), total_missing_par=sub["total_missing_par"].to_numpy())
        y_f = sub["home_win"].to_numpy(float)
        v3_m = _compute_binary_metrics(y_f, sub["p_live_v3_mu8"].to_numpy())
        fg_m = _compute_binary_metrics(y_f, sub["p_fg"].to_numpy(), ref_ll=v3_m["log_loss"])
        fg_m["delta_wins_vs_live_48m_v3"] = int(fg_m["wins_correct"] - v3_m["wins_correct"])
        vm = sub["p_live_v3_vegas"].notna().to_numpy()
        v3_veg = _compute_binary_metrics(y_f[vm], sub.loc[vm, "p_live_v3_vegas"].to_numpy()) if vm.any() else {}
        return {"model_2h_incl_ot": mm_ot, "scaled_v8_2h_incl_ot": bm_ot, "model_2h_reg": mm_rg, "scaled_v8_2h_reg": bm_rg, "decision_tiers_2h": tiers_m, "baseline_decision_tiers_2h": tiers_b, "halftime_final_win_model": fg_m, "live_48m_v3_halftime_mu_v8": v3_m, "live_48m_v3_halftime_vegas_ref": v3_veg}

    locked_splits = {
        "cv_2021_2025": _split_eval_2h(oot[oot["season"].isin(CV_SEASONS)]), "val_2025": _split_eval_2h(oot[oot["season"] == 2025]),
        "holdout_2026": _split_eval_2h(oot[oot["season"] == 2026]), "forward_2027": _split_eval_2h(oot[oot["season"] == 2027]),
        "recent_2025_2027": _split_eval_2h(oot[oot["season"].isin([2025, 2026, 2027])]), "pooled_2021_2027": _split_eval_2h(oot),
    }

    cv_m, cv_b = locked_splits["cv_2021_2025"]["model_2h_incl_ot"], locked_splits["cv_2021_2025"]["scaled_v8_2h_incl_ot"]
    pl_m, pl_b = locked_splits["pooled_2021_2027"]["model_2h_incl_ot"], locked_splits["pooled_2021_2027"]["scaled_v8_2h_incl_ot"]
    rec_fg, rec_v3 = locked_splits["recent_2025_2027"]["halftime_final_win_model"], locked_splits["recent_2025_2027"]["live_48m_v3_halftime_mu_v8"]
    pl_fg, pl_v3 = locked_splits["pooled_2021_2027"]["halftime_final_win_model"], locked_splits["pooled_2021_2027"]["live_48m_v3_halftime_mu_v8"]
    promoted = bool(
        cv_m["log_loss"] < cv_b["log_loss"] and cv_m["margin_mae"] < cv_b["margin_mae"] and cv_m["margin_rmse"] < cv_b["margin_rmse"]
        and pl_m["log_loss"] < pl_b["log_loss"] and pl_m["margin_mae"] < pl_b["margin_mae"] and pl_m["margin_rmse"] < pl_b["margin_rmse"]
        and pl_m["wins_correct"] > pl_b["wins_correct"]
        and rec_fg["log_loss"] < rec_v3["log_loss"] and pl_fg["log_loss"] < pl_v3["log_loss"]
    )

    art_info: Dict[str, Any] = {"promoted": promoted, "path": str(out_2h_path.relative_to(REPO_ROOT))}
    if promoted:
        tr_prod = df_all[(df_all["season"] >= 2019) & (df_all["season"] <= 2026) & df_all["margin_2h_incl_ot"].notna()]
        pr_prod = fit_period_linear_experts(df_all, best_feats, target_col="margin_2h_incl_ot", train_end=2026, train_start=2019, ridge_alpha=win_alp, huber_eps=win_eps, exp_decay=win_dec, recent_cal_yrs=4, link=win_link, prior_fit=v8_prod, prior_scale=0.50, include_prior_scale_delta=True, freeze_prior_hca=True)
        cb_prod = combine_period_experts(pr_prod["E1_ridge"], pr_prod["E2_huber"], w_e1_lock, w_e2_lock)
        fg_prod = _fit_halftime_final_win_spec_honest(tr_prod, cb_prod, v8_prod, fg_link=win_fg_link)
        metrics_exp = {sk: {k: float(v) for k, v in locked_splits[sk]["model_2h_incl_ot"].items() if isinstance(v, (int, float))} for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "recent_2025_2027", "pooled_2021_2027")}
        metrics_exp["halftime_final_win"] = {f"{sk}_log_loss": float(locked_splits[sk]["halftime_final_win_model"]["log_loss"]) for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "recent_2025_2027", "pooled_2021_2027")}
        metrics_exp["live_48m_v3_halftime_baseline"] = {f"{sk}_log_loss": float(locked_splits[sk]["live_48m_v3_halftime_mu_v8"]["log_loss"]) for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "recent_2025_2027", "pooled_2021_2027")}
        art = build_second_half_pure_json_artifact(
            cb_prod, model_family="nba_second_half_v1", market_segment="2H", version="1.0.0", val_seasons=(2025,), holdout_seasons=(2026,),
            metadata={
                "selected_family": "transfer_prior_v8_ridge_huber_simplex_collapsed_linear_2h",
                "prior_base_model": "nba_regseason_v8", "prior_nominal_scale": 0.50,
                "effective_v8_scale_prod": cb_prod["effective_v7_scale"], "added_dedicated_features": list(best_feats),
                "simplex_weights": {"E1_ridge": w_e1_lock, "E2_huber": w_e2_lock},
                "grid_winner": {"ridge_alpha": win_alp, "huber_eps": win_eps, "link": win_link, "exp_decay": win_dec},
                "halftime_final_win_spec": fg_prod, "decision_tiers": SECOND_HALF_V1_DECISION_TIERS,
                "live_team_feature_keys": {**LIVE_TEAM_FEATURE_KEYS_V8, "v10b_second_half_2h": {"exporter": "ml.second_half_model.export_latest_team_second_half", "team_keys": ["adj_2h_3reg_net", "fast_2h_net_delta", "pace_2h", "pit_fg3_pct", "pit_efg_pct", "pit_tov_per_poss", "pit_1h_pts", "pit_1h_poss"], "produces_matchup_features": [f for f in best_feats if f in PIT_2H_ODD_FEATURES], "halftime_live_features": [f for f in best_feats if f in HALFTIME_LIVE_ODD_FEATURES]}},
            },
            metrics=metrics_exp,
        )
        sym = _verify_2h_neutral_symmetry(art, oot[oot["season"] == 2027])
        if max(sym.values()) > 1e-12:
            raise RuntimeError(f"2H neutral antisymmetry failed: {sym}")
        s27_df = oot[oot["season"] == 2027].reset_index(drop=True)
        p2_chk, mu2_chk, pfg_chk, _ = score_second_half_dataframe_pure_json(art, s27_df)
        save_second_half_artifact(art, out_2h_path)
        art_info.update({
            "kind": art.kind, "model_family": "nba_second_half_v1", "version": art.version, "link": art.link,
            "n_features": len(art.linear.features), "sigma_margin": art.sigma_margin, "halftime_final_win_spec": fg_prod,
            "sha256": art.sha256, "neutral_antisymmetry": sym,
            "parity_2027": {"max_2h_prob_diff": float(np.max(np.abs(p2_chk - s27_df["p_2h"].to_numpy()))), "max_2h_margin_diff": float(np.max(np.abs(mu2_chk - s27_df["mu_2h"].to_numpy()))), "max_fg_prob_diff": float(np.max(np.abs(pfg_chk - s27_df["p_fg"].to_numpy())))},
        })
    return {
        "segment": "2H", "model_family": "nba_second_half_v1", "selected_added_features": list(best_feats),
        "selected_hyperparams": {"ridge_alpha": win_alp, "huber_eps": win_eps, "link": win_link, "exp_decay": win_dec, "w_e1": w_e1_lock, "w_e2": w_e2_lock, "fg_link": win_fg_link},
        "solo_ablations_cv_2021_2025": solo_rows, "powerset_2x4_cv_2021_2025": ps_rows,
        "bounded_grid_top12_cv_2021_2025": grid_rows[:12], "bounded_grid_total_configs": len(grid_rows),
        "halftime_final_win_link_cv_2021_2025": fg_link_cv,
        "locked_splits": {**locked_splits, "holdout_2026_tr_le_2024": ho26_a2a},
        "cv_2021_2025_per_season": win_cv["per_season"], "artifact": art_info,
    }


def _run_first_half_v2_ablation(
    df_all: pd.DataFrame, v8_oot: Dict[int, Dict[str, Any]], v8_prod: Dict[str, Any],
    v7_oot: Dict[int, Dict[str, Any]], out_1h_v2_path: Path,
) -> Dict[str, Any]:
    df_dev, base10 = df_all[df_all["season"] <= 2025].reset_index(drop=True), list(FIRST_HALF_V1_ADDED_FEATURES)
    v1_frames = []
    for yr in (2021, 2022, 2023, 2024, 2025, 2026, 2027):
        va = df_all[(df_all["season"] == yr) & df_all["margin_1h"].notna()].reset_index(drop=True).copy()
        pr = fit_period_linear_experts(df_all, base10, target_col="margin_1h", train_end=yr - 1, train_start=2019, ridge_alpha=800.0, huber_eps=1.5, exp_decay=0.85, recent_cal_yrs=4, link="logit", prior_fit=v7_oot[yr], prior_scale=0.50, include_prior_scale_delta=True, freeze_prior_hca=True)
        art_v1 = build_period_pure_json_artifact(combine_period_experts(pr["E1_ridge"], pr["E2_huber"], 0.5, 0.5), model_family="nba_first_half_v1", market_segment="1H")
        va["p_v1"], va["sp_v1"] = score_period_dataframe_pure_json(art_v1, va)
        v1_frames.append(va[["game_id", "p_v1", "sp_v1"]])
    v1_ref_df = pd.concat(v1_frames, ignore_index=True)
    cv_v1_sub = df_dev[df_dev["season"].isin(CV_SEASONS) & df_dev["margin_1h"].notna()].merge(v1_ref_df, on="game_id", how="inner")
    v1_cv_m = compute_period_metrics(cv_v1_sub["margin_1h"].to_numpy(float), cv_v1_sub["p_v1"].to_numpy(), cv_v1_sub["sp_v1"].to_numpy())

    cand_specs = [
        ("v7_prior+1H_v1_base10", "v7", tuple(base10)),
        ("v7_prior+base10+churn", "v7", tuple(base10 + ["churn_adj_drtg_diff"])),
        ("v7_prior+base10+dep70d", "v7", tuple(base10 + ["departed_darko_70d_diff"])),
        ("v7_prior+base10+churn+dep70d", "v7", tuple(base10 + ["churn_adj_drtg_diff", "departed_darko_70d_diff"])),
        ("v8_prior+1H_v1_base10", "v8", tuple(base10)),
        ("v8_prior+base10+churn", "v8", tuple(base10 + ["churn_adj_drtg_diff"])),
        ("v8_prior+base10+dep70d", "v8", tuple(base10 + ["departed_darko_70d_diff"])),
        ("v8_prior+base10+churn+dep70d", "v8", tuple(base10 + ["churn_adj_drtg_diff", "departed_darko_70d_diff"])),
        ("v8_prior+base10+churn+dep70d+both_m", "v8", tuple(base10 + ["churn_adj_drtg_diff", "departed_darko_70d_diff", "both_meaningless_net_diff"])),
    ]
    ab_rows: List[Dict[str, Any]] = []
    for cname, ptag, fl in cand_specs:
        r = _eval_cv_period_candidate(df_dev, v8_oot if ptag == "v8" else v7_oot, "margin_1h", fl, ridge_alpha=800.0, huber_eps=1.5, exp_decay=0.85, link="logit", simplex_reg=0.0)
        p = r["pooled"]
        ab_rows.append({"name": cname, "prior": ptag, "added_features": list(fl), "cv_log_loss": p["log_loss"], "delta_bps_vs_1h_v1": round((p["log_loss"] - v1_cv_m["log_loss"]) * 1e4, 2), "wins_correct": p["wins_correct"], "delta_wins_vs_1h_v1": int(p["wins_correct"] - v1_cv_m["wins_correct"]), "accuracy_pct": p["accuracy_pct"], "margin_mae": p["margin_mae"], "margin_rmse": p["margin_rmse"], "w_e1": r["w_locked_e1"]})
    # Select strictly on 2021-2025 CV: prefer candidates beating v1 on BOTH LL & Wins, then lowest LL
    ab_rows.sort(key=lambda x: (0 if (x["delta_bps_vs_1h_v1"] < 0.0 and x["delta_wins_vs_1h_v1"] > 0) else 1, x["cv_log_loss"]))
    top_c = ab_rows[0]
    win_cname, win_ptag, win_feats = top_c["name"], top_c["prior"], tuple(top_c["added_features"])
    win_pm = v8_oot if win_ptag == "v8" else v7_oot

    g_rows: List[Dict[str, Any]] = []
    best_g: Optional[Tuple[int, float, float, float, float, LinkType, float, Dict[str, Any]]] = None
    for alp in GRID_1H_ALPHAS:
        for heps in GRID_HUBER_EPS:
            for lk in GRID_LINKS:
                for dec in GRID_DECAYS:
                    r = _eval_cv_period_candidate(df_dev, win_pm, "margin_1h", win_feats, ridge_alpha=alp, huber_eps=heps, exp_decay=dec, link=lk, simplex_reg=0.0)
                    p = r["pooled"]
                    dw = int(p["wins_correct"] - v1_cv_m["wins_correct"])
                    g_rows.append({"ridge_alpha": alp, "huber_eps": heps, "link": lk, "exp_decay": dec, "cv_log_loss": p["log_loss"], "delta_bps_vs_1h_v1": round((p["log_loss"] - v1_cv_m["log_loss"]) * 1e4, 2), "brier": p["brier"], "wins_correct": p["wins_correct"], "delta_wins_vs_1h_v1": dw, "accuracy_pct": p["accuracy_pct"], "margin_mae": p["margin_mae"], "margin_rmse": p["margin_rmse"], "w_e1": r["w_locked_e1"]})
                    key = (0 if (p["log_loss"] < v1_cv_m["log_loss"] and dw > 0) else 1, p["log_loss"], p["brier"])
                    if best_g is None or key < (best_g[0], best_g[1], best_g[2]):
                        best_g = (key[0], p["log_loss"], p["brier"], alp, heps, lk, dec, r)
    g_rows.sort(key=lambda x: (0 if (x["delta_bps_vs_1h_v1"] < 0.0 and x["delta_wins_vs_1h_v1"] > 0) else 1, x["cv_log_loss"], x["brier"]))
    assert best_g is not None
    _, _, _, win_alp, win_eps, win_link, win_dec, win_cv = best_g
    w1_lock, w2_lock = float(win_cv["w_locked_e1"]), round(1.0 - float(win_cv["w_locked_e1"]), 4)

    oot_frames = []
    for yr in (2021, 2022, 2023, 2024, 2025, 2026, 2027):
        va = df_all[(df_all["season"] == yr) & df_all["margin_1h"].notna()].reset_index(drop=True).copy()
        pr = fit_period_linear_experts(df_all, win_feats, target_col="margin_1h", train_end=yr - 1, train_start=2019, ridge_alpha=win_alp, huber_eps=win_eps, exp_decay=win_dec, recent_cal_yrs=4, link=win_link, prior_fit=win_pm[yr], prior_scale=0.50, include_prior_scale_delta=True, freeze_prior_hca=True)
        w1 = float(win_cv["fold_w_e1"][str(yr)]) if yr in CV_SEASONS else w1_lock
        art_yr = build_period_pure_json_artifact(combine_period_experts(pr["E1_ridge"], pr["E2_huber"], w1, 1.0 - w1), model_family="nba_first_half_v2", market_segment="1H", version="2.0.0")
        va["p_v2"], va["sp_v2"] = score_period_dataframe_pure_json(art_yr, va)
        oot_frames.append(va)
    oot = pd.concat(oot_frames, ignore_index=True).merge(v1_ref_df, on="game_id", how="inner")

    def _sp_1h(sub: pd.DataFrame) -> Dict[str, Any]:
        m = sub["margin_1h"].to_numpy(float)
        m1 = compute_period_metrics(m, sub["p_v1"].to_numpy(), sub["sp_v1"].to_numpy())
        m2 = compute_period_metrics(m, sub["p_v2"].to_numpy(), sub["sp_v2"].to_numpy(), bench_log_loss=m1["log_loss"])
        m2.update({"delta_bps_vs_1h_v1": round((m2["log_loss"] - m1["log_loss"]) * 1e4, 2), "delta_wins_vs_1h_v1": int(m2["wins_correct"] - m1["wins_correct"]), "delta_mae_vs_1h_v1": round(m2["margin_mae"] - m1["margin_mae"], 4), "delta_rmse_vs_1h_v1": round(m2["margin_rmse"] - m1["margin_rmse"], 4)})
        t2 = evaluate_period_decision_tiers_on_split(m, sub["p_v2"].to_numpy(), tier_rules=FIRST_HALF_V1_DECISION_TIERS, starter_net_diff=sub["darko_start5_net_diff"].to_numpy(), adj_period_net_diff=sub["adj_1h_net_diff"].to_numpy(), b2b_diff=sub["b2b_diff"].to_numpy(), total_missing_par=sub["total_missing_par"].to_numpy())
        return {"first_half_v2": m2, "first_half_v1_ref": m1, "decision_tiers_v2": t2}

    locked_splits = {
        "cv_2021_2025": _sp_1h(oot[oot["season"].isin(CV_SEASONS)]), "val_2025": _sp_1h(oot[oot["season"] == 2025]),
        "holdout_2026": _sp_1h(oot[oot["season"] == 2026]), "forward_2027": _sp_1h(oot[oot["season"] == 2027]),
        "recent_2025_2027": _sp_1h(oot[oot["season"].isin([2025, 2026, 2027])]), "pooled_2021_2027": _sp_1h(oot),
    }

    cv2, cv1 = locked_splits["cv_2021_2025"]["first_half_v2"], locked_splits["cv_2021_2025"]["first_half_v1_ref"]
    pl2, pl1 = locked_splits["pooled_2021_2027"]["first_half_v2"], locked_splits["pooled_2021_2027"]["first_half_v1_ref"]
    promoted = bool(cv2["log_loss"] < cv1["log_loss"] and cv2["wins_correct"] > cv1["wins_correct"] and pl2["log_loss"] < pl1["log_loss"] and pl2["wins_correct"] > pl1["wins_correct"])

    art_info: Dict[str, Any] = {"promoted": promoted, "path": str(out_1h_v2_path.relative_to(REPO_ROOT))}
    if promoted:
        p_prod = v8_prod if win_ptag == "v8" else v7_oot[2027]
        pr_p = fit_period_linear_experts(df_all, win_feats, target_col="margin_1h", train_end=2026, train_start=2019, ridge_alpha=win_alp, huber_eps=win_eps, exp_decay=win_dec, recent_cal_yrs=4, link=win_link, prior_fit=p_prod, prior_scale=0.50, include_prior_scale_delta=True, freeze_prior_hca=True)
        cb_p = combine_period_experts(pr_p["E1_ridge"], pr_p["E2_huber"], w1_lock, w2_lock)
        metrics_exp = {sk: {k: float(v) for k, v in locked_splits[sk]["first_half_v2"].items() if isinstance(v, (int, float))} for sk in locked_splits}
        art = build_period_pure_json_artifact(
            cb_p, model_family="nba_first_half_v2", market_segment="1H", version="2.0.0", val_seasons=(2025,), holdout_seasons=(2026,),
            metadata={
                "selected_family": "transfer_prior_v8_ridge_huber_simplex_collapsed_linear_1h_v2",
                "prior_base_model": "nba_regseason_v8" if win_ptag == "v8" else "nba_regseason_v7",
                "added_dedicated_features": list(win_feats), "simplex_weights": {"E1_ridge": w1_lock, "E2_huber": w2_lock},
                "grid_winner": {"ridge_alpha": win_alp, "huber_eps": win_eps, "link": win_link, "exp_decay": win_dec},
                "decision_tiers": FIRST_HALF_V1_DECISION_TIERS,
                "live_team_feature_keys": {**LIVE_TEAM_FEATURE_KEYS_V8, "v9_first_half_1q": {"exporter": "ml.first_half_model.export_latest_team_first_half", "produces_matchup_features": [f for f in win_feats if f in PIT_1Q_1H_ODD_FEATURES]}},
            },
            metrics=metrics_exp,
        )
        feats_1h, s27, max_sym = list(art.linear.features), oot[oot["season"] == 2027], 0.0
        for i in range(min(120, len(s27))):
            r = s27.iloc[i]
            fab = {c: (0.0 if c in VENUE_ZERO_ON_NEUTRAL_2H else float(r[c])) for c in feats_1h}
            fba = {c: (0.0 if c in VENUE_ZERO_ON_NEUTRAL_2H else -float(r[c])) for c in feats_1h}
            p1, s1, _, z1, _ = score_period_features(art, fab, neutral=True); p2, s2, _, z2, _ = score_period_features(art, fba, neutral=True)
            max_sym = max(max_sym, abs((p1 + p2) - 1.0), abs(s1 + s2), abs(z1 + z2))
        if max_sym > 1e-12:
            raise RuntimeError(f"1H v2 neutral antisymmetry failed: {max_sym}")
        save_period_artifact(art, out_1h_v2_path)
        art_info.update({"kind": art.kind, "model_family": "nba_first_half_v2", "version": art.version, "link": art.link, "n_features": len(art.linear.features), "sha256": art.sha256, "max_neutral_sym_err": max_sym})
    elif out_1h_v2_path.is_file():
        out_1h_v2_path.unlink()

    return {
        "segment": "1H_v2_vs_v1", "selected_candidate": win_cname, "selected_prior": win_ptag,
        "selected_added_features": list(win_feats),
        "selected_hyperparams": {"ridge_alpha": win_alp, "huber_eps": win_eps, "link": win_link, "exp_decay": win_dec, "w_e1": w1_lock, "w_e2": w2_lock},
        "candidate_ablations_cv_2021_2025": ab_rows, "bounded_grid_top12_cv_2021_2025": g_rows[:12],
        "bounded_grid_total_configs": len(g_rows), "locked_splits": locked_splits, "artifact": art_info,
    }


def run_v10b_pipeline(
    *, raw_dir: Path = RAW_DATA_DIR, cache_parquet: Optional[Path] = None,
    out_2h_path: Path = DEFAULT_2H_MODEL_PATH, out_1h_v2_path: Path = DEFAULT_1H_V2_MODEL_PATH,
    results_out: Path = DEFAULT_RESULTS_OUT,
) -> Dict[str, Any]:
    t0 = time.time()
    integrity_pit = verify_pit_2h_zero_leakage_and_live_parity(raw_dir=raw_dir)
    df_all = load_unified_v10b_dataset(raw_dir=raw_dir, cache_parquet=cache_parquet)
    v8_oot, v8_prod, v7_oot, _ = _fit_v8_and_v7_oot_priors(df_all)
    res_2h = _run_second_half_2h_ablation(df_all, v8_oot, v8_prod, out_2h_path)
    res_1h = _run_first_half_v2_ablation(df_all, v8_oot, v8_prod, v7_oot, out_1h_v2_path)
    iso_2h = verify_second_half_pure_json_subprocess_isolation([out_2h_path] if res_2h["artifact"]["promoted"] else [])
    iso_1h = verify_period_pure_json_subprocess_isolation([out_1h_v2_path] if res_1h["artifact"]["promoted"] else [])
    if not (iso_2h["passed"] and iso_1h["passed"]):
        raise RuntimeError(f"Pure-JSON subprocess isolation failed: 2h={iso_2h}, 1h={iso_1h}")
    report: Dict[str, Any] = {
        "schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "elapsed_sec": round(time.time() - t0, 2),
        "integrity": {"selection_strictly_2021_2025_cv": True, "zero_2026_2027_peeking": True, "market_spreads_excluded": True, "pit_2h_zero_leakage_and_live_parity": integrity_pit, "pure_json_subprocess_isolation_2h": iso_2h, "pure_json_subprocess_isolation_1h_v2": iso_1h},
        "second_half_2h": res_2h, "first_half_v2": res_1h,
    }
    _write_json_atomic(report, results_out)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="HoopsLab v10b: Dedicated 2H Halftime Model & 1H v2 Ablation.")
    ap.add_argument("--cache-parquet", type=Path, default=None, help="Optional cached unified v8 PIT parquet.")
    args = ap.parse_args(argv)
    rep = run_v10b_pipeline(cache_parquet=args.cache_parquet)
    print(f"HoopsLab v10b complete in {rep['elapsed_sec']:.1f}s")
    s2 = rep["second_half_2h"]
    print(f"\n=== 2H ({s2['model_family']}) | promoted={s2['artifact']['promoted']} | hparams={s2['selected_hyperparams']} ===")
    for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "recent_2025_2027", "pooled_2021_2027"):
        sp = s2["locked_splits"][sk]
        m, b, fg, v3, t80 = sp["model_2h_incl_ot"], sp["scaled_v8_2h_incl_ot"], sp["halftime_final_win_model"], sp["live_48m_v3_halftime_mu_v8"], sp["decision_tiers_2h"]["TRUST_80"]
        print(f"  {sk:17s} | 2H W/N={m['wins_correct']:4d}/{m['n_decided']:4d} ({m['accuracy_pct']:6.3f}%, dW={m['delta_wins_vs_scaled_v8']:+4d}) | Ties={m['n_ties']:3d} ({m['tie_rate_pct']:4.2f}%) | 2H LL={m['log_loss']:.6f} vs {b['log_loss']:.6f} ({m['delta_bps_vs_scaled_v8']:+7.2f} bps) | MAE={m['margin_mae']:.4f} ({m['delta_mae_vs_scaled_v8']:+.4f}) | T80={t80['wins']}/{t80['n_decided']} ({t80['accuracy_pct']:.1f}%, {t80['coverage_pct']:.1f}%) | HT-FG LL={fg['log_loss']:.5f} vs v3={v3['log_loss']:.5f} ({fg['delta_bps_vs_live_48m_v3']:+6.2f} bps, {fg['wins_correct']}/{fg['n_games']} {fg['accuracy_pct']:.2f}%)")
    s1 = rep["first_half_v2"]
    print(f"\n=== 1H v2 vs v1 | promoted={s1['artifact']['promoted']} | cand={s1['selected_candidate']} | hparams={s1['selected_hyperparams']} ===")
    for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "recent_2025_2027", "pooled_2021_2027"):
        sp = s1["locked_splits"][sk]; m2, m1 = sp["first_half_v2"], sp["first_half_v1_ref"]
        print(f"  {sk:17s} | 1H_v2 W/N={m2['wins_correct']:4d}/{m2['n_decided']:4d} ({m2['accuracy_pct']:6.3f}%, dW={m2['delta_wins_vs_1h_v1']:+3d}) | LL={m2['log_loss']:.6f} vs v1={m1['log_loss']:.6f} ({m2['delta_bps_vs_1h_v1']:+6.2f} bps) | MAE={m2['margin_mae']:.4f} ({m2['delta_mae_vs_1h_v1']:+.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
