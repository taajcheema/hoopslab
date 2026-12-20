#!/usr/bin/env python3
"""HoopsLab v5b Hill-Climb: Untapped NBA Context, Play-Style Splits & Live ESPN BPI.

Strict walk-forward zero-leakage protocol:
  1. Every feature & group ablation, split-half repeatability check, and candidate
     selection runs STRICTLY on <= 2025 development data:
       - Regular Season: 2021-2025 rolling OOT CV (n=6,002, train 2016..y-1)
         on top of exact `regseason_v2` (17f, alpha=150, decay=0.75, rec4yr, logit).
       - Playoffs: 2019-2025 rolling OOT CV (n=612) on top of exact `playoffs_v2`.
  2. ZERO peeking at 2026 Holdout or 2027 Unseen Forward OOS during selection.
  3. ONE-SHOT locked evaluation on 2025 Val, 2026 Holdout (tr<=2024 & tr<=2025),
     and 2027 Unseen Forward OOS vs `regseason_v2` and Vegas closing spreads,
     plus one-shot Playoff 2026 Holdout & 2019-2026 pooled vs `playoffs_v2` & Vegas.
  4. Live 2027 ESPN BPI snapshot alignment check against live 2027 HoopsLab ratings.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.features_pit import build_regseason_pit_features, export_latest_team_v2_snapshot
from ml.nba_context_pit import (
    ALL_CONTEXT_FEATURES,
    CONTEXT_FEATURE_GROUPS,
    _load_all_pbp_stats,
    build_pit_nba_context,
    export_latest_team_context,
    verify_zero_leakage,
)
from ml.playoff_features import build_pit_dataset
from ml.playoff_model import (
    CV_SEASONS as PO_CV_SEASONS,
    PLAYOFF_V2_DELTA_FEATURES,
    PLAYOFF_V2_RS_FEATURES,
    _apply_link_vec,
    _eval_vegas_oot as eval_po_vegas_oot,
    _score_model_logits,
    binary_metrics,
    fit_bayesian_transfer_model,
)
from ml.regseason_model import (
    CV_SEASONS as RS_CV_SEASONS,
    REGSEASON_V2_FEATURES,
    _eval_rolling_cv,
    _eval_vegas_oot,
    _vec_link_cdf,
    _verify_neutral_symmetry,
    build_pure_json_artifact,
    compute_classification_metrics,
    fit_margin_ridge_v2,
    score_dataframe_pure_json,
)
from pipelines.shared.espn_bpi import load_espn_bpi_snapshot

GAMES_PATH = REPO_ROOT / "data" / "raw" / "canonical_games.parquet"
PBOX_PATH = REPO_ROOT / "data" / "raw" / "canonical_player_box.parquet"
SPREADS_PATH = REPO_ROOT / "data" / "raw" / "historical_market_spreads.parquet"
OUT_JSON_PATH = REPO_ROOT / "hillclimb" / "v5b_context_bpi_results.json"

# Locked strictly from <=2025 OOT CV (zero 2026/2027 peeking)
V5B_RS_ADDED_FEATURES: Tuple[str, ...] = (
    "nat_tv_hca",
    "nba_cup_hca",
    "trans_ortg_diff",
    "trans_net_pts_rate_diff",
)
V5B_RS_FEATURES: Tuple[str, ...] = tuple(REGSEASON_V2_FEATURES) + V5B_RS_ADDED_FEATURES
V5B_PO_DELTA_ADDED: Tuple[str, ...] = ("trans_net_pts_rate_diff", "halfcourt_drtg_diff")
V5B_PO_DELTA_ADDED_3ADJ: Tuple[str, ...] = ("trans_net_pts_rate_diff", "halfcourt_drtg_3adj_diff")


def _compute_pbp_split_half_repeatability(games_df: pd.DataFrame) -> Dict[str, float]:
    """Split-half team-season correlation (first 41g vs last 41g) on 2021-2025 RS."""
    rs_dev = games_df[(games_df["season"].between(2021, 2025)) & (games_df["season_type"] == 2)].sort_values(
        ["season", "game_date", "game_id"]
    )
    pbp = _load_all_pbp_stats(range(2021, 2026), set(rs_dev["game_id"].astype(str)))
    rows: List[Dict[str, Any]] = []
    for r in rs_dev.itertuples(index=False):
        p = pbp.get(str(r.game_id))
        if not p or p.get("h_hc_poss", 0.0) < 20.0 or p.get("a_hc_poss", 0.0) < 20.0:
            continue
        for sfx, osfx, tm in (("h_", "a_", r.home_team), ("a_", "h_", r.away_team)):
            rows.append({
                "season": int(r.season), "team": str(tm),
                "hc_pts": p[sfx + "hc_pts"], "hc_poss": p[sfx + "hc_poss"],
                "opp_hc_pts": p[osfx + "hc_pts"], "opp_hc_poss": p[osfx + "hc_poss"],
                "tr_pts": p[sfx + "tr_pts"], "tr_poss": p[sfx + "tr_poss"],
                "opp_tr_pts": p[osfx + "tr_pts"], "opp_tr_poss": p[osfx + "tr_poss"],
                "tot_poss": p[sfx + "tot_poss"], "opp_tot_poss": p[osfx + "tot_poss"],
                "pot_pts": p[sfx + "pot_pts"], "opp_pot_pts": p[osfx + "pot_pts"],
                "live_tov": p[sfx + "live_tov"], "fgm": p[sfx + "fgm"],
                "ast": p[sfx + "ast_fgm"], "iso": p[sfx + "iso_fgm"],
            })
    tdf = pd.DataFrame(rows)
    tdf["half"] = (tdf.groupby(["season", "team"]).cumcount() >= 41).astype(int)
    agg = tdf.groupby(["season", "team", "half"]).sum(numeric_only=True).reset_index()
    agg["hc_ortg"] = 100.0 * agg["hc_pts"] / agg["hc_poss"]
    agg["hc_drtg"] = 100.0 * agg["opp_hc_pts"] / agg["opp_hc_poss"]
    agg["tr_freq"] = agg["tr_poss"] / agg["tot_poss"]
    agg["tr_pts_rate"] = 100.0 * agg["tr_pts"] / agg["tot_poss"]
    agg["opp_tr_pts_rate"] = 100.0 * agg["opp_tr_pts"] / agg["opp_tot_poss"]
    agg["tr_net_pts_rate"] = agg["tr_pts_rate"] - agg["opp_tr_pts_rate"]
    agg["tr_ortg"] = 100.0 * agg["tr_pts"] / agg["tr_poss"]
    agg["tr_drtg"] = 100.0 * agg["opp_tr_pts"] / agg["opp_tr_poss"]
    agg["ast_rate"] = agg["ast"] / agg["fgm"]
    agg["iso_rate"] = agg["iso"] / agg["fgm"]
    agg["pot_rate"] = 100.0 * agg["pot_pts"] / agg["tot_poss"]
    agg["opp_pot_rate"] = 100.0 * agg["opp_pot_pts"] / agg["opp_tot_poss"]
    agg["live_tov_rate"] = 100.0 * agg["live_tov"] / agg["tot_poss"]

    h0 = agg[agg["half"] == 0].set_index(["season", "team"])
    h1 = agg[agg["half"] == 1].set_index(["season", "team"])
    common = h0.index.intersection(h1.index)
    cols = (
        "hc_ortg", "hc_drtg", "tr_freq", "tr_pts_rate", "opp_tr_pts_rate", "tr_net_pts_rate",
        "tr_ortg", "tr_drtg", "ast_rate", "iso_rate", "pot_rate", "opp_pot_rate", "live_tov_rate",
    )
    return {c: round(float(np.corrcoef(h0.loc[common, c], h1.loc[common, c])[0, 1]), 4) for c in cols}


def _compute_empirical_mechanisms_dev(dev: pd.DataFrame, base_cv: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize strictly <=2025 empirical OOT residuals vs v2 & Vegas."""
    cv = dev[dev["season"].isin(RS_CV_SEASONS)].copy().reset_index(drop=True)
    cv["v2_p"] = base_cv["P"]
    sps = []
    for yr in RS_CV_SEASONS:
        f = fit_margin_ridge_v2(dev, REGSEASON_V2_FEATURES, train_end=yr - 1, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")
        va = dev[dev["season"] == yr]
        sps.append((va[list(REGSEASON_V2_FEATURES)].to_numpy(dtype=np.float64) / f["stds"]) @ f["w_m"] + f["b_m"] * va["is_home"].to_numpy(dtype=np.float64))
    cv["v2_sp"] = np.concatenate(sps)
    cv["res_m"] = cv["margin_home"] - cv["v2_sp"]
    cv["res_y"] = cv["home_win"] - cv["v2_p"]
    cv["vegas_res_m"] = cv["margin_home"] - cv["home_team_spread"]

    h = cv[cv["is_home"] == 1]
    nat1, nat0 = h[h["is_national_tv"] == 1], h[h["is_national_tv"] == 0]
    h245 = h[h["season"].isin([2024, 2025])]
    cup1, cup0 = h245[h245["is_nba_cup"] == 1], h245[h245["is_nba_cup"] == 0]
    bb = cv[cv["reg_baseball_prev_win"] != 0]
    bb_l, bb_w = bb[bb["reg_baseball_prev_win"] == -1], bb[bb["reg_baseball_prev_win"] == 1]
    return {
        "national_tv_hca_2021_2025": {
            "nat_tv_n": int(len(nat1)), "nat_tv_home_win_pct": round(float(nat1["home_win"].mean() * 100), 2),
            "nat_tv_res_margin_vs_v2": round(float(nat1["res_m"].mean()), 3),
            "nat_tv_res_win_prob_vs_v2": round(float(nat1["res_y"].mean()), 4),
            "nat_tv_res_margin_vs_vegas": round(float(nat1["vegas_res_m"].mean()), 3),
            "local_tv_n": int(len(nat0)), "local_tv_home_win_pct": round(float(nat0["home_win"].mean() * 100), 2),
            "local_tv_res_margin_vs_v2": round(float(nat0["res_m"].mean()), 3),
            "local_tv_res_win_prob_vs_v2": round(float(nat0["res_y"].mean()), 4),
            "local_tv_res_margin_vs_vegas": round(float(nat0["vegas_res_m"].mean()), 3),
            "gap_margin_pts": round(float(nat1["res_m"].mean() - nat0["res_m"].mean()), 3),
            "gap_home_win_pp": round(float((nat1["home_win"].mean() - nat0["home_win"].mean()) * 100), 2),
        },
        "nba_cup_hca_2024_2025": {
            "cup_n": int(len(cup1)), "cup_home_win_pct": round(float(cup1["home_win"].mean() * 100), 2),
            "cup_res_margin_vs_v2": round(float(cup1["res_m"].mean()), 3),
            "cup_res_margin_vs_vegas": round(float(cup1["vegas_res_m"].mean()), 3),
            "non_cup_n": int(len(cup0)), "non_cup_home_win_pct": round(float(cup0["home_win"].mean() * 100), 2),
            "non_cup_res_margin_vs_v2": round(float(cup0["res_m"].mean()), 3),
            "non_cup_res_margin_vs_vegas": round(float(cup0["vegas_res_m"].mean()), 3),
        },
        "baseball_series_zigzag_2021_2025": {
            "n_games": int(len(bb)),
            "prev_loser_home_res_margin": round(float(bb_l["res_m"].mean()), 3),
            "prev_winner_home_res_margin": round(float(bb_w["res_m"].mean()), 3),
            "margin_zigzag_pts": round(float(bb_l["res_m"].mean() - bb_w["res_m"].mean()), 3),
        },
    }


def _run_rs_ablations_dev(dev: pd.DataFrame) -> Dict[str, Any]:
    """Run all individual, group, and forward-greedy ablations strictly on 2021-2025 CV."""
    base_cv = _eval_rolling_cv(dev, REGSEASON_V2_FEATURES, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")
    base_cv19 = _eval_rolling_cv(dev, REGSEASON_V2_FEATURES, train_start=2019, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")
    bll, brmse = base_cv["pooled"]["log_loss"], base_cv["pooled"]["margin_rmse"]
    bll19 = base_cv19["pooled"]["log_loss"]

    def _summarize(feats: Sequence[str]) -> Dict[str, Any]:
        r = _eval_rolling_cv(dev, feats, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")
        r19 = _eval_rolling_cv(dev, feats, train_start=2019, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")
        p = r["pooled"]
        wins = sum(1 for yr in base_cv["per_season"] if r["per_season"][yr]["log_loss"] < base_cv["per_season"][yr]["log_loss"])
        per_bps = {yr: round((r["per_season"][yr]["log_loss"] - base_cv["per_season"][yr]["log_loss"]) * 1e4, 2) for yr in base_cv["per_season"]}
        return {
            "n_features": len(feats), "cv_log_loss": p["log_loss"], "delta_ll_bps": round((p["log_loss"] - bll) * 1e4, 2),
            "delta_ll_tr19_bps": round((r19["pooled"]["log_loss"] - bll19) * 1e4, 2),
            "brier": p["brier"], "accuracy_pct": p["accuracy_pct"], "margin_rmse": p["margin_rmse"],
            "delta_rmse": round(p["margin_rmse"] - brmse, 4), "seasons_won": f"{wins}/5", "per_season_delta_bps": per_bps,
        }

    single_rows: List[Dict[str, Any]] = []
    for grp, cols in CONTEXT_FEATURE_GROUPS.items():
        for c in cols:
            feats = list(REGSEASON_V2_FEATURES) + [c]
            row = _summarize(feats)
            f25 = fit_margin_ridge_v2(dev, feats, train_end=2025, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")
            row["group"], row["feature"], row["margin_pts_per_std_2025"] = grp, c, round(float(f25["w_m"][-1]), 4)
            single_rows.append(row)

    # Also test bounded crowd_fill_hca diagnostic (fixing 2021 15-sigma empty-arena scaling)
    dev_cf = dev.copy()
    dev_cf["crowd_fill_hca_clipped"] = np.clip(dev_cf["crowd_fill_hca"], -0.25, 0.15)
    rcf = _eval_rolling_cv(dev_cf, list(REGSEASON_V2_FEATURES) + ["crowd_fill_hca_clipped"], train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")
    crowd_clip_diag = {
        "cv_log_loss": rcf["pooled"]["log_loss"],
        "delta_ll_bps": round((rcf["pooled"]["log_loss"] - bll) * 1e4, 2),
        "per_season_delta_bps": {yr: round((rcf["per_season"][yr]["log_loss"] - base_cv["per_season"][yr]["log_loss"]) * 1e4, 2) for yr in base_cv["per_season"]},
    }

    group_rows: Dict[str, Dict[str, Any]] = {}
    for grp, cols in CONTEXT_FEATURE_GROUPS.items():
        group_rows[grp] = {**_summarize(list(REGSEASON_V2_FEATURES) + list(cols)), "features": list(cols)}

    # Forward greedy trajectory on strictly <=2025 CV
    greedy_cands = [r["feature"] for r in single_rows if r["delta_ll_bps"] < 0.0 and r["feature"] != "is_national_tv" and r["feature"] != "is_nba_cup"]
    greedy_steps: List[Dict[str, Any]] = []
    sel: List[str] = []
    cur_ll = bll
    for step in range(5):
        best_f, best_res = None, None
        for c in greedy_cands:
            if c in sel:
                continue
            res = _summarize(list(REGSEASON_V2_FEATURES) + sel + [c])
            if best_res is None or res["cv_log_loss"] < best_res["cv_log_loss"]:
                best_f, best_res = c, res
        if best_f is None or best_res is None or (cur_ll - best_res["cv_log_loss"]) < 1e-5:
            break
        step_bps = round((best_res["cv_log_loss"] - cur_ll) * 1e4, 2)
        sel.append(best_f)
        cur_ll = best_res["cv_log_loss"]
        greedy_steps.append({"step": step + 1, "added": best_f, "step_delta_bps": step_bps, **best_res})

    return {
        "base_v2_cv": base_cv["pooled"],
        "base_v2_cv_per_season": base_cv["per_season"],
        "base_v2_cv_tr19": base_cv19["pooled"],
        "single_feature_ablations": sorted(single_rows, key=lambda r: r["delta_ll_bps"]),
        "group_ablations": group_rows,
        "crowd_fill_clipped_diagnostic": crowd_clip_diag,
        "forward_greedy_cv": greedy_steps,
        "empirical_mechanisms": _compute_empirical_mechanisms_dev(dev, base_cv),
    }


def _eval_locked_rs_splits(df_all: pd.DataFrame, features: Sequence[str], label: str) -> Dict[str, Any]:
    """One-shot locked evaluation across 2021-2025 CV, 2025 Val, 2026 HO (a2a & exp), 2027 OOS."""
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    cv = _eval_rolling_cv(df_dev, features, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")

    def _score_split(season: int, train_end: int) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, float]:
        fitted = fit_margin_ridge_v2(df_all, features, train_end=train_end, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")
        art = build_pure_json_artifact(fitted, kind="nba_regseason_v2", version="5b.0.0")
        va = df_all[df_all["season"] == season].reset_index(drop=True)
        p, sp = score_dataframe_pure_json(art, va, features)
        sym_err = _verify_neutral_symmetry(art, va)
        m = compute_classification_metrics(va["home_win"].to_numpy(dtype=np.float64), p, margin_true=va["margin_home"].to_numpy(dtype=np.float64), spread_pred=sp)
        return m, va["home_win"].to_numpy(dtype=np.float64), p, sym_err

    m25, _, _, sym25 = _score_split(2025, 2024)
    m26a, _, _, sym26a = _score_split(2026, 2024)
    m26e, y26, p26, sym26e = _score_split(2026, 2025)
    m27, y27, p27, sym27 = _score_split(2027, 2026)

    y_pool = np.concatenate([cv["Y"], y26, y27])
    p_pool = np.concatenate([cv["P"], p26, p27])
    pooled_21_27 = compute_classification_metrics(y_pool, p_pool)

    # Fit production weights (train<=2026) for inspection
    f_prod = fit_margin_ridge_v2(df_all, features, train_end=2026, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")
    added_w = {
        features[i]: {"std": round(float(f_prod["stds"][i]), 4), "margin_pts_per_std": round(float(f_prod["w_m"][i]), 4), "logit_per_std": round(float(f_prod["w_z"][i]), 5)}
        for i in range(len(REGSEASON_V2_FEATURES), len(features))
    }
    return {
        "label": label, "n_features": len(features), "added_features": list(features[len(REGSEASON_V2_FEATURES):]),
        "cv_2021_2025": cv["pooled"], "cv_per_season": cv["per_season"],
        "val_2025": m25, "holdout_2026_tr_le_2024": m26a, "holdout_2026": m26e, "forward_2027": m27,
        "pooled_2021_2027": pooled_21_27, "max_neutral_symmetry_err": max(sym25, sym26a, sym26e, sym27),
        "prod_added_weights_tr2026": added_w,
    }


def _run_playoff_ablations_and_locked(ctx_df: pd.DataFrame, spreads_df: pd.DataFrame) -> Dict[str, Any]:
    """Run strictly 2019-2025 Playoff OOT CV ablations, then one-shot 2026 Holdout & pooled."""
    po_df = build_pit_dataset(seasons=tuple(range(2015, 2027)))
    po_df = po_df.merge(ctx_df[["game_id"] + list(ALL_CONTEXT_FEATURES)], on="game_id", how="left")
    po_df = po_df.merge(spreads_df[["game_id", "home_team_spread"]], on="game_id", how="left")
    for c in ALL_CONTEXT_FEATURES:
        po_df[c] = po_df[c].fillna(0.0)

    def _eval_po(rs_f: Sequence[str], d_f: Sequence[str], seasons: Sequence[int]) -> Dict[str, Any]:
        ys, ps, per = [], [], {}
        for yr in seasons:
            m = fit_bayesian_transfer_model(po_df[po_df["season"] < yr], yr, rs_feats=rs_f, delta_feats=d_f)
            va = po_df[(po_df["season"] == yr) & (po_df["season_type"] == 3)]
            p = _apply_link_vec(_score_model_logits(m, va), m["link"])
            y = va["home_win"].to_numpy(dtype=np.float64)
            per[str(yr)] = binary_metrics(y, p)
            ys.append(y); ps.append(p)
        Y, P = np.concatenate(ys), np.concatenate(ps)
        p_c = np.clip(P, 1e-6, 1.0 - 1e-6)
        return {
            "n_games": int(len(Y)),
            "log_loss": round(float(-np.mean(Y * np.log(p_c) + (1.0 - Y) * np.log(1.0 - p_c))), 6),
            "brier": round(float(np.mean((P - Y) ** 2)), 6),
            "accuracy_pct": round(float(np.mean((P >= 0.5) == (Y >= 0.5)) * 100.0), 2),
            "per_season": per,
        }

    # 1. STRICTLY 2019-2025 OOT CV ABLATIONS (ZERO 2026 PEEKING!)
    base_cv = _eval_po(PLAYOFF_V2_RS_FEATURES, PLAYOFF_V2_DELTA_FEATURES, PO_CV_SEASONS)
    pbp_feats = [f for grp in ("pbp_halfcourt", "pbp_transition", "pbp_shot_creation", "pbp_turnovers") for f in CONTEXT_FEATURE_GROUPS[grp]]
    delta_abl: List[Dict[str, Any]] = []
    for f in pbp_feats:
        r = _eval_po(PLAYOFF_V2_RS_FEATURES, list(PLAYOFF_V2_DELTA_FEATURES) + [f], PO_CV_SEASONS)
        wins = sum(1 for yr in PO_CV_SEASONS if r["per_season"][str(yr)]["log_loss"] < base_cv["per_season"][str(yr)]["log_loss"])
        delta_abl.append({
            "feature": f, "cv_log_loss": r["log_loss"], "delta_ll_bps": round((r["log_loss"] - base_cv["log_loss"]) * 1e4, 2),
            "brier": r["brier"], "accuracy_pct": r["accuracy_pct"], "seasons_won": f"{wins}/7",
        })

    # 2. ONE-SHOT LOCKED PLAYOFF EVALUATION (2019-2025 CV, 2026 Holdout, 2019-2026 Pooled vs Vegas)
    def _vegas_po(seasons: Sequence[int]) -> Dict[str, Any]:
        ys, ps = [], []
        for yr in seasons:
            va = po_df[(po_df["season"] == yr) & (po_df["season_type"] == 3) & (po_df["home_team_spread"].notna())]
            if va.empty:
                continue
            pv = eval_po_vegas_oot(po_df[po_df["season"] < yr], va)
            ys.append(va["home_win"].to_numpy(dtype=np.float64)); ps.append(pv)
        Y, P = np.concatenate(ys), np.concatenate(ps)
        p_c = np.clip(P, 1e-6, 1.0 - 1e-6)
        return {
            "n_games": int(len(Y)), "log_loss": round(float(-np.mean(Y * np.log(p_c) + (1.0 - Y) * np.log(1.0 - p_c))), 6),
            "brier": round(float(np.mean((P - Y) ** 2)), 6), "accuracy_pct": round(float(np.mean((P >= 0.5) == (Y >= 0.5)) * 100.0), 2),
        }

    locked: Dict[str, Any] = {}
    for name, d_add in (
        ("playoffs_v2_base", ()),
        ("v5b_po_trans_plus_hcdrtg", V5B_PO_DELTA_ADDED),
        ("v5b_po_trans_plus_hcdrtg_3adj", V5B_PO_DELTA_ADDED_3ADJ),
    ):
        df_use = list(PLAYOFF_V2_DELTA_FEATURES) + list(d_add)
        locked[name] = {
            "delta_added": list(d_add),
            "cv_2019_2025": _eval_po(PLAYOFF_V2_RS_FEATURES, df_use, PO_CV_SEASONS),
            "holdout_2026": _eval_po(PLAYOFF_V2_RS_FEATURES, df_use, (2026,)),
            "pooled_2019_2026": _eval_po(PLAYOFF_V2_RS_FEATURES, df_use, tuple(PO_CV_SEASONS) + (2026,)),
        }
    locked["vegas_closing"] = {
        "cv_2019_2025": _vegas_po(PO_CV_SEASONS),
        "holdout_2026": _vegas_po((2026,)),
        "pooled_2019_2026": _vegas_po(tuple(PO_CV_SEASONS) + (2026,)),
    }
    return {
        "base_playoffs_v2_cv": base_cv,
        "delta_feature_ablations_2019_2025": sorted(delta_abl, key=lambda r: r["delta_ll_bps"]),
        "locked_evaluation": locked,
    }


def _evaluate_live_bpi_alignment(games_df: pd.DataFrame, pbox_df: pd.DataFrame) -> Dict[str, Any]:
    """Compare live 2027 ESPN BPI snapshot against live 2027 HoopsLab v2 & half-court ratings."""
    bpi = load_espn_bpi_snapshot(season=2027)
    if bpi is None:
        return {"available": False}
    v2_snap = export_latest_team_v2_snapshot(games_df, pbox_df, season=2027)
    ctx_snap = export_latest_team_context(season=2027, games_df=games_df)
    teams = sorted(bpi["teams"].keys())
    bpi_v = np.array([float(bpi["teams"][t]["bpi"]) for t in teams])
    v2_net = np.array([float(v2_snap[t]["adj_net"]) for t in teams])
    hc_net = np.array([float(ctx_snap["teams"][t]["halfcourt_net_3adj"]) for t in teams])

    diffs = sorted(
        (
            {
                "team": t, "bpi": round(float(bpi["teams"][t]["bpi"]), 2), "bpi_rank": int(bpi["teams"][t]["bpi_rank"]),
                "v2_adj_net": round(float(v2_snap[t]["adj_net"]), 2), "hc_net_3adj": round(float(ctx_snap["teams"][t]["halfcourt_net_3adj"]), 2),
                "bpi_minus_v2_net": round(float(bpi["teams"][t]["bpi"] - v2_snap[t]["adj_net"]), 2),
                "champ_prob_pct": round(float(bpi["teams"][t]["champ_prob"]) * 100.0, 2),
            }
            for t in teams
        ),
        key=lambda r: abs(r["bpi_minus_v2_net"]),
        reverse=True,
    )
    return {
        "available": True, "season": int(bpi["season"]), "team_count": int(bpi["team_count"]),
        "espn_last_updated": bpi["espn_last_updated"], "hoopslab_as_of_date": ctx_snap["as_of_date"],
        "pearson_bpi_vs_v2_adj_net": round(float(np.corrcoef(bpi_v, v2_net)[0, 1]), 4),
        "spearman_bpi_vs_v2_adj_net": round(float(spearmanr(bpi_v, v2_net).statistic), 4),
        "pearson_bpi_vs_hc_net_3adj": round(float(np.corrcoef(bpi_v, hc_net)[0, 1]), 4),
        "top5_bpi": [
            {"team": t, "bpi": bpi["teams"][t]["bpi"], "v2_adj_net": round(float(v2_snap[t]["adj_net"]), 2),
             "hc_net_3adj": round(float(ctx_snap["teams"][t]["halfcourt_net_3adj"]), 2),
             "proj_wins": bpi["teams"][t]["proj_wins"], "champ_prob_pct": round(bpi["teams"][t]["champ_prob"] * 100.0, 1)}
            for t in bpi["bpi_ranking_order"][:5]
        ],
        "largest_bpi_vs_v2_divergences": diffs[:6],
    }


def main() -> int:
    t0 = time.time()
    games_df = pd.read_parquet(GAMES_PATH)
    pbox_df = pd.read_parquet(PBOX_PATH)
    spreads_df = pd.read_parquet(SPREADS_PATH)
    spreads_df["game_id"] = spreads_df["game_id"].astype(str)

    # 1. Load cached PIT context & run hard zero-leakage verification
    ctx_df = build_pit_nba_context(use_cache=True, save_cache=True)
    leak_chk = verify_zero_leakage(cut_date="2025-02-01")
    if not leak_chk["passed"]:
        raise RuntimeError(f"Zero-leakage test FAILED: {leak_chk}")

    # 2. Merge strictly PIT v2 features + PIT context + spreads (benchmark only!)
    v2_df = build_regseason_pit_features(games_df, pbox_df)
    df_all = v2_df.merge(ctx_df[["game_id"] + list(ALL_CONTEXT_FEATURES)], on="game_id", how="left")
    df_all = df_all.merge(spreads_df[["game_id", "home_team_spread"]], on="game_id", how="left")
    dev_df = df_all[df_all["season"] <= 2025].reset_index(drop=True)

    # 3. Strictly <=2025 diagnostics & ablations
    split_half = _compute_pbp_split_half_repeatability(games_df)
    rs_abl = _run_rs_ablations_dev(dev_df)

    # 4. ONE-SHOT LOCKED RS evaluations (v2 base, v5b_4f_core, sub-bundles, Vegas)
    locked_rs = {
        "regseason_v2": _eval_locked_rs_splits(df_all, REGSEASON_V2_FEATURES, "RegSeason v2 (17f)"),
        "v5b_4f_core": _eval_locked_rs_splits(df_all, V5B_RS_FEATURES, "v5b Core (v2 + NatTV + Cup + Trans)"),
        "v5b_nattv_cup": _eval_locked_rs_splits(df_all, tuple(REGSEASON_V2_FEATURES) + ("nat_tv_hca", "nba_cup_hca"), "v2 + NatTV + Cup"),
        "v5b_trans_only": _eval_locked_rs_splits(df_all, tuple(REGSEASON_V2_FEATURES) + ("trans_ortg_diff", "trans_net_pts_rate_diff"), "v2 + Trans Split"),
        "vegas_closing": {
            "cv_2021_2025": _eval_vegas_oot(df_all, RS_CV_SEASONS, train_end=None),
            "val_2025": _eval_vegas_oot(df_all, (2025,), train_end=2024),
            "holdout_2026_tr_le_2024": _eval_vegas_oot(df_all, (2026,), train_end=2024),
            "holdout_2026": _eval_vegas_oot(df_all, (2026,), train_end=2025),
            "forward_2027": _eval_vegas_oot(df_all, (2027,), train_end=2026),
        },
    }

    # 5. Playoff 2019-2025 OOT CV ablations + ONE-SHOT 2026 Holdout & pooled
    po_res = _run_playoff_ablations_and_locked(ctx_df, spreads_df)

    # 6. Live 2027 ESPN BPI alignment
    bpi_align = _evaluate_live_bpi_alignment(games_df, pbox_df)

    payload = {
        "schema_version": 1,
        "experiment": "v5b_context_bpi",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "elapsed_sec": round(time.time() - t0, 2),
        "integrity": {
            "zero_leakage_test": leak_chk,
            "selection_strictly_le_2025": True,
            "vegas_excluded_from_features": True,
            "v5b_rs_max_neutral_symmetry_err": locked_rs["v5b_4f_core"]["max_neutral_symmetry_err"],
            "pit_cache_rows": int(len(ctx_df)),
            "pit_cache_na_count": int(ctx_df[list(ALL_CONTEXT_FEATURES)].isna().sum().sum()),
        },
        "pbp_split_half_repeatability_2021_2025": split_half,
        "regseason_cv_ablations_2021_2025": rs_abl,
        "regseason_locked_evaluation": locked_rs,
        "playoffs_evaluation": po_res,
        "live_2027_espn_bpi_alignment": bpi_align,
    }

    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(OUT_JSON_PATH)

    # Concise CLI summary
    v2l, v5l, vgl = locked_rs["regseason_v2"], locked_rs["v5b_4f_core"], locked_rs["vegas_closing"]
    print(f"Saved {OUT_JSON_PATH} in {payload['elapsed_sec']}s | zero_leakage={leak_chk['passed']} max_sym_err={v5l['max_neutral_symmetry_err']:.2e}")
    print("\n=== ONE-SHOT LOCKED REGULAR SEASON RESULTS (v5b_4f_core vs v2 vs Vegas) ===")
    for k in ("cv_2021_2025", "val_2025", "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027", "pooled_2021_2027"):
        a, b = v5l[k], v2l[k]
        dll = (a["log_loss"] - b["log_loss"]) * 1e4
        vg = vgl.get(k, {})
        vg_s = f"Vegas={vg['log_loss']:.5f}({vg['accuracy_pct']:.2f}%)" if vg else ""
        print(f"  {k:24s} n={int(a['n_games']):4d} | v5b={a['log_loss']:.5f} ({a['accuracy_pct']:.2f}%) | v2={b['log_loss']:.5f} ({b['accuracy_pct']:.2f}%) | dLL={dll:+6.2f}bps | {vg_s}")

    print("\n=== ONE-SHOT LOCKED SUB-BUNDLES (dLL vs v2 in bps) ===")
    for subk in ("v5b_nattv_cup", "v5b_trans_only"):
        s = locked_rs[subk]
        parts = [f"{sp}={(s[sp]['log_loss']-v2l[sp]['log_loss'])*1e4:+.2f}" for sp in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "pooled_2021_2027")]
        print(f"  {subk:16s}: " + " | ".join(parts))

    print("\n=== ONE-SHOT LOCKED PLAYOFF RESULTS ===")
    pl = po_res["locked_evaluation"]
    for name in ("playoffs_v2_base", "v5b_po_trans_plus_hcdrtg", "v5b_po_trans_plus_hcdrtg_3adj", "vegas_closing"):
        r = pl[name]
        print(f"  {name:30s} CV19-25={r['cv_2019_2025']['log_loss']:.5f}({r['cv_2019_2025']['accuracy_pct']:.2f}%) | HO26={r['holdout_2026']['log_loss']:.5f}({r['holdout_2026']['accuracy_pct']:.2f}%) | Pool19-26={r['pooled_2019_2026']['log_loss']:.5f}({r['pooled_2019_2026']['accuracy_pct']:.2f}%)")

    print("\n=== LIVE 2027 ESPN BPI ALIGNMENT ===")
    print(f"  r(BPI, v2_adj_net)={bpi_align['pearson_bpi_vs_v2_adj_net']} (Spearman={bpi_align['spearman_bpi_vs_v2_adj_net']}) | r(BPI, hc_net_3adj)={bpi_align['pearson_bpi_vs_hc_net_3adj']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
