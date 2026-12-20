#!/usr/bin/env python3
"""HoopsLab v5 Hill-Climb: NBA Role-Aware Nonlinear Injury/Usage Model & Pre-Tip Ceiling.

Enforces strict walk-forward temporal discipline with ZERO leakage:
  - Feature ablation, greedy forward selection, and hyperparameter sweep happen
    EXCLUSIVELY on 2021-2025 rolling OOT CV (`train: 2016..y-1`, n=6,002).
  - ZERO peeking at 2026 Holdout or 2027 unseen OOS during selection.
  - Reports BOTH strict PIT evaluation (`2021-2025` CV, `2025` Val, `2026` Holdout,
    `2027` OOS vs v2, v1, Elo, NetRtg, Vegas) AND a clearly separated
    `live_pretip_lineup_ceiling` diagnostic quantifying confirmed ESPN pre-tip
    lineup + role-aware nonlinear injury lift.
  - Checks Playoff `2019-2025` (`n=612`) role-injury lift on top of `playoffs_v2`.
  - Exports SHA-256 verified, neutral-antisymmetric pure-JSON `data/models/regseason_v5.json`
    (`kind="nba_regseason_v5"`, `version="5.0.0"`).
"""

from __future__ import annotations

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

from api.shared.contracts import LinkType, ModelArtifact
from ml.features_pit import PITFeatureConfig, build_regseason_pit_features
from ml.inference import (
    load_pure_json_artifact,
    predict_proba_pure_json,
    verify_artifact_sha256,
)
from ml.injury_role_model import (
    ROLE_INJURY_FEATURES,
    compute_pit_injury_roles,
    export_latest_team_injury_roles,
)
from ml.player_impact import PlayerImpactConfig
from ml.playoff_features import build_pit_dataset
from ml.playoff_model import (
    PLAYOFF_V2_DELTA_FEATURES,
    PLAYOFF_V2_RS_FEATURES,
    _apply_link_vec,
    _score_model_logits,
    binary_metrics,
    fit_bayesian_transfer_model,
)
from ml.regseason_model import (
    CV_SEASONS,
    FORWARD_SEASONS,
    HOLDOUT_SEASONS,
    LIVE_TEAM_FIELDS_REQUIRED_V2,
    REGSEASON_MODEL_FEATURES,
    REGSEASON_V2_FEATURES,
    SWEEP_ALPHAS_V2,
    SWEEP_DECAYS_V2,
    SWEEP_LINKS_V2,
    VAL_SEASONS,
    _check_nested_early_gp_temp,
    _eval_rolling_cv,
    _eval_vegas_oot,
    _verify_neutral_symmetry,
    build_pure_json_artifact,
    compute_classification_metrics,
    fit_margin_ridge_v2,
    score_dataframe_pure_json,
)
from pipelines.shared.espn_live_enrichment import enrich_scoreboard_date

GAMES_PATH = REPO_ROOT / "data" / "raw" / "canonical_games.parquet"
PBOX_PATH = REPO_ROOT / "data" / "raw" / "canonical_player_box.parquet"
SPREADS_PATH = REPO_ROOT / "data" / "raw" / "historical_market_spreads.parquet"
V1_MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v1.json"
V2_MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v2.json"
V5_MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v5.json"
RESULTS_PATH = REPO_ROOT / "hillclimb" / "v5_injury_role_results.json"

PRETIP_ROLE_FEATURES: Tuple[str, ...] = (
    "creator_out_diff",
    "creator_share_out_diff",
    "rim_anchor_out_diff",
    "rim_share_out_diff",
    "multi_star_out_nl_diff",
    "multi_star_excess_diff",
    "rot_exhaust_diff",
    "usage_void_diff",
    "b2b_ot_fatigue_diff",
    "return_rust_diff",
)


def run_zero_leakage_mutation_test(
    games_df: pd.DataFrame, player_box_df: pd.DataFrame, cutoff_date: str = "2025-01-15"
) -> Dict[str, Any]:
    """Verify bit-for-bit zero leakage: mutating >= cutoff_date leaves < cutoff_date identical."""
    g_s = games_df[games_df["season"].isin([2023, 2024, 2025])].copy()
    p_s = player_box_df[player_box_df["season"].isin([2023, 2024, 2025])].copy()
    d1 = compute_pit_injury_roles(g_s, p_s, target_season_type=2)

    g_m, p_m = g_s.copy(), p_s.copy()
    mg, mp = g_m["game_date"] >= cutoff_date, p_m["game_date"] >= cutoff_date
    g_m.loc[mg, ["home_score", "away_score", "margin_home"]] = [148, 86, 62]
    p_m.loc[mp, ["minutes", "ast", "blk", "drb", "fga", "fta", "tov"]] = 28.0
    p_m.loc[mp, "did_not_play"] = False
    d2 = compute_pit_injury_roles(g_m, p_m, target_season_type=2)

    b1 = d1[d1["game_date"] < cutoff_date].reset_index(drop=True)
    b2 = d2[d2["game_date"] < cutoff_date].reset_index(drop=True)
    assert len(b1) == len(b2) and bool((b1["game_id"] == b2["game_id"]).all())
    diffs = {
        c: float(np.max(np.abs(b1[c].to_numpy(dtype=np.float64) - b2[c].to_numpy(dtype=np.float64))))
        for c in ROLE_INJURY_FEATURES
    }
    max_diff = max(diffs.values()) if diffs else 0.0
    assert max_diff == 0.0, f"Leakage detected: {diffs}"
    return {
        "cutoff_date": cutoff_date,
        "n_pre_cutoff_games": int(len(b1)),
        "max_abs_diff": max_diff,
        "passed": max_diff == 0.0,
    }


def _merge_role_features(base_df: pd.DataFrame, role_df: pd.DataFrame) -> pd.DataFrame:
    rs_role = role_df[role_df["season_type"] == 2] if "season_type" in role_df.columns else role_df
    keep = ["game_id"] + list(ROLE_INJURY_FEATURES)
    merged = base_df.merge(rs_role[keep], on="game_id", how="left")
    for c in ROLE_INJURY_FEATURES:
        merged[c] = merged[c].fillna(0.0)
    return merged


def _eval_split_models(
    df_all: pd.DataFrame,
    v1_df: pd.DataFrame,
    v5_feats: Sequence[str],
    v5_cfg: Tuple[float, float, int, LinkType, Optional[float]],
    v1_art: Optional[ModelArtifact],
    split_season: int,
    train_end: int,
) -> Tuple[Dict[str, Dict[str, float]], ModelArtifact, float]:
    """Evaluate v5, v2, v1, Elo, NetRtg, and Vegas on a single OOT split."""
    win_alpha, win_decay, win_rec, win_link, win_early_temp = v5_cfg
    ev = df_all[df_all["season"] == split_season].reset_index(drop=True)
    ev_v1 = v1_df[v1_df["season"] == split_season].reset_index(drop=True)
    y_s = ev["home_win"].to_numpy(dtype=np.float64)
    m_s = ev["margin_home"].to_numpy(dtype=np.float64)

    # Fit v5 strictly on <= train_end
    fit_v5 = fit_margin_ridge_v2(
        df_all, v5_feats, train_end=train_end, train_start=2016,
        season_decay=win_decay, recent_cal_yrs=win_rec, alpha=win_alpha, link=win_link,
    )
    art_v5 = build_pure_json_artifact(
        fit_v5, kind="nba_regseason_v5", version="5.0.0", early_gp_temp=win_early_temp,
    )
    p_v5, sp_v5 = score_dataframe_pure_json(art_v5, ev, v5_feats)
    sym_err = _verify_neutral_symmetry(art_v5, ev)

    # Fit exact v2 on <= train_end (alpha=150, decay=0.75, recent=4, link=logit)
    fit_v2 = fit_margin_ridge_v2(
        df_all, REGSEASON_V2_FEATURES, train_end=train_end, train_start=2016,
        season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit",
    )
    art_v2 = build_pure_json_artifact(fit_v2, kind="nba_regseason_v2", version="2.0.0")
    p_v2, sp_v2 = score_dataframe_pure_json(art_v2, ev, REGSEASON_V2_FEATURES)

    elo_m = compute_classification_metrics(y_s, ev["elo_prob_home"])
    elo_ll = elo_m["log_loss"]
    net_m = compute_classification_metrics(y_s, ev["net_rtg_prob_home"], bench_log_loss=elo_ll)
    v2_m = compute_classification_metrics(y_s, p_v2, margin_true=m_s, spread_pred=sp_v2, bench_log_loss=elo_ll)

    if v1_art is not None:
        p_v1, sp_v1 = score_dataframe_pure_json(v1_art, ev_v1, v1_art.linear.features)
    else:
        f_v1 = fit_margin_ridge_v2(
            v1_df, REGSEASON_MODEL_FEATURES, train_end=2024, train_start=2018,
            season_decay=1.0, recent_cal_yrs=0, alpha=1000.0, link="t20",
        )
        a_v1 = build_pure_json_artifact(f_v1, kind="nba_regseason_v1", version="1.0.0")
        p_v1, sp_v1 = score_dataframe_pure_json(a_v1, ev_v1, REGSEASON_MODEL_FEATURES)
    v1_m = compute_classification_metrics(y_s, p_v1, margin_true=m_s, spread_pred=sp_v1, bench_log_loss=elo_ll)

    v5_m = compute_classification_metrics(y_s, p_v5, margin_true=m_s, spread_pred=sp_v5, bench_log_loss=elo_ll)
    v5_m["delta_ll_vs_v2"] = round(v5_m["log_loss"] - v2_m["log_loss"], 6)
    v5_m["delta_ll_vs_v1"] = round(v5_m["log_loss"] - v1_m["log_loss"], 6)
    v5_m["delta_rmse_vs_v2"] = round(v5_m["margin_rmse"] - v2_m["margin_rmse"], 4)

    vegas_m = _eval_vegas_oot(df_all, (split_season,), train_end=train_end)
    if vegas_m["n_games"] > 0:
        vegas_m["delta_ll_vs_bench"] = round(vegas_m["log_loss"] - elo_ll, 6)

    return (
        {
            "regseason_v5": v5_m,
            "regseason_v2": v2_m,
            "regseason_v1": v1_m,
            "net_rtg_baseline": net_m,
            "elo_baseline": elo_m,
            "vegas_closing": vegas_m,
        },
        art_v5,
        sym_err,
    )


def run_pretip_lineup_ceiling_diagnostic(
    df_pre_all: pd.DataFrame,
    v2_split_lls: Dict[str, float],
    v5_split_lls: Dict[str, float],
    vegas_split_lls: Dict[str, float],
) -> Dict[str, Any]:
    """Clearly separated diagnostic measuring confirmed pre-tip active/starter lineup ceiling."""
    df_pre_dev = df_pre_all[df_pre_all["season"] <= 2025].reset_index(drop=True)
    pre_lin_feats = [
        f for f in REGSEASON_V2_FEATURES if f not in ("active_par_diff", "injury_adj_pts")
    ] + ["b2b_adj_active_par_diff", "b2b_adj_missing_par_diff"]
    pre_role_feats = pre_lin_feats + list(PRETIP_ROLE_FEATURES)

    cv_lin = _eval_rolling_cv(
        df_pre_dev, pre_lin_feats, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit"
    )
    cv_role = _eval_rolling_cv(
        df_pre_dev, pre_role_feats, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit"
    )

    # Single-feature pre-tip ablations on top of confirmed linear PAR
    single_pre: List[Dict[str, Any]] = []
    for f in PRETIP_ROLE_FEATURES:
        cv_f = _eval_rolling_cv(
            df_pre_dev, pre_lin_feats + [f], train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit"
        )
        single_pre.append({
            "feature": f,
            "cv_2021_2025_log_loss": cv_f["pooled"]["log_loss"],
            "delta_ll_vs_pretip_linear": round(cv_f["pooled"]["log_loss"] - cv_lin["pooled"]["log_loss"], 6),
            "cv_2021_2025_brier": cv_f["pooled"]["brier"],
            "cv_2021_2025_margin_rmse": cv_f["pooled"]["margin_rmse"],
        })
    single_pre.sort(key=lambda r: r["cv_2021_2025_log_loss"])

    def _eval_pre_split(feats: Sequence[str], yr: int, train_end: int) -> Dict[str, float]:
        ev = df_pre_all[df_pre_all["season"] == yr].reset_index(drop=True)
        fit = fit_margin_ridge_v2(
            df_pre_all, feats, train_end=train_end, train_start=2016,
            season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit",
        )
        art = build_pure_json_artifact(fit, kind="nba_regseason_v5", version="5.0.0-diag")
        p, sp = score_dataframe_pure_json(art, ev, feats)
        return compute_classification_metrics(
            ev["home_win"].to_numpy(dtype=np.float64), p,
            margin_true=ev["margin_home"].to_numpy(dtype=np.float64), spread_pred=sp,
        )

    split_specs = [
        ("val_2025", 2025, 2024),
        ("holdout_2026_tr_le_2024", 2026, 2024),
        ("holdout_2026", 2026, 2025),
        ("forward_2027", 2027, 2026),
    ]
    splits_out: Dict[str, Dict[str, Any]] = {
        "cv_2021_2025": {
            "pretip_linear_par": {
                **cv_lin["pooled"],
                "delta_ll_vs_pit_v2": round(cv_lin["pooled"]["log_loss"] - v2_split_lls["cv_2021_2025"], 6),
                "gap_vs_vegas": round(cv_lin["pooled"]["log_loss"] - vegas_split_lls["cv_2021_2025"], 6),
            },
            "pretip_role_nonlinear_v5": {
                **cv_role["pooled"],
                "delta_ll_vs_pit_v2": round(cv_role["pooled"]["log_loss"] - v2_split_lls["cv_2021_2025"], 6),
                "delta_ll_vs_pit_v5": round(cv_role["pooled"]["log_loss"] - v5_split_lls["cv_2021_2025"], 6),
                "delta_ll_vs_pretip_linear": round(cv_role["pooled"]["log_loss"] - cv_lin["pooled"]["log_loss"], 6),
                "gap_vs_vegas": round(cv_role["pooled"]["log_loss"] - vegas_split_lls["cv_2021_2025"], 6),
            },
        }
    }
    for sname, yr, te in split_specs:
        m_lin = _eval_pre_split(pre_lin_feats, yr, te)
        m_role = _eval_pre_split(pre_role_feats, yr, te)
        splits_out[sname] = {
            "pretip_linear_par": {
                **m_lin,
                "delta_ll_vs_pit_v2": round(m_lin["log_loss"] - v2_split_lls[sname], 6),
                "gap_vs_vegas": round(m_lin["log_loss"] - vegas_split_lls[sname], 6),
            },
            "pretip_role_nonlinear_v5": {
                **m_role,
                "delta_ll_vs_pit_v2": round(m_role["log_loss"] - v2_split_lls[sname], 6),
                "delta_ll_vs_pit_v5": round(m_role["log_loss"] - v5_split_lls[sname], 6),
                "delta_ll_vs_pretip_linear": round(m_role["log_loss"] - m_lin["log_loss"], 6),
                "gap_vs_vegas": round(m_role["log_loss"] - vegas_split_lls[sname], 6),
            },
        }

    # Record fitted pre-tip role feature weights on 2016-2024 for interpretability
    fit_diag = fit_margin_ridge_v2(
        df_pre_dev, pre_role_feats, train_end=2024, train_start=2016,
        season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit",
    )
    pre_weights = {
        f: round(float(fit_diag["w_m"][pre_role_feats.index(f)]), 4)
        for f in ["b2b_adj_active_par_diff", "b2b_adj_missing_par_diff", *PRETIP_ROLE_FEATURES]
    }
    return {
        "diagnostic_only": True,
        "description": (
            "Confirmed pre-tip active/starter lineup availability (as delivered live by ESPN summary) "
            "combined with strictly PIT (< game_date) player BPM, creator, rim-anchor, and usage profiles."
        ),
        "single_feature_role_ablations_cv_2021_2025": single_pre,
        "fitted_margin_pts_per_std_2016_2024": pre_weights,
        "splits": splits_out,
    }


def run_playoff_role_injury_check(
    games_df: pd.DataFrame, player_box_df: pd.DataFrame
) -> Dict[str, Any]:
    """Check Playoff 2019-2025 (n=612) role-injury lift strictly OOT on top of playoffs_v2."""
    g_dev = games_df[games_df["season"] <= 2025].copy()
    p_dev = player_box_df[player_box_df["season"] <= 2025].copy()
    po_ds = build_pit_dataset(g_dev, p_dev, seasons=tuple(range(2015, 2026)))
    po_cfg = PlayerImpactConfig(replacement_bpm=-2.0)
    po_role_pit = compute_pit_injury_roles(g_dev, p_dev, player_config=po_cfg, target_season_type=None, pretip_lineup_diag=False)
    po_role_pre = compute_pit_injury_roles(g_dev, p_dev, player_config=po_cfg, target_season_type=None, pretip_lineup_diag=True)

    keep = ["game_id"] + list(ROLE_INJURY_FEATURES)
    po_pit = po_ds.merge(po_role_pit[keep], on="game_id", how="left")
    po_pre = po_ds.merge(po_role_pre[keep], on="game_id", how="left")
    for c in ROLE_INJURY_FEATURES:
        po_pit[c] = po_pit[c].fillna(0.0)
        po_pre[c] = po_pre[c].fillna(0.0)

    def _eval_po(df_in: pd.DataFrame, extra_rs: Sequence[str] = (), extra_delta: Sequence[str] = ()) -> Dict[str, float]:
        ys, ps = [], []
        for yr in range(2019, 2026):
            tr = df_in[df_in["season"] < yr]
            va = df_in[(df_in["season"] == yr) & (df_in["season_type"] == 3)]
            m = fit_bayesian_transfer_model(
                tr, yr,
                rs_feats=tuple(PLAYOFF_V2_RS_FEATURES) + tuple(extra_rs),
                delta_feats=tuple(PLAYOFF_V2_DELTA_FEATURES) + tuple(extra_delta),
            )
            ys.append(va["home_win"].to_numpy(dtype=np.float64))
            ps.append(_apply_link_vec(_score_model_logits(m, va), "logit"))
        return binary_metrics(np.concatenate(ys), np.concatenate(ps))

    base_po = _eval_po(po_pit)
    test_feats = (
        "creator_out_diff", "creator_out_conf_diff", "rim_anchor_out_diff",
        "rim_share_out_diff", "multi_star_out_nl_diff", "multi_star_nl_conf_diff",
        "usage_void_diff", "return_rust_diff",
    )
    pit_rows: List[Dict[str, Any]] = []
    for f in test_feats:
        r_rs = _eval_po(po_pit, extra_rs=(f,))
        r_dl = _eval_po(po_pit, extra_delta=(f,))
        pit_rows.append({
            "feature": f,
            "rs_transfer_log_loss": r_rs["log_loss"],
            "rs_transfer_delta_ll": round(r_rs["log_loss"] - base_po["log_loss"], 4),
            "delta_stage_log_loss": r_dl["log_loss"],
            "delta_stage_delta_ll": round(r_dl["log_loss"] - base_po["log_loss"], 4),
        })

    # Pre-tip diagnostic in Playoffs: keep RS training PIT, apply confirmed pre-tip role-injury in PO!
    # Also evaluate full pre-tip transfer for apples-to-apples transparency.
    po_pre_repl = po_pre.copy()
    po_pre_repl["active_par_diff"] = po_pre_repl["b2b_adj_active_par_diff"]
    po_pre_repl["injury_adj_pts"] = -0.85 * po_pre_repl["b2b_adj_missing_par_diff"]
    pre_lin_po = _eval_po(po_pre_repl)
    pre_rows: List[Dict[str, Any]] = []
    for f in ("creator_out_diff", "rim_anchor_out_diff", "rim_share_out_diff", "multi_star_excess_diff", "usage_void_diff"):
        r_dl = _eval_po(po_pre_repl, extra_delta=(f,))
        pre_rows.append({
            "feature": f,
            "pretip_delta_log_loss": r_dl["log_loss"],
            "delta_ll_vs_pretip_linear": round(r_dl["log_loss"] - pre_lin_po["log_loss"], 4),
        })

    return {
        "n_games": int(base_po["n_games"]),
        "seasons": list(range(2019, 2026)),
        "strict_pit_base_playoffs_v2": base_po,
        "strict_pit_role_ablations": pit_rows,
        "pretip_lineup_diag_linear": pre_lin_po,
        "pretip_lineup_diag_role_ablations": pre_rows,
    }


def run_live_espn_smoke_check(
    games_df: pd.DataFrame, player_box_df: pd.DataFrame
) -> Dict[str, Any]:
    """Run live ESPN summary enrichment smoke check + latest 2027 role export parity check."""
    sb = enrich_scoreboard_date()
    inj_by_team: Dict[str, List[Dict[str, Any]]] = {}
    game_summaries: List[Dict[str, Any]] = []
    for g in sb.get("games") or []:
        ht, at = g.get("home_team"), g.get("away_team")
        for slug, rows in (g.get("game_injuries") or {}).items():
            inj_by_team[slug] = rows
        odds = g.get("odds") or {}
        oc = g.get("on_court") or {}
        to = g.get("timeouts") or {}
        wp = g.get("espn_win_probability") or {}
        game_summaries.append({
            "event_id": g.get("event_id"),
            "matchup": f"{at}@{ht}",
            "state": g.get("state"),
            "score": f"{g.get('away_score')}-{g.get('home_score')}",
            "period": g.get("period"),
            "clock": g.get("display_clock"),
            "dk_home_spread": odds.get("home_team_spread"),
            "dk_over_under": odds.get("over_under"),
            "dk_devig_home_prob": odds.get("implied_home_prob"),
            "dk_vig_pct": odds.get("vig_pct"),
            "starters_count": {str(at): len((g.get("starters") or {}).get(at, [])), str(ht): len((g.get("starters") or {}).get(ht, []))},
            "dnp_count": {str(at): len((g.get("inactive_dnp") or {}).get(at, [])), str(ht): len((g.get("inactive_dnp") or {}).get(ht, []))},
            "injuries_count": {str(at): len((g.get("game_injuries") or {}).get(at, [])), str(ht): len((g.get("game_injuries") or {}).get(ht, []))},
            "on_court_5man_ok": {
                str(at): len((oc.get(at) or {}).get("player_ids", [])) == 5,
                str(ht): len((oc.get(ht) or {}).get("player_ids", [])) == 5,
            },
            "on_court_matches_boxscore": {
                str(at): (oc.get(at) or {}).get("matches_boxscore_active"),
                str(ht): (oc.get(ht) or {}).get("matches_boxscore_active"),
            },
            "timeouts_remaining": {
                str(at): (to.get(at) or {}).get("remaining"),
                str(ht): (to.get(ht) or {}).get("remaining"),
            },
            "espn_wp_home": wp.get("home_win_prob"),
        })

    live_roles = export_latest_team_injury_roles(
        season=2027, injuries_by_team=inj_by_team, games_df=games_df, player_box_df=player_box_df
    )
    sample_teams = {
        tid: {
            "primary_creator": next((r["name"] for r in live_roles[tid]["roster"] if r["is_primary_creator"]), None),
            "rim_anchor": next((r["name"] for r in live_roles[tid]["roster"] if r["is_rim_anchor"]), None),
            "creator_out": live_roles[tid]["creator_out"],
            "rim_anchor_out": live_roles[tid]["rim_anchor_out"],
            "multi_star_out_nl": live_roles[tid]["multi_star_out_nl"],
            "return_rust": live_roles[tid]["return_rust"],
        }
        for tid in ("den", "lal", "okc", "bos")
        if tid in live_roles
    }
    return {
        "scoreboard_ok": bool(sb.get("ok")),
        "scoreboard_date": sb.get("date"),
        "games_count": int(sb.get("games_count", 0)),
        "games": game_summaries,
        "live_roles_team_count": len(live_roles),
        "sample_team_roles": sample_teams,
    }


def main() -> None:
    t0 = time.time()
    print("[v5] Loading canonical NBA datasets...")
    games_df = pd.read_parquet(GAMES_PATH)
    pbox_df = pd.read_parquet(PBOX_PATH)
    spreads_df = pd.read_parquet(SPREADS_PATH)

    print("[v5] 1. Running bit-for-bit zero-leakage future-mutation test...")
    leak_res = run_zero_leakage_mutation_test(games_df, pbox_df)
    print(f"     Zero-leakage test PASSED: max_abs_diff={leak_res['max_abs_diff']} (n={leak_res['n_pre_cutoff_games']})")

    print("[v5] 2. Building strictly PIT v2 base + v5 role-injury features (2015-2027)...")
    base_df = build_regseason_pit_features(games_df, pbox_df)
    v1_df = build_regseason_pit_features(
        games_df, pbox_df, config=PITFeatureConfig.v1_legacy(), player_config=PlayerImpactConfig.v1_legacy()
    )
    role_pit = compute_pit_injury_roles(games_df, pbox_df, target_season_type=2, pretip_lineup_diag=False)
    role_pre = compute_pit_injury_roles(games_df, pbox_df, target_season_type=2, pretip_lineup_diag=True)

    df_all = _merge_role_features(base_df, role_pit)
    df_pre_all = _merge_role_features(base_df, role_pre)
    if "home_team_spread" not in df_all.columns:
        df_all = df_all.merge(spreads_df[["game_id", "home_team_spread"]], on="game_id", how="left")
        df_pre_all = df_pre_all.merge(spreads_df[["game_id", "home_team_spread"]], on="game_id", how="left")

    # STRICTLY <= 2025 ONLY FOR ALL FEATURE ABLATION, GREEDY SELECTION, AND SWEEP!
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    v1_dev = v1_df[v1_df["season"] <= 2025].reset_index(drop=True)

    print("[v5] 3. Ablating ALL role-aware injury/B2B features strictly on 2021-2025 OOT CV...")
    v2_cv = _eval_rolling_cv(
        df_dev, REGSEASON_V2_FEATURES, train_start=2016, season_decay=0.75,
        recent_cal_yrs=4, alpha=150.0, link="logit",
    )
    v2_cv_ll = v2_cv["pooled"]["log_loss"]

    single_ablations: List[Dict[str, Any]] = []
    for f in ROLE_INJURY_FEATURES:
        cv_f = _eval_rolling_cv(
            df_dev, list(REGSEASON_V2_FEATURES) + [f], train_start=2016, season_decay=0.75,
            recent_cal_yrs=4, alpha=150.0, link="logit",
        )
        n_better = sum(
            1 for yr in ("2021", "2022", "2023", "2024", "2025")
            if cv_f["per_season"][yr]["log_loss"] < v2_cv["per_season"][yr]["log_loss"]
        )
        single_ablations.append({
            "feature": f,
            "cv_2021_2025_log_loss": cv_f["pooled"]["log_loss"],
            "delta_ll_vs_v2": round(cv_f["pooled"]["log_loss"] - v2_cv_ll, 6),
            "cv_2021_2025_brier": cv_f["pooled"]["brier"],
            "cv_2021_2025_margin_rmse": cv_f["pooled"]["margin_rmse"],
            "seasons_improved_of_5": n_better,
        })
    single_ablations.sort(key=lambda r: r["cv_2021_2025_log_loss"])

    print("[v5] 4. Running greedy forward selection strictly on 2021-2025 OOT CV...")
    selected_feats: List[str] = list(REGSEASON_V2_FEATURES)
    greedy_trace: List[Dict[str, Any]] = []
    cur_ll = v2_cv_ll
    for step in range(1, 10):
        best_step: Optional[Tuple[float, str, Dict[str, Any]]] = None
        for f in ROLE_INJURY_FEATURES:
            if f in selected_feats:
                continue
            cv_c = _eval_rolling_cv(
                df_dev, selected_feats + [f], train_start=2016, season_decay=0.75,
                recent_cal_yrs=4, alpha=150.0, link="logit",
            )
            ll_c = cv_c["pooled"]["log_loss"]
            if best_step is None or ll_c < best_step[0]:
                best_step = (ll_c, f, cv_c)
        if best_step is None or (best_step[0] - cur_ll) > -1.5e-5:
            break
        ll_new, f_new, cv_new = best_step
        n_better = sum(
            1 for yr in ("2021", "2022", "2023", "2024", "2025")
            if cv_new["per_season"][yr]["log_loss"] < v2_cv["per_season"][yr]["log_loss"]
        )
        greedy_trace.append({
            "step": step,
            "added_feature": f_new,
            "cv_2021_2025_log_loss": ll_new,
            "step_delta_ll": round(ll_new - cur_ll, 6),
            "total_delta_ll_vs_v2": round(ll_new - v2_cv_ll, 6),
            "cv_2021_2025_brier": cv_new["pooled"]["brier"],
            "cv_2021_2025_margin_rmse": cv_new["pooled"]["margin_rmse"],
            "seasons_improved_of_5": n_better,
        })
        selected_feats.append(f_new)
        cur_ll = ll_new
        print(f"     step {step}: +{f_new:26s} -> CV LL={ll_new:.6f} (tot dLL={ll_new-v2_cv_ll:+.6f}, {n_better}/5)")

    added_v5_feats = [f for f in selected_feats if f not in REGSEASON_V2_FEATURES]

    print("[v5] 5. Running hyperparameter sweep strictly on 2021-2025 OOT CV...")
    sweep_rows: List[Dict[str, Any]] = []
    best_cfg: Optional[Tuple[float, float, float, float, LinkType, Dict[str, Any]]] = None
    for decay in SWEEP_DECAYS_V2:
        for alpha in SWEEP_ALPHAS_V2:
            for link in SWEEP_LINKS_V2:
                cv_r = _eval_rolling_cv(
                    df_dev, selected_feats, train_start=2016, season_decay=decay,
                    recent_cal_yrs=4, alpha=alpha, link=link,
                )
                p = cv_r["pooled"]
                sweep_rows.append({
                    "alpha": alpha, "season_decay": decay, "recent_cal_yrs": 4, "link": link,
                    "cv_2021_2025_log_loss": p["log_loss"], "cv_2021_2025_brier": p["brier"],
                    "cv_2021_2025_accuracy_pct": p["accuracy_pct"], "cv_2021_2025_margin_rmse": p["margin_rmse"],
                })
                key = (p["log_loss"], p["brier"])
                if best_cfg is None or key < (best_cfg[0], best_cfg[1]):
                    best_cfg = (p["log_loss"], p["brier"], alpha, decay, link, cv_r)

    assert best_cfg is not None
    _, _, win_alpha, win_decay, win_link, win_cv = best_cfg
    early_temp_diag = _check_nested_early_gp_temp(win_cv, win_link, threshold=20)
    win_early_temp: Optional[float] = early_temp_diag["selected_temp"]
    print(f"     Winner on 2021-2025 CV: link={win_link} alpha={win_alpha} decay={win_decay} early_temp={win_early_temp} -> LL={win_cv['pooled']['log_loss']:.6f} (dLL vs v2={win_cv['pooled']['log_loss']-v2_cv_ll:+.6f})")

    # 6. ONE-SHOT LOCKED EVALUATION across CV, Val 2025, Holdout 2026 (a2a & exp), Forward 2027
    print("[v5] 6. Running ONE-SHOT locked evaluation on Val 2025, Holdout 2026, and Forward 2027...")
    v1_art = load_pure_json_artifact(V1_MODEL_PATH, verify_hash=True) if V1_MODEL_PATH.is_file() else None
    v1_cv = _eval_rolling_cv(
        v1_dev, REGSEASON_MODEL_FEATURES, train_start=2018, season_decay=1.0,
        recent_cal_yrs=0, alpha=1000.0, link="t20",
    )
    cv_slice = df_dev[df_dev["season"].isin(CV_SEASONS)]
    elo_cv = compute_classification_metrics(cv_slice["home_win"], cv_slice["elo_prob_home"])
    net_cv = compute_classification_metrics(cv_slice["home_win"], cv_slice["net_rtg_prob_home"], bench_log_loss=elo_cv["log_loss"])
    vegas_cv = _eval_vegas_oot(df_all, CV_SEASONS, train_end=None)
    v1_cv_m = {**v1_cv["pooled"], "delta_ll_vs_bench": round(v1_cv["pooled"]["log_loss"] - elo_cv["log_loss"], 6)}
    v2_cv_m = {
        **v2_cv["pooled"],
        "delta_ll_vs_bench": round(v2_cv["pooled"]["log_loss"] - elo_cv["log_loss"], 6),
        "delta_ll_vs_v1": round(v2_cv["pooled"]["log_loss"] - v1_cv["pooled"]["log_loss"], 6),
    }
    v5_cv_m = {
        **win_cv["pooled"],
        "delta_ll_vs_bench": round(win_cv["pooled"]["log_loss"] - elo_cv["log_loss"], 6),
        "delta_ll_vs_v2": round(win_cv["pooled"]["log_loss"] - v2_cv["pooled"]["log_loss"], 6),
        "delta_ll_vs_v1": round(win_cv["pooled"]["log_loss"] - v1_cv["pooled"]["log_loss"], 6),
        "delta_rmse_vs_v2": round(win_cv["pooled"]["margin_rmse"] - v2_cv["pooled"]["margin_rmse"], 4),
    }

    v5_cfg_tup = (win_alpha, win_decay, 4, win_link, win_early_temp)
    res_val25, _, sym_25 = _eval_split_models(df_all, v1_df, selected_feats, v5_cfg_tup, v1_art, 2025, 2024)
    res_ho26_a2a, _, sym_26a = _eval_split_models(df_all, v1_df, selected_feats, v5_cfg_tup, v1_art, 2026, 2024)
    res_ho26_exp, _, sym_26e = _eval_split_models(df_all, v1_df, selected_feats, v5_cfg_tup, v1_art, 2026, 2025)
    res_fw27, _, sym_27 = _eval_split_models(df_all, v1_df, selected_feats, v5_cfg_tup, v1_art, 2027, 2026)

    splits: Dict[str, Dict[str, Dict[str, float]]] = {
        "cv_2021_2025": {
            "regseason_v5": v5_cv_m, "regseason_v2": v2_cv_m, "regseason_v1": v1_cv_m,
            "net_rtg_baseline": net_cv, "elo_baseline": elo_cv,
            "vegas_closing": {**vegas_cv, "delta_ll_vs_bench": round(vegas_cv["log_loss"] - elo_cv["log_loss"], 6)},
        },
        "val_2025": res_val25,
        "holdout_2026_tr_le_2024": res_ho26_a2a,
        "holdout_2026": res_ho26_exp,
        "forward_2027": res_fw27,
    }

    for sname in ("cv_2021_2025", "val_2025", "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027"):
        m5, m2, mv = splits[sname]["regseason_v5"], splits[sname]["regseason_v2"], splits[sname]["vegas_closing"]
        print(
            f"     [{sname:23s}] v5={m5['log_loss']:.6f} (vs v2={m5['delta_ll_vs_v2']:+.6f}, "
            f"Acc={m5['accuracy_pct']:.2f}%, RMSE={m5['margin_rmse']:.4f}) | "
            f"v2={m2['log_loss']:.6f} | Vegas={mv['log_loss']:.6f}"
        )

    # 7. Export frozen production pure-JSON artifact data/models/regseason_v5.json (train 2016..2026)
    print("[v5] 7. Exporting frozen pure-JSON artifact data/models/regseason_v5.json...")
    prod_fitted = fit_margin_ridge_v2(
        df_all, selected_feats, train_end=2026, train_start=2016,
        season_decay=win_decay, recent_cal_yrs=4, alpha=win_alpha, link=win_link,
    )

    def _flatten_bench(key: str) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for sname in ("cv_2021_2025", "val_2025", "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027"):
            m = splits[sname][key]
            out[f"{sname}_n_games"] = m["n_games"]
            out[f"{sname}_log_loss"] = m["log_loss"]
            out[f"{sname}_brier"] = m["brier"]
            out[f"{sname}_accuracy_pct"] = m["accuracy_pct"]
        return out

    live_fields_v5 = list(dict.fromkeys(
        list(LIVE_TEAM_FIELDS_REQUIRED_V2) + [f[:-5] for f in added_v5_feats if f.endswith("_diff")]
    ))
    prod_metrics = {
        "cv_2021_2025": splits["cv_2021_2025"]["regseason_v5"],
        "val_2025": splits["val_2025"]["regseason_v5"],
        "holdout_2026_tr_le_2024": splits["holdout_2026_tr_le_2024"]["regseason_v5"],
        "holdout_2026": splits["holdout_2026"]["regseason_v5"],
        "forward_2027": splits["forward_2027"]["regseason_v5"],
        "regseason_v2_baseline": _flatten_bench("regseason_v2"),
        "regseason_v1_baseline": _flatten_bench("regseason_v1"),
        "elo_baseline": _flatten_bench("elo_baseline"),
        "net_rtg_baseline": _flatten_bench("net_rtg_baseline"),
        "vegas_closing_benchmark": _flatten_bench("vegas_closing"),
    }
    prod_metadata = {
        "selected_family": "margin_ridge_calibrated_link",
        "selected_alpha": float(win_alpha),
        "season_decay": float(win_decay),
        "recent_cal_yrs": 4,
        "early_gp_temp": win_early_temp,
        "early_gp_threshold": 20,
        "feature_engine": "v5_role_aware_nonlinear_injury_b2b_rest",
        "added_v5_features": added_v5_feats,
        "live_team_fields_required": live_fields_v5,
    }
    artifact = build_pure_json_artifact(
        prod_fitted, kind="nba_regseason_v5", version="5.0.0",
        val_seasons=VAL_SEASONS, holdout_seasons=HOLDOUT_SEASONS,
        early_gp_temp=win_early_temp, metadata=prod_metadata, metrics=prod_metrics,
    )
    max_sym_err = max(sym_25, sym_26a, sym_26e, sym_27, _verify_neutral_symmetry(artifact, df_all[df_all["season"] == 2027]))
    assert max_sym_err <= 1e-12, f"Neutral antisymmetry violation: {max_sym_err}"

    V5_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = V5_MODEL_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(artifact.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(V5_MODEL_PATH)

    # Reload and verify SHA-256 through ml.inference
    reloaded = load_pure_json_artifact(V5_MODEL_PATH, verify_hash=True)
    assert verify_artifact_sha256(reloaded), "SHA-256 verification failed after reload!"
    print(f"     Saved & verified {V5_MODEL_PATH} | sha256={reloaded.sha256} | max_sym_err={max_sym_err:.2e}")

    # 8. Separated Pre-Tip Lineup Ceiling Diagnostic
    print("[v5] 8. Running clearly separated live_pretip_lineup_ceiling diagnostic...")
    v2_lls = {k: splits[k]["regseason_v2"]["log_loss"] for k in splits}
    v5_lls = {k: splits[k]["regseason_v5"]["log_loss"] for k in splits}
    vg_lls = {k: splits[k]["vegas_closing"]["log_loss"] for k in splits}
    pretip_diag = run_pretip_lineup_ceiling_diagnostic(df_pre_all, v2_lls, v5_lls, vg_lls)
    for sname, sdict in pretip_diag["splits"].items():
        pl, pr = sdict["pretip_linear_par"], sdict["pretip_role_nonlinear_v5"]
        print(
            f"     [PreTip {sname:23s}] lin={pl['log_loss']:.6f} | role_nl={pr['log_loss']:.6f} "
            f"(vs_lin={pr['delta_ll_vs_pretip_linear']:+.6f}, vs_v2={pr['delta_ll_vs_pit_v2']:+.6f}, gap_vegas={pr['gap_vs_vegas']:+.6f})"
        )

    # 9. Playoff 2019-2025 (n=612) Role-Injury Check
    print("[v5] 9. Checking Playoff 2019-2025 (n=612) role-injury lift...")
    po_check = run_playoff_role_injury_check(games_df, pbox_df)
    print(f"     Playoff 2019-2025 (n={po_check['n_games']}): strict PIT base={po_check['strict_pit_base_playoffs_v2']['log_loss']:.4f}")

    # 10. Live ESPN summary smoke test + 2027 role export
    print("[v5] 10. Running live ESPN summary enrichment + 2027 role export test...")
    espn_smoke = run_live_espn_smoke_check(games_df, pbox_df)
    print(f"     ESPN live smoke: ok={espn_smoke['scoreboard_ok']} games={espn_smoke['games_count']} teams_roles={espn_smoke['live_roles_team_count']}")

    stds, w_z, w_m = prod_fitted["stds"], prod_fitted["w_z"], prod_fitted["w_m"]
    feature_weights = [
        {
            "feature": selected_feats[i],
            "is_new_v5": selected_feats[i] in added_v5_feats,
            "std": round(float(stds[i]), 4),
            "linear_coef_per_std": round(float(w_z[i]), 6),
            "margin_pts_per_std": round(float(w_m[i]), 4),
        }
        for i in range(len(selected_feats))
    ]

    results_payload: Dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "artifact": {
            "path": str(V5_MODEL_PATH.relative_to(REPO_ROOT)),
            "kind": reloaded.kind,
            "version": reloaded.version,
            "sha256": reloaded.sha256,
            "selected_link": win_link,
            "selected_alpha": float(win_alpha),
            "season_decay": float(win_decay),
            "recent_cal_yrs": 4,
            "early_gp_temp": win_early_temp,
            "n_features": len(selected_feats),
            "added_v5_features": added_v5_feats,
        },
        "integrity": {
            "zero_leakage_mutation_test": leak_res,
            "selection_strictly_2021_2025_cv": True,
            "market_spreads_excluded_from_features": True,
            "neutral_antisymmetric": max_sym_err <= 1e-12,
            "max_neutral_symmetry_err": max_sym_err,
            "pure_json_runtime": True,
            "sha256_verified": True,
        },
        "cv_2021_2025_single_feature_ablations": single_ablations,
        "cv_2021_2025_greedy_selection_trace": greedy_trace,
        "cv_2021_2025_sweep_top": sorted(sweep_rows, key=lambda r: (r["cv_2021_2025_log_loss"], r["cv_2021_2025_brier"]))[:12],
        "cv_2021_2025_per_season_v5": win_cv["per_season"],
        "cv_2021_2025_per_season_v2": v2_cv["per_season"],
        "early_gp_temp_diagnostic": early_temp_diag,
        "strict_pit_splits": splits,
        "feature_weights_prod_2016_2026": feature_weights,
        "live_pretip_lineup_ceiling_diagnostic": pretip_diag,
        "playoff_2019_2025_role_injury_check": po_check,
        "live_espn_summary_smoke_test": espn_smoke,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[v5] Complete in {time.time() - t0:.1f}s -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
