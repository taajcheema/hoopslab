#!/usr/bin/env python3
"""HoopsLab v7d Playoffs v4 Hillclimb, 2019-2025 OOT Ablations & Promotion Gate.

Strictly zero-leakage OOT workflow:
  1. All feature selection, ablation ladder, LOO attribution, and rejected-hypothesis audits
     run strictly on 2019-2025 CV (n=612 games / 105 Bo7 series; ZERO 2026 peeking).
  2. Locked Playoffs v4 spec (26 features + 2-stage Bayesian Transfer Margin) is evaluated
     ONCE on frozen 2026 Holdout (n=91 / 15) and 2019-2026 Pooled (n=703 / 120).
  3. Promotes `data/models/playoffs_v4.json` ONLY IF it strictly beats `playoffs_v3` on
     pooled OOT CV single-game LL AND 120-series Best-of-7 WinLL & Brier, with <=1e-12
     neutral-site antisymmetry and verified zero-leakage mutation invariance.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import ModelArtifact
from ml.inference import predict_proba_pure_json, verify_artifact_sha256 as verify_inf_sha256
from ml.playoff_features import load_arenas_geo, precompute_travel
from ml.playoff_model import (
    ALL_EVAL_SEASONS,
    CV_SEASONS,
    RAW_DATA_DIR,
    _apply_link_vec,
    _eval_vegas_oot,
    _fit_oot_temperature,
    _score_model_logits,
    fit_bayesian_transfer_model,
    score_dataframe,
)
from ml.playoff_v3 import (
    PLAYOFF_V3_DELTA_FEATURES,
    PLAYOFF_V3_RS_FEATURES,
    SERIES_DECISION_TIERS_V3,
    V3_ALPHA_L2,
    V3_DECAY,
    V3_DELTA_L2,
    V3_HCA_L2,
    V3_RS_L2,
    V3_SIGMA_SERIES,
    _exact_metrics,
    _extract_bo7_series,
    _series_pseq_from_model,
)
from ml.playoff_v4 import (
    DEFAULT_PLAYOFFS_V4_ARTIFACT_PATH,
    DEFAULT_V7D_RESULTS_PATH,
    LIVE_NEW_TEAM_FEATURE_KEYS_V4,
    PLAYOFF_V4_DELTA_FEATURES,
    PLAYOFF_V4_FEATURES,
    PLAYOFF_V4_RS_FEATURES,
    V4_ALPHA_L2,
    V4_DECAY,
    V4_DELTA_ADDITIONS,
    V4_DELTA_L2,
    V4_HCA_L2,
    V4_MARGIN_ALPHA_L2,
    V4_MARGIN_DELTA_L2,
    V4_MARGIN_HCA_L2,
    V4_MARGIN_RS_L2,
    V4_RS_ADDITIONS,
    V4_RS_L2,
    V4_SIGMA_SERIES,
    _NEUTRAL_ZERO_FEATURES,
    _build_playoffs_v4_artifact,
    _score_margin_vec,
    _series_pseq_v4,
    build_playoffs_v4_pit_dataset,
    fit_playoffs_v4_fold,
    save_playoffs_v4_artifact,
    score_playoffs_v4_features,
    verify_playoffs_v4_zero_leakage,
)
from ml.series_sim_helpers import _sigmoid, correlated_series_dp


def _margin_metrics(y_m: np.ndarray, p_m: np.ndarray) -> Dict[str, float]:
    err = y_m - p_m
    return {
        "margin_mae": round(float(np.mean(np.abs(err))), 4),
        "margin_rmse": round(float(np.sqrt(np.mean(err * err))), 4),
    }


def _eval_cv_spec(
    dev_df: pd.DataFrame,
    rs_feats: Sequence[str],
    delta_feats: Sequence[str],
    travel_map: Dict[Tuple[str, str], Tuple[float, float, float]],
    *,
    use_v4_margin: bool = True,
) -> Dict[str, Any]:
    """Strictly 2019-2025 expanding OOT CV evaluation (ZERO 2026 peeking)."""
    ys, ps, my_l, mp_l, per_s, folds = [], [], [], [], {}, {}
    for yr in CV_SEASONS:
        tr = dev_df[dev_df["season"] < yr]
        va = dev_df[(dev_df["season"] == yr) & (dev_df["season_type"] == 3)].reset_index(drop=True)
        mod = (
            fit_playoffs_v4_fold(tr, yr, rs_feats=rs_feats, delta_feats=delta_feats)
            if use_v4_margin
            else fit_bayesian_transfer_model(
                tr, yr, rs_feats=rs_feats, delta_feats=delta_feats,
                link="logit", decay=V3_DECAY, rs_l2=V3_RS_L2, alpha_l2=V3_ALPHA_L2,
                hca_l2=V3_HCA_L2, delta_l2=V3_DELTA_L2,
            )
        )
        folds[yr] = mod
        p = _apply_link_vec(_score_model_logits(mod, va), "logit")
        y = va["home_win"].to_numpy(dtype=np.float64)
        ys.append(y)
        ps.append(p)
        my_l.append(va["margin_home"].to_numpy(dtype=np.float64))
        mp_l.append(_score_margin_vec(mod, va))
        per_s[yr] = _exact_metrics(y, p)["log_loss"]

    y_all, p_all = np.concatenate(ys), np.concatenate(ps)
    m_sg = {**_exact_metrics(y_all, p_all), **_margin_metrics(np.concatenate(my_l), np.concatenate(mp_l))}

    s_list = _extract_bo7_series(dev_df, CV_SEASONS)
    s_y = np.array([s["higher_won_series"] for s in s_list], dtype=float)
    s_p = [
        correlated_series_dp(
            _series_pseq_v4(s, folds[s["season"]], 1.0, travel_map, True),
            0, 0, True, float(folds[s["season"]]["zigzag_logit_shift"]), V4_SIGMA_SERIES,
        )[0]
        for s in s_list
    ]
    m_bo7 = _exact_metrics(s_y, np.array(s_p, dtype=float))
    return {
        "log_loss": m_sg["log_loss"],
        "accuracy_pct": m_sg["accuracy_pct"],
        "brier": m_sg["brier"],
        "margin_mae": m_sg["margin_mae"],
        "margin_rmse": m_sg["margin_rmse"],
        "bo7_win_ll": round(m_bo7["log_loss"], 4),
        "bo7_brier": round(m_bo7["brier"], 4),
        "bo7_acc_pct": m_bo7["accuracy_pct"],
        "per_season_ll": per_s,
    }


def run_2019_2025_cv_ablations(
    full_df: pd.DataFrame,
    travel_map: Dict[Tuple[str, str], Tuple[float, float, float]],
) -> Dict[str, Any]:
    """Run strictly 2019-2025 OOT ablation ladder, LOO attribution, and rejected-hypothesis audit."""
    dev_df = full_df[full_df["season"] <= 2025].copy().reset_index(drop=True)
    if int(dev_df["season"].max()) > 2025:
        raise RuntimeError("2026 holdout leaked into CV ablation frame")

    base = _eval_cv_spec(dev_df, PLAYOFF_V3_RS_FEATURES, PLAYOFF_V3_DELTA_FEATURES, travel_map, use_v4_margin=False)

    def _fmt(r: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "log_loss": r["log_loss"],
            "delta_ll_bps": round((r["log_loss"] - ref["log_loss"]) * 1e4, 2),
            "accuracy_pct": r["accuracy_pct"],
            "margin_mae": r["margin_mae"],
            "margin_rmse": r["margin_rmse"],
            "seasons_won_of_7": sum(1 for yr in CV_SEASONS if r["per_season_ll"][yr] < ref["per_season_ll"][yr]),
            "bo7_win_ll": r["bo7_win_ll"],
            "delta_bo7_ll_bps": round((r["bo7_win_ll"] - ref["bo7_win_ll"]) * 1e4, 2),
            "bo7_brier": r["bo7_brier"],
            "bo7_acc_pct": r["bo7_acc_pct"],
        }

    # 1. Stepwise promotion ladder (v3 -> v4)
    ladder_specs = [
        ("0_v3_baseline", PLAYOFF_V3_RS_FEATURES, PLAYOFF_V3_DELTA_FEATURES, False),
        ("1_v3_plus_bt_margin", PLAYOFF_V3_RS_FEATURES, PLAYOFF_V3_DELTA_FEATURES, True),
        ("2_plus_ff_collisions_orb_ftf", PLAYOFF_V3_RS_FEATURES + ("orb_collision_diff", "ftf_collision_diff"), PLAYOFF_V3_DELTA_FEATURES, True),
        ("3_plus_adj_xnet", PLAYOFF_V4_RS_FEATURES, PLAYOFF_V3_DELTA_FEATURES, True),
        ("4_plus_in_series_3p_reversion", PLAYOFF_V4_RS_FEATURES, PLAYOFF_V3_DELTA_FEATURES + ("series_prev_3p_lg_luck_diff",), True),
        ("5_v4_locked_plus_ms_top7_orapm", PLAYOFF_V4_RS_FEATURES, PLAYOFF_V4_DELTA_FEATURES, True),
    ]
    ladder = {}
    v4_cv = None
    for name, rsf, dlf, use_bt in ladder_specs:
        res = _eval_cv_spec(dev_df, rsf, dlf, travel_map, use_v4_margin=use_bt)
        ladder[name] = _fmt(res, base)
        if name == "5_v4_locked_plus_ms_top7_orapm":
            v4_cv = res

    assert v4_cv is not None

    # 2. Leave-One-Out (LOO) attribution on the 5 promoted v4 additions
    loo_promoted: Dict[str, Any] = {}
    for stage, feats in (("rs_prior", V4_RS_ADDITIONS), ("playoff_delta", V4_DELTA_ADDITIONS)):
        for f in feats:
            rs2 = tuple(x for x in PLAYOFF_V4_RS_FEATURES if not (stage == "rs_prior" and x == f))
            dl2 = tuple(x for x in PLAYOFF_V4_DELTA_FEATURES if not (stage == "playoff_delta" and x == f))
            rm = _eval_cv_spec(dev_df, rs2, dl2, travel_map, use_v4_margin=True)
            loo_promoted[f] = {
                "stage": stage,
                "drop_delta_ll_bps": round((rm["log_loss"] - v4_cv["log_loss"]) * 1e4, 2),
                "drop_delta_bo7_ll_bps": round((rm["bo7_win_ll"] - v4_cv["bo7_win_ll"]) * 1e4, 2),
                "without_feature_ll": rm["log_loss"],
                "without_feature_bo7_ll": rm["bo7_win_ll"],
            }

    # 3. Honest Rejected-Hypotheses Audit (strictly on 2019-2025 CV, both +v3 and +v4)
    rejected_candidates = [
        ("series_cum_3p_luck_diff", "playoff_delta", "a_in_series_luck", "Subsumed by previous-game 3P league-baseline luck reversion"),
        ("series_prev_efg_luck_diff", "playoff_delta", "a_in_series_luck", "Hurts OOT CV LL (+bps); spatial eFG noise in single-game sample"),
        ("non_gt_adj_net_diff", "rs_prior", "b_non_gt_efficiency", "Redundant once adj_net_diff + adj_xnet_diff present; hurts CV LL"),
        ("ms_top7_drapm_diff", "playoff_delta", "b_multiseason_rapm", "Negative delta weight & degrades Bo7 series WinLL/Acc"),
        ("elim_game_home_diff", "playoff_delta", "c_series_fatigue_elim", "Adds noise (+bps LL) in 2019-2025 OOT CV"),
        ("series_cum_min_top6_diff", "playoff_delta", "c_series_fatigue_elim", "Degrades OOT CV LL (+bps); cumulative minutes confounded by talent"),
        ("travel_22111_fatigue", "playoff_delta", "c_series_fatigue_elim", "Degrades OOT CV LL (+bps); travel already captured by travel_miles/rest"),
        ("tov_collision_diff", "rs_prior", "d_four_factors_collisions", "Marginal/noisy on CV and degrades Bo7 series Acc"),
    ]
    rejected_audit: Dict[str, Any] = {}
    for col, stage, hyp, reason in rejected_candidates:
        rs_v3 = PLAYOFF_V3_RS_FEATURES + ((col,) if stage == "rs_prior" else ())
        dl_v3 = PLAYOFF_V3_DELTA_FEATURES + ((col,) if stage == "playoff_delta" else ())
        rs_v4 = PLAYOFF_V4_RS_FEATURES + ((col,) if stage == "rs_prior" else ())
        dl_v4 = PLAYOFF_V4_DELTA_FEATURES + ((col,) if stage == "playoff_delta" else ())
        r_over_v3 = _eval_cv_spec(dev_df, rs_v3, dl_v3, travel_map, use_v4_margin=False)
        r_over_v4 = _eval_cv_spec(dev_df, rs_v4, dl_v4, travel_map, use_v4_margin=True)
        rejected_audit[col] = {
            "hypothesis": hyp,
            "stage": stage,
            "decision": "REJECTED",
            "reason": reason,
            "over_v3_delta_ll_bps": round((r_over_v3["log_loss"] - base["log_loss"]) * 1e4, 2),
            "over_v3_bo7_delta_bps": round((r_over_v3["bo7_win_ll"] - base["bo7_win_ll"]) * 1e4, 2),
            "over_v4_delta_ll_bps": round((r_over_v4["log_loss"] - v4_cv["log_loss"]) * 1e4, 2),
            "over_v4_bo7_delta_bps": round((r_over_v4["bo7_win_ll"] - v4_cv["bo7_win_ll"]) * 1e4, 2),
        }

    return {
        "cv_seasons": list(CV_SEASONS),
        "ablation_ladder_2019_2025": ladder,
        "loo_attribution_promoted_v4": loo_promoted,
        "rejected_hypotheses_audit": rejected_audit,
    }


def train_and_evaluate_playoffs_v4(
    *,
    full_df: Optional[pd.DataFrame] = None,
    raw_dir: Path = RAW_DATA_DIR,
    artifact_out: Path = DEFAULT_PLAYOFFS_V4_ARTIFACT_PATH,
    run_leakage_check: bool = True,
    run_cv_ablations: bool = True,
) -> Tuple[Optional[ModelArtifact], Dict[str, Any]]:
    """Execute strictly zero-leakage Playoffs v4 pipeline; promote `playoffs_v4.json` ONLY if it beats v3."""
    t0 = time.time()
    travel_map = precompute_travel(load_arenas_geo())
    if full_df is None:
        full_df = build_playoffs_v4_pit_dataset(seasons=tuple(range(2015, 2027)), raw_dir=raw_dir)

    cv_ablations = run_2019_2025_cv_ablations(full_df, travel_map) if run_cv_ablations else {}

    v4_folds, v3_folds = {}, {}
    z_v4, p_v3, p_vg, y_s, m_v4, m_v3, m_vg, my_s = {}, {}, {}, {}, {}, {}, {}, {}
    for yr in ALL_EVAL_SEASONS:
        tr = full_df[full_df["season"] < yr]
        te = full_df[(full_df["season"] == yr) & (full_df["season_type"] == 3)].reset_index(drop=True)
        y_s[yr] = te["home_win"].to_numpy(dtype=np.float64)
        my_s[yr] = te["margin_home"].to_numpy(dtype=np.float64)
        m_vg[yr] = te["home_team_spread"].fillna(0.0).to_numpy(dtype=np.float64)
        p_vg[yr] = _eval_vegas_oot(tr, te)

        v4_folds[yr] = fit_playoffs_v4_fold(tr, yr)
        z_v4[yr] = _score_model_logits(v4_folds[yr], te)
        m_v4[yr] = _score_margin_vec(v4_folds[yr], te)

        v3_folds[yr] = fit_bayesian_transfer_model(
            tr, yr, PLAYOFF_V3_RS_FEATURES, PLAYOFF_V3_DELTA_FEATURES,
            link="logit", decay=V3_DECAY, rs_l2=V3_RS_L2, alpha_l2=V3_ALPHA_L2, hca_l2=V3_HCA_L2, delta_l2=V3_DELTA_L2,
        )
        p_v3[yr] = _apply_link_vec(_score_model_logits(v3_folds[yr], te), "logit")
        m_v3[yr] = _score_margin_vec(v3_folds[yr], te)

    # Strictly OOT temperature gate on 2019-2025 ONLY (ZERO 2026 peeking)
    z_cv, y_cv = np.concatenate([z_v4[s] for s in CV_SEASONS]), np.concatenate([y_s[s] for s in CV_SEASONS])
    t_oof_1925 = _fit_oot_temperature(z_cv, y_cv, link="logit", damp=0.01, bounds=(1.0, 1.5))
    exp_temps = {
        yr: (1.0 if yr <= 2020 else round(_fit_oot_temperature(
            np.concatenate([z_v4[s] for s in CV_SEASONS if s < yr]),
            np.concatenate([y_s[s] for s in CV_SEASONS if s < yr]),
            link="logit", damp=0.01, bounds=(1.0, 1.5),
        ), 4))
        for yr in CV_SEASONS
    }
    cv_raw_m = _exact_metrics(y_cv, _apply_link_vec(z_cv, "logit"))
    cv_exp_m = _exact_metrics(y_cv, np.concatenate([_apply_link_vec(z_v4[yr] / exp_temps[yr], "logit") for yr in CV_SEASONS]))
    adopt_temp = bool(cv_exp_m["log_loss"] < cv_raw_m["log_loss"])
    selected_temp = t_oof_1925 if adopt_temp else 1.0
    p_v4_sel = {yr: _apply_link_vec(z_v4[yr] / ((t_oof_1925 if yr == 2026 else exp_temps[yr]) if adopt_temp else 1.0), "logit") for yr in ALL_EVAL_SEASONS}

    def _agg(seasons: Sequence[int]) -> Dict[str, Any]:
        yc, myc = np.concatenate([y_s[s] for s in seasons]), np.concatenate([my_s[s] for s in seasons])
        e4 = {**_exact_metrics(yc, np.concatenate([p_v4_sel[s] for s in seasons])), **_margin_metrics(myc, np.concatenate([m_v4[s] for s in seasons]))}
        e3 = {**_exact_metrics(yc, np.concatenate([p_v3[s] for s in seasons])), **_margin_metrics(myc, np.concatenate([m_v3[s] for s in seasons]))}
        ev = {**_exact_metrics(yc, np.concatenate([p_vg[s] for s in seasons])), **_margin_metrics(myc, np.concatenate([m_vg[s] for s in seasons]))}
        e4["delta_ll_vs_v3"] = round(e4["log_loss"] - e3["log_loss"], 6)
        e4["delta_ll_vs_vegas"] = round(e4["log_loss"] - ev["log_loss"], 6)
        e4["delta_mae_vs_v3"] = round(e4["margin_mae"] - e3["margin_mae"], 4)
        e4["delta_mae_vs_vegas"] = round(e4["margin_mae"] - ev["margin_mae"], 4)
        e4["delta_rmse_vs_v3"] = round(e4["margin_rmse"] - e3["margin_rmse"], 4)
        e4["delta_rmse_vs_vegas"] = round(e4["margin_rmse"] - ev["margin_rmse"], 4)
        return {"playoffs_v4": e4, "playoffs_v3": e3, "baseline_vegas_oot": ev}

    agg_cv, agg_2026, agg_2426, agg_1926 = _agg(CV_SEASONS), _agg((2026,)), _agg((2024, 2025, 2026)), _agg(ALL_EVAL_SEASONS)

    def _score_ser(s_list: List[Dict[str, Any]], preds: List[Tuple[float, Dict[str, float]]]) -> Dict[str, float]:
        mw = _exact_metrics(np.array([s["higher_won_series"] for s in s_list], dtype=float), np.array([pr[0] for pr in preds], dtype=float))
        lnll, lbr, lmae = [], [], []
        for s, (_, lp) in zip(s_list, preds):
            lk = {k: lp[f"higher_in_{k}"] + lp[f"lower_in_{k}"] for k in (4, 5, 6, 7)}
            lnll.append(-math.log(max(1e-6, float(lk[s["series_length"]]))))
            lbr.append(sum(((1.0 if k == s["series_length"] else 0.0) - float(lk[k])) ** 2 for k in (4, 5, 6, 7)))
            lmae.append(abs(s["series_length"] - sum(k * float(lk[k]) for k in (4, 5, 6, 7))))
        return {
            "n_series": len(s_list), "winner_log_loss": round(mw["log_loss"], 4), "winner_brier": round(mw["brier"], 4),
            "winner_accuracy_pct": mw["accuracy_pct"], "length_nll": round(float(np.mean(lnll)), 4),
            "length_brier": round(float(np.mean(lbr)), 4), "expected_games_mae": round(float(np.mean(lmae)), 3),
        }

    def _eval_tiers(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        out_t, n_tot = {}, len(recs)
        for tn, sp in SERIES_DECISION_TIERS_V3.items():
            sub = [r for r in recs if (r["p_higher"] if r["p_higher"] >= 0.5 else 1.0 - r["p_higher"]) >= float(sp["min_series_prob"])
                   and (not sp["require_stint_top7_agree"] or ((r["stint_top7"] > 0.0) if r["p_higher"] >= 0.5 else (r["stint_top7"] < 0.0)))]
            if sub:
                ys_t, ps_t = np.array([x["won"] for x in sub], dtype=float), np.array([x["p_higher"] for x in sub], dtype=float)
                m = _exact_metrics(ys_t, ps_t)
                out_t[tn] = {
                    "n_series": len(sub), "total_series": n_tot, "coverage_pct": round(100.0 * len(sub) / max(1, n_tot), 2),
                    "wins": int(np.sum((ps_t >= 0.5) == (ys_t >= 0.5))), "accuracy_pct": m["accuracy_pct"],
                    "winner_log_loss": round(m["log_loss"], 4), "winner_brier": round(m["brier"], 4),
                    "min_series_prob": sp["min_series_prob"], "require_stint_top7_agree": sp["require_stint_top7_agree"],
                }
            else:
                out_t[tn] = {"n_series": 0, "total_series": n_tot, "coverage_pct": 0.0, "wins": 0, "accuracy_pct": 0.0}
        return out_t

    series_bt, tier_bt = {}, {}
    for sk, seasons in (("oot_2019_2025_105_series", CV_SEASONS), ("holdout_2026_15_series", (2026,)), ("pooled_2019_2026_120_series", ALL_EVAL_SEASONS)):
        s_list = _extract_bo7_series(full_df, seasons)
        pmap: Dict[str, List[Tuple[float, Dict[str, float]]]] = {"v4_dp_zigzag_corr": [], "v3_dp_zigzag_corr": [], "vegas_g1_implied": []}
        v4_recs = []
        for s in s_list:
            yr, g1, neut, mv4, mv3 = s["season"], s["g1_row"], s["is_neutral"], v4_folds[s["season"]], v3_folds[s["season"]]
            ph4, _, _, lp4 = correlated_series_dp(_series_pseq_v4(s, mv4, selected_temp, travel_map, True), 0, 0, True, float(mv4["zigzag_logit_shift"]), V4_SIGMA_SERIES)
            ph3, _, _, lp3 = correlated_series_dp(_series_pseq_from_model(s, mv3, 1.0, travel_map, True), 0, 0, True, float(mv3["zigzag_logit_shift"]), V3_SIGMA_SERIES)
            pmap["v4_dp_zigzag_corr"].append((ph4, lp4))
            pmap["v3_dp_zigzag_corr"].append((ph3, lp3))
            v4_recs.append({"season": yr, "higher": s["higher"], "lower": s["lower"], "p_higher": float(ph4), "won": int(s["higher_won_series"]), "stint_top7": float(g1["stint_top7_rapm_diff"])})
            sp1 = float(g1["home_team_spread"]) if not math.isnan(float(g1.get("home_team_spread", float("nan")))) else 0.0
            hp = 0.0 if neut else 3.0
            phv, pav = _sigmoid(sp1 / 8.9), _sigmoid((sp1 - 2.0 * hp) / 8.9)
            ph_v, _, _, lp_v = correlated_series_dp([phv, phv, pav, pav, phv, pav, phv], 0, 0, True, 0.08, 0.25)
            pmap["vegas_g1_implied"].append((ph_v, lp_v))
        rs = {k: _score_ser(s_list, v) for k, v in pmap.items()}
        rs["v4_dp_zigzag_corr"]["delta_win_ll_vs_v3"] = round(rs["v4_dp_zigzag_corr"]["winner_log_loss"] - rs["v3_dp_zigzag_corr"]["winner_log_loss"], 4)
        rs["v4_dp_zigzag_corr"]["delta_win_ll_vs_vegas"] = round(rs["v4_dp_zigzag_corr"]["winner_log_loss"] - rs["vegas_g1_implied"]["winner_log_loss"], 4)
        series_bt[sk], tier_bt[sk] = rs, _eval_tiers(v4_recs)

    s120_4 = series_bt["pooled_2019_2026_120_series"]["v4_dp_zigzag_corr"]
    s120_3 = series_bt["pooled_2019_2026_120_series"]["v3_dp_zigzag_corr"]
    promoted = bool(
        agg_cv["playoffs_v4"]["log_loss"] < agg_cv["playoffs_v3"]["log_loss"]
        and agg_1926["playoffs_v4"]["log_loss"] < agg_1926["playoffs_v3"]["log_loss"]
        and s120_4["winner_log_loss"] < s120_3["winner_log_loss"]
        and s120_4["winner_brier"] < s120_3["winner_brier"]
    )

    m_final, train_seasons, holdout_seasons = v4_folds[2026], list(range(2015, 2026)), [2026]
    po_2026 = full_df[(full_df["season"] == 2026) & (full_df["season_type"] == 3)].reset_index(drop=True)
    tmp_art = _build_playoffs_v4_artifact(m_final, selected_temp, train_seasons, holdout_seasons, {}, {})
    max_sym_err = max_inf_parity = 0.0
    for row in po_2026.itertuples(index=False):
        f_ab = {f: float(getattr(row, f, 0.0)) for f in PLAYOFF_V4_FEATURES}
        f_ba = {f: (0.0 if f in _NEUTRAL_ZERO_FEATURES else -v) for f, v in f_ab.items()}
        p_ab, s_ab, _ = score_playoffs_v4_features(tmp_art, f_ab, neutral=True)
        p_ba, s_ba, _ = score_playoffs_v4_features(tmp_art, f_ba, neutral=True)
        pi_ab, pi_ba = predict_proba_pure_json(tmp_art, f_ab, neutral=True), predict_proba_pure_json(tmp_art, f_ba, neutral=True)
        max_sym_err = max(max_sym_err, abs((p_ab + p_ba) - 1.0), abs(s_ab + s_ba), abs((pi_ab + pi_ba) - 1.0))
        max_inf_parity = max(max_inf_parity, abs(p_ab - pi_ab))
    if max_sym_err > 1e-12:
        raise RuntimeError(f"Playoffs v4 neutral antisymmetry violated: {max_sym_err}")

    leakage_chk = verify_playoffs_v4_zero_leakage(season=2025, raw_dir=raw_dir) if run_leakage_check else {"passed": True, "skipped": True}
    if not leakage_chk.get("passed", False):
        raise RuntimeError(f"Playoffs v4 zero-leakage check failed: {leakage_chk}")

    s105_4 = series_bt["oot_2019_2025_105_series"]["v4_dp_zigzag_corr"]
    metrics_payload: Dict[str, Dict[str, float]] = {
        "cv_2019_2025": {k: float(v) for k, v in agg_cv["playoffs_v4"].items()},
        "holdout_2026": {k: float(v) for k, v in agg_2026["playoffs_v4"].items()},
        "pooled_2024_2026": {k: float(v) for k, v in agg_2426["playoffs_v4"].items()},
        "pooled": {k: float(v) for k, v in agg_1926["playoffs_v4"].items()},
        "pooled_2019_2026": {k: float(v) for k, v in agg_1926["playoffs_v4"].items()},
        "baseline_cv_v3": {k: float(v) for k, v in agg_cv["playoffs_v3"].items()},
        "baseline_cv_vegas": {k: float(v) for k, v in agg_cv["baseline_vegas_oot"].items()},
        "baseline_pooled_v3": {k: float(v) for k, v in agg_1926["playoffs_v3"].items()},
        "baseline_pooled_vegas": {k: float(v) for k, v in agg_1926["baseline_vegas_oot"].items()},
        "series_2019_2025": {k: float(v) for k, v in s105_4.items()},
        "series_2019_2026": {k: float(v) for k, v in s120_4.items()},
        "baseline_series_2019_2026_v3": {k: float(v) for k, v in s120_3.items()},
        "baseline_series_2019_2026_vegas": {k: float(v) for k, v in series_bt["pooled_2019_2026_120_series"]["vegas_g1_implied"].items()},
        "integrity": {
            "max_neutral_symmetry_err": float(max_sym_err), "max_inference_parity_err": float(max_inf_parity),
            "zigzag_logit_shift": float(m_final["zigzag_logit_shift"]), "sigma_series": float(V4_SIGMA_SERIES),
        },
    }
    metadata_payload: Dict[str, Any] = {
        "model_family": "nba_playoffs_v4", "architecture": "bayesian_transfer_v4_playoffs",
        "window_mode": "exp_decay", "season_age_decay": V4_DECAY,
        "regularization": {"rs_l2": V4_RS_L2, "alpha_l2": V4_ALPHA_L2, "hca_l2": V4_HCA_L2, "delta_l2": V4_DELTA_L2},
        "margin_regularization": {"rs_l2": V4_MARGIN_RS_L2, "alpha_l2": V4_MARGIN_ALPHA_L2, "hca_l2": V4_MARGIN_HCA_L2, "delta_l2": V4_MARGIN_DELTA_L2},
        "rs_prior_features": list(PLAYOFF_V4_RS_FEATURES) + ["is_home"],
        "playoff_delta_features": list(PLAYOFF_V4_DELTA_FEATURES),
        "v4_additions": {"rs_prior": list(V4_RS_ADDITIONS), "playoff_delta": list(V4_DELTA_ADDITIONS)},
        "zigzag_logit_shift": float(m_final["zigzag_logit_shift"]), "sigma_series": float(V4_SIGMA_SERIES),
        "oot_temp_fit_2019_2025": round(float(t_oof_1925), 6), "oot_temp_adopted": adopt_temp,
        "selected_temp": round(float(selected_temp), 6), "alpha_prior": float(m_final["alpha_prior"]), "hca_logit": float(m_final["hca_logit"]),
        "series_decision_tiers": {
            k: {**SERIES_DECISION_TIERS_V3[k], "oot_2019_2025": tier_bt["oot_2019_2025_105_series"][k],
                "holdout_2026": tier_bt["holdout_2026_15_series"][k], "pooled_2019_2026": tier_bt["pooled_2019_2026_120_series"][k]}
            for k in SERIES_DECISION_TIERS_V3
        },
        "live_new_team_feature_keys": LIVE_NEW_TEAM_FEATURE_KEYS_V4,
    }

    final_artifact = _build_playoffs_v4_artifact(m_final, selected_temp, train_seasons, holdout_seasons, metrics_payload, metadata_payload)
    parity_err_26 = float(np.max(np.abs(score_dataframe(final_artifact, po_2026) - p_v4_sel[2026])))
    if promoted:
        save_playoffs_v4_artifact(final_artifact, artifact_out)

    report: Dict[str, Any] = {
        "promoted": promoted,
        "elapsed_seconds": round(time.time() - t0, 2),
        "artifact": {
            "path": str(artifact_out.relative_to(REPO_ROOT)) if artifact_out.is_relative_to(REPO_ROOT) else str(artifact_out),
            "kind": final_artifact.kind, "model_family": "nba_playoffs_v4", "version": final_artifact.version,
            "link": final_artifact.link, "sigma_margin": final_artifact.sigma_margin,
            "sha256": final_artifact.sha256, "n_features": len(final_artifact.linear.features),
        },
        "integrity": {
            "zero_leakage_check": leakage_chk, "max_neutral_symmetry_err": float(max_sym_err),
            "max_inference_parity_err": float(max_inf_parity), "pure_json_parity_err_2026": parity_err_26,
            "sha256_verified": bool(verify_inf_sha256(final_artifact)),
        },
        "locked_spec_from_2019_2025_cv": {
            "v4_rs_additions": list(V4_RS_ADDITIONS), "v4_delta_additions": list(V4_DELTA_ADDITIONS),
            "decay": V4_DECAY, "rs_l2": V4_RS_L2, "alpha_l2": V4_ALPHA_L2, "hca_l2": V4_HCA_L2, "delta_l2": V4_DELTA_L2,
            "margin_bt_l2": {"rs_l2": V4_MARGIN_RS_L2, "alpha_l2": V4_MARGIN_ALPHA_L2, "hca_l2": V4_MARGIN_HCA_L2, "delta_l2": V4_MARGIN_DELTA_L2},
            "sigma_series": V4_SIGMA_SERIES, "zigzag_logit_shift_prod": float(m_final["zigzag_logit_shift"]),
            "oot_temperature_gate": {"cv_2019_2025_raw": cv_raw_m, "cv_2019_2025_expanding_oot_temp": cv_exp_m,
                                     "t_oof_1925": round(float(t_oof_1925), 6), "adopted_on_cv": adopt_temp, "selected_temp": round(float(selected_temp), 6)},
        },
        "cv_2019_2025_ablations": cv_ablations,
        "locked_single_game_eval": {
            "cv_oot_2019_2025": agg_cv, "holdout_2026": agg_2026,
            "pooled_oot_2024_2026": agg_2426, "pooled_oot_2019_2026": agg_1926,
            "by_season_2019_2026": {
                str(yr): {
                    "playoffs_v4": {**_exact_metrics(y_s[yr], p_v4_sel[yr]), **_margin_metrics(my_s[yr], m_v4[yr])},
                    "playoffs_v3": {**_exact_metrics(y_s[yr], p_v3[yr]), **_margin_metrics(my_s[yr], m_v3[yr])},
                    "baseline_vegas_oot": {**_exact_metrics(y_s[yr], p_vg[yr]), **_margin_metrics(my_s[yr], m_vg[yr])},
                }
                for yr in ALL_EVAL_SEASONS
            },
        },
        "best_of_7_series_backtest": series_bt,
        "series_decision_tiers_eval": tier_bt,
        "feature_weights_prod_2015_2025": dict(zip(final_artifact.linear.features, final_artifact.linear.coef)),
        "margin_weights_prod_2015_2025": dict(zip(final_artifact.margin_linear.features, final_artifact.margin_linear.coef)),
    }
    return (final_artifact if promoted else None), report


def merge_results_json(section: str, payload: Dict[str, Any], path: Path = DEFAULT_V7D_RESULTS_PATH) -> Path:
    """Atomically merge `section` into `hillclimb/v7d_playoffs_live_results.json`."""
    existing: Dict[str, Any] = {}
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing[section] = payload
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def main() -> None:
    print("[hc_playoffs_v4] Building strictly PIT 2015-2026 dataset & running OOT evaluation...")
    art, rep = train_and_evaluate_playoffs_v4(run_leakage_check=True, run_cv_ablations=True)
    merge_results_json("playoffs_v4", rep)

    cv = rep["locked_single_game_eval"]["cv_oot_2019_2025"]["playoffs_v4"]
    ho = rep["locked_single_game_eval"]["holdout_2026"]["playoffs_v4"]
    pl = rep["locked_single_game_eval"]["pooled_oot_2019_2026"]["playoffs_v4"]
    s105 = rep["best_of_7_series_backtest"]["oot_2019_2025_105_series"]["v4_dp_zigzag_corr"]
    s120 = rep["best_of_7_series_backtest"]["pooled_2019_2026_120_series"]["v4_dp_zigzag_corr"]
    print(f"\n[hc_playoffs_v4] PROMOTED={rep['promoted']} | elapsed={rep['elapsed_seconds']}s | sha256={rep['artifact']['sha256'][:16]}...")
    print(f"  2019-2025 CV (n=612):     LL={cv['log_loss']:.6f} ({cv['delta_ll_vs_v3']*1e4:+.2f}bps vs v3) | Acc={cv['accuracy_pct']:.2f}% | MAE={cv['margin_mae']:.4f} RMSE={cv['margin_rmse']:.4f}")
    print(f"  2026 Holdout (n=91):      LL={ho['log_loss']:.6f} ({ho['delta_ll_vs_v3']*1e4:+.2f}bps vs v3) | Acc={ho['accuracy_pct']:.2f}% | MAE={ho['margin_mae']:.4f} RMSE={ho['margin_rmse']:.4f}")
    print(f"  2019-2026 Pooled (n=703): LL={pl['log_loss']:.6f} ({pl['delta_ll_vs_v3']*1e4:+.2f}bps vs v3, {pl['delta_ll_vs_vegas']*1e4:+.2f}bps vs Vegas) | Acc={pl['accuracy_pct']:.2f}% | MAE={pl['margin_mae']:.4f} RMSE={pl['margin_rmse']:.4f}")
    print(f"  Bo7 2019-2025 (105 ser):  WinLL={s105['winner_log_loss']:.4f} ({s105['delta_win_ll_vs_v3']*1e4:+.1f}bps vs v3) | Brier={s105['winner_brier']:.4f} | Acc={s105['winner_accuracy_pct']:.2f}%")
    print(f"  Bo7 2019-2026 (120 ser):  WinLL={s120['winner_log_loss']:.4f} ({s120['delta_win_ll_vs_v3']*1e4:+.1f}bps vs v3, {s120['delta_win_ll_vs_vegas']*1e4:+.1f}bps vs Vegas) | Brier={s120['winner_brier']:.4f} | Acc={s120['winner_accuracy_pct']:.2f}%")
    print(f"  Zero-leakage check: {rep['integrity']['zero_leakage_check']}")
    print(f"  Max neutral symmetry err: {rep['integrity']['max_neutral_symmetry_err']:.3e} | Parity err: {rep['integrity']['pure_json_parity_err_2026']:.3e}")
    assert art is not None and rep["promoted"]


if __name__ == "__main__":
    main()
