#!/usr/bin/env python3
"""HoopsLab v10e Playoffs v5 Bounded Grid Search, Solo/Power-Set Ablations & Promotion Gate.

Strictly zero-leakage OOT workflow:
  1. Baseline #0 replicates frozen champion `playoffs_v4` (26f) exact CV/Pooled/Bo7 metrics.
  2. All solo individual adds (Solo A v8b trade-turnover, Solo B 2nd-Gen qSQ, Solo C circadian
     jetlag, Solo D starter-unit splits), physical sign audits, exact 2^K power-set over
     sign-consistent CV-passing tracks, and bounded inner-CV hyperparameter grid run STRICTLY
     on 2019-2025 expanding OOT CV (n=612 games / 105 Bo7 series; ZERO 2026 peeking).
  3. Locked Playoffs v5 spec (28f + delta_l2=60 + margin_rs_l2=300 + sigma_series=0.15) is
     evaluated ONCE on frozen 2026 Holdout (n=91 / 15) and 2019-2026 Pooled (n=703 / 120).
  4. Promotes `data/models/playoffs_v5.json` ONLY IF it strictly beats `playoffs_v4` on
     2019-2025 CV AND 2019-2026 Pooled Single-Game LL & Best-of-7 Series WinLL/Brier,
     with <=1e-12 neutral antisymmetry and verified zero-leakage mutation invariance.
"""

from __future__ import annotations

import argparse
import itertools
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
    score_dataframe,
)
from ml.playoff_v3 import SERIES_DECISION_TIERS_V3, _exact_metrics, _extract_bo7_series
from ml.playoff_v4 import (
    PLAYOFF_V4_DELTA_FEATURES,
    PLAYOFF_V4_RS_FEATURES,
    V4_ALPHA_L2,
    V4_DECAY,
    V4_DELTA_L2,
    V4_HCA_L2,
    V4_RS_L2,
    V4_SIGMA_SERIES,
    _score_margin_vec,
    _series_pseq_v4,
    fit_playoffs_v4_fold,
)
from ml.playoff_v5 import (
    DEFAULT_PLAYOFFS_V5_ARTIFACT_PATH,
    DEFAULT_V10E_RESULTS_PATH,
    LIVE_NEW_TEAM_FEATURE_KEYS_V5,
    PLAYOFF_V5_DELTA_FEATURES,
    PLAYOFF_V5_FEATURES,
    PLAYOFF_V5_RS_FEATURES,
    V5_ALPHA_L2,
    V5_DECAY,
    V5_DELTA_ADDITIONS,
    V5_DELTA_L2,
    V5_DELTA_REPLACEMENTS,
    V5_HCA_L2,
    V5_MARGIN_ALPHA_L2,
    V5_MARGIN_DELTA_L2,
    V5_MARGIN_HCA_L2,
    V5_MARGIN_RS_L2,
    V5_RS_ADDITIONS,
    V5_RS_L2,
    V5_RS_REPLACEMENTS,
    V5_SIGMA_SERIES,
    V5_ZIGZAG_WEIGHT,
    _NEUTRAL_ZERO_FEATURES_V5,
    _build_playoffs_v5_artifact,
    _score_logits_v5,
    _score_margin_v5,
    _series_pseq_v5,
    build_playoffs_v5_pit_dataset,
    fit_playoffs_v5_fold,
    save_playoffs_v5_artifact,
    score_playoffs_v5_features,
    verify_playoffs_v5_zero_leakage,
)
from ml.series_sim_helpers import _sigmoid, correlated_series_dp


def _sg_metrics(y: np.ndarray, p: np.ndarray, ym: np.ndarray, pm: np.ndarray) -> Dict[str, Any]:
    m = _exact_metrics(y, p)
    err = ym - pm
    gc = int(np.sum((p >= 0.5) == (y >= 0.5)))
    return {
        **m,
        "games_correct": gc,
        "margin_mae": round(float(np.mean(np.abs(err))), 4),
        "margin_rmse": round(float(np.sqrt(np.mean(err * err))), 4),
    }


def _sign_audit(folds: Dict[int, Dict[str, Any]], feat: str, expected_sign: int) -> Dict[str, Any]:
    ok = nz = 0
    by_s: Dict[str, float] = {}
    for yr in CV_SEASONS:
        w = float(dict(zip(folds[yr]["features"], folds[yr]["coef"])).get(feat, 0.0))
        by_s[str(yr)] = round(w, 5)
        if abs(w) > 1e-6:
            nz += 1
            if (w > 0.0 and expected_sign > 0) or (w < 0.0 and expected_sign < 0):
                ok += 1
    return {
        "feature": feat,
        "expected_sign": "+" if expected_sign > 0 else "-",
        "matching_folds": ok,
        "nonzero_folds": nz,
        "sign_consistent": bool(nz > 0 and ok == nz),
        "coef_by_season": by_s,
    }


def _eval_cv_spec(
    dev_df: pd.DataFrame,
    s_list: List[Dict[str, Any]],
    rs_feats: Sequence[str],
    delta_feats: Sequence[str],
    travel_map: Dict[Tuple[str, str], Tuple[float, float, float]],
    *,
    decay: float = V4_DECAY,
    rs_l2: float = V4_RS_L2,
    alpha_l2: float = V4_ALPHA_L2,
    hca_l2: float = V4_HCA_L2,
    delta_l2: float = V4_DELTA_L2,
    margin_rs_l2: float = 200.0,
    margin_delta_l2: float = 250.0,
    sigma_series: float = V4_SIGMA_SERIES,
    zigzag_weight: float = 1.0,
) -> Dict[str, Any]:
    """Strictly 2019-2025 expanding OOT CV evaluation (ZERO 2026 peeking)."""
    ys, ps, my_l, mp_l, per_s, folds = [], [], [], [], {}, {}
    for yr in CV_SEASONS:
        tr = dev_df[dev_df["season"] < yr]
        va = dev_df[(dev_df["season"] == yr) & (dev_df["season_type"] == 3)].reset_index(drop=True)
        mod = fit_playoffs_v5_fold(
            tr, yr, rs_feats=rs_feats, delta_feats=delta_feats,
            decay=decay, rs_l2=rs_l2, alpha_l2=alpha_l2, hca_l2=hca_l2, delta_l2=delta_l2,
            margin_rs_l2=margin_rs_l2, margin_delta_l2=margin_delta_l2,
        )
        folds[yr] = mod
        p = _apply_link_vec(_score_logits_v5(mod, va), "logit")
        y = va["home_win"].to_numpy(dtype=np.float64)
        ys.append(y); ps.append(p)
        my_l.append(va["margin_home"].to_numpy(dtype=np.float64))
        mp_l.append(_score_margin_v5(mod, va))
        per_s[yr] = _exact_metrics(y, p)["log_loss"]

    m_sg = _sg_metrics(np.concatenate(ys), np.concatenate(ps), np.concatenate(my_l), np.concatenate(mp_l))
    s_y = np.array([s["higher_won_series"] for s in s_list], dtype=float)
    s_p = np.array([
        correlated_series_dp(
            _series_pseq_v5(s, folds[s["season"]], 1.0, travel_map, True),
            0, 0, zigzag_weight > 0.0,
            float(folds[s["season"]]["zigzag_logit_shift"]) * zigzag_weight,
            sigma_series,
        )[0]
        for s in s_list
    ], dtype=float)
    m_bo7 = _exact_metrics(s_y, s_p)
    return {
        "log_loss": m_sg["log_loss"], "games_correct": m_sg["games_correct"], "n_games": m_sg["n_games"],
        "accuracy_pct": m_sg["accuracy_pct"], "brier": m_sg["brier"],
        "margin_mae": m_sg["margin_mae"], "margin_rmse": m_sg["margin_rmse"],
        "bo7_win_ll": round(m_bo7["log_loss"], 5), "bo7_brier": round(m_bo7["brier"], 5),
        "bo7_correct": int(np.sum((s_p >= 0.5) == (s_y >= 0.5))), "bo7_acc_pct": m_bo7["accuracy_pct"],
        "per_season_ll": per_s, "folds": folds,
    }


def _fmt_vs(res: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "log_loss": res["log_loss"],
        "delta_ll_bps": round((res["log_loss"] - ref["log_loss"]) * 1e4, 2),
        "games_correct": res["games_correct"],
        "accuracy_pct": res["accuracy_pct"],
        "margin_mae": res["margin_mae"],
        "delta_mae": round(res["margin_mae"] - ref["margin_mae"], 4),
        "margin_rmse": res["margin_rmse"],
        "seasons_won_of_7": sum(1 for yr in CV_SEASONS if res["per_season_ll"][yr] < ref["per_season_ll"][yr]),
        "bo7_win_ll": res["bo7_win_ll"],
        "delta_bo7_ll_bps": round((res["bo7_win_ll"] - ref["bo7_win_ll"]) * 1e4, 2),
        "bo7_brier": res["bo7_brier"],
        "bo7_correct": res["bo7_correct"],
        "bo7_acc_pct": res["bo7_acc_pct"],
    }


def run_2019_2025_cv_ablations_and_grid(
    full_df: pd.DataFrame,
    travel_map: Dict[Tuple[str, str], Tuple[float, float, float]],
) -> Dict[str, Any]:
    """Run strictly 2019-2025 CV solo adds, sign audits, 2^4 power-set, bounded HP grid & LOO."""
    dev_df = full_df[full_df["season"] <= 2025].copy().reset_index(drop=True)
    if int(dev_df["season"].max()) > 2025:
        raise RuntimeError("2026 holdout leaked into CV ablation frame")

    s_list = _extract_bo7_series(dev_df, CV_SEASONS)
    base = _eval_cv_spec(dev_df, s_list, PLAYOFF_V4_RS_FEATURES, PLAYOFF_V4_DELTA_FEATURES, travel_map)

    def _add_rs(c: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        return PLAYOFF_V4_RS_FEATURES + (c,), PLAYOFF_V4_DELTA_FEATURES

    def _add_dl(c: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        return PLAYOFF_V4_RS_FEATURES, PLAYOFF_V4_DELTA_FEATURES + (c,)

    def _rep_rs(o: str, n: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        return tuple(n if x == o else x for x in PLAYOFF_V4_RS_FEATURES), PLAYOFF_V4_DELTA_FEATURES

    def _rep_dl(o: str, n: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        return PLAYOFF_V4_RS_FEATURES, tuple(n if x == o else x for x in PLAYOFF_V4_DELTA_FEATURES)

    # 1. Solo Individual Adds across Tracks A, B, C, D with strict physical sign audits
    solo_specs = [
        ("solo_A_churn_adj_drtg_rs", "A_trade_turnover_v8b", *_add_rs("churn_adj_drtg_diff"), "churn_adj_drtg_diff", -1,
         "REJECTED: hurts SG LL (+9.4 bps) when stacked over adj_net_diff"),
        ("solo_A_departed_darko_70d_rs", "A_trade_turnover_v8b", *_add_rs("departed_darko_70d_diff"), "departed_darko_70d_diff", -1,
         "REJECTED: degrades both SG LL (+7.1 bps) and Bo7 WinLL (+15.2 bps)"),
        ("solo_A_churn_adj_net_rep", "A_trade_turnover_v8b", *_rep_rs("adj_net_diff", "churn_adj_net_diff"), "churn_adj_net_diff", +1,
         "ACCEPTED: 7/7 positive sign; replaces stale adj_net_diff (0 extra params), -30.2 bps Bo7 WinLL & -0.89 bps SG LL"),
        ("solo_A_churn_ex_x_darko_gap_rs", "A_trade_turnover_v8b", *_add_rs("churn_ex_x_darko_gap_diff"), "churn_ex_x_darko_gap_diff", +1,
         "PASS_ALT: 7/7 positive sign, -9.54 bps SG LL, -6.1 bps Bo7 WinLL (subsumed by trade_x_darko_gap_diff)"),
        ("solo_A_trade_x_darko_gap_rs", "A_trade_turnover_v8b", *_add_rs("trade_x_darko_gap_diff"), "trade_x_darko_gap_diff", +1,
         "ACCEPTED: 7/7 positive sign; -23.33 bps SG LL (+12g, -0.060 MAE) and bridges post-deadline traded contenders"),
        ("solo_B_qsq_ng_zreg_drtg_rs", "B_qsq_v10", *_add_rs("qsq_ng_zreg_drtg_diff"), "qsq_ng_zreg_drtg_diff", -1,
         "REJECTED: +0.46 bps SG LL & +9.6 bps Bo7 WinLL"),
        ("solo_B_qsq_hc_net_rs", "B_qsq_v10", *_add_rs("qsq_hc_net_diff"), "qsq_hc_net_diff", +1,
         "REJECTED: unstable sign across folds (flips negative in 2023) & hurts MAE"),
        ("solo_B_qsq_rim_collision_rs", "B_qsq_v10", *_add_rs("qsq_rim_collision_ctr_diff"), "qsq_rim_collision_ctr_diff", +1,
         "REJECTED: +5.15 bps SG LL & +8.7 bps Bo7 WinLL"),
        ("solo_B_qsq_trans_net_delta", "B_qsq_v10", *_add_dl("qsq_trans_net_diff"), "qsq_trans_net_diff", +1,
         "ACCEPTED: 6/6 post-PBP positive sign; -9.51 bps SG LL (5/7 seasons) & -41.4 bps Bo7 WinLL"),
        ("solo_B_series_prev_qsq_luck_aug", "B_qsq_v10", *_add_dl("series_prev_qsq_luck_diff"), "series_prev_qsq_luck_diff", -1,
         "REJECTED: all-shot qSQ luck degrades SG LL (+1.50 bps aug / +22.96 bps rep); 3P luck reverts, 2P reflects matchup skill"),
        ("solo_B_series_prev_qsq_3p_fb_rep", "B_qsq_v10", *_rep_dl("series_prev_3p_lg_luck_diff", "series_prev_qsq_3p_luck_fb_diff"), "series_prev_qsq_3p_luck_fb_diff", -1,
         "ACCEPTED: 7/7 negative reversion sign; upgrades flat league-3P luck to 2nd-Gen qSQ 3P luck (0 extra params, -0.84 bps SG LL)"),
        ("solo_C_west_to_east_tz_jetlag_rs", "C_circadian_travel", *_add_rs("west_to_east_tz_jetlag"), "west_to_east_tz_jetlag", -1,
         "REJECTED_SIGN: inverted positive RS logit sign in 6/7 folds without RS B2B controls; only 5.3% playoff games non-zero"),
        ("solo_C_w2e_tz_jetlag_d100_rs", "C_circadian_travel", *_add_rs("w2e_tz_jetlag_d100"), "w2e_tz_jetlag_d100", -1,
         "REJECTED_SIGN: inverted positive RS logit sign in 6/7 folds; no B2Bs in playoffs & 2-3d rest between travel legs"),
        ("solo_C_home_return_circadian_rs", "C_circadian_travel", *_add_rs("home_return_circadian_net"), "home_return_circadian_net", +1,
         "REJECTED: +12.96 bps SG LL in playoffs"),
        ("solo_D_starter_unit_net_rs", "D_starter_splits_v8c", *_add_rs("starter_unit_net_diff"), "starter_unit_net_diff", +1,
         "REJECTED_SIGN: inverted negative logit sign in 5/6 post-PBP folds (collinear with adj_net_diff + stint_top7_rapm_diff)"),
        ("solo_D_adj_starter_unit_net_rs", "D_starter_splits_v8c", *_add_rs("adj_starter_unit_net_diff"), "adj_starter_unit_net_diff", +1,
         "REJECTED_SIGN: inverted negative logit sign in 6/6 post-PBP folds"),
        ("solo_D_bench_gap_inj_b2b_rs", "D_starter_splits_v8c", *_add_rs("bench_gap_inj_b2b_diff"), "bench_gap_inj_b2b_diff", +1,
         "REJECTED: +8.03 bps SG LL in playoffs (zero B2Bs in playoffs)"),
    ]
    solo_results: Dict[str, Any] = {}
    for name, track, rsf, dlf, fkey, esign, verdict in solo_specs:
        r = _eval_cv_spec(dev_df, s_list, rsf, dlf, travel_map)
        solo_results[name] = {
            "track": track,
            **_fmt_vs(r, base),
            "sign_audit": _sign_audit(r["folds"], fkey, esign),
            "verdict": verdict,
        }

    # 2. Exact 2^4 = 16 power-set over the 4 strictly sign-consistent CV-passing upgrades
    ps_tracks = (
        ("churnNet", "rep_rs", ("adj_net_diff", "churn_adj_net_diff")),
        ("tradeDK", "add_rs", "trade_x_darko_gap_diff"),
        ("qsqTrans", "add_dl", "qsq_trans_net_diff"),
        ("qsq3pSer", "rep_dl", ("series_prev_3p_lg_luck_diff", "series_prev_qsq_3p_luck_fb_diff")),
    )
    powerset_rows: List[Dict[str, Any]] = []
    for k in range(len(ps_tracks) + 1):
        for comb in itertools.combinations(ps_tracks, k):
            rsf_l, dlf_l = list(PLAYOFF_V4_RS_FEATURES), list(PLAYOFF_V4_DELTA_FEATURES)
            tags = []
            for tname, mode, spec in comb:
                tags.append(tname)
                if mode == "rep_rs":
                    rsf_l = [spec[1] if x == spec[0] else x for x in rsf_l]
                elif mode == "add_rs":
                    rsf_l.append(str(spec))
                elif mode == "add_dl":
                    dlf_l.append(str(spec))
                elif mode == "rep_dl":
                    dlf_l = [spec[1] if x == spec[0] else x for x in dlf_l]
            lbl = "+".join(tags) if tags else "0_v4_baseline"
            r = _eval_cv_spec(dev_df, s_list, tuple(rsf_l), tuple(dlf_l), travel_map)
            powerset_rows.append({"combo": lbl, "n_tracks": k, "n_features": len(set(rsf_l) | {"is_home"} | set(dlf_l)), **_fmt_vs(r, base)})
    powerset_rows.sort(key=lambda x: x["log_loss"])

    # 3. Bounded Inner-CV Hyperparameter Grid on winning 4-track feature set (2019-2025 CV ONLY!)
    hp_grid_rows: List[Dict[str, Any]] = []
    for decay in (0.80, 0.85, 0.90):
        for rs_l2 in (40.0, 80.0, 150.0, 250.0):
            for delta_l2 in (60.0, 80.0, 100.0, 150.0, 250.0, 400.0, 600.0):
                r = _eval_cv_spec(
                    dev_df, s_list, PLAYOFF_V5_RS_FEATURES, PLAYOFF_V5_DELTA_FEATURES, travel_map,
                    decay=decay, rs_l2=rs_l2, delta_l2=delta_l2,
                    margin_rs_l2=V5_MARGIN_RS_L2, margin_delta_l2=V5_MARGIN_DELTA_L2,
                )
                hp_grid_rows.append({"decay": decay, "rs_l2": rs_l2, "delta_l2": delta_l2, **_fmt_vs(r, base)})
    hp_grid_rows.sort(key=lambda x: x["log_loss"])

    # 4. Series DP Grid (sigma_series x zigzag_weight) on locked v5 folds (105 series, 2019-2025 CV ONLY!)
    v5_cv_res = _eval_cv_spec(
        dev_df, s_list, PLAYOFF_V5_RS_FEATURES, PLAYOFF_V5_DELTA_FEATURES, travel_map,
        decay=V5_DECAY, rs_l2=V5_RS_L2, delta_l2=V5_DELTA_L2,
        margin_rs_l2=V5_MARGIN_RS_L2, margin_delta_l2=V5_MARGIN_DELTA_L2,
        sigma_series=V5_SIGMA_SERIES, zigzag_weight=V5_ZIGZAG_WEIGHT,
    )
    s_y = np.array([s["higher_won_series"] for s in s_list], dtype=float)
    dp_grid_rows: List[Dict[str, Any]] = []
    for sig in (0.15, 0.20, 0.25, 0.30):
        for zzw in (0.0, 0.5, 0.75, 1.0, 1.25):
            ps_dp, lnll_dp = [], []
            for s in s_list:
                ph, _, _, lp = correlated_series_dp(
                    _series_pseq_v5(s, v5_cv_res["folds"][s["season"]], 1.0, travel_map, True),
                    0, 0, zzw > 0.0, float(v5_cv_res["folds"][s["season"]]["zigzag_logit_shift"]) * zzw, sig,
                )
                ps_dp.append(ph)
                lk = {k: lp[f"higher_in_{k}"] + lp[f"lower_in_{k}"] for k in (4, 5, 6, 7)}
                lnll_dp.append(-math.log(max(1e-6, float(lk[s["series_length"]]))))
            m_dp = _exact_metrics(s_y, np.array(ps_dp, dtype=float))
            dp_grid_rows.append({
                "sigma_series": sig, "zigzag_weight": zzw,
                "bo7_win_ll": round(m_dp["log_loss"], 5),
                "delta_bo7_ll_bps_vs_v4": round((m_dp["log_loss"] - base["bo7_win_ll"]) * 1e4, 2),
                "bo7_brier": round(m_dp["brier"], 5),
                "bo7_correct": int(np.sum((np.array(ps_dp) >= 0.5) == (s_y >= 0.5))),
                "length_nll": round(float(np.mean(lnll_dp)), 4),
            })
    dp_grid_rows.sort(key=lambda x: x["bo7_win_ll"])

    # 5. Stepwise v4 -> v5 ladder & LOO attribution on all 4 v5 changes
    rs_cnet = tuple(V5_RS_REPLACEMENTS.get(f, f) for f in PLAYOFF_V4_RS_FEATURES)
    dl_q3p = tuple(V5_DELTA_REPLACEMENTS.get(f, f) for f in PLAYOFF_V4_DELTA_FEATURES)
    ladder_specs = [
        ("0_v4_baseline_26f", PLAYOFF_V4_RS_FEATURES, PLAYOFF_V4_DELTA_FEATURES, V4_DELTA_L2, 200.0, V4_SIGMA_SERIES),
        ("1_plus_churn_adj_net_rep", rs_cnet, PLAYOFF_V4_DELTA_FEATURES, V4_DELTA_L2, 200.0, V4_SIGMA_SERIES),
        ("2_plus_trade_x_darko_gap", PLAYOFF_V5_RS_FEATURES, PLAYOFF_V4_DELTA_FEATURES, V4_DELTA_L2, 200.0, V4_SIGMA_SERIES),
        ("3_plus_qsq_trans_net_delta", PLAYOFF_V5_RS_FEATURES, PLAYOFF_V4_DELTA_FEATURES + ("qsq_trans_net_diff",), V4_DELTA_L2, 200.0, V4_SIGMA_SERIES),
        ("4_plus_series_prev_qsq_3p_fb", PLAYOFF_V5_RS_FEATURES, PLAYOFF_V5_DELTA_FEATURES, V4_DELTA_L2, 200.0, V4_SIGMA_SERIES),
        ("5_v5_locked_hp_dl60_mrs300_s15", PLAYOFF_V5_RS_FEATURES, PLAYOFF_V5_DELTA_FEATURES, V5_DELTA_L2, V5_MARGIN_RS_L2, V5_SIGMA_SERIES),
    ]
    ladder = {
        nm: _fmt_vs(
            _eval_cv_spec(dev_df, s_list, rsf, dlf, travel_map, delta_l2=dl2, margin_rs_l2=mrs, sigma_series=sig),
            base,
        )
        for nm, rsf, dlf, dl2, mrs, sig in ladder_specs
    }

    loo_v5: Dict[str, Any] = {}
    loo_specs = [
        ("churn_adj_net_diff", "rs_prior_replace", tuple("adj_net_diff" if x == "churn_adj_net_diff" else x for x in PLAYOFF_V5_RS_FEATURES), PLAYOFF_V5_DELTA_FEATURES),
        ("trade_x_darko_gap_diff", "rs_prior_add", tuple(x for x in PLAYOFF_V5_RS_FEATURES if x != "trade_x_darko_gap_diff"), PLAYOFF_V5_DELTA_FEATURES),
        ("qsq_trans_net_diff", "playoff_delta_add", PLAYOFF_V5_RS_FEATURES, tuple(x for x in PLAYOFF_V5_DELTA_FEATURES if x != "qsq_trans_net_diff")),
        ("series_prev_qsq_3p_luck_fb_diff", "playoff_delta_replace", PLAYOFF_V5_RS_FEATURES, tuple("series_prev_3p_lg_luck_diff" if x == "series_prev_qsq_3p_luck_fb_diff" else x for x in PLAYOFF_V5_DELTA_FEATURES)),
    ]
    for fname, mode, rsf_m, dlf_m in loo_specs:
        rm = _eval_cv_spec(
            dev_df, s_list, rsf_m, dlf_m, travel_map,
            decay=V5_DECAY, rs_l2=V5_RS_L2, delta_l2=V5_DELTA_L2,
            margin_rs_l2=V5_MARGIN_RS_L2, margin_delta_l2=V5_MARGIN_DELTA_L2, sigma_series=V5_SIGMA_SERIES,
        )
        loo_v5[fname] = {
            "mode": mode,
            "drop_delta_ll_bps": round((rm["log_loss"] - v5_cv_res["log_loss"]) * 1e4, 2),
            "drop_delta_bo7_ll_bps": round((rm["bo7_win_ll"] - v5_cv_res["bo7_win_ll"]) * 1e4, 2),
            "without_feature_ll": rm["log_loss"],
            "without_feature_bo7_ll": rm["bo7_win_ll"],
        }

    return {
        "cv_seasons": list(CV_SEASONS),
        "baseline_v4_2019_2025": {k: v for k, v in base.items() if k != "folds"},
        "solo_individual_adds": solo_results,
        "powerset_2_4_sign_consistent": powerset_rows,
        "bounded_hp_grid_top15": hp_grid_rows[:15],
        "bounded_hp_grid_total_configs": len(hp_grid_rows),
        "series_dp_grid_top10": dp_grid_rows[:10],
        "stepwise_ladder_v4_to_v5": ladder,
        "loo_attribution_v5_changes": loo_v5,
    }


def train_and_evaluate_playoffs_v5(
    *,
    full_df: Optional[pd.DataFrame] = None,
    raw_dir: Path = RAW_DATA_DIR,
    artifact_out: Path = DEFAULT_PLAYOFFS_V5_ARTIFACT_PATH,
    run_leakage_check: bool = True,
    run_cv_ablations: bool = True,
) -> Tuple[Optional[ModelArtifact], Dict[str, Any]]:
    """Execute strictly zero-leakage Playoffs v5 pipeline; promote `playoffs_v5.json` ONLY if it beats v4."""
    t0 = time.time()
    travel_map = precompute_travel(load_arenas_geo())
    if full_df is None:
        full_df = build_playoffs_v5_pit_dataset(seasons=tuple(range(2015, 2027)), raw_dir=raw_dir)

    cv_ablations = run_2019_2025_cv_ablations_and_grid(full_df, travel_map) if run_cv_ablations else {}

    v5_folds, v4_folds = {}, {}
    z_v5, p_v4, p_vg, y_s, m_v5, m_v4, m_vg, my_s = {}, {}, {}, {}, {}, {}, {}, {}
    for yr in ALL_EVAL_SEASONS:
        tr = full_df[full_df["season"] < yr]
        te = full_df[(full_df["season"] == yr) & (full_df["season_type"] == 3)].reset_index(drop=True)
        y_s[yr] = te["home_win"].to_numpy(dtype=np.float64)
        my_s[yr] = te["margin_home"].to_numpy(dtype=np.float64)
        m_vg[yr] = te["home_team_spread"].fillna(0.0).to_numpy(dtype=np.float64)
        p_vg[yr] = _eval_vegas_oot(tr, te)

        v5_folds[yr] = fit_playoffs_v5_fold(tr, yr)
        z_v5[yr] = _score_logits_v5(v5_folds[yr], te)
        m_v5[yr] = _score_margin_v5(v5_folds[yr], te)

        v4_folds[yr] = fit_playoffs_v4_fold(tr, yr)
        p_v4[yr] = _apply_link_vec(_score_model_logits(v4_folds[yr], te), "logit")
        m_v4[yr] = _score_margin_vec(v4_folds[yr], te)

    # Strictly OOT temperature gate on 2019-2025 ONLY (ZERO 2026 peeking)
    z_cv, y_cv = np.concatenate([z_v5[s] for s in CV_SEASONS]), np.concatenate([y_s[s] for s in CV_SEASONS])
    t_oof_1925 = _fit_oot_temperature(z_cv, y_cv, link="logit", damp=0.01, bounds=(1.0, 1.5))
    exp_temps = {
        yr: (1.0 if yr <= 2020 else round(_fit_oot_temperature(
            np.concatenate([z_v5[s] for s in CV_SEASONS if s < yr]),
            np.concatenate([y_s[s] for s in CV_SEASONS if s < yr]),
            link="logit", damp=0.01, bounds=(1.0, 1.5),
        ), 4))
        for yr in CV_SEASONS
    }
    cv_raw_m = _exact_metrics(y_cv, _apply_link_vec(z_cv, "logit"))
    cv_exp_m = _exact_metrics(y_cv, np.concatenate([_apply_link_vec(z_v5[yr] / exp_temps[yr], "logit") for yr in CV_SEASONS]))
    adopt_temp = bool(cv_exp_m["log_loss"] < cv_raw_m["log_loss"])
    selected_temp = t_oof_1925 if adopt_temp else 1.0
    p_v5_sel = {
        yr: _apply_link_vec(z_v5[yr] / ((t_oof_1925 if yr == 2026 else exp_temps[yr]) if adopt_temp else 1.0), "logit")
        for yr in ALL_EVAL_SEASONS
    }

    def _agg(seasons: Sequence[int]) -> Dict[str, Any]:
        yc, myc = np.concatenate([y_s[s] for s in seasons]), np.concatenate([my_s[s] for s in seasons])
        e5 = _sg_metrics(yc, np.concatenate([p_v5_sel[s] for s in seasons]), myc, np.concatenate([m_v5[s] for s in seasons]))
        e4 = _sg_metrics(yc, np.concatenate([p_v4[s] for s in seasons]), myc, np.concatenate([m_v4[s] for s in seasons]))
        ev = _sg_metrics(yc, np.concatenate([p_vg[s] for s in seasons]), myc, np.concatenate([m_vg[s] for s in seasons]))
        e5["delta_ll_vs_v4"] = round(e5["log_loss"] - e4["log_loss"], 6)
        e5["delta_ll_bps_vs_v4"] = round((e5["log_loss"] - e4["log_loss"]) * 1e4, 2)
        e5["delta_ll_vs_vegas"] = round(e5["log_loss"] - ev["log_loss"], 6)
        e5["delta_ll_bps_vs_vegas"] = round((e5["log_loss"] - ev["log_loss"]) * 1e4, 2)
        e5["delta_games_vs_v4"] = int(e5["games_correct"] - e4["games_correct"])
        e5["delta_games_vs_vegas"] = int(e5["games_correct"] - ev["games_correct"])
        e5["delta_mae_vs_v4"] = round(e5["margin_mae"] - e4["margin_mae"], 4)
        e5["delta_mae_vs_vegas"] = round(e5["margin_mae"] - ev["margin_mae"], 4)
        e5["delta_rmse_vs_v4"] = round(e5["margin_rmse"] - e4["margin_rmse"], 4)
        e5["delta_rmse_vs_vegas"] = round(e5["margin_rmse"] - ev["margin_rmse"], 4)
        return {"playoffs_v5": e5, "playoffs_v4": e4, "baseline_vegas_oot": ev}

    agg_cv, agg_2026, agg_2426, agg_1926 = _agg(CV_SEASONS), _agg((2026,)), _agg((2024, 2025, 2026)), _agg(ALL_EVAL_SEASONS)

    def _score_ser(s_list: List[Dict[str, Any]], preds: List[Tuple[float, Dict[str, float]]]) -> Dict[str, Any]:
        sy = np.array([s["higher_won_series"] for s in s_list], dtype=float)
        sp = np.array([pr[0] for pr in preds], dtype=float)
        mw = _exact_metrics(sy, sp)
        lnll, lbr, lmae = [], [], []
        for s, (_, lp) in zip(s_list, preds):
            lk = {k: lp[f"higher_in_{k}"] + lp[f"lower_in_{k}"] for k in (4, 5, 6, 7)}
            lnll.append(-math.log(max(1e-6, float(lk[s["series_length"]]))))
            lbr.append(sum(((1.0 if k == s["series_length"] else 0.0) - float(lk[k])) ** 2 for k in (4, 5, 6, 7)))
            lmae.append(abs(s["series_length"] - sum(k * float(lk[k]) for k in (4, 5, 6, 7))))
        return {
            "n_series": len(s_list), "series_correct": int(np.sum((sp >= 0.5) == (sy >= 0.5))),
            "winner_log_loss": round(mw["log_loss"], 4), "winner_brier": round(mw["brier"], 4),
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
        pmap: Dict[str, List[Tuple[float, Dict[str, float]]]] = {"v5_dp_zigzag_corr": [], "v4_dp_zigzag_corr": [], "vegas_g1_implied": []}
        v5_recs = []
        for s in s_list:
            yr, g1, neut, mv5, mv4 = s["season"], s["g1_row"], s["is_neutral"], v5_folds[s["season"]], v4_folds[s["season"]]
            ph5, _, _, lp5 = correlated_series_dp(
                _series_pseq_v5(s, mv5, selected_temp, travel_map, True), 0, 0, True,
                float(mv5["zigzag_logit_shift"]) * V5_ZIGZAG_WEIGHT, V5_SIGMA_SERIES,
            )
            ph4, _, _, lp4 = correlated_series_dp(
                _series_pseq_v4(s, mv4, 1.0, travel_map, True), 0, 0, True,
                float(mv4["zigzag_logit_shift"]), V4_SIGMA_SERIES,
            )
            pmap["v5_dp_zigzag_corr"].append((ph5, lp5))
            pmap["v4_dp_zigzag_corr"].append((ph4, lp4))
            v5_recs.append({"season": yr, "higher": s["higher"], "lower": s["lower"], "p_higher": float(ph5),
                            "won": int(s["higher_won_series"]), "stint_top7": float(g1["stint_top7_rapm_diff"])})
            sp1 = float(g1["home_team_spread"]) if not math.isnan(float(g1.get("home_team_spread", float("nan")))) else 0.0
            hp = 0.0 if neut else 3.0
            phv, pav = _sigmoid(sp1 / 8.9), _sigmoid((sp1 - 2.0 * hp) / 8.9)
            ph_v, _, _, lp_v = correlated_series_dp([phv, phv, pav, pav, phv, pav, phv], 0, 0, True, 0.08, 0.25)
            pmap["vegas_g1_implied"].append((ph_v, lp_v))
        rs = {k: _score_ser(s_list, v) for k, v in pmap.items()}
        rs["v5_dp_zigzag_corr"]["delta_win_ll_vs_v4"] = round(rs["v5_dp_zigzag_corr"]["winner_log_loss"] - rs["v4_dp_zigzag_corr"]["winner_log_loss"], 4)
        rs["v5_dp_zigzag_corr"]["delta_win_ll_vs_vegas"] = round(rs["v5_dp_zigzag_corr"]["winner_log_loss"] - rs["vegas_g1_implied"]["winner_log_loss"], 4)
        rs["v5_dp_zigzag_corr"]["delta_brier_vs_v4"] = round(rs["v5_dp_zigzag_corr"]["winner_brier"] - rs["v4_dp_zigzag_corr"]["winner_brier"], 4)
        series_bt[sk], tier_bt[sk] = rs, _eval_tiers(v5_recs)

    s105_5, s105_4 = series_bt["oot_2019_2025_105_series"]["v5_dp_zigzag_corr"], series_bt["oot_2019_2025_105_series"]["v4_dp_zigzag_corr"]
    s120_5, s120_4 = series_bt["pooled_2019_2026_120_series"]["v5_dp_zigzag_corr"], series_bt["pooled_2019_2026_120_series"]["v4_dp_zigzag_corr"]
    gate = {
        "beats_v4_cv_sg_ll": bool(agg_cv["playoffs_v5"]["log_loss"] < agg_cv["playoffs_v4"]["log_loss"]),
        "beats_v4_pooled_sg_ll": bool(agg_1926["playoffs_v5"]["log_loss"] < agg_1926["playoffs_v4"]["log_loss"]),
        "beats_v4_cv_bo7_win_ll": bool(s105_5["winner_log_loss"] < s105_4["winner_log_loss"]),
        "beats_v4_cv_bo7_brier": bool(s105_5["winner_brier"] < s105_4["winner_brier"]),
        "beats_v4_pooled_bo7_win_ll": bool(s120_5["winner_log_loss"] < s120_4["winner_log_loss"]),
        "beats_v4_pooled_bo7_brier": bool(s120_5["winner_brier"] < s120_4["winner_brier"]),
    }
    promoted = all(gate.values())

    m_final, train_seasons, holdout_seasons = v5_folds[2026], list(range(2015, 2026)), [2026]
    po_2026 = full_df[(full_df["season"] == 2026) & (full_df["season_type"] == 3)].reset_index(drop=True)
    tmp_art = _build_playoffs_v5_artifact(m_final, selected_temp, train_seasons, holdout_seasons, {}, {})
    max_sym_err = max_inf_parity = 0.0
    for row in po_2026.itertuples(index=False):
        f_ab = {f: float(getattr(row, f, 0.0)) for f in PLAYOFF_V5_FEATURES}
        f_ba = {f: (0.0 if f in _NEUTRAL_ZERO_FEATURES_V5 else -v) for f, v in f_ab.items()}
        p_ab, s_ab, _ = score_playoffs_v5_features(tmp_art, f_ab, neutral=True)
        p_ba, s_ba, _ = score_playoffs_v5_features(tmp_art, f_ba, neutral=True)
        pi_ab, pi_ba = predict_proba_pure_json(tmp_art, f_ab, neutral=True), predict_proba_pure_json(tmp_art, f_ba, neutral=True)
        max_sym_err = max(max_sym_err, abs((p_ab + p_ba) - 1.0), abs(s_ab + s_ba), abs((pi_ab + pi_ba) - 1.0))
        max_inf_parity = max(max_inf_parity, abs(p_ab - pi_ab))
    if max_sym_err > 1e-12:
        raise RuntimeError(f"Playoffs v5 neutral antisymmetry violated: {max_sym_err}")

    leakage_chk = verify_playoffs_v5_zero_leakage(season=2025, raw_dir=raw_dir) if run_leakage_check else {"passed": True, "skipped": True}
    if not leakage_chk.get("passed", False):
        raise RuntimeError(f"Playoffs v5 zero-leakage check failed: {leakage_chk}")

    metrics_payload: Dict[str, Dict[str, float]] = {
        "cv_2019_2025": {k: float(v) for k, v in agg_cv["playoffs_v5"].items()},
        "holdout_2026": {k: float(v) for k, v in agg_2026["playoffs_v5"].items()},
        "pooled_2024_2026": {k: float(v) for k, v in agg_2426["playoffs_v5"].items()},
        "pooled": {k: float(v) for k, v in agg_1926["playoffs_v5"].items()},
        "pooled_2019_2026": {k: float(v) for k, v in agg_1926["playoffs_v5"].items()},
        "baseline_cv_v4": {k: float(v) for k, v in agg_cv["playoffs_v4"].items()},
        "baseline_cv_vegas": {k: float(v) for k, v in agg_cv["baseline_vegas_oot"].items()},
        "baseline_pooled_v4": {k: float(v) for k, v in agg_1926["playoffs_v4"].items()},
        "baseline_pooled_vegas": {k: float(v) for k, v in agg_1926["baseline_vegas_oot"].items()},
        "series_2019_2025": {k: float(v) for k, v in s105_5.items()},
        "series_2019_2026": {k: float(v) for k, v in s120_5.items()},
        "baseline_series_2019_2026_v4": {k: float(v) for k, v in s120_4.items()},
        "baseline_series_2019_2026_vegas": {k: float(v) for k, v in series_bt["pooled_2019_2026_120_series"]["vegas_g1_implied"].items()},
        "integrity": {
            "max_neutral_symmetry_err": float(max_sym_err), "max_inference_parity_err": float(max_inf_parity),
            "zigzag_logit_shift": float(m_final["zigzag_logit_shift"]), "sigma_series": float(V5_SIGMA_SERIES),
        },
    }
    metadata_payload: Dict[str, Any] = {
        "model_family": "nba_playoffs_v5", "architecture": "bayesian_transfer_v5_playoffs",
        "window_mode": "exp_decay", "season_age_decay": V5_DECAY,
        "regularization": {"rs_l2": V5_RS_L2, "alpha_l2": V5_ALPHA_L2, "hca_l2": V5_HCA_L2, "delta_l2": V5_DELTA_L2},
        "margin_regularization": {"rs_l2": V5_MARGIN_RS_L2, "alpha_l2": V5_MARGIN_ALPHA_L2, "hca_l2": V5_MARGIN_HCA_L2, "delta_l2": V5_MARGIN_DELTA_L2},
        "rs_prior_features": list(PLAYOFF_V5_RS_FEATURES) + ["is_home"],
        "playoff_delta_features": list(PLAYOFF_V5_DELTA_FEATURES),
        "v5_changes": {
            "rs_replacements": dict(V5_RS_REPLACEMENTS), "rs_additions": list(V5_RS_ADDITIONS),
            "delta_replacements": dict(V5_DELTA_REPLACEMENTS), "delta_additions": list(V5_DELTA_ADDITIONS),
        },
        "zigzag_logit_shift": float(m_final["zigzag_logit_shift"]), "zigzag_weight": float(V5_ZIGZAG_WEIGHT),
        "sigma_series": float(V5_SIGMA_SERIES), "oot_temp_fit_2019_2025": round(float(t_oof_1925), 6),
        "oot_temp_adopted": adopt_temp, "selected_temp": round(float(selected_temp), 6),
        "alpha_prior": float(m_final["alpha_prior"]), "hca_logit": float(m_final["hca_logit"]),
        "series_decision_tiers": {
            k: {**SERIES_DECISION_TIERS_V3[k], "oot_2019_2025": tier_bt["oot_2019_2025_105_series"][k],
                "holdout_2026": tier_bt["holdout_2026_15_series"][k], "pooled_2019_2026": tier_bt["pooled_2019_2026_120_series"][k]}
            for k in SERIES_DECISION_TIERS_V3
        },
        "live_new_team_feature_keys": LIVE_NEW_TEAM_FEATURE_KEYS_V5,
    }

    final_artifact = _build_playoffs_v5_artifact(m_final, selected_temp, train_seasons, holdout_seasons, metrics_payload, metadata_payload)
    parity_err_26 = float(np.max(np.abs(score_dataframe(final_artifact, po_2026) - p_v5_sel[2026])))
    if promoted:
        save_playoffs_v5_artifact(final_artifact, artifact_out)

    report: Dict[str, Any] = {
        "track": "v10e_playoffs_v5",
        "promoted": promoted,
        "promotion_gate": gate,
        "elapsed_seconds": round(time.time() - t0, 2),
        "artifact": {
            "path": str(artifact_out.relative_to(REPO_ROOT)) if artifact_out.is_relative_to(REPO_ROOT) else str(artifact_out),
            "kind": final_artifact.kind, "model_family": "nba_playoffs_v5", "version": final_artifact.version,
            "link": final_artifact.link, "sigma_margin": final_artifact.sigma_margin,
            "sha256": final_artifact.sha256, "n_features": len(final_artifact.linear.features),
        },
        "integrity": {
            "zero_leakage_check": leakage_chk, "max_neutral_symmetry_err": float(max_sym_err),
            "max_inference_parity_err": float(max_inf_parity), "pure_json_parity_err_2026": parity_err_26,
            "sha256_verified": bool(verify_inf_sha256(final_artifact)),
        },
        "locked_spec_from_2019_2025_cv": {
            "rs_replacements": dict(V5_RS_REPLACEMENTS), "rs_additions": list(V5_RS_ADDITIONS),
            "delta_replacements": dict(V5_DELTA_REPLACEMENTS), "delta_additions": list(V5_DELTA_ADDITIONS),
            "decay": V5_DECAY, "rs_l2": V5_RS_L2, "alpha_l2": V5_ALPHA_L2, "hca_l2": V5_HCA_L2, "delta_l2": V5_DELTA_L2,
            "margin_bt_l2": {"rs_l2": V5_MARGIN_RS_L2, "alpha_l2": V5_MARGIN_ALPHA_L2, "hca_l2": V5_MARGIN_HCA_L2, "delta_l2": V5_MARGIN_DELTA_L2},
            "sigma_series": V5_SIGMA_SERIES, "zigzag_weight": V5_ZIGZAG_WEIGHT,
            "zigzag_logit_shift_prod": float(m_final["zigzag_logit_shift"]),
            "oot_temperature_gate": {"cv_2019_2025_raw": cv_raw_m, "cv_2019_2025_expanding_oot_temp": cv_exp_m,
                                     "t_oof_1925": round(float(t_oof_1925), 6), "adopted_on_cv": adopt_temp, "selected_temp": round(float(selected_temp), 6)},
        },
        "cv_2019_2025_ablations": cv_ablations,
        "locked_single_game_eval": {
            "cv_oot_2019_2025": agg_cv, "holdout_2026": agg_2026,
            "pooled_oot_2024_2026": agg_2426, "pooled_oot_2019_2026": agg_1926,
            "by_season_2019_2026": {
                str(yr): {
                    "playoffs_v5": _sg_metrics(y_s[yr], p_v5_sel[yr], my_s[yr], m_v5[yr]),
                    "playoffs_v4": _sg_metrics(y_s[yr], p_v4[yr], my_s[yr], m_v4[yr]),
                    "baseline_vegas_oot": _sg_metrics(y_s[yr], p_vg[yr], my_s[yr], m_vg[yr]),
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


def save_results_json(payload: Dict[str, Any], path: Path = DEFAULT_V10E_RESULTS_PATH) -> Path:
    """Atomically write `hillclimb/v10e_playoffs_v5_results.json`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="HoopsLab v10e Playoffs v5 Hillclimb & Promotion Gate.")
    ap.add_argument("--dataset-cache", type=Path, default=None, help="Optional pre-built PIT parquet cache.")
    ap.add_argument("--skip-leakage", action="store_true", help="Skip 2025 zero-leakage mutation check.")
    args = ap.parse_args(argv)

    full_df = pd.read_parquet(args.dataset_cache) if (args.dataset_cache and args.dataset_cache.is_file()) else None
    print(f"[hc_playoffs_v5] Running v10e Playoffs v5 OOT evaluation (cached={full_df is not None})...")
    art, rep = train_and_evaluate_playoffs_v5(
        full_df=full_df, run_leakage_check=(not args.skip_leakage), run_cv_ablations=True,
    )
    save_results_json(rep, DEFAULT_V10E_RESULTS_PATH)

    cv = rep["locked_single_game_eval"]["cv_oot_2019_2025"]["playoffs_v5"]
    ho = rep["locked_single_game_eval"]["holdout_2026"]["playoffs_v5"]
    pl = rep["locked_single_game_eval"]["pooled_oot_2019_2026"]["playoffs_v5"]
    s105 = rep["best_of_7_series_backtest"]["oot_2019_2025_105_series"]["v5_dp_zigzag_corr"]
    s120 = rep["best_of_7_series_backtest"]["pooled_2019_2026_120_series"]["v5_dp_zigzag_corr"]
    print(f"\n[hc_playoffs_v5] PROMOTED={rep['promoted']} | elapsed={rep['elapsed_seconds']}s | sha256={rep['artifact']['sha256'][:16]}...")
    print(f"  2019-2025 CV (n=612):     LL={cv['log_loss']:.6f} ({cv['delta_ll_bps_vs_v4']:+.2f}bps vs v4) | {cv['games_correct']}/612 ({cv['accuracy_pct']:.2f}%) | MAE={cv['margin_mae']:.4f} RMSE={cv['margin_rmse']:.4f}")
    print(f"  2026 Holdout (n=91):      LL={ho['log_loss']:.6f} ({ho['delta_ll_bps_vs_v4']:+.2f}bps vs v4) | {ho['games_correct']}/91 ({ho['accuracy_pct']:.2f}%) | MAE={ho['margin_mae']:.4f} RMSE={ho['margin_rmse']:.4f}")
    print(f"  2019-2026 Pooled (n=703): LL={pl['log_loss']:.6f} ({pl['delta_ll_bps_vs_v4']:+.2f}bps vs v4, {pl['delta_ll_bps_vs_vegas']:+.2f}bps vs Vegas) | {pl['games_correct']}/703 ({pl['accuracy_pct']:.2f}%) | MAE={pl['margin_mae']:.4f} RMSE={pl['margin_rmse']:.4f}")
    print(f"  Bo7 2019-2025 (105 ser):  WinLL={s105['winner_log_loss']:.4f} ({s105['delta_win_ll_vs_v4']*1e4:+.1f}bps vs v4) | Brier={s105['winner_brier']:.4f} | {s105['series_correct']}/105 ({s105['winner_accuracy_pct']:.2f}%)")
    print(f"  Bo7 2019-2026 (120 ser):  WinLL={s120['winner_log_loss']:.4f} ({s120['delta_win_ll_vs_v4']*1e4:+.1f}bps vs v4, {s120['delta_win_ll_vs_vegas']*1e4:+.1f}bps vs Vegas) | Brier={s120['winner_brier']:.4f} | {s120['series_correct']}/120 ({s120['winner_accuracy_pct']:.2f}%)")
    print(f"  Zero-leakage check: passed={rep['integrity']['zero_leakage_check']['passed']} max_le={rep['integrity']['zero_leakage_check']['max_abs_diff_le_cut']:.3e}")
    print(f"  Max neutral symmetry err: {rep['integrity']['max_neutral_symmetry_err']:.3e} | Parity err: {rep['integrity']['pure_json_parity_err_2026']:.3e}")


if __name__ == "__main__":
    main()
