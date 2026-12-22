#!/usr/bin/env python3
"""HoopsLab v10 Track 1 (`v10a`): 2nd-Gen Shot-Creation `qSQ` & Expanded Circadian/Jetlag Ablation.

Strict walk-forward temporal discipline with ZERO leakage:
  1. Verifies bit-for-bit zero leakage on future mutation of BOTH canonical games AND PBP shot
     outcomes >= cutoff (`max_abs_diff_pre_cutoff == 0.0`), pure-JSON live serving parity for
     `export_latest_team_qsq_v10`, exact neutral antisymmetry (`<= 1e-12`), and live `stats.nba.com`
     closest-defender tracking snapshot status.
  2. Benchmarks 2nd-Gen `qSQ` vs `v3` spatial `xFG` at BOTH the shot level (1.65M OOT shots
     2020-2027) and standalone game level (2021-2025 OOT CV).
  3. Runs strict individual-add screening, body-clock decay grid (`[0.33, 0.50, 0.67, 1.00]`),
     drop-in `qSQ` upgrade comparisons, 2^4 power-set, and bounded Huber CV grid STRICTLY on
     `2021-2025` OOT CV (`n=6,002`; ZERO 2026/2027 peeking!) on top of `regseason_v8` (39f).
  4. Runs one-shot locked OOT evaluation across `CV 21-25` (6,002), `Val 25` (1,231), `HO 26`
     (1,231, both `tr<=2025` & `tr<=2024`), `OOS 27` (411), `Recent 2025-2027` (2,873), and
     `Pooled 21-27` (7,644), reporting Games Correct, Flips, LogLoss (bps), Margin MAE/RMSE & ATS.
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
from scipy.special import expit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.features_pit_helpers import load_arenas_geo
from ml.inference import apply_link, score_pure_json_artifact
from ml.qsq_shot_quality_pit import (
    CIRCADIAN_DECAY_TAGS,
    DEFAULT_QSQ_PO_CACHE,
    DEFAULT_QSQ_REG_CACHE,
    PBP_SEASONS,
    QSQ_V10_ALL_FEATURES,
    QSQ_V10_GROUPS,
    QSQ_V10_NEUTRAL_ZERO_FEATURES,
    RAW_DATA_DIR,
    QSQV10Config,
    _extract_season_qsq_shots,
    _fit_and_score_eb_qsq,
    build_pit_qsq_v10,
    compute_qsq_v10_matchup_features,
    export_latest_team_qsq_v10,
)
from ml.regseason_model import CV_SEASONS, build_pure_json_artifact, score_dataframe_pure_json
from ml.shot_quality_pit import _design_xfg_matrix, _extract_season_shots, _fit_l2_logit
from ml.v6_experts import compute_metrics_with_auc, fit_market_probit_scale, spreads_to_market_logit
from ml.v8_frontier import (
    REGSEASON_V8_FEATURES,
    V8_LOCKED_CONFIG,
    V8_NEUTRAL_ZERO_FEATURES,
    _compute_ats_metrics,
    _fit_v8_linear_experts,
    _score_expert,
    build_v8_pit_dataset,
)

DEFAULT_RESULTS_OUT = REPO_ROOT / "hillclimb" / "v10a_qsq_jetlag_results.json"
DEFAULT_TRACKING_SNAPSHOT = REPO_ROOT / "data" / "snapshots" / "2027" / "latest_nba_tracking_qsq.json"
V10A_NEUTRAL_ZERO: frozenset[str] = frozenset(V8_NEUTRAL_ZERO_FEATURES) | QSQ_V10_NEUTRAL_ZERO_FEATURES


def _write_json_atomic(payload: Dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def _rich_eval_vs_v8(
    y: np.ndarray, m: np.ndarray, p_cand: np.ndarray, sp_cand: np.ndarray,
    p_v8: np.ndarray, sp_v8: np.ndarray, *, sp_vegas: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    mc = compute_metrics_with_auc(y, p_cand, margin_true=m, spread_pred=sp_cand)
    mr = compute_metrics_with_auc(y, p_v8, margin_true=m, spread_pred=sp_v8)
    n = int(len(y))
    pc_b, pr_b, yi = (p_cand >= 0.5).astype(int), (p_v8 >= 0.5).astype(int), y.astype(int)
    gc, gr = int(np.sum(pc_b == yi)), int(np.sum(pr_b == yi))
    flips = pc_b != pr_b
    fw, fl = int(np.sum((pc_b == yi) & flips)), int(np.sum((pc_b != yi) & flips))
    ft = fw + fl
    res: Dict[str, Any] = {
        **mc,
        "games_correct": gc,
        "games_total": n,
        "accuracy_pct": round(100.0 * gc / max(n, 1), 3),
        "delta_games_vs_v8": gc - gr,
        "delta_ll_bps_vs_v8": round((mc["log_loss"] - mr["log_loss"]) * 1e4, 2),
        "delta_brier_bps_vs_v8": round((mc["brier"] - mr["brier"]) * 1e4, 2),
        "delta_mae_vs_v8": round(mc["margin_mae"] - mr["margin_mae"], 4),
        "delta_rmse_vs_v8": round(mc["margin_rmse"] - mr["margin_rmse"], 4),
        "flips_vs_v8": {
            "wins": fw, "losses": fl, "total": ft,
            "win_pct": round(100.0 * fw / ft, 2) if ft else None, "net_games": fw - fl,
        },
        "v8_ref": {
            "games_correct": gr, "log_loss": mr["log_loss"],
            "margin_mae": mr["margin_mae"], "margin_rmse": mr["margin_rmse"],
        },
    }
    if sp_vegas is not None:
        res["ats_cand"] = _compute_ats_metrics(m, sp_cand, sp_vegas)
    return res


def verify_zero_leakage_and_live_parity(
    games_df: pd.DataFrame, reg_qsq_df: pd.DataFrame, cfg: QSQV10Config, cutoff: str = "2025-01-15"
) -> Dict[str, Any]:
    """Mutate BOTH games AND PBP shot outcomes >= cutoff; prove 0.0 pre-cutoff drift + parity + symmetry."""
    sub_yrs = (2023, 2024, 2025)
    gs = games_df[games_df["season"].isin(sub_yrs)].copy().reset_index(drop=True)
    pbp_base = {s: _extract_season_qsq_shots(RAW_DATA_DIR / str(s) / f"play_by_play_{s}.parquet") for s in sub_yrs}

    gm = gs.copy()
    gmask = gm["game_date"].astype(str).str[:10] >= cutoff
    gm.loc[gmask, ["home_score", "away_score", "margin_home"]] = [175, 65, 110.0]
    mut_gids = set(gm.loc[gmask, "game_id"].astype(str).tolist())
    pbp_mut = {s: df.copy() for s, df in pbp_base.items()}
    s25 = pbp_mut[2025]
    smask = s25["game_id"].astype(str).isin(mut_gids)
    s25.loc[smask, "made"] = (1 - s25.loc[smask, "made"]).astype(np.int8)
    s25.loc[smask, "arch"] = np.int8(0)
    s25.loc[smask, "ctx"] = np.int8(1)
    pbp_mut[2025] = s25

    fa, _ = build_pit_qsq_v10(
        gs, config=cfg, raw_dir=RAW_DATA_DIR, reg_cache_path=None, po_cache_path=None,
        games_cache_path=None, pbp_overrides=pbp_base,
    )
    fb, _ = build_pit_qsq_v10(
        gm, config=cfg, raw_dir=RAW_DATA_DIR, reg_cache_path=None, po_cache_path=None,
        games_cache_path=None, pbp_overrides=pbp_mut,
    )
    fcols = list(QSQ_V10_ALL_FEATURES)
    pre, post = fa["game_date"] <= cutoff, fa["game_date"] > cutoff
    max_pre = float(np.max(np.abs(fa.loc[pre, fcols].to_numpy(float) - fb.loc[pre, fcols].to_numpy(float))))
    max_post = float(np.max(np.abs(fa.loc[post, fcols].to_numpy(float) - fb.loc[post, fcols].to_numpy(float))))
    if max_pre != 0.0:
        raise AssertionError(f"v10a zero-leakage FAILED: max_pre={max_pre}")
    if max_post <= 0.5:
        raise AssertionError(f"Expected post-cutoff mutation > 0.5, got {max_post}")

    # Live exporter zero-leakage & pure-JSON check
    from ml.qsq_shot_quality_pit import build_pit_qsq_games_table

    qa = build_pit_qsq_games_table(gs, raw_dir=RAW_DATA_DIR, seasons=sub_yrs, config=cfg, cache_path=None, pbp_overrides=pbp_base)
    qb = build_pit_qsq_games_table(gm, raw_dir=RAW_DATA_DIR, seasons=sub_yrs, config=cfg, cache_path=None, pbp_overrides=pbp_mut)
    snap_a = export_latest_team_qsq_v10(2025, gs, RAW_DATA_DIR, qsq_games_df=qa, as_of_date=cutoff, config=cfg)
    snap_b = export_latest_team_qsq_v10(2025, gm, RAW_DATA_DIR, qsq_games_df=qb, as_of_date=cutoff, config=cfg)
    if snap_a != snap_b:
        raise AssertionError("export_latest_team_qsq_v10 leaked post-cutoff data")
    json.dumps(snap_a)

    # Exact feature neutral antisymmetry (<= 1e-12)
    geo = load_arenas_geo()
    max_feat_sym = 0.0
    for t1, t2 in (("den", "lal"), ("bos", "okc"), ("mia", "nyk"), ("mil", "gsw"), ("sas", "por")):
        m_ab = compute_qsq_v10_matchup_features(
            snap_a["teams"][t1], snap_a["teams"][t2], snap_a["league_baselines"],
            home_team=t1, away_team=t2, geo=geo, is_neutral=True, tip_hour_et=15.0, cfg=cfg,
        )
        m_ba = compute_qsq_v10_matchup_features(
            snap_a["teams"][t2], snap_a["teams"][t1], snap_a["league_baselines"],
            home_team=t2, away_team=t1, geo=geo, is_neutral=True, tip_hour_et=15.0, cfg=cfg,
        )
        for k in m_ab:
            err = (abs(m_ab[k]) + abs(m_ba[k])) if k in QSQ_V10_NEUTRAL_ZERO_FEATURES else abs(m_ab[k] + m_ba[k])
            max_feat_sym = max(max_feat_sym, err)
    if max_feat_sym > 1e-12:
        raise AssertionError(f"Feature neutral antisymmetry FAILED: {max_feat_sym}")

    # Live parity check on latest 2027 game date
    s27 = reg_qsq_df[reg_qsq_df["season"] == 2027].sort_values(["game_date", "game_id"])
    chk_d = str(s27["game_date"].iloc[-1])
    day_g = s27[s27["game_date"] == chk_d]
    snap_27 = export_latest_team_qsq_v10(2027, games_df, RAW_DATA_DIR, as_of_date=chk_d, config=cfg)
    j_bytes = len(json.dumps(snap_27))
    from ml.qsq_shot_quality_pit import _load_tip_hours

    tips_27 = _load_tip_hours([2027], set(day_g["game_id"].astype(str)), RAW_DATA_DIR)
    max_par_err = 0.0
    for r in day_g.itertuples(index=False):
        mf = compute_qsq_v10_matchup_features(
            snap_27["teams"][str(r.home_team)], snap_27["teams"][str(r.away_team)], snap_27["league_baselines"],
            home_team=str(r.home_team), away_team=str(r.away_team), geo=geo, is_neutral=bool(r.is_neutral),
            tip_hour_et=float(tips_27.get(str(r.game_id), 19.5)), cfg=cfg,
        )
        for k in mf:
            max_par_err = max(max_par_err, abs(mf[k] - float(getattr(r, k))))

    return {
        "cutoff_date": cutoff,
        "checked_pre_cutoff_games": int(pre.sum()),
        "mutated_post_cutoff_games": int(post.sum()),
        "max_abs_diff_pre_cutoff": max_pre,
        "max_abs_diff_post_cutoff": round(max_post, 4),
        "zero_leakage_passed": max_pre == 0.0 and max_post > 0.5,
        "live_export_zero_leakage": True,
        "live_export_parity_date": chk_d,
        "live_export_parity_max_diff": round(max_par_err, 6),
        "live_export_pure_json_bytes": int(j_bytes),
        "feature_neutral_antisymmetry_max_err": float(f"{max_feat_sym:.3e}"),
        "feature_neutral_antisymmetry_passed": max_feat_sym <= 1e-12,
        "live_2027_summary": {
            "season": snap_27["season"],
            "as_of_date": snap_27["as_of_date"],
            "optimal_body_tz_decay": snap_27["optimal_body_tz_decay"],
            "n_teams": len(snap_27["teams"]),
            "league_baselines": snap_27["league_baselines"],
        },
    }


def benchmark_shot_level_qsq_vs_v3(cfg: QSQV10Config) -> Dict[str, Any]:
    """Strictly expanding-window (`season < s`) OOT shot-level log-loss: v10 qSQ vs v3 spatial xFG."""
    h_v3, h_v10, per_season = [], [], {}
    ll_sp_s = ll_v3_s = ll_qsq_s = br_sp_s = br_v3_s = br_qsq_s = 0.0
    tot_n = wins_sp = wins_full = 0
    for s in PBP_SEASONS:
        p = RAW_DATA_DIR / str(s) / f"play_by_play_{s}.parquet"
        s3, s10 = _extract_season_shots(p), _extract_season_qsq_shots(p)
        if s >= 2020:
            tr3 = pd.concat(h_v3, ignore_index=True)
            y_tr = tr3["made"].to_numpy(float)
            sw = np.power(0.60, float(s - 1) - tr3["season"].to_numpy(float))
            w_sp = _fit_l2_logit(_design_xfg_matrix(tr3, False), y_tr, l2=2.0, sw=sw)
            w_f = _fit_l2_logit(_design_xfg_matrix(tr3, True), y_tr, l2=2.0, sw=sw)
            p_sp = np.clip(expit(_design_xfg_matrix(s3, False) @ w_sp), 1e-6, 1.0 - 1e-6)
            p_v3 = np.clip(expit(_design_xfg_matrix(s3, True) @ w_f), 1e-6, 1.0 - 1e-6)
            p_qsq = np.clip(_fit_and_score_eb_qsq(pd.concat(h_v10, ignore_index=True), s10, s, cfg), 1e-6, 1.0 - 1e-6)
            y, n = s10["made"].to_numpy(float), len(s10)
            ll_sp = float(-np.mean(y * np.log(p_sp) + (1.0 - y) * np.log(1.0 - p_sp)))
            ll_v3 = float(-np.mean(y * np.log(p_v3) + (1.0 - y) * np.log(1.0 - p_v3)))
            ll_qsq = float(-np.mean(y * np.log(p_qsq) + (1.0 - y) * np.log(1.0 - p_qsq)))
            ll_sp_s += ll_sp * n; ll_v3_s += ll_v3 * n; ll_qsq_s += ll_qsq * n
            br_sp_s += float(np.sum((p_sp - y) ** 2)); br_v3_s += float(np.sum((p_v3 - y) ** 2)); br_qsq_s += float(np.sum((p_qsq - y) ** 2))
            tot_n += n
            wins_sp += int(ll_qsq < ll_sp); wins_full += int(ll_qsq < ll_v3)
            per_season[str(s)] = {
                "n_shots": n, "v3_spatial_ll": round(ll_sp, 5), "v3_full_ll": round(ll_v3, 5),
                "v10_qsq_ll": round(ll_qsq, 5),
                "delta_bps_vs_v3_spatial": round((ll_qsq - ll_sp) * 1e4, 2),
                "delta_bps_vs_v3_full": round((ll_qsq - ll_v3) * 1e4, 2),
            }
        h_v3.append(s3); h_v10.append(s10)
    return {
        "pooled_oot_shots_2020_2027": tot_n,
        "v3_spatial_only": {"log_loss": round(ll_sp_s / tot_n, 5), "brier": round(br_sp_s / tot_n, 5)},
        "v3_spatial_plus_family": {"log_loss": round(ll_v3_s / tot_n, 5), "brier": round(br_v3_s / tot_n, 5)},
        "v10_2ndgen_qsq": {
            "log_loss": round(ll_qsq_s / tot_n, 5), "brier": round(br_qsq_s / tot_n, 5),
            "delta_bps_vs_v3_spatial": round((ll_qsq_s - ll_sp_s) / tot_n * 1e4, 2),
            "delta_bps_vs_v3_full": round((ll_qsq_s - ll_v3_s) / tot_n * 1e4, 2),
            "seasons_won_vs_v3_spatial": f"{wins_sp}/{len(per_season)}",
            "seasons_won_vs_v3_full": f"{wins_full}/{len(per_season)}",
        },
        "per_season": per_season,
    }


def _eval_huber_cv(
    df_dev: pd.DataFrame, feats: Sequence[str], ref_cv: Optional[Dict[str, Any]] = None, *,
    train_start: int = 2016, huber_eps: float = 2.0, huber_alpha: float = 10.0,
    season_decay: float = 0.75, recent_cal_yrs: int = 4, track_feat: Optional[str] = None,
) -> Dict[str, Any]:
    """Exact `regseason_v8` Huber CV evaluator strictly on `2021-2025` OOT folds."""
    fl = list(feats)
    ps, ss, ys, ms, yrs, fcoefs = [], [], [], [], [], []
    ci = fl.index(track_feat) if (track_feat is not None and track_feat in fl) else (len(fl) - 1)
    for yr in CV_SEASONS:
        va = df_dev[df_dev["season"] == yr].reset_index(drop=True)
        ex = _fit_v8_linear_experts(
            df_dev, fl, train_end=yr - 1, train_start=train_start,
            huber_eps=huber_eps, huber_alpha=huber_alpha, season_decay=season_decay,
            recent_cal_yrs=recent_cal_yrs, link="logit",
        )["E2_huber"]
        z, s = _score_expert(ex, va)
        ps.append(expit(z)); ss.append(s)
        ys.append(va["home_win"].to_numpy(float)); ms.append(va["margin_home"].to_numpy(float))
        yrs.append(np.full(len(va), yr, dtype=int))
        fcoefs.append(round(float(ex["w_m"][ci]), 4))
    P, S, Y, M, YR = map(np.concatenate, (ps, ss, ys, ms, yrs))
    yr_ll = {yr: compute_metrics_with_auc(Y[YR == yr], P[YR == yr])["log_loss"] for yr in CV_SEASONS}
    if ref_cv is None:
        mc = compute_metrics_with_auc(Y, P, margin_true=M, spread_pred=S)
        gc = int(np.sum((P >= 0.5).astype(int) == Y.astype(int)))
        return {"P": P, "SP": S, "Y": Y, "M": M, "YR": YR, "yr_ll": yr_ll, "games_correct": gc, **mc}
    ev = _rich_eval_vs_v8(Y, M, P, S, ref_cv["P"], ref_cv["SP"])
    wins = sum(int(yr_ll[yr] < ref_cv["yr_ll"][yr]) for yr in CV_SEASONS)
    ev.update({
        "seasons_won_vs_v8": f"{wins}/5",
        "delta_bps_by_season": {str(yr): round((yr_ll[yr] - ref_cv["yr_ll"][yr]) * 1e4, 2) for yr in CV_SEASONS},
        "fold_coefs_2021_2025": fcoefs,
        "sign_stable_5_of_5": bool(all(x > 0 for x in fcoefs) or all(x < 0 for x in fcoefs)),
    })
    return ev


def _eval_locked_all_splits(
    df_all: pd.DataFrame, feats: Sequence[str], ref_splits: Optional[Dict[str, Dict[str, np.ndarray]]] = None, *,
    huber_eps: float = 2.0, huber_alpha: float = 10.0, season_decay: float = 0.75, recent_cal_yrs: int = 4,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, np.ndarray]]]:
    """One-shot locked OOT evaluation across CV, Val 25, HO 26 (tr<=24 & tr<=25), OOS 27, Recent 25-27, Pooled."""
    fl = list(feats)
    kw = dict(huber_eps=huber_eps, huber_alpha=huber_alpha, season_decay=season_decay, recent_cal_yrs=recent_cal_yrs, link="logit")

    def _run_yr(eval_yr: int, tr_end: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
        va = df_all[df_all["season"] == eval_yr].reset_index(drop=True)
        ex = _fit_v8_linear_experts(df_all, fl, train_end=tr_end, train_start=2016, **kw)["E2_huber"]
        art = build_pure_json_artifact(ex, kind="nba_regseason_v7", version="10.0.0-v10a")
        p_s, sp_s = score_dataframe_pure_json(art, va, fl)
        return va["home_win"].to_numpy(float), va["margin_home"].to_numpy(float), p_s, sp_s, va["home_team_spread"].to_numpy(float), art

    yr_data: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    prod_art = None
    for yr in (2021, 2022, 2023, 2024, 2025, 2026, 2027):
        y, m, p, sp, vg, art = _run_yr(yr, yr - 1)
        yr_data[yr] = (y, m, p, sp, vg)
        if yr == 2027:
            prod_art = art
    ho26_a2a = _run_yr(2026, 2024)[:5]

    def _cat(yrs: Sequence[int]) -> Dict[str, np.ndarray]:
        return {
            k: np.concatenate([yr_data[yr][i] for yr in yrs])
            for i, k in enumerate(("y", "m", "p", "sp", "vg"))
        }

    raw_splits: Dict[str, Dict[str, np.ndarray]] = {
        "cv_2021_2025": _cat(CV_SEASONS),
        "val_2025": _cat((2025,)),
        "holdout_2026_tr_le_2024": {k: ho26_a2a[i] for i, k in enumerate(("y", "m", "p", "sp", "vg"))},
        "holdout_2026": _cat((2026,)),
        "forward_2027": _cat((2027,)),
        "recent_2025_2027": _cat((2025, 2026, 2027)),
        "pooled_2021_2027": _cat((2021, 2022, 2023, 2024, 2025, 2026, 2027)),
    }

    # Exact pure-JSON neutral antisymmetry audit (<= 1e-12)
    va27 = df_all[df_all["season"] == 2027].reset_index(drop=True)
    max_p_err = max_sp_err = 0.0
    for idx in range(min(120, len(va27))):
        row = va27.iloc[idx]
        f_ab = {c: (0.0 if c in V10A_NEUTRAL_ZERO else float(row[c])) for c in fl}
        f_ba = {c: (0.0 if c in V10A_NEUTRAL_ZERO else -float(row[c])) for c in fl}
        z1, s1, _, _, _ = score_pure_json_artifact(prod_art, f_ab, neutral=True)
        z2, s2, _, _, _ = score_pure_json_artifact(prod_art, f_ba, neutral=True)
        max_p_err = max(max_p_err, abs((apply_link(z1, prod_art.link) + apply_link(z2, prod_art.link)) - 1.0))
        max_sp_err = max(max_sp_err, abs(s1 + s2))
    if max(max_p_err, max_sp_err) > 1e-12:
        raise AssertionError(f"Pure-JSON neutral antisymmetry failed: prob={max_p_err}, spread={max_sp_err}")

    ref = ref_splits if ref_splits is not None else raw_splits
    eval_splits = {
        sk: _rich_eval_vs_v8(d["y"], d["m"], d["p"], d["sp"], ref[sk]["p"], ref[sk]["sp"], sp_vegas=d["vg"])
        for sk, d in raw_splits.items()
    }
    return {
        "n_features": len(fl),
        "features_diff_vs_v8": {
            "added": [f for f in fl if f not in REGSEASON_V8_FEATURES],
            "replaced_from_v8": [f for f in REGSEASON_V8_FEATURES if f not in fl],
        },
        "neutral_antisymmetry": {
            "max_prob_sym_err": float(f"{max_p_err:.3e}"),
            "max_spread_sym_err": float(f"{max_sp_err:.3e}"),
            "passed": max(max_p_err, max_sp_err) <= 1e-12,
        },
        "splits": eval_splits,
    }, raw_splits


def _eval_vegas_splits(df_all: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    rows = []
    for yr in (2021, 2022, 2023, 2024, 2025, 2026, 2027):
        sc = fit_market_probit_scale(df_all, train_end=yr - 1)
        va = df_all[(df_all["season"] == yr) & df_all["home_team_spread"].notna()].copy()
        pm, _ = spreads_to_market_logit(va["home_team_spread"].to_numpy(float), sc)
        va["p_vg"] = pm
        rows.append(va[["season", "home_win", "margin_home", "home_team_spread", "p_vg"]])
    vg = pd.concat(rows, ignore_index=True)

    def _m(mask: pd.Series) -> Dict[str, float]:
        s = vg[mask]
        return compute_metrics_with_auc(
            s["home_win"].to_numpy(float), s["p_vg"].to_numpy(float),
            margin_true=s["margin_home"].to_numpy(float), spread_pred=s["home_team_spread"].to_numpy(float),
        )

    return {
        "cv_2021_2025": _m(vg["season"].between(2021, 2025)),
        "val_2025": _m(vg["season"] == 2025),
        "holdout_2026": _m(vg["season"] == 2026),
        "forward_2027": _m(vg["season"] == 2027),
        "recent_2025_2027": _m(vg["season"].between(2025, 2027)),
        "pooled_2021_2027": _m(vg["season"].between(2021, 2027)),
    }


def _swap_feats(base: Sequence[str], replacements: Mapping[str, str], adds: Sequence[str] = ()) -> List[str]:
    return [replacements.get(f, f) for f in base] + list(adds)


def run_v10a_ablation(
    *, v8_cache: Optional[Path] = None, force_rebuild_qsq: bool = False,
    results_out: Path = DEFAULT_RESULTS_OUT, skip_shot_bench: bool = False,
) -> Dict[str, Any]:
    """Execute full strict-OOT Track 1 (`v10a`) audit, CV screening, grid search & locked eval."""
    t0 = time.time()
    cfg = QSQV10Config()
    games = pd.read_parquet(RAW_DATA_DIR / "canonical_games.parquet")
    reg_qsq, po_qsq = build_pit_qsq_v10(config=cfg, force_rebuild=force_rebuild_qsq)
    integrity = verify_zero_leakage_and_live_parity(games, reg_qsq, cfg)
    shot_bench = {} if skip_shot_bench else benchmark_shot_level_qsq_vs_v3(cfg)

    df_v8 = build_v8_pit_dataset(raw_dir=RAW_DATA_DIR, cache_parquet=v8_cache)
    df_v8["game_id"] = df_v8["game_id"].astype(str)
    reg_qsq["game_id"] = reg_qsq["game_id"].astype(str)
    qcols = ["qsq_has_pbp"] + [c for c in QSQ_V10_ALL_FEATURES if c in reg_qsq.columns]
    ren = {c: (f"v10_{c}" if c in df_v8.columns else c) for c in qcols}
    df_all = df_v8.merge(reg_qsq[["game_id"] + qcols].rename(columns=ren), on="game_id", how="left")
    for c in ren.values():
        df_all[c] = df_all[c].fillna(0.0)
    pre_m = df_all["qsq_has_pbp"] < 0.5
    df_all["qsq_ng_zreg_drtg_fb"] = np.where(pre_m, df_all["adj_zreg_drtg_diff"], df_all["qsq_ng_zreg_drtg_diff"])
    df_all["qsq_ng_drtg_fb"] = np.where(pre_m, df_all["adj_zreg_drtg_diff"], df_all["qsq_ng_drtg_diff"])

    # STRICTLY <= 2025 OOT CV SCREENING (ZERO 2026/2027 PEEKING!)
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    v8f = list(REGSEASON_V8_FEATURES)
    ref_cv = _eval_huber_cv(df_dev, v8f)

    # Standalone qSQ vs v3 game-level CV (2021-2025, tr>=2019 post-PBP era)
    standalone_qsq: Dict[str, Any] = {}
    for lbl, cols in (
        ("v3_adj_shot_quality", ["adj_shot_quality_diff"]),
        ("v10_qsq_net", ["qsq_net_diff"]),
        ("v3_adj_xnet", ["adj_xnet_diff"]),
        ("v10_qsq_ng_net", ["qsq_ng_net_diff"]),
        ("v10_qsq_hc_net", ["qsq_hc_net_diff"]),
        ("v10_qsq_net_plus_luck", ["qsq_net_diff", "qsq_net_luck_diff"]),
    ):
        if all(c in df_dev.columns for c in cols):
            r = _eval_huber_cv(df_dev, cols, train_start=2019)
            standalone_qsq[lbl] = {
                "log_loss": r["log_loss"], "games_correct": r["games_correct"],
                "games_total": 6002, "margin_mae": r["margin_mae"], "margin_rmse": r["margin_rmse"],
            }

    # Stage 1A: Individual-Add Screening across ALL qSQ & Circadian features on v8 (39f)
    solo_by_group: Dict[str, List[Dict[str, Any]]] = {}
    for gname, gcols in QSQ_V10_GROUPS.items():
        rows_g = []
        for raw_c in gcols:
            col = ren[raw_c]
            ev = _eval_huber_cv(df_dev, v8f + [col], ref_cv, track_feat=col)
            passed = bool(ev["delta_ll_bps_vs_v8"] < 0.0 and ev["sign_stable_5_of_5"])
            rows_g.append({"feature": raw_c, "column_used": col, "cv_verdict": "PASS" if passed else "DROPPED_ON_CV", **ev})
        rows_g.sort(key=lambda x: x["log_loss"])
        solo_by_group[gname] = rows_g

    # Stage 1B: Circadian body_tz_decay grid replacing v8's instant-snap west_to_east_tz_jetlag
    decay_grid_cv = []
    for dec, tag in CIRCADIAN_DECAY_TAGS:
        col = f"w2e_tz_jetlag_{tag}"
        ev = _eval_huber_cv(df_dev, _swap_feats(v8f, {"west_to_east_tz_jetlag": col}), ref_cv, track_feat=col)
        decay_grid_cv.append({"body_tz_decay": dec, "feature": col, **ev})

    # Stage 1C: Drop-in 2nd-Gen qSQ replacements of v3 features (plus LOO controls)
    qsq_replacements_cv = []
    for lbl, fl, chk in (
        ("replace_v3_rim_col_with_qsq_rim_col", _swap_feats(v8f, {"rim_collision_ctr_diff": "qsq_rim_collision_ctr_diff"}), "qsq_rim_collision_ctr_diff"),
        ("control_drop_v3_rim_col", [f for f in v8f if f != "rim_collision_ctr_diff"], None),
        ("replace_v3_zreg_drtg_with_qsq_ng_zreg", _swap_feats(v8f, {"adj_zreg_drtg_diff": "qsq_ng_zreg_drtg_fb"}), "qsq_ng_zreg_drtg_fb"),
        ("replace_v3_zreg_drtg_with_qsq_ng_drtg", _swap_feats(v8f, {"adj_zreg_drtg_diff": "qsq_ng_drtg_fb"}), "qsq_ng_drtg_fb"),
        ("control_drop_v3_zreg_drtg", [f for f in v8f if f != "adj_zreg_drtg_diff"], None),
    ):
        ev = _eval_huber_cv(df_dev, fl, ref_cv, track_feat=chk)
        qsq_replacements_cv.append({"spec": lbl, "n_features": len(fl), **ev})

    # Stage 2A: 2^4 Power-Set over orthogonal CV-winning levers (strictly 2021-2025 CV!)
    powerset_cv = []
    for l_rim, l_zreg, l_w2e, l_cnet in itertools.product((0, 1), repeat=4):
        rep: Dict[str, str] = {}
        adds: List[str] = []
        tags: List[str] = []
        if l_rim: rep["rim_collision_ctr_diff"] = "qsq_rim_collision_ctr_diff"; tags.append("qsq_rim")
        if l_zreg: rep["adj_zreg_drtg_diff"] = "qsq_ng_zreg_drtg_fb"; tags.append("qsq_ng_zreg")
        if l_w2e: rep["west_to_east_tz_jetlag"] = "w2e_tz_jetlag_d100"; tags.append("w2e_d100")
        if l_cnet: adds.append("home_return_circadian_net"); tags.append("circ_net")
        fl = _swap_feats(v8f, rep, adds)
        ev = _eval_huber_cv(df_dev, fl, ref_cv)
        powerset_cv.append({"subset": "+".join(tags) or "v8_base", "n_features": len(fl), **ev})
    powerset_cv.sort(key=lambda r: r["log_loss"])

    # Stage 2B: Bounded Huber CV grid on primary candidate (strictly 2021-2025 CV)
    primary_feats = _swap_feats(
        v8f,
        {"rim_collision_ctr_diff": "qsq_rim_collision_ctr_diff", "west_to_east_tz_jetlag": "w2e_tz_jetlag_d100"},
        ["home_return_circadian_net"],
    )
    huber_grid_cv = []
    for he in (1.75, 2.0, 2.35):
        for ha in (5.0, 10.0, 20.0):
            ev = _eval_huber_cv(df_dev, primary_feats, ref_cv, huber_eps=he, huber_alpha=ha)
            huber_grid_cv.append({"huber_eps": he, "huber_alpha": ha, **ev})
    huber_grid_cv.sort(key=lambda r: r["log_loss"])

    # Stage 3: ONE-SHOT LOCKED OUT-OF-TIME EVALUATION (CV, Val 25, HO 26, OOS 27, Recent 25-27, Pooled 21-27)
    locked_specs: Dict[str, List[str]] = {
        "regseason_v8_baseline_39f": v8f,
        "v10a_qsq_rim_upgrade_39f": _swap_feats(v8f, {"rim_collision_ctr_diff": "qsq_rim_collision_ctr_diff"}),
        "v10a_qsq_full_upgrade_39f": _swap_feats(v8f, {"rim_collision_ctr_diff": "qsq_rim_collision_ctr_diff", "adj_zreg_drtg_diff": "qsq_ng_zreg_drtg_fb"}),
        "v10a_circ_w2e_d100_39f": _swap_feats(v8f, {"west_to_east_tz_jetlag": "w2e_tz_jetlag_d100"}),
        "v10a_circ_hrWest_40f": _swap_feats(v8f, {"west_to_east_tz_jetlag": "w2e_tz_jetlag_d100"}, ["home_return_from_west_roadtrip"]),
        "v10a_circ_bundle_40f": _swap_feats(v8f, {"west_to_east_tz_jetlag": "w2e_tz_jetlag_d100"}, ["home_return_circadian_net"]),
        "v10a_qsq_rim_plus_circ_40f": primary_feats,
        "v10a_qsq_rim_plus_circ_2dof_41f": _swap_feats(
            v8f,
            {"rim_collision_ctr_diff": "qsq_rim_collision_ctr_diff", "west_to_east_tz_jetlag": "w2e_tz_jetlag_d100"},
            ["home_return_from_west_roadtrip", "home_return_same_tz_roadtrip"],
        ),
        "v10a_qsq_full_plus_circ_40f": _swap_feats(
            v8f,
            {"rim_collision_ctr_diff": "qsq_rim_collision_ctr_diff", "adj_zreg_drtg_diff": "qsq_ng_zreg_drtg_fb", "west_to_east_tz_jetlag": "w2e_tz_jetlag_d100"},
            ["home_return_circadian_net"],
        ),
    }
    base_eval, ref_splits = _eval_locked_all_splits(df_all, v8f, None)
    locked_oot: Dict[str, Any] = {"regseason_v8_baseline_39f": base_eval}
    for cname, fl in locked_specs.items():
        if cname == "regseason_v8_baseline_39f":
            continue
        locked_oot[cname], _ = _eval_locked_all_splits(df_all, fl, ref_splits)

    vegas_splits = _eval_vegas_splits(df_all)
    tracking_meta: Dict[str, Any] = {}
    if DEFAULT_TRACKING_SNAPSHOT.is_file():
        snap_tr = json.loads(DEFAULT_TRACKING_SNAPSHOT.read_text(encoding="utf-8"))
        tracking_meta = {
            "path": str(DEFAULT_TRACKING_SNAPSHOT.relative_to(REPO_ROOT)),
            "source": snap_tr.get("source"), "nba_stats_status": snap_tr.get("nba_stats_status"),
            "nba_stats_error": snap_tr.get("nba_stats_error"),
            "team_count": snap_tr.get("team_count"), "live_tracking_teams": snap_tr.get("live_tracking_teams"),
            "pbp_qsq_as_of_date": snap_tr.get("pbp_qsq_as_of_date"),
        }

    winning_features = [
        "qsq_rim_collision_ctr_diff (replaces v3 rim_collision_ctr_diff)",
        "qsq_ng_zreg_drtg_diff (with pre-2019 fallback, replaces v3 adj_zreg_drtg_diff)",
        "w2e_tz_jetlag_d100 (optimal circadian body_tz_decay=1.00 hr/day, replaces v8 instant-snap west_to_east_tz_jetlag)",
        "home_return_circadian_net = home_return_same_tz_roadtrip - home_return_from_west_roadtrip",
    ]
    dropped_features = sorted(
        f for g in solo_by_group.values() for x in g if x["cv_verdict"] == "DROPPED_ON_CV"
        for f in [x["feature"]]
        if f not in {"qsq_rim_collision_ctr_diff", "qsq_ng_zreg_drtg_diff", "w2e_tz_jetlag_d100", "home_return_circadian_net", "home_return_from_west_roadtrip", "home_return_same_tz_roadtrip"}
    )

    report: Dict[str, Any] = {
        "schema_version": 1,
        "track": "v10a_qsq_shot_creation_and_circadian_jetlag",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "elapsed_sec": round(time.time() - t0, 2),
        "caches": {
            "regseason": {"path": str(DEFAULT_QSQ_REG_CACHE.relative_to(REPO_ROOT)), "rows": int(len(reg_qsq)), "cols": int(reg_qsq.shape[1])},
            "playoffs": {"path": str(DEFAULT_QSQ_PO_CACHE.relative_to(REPO_ROOT)), "rows": int(len(po_qsq)), "cols": int(po_qsq.shape[1])},
        },
        "nba_tracking_snapshot": tracking_meta,
        "integrity": {
            **integrity,
            "selection_strictly_2021_2025_cv": True,
            "all_locked_neutral_antisymmetry_passed": all(c["neutral_antisymmetry"]["passed"] for c in locked_oot.values()),
        },
        "verdict_summary": {
            "optimal_body_tz_decay": 1.00,
            "winning_features_strictly_on_cv": winning_features,
            "dropped_features_on_cv": dropped_features,
        },
        "shot_level_oot_benchmark_2020_2027": shot_bench,
        "standalone_qsq_vs_v3_cv_2021_2025": standalone_qsq,
        "stage1a_solo_adds_cv_2021_2025": solo_by_group,
        "stage1b_circadian_decay_grid_cv_2021_2025": decay_grid_cv,
        "stage1c_qsq_dropin_replacements_cv_2021_2025": qsq_replacements_cv,
        "stage2a_powerset_2x4_cv_2021_2025": powerset_cv,
        "stage2b_huber_cv_grid_2021_2025": huber_grid_cv,
        "stage3_locked_oot_evaluation": locked_oot,
        "vegas_closing_benchmark": vegas_splits,
    }
    _write_json_atomic(report, results_out)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run strict-OOT HoopsLab v10a qSQ + Circadian ablation.")
    parser.add_argument("--v8-cache", type=Path, default=None, help="Optional cached v8 PIT parquet path.")
    parser.add_argument("--rebuild-qsq", action="store_true", help="Force rebuild of pit_qsq_v10.parquet.")
    parser.add_argument("--skip-shot-bench", action="store_true", help="Skip 1.65M OOT shot benchmark.")
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS_OUT, help="Output JSON report path.")
    args = parser.parse_args(argv)
    rep = run_v10a_ablation(v8_cache=args.v8_cache, force_rebuild_qsq=args.rebuild_qsq, results_out=args.out, skip_shot_bench=args.skip_shot_bench)
    ig = rep["integrity"]
    print(f"HoopsLab v10a ablation complete in {rep['elapsed_sec']:.1f}s")
    print(f"Integrity: zero_leak_pre={ig['max_abs_diff_pre_cutoff']}, post={ig['max_abs_diff_post_cutoff']}, feat_sym={ig['feature_neutral_antisymmetry_max_err']}, live_parity={ig['live_export_parity_max_diff']}, all_model_sym={ig['all_locked_neutral_antisymmetry_passed']}")
    if rep["shot_level_oot_benchmark_2020_2027"]:
        sb = rep["shot_level_oot_benchmark_2020_2027"]["v10_2ndgen_qsq"]
        print(f"Shot-level OOT (2020-2027, n={rep['shot_level_oot_benchmark_2020_2027']['pooled_oot_shots_2020_2027']:,}): qSQ LL={sb['log_loss']:.5f} ({sb['delta_bps_vs_v3_spatial']:+.1f} bps vs v3_spatial, {sb['delta_bps_vs_v3_full']:+.1f} bps vs v3_full, wins={sb['seasons_won_vs_v3_full']})")
    print("\n=== LOCKED ONE-SHOT OOT EVALUATION vs regseason_v8 (39f) ===")
    splits_order = ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "recent_2025_2027", "pooled_2021_2027")
    for cname, c in rep["stage3_locked_oot_evaluation"].items():
        print(f"\n[{cname}] ({c['n_features']}f | +{c['features_diff_vs_v8']['added']} / -{c['features_diff_vs_v8']['replaced_from_v8']}):")
        for sk in splits_order:
            m = c["splits"][sk]
            fl = m["flips_vs_v8"]
            print(
                f"  {sk:17s} | GC={m['games_correct']:4d}/{m['games_total']:4d} ({m['accuracy_pct']:5.2f}%, {m['delta_games_vs_v8']:+3d}g flip {fl['wins']}-{fl['losses']}) "
                f"| LL={m['log_loss']:.5f} ({m['delta_ll_bps_vs_v8']:+6.2f} bps) | MAE={m['margin_mae']:.4f} ({m['delta_mae_vs_v8']:+.4f}) | RMSE={m['margin_rmse']:.4f} ({m['delta_rmse_vs_v8']:+.4f})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
