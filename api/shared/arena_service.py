"""HoopsLab Model Arena service — ladders, Layer-1 families, 80%+ Decision Tiers & ESPN BPI."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from api.shared.storage import LocalStorageService, get_storage

logger = logging.getLogger(__name__)


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception as exc:
        logger.debug("Skipping unreadable JSON %s: %s", path.name, exc)
        return {}


def _opt_round(val: Any, digits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        return round(float(val), digits)
    except (TypeError, ValueError):
        return None


def _opt_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return None


def _weighted_pooled(
    splits: List[Optional[Dict[str, Any]]],
) -> Tuple[Optional[float], Optional[float]]:
    """Compute exact game-weighted pooled (log_loss, accuracy_pct) across disjoint splits."""
    tot_n = 0.0
    sum_ll = 0.0
    sum_acc = 0.0
    has_acc = True
    for sp in splits:
        if not isinstance(sp, dict) or sp.get("log_loss") is None:
            return None, None
        n = float(sp.get("n_games") or 0.0)
        if n <= 0.0:
            return None, None
        tot_n += n
        sum_ll += n * float(sp["log_loss"])
        if sp.get("accuracy_pct") is not None:
            sum_acc += n * float(sp["accuracy_pct"])
        elif sp.get("accuracy") is not None:
            sum_acc += n * float(sp["accuracy"]) * 100.0
        else:
            has_acc = False
    if tot_n <= 0.0:
        return None, None
    return round(sum_ll / tot_n, 4), (round(sum_acc / tot_n, 2) if has_acc else None)


def _available_versions(storage: LocalStorageService) -> Dict[str, List[Dict[str, Any]]]:
    rs_specs = [
        ("v6", "v6 Frontier (32f)", "regseason_v6.json", True, "32f Ridge+Huber Simplex (xEFG + Stint-RAPM + Role Inj + NatTV)"),
        ("v6_market", "v6 Market Hybrid", "regseason_v6_market.json", False, "GP-gated convex logit blend of v6 + live Kalshi market"),
        ("v5", "v5 Role Inj (23f)", "regseason_v5.json", False, "Role-aware injury & B2B fatigue model"),
        ("v4", "v4 Stint RAPM (23f)", "regseason_v4.json", False, "5v5 Stint-RAPM & roster continuity model"),
        ("v3", "v3 Shot Qual (19f)", "regseason_v3.json", False, "9-zone spatial xEFG & shot collision model"),
        ("v2", "v2 PIT Base (17f)", "regseason_v2.json", False, "Phase 4 point-in-time Ridge+PAR baseline"),
        ("v1", "v1 Legacy (12f)", "regseason_v1.json", False, "Initial Phase 1 pure-JSON baseline"),
    ]
    po_specs = [
        ("playoffs_v3", "Playoffs v3 (21f)", "playoffs_v3.json", True, "Bayesian Transfer + Shot-Quality + Stint Top-7 + Halfcourt"),
        ("playoffs_v2", "Playoffs v2 (13f)", "playoffs_v2.json", False, "Bayesian Transfer + Top-2 PAR + Zigzag DP"),
        ("playoffs_v1", "Playoffs v1 (14f)", "playoffs_v1.json", False, "Initial playoff win-probability baseline"),
    ]
    live_specs = [
        ("live_48m_v3", "Live 48m v3 (14p)", "live_48m_v3.json", True, "PowOU + Live 5-Man BPM + Spatial xEFG + 4m Clutch Run"),
        ("live_48m_v2", "Live 48m v2 (11p)", "live_48m_v2.json", False, "Power-Law OU + Possession & Foul Telemetry"),
        ("live_48m_v1", "Live 48m v1 (9f)", "live_48m_v1.json", False, "Initial Brownian + 3PT Regression baseline"),
    ]

    def _filter(specs):
        out = []
        for vid, label, fname, is_def, desc in specs:
            if (storage.models_dir / fname).is_file():
                out.append({"id": vid, "label": label, "is_default": is_def, "description": desc})
        if out and not any(o["is_default"] for o in out):
            out[0]["is_default"] = True
        return out

    return {
        "regseason": _filter(rs_specs),
        "playoffs": _filter(po_specs),
        "live_48m": _filter(live_specs),
    }


def _active_champions(storage: LocalStorageService) -> Dict[str, str]:
    rs = storage.load_model_artifact("regseason")
    rs_mkt = storage.load_model_artifact("regseason", version="v6_market")
    po = storage.load_model_artifact("playoffs")
    lv = storage.load_model_artifact("live_48m")
    return {
        "regseason": (rs.kind.replace("nba_", "") if rs else "regseason_v6"),
        "regseason_market": (rs_mkt.kind.replace("nba_", "") if rs_mkt else "regseason_v6_market"),
        "playoffs": (po.kind.replace("nba_", "") if po else "playoffs_v3"),
        "live_48m": (lv.kind.replace("nba_", "") if lv else "live_48m_v3"),
    }


def _build_regseason_ladder(
    models_dir: Path, ks: Dict[str, Any]
) -> List[Dict[str, Any]]:
    splits = ks.get("locked_model_splits") or {}
    v6_metrics = _read_json(models_dir / "regseason_v6.json").get("metrics") or {}
    v1_cv_ll = float((v6_metrics.get("regseason_v1_baseline") or {}).get("cv_2021_2025_log_loss") or 0.620061)

    def _from_artifact(key: str, label: str, fname: str, ks_key: Optional[str] = None) -> Dict[str, Any]:
        m = _read_json(models_dir / fname).get("metrics") or {}
        cv = (splits.get("cv_2021_2025") or {}).get(ks_key) if ks_key else None
        cv = cv or m.get("cv_2021_2025") or {}
        val25 = (splits.get("val_2025") or {}).get(ks_key) if ks_key else None
        val25 = val25 or m.get("val_2025") or {}
        ho26 = (splits.get("holdout_2026") or {}).get(ks_key) if ks_key else None
        ho26 = ho26 or m.get("holdout_2026") or {}
        oos27 = (splits.get("forward_2027") or {}).get(ks_key) if ks_key else None
        oos27 = oos27 or m.get("forward_2027") or {}
        pooled = (splits.get("pooled_2021_2027") or {}).get(ks_key) if ks_key else None
        pooled = pooled or m.get("pooled_2021_2027") or {}

        cv_ll = _opt_round(cv.get("log_loss"), 4)
        if key == "v1" and cv_ll is None:
            cv_ll = round(v1_cv_ll, 4)
        pooled_ll = _opt_round(pooled.get("log_loss"), 4)
        pooled_acc = _opt_round(pooled.get("accuracy_pct"), 2)
        if pooled_ll is None:
            cv_for_pool = cv if cv.get("log_loss") is not None else (
                {"n_games": 6002, "log_loss": v1_cv_ll} if key == "v1" else None
            )
            pooled_ll, p_acc = _weighted_pooled([cv_for_pool, ho26, oos27])
            if pooled_acc is None:
                pooled_acc = p_acc

        delta_v1 = None if key == "v1" else (_opt_round(cv_ll - v1_cv_ll, 4) if cv_ll is not None else None)
        return {
            "key": key,
            "label": label,
            "is_benchmark": False,
            "cv_ll": cv_ll,
            "cv_acc": _opt_round(cv.get("accuracy_pct"), 2),
            "cv_auc": _opt_round(cv.get("roc_auc"), 4),
            "val25_ll": _opt_round(val25.get("log_loss"), 4),
            "ho26_ll": _opt_round(ho26.get("log_loss"), 4),
            "ho26_acc": _opt_round(ho26.get("accuracy_pct"), 2),
            "oos27_ll": _opt_round(oos27.get("log_loss"), 4),
            "oos27_acc": _opt_round(oos27.get("accuracy_pct"), 2),
            "pooled_ll": pooled_ll,
            "pooled_acc": pooled_acc,
            "delta_vs_v1": delta_v1,
        }

    def _from_bench(key: str, label: str, ks_key: str) -> Dict[str, Any]:
        cv = (splits.get("cv_2021_2025") or {}).get(ks_key) or {}
        val25 = (splits.get("val_2025") or {}).get(ks_key) or {}
        ho26 = (splits.get("holdout_2026") or {}).get(ks_key) or {}
        oos27 = (splits.get("forward_2027") or {}).get(ks_key) or {}
        pooled = (splits.get("pooled_2021_2027") or {}).get(ks_key) or {}
        cv_ll = _opt_round(cv.get("log_loss"), 4)
        pooled_ll = _opt_round(pooled.get("log_loss"), 4)
        pooled_acc = _opt_round(pooled.get("accuracy_pct"), 2)
        if pooled_ll is None:
            pooled_ll, p_acc = _weighted_pooled([cv, ho26, oos27])
            if pooled_acc is None:
                pooled_acc = p_acc
        return {
            "key": key,
            "label": label,
            "is_benchmark": True,
            "cv_ll": cv_ll,
            "cv_acc": _opt_round(cv.get("accuracy_pct"), 2),
            "cv_auc": _opt_round(cv.get("roc_auc"), 4),
            "val25_ll": _opt_round(val25.get("log_loss"), 4),
            "ho26_ll": _opt_round(ho26.get("log_loss"), 4),
            "ho26_acc": _opt_round(ho26.get("accuracy_pct"), 2),
            "oos27_ll": _opt_round(oos27.get("log_loss"), 4),
            "oos27_acc": _opt_round(oos27.get("accuracy_pct"), 2),
            "pooled_ll": pooled_ll,
            "pooled_acc": pooled_acc,
            "delta_vs_v1": _opt_round(cv_ll - v1_cv_ll, 4) if cv_ll is not None else None,
        }

    return [
        _from_artifact("v6_market", "HoopsLab v6 Market Hybrid", "regseason_v6_market.json", "regseason_v6_market"),
        _from_artifact("v6", "HoopsLab v6 Frontier (32f, Zero Odds)", "regseason_v6.json", "regseason_v6"),
        _from_artifact("v5", "HoopsLab v5 Role-Aware Injury (23f)", "regseason_v5.json"),
        _from_artifact("v4", "HoopsLab v4 5v5 Stint-RAPM (23f)", "regseason_v4.json"),
        _from_artifact("v3", "HoopsLab v3 Spatial xEFG (19f)", "regseason_v3.json"),
        _from_artifact("v2", "HoopsLab v2 PIT Ridge+PAR (17f)", "regseason_v2.json", "regseason_v2"),
        _from_artifact("v1", "HoopsLab v1 Legacy Baseline (12f)", "regseason_v1.json"),
        _from_bench("vegas_closing", "Vegas Closing Line (Benchmark)", "vegas_closing"),
        _from_bench("net_rtg", "Adj Net Rating Baseline", "net_rtg_baseline"),
        _from_bench("elo", "Margin-Adjusted Elo Baseline", "elo_baseline"),
    ]


def _build_layer1_families(ks: Dict[str, Any]) -> List[Dict[str, Any]]:
    splits = ks.get("locked_model_splits") or {}
    specs = [
        ("E1_ridge", "E1 · Ridge Margin (α=200)", "E1_ridge"),
        ("E2_huber", "E2 · Huber Robust Margin (ε=2.0)", "E2_huber"),
        ("E3_logreg", "E3 · L2 Logistic Regression", "E3_logreg"),
        ("E4_lgbm", "E4 · Shallow LightGBM", "E4_lgbm"),
        ("E5_xgb", "E5 · Shallow XGBoost", "E5_xgb"),
        ("E6_mlp", "E6 · Antisymmetric MLP", "E6_mlp"),
        ("E6b_et", "E6b · Shallow ExtraTrees", "E6b_et"),
        ("L2_simplex", "L2 · 6-Family Convex Simplex", "L2_simplex_E1_E6"),
    ]
    rows: List[Dict[str, Any]] = []
    for out_key, label, src_key in specs:
        cv = (splits.get("cv_2021_2025") or {}).get(src_key) or {}
        val25 = (splits.get("val_2025") or {}).get(src_key) or {}
        ho26 = (splits.get("holdout_2026") or {}).get(src_key) or {}
        oos27 = (splits.get("forward_2027") or {}).get(src_key) or {}
        pooled = (splits.get("pooled_2021_2027") or {}).get(src_key) or {}
        if not cv and not ho26:
            continue
        rows.append(
            {
                "key": out_key,
                "label": label,
                "cv_ll": _opt_round(cv.get("log_loss"), 4),
                "cv_acc": _opt_round(cv.get("accuracy_pct"), 2),
                "cv_auc": _opt_round(cv.get("roc_auc"), 4),
                "val25_ll": _opt_round(val25.get("log_loss"), 4),
                "ho26_ll": _opt_round(ho26.get("log_loss"), 4),
                "ho26_acc": _opt_round(ho26.get("accuracy_pct"), 2),
                "oos27_ll": _opt_round(oos27.get("log_loss"), 4),
                "oos27_acc": _opt_round(oos27.get("accuracy_pct"), 2),
                "pooled_ll": _opt_round(pooled.get("log_loss"), 4),
                "pooled_acc": _opt_round(pooled.get("accuracy_pct"), 2),
            }
        )
    return rows


def _build_playoffs_ladder(po_res: Dict[str, Any]) -> List[Dict[str, Any]]:
    sg = po_res.get("locked_single_game_eval") or {}
    cv_b = sg.get("cv_oot_2019_2025") or {}
    ho_b = sg.get("holdout_2026") or {}
    pl_b = sg.get("pooled_oot_2019_2026") or {}
    ser_b = (po_res.get("best_of_7_series_backtest") or {}).get("pooled_2019_2026_120_series") or {}

    specs = [
        ("playoffs_v3", "HoopsLab Playoffs v3 (21f Wave A)", False, "playoffs_v3", "v3_dp_zigzag_corr"),
        ("playoffs_v2", "HoopsLab Playoffs v2 (13f Bayesian)", False, "playoffs_v2", "v2_dp_zigzag_corr"),
        ("playoffs_v1", "HoopsLab Playoffs v1 (14f Legacy)", False, "playoffs_v1", "v1_dp_zigzag"),
        ("vegas_closing", "Vegas Closing Line (OOT)", True, "baseline_vegas_oot", "vegas_g1_implied"),
        ("regseason_net", "RegSeason Net-Rating Baseline", True, "baseline_regseason_net", "regseason_net_iid"),
        ("elo", "Margin Elo Baseline", True, "baseline_elo", "elo_iid"),
    ]
    rows: List[Dict[str, Any]] = []
    for key, label, is_bench, sg_key, ser_key in specs:
        cv = cv_b.get(sg_key) or {}
        ho = ho_b.get(sg_key) or {}
        pl = pl_b.get(sg_key) or {}
        sr = ser_b.get(ser_key) or {}
        rows.append(
            {
                "key": key,
                "label": label,
                "is_benchmark": is_bench,
                "cv_ll": _opt_round(cv.get("log_loss"), 4),
                "cv_acc": _opt_round(cv.get("accuracy_pct"), 2),
                "ho26_ll": _opt_round(ho.get("log_loss"), 4),
                "ho26_acc": _opt_round(ho.get("accuracy_pct"), 2),
                "pooled_ll": _opt_round(pl.get("log_loss"), 4),
                "pooled_acc": _opt_round(pl.get("accuracy_pct"), 2),
                "series_ll": _opt_round(sr.get("winner_log_loss"), 4),
                "series_acc": _opt_round(sr.get("winner_accuracy_pct"), 2),
                "series_len_nll": _opt_round(sr.get("length_nll"), 4),
            }
        )
    return rows


def _build_live_48m_ladder(lv3: Dict[str, Any], lv2: Dict[str, Any]) -> List[Dict[str, Any]]:
    v25_steps = {str(s.get("step")): s for s in (lv2.get("val_2025_ablation_ladder") or []) if isinstance(s, dict)}
    val25_v3 = lv3.get("val_2025") or {}
    ho26_v3 = lv3.get("holdout_2026") or {}
    oos27_v3 = lv3.get("oos_2027_ytd") or {}
    ho26_v2 = lv2.get("holdout_2026") or {}
    oos27_v2 = lv2.get("oos_2027_ytd") or {}

    def _s5(blk: Dict[str, Any]) -> Dict[str, Any]:
        return blk.get("std5") if isinstance(blk.get("std5"), dict) else blk

    def _d23(blk: Dict[str, Any]) -> Dict[str, Any]:
        return blk.get("dense23") if isinstance(blk.get("dense23"), dict) else {}

    v3_ho = ho26_v3.get("live_48m_v3_refit_2019_2025") or ho26_v3.get("live_48m_v3_2019_2024") or {}
    v3_oos = oos27_v3.get("live_48m_v3_refit_2019_2025") or oos27_v3.get("live_48m_v3_2019_2024") or {}
    v2_ho = ho26_v3.get("frozen_live_48m_v2") or {}
    v2_oos = oos27_v3.get("frozen_live_48m_v2") or {}
    v1_ho = ho26_v3.get("frozen_live_48m_v1") or {}
    v1_oos = oos27_v3.get("frozen_live_48m_v1") or {}
    bt_ho = ho26_v2.get("tuned_brownian_14.8") or {}
    bt_oos = oos27_v2.get("tuned_brownian_14.8") or {}
    bp_ho = ho26_v3.get("pure_brownian_12.2") or {}
    bp_oos = oos27_v3.get("pure_brownian_12.2") or {}

    return [
        {
            "key": "live_48m_v3",
            "label": "HoopsLab Live 48m v3 (14p Lineups + xEFG + Run4m)",
            "is_benchmark": False,
            "val25_std5": _opt_round(_s5(val25_v3.get("live_48m_v3_2019_2024") or {}).get("log_loss"), 5),
            "ho26_std5": _opt_round(_s5(v3_ho).get("log_loss"), 5),
            "ho26_acc": _opt_round(_s5(v3_ho).get("accuracy_pct"), 2),
            "ho26_d23": _opt_round(_d23(v3_ho).get("log_loss"), 5),
            "oos27_std5": _opt_round(_s5(v3_oos).get("log_loss"), 5),
            "oos27_acc": _opt_round(_s5(v3_oos).get("accuracy_pct"), 2),
        },
        {
            "key": "live_48m_v2",
            "label": "HoopsLab Live 48m v2 (11p PowOU)",
            "is_benchmark": False,
            "val25_std5": _opt_round(_s5(val25_v3.get("frozen_live_48m_v2") or {}).get("log_loss"), 5),
            "ho26_std5": _opt_round(_s5(v2_ho).get("log_loss"), 5),
            "ho26_acc": _opt_round(_s5(v2_ho).get("accuracy_pct"), 2),
            "ho26_d23": _opt_round(_d23(v2_ho).get("log_loss"), 5),
            "oos27_std5": _opt_round(_s5(v2_oos).get("log_loss"), 5),
            "oos27_acc": _opt_round(_s5(v2_oos).get("accuracy_pct"), 2),
        },
        {
            "key": "live_48m_v1",
            "label": "HoopsLab Live 48m v1 (9f Baseline)",
            "is_benchmark": False,
            "val25_std5": _opt_round(((v25_steps.get("B2_v1_22") or {}).get("val_2025_std5") or {}).get("log_loss"), 5),
            "ho26_std5": _opt_round(_s5(v1_ho).get("log_loss"), 5),
            "ho26_acc": _opt_round(_s5(v1_ho).get("accuracy_pct"), 2),
            "ho26_d23": _opt_round(_d23(v1_ho).get("log_loss"), 5),
            "oos27_std5": _opt_round(_s5(v1_oos).get("log_loss"), 5),
            "oos27_acc": _opt_round(_s5(v1_oos).get("accuracy_pct"), 2),
        },
        {
            "key": "brownian_tuned",
            "label": "Tuned Brownian (σ=14.8)",
            "is_benchmark": True,
            "val25_std5": _opt_round(((v25_steps.get("B1_tuned") or {}).get("val_2025_std5") or {}).get("log_loss"), 5),
            "ho26_std5": _opt_round(_s5(bt_ho).get("log_loss"), 5),
            "ho26_acc": _opt_round(_s5(bt_ho).get("accuracy_pct"), 2),
            "ho26_d23": _opt_round(_d23(bt_ho).get("log_loss"), 5),
            "oos27_std5": _opt_round(_s5(bt_oos).get("log_loss"), 5),
            "oos27_acc": _opt_round(_s5(bt_oos).get("accuracy_pct"), 2),
        },
        {
            "key": "brownian_pure",
            "label": "Pure Brownian (σ=12.2)",
            "is_benchmark": True,
            "val25_std5": _opt_round(((v25_steps.get("B0_brown") or {}).get("val_2025_std5") or {}).get("log_loss"), 5),
            "ho26_std5": _opt_round(_s5(bp_ho).get("log_loss"), 5),
            "ho26_acc": _opt_round(_s5(bp_ho).get("accuracy_pct"), 2),
            "ho26_d23": _opt_round(_d23(bp_ho).get("log_loss"), 5),
            "oos27_std5": _opt_round(_s5(bp_oos).get("log_loss"), 5),
            "oos27_acc": _opt_round(_s5(bp_oos).get("accuracy_pct"), 2),
        },
    ]


def _build_decision_tiers(dt_art: Dict[str, Any], po_art: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    metrics = dt_art.get("metrics") or {}
    tracks_cfg = dt_art.get("tracks") or {}

    def _rs_track(track_key: str) -> List[Dict[str, Any]]:
        specs = [
            ("LOCK_85", "LOCK 85%+", "LOCK_85"),
            ("TRUST_80", "TRUST 80%+", "TRUST_80_plus"),
            ("STRONG_74", "STRONG 74%+", "STRONG_74_plus"),
            ("LEAN_66", "LEAN 66%+", "LEAN_66_plus"),
            ("ALL", "ALL GAMES", "ALL"),
        ]
        t_tiers = (tracks_cfg.get(track_key) or {}).get("tiers") or {}
        rows: List[Dict[str, Any]] = []
        for tcode, label, cum_key in specs:
            cv = (((metrics.get("cv_2021_2025") or {}).get(track_key) or {}).get("cumulative_tiers") or {}).get(cum_key) or {}
            ho = (((metrics.get("holdout_2026") or {}).get(track_key) or {}).get("cumulative_tiers") or {}).get(cum_key) or {}
            oos = (((metrics.get("forward_2027") or {}).get(track_key) or {}).get("cumulative_tiers") or {}).get(cum_key) or {}
            pl = (((metrics.get("pooled_2021_2027") or {}).get(track_key) or {}).get("cumulative_tiers") or {}).get(cum_key) or {}
            desc = (t_tiers.get(tcode) or {}).get("description") or (
                "Full slate baseline (100% coverage)" if tcode == "ALL" else label
            )
            rows.append(
                {
                    "tier": tcode,
                    "label": label,
                    "rule": desc,
                    "description": desc,
                    "cv_acc_pct": _opt_round(cv.get("accuracy_pct"), 2),
                    "cv_cov_pct": _opt_round(cv.get("coverage_pct"), 2),
                    "cv_n": _opt_int(cv.get("n_games")),
                    "ho26_acc_pct": _opt_round(ho.get("accuracy_pct"), 2),
                    "ho26_cov_pct": _opt_round(ho.get("coverage_pct"), 2),
                    "ho26_n": _opt_int(ho.get("n_games")),
                    "oos27_acc_pct": _opt_round(oos.get("accuracy_pct"), 2),
                    "oos27_cov_pct": _opt_round(oos.get("coverage_pct"), 2),
                    "oos27_n": _opt_int(oos.get("n_games")),
                    "pooled_acc_pct": _opt_round(pl.get("accuracy_pct"), 2),
                    "pooled_cov_pct": _opt_round(pl.get("coverage_pct"), 2),
                    "pooled_n": _opt_int(pl.get("n_games")),
                }
            )
        return rows

    po_tiers_meta = ((po_art.get("metadata") or {}).get("series_decision_tiers") or {})
    po_rows: List[Dict[str, Any]] = []
    for tkey, label in (
        ("elite_lock_90", "ELITE LOCK 90%"),
        ("lock_85", "LOCK 85%+"),
        ("high_conviction_80", "CONVICTION 80%+"),
        ("prob_only_65", "PROB ONLY 65%+ (Ref)"),
    ):
        blk = po_tiers_meta.get(tkey) or {}
        if not blk:
            continue
        oot = blk.get("oot_2019_2025") or {}
        ho = blk.get("holdout_2026") or {}
        pl = blk.get("pooled_2019_2026") or {}
        desc = str(blk.get("description") or label)
        po_rows.append(
            {
                "tier": tkey,
                "label": label,
                "rule": desc,
                "description": desc,
                "cv_acc_pct": _opt_round(oot.get("accuracy_pct"), 2),
                "cv_cov_pct": _opt_round(oot.get("coverage_pct"), 2),
                "cv_n": _opt_int(oot.get("n_series")),
                "ho26_acc_pct": _opt_round(ho.get("accuracy_pct"), 2),
                "ho26_cov_pct": _opt_round(ho.get("coverage_pct"), 2),
                "ho26_n": _opt_int(ho.get("n_series")),
                "oos27_acc_pct": None,
                "oos27_cov_pct": None,
                "oos27_n": None,
                "pooled_acc_pct": _opt_round(pl.get("accuracy_pct"), 2),
                "pooled_cov_pct": _opt_round(pl.get("coverage_pct"), 2),
                "pooled_n": _opt_int(pl.get("n_series")),
            }
        )

    return {
        "fundamental_rs": _rs_track("pure_fundamental"),
        "market_aware_rs": _rs_track("market_aware"),
        "playoff_series": po_rows,
    }


def _build_espn_bpi_top10(storage: LocalStorageService) -> List[Dict[str, Any]]:
    bpi_snap = storage.get_espn_bpi_snapshot()
    teams_bpi = bpi_snap.get("teams") if isinstance(bpi_snap.get("teams"), dict) else {}
    order = bpi_snap.get("bpi_ranking_order") if isinstance(bpi_snap.get("bpi_ranking_order"), list) else []
    if not order and teams_bpi:
        order = sorted(
            teams_bpi.keys(),
            key=lambda tid: (int(teams_bpi[tid].get("bpi_rank") or 99), -float(teams_bpi[tid].get("bpi") or 0.0)),
        )
    profiles = storage.get_team_profiles()
    rows: List[Dict[str, Any]] = []
    for idx, raw_tid in enumerate(order[:10], start=1):
        tid = storage.resolve_team_id(raw_tid) or str(raw_tid).lower()
        tb = teams_bpi.get(raw_tid) or teams_bpi.get(tid) or {}
        prof = profiles.get(tid) or {}
        champ_prob = float(tb.get("champ_prob") or 0.0)
        bpi_champ_pct = round(champ_prob * 100.0 if champ_prob <= 1.0 else champ_prob, 2)
        rows.append(
            {
                "rank": int(tb.get("bpi_rank") or idx),
                "bpi_rank": int(tb.get("bpi_rank") or idx),
                "team_id": tid,
                "abbr": str(tb.get("abbr") or prof.get("abbr") or tid.upper()),
                "name": str(tb.get("name") or prof.get("name") or tid.upper()),
                "color": prof.get("color"),
                "wins": int(prof.get("wins", tb.get("wins", 0)) or 0),
                "losses": int(prof.get("losses", tb.get("losses", 0)) or 0),
                "bpi": round(float(tb.get("bpi") or 0.0), 2),
                "bpi_champ_pct": bpi_champ_pct,
                "hoopslab_net": _opt_round(prof.get("adj_net"), 2),
                "kalshi_champ_pct": _opt_round(prof.get("kalshi_champ_pct"), 2),
            }
        )
    return rows


def build_arena_payload(storage: Optional[LocalStorageService] = None) -> Dict[str, Any]:
    """Assemble the complete HoopsLab Model Arena payload directly from frozen JSONs."""
    st = storage or get_storage()
    hc_dir = st.root / "hillclimb"
    as_of, _ = st.get_metadata_dates()

    ks = _read_json(hc_dir / "v6_kitchen_sink_results.json")
    po_res = _read_json(hc_dir / "v6_playoffs_v3_results.json")
    lv3 = _read_json(hc_dir / "hc_live_48m_v3_results.json")
    lv2 = _read_json(hc_dir / "hc_live_48m_results.json")
    dt_art = st.load_decision_rules() or _read_json(st.models_dir / "decision_tree_80.json")
    po_art = _read_json(st.models_dir / "playoffs_v3.json")

    return {
        "as_of_date": as_of,
        "active_champions": _active_champions(st),
        "available_versions": _available_versions(st),
        "regseason_ladder": _build_regseason_ladder(st.models_dir, ks),
        "layer1_families": _build_layer1_families(ks),
        "playoffs_ladder": _build_playoffs_ladder(po_res),
        "live_48m_ladder": _build_live_48m_ladder(lv3, lv2),
        "decision_tiers": _build_decision_tiers(dt_art, po_art),
        "espn_bpi_top10": _build_espn_bpi_top10(st),
    }


def get_arena_payload(storage: Optional[LocalStorageService] = None) -> Dict[str, Any]:
    """Return cached `model_arena_leaderboard.json` overlaid with live champions & ESPN BPI."""
    st = storage or get_storage()
    cached = _read_json(st.logs_dir / "model_arena_leaderboard.json")
    if cached and isinstance(cached.get("regseason_ladder"), list) and cached["regseason_ladder"]:
        as_of, _ = st.get_metadata_dates()
        out = dict(cached)
        out["as_of_date"] = as_of
        out["active_champions"] = _active_champions(st)
        out["available_versions"] = _available_versions(st)
        live_bpi = _build_espn_bpi_top10(st)
        if live_bpi:
            out["espn_bpi_top10"] = live_bpi
        return out
    return build_arena_payload(st)
