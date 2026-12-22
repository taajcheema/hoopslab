"""HoopsLab Model Arena service — v1..v8 ladders, Shock Market, 1H/1Q, Live Arb, EV Pockets & Nonlinear Audit."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from api.shared.arena_v10_helpers import build_v10_arena_sections
from api.shared.inference_v8_helpers import build_v8_arena_sections
from api.shared.storage import LocalStorageService, get_storage
from api.shared.storage_v7_helpers import artifact_model_family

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
        n = float(sp.get("n_games") or sp.get("total") or 0.0)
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


def _compact_split(blk: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(blk, dict) or blk.get("log_loss") is None:
        return None
    corr = _opt_int(blk.get("correct") if blk.get("correct") is not None else blk.get("games_correct"))
    tot = _opt_int(blk.get("total") if blk.get("total") is not None else (blk.get("games_total") or blk.get("n_games")))
    return {
        "n_games": tot,
        "correct": corr,
        "total": tot,
        "record": f"{corr}/{tot}" if (corr is not None and tot is not None) else None,
        "log_loss": _opt_round(blk.get("log_loss"), 4),
        "accuracy_pct": _opt_round(blk.get("accuracy_pct"), 2),
        "margin_mae": _opt_round(blk.get("margin_mae"), 3),
        "margin_rmse": _opt_round(blk.get("margin_rmse"), 3),
    }


def _available_versions(storage: LocalStorageService) -> Dict[str, List[Dict[str, Any]]]:
    rs_specs = [
        ("v10", "v10 Frontier (40f)", "regseason_v10.json", True, "40f Pure Fundamental (2nd-Gen qSQ + Circadian Home-Return + Seeding + Cosine DRtg + σ_i)"),
        ("v10_market", "v10 Shock Market", "regseason_v10_market.json", False, "Shock + April/Oct-Nov + PAR-gated blend (-33.5 bps & +28g vs Vegas, 6/6 Games Correct)"),
        ("v8", "v8 Frontier (39f)", "regseason_v8.json", False, "39f Pure Fundamental (Seeding Leverage + Cosine Turnover DRtg + W->E Jetlag + σ_i)"),
        ("v8_market", "v8 Shock Market", "regseason_v8_market.json", False, "Shock + April/Oct-Nov + PAR-gated blend (-30.2 bps vs Vegas, 6/6 Games Correct)"),
        ("v7", "v7 Frontier (33f)", "regseason_v7.json", False, "33f DARKO 240m + Non-GT Four-Factors + Heteroscedastic σ_i"),
        ("v7_market", "v7 Market Hybrid", "regseason_v7_market.json", False, "GP-gated convex logit blend of v7 + live market + σ_i"),
        ("v6", "v6 Frontier (32f)", "regseason_v6.json", False, "32f Ridge+Huber Simplex (xEFG + Stint-RAPM + Role Inj + NatTV)"),
        ("v6_market", "v6 Market Hybrid", "regseason_v6_market.json", False, "GP-gated convex logit blend of v6 + live Kalshi market"),
        ("v5", "v5 Role Inj (23f)", "regseason_v5.json", False, "Role-aware injury & B2B fatigue model"),
        ("v4", "v4 Stint RAPM (23f)", "regseason_v4.json", False, "5v5 Stint-RAPM & roster continuity model"),
        ("v3", "v3 Shot Qual (19f)", "regseason_v3.json", False, "9-zone spatial xEFG & shot collision model"),
        ("v2", "v2 PIT Base (17f)", "regseason_v2.json", False, "Phase 4 point-in-time Ridge+PAR baseline"),
        ("v1", "v1 Legacy (12f)", "regseason_v1.json", False, "Initial Phase 1 pure-JSON baseline"),
    ]
    po_specs = [
        ("playoffs_v5", "Playoffs v5 (28f)", "playoffs_v5.json", True, "Bayesian Transfer + Churn Net + Trade×DARKO + qSQ Trans + Series qSQ 3P Luck (-470 bps Bo7 vs Vegas)"),
        ("playoffs_v4", "Playoffs v4 (26f)", "playoffs_v4.json", False, "Bayesian Transfer + ORB/FTF Collisions + xNet + MS Top-7 ORAPM + Series 3P Luck"),
        ("playoffs_v3", "Playoffs v3 (21f)", "playoffs_v3.json", False, "Bayesian Transfer + Shot-Quality + Stint Top-7 + Halfcourt"),
        ("playoffs_v2", "Playoffs v2 (13f)", "playoffs_v2.json", False, "Bayesian Transfer + Top-2 PAR + Zigzag DP"),
        ("playoffs_v1", "Playoffs v1 (14f)", "playoffs_v1.json", False, "Initial playoff win-probability baseline"),
    ]
    live_specs = [
        ("live_48m_v3", "Live 48m v3 (14p)", "live_48m_v3.json", True, "PowOU + Live 5-Man BPM + Spatial xEFG + 4m Clutch Run + REGRESSION_BUY Alerts"),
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
    rs_mkt = (
        storage.load_model_artifact("regseason", version="v10_market")
        or storage.load_model_artifact("regseason", version="v8_market")
        or storage.load_model_artifact("regseason", version="v7_market")
        or storage.load_model_artifact("regseason", version="v6_market")
    )
    po = storage.load_model_artifact("playoffs")
    lv = storage.load_model_artifact("live_48m")
    fh = storage.load_model_artifact("first_half")
    fq = storage.load_model_artifact("first_quarter")
    sh = storage.load_model_artifact("second_half")
    tot = storage.load_model_artifact("totals")
    tot_mkt = storage.load_model_artifact("totals_market")
    return {
        "regseason": (artifact_model_family(rs).replace("nba_", "") if rs else "regseason_v10"),
        "regseason_market": (artifact_model_family(rs_mkt).replace("nba_", "") if rs_mkt else "regseason_v10_market"),
        "playoffs": (artifact_model_family(po).replace("nba_", "") if po else "playoffs_v5"),
        "live_48m": (artifact_model_family(lv).replace("nba_", "") if lv else "live_48m_v3"),
        "first_half": (artifact_model_family(fh).replace("nba_", "") if fh else "first_half_v2"),
        "first_quarter": (artifact_model_family(fq).replace("nba_", "") if fq else "first_quarter_v1"),
        "second_half": (artifact_model_family(sh).replace("nba_", "") if sh else "second_half_v1"),
        "totals": (artifact_model_family(tot).replace("nba_", "") if tot else "totals_v1"),
        "totals_market": (artifact_model_family(tot_mkt).replace("nba_", "") if tot_mkt else "totals_v1_market"),
    }


def _build_regseason_ladder(
    models_dir: Path, ks: Dict[str, Any], v7_res: Dict[str, Any], bt_mat: Dict[str, Any],
    v8_res: Dict[str, Any], v8_mkt_res: Dict[str, Any], v10_res: Dict[str, Any],
) -> List[Dict[str, Any]]:
    ks_splits = ks.get("locked_model_splits") or {}
    v7_splits = v7_res.get("locked_splits") or {}
    v8_splits = v8_res.get("locked_splits") or {}
    v8m_splits = v8_mkt_res.get("locked_splits") or {}
    v10_splits = v10_res.get("locked_splits") or {}
    bt_splits = bt_mat.get("splits") or {}
    v6_metrics = _read_json(models_dir / "regseason_v6.json").get("metrics") or {}
    v1_bt_cv = (bt_splits.get("cv_2021_2025") or {}).get("v1") or {}
    v1_cv_ll = float(
        v1_bt_cv.get("log_loss")
        or (v6_metrics.get("regseason_v1_baseline") or {}).get("cv_2021_2025_log_loss")
        or 0.620061
    )

    def _pick(
        bt_key: Optional[str], v10_key: Optional[str], v8m_key: Optional[str], v8_key: Optional[str],
        v7_key: Optional[str], ks_key: Optional[str], art_m: Dict[str, Any],
        bt_sp: str, std_sp: str,
    ) -> Dict[str, Any]:
        bt_blk = (bt_splits.get(bt_sp) or {}).get(bt_key) if bt_key else None
        for src in (
            (v10_splits.get(std_sp) or {}).get(v10_key) if v10_key else None,
            (v8m_splits.get(std_sp) or {}).get(v8m_key) if v8m_key else None,
            (v8_splits.get(std_sp) or {}).get(v8_key) if v8_key else None,
            bt_blk,
            (v7_splits.get(std_sp) or {}).get(v7_key) if v7_key else None,
            (ks_splits.get(std_sp) or {}).get(ks_key) if ks_key else None,
            art_m.get(std_sp),
        ):
            if isinstance(src, dict) and src.get("log_loss") is not None:
                if isinstance(bt_blk, dict) and src.get("correct") is None and src.get("games_correct") is None:
                    return {**bt_blk, **src}
                return src
        return {}

    def _corr_tot(blk: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
        c = _opt_int(blk.get("correct") if blk.get("correct") is not None else blk.get("games_correct"))
        t = _opt_int(blk.get("total") if blk.get("total") is not None else (blk.get("games_total") or blk.get("n_games")))
        return c, t

    def _build_row(
        key: str, label: str, *, is_benchmark: bool, fname: Optional[str] = None,
        bt_key: Optional[str] = None, v10_key: Optional[str] = None, v8m_key: Optional[str] = None,
        v8_key: Optional[str] = None, v7_key: Optional[str] = None, ks_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        art_m = (_read_json(models_dir / fname).get("metrics") or {}) if fname else {}
        cv = _pick(bt_key, v10_key, v8m_key, v8_key, v7_key, ks_key, art_m, "cv_2021_2025", "cv_2021_2025")
        val25 = _pick(bt_key, v10_key, v8m_key, v8_key, v7_key, ks_key, art_m, "season_2025", "val_2025")
        ho26 = _pick(bt_key, v10_key, v8m_key, v8_key, v7_key, ks_key, art_m, "season_2026", "holdout_2026")
        oos27 = _pick(bt_key, v10_key, v8m_key, v8_key, v7_key, ks_key, art_m, "season_2027", "forward_2027")
        pooled = _pick(bt_key, v10_key, v8m_key, v8_key, v7_key, ks_key, art_m, "pooled_2021_2027", "pooled_2021_2027")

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
        pooled_mae, pooled_rmse = _opt_round(pooled.get("margin_mae"), 3), _opt_round(pooled.get("margin_rmse"), 3)
        cv_mae, cv_rmse = _opt_round(cv.get("margin_mae"), 3), _opt_round(cv.get("margin_rmse"), 3)
        pl_corr, pl_tot = _corr_tot(pooled)
        cv_corr, cv_tot = _corr_tot(cv)
        ho_corr, ho_tot = _corr_tot(ho26)
        o27_corr, o27_tot = _corr_tot(oos27)
        return {
            "key": key,
            "label": label,
            "is_benchmark": is_benchmark,
            "cv_ll": cv_ll,
            "cv_acc": _opt_round(cv.get("accuracy_pct"), 2),
            "cv_auc": _opt_round(cv.get("roc_auc"), 4),
            "cv_mae": cv_mae,
            "cv_rmse": cv_rmse,
            "cv_correct": cv_corr,
            "cv_total": cv_tot,
            "val25_ll": _opt_round(val25.get("log_loss"), 4),
            "val25_acc": _opt_round(val25.get("accuracy_pct"), 2),
            "val25_mae": _opt_round(val25.get("margin_mae"), 3),
            "val25_rmse": _opt_round(val25.get("margin_rmse"), 3),
            "ho26_ll": _opt_round(ho26.get("log_loss"), 4),
            "ho26_acc": _opt_round(ho26.get("accuracy_pct"), 2),
            "ho26_mae": _opt_round(ho26.get("margin_mae"), 3),
            "ho26_rmse": _opt_round(ho26.get("margin_rmse"), 3),
            "ho26_correct": ho_corr,
            "ho26_total": ho_tot,
            "oos27_ll": _opt_round(oos27.get("log_loss"), 4),
            "oos27_acc": _opt_round(oos27.get("accuracy_pct"), 2),
            "oos27_mae": _opt_round(oos27.get("margin_mae"), 3),
            "oos27_rmse": _opt_round(oos27.get("margin_rmse"), 3),
            "oos27_correct": o27_corr,
            "oos27_total": o27_tot,
            "pooled_ll": pooled_ll,
            "pooled_acc": pooled_acc,
            "pooled_mae": pooled_mae,
            "pooled_rmse": pooled_rmse,
            "pooled_correct": pl_corr,
            "pooled_total": pl_tot,
            "pooled_record": f"{pl_corr}/{pl_tot}" if (pl_corr is not None and pl_tot is not None) else None,
            "games_correct": pl_corr,
            "games_total": pl_tot,
            "margin_mae": pooled_mae if pooled_mae is not None else cv_mae,
            "margin_rmse": pooled_rmse if pooled_rmse is not None else cv_rmse,
            "delta_vs_v1": delta_v1,
            "cv_2021_2025": _compact_split(cv),
            "val_2025": _compact_split(val25),
            "holdout_2026": _compact_split(ho26),
            "forward_2027": _compact_split(oos27),
            "pooled_2021_2027": _compact_split(pooled),
        }

    return [
        _build_row("v10_market", "HoopsLab v10 Shock Market Hybrid", is_benchmark=False, fname="regseason_v10_market.json", bt_key="v10_market", v10_key="regseason_v10_market"),
        _build_row("v10", "HoopsLab v10 Frontier (40f, Zero Odds)", is_benchmark=False, fname="regseason_v10.json", bt_key="v10", v10_key="regseason_v10"),
        _build_row("v8_market", "HoopsLab v8 Shock Market Hybrid", is_benchmark=False, fname="regseason_v8_market.json", bt_key="v8_market", v8m_key="v8_market_shock"),
        _build_row("v8", "HoopsLab v8 Frontier (39f, Zero Odds)", is_benchmark=False, fname="regseason_v8.json", bt_key="v8", v8_key="regseason_v8"),
        _build_row("v7_market", "HoopsLab v7 Market Hybrid", is_benchmark=False, fname="regseason_v7_market.json", bt_key="v7_market", v7_key="regseason_v7_market"),
        _build_row("v7", "HoopsLab v7 Frontier (33f, Zero Odds)", is_benchmark=False, fname="regseason_v7.json", bt_key="v7", v7_key="regseason_v7"),
        _build_row("v6_market", "HoopsLab v6 Market Hybrid", is_benchmark=False, fname="regseason_v6_market.json", bt_key="v6_market", v7_key="regseason_v6_market", ks_key="regseason_v6_market"),
        _build_row("v6", "HoopsLab v6 Frontier (32f, Zero Odds)", is_benchmark=False, fname="regseason_v6.json", bt_key="v6", v7_key="regseason_v6", ks_key="regseason_v6"),
        _build_row("v5", "HoopsLab v5 Role-Aware Injury (23f)", is_benchmark=False, fname="regseason_v5.json", bt_key="v5"),
        _build_row("v4", "HoopsLab v4 5v5 Stint-RAPM (23f)", is_benchmark=False, fname="regseason_v4.json", bt_key="v4"),
        _build_row("v3", "HoopsLab v3 Spatial xEFG (19f)", is_benchmark=False, fname="regseason_v3.json", bt_key="v3"),
        _build_row("v2", "HoopsLab v2 PIT Ridge+PAR (17f)", is_benchmark=False, fname="regseason_v2.json", bt_key="v2", ks_key="regseason_v2"),
        _build_row("v1", "HoopsLab v1 Legacy Baseline (12f)", is_benchmark=False, fname="regseason_v1.json", bt_key="v1"),
        _build_row("vegas_closing", "Vegas Closing Line (Benchmark)", is_benchmark=True, bt_key="vegas_closing", v7_key="vegas_closing", ks_key="vegas_closing"),
        _build_row("net_rtg", "Adj Net Rating Baseline", is_benchmark=True, ks_key="net_rtg_baseline"),
        _build_row("elo", "Margin-Adjusted Elo Baseline", is_benchmark=True, ks_key="elo_baseline"),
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


def _build_playoffs_ladder(
    po_res: Dict[str, Any], v7d_res: Dict[str, Any], v10e_res: Dict[str, Any],
    po5_art: Dict[str, Any], po4_art: Dict[str, Any],
) -> List[Dict[str, Any]]:
    sg5 = v10e_res.get("locked_single_game_eval") or {}
    ser5 = (v10e_res.get("best_of_7_series_backtest") or {}).get("pooled_2019_2026_120_series") or {}
    po4_res = v7d_res.get("playoffs_v4") or {}
    sg4 = po4_res.get("locked_single_game_eval") or {}
    ser4 = (po4_res.get("best_of_7_series_backtest") or {}).get("pooled_2019_2026_120_series") or {}
    sg3 = po_res.get("locked_single_game_eval") or {}
    ser3 = (po_res.get("best_of_7_series_backtest") or {}).get("pooled_2019_2026_120_series") or {}
    art5_m = po5_art.get("metrics") or {}
    art4_m = po4_art.get("metrics") or {}

    def _sg_pick(split_name: str, key: str) -> Dict[str, Any]:
        for src in ((sg5.get(split_name) or {}).get(key), (sg4.get(split_name) or {}).get(key), (sg3.get(split_name) or {}).get(key)):
            if isinstance(src, dict) and src.get("log_loss") is not None:
                return src
        fallback_map = {"cv_oot_2019_2025": "cv_2019_2025", "holdout_2026": "holdout_2026", "pooled_oot_2019_2026": "pooled_2019_2026"}
        if key == "playoffs_v5":
            return art5_m.get(fallback_map.get(split_name, ""), {}) or {}
        if key == "playoffs_v4":
            return art4_m.get(fallback_map.get(split_name, ""), {}) or {}
        return {}

    def _ser_pick(key: str) -> Dict[str, Any]:
        for src in (ser5.get(key), ser4.get(key), ser3.get(key)):
            if isinstance(src, dict) and src.get("winner_log_loss") is not None:
                return src
        if key == "v5_dp_zigzag_corr":
            return art5_m.get("series_2019_2026", {}) or {}
        if key == "v4_dp_zigzag_corr":
            return art4_m.get("series_2019_2026", {}) or {}
        return {}

    specs = [
        ("playoffs_v5", "HoopsLab Playoffs v5 (28f Churn + Trade×DARKO + qSQ)", False, "playoffs_v5", "v5_dp_zigzag_corr"),
        ("playoffs_v4", "HoopsLab Playoffs v4 (26f Collisions + xNet + MS RAPM)", False, "playoffs_v4", "v4_dp_zigzag_corr"),
        ("playoffs_v3", "HoopsLab Playoffs v3 (21f Wave A)", False, "playoffs_v3", "v3_dp_zigzag_corr"),
        ("playoffs_v2", "HoopsLab Playoffs v2 (13f Bayesian)", False, "playoffs_v2", "v2_dp_zigzag_corr"),
        ("playoffs_v1", "HoopsLab Playoffs v1 (14f Legacy)", False, "playoffs_v1", "v1_dp_zigzag"),
        ("vegas_closing", "Vegas Closing Line (OOT)", True, "baseline_vegas_oot", "vegas_g1_implied"),
        ("regseason_net", "RegSeason Net-Rating Baseline", True, "baseline_regseason_net", "regseason_net_iid"),
        ("elo", "Margin Elo Baseline", True, "baseline_elo", "elo_iid"),
    ]
    rows: List[Dict[str, Any]] = []
    for key, label, is_bench, sg_key, ser_key in specs:
        cv = _sg_pick("cv_oot_2019_2025", sg_key)
        ho = _sg_pick("holdout_2026", sg_key)
        pl = _sg_pick("pooled_oot_2019_2026", sg_key)
        sr = _ser_pick(ser_key)
        pl_mae = _opt_round(pl.get("margin_mae"), 3)
        pl_rmse = _opt_round(pl.get("margin_rmse"), 3)
        rows.append(
            {
                "key": key,
                "label": label,
                "is_benchmark": is_bench,
                "cv_ll": _opt_round(cv.get("log_loss"), 4),
                "cv_acc": _opt_round(cv.get("accuracy_pct"), 2),
                "cv_mae": _opt_round(cv.get("margin_mae"), 3),
                "cv_rmse": _opt_round(cv.get("margin_rmse"), 3),
                "ho26_ll": _opt_round(ho.get("log_loss"), 4),
                "ho26_acc": _opt_round(ho.get("accuracy_pct"), 2),
                "ho26_mae": _opt_round(ho.get("margin_mae"), 3),
                "ho26_rmse": _opt_round(ho.get("margin_rmse"), 3),
                "pooled_ll": _opt_round(pl.get("log_loss"), 4),
                "pooled_acc": _opt_round(pl.get("accuracy_pct"), 2),
                "pooled_mae": pl_mae,
                "pooled_rmse": pl_rmse,
                "margin_mae": pl_mae,
                "margin_rmse": pl_rmse,
                "series_ll": _opt_round(sr.get("winner_log_loss"), 4),
                "series_acc": _opt_round(sr.get("winner_accuracy_pct"), 2),
                "series_len_nll": _opt_round(sr.get("length_nll"), 4),
            }
        )
    return rows


def _build_live_48m_ladder(lv3: Dict[str, Any], lv2: Dict[str, Any], v7d_res: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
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

    rows: List[Dict[str, Any]] = [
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
    ]

    lv4 = v7d_res.get("live_48m_v4") or {}
    lv4_audit: Optional[Dict[str, Any]] = None
    if isinstance(lv4, dict) and lv4.get("decision"):
        c1 = (lv4.get("locked_oot_evaluation") or {}).get("v4_locked_C1") or {}
        hold_note = str(lv4.get("hold_diagnosis") or "Live 48m v4 held on strict 2026 Holdout promotion gate; live_48m_v3 retained as champion.")
        lv4_audit = {
            "promoted": bool(lv4.get("promoted", False)),
            "decision": str(lv4.get("decision")),
            "active_champion": str(lv4.get("active_champion_artifact") or "data/models/live_48m_v3.json"),
            "hold_diagnosis": hold_note,
            "val25_std5": _opt_round(_s5(c1.get("val_2025") or {}).get("log_loss"), 5),
            "ho26_std5": _opt_round(_s5(c1.get("holdout_2026") or {}).get("log_loss"), 5),
            "oos27_std5": _opt_round(_s5(c1.get("oos_2027") or {}).get("log_loss"), 5),
        }
        rows.append(
            {
                "key": "live_48m_v4_held",
                "label": "Live 48m v4 Candidate (HELD — v3 Champion Retained)",
                "is_benchmark": False,
                "is_held": True,
                "status": "HELD",
                "note": hold_note,
                "val25_std5": _opt_round(_s5(c1.get("val_2025") or {}).get("log_loss"), 5),
                "ho26_std5": _opt_round(_s5(c1.get("holdout_2026") or {}).get("log_loss"), 5),
                "ho26_acc": _opt_round(_s5(c1.get("holdout_2026") or {}).get("accuracy_pct"), 2),
                "ho26_d23": _opt_round(_d23(c1.get("holdout_2026") or {}).get("log_loss"), 5),
                "oos27_std5": _opt_round(_s5(c1.get("oos_2027") or {}).get("log_loss"), 5),
                "oos27_acc": _opt_round(_s5(c1.get("oos_2027") or {}).get("accuracy_pct"), 2),
            }
        )

    rows.extend(
        [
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
    )
    return rows, lv4_audit


def _build_decision_tiers(dt_art: Dict[str, Any], po_art: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    use_v7 = isinstance(dt_art.get("v7_metrics"), dict) and bool(dt_art.get("v7_metrics"))
    metrics = (dt_art.get("v7_metrics") if use_v7 else None) or dt_art.get("metrics") or {}
    tracks_cfg = (dt_art.get("v7_tracks") if use_v7 else None) or dt_art.get("tracks") or {}

    def _rs_track(track_key: str) -> List[Dict[str, Any]]:
        specs = (
            [("ULTRA_90", "ULTRA 90%+", "ULTRA_90")] if use_v7 else []
        ) + [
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


def _build_backtest_2025_2027(logs_dir: Path) -> Optional[Dict[str, Any]]:
    mat = _read_json(logs_dir / "backtest_2025_2027_game_matrix.json")
    if not mat or not isinstance(mat.get("splits"), dict):
        return None
    return {
        "protocol": mat.get("protocol"),
        "generated_at": mat.get("v10_generated_at") or mat.get("v8_generated_at") or mat.get("generated_at"),
        "models": mat.get("v10_models") or mat.get("v8_models") or mat.get("models") or [],
        "v10_models": mat.get("v10_models") or [],
        "v8_models": mat.get("v8_models") or [],
        "splits": mat.get("splits") or {},
        "flip_and_consensus_analysis": mat.get("flip_and_consensus_analysis") or {},
        "decision_tree_v2_leaf_oot_table": mat.get("decision_tree_v2_leaf_oot_table") or {},
        "decision_tree_v2_metrics": mat.get("decision_tree_v2_metrics") or {},
        "lal_den_dec19_audit": mat.get("lal_den_dec19_audit"),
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
    """Assemble the complete HoopsLab v8 Model Arena payload directly from frozen JSONs."""
    st = storage or get_storage()
    hc_dir = st.root / "hillclimb"
    as_of, _ = st.get_metadata_dates()

    ks = _read_json(hc_dir / "v6_kitchen_sink_results.json")
    v7_res = _read_json(hc_dir / "v7_stack_results.json")
    v8_res = _read_json(hc_dir / "v8_stack_results.json")
    v8_mkt_res = _read_json(hc_dir / "v8_market_shock_results.json")
    v10_res = _read_json(hc_dir / "v10_stack_results.json")
    v10b_res = _read_json(hc_dir / "v10b_2h_1h_results.json")
    v10c_res = _read_json(hc_dir / "v10c_totals_results.json")
    v10e_res = _read_json(hc_dir / "v10e_playoffs_v5_results.json")
    v9_1h_1q = _read_json(hc_dir / "v9_1h_1q_results.json")
    v9_live_arb = _read_json(hc_dir / "v9_live_arb_results.json")
    v9_nonlin = _read_json(hc_dir / "v9_nonlinear_results.json")
    v7d_res = _read_json(hc_dir / "v7d_playoffs_live_results.json")
    po_res = _read_json(hc_dir / "v6_playoffs_v3_results.json")
    lv3 = _read_json(hc_dir / "hc_live_48m_v3_results.json")
    lv2 = _read_json(hc_dir / "hc_live_48m_results.json")
    dt_art = st.load_decision_rules() or _read_json(st.models_dir / "decision_tree_80.json")
    po5_art = _read_json(st.models_dir / "playoffs_v5.json")
    po4_art = _read_json(st.models_dir / "playoffs_v4.json") or _read_json(st.models_dir / "playoffs_v3.json")
    bt_mat = _read_json(st.logs_dir / "backtest_2025_2027_game_matrix.json")
    live_rows, lv4_audit = _build_live_48m_ladder(lv3, lv2, v7d_res)
    v8_sections = build_v8_arena_sections(v9_1h_1q, v9_live_arb, v8_mkt_res, v9_nonlin)
    v10_sections = build_v10_arena_sections(
        v10b_res=v10b_res, v10c_res=v10c_res,
        base_period_rows=v8_sections.get("period_models_ladder") or [],
        props_snap=st.get_player_props_snapshot(),
        tracking_snap=st.get_nba_tracking_qsq_snapshot(),
    )

    return {
        "as_of_date": as_of,
        "active_champions": _active_champions(st),
        "available_versions": _available_versions(st),
        "regseason_ladder": _build_regseason_ladder(st.models_dir, ks, v7_res, bt_mat, v8_res, v8_mkt_res, v10_res),
        "layer1_families": _build_layer1_families(ks),
        "playoffs_ladder": _build_playoffs_ladder(po_res, v7d_res, v10e_res, po5_art, po4_art),
        "live_48m_ladder": live_rows,
        "live_48m_hold_note": lv4_audit["hold_diagnosis"] if lv4_audit else None,
        "live_48m_v4_audit": lv4_audit,
        "decision_tiers": _build_decision_tiers(dt_art, po5_art or po4_art),
        "backtest_2025_2027": _build_backtest_2025_2027(st.logs_dir),
        "espn_bpi_top10": _build_espn_bpi_top10(st),
        **v8_sections,
        **v10_sections,
    }


def get_arena_payload(storage: Optional[LocalStorageService] = None) -> Dict[str, Any]:
    """Return cached `model_arena_leaderboard.json` overlaid with live champions, backtest & ESPN BPI."""
    st = storage or get_storage()
    cached = _read_json(st.logs_dir / "model_arena_leaderboard.json")
    if (
        cached
        and isinstance(cached.get("regseason_ladder"), list)
        and any(r.get("key") == "v10" for r in cached["regseason_ladder"])
        and isinstance(cached.get("totals_ladder"), list)
        and isinstance(cached.get("props_oracle_summary"), dict)
        and isinstance(cached.get("period_models_ladder"), list)
        and isinstance(cached.get("live_regression_arb"), dict)
        and isinstance(cached.get("market_ev_pockets"), dict)
        and isinstance(cached.get("nonlinear_reject_audit"), dict)
    ):
        as_of, _ = st.get_metadata_dates()
        out = dict(cached)
        out["as_of_date"] = as_of
        out["active_champions"] = _active_champions(st)
        out["available_versions"] = _available_versions(st)
        if not out.get("backtest_2025_2027"):
            out["backtest_2025_2027"] = _build_backtest_2025_2027(st.logs_dir)
        live_bpi = _build_espn_bpi_top10(st)
        if live_bpi:
            out["espn_bpi_top10"] = live_bpi
        return out
    return build_arena_payload(st)
