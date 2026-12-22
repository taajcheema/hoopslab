"""Pure-stdlib HoopsLab v10 Model Arena section builders (2H, 1H v2, Totals O/U, Props Oracle)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence


def _opt_f(val: Any, digits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        v = float(val)
        return round(v, digits) if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _opt_i(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return None


def build_v10_arena_sections(
    *,
    v10b_res: Mapping[str, Any],
    v10c_res: Mapping[str, Any],
    base_period_rows: Sequence[Mapping[str, Any]],
    props_snap: Mapping[str, Any],
    tracking_snap: Mapping[str, Any],
) -> Dict[str, Any]:
    """Assemble v10 Arena additions: 2H & 1H v2 period rows, `totals_ladder`, `props_oracle_summary`."""
    period_rows: List[Dict[str, Any]] = []

    # 1. Second Half 2H v1 + Scaled-v8 2H Baseline
    sh_blk = v10b_res.get("second_half_2h") if isinstance(v10b_res.get("second_half_2h"), Mapping) else {}
    sh_ls = sh_blk.get("locked_splits") if isinstance(sh_blk.get("locked_splits"), Mapping) else {}
    if sh_ls:
        sp_m = {k: (sh_ls.get(k) or {}).get("model_2h_incl_ot") or {} for k in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "pooled_2021_2027")}
        sp_b = {k: (sh_ls.get(k) or {}).get("scaled_v8_2h_incl_ot") or {} for k in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "pooled_2021_2027")}
        pl_blk = sh_ls.get("pooled_2021_2027") or {}
        t_pl = pl_blk.get("decision_tiers_2h") or {}
        bt_pl = pl_blk.get("baseline_decision_tiers_2h") or {}
        fg_pl = pl_blk.get("halftime_final_win_model") or {}
        t80, t74, bt80 = t_pl.get("TRUST_80") or {}, t_pl.get("STRONG_74_plus") or {}, bt_pl.get("TRUST_80") or {}
        pm, pb = sp_m["pooled_2021_2027"], sp_b["pooled_2021_2027"]
        period_rows.append({
            "key": "second_half_v1", "segment": "2H", "label": "HoopsLab 2H Halftime Model v1 (49f)", "is_benchmark": False,
            "cv_ll": _opt_f(sp_m["cv_2021_2025"].get("log_loss"), 4), "cv_acc": _opt_f(sp_m["cv_2021_2025"].get("accuracy_pct"), 2),
            "val25_ll": _opt_f(sp_m["val_2025"].get("log_loss"), 4),
            "ho26_ll": _opt_f(sp_m["holdout_2026"].get("log_loss"), 4), "ho26_acc": _opt_f(sp_m["holdout_2026"].get("accuracy_pct"), 2),
            "oos27_ll": _opt_f(sp_m["forward_2027"].get("log_loss"), 4), "oos27_acc": _opt_f(sp_m["forward_2027"].get("accuracy_pct"), 2),
            "pooled_ll": _opt_f(pm.get("log_loss"), 4), "bench_pooled_ll": _opt_f(pb.get("log_loss"), 4),
            "pooled_acc": _opt_f(pm.get("accuracy_pct"), 2),
            "wins_correct": _opt_i(pm.get("wins_correct")), "n_decided": _opt_i(pm.get("n_decided")),
            "margin_mae": _opt_f(pm.get("margin_mae"), 3), "margin_rmse": _opt_f(pm.get("margin_rmse"), 3),
            "tie_rate_pct": _opt_f(pm.get("tie_rate_pct"), 2),
            "delta_bps_vs_scaled_v8": _opt_f(pm.get("delta_bps_vs_scaled_v8"), 2),
            "delta_bps": _opt_f(pm.get("delta_bps_vs_scaled_v8"), 2),
            "delta_wins_vs_scaled_v8": _opt_i(pm.get("delta_wins_vs_scaled_v8")),
            "delta_wins": _opt_i(pm.get("delta_wins_vs_scaled_v8")),
            "trust_80_acc_pct": _opt_f(t80.get("accuracy_pct"), 2), "trust_80_cov_pct": _opt_f(t80.get("coverage_pct"), 2),
            "trust_80_n": _opt_i(t80.get("n_decided")), "trust_80_wins": _opt_i(t80.get("wins")),
            "strong_74_acc_pct": _opt_f(t74.get("accuracy_pct"), 2), "strong_74_cov_pct": _opt_f(t74.get("coverage_pct"), 2),
            "halftime_final_win_ll": _opt_f(fg_pl.get("log_loss"), 4),
            "halftime_final_win_acc_pct": _opt_f(fg_pl.get("accuracy_pct"), 2),
        })
        period_rows.append({
            "key": "second_half_scaled_v8", "segment": "2H", "label": "Scaled-v8 2H Baseline (0.50x)", "is_benchmark": True,
            "cv_ll": _opt_f(sp_b["cv_2021_2025"].get("log_loss"), 4), "cv_acc": _opt_f(sp_b["cv_2021_2025"].get("accuracy_pct"), 2),
            "val25_ll": _opt_f(sp_b["val_2025"].get("log_loss"), 4),
            "ho26_ll": _opt_f(sp_b["holdout_2026"].get("log_loss"), 4), "ho26_acc": _opt_f(sp_b["holdout_2026"].get("accuracy_pct"), 2),
            "oos27_ll": _opt_f(sp_b["forward_2027"].get("log_loss"), 4), "oos27_acc": _opt_f(sp_b["forward_2027"].get("accuracy_pct"), 2),
            "pooled_ll": _opt_f(pb.get("log_loss"), 4), "bench_pooled_ll": _opt_f(pb.get("log_loss"), 4),
            "pooled_acc": _opt_f(pb.get("accuracy_pct"), 2),
            "wins_correct": _opt_i(pb.get("wins_correct")), "n_decided": _opt_i(pb.get("n_decided")),
            "margin_mae": _opt_f(pb.get("margin_mae"), 3), "margin_rmse": _opt_f(pb.get("margin_rmse"), 3),
            "trust_80_acc_pct": _opt_f(bt80.get("accuracy_pct"), 2), "trust_80_cov_pct": _opt_f(bt80.get("coverage_pct"), 2),
        })

    # 2. First Half 1H v2 (promoted over 1H v1) + preserve existing 1H v1 / 1Q rows
    fh2_blk = v10b_res.get("first_half_v2") if isinstance(v10b_res.get("first_half_v2"), Mapping) else {}
    fh2_ls = fh2_blk.get("locked_splits") if isinstance(fh2_blk.get("locked_splits"), Mapping) else {}
    if fh2_ls:
        sp2 = {k: (fh2_ls.get(k) or {}).get("first_half_v2") or {} for k in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "pooled_2021_2027")}
        pl2 = sp2["pooled_2021_2027"]
        t2 = ((fh2_ls.get("pooled_2021_2027") or {}).get("decision_tiers_v2") or {})
        t80_2, t74_2 = t2.get("TRUST_80") or {}, t2.get("STRONG_74_plus") or {}
        period_rows.append({
            "key": "first_half_v2", "segment": "1H", "label": "HoopsLab 1H Starter-Dominance v2 (46f)", "is_benchmark": False,
            "cv_ll": _opt_f(sp2["cv_2021_2025"].get("log_loss"), 4), "cv_acc": _opt_f(sp2["cv_2021_2025"].get("accuracy_pct"), 2),
            "val25_ll": _opt_f(sp2["val_2025"].get("log_loss"), 4),
            "ho26_ll": _opt_f(sp2["holdout_2026"].get("log_loss"), 4), "ho26_acc": _opt_f(sp2["holdout_2026"].get("accuracy_pct"), 2),
            "oos27_ll": _opt_f(sp2["forward_2027"].get("log_loss"), 4), "oos27_acc": _opt_f(sp2["forward_2027"].get("accuracy_pct"), 2),
            "pooled_ll": _opt_f(pl2.get("log_loss"), 4), "pooled_acc": _opt_f(pl2.get("accuracy_pct"), 2),
            "wins_correct": _opt_i(pl2.get("wins_correct")), "n_decided": _opt_i(pl2.get("n_decided")),
            "margin_mae": _opt_f(pl2.get("margin_mae"), 3), "margin_rmse": _opt_f(pl2.get("margin_rmse"), 3),
            "delta_bps_vs_1h_v1": _opt_f(pl2.get("delta_bps_vs_1h_v1"), 2),
            "delta_wins_vs_1h_v1": _opt_i(pl2.get("delta_wins_vs_1h_v1")),
            "trust_80_acc_pct": _opt_f(t80_2.get("accuracy_pct"), 2), "trust_80_cov_pct": _opt_f(t80_2.get("coverage_pct"), 2),
            "trust_80_n": _opt_i(t80_2.get("n_decided")), "trust_80_wins": _opt_i(t80_2.get("wins")),
            "strong_74_acc_pct": _opt_f(t74_2.get("accuracy_pct"), 2), "strong_74_cov_pct": _opt_f(t74_2.get("coverage_pct"), 2),
        })
    period_rows.extend(dict(r) for r in base_period_rows)

    # 3. Totals O/U Ladder
    t_ls = v10c_res.get("locked_splits") if isinstance(v10c_res.get("locked_splits"), Mapping) else {}
    ref_v = v10c_res.get("referee_crew_g4_verdict") if isinstance(v10c_res.get("referee_crew_g4_verdict"), Mapping) else {}
    ou_open_25_27 = (t_ls.get("pooled_2025_2027") or {}).get("ou_vs_opening") or {}
    ou_close_21_27 = (t_ls.get("pooled_2021_2027") or {}).get("ou_vs_closing") or {}
    mkt_close_21_27 = (t_ls.get("pooled_2021_2027") or {}).get("market_blend_ou_vs_closing") or {}
    totals_ladder: List[Dict[str, Any]] = []
    for key, src_k, lbl, is_bench in (
        ("totals_v1_market", "totals_v1_market", "HoopsLab Totals v1 Market Hybrid (GP + Steam)", False),
        ("totals_v1", "totals_v1", "HoopsLab Totals v1 Fundamental (22f, Zero Odds + Refs)", False),
        ("vegas_closing_ou", "vegas_closing", "Vegas Closing O/U Total (Benchmark)", True),
        ("vegas_opening_ou", "vegas_opening", "Vegas Opening O/U Total", True),
        ("league_pit_total", "league_pit_baseline", "League PIT Rolling Avg Total", True),
    ):
        sp_map = {s: (t_ls.get(s) or {}).get(src_k) or {} for s in ("cv_2021_2025", "val_2025", "holdout_2026_tr2025", "oos_2027", "pooled_2025_2027", "pooled_2021_2027")}
        pl = sp_map["pooled_2021_2027"]
        if not pl and not sp_map["cv_2021_2025"]:
            continue
        row: Dict[str, Any] = {
            "key": key, "label": lbl, "is_benchmark": is_bench,
            "cv_mae": _opt_f(sp_map["cv_2021_2025"].get("mae"), 3), "cv_rmse": _opt_f(sp_map["cv_2021_2025"].get("rmse"), 3),
            "val25_mae": _opt_f(sp_map["val_2025"].get("mae"), 3),
            "ho26_mae": _opt_f(sp_map["holdout_2026_tr2025"].get("mae"), 3), "ho26_rmse": _opt_f(sp_map["holdout_2026_tr2025"].get("rmse"), 3),
            "oos27_mae": _opt_f(sp_map["oos_2027"].get("mae"), 3), "oos27_rmse": _opt_f(sp_map["oos_2027"].get("rmse"), 3),
            "pooled_2025_2027_mae": _opt_f(sp_map["pooled_2025_2027"].get("mae"), 3),
            "pooled_mae": _opt_f(pl.get("mae"), 3), "pooled_rmse": _opt_f(pl.get("rmse"), 3),
            "pooled_corr": _opt_f(pl.get("corr"), 4), "n_games": _opt_i(pl.get("n_games")),
            "delta_mae_vs_vegas": _opt_f(pl.get("delta_mae_vs_vegas"), 4),
            "delta_rmse_vs_vegas": _opt_f(pl.get("delta_rmse_vs_vegas"), 4),
        }
        if key == "totals_v1":
            ge5_open = ou_open_25_27.get("edge_ge_5pt") or {}
            ge5_close = ou_close_21_27.get("edge_ge_5pt") or ou_close_21_27.get("edge_ge_4pt") or {}
            row["ou_vs_opening_ge5_hit_pct"] = _opt_f(ge5_open.get("hit_rate_pct"), 2)
            row["ou_vs_opening_ge5_roi_pct"] = _opt_f(ge5_open.get("roi_110_pct"), 2)
            row["ou_ge5_open_pct"] = row["ou_vs_opening_ge5_hit_pct"]
            row["ou_ge5_open_roi_pct"] = row["ou_vs_opening_ge5_roi_pct"]
            row["ou_ge5_close_pct"] = _opt_f(ge5_close.get("hit_rate_pct"), 2)
            row["ou_vs_opening_all_hit_pct"] = _opt_f((ou_open_25_27.get("all") or {}).get("hit_rate_pct"), 2)
            row["ou_vs_closing_all_hit_pct"] = _opt_f((ou_close_21_27.get("all") or {}).get("hit_rate_pct"), 2)
            row["ref_crew_delta_mae_pooled"] = _opt_f((ref_v.get("pooled_2025_2027") or {}).get("delta_mae"), 4)
            row["note"] = f"{row['ou_ge5_open_pct']}% (+{row['ou_ge5_open_roi_pct']}% ROI) vs Open ≥5pt · 4/4 ref-crew win"
        elif key == "totals_v1_market":
            row["ou_vs_closing_all_hit_pct"] = _opt_f((mkt_close_21_27.get("all") or {}).get("hit_rate_pct"), 2)
            row["ou_vs_closing_ge2_hit_pct"] = _opt_f((mkt_close_21_27.get("edge_ge_2pt") or {}).get("hit_rate_pct"), 2)
            row["ou_vs_closing_ge2_roi_pct"] = _opt_f((mkt_close_21_27.get("edge_ge_2pt") or {}).get("roi_110_pct"), 2)
            row["note"] = "Beats Vegas Close (21–27, 25–27, 27 OOS)"
        totals_ladder.append(row)

    totals_ou_summary: Dict[str, Any] = {
        "ou_vs_opening_2025_2027": ou_open_25_27,
        "ou_vs_opening_2021_2027": (t_ls.get("pooled_2021_2027") or {}).get("ou_vs_opening") or {},
        "ou_vs_closing_2021_2027": ou_close_21_27,
        "market_blend_ou_vs_closing_2021_2027": mkt_close_21_27,
        "referee_crew_audit": ref_v,
    }

    # 4. Live DraftKings Player-Props Oracle & qSQ Tracking Summary
    props_oracle_summary: Dict[str, Any] = {
        "available": bool(props_snap and int(props_snap.get("games_count", 0) or 0) > 0),
        "date": props_snap.get("date"),
        "updated_at": props_snap.get("updated_at"),
        "source": str(props_snap.get("source") or "espn_draftkings_propbets_oracle"),
        "games_count": int(props_snap.get("games_count", 0) or 0),
        "ok_count": int(props_snap.get("ok_count", 0) or 0),
        "total_deduped_props": int(props_snap.get("total_deduped_props", 0) or 0),
        "total_athletes_with_props": int(props_snap.get("total_athletes_with_props", 0) or 0),
        "soft_scratches_count": int(props_snap.get("soft_scratches_count", 0) or 0),
        "minutes_restrictions_count": int(props_snap.get("minutes_restrictions_count", 0) or 0),
        "usage_bumps_count": int(props_snap.get("usage_bumps_count", 0) or 0),
        "soft_scratches": list(props_snap.get("soft_scratches") or [])[:12],
        "minutes_restrictions": list(props_snap.get("minutes_restrictions") or [])[:12],
        "daily_referees_games": int(((props_snap.get("daily_referees") or {}).get("games_count", 0)) or 0),
        "official_injury_report_ts": (props_snap.get("official_injury_report") or {}).get("latest_report_timestamp_et"),
        "qsq_tracking_source": str(tracking_snap.get("source") or "pbp_qsq_fallback"),
        "qsq_live_tracking_teams": int(tracking_snap.get("live_tracking_teams", 0) or 0),
    }

    return {
        "period_models_ladder": period_rows,
        "totals_ladder": totals_ladder,
        "totals_ou_summary": totals_ou_summary,
        "props_oracle_summary": props_oracle_summary,
    }
