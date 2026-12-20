"""Pure-stdlib Decision-Tree 80%+ tier evaluators for regular-season games & playoff series."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

from ml.decision_rules import evaluate_decision_tier, evaluate_decision_tier_v7

_RS_TIER_LABELS: Dict[str, str] = {
    "ULTRA_90": "ULTRA 90%+",
    "LOCK_85": "LOCK 85%+",
    "TRUST_80": "TRUST 80%+",
    "STRONG_74": "STRONG 74%+",
    "LEAN_66": "LEAN 66%+",
    "PASS": "PASS",
}

_RS_CUM_KEY: Dict[str, str] = {
    "ULTRA_90": "ULTRA_90",
    "LOCK_85": "LOCK_85",
    "TRUST_80": "TRUST_80_plus",
    "STRONG_74": "STRONG_74_plus",
    "LEAN_66": "LEAN_66_plus",
}

_RS_DEFAULT_OOT_ACC: Dict[str, Dict[str, float]] = {
    "pure_fundamental": {
        "ULTRA_90": 90.80,
        "LOCK_85": 86.40,
        "TRUST_80": 82.00,
        "STRONG_74": 76.40,
        "LEAN_66": 71.60,
        "PASS": 55.60,
    },
    "market_aware": {
        "ULTRA_90": 91.50,
        "LOCK_85": 86.90,
        "TRUST_80": 82.20,
        "STRONG_74": 76.50,
        "LEAN_66": 72.10,
        "PASS": 54.80,
    },
}

_SERIES_TIER_SPECS: Tuple[Tuple[str, str, float, float], ...] = (
    ("elite_lock_90", "ELITE LOCK 90%", 0.75, 90.38),
    ("lock_85", "LOCK 85%+", 0.70, 85.48),
    ("high_conviction_80", "CONVICTION 80%+", 0.65, 83.58),
)


def _lookup_rs_expected_acc(
    rules: Optional[Mapping[str, Any]], track_key: str, tier: str, *, use_v7: bool = False
) -> float:
    metrics = None
    if isinstance(rules, Mapping):
        metrics = (rules.get("v7_metrics") if use_v7 else None) or rules.get("metrics")
    if isinstance(metrics, Mapping):
        for split_key in ("pooled_2021_2027", "cv_2021_2025"):
            split_block = metrics.get(split_key)
            if not isinstance(split_block, Mapping):
                continue
            track_block = split_block.get(track_key)
            if not isinstance(track_block, Mapping):
                continue
            if tier in _RS_CUM_KEY:
                cum = track_block.get("cumulative_tiers") or {}
                row = cum.get(_RS_CUM_KEY[tier])
                if isinstance(row, Mapping) and row.get("accuracy_pct") is not None:
                    return round(float(row["accuracy_pct"]), 2)
            excl = track_block.get("exclusive_tiers") or {}
            row = excl.get(tier)
            if isinstance(row, Mapping) and row.get("accuracy_pct") is not None:
                return round(float(row["accuracy_pct"]), 2)
    return _RS_DEFAULT_OOT_ACC.get(track_key, _RS_DEFAULT_OOT_ACC["pure_fundamental"]).get(tier, 55.0)


def evaluate_game_decision_tier(
    *,
    p_v6: float,
    home_id: str,
    away_id: str,
    home_abbr: str,
    away_abbr: str,
    p_mkt: Optional[float] = None,
    p_hybrid: Optional[float] = None,
    expert_std: float = 0.0,
    stint_rapm_diff: float = 0.0,
    close_win_luck_diff: float = 0.0,
    b2b_diff: float = 0.0,
    total_missing_par: float = 0.0,
    home_prior_cont_played: float = 0.70,
    away_prior_cont_played: float = 0.70,
    rules: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate a single matchup via `decision_tree_80.json` and format a UI-ready DecisionTier."""
    use_market = p_mkt is not None
    p_ref = p_hybrid if (use_market and p_hybrid is not None) else p_v6
    pick_home_hint = float(p_ref) >= 0.5
    prior_cont = home_prior_cont_played if pick_home_hint else away_prior_cont_played

    ev = evaluate_decision_tier(
        p_v6=p_v6,
        p_mkt=p_mkt,
        p_hybrid=p_hybrid,
        expert_std=expert_std,
        stint_rapm_diff=stint_rapm_diff,
        close_win_luck_diff=close_win_luck_diff,
        b2b_diff=b2b_diff,
        total_missing_par=total_missing_par,
        prior_cont_played=prior_cont,
        rules=rules,
        track="auto",
    )

    track_key = str(ev["track"])
    tier = str(ev["tier"])
    pick_home = ev["pick_side"] == "home"
    pick_abbr = home_abbr if pick_home else away_abbr
    pick_tid = home_id if pick_home else away_id
    guards = ev.get("guards") or {}

    trap_flags: List[str] = []
    if not guards.get("stint_rapm_agrees", True):
        trap_flags.append("stint_rapm_disagrees")
    if use_market and not guards.get("model_market_agree", True):
        trap_flags.append("model_market_disagree")
    for flag_key in (
        "b2b_trap",
        "injury_chaos_trap",
        "expert_disagreement_trap",
        "close_win_luck_trap",
        "low_continuity_flag",
    ):
        if guards.get(flag_key, False):
            trap_flags.append(flag_key)

    agree_parts: List[str] = []
    if guards.get("stint_rapm_agrees", False):
        agree_parts.append("Stint-RAPM agrees")
    if use_market and guards.get("model_market_agree", False):
        agree_parts.append("Model + Market agree")
    if not guards.get("expert_disagreement_trap", False):
        agree_parts.append(f"Expert σ={expert_std * 100.0:.1f}pp")
    agreement = " · ".join(agree_parts) if agree_parts else "Mixed signals"

    expected_oot_acc = _lookup_rs_expected_acc(rules, track_key, tier)
    tier_desc = (
        ((rules or {}).get("tracks") or {}).get(track_key, {}).get("tiers", {}).get(tier, {}).get("description")
        if isinstance(rules, Mapping)
        else None
    )

    return {
        "tier": tier,
        "label": _RS_TIER_LABELS.get(tier, tier),
        "pick_team": pick_abbr,
        "pick_team_id": pick_tid,
        "pick_side": ev["pick_side"],
        "confidence": round(float(ev["win_prob_pick"]), 4),
        "win_prob_pick": round(float(ev["win_prob_pick"]), 4),
        "expected_oot_acc_pct": expected_oot_acc,
        "track": "market_aware" if track_key == "market_aware" else "fundamental",
        "tree_prob": round(float(ev["tree_p_correct"]), 4) if ev.get("tree_p_correct") is not None else None,
        "tree_p_correct": round(float(ev["tree_p_correct"]), 4) if ev.get("tree_p_correct") is not None else None,
        "tree_leaf_id": ev.get("tree_leaf_id"),
        "tree_path": ev.get("tree_path") or [],
        "trap_flags": trap_flags,
        "downgrade_reasons": ev.get("downgrade_reasons") or [],
        "agreement": agreement,
        "description": tier_desc or f"{_RS_TIER_LABELS.get(tier, tier)} ({'Market-Aware' if use_market else 'Pure Fundamental'})",
        "guards": guards,
    }


def evaluate_game_decision_tier_v7(
    *,
    p_v7: float,
    home_id: str,
    away_id: str,
    home_abbr: str,
    away_abbr: str,
    p_mkt: Optional[float] = None,
    p_hybrid: Optional[float] = None,
    sigma_i: Optional[float] = None,
    sigma_base: float = 13.7813,
    panel_std: float = 0.0,
    panel_unanimous: bool = True,
    stint_rapm_diff: float = 0.0,
    darko_240_net_diff: float = 0.0,
    ff_skill_mov_diff: float = 0.0,
    repl_savings_diff: float = 0.0,
    star_out_b2b_stack: float = 0.0,
    b2b_diff: float = 0.0,
    total_missing_par: float = 0.0,
    rules: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate a single matchup via Decision-Tree v2 (`decision_tree_80.json` `v7_tracks`) with ULTRA_90."""
    use_market = p_mkt is not None
    ev = evaluate_decision_tier_v7(
        p_v7=p_v7,
        p_mkt=p_mkt,
        p_hybrid=p_hybrid,
        sigma_i=sigma_i,
        sigma_base=sigma_base,
        panel_std=panel_std,
        panel_unanimous=panel_unanimous,
        stint_rapm_diff=stint_rapm_diff,
        darko_240_net_diff=darko_240_net_diff,
        ff_skill_mov_diff=ff_skill_mov_diff,
        repl_savings_diff=repl_savings_diff,
        star_out_b2b_stack=star_out_b2b_stack,
        b2b_diff=b2b_diff,
        total_missing_par=total_missing_par,
        rules=rules,
        track="auto",
    )

    track_key = str(ev["track"])
    tier = str(ev["tier"])
    pick_home = ev["pick_side"] == "home"
    pick_abbr = home_abbr if pick_home else away_abbr
    pick_tid = home_id if pick_home else away_id
    guards = ev.get("guards") or {}

    trap_flags: List[str] = []
    if not guards.get("stint_rapm_agrees", True):
        trap_flags.append("stint_rapm_disagrees")
    if not guards.get("darko_240_agrees", True):
        trap_flags.append("darko_240_disagrees")
    if not guards.get("ff_skill_agrees", True):
        trap_flags.append("ff_skill_disagrees")
    if use_market and not guards.get("model_market_agree", True):
        trap_flags.append("model_market_disagree")
    for flag_key in (
        "deep_bench_stack_trap",
        "b2b_trap",
        "injury_chaos_trap",
        "panel_disagreement_trap",
        "high_sigma_shootout_cap",
    ):
        if guards.get(flag_key, False):
            trap_flags.append(flag_key)

    agree_parts: List[str] = []
    if guards.get("darko_240_agrees", False) and guards.get("ff_skill_agrees", False) and guards.get("stint_rapm_agrees", False):
        agree_parts.append("DARKO + FF + Stint agree")
    else:
        if guards.get("darko_240_agrees", False):
            agree_parts.append("DARKO 240m agrees")
        if guards.get("ff_skill_agrees", False):
            agree_parts.append("FF Skill-MOV agrees")
        if guards.get("stint_rapm_agrees", False):
            agree_parts.append("Stint-RAPM agrees")
    if use_market and guards.get("model_market_agree", False):
        agree_parts.append("v7 + Market agree")
    if guards.get("low_sigma_boost_active", False):
        agree_parts.append("Low-σ boost")
    if not guards.get("panel_disagreement_trap", False):
        agree_parts.append(f"Panel σ={panel_std * 100.0:.1f}pp")
    agreement = " · ".join(agree_parts) if agree_parts else "Mixed signals"

    expected_oot_acc = _lookup_rs_expected_acc(rules, track_key, tier, use_v7=True)
    tier_desc = (
        ((rules or {}).get("v7_tracks") or {}).get(track_key, {}).get("tiers", {}).get(tier, {}).get("description")
        if isinstance(rules, Mapping)
        else None
    )

    return {
        "tier": tier,
        "label": _RS_TIER_LABELS.get(tier, tier),
        "pick_team": pick_abbr,
        "pick_team_id": pick_tid,
        "pick_side": ev["pick_side"],
        "confidence": round(float(ev["win_prob_pick"]), 4),
        "win_prob_pick": round(float(ev["win_prob_pick"]), 4),
        "conf_sigma": round(float(ev["conf_sigma"]), 4),
        "sigma_i": ev.get("sigma_i"),
        "sigma_ratio": ev.get("sigma_ratio"),
        "expected_oot_acc_pct": expected_oot_acc,
        "track": "market_aware" if track_key == "market_aware" else "fundamental",
        "rules_revision": 2,
        "tree_prob": round(float(ev["tree_p_correct"]), 4) if ev.get("tree_p_correct") is not None else None,
        "tree_p_correct": round(float(ev["tree_p_correct"]), 4) if ev.get("tree_p_correct") is not None else None,
        "tree_leaf_id": ev.get("tree_leaf_id"),
        "tree_path": ev.get("tree_path") or [],
        "trap_flags": trap_flags,
        "downgrade_reasons": ev.get("downgrade_reasons") or [],
        "agreement": agreement,
        "description": tier_desc or f"{_RS_TIER_LABELS.get(tier, tier)} ({'Market-Aware' if use_market else 'Pure Fundamental'})",
        "guards": guards,
    }


def evaluate_series_decision_tier(
    *,
    p_higher: float,
    higher_id: str,
    lower_id: str,
    higher_abbr: str,
    lower_abbr: str,
    stint_top7_rapm_diff: float,
    playoffs_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate a Best-of-7 playoff series via `playoffs_v3.json` `series_decision_tiers`."""
    p_h = max(1e-6, min(1.0 - 1e-6, float(p_higher)))
    pick_higher = p_h >= 0.5
    p_fav = p_h if pick_higher else (1.0 - p_h)
    sgn = 1.0 if pick_higher else -1.0
    stint_agrees = (sgn * float(stint_top7_rapm_diff)) > 0.0

    pick_abbr = higher_abbr if pick_higher else lower_abbr
    pick_tid = higher_id if pick_higher else lower_id
    pick_side = "higher" if pick_higher else "lower"

    tiers_meta = (
        (playoffs_metadata or {}).get("series_decision_tiers")
        if isinstance(playoffs_metadata, Mapping)
        else None
    )
    tiers_meta = tiers_meta if isinstance(tiers_meta, Mapping) else {}

    matched_tier = "PASS"
    matched_label = "TOSS-UP / PASS"
    expected_oot_acc: Optional[float] = None
    description = "Series probability below 65% selective lock threshold"
    trap_flags: List[str] = []
    downgrades: List[str] = []

    if not stint_agrees:
        trap_flags.append("stint_top7_disagrees")

    for tkey, default_label, default_min_p, default_acc in _SERIES_TIER_SPECS:
        spec = tiers_meta.get(tkey) if isinstance(tiers_meta.get(tkey), Mapping) else {}
        min_p = float(spec.get("min_series_prob", default_min_p))
        req_agree = bool(spec.get("require_stint_top7_agree", True))
        if p_fav >= min_p:
            if (not req_agree) or stint_agrees:
                matched_tier = tkey
                matched_label = default_label
                oot_block = spec.get("oot_2019_2025") or spec.get("pooled_2019_2026") or {}
                expected_oot_acc = round(float(oot_block.get("accuracy_pct", default_acc)), 2)
                description = str(spec.get("description") or f"P_series >= {min_p:.2f} & Stint Top-7 RAPM agrees")
                break
            downgrades.append(f"{tkey}:stint_top7_disagrees")

    if matched_tier == "PASS" and p_fav >= 0.65:
        prob_only = tiers_meta.get("prob_only_65") if isinstance(tiers_meta.get("prob_only_65"), Mapping) else {}
        oot_po = prob_only.get("pooled_2019_2026") or prob_only.get("oot_2019_2025") or {}
        matched_tier = "STRONG_74"
        matched_label = "STRONG 74%+"
        expected_oot_acc = round(float(oot_po.get("accuracy_pct", 78.82)), 2)
        description = "P_series >= 0.65 but 5v5 Stint Top-7 RAPM disagrees (downgraded from 80%+ lock)"

    agreement = (
        f"5v5 Stint Top-7 RAPM agrees ({stint_top7_rapm_diff:+.2f})"
        if stint_agrees
        else f"5v5 Stint Top-7 RAPM split ({stint_top7_rapm_diff:+.2f})"
    )

    return {
        "tier": matched_tier,
        "label": matched_label,
        "pick_team": pick_abbr,
        "pick_team_id": pick_tid,
        "pick_side": pick_side,
        "confidence": round(p_fav, 4),
        "win_prob_pick": round(p_fav, 4),
        "expected_oot_acc_pct": expected_oot_acc,
        "track": "playoff_series",
        "tree_prob": None,
        "tree_p_correct": None,
        "trap_flags": trap_flags,
        "downgrade_reasons": downgrades,
        "agreement": agreement,
        "description": description,
        "stint_top7_agrees": bool(stint_agrees),
    }
