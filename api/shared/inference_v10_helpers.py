"""Pure-stdlib HoopsLab v10 inference, Totals O/U, 2H Halftime, qSQ & Props Oracle helpers.

Strictly zero numpy/pandas/sklearn/scipy/pickle imports at runtime so pure-JSON
subprocess isolation holds across regseason_v10, regseason_v10_market, playoffs_v5,
first_half_v2, second_half_v1, totals_v1, and totals_v1_market with guaranteed
neutral-site odd symmetry (<= 1e-12) and Totals even symmetry (<= 1e-12).
"""

from __future__ import annotations

import math
import unicodedata
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from api.shared.contracts import (
    LinearBlock,
    ModelArtifact,
    PredictionRequest,
    SecondHalfRequest,
    SecondHalfResponse,
)
from api.shared.inference_v8_helpers import compute_shock_gate_weight_pure
from api.shared.storage import LocalStorageService
from api.shared.storage_v7_helpers import artifact_model_family, format_model_version

_SQRT_2 = math.sqrt(2.0)
_V10_SIGMA_FALLBACK = 13.4553

_VENUE_ZERO_ON_NEUTRAL_TOTALS = frozenset({
    "away_w2e", "home_w2e", "is_altitude_venue", "home_altitude",
    "abs_w2e_jetlag", "road_b2b_sum", "is_home_venue",
})
_EVEN_SYMMETRIC_PAIRS_TOTALS: Tuple[Tuple[str, str], ...] = (("home_b2b", "away_b2b"), ("home_w2e", "away_w2e"))
_VENUE_ZERO_ON_NEUTRAL_2H = frozenset({
    "altitude_shock", "east_to_west_tz_jetlag", "hca", "home_return_from_roadtrip",
    "is_home", "nat_tv_hca", "team_eb_hca", "team_eb_hca_strong",
    "travel_miles", "tz_delta", "west_to_east_tz_jetlag",
})


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(float(z) / _SQRT_2))


def _opt_f(val: Any, digits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        v = float(val)
        return round(v, digits) if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def is_market_hybrid_artifact_v10(artifact: Optional[ModelArtifact]) -> bool:
    """Return True if artifact is any v10/v8/v7/v6 market-hybrid model."""
    return artifact_model_family(artifact) in (
        "nba_regseason_v10_market", "nba_regseason_v8_market",
        "nba_regseason_v7_market", "nba_regseason_v6_market",
    )


def resolve_hybrid_base_version_v10(art_fam: str) -> str:
    """Return base pure-fundamental version ('v10'|'v8'|'v7'|'v6') for a market-hybrid family."""
    return {
        "nba_regseason_v10_market": "v10",
        "nba_regseason_v8_market": "v8",
        "nba_regseason_v6_market": "v6",
    }.get(art_fam, "v7")


def compute_v10_matchup_features(
    home_prof: Mapping[str, Any],
    away_prof: Mapping[str, Any],
    qsq_lg: Mapping[str, float],
    *,
    neutral: bool,
    series_prev_qsq_3p_luck_fb_diff: float = 0.0,
    series_prev_3p_lg_luck_diff: float = 0.0,
) -> Dict[str, float]:
    """Compute strictly neutral-antisymmetric v10 qSQ, Circadian, Playoffs v5 & 2H matchup features."""
    lg_r = float(qsq_lg.get("lg_rim_rate", 0.315532))
    lg_rex = float(qsq_lg.get("lg_rim_excess", -0.003951))
    if bool(home_prof.get("qsq_has_pbp", False)) and bool(away_prof.get("qsq_has_pbp", False)):
        h_rr, a_rr = float(home_prof.get("qsq_rim_rate", lg_r)), float(away_prof.get("qsq_rim_rate", lg_r))
        h_rex, a_rex = float(home_prof.get("qsq_opp_rim_fg_vs_exp", lg_rex)), float(away_prof.get("qsq_opp_rim_fg_vs_exp", lg_rex))
        qsq_rim_coll = (h_rr - lg_r) * (a_rex - lg_rex) - (a_rr - lg_r) * (h_rex - lg_rex)
        qsq_ng_zreg = float(home_prof.get("qsq_ng_zreg_drtg", 0.0)) - float(away_prof.get("qsq_ng_zreg_drtg", 0.0))
        qsq_trans_net = float(home_prof.get("qsq_trans_net", 0.0)) - float(away_prof.get("qsq_trans_net", 0.0))
    else:
        qsq_rim_coll, qsq_trans_net = 0.0, 0.0
        qsq_ng_zreg = float(home_prof.get("qsq_ng_zreg_drtg", home_prof.get("adj_zreg_drtg", 0.0))) - float(
            away_prof.get("qsq_ng_zreg_drtg", away_prof.get("adj_zreg_drtg", 0.0))
        )

    if neutral:
        home_ret_circ = 0.0
    else:
        cr_h = int(home_prof.get("consec_road", 0) or 0)
        h_tz = float(home_prof.get("home_tz", home_prof.get("tz_offset", -5.0)))
        min_tz, max_tz = float(home_prof.get("trip_min_tz", h_tz)), float(home_prof.get("trip_max_tz", h_tz))
        hrw = 1.0 if (cr_h >= 1 and min_tz <= h_tz - 1.0) else 0.0
        hrs = 1.0 if (cr_h >= 1 and min_tz >= h_tz and max_tz <= h_tz) else 0.0
        home_ret_circ = hrs - hrw

    qsq_3p_fb = (
        float(series_prev_qsq_3p_luck_fb_diff)
        if abs(float(series_prev_qsq_3p_luck_fb_diff)) > 1e-12
        else float(series_prev_3p_lg_luck_diff)
    )
    return {
        "qsq_ng_zreg_drtg_diff": qsq_ng_zreg,
        "qsq_rim_collision_ctr_diff": qsq_rim_coll,
        "home_return_circadian_net": home_ret_circ,
        "churn_adj_net_diff": float(home_prof.get("churn_adj_net", home_prof.get("adj_net", 0.0))) - float(away_prof.get("churn_adj_net", away_prof.get("adj_net", 0.0))),
        "trade_x_darko_gap_diff": float(home_prof.get("trade_x_darko_gap", 0.0)) - float(away_prof.get("trade_x_darko_gap", 0.0)),
        "qsq_trans_net_diff": qsq_trans_net,
        "series_prev_qsq_3p_luck_fb_diff": qsq_3p_fb,
        "adj_2h_3reg_net_diff": float(home_prof.get("adj_2h_3reg_net", home_prof.get("adj_net", 0.0))) - float(away_prof.get("adj_2h_3reg_net", away_prof.get("adj_net", 0.0))),
        "fast_2h_net_delta_diff": float(home_prof.get("fast_2h_net_delta", 0.0)) - float(away_prof.get("fast_2h_net_delta", 0.0)),
        "pace_2h_diff": float(home_prof.get("pace_2h", 49.5)) - float(away_prof.get("pace_2h", 49.5)),
    }


def score_v10_market_shock_blend(
    market_art: ModelArtifact, z_base: float, base_spread: float, hca_base: float,
    c_base: Dict[str, float], min_gp: float, market_home_prob: float, *,
    month: int, games_rem_min: float, total_missing_par: float, neutral: bool,
    eval_linear_fn: Callable[[Any, Dict[str, float], bool], Tuple[float, Dict[str, float]]],
    prob_to_spread_fn: Callable[[float, float], float],
    apply_link_fn: Callable[[float, Any], float],
) -> Tuple[float, float, float, float, Dict[str, float], Dict[str, float]]:
    """Pure-stdlib shock + April/Oct-Nov + PAR-gated blend for `regseason_v10_market.json`."""
    p_m = max(1e-6, min(1.0 - 1e-6, float(market_home_prob)))
    z_mkt = math.log(p_m / (1.0 - p_m))
    meta = market_art.metadata if isinstance(market_art.metadata, Mapping) else {}
    spec = meta.get("shock_gate_spec")
    sigma = float(market_art.sigma_margin or _V10_SIGMA_FALLBACK)

    if isinstance(spec, Mapping):
        sp_mkt = prob_to_spread_fn(p_m, float(spec.get("market_spread_probit_scale", 12.327625)))
        w_eff, gate_info = compute_shock_gate_weight_pure(
            z_base, z_mkt, min_gp, spec=spec, month=month, games_rem_min=games_rem_min, total_missing_par=total_missing_par,
        )
        z_blend = w_eff * float(z_base) + (1.0 - w_eff) * z_mkt
        spread_blend = w_eff * float(base_spread) + (1.0 - w_eff) * sp_mkt
        merged = {**c_base, "v10_shock_internal": w_eff * float(z_base), "v10_shock_market": (1.0 - w_eff) * z_mkt}
        return z_blend, spread_blend, sigma, (0.0 if neutral else hca_base), merged, gate_info

    gp_spec = meta.get("gp_stack_spec") or {}
    is_early = float(min_gp) <= float(gp_spec.get("gp_threshold", 20.0))
    m_feats = {
        "v10_logit_early": float(z_base) if is_early else 0.0, "market_logit_early": z_mkt if is_early else 0.0,
        "v10_logit_late": 0.0 if is_early else float(z_base), "market_logit_late": 0.0 if is_early else z_mkt,
    }
    z_blend, m_contribs = eval_linear_fn(market_art.linear, m_feats, neutral)
    spread_blend = (
        eval_linear_fn(market_art.margin_linear, m_feats, neutral)[0]
        if market_art.margin_linear is not None
        else prob_to_spread_fn(apply_link_fn(z_blend, market_art.link), sigma)
    )
    w0 = float(gp_spec.get("w_internal_early", 0.51) if is_early else gp_spec.get("w_internal_late", 0.44))
    gate_info = {"w_v8_eff": w0, "delta_z": abs(float(z_base) - z_mkt), "shock_mult": 1.0, "rem_frac": 0.0, "par_gate": 0.0}
    return z_blend, spread_blend, sigma, (0.0 if neutral else hca_base), {**c_base, **{k: v for k, v in m_contribs.items() if abs(v) > 1e-12}}, gate_info


def extract_ou_lines_from_game(
    source_game: Optional[Mapping[str, Any]], *, prefer_pretip: bool = True,
) -> Dict[str, Optional[float]]:
    """Extract normalized DraftKings close/current and opening Over/Under total lines."""
    if not isinstance(source_game, Mapping):
        return {"dk_over_under": None, "open_over_under": None}
    dk = source_game.get("draftkings")
    if isinstance(dk, Mapping) and dk.get("available"):
        return {
            "dk_over_under": _opt_f(dk.get("close_over_under") or dk.get("over_under"), 2),
            "open_over_under": _opt_f(dk.get("open_over_under"), 2),
        }
    odds = (source_game.get("pretip_odds") if prefer_pretip else None) or source_game.get("odds") or {}
    if isinstance(odds, Mapping) and odds.get("available"):
        return {"dk_over_under": _opt_f(odds.get("over_under"), 2), "open_over_under": _opt_f(odds.get("open_over_under"), 2)}
    return {"dk_over_under": None, "open_over_under": None}


def lookup_props_oracle(
    props_snap: Mapping[str, Any], home_id: str, away_id: str, *, neutral: bool = False,
) -> Tuple[Dict[str, Any], List[str]]:
    """Lookup DraftKings Player-Props Oracle alerts & officials for `(home_id, away_id)`."""
    empty: Dict[str, Any] = {
        "available": False, "props_count": 0, "props_par_adjustment_pts": 0.0,
        "props_implied_total_signal": 0.0, "soft_scratches": [], "minutes_restrictions": [], "usage_bumps": [],
    }
    if not isinstance(props_snap, Mapping):
        return empty, []
    games_raw = props_snap.get("games_list")
    if not isinstance(games_raw, list):
        g_obj = props_snap.get("games")
        games_raw = (
            [v for v in g_obj.values() if isinstance(v, Mapping)] if isinstance(g_obj, Mapping)
            else ([v for v in g_obj if isinstance(v, Mapping)] if isinstance(g_obj, list) else [])
        )
    matched: Optional[Mapping[str, Any]] = None
    flipped = False
    for g in games_raw:
        if not isinstance(g, Mapping):
            continue
        gh, ga = str(g.get("home_team") or "").strip().lower(), str(g.get("away_team") or "").strip().lower()
        if gh == home_id and ga == away_id:
            matched, flipped = g, False
            break
        if gh == away_id and ga == home_id and matched is None:
            matched, flipped = g, True

    officials = [str(o) for o in (matched.get("officials") or []) if str(o).strip()] if matched is not None else []
    if not officials and isinstance(props_snap.get("daily_referees"), Mapping):
        for rg in props_snap["daily_referees"].get("games") or []:
            if isinstance(rg, Mapping) and {str(rg.get("home_team") or "").lower(), str(rg.get("away_team") or "").lower()} == {home_id, away_id}:
                officials = [str(o) for o in (rg.get("officials") or []) if str(o).strip()]
                break
    if matched is None:
        return empty, officials

    par_adj = float(matched.get("props_par_adjustment_pts", 0.0) or 0.0)
    if flipped:
        par_adj = -par_adj
    _ = neutral
    return {
        "available": bool(matched.get("ok", True)) and int(matched.get("deduped_props_count", 0) or 0) > 0,
        "props_count": int(matched.get("deduped_props_count", 0) or 0),
        "props_par_adjustment_pts": round(par_adj, 3),
        "props_implied_total_signal": round(float(matched.get("props_implied_total_signal", 0.0) or 0.0), 2),
        "soft_scratches": list(matched.get("soft_scratches") or []),
        "minutes_restrictions": list(matched.get("minutes_restrictions") or []),
        "usage_bumps": list(matched.get("usage_bumps") or []),
    }, officials


def lookup_enrichment_ou_and_officials(
    enrichment_snap: Mapping[str, Any], home_id: str, away_id: str,
) -> Tuple[Optional[float], Optional[float], List[str]]:
    """Lookup symmetric DK O/U lines and assigned officials for `(home_id, away_id)`."""
    if not isinstance(enrichment_snap, Mapping):
        return None, None, []
    g_obj = enrichment_snap.get("games")
    recs = list(g_obj.values()) if isinstance(g_obj, Mapping) else (g_obj if isinstance(g_obj, list) else [])
    matched: Optional[Mapping[str, Any]] = None
    for rec in recs:
        if not isinstance(rec, Mapping):
            continue
        rh, ra = str(rec.get("home_team") or "").strip().lower(), str(rec.get("away_team") or "").strip().lower()
        if rh == home_id and ra == away_id:
            matched = rec
            break
        if rh == away_id and ra == home_id and matched is None:
            matched = rec
    if matched is None:
        return None, None, []
    ou = extract_ou_lines_from_game(matched, prefer_pretip=True)
    return ou["dk_over_under"], ou["open_over_under"], [str(o) for o in (matched.get("officials") or []) if str(o).strip()]


def compute_ref_crew_fta_resid(officials: Sequence[str], ref_map: Mapping[str, Mapping[str, Any]]) -> float:
    """Compute average empirical-Bayes referee crew FTA residual (strictly even symmetric)."""
    if not officials or not ref_map:
        return 0.0
    lower_map = {str(k).strip().lower(): v for k, v in ref_map.items() if isinstance(v, Mapping)}
    vals: List[float] = []
    for raw_name in officials:
        rec = lower_map.get(str(raw_name or "").strip().lower())
        if rec is not None and rec.get("fta_resid") is not None:
            try:
                vals.append(float(rec["fta_resid"]))
            except (TypeError, ValueError):
                continue
    return (sum(vals) / len(vals)) if vals else 0.0


def _fallback_totals_team_state(prof: Mapping[str, Any], lg: Mapping[str, float]) -> Dict[str, float]:
    t10 = prof.get("totals_v10")
    if isinstance(t10, Mapping) and "non_gt_ortg" in t10:
        return {str(k): float(v) for k, v in t10.items() if v is not None}
    adj_o, adj_d = float(prof.get("adj_ortg", 114.0)) - 114.0, float(prof.get("adj_drtg", 114.0)) - 114.0
    pace_c = float(prof.get("pace", 99.5)) - 99.5
    return {
        "gp": float(prof.get("gp", 25.0) or 25.0),
        "non_gt_ortg": float(prof.get("non_gt_adj_ortg", adj_o)), "non_gt_drtg": float(prof.get("non_gt_adj_drtg", adj_d)),
        "zreg_drtg": float(prof.get("adj_zreg_drtg", adj_d)), "churn_adj_drtg": float(prof.get("churn_adj_drtg", adj_d)),
        "raw_ortg": adj_o, "raw_drtg": adj_d, "fast_ortg": float(prof.get("non_gt_adj_ortg", adj_o)),
        "fast_drtg": float(prof.get("non_gt_adj_drtg", adj_d)), "pace_eff": pace_c, "fast_pace_eff": pace_c,
        "roster_true_ft_skill": float(prof.get("roster_true_ft_skill", lg.get("lg_ft", 0.78))), "off_3p_luck": 0.0,
        "orb_def": float(prof.get("def_orb_allowed_pct", lg.get("lg_orb", 0.255))),
        "tov_def": float(prof.get("opp_tov_pct", lg.get("lg_tov", 0.134))),
        "missing_orapm": 0.5 * float(prof.get("missing_par", 0.0)), "missing_drapm": 0.25 * float(prof.get("missing_par", 0.0)),
        "active_orapm": float(prof.get("darko_240_orapm", 0.5 * float(prof.get("adj_net", 0.0)))),
        "active_drapm": float(prof.get("darko_240_drapm", 0.5 * float(prof.get("adj_net", 0.0)))),
    }


def _eval_even_linear_block(block: Any, features: Mapping[str, float], *, neutral: bool = False) -> Tuple[float, Dict[str, float]]:
    """Pure-stdlib even-symmetric linear evaluator matching `ml.totals_model._eval_even_linear_block`."""
    if isinstance(block, LinearBlock):
        feats, coefs, means, stds, score = block.features, block.coef, block.mean, block.std, float(block.intercept)
    else:
        feats = list(block.get("features") or [])
        coefs, means, stds = [float(x) for x in (block.get("coef") or [])], [float(x) for x in (block.get("mean") or [])], [float(x) for x in (block.get("std") or [])]
        score = float(block.get("intercept", 0.0))
    contribs: Dict[str, float] = {}
    if not neutral:
        for fn, c, m, s in zip(feats, coefs, means, stds):
            ck = float(c) * ((float(features.get(fn, m)) - float(m)) / (float(s) if abs(float(s)) > 1e-12 else 1.0))
            score += ck
            contribs[fn] = ck
        return score, contribs
    slopes = {fn: float(c) / (float(s) if abs(float(s)) > 1e-12 else 1.0) for fn, c, s in zip(feats, coefs, stds)}
    m_map, handled = {fn: float(m) for fn, m in zip(feats, means)}, set()
    for hk, ak in _EVEN_SYMMETRIC_PAIRS_TOTALS:
        if hk in slopes or ak in slopes:
            w_sym, m_sym = 0.5 * (slopes.get(hk, 0.0) + slopes.get(ak, 0.0)), 0.5 * (m_map.get(hk, 0.0) + m_map.get(ak, 0.0))
            for k in (hk, ak):
                if k in slopes:
                    ck = w_sym * ((0.0 if k in _VENUE_ZERO_ON_NEUTRAL_TOTALS else float(features.get(k, m_sym))) - m_sym)
                    score += ck
                    contribs[k] = ck
                    handled.add(k)
    for fn in feats:
        if fn not in handled:
            ck = slopes[fn] * ((0.0 if fn in _VENUE_ZERO_ON_NEUTRAL_TOTALS else float(features.get(fn, m_map[fn]))) - m_map[fn])
            score += ck
            contribs[fn] = ck
    return score, contribs


def evaluate_ou_tier_pure(edge_vs_market: Optional[float], *, tier_rules: Optional[Mapping[str, Any]] = None) -> Tuple[str, str]:
    """Return `(ou_pick, ou_tier)` from edge vs market O/U line."""
    if edge_vs_market is None or not math.isfinite(float(edge_vs_market)):
        return "PASS", "PASS"
    e, rules = float(edge_vs_market), tier_rules or {}
    st, lt = float(rules.get("strong_edge_pts", 4.0)), float(rules.get("lean_edge_pts", 2.0))
    if e >= st:
        return "OVER", "STRONG_OVER"
    if e >= lt:
        return "OVER", "LEAN_OVER"
    if e <= -st:
        return "UNDER", "STRONG_UNDER"
    if e <= -lt:
        return "UNDER", "LEAN_UNDER"
    return "PASS", "PASS"


def compute_totals_features_pure(
    home_prof: Mapping[str, Any], away_prof: Mapping[str, Any], tot_lg: Mapping[str, float], *,
    h_rest: float, a_rest: float, h_3in4: float, a_3in4: float, is_national_tv: bool, ref_crew_fta_resid: float,
) -> Dict[str, float]:
    """Build strictly EVEN-SYMMETRIC 22-feature vector for `totals_v1.json` & `totals_v1_market.json`."""
    hs, as_ = _fallback_totals_team_state(home_prof, tot_lg), _fallback_totals_team_state(away_prof, tot_lg)
    ho, ao, hd, ad = float(hs["non_gt_ortg"]), float(as_["non_gt_ortg"]), float(hs["zreg_drtg"]), float(as_["zreg_drtg"])
    hp, ap = float(hs["pace_eff"]), float(as_["pace_eff"])
    ng_o_sum = ho + ao
    fast_eff = float(hs["fast_ortg"]) + float(as_["fast_ortg"]) + float(hs["fast_drtg"]) + float(as_["fast_drtg"])
    ltov, lorb, lft = float(tot_lg.get("lg_tov", 0.134)), float(tot_lg.get("lg_orb", 0.255)), float(tot_lg.get("lg_ft", 0.78))
    lg_avg = float(tot_lg.get("league_season_avg_total_pit", 225.7157))
    return {
        "league_season_avg_total_pit": lg_avg, "min_gp": min(float(hs.get("gp", 25.0)), float(as_.get("gp", 25.0))),
        "non_gt_ortg_sum": ng_o_sum, "zreg_drtg_sum": hd + ad, "expected_pace_sum": hp + ap, "pace_min": min(hp, ap),
        "lg_total_fast_delta": float(tot_lg.get("lg_total_fast", lg_avg)) - lg_avg,
        "churn_drtg_sum": float(hs["churn_adj_drtg"]) + float(as_["churn_adj_drtg"]),
        "raw_ortg_sum": float(hs["raw_ortg"]) + float(as_["raw_ortg"]),
        "fast_eff_sum_delta": fast_eff - (ng_o_sum + float(hs["non_gt_drtg"]) + float(as_["non_gt_drtg"])),
        "fast_pace_delta_sum": (float(hs["fast_pace_eff"]) - hp) + (float(as_["fast_pace_eff"]) - ap),
        "pace_diff_abs": abs(hp - ap),
        "roster_true_ft_skill_sum": (float(hs["roster_true_ft_skill"]) - lft) + (float(as_["roster_true_ft_skill"]) - lft),
        "off_3p_luck_sum": float(hs["off_3p_luck"]) + float(as_["off_3p_luck"]),
        "combined_def_orb_rate": (float(hs["orb_def"]) - lorb) + (float(as_["orb_def"]) - lorb),
        "combined_def_tov_rate": (float(hs["tov_def"]) - ltov) + (float(as_["tov_def"]) - ltov),
        "missing_orapm_sum": float(hs["missing_orapm"]) + float(as_["missing_orapm"]),
        "missing_drapm_sum": float(hs["missing_drapm"]) + float(as_["missing_drapm"]),
        "active_orapm_sum": float(hs["active_orapm"]) + float(as_["active_orapm"]),
        "active_drapm_sum": float(hs["active_drapm"]) + float(as_["active_drapm"]),
        "rest_sum_capped": min(4.0, max(0.0, float(h_rest))) + min(4.0, max(0.0, float(a_rest))),
        "is_3in4_sum": float(h_3in4) + float(a_3in4), "is_national_tv": 1.0 if bool(is_national_tv) else 0.0,
        "ref_crew_fta_resid": float(ref_crew_fta_resid),
    }


def score_totals_payload(
    *, storage: LocalStorageService, home_prof: Mapping[str, Any], away_prof: Mapping[str, Any],
    h_rest: float, a_rest: float, h_3in4: float, a_3in4: float, is_national_tv: bool, neutral: bool,
    market_ou: Optional[float], open_ou: Optional[float], officials: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """Score `totals_v1.json` + optional `totals_v1_market.json` with exact EVEN symmetry <= 1e-12."""
    art_fund = storage.load_model_artifact("totals")
    if art_fund is None:
        return None
    art_mkt = storage.load_model_artifact("totals_market")
    v10_base = storage.get_v10_baselines()
    tot_lg = v10_base["totals_baselines"]
    ref_resid = compute_ref_crew_fta_resid(officials, v10_base["totals_referees"])

    feats_ab = compute_totals_features_pure(
        home_prof, away_prof, tot_lg, h_rest=h_rest, a_rest=a_rest, h_3in4=h_3in4, a_3in4=a_3in4,
        is_national_tv=is_national_tv, ref_crew_fta_resid=ref_resid,
    )
    meta_f = art_fund.metadata if isinstance(art_fund.metadata, Mapping) else {}
    lg_avg = float(feats_ab.get("league_season_avg_total_pit", meta_f.get("default_league_avg_total", 225.7157)))
    sigma_tot = max(1.0, float(art_fund.sigma_margin or 18.3126))
    cal_key = "neutral" if neutral else "home"
    cal_f = art_fund.calibration.get(cal_key)
    cal_int = float(cal_f.intercept) if cal_f is not None else 0.0
    cal_temp = max(1e-6, float(cal_f.temp)) if cal_f is not None else 1.0

    resid_ab, _ = _eval_even_linear_block(art_fund.linear, feats_ab, neutral=neutral)
    if neutral:
        feats_ba = compute_totals_features_pure(
            away_prof, home_prof, tot_lg, h_rest=a_rest, a_rest=h_rest, h_3in4=a_3in4, a_3in4=h_3in4,
            is_national_tv=is_national_tv, ref_crew_fta_resid=ref_resid,
        )
        resid_ba, _ = _eval_even_linear_block(art_fund.linear, feats_ba, neutral=True)
        pred_resid = 0.5 * (resid_ab + resid_ba) + cal_int
    else:
        pred_resid = resid_ab + cal_int
    pred_total = lg_avg + pred_resid

    mkt_hyb_total: Optional[float] = None
    if market_ou is not None and math.isfinite(float(market_ou)):
        mkt_val = float(market_ou)
        edge: Optional[float] = pred_total - mkt_val
        over_prob = max(1e-6, min(1.0 - 1e-6, _norm_cdf(edge / (sigma_tot * cal_temp))))
        under_prob = 1.0 - over_prob
        ou_pick, ou_tier = evaluate_ou_tier_pure(edge, tier_rules=meta_f.get("ou_tier_rules"))
        if art_mkt is not None:
            meta_m = art_mkt.metadata if isinstance(art_mkt.metadata, Mapping) else {}
            mkt_resid = mkt_val - lg_avg
            mv_clip = float(meta_m.get("ou_move_clip", 10.0))
            raw_mv = (mkt_val - float(open_ou)) if (open_ou is not None and math.isfinite(float(open_ou))) else 0.0
            ou_mv = max(-mv_clip, min(mv_clip, raw_mv))
            ie = 1.0 if float(feats_ab.get("min_gp", 30.0)) <= float(meta_m.get("gp_threshold", 20.0)) else 0.0
            il = 1.0 - ie
            hyb_resid, _ = _eval_even_linear_block(art_mkt.linear, {
                "model_resid_early": ie * pred_resid, "market_resid_early": ie * mkt_resid,
                "model_resid_late": il * pred_resid, "market_resid_late": il * mkt_resid, "ou_move": ou_mv,
            }, neutral=neutral)
            cal_m = art_mkt.calibration.get(cal_key)
            mkt_hyb_total = lg_avg + hyb_resid + (float(cal_m.intercept) if cal_m is not None else 0.0)
    else:
        mkt_val, edge, over_prob, under_prob, ou_pick, ou_tier = None, None, 0.5, 0.5, "PASS", "PASS"

    return {
        "predicted_total": pred_total if neutral else round(pred_total, 2),
        "sigma_total": round(sigma_tot, 2),
        "market_ou": round(mkt_val, 2) if mkt_val is not None else None,
        "open_ou": round(float(open_ou), 2) if (open_ou is not None and math.isfinite(float(open_ou))) else None,
        "market_hybrid_total": ((mkt_hyb_total if neutral else round(mkt_hyb_total, 2)) if mkt_hyb_total is not None else None),
        "over_prob": over_prob if neutral else round(over_prob, 4),
        "under_prob": under_prob if neutral else round(under_prob, 4),
        "edge_vs_market": ((edge if neutral else round(edge, 2)) if edge is not None else None),
        "ou_pick": ou_pick, "ou_tier": ou_tier, "ref_crew_fta_resid": round(ref_resid, 4),
        "model_version": format_model_version(art_fund, "regseason"),
    }


def build_qsq_profile_payload(
    home_prof: Mapping[str, Any], away_prof: Mapping[str, Any],
    features: Mapping[str, float], tracking_snap: Mapping[str, Any],
) -> Dict[str, Any]:
    """Build UI-ready `qsq_profile` card payload for `PredictionResponse`."""
    src = str(tracking_snap.get("source") or "pbp_qsq_pit")
    if bool(home_prof.get("tracking_available")) or bool(away_prof.get("tracking_available")):
        src = "nba_tracking_plus_pbp_qsq"
    return {
        "home_qsq_off_pps": round(float(home_prof.get("qsq_off_pps", 1.074)), 4),
        "away_qsq_off_pps": round(float(away_prof.get("qsq_off_pps", 1.074)), 4),
        "home_qsq_def_pps": round(float(home_prof.get("qsq_def_pps", 1.074)), 4),
        "away_qsq_def_pps": round(float(away_prof.get("qsq_def_pps", 1.074)), 4),
        "home_qsq_net": round(float(home_prof.get("qsq_net", 0.0)), 4),
        "away_qsq_net": round(float(away_prof.get("qsq_net", 0.0)), 4),
        "qsq_rim_collision": round(float(features.get("qsq_rim_collision_ctr_diff", 0.0)), 5),
        "home_return_circadian_net": round(float(features.get("home_return_circadian_net", 0.0)), 2),
        "source": src,
    }


def norm_player_token(raw: str) -> str:
    """Normalize player name/ID token (ASCII lowercase, punctuation & suffix stripped)."""
    s = unicodedata.normalize("NFKD", str(raw or "")).encode("ascii", "ignore").decode("ascii")
    s = " ".join(s.replace(".", " ").replace("-", " ").replace("'", "").lower().split())
    for sfx in (" jr", " sr", " iii", " ii", " iv"):
        if s.endswith(sfx):
            s = s[: -len(sfx)].strip()
    return s


def extract_props_miss_weights(
    props_oracle: Mapping[str, Any], home_id: str, away_id: str,
) -> Tuple[Dict[str, float], Dict[str, float], List[Dict[str, Any]]]:
    """Convert Props Oracle soft-scratches & minutes caps into per-team miss-weight overrides."""
    h_w: Dict[str, float] = {}
    a_w: Dict[str, float] = {}
    notes: List[Dict[str, Any]] = []
    if not isinstance(props_oracle, Mapping) or not props_oracle.get("available"):
        return h_w, a_w, notes

    def _put(tid: str, pid: str, name: str, weight: float, kind: str, detail: str) -> None:
        w = max(0.0, min(1.0, float(weight)))
        if w < 0.15:
            return
        target = h_w if tid == home_id else (a_w if tid == away_id else None)
        if target is None:
            return
        for tok in (pid, name):
            nt = norm_player_token(tok)
            if nt:
                target[nt] = max(target.get(nt, 0.0), w)
        notes.append({"team_id": tid, "name": name or pid, "kind": kind, "miss_weight": round(w, 3), "detail": detail})

    for item in props_oracle.get("soft_scratches") or []:
        if not isinstance(item, Mapping):
            continue
        tid = str(item.get("team_id") or "").strip().lower()
        w = float(item.get("suggested_miss_prob", item.get("incremental_miss_prob", 0.45)) or 0.45)
        _put(tid, str(item.get("player_id") or ""), str(item.get("name") or ""), max(0.35, w), "SOFT_SCRATCH", f"Missing DK pts prop ({int(round(w * 100))}% sit wt)")

    for item in props_oracle.get("minutes_restrictions") or []:
        if not isinstance(item, Mapping):
            continue
        tid = str(item.get("team_id") or "").strip().lower()
        scale = float(item.get("effective_par_scale", item.get("minutes_ratio", 1.0)) or 1.0)
        if scale < 0.80:
            w = max(0.0, min(0.85, 1.0 - scale))
            imp_m = item.get("implied_minutes")
            s_mpg = item.get("season_mpg")
            det = f"{imp_m:.1f}m vs {s_mpg:.1f}m" if (imp_m is not None and s_mpg is not None) else f"{int(round(scale * 100))}% mins"
            _put(tid, str(item.get("player_id") or ""), str(item.get("name") or ""), w, "MINUTES_CAP", det)

    return h_w, a_w, notes


def build_v10_response_extras(
    *, storage: LocalStorageService, req: PredictionRequest, home_id: str, away_id: str,
    home_prof: Mapping[str, Any], away_prof: Mapping[str, Any], ctx_ab: Mapping[str, Any],
    disable_market: bool = False, props_oracle_override: Optional[Dict[str, Any]] = None,
    props_applied_notes: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """Build `(totals, qsq_profile, props_oracle)` additive fields for `PredictionResponse`."""
    props_snap = storage.get_player_props_snapshot()
    tracking_snap = storage.get_nba_tracking_qsq_snapshot()
    if props_oracle_override is not None:
        props_oracle, props_refs = dict(props_oracle_override), []
    else:
        props_oracle, props_refs = lookup_props_oracle(props_snap, home_id, away_id, neutral=req.neutral)
    if props_applied_notes is not None:
        props_oracle["auto_applied"] = len(props_applied_notes) > 0
        props_oracle["applied_adjustments"] = list(props_applied_notes)
    else:
        props_oracle.setdefault("auto_applied", False)
        props_oracle.setdefault("applied_adjustments", [])
    mkt_ou, op_ou, officials = req.market_ou, req.open_ou, list(req.officials or [])
    if not disable_market and (mkt_ou is None or not officials):
        enr_ou, enr_open, enr_refs = lookup_enrichment_ou_and_officials(storage.get_slate_enrichment_snapshot(), home_id, away_id)
        if mkt_ou is None and not req.neutral:
            mkt_ou = enr_ou
        if op_ou is None and not req.neutral:
            op_ou = enr_open
        if not officials:
            officials = props_refs or enr_refs
    f_ab = ctx_ab["features"]
    h_rest = float(2 if req.home_rest_days is None else req.home_rest_days)
    a_rest = float(2 if req.away_rest_days is None else req.away_rest_days)
    is_3_diff = float(f_ab.get("is_3in4_diff", 0.0))
    totals = score_totals_payload(
        storage=storage, home_prof=home_prof, away_prof=away_prof, h_rest=h_rest, a_rest=a_rest,
        h_3in4=1.0 if (bool(home_prof.get("is_3in4", False)) or is_3_diff > 0.5) else 0.0,
        a_3in4=1.0 if (bool(away_prof.get("is_3in4", False)) or is_3_diff < -0.5) else 0.0,
        is_national_tv=bool(req.is_national_tv), neutral=req.neutral,
        market_ou=mkt_ou, open_ou=op_ou, officials=officials,
    )
    return totals, build_qsq_profile_payload(home_prof, away_prof, f_ab, tracking_snap), props_oracle


def _eval_2h_tier(
    win_prob_2h_home: float, *, tier_rules: Mapping[str, Mapping[str, Any]],
    prior_mu_home: float, margin_1h: float, b2b_diff: float, total_missing_par: float,
) -> str:
    p = max(1e-6, min(1.0 - 1e-6, float(win_prob_2h_home)))
    pick_home = p >= 0.5
    sgn, conf = (1.0 if pick_home else -1.0), (p if pick_home else (1.0 - p))
    pr_ok, rb_ok = (sgn * float(prior_mu_home)) >= 0.0, (sgn * (-float(margin_1h))) >= 0.0
    b2b_trap, miss_par = (sgn * float(b2b_diff)) > 0.5, max(0.0, float(total_missing_par))
    for tname in ("TRUST_80", "STRONG_74", "LEAN_66"):
        spec = tier_rules.get(tname)
        if not isinstance(spec, Mapping) or conf < float(spec.get("min_conf", 1.0)):
            continue
        if spec.get("require_prior_agree", False) and not pr_ok:
            continue
        if spec.get("require_prior_or_rubber_support", False) and not (pr_ok or rb_ok):
            continue
        if spec.get("forbid_b2b_trap", False) and b2b_trap:
            continue
        if spec.get("max_total_missing_par") is not None and miss_par > float(spec["max_total_missing_par"]):
            continue
        return tname
    return "PASS"


def evaluate_second_half_pure(
    req: SecondHalfRequest, *, storage: LocalStorageService,
    build_ctx_fn: Callable[..., Dict[str, Any]],
    eval_linear_fn: Callable[[Any, Dict[str, float], bool], Tuple[float, Dict[str, float]]],
    apply_link_fn: Callable[[float, Any], float],
) -> SecondHalfResponse:
    """Evaluate `second_half_v1.json` in pure stdlib with exact neutral ODD symmetry <= 1e-12."""
    from api.app.exceptions import TeamNotFoundError, ValidationError

    home_id, away_id = storage.resolve_team_id(req.home_team), storage.resolve_team_id(req.away_team)
    if not home_id:
        raise TeamNotFoundError(req.home_team)
    if not away_id:
        raise TeamNotFoundError(req.away_team)
    if home_id == away_id:
        raise ValidationError("home_team and away_team must be different teams")

    profiles = storage.get_team_profiles()
    home_prof, away_prof = profiles[home_id], profiles[away_id]
    art = storage.load_model_artifact("second_half")
    pred_req_ab = PredictionRequest(
        home_team=home_id, away_team=away_id, mode="regseason", neutral=req.neutral,
        home_rest_days=req.home_rest_days, away_rest_days=req.away_rest_days,
        home_b2b=req.home_b2b, away_b2b=req.away_b2b,
        home_out_players=list(req.home_out_players), away_out_players=list(req.away_out_players),
        is_national_tv=req.is_national_tv,
    )
    ctx_ab = build_ctx_fn(home_prof, away_prof, pred_req_ab, storage)
    m1h = float(req.margin_1h)
    live_ab = {
        "margin_1h": m1h, "margin_1h_tanh12": math.tanh(m1h / 12.0),
        "ht_3p_luck_diff": float(req.ht_3p_luck_diff), "ht_xefg_qual_diff": float(req.ht_xefg_qual_diff),
        "ht_orb_diff": float(req.ht_orb_diff), "ht_q3_poss_home": float(req.ht_q3_poss_home),
        "ht_ft_luck_diff": float(req.ht_ft_luck_diff), "ht_foul_trouble_diff": float(req.ht_foul_trouble_diff),
    }

    def _score_one(ctx: Mapping[str, Any], live_f: Mapping[str, float], neutral: bool) -> Tuple[float, float, float]:
        feats = {**ctx["features"], **live_f}
        if neutral:
            for k in _VENUE_ZERO_ON_NEUTRAL_2H:
                if k in feats:
                    feats[k] = 0.0
        if art is None:
            sig = 10.58
            mu = 0.5 * float(feats.get("adj_net_diff", 0.0)) - 0.12 * float(live_f["margin_1h"]) + (0.0 if neutral else 1.1)
            return mu / sig, mu, sig
        z_raw, _ = eval_linear_fn(art.linear, feats, neutral)
        cal = art.calibration.get("neutral" if neutral else "home")
        temp = max(1e-6, float(cal.temp)) if cal else 1.0
        z_cal = (z_raw + (0.0 if neutral else (float(cal.intercept) if cal else 0.0))) / temp
        sig = max(1.0, float(art.sigma_margin or 10.58))
        mu = eval_linear_fn(art.margin_linear, feats, neutral)[0] if art.margin_linear is not None else z_cal * sig / (1.702 if art.link == "logit" else 1.0)
        return z_cal, mu, sig

    if req.neutral:
        pred_req_ba = PredictionRequest(
            home_team=away_id, away_team=home_id, mode="regseason", neutral=True,
            home_rest_days=req.away_rest_days, away_rest_days=req.home_rest_days,
            home_b2b=req.away_b2b, away_b2b=req.home_b2b,
            home_out_players=list(req.away_out_players), away_out_players=list(req.home_out_players),
            is_national_tv=req.is_national_tv,
        )
        ctx_ba = build_ctx_fn(away_prof, home_prof, pred_req_ba, storage)
        z_ab, mu_ab, sig_ab = _score_one(ctx_ab, live_ab, True)
        z_ba, mu_ba, sig_ba = _score_one(ctx_ba, {k: -float(v) for k, v in live_ab.items()}, True)
        z_2h, mu_2h, sigma_2h = 0.5 * (z_ab - z_ba), 0.5 * (mu_ab - mu_ba), 0.5 * (sig_ab + sig_ba)
    else:
        z_2h, mu_2h, sigma_2h = _score_one(ctx_ab, live_ab, False)

    p_2h_home = apply_link_fn(z_2h, art.link if art is not None else "logit")
    p_2h_away = 1.0 - p_2h_home
    tie_2h = max(0.0, min(1.0, 0.5 * (
        math.erf((0.5 - mu_2h) / (sigma_2h * _SQRT_2)) - math.erf((-0.5 - mu_2h) / (sigma_2h * _SQRT_2))
    )))
    meta = (art.metadata if art is not None and isinstance(art.metadata, Mapping) else {}) or {}
    fg = meta.get("halftime_final_win_spec") if isinstance(meta.get("halftime_final_win_spec"), Mapping) else {}
    pace_sum = max(140.0, min(250.0, float(home_prof.get("pace", 99.0)) + float(away_prof.get("pace", 99.0))))
    ht_pace = max(-35.0, min(35.0, float(req.ht_total_pts_pace)))
    sig_mult = ((pace_sum / 198.0) ** float(fg.get("pace_power", 0.5))) * max(
        0.70, 1.0 + float(fg.get("c_abs_m1h", 0.0)) * (abs(m1h) / 15.0) + float(fg.get("c_ht_pace", 0.0)) * (ht_pace / 15.0)
    )
    fg_scale = max(1.5, max(1.5, float(fg.get("scale_s", 8.31431))) * sig_mult)
    z_fg = (float(fg.get("alpha_m1h", 0.85272)) * m1h + float(fg.get("beta_mu2h", 1.0)) * mu_2h + float(fg.get("gamma_tanh12", 0.0)) * math.tanh(m1h / 12.0)) / fg_scale
    p_fg_home = apply_link_fn(z_fg, fg.get("link", "t20"))
    f_ab = ctx_ab["features"]
    tier_2h = _eval_2h_tier(
        p_2h_home, tier_rules=meta.get("decision_tiers") or {},
        prior_mu_home=0.5 * float(f_ab.get("adj_net_diff", 0.0)), margin_1h=m1h,
        b2b_diff=float(f_ab.get("b2b_diff", 0.0)), total_missing_par=float(ctx_ab.get("total_missing_par", 0.0)),
    )
    return SecondHalfResponse(
        home_team=home_id, away_team=away_id, neutral=req.neutral,
        win_prob_2h_home=p_2h_home if req.neutral else round(p_2h_home, 6),
        win_prob_2h_away=p_2h_away if req.neutral else round(p_2h_away, 6),
        fair_margin_2h_home=mu_2h if req.neutral else round(mu_2h, 2),
        sigma_2h=round(sigma_2h, 2), tie_prob_2h=tie_2h if req.neutral else round(tie_2h, 4),
        tier_2h=tier_2h, pick_2h_team=str(home_prof["abbr"]) if p_2h_home >= 0.5 else str(away_prof["abbr"]),
        full_game_win_prob_home=p_fg_home if req.neutral else round(p_fg_home, 6),
        full_game_win_prob_away=(1.0 - p_fg_home) if req.neutral else round(1.0 - p_fg_home, 6),
        full_game_fair_margin_home=(m1h + mu_2h) if req.neutral else round(m1h + mu_2h, 2),
        model_version=format_model_version(art, "second_half"),
    )
