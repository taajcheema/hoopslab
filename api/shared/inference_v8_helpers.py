"""Pure-stdlib HoopsLab v8 features, shock-gated market blend, 1H/1Q & context helpers.

Strictly zero numpy/pandas/sklearn/scipy/pickle imports at runtime so pure-JSON
subprocess isolation holds across regseason_v8, regseason_v8_market, first_half_v1,
and first_quarter_v1 with guaranteed neutral-site antisymmetry <= 1e-12.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from api.shared.contracts import LiveCalculateRequest, ModelArtifact
from api.shared.storage import LocalStorageService
from api.shared.storage_v7_helpers import artifact_model_family, format_model_version

_SQRT_2 = math.sqrt(2.0)
_V8_SIGMA_FALLBACK = 13.4559
_QUARTER_SECONDS = 720.0
_OT_SECONDS = 300.0
_REGULATION_SECONDS = 2880.0

_LIVE_ALERT_EXPECTED_OOT_PP: Dict[str, float] = {
    "REGRESSION_BUY": 12.58,
    "STRONG_LIVE_EDGE": 10.43,
    "WATCH": 6.14,
    "NONE": 0.0,
}

_LIVE_ALERT_LABELS: Dict[str, str] = {
    "REGRESSION_BUY": "Live 3P/xEFG Regression Buy",
    "STRONG_LIVE_EDGE": "Strong Live Edge vs Brownian",
    "WATCH": "Live Mean-Reversion Watch",
    "NONE": "No Live Edge",
}


def evaluate_live_regression_alert(
    req: LiveCalculateRequest,
    p_live_home: float,
    p_brownian_home: float,
    *,
    home_abbr: Optional[str] = None,
    away_abbr: Optional[str] = None,
) -> Dict[str, Any]:
    """Pure-stdlib odd-symmetric Q1-Q3 REGRESSION_BUY / STRONG_LIVE_EDGE / WATCH classifier."""
    period = int(req.period)
    secs_in_p = (
        max(0.0, min(_QUARTER_SECONDS, float(req.seconds_left_in_period)))
        if period <= 4
        else max(0.0, min(_OT_SECONDS, float(req.seconds_left_in_period)))
    )
    elap_sec = (
        (period - 1) * _QUARTER_SECONDS + (_QUARTER_SECONDS - secs_in_p)
        if period <= 4
        else _REGULATION_SECONDS
    )
    edge_home = float(p_live_home) - float(p_brownian_home)
    abs_edge = abs(edge_home)
    edge_pp = round(abs_edge * 100.0, 2)

    if period not in (1, 2, 3) or elap_sec < 60.0 or abs_edge < 1e-12:
        reason = "Q4/OT — regression alerts suppressed in late game" if period >= 4 else "Pre-tip / opening minute (< 60s elapsed)"
        return {
            "tier": "NONE", "label": _LIVE_ALERT_LABELS["NONE"],
            "edge_side": "none", "edge_team": None, "edge_pp": edge_pp,
            "is_trailing_fav": False, "opp_hot_shooting": False,
            "reason": reason, "expected_oot_edge_pp": 0.0,
        }

    target_is_home = edge_home > 0.0
    edge_side = "home" if target_is_home else "away"
    h_lbl = str(home_abbr or req.home_abbr or "HOME").upper()
    a_lbl = str(away_abbr or req.away_abbr or "AWAY").upper()
    edge_team: Optional[str] = h_lbl if target_is_home else a_lbl
    sgn = 1.0 if target_is_home else -1.0
    target_sp = float(req.pregame_spread_home) * sgn
    target_sd = float(req.score_diff_home) * sgn

    if target_is_home:
        opp_3pa, opp_3p, opp_pre3 = int(req.live_3pa_away), req.live_3p_pct_away, float(req.pre_3p_pct_away)
        opp_fga, opp_xl = int(req.live_fga_away), float(req.away_xefg_luck)
    else:
        opp_3pa, opp_3p, opp_pre3 = int(req.live_3pa_home), req.live_3p_pct_home, float(req.pre_3p_pct_home)
        opp_fga, opp_xl = int(req.live_fga_home), float(req.home_xefg_luck)

    opp_3p_luck = (float(opp_3p) - opp_pre3) if (opp_3p is not None and opp_3pa > 0) else 0.0
    opp_hot = (opp_3pa >= 8 and opp_3p_luck >= 0.12) or (opp_fga >= 12 and opp_xl >= 0.12)
    is_trail_fav = (target_sp >= 3.0) and (target_sd < 0.0)

    if abs_edge >= 0.06 and is_trail_fav and opp_hot:
        tier = "REGRESSION_BUY"
        hot_src = (
            f"opp +{opp_3p_luck * 100.0:.1f}% 3PT ({opp_3pa} 3PA)"
            if (opp_3pa >= 8 and opp_3p_luck >= 0.12)
            else f"opp +{opp_xl * 100.0:.1f}% xEFG luck"
        )
        reason = f"Q{period} trailing fav {edge_team} (pre +{target_sp:.1f}, live {target_sd:+.0f}) vs hot {hot_src}; Live v3 +{edge_pp:.1f}pp vs Brownian"
    elif abs_edge >= 0.08 or (abs_edge >= 0.06 and opp_hot):
        tier = "STRONG_LIVE_EDGE"
        reason = f"Q{period} {edge_team} Live v3 +{edge_pp:.1f}pp vs Brownian" + (" with hot opp shooting" if opp_hot else "")
    elif abs_edge >= 0.04:
        tier = "WATCH"
        reason = f"Q{period} {edge_team} Live v3 +{edge_pp:.1f}pp mean-reversion watch"
    else:
        tier = "NONE"
        edge_side = "none"
        edge_team = None
        reason = f"Q{period} edge {edge_pp:.1f}pp below 4.0pp watch threshold"

    return {
        "tier": tier, "label": _LIVE_ALERT_LABELS[tier],
        "edge_side": edge_side, "edge_team": edge_team, "edge_pp": edge_pp,
        "is_trailing_fav": bool(is_trail_fav), "opp_hot_shooting": bool(opp_hot),
        "reason": reason, "expected_oot_edge_pp": _LIVE_ALERT_EXPECTED_OOT_PP[tier],
    }


def is_market_hybrid_artifact_v8(artifact: Optional[ModelArtifact]) -> bool:
    """Return True if artifact is a v8/v7/v6 market-hybrid model."""
    return artifact_model_family(artifact) in (
        "nba_regseason_v8_market",
        "nba_regseason_v7_market",
        "nba_regseason_v6_market",
    )


def resolve_hybrid_base_version(art_fam: str) -> str:
    """Return base pure-fundamental version ('v8'|'v7'|'v6') for a market-hybrid family."""
    if art_fam == "nba_regseason_v8_market":
        return "v8"
    if art_fam == "nba_regseason_v6_market":
        return "v6"
    return "v7"


def _parse_iso_date(val: Optional[str]) -> Optional[date]:
    s = str(val or "").strip()
    if len(s) < 10:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def resolve_matchup_month(game_date: Optional[str], storage: LocalStorageService) -> int:
    """Resolve calendar month (1..12) from explicit game_date or metadata as_of_date."""
    gd = _parse_iso_date(game_date)
    if gd is not None:
        return gd.month
    as_of, _ = storage.get_metadata_dates()
    ad = _parse_iso_date(as_of)
    if ad is not None:
        return ad.month
    return datetime.now(timezone.utc).month


def _team_is_3in4(profile: Mapping[str, Any], target_d: Optional[date]) -> bool:
    """Determine if a team is playing its 3rd game in 4 nights (dynamic when dates present)."""
    if target_d is not None:
        rec_raw = profile.get("recent_game_dates") or []
        if isinstance(rec_raw, list) and rec_raw:
            prior = [d for r in rec_raw if (d := _parse_iso_date(r)) is not None and d < target_d]
            if prior:
                return sum(1 for d0 in prior if 1 <= (target_d - d0).days <= 3) >= 2
    return bool(profile.get("is_3in4", False))


def compute_v8_matchup_features(
    home_prof: Mapping[str, Any],
    away_prof: Mapping[str, Any],
    *,
    neutral: bool,
    h_override_par: float = 0.0,
    a_override_par: float = 0.0,
    game_date: Optional[str] = None,
) -> Dict[str, float]:
    """Compute strictly antisymmetric v8a/v8b/v8c & 1H/1Q matchup features (pure stdlib)."""
    h_csl = float(home_prof.get("clinched_seed_lock", 0.0))
    a_csl = float(away_prof.get("clinched_seed_lock", 0.0))
    h_urg = float(home_prof.get("playin_cutline_urgency", 0.0))
    a_urg = float(away_prof.get("playin_cutline_urgency", 0.0))
    h_ns = float(home_prof.get("no_stakes_inv", 0.0))
    a_ns = float(away_prof.get("no_stakes_inv", 0.0))
    h_net = float(home_prof.get("net_pit", home_prof.get("adj_net", 0.0)))
    a_net = float(away_prof.get("net_pit", away_prof.get("adj_net", 0.0)))
    h_mot = float(home_prof.get("motivation_net", h_urg - 1.5 * h_csl))
    a_mot = float(away_prof.get("motivation_net", a_urg - 1.5 * a_csl))

    h_ch_drtg = float(home_prof.get("churn_adj_drtg", home_prof.get("adj_zreg_drtg", 0.0)))
    a_ch_drtg = float(away_prof.get("churn_adj_drtg", away_prof.get("adj_zreg_drtg", 0.0)))
    h_dep = float(home_prof.get("departed_darko_70d", 0.0))
    a_dep = float(away_prof.get("departed_darko_70d", 0.0))

    if neutral:
        w2e = 0.0
    else:
        v_tz = float(home_prof.get("tz_offset", home_prof.get("home_tz", -5.0)))
        h_btz = float(home_prof.get("body_tz", v_tz))
        a_tz_def = float(away_prof.get("tz_offset", away_prof.get("home_tz", -5.0)))
        a_btz = float(away_prof.get("body_tz", a_tz_def))
        w2e = max(0.0, v_tz - h_btz) - max(0.0, v_tz - a_btz)

    target_d = _parse_iso_date(game_date)
    h_3in4 = 1.0 if _team_is_3in4(home_prof, target_d) else 0.0
    a_3in4 = 1.0 if _team_is_3in4(away_prof, target_d) else 0.0

    h_s5 = float(home_prof.get("darko_start5_net", home_prof.get("darko_240_net", h_net))) - 0.85 * float(h_override_par)
    a_s5 = float(away_prof.get("darko_start5_net", away_prof.get("darko_240_net", a_net))) - 0.85 * float(a_override_par)

    return {
        "clinched_seed_lock_diff": h_csl - a_csl,
        "playin_cutline_urgency_diff": h_urg - a_urg,
        "both_meaningless_net_diff": min(h_ns, a_ns) * (h_net - a_net),
        "motivation_net_diff": h_mot - a_mot,
        "churn_adj_drtg_diff": h_ch_drtg - a_ch_drtg,
        "departed_darko_70d_diff": h_dep - a_dep,
        "west_to_east_tz_jetlag": w2e,
        "is_3in4_diff": h_3in4 - a_3in4,
        "darko_start5_net_diff": h_s5 - a_s5,
        # Dedicated 1H & 1Q period differentials
        "adj_1h_net_diff": float(home_prof.get("adj_1h_net", h_net)) - float(away_prof.get("adj_1h_net", a_net)),
        "adj_1h_3reg_net_diff": float(home_prof.get("adj_1h_3reg_net", h_net)) - float(away_prof.get("adj_1h_3reg_net", a_net)),
        "adj_1q_net_diff": float(home_prof.get("adj_1q_net", h_net)) - float(away_prof.get("adj_1q_net", a_net)),
        "adj_1q_3reg_net_diff": float(home_prof.get("adj_1q_3reg_net", h_net)) - float(away_prof.get("adj_1q_3reg_net", a_net)),
        "first_half_minus_full_3reg_net_diff": (
            float(home_prof.get("first_half_minus_full_3reg_net", 0.0))
            - float(away_prof.get("first_half_minus_full_3reg_net", 0.0))
        ),
        "first_qtr_minus_full_net_diff": (
            float(home_prof.get("first_qtr_minus_full_net", 0.0))
            - float(away_prof.get("first_qtr_minus_full_net", 0.0))
        ),
        "first_qtr_minus_full_3reg_net_diff": (
            float(home_prof.get("first_qtr_minus_full_3reg_net", 0.0))
            - float(away_prof.get("first_qtr_minus_full_3reg_net", 0.0))
        ),
    }


def compute_shock_gate_weight_pure(
    z_v8: float,
    z_mkt: float,
    min_gp: float,
    *,
    spec: Mapping[str, Any],
    month: int = 1,
    games_rem_min: float = 40.0,
    total_missing_par: float = 0.0,
) -> Tuple[float, Dict[str, float]]:
    """Pure-stdlib even-symmetric shock & regime gate weight w_v8_eff in [0, 1]."""
    gp_th = float(spec.get("gp_threshold", 20.0))
    w = float(spec.get("w_internal_early", 0.514342)) if float(min_gp) <= gp_th else float(spec.get("w_internal_late", 0.48))
    eb = float(spec.get("early_boost", 0.0))
    if eb > 0.0 and int(month) in (spec.get("early_boost_months") or ()):
        w = min(float(spec.get("early_w_max", 0.70)), w + eb)
    rem_th = float(spec.get("rem_threshold", 8.0))
    w_apr = spec.get("w_apr")
    rem_frac = 0.0
    if w_apr is not None and rem_th > 0.0 and float(games_rem_min) < rem_th:
        rem_frac = min(1.0, max(0.0, (rem_th - float(games_rem_min)) / rem_th))
        w = w * (1.0 - rem_frac) + float(w_apr) * rem_frac
    par_th = float(spec.get("par_threshold", 10.0))
    par_damp = float(spec.get("par_damp", 0.0))
    par_gate = 0.0
    if par_damp > 0.0 and float(total_missing_par) > par_th:
        par_gate = min(1.0, (float(total_missing_par) - par_th) / max(1e-6, float(spec.get("par_ramp_width", 4.0))))
        w = w * (1.0 - par_damp * par_gate)
    delta_z = abs(float(z_v8) - float(z_mkt))
    tau = spec.get("shock_tau")
    shock_mult = 1.0
    if tau is not None and float(tau) > 0.0 and math.isfinite(float(tau)):
        shock_mult = math.exp(-((delta_z / float(tau)) ** 2))
        w = w * shock_mult
    w_eff = min(1.0, max(0.0, w))
    return w_eff, {"w_v8_eff": w_eff, "delta_z": delta_z, "shock_mult": shock_mult, "rem_frac": rem_frac, "par_gate": par_gate}


def score_v8_market_shock_blend(
    market_art: ModelArtifact,
    z_v8: float,
    v8_spread: float,
    hca_base: float,
    c_base: Dict[str, float],
    min_gp: float,
    market_home_prob: float,
    *,
    month: int,
    games_rem_min: float,
    total_missing_par: float,
    neutral: bool,
    eval_linear_fn: Callable[[Any, Dict[str, float], bool], Tuple[float, Dict[str, float]]],
    prob_to_spread_fn: Callable[[float, float], float],
    apply_link_fn: Callable[[float, Any], float],
) -> Tuple[float, float, float, float, Dict[str, float], Dict[str, float]]:
    """Pure-stdlib shock + April/Oct-Nov + PAR-gated blend for `regseason_v8_market.json`."""
    p_m = max(1e-6, min(1.0 - 1e-6, float(market_home_prob)))
    z_mkt = math.log(p_m / (1.0 - p_m))
    meta = market_art.metadata if isinstance(market_art.metadata, Mapping) else {}
    spec = meta.get("shock_gate_spec")
    sigma = float(market_art.sigma_margin or _V8_SIGMA_FALLBACK)

    if isinstance(spec, Mapping):
        ps = float(spec.get("market_spread_probit_scale", 12.327625))
        sp_mkt = prob_to_spread_fn(p_m, ps)
        w_eff, gate_info = compute_shock_gate_weight_pure(
            z_v8, z_mkt, min_gp,
            spec=spec, month=month, games_rem_min=games_rem_min, total_missing_par=total_missing_par,
        )
        z_blend = w_eff * float(z_v8) + (1.0 - w_eff) * z_mkt
        spread_blend = w_eff * float(v8_spread) + (1.0 - w_eff) * sp_mkt
        merged_contribs = {
            **c_base,
            "v8_shock_internal": w_eff * float(z_v8),
            "v8_shock_market": (1.0 - w_eff) * z_mkt,
        }
        return z_blend, spread_blend, sigma, (0.0 if neutral else hca_base), merged_contribs, gate_info

    # Fallback GP-step linear blend if shock_gate_spec absent
    gp_spec = meta.get("gp_stack_spec") or {}
    gp_th = float(gp_spec.get("gp_threshold", 20.0))
    is_early = float(min_gp) <= gp_th
    m_feats = {
        "v8_logit_early": float(z_v8) if is_early else 0.0,
        "market_logit_early": z_mkt if is_early else 0.0,
        "v8_logit_late": 0.0 if is_early else float(z_v8),
        "market_logit_late": 0.0 if is_early else z_mkt,
    }
    z_blend, m_contribs = eval_linear_fn(market_art.linear, m_feats, neutral)
    if market_art.margin_linear is not None:
        spread_blend, _ = eval_linear_fn(market_art.margin_linear, m_feats, neutral)
    else:
        spread_blend = prob_to_spread_fn(apply_link_fn(z_blend, market_art.link), sigma)
    w0 = float(gp_spec.get("w_internal_early", 0.49) if is_early else gp_spec.get("w_internal_late", 0.43))
    gate_info = {"w_v8_eff": w0, "delta_z": abs(float(z_v8) - z_mkt), "shock_mult": 1.0, "rem_frac": 0.0, "par_gate": 0.0}
    merged_contribs = {**c_base, **{k: v for k, v in m_contribs.items() if abs(v) > 1e-12}}
    return z_blend, spread_blend, sigma, (0.0 if neutral else hca_base), merged_contribs, gate_info


def _eval_period_tier(
    win_prob_home: float,
    *,
    tier_rules: Mapping[str, Mapping[str, Any]],
    starter_net_diff: float,
    adj_period_net_diff: float,
    b2b_diff: float,
    total_missing_par: float,
) -> str:
    """Pure-stdlib 1H/1Q selective tier classifier (TRUST_80 / STRONG_74 / LEAN_66 / PASS)."""
    p = max(1e-6, min(1.0 - 1e-6, float(win_prob_home)))
    pick_home = p >= 0.5
    sgn = 1.0 if pick_home else -1.0
    conf = p if pick_home else (1.0 - p)
    st_ok = (sgn * float(starter_net_diff)) >= 0.0
    pe_ok = (sgn * float(adj_period_net_diff)) >= 0.0
    b2b_trap = (sgn * float(b2b_diff)) > 0.5
    miss_par = max(0.0, float(total_missing_par))

    for tname in ("TRUST_80", "STRONG_74", "LEAN_66"):
        spec = tier_rules.get(tname)
        if not isinstance(spec, Mapping):
            continue
        if conf < float(spec.get("min_conf", 1.0)):
            continue
        if spec.get("require_starter_agree", False) and not st_ok:
            continue
        if spec.get("require_period_agree", False) and not pe_ok:
            continue
        if spec.get("forbid_b2b_trap", False) and b2b_trap:
            continue
        max_mp = spec.get("max_total_missing_par")
        if max_mp is not None and miss_par > float(max_mp):
            continue
        return tname
    return "PASS"


def score_period_model_payload(
    period_art: Optional[ModelArtifact],
    *,
    segment: str,
    home_prof: Mapping[str, Any],
    away_prof: Mapping[str, Any],
    ctx_ab: Mapping[str, Any],
    ctx_ba: Optional[Mapping[str, Any]],
    neutral: bool,
    eval_art_fn: Callable[..., Tuple[float, float, float, float, Dict[str, float]]],
    apply_link_fn: Callable[[float, Any], float],
    ml_scorer: Any,
) -> Optional[Dict[str, Any]]:
    """Evaluate pure-JSON `first_half_v1.json` or `first_quarter_v1.json` with <=1e-12 neutral symmetry."""
    if period_art is None:
        return None
    if neutral and ctx_ba is not None:
        z_ab, m_ab, sig_ab, _, _ = eval_art_fn(period_art, ctx_ab, "regseason", True, ml_scorer)
        z_ba, m_ba, sig_ba, _, _ = eval_art_fn(period_art, ctx_ba, "regseason", True, ml_scorer)
        z_val = 0.5 * (z_ab - z_ba)
        margin = 0.5 * (m_ab - m_ba)
        sigma = 0.5 * (sig_ab + sig_ba)
    else:
        z_val, margin, sigma, _, _ = eval_art_fn(period_art, ctx_ab, "regseason", False, ml_scorer)

    win_prob_home = apply_link_fn(z_val, period_art.link)
    win_prob_away = 1.0 - win_prob_home
    sig_pos = max(1.0, float(sigma))
    tie_prob = 0.5 * (
        math.erf((0.5 - margin) / (sig_pos * _SQRT_2))
        - math.erf((-0.5 - margin) / (sig_pos * _SQRT_2))
    )
    f_ab = ctx_ab["features"]
    meta = period_art.metadata if isinstance(period_art.metadata, Mapping) else {}
    tier_rules = meta.get("decision_tiers") if isinstance(meta.get("decision_tiers"), Mapping) else {}
    period_net_key = "adj_1h_net_diff" if segment == "1H" else "adj_1q_3reg_net_diff"
    tier = _eval_period_tier(
        win_prob_home,
        tier_rules=tier_rules,
        starter_net_diff=float(f_ab.get("darko_start5_net_diff", 0.0)),
        adj_period_net_diff=float(f_ab.get(period_net_key, 0.0)),
        b2b_diff=float(f_ab.get("b2b_diff", 0.0)),
        total_missing_par=float(ctx_ab.get("total_missing_par", 0.0)),
    )
    pick_team = str(home_prof["abbr"]) if win_prob_home >= 0.5 else str(away_prof["abbr"])
    return {
        "win_prob_home": win_prob_home if neutral else round(win_prob_home, 6),
        "win_prob_away": win_prob_away if neutral else round(win_prob_away, 6),
        "fair_margin_home": margin if neutral else round(margin, 2),
        "sigma_margin": round(sig_pos, 2),
        "tie_prob_est": round(max(0.0, min(1.0, tie_prob)), 4),
        "tier": tier,
        "pick_team": pick_team,
        "model_version": format_model_version(period_art, "regseason"),
    }


def build_v8_response_extras(
    *,
    storage: LocalStorageService,
    mode: str,
    neutral: bool,
    home_prof: Mapping[str, Any],
    away_prof: Mapping[str, Any],
    ctx_ab: Mapping[str, Any],
    ctx_ba: Optional[Mapping[str, Any]],
    artifact: Optional[ModelArtifact],
    z_final: float,
    win_prob_home: float,
    mkt_prob_home: Optional[float],
    shock_gate_info: Optional[Mapping[str, float]],
    month: int,
    games_rem_min: float,
    eval_art_fn: Callable[..., Tuple[float, float, float, float, Dict[str, float]]],
    apply_link_fn: Callable[[float, Any], float],
    ml_scorer: Any,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Dict[str, Any]]:
    """Build `(first_half, first_quarter, v8_context)` additive fields for PredictionResponse."""
    first_half: Optional[Dict[str, Any]] = None
    first_quarter: Optional[Dict[str, Any]] = None
    if mode == "regseason":
        art_1h = storage.load_model_artifact("first_half")
        art_1q = storage.load_model_artifact("first_quarter")
        first_half = score_period_model_payload(
            art_1h, segment="1H", home_prof=home_prof, away_prof=away_prof,
            ctx_ab=ctx_ab, ctx_ba=ctx_ba, neutral=neutral,
            eval_art_fn=eval_art_fn, apply_link_fn=apply_link_fn, ml_scorer=ml_scorer,
        )
        first_quarter = score_period_model_payload(
            art_1q, segment="1Q", home_prof=home_prof, away_prof=away_prof,
            ctx_ab=ctx_ab, ctx_ba=ctx_ba, neutral=neutral,
            eval_art_fn=eval_art_fn, apply_link_fn=apply_link_fn, ml_scorer=ml_scorer,
        )

    f_ab = ctx_ab["features"]
    tot_miss = float(ctx_ab.get("total_missing_par", 0.0))
    shock_w: Optional[float] = (
        float(shock_gate_info["w_v8_eff"])
        if isinstance(shock_gate_info, Mapping) and shock_gate_info.get("w_v8_eff") is not None
        else None
    )

    p_v8_ref = win_prob_home
    z_v8_ref = z_final
    cur_fam = artifact_model_family(artifact)
    if mode == "regseason" and mkt_prob_home is not None and cur_fam not in ("nba_regseason_v10", "nba_regseason_v8"):
        ref_art = storage.load_model_artifact("regseason", version="v10") or storage.load_model_artifact("regseason", version="v8")
        if ref_art is not None and artifact_model_family(ref_art) in ("nba_regseason_v10", "nba_regseason_v8"):
            z8_ab, _, _, _, _ = eval_art_fn(ref_art, ctx_ab, "regseason", neutral, ml_scorer)
            if neutral and ctx_ba is not None:
                z8_ba, _, _, _, _ = eval_art_fn(ref_art, ctx_ba, "regseason", True, ml_scorer)
                z_v8_ref = 0.5 * (z8_ab - z8_ba)
            else:
                z_v8_ref = z8_ab
            p_v8_ref = apply_link_fn(z_v8_ref, ref_art.link)

    if shock_w is None and mode == "regseason" and mkt_prob_home is not None:
        mkt_ref = storage.load_model_artifact("regseason", version="v10_market") or storage.load_model_artifact("regseason", version="v8_market")
        spec = ((mkt_ref.metadata or {}).get("shock_gate_spec")) if mkt_ref is not None else None
        if isinstance(spec, Mapping):
            p_m = max(1e-6, min(1.0 - 1e-6, float(mkt_prob_home)))
            z_mkt = math.log(p_m / (1.0 - p_m))
            shock_w, _ = compute_shock_gate_weight_pure(
                z_v8_ref, z_mkt, float(f_ab.get("min_gp", 20.0)),
                spec=spec, month=month, games_rem_min=games_rem_min, total_missing_par=tot_miss,
            )

    nov_jan_ev_flag = bool(
        mode == "regseason"
        and month in (11, 12, 1)
        and tot_miss < 8.0
        and mkt_prob_home is not None
        and abs(float(p_v8_ref) - float(mkt_prob_home)) >= 0.06
    )

    v8_context: Dict[str, Any] = {
        "clinched_seed_lock_diff": round(float(f_ab.get("clinched_seed_lock_diff", 0.0)), 4),
        "playin_cutline_urgency_diff": round(float(f_ab.get("playin_cutline_urgency_diff", 0.0)), 4),
        "both_meaningless_net_diff": round(float(f_ab.get("both_meaningless_net_diff", 0.0)), 4),
        "home_churn_drtg": round(float(home_prof.get("churn_adj_drtg", 0.0)), 3),
        "away_churn_drtg": round(float(away_prof.get("churn_adj_drtg", 0.0)), 3),
        "departed_darko_70d_diff": round(float(f_ab.get("departed_darko_70d_diff", 0.0)), 3),
        "west_to_east_tz_jetlag": round(float(f_ab.get("west_to_east_tz_jetlag", 0.0)), 3),
        "shock_gate_weight": round(float(shock_w), 4) if shock_w is not None else None,
        "nov_jan_ev_flag": nov_jan_ev_flag,
    }
    return first_half, first_quarter, v8_context


def _opt_f(val: Any, digits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        return round(float(val), digits)
    except (TypeError, ValueError):
        return None


def _opt_i(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return None


def build_v8_arena_sections(
    v9_1h_1q: Mapping[str, Any],
    v9_live_arb: Mapping[str, Any],
    v8_mkt_res: Mapping[str, Any],
    v9_nonlin: Mapping[str, Any],
) -> Dict[str, Any]:
    """Assemble pure-stdlib v8/v9 Model Arena sections (1H/1Q, Live Arb, EV Pockets, Nonlinear Audit)."""
    # 1. Dedicated 1H & 1Q Period Models vs Scaled-v7 Baseline
    period_rows: list[Dict[str, Any]] = []
    for seg_key, seg, m_key, m_lbl, b_key, b_lbl in (
        (
            "first_half_1h", "1H", "first_half_v1", "HoopsLab 1H Starter-Dominance v1 (43f)",
            "first_half_scaled_v7", "Scaled-v7 1H Baseline (0.50x)",
        ),
        (
            "first_quarter_1q", "1Q", "first_quarter_v1", "HoopsLab 1Q Starter-Dominance v1 (40f)",
            "first_quarter_scaled_v7", "Scaled-v7 1Q Baseline (0.25x)",
        ),
    ):
        blk = v9_1h_1q.get(seg_key) if isinstance(v9_1h_1q.get(seg_key), Mapping) else {}
        ls = blk.get("locked_splits") if isinstance(blk.get("locked_splits"), Mapping) else {}
        if not ls:
            continue
        sp_m = {k: (ls.get(k) or {}).get("model") or {} for k in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "pooled_2021_2027")}
        sp_b = {k: (ls.get(k) or {}).get("scaled_v7_baseline") or {} for k in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "pooled_2021_2027")}
        tiers_pl = (ls.get("pooled_2021_2027") or {}).get("decision_tiers") or {}
        b_tiers_pl = (ls.get("pooled_2021_2027") or {}).get("baseline_decision_tiers") or {}
        t80, t74, bt80 = tiers_pl.get("TRUST_80") or {}, tiers_pl.get("STRONG_74_plus") or {}, b_tiers_pl.get("TRUST_80") or {}
        pm, pb = sp_m["pooled_2021_2027"], sp_b["pooled_2021_2027"]
        period_rows.append({
            "key": m_key, "segment": seg, "label": m_lbl, "is_benchmark": False,
            "cv_ll": _opt_f(sp_m["cv_2021_2025"].get("log_loss"), 4), "cv_acc": _opt_f(sp_m["cv_2021_2025"].get("accuracy_pct"), 2),
            "val25_ll": _opt_f(sp_m["val_2025"].get("log_loss"), 4),
            "ho26_ll": _opt_f(sp_m["holdout_2026"].get("log_loss"), 4), "ho26_acc": _opt_f(sp_m["holdout_2026"].get("accuracy_pct"), 2),
            "oos27_ll": _opt_f(sp_m["forward_2027"].get("log_loss"), 4), "oos27_acc": _opt_f(sp_m["forward_2027"].get("accuracy_pct"), 2),
            "pooled_ll": _opt_f(pm.get("log_loss"), 4), "bench_pooled_ll": _opt_f(pb.get("log_loss"), 4),
            "pooled_acc": _opt_f(pm.get("accuracy_pct"), 2),
            "wins_correct": _opt_i(pm.get("wins_correct")), "n_decided": _opt_i(pm.get("n_decided")),
            "pooled_wins": _opt_i(pm.get("wins_correct")), "pooled_decided": _opt_i(pm.get("n_decided")),
            "margin_mae": _opt_f(pm.get("margin_mae"), 3), "margin_rmse": _opt_f(pm.get("margin_rmse"), 3),
            "tie_rate_pct": _opt_f(pm.get("tie_rate_pct"), 2),
            "delta_bps_vs_scaled_v7": _opt_f(pm.get("delta_bps_vs_scaled_v7"), 2),
            "delta_wins_vs_scaled_v7": _opt_i(pm.get("delta_wins_vs_scaled_v7")),
            "delta_mae_vs_scaled_v7": _opt_f(pm.get("delta_mae_vs_scaled_v7"), 4),
            "trust_80_acc_pct": _opt_f(t80.get("accuracy_pct"), 2), "trust_80_cov_pct": _opt_f(t80.get("coverage_pct"), 2),
            "trust_80_n": _opt_i(t80.get("n_decided")), "trust_80_wins": _opt_i(t80.get("wins")),
            "strong_74_acc_pct": _opt_f(t74.get("accuracy_pct"), 2), "strong_74_cov_pct": _opt_f(t74.get("coverage_pct"), 2),
        })
        period_rows.append({
            "key": b_key, "segment": seg, "label": b_lbl, "is_benchmark": True,
            "cv_ll": _opt_f(sp_b["cv_2021_2025"].get("log_loss"), 4), "cv_acc": _opt_f(sp_b["cv_2021_2025"].get("accuracy_pct"), 2),
            "val25_ll": _opt_f(sp_b["val_2025"].get("log_loss"), 4),
            "ho26_ll": _opt_f(sp_b["holdout_2026"].get("log_loss"), 4), "ho26_acc": _opt_f(sp_b["holdout_2026"].get("accuracy_pct"), 2),
            "oos27_ll": _opt_f(sp_b["forward_2027"].get("log_loss"), 4), "oos27_acc": _opt_f(sp_b["forward_2027"].get("accuracy_pct"), 2),
            "pooled_ll": _opt_f(pb.get("log_loss"), 4), "bench_pooled_ll": _opt_f(pb.get("log_loss"), 4),
            "pooled_acc": _opt_f(pb.get("accuracy_pct"), 2),
            "wins_correct": _opt_i(pb.get("wins_correct")), "n_decided": _opt_i(pb.get("n_decided")),
            "pooled_wins": _opt_i(pb.get("wins_correct")), "pooled_decided": _opt_i(pb.get("n_decided")),
            "margin_mae": _opt_f(pb.get("margin_mae"), 3), "margin_rmse": _opt_f(pb.get("margin_rmse"), 3),
            "tie_rate_pct": _opt_f(pb.get("tie_rate_pct"), 2),
            "delta_bps_vs_scaled_v7": None, "delta_wins_vs_scaled_v7": None,
            "trust_80_acc_pct": _opt_f(bt80.get("accuracy_pct"), 2), "trust_80_cov_pct": _opt_f(bt80.get("coverage_pct"), 2),
            "trust_80_n": _opt_i(bt80.get("n_decided")),
        })

    # 2. Live Q1-Q3 REGRESSION_BUY Arbitrage Audit
    arb_root = v9_live_arb.get("live_regression_arbitrage_audit") if isinstance(v9_live_arb.get("live_regression_arbitrage_audit"), Mapping) else {}
    ui_tiers = arb_root.get("ui_alert_tiers_oot") if isinstance(arb_root.get("ui_alert_tiers_oot"), Mapping) else {}
    tier_rows: list[Dict[str, Any]] = []
    headline_arb: Dict[str, Any] = {}
    for tk, tlabel, trule in (
        ("REGRESSION_BUY", "REGRESSION BUY (Trailing Fav vs Hot 3P/xEFG)", "|edge| ≥ 6pp · Trailing Fav (spread ≥ 3.0) · Opp Hot (≥ +12% 3P/xEFG)"),
        ("STRONG_LIVE_EDGE", "STRONG LIVE EDGE (≥8pp or ≥6pp Hot Opp)", "|edge| ≥ 8pp OR (≥ 6pp + Opp Hot Shooting)"),
        ("WATCH", "WATCH (≥4pp Mean-Reversion)", "Q1–Q3 |P_live − P_brownian| ≥ 4pp"),
    ):
        tb = ui_tiers.get(tk) if isinstance(ui_tiers.get(tk), Mapping) else {}
        pl = tb.get("pooled_2025_2027") if isinstance(tb.get("pooled_2025_2027"), Mapping) else {}
        cft = pl.get("causal_first_trigger_games") if isinstance(pl.get("causal_first_trigger_games"), Mapping) else {}
        if not cft:
            continue
        fw, ft = _opt_i(pl.get("flips_live_wins")), _opt_i(pl.get("flips_total"))
        br_pct, edge_v = _opt_f(cft.get("edge_side_brownian_prob_pct"), 2), _opt_f(cft.get("realized_edge_vs_brownian_pp"), 2)
        row = {
            "tier": tk, "label": tlabel, "rule": trule,
            "n_games": _opt_i(cft.get("n_games")), "edge_side_wins": _opt_i(cft.get("edge_side_wins")),
            "actual_win_pct": _opt_f(cft.get("edge_side_win_rate_pct"), 2),
            "live_prob_pct": _opt_f(cft.get("edge_side_live_prob_pct"), 2),
            "brownian_prob_pct": br_pct, "brownian_pct": br_pct,
            "realized_edge_pp": edge_v, "edge_pp": edge_v,
            "delta_ll_bps": _opt_f(cft.get("delta_ll_vs_brownian_bps"), 1),
            "n_checkpoints": _opt_i(pl.get("n_checkpoints")),
            "flips_wins": fw, "flips_total": ft,
            "flips_record": f"{fw}/{ft}" if (fw is not None and ft is not None) else None,
            "flips_win_pct": _opt_f(pl.get("flips_live_win_pct"), 2),
            "val25_edge_pp": _opt_f(((tb.get("val_2025") or {}).get("causal_first_trigger_games") or {}).get("realized_edge_vs_brownian_pp"), 2),
            "ho26_edge_pp": _opt_f(((tb.get("holdout_2026") or {}).get("causal_first_trigger_games") or {}).get("realized_edge_vs_brownian_pp"), 2),
            "oos27_edge_pp": _opt_f(((tb.get("oos_2027") or {}).get("causal_first_trigger_games") or {}).get("realized_edge_vs_brownian_pp"), 2),
        }
        tier_rows.append(row)
        if tk == "REGRESSION_BUY":
            headline_arb = row
    by_q = arb_root.get("trailing_favorite_comebacks_by_quarter_2025_2027") or {}
    by_q_compact = {
        q: {
            "n_games": _opt_i(((by_q.get(q) or {}).get("causal_first_trigger_games") or {}).get("n_games")),
            "actual_win_pct": _opt_f(((by_q.get(q) or {}).get("causal_first_trigger_games") or {}).get("edge_side_win_rate_pct"), 2),
            "brownian_prob_pct": _opt_f(((by_q.get(q) or {}).get("causal_first_trigger_games") or {}).get("edge_side_brownian_prob_pct"), 2),
            "realized_edge_pp": _opt_f(((by_q.get(q) or {}).get("causal_first_trigger_games") or {}).get("realized_edge_vs_brownian_pp"), 2),
            "delta_ll_bps": _opt_f(((by_q.get(q) or {}).get("causal_first_trigger_games") or {}).get("delta_ll_vs_brownian_bps"), 1),
        }
        for q in ("Q1", "Q2", "Q3") if isinstance(by_q.get(q), Mapping)
    }
    live_regression_arb: Dict[str, Any] = {
        "champion_model": "live_48m_v3",
        "v4_student_t_decision": str(v9_live_arb.get("decision") or "HELD_LIVE_48M_V3_CHAMPION"),
        "hold_diagnosis": str(v9_live_arb.get("hold_diagnosis") or ""),
        "headline": headline_arb,
        "tiers": tier_rows,
        "by_quarter_2025_2027": by_q_compact,
        "alert_spec": v9_live_arb.get("live_regression_alert_spec") or {},
    }

    # 3. Market +EV Pockets (Nov-Jan Healthy >=6pp +14.6% EV)
    ev_root = v8_mkt_res.get("market_edge_ev_pockets") if isinstance(v8_mkt_res.get("market_edge_ev_pockets"), Mapping) else {}
    ev_pl = ev_root.get("pooled_2021_2027") if isinstance(ev_root.get("pooled_2021_2027"), Mapping) else {}
    ev_cv = ev_root.get("cv_2021_2025") if isinstance(ev_root.get("cv_2021_2025"), Mapping) else {}
    ev_26 = ev_root.get("holdout_2026") if isinstance(ev_root.get("holdout_2026"), Mapping) else {}
    ev_27 = ev_root.get("forward_2027") if isinstance(ev_root.get("forward_2027"), Mapping) else {}
    pocket_specs = (
        ("nov_jan_healthy_par_lt_8", "edge_ge_6pp", "Nov–Jan Healthy (PAR < 8, Edge ≥ 6pp)"),
        ("nov_jan_healthy_par_lt_8", "edge_ge_4pp", "Nov–Jan Healthy (PAR < 8, Edge ≥ 4pp)"),
        ("nov_jan_healthy_par_lt_8", "edge_ge_8pp", "Nov–Jan Healthy (PAR < 8, Edge ≥ 8pp)"),
        ("nov_jan_healthy_par_lt_10", "edge_ge_6pp", "Nov–Jan Healthy (PAR < 10, Edge ≥ 6pp)"),
        ("oct_nov_healthy_par_lt_10", "edge_ge_6pp", "Oct–Nov Early (PAR < 10, Edge ≥ 6pp)"),
        ("non_april_healthy_par_lt_10", "edge_ge_6pp", "Non-April Healthy (PAR < 10, Edge ≥ 6pp)"),
    )
    ev_rows: list[Dict[str, Any]] = []
    for pkey, tkey, plbl in pocket_specs:
        d_pl = (ev_pl.get(pkey) or {}).get(tkey)
        if not isinstance(d_pl, Mapping):
            continue
        cv_roi = _opt_f(((ev_cv.get(pkey) or {}).get(tkey) or {}).get("fair_ev_roi_pct"), 2)
        ho_roi = _opt_f(((ev_26.get(pkey) or {}).get(tkey) or {}).get("fair_ev_roi_pct"), 2)
        o27_roi = _opt_f(((ev_27.get(pkey) or {}).get(tkey) or {}).get("fair_ev_roi_pct"), 2)
        note_parts = [p for p in (
            f"CV {cv_roi:+.1f}%" if cv_roi is not None else None,
            f"HO26 {ho_roi:+.1f}%" if ho_roi is not None else None,
            f"OOS27 {o27_roi:+.1f}%" if o27_roi is not None else None,
        ) if p]
        ev_rows.append({
            "key": tkey if pkey == "nov_jan_healthy_par_lt_8" else f"{pkey}_{tkey}",
            "pocket": pkey, "threshold": tkey, "label": plbl,
            "n_games": _opt_i(d_pl.get("n_games")), "wins": _opt_i(d_pl.get("wins")),
            "win_rate_pct": _opt_f(d_pl.get("win_rate_pct"), 2),
            "vegas_implied_pct": _opt_f(d_pl.get("vegas_implied_pct"), 2),
            "v8_avg_prob_pct": _opt_f(d_pl.get("v8_avg_prob_pct"), 2),
            "edge_vs_vegas_pp": _opt_f(d_pl.get("edge_vs_vegas_pp"), 2),
            "fair_ev_roi_pct": _opt_f(d_pl.get("fair_ev_roi_pct"), 2),
            "cv_ev_roi_pct": cv_roi, "ho26_ev_roi_pct": ho_roi, "oos27_ev_roi_pct": o27_roi,
            "split_note": " · ".join(note_parts),
        })
    market_ev_pockets: Dict[str, Any] = {
        "headline": ev_rows[0] if ev_rows else {},
        "pockets": ev_rows,
    }

    # 4. Honest Nonlinear Reject Audit (Bilinear / Residual GBDT / Quadratic Interactions)
    verdicts = v9_nonlin.get("verdicts") if isinstance(v9_nonlin.get("verdicts"), Mapping) else {}
    s2 = v9_nonlin.get("stage2_locked_oot_2021_2027") if isinstance(v9_nonlin.get("stage2_locked_oot_2021_2027"), Mapping) else {}
    v8_b_pl = (v9_nonlin.get("v8_linear_baseline") or {}).get("pooled_2021_2027") or {}
    a_sp = (s2.get("paradigm_A_bilinear_lg_ctr_best") or {}).get("splits") or {}
    b_sp = ((s2.get("paradigm_B_residual_gbdt") or {}).get("lgb_margin") or {}).get("splits") or {}
    c_root = s2.get("paradigm_C_pairwise_interactions") or {}
    c_sp = (c_root.get("C_vol_2f_PRIMARY") or {}).get("splits") or (c_root.get("C_vol_2f_PRIMARY") or {})
    nl_rows: list[Dict[str, Any]] = []
    for vkey, lbl, sp_map in (
        ("paradigm_A_bilinear_5v5", "Paradigm A · 5v5 Bilinear Matrix", a_sp),
        ("paradigm_B_residual_gbdt", "Paradigm B · Residual GBDT (LGBM/XGB)", b_sp),
        ("paradigm_C_pairwise_interactions", "Paradigm C · Quadratic / Pairwise Interactions", c_sp),
    ):
        vd = verdicts.get(vkey) if isinstance(verdicts.get(vkey), Mapping) else {}
        if not vd:
            continue
        sp_cv = sp_map.get("cv_2021_2025") or {}
        sp_26 = sp_map.get("holdout_2026") or {}
        sp_pl = sp_map.get("pooled_2021_2027") or {}
        p_bps, p_g, h_bps = _opt_f(sp_pl.get("delta_ll_bps_vs_v8"), 2), _opt_i(sp_pl.get("delta_games_vs_v8")), _opt_f(sp_26.get("delta_ll_bps_vs_v8"), 2)
        if vkey == "paradigm_C_pairwise_interactions" and h_bps is not None:
            p_delta_str = f"HO26 {h_bps:+.2f} bps · Pooled {p_bps:+.2f} bps ({p_g:+d}g)" if (p_bps is not None and p_g is not None) else f"HO26 {h_bps:+.2f} bps"
        elif p_bps is not None and p_g is not None:
            p_delta_str = f"{p_bps:+.2f} bps · {p_g:+d}g"
        else:
            p_delta_str = "REJECT"
        nl_rows.append({
            "key": vkey, "label": lbl, "verdict": str(vd.get("verdict") or "REJECT"),
            "promoted": bool(vd.get("promoted", False)),
            "cv_delta_bps": _opt_f(sp_cv.get("delta_ll_bps_vs_v8"), 2),
            "ho26_delta_bps": h_bps, "pooled_delta_bps": p_bps, "pooled_delta_games": p_g,
            "pooled_delta": p_delta_str, "reason": str(vd.get("reason") or ""),
        })
    nonlinear_reject_audit: Dict[str, Any] = {
        "winner": "regseason_v8 (Linear Huber 39f)",
        "v8_pooled_ll": _opt_f(v8_b_pl.get("log_loss"), 4) or 0.6006,
        "v8_pooled_games": f"{_opt_i(v8_b_pl.get('games_correct')) or 5175}/{_opt_i(v8_b_pl.get('games_total')) or 7644}",
        "summary": "All 3 nonlinear families (5v5 Bilinear, Residual GBDT, Quadratic Pairwise) failed strict OOT promotion gates; pure-linear regseason_v8 holds.",
        "paradigms": nl_rows,
    }

    return {
        "period_models_ladder": period_rows,
        "live_regression_arb": live_regression_arb,
        "market_ev_pockets": market_ev_pockets,
        "nonlinear_reject_audit": nonlinear_reject_audit,
    }

