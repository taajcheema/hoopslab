"""Pure-JSON NBA matchup inference service (zero pickle / zero sklearn runtime).

Loads pure-JSON ModelArtifact files for Regular Season (regseason_v1.json) and
Playoffs (playoffs_v1.json), delegates to ml.inference when available, and
provides an exact built-in stdlib logit/probit/Student-t evaluator with
guaranteed neutral-site antisymmetry |P(A,B) + P(B,A) - 1| <= 1e-12.
"""

from __future__ import annotations

import importlib
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

from api.app.exceptions import TeamNotFoundError, ValidationError
from api.shared.contracts import (
    LinkType,
    ModeType,
    ModelArtifact,
    PlayerImpactRow,
    PredictionRequest,
    PredictionResponse,
    SecondHalfRequest,
    SecondHalfResponse,
)
from api.shared.inference_v10_helpers import (
    build_v10_response_extras,
    compute_v10_matchup_features,
    evaluate_second_half_pure,
    extract_props_miss_weights,
    is_market_hybrid_artifact_v10,
    lookup_props_oracle,
    norm_player_token,
    resolve_hybrid_base_version_v10,
    score_v10_market_shock_blend,
)
from api.shared.inference_v7_helpers import (
    build_matchup_decision_tier,
    eval_artifact_sigma,
    resolve_override_vacated_mins,
    score_market_hybrid_blend,
)
from api.shared.inference_v8_helpers import (
    build_v8_response_extras,
    compute_v8_matchup_features,
    resolve_matchup_month,
    score_v8_market_shock_blend,
)
from api.shared.storage import INJURY_WEIGHTS, LocalStorageService, get_storage
from api.shared.storage_v6_helpers import compute_v6_matchup_features
from api.shared.storage_v7_helpers import (
    artifact_model_family,
    build_darko_replacement_payload,
    build_four_factors_mov_payload,
    compute_v7_matchup_features,
    format_model_version,
)

logger = logging.getLogger(__name__)

_SQRT_2 = math.sqrt(2.0)

# Baseline NBA quantitative constants (used when trained JSON artifacts are absent)
_REGSEASON_HCA_PTS = 2.6
_PLAYOFFS_HCA_PTS = 3.2
_REGSEASON_SIGMA = 12.2
_PLAYOFFS_SIGMA = 11.4
_UNKNOWN_OUT_PLAYER_FALLBACK_PAR = 0.25


def apply_link(z: float, link: LinkType = "logit") -> float:
    """Apply pure-stdlib probability link function (exact odd symmetry around 0.5)."""
    zc = max(-36.0, min(36.0, float(z)))
    if link == "logit":
        if zc >= 0.0:
            ez = math.exp(-zc)
            return 1.0 / (1.0 + ez)
        ez = math.exp(zc)
        return ez / (1.0 + ez)
    if link == "probit":
        return 0.5 * (1.0 + math.erf(zc / _SQRT_2))
    if link == "t20":
        return _student_t_cdf_even(zc, 20)
    if link == "t10":
        return _student_t_cdf_even(zc, 10)
    # Default safe logit
    return apply_link(zc, "logit")


def _student_t_cdf_even(x: float, df: int) -> float:
    """Exact closed-form Student-t CDF for even integer degrees of freedom (df=2m)."""
    m = df // 2
    denom = x * x + float(df)
    ratio = float(df) / denom
    term = 1.0
    total = 1.0
    for k in range(1, m):
        term *= ((2.0 * k - 1.0) / (2.0 * k)) * ratio
        total += term
    cdf = 0.5 + (x / (2.0 * math.sqrt(denom))) * total
    return max(0.0, min(1.0, cdf))


def prob_to_spread_approx(prob: float, sigma_margin: float) -> float:
    """Convert win probability to fair point spread via Acklam-free probit approximation."""
    p = max(1e-6, min(1.0 - 1e-6, prob))
    # Invert erf via binary search (exact to ~1e-13 in 52 iterations, exact odd symmetry)
    lo, hi = -8.0, 8.0
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / _SQRT_2)) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) * sigma_margin


def _try_ml_inference():
    """Optional dynamic import of ml.inference if present in workspace."""
    try:
        return importlib.import_module("ml.inference")
    except Exception:
        return None


def _resolve_team_injuries_and_par(
    profile: Dict[str, Any],
    override_out: List[str],
    *,
    override_active: Optional[List[str]] = None,
    props_miss_weights: Optional[Dict[str, float]] = None,
    replacement_bpm: float = -4.0,
) -> Tuple[float, float, float, float, float, float, List[PlayerImpactRow]]:
    """Compute effective (active_par, missing_par, override_delta, top3, top2, best, injury_rows)."""
    roster: List[PlayerImpactRow] = profile.get("roster", [])
    override_tokens = [norm_player_token(x) for x in override_out if str(x).strip()]
    raw_by_norm = {norm_player_token(x): str(x).strip() for x in override_out if str(x).strip()}
    active_tokens = [norm_player_token(x) for x in (override_active or []) if str(x).strip()]
    props_w = {norm_player_token(k): max(0.0, min(1.0, float(v))) for k, v in (props_miss_weights or {}).items() if str(k).strip()}
    matched_tokens, eff_pars, injury_rows = set(), [], []
    pace_sc = float(profile.get("pace", 99.0)) / 100.0
    use_custom_floor = abs(replacement_bpm - (-4.0)) > 1e-6
    effective_active = effective_missing = baseline_missing = 0.0

    def _hit(toks: List[str], pid_n: str, nm_n: str) -> Optional[str]:
        for t in toks:
            if t and (t == pid_n or t == nm_n or (len(t) >= 5 and (t in nm_n or nm_n in t))):
                return t
        return None

    for player in roster:
        base_weight = INJURY_WEIGHTS.get(player.injury_status, 0.0)
        par = (
            max(0.0, float(player.bpm_pit) - replacement_bpm) * pace_sc * (float(player.mpg) / 48.0)
            if use_custom_floor
            else max(0.0, float(player.par_pts))
        )
        baseline_missing += par * base_weight
        pid_l, name_l = norm_player_token(player.player_id), norm_player_token(player.name)
        m_out = _hit(override_tokens, pid_l, name_l)
        if m_out is not None:
            matched_tokens.add(m_out)
        is_act = (m_out is None) and (_hit(active_tokens, pid_l, name_l) is not None)
        pw = props_w.get(pid_l) if pid_l in props_w else props_w.get(name_l)

        if m_out is not None:
            effective_missing += max(par, 0.25)
            eff_pars.append(0.0)
            injury_rows.append(player.model_copy(update={"injury_status": "Out", "injury_note": player.injury_note or "Manual override (Out)"}))
        elif is_act:
            ew = pw if (pw is not None and pw > 0.0) else 0.0
            effective_missing += par * ew
            act_p = par * (1.0 - ew)
            effective_active += act_p
            eff_pars.append(act_p)
        else:
            ew = max(base_weight, pw) if pw is not None else base_weight
            effective_missing += par * ew
            act_p = par * (1.0 - ew)
            effective_active += act_p
            eff_pars.append(act_p)
            if player.injury_status != "Active":
                injury_rows.append(player.model_copy())
            elif pw is not None and pw >= 0.20:
                injury_rows.append(player.model_copy(update={"injury_status": "Doubtful" if pw >= 0.70 else "Questionable", "injury_note": f"Props Oracle ({int(round((1.0 - pw) * 100))}% implied mins)"}))

    for tok in [t for t in override_tokens if t and t not in matched_tokens]:
        effective_missing += _UNKNOWN_OUT_PLAYER_FALLBACK_PAR
        effective_active = max(0.0, effective_active - _UNKNOWN_OUT_PLAYER_FALLBACK_PAR)
        injury_rows.append(PlayerImpactRow(player_id=f"{profile['team_id']}_override_{tok}", name=raw_by_norm.get(tok, tok), team_id=profile["team_id"], position=None, mpg=6.0, gp=0, bpm_pit=-2.5, par_pts=_UNKNOWN_OUT_PLAYER_FALLBACK_PAR, injury_status="Out", injury_note="Unmatched DNP (non-rotation fallback)"))

    eff_pars.sort(reverse=True)
    override_delta = effective_missing - baseline_missing
    if not use_custom_floor:
        effective_active = max(0.0, float(profile["active_par"]) - override_delta)
        if not override_tokens and not active_tokens and not props_w:
            top3, top2, best = float(profile.get("top3_par", sum(eff_pars[:3]))), float(profile.get("top2_par", sum(eff_pars[:2]))), float(profile.get("best_par", eff_pars[0] if eff_pars else 0.0))
        else:
            top3, top2, best = sum(eff_pars[:3]), sum(eff_pars[:2]), (eff_pars[0] if eff_pars else 0.0)
    else:
        top3, top2, best = sum(eff_pars[:3]), sum(eff_pars[:2]), (eff_pars[0] if eff_pars else 0.0)
    return effective_active, effective_missing, override_delta, top3, top2, best, injury_rows


def _build_matchup_context(
    home_prof: Dict[str, Any],
    away_prof: Dict[str, Any],
    req: PredictionRequest,
    storage: LocalStorageService,
    *,
    home_active_players: Optional[List[str]] = None,
    away_active_players: Optional[List[str]] = None,
    home_props_miss: Optional[Dict[str, float]] = None,
    away_props_miss: Optional[Dict[str, float]] = None,
    game_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble antisymmetric matchup features and explicit contextual adjustments."""
    repl_floor = -2.0 if req.mode == "playoffs" else -4.0
    h_active_par, h_missing_par, h_override_par, h_top3, h_top2, h_best, h_inj_rows = (
        _resolve_team_injuries_and_par(
            home_prof,
            req.home_out_players,
            override_active=home_active_players,
            props_miss_weights=home_props_miss,
            replacement_bpm=repl_floor,
        )
    )
    a_active_par, a_missing_par, a_override_par, a_top3, a_top2, a_best, a_inj_rows = (
        _resolve_team_injuries_and_par(
            away_prof,
            req.away_out_players,
            override_active=away_active_players,
            props_miss_weights=away_props_miss,
            replacement_bpm=repl_floor,
        )
    )
    h_roster_par_net = float(home_prof.get("roster_par_net", home_prof["adj_net"])) - 0.85 * h_override_par
    a_roster_par_net = float(away_prof.get("roster_par_net", away_prof["adj_net"])) - 0.85 * a_override_par

    # Positive injury_adj_pts favors home (away is missing more PAR than home)
    # Dampen slightly (0.85) to account for bench minute replacement elasticity
    injury_adj_pts = 0.85 * (a_missing_par - h_missing_par)

    # Rest & Back-to-Back adjustments
    h_rest = 2 if req.home_rest_days is None else int(req.home_rest_days)
    a_rest = 2 if req.away_rest_days is None else int(req.away_rest_days)
    rest_diff = max(-3, min(3, h_rest - a_rest))

    h_b2b = bool(req.home_b2b) if req.home_b2b is not None else (h_rest == 0)
    a_b2b = bool(req.away_b2b) if req.away_b2b is not None else (a_rest == 0)
    b2b_diff = (1.0 if h_b2b else 0.0) - (1.0 if a_b2b else 0.0)

    if req.neutral:
        b2b_pts = -1.75 * b2b_diff
        travel = {"distance_miles": 0.0, "tz_delta": 0.0, "altitude_shock": 0.0}
        travel_pts = 0.0
        altitude_pts = 0.0
    else:
        b2b_pts = (-1.60 if h_b2b else 0.0) + (1.90 if a_b2b else 0.0)
        travel = storage.get_travel_context(home_prof["team_id"], away_prof["team_id"])
        dist = travel["distance_miles"]
        travel_pts = 0.35 * max(0.0, (dist - 1200.0) / 1000.0) + 0.20 * max(0.0, travel["tz_delta"] - 1.0)
        altitude_pts = 0.85 * travel["altitude_shock"]

    rest_pts = 0.40 * float(rest_diff)
    rest_travel_adj_pts = rest_pts + b2b_pts + travel_pts + altitude_pts

    h_gp = int(home_prof.get("gp", int(home_prof["wins"]) + int(home_prof["losses"])))
    a_gp = int(away_prof.get("gp", int(away_prof["wins"]) + int(away_prof["losses"])))
    min_gp = float(min(h_gp, a_gp))
    h_wpct = float(home_prof.get("win_pct", float(home_prof["wins"]) / max(1, h_gp)))
    a_wpct = float(away_prof.get("win_pct", float(away_prof["wins"]) / max(1, a_gp)))

    series_lead_diff = float(req.series_home_wins - req.series_away_wins)
    series_game_num = float(req.series_home_wins + req.series_away_wins + 1)
    prior_round_g12 = float(req.prior_round_games_diff) if series_game_num <= 2.0 else 0.0
    early_prior_net_diff = math.exp(-max(0.0, min_gp) / 10.0) * (
        float(home_prof.get("prior_net", 0.0)) - float(away_prof.get("prior_net", 0.0))
    )
    v6_extra = compute_v6_matchup_features(
        home_prof, away_prof, storage.get_league_baselines(),
        min_gp=min_gp, h_b2b=h_b2b, a_b2b=a_b2b, h_top2=h_top2, a_top2=a_top2,
        h_missing_par=h_missing_par, a_missing_par=a_missing_par,
        h_override_par=h_override_par, a_override_par=a_override_par,
        is_national_tv=bool(req.is_national_tv), neutral=req.neutral,
    )
    h_ov_vac = resolve_override_vacated_mins(home_prof, req.home_out_players, override_active=home_active_players, props_miss_weights=home_props_miss)
    a_ov_vac = resolve_override_vacated_mins(away_prof, req.away_out_players, override_active=away_active_players, props_miss_weights=away_props_miss)
    ff_meta = storage.get_four_factors_meta()
    v7_extra = compute_v7_matchup_features(
        home_prof, away_prof, ff_meta["league_baselines"],
        h_override_par=h_override_par, a_override_par=a_override_par,
        h_override_vac_mins=h_ov_vac, a_override_vac_mins=a_ov_vac,
        series_prev_3p_lg_luck_diff=float(req.series_prev_3p_lg_luck_diff),
    )
    v8_extra = compute_v8_matchup_features(
        home_prof, away_prof, neutral=req.neutral,
        h_override_par=h_override_par, a_override_par=a_override_par, game_date=game_date,
    )
    v10_extra = compute_v10_matchup_features(
        home_prof, away_prof, storage.get_v10_baselines()["qsq_baselines"],
        neutral=req.neutral,
        series_prev_qsq_3p_luck_fb_diff=float(req.series_prev_qsq_3p_luck_fb_diff),
        series_prev_3p_lg_luck_diff=float(req.series_prev_3p_lg_luck_diff),
    )

    features: Dict[str, float] = {
        "adj_net_diff": float(home_prof["adj_net"]) - float(away_prof["adj_net"]),
        "net_rtg_diff": float(home_prof["adj_net"]) - float(away_prof["adj_net"]),
        "adj_ortg_diff": float(home_prof["adj_ortg"]) - float(away_prof["adj_ortg"]),
        "adj_drtg_diff": float(home_prof["adj_drtg"]) - float(away_prof["adj_drtg"]),
        "def_3opp_luck_slow": float(home_prof.get("def_3opp_luck_slow", 0.0)) - float(away_prof.get("def_3opp_luck_slow", 0.0)),
        "fast_drtg_3opp_delta": float(home_prof.get("fast_drtg_3opp_delta", 0.0)) - float(away_prof.get("fast_drtg_3opp_delta", 0.0)),
        "fast_def_3luck_delta": float(home_prof.get("fast_def_3luck_delta", 0.0)) - float(away_prof.get("fast_def_3luck_delta", 0.0)),
        "pace_diff": float(home_prof["pace"]) - float(away_prof["pace"]),
        "pace_sum": float(home_prof["pace"]) + float(away_prof["pace"]),
        "playoff_top8_net_diff": float(home_prof["playoff_top8_net"]) - float(away_prof["playoff_top8_net"]),
        "top8_net_diff": float(home_prof["playoff_top8_net"]) - float(away_prof["playoff_top8_net"]),
        "last10_net_diff": float(home_prof["last10_net"]) - float(away_prof["last10_net"]),
        "l10_net_diff": float(home_prof["last10_net"]) - float(away_prof["last10_net"]),
        "active_par_diff": h_active_par - a_active_par,
        "missing_par_diff": h_missing_par - a_missing_par,
        "injury_par_diff": a_missing_par - h_missing_par,
        "injury_adj_pts": injury_adj_pts,
        "roster_par_net_diff": h_roster_par_net - a_roster_par_net,
        "lineup_med_diff": float(home_prof.get("lineup_med_net", 0.0)) - float(away_prof.get("lineup_med_net", 0.0)),
        "lineup_upgrade_diff": float(home_prof.get("lineup_upgrade", 0.0)) - float(away_prof.get("lineup_upgrade", 0.0)),
        "top3_par_diff": h_top3 - a_top3,
        "top2_par_diff": h_top2 - a_top2,
        "best_par_diff": h_best - a_best,
        "tank_diff": float(home_prof.get("tank_flag", 0.0)) - float(away_prof.get("tank_flag", 0.0)),
        "early_prior_net_diff": early_prior_net_diff,
        "min_gp": min_gp,
        "win_pct_diff": h_wpct - a_wpct,
        "rest_diff": float(rest_diff),
        "rest_days_diff": float(rest_diff),
        "b2b_diff": b2b_diff,
        "home_b2b": 1.0 if h_b2b else 0.0,
        "away_b2b": 1.0 if a_b2b else 0.0,
        "rest_travel_adj_pts": rest_travel_adj_pts,
        "travel_miles": 0.0 if req.neutral else travel["distance_miles"],
        "tz_delta": 0.0 if req.neutral else travel["tz_delta"],
        "altitude_shock": 0.0 if req.neutral else travel["altitude_shock"],
        "is_home": 0.0 if req.neutral else 1.0,
        "hca": 0.0 if req.neutral else 1.0,
        "series_lead_diff": series_lead_diff,
        "series_game_num": series_game_num,
        "prev_winner_home": float(req.prev_winner_home),
        "prior_round_games_g12_diff": prior_round_g12,
        **v6_extra,
        **v7_extra,
        **v8_extra,
        **v10_extra,
    }

    return {
        "features": features,
        "injury_adj_pts": injury_adj_pts,
        "rest_travel_adj_pts": rest_travel_adj_pts,
        "home_injuries": h_inj_rows,
        "away_injuries": a_inj_rows,
        "h_override_par": h_override_par,
        "a_override_par": a_override_par,
        "h_missing_par": h_missing_par,
        "a_missing_par": a_missing_par,
        "h_b2b": h_b2b,
        "a_b2b": a_b2b,
        "h_repl_sav_eff": float(v7_extra["home_repl_savings_eff"]),
        "a_repl_sav_eff": float(v7_extra["away_repl_savings_eff"]),
        "total_missing_par": h_missing_par + a_missing_par,
        "close_win_luck_diff": float(home_prof.get("close_win_luck", 0.0)) - float(away_prof.get("close_win_luck", 0.0)),
        "home_prior_cont_played": float(home_prof.get("prior_cont_played", 0.65)),
        "away_prior_cont_played": float(away_prof.get("prior_cont_played", 0.65)),
    }


def _eval_linear_block(
    block,
    features: Dict[str, float],
    neutral: bool,
) -> Tuple[float, Dict[str, float]]:
    """Evaluate a pure-JSON LinearBlock and return (score, per-feature contributions)."""
    score = 0.0 if neutral else float(block.intercept)
    contribs: Dict[str, float] = {}
    for feat_name, coef, mean, std in zip(block.features, block.coef, block.mean, block.std):
        val = float(features.get(feat_name, 0.0))
        denom = float(std) if abs(float(std)) > 1e-12 else 1.0
        center = 0.0 if neutral else float(mean)
        c = float(coef) * ((val - center) / denom)
        score += c
        contribs[feat_name] = c
    return score, contribs


def _score_baseline(
    ctx: Dict[str, Any],
    mode: ModeType,
    neutral: bool,
) -> Tuple[float, float, float, float, Dict[str, float]]:
    """Deterministic quantitative baseline scorer (returns z, spread, sigma, hca_pts, contribs)."""
    f = ctx["features"]
    injury_adj = ctx["injury_adj_pts"]
    rest_travel_adj = ctx["rest_travel_adj_pts"]

    if mode == "playoffs":
        sigma = _PLAYOFFS_SIGMA
        hca_pts = 0.0 if neutral else _PLAYOFFS_HCA_PTS
        net_comp = 0.45 * f["adj_net_diff"]
        top8_comp = 0.50 * f["playoff_top8_net_diff"]
        l10_comp = 0.05 * f["last10_net_diff"]
        # Playoff series context: subtle trailing-team urgency when down in series
        series_comp = -0.25 * f["series_lead_diff"]
        contribs = {
            "adj_net_diff": net_comp,
            "playoff_top8_net_diff": top8_comp,
            "last10_net_diff": l10_comp,
            "injury_adj_pts": injury_adj,
            "rest_travel_adj_pts": rest_travel_adj,
            "series_context": series_comp,
            "hca_pts": hca_pts,
        }
        spread = net_comp + top8_comp + l10_comp + injury_adj + rest_travel_adj + series_comp + hca_pts
    else:
        sigma = _REGSEASON_SIGMA
        hca_pts = 0.0 if neutral else _REGSEASON_HCA_PTS
        net_comp = 0.78 * f["adj_net_diff"]
        l10_comp = 0.14 * f["last10_net_diff"]
        par_comp = 0.10 * f["active_par_diff"]
        contribs = {
            "adj_net_diff": net_comp,
            "last10_net_diff": l10_comp,
            "active_par_diff": par_comp,
            "injury_adj_pts": injury_adj,
            "rest_travel_adj_pts": rest_travel_adj,
            "hca_pts": hca_pts,
        }
        spread = net_comp + l10_comp + par_comp + injury_adj + rest_travel_adj + hca_pts

    z = spread / sigma
    return z, spread, sigma, hca_pts, contribs


def _score_artifact(
    artifact: ModelArtifact,
    ctx: Dict[str, Any],
    mode: ModeType,
    neutral: bool,
) -> Tuple[float, float, float, float, Dict[str, float]]:
    """Score a pure-JSON ModelArtifact, injecting dynamic injury/rest overrides if unmodeled."""
    f = ctx["features"]
    z_raw, contribs = _eval_linear_block(artifact.linear, f, neutral=neutral)
    sigma = float(artifact.sigma_margin or (_PLAYOFFS_SIGMA if mode == "playoffs" else _REGSEASON_SIGMA))

    feat_set = set(artifact.linear.features)
    has_injury_feat = bool(feat_set & {"missing_par_diff", "injury_par_diff", "injury_adj_pts", "active_par_diff"})
    has_rest_feat = bool(feat_set & {"rest_diff", "rest_days_diff", "b2b_diff", "rest_travel_adj_pts"})

    # Convert dynamic point adjustments into link-space delta if not already modeled in artifact
    extra_pts = 0.0
    if not has_injury_feat:
        extra_pts += ctx["injury_adj_pts"]
        contribs["injury_adj_pts"] = ctx["injury_adj_pts"]
    if not has_rest_feat:
        extra_pts += ctx["rest_travel_adj_pts"]
        contribs["rest_travel_adj_pts"] = ctx["rest_travel_adj_pts"]

    # Calibration scale for link space
    cal_key = "neutral" if neutral else "home"
    cal = artifact.calibration.get(cal_key)
    temp = max(1e-6, float(cal.temp)) if cal else 1.0
    cal_intercept = 0.0 if neutral else (float(cal.intercept) if cal else 0.0)

    # Scale point delta into link space (logit ~= 1.702 * probit)
    link_scale = (1.702 / sigma) if artifact.link == "logit" else (1.0 / sigma)
    z_cal = (z_raw + cal_intercept) / temp + extra_pts * link_scale

    if artifact.margin_linear is not None:
        spread, _ = _eval_linear_block(artifact.margin_linear, f, neutral=neutral)
        spread += extra_pts
    else:
        prob = apply_link(z_cal, artifact.link)
        spread = prob_to_spread_approx(prob, sigma)

    if neutral:
        hca_pts = 0.0
    else:
        # Estimate HCA contribution from calibration intercept or mode default
        z_neutral_est, _ = _eval_linear_block(artifact.linear, {**f, "is_home": 0.0, "hca": 0.0}, neutral=True)
        z_home_delta = (z_raw + cal_intercept) / temp - z_neutral_est / temp
        hca_pts = z_home_delta / link_scale if abs(z_home_delta) > 1e-9 else (
            _PLAYOFFS_HCA_PTS if mode == "playoffs" else _REGSEASON_HCA_PTS
        )

    return z_cal, spread, sigma, hca_pts, contribs


def _swap_request(req: PredictionRequest, home_id: str, away_id: str) -> PredictionRequest:
    """Create the exact mirror PredictionRequest with home and away swapped."""
    return PredictionRequest(
        home_team=away_id,
        away_team=home_id,
        mode=req.mode,
        model_version=req.model_version,
        neutral=req.neutral,
        is_national_tv=req.is_national_tv,
        home_rest_days=req.away_rest_days,
        away_rest_days=req.home_rest_days,
        home_b2b=req.away_b2b,
        away_b2b=req.home_b2b,
        home_out_players=list(req.away_out_players),
        away_out_players=list(req.home_out_players),
        series_home_wins=req.series_away_wins,
        series_away_wins=req.series_home_wins,
        prev_winner_home=-float(req.prev_winner_home),
        prior_round_games_diff=-float(req.prior_round_games_diff),
        series_prev_3p_lg_luck_diff=-float(req.series_prev_3p_lg_luck_diff),
        series_prev_qsq_3p_luck_fb_diff=-float(req.series_prev_qsq_3p_luck_fb_diff),
        market_ou=req.market_ou,
        open_ou=req.open_ou,
        officials=list(req.officials),
        apply_props_oracle=req.apply_props_oracle,
    )


class InferenceService:
    """Matchup scoring service wrapping pure-JSON artifacts & baseline fallback."""

    def __init__(self, storage: Optional[LocalStorageService] = None) -> None:
        self.storage = storage or get_storage()

    def get_model_version(self, mode: ModeType = "regseason", version: Optional[str] = None) -> str:
        return format_model_version(self.storage.load_model_artifact(mode, version=version), mode)

    def predict_second_half(self, req: SecondHalfRequest) -> SecondHalfResponse:
        """Evaluate Halftime 2H winner/margin & full-game win prob via second_half_v1.json."""
        return evaluate_second_half_pure(
            req, storage=self.storage, build_ctx_fn=_build_matchup_context,
            eval_linear_fn=_eval_linear_block, apply_link_fn=apply_link,
        )

    def _eval_with_artifact(
        self,
        artifact: Optional[ModelArtifact],
        ctx: Dict[str, Any],
        mode: ModeType,
        neutral: bool,
        ml_scorer: Any = None,
    ) -> Tuple[float, float, float, float, Dict[str, float]]:
        if artifact is not None:
            if callable(ml_scorer):
                try:
                    res = ml_scorer(artifact, ctx["features"], neutral=neutral)
                    if isinstance(res, tuple) and len(res) == 5:
                        return res
                except Exception as exc:
                    logger.debug("ml.inference delegation fallback: %s", exc)
            return _score_artifact(artifact, ctx, mode, neutral=neutral)
        return _score_baseline(ctx, mode, neutral=neutral)

    def predict_matchup(
        self,
        req: PredictionRequest,
        *,
        home_active_players: Optional[List[str]] = None,
        away_active_players: Optional[List[str]] = None,
        market_prob_override: Optional[float] = None,
        steam_override: Optional[Any] = None,
        disable_market: bool = False,
        game_date: Optional[str] = None,
    ) -> PredictionResponse:
        """Predict single-game win probabilities, fair spread, sigma_i, injuries, steam, and decision tier."""
        home_id = self.storage.resolve_team_id(req.home_team)
        if not home_id:
            raise TeamNotFoundError(req.home_team)
        away_id = self.storage.resolve_team_id(req.away_team)
        if not away_id:
            raise TeamNotFoundError(req.away_team)
        if home_id == away_id:
            raise ValidationError("home_team and away_team must be different teams")

        profiles = self.storage.get_team_profiles()
        home_prof = profiles[home_id]
        away_prof = profiles[away_id]

        if disable_market:
            steam = None
            mkt_prob_home = None
        else:
            steam = (
                steam_override
                if steam_override is not None
                else self.storage.get_kalshi_game_steam(
                    home_id, away_id, game_date=game_date, prefer_pretip=True
                )
            )
            if market_prob_override is not None:
                mkt_prob_home = float(market_prob_override)
            else:
                mkt_prob_home = steam.market_home_prob if (steam and steam.market_home_prob is not None) else None

        artifact = self.storage.load_model_artifact(req.mode, version=req.model_version)
        is_market_hybrid = is_market_hybrid_artifact_v10(artifact)
        art_fam = artifact_model_family(artifact)
        base_ver_for_hybrid = resolve_hybrid_base_version_v10(art_fam)
        base_art_for_hybrid = (
            self.storage.load_model_artifact("regseason", version=base_ver_for_hybrid)
            if is_market_hybrid
            else None
        )

        # Graceful fallback from v8/v7/v6_market -> base model when no live market quote exists
        if is_market_hybrid and mkt_prob_home is None:
            artifact = base_art_for_hybrid or self.storage.load_model_artifact("regseason")
            is_market_hybrid = False
            art_fam = artifact_model_family(artifact)

        model_version = format_model_version(artifact, req.mode)
        month = resolve_matchup_month(game_date, self.storage)
        h_rem = int(home_prof.get("games_rem", max(0, 82 - int(home_prof.get("gp", 20)))))
        a_rem = int(away_prof.get("games_rem", max(0, 82 - int(away_prof.get("gp", 20)))))
        games_rem_min = float(min(h_rem, a_rem))

        h_props_w: Optional[Dict[str, float]] = None
        a_props_w: Optional[Dict[str, float]] = None
        props_oracle_pre: Optional[Dict[str, Any]] = None
        props_applied_notes: Optional[List[Dict[str, Any]]] = None
        if req.apply_props_oracle and not disable_market:
            props_oracle_pre, _ = lookup_props_oracle(
                self.storage.get_player_props_snapshot(), home_id, away_id, neutral=req.neutral
            )
            h_props_w, a_props_w, props_applied_notes = extract_props_miss_weights(props_oracle_pre, home_id, away_id)

        ctx_ab = _build_matchup_context(
            home_prof, away_prof, req, self.storage,
            home_active_players=home_active_players, away_active_players=away_active_players,
            home_props_miss=h_props_w, away_props_miss=a_props_w, game_date=game_date,
        )
        ctx_ba = (
            _build_matchup_context(
                away_prof, home_prof, _swap_request(req, home_id, away_id), self.storage,
                home_active_players=away_active_players, away_active_players=home_active_players,
                home_props_miss=a_props_w, away_props_miss=h_props_w, game_date=game_date,
            )
            if req.neutral
            else None
        )

        ml_mod = _try_ml_inference()
        ml_scorer = getattr(ml_mod, "score_pure_json_artifact", None) if ml_mod else None
        lg_base = self.storage.get_league_baselines()
        shock_gate_info: Optional[Dict[str, float]] = None

        def _eval_one(ctx: Dict[str, Any], neutral: bool, mkt_p: Optional[float]):
            nonlocal shock_gate_info
            if is_market_hybrid and artifact is not None and mkt_p is not None:
                base_art = base_art_for_hybrid or self.storage.load_model_artifact("regseason")
                z_b, sp_b, _, hca_b, c_b = self._eval_with_artifact(base_art, ctx, "regseason", neutral, ml_scorer)
                if art_fam in ("nba_regseason_v10_market", "nba_regseason_v8_market"):
                    blend_fn = score_v10_market_shock_blend if art_fam == "nba_regseason_v10_market" else score_v8_market_shock_blend
                    z_m, sp_m, sig_m, hca_m, c_m, ginfo = blend_fn(
                        artifact, z_b, sp_b, hca_b, c_b, ctx["features"]["min_gp"], mkt_p,
                        month=month, games_rem_min=games_rem_min,
                        total_missing_par=float(ctx.get("total_missing_par", 0.0)), neutral=neutral,
                        eval_linear_fn=_eval_linear_block, prob_to_spread_fn=prob_to_spread_approx,
                        apply_link_fn=apply_link,
                    )
                    shock_gate_info = ginfo
                    return z_m, sp_m, sig_m, hca_m, c_m
                return score_market_hybrid_blend(
                    artifact, z_b, hca_b, c_b, ctx["features"]["min_gp"], mkt_p, neutral,
                    eval_linear_fn=_eval_linear_block, prob_to_spread_fn=prob_to_spread_approx,
                    apply_link_fn=apply_link,
                )
            return self._eval_with_artifact(artifact, ctx, req.mode, neutral, ml_scorer)

        link: LinkType = artifact.link if artifact is not None else "probit"

        if req.neutral and ctx_ba is not None:
            mkt_ba = (1.0 - mkt_prob_home) if mkt_prob_home is not None else None
            z_ab, spread_ab, sig_c_ab, _, c_ab = _eval_one(ctx_ab, True, mkt_prob_home)
            z_ba, spread_ba, sig_c_ba, _, c_ba = _eval_one(ctx_ba, True, mkt_ba)

            z_final = 0.5 * (z_ab - z_ba)
            spread_final = 0.5 * (spread_ab - spread_ba)
            sig_ab, _, _ = eval_artifact_sigma(
                artifact, home_prof, away_prof, ctx_ab, lg_base,
                mu_pred=spread_final, const_sigma=sig_c_ab, neutral=True,
            )
            sig_ba, _, _ = eval_artifact_sigma(
                artifact, away_prof, home_prof, ctx_ba, lg_base,
                mu_pred=-spread_final, const_sigma=sig_c_ba, neutral=True,
            )
            sigma_final = 0.5 * (sig_ab + sig_ba)
            hca_pts = 0.0
            all_keys = set(c_ab.keys()) | set(c_ba.keys())
            contribs = {
                k: round(0.5 * (c_ab.get(k, 0.0) - c_ba.get(k, 0.0)), 4)
                for k in sorted(all_keys)
            }
            win_prob_home = apply_link(z_final, link)
            win_prob_away = 1.0 - win_prob_home
        else:
            z_final, spread_final, sig_c, hca_pts, c_ab = _eval_one(ctx_ab, False, mkt_prob_home)
            sigma_final, _, _ = eval_artifact_sigma(
                artifact, home_prof, away_prof, ctx_ab, lg_base,
                mu_pred=spread_final, const_sigma=sig_c, neutral=False,
            )
            contribs = {k: round(float(v), 4) for k, v in c_ab.items()}
            win_prob_home = apply_link(z_final, link)
            win_prob_away = 1.0 - win_prob_home

        decision_tier = build_matchup_decision_tier(
            storage=self.storage, eval_art_fn=self._eval_with_artifact,
            eval_linear_fn=_eval_linear_block, prob_to_spread_fn=prob_to_spread_approx,
            apply_link_fn=apply_link, artifact=artifact, is_market_hybrid=is_market_hybrid,
            mode=req.mode, neutral=req.neutral, win_prob_home=win_prob_home,
            z_final=z_final, spread_final=spread_final, sigma_final=sigma_final,
            home_id=home_id, away_id=away_id, home_prof=home_prof, away_prof=away_prof,
            ctx_ab=ctx_ab, ctx_ba=ctx_ba, mkt_prob_home=mkt_prob_home, ml_scorer=ml_scorer,
        )

        ff_mov = build_four_factors_mov_payload(home_prof, away_prof, self.storage.get_four_factors_meta())
        darko_repl = build_darko_replacement_payload(
            home_prof, away_prof, h_b2b=bool(ctx_ab["h_b2b"]), a_b2b=bool(ctx_ab["a_b2b"]),
            h_repl_sav_eff=float(ctx_ab["h_repl_sav_eff"]), a_repl_sav_eff=float(ctx_ab["a_repl_sav_eff"]),
        )
        first_half, first_quarter, v8_context = build_v8_response_extras(
            storage=self.storage, mode=req.mode, neutral=req.neutral,
            home_prof=home_prof, away_prof=away_prof, ctx_ab=ctx_ab, ctx_ba=ctx_ba,
            artifact=artifact, z_final=z_final, win_prob_home=win_prob_home,
            mkt_prob_home=mkt_prob_home, shock_gate_info=shock_gate_info,
            month=month, games_rem_min=games_rem_min,
            eval_art_fn=self._eval_with_artifact, apply_link_fn=apply_link, ml_scorer=ml_scorer,
        )
        totals, qsq_profile, props_oracle = build_v10_response_extras(
            storage=self.storage, req=req, home_id=home_id, away_id=away_id,
            home_prof=home_prof, away_prof=away_prof, ctx_ab=ctx_ab, disable_market=disable_market,
            props_oracle_override=props_oracle_pre, props_applied_notes=props_applied_notes,
        )
        sigma_out = round(sigma_final, 3) if not req.neutral else sigma_final

        return PredictionResponse(
            home_team=home_id, away_team=away_id, mode=req.mode, neutral=req.neutral,
            model_version=model_version, win_prob_home=win_prob_home, win_prob_away=win_prob_away,
            fair_spread_home=round(spread_final, 4) if not req.neutral else spread_final,
            sigma_margin=sigma_out,
            sigma_band_68=[round(spread_final - sigma_final, 2), round(spread_final + sigma_final, 2)],
            sigma_ratio=round(sigma_final / 13.52, 4),
            injury_adj_pts=round(ctx_ab["injury_adj_pts"], 4) if not req.neutral else ctx_ab["injury_adj_pts"],
            rest_travel_adj_pts=(round(ctx_ab["rest_travel_adj_pts"], 4) if not req.neutral else ctx_ab["rest_travel_adj_pts"]),
            hca_pts=round(hca_pts, 4) if not req.neutral else 0.0,
            feature_contributions=contribs,
            home_injuries=ctx_ab["home_injuries"], away_injuries=ctx_ab["away_injuries"],
            steam=steam, decision_tier=decision_tier, four_factors_mov=ff_mov,
            darko_replacement=darko_repl, first_half=first_half, first_quarter=first_quarter,
            v8_context=v8_context, totals=totals, qsq_profile=qsq_profile, props_oracle=props_oracle,
        )


_inference_singleton: Optional[InferenceService] = None


def get_inference_service() -> InferenceService:
    """Return process-wide InferenceService singleton."""
    global _inference_singleton
    if _inference_singleton is None:
        _inference_singleton = InferenceService()
    return _inference_singleton
