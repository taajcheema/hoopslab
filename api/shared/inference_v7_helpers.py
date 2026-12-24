"""Pure-stdlib v7 heteroscedastic sigma, market-hybrid, panel & DT v2 inference helpers."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from api.shared.contracts import ModelArtifact, PlayerImpactRow
from api.shared.decision_tier_helpers import (
    evaluate_game_decision_tier,
    evaluate_game_decision_tier_v7,
)
from api.shared.storage import INJURY_WEIGHTS, LocalStorageService
from api.shared.storage_v7_helpers import artifact_model_family, get_sigma_linear_spec
from ml.hetero_sigma import build_even_volatility_features, eval_hetero_sigma

_REGSEASON_SIGMA_FALLBACK = 13.52


def _norm_tok(raw: str) -> str:
    import unicodedata

    s = unicodedata.normalize("NFKD", str(raw or "")).encode("ascii", "ignore").decode("ascii")
    s = " ".join(s.replace(".", " ").replace("-", " ").replace("'", "").lower().split())
    for sfx in (" jr", " sr", " iii", " ii", " iv"):
        if s.endswith(sfx):
            s = s[: -len(sfx)].strip()
    return s


def resolve_override_vacated_mins(
    profile: Mapping[str, Any],
    override_out: List[str],
    *,
    override_active: Optional[List[str]] = None,
    props_miss_weights: Optional[Mapping[str, float]] = None,
) -> float:
    """Estimate net delta in vacated minutes from manual Out/Active/Props overrides (strictly symmetric)."""
    roster: List[PlayerImpactRow] = profile.get("roster") or []
    out_tokens = [_norm_tok(x) for x in override_out if str(x).strip()]
    act_tokens = [_norm_tok(x) for x in (override_active or []) if str(x).strip()]
    props_w = {
        _norm_tok(k): max(0.0, min(1.0, float(v)))
        for k, v in (props_miss_weights or {}).items()
        if str(k).strip()
    }
    if not out_tokens and not act_tokens and not props_w:
        return 0.0

    matched_out: set[str] = set()
    delta_mins = 0.0
    for player in roster:
        base_w = float(INJURY_WEIGHTS.get(player.injury_status, 0.0))
        mpg = max(0.0, float(player.mpg))
        pid_l = _norm_tok(player.player_id)
        name_l = _norm_tok(player.name)

        is_out = False
        for tok in out_tokens:
            if tok and (tok == pid_l or tok == name_l or (len(tok) >= 5 and (tok in name_l or name_l in tok))):
                is_out = True
                matched_out.add(tok)
                break
        if is_out:
            delta_mins += mpg * (1.0 - base_w)
            continue
        pw = props_w.get(pid_l)
        if pw is None:
            pw = props_w.get(name_l)
        is_act = any(
            tok and (tok == pid_l or tok == name_l or (len(tok) >= 5 and (tok in name_l or name_l in tok)))
            for tok in act_tokens
        )
        if is_act:
            eff_w = pw if (pw is not None and pw > 0.0) else 0.0
            delta_mins += mpg * (eff_w - base_w)
        elif pw is not None and pw > base_w:
            delta_mins += mpg * (pw - base_w)

    for tok in out_tokens:
        if tok and tok not in matched_out:
            delta_mins += 6.0
    return delta_mins


def build_matchup_even_features(
    home_prof: Mapping[str, Any],
    away_prof: Mapping[str, Any],
    ctx: Mapping[str, Any],
    lg: Mapping[str, float],
    *,
    mu_pred: float,
    neutral: bool,
) -> Dict[str, float]:
    """Assemble strictly even-symmetric volatility features for pure-JSON `sigma_linear`."""
    f = ctx["features"]
    lg_3_sum = 2.0 * float(lg.get("lg_three_rate", 0.4186))
    return build_even_volatility_features(
        home_pace=float(home_prof.get("pace", 99.5)),
        away_pace=float(away_prof.get("pace", 99.5)),
        home_three_rate=float(home_prof.get("three_rate", 0.4186)),
        away_three_rate=float(away_prof.get("three_rate", 0.4186)),
        home_missing_par=float(ctx.get("h_missing_par", 0.0)),
        away_missing_par=float(ctx.get("a_missing_par", 0.0)),
        home_b2b=1.0 if bool(ctx.get("h_b2b", False)) else 0.0,
        away_b2b=1.0 if bool(ctx.get("a_b2b", False)) else 0.0,
        min_gp=float(f.get("min_gp", 20.0)),
        mu_pred=float(mu_pred),
        home_prior_cont=float(home_prof.get("prior_cont", 0.65)),
        away_prior_cont=float(away_prof.get("prior_cont", 0.65)),
        home_margin_vol=float(home_prof.get("margin_vol", 13.5)),
        away_margin_vol=float(away_prof.get("margin_vol", 13.5)),
        lineup_upgrade_diff=float(f.get("lineup_upgrade_diff", 0.0)),
        stint_rapm_upgrade_diff=float(f.get("stint_rapm_upgrade_diff", 0.0)),
        altitude_shock=float(f.get("altitude_shock", 0.0)),
        lg_three_rate_sum=lg_3_sum,
        neutral=neutral,
    )


def eval_artifact_sigma(
    artifact: Optional[ModelArtifact],
    home_prof: Mapping[str, Any],
    away_prof: Mapping[str, Any],
    ctx: Mapping[str, Any],
    lg: Mapping[str, float],
    *,
    mu_pred: float,
    const_sigma: float,
    neutral: bool,
) -> Tuple[float, float, Dict[str, float]]:
    """Evaluate dynamic `sigma_i` when `sigma_linear` exists, else return `(const_sigma, const_sigma, even_f)`."""
    even_f = build_matchup_even_features(
        home_prof, away_prof, ctx, lg, mu_pred=mu_pred, neutral=neutral
    )
    sig_spec = get_sigma_linear_spec(artifact)
    if sig_spec is None:
        return float(const_sigma), float(const_sigma), even_f
    sigma_i = eval_hetero_sigma(sig_spec, even_f, neutral=neutral)
    sigma_base = float(sig_spec.get("sigma_base", const_sigma))
    return float(sigma_i), sigma_base, even_f


def is_market_hybrid_artifact(artifact: Optional[ModelArtifact]) -> bool:
    """Return True if artifact is a GP-gated market-hybrid model (`v7_market` or `v6_market`)."""
    fam = artifact_model_family(artifact)
    return fam in ("nba_regseason_v7_market", "nba_regseason_v6_market")


def score_market_hybrid_blend(
    market_art: ModelArtifact,
    z_base: float,
    hca_base: float,
    c_base: Dict[str, float],
    min_gp: float,
    market_home_prob: float,
    neutral: bool,
    *,
    eval_linear_fn: Callable[[Any, Dict[str, float], bool], Tuple[float, Dict[str, float]]],
    prob_to_spread_fn: Callable[[float, float], float],
    apply_link_fn: Callable[[float, Any], float],
) -> Tuple[float, float, float, float, Dict[str, float]]:
    """Apply GP-gated convex logit blend for `regseason_v7_market.json` or `regseason_v6_market.json`."""
    p_m = max(1e-6, min(1.0 - 1e-6, float(market_home_prob)))
    z_mkt = math.log(p_m / (1.0 - p_m))
    spec = (market_art.metadata or {}).get("gp_stack_spec") or {}
    gp_thresh = float(spec.get("gp_threshold", 20.0))
    feats = list(market_art.linear.features)
    use_v7_keys = any(k.startswith("v7_") for k in feats)
    is_early = (float(min_gp) <= gp_thresh) if use_v7_keys else (float(min_gp) < gp_thresh)
    pfx = "v7" if use_v7_keys else "v6"
    m_feats = {
        f"{pfx}_logit_early": z_base if is_early else 0.0,
        "market_logit_early": z_mkt if is_early else 0.0,
        f"{pfx}_logit_late": 0.0 if is_early else z_base,
        "market_logit_late": 0.0 if is_early else z_mkt,
    }
    z_blend, m_contribs = eval_linear_fn(market_art.linear, m_feats, neutral)
    sigma = float(market_art.sigma_margin or _REGSEASON_SIGMA_FALLBACK)
    if market_art.margin_linear is not None:
        spread, _ = eval_linear_fn(market_art.margin_linear, m_feats, neutral)
    else:
        spread = prob_to_spread_fn(apply_link_fn(z_blend, market_art.link), sigma)
    merged_contribs = {**c_base, **{k: v for k, v in m_contribs.items() if abs(v) > 1e-12}}
    return z_blend, spread, sigma, (0.0 if neutral else hca_base), merged_contribs


def compute_panel_stats(
    storage: LocalStorageService,
    eval_art_fn: Callable[..., Tuple[float, float, float, float, Dict[str, float]]],
    apply_link_fn: Callable[[float, Any], float],
    ctx_ab: Dict[str, Any],
    ctx_ba: Optional[Dict[str, Any]],
    neutral: bool,
    ml_scorer: Any,
    *,
    versions: Tuple[str, ...] = ("v7", "v6", "v5", "v4", "v3", "v2"),
) -> Tuple[float, bool]:
    """Compute cross-version `(panel_std, panel_unanimous)` in pure stdlib Python."""
    probs: List[float] = []
    seen_families: set[str] = set()
    for ver in versions:
        art = storage.load_model_artifact("regseason", version=ver)
        if art is None or is_market_hybrid_artifact(art):
            continue
        fam = artifact_model_family(art)
        if fam in seen_families:
            continue
        seen_families.add(fam)
        z_ab, _, _, _, _ = eval_art_fn(art, ctx_ab, "regseason", neutral, ml_scorer)
        if neutral and ctx_ba is not None:
            z_ba, _, _, _, _ = eval_art_fn(art, ctx_ba, "regseason", True, ml_scorer)
            z_val = 0.5 * (z_ab - z_ba)
        else:
            z_val = z_ab
        probs.append(apply_link_fn(z_val, art.link))
    if len(probs) < 2:
        return 0.0, True
    mean_p = sum(probs) / len(probs)
    pstd = math.sqrt(sum((p - mean_p) ** 2 for p in probs) / len(probs))
    unanimous = all(p >= 0.5 for p in probs) or all(p < 0.5 for p in probs)
    return pstd, unanimous


def build_matchup_decision_tier(
    *,
    storage: LocalStorageService,
    eval_art_fn: Callable[..., Tuple[float, float, float, float, Dict[str, float]]],
    eval_linear_fn: Callable[[Any, Dict[str, float], bool], Tuple[float, Dict[str, float]]],
    prob_to_spread_fn: Callable[[float, float], float],
    apply_link_fn: Callable[[float, Any], float],
    artifact: Optional[ModelArtifact],
    is_market_hybrid: bool,
    mode: str,
    neutral: bool,
    win_prob_home: float,
    z_final: float,
    spread_final: float,
    sigma_final: float,
    home_id: str,
    away_id: str,
    home_prof: Mapping[str, Any],
    away_prof: Mapping[str, Any],
    ctx_ab: Dict[str, Any],
    ctx_ba: Optional[Dict[str, Any]],
    mkt_prob_home: Optional[float],
    ml_scorer: Any,
) -> Dict[str, Any]:
    """Evaluate Decision-Tree v2 (v7 with ULTRA_90) when available, else v6 fallback."""
    rules = storage.load_decision_rules()
    has_v7_rules = bool(isinstance(rules, Mapping) and isinstance(rules.get("v7_tracks"), Mapping))
    v7_art = storage.load_model_artifact("regseason", version="v7")
    v7_is_true = bool(v7_art is not None and artifact_model_family(v7_art) == "nba_regseason_v7")
    lg = storage.get_league_baselines()
    f_ab = ctx_ab["features"]
    stint_rapm_diff = float(f_ab.get("stint_lineup_orapm_diff", 0.0)) + 0.5 * float(f_ab.get("stint_top2_rapm_diff", 0.0))

    if has_v7_rules and v7_is_true:
        fam_cur = artifact_model_family(artifact)
        if fam_cur == "nba_regseason_v7":
            p_v7, z_v7, sp_v7 = win_prob_home, z_final, spread_final
        else:
            z7_ab, sp7_ab, _, _, _ = eval_art_fn(v7_art, ctx_ab, "regseason", neutral, ml_scorer)
            if neutral and ctx_ba is not None:
                z7_ba, sp7_ba, _, _, _ = eval_art_fn(v7_art, ctx_ba, "regseason", True, ml_scorer)
                z_v7, sp_v7 = 0.5 * (z7_ab - z7_ba), 0.5 * (sp7_ab - sp7_ba)
            else:
                z_v7, sp_v7 = z7_ab, sp7_ab
            p_v7 = apply_link_fn(z_v7, v7_art.link) if v7_art is not None else win_prob_home

        v7_mkt_art = (
            artifact
            if fam_cur == "nba_regseason_v7_market"
            else storage.load_model_artifact("regseason", version="v7_market")
        )
        p_hybrid: Optional[float] = None
        sp_for_sig, art_for_sig = sp_v7, v7_art
        if mkt_prob_home is not None:
            if fam_cur == "nba_regseason_v7_market":
                p_hybrid, sp_for_sig, art_for_sig = win_prob_home, spread_final, artifact
            elif v7_mkt_art is not None and artifact_model_family(v7_mkt_art) == "nba_regseason_v7_market":
                z_hb, sp_hb, _, _, _ = score_market_hybrid_blend(
                    v7_mkt_art, z_v7, 0.0, {}, f_ab["min_gp"], mkt_prob_home, neutral,
                    eval_linear_fn=eval_linear_fn, prob_to_spread_fn=prob_to_spread_fn, apply_link_fn=apply_link_fn,
                )
                p_hybrid, sp_for_sig, art_for_sig = apply_link_fn(z_hb, v7_mkt_art.link), sp_hb, v7_mkt_art

        sig_i, sig_base, even_f = eval_artifact_sigma(
            art_for_sig, home_prof, away_prof, ctx_ab, lg,
            mu_pred=sp_for_sig, const_sigma=sigma_final, neutral=neutral,
        )
        panel_std, panel_unanimous = compute_panel_stats(
            storage, eval_art_fn, apply_link_fn, ctx_ab, ctx_ba, neutral, ml_scorer
        )
        return evaluate_game_decision_tier_v7(
            p_v7=p_v7,
            home_id=home_id,
            away_id=away_id,
            home_abbr=str(home_prof["abbr"]),
            away_abbr=str(away_prof["abbr"]),
            p_mkt=mkt_prob_home,
            p_hybrid=p_hybrid,
            sigma_i=sig_i,
            sigma_base=sig_base,
            panel_std=panel_std,
            panel_unanimous=panel_unanimous,
            stint_rapm_diff=stint_rapm_diff,
            darko_240_net_diff=float(f_ab.get("darko_240_net_diff", 0.0)),
            ff_skill_mov_diff=float(f_ab.get("ff_asym_skill_mov_diff", 0.0)),
            repl_savings_diff=float(f_ab.get("repl_savings_shrunk_damped_diff", 0.0)),
            star_out_b2b_stack=float(even_f.get("star_out_b2b_stack", 0.0)),
            b2b_diff=float(f_ab.get("b2b_diff", 0.0)),
            total_missing_par=float(ctx_ab.get("total_missing_par", 0.0)),
            rules=rules,
        )

    # Graceful v6 Decision-Tree fallback (e.g. isolated v6-only workspace)
    v6_art = storage.load_model_artifact("regseason", version="v6")
    fam_cur = artifact_model_family(artifact)
    if fam_cur == "nba_regseason_v6":
        p_v6, z_v6 = win_prob_home, z_final
    elif v6_art is not None and mode == "regseason":
        z6_ab, _, _, _, _ = eval_art_fn(v6_art, ctx_ab, "regseason", neutral, ml_scorer)
        if neutral and ctx_ba is not None:
            z6_ba, _, _, _, _ = eval_art_fn(v6_art, ctx_ba, "regseason", True, ml_scorer)
            z_v6 = 0.5 * (z6_ab - z6_ba)
        else:
            z_v6 = z6_ab
        p_v6 = apply_link_fn(z_v6, v6_art.link)
    else:
        p_v6, z_v6 = win_prob_home, z_final

    v6_mkt = artifact if fam_cur == "nba_regseason_v6_market" else storage.load_model_artifact("regseason", version="v6_market")
    p_hyb_6: Optional[float] = None
    if mkt_prob_home is not None:
        if fam_cur == "nba_regseason_v6_market":
            p_hyb_6 = win_prob_home
        elif v6_mkt is not None and artifact_model_family(v6_mkt) == "nba_regseason_v6_market":
            z_hb, _, _, _, _ = score_market_hybrid_blend(
                v6_mkt, z_v6, 0.0, {}, f_ab["min_gp"], mkt_prob_home, neutral,
                eval_linear_fn=eval_linear_fn, prob_to_spread_fn=prob_to_spread_fn, apply_link_fn=apply_link_fn,
            )
            p_hyb_6 = apply_link_fn(z_hb, v6_mkt.link)

    exp_std, _ = compute_panel_stats(
        storage, eval_art_fn, apply_link_fn, ctx_ab, ctx_ba, neutral, ml_scorer,
        versions=("v6", "v5", "v4", "v3", "v2"),
    )
    return evaluate_game_decision_tier(
        p_v6=p_v6,
        home_id=home_id,
        away_id=away_id,
        home_abbr=str(home_prof["abbr"]),
        away_abbr=str(away_prof["abbr"]),
        p_mkt=mkt_prob_home,
        p_hybrid=p_hyb_6,
        expert_std=exp_std,
        stint_rapm_diff=stint_rapm_diff,
        close_win_luck_diff=float(ctx_ab.get("close_win_luck_diff", 0.0)),
        b2b_diff=float(f_ab.get("b2b_diff", 0.0)),
        total_missing_par=float(ctx_ab.get("total_missing_par", 0.0)),
        home_prior_cont_played=float(ctx_ab.get("home_prior_cont_played", 0.65)),
        away_prior_cont_played=float(ctx_ab.get("away_prior_cont_played", 0.65)),
        rules=rules,
    )
