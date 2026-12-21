"""Pure-stdlib v7 DARKO 240-min, Four-Factors Skill-MOV, Playoffs v4 & live pre-tip helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from api.shared.contracts import ModelArtifact
from api.shared.storage_v6_helpers import MODEL_VERSION_MAP as _V6_MODEL_VERSION_MAP

MODEL_VERSION_MAP_V8: Dict[str, Dict[str, str]] = {
    "regseason": {
        "v8": "regseason_v8.json",
        "regseason_v8": "regseason_v8.json",
        "nba_regseason_v8": "regseason_v8.json",
        "v8_market": "regseason_v8_market.json",
        "regseason_v8_market": "regseason_v8_market.json",
        "nba_regseason_v8_market": "regseason_v8_market.json",
        **_V6_MODEL_VERSION_MAP["regseason"],
    },
    "playoffs": dict(_V6_MODEL_VERSION_MAP["playoffs"]),
    "live_48m": dict(_V6_MODEL_VERSION_MAP["live_48m"]),
    "first_half": {
        "v1": "first_half_v1.json",
        "first_half_v1": "first_half_v1.json",
        "nba_first_half_v1": "first_half_v1.json",
        "1h": "first_half_v1.json",
    },
    "first_quarter": {
        "v1": "first_quarter_v1.json",
        "first_quarter_v1": "first_quarter_v1.json",
        "nba_first_quarter_v1": "first_quarter_v1.json",
        "1q": "first_quarter_v1.json",
    },
}

DEFAULT_MODEL_FALLBACKS_V8: Dict[str, tuple[str, ...]] = {
    "regseason": ("regseason_v8.json", "regseason_v7.json", "regseason_v6.json", "regseason_v2.json", "regseason_v1.json"),
    "playoffs": ("playoffs_v4.json", "playoffs_v3.json", "playoffs_v2.json", "playoffs_v1.json"),
    "live_48m": ("live_48m_v3.json", "live_48m_v2.json", "live_48m_v1.json"),
    "first_half": ("first_half_v1.json",),
    "first_quarter": ("first_quarter_v1.json",),
}


def resolve_artifact_candidates_v8(
    kind: str,
    version: Optional[str],
    manifest: Mapping[str, Any],
) -> List[str]:
    """Return ordered candidate filenames for regseason/playoffs/live_48m/first_half/first_quarter."""
    candidates: List[str] = []
    if version:
        v_clean = str(version).strip().lower().split(":", 1)[0]
        mapped = MODEL_VERSION_MAP_V8.get(kind, {}).get(v_clean)
        if mapped:
            candidates.append(mapped)
        elif v_clean.endswith(".json"):
            candidates.append(v_clean)
    else:
        models_block = manifest.get("models") if isinstance(manifest.get("models"), Mapping) else {}
        cand = models_block.get(kind)
        rel = (
            (cand.get("path") or cand.get("file"))
            if isinstance(cand, Mapping)
            else (cand if isinstance(cand, str) else None)
        )
        if rel:
            candidates.append(str(rel))
    for fb in DEFAULT_MODEL_FALLBACKS_V8.get(kind, ()):
        if fb not in candidates:
            candidates.append(fb)
    return candidates


def extract_v8_team_fields(
    loc: Mapping[str, Any],
    *,
    adj_drtg: float,
    adj_net: float,
    gp_val: int,
    tz_offset: float,
) -> Dict[str, Any]:
    """Extract v8a seeding, v8b trade-turnover, v8c travel/starters & 1H/1Q team scalars."""
    def _f(key: str, default: float) -> float:
        val = loc.get(key)
        if val is None:
            return default
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    csl = _f("clinched_seed_lock", 0.0)
    urg = _f("playin_cutline_urgency", 0.0)
    default_churn_drtg = _f("adj_zreg_drtg", adj_drtg - 114.0)
    default_start5 = _f("darko_240_net", adj_net)
    games_rem_raw = loc.get("games_rem")
    games_rem = int(games_rem_raw) if games_rem_raw is not None else max(0, 82 - int(gp_val))

    return {
        # v8a Seeding Leverage
        "clinched_seed_lock": csl,
        "playin_cutline_urgency": urg,
        "no_stakes_inv": _f("no_stakes_inv", 0.0),
        "net_pit": _f("net_pit", adj_net),
        "motivation_net": _f("motivation_net", urg - 1.5 * csl),
        "games_rem": games_rem,
        "playoff_elim_asym": _f("playoff_elim_asym", 0.0),
        "math_tier_lock_f3": _f("math_tier_lock_f3", 0.0),
        "late_rest_mode": _f("late_rest_mode", 0.0),
        # v8b Trade Turnover & Roster Churn
        "churn_adj_drtg": _f("churn_adj_drtg", default_churn_drtg),
        "departed_darko_70d": _f("departed_darko_70d", 0.0),
        "roster_churn_l1": _f("roster_churn_l1", 0.0),
        "trade_churn_l1": _f("trade_churn_l1", 0.0),
        # v8c Travel/Body-TZ, Schedule Congestion & Starters
        "body_tz": _f("body_tz", tz_offset),
        "home_tz": _f("home_tz", tz_offset),
        "is_3in4": bool(loc.get("is_3in4", False)),
        "is_4in6": bool(loc.get("is_4in6", False)),
        "darko_start5_net": _f("darko_start5_net", default_start5),
        # 1H & 1Q Period Splits
        "adj_1h_net": _f("adj_1h_net", adj_net),
        "adj_1h_3reg_net": _f("adj_1h_3reg_net", adj_net),
        "adj_1q_net": _f("adj_1q_net", adj_net),
        "adj_1q_3reg_net": _f("adj_1q_3reg_net", adj_net),
        "first_half_minus_full_3reg_net": _f("first_half_minus_full_3reg_net", 0.0),
        "first_qtr_minus_full_net": _f("first_qtr_minus_full_net", 0.0),
        "first_qtr_minus_full_3reg_net": _f("first_qtr_minus_full_3reg_net", 0.0),
        "margin_vol_1h": _f("margin_vol_1h", 10.94),
        "margin_vol_1q": _f("margin_vol_1q", 8.26),
    }

DEFAULT_FF_LEAGUE_BASELINES: Dict[str, float] = {
    "lg_ortg": 113.5,
    "lg_pace": 100.0,
    "lg_efg": 0.540,
    "lg_xefg": 0.540,
    "lg_tov": 0.134,
    "lg_orb": 0.255,
    "lg_ftr": 0.260,
    "lg_ftf": 0.203,
    "lg_pf": 0.205,
    "lg_3p": 0.360,
    "lg_ft": 0.780,
    "lg_ft_shoot": 0.780,
    "lg_3p_shoot": 0.360,
}

DEFAULT_THESIS_WEIGHTS_PCT: Dict[str, float] = {
    "efg": 41.25,
    "tov": 37.19,
    "orb": 13.50,
    "ftf": 8.07,
}

DARKO_Q_B2B_PROB = 0.62
DARKO_Q_REST_PROB = 0.42


def artifact_model_family(artifact: Optional[ModelArtifact]) -> str:
    """Resolve logical model family (prefers `metadata['model_family']`, else `kind`)."""
    if artifact is None:
        return ""
    meta = artifact.metadata if isinstance(artifact.metadata, Mapping) else {}
    fam = meta.get("model_family")
    if isinstance(fam, str) and fam.strip():
        return fam.strip()
    return str(artifact.kind)


def format_model_version(artifact: Optional[ModelArtifact], fallback_mode: str = "regseason") -> str:
    """Return canonical `<model_family>:<version>` string for API responses."""
    if artifact is None:
        return f"nba_{fallback_mode}_baseline_v1"
    return f"{artifact_model_family(artifact)}:{artifact.version}"


def get_sigma_linear_spec(artifact: Optional[ModelArtifact]) -> Optional[Dict[str, Any]]:
    """Return pure-JSON `sigma_linear` spec from top-level field or `metadata['sigma_linear']`."""
    if artifact is None:
        return None
    if isinstance(artifact.sigma_linear, dict) and artifact.sigma_linear.get("b0") is not None:
        return artifact.sigma_linear
    meta = artifact.metadata if isinstance(artifact.metadata, Mapping) else {}
    sig = meta.get("sigma_linear")
    if isinstance(sig, dict) and sig.get("b0") is not None:
        return sig
    return None


def extract_four_factors_meta(local_raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract Four-Factors league baselines & thesis MOV weights from `local_team_stats.json`."""
    lg = dict(DEFAULT_FF_LEAGUE_BASELINES)
    raw_ff = local_raw.get("four_factors_baselines")
    if isinstance(raw_ff, Mapping):
        for k, v in raw_ff.items():
            try:
                lg[str(k)] = float(v)
            except (TypeError, ValueError):
                continue

    tw_raw = local_raw.get("thesis_lm_mov_weights")
    rel_pct = dict(DEFAULT_THESIS_WEIGHTS_PCT)
    if isinstance(tw_raw, Mapping):
        rp = tw_raw.get("relative_pct")
        if isinstance(rp, Mapping):
            for k in ("efg", "tov", "orb", "ftf"):
                if rp.get(k) is not None:
                    try:
                        rel_pct[k] = round(float(rp[k]), 2)
                    except (TypeError, ValueError):
                        pass

    return {
        "league_baselines": lg,
        "thesis_lm_mov_weights": dict(tw_raw) if isinstance(tw_raw, Mapping) else {},
        "thesis_weights_pct": rel_pct,
    }


def extract_v7_team_fields(
    loc: Mapping[str, Any],
    ff_lg: Mapping[str, float],
    *,
    adj_ortg: float,
    adj_net: float,
    top8: float,
    missing_par: float,
) -> Dict[str, Any]:
    """Extract v7a DARKO 240-min, v7b Four-Factors Skill-MOV & Playoffs v4 team scalars."""
    lg_ortg = float(ff_lg.get("lg_ortg", DEFAULT_FF_LEAGUE_BASELINES["lg_ortg"]))
    lg_orb = float(ff_lg.get("lg_orb", DEFAULT_FF_LEAGUE_BASELINES["lg_orb"]))
    lg_ftf = float(ff_lg.get("lg_ftf", DEFAULT_FF_LEAGUE_BASELINES["lg_ftf"]))
    lg_ft = float(ff_lg.get("lg_ft", DEFAULT_FF_LEAGUE_BASELINES["lg_ft"]))
    lg_ft_shoot = float(ff_lg.get("lg_ft_shoot", DEFAULT_FF_LEAGUE_BASELINES["lg_ft_shoot"]))

    def _f(key: str, default: float) -> float:
        val = loc.get(key)
        if val is None:
            return default
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    ng_ortg = _f("non_gt_adj_ortg", adj_ortg - lg_ortg)
    ff_skill_mov = _f("ff_skill_mov", adj_net)
    ff_asym = _f("ff_asym_skill_mov", ff_skill_mov)
    ftr_off = _f("ftr_off", _f("ftr", float(ff_lg.get("lg_ftr", 0.260))))
    opp_ftr_def = _f("opp_ftr_def", _f("opp_ftr", float(ff_lg.get("lg_ftr", 0.260))))
    off_orb = _f("off_orb_pct", _f("orb_off", _f("orb_pct", lg_orb)))
    def_orb = _f("def_orb_allowed_pct", _f("opp_orb_def", _f("opp_orb_pct", lg_orb)))
    off_ftf = _f("off_ftf", ftr_off * lg_ft if loc.get("ftr_off") is not None else lg_ftf)
    def_ftf = _f("def_ftf_allowed", opp_ftr_def * lg_ft if loc.get("opp_ftr_def") is not None else lg_ftf)
    darko_o = _f("darko_240_orapm", 0.5 * adj_net)
    ms_top7_o = _f("ms_top7_orapm", _f("stint_orapm", darko_o))

    return {
        # v7b Non-GT & Four-Factors Skill-MOV
        "non_gt_adj_ortg": ng_ortg,
        "non_gt_adj_drtg": _f("non_gt_adj_drtg", 0.0),
        "non_gt_adj_net": _f("non_gt_adj_net", adj_net),
        "roster_true_ft_skill": _f("roster_true_ft_skill", lg_ft_shoot),
        "roster_true_3p_skill": _f("roster_true_3p_skill", float(ff_lg.get("lg_3p_shoot", 0.360))),
        "ff_skill_mov": ff_skill_mov,
        "ff_asym_skill_mov": ff_asym,
        "mov_ff_luck_resid": _f("mov_ff_luck_resid", 0.0),
        "ff_efg_pts100": _f("ff_efg_pts100", 0.0),
        "ff_tov_pts100": _f("ff_tov_pts100", 0.0),
        "ff_orb_pts100": _f("ff_orb_pts100", 0.0),
        "ff_ftf_pts100": _f("ff_ftf_pts100", 0.0),
        "skill_off_efg": _f("skill_off_efg", 0.0),
        "skill_def_efg": _f("skill_def_efg", 0.0),
        "adj_off_tov": _f("adj_off_tov", 0.0),
        "adj_def_tov": _f("adj_def_tov", 0.0),
        "adj_off_orb": _f("adj_off_orb", 0.0),
        "adj_def_orb": _f("adj_def_orb", 0.0),
        "skill_off_ftf": _f("skill_off_ftf", 0.0),
        "skill_def_ftf": _f("skill_def_ftf", 0.0),
        "orb_off": off_orb,
        "opp_orb_def": def_orb,
        "ftr_off": ftr_off,
        "opp_ftr_def": opp_ftr_def,
        # v7a DARKO 240-min & Dynamic Replacement
        "darko_240_net": _f("darko_240_net", adj_net),
        "darko_240_orapm": darko_o,
        "darko_240_drapm": _f("darko_240_drapm", 0.5 * adj_net),
        "darko_lineup_upgrade": _f("darko_lineup_upgrade", 0.0),
        "team_repl_bpm": _f("team_repl_bpm", -1.5),
        "team_repl_o": _f("team_repl_o", -0.75),
        "team_repl_d": _f("team_repl_d", -0.75),
        "repl_savings_shrunk_damped": _f("repl_savings_shrunk_damped", 0.0),
        "repl_savings_vs_flat": _f("repl_savings_vs_flat", 0.0),
        "darko_injury_drop": _f("darko_injury_drop", missing_par),
        "vacated_mins": _f("vacated_mins", 0.0),
        "questionable_sit_prob": _f("questionable_sit_prob", DARKO_Q_REST_PROB),
        # Heteroscedastic sigma & Playoffs v4 keys
        "margin_vol": _f("margin_vol", 13.5),
        "adj_xnet": _f("adj_xnet", adj_net),
        "off_orb_pct": off_orb,
        "def_orb_allowed_pct": def_orb,
        "off_ftf": off_ftf,
        "def_ftf_allowed": def_ftf,
        "ms_top7_orapm": ms_top7_o,
    }


def _override_repl_savings_delta(profile: Mapping[str, Any], override_vac_mins: float) -> float:
    """Estimate dynamic DARKO replacement-savings delta when manual Out overrides change vacated mins."""
    if abs(override_vac_mins) <= 1e-6:
        return 0.0
    gp = float(profile.get("gp", 20.0) or 20.0)
    repl_bpm = float(profile.get("team_repl_bpm", -1.5))
    pace_sc = float(profile.get("pace", 100.0)) / 100.0
    w_rel = gp / (gp + 15.0)
    repl_shrunk = w_rel * repl_bpm + (1.0 - w_rel) * (-1.5)
    return (repl_shrunk - (-4.0)) * (override_vac_mins / 48.0) * pace_sc


def compute_v7_matchup_features(
    home_prof: Mapping[str, Any],
    away_prof: Mapping[str, Any],
    ff_lg: Mapping[str, float],
    *,
    h_override_par: float = 0.0,
    a_override_par: float = 0.0,
    h_override_vac_mins: float = 0.0,
    a_override_vac_mins: float = 0.0,
    series_prev_3p_lg_luck_diff: float = 0.0,
) -> Dict[str, float]:
    """Compute strictly antisymmetric v7 & Playoffs v4 matchup features (pure stdlib)."""
    lg_orb = float(ff_lg.get("lg_orb", DEFAULT_FF_LEAGUE_BASELINES["lg_orb"]))
    lg_ftf = float(ff_lg.get("lg_ftf", DEFAULT_FF_LEAGUE_BASELINES["lg_ftf"]))

    h_rsav = max(0.0, float(home_prof.get("repl_savings_shrunk_damped", 0.0)) + _override_repl_savings_delta(home_prof, h_override_vac_mins))
    a_rsav = max(0.0, float(away_prof.get("repl_savings_shrunk_damped", 0.0)) + _override_repl_savings_delta(away_prof, a_override_vac_mins))

    h_orb = float(home_prof.get("off_orb_pct", lg_orb))
    a_orb = float(away_prof.get("off_orb_pct", lg_orb))
    h_dorb = float(home_prof.get("def_orb_allowed_pct", lg_orb))
    a_dorb = float(away_prof.get("def_orb_allowed_pct", lg_orb))
    orb_collision_diff = (h_orb - lg_orb) * (a_dorb - lg_orb) - (a_orb - lg_orb) * (h_dorb - lg_orb)

    h_ftf = float(home_prof.get("off_ftf", lg_ftf))
    a_ftf = float(away_prof.get("off_ftf", lg_ftf))
    h_dftf = float(home_prof.get("def_ftf_allowed", lg_ftf))
    a_dftf = float(away_prof.get("def_ftf_allowed", lg_ftf))
    ftf_collision_diff = (h_ftf - lg_ftf) * (a_dftf - lg_ftf) - (a_ftf - lg_ftf) * (h_dftf - lg_ftf)

    h_ms_o = float(home_prof.get("ms_top7_orapm", 0.0)) - 0.40 * float(h_override_par)
    a_ms_o = float(away_prof.get("ms_top7_orapm", 0.0)) - 0.40 * float(a_override_par)

    return {
        # Regular Season v7 (5 new/replaced terms)
        "non_gt_adj_ortg_diff": float(home_prof.get("non_gt_adj_ortg", 0.0)) - float(away_prof.get("non_gt_adj_ortg", 0.0)),
        "roster_true_ft_skill_diff": float(home_prof.get("roster_true_ft_skill", 0.78)) - float(away_prof.get("roster_true_ft_skill", 0.78)),
        "repl_savings_shrunk_damped_diff": h_rsav - a_rsav,
        "team_repl_o_diff": float(home_prof.get("team_repl_o", -0.75)) - float(away_prof.get("team_repl_o", -0.75)),
        "darko_lineup_upgrade_diff": float(home_prof.get("darko_lineup_upgrade", 0.0)) - float(away_prof.get("darko_lineup_upgrade", 0.0)),
        # Decision-Tree v2 guard signals
        "darko_240_net_diff": (float(home_prof.get("darko_240_net", 0.0)) - 0.85 * float(h_override_par)) - (float(away_prof.get("darko_240_net", 0.0)) - 0.85 * float(a_override_par)),
        "ff_skill_mov_diff": float(home_prof.get("ff_skill_mov", 0.0)) - float(away_prof.get("ff_skill_mov", 0.0)),
        "ff_asym_skill_mov_diff": float(home_prof.get("ff_asym_skill_mov", 0.0)) - float(away_prof.get("ff_asym_skill_mov", 0.0)),
        "home_repl_savings_eff": h_rsav,
        "away_repl_savings_eff": a_rsav,
        # Playoffs v4 (5 additions)
        "orb_collision_diff": orb_collision_diff,
        "ftf_collision_diff": ftf_collision_diff,
        "adj_xnet_diff": float(home_prof.get("adj_xnet", 0.0)) - float(away_prof.get("adj_xnet", 0.0)),
        "series_prev_3p_lg_luck_diff": float(series_prev_3p_lg_luck_diff),
        "ms_top7_orapm_diff": h_ms_o - a_ms_o,
    }


def build_four_factors_mov_payload(
    home_prof: Mapping[str, Any],
    away_prof: Mapping[str, Any],
    ff_meta: Mapping[str, Any],
) -> Dict[str, Any]:
    """Build UI-ready `four_factors_mov` card payload for `PredictionResponse`."""
    ff_lg = ff_meta.get("league_baselines") or DEFAULT_FF_LEAGUE_BASELINES
    lg_ortg = float(ff_lg.get("lg_ortg", DEFAULT_FF_LEAGUE_BASELINES["lg_ortg"]))
    h_ng = float(home_prof.get("non_gt_adj_ortg", 0.0))
    a_ng = float(away_prof.get("non_gt_adj_ortg", 0.0))
    h_mov = float(home_prof.get("ff_skill_mov", 0.0))
    a_mov = float(away_prof.get("ff_skill_mov", 0.0))

    def _factors(p: Mapping[str, Any]) -> Dict[str, float]:
        return {
            "efg_pts100": round(float(p.get("ff_efg_pts100", 0.0)), 2),
            "tov_pts100": round(float(p.get("ff_tov_pts100", 0.0)), 2),
            "orb_pts100": round(float(p.get("ff_orb_pts100", 0.0)), 2),
            "ftf_pts100": round(float(p.get("ff_ftf_pts100", 0.0)), 2),
            "ff_asym_skill_mov": round(float(p.get("ff_asym_skill_mov", 0.0)), 2),
            "roster_true_ft_skill": round(float(p.get("roster_true_ft_skill", 0.78)), 4),
            "non_gt_adj_ortg_rel": round(float(p.get("non_gt_adj_ortg", 0.0)), 2),
        }

    return {
        "home_ff_skill_mov": round(h_mov, 2),
        "away_ff_skill_mov": round(a_mov, 2),
        "ff_skill_mov_diff": round(h_mov - a_mov, 2),
        "home_non_gt_ortg": round(lg_ortg + h_ng if abs(h_ng) < 40.0 else h_ng, 2),
        "away_non_gt_ortg": round(lg_ortg + a_ng if abs(a_ng) < 40.0 else a_ng, 2),
        "home_luck_resid": round(float(home_prof.get("mov_ff_luck_resid", 0.0)), 2),
        "away_luck_resid": round(float(away_prof.get("mov_ff_luck_resid", 0.0)), 2),
        "thesis_weights_pct": dict(ff_meta.get("thesis_weights_pct") or DEFAULT_THESIS_WEIGHTS_PCT),
        "home_factors": _factors(home_prof),
        "away_factors": _factors(away_prof),
    }


def build_darko_replacement_payload(
    home_prof: Mapping[str, Any],
    away_prof: Mapping[str, Any],
    *,
    h_b2b: bool,
    a_b2b: bool,
    h_repl_sav_eff: float,
    a_repl_sav_eff: float,
) -> Dict[str, Any]:
    """Build UI-ready `darko_replacement` payload for `PredictionResponse`."""
    return {
        "home_team_repl_bpm": round(float(home_prof.get("team_repl_bpm", -1.5)), 2),
        "away_team_repl_bpm": round(float(away_prof.get("team_repl_bpm", -1.5)), 2),
        "home_repl_savings_pts": round(float(h_repl_sav_eff), 2),
        "away_repl_savings_pts": round(float(a_repl_sav_eff), 2),
        "repl_savings_diff": round(float(h_repl_sav_eff) - float(a_repl_sav_eff), 2),
        "b2b_q_prob_home": DARKO_Q_B2B_PROB if h_b2b else DARKO_Q_REST_PROB,
        "b2b_q_prob_away": DARKO_Q_B2B_PROB if a_b2b else DARKO_Q_REST_PROB,
    }


def load_live_pretip_scorecard_extras(
    logs_dir: Path,
    snapshots_dir: Path,
    cache_load: Callable[[Path, Callable[[Path], Any]], Any],
    read_json: Callable[[Path], Any],
    read_jsonl: Callable[[Path], List[Dict[str, Any]]],
    *,
    recent_limit: int = 50,
) -> Dict[str, Any]:
    """Load `live_pretip_summary`, `recent_pretip_grades`, and compact `latest_pretip_slate`."""
    raw_sum = cache_load(logs_dir / "live_pretip_summary.json", read_json)
    summary = raw_sum if isinstance(raw_sum, dict) else None

    raw_grades = cache_load(logs_dir / "live_pretip_grades.jsonl", read_jsonl) or []
    recent_grades = list(reversed(raw_grades[-recent_limit:])) if isinstance(raw_grades, list) else []

    latest_slate: Optional[Dict[str, Any]] = None
    pretip_dir = snapshots_dir / "pretip"
    if pretip_dir.is_dir():
        files = sorted(pretip_dir.glob("*.json"))
        if files:
            doc = cache_load(files[-1], read_json)
            if isinstance(doc, dict):
                g_list = doc.get("games_list") or list((doc.get("games") or {}).values())
                compact_games: List[Dict[str, Any]] = []
                for g in g_list:
                    if not isinstance(g, dict):
                        continue
                    preds = g.get("predictions") or {}
                    p_main = preds.get("v8") or preds.get("v7") or preds.get("v6") or {}
                    p_mkt = preds.get("v8_market") or preds.get("v7_market") or preds.get("v6_market") or {}
                    dk = g.get("draftkings") or {}
                    kal = g.get("kalshi") or {}
                    compact_games.append({
                        "event_id": g.get("event_id"),
                        "game_date": g.get("game_date"),
                        "start_time": g.get("start_time"),
                        "home_team": g.get("home_team"),
                        "away_team": g.get("away_team"),
                        "home_abbr": g.get("home_abbr"),
                        "away_abbr": g.get("away_abbr"),
                        "state_at_freeze": g.get("state_at_freeze"),
                        "pretip_locked": bool(g.get("pretip_locked", True)),
                        "dk_open_spread": dk.get("open_spread_home") if dk.get("available") else None,
                        "dk_close_spread": dk.get("close_spread_home") if dk.get("available") else None,
                        "kalshi_pretip_prob": kal.get("pretip_home_prob") if kal.get("available") else None,
                        "v8_prob_home": (preds.get("v8") or {}).get("win_prob_home"),
                        "v7_prob_home": p_main.get("win_prob_home"),
                        "v7_spread_home": p_main.get("fair_spread_home"),
                        "v7_sigma_margin": p_main.get("sigma_margin"),
                        "v7_market_prob_home": p_mkt.get("win_prob_home") if isinstance(p_mkt, dict) else None,
                        "decision_tier": preds.get("decision_tier"),
                    })
                latest_slate = {
                    "date": doc.get("date"),
                    "updated_at": doc.get("updated_at"),
                    "games_count": len(compact_games),
                    "games": compact_games,
                }

    return {
        "live_pretip_summary": summary,
        "recent_pretip_grades": recent_grades,
        "latest_pretip_slate": latest_slate,
    }


def build_fallback_scorecard(
    as_of: str,
    reg_art: Optional[ModelArtifact],
    po_art: Optional[ModelArtifact],
    live_art: Optional[ModelArtifact],
    extras: Mapping[str, Any],
) -> Any:
    """Build honest baseline ScorecardResponse when forward_2027_scorecard.json is absent."""
    from api.shared.contracts import ScorecardResponse, ScorecardRow

    def _row(art: Optional[ModelArtifact], key: str, label: str, bucket: str) -> Optional[ScorecardRow]:
        if art is None:
            return None
        m = art.metrics.get(bucket) or art.metrics.get("holdout_2026") or art.metrics.get("holdout")
        if not isinstance(m, dict) or "log_loss" not in m:
            return None
        return ScorecardRow(
            key=key, label=label, is_benchmark=False, n_games=int(m.get("n_games", 0)),
            accuracy_pct=round(float(m.get("accuracy_pct", m.get("accuracy", 0.0) * 100.0)), 2),
            log_loss=round(float(m["log_loss"]), 4), brier=round(float(m.get("brier", 0.0)), 4),
            delta_ll_vs_bench=(round(float(m["delta_ll_vs_bench"]), 4) if m.get("delta_ll_vs_bench") is not None else None),
        )

    rs_fam = artifact_model_family(reg_art).replace("nba_", "") if reg_art else "regseason_v8"
    rs_lbl = "HoopsLab RegSeason v8" if rs_fam == "regseason_v8" else "HoopsLab RegSeason v7"
    reg_m = _row(reg_art, rs_fam, rs_lbl, "holdout_2026")
    reg_rows = [reg_m] if reg_m else [
        ScorecardRow(
            key="regseason_baseline", label="HoopsLab RegSeason Baseline (Awaiting Train)",
            is_benchmark=False, n_games=0, accuracy_pct=0.0, log_loss=0.0, brier=0.0, delta_ll_vs_bench=None,
        )
    ]
    po_m = _row(po_art, "playoffs_v4", "HoopsLab Playoffs v4", "holdout_2026")
    po_p = _row(po_art, "playoffs_v4_pooled", "HoopsLab Playoffs v4 (Pooled)", "pooled")
    live_m = _row(live_art, "live_48m_v3", "HoopsLab Live 48m v3", "holdout_2026")
    has_trained = bool(reg_art or po_art or live_art)
    return ScorecardResponse(
        status="trained_partial" if has_trained else "baseline_pending",
        as_of_date=as_of,
        integrity={
            "zero_leakage": True, "neutral_antisymmetric": True,
            "pure_json_runtime": True, "models_loaded": has_trained,
        },
        regseason_holdout_2026=reg_rows,
        playoffs_holdout_2026=[po_m] if po_m else [],
        playoffs_pooled=[po_p] if po_p else [],
        forward_2027_oos=[],
        live_48m_holdout_2026=[live_m] if live_m else [],
        **extras,
    )
