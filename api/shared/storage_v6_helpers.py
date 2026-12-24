"""Model version resolution & v3..v6 team profile/matchup helpers for storage & inference."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

MODEL_VERSION_MAP: Dict[str, Dict[str, str]] = {
    "regseason": {
        "v7": "regseason_v7.json",
        "regseason_v7": "regseason_v7.json",
        "nba_regseason_v7": "regseason_v7.json",
        "v7_market": "regseason_v7_market.json",
        "regseason_v7_market": "regseason_v7_market.json",
        "nba_regseason_v7_market": "regseason_v7_market.json",
        "v6": "regseason_v6.json",
        "regseason_v6": "regseason_v6.json",
        "nba_regseason_v6": "regseason_v6.json",
        "v6_market": "regseason_v6_market.json",
        "regseason_v6_market": "regseason_v6_market.json",
        "nba_regseason_v6_market": "regseason_v6_market.json",
        "v5": "regseason_v5.json",
        "regseason_v5": "regseason_v5.json",
        "nba_regseason_v5": "regseason_v5.json",
        "v4": "regseason_v4.json",
        "regseason_v4": "regseason_v4.json",
        "nba_regseason_v4": "regseason_v4.json",
        "v3": "regseason_v3.json",
        "regseason_v3": "regseason_v3.json",
        "nba_regseason_v3": "regseason_v3.json",
        "v2": "regseason_v2.json",
        "regseason_v2": "regseason_v2.json",
        "nba_regseason_v2": "regseason_v2.json",
        "v1": "regseason_v1.json",
        "regseason_v1": "regseason_v1.json",
        "nba_regseason_v1": "regseason_v1.json",
    },
    "playoffs": {
        "v4": "playoffs_v4.json",
        "playoffs_v4": "playoffs_v4.json",
        "nba_playoffs_v4": "playoffs_v4.json",
        "v3": "playoffs_v3.json",
        "playoffs_v3": "playoffs_v3.json",
        "nba_playoffs_v3": "playoffs_v3.json",
        "v2": "playoffs_v2.json",
        "playoffs_v2": "playoffs_v2.json",
        "nba_playoffs_v2": "playoffs_v2.json",
        "v1": "playoffs_v1.json",
        "playoffs_v1": "playoffs_v1.json",
        "nba_playoffs_v1": "playoffs_v1.json",
    },
    "live_48m": {
        "v3": "live_48m_v3.json",
        "live_48m_v3": "live_48m_v3.json",
        "nba_live_48m_v3": "live_48m_v3.json",
        "v2": "live_48m_v2.json",
        "live_48m_v2": "live_48m_v2.json",
        "nba_live_48m_v2": "live_48m_v2.json",
        "v1": "live_48m_v1.json",
        "live_48m_v1": "live_48m_v1.json",
        "nba_live_48m_v1": "live_48m_v1.json",
    },
}

DEFAULT_MODEL_FALLBACKS: Dict[str, Tuple[str, ...]] = {
    "regseason": ("regseason_v7.json", "regseason_v6.json", "regseason_v2.json", "regseason_v1.json"),
    "playoffs": ("playoffs_v4.json", "playoffs_v3.json", "playoffs_v2.json", "playoffs_v1.json"),
    "live_48m": ("live_48m_v3.json", "live_48m_v2.json", "live_48m_v1.json"),
}


def resolve_artifact_candidates(
    kind: str,
    version: Optional[str],
    manifest: Dict[str, Any],
) -> List[str]:
    """Return ordered candidate filenames/paths for a model kind and optional explicit version."""
    candidates: List[str] = []
    if version:
        v_clean = str(version).strip().lower().split(":", 1)[0]
        mapped = MODEL_VERSION_MAP.get(kind, {}).get(v_clean)
        if mapped:
            candidates.append(mapped)
        elif v_clean.endswith(".json"):
            candidates.append(v_clean)
    else:
        models_block = manifest.get("models") if isinstance(manifest.get("models"), dict) else {}
        cand = models_block.get(kind)
        rel = (
            (cand.get("path") or cand.get("file"))
            if isinstance(cand, dict)
            else (cand if isinstance(cand, str) else None)
        )
        if rel:
            candidates.append(rel)
    for fb in DEFAULT_MODEL_FALLBACKS.get(kind, ()):
        if fb not in candidates:
            candidates.append(fb)
    return candidates


def extract_v6_team_fields(
    loc: Dict[str, Any],
    lg_base: Dict[str, float],
    *,
    adj_drtg: float,
    adj_net: float,
    top8: float,
    default_top2: float,
    missing_par: float,
) -> Dict[str, Any]:
    """Extract all v3..v6 and playoffs_v3 team scalars with safe defaults when absent."""
    return {
        "close_win_luck": float(loc.get("close_win_luck", 0.0)),
        # v3 spatial shot-quality scalars
        "adj_zreg_drtg": (
            float(loc["adj_zreg_drtg"]) if loc.get("adj_zreg_drtg") is not None else (adj_drtg - 114.0)
        ),
        "def_zreg_luck": float(loc.get("def_zreg_luck", 0.0)),
        "opp_mid_fg_vs_exp": float(loc.get("opp_mid_fg_vs_exp", 0.0)),
        "opp_rim_fg_vs_exp": float(loc.get("opp_rim_fg_vs_exp", 0.0)),
        "three_rate": float(loc.get("three_rate", lg_base["lg_three_rate"])),
        "opp_three_rate": float(loc.get("opp_three_rate", lg_base["lg_three_rate"])),
        "rim_rate": float(loc.get("rim_rate", lg_base["lg_rim_rate"])),
        "opp_rim_rate": float(loc.get("opp_rim_rate", lg_base["lg_rim_rate"])),
        "c3_rate": float(loc.get("c3_rate", lg_base["lg_c3_rate"])),
        "opp_c3_rate": float(loc.get("opp_c3_rate", lg_base["lg_c3_rate"])),
        "paint_rate": float(loc.get("paint_rate", lg_base["lg_paint_rate"])),
        "opp_paint_rate": float(loc.get("opp_paint_rate", lg_base["lg_paint_rate"])),
        "mid_rate": float(loc.get("mid_rate", lg_base["lg_mid_rate"])),
        "opp_mid_rate": float(loc.get("opp_mid_rate", lg_base["lg_mid_rate"])),
        "atb3_rate": float(loc.get("atb3_rate", lg_base["lg_atb3_rate"])),
        "opp_atb3_rate": float(loc.get("opp_atb3_rate", lg_base["lg_atb3_rate"])),
        # v4 5v5 stint-RAPM, continuity & volatility scalars
        "stint_rapm_roster": float(loc.get("stint_rapm_roster", adj_net)),
        "stint_lineup_orapm": float(loc.get("stint_lineup_orapm", 0.0)),
        "stint_rapm_upgrade": float(loc.get("stint_rapm_upgrade", 0.0)),
        "stint_top2_rapm": float(loc.get("stint_top2_rapm", default_top2)),
        "stint_top7_rapm": float(loc.get("stint_top7_rapm", top8)),
        "prior_cont_played": float(loc.get("prior_cont_played", 0.65)),
        "prior_cont": float(loc.get("prior_cont", 0.65)),
        "team_prior_net": float(loc.get("team_prior_net", float(loc.get("prior_net", adj_net * 0.5)))),
        "dn_vol": float(loc.get("dn_vol", 9.45)),
        # v5 role-aware injury & B2B scalars
        "rest_bounceback_par": float(loc.get("rest_bounceback_par", 0.0)),
        "multi_star_nl_conf": float(loc.get("multi_star_nl_conf", 0.0)),
        "b2b_ot_fatigue": float(loc.get("b2b_ot_fatigue", 0.0)),
        "b2b_star_rest": float(loc.get("b2b_star_rest", 0.0)),
        "return_rust": float(loc.get("return_rust", 0.0)),
        "b2b_adj_missing_par": float(loc.get("b2b_adj_missing_par", missing_par)),
        # v5b schedule & PBP play-style context scalars
        "trans_pts_rate": float(loc.get("trans_pts_rate", 19.0)),
        "opp_trans_pts_rate": float(loc.get("opp_trans_pts_rate", 19.0)),
        "halfcourt_drtg_3adj": float(loc.get("halfcourt_drtg_3adj", 106.0)),
        "halfcourt_ortg": float(loc.get("halfcourt_ortg", 106.0)),
        "halfcourt_net_3adj": float(loc.get("halfcourt_net_3adj", 0.0)),
        "is_b2b_live": bool(loc.get("is_b2b", False)),
        "rest_days_live": int(loc.get("rest_days", 2)) if loc.get("rest_days") is not None else 2,
        "last_game_date": loc.get("last_game_date"),
        "recent_game_dates": list(loc.get("recent_game_dates") or []),
    }


def compute_v6_matchup_features(
    home_prof: Dict[str, Any],
    away_prof: Dict[str, Any],
    lg: Dict[str, float],
    *,
    min_gp: float,
    h_b2b: bool,
    a_b2b: bool,
    h_top2: float,
    a_top2: float,
    h_missing_par: float,
    a_missing_par: float,
    h_override_par: float,
    a_override_par: float,
    is_national_tv: bool,
    neutral: bool,
) -> Dict[str, float]:
    """Compute exact zero-skew v3/v4/v5/v5b & playoffs_v3 matchup differential features."""
    lg_r = float(lg.get("lg_rim_rate", 0.303))
    lg_p = float(lg.get("lg_paint_rate", 0.144))
    lg_m = float(lg.get("lg_mid_rate", 0.125))
    lg_c3 = float(lg.get("lg_c3_rate", 0.116))
    lg_a3 = float(lg.get("lg_atb3_rate", 0.313))
    lg_3 = float(lg.get("lg_three_rate", 0.419))
    lg_rim_ex = float(lg.get("lg_rim_excess", -0.0058))

    h_3r, a_3r = float(home_prof.get("three_rate", lg_3)), float(away_prof.get("three_rate", lg_3))
    h_opp_3r = float(home_prof.get("opp_three_rate", lg_3))
    a_opp_3r = float(away_prof.get("opp_three_rate", lg_3))
    three_vol_collision_diff = (h_3r - lg_3) * (a_opp_3r - lg_3) - (a_3r - lg_3) * (h_opp_3r - lg_3)

    h_rr, a_rr = float(home_prof.get("rim_rate", lg_r)), float(away_prof.get("rim_rate", lg_r))
    h_opp_rex = float(home_prof.get("opp_rim_fg_vs_exp", 0.0))
    a_opp_rex = float(away_prof.get("opp_rim_fg_vs_exp", 0.0))
    rim_collision_ctr_diff = (
        (h_rr - lg_r) * (a_opp_rex - lg_rim_ex) - (a_rr - lg_r) * (h_opp_rex - lg_rim_ex)
    )

    zone_val_collision_diff = sum(
        zval
        * (
            (float(home_prof.get(ok, lgz)) - lgz) * (float(away_prof.get(dk, lgz)) - lgz)
            - (float(away_prof.get(ok, lgz)) - lgz) * (float(home_prof.get(dk, lgz)) - lgz)
        )
        for ok, dk, lgz, zval in (
            ("rim_rate", "opp_rim_rate", lg_r, 0.105),
            ("c3_rate", "opp_c3_rate", lg_c3, 0.045),
            ("atb3_rate", "opp_atb3_rate", lg_a3, 0.000),
            ("paint_rate", "opp_paint_rate", lg_p, -0.115),
            ("mid_rate", "opp_mid_rate", lg_m, -0.115),
        )
    )

    h_stint_top7 = float(home_prof.get("stint_top7_rapm", home_prof["playoff_top8_net"])) - 0.65 * h_override_par
    a_stint_top7 = float(away_prof.get("stint_top7_rapm", away_prof["playoff_top8_net"])) - 0.65 * a_override_par
    cont_early_prior_diff = math.exp(-max(0.0, min_gp) / 10.0) * (
        float(home_prof.get("prior_cont", 0.65))
        * float(home_prof.get("team_prior_net", home_prof.get("prior_net", 0.0)))
        - float(away_prof.get("prior_cont", 0.65))
        * float(away_prof.get("team_prior_net", away_prof.get("prior_net", 0.0)))
    )

    h_rest_bounce = float(home_prof.get("rest_bounceback_par", 0.0)) if not h_b2b else 0.0
    a_rest_bounce = float(away_prof.get("rest_bounceback_par", 0.0)) if not a_b2b else 0.0
    h_b2b_ot = float(home_prof.get("b2b_ot_fatigue", 0.0)) if h_b2b else 0.0
    a_b2b_ot = float(away_prof.get("b2b_ot_fatigue", 0.0)) if a_b2b else 0.0
    h_b2b_miss = float(home_prof.get("b2b_adj_missing_par", h_missing_par)) + h_override_par
    a_b2b_miss = float(away_prof.get("b2b_adj_missing_par", a_missing_par)) + a_override_par

    h_stint_orapm = float(home_prof.get("stint_lineup_orapm", 0.0)) - 0.45 * h_override_par
    a_stint_orapm = float(away_prof.get("stint_lineup_orapm", 0.0)) - 0.45 * a_override_par
    h_stint_upg = float(home_prof.get("stint_rapm_upgrade", 0.0)) - 0.55 * h_override_par
    a_stint_upg = float(away_prof.get("stint_rapm_upgrade", 0.0)) - 0.55 * a_override_par
    h_base_miss = float(home_prof.get("missing_par", h_missing_par))
    a_base_miss = float(away_prof.get("missing_par", a_missing_par))
    h_ms_nl = float(home_prof.get("multi_star_nl_conf", 0.0)) - 0.15 * (
        max(0.0, h_missing_par - 6.0) - max(0.0, h_base_miss - 6.0)
    )
    a_ms_nl = float(away_prof.get("multi_star_nl_conf", 0.0)) - 0.15 * (
        max(0.0, a_missing_par - 6.0) - max(0.0, a_base_miss - 6.0)
    )

    return {
        "adj_zreg_drtg_diff": (
            float(home_prof.get("adj_zreg_drtg", home_prof["adj_drtg"] - 114.0))
            - float(away_prof.get("adj_zreg_drtg", away_prof["adj_drtg"] - 114.0))
        ),
        "def_zreg_luck_diff": float(home_prof.get("def_zreg_luck", 0.0)) - float(away_prof.get("def_zreg_luck", 0.0)),
        "def_mid_luck_diff": float(home_prof.get("opp_mid_fg_vs_exp", 0.0)) - float(away_prof.get("opp_mid_fg_vs_exp", 0.0)),
        "three_vol_collision_diff": three_vol_collision_diff,
        "rim_collision_ctr_diff": rim_collision_ctr_diff,
        "zone_val_collision_diff": zone_val_collision_diff,
        "stint_lineup_orapm_diff": h_stint_orapm - a_stint_orapm,
        "stint_rapm_upgrade_diff": h_stint_upg - a_stint_upg,
        "stint_top2_rapm_diff": float(home_prof.get("stint_top2_rapm", h_top2)) - float(away_prof.get("stint_top2_rapm", a_top2)),
        "stint_top7_rapm_diff": h_stint_top7 - a_stint_top7,
        "prior_cont_played_diff": float(home_prof.get("prior_cont_played", 0.65)) - float(away_prof.get("prior_cont_played", 0.65)),
        "cont_early_prior_diff": cont_early_prior_diff,
        "dn_vol_diff": float(home_prof.get("dn_vol", 9.45)) - float(away_prof.get("dn_vol", 9.45)),
        "rest_bounceback_par_diff": h_rest_bounce - a_rest_bounce,
        "multi_star_nl_conf_diff": h_ms_nl - a_ms_nl,
        "b2b_ot_fatigue_diff": h_b2b_ot - a_b2b_ot,
        "b2b_star_rest_diff": (h_top2 if h_b2b else 0.0) - (a_top2 if a_b2b else 0.0),
        "return_rust_diff": float(home_prof.get("return_rust", 0.0)) - float(away_prof.get("return_rust", 0.0)),
        "b2b_adj_missing_par_diff": h_b2b_miss - a_b2b_miss,
        "nat_tv_hca": (1.0 if bool(is_national_tv) else 0.0) * (0.0 if neutral else 1.0),
        "trans_net_pts_rate_diff": (
            (float(home_prof.get("trans_pts_rate", 19.0)) - float(home_prof.get("opp_trans_pts_rate", 19.0)))
            - (float(away_prof.get("trans_pts_rate", 19.0)) - float(away_prof.get("opp_trans_pts_rate", 19.0)))
        ),
        "halfcourt_drtg_3adj_diff": float(home_prof.get("halfcourt_drtg_3adj", 106.0)) - float(
            away_prof.get("halfcourt_drtg_3adj", 106.0)
        ),
    }
