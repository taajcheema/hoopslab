"""Config, geo/rest helpers, and rank-1 Ridge kernels for PIT Regular Season features.

Separated from `ml/features_pit.py` to keep both modules concise (<600 lines)
and strictly zero-leakage (`game_date < d`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARENAS_GEO_PATH = REPO_ROOT / "data" / "nba_arenas_geo.json"

_EARTH_RADIUS_MILES = 3958.7613

# Canonical feature superset aligned 1:1 with both regseason_v1 and regseason_v2
CANONICAL_REGSEASON_FEATURES: Tuple[str, ...] = (
    # Core slow & fast Ridge efficiency + asymmetric defensive 3P% luck regression
    "adj_net_diff",
    "adj_ortg_diff",
    "adj_drtg_diff",
    "def_3opp_luck_slow",
    "fast_net_diff",
    "fast_net_delta_diff",
    "fast_ortg_delta",
    "fast_drtg_3opp_delta",
    "fast_def_3luck_delta",
    "pace_diff",
    "last10_net_diff",
    # Upgraded PIT Bayesian Joint-RAPM / PAR roster & lineup features
    "active_par_diff",
    "injury_adj_pts",
    "roster_par_net_diff",
    "lineup_med_diff",
    "lineup_upgrade_diff",
    "top3_par_diff",
    "top2_par_diff",
    "best_par_diff",
    # Record, schedule, travel, late-season tanking & GP-gated early prior
    "win_pct_diff",
    "rest_diff",
    "b2b_diff",
    "home_b2b",
    "away_b2b",
    "rest_travel_adj_pts",
    "travel_miles",
    "tz_delta",
    "altitude_shock",
    "tank_diff",
    "early_prior_net_diff",
    "is_home",
)


@dataclass(frozen=True)
class PITFeatureConfig:
    """Hyperparameters for strictly PIT Dual-Horizon Ridge, 3P-luck regression & baselines."""

    ridge_alpha: float = 10.0
    ridge_alpha_fast: float = 9.0
    hca_ridge_alpha: float = 1.0
    pace_ridge_alpha: float = 10.0
    decay_half_life_days: float = 70.0
    half_life_fast_days: float = 7.0
    prior_season_carry: float = 0.38
    prior_pace_carry: float = 0.55
    prior_win_pct_carry: float = 0.45
    prior_win_pct_weight: float = 4.0
    last10_window: int = 10
    margin_soft_cap: float = 14.0
    team_3p_prior_att: float = 700.0
    team_shoot_season_carry: float = 0.45
    include_prior_playoffs: bool = True
    use_3p_regressed_drtg: bool = True
    tank_min_gp: int = 55
    tank_max_wp: float = 0.38
    early_prior_decay_gp: float = 10.0
    # FiveThirtyEight NBA Margin Elo baseline parameters
    elo_init: float = 1500.0
    elo_k: float = 20.0
    elo_hca: float = 75.0
    elo_season_carry: float = 0.75
    # Raw Net-Rating baseline parameters
    raw_net_prior_games: float = 8.0
    raw_net_hca_pts: float = 2.6
    raw_net_sigma: float = 13.0

    @classmethod
    def v1_legacy(cls) -> "PITFeatureConfig":
        """Exact v1 configuration for apples-to-apples benchmark verification."""
        return cls(
            ridge_alpha=14.0,
            ridge_alpha_fast=14.0,
            hca_ridge_alpha=1.0,
            pace_ridge_alpha=10.0,
            decay_half_life_days=160.0,
            half_life_fast_days=7.0,
            prior_season_carry=0.65,
            prior_pace_carry=0.55,
            prior_win_pct_carry=0.45,
            prior_win_pct_weight=4.0,
            last10_window=10,
            margin_soft_cap=28.0,
            include_prior_playoffs=False,
            use_3p_regressed_drtg=False,
            tank_min_gp=55,
            tank_max_wp=0.35,
            early_prior_decay_gp=10.0,
        )


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in miles between two (lat, lon) coordinates."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi * 0.5) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam * 0.5) ** 2
    return 2.0 * _EARTH_RADIUS_MILES * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def load_arenas_geo(path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Load 30-team arena geo metadata from data/nba_arenas_geo.json."""
    geo_path = path or DEFAULT_ARENAS_GEO_PATH
    raw = json.loads(Path(geo_path).read_text(encoding="utf-8"))
    return dict(raw.get("teams", {}))


def _parse_iso_date(date_str: str) -> date:
    return date.fromisoformat(str(date_str)[:10])


def _soft_cap_delta(val: float, cap: float) -> float:
    """Smoothly dampen extreme garbage-time blowouts beyond `cap`."""
    if abs(val) <= cap:
        return val
    excess = abs(val) - cap
    sign = 1.0 if val > 0.0 else -1.0
    return sign * (cap + 6.0 * math.tanh(excess / 12.0))


def _compute_travel_context(
    home_id: str,
    away_origin_id: str,
    geo: Dict[str, Dict[str, Any]],
) -> Tuple[float, float, float]:
    """Compute (travel_miles, tz_delta, altitude_shock) matching api/shared/storage.py."""
    h = geo.get(home_id, {})
    a = geo.get(away_origin_id, {})
    if not h or not a:
        return 0.0, 0.0, 0.0
    dist = haversine_miles(
        float(h.get("lat", 0.0)),
        float(h.get("lon", 0.0)),
        float(a.get("lat", 0.0)),
        float(a.get("lon", 0.0)),
    )
    tz_delta = abs(float(h.get("tz_offset", -5)) - float(a.get("tz_offset", -5)))
    h_elev = float(h.get("elev_ft", 0.0))
    a_elev = float(a.get("elev_ft", 0.0))
    alt = max(0.0, (h_elev - a_elev) / 5280.0) if h_elev >= 4000.0 and a_elev < 3000.0 else 0.0
    return round(dist, 1), tz_delta, round(alt, 4)


def _compute_rest_travel_adj_pts(
    rest_diff: float,
    home_b2b: bool,
    away_b2b: bool,
    travel_miles: float,
    tz_delta: float,
    altitude_shock: float,
    neutral: bool,
) -> float:
    """Exact rest/B2B/travel/altitude point composite matching api/shared/inference_service.py."""
    b2b_diff = (1.0 if home_b2b else 0.0) - (1.0 if away_b2b else 0.0)
    if neutral:
        b2b_pts = -1.75 * b2b_diff
        travel_pts = 0.0
        altitude_pts = 0.0
    else:
        b2b_pts = (-1.60 if home_b2b else 0.0) + (1.90 if away_b2b else 0.0)
        travel_pts = (
            0.35 * max(0.0, (travel_miles - 1200.0) / 1000.0)
            + 0.20 * max(0.0, tz_delta - 1.0)
        )
        altitude_pts = 0.85 * altitude_shock
    return 0.40 * float(rest_diff) + b2b_pts + travel_pts + altitude_pts


def rank1_od_update(
    A: np.ndarray,
    B: np.ndarray,
    hi: int,
    ai: int,
    n: int,
    hca_sign: float,
    wt: float,
    yh: np.ndarray,
    ya: np.ndarray,
) -> None:
    """Simultaneous multi-RHS rank-1 updates for [off_0..N-1, def_0..N-1, hca] Ridge."""
    hcai = 2 * n
    hdi = n + hi
    adi = n + ai
    for oi, di, cs, yv in ((hi, adi, 0.5 * hca_sign, yh), (ai, hdi, -0.5 * hca_sign, ya)):
        A[oi, oi] += wt
        A[di, di] += wt
        A[oi, di] += wt
        A[di, oi] += wt
        if cs != 0.0:
            A[hcai, hcai] += wt * cs * cs
            A[oi, hcai] += wt * cs
            A[hcai, oi] += wt * cs
            A[di, hcai] += wt * cs
            A[hcai, di] += wt * cs
        B[oi] += wt * yv
        B[di] += wt * yv
        B[hcai] += wt * cs * yv
