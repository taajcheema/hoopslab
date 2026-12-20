"""Strictly zero-leakage Point-in-Time (PIT) NBA Regular Season feature engine.

Every feature emitted for a game on date `d` uses ONLY completed games and box
scores strictly before `d` (`game_date < d`), enforced structurally by a
chronological date-by-date state machine:
  1. Emit all pre-game features for games on date `d` from state `< d`.
  2. Ingest outcomes from date `d` into state only after Step 1 completes.

Produces exact canonical feature names aligned with `api/shared/inference_service.py`
plus strictly PIT benchmark baselines (FiveThirtyEight Margin Elo and Raw NetRtg).
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ml.player_impact import PlayerImpactConfig, compute_pit_player_impact

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARENAS_GEO_PATH = REPO_ROOT / "data" / "nba_arenas_geo.json"

# Canonical feature names consumed by api/shared/inference_service.py
CANONICAL_REGSEASON_FEATURES: Tuple[str, ...] = (
    "adj_net_diff",
    "adj_ortg_diff",
    "adj_drtg_diff",
    "pace_diff",
    "last10_net_diff",
    "active_par_diff",
    "injury_adj_pts",
    "win_pct_diff",
    "rest_diff",
    "b2b_diff",
    "home_b2b",
    "away_b2b",
    "rest_travel_adj_pts",
    "travel_miles",
    "tz_delta",
    "altitude_shock",
    "is_home",
)

_EARTH_RADIUS_MILES = 3958.7613
_DEFAULT_LEAGUE_ORTG = 112.0
_DEFAULT_LEAGUE_PACE = 100.0


@dataclass(frozen=True)
class PITFeatureConfig:
    """Hyperparameters for strictly PIT chronological Ridge ratings & baselines."""

    ridge_alpha: float = 14.0
    hca_ridge_alpha: float = 1.0
    pace_ridge_alpha: float = 10.0
    decay_half_life_days: float = 160.0
    prior_season_carry: float = 0.65
    prior_pace_carry: float = 0.55
    prior_win_pct_carry: float = 0.45
    prior_win_pct_weight: float = 4.0
    last10_window: int = 10
    margin_soft_cap: float = 28.0
    # FiveThirtyEight NBA Margin Elo baseline parameters
    elo_init: float = 1500.0
    elo_k: float = 20.0
    elo_hca: float = 75.0
    elo_season_carry: float = 0.75
    # Raw Net-Rating baseline parameters
    raw_net_prior_games: float = 8.0
    raw_net_hca_pts: float = 2.6
    raw_net_sigma: float = 13.0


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


class _ChronologicalTeamState:
    """Exact chronological state machine for opponent-adjusted ratings, Four Factors, & Elo."""

    def __init__(self, team_slugs: List[str], cfg: PITFeatureConfig) -> None:
        self.cfg = cfg
        self.teams = sorted(team_slugs)
        self.n_teams = len(self.teams)
        self.idx = {t: i for i, t in enumerate(self.teams)}
        self.current_season: Optional[int] = None
        self.last_date: Optional[date] = None

        # Incremental exponential-decay Ridge normal equations:
        # Efficiency params: [off_0..off_{N-1}, def_0..def_{N-1}, hca]
        dim = 2 * self.n_teams + 1
        self.A_eff = np.zeros((dim, dim), dtype=np.float64)
        self.b_eff = np.zeros(dim, dtype=np.float64)
        self.prior_eff = np.zeros(dim, dtype=np.float64)
        self.prior_eff[-1] = 2.6

        # Pace params: [pace_0..pace_{N-1}]
        self.A_pace = np.zeros((self.n_teams, self.n_teams), dtype=np.float64)
        self.b_pace = np.zeros(self.n_teams, dtype=np.float64)
        self.prior_pace = np.zeros(self.n_teams, dtype=np.float64)

        # League baselines (exponentially decayed within season)
        self.league_ortg_wsum = 0.0
        self.league_poss_wsum = 0.0
        self.league_pace_wsum = 0.0
        self.league_pace_wt = 0.0
        self.prev_league_ortg = _DEFAULT_LEAGUE_ORTG
        self.prev_league_pace = _DEFAULT_LEAGUE_PACE

        # Cached solved ratings as of current date (< d)
        self.off_eff = np.zeros(self.n_teams, dtype=np.float64)
        self.def_eff = np.zeros(self.n_teams, dtype=np.float64)
        self.pace_eff = np.zeros(self.n_teams, dtype=np.float64)

        # Season-level team accumulators (strictly reset on new season)
        self.prior_win_pct: Dict[str, float] = {t: 0.5 for t in self.teams}
        self.prior_raw_net: Dict[str, float] = {t: 0.0 for t in self.teams}
        self._init_season_accumulators()

        # FiveThirtyEight Margin Elo (persists across seasons with 0.75 carry)
        self.elo: Dict[str, float] = {t: cfg.elo_init for t in self.teams}

    def _init_season_accumulators(self) -> None:
        self.wins: Dict[str, int] = {t: 0 for t in self.teams}
        self.losses: Dict[str, int] = {t: 0 for t in self.teams}
        self.last_game_date: Dict[str, Optional[date]] = {t: None for t in self.teams}
        self.last_game_venue: Dict[str, Optional[str]] = {t: None for t in self.teams}
        self.recent_game_dates: Dict[str, Deque[date]] = {t: deque(maxlen=6) for t in self.teams}
        self.recent_nets: Dict[str, Deque[float]] = {
            t: deque(maxlen=self.cfg.last10_window) for t in self.teams
        }
        self.raw_pts: Dict[str, float] = {t: 0.0 for t in self.teams}
        self.raw_opp_pts: Dict[str, float] = {t: 0.0 for t in self.teams}
        self.raw_poss: Dict[str, float] = {t: 0.0 for t in self.teams}
        self.ff: Dict[str, Dict[str, float]] = {
            t: {
                k: 0.0
                for k in (
                    "fgm", "fga", "fg3m", "fta", "orb", "drb", "tov",
                    "opp_fgm", "opp_fga", "opp_fg3m", "opp_fta", "opp_orb", "opp_drb", "opp_tov",
                )
            }
            for t in self.teams
        }

    def _league_ortg(self) -> float:
        if self.league_poss_wsum < 200.0:
            return self.prev_league_ortg
        return self.league_ortg_wsum / self.league_poss_wsum

    def _league_pace(self) -> float:
        if self.league_pace_wt < 5.0:
            return self.prev_league_pace
        return self.league_pace_wsum / self.league_pace_wt

    def _solve_ridge(self) -> None:
        """Solve MAP/Prior-Centered Ridge equations using only accumulated games < d."""
        n = self.n_teams
        reg_eff = np.eye(2 * n + 1, dtype=np.float64) * self.cfg.ridge_alpha
        reg_eff[-1, -1] = self.cfg.hca_ridge_alpha
        lhs_eff = self.A_eff + reg_eff
        rhs_eff = self.b_eff + reg_eff @ self.prior_eff
        beta_eff = np.linalg.solve(lhs_eff, rhs_eff)

        off = beta_eff[:n]
        deff = beta_eff[n : 2 * n]
        self.off_eff = off - np.mean(off)
        self.def_eff = deff - np.mean(deff)

        reg_pace = np.eye(n, dtype=np.float64) * self.cfg.pace_ridge_alpha
        beta_pace = np.linalg.solve(
            self.A_pace + reg_pace,
            self.b_pace + reg_pace @ self.prior_pace,
        )
        self.pace_eff = beta_pace - np.mean(beta_pace)

    def _decay_to_date(self, cur_date: date) -> None:
        """Apply exact exponential recency decay from `last_date` to `cur_date`."""
        if self.last_date is None:
            return
        dt_days = (cur_date - self.last_date).days
        if dt_days <= 0:
            return
        gamma = math.exp(-math.log(2.0) * float(dt_days) / self.cfg.decay_half_life_days)
        self.A_eff *= gamma
        self.b_eff *= gamma
        self.A_pace *= gamma
        self.b_pace *= gamma
        self.league_ortg_wsum *= gamma
        self.league_poss_wsum *= gamma
        self.league_pace_wsum *= gamma
        self.league_pace_wt *= gamma

    def advance_to_date(self, season: int, cur_date: date) -> None:
        """Handle season transition or within-season time decay before emitting date `cur_date`."""
        if self.current_season is None:
            self.current_season = season
            self._solve_ridge()
            return

        if season > self.current_season:
            # Finalize prior-season ratings strictly from completed prior season
            self._solve_ridge()
            self.prev_league_ortg = self._league_ortg()
            self.prev_league_pace = self._league_pace()

            n = self.n_teams
            self.prior_eff[:n] = self.cfg.prior_season_carry * self.off_eff
            self.prior_eff[n : 2 * n] = self.cfg.prior_season_carry * self.def_eff
            self.prior_eff[-1] = 2.6
            self.prior_pace = self.cfg.prior_pace_carry * self.pace_eff

            # Reset incremental matrices for the new regular season
            self.A_eff.fill(0.0)
            self.b_eff.fill(0.0)
            self.A_pace.fill(0.0)
            self.b_pace.fill(0.0)
            self.league_ortg_wsum = 0.0
            self.league_poss_wsum = 0.0
            self.league_pace_wsum = 0.0
            self.league_pace_wt = 0.0

            # Carry prior win_pct, raw_net, and FiveThirtyEight Elo mean reversion
            for t in self.teams:
                gp = self.wins[t] + self.losses[t]
                if gp > 0:
                    wp = self.wins[t] / float(gp)
                    self.prior_win_pct[t] = 0.5 + self.cfg.prior_win_pct_carry * (wp - 0.5)
                    raw_n = 100.0 * (self.raw_pts[t] - self.raw_opp_pts[t]) / max(1.0, self.raw_poss[t])
                    self.prior_raw_net[t] = self.cfg.prior_season_carry * raw_n
                self.elo[t] = (
                    self.cfg.elo_season_carry * self.elo[t]
                    + (1.0 - self.cfg.elo_season_carry) * self.cfg.elo_init
                )

            self._init_season_accumulators()
            self.current_season = season
            self.last_date = None
            self._solve_ridge()
            return

        # Same season: decay past observations to `cur_date` and re-solve
        self._decay_to_date(cur_date)
        self._solve_ridge()

    def team_snapshot(self, team_id: str, cur_date: date) -> Dict[str, Any]:
        """Return strictly PIT (`< cur_date`) team ratings, Four Factors, rest, and Elo."""
        i = self.idx[team_id]
        lg_ortg = self._league_ortg()
        lg_pace = self._league_pace()

        adj_ortg = lg_ortg + float(self.off_eff[i])
        adj_drtg = lg_ortg + float(self.def_eff[i])
        adj_net = adj_ortg - adj_drtg
        pace = lg_pace + float(self.pace_eff[i])

        w = self.wins[team_id]
        l = self.losses[team_id]
        gp = w + l
        # Smooth early-season win_pct with decayed prior; converges to wins/gp quickly
        pw = self.cfg.prior_win_pct_weight
        win_pct = (float(w) + pw * self.prior_win_pct[team_id]) / (float(gp) + pw)
        raw_win_pct = float(w) / float(gp) if gp > 0 else 0.5

        # Last-10 net rating shrunk toward adj_net when < 5 games played in season
        rec = self.recent_nets[team_id]
        if len(rec) >= 5:
            last10_net = float(sum(rec) / len(rec))
        elif len(rec) > 0:
            wt = len(rec) / 5.0
            last10_net = wt * float(sum(rec) / len(rec)) + (1.0 - wt) * adj_net
        else:
            last10_net = adj_net

        # Raw Net Rating baseline (with mild prior shrinkage for first few games)
        poss_tot = self.raw_poss[team_id]
        if gp > 0 and poss_tot > 0.0:
            raw_net_cur = 100.0 * (self.raw_pts[team_id] - self.raw_opp_pts[team_id]) / poss_tot
            raw_net = (gp * raw_net_cur + self.cfg.raw_net_prior_games * self.prior_raw_net[team_id]) / (
                gp + self.cfg.raw_net_prior_games
            )
        else:
            raw_net = self.prior_raw_net[team_id]

        # Rest days, B2B, and 3-in-4 nights strictly from prior game dates
        prev_d = self.last_game_date[team_id]
        if prev_d is None:
            rest_days = 3
        else:
            rest_days = max(0, min(7, (cur_date - prev_d).days - 1))
        is_b2b = rest_days == 0

        recent_in_3d = sum(1 for d_prev in self.recent_game_dates[team_id] if 1 <= (cur_date - d_prev).days <= 3)
        is_3in4 = recent_in_3d >= 2

        # Four Factors (strictly PIT with mild league-mean prior for game 0)
        f = self.ff[team_id]
        fga = f["fga"]
        ofga = f["opp_fga"]
        efg = (f["fgm"] + 0.5 * f["fg3m"] + 250.0 * 0.535) / (fga + 250.0)
        tov = (f["tov"] + 300.0 * 0.135) / (poss_tot + 300.0)
        orb = (f["orb"] + 150.0 * 0.245) / (f["orb"] + f["opp_drb"] + 150.0)
        ftr = (f["fta"] + 250.0 * 0.245) / (fga + 250.0)

        opp_efg = (f["opp_fgm"] + 0.5 * f["opp_fg3m"] + 250.0 * 0.535) / (ofga + 250.0)
        opp_tov = (f["opp_tov"] + 300.0 * 0.135) / (poss_tot + 300.0)
        opp_orb = (f["opp_orb"] + 150.0 * 0.245) / (f["opp_orb"] + f["drb"] + 150.0)
        opp_ftr = (f["opp_fta"] + 250.0 * 0.245) / (ofga + 250.0)

        # Late-season tanking/rest diagnostic
        tank_flag = 1.0 if (gp >= 55 and raw_win_pct < 0.35) else 0.0

        return {
            "gp": gp,
            "adj_ortg": adj_ortg,
            "adj_drtg": adj_drtg,
            "adj_net": adj_net,
            "pace": pace,
            "last10_net": last10_net,
            "win_pct": win_pct,
            "raw_net": raw_net,
            "rest_days": rest_days,
            "is_b2b": is_b2b,
            "is_3in4": is_3in4,
            "last_venue": self.last_game_venue[team_id],
            "elo": self.elo[team_id],
            "efg": efg,
            "tov": tov,
            "orb": orb,
            "ftr": ftr,
            "opp_efg": opp_efg,
            "opp_tov": opp_tov,
            "opp_orb": opp_orb,
            "opp_ftr": opp_ftr,
            "tank_flag": tank_flag,
        }

    def ingest_date_games(self, cur_date: date, day_rows: List[Any]) -> None:
        """Ingest all games played on `cur_date` strictly AFTER emitting features."""
        n = self.n_teams
        lg_ortg_ref = self._league_ortg()
        lg_pace_ref = self._league_pace()

        for row in day_rows:
            h_team = str(row.home_team)
            a_team = str(row.away_team)
            hi = self.idx[h_team]
            ai = self.idx[a_team]
            is_neutral = bool(row.is_neutral)
            hca_sign = 0.0 if is_neutral else 1.0

            poss = float(np.clip(0.5 * (float(row.home_poss_est) + float(row.away_poss_est)), 65.0, 145.0))
            h_pts = float(row.home_score)
            a_pts = float(row.away_score)
            margin = h_pts - a_pts
            h_win = 1 if margin > 0 else 0

            # Soft-cap extreme garbage-time blowout margins when updating opponent-adjusted ORtg/DRtg
            eff_margin = _soft_cap_delta(margin, self.cfg.margin_soft_cap)
            adj_shift = 0.5 * (eff_margin - margin)
            h_ortg = 100.0 * (h_pts + adj_shift) / poss
            a_ortg = 100.0 * (a_pts - adj_shift) / poss
            wt = poss / 100.0

            # Update league averages
            self.league_ortg_wsum += h_pts + a_pts
            self.league_poss_wsum += 2.0 * poss / 100.0
            self.league_pace_wsum += poss
            self.league_pace_wt += 1.0

            # Rank-1 updates to A_eff, b_eff (Home offense vs Away defense; Away offense vs Home defense)
            y_h = h_ortg - lg_ortg_ref
            y_a = a_ortg - lg_ortg_ref
            hca_idx = 2 * n
            h_def_idx = n + hi
            a_def_idx = n + ai

            # Obs 1: x = e_hi + e_{n+ai} + 0.5*hca_sign*e_{2n}
            c1 = 0.5 * hca_sign
            self.A_eff[hi, hi] += wt
            self.A_eff[a_def_idx, a_def_idx] += wt
            self.A_eff[hi, a_def_idx] += wt
            self.A_eff[a_def_idx, hi] += wt
            if c1 != 0.0:
                self.A_eff[hca_idx, hca_idx] += wt * c1 * c1
                self.A_eff[hi, hca_idx] += wt * c1
                self.A_eff[hca_idx, hi] += wt * c1
                self.A_eff[a_def_idx, hca_idx] += wt * c1
                self.A_eff[hca_idx, a_def_idx] += wt * c1
            self.b_eff[hi] += wt * y_h
            self.b_eff[a_def_idx] += wt * y_h
            self.b_eff[hca_idx] += wt * c1 * y_h

            # Obs 2: x = e_ai + e_{n+hi} - 0.5*hca_sign*e_{2n}
            c2 = -0.5 * hca_sign
            self.A_eff[ai, ai] += wt
            self.A_eff[h_def_idx, h_def_idx] += wt
            self.A_eff[ai, h_def_idx] += wt
            self.A_eff[h_def_idx, ai] += wt
            if c2 != 0.0:
                self.A_eff[hca_idx, hca_idx] += wt * c2 * c2
                self.A_eff[ai, hca_idx] += wt * c2
                self.A_eff[hca_idx, ai] += wt * c2
                self.A_eff[h_def_idx, hca_idx] += wt * c2
                self.A_eff[hca_idx, h_def_idx] += wt * c2
            self.b_eff[ai] += wt * y_a
            self.b_eff[h_def_idx] += wt * y_a
            self.b_eff[hca_idx] += wt * c2 * y_a

            # Pace update: 0.5 * (p_hi + p_ai) = poss - lg_pace_ref
            y_p = poss - lg_pace_ref
            self.A_pace[hi, hi] += 0.25
            self.A_pace[ai, ai] += 0.25
            self.A_pace[hi, ai] += 0.25
            self.A_pace[ai, hi] += 0.25
            self.b_pace[hi] += 0.5 * y_p
            self.b_pace[ai] += 0.5 * y_p

            # Raw season stats, Last-10 net, Four Factors, rest & venue history
            net_h = 100.0 * (h_pts - a_pts) / poss
            if h_win:
                self.wins[h_team] += 1
                self.losses[a_team] += 1
            else:
                self.losses[h_team] += 1
                self.wins[a_team] += 1

            self.recent_nets[h_team].append(net_h)
            self.recent_nets[a_team].append(-net_h)
            self.last_game_date[h_team] = cur_date
            self.last_game_date[a_team] = cur_date
            self.recent_game_dates[h_team].append(cur_date)
            self.recent_game_dates[a_team].append(cur_date)
            venue_id = None if is_neutral else h_team
            self.last_game_venue[h_team] = venue_id
            self.last_game_venue[a_team] = venue_id

            self.raw_pts[h_team] += h_pts
            self.raw_opp_pts[h_team] += a_pts
            self.raw_poss[h_team] += poss
            self.raw_pts[a_team] += a_pts
            self.raw_opp_pts[a_team] += h_pts
            self.raw_poss[a_team] += poss

            for side, opp, t_slug in (("home", "away", h_team), ("away", "home", a_team)):
                fd = self.ff[t_slug]
                for stat in ("fgm", "fga", "fg3m", "fta", "orb", "drb", "tov"):
                    fd[stat] += float(getattr(row, f"{side}_{stat}"))
                    fd[f"opp_{stat}"] += float(getattr(row, f"{opp}_{stat}"))

            # FiveThirtyEight NBA Margin Elo update
            elo_h = self.elo[h_team]
            elo_a = self.elo[a_team]
            elo_diff_h = (elo_h + (0.0 if is_neutral else self.cfg.elo_hca)) - elo_a
            p_elo_h = 1.0 / (1.0 + 10.0 ** (-elo_diff_h / 400.0))
            elo_diff_winner = elo_diff_h if h_win else -elo_diff_h
            mov_mult = ((abs(margin) + 3.0) ** 0.8) / (7.5 + 0.006 * elo_diff_winner)
            delta_elo = self.cfg.elo_k * mov_mult * (float(h_win) - p_elo_h)
            self.elo[h_team] = elo_h + delta_elo
            self.elo[a_team] = elo_a - delta_elo

        self.last_date = cur_date


def build_regseason_pit_features(
    games_df: pd.DataFrame,
    player_box_df: pd.DataFrame,
    *,
    geo: Optional[Dict[str, Dict[str, Any]]] = None,
    config: Optional[PITFeatureConfig] = None,
    player_config: Optional[PlayerImpactConfig] = None,
) -> pd.DataFrame:
    """Build strictly PIT (`game_date < d`) NBA Regular Season feature matrix.

    Args:
        games_df: Canonical games DataFrame (may include season_type 2 and 3;
            regular-season features are emitted strictly for `season_type == 2`).
        player_box_df: Canonical player box DataFrame for PIT BPM/PAR impact.
        geo: Optional arenas geo dict; defaults to `data/nba_arenas_geo.json`.
        config: Optional `PITFeatureConfig`.
        player_config: Optional `PlayerImpactConfig`.

    Returns:
        DataFrame with 1 row per regular-season game (`season_type == 2`),
        containing metadata, all canonical inference features, diagnostics,
        targets (`home_win`, `margin_home`), and strictly PIT baseline predictions
        (`elo_prob_home`, `net_rtg_prob_home`).
    """
    cfg = config or PITFeatureConfig()
    geo_map = geo if geo is not None else load_arenas_geo()

    # Strictly filter team-rating state machine to regular season (season_type == 2)
    reg_games = (
        games_df[games_df["season_type"] == 2]
        .sort_values(["game_date", "game_id"])
        .reset_index(drop=True)
    )
    if reg_games.empty:
        return pd.DataFrame()

    # Compute strictly PIT player impact (active_par_diff, injury_adj_pts)
    # Passing full games_df allows prior-season playoffs (< d) to inform player BPM
    pi_df = compute_pit_player_impact(
        games_df,
        player_box_df,
        config=player_config,
        target_season_type=2,
    )
    pi_lookup = pi_df.set_index("game_id").to_dict(orient="index") if not pi_df.empty else {}

    team_slugs = sorted(
        set(reg_games["home_team"].astype(str).unique())
        | set(reg_games["away_team"].astype(str).unique())
        | set(geo_map.keys())
    )
    state = _ChronologicalTeamState(team_slugs, cfg)
    records: List[Dict[str, Any]] = []

    for game_date, grp in reg_games.groupby("game_date", sort=True):
        date_str = str(game_date)
        cur_date = _parse_iso_date(date_str)
        day_rows = list(grp.itertuples(index=False))
        max_season = max(int(r.season) for r in day_rows)

        # Advance state to `cur_date` strictly using games < `cur_date`
        state.advance_to_date(max_season, cur_date)

        # STEP 1: Emit pre-game PIT features for every game on `cur_date`
        for row in day_rows:
            gid = str(row.game_id)
            s = int(row.season)
            h_team = str(row.home_team)
            a_team = str(row.away_team)
            is_neutral = bool(row.is_neutral)

            hs = state.team_snapshot(h_team, cur_date)
            as_ = state.team_snapshot(a_team, cur_date)

            rest_diff = float(max(-3, min(3, hs["rest_days"] - as_["rest_days"])))
            h_b2b = bool(hs["is_b2b"])
            a_b2b = bool(as_["is_b2b"])
            b2b_diff = (1.0 if h_b2b else 0.0) - (1.0 if a_b2b else 0.0)

            if is_neutral:
                travel_miles, tz_delta, altitude_shock = 0.0, 0.0, 0.0
            else:
                # Use away team's previous game arena when on a road trip (rest <= 2 days),
                # else away team's home arena (aligned with api/shared/storage.py).
                away_origin = (
                    as_["last_venue"]
                    if (as_["rest_days"] <= 2 and as_["last_venue"] is not None)
                    else a_team
                )
                travel_miles, tz_delta, altitude_shock = _compute_travel_context(
                    h_team, away_origin, geo_map
                )

            rest_travel_adj_pts = _compute_rest_travel_adj_pts(
                rest_diff=rest_diff,
                home_b2b=h_b2b,
                away_b2b=a_b2b,
                travel_miles=travel_miles,
                tz_delta=tz_delta,
                altitude_shock=altitude_shock,
                neutral=is_neutral,
            )

            pi = pi_lookup.get(gid, {})
            active_par_diff = float(pi.get("active_par_diff", 0.0))
            injury_adj_pts = float(pi.get("injury_adj_pts", 0.0))
            home_active_par = float(pi.get("home_active_par", 0.0))
            away_active_par = float(pi.get("away_active_par", 0.0))
            home_missing_par = float(pi.get("home_missing_par", 0.0))
            away_missing_par = float(pi.get("away_missing_par", 0.0))

            # Strictly PIT Benchmark 1: FiveThirtyEight Margin Elo
            elo_diff = hs["elo"] - as_["elo"]
            elo_eff = elo_diff + (0.0 if is_neutral else cfg.elo_hca)
            elo_prob_home = 1.0 / (1.0 + 10.0 ** (-elo_eff / 400.0))

            # Strictly PIT Benchmark 2: Raw Net-Rating + static HCA
            raw_net_diff = hs["raw_net"] - as_["raw_net"]
            raw_spread = raw_net_diff + (0.0 if is_neutral else cfg.raw_net_hca_pts)
            net_rtg_prob_home = 0.5 * (1.0 + math.erf(raw_spread / (cfg.raw_net_sigma * math.sqrt(2.0))))

            records.append(
                {
                    "game_id": gid,
                    "season": s,
                    "game_date": date_str,
                    "home_team": h_team,
                    "away_team": a_team,
                    "is_neutral": is_neutral,
                    "home_win": int(row.home_win),
                    "margin_home": float(row.margin_home),
                    # Canonical features aligned with api/shared/inference_service.py
                    "adj_net_diff": hs["adj_net"] - as_["adj_net"],
                    "adj_ortg_diff": hs["adj_ortg"] - as_["adj_ortg"],
                    "adj_drtg_diff": hs["adj_drtg"] - as_["adj_drtg"],
                    "pace_diff": hs["pace"] - as_["pace"],
                    "last10_net_diff": hs["last10_net"] - as_["last10_net"],
                    "active_par_diff": active_par_diff,
                    "injury_adj_pts": injury_adj_pts,
                    "win_pct_diff": hs["win_pct"] - as_["win_pct"],
                    "rest_diff": rest_diff,
                    "b2b_diff": b2b_diff,
                    "home_b2b": 1.0 if h_b2b else 0.0,
                    "away_b2b": 1.0 if a_b2b else 0.0,
                    "rest_travel_adj_pts": rest_travel_adj_pts,
                    "travel_miles": travel_miles,
                    "tz_delta": tz_delta,
                    "altitude_shock": altitude_shock,
                    "is_home": 0.0 if is_neutral else 1.0,
                    # Diagnostics (Four Factors, schedule density, tanking, PAR levels)
                    "home_gp": hs["gp"],
                    "away_gp": as_["gp"],
                    "season_progress": min(1.0, float(hs["gp"] + as_["gp"]) / 164.0),
                    "home_adj_net": hs["adj_net"],
                    "away_adj_net": as_["adj_net"],
                    "home_active_par": home_active_par,
                    "away_active_par": away_active_par,
                    "home_missing_par": home_missing_par,
                    "away_missing_par": away_missing_par,
                    "efg_diff": hs["efg"] - as_["efg"],
                    "tov_diff": hs["tov"] - as_["tov"],
                    "orb_diff": hs["orb"] - as_["orb"],
                    "ftr_diff": hs["ftr"] - as_["ftr"],
                    "opp_efg_diff": hs["opp_efg"] - as_["opp_efg"],
                    "opp_tov_diff": hs["opp_tov"] - as_["opp_tov"],
                    "opp_orb_diff": hs["opp_orb"] - as_["opp_orb"],
                    "opp_ftr_diff": hs["opp_ftr"] - as_["opp_ftr"],
                    "three_in_four_diff": (1.0 if hs["is_3in4"] else 0.0) - (1.0 if as_["is_3in4"] else 0.0),
                    "tank_diff": hs["tank_flag"] - as_["tank_flag"],
                    # Strictly PIT benchmark baselines
                    "elo_diff": elo_diff,
                    "elo_prob_home": elo_prob_home,
                    "raw_net_diff": raw_net_diff,
                    "net_rtg_prob_home": net_rtg_prob_home,
                }
            )

        # STEP 2: Ingest outcomes strictly AFTER all features for `cur_date` are emitted
        state.ingest_date_games(cur_date, day_rows)

    return pd.DataFrame(records)
