"""Strictly zero-leakage Point-in-Time (PIT) NBA Regular Season feature engine (v2).

Every feature emitted for a game on date `d` uses ONLY completed games and box
scores strictly before `d` (`game_date < d`), enforced structurally by a
chronological date-by-date state machine:
  1. Emit all pre-game features for games on date `d` from state `< d`.
  2. Ingest outcomes from date `d` into state only after Step 1 completes.

Upgraded for Regular Season v2 with:
  - Asymmetric Opponent-Skill-Aware Defensive 3P% Luck Regression
  - Dual-Horizon Ridge (slow hl=70d, cap=14, carry=0.38, prior playoffs + fast hl=7d)
  - Late-season tanking indicator (`gp >= 55 & raw_wp < 0.38`)
  - GP-gated early-season prior net rating (`exp(-min_gp / 10) * prior_net_diff`)
  - 6 upgraded Bayesian Joint-RAPM / PAR features from `ml/player_impact.py`
  - `export_latest_team_v2_snapshot(...)` for bit-for-bit live serving parity
"""

from __future__ import annotations

import math
from collections import deque
from datetime import date
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ml.features_pit_helpers import (
    CANONICAL_REGSEASON_FEATURES,
    DEFAULT_ARENAS_GEO_PATH,
    PITFeatureConfig,
    REPO_ROOT,
    _compute_rest_travel_adj_pts,
    _compute_travel_context,
    _parse_iso_date,
    _soft_cap_delta,
    haversine_miles,
    load_arenas_geo,
    rank1_od_update,
)
from ml.player_impact import (
    PlayerImpactConfig,
    compute_pit_player_impact,
    export_latest_team_par_features,
)

__all__ = [
    "CANONICAL_REGSEASON_FEATURES",
    "DEFAULT_ARENAS_GEO_PATH",
    "PITFeatureConfig",
    "REPO_ROOT",
    "_compute_rest_travel_adj_pts",
    "_compute_travel_context",
    "_parse_iso_date",
    "_soft_cap_delta",
    "build_regseason_pit_features",
    "export_latest_team_v2_snapshot",
    "haversine_miles",
    "load_arenas_geo",
]

_DEFAULT_LEAGUE_ORTG = 112.0
_DEFAULT_LEAGUE_PACE = 100.0
_DEFAULT_LEAGUE_3P = 0.355


class _ChronologicalTeamState:
    """Chronological state machine for Dual-Horizon 3P-Luck-Adjusted Ridge, Four Factors & Elo."""

    def __init__(self, team_slugs: List[str], cfg: PITFeatureConfig) -> None:
        self.cfg = cfg
        self.teams = sorted(team_slugs)
        self.n_teams = len(self.teams)
        self.idx = {t: i for i, t in enumerate(self.teams)}
        self.current_season: Optional[int] = None
        self.last_date: Optional[date] = None

        # Multi-RHS Ridge: col 0 = raw soft-capped, col 1 = opp-skill-aware 3P% luck regressed
        n = self.n_teams
        dim = 2 * n + 1
        self.n_rhs = 2
        self.A_s = np.zeros((dim, dim), dtype=np.float64)
        self.B_s = np.zeros((dim, self.n_rhs), dtype=np.float64)
        self.P_s = np.zeros((dim, self.n_rhs), dtype=np.float64)
        self.P_s[-1, :] = 2.6 if not cfg.use_3p_regressed_drtg else 2.0

        self.A_f = np.zeros((dim, dim), dtype=np.float64)
        self.B_f = np.zeros((dim, self.n_rhs), dtype=np.float64)

        self.A_pace = np.zeros((n, n), dtype=np.float64)
        self.b_pace = np.zeros(n, dtype=np.float64)
        self.prior_pace = np.zeros(n, dtype=np.float64)

        self.reg_s = np.eye(dim, dtype=np.float64) * cfg.ridge_alpha
        self.reg_s[-1, -1] = cfg.hca_ridge_alpha
        self.reg_f = np.eye(dim, dtype=np.float64) * cfg.ridge_alpha_fast
        self.reg_f[-1, -1] = cfg.hca_ridge_alpha
        self.reg_p = np.eye(n, dtype=np.float64) * cfg.pace_ridge_alpha

        # League baselines (exponentially decayed within season)
        self.lg_ortg_wsum = 0.0
        self.lg_poss_wsum = 0.0
        self.lg_pace_wsum = 0.0
        self.lg_pace_wt = 0.0
        self.lg_3m = 0.0
        self.lg_3a = 0.0
        self.prev_lg_ortg = _DEFAULT_LEAGUE_ORTG
        self.prev_lg_pace = _DEFAULT_LEAGUE_PACE
        self.prev_lg_3p = _DEFAULT_LEAGUE_3P

        # Per-team shooting skill accumulators (carried across seasons with decay)
        self.t_3m = np.zeros(n, dtype=np.float64)
        self.t_3a = np.zeros(n, dtype=np.float64)

        # Cached solved ratings strictly < cur_date
        self.off_s = np.zeros((n, self.n_rhs), dtype=np.float64)
        self.def_s = np.zeros((n, self.n_rhs), dtype=np.float64)
        self.off_f = np.zeros((n, self.n_rhs), dtype=np.float64)
        self.def_f = np.zeros((n, self.n_rhs), dtype=np.float64)
        self.pace_eff = np.zeros(n, dtype=np.float64)
        self.prior_net = np.zeros(n, dtype=np.float64)

        self.prior_win_pct: Dict[str, float] = {t: 0.5 for t in self.teams}
        self.prior_raw_net: Dict[str, float] = {t: 0.0 for t in self.teams}
        self._init_season_accumulators()

        # FiveThirtyEight Margin Elo (regular-season games, 0.75 season carryover)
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
                    "fgm", "fga", "fg3m", "fg3a", "fta", "orb", "drb", "tov",
                    "opp_fgm", "opp_fga", "opp_fg3m", "opp_fg3a", "opp_fta", "opp_orb", "opp_drb", "opp_tov",
                )
            }
            for t in self.teams
        }

    def _league_ortg(self) -> float:
        return self.lg_ortg_wsum / self.lg_poss_wsum if self.lg_poss_wsum >= 200.0 else self.prev_lg_ortg

    def _league_pace(self) -> float:
        return self.lg_pace_wsum / self.lg_pace_wt if self.lg_pace_wt >= 5.0 else self.prev_lg_pace

    def _league_3p(self) -> float:
        return self.lg_3m / self.lg_3a if self.lg_3a >= 500.0 else self.prev_lg_3p

    def _solve_ridge(self) -> None:
        """Solve slow & fast prior-centered MAP Ridge systems using only games < cur_date."""
        n = self.n_teams
        bs = np.linalg.solve(self.A_s + self.reg_s, self.B_s + self.reg_s @ self.P_s)
        self.off_s = bs[:n] - bs[:n].mean(axis=0, keepdims=True)
        self.def_s = bs[n : 2 * n] - bs[n : 2 * n].mean(axis=0, keepdims=True)

        p_fast = np.vstack([self.off_s, self.def_s, bs[-1:]])
        bf = np.linalg.solve(self.A_f + self.reg_f, self.B_f + self.reg_f @ p_fast)
        self.off_f = bf[:n] - bf[:n].mean(axis=0, keepdims=True)
        self.def_f = bf[n : 2 * n] - bf[n : 2 * n].mean(axis=0, keepdims=True)

        bp = np.linalg.solve(self.A_pace + self.reg_p, self.b_pace + self.reg_p @ self.prior_pace)
        self.pace_eff = bp - np.mean(bp)

    def _decay_to_date(self, cur_date: date) -> None:
        if self.last_date is None:
            return
        dt_days = (cur_date - self.last_date).days
        if dt_days <= 0:
            return
        gs = math.exp(-math.log(2.0) * float(dt_days) / self.cfg.decay_half_life_days)
        gf = math.exp(-math.log(2.0) * float(dt_days) / self.cfg.half_life_fast_days)
        self.A_s *= gs
        self.B_s *= gs
        self.A_f *= gf
        self.B_f *= gf
        self.A_pace *= gs
        self.b_pace *= gs
        self.lg_ortg_wsum *= gs
        self.lg_poss_wsum *= gs
        self.lg_pace_wsum *= gs
        self.lg_pace_wt *= gs
        self.lg_3m *= gs
        self.lg_3a *= gs

    def advance_to_date(self, season: int, cur_date: date) -> None:
        """Handle offseason carryover or within-season exponential decay before emitting `cur_date`."""
        if self.current_season is None:
            self.current_season = season
            self._solve_ridge()
            return

        if season > self.current_season:
            self._solve_ridge()
            self.prev_lg_ortg = self._league_ortg()
            self.prev_lg_pace = self._league_pace()
            self.prev_lg_3p = self._league_3p()

            n = self.n_teams
            self.P_s[:n] = self.cfg.prior_season_carry * self.off_s
            self.P_s[n : 2 * n] = self.cfg.prior_season_carry * self.def_s
            self.P_s[-1, :] = 2.6 if not self.cfg.use_3p_regressed_drtg else 2.0
            self.prior_pace = self.cfg.prior_pace_carry * self.pace_eff
            self.prior_net = (
                (self.off_s[:, 0] - self.def_s[:, 1]).copy()
                if self.cfg.use_3p_regressed_drtg
                else (self.off_s[:, 0] - self.def_s[:, 0]).copy()
            )

            sc = self.cfg.team_shoot_season_carry
            self.t_3m *= sc
            self.t_3a *= sc
            self.A_s.fill(0.0)
            self.B_s.fill(0.0)
            self.A_f.fill(0.0)
            self.B_f.fill(0.0)
            self.A_pace.fill(0.0)
            self.b_pace.fill(0.0)
            self.lg_ortg_wsum = self.lg_poss_wsum = 0.0
            self.lg_pace_wsum = self.lg_pace_wt = 0.0
            self.lg_3m = self.lg_3a = 0.0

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

        self._decay_to_date(cur_date)
        self._solve_ridge()

    def team_snapshot(self, team_id: str, cur_date: date) -> Dict[str, Any]:
        """Return strictly PIT (`< cur_date`) team ratings, luck deltas, Four Factors, rest & Elo."""
        i = self.idx[team_id]
        lg_ortg = self._league_ortg()
        lg_pace = self._league_pace()

        off_raw = float(self.off_s[i, 0])
        def_raw = float(self.def_s[i, 0])
        def_3opp = float(self.def_s[i, 1])
        def_3luck_slow = def_raw - def_3opp

        adj_ortg = lg_ortg + off_raw
        adj_drtg_raw = lg_ortg + def_raw
        adj_drtg_3opp = lg_ortg + def_3opp
        adj_drtg = adj_drtg_3opp if self.cfg.use_3p_regressed_drtg else adj_drtg_raw
        adj_net = adj_ortg - adj_drtg

        fast_ortg_d = float(self.off_f[i, 0]) - off_raw
        fast_drtg_3opp_d = float(self.def_f[i, 1]) - def_3opp
        fast_def_3luck_d = (float(self.def_f[i, 0]) - float(self.def_f[i, 1])) - def_3luck_slow
        fast_net = float(self.off_f[i, 0] - self.def_f[i, 1]) if self.cfg.use_3p_regressed_drtg else float(self.off_f[i, 0] - self.def_f[i, 0])
        fast_net_delta = fast_net - adj_net

        pace = lg_pace + float(self.pace_eff[i])
        w, l = self.wins[team_id], self.losses[team_id]
        gp = w + l
        pw = self.cfg.prior_win_pct_weight
        win_pct = (float(w) + pw * self.prior_win_pct[team_id]) / (float(gp) + pw)
        raw_win_pct = float(w) / float(gp) if gp > 0 else 0.5

        rec = self.recent_nets[team_id]
        if len(rec) >= 5:
            last10_net = float(sum(rec) / len(rec))
        elif len(rec) > 0:
            wt = len(rec) / 5.0
            last10_net = wt * float(sum(rec) / len(rec)) + (1.0 - wt) * adj_net
        else:
            last10_net = adj_net

        poss_tot = self.raw_poss[team_id]
        if gp > 0 and poss_tot > 0.0:
            raw_net_cur = 100.0 * (self.raw_pts[team_id] - self.raw_opp_pts[team_id]) / poss_tot
            raw_net = (gp * raw_net_cur + self.cfg.raw_net_prior_games * self.prior_raw_net[team_id]) / (
                gp + self.cfg.raw_net_prior_games
            )
        else:
            raw_net = self.prior_raw_net[team_id]

        prev_d = self.last_game_date[team_id]
        rest_days = 3 if prev_d is None else max(0, min(7, (cur_date - prev_d).days - 1))
        is_b2b = rest_days == 0
        is_3in4 = sum(1 for d0 in self.recent_game_dates[team_id] if 1 <= (cur_date - d0).days <= 3) >= 2

        f = self.ff[team_id]
        fga, ofga = f["fga"], f["opp_fga"]
        efg = (f["fgm"] + 0.5 * f["fg3m"] + 250.0 * 0.535) / (fga + 250.0)
        tov = (f["tov"] + 300.0 * 0.135) / (poss_tot + 300.0)
        orb = (f["orb"] + 150.0 * 0.245) / (f["orb"] + f["opp_drb"] + 150.0)
        ftr = (f["fta"] + 250.0 * 0.245) / (fga + 250.0)
        opp_efg = (f["opp_fgm"] + 0.5 * f["opp_fg3m"] + 250.0 * 0.535) / (ofga + 250.0)
        opp_tov = (f["opp_tov"] + 300.0 * 0.135) / (poss_tot + 300.0)
        opp_orb = (f["opp_orb"] + 150.0 * 0.245) / (f["opp_orb"] + f["drb"] + 150.0)
        opp_ftr = (f["opp_fta"] + 250.0 * 0.245) / (ofga + 250.0)
        pre_3p_pct = (f["fg3m"] + 300.0 * 0.365) / (f["fg3a"] + 300.0)

        tank_flag = 1.0 if (gp >= self.cfg.tank_min_gp and raw_win_pct < self.cfg.tank_max_wp) else 0.0

        return {
            "gp": gp,
            "wins": w,
            "losses": l,
            "adj_ortg": adj_ortg,
            "adj_drtg": adj_drtg,
            "adj_drtg_raw": adj_drtg_raw,
            "adj_net": adj_net,
            "def_3opp_luck_slow": def_3luck_slow,
            "fast_net": fast_net,
            "fast_net_delta": fast_net_delta,
            "fast_ortg_delta": fast_ortg_d,
            "fast_drtg_3opp_delta": fast_drtg_3opp_d,
            "fast_def_3luck_delta": fast_def_3luck_d,
            "pace": pace,
            "last10_net": last10_net,
            "prior_net": float(self.prior_net[i]),
            "win_pct": win_pct,
            "prior_win_pct": self.prior_win_pct[team_id],
            "raw_net": raw_net,
            "rest_days": rest_days,
            "is_b2b": is_b2b,
            "is_3in4": is_3in4,
            "last_venue": self.last_game_venue[team_id],
            "elo": self.elo[team_id],
            "efg": efg, "tov": tov, "orb": orb, "ftr": ftr,
            "opp_efg": opp_efg, "opp_tov": opp_tov, "opp_orb": opp_orb, "opp_ftr": opp_ftr,
            "pre_3p_pct": pre_3p_pct,
            "tank_flag": tank_flag,
        }

    def ingest_date_games(self, cur_date: date, day_rows: List[Any]) -> None:
        """Ingest all games played on `cur_date` strictly AFTER emitting features."""
        n = self.n_teams
        lg_ortg = self._league_ortg()
        lg_pace = self._league_pace()
        lg_3p = self._league_3p()
        cap = self.cfg.margin_soft_cap
        att_prior = self.cfg.team_3p_prior_att

        for row in day_rows:
            h_team, a_team = str(row.home_team), str(row.away_team)
            hi, ai = self.idx[h_team], self.idx[a_team]
            is_neutral = bool(row.is_neutral)
            hca_sign = 0.0 if is_neutral else 1.0

            poss = float(np.clip(0.5 * (float(row.home_poss_est) + float(row.away_poss_est)), 65.0, 145.0))
            h_pts, a_pts = float(row.home_score), float(row.away_score)
            margin = h_pts - a_pts
            h_win = 1 if margin > 0 else 0
            wt = poss / 100.0

            def _ortgs(p1: float, p2: float) -> Tuple[float, float]:
                sh = 0.5 * (_soft_cap_delta(p1 - p2, cap) - (p1 - p2))
                return 100.0 * (p1 + sh) / poss, 100.0 * (p2 - sh) / poss

            o0_h, o0_a = _ortgs(h_pts, a_pts)
            h3m, h3a = float(row.home_fg3m), float(row.home_fg3a)
            a3m, a3a = float(row.away_fg3m), float(row.away_fg3a)
            e3_h = (self.t_3m[hi] + att_prior * lg_3p) / (self.t_3a[hi] + att_prior)
            e3_a = (self.t_3m[ai] + att_prior * lg_3p) / (self.t_3a[ai] + att_prior)
            o1_h, o1_a = _ortgs(h_pts - 3.0 * (h3m - h3a * e3_h), a_pts - 3.0 * (a3m - a3a * e3_a))

            yh = np.array([o0_h - lg_ortg, o1_h - lg_ortg], dtype=np.float64)
            ya = np.array([o0_a - lg_ortg, o1_a - lg_ortg], dtype=np.float64)
            rank1_od_update(self.A_s, self.B_s, hi, ai, n, hca_sign, wt, yh, ya)
            rank1_od_update(self.A_f, self.B_f, hi, ai, n, hca_sign, wt, yh, ya)

            y_p = poss - lg_pace
            self.A_pace[hi, hi] += 0.25
            self.A_pace[ai, ai] += 0.25
            self.A_pace[hi, ai] += 0.25
            self.A_pace[ai, hi] += 0.25
            self.b_pace[hi] += 0.5 * y_p
            self.b_pace[ai] += 0.5 * y_p

            self.lg_ortg_wsum += h_pts + a_pts
            self.lg_poss_wsum += 2.0 * poss / 100.0
            self.lg_pace_wsum += poss
            self.lg_pace_wt += 1.0
            self.lg_3m += h3m + a3m
            self.lg_3a += h3a + a3a
            self.t_3m[hi] += h3m
            self.t_3a[hi] += h3a
            self.t_3m[ai] += a3m
            self.t_3a[ai] += a3a

            if int(row.season_type) != 2:
                continue

            net_h = 100.0 * margin / poss
            if h_win:
                self.wins[h_team] += 1
                self.losses[a_team] += 1
            else:
                self.losses[h_team] += 1
                self.wins[a_team] += 1

            self.recent_nets[h_team].append(net_h)
            self.recent_nets[a_team].append(-net_h)
            self.last_game_date[h_team] = self.last_game_date[a_team] = cur_date
            self.recent_game_dates[h_team].append(cur_date)
            self.recent_game_dates[a_team].append(cur_date)
            venue_id = None if is_neutral else h_team
            self.last_game_venue[h_team] = self.last_game_venue[a_team] = venue_id

            self.raw_pts[h_team] += h_pts
            self.raw_opp_pts[h_team] += a_pts
            self.raw_poss[h_team] += poss
            self.raw_pts[a_team] += a_pts
            self.raw_opp_pts[a_team] += h_pts
            self.raw_poss[a_team] += poss

            for side, opp, t_slug in (("home", "away", h_team), ("away", "home", a_team)):
                fd = self.ff[t_slug]
                for stat in ("fgm", "fga", "fg3m", "fg3a", "fta", "orb", "drb", "tov"):
                    fd[stat] += float(getattr(row, f"{side}_{stat}"))
                    fd[f"opp_{stat}"] += float(getattr(row, f"{opp}_{stat}"))

            elo_h, elo_a = self.elo[h_team], self.elo[a_team]
            elo_diff_h = (elo_h + (0.0 if is_neutral else self.cfg.elo_hca)) - elo_a
            p_elo_h = 1.0 / (1.0 + 10.0 ** (-elo_diff_h / 400.0))
            elo_diff_w = elo_diff_h if h_win else -elo_diff_h
            mov_mult = ((abs(margin) + 3.0) ** 0.8) / (7.5 + 0.006 * elo_diff_w)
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
    pi_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build strictly PIT (`game_date < d`) NBA Regular Season feature matrix (v2)."""
    cfg = config or PITFeatureConfig()
    geo_map = geo if geo is not None else load_arenas_geo()

    st_keep = [2, 3] if cfg.include_prior_playoffs else [2]
    ordered = (
        games_df[games_df["season_type"].isin(st_keep)]
        .sort_values(["game_date", "game_id"])
        .reset_index(drop=True)
    )
    if ordered.empty:
        return pd.DataFrame()

    if pi_df is None:
        pi_df = compute_pit_player_impact(
            games_df,
            player_box_df,
            config=player_config,
            target_season_type=2,
        )
    pi_lookup = pi_df.set_index("game_id").to_dict(orient="index") if not pi_df.empty else {}

    team_slugs = sorted(
        set(ordered["home_team"].astype(str).unique())
        | set(ordered["away_team"].astype(str).unique())
        | set(geo_map.keys())
    )
    state = _ChronologicalTeamState(team_slugs, cfg)
    records: List[Dict[str, Any]] = []

    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str = str(game_date)
        cur_date = _parse_iso_date(date_str)
        day_rows = list(grp.itertuples(index=False))
        max_season = max(int(r.season) for r in day_rows)
        state.advance_to_date(max_season, cur_date)

        # STEP 1: Emit pre-game PIT features strictly for season_type == 2 (< cur_date)
        for row in day_rows:
            if int(row.season_type) != 2:
                continue
            gid, s = str(row.game_id), int(row.season)
            h_team, a_team = str(row.home_team), str(row.away_team)
            is_neutral = bool(row.is_neutral)

            hs = state.team_snapshot(h_team, cur_date)
            as_ = state.team_snapshot(a_team, cur_date)

            rest_diff = float(max(-3, min(3, hs["rest_days"] - as_["rest_days"])))
            h_b2b, a_b2b = bool(hs["is_b2b"]), bool(as_["is_b2b"])
            b2b_diff = (1.0 if h_b2b else 0.0) - (1.0 if a_b2b else 0.0)

            if is_neutral:
                travel_miles, tz_delta, altitude_shock = 0.0, 0.0, 0.0
            else:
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
            min_gp = min(int(hs["gp"]), int(as_["gp"]))
            prior_net_diff = float(hs["prior_net"] - as_["prior_net"])
            early_prior_net_diff = math.exp(-float(min_gp) / cfg.early_prior_decay_gp) * prior_net_diff

            elo_diff = hs["elo"] - as_["elo"]
            elo_eff = elo_diff + (0.0 if is_neutral else cfg.elo_hca)
            elo_prob_home = 1.0 / (1.0 + 10.0 ** (-elo_eff / 400.0))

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
                    # Core dual-horizon Ridge + asymmetric defensive 3P% luck regression
                    "adj_net_diff": hs["adj_net"] - as_["adj_net"],
                    "adj_ortg_diff": hs["adj_ortg"] - as_["adj_ortg"],
                    "adj_drtg_diff": hs["adj_drtg"] - as_["adj_drtg"],
                    "adj_drtg_raw_diff": hs["adj_drtg_raw"] - as_["adj_drtg_raw"],
                    "def_3opp_luck_slow": hs["def_3opp_luck_slow"] - as_["def_3opp_luck_slow"],
                    "fast_net_diff": hs["fast_net"] - as_["fast_net"],
                    "fast_net_delta_diff": hs["fast_net_delta"] - as_["fast_net_delta"],
                    "fast_ortg_delta": hs["fast_ortg_delta"] - as_["fast_ortg_delta"],
                    "fast_drtg_3opp_delta": hs["fast_drtg_3opp_delta"] - as_["fast_drtg_3opp_delta"],
                    "fast_def_3luck_delta": hs["fast_def_3luck_delta"] - as_["fast_def_3luck_delta"],
                    "pace_diff": hs["pace"] - as_["pace"],
                    "last10_net_diff": hs["last10_net"] - as_["last10_net"],
                    # Upgraded Bayesian Joint-RAPM / PAR features
                    "active_par_diff": float(pi.get("active_par_diff", 0.0)),
                    "injury_adj_pts": float(pi.get("injury_adj_pts", 0.0)),
                    "roster_par_net_diff": float(pi.get("roster_par_net_diff", 0.0)),
                    "lineup_med_diff": float(pi.get("lineup_med_diff", 0.0)),
                    "lineup_upgrade_diff": float(pi.get("lineup_upgrade_diff", 0.0)),
                    "top3_par_diff": float(pi.get("top3_par_diff", 0.0)),
                    "top2_par_diff": float(pi.get("top2_par_diff", 0.0)),
                    "best_par_diff": float(pi.get("best_par_diff", 0.0)),
                    # Schedule, record, travel, tanking & GP-gated early prior
                    "win_pct_diff": hs["win_pct"] - as_["win_pct"],
                    "rest_diff": rest_diff,
                    "b2b_diff": b2b_diff,
                    "home_b2b": 1.0 if h_b2b else 0.0,
                    "away_b2b": 1.0 if a_b2b else 0.0,
                    "rest_travel_adj_pts": rest_travel_adj_pts,
                    "travel_miles": travel_miles,
                    "tz_delta": tz_delta,
                    "altitude_shock": altitude_shock,
                    "tank_diff": hs["tank_flag"] - as_["tank_flag"],
                    "prior_net_diff": prior_net_diff,
                    "early_prior_net_diff": early_prior_net_diff,
                    "is_home": 0.0 if is_neutral else 1.0,
                    # Diagnostics & metadata
                    "home_gp": hs["gp"],
                    "away_gp": as_["gp"],
                    "min_gp": min_gp,
                    "season_progress": min(1.0, float(hs["gp"] + as_["gp"]) / 164.0),
                    "home_adj_net": hs["adj_net"],
                    "away_adj_net": as_["adj_net"],
                    "home_active_par": float(pi.get("home_active_par", 0.0)),
                    "away_active_par": float(pi.get("away_active_par", 0.0)),
                    "home_missing_par": float(pi.get("home_missing_par", 0.0)),
                    "away_missing_par": float(pi.get("away_missing_par", 0.0)),
                    "efg_diff": hs["efg"] - as_["efg"],
                    "tov_diff": hs["tov"] - as_["tov"],
                    "orb_diff": hs["orb"] - as_["orb"],
                    "ftr_diff": hs["ftr"] - as_["ftr"],
                    "opp_efg_diff": hs["opp_efg"] - as_["opp_efg"],
                    "opp_tov_diff": hs["opp_tov"] - as_["opp_tov"],
                    "opp_orb_diff": hs["opp_orb"] - as_["opp_orb"],
                    "opp_ftr_diff": hs["opp_ftr"] - as_["opp_ftr"],
                    "three_in_four_diff": (1.0 if hs["is_3in4"] else 0.0) - (1.0 if as_["is_3in4"] else 0.0),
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


def export_latest_team_v2_snapshot(
    games_df: pd.DataFrame,
    player_box_df: pd.DataFrame,
    season: int,
    *,
    as_of_date: Optional[str] = None,
    injuries_by_team: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    geo: Optional[Dict[str, Dict[str, Any]]] = None,
    config: Optional[PITFeatureConfig] = None,
    player_config: Optional[PlayerImpactConfig] = None,
) -> Dict[str, Dict[str, Any]]:
    """Export exact live per-team v2 scalar snapshot so live serving matches training bit-for-bit."""
    cfg = config or PITFeatureConfig()
    geo_map = geo if geo is not None else load_arenas_geo()

    if as_of_date is not None:
        g_sub = games_df[games_df["game_date"].astype(str) < str(as_of_date)].copy()
        p_sub = player_box_df[player_box_df["game_date"].astype(str) < str(as_of_date)].copy()
    else:
        g_sub, p_sub = games_df, player_box_df

    st_keep = [2, 3] if cfg.include_prior_playoffs else [2]
    ordered = (
        g_sub[g_sub["season_type"].isin(st_keep)]
        .sort_values(["game_date", "game_id"])
        .reset_index(drop=True)
    )
    team_slugs = sorted(
        set(ordered["home_team"].astype(str).unique())
        | set(ordered["away_team"].astype(str).unique())
        | set(geo_map.keys())
    )
    state = _ChronologicalTeamState(team_slugs, cfg)
    last_d: Optional[date] = None
    for game_date, grp in ordered.groupby("game_date", sort=True):
        cur_d = _parse_iso_date(str(game_date))
        day_rows = list(grp.itertuples(index=False))
        state.advance_to_date(max(int(r.season) for r in day_rows), cur_d)
        state.ingest_date_games(cur_d, day_rows)
        last_d = cur_d

    target_d = _parse_iso_date(as_of_date) if as_of_date is not None else (last_d or date.today())
    state.advance_to_date(season, target_d)

    par_map = export_latest_team_par_features(
        games_df,
        player_box_df,
        season,
        config=player_config,
        as_of_date=as_of_date,
        injuries_by_team=injuries_by_team,
    )

    out: Dict[str, Dict[str, Any]] = {}
    for tid in team_slugs:
        ts = state.team_snapshot(tid, target_d)
        ps = par_map.get(tid, {})
        roster = ps.get("roster", [])
        top8 = [p for p in roster if int(p.get("gp", 0)) >= 3][:8]
        if top8:
            top8_bpm_sum = sum(
                float(p["bpm_pit"]) * min(40.0, max(12.0, float(p["mpg"]))) / 48.0 for p in top8
            )
            playoff_top8_net = 0.65 * ts["adj_net"] + 0.35 * (top8_bpm_sum * 2.2)
        else:
            playoff_top8_net = ts["adj_net"] * 0.92

        out[tid] = {
            "adj_ortg": round(ts["adj_ortg"], 4),
            "adj_drtg": round(ts["adj_drtg"], 4),
            "adj_net": round(ts["adj_net"], 4),
            "adj_drtg_raw": round(ts["adj_drtg_raw"], 4),
            "def_3opp_luck_slow": round(ts["def_3opp_luck_slow"], 4),
            "fast_net": round(ts["fast_net"], 4),
            "fast_net_delta": round(ts["fast_net_delta"], 4),
            "fast_ortg_delta": round(ts["fast_ortg_delta"], 4),
            "fast_drtg_3opp_delta": round(ts["fast_drtg_3opp_delta"], 4),
            "fast_def_3luck_delta": round(ts["fast_def_3luck_delta"], 4),
            "pace": round(ts["pace"], 4),
            "last10_net": round(ts["last10_net"], 4),
            "prior_net": round(ts["prior_net"], 4),
            "roster_par_net": float(ps.get("roster_par_net", 0.0)),
            "lineup_med_net": float(ps.get("lineup_med_net", 0.0)),
            "lineup_fast_net": float(ps.get("lineup_fast_net", 0.0)),
            "lineup_slow_net": float(ps.get("lineup_slow_net", 0.0)),
            "lineup_upgrade": float(ps.get("lineup_upgrade", 0.0)),
            "active_par": float(ps.get("active_par", 0.0)),
            "missing_par": float(ps.get("missing_par", 0.0)),
            "top3_par": float(ps.get("top3_par", 0.0)),
            "top2_par": float(ps.get("top2_par", 0.0)),
            "best_par": float(ps.get("best_par", 0.0)),
            "playoff_top8_net": round(playoff_top8_net, 4),
            "tank_flag": float(ts["tank_flag"]),
            "gp": int(ts["gp"]),
            "wins": int(ts["wins"]),
            "losses": int(ts["losses"]),
            "win_pct": round(ts["win_pct"], 6),
            "prior_win_pct": round(ts["prior_win_pct"], 6),
            "pre_3p_pct": round(ts["pre_3p_pct"], 4),
            "roster": roster,
        }
    return out
