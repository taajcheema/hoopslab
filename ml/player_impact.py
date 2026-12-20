"""Strictly point-in-time (PIT) NBA Player Impact (BPM & PAR) engine.

Processes canonical box scores chronologically by date so every feature for a
game on date `d` uses ONLY games strictly before `d` (`game_date < d`).

Produces `active_par_diff` and `injury_adj_pts` aligned in definition and scale
with `api/shared/inference_service.py` and `data/local_team_stats.json`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Exact box-score weights aligned with pipelines/collect_daily.py (Myers-style BPM)
_W_PTS = 0.86
_W_ORB = 0.72
_W_DRB = 0.30
_W_AST = 0.65
_W_STL = 1.35
_W_BLK = 0.90
_W_FG3M = 0.30
_W_FGA = -0.72
_W_FTA = -0.34
_W_TOV = -1.15
_W_PF = -0.25
_W_PM = 0.14

_DEFAULT_LEAGUE_RAW36 = 13.5
_DEFAULT_PACE = 100.0


@dataclass(frozen=True)
class PlayerImpactConfig:
    """Hyperparameters for strictly PIT Ridge-shrunk BPM and PAR."""

    prior_season_decay: float = 0.45
    prior_max_eff_min: float = 1100.0
    within_season_decay: float = 0.992
    bpm_shrink_min: float = 240.0
    pm_shrink_min: float = 720.0
    bpm_scale: float = 0.72
    bpm_prior: float = -1.5
    replacement_bpm: float = -2.0
    bpm_clip_low: float = -6.5
    bpm_clip_high: float = 11.5
    injury_dampen: float = 0.85
    max_roster_size: int = 15
    min_rotation_gp: int = 3
    min_rotation_mpg: float = 10.0
    max_injury_missed_games: int = 28


@dataclass
class _PlayerState:
    player_id: str
    name: str
    position: str
    team_id: str
    last_season: int
    # Decayed cumulative career/prior + current stats (for Ridge-shrunk BPM)
    eff_min: float = 0.0
    eff_box_total: float = 0.0
    eff_pm_total: float = 0.0
    eff_rel_pm_total: float = 0.0
    # Prior-season snapshot for smooth early-season minutes/PAR carryover
    prior_mpg: float = 0.0
    prior_gp: int = 0
    prior_team: str = ""
    # Current-season stats on current team
    season_gp: int = 0
    season_min: float = 0.0
    last_team_game_seq: int = -1
    last_played_date: str = ""


def _absence_probability(missed_streak: int, max_window: int) -> float:
    """Strictly PIT probability a rotation player misses today given missed consecutive games."""
    if missed_streak <= 0:
        return 0.0
    if missed_streak == 1:
        return 0.45
    if missed_streak == 2:
        return 0.72
    if missed_streak <= 6:
        return 0.88
    if missed_streak <= max_window:
        return 0.92
    # Very long absence (>28 team games): still excluded from active_par,
    # but already absorbed into team ratings so missing_par fades out.
    return 0.95


def _player_bpm_pit(
    ps: _PlayerState,
    league_raw36: float,
    cfg: PlayerImpactConfig,
) -> float:
    """Compute Ridge-shrunk PIT Box Plus-Minus for one player."""
    if ps.eff_min <= 1e-6:
        return cfg.bpm_prior

    box_per36 = (36.0 * ps.eff_box_total) / ps.eff_min
    pm_per36 = (36.0 * ps.eff_pm_total) / ps.eff_min
    rel_pm_per36 = (36.0 * ps.eff_rel_pm_total) / ps.eff_min

    # Extra Ridge shrinkage on high-variance +/- terms
    pm_shrink = ps.eff_min / (ps.eff_min + cfg.pm_shrink_min)
    raw36 = box_per36 + _W_PM * (0.65 * pm_per36 + 0.35 * rel_pm_per36) * pm_shrink

    centered = (raw36 - league_raw36) * cfg.bpm_scale
    shrink = ps.eff_min / (ps.eff_min + cfg.bpm_shrink_min)
    bpm = centered * shrink + cfg.bpm_prior * (1.0 - shrink)
    return float(max(cfg.bpm_clip_low, min(cfg.bpm_clip_high, bpm)))


def _team_pit_par_snapshot(
    team_id: str,
    season: int,
    team_game_seq: int,
    team_pace: float,
    team_players: List[_PlayerState],
    league_raw36: float,
    cfg: PlayerImpactConfig,
) -> Tuple[float, float, float, float]:
    """Return (active_par, missing_par, top8_par, star_out_par) strictly from state < date."""
    if not team_players:
        return 0.0, 0.0, 0.0, 0.0

    candidates: List[Tuple[float, float, float, float, bool]] = []
    # (full_par, active_par_i, recent_missing_par_i, expected_mpg, is_star_out)

    for ps in team_players:
        bpm = _player_bpm_pit(ps, league_raw36, cfg)
        par_per_min = max(0.0, bpm - cfg.replacement_bpm) * (team_pace / 100.0) / 48.0

        if ps.last_season == season and ps.season_gp > 0:
            # Blend current-season mpg with prior mpg early in season
            w_prior = max(0.0, 4.0 - float(ps.season_gp)) * 0.5
            if ps.prior_gp >= 10 and ps.prior_mpg > 0.0 and w_prior > 0.0:
                exp_mpg = (ps.season_min + w_prior * ps.prior_mpg) / (ps.season_gp + w_prior)
            else:
                exp_mpg = ps.season_min / max(1, ps.season_gp)

            full_par = par_per_min * exp_mpg
            missed = max(0, team_game_seq - ps.last_team_game_seq)
            p_abs = _absence_probability(missed, cfg.max_injury_missed_games)
            active_i = full_par * (1.0 - p_abs)

            # Count toward missing_par only for established current-season rotation players
            # within active injury window (so long-term season-enders fade as team ratings absorb)
            if (
                missed >= 1
                and missed <= cfg.max_injury_missed_games
                and ps.season_gp >= cfg.min_rotation_gp
                and exp_mpg >= cfg.min_rotation_mpg
            ):
                # Mild decay after 15 missed games as team's AdjNet absorbs the absence
                recency_wt = 1.0 if missed <= 12 else max(0.25, 1.0 - 0.05 * (missed - 12))
                miss_i = full_par * p_abs * recency_wt
                star_out = full_par >= 1.5 and missed >= 1
            else:
                miss_i = 0.0
                star_out = False

            candidates.append((full_par, active_i, miss_i, exp_mpg, star_out))
        elif team_game_seq < 5 and ps.prior_team == team_id and ps.prior_gp >= 10:
            # Early-season carryover from prior season before current-season roster stabilizes
            carry_wt = max(0.0, 1.0 - 0.20 * float(team_game_seq))
            exp_mpg = ps.prior_mpg
            full_par = par_per_min * exp_mpg * carry_wt
            candidates.append((full_par, full_par, 0.0, exp_mpg, False))

    if not candidates:
        return 0.0, 0.0, 0.0, 0.0

    # Keep top-15 rotation players by full PAR then expected MPG (matching collect_daily.py)
    candidates.sort(key=lambda x: (x[0], x[3]), reverse=True)
    top15 = candidates[: cfg.max_roster_size]

    active_par = float(sum(c[1] for c in top15))
    missing_par = float(sum(c[2] for c in top15))
    top8_par = float(sum(c[1] for c in top15[:8]))
    star_out_par = float(sum(c[2] for c in top15 if c[4]))
    return active_par, missing_par, top8_par, star_out_par


class _PITPlayerImpactEngine:
    """Chronological state machine updating player BPM/PAR strictly after each date."""

    def __init__(self, config: Optional[PlayerImpactConfig] = None) -> None:
        self.cfg = config or PlayerImpactConfig()
        self.players: Dict[str, _PlayerState] = {}
        self.team_rosters: Dict[str, set[str]] = {}
        self.team_game_seq: Dict[Tuple[int, str], int] = {}
        self.team_pace_sum: Dict[Tuple[int, str], float] = {}
        self.team_pace_cnt: Dict[Tuple[int, str], int] = {}
        self.league_raw_wsum: float = 0.0
        self.league_min_wsum: float = 0.0
        self.current_season: Optional[int] = None

    def _league_raw36(self) -> float:
        if self.league_min_wsum < 500.0:
            return _DEFAULT_LEAGUE_RAW36
        return self.league_raw_wsum / self.league_min_wsum

    def _team_pace(self, season: int, team_id: str) -> float:
        cnt = self.team_pace_cnt.get((season, team_id), 0)
        if cnt <= 0:
            prev_cnt = self.team_pace_cnt.get((season - 1, team_id), 0)
            if prev_cnt > 0:
                return self.team_pace_sum[(season - 1, team_id)] / prev_cnt
            return _DEFAULT_PACE
        return self.team_pace_sum[(season, team_id)] / cnt

    def _transition_season(self, new_season: int) -> None:
        """Apply offseason decay strictly when moving to a later season."""
        if self.current_season is None:
            self.current_season = new_season
            return
        if new_season <= self.current_season:
            return

        cfg = self.cfg
        # Decay league baseline so era scoring shifts adapt quickly
        self.league_raw_wsum *= 0.25
        self.league_min_wsum *= 0.25

        for ps in self.players.values():
            if ps.last_season == self.current_season and ps.season_gp > 0:
                ps.prior_mpg = ps.season_min / max(1, ps.season_gp)
                ps.prior_gp = ps.season_gp
                ps.prior_team = ps.team_id
            elif ps.last_season < self.current_season:
                ps.prior_gp = int(ps.prior_gp * 0.5)

            if ps.eff_min > 0.0:
                decayed_min = min(ps.eff_min * cfg.prior_season_decay, cfg.prior_max_eff_min)
                scale = decayed_min / ps.eff_min
                ps.eff_min = decayed_min
                ps.eff_box_total *= scale
                ps.eff_pm_total *= scale
                ps.eff_rel_pm_total *= scale

            ps.season_gp = 0
            ps.season_min = 0.0
            ps.last_team_game_seq = -1

        self.current_season = new_season

    def snapshot_team(self, season: int, team_id: str) -> Tuple[float, float, float, float]:
        """Compute strictly PIT (active_par, missing_par, top8_par, star_out_par) before today."""
        pids = self.team_rosters.get(team_id)
        if not pids:
            return 0.0, 0.0, 0.0, 0.0
        team_ps = [self.players[pid] for pid in pids if pid in self.players]
        seq = self.team_game_seq.get((season, team_id), 0)
        pace = self._team_pace(season, team_id)
        return _team_pit_par_snapshot(
            team_id=team_id,
            season=season,
            team_game_seq=seq,
            team_pace=pace,
            team_players=team_ps,
            league_raw36=self._league_raw36(),
            cfg=self.cfg,
        )

    def ingest_date_games(
        self,
        season: int,
        game_date: str,
        day_games: List[Tuple[str, str, str, float, float]],
        day_pbox: List[Tuple[str, str, str, str, str, float, float, float, float]],
    ) -> None:
        """Ingest completed games and active player box rows AFTER emitting features for `game_date`.

        day_games entries: (game_id, home_team, away_team, poss_avg, margin_home)
        day_pbox entries: (game_id, team_id, player_id, player_name, position,
                           minutes, box_raw_total, plus_minus, rel_plus_minus)
        """
        # Track team game sequence and pace for games played on `game_date`
        for _gid, h_team, a_team, poss_avg, _margin in day_games:
            for tid in (h_team, a_team):
                key = (season, tid)
                self.team_game_seq[key] = self.team_game_seq.get(key, 0) + 1
                self.team_pace_sum[key] = self.team_pace_sum.get(key, 0.0) + poss_avg
                self.team_pace_cnt[key] = self.team_pace_cnt.get(key, 0) + 1

        cfg = self.cfg
        decay = cfg.within_season_decay
        for _gid, tid, pid, pname, pos, mins, box_tot, pm, rel_pm in day_pbox:
            if mins <= 0.0:
                continue

            ps = self.players.get(pid)
            if ps is None:
                ps = _PlayerState(
                    player_id=pid,
                    name=pname,
                    position=pos,
                    team_id=tid,
                    last_season=season,
                )
                self.players[pid] = ps
                self.team_rosters.setdefault(tid, set()).add(pid)
            else:
                if ps.team_id != tid:
                    old_set = self.team_rosters.get(ps.team_id)
                    if old_set is not None:
                        old_set.discard(pid)
                    ps.team_id = tid
                    self.team_rosters.setdefault(tid, set()).add(pid)
                    # Reset current-season team stats on trade
                    if ps.last_season == season:
                        ps.season_gp = 0
                        ps.season_min = 0.0
                ps.name = pname or ps.name
                ps.position = pos or ps.position
                ps.last_season = season

            # Apply mild within-season exponential decay so recent form weighs slightly more
            ps.eff_min = ps.eff_min * decay + mins
            ps.eff_box_total = ps.eff_box_total * decay + box_tot
            ps.eff_pm_total = ps.eff_pm_total * decay + pm
            ps.eff_rel_pm_total = ps.eff_rel_pm_total * decay + rel_pm

            ps.season_gp += 1
            ps.season_min += mins
            ps.last_team_game_seq = self.team_game_seq.get((season, tid), ps.season_gp)
            ps.last_played_date = game_date

            # Update strictly PIT league minute-weighted raw36 baseline
            raw_total = box_tot + _W_PM * pm
            self.league_raw_wsum += 36.0 * raw_total
            self.league_min_wsum += mins


def _prepare_pbox_by_date(
    games_df: pd.DataFrame,
    player_box_df: pd.DataFrame,
) -> Dict[str, List[Tuple[str, str, str, str, str, float, float, float, float]]]:
    """Pre-compute per-game scalar box totals and group active rows strictly by game_date."""
    if player_box_df.empty:
        return {}

    # Build team margin per game for team-relative plus-minus
    margin_lookup: Dict[Tuple[str, str], float] = {}
    for row in games_df[["game_id", "home_team", "away_team", "margin_home"]].itertuples(index=False):
        gid = str(row.game_id)
        m = float(row.margin_home)
        margin_lookup[(gid, str(row.home_team))] = m
        margin_lookup[(gid, str(row.away_team))] = -m

    mask = (~player_box_df["did_not_play"].astype(bool)) & (player_box_df["minutes"].astype(float) > 0.0)
    act = player_box_df.loc[mask].copy()
    if act.empty:
        return {}

    mins = act["minutes"].to_numpy(dtype=np.float64)
    box_tot = (
        _W_PTS * act["pts"].to_numpy(dtype=np.float64)
        + _W_ORB * act["orb"].to_numpy(dtype=np.float64)
        + _W_DRB * act["drb"].to_numpy(dtype=np.float64)
        + _W_AST * act["ast"].to_numpy(dtype=np.float64)
        + _W_STL * act["stl"].to_numpy(dtype=np.float64)
        + _W_BLK * act["blk"].to_numpy(dtype=np.float64)
        + _W_FG3M * act["fg3m"].to_numpy(dtype=np.float64)
        + _W_FGA * act["fga"].to_numpy(dtype=np.float64)
        + _W_FTA * act["fta"].to_numpy(dtype=np.float64)
        + _W_TOV * act["tov"].to_numpy(dtype=np.float64)
        + _W_PF * act["pf"].to_numpy(dtype=np.float64)
    )
    pm = act["plus_minus"].to_numpy(dtype=np.float64)

    dates = act["game_date"].astype(str).tolist()
    gids = act["game_id"].astype(str).tolist()
    tids = act["team_id"].astype(str).tolist()
    pids = act["player_id"].astype(str).tolist()
    pnames = act["player_name"].astype(str).tolist()
    poses = act["position"].astype(str).tolist()

    by_date: Dict[str, List[Tuple[str, str, str, str, str, float, float, float, float]]] = {}
    for i in range(len(dates)):
        gid = gids[i]
        tid = tids[i]
        m_i = float(mins[i])
        team_m = margin_lookup.get((gid, tid), 0.0)
        # Expected player +/- if average on team over their minutes
        rel_pm = float(pm[i]) - team_m * (m_i / 48.0)
        by_date.setdefault(dates[i], []).append(
            (gid, tid, pids[i], pnames[i], poses[i], m_i, float(box_tot[i]), float(pm[i]), rel_pm)
        )
    return by_date


def compute_pit_player_impact(
    games_df: pd.DataFrame,
    player_box_df: pd.DataFrame,
    *,
    config: Optional[PlayerImpactConfig] = None,
    target_season_type: Optional[int] = 2,
) -> pd.DataFrame:
    """Compute strictly PIT (`game_date < d`) active PAR & missing/injury PAR for games.

    All games (including prior-season playoffs if present in `games_df`) advance player
    talent state chronologically strictly AFTER each date `d`, while emitted rows are
    filtered to `target_season_type` (default 2 = regular season; None = all games).
    """
    cfg = config or PlayerImpactConfig()
    ordered = games_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    pbox_by_date = _prepare_pbox_by_date(ordered, player_box_df)

    engine = _PITPlayerImpactEngine(cfg)
    records: List[Dict[str, Any]] = []

    # Group games chronologically by date so games on the SAME date never leak into each other
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str = str(game_date)
        # Handle season transition if this date starts a new season
        day_seasons = grp["season"].astype(int).tolist()
        max_season = max(day_seasons)
        engine._transition_season(max_season)

        day_games_ingest: List[Tuple[str, str, str, float, float]] = []

        # STEP 1: Emit pre-game PIT features strictly from state < game_date
        for row in grp.itertuples(index=False):
            s = int(row.season)
            st = int(row.season_type)
            gid = str(row.game_id)
            h_team = str(row.home_team)
            a_team = str(row.away_team)
            poss_avg = float(
                np.clip(0.5 * (float(row.home_poss_est) + float(row.away_poss_est)), 60.0, 150.0)
            )
            day_games_ingest.append((gid, h_team, a_team, poss_avg, float(row.margin_home)))

            if target_season_type is not None and st != target_season_type:
                continue

            h_act, h_miss, h_top8, h_star = engine.snapshot_team(s, h_team)
            a_act, a_miss, a_top8, a_star = engine.snapshot_team(s, a_team)

            records.append(
                {
                    "game_id": gid,
                    "season": s,
                    "game_date": date_str,
                    "home_team": h_team,
                    "away_team": a_team,
                    "home_active_par": h_act,
                    "away_active_par": a_act,
                    "active_par_diff": h_act - a_act,
                    "home_missing_par": h_miss,
                    "away_missing_par": a_miss,
                    "missing_par_diff": h_miss - a_miss,
                    "injury_adj_pts": cfg.injury_dampen * (a_miss - h_miss),
                    "home_top8_par": h_top8,
                    "away_top8_par": a_top8,
                    "top8_par_diff": h_top8 - a_top8,
                    "home_star_out_par": h_star,
                    "away_star_out_par": a_star,
                }
            )

        # STEP 2: Only AFTER emitting all games on `game_date`, ingest today's results & box scores
        engine.ingest_date_games(
            season=max_season,
            game_date=date_str,
            day_games=day_games_ingest,
            day_pbox=pbox_by_date.get(date_str, []),
        )

    return pd.DataFrame(records)


def compute_pit_rosters_as_of(
    games_df: pd.DataFrame,
    player_box_df: pd.DataFrame,
    as_of_date: str,
    season: int,
    *,
    config: Optional[PlayerImpactConfig] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Return strictly PIT (`game_date < as_of_date`) per-team player BPM & PAR rows."""
    cfg = config or PlayerImpactConfig()
    prior_games = games_df[games_df["game_date"].astype(str) < str(as_of_date)].copy()
    prior_pbox = player_box_df[player_box_df["game_date"].astype(str) < str(as_of_date)].copy()
    ordered = prior_games.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    pbox_by_date = _prepare_pbox_by_date(ordered, prior_pbox)

    engine = _PITPlayerImpactEngine(cfg)
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str = str(game_date)
        max_s = int(grp["season"].max())
        engine._transition_season(max_s)
        day_games_ingest = [
            (
                str(r.game_id),
                str(r.home_team),
                str(r.away_team),
                float(np.clip(0.5 * (float(r.home_poss_est) + float(r.away_poss_est)), 60.0, 150.0)),
                float(r.margin_home),
            )
            for r in grp.itertuples(index=False)
        ]
        engine.ingest_date_games(max_s, date_str, day_games_ingest, pbox_by_date.get(date_str, []))

    engine._transition_season(season)
    league_raw36 = engine._league_raw36()
    rosters: Dict[str, List[Dict[str, Any]]] = {}

    for tid, pids in sorted(engine.team_rosters.items()):
        pace = engine._team_pace(season, tid)
        seq = engine.team_game_seq.get((season, tid), 0)
        rows: List[Dict[str, Any]] = []
        for pid in pids:
            ps = engine.players[pid]
            if ps.last_season != season or ps.season_gp <= 0:
                continue
            bpm = _player_bpm_pit(ps, league_raw36, cfg)
            mpg = ps.season_min / max(1, ps.season_gp)
            par_pts = max(0.0, bpm - cfg.replacement_bpm) * (mpg / 48.0) * (pace / 100.0)
            missed = max(0, seq - ps.last_team_game_seq)
            rows.append(
                {
                    "player_id": ps.player_id,
                    "name": ps.name,
                    "team_id": tid,
                    "position": ps.position,
                    "gp": ps.season_gp,
                    "mpg": round(mpg, 1),
                    "bpm_pit": round(bpm, 2),
                    "par_pts": round(par_pts, 2),
                    "missed_streak": missed,
                }
            )
        rows.sort(key=lambda r: (r["par_pts"], r["mpg"]), reverse=True)
        rosters[tid] = rows[: cfg.max_roster_size]
    return rosters
