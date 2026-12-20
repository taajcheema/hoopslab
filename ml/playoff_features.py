"""Strictly zero-leakage Point-In-Time (PIT) feature builder for NBA Playoffs & Play-In.

Self-contained module reading canonical Parquet files (`canonical_games.parquet`,
`canonical_player_box.parquet`) and `data/nba_arenas_geo.json`. Every feature for a
game on date `d` is computed strictly from games and player box scores with
`game_date < d`, producing canonical feature names 100% aligned with
`api/shared/inference_service.py`.
"""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
ARENAS_GEO_PATH = REPO_ROOT / "data" / "nba_arenas_geo.json"

# Canonical feature names aligned 1-to-1 with api/shared/inference_service.py:220-249
PLAYOFF_CANONICAL_FEATURES: Tuple[str, ...] = (
    "adj_net_diff",
    "adj_ortg_diff",
    "adj_drtg_diff",
    "pace_diff",
    "playoff_top8_net_diff",
    "last10_net_diff",
    "active_par_diff",
    "injury_adj_pts",
    "win_pct_diff",
    "rest_diff",
    "is_home",
    "series_lead_diff",
    "travel_miles",
    "altitude_shock",
)

# Typical NBA playoff tightened 8-man minute share distribution (sums to 240.0)
_PLAYOFF_TOP8_TARGET_MINS: Tuple[float, ...] = (40.0, 38.5, 36.5, 34.0, 31.0, 24.5, 20.0, 15.5)


def load_arenas_geo(path: Path = ARENAS_GEO_PATH) -> Dict[str, Dict[str, Any]]:
    """Load canonical 30-team arena metadata."""
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return dict(raw.get("teams", {}))


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in statute miles between two WGS84 coordinates."""
    r = 3958.7613
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def compute_travel_context(
    home_team: str,
    away_team: str,
    geo: Dict[str, Dict[str, Any]],
    is_neutral: bool = False,
) -> Dict[str, float]:
    """Compute arena travel miles, timezone delta, and altitude shock (0 on neutral)."""
    if is_neutral:
        return {"travel_miles": 0.0, "tz_delta": 0.0, "altitude_shock": 0.0}
    h = geo.get(home_team, {})
    a = geo.get(away_team, {})
    if not h or not a:
        return {"travel_miles": 0.0, "tz_delta": 0.0, "altitude_shock": 0.0}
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
    return {
        "travel_miles": round(dist, 1),
        "tz_delta": tz_delta,
        "altitude_shock": round(alt, 4),
    }


def _solve_ridge_from_normal_eqs(
    A: np.ndarray,
    b: np.ndarray,
    n_teams: int,
    ridge_alpha: float = 12.0,
    league_ortg_fallback: float = 112.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Solve incremental Ridge normal equations [off_0..N-1, def_0..N-1, hca, intercept]."""
    dim = 2 * n_teams + 2
    reg = np.eye(dim, dtype=np.float64) * ridge_alpha
    reg[2 * n_teams, 2 * n_teams] = 1.0  # HCA parameter
    reg[2 * n_teams + 1, 2 * n_teams + 1] = 1e-4  # Intercept (~league ORtg)
    try:
        beta = np.linalg.solve(A + reg, b)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(A + reg, b, rcond=None)[0]
    off_eff = beta[:n_teams] - float(np.mean(beta[:n_teams]))
    def_eff = beta[n_teams : 2 * n_teams] - float(np.mean(beta[n_teams : 2 * n_teams]))
    league_ortg = float(beta[2 * n_teams + 1]) if abs(beta[2 * n_teams + 1]) > 50.0 else league_ortg_fallback
    return off_eff, def_eff, league_ortg


def _compute_pit_player_team_metrics(
    player_stats: Dict[str, List[float]],
    player_team: Dict[str, str],
    team_recent_games: Dict[str, List[str]],
    player_recent_games: Dict[str, set],
    team_slugs: Sequence[str],
    team_paces: Dict[str, float],
    team_adj_nets: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    """Compute strictly PIT player BPM/PAR, recent injury missing PAR, and tightened Top-8 net.

    Matches the exact per-36 box-score impact index and shrinkage of `collect_daily.py`
    so training features and runtime `local_team_stats.json` profiles share identical units.
    """
    if not player_stats:
        return {
            t: {
                "playoff_top8_net": float(team_adj_nets.get(t, 0.0)) * 0.92,
                "active_par": 8.0,
                "missing_par": 0.0,
            }
            for t in team_slugs
        }

    pids = list(player_stats.keys())
    arr = np.array([player_stats[pid] for pid in pids], dtype=np.float64)
    # Columns: [gp, mins, pts, orb, drb, ast, stl, blk, tov, pf, fga, fta, fg3m, pm]
    gp_arr = arr[:, 0]
    mins = np.maximum(arr[:, 1], 1.0)
    scale36 = 36.0 / mins
    raw_score = (
        0.86 * (arr[:, 2] * scale36)
        + 0.72 * (arr[:, 3] * scale36)
        + 0.30 * (arr[:, 4] * scale36)
        + 0.65 * (arr[:, 5] * scale36)
        + 1.35 * (arr[:, 6] * scale36)
        + 0.90 * (arr[:, 7] * scale36)
        + 0.30 * (arr[:, 12] * scale36)
        - 0.72 * (arr[:, 10] * scale36)
        - 0.34 * (arr[:, 11] * scale36)
        - 1.15 * (arr[:, 8] * scale36)
        - 0.25 * (arr[:, 9] * scale36)
        + 0.14 * (arr[:, 13] * scale36)
    )
    league_mean = float(np.average(raw_score, weights=mins))
    centered = (raw_score - league_mean) * 0.72
    shrink = mins / (mins + 240.0)
    bpm_arr = np.clip(centered * shrink + (-1.5) * (1.0 - shrink), -6.5, 11.5)

    rosters: Dict[str, List[Dict[str, float]]] = {t: [] for t in team_slugs}
    for idx, pid in enumerate(pids):
        tid = player_team.get(pid)
        if tid not in rosters:
            continue
        gp = float(gp_arr[idx])
        if gp < 1.0:
            continue
        mpg = float(mins[idx]) / gp
        bpm = float(bpm_arr[idx])
        pace = float(team_paces.get(tid, 99.5))
        par_pts = max(0.0, (bpm - (-2.0)) * (mpg / 48.0) * (pace / 100.0))

        # Strictly PIT availability weight from team's last 3 completed games (< d)
        recent_gids = team_recent_games.get(tid, [])
        p_gids = player_recent_games.get(pid, set())
        consec_missed = 0
        for gid in reversed(recent_gids[-15:]):
            if gid in p_gids:
                break
            consec_missed += 1

        # Only flag active rotation players (gp >= 5, mpg >= 12) with recent absences (1..15 games)
        if gp >= 5.0 and mpg >= 12.0 and 1 <= consec_missed <= 15:
            if consec_missed == 1:
                miss_w = 0.40
            elif consec_missed == 2:
                miss_w = 0.75
            else:
                miss_w = 0.95
        elif gp >= 5.0 and consec_missed > 15:
            # Long-term/traded absence: not part of current active playoff rotation
            miss_w = 1.0
            par_pts = 0.0
        else:
            miss_w = 0.0

        rosters[tid].append(
            {
                "gp": gp,
                "mpg": mpg,
                "bpm": bpm,
                "par_pts": par_pts,
                "miss_w": miss_w,
                "avail_w": 1.0 - miss_w,
            }
        )

    out: Dict[str, Dict[str, float]] = {}
    for tid in team_slugs:
        roster = rosters[tid]
        roster.sort(key=lambda r: (r["par_pts"], r["mpg"], r["gp"]), reverse=True)
        trimmed = roster[:15]

        total_par = sum(r["par_pts"] for r in trimmed)
        missing_par = sum(r["par_pts"] * r["miss_w"] for r in trimmed)
        active_par = max(0.0, total_par - missing_par)

        # Tightened Top-8 playoff rotation weighting (~39-40m for stars, dropping deep bench)
        eligible = [r for r in trimmed if r["gp"] >= 3.0 and r["avail_w"] > 0.1]
        eligible.sort(key=lambda r: (r["par_pts"] * r["avail_w"], r["mpg"]), reverse=True)
        top8 = eligible[:8]
        if top8:
            # Blend tightened playoff rotation target minutes with player actual mpg
            raw_m = [
                0.55 * _PLAYOFF_TOP8_TARGET_MINS[k] + 0.45 * min(41.0, max(12.0, r["mpg"]))
                for k, r in enumerate(top8)
            ]
            m_sum = sum(raw_m) or 240.0
            scale_240 = 240.0 / m_sum
            top8_bpm_sum = sum(r["bpm"] * (m * scale_240) / 48.0 for r, m in zip(top8, raw_m))
            # Scale consistent with collect_daily.py (`0.65 * adj_net + 0.35 * (top8_bpm_sum * 2.2)`)
            playoff_top8_net = 0.65 * float(team_adj_nets.get(tid, 0.0)) + 0.35 * (top8_bpm_sum * 2.2)
        else:
            playoff_top8_net = float(team_adj_nets.get(tid, 0.0)) * 0.92

        out[tid] = {
            "playoff_top8_net": float(playoff_top8_net),
            "active_par": float(active_par),
            "missing_par": float(missing_par),
        }
    return out


def _elo_expected(elo_diff: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))


def _update_nba_elo(
    elo_home: float,
    elo_away: float,
    margin_home: float,
    is_neutral: bool,
    k_factor: float = 20.0,
    hca_elo: float = 70.0,
) -> Tuple[float, float]:
    """Standard FiveThirtyEight NBA Margin-of-Victory Elo update."""
    eff_diff = (elo_home - elo_away) + (0.0 if is_neutral else hca_elo)
    exp_home = _elo_expected(eff_diff)
    actual = 1.0 if margin_home > 0 else 0.0
    mov = abs(float(margin_home))
    elo_winner_diff = eff_diff if margin_home > 0 else -eff_diff
    mult = ((mov + 3.0) ** 0.8) / (7.5 + 0.006 * elo_winner_diff)
    delta = k_factor * mult * (actual - exp_home)
    return elo_home + delta, elo_away - delta


def build_pit_dataset(
    games_df: Optional[pd.DataFrame] = None,
    pbox_df: Optional[pd.DataFrame] = None,
    geo: Optional[Dict[str, Dict[str, Any]]] = None,
    seasons: Sequence[int] = (2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026),
    include_regseason_after_gp: int = 25,
    ridge_alpha: float = 12.0,
    playoff_game_weight: float = 1.25,
    raw_dir: Path = RAW_DATA_DIR,
) -> pd.DataFrame:
    """Build strictly zero-leakage PIT game-level features for Playoffs and late Regular Season.

    Every row's features are computed strictly from games & player box logs with
    `game_date < row.game_date`. Never accesses game-day or future data.

    Returns a DataFrame containing both `season_type == 3` (all Play-In & Playoff games)
    and `season_type == 2` games where both teams have played >= `include_regseason_after_gp`
    prior games (used purely for regular-season shrinkage priors and baselines).
    """
    if games_df is None:
        games_df = pd.read_parquet(raw_dir / "canonical_games.parquet")
    if pbox_df is None:
        pbox_df = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    if geo is None:
        geo = load_arenas_geo()

    team_slugs = sorted(geo.keys())
    n_teams = len(team_slugs)
    idx_map = {t: i for i, t in enumerate(team_slugs)}
    dim = 2 * n_teams + 2

    seasons_set = set(int(s) for s in seasons)
    g_all = games_df[games_df["season"].isin(seasons_set)].copy()
    g_all = g_all.sort_values(["season", "game_date", "game_id"]).reset_index(drop=True)

    pb_all = pbox_df[
        (pbox_df["season"].isin(seasons_set))
        & (~pbox_df["did_not_play"].astype(bool))
        & (pbox_df["minutes"] > 0)
    ].copy()
    pb_all = pb_all.sort_values(["season", "game_date", "game_id"]).reset_index(drop=True)

    # Persistent cross-season NBA Elo state (strictly chronological)
    elo: Dict[str, float] = {t: 1500.0 for t in team_slugs}
    records: List[Dict[str, Any]] = []

    for season in sorted(seasons_set):
        # Regress Elo 25% toward 1500 at start of each season
        for t in team_slugs:
            elo[t] = 0.75 * elo[t] + 0.25 * 1500.0

        g_s = g_all[g_all["season"] == season]
        pb_s = pb_all[pb_all["season"] == season]
        if g_s.empty:
            continue

        # Pre-group player box logs by game_date for fast strictly-PIT daily updates
        pb_by_date: Dict[str, pd.DataFrame] = {
            str(d): grp for d, grp in pb_s.groupby("game_date", sort=False)
        }

        # Season-scoped strictly-PIT accumulators
        A = np.zeros((dim, dim), dtype=np.float64)
        b = np.zeros(dim, dtype=np.float64)
        team_gp: Dict[str, int] = {t: 0 for t in team_slugs}
        team_wins: Dict[str, int] = {t: 0 for t in team_slugs}
        team_poss: Dict[str, float] = {t: 0.0 for t in team_slugs}
        team_nets: Dict[str, List[float]] = {t: [] for t in team_slugs}
        team_last_date: Dict[str, Optional[date]] = {t: None for t in team_slugs}
        team_recent_gids: Dict[str, List[str]] = {t: [] for t in team_slugs}

        # Playoff series state: unordered pair -> dict(wins={t: w}, prev_margin={t: m}, prev_winner=t)
        series_state: Dict[Tuple[str, str], Dict[str, Any]] = {}

        # Player cumulative stats strictly from game_date < d
        player_stats: Dict[str, List[float]] = {}
        player_team: Dict[str, str] = {}
        player_recent_games: Dict[str, set] = {}

        # Cache player metrics only on dates we actually emit feature rows
        for gdate_str, day_games in g_s.groupby("game_date", sort=True):
            gdate_str = str(gdate_str)
            gdate_obj = date.fromisoformat(gdate_str)

            # Determine if any game today needs features emitted
            is_playoff_day = bool((day_games["season_type"] == 3).any())
            needs_emit = is_playoff_day or any(
                team_gp[str(r.home_team)] >= include_regseason_after_gp
                and team_gp[str(r.away_team)] >= include_regseason_after_gp
                for r in day_games.itertuples(index=False)
            )

            if needs_emit:
                # 1. Solve strictly-PIT Ridge efficiency using ONLY games with game_date < gdate_str
                off_eff, def_eff, league_ortg = _solve_ridge_from_normal_eqs(
                    A, b, n_teams=n_teams, ridge_alpha=ridge_alpha
                )
                team_adj_ortg: Dict[str, float] = {}
                team_adj_drtg: Dict[str, float] = {}
                team_adj_net: Dict[str, float] = {}
                team_paces: Dict[str, float] = {}
                team_last10: Dict[str, float] = {}
                team_wpct: Dict[str, float] = {}

                for i, t in enumerate(team_slugs):
                    ao = league_ortg + float(off_eff[i])
                    ad = league_ortg + float(def_eff[i])
                    an = ao - ad
                    team_adj_ortg[t] = ao
                    team_adj_drtg[t] = ad
                    team_adj_net[t] = an
                    gp = team_gp[t]
                    team_paces[t] = (team_poss[t] / gp) if gp > 0 else 99.5
                    rec = team_nets[t][-10:]
                    team_last10[t] = float(np.mean(rec)) if rec else an
                    team_wpct[t] = (team_wins[t] / gp) if gp > 0 else 0.5

                # 2. Compute strictly-PIT Top-8 playoff rotation & PAR metrics
                p_metrics = _compute_pit_player_team_metrics(
                    player_stats=player_stats,
                    player_team=player_team,
                    team_recent_games=team_recent_gids,
                    player_recent_games=player_recent_games,
                    team_slugs=team_slugs,
                    team_paces=team_paces,
                    team_adj_nets=team_adj_net,
                )

                # 3. Emit zero-leakage feature rows for today's qualifying games
                for r in day_games.itertuples(index=False):
                    ht = str(r.home_team)
                    at = str(r.away_team)
                    st = int(r.season_type)
                    is_playin = bool(r.is_playin)
                    is_neutral = bool(r.is_neutral)

                    if st == 2 and (
                        team_gp[ht] < include_regseason_after_gp
                        or team_gp[at] < include_regseason_after_gp
                    ):
                        continue

                    h_last = team_last_date[ht]
                    a_last = team_last_date[at]
                    h_rest = max(0, min(7, (gdate_obj - h_last).days - 1)) if h_last else 2
                    a_rest = max(0, min(7, (gdate_obj - a_last).days - 1)) if a_last else 2
                    rest_diff = float(max(-3, min(3, h_rest - a_rest)))
                    h_b2b = 1.0 if h_rest == 0 else 0.0
                    a_b2b = 1.0 if a_rest == 0 else 0.0

                    travel = compute_travel_context(ht, at, geo, is_neutral=is_neutral)

                    # Series context strictly from prior games in same playoff series (< gdate_str)
                    if st == 3 and not is_playin:
                        pair = (ht, at) if ht < at else (at, ht)
                        sinfo = series_state.get(pair)
                        if sinfo is None:
                            s_hw, s_aw = 0, 0
                            prev_margin_home = 0.0
                            prev_winner_home = 0.0
                        else:
                            s_hw = int(sinfo["wins"].get(ht, 0))
                            s_aw = int(sinfo["wins"].get(at, 0))
                            prev_margin_home = float(sinfo["prev_margin"].get(ht, 0.0))
                            pw = sinfo["prev_winner"]
                            prev_winner_home = 1.0 if pw == ht else (-1.0 if pw == at else 0.0)
                    else:
                        s_hw, s_aw = 0, 0
                        prev_margin_home = 0.0
                        prev_winner_home = 0.0

                    hm = p_metrics[ht]
                    am = p_metrics[at]
                    injury_adj_pts = 0.85 * (am["missing_par"] - hm["missing_par"])
                    is_home_val = 0.0 if is_neutral else 1.0

                    records.append(
                        {
                            "game_id": str(r.game_id),
                            "season": int(season),
                            "game_date": gdate_str,
                            "season_type": st,
                            "is_playin": is_playin,
                            "is_neutral": is_neutral,
                            "home_team": ht,
                            "away_team": at,
                            "home_win": int(r.home_win),
                            "margin_home": float(r.margin_home),
                            # Canonical inference_service.py features
                            "adj_net_diff": team_adj_net[ht] - team_adj_net[at],
                            "adj_ortg_diff": team_adj_ortg[ht] - team_adj_ortg[at],
                            "adj_drtg_diff": team_adj_drtg[ht] - team_adj_drtg[at],
                            "pace_diff": team_paces[ht] - team_paces[at],
                            "playoff_top8_net_diff": hm["playoff_top8_net"] - am["playoff_top8_net"],
                            "last10_net_diff": team_last10[ht] - team_last10[at],
                            "active_par_diff": hm["active_par"] - am["active_par"],
                            "missing_par_diff": hm["missing_par"] - am["missing_par"],
                            "injury_par_diff": am["missing_par"] - hm["missing_par"],
                            "injury_adj_pts": injury_adj_pts,
                            "win_pct_diff": team_wpct[ht] - team_wpct[at],
                            "rest_diff": rest_diff,
                            "b2b_diff": h_b2b - a_b2b,
                            "travel_miles": travel["travel_miles"],
                            "tz_delta": travel["tz_delta"],
                            "altitude_shock": travel["altitude_shock"],
                            "is_home": is_home_val,
                            "series_lead_diff": float(s_hw - s_aw),
                            "series_game_num": float(s_hw + s_aw + 1),
                            # Diagnostic / baseline columns (strictly PIT)
                            "prev_game_margin_home": prev_margin_home,
                            "prev_winner_home": prev_winner_home,
                            "elo_diff": float(elo[ht] - elo[at]),
                            "home_gp_pit": int(team_gp[ht]),
                            "away_gp_pit": int(team_gp[at]),
                        }
                    )

            # 4. AFTER emitting all features for gdate_str, update state with today's completed games
            for r in day_games.itertuples(index=False):
                ht = str(r.home_team)
                at = str(r.away_team)
                hi = idx_map[ht]
                ai = idx_map[at]
                st = int(r.season_type)
                is_playin = bool(r.is_playin)
                is_neutral = bool(r.is_neutral)
                hs = float(r.home_score)
                as_ = float(r.away_score)
                p_avg = max(60.0, min(160.0, 0.5 * (float(r.home_poss_est) + float(r.away_poss_est))))
                h_ortg = 100.0 * hs / p_avg
                a_ortg = 100.0 * as_ / p_avg
                hca_sign = 0.0 if is_neutral else 1.0
                wt = (p_avg / 100.0) * (playoff_game_weight if st == 3 else 1.0)

                # Incremental normal equation updates for home offense & away offense rows
                x1 = np.zeros(dim, dtype=np.float64)
                x1[hi] = 1.0
                x1[n_teams + ai] = 1.0
                x1[2 * n_teams] = 0.5 * hca_sign
                x1[2 * n_teams + 1] = 1.0
                A += wt * np.outer(x1, x1)
                b += wt * h_ortg * x1

                x2 = np.zeros(dim, dtype=np.float64)
                x2[ai] = 1.0
                x2[n_teams + hi] = 1.0
                x2[2 * n_teams] = -0.5 * hca_sign
                x2[2 * n_teams + 1] = 1.0
                A += wt * np.outer(x2, x2)
                b += wt * a_ortg * x2

                # Team accumulators
                gid = str(r.game_id)
                team_gp[ht] += 1
                team_gp[at] += 1
                if int(r.home_win) == 1:
                    team_wins[ht] += 1
                else:
                    team_wins[at] += 1
                team_poss[ht] += p_avg
                team_poss[at] += p_avg
                net_h = 100.0 * (hs - as_) / p_avg
                team_nets[ht].append(net_h)
                team_nets[at].append(-net_h)
                team_last_date[ht] = gdate_obj
                team_last_date[at] = gdate_obj
                team_recent_gids[ht].append(gid)
                team_recent_gids[at].append(gid)

                # Update NBA Elo strictly after game completion
                elo[ht], elo[at] = _update_nba_elo(
                    elo[ht], elo[at], float(r.margin_home), is_neutral=is_neutral
                )

                # Update playoff series state strictly after game completion
                if st == 3 and not is_playin:
                    pair = (ht, at) if ht < at else (at, ht)
                    sinfo = series_state.setdefault(
                        pair,
                        {"wins": {ht: 0, at: 0}, "prev_margin": {ht: 0.0, at: 0.0}, "prev_winner": None},
                    )
                    winner = ht if int(r.home_win) == 1 else at
                    sinfo["wins"][winner] = int(sinfo["wins"].get(winner, 0)) + 1
                    sinfo["prev_margin"][ht] = float(r.margin_home)
                    sinfo["prev_margin"][at] = -float(r.margin_home)
                    sinfo["prev_winner"] = winner

            # Update PIT player stats with today's player box logs
            day_pb = pb_by_date.get(gdate_str)
            if day_pb is not None and not day_pb.empty:
                for pr in day_pb.itertuples(index=False):
                    pid = str(pr.player_id)
                    tid = str(pr.team_id)
                    gid = str(pr.game_id)
                    player_team[pid] = tid
                    s_rec = player_stats.get(pid)
                    if s_rec is None:
                        player_stats[pid] = [
                            1.0,
                            float(pr.minutes),
                            float(pr.pts),
                            float(pr.orb),
                            float(pr.drb),
                            float(pr.ast),
                            float(pr.stl),
                            float(pr.blk),
                            float(pr.tov),
                            float(pr.pf),
                            float(pr.fga),
                            float(pr.fta),
                            float(pr.fg3m),
                            float(pr.plus_minus),
                        ]
                        player_recent_games[pid] = {gid}
                    else:
                        s_rec[0] += 1.0
                        s_rec[1] += float(pr.minutes)
                        s_rec[2] += float(pr.pts)
                        s_rec[3] += float(pr.orb)
                        s_rec[4] += float(pr.drb)
                        s_rec[5] += float(pr.ast)
                        s_rec[6] += float(pr.stl)
                        s_rec[7] += float(pr.blk)
                        s_rec[8] += float(pr.tov)
                        s_rec[9] += float(pr.pf)
                        s_rec[10] += float(pr.fga)
                        s_rec[11] += float(pr.fta)
                        s_rec[12] += float(pr.fg3m)
                        s_rec[13] += float(pr.plus_minus)
                        player_recent_games[pid].add(gid)

    return pd.DataFrame(records)
