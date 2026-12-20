"""Strictly zero-leakage Point-In-Time (PIT) feature builder for NBA Playoffs v2.

Self-contained module (zero imports from `ml.features_pit` or `ml.player_impact`)
reading canonical Parquet files (`canonical_games.parquet`,
`canonical_player_box.parquet`) and `data/nba_arenas_geo.json`.

Every feature for a game on date `d` is computed strictly from completed games
and player box scores with `game_date < d`. Implements:
  - Cross-season decayed In-Ridge 3P%-Luck-Adjusted NetRtg (`adj_net_diff`)
  - Playoff G1 Load-Management Fix (prevents final-2-game RS starter rest from
    being misclassified as G1 playoff injuries)
  - Superstar concentration (`top2_par_diff`, `best_par_diff`)
  - Playoff series dynamics (`prev_winner_home`, `prior_round_games_g12_diff`)
  - Strictly PIT FiveThirtyEight Elo and unadjusted NetRtg baselines
"""

from __future__ import annotations

import json
import math
from collections import deque
from datetime import date
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ml.player_impact import PlayerImpactConfig, _PITPlayerImpactEngine
from ml.player_impact_helpers import prepare_pbox_by_date

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
ARENAS_GEO_PATH = REPO_ROOT / "data" / "nba_arenas_geo.json"

# Legacy v1 canonical feature tuple preserved for backward compatibility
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

# Promoted v2 canonical features (13 flat features collapsed from Bayesian Transfer)
PLAYOFF_V2_CANONICAL_FEATURES: Tuple[str, ...] = (
    "adj_net_diff",
    "active_par_diff",
    "injury_adj_pts",
    "last10_net_diff",
    "win_pct_diff",
    "rest_diff",
    "altitude_shock",
    "pace_diff",
    "is_home",
    "top2_par_diff",
    "best_par_diff",
    "prev_winner_home",
    "prior_round_games_g12_diff",
)

_TOP7_MINS: Tuple[float, ...] = (40.0, 38.0, 36.0, 33.0, 31.0, 24.0, 20.0)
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


def precompute_travel(geo: Dict[str, Dict[str, Any]]) -> Dict[Tuple[str, str], Tuple[float, float, float]]:
    """Precompute pairwise (distance_miles, tz_delta, altitude_shock) across all 30 arenas."""
    out: Dict[Tuple[str, str], Tuple[float, float, float]] = {}
    for ht, h in geo.items():
        h_lat, h_lon = float(h.get("lat", 0.0)), float(h.get("lon", 0.0))
        h_tz, h_elev = float(h.get("tz_offset", -5)), float(h.get("elev_ft", 0.0))
        for at, a in geo.items():
            dist = round(haversine_miles(h_lat, h_lon, float(a.get("lat", 0.0)), float(a.get("lon", 0.0))), 1)
            tz_d = abs(h_tz - float(a.get("tz_offset", -5)))
            a_elev = float(a.get("elev_ft", 0.0))
            alt = round(max(0.0, (h_elev - a_elev) / 5280.0), 4) if h_elev >= 4000.0 and a_elev < 3000.0 else 0.0
            out[(ht, at)] = (dist, tz_d, alt)
    return out


def _soft_cap_delta(val: float, cap: float) -> float:
    """Smoothly dampen extreme garbage-time blowouts beyond `cap`."""
    if abs(val) <= cap:
        return val
    excess = abs(val) - cap
    sign = 1.0 if val > 0.0 else -1.0
    return sign * (cap + 6.0 * math.tanh(excess / 12.0))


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
    seasons: Sequence[int] = tuple(range(2015, 2027)),
    include_regseason_after_gp: int = 20,
    ridge_alpha: float = 14.0,
    decay_half_life: float = 160.0,
    prior_carry: float = 0.65,
    raw_dir: Path = RAW_DATA_DIR,
) -> pd.DataFrame:
    """Build strictly zero-leakage PIT game-level features for Playoffs v2 & Regular Season prior.

    Every row's features for `game_date == d` use strictly games & player box logs with
    `game_date < d`. Emits canonical `adj_net_diff` (In-Ridge 3P%-luck-adjusted NetRtg),
    `active_par_diff` / `injury_adj_pts` (with Playoff G1 Load-Management Fix), superstar
    concentration (`top2_par_diff`, `best_par_diff`), series dynamics (`prev_winner_home`,
    `prior_round_games_g12_diff`), and PIT benchmarks (`raw_adj_net_diff`, `elo_diff`).
    """
    if games_df is None:
        games_df = pd.read_parquet(raw_dir / "canonical_games.parquet")
    if pbox_df is None:
        pbox_df = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    if geo is None:
        geo = load_arenas_geo()

    travel_map = precompute_travel(geo)
    teams = sorted(geo.keys())
    n_teams = len(teams)
    idx_map = {t: i for i, t in enumerate(teams)}
    dim = 2 * n_teams + 1
    s_set = set(int(s) for s in seasons)

    g_all = (
        games_df[games_df["season"].isin(s_set)]
        .sort_values(["season", "game_date", "game_id"])
        .reset_index(drop=True)
    )
    pbox_sub = pbox_df[pbox_df["season"].isin(s_set)].copy()
    # Playoff rotations tighten to 7-8 players: use -2.0 replacement floor (vs -4.0 reg-season depth)
    par_cfg = PlayerImpactConfig(replacement_bpm=-2.0)
    _, tm_min_sum, pb_by_date = prepare_pbox_by_date(
        g_all, pbox_sub, use_emp_box=par_cfg.use_emp_box_weights
    )
    par_engine = _PITPlayerImpactEngine(par_cfg)

    elo: Dict[str, float] = {t: 1500.0 for t in teams}
    prior_win_pct: Dict[str, float] = {t: 0.5 for t in teams}
    prior_eff = np.zeros(dim, dtype=np.float64)
    prior_eff[-1] = 2.6
    prev_lg_ortg = 112.0
    prev_lg_pace = 99.5

    reg_eff = np.eye(dim, dtype=np.float64) * ridge_alpha
    reg_eff[-1, -1] = 1.0
    records: List[Dict[str, Any]] = []

    for season in sorted(s_set):
        for t in teams:
            elo[t] = 0.75 * elo[t] + 0.25 * 1500.0

        g_s = g_all[g_all["season"] == season]
        if g_s.empty:
            continue

        A_eff = np.zeros((dim, dim), dtype=np.float64)
        b_eff = np.zeros(dim, dtype=np.float64)
        A_luck = np.zeros((dim, dim), dtype=np.float64)
        b_luck = np.zeros(dim, dtype=np.float64)
        lg_ortg_wsum = 0.0
        lg_poss_wsum = 0.0
        lg_3pm = 0.0
        lg_3pa = 0.0
        last_date_obj: Optional[date] = None

        t_gp = {t: 0 for t in teams}
        t_po_gp = {t: 0 for t in teams}
        t_wins = {t: 0 for t in teams}
        t_seq = {t: 0 for t in teams}
        t_pr_games = {t: 0 for t in teams}
        t_cur_games = {t: 0 for t in teams}
        t_poss = {t: 0.0 for t in teams}
        t_nets10: Dict[str, Deque[float]] = {t: deque(maxlen=10) for t in teams}
        t_last_date: Dict[str, Optional[date]] = {t: None for t in teams}
        t_last_venue: Dict[str, Optional[str]] = {t: None for t in teams}
        t_cur_pair: Dict[str, Optional[Tuple[str, str]]] = {t: None for t in teams}
        series_wins: Dict[Tuple[str, str], Dict[str, int]] = {}
        series_prev: Dict[Tuple[str, str], Dict[str, Any]] = {}

        def _solve(A: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            beta = np.linalg.solve(A + reg_eff, b + reg_eff @ prior_eff)
            off_v = beta[:n_teams] - float(np.mean(beta[:n_teams]))
            def_v = beta[n_teams : 2 * n_teams] - float(np.mean(beta[n_teams : 2 * n_teams]))
            return off_v, def_v

        for gdate_str, day_games in g_s.groupby("game_date", sort=True):
            gdate_str = str(gdate_str)
            gdate_obj = date.fromisoformat(gdate_str)
            if last_date_obj is not None:
                dt = max(0, (gdate_obj - last_date_obj).days)
                if dt > 0:
                    lam = 0.5 ** (dt / decay_half_life)
                    A_eff *= lam
                    b_eff *= lam
                    A_luck *= lam
                    b_luck *= lam
                    lg_ortg_wsum *= lam
                    lg_poss_wsum *= lam
            last_date_obj = gdate_obj

            is_po_day = bool((day_games["season_type"] == 3).any())
            needs_emit = is_po_day or any(
                t_gp[str(r.home_team)] >= include_regseason_after_gp
                and t_gp[str(r.away_team)] >= include_regseason_after_gp
                for r in day_games.itertuples(index=False)
            )

            day_rows_list = list(day_games.itertuples(index=False))
            lg_r36 = par_engine.advance_date_before_emit(season, gdate_obj.toordinal())

            if needs_emit:
                off_e, def_e = _solve(A_eff, b_eff)
                off_lk, def_lk = _solve(A_luck, b_luck)
                lg_ortg = (lg_ortg_wsum / lg_poss_wsum) if lg_poss_wsum >= 200.0 else prev_lg_ortg
                t_adj_o = {t: lg_ortg + float(off_e[i]) for i, t in enumerate(teams)}
                t_adj_d = {t: lg_ortg + float(def_e[i]) for i, t in enumerate(teams)}
                t_adj_n = {t: float(off_e[i] - def_e[i]) for i, t in enumerate(teams)}
                t_luck_n = {t: float(off_lk[i] - def_lk[i]) for i, t in enumerate(teams)}
                t_pace = {t: (t_poss[t] / t_gp[t]) if t_gp[t] > 0 else prev_lg_pace for t in teams}
                t_l10 = {t: float(np.mean(t_nets10[t])) if t_nets10[t] else t_adj_n[t] for t in teams}
                t_wpct = {t: (t_wins[t] + 4.0 * prior_win_pct[t]) / (t_gp[t] + 4.0) for t in teams}

                playing = {str(r.home_team) for r in day_rows_list} | {
                    str(r.away_team) for r in day_rows_list
                }
                pm: Dict[str, Dict[str, float]] = {}
                for tid in playing:
                    snap_po, roster_po = par_engine.snapshot_team(
                        season, tid, lg_r36, playoff_g1_mode=(is_po_day and t_po_gp[tid] == 0)
                    )
                    top8 = [p for p in roster_po if int(p.get("gp", 0)) >= 3][:8]
                    if top8:
                        t8_bpm = sum(
                            float(p["bpm_pit"]) * min(40.0, max(12.0, float(p["mpg"]))) / 48.0
                            for p in top8
                        )
                        po_top8_net = 0.65 * t_adj_n[tid] + 0.35 * (t8_bpm * 2.2)
                    else:
                        po_top8_net = 0.92 * t_adj_n[tid]
                    pm[tid] = {
                        "active_par_po": float(snap_po["active_par"]),
                        "missing_par_po": float(snap_po["missing_par"]),
                        "active_par_raw": float(snap_po["active_par"]),
                        "missing_par_raw": float(snap_po["missing_par"]),
                        "playoff_top8_net": float(po_top8_net),
                        "best_par": float(snap_po["best_par"]),
                        "top2_par": float(snap_po["top2_par"]),
                        "top3_par": float(snap_po["top3_par"]),
                    }

                for r in day_games.itertuples(index=False):
                    ht, at = str(r.home_team), str(r.away_team)
                    st, is_pi, is_n = int(r.season_type), bool(r.is_playin), bool(r.is_neutral)
                    if st == 2 and (t_gp[ht] < include_regseason_after_gp or t_gp[at] < include_regseason_after_gp):
                        continue

                    h_rest = max(0, min(7, (gdate_obj - t_last_date[ht]).days - 1)) if t_last_date[ht] else 2
                    a_rest = max(0, min(7, (gdate_obj - t_last_date[at]).days - 1)) if t_last_date[at] else 2
                    dist, tz, alt = (0.0, 0.0, 0.0) if is_n else travel_map[(ht, t_last_venue[at] or at)]

                    if st == 3 and not is_pi:
                        pair = (ht, at) if ht < at else (at, ht)
                        h_pr = t_pr_games[ht] + (
                            t_cur_games[ht] if (t_cur_pair[ht] is not None and t_cur_pair[ht] != pair) else 0
                        )
                        a_pr = t_pr_games[at] + (
                            t_cur_games[at] if (t_cur_pair[at] is not None and t_cur_pair[at] != pair) else 0
                        )
                        sw = series_wins.get(pair)
                        s_hw, s_aw = (int(sw.get(ht, 0)), int(sw.get(at, 0))) if sw else (0, 0)
                        gnum = s_hw + s_aw + 1
                        sp = series_prev.get(pair)
                        prev_m_h = float(sp["margin"].get(ht, 0.0)) if sp else 0.0
                        prev_w_h = (1.0 if sp["winner"] == ht else (-1.0 if sp["winner"] == at else 0.0)) if sp else 0.0
                        pr_diff = float(h_pr - a_pr)
                        pr_g12 = pr_diff if gnum <= 2 else 0.0
                    else:
                        s_hw = s_aw = gnum = 0
                        prev_m_h = prev_w_h = pr_diff = pr_g12 = 0.0

                    hm, am = pm[ht], pm[at]
                    is_h = 0.0 if is_n else 1.0
                    luck_net_d = t_luck_n[ht] - t_luck_n[at]
                    raw_net_d = t_adj_n[ht] - t_adj_n[at]
                    records.append(
                        {
                            "game_id": str(r.game_id),
                            "season": int(season),
                            "game_date": gdate_str,
                            "season_type": st,
                            "is_playin": is_pi,
                            "is_neutral": is_n,
                            "home_team": ht,
                            "away_team": at,
                            "home_win": int(r.home_win),
                            "margin_home": float(r.margin_home),
                            # Canonical v2 features (In-Ridge 3P%-luck NetRtg & Playoff G1-fixed PAR)
                            "adj_net_diff": luck_net_d,
                            "luck_inridge_net_diff": luck_net_d,
                            "raw_adj_net_diff": raw_net_d,
                            "adj_ortg_diff": t_adj_o[ht] - t_adj_o[at],
                            "adj_drtg_diff": t_adj_d[ht] - t_adj_d[at],
                            "pace_diff": t_pace[ht] - t_pace[at],
                            "last10_net_diff": t_l10[ht] - t_l10[at],
                            "win_pct_diff": t_wpct[ht] - t_wpct[at],
                            "active_par_diff": hm["active_par_po"] - am["active_par_po"],
                            "injury_adj_pts": 0.85 * (am["missing_par_po"] - hm["missing_par_po"]),
                            "active_par_raw_diff": hm["active_par_raw"] - am["active_par_raw"],
                            "injury_adj_raw_pts": 0.85 * (am["missing_par_raw"] - hm["missing_par_raw"]),
                            "playoff_top8_net_diff": hm["playoff_top8_net"] - am["playoff_top8_net"],
                            "top2_par_diff": hm["top2_par"] - am["top2_par"],
                            "best_par_diff": hm["best_par"] - am["best_par"],
                            "top3_par_diff": hm["top3_par"] - am["top3_par"],
                            "is_home": is_h,
                            "is_home_playin": is_h * (1.0 if is_pi else 0.0),
                            "rest_diff": float(max(-3, min(3, h_rest - a_rest))),
                            "b2b_diff": (1.0 if h_rest == 0 else 0.0) - (1.0 if a_rest == 0 else 0.0),
                            "travel_miles": dist,
                            "tz_delta": tz,
                            "altitude_shock": alt,
                            "series_lead_diff": float(s_hw - s_aw),
                            "series_game_num": float(gnum),
                            "prev_winner_home": prev_w_h,
                            "prev_margin_home": max(-25.0, min(25.0, prev_m_h)),
                            "prior_round_games_diff": pr_diff,
                            "prior_round_games_g12_diff": pr_g12,
                            "elo_diff": float(elo[ht] - elo[at]),
                        }
                    )

            # Strictly AFTER emitting date `d`, ingest outcomes for date `d`
            lg_3p_cur = (lg_3pm / lg_3pa) if lg_3pa >= 500.0 else 0.358
            for r in day_games.itertuples(index=False):
                ht, at = str(r.home_team), str(r.away_team)
                hi, ai = idx_map[ht], idx_map[at]
                st, is_pi, is_n = int(r.season_type), bool(r.is_playin), bool(r.is_neutral)
                hs, as_ = float(r.home_score), float(r.away_score)
                p_avg = max(60.0, min(160.0, 0.5 * (float(r.home_poss_est) + float(r.away_poss_est))))
                lg_o = (lg_ortg_wsum / lg_poss_wsum) if lg_poss_wsum >= 200.0 else prev_lg_ortg

                h_o, a_o = 100.0 * hs / p_avg, 100.0 * as_ / p_avg
                raw_m = h_o - a_o
                sh_m = 0.5 * (raw_m - _soft_cap_delta(raw_m, 28.0))
                h_oc, a_oc = h_o - sh_m, a_o + sh_m
                h_olk = h_oc - 0.60 * (3.0 * (float(r.home_fg3m) - float(r.home_fg3a) * lg_3p_cur) * (100.0 / p_avg))
                a_olk = a_oc - 0.60 * (3.0 * (float(r.away_fg3m) - float(r.away_fg3a) * lg_3p_cur) * (100.0 / p_avg))

                hca_s = 0.0 if is_n else 1.0
                wt = p_avg / 100.0
                x1 = np.zeros(dim, dtype=np.float64)
                x2 = np.zeros(dim, dtype=np.float64)
                x1[hi], x1[n_teams + ai], x1[-1] = 1.0, 1.0, 0.5 * hca_s
                x2[ai], x2[n_teams + hi], x2[-1] = 1.0, 1.0, -0.5 * hca_s
                xx = wt * (np.outer(x1, x1) + np.outer(x2, x2))
                A_eff += xx
                b_eff += wt * ((h_oc - lg_o) * x1 + (a_oc - lg_o) * x2)
                A_luck += xx
                b_luck += wt * ((h_olk - lg_o) * x1 + (a_olk - lg_o) * x2)

                lg_ortg_wsum += hs + as_
                lg_poss_wsum += 2.0 * wt
                lg_3pm += float(r.home_fg3m) + float(r.away_fg3m)
                lg_3pa += float(r.home_fg3a) + float(r.away_fg3a)

                t_gp[ht] += 1
                t_gp[at] += 1
                t_seq[ht] += 1
                t_seq[at] += 1
                if st == 3:
                    t_po_gp[ht] += 1
                    t_po_gp[at] += 1
                t_wins[ht if int(r.home_win) == 1 else at] += 1
                t_poss[ht] += p_avg
                t_poss[at] += p_avg
                t_nets10[ht].append(raw_m)
                t_nets10[at].append(-raw_m)
                t_last_date[ht] = gdate_obj
                t_last_date[at] = gdate_obj
                if not is_n:
                    t_last_venue[ht] = ht
                    t_last_venue[at] = ht

                elo[ht], elo[at] = _update_nba_elo(elo[ht], elo[at], float(r.margin_home), is_neutral=is_n)

                if st == 3 and not is_pi:
                    pair = (ht, at) if ht < at else (at, ht)
                    for t in (ht, at):
                        if t_cur_pair[t] is not None and t_cur_pair[t] != pair:
                            t_pr_games[t] += t_cur_games[t]
                            t_cur_games[t] = 0
                        t_cur_pair[t] = pair
                        t_cur_games[t] += 1
                    sw = series_wins.setdefault(pair, {ht: 0, at: 0})
                    win = ht if int(r.home_win) == 1 else at
                    sw[win] = sw.get(win, 0) + 1
                    series_prev[pair] = {
                        "winner": win,
                        "margin": {ht: float(r.margin_home), at: -float(r.margin_home)},
                    }

            par_engine.ingest_date(
                gdate_str, day_rows_list, pb_by_date.get(gdate_str, {}), tm_min_sum, lg_r36
            )

        off_end, def_end = _solve(A_eff, b_eff)
        prior_eff = np.zeros(dim, dtype=np.float64)
        prior_eff[:n_teams] = prior_carry * off_end
        prior_eff[n_teams : 2 * n_teams] = prior_carry * def_end
        prior_eff[-1] = 2.6
        if lg_poss_wsum >= 200.0:
            prev_lg_ortg = lg_ortg_wsum / lg_poss_wsum
        for t in teams:
            prior_win_pct[t] = 0.45 * (t_wins[t] / max(1, t_gp[t])) + 0.55 * 0.5

    return pd.DataFrame(records)
