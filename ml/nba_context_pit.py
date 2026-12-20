"""Strictly zero-leakage Point-in-Time (PIT) NBA Context & Play-Style engine.

Every feature emitted for a game on date `d` uses ONLY:
  1. Pre-game schedule metadata known before tipoff (`broadcast_market`,
     `notes_headline`, `game_date_time`, `is_neutral`, arena geo/timezone).
  2. Completed game outcomes, attendance, and play-by-play statistics strictly
     before `d` (`game_date < d`), enforced by a two-phase chronological state
     machine (Step 1: emit all games on `d`; Step 2: ingest outcomes/PBP on `d`).
"""

from __future__ import annotations

import argparse
import math
from collections import deque
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ml.features_pit_helpers import REPO_ROOT, _parse_iso_date, _soft_cap_delta, load_arenas_geo, rank1_od_update

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_CONTEXT_CACHE = RAW_DATA_DIR / "pit_nba_context.parquet"
PBP_SEASONS: Tuple[int, ...] = tuple(range(2019, 2028))

CONTEXT_FEATURE_GROUPS: Dict[str, Tuple[str, ...]] = {
    "national_tv": ("is_national_tv", "nat_tv_hca", "nat_tv_x_b2b_diff", "nat_tv_x_rest_diff"),
    "baseball_series": ("reg_baseball_prev_win", "reg_baseball_prev_margin", "reg_baseball_same_venue_win"),
    "schedule_fatigue": (
        "road_b2b_home", "road_b2b_away", "road_b2b_diff", "travel_b2b_diff",
        "is_3in4_diff", "is_4in6_diff", "road_trip_len_diff", "prev_road_trip_diff",
        "home_return_from_roadtrip", "east_to_west_tz_jetlag", "west_to_east_tz_jetlag",
        "early_tip_west_team_flag",
    ),
    "nba_cup": ("is_nba_cup", "nba_cup_hca"),
    "crowd_fill": ("crowd_fill_hca",),
    "pbp_halfcourt": (
        "halfcourt_ortg_diff", "halfcourt_drtg_diff", "halfcourt_net_diff",
        "halfcourt_drtg_3adj_diff", "halfcourt_net_3adj_diff",
        "halfcourt_raw_ortg_diff", "halfcourt_raw_drtg_diff",
    ),
    "pbp_transition": (
        "trans_pts_rate_diff", "opp_trans_pts_rate_diff", "trans_net_pts_rate_diff",
        "trans_freq_diff", "trans_ortg_diff", "trans_drtg_diff", "trans_style_collision",
    ),
    "pbp_shot_creation": ("ast_fg_rate_diff", "opp_ast_fg_rate_diff", "iso_unassisted_rate_diff"),
    "pbp_turnovers": (
        "pts_off_tov_diff", "opp_pts_off_tov_diff", "pts_off_tov_net_diff",
        "live_tov_rate_diff", "tov_style_collision",
    ),
}
ALL_CONTEXT_FEATURES: Tuple[str, ...] = tuple(f for grp in CONTEXT_FEATURE_GROUPS.values() for f in grp)

_DEFAULTS = {
    "hc_ortg": 106.0, "tr_ortg": 126.0, "tr_pts_rate": 19.0, "tr_freq": 0.15,
    "ast_rate": 0.62, "iso_rate": 0.25, "pot_rate": 17.5, "live_tov_rate": 7.5, "hc_3p": 0.355,
}
_DEFAULT_ARENA_CAP = 18800.0
_DEFAULT_CROWD_FILL = 0.90
_PBP_COLS: Tuple[str, ...] = (
    "game_id", "season_type", "home_team_id", "away_team_id", "team_id", "offense_team_id",
    "possession_number", "possession_start_type", "seconds_into_possession", "is_transition",
    "is_garbage_time", "is_field_goal", "is_made_shot", "scoring_play", "score_value",
    "coordinate_x_raw", "coordinate_y_raw", "shot_distance", "athlete_id_2", "is_putback",
    "is_turnover", "is_live_ball_turnover",
)
_PBP_STAT_KEYS: Tuple[str, ...] = (
    "tr_poss", "tr_pts", "hc_poss", "hc_pts", "pot_pts", "tot_poss",
    "fgm", "ast_fgm", "iso_fgm", "live_tov", "hc_3m", "hc_3a",
)
_TEAM_ACCUM_KEYS: Tuple[str, ...] = (
    "hc_pts", "hc_poss", "opp_hc_pts", "opp_hc_poss", "tr_pts", "tr_poss", "opp_tr_pts", "opp_tr_poss",
    "tot_poss", "opp_tot_poss", "pot_pts", "opp_pot_pts", "live_tov", "opp_live_tov",
    "fgm", "ast", "iso", "opp_fgm", "opp_ast",
)


@dataclass(frozen=True)
class NBAContextConfig:
    """Hyperparameters for strictly PIT NBA Context & Play-Style state machine."""

    hc_ridge_alpha: float = 12.0
    tr_ridge_alpha: float = 30.0
    hca_ridge_alpha: float = 1.5
    ridge_half_life_days: float = 70.0
    style_half_life_days: float = 65.0
    crowd_half_life_days: float = 25.0
    prior_ridge_carry: float = 0.38
    prior_style_carry: float = 0.45
    margin_soft_cap: float = 14.0
    prior_poss_hc: float = 700.0
    prior_poss_tr: float = 450.0
    prior_fgm_ast: float = 400.0
    prior_poss_pot: float = 700.0
    team_hc3p_prior_att: float = 550.0
    baseball_max_days: int = 4
    early_tip_et_hour: float = 17.0
    west_tz_threshold: float = -7.0
    include_prior_playoffs: bool = True


def _load_schedule_context(
    seasons: Sequence[int], valid_gids: set[str], raw_dir: Path = RAW_DATA_DIR
) -> Dict[str, Dict[str, float]]:
    """Load pre-game schedule metadata & raw attendance per game_id across seasons."""
    lookup: Dict[str, Dict[str, float]] = {}
    for s in sorted(set(int(x) for x in seasons)):
        p = raw_dir / str(s) / f"nba_schedule_{s}.parquet"
        if not p.is_file():
            continue
        avail = set(pq.ParquetFile(p).schema.names)
        want = [c for c in ("game_id", "broadcast_market", "notes_headline", "game_date_time", "attendance") if c in avail]
        if "game_id" not in want:
            continue
        df = pd.read_parquet(p, columns=want)
        df["game_id"] = df["game_id"].astype(str)
        df = df[df["game_id"].isin(valid_gids)].drop_duplicates(subset=["game_id"], keep="first")
        if df.empty:
            continue
        n = len(df)
        is_nat = (df["broadcast_market"].fillna("").astype(str).str.lower().str.strip() == "national").to_numpy(dtype=np.float64) if "broadcast_market" in df.columns else np.zeros(n)
        is_cup = df["notes_headline"].fillna("").astype(str).str.contains(r"nba cup|in-season tournament", case=False, regex=True).to_numpy(dtype=np.float64) if "notes_headline" in df.columns else np.zeros(n)
        if "game_date_time" in df.columns:
            dt_et = pd.to_datetime(df["game_date_time"], utc=True, errors="coerce").dt.tz_convert("America/New_York")
            tip_hr = (dt_et.dt.hour + dt_et.dt.minute / 60.0).fillna(19.5).to_numpy(dtype=np.float64)
        else:
            tip_hr = np.full(n, 19.5)
        att = pd.to_numeric(df["attendance"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64) if "attendance" in df.columns else np.zeros(n)
        for gid, nat_v, cup_v, thr_v, att_v in zip(df["game_id"].to_numpy(), is_nat, is_cup, tip_hr, att):
            lookup[str(gid)] = {"is_national_tv": float(nat_v), "is_nba_cup": float(cup_v), "tip_hour_et": float(thr_v), "attendance": float(att_v)}
    return lookup


def _extract_pbp_season_stats(pbp_path: Path, valid_gids: set[str]) -> Dict[str, Dict[str, float]]:
    """Vectorized extraction of per-game home/away play-style counts from one PBP file."""
    avail = set(pq.ParquetFile(pbp_path).schema.names)
    df = pd.read_parquet(pbp_path, columns=[c for c in _PBP_COLS if c in avail])
    df["game_id"] = df["game_id"].astype(str)
    mask = df["game_id"].isin(valid_gids) & df["season_type"].isin([2, 3])
    if "is_garbage_time" in df.columns:
        mask = mask & (df["is_garbage_time"] != True)  # noqa: E712
    df = df[mask]
    if df.empty:
        return {}

    pst = df["possession_start_type"].fillna("").astype(str)
    sip = pd.to_numeric(df["seconds_into_possession"], errors="coerce").fillna(99.0).to_numpy(dtype=np.float64)
    fb_tr = (sip <= 7.0) & pst.isin(["after_def_rebound", "after_live_ball_turnover"]).to_numpy()
    if "is_transition" in df.columns:
        tr_col = df["is_transition"]
        row_tr = np.where(tr_col.notna().to_numpy(), tr_col.fillna(False).to_numpy(dtype=bool), fb_tr)
    else:
        row_tr = fb_tr

    pn = pd.to_numeric(df["possession_number"], errors="coerce").to_numpy(dtype=np.float64)
    otid = pd.to_numeric(df["offense_team_id"], errors="coerce").to_numpy(dtype=np.float64)
    htid = pd.to_numeric(df["home_team_id"], errors="coerce").to_numpy(dtype=np.float64)
    atid = pd.to_numeric(df["away_team_id"], errors="coerce").to_numpy(dtype=np.float64)
    tid = pd.to_numeric(df["team_id"], errors="coerce").to_numpy(dtype=np.float64)
    gid_arr = df["game_id"].to_numpy()
    valid_p = (~np.isnan(pn)) & ((otid == htid) | (otid == atid))
    sc_play = df["scoring_play"].fillna(False).to_numpy(dtype=bool)
    sc_val = pd.to_numeric(df["score_value"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    tov_start = pst.isin(["after_live_ball_turnover", "after_dead_ball_turnover"]).to_numpy()

    poss = pd.DataFrame({
        "gid": gid_arr[valid_p], "is_h": (otid[valid_p] == htid[valid_p]).astype(np.int8), "pnum": pn[valid_p].astype(np.int32),
        "pts": np.where(sc_play[valid_p] & (tid[valid_p] == otid[valid_p]), sc_val[valid_p], 0.0),
        "is_tr": row_tr[valid_p].astype(np.int8), "is_pot": tov_start[valid_p].astype(np.int8),
    }).groupby(["gid", "is_h", "pnum"], sort=False, as_index=False).agg(pts=("pts", "sum"), is_tr=("is_tr", "max"), is_pot=("is_pot", "max"))
    tr_f, pts_f = poss["is_tr"].to_numpy(dtype=np.float64), poss["pts"].to_numpy(dtype=np.float64)
    poss["tr_poss"], poss["tr_pts"], poss["hc_poss"], poss["hc_pts"] = tr_f, tr_f * pts_f, 1.0 - tr_f, (1.0 - tr_f) * pts_f
    poss["pot_pts"], poss["tot_poss"] = poss["is_pot"].to_numpy(dtype=np.float64) * pts_f, 1.0
    g_poss = poss.groupby(["gid", "is_h"], sort=False)[["tr_poss", "tr_pts", "hc_poss", "hc_pts", "pot_pts", "tot_poss"]].sum()

    valid_t = (tid == htid) | (tid == atid)
    is_fg, is_mk = df["is_field_goal"].fillna(False).to_numpy(dtype=bool), df["is_made_shot"].fillna(False).to_numpy(dtype=bool)
    fgm, has_ast = is_fg & is_mk, df["athlete_id_2"].notna().to_numpy()
    is_pb = df["is_putback"].fillna(False).to_numpy(dtype=bool) if "is_putback" in df.columns else np.zeros(len(df), dtype=bool)
    is_ltov = df["is_turnover"].fillna(False).to_numpy(dtype=bool) & (df["is_live_ball_turnover"].fillna(False).to_numpy(dtype=bool) if "is_live_ball_turnover" in df.columns else np.zeros(len(df), dtype=bool))
    ax = np.abs(pd.to_numeric(df["coordinate_x_raw"], errors="coerce").fillna(25.0).to_numpy(dtype=np.float64) - 25.0)
    yc = pd.to_numeric(df["coordinate_y_raw"], errors="coerce").fillna(15.0).to_numpy(dtype=np.float64)
    sd_raw = pd.to_numeric(df["shot_distance"], errors="coerce").to_numpy(dtype=np.float64)
    sd = np.where(np.isnan(sd_raw), np.sqrt(ax * ax + yc * yc), sd_raw)
    is3 = is_fg & np.where(is_mk, sc_val == 3.0, (sd >= 23.75) | ((yc <= 9.0) & (ax >= 22.0)))
    merged = g_poss.join(pd.DataFrame({
        "gid": gid_arr[valid_t], "is_h": (tid[valid_t] == htid[valid_t]).astype(np.int8),
        "fgm": fgm[valid_t].astype(np.float64), "ast_fgm": (fgm[valid_t] & has_ast[valid_t]).astype(np.float64),
        "iso_fgm": (fgm[valid_t] & (~has_ast[valid_t]) & (~is_pb[valid_t]) & (~row_tr[valid_t])).astype(np.float64),
        "live_tov": is_ltov[valid_t].astype(np.float64),
        "hc_3m": (is3[valid_t] & is_mk[valid_t] & (~row_tr[valid_t])).astype(np.float64),
        "hc_3a": (is3[valid_t] & (~row_tr[valid_t])).astype(np.float64),
    }).groupby(["gid", "is_h"], sort=False).sum(), how="outer").fillna(0.0)

    out: Dict[str, Dict[str, float]] = {}
    for (gid, is_h), row in merged.iterrows():
        rec = out.setdefault(str(gid), {})
        pfx = "h_" if int(is_h) == 1 else "a_"
        for k in _PBP_STAT_KEYS:
            rec[pfx + k] = float(row[k])
    return out


def _load_all_pbp_stats(seasons: Sequence[int], valid_gids: set[str], raw_dir: Path = RAW_DATA_DIR) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for s in sorted(set(int(x) for x in seasons)):
        if s in PBP_SEASONS and (p := raw_dir / str(s) / f"play_by_play_{s}.parquet").is_file():
            out.update(_extract_pbp_season_stats(p, valid_gids))
    return out


class _ChronologicalContextState:
    """Strictly PIT (`< cur_date`) state machine for schedule, crowd, & PBP play-style."""

    def __init__(self, teams: List[str], geo: Dict[str, Dict[str, Any]], cfg: NBAContextConfig) -> None:
        self.teams, self.n, self.geo, self.cfg = sorted(teams), len(teams), geo, cfg
        self.idx = {t: i for i, t in enumerate(self.teams)}
        self.current_season: Optional[int] = None
        self.last_date: Optional[date] = None

        dim = 2 * self.n + 1
        # Half-court multi-RHS Ridge: col 0 = raw soft-capped, col 1 = opp-skill-aware 3P-luck regressed
        self.A_hc, self.B_hc, self.P_hc = np.zeros((dim, dim)), np.zeros((dim, 2)), np.zeros((dim, 2))
        self.P_hc[-1, :] = 2.0
        self.reg_hc = np.eye(dim) * cfg.hc_ridge_alpha
        self.reg_hc[-1, -1] = cfg.hca_ridge_alpha

        self.A_tr, self.B_tr, self.P_tr = np.zeros((dim, dim)), np.zeros((dim, 1)), np.zeros((dim, 1))
        self.P_tr[-1, 0] = 1.5
        self.reg_tr = np.eye(dim) * cfg.tr_ridge_alpha
        self.reg_tr[-1, -1] = cfg.hca_ridge_alpha

        self.hc_off, self.hc_def = np.zeros((self.n, 2)), np.zeros((self.n, 2))
        self.tr_off, self.tr_def = np.zeros(self.n), np.zeros(self.n)
        self.t_hc3m, self.t_hc3a = np.zeros(self.n), np.zeros(self.n)

        self.has_pbp_history = False
        self.lg = {k: 0.0 for k in ("hc_pts", "hc_poss", "tr_pts", "tr_poss", "tot_poss", "pot_pts", "live_tov", "fgm", "ast", "iso", "hc_3m", "hc_3a")}
        self.prev_lg = dict(_DEFAULTS)
        self.st = {k: np.zeros(self.n, dtype=np.float64) for k in _TEAM_ACCUM_KEYS}
        self.arena_cap = np.full(self.n, _DEFAULT_ARENA_CAP, dtype=np.float64)
        self.att_wsum, self.att_wt, self.att_seen = np.zeros(self.n), np.zeros(self.n), np.zeros(self.n, dtype=np.int32)
        self._reset_season_schedule()

    def _reset_season_schedule(self) -> None:
        self.last_game_date: Dict[str, Optional[date]] = {t: None for t in self.teams}
        self.last_venue: Dict[str, Optional[str]] = {t: None for t in self.teams}
        self.body_tz: Dict[str, float] = {t: float(self.geo.get(t, {}).get("tz_offset", -5.0)) for t in self.teams}
        self.recent_dates: Dict[str, Deque[date]] = {t: deque(maxlen=8) for t in self.teams}
        self.consec_road: Dict[str, int] = {t: 0 for t in self.teams}
        self.last_reg_meeting: Dict[Tuple[str, str], Tuple[date, str, float, str]] = {}

    def league_baselines(self) -> Dict[str, float]:
        g, pl = self.lg, self.prev_lg
        return {
            "hc_ortg": (100.0 * g["hc_pts"] / g["hc_poss"]) if g["hc_poss"] >= 800.0 else pl["hc_ortg"],
            "tr_ortg": (100.0 * g["tr_pts"] / g["tr_poss"]) if g["tr_poss"] >= 150.0 else pl["tr_ortg"],
            "tr_pts_rate": (100.0 * g["tr_pts"] / g["tot_poss"]) if g["tot_poss"] >= 1000.0 else pl["tr_pts_rate"],
            "tr_freq": (g["tr_poss"] / g["tot_poss"]) if g["tot_poss"] >= 1000.0 else pl["tr_freq"],
            "ast_rate": (g["ast"] / g["fgm"]) if g["fgm"] >= 400.0 else pl["ast_rate"],
            "iso_rate": (g["iso"] / g["fgm"]) if g["fgm"] >= 400.0 else pl["iso_rate"],
            "pot_rate": (100.0 * g["pot_pts"] / g["tot_poss"]) if g["tot_poss"] >= 1000.0 else pl["pot_rate"],
            "live_tov_rate": (100.0 * g["live_tov"] / g["tot_poss"]) if g["tot_poss"] >= 1000.0 else pl["live_tov_rate"],
            "hc_3p": (g["hc_3m"] / g["hc_3a"]) if g["hc_3a"] >= 400.0 else pl["hc_3p"],
        }

    def _solve_ridge(self) -> None:
        if not self.has_pbp_history:
            self.hc_off.fill(0.0); self.hc_def.fill(0.0); self.tr_off.fill(0.0); self.tr_def.fill(0.0)
            return
        n = self.n
        bh = np.linalg.solve(self.A_hc + self.reg_hc, self.B_hc + self.reg_hc @ self.P_hc)
        self.hc_off, self.hc_def = bh[:n] - bh[:n].mean(axis=0, keepdims=True), bh[n : 2 * n] - bh[n : 2 * n].mean(axis=0, keepdims=True)
        bt = np.linalg.solve(self.A_tr + self.reg_tr, self.B_tr + self.reg_tr @ self.P_tr)[:, 0]
        self.tr_off, self.tr_def = bt[:n] - bt[:n].mean(), bt[n : 2 * n] - bt[n : 2 * n].mean()

    def advance_to_date(self, season: int, cur_date: date) -> None:
        if self.current_season is None:
            self.current_season = season
            self._solve_ridge()
            return
        if season > self.current_season:
            self._solve_ridge(); self.prev_lg = self.league_baselines()
            n, rc, sc = self.n, self.cfg.prior_ridge_carry, self.cfg.prior_style_carry
            self.P_hc[:n], self.P_hc[n : 2 * n], self.P_hc[-1, :] = rc * self.hc_off, rc * self.hc_def, 2.0
            self.P_tr[:n, 0], self.P_tr[n : 2 * n, 0], self.P_tr[-1, 0] = rc * self.tr_off, rc * self.tr_def, 1.5
            for arr in (self.A_hc, self.B_hc, self.A_tr, self.B_tr, self.att_wsum, self.att_wt, self.att_seen):
                arr.fill(0)
            self.t_hc3m *= sc; self.t_hc3a *= sc
            self.lg = {k: v * sc for k, v in self.lg.items()}
            self.st = {k: v * sc for k, v in self.st.items()}
            self._reset_season_schedule()
            self.current_season, self.last_date = season, None
            self._solve_ridge()
            return
        if self.last_date is not None and (dt := (cur_date - self.last_date).days) > 0:
            gr = math.exp(-math.log(2.0) * float(dt) / self.cfg.ridge_half_life_days)
            gs = math.exp(-math.log(2.0) * float(dt) / self.cfg.style_half_life_days)
            gc = math.exp(-math.log(2.0) * float(dt) / self.cfg.crowd_half_life_days)
            self.A_hc *= gr; self.B_hc *= gr; self.A_tr *= gr; self.B_tr *= gr
            self.lg = {k: v * gs for k, v in self.lg.items()}
            self.st = {k: v * gs for k, v in self.st.items()}
            self.att_wsum *= gc; self.att_wt *= gc
        self._solve_ridge()

    def _effective_body_tz(self, team: str, cur_date: date) -> float:
        home_tz = float(self.geo.get(team, {}).get("tz_offset", -5.0))
        prev_d = self.last_game_date[team]
        if prev_d is None:
            return home_tz
        gap = max(1, (cur_date - prev_d).days)
        return home_tz if (gap >= 4 or (gap >= 2 and self.last_venue[team] == team)) else self.body_tz[team]

    def team_snapshot(self, team: str, cur_date: date) -> Dict[str, Any]:
        i, lg, prev_d, rd = self.idx[team], self.league_baselines(), self.last_game_date[team], self.recent_dates[team]
        rest_days = 3 if prev_d is None else max(0, min(7, (cur_date - prev_d).days - 1))
        cap = max(12000.0, float(self.arena_cap[i]))
        crowd_fill = max(0.0, min(1.08, (float(self.att_wsum[i]) / cap + 2.0 * _DEFAULT_CROWD_FILL) / (float(self.att_wt[i]) + 2.0)))

        out: Dict[str, Any] = {
            "rest_days": rest_days, "is_b2b": rest_days == 0,
            "is_3in4": sum(1 for d0 in rd if 1 <= (cur_date - d0).days <= 3) >= 2,
            "is_4in6": sum(1 for d0 in rd if 1 <= (cur_date - d0).days <= 5) >= 3,
            "last_venue": self.last_venue[team], "consec_road": self.consec_road[team],
            "body_tz": self._effective_body_tz(team, cur_date),
            "home_tz": float(self.geo.get(team, {}).get("tz_offset", -5.0)),
            "crowd_fill": crowd_fill, "has_pbp": self.has_pbp_history,
        }
        if not self.has_pbp_history:
            for k, lk in (
                ("hc_ortg", "hc_ortg"), ("hc_drtg", "hc_ortg"), ("hc_drtg_3adj", "hc_ortg"),
                ("hc_raw_ortg", "hc_ortg"), ("hc_raw_drtg", "hc_ortg"), ("tr_ortg", "tr_ortg"),
                ("tr_drtg", "tr_ortg"), ("tr_pts_rate", "tr_pts_rate"), ("opp_tr_pts_rate", "tr_pts_rate"),
                ("tr_freq", "tr_freq"), ("ast_rate", "ast_rate"), ("opp_ast_rate", "ast_rate"),
                ("iso_rate", "iso_rate"), ("pot_rate", "pot_rate"), ("opp_pot_rate", "pot_rate"),
                ("live_tov_rate", "live_tov_rate"),
            ):
                out[k] = lg[lk]
            return out

        s, c = self.st, self.cfg
        phc, ptr, past, ppot = c.prior_poss_hc, c.prior_poss_tr, c.prior_fgm_ast, c.prior_poss_pot
        out.update({
            "hc_ortg": lg["hc_ortg"] + float(self.hc_off[i, 0]), "hc_drtg": lg["hc_ortg"] + float(self.hc_def[i, 0]),
            "hc_drtg_3adj": lg["hc_ortg"] + float(self.hc_def[i, 1]),
            "hc_raw_ortg": 100.0 * (s["hc_pts"][i] + 0.01 * phc * lg["hc_ortg"]) / (s["hc_poss"][i] + phc),
            "hc_raw_drtg": 100.0 * (s["opp_hc_pts"][i] + 0.01 * phc * lg["hc_ortg"]) / (s["opp_hc_poss"][i] + phc),
            "tr_ortg": lg["tr_ortg"] + float(self.tr_off[i]), "tr_drtg": lg["tr_ortg"] + float(self.tr_def[i]),
            "tr_pts_rate": 100.0 * (s["tr_pts"][i] + 0.01 * ptr * lg["tr_pts_rate"]) / (s["tot_poss"][i] + ptr),
            "opp_tr_pts_rate": 100.0 * (s["opp_tr_pts"][i] + 0.01 * ptr * lg["tr_pts_rate"]) / (s["opp_tot_poss"][i] + ptr),
            "tr_freq": (s["tr_poss"][i] + ptr * lg["tr_freq"]) / (s["tot_poss"][i] + ptr),
            "ast_rate": (s["ast"][i] + past * lg["ast_rate"]) / (s["fgm"][i] + past),
            "opp_ast_rate": (s["opp_ast"][i] + past * lg["ast_rate"]) / (s["opp_fgm"][i] + past),
            "iso_rate": (s["iso"][i] + past * lg["iso_rate"]) / (s["fgm"][i] + past),
            "pot_rate": 100.0 * (s["pot_pts"][i] + 0.01 * ppot * lg["pot_rate"]) / (s["tot_poss"][i] + ppot),
            "opp_pot_rate": 100.0 * (s["opp_pot_pts"][i] + 0.01 * ppot * lg["pot_rate"]) / (s["opp_tot_poss"][i] + ppot),
            "live_tov_rate": 100.0 * (s["live_tov"][i] + 0.01 * ppot * lg["live_tov_rate"]) / (s["tot_poss"][i] + ppot),
        })
        return out

    def emit_matchup_features(
        self, h_team: str, a_team: str, cur_date: date, season_type: int, is_neutral: bool, sched: Dict[str, float]
    ) -> Dict[str, float]:
        """Compute strictly PIT (`< cur_date`) context & play-style features for one game."""
        hs, as_, lg = self.team_snapshot(h_team, cur_date), self.team_snapshot(a_team, cur_date), self.league_baselines()
        is_home = 0.0 if is_neutral else 1.0
        rest_diff = float(max(-3, min(3, hs["rest_days"] - as_["rest_days"])))
        h_b2b, a_b2b = bool(hs["is_b2b"]), bool(as_["is_b2b"])
        b2b_diff = (1.0 if h_b2b else 0.0) - (1.0 if a_b2b else 0.0)
        is_nat = float(sched.get("is_national_tv", 0.0))

        is_bb = bb_win = bb_mar = bb_sv_win = 0.0
        if season_type == 2:
            pair = (h_team, a_team) if h_team < a_team else (a_team, h_team)
            prev_m = self.last_reg_meeting.get(pair)
            if prev_m is not None and 1 <= (cur_date - prev_m[0]).days <= self.cfg.baseball_max_days:
                is_bb = 1.0
                bb_win = 1.0 if prev_m[1] == h_team else -1.0
                bb_mar = float(max(-25.0, min(25.0, prev_m[2] if h_team == pair[0] else -prev_m[2])))
                bb_sv_win = bb_win if ((not is_neutral) and prev_m[3] == h_team) else 0.0

        h_road_b2b = 1.0 if (h_b2b and hs["last_venue"] is not None and hs["last_venue"] != h_team) else 0.0
        a_road_b2b = 1.0 if (a_b2b and (not is_neutral or (as_["last_venue"] is not None and as_["last_venue"] != a_team))) else 0.0
        tonight_v = None if is_neutral else h_team
        h_flew = 1.0 if (h_b2b and hs["last_venue"] is not None and hs["last_venue"] != tonight_v) else 0.0
        a_flew = 1.0 if (a_b2b and as_["last_venue"] is not None and as_["last_venue"] != tonight_v) else 0.0

        # Extra consecutive road games beyond game 1 of a trip (0 on 1-game road stop, antisymmetric on neutral!)
        h_extra_rt = float(min(6, hs["consec_road"])) if is_neutral else 0.0
        a_extra_rt = float(min(6, as_["consec_road"]))
        if is_neutral:
            e2w_d = w2e_d = 0.0
        else:
            v_tz = float(self.geo.get(h_team, {}).get("tz_offset", -5.0))
            e2w_d = max(0.0, hs["body_tz"] - v_tz) - max(0.0, as_["body_tz"] - v_tz)
            w2e_d = max(0.0, v_tz - hs["body_tz"]) - max(0.0, v_tz - as_["body_tz"])

        is_early = float(sched.get("tip_hour_et", 19.5)) < self.cfg.early_tip_et_hour
        early_w = (1.0 if (is_early and hs["home_tz"] <= self.cfg.west_tz_threshold) else 0.0) - (
            1.0 if (is_early and as_["home_tz"] <= self.cfg.west_tz_threshold) else 0.0
        )
        is_cup = float(sched.get("is_nba_cup", 0.0))

        out: Dict[str, float] = {
            "is_national_tv": is_nat, "nat_tv_hca": is_nat * is_home,
            "nat_tv_x_b2b_diff": is_nat * b2b_diff, "nat_tv_x_rest_diff": is_nat * rest_diff,
            "is_reg_baseball": is_bb, "reg_baseball_prev_win": bb_win,
            "reg_baseball_prev_margin": bb_mar, "reg_baseball_same_venue_win": bb_sv_win,
            "road_b2b_home": h_road_b2b, "road_b2b_away": a_road_b2b,
            "road_b2b_diff": h_road_b2b - a_road_b2b, "travel_b2b_diff": h_flew - a_flew,
            "is_3in4_diff": (1.0 if hs["is_3in4"] else 0.0) - (1.0 if as_["is_3in4"] else 0.0),
            "is_4in6_diff": (1.0 if hs["is_4in6"] else 0.0) - (1.0 if as_["is_4in6"] else 0.0),
            "road_trip_len_diff": h_extra_rt - a_extra_rt,
            "prev_road_trip_diff": float(min(7, hs["consec_road"]) - min(7, as_["consec_road"])),
            "home_return_from_roadtrip": 1.0 if ((not is_neutral) and hs["consec_road"] >= 3) else 0.0,
            "east_to_west_tz_jetlag": e2w_d, "west_to_east_tz_jetlag": w2e_d,
            "early_tip_west_team_flag": early_w,
            "is_nba_cup": is_cup, "nba_cup_hca": is_cup * is_home,
            "crowd_fill_hca": (hs["crowd_fill"] - _DEFAULT_CROWD_FILL) * is_home,
        }

        if hs["has_pbp"] and as_["has_pbp"]:
            hc_o, hc_d, hc_d3 = hs["hc_ortg"] - as_["hc_ortg"], hs["hc_drtg"] - as_["hc_drtg"], hs["hc_drtg_3adj"] - as_["hc_drtg_3adj"]
            tr_pr, otr_pr = hs["tr_pts_rate"] - as_["tr_pts_rate"], hs["opp_tr_pts_rate"] - as_["opp_tr_pts_rate"]
            pot, opot = hs["pot_rate"] - as_["pot_rate"], hs["opp_pot_rate"] - as_["opp_pot_rate"]
            out.update({
                "halfcourt_ortg_diff": hc_o, "halfcourt_drtg_diff": hc_d, "halfcourt_net_diff": hc_o - hc_d,
                "halfcourt_drtg_3adj_diff": hc_d3, "halfcourt_net_3adj_diff": hc_o - hc_d3,
                "halfcourt_raw_ortg_diff": hs["hc_raw_ortg"] - as_["hc_raw_ortg"],
                "halfcourt_raw_drtg_diff": hs["hc_raw_drtg"] - as_["hc_raw_drtg"],
                "trans_pts_rate_diff": tr_pr, "opp_trans_pts_rate_diff": otr_pr, "trans_net_pts_rate_diff": tr_pr - otr_pr,
                "trans_freq_diff": hs["tr_freq"] - as_["tr_freq"],
                "trans_ortg_diff": hs["tr_ortg"] - as_["tr_ortg"], "trans_drtg_diff": hs["tr_drtg"] - as_["tr_drtg"],
                "trans_style_collision": (hs["tr_freq"] - lg["tr_freq"]) * (as_["opp_tr_pts_rate"] - lg["tr_pts_rate"])
                - (as_["tr_freq"] - lg["tr_freq"]) * (hs["opp_tr_pts_rate"] - lg["tr_pts_rate"]),
                "ast_fg_rate_diff": hs["ast_rate"] - as_["ast_rate"],
                "opp_ast_fg_rate_diff": hs["opp_ast_rate"] - as_["opp_ast_rate"],
                "iso_unassisted_rate_diff": hs["iso_rate"] - as_["iso_rate"],
                "pts_off_tov_diff": pot, "opp_pts_off_tov_diff": opot, "pts_off_tov_net_diff": pot - opot,
                "live_tov_rate_diff": hs["live_tov_rate"] - as_["live_tov_rate"],
                "tov_style_collision": (hs["pot_rate"] - lg["pot_rate"]) * (as_["live_tov_rate"] - lg["live_tov_rate"])
                - (as_["pot_rate"] - lg["pot_rate"]) * (hs["live_tov_rate"] - lg["live_tov_rate"]),
            })
        else:
            for grp in ("pbp_halfcourt", "pbp_transition", "pbp_shot_creation", "pbp_turnovers"):
                for k in CONTEXT_FEATURE_GROUPS[grp]:
                    out[k] = 0.0
        return out

    def ingest_date_games(
        self, cur_date: date, day_rows: List[Any],
        sched_lookup: Dict[str, Dict[str, float]], pbp_lookup: Dict[str, Dict[str, float]],
    ) -> None:
        """Ingest outcomes, attendance, schedule state & PBP strictly AFTER emitting `cur_date`."""
        lg = self.league_baselines()
        lg_hc, lg_tr, lg_3p, cap, att_p, n = (
            lg["hc_ortg"], lg["tr_ortg"], lg["hc_3p"], self.cfg.margin_soft_cap, self.cfg.team_hc3p_prior_att, self.n
        )
        for row in day_rows:
            gid, h_team, a_team = str(row.game_id), str(row.home_team), str(row.away_team)
            hi, ai, is_neutral, stype = self.idx[h_team], self.idx[a_team], bool(row.is_neutral), int(row.season_type)
            hca_sign = 0.0 if is_neutral else 1.0

            self.last_game_date[h_team] = self.last_game_date[a_team] = cur_date
            self.recent_dates[h_team].append(cur_date); self.recent_dates[a_team].append(cur_date)
            self.last_venue[h_team] = self.last_venue[a_team] = (None if is_neutral else h_team)
            if is_neutral:
                self.consec_road[h_team] += 1; self.consec_road[a_team] += 1
            else:
                self.consec_road[h_team] = 0; self.consec_road[a_team] += 1
                self.body_tz[h_team] = self.body_tz[a_team] = float(self.geo.get(h_team, {}).get("tz_offset", -5.0))

            if stype == 2:
                margin = float(row.margin_home)
                pair = (h_team, a_team) if h_team < a_team else (a_team, h_team)
                self.last_reg_meeting[pair] = (
                    cur_date, h_team if margin > 0.0 else a_team,
                    margin if h_team == pair[0] else -margin, "" if is_neutral else h_team,
                )
                if not is_neutral:
                    att = float(sched_lookup.get(gid, {}).get("attendance", 0.0))
                    cur_avg = (self.att_wsum[hi] / self.att_wt[hi]) if self.att_wt[hi] > 0.2 else 0.0
                    if att > 0.0:
                        if att >= 12000.0 and att > self.arena_cap[hi]:
                            self.arena_cap[hi] = min(23000.0, att)
                        self.att_wsum[hi] += att; self.att_wt[hi] += 1.0; self.att_seen[hi] += 1
                    elif self.att_seen[hi] == 0 or cur_avg < 5000.0:
                        self.att_wt[hi] += 1.0; self.att_seen[hi] += 1

            pbp = pbp_lookup.get(gid)
            if pbp is None or pbp.get("h_hc_poss", 0.0) < 20.0 or pbp.get("a_hc_poss", 0.0) < 20.0:
                continue
            self.has_pbp_history = True
            h_hcp, a_hcp = pbp["h_hc_poss"], pbp["a_hc_poss"]
            h_hcpts, a_hcpts = pbp["h_hc_pts"], pbp["a_hc_pts"]
            h3m, h3a, a3m, a3a = pbp.get("h_hc_3m", 0.0), pbp.get("h_hc_3a", 0.0), pbp.get("a_hc_3m", 0.0), pbp.get("a_hc_3a", 0.0)

            def _hc_pair(p1: float, p2: float) -> Tuple[float, float]:
                r1, r2 = 100.0 * p1 / h_hcp, 100.0 * p2 / a_hcp
                sh = 0.5 * (_soft_cap_delta(r1 - r2, cap) - (r1 - r2))
                return r1 + sh, r2 - sh

            o0_h, o0_a = _hc_pair(h_hcpts, a_hcpts)
            e3_h = (self.t_hc3m[hi] + att_p * lg_3p) / (self.t_hc3a[hi] + att_p)
            e3_a = (self.t_hc3m[ai] + att_p * lg_3p) / (self.t_hc3a[ai] + att_p)
            o1_h, o1_a = _hc_pair(h_hcpts - 3.0 * (h3m - h3a * e3_h), a_hcpts - 3.0 * (a3m - a3a * e3_a))
            rank1_od_update(
                self.A_hc, self.B_hc, hi, ai, n, hca_sign, 0.5 * (h_hcp + a_hcp) / 100.0,
                np.array([o0_h - lg_hc, o1_h - lg_hc]), np.array([o0_a - lg_hc, o1_a - lg_hc]),
            )
            self.t_hc3m[hi] += h3m; self.t_hc3a[hi] += h3a; self.t_hc3m[ai] += a3m; self.t_hc3a[ai] += a3a

            h_trp, a_trp = pbp.get("h_tr_poss", 0.0), pbp.get("a_tr_poss", 0.0)
            h_trpts, a_trpts = pbp.get("h_tr_pts", 0.0), pbp.get("a_tr_pts", 0.0)
            if h_trp >= 3.0 and a_trp >= 3.0:
                rank1_od_update(
                    self.A_tr, self.B_tr, hi, ai, n, hca_sign, 0.5 * (h_trp + a_trp) / 20.0,
                    np.array([float(np.clip(100.0 * h_trpts / h_trp, 40.0, 210.0)) - lg_tr]),
                    np.array([float(np.clip(100.0 * a_trpts / a_trp, 40.0, 210.0)) - lg_tr]),
                )

            s = self.st
            for lg_k, pk in (
                ("hc_pts", "hc_pts"), ("hc_poss", "hc_poss"), ("tr_pts", "tr_pts"), ("tr_poss", "tr_poss"),
                ("tot_poss", "tot_poss"), ("pot_pts", "pot_pts"), ("live_tov", "live_tov"),
                ("fgm", "fgm"), ("ast", "ast_fgm"), ("iso", "iso_fgm"), ("hc_3m", "hc_3m"), ("hc_3a", "hc_3a"),
            ):
                hv, av = pbp.get("h_" + pk, 0.0), pbp.get("a_" + pk, 0.0)
                self.lg[lg_k] += hv + av
                if lg_k in s:
                    s[lg_k][hi] += hv; s[lg_k][ai] += av
                opp_k = "opp_" + lg_k
                if opp_k in s:
                    s[opp_k][ai] += hv; s[opp_k][hi] += av
        self.last_date = cur_date


def _run_chronological(
    games_df: pd.DataFrame, cfg: NBAContextConfig, raw_dir: Path,
    sched_lookup: Optional[Dict[str, Dict[str, float]]] = None,
    pbp_lookup: Optional[Dict[str, Dict[str, float]]] = None,
    emit_rows: bool = True,
) -> Tuple[List[Dict[str, Any]], _ChronologicalContextState, Optional[date]]:
    geo = load_arenas_geo()
    st_keep = [2, 3] if cfg.include_prior_playoffs else [2]
    ordered = games_df[games_df["season_type"].isin(st_keep)].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)) | set(geo.keys()))
    state = _ChronologicalContextState(teams, geo, cfg)
    if ordered.empty:
        return [], state, None
    seasons = sorted(int(s) for s in ordered["season"].unique())
    valid_gids = set(ordered["game_id"].astype(str).tolist())
    sched_lookup = _load_schedule_context(seasons, valid_gids, raw_dir=raw_dir) if sched_lookup is None else sched_lookup
    pbp_lookup = _load_all_pbp_stats(seasons, valid_gids, raw_dir=raw_dir) if pbp_lookup is None else pbp_lookup

    records: List[Dict[str, Any]] = []
    last_d: Optional[date] = None
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str = str(game_date)
        cur_date = _parse_iso_date(date_str)
        day_rows = list(grp.itertuples(index=False))
        state.advance_to_date(max(int(r.season) for r in day_rows), cur_date)
        if emit_rows:
            for row in day_rows:
                gid = str(row.game_id)
                feats = state.emit_matchup_features(str(row.home_team), str(row.away_team), cur_date, int(row.season_type), bool(row.is_neutral), sched_lookup.get(gid, {}))
                records.append({"game_id": gid, "season": int(row.season), "season_type": int(row.season_type), "game_date": date_str, "home_team": str(row.home_team), "away_team": str(row.away_team), "is_neutral": bool(row.is_neutral), **feats})
        state.ingest_date_games(cur_date, day_rows, sched_lookup, pbp_lookup)
        last_d = cur_date
    return records, state, last_d


def build_pit_nba_context(
    games_df: Optional[pd.DataFrame] = None, *, config: Optional[NBAContextConfig] = None, raw_dir: Path = RAW_DATA_DIR,
    cache_path: Optional[Path] = DEFAULT_CONTEXT_CACHE, use_cache: bool = True, save_cache: bool = True,
    sched_lookup: Optional[Dict[str, Dict[str, float]]] = None, pbp_lookup: Optional[Dict[str, Dict[str, float]]] = None,
) -> pd.DataFrame:
    """Build (or load cached) strictly PIT (`game_date < d`) NBA context & play-style table."""
    if use_cache and cache_path is not None and cache_path.is_file() and games_df is None and sched_lookup is None and pbp_lookup is None:
        return pd.read_parquet(cache_path)
    gdf = pd.read_parquet(raw_dir / "canonical_games.parquet") if games_df is None else games_df
    records, _, _ = _run_chronological(gdf, config or NBAContextConfig(), raw_dir, sched_lookup=sched_lookup, pbp_lookup=pbp_lookup, emit_rows=True)
    out_df = pd.DataFrame(records)
    if save_cache and cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".parquet.tmp")
        out_df.to_parquet(tmp, index=False); tmp.replace(cache_path)
    return out_df


def export_latest_team_context(
    season: int = 2027, *, games_df: Optional[pd.DataFrame] = None,
    as_of_date: Optional[str] = None, config: Optional[NBAContextConfig] = None, raw_dir: Path = RAW_DATA_DIR,
) -> Dict[str, Any]:
    """Export exact live per-team PIT context & play-style scalars for live serving parity."""
    cfg = config or NBAContextConfig()
    if games_df is None:
        games_df = pd.read_parquet(raw_dir / "canonical_games.parquet")
    g_sub = games_df[games_df["game_date"].astype(str) < str(as_of_date)].copy() if as_of_date else games_df
    _, state, last_d = _run_chronological(g_sub, cfg, raw_dir, emit_rows=False)
    target_d = _parse_iso_date(as_of_date) if as_of_date is not None else (last_d or date.today())
    state.advance_to_date(int(season), target_d)

    _ROUND_MAP = (
        ("body_tz", "body_tz", 2), ("home_tz", "home_tz", 2), ("crowd_fill", "crowd_fill", 5),
        ("halfcourt_ortg", "hc_ortg", 4), ("halfcourt_drtg", "hc_drtg", 4), ("halfcourt_drtg_3adj", "hc_drtg_3adj", 4),
        ("trans_ortg", "tr_ortg", 4), ("trans_drtg", "tr_drtg", 4), ("trans_pts_rate", "tr_pts_rate", 4),
        ("opp_trans_pts_rate", "opp_tr_pts_rate", 4), ("trans_freq", "tr_freq", 5), ("ast_fg_rate", "ast_rate", 5),
        ("opp_ast_fg_rate", "opp_ast_rate", 5), ("iso_unassisted_rate", "iso_rate", 5),
        ("pts_off_tov_rate", "pot_rate", 4), ("opp_pts_off_tov_rate", "opp_pot_rate", 4), ("live_tov_rate", "live_tov_rate", 4),
    )
    teams_out: Dict[str, Dict[str, Any]] = {}
    for tid in state.teams:
        ts = state.team_snapshot(tid, target_d)
        rec: Dict[str, Any] = {
            "last_game_date": str(state.last_game_date[tid]) if state.last_game_date[tid] else None,
            "last_venue": ts["last_venue"], "rest_days": int(ts["rest_days"]),
            "is_b2b": bool(ts["is_b2b"]), "is_3in4": bool(ts["is_3in4"]), "is_4in6": bool(ts["is_4in6"]),
            "consec_road": int(ts["consec_road"]),
            "halfcourt_net": round(float(ts["hc_ortg"] - ts["hc_drtg"]), 4),
            "halfcourt_net_3adj": round(float(ts["hc_ortg"] - ts["hc_drtg_3adj"]), 4),
        }
        for out_k, in_k, nd in _ROUND_MAP:
            rec[out_k] = round(float(ts[in_k]), nd)
        teams_out[tid] = rec
    recent_meetings = {
        f"{p[0]}__{p[1]}": {"date": str(v[0]), "winner": v[1], "margin_first_minus_second": round(float(v[2]), 1), "home": v[3]}
        for p, v in state.last_reg_meeting.items() if (target_d - v[0]).days <= cfg.baseball_max_days
    }
    return {
        "season": int(season), "as_of_date": str(target_d),
        "league_baselines": {k: round(float(v), 5) for k, v in state.league_baselines().items()},
        "recent_meetings": recent_meetings, "teams": teams_out,
    }


def verify_zero_leakage(cut_date: str = "2025-02-01", *, raw_dir: Path = RAW_DATA_DIR) -> Dict[str, Any]:
    """Verify bit-for-bit zero leakage by mutating outcomes/attendance/PBP on & after `cut_date`."""
    games_df = pd.read_parquet(raw_dir / "canonical_games.parquet")
    sub = games_df[games_df["season"].isin([2024, 2025])].copy().reset_index(drop=True)
    gids = set(sub["game_id"].astype(str).tolist())
    sched_base = _load_schedule_context([2024, 2025], gids, raw_dir=raw_dir)
    pbp_base = _load_all_pbp_stats([2024, 2025], gids, raw_dir=raw_dir)
    df_a = build_pit_nba_context(sub, raw_dir=raw_dir, cache_path=None, use_cache=False, save_cache=False, sched_lookup=sched_base, pbp_lookup=pbp_base)

    rng, sub_mut = np.random.default_rng(42), sub.copy()
    m_ge = sub_mut["game_date"].astype(str) >= str(cut_date)
    n_mut = int(m_ge.sum())
    hs_m = rng.integers(60, 170, size=n_mut).astype(sub_mut["home_score"].dtype)
    as_m = rng.integers(60, 170, size=n_mut).astype(sub_mut["away_score"].dtype)
    sub_mut.loc[m_ge, "home_score"], sub_mut.loc[m_ge, "away_score"] = hs_m, as_m
    sub_mut.loc[m_ge, "margin_home"] = (hs_m - as_m).astype(sub_mut["margin_home"].dtype)
    sub_mut.loc[m_ge, "home_win"] = (hs_m > as_m).astype(sub_mut["home_win"].dtype)
    ge_gids = set(sub_mut.loc[m_ge, "game_id"].astype(str).tolist())
    sched_mut = {g: ({**v, "attendance": float(rng.integers(0, 22000))} if g in ge_gids else v) for g, v in sched_base.items()}
    pbp_mut = {g: ({k: float(val * rng.uniform(0.2, 2.5) + rng.uniform(0.0, 25.0)) for k, val in v.items()} if g in ge_gids else v) for g, v in pbp_base.items()}
    df_b = build_pit_nba_context(sub_mut, raw_dir=raw_dir, cache_path=None, use_cache=False, save_cache=False, sched_lookup=sched_mut, pbp_lookup=pbp_mut)

    cols = list(ALL_CONTEXT_FEATURES)
    keep, fut = df_a["game_date"].astype(str) <= str(cut_date), df_a["game_date"].astype(str) > str(cut_date)
    max_diff = float(np.max(np.abs(df_a.loc[keep, cols].to_numpy(dtype=np.float64) - df_b.loc[keep, cols].to_numpy(dtype=np.float64))))
    fut_diff = float(np.max(np.abs(df_a.loc[fut, cols].to_numpy(dtype=np.float64) - df_b.loc[fut, cols].to_numpy(dtype=np.float64))))
    return {
        "cut_date": cut_date, "checked_rows_le_cut": int(keep.sum()), "mutated_rows_ge_cut": n_mut,
        "max_abs_diff": max_diff, "future_mutation_effect": round(fut_diff, 4), "passed": max_diff == 0.0 and fut_diff > 1.0,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build & verify PIT NBA Context feature cache.")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--verify-leakage", action="store_true")
    parser.add_argument("--export-season", type=int, default=2027)
    args = parser.parse_args(argv)
    df = build_pit_nba_context(use_cache=not args.rebuild, save_cache=True)
    print(f"Built/loaded pit_nba_context: shape={df.shape}, seasons={int(df['season'].min())}..{int(df['season'].max())}")
    if args.verify_leakage:
        chk = verify_zero_leakage()
        print("Zero-leakage test:", chk)
        if not chk["passed"]:
            return 1
    snap = export_latest_team_context(season=args.export_season)
    top_hc = sorted(snap["teams"].items(), key=lambda kv: kv[1]["halfcourt_net_3adj"], reverse=True)[:5]
    print(f"Latest {args.export_season} context ({snap['as_of_date']}): top-5 3P-Adj HC Net = " + ", ".join(f"{t.upper()}({v['halfcourt_net_3adj']:+.2f})" for t, v in top_hc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
