"""Strictly zero-leakage Point-in-Time (PIT) Non-Garbage-Time Efficiency,
Career-FT%/3P% Active-Roster Shooting Skill, Predictive Four-Factors Skill-MOV
(from taajcheema/four_factors thesis), and Four-Factors Matchup Collisions (`v7b`).

Every feature emitted for a game on date `d` uses ONLY completed games, box scores,
and play-by-play stints strictly before `d` (`game_date < d`), enforced structurally
by a lockstep two-phase chronological state machine:
  1. Emit pre-game PIT features for all games on date `d` from state `< d`.
  2. Ingest outcomes from date `d` strictly after Step 1 completes.
  3. Re-estimate Four-Factors -> MOV (`lmMOV`) structural weights strictly from
     completed seasons `< current_season` (ZERO future season leakage).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ml.features_pit_helpers import REPO_ROOT, _parse_iso_date, _soft_cap_delta, load_arenas_geo, rank1_od_update
from ml.player_impact_helpers import INJURY_WEIGHTS, absence_probability, resolve_live_injury_map
from ml.shot_quality_pit import DEFAULT_SHOT_QUALITY_CACHE, build_pit_shot_quality_table

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_FOUR_FACTORS_CACHE = RAW_DATA_DIR / "pit_four_factors_v7.parquet"
DEFAULT_STINTS_PATH = RAW_DATA_DIR / "pbp_stints_2019_2027.parquet"

# Strictly CV-locked (2021-2025, 5/5 seasons + early/late + sign stability) Track 2 v7b upgrades
V7B_REPLACEMENTS: Dict[str, str] = {"adj_ortg_diff": "non_gt_adj_ortg_diff"}
V7B_ADDITIONS: Tuple[str, ...] = ("roster_true_ft_skill_diff",)
_DEFAULT_THESIS_W: Tuple[float, float, float, float] = (150.0, -135.0, 48.0, 29.0)


@dataclass(frozen=True)
class FourFactorsV7Config:
    """Hyperparameters for strictly PIT v7b Non-GT Efficiency & Four-Factors engine."""

    ridge_alpha: float = 10.0
    hca_ridge_alpha: float = 1.0
    pace_ridge_alpha: float = 10.0
    decay_half_life_days: float = 70.0
    profile_half_life_days: float = 65.0
    prior_season_carry: float = 0.38
    prior_pace_carry: float = 0.55
    profile_season_carry: float = 0.45
    margin_soft_cap: float = 14.0
    huber_delta: float = 12.0
    prior_fga_ftr: float = 300.0
    prior_poss_pf: float = 350.0
    prior_poss_tov: float = 350.0
    prior_orb_chances: float = 200.0
    prior_skill_3p_fga: float = 700.0
    prior_skill_mid_fga: float = 500.0
    zreg_mid_weight: float = 0.45
    career_season_carry: float = 0.92
    eb_k_ft: float = 100.0
    eb_k_3r: float = 150.0
    eb_k_3p: float = 600.0
    eb_k_min_rate: float = 250.0
    eb_a_ft_to_3p: float = 0.14
    eb_a_3r_to_3p: float = 0.04
    roster_prior_wt: float = 4.0
    include_prior_playoffs: bool = True


def aggregate_stints_non_gt(stints_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Aggregate 5v5 PBP stints per game into exact non-GT & CTG-filtered pts/poss/3PT."""
    if stints_df is None or stints_df.empty:
        return {}
    p = stints_df["period"].to_numpy()
    ss = stints_df["start_sec"].to_numpy()
    sd = np.abs(stints_df["score_diff_start"].to_numpy())
    is_gt = stints_df["is_garbage_time"].to_numpy(dtype=bool)
    ctg_gt = is_gt | (
        (p == 4)
        & (
            ((ss <= 720.0) & (sd >= 25.0))
            | ((ss <= 540.0) & (sd >= 20.0))
            | ((ss <= 360.0) & (sd >= 16.0))
            | ((ss <= 180.0) & (sd >= 12.0))
        )
    )
    ng, cng = (~is_gt).astype(np.float64), (~ctg_gt).astype(np.float64)
    hp, ap = stints_df["home_pts"].to_numpy(dtype=np.float64), stints_df["away_pts"].to_numpy(dtype=np.float64)
    po = 0.5 * (stints_df["home_poss"].to_numpy(dtype=np.float64) + stints_df["away_poss"].to_numpy(dtype=np.float64))
    h3m, h3a = stints_df["home_fg3m"].to_numpy(dtype=np.float64), stints_df["home_fg3a"].to_numpy(dtype=np.float64)
    a3m, a3a = stints_df["away_fg3m"].to_numpy(dtype=np.float64), stints_df["away_fg3a"].to_numpy(dtype=np.float64)

    agg = pd.DataFrame({
        "game_id": stints_df["game_id"].astype(str).to_numpy(),
        "tot_hp": hp, "tot_ap": ap, "tot_po": po,
        "ng_hp": ng * hp, "ng_ap": ng * ap, "ng_po": ng * po,
        "cng_hp": cng * hp, "cng_ap": cng * ap, "cng_po": cng * po,
        "cng_h3m": cng * h3m, "cng_h3a": cng * h3a, "cng_a3m": cng * a3m, "cng_a3a": cng * a3a,
    }).groupby("game_id", sort=False).sum()
    cols, vals, gids = list(agg.columns), agg.to_numpy(dtype=np.float64), agg.index.tolist()
    return {gids[i]: {cols[j]: float(vals[i, j]) for j in range(len(cols))} for i in range(len(gids))}


def _prepare_pbox_shooting_by_date(
    player_box_df: Optional[pd.DataFrame],
) -> Dict[str, Dict[Tuple[str, str], List[Tuple[str, str, float, float, float, float, float, float, bool]]]]:
    if player_box_df is None or player_box_df.empty:
        return {}
    pb = player_box_df[player_box_df["season_type"].isin([2, 3])]
    dates, gids, tids, pids = pb["game_date"].astype(str).tolist(), pb["game_id"].astype(str).tolist(), pb["team_id"].astype(str).tolist(), pb["player_id"].astype(str).tolist()
    pnames = pb["player_name"].astype(str).tolist() if "player_name" in pb.columns else [""] * len(dates)
    mins, fga, fg3m, fg3a, ftm, fta = (pb[c].to_numpy(dtype=np.float64) for c in ("minutes", "fga", "fg3m", "fg3a", "ftm", "fta"))
    dnp = pb["did_not_play"].astype(bool).to_numpy()
    out: Dict[str, Dict[Tuple[str, str], List[Tuple[str, str, float, float, float, float, float, float, bool]]]] = {}
    for i in range(len(dates)):
        out.setdefault(dates[i], {}).setdefault((gids[i], tids[i]), []).append(
            (pids[i], pnames[i], float(mins[i]), float(fga[i]), float(fg3m[i]), float(fg3a[i]), float(ftm[i]), float(fta[i]), bool(dnp[i]))
        )
    return out


class _PlayerShootState:
    __slots__ = ("pid", "name", "tid", "last_s", "car_ftm", "car_fta", "car_3m", "car_3a", "car_fga", "car_min",
                 "prior_mpg", "prior_gp", "prior_team", "ewma_mpg", "s_gp", "s_min", "last_seq", "dnp_last", "last_played_min")

    def __init__(self, pid: str, name: str, tid: str, season: int) -> None:
        self.pid, self.name, self.tid, self.last_s = pid, name, tid, season
        self.car_ftm = self.car_fta = self.car_3m = self.car_3a = self.car_fga = self.car_min = 0.0
        self.prior_mpg = self.ewma_mpg = self.s_min = self.last_played_min = 0.0
        self.prior_gp = self.s_gp = 0
        self.prior_team, self.last_seq, self.dnp_last = "", -1, False


class _ChronologicalRosterShootingState:
    """Strictly PIT (`game_date < d`) career FT%/3P% Empirical Bayes active-roster tracker."""

    def __init__(self, cfg: FourFactorsV7Config) -> None:
        self.cfg = cfg
        self.players: Dict[str, _PlayerShootState] = {}
        self.team_rosters: Dict[str, set[str]] = {}
        self.team_seq: Dict[Tuple[int, str], int] = {}
        self.lg = {"ftm": 0.0, "fta": 0.0, "m3": 0.0, "a3": 0.0, "fga": 0.0, "min": 0.0}
        self.cur_season: Optional[int] = None

    def advance_season(self, max_season: int) -> None:
        if self.cur_season is None:
            self.cur_season = max_season
            return
        if max_season <= self.cur_season:
            return
        c_dec = self.cfg.career_season_carry
        for ps in self.players.values():
            if ps.last_s == self.cur_season and ps.s_gp > 0:
                ps.prior_mpg, ps.prior_gp, ps.prior_team = ps.s_min / ps.s_gp, ps.s_gp, ps.tid
            elif ps.last_s < self.cur_season:
                ps.prior_gp, ps.prior_mpg = int(ps.prior_gp * 0.5), ps.prior_mpg * 0.85
            ps.car_ftm *= c_dec; ps.car_fta *= c_dec; ps.car_3m *= c_dec; ps.car_3a *= c_dec; ps.car_fga *= c_dec; ps.car_min *= c_dec
            ps.s_gp, ps.s_min, ps.last_played_min, ps.last_seq, ps.dnp_last = 0, 0.0, 0.0, -1, False
        for k in self.lg:
            self.lg[k] *= 0.50
        self.cur_season = max_season

    def league_rates(self) -> Tuple[float, float, float, float, float]:
        lg = self.lg
        return (
            lg["ftm"] / lg["fta"] if lg["fta"] >= 1000.0 else 0.770,
            lg["m3"] / lg["a3"] if lg["a3"] >= 1000.0 else 0.355,
            lg["a3"] / lg["fga"] if lg["fga"] >= 2000.0 else 0.350,
            lg["a3"] / lg["min"] if lg["min"] >= 5000.0 else 0.130,
            lg["fta"] / lg["min"] if lg["min"] >= 5000.0 else 0.095,
        )

    def team_snapshot(self, season: int, tid: str, *, live_injuries: Optional[List[Dict[str, Any]]] = None) -> Dict[str, float]:
        cfg = self.cfg
        lg_ft, lg_3p, lg_3r, lg_3pm, lg_ftpm = self.league_rates()
        pids_t = self.team_rosters.get(tid)
        if not pids_t:
            return {"roster_true_ft_skill": lg_ft, "roster_true_3p_skill": lg_3p, "roster_true_3p_pts100": 0.0, "roster_3p_inj_delta": 0.0, "lg_ft_shoot": lg_ft, "lg_3p_shoot": lg_3p}

        by_pid, by_name = resolve_live_injury_map(live_injuries)
        use_live, seq = live_injuries is not None, self.team_seq.get((season, tid), 0)
        w_fta = num_ft = w_3a_act = num_3p_act = w_3a_full = num_3p_full = 0.0
        for pid in pids_t:
            ps = self.players[pid]
            if ps.last_s == season and ps.s_gp > 0:
                missed = max(0, seq - ps.last_seq)
                base_mpg = ps.s_min / ps.s_gp
                exp_m = 0.65 * base_mpg + 0.35 * ps.ewma_mpg if ps.ewma_mpg > 0.0 else base_mpg
                if use_live:
                    inj_hit = by_pid.get(pid) or by_name.get(ps.name.strip().lower())
                    p_abs = float(INJURY_WEIGHTS.get(inj_hit[0], 0.35)) if inj_hit is not None else (
                        absence_probability(missed, ps.dnp_last, ps.last_played_min, exp_m, ps.s_gp, True, True) if missed >= 5 else 0.0
                    )
                else:
                    p_abs = absence_probability(missed, ps.dnp_last, ps.last_played_min, exp_m, ps.s_gp, True, True)
                p_act = max(0.0, min(1.0, 1.0 - p_abs))
            elif ps.prior_gp >= 10 and seq <= 5 and ps.prior_team == tid:
                exp_m, p_act = ps.prior_mpg * (0.45 ** seq), 0.85
            else:
                continue
            if exp_m < 4.0:
                continue
            ft_hat = (ps.car_ftm + cfg.eb_k_ft * lg_ft) / (ps.car_fta + cfg.eb_k_ft)
            r3_hat = (ps.car_3a + cfg.eb_k_3r * lg_3r) / (ps.car_fga + cfg.eb_k_3r)
            mu_3p = lg_3p + cfg.eb_a_ft_to_3p * (ft_hat - lg_ft) + cfg.eb_a_3r_to_3p * (r3_hat - lg_3r)
            true_3p = 0.55 * ((ps.car_3m + cfg.eb_k_3p * mu_3p) / (ps.car_3a + cfg.eb_k_3p)) + 0.45 * mu_3p
            pa3_pm = (ps.car_3a + cfg.eb_k_min_rate * lg_3pm) / (ps.car_min + cfg.eb_k_min_rate)
            fta_pm = (ps.car_fta + cfg.eb_k_min_rate * lg_ftpm) / (ps.car_min + cfg.eb_k_min_rate)
            w3_f, w3_a, wf_a = exp_m * pa3_pm, p_act * exp_m * pa3_pm, p_act * exp_m * fta_pm
            w_3a_full += w3_f; num_3p_full += w3_f * true_3p
            w_3a_act += w3_a; num_3p_act += w3_a * true_3p
            w_fta += wf_a; num_ft += wf_a * ft_hat

        pw = cfg.roster_prior_wt
        r_ft, r_3p = (num_ft + pw * lg_ft) / (w_fta + pw), (num_3p_act + pw * lg_3p) / (w_3a_act + pw)
        r_3p_full = (num_3p_full + pw * lg_3p) / (w_3a_full + pw)
        exp_3pa_g = max(18.0, min(55.0, w_3a_act)) if w_3a_act > 10.0 else 33.0
        return {
            "roster_true_ft_skill": r_ft, "roster_true_3p_skill": r_3p,
            "roster_true_3p_pts100": 3.0 * exp_3pa_g * (r_3p - lg_3p),
            "roster_3p_inj_delta": r_3p - r_3p_full, "lg_ft_shoot": lg_ft, "lg_3p_shoot": lg_3p,
        }

    def ingest_date(self, day_rows: List[Any], day_pb: Dict[Tuple[str, str], List[Tuple[Any, ...]]]) -> None:
        for r in day_rows:
            s, gid = int(r.season), str(r.game_id)
            for tid in (str(r.home_team), str(r.away_team)):
                self.team_seq[(s, tid)] = self.team_seq.get((s, tid), 0) + 1
                c_seq = self.team_seq[(s, tid)]
                played, dnp_set = set(), set()
                for pid, pname, mv, fgav, m3v, a3v, ftmv, ftav, is_dnp in day_pb.get((gid, tid), []):
                    if not is_dnp and mv > 0.0:
                        played.add(pid)
                        ps = self.players.get(pid)
                        if ps is None:
                            ps = _PlayerShootState(pid, pname, tid, s)
                            self.players[pid] = ps
                            self.team_rosters.setdefault(tid, set()).add(pid)
                        else:
                            if ps.tid != tid:
                                if (old_s := self.team_rosters.get(ps.tid)) is not None:
                                    old_s.discard(pid)
                                ps.tid = tid
                                self.team_rosters.setdefault(tid, set()).add(pid)
                                if ps.last_s == s and ps.s_gp > 0:
                                    ps.prior_mpg, ps.prior_gp, ps.s_gp, ps.s_min = ps.s_min / ps.s_gp, max(ps.prior_gp, ps.s_gp), 0, 0.0
                            ps.name, ps.last_s = pname or ps.name, s
                        ps.car_ftm += ftmv; ps.car_fta += ftav; ps.car_3m += m3v; ps.car_3a += a3v; ps.car_fga += fgav; ps.car_min += mv
                        ps.s_gp += 1; ps.s_min += mv; ps.last_played_min, ps.last_seq, ps.dnp_last = mv, c_seq, False
                        ps.ewma_mpg = mv if ps.ewma_mpg <= 0.0 else (0.86 * ps.ewma_mpg + 0.14 * mv)
                        self.lg["ftm"] += ftmv; self.lg["fta"] += ftav; self.lg["m3"] += m3v; self.lg["a3"] += a3v; self.lg["fga"] += fgav; self.lg["min"] += mv
                    elif is_dnp:
                        dnp_set.add(pid)
                        if (psd := self.players.get(pid)) is not None:
                            if psd.tid != tid:
                                if (old_s := self.team_rosters.get(psd.tid)) is not None:
                                    old_s.discard(pid)
                                psd.tid = tid; self.team_rosters.setdefault(tid, set()).add(pid)
                            psd.dnp_last = True
                for pr in self.team_rosters.get(tid, ()):
                    if pr not in played and pr not in dnp_set and (psr := self.players.get(pr)) is not None:
                        psr.dnp_last = False


def _build_sq_home_lookup(sq_df: Optional[pd.DataFrame]) -> Dict[str, Dict[str, float]]:
    if sq_df is None or sq_df.empty:
        return {}
    sq_h = sq_df[sq_df["is_home"] == 1].copy()
    sq_h["game_id"] = sq_h["game_id"].astype(str)
    cols = [
        "fga", "opp_fga", "fg_pts", "opp_fg_pts", "x_fg_pts", "opp_x_fg_pts",
        "c3_fgm", "atb3_fgm", "c3_x_fgm", "atb3_x_fgm", "fg3a", "opp_c3_fgm", "opp_atb3_fgm", "opp_c3_x_fgm", "opp_atb3_x_fgm", "opp_fg3a",
        "paint_fgm", "mid_fgm", "paint_x_fgm", "mid_x_fgm", "paint_fga", "mid_fga",
        "opp_paint_fgm", "opp_mid_fgm", "opp_paint_x_fgm", "opp_mid_x_fgm", "opp_paint_fga", "opp_mid_fga",
    ]
    avail = [c for c in cols if c in sq_h.columns]
    vals, gids = sq_h[avail].to_numpy(dtype=np.float64), sq_h["game_id"].tolist()
    return {gids[i]: {avail[j]: float(vals[i, j]) for j in range(len(avail))} for i in range(len(gids))}


class _ChronologicalFourFactorsV7State:
    """Strictly PIT (`game_date < d`) state machine for Non-GT Efficiency, Skill Four Factors & Collisions."""

    # 15 RHS: 0:full_cap14, 1:non_gt_ctg_uncap, 2:non_gt_raw_uncap, 3:non_gt_w15_uncap, 4:non_gt_cap14,
    # 5:non_gt_3reg_cap14, 6:non_gt_zreg_uncap, 7:adj_efg, 8:adj_xefg, 9:adj_efg_3reg,
    # 10:adj_tov, 11:adj_orb, 12:adj_ftr, 13:adj_ftf, 14:adj_pf_rate
    _N_RHS = 15
    _ACC_KEYS: Tuple[str, ...] = ("fga", "opp_fga", "fta", "opp_fta", "pf", "opp_pf", "tov", "tov_d", "opp_tov", "opp_tov_d", "orb", "orb_d", "opp_orb", "opp_orb_d", "fg3m", "fg3a", "poss")
    _SK_KEYS: Tuple[str, ...] = ("c3_fgm", "atb3_fgm", "c3_x_fgm", "atb3_x_fgm", "fg3a", "paint_fgm", "mid_fgm", "paint_x_fgm", "mid_x_fgm", "pm_fga", "box_3m", "box_3a", "fga_s")
    _TM_S_KEYS: Tuple[str, ...] = ("pts", "opp_pts", "poss", "fgm", "fga", "fg3m", "ftm", "fta", "orb", "drb", "tov", "opp_fgm", "opp_fga", "opp_fg3m", "opp_ftm", "opp_fta", "opp_orb", "opp_drb", "opp_tov")

    def __init__(self, teams: List[str], cfg: FourFactorsV7Config) -> None:
        self.cfg, self.teams = cfg, sorted(teams)
        self.n = len(self.teams)
        self.idx = {t: i for i, t in enumerate(self.teams)}
        self.current_season: Optional[int] = None
        self.last_date: Optional[date] = None

        dim = 2 * self.n + 1
        self.A_s, self.B_s, self.P_s = np.zeros((dim, dim)), np.zeros((dim, self._N_RHS)), np.zeros((dim, self._N_RHS))
        self.P_s[-1, :7] = 2.0
        self.A_h, self.B_h, self.P_h = np.zeros((dim, dim)), np.zeros((dim, 2)), np.zeros((dim, 2))
        self.P_h[-1, :] = 2.0
        self.A_pace, self.b_pace, self.prior_pace = np.zeros((self.n, self.n)), np.zeros(self.n), np.zeros(self.n)

        self.reg_s = np.eye(dim) * cfg.ridge_alpha; self.reg_s[-1, -1] = cfg.hca_ridge_alpha
        self.reg_p = np.eye(self.n) * cfg.pace_ridge_alpha
        self.off_s, self.def_s = np.zeros((self.n, self._N_RHS)), np.zeros((self.n, self._N_RHS))
        self.off_h, self.def_h, self.hca_h = np.zeros((self.n, 2)), np.zeros((self.n, 2)), np.full(2, 2.0)
        self.pace_eff = np.zeros(self.n)

        self.acc = {k: np.zeros(self.n, dtype=np.float64) for k in self._ACC_KEYS}
        self.sk_acc = {k: np.zeros(self.n, dtype=np.float64) for k in self._SK_KEYS}
        self.lg_w = {k: 0.0 for k in ("ortg_w", "poss_w", "pace_w", "pace_n", "efg_n", "xefg_n", "fga", "tov", "tov_d", "orb", "orb_d", "fta", "ftm", "pf", "cposs", "m3", "a3")}
        self.prev_lg = {"ortg": 112.0, "pace": 100.0, "efg": 0.530, "xefg": 0.530, "tov": 0.128, "orb": 0.235, "ftr": 0.245, "ftf": 0.190, "pf": 0.200, "3p": 0.355, "ft": 0.775}
        self.season_ff_rows: List[Tuple[int, float, float, float, float, float]] = []
        self.tm_s_acc: Dict[str, Dict[str, float]] = {}
        self.thesis_w = np.array(_DEFAULT_THESIS_W, dtype=np.float64)
        self.shoot = _ChronologicalRosterShootingState(cfg)

    def _fit_thesis_w_past(self, cur_s: int) -> np.ndarray:
        past = [x for x in self.season_ff_rows if x[0] < cur_s]
        if len(past) < 30:
            return np.array(_DEFAULT_THESIS_W, dtype=np.float64)
        arr = np.array(past, dtype=np.float64)
        return np.asarray(np.linalg.lstsq(arr[:, 1:5], arr[:, 5], rcond=None)[0], dtype=np.float64)

    def _solve(self) -> None:
        n = self.n
        bs = np.linalg.solve(self.A_s + self.reg_s, self.B_s + self.reg_s @ self.P_s)
        self.off_s, self.def_s = bs[:n] - bs[:n].mean(axis=0, keepdims=True), bs[n : 2 * n] - bs[n : 2 * n].mean(axis=0, keepdims=True)
        bh = np.linalg.solve(self.A_h + self.reg_s, self.B_h + self.reg_s @ self.P_h)
        self.off_h, self.def_h, self.hca_h = bh[:n] - bh[:n].mean(axis=0, keepdims=True), bh[n : 2 * n] - bh[n : 2 * n].mean(axis=0, keepdims=True), bh[-1].copy()
        bp = np.linalg.solve(self.A_pace + self.reg_p, self.b_pace + self.reg_p @ self.prior_pace)
        self.pace_eff = bp - np.mean(bp)

    def league_baselines(self) -> Dict[str, float]:
        w, p = self.lg_w, self.prev_lg
        lg_ft_sh, lg_3p_sh, _, _, _ = self.shoot.league_rates()
        return {
            "lg_ortg": w["ortg_w"] / w["poss_w"] if w["poss_w"] >= 200.0 else p["ortg"],
            "lg_pace": w["pace_w"] / w["pace_n"] if w["pace_n"] >= 5.0 else p["pace"],
            "lg_efg": w["efg_n"] / (2.0 * w["fga"]) if w["fga"] >= 1000.0 else p["efg"],
            "lg_xefg": w["xefg_n"] / (2.0 * w["fga"]) if w["fga"] >= 1000.0 else p["xefg"],
            "lg_tov": w["tov"] / w["tov_d"] if w["tov_d"] >= 1000.0 else p["tov"],
            "lg_orb": w["orb"] / w["orb_d"] if w["orb_d"] >= 1000.0 else p["orb"],
            "lg_ftr": w["fta"] / w["fga"] if w["fga"] >= 1000.0 else p["ftr"],
            "lg_ftf": w["ftm"] / w["fga"] if w["fga"] >= 1000.0 else p["ftf"],
            "lg_pf": w["pf"] / w["cposs"] if w["cposs"] >= 1000.0 else p["pf"],
            "lg_3p": w["m3"] / w["a3"] if w["a3"] >= 500.0 else p["3p"],
            "lg_ft": w["ftm"] / w["fta"] if w["fta"] >= 500.0 else p["ft"],
            "lg_ft_shoot": lg_ft_sh, "lg_3p_shoot": lg_3p_sh,
        }

    def advance_to_date(self, season: int, cur_date: date) -> None:
        self.shoot.advance_season(season)
        if self.current_season is None:
            self.current_season = season
            self.thesis_w = self._fit_thesis_w_past(season)
            self._solve()
            return
        if season > self.current_season:
            for d in self.tm_s_acc.values():
                if d["poss"] > 500.0 and d["fga"] > 100.0 and d["opp_fga"] > 100.0:
                    efg_d = (d["fgm"] + 0.5 * d["fg3m"]) / d["fga"] - (d["opp_fgm"] + 0.5 * d["opp_fg3m"]) / d["opp_fga"]
                    tov_d = d["tov"] / (d["fga"] + 0.44 * d["fta"] + d["tov"]) - d["opp_tov"] / (d["opp_fga"] + 0.44 * d["opp_fta"] + d["opp_tov"])
                    orb_d = d["orb"] / (d["orb"] + d["opp_drb"]) - d["opp_orb"] / (d["opp_orb"] + d["drb"])
                    ftf_d = d["ftm"] / d["fga"] - d["opp_ftm"] / d["opp_fga"]
                    self.season_ff_rows.append((self.current_season, efg_d, tov_d, orb_d, ftf_d, 100.0 * (d["pts"] - d["opp_pts"]) / d["poss"]))
            self.tm_s_acc.clear()
            self._solve()
            lb = self.league_baselines()
            for k in list(self.prev_lg):
                if f"lg_{k}" in lb:
                    self.prev_lg[k] = lb[f"lg_{k}"]
            c, n = self.cfg.prior_season_carry, self.n
            self.P_s[:n], self.P_s[n : 2 * n], self.P_s[-1, :7], self.P_s[-1, 7:] = c * self.off_s, c * self.def_s, 2.0, 0.0
            self.P_h[:n], self.P_h[n : 2 * n], self.P_h[-1, :] = c * self.off_h, c * self.def_h, 2.0
            self.prior_pace = self.cfg.prior_pace_carry * self.pace_eff
            for mat in (self.A_s, self.B_s, self.A_h, self.B_h, self.A_pace, self.b_pace):
                mat.fill(0.0)
            for k in self.lg_w:
                self.lg_w[k] = 0.0
            sc = self.cfg.profile_season_carry
            for d_map in (self.acc, self.sk_acc):
                for k in d_map:
                    d_map[k] *= sc
            self.current_season, self.last_date = season, None
            self.thesis_w = self._fit_thesis_w_past(season)
            self._solve()
            return
        if self.last_date is not None and (dt := (cur_date - self.last_date).days) > 0:
            gs = math.exp(-math.log(2.0) * float(dt) / self.cfg.decay_half_life_days)
            gp = math.exp(-math.log(2.0) * float(dt) / self.cfg.profile_half_life_days)
            self.A_s *= gs; self.B_s *= gs; self.A_h *= gs; self.B_h *= gs; self.A_pace *= gs; self.b_pace *= gs
            for k in self.lg_w:
                self.lg_w[k] *= gs
            for k in self.acc:
                self.acc[k] *= gp
        self._solve()

    def team_snapshot(self, season: int, team: str, *, live_injuries: Optional[List[Dict[str, Any]]] = None) -> Dict[str, float]:
        i, cfg, lg = self.idx[team], self.cfg, self.league_baselines()
        sh = self.shoot.team_snapshot(season, team, live_injuries=live_injuries)
        w_efg, w_tov, w_orb, w_ftf = (float(self.thesis_w[j]) for j in range(4))
        a = self.acc

        ftr_off = (float(a["fta"][i]) + cfg.prior_fga_ftr * lg["lg_ftr"]) / (float(a["fga"][i]) + cfg.prior_fga_ftr)
        opp_ftr_def = (float(a["opp_fta"][i]) + cfg.prior_fga_ftr * lg["lg_ftr"]) / (float(a["opp_fga"][i]) + cfg.prior_fga_ftr)
        pf_rate_def = (float(a["pf"][i]) + cfg.prior_poss_pf * lg["lg_pf"]) / (float(a["poss"][i]) + cfg.prior_poss_pf)
        tov_off = (float(a["tov"][i]) + cfg.prior_poss_tov * lg["lg_tov"]) / (float(a["tov_d"][i]) + cfg.prior_poss_tov)
        opp_tov_def = (float(a["opp_tov"][i]) + cfg.prior_poss_tov * lg["lg_tov"]) / (float(a["opp_tov_d"][i]) + cfg.prior_poss_tov)
        orb_off = (float(a["orb"][i]) + cfg.prior_orb_chances * lg["lg_orb"]) / (float(a["orb_d"][i]) + cfg.prior_orb_chances)
        opp_orb_def = (float(a["opp_orb"][i]) + cfg.prior_orb_chances * lg["lg_orb"]) / (float(a["opp_orb_d"][i]) + cfg.prior_orb_chances)

        three_r = (float(self.sk_acc["box_3a"][i]) + 400.0 * 0.37) / (float(self.sk_acc["fga_s"][i]) + 400.0)
        rec_3p = (float(a["fg3m"][i]) + 150.0 * sh["roster_true_3p_skill"]) / (float(a["fg3a"][i]) + 150.0)

        adj_efg_o, adj_efg3_d = float(self.off_s[i, 7]) / 100.0, float(self.def_s[i, 9]) / 100.0
        adj_xefg_o, adj_xefg_d = float(self.off_s[i, 8]) / 100.0, float(self.def_s[i, 8]) / 100.0
        adj_tov_o, adj_tov_d = float(self.off_s[i, 10]) / 100.0, float(self.def_s[i, 10]) / 100.0
        adj_orb_o, adj_orb_d = float(self.off_s[i, 11]) / 100.0, float(self.def_s[i, 11]) / 100.0
        adj_ftr_o, adj_ftr_d = float(self.off_s[i, 12]) / 100.0, float(self.def_s[i, 12]) / 100.0

        sk_efg_o = adj_xefg_o + 1.5 * three_r * (sh["roster_true_3p_skill"] - sh["lg_3p_shoot"])
        sk_efg_d = adj_xefg_d
        sk_ftf_o = adj_ftr_o * lg["lg_ft"] + lg["lg_ftr"] * (sh["roster_true_ft_skill"] - sh["lg_ft_shoot"])
        sk_ftf_d = adj_ftr_d * lg["lg_ft"]

        ff_efg_pts, ff_tov_pts = w_efg * (sk_efg_o - sk_efg_d), w_tov * (adj_tov_o - adj_tov_d)
        ff_orb_pts, ff_ftf_pts = w_orb * (adj_orb_o - adj_orb_d), w_ftf * (sk_ftf_o - sk_ftf_d)
        ff_sk_o = w_efg * sk_efg_o + w_tov * adj_tov_o + w_orb * adj_orb_o + w_ftf * sk_ftf_o
        ff_sk_d = w_efg * sk_efg_d + w_tov * adj_tov_d + w_orb * adj_orb_d + w_ftf * sk_ftf_d
        ff_sk_mov, ff_nonshoot = ff_sk_o - ff_sk_d, ff_tov_pts + ff_orb_pts + ff_ftf_pts
        ff_asym = w_efg * (adj_efg_o - adj_efg3_d) + ff_nonshoot
        full_o, full_d, ng_o, ng_d = float(self.off_s[i, 0]), float(self.def_s[i, 0]), float(self.off_s[i, 1]), float(self.def_s[i, 1])

        return {
            "full_adj_ortg": full_o, "full_adj_drtg": full_d, "full_adj_net": full_o - full_d,
            "non_gt_adj_ortg": ng_o, "non_gt_adj_drtg": ng_d, "non_gt_adj_net": ng_o - ng_d,
            "non_gt_raw_ortg": float(self.off_s[i, 2]), "non_gt_raw_net": float(self.off_s[i, 2] - self.def_s[i, 2]),
            "non_gt_w15_ortg": float(self.off_s[i, 3]), "non_gt_w15_net": float(self.off_s[i, 3] - self.def_s[i, 3]),
            "non_gt_cap14_ortg": float(self.off_s[i, 4]), "non_gt_cap14_net": float(self.off_s[i, 4] - self.def_s[i, 4]),
            "non_gt_adj_drtg_3reg": float(self.def_s[i, 5]), "non_gt_adj_net_3reg": float(self.off_s[i, 5] - self.def_s[i, 5]),
            "non_gt_zreg_drtg": float(self.def_s[i, 6]),
            "huber_adj_ortg": float(self.off_h[i, 0]), "huber_adj_drtg": float(self.def_h[i, 0]), "huber_adj_net": float(self.off_h[i, 0] - self.def_h[i, 0]),
            "huber_ng_ortg": float(self.off_h[i, 1]), "huber_ng_net": float(self.off_h[i, 1] - self.def_h[i, 1]),
            "gt_ortg_noise": full_o - ng_o, "gt_net_noise": (full_o - full_d) - (ng_o - ng_d),
            "roster_true_ft_skill": sh["roster_true_ft_skill"], "roster_true_3p_skill": sh["roster_true_3p_skill"],
            "roster_true_3p_pts100": sh["roster_true_3p_pts100"], "roster_3p_luck_resid": rec_3p - sh["roster_true_3p_skill"],
            "roster_3p_inj_delta": sh["roster_3p_inj_delta"],
            "skill_off_efg": sk_efg_o, "skill_def_efg": sk_efg_d, "adj_off_xefg": adj_xefg_o, "adj_def_xefg": adj_xefg_d,
            "adj_off_tov": adj_tov_o, "adj_def_tov": adj_tov_d, "adj_off_orb": adj_orb_o, "adj_def_orb": adj_orb_d,
            "adj_off_ftr": adj_ftr_o, "adj_def_ftr": adj_ftr_d, "skill_off_ftf": sk_ftf_o, "skill_def_ftf": sk_ftf_d,
            "ff_skill_mov": ff_sk_mov, "ff_skill_ortg": ff_sk_o, "ff_skill_drtg": ff_sk_d,
            "ff_asym_skill_mov": ff_asym, "ff_nonshoot_mov": ff_nonshoot, "mov_ff_luck_resid": (full_o - full_d) - ff_sk_mov,
            "ff_efg_pts100": ff_efg_pts, "ff_tov_pts100": ff_tov_pts, "ff_orb_pts100": ff_orb_pts, "ff_ftf_pts100": ff_ftf_pts,
            "ftr_off": ftr_off, "opp_ftr_def": opp_ftr_def, "pf_rate_def": pf_rate_def,
            "tov_off": tov_off, "opp_tov_def": opp_tov_def, "orb_off": orb_off, "opp_orb_def": opp_orb_def, "pace_eff": float(self.pace_eff[i]),
        }

    def ingest_date_games(
        self, cur_date: date, day_rows: List[Any], st_map: Dict[str, Dict[str, float]],
        sq_map: Dict[str, Dict[str, float]], day_pb: Dict[Tuple[str, str], List[Tuple[Any, ...]]],
    ) -> None:
        n, cfg, lg = self.n, self.cfg, self.league_baselines()
        cap, lo = cfg.margin_soft_cap, lg["lg_ortg"]
        for row in day_rows:
            gid = str(row.game_id)
            hi, ai = self.idx[str(row.home_team)], self.idx[str(row.away_team)]
            hca_sign = 0.0 if bool(row.is_neutral) else 1.0
            poss = float(np.clip(0.5 * (float(row.home_poss_est) + float(row.away_poss_est)), 65.0, 145.0))
            wt, hp, ap = poss / 100.0, float(row.home_score), float(row.away_score)

            def _co(p1: float, p2: float, po: float, c_val: float) -> Tuple[float, float]:
                if c_val >= 90.0:
                    return 100.0 * p1 / po, 100.0 * p2 / po
                sh_c = 0.5 * (_soft_cap_delta(p1 - p2, c_val) - (p1 - p2))
                return 100.0 * (p1 + sh_c) / po, 100.0 * (p2 - sh_c) / po

            o0_h, o0_a = _co(hp, ap, poss, cap)
            o_un_h, o_un_a = 100.0 * hp / poss, 100.0 * ap / poss
            st, sq, sk = st_map.get(gid), sq_map.get(gid), self.sk_acc
            e3_h = (sk["box_3m"][hi] + cfg.prior_skill_3p_fga * lg["lg_3p"]) / (sk["box_3a"][hi] + cfg.prior_skill_3p_fga)
            e3_a = (sk["box_3m"][ai] + cfg.prior_skill_3p_fga * lg["lg_3p"]) / (sk["box_3a"][ai] + cfg.prior_skill_3p_fga)
            h_3l_box = 3.0 * (float(row.home_fg3m) - float(row.home_fg3a) * e3_h)
            a_3l_box = 3.0 * (float(row.away_fg3m) - float(row.away_fg3a) * e3_a)

            if sq is not None:
                h3_sk = (sk["c3_fgm"][hi] + sk["atb3_fgm"][hi] - sk["c3_x_fgm"][hi] - sk["atb3_x_fgm"][hi]) / (sk["fg3a"][hi] + cfg.prior_skill_3p_fga)
                a3_sk = (sk["c3_fgm"][ai] + sk["atb3_fgm"][ai] - sk["c3_x_fgm"][ai] - sk["atb3_x_fgm"][ai]) / (sk["fg3a"][ai] + cfg.prior_skill_3p_fga)
                hm_sk = (sk["paint_fgm"][hi] + sk["mid_fgm"][hi] - sk["paint_x_fgm"][hi] - sk["mid_x_fgm"][hi]) / (sk["pm_fga"][hi] + cfg.prior_skill_mid_fga)
                am_sk = (sk["paint_fgm"][ai] + sk["mid_fgm"][ai] - sk["paint_x_fgm"][ai] - sk["mid_x_fgm"][ai]) / (sk["pm_fga"][ai] + cfg.prior_skill_mid_fga)
                h_zl = 3.0 * ((sq["c3_fgm"] + sq["atb3_fgm"]) - (sq["c3_x_fgm"] + sq["atb3_x_fgm"]) - sq["fg3a"] * h3_sk) + cfg.zreg_mid_weight * 2.0 * ((sq["paint_fgm"] + sq["mid_fgm"]) - (sq["paint_x_fgm"] + sq["mid_x_fgm"]) - (sq["paint_fga"] + sq["mid_fga"]) * hm_sk)
                a_zl = 3.0 * ((sq["opp_c3_fgm"] + sq["opp_atb3_fgm"]) - (sq["opp_c3_x_fgm"] + sq["opp_atb3_x_fgm"]) - sq["opp_fg3a"] * a3_sk) + cfg.zreg_mid_weight * 2.0 * ((sq["opp_paint_fgm"] + sq["opp_mid_fgm"]) - (sq["opp_paint_x_fgm"] + sq["opp_mid_x_fgm"]) - (sq["opp_paint_fga"] + sq["opp_mid_fga"]) * am_sk)
            else:
                h_zl, a_zl = h_3l_box, a_3l_box

            if st is not None and st["tot_po"] >= 50.0 and st["cng_po"] >= 40.0:
                ng_f, cng_f = st["ng_po"] / st["tot_po"], st["cng_po"] / st["tot_po"]
                ng_bp, cng_bp = max(45.0, poss * ng_f), max(45.0, poss * cng_f)
                o1_h, o1_a = _co(st["cng_hp"], st["cng_ap"], cng_bp, 99.0)
                o2_h, o2_a = _co(st["ng_hp"], st["ng_ap"], ng_bp, 99.0)
                w15_bp = max(45.0, poss * (cng_f + 0.15 * (1.0 - cng_f)))
                o3_h, o3_a = _co(st["cng_hp"] + 0.15 * (st["tot_hp"] - st["cng_hp"]), st["cng_ap"] + 0.15 * (st["tot_ap"] - st["cng_ap"]), w15_bp, 99.0)
                o4_h, o4_a = _co(st["cng_hp"], st["cng_ap"], cng_bp, cap)
                o5_h, o5_a = _co(st["cng_hp"] - 3.0 * (st["cng_h3m"] - st["cng_h3a"] * e3_h), st["cng_ap"] - 3.0 * (st["cng_a3m"] - st["cng_a3a"] * e3_a), cng_bp, cap)
                o6_h, o6_a = _co(st["cng_hp"] - cng_f * h_zl, st["cng_ap"] - cng_f * a_zl, cng_bp, 99.0)
            else:
                o1_h, o1_a, o2_h, o2_a, o3_h, o3_a, o4_h, o4_a = o_un_h, o_un_a, o_un_h, o_un_a, o_un_h, o_un_a, o0_h, o0_a
                o5_h, o5_a = _co(hp - h_3l_box, ap - a_3l_box, poss, cap)
                o6_h, o6_a = _co(hp - h_zl, ap - a_zl, poss, 99.0)

            h_fga, a_fga = max(1.0, float(row.home_fga)), max(1.0, float(row.away_fga))
            h_efg, a_efg = (float(row.home_fgm) + 0.5 * float(row.home_fg3m)) / h_fga, (float(row.away_fgm) + 0.5 * float(row.away_fg3m)) / a_fga
            h_efg3, a_efg3 = h_efg - 0.5 * h_3l_box / h_fga, a_efg - 0.5 * a_3l_box / a_fga
            h_xefg, a_xefg = (sq["x_fg_pts"] / (2.0 * sq["fga"]), sq["opp_x_fg_pts"] / (2.0 * sq["opp_fga"])) if (sq is not None and sq["fga"] > 10.0 and sq["opp_fga"] > 10.0) else (h_efg3, a_efg3)

            h_td, a_td = h_fga + 0.44 * float(row.home_fta) + float(row.home_tov), a_fga + 0.44 * float(row.away_fta) + float(row.away_tov)
            h_tp, a_tp = float(row.home_tov) / max(1.0, h_td), float(row.away_tov) / max(1.0, a_td)
            h_od, a_od = float(row.home_orb) + float(row.away_drb), float(row.away_orb) + float(row.home_drb)
            h_op, a_op = float(row.home_orb) / max(1.0, h_od), float(row.away_orb) / max(1.0, a_od)
            h_ftr, a_ftr, h_ftf, a_ftf = float(row.home_fta) / h_fga, float(row.away_fta) / a_fga, float(row.home_ftm) / h_fga, float(row.away_ftm) / a_fga
            h_pfd, a_pfd = float(row.away_pf) / poss, float(row.home_pf) / poss

            yh = np.array([o0_h - lo, o1_h - lo, o2_h - lo, o3_h - lo, o4_h - lo, o5_h - lo, o6_h - lo,
                           100.0 * (h_efg - lg["lg_efg"]), 100.0 * (h_xefg - lg["lg_xefg"]), 100.0 * (h_efg3 - lg["lg_efg"]),
                           100.0 * (h_tp - lg["lg_tov"]), 100.0 * (h_op - lg["lg_orb"]), 100.0 * (h_ftr - lg["lg_ftr"]), 100.0 * (h_ftf - lg["lg_ftf"]), 100.0 * (h_pfd - lg["lg_pf"])])
            ya = np.array([o0_a - lo, o1_a - lo, o2_a - lo, o3_a - lo, o4_a - lo, o5_a - lo, o6_a - lo,
                           100.0 * (a_efg - lg["lg_efg"]), 100.0 * (a_xefg - lg["lg_xefg"]), 100.0 * (a_efg3 - lg["lg_efg"]),
                           100.0 * (a_tp - lg["lg_tov"]), 100.0 * (a_op - lg["lg_orb"]), 100.0 * (a_ftr - lg["lg_ftr"]), 100.0 * (a_ftf - lg["lg_ftf"]), 100.0 * (a_pfd - lg["lg_pf"])])
            rank1_od_update(self.A_s, self.B_s, hi, ai, n, hca_sign, wt, yh, ya)

            exp_mh = (self.off_h[hi, 1] - self.def_h[hi, 1]) - (self.off_h[ai, 1] - self.def_h[ai, 1]) + hca_sign * self.hca_h[1]
            wh = wt * min(1.0, cfg.huber_delta / max(1e-6, abs((o1_h - o1_a) - exp_mh)))
            rank1_od_update(self.A_h, self.B_h, hi, ai, n, hca_sign, wh, np.array([o_un_h - lo, o1_h - lo]), np.array([o_un_a - lo, o1_a - lo]))

            yp = poss - lg["lg_pace"]
            self.A_pace[hi, hi] += 0.25; self.A_pace[ai, ai] += 0.25; self.A_pace[hi, ai] += 0.25; self.A_pace[ai, hi] += 0.25
            self.b_pace[hi] += 0.5 * yp; self.b_pace[ai] += 0.5 * yp

            w = self.lg_w
            w["ortg_w"] += hp + ap; w["poss_w"] += 2.0 * wt; w["pace_w"] += poss; w["pace_n"] += 1.0
            w["efg_n"] += 2.0 * (h_efg * h_fga + a_efg * a_fga); w["xefg_n"] += 2.0 * (h_xefg * h_fga + a_xefg * a_fga)
            w["fga"] += h_fga + a_fga; w["tov"] += float(row.home_tov) + float(row.away_tov); w["tov_d"] += h_td + a_td
            w["orb"] += float(row.home_orb) + float(row.away_orb); w["orb_d"] += h_od + a_od
            w["fta"] += float(row.home_fta) + float(row.away_fta); w["ftm"] += float(row.home_ftm) + float(row.away_ftm)
            w["pf"] += float(row.home_pf) + float(row.away_pf); w["cposs"] += 2.0 * poss
            w["m3"] += float(row.home_fg3m) + float(row.away_fg3m); w["a3"] += float(row.home_fg3a) + float(row.away_fg3a)

            for ti, h_s in ((hi, True), (ai, False)):
                sk["box_3m"][ti] += float(row.home_fg3m if h_s else row.away_fg3m)
                sk["box_3a"][ti] += float(row.home_fg3a if h_s else row.away_fg3a)
                sk["fga_s"][ti] += h_fga if h_s else a_fga
                if sq is not None:
                    pfx = "" if h_s else "opp_"
                    for k_sq in ("c3_fgm", "atb3_fgm", "c3_x_fgm", "atb3_x_fgm", "fg3a", "paint_fgm", "mid_fgm", "paint_x_fgm", "mid_x_fgm"):
                        sk[k_sq][ti] += sq[f"{pfx}{k_sq}"]
                    sk["pm_fga"][ti] += sq[f"{pfx}paint_fga"] + sq[f"{pfx}mid_fga"]
                a = self.acc
                a["fga"][ti] += h_fga if h_s else a_fga; a["opp_fga"][ti] += a_fga if h_s else h_fga
                a["fta"][ti] += float(row.home_fta if h_s else row.away_fta); a["opp_fta"][ti] += float(row.away_fta if h_s else row.home_fta)
                a["pf"][ti] += float(row.home_pf if h_s else row.away_pf); a["opp_pf"][ti] += float(row.away_pf if h_s else row.home_pf)
                a["tov"][ti] += float(row.home_tov if h_s else row.away_tov); a["opp_tov"][ti] += float(row.away_tov if h_s else row.home_tov)
                a["tov_d"][ti] += h_td if h_s else a_td; a["opp_tov_d"][ti] += a_td if h_s else h_td
                a["orb"][ti] += float(row.home_orb if h_s else row.away_orb); a["opp_orb"][ti] += float(row.away_orb if h_s else row.home_orb)
                a["orb_d"][ti] += h_od if h_s else a_od; a["opp_orb_d"][ti] += a_od if h_s else h_od
                a["fg3m"][ti] += float(row.home_fg3m if h_s else row.away_fg3m); a["fg3a"][ti] += float(row.home_fg3a if h_s else row.away_fg3a)
                a["poss"][ti] += poss

            if int(row.season_type) == 2:
                for tm, s1, s2 in ((str(row.home_team), "home", "away"), (str(row.away_team), "away", "home")):
                    d = self.tm_s_acc.setdefault(tm, {k: 0.0 for k in self._TM_S_KEYS})
                    d["pts"] += float(getattr(row, f"{s1}_score")); d["opp_pts"] += float(getattr(row, f"{s2}_score")); d["poss"] += poss
                    for st_k in ("fgm", "fga", "fg3m", "ftm", "fta", "orb", "drb", "tov"):
                        d[st_k] += float(getattr(row, f"{s1}_{st_k}")); d[f"opp_{st_k}"] += float(getattr(row, f"{s2}_{st_k}"))
        self.shoot.ingest_date(day_rows, day_pb)
        self.last_date = cur_date


def compute_four_factors_v7_matchup_features(hs: Dict[str, float], as_: Dict[str, float], lg: Dict[str, float]) -> Dict[str, float]:
    """Compute exact antisymmetric (`f(H, A) == -f(A, H)`) v7b matchup features."""
    lg_ftr, lg_pf, lg_tov, lg_orb, lg_pace = lg["lg_ftr"], lg["lg_pf"], lg["lg_tov"], lg["lg_orb"], lg["lg_pace"]
    exp_pace = lg_pace + 0.5 * (hs["pace_eff"] + as_["pace_eff"])
    ff_mov_diff, ng_net_diff = hs["ff_skill_mov"] - as_["ff_skill_mov"], hs["non_gt_adj_net"] - as_["non_gt_adj_net"]
    return {
        "non_gt_adj_ortg_diff": hs["non_gt_adj_ortg"] - as_["non_gt_adj_ortg"],
        "non_gt_adj_drtg_diff": hs["non_gt_adj_drtg"] - as_["non_gt_adj_drtg"],
        "non_gt_adj_net_diff": ng_net_diff,
        "non_gt_raw_ortg_diff": hs["non_gt_raw_ortg"] - as_["non_gt_raw_ortg"],
        "non_gt_raw_net_diff": hs["non_gt_raw_net"] - as_["non_gt_raw_net"],
        "non_gt_w15_ortg_diff": hs["non_gt_w15_ortg"] - as_["non_gt_w15_ortg"],
        "non_gt_w15_net_diff": hs["non_gt_w15_net"] - as_["non_gt_w15_net"],
        "non_gt_cap14_ortg_diff": hs["non_gt_cap14_ortg"] - as_["non_gt_cap14_ortg"],
        "non_gt_cap14_net_diff": hs["non_gt_cap14_net"] - as_["non_gt_cap14_net"],
        "non_gt_adj_drtg_3reg_diff": hs["non_gt_adj_drtg_3reg"] - as_["non_gt_adj_drtg_3reg"],
        "non_gt_adj_net_3reg_diff": hs["non_gt_adj_net_3reg"] - as_["non_gt_adj_net_3reg"],
        "non_gt_zreg_drtg_diff": hs["non_gt_zreg_drtg"] - as_["non_gt_zreg_drtg"],
        "huber_adj_ortg_diff": hs["huber_adj_ortg"] - as_["huber_adj_ortg"],
        "huber_adj_drtg_diff": hs["huber_adj_drtg"] - as_["huber_adj_drtg"],
        "huber_adj_net_diff": hs["huber_adj_net"] - as_["huber_adj_net"],
        "huber_ng_ortg_diff": hs["huber_ng_ortg"] - as_["huber_ng_ortg"],
        "huber_ng_net_diff": hs["huber_ng_net"] - as_["huber_ng_net"],
        "gt_ortg_noise_diff": hs["gt_ortg_noise"] - as_["gt_ortg_noise"],
        "gt_net_noise_diff": hs["gt_net_noise"] - as_["gt_net_noise"],
        "full_adj_net_v7_diff": hs["full_adj_net"] - as_["full_adj_net"],
        "roster_true_ft_skill_diff": hs["roster_true_ft_skill"] - as_["roster_true_ft_skill"],
        "roster_true_3p_skill_diff": hs["roster_true_3p_skill"] - as_["roster_true_3p_skill"],
        "roster_true_3p_pts100_diff": hs["roster_true_3p_pts100"] - as_["roster_true_3p_pts100"],
        "roster_3p_luck_resid_diff": hs["roster_3p_luck_resid"] - as_["roster_3p_luck_resid"],
        "roster_3p_inj_delta_diff": hs["roster_3p_inj_delta"] - as_["roster_3p_inj_delta"],
        "ff_skill_mov_diff": ff_mov_diff,
        "ff_skill_ortg_diff": hs["ff_skill_ortg"] - as_["ff_skill_ortg"],
        "ff_skill_drtg_diff": hs["ff_skill_drtg"] - as_["ff_skill_drtg"],
        "ff_asym_skill_mov_diff": hs["ff_asym_skill_mov"] - as_["ff_asym_skill_mov"],
        "ff_nonshoot_mov_diff": hs["ff_nonshoot_mov"] - as_["ff_nonshoot_mov"],
        "mov_ff_luck_resid_diff": hs["mov_ff_luck_resid"] - as_["mov_ff_luck_resid"],
        "skill_off_efg_diff": hs["skill_off_efg"] - as_["skill_off_efg"],
        "skill_def_efg_diff": hs["skill_def_efg"] - as_["skill_def_efg"],
        "adj_off_tov_diff": hs["adj_off_tov"] - as_["adj_off_tov"],
        "adj_def_tov_diff": hs["adj_def_tov"] - as_["adj_def_tov"],
        "adj_off_orb_diff": hs["adj_off_orb"] - as_["adj_off_orb"],
        "adj_def_orb_diff": hs["adj_def_orb"] - as_["adj_def_orb"],
        "skill_off_ftf_diff": hs["skill_off_ftf"] - as_["skill_off_ftf"],
        "skill_def_ftf_diff": hs["skill_def_ftf"] - as_["skill_def_ftf"],
        "ftf_foul_collision_diff": (hs["ftr_off"] - lg_ftr) * (as_["pf_rate_def"] - lg_pf) - (as_["ftr_off"] - lg_ftr) * (hs["pf_rate_def"] - lg_pf),
        "ftf_collision_diff": (hs["ftr_off"] - lg_ftr) * (as_["opp_ftr_def"] - lg_ftr) - (as_["ftr_off"] - lg_ftr) * (hs["opp_ftr_def"] - lg_ftr),
        "orb_collision_diff": (hs["orb_off"] - lg_orb) * (as_["opp_orb_def"] - lg_orb) - (as_["orb_off"] - lg_orb) * (hs["opp_orb_def"] - lg_orb),
        "orb_collision_adj_diff": hs["adj_off_orb"] * as_["adj_def_orb"] - as_["adj_off_orb"] * hs["adj_def_orb"],
        "tov_collision_diff": (hs["tov_off"] - lg_tov) * (as_["opp_tov_def"] - lg_tov) - (as_["tov_off"] - lg_tov) * (hs["opp_tov_def"] - lg_tov),
        "pace_scaled_ff_mov_diff": (exp_pace / 100.0) * ff_mov_diff,
        "pace_x_non_gt_net_diff": ((exp_pace - lg_pace) / 100.0) * ng_net_diff,
    }


def _load_inputs(
    games_df: Optional[pd.DataFrame], player_box_df: Optional[pd.DataFrame],
    stints_df: Optional[pd.DataFrame], shot_quality_df: Optional[pd.DataFrame], raw_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame]:
    rp = Path(raw_dir)
    g = games_df if games_df is not None else pd.read_parquet(rp / "canonical_games.parquet")
    p = player_box_df if player_box_df is not None else pd.read_parquet(rp / "canonical_player_box.parquet")
    st = stints_df if stints_df is not None else (pd.read_parquet(rp / "pbp_stints_2019_2027.parquet") if (rp / "pbp_stints_2019_2027.parquet").is_file() else None)
    if shot_quality_df is not None:
        sq = shot_quality_df
    elif (rp / "pit_shot_quality.parquet").is_file():
        sq = pd.read_parquet(rp / "pit_shot_quality.parquet")
    else:
        sq = build_pit_shot_quality_table(g, raw_dir=rp, cache_path=DEFAULT_SHOT_QUALITY_CACHE)
    return g, p, st, sq


def build_pit_four_factors_v7_features(
    games_df: Optional[pd.DataFrame] = None,
    player_box_df: Optional[pd.DataFrame] = None,
    *,
    stints_df: Optional[pd.DataFrame] = None,
    shot_quality_df: Optional[pd.DataFrame] = None,
    raw_dir: Path = RAW_DATA_DIR,
    config: Optional[FourFactorsV7Config] = None,
    target_season_types: Sequence[int] = (2,),
    cache_path: Optional[Path] = DEFAULT_FOUR_FACTORS_CACHE,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Build (or load cached) strictly PIT game-level Track 2 (`v7b`) feature matrix."""
    if not force_rebuild and cache_path is not None and Path(cache_path).is_file():
        return pd.read_parquet(cache_path)
    cfg = config or FourFactorsV7Config()
    g, p, st, sq = _load_inputs(games_df, player_box_df, stints_df, shot_quality_df, Path(raw_dir))
    st_map, sq_map, pb_by_date = (aggregate_stints_non_gt(st) if st is not None else {}), _build_sq_home_lookup(sq), _prepare_pbox_shooting_by_date(p)
    geo_map = load_arenas_geo()

    st_keep, target_st = ([2, 3] if cfg.include_prior_playoffs else [2]), set(int(x) for x in target_season_types)
    ordered = g[g["season_type"].isin(st_keep)].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if ordered.empty:
        return pd.DataFrame()

    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)) | set(geo_map))
    state = _ChronologicalFourFactorsV7State(teams, cfg)
    records: List[Dict[str, Any]] = []
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str, cur_d = str(game_date), _parse_iso_date(str(game_date))
        day_rows = list(grp.itertuples(index=False))
        state.advance_to_date(max(int(r.season) for r in day_rows), cur_d)
        lg = state.league_baselines()
        for row in day_rows:
            if int(row.season_type) not in target_st:
                continue
            s = int(row.season)
            feats = compute_four_factors_v7_matchup_features(state.team_snapshot(s, str(row.home_team)), state.team_snapshot(s, str(row.away_team)), lg)
            feats["game_id"], feats["season"], feats["season_type"], feats["game_date"] = str(row.game_id), s, int(row.season_type), date_str
            records.append(feats)
        state.ingest_date_games(cur_d, day_rows, st_map, sq_map, pb_by_date.get(date_str, {}))

    out = pd.DataFrame(records)
    if cache_path is not None and not out.empty:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache_path, index=False)
    return out


def export_latest_team_four_factors_v7(
    season: int = 2027,
    games_df: Optional[pd.DataFrame] = None,
    player_box_df: Optional[pd.DataFrame] = None,
    raw_dir: Path = RAW_DATA_DIR,
    *,
    as_of_date: Optional[str] = None,
    injuries_by_team: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    stints_df: Optional[pd.DataFrame] = None,
    shot_quality_df: Optional[pd.DataFrame] = None,
    config: Optional[FourFactorsV7Config] = None,
) -> Dict[str, Any]:
    """Export pure-JSON per-team v7b scalars, league baselines & Four-Factors Skill-MOV card data."""
    cfg = config or FourFactorsV7Config()
    g, p, st, sq = _load_inputs(games_df, player_box_df, stints_df, shot_quality_df, Path(raw_dir))
    if as_of_date is not None:
        cut = str(as_of_date)
        g, p = g[g["game_date"].astype(str) < cut].copy(), p[p["game_date"].astype(str) < cut].copy()
        st = st[st["game_date"].astype(str) < cut].copy() if st is not None else None
        sq = sq[sq["game_date"].astype(str) < cut].copy() if sq is not None else None

    st_map, sq_map, pb_by_date = (aggregate_stints_non_gt(st) if st is not None else {}), _build_sq_home_lookup(sq), _prepare_pbox_shooting_by_date(p)
    geo_map = load_arenas_geo()
    ordered = g[g["season_type"].isin([2, 3] if cfg.include_prior_playoffs else [2])].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)) | set(geo_map))
    state = _ChronologicalFourFactorsV7State(teams, cfg)

    last_d: Optional[date] = None
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str, cur_d = str(game_date), _parse_iso_date(str(game_date))
        day_rows = list(grp.itertuples(index=False))
        state.advance_to_date(max(int(r.season) for r in day_rows), cur_d)
        state.ingest_date_games(cur_d, day_rows, st_map, sq_map, pb_by_date.get(date_str, {}))
        last_d = cur_d

    target_d = _parse_iso_date(as_of_date) if as_of_date is not None else (last_d or date.today())
    state.advance_to_date(int(season), target_d)
    tw = state.thesis_w
    rel_pct = np.abs(tw) / max(1e-9, float(np.sum(np.abs(tw)))) * 100.0
    teams_out = {
        tid: {k: round(float(v), 6) for k, v in state.team_snapshot(int(season), tid, live_injuries=(injuries_by_team.get(tid, []) if injuries_by_team is not None else None)).items()}
        for tid in teams
    }
    return {
        "season": int(season), "as_of_date": str(target_d),
        "thesis_lm_mov_weights": {
            "efg": round(float(tw[0]), 4), "tov": round(float(tw[1]), 4), "orb": round(float(tw[2]), 4), "ftf": round(float(tw[3]), 4),
            "relative_pct": {"efg": round(float(rel_pct[0]), 2), "tov": round(float(rel_pct[1]), 2), "orb": round(float(rel_pct[2]), 2), "ftf": round(float(rel_pct[3]), 2)},
        },
        "league_baselines": {k: round(float(v), 6) for k, v in state.league_baselines().items()},
        "teams": teams_out,
    }
