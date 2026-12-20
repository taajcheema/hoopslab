"""Strictly point-in-time (PIT) Multi-Season DARKO Kalman O/D-RAPM & Dynamic 240-Minute Engine.

Track 1 (`v7a`) of HoopsLab v7 with ZERO future-date leakage (`game_date < d`):
  - Sliding 3-season exponential-decay Bayesian / Information-Form Kalman 5v5 O/D-RAPM
    (`pbp_stints_2019_2027.parquet`, non-garbage-time + asymmetric 3P%-luck adjustment),
    with scale-matched pre-2019 game-level O/D fallback for 2016-2018 training rows.
  - Multi-rate league-centered schema-invariant (`G/F/C`) box-Kalman + career FT% +
    opponent-adjusted +/- & on-off prior (weights fitted strictly on 2019-2020, < 2021).
  - Delegates 240-minute rotation projection & role-based replacement allocation to
    `ml/darko_allocator.py` so every module stays clean and modular (<750 lines).
  - Exports `export_latest_team_darko_240(season, games_df, player_box_df, injuries_by_team, raw_dir)`
    with B2B-conditioned Questionable sit probability (`0.62` B2B vs `0.42` rested) & caches
    historical PIT features to `data/raw/pit_darko_240.parquet`.
"""
from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from ml.darko_allocator import (
    DARKO_DIFF_FEATURES,
    SNAP_DIFF_KEYS,
    DarkoRAPMConfig,
    build_team_darko_snapshot,
    coarse_role,
    index_stints_by_date,
    live_absence_prob,
    prepare_darko_pbox_by_date,
)
from ml.player_impact_helpers import (
    absence_probability,
    iso_date_ordinal,
    resolve_live_injury_map,
    transfer_player_team,
    update_share_ewma,
)
from ml.stint_rapm_pit import build_or_load_pbp_stints

__all__ = [
    "DARKO_DIFF_FEATURES",
    "DEFAULT_DARKO_CACHE_PATH",
    "DarkoRAPMConfig",
    "build_or_load_pit_darko_240",
    "compute_pit_darko_240_features",
    "export_latest_team_darko_240",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_DARKO_CACHE_PATH = RAW_DATA_DIR / "pit_darko_240.parquet"

_DEFAULT_ORTG, _DEFAULT_PACE, _DEFAULT_3P = 112.0, 100.0, 0.360
_OBPM_META = (0.0414, -0.3053, -0.4006, -0.1754)
_DBPM_META = (0.0126, 0.7104, -0.1830, 0.2176)


class _DarkoPlayerState:
    __slots__ = (
        "pid", "name", "position", "role", "tid", "last_s",
        "eff_min", "eff_o_box", "eff_d_box", "eff_adj_pm",
        "eff_on_pm", "eff_on_min", "eff_off_pm", "eff_off_min",
        "car_ftm", "car_fta", "prior_mpg", "prior_gp", "prior_team", "prior_st_rate",
        "role_prior_mpg", "ewma_mpg", "s_gp", "s_min", "s_starts",
        "last_seq", "dnp_last", "last_played_min", "prev_missed", "games_back",
        "b2b_opps", "b2b_sits",
    )

    def __init__(self, pid: str, name: str, position: str, tid: str, season: int) -> None:
        self.pid, self.name, self.position = pid, name, position
        self.role, self.tid, self.last_s = coarse_role(position), tid, season
        self.eff_min = self.eff_o_box = self.eff_d_box = self.eff_adj_pm = 0.0
        self.eff_on_pm = self.eff_on_min = self.eff_off_pm = self.eff_off_min = 0.0
        self.car_ftm = self.car_fta = self.prior_mpg = self.prior_st_rate = 0.0
        self.role_prior_mpg = self.ewma_mpg = self.s_min = self.last_played_min = 0.0
        self.prior_gp = self.s_gp = self.s_starts = self.prev_missed = 0
        self.prior_team, self.last_seq, self.dnp_last, self.games_back = "", -1, False, 99
        self.b2b_opps = self.b2b_sits = 0.0


class _PITDarkoEngine:
    """Chronological zero-leakage state machine for 3-season Kalman DARKO + 240m Allocator."""

    def __init__(self, cfg: Optional[DarkoRAPMConfig] = None) -> None:
        self.cfg = cfg or DarkoRAPMConfig()
        self.players: Dict[str, _DarkoPlayerState] = {}
        self.team_rosters: Dict[str, set[str]] = {}
        self.team_seq: Dict[Tuple[int, str], int] = {}
        self.team_pace_sum: Dict[Tuple[int, str], float] = {}
        self.team_pace_cnt: Dict[Tuple[int, str], int] = {}
        self.team_net_ewma: Dict[str, float] = {}
        self.team_last_ord: Dict[str, int] = {}
        self.team_prev_was_b2b: Dict[str, bool] = {}
        self.share_fast: Dict[str, Dict[str, float]] = {}
        self.share_med: Dict[str, Dict[str, float]] = {}
        self.share_slow: Dict[str, Dict[str, float]] = {}
        self.pair_mins: Dict[Tuple[str, str], float] = {}

        self.cur_season: Optional[int] = None
        self.lg_pts_sum = self.lg_poss_sum = self.lg_3m = self.lg_3a = self.lg_ftm_sum = self.lg_fta_sum = 0.0
        self.lg_obox_wsum = self.lg_dbox_wsum = self.lg_box_min = 0.0
        self.prev_lg_ortg, self.prev_lg_3p, self.prev_lg_ft = _DEFAULT_ORTG, _DEFAULT_3P, 0.775
        self.prev_lg_o36, self.prev_lg_d36 = 3.85, 2.55

        self.p_cap = 1024
        self.p_list: List[str] = []
        self.p_idx: Dict[str, int] = {}
        self.A_cur = np.zeros((2 + 2 * self.p_cap, 2 + 2 * self.p_cap), dtype=np.float64)
        self.B_cur = np.zeros((2 + 2 * self.p_cap, 2), dtype=np.float64)
        self.past_seasons: Deque[Tuple[List[str], np.ndarray, np.ndarray]] = deque(maxlen=max(0, self.cfg.window_seasons - 1))
        self.decay_acc = self.season_decay_from_start = 1.0
        self.last_ord: Optional[int] = None
        self.last_solve_ord: Optional[int] = None
        self.orapm: Dict[str, float] = {}
        self.drapm: Dict[str, float] = {}
        self.p_uncert: Dict[str, float] = {}

    def _ensure_pid(self, pid: str) -> int:
        if (idx := self.p_idx.get(pid)) is not None:
            return idx
        idx = len(self.p_list)
        if idx >= self.p_cap:
            old_d, new_d = 2 + 2 * self.p_cap, 2 + 4 * self.p_cap
            nA, nB = np.zeros((new_d, new_d), dtype=np.float64), np.zeros((new_d, 2), dtype=np.float64)
            nA[:old_d, :old_d], nB[:old_d] = self.A_cur, self.B_cur
            self.A_cur, self.B_cur, self.p_cap = nA, nB, self.p_cap * 2
        self.p_list.append(pid)
        self.p_idx[pid] = idx
        return idx

    def _lg_ortg(self) -> float:
        return 100.0 * self.lg_pts_sum / self.lg_poss_sum if self.lg_poss_sum >= 2000.0 else self.prev_lg_ortg

    def _lg_3p(self) -> float:
        return self.lg_3m / self.lg_3a if self.lg_3a >= 500.0 else self.prev_lg_3p

    def _lg_ft(self) -> float:
        return self.lg_ftm_sum / self.lg_fta_sum if self.lg_fta_sum >= 500.0 else self.prev_lg_ft

    def _lg_box_od36(self) -> Tuple[float, float]:
        return (self.lg_obox_wsum / self.lg_box_min, self.lg_dbox_wsum / self.lg_box_min) if self.lg_box_min >= 500.0 else (self.prev_lg_o36, self.prev_lg_d36)

    def _team_pace(self, season: int, tid: str) -> float:
        if (cnt := self.team_pace_cnt.get((season, tid), 0)) > 0:
            return self.team_pace_sum[(season, tid)] / cnt
        if (pcnt := self.team_pace_cnt.get((season - 1, tid), 0)) > 0:
            return self.team_pace_sum[(season - 1, tid)] / pcnt
        return _DEFAULT_PACE

    def _team_rest_ctx(self, tid: str, d_ord: int) -> Tuple[int, bool, bool]:
        if (prev := self.team_last_ord.get(tid)) is None:
            return 3, False, False
        rest = max(0, min(7, (d_ord - prev) - 1))
        return rest, (rest == 0), self.team_prev_was_b2b.get(tid, False)

    def _b2b_sit_prob(self, ps: _DarkoPlayerState) -> float:
        cfg = self.cfg
        return cfg.b2b_sit_prior_rate if ps.b2b_opps <= 0.5 else float((ps.b2b_sits + cfg.b2b_sit_prior_n * cfg.b2b_sit_prior_rate) / (ps.b2b_opps + cfg.b2b_sit_prior_n))

    def _box_od_prior(self, ps: _DarkoPlayerState) -> Tuple[float, float]:
        cfg = self.cfg
        is_g, is_c = (1.0 if ps.role == "G" else 0.0), (1.0 if ps.role == "C" else 0.0)
        pos_o_def, pos_d_def = cfg.prior_o_default + (-0.12 * is_g + 0.05 * is_c), cfg.prior_d_default + (-0.15 * is_g + 0.20 * is_c)
        if ps.eff_min <= 1e-6:
            return pos_o_def, pos_d_def
        if ps.s_gp > 0:
            wp = max(0.0, 8.0 - float(ps.s_gp)) * 0.5
            r_mpg = (ps.s_min + wp * ps.prior_mpg) / (ps.s_gp + wp) if ps.prior_gp >= 10 else (ps.s_min / ps.s_gp)
            r_st = (ps.s_starts + wp * ps.prior_st_rate) / (ps.s_gp + wp) if ps.prior_gp >= 10 else (ps.s_starts / ps.s_gp)
        elif ps.prior_gp >= 5:
            r_mpg, r_st = ps.prior_mpg, ps.prior_st_rate
        else:
            r_mpg, r_st = 14.0, 0.15

        lg_o36, lg_d36 = self._lg_box_od36()
        role_boost = 0.03 * (r_mpg - 14.0) + 0.25 * (r_st - 0.15)
        def_o, def_d = pos_o_def + 0.60 * role_boost, pos_d_def + 0.40 * role_boost
        raw_o = (36.0 / ps.eff_min) * ps.eff_o_box - lg_o36 + _OBPM_META[0] * (r_mpg - 20.0) + _OBPM_META[1] * (r_st - 0.35) + _OBPM_META[2] * (is_g - 0.42) + _OBPM_META[3] * (is_c - 0.16)
        raw_d = (36.0 / ps.eff_min) * ps.eff_d_box - lg_d36 + _DBPM_META[0] * (r_mpg - 20.0) + _DBPM_META[1] * (r_st - 0.35) + _DBPM_META[2] * (is_g - 0.42) + _DBPM_META[3] * (is_c - 0.16)
        if cfg.shoot_ft_weight > 0.0 and ps.car_fta >= 20.0:
            lg_ft = self._lg_ft()
            raw_o += cfg.shoot_ft_weight * (((ps.car_ftm + 80.0 * lg_ft) / (ps.car_fta + 80.0)) - lg_ft) * 6.0

        pm_boost = 0.0
        if cfg.w_prior_adj_pm > 0.0:
            pm_boost += cfg.w_prior_adj_pm * ((36.0 / ps.eff_min) * ps.eff_adj_pm) * (ps.eff_min / (ps.eff_min + cfg.pm_shrink_min))
        if cfg.w_prior_onoff > 0.0 and ps.eff_on_min > 1.0 and ps.eff_off_min > 1.0:
            hm = (ps.eff_on_min * ps.eff_off_min) / (ps.eff_on_min + ps.eff_off_min)
            pm_boost += cfg.w_prior_onoff * 36.0 * (ps.eff_on_pm / ps.eff_on_min - ps.eff_off_pm / ps.eff_off_min) * (hm / (hm + cfg.onoff_shrink_min))
        raw_o, raw_d = raw_o + 0.55 * pm_boost, raw_d + 0.45 * pm_boost
        sh = ps.eff_min / (ps.eff_min + cfg.box_shrink_min)
        po = cfg.prior_scale_o * (raw_o * sh + def_o * (1.0 - sh))
        pd_v = cfg.prior_scale_d * (raw_d * sh + def_d * (1.0 - sh))
        return float(max(cfg.rapm_clip_low, min(cfg.rapm_clip_high, po))), float(max(cfg.rapm_clip_low, min(cfg.rapm_clip_high, pd_v)))

    def player_od(self, ps: _DarkoPlayerState) -> Tuple[float, float, float, float, float]:
        po, pd_v = self._box_od_prior(ps)
        return self.orapm.get(ps.pid, po), self.drapm.get(ps.pid, pd_v), po, pd_v, self.p_uncert.get(ps.pid, 1.0)

    def _flush_decay(self) -> None:
        if self.decay_acc != 1.0:
            used = 2 + 2 * len(self.p_list)
            self.A_cur[:used, :used] *= self.decay_acc
            self.B_cur[:used] *= self.decay_acc
            self.decay_acc = 1.0

    def _archive_current_season(self) -> None:
        self._flush_decay()
        n_p = len(self.p_list)
        if n_p > 0 and self.cfg.window_seasons > 1:
            diag = np.diag(self.A_cur)[2 : 2 + 2 * n_p]
            if (act := np.flatnonzero((diag[0::2] > 0.05) | (diag[1::2] > 0.05)).tolist()):
                sel, arch_pids = [0, 1], []
                for i in act:
                    arch_pids.append(self.p_list[i])
                    sel.extend((2 + 2 * i, 2 + 2 * i + 1))
                sa = np.array(sel, dtype=np.int64)
                self.past_seasons.append((arch_pids, self.A_cur[np.ix_(sa, sa)].copy(), self.B_cur[sa].copy()))
        self.p_list.clear()
        self.p_idx.clear()
        self.A_cur.fill(0.0)
        self.B_cur.fill(0.0)
        self.decay_acc = self.season_decay_from_start = 1.0

    def solve_darko_rapm(self) -> None:
        cfg = self.cfg
        self._flush_decay()
        u_list: List[str] = []
        u_idx: Dict[str, int] = {}

        def _u_add(pid: str) -> int:
            if (ui := u_idx.get(pid)) is not None:
                return ui
            ui = len(u_list)
            u_list.append(pid)
            u_idx[pid] = ui
            return ui

        n_cur, cur_act = len(self.p_list), []
        if n_cur > 0:
            d_cur = np.diag(self.A_cur)[2 : 2 + 2 * n_cur]
            cur_act = np.flatnonzero((d_cur[0::2] > 0.05) | (d_cur[1::2] > 0.05)).tolist()
            for i in cur_act:
                _u_add(self.p_list[i])
        for arch_pids, _, _ in self.past_seasons:
            for pid in arch_pids:
                _u_add(pid)
        if not u_list:
            return

        dim = 2 + 2 * len(u_list)
        A_tot, B_tot = np.zeros((dim, dim), dtype=np.float64), np.zeros((dim, 2), dtype=np.float64)
        if cur_act:
            src_sel, dst_sel = [0, 1], [0, 1]
            for i in cur_act:
                ui = u_idx[self.p_list[i]]
                src_sel.extend((2 + 2 * i, 2 + 2 * i + 1))
                dst_sel.extend((2 + 2 * ui, 2 + 2 * ui + 1))
            sa, da = np.array(src_sel, dtype=np.int64), np.array(dst_sel, dtype=np.int64)
            A_tot[np.ix_(da, da)] += self.A_cur[np.ix_(sa, sa)]
            B_tot[da] += self.B_cur[sa]

        n_past = len(self.past_seasons)
        for p_i, (arch_pids, A_p, B_p) in enumerate(self.past_seasons):
            wt = (cfg.season_decay ** (n_past - p_i)) * self.season_decay_from_start
            if wt <= 1e-4:
                continue
            dst_sel = [0, 1]
            for pid in arch_pids:
                ui = u_idx[pid]
                dst_sel.extend((2 + 2 * ui, 2 + 2 * ui + 1))
            da = np.array(dst_sel, dtype=np.int64)
            A_tot[np.ix_(da, da)] += wt * A_p
            B_tot[da] += wt * B_p

        prior, reg = np.empty(dim, dtype=np.float64), np.empty(dim, dtype=np.float64)
        prior[0], prior[1], reg[0], reg[1] = 0.0, 2.6, 5.0, 4.0
        for ui, pid in enumerate(u_list):
            ps = self.players.get(pid)
            po, pd_v = self._box_od_prior(ps) if ps is not None else (cfg.prior_o_default, cfg.prior_d_default)
            prior[2 + 2 * ui], prior[2 + 2 * ui + 1] = po, pd_v
            em = ps.eff_min if ps is not None else 0.0
            rel_adj = 1.0 + 0.25 * (cfg.box_shrink_min / (em + cfg.box_shrink_min))
            reg[2 + 2 * ui], reg[2 + 2 * ui + 1] = cfg.lambda_off * rel_adj, cfg.lambda_def * rel_adj

        poss_o, poss_d = np.diag(A_tot)[2::2].copy(), np.diag(A_tot)[3::2].copy()
        A_tot[np.arange(dim), np.arange(dim)] += reg
        sol = cho_solve(cho_factor(A_tot, overwrite_a=True, check_finite=False), B_tot + (reg * prior)[:, None], check_finite=False)
        wo_l, wd_l = cfg.luck_3p_off_weight, cfg.luck_3p_def_weight
        o_sol = np.clip((1.0 - wo_l) * sol[2::2, 0] + wo_l * sol[2::2, 1], cfg.rapm_clip_low, cfg.rapm_clip_high)
        d_sol = np.clip((1.0 - wd_l) * sol[3::2, 0] + wd_l * sol[3::2, 1], cfg.rapm_clip_low, cfg.rapm_clip_high)
        unc_arr = 0.5 / np.sqrt(1.0 + np.maximum(0.0, poss_o) / cfg.lambda_off) + 0.5 / np.sqrt(1.0 + np.maximum(0.0, poss_d) / cfg.lambda_def)
        for ui, pid in enumerate(u_list):
            self.orapm[pid], self.drapm[pid], self.p_uncert[pid] = float(o_sol[ui]), float(d_sol[ui]), float(unc_arr[ui])

    def advance_date_before_emit(self, max_season: int, d_ord: int, *, allow_solve: bool = True) -> None:
        cfg = self.cfg
        if self.cur_season is None:
            self.cur_season = max_season
        elif max_season > self.cur_season:
            self._archive_current_season()
            self.prev_lg_ortg, self.prev_lg_3p, self.prev_lg_ft = self._lg_ortg(), self._lg_3p(), self._lg_ft()
            self.prev_lg_o36, self.prev_lg_d36 = self._lg_box_od36()
            self.lg_pts_sum = self.lg_poss_sum = self.lg_3m = self.lg_3a = self.lg_ftm_sum = self.lg_fta_sum = 0.0
            self.lg_obox_wsum *= 0.25
            self.lg_dbox_wsum *= 0.25
            self.lg_box_min *= 0.25
            pc = cfg.pair_season_carry
            self.pair_mins = {k: v * pc for k, v in self.pair_mins.items() if v * pc > 1.0}
            for ps in self.players.values():
                if ps.last_s == self.cur_season and ps.s_gp > 0:
                    ps.prior_mpg = ps.role_prior_mpg = ps.s_min / ps.s_gp
                    ps.prior_gp, ps.prior_team, ps.prior_st_rate = ps.s_gp, ps.tid, ps.s_starts / ps.s_gp
                elif ps.last_s < self.cur_season:
                    ps.prior_gp, ps.role_prior_mpg = int(ps.prior_gp * 0.5), ps.prior_mpg * 0.85
                if ps.eff_min > 0.0:
                    dm = min(ps.eff_min * cfg.box_season_decay, cfg.box_max_eff_min)
                    sc = dm / ps.eff_min
                    ps.eff_min, ps.eff_o_box, ps.eff_d_box, ps.eff_adj_pm = dm, ps.eff_o_box * sc, ps.eff_d_box * sc, ps.eff_adj_pm * sc
                    ps.eff_on_pm, ps.eff_on_min, ps.eff_off_pm, ps.eff_off_min = ps.eff_on_pm * sc, ps.eff_on_min * sc, ps.eff_off_pm * sc, ps.eff_off_min * sc
                ps.car_ftm, ps.car_fta = ps.car_ftm * cfg.shoot_season_decay, ps.car_fta * cfg.shoot_season_decay
                ps.b2b_opps, ps.b2b_sits = ps.b2b_opps * cfg.b2b_season_carry, ps.b2b_sits * cfg.b2b_season_carry
                ps.s_gp = ps.s_starts = ps.prev_missed = 0
                ps.s_min = ps.last_played_min = 0.0
                ps.last_seq, ps.dnp_last, ps.games_back = -1, False, 99
            for tid in list(self.team_net_ewma):
                self.team_net_ewma[tid] *= 0.60
            self.share_fast.clear()
            self.share_med.clear()
            for tid, sd in list(self.share_slow.items()):
                self.share_slow[tid] = {p: v * cfg.slow_share_prior_carry for p, v in sd.items() if v > 0.05}
            self.team_last_ord.clear()
            self.team_prev_was_b2b.clear()
            self.cur_season, self.last_ord = max_season, d_ord
            if allow_solve:
                self.solve_darko_rapm()
                self.last_solve_ord = d_ord
            return

        if self.last_ord is not None and d_ord > self.last_ord:
            step_g = math.exp(-math.log(2.0) * float(d_ord - self.last_ord) / cfg.within_season_half_life)
            self.decay_acc *= step_g
            self.season_decay_from_start *= step_g
            if self.decay_acc < 0.25:
                self._flush_decay()
        self.last_ord = d_ord
        if allow_solve and (self.last_solve_ord is None or (d_ord - self.last_solve_ord) >= cfg.solve_interval_days):
            self.solve_darko_rapm()
            self.last_solve_ord = d_ord

    def _exp_mpg(self, ps: _DarkoPlayerState) -> float:
        cfg = self.cfg
        wp = max(0.0, 4.0 - float(ps.s_gp)) * 0.5
        ref_m = ps.role_prior_mpg if ps.role_prior_mpg > 0.0 else (ps.prior_mpg if ps.prior_gp >= 10 else 0.0)
        base_m = ((ps.s_min + wp * ref_m) / (ps.s_gp + wp)) if (ref_m > 0.0 and wp > 0.0) else (ps.s_min / max(1, ps.s_gp))
        exp_m = ((1.0 - cfg.mpg_ewma_weight) * base_m + cfg.mpg_ewma_weight * ps.ewma_mpg) if (ps.ewma_mpg > 0.0 and ps.s_gp >= 4) else base_m
        return exp_m * 0.91 if (ps.prev_missed >= 3 and ps.games_back == 1) else exp_m

    def _share_od_net(self, tid: str, sd_map: Dict[str, Dict[str, float]], pace_sc: float) -> Tuple[float, float, float]:
        if not (sd := sd_map.get(tid)):
            return 0.0, 0.0, 0.0
        tot_sh = wo = wd = 0.0
        for pid, sh in sd.items():
            if sh > 1e-4:
                ps = self.players.get(pid)
                o_v, d_v = (self.player_od(ps)[:2]) if ps is not None else (self.cfg.prior_o_default, self.cfg.prior_d_default)
                wo += sh * o_v
                wd += sh * d_v
                tot_sh += sh
        return ((wo * (5.0 / tot_sh) * pace_sc), (wd * (5.0 / tot_sh) * pace_sc), tot_sh) if tot_sh > 1e-4 else (0.0, 0.0, 0.0)

    def snapshot_team(
        self, season: int, tid: str, d_ord: int, *,
        is_b2b_override: Optional[bool] = None,
        live_injuries: Optional[List[Dict[str, Any]]] = None,
        playoff_g1_mode: bool = False,
    ) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
        cfg = self.cfg
        pids, seq = self.team_rosters.get(tid), self.team_seq.get((season, tid), 0)
        pace_sc = self._team_pace(season, tid) / 100.0
        rest_days, inf_b2b, prev_was_b2b = self._team_rest_ctx(tid, d_ord)
        is_b2b = inf_b2b if is_b2b_override is None else bool(is_b2b_override)
        use_live = live_injuries is not None
        inj_by_pid, inj_by_name = resolve_live_injury_map(live_injuries) if use_live else ({}, {})

        cands: List[Dict[str, Any]] = []
        for pid in (pids or ()):
            if (ps := self.players.get(pid)) is None:
                continue
            o_v, d_v, po_v, pd_v, unc_v = self.player_od(ps)
            tot_v, res_v = o_v + d_v, (o_v + d_v) - (po_v + pd_v)
            if ps.last_s == season and ps.s_gp > 0:
                exp_m, missed, gp_v = self._exp_mpg(ps), max(0, seq - ps.last_seq), ps.s_gp
                st_rate = (ps.s_starts + 3.0 * ps.prior_st_rate) / (ps.s_gp + 3.0) if ps.prior_gp >= 10 else (ps.s_starts / ps.s_gp)
                elig = ps.s_gp >= cfg.min_inj_gp and exp_m >= cfg.min_inj_mpg
                if use_live:
                    m = inj_by_pid.get(ps.pid) or inj_by_name.get(ps.name.strip().lower())
                    inj_st, inj_note = m if m is not None else ("Active", None)
                    p_abs, base_m_eff = live_absence_prob(inj_st, is_b2b, cfg), exp_m
                else:
                    inj_st, inj_note = "Active", None
                    p_abs = absence_probability(missed, ps.dnp_last, ps.last_played_min, exp_m, ps.s_gp, True, True, 28)
                    if playoff_g1_mode:
                        p_abs = min(p_abs, 0.05 if missed <= 2 else (0.30 if missed == 3 else (0.75 if missed <= 6 else 1.0)))
                    elif elig:
                        if missed == 1 and prev_was_b2b and (not is_b2b):
                            p_abs = min(p_abs, 0.34)
                        elif missed == 1 and (not prev_was_b2b):
                            if is_b2b and not ps.dnp_last:
                                p_abs = max(p_abs, cfg.live_q_b2b_prob)
                            elif rest_days >= 2:
                                p_abs *= 0.86
                        elif missed == 0 and is_b2b:
                            p_abs = min(0.80, p_abs + max(0.0, self._b2b_sit_prob(ps) - cfg.b2b_sit_prior_rate))
                    base_m_eff = 0.0 if missed > cfg.max_inj_missed else (exp_m * max(0.0, 1.0 - (missed - 10) / float(max(1, cfg.max_inj_missed - 10))) if missed > 10 else exp_m)
                    if not elig and missed >= 1 and ps.dnp_last:
                        p_abs = 1.0
            elif seq < cfg.early_carry_games and ps.prior_team == tid and ps.prior_gp >= 10:
                cw = 1.0 if seq == 0 else (cfg.early_carry_decay ** seq)
                exp_m = base_m_eff = ps.prior_mpg * cw
                missed, gp_v, st_rate = seq, 0, ps.prior_st_rate
                if use_live:
                    m = inj_by_pid.get(ps.pid) or inj_by_name.get(ps.name.strip().lower())
                    inj_st, inj_note = m if m is not None else ("Active", None)
                    p_abs = live_absence_prob(inj_st, is_b2b, cfg)
                else:
                    inj_st, inj_note, p_abs = "Active", None, 0.0
            else:
                continue

            if base_m_eff <= 0.5:
                continue
            r_wt = min(1.0, (gp_v + 0.4 * ps.prior_gp) / 8.0)
            rot_prio = base_m_eff * (0.65 + 0.35 * st_rate) * (0.55 + 0.45 * r_wt)
            cands.append({
                "pid": ps.pid, "name": ps.name, "position": ps.position, "role": ps.role,
                "gp": gp_v, "exp_m": base_m_eff, "raw_mpg": exp_m, "st_rate": st_rate,
                "rot_prio": rot_prio, "missed": missed, "p_abs": float(max(0.0, min(1.0, p_abs))),
                "o_v": o_v, "d_v": d_v, "po_v": po_v, "pd_v": pd_v,
                "darko_tot": tot_v, "res_v": res_v, "unc_v": unc_v,
                "inj_st": inj_st, "inj_note": inj_note,
            })

        cands.sort(key=lambda e: (e["rot_prio"], e["darko_tot"]), reverse=True)
        share_od = (
            self._share_od_net(tid, self.share_fast, pace_sc),
            self._share_od_net(tid, self.share_med, pace_sc),
            self._share_od_net(tid, self.share_slow, pace_sc),
        )
        return build_team_darko_snapshot(
            tid=tid, seq=seq, pace_sc=pace_sc, top15=cands[: cfg.max_roster_size],
            share_od=share_od, med_shares=self.share_med.get(tid, {}),
            pair_mins=self.pair_mins, cfg=cfg,
        )

    def _ingest_stints_batch(self, stint_rows: List[Any], lg_ortg: float, lg_3p: float) -> None:
        cfg, loc_map, loc_global = self.cfg, {}, [0, 1]

        def _loc(g_i: int) -> int:
            if (li := loc_map.get(g_i)) is None:
                li = len(loc_global)
                loc_map[g_i] = li
                loc_global.append(g_i)
            return li

        eq_rows: List[Tuple[List[int], List[float], float, float, float]] = []
        for r in stint_rows:
            if not bool(r.is_clean_5v5):
                continue
            h_pids, a_pids = str(r.home_5_ids).split("|"), str(r.away_5_ids).split("|")
            if len(h_pids) != 5 or len(a_pids) != 5:
                continue
            if (dur_m := float(r.duration_sec) / 60.0) > 0.0:
                for lst in (h_pids, a_pids):
                    for i1 in range(5):
                        for i2 in range(i1 + 1, 5):
                            k = (lst[i1], lst[i2]) if lst[i1] < lst[i2] else (lst[i2], lst[i1])
                            self.pair_mins[k] = self.pair_mins.get(k, 0.0) + dur_m
            gw = cfg.garbage_time_weight if bool(r.is_garbage_time) else 1.0
            if gw <= 0.0:
                continue
            if cfg.leverage_margin_scale > 0.0 and (ex := max(0.0, abs(float(r.score_diff_start)) - cfg.leverage_margin_start)) > 0.0:
                gw /= (1.0 + ex / cfg.leverage_margin_scale)
            is_h, hp, ap = (0.0 if bool(r.is_neutral) else 1.0), float(r.home_poss), float(r.away_poss)
            hpts, apts = float(r.home_pts), float(r.away_pts)
            h_3ex = 3.0 * (float(r.home_fg3m) - float(r.home_fg3a) * lg_3p)
            a_3ex = 3.0 * (float(r.away_fg3m) - float(r.away_fg3a) * lg_3p)
            h_g, a_g = [self._ensure_pid(p) for p in h_pids], [self._ensure_pid(p) for p in a_pids]
            if hp > 0.0:
                r0 = gw * (hpts - (hp / 100.0) * lg_ortg)
                eq_rows.append(([0] + ([1] if is_h > 0.0 else []) + [_loc(2 + 2 * i) for i in h_g] + [_loc(2 + 2 * j + 1) for j in a_g], [1.0] + ([0.5] if is_h > 0.0 else []) + [1.0] * 5 + [-1.0] * 5, gw * hp / 100.0, r0, r0 - gw * h_3ex))
            if ap > 0.0:
                r0 = gw * (apts - (ap / 100.0) * lg_ortg)
                eq_rows.append(([0] + ([1] if is_h > 0.0 else []) + [_loc(2 + 2 * j) for j in a_g] + [_loc(2 + 2 * i + 1) for i in h_g], [1.0] + ([-0.5] if is_h > 0.0 else []) + [1.0] * 5 + [-1.0] * 5, gw * ap / 100.0, r0, r0 - gw * a_3ex))
        if not eq_rows:
            return
        X = np.zeros((len(eq_rows), len(loc_global)), dtype=np.float64)
        w, rhs = np.empty(len(eq_rows), dtype=np.float64), np.empty((len(eq_rows), 2), dtype=np.float64)
        for ri, (idxs, vals, wi, r0, r1) in enumerate(eq_rows):
            for ci, vi in zip(idxs, vals):
                X[ri, ci] += vi
            w[ri], rhs[ri, 0], rhs[ri, 1] = wi, r0, r1
        inv_d, g_arr = 1.0 / self.decay_acc, np.array(loc_global, dtype=np.int64)
        self.A_cur[np.ix_(g_arr, g_arr)] += (X.T @ (w[:, None] * X)) * inv_d
        self.B_cur[g_arr] += (X.T @ rhs) * inv_d

    def _ingest_game_od_fallback(
        self, h_rows: List[Any], a_rows: List[Any], t_h: float, t_a: float,
        h_pts: float, a_pts: float, h_3ex: float, a_3ex: float,
        poss: float, is_neutral: bool, lg_ortg: float,
    ) -> None:
        gw, is_h = self.cfg.pre2019_game_weight / self.decay_acc, (0.0 if is_neutral else 1.0)
        wt = gw * poss / 100.0
        h_act = [(self._ensure_pid(r[0]), r[3] / t_h) for r in h_rows if not r[6] and r[3] > 0.0]
        a_act = [(self._ensure_pid(r[0]), r[3] / t_a) for r in a_rows if not r[6] and r[3] > 0.0]
        if not h_act or not a_act:
            return
        for off_a, def_a, pts_f, ex3, h_s in ((h_act, a_act, h_pts, h_3ex, 0.5 * is_h), (a_act, h_act, a_pts, a_3ex, -0.5 * is_h)):
            ia = np.array([0] + ([1] if h_s != 0.0 else []) + [2 + 2 * i for i, _ in off_a] + [2 + 2 * j + 1 for j, _ in def_a], dtype=np.int64)
            va = np.array([1.0] + ([h_s] if h_s != 0.0 else []) + [sh for _, sh in off_a] + [-sh for _, sh in def_a], dtype=np.float64)
            self.A_cur[np.ix_(ia, ia)] += wt * np.outer(va, va)
            r0 = gw * (pts_f - (poss / 100.0) * lg_ortg)
            self.B_cur[ia, 0] += r0 * va
            self.B_cur[ia, 1] += (r0 - gw * ex3) * va

    def ingest_date(
        self, d_ord: int, day_rows: List[Any],
        day_pb: Dict[Tuple[str, str], List[Any]],
        tm_min_sum: Dict[Tuple[str, str], float],
        day_stints: Dict[str, List[Any]],
    ) -> None:
        cfg, lg_ortg, lg_3p = self.cfg, self._lg_ortg(), self._lg_3p()
        all_day_stints: List[Any] = []
        pre_tot: Dict[str, float] = {}
        for r in day_rows:
            s, gid, ht, at, st_type = int(r.season), str(r.game_id), str(r.home_team), str(r.away_team), int(r.season_type)
            poss = float(np.clip(0.5 * (float(r.home_poss_est) + float(r.away_poss_est)), 60.0, 150.0))
            h_pts, a_pts, mh, is_n = float(r.home_score), float(r.away_score), float(r.margin_home), bool(r.is_neutral)
            h3m, h3a, a3m, a3a = float(r.home_fg3m), float(r.home_fg3a), float(r.away_fg3m), float(r.away_fg3a)
            self.lg_pts_sum += h_pts + a_pts
            self.lg_poss_sum += 2.0 * poss
            self.lg_3m += h3m + a3m
            self.lg_3a += h3a + a3a
            self.lg_ftm_sum += float(r.home_ftm) + float(r.away_ftm)
            self.lg_fta_sum += float(r.home_fta) + float(r.away_fta)

            hca_v, h_pit, a_pit = (0.0 if is_n else 2.6), self.team_net_ewma.get(ht, 0.0), self.team_net_ewma.get(at, 0.0)
            h_rows, a_rows = day_pb.get((gid, ht), []), day_pb.get((gid, at), [])
            t_h = max(48.0, tm_min_sum.get((gid, ht), 240.0) / 5.0)
            t_a = max(48.0, tm_min_sum.get((gid, at), 240.0) / 5.0)

            for tid, opp_pit, sign, t_len, p_rows in ((ht, a_pit, 1.0, t_h, h_rows), (at, h_pit, -1.0, t_a, a_rows)):
                _, is_b2b_now, _ = self._team_rest_ctx(tid, d_ord)
                prev_seq, team_m = self.team_seq.get((s, tid), 0), sign * mh
                played_pids, dnp_pids, g_shares, act_list = set(), set(), {}, []
                played_tot_m = played_bpm_m = 0.0
                for pid, pname, pos, mins, o_box, d_box, is_dnp, is_st, ftm, fta, pm in p_rows:
                    if not is_dnp and mins > 0.0:
                        played_pids.add(pid)
                        ps0 = self.players.get(pid)
                        bp = pre_tot.setdefault(pid, sum(self.player_od(ps0)[:2])) if ps0 is not None else (cfg.prior_o_default + cfg.prior_d_default)
                        g_shares[pid] = mins / t_len
                        played_bpm_m += g_shares[pid] * bp
                        played_tot_m += mins
                        act_list.append((pid, pname, pos, mins, o_box, d_box, is_st, ftm, fta, pm, bp))
                    elif is_dnp:
                        dnp_pids.add(pid)
                        if (psd := self.players.get(pid)) is not None:
                            transfer_player_team(psd, tid, s, self.team_rosters, True)
                            psd.dnp_last = True

                if st_type == 2 and is_b2b_now:
                    for pid in self.team_rosters.get(tid, ()):
                        ps0 = self.players.get(pid)
                        if ps0 is not None and ps0.last_s == s and ps0.s_gp >= 5 and (prev_seq - ps0.last_seq) == 0:
                            ps0.b2b_opps += 1.0
                            if pid not in played_pids:
                                ps0.b2b_sits += 1.0

                k, c_seq = (s, tid), prev_seq + 1
                self.team_seq[k] = c_seq
                self.team_pace_sum[k] = self.team_pace_sum.get(k, 0.0) + poss
                self.team_pace_cnt[k] = self.team_pace_cnt.get(k, 0) + 1
                pnorm, dec, sdec = (100.0 / poss) * (t_len / 48.0), cfg.box_within_decay, cfg.shoot_within_decay
                exp_opp = sign * hca_v - opp_pit * (poss / 100.0)

                for pid, pname, pos, mins, o_box, d_box, is_st, ftm, fta, pm, bp in act_list:
                    if (ps := self.players.get(pid)) is None:
                        ps = _DarkoPlayerState(pid, pname, pos, tid, s)
                        self.players[pid] = ps
                        self.team_rosters.setdefault(tid, set()).add(pid)
                    else:
                        transfer_player_team(ps, tid, s, self.team_rosters, True)
                        if ps.last_s == s and ps.s_gp > 0:
                            mg = max(0, (c_seq - 1) - ps.last_seq)
                            ps.prev_missed, ps.games_back = (mg, 1) if mg >= 2 else (ps.prev_missed, min(99, ps.games_back + 1))
                        ps.name, ps.last_s = pname or ps.name, s
                        if pos:
                            ps.position, ps.role = pos, coarse_role(pos)
                    tm_exp = (played_bpm_m - (mins / t_len) * bp) * (4.0 * t_len / max(1.0, played_tot_m - mins)) * (poss / 100.0)
                    adj_pm = pm - (mins / t_len) * (exp_opp + 0.50 * tm_exp)
                    ps.eff_min = ps.eff_min * dec + mins
                    ps.eff_o_box = ps.eff_o_box * dec + o_box * pnorm
                    ps.eff_d_box = ps.eff_d_box * dec + d_box * pnorm
                    ps.eff_adj_pm = ps.eff_adj_pm * dec + adj_pm * pnorm
                    ps.eff_on_pm = ps.eff_on_pm * dec + pm * pnorm
                    ps.eff_on_min = ps.eff_on_min * dec + mins
                    if (off_m := max(0.0, t_len - mins)) > 0.0:
                        ps.eff_off_pm = ps.eff_off_pm * dec + (team_m - pm) * pnorm
                        ps.eff_off_min = ps.eff_off_min * dec + off_m
                    ps.car_ftm, ps.car_fta = ps.car_ftm * sdec + ftm, ps.car_fta * sdec + fta
                    ps.s_gp += 1
                    ps.s_min += mins
                    ps.s_starts += 1 if is_st else 0
                    ps.last_played_min, ps.last_seq, ps.dnp_last = mins, c_seq, False
                    ps.ewma_mpg = mins if ps.ewma_mpg <= 0.0 else ((1.0 - cfg.mpg_ewma_alpha) * ps.ewma_mpg + cfg.mpg_ewma_alpha * mins)
                    self.lg_obox_wsum += 36.0 * o_box * pnorm
                    self.lg_dbox_wsum += 36.0 * d_box * pnorm
                    self.lg_box_min += mins

                if g_shares:
                    update_share_ewma(self.share_fast, tid, g_shares, cfg.share_beta_fast)
                    update_share_ewma(self.share_med, tid, g_shares, cfg.share_beta_med)
                    update_share_ewma(self.share_slow, tid, g_shares, cfg.share_beta_slow)
                for pr in self.team_rosters.get(tid, ()):
                    if pr not in played_pids and pr not in dnp_pids and (psr := self.players.get(pr)) is not None:
                        psr.dnp_last = False
                self.team_prev_was_b2b[tid] = is_b2b_now
                self.team_last_ord[tid] = d_ord

            net_h = 100.0 * mh / poss
            self.team_net_ewma[ht] = 0.90 * h_pit + 0.10 * float(np.clip(net_h - hca_v + a_pit, -25.0, 25.0))
            self.team_net_ewma[at] = 0.90 * a_pit + 0.10 * float(np.clip(-net_h + hca_v + h_pit, -25.0, 25.0))

            if (g_stints := day_stints.get(gid)):
                all_day_stints.extend(g_stints)
            elif cfg.use_pre2019_game_od_fallback:
                self._ingest_game_od_fallback(
                    h_rows, a_rows, t_h, t_a, h_pts, a_pts,
                    3.0 * (h3m - h3a * lg_3p), 3.0 * (a3m - a3a * lg_3p), poss, is_n, lg_ortg,
                )
        if all_day_stints:
            self._ingest_stints_batch(all_day_stints, lg_ortg, lg_3p)


def compute_pit_darko_240_features(
    games_df: pd.DataFrame, player_box_df: pd.DataFrame, stints_df: Optional[pd.DataFrame] = None,
    *, config: Optional[DarkoRAPMConfig] = None, target_season_types: Sequence[int] = (2,), raw_dir: Path = RAW_DATA_DIR,
) -> pd.DataFrame:
    """Compute strictly PIT (`game_date < d`) Multi-Season DARKO O/D-RAPM & 240m Allocator features."""
    cfg = config or DarkoRAPMConfig()
    if stints_df is None:
        stints_df, _ = build_or_load_pbp_stints(games_df, player_box_df, raw_dir=raw_dir)
    ordered, tm_min_sum, pb_by_date = prepare_darko_pbox_by_date(games_df, player_box_df)
    st_by_date, target_st, engine, records = index_stints_by_date(stints_df), set(int(x) for x in target_season_types), _PITDarkoEngine(cfg), []
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str, d_ord = str(game_date)[:10], iso_date_ordinal(str(game_date)[:10])
        day_rows = list(grp.itertuples(index=False))
        engine.advance_date_before_emit(max(int(r.season) for r in day_rows), d_ord)
        for r in day_rows:
            if int(r.season_type) not in target_st:
                continue
            s, gid, ht, at = int(r.season), str(r.game_id), str(r.home_team), str(r.away_team)
            po_g1 = int(r.season_type) == 3
            hs, _ = engine.snapshot_team(s, ht, d_ord, playoff_g1_mode=po_g1)
            as_, _ = engine.snapshot_team(s, at, d_ord, playoff_g1_mode=po_g1)
            ew = math.exp(-min(hs["gp"], as_["gp"]) / cfg.early_prior_decay_gp)
            rec: Dict[str, Any] = {
                "game_id": gid, "season": s, "game_date": date_str, "season_type": int(r.season_type),
                "home_team": ht, "away_team": at,
                "home_darko_240_net": hs["darko_240_net"], "away_darko_240_net": as_["darko_240_net"],
                "home_team_repl_bpm": hs["team_repl_bpm"], "away_team_repl_bpm": as_["team_repl_bpm"],
                "home_darko_injury_drop": hs["darko_injury_drop"], "away_darko_injury_drop": as_["darko_injury_drop"],
            }
            for sk in SNAP_DIFF_KEYS:
                rec[f"{sk}_diff"] = hs[sk] - as_[sk]
            rec["darko_inj_edge"] = as_["darko_injury_drop"] - hs["darko_injury_drop"]
            rec["darko_damped_inj_edge"] = as_["darko_depth_damped_drop"] - hs["darko_depth_damped_drop"]
            rec["darko_early_240_diff"] = ew * (hs["darko_240_net"] - as_["darko_240_net"])
            records.append(rec)
        engine.ingest_date(d_ord, day_rows, pb_by_date.get(date_str, {}), tm_min_sum, st_by_date.get(date_str, {}))
    return pd.DataFrame(records)


def build_or_load_pit_darko_240(
    games_df: Optional[pd.DataFrame] = None, player_box_df: Optional[pd.DataFrame] = None, stints_df: Optional[pd.DataFrame] = None,
    *, config: Optional[DarkoRAPMConfig] = None, cache_path: Path = DEFAULT_DARKO_CACHE_PATH, raw_dir: Path = RAW_DATA_DIR, force_rebuild: bool = False,
) -> pd.DataFrame:
    """Build or load cached historical PIT game-level DARKO 240-min features."""
    if not force_rebuild and cache_path.is_file():
        return pd.read_parquet(cache_path)
    g_df = games_df if games_df is not None else pd.read_parquet(raw_dir / "canonical_games.parquet")
    p_df = player_box_df if player_box_df is not None else pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    s_df = stints_df if stints_df is not None else build_or_load_pbp_stints(g_df, p_df, raw_dir=raw_dir)[0]
    df = compute_pit_darko_240_features(g_df, p_df, s_df, config=config, target_season_types=(2,), raw_dir=raw_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df


def export_latest_team_darko_240(
    season: int = 2027, games_df: Optional[pd.DataFrame] = None, player_box_df: Optional[pd.DataFrame] = None,
    injuries_by_team: Optional[Dict[str, List[Dict[str, Any]]]] = None, raw_dir: Path = RAW_DATA_DIR,
    *, stints_df: Optional[pd.DataFrame] = None, as_of_date: Optional[str] = None,
    team_is_b2b: Optional[Dict[str, bool]] = None, config: Optional[DarkoRAPMConfig] = None,
) -> Dict[str, Dict[str, Any]]:
    """Export pure-JSON-serializable live per-team DARKO 240-min scalars & active/replacement rosters."""
    cfg, rdir = config or DarkoRAPMConfig(), Path(raw_dir)
    g_df = games_df if games_df is not None else pd.read_parquet(rdir / "canonical_games.parquet")
    p_df = player_box_df if player_box_df is not None else pd.read_parquet(rdir / "canonical_player_box.parquet")
    s_df = stints_df if stints_df is not None else build_or_load_pbp_stints(g_df, p_df, raw_dir=rdir)[0]
    if as_of_date is not None:
        cut = str(as_of_date)[:10]
        g_sub = g_df[g_df["game_date"].astype(str).str[:10] < cut].copy()
        p_sub = p_df[p_df["game_date"].astype(str).str[:10] < cut].copy()
        s_sub = s_df[s_df["game_date"].astype(str).str[:10] < cut].copy()
    else:
        g_sub, p_sub, s_sub = g_df, p_df, s_df

    ordered, tm_min_sum, pb_by_date = prepare_darko_pbox_by_date(g_sub, p_sub)
    st_by_date, engine, last_ord = index_stints_by_date(s_sub), _PITDarkoEngine(cfg), 0
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str, last_ord = str(game_date)[:10], iso_date_ordinal(str(game_date)[:10])
        day_rows = list(grp.itertuples(index=False))
        engine.advance_date_before_emit(max(int(r.season) for r in day_rows), last_ord, allow_solve=False)
        engine.ingest_date(last_ord, day_rows, pb_by_date.get(date_str, {}), tm_min_sum, st_by_date.get(date_str, {}))

    target_ord = iso_date_ordinal(as_of_date) if as_of_date is not None else (last_ord + 1)
    engine.advance_date_before_emit(season, target_ord, allow_solve=False)
    engine.solve_darko_rapm()

    out: Dict[str, Dict[str, Any]] = {}
    for tid in sorted(engine.team_rosters):
        b2b_flag = team_is_b2b.get(tid) if team_is_b2b is not None else None
        live_inj = injuries_by_team.get(tid, []) if injuries_by_team is not None else None
        snap, roster = engine.snapshot_team(season, tid, target_ord, is_b2b_override=b2b_flag, live_injuries=live_inj)
        _, inf_b2b, _ = engine._team_rest_ctx(tid, target_ord)
        eff_b2b = inf_b2b if b2b_flag is None else bool(b2b_flag)
        out[tid] = {
            **{k: round(float(v), 4) for k, v in snap.items()},
            "is_b2b": bool(eff_b2b),
            "questionable_sit_prob": round(cfg.live_q_b2b_prob if eff_b2b else cfg.live_q_rest_prob, 3),
            "replacement_bench": [r for r in roster if r["added_repl_mpg"] >= 0.5],
            "roster": roster,
        }
    return out
