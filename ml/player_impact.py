"""Strictly point-in-time (PIT) NBA Player Impact (Bayesian Joint-RAPM, BPM & PAR) engine.

Processes canonical box scores chronologically by date so every feature for a
game on date `d` uses ONLY games strictly before `d` (`game_date < d`).

Upgraded for Regular Season v2 with:
  - Empirical 2015-2020 RAPM-fitted box weights + coaches' role prior
  - Bayesian box-prior-centered Joint Game-Margin + Staggered On-Off RAPM
  - DNP-vs-Inactive absence curve + mid-game exit detection + trade MPG preservation
  - 240-min unclamped `roster_par_net`, 5.0-sum EWMA `lineup_med_net` & `lineup_upgrade`,
    and `top3_par` / `top2_par` / `best_par` star concentration metrics
  - `export_latest_team_par_features(...)` for zero train/serve skew in live serving
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ml.player_impact_helpers import (
    INJURY_WEIGHTS,
    SNAP_KEYS,
    STAT_COLS,
    W_BOX_EMP2020,
    W_BOX_V1,
    PlayerImpactConfig,
    _PlayerState,
    compute_team_par_snapshot,
    ingest_rapm_game_equations,
    iso_date_ordinal,
    prepare_pbox_by_date,
    transfer_player_team,
    update_share_ewma,
)

__all__ = [
    "INJURY_WEIGHTS",
    "PlayerImpactConfig",
    "STAT_COLS",
    "W_BOX_EMP2020",
    "W_BOX_V1",
    "compute_pit_player_impact",
    "compute_pit_rosters_as_of",
    "export_latest_team_par_features",
]

_DEFAULT_PACE = 100.0
_HCA_IDX = 0
_INIT_RAPM_CAP = 2048


class _PITPlayerImpactEngine:
    """Chronological state machine updating player BPM/RAPM/PAR strictly after each date."""

    def __init__(self, config: Optional[PlayerImpactConfig] = None) -> None:
        self.cfg = config or PlayerImpactConfig()
        self.players: Dict[str, _PlayerState] = {}
        self.team_rosters: Dict[str, set[str]] = {}
        self.team_seq: Dict[Tuple[int, str], int] = {}
        self.team_pace_sum: Dict[Tuple[int, str], float] = {}
        self.team_pace_cnt: Dict[Tuple[int, str], int] = {}
        self.team_net_ewma: Dict[str, float] = {}
        self.share_fast: Dict[str, Dict[str, float]] = {}
        self.share_med: Dict[str, Dict[str, float]] = {}
        self.share_slow: Dict[str, Dict[str, float]] = {}
        self.lg_raw_wsum: float = 0.0
        self.lg_min_wsum: float = 0.0
        self.cur_season: Optional[int] = None

        self.use_rapm: bool = self.cfg.w_rapm > 1e-6
        self.rapm_pids: List[str] = []
        self.rapm_map: Dict[str, int] = {}
        self.rapm_cap: int = _INIT_RAPM_CAP
        self.A_r: Optional[np.ndarray] = (
            np.zeros((self.rapm_cap + 1, self.rapm_cap + 1), dtype=np.float64)
            if self.use_rapm
            else None
        )
        self.b_r: Optional[np.ndarray] = (
            np.zeros(self.rapm_cap + 1, dtype=np.float64) if self.use_rapm else None
        )
        self.rapm_vals: Dict[str, float] = {}
        self.last_r_ord: Optional[int] = None
        self.last_r_solve: Optional[int] = None

    def _ensure_rapm_pid(self, pid: str) -> int:
        idx = self.rapm_map.get(pid)
        if idx is not None:
            return idx
        idx = 1 + len(self.rapm_pids)
        if idx > self.rapm_cap:
            new_cap = self.rapm_cap * 2
            new_A = np.zeros((new_cap + 1, new_cap + 1), dtype=np.float64)
            new_b = np.zeros(new_cap + 1, dtype=np.float64)
            old_n = self.rapm_cap + 1
            new_A[:old_n, :old_n] = self.A_r
            new_b[:old_n] = self.b_r
            self.A_r, self.b_r, self.rapm_cap = new_A, new_b, new_cap
        self.rapm_pids.append(pid)
        self.rapm_map[pid] = idx
        return idx

    def _league_raw36(self) -> float:
        if self.lg_min_wsum < 500.0:
            return 7.5 if self.cfg.use_emp_box_weights else 13.5
        return self.lg_raw_wsum / self.lg_min_wsum

    def _team_pace(self, season: int, tid: str) -> float:
        cnt = self.team_pace_cnt.get((season, tid), 0)
        if cnt > 0:
            return self.team_pace_sum[(season, tid)] / cnt
        prev_cnt = self.team_pace_cnt.get((season - 1, tid), 0)
        if prev_cnt > 0:
            return self.team_pace_sum[(season - 1, tid)] / prev_cnt
        return _DEFAULT_PACE

    def _box_prior(self, ps: _PlayerState, lg_r36: float) -> float:
        cfg = self.cfg
        if ps.eff_min <= 1e-6:
            return cfg.bpm_prior
        pm_sh = ps.eff_min / (ps.eff_min + cfg.pm_shrink_min)
        oo = 0.0
        if cfg.w_onoff > 0.0 and ps.eff_on_min > 1.0 and ps.eff_off_min > 1.0:
            hm = (ps.eff_on_min * ps.eff_off_min) / (ps.eff_on_min + ps.eff_off_min)
            oo = (
                36.0
                * (ps.eff_on_pm / ps.eff_on_min - ps.eff_off_pm / ps.eff_off_min)
                * (hm / (hm + cfg.onoff_shrink_min))
            )
        raw36 = (
            (36.0 / ps.eff_min)
            * (
                ps.eff_box
                + (cfg.w_raw_pm * ps.eff_pm + cfg.w_rel_pm * ps.eff_rel_pm + cfg.w_adj_pm * ps.eff_adj_pm) * pm_sh
            )
            + cfg.w_onoff * oo
        )
        sh = ps.eff_min / (ps.eff_min + cfg.bpm_shrink_min)
        bpm = ((raw36 - lg_r36) * cfg.bpm_scale) * sh + cfg.bpm_prior * (1.0 - sh)
        if cfg.w_role_mpg != 0.0 or cfg.w_role_starter != 0.0:
            if ps.s_gp > 0:
                wp = max(0.0, 8.0 - float(ps.s_gp)) * 0.5
                r_mpg = (ps.s_min + wp * ps.prior_mpg) / (ps.s_gp + wp) if ps.prior_gp >= 10 else (ps.s_min / ps.s_gp)
                r_st = (ps.s_starts + wp * ps.prior_st_rate) / (ps.s_gp + wp) if ps.prior_gp >= 10 else (ps.s_starts / ps.s_gp)
                rc = (ps.s_gp + min(ps.prior_gp, 20)) / (ps.s_gp + min(ps.prior_gp, 20) + 10.0)
            elif ps.prior_gp >= 5:
                r_mpg, r_st, rc = ps.prior_mpg, ps.prior_st_rate, ps.prior_gp / (ps.prior_gp + 10.0)
            else:
                r_mpg, r_st, rc = 18.0, 0.25, 0.0
            bpm += rc * (cfg.w_role_mpg * (r_mpg - 20.0) + cfg.w_role_starter * (r_st - 0.35))
        return float(max(cfg.bpm_clip_low, min(cfg.bpm_clip_high, bpm)))

    def player_bpm(self, ps: _PlayerState, lg_r36: float) -> float:
        b0 = self._box_prior(ps, lg_r36)
        if self.use_rapm and ps.pid in self.rapm_vals:
            blended = (1.0 - self.cfg.w_rapm) * b0 + self.cfg.w_rapm * self.rapm_vals[ps.pid]
            return float(max(self.cfg.bpm_clip_low, min(self.cfg.bpm_clip_high, blended)))
        return b0

    def solve_rapm(self, lg_r36: float) -> None:
        if not self.use_rapm or self.A_r is None or self.b_r is None:
            return
        n_used = 1 + len(self.rapm_pids)
        act = [i for i in range(1, n_used) if self.A_r[i, i] > 1e-3]
        if not act:
            return
        sel = [_HCA_IDX] + act
        prior = np.array(
            [2.6] + [self._box_prior(self.players[self.rapm_pids[i - 1]], lg_r36) for i in act],
            dtype=np.float64,
        )
        A_sub = self.A_r[np.ix_(sel, sel)].copy()
        reg = np.full(len(sel), self.cfg.rapm_lambda, dtype=np.float64)
        reg[0] = 5.0
        A_sub[np.arange(len(sel)), np.arange(len(sel))] += reg
        sol = np.clip(
            np.linalg.solve(A_sub, self.b_r[sel] + reg * prior)[1:],
            self.cfg.bpm_clip_low,
            self.cfg.bpm_clip_high,
        )
        for j, i in enumerate(act):
            self.rapm_vals[self.rapm_pids[i - 1]] = float(sol[j])

    def advance_date_before_emit(self, max_season: int, d_ord: int) -> float:
        """Apply offseason decay and RAPM time decay strictly before emitting date `d`."""
        cfg = self.cfg
        if self.cur_season is None:
            self.cur_season = max_season
        elif max_season > self.cur_season:
            self.lg_raw_wsum *= 0.25
            self.lg_min_wsum *= 0.25
            for ps in self.players.values():
                if ps.last_s == self.cur_season and ps.s_gp > 0:
                    ps.prior_mpg = ps.role_prior_mpg = ps.s_min / ps.s_gp
                    ps.prior_gp, ps.prior_team, ps.prior_st_rate = ps.s_gp, ps.tid, ps.s_starts / ps.s_gp
                elif ps.last_s < self.cur_season:
                    ps.prior_gp, ps.role_prior_mpg = int(ps.prior_gp * 0.5), ps.prior_mpg * 0.85
                if ps.eff_min > 0.0:
                    dm = min(ps.eff_min * cfg.prior_season_decay, cfg.prior_max_eff_min)
                    sc = dm / ps.eff_min
                    ps.eff_min = dm
                    ps.eff_box *= sc
                    ps.eff_pm *= sc
                    ps.eff_rel_pm *= sc
                    ps.eff_adj_pm *= sc
                    ps.eff_on_pm *= sc
                    ps.eff_on_min *= sc
                    ps.eff_off_pm *= sc
                    ps.eff_off_min *= sc
                ps.s_gp = ps.s_starts = ps.prev_missed = 0
                ps.s_min = ps.last_played_min = 0.0
                ps.last_seq, ps.dnp_last, ps.games_back = -1, False, 99
            for tid in list(self.team_net_ewma):
                self.team_net_ewma[tid] *= 0.60
            self.share_fast.clear()
            self.share_med.clear()
            for tid, sd in list(self.share_slow.items()):
                self.share_slow[tid] = {p: v * cfg.slow_share_prior_carry for p, v in sd.items() if v > 0.05}
            self.cur_season = max_season

        lg_r36 = self._league_raw36()
        if self.use_rapm and self.A_r is not None and self.b_r is not None:
            if self.last_r_ord is not None and d_ord > self.last_r_ord:
                g_dec = math.exp(-math.log(2.0) * (d_ord - self.last_r_ord) / cfg.rapm_half_life)
                n_used = 1 + len(self.rapm_pids)
                self.A_r[:n_used, :n_used] *= g_dec
                self.b_r[:n_used] *= g_dec
            self.last_r_ord = d_ord
            if self.last_r_solve is None or (d_ord - self.last_r_solve) >= cfg.rapm_solve_days:
                self.solve_rapm(lg_r36)
                self.last_r_solve = d_ord
        return lg_r36

    def _share_net(self, tid: str, sd_map: Dict[str, Dict[str, float]], lg_r36: float, pace_sc: float) -> Tuple[float, float]:
        sd = sd_map.get(tid)
        if not sd:
            return 0.0, 0.0
        tot_sh = w_bpm = 0.0
        for pid, sh in sd.items():
            if sh > 1e-4:
                ps = self.players.get(pid)
                w_bpm += sh * (self.player_bpm(ps, lg_r36) if ps is not None else self.cfg.bpm_prior)
                tot_sh += sh
        return ((w_bpm * (5.0 / tot_sh)) * pace_sc, tot_sh) if tot_sh > 1e-4 else (0.0, 0.0)

    def snapshot_team(
        self,
        season: int,
        tid: str,
        lg_r36: float,
        *,
        live_injuries: Optional[List[Dict[str, Any]]] = None,
        playoff_g1_mode: bool = False,
    ) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
        pids = self.team_rosters.get(tid)
        if not pids:
            return {k: 0.0 for k in SNAP_KEYS}, []
        pace_sc = self._team_pace(season, tid) / 100.0
        share_nets = (
            self._share_net(tid, self.share_fast, lg_r36, pace_sc),
            self._share_net(tid, self.share_med, lg_r36, pace_sc),
            self._share_net(tid, self.share_slow, lg_r36, pace_sc),
        )
        return compute_team_par_snapshot(
            season=season,
            tid=tid,
            seq=self.team_seq.get((season, tid), 0),
            pace_sc=pace_sc,
            pids=pids,
            players=self.players,
            bpm_fn=lambda ps: self.player_bpm(ps, lg_r36),
            share_nets=share_nets,
            cfg=self.cfg,
            live_injuries=live_injuries,
            playoff_g1_mode=playoff_g1_mode,
        )

    def ingest_date(
        self,
        date_str: str,
        day_rows: List[Any],
        day_pb: Dict[Tuple[str, str], List[Tuple[str, str, str, float, float, float, bool, bool]]],
        tm_min_sum: Dict[Tuple[str, str], float],
        lg_r36: float,
    ) -> None:
        """Ingest completed games and box rows strictly AFTER emitting features for `date_str`."""
        cfg = self.cfg
        pre_bpm: Dict[str, float] = {}

        for r in day_rows:
            s, gid, ht, at = int(r.season), str(r.game_id), str(r.home_team), str(r.away_team)
            poss = float(np.clip(0.5 * (float(r.home_poss_est) + float(r.away_poss_est)), 60.0, 150.0))
            mh, is_n = float(r.margin_home), bool(r.is_neutral)
            hca_v, h_pit, a_pit = (0.0 if is_n else 2.6), self.team_net_ewma.get(ht, 0.0), self.team_net_ewma.get(at, 0.0)

            for tid in (ht, at):
                k = (s, tid)
                self.team_seq[k] = self.team_seq.get(k, 0) + 1
                self.team_pace_sum[k] = self.team_pace_sum.get(k, 0.0) + poss
                self.team_pace_cnt[k] = self.team_pace_cnt.get(k, 0) + 1

            h_rows, a_rows = day_pb.get((gid, ht), []), day_pb.get((gid, at), [])
            t_h_r = max(48.0, tm_min_sum.get((gid, ht), 240.0) / 5.0)
            t_a_r = max(48.0, tm_min_sum.get((gid, at), 240.0) / 5.0)
            t_h, t_a = (t_h_r, t_a_r) if cfg.use_exact_ot_len else (48.0, 48.0)

            for tid, opp_pit, sign, t_len, p_rows in ((ht, a_pit, 1.0, t_h, h_rows), (at, h_pit, -1.0, t_a, a_rows)):
                team_m, played_bpm_m, played_tot_m = sign * mh, 0.0, 0.0
                played_pids, dnp_pids, act_list, g_shares = set(), set(), [], {}

                for pid, pname, pos, mins, box_tot, pm, is_dnp, is_st in p_rows:
                    if not is_dnp and mins > 0.0:
                        played_pids.add(pid)
                        ps0 = self.players.get(pid)
                        bp = pre_bpm.setdefault(pid, self.player_bpm(ps0, lg_r36)) if ps0 is not None else cfg.bpm_prior
                        g_shares[pid] = mins / t_len
                        played_bpm_m += g_shares[pid] * bp
                        played_tot_m += mins
                        act_list.append((pid, pname, pos, mins, box_tot, pm, is_st, bp))
                    elif is_dnp:
                        dnp_pids.add(pid)
                        if (cfg.use_dnp_curve or cfg.fix_trade_mpg) and (psd := self.players.get(pid)) is not None:
                            if cfg.fix_trade_mpg:
                                transfer_player_team(psd, tid, s, self.team_rosters, True)
                            psd.dnp_last = True

                if g_shares:
                    update_share_ewma(self.share_fast, tid, g_shares, cfg.share_beta_fast)
                    update_share_ewma(self.share_med, tid, g_shares, cfg.share_beta_med)
                    update_share_ewma(self.share_slow, tid, g_shares, cfg.share_beta_slow)

                for pr in self.team_rosters.get(tid, ()):
                    if pr not in played_pids and pr not in dnp_pids and (psr := self.players.get(pr)) is not None:
                        psr.dnp_last = False

                pnorm = ((100.0 / poss) * (t_len / 48.0)) if cfg.use_pace_norm else 1.0
                exp_opp, c_seq, dec = sign * hca_v - opp_pit * (poss / 100.0), self.team_seq[(s, tid)], cfg.within_season_decay

                for pid, pname, pos, mins, box_tot, pm, is_st, bp in act_list:
                    ps = self.players.get(pid)
                    if ps is None:
                        ps = _PlayerState(pid, pname, pos, tid, s)
                        self.players[pid] = ps
                        self.team_rosters.setdefault(tid, set()).add(pid)
                    else:
                        transfer_player_team(ps, tid, s, self.team_rosters, cfg.fix_trade_mpg)
                        if ps.last_s == s and ps.s_gp > 0:
                            mg = max(0, (c_seq - 1) - ps.last_seq)
                            ps.prev_missed, ps.games_back = (mg, 1) if mg >= 2 else (ps.prev_missed, min(99, ps.games_back + 1))
                        ps.name = pname or ps.name
                        ps.position = pos or ps.position
                        ps.last_s = s

                    tm_exp = (played_bpm_m - (mins / t_len) * bp) * (4.0 * t_len / max(1.0, played_tot_m - mins)) * (poss / 100.0)
                    adj_pm = pm - (mins / t_len) * (exp_opp + 0.50 * tm_exp)
                    ps.eff_min = ps.eff_min * dec + mins
                    ps.eff_box = ps.eff_box * dec + box_tot * pnorm
                    ps.eff_pm = ps.eff_pm * dec + pm * pnorm
                    ps.eff_rel_pm = ps.eff_rel_pm * dec + (pm - team_m * (mins / t_len)) * pnorm
                    ps.eff_adj_pm = ps.eff_adj_pm * dec + adj_pm * pnorm
                    ps.eff_on_pm = ps.eff_on_pm * dec + pm * pnorm
                    ps.eff_on_min = ps.eff_on_min * dec + mins
                    if (off_m := max(0.0, t_len - mins)) > 0.0:
                        ps.eff_off_pm = ps.eff_off_pm * dec + (team_m - pm) * pnorm
                        ps.eff_off_min = ps.eff_off_min * dec + off_m

                    ps.s_gp += 1
                    ps.s_min += mins
                    ps.s_starts += 1 if is_st else 0
                    ps.last_played_min, ps.last_seq, ps.last_played_date, ps.dnp_last = mins, c_seq, date_str, False
                    ps.ewma_mpg = mins if ps.ewma_mpg <= 0.0 else ((1.0 - cfg.mpg_ewma_alpha) * ps.ewma_mpg + cfg.mpg_ewma_alpha * mins)
                    self.lg_raw_wsum += 36.0 * ((box_tot + 0.14 * pm) if cfg.legacy_v1_mode else (box_tot * pnorm))
                    self.lg_min_wsum += mins

            if self.use_rapm and self.A_r is not None and self.b_r is not None:
                ingest_rapm_game_equations(
                    self.A_r, self.b_r, self._ensure_rapm_pid, self.rapm_map, _HCA_IDX,
                    h_rows, a_rows, t_h_r, t_a_r, mh, poss, is_n,
                    cfg.rapm_use_onoff_eq, cfg.rapm_onoff_wt,
                )

            net_h = 100.0 * mh / poss
            self.team_net_ewma[ht] = 0.90 * h_pit + 0.10 * float(np.clip(net_h - hca_v + a_pit, -25.0, 25.0))
            self.team_net_ewma[at] = 0.90 * a_pit + 0.10 * float(np.clip(-net_h + hca_v + h_pit, -25.0, 25.0))


def compute_pit_player_impact(
    games_df: pd.DataFrame,
    player_box_df: pd.DataFrame,
    *,
    config: Optional[PlayerImpactConfig] = None,
    target_season_type: Optional[int] = 2,
) -> pd.DataFrame:
    """Compute strictly PIT (`game_date < d`) Bayesian Joint-RAPM & PAR matchup features."""
    cfg = config or PlayerImpactConfig()
    ordered, tm_min_sum, by_date = prepare_pbox_by_date(
        games_df, player_box_df, use_emp_box=cfg.use_emp_box_weights
    )
    engine = _PITPlayerImpactEngine(cfg)
    records: List[Dict[str, Any]] = []

    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str = str(game_date)
        d_ord = iso_date_ordinal(date_str)
        day_rows = list(grp.itertuples(index=False))
        max_season = max(int(r.season) for r in day_rows)
        lg_r36 = engine.advance_date_before_emit(max_season, d_ord)

        for r in day_rows:
            if target_season_type is not None and int(r.season_type) != target_season_type:
                continue
            s, gid, ht, at = int(r.season), str(r.game_id), str(r.home_team), str(r.away_team)
            hs, _ = engine.snapshot_team(s, ht, lg_r36)
            as_, _ = engine.snapshot_team(s, at, lg_r36)
            records.append(
                {
                    "game_id": gid, "season": s, "game_date": date_str, "home_team": ht, "away_team": at,
                    "home_active_par": hs["active_par"], "away_active_par": as_["active_par"],
                    "active_par_diff": hs["active_par"] - as_["active_par"],
                    "home_missing_par": hs["missing_par"], "away_missing_par": as_["missing_par"],
                    "missing_par_diff": hs["missing_par"] - as_["missing_par"],
                    "injury_adj_pts": cfg.injury_dampen * (as_["missing_par"] - hs["missing_par"]),
                    "home_roster_par_net": hs["roster_par_net"], "away_roster_par_net": as_["roster_par_net"],
                    "roster_par_net_diff": hs["roster_par_net"] - as_["roster_par_net"],
                    "home_lineup_med_net": hs["lineup_med_net"], "away_lineup_med_net": as_["lineup_med_net"],
                    "lineup_med_diff": hs["lineup_med_net"] - as_["lineup_med_net"],
                    "home_lineup_fast_net": hs["lineup_fast_net"], "away_lineup_fast_net": as_["lineup_fast_net"],
                    "home_lineup_slow_net": hs["lineup_slow_net"], "away_lineup_slow_net": as_["lineup_slow_net"],
                    "home_lineup_upgrade": hs["lineup_upgrade"], "away_lineup_upgrade": as_["lineup_upgrade"],
                    "lineup_upgrade_diff": hs["lineup_upgrade"] - as_["lineup_upgrade"],
                    "home_top3_par": hs["top3_par"], "away_top3_par": as_["top3_par"],
                    "top3_par_diff": hs["top3_par"] - as_["top3_par"],
                    "home_top2_par": hs["top2_par"], "away_top2_par": as_["top2_par"],
                    "top2_par_diff": hs["top2_par"] - as_["top2_par"],
                    "home_best_par": hs["best_par"], "away_best_par": as_["best_par"],
                    "best_par_diff": hs["best_par"] - as_["best_par"],
                    "home_top8_par": hs["top8_par"], "away_top8_par": as_["top8_par"],
                    "top8_par_diff": hs["top8_par"] - as_["top8_par"],
                    "home_star_out_par": hs["star_out_par"], "away_star_out_par": as_["star_out_par"],
                }
            )

        engine.ingest_date(date_str, day_rows, by_date.get(date_str, {}), tm_min_sum, lg_r36)

    return pd.DataFrame(records)


def _run_engine_until(
    games_df: pd.DataFrame,
    player_box_df: pd.DataFrame,
    season: int,
    *,
    config: Optional[PlayerImpactConfig] = None,
    as_of_date: Optional[str] = None,
) -> Tuple[_PITPlayerImpactEngine, float]:
    cfg = config or PlayerImpactConfig()
    if as_of_date is not None:
        g_sub = games_df[games_df["game_date"].astype(str) < str(as_of_date)].copy()
        p_sub = player_box_df[player_box_df["game_date"].astype(str) < str(as_of_date)].copy()
    else:
        g_sub, p_sub = games_df, player_box_df

    ordered, tm_min_sum, by_date = prepare_pbox_by_date(
        g_sub, p_sub, use_emp_box=cfg.use_emp_box_weights
    )
    engine = _PITPlayerImpactEngine(cfg)
    last_ord = 0
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str = str(game_date)
        last_ord = iso_date_ordinal(date_str)
        day_rows = list(grp.itertuples(index=False))
        max_s = max(int(r.season) for r in day_rows)
        lg_r36 = engine.advance_date_before_emit(max_s, last_ord)
        engine.ingest_date(date_str, day_rows, by_date.get(date_str, {}), tm_min_sum, lg_r36)

    target_ord = iso_date_ordinal(as_of_date) if as_of_date is not None else last_ord
    lg_r36 = engine.advance_date_before_emit(season, target_ord)
    engine.solve_rapm(lg_r36)
    return engine, lg_r36


def export_latest_team_par_features(
    games_df: pd.DataFrame,
    player_box_df: pd.DataFrame,
    season: int,
    *,
    config: Optional[PlayerImpactConfig] = None,
    as_of_date: Optional[str] = None,
    injuries_by_team: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Export exact live per-team PAR scalars & rosters with zero train/serve skew."""
    engine, lg_r36 = _run_engine_until(
        games_df, player_box_df, season, config=config, as_of_date=as_of_date
    )
    out: Dict[str, Dict[str, Any]] = {}
    for tid in sorted(engine.team_rosters):
        live_inj = injuries_by_team.get(tid, []) if injuries_by_team is not None else None
        snap, roster_rows = engine.snapshot_team(season, tid, lg_r36, live_injuries=live_inj)
        out[tid] = {
            "active_par": round(snap["active_par"], 4),
            "missing_par": round(snap["missing_par"], 4),
            "roster_par_net": round(snap["roster_par_net"], 4),
            "lineup_med_net": round(snap["lineup_med_net"], 4),
            "lineup_fast_net": round(snap["lineup_fast_net"], 4),
            "lineup_slow_net": round(snap["lineup_slow_net"], 4),
            "lineup_upgrade": round(snap["lineup_upgrade"], 4),
            "top3_par": round(snap["top3_par"], 4),
            "top2_par": round(snap["top2_par"], 4),
            "best_par": round(snap["best_par"], 4),
            "top8_par": round(snap["top8_par"], 4),
            "roster": roster_rows,
        }
    return out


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
    engine, lg_r36 = _run_engine_until(
        games_df, player_box_df, season, config=cfg, as_of_date=as_of_date
    )
    rosters: Dict[str, List[Dict[str, Any]]] = {}
    for tid, pids in sorted(engine.team_rosters.items()):
        pace = engine._team_pace(season, tid)
        seq = engine.team_seq.get((season, tid), 0)
        rows: List[Dict[str, Any]] = []
        for pid in pids:
            ps = engine.players[pid]
            if ps.last_s != season or ps.s_gp <= 0:
                continue
            bpm = engine.player_bpm(ps, lg_r36)
            mpg = ps.s_min / max(1, ps.s_gp)
            par_pts = max(0.0, bpm - cfg.replacement_bpm) * (mpg / 48.0) * (pace / 100.0)
            missed = max(0, seq - ps.last_seq)
            rows.append(
                {
                    "player_id": ps.pid, "name": ps.name, "team_id": tid, "position": ps.position,
                    "gp": ps.s_gp, "mpg": round(mpg, 1), "bpm_pit": round(bpm, 2),
                    "par_pts": round(par_pts, 2), "missed_streak": missed,
                }
            )
        rows.sort(key=lambda r: (r["par_pts"], r["mpg"]), reverse=True)
        rosters[tid] = rows[: cfg.max_roster_size]
    return rosters
