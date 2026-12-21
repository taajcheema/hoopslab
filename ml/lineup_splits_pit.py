"""Strictly PIT (`game_date < d`) Starter/Bench Unit Splits, Archetype Collapse,
Live-Ball vs. Dead-Ball Turnovers, Rolling Top-6 Load & Empirical Bayes Team HCA (`v8c`).

Lockstep two-phase chronological state machine (emit `< d`, then ingest `d`):
  a) Starter-Unit (`>=4` starters) vs. Bench-Unit (`<=2` starters) non-GT split ratings
     from `pbp_stints_2019_2027.parquet` + `canonical_player_box.starter`, including
     Empirical-Bayes PBP+DARKO starter-to-bench injury/B2B shift (`bench_x_injury_b2b_diff`)
     and DARKO bench-gap injury/B2B shift (`bench_gap_inj_b2b_diff`).
  b) Roster Archetype Structural Collapse & Active Spacing: sole rim-anchor absence
     (`BLK/36` + DARKO D-RAPM, no active backup `BLK/36 >= 1.5`), primary initiator absence
     without secondary creator, and active 8-man career-FT%/3P%-shrunk shooter gravity.
  c) Live-Ball (`opp_stl`) vs. Dead-Ball (`tov - opp_stl`) Turnover Split (opp-adjusted PIT
     Ridge + PPP-weighted value + `O_i x D_j` live-TOV collision) across 2015-2027.
  d) Active top-6 rolling 7-day / 4-day minutes (`top6_min_7d_diff`, `top6_min_4d_diff`) &
     4-year trailing Schur-complement Empirical Bayes Team HCA (`team_eb_hca`, `0.0` neutral).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ml.darko_allocator import DarkoRAPMConfig, allocate_240_minutes, index_stints_by_date, live_absence_prob, prepare_darko_pbox_by_date
from ml.darko_rapm_pit import _PITDarkoEngine
from ml.features_pit_helpers import REPO_ROOT, _parse_iso_date, _soft_cap_delta, rank1_od_update
from ml.player_impact_helpers import absence_probability, iso_date_ordinal, resolve_live_injury_map
from ml.stint_rapm_pit import build_or_load_pbp_stints

__all__ = [
    "DEFAULT_SPLITS_CACHE_PATH", "SPLITS_V8_ALL_FEATURES", "SPLITS_V8_GROUPS",
    "VENUE_ZERO_ON_NEUTRAL_V8C", "SplitsV8Config", "build_or_load_pit_splits_v8",
    "compute_pit_splits_v8_features", "compute_splits_v8_matchup_features", "export_latest_team_splits_v8",
]

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_SPLITS_CACHE_PATH = RAW_DATA_DIR / "pit_splits_tov_v8.parquet"

SPLITS_V8_GROUPS: Dict[str, Tuple[str, ...]] = {
    "A_starter_bench": (
        "starter_unit_net_diff", "bench_unit_net_diff", "adj_starter_unit_net_diff", "adj_bench_unit_net_diff",
        "bench_minus_starter_diff", "raw_bench_x_injury_b2b_diff", "bench_x_injury_b2b_diff", "bench_gap_inj_b2b_diff",
    ),
    "B_archetype_spacing": (
        "missing_rim_anchor_diff", "missing_rim_anchor_conf_diff", "rim_collapse_all_diff", "strict_sole_rim_diff",
        "missing_primary_initiator_diff", "missing_primary_initiator_conf_diff", "initiator_collapse_all_diff",
        "strict_sole_init_diff", "archetype_collapse_combo_diff", "active_spacing_index_diff",
        "spacing_inj_delta_diff", "nonshooter_clog_diff",
    ),
    "C_live_dead_tov": (
        "live_ball_tov_net_diff", "dead_ball_tov_net_diff", "live_ball_tov_off_diff", "live_ball_tov_def_diff",
        "weighted_tov_ppp_net_diff", "live_tov_collision_diff", "live_tov_excess_diff",
    ),
    "D_load_and_eb_hca": ("top6_min_7d_diff", "top6_min_4d_diff", "top6_load_excess_7d_diff", "team_eb_hca", "team_eb_hca_strong"),
}
SPLITS_V8_ALL_FEATURES: Tuple[str, ...] = tuple(f for g in SPLITS_V8_GROUPS.values() for f in g)
VENUE_ZERO_ON_NEUTRAL_V8C: frozenset[str] = frozenset(
    {"team_eb_hca", "team_eb_hca_strong", "home_return_from_roadtrip", "altitude_shock", "nat_tv_hca"}
)


@dataclass(frozen=True)
class SplitsV8Config:
    """Hyperparameters for strictly PIT v8c splits, archetype, TOV & EB HCA engine."""
    unit_half_life_days: float = 70.0; unit_season_carry: float = 0.35
    eb_prior_poss_st: float = 500.0; eb_prior_poss_bn: float = 450.0; eb_gap_shrink_poss: float = 600.0
    unit_ridge_lambda_st: float = 18.0; unit_ridge_lambda_bn: float = 24.0; unit_hca_lambda: float = 2.0
    unit_luck_3p_off: float = 0.35; unit_luck_3p_def: float = 0.65
    role_season_decay: float = 0.72; role_max_eff_min: float = 1800.0; role_within_decay: float = 0.995; role_shrink_min: float = 300.0
    shoot_season_carry: float = 0.92; eb_k_ft: float = 100.0; eb_k_3r: float = 150.0; eb_k_3p: float = 600.0
    eb_a_ft_to_3p: float = 0.14; eb_a_3r_to_3p: float = 0.04
    rim_min_mpg: float = 22.0; rim_backup_blk36: float = 1.5; init_min_mpg: float = 22.0
    tov_ridge_alpha: float = 12.0; tov_hca_alpha: float = 1.5; tov_half_life_days: float = 70.0; tov_season_carry: float = 0.42
    hca_window_seasons: int = 4; hca_season_decay: float = 0.85; hca_eb_lambda: float = 180.0; hca_eb_lambda_strong: float = 90.0
    hca_margin_cap: float = 22.0; include_prior_playoffs: bool = True


class _PlayerArchState:
    __slots__ = (
        "r_min", "eff_blk", "eff_ast", "eff_usg",
        "car_ftm", "car_fta", "car_3m", "car_3a", "car_fga", "car_min", "recent_mins",
    )

    def __init__(self) -> None:
        self.r_min = self.eff_blk = self.eff_ast = self.eff_usg = 0.0
        self.car_ftm = self.car_fta = self.car_3m = self.car_3a = self.car_fga = self.car_min = 0.0
        self.recent_mins: Deque[Tuple[int, float]] = deque(maxlen=12)


def _prepare_arch_pbox_by_date(
    player_box_df: pd.DataFrame,
) -> Tuple[Dict[str, Dict[Tuple[str, str], List[Tuple[Any, ...]]]], Dict[Tuple[str, str], set[str]]]:
    """Group archetype box stats strictly by (game_date, game_id, team_id) & starter sets per game."""
    if player_box_df is None or player_box_df.empty:
        return {}, {}
    pb = player_box_df[player_box_df["season_type"].isin([2, 3])]
    dates = pb["game_date"].astype(str).str[:10].tolist()
    gids, tids, pids = pb["game_id"].astype(str).tolist(), pb["team_id"].astype(str).tolist(), pb["player_id"].astype(str).tolist()
    mins, blk, ast, fga, fta, ftm, tov, m3, a3 = (
        pb[c].to_numpy(dtype=np.float64) for c in ("minutes", "blk", "ast", "fga", "fta", "ftm", "tov", "fg3m", "fg3a")
    )
    dnp = pb["did_not_play"].astype(bool).to_numpy()
    st = pb["starter"].astype(bool).to_numpy() if "starter" in pb.columns else np.zeros(len(pb), dtype=bool)
    usg = fga + 0.44 * fta + tov

    by_date: Dict[str, Dict[Tuple[str, str], List[Tuple[Any, ...]]]] = {}
    starters_map: Dict[Tuple[str, str], set[str]] = {}
    for i in range(len(dates)):
        gid, tid, pid, is_st = gids[i], tids[i], pids[i], bool(st[i])
        by_date.setdefault(dates[i], {}).setdefault((gid, tid), []).append((
            pid, float(mins[i]), float(blk[i]), float(ast[i]), float(usg[i]),
            float(fga[i]), float(m3[i]), float(a3[i]), float(ftm[i]), float(fta[i]), bool(dnp[i]),
        ))
        if is_st:
            starters_map.setdefault((gid, tid), set()).add(pid)
    return by_date, starters_map


def _schur_hca_reduce(M: np.ndarray, b: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Eliminate unregularized team strengths [0..n-1] (sum=0 pin) & season HCA leaving exact delta info."""
    k = n + 1
    M_xx = M[:k, :k].copy()
    M_xx[:n, :n] += np.ones((n, n), dtype=np.float64) + 1e-3 * np.eye(n, dtype=np.float64)
    M_xx[n, n] += 1e-3
    M_xd, M_dd = M[:k, k:], M[k:, k:]
    return M_dd - M_xd.T @ np.linalg.solve(M_xx, M_xd), b[k:] - M_xd.T @ np.linalg.solve(M_xx, b[:k])


class _ChronologicalSplitsV8Engine:
    """Lockstep strictly PIT (`game_date < d`) engine for all 4 v8c sub-groups."""

    def __init__(self, teams: List[str], cfg: SplitsV8Config, darko_cfg: Optional[DarkoRAPMConfig] = None) -> None:
        self.teams, self.n, self.cfg = sorted(teams), len(teams), cfg
        self.idx = {t: i for i, t in enumerate(self.teams)}
        self.dcfg = darko_cfg or DarkoRAPMConfig()
        self.darko = _PITDarkoEngine(self.dcfg)
        self.cur_season: Optional[int] = None
        self.last_date: Optional[date] = None

        # Sub-group A: Starter vs Bench unit EB accumulators & opponent-adjusted Unit Ridge
        self.has_stints = False
        self.st_net_num, self.st_poss = np.zeros(self.n), np.zeros(self.n)
        self.bn_net_num, self.bn_poss = np.zeros(self.n), np.zeros(self.n)
        self.lg_st_num = self.lg_st_poss = self.lg_bn_num = self.lg_bn_poss = 0.0
        self.prev_lg_st_net, self.prev_lg_bn_net = 0.5, -0.5

        dim = 2 * self.n + 1
        self.A_u, self.B_u, self.P_u = np.zeros((dim, dim)), np.zeros((dim, 2)), np.zeros((dim, 2))
        self.P_u[-1, :] = 2.0
        self.reg_u = np.zeros((dim, dim))
        self.reg_u[:self.n, :self.n] = np.eye(self.n) * cfg.unit_ridge_lambda_st
        self.reg_u[self.n : 2 * self.n, self.n : 2 * self.n] = np.eye(self.n) * cfg.unit_ridge_lambda_bn
        self.reg_u[-1, -1] = cfg.unit_hca_lambda
        self.adj_st_net, self.adj_bn_net = np.zeros(self.n), np.zeros(self.n)

        # Sub-group B: Per-player archetype & career shooting state
        self.arch: Dict[str, _PlayerArchState] = {}
        self.lg_sh = {"ftm": 0.0, "fta": 0.0, "m3": 0.0, "a3": 0.0, "fga": 0.0}

        # Sub-group C: Opponent-adjusted Live-Ball & Dead-Ball TOV Ridge (2-RHS)
        self.A_tov, self.B_tov, self.P_tov = np.zeros((dim, dim)), np.zeros((dim, 2)), np.zeros((dim, 2))
        self.reg_tov = np.eye(dim) * cfg.tov_ridge_alpha
        self.reg_tov[-1, -1] = cfg.tov_hca_alpha
        self.off_live, self.def_live = np.zeros(self.n), np.zeros(self.n)
        self.off_dead, self.def_dead = np.zeros(self.n), np.zeros(self.n)
        self.lg_live_num = self.lg_dead_num = self.lg_tov_poss = 0.0
        self.prev_lg_live, self.prev_lg_dead = 7.75, 6.25

        # Sub-group D: 4-year trailing Schur-complement Empirical Bayes Team HCA
        self.M_hca_cur, self.b_hca_cur, self.hca_cur_games = np.zeros((dim, dim)), np.zeros(dim), 0
        self.past_hca_schur: Deque[Tuple[np.ndarray, np.ndarray]] = deque(maxlen=max(0, cfg.hca_window_seasons))
        self.eb_hca, self.eb_hca_strong = np.zeros(self.n), np.zeros(self.n)

    def _lg_tov_rates(self) -> Tuple[float, float]:
        if self.lg_tov_poss >= 1000.0:
            return 100.0 * self.lg_live_num / self.lg_tov_poss, 100.0 * self.lg_dead_num / self.lg_tov_poss
        return self.prev_lg_live, self.prev_lg_dead

    def _lg_shoot_rates(self) -> Tuple[float, float, float]:
        lg = self.lg_sh
        return (
            lg["ftm"] / lg["fta"] if lg["fta"] >= 1000.0 else 0.775,
            lg["m3"] / lg["a3"] if lg["a3"] >= 1000.0 else 0.358,
            lg["a3"] / lg["fga"] if lg["fga"] >= 2000.0 else 0.365,
        )

    def _solve_all(self) -> None:
        n, cfg = self.n, self.cfg
        if self.has_stints:
            bu = np.linalg.solve(self.A_u + self.reg_u, self.B_u + self.reg_u @ self.P_u)
            self.adj_st_net = bu[:n, 1] - float(np.mean(bu[:n, 1]))
            self.adj_bn_net = bu[n : 2 * n, 1] - float(np.mean(bu[n : 2 * n, 1]))
        else:
            self.adj_st_net.fill(0.0); self.adj_bn_net.fill(0.0)

        bt = np.linalg.solve(self.A_tov + self.reg_tov, self.B_tov + self.reg_tov @ self.P_tov)
        self.off_live = bt[:n, 0] - float(np.mean(bt[:n, 0]))
        self.def_live = bt[n : 2 * n, 0] - float(np.mean(bt[n : 2 * n, 0]))
        self.off_dead = bt[:n, 1] - float(np.mean(bt[:n, 1]))
        self.def_dead = bt[n : 2 * n, 1] - float(np.mean(bt[n : 2 * n, 1]))

        H_tot, g_tot = np.zeros((n, n)), np.zeros(n)
        n_past = len(self.past_hca_schur)
        for pi, (Hp, gp) in enumerate(self.past_hca_schur):
            w = cfg.hca_season_decay ** (n_past - pi)
            H_tot += w * Hp; g_tot += w * gp
        if self.hca_cur_games >= 200:
            Hc, gc = _schur_hca_reduce(self.M_hca_cur, self.b_hca_cur, n)
            H_tot += Hc; g_tot += gc
        if n_past > 0 or self.hca_cur_games >= 200:
            d1 = np.linalg.solve(H_tot + np.eye(n) * cfg.hca_eb_lambda, g_tot)
            d2 = np.linalg.solve(H_tot + np.eye(n) * cfg.hca_eb_lambda_strong, g_tot)
            self.eb_hca = d1 - float(np.mean(d1))
            self.eb_hca_strong = d2 - float(np.mean(d2))
        else:
            self.eb_hca.fill(0.0); self.eb_hca_strong.fill(0.0)

    def advance_to_date(self, season: int, cur_date: date, d_ord: int, *, allow_darko_solve: bool = True) -> None:
        cfg = self.cfg
        self.darko.advance_date_before_emit(season, d_ord, allow_solve=allow_darko_solve)
        if self.cur_season is None:
            self.cur_season = season
            self._solve_all()
            return
        if season > self.cur_season:
            self._solve_all()
            if self.lg_st_poss >= 1000.0:
                self.prev_lg_st_net = 100.0 * self.lg_st_num / self.lg_st_poss
            if self.lg_bn_poss >= 1000.0:
                self.prev_lg_bn_net = 100.0 * self.lg_bn_num / self.lg_bn_poss
            self.prev_lg_live, self.prev_lg_dead = self._lg_tov_rates()

            uc = cfg.unit_season_carry
            self.st_net_num *= uc; self.st_poss *= uc; self.bn_net_num *= uc; self.bn_poss *= uc
            self.lg_st_num *= uc; self.lg_st_poss *= uc; self.lg_bn_num *= uc; self.lg_bn_poss *= uc
            if self.has_stints:
                self.P_u[:self.n, 0] = self.P_u[:self.n, 1] = uc * self.adj_st_net
                self.P_u[self.n : 2 * self.n, 0] = self.P_u[self.n : 2 * self.n, 1] = uc * self.adj_bn_net
                self.P_u[-1, :] = 2.0
            self.A_u.fill(0.0); self.B_u.fill(0.0)

            for pa in self.arch.values():
                if pa.r_min > 0.0:
                    dm = min(pa.r_min * cfg.role_season_decay, cfg.role_max_eff_min)
                    sc = dm / pa.r_min
                    pa.r_min, pa.eff_blk, pa.eff_ast, pa.eff_usg = dm, pa.eff_blk * sc, pa.eff_ast * sc, pa.eff_usg * sc
                cc = cfg.shoot_season_carry
                pa.car_ftm *= cc; pa.car_fta *= cc; pa.car_3m *= cc; pa.car_3a *= cc; pa.car_fga *= cc; pa.car_min *= cc
                pa.recent_mins.clear()
            for k in self.lg_sh:
                self.lg_sh[k] *= 0.50

            tc = cfg.tov_season_carry
            self.P_tov[:self.n, 0], self.P_tov[self.n : 2 * self.n, 0] = tc * self.off_live, tc * self.def_live
            self.P_tov[:self.n, 1], self.P_tov[self.n : 2 * self.n, 1] = tc * self.off_dead, tc * self.def_dead
            self.P_tov[-1, :] = 0.0
            self.A_tov.fill(0.0); self.B_tov.fill(0.0)
            self.lg_live_num = self.lg_dead_num = self.lg_tov_poss = 0.0

            if self.hca_cur_games >= 100:
                self.past_hca_schur.append(_schur_hca_reduce(self.M_hca_cur, self.b_hca_cur, self.n))
            self.M_hca_cur.fill(0.0); self.b_hca_cur.fill(0.0); self.hca_cur_games = 0
            self.cur_season, self.last_date = season, None
            self._solve_all()
            return

        if self.last_date is not None and (dt := (cur_date - self.last_date).days) > 0:
            gu = math.exp(-math.log(2.0) * float(dt) / cfg.unit_half_life_days)
            gt = math.exp(-math.log(2.0) * float(dt) / cfg.tov_half_life_days)
            self.st_net_num *= gu; self.st_poss *= gu; self.bn_net_num *= gu; self.bn_poss *= gu
            self.lg_st_num *= gu; self.lg_st_poss *= gu; self.lg_bn_num *= gu; self.lg_bn_poss *= gu
            self.A_u *= gu; self.B_u *= gu; self.A_tov *= gt; self.B_tov *= gt
            self.lg_live_num *= gt; self.lg_dead_num *= gt; self.lg_tov_poss *= gt
        self._solve_all()

    def _player_arch_metrics(self, pid: str, lg_ft: float, lg_3p: float, lg_3r: float) -> Tuple[float, float, float, float, float]:
        cfg, pa = self.cfg, self.arch.get(pid)
        m, sh = (pa.r_min if pa is not None else 0.0), cfg.role_shrink_min
        blk36 = (36.0 * (pa.eff_blk if pa else 0.0) + sh * 0.60) / (m + sh)
        ast36 = (36.0 * (pa.eff_ast if pa else 0.0) + sh * 2.80) / (m + sh)
        usg36 = (36.0 * (pa.eff_usg if pa else 0.0) + sh * 16.0) / (m + sh)
        if pa is None:
            return blk36, ast36, usg36, lg_3p, 3.5
        ft_hat = (pa.car_ftm + cfg.eb_k_ft * lg_ft) / (pa.car_fta + cfg.eb_k_ft)
        r3_hat = (pa.car_3a + cfg.eb_k_3r * lg_3r) / (pa.car_fga + cfg.eb_k_3r)
        mu_3p = lg_3p + cfg.eb_a_ft_to_3p * (ft_hat - lg_ft) + cfg.eb_a_3r_to_3p * (r3_hat - lg_3r)
        true_3p = 0.55 * ((pa.car_3m + cfg.eb_k_3p * mu_3p) / (pa.car_3a + cfg.eb_k_3p)) + 0.45 * mu_3p
        pa3_36 = (36.0 * pa.car_3a + 300.0 * 4.5) / (pa.car_min + 300.0)
        return blk36, ast36, usg36, true_3p, pa3_36

    def _recent_mins(self, pid: str, d_ord: int) -> Tuple[float, float]:
        pa = self.arch.get(pid)
        if pa is None or not pa.recent_mins:
            return 0.0, 0.0
        m4 = m7 = 0.0
        for g_ord, mn in pa.recent_mins:
            dt = d_ord - g_ord
            if 1 <= dt <= 4:
                m4 += mn
            if 1 <= dt <= 7:
                m7 += mn
        return m4, m7

    def team_snapshot(
        self, season: int, tid: str, d_ord: int, *,
        is_b2b_override: Optional[bool] = None,
        live_injuries: Optional[List[Dict[str, Any]]] = None,
        playoff_g1_mode: bool = False,
    ) -> Dict[str, float]:
        cfg, dcfg, dk = self.cfg, self.dcfg, self.darko
        i = self.idx[tid]
        rest_days, inf_b2b, prev_was_b2b = dk._team_rest_ctx(tid, d_ord)
        is_b2b = inf_b2b if is_b2b_override is None else bool(is_b2b_override)
        use_live = live_injuries is not None
        inj_by_pid, inj_by_name = resolve_live_injury_map(live_injuries) if use_live else ({}, {})
        lg_ft, lg_3p, lg_3r = self._lg_shoot_rates()

        pids, seq = dk.team_rosters.get(tid), dk.team_seq.get((season, tid), 0)
        cands: List[Dict[str, Any]] = []
        for pid in (pids or ()):
            if (ps := dk.players.get(pid)) is None:
                continue
            o_v, d_v, _, _, _ = dk.player_od(ps)
            if ps.last_s == season and ps.s_gp > 0:
                exp_m, missed, gp_v = dk._exp_mpg(ps), max(0, seq - ps.last_seq), ps.s_gp
                st_rate = (ps.s_starts + 3.0 * ps.prior_st_rate) / (ps.s_gp + 3.0) if ps.prior_gp >= 10 else (ps.s_starts / ps.s_gp)
                elig = ps.s_gp >= dcfg.min_inj_gp and exp_m >= dcfg.min_inj_mpg
                if use_live:
                    m_hit = inj_by_pid.get(ps.pid) or inj_by_name.get(ps.name.strip().lower())
                    p_abs = p_abs_conf = live_absence_prob(m_hit[0] if m_hit is not None else "Active", is_b2b, dcfg)
                    base_m_eff = exp_m
                else:
                    p_abs = absence_probability(missed, ps.dnp_last, ps.last_played_min, exp_m, ps.s_gp, True, True, 28)
                    if playoff_g1_mode:
                        p_abs = min(p_abs, 0.05 if missed <= 2 else (0.30 if missed == 3 else (0.75 if missed <= 6 else 1.0)))
                    elif elig:
                        if missed == 1 and prev_was_b2b and (not is_b2b):
                            p_abs = min(p_abs, 0.34)
                        elif missed == 1 and (not prev_was_b2b):
                            if is_b2b and not ps.dnp_last:
                                p_abs = max(p_abs, dcfg.live_q_b2b_prob)
                            elif rest_days >= 2:
                                p_abs *= 0.86
                        elif missed == 0 and is_b2b:
                            p_abs = min(0.80, p_abs + max(0.0, dk._b2b_sit_prob(ps) - dcfg.b2b_sit_prior_rate))
                    base_m_eff = 0.0 if missed > dcfg.max_inj_missed else (exp_m * max(0.0, 1.0 - (missed - 10) / float(max(1, dcfg.max_inj_missed - 10))) if missed > 10 else exp_m)
                    if not elig and missed >= 1 and ps.dnp_last:
                        p_abs = 1.0
                    p_abs_conf = p_abs if (missed >= 2 and elig) else 0.0
            elif seq < dcfg.early_carry_games and ps.prior_team == tid and ps.prior_gp >= 10:
                cw = 1.0 if seq == 0 else (dcfg.early_carry_decay ** seq)
                exp_m = base_m_eff = ps.prior_mpg * cw
                gp_v, st_rate = 0, ps.prior_st_rate
                if use_live:
                    m_hit = inj_by_pid.get(ps.pid) or inj_by_name.get(ps.name.strip().lower())
                    p_abs = p_abs_conf = live_absence_prob(m_hit[0] if m_hit is not None else "Active", is_b2b, dcfg)
                else:
                    p_abs = p_abs_conf = 0.0
            else:
                continue
            if base_m_eff <= 0.5:
                continue
            blk36, ast36, usg36, true_3p, pa3_36 = self._player_arch_metrics(pid, lg_ft, lg_3p, lg_3r)
            m4, m7 = self._recent_mins(pid, d_ord)
            rot_prio = base_m_eff * (0.65 + 0.35 * st_rate) * (0.55 + 0.45 * min(1.0, (gp_v + 0.4 * ps.prior_gp) / 8.0))
            cands.append({
                "pid": pid, "role": ps.role, "exp_m": base_m_eff, "raw_mpg": exp_m, "st_rate": st_rate,
                "rot_prio": rot_prio, "p_abs": float(max(0.0, min(1.0, p_abs))),
                "p_abs_conf": float(max(0.0, min(1.0, p_abs_conf))),
                "o_v": o_v, "d_v": d_v, "darko_tot": o_v + d_v,
                "blk36": blk36, "ast36": ast36, "usg36": usg36, "true_3p": true_3p, "pa3_36": pa3_36,
                "m4": m4, "m7": m7,
            })

        cands.sort(key=lambda e: (e["rot_prio"], e["darko_tot"]), reverse=True)
        top15 = cands[: dcfg.max_roster_size]
        m_base, m_alloc, _, _ = allocate_240_minutes(top15, dcfg)
        n_r = len(top15)

        # --- Sub-group A: Starter vs Bench Unit Splits & Empirical-Bayes Injury/B2B Shift ---
        if self.has_stints:
            lg_st = (100.0 * self.lg_st_num / self.lg_st_poss) if self.lg_st_poss >= 1000.0 else self.prev_lg_st_net
            lg_bn = (100.0 * self.lg_bn_num / self.lg_bn_poss) if self.lg_bn_poss >= 1000.0 else self.prev_lg_bn_net
            eb_st = (100.0 * self.st_net_num[i] + cfg.eb_prior_poss_st * lg_st) / (self.st_poss[i] + cfg.eb_prior_poss_st)
            eb_bn = (100.0 * self.bn_net_num[i] + cfg.eb_prior_poss_bn * lg_bn) / (self.bn_poss[i] + cfg.eb_prior_poss_bn)
            adj_st, adj_bn = float(self.adj_st_net[i]), float(self.adj_bn_net[i])
        else:
            eb_st = eb_bn = adj_st = adj_bn = 0.0

        by_st = sorted(range(n_r), key=lambda k: top15[k]["exp_m"] * (0.45 + top15[k]["st_rate"]), reverse=True)
        st5, bn5, bn_rest = by_st[:5], by_st[5:10], by_st[5:]
        st_m = max(1.0, sum(m_base[k] for k in st5))
        st_bpm = (sum(m_base[k] * top15[k]["darko_tot"] for k in st5) / st_m) if st5 else 0.0
        bn5_bpm = (sum(top15[k]["raw_mpg"] * top15[k]["darko_tot"] for k in bn5) / max(1.0, sum(top15[k]["raw_mpg"] for k in bn5))) if bn5 else -2.5
        ab_m = sum(m_alloc[k] for k in bn_rest)
        ab_bpm = (sum(m_alloc[k] * top15[k]["darko_tot"] for k in bn_rest) / ab_m) if ab_m > 1.0 else -2.5

        vac_mins = sum(m_base[k] * top15[k]["p_abs"] for k in range(n_r))
        vac_st_frac = (sum(m_base[k] * top15[k]["p_abs"] for k in st5) / st_m) if st5 else 0.0
        b2b_f = 1.0 if is_b2b else 0.0
        raw_inj_b2b_w = min(2.0, vac_mins / 36.0) + 0.50 * b2b_f

        prior_ab_gap = 5.0 * (ab_bpm - st_bpm)
        if self.has_stints and self.st_poss[i] > 10.0 and self.bn_poss[i] > 10.0:
            hm_po = (self.st_poss[i] * self.bn_poss[i]) / (self.st_poss[i] + self.bn_poss[i])
            pbp_gap = (100.0 * self.bn_net_num[i] / self.bn_poss[i]) - (100.0 * self.st_net_num[i] / self.st_poss[i])
            w_pbp = hm_po / (hm_po + cfg.eb_gap_shrink_poss)
            eb_unit_gap = w_pbp * pbp_gap + (1.0 - w_pbp) * prior_ab_gap
        else:
            eb_unit_gap = prior_ab_gap

        bench_x_injury_b2b = (vac_st_frac + 0.25 * b2b_f) * eb_unit_gap
        bench_gap_inj_b2b = (vac_st_frac + 0.15 * b2b_f) * (bn5_bpm - st_bpm)

        # --- Sub-group B: Sole-Archetype Collapse & Active Spacing ---
        rim_vals = [
            max(0.0, e["blk36"] - 1.0) * (1.0 + 0.35 * max(0.0, e["d_v"])) * max(0.0, min(1.0, (e["raw_mpg"] - (cfg.rim_min_mpg - 4.0)) / 6.0))
            for e in top15
        ]
        rim_bak = [
            (1.0 - e["p_abs"]) * min(1.0, e["raw_mpg"] / 14.0) * max(0.0, min(1.5, (e["blk36"] - (cfg.rim_backup_blk36 - 0.3)) / 0.5))
            for e in top15
        ]
        tot_rb = sum(rim_bak)
        miss_rim = miss_rim_conf = rim_col_all = strict_rim = 0.0
        if n_r > 0:
            p_rim = max(range(n_r), key=lambda k: rim_vals[k])
            if rim_vals[p_rim] > 0.0 and top15[p_rim]["raw_mpg"] >= cfg.rim_min_mpg:
                nb = math.exp(-1.5 * max(0.0, tot_rb - rim_bak[p_rim]))
                miss_rim, miss_rim_conf = top15[p_rim]["p_abs"] * rim_vals[p_rim] * nb, top15[p_rim]["p_abs_conf"] * rim_vals[p_rim] * nb
            for k in range(n_r):
                if rim_vals[k] > 0.0 and top15[k]["p_abs"] > 1e-4:
                    rim_col_all += top15[k]["p_abs"] * rim_vals[k] * math.exp(-1.3 * max(0.0, tot_rb - rim_bak[k]))
            rc_idx = [k for k in range(n_r) if top15[k]["raw_mpg"] >= cfg.rim_min_mpg and top15[k]["blk36"] >= 1.6 and top15[k]["d_v"] >= 0.4]
            if rc_idx:
                pr_k = max(rc_idx, key=lambda k: top15[k]["blk36"] * top15[k]["raw_mpg"])
                if not any((1.0 - top15[k]["p_abs"]) >= 0.5 and top15[k]["blk36"] >= cfg.rim_backup_blk36 and top15[k]["raw_mpg"] >= 10.0 for k in range(n_r) if k != pr_k):
                    strict_rim = top15[pr_k]["p_abs"]

        init_vals = [
            max(0.0, e["ast36"] - 4.0) * (0.5 + 0.5 * max(0.0, (e["usg36"] - 16.0) / 10.0))
            * (1.0 + 0.15 * max(0.0, e["o_v"])) * max(0.0, min(1.0, (e["raw_mpg"] - (cfg.init_min_mpg - 4.0)) / 8.0))
            for e in top15
        ]
        init_bak = [(1.0 - e["p_abs"]) * min(1.0, e["raw_mpg"] / 20.0) * max(0.0, (e["ast36"] - 3.8) / 2.2) for e in top15]
        tot_ib = sum(init_bak)
        miss_init = miss_init_conf = init_col_all = strict_init = 0.0
        if n_r > 0:
            p_in = max(range(n_r), key=lambda k: init_vals[k])
            if init_vals[p_in] > 0.0 and top15[p_in]["raw_mpg"] >= cfg.init_min_mpg:
                ns = math.exp(-1.1 * max(0.0, tot_ib - init_bak[p_in]))
                miss_init, miss_init_conf = top15[p_in]["p_abs"] * init_vals[p_in] * ns, top15[p_in]["p_abs_conf"] * init_vals[p_in] * ns
            for k in range(n_r):
                if init_vals[k] > 0.0 and top15[k]["p_abs"] > 1e-4:
                    init_col_all += top15[k]["p_abs"] * init_vals[k] * math.exp(-1.0 * max(0.0, tot_ib - init_bak[k]))
            ic_idx = [k for k in range(n_r) if top15[k]["raw_mpg"] >= 24.0 and top15[k]["ast36"] >= 6.0 and top15[k]["usg36"] >= 20.0]
            if ic_idx:
                pi_k = max(ic_idx, key=lambda k: top15[k]["ast36"] * top15[k]["raw_mpg"])
                if not any((1.0 - top15[k]["p_abs"]) >= 0.5 and top15[k]["ast36"] >= 4.8 and top15[k]["raw_mpg"] >= 16.0 for k in range(n_r) if k != pi_k):
                    strict_init = top15[pi_k]["p_abs"]

        gravs = [max(0.0, e["true_3p"] - 0.26) * math.sqrt(max(0.0, e["pa3_36"])) for e in top15]
        by_act = sorted(range(n_r), key=lambda k: m_alloc[k], reverse=True)
        top8_a = [k for k in by_act[:8] if m_alloc[k] > 0.5]
        top8_h = [k for k in sorted(range(n_r), key=lambda k: m_base[k], reverse=True)[:8] if m_base[k] > 0.5]
        ma_sum, mh_sum = sum(m_alloc[k] for k in top8_a), sum(m_base[k] for k in top8_h)
        act_spacing = (sum(m_alloc[k] * gravs[k] for k in top8_a) / ma_sum) if ma_sum > 1.0 else 0.20
        hlth_spacing = (sum(m_base[k] * gravs[k] for k in top8_h) / mh_sum) if mh_sum > 1.0 else act_spacing
        nonshoot_clog = max(0.0, sum(m_alloc[k] for k in top8_a if gravs[k] < 0.085) - 48.0) / 48.0

        # --- Sub-group C: Live-Ball vs Dead-Ball TOV ---
        ol, dl, od, dd = float(self.off_live[i]), float(self.def_live[i]), float(self.off_dead[i]), float(self.def_dead[i])
        live_net, dead_net = dl - ol, dd - od

        # --- Sub-group D: Top-6 rolling 7d/4d minutes & EB Team HCA ---
        top6_a = [k for k in by_act[:6] if m_alloc[k] > 0.5]
        if top6_a:
            sc6 = 6.0 / float(len(top6_a))
            t6_m7 = sum(top15[k]["m7"] for k in top6_a) * sc6
            t6_m4 = sum(top15[k]["m4"] for k in top6_a) * sc6
            t6_ex7 = sum(top15[k]["m7"] - 3.0 * top15[k]["raw_mpg"] for k in top6_a) * sc6
        else:
            t6_m7 = t6_m4 = t6_ex7 = 0.0

        return {
            "starter_unit_net": float(eb_st), "bench_unit_net": float(eb_bn),
            "adj_starter_unit_net": float(adj_st), "adj_bench_unit_net": float(adj_bn),
            "bench_minus_starter": float(eb_bn - eb_st),
            "raw_bench_x_injury_b2b": float(raw_inj_b2b_w * eb_bn),
            "bench_x_injury_b2b": float(bench_x_injury_b2b),
            "bench_gap_inj_b2b": float(bench_gap_inj_b2b),
            "missing_rim_anchor": float(miss_rim), "missing_rim_anchor_conf": float(miss_rim_conf),
            "rim_collapse_all": float(rim_col_all), "strict_sole_rim": float(strict_rim),
            "missing_primary_initiator": float(miss_init), "missing_primary_initiator_conf": float(miss_init_conf),
            "initiator_collapse_all": float(init_col_all), "strict_sole_init": float(strict_init),
            "archetype_collapse_combo": float(miss_rim + miss_init),
            "active_spacing_index": float(act_spacing), "spacing_inj_delta": float(act_spacing - hlth_spacing),
            "nonshooter_clog": float(nonshoot_clog),
            "off_live_tov": ol, "def_live_tov": dl, "live_ball_tov_net": float(live_net),
            "dead_ball_tov_net": float(dead_net), "weighted_tov_ppp_net": float(1.30 * live_net + 1.05 * dead_net),
            "live_tov_excess": float(live_net - dead_net),
            "top6_min_7d": float(t6_m7), "top6_min_4d": float(t6_m4), "top6_load_excess_7d": float(t6_ex7),
            "team_eb_hca_home": float(self.eb_hca[i]), "team_eb_hca_strong_home": float(self.eb_hca_strong[i]),
        }

    def ingest_date(
        self, cur_date: date, d_ord: int, day_rows: List[Any],
        day_dk_pb: Dict[Tuple[str, str], List[Any]], tm_min_sum: Dict[Tuple[str, str], float],
        day_arch_pb: Dict[Tuple[str, str], List[Tuple[Any, ...]]],
        starters_map: Dict[Tuple[str, str], set[str]], day_stints: Dict[str, List[Any]],
    ) -> None:
        cfg, n = self.cfg, self.n
        lg_3p = self.darko._lg_3p()
        lg_live, lg_dead = self._lg_tov_rates()
        wo3, wd3 = cfg.unit_luck_3p_off, cfg.unit_luck_3p_def

        self.darko.ingest_date(d_ord, day_rows, day_dk_pb, tm_min_sum, day_stints)

        for r in day_rows:
            gid, ht, at = str(r.game_id), str(r.home_team), str(r.away_team)
            hi, ai = self.idx[ht], self.idx[at]
            is_n, stype = bool(r.is_neutral), int(r.season_type)
            hca_sign = 0.0 if is_n else 1.0
            poss = float(np.clip(0.5 * (float(r.home_poss_est) + float(r.away_poss_est)), 65.0, 145.0))
            wt = poss / 100.0

            h_live, a_live = float(r.away_stl), float(r.home_stl)
            h_dead, a_dead = max(0.0, float(r.home_tov) - h_live), max(0.0, float(r.away_tov) - a_live)
            rank1_od_update(
                self.A_tov, self.B_tov, hi, ai, n, hca_sign, wt,
                np.array([100.0 * h_live / poss - lg_live, 100.0 * h_dead / poss - lg_dead]),
                np.array([100.0 * a_live / poss - lg_live, 100.0 * a_dead / poss - lg_dead]),
            )
            self.lg_live_num += h_live + a_live; self.lg_dead_num += h_dead + a_dead; self.lg_tov_poss += 2.0 * poss

            if stype == 2 and (not is_n):
                mc = _soft_cap_delta(float(r.margin_home), cfg.hca_margin_cap)
                ix = np.array([hi, ai, n, n + 1 + hi], dtype=np.int64)
                va = np.array([1.0, -1.0, 1.0, 1.0], dtype=np.float64)
                self.M_hca_cur[np.ix_(ix, ix)] += np.outer(va, va)
                self.b_hca_cur[ix] += mc * va
                self.hca_cur_games += 1

            for tid in (ht, at):
                t_len = max(48.0, tm_min_sum.get((gid, tid), 240.0) / 5.0)
                pnorm, dec = (100.0 / poss) * (t_len / 48.0), cfg.role_within_decay
                for pid, mv, blkv, astv, usgv, fgav, m3v, a3v, ftmv, ftav, is_dnp in day_arch_pb.get((gid, tid), ()):
                    if is_dnp or mv <= 0.0:
                        continue
                    pa = self.arch.get(pid)
                    if pa is None:
                        pa = _PlayerArchState()
                        self.arch[pid] = pa
                    pa.r_min = pa.r_min * dec + mv
                    pa.eff_blk = pa.eff_blk * dec + blkv * pnorm
                    pa.eff_ast = pa.eff_ast * dec + astv * pnorm
                    pa.eff_usg = pa.eff_usg * dec + usgv * pnorm
                    pa.car_ftm += ftmv; pa.car_fta += ftav; pa.car_3m += m3v; pa.car_3a += a3v
                    pa.car_fga += fgav; pa.car_min += mv
                    pa.recent_mins.append((d_ord, mv))
                    self.lg_sh["ftm"] += ftmv; self.lg_sh["fta"] += ftav
                    self.lg_sh["m3"] += m3v; self.lg_sh["a3"] += a3v; self.lg_sh["fga"] += fgav

            g_stints = day_stints.get(gid)
            if not g_stints:
                continue
            h_st_set, a_st_set = starters_map.get((gid, ht), set()), starters_map.get((gid, at), set())
            if len(h_st_set) < 4 or len(a_st_set) < 4:
                continue
            for sr in g_stints:
                if (not bool(sr.is_clean_5v5)) or bool(sr.is_garbage_time):
                    continue
                per, ss, sd = int(sr.period), float(sr.start_sec), abs(float(sr.score_diff_start))
                if per == 4 and (
                    (ss <= 720.0 and sd >= 25.0) or (ss <= 540.0 and sd >= 20.0)
                    or (ss <= 360.0 and sd >= 16.0) or (ss <= 180.0 and sd >= 12.0)
                ):
                    continue
                po = 0.5 * (float(sr.home_poss) + float(sr.away_poss))
                if po <= 0.5:
                    continue
                h5, a5 = str(sr.home_5_ids).split("|"), str(sr.away_5_ids).split("|")
                if len(h5) != 5 or len(a5) != 5:
                    continue
                nh = sum(1 for p in h5 if p in h_st_set)
                na = sum(1 for p in a5 if p in a_st_set)
                self.has_stints = True

                raw_diff = float(sr.home_pts) - float(sr.away_pts)
                h_3ex = 3.0 * (float(sr.home_fg3m) - float(sr.home_fg3a) * lg_3p)
                a_3ex = 3.0 * (float(sr.away_fg3m) - float(sr.away_fg3a) * lg_3p)
                h_adj = raw_diff - wo3 * h_3ex + wd3 * a_3ex
                a_adj = -raw_diff - wo3 * a_3ex + wd3 * h_3ex
                sym_adj = 0.5 * (h_adj - a_adj)

                if nh >= 4:
                    self.st_net_num[hi] += h_adj; self.st_poss[hi] += po; self.lg_st_num += h_adj; self.lg_st_poss += po
                elif nh <= 2:
                    self.bn_net_num[hi] += h_adj; self.bn_poss[hi] += po; self.lg_bn_num += h_adj; self.lg_bn_poss += po
                if na >= 4:
                    self.st_net_num[ai] += a_adj; self.st_poss[ai] += po; self.lg_st_num += a_adj; self.lg_st_poss += po
                elif na <= 2:
                    self.bn_net_num[ai] += a_adj; self.bn_poss[ai] += po; self.lg_bn_num += a_adj; self.lg_bn_poss += po

                ah = 1.0 if nh >= 4 else (0.0 if nh <= 2 else 0.5)
                aa = 1.0 if na >= 4 else (0.0 if na <= 2 else 0.5)
                ws = po / 100.0
                ia = np.array([hi, n + hi, ai, n + ai] + ([2 * n] if hca_sign else []), dtype=np.int64)
                va = np.array([ah, 1.0 - ah, -aa, -(1.0 - aa)] + ([hca_sign] if hca_sign else []), dtype=np.float64)
                self.A_u[np.ix_(ia, ia)] += ws * np.outer(va, va)
                self.B_u[ia, 0] += ws * (100.0 * raw_diff / po) * va
                self.B_u[ia, 1] += ws * (100.0 * sym_adj / po) * va
        self.last_date = cur_date


def compute_splits_v8_matchup_features(
    hs: Dict[str, float], as_: Dict[str, float], *, is_neutral: bool = False
) -> Dict[str, float]:
    """Compute exact antisymmetric (`f(H,A) == -f(A,H)` on neutral) v8c matchup features."""
    ih = 0.0 if is_neutral else 1.0
    diff_keys = (
        "starter_unit_net", "bench_unit_net", "adj_starter_unit_net", "adj_bench_unit_net",
        "bench_minus_starter", "raw_bench_x_injury_b2b", "bench_x_injury_b2b", "bench_gap_inj_b2b",
        "missing_rim_anchor", "missing_rim_anchor_conf", "rim_collapse_all", "strict_sole_rim",
        "missing_primary_initiator", "missing_primary_initiator_conf", "initiator_collapse_all",
        "strict_sole_init", "archetype_collapse_combo", "active_spacing_index", "spacing_inj_delta",
        "nonshooter_clog", "live_ball_tov_net", "dead_ball_tov_net", "weighted_tov_ppp_net",
        "live_tov_excess", "top6_min_7d", "top6_min_4d", "top6_load_excess_7d",
    )
    out = {f"{k}_diff": hs[k] - as_[k] for k in diff_keys}
    out["live_ball_tov_off_diff"] = hs["off_live_tov"] - as_["off_live_tov"]
    out["live_ball_tov_def_diff"] = hs["def_live_tov"] - as_["def_live_tov"]
    out["live_tov_collision_diff"] = hs["def_live_tov"] * as_["off_live_tov"] - as_["def_live_tov"] * hs["off_live_tov"]
    out["team_eb_hca"] = ih * hs["team_eb_hca_home"]
    out["team_eb_hca_strong"] = ih * hs["team_eb_hca_strong_home"]
    return out


def compute_pit_splits_v8_features(
    games_df: pd.DataFrame, player_box_df: pd.DataFrame, stints_df: Optional[pd.DataFrame] = None,
    *, config: Optional[SplitsV8Config] = None, target_season_types: Sequence[int] = (2,), raw_dir: Path = RAW_DATA_DIR,
) -> pd.DataFrame:
    """Compute strictly PIT (`game_date < d`) v8c features across all 4 sub-groups."""
    cfg = config or SplitsV8Config()
    if stints_df is None:
        stints_df, _ = build_or_load_pbp_stints(games_df, player_box_df, raw_dir=raw_dir)
    g_use = games_df[games_df["season_type"].isin([2, 3] if cfg.include_prior_playoffs else [2])].copy()
    ordered, tm_min_sum, dk_pb_by_date = prepare_darko_pbox_by_date(g_use, player_box_df)
    arch_pb_by_date, starters_map = _prepare_arch_pbox_by_date(player_box_df)
    st_by_date = index_stints_by_date(stints_df)

    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)))
    engine, target_st, records = _ChronologicalSplitsV8Engine(teams, cfg), set(int(x) for x in target_season_types), []
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str = str(game_date)[:10]
        cur_date, d_ord = _parse_iso_date(date_str), iso_date_ordinal(date_str)
        day_rows = list(grp.itertuples(index=False))
        engine.advance_to_date(max(int(r.season) for r in day_rows), cur_date, d_ord, allow_darko_solve=True)
        for r in day_rows:
            if int(r.season_type) not in target_st:
                continue
            s, gid, ht, at = int(r.season), str(r.game_id), str(r.home_team), str(r.away_team)
            po_g1 = int(r.season_type) == 3
            hs = engine.team_snapshot(s, ht, d_ord, playoff_g1_mode=po_g1)
            as_ = engine.team_snapshot(s, at, d_ord, playoff_g1_mode=po_g1)
            records.append({
                "game_id": gid, "season": s, "season_type": int(r.season_type), "game_date": date_str,
                "home_team": ht, "away_team": at, "is_neutral": bool(r.is_neutral),
                **compute_splits_v8_matchup_features(hs, as_, is_neutral=bool(r.is_neutral)),
            })
        engine.ingest_date(
            cur_date, d_ord, day_rows, dk_pb_by_date.get(date_str, {}), tm_min_sum,
            arch_pb_by_date.get(date_str, {}), starters_map, st_by_date.get(date_str, {}),
        )
    return pd.DataFrame(records)


def build_or_load_pit_splits_v8(
    games_df: Optional[pd.DataFrame] = None, player_box_df: Optional[pd.DataFrame] = None,
    stints_df: Optional[pd.DataFrame] = None, *, config: Optional[SplitsV8Config] = None,
    cache_path: Optional[Path] = DEFAULT_SPLITS_CACHE_PATH, raw_dir: Path = RAW_DATA_DIR, force_rebuild: bool = False,
) -> pd.DataFrame:
    """Build or load cached historical PIT v8c splits/archetype/TOV/HCA table."""
    if (not force_rebuild) and cache_path is not None and cache_path.is_file():
        return pd.read_parquet(cache_path)
    g_df = games_df if games_df is not None else pd.read_parquet(raw_dir / "canonical_games.parquet")
    p_df = player_box_df if player_box_df is not None else pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    s_df = stints_df if stints_df is not None else build_or_load_pbp_stints(g_df, p_df, raw_dir=raw_dir)[0]
    df = compute_pit_splits_v8_features(g_df, p_df, s_df, config=config, target_season_types=(2,), raw_dir=raw_dir)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False); tmp.replace(cache_path)
    return df


def export_latest_team_splits_v8(
    season: int = 2027, games_df: Optional[pd.DataFrame] = None, player_box_df: Optional[pd.DataFrame] = None,
    raw_dir: Path = RAW_DATA_DIR, *, injuries_by_team: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    stints_df: Optional[pd.DataFrame] = None, as_of_date: Optional[str] = None,
    team_is_b2b: Optional[Dict[str, bool]] = None, config: Optional[SplitsV8Config] = None,
) -> Dict[str, Any]:
    """Export pure-JSON per-team PIT v8c scalars for zero-skew live serving."""
    cfg, rdir = config or SplitsV8Config(), Path(raw_dir)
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

    g_use = g_sub[g_sub["season_type"].isin([2, 3] if cfg.include_prior_playoffs else [2])].copy()
    ordered, tm_min_sum, dk_pb_by_date = prepare_darko_pbox_by_date(g_use, p_sub)
    arch_pb_by_date, starters_map = _prepare_arch_pbox_by_date(p_sub)
    st_by_date = index_stints_by_date(s_sub)
    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)))
    engine, last_ord = _ChronologicalSplitsV8Engine(teams, cfg), 0

    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str = str(game_date)[:10]
        cur_d, last_ord = _parse_iso_date(date_str), iso_date_ordinal(date_str)
        day_rows = list(grp.itertuples(index=False))
        engine.advance_to_date(max(int(r.season) for r in day_rows), cur_d, last_ord, allow_darko_solve=False)
        engine.ingest_date(
            cur_d, last_ord, day_rows, dk_pb_by_date.get(date_str, {}), tm_min_sum,
            arch_pb_by_date.get(date_str, {}), starters_map, st_by_date.get(date_str, {}),
        )

    target_d = _parse_iso_date(as_of_date) if as_of_date is not None else (date.fromordinal(last_ord + 1) if last_ord > 0 else date.today())
    target_ord = target_d.toordinal()
    engine.advance_to_date(int(season), target_d, target_ord, allow_darko_solve=False)
    engine.darko.solve_darko_rapm()
    engine._solve_all()

    teams_out: Dict[str, Dict[str, float]] = {}
    for tid in engine.teams:
        b2b_flag = team_is_b2b.get(tid) if team_is_b2b is not None else None
        live_inj = injuries_by_team.get(tid, []) if injuries_by_team is not None else None
        snap = engine.team_snapshot(int(season), tid, target_ord, is_b2b_override=b2b_flag, live_injuries=live_inj)
        teams_out[tid] = {k: round(float(v), 5) for k, v in snap.items()}

    lg_live, lg_dead = engine._lg_tov_rates()
    return {
        "season": int(season), "as_of_date": str(target_d),
        "league_baselines": {"lg_live_tov_per100": round(float(lg_live), 4), "lg_dead_tov_per100": round(float(lg_dead), 4)},
        "teams": teams_out,
    }
