"""Strictly point-in-time (PIT) Trade-Deadline Roster-Turnover Decay & Regime-Adaptive
Team Efficiency Engine (HoopsLab v8 Track `v8b`).

Every feature emitted for a game on date `d` uses ONLY completed games, player box scores,
play-by-play stints, and spatial shot-quality records strictly before `d` (`game_date < d`),
enforced structurally by a two-phase chronological state machine:
  1. Emit pre-game PIT turnover/similarity features on date `d` from state `< d`.
  2. Ingest outcomes, rotation minute shares, transfers, and DARKO updates strictly after Step 1.

Key NBA physics modeled:
  - **Roster Turnover & Structural Break Detector:** compares trade-aware recent 5-game
    rotation against season-prior / 70-day rotation (`roster_churn_l1`, `roster_churn_cos`,
    confirmed mid-season `trade_churn_l1`, `post_churn_games`), plus `acquired_star_darko_delta`
    and smooth 70-day departed-rotation DARKO (`departed_darko_70d`).
  - **GP-Gated Normalized Cosine Roster-Similarity Team Efficiency (`churn_adj_drtg_diff`,
    `churn_adj_ortg_diff`, `churn_adj_net_diff`):** re-weights historical games `g < d` by
    `w_g = wt_g * cos(roster_d, roster_g)^gamma_eff(gp) * time_decay`, where `gamma_eff` ramps
    smoothly from `0` for early-season `gp <= 20` (matching HoopsLab's `gp_threshold=20` regime
    boundary so small Oct-Nov samples keep full weight!) to `gamma = 5.0` at `gp >= 40` (Jan-Apr
    trade-deadline & post-deadline regime), normalizing within-season weight to preserve effective
    sample strength without pulling traded teams backward toward prior-season ratings.
  - **Churn-Gated DARKO Roster Shift & Smooth EWMA Recency Ratings:** benchmarks
    `churn_x_darko_net_diff`, `churn_x_darko_gap_diff`, `ewma10_non_gt_net_diff`, `ewma15_adj_net_diff`.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ml.darko_allocator import DarkoRAPMConfig, index_stints_by_date, prepare_darko_pbox_by_date
from ml.darko_rapm_pit import _PITDarkoEngine
from ml.features_pit_helpers import REPO_ROOT, _parse_iso_date, _soft_cap_delta, load_arenas_geo, rank1_od_update
from ml.four_factors_skill_pit import _build_sq_home_lookup, aggregate_stints_non_gt
from ml.player_impact_helpers import iso_date_ordinal
from ml.shot_quality_pit import DEFAULT_SHOT_QUALITY_CACHE, build_pit_shot_quality_table

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_TURNOVER_CACHE = RAW_DATA_DIR / "pit_turnover_v8.parquet"

# Locked strictly on 2021-2025 OOT CV (ZERO 2026/2027 peeking):
V8B_REPLACEMENTS: Dict[str, str] = {"adj_zreg_drtg_diff": "churn_adj_drtg_diff"}
V8B_ADDITIONS: Tuple[str, ...] = ("departed_darko_70d_diff",)

TURNOVER_DIFF_FEATURES: Tuple[str, ...] = (
    "roster_churn_l1_diff", "roster_churn_cos_diff", "trade_churn_l1_diff",
    "post_churn_games_diff", "post_churn_recency_diff",
    "acquired_star_darko_delta_diff", "departed_darko_70d_diff", "departed_darko_hard_diff",
    "churn_adj_drtg_diff", "churn_adj_drtg_unramp_diff", "churn_adj_drtg_g4_hl100_diff",
    "churn_adj_drtg_g0_ctrl_diff", "churn_adj_ortg_diff", "churn_adj_ortg_cap14_diff",
    "churn_adj_net_diff", "churn_adj_net_unramp_diff",
    "churn_x_darko_net_diff", "churn_x_darko_gap_diff",
    "churn_ex_x_darko_gap_diff", "trade_x_darko_gap_diff",
    "ewma10_non_gt_net_diff", "ewma15_adj_net_diff",
    "ewma15_adj_ortg_diff", "ewma15_adj_drtg_diff", "ewma15_vs_stale_net_diff",
)

__all__ = [
    "DEFAULT_TURNOVER_CACHE", "RAW_DATA_DIR", "TURNOVER_DIFF_FEATURES",
    "TradeTurnoverConfig", "V8B_ADDITIONS", "V8B_REPLACEMENTS",
    "build_pit_turnover_v8_features", "compute_turnover_v8_matchup_features",
    "export_latest_team_turnover_v8",
]


@dataclass(frozen=True)
class TradeTurnoverConfig:
    """Hyperparameters for strictly PIT Track `v8b` Roster-Turnover & Kish Similarity Ratings."""

    ridge_alpha: float = 10.0
    ridge_alpha_ewma15: float = 8.0
    hca_ridge_alpha: float = 1.0
    base_half_life_days: float = 70.0
    ewma15_half_life_days: float = 24.0
    ewma10_half_life_games: float = 7.0
    prior_season_carry: float = 0.38
    margin_soft_cap: float = 14.0
    prior_skill_3p_fga: float = 700.0
    prior_skill_mid_fga: float = 500.0
    zreg_mid_weight: float = 0.45
    recent_window_games: int = 5
    min_games_for_churn: int = 8
    churn_ramp_games: float = 8.0
    churn_break_threshold: float = 0.22
    churn_break_cooldown: int = 15
    churn_excess_floor: float = 0.15
    departed_prior_half_life_days: float = 70.0
    departed_soft_scale: float = 0.015
    departed_hard_thresh: float = 0.015
    sim_min_floor: float = 0.05
    sim_shrink_lambda: float = 8.0
    sim_ctrl_lambda: float = 10.0
    sim_gamma_primary: float = 5.0
    sim_gamma_finite: float = 4.0
    sim_gp_ramp_start: float = 20.0
    sim_gp_ramp_width: float = 20.0
    sim_hl_finite_days: float = 100.0
    include_prior_playoffs: bool = True


def _l1_sim(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    if not a or not b:
        return 1.0
    tot = 0.0
    for p, va in a.items():
        vb = b.get(p, 0.0)
        if vb > 0.0:
            tot += va if va < vb else vb
    return max(0.0, min(1.0, tot))


def _cos_sim(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    if not a or not b:
        return 1.0
    dot = na = 0.0
    for p, va in a.items():
        na += va * va
        vb = b.get(p, 0.0)
        if vb > 0.0:
            dot += va * vb
    nb = sum(v * v for v in b.values())
    if na <= 1e-12 or nb <= 1e-12:
        return 1.0
    return max(0.0, min(1.0, dot / math.sqrt(na * nb)))


_DIFF_KEY_PAIRS: Tuple[Tuple[str, str], ...] = tuple((f, f[:-5]) for f in TURNOVER_DIFF_FEATURES)


def compute_turnover_v8_matchup_features(
    hs: Mapping[str, float], as_: Mapping[str, float]
) -> Dict[str, float]:
    """Compute exact antisymmetric (`f(H, A) == -f(A, H)`) Track `v8b` matchup features."""
    return {out_k: float(hs[src_k]) - float(as_[src_k]) for out_k, src_k in _DIFF_KEY_PAIRS}


class _ChronologicalTurnoverV8State:
    """Strictly PIT (`game_date < d`) state machine for Roster Turnover & Kish Similarity Ratings."""

    _SK_KEYS: Tuple[str, ...] = (
        "c3_fgm", "atb3_fgm", "c3_x_fgm", "atb3_x_fgm", "fg3a",
        "paint_fgm", "mid_fgm", "paint_x_fgm", "mid_x_fgm", "pm_fga", "box_3m", "box_3a",
    )

    def __init__(self, teams: List[str], cfg: TradeTurnoverConfig, darko_cfg: Optional[DarkoRAPMConfig] = None) -> None:
        self.cfg, self.teams = cfg, sorted(teams)
        self.n = len(self.teams)
        self.idx = {t: i for i, t in enumerate(self.teams)}
        self.darko = _PITDarkoEngine(darko_cfg or DarkoRAPMConfig())

        dim = 2 * self.n + 1
        # 3 RHS: 0=CTG non-GT ORtg (uncap), 1=spatial zreg cap14, 2=raw cap14
        self.A_s, self.B_s, self.P_s = np.zeros((dim, dim)), np.zeros((dim, 3)), np.zeros((dim, 3))
        self.P_s[-1, :] = 2.0
        self.A_e15, self.B_e15 = np.zeros((dim, dim)), np.zeros((dim, 3))
        self.reg_s = np.eye(dim) * cfg.ridge_alpha; self.reg_s[-1, -1] = cfg.hca_ridge_alpha
        self.reg_e15 = np.eye(dim) * cfg.ridge_alpha_ewma15; self.reg_e15[-1, -1] = cfg.hca_ridge_alpha

        self.off_s, self.def_s, self.hca_s = np.zeros((self.n, 3)), np.zeros((self.n, 3)), np.full(3, 2.0)
        self.off_e15, self.def_e15 = np.zeros((self.n, 3)), np.zeros((self.n, 3))
        self.sk = {k: np.zeros(self.n, dtype=np.float64) for k in self._SK_KEYS}
        self.lg_ortg_w = self.lg_poss_w = self.lg_3m = self.lg_3a = 0.0
        self.prev_lg_ortg, self.prev_lg_3p = 112.0, 0.355
        self.ew10_ng_num, self.ew10_ng_den = np.zeros(self.n), np.zeros(self.n)

        self.season_games: List[Tuple[int, int, int, float, float, np.ndarray, np.ndarray, Dict[str, float], Dict[str, float]]] = []
        self.team_hist_sh: Dict[str, List[Tuple[int, Dict[str, float]]]] = {t: [] for t in self.teams}
        self.team_last_break_g: Dict[str, int] = {t: -999 for t in self.teams}
        self.p_first_team: Dict[str, str] = {}
        self.p_cur_team: Dict[str, str] = {}
        self.p_min_on_team: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        self.cur_season: Optional[int] = None
        self.last_date: Optional[date] = None

    def _solve_base(self) -> None:
        n = self.n
        bs = np.linalg.solve(self.A_s + self.reg_s, self.B_s + self.reg_s @ self.P_s)
        self.off_s = bs[:n] - bs[:n].mean(axis=0, keepdims=True)
        self.def_s = bs[n : 2 * n] - bs[n : 2 * n].mean(axis=0, keepdims=True)
        self.hca_s = bs[-1].copy()
        p_mid = np.vstack([self.off_s, self.def_s, bs[-1:]])
        be = np.linalg.solve(self.A_e15 + self.reg_e15, self.B_e15 + self.reg_e15 @ p_mid)
        self.off_e15 = be[:n] - be[:n].mean(axis=0, keepdims=True)
        self.def_e15 = be[n : 2 * n] - be[n : 2 * n].mean(axis=0, keepdims=True)

    def advance_to_date(self, season: int, cur_d: date, d_ord: int, *, allow_darko_solve: bool = True) -> None:
        cfg = self.cfg
        self.darko.advance_date_before_emit(season, d_ord, allow_solve=allow_darko_solve)
        if self.cur_season is None:
            self.cur_season = season
            self._solve_base()
            return
        if season > self.cur_season:
            self._solve_base()
            if self.lg_poss_w >= 200.0:
                self.prev_lg_ortg = self.lg_ortg_w / self.lg_poss_w
            if self.lg_3a >= 500.0:
                self.prev_lg_3p = self.lg_3m / self.lg_3a
            n = self.n
            self.P_s[:n], self.P_s[n : 2 * n], self.P_s[-1, :] = cfg.prior_season_carry * self.off_s, cfg.prior_season_carry * self.def_s, 2.0
            for mat in (self.A_s, self.B_s, self.A_e15, self.B_e15):
                mat.fill(0.0)
            self.lg_ortg_w = self.lg_poss_w = self.lg_3m = self.lg_3a = 0.0
            for k in self.sk:
                self.sk[k] *= 0.45
            prev_ng = np.divide(self.ew10_ng_num, self.ew10_ng_den, out=np.zeros(n), where=self.ew10_ng_den > 0.5)
            self.ew10_ng_den[:] = 2.5
            self.ew10_ng_num[:] = 2.5 * cfg.prior_season_carry * prev_ng
            self.season_games.clear()
            for t in self.teams:
                self.team_hist_sh[t].clear()
                self.team_last_break_g[t] = -999
            self.p_first_team.clear(); self.p_cur_team.clear(); self.p_min_on_team.clear()
            self.cur_season, self.last_date = season, None
            self._solve_base()
            return
        if self.last_date is not None and (dt := (cur_d - self.last_date).days) > 0:
            gs = math.exp(-math.log(2.0) * float(dt) / cfg.base_half_life_days)
            g15 = math.exp(-math.log(2.0) * float(dt) / cfg.ewma15_half_life_days)
            self.A_s *= gs; self.B_s *= gs; self.A_e15 *= g15; self.B_e15 *= g15
            self.lg_ortg_w *= gs; self.lg_poss_w *= gs; self.lg_3m *= gs; self.lg_3a *= gs
        self._solve_base()

    def _recent_trade_aware_rotation(self, tm: str) -> Dict[str, float]:
        hlist = self.team_hist_sh[tm]
        ng = len(hlist)
        if ng == 0:
            return {}
        kw = min(self.cfg.recent_window_games, ng)
        raw_r: Dict[str, float] = defaultdict(float)
        for _, sh in hlist[-kw:]:
            for p, v in sh.items():
                raw_r[p] += v / kw
        r_tr: Dict[str, float] = {}
        for p, v in raw_r.items():
            if self.p_cur_team.get(p, tm) != tm:
                continue
            arr = self.p_min_on_team.get((tm, p))
            r_tr[p] = float(sum(arr) / len(arr)) if (self.p_first_team.get(p, tm) != tm and arr and len(arr) < kw) else v
        tot = sum(r_tr.values())
        return {p: v / tot for p, v in r_tr.items()} if tot > 1e-6 else dict(raw_r)

    def compute_all_team_snapshots(self, season: int, d_ord: int) -> Dict[str, Dict[str, float]]:
        """Compute strictly PIT (`< cur_d`) per-team turnover & Kish similarity ratings for all teams."""
        cfg, n = self.cfg, self.n
        rtr_map: Dict[str, Dict[str, float]] = {}
        base_meta: Dict[str, Dict[str, float]] = {}

        for tm in self.teams:
            ti = self.idx[tm]
            hlist = self.team_hist_sh[tm]
            ng = len(hlist)
            r_tr = self._recent_trade_aware_rotation(tm)
            rtr_map[tm] = r_tr

            dk_snap, _ = self.darko.snapshot_team(season, tm, d_ord)
            dk_net = float(dk_snap["darko_240_net"])

            churn_l1 = churn_cos = trade_churn = acq_dk_delta = dep_dk_70d = dep_dk_hard = 0.0
            if ng >= cfg.min_games_for_churn:
                pri_list = hlist[: -cfg.recent_window_games]
                ramp = min(1.0, len(pri_list) / cfg.churn_ramp_games)
                r_pri: Dict[str, float] = defaultdict(float)
                for _, sh in pri_list:
                    for p, v in sh.items():
                        r_pri[p] += v / len(pri_list)

                churn_l1 = ramp * (1.0 - _l1_sim(r_tr, r_pri))
                churn_cos = ramp * (1.0 - _cos_sim(r_tr, r_pri))
                tr_in = sum(v for p, v in r_tr.items() if self.p_first_team.get(p, tm) != tm)
                tr_out = sum(v for p, v in r_pri.items() if self.p_cur_team.get(p, tm) != tm)
                trade_churn = ramp * min(1.0, 0.5 * (tr_in + tr_out) + 0.5 * max(tr_in, tr_out))

                for p in (set(r_tr) | set(r_pri)):
                    dp = r_tr.get(p, 0.0) - r_pri.get(p, 0.0)
                    if abs(dp) < 1e-6:
                        continue
                    ps = self.darko.players.get(p)
                    po, pd_v = self.darko.player_od(ps)[:2] if ps is not None else (-1.35, -1.25)
                    acq_dk_delta += 5.0 * dp * (po + pd_v)
                acq_dk_delta *= ramp

                r_p70: Dict[str, float] = defaultdict(float)
                w70 = 0.0
                for g_ord_i, sh in hlist:
                    ww = math.exp(-math.log(2.0) * float(max(0, d_ord - g_ord_i)) / cfg.departed_prior_half_life_days)
                    w70 += ww
                    for p, v in sh.items():
                        r_p70[p] += ww * v
                if w70 > 1e-9:
                    inv_w = 1.0 / w70
                    for p, rp_raw in r_p70.items():
                        rp70 = rp_raw * inv_w
                        rn = r_tr.get(p, 0.0)
                        if rp70 <= rn:
                            continue
                        ps = self.darko.players.get(p)
                        po, pd_v = self.darko.player_od(ps)[:2] if ps is not None else (-1.35, -1.25)
                        val = 5.0 * (rn - rp70) * (po + pd_v)
                        dep_dk_70d += math.exp(-rn / cfg.departed_soft_scale) * val
                        if rn < cfg.departed_hard_thresh and rp70 >= cfg.departed_hard_thresh:
                            dep_dk_hard += val
                dep_dk_70d *= ramp
                dep_dk_hard *= ramp

            post_g = max(0, ng - self.team_last_break_g[tm]) if self.team_last_break_g[tm] >= 0 else 40
            stale_o, stale_d = float(self.off_s[ti, 0]), float(self.def_s[ti, 1])
            stale_net = stale_o - stale_d
            e15_o, e15_d = float(self.off_e15[ti, 0]), float(self.def_e15[ti, 1])
            e15_net = e15_o - e15_d
            ew10_net = float(self.ew10_ng_num[ti] / self.ew10_ng_den[ti]) if self.ew10_ng_den[ti] > 0.5 else stale_net
            dk_gap = dk_net - stale_net

            base_meta[tm] = {
                "gp": float(ng),
                "roster_churn_l1": churn_l1, "roster_churn_cos": churn_cos, "trade_churn_l1": trade_churn,
                "post_churn_games": float(min(40, post_g)),
                "post_churn_recency": math.exp(-float(post_g) / 12.0) if self.team_last_break_g[tm] >= 0 else 0.0,
                "acquired_star_darko_delta": acq_dk_delta,
                "departed_darko_70d": dep_dk_70d, "departed_darko_hard": dep_dk_hard,
                "darko_240_net": dk_net, "stale_adj_net": stale_net,
                "churn_x_darko_net": churn_l1 * dk_net, "churn_x_darko_gap": churn_l1 * dk_gap,
                "churn_ex_x_darko_gap": max(0.0, churn_l1 - cfg.churn_excess_floor) * dk_gap,
                "trade_x_darko_gap": trade_churn * dk_gap,
                "ewma10_non_gt_net": ew10_net, "ewma15_adj_net": e15_net,
                "ewma15_adj_ortg": e15_o, "ewma15_adj_drtg": e15_d, "ewma15_vs_stale_net": e15_net - stale_net,
            }

        # Normalized GP-gated Trade-Aware Cosine Roster-Similarity Ratings
        # Specs: (gamma, hl_days, gp_ramp_start, gp_ramp_width, lam)
        #   0: Primary GP-20 ramped pure cosine similarity (gamma=5, hl=inf, ramp 20..40, lam=8)
        #   1: Unramped sensitivity (gamma=5, hl=inf, ramp=0, lam=8)
        #   2: Finite half-life sensitivity (gamma=4, hl=100d, ramp 15..35, lam=8)
        #   3: Exact gamma=0 control (gamma=0, hl=70d, lam=10)
        sim_specs = (
            (cfg.sim_gamma_primary, 0.0, cfg.sim_gp_ramp_start, cfg.sim_gp_ramp_width, cfg.sim_shrink_lambda),
            (cfg.sim_gamma_primary, 0.0, 0.0, 1.0, cfg.sim_shrink_lambda),
            (cfg.sim_gamma_finite, cfg.sim_hl_finite_days, 15.0, cfg.sim_gp_ramp_width, cfg.sim_shrink_lambda),
            (0.0, cfg.base_half_life_days, 0.0, 1.0, cfg.sim_ctrl_lambda),
        )
        n_sp = len(sim_specs)
        t_ng = np.array([base_meta[tm]["gp"] for tm in self.teams], dtype=np.float64)
        w1 = np.zeros((n_sp, n), dtype=np.float64)
        wr = np.zeros((n_sp, n), dtype=np.float64)
        d_acc = np.zeros((n_sp, n), dtype=np.float64)
        o0_acc, o2_acc = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

        off_s, def_s, hca_s, s_floor = self.off_s, self.def_s, self.hca_s, cfg.sim_min_floor
        hl_fin, hl_base = cfg.sim_hl_finite_days, cfg.base_half_life_days

        for g_ord, hi, ai, hca_sgn, wt, yh, ya, h_sh, a_sh in self.season_games:
            dt_g = float(max(0, d_ord - g_ord))
            td_fin = math.exp(-math.log(2.0) * dt_g / hl_fin)
            td_base = math.exp(-math.log(2.0) * dt_g / hl_base)
            sh_c = max(s_floor, _cos_sim(rtr_map[self.teams[hi]], h_sh))
            sa_c = max(s_floor, _cos_sim(rtr_map[self.teams[ai]], a_sh))

            o0_h = yh[0] - def_s[ai, 0] - 0.5 * hca_sgn * hca_s[0]
            o0_a = ya[0] - def_s[hi, 0] + 0.5 * hca_sgn * hca_s[0]
            o2_h = yh[2] - def_s[ai, 2] - 0.5 * hca_sgn * hca_s[2]
            o2_a = ya[2] - def_s[hi, 2] + 0.5 * hca_sgn * hca_s[2]
            d1_h = ya[1] - off_s[ai, 1] + 0.5 * hca_sgn * hca_s[1]
            d1_a = yh[1] - off_s[hi, 1] - 0.5 * hca_sgn * hca_s[1]

            for si, (gam, hl_val, r0, rw, _) in enumerate(sim_specs):
                td_v = 1.0 if hl_val <= 0.0 else (td_fin if hl_val == hl_fin else td_base)
                bw = wt * td_v
                if gam > 0.0:
                    gh = gam * min(1.0, max(0.0, (t_ng[hi] - r0) / rw)) if r0 > 0.0 else gam
                    ga = gam * min(1.0, max(0.0, (t_ng[ai] - r0) / rw)) if r0 > 0.0 else gam
                    wh = bw * (sh_c ** gh) if gh > 0.0 else bw
                    wa = bw * (sa_c ** ga) if ga > 0.0 else bw
                else:
                    wh, wa = bw, bw
                w1[si, hi] += wh; wr[si, hi] += bw; d_acc[si, hi] += wh * d1_h
                w1[si, ai] += wa; wr[si, ai] += bw; d_acc[si, ai] += wa * d1_a
                if si == 2:
                    o0_acc[hi] += wh * o0_h; o0_acc[ai] += wa * o0_a
                    o2_acc[hi] += wh * o2_h; o2_acc[ai] += wa * o2_a

        sp_d = np.zeros((n_sp, n), dtype=np.float64)
        for si, (_, _, _, _, lam) in enumerate(sim_specs):
            ybar = np.divide(d_acc[si], w1[si], out=np.zeros(n), where=w1[si] > 1e-9)
            dv = (wr[si] * ybar + lam * self.P_s[n : 2 * n, 1]) / (wr[si] + lam)
            sp_d[si] = dv - np.mean(dv)

        lam2 = sim_specs[2][4]
        o0_bar = np.divide(o0_acc, w1[2], out=np.zeros(n), where=w1[2] > 1e-9)
        o2_bar = np.divide(o2_acc, w1[2], out=np.zeros(n), where=w1[2] > 1e-9)
        o0_v = (wr[2] * o0_bar + lam2 * self.P_s[:n, 0]) / (wr[2] + lam2); o0_v -= np.mean(o0_v)
        o2_v = (wr[2] * o2_bar + lam2 * self.P_s[:n, 2]) / (wr[2] + lam2); o2_v -= np.mean(o2_v)

        for ti, tm in enumerate(self.teams):
            bm = base_meta[tm]
            bm["churn_adj_drtg"] = float(sp_d[0, ti])
            bm["churn_adj_drtg_unramp"] = float(sp_d[1, ti])
            bm["churn_adj_drtg_g4_hl100"] = float(sp_d[2, ti])
            bm["churn_adj_drtg_g0_ctrl"] = float(sp_d[3, ti])
            bm["churn_adj_ortg"] = float(o0_v[ti])
            bm["churn_adj_ortg_cap14"] = float(o2_v[ti])
            bm["churn_adj_net"] = float(o0_v[ti] - sp_d[0, ti])
            bm["churn_adj_net_unramp"] = float(o0_v[ti] - sp_d[1, ti])
        return base_meta

    def ingest_date_games(
        self, cur_d: date, d_ord: int, day_rows: List[Any],
        st_map: Mapping[str, Mapping[str, float]], sq_map: Mapping[str, Mapping[str, float]],
        day_pb: Mapping[Tuple[str, str], List[Any]], tm_min_sum: Mapping[Tuple[str, str], float],
        day_stints: Mapping[str, List[Any]],
    ) -> None:
        cfg, n, sk = self.cfg, self.n, self.sk
        lg_o = self.lg_ortg_w / self.lg_poss_w if self.lg_poss_w >= 200.0 else self.prev_lg_ortg
        lg_3 = self.lg_3m / self.lg_3a if self.lg_3a >= 500.0 else self.prev_lg_3p
        cap, a10 = cfg.margin_soft_cap, 1.0 - (0.5 ** (1.0 / cfg.ewma10_half_life_games))

        def _co(p1: float, p2: float, po: float, c_val: float) -> Tuple[float, float]:
            if c_val >= 90.0:
                return 100.0 * p1 / po, 100.0 * p2 / po
            sh_c = 0.5 * (_soft_cap_delta(p1 - p2, c_val) - (p1 - p2))
            return 100.0 * (p1 + sh_c) / po, 100.0 * (p2 - sh_c) / po

        for r in day_rows:
            gid, ht, at = str(r.game_id), str(r.home_team), str(r.away_team)
            hi, ai = self.idx[ht], self.idx[at]
            hca_sgn = 0.0 if bool(r.is_neutral) else 1.0
            poss = float(np.clip(0.5 * (float(r.home_poss_est) + float(r.away_poss_est)), 65.0, 145.0))
            wt, hp, ap = poss / 100.0, float(r.home_score), float(r.away_score)

            st, sq_r = st_map.get(gid), sq_map.get(gid)
            e3_h = (sk["box_3m"][hi] + cfg.prior_skill_3p_fga * lg_3) / (sk["box_3a"][hi] + cfg.prior_skill_3p_fga)
            e3_a = (sk["box_3m"][ai] + cfg.prior_skill_3p_fga * lg_3) / (sk["box_3a"][ai] + cfg.prior_skill_3p_fga)
            h_3l = 3.0 * (float(r.home_fg3m) - float(r.home_fg3a) * e3_h)
            a_3l = 3.0 * (float(r.away_fg3m) - float(r.away_fg3a) * e3_a)

            if sq_r is not None:
                h3_sk = (sk["c3_fgm"][hi] + sk["atb3_fgm"][hi] - sk["c3_x_fgm"][hi] - sk["atb3_x_fgm"][hi]) / (sk["fg3a"][hi] + cfg.prior_skill_3p_fga)
                a3_sk = (sk["c3_fgm"][ai] + sk["atb3_fgm"][ai] - sk["c3_x_fgm"][ai] - sk["atb3_x_fgm"][ai]) / (sk["fg3a"][ai] + cfg.prior_skill_3p_fga)
                hm_sk = (sk["paint_fgm"][hi] + sk["mid_fgm"][hi] - sk["paint_x_fgm"][hi] - sk["mid_x_fgm"][hi]) / (sk["pm_fga"][hi] + cfg.prior_skill_mid_fga)
                am_sk = (sk["paint_fgm"][ai] + sk["mid_fgm"][ai] - sk["paint_x_fgm"][ai] - sk["mid_x_fgm"][ai]) / (sk["pm_fga"][ai] + cfg.prior_skill_mid_fga)
                h_zl = 3.0 * ((sq_r["c3_fgm"] + sq_r["atb3_fgm"]) - (sq_r["c3_x_fgm"] + sq_r["atb3_x_fgm"]) - sq_r["fg3a"] * h3_sk) + cfg.zreg_mid_weight * 2.0 * ((sq_r["paint_fgm"] + sq_r["mid_fgm"]) - (sq_r["paint_x_fgm"] + sq_r["mid_x_fgm"]) - (sq_r["paint_fga"] + sq_r["mid_fga"]) * hm_sk)
                a_zl = 3.0 * ((sq_r["opp_c3_fgm"] + sq_r["opp_atb3_fgm"]) - (sq_r["opp_c3_x_fgm"] + sq_r["opp_atb3_x_fgm"]) - sq_r["opp_fg3a"] * a3_sk) + cfg.zreg_mid_weight * 2.0 * ((sq_r["opp_paint_fgm"] + sq_r["opp_mid_fgm"]) - (sq_r["opp_paint_x_fgm"] + sq_r["opp_mid_x_fgm"]) - (sq_r["opp_paint_fga"] + sq_r["opp_mid_fga"]) * am_sk)
            else:
                h_zl, a_zl = h_3l, a_3l

            if st is not None and st["tot_po"] >= 50.0 and st["cng_po"] >= 40.0:
                o_ng_h, o_ng_a = _co(st["cng_hp"], st["cng_ap"], max(45.0, poss * (st["cng_po"] / st["tot_po"])), 99.0)
            else:
                o_ng_h, o_ng_a = 100.0 * hp / poss, 100.0 * ap / poss
            o_zr_h, o_zr_a = _co(hp - h_zl, ap - a_zl, poss, cap)
            o_c14_h, o_c14_a = _co(hp, ap, poss, cap)

            yh = np.array([o_ng_h - lg_o, o_zr_h - lg_o, o_c14_h - lg_o], dtype=np.float64)
            ya = np.array([o_ng_a - lg_o, o_zr_a - lg_o, o_c14_a - lg_o], dtype=np.float64)
            rank1_od_update(self.A_s, self.B_s, hi, ai, n, hca_sgn, wt, yh, ya)
            rank1_od_update(self.A_e15, self.B_e15, hi, ai, n, hca_sgn, wt, yh, ya)

            ng_net_h = (o_ng_h - o_ng_a) - hca_sgn * 2.0
            for ti_g, ngn in ((hi, ng_net_h), (ai, -ng_net_h)):
                self.ew10_ng_num[ti_g] = (1.0 - a10) * self.ew10_ng_num[ti_g] + a10 * ngn
                self.ew10_ng_den[ti_g] = (1.0 - a10) * self.ew10_ng_den[ti_g] + a10

            self.lg_ortg_w += hp + ap; self.lg_poss_w += 2.0 * wt
            self.lg_3m += float(r.home_fg3m) + float(r.away_fg3m); self.lg_3a += float(r.home_fg3a) + float(r.away_fg3a)
            sk["box_3m"][hi] += float(r.home_fg3m); sk["box_3a"][hi] += float(r.home_fg3a)
            sk["box_3m"][ai] += float(r.away_fg3m); sk["box_3a"][ai] += float(r.away_fg3a)
            if sq_r is not None:
                for ti_s, pfx in ((hi, ""), (ai, "opp_")):
                    for k_sq in ("c3_fgm", "atb3_fgm", "c3_x_fgm", "atb3_x_fgm", "fg3a", "paint_fgm", "mid_fgm", "paint_x_fgm", "mid_x_fgm"):
                        sk[k_sq][ti_s] += sq_r[f"{pfx}{k_sq}"]
                    sk["pm_fga"][ti_s] += sq_r[f"{pfx}paint_fga"] + sq_r[f"{pfx}mid_fga"]

            h_sh: Dict[str, float] = {}; a_sh: Dict[str, float] = {}
            for tm, sh_d in ((ht, h_sh), (at, a_sh)):
                p_rows = day_pb.get((gid, tm), [])
                tot_m = sum(pr[3] for pr in p_rows if (not pr[6]) and pr[3] > 0.0)
                if tot_m > 0.0:
                    for pr in p_rows:
                        pid, mv, is_dnp = pr[0], pr[3], pr[6]
                        if (not is_dnp) and mv > 0.0:
                            sh_v = mv / tot_m
                            sh_d[pid] = sh_v
                            if pid not in self.p_first_team:
                                self.p_first_team[pid] = tm
                            self.p_cur_team[pid] = tm
                            self.p_min_on_team[(tm, pid)].append(sh_v)
                    self.team_hist_sh[tm].append((d_ord, sh_d))
                    ng_now = len(self.team_hist_sh[tm])
                    if ng_now >= cfg.min_games_for_churn + 2:
                        r_tr_n = self._recent_trade_aware_rotation(tm)
                        pri_n = self.team_hist_sh[tm][: -cfg.recent_window_games]
                        rp_n: Dict[str, float] = defaultdict(float)
                        for _, d0 in pri_n:
                            for pp, vv in d0.items():
                                rp_n[pp] += vv / len(pri_n)
                        if (1.0 - _l1_sim(r_tr_n, rp_n)) > cfg.churn_break_threshold and (ng_now - self.team_last_break_g[tm]) > cfg.churn_break_cooldown:
                            self.team_last_break_g[tm] = ng_now
            self.season_games.append((d_ord, hi, ai, hca_sgn, wt, yh, ya, h_sh, a_sh))

        self.darko.ingest_date(d_ord, day_rows, dict(day_pb), dict(tm_min_sum), dict(day_stints))
        self.last_date = cur_d


def _load_inputs(
    games_df: Optional[pd.DataFrame], player_box_df: Optional[pd.DataFrame],
    stints_df: Optional[pd.DataFrame], shot_quality_df: Optional[pd.DataFrame], raw_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame]:
    rp = Path(raw_dir)
    g = games_df if games_df is not None else pd.read_parquet(rp / "canonical_games.parquet")
    p = player_box_df if player_box_df is not None else pd.read_parquet(rp / "canonical_player_box.parquet")
    st_path = rp / "pbp_stints_2019_2027.parquet"
    st = stints_df if stints_df is not None else (pd.read_parquet(st_path) if st_path.is_file() else None)
    if shot_quality_df is not None:
        sq = shot_quality_df
    elif (rp / "pit_shot_quality.parquet").is_file():
        sq = pd.read_parquet(rp / "pit_shot_quality.parquet")
    else:
        sq = build_pit_shot_quality_table(g, raw_dir=rp, cache_path=DEFAULT_SHOT_QUALITY_CACHE)
    return g, p, st, sq


def build_pit_turnover_v8_features(
    games_df: Optional[pd.DataFrame] = None, player_box_df: Optional[pd.DataFrame] = None,
    *, stints_df: Optional[pd.DataFrame] = None, shot_quality_df: Optional[pd.DataFrame] = None,
    raw_dir: Path = RAW_DATA_DIR, config: Optional[TradeTurnoverConfig] = None,
    target_season_types: Sequence[int] = (2,), cache_path: Optional[Path] = DEFAULT_TURNOVER_CACHE,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Build (or load cached) strictly PIT game-level Track `v8b` turnover feature matrix."""
    if not force_rebuild and cache_path is not None and Path(cache_path).is_file():
        return pd.read_parquet(cache_path)

    cfg = config or TradeTurnoverConfig()
    g, p, st, sq = _load_inputs(games_df, player_box_df, stints_df, shot_quality_df, Path(raw_dir))
    st_keep, target_st = ([2, 3] if cfg.include_prior_playoffs else [2]), set(int(x) for x in target_season_types)
    g_use, p_use = g[g["season_type"].isin(st_keep)].copy(), p[p["season_type"].isin(st_keep)].copy()
    st_use = st[st["season_type"].isin(st_keep)].copy() if st is not None else pd.DataFrame()

    st_map = aggregate_stints_non_gt(st_use) if not st_use.empty else {}
    sq_map = _build_sq_home_lookup(sq)
    ordered, tm_min_sum, pb_by_date = prepare_darko_pbox_by_date(g_use, p_use)
    st_by_date = index_stints_by_date(st_use) if not st_use.empty else {}
    if ordered.empty:
        return pd.DataFrame()

    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)) | set(load_arenas_geo()))
    state = _ChronologicalTurnoverV8State(teams, cfg)

    records: List[Dict[str, Any]] = []
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str = str(game_date)[:10]
        cur_d, d_ord = _parse_iso_date(date_str), iso_date_ordinal(date_str)
        day_rows = list(grp.itertuples(index=False))
        s_max = max(int(r.season) for r in day_rows)
        state.advance_to_date(s_max, cur_d, d_ord, allow_darko_solve=True)

        target_today = [r for r in day_rows if int(r.season_type) in target_st]
        if target_today:
            snaps = state.compute_all_team_snapshots(s_max, d_ord)
            for r in target_today:
                hs, as_ = snaps[str(r.home_team)], snaps[str(r.away_team)]
                rec: Dict[str, Any] = {
                    "game_id": str(r.game_id), "season": int(r.season), "season_type": int(r.season_type), "game_date": date_str,
                    "home_roster_churn_l1": hs["roster_churn_l1"], "away_roster_churn_l1": as_["roster_churn_l1"],
                    "home_trade_churn_l1": hs["trade_churn_l1"], "away_trade_churn_l1": as_["trade_churn_l1"],
                    "home_post_churn_games": hs["post_churn_games"], "away_post_churn_games": as_["post_churn_games"],
                    "home_churn_adj_drtg": hs["churn_adj_drtg"], "away_churn_adj_drtg": as_["churn_adj_drtg"],
                    "home_departed_darko_70d": hs["departed_darko_70d"], "away_departed_darko_70d": as_["departed_darko_70d"],
                }
                rec.update(compute_turnover_v8_matchup_features(hs, as_))
                records.append(rec)

        state.ingest_date_games(
            cur_d, d_ord, day_rows, st_map, sq_map,
            pb_by_date.get(date_str, {}), tm_min_sum, st_by_date.get(date_str, {}),
        )

    out = pd.DataFrame(records)
    if cache_path is not None and not out.empty:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache_path, index=False)
    return out


def export_latest_team_turnover_v8(
    season: int = 2027, games_df: Optional[pd.DataFrame] = None, player_box_df: Optional[pd.DataFrame] = None,
    raw_dir: Path = RAW_DATA_DIR, *, as_of_date: Optional[str] = None,
    stints_df: Optional[pd.DataFrame] = None, shot_quality_df: Optional[pd.DataFrame] = None,
    config: Optional[TradeTurnoverConfig] = None, exact_rapm_schedule: bool = False,
) -> Dict[str, Any]:
    """Export pure-JSON per-team Track `v8b` churn & Kish similarity-adjusted ratings for live serving."""
    cfg = config or TradeTurnoverConfig()
    g, p, st, sq = _load_inputs(games_df, player_box_df, stints_df, shot_quality_df, Path(raw_dir))
    if as_of_date is not None:
        cut = str(as_of_date)[:10]
        g, p = g[g["game_date"].astype(str).str[:10] < cut].copy(), p[p["game_date"].astype(str).str[:10] < cut].copy()
        st = st[st["game_date"].astype(str).str[:10] < cut].copy() if st is not None else None
        sq = sq[sq["game_date"].astype(str).str[:10] < cut].copy()

    st_keep = [2, 3] if cfg.include_prior_playoffs else [2]
    g_use, p_use = g[g["season_type"].isin(st_keep)].copy(), p[p["season_type"].isin(st_keep)].copy()
    st_use = st[st["season_type"].isin(st_keep)].copy() if st is not None else pd.DataFrame()

    st_map = aggregate_stints_non_gt(st_use) if not st_use.empty else {}
    sq_map = _build_sq_home_lookup(sq)
    ordered, tm_min_sum, pb_by_date = prepare_darko_pbox_by_date(g_use, p_use)
    st_by_date = index_stints_by_date(st_use) if not st_use.empty else {}
    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)) | set(load_arenas_geo()))
    state = _ChronologicalTurnoverV8State(teams, cfg)

    last_d: Optional[date] = None
    last_ord = 0
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str = str(game_date)[:10]
        cur_d, d_ord = _parse_iso_date(date_str), iso_date_ordinal(date_str)
        day_rows = list(grp.itertuples(index=False))
        state.advance_to_date(max(int(r.season) for r in day_rows), cur_d, d_ord, allow_darko_solve=exact_rapm_schedule)
        state.ingest_date_games(
            cur_d, d_ord, day_rows, st_map, sq_map,
            pb_by_date.get(date_str, {}), tm_min_sum, st_by_date.get(date_str, {}),
        )
        last_d, last_ord = cur_d, d_ord

    target_d = _parse_iso_date(as_of_date) if as_of_date is not None else (last_d or date.today())
    target_ord = iso_date_ordinal(str(target_d)) if as_of_date is not None else (last_ord + 1)
    state.advance_to_date(int(season), target_d, target_ord, allow_darko_solve=exact_rapm_schedule)
    if not exact_rapm_schedule:
        state.darko.solve_darko_rapm()

    snaps = state.compute_all_team_snapshots(int(season), target_ord)
    return {
        "season": int(season), "as_of_date": str(target_d),
        "config": {
            "estimator": "gp20_ramped_normalized_cosine_similarity",
            "sim_gamma_primary": cfg.sim_gamma_primary,
            "sim_gp_ramp_start": cfg.sim_gp_ramp_start,
            "sim_gp_ramp_width": cfg.sim_gp_ramp_width,
            "sim_shrink_lambda": cfg.sim_shrink_lambda,
            "departed_prior_half_life_days": cfg.departed_prior_half_life_days,
            "departed_soft_scale": cfg.departed_soft_scale,
        },
        "teams": {tid: {k: round(float(v), 6) for k, v in snaps[tid].items()} for tid in teams},
    }
