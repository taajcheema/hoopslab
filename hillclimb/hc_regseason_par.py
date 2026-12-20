#!/usr/bin/env python3
"""HoopsLab Phase 4 Hill-Climb: Strictly PIT NBA Player Impact (BPM / RAPM / PAR).

Runs zero-leakage point-in-time (game_date < d) player-impact ablations strictly on
2021-2025 rolling OOT CV (n=6,002), tests Board #20 training-window & season-age
decay weighting, runs a clearly labeled live_injury_ceiling diagnostic, and performs
a single locked evaluation on frozen 2026 holdout and unseen 2027 OOS.
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import CalibrationBlock, LinearBlock, LinkType, ModelArtifact
from ml.features_pit import build_regseason_pit_features
from ml.inference import compute_artifact_sha256, predict_proba_pure_json
from ml.regseason_model import (
    REGSEASON_MODEL_FEATURES,
    _fit_scalar_link_scale,
    _vec_link_cdf,
    compute_classification_metrics,
    score_dataframe_pure_json,
)

GAMES_PATH = REPO_ROOT / "data" / "raw" / "canonical_games.parquet"
PBOX_PATH = REPO_ROOT / "data" / "raw" / "canonical_player_box.parquet"
SPREADS_PATH = REPO_ROOT / "data" / "raw" / "historical_market_spreads.parquet"
V1_MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v1.json"
OUT_JSON_PATH = REPO_ROOT / "hillclimb" / "hc_regseason_par_results.json"

STAT_COLS = ("pts", "orb", "drb", "ast", "stl", "blk", "fg3m", "fg3a", "fga", "fta", "tov", "pf")
W_BOX_V1 = np.array([0.86, 0.72, 0.30, 0.65, 1.35, 0.90, 0.30, 0.0, -0.72, -0.34, -1.15, -0.25])
# Empirical box-score weights fitted strictly on 2015-2020 RAPM (< 2021, zero CV leakage)
W_BOX_EMP2020 = np.array([0.59, 0.08, 0.15, 0.36, 0.71, 0.26, 0.33, -0.07, -0.59, -0.30, -0.69, -0.22])
NON_PAR_BASE = tuple(f for f in REGSEASON_MODEL_FEATURES if f not in ("active_par_diff", "injury_adj_pts"))
TIER1_PAR = ("active_par_diff", "injury_adj_pts")
TIER2_PAR = ("active_par_diff", "injury_adj_pts", "roster_par_net_diff", "lineup_med_diff", "lineup_upgrade_diff", "top3_par_diff")
_SNAP_KEYS = ("active_par", "missing_par", "roster_net", "lineup_fast", "lineup_med", "lineup_slow", "lineup_upgrade", "top3_par", "starter_par", "bench_par", "star_out_nl")


@dataclass(frozen=True)
class PlayerImpactV2Config:
    """Strictly PIT upgraded NBA Player Impact & Roster Projection configuration."""

    prior_season_decay: float = 0.70
    prior_max_eff_min: float = 1800.0
    within_season_decay: float = 0.995
    bpm_shrink_min: float = 400.0
    pm_shrink_min: float = 900.0
    onoff_shrink_min: float = 600.0
    bpm_scale: float = 0.72
    bpm_prior: float = -2.6
    replacement_bpm: float = -4.0
    bpm_clip_low: float = -7.5
    bpm_clip_high: float = 12.0
    use_emp_box_weights: bool = True
    use_pace_norm: bool = True
    use_exact_ot_len: bool = True
    w_raw_pm: float = 0.02
    w_rel_pm: float = 0.0
    w_adj_pm: float = 0.24
    w_onoff: float = 0.22
    w_role_mpg: float = 0.055
    w_role_starter: float = 0.35
    w_rapm: float = 0.80
    rapm_lambda: float = 65.0
    rapm_half_life: float = 300.0
    rapm_solve_days: int = 7
    rapm_use_onoff_eq: bool = True
    rapm_onoff_wt: float = 0.25
    use_dnp_curve: bool = True
    use_midgame_exit: bool = True
    fix_trade_mpg: bool = True
    mpg_ewma_weight: float = 0.35
    mpg_ewma_alpha: float = 0.14
    use_return_ramp: bool = True
    early_carry_games: int = 3
    early_carry_decay: float = 0.45
    norm_240_rho: float = 0.0
    injury_dampen: float = 0.85
    share_beta_fast: float = 0.14
    share_beta_med: float = 0.07
    share_beta_slow: float = 0.025
    slow_share_prior_carry: float = 0.65
    oracle_live_injury_diag: bool = False  # DIAGNOSTIC ONLY


class _PS:
    __slots__ = (
        "pid", "tid", "last_s", "eff_min", "eff_box", "eff_pm", "eff_rel_pm", "eff_adj_pm",
        "eff_on_pm", "eff_on_min", "eff_off_pm", "eff_off_min", "prior_mpg", "prior_gp",
        "prior_team", "prior_st_rate", "role_prior_mpg", "ewma_mpg", "s_gp", "s_min",
        "s_starts", "last_seq", "dnp_last", "last_played_min", "prev_missed", "games_back",
    )

    def __init__(self, pid: str, tid: str, s: int) -> None:
        self.pid, self.tid, self.last_s = pid, tid, s
        self.eff_min = self.eff_box = self.eff_pm = self.eff_rel_pm = self.eff_adj_pm = 0.0
        self.eff_on_pm = self.eff_on_min = self.eff_off_pm = self.eff_off_min = 0.0
        self.prior_mpg = self.prior_st_rate = self.role_prior_mpg = self.ewma_mpg = 0.0
        self.prior_gp = self.s_gp = self.s_starts = self.prev_missed = 0
        self.s_min = self.last_played_min = 0.0
        self.prior_team, self.last_seq, self.dnp_last, self.games_back = "", -1, False, 99


def _absence_prob(missed: int, dnp_last: bool, last_min: float, exp_mpg: float, s_gp: int, use_dnp: bool, use_exit: bool) -> float:
    if missed <= 0:
        if use_exit and s_gp >= 5 and exp_mpg >= 20.0 and last_min > 0.0:
            r = last_min / exp_mpg
            return 0.42 if r < 0.35 else (0.16 if r < 0.55 else 0.0)
        return 0.0
    if not use_dnp:
        return 0.45 if missed == 1 else (0.72 if missed == 2 else (0.88 if missed <= 6 else (0.92 if missed <= 28 else 0.95)))
    if dnp_last:
        return 0.47 if missed == 1 else (0.57 if missed == 2 else (0.64 if missed == 3 else (0.72 if missed <= 6 else (0.79 if missed <= 12 else 0.82))))
    return 0.63 if missed == 1 else (0.78 if missed == 2 else (0.85 if missed == 3 else (0.92 if missed <= 6 else (0.96 if missed <= 12 else 0.985))))


def prepare_pbox_cache(games_df: pd.DataFrame, pbox_df: pd.DataFrame, *, use_emp_box: bool) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], float], Dict[str, Any]]:
    ordered = games_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    act_mask = (~pbox_df["did_not_play"].astype(bool)) & (pbox_df["minutes"].astype(float) > 0.0)
    tm_min_sum = pbox_df.loc[act_mask].groupby(["game_id", "team_id"])["minutes"].sum().to_dict()
    box_tot = pbox_df[list(STAT_COLS)].to_numpy(dtype=np.float64) @ (W_BOX_EMP2020 if use_emp_box else W_BOX_V1)
    mins_all, pm_all = pbox_df["minutes"].to_numpy(dtype=np.float64), pbox_df["plus_minus"].to_numpy(dtype=np.float64)
    dnp_all, st_all = pbox_df["did_not_play"].astype(bool).to_numpy(), pbox_df["starter"].astype(bool).to_numpy()
    dates, gids = pbox_df["game_date"].astype(str).tolist(), pbox_df["game_id"].astype(str).tolist()
    tids, pids = pbox_df["team_id"].astype(str).tolist(), pbox_df["player_id"].astype(str).tolist()
    by_date: Dict[str, Dict[Tuple[str, str], List[Tuple[str, float, float, float, bool, bool]]]] = {}
    for i in range(len(dates)):
        by_date.setdefault(dates[i], {}).setdefault((gids[i], tids[i]), []).append(
            (pids[i], float(mins_all[i]), float(box_tot[i]), float(pm_all[i]), bool(dnp_all[i]), bool(st_all[i]))
        )
    return ordered, tm_min_sum, by_date


def _update_share_ewma(sd_map: Dict[str, Dict[str, float]], tid: str, game_shares: Dict[str, float], beta: float) -> None:
    sd = sd_map.get(tid)
    if not sd:
        sd_map[tid] = dict(game_shares)
        return
    one_m = 1.0 - beta
    new_sd = {k: nv for k, v in sd.items() if (nv := one_m * v + beta * game_shares.get(k, 0.0)) > 1e-4}
    for k, v in game_shares.items():
        if k not in sd:
            new_sd[k] = beta * v
    sd_map[tid] = new_sd


def _transfer_team(ps: _PS, tid: str, s: int, team_rosters: Dict[str, set], fix_trade_mpg: bool) -> None:
    if ps.tid != tid:
        if (old := team_rosters.get(ps.tid)) is not None:
            old.discard(ps.pid)
        ps.tid = tid
        team_rosters.setdefault(tid, set()).add(ps.pid)
        if ps.last_s == s and ps.s_gp > 0:
            if fix_trade_mpg:
                ps.role_prior_mpg = ps.s_min / ps.s_gp
            ps.s_gp = ps.s_starts = 0
            ps.s_min = 0.0


def compute_pit_par_v2(ordered: pd.DataFrame, tm_min_sum: Dict[Tuple[str, str], float], by_date: Dict[str, Any], cfg: PlayerImpactV2Config) -> pd.DataFrame:
    """Chronological date-by-date PIT player impact, Bayesian Joint RAPM, and roster-net engine."""
    players: Dict[str, _PS] = {}
    team_rosters: Dict[str, set] = {}
    team_seq: Dict[Tuple[int, str], int] = {}
    team_pace_sum: Dict[Tuple[int, str], float] = {}
    team_pace_cnt: Dict[Tuple[int, str], int] = {}
    team_net_ewma: Dict[str, float] = {}
    share_fast: Dict[str, Dict[str, float]] = {}
    share_med: Dict[str, Dict[str, float]] = {}
    share_slow: Dict[str, Dict[str, float]] = {}
    lg_raw_wsum = lg_min_wsum = 0.0
    cur_season: Optional[int] = None

    use_rapm = cfg.w_rapm > 1e-6
    rapm_pids: List[str] = []
    rapm_map: Dict[str, int] = {}
    rapm_cap = 3200
    A_r = np.zeros((rapm_cap + 1, rapm_cap + 1), dtype=np.float64) if use_rapm else None
    b_r = np.zeros(rapm_cap + 1, dtype=np.float64) if use_rapm else None
    rapm_vals: Dict[str, float] = {}
    last_r_ord = last_r_solve = None

    def _lg_raw36() -> float:
        return (7.5 if cfg.use_emp_box_weights else 13.5) if lg_min_wsum < 500.0 else (lg_raw_wsum / lg_min_wsum)

    def _t_pace(s: int, tid: str) -> float:
        if (c := team_pace_cnt.get((s, tid), 0)) > 0:
            return team_pace_sum[(s, tid)] / c
        return (team_pace_sum[(s - 1, tid)] / pc) if (pc := team_pace_cnt.get((s - 1, tid), 0)) > 0 else 100.0

    def _box_prior(ps: _PS, lg_r36: float) -> float:
        if ps.eff_min <= 1e-6:
            return cfg.bpm_prior
        pm_sh = ps.eff_min / (ps.eff_min + cfg.pm_shrink_min)
        oo = 0.0
        if cfg.w_onoff > 0.0 and ps.eff_on_min > 1.0 and ps.eff_off_min > 1.0:
            hm = (ps.eff_on_min * ps.eff_off_min) / (ps.eff_on_min + ps.eff_off_min)
            oo = 36.0 * (ps.eff_on_pm / ps.eff_on_min - ps.eff_off_pm / ps.eff_off_min) * (hm / (hm + cfg.onoff_shrink_min))
        raw36 = (36.0 / ps.eff_min) * (ps.eff_box + (cfg.w_raw_pm * ps.eff_pm + cfg.w_rel_pm * ps.eff_rel_pm + cfg.w_adj_pm * ps.eff_adj_pm) * pm_sh) + cfg.w_onoff * oo
        sh = ps.eff_min / (ps.eff_min + cfg.bpm_shrink_min)
        bpm = ((raw36 - lg_r36) * cfg.bpm_scale) * sh + cfg.bpm_prior * (1.0 - sh)
        if cfg.w_role_mpg != 0.0 or cfg.w_role_starter != 0.0:
            if ps.s_gp > 0:
                wp = max(0.0, 8.0 - float(ps.s_gp)) * 0.5
                r_mpg = ((ps.s_min + wp * ps.prior_mpg) / (ps.s_gp + wp)) if ps.prior_gp >= 10 else (ps.s_min / ps.s_gp)
                r_st = ((ps.s_starts + wp * ps.prior_st_rate) / (ps.s_gp + wp)) if ps.prior_gp >= 10 else (ps.s_starts / ps.s_gp)
                rc = (ps.s_gp + min(ps.prior_gp, 20)) / (ps.s_gp + min(ps.prior_gp, 20) + 10.0)
            elif ps.prior_gp >= 5:
                r_mpg, r_st, rc = ps.prior_mpg, ps.prior_st_rate, ps.prior_gp / (ps.prior_gp + 10.0)
            else:
                r_mpg, r_st, rc = 18.0, 0.25, 0.0
            bpm += rc * (cfg.w_role_mpg * (r_mpg - 20.0) + cfg.w_role_starter * (r_st - 0.35))
        return float(max(cfg.bpm_clip_low, min(cfg.bpm_clip_high, bpm)))

    def _bpm(ps: _PS, lg_r36: float) -> float:
        b0 = _box_prior(ps, lg_r36)
        if use_rapm and ps.pid in rapm_vals:
            return float(max(cfg.bpm_clip_low, min(cfg.bpm_clip_high, (1.0 - cfg.w_rapm) * b0 + cfg.w_rapm * rapm_vals[ps.pid])))
        return b0

    def _solve_rapm(lg_r36: float) -> None:
        n_tot = len(rapm_pids)
        if n_tot == 0:
            return
        act = [i for i in range(n_tot) if A_r[i, i] > 1e-3]
        if not act:
            return
        m = len(act)
        prior = np.array([_box_prior(players[rapm_pids[i]], lg_r36) for i in act] + [2.6], dtype=np.float64)
        sel = act + [rapm_cap]
        A_sub = A_r[np.ix_(sel, sel)].copy()
        reg = np.full(m + 1, cfg.rapm_lambda, dtype=np.float64)
        reg[m] = 5.0
        A_sub[np.arange(m + 1), np.arange(m + 1)] += reg
        sol = np.clip(np.linalg.solve(A_sub, b_r[sel] + reg * prior)[:m], cfg.bpm_clip_low, cfg.bpm_clip_high)
        for j, i in enumerate(act):
            rapm_vals[rapm_pids[i]] = float(sol[j])

    def _share_net(tid: str, sd_map: Dict[str, Dict[str, float]], lg_r36: float, pace_sc: float) -> Tuple[float, float]:
        sd = sd_map.get(tid)
        if not sd:
            return 0.0, 0.0
        tot_sh = w_bpm = 0.0
        for pid, sh in sd.items():
            if sh > 1e-4:
                ps = players.get(pid)
                w_bpm += sh * (_bpm(ps, lg_r36) if ps is not None else cfg.bpm_prior)
                tot_sh += sh
        return ((w_bpm * (5.0 / tot_sh)) * pace_sc, tot_sh) if tot_sh > 1e-4 else (0.0, 0.0)

    def _snap(s: int, tid: str, lg_r36: float, oracle_pids: Optional[set] = None) -> Dict[str, float]:
        pids = team_rosters.get(tid)
        if not pids:
            return {k: 0.0 for k in _SNAP_KEYS}
        seq, pace_sc = team_seq.get((s, tid), 0), _t_pace(s, tid) / 100.0
        cands = []
        for pid in pids:
            if (ps := players.get(pid)) is None:
                continue
            bpm = _bpm(ps, lg_r36)
            par_pm = max(0.0, bpm - cfg.replacement_bpm) * pace_sc / 48.0
            if ps.last_s == s and ps.s_gp > 0:
                wp = max(0.0, 4.0 - float(ps.s_gp)) * 0.5
                ref_m = ps.role_prior_mpg if (cfg.fix_trade_mpg and ps.role_prior_mpg > 0.0) else (ps.prior_mpg if (ps.prior_gp >= 10 and ps.prior_mpg > 0.0) else 0.0)
                base_m = ((ps.s_min + wp * ref_m) / (ps.s_gp + wp)) if (ref_m > 0.0 and wp > 0.0) else (ps.s_min / ps.s_gp)
                exp_m = ((1.0 - cfg.mpg_ewma_weight) * base_m + cfg.mpg_ewma_weight * ps.ewma_mpg) if (cfg.mpg_ewma_weight > 0.0 and ps.ewma_mpg > 0.0 and ps.s_gp >= 4) else base_m
                if cfg.use_return_ramp and ps.prev_missed >= 3 and ps.games_back == 1:
                    exp_m *= 0.91
                missed = max(0, seq - ps.last_seq)
                p_abs = (0.0 if pid in oracle_pids else 1.0) if oracle_pids is not None else _absence_prob(missed, ps.dnp_last, ps.last_played_min, exp_m, ps.s_gp, cfg.use_dnp_curve, cfg.use_midgame_exit)
                full_par = par_pm * exp_m
                if p_abs > 0.0 and missed <= 28 and ps.s_gp >= 3 and exp_m >= 10.0:
                    rw = 1.0 if missed <= 12 else max(0.25, 1.0 - 0.05 * (missed - 12))
                    miss_p, miss_nl = full_par * p_abs * rw, (full_par ** 1.45) * p_abs * rw
                else:
                    miss_p = miss_nl = 0.0
                cands.append((full_par, full_par * (1.0 - p_abs), miss_p, exp_m, exp_m * (1.0 - p_abs), bpm, miss_nl))
            elif seq < cfg.early_carry_games and ps.prior_team == tid and ps.prior_gp >= 10:
                cw = (1.0 if pid in oracle_pids else 0.0) if oracle_pids is not None else (1.0 if seq == 0 else cfg.early_carry_decay ** seq)
                cands.append((par_pm * ps.prior_mpg * cw, par_pm * ps.prior_mpg * cw, 0.0, ps.prior_mpg, ps.prior_mpg * cw, bpm, 0.0))
        if not cands:
            return {k: 0.0 for k in _SNAP_KEYS}
        cands.sort(key=lambda x: (x[0], x[3]), reverse=True)
        top15 = cands[:15]
        by_act = sorted(top15, key=lambda x: x[1], reverse=True)
        tot_m = sum(c[4] for c in top15)
        if tot_m <= 1e-6:
            r_net = 5.0 * cfg.replacement_bpm * pace_sc
        elif tot_m >= 240.0:
            r_net = sum((c[4] * (240.0 / tot_m) / 48.0) * c[5] for c in top15) * pace_sc
        else:
            def_m = 240.0 - tot_m
            redist = cfg.norm_240_rho * def_m
            r_net = (sum((c[4] * ((tot_m + redist) / tot_m) / 48.0) * c[5] for c in top15) + ((def_m - redist) / 48.0) * cfg.replacement_bpm) * pace_sc
        lf_v, lf_s = _share_net(tid, share_fast, lg_r36, pace_sc)
        lm_v, lm_s = _share_net(tid, share_med, lg_r36, pace_sc)
        ls_v, ls_s = _share_net(tid, share_slow, lg_r36, pace_sc)
        ws = seq / (seq + 2.0)
        l_fast = (ws * lf_v + (1.0 - ws) * r_net) if lf_s > 0.1 else r_net
        l_med = (ws * lm_v + (1.0 - ws) * r_net) if lm_s > 0.1 else r_net
        l_slow = ls_v if ls_s > 0.1 else 0.0
        return {
            "active_par": float(sum(c[1] for c in top15)), "missing_par": float(sum(c[2] for c in top15)),
            "roster_net": r_net, "lineup_fast": l_fast, "lineup_med": l_med, "lineup_slow": l_slow,
            "lineup_upgrade": l_fast - l_slow, "top3_par": float(sum(c[1] for c in by_act[:3])),
            "starter_par": float(sum(c[1] for c in by_act[:5])), "bench_par": float(sum(c[1] for c in by_act[5:12])),
            "star_out_nl": float(sum(c[6] for c in top15)),
        }

    records: List[Dict[str, Any]] = []
    for game_date, grp in ordered.groupby("game_date", sort=True):
        dstr = str(game_date)
        d_ord = int(dstr[:4]) * 365 + int(dstr[5:7]) * 30 + int(dstr[8:10])
        max_s = int(grp["season"].max())
        if cur_season is None:
            cur_season = max_s
        elif max_s > cur_season:
            lg_raw_wsum *= 0.25; lg_min_wsum *= 0.25
            for ps in players.values():
                if ps.last_s == cur_season and ps.s_gp > 0:
                    ps.prior_mpg = ps.role_prior_mpg = ps.s_min / ps.s_gp
                    ps.prior_gp, ps.prior_team, ps.prior_st_rate = ps.s_gp, ps.tid, ps.s_starts / ps.s_gp
                elif ps.last_s < cur_season:
                    ps.prior_gp, ps.role_prior_mpg = int(ps.prior_gp * 0.5), ps.prior_mpg * 0.85
                if ps.eff_min > 0.0:
                    dm = min(ps.eff_min * cfg.prior_season_decay, cfg.prior_max_eff_min)
                    sc = dm / ps.eff_min
                    ps.eff_min = dm
                    ps.eff_box *= sc; ps.eff_pm *= sc; ps.eff_rel_pm *= sc; ps.eff_adj_pm *= sc
                    ps.eff_on_pm *= sc; ps.eff_on_min *= sc; ps.eff_off_pm *= sc; ps.eff_off_min *= sc
                ps.s_gp = ps.s_starts = ps.prev_missed = 0
                ps.s_min = ps.last_played_min = 0.0
                ps.last_seq, ps.dnp_last, ps.games_back = -1, False, 99
            for tid in list(team_net_ewma):
                team_net_ewma[tid] *= 0.60
            share_fast.clear(); share_med.clear()
            for tid, sd in list(share_slow.items()):
                share_slow[tid] = {p: v * cfg.slow_share_prior_carry for p, v in sd.items() if v > 0.05}
            cur_season = max_s

        lg_r36 = _lg_raw36()
        if use_rapm:
            if last_r_ord is not None and d_ord > last_r_ord:
                g_dec = math.exp(-math.log(2.0) * (d_ord - last_r_ord) / cfg.rapm_half_life)
                A_r *= g_dec; b_r *= g_dec
            last_r_ord = d_ord
            if last_r_solve is None or (d_ord - last_r_solve) >= cfg.rapm_solve_days:
                _solve_rapm(lg_r36)
                last_r_solve = d_ord

        day_rows, day_pb = list(grp.itertuples(index=False)), by_date.get(dstr, {})
        for r in day_rows:
            if int(r.season_type) != 2:
                continue
            s, gid, ht, at = int(r.season), str(r.game_id), str(r.home_team), str(r.away_team)
            h_ora = {p for p, m, _, _, d, _ in day_pb.get((gid, ht), []) if (not d and m > 0.0)} if cfg.oracle_live_injury_diag else None
            a_ora = {p for p, m, _, _, d, _ in day_pb.get((gid, at), []) if (not d and m > 0.0)} if cfg.oracle_live_injury_diag else None
            hs, as_ = _snap(s, ht, lg_r36, h_ora), _snap(s, at, lg_r36, a_ora)
            records.append({
                "game_id": gid, "active_par_diff": hs["active_par"] - as_["active_par"],
                "injury_adj_pts": cfg.injury_dampen * (as_["missing_par"] - hs["missing_par"]),
                "roster_par_net_diff": hs["roster_net"] - as_["roster_net"],
                "lineup_med_diff": hs["lineup_med"] - as_["lineup_med"],
                "lineup_upgrade_diff": hs["lineup_upgrade"] - as_["lineup_upgrade"],
                "top3_par_diff": hs["top3_par"] - as_["top3_par"],
                "starter_par_diff": hs["starter_par"] - as_["starter_par"],
                "bench_par_diff": hs["bench_par"] - as_["bench_par"],
                "star_out_nl_diff": as_["star_out_nl"] - hs["star_out_nl"],
            })

        pre_bpm: Dict[str, float] = {}
        for r in day_rows:
            s, gid, ht, at = int(r.season), str(r.game_id), str(r.home_team), str(r.away_team)
            poss = float(np.clip(0.5 * (float(r.home_poss_est) + float(r.away_poss_est)), 60.0, 150.0))
            mh, is_n = float(r.margin_home), bool(r.is_neutral)
            hca_v, h_pit, a_pit = (0.0 if is_n else 2.6), team_net_ewma.get(ht, 0.0), team_net_ewma.get(at, 0.0)
            for tid in (ht, at):
                k = (s, tid)
                team_seq[k] = team_seq.get(k, 0) + 1
                team_pace_sum[k] = team_pace_sum.get(k, 0.0) + poss
                team_pace_cnt[k] = team_pace_cnt.get(k, 0) + 1
            h_rows, a_rows = day_pb.get((gid, ht), []), day_pb.get((gid, at), [])
            t_h_r, t_a_r = max(48.0, tm_min_sum.get((gid, ht), 240.0) / 5.0), max(48.0, tm_min_sum.get((gid, at), 240.0) / 5.0)
            t_h, t_a = (t_h_r, t_a_r) if cfg.use_exact_ot_len else (48.0, 48.0)

            for tid, opp_pit, sign, t_len, p_rows in ((ht, a_pit, 1.0, t_h, h_rows), (at, h_pit, -1.0, t_a, a_rows)):
                team_m, played_bpm_m, played_tot_m = sign * mh, 0.0, 0.0
                played_pids, dnp_pids, act_list, g_shares = set(), set(), [], {}
                for pid, mins, box_tot, pm, is_dnp, is_st in p_rows:
                    if not is_dnp and mins > 0.0:
                        played_pids.add(pid)
                        ps0 = players.get(pid)
                        bp = pre_bpm.setdefault(pid, _bpm(ps0, lg_r36)) if ps0 is not None else cfg.bpm_prior
                        g_shares[pid] = mins / t_len
                        played_bpm_m += g_shares[pid] * bp; played_tot_m += mins
                        act_list.append((pid, mins, box_tot, pm, is_st, bp))
                    elif is_dnp:
                        dnp_pids.add(pid)
                        if (cfg.use_dnp_curve or cfg.fix_trade_mpg) and (psd := players.get(pid)) is not None:
                            if cfg.fix_trade_mpg:
                                _transfer_team(psd, tid, s, team_rosters, True)
                            psd.dnp_last = True
                if g_shares:
                    _update_share_ewma(share_fast, tid, g_shares, cfg.share_beta_fast)
                    _update_share_ewma(share_med, tid, g_shares, cfg.share_beta_med)
                    _update_share_ewma(share_slow, tid, g_shares, cfg.share_beta_slow)
                for pr in team_rosters.get(tid, ()):
                    if pr not in played_pids and pr not in dnp_pids and (psr := players.get(pr)) is not None:
                        psr.dnp_last = False
                pnorm = ((100.0 / poss) * (t_len / 48.0)) if cfg.use_pace_norm else 1.0
                exp_opp, c_seq, dec = sign * hca_v - opp_pit * (poss / 100.0), team_seq[(s, tid)], cfg.within_season_decay
                for pid, mins, box_tot, pm, is_st, bp in act_list:
                    ps = players.get(pid)
                    if ps is None:
                        ps = _PS(pid, tid, s); players[pid] = ps; team_rosters.setdefault(tid, set()).add(pid)
                    else:
                        _transfer_team(ps, tid, s, team_rosters, cfg.fix_trade_mpg)
                        if ps.last_s == s and ps.s_gp > 0:
                            mg = max(0, (c_seq - 1) - ps.last_seq)
                            ps.prev_missed, ps.games_back = (mg, 1) if mg >= 2 else (ps.prev_missed, min(99, ps.games_back + 1))
                        ps.last_s = s
                    tm_exp = (played_bpm_m - (mins / t_len) * bp) * (4.0 * t_len / max(1.0, played_tot_m - mins)) * (poss / 100.0)
                    adj_pm = pm - (mins / t_len) * (exp_opp + 0.50 * tm_exp)
                    ps.eff_min = ps.eff_min * dec + mins; ps.eff_box = ps.eff_box * dec + box_tot * pnorm
                    ps.eff_pm = ps.eff_pm * dec + pm * pnorm; ps.eff_rel_pm = ps.eff_rel_pm * dec + (pm - team_m * (mins / t_len)) * pnorm
                    ps.eff_adj_pm = ps.eff_adj_pm * dec + adj_pm * pnorm; ps.eff_on_pm = ps.eff_on_pm * dec + pm * pnorm
                    ps.eff_on_min = ps.eff_on_min * dec + mins
                    if (off_m := max(0.0, t_len - mins)) > 0.0:
                        ps.eff_off_pm = ps.eff_off_pm * dec + (team_m - pm) * pnorm; ps.eff_off_min = ps.eff_off_min * dec + off_m
                    ps.s_gp += 1; ps.s_min += mins; ps.s_starts += 1 if is_st else 0
                    ps.last_played_min, ps.last_seq, ps.dnp_last = mins, c_seq, False
                    ps.ewma_mpg = mins if ps.ewma_mpg <= 0.0 else ((1.0 - cfg.mpg_ewma_alpha) * ps.ewma_mpg + cfg.mpg_ewma_alpha * mins)
                    lg_raw_wsum += 36.0 * (box_tot * pnorm); lg_min_wsum += mins

            if use_rapm:
                eff_m = mh if abs(mh) <= 28.0 else math.copysign(28.0 + 6.0 * math.tanh((abs(mh) - 28.0) / 12.0), mh)
                wt_r, y_r, nz_i, nz_v = poss / 100.0, 100.0 * eff_m / poss, [], []
                for p_rows, sign, t_len in ((h_rows, 1.0, t_h_r), (a_rows, -1.0, t_a_r)):
                    for pid, mins, _, _, is_dnp, _ in p_rows:
                        if not is_dnp and mins > 0.0:
                            if (ip := rapm_map.get(pid)) is None:
                                ip = len(rapm_pids); rapm_pids.append(pid); rapm_map[pid] = ip
                            nz_i.append(ip); nz_v.append(sign * (mins / t_len))
                if not is_n:
                    nz_i.append(rapm_cap); nz_v.append(1.0)
                if nz_i:
                    ia, va = np.array(nz_i, dtype=np.int64), np.array(nz_v, dtype=np.float64)
                    A_r[np.ix_(ia, ia)] += wt_r * np.outer(va, va); b_r[ia] += wt_r * y_r * va
                if cfg.rapm_use_onoff_eq:
                    for p_rows, tm_s, t_len in ((h_rows, mh, t_h_r), (a_rows, -mh, t_a_r)):
                        act_tm = [(rapm_map[p], m, pm) for p, m, _, pm, d, _ in p_rows if (not d and m > 4.0 and (t_len - m) > 4.0 and p in rapm_map)]
                        if len(act_tm) < 5:
                            continue
                        tot_tm = sum(x[1] for x in act_tm)
                        for ip, mins, pm in act_tm:
                            off_m = t_len - mins
                            oo_y = float(np.clip((100.0 / poss) * t_len * (pm / mins - (tm_s - pm) / off_m), -40.0, 40.0))
                            w_oo, den = cfg.rapm_onoff_wt * (mins * off_m / (t_len * t_len)) * wt_r, max(1.0, tot_tm - mins)
                            io_a = np.array([ip] + [jp for jp, _, _ in act_tm if jp != ip], dtype=np.int64)
                            vo_a = np.array([1.0] + [-jm / den for jp, jm, _ in act_tm if jp != ip], dtype=np.float64)
                            A_r[np.ix_(io_a, io_a)] += w_oo * np.outer(vo_a, vo_a); b_r[io_a] += w_oo * oo_y * vo_a

            net_h = 100.0 * mh / poss
            team_net_ewma[ht] = 0.90 * h_pit + 0.10 * np.clip(net_h - hca_v + a_pit, -25.0, 25.0)
            team_net_ewma[at] = 0.90 * a_pit + 0.10 * np.clip(-net_h + hca_v + h_pit, -25.0, 25.0)
    return pd.DataFrame(records)


def run_zero_leakage_test(games_df: pd.DataFrame, pbox_df: pd.DataFrame, cfg: PlayerImpactV2Config, cutoff: str = "2025-01-15") -> Dict[str, Any]:
    g_sub = games_df[games_df["season"].isin([2024, 2025])].copy().reset_index(drop=True)
    p_sub = pbox_df[pbox_df["season"].isin([2024, 2025])].copy().reset_index(drop=True)
    g_mut, p_mut = g_sub.copy(), p_sub.copy()
    mg, mp = g_mut["game_date"].astype(str) >= cutoff, p_mut["game_date"].astype(str) >= cutoff
    orig_h = g_mut.loc[mg, "home_score"].copy()
    g_mut.loc[mg, "home_score"], g_mut.loc[mg, "away_score"] = g_mut.loc[mg, "away_score"] + 37, np.maximum(40, orig_h - 29)
    g_mut.loc[mg, "margin_home"] = g_mut.loc[mg, "home_score"] - g_mut.loc[mg, "away_score"]
    g_mut.loc[mg, "home_win"] = (g_mut.loc[mg, "margin_home"] > 0).astype(np.int8)
    p_mut.loc[mp, "pts"] += 25.0
    p_mut.loc[mp, "plus_minus"] = -p_mut.loc[mp, "plus_minus"] + 15.0
    p_mut.loc[mp, "did_not_play"] = ~p_mut.loc[mp, "did_not_play"].astype(bool)
    p_mut.loc[mp, "minutes"] = np.where(p_mut.loc[mp, "did_not_play"], 0.0, 36.0)
    r1 = compute_pit_par_v2(*prepare_pbox_cache(g_sub, p_sub, use_emp_box=cfg.use_emp_box_weights), cfg).merge(g_sub[["game_id", "game_date"]], on="game_id")
    r2 = compute_pit_par_v2(*prepare_pbox_cache(g_mut, p_mut, use_emp_box=cfg.use_emp_box_weights), cfg).merge(g_sub[["game_id", "game_date"]], on="game_id")
    pre, post = r1["game_date"].astype(str) <= cutoff, r1["game_date"].astype(str) > cutoff
    max_diff = max(float(np.max(np.abs(r1.loc[pre, c].to_numpy() - r2.loc[pre, c].to_numpy()))) for c in r1.columns if c not in ("game_id", "game_date"))
    post_chg = bool(np.max(np.abs(r1.loc[post, "roster_par_net_diff"].to_numpy() - r2.loc[post, "roster_par_net_diff"].to_numpy())) > 1e-3)
    assert max_diff == 0.0 and post_chg, f"Zero-leakage failed: max_diff={max_diff}, post_chg={post_chg}"
    return {"passed": True, "cutoff_date": cutoff, "n_pre_games_checked": int(pre.sum()), "max_abs_diff_pre_cutoff": max_diff, "post_cutoff_mutated_verified": post_chg}


def _slice_train(df: pd.DataFrame, target_yr: int, wm: str) -> pd.DataFrame:
    starts = {"all_history": 2016, "exp_season_decay": 2016, "all_2015": 2015, "v1_2018": 2018, "last_4_seasons": target_yr - 4, "last_3_seasons": target_yr - 3}
    if wm not in starts:
        raise ValueError(wm)
    return df[(df["season"] >= starts[wm]) & (df["season"] < target_yr)]


def _fit_eval_split(
    tr: pd.DataFrame, va: pd.DataFrame, feat_cols: Sequence[str], *,
    target_season: int, window_mode: str = "all_history", season_decay: float = 1.0,
    recent_hca_cal_yrs: Optional[int] = None, alpha: float = 1000.0,
    link: LinkType = "t20", family: str = "margin_ridge",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    X_tr_raw, X_va_raw = tr[list(feat_cols)].to_numpy(dtype=np.float64), va[list(feat_cols)].to_numpy(dtype=np.float64)
    stds = np.maximum(X_tr_raw.std(axis=0), 1e-6)
    X_tr, X_va = X_tr_raw / stds, X_va_raw / stds
    ih_tr, ih_va = tr["is_home"].to_numpy(dtype=np.float64), va["is_home"].to_numpy(dtype=np.float64)
    y_tr, m_tr = tr["home_win"].to_numpy(dtype=np.float64), tr["margin_home"].to_numpy(dtype=np.float64)
    sw = (season_decay ** ((target_season - 1) - tr["season"].to_numpy(dtype=np.float64))) if window_mode == "exp_season_decay" else np.ones(len(tr))
    sw = sw * (len(tr) / np.sum(sw))
    if family == "margin_ridge":
        X_aug = np.column_stack([X_tr, ih_tr])
        pen = np.eye(X_aug.shape[1], dtype=np.float64) * float(alpha)
        pen[-1, -1] = 1e-4
        beta = np.linalg.solve((X_aug * sw[:, None]).T @ X_aug + pen, (X_aug * sw[:, None]).T @ m_tr)
        w_m, b_m = beta[:-1], float(beta[-1])
        if recent_hca_cal_yrs is not None:
            rm = tr["season"].to_numpy() >= (target_season - recent_hca_cal_yrs)
            raw_nh, ih_r, m_r, y_r = X_tr[rm] @ w_m, ih_tr[rm], m_tr[rm], y_tr[rm]
            if np.sum(ih_r) > 10:
                b_m = float(np.sum(ih_r * (m_r - raw_nh)) / np.sum(ih_r * ih_r))
            sp_c = raw_nh + b_m * ih_r
            s_opt = _fit_scalar_link_scale(sp_c, y_r, link, float(np.std(m_r - sp_c)))
        else:
            sp_tr = X_tr @ w_m + b_m * ih_tr
            if window_mode == "exp_season_decay":
                def _wnll(p: np.ndarray) -> float:
                    pv = np.clip(_vec_link_cdf(sp_tr / max(2.0, float(p[0])), link), 1e-7, 1.0 - 1e-7)
                    return float(-np.average(y_tr * np.log(pv) + (1.0 - y_tr) * np.log(1.0 - pv), weights=sw))
                s_opt = max(2.0, float(minimize(_wnll, np.array([float(np.std(m_tr - sp_tr))]), method="Nelder-Mead").x[0]))
            else:
                s_opt = _fit_scalar_link_scale(sp_tr, y_tr, link, float(np.std(m_tr - sp_tr)))
        sp_va, w_z, b_z = X_va @ w_m + b_m * ih_va, w_m / s_opt, b_m / s_opt
        p_va, sigma_m = _vec_link_cdf(X_va @ w_z + b_z * ih_va, link), float(np.std(m_tr - (X_tr @ w_m + b_m * ih_tr)))
    else:
        n_f = float(len(y_tr))
        def _gl(th: np.ndarray) -> float:
            p = np.clip(_vec_link_cdf(X_tr @ th[:-1] + th[-1] * ih_tr, link), 1e-7, 1.0 - 1e-7)
            return float(-np.average(y_tr * np.log(p) + (1.0 - y_tr) * np.log(1.0 - p), weights=sw) + 0.5 * (float(alpha) / n_f) * float(np.dot(th[:-1], th[:-1])))
        res = minimize(_gl, np.zeros(X_tr.shape[1] + 1), method="BFGS")
        w_z, b_z = res.x[:-1].copy(), float(res.x[-1])
        w_m, b_m, sigma_m = w_z * 13.8, b_z * 13.8, 13.8
        sp_va, p_va = X_va @ w_m + b_m * ih_va, _vec_link_cdf(X_va @ w_z + b_z * ih_va, link)
    return p_va, sp_va, {"w_z": w_z, "b_z": b_z, "w_m": w_m, "b_m": b_m, "stds": stds, "sigma_margin": sigma_m}


def eval_rolling_oot_cv(df: pd.DataFrame, feat_cols: Sequence[str], *, window_mode: str = "all_history", season_decay: float = 1.0, recent_hca_cal_yrs: Optional[int] = None, alpha: float = 1000.0, link: LinkType = "t20", family: str = "margin_ridge") -> Dict[str, Any]:
    ya, pa, ma, sa, em, per_yr = [], [], [], [], [], {}
    for yr in (2021, 2022, 2023, 2024, 2025):
        tr, va = _slice_train(df, yr, window_mode), df[df["season"] == yr]
        p_va, sp_va, _ = _fit_eval_split(tr, va, feat_cols, target_season=yr, window_mode=window_mode, season_decay=season_decay, recent_hca_cal_yrs=recent_hca_cal_yrs, alpha=alpha, link=link, family=family)
        y_va, m_va = va["home_win"].to_numpy(dtype=np.float64), va["margin_home"].to_numpy(dtype=np.float64)
        per_yr[str(yr)] = compute_classification_metrics(y_va, p_va)["log_loss"]
        ya.append(y_va); pa.append(p_va); ma.append(m_va); sa.append(sp_va)
        em.append(np.minimum(va["home_gp"].to_numpy(), va["away_gp"].to_numpy()) <= 20)
    ya_c, pa_c, ma_c, sa_c, em_c = map(np.concatenate, (ya, pa, ma, sa, em))
    p_m = compute_classification_metrics(ya_c, pa_c, margin_true=ma_c, spread_pred=sa_c)
    e_m = compute_classification_metrics(ya_c[em_c], pa_c[em_c], margin_true=ma_c[em_c], spread_pred=sa_c[em_c])
    return {"n_games": int(p_m["n_games"]), "log_loss": p_m["log_loss"], "brier": p_m["brier"], "accuracy_pct": p_m["accuracy_pct"], "ece": p_m["ece"], "margin_mae": p_m["margin_mae"], "margin_rmse": p_m["margin_rmse"], "early_gp20_n": int(e_m["n_games"]), "early_gp20_log_loss": e_m["log_loss"], "early_gp20_brier": e_m["brier"], "early_gp20_acc_pct": e_m["accuracy_pct"], "per_season_log_loss": per_yr}


def eval_vegas_benchmark(df_all: pd.DataFrame, seasons: Sequence[int]) -> Dict[str, Any]:
    ya, pa, ma, sa, em, per_yr = [], [], [], [], [], {}
    for yr in seasons:
        tr = df_all[(df_all["season"] >= 2019) & (df_all["season"] < yr) & df_all["home_team_spread"].notna()]
        va = df_all[(df_all["season"] == yr) & df_all["home_team_spread"].notna()]
        s_v = _fit_scalar_link_scale(tr["home_team_spread"].to_numpy(dtype=np.float64), tr["home_win"].to_numpy(dtype=np.float64), "probit", 13.0)
        sp_v, y_v, m_v = va["home_team_spread"].to_numpy(dtype=np.float64), va["home_win"].to_numpy(dtype=np.float64), va["margin_home"].to_numpy(dtype=np.float64)
        p_v = _vec_link_cdf(sp_v / s_v, "probit")
        per_yr[str(yr)] = compute_classification_metrics(y_v, p_v)["log_loss"]
        ya.append(y_v); pa.append(p_v); ma.append(m_v); sa.append(sp_v)
        em.append(np.minimum(va["home_gp"].to_numpy(), va["away_gp"].to_numpy()) <= 20)
    ya_c, pa_c, ma_c, sa_c, em_c = map(np.concatenate, (ya, pa, ma, sa, em))
    met = compute_classification_metrics(ya_c, pa_c, margin_true=ma_c, spread_pred=sa_c)
    if int(np.sum(em_c)) > 0:
        emet = compute_classification_metrics(ya_c[em_c], pa_c[em_c])
        met["early_gp20_n"], met["early_gp20_log_loss"] = int(emet["n_games"]), emet["log_loss"]
    met["per_season_log_loss"] = per_yr
    return met


def build_pure_json_candidate(
    tr_df: pd.DataFrame, verify_df: pd.DataFrame, feat_cols: Sequence[str], *,
    target_season: int, window_mode: str, season_decay: float,
    recent_hca_cal_yrs: Optional[int], alpha: float, link: LinkType,
) -> Tuple[ModelArtifact, Dict[str, Any]]:
    p_vec, _, meta = _fit_eval_split(tr_df, verify_df, feat_cols, target_season=target_season, window_mode=window_mode, season_decay=season_decay, recent_hca_cal_yrs=recent_hca_cal_yrs, alpha=alpha, link=link)
    fl = list(feat_cols)
    art = ModelArtifact(
        kind="nba_regseason_v1", version="2.0.0-par-hc", trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=sorted(int(s) for s in tr_df["season"].unique()), val_seasons=[2025], holdout_seasons=[2026],
        link=link, sigma_margin=round(float(meta["sigma_margin"]), 4),
        linear=LinearBlock(features=fl, coef=[round(float(x), 8) for x in meta["w_z"]], mean=[0.0] * len(fl), std=[round(float(x), 8) for x in meta["stds"]], intercept=round(float(meta["b_z"]), 8)),
        margin_linear=LinearBlock(features=fl, coef=[round(float(x), 8) for x in meta["w_m"]], mean=[0.0] * len(fl), std=[round(float(x), 8) for x in meta["stds"]], intercept=round(float(meta["b_m"]), 8)),
        calibration={"home": CalibrationBlock(temp=1.0, intercept=0.0), "neutral": CalibrationBlock(temp=1.0, intercept=0.0)},
        metrics={}, sha256=None,
    )
    art.sha256 = compute_artifact_sha256(art)
    art = ModelArtifact.model_validate(art.model_dump())
    p_json, _ = score_dataframe_pure_json(art, verify_df, fl)
    max_parity = float(np.max(np.abs(p_json - p_vec)))
    max_sym = max(
        abs((predict_proba_pure_json(art, {c: float(verify_df.iloc[i][c]) for c in fl}, neutral=True)
             + predict_proba_pure_json(art, {c: (-float(verify_df.iloc[i][c]) if c != "altitude_shock" else 0.0) for c in fl}, neutral=True)) - 1.0)
        for i in range(min(60, len(verify_df)))
    )
    if max_sym > 1e-12 or max_parity > 1e-6:
        raise AssertionError(f"Pure-JSON integrity failed: sym={max_sym}, parity={max_parity}")
    return art, {"max_neutral_symmetry_err": max_sym, "max_pure_json_parity_err": max_parity, "sha256": art.sha256}


def _merge_par(base_df: pd.DataFrame, par_df: pd.DataFrame) -> pd.DataFrame:
    return base_df.drop(columns=[c for c in par_df.columns if c in base_df.columns and c != "game_id"]).merge(par_df, on="game_id", how="left").fillna(0.0)


def main() -> int:
    t0 = time.perf_counter()
    games, pbox, spreads = pd.read_parquet(GAMES_PATH), pd.read_parquet(PBOX_PATH), pd.read_parquet(SPREADS_PATH)
    base_all = build_regseason_pit_features(games, pbox).merge(spreads[["game_id", "home_team_spread"]], on="game_id", how="left")
    base_dev = base_all[base_all["season"] <= 2025].copy().reset_index(drop=True)
    g_dev, p_dev = games[games["season"] <= 2025].copy().reset_index(drop=True), pbox[pbox["season"] <= 2025].copy().reset_index(drop=True)
    ord_v1, tm_v1, bd_v1 = prepare_pbox_cache(g_dev, p_dev, use_emp_box=False)
    ord_emp, tm_emp, bd_emp = prepare_pbox_cache(g_dev, p_dev, use_emp_box=True)

    win_cfg = PlayerImpactV2Config()
    zl_report = run_zero_leakage_test(g_dev, p_dev, win_cfg, cutoff="2025-01-15")
    print(f"[integrity] Zero-leakage PASSED: {zl_report}")

    v1_cv = eval_rolling_oot_cv(base_dev, REGSEASON_MODEL_FEATURES, window_mode="all_history", alpha=1000.0, link="t20")
    v1_ll = v1_cv["log_loss"]
    sub_cv = base_dev[base_dev["season"].isin([2021, 2022, 2023, 2024, 2025])]
    elo_cv = compute_classification_metrics(sub_cv["home_win"], sub_cv["elo_prob_home"])
    net_cv = compute_classification_metrics(sub_cv["home_win"], sub_cv["net_rtg_prob_home"])
    vegas_cv = eval_vegas_benchmark(base_dev, (2021, 2022, 2023, 2024, 2025))

    cfg_v1_eq = PlayerImpactV2Config(
        prior_season_decay=0.45, prior_max_eff_min=1100.0, within_season_decay=0.992,
        bpm_shrink_min=240.0, pm_shrink_min=720.0, bpm_prior=-1.5, replacement_bpm=-2.0,
        use_emp_box_weights=False, use_pace_norm=False, use_exact_ot_len=False,
        w_raw_pm=0.091, w_rel_pm=0.049, w_adj_pm=0.0, w_onoff=0.0, w_role_mpg=0.0,
        w_role_starter=0.0, w_rapm=0.0, use_dnp_curve=False, use_midgame_exit=False,
        fix_trade_mpg=False, mpg_ewma_weight=0.0, use_return_ramp=False,
        early_carry_games=5, early_carry_decay=0.80, norm_240_rho=0.50,
    )
    full_t2 = NON_PAR_BASE + TIER2_PAR
    ladder_specs = [
        ("S0_no_par", "V1 base without PAR features", None, NON_PAR_BASE, "all_history", 1.0, None, 1000.0, "t20"),
        ("S1_v1_baseline", "Exact v1 ml/player_impact.py (2 PAR feats)", None, REGSEASON_MODEL_FEATURES, "all_history", 1.0, None, 1000.0, "t20"),
        ("S2_decay_pace_ot", "+ multi-season decay (0.70/1800/0.995) + pace & OT norm", replace(cfg_v1_eq, prior_season_decay=0.70, prior_max_eff_min=1800.0, within_season_decay=0.995, use_pace_norm=True, use_exact_ot_len=True), NON_PAR_BASE + TIER1_PAR, "all_history", 1.0, None, 1000.0, "t20"),
        ("S3_onoff_adjpm", "+ true harmonic on-off (0.22) + opp/tm-adj PM (0.24)", replace(cfg_v1_eq, prior_season_decay=0.70, prior_max_eff_min=1800.0, within_season_decay=0.995, use_pace_norm=True, use_exact_ot_len=True, w_raw_pm=0.02, w_rel_pm=0.0, w_adj_pm=0.24, w_onoff=0.22), NON_PAR_BASE + TIER1_PAR, "all_history", 1.0, None, 1000.0, "t20"),
        ("S4_emp_box_role", "+ empirical 2015-20 box weights + coaches role prior", replace(cfg_v1_eq, prior_season_decay=0.70, prior_max_eff_min=1800.0, within_season_decay=0.995, use_pace_norm=True, use_exact_ot_len=True, use_emp_box_weights=True, w_raw_pm=0.02, w_rel_pm=0.0, w_adj_pm=0.24, w_onoff=0.22, w_role_mpg=0.055, w_role_starter=0.35), NON_PAR_BASE + TIER1_PAR, "all_history", 1.0, None, 1000.0, "t20"),
        ("S5_joint_rapm", "+ Bayesian Joint Game+OnOff multi-year RAPM (hl=300, lam=65)", replace(win_cfg, use_dnp_curve=False, use_midgame_exit=False, fix_trade_mpg=False, mpg_ewma_weight=0.0, use_return_ramp=False, replacement_bpm=-2.0, bpm_prior=-1.5, bpm_shrink_min=240.0, pm_shrink_min=720.0), NON_PAR_BASE + TIER1_PAR, "all_history", 1.0, None, 1000.0, "t20"),
        ("S6_tier1_dropin", "+ DNP curve, midgame exit, trade fix, EWMA mpg, rep=-4.0 (2f)", win_cfg, NON_PAR_BASE + TIER1_PAR, "all_history", 1.0, None, 1000.0, "t20"),
        ("S7_roster_240", "+ roster_par_net_diff (240-min unclamped team rating)", win_cfg, NON_PAR_BASE + ("active_par_diff", "injury_adj_pts", "roster_par_net_diff"), "all_history", 1.0, None, 1000.0, "t20"),
        ("S8_lineup_ewma", "+ lineup_med_diff + lineup_upgrade_diff (5.0-sum EWMA shares)", win_cfg, NON_PAR_BASE + ("active_par_diff", "injury_adj_pts", "roster_par_net_diff", "lineup_med_diff", "lineup_upgrade_diff"), "all_history", 1.0, None, 1000.0, "t20"),
        ("S9_tier2_6par_v1eval", "+ top3_par_diff (locked 6 PAR feats, v1 eval a=1000 t20)", win_cfg, full_t2, "all_history", 1.0, None, 1000.0, "t20"),
        ("S10_tier2_locked_win", "Locked 6 PAR + exp_decay(0.85) + rec4yr HCA/sigma (a=250 logit)", win_cfg, full_t2, "exp_season_decay", 0.85, 4, 250.0, "logit"),
    ]

    merged_win_dev = _merge_par(base_dev, compute_pit_par_v2(ord_emp, tm_emp, bd_emp, win_cfg))
    ablation_ladder: List[Dict[str, Any]] = []
    print("\n=== 2021-2025 Rolling OOT CV Ablation Ladder (n=6,002) ===")
    for sid, desc, cfg_s, flist, wm, dec, rhca, alp, lnk in ladder_specs:
        df_u = base_dev if cfg_s is None else (merged_win_dev if cfg_s == win_cfg else _merge_par(base_dev, compute_pit_par_v2(*((ord_emp, tm_emp, bd_emp) if cfg_s.use_emp_box_weights else (ord_v1, tm_v1, bd_v1)), cfg_s)))
        met = eval_rolling_oot_cv(df_u, flist, window_mode=wm, season_decay=dec, recent_hca_cal_yrs=rhca, alpha=alp, link=lnk)
        dll = round(met["log_loss"] - v1_ll, 6)
        ablation_ladder.append({"step": sid, "description": desc, "delta_ll_vs_v1": dll, **met})
        print(f"  {sid:22s}: LL={met['log_loss']:.5f} ({dll:+.5f}) Brier={met['brier']:.5f} Acc={met['accuracy_pct']:5.2f}% RMSE={met['margin_rmse']:.4f} early={met['early_gp20_log_loss']:.5f}")

    rejected_checks = [
        {"candidate": rn, "log_loss": rm["log_loss"], "delta_ll_vs_v1": round(rm["log_loss"] - v1_ll, 6), "margin_rmse": rm["margin_rmse"]}
        for rn, rf, ra, rl, rfm in [
            ("add_starter_bench_split", full_t2 + ("starter_par_diff", "bench_par_diff"), 250.0, "logit", "margin_ridge"),
            ("add_star_out_nl", full_t2 + ("star_out_nl_diff",), 250.0, "logit", "margin_ridge"),
            ("direct_glm_logit_a300", full_t2, 300.0, "logit", "direct_glm"),
        ]
        for rm in [eval_rolling_oot_cv(merged_win_dev, rf, window_mode="all_history", alpha=ra, link=rl, family=rfm)]
    ]

    window_specs = [
        ("all_history_2016_plus", "all_history", 1.00, None), ("all_history_2015_plus", "all_2015", 1.00, None),
        ("v1_window_2018_plus", "v1_2018", 1.00, None), ("last_4_seasons", "last_4_seasons", 1.00, None),
        ("last_3_seasons", "last_3_seasons", 1.00, None), ("exp_season_decay_0.85", "exp_season_decay", 0.85, None),
        ("exp_season_decay_0.70", "exp_season_decay", 0.70, None), ("exp_season_decay_0.55", "exp_season_decay", 0.55, None),
        ("all_hist_recent_4yr_hca_sig", "all_history", 1.00, 4), ("exp_0.85_recent_4yr_hca_sig", "exp_season_decay", 0.85, 4),
        ("exp_0.70_recent_4yr_hca_sig", "exp_season_decay", 0.70, 4), ("exp_0.85_recent_3yr_hca_sig", "exp_season_decay", 0.85, 3),
    ]
    window_table_v2, window_table_v1_ctrl = [], []
    print("\n=== Board #20 Training Window & Season-Age Decay Table (2021-2025 CV, Tier-2 6-PAR, a=250 logit) ===")
    for wn, wm, dec, rhca in window_specs:
        m2 = eval_rolling_oot_cv(merged_win_dev, full_t2, window_mode=wm, season_decay=dec, recent_hca_cal_yrs=rhca, alpha=250.0, link="logit")
        m1 = eval_rolling_oot_cv(base_dev, REGSEASON_MODEL_FEATURES, window_mode=wm, season_decay=dec, recent_hca_cal_yrs=rhca, alpha=1000.0, link="t20")
        window_table_v2.append({"window": wn, "delta_ll_vs_v1": round(m2["log_loss"] - v1_ll, 6), **m2})
        window_table_v1_ctrl.append({"window": wn, "log_loss": m1["log_loss"], "margin_rmse": m1["margin_rmse"]})
        print(f"  {wn:30s}: LL={m2['log_loss']:.5f} ({m2['log_loss']-v1_ll:+.5f}) RMSE={m2['margin_rmse']:.4f} early={m2['early_gp20_log_loss']:.5f} | v1_ctrl={m1['log_loss']:.5f}")

    # ONE-SHOT LOCKED FINAL EVALUATION (Val 2025, Frozen 2026 Holdout, Unseen 2027 OOS)
    print("\n=== ONE-SHOT LOCKED FINAL EVALUATION (Val 2025, Frozen 2026 Holdout, Unseen 2027 OOS) ===")
    ord_all, tm_all, bd_all = prepare_pbox_cache(games, pbox, use_emp_box=True)
    merged_all_pit = _merge_par(base_all, compute_pit_par_v2(ord_all, tm_all, bd_all, win_cfg))
    merged_all_ora = _merge_par(base_all, compute_pit_par_v2(ord_all, tm_all, bd_all, replace(win_cfg, oracle_live_injury_diag=True)))
    v1_art = ModelArtifact.model_validate(json.loads(V1_MODEL_PATH.read_text(encoding="utf-8")))

    def _eval_one_shot(target_yr: int, train_max_yr: int) -> Dict[str, Any]:
        va = merged_all_pit[merged_all_pit["season"] == target_yr].reset_index(drop=True)
        va_v1 = base_all[base_all["season"] == target_yr].reset_index(drop=True)
        va_ora = merged_all_ora[merged_all_ora["season"] == target_yr].reset_index(drop=True)
        y_va, m_va = va["home_win"].to_numpy(dtype=np.float64), va["margin_home"].to_numpy(dtype=np.float64)
        em = np.minimum(va["home_gp"].to_numpy(), va["away_gp"].to_numpy()) <= 20
        p_v1f, sp_v1f = score_dataframe_pure_json(v1_art, va_v1, v1_art.linear.features)
        v1f = compute_classification_metrics(y_va, p_v1f, margin_true=m_va, spread_pred=sp_v1f)
        if int(em.sum()) > 0:
            v1f["early_gp20_log_loss"], v1f["early_gp20_n"] = compute_classification_metrics(y_va[em], p_v1f[em])["log_loss"], int(em.sum())

        def _rm(src: pd.DataFrame, vdf: pd.DataFrame, fl: Sequence[str], wm: str, dec: float, rhca: Optional[int], alp: float, lnk: LinkType) -> Dict[str, Any]:
            p_m, sp_m, _ = _fit_eval_split(_slice_train(src, train_max_yr + 1, wm), vdf, fl, target_season=train_max_yr + 1, window_mode=wm, season_decay=dec, recent_hca_cal_yrs=rhca, alpha=alp, link=lnk)
            met = compute_classification_metrics(y_va, p_m, margin_true=m_va, spread_pred=sp_m, bench_log_loss=v1f["log_loss"])
            if int(em.sum()) > 0:
                em_m = compute_classification_metrics(y_va[em], p_m[em])
                met["early_gp20_n"], met["early_gp20_log_loss"], met["early_gp20_acc_pct"] = int(em_m["n_games"]), em_m["log_loss"], em_m["accuracy_pct"]
            return met

        return {
            "frozen_v1_artifact": v1f,
            "v1_retrained_ridge_t20": _rm(base_all, va_v1, REGSEASON_MODEL_FEATURES, "all_history", 1.0, None, 1000.0, "t20"),
            "tier1_dropin_2par_v1eval": _rm(merged_all_pit, va, NON_PAR_BASE + TIER1_PAR, "all_history", 1.0, None, 1000.0, "t20"),
            "tier2_6par_v1eval": _rm(merged_all_pit, va, full_t2, "all_history", 1.0, None, 1000.0, "t20"),
            "tier2_6par_locked_winner": _rm(merged_all_pit, va, full_t2, "exp_season_decay", 0.85, 4, 250.0, "logit"),
            "tier2_6par_exp085_only": _rm(merged_all_pit, va, full_t2, "exp_season_decay", 0.85, None, 250.0, "logit"),
            "live_injury_ceiling_diagnostic": _rm(merged_all_ora, va_ora, full_t2, "exp_season_decay", 0.85, 4, 250.0, "logit"),
            "elo_baseline": compute_classification_metrics(y_va, va["elo_prob_home"]),
            "net_rtg_baseline": compute_classification_metrics(y_va, va["net_rtg_prob_home"]),
            "vegas_closing_benchmark": eval_vegas_benchmark(base_all, (target_yr,)),
        }

    final_splits = {"val_2025_tr_le_2024": _eval_one_shot(2025, 2024), "holdout_2026_apples_to_apples_tr_le_2024": _eval_one_shot(2026, 2024), "holdout_2026_expanding_tr_le_2025": _eval_one_shot(2026, 2025), "forward_2027_oos_tr_le_2026": _eval_one_shot(2027, 2026)}
    for sname, sdict in final_splits.items():
        print(f"\n--- {sname} ---")
        for k in ("frozen_v1_artifact", "tier1_dropin_2par_v1eval", "tier2_6par_v1eval", "tier2_6par_locked_winner", "live_injury_ceiling_diagnostic", "vegas_closing_benchmark"):
            m = sdict[k]
            dll = f" (dLL_vs_v1={m['delta_ll_vs_bench']:+.4f})" if "delta_ll_vs_bench" in m else ""
            ear = f" | gp<=20={m['early_gp20_log_loss']:.4f}" if "early_gp20_log_loss" in m else ""
            print(f"  {k:32s}: LL={m['log_loss']:.4f} Brier={m['brier']:.4f} Acc={m['accuracy_pct']:5.2f}%{dll}{ear}")

    ora_cv = eval_rolling_oot_cv(merged_all_ora[merged_all_ora["season"] <= 2025], full_t2, window_mode="exp_season_decay", season_decay=0.85, recent_hca_cal_yrs=4, alpha=250.0, link="logit")
    pit_cv_win = ablation_ladder[-1]
    print(f"\n[diagnostic] 2021-2025 Live-Injury Ceiling: LL={ora_cv['log_loss']:.5f} vs Strict PIT={pit_cv_win['log_loss']:.5f} (extra live pre-tip injury value = {ora_cv['log_loss'] - pit_cv_win['log_loss']:+.5f} LL; Vegas={vegas_cv['log_loss']:.5f})")

    art_2025, int_2025 = build_pure_json_candidate(_slice_train(merged_all_pit, 2026, "exp_season_decay"), merged_all_pit[merged_all_pit["season"] == 2026].reset_index(drop=True), full_t2, target_season=2026, window_mode="exp_season_decay", season_decay=0.85, recent_hca_cal_yrs=4, alpha=250.0, link="logit")
    art_prod, int_prod = build_pure_json_candidate(_slice_train(merged_all_pit, 2027, "exp_season_decay"), merged_all_pit[merged_all_pit["season"] == 2027].reset_index(drop=True), full_t2, target_season=2027, window_mode="exp_season_decay", season_decay=0.85, recent_hca_cal_yrs=4, alpha=250.0, link="logit")
    live_formulas = {
        "local_team_stats_fields_required": ["active_par", "missing_par", "roster_par_net", "lineup_med_net", "lineup_fast_net", "lineup_slow_net", "top3_par"],
        "matchup_features": {
            "active_par_diff": "home.active_par - away.active_par (dynamic for live ESPN injuries / overrides)",
            "injury_adj_pts": "0.85 * (away.missing_par - home.missing_par)",
            "roster_par_net_diff": "home.roster_par_net - away.roster_par_net (240-min unclamped BPM; deficit filled at replacement_bpm=-4.0)",
            "lineup_med_diff": "home.lineup_med_net - away.lineup_med_net (5.0-sum EWMA minute shares beta=0.07 * latest PIT BPM)",
            "lineup_upgrade_diff": "(home.lineup_fast_net - home.lineup_slow_net) - (away.lineup_fast_net - away.lineup_slow_net) [beta_fast=0.14, beta_slow=0.025, 0.65 carry]",
            "top3_par_diff": "home.top3_par - away.top3_par (sum of top-3 active player PAR)",
        },
    }
    payload = {
        "schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "elapsed_sec": round(time.perf_counter() - t0, 2),
        "integrity": {"zero_leakage_test": zl_report, "pure_json_2026_verify": int_2025, "pure_json_prod_2027_verify": int_prod, "selection_strictly_2021_2025_pit_only": True, "market_spreads_excluded_from_features": True},
        "winning_player_impact_config": asdict(win_cfg), "empirical_box_weights_2015_2020": {STAT_COLS[i]: float(W_BOX_EMP2020[i]) for i in range(len(STAT_COLS))},
        "live_serving_feature_formulas": live_formulas, "cv_2021_2025_benchmarks": {"elo_baseline": elo_cv, "net_rtg_baseline": net_cv, "v1_baseline_oot": v1_cv, "vegas_closing_benchmark": vegas_cv},
        "cv_2021_2025_ablation_ladder": ablation_ladder, "cv_2021_2025_rejected_hypotheses": rejected_checks,
        "board20_training_window_table_2021_2025": {"tier2_6par_a250_logit": window_table_v2, "v1_baseline_control_a1000_t20": window_table_v1_ctrl},
        "live_injury_ceiling_diagnostic_2021_2025": {"strict_pit_locked_winner": pit_cv_win, "oracle_gameday_dnp_ceiling": ora_cv, "extra_live_pretip_injury_delta_ll": round(ora_cv["log_loss"] - pit_cv_win["log_loss"], 6), "vegas_closing_log_loss": vegas_cv["log_loss"], "note": "DIAGNOSTIC ONLY (actual game-day active/DNP status to quantify live ESPN injury feed upside; NEVER used for PIT claims or selection)."},
        "final_locked_evaluations": final_splits, "pure_json_candidates": {"regseason_par_v2_tr_le_2025": art_2025.model_dump(mode="json"), "regseason_par_v2_prod_tr_le_2026": art_prod.model_dump(mode="json")},
    }
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(OUT_JSON_PATH)
    print(f"\n[done] Wrote {OUT_JSON_PATH} in {payload['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
