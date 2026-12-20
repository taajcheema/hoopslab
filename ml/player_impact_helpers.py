"""Helper dataclasses, box-score cache, RAPM updates, and team PAR snapshot kernels.

Separated from `ml/player_impact.py` to keep both modules modular (<600 lines)
and strictly zero-leakage (`game_date < d`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

STAT_COLS: Tuple[str, ...] = (
    "pts", "orb", "drb", "ast", "stl", "blk",
    "fg3m", "fg3a", "fga", "fta", "tov", "pf",
)

W_BOX_V1 = np.array(
    [0.86, 0.72, 0.30, 0.65, 1.35, 0.90, 0.30, 0.0, -0.72, -0.34, -1.15, -0.25],
    dtype=np.float64,
)

# Empirical box-score weights fitted strictly on 2015-2020 RAPM (< 2021, zero CV leakage)
W_BOX_EMP2020 = np.array(
    [0.59, 0.08, 0.15, 0.36, 0.71, 0.26, 0.33, -0.07, -0.59, -0.30, -0.69, -0.22],
    dtype=np.float64,
)

INJURY_WEIGHTS: Dict[str, float] = {
    "Active": 0.0,
    "Probable": 0.10,
    "Questionable": 0.35,
    "Doubtful": 0.75,
    "Out": 1.0,
}

SNAP_KEYS: Tuple[str, ...] = (
    "active_par",
    "missing_par",
    "roster_par_net",
    "lineup_fast_net",
    "lineup_med_net",
    "lineup_slow_net",
    "lineup_upgrade",
    "top3_par",
    "top2_par",
    "best_par",
    "top8_par",
    "star_out_par",
)


@dataclass(frozen=True)
class PlayerImpactConfig:
    """Hyperparameters for strictly PIT Bayesian Joint-RAPM, empirical BPM & PAR."""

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
    max_roster_size: int = 15
    min_rotation_gp: int = 3
    min_rotation_mpg: float = 10.0
    max_injury_missed_games: int = 28
    share_beta_fast: float = 0.14
    share_beta_med: float = 0.07
    share_beta_slow: float = 0.025
    slow_share_prior_carry: float = 0.65
    legacy_v1_mode: bool = False

    @classmethod
    def v1_legacy(cls) -> "PlayerImpactConfig":
        """Exact v1 configuration for apples-to-apples benchmark verification."""
        return cls(
            prior_season_decay=0.45,
            prior_max_eff_min=1100.0,
            within_season_decay=0.992,
            bpm_shrink_min=240.0,
            pm_shrink_min=720.0,
            onoff_shrink_min=600.0,
            bpm_scale=0.72,
            bpm_prior=-1.5,
            replacement_bpm=-2.0,
            bpm_clip_low=-6.5,
            bpm_clip_high=11.5,
            use_emp_box_weights=False,
            use_pace_norm=False,
            use_exact_ot_len=False,
            w_raw_pm=0.091,
            w_rel_pm=0.049,
            w_adj_pm=0.0,
            w_onoff=0.0,
            w_role_mpg=0.0,
            w_role_starter=0.0,
            w_rapm=0.0,
            use_dnp_curve=False,
            use_midgame_exit=False,
            fix_trade_mpg=False,
            mpg_ewma_weight=0.0,
            use_return_ramp=False,
            early_carry_games=5,
            early_carry_decay=0.80,
            norm_240_rho=0.50,
            injury_dampen=0.85,
            legacy_v1_mode=True,
        )


class _PlayerState:
    __slots__ = (
        "pid", "name", "position", "tid", "last_s",
        "eff_min", "eff_box", "eff_pm", "eff_rel_pm", "eff_adj_pm",
        "eff_on_pm", "eff_on_min", "eff_off_pm", "eff_off_min",
        "prior_mpg", "prior_gp", "prior_team", "prior_st_rate",
        "role_prior_mpg", "ewma_mpg", "s_gp", "s_min", "s_starts",
        "last_seq", "last_played_date", "dnp_last", "last_played_min",
        "prev_missed", "games_back",
    )

    def __init__(self, pid: str, name: str, position: str, tid: str, season: int) -> None:
        self.pid, self.name, self.position, self.tid, self.last_s = pid, name, position, tid, season
        self.eff_min = self.eff_box = self.eff_pm = self.eff_rel_pm = self.eff_adj_pm = 0.0
        self.eff_on_pm = self.eff_on_min = self.eff_off_pm = self.eff_off_min = 0.0
        self.prior_mpg = self.prior_st_rate = self.role_prior_mpg = self.ewma_mpg = 0.0
        self.prior_gp = self.s_gp = self.s_starts = self.prev_missed = 0
        self.s_min = self.last_played_min = 0.0
        self.prior_team, self.last_played_date = "", ""
        self.last_seq, self.dnp_last, self.games_back = -1, False, 99


def iso_date_ordinal(date_str: str) -> int:
    return date.fromisoformat(str(date_str)[:10]).toordinal()


def absence_probability(
    missed: int,
    dnp_last: bool,
    last_min: float,
    exp_mpg: float,
    s_gp: int,
    use_dnp: bool,
    use_exit: bool,
    max_window: int = 28,
) -> float:
    """Strictly PIT absence probability given missed streak, DNP status, and mid-game exit."""
    if missed <= 0:
        if use_exit and s_gp >= 5 and exp_mpg >= 20.0 and last_min > 0.0:
            ratio = last_min / exp_mpg
            return 0.42 if ratio < 0.35 else (0.16 if ratio < 0.55 else 0.0)
        return 0.0
    if not use_dnp:
        return (
            0.45 if missed == 1 else (
                0.72 if missed == 2 else (
                    0.88 if missed <= 6 else (0.92 if missed <= max_window else 0.95)
                )
            )
        )
    if dnp_last:
        return (
            0.47 if missed == 1 else (
                0.57 if missed == 2 else (
                    0.64 if missed == 3 else (
                        0.72 if missed <= 6 else (0.79 if missed <= 12 else 0.82)
                    )
                )
            )
        )
    return (
        0.63 if missed == 1 else (
            0.78 if missed == 2 else (
                0.85 if missed == 3 else (
                    0.92 if missed <= 6 else (0.96 if missed <= 12 else 0.985)
                )
            )
        )
    )


def update_share_ewma(
    sd_map: Dict[str, Dict[str, float]],
    tid: str,
    game_shares: Dict[str, float],
    beta: float,
) -> None:
    """Update 5.0-sum team minute-share EWMA strictly after a completed game."""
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


def transfer_player_team(
    ps: _PlayerState,
    tid: str,
    season: int,
    team_rosters: Dict[str, set[str]],
    fix_trade_mpg: bool,
) -> None:
    """Handle mid-season trade / waiver transfer cleanly while preserving MPG role prior."""
    if ps.tid == tid:
        return
    old_set = team_rosters.get(ps.tid)
    if old_set is not None:
        old_set.discard(ps.pid)
    ps.tid = tid
    team_rosters.setdefault(tid, set()).add(ps.pid)
    if ps.last_s == season and ps.s_gp > 0:
        if fix_trade_mpg:
            ps.role_prior_mpg = ps.s_min / ps.s_gp
        ps.s_gp = ps.s_starts = 0
        ps.s_min = 0.0


def prepare_pbox_by_date(
    games_df: pd.DataFrame,
    player_box_df: pd.DataFrame,
    *,
    use_emp_box: bool,
) -> Tuple[
    pd.DataFrame,
    Dict[Tuple[str, str], float],
    Dict[str, Dict[Tuple[str, str], List[Tuple[str, str, str, float, float, float, bool, bool]]]],
]:
    """Pre-compute box scalars and group player box rows strictly by (game_date, game_id, team_id)."""
    ordered = games_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if player_box_df.empty:
        return ordered, {}, {}

    dnp_all = player_box_df["did_not_play"].astype(bool).to_numpy()
    mins_all = player_box_df["minutes"].to_numpy(dtype=np.float64)
    act_mask = (~dnp_all) & (mins_all > 0.0)
    tm_min_sum: Dict[Tuple[str, str], float] = {}
    if np.any(act_mask):
        grouped = player_box_df.loc[act_mask].groupby(["game_id", "team_id"])["minutes"].sum()
        tm_min_sum = {(str(k[0]), str(k[1])): float(v) for k, v in grouped.items()}

    box_tot = player_box_df[list(STAT_COLS)].to_numpy(dtype=np.float64) @ (
        W_BOX_EMP2020 if use_emp_box else W_BOX_V1
    )
    pm_all = player_box_df["plus_minus"].to_numpy(dtype=np.float64)
    st_all = (
        player_box_df["starter"].astype(bool).to_numpy()
        if "starter" in player_box_df.columns
        else np.zeros(len(player_box_df), dtype=bool)
    )

    dates = player_box_df["game_date"].astype(str).tolist()
    gids = player_box_df["game_id"].astype(str).tolist()
    tids = player_box_df["team_id"].astype(str).tolist()
    pids = player_box_df["player_id"].astype(str).tolist()
    pnames = player_box_df["player_name"].astype(str).tolist()
    poses = player_box_df["position"].astype(str).tolist()

    by_date: Dict[str, Dict[Tuple[str, str], List[Tuple[str, str, str, float, float, float, bool, bool]]]] = {}
    for i in range(len(dates)):
        by_date.setdefault(dates[i], {}).setdefault((gids[i], tids[i]), []).append(
            (pids[i], pnames[i], poses[i], float(mins_all[i]), float(box_tot[i]), float(pm_all[i]), bool(dnp_all[i]), bool(st_all[i]))
        )
    return ordered, tm_min_sum, by_date


def resolve_live_injury_map(
    injuries_list: Optional[List[Dict[str, Any]]],
) -> Tuple[Dict[str, Tuple[str, Optional[str]]], Dict[str, Tuple[str, Optional[str]]]]:
    """Build (by_pid, by_lower_name) injury status lookups for live serving."""
    by_pid: Dict[str, Tuple[str, Optional[str]]] = {}
    by_name: Dict[str, Tuple[str, Optional[str]]] = {}
    if not injuries_list:
        return by_pid, by_name
    for inj in injuries_list:
        status = str(inj.get("injury_status") or inj.get("status") or "Questionable")
        if status not in INJURY_WEIGHTS:
            status = "Questionable"
        note = inj.get("injury_note") or inj.get("note") or inj.get("comment")
        note_str = str(note) if note else None
        pid = str(inj.get("player_id") or "").strip()
        pname = str(inj.get("name") or inj.get("player_name") or "").strip().lower()
        if pid:
            by_pid[pid] = (status, note_str)
        if pname:
            by_name[pname] = (status, note_str)
    return by_pid, by_name


def expected_player_mpg(ps: _PlayerState, cfg: PlayerImpactConfig) -> float:
    """Estimate player expected MPG from current season, trade/prior role, EWMA, and return ramp."""
    wp = max(0.0, 4.0 - float(ps.s_gp)) * 0.5
    if cfg.fix_trade_mpg and ps.role_prior_mpg > 0.0:
        ref_m = ps.role_prior_mpg
    elif ps.prior_gp >= 10 and ps.prior_mpg > 0.0:
        ref_m = ps.prior_mpg
    else:
        ref_m = 0.0
    base_m = (
        (ps.s_min + wp * ref_m) / (ps.s_gp + wp)
        if (ref_m > 0.0 and wp > 0.0)
        else (ps.s_min / max(1, ps.s_gp))
    )
    exp_m = (
        (1.0 - cfg.mpg_ewma_weight) * base_m + cfg.mpg_ewma_weight * ps.ewma_mpg
        if (cfg.mpg_ewma_weight > 0.0 and ps.ewma_mpg > 0.0 and ps.s_gp >= 4)
        else base_m
    )
    if cfg.use_return_ramp and ps.prev_missed >= 3 and ps.games_back == 1:
        exp_m *= 0.91
    return exp_m


def compute_team_par_snapshot(
    *,
    season: int,
    tid: str,
    seq: int,
    pace_sc: float,
    pids: set[str],
    players: Dict[str, _PlayerState],
    bpm_fn: Callable[[_PlayerState], float],
    share_nets: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    cfg: PlayerImpactConfig,
    live_injuries: Optional[List[Dict[str, Any]]] = None,
    playoff_g1_mode: bool = False,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Compute strictly PIT team PAR metrics and top-15 player roster rows."""
    use_live = live_injuries is not None
    inj_by_pid, inj_by_name = resolve_live_injury_map(live_injuries) if use_live else ({}, {})
    cands: List[Tuple[float, float, float, float, float, float, bool, Dict[str, Any]]] = []

    for pid in pids:
        ps = players.get(pid)
        if ps is None:
            continue
        bpm = bpm_fn(ps)
        par_pm = max(0.0, bpm - cfg.replacement_bpm) * pace_sc / 48.0

        if ps.last_s == season and ps.s_gp > 0:
            exp_m = expected_player_mpg(ps, cfg)
            missed = max(0, seq - ps.last_seq)
            full_par = par_pm * exp_m
            if use_live:
                matched = inj_by_pid.get(ps.pid) or inj_by_name.get(ps.name.strip().lower())
                inj_status, inj_note = matched if matched is not None else ("Active", None)
                p_abs = INJURY_WEIGHTS.get(inj_status, 0.0)
                miss_p = full_par * p_abs if p_abs > 0.0 else 0.0
                is_star_out = full_par >= 1.5 and p_abs > 0.0
            else:
                inj_status, inj_note = "Active", None
                p_abs = absence_probability(
                    missed, ps.dnp_last, ps.last_played_min, exp_m, ps.s_gp,
                    cfg.use_dnp_curve, cfg.use_midgame_exit, cfg.max_injury_missed_games,
                )
                if playoff_g1_mode:
                    if missed <= 2:
                        p_abs = min(p_abs, 0.05)
                    elif missed == 3:
                        p_abs = min(p_abs, 0.30)
                    elif missed <= 6:
                        p_abs = min(p_abs, 0.75)
                if (
                    p_abs > 0.0
                    and missed <= cfg.max_injury_missed_games
                    and ps.s_gp >= cfg.min_rotation_gp
                    and exp_m >= cfg.min_rotation_mpg
                ):
                    rw = 1.0 if missed <= 12 else max(0.25, 1.0 - 0.05 * (missed - 12))
                    miss_p = full_par * p_abs * rw
                    is_star_out = full_par >= 1.5 and missed >= 1
                else:
                    miss_p, is_star_out = 0.0, False
            row_dict = {
                "player_id": ps.pid, "name": ps.name, "team_id": tid, "position": ps.position,
                "gp": ps.s_gp, "mpg": round(exp_m, 1), "bpm_pit": round(bpm, 2),
                "par_pts": round(full_par, 2), "missed_streak": missed,
                "injury_status": inj_status, "injury_note": inj_note,
            }
            cands.append((full_par, full_par * (1.0 - p_abs), miss_p, exp_m, exp_m * (1.0 - p_abs), bpm, is_star_out, row_dict))
        elif seq < cfg.early_carry_games and ps.prior_team == tid and ps.prior_gp >= 10:
            cw = max(0.0, 1.0 - 0.20 * float(seq)) if cfg.legacy_v1_mode else (1.0 if seq == 0 else cfg.early_carry_decay ** seq)
            exp_m = ps.prior_mpg
            full_par = par_pm * exp_m * cw
            if use_live:
                matched = inj_by_pid.get(ps.pid) or inj_by_name.get(ps.name.strip().lower())
                inj_status, inj_note = matched if matched is not None else ("Active", None)
                p_abs = INJURY_WEIGHTS.get(inj_status, 0.0)
            else:
                inj_status, inj_note, p_abs = "Active", None, 0.0
            row_dict = {
                "player_id": ps.pid, "name": ps.name, "team_id": tid, "position": ps.position,
                "gp": 0, "mpg": round(exp_m, 1), "bpm_pit": round(bpm, 2),
                "par_pts": round(full_par, 2), "missed_streak": seq,
                "injury_status": inj_status, "injury_note": inj_note,
            }
            cands.append((full_par, full_par * (1.0 - p_abs), full_par * p_abs if use_live else 0.0, exp_m, exp_m * cw * (1.0 - p_abs), bpm, False, row_dict))

    if not cands:
        return {k: 0.0 for k in SNAP_KEYS}, []

    cands.sort(key=lambda x: (x[0], x[3]), reverse=True)
    top15 = cands[: cfg.max_roster_size]
    by_act = sorted(top15, key=lambda x: x[1], reverse=True)

    tot_m = sum(c[4] for c in top15)
    if tot_m <= 1e-6:
        r_net = 5.0 * cfg.replacement_bpm * pace_sc
    elif tot_m >= 240.0:
        r_net = sum((c[4] * (240.0 / tot_m) / 48.0) * c[5] for c in top15) * pace_sc
    else:
        def_m = 240.0 - tot_m
        redist = cfg.norm_240_rho * def_m
        r_net = (
            sum((c[4] * ((tot_m + redist) / tot_m) / 48.0) * c[5] for c in top15)
            + ((def_m - redist) / 48.0) * cfg.replacement_bpm
        ) * pace_sc

    (lf_v, lf_s), (lm_v, lm_s), (ls_v, ls_s) = share_nets
    ws = seq / (seq + 2.0)
    l_fast = (ws * lf_v + (1.0 - ws) * r_net) if lf_s > 0.1 else r_net
    l_med = (ws * lm_v + (1.0 - ws) * r_net) if lm_s > 0.1 else r_net
    l_slow = ls_v if ls_s > 0.1 else 0.0

    snap = {
        "active_par": float(sum(c[1] for c in top15)),
        "missing_par": float(sum(c[2] for c in top15)),
        "roster_par_net": float(r_net),
        "lineup_fast_net": float(l_fast),
        "lineup_med_net": float(l_med),
        "lineup_slow_net": float(l_slow),
        "lineup_upgrade": float(l_fast - l_slow),
        "top3_par": float(sum(c[1] for c in by_act[:3])),
        "top2_par": float(sum(c[1] for c in by_act[:2])),
        "best_par": float(by_act[0][1]) if by_act else 0.0,
        "top8_par": float(sum(c[1] for c in top15[:8])),
        "star_out_par": float(sum(c[2] for c in top15 if c[6])),
    }
    return snap, [c[7] for c in top15]


def ingest_rapm_game_equations(
    A_r: np.ndarray,
    b_r: np.ndarray,
    ensure_pid: Callable[[str], int],
    rapm_map: Dict[str, int],
    hca_idx: int,
    h_rows: List[Tuple[str, str, str, float, float, float, bool, bool]],
    a_rows: List[Tuple[str, str, str, float, float, float, bool, bool]],
    t_h_r: float,
    t_a_r: float,
    mh: float,
    poss: float,
    is_neutral: bool,
    use_onoff_eq: bool,
    onoff_wt: float,
) -> None:
    """Rank-1 normal-equation updates for Bayesian Joint Game-Margin + Staggered On-Off RAPM."""
    eff_m = mh if abs(mh) <= 28.0 else math.copysign(28.0 + 6.0 * math.tanh((abs(mh) - 28.0) / 12.0), mh)
    wt_r, y_r = poss / 100.0, 100.0 * eff_m / poss
    nz_i: List[int] = []
    nz_v: List[float] = []
    for p_rows, sign, t_len in ((h_rows, 1.0, t_h_r), (a_rows, -1.0, t_a_r)):
        for pid, _pn, _ps, mins, _bt, _pm, is_dnp, _st in p_rows:
            if not is_dnp and mins > 0.0:
                nz_i.append(ensure_pid(pid))
                nz_v.append(sign * (mins / t_len))
    if not is_neutral:
        nz_i.append(hca_idx)
        nz_v.append(1.0)
    if nz_i:
        ia = np.array(nz_i, dtype=np.int64)
        va = np.array(nz_v, dtype=np.float64)
        A_r[np.ix_(ia, ia)] += wt_r * np.outer(va, va)
        b_r[ia] += wt_r * y_r * va
    if not use_onoff_eq:
        return
    for p_rows, tm_s, t_len in ((h_rows, mh, t_h_r), (a_rows, -mh, t_a_r)):
        act_tm = [
            (rapm_map[p], m, pm)
            for p, _pn, _ps, m, _bt, pm, d, _st in p_rows
            if (not d and m > 4.0 and (t_len - m) > 4.0 and p in rapm_map)
        ]
        if len(act_tm) < 5:
            continue
        tot_tm = sum(x[1] for x in act_tm)
        for ip, mins, pm in act_tm:
            off_m = t_len - mins
            oo_y = float(np.clip((100.0 / poss) * t_len * (pm / mins - (tm_s - pm) / off_m), -40.0, 40.0))
            w_oo = onoff_wt * (mins * off_m / (t_len * t_len)) * wt_r
            den = max(1.0, tot_tm - mins)
            io_a = np.array([ip] + [jp for jp, _, _ in act_tm if jp != ip], dtype=np.int64)
            vo_a = np.array([1.0] + [-jm / den for jp, jm, _ in act_tm if jp != ip], dtype=np.float64)
            A_r[np.ix_(io_a, io_a)] += w_oo * np.outer(vo_a, vo_a)
            b_r[io_a] += w_oo * oo_y * vo_a
