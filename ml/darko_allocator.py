"""Dynamic 240-Minute Team-Specific Replacement Allocator, Config & Box Prep (`v7a`).

Separated cleanly from `ml/darko_rapm_pit.py` so every module stays compact (<760 lines),
modular, and strictly point-in-time (`game_date < d`).

Key NBA physics modeled:
  - Schema-invariant coarse basketball roles (`G` guard, `F` wing/forward, `C` big/center)
    invariant to the 2025-2027 ESPN position schema shift (`PG/SG/SF/PF/C` -> `G/F/C`).
  - Top-down healthy 240-minute rotation projection preserving true starter & core minutes
    (players #10-#15 carry `m_base=0` so fringe DNP-CDs never pollute vacated minutes,
    while retaining full next-man-up capacity when rotation players sit).
  - Role-affinity water-filling redistribution of vacated minutes to ACTUAL active
    next-man-up bench players up to realistic NBA minute ceilings, yielding team-specific
    marginal replacement DARKO O/D, exact flat-`-4.0` over-penalty savings, depth-elasticity
    damping, starter continuity, and active-rotation PBP synergy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "DARKO_DIFF_FEATURES",
    "DARKO_STAT_COLS",
    "DarkoRAPMConfig",
    "SNAP_DIFF_KEYS",
    "W_DBPM_DARKO",
    "W_OBPM_DARKO",
    "allocate_240_minutes",
    "build_team_darko_snapshot",
    "coarse_role",
    "index_stints_by_date",
    "live_absence_prob",
    "prepare_darko_pbox_by_date",
]

DARKO_STAT_COLS: Tuple[str, ...] = (
    "pts", "orb", "drb", "ast", "stl", "blk",
    "fg3m", "fg3a", "fga", "ftm", "fta", "tov", "pf",
)
# Schema-invariant (G/F/C) per-36 box-prior weights fitted strictly on 2019-2020 5v5 stints (<2021)
W_OBPM_DARKO = np.array(
    [0.6160, 0.5620, -0.1013, 0.4542, 0.1922, -0.1092, -0.1920, 0.2892, -0.5515, 0.2524, -0.3961, -0.7544, -0.0254],
    dtype=np.float64,
)
W_DBPM_DARKO = np.array(
    [-0.0002, -0.3489, 0.3360, 0.2792, 0.7510, 0.5606, 0.3677, -0.0500, -0.0821, -0.2452, 0.3023, -0.6866, 0.1165],
    dtype=np.float64,
)

_ROLE_MAP: Dict[str, str] = {
    "PG": "G", "SG": "G", "G": "G", "G-F": "G",
    "SF": "F", "PF": "F", "F": "F", "F-G": "F", "F-C": "F",
    "C": "C", "C-F": "C",
}

SNAP_DIFF_KEYS: Tuple[str, ...] = (
    "darko_240_orapm", "darko_240_drapm", "darko_240_net", "darko_healthy_net",
    "darko_injury_drop", "darko_depth_damped_drop", "team_repl_bpm", "team_repl_o", "team_repl_d",
    "bench_depth_darko", "repl_savings_vs_flat", "repl_savings_shrunk",
    "repl_o_savings", "repl_d_savings", "repl_savings_damped", "repl_savings_shrunk_damped",
    "fresh_repl_savings",
    "darko_lineup_orapm", "darko_lineup_drapm", "darko_lineup_net",
    "darko_lineup_upgrade", "darko_240_vs_slow", "darko_240_vs_med",
    "darko_240_o_vs_slow", "darko_240_d_vs_slow", "darko_240_o_vs_med", "darko_240_d_vs_med",
    "darko_start5_net", "darko_top2_net", "darko_top3_net", "darko_rapm_resid",
    "starter_cont_active", "active_lineup_synergy", "darko_uncert", "vacated_mins",
)

DARKO_DIFF_FEATURES: Tuple[str, ...] = tuple(f"{k}_diff" for k in SNAP_DIFF_KEYS) + (
    "darko_inj_edge",
    "darko_damped_inj_edge",
    "darko_early_240_diff",
)


def coarse_role(pos: str) -> str:
    """Map raw NBA position strings to schema-invariant (`G`, `F`, `C`) role buckets."""
    s = str(pos or "").strip().upper()
    if s in _ROLE_MAP:
        return _ROLE_MAP[s]
    return "C" if s.startswith("C") else ("G" if s.startswith("G") else "F")


def _role_affinity(r_to: str, r_from: str, same: float, adj: float, opp: float) -> float:
    return same if r_to == r_from else (adj if (r_to == "F" or r_from == "F") else opp)


@dataclass(frozen=True)
class DarkoRAPMConfig:
    """Hyperparameters for 3-season Kalman/Bayesian DARKO O/D-RAPM & Dynamic 240m Allocator."""

    window_seasons: int = 3
    season_decay: float = 0.68
    within_season_half_life: float = 210.0
    solve_interval_days: int = 7
    lambda_off: float = 55.0
    lambda_def: float = 85.0
    garbage_time_weight: float = 0.0
    leverage_margin_start: float = 18.0
    leverage_margin_scale: float = 0.0
    luck_3p_off_weight: float = 0.45
    luck_3p_def_weight: float = 0.70
    use_pre2019_game_od_fallback: bool = True
    pre2019_game_weight: float = 0.75
    rapm_clip_low: float = -6.5
    rapm_clip_high: float = 9.5

    # Multi-rate league-centered box-Kalman + adj-PM/on-off hybrid prior
    box_season_decay: float = 0.68
    box_max_eff_min: float = 1800.0
    box_within_decay: float = 0.992
    box_shrink_min: float = 400.0
    pm_shrink_min: float = 900.0
    onoff_shrink_min: float = 650.0
    w_prior_adj_pm: float = 0.14
    w_prior_onoff: float = 0.12
    shoot_season_decay: float = 0.86
    shoot_within_decay: float = 0.998
    shoot_ft_weight: float = 0.35
    prior_o_default: float = -1.35
    prior_d_default: float = -1.25
    prior_scale_o: float = 1.0
    prior_scale_d: float = 1.0

    # Dynamic 240-min top-down rotation & role-based replacement allocator
    max_roster_size: int = 15
    max_player_min: float = 39.0
    starter_max_add: float = 6.0
    bench_max_add: float = 12.0
    bench_min_cap: float = 36.0
    callup_o_floor: float = -1.80
    callup_d_floor: float = -1.70
    role_same_aff: float = 1.00
    role_adj_aff: float = 0.45
    role_opp_aff: float = 0.10
    depth_elasticity: float = 0.18
    flat_repl_ref: float = -4.0
    repl_prior_bpm: float = -1.60
    repl_prior_games: float = 5.0
    min_inj_gp: int = 3
    min_inj_mpg: float = 10.0
    max_inj_missed: int = 18

    # Live & PIT B2B availability conditioning
    live_q_b2b_prob: float = 0.62
    live_q_rest_prob: float = 0.42
    live_doubtful_prob: float = 0.78
    live_probable_prob: float = 0.10
    b2b_sit_prior_rate: float = 0.105
    b2b_sit_prior_n: float = 10.0
    b2b_season_carry: float = 0.85

    # Rotation & continuity trackers
    mpg_ewma_weight: float = 0.35
    mpg_ewma_alpha: float = 0.14
    early_carry_games: int = 3
    early_carry_decay: float = 0.45
    share_beta_fast: float = 0.14
    share_beta_med: float = 0.07
    share_beta_slow: float = 0.025
    slow_share_prior_carry: float = 0.65
    pair_chem_shrink_min: float = 120.0
    pair_season_carry: float = 0.70
    early_prior_decay_gp: float = 12.0


def live_absence_prob(status: str, is_b2b: bool, cfg: DarkoRAPMConfig) -> float:
    """Map live injury status to expected absence prob (B2B-conditioned Questionable)."""
    if status == "Out":
        return 1.0
    if status == "Doubtful":
        return cfg.live_doubtful_prob
    if status == "Questionable":
        return cfg.live_q_b2b_prob if is_b2b else cfg.live_q_rest_prob
    return cfg.live_probable_prob if status == "Probable" else 0.0


def prepare_darko_pbox_by_date(
    games_df: pd.DataFrame, player_box_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], float], Dict[str, Dict[Tuple[str, str], List[Any]]]]:
    """Pre-compute DARKO O/D box scalars and group player box rows strictly by game date."""
    ordered = games_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if player_box_df.empty:
        return ordered, {}, {}
    dnp_all = player_box_df["did_not_play"].astype(bool).to_numpy()
    mins_all = player_box_df["minutes"].to_numpy(dtype=np.float64)
    act_mask = (~dnp_all) & (mins_all > 0.0)
    tm_min_sum = (
        {(str(k[0]), str(k[1])): float(v) for k, v in player_box_df.loc[act_mask].groupby(["game_id", "team_id"])["minutes"].sum().items()}
        if np.any(act_mask)
        else {}
    )
    stat_mat = player_box_df[list(DARKO_STAT_COLS)].to_numpy(dtype=np.float64)
    o_box, d_box = stat_mat @ W_OBPM_DARKO, stat_mat @ W_DBPM_DARKO
    ftm_all, fta_all = stat_mat[:, 9], stat_mat[:, 10]
    pm_all = player_box_df["plus_minus"].to_numpy(dtype=np.float64)
    st_all = player_box_df["starter"].astype(bool).to_numpy() if "starter" in player_box_df.columns else np.zeros(len(player_box_df), dtype=bool)
    dates = player_box_df["game_date"].astype(str).str[:10].tolist()
    gids, tids = player_box_df["game_id"].astype(str).tolist(), player_box_df["team_id"].astype(str).tolist()
    pids = player_box_df["player_id"].astype(str).tolist()
    pnames = player_box_df["player_name"].astype(str).tolist()
    poses = player_box_df["position"].astype(str).tolist()
    by_date: Dict[str, Dict[Tuple[str, str], List[Any]]] = {}
    for i in range(len(dates)):
        by_date.setdefault(dates[i], {}).setdefault((gids[i], tids[i]), []).append((
            pids[i], pnames[i], poses[i], float(mins_all[i]), float(o_box[i]), float(d_box[i]),
            bool(dnp_all[i]), bool(st_all[i]), float(ftm_all[i]), float(fta_all[i]), float(pm_all[i]),
        ))
    return ordered, tm_min_sum, by_date


def index_stints_by_date(stints_df: Optional[pd.DataFrame]) -> Dict[str, Dict[str, List[Any]]]:
    """Index 5v5 PBP stints strictly by (game_date, game_id)."""
    by_date: Dict[str, Dict[str, List[Any]]] = {}
    if stints_df is not None and not stints_df.empty:
        for r in stints_df.itertuples(index=False):
            by_date.setdefault(str(r.game_date)[:10], {}).setdefault(str(r.game_id), []).append(r)
    return by_date


def allocate_240_minutes(
    roster: List[Dict[str, Any]], cfg: DarkoRAPMConfig,
) -> Tuple[List[float], List[float], List[float], float]:
    """Top-down healthy 240m baseline (preserving starter minutes) + role-aware water-fill."""
    n = len(roster)
    if n == 0:
        return [], [], [], 240.0

    # 1. Top-down healthy rotation fill: core top-8/9 keep real MPG; fringe #10-#15 start at 0
    m_base = [0.0] * n
    rem_budget = 240.0
    for i, e in enumerate(roster):
        if rem_budget <= 1e-6:
            break
        give = min(min(cfg.max_player_min, e["exp_m"]), rem_budget)
        m_base[i] = give
        rem_budget -= give

    # 2. Expected available & vacated minutes by role
    m_avail = [m_base[i] * (1.0 - roster[i]["p_abs"]) for i in range(n)]
    vac_by_role: Dict[str, float] = {"G": 0.0, "F": 0.0, "C": 0.0}
    for i in range(n):
        if (vac := m_base[i] * roster[i]["p_abs"]) > 1e-6:
            vac_by_role[roster[i]["role"]] += vac
    if rem_budget > 1e-6:
        vac_by_role["G"] += rem_budget * 0.42
        vac_by_role["F"] += rem_budget * 0.42
        vac_by_role["C"] += rem_budget * 0.16

    # 3. Active absorption capacities (trimmed #9-#15 bench retain full next-man-up capacity)
    caps, prio = [0.0] * n, [0.0] * n
    for i, e in enumerate(roster):
        avail = 1.0 - e["p_abs"]
        if avail <= 1e-4:
            continue
        is_st = e["st_rate"] >= 0.55
        ref_m = max(m_base[i], min(24.0, e["raw_mpg"]))
        ceil_m = (
            min(cfg.max_player_min, m_base[i] + cfg.starter_max_add)
            if is_st
            else min(cfg.bench_min_cap, ref_m + cfg.bench_max_add)
        )
        caps[i] = avail * max(0.0, ceil_m - m_base[i])
        darko_boost = math.exp(0.14 * max(-4.0, min(4.0, e["darko_tot"])))
        prio[i] = (1.0 - 0.35 * e["st_rate"]) * (ref_m + 5.0) * darko_boost

    # 4. Water-filling redistribution by vacated role (G, F, C)
    added = [0.0] * n
    callup_mins = 0.0
    for r_vac in ("G", "F", "C"):
        rem_v = vac_by_role[r_vac]
        if rem_v <= 1e-6:
            continue
        for _ in range(4):
            if rem_v <= 1e-5:
                break
            wts = [
                _role_affinity(roster[i]["role"], r_vac, cfg.role_same_aff, cfg.role_adj_aff, cfg.role_opp_aff) * prio[i]
                if (caps[i] - added[i]) > 1e-5
                else 0.0
                for i in range(n)
            ]
            sw = sum(wts)
            if sw <= 1e-8:
                break
            used_pass = 0.0
            for i in range(n):
                if wts[i] > 0.0:
                    give = min(caps[i] - added[i], rem_v * (wts[i] / sw))
                    added[i] += give
                    used_pass += give
            rem_v -= used_pass
            if used_pass <= 1e-6:
                break
        callup_mins += max(0.0, rem_v)

    return m_base, [m_avail[i] + added[i] for i in range(n)], added, callup_mins


def build_team_darko_snapshot(
    *,
    tid: str,
    seq: int,
    pace_sc: float,
    top15: List[Dict[str, Any]],
    share_od: Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]],
    med_shares: Dict[str, float],
    pair_mins: Dict[Tuple[str, str], float],
    cfg: DarkoRAPMConfig,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Assemble team-level 240m DARKO scalars, marginal replacement O/D BPM & roster rows."""
    callup_tot = cfg.callup_o_floor + cfg.callup_d_floor
    m_base, m_alloc, m_added, callup_m = allocate_240_minutes(top15, cfg)
    n = len(top15)

    base_def = max(0.0, 240.0 - sum(m_base))
    h_o = (sum((m_base[i] / 48.0) * top15[i]["o_v"] for i in range(n)) + (base_def / 48.0) * cfg.callup_o_floor) * pace_sc
    h_d = (sum((m_base[i] / 48.0) * top15[i]["d_v"] for i in range(n)) + (base_def / 48.0) * cfg.callup_d_floor) * pace_sc
    h_net = h_o + h_d

    a_o = (sum((m_alloc[i] / 48.0) * top15[i]["o_v"] for i in range(n)) + (callup_m / 48.0) * cfg.callup_o_floor) * pace_sc
    a_d = (sum((m_alloc[i] / 48.0) * top15[i]["d_v"] for i in range(n)) + (callup_m / 48.0) * cfg.callup_d_floor) * pace_sc
    a_net = a_o + a_d
    a_res = sum((m_alloc[i] / 48.0) * top15[i]["res_v"] for i in range(n)) * pace_sc
    a_unc = (sum(m_alloc[i] * top15[i]["unc_v"] for i in range(n)) + callup_m) / 240.0

    by_act = sorted(range(n), key=lambda i: m_alloc[i], reverse=True)
    bench_idxs = by_act[5:9]
    if bench_idxs and (bm := sum(m_alloc[i] for i in bench_idxs)) > 1e-4:
        bench_o = sum(m_alloc[i] * top15[i]["o_v"] for i in bench_idxs) / bm
        bench_d = sum(m_alloc[i] * top15[i]["d_v"] for i in bench_idxs) / bm
        bench_depth = bench_o + bench_d
    else:
        bench_o, bench_d, bench_depth = cfg.callup_o_floor, cfg.callup_d_floor, callup_tot

    vac_mins = sum(m_base[i] * top15[i]["p_abs"] for i in range(n))
    add_tot = sum(m_added) + max(0.0, callup_m - base_def)
    if add_tot > 0.5 and vac_mins > 0.5:
        call_inj = max(0.0, callup_m - base_def)
        team_repl_o = (sum(m_added[i] * top15[i]["o_v"] for i in range(n)) + call_inj * cfg.callup_o_floor) / add_tot
        team_repl_d = (sum(m_added[i] * top15[i]["d_v"] for i in range(n)) + call_inj * cfg.callup_d_floor) / add_tot
        team_repl_bpm = team_repl_o + team_repl_d
    else:
        team_repl_o, team_repl_d, team_repl_bpm = bench_o, bench_d, bench_depth

    w_rel = float(seq) / (float(seq) + cfg.repl_prior_games)
    repl_shrunk = w_rel * team_repl_bpm + (1.0 - w_rel) * cfg.repl_prior_bpm

    tot_med_sh = max(1e-6, sum(med_shares.values())) if med_shares else 0.0
    fresh_vac = 0.0
    for i in range(n):
        if top15[i]["p_abs"] > 1e-4:
            priced_m = (5.0 * med_shares.get(top15[i]["pid"], 0.0) / tot_med_sh) * 48.0 if tot_med_sh > 0.1 else m_base[i]
            fresh_vac += min(m_base[i], priced_m) * top15[i]["p_abs"]

    inj_drop = max(-2.0, h_net - a_net)
    depth_z = max(-1.5, min(1.5, (bench_depth - (-1.2)) / 1.5))
    depth_mult = max(0.65, min(1.35, 1.0 - cfg.depth_elasticity * depth_z))
    depth_damped_drop = inj_drop * depth_mult

    vac_sc = (vac_mins / 48.0) * pace_sc
    repl_savings = (team_repl_bpm - cfg.flat_repl_ref) * vac_sc
    repl_savings_shrunk = (repl_shrunk - cfg.flat_repl_ref) * vac_sc
    repl_o_savings = (team_repl_o - 0.5 * cfg.flat_repl_ref) * vac_sc
    repl_d_savings = (team_repl_d - 0.5 * cfg.flat_repl_ref) * vac_sc
    repl_savings_damped = repl_savings * (2.0 - depth_mult)
    repl_savings_shrunk_damped = repl_savings_shrunk * (2.0 - depth_mult)
    fresh_repl_savings = (repl_shrunk - cfg.flat_repl_ref) * (fresh_vac / 48.0) * pace_sc

    st_idxs = sorted(range(n), key=lambda i: top15[i]["exp_m"] * (0.45 + top15[i]["st_rate"]), reverse=True)[:5]
    st_w_tot = sum(top15[i]["exp_m"] for i in st_idxs)
    starter_cont = (sum(top15[i]["exp_m"] * (1.0 - top15[i]["p_abs"]) for i in st_idxs) / st_w_tot) if st_w_tot > 1e-4 else 0.85

    act_st5 = sorted(range(n), key=lambda i: (m_alloc[i] * (0.5 + top15[i]["st_rate"]), top15[i]["darko_tot"]), reverse=True)[:5]
    start5_net = sum(top15[i]["darko_tot"] for i in act_st5) + max(0, 5 - len(act_st5)) * callup_tot

    par_above = sorted(
        [max(0.0, top15[i]["darko_tot"] - team_repl_bpm) * (m_alloc[i] / 48.0) * pace_sc for i in range(n)],
        reverse=True,
    )
    top2_net, top3_net = float(sum(par_above[:2])), float(sum(par_above[:3]))

    (lf_o, lf_d, lf_s), (lm_o, lm_d, lm_s), (ls_o, ls_d, ls_s) = share_od
    ws = seq / (seq + 2.0)
    l_med_o = (ws * lm_o + (1.0 - ws) * a_o) if lm_s > 0.1 else a_o
    l_med_d = (ws * lm_d + (1.0 - ws) * a_d) if lm_s > 0.1 else a_d
    l_slow_o = ls_o if ls_s > 0.1 else 0.0
    l_slow_d = ls_d if ls_s > 0.1 else 0.0
    l_slow_tot = l_slow_o + l_slow_d
    l_upgrade = ((ws * (lf_o + lf_d) + (1.0 - ws) * a_net) if lf_s > 0.1 else a_net) - l_slow_tot

    top8_act = [(top15[i]["pid"], m_alloc[i] / 240.0) for i in by_act[:8] if m_alloc[i] > 1.0]
    num_syn = den_syn = 0.0
    for i1 in range(len(top8_act)):
        p1, s1 = top8_act[i1]
        for i2 in range(i1 + 1, len(top8_act)):
            p2, s2 = top8_act[i2]
            pm_v = pair_mins.get((p1, p2) if p1 < p2 else (p2, p1), 0.0)
            num_syn += s1 * s2 * (pm_v / (pm_v + cfg.pair_chem_shrink_min))
            den_syn += s1 * s2
    active_syn = (num_syn / den_syn) if den_syn > 1e-8 else 0.35

    snap: Dict[str, float] = {
        "darko_240_orapm": float(a_o), "darko_240_drapm": float(a_d), "darko_240_net": float(a_net),
        "darko_healthy_net": float(h_net), "darko_injury_drop": float(inj_drop),
        "darko_depth_damped_drop": float(depth_damped_drop), "team_repl_bpm": float(team_repl_bpm),
        "team_repl_o": float(team_repl_o), "team_repl_d": float(team_repl_d),
        "bench_depth_darko": float(bench_depth), "repl_savings_vs_flat": float(repl_savings),
        "repl_savings_shrunk": float(repl_savings_shrunk), "repl_o_savings": float(repl_o_savings),
        "repl_d_savings": float(repl_d_savings), "repl_savings_damped": float(repl_savings_damped),
        "repl_savings_shrunk_damped": float(repl_savings_shrunk_damped),
        "fresh_repl_savings": float(fresh_repl_savings),
        "darko_lineup_orapm": float(l_med_o), "darko_lineup_drapm": float(l_med_d),
        "darko_lineup_net": float(l_med_o + l_med_d), "darko_lineup_upgrade": float(l_upgrade),
        "darko_240_vs_slow": float(a_net - l_slow_tot),
        "darko_240_vs_med": float(a_net - (l_med_o + l_med_d)),
        "darko_240_o_vs_slow": float(a_o - l_slow_o), "darko_240_d_vs_slow": float(a_d - l_slow_d),
        "darko_240_o_vs_med": float(a_o - l_med_o), "darko_240_d_vs_med": float(a_d - l_med_d),
        "darko_start5_net": float(start5_net), "darko_top2_net": top2_net, "darko_top3_net": top3_net,
        "darko_rapm_resid": float(a_res), "starter_cont_active": float(starter_cont),
        "active_lineup_synergy": float(active_syn), "darko_uncert": float(a_unc),
        "vacated_mins": float(vac_mins), "gp": float(seq),
    }
    roster_out = [
        {
            "player_id": top15[i]["pid"], "name": top15[i]["name"], "team_id": tid,
            "position": top15[i]["position"], "role": top15[i]["role"], "gp": int(top15[i]["gp"]),
            "base_mpg": round(float(m_base[i]), 1), "alloc_mpg": round(float(m_alloc[i]), 1),
            "added_repl_mpg": round(float(m_added[i]), 1), "starter_rate": round(float(top15[i]["st_rate"]), 3),
            "darko_orapm": round(float(top15[i]["o_v"]), 3), "darko_drapm": round(float(top15[i]["d_v"]), 3),
            "darko_net": round(float(top15[i]["darko_tot"]), 3),
            "box_prior": round(float(top15[i]["po_v"] + top15[i]["pd_v"]), 3),
            "uncert": round(float(top15[i]["unc_v"]), 3), "p_abs": round(float(top15[i]["p_abs"]), 3),
            "injury_status": top15[i]["inj_st"], "injury_note": top15[i]["inj_note"],
        }
        for i in range(n)
    ]
    return snap, roster_out
