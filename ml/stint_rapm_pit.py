"""Strictly point-in-time (PIT) NBA 5-on-5 PBP Stint O/D-RAPM, Continuity & Volatility engine.

Reconstructs exact 5-on-5 stints from 9 seasons of NBA Play-by-Play (2019-2027),
caches them to `data/raw/pbp_stints_2019_2027.parquet`, and runs a strictly
chronological (`game_date < d`) state machine computing:
  1. 3P%-Luck-Adjusted, Box-Prior-Centered 5v5 Stint O-RAPM & D-RAPM (2-RHS Cholesky).
  2. NBA Roster Continuity & Chemistry (offseason active/played overlap, recent
     core continuity, PBP pairwise familiarity, and early-season prior interaction).
  3. NBA Margin Volatility & Clutch Consistency (shrunk net-rating std, downside
     semi-vol, floor percentile, close-game & PBP clutch efficiency).
  4. `export_latest_team_stint_rapm(...)` for zero train/serve skew in live serving.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from ml.player_impact_helpers import (
    INJURY_WEIGHTS, STAT_COLS, absence_probability, iso_date_ordinal,
    resolve_live_injury_map, transfer_player_team, update_share_ewma,
)
__all__ = [
    "DEFAULT_STINTS_CACHE_PATH", "PBP_SEASONS", "REGSEASON_V4_ADDITIONS", "StintRAPMConfig",
    "build_or_load_pbp_stints", "compute_pit_stint_rapm_features", "export_latest_team_stint_rapm", "reconstruct_season_stints",
]
REGSEASON_V4_ADDITIONS: Tuple[str, ...] = (
    "stint_lineup_orapm_diff", "stint_rapm_upgrade_diff", "stint_top2_rapm_diff",
    "prior_cont_played_diff", "cont_early_prior_diff", "dn_vol_diff",
)
_DIFF_KEYS: Tuple[str, ...] = (
    "stint_rapm_roster", "stint_orapm", "stint_drapm", "stint_prior_resid", "stint_lineup_med",
    "stint_lineup_orapm", "stint_lineup_drapm", "stint_rapm_upgrade", "stint_top2_rapm", "stint_top3_rapm",
    "stint_top7_rapm", "prior_cont", "prior_cont_played", "recent_cont", "roster_cont", "lineup_chem",
    "margin_vol", "dn_vol", "floor_net", "blowout_rate", "clutch_net", "pbp_clutch_net",
)
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR, DEFAULT_STINTS_CACHE_PATH = REPO_ROOT / "data" / "raw", REPO_ROOT / "data" / "raw" / "pbp_stints_2019_2027.parquet"
PBP_SEASONS: Tuple[int, ...] = tuple(range(2019, 2028))
_DEFAULT_ORTG, _DEFAULT_PACE, _DEFAULT_3P, _TOP7_MINS, _BIG_POS = 112.0, 100.0, 0.360, (40.0, 38.0, 36.0, 33.0, 31.0, 24.0, 20.0), frozenset({"C", "PF", "F-C", "C-F"})
# Empirical per-36 box-score weights fitted strictly on 2019-2020 pure 5v5 Stint O/D-RAPM (< 2021)
W_OBPM_EMP2020 = np.array([0.525, 0.3494, -0.0478, 0.3311, 0.0144, -0.1122, 0.258, 0.0743, -0.4818, -0.1931, -0.5947, 0.0086], dtype=np.float64)
W_DBPM_EMP2020 = np.array([0.0213, -0.2504, 0.2846, 0.2067, 0.5724, 0.3788, 0.1608, 0.0014, -0.1547, 0.1122, -0.4523, 0.0583], dtype=np.float64)
_OBPM_ROLE, _DBPM_ROLE = (0.0463, 0.0353, 0.0853, -3.4719), (0.0383, 0.1840, 0.1290, -1.9695)
_ACTION_PLAYER_COLS: Tuple[str, ...] = ("shooter_player_id", "assist_player_id", "block_player_id", "steal_player_id", "turnover_player_id", "rebound_player_id", "jump_ball_winner_player_id", "jump_ball_loser_player_id", "jump_ball_recoverer_player_id")
_PBP_STINT_COLS: Tuple[str, ...] = (
    "game_id", "period", "order_index", "start_quarter_seconds_remaining", "team_id", "home_team_id", "away_team_id",
    "home_score", "away_score", "text", "is_substitution", "sub_in_player_id", "sub_out_player_id", "is_field_goal",
    "is_made_shot", "score_value", "shot_distance", "coordinate_x_raw", "coordinate_y_raw", "is_free_throw",
    "is_turnover", "is_offensive_rebound", "is_technical", "is_garbage_time", "is_clutch", "possession_number", "offense_team_id", "foul_player_id",
) + _ACTION_PLAYER_COLS


@dataclass(frozen=True)
class StintRAPMConfig:
    """Hyperparameters for strictly PIT 5v5 Stint O/D-RAPM, Continuity & Volatility."""
    lambda_off: float = 50.0; lambda_def: float = 80.0; half_life_days: float = 600.0; solve_interval_days: int = 14
    garbage_time_weight: float = 0.0; luck_3p_off_weight: float = 0.50; luck_3p_def_weight: float = 0.50
    use_pre2019_game_od_fallback: bool = True; pre2019_game_weight: float = 0.50; rapm_clip_low: float = -6.0; rapm_clip_high: float = 9.5
    prior_season_decay: float = 0.72; prior_max_eff_min: float = 1800.0; within_season_decay: float = 0.995; box_shrink_min: float = 450.0
    prior_o_default: float = -1.35; prior_d_default: float = -1.25; replacement_o: float = -2.0; replacement_d: float = -2.0
    prior_scale_o: float = 1.0; prior_scale_d: float = 1.0; mpg_ewma_weight: float = 0.35; mpg_ewma_alpha: float = 0.14
    early_carry_games: int = 3; early_carry_decay: float = 0.45; max_roster_size: int = 15; share_beta_fast: float = 0.14
    share_beta_med: float = 0.07; share_beta_slow: float = 0.025; slow_share_prior_carry: float = 0.65; early_prior_decay_gp: float = 10.0
    pair_chem_shrink_min: float = 120.0; pair_season_carry: float = 0.70; vol_window: int = 30; vol_prior_games: float = 10.0
    vol_league_std: float = 13.5; blowout_thresh_net: float = 15.0; blowout_prior_games: float = 12.0
    clutch_margin_thresh: float = 5.0; clutch_prior_games: float = 15.0; pbp_clutch_prior_poss: float = 150.0; pbp_clutch_season_carry: float = 0.35

def _clean_pid(val: Any) -> Optional[str]:
    if val is None: return None
    if isinstance(val, (float, np.floating)): return None if np.isnan(val) else (str(int(val)) if int(val) > 0 else None)
    if isinstance(val, (int, np.integer)): return str(int(val)) if int(val) > 0 else None
    s = str(val).strip(); s = s[:-2] if s.endswith(".0") else s
    return s if s.isdigit() and int(s) > 0 else None

def _parse_sub(sin_v: Any, sout_v: Any, txt_v: Any, tid_v: Any, htid: int, atid: int, pid_side: Dict[str, str]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    p_in, p_out = _clean_pid(sin_v), _clean_pid(sout_v)
    if p_out is None and p_in is not None and txt_v is not None and str(txt_v).lstrip().startswith("enters the game for"): p_out, p_in = p_in, None
    side = pid_side.get(p_in or "") or pid_side.get(p_out or "")
    if side is None and tid_v is not None and not (isinstance(tid_v, (float, np.floating)) and np.isnan(tid_v)):
        t_i = int(tid_v); side = "H" if t_i == htid else ("A" if t_i == atid else None)
    return side, p_in, p_out


def _build_pbox_game_meta(games_df: pd.DataFrame, player_box_df: pd.DataFrame, seasons: Sequence[int]) -> Dict[str, Any]:
    s_set = set(int(s) for s in seasons)
    g_map = {str(r.game_id): (int(r.season), str(r.game_date)[:10], int(r.season_type), bool(r.is_neutral), str(r.home_team), str(r.away_team)) for r in games_df[games_df["season"].isin(s_set)].itertuples(index=False)}
    p_sub = player_box_df[player_box_df["season"].isin(s_set)].copy(); p_sub["game_id"] = p_sub["game_id"].astype(str)
    meta: Dict[str, Any] = {}
    for gid, grp in p_sub.groupby("game_id", sort=False):
        if (gi := g_map.get(str(gid))) is None: continue
        season, gdate, stype, is_neut, ht, at = gi
        pid_side, starters, played, bmin, bpm = {}, {"H": [], "A": []}, {"H": set(), "A": set()}, {}, {}
        for r in grp.itertuples(index=False):
            pid, tid = str(r.player_id), str(r.team_id)
            if (side := "H" if tid == ht else ("A" if tid == at else None)) is None: continue
            pid_side[pid] = side
            mins = float(r.minutes) if pd.notna(r.minutes) else 0.0
            bmin[pid], bpm[pid] = mins, float(r.plus_minus) if pd.notna(r.plus_minus) else 0.0
            if not bool(r.did_not_play) and mins > 0.0: played[side].add(pid)
            if bool(r.starter): starters[side].append(pid)
        meta[str(gid)] = (season, gdate, stype, is_neut, ht, at, pid_side, starters, played, bmin, bpm)
    return meta


def _repair_lineup_size(
    oc: set[str], side: str, cur_k: int, e_idx: int, played_side: set[str],
    sub_events: List[Tuple[int, str, Optional[str], Optional[str]]], act_events: List[Tuple[int, str, str]],
) -> None:
    if len(oc) not in (4, 6): return
    fin: Dict[str, int] = {}; fout: Dict[str, int] = {}; fact: Dict[str, int] = {}
    for k, s, p_in, p_out in sub_events:
        if k > cur_k and s == side:
            if p_in is not None: fin.setdefault(p_in, k)
            if p_out is not None: fout.setdefault(p_out, k)
    for k, s, pid in act_events:
        if k > cur_k and s == side: fact.setdefault(pid, k)
    if len(oc) == 4:
        cands = sorted((0 if fout.get(p, e_idx + 1) < fin.get(p, e_idx + 1) else 1, min(fout.get(p, e_idx + 1), fact.get(p, e_idx + 1)), p) for p in played_side if p not in oc and (fout.get(p, e_idx + 1) < fin.get(p, e_idx + 1) or fact.get(p, e_idx + 1) < fin.get(p, e_idx + 1)))
        if cands: oc.add(cands[0][2])
    else:
        drops = sorted(((0, fin.get(p, e_idx + 1), p) if fin.get(p, e_idx + 1) < min(fout.get(p, e_idx + 1), fact.get(p, e_idx + 1)) else (1, e_idx, p)) for p in oc if fin.get(p, e_idx + 1) < min(fout.get(p, e_idx + 1), fact.get(p, e_idx + 1)) or (fout.get(p, e_idx + 1) > e_idx and fact.get(p, e_idx + 1) > e_idx))
        if drops: oc.discard(drops[0][2])


def reconstruct_season_stints(season: int, pbp_path: Path, pbox_meta: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Reconstruct exact 5-on-5 stints (with 3PA/3PM & clutch flags) for one season."""
    pbp = pd.read_parquet(pbp_path, columns=list(_PBP_STINT_COLS))
    pbp["game_id"] = pbp["game_id"].astype(str)
    pbp = pbp[pbp["game_id"].isin(pbox_meta)].sort_values(["game_id", "period", "order_index"])
    fg_v, made_v = pbp["is_field_goal"].fillna(False).to_numpy(dtype=bool), pbp["is_made_shot"].fillna(False).to_numpy(dtype=bool)
    sv_v, dist_v = pbp["score_value"].fillna(0).to_numpy(dtype=np.float64), pbp["shot_distance"].fillna(0).to_numpy(dtype=np.float64)
    x_v, y_v = pbp["coordinate_x_raw"].fillna(25.0).to_numpy(dtype=np.float64), pbp["coordinate_y_raw"].fillna(50.0).to_numpy(dtype=np.float64)
    txt3_v = pbp["text"].fillna("").str.contains("three point", case=False, regex=False).to_numpy(dtype=bool)
    is3_all = fg_v & ((made_v & (sv_v == 3.0)) | ((~(made_v & (sv_v == 2.0))) & (txt3_v | (dist_v >= 24.0) | ((np.abs(x_v - 25.0) >= 21.5) & (y_v <= 10.5) & (dist_v >= 22.0)))))
    pbp["_is_fg3a"], pbp["_is_fg3m"] = is3_all, is3_all & made_v

    stint_rows: List[Dict[str, Any]] = []; min_errs: List[float] = []; pm_errs: List[float] = []
    tot_sec = clean_sec = tot_poss = clean_poss = 0.0; n_games = 0
    for gid, gdf in pbp.groupby("game_id", sort=False):
        if (g_meta := pbox_meta.get(str(gid))) is None: continue
        n_games += 1
        s_yr, gdate, stype, is_neut, ht, at, pid_side, q1_starters, played, bmin, bpm = g_meta
        htid, atid = int(gdf["home_team_id"].iloc[0]), int(gdf["away_team_id"].iloc[0])
        per_arr, sec_arr, tid_arr = gdf["period"].to_numpy(), gdf["start_quarter_seconds_remaining"].to_numpy(), gdf["team_id"].to_numpy()
        hs_arr, as_arr, txt_arr = gdf["home_score"].to_numpy(), gdf["away_score"].to_numpy(), gdf["text"].to_numpy()
        sub_arr, sin_arr, sout_arr = gdf["is_substitution"].fillna(False).to_numpy(dtype=bool), gdf["sub_in_player_id"].to_numpy(), gdf["sub_out_player_id"].to_numpy()
        fg_arr, ft_arr = gdf["is_field_goal"].fillna(False).to_numpy(dtype=bool), gdf["is_free_throw"].fillna(False).to_numpy(dtype=bool)
        tov_arr, orb_arr = gdf["is_turnover"].fillna(False).to_numpy(dtype=bool), gdf["is_offensive_rebound"].fillna(False).to_numpy(dtype=bool)
        fg3a_arr, fg3m_arr = gdf["_is_fg3a"].to_numpy(dtype=bool), gdf["_is_fg3m"].to_numpy(dtype=bool)
        tech_arr, garb_arr, clutch_arr = gdf["is_technical"].fillna(False).to_numpy(dtype=bool), gdf["is_garbage_time"].fillna(False).to_numpy(dtype=bool), gdf["is_clutch"].fillna(False).to_numpy(dtype=bool)
        pnums, oteams = gdf["possession_number"].to_numpy(), gdf["offense_team_id"].to_numpy()
        act_arrs, foul_arr = [gdf[c].to_numpy() for c in _ACTION_PLAYER_COLS], gdf["foul_player_id"].to_numpy()
        last_poss_idx = {(int(pnums[i]), int(oteams[i])): i for i in range(len(pnums)) if not np.isnan(pnums[i]) and not np.isnan(oteams[i])}

        per_bounds: List[Tuple[int, int, int]] = []; i, n_rows = 0, len(per_arr)
        while i < n_rows:
            p_cur, j = int(per_arr[i]), i + 1
            while j < n_rows and int(per_arr[j]) == p_cur: j += 1
            per_bounds.append((p_cur, i, j)); i = j

        per_infos: List[Any] = []; recon_sec_p1: Dict[str, float] = {p: 0.0 for p in bmin}
        for p_cur, s_idx, e_idx in per_bounds:
            per_len, lead_end, lead_in = (720.0 if p_cur <= 4 else 300.0), s_idx, {"H": [], "A": []}
            if p_cur >= 2:
                k = s_idx
                while k < e_idx and float(sec_arr[k]) >= per_len - 1e-6:
                    if sub_arr[k]:
                        side, p_in, _ = _parse_sub(sin_arr[k], sout_arr[k], txt_arr[k], tid_arr[k], htid, atid, pid_side)
                        if side is not None and p_in is not None: lead_in[side].append(p_in)
                        k += 1
                    elif not (fg_arr[k] or ft_arr[k] or tov_arr[k] or orb_arr[k]) and (txt_arr[k] is None or any(w in str(txt_arr[k]).lower() for w in ("start", "period", "timeout"))):
                        k += 1
                    else: break
                lead_end = k
            fin: Dict[str, int] = {}; fout: Dict[str, int] = {}; fact: Dict[str, int] = {}
            all_sub_in: Dict[str, set[str]] = {"H": set(), "A": set()}
            sub_events: List[Tuple[int, str, Optional[str], Optional[str]]] = []; act_events: List[Tuple[int, str, str]] = []
            for k in range(lead_end, e_idx):
                if sub_arr[k]:
                    side, p_in, p_out = _parse_sub(sin_arr[k], sout_arr[k], txt_arr[k], tid_arr[k], htid, atid, pid_side)
                    if side is not None:
                        sub_events.append((k, side, p_in, p_out))
                        if p_in is not None: all_sub_in[side].add(p_in); fin.setdefault(p_in, k)
                        if p_out is not None: fout.setdefault(p_out, k)
                elif not tech_arr[k]:
                    for arr in act_arrs:
                        if (pid := _clean_pid(arr[k])) is not None and pid in pid_side: act_events.append((k, pid_side[pid], pid)); fact.setdefault(pid, k)
                    if (fpid := _clean_pid(foul_arr[k])) is not None and fpid in pid_side: act_events.append((k, pid_side[fpid], fpid)); fact.setdefault(fpid, k)
            p_starters: Dict[str, set[str]] = {"H": set(), "A": set()}
            for side in ("H", "A"):
                if p_cur == 1 and len(q1_starters[side]) == 5: p_starters[side] = set(q1_starters[side])
                else:
                    cand: List[str] = []; seen_c: set[str] = set()
                    for pid in lead_in[side]:
                        if pid in played[side] and pid not in seen_c: cand.append(pid); seen_c.add(pid)
                    for _, pid in sorted((fout[p], p) for p in played[side] if p in fout and fout[p] < fin.get(p, e_idx + 1)):
                        if pid not in seen_c: cand.append(pid); seen_c.add(pid)
                    for _, pid in sorted((fact[p], p) for p in played[side] if p in fact and fact[p] < fin.get(p, e_idx + 1)):
                        if pid not in seen_c: cand.append(pid); seen_c.add(pid)
                    if p_cur == 1:
                        q1_s = set(q1_starters[side])
                        cand = [p for p in cand if p in q1_s] + [p for p in q1_starters[side] if p not in seen_c] + [p for p in cand if p not in q1_s]
                    p_starters[side] = set(cand[:5])
                oc, last_t = set(p_starters[side]), per_len
                for k, s, p_in, p_out in sub_events:
                    if s != side: continue
                    t_ev = float(sec_arr[k]); dt = max(0.0, last_t - t_ev)
                    for pid in oc: recon_sec_p1[pid] = recon_sec_p1.get(pid, 0.0) + dt
                    last_t = t_ev
                    if p_out is not None: oc.discard(p_out)
                    if p_in is not None: oc.add(p_in)
                for pid in oc: recon_sec_p1[pid] = recon_sec_p1.get(pid, 0.0) + max(0.0, last_t)
            per_infos.append((p_cur, lead_end, e_idx, per_len, p_starters, all_sub_in, sub_events, act_events))

        for _, _, _, per_len, p_starters, all_sub_in, _, _ in per_infos:
            for side in ("H", "A"):
                if (need := 5 - len(p_starters[side])) > 0:
                    cands = sorted(((bmin.get(p, 0.0) * 60.0 - recon_sec_p1.get(p, 0.0), p) for p in played[side] if p not in p_starters[side] and p not in all_sub_in[side]), reverse=True)
                    for gap, pid in cands[:need]:
                        if gap > 60.0 or len(cands) <= need: p_starters[side].add(pid); recon_sec_p1[pid] = recon_sec_p1.get(pid, 0.0) + per_len

        rec_min: Dict[str, float] = {p: 0.0 for p in bmin}; rec_pm: Dict[str, float] = {p: 0.0 for p in bmin}
        prev_hs = prev_as = stint_counter = 0
        for p_cur, lead_end, e_idx, per_len, p_starters, _, sub_events, act_events in per_infos:
            oc_h, oc_a = set(p_starters["H"]), set(p_starters["A"])
            st_sec, st_hs, st_as = per_len, prev_hs, prev_as
            st_hp = st_ap = b_h = b_a = cl_hp = cl_ap = 0.0; h3m = h3a = a3m = a3a = garb_n = tot_n = cl_hpts = cl_apts = 0
            later_ft = np.zeros(max(0, e_idx - lead_end), dtype=bool); last_ft_c = -1.0
            for k in range(e_idx - 1, lead_end - 1, -1):
                c = float(sec_arr[k])
                if ft_arr[k]: last_ft_c = c
                elif c == last_ft_c: later_ft[k - lead_end] = True
                else: last_ft_c = -1.0
            pending: List[Tuple[int, str, Optional[str], Optional[str]]] = []

            def flush_stint(end_sec: float, cur_hs: int, cur_as: int) -> None:
                nonlocal st_sec, st_hs, st_as, st_hp, st_ap, b_h, b_a, cl_hp, cl_ap, h3m, h3a, a3m, a3a, garb_n, tot_n, cl_hpts, cl_apts, tot_sec, clean_sec, tot_poss, clean_poss, stint_counter
                dur, dh, da = max(0.0, st_sec - end_sec), cur_hs - st_hs, cur_as - st_as
                if dur > 0.0 or dh != 0 or da != 0 or st_hp > 0.0 or st_ap > 0.0:
                    nh, na = len(oc_h), len(oc_a); is_clean = nh == 5 and na == 5
                    hp = st_hp if st_hp > 0.0 else (max(0.0, b_h) if dh > 0 else 0.0)
                    ap = st_ap if st_ap > 0.0 else (max(0.0, b_a) if da > 0 else 0.0)
                    tot_sec += dur; tot_poss += hp + ap
                    if is_clean: clean_sec += dur; clean_poss += hp + ap
                    for pid in oc_h: rec_min[pid] = rec_min.get(pid, 0.0) + dur / 60.0; rec_pm[pid] = rec_pm.get(pid, 0.0) + (dh - da)
                    for pid in oc_a: rec_min[pid] = rec_min.get(pid, 0.0) + dur / 60.0; rec_pm[pid] = rec_pm.get(pid, 0.0) + (da - dh)
                    stint_counter += 1
                    stint_rows.append({
                        "game_id": str(gid), "season": s_yr, "game_date": gdate, "season_type": stype, "is_neutral": is_neut,
                        "home_team": ht, "away_team": at, "period": p_cur, "stint_idx": stint_counter,
                        "start_sec": round(st_sec, 1), "end_sec": round(end_sec, 1), "duration_sec": round(dur, 1),
                        "home_pts": int(dh), "away_pts": int(da), "home_poss": round(hp, 3), "away_poss": round(ap, 3), "poss_est": round(hp + ap, 3),
                        "home_fg3m": int(h3m), "home_fg3a": int(h3a), "away_fg3m": int(a3m), "away_fg3a": int(a3a),
                        "score_diff_start": int(st_hs - st_as), "is_garbage_time": bool(tot_n > 0 and garb_n >= 0.5 * tot_n),
                        "clutch_home_pts": int(cl_hpts), "clutch_away_pts": int(cl_apts), "clutch_home_poss": round(cl_hp, 3), "clutch_away_poss": round(cl_ap, 3),
                        "home_5_ids": "|".join(sorted(oc_h)), "away_5_ids": "|".join(sorted(oc_a)), "n_home": nh, "n_away": na, "is_clean_5v5": is_clean,
                    })
                st_sec, st_hs, st_as = end_sec, cur_hs, cur_as
                st_hp = st_ap = b_h = b_a = cl_hp = cl_ap = 0.0; h3m = h3a = a3m = a3a = garb_n = tot_n = cl_hpts = cl_apts = 0

            def apply_pending(at_sec: float, cur_hs: int, cur_as: int) -> None:
                nonlocal pending
                if not pending: return
                flush_stint(at_sec, cur_hs, cur_as)
                last_k, th, ta = pending[-1][0], False, False
                for _, side, p_in, p_out in pending:
                    oc = oc_h if side == "H" else oc_a; th |= side == "H"; ta |= side == "A"
                    if p_out is not None: oc.discard(p_out)
                    if p_in is not None: oc.add(p_in)
                if th and len(oc_h) != 5: _repair_lineup_size(oc_h, "H", last_k, e_idx, played["H"], sub_events, act_events)
                if ta and len(oc_a) != 5: _repair_lineup_size(oc_a, "A", last_k, e_idx, played["A"], sub_events, act_events)
                pending = []

            cur_hs, cur_as, last_clock = prev_hs, prev_as, per_len
            for k in range(lead_end, e_idx):
                c = float(sec_arr[k])
                if pending and c != last_clock: apply_pending(last_clock, cur_hs, cur_as)
                last_clock = c
                if sub_arr[k]:
                    side, p_in, p_out = _parse_sub(sin_arr[k], sout_arr[k], txt_arr[k], tid_arr[k], htid, atid, pid_side)
                    if side is not None:
                        pending.append((k, side, p_in, p_out))
                        if not later_ft[k - lead_end] and (k + 1 >= e_idx or not sub_arr[k + 1] or float(sec_arr[k + 1]) != c): apply_pending(c, cur_hs, cur_as)
                else:
                    if pending and ft_arr[k] and (sh := _clean_pid(act_arrs[0][k])) is not None and any(p_in == sh for _, _, p_in, _ in pending): apply_pending(c, cur_hs, cur_as)
                    nhs, nas = int(hs_arr[k]), int(as_arr[k])
                    dhp, dap = max(0, nhs - cur_hs), max(0, nas - cur_as)
                    cur_hs, cur_as, tot_n = nhs, nas, tot_n + 1
                    garb_n += 1 if garb_arr[k] else 0; is_cl = bool(clutch_arr[k])
                    if is_cl: cl_hpts += dhp; cl_apts += dap
                    if not np.isnan(tv := tid_arr[k]):
                        ti = int(tv)
                        if ti == htid:
                            b_h += (1.0 if fg_arr[k] else 0.0) + (0.44 if ft_arr[k] else 0.0) - (1.0 if orb_arr[k] else 0.0) + (1.0 if tov_arr[k] else 0.0)
                            h3a += 1 if fg3a_arr[k] else 0; h3m += 1 if fg3m_arr[k] else 0
                        elif ti == atid:
                            b_a += (1.0 if fg_arr[k] else 0.0) + (0.44 if ft_arr[k] else 0.0) - (1.0 if orb_arr[k] else 0.0) + (1.0 if tov_arr[k] else 0.0)
                            a3a += 1 if fg3a_arr[k] else 0; a3m += 1 if fg3m_arr[k] else 0
                    pn, ot = pnums[k], oteams[k]
                    if not np.isnan(pn) and not np.isnan(ot) and last_poss_idx.get((int(pn), int(ot))) == k:
                        if int(ot) == htid: st_hp += 1.0; cl_hp += 1.0 if is_cl else 0.0
                        elif int(ot) == atid: st_ap += 1.0; cl_ap += 1.0 if is_cl else 0.0
                    if pending and not later_ft[k - lead_end] and (k + 1 >= e_idx or not sub_arr[k + 1] or float(sec_arr[k + 1]) != c): apply_pending(c, cur_hs, cur_as)
            if pending: apply_pending(last_clock, cur_hs, cur_as)
            flush_stint(0.0, cur_hs, cur_as); prev_hs, prev_as = cur_hs, cur_as
        for pid, m_box in bmin.items():
            if m_box > 0.0: min_errs.append(abs(rec_min.get(pid, 0.0) - m_box)); pm_errs.append(abs(rec_pm.get(pid, 0.0) - bpm.get(pid, 0.0)))
    me, pe = np.array(min_errs), np.array(pm_errs)
    return stint_rows, {
        "season": float(season), "n_games": float(n_games), "n_stints": float(len(stint_rows)),
        "clean_5v5_min_pct": round(100.0 * clean_sec / max(1.0, tot_sec), 4), "clean_5v5_poss_pct": round(100.0 * clean_poss / max(1.0, tot_poss), 4),
        "minutes_mae": round(float(me.mean()) if len(me) else 0.0, 4), "minutes_le_1_pct": round(100.0 * float((me <= 1.0).mean()) if len(me) else 0.0, 3),
        "plus_minus_mae": round(float(pe.mean()) if len(pe) else 0.0, 4), "plus_minus_le_2_pct": round(100.0 * float((pe <= 2.0).mean()) if len(pe) else 0.0, 3),
    }

def _stint_cache_summary(df: pd.DataFrame, cached: bool, per_season: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cm = df["is_clean_5v5"].astype(bool) if not df.empty else pd.Series(dtype=bool)
    out: Dict[str, Any] = {
        "cached": cached, "n_games": int(df["game_id"].nunique()) if not df.empty else 0, "n_stints": int(len(df)),
        "clean_5v5_min_pct": round(100.0 * float(df.loc[cm, "duration_sec"].sum()) / max(1.0, float(df["duration_sec"].sum())), 4) if not df.empty else 0.0,
        "clean_5v5_poss_pct": round(100.0 * float(df.loc[cm, "poss_est"].sum()) / max(1.0, float(df["poss_est"].sum())), 4) if not df.empty else 0.0,
    }
    if per_season is not None: out["per_season"] = per_season
    return out

def build_or_load_pbp_stints(
    games_df: pd.DataFrame, player_box_df: pd.DataFrame, *, raw_dir: Path = RAW_DATA_DIR,
    cache_path: Path = DEFAULT_STINTS_CACHE_PATH, seasons: Sequence[int] = PBP_SEASONS, force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build or load cached 5-on-5 PBP stints across 2019-2027 with quality stats."""
    if not force_rebuild and cache_path.is_file() and "home_fg3a" in (df := pd.read_parquet(cache_path)).columns:
        return df, _stint_cache_summary(df, True)
    pbox_meta, all_rows, per_season = _build_pbox_game_meta(games_df, player_box_df, seasons), [], {}
    for yr in seasons:
        if (pbp_path := raw_dir / str(yr) / f"play_by_play_{yr}.parquet").is_file():
            rows, st = reconstruct_season_stints(int(yr), pbp_path, pbox_meta); all_rows.extend(rows); per_season[str(yr)] = st
    stints_df = pd.DataFrame(all_rows)
    if not stints_df.empty:
        stints_df = stints_df.sort_values(["game_date", "game_id", "stint_idx"]).reset_index(drop=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True); stints_df.to_parquet(cache_path, index=False)
    return stints_df, _stint_cache_summary(stints_df, False, per_season)

class _StintPlayerState:
    __slots__ = ("pid", "name", "position", "is_big", "tid", "last_s", "eff_min", "eff_o_box", "eff_d_box", "prior_mpg", "prior_gp", "prior_team", "prior_st_rate", "role_prior_mpg", "ewma_mpg", "s_gp", "s_min", "s_starts", "last_seq", "dnp_last", "last_played_min", "prev_missed", "games_back")
    def __init__(self, pid: str, name: str, position: str, tid: str, season: int) -> None:
        self.pid, self.name, self.position, self.tid, self.last_s, self.is_big = pid, name, position, tid, season, (1.0 if position in _BIG_POS else 0.0)
        self.eff_min = self.eff_o_box = self.eff_d_box = self.prior_mpg = self.prior_st_rate = self.role_prior_mpg = self.ewma_mpg = self.s_min = self.last_played_min = 0.0
        self.prior_gp = self.s_gp = self.s_starts = self.prev_missed = 0; self.prior_team, self.last_seq, self.dnp_last, self.games_back = "", -1, False, 99

class _TeamVolState:
    __slots__ = ("nets", "prior_var", "prior_dn", "prior_blowout_rate", "prior_raw_net", "prior_clutch_margin", "blowout_w", "blowout_l", "gp", "close_n", "close_w", "close_m_sum", "raw_pts", "raw_opp_pts", "raw_poss", "pbp_cl_pts_for", "pbp_cl_pts_ag", "pbp_cl_poss")
    def __init__(self, vol_window: int, league_std: float) -> None:
        self.nets: Deque[float] = deque(maxlen=vol_window); self.prior_var, self.prior_dn = league_std * league_std, league_std * 0.70
        self.prior_blowout_rate = self.prior_raw_net = self.prior_clutch_margin = self.close_m_sum = self.raw_pts = self.raw_opp_pts = self.raw_poss = self.pbp_cl_pts_for = self.pbp_cl_pts_ag = self.pbp_cl_poss = 0.0
        self.blowout_w = self.blowout_l = self.gp = self.close_n = self.close_w = 0


class _PITStintRAPMEngine:
    """Chronological zero-leakage state machine for 3P-Luck-Adjusted 5v5 O/D-RAPM, Continuity & Volatility."""

    def __init__(self, cfg: Optional[StintRAPMConfig] = None) -> None:
        self.cfg = cfg or StintRAPMConfig()
        self.players: Dict[str, _StintPlayerState] = {}; self.team_rosters: Dict[str, set[str]] = {}
        self.team_seq: Dict[Tuple[int, str], int] = {}; self.team_pace_sum: Dict[Tuple[int, str], float] = {}; self.team_pace_cnt: Dict[Tuple[int, str], int] = {}
        self.share_fast: Dict[str, Dict[str, float]] = {}; self.share_med: Dict[str, Dict[str, float]] = {}; self.share_slow: Dict[str, Dict[str, float]] = {}
        self.last20_shares: Dict[str, Deque[Dict[str, float]]] = {}; self.season_team_mins: Dict[str, Dict[str, float]] = {}; self.prev_season_shares: Dict[str, Dict[str, float]] = {}
        self.pair_mins: Dict[Tuple[str, str], float] = {}; self.team_vol: Dict[str, _TeamVolState] = {}
        self.cur_season: Optional[int] = None; self.lg_pts_sum = self.lg_poss_sum = self.lg_3m = self.lg_3a = 0.0
        self.prev_lg_ortg, self.prev_lg_3p = _DEFAULT_ORTG, _DEFAULT_3P
        self.p_cap = 1600; self.p_list: List[str] = []; self.p_idx: Dict[str, int] = {}
        self.A_od = np.zeros((2 + 2 * self.p_cap, 2 + 2 * self.p_cap), dtype=np.float64)
        self.B_od = np.zeros((2 + 2 * self.p_cap, 2), dtype=np.float64)
        self.orapm: Dict[str, float] = {}; self.drapm: Dict[str, float] = {}
        self.last_ord: Optional[int] = None; self.last_solve_ord: Optional[int] = None; self.decay_acc: float = 1.0

    def _vol_state(self, tid: str) -> _TeamVolState:
        if (vs := self.team_vol.get(tid)) is None:
            vs = _TeamVolState(self.cfg.vol_window, self.cfg.vol_league_std); self.team_vol[tid] = vs
        return vs

    def _ensure_pid(self, pid: str) -> int:
        if (idx := self.p_idx.get(pid)) is not None: return idx
        idx = len(self.p_list)
        if idx >= self.p_cap:
            old_d, new_d = 2 + 2 * self.p_cap, 2 + 4 * self.p_cap
            nA, nB = np.zeros((new_d, new_d), dtype=np.float64), np.zeros((new_d, 2), dtype=np.float64)
            nA[:old_d, :old_d], nB[:old_d] = self.A_od, self.B_od
            self.A_od, self.B_od, self.p_cap = nA, nB, self.p_cap * 2
        self.p_list.append(pid); self.p_idx[pid] = idx; return idx

    def _lg_ortg(self) -> float: return 100.0 * self.lg_pts_sum / self.lg_poss_sum if self.lg_poss_sum >= 2000.0 else self.prev_lg_ortg
    def _lg_3p(self) -> float: return self.lg_3m / self.lg_3a if self.lg_3a >= 500.0 else self.prev_lg_3p

    def _team_pace(self, season: int, tid: str) -> float:
        if (cnt := self.team_pace_cnt.get((season, tid), 0)) > 0: return self.team_pace_sum[(season, tid)] / cnt
        if (pcnt := self.team_pace_cnt.get((season - 1, tid), 0)) > 0: return self.team_pace_sum[(season - 1, tid)] / pcnt
        return _DEFAULT_PACE

    def _box_od_prior(self, ps: _StintPlayerState) -> Tuple[float, float]:
        cfg = self.cfg
        if ps.eff_min <= 1e-6: return cfg.prior_o_default, cfg.prior_d_default
        if ps.s_gp > 0:
            wp = max(0.0, 8.0 - float(ps.s_gp)) * 0.5
            r_mpg = (ps.s_min + wp * ps.prior_mpg) / (ps.s_gp + wp) if ps.prior_gp >= 10 else (ps.s_min / ps.s_gp)
            r_st = (ps.s_starts + wp * ps.prior_st_rate) / (ps.s_gp + wp) if ps.prior_gp >= 10 else (ps.s_starts / ps.s_gp)
        elif ps.prior_gp >= 5: r_mpg, r_st = ps.prior_mpg, ps.prior_st_rate
        else: r_mpg, r_st = 16.0, 0.20
        raw_o = (36.0 / ps.eff_min) * ps.eff_o_box + _OBPM_ROLE[0] * r_mpg + _OBPM_ROLE[1] * r_st + _OBPM_ROLE[2] * ps.is_big + _OBPM_ROLE[3]
        raw_d = (36.0 / ps.eff_min) * ps.eff_d_box + _DBPM_ROLE[0] * r_mpg + _DBPM_ROLE[1] * r_st + _DBPM_ROLE[2] * ps.is_big + _DBPM_ROLE[3]
        sh = ps.eff_min / (ps.eff_min + cfg.box_shrink_min)
        po = cfg.prior_scale_o * (raw_o * sh + cfg.prior_o_default * (1.0 - sh))
        pd_v = cfg.prior_scale_d * (raw_d * sh + cfg.prior_d_default * (1.0 - sh))
        return float(max(cfg.rapm_clip_low, min(cfg.rapm_clip_high, po))), float(max(cfg.rapm_clip_low, min(cfg.rapm_clip_high, pd_v)))

    def player_od(self, ps: _StintPlayerState) -> Tuple[float, float, float, float]:
        po, pd_v = self._box_od_prior(ps); return self.orapm.get(ps.pid, po), self.drapm.get(ps.pid, pd_v), po, pd_v

    def _flush_decay(self) -> None:
        if self.decay_acc != 1.0:
            used = 2 + 2 * len(self.p_list)
            self.A_od[:used, :used] *= self.decay_acc; self.B_od[:used] *= self.decay_acc; self.decay_acc = 1.0

    def solve_od_rapm(self) -> None:
        cfg, n_p = self.cfg, len(self.p_list)
        if n_p == 0: return
        self._flush_decay()
        diag = np.diag(self.A_od)[2 : 2 + 2 * n_p]
        if not (act := np.flatnonzero((diag[0::2] > 0.05) | (diag[1::2] > 0.05)).tolist()): return
        sel, prior, reg = [0, 1], [0.0, 2.6], [5.0, 4.0]
        for i in act:
            ps = self.players.get(self.p_list[i])
            po, pd_v = self._box_od_prior(ps) if ps is not None else (cfg.prior_o_default, cfg.prior_d_default)
            sel.extend((2 + 2 * i, 2 + 2 * i + 1)); prior.extend((po, pd_v)); reg.extend((cfg.lambda_off, cfg.lambda_def))
        sel_arr, prior_arr, reg_arr = np.array(sel, dtype=np.int64), np.array(prior, dtype=np.float64), np.array(reg, dtype=np.float64)
        A_sub = self.A_od[np.ix_(sel_arr, sel_arr)].copy()
        A_sub[np.arange(len(sel_arr)), np.arange(len(sel_arr))] += reg_arr
        sol = cho_solve(cho_factor(A_sub, overwrite_a=True, check_finite=False), self.B_od[sel_arr] + (reg_arr * prior_arr)[:, None], check_finite=False)
        wo_l, wd_l = cfg.luck_3p_off_weight, cfg.luck_3p_def_weight
        o_sol = np.clip((1.0 - wo_l) * sol[2::2, 0] + wo_l * sol[2::2, 1], cfg.rapm_clip_low, cfg.rapm_clip_high)
        d_sol = np.clip((1.0 - wd_l) * sol[3::2, 0] + wd_l * sol[3::2, 1], cfg.rapm_clip_low, cfg.rapm_clip_high)
        for j, i in enumerate(act): self.orapm[self.p_list[i]], self.drapm[self.p_list[i]] = float(o_sol[j]), float(d_sol[j])

    def advance_date_before_emit(self, max_season: int, d_ord: int, *, allow_solve: bool = True) -> None:
        cfg = self.cfg
        if self.cur_season is None: self.cur_season = max_season
        elif max_season > self.cur_season:
            self.prev_lg_ortg, self.prev_lg_3p = self._lg_ortg(), self._lg_3p()
            self.lg_pts_sum = self.lg_poss_sum = self.lg_3m = self.lg_3a = 0.0
            for tid, mdict in self.season_team_mins.items():
                if (tot := sum(mdict.values())) > 100.0: self.prev_season_shares[tid] = {p: v / tot for p, v in mdict.items() if v > 0.0}
            self.season_team_mins.clear(); pc = cfg.pair_season_carry
            self.pair_mins = {k: v * pc for k, v in self.pair_mins.items() if v * pc > 1.0}
            for ps in self.players.values():
                if ps.last_s == self.cur_season and ps.s_gp > 0:
                    ps.prior_mpg = ps.role_prior_mpg = ps.s_min / ps.s_gp
                    ps.prior_gp, ps.prior_team, ps.prior_st_rate = ps.s_gp, ps.tid, ps.s_starts / ps.s_gp
                elif ps.last_s < self.cur_season: ps.prior_gp, ps.role_prior_mpg = int(ps.prior_gp * 0.5), ps.prior_mpg * 0.85
                if ps.eff_min > 0.0:
                    dm = min(ps.eff_min * cfg.prior_season_decay, cfg.prior_max_eff_min); sc = dm / ps.eff_min
                    ps.eff_min, ps.eff_o_box, ps.eff_d_box = dm, ps.eff_o_box * sc, ps.eff_d_box * sc
                ps.s_gp = ps.s_starts = ps.prev_missed = 0; ps.s_min = ps.last_played_min = 0.0; ps.last_seq, ps.dnp_last, ps.games_back = -1, False, 99
            self.share_fast.clear(); self.share_med.clear()
            for tid, sd in list(self.share_slow.items()): self.share_slow[tid] = {p: v * cfg.slow_share_prior_carry for p, v in sd.items() if v > 0.05}
            lg_v, lg_dn = cfg.vol_league_std * cfg.vol_league_std, cfg.vol_league_std * 0.70
            for vs in self.team_vol.values():
                if len(vs.nets) >= 10:
                    arr = np.array(vs.nets, dtype=np.float64); mu = float(np.mean(arr))
                    vs.prior_var, vs.prior_dn = 0.50 * float(np.var(arr)) + 0.50 * lg_v, 0.50 * float(np.sqrt(np.mean(np.maximum(0.0, mu - arr) ** 2))) + 0.50 * lg_dn
                else: vs.prior_var, vs.prior_dn = lg_v, lg_dn
                if vs.gp > 0: vs.prior_blowout_rate = 0.30 * ((vs.blowout_w - vs.blowout_l) / float(vs.gp))
                if vs.raw_poss > 200.0: vs.prior_raw_net = 0.38 * (100.0 * (vs.raw_pts - vs.raw_opp_pts) / vs.raw_poss)
                if vs.close_n > 0: vs.prior_clutch_margin = 0.25 * (vs.close_m_sum / (vs.close_n + cfg.clutch_prior_games))
                vs.nets.clear(); vs.blowout_w = vs.blowout_l = vs.gp = vs.close_n = vs.close_w = 0
                vs.close_m_sum = vs.raw_pts = vs.raw_opp_pts = vs.raw_poss = 0.0
                cc = cfg.pbp_clutch_season_carry; vs.pbp_cl_pts_for *= cc; vs.pbp_cl_pts_ag *= cc; vs.pbp_cl_poss *= cc
            self.cur_season = max_season
        if self.last_ord is not None and d_ord > self.last_ord:
            self.decay_acc *= math.exp(-math.log(2.0) * float(d_ord - self.last_ord) / cfg.half_life_days)
            if self.decay_acc < 0.25: self._flush_decay()
        self.last_ord = d_ord
        if allow_solve and (self.last_solve_ord is None or (d_ord - self.last_solve_ord) >= cfg.solve_interval_days):
            self.solve_od_rapm(); self.last_solve_ord = d_ord

    def _exp_mpg(self, ps: _StintPlayerState) -> float:
        cfg, wp = self.cfg, max(0.0, 4.0 - float(ps.s_gp)) * 0.5
        ref_m = ps.role_prior_mpg if ps.role_prior_mpg > 0.0 else (ps.prior_mpg if ps.prior_gp >= 10 else 0.0)
        base_m = ((ps.s_min + wp * ref_m) / (ps.s_gp + wp)) if (ref_m > 0.0 and wp > 0.0) else (ps.s_min / max(1, ps.s_gp))
        exp_m = ((1.0 - cfg.mpg_ewma_weight) * base_m + cfg.mpg_ewma_weight * ps.ewma_mpg) if (ps.ewma_mpg > 0.0 and ps.s_gp >= 4) else base_m
        return exp_m * 0.91 if (ps.prev_missed >= 3 and ps.games_back == 1) else exp_m

    def _share_od_net(self, tid: str, sd_map: Dict[str, Dict[str, float]], pace_sc: float) -> Tuple[float, float, float]:
        if not (sd := sd_map.get(tid)): return 0.0, 0.0, 0.0
        tot_sh = wo = wd = 0.0
        for pid, sh in sd.items():
            if sh > 1e-4:
                ps = self.players.get(pid); o_v, d_v = (self.player_od(ps)[:2]) if ps is not None else (self.cfg.prior_o_default, self.cfg.prior_d_default)
                wo += sh * o_v; wd += sh * d_v; tot_sh += sh
        return ((wo * (5.0 / tot_sh) * pace_sc), (wd * (5.0 / tot_sh) * pace_sc), tot_sh) if tot_sh > 1e-4 else (0.0, 0.0, 0.0)

    def snapshot_team(
        self, season: int, tid: str, *, live_injuries: Optional[List[Dict[str, Any]]] = None, playoff_g1_mode: bool = False,
    ) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
        cfg, pids, seq, pace_sc = self.cfg, self.team_rosters.get(tid), self.team_seq.get((season, tid), 0), self._team_pace(season, tid) / 100.0
        use_live = live_injuries is not None
        inj_by_pid, inj_by_name = resolve_live_injury_map(live_injuries) if use_live else ({}, {})
        rep_tot = cfg.replacement_o + cfg.replacement_d
        cands: List[Tuple[float, float, float, float, float, float, float, str, Dict[str, Any]]] = []
        for pid in (pids or ()):
            if (ps := self.players.get(pid)) is None: continue
            o_v, d_v, po_v, pd_v = self.player_od(ps); tot_v, res_v = o_v + d_v, (o_v + d_v) - (po_v + pd_v)
            par_pm = max(0.0, tot_v - rep_tot) * pace_sc / 48.0
            if ps.last_s == season and ps.s_gp > 0:
                exp_m, missed, gp_v = self._exp_mpg(ps), max(0, seq - ps.last_seq), ps.s_gp
                if use_live:
                    m = inj_by_pid.get(ps.pid) or inj_by_name.get(ps.name.strip().lower())
                    inj_st, p_abs = (m[0] if m is not None else "Active"), INJURY_WEIGHTS.get(m[0] if m is not None else "Active", 0.0)
                else:
                    inj_st = "Active"; p_abs = absence_probability(missed, ps.dnp_last, ps.last_played_min, exp_m, ps.s_gp, True, True, 28)
                    if playoff_g1_mode: p_abs = min(p_abs, 0.05 if missed <= 2 else (0.30 if missed == 3 else (0.75 if missed <= 6 else 1.0)))
                full_par, act_m = par_pm * exp_m, exp_m * (1.0 - p_abs)
            elif seq < cfg.early_carry_games and ps.prior_team == tid and ps.prior_gp >= 10:
                cw = 1.0 if seq == 0 else (cfg.early_carry_decay ** seq); exp_m, gp_v = ps.prior_mpg, 0
                m = (inj_by_pid.get(ps.pid) or inj_by_name.get(ps.name.strip().lower())) if use_live else None
                inj_st, p_abs = (m[0] if m is not None else "Active"), (INJURY_WEIGHTS.get(m[0] if m is not None else "Active", 0.0) if use_live else 0.0)
                full_par, act_m = par_pm * exp_m * cw, exp_m * cw * (1.0 - p_abs)
            else: continue
            row = {"player_id": ps.pid, "name": ps.name, "team_id": tid, "position": ps.position, "gp": gp_v, "mpg": round(exp_m, 1), "stint_orapm": round(o_v, 3), "stint_drapm": round(d_v, 3), "stint_rapm": round(tot_v, 3), "box_od_prior": round(po_v + pd_v, 3), "injury_status": inj_st}
            cands.append((full_par, full_par * (1.0 - p_abs), act_m, exp_m, o_v, d_v, res_v, ps.pid, row))

        cands.sort(key=lambda x: (x[0], x[3]), reverse=True)
        top15 = cands[: cfg.max_roster_size]; tot_m = sum(c[2] for c in top15)
        if tot_m <= 1e-6: r_o, r_d, r_res = 5.0 * cfg.replacement_o * pace_sc, 5.0 * cfg.replacement_d * pace_sc, 0.0
        elif tot_m >= 240.0:
            sc_m = (240.0 / tot_m) / 48.0
            r_o, r_d, r_res = sum(c[2] * sc_m * c[4] for c in top15) * pace_sc, sum(c[2] * sc_m * c[5] for c in top15) * pace_sc, sum(c[2] * sc_m * c[6] for c in top15) * pace_sc
        else:
            def_m = 240.0 - tot_m
            r_o = (sum((c[2] / 48.0) * c[4] for c in top15) + (def_m / 48.0) * cfg.replacement_o) * pace_sc
            r_d = (sum((c[2] / 48.0) * c[5] for c in top15) + (def_m / 48.0) * cfg.replacement_d) * pace_sc
            r_res = sum((c[2] / 48.0) * c[6] for c in top15) * pace_sc
        r_tot = r_o + r_d

        lf_o, lf_d, lf_s = self._share_od_net(tid, self.share_fast, pace_sc)
        lm_o, lm_d, lm_s = self._share_od_net(tid, self.share_med, pace_sc)
        ls_o, ls_d, ls_s = self._share_od_net(tid, self.share_slow, pace_sc)
        ws = seq / (seq + 2.0)
        l_med_o = (ws * lm_o + (1.0 - ws) * r_o) if lm_s > 0.1 else r_o
        l_med_d = (ws * lm_d + (1.0 - ws) * r_d) if lm_s > 0.1 else r_d
        l_upgrade = ((ws * (lf_o + lf_d) + (1.0 - ws) * r_tot) if lf_s > 0.1 else r_tot) - ((ls_o + ls_d) if ls_s > 0.1 else 0.0)
        by_act = sorted(top15, key=lambda x: x[1], reverse=True)
        top2, top3 = float(sum(c[1] for c in by_act[:2])), float(sum(c[1] for c in by_act[:3]))
        by_po = sorted([c for c in top15 if c[2] >= 6.0], key=lambda x: (x[4] + x[5], x[2]), reverse=True)
        top7_net, used7 = 0.0, 0.0
        for idx7, c in enumerate(by_po[:7]): top7_net += (_TOP7_MINS[idx7] / 48.0) * (c[4] + c[5]); used7 += _TOP7_MINS[idx7]
        if used7 < 240.0: top7_net += ((240.0 - used7) / 48.0) * ((by_po[7][4] + by_po[7][5]) if len(by_po) > 7 else rep_tot)
        top7_net *= pace_sc

        cur_sh = {c[7]: c[2] / tot_m for c in top15 if c[2] > 0.0} if tot_m > 1e-6 else {}
        prev_sh, sm = self.prev_season_shares.get(tid), self.share_med.get(tid)
        prior_cont = float(sum(min(sh, prev_sh.get(p, 0.0)) for p, sh in cur_sh.items())) if (prev_sh and cur_sh) else 0.65
        prior_cont_played = float(sum(min(v / tsm, prev_sh.get(p, 0.0)) for p, v in sm.items())) if (prev_sh and sm and (tsm := sum(sm.values())) > 1e-6) else prior_cont
        l20_q, sf = self.last20_shares.get(tid), self.share_fast.get(tid)
        if l20_q and len(l20_q) >= 3 and sf and (tf := sum(sf.values())) > 1e-6:
            l20_agg: Dict[str, float] = {}
            for gsh in l20_q:
                for p, v in gsh.items(): l20_agg[p] = l20_agg.get(p, 0.0) + v
            t20 = sum(l20_agg.values())
            recent_cont = float(sum(min(v / tf, l20_agg.get(p, 0.0) / t20) for p, v in sf.items())) if t20 > 1e-6 else 0.85
        else: recent_cont = 0.85
        roster_cont = math.exp(-float(seq) / 25.0) * prior_cont + (1.0 - math.exp(-float(seq) / 25.0)) * recent_cont
        top8_sh = [(c[7], c[2] / tot_m) for c in top15[:8] if tot_m > 1e-6 and c[2] > 0.0]
        num_ch = den_ch = 0.0
        for i1 in range(len(top8_sh)):
            p1, s1 = top8_sh[i1]
            for i2 in range(i1 + 1, len(top8_sh)):
                p2, s2 = top8_sh[i2]; pm_v = self.pair_mins.get((p1, p2) if p1 < p2 else (p2, p1), 0.0)
                num_ch += s1 * s2 * (pm_v / (pm_v + cfg.pair_chem_shrink_min)); den_ch += s1 * s2
        lineup_chem = (num_ch / den_ch) if den_ch > 1e-8 else 0.35

        vs, n_v = self._vol_state(tid), len(self._vol_state(tid).nets)
        if n_v >= 2:
            arr_n = np.array(vs.nets, dtype=np.float64); mu_n = float(np.mean(arr_n))
            margin_vol = math.sqrt(max(25.0, (n_v * float(np.var(arr_n)) + cfg.vol_prior_games * vs.prior_var) / (n_v + cfg.vol_prior_games)))
            dn_vol = (n_v * float(np.sqrt(np.mean(np.maximum(0.0, mu_n - arr_n) ** 2))) + cfg.vol_prior_games * vs.prior_dn) / (n_v + cfg.vol_prior_games)
            w_q = n_v / (n_v + 8.0); floor_net = w_q * float(np.percentile(arr_n, 20.0)) + (1.0 - w_q) * (vs.prior_raw_net - 0.84 * margin_vol)
        else:
            margin_vol = math.sqrt(max(25.0, vs.prior_var)); dn_vol, floor_net = vs.prior_dn, vs.prior_raw_net - 0.84 * margin_vol
        blowout_rate = (float(vs.blowout_w - vs.blowout_l) + cfg.blowout_prior_games * vs.prior_blowout_rate) / (float(vs.gp) + cfg.blowout_prior_games)
        clutch_net = (vs.close_m_sum + cfg.clutch_prior_games * vs.prior_clutch_margin) / (float(vs.close_n) + cfg.clutch_prior_games)
        pbp_clutch_net = (100.0 * (vs.pbp_cl_pts_for - vs.pbp_cl_pts_ag) / (vs.pbp_cl_poss + cfg.pbp_clutch_prior_poss)) if vs.pbp_cl_poss > 1.0 else (clutch_net * 2.5)

        return {
            "stint_rapm_roster": float(r_tot), "stint_orapm": float(r_o), "stint_drapm": float(r_d), "stint_prior_resid": float(r_res),
            "stint_lineup_med": float(l_med_o + l_med_d), "stint_lineup_orapm": float(l_med_o), "stint_lineup_drapm": float(l_med_d),
            "stint_rapm_upgrade": float(l_upgrade), "stint_top2_rapm": top2, "stint_top3_rapm": top3, "stint_top7_rapm": float(top7_net),
            "prior_cont": prior_cont, "prior_cont_played": prior_cont_played, "recent_cont": recent_cont, "roster_cont": roster_cont,
            "lineup_chem": lineup_chem, "team_prior_net": float(vs.prior_raw_net), "margin_vol": float(margin_vol), "dn_vol": float(dn_vol),
            "floor_net": float(floor_net), "blowout_rate": float(blowout_rate), "clutch_net": float(clutch_net), "pbp_clutch_net": float(pbp_clutch_net), "gp": float(seq),
        }, [c[8] for c in top15]

    def _ingest_stints_batch(self, stint_rows: List[Any], lg_ortg: float, lg_3p: float) -> None:
        cfg, loc_map, loc_global = self.cfg, {}, [0, 1]
        def _loc(g_i: int) -> int:
            if (li := loc_map.get(g_i)) is None: li = len(loc_global); loc_map[g_i] = li; loc_global.append(g_i)
            return li
        eq_rows: List[Tuple[List[int], List[float], float, float, float]] = []
        for r in stint_rows:
            if not bool(r.is_clean_5v5): continue
            h_pids, a_pids = str(r.home_5_ids).split("|"), str(r.away_5_ids).split("|")
            if len(h_pids) != 5 or len(a_pids) != 5: continue
            if (dur_m := float(r.duration_sec) / 60.0) > 0.0:
                for lst in (h_pids, a_pids):
                    for i1 in range(5):
                        for i2 in range(i1 + 1, 5):
                            k = (lst[i1], lst[i2]) if lst[i1] < lst[i2] else (lst[i2], lst[i1]); self.pair_mins[k] = self.pair_mins.get(k, 0.0) + dur_m
            if (cl_hp := float(r.clutch_home_poss)) > 0.0 or (cl_ap := float(r.clutch_away_poss)) > 0.0:
                h_vs, a_vs = self._vol_state(str(r.home_team)), self._vol_state(str(r.away_team))
                cl_hpts, cl_apts, cl_p = float(r.clutch_home_pts), float(r.clutch_away_pts), 0.5 * (cl_hp + float(r.clutch_away_poss))
                h_vs.pbp_cl_pts_for += cl_hpts; h_vs.pbp_cl_pts_ag += cl_apts; h_vs.pbp_cl_poss += cl_p
                a_vs.pbp_cl_pts_for += cl_apts; a_vs.pbp_cl_pts_ag += cl_hpts; a_vs.pbp_cl_poss += cl_p
            if (gw := cfg.garbage_time_weight if bool(r.is_garbage_time) else 1.0) <= 0.0: continue
            is_h, hp, ap, hpts, apts = (0.0 if bool(r.is_neutral) else 1.0), float(r.home_poss), float(r.away_poss), float(r.home_pts), float(r.away_pts)
            h_3ex, a_3ex = 3.0 * (float(r.home_fg3m) - float(r.home_fg3a) * lg_3p), 3.0 * (float(r.away_fg3m) - float(r.away_fg3a) * lg_3p)
            h_g, a_g = [self._ensure_pid(p) for p in h_pids], [self._ensure_pid(p) for p in a_pids]
            if hp > 0.0:
                r0 = gw * (hpts - (hp / 100.0) * lg_ortg)
                eq_rows.append(([0] + ([1] if is_h > 0.0 else []) + [_loc(2 + 2 * i) for i in h_g] + [_loc(2 + 2 * j + 1) for j in a_g], [1.0] + ([0.5] if is_h > 0.0 else []) + [1.0] * 5 + [-1.0] * 5, gw * hp / 100.0, r0, r0 - gw * h_3ex))
            if ap > 0.0:
                r0 = gw * (apts - (ap / 100.0) * lg_ortg)
                eq_rows.append(([0] + ([1] if is_h > 0.0 else []) + [_loc(2 + 2 * j) for j in a_g] + [_loc(2 + 2 * i + 1) for i in h_g], [1.0] + ([-0.5] if is_h > 0.0 else []) + [1.0] * 5 + [-1.0] * 5, gw * ap / 100.0, r0, r0 - gw * a_3ex))
        if not eq_rows: return
        X = np.zeros((len(eq_rows), len(loc_global)), dtype=np.float64)
        w, rhs = np.empty(len(eq_rows), dtype=np.float64), np.empty((len(eq_rows), 2), dtype=np.float64)
        for ri, (idxs, vals, wi, r0, r1) in enumerate(eq_rows):
            for ci, vi in zip(idxs, vals): X[ri, ci] += vi
            w[ri], rhs[ri, 0], rhs[ri, 1] = wi, r0, r1
        inv_d, g_arr = 1.0 / self.decay_acc, np.array(loc_global, dtype=np.int64)
        self.A_od[np.ix_(g_arr, g_arr)] += (X.T @ (w[:, None] * X)) * inv_d; self.B_od[g_arr] += (X.T @ rhs) * inv_d

    def _ingest_game_od_fallback(self, h_rows: List[Any], a_rows: List[Any], t_h: float, t_a: float, h_pts: float, a_pts: float, h_3ex: float, a_3ex: float, poss: float, is_neutral: bool, lg_ortg: float) -> None:
        gw, is_h = self.cfg.pre2019_game_weight / self.decay_acc, (0.0 if is_neutral else 1.0); wt = gw * poss / 100.0
        h_act = [(self._ensure_pid(r[0]), r[3] / t_h) for r in h_rows if not r[6] and r[3] > 0.0]
        a_act = [(self._ensure_pid(r[0]), r[3] / t_a) for r in a_rows if not r[6] and r[3] > 0.0]
        if not h_act or not a_act: return
        for off_a, def_a, pts_f, ex3, h_s in ((h_act, a_act, h_pts, h_3ex, 0.5 * is_h), (a_act, h_act, a_pts, a_3ex, -0.5 * is_h)):
            ia = np.array([0] + ([1] if h_s != 0.0 else []) + [2 + 2 * i for i, _ in off_a] + [2 + 2 * j + 1 for j, _ in def_a], dtype=np.int64)
            va = np.array([1.0] + ([h_s] if h_s != 0.0 else []) + [sh for _, sh in off_a] + [-sh for _, sh in def_a], dtype=np.float64)
            self.A_od[np.ix_(ia, ia)] += wt * np.outer(va, va)
            r0 = gw * (pts_f - (poss / 100.0) * lg_ortg); self.B_od[ia, 0] += r0 * va; self.B_od[ia, 1] += (r0 - gw * ex3) * va

    def ingest_date(self, day_rows: List[Any], day_pb: Dict[Tuple[str, str], List[Any]], tm_min_sum: Dict[Tuple[str, str], float], day_stints: Dict[str, List[Any]]) -> None:
        cfg, lg_ortg, lg_3p, all_day_stints = self.cfg, self._lg_ortg(), self._lg_3p(), []
        for r in day_rows:
            s, gid, ht, at = int(r.season), str(r.game_id), str(r.home_team), str(r.away_team)
            poss = float(np.clip(0.5 * (float(r.home_poss_est) + float(r.away_poss_est)), 60.0, 150.0))
            h_pts, a_pts, mh, is_n = float(r.home_score), float(r.away_score), float(r.margin_home), bool(r.is_neutral)
            h3m, h3a, a3m, a3a = float(r.home_fg3m), float(r.home_fg3a), float(r.away_fg3m), float(r.away_fg3a)
            self.lg_pts_sum += h_pts + a_pts; self.lg_poss_sum += 2.0 * poss; self.lg_3m += h3m + a3m; self.lg_3a += h3a + a3a
            for tid in (ht, at):
                k = (s, tid); self.team_seq[k] = self.team_seq.get(k, 0) + 1
                self.team_pace_sum[k] = self.team_pace_sum.get(k, 0.0) + poss; self.team_pace_cnt[k] = self.team_pace_cnt.get(k, 0) + 1
            h_rows, a_rows = day_pb.get((gid, ht), []), day_pb.get((gid, at), [])
            t_h, t_a = max(48.0, tm_min_sum.get((gid, ht), 240.0) / 5.0), max(48.0, tm_min_sum.get((gid, at), 240.0) / 5.0)
            for tid, t_len, p_rows in ((ht, t_h, h_rows), (at, t_a, a_rows)):
                played_pids, dnp_pids, g_shares = set(), set(), {}
                pnorm, c_seq, dec = (100.0 / poss) * (t_len / 48.0), self.team_seq[(s, tid)], cfg.within_season_decay
                tm_m_dict = self.season_team_mins.setdefault(tid, {})
                for pid, pname, pos, mins, o_box, d_box, is_dnp, is_st in p_rows:
                    if not is_dnp and mins > 0.0:
                        played_pids.add(pid); g_shares[pid] = mins / t_len; tm_m_dict[pid] = tm_m_dict.get(pid, 0.0) + mins
                        if (ps := self.players.get(pid)) is None:
                            ps = _StintPlayerState(pid, pname, pos, tid, s); self.players[pid] = ps; self.team_rosters.setdefault(tid, set()).add(pid)
                        else:
                            transfer_player_team(ps, tid, s, self.team_rosters, True)
                            if ps.last_s == s and ps.s_gp > 0:
                                mg = max(0, (c_seq - 1) - ps.last_seq)
                                ps.prev_missed, ps.games_back = (mg, 1) if mg >= 2 else (ps.prev_missed, min(99, ps.games_back + 1))
                            ps.name, ps.last_s = pname or ps.name, s
                            if pos: ps.position, ps.is_big = pos, (1.0 if pos in _BIG_POS else 0.0)
                        ps.eff_min, ps.eff_o_box, ps.eff_d_box = ps.eff_min * dec + mins, ps.eff_o_box * dec + o_box * pnorm, ps.eff_d_box * dec + d_box * pnorm
                        ps.s_gp += 1; ps.s_min += mins; ps.s_starts += 1 if is_st else 0; ps.last_played_min, ps.last_seq, ps.dnp_last = mins, c_seq, False
                        ps.ewma_mpg = mins if ps.ewma_mpg <= 0.0 else ((1.0 - cfg.mpg_ewma_alpha) * ps.ewma_mpg + cfg.mpg_ewma_alpha * mins)
                    elif is_dnp:
                        dnp_pids.add(pid)
                        if (psd := self.players.get(pid)) is not None:
                            transfer_player_team(psd, tid, s, self.team_rosters, True); psd.dnp_last = True
                if g_shares:
                    update_share_ewma(self.share_fast, tid, g_shares, cfg.share_beta_fast); update_share_ewma(self.share_med, tid, g_shares, cfg.share_beta_med); update_share_ewma(self.share_slow, tid, g_shares, cfg.share_beta_slow)
                    self.last20_shares.setdefault(tid, deque(maxlen=20)).append(g_shares)
                for pr in self.team_rosters.get(tid, ()):
                    if pr not in played_pids and pr not in dnp_pids and (psr := self.players.get(pr)) is not None: psr.dnp_last = False
            if (g_stints := day_stints.get(gid)): all_day_stints.extend(g_stints)
            elif cfg.use_pre2019_game_od_fallback:
                self._ingest_game_od_fallback(h_rows, a_rows, t_h, t_a, h_pts, a_pts, 3.0 * (h3m - h3a * lg_3p), 3.0 * (a3m - a3a * lg_3p), poss, is_n, lg_ortg)
            if int(r.season_type) == 2:
                net_h = 100.0 * mh / poss
                for tid, pf, pa, nv, mv in ((ht, h_pts, a_pts, net_h, mh), (at, a_pts, h_pts, -net_h, -mh)):
                    vs = self._vol_state(tid); vs.nets.append(nv); vs.gp += 1; vs.raw_pts += pf; vs.raw_opp_pts += pa; vs.raw_poss += poss
                    if nv >= cfg.blowout_thresh_net: vs.blowout_w += 1
                    elif nv <= -cfg.blowout_thresh_net: vs.blowout_l += 1
                    if abs(mv) <= cfg.clutch_margin_thresh: vs.close_n += 1; vs.close_m_sum += mv; vs.close_w += 1 if mv > 0.0 else 0
        if all_day_stints: self._ingest_stints_batch(all_day_stints, lg_ortg, lg_3p)


def _prepare_od_pbox_by_date(games_df: pd.DataFrame, player_box_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], float], Dict[str, Dict[Tuple[str, str], List[Any]]]]:
    ordered = games_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if player_box_df.empty: return ordered, {}, {}
    dnp_all, mins_all = player_box_df["did_not_play"].astype(bool).to_numpy(), player_box_df["minutes"].to_numpy(dtype=np.float64)
    act_mask = (~dnp_all) & (mins_all > 0.0)
    tm_min_sum = {(str(k[0]), str(k[1])): float(v) for k, v in player_box_df.loc[act_mask].groupby(["game_id", "team_id"])["minutes"].sum().items()} if np.any(act_mask) else {}
    stat_mat = player_box_df[list(STAT_COLS)].to_numpy(dtype=np.float64)
    o_box, d_box = stat_mat @ W_OBPM_EMP2020, stat_mat @ W_DBPM_EMP2020
    st_all = player_box_df["starter"].astype(bool).to_numpy() if "starter" in player_box_df.columns else np.zeros(len(player_box_df), dtype=bool)
    dates, gids, tids = player_box_df["game_date"].astype(str).tolist(), player_box_df["game_id"].astype(str).tolist(), player_box_df["team_id"].astype(str).tolist()
    pids, pnames, poses = player_box_df["player_id"].astype(str).tolist(), player_box_df["player_name"].astype(str).tolist(), player_box_df["position"].astype(str).tolist()
    by_date: Dict[str, Dict[Tuple[str, str], List[Any]]] = {}
    for i in range(len(dates)):
        by_date.setdefault(dates[i], {}).setdefault((gids[i], tids[i]), []).append((pids[i], pnames[i], poses[i], float(mins_all[i]), float(o_box[i]), float(d_box[i]), bool(dnp_all[i]), bool(st_all[i])))
    return ordered, tm_min_sum, by_date


def _index_stints_by_date(stints_df: Optional[pd.DataFrame]) -> Dict[str, Dict[str, List[Any]]]:
    by_date: Dict[str, Dict[str, List[Any]]] = {}
    if stints_df is not None and not stints_df.empty:
        for r in stints_df.itertuples(index=False): by_date.setdefault(str(r.game_date)[:10], {}).setdefault(str(r.game_id), []).append(r)
    return by_date


def compute_pit_stint_rapm_features(
    games_df: pd.DataFrame, player_box_df: pd.DataFrame, stints_df: Optional[pd.DataFrame] = None,
    *, config: Optional[StintRAPMConfig] = None, target_season_types: Sequence[int] = (2,),
) -> pd.DataFrame:
    """Compute strictly PIT (`game_date < d`) 5v5 Stint O/D-RAPM, Continuity & Volatility features."""
    cfg = config or StintRAPMConfig()
    if stints_df is None: stints_df, _ = build_or_load_pbp_stints(games_df, player_box_df)
    ordered, tm_min_sum, pb_by_date = _prepare_od_pbox_by_date(games_df, player_box_df)
    st_by_date, target_st, engine, records = _index_stints_by_date(stints_df), set(int(x) for x in target_season_types), _PITStintRAPMEngine(cfg), []
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str, day_rows = str(game_date)[:10], list(grp.itertuples(index=False))
        engine.advance_date_before_emit(max(int(r.season) for r in day_rows), iso_date_ordinal(date_str))
        for r in day_rows:
            if int(r.season_type) not in target_st: continue
            s, gid, ht, at, po_g1 = int(r.season), str(r.game_id), str(r.home_team), str(r.away_team), int(r.season_type) == 3
            hs, _ = engine.snapshot_team(s, ht, playoff_g1_mode=po_g1); as_, _ = engine.snapshot_team(s, at, playoff_g1_mode=po_g1)
            ew = math.exp(-min(hs["gp"], as_["gp"]) / cfg.early_prior_decay_gp)
            rec: Dict[str, Any] = {"game_id": gid, "season": s, "game_date": date_str, "season_type": int(r.season_type), "home_team": ht, "away_team": at, "home_prior_cont": hs["prior_cont"], "away_prior_cont": as_["prior_cont"]}
            for sk in _DIFF_KEYS: rec[f"{sk}_diff"] = hs[sk] - as_[sk]
            rec["cont_early_prior_diff"] = ew * (hs["prior_cont"] * hs["team_prior_net"] - as_["prior_cont"] * as_["team_prior_net"])
            rec["turnover_early_rapm_diff"] = ew * ((1.0 - hs["prior_cont"]) * hs["stint_rapm_roster"] - (1.0 - as_["prior_cont"]) * as_["stint_rapm_roster"])
            records.append(rec)
        engine.ingest_date(day_rows, pb_by_date.get(date_str, {}), tm_min_sum, st_by_date.get(date_str, {}))
    return pd.DataFrame(records)


def export_latest_team_stint_rapm(
    season: int = 2027, *, games_df: Optional[pd.DataFrame] = None, player_box_df: Optional[pd.DataFrame] = None,
    stints_df: Optional[pd.DataFrame] = None, as_of_date: Optional[str] = None,
    injuries_by_team: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    config: Optional[StintRAPMConfig] = None, raw_dir: Path = RAW_DATA_DIR,
) -> Dict[str, Dict[str, Any]]:
    """Export live per-team Stint O/D-RAPM, Continuity & Volatility scalars with zero train/serve skew."""
    cfg = config or StintRAPMConfig()
    if games_df is None: games_df = pd.read_parquet(raw_dir / "canonical_games.parquet")
    if player_box_df is None: player_box_df = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    if stints_df is None: stints_df, _ = build_or_load_pbp_stints(games_df, player_box_df, raw_dir=raw_dir)
    if as_of_date is not None:
        cut = str(as_of_date)[:10]
        g_sub, p_sub, s_sub = games_df[games_df["game_date"].astype(str).str[:10] < cut].copy(), player_box_df[player_box_df["game_date"].astype(str).str[:10] < cut].copy(), stints_df[stints_df["game_date"].astype(str).str[:10] < cut].copy()
    else: g_sub, p_sub, s_sub = games_df, player_box_df, stints_df
    ordered, tm_min_sum, pb_by_date = _prepare_od_pbox_by_date(g_sub, p_sub)
    st_by_date, engine, last_ord = _index_stints_by_date(s_sub), _PITStintRAPMEngine(cfg), 0
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str, day_rows = str(game_date)[:10], list(grp.itertuples(index=False))
        last_ord = iso_date_ordinal(date_str)
        engine.advance_date_before_emit(max(int(r.season) for r in day_rows), last_ord, allow_solve=False)
        engine.ingest_date(day_rows, pb_by_date.get(date_str, {}), tm_min_sum, st_by_date.get(date_str, {}))
    engine.advance_date_before_emit(season, iso_date_ordinal(as_of_date) if as_of_date is not None else last_ord, allow_solve=False)
    engine.solve_od_rapm()
    out: Dict[str, Dict[str, Any]] = {}
    for tid in sorted(engine.team_rosters):
        snap, roster = engine.snapshot_team(season, tid, live_injuries=(injuries_by_team.get(tid, []) if injuries_by_team is not None else None))
        out[tid] = {k: round(float(v), 4) for k, v in snap.items()}; out[tid]["roster"] = roster
    return out
