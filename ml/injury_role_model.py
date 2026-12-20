"""Strictly Point-in-Time (PIT) NBA Role-Aware Nonlinear Injury & Usage Model (`v5`).

Every feature emitted for a game on date `d` uses ONLY completed games and box
scores strictly before `d` (`game_date < d`), enforced structurally by a lockstep
chronological state machine pairing `ml.player_impact._PITPlayerImpactEngine`
(Bayesian Joint-RAPM + Empirical Box BPM) with per-player role, usage, rim-anchor,
B2B/rest recovery, recent workload, and return-from-injury rust trackers.

NBA-specific physics modeled strictly PIT (every diff is strictly odd `home - away`):
  - Primary Creator / Ball-Handler Bottleneck (`creator_out_diff`, `creator_out_conf_diff`)
  - Rim-Protector / Anchor Big Bottleneck (`rim_anchor_out_diff`, `rim_share_out_diff`)
  - Multi-Starter Super-Linear Compounding (`multi_star_out_nl_diff`, `multi_star_excess_diff`)
  - B2B & Calendar-Rest Star Load-Management, Bounceback & Fatigue
    (`b2b_bounceback_par_diff`, `rest_bounceback_par_diff`, `b2b_star_rest_diff`,
     `b2b_heavy_min_diff`, `b2b_ot_fatigue_diff`, `three_in_four_star_diff`,
     `b2b_load_mgmt_par_diff`, `star_7d_workload_diff`, `b2b_away_rest_diff`)
  - Return-From-Injury Minutes/Efficiency Rust (`return_rust_diff`)
  - Live serving parity via `export_latest_team_injury_roles(season=2027, injuries_by_team=...)`
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from ml.player_impact import PlayerImpactConfig, _PITPlayerImpactEngine
from ml.player_impact_helpers import (
    INJURY_WEIGHTS,
    absence_probability,
    expected_player_mpg,
    iso_date_ordinal,
    prepare_pbox_by_date,
    resolve_live_injury_map,
)

__all__ = [
    "InjuryRoleConfig",
    "ROLE_INJURY_FEATURES",
    "compute_pit_injury_roles",
    "export_latest_team_injury_roles",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"

ROLE_INJURY_FEATURES: Tuple[str, ...] = (
    "creator_out_diff", "creator_share_out_diff", "creator_out_conf_diff",
    "rim_anchor_out_diff", "rim_share_out_diff", "rim_anchor_out_conf_diff",
    "multi_star_out_nl_diff", "multi_star_excess_diff", "multi_star_nl_conf_diff",
    "starters_out_cnt_diff", "rot_exhaust_diff", "usage_void_diff",
    "b2b_star_rest_diff", "b2b_load_mgmt_par_diff", "b2b_bounceback_par_diff",
    "rest_bounceback_par_diff", "b2b_heavy_min_diff", "b2b_ot_fatigue_diff",
    "three_in_four_star_diff", "star_7d_workload_diff", "b2b_away_rest_diff",
    "return_rust_diff", "b2b_adj_missing_par_diff", "b2b_adj_active_par_diff",
)

_TEAM_SNAP_KEYS: Tuple[str, ...] = tuple(f[:-5] for f in ROLE_INJURY_FEATURES if f != "b2b_away_rest_diff")


@dataclass(frozen=True)
class InjuryRoleConfig:
    """Hyperparameters for strictly PIT NBA role-aware nonlinear injury physics."""

    prior_season_decay: float = 0.70
    prior_max_eff_min: float = 1800.0
    within_season_decay: float = 0.995
    role_shrink_min: float = 300.0
    prior_ast_p36: float = 3.0
    prior_usg_p36: float = 16.0
    prior_blk_p36: float = 0.65
    prior_drb_p36: float = 5.0
    bottleneck_amp: float = 2.5
    multi_star_exponent: float = 1.35
    rot_exhaust_min_thresh: float = 32.0
    b2b_miss1_prob: float = 0.325
    rest2_miss1_scale: float = 0.88
    rest3_miss1_scale: float = 0.72
    b2b_sit_prior_rate: float = 0.105
    b2b_sit_prior_n: float = 10.0
    b2b_season_carry: float = 0.85
    rust_min_missed: int = 5
    rust_min_mpg: float = 20.0
    rust_min_par: float = 0.9


class _RoleStats:
    __slots__ = (
        "r_min", "eff_ast", "eff_usg", "eff_blk", "eff_drb",
        "b2b_opps", "b2b_sits", "first_season", "recent_mins",
    )

    def __init__(self, first_season: int) -> None:
        self.r_min = self.eff_ast = self.eff_usg = self.eff_blk = self.eff_drb = 0.0
        self.b2b_opps = self.b2b_sits = 0.0
        self.first_season = first_season
        self.recent_mins: Deque[Tuple[int, float]] = deque(maxlen=12)


def _coarse_pos(pos: str) -> str:
    p = str(pos or "").strip().upper()
    if p == "C":
        return "C"
    return "F" if (p in {"PF", "SF", "F"} or p.startswith("F")) else "G"


def _prepare_role_box_by_date(
    player_box_df: pd.DataFrame,
) -> Dict[str, Dict[Tuple[str, str], Dict[str, Tuple[float, float, float, float, float, bool, bool]]]]:
    if player_box_df.empty:
        return {}
    dates = player_box_df["game_date"].astype(str).tolist()
    gids = player_box_df["game_id"].astype(str).tolist()
    tids = player_box_df["team_id"].astype(str).tolist()
    pids = player_box_df["player_id"].astype(str).tolist()
    mins = player_box_df["minutes"].to_numpy(dtype=np.float64)
    ast = player_box_df["ast"].to_numpy(dtype=np.float64)
    usg = (
        player_box_df["fga"].to_numpy(dtype=np.float64)
        + 0.44 * player_box_df["fta"].to_numpy(dtype=np.float64)
        + player_box_df["tov"].to_numpy(dtype=np.float64)
    )
    blk = player_box_df["blk"].to_numpy(dtype=np.float64)
    drb = player_box_df["drb"].to_numpy(dtype=np.float64)
    dnp = player_box_df["did_not_play"].astype(bool).to_numpy()
    st = (
        player_box_df["starter"].astype(bool).to_numpy()
        if "starter" in player_box_df.columns
        else np.zeros(len(player_box_df), dtype=bool)
    )
    out: Dict[str, Dict[Tuple[str, str], Dict[str, Tuple[float, float, float, float, float, bool, bool]]]] = {}
    for i in range(len(dates)):
        out.setdefault(dates[i], {}).setdefault((gids[i], tids[i]), {})[pids[i]] = (
            float(mins[i]), float(ast[i]), float(usg[i]), float(blk[i]), float(drb[i]), bool(dnp[i]), bool(st[i]),
        )
    return out


class _PITInjuryRoleEngine:
    """Chronological lockstep state machine for PIT BPM/PAR + role-aware injury physics."""

    def __init__(
        self,
        role_cfg: Optional[InjuryRoleConfig] = None,
        par_cfg: Optional[PlayerImpactConfig] = None,
    ) -> None:
        self.rcfg = role_cfg or InjuryRoleConfig()
        self.pcfg = par_cfg or PlayerImpactConfig()
        self.par_engine = _PITPlayerImpactEngine(self.pcfg)
        self.role_stats: Dict[str, _RoleStats] = {}
        self.cur_season: Optional[int] = None
        self.team_last_ord: Dict[str, int] = {}
        self.team_recent_ords: Dict[str, Deque[int]] = {}
        self.team_prev_was_b2b: Dict[str, bool] = {}
        self.team_prev_was_ot: Dict[str, bool] = {}
        self.team_po_gp: Dict[Tuple[int, str], int] = {}

    def _role_rates(self, pid: str, pos: str) -> Tuple[float, float, float, float, float, float]:
        rc, rs = self.rcfg, self.role_stats.get(pid)
        m = rs.r_min if rs is not None else 0.0
        sh, denom = rc.role_shrink_min, m + rc.role_shrink_min
        ast36 = (36.0 * (rs.eff_ast if rs else 0.0) + sh * rc.prior_ast_p36) / denom
        usg36 = (36.0 * (rs.eff_usg if rs else 0.0) + sh * rc.prior_usg_p36) / denom
        blk36 = (36.0 * (rs.eff_blk if rs else 0.0) + sh * rc.prior_blk_p36) / denom
        drb36 = (36.0 * (rs.eff_drb if rs else 0.0) + sh * rc.prior_drb_p36) / denom
        creator_rate = max(0.0, (ast36 - 2.2) * 1.35 + (usg36 - 14.5) * 0.40)
        cpos = _coarse_pos(pos)
        pos_big = 1.0 if cpos == "C" else (0.45 if cpos == "F" else 0.0)
        rim_rate = (
            max(0.0, (blk36 - 0.35) * 2.2 + (drb36 - 4.0) * 0.45 + pos_big * 1.4)
            if (pos_big > 0.0 or blk36 >= 1.1) else 0.0
        )
        return ast36, usg36, blk36, drb36, creator_rate, rim_rate

    def _b2b_sit_prob(self, pid: str) -> float:
        rc, rs = self.rcfg, self.role_stats.get(pid)
        if rs is None or rs.b2b_opps <= 0.5:
            return rc.b2b_sit_prior_rate
        return float((rs.b2b_sits + rc.b2b_sit_prior_n * rc.b2b_sit_prior_rate) / (rs.b2b_opps + rc.b2b_sit_prior_n))

    def _recent_work(self, pid: str, d_ord: int) -> Tuple[float, float]:
        rs = self.role_stats.get(pid)
        if rs is None or not rs.recent_mins:
            return 0.0, 0.0
        prev_day = tot_7d = 0.0
        for g_ord, mn in rs.recent_mins:
            dt = d_ord - g_ord
            if dt == 1: prev_day += mn
            if 1 <= dt <= 7: tot_7d += mn
        return prev_day, tot_7d

    def advance_date_before_emit(self, max_season: int, d_ord: int) -> float:
        rc = self.rcfg
        if self.cur_season is None:
            self.cur_season = max_season
        elif max_season > self.cur_season:
            for rs in self.role_stats.values():
                if rs.r_min > 0.0:
                    dm = min(rs.r_min * rc.prior_season_decay, rc.prior_max_eff_min)
                    sc = dm / rs.r_min
                    rs.r_min, rs.eff_ast, rs.eff_usg, rs.eff_blk, rs.eff_drb = (
                        dm, rs.eff_ast * sc, rs.eff_usg * sc, rs.eff_blk * sc, rs.eff_drb * sc
                    )
                rs.b2b_opps *= rc.b2b_season_carry
                rs.b2b_sits *= rc.b2b_season_carry
                rs.recent_mins.clear()
            self.team_last_ord.clear()
            self.team_recent_ords.clear()
            self.team_prev_was_b2b.clear()
            self.team_prev_was_ot.clear()
            self.cur_season = max_season
        return self.par_engine.advance_date_before_emit(max_season, d_ord)

    def team_rest_context(self, tid: str, d_ord: int) -> Tuple[int, bool, bool, bool, bool]:
        """Return strictly PIT (rest_days, is_b2b, prev_was_b2b, is_3in4, prev_was_ot)."""
        prev = self.team_last_ord.get(tid)
        if prev is None:
            return 3, False, False, False, False
        rest_days = max(0, min(7, (d_ord - prev) - 1))
        rec = self.team_recent_ords.get(tid)
        is_3in4 = bool(rec and sum(1 for o in rec if 1 <= (d_ord - o) <= 3) >= 2)
        return rest_days, (rest_days == 0), self.team_prev_was_b2b.get(tid, False), is_3in4, self.team_prev_was_ot.get(tid, False)

    def snapshot_team_roles(
        self,
        season: int,
        tid: str,
        d_ord: int,
        lg_r36: float,
        *,
        is_b2b_override: Optional[bool] = None,
        live_injuries: Optional[List[Dict[str, Any]]] = None,
        confirmed_active_pids: Optional[Set[str]] = None,
        confirmed_starter_pids: Optional[Set[str]] = None,
        playoff_g1_mode: bool = False,
    ) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
        """Compute strictly PIT role-aware nonlinear injury & B2B load-management metrics."""
        pe, pcfg, rcfg = self.par_engine, self.pcfg, self.rcfg
        pids = pe.team_rosters.get(tid)
        if not pids:
            return {k: 0.0 for k in _TEAM_SNAP_KEYS}, []

        seq = pe.team_seq.get((season, tid), 0)
        pace_sc = pe._team_pace(season, tid) / 100.0
        rest_days, inf_b2b, prev_was_b2b, is_3in4, prev_was_ot = self.team_rest_context(tid, d_ord)
        is_b2b = inf_b2b if is_b2b_override is None else bool(is_b2b_override)

        use_conf = confirmed_active_pids is not None
        use_live = (not use_conf) and (live_injuries is not None)
        inj_by_pid, inj_by_name = resolve_live_injury_map(live_injuries) if use_live else ({}, {})

        entries: List[Dict[str, Any]] = []
        for pid in pids:
            ps = pe.players.get(pid)
            if ps is None:
                continue
            bpm = pe.player_bpm(ps, lg_r36)
            par_pm = max(0.0, bpm - pcfg.replacement_bpm) * pace_sc / 48.0
            if ps.last_s == season and ps.s_gp > 0:
                exp_m = expected_player_mpg(ps, pcfg)
                missed = max(0, seq - ps.last_seq)
                full_par = par_pm * exp_m
                st_rate = (ps.s_starts + 3.0 * ps.prior_st_rate) / (ps.s_gp + 3.0) if ps.prior_gp >= 10 else (ps.s_starts / ps.s_gp)
                elig = (ps.s_gp >= pcfg.min_rotation_gp and exp_m >= pcfg.min_rotation_mpg)
            elif seq < pcfg.early_carry_games and ps.prior_team == tid and ps.prior_gp >= 10:
                cw = 1.0 if seq == 0 else (pcfg.early_carry_decay ** seq)
                exp_m, missed, full_par, st_rate = ps.prior_mpg, seq, par_pm * ps.prior_mpg * cw, ps.prior_st_rate
                elig = exp_m >= pcfg.min_rotation_mpg
            else:
                continue

            ast36, usg36, blk36, drb36, cr_rate, rm_rate = self._role_rates(pid, ps.position)
            b2b_sit = self._b2b_sit_prob(pid)
            prev_day_m, mins_7d = self._recent_work(pid, d_ord)

            inj_status, inj_note = "Active", None
            p_abs_b2b_only = p_abs_v2 = p_abs_adj = 0.0
            if use_conf:
                if ps.last_s == season and ps.s_gp > 0:
                    is_act = pid in confirmed_active_pids
                    p_abs_v2 = p_abs_b2b_only = p_abs_adj = 0.0 if is_act else 1.0
                    if not is_act:
                        inj_status = "Out"
                else:
                    # Early-carry prior-season player who has not played this season:
                    # avoid falsely marking offseason departures as injured!
                    p_abs_v2 = p_abs_b2b_only = p_abs_adj = 0.0
            elif use_live:
                matched = inj_by_pid.get(ps.pid) or inj_by_name.get(ps.name.strip().lower())
                inj_status, inj_note = matched if matched is not None else ("Active", None)
                p_abs_v2 = p_abs_b2b_only = p_abs_adj = INJURY_WEIGHTS.get(inj_status, 0.0)
            else:
                p_abs_v2 = absence_probability(
                    missed, ps.dnp_last, ps.last_played_min, exp_m, ps.s_gp,
                    pcfg.use_dnp_curve, pcfg.use_midgame_exit, pcfg.max_injury_missed_games,
                )
                if playoff_g1_mode:
                    if missed <= 2: p_abs_v2 = min(p_abs_v2, 0.05)
                    elif missed == 3: p_abs_v2 = min(p_abs_v2, 0.30)
                    elif missed <= 6: p_abs_v2 = min(p_abs_v2, 0.75)
                p_abs_b2b_only = p_abs_v2
                if (not playoff_g1_mode) and missed == 1 and prev_was_b2b and (not is_b2b) and elig:
                    p_abs_b2b_only = min(p_abs_v2, rcfg.b2b_miss1_prob)
                p_abs_adj = p_abs_b2b_only
                if (not playoff_g1_mode) and missed == 1 and (not prev_was_b2b) and elig:
                    if rest_days >= 3: p_abs_adj = p_abs_b2b_only * rcfg.rest3_miss1_scale
                    elif rest_days == 2: p_abs_adj = p_abs_b2b_only * rcfg.rest2_miss1_scale
                if (not playoff_g1_mode) and missed == 0 and is_b2b and elig:
                    p_abs_adj = min(0.85, p_abs_adj + max(0.0, b2b_sit - rcfg.b2b_sit_prior_rate))

            if use_live:
                rw = 1.0 if elig else 0.0
            elif elig and missed <= pcfg.max_injury_missed_games:
                rw = 1.0 if missed <= 12 else max(0.25, 1.0 - 0.05 * (missed - 12))
            else:
                rw = 0.0
            mw_v2, mw_b2b, mw_adj = p_abs_v2 * rw, p_abs_b2b_only * rw, p_abs_adj * rw
            mw_conf = mw_adj if (use_conf or use_live or missed >= 2) else 0.0

            rust_val = 0.0
            if exp_m >= rcfg.rust_min_mpg and (full_par >= rcfg.rust_min_par or usg36 >= 18.0):
                u_sc = 0.5 + 0.5 * min(2.0, usg36 / 20.0)
                if use_conf and (pid in confirmed_active_pids) and missed >= rcfg.rust_min_missed:
                    rust_val = full_par * u_sc * 1.25 * min(1.5, missed / 8.0)
                elif use_live and inj_status == "Active" and missed >= rcfg.rust_min_missed:
                    rust_val = full_par * u_sc * 1.15 * min(1.5, missed / 8.0)
                elif (not use_conf) and missed == 0 and ps.prev_missed >= rcfg.rust_min_missed and ps.games_back in (1, 2):
                    r_dec = 1.0 if ps.games_back == 1 else 0.50
                    ramp = 1.35 if (ps.games_back == 1 and 0.0 < ps.last_played_min < 0.80 * exp_m) else 1.0
                    rust_val = full_par * u_sc * r_dec * ramp * min(1.5, ps.prev_missed / 8.0)

            entries.append({
                "player_id": pid, "name": ps.name, "team_id": tid, "position": ps.position,
                "coarse_pos": _coarse_pos(ps.position), "gp": ps.s_gp, "mpg": exp_m,
                "bpm_pit": bpm, "full_par": full_par, "st_rate": st_rate,
                "missed_streak": missed, "games_back": ps.games_back,
                "p_abs_adj": p_abs_adj, "mw_v2": mw_v2, "mw_b2b": mw_b2b, "mw_adj": mw_adj, "mw_conf": mw_conf,
                "elig": elig, "ast_p36": ast36, "usg_p36": usg36, "blk_p36": blk36, "drb_p36": drb36,
                "creator_vol": exp_m * cr_rate / 36.0, "rim_vol": exp_m * rm_rate / 36.0,
                "usg_vol": exp_m * usg36 / 36.0, "b2b_sit_rate": b2b_sit,
                "prev_day_mins": prev_day_m, "mins_last_7d": mins_7d, "rust_val": rust_val,
                "injury_status": inj_status, "injury_note": inj_note,
            })

        if not entries:
            return {k: 0.0 for k in _TEAM_SNAP_KEYS}, []

        entries.sort(key=lambda e: (e["full_par"], e["mpg"]), reverse=True)
        top15 = entries[: pcfg.max_roster_size]
        st_ranked = sorted(top15, key=lambda e: e["mpg"] * (0.5 + e["st_rate"]), reverse=True)
        starter_pids = {e["player_id"] for e in st_ranked[:5] if e["mpg"] >= 14.0}
        _ = confirmed_starter_pids

        # 1. Primary Creator Bottleneck (all + high-confidence missed>=2)
        tot_cr = max(1.0, sum(e["creator_vol"] for e in top15))
        miss_cr_sh = sum(e["mw_adj"] * e["creator_vol"] for e in top15) / tot_cr
        miss_cr_sh_c = sum(e["mw_conf"] * e["creator_vol"] for e in top15) / tot_cr
        creator_out = sum(e["mw_adj"] * e["full_par"] * (e["creator_vol"] / tot_cr) for e in top15) * (1.0 + rcfg.bottleneck_amp * miss_cr_sh)
        creator_out_c = sum(e["mw_conf"] * e["full_par"] * (e["creator_vol"] / tot_cr) for e in top15) * (1.0 + rcfg.bottleneck_amp * miss_cr_sh_c)

        # 2. Rim-Protector / Anchor Big Bottleneck (defensive-anchor weighted by minutes + rim share)
        tot_rm = max(1.0, sum(e["rim_vol"] for e in top15))
        miss_rm_sh = sum(e["mw_adj"] * e["rim_vol"] for e in top15) / tot_rm
        miss_rm_sh_c = sum(e["mw_conf"] * e["rim_vol"] for e in top15) / tot_rm
        rim_out = sum(e["mw_adj"] * (e["mpg"] / 32.0) * (e["rim_vol"] / tot_rm) for e in top15) * (1.0 + rcfg.bottleneck_amp * miss_rm_sh)
        rim_out_c = sum(e["mw_conf"] * (e["mpg"] / 32.0) * (e["rim_vol"] / tot_rm) for e in top15) * (1.0 + rcfg.bottleneck_amp * miss_rm_sh_c)

        # 3. Multi-Starter Super-Linear Compounding & Replacement Exhaustion
        miss_st_par = sum(e["mw_adj"] * e["full_par"] for e in top15 if e["player_id"] in starter_pids)
        miss_st_par_c = sum(e["mw_conf"] * e["full_par"] for e in top15 if e["player_id"] in starter_pids)
        n_st_out = sum(e["mw_adj"] for e in top15 if e["player_id"] in starter_pids)
        multi_nl = (miss_st_par ** rcfg.multi_star_exponent) if miss_st_par > 0.0 else 0.0
        multi_nl_c = (miss_st_par_c ** rcfg.multi_star_exponent) if miss_st_par_c > 0.0 else 0.0
        multi_exc = max(0.0, multi_nl - miss_st_par)
        rot_exh = max(0.0, sum(e["mw_adj"] * e["mpg"] for e in top15 if e["elig"]) - rcfg.rot_exhaust_min_thresh) / 48.0

        # 4. Usage Redistribution Void
        tot_usg = max(1.0, sum(e["usg_vol"] for e in top15))
        usage_void = sum(e["mw_adj"] * e["usg_vol"] for e in top15) / tot_usg

        # 5. B2B & Calendar-Rest Star Load-Management, Bounceback & Fatigue
        by_act = sorted(top15, key=lambda e: e["full_par"] * (1.0 - e["p_abs_adj"]), reverse=True)
        top2_act = sum(e["full_par"] * (1.0 - e["p_abs_adj"]) for e in by_act[:2])
        b2b_f = 1.0 if is_b2b else 0.0
        miss_v2 = sum(e["mw_v2"] * e["full_par"] for e in top15)
        miss_b2b = sum(e["mw_b2b"] * e["full_par"] for e in top15)
        miss_adj = sum(e["mw_adj"] * e["full_par"] for e in top15)
        act_adj = sum(e["full_par"] * (1.0 - e["p_abs_adj"]) for e in top15)

        b2b_load_mgmt = b2b_f * sum(
            max(0.0, e["b2b_sit_rate"] - rcfg.b2b_sit_prior_rate) * e["full_par"]
            for e in top15 if e["missed_streak"] == 0 and e["elig"]
        )
        b2b_bounce = max(0.0, miss_v2 - miss_b2b) if (prev_was_b2b and not is_b2b) else 0.0
        rest_bounce = max(0.0, miss_v2 - miss_adj) if (not is_b2b) else 0.0
        b2b_heavy = b2b_f * sum(max(0.0, e["prev_day_mins"] - 32.0) * (0.4 + e["full_par"] / 5.0) for e in by_act[:3])
        b2b_ot = (1.0 if (is_b2b and prev_was_ot) else 0.0) * (0.5 + 0.1 * top2_act)
        three_in_4_star = (1.0 if is_3in4 else 0.0) * top2_act
        star_7d = sum(max(0.0, e["mins_last_7d"] - 105.0) * (0.4 + e["full_par"] / 5.0) for e in by_act[:3])

        snap = {
            "creator_out": float(creator_out), "creator_share_out": float(miss_cr_sh),
            "creator_out_conf": float(creator_out_c),
            "rim_anchor_out": float(rim_out), "rim_share_out": float(miss_rm_sh),
            "rim_anchor_out_conf": float(rim_out_c),
            "multi_star_out_nl": float(multi_nl), "multi_star_excess": float(multi_exc),
            "multi_star_nl_conf": float(multi_nl_c), "starters_out_cnt": float(n_st_out),
            "rot_exhaust": float(rot_exh), "usage_void": float(usage_void),
            "b2b_star_rest": float(b2b_f * top2_act), "b2b_load_mgmt_par": float(b2b_load_mgmt),
            "b2b_bounceback_par": float(b2b_bounce), "rest_bounceback_par": float(rest_bounce),
            "b2b_heavy_min": float(b2b_heavy), "b2b_ot_fatigue": float(b2b_ot),
            "three_in_four_star": float(three_in_4_star), "star_7d_workload": float(star_7d),
            "return_rust": float(sum(e["rust_val"] for e in top15)),
            "b2b_adj_missing_par": float(miss_adj), "b2b_adj_active_par": float(act_adj),
        }

        top_cr_pid = max(top15, key=lambda e: e["creator_vol"])["player_id"]
        top_rm_pid = max(top15, key=lambda e: e["rim_vol"])["player_id"]
        roster_out = [
            {
                "player_id": e["player_id"], "name": e["name"], "team_id": tid,
                "position": e["position"], "coarse_pos": e["coarse_pos"], "gp": e["gp"],
                "mpg": round(e["mpg"], 1), "bpm_pit": round(e["bpm_pit"], 2), "par_pts": round(e["full_par"], 2),
                "starter_role": e["player_id"] in starter_pids,
                "is_primary_creator": e["player_id"] == top_cr_pid,
                "is_rim_anchor": e["player_id"] == top_rm_pid and e["rim_vol"] > 0.5,
                "ast_p36": round(e["ast_p36"], 2), "usg_p36": round(e["usg_p36"], 2),
                "blk_p36": round(e["blk_p36"], 2), "drb_p36": round(e["drb_p36"], 2),
                "b2b_sit_rate": round(e["b2b_sit_rate"], 3), "mins_last_7d": round(e["mins_last_7d"], 1),
                "missed_streak": e["missed_streak"], "games_back": e["games_back"],
                "p_abs_adj": round(e["p_abs_adj"], 3), "return_rust": round(e["rust_val"], 3),
                "injury_status": e["injury_status"], "injury_note": e["injury_note"],
            }
            for e in top15
        ]
        return snap, roster_out

    def ingest_date(
        self,
        date_str: str,
        d_ord: int,
        day_rows: List[Any],
        day_pb: Dict[Tuple[str, str], List[Tuple[str, str, str, float, float, float, bool, bool]]],
        day_role_pb: Dict[Tuple[str, str], Dict[str, Tuple[float, float, float, float, float, bool, bool]]],
        tm_min_sum: Dict[Tuple[str, str], float],
        lg_r36: float,
    ) -> None:
        rc, pe = self.rcfg, self.par_engine
        for r in day_rows:
            s, gid, ht, at = int(r.season), str(r.game_id), str(r.home_team), str(r.away_team)
            poss = float(np.clip(0.5 * (float(r.home_poss_est) + float(r.away_poss_est)), 60.0, 150.0))
            st_type = int(r.season_type)
            for tid in (ht, at):
                _, is_b2b_now, _, _, _ = self.team_rest_context(tid, d_ord)
                t_len = max(48.0, tm_min_sum.get((gid, tid), 240.0) / 5.0)
                pnorm = (100.0 / poss) * (t_len / 48.0)
                rmap = day_role_pb.get((gid, tid), {})
                played = {pid for pid, tup in rmap.items() if (not tup[5] and tup[0] > 0.0)}
                if st_type == 2 and is_b2b_now:
                    c_seq = pe.team_seq.get((s, tid), 0)
                    for pid in pe.team_rosters.get(tid, ()):
                        ps0 = pe.players.get(pid)
                        if ps0 is not None and ps0.last_s == s and ps0.s_gp >= 5 and (c_seq - ps0.last_seq) == 0:
                            rs0 = self.role_stats.setdefault(pid, _RoleStats(s))
                            rs0.b2b_opps += 1.0
                            if pid not in played:
                                rs0.b2b_sits += 1.0
                dec = rc.within_season_decay
                for pid, (mn, ast, usg, blk, drb, is_dnp, _is_st) in rmap.items():
                    if is_dnp or mn <= 0.0:
                        continue
                    rs = self.role_stats.setdefault(pid, _RoleStats(s))
                    rs.r_min = rs.r_min * dec + mn
                    rs.eff_ast = rs.eff_ast * dec + ast * pnorm
                    rs.eff_usg = rs.eff_usg * dec + usg * pnorm
                    rs.eff_blk = rs.eff_blk * dec + blk * pnorm
                    rs.eff_drb = rs.eff_drb * dec + drb * pnorm
                    rs.recent_mins.append((d_ord, mn))
                self.team_prev_was_b2b[tid] = is_b2b_now
                self.team_prev_was_ot[tid] = t_len >= 51.5
                self.team_last_ord[tid] = d_ord
                self.team_recent_ords.setdefault(tid, deque(maxlen=6)).append(d_ord)
                if st_type == 3:
                    self.team_po_gp[(s, tid)] = self.team_po_gp.get((s, tid), 0) + 1
        pe.ingest_date(date_str, day_rows, day_pb, tm_min_sum, lg_r36)


def compute_pit_injury_roles(
    games_df: pd.DataFrame,
    player_box_df: pd.DataFrame,
    *,
    config: Optional[InjuryRoleConfig] = None,
    player_config: Optional[PlayerImpactConfig] = None,
    target_season_type: Optional[int] = 2,
    pretip_lineup_diag: bool = False,
) -> pd.DataFrame:
    """Compute strictly PIT (`game_date < d`) NBA role-aware nonlinear injury & B2B features."""
    rcfg, pcfg = config or InjuryRoleConfig(), player_config or PlayerImpactConfig()
    ordered, tm_min_sum, by_date = prepare_pbox_by_date(games_df, player_box_df, use_emp_box=pcfg.use_emp_box_weights)
    role_by_date = _prepare_role_box_by_date(player_box_df)
    engine = _PITInjuryRoleEngine(rcfg, pcfg)
    records: List[Dict[str, Any]] = []

    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str, d_ord = str(game_date), iso_date_ordinal(str(game_date))
        day_rows = list(grp.itertuples(index=False))
        lg_r36 = engine.advance_date_before_emit(max(int(r.season) for r in day_rows), d_ord)
        day_role_pb = role_by_date.get(date_str, {})

        for r in day_rows:
            st_type = int(r.season_type)
            if target_season_type is not None and st_type != target_season_type:
                continue
            s, gid, ht, at = int(r.season), str(r.game_id), str(r.home_team), str(r.away_team)
            h_rest, h_b2b, _, _, _ = engine.team_rest_context(ht, d_ord)
            a_rest, a_b2b, _, _, _ = engine.team_rest_context(at, d_ord)
            rest_diff = float(max(-3, min(3, h_rest - a_rest)))
            h_g1 = (st_type == 3) and (engine.team_po_gp.get((s, ht), 0) == 0)
            a_g1 = (st_type == 3) and (engine.team_po_gp.get((s, at), 0) == 0)

            h_act = a_act = h_st = a_st = None
            if pretip_lineup_diag:
                if h_rm := day_role_pb.get((gid, ht), {}):
                    h_act = {pid for pid, t in h_rm.items() if (not t[5] and t[0] > 0.0)}
                    h_st = {pid for pid, t in h_rm.items() if t[6]}
                if a_rm := day_role_pb.get((gid, at), {}):
                    a_act = {pid for pid, t in a_rm.items() if (not t[5] and t[0] > 0.0)}
                    a_st = {pid for pid, t in a_rm.items() if t[6]}

            hs, _ = engine.snapshot_team_roles(s, ht, d_ord, lg_r36, confirmed_active_pids=h_act, confirmed_starter_pids=h_st, playoff_g1_mode=h_g1)
            as_, _ = engine.snapshot_team_roles(s, at, d_ord, lg_r36, confirmed_active_pids=a_act, confirmed_starter_pids=a_st, playoff_g1_mode=a_g1)
            rec: Dict[str, Any] = {
                "game_id": gid, "season": s, "game_date": date_str, "season_type": st_type,
                "home_team": ht, "away_team": at,
                **{f"{k}_diff": hs[k] - as_[k] for k in _TEAM_SNAP_KEYS},
                "b2b_away_rest_diff": ((1.0 if h_b2b else 0.0) * max(0.0, -rest_diff)) - ((1.0 if a_b2b else 0.0) * max(0.0, rest_diff)),
            }
            records.append(rec)

        engine.ingest_date(date_str, d_ord, day_rows, by_date.get(date_str, {}), day_role_pb, tm_min_sum, lg_r36)
    return pd.DataFrame(records)


def export_latest_team_injury_roles(
    season: int = 2027,
    *,
    injuries_by_team: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    confirmed_active_by_team: Optional[Dict[str, Set[str]]] = None,
    confirmed_starters_by_team: Optional[Dict[str, Set[str]]] = None,
    team_is_b2b: Optional[Dict[str, bool]] = None,
    as_of_date: Optional[str] = None,
    games_df: Optional[pd.DataFrame] = None,
    player_box_df: Optional[pd.DataFrame] = None,
    config: Optional[InjuryRoleConfig] = None,
    player_config: Optional[PlayerImpactConfig] = None,
) -> Dict[str, Dict[str, Any]]:
    """Export exact live per-team role-aware injury scalars & role rosters (zero train/serve skew)."""
    g_df = games_df if games_df is not None else pd.read_parquet(RAW_DATA_DIR / "canonical_games.parquet")
    p_df = player_box_df if player_box_df is not None else pd.read_parquet(RAW_DATA_DIR / "canonical_player_box.parquet")
    if as_of_date is not None:
        g_df = g_df[g_df["game_date"].astype(str) < str(as_of_date)].copy()
        p_df = p_df[p_df["game_date"].astype(str) < str(as_of_date)].copy()

    rcfg, pcfg = config or InjuryRoleConfig(), player_config or PlayerImpactConfig()
    ordered, tm_min_sum, by_date = prepare_pbox_by_date(g_df, p_df, use_emp_box=pcfg.use_emp_box_weights)
    role_by_date = _prepare_role_box_by_date(p_df)
    engine = _PITInjuryRoleEngine(rcfg, pcfg)

    last_ord = 0
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str, last_ord = str(game_date), iso_date_ordinal(str(game_date))
        day_rows = list(grp.itertuples(index=False))
        lg_r36 = engine.advance_date_before_emit(max(int(r.season) for r in day_rows), last_ord)
        engine.ingest_date(date_str, last_ord, day_rows, by_date.get(date_str, {}), role_by_date.get(date_str, {}), tm_min_sum, lg_r36)

    target_ord = iso_date_ordinal(as_of_date) if as_of_date is not None else (last_ord + 1)
    lg_r36 = engine.advance_date_before_emit(season, target_ord)
    engine.par_engine.solve_rapm(lg_r36)

    out: Dict[str, Dict[str, Any]] = {}
    for tid in sorted(engine.par_engine.team_rosters):
        snap, roster_rows = engine.snapshot_team_roles(
            season, tid, target_ord, lg_r36,
            is_b2b_override=(team_is_b2b.get(tid) if team_is_b2b is not None else None),
            live_injuries=(injuries_by_team.get(tid, []) if injuries_by_team is not None else None),
            confirmed_active_pids=(confirmed_active_by_team.get(tid) if confirmed_active_by_team is not None else None),
            confirmed_starter_pids=(confirmed_starters_by_team.get(tid) if confirmed_starters_by_team is not None else None),
        )
        out[tid] = {**{k: round(v, 5) for k, v in snap.items()}, "roster": roster_rows}
    return out
