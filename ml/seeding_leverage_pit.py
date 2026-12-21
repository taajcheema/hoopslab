"""Strictly Point-in-Time (PIT) NBA Conference Standings, Seeding-Leverage & Rest-Lock Engine (`v8a`).

Targets the April / final-week residual cliff vs closing Vegas where mathematically locked
playoff/play-in seeds rest starters while desperate play-in / top-6 contenders play at playoff
intensity, and where bottom-lottery teams shut down stars after elimination.

Zero-leakage enforcement:
  - Every feature emitted for a game on date `d` uses ONLY completed games and player box
    scores strictly before `d` (`game_date < d`), enforced structurally by a two-phase
    chronological state machine (Phase 1: emit all games on `d`; Phase 2: ingest outcomes
    and box scores on `d`).
  - Handles Play-In era (`season >= 2021`: #1/#4/#6/#8/#10) vs pre-2021 (`#1/#4/#8`),
    the 2020 Orlando Bubble (exact PIT `gb8 <= 6.0` 22-team invite + 8 seeding games),
    the 2021 72-game shortened season, and excludes the 83rd NBA Cup Championship game
    (`season >= 2024`, team's 2nd December neutral game) from official standings W-L.
  - Every matchup feature is strictly antisymmetric (`f(A, B) == -f(B, A)`).
  - Pure-JSON live serving parity via `export_latest_team_seeding_v8(...)` and pure-stdlib
    `compute_seeding_matchup_features(home_snap, away_snap)`.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_TEAM_MAP_PATH = REPO_ROOT / "data" / "team_map.json"
DEFAULT_SEEDING_CACHE_PATH = RAW_DATA_DIR / "pit_seeding_v8.parquet"

_SQRT_2 = math.sqrt(2.0)
_W_BOX_EMP2020 = np.array(
    [0.59, 0.08, 0.15, 0.36, 0.71, 0.26, 0.33, -0.07, -0.59, -0.30, -0.69, -0.22],
    dtype=np.float64,
)
_BOX_STAT_COLS: Tuple[str, ...] = (
    "pts", "orb", "drb", "ast", "stl", "blk", "fg3m", "fg3a", "fga", "fta", "tov", "pf",
)

SEEDING_LEVERAGE_FEATURES: Tuple[str, ...] = (
    "playoff_elim_asym_diff",
    "elim_vs_live_diff",
    "clinched_seed_lock_diff",
    "math_seed_lock_diff",
    "math_tier_lock_f3_diff",
    "playin_cutline_urgency_diff",
    "playin_cutline_urgency_wide_diff",
    "late_rest_mode_diff",
    "late_rest_nonblowout_diff",
    "last1_star_rest_diff",
    "draft_lottery_tank_diff",
    "seed_lock_x_net_diff",
    "both_meaningless_net_diff",
    "desp_vs_lock_diff",
    "motivation_net_diff",
)

V8A_PRIMARY_REPLACEMENTS: Dict[str, str] = {"tank_diff": "elim_vs_live_diff"}
V8A_PRIMARY_ADDITIONS: Tuple[str, ...] = ("clinched_seed_lock_diff", "playin_cutline_urgency_diff")
V8A_PARSIMONIOUS_ADDITIONS: Tuple[str, ...] = ("motivation_net_diff",)
V8A_AUGMENT_ADDITIONS: Tuple[str, ...] = (
    "clinched_seed_lock_diff", "playin_cutline_urgency_diff", "both_meaningless_net_diff",
)

__all__ = [
    "DEFAULT_SEEDING_CACHE_PATH",
    "SEEDING_LEVERAGE_FEATURES",
    "SeedingLeverageConfig",
    "V8A_AUGMENT_ADDITIONS",
    "V8A_PARSIMONIOUS_ADDITIONS",
    "V8A_PRIMARY_ADDITIONS",
    "V8A_PRIMARY_REPLACEMENTS",
    "build_or_load_pit_seeding_v8",
    "compute_pit_seeding_leverage_features",
    "compute_seeding_matchup_features",
    "export_latest_team_seeding_v8",
    "load_conference_map",
    "verify_seeding_zero_leakage",
]


@dataclass(frozen=True)
class SeedingLeverageConfig:
    """Hyperparameters for strictly PIT standings, seeding-leverage & star rest-mode engine."""

    rest_min_threshold: float = 24.0
    rest_window_games: int = 5
    rest_rem_gate: int = 17
    last1_rem_gate: int = 8
    blowout_margin_cutoff: float = 14.0
    star_min_season_gp: int = 15
    star_min_season_mpg: float = 22.0
    star_max_stale_games: int = 20
    star_late_active_gp: int = 38
    lock_cushion_gb: float = 4.0
    lock_cushion_rem: int = 6
    elim_eff_buffer_gb: float = 1.5
    bpm_shrink_min: float = 400.0
    bpm_prior: float = -2.6
    bpm_scale: float = 0.72
    prior_season_decay: float = 0.70
    prior_max_eff_min: float = 1800.0
    within_season_decay: float = 0.995


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / _SQRT_2))


def _parse_iso_date(date_str: str) -> date:
    return date.fromisoformat(str(date_str)[:10])


def load_conference_map(team_map: Optional[Mapping[str, Any]] = None) -> Dict[str, str]:
    """Return `{team_slug: 'East' | 'West'}` from a team_map dict or `data/team_map.json`."""
    raw = json.loads(DEFAULT_TEAM_MAP_PATH.read_text(encoding="utf-8")) if team_map is None else team_map
    teams_dict = raw.get("teams", raw) if isinstance(raw, Mapping) else {}
    return {
        str(slug).lower(): str(info["conf"])
        for slug, info in teams_dict.items()
        if isinstance(info, Mapping) and "conf" in info
    }


class _LitePlayerState:
    __slots__ = ("pid", "tid", "last_s", "eff_min", "eff_box", "eff_pm", "s_gp", "s_min", "last_team_seq")

    def __init__(self, pid: str, tid: str, season: int) -> None:
        self.pid, self.tid, self.last_s = pid, tid, season
        self.eff_min = self.eff_box = self.eff_pm = self.s_min = 0.0
        self.s_gp, self.last_team_seq = 0, -1


def _index_pbox_by_date(
    player_box_df: pd.DataFrame,
) -> Dict[str, Dict[Tuple[str, str], List[Tuple[str, float, float, float, bool]]]]:
    """Pre-index regular-season box rows by `game_date -> (game_id, team_id) -> [(pid, min, raw_box, pm, dnp)]`."""
    sub = player_box_df[player_box_df["season_type"] == 2]
    if sub.empty:
        return {}
    dates = sub["game_date"].astype(str).str[:10].tolist()
    gids = sub["game_id"].astype(str).tolist()
    tids = sub["team_id"].astype(str).str.lower().tolist()
    pids = sub["player_id"].astype(str).tolist()
    mins = sub["minutes"].to_numpy(dtype=np.float64)
    pms = sub["plus_minus"].to_numpy(dtype=np.float64)
    dnps = sub["did_not_play"].astype(bool).tolist()
    raw_box = sub[list(_BOX_STAT_COLS)].to_numpy(dtype=np.float64) @ _W_BOX_EMP2020

    by_date: Dict[str, Dict[Tuple[str, str], List[Tuple[str, float, float, float, bool]]]] = {}
    for i in range(len(dates)):
        by_date.setdefault(dates[i], {}).setdefault((gids[i], tids[i]), []).append(
            (pids[i], float(mins[i]), float(raw_box[i]), float(pms[i]), bool(dnps[i]))
        )
    return by_date


class _PITSeedingEngine:
    """Chronological zero-leakage state machine for standings, seeding leverage & star rest."""

    def __init__(self, conf_map: Dict[str, str], cfg: SeedingLeverageConfig) -> None:
        self.conf_map = dict(conf_map)
        self.cfg = cfg
        self.teams = sorted(self.conf_map.keys())
        self.confs: Dict[str, List[str]] = {
            "East": sorted(t for t, c in self.conf_map.items() if c == "East"),
            "West": sorted(t for t, c in self.conf_map.items() if c == "West"),
        }
        self.cur_season: Optional[int] = None
        self.players: Dict[str, _LitePlayerState] = {}
        self.lg_box_wsum = self.lg_min_wsum = 0.0
        self._reset_season_state(2015)

    def _reset_season_state(self, season: int) -> None:
        base_g = 72 if season == 2021 else 82
        self.wins = {t: 0 for t in self.teams}
        self.losses = {t: 0 for t in self.teams}
        self.conf_wins = {t: 0 for t in self.teams}
        self.conf_losses = {t: 0 for t in self.teams}
        self.h2h_wins: Dict[Tuple[str, str], int] = {}
        self.pts_for = {t: 0.0 for t in self.teams}
        self.pts_ag = {t: 0.0 for t in self.teams}
        self.poss_sum = {t: 0.0 for t in self.teams}
        self.total_games = {t: base_g for t in self.teams}
        self.bubble_initialized = False
        self.in_bubble = {t: True for t in self.teams}
        self.dec_neutral_cnt = {t: 0 for t in self.teams}
        self.team_seq = {t: 0 for t in self.teams}
        self.team_roster: Dict[str, set[str]] = {t: set() for t in self.teams}
        self.recent_box_mins: Dict[str, Deque[Tuple[Dict[str, float], float]]] = {
            t: deque(maxlen=max(self.cfg.rest_window_games, 5)) for t in self.teams
        }

    def advance_to_date(self, season: int, cur_date: date) -> None:
        """Apply offseason decay / standings reset & 2020 Orlando bubble rule strictly `< cur_date`."""
        if self.cur_season is None:
            self.cur_season = season
            self._reset_season_state(season)
            return

        if season > self.cur_season:
            cfg = self.cfg
            self.lg_box_wsum *= 0.25
            self.lg_min_wsum *= 0.25
            for ps in self.players.values():
                if ps.eff_min > 0.0:
                    dm = min(ps.eff_min * cfg.prior_season_decay, cfg.prior_max_eff_min)
                    sc = dm / ps.eff_min
                    ps.eff_min, ps.eff_box, ps.eff_pm = dm, ps.eff_box * sc, ps.eff_pm * sc
                ps.s_gp, ps.s_min, ps.last_team_seq = 0, 0.0, -1
            self.cur_season = season
            self._reset_season_state(season)

        if season == 2020 and not self.bubble_initialized and cur_date.month >= 7:
            self.bubble_initialized = True
            for cteams in self.confs.values():
                ordered = self._rank_conference(cteams)
                w8, l8 = self.wins[ordered[7]], self.losses[ordered[7]]
                for t in cteams:
                    gp = self.wins[t] + self.losses[t]
                    gb8 = 0.5 * ((w8 - self.wins[t]) + (self.losses[t] - l8))
                    self.in_bubble[t] = gb8 <= 6.0
                    self.total_games[t] = (gp + 8) if self.in_bubble[t] else gp

    def _lg_raw36(self) -> float:
        return (self.lg_box_wsum / self.lg_min_wsum) if self.lg_min_wsum >= 500.0 else 7.5

    def _player_bpm(self, ps: _LitePlayerState, lg_r36: float) -> float:
        if ps.eff_min <= 1e-6:
            return self.cfg.bpm_prior
        pm_sh = ps.eff_min / (ps.eff_min + 900.0)
        raw36 = (36.0 / ps.eff_min) * (ps.eff_box + 0.14 * ps.eff_pm * pm_sh)
        sh = ps.eff_min / (ps.eff_min + self.cfg.bpm_shrink_min)
        return float(max(-7.5, min(12.0, ((raw36 - lg_r36) * self.cfg.bpm_scale) * sh + self.cfg.bpm_prior * (1.0 - sh))))

    def _rank_conference(self, cteams: Sequence[str]) -> List[str]:
        def _key(t: str) -> Tuple[float, float, float, int]:
            w, l = self.wins[t], self.losses[t]
            gp = w + l
            cw, cl = self.conf_wins[t], self.conf_losses[t]
            return (
                (w / float(gp)) if gp > 0 else 0.5,
                (cw / float(cw + cl)) if (cw + cl) > 0 else 0.5,
                (self.pts_for[t] - self.pts_ag[t]) / max(1.0, float(gp)),
                w,
            )
        return sorted(cteams, key=_key, reverse=True)

    def _rank_league(self) -> Dict[str, int]:
        def _key(t: str) -> Tuple[float, float, int]:
            w, l = self.wins[t], self.losses[t]
            gp = w + l
            return ((w / float(gp)) if gp > 0 else 0.5, (self.pts_for[t] - self.pts_ag[t]) / max(1.0, float(gp)), w)
        return {t: i + 1 for i, t in enumerate(sorted(self.teams, key=_key, reverse=True))}

    def _h2h_adv(self, a: str, b: str) -> int:
        wa, wb = self.h2h_wins.get((a, b), 0), self.h2h_wins.get((b, a), 0)
        return 1 if wa > wb else (-1 if wb > wa else 0)

    def _rem(self, t: str) -> int:
        return max(0, self.total_games[t] - (self.wins[t] + self.losses[t]))

    def _wp_shrunk(self, t: str) -> float:
        w, l = self.wins[t], self.losses[t]
        return (float(w) + 2.0) / (float(w + l) + 4.0)

    def _gb(self, t: str, ref: str) -> float:
        return 0.5 * ((self.wins[ref] - self.wins[t]) + (self.losses[t] - self.losses[ref]))

    def _math_ahead(self, a: str, b: str) -> bool:
        wa, wb, ra, rb = self.wins[a], self.wins[b], self._rem(a), self._rem(b)
        return (wa > wb + rb) or (wa == wb + rb and self._h2h_adv(a, b) > 0 and ra == 0)

    def _team_rest_signals(self, tid: str, rem: int, gp: int, lg_r36: float) -> Dict[str, float]:
        cfg = self.cfg
        seq, hist = self.team_seq[tid], list(self.recent_box_mins[tid])
        if not hist or gp < 20 or rem > cfg.rest_rem_gate:
            return {"rest_5g": 0.0, "rest_nb_5g": 0.0, "last1_rest": 0.0}

        cands: List[Tuple[float, str]] = []
        for pid in self.team_roster[tid]:
            ps = self.players.get(pid)
            if ps is None or ps.tid != tid or ps.s_gp < cfg.star_min_season_gp:
                continue
            mpg = ps.s_min / float(max(1, ps.s_gp))
            if mpg < cfg.star_min_season_mpg:
                continue
            if (seq - ps.last_team_seq) > cfg.star_max_stale_games and ps.last_team_seq < cfg.star_late_active_gp:
                continue
            cands.append(((self._player_bpm(ps, lg_r36) + 3.5) * mpg, pid))
        cands.sort(key=lambda x: x[0], reverse=True)
        top3 = [pid for _, pid in cands[:3]]
        if not top3:
            return {"rest_5g": 0.0, "rest_nb_5g": 0.0, "last1_rest": 0.0}

        n_rest = n_nb = n_slots = 0
        for gmap, team_marg in hist[-cfg.rest_window_games :]:
            for pid in top3:
                m = gmap.get(pid, 0.0)
                n_slots += 1
                if m < cfg.rest_min_threshold:
                    n_rest += 1
                    if m <= 0.1 or team_marg < cfg.blowout_margin_cutoff:
                        n_nb += 1

        last_map, _ = hist[-1]
        r1 = sum(1 for pid in top3 if last_map.get(pid, 0.0) < cfg.rest_min_threshold) / float(len(top3))
        g1 = 1.0 if rem <= cfg.last1_rem_gate else 0.0
        return {
            "rest_5g": n_rest / float(max(1, n_slots)),
            "rest_nb_5g": n_nb / float(max(1, n_slots)),
            "last1_rest": r1 * g1,
        }

    def snapshot_all_teams(self, season: int, cur_date: date) -> Dict[str, Dict[str, Any]]:
        """Compute strictly PIT standings, GB, clinch/elim, lock, urgency & rest scalars for all 30 teams."""
        cfg = self.cfg
        is_playin = season >= 2021
        is_bubble = (season == 2020) and self.bubble_initialized
        post_cut = 10 if is_playin else 8
        cutlines: Tuple[Tuple[int, float], ...] = (
            ((1, 0.65), (4, 0.70), (6, 1.00), (8, 0.80), (10, 1.00))
            if is_playin
            else ((1, 0.65), (4, 0.70), (8, 1.00))
        )
        tier_bounds: Tuple[int, ...] = (1, 4, 6, 8, 10) if is_playin else (1, 4, 8)
        lg_ranks, lg_r36 = self._rank_league(), self._lg_raw36()

        snaps: Dict[str, Dict[str, Any]] = {}
        for conf, cteams in self.confs.items():
            ordered = self._rank_conference(cteams)
            for idx, t in enumerate(ordered):
                rk = idx + 1
                w, l = self.wins[t], self.losses[t]
                gp, tot_g, rem = w + l, self.total_games[t], self._rem(t)
                raw_wp = (w / float(gp)) if gp > 0 else 0.5
                net_pit = 100.0 * (self.pts_for[t] - self.pts_ag[t]) / max(500.0, self.poss_sum[t])

                gb_1, gb_4 = self._gb(t, ordered[0]), self._gb(t, ordered[3])
                gb_6 = self._gb(t, ordered[5]) if is_playin else gb_4
                gb_8 = self._gb(t, ordered[7])
                gb_10 = self._gb(t, ordered[9]) if is_playin else gb_8

                # 1. Playoff / Play-In Elimination
                ref_in = ordered[post_cut - 1]
                gb_post = max(0.0, self._gb(t, ref_in)) if rk > post_cut else 0.0
                if is_bubble and not self.in_bubble[t]:
                    math_elim, eff_elim, elim_prob = 1.0, 1.0, 1.0
                elif rk <= post_cut:
                    math_elim, eff_elim, elim_prob = 0.0, 0.0, 0.0
                else:
                    w_ref, rem_ref = self.wins[ref_in], self._rem(ref_in)
                    bbuf = 4 if is_bubble else 0
                    is_me = (w + rem < w_ref - bbuf) or (
                        (not is_bubble) and (w + rem == w_ref) and self._h2h_adv(t, ref_in) < 0 and rem_ref == 0
                    )
                    math_elim = 1.0 if is_me else 0.0
                    eff_elim = 1.0 if (is_me or (gb_post > float(rem) + cfg.elim_eff_buffer_gb + float(bbuf))) else 0.0
                    if is_me:
                        elim_prob = 1.0
                    elif rem > 28 or gp < 40:
                        elim_prob = 0.0
                    else:
                        exp_def = (w_ref + self._wp_shrunk(ref_in) * rem_ref) - (w + self._wp_shrunk(t) * rem) - float(bbuf)
                        p_out = _norm_cdf((exp_def - 0.5) / math.sqrt(0.25 * float(rem + rem_ref) + 0.25))
                        elim_prob = min(1.0, max(0.0, (28.0 - float(rem)) / 14.0)) * (p_out * p_out)
                playoff_elim_asym = max(eff_elim, elim_prob)

                # 2. Exact Mathematical Seed Lock & Tier Lock (postseason teams only!)
                math_seed_lock = math_tier_lock = 0.0
                if rk <= post_cut and gp >= 45 and rem <= 14:
                    if rk == 1:
                        math_up, gb_up = True, 99.0
                    else:
                        t_up = ordered[rk - 2]
                        gb_up = max(0.0, self._gb(t, t_up))
                        math_up = self._math_ahead(t_up, t)
                    t_dn = ordered[rk]
                    gb_dn = max(0.0, -self._gb(t, t_dn))
                    math_dn = self._math_ahead(t, t_dn)
                    if (math_up and math_dn) or (
                        gb_up >= cfg.lock_cushion_gb and gb_dn >= cfg.lock_cushion_gb and rem <= cfg.lock_cushion_rem
                    ):
                        math_seed_lock = 1.0

                    up_cut = max((b for b in tier_bounds if b < rk), default=0)
                    dn_cut = min((b for b in tier_bounds if b >= rk), default=post_cut)
                    tu_ok = True if up_cut == 0 else (w + rem < self.wins[ordered[up_cut - 1]])
                    td_ok = w > self.wins[ordered[dn_cut]] + self._rem(ordered[dn_cut])
                    if tu_ok and td_ok and rem <= 12:
                        math_tier_lock = 1.0

                w_f3 = 1.0 if rem <= 3 else (0.5 if rem <= 5 else 0.0)
                w_inv6 = (1.0 / max(1.0, float(rem))) if rem <= 6 else 0.0
                math_tier_lock_f3 = math_tier_lock * w_f3
                clinched_seed_lock = (0.5 * math_seed_lock + 0.5 * math_tier_lock) * w_f3

                # 3. Play-In / Cutline Urgency (sharp final-6 inverse-rem & wide <=24 baseline)
                cut_urg_sharp = cut_urg_wide = 0.0
                if gp >= 45 and rem <= 24 and math_elim < 0.5:
                    sig_w = max(1.2, 0.45 * float(rem))
                    sig_s = max(1.0, 0.45 * float(rem))
                    max_pw = max_ps = 0.0
                    for k, wt_k in cutlines:
                        if rk <= k:
                            opp = ordered[k]
                            if w > self.wins[opp] + self._rem(opp):
                                continue
                            dist = max(0.0, -self._gb(t, opp))
                        else:
                            tgt = ordered[k - 1]
                            if w + rem < self.wins[tgt]:
                                continue
                            dist = max(0.0, self._gb(t, tgt))
                        pw = wt_k * math.exp(-0.5 * ((dist / sig_w) ** 2))
                        ps = wt_k * math.exp(-0.5 * ((dist / sig_s) ** 2))
                        if pw > max_pw:
                            max_pw = pw
                        if ps > max_ps:
                            max_ps = ps
                    gate_u = min(1.0, max(0.0, (24.0 - float(rem)) / 10.0))
                    cut_urg_wide = max_pw * (3.0 / max(3.0, float(rem))) * gate_u * (1.0 - 0.85 * math_seed_lock)
                    if rem <= 6:
                        cut_urg_sharp = max_ps * (1.0 / max(1.0, float(rem))) * (1.0 - math_seed_lock)

                # 4. Draft Lottery Tanking, Observed PIT Star Rest & Composite Signals
                lg_rk = lg_ranks[t]
                bot_int = min(1.0, max(0.0, (float(lg_rk) - 23.0) / 5.0))
                lot_gate = min(1.0, max(0.0, (32.0 - float(rem)) / 14.0)) if gp >= 45 else 0.0
                draft_lottery_tank = playoff_elim_asym * bot_int * lot_gate

                rest_d = self._team_rest_signals(t, rem=rem, gp=gp, lg_r36=lg_r36)
                talent_abv = max(0.0, net_pit + 4.0)
                no_stakes_inv = max(math_tier_lock, math_elim) * w_inv6
                motivation_net = cut_urg_sharp - 1.5 * clinched_seed_lock

                snaps[t] = {
                    "conf": conf, "conf_rank": int(rk), "league_rank": int(lg_rk),
                    "wins": int(w), "losses": int(l), "gp": int(gp), "games_rem": int(rem),
                    "total_games": int(tot_g), "win_pct": round(raw_wp, 5), "net_pit": round(net_pit, 4),
                    "gb_1": round(gb_1, 2), "gb_4": round(gb_4, 2), "gb_6": round(gb_6, 2),
                    "gb_8": round(gb_8, 2), "gb_10": round(gb_10, 2),
                    "playoff_elim_asym": round(playoff_elim_asym, 5), "math_elim": round(math_elim, 5),
                    "clinched_seed_lock": round(clinched_seed_lock, 5), "math_seed_lock": round(math_seed_lock, 5),
                    "math_tier_lock_f3": round(math_tier_lock_f3, 5),
                    "playin_cutline_urgency": round(cut_urg_sharp, 5),
                    "playin_cutline_urgency_wide": round(cut_urg_wide, 5),
                    "late_rest_mode": round(rest_d["rest_5g"], 5),
                    "late_rest_nonblowout": round(rest_d["rest_nb_5g"], 5),
                    "last1_star_rest": round(rest_d["last1_rest"], 5),
                    "draft_lottery_tank": round(draft_lottery_tank, 5),
                    "seed_lock_x_net": round(clinched_seed_lock * talent_abv, 5),
                    "no_stakes_inv": round(no_stakes_inv, 5),
                    "motivation_net": round(motivation_net, 5),
                }
        return snaps

    def ingest_date(
        self, season: int, cur_date: date, day_rows: Sequence[Any],
        day_pbox: Mapping[Tuple[str, str], List[Tuple[str, float, float, float, bool]]],
    ) -> None:
        """Ingest outcomes and box scores strictly AFTER emitting features for `cur_date`."""
        dec = self.cfg.within_season_decay
        for row in day_rows:
            gid, ht, at = str(row.game_id), str(row.home_team).lower(), str(row.away_team).lower()
            is_neutral = bool(row.is_neutral)
            is_cup_final = (
                season >= 2024 and cur_date.month == 12 and is_neutral
                and self.dec_neutral_cnt.get(ht, 0) >= 1 and self.dec_neutral_cnt.get(at, 0) >= 1
            )
            if cur_date.month == 12 and is_neutral:
                self.dec_neutral_cnt[ht] = self.dec_neutral_cnt.get(ht, 0) + 1
                self.dec_neutral_cnt[at] = self.dec_neutral_cnt.get(at, 0) + 1

            hp, ap = float(row.home_score), float(row.away_score)
            hw, mh = (1 if hp > ap else 0), hp - ap
            poss = float(max(65.0, min(145.0, 0.5 * (float(row.home_poss_est) + float(row.away_poss_est)))))
            if not is_cup_final:
                win_t, los_t = (ht, at) if hw else (at, ht)
                self.wins[win_t] += 1
                self.losses[los_t] += 1
                self.h2h_wins[(win_t, los_t)] = self.h2h_wins.get((win_t, los_t), 0) + 1
                if self.conf_map.get(ht) == self.conf_map.get(at):
                    self.conf_wins[win_t] += 1
                    self.conf_losses[los_t] += 1
                self.pts_for[ht] += hp; self.pts_ag[ht] += ap; self.poss_sum[ht] += poss
                self.pts_for[at] += ap; self.pts_ag[at] += hp; self.poss_sum[at] += poss

            for tid, team_marg in ((ht, mh), (at, -mh)):
                self.team_seq[tid] += 1
                seq = self.team_seq[tid]
                gmap: Dict[str, float] = {}
                for pid, mins, rbox, pm, dnp in day_pbox.get((gid, tid), []):
                    ps = self.players.get(pid)
                    if ps is None:
                        ps = _LitePlayerState(pid, tid, season)
                        self.players[pid] = ps
                    elif ps.tid != tid:
                        self.team_roster.get(ps.tid, set()).discard(pid)
                        ps.tid = tid
                    self.team_roster[tid].add(pid)
                    ps.last_s = season
                    if (not dnp) and mins > 0.0:
                        gmap[pid] = mins
                        ps.eff_min = ps.eff_min * dec + mins
                        ps.eff_box = ps.eff_box * dec + rbox
                        ps.eff_pm = ps.eff_pm * dec + pm
                        ps.s_gp += 1; ps.s_min += mins; ps.last_team_seq = seq
                        self.lg_box_wsum += rbox; self.lg_min_wsum += mins
                self.recent_box_mins[tid].append((gmap, team_marg))


def compute_seeding_matchup_features(
    home_snap: Mapping[str, Any], away_snap: Mapping[str, Any]
) -> Dict[str, float]:
    """Pure-stdlib strictly antisymmetric matchup feature builder (`f(A, B) == -f(B, A)`)."""
    h_el, a_el = float(home_snap["playoff_elim_asym"]), float(away_snap["playoff_elim_asym"])
    h_mt, a_mt = float(home_snap["math_tier_lock_f3"]), float(away_snap["math_tier_lock_f3"])
    h_lk, a_lk = float(home_snap["clinched_seed_lock"]), float(away_snap["clinched_seed_lock"])
    h_ug, a_ug = float(home_snap["playin_cutline_urgency"]), float(away_snap["playin_cutline_urgency"])
    h_ns, a_ns = float(home_snap["no_stakes_inv"]), float(away_snap["no_stakes_inv"])
    h_net, a_net = float(home_snap["net_pit"]), float(away_snap["net_pit"])
    keys = (
        "playoff_elim_asym", "clinched_seed_lock", "math_seed_lock", "math_tier_lock_f3",
        "playin_cutline_urgency", "playin_cutline_urgency_wide", "late_rest_mode",
        "late_rest_nonblowout", "last1_star_rest", "draft_lottery_tank",
        "seed_lock_x_net", "motivation_net",
    )
    out = {f"{k}_diff": float(home_snap[k]) - float(away_snap[k]) for k in keys}
    out["elim_vs_live_diff"] = h_el * (1.0 - a_mt) - a_el * (1.0 - h_mt)
    out["both_meaningless_net_diff"] = min(h_ns, a_ns) * (h_net - a_net)
    out["desp_vs_lock_diff"] = h_ug * a_lk - a_ug * h_lk
    return out


def compute_pit_seeding_leverage_features(
    games_df: pd.DataFrame, player_box_df: pd.DataFrame,
    *, team_map: Optional[Mapping[str, Any]] = None, config: Optional[SeedingLeverageConfig] = None,
) -> pd.DataFrame:
    """Compute strictly PIT (`game_date < d`) standings, seeding-leverage & rest-lock features."""
    cfg = config or SeedingLeverageConfig()
    conf_map = load_conference_map(team_map)
    rs = games_df[games_df["season_type"] == 2].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if rs.empty:
        return pd.DataFrame()

    pbox_by_date = _index_pbox_by_date(player_box_df)
    engine = _PITSeedingEngine(conf_map, cfg)
    records: List[Dict[str, Any]] = []
    for gdate, grp in rs.groupby("game_date", sort=True):
        d_str = str(gdate)[:10]
        cur_d = _parse_iso_date(d_str)
        rows = list(grp.itertuples(index=False))
        s_max = max(int(r.season) for r in rows)
        engine.advance_to_date(s_max, cur_d)

        snaps = engine.snapshot_all_teams(s_max, cur_d)
        for r in rows:
            ht, at = str(r.home_team).lower(), str(r.away_team).lower()
            hs, as_ = snaps[ht], snaps[at]
            records.append({
                "game_id": str(r.game_id), "season": int(r.season), "season_type": 2,
                "game_date": d_str, "home_team": ht, "away_team": at,
                "home_conf_rank": hs["conf_rank"], "away_conf_rank": as_["conf_rank"],
                "home_games_rem": hs["games_rem"], "away_games_rem": as_["games_rem"],
                "min_games_rem": min(hs["games_rem"], as_["games_rem"]),
                "home_clinched_seed_lock": hs["clinched_seed_lock"], "away_clinched_seed_lock": as_["clinched_seed_lock"],
                "home_playoff_elim": hs["playoff_elim_asym"], "away_playoff_elim": as_["playoff_elim_asym"],
                "home_cutline_urgency": hs["playin_cutline_urgency"], "away_cutline_urgency": as_["playin_cutline_urgency"],
                "home_late_rest_mode": hs["late_rest_mode"], "away_late_rest_mode": as_["late_rest_mode"],
                **compute_seeding_matchup_features(hs, as_),
            })
        engine.ingest_date(s_max, cur_d, rows, pbox_by_date.get(d_str, {}))
    return pd.DataFrame(records)


def build_or_load_pit_seeding_v8(
    games_df: Optional[pd.DataFrame] = None, player_box_df: Optional[pd.DataFrame] = None,
    *, raw_dir: Path = RAW_DATA_DIR, team_map: Optional[Mapping[str, Any]] = None,
    config: Optional[SeedingLeverageConfig] = None, cache_path: Optional[Path] = DEFAULT_SEEDING_CACHE_PATH,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Build or load cached `data/raw/pit_seeding_v8.parquet`."""
    if cache_path is not None and cache_path.is_file() and not force_rebuild:
        df_c = pd.read_parquet(cache_path)
        if all(c in df_c.columns for c in SEEDING_LEVERAGE_FEATURES):
            return df_c
    g = games_df if games_df is not None else pd.read_parquet(raw_dir / "canonical_games.parquet")
    p = player_box_df if player_box_df is not None else pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    df = compute_pit_seeding_leverage_features(g, p, team_map=team_map, config=config)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
    return df


def export_latest_team_seeding_v8(
    season: int, games_df: pd.DataFrame, player_box_df: pd.DataFrame,
    team_map: Optional[Mapping[str, Any]] = None, *, as_of_date: Optional[str] = None,
    config: Optional[SeedingLeverageConfig] = None,
) -> Dict[str, Dict[str, Any]]:
    """Export pure-JSON per-team standings, seeding-leverage & rest-mode scalars for live serving."""
    cfg = config or SeedingLeverageConfig()
    conf_map = load_conference_map(team_map)
    g_sub = games_df[(games_df["season_type"] == 2) & (games_df["season"] <= int(season))].copy()
    p_sub = player_box_df[(player_box_df["season_type"] == 2) & (player_box_df["season"] <= int(season))].copy()
    if as_of_date is not None:
        cutoff = str(as_of_date)[:10]
        g_sub = g_sub[g_sub["game_date"].astype(str).str[:10] < cutoff]
        p_sub = p_sub[p_sub["game_date"].astype(str).str[:10] < cutoff]
    g_sub = g_sub.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    pbox_by_date = _index_pbox_by_date(p_sub)
    engine = _PITSeedingEngine(conf_map, cfg)
    last_d: Optional[date] = None
    for gdate, grp in g_sub.groupby("game_date", sort=True):
        d_str = str(gdate)[:10]
        cur_d = _parse_iso_date(d_str)
        rows = list(grp.itertuples(index=False))
        s_max = max(int(r.season) for r in rows)
        engine.advance_to_date(s_max, cur_d)
        engine.ingest_date(s_max, cur_d, rows, pbox_by_date.get(d_str, {}))
        last_d = cur_d

    target_d = _parse_iso_date(as_of_date) if as_of_date is not None else (last_d or date.today())
    engine.advance_to_date(int(season), target_d)
    return engine.snapshot_all_teams(int(season), target_d)


def verify_seeding_zero_leakage(
    games_df: pd.DataFrame, player_box_df: pd.DataFrame,
    *, team_map: Optional[Mapping[str, Any]] = None, config: Optional[SeedingLeverageConfig] = None,
    cutoff: str = "2025-03-25",
) -> Dict[str, Any]:
    """Mutate ALL games & player boxscores >= cutoff; verify <= cutoff is bit-identical (0.0 drift)."""
    g_s = games_df[games_df["season"].isin({2024, 2025})].copy().reset_index(drop=True)
    p_s = player_box_df[player_box_df["season"].isin({2024, 2025})].copy().reset_index(drop=True)
    base = compute_pit_seeding_leverage_features(g_s, p_s, team_map=team_map, config=config)

    g_m, p_m = g_s.copy(), p_s.copy()
    gm = g_m["game_date"].astype(str).str[:10] >= cutoff
    pm = p_m["game_date"].astype(str).str[:10] >= cutoff
    hs_dt, as_dt = g_m["home_score"].dtype, g_m["away_score"].dtype
    hw_dt, mh_dt = g_m["home_win"].dtype, g_m["margin_home"].dtype
    hw_sub = g_m.loc[gm, "home_win"].to_numpy()
    g_m.loc[gm, "home_score"] = np.where(hw_sub == 1, 70, 150).astype(hs_dt)
    g_m.loc[gm, "away_score"] = np.where(hw_sub == 1, 150, 70).astype(as_dt)
    g_m.loc[gm, "home_win"] = (1 - hw_sub).astype(hw_dt)
    g_m.loc[gm, "margin_home"] = (g_m.loc[gm, "home_score"] - g_m.loc[gm, "away_score"]).astype(mh_dt)
    p_m.loc[pm, "minutes"] = np.float32(5.0) if p_m["minutes"].dtype == np.float32 else 5.0
    p_m.loc[pm, "pts"] = np.float32(2.0) if p_m["pts"].dtype == np.float32 else 2.0
    p_m.loc[pm, "did_not_play"] = True

    mut = compute_pit_seeding_leverage_features(g_m, p_m, team_map=team_map, config=config)
    fcols = list(SEEDING_LEVERAGE_FEATURES)
    pre, post = base["game_date"].astype(str) <= cutoff, base["game_date"].astype(str) > cutoff
    max_pre = float(np.max(np.abs(base.loc[pre, fcols].to_numpy(dtype=np.float64) - mut.loc[pre, fcols].to_numpy(dtype=np.float64))))
    max_post = float(np.max(np.abs(base.loc[post, fcols].to_numpy(dtype=np.float64) - mut.loc[post, fcols].to_numpy(dtype=np.float64))))

    snap_base = export_latest_team_seeding_v8(2025, g_s, p_s, team_map=team_map, as_of_date=cutoff, config=config)
    snap_mut = export_latest_team_seeding_v8(2025, g_m, p_m, team_map=team_map, as_of_date=cutoff, config=config)
    json.dumps(snap_base)
    max_par_err = 0.0
    for r in base[base["game_date"].astype(str) == cutoff].itertuples(index=False):
        mf = compute_seeding_matchup_features(snap_base[str(r.home_team)], snap_base[str(r.away_team)])
        for c in fcols:
            max_par_err = max(max_par_err, abs(float(getattr(r, c)) - float(mf[c])))

    # Also verify exact matchup antisymmetry f(A, B) == -f(B, A) across cutoff teams
    max_sym_err = 0.0
    tlist = sorted(snap_base.keys())
    for i in range(0, len(tlist) - 1, 2):
        f_ab = compute_seeding_matchup_features(snap_base[tlist[i]], snap_base[tlist[i + 1]])
        f_ba = compute_seeding_matchup_features(snap_base[tlist[i + 1]], snap_base[tlist[i]])
        for c in fcols:
            max_sym_err = max(max_sym_err, abs(f_ab[c] + f_ba[c]))

    return {
        "cutoff_date": cutoff, "n_pre_cutoff_games": int(pre.sum()), "n_post_cutoff_games": int(post.sum()),
        "max_abs_diff_pre_cutoff": max_pre, "max_abs_diff_post_cutoff": round(max_post, 4),
        "live_exporter_identical_under_future_mutation": snap_base == snap_mut,
        "live_parity_max_abs_diff": max_par_err,
        "matchup_feature_antisymmetry_max_err": max_sym_err,
        "passed": (max_pre == 0.0) and (max_post > 0.5) and (snap_base == snap_mut) and (max_par_err <= 1e-12) and (max_sym_err <= 1e-12),
    }
