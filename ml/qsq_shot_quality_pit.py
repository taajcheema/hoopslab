"""Strictly zero-leakage Point-in-Time (PIT) 2nd-Gen Shot-Creation `qSQ` & Circadian/Jetlag Engine.

Upgrades v3's `(x, y)`-only spatial `xEFG%` into a 2nd-Gen Shot-Creation & Context `qSQ` model
across ~1.9M field-goal attempts (`2019-2027` PBP) + continuous circadian jetlag physics across
all `2015-2027` games with ZERO lookahead:
  1. Expanding-window shot-creation `qSQ_pps` (`season < target_season`; fixed geometric priors
     for 2019): 12 mutually exclusive pre-shot archetypes x 4 possession contexts x 11 distance
     bins (hierarchical Empirical Bayes smoothed, recency-decayed by season, late-clock adjusted).
     Outcome-leaking labels (`is_assisted`, `is_blocked`, `is_and_one`, 2026+ missed-only `heave`)
     are strictly excluded from `qSQ_pps`. Uses hybrid 3PT rule (never raw `points_attempted`).
  2. Two-phase chronological state machine (`game_date < d`): emit all games on `d`, then ingest.
  3. Caches `data/raw/pit_qsq_v10.parquet` (14,851 regseason rows 2015-2027, clean zero-fill pre-2019
     for PBP columns) & `data/raw/pit_qsq_playoffs_v10.parquet` (1,031 playoff rows 2015-2027).
  4. `export_latest_team_qsq_v10(...)` exports pure-JSON per-team scalars for live parity & UI card.
"""

from __future__ import annotations

import argparse
import math
from collections import deque
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ml.features_pit_helpers import (
    REPO_ROOT, _compute_travel_context, _parse_iso_date, _soft_cap_delta,
    haversine_miles, load_arenas_geo, rank1_od_update,
)
from ml.shot_quality_pit import _classify_3pt, _safe_dist

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_QSQ_GAMES_CACHE = RAW_DATA_DIR / "pit_qsq_games_v10.parquet"
DEFAULT_QSQ_REG_CACHE = RAW_DATA_DIR / "pit_qsq_v10.parquet"
DEFAULT_QSQ_PO_CACHE = RAW_DATA_DIR / "pit_qsq_playoffs_v10.parquet"
PBP_SEASONS: Tuple[int, ...] = tuple(range(2019, 2028))
CIRCADIAN_DECAY_TAGS: Tuple[Tuple[float, str], ...] = ((0.33, "d33"), (0.50, "d50"), (0.67, "d67"), (1.00, "d100"))

ARCHETYPES: Tuple[str, ...] = (
    "dunk", "putback_tip", "cutting_rim", "driving_rim", "floater_paint", "hook_post",
    "assisted_mid", "pullup_stepback_mid", "assisted_corner3", "unassisted_corner3",
    "assisted_ab3", "pullup_stepback_ab3",
)
_ARCH_PRIOR_FG: Tuple[float, ...] = (0.885, 0.545, 0.690, 0.530, 0.435, 0.480, 0.420, 0.425, 0.385, 0.345, 0.355, 0.335)
_PBP_QSQ_COLS: Tuple[str, ...] = (
    "game_id", "season", "season_type", "team_id", "home_team_id", "away_team_id", "is_field_goal",
    "is_made_shot", "score_value", "coordinate_x_raw", "coordinate_y_raw", "shot_distance", "shot_family",
    "type_text", "text", "possession_start_type", "is_transition", "is_second_chance_play", "is_end_period_heave",
    "is_garbage_time", "seconds_into_possession", "start_quarter_seconds_remaining", "qtr", "is_assisted",
    "is_driving", "is_pullup", "is_step_back", "is_floater", "is_turnaround", "is_fadeaway", "is_cutting",
    "is_alley_oop", "is_putback_type", "is_tip",
)

QSQ_V10_GROUPS: Dict[str, Tuple[str, ...]] = {
    "qsq_ratings": (
        "qsq_off_pps_diff", "qsq_def_pps_diff", "qsq_net_diff", "qsq_ng_ortg_diff", "qsq_ng_drtg_diff",
        "qsq_ng_net_diff", "qsq_zreg_drtg_diff", "qsq_ng_zreg_drtg_diff", "qsq_fast_net_delta_diff", "qsq_fast_def_delta_diff",
    ),
    "qsq_luck": (
        "qsq_off_luck_diff", "qsq_def_luck_diff", "qsq_net_luck_diff",
        "qsq_raw_off_luck_diff", "qsq_raw_def_luck_diff", "qsq_ng_def_luck_diff",
    ),
    "qsq_creation_style": (
        "assisted_3p_rate_diff", "opp_assisted_3p_rate_diff", "unassisted_pullup_3_share_diff",
        "opp_unassisted_pullup_3_share_diff", "rim_dunk_cut_share_diff", "opp_rim_dunk_cut_share_diff",
        "pullup_2_share_diff", "qsq_rim_collision_ctr_diff", "qsq_creation_collision_diff", "qsq_pullup3_collision_diff",
    ),
    "qsq_hc_trans": (
        "qsq_hc_off_pps_diff", "qsq_hc_def_pps_diff", "qsq_hc_net_diff",
        "qsq_trans_off_pps_diff", "qsq_trans_def_pps_diff", "qsq_trans_net_diff", "qsq_hc_def_luck_diff",
    ),
    "circadian_jetlag": (
        "w2e_tz_jetlag_d33", "w2e_tz_jetlag_d50", "w2e_tz_jetlag_d67", "w2e_tz_jetlag_d100",
        "e2w_tz_jetlag_d33", "e2w_tz_jetlag_d50", "e2w_tz_jetlag_d67", "e2w_tz_jetlag_d100",
        "east_to_west_tz_jetlag", "w2e_x_b2b", "w2e_x_b2b_d33", "w2e_x_b2b_d50", "w2e_x_b2b_d67", "w2e_x_b2b_d100",
        "home_return_from_west_roadtrip", "home_return_from_west_tz_mag", "home_return_from_west_2plus",
        "home_return_same_tz_roadtrip", "home_return_circadian_net",
        "early_tip_west_team_flag", "early_tip_west_home_tz_flag",
        "altitude_x_b2b", "altitude_x_road_b2b", "cumulative_miles_5d_diff", "cumulative_miles_7d_diff",
    ),
}
QSQ_V10_ALL_FEATURES: Tuple[str, ...] = tuple(f for grp in QSQ_V10_GROUPS.values() for f in grp)
QSQ_V10_NEUTRAL_ZERO_FEATURES: frozenset[str] = frozenset({
    "w2e_tz_jetlag_d33", "w2e_tz_jetlag_d50", "w2e_tz_jetlag_d67", "w2e_tz_jetlag_d100",
    "e2w_tz_jetlag_d33", "e2w_tz_jetlag_d50", "e2w_tz_jetlag_d67", "e2w_tz_jetlag_d100",
    "east_to_west_tz_jetlag", "w2e_x_b2b", "w2e_x_b2b_d33", "w2e_x_b2b_d50", "w2e_x_b2b_d67", "w2e_x_b2b_d100",
    "home_return_from_west_roadtrip", "home_return_from_west_tz_mag", "home_return_from_west_2plus",
    "home_return_same_tz_roadtrip", "home_return_circadian_net", "altitude_x_b2b", "altitude_x_road_b2b",
})
_DEFAULT_LG: Dict[str, float] = {
    "lg_qsq_pps": 1.070, "lg_ng_ortg": 112.5, "lg_hc_pps": 1.040, "lg_tr_pps": 1.240,
    "lg_ast_3p_rate": 0.820, "lg_pullup_3_share": 0.300, "lg_rim_dc_share": 0.095,
    "lg_pullup_2_share": 0.120, "lg_rim_rate": 0.320, "lg_rim_excess": 0.0,
}
_DIFF_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("qsq_off_pps_diff", "qsq_off_pps"), ("qsq_def_pps_diff", "qsq_def_pps"), ("qsq_net_diff", "qsq_net"),
    ("qsq_ng_ortg_diff", "qsq_ng_ortg"), ("qsq_ng_drtg_diff", "qsq_ng_drtg"), ("qsq_ng_net_diff", "qsq_ng_net"),
    ("qsq_zreg_drtg_diff", "qsq_zreg_drtg"), ("qsq_ng_zreg_drtg_diff", "qsq_ng_zreg_drtg"),
    ("qsq_fast_net_delta_diff", "qsq_fast_net_delta"), ("qsq_fast_def_delta_diff", "qsq_fast_def_delta"),
    ("qsq_off_luck_diff", "qsq_off_luck"), ("qsq_def_luck_diff", "qsq_def_luck"), ("qsq_net_luck_diff", "qsq_luck_resid"),
    ("qsq_raw_off_luck_diff", "qsq_raw_off_luck"), ("qsq_raw_def_luck_diff", "qsq_raw_def_luck"),
    ("qsq_ng_def_luck_diff", "qsq_ng_def_luck"), ("assisted_3p_rate_diff", "assisted_3p_rate"),
    ("opp_assisted_3p_rate_diff", "opp_assisted_3p_rate"), ("unassisted_pullup_3_share_diff", "unassisted_pullup_3_share"),
    ("opp_unassisted_pullup_3_share_diff", "opp_unassisted_pullup_3_share"), ("rim_dunk_cut_share_diff", "rim_dunk_cut_share"),
    ("opp_rim_dunk_cut_share_diff", "opp_rim_dunk_cut_share"), ("pullup_2_share_diff", "pullup_2_share"),
    ("qsq_hc_off_pps_diff", "qsq_hc_off_pps"), ("qsq_hc_def_pps_diff", "qsq_hc_def_pps"), ("qsq_hc_net_diff", "qsq_hc_net"),
    ("qsq_trans_off_pps_diff", "qsq_trans_off_pps"), ("qsq_trans_def_pps_diff", "qsq_trans_def_pps"),
    ("qsq_trans_net_diff", "qsq_trans_net"), ("qsq_hc_def_luck_diff", "qsq_hc_def_luck"),
)


@dataclass(frozen=True)
class QSQV10Config:
    """Hyperparameters for strictly PIT 2nd-Gen Shot-Creation qSQ & Circadian engine."""

    ridge_alpha: float = 10.0; ridge_alpha_fast: float = 9.0; ridge_alpha_hc: float = 12.0; ridge_alpha_tr: float = 30.0
    hca_ridge_alpha: float = 1.0; decay_half_life_days: float = 70.0; fast_half_life_days: float = 10.0
    profile_half_life_days: float = 65.0; prior_season_carry: float = 0.38; profile_season_carry: float = 0.45
    margin_soft_cap: float = 14.0; shot_season_decay: float = 0.60; eb_m1_dist: float = 120.0; eb_m2_ctx: float = 90.0
    prior_fga_rate: float = 400.0; prior_zone_fga: float = 180.0; prior_fg3m_ast: float = 180.0
    prior_fg3a_pull: float = 280.0; prior_skill_3p: float = 700.0; prior_skill_mid: float = 500.0
    zreg_mid_weight: float = 0.50; zreg_rim_weight: float = 0.30; default_body_tz_decay: float = 1.00
    early_tip_et_hour: float = 17.0; west_tz_threshold: float = -7.0; include_prior_playoffs: bool = True


def _move_toward(cur: float, target: float, step: float) -> float:
    diff = target - cur
    return target if abs(diff) <= step else cur + (step if diff > 0.0 else -step)


def _extract_season_qsq_shots(pbp_path: Path) -> pd.DataFrame:
    """Load & classify all FG attempts from one season's PBP Parquet (ZERO outcome leakage)."""
    avail = set(pq.ParquetFile(pbp_path).schema.names)
    cols = [c for c in _PBP_QSQ_COLS if c in avail] + (["points_attempted"] if "points_attempted" in avail else [])
    df = pd.read_parquet(pbp_path, columns=cols)
    fg = df[(df["is_field_goal"] == True) & (df["season_type"].isin([2, 3]))].copy()  # noqa: E712
    if fg.empty:
        return pd.DataFrame()
    n = len(fg)
    abs_x = np.abs(fg["coordinate_x_raw"].to_numpy(dtype=np.float64) - 25.0)
    y = fg["coordinate_y_raw"].to_numpy(dtype=np.float64)
    r = np.sqrt(abs_x * abs_x + y * y)
    dist = _safe_dist(fg, r)
    pa = np.where(_classify_3pt(fg, abs_x, y, r, dist), 3, 2).astype(np.int8)
    fam = fg["shot_family"].astype(str).replace({"heave": "jump_shot", "nan": "jump_shot", "None": "jump_shot"}).to_numpy()
    _b = lambda c: fg[c].fillna(False).to_numpy(dtype=bool) if c in fg.columns else np.zeros(n, dtype=bool)
    pull_sb = _b("is_pullup") | _b("is_step_back") | _b("is_fadeaway") | _b("is_turnaround")
    is_cut, is_flt, is_pbt = _b("is_cutting") | _b("is_alley_oop"), _b("is_floater"), _b("is_putback_type") | _b("is_tip") | (fam == "tip")

    arch = np.full(n, 6, dtype=np.int8)
    m3, m2 = pa == 3, pa == 2
    mc3, ma3 = m3 & (y <= 9.0), m3 & (y > 9.0)
    arch[mc3 & (~pull_sb)], arch[mc3 & pull_sb] = 8, 9
    arch[ma3 & (~pull_sb)], arch[ma3 & pull_sb] = 10, 11
    arch[m2 & pull_sb] = 7
    arch[m2 & ((fam == "layup") | (dist <= 4.0))] = 3
    arch[m2 & (is_flt | ((dist > 4.0) & (dist <= 10.0) & (~pull_sb) & (fam != "layup")))] = 4
    arch[m2 & is_cut & (dist <= 8.0)] = 2
    arch[m2 & (fam == "hook")] = 5
    arch[m2 & is_pbt] = 1
    arch[m2 & (fam == "dunk")] = 0

    pst = fg["possession_start_type"].fillna("").astype(str).to_numpy() if "possession_start_type" in fg.columns else np.full(n, "")
    sip = pd.to_numeric(fg["seconds_into_possession"], errors="coerce").fillna(12.0).to_numpy(dtype=np.float64) if "seconds_into_possession" in fg.columns else np.full(n, 12.0)
    qsec = pd.to_numeric(fg["start_quarter_seconds_remaining"], errors="coerce").fillna(120.0).to_numpy(dtype=np.float64) if "start_quarter_seconds_remaining" in fg.columns else np.full(n, 120.0)
    is_tr, is_sc = _b("is_transition"), _b("is_second_chance_play")
    is_steal_tr = (pst == "after_live_ball_turnover") & (is_tr | (sip <= 8.0))
    ctx = np.where(is_steal_tr, 1, np.where(is_tr, 2, np.where(is_sc, 3, 0))).astype(np.int8)

    is_heave = _b("is_end_period_heave") | (dist >= 36.0)
    dbin = np.zeros(n, dtype=np.int8)
    for code, msk in (
        (1, m2 & (dist > 1.5) & (dist <= 3.5)), (2, m2 & (dist > 3.5) & (dist <= 6.0)),
        (3, m2 & (dist > 6.0) & (dist <= 10.0)), (4, m2 & (dist > 10.0) & (dist <= 16.0)),
        (5, m2 & (dist > 16.0)), (6, m3 & (dist <= 24.0)), (7, m3 & (dist > 24.0) & (dist <= 26.5)),
        (8, m3 & (dist > 26.5) & (dist <= 31.0)), (9, m3 & (dist > 31.0)), (10, is_heave),
    ):
        dbin[msk] = code
    made = fg["is_made_shot"].fillna(False).to_numpy(dtype=np.int8)
    return pd.DataFrame({
        "game_id": fg["game_id"].astype(str).to_numpy(), "season": fg["season"].to_numpy(dtype=np.int16),
        "season_type": fg["season_type"].to_numpy(dtype=np.int8),
        "is_home_shot": (fg["team_id"] == fg["home_team_id"]).to_numpy(dtype=bool),
        "is_away_shot": (fg["team_id"] == fg["away_team_id"]).to_numpy(dtype=bool),
        "made": made, "pa": pa, "arch": arch, "ctx": ctx, "dbin": dbin,
        "late_clk": ((sip >= 20.0) | ((qsec <= 3.0) & (~is_heave))).astype(np.int8),
        "is_heave": is_heave.astype(np.int8), "is_garbage": _b("is_garbage_time").astype(np.int8),
        "ast_made": (_b("is_assisted") & (made == 1)).astype(np.int8),
    })


def _score_shots_prior_2019(shots: pd.DataFrame) -> np.ndarray:
    """Fixed geometric + shot-creation prior xFG% for 2019 (ZERO lookahead)."""
    a, c, d = shots["arch"].to_numpy(np.int64), shots["ctx"].to_numpy(np.int64), shots["dbin"].to_numpy(np.int64)
    p = np.array(_ARCH_PRIOR_FG, dtype=np.float64)[a]
    p = p + np.where(c == 1, 0.055, np.where(c == 2, 0.035, np.where(c == 3, 0.025, 0.0)))
    p = p - np.where(d == 8, 0.025, np.where(d == 9, 0.075, 0.0)) - 0.045 * shots["late_clk"].to_numpy(np.float64)
    return np.clip(np.where(d == 10, 0.040, p), 0.02, 0.96)


def _fit_and_score_eb_qsq(hist: pd.DataFrame, cur: pd.DataFrame, target_season: int, cfg: QSQV10Config) -> np.ndarray:
    """Hierarchical Empirical Bayes xFG% fit strictly on `season < target_season`."""
    w = np.power(cfg.shot_season_decay, float(target_season - 1) - hist["season"].to_numpy(dtype=np.float64))
    y = hist["made"].to_numpy(dtype=np.float64)
    ha, hd, hc = hist["arch"].to_numpy(np.int64), hist["dbin"].to_numpy(np.int64), hist["ctx"].to_numpy(np.int64)
    hlc, h3 = hist["late_clk"].to_numpy(np.int64), (hist["pa"].to_numpy(np.int8) == 3).astype(np.int64)
    n_a, n_d, n_c = 12, 11, 4
    p_a = (np.bincount(ha, weights=w * y, minlength=n_a) + 40.0 * np.array(_ARCH_PRIOR_FG)) / (np.bincount(ha, weights=w, minlength=n_a) + 40.0)
    ad_idx = ha * n_d + hd
    p_ad = (np.bincount(ad_idx, weights=w * y, minlength=n_a * n_d).reshape(n_a, n_d) + cfg.eb_m1_dist * p_a[:, None]) / (np.bincount(ad_idx, weights=w, minlength=n_a * n_d).reshape(n_a, n_d) + cfg.eb_m1_dist)
    p_hv = (float(np.sum((w * y)[hd == 10])) + 0.8) / (float(np.sum(w[hd == 10])) + 20.0)
    p_ad[:, 10] = p_hv
    adc_idx = ad_idx * n_c + hc
    p_adc = (np.bincount(adc_idx, weights=w * y, minlength=n_a * n_d * n_c).reshape(n_a, n_d, n_c) + cfg.eb_m2_ctx * p_ad[:, :, None]) / (np.bincount(adc_idx, weights=w, minlength=n_a * n_d * n_c).reshape(n_a, n_d, n_c) + cfg.eb_m2_ctx)
    p_adc[:, 10, :] = p_hv
    base_h, delta_lc = p_adc[ha, hd, hc], np.zeros(2, dtype=np.float64)
    for k in (0, 1):
        mk = (hlc == 1) & (h3 == k) & (hd < 10)
        if (wk := float(np.sum(w[mk]))) > 1.0:
            delta_lc[k] = float(np.sum(w[mk] * (y[mk] - base_h[mk]))) / (wk + 200.0)
    ca, cd, cc = cur["arch"].to_numpy(np.int64), cur["dbin"].to_numpy(np.int64), cur["ctx"].to_numpy(np.int64)
    clc, c3 = cur["late_clk"].to_numpy(np.int64), (cur["pa"].to_numpy(np.int8) == 3).astype(np.int64)
    return np.clip(p_adc[ca, cd, cc] + np.where((clc == 1) & (cd < 10), delta_lc[c3], 0.0), 0.015, 0.965)


def _aggregate_qsq_game_sides(shots: pd.DataFrame) -> pd.DataFrame:
    """Aggregate scored shots into exact per-(game_id, is_home) sums."""
    sub = shots[shots["is_home_shot"] | shots["is_away_shot"]].copy()
    pa, made, qxfg = sub["pa"].to_numpy(float), sub["made"].to_numpy(float), sub["qsq_xfg"].to_numpy(float)
    qpps, fg_pts = qxfg * pa, made * pa
    arch, ctx = sub["arch"].to_numpy(np.int8), sub["ctx"].to_numpy(np.int8)
    ng = (sub["is_garbage"].to_numpy() == 0).astype(float)
    is_tr = ((ctx == 1) | (ctx == 2)).astype(float)
    is_hc, is_3, is_rim, is_mid = 1.0 - is_tr, (pa == 3.0).astype(float), (arch <= 3).astype(float), ((pa == 2.0) & (arch >= 4)).astype(float)
    return pd.DataFrame({
        "game_id": sub["game_id"].to_numpy(), "is_home": sub["is_home_shot"].to_numpy(np.int8),
        "fga": 1.0, "fg_pts": fg_pts, "qsq_pts": qpps, "ng_fga": ng, "ng_fg_pts": ng * fg_pts, "ng_qsq_pts": ng * qpps,
        "hc_fga": is_hc, "hc_fg_pts": is_hc * fg_pts, "hc_qsq_pts": is_hc * qpps,
        "tr_fga": is_tr, "tr_fg_pts": is_tr * fg_pts, "tr_qsq_pts": is_tr * qpps,
        "fg3a": is_3, "fg3m": is_3 * made, "qsq_3m": is_3 * qxfg, "ng_fg3a": ng * is_3, "ng_fg3m": ng * is_3 * made, "ng_qsq_3m": ng * is_3 * qxfg,
        "mid_fga": is_mid, "mid_fgm": is_mid * made, "qsq_mid_m": is_mid * qxfg, "ng_mid_fga": ng * is_mid, "ng_mid_fgm": ng * is_mid * made, "ng_qsq_mid_m": ng * is_mid * qxfg,
        "rim_fga": is_rim, "rim_fgm": is_rim * made, "qsq_rim_m": is_rim * qxfg, "ng_rim_fga": ng * is_rim, "ng_rim_fgm": ng * is_rim * made, "ng_qsq_rim_m": ng * is_rim * qxfg,
        "ast_3m": is_3 * sub["ast_made"].to_numpy(float), "pull_3a": ((arch == 9) | (arch == 11)).astype(float),
        "rim_dc_fga": ((arch == 0) | (arch == 2)).astype(float), "pull_2a": (arch == 7).astype(float),
    }).groupby(["game_id", "is_home"], as_index=False).sum()


def build_pit_qsq_games_table(
    games_df: pd.DataFrame, *, raw_dir: Path = RAW_DATA_DIR, seasons: Sequence[int] = PBP_SEASONS,
    config: Optional[QSQV10Config] = None, cache_path: Optional[Path] = DEFAULT_QSQ_GAMES_CACHE,
    force_rebuild: bool = False, pbp_overrides: Optional[Dict[int, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """Build (or load) strictly expanding-window game-level qSQ aggregate table."""
    cfg = config or QSQV10Config()
    if not force_rebuild and pbp_overrides is None and cache_path is not None and Path(cache_path).is_file():
        return pd.read_parquet(cache_path)
    shots_by_s: Dict[int, pd.DataFrame] = {}
    for s in sorted(set(int(x) for x in seasons)):
        if pbp_overrides is not None and s in pbp_overrides:
            shots_by_s[s] = pbp_overrides[s].copy()
        elif (p := raw_dir / str(s) / f"play_by_play_{s}.parquet").is_file():
            shots_by_s[s] = _extract_season_qsq_shots(p)
    agg_parts, hist_frames = [], []
    for s in sorted(shots_by_s.keys()):
        cur = shots_by_s[s]
        if cur.empty:
            continue
        scored = cur.copy()
        scored["qsq_xfg"] = _score_shots_prior_2019(cur) if not hist_frames else _fit_and_score_eb_qsq(
            pd.concat(hist_frames, ignore_index=True), cur, s, cfg
        )
        agg_parts.append(_aggregate_qsq_game_sides(scored))
        hist_frames.append(cur)
    if not agg_parts:
        return pd.DataFrame()
    side_agg = pd.concat(agg_parts, ignore_index=True)
    h_agg, a_agg = side_agg[side_agg["is_home"] == 1].drop(columns=["is_home"]), side_agg[side_agg["is_home"] == 0].drop(columns=["is_home"])
    cg = games_df[games_df["season"].isin(set(shots_by_s.keys())) & games_df["season_type"].isin([2, 3])].copy()
    cg["game_id"] = cg["game_id"].astype(str)
    m = cg[
        ["game_id", "season", "season_type", "game_date", "home_team", "away_team", "home_score", "away_score", "home_poss_est", "away_poss_est"]
    ].merge(h_agg, on="game_id", how="inner").merge(a_agg, on="game_id", how="inner", suffixes=("_h", "_a"))
    m["poss"] = np.clip(0.5 * (m["home_poss_est"] + m["away_poss_est"]), 65.0, 145.0)
    out = m.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if cache_path is not None and pbp_overrides is None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(cache_path).with_suffix(".parquet.tmp"); out.to_parquet(tmp, index=False); tmp.replace(cache_path)
    return out


def _load_tip_hours(seasons: Sequence[int], valid_gids: set[str], raw_dir: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for s in sorted(set(int(x) for x in seasons)):
        p = raw_dir / str(s) / f"nba_schedule_{s}.parquet"
        if not p.is_file() or not {"game_id", "game_date_time"}.issubset(pq.ParquetFile(p).schema.names):
            continue
        df = pd.read_parquet(p, columns=["game_id", "game_date_time"])
        df["game_id"] = df["game_id"].astype(str)
        df = df[df["game_id"].isin(valid_gids)].drop_duplicates(subset=["game_id"], keep="first")
        if df.empty:
            continue
        dt_et = pd.to_datetime(df["game_date_time"], utc=True, errors="coerce").dt.tz_convert("America/New_York")
        hrs = (dt_et.dt.hour + dt_et.dt.minute / 60.0).fillna(19.5).to_numpy(dtype=np.float64)
        for gid, hr in zip(df["game_id"].to_numpy(), hrs):
            out[str(gid)] = float(hr)
    return out


def _build_qsq_lookup(qsq_games_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    if qsq_games_df.empty:
        return {}
    drop = {"game_id", "season", "season_type", "game_date", "home_team", "away_team"}
    num_cols = [c for c in qsq_games_df.columns if c not in drop]
    gids, vals = qsq_games_df["game_id"].astype(str).tolist(), qsq_games_df[num_cols].to_numpy(dtype=np.float64)
    return {gids[i]: {num_cols[j]: float(vals[i, j]) for j in range(len(num_cols))} for i in range(len(gids))}


class _ChronologicalQSQState:
    """Strictly PIT (`game_date < d`) state machine for 2nd-Gen qSQ & Circadian physics."""

    _ACC_KEYS: Tuple[str, ...] = (
        "fga", "fg_pts", "qsq_pts", "opp_fga", "opp_fg_pts", "opp_qsq_pts", "fg3a", "fg3m", "ast_3m", "pull_3a",
        "rim_dc_fga", "pull_2a", "rim_fga", "opp_fg3a", "opp_fg3m", "opp_ast_3m", "opp_pull_3a",
        "opp_rim_dc_fga", "opp_rim_fga", "opp_rim_fgm", "opp_qsq_rim_m",
    )
    _SK_KEYS: Tuple[str, ...] = ("fg3a", "fg3m", "qsq_3m", "mid_fga", "mid_fgm", "qsq_mid_m", "rim_fga", "rim_fgm", "qsq_rim_m")

    def __init__(self, teams: List[str], geo: Dict[str, Dict[str, Any]], cfg: QSQV10Config) -> None:
        self.teams, self.n, self.geo, self.cfg = sorted(teams), len(teams), geo, cfg
        self.idx = {t: i for i, t in enumerate(self.teams)}
        self.current_season: Optional[int] = None
        self.last_date: Optional[date] = None
        self.has_pbp = False
        dim = 2 * self.n + 1
        self.A_s, self.B_s, self.P_s = np.zeros((dim, dim)), np.zeros((dim, 6)), np.zeros((dim, 6))
        self.P_s[-1, 2:] = 2.0
        self.A_f, self.B_f = np.zeros((dim, dim)), np.zeros((dim, 6))
        self.reg_s, self.reg_f = np.eye(dim) * cfg.ridge_alpha, np.eye(dim) * cfg.ridge_alpha_fast
        self.reg_s[-1, -1] = self.reg_f[-1, -1] = cfg.hca_ridge_alpha
        self.A_hc, self.B_hc, self.P_hc = np.zeros((dim, dim)), np.zeros((dim, 2)), np.zeros((dim, 2))
        self.reg_hc = np.eye(dim) * cfg.ridge_alpha_hc; self.reg_hc[-1, -1] = cfg.hca_ridge_alpha
        self.A_tr, self.B_tr, self.P_tr = np.zeros((dim, dim)), np.zeros((dim, 1)), np.zeros((dim, 1))
        self.reg_tr = np.eye(dim) * cfg.ridge_alpha_tr; self.reg_tr[-1, -1] = cfg.hca_ridge_alpha
        self.off_s, self.def_s = np.zeros((self.n, 6)), np.zeros((self.n, 6))
        self.off_f, self.def_f = np.zeros((self.n, 6)), np.zeros((self.n, 6))
        self.hc_off, self.hc_def = np.zeros((self.n, 2)), np.zeros((self.n, 2))
        self.tr_off, self.tr_def = np.zeros(self.n), np.zeros(self.n)
        self.acc = {k: np.zeros(self.n, dtype=np.float64) for k in self._ACC_KEYS}
        self.sk = {k: np.zeros(self.n, dtype=np.float64) for k in self._SK_KEYS}
        self.lg = {k: 0.0 for k in (
            "qsq_pts", "fga", "ng_pts", "ng_poss", "hc_qsq_pts", "hc_fga", "tr_qsq_pts", "tr_fga",
            "fg3a", "fg3m", "ast_3m", "pull_3a", "rim_dc_fga", "pull_2a", "rim_fga", "rim_fgm", "qsq_rim_m",
        )}
        self.prev_lg = dict(_DEFAULT_LG)
        self._reset_season_circadian()

    def _reset_season_circadian(self) -> None:
        self.last_game_date: Dict[str, Optional[date]] = {t: None for t in self.teams}
        self.last_venue: Dict[str, Optional[str]] = {t: None for t in self.teams}
        self.consec_road: Dict[str, int] = {t: 0 for t in self.teams}
        self.trip_min_tz: Dict[str, float] = {t: float(self.geo.get(t, {}).get("tz_offset", -5.0)) for t in self.teams}
        self.trip_max_tz: Dict[str, float] = {t: float(self.geo.get(t, {}).get("tz_offset", -5.0)) for t in self.teams}
        self.body_tz_map: Dict[str, Dict[str, float]] = {
            tag: {t: float(self.geo.get(t, {}).get("tz_offset", -5.0)) for t in self.teams} for _, tag in CIRCADIAN_DECAY_TAGS
        }
        self.flight_log: Dict[str, Deque[Tuple[date, float]]] = {t: deque(maxlen=12) for t in self.teams}

    def league_baselines(self) -> Dict[str, float]:
        g, pl = self.lg, self.prev_lg
        return {
            "lg_qsq_pps": (g["qsq_pts"] / g["fga"]) if g["fga"] >= 1000.0 else pl["lg_qsq_pps"],
            "lg_ng_ortg": (100.0 * g["ng_pts"] / g["ng_poss"]) if g["ng_poss"] >= 1000.0 else pl["lg_ng_ortg"],
            "lg_hc_pps": (g["hc_qsq_pts"] / g["hc_fga"]) if g["hc_fga"] >= 800.0 else pl["lg_hc_pps"],
            "lg_tr_pps": (g["tr_qsq_pts"] / g["tr_fga"]) if g["tr_fga"] >= 200.0 else pl["lg_tr_pps"],
            "lg_ast_3p_rate": (g["ast_3m"] / g["fg3m"]) if g["fg3m"] >= 300.0 else pl["lg_ast_3p_rate"],
            "lg_pullup_3_share": (g["pull_3a"] / g["fg3a"]) if g["fg3a"] >= 500.0 else pl["lg_pullup_3_share"],
            "lg_rim_dc_share": (g["rim_dc_fga"] / g["fga"]) if g["fga"] >= 1000.0 else pl["lg_rim_dc_share"],
            "lg_pullup_2_share": (g["pull_2a"] / g["fga"]) if g["fga"] >= 1000.0 else pl["lg_pullup_2_share"],
            "lg_rim_rate": (g["rim_fga"] / g["fga"]) if g["fga"] >= 1000.0 else pl["lg_rim_rate"],
            "lg_rim_excess": ((g["rim_fgm"] - g["qsq_rim_m"]) / g["rim_fga"]) if g["rim_fga"] >= 500.0 else pl["lg_rim_excess"],
        }

    def _solve_ridge(self) -> None:
        if not self.has_pbp:
            for arr in (self.off_s, self.def_s, self.off_f, self.def_f, self.hc_off, self.hc_def, self.tr_off, self.tr_def): arr.fill(0.0)
            return
        n = self.n
        bs = np.linalg.solve(self.A_s + self.reg_s, self.B_s + self.reg_s @ self.P_s)
        self.off_s, self.def_s = bs[:n] - bs[:n].mean(0, keepdims=True), bs[n : 2 * n] - bs[n : 2 * n].mean(0, keepdims=True)
        bf = np.linalg.solve(self.A_f + self.reg_f, self.B_f + self.reg_f @ np.vstack([self.off_s, self.def_s, bs[-1:]]))
        self.off_f, self.def_f = bf[:n] - bf[:n].mean(0, keepdims=True), bf[n : 2 * n] - bf[n : 2 * n].mean(0, keepdims=True)
        bhc = np.linalg.solve(self.A_hc + self.reg_hc, self.B_hc + self.reg_hc @ self.P_hc)
        self.hc_off, self.hc_def = bhc[:n] - bhc[:n].mean(0, keepdims=True), bhc[n : 2 * n] - bhc[n : 2 * n].mean(0, keepdims=True)
        btr = np.linalg.solve(self.A_tr + self.reg_tr, self.B_tr + self.reg_tr @ self.P_tr)[:, 0]
        self.tr_off, self.tr_def = btr[:n] - btr[:n].mean(), btr[n : 2 * n] - btr[n : 2 * n].mean()

    def advance_to_date(self, season: int, cur_date: date) -> None:
        if self.current_season is None: self.current_season = season; self._solve_ridge(); return
        if season > self.current_season:
            self._solve_ridge()
            if self.has_pbp:
                self.prev_lg, n, rc = self.league_baselines(), self.n, self.cfg.prior_season_carry
                self.P_s[:n], self.P_s[n : 2 * n], self.P_s[-1, :2], self.P_s[-1, 2:] = rc * self.off_s, rc * self.def_s, 0.0, 2.0
                self.P_hc[:n], self.P_hc[n : 2 * n] = rc * self.hc_off, rc * self.hc_def
                self.P_tr[:n, 0], self.P_tr[n : 2 * n, 0] = rc * self.tr_off, rc * self.tr_def
            for arr in (self.A_s, self.B_s, self.A_f, self.B_f, self.A_hc, self.B_hc, self.A_tr, self.B_tr): arr.fill(0.0)
            for d_map in (self.acc, self.sk, self.lg):
                for k in d_map: d_map[k] *= self.cfg.profile_season_carry
            self._reset_season_circadian(); self.current_season, self.last_date = season, None; self._solve_ridge(); return
        if self.last_date is not None and (dt := (cur_date - self.last_date).days) > 0:
            gs = math.exp(-math.log(2.0) * float(dt) / self.cfg.decay_half_life_days)
            gf = math.exp(-math.log(2.0) * float(dt) / self.cfg.fast_half_life_days)
            gp = math.exp(-math.log(2.0) * float(dt) / self.cfg.profile_half_life_days)
            self.A_s *= gs; self.B_s *= gs; self.A_hc *= gs; self.B_hc *= gs; self.A_tr *= gs; self.B_tr *= gs; self.A_f *= gf; self.B_f *= gf
            for k in self.acc: self.acc[k] *= gp
            for k in self.lg: self.lg[k] *= gp
        self._solve_ridge()

    def _effective_body_tz(self, team: str, cur_date: date, decay: float, tag: str) -> float:
        home_tz, prev_d = float(self.geo.get(team, {}).get("tz_offset", -5.0)), self.last_game_date[team]
        if prev_d is None: return home_tz
        gap = max(1, (cur_date - prev_d).days)
        off_days, btz = max(0, gap - 1), self.body_tz_map[tag][team]
        if off_days == 0: return btz
        last_v = self.last_venue[team]
        target = home_tz if (gap >= 4 or last_v is None or last_v == team) else float(self.geo.get(last_v, {}).get("tz_offset", home_tz))
        return _move_toward(btz, target, float(off_days) * decay)

    def _prior_miles(self, team: str, cur_date: date, window_days: int) -> float:
        return sum(m for d0, m in self.flight_log[team] if 1 <= (cur_date - d0).days <= window_days)

    def team_snapshot(self, team: str, cur_date: date) -> Dict[str, Any]:
        i, lg, prev_d = self.idx[team], self.league_baselines(), self.last_game_date[team]
        rest_days = 3 if prev_d is None else max(0, min(7, (cur_date - prev_d).days - 1))
        home_tz = float(self.geo.get(team, {}).get("tz_offset", -5.0))
        btz_map = {tag: self._effective_body_tz(team, cur_date, dec, tag) for dec, tag in CIRCADIAN_DECAY_TAGS}
        def_tag = f"d{int(round(self.cfg.default_body_tz_decay * 100))}"
        snap: Dict[str, Any] = {
            "has_pbp": self.has_pbp, "last_game_date": str(prev_d) if prev_d else None,
            "last_venue": self.last_venue[team], "rest_days": rest_days, "is_b2b": rest_days == 0,
            "consec_road": self.consec_road[team], "trip_min_tz": self.trip_min_tz[team], "trip_max_tz": self.trip_max_tz[team],
            "home_tz": home_tz, "body_tz": btz_map.get(def_tag, btz_map["d100"]), "body_tz_by_decay": btz_map,
            "prior_miles_5d": self._prior_miles(team, cur_date, 5), "prior_miles_7d": self._prior_miles(team, cur_date, 7),
        }
        if not self.has_pbp:
            snap.update({
                "qsq_off_pps": lg["lg_qsq_pps"], "qsq_def_pps": lg["lg_qsq_pps"], "qsq_net": 0.0,
                "qsq_off_luck": 0.0, "qsq_def_luck": 0.0, "qsq_luck_resid": 0.0, "qsq_raw_off_luck": 0.0, "qsq_raw_def_luck": 0.0,
                "qsq_ng_ortg": lg["lg_ng_ortg"], "qsq_ng_drtg": lg["lg_ng_ortg"], "qsq_ng_net": 0.0,
                "qsq_zreg_drtg": lg["lg_ng_ortg"], "qsq_ng_zreg_drtg": lg["lg_ng_ortg"], "qsq_ng_def_luck": 0.0,
                "qsq_fast_net_delta": 0.0, "qsq_fast_def_delta": 0.0, "qsq_hc_off_pps": lg["lg_hc_pps"],
                "qsq_hc_def_pps": lg["lg_hc_pps"], "qsq_hc_net": 0.0, "qsq_hc_def_luck": 0.0,
                "qsq_trans_off_pps": lg["lg_tr_pps"], "qsq_trans_def_pps": lg["lg_tr_pps"], "qsq_trans_net": 0.0,
                "assisted_3p_rate": lg["lg_ast_3p_rate"], "opp_assisted_3p_rate": lg["lg_ast_3p_rate"],
                "unassisted_pullup_3_share": lg["lg_pullup_3_share"], "opp_unassisted_pullup_3_share": lg["lg_pullup_3_share"],
                "rim_dunk_cut_share": lg["lg_rim_dc_share"], "opp_rim_dunk_cut_share": lg["lg_rim_dc_share"],
                "pullup_2_share": lg["lg_pullup_2_share"], "qsq_rim_rate": lg["lg_rim_rate"], "qsq_opp_rim_fg_vs_exp": 0.0,
            })
            return snap
        a, c = self.acc, self.cfg
        oq, dq, oa, da = float(self.off_s[i, 0]), float(self.def_s[i, 0]), float(self.off_s[i, 1]), float(self.def_s[i, 1])
        ong, dng, dng_a, dzr, dng_zr = float(self.off_s[i, 2]), float(self.def_s[i, 2]), float(self.def_s[i, 3]), float(self.def_s[i, 4]), float(self.def_s[i, 5])
        oq_f, dq_f = float(self.off_f[i, 0]), float(self.def_f[i, 0])
        ohc, dhc, dhc_a, otr, dtr = float(self.hc_off[i, 0]), float(self.hc_def[i, 0]), float(self.hc_def[i, 1]), float(self.tr_off[i]), float(self.tr_def[i])
        fga, ofga = float(a["fga"][i]), float(a["opp_fga"][i])
        _rt = lambda num, den, pk, lv: (num + pk * lv) / (den + pk)
        snap.update({
            "qsq_off_pps": lg["lg_qsq_pps"] + oq, "qsq_def_pps": lg["lg_qsq_pps"] + dq, "qsq_net": oq - dq,
            "qsq_off_luck": oa - oq, "qsq_def_luck": da - dq, "qsq_luck_resid": (oa - oq) - (da - dq),
            "qsq_raw_off_luck": float(a["fg_pts"][i] - a["qsq_pts"][i]) / (fga + c.prior_fga_rate),
            "qsq_raw_def_luck": float(a["opp_fg_pts"][i] - a["opp_qsq_pts"][i]) / (ofga + c.prior_fga_rate),
            "qsq_ng_ortg": lg["lg_ng_ortg"] + ong, "qsq_ng_drtg": lg["lg_ng_ortg"] + dng, "qsq_ng_net": ong - dng,
            "qsq_zreg_drtg": lg["lg_ng_ortg"] + dzr, "qsq_ng_zreg_drtg": lg["lg_ng_ortg"] + dng_zr,
            "qsq_ng_def_luck": dng_a - dng, "qsq_fast_net_delta": (oq_f - dq_f) - (oq - dq), "qsq_fast_def_delta": dq_f - dq,
            "qsq_hc_off_pps": lg["lg_hc_pps"] + ohc, "qsq_hc_def_pps": lg["lg_hc_pps"] + dhc, "qsq_hc_net": ohc - dhc,
            "qsq_hc_def_luck": dhc_a - dhc, "qsq_trans_off_pps": lg["lg_tr_pps"] + otr, "qsq_trans_def_pps": lg["lg_tr_pps"] + dtr,
            "qsq_trans_net": otr - dtr,
            "assisted_3p_rate": _rt(float(a["ast_3m"][i]), float(a["fg3m"][i]), c.prior_fg3m_ast, lg["lg_ast_3p_rate"]),
            "opp_assisted_3p_rate": _rt(float(a["opp_ast_3m"][i]), float(a["opp_fg3m"][i]), c.prior_fg3m_ast, lg["lg_ast_3p_rate"]),
            "unassisted_pullup_3_share": _rt(float(a["pull_3a"][i]), float(a["fg3a"][i]), c.prior_fg3a_pull, lg["lg_pullup_3_share"]),
            "opp_unassisted_pullup_3_share": _rt(float(a["opp_pull_3a"][i]), float(a["opp_fg3a"][i]), c.prior_fg3a_pull, lg["lg_pullup_3_share"]),
            "rim_dunk_cut_share": _rt(float(a["rim_dc_fga"][i]), fga, c.prior_fga_rate, lg["lg_rim_dc_share"]),
            "opp_rim_dunk_cut_share": _rt(float(a["opp_rim_dc_fga"][i]), ofga, c.prior_fga_rate, lg["lg_rim_dc_share"]),
            "pullup_2_share": _rt(float(a["pull_2a"][i]), fga, c.prior_fga_rate, lg["lg_pullup_2_share"]),
            "qsq_rim_rate": _rt(float(a["rim_fga"][i]), fga, c.prior_fga_rate, lg["lg_rim_rate"]),
            "qsq_opp_rim_fg_vs_exp": float(a["opp_rim_fgm"][i] - a["opp_qsq_rim_m"][i]) / (float(a["opp_rim_fga"][i]) + c.prior_zone_fga),
        })
        return snap

    def ingest_date_games(self, cur_date: date, day_rows: List[Any], qsq_lookup: Dict[str, Dict[str, float]]) -> None:
        """Ingest outcomes, circadian flights, & qSQ PBP strictly AFTER emitting `cur_date`."""
        lg, n, c = self.league_baselines(), self.n, self.cfg
        for row in day_rows:
            gid, ht, at = str(row.game_id), str(row.home_team), str(row.away_team)
            hi, ai, is_neu = self.idx[ht], self.idx[at], bool(row.is_neutral)
            hca_sign, v_id = (0.0 if is_neu else 1.0), (None if is_neu else ht)
            for tm in (ht, at):
                prev_v = self.last_venue[tm]
                if (not is_neu) and prev_v is not None and prev_v != ht:
                    ga, gb = self.geo.get(prev_v, {}), self.geo.get(ht, {})
                    if ga and gb:
                        self.flight_log[tm].append((cur_date, haversine_miles(float(ga["lat"]), float(ga["lon"]), float(gb["lat"]), float(gb["lon"]))))
                if not is_neu:
                    v_tz = float(self.geo.get(ht, {}).get("tz_offset", -5.0))
                    for dec, tag in CIRCADIAN_DECAY_TAGS:
                        self.body_tz_map[tag][tm] = _move_toward(self._effective_body_tz(tm, cur_date, dec, tag), v_tz, dec)
                if is_neu:
                    self.consec_road[tm] += 1
                elif tm == ht:
                    self.consec_road[tm] = 0
                    self.trip_min_tz[tm] = self.trip_max_tz[tm] = float(self.geo.get(tm, {}).get("tz_offset", -5.0))
                else:
                    v_tz = float(self.geo.get(ht, {}).get("tz_offset", -5.0))
                    self.trip_min_tz[tm] = v_tz if self.consec_road[tm] == 0 else min(self.trip_min_tz[tm], v_tz)
                    self.trip_max_tz[tm] = v_tz if self.consec_road[tm] == 0 else max(self.trip_max_tz[tm], v_tz)
                    self.consec_road[tm] += 1
                self.last_game_date[tm], self.last_venue[tm] = cur_date, v_id

            q = qsq_lookup.get(gid)
            if q is None or q.get("fga_h", 0.0) < 20.0 or q.get("fga_a", 0.0) < 20.0:
                continue
            self.has_pbp = True
            poss, fh, fa, hp, ap = float(q["poss"]), float(q["fga_h"]), float(q["fga_a"]), float(q["home_score"]), float(q["away_score"])
            wt = poss / 100.0
            ng_sh, ng_sa = max(1.0, float(q["ng_fga_h"])) / fh, max(1.0, float(q["ng_fga_a"])) / fa
            ft_h, ft_a = max(0.0, hp - float(q["fg_pts_h"])) * ng_sh, max(0.0, ap - float(q["fg_pts_a"])) * ng_sa
            ng_poss = max(20.0, poss * 0.5 * (ng_sh + ng_sa))

            def _ortgs(p1: float, p2: float, ps: float) -> Tuple[float, float]:
                sh = 0.5 * (_soft_cap_delta(p1 - p2, c.margin_soft_cap) - (p1 - p2))
                return 100.0 * (p1 + sh) / ps, 100.0 * (p2 - sh) / ps

            nq_h, nq_a = _ortgs(float(q["ng_qsq_pts_h"]) + ft_h, float(q["ng_qsq_pts_a"]) + ft_a, ng_poss)
            na_h, na_a = _ortgs(float(q["ng_fg_pts_h"]) + ft_h, float(q["ng_fg_pts_a"]) + ft_a, ng_poss)
            sk, wm, wr = self.sk, c.zreg_mid_weight, c.zreg_rim_weight
            h3s, a3s = (sk["fg3m"][hi] - sk["qsq_3m"][hi]) / (sk["fg3a"][hi] + c.prior_skill_3p), (sk["fg3m"][ai] - sk["qsq_3m"][ai]) / (sk["fg3a"][ai] + c.prior_skill_3p)
            hms, ams = (sk["mid_fgm"][hi] - sk["qsq_mid_m"][hi]) / (sk["mid_fga"][hi] + c.prior_skill_mid), (sk["mid_fgm"][ai] - sk["qsq_mid_m"][ai]) / (sk["mid_fga"][ai] + c.prior_skill_mid)
            hrs, ars = (sk["rim_fgm"][hi] - sk["qsq_rim_m"][hi]) / (sk["rim_fga"][hi] + c.prior_skill_mid), (sk["rim_fgm"][ai] - sk["qsq_rim_m"][ai]) / (sk["rim_fga"][ai] + c.prior_skill_mid)
            zr_h = hp - 3.0 * ((q["fg3m_h"] - q["qsq_3m_h"]) - q["fg3a_h"] * h3s) - wm * 2.0 * ((q["mid_fgm_h"] - q["qsq_mid_m_h"]) - q["mid_fga_h"] * hms) - wr * 2.0 * ((q["rim_fgm_h"] - q["qsq_rim_m_h"]) - q["rim_fga_h"] * hrs)
            zr_a = ap - 3.0 * ((q["fg3m_a"] - q["qsq_3m_a"]) - q["fg3a_a"] * a3s) - wm * 2.0 * ((q["mid_fgm_a"] - q["qsq_mid_m_a"]) - q["mid_fga_a"] * ams) - wr * 2.0 * ((q["rim_fgm_a"] - q["qsq_rim_m_a"]) - q["rim_fga_a"] * ars)
            nzr_h = (float(q["ng_fg_pts_h"]) + ft_h) - 3.0 * ((q["ng_fg3m_h"] - q["ng_qsq_3m_h"]) - q["ng_fg3a_h"] * h3s) - wm * 2.0 * ((q["ng_mid_fgm_h"] - q["ng_qsq_mid_m_h"]) - q["ng_mid_fga_h"] * hms) - wr * 2.0 * ((q["ng_rim_fgm_h"] - q["ng_qsq_rim_m_h"]) - q["ng_rim_fga_h"] * hrs)
            nzr_a = (float(q["ng_fg_pts_a"]) + ft_a) - 3.0 * ((q["ng_fg3m_a"] - q["ng_qsq_3m_a"]) - q["ng_fg3a_a"] * a3s) - wm * 2.0 * ((q["ng_mid_fgm_a"] - q["ng_qsq_mid_m_a"]) - q["ng_mid_fga_a"] * ams) - wr * 2.0 * ((q["ng_rim_fgm_a"] - q["ng_qsq_rim_m_a"]) - q["ng_rim_fga_a"] * ars)
            o4_h, o4_a = _ortgs(zr_h, zr_a, poss)
            o5_h, o5_a = _ortgs(nzr_h, nzr_a, ng_poss)
            yh = np.array([float(q["qsq_pts_h"]) / fh - lg["lg_qsq_pps"], float(q["fg_pts_h"]) / fh - lg["lg_qsq_pps"], nq_h - lg["lg_ng_ortg"], na_h - lg["lg_ng_ortg"], o4_h - lg["lg_ng_ortg"], o5_h - lg["lg_ng_ortg"]])
            ya = np.array([float(q["qsq_pts_a"]) / fa - lg["lg_qsq_pps"], float(q["fg_pts_a"]) / fa - lg["lg_qsq_pps"], nq_a - lg["lg_ng_ortg"], na_a - lg["lg_ng_ortg"], o4_a - lg["lg_ng_ortg"], o5_a - lg["lg_ng_ortg"]])
            rank1_od_update(self.A_s, self.B_s, hi, ai, n, hca_sign, wt, yh, ya)
            rank1_od_update(self.A_f, self.B_f, hi, ai, n, hca_sign, wt, yh, ya)

            hcf_h, hcf_a = float(q["hc_fga_h"]), float(q["hc_fga_a"])
            if hcf_h >= 15.0 and hcf_a >= 15.0:
                rank1_od_update(self.A_hc, self.B_hc, hi, ai, n, hca_sign, 0.5 * (hcf_h + hcf_a) / 70.0,
                    np.array([float(q["hc_qsq_pts_h"]) / hcf_h - lg["lg_hc_pps"], float(q["hc_fg_pts_h"]) / hcf_h - lg["lg_hc_pps"]]),
                    np.array([float(q["hc_qsq_pts_a"]) / hcf_a - lg["lg_hc_pps"], float(q["hc_fg_pts_a"]) / hcf_a - lg["lg_hc_pps"]]))
            trf_h, trf_a = float(q["tr_fga_h"]), float(q["tr_fga_a"])
            if trf_h >= 3.0 and trf_a >= 3.0:
                rank1_od_update(self.A_tr, self.B_tr, hi, ai, n, hca_sign, 0.5 * (trf_h + trf_a) / 16.0,
                    np.array([float(q["tr_qsq_pts_h"]) / trf_h - lg["lg_tr_pps"]]), np.array([float(q["tr_qsq_pts_a"]) / trf_a - lg["lg_tr_pps"]]))

            self.lg["qsq_pts"] += float(q["qsq_pts_h"] + q["qsq_pts_a"]); self.lg["fga"] += fh + fa
            self.lg["ng_pts"] += float(q["ng_fg_pts_h"] + ft_h + q["ng_fg_pts_a"] + ft_a); self.lg["ng_poss"] += 2.0 * ng_poss
            self.lg["hc_qsq_pts"] += float(q["hc_qsq_pts_h"] + q["hc_qsq_pts_a"]); self.lg["hc_fga"] += hcf_h + hcf_a
            self.lg["tr_qsq_pts"] += float(q["tr_qsq_pts_h"] + q["tr_qsq_pts_a"]); self.lg["tr_fga"] += trf_h + trf_a
            for k in ("fg3a", "fg3m", "ast_3m", "pull_3a", "rim_dc_fga", "pull_2a", "rim_fga", "rim_fgm", "qsq_rim_m"):
                self.lg[k] += float(q[f"{k}_h"] + q[f"{k}_a"])
            for k in self._SK_KEYS:
                self.sk[k][hi] += float(q[f"{k}_h"]); self.sk[k][ai] += float(q[f"{k}_a"])
            for k in ("fga", "fg_pts", "qsq_pts", "fg3a", "fg3m", "ast_3m", "pull_3a", "rim_dc_fga", "pull_2a", "rim_fga"):
                hv, av = float(q[f"{k}_h"]), float(q[f"{k}_a"])
                self.acc[k][hi] += hv; self.acc[k][ai] += av
                if (ok := f"opp_{k}") in self.acc:
                    self.acc[ok][hi] += av; self.acc[ok][ai] += hv
            self.acc["opp_rim_fgm"][hi] += float(q["rim_fgm_a"]); self.acc["opp_rim_fgm"][ai] += float(q["rim_fgm_h"])
            self.acc["opp_qsq_rim_m"][hi] += float(q["qsq_rim_m_a"]); self.acc["opp_qsq_rim_m"][ai] += float(q["qsq_rim_m_h"])
        self.last_date = cur_date


def compute_qsq_v10_matchup_features(
    hs: Mapping[str, Any], as_: Mapping[str, Any], lg: Mapping[str, float], *,
    home_team: str, away_team: str, geo: Mapping[str, Mapping[str, Any]],
    is_neutral: bool = False, tip_hour_et: float = 19.5, cfg: Optional[QSQV10Config] = None,
) -> Dict[str, float]:
    """Compute strictly PIT & exact neutral-antisymmetric qSQ + Circadian matchup features."""
    c = cfg or QSQV10Config()
    def_tag = f"d{int(round(c.default_body_tz_decay * 100))}"
    h_b2b, a_b2b = (1.0 if bool(hs["is_b2b"]) else 0.0), (1.0 if bool(as_["is_b2b"]) else 0.0)
    a_road_b2b = 1.0 if (bool(as_["is_b2b"]) and (not is_neutral or (as_["last_venue"] is not None and as_["last_venue"] != away_team))) else 0.0
    out: Dict[str, float] = {}
    if is_neutral:
        for k in QSQ_V10_NEUTRAL_ZERO_FEATURES:
            out[k] = 0.0
        h_m5, a_m5 = float(hs["prior_miles_5d"]), float(as_["prior_miles_5d"])
        h_m7, a_m7 = float(hs["prior_miles_7d"]), float(as_["prior_miles_7d"])
    else:
        v_tz = float(geo.get(home_team, {}).get("tz_offset", -5.0))
        hb_map, ab_map = hs["body_tz_by_decay"], as_["body_tz_by_decay"]
        for _, tag in CIRCADIAN_DECAY_TAGS:
            hb, ab = float(hb_map[tag]), float(ab_map[tag])
            w2e_h, w2e_a = max(0.0, v_tz - hb), max(0.0, v_tz - ab)
            out[f"w2e_tz_jetlag_{tag}"] = w2e_h - w2e_a
            out[f"e2w_tz_jetlag_{tag}"] = max(0.0, hb - v_tz) - max(0.0, ab - v_tz)
            out[f"w2e_x_b2b_{tag}"] = w2e_h * h_b2b - w2e_a * a_b2b
        out["east_to_west_tz_jetlag"], out["w2e_x_b2b"] = out[f"e2w_tz_jetlag_{def_tag}"], out[f"w2e_x_b2b_{def_tag}"]
        cr_h, h_tz, min_tz, max_tz = int(hs["consec_road"]), float(hs["home_tz"]), float(hs["trip_min_tz"]), float(hs["trip_max_tz"])
        hrw = 1.0 if (cr_h >= 1 and min_tz <= h_tz - 1.0) else 0.0
        hrs = 1.0 if (cr_h >= 1 and min_tz >= h_tz and max_tz <= h_tz) else 0.0
        out["home_return_from_west_roadtrip"], out["home_return_same_tz_roadtrip"] = hrw, hrs
        out["home_return_circadian_net"] = hrs - hrw
        out["home_return_from_west_tz_mag"] = max(0.0, h_tz - min_tz) if cr_h >= 1 else 0.0
        out["home_return_from_west_2plus"] = 1.0 if (cr_h >= 2 and min_tz <= h_tz - 2.0) else 0.0
        _, _, alt_shock = _compute_travel_context(home_team, str(as_["last_venue"] or away_team), dict(geo))
        out["altitude_x_b2b"], out["altitude_x_road_b2b"] = alt_shock * a_b2b, alt_shock * a_road_b2b

        def _leg(prev_v: Optional[str]) -> float:
            if prev_v is None or prev_v == home_team:
                return 0.0
            ga, gb = geo.get(prev_v, {}), geo.get(home_team, {})
            return haversine_miles(float(ga["lat"]), float(ga["lon"]), float(gb["lat"]), float(gb["lon"])) if (ga and gb) else 0.0

        hl, al = _leg(hs["last_venue"]), _leg(as_["last_venue"])
        h_m5, a_m5 = float(hs["prior_miles_5d"]) + hl, float(as_["prior_miles_5d"]) + al
        h_m7, a_m7 = float(hs["prior_miles_7d"]) + hl, float(as_["prior_miles_7d"]) + al

    is_early = float(tip_hour_et) < c.early_tip_et_hour
    out["early_tip_west_team_flag"] = (1.0 if (is_early and float(hs["body_tz"]) <= c.west_tz_threshold) else 0.0) - (1.0 if (is_early and float(as_["body_tz"]) <= c.west_tz_threshold) else 0.0)
    out["early_tip_west_home_tz_flag"] = (1.0 if (is_early and float(hs["home_tz"]) <= c.west_tz_threshold) else 0.0) - (1.0 if (is_early and float(as_["home_tz"]) <= c.west_tz_threshold) else 0.0)
    out["cumulative_miles_5d_diff"], out["cumulative_miles_7d_diff"] = (h_m5 - a_m5) / 1000.0, (h_m7 - a_m7) / 1000.0

    if bool(hs.get("has_pbp")) and bool(as_.get("has_pbp")):
        for out_k, in_k in _DIFF_PAIRS:
            out[out_k] = float(hs[in_k]) - float(as_[in_k])
        lg_r, lg_rex = float(lg["lg_rim_rate"]), float(lg["lg_rim_excess"])
        lg_rdc, lg_p3 = float(lg["lg_rim_dc_share"]), float(lg["lg_pullup_3_share"])
        out["qsq_rim_collision_ctr_diff"] = (float(hs["qsq_rim_rate"]) - lg_r) * (float(as_["qsq_opp_rim_fg_vs_exp"]) - lg_rex) - (float(as_["qsq_rim_rate"]) - lg_r) * (float(hs["qsq_opp_rim_fg_vs_exp"]) - lg_rex)
        out["qsq_creation_collision_diff"] = (float(hs["rim_dunk_cut_share"]) - lg_rdc) * (float(as_["opp_rim_dunk_cut_share"]) - lg_rdc) - (float(as_["rim_dunk_cut_share"]) - lg_rdc) * (float(hs["opp_rim_dunk_cut_share"]) - lg_rdc)
        out["qsq_pullup3_collision_diff"] = (float(hs["unassisted_pullup_3_share"]) - lg_p3) * (float(as_["opp_unassisted_pullup_3_share"]) - lg_p3) - (float(as_["unassisted_pullup_3_share"]) - lg_p3) * (float(hs["opp_unassisted_pullup_3_share"]) - lg_p3)
    else:
        for grp in ("qsq_ratings", "qsq_luck", "qsq_creation_style", "qsq_hc_trans"):
            for k in QSQ_V10_GROUPS[grp]:
                out[k] = 0.0
    return out


def _run_chronological_qsq(
    games_df: pd.DataFrame, qsq_games_df: pd.DataFrame, cfg: QSQV10Config, raw_dir: Path, *,
    tip_lookup: Optional[Dict[str, float]] = None, emit_rows: bool = True,
) -> Tuple[List[Dict[str, Any]], _ChronologicalQSQState, Optional[date]]:
    geo = load_arenas_geo()
    st_keep = [2, 3] if cfg.include_prior_playoffs else [2]
    ordered = games_df[games_df["season_type"].isin(st_keep)].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)) | set(geo.keys()))
    state = _ChronologicalQSQState(teams, geo, cfg)
    if ordered.empty:
        return [], state, None
    qsq_lookup = _build_qsq_lookup(qsq_games_df)
    if tip_lookup is None:
        tip_lookup = _load_tip_hours(sorted(int(s) for s in ordered["season"].unique()), set(ordered["game_id"].astype(str)), raw_dir)
    records: List[Dict[str, Any]] = []
    last_d: Optional[date] = None
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str, day_rows = str(game_date)[:10], list(grp.itertuples(index=False))
        cur_date = _parse_iso_date(date_str)
        state.advance_to_date(max(int(r.season) for r in day_rows), cur_date)
        if emit_rows:
            lg = state.league_baselines()
            for row in day_rows:
                gid, ht, at = str(row.game_id), str(row.home_team), str(row.away_team)
                feats = compute_qsq_v10_matchup_features(
                    state.team_snapshot(ht, cur_date), state.team_snapshot(at, cur_date), lg,
                    home_team=ht, away_team=at, geo=geo, is_neutral=bool(row.is_neutral),
                    tip_hour_et=float(tip_lookup.get(gid, 19.5)), cfg=cfg,
                )
                records.append({
                    "game_id": gid, "season": int(row.season), "season_type": int(row.season_type), "game_date": date_str,
                    "home_team": ht, "away_team": at, "is_neutral": bool(row.is_neutral), "qsq_has_pbp": 1.0 if state.has_pbp else 0.0, **feats,
                })
        state.ingest_date_games(cur_date, day_rows, qsq_lookup)
        last_d = cur_date
    return records, state, last_d


def build_pit_qsq_v10(
    games_df: Optional[pd.DataFrame] = None, *, qsq_games_df: Optional[pd.DataFrame] = None,
    config: Optional[QSQV10Config] = None, raw_dir: Path = RAW_DATA_DIR,
    reg_cache_path: Optional[Path] = DEFAULT_QSQ_REG_CACHE, po_cache_path: Optional[Path] = DEFAULT_QSQ_PO_CACHE,
    games_cache_path: Optional[Path] = DEFAULT_QSQ_GAMES_CACHE, force_rebuild: bool = False,
    tip_lookup: Optional[Dict[str, float]] = None, pbp_overrides: Optional[Dict[int, pd.DataFrame]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build (or load cached) strictly PIT v10 qSQ + Circadian tables for RegSeason & Playoffs."""
    cfg = config or QSQV10Config()
    if (
        not force_rebuild and games_df is None and qsq_games_df is None and pbp_overrides is None
        and reg_cache_path is not None and po_cache_path is not None
        and Path(reg_cache_path).is_file() and Path(po_cache_path).is_file()
    ):
        return pd.read_parquet(reg_cache_path), pd.read_parquet(po_cache_path)
    gdf = pd.read_parquet(raw_dir / "canonical_games.parquet") if games_df is None else games_df
    qdf = qsq_games_df if qsq_games_df is not None else build_pit_qsq_games_table(
        gdf, raw_dir=raw_dir, config=cfg, cache_path=games_cache_path, force_rebuild=force_rebuild, pbp_overrides=pbp_overrides,
    )
    records, _, _ = _run_chronological_qsq(gdf, qdf, cfg, raw_dir, tip_lookup=tip_lookup, emit_rows=True)
    full_df = pd.DataFrame(records)
    reg_df, po_df = full_df[full_df["season_type"] == 2].reset_index(drop=True), full_df[full_df["season_type"] == 3].reset_index(drop=True)
    if pbp_overrides is None:
        for df_part, dest in ((reg_df, reg_cache_path), (po_df, po_cache_path)):
            if dest is not None:
                p = Path(dest); p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(".parquet.tmp"); df_part.to_parquet(tmp, index=False); tmp.replace(p)
    return reg_df, po_df


def export_latest_team_qsq_v10(
    season: int = 2027, games_df: Optional[pd.DataFrame] = None, raw_dir: Path = RAW_DATA_DIR, *,
    qsq_games_df: Optional[pd.DataFrame] = None, as_of_date: Optional[str] = None, config: Optional[QSQV10Config] = None,
) -> Dict[str, Any]:
    """Export pure-JSON per-team PIT qSQ & circadian scalars for live serving & UI qSQ card."""
    cfg = config or QSQV10Config()
    gdf = pd.read_parquet(raw_dir / "canonical_games.parquet") if games_df is None else games_df
    qdf = qsq_games_df if qsq_games_df is not None else build_pit_qsq_games_table(
        gdf, raw_dir=raw_dir, config=cfg, cache_path=raw_dir / "pit_qsq_games_v10.parquet"
    )
    if as_of_date is not None:
        cut = str(as_of_date)[:10]
        g_sub, q_sub = gdf[gdf["game_date"].astype(str).str[:10] < cut].copy(), qdf[qdf["game_date"].astype(str).str[:10] < cut].copy()
    else:
        g_sub, q_sub = gdf, qdf
    _, state, last_d = _run_chronological_qsq(g_sub, q_sub, cfg, raw_dir, emit_rows=False)
    target_d = _parse_iso_date(as_of_date) if as_of_date is not None else (last_d or date.today())
    state.advance_to_date(int(season), target_d)
    float_keys = (
        "qsq_off_pps", "qsq_def_pps", "qsq_net", "qsq_luck_resid", "qsq_off_luck", "qsq_def_luck", "qsq_raw_off_luck",
        "qsq_raw_def_luck", "qsq_ng_ortg", "qsq_ng_drtg", "qsq_ng_net", "qsq_zreg_drtg", "qsq_ng_zreg_drtg",
        "qsq_ng_def_luck", "qsq_fast_net_delta", "qsq_fast_def_delta", "qsq_hc_off_pps", "qsq_hc_def_pps", "qsq_hc_net",
        "qsq_hc_def_luck", "qsq_trans_off_pps", "qsq_trans_def_pps", "qsq_trans_net", "assisted_3p_rate",
        "opp_assisted_3p_rate", "unassisted_pullup_3_share", "opp_unassisted_pullup_3_share", "rim_dunk_cut_share",
        "opp_rim_dunk_cut_share", "pullup_2_share", "qsq_rim_rate", "qsq_opp_rim_fg_vs_exp",
        "body_tz", "home_tz", "trip_min_tz", "trip_max_tz", "prior_miles_5d", "prior_miles_7d",
    )
    teams_out: Dict[str, Dict[str, Any]] = {}
    for tid in state.teams:
        ts = state.team_snapshot(tid, target_d)
        rec: Dict[str, Any] = {
            "has_pbp": bool(ts["has_pbp"]), "last_game_date": ts["last_game_date"], "last_venue": ts["last_venue"],
            "rest_days": int(ts["rest_days"]), "is_b2b": bool(ts["is_b2b"]), "consec_road": int(ts["consec_road"]),
            "body_tz_by_decay": {k: round(float(v), 4) for k, v in ts["body_tz_by_decay"].items()},
        }
        for k in float_keys:
            rec[k] = round(float(ts[k]), 6)
        teams_out[tid] = rec
    return {
        "schema_version": 1, "season": int(season), "as_of_date": str(target_d),
        "optimal_body_tz_decay": float(cfg.default_body_tz_decay),
        "league_baselines": {k: round(float(v), 6) for k, v in state.league_baselines().items()},
        "teams": teams_out,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build & inspect PIT 2nd-Gen qSQ & Circadian cache.")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--export-season", type=int, default=2027)
    args = parser.parse_args(argv)
    reg_df, po_df = build_pit_qsq_v10(force_rebuild=args.rebuild)
    print(f"Built pit_qsq_v10: reg={reg_df.shape} (seasons {int(reg_df['season'].min())}..{int(reg_df['season'].max())}), playoffs={po_df.shape}")
    snap = export_latest_team_qsq_v10(season=args.export_season)
    top5 = sorted(snap["teams"].items(), key=lambda kv: kv[1]["qsq_net"], reverse=True)[:5]
    print(f"Latest {args.export_season} qSQ ({snap['as_of_date']}): top-5 qSQ Net = " + ", ".join(f"{t.upper()}({v['qsq_net']:+.4f} pps, off={v['qsq_off_pps']:.3f}, def={v['qsq_def_pps']:.3f})" for t, v in top5))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
