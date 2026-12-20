"""Strictly zero-leakage Point-in-Time (PIT) NBA Spatial Shot-Quality (`xEFG%`) engine.

Extracts spatial shot-quality (`xFG%`, `xEFG%`), zone-decomposed shot luck, and NBA
style-collision features from play-by-play shot coordinates (`play_by_play_{2019..2027}.parquet`)
with ZERO lookahead:
  1. Expected shot-make (`xFG%`) models for season `s` are trained strictly on past
     seasons `< s` (fixed NBA geometric priors for 2019; expanding `2019..s-1` for
     2020..2027). Outcome-leaking labels (`is_assisted`, `is_blocked`, `is_and_one`,
     2026+ missed-only `heave` family) are strictly excluded.
  2. Game-team shot-quality aggregates are cached to `data/raw/pit_shot_quality.parquet`.
  3. A chronological date-by-date state machine emits pre-game features on date `d`
     strictly from completed games `< d` (pre-PBP seasons `2015-2018` emit neutral `0.0`).
  4. `export_latest_team_shot_quality(season=2027)` provides bit-for-bit live parity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit

from ml.features_pit_helpers import REPO_ROOT, _parse_iso_date, _soft_cap_delta, load_arenas_geo, rank1_od_update

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_SHOT_QUALITY_CACHE = RAW_DATA_DIR / "pit_shot_quality.parquet"
PBP_SEASONS: Tuple[int, ...] = tuple(range(2019, 2028))

_DEFAULT_LG_ORTG = 112.0
_DEFAULT_LG_XEFG = 0.535
_DEFAULT_ZONE_PRIOR_FG: Tuple[float, ...] = (
    0.66, 0.59, 0.54, 0.44, 0.41, 0.43, 0.41, 0.40,
    0.385, 0.360, 0.355, 0.335, 0.290, 0.050,
)
_SHOT_FAMILIES: Tuple[str, ...] = ("dunk", "layup", "hook", "tip")
_PBP_BASE_COLS: Tuple[str, ...] = (
    "game_id", "season", "season_type", "team_id", "home_team_id", "away_team_id",
    "is_field_goal", "is_made_shot", "score_value", "coordinate_x_raw", "coordinate_y_raw",
    "shot_distance", "shot_family", "text", "is_transition", "is_second_chance_play",
    "is_end_period_heave", "is_garbage_time", "seconds_into_possession",
)


@dataclass(frozen=True)
class ShotQualityConfig:
    """Hyperparameters for strictly PIT spatial shot-quality Ridge & style accumulators."""

    ridge_alpha: float = 10.0
    ridge_alpha_fast: float = 9.0
    hca_ridge_alpha: float = 1.0
    decay_half_life_days: float = 70.0
    half_life_fast_days: float = 7.0
    prior_season_carry: float = 0.38
    margin_soft_cap: float = 14.0
    profile_half_life_days: float = 65.0
    profile_season_carry: float = 0.45
    prior_fga_rate: float = 400.0
    prior_zone_fga: float = 180.0
    prior_skill_3p_fga: float = 700.0
    prior_skill_mid_fga: float = 500.0
    zreg_mid_weight: float = 0.45
    include_prior_playoffs: bool = True


def _safe_dist(df: pd.DataFrame, r: np.ndarray) -> np.ndarray:
    raw = df["shot_distance"].to_numpy(dtype=np.float64)
    return np.where(np.isnan(raw), r, raw)


def _classify_3pt(df: pd.DataFrame, abs_x: np.ndarray, y: np.ndarray, r: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Classify 2PT vs 3PT across all 2019-2027 PBP schemas (>99.94% boxscore accuracy)."""
    made = df["is_made_shot"].to_numpy(dtype=bool)
    sv = df["score_value"].fillna(0).to_numpy(dtype=np.float64)
    is3_made = made & (sv == 3.0)
    is3_txt = df["text"].fillna("").str.contains("three point", case=False).to_numpy()
    is3_geo = ((y <= 9.0) & (abs_x >= 22.0)) | ((y > 9.0) & (r >= 23.75)) | (dist >= 24.0)
    if "points_attempted" in df.columns:
        pa_raw = df["points_attempted"].fillna(0).to_numpy(dtype=np.float64)
        valid_pa = (pa_raw == 2.0) | (pa_raw == 3.0)
        is3_miss = np.where(valid_pa, pa_raw == 3.0, is3_txt | is3_geo)
    else:
        is3_miss = is3_txt | is3_geo
    return np.where(made, is3_made, is3_miss)


def _extract_season_shots(pbp_path: Path) -> pd.DataFrame:
    """Load and standardize field-goal attempts from one season's PBP Parquet."""
    avail = set(pq.ParquetFile(pbp_path).schema.names)
    cols = [c for c in _PBP_BASE_COLS if c in avail]
    if "points_attempted" in avail:
        cols.append("points_attempted")
    df = pd.read_parquet(pbp_path, columns=cols)
    fg = df[(df["is_field_goal"] == True) & (df["season_type"].isin([2, 3]))].copy()  # noqa: E712
    if fg.empty:
        return pd.DataFrame()

    abs_x = np.abs(fg["coordinate_x_raw"].to_numpy(dtype=np.float64) - 25.0)
    y = fg["coordinate_y_raw"].to_numpy(dtype=np.float64)
    r = np.sqrt(abs_x * abs_x + y * y)
    dist = _safe_dist(fg, r)
    pa = np.where(_classify_3pt(fg, abs_x, y, r, dist), 3, 2).astype(np.int8)

    zone = np.zeros(len(fg), dtype=np.int8)
    for code, mask in (
        (1, (pa == 2) & (dist > 1.0) & (dist <= 3.0)),
        (2, (pa == 2) & (dist > 3.0) & (dist <= 4.0)),
        (3, (pa == 2) & (dist > 4.0) & (dist <= 7.0)),
        (4, (pa == 2) & (dist > 7.0) & (dist <= 10.0)),
        (5, (pa == 2) & (dist > 10.0) & (dist <= 15.0)),
        (6, (pa == 2) & (dist > 15.0) & (dist <= 19.0)),
        (7, (pa == 2) & (dist > 19.0)),
        (8, (pa == 3) & (y <= 9.0)),
        (9, (pa == 3) & (y > 9.0) & (dist <= 25.0)),
        (10, (pa == 3) & (y > 9.0) & (dist > 25.0) & (dist <= 27.0)),
        (11, (pa == 3) & (y > 9.0) & (dist > 27.0) & (dist <= 30.0)),
        (12, (pa == 3) & (y > 9.0) & (dist > 30.0) & (dist < 36.0)),
        (13, (pa == 3) & (y > 9.0) & (dist >= 36.0)),
    ):
        zone[mask] = code

    fam = fg["shot_family"].astype(str).replace({"heave": "jump_shot", "nan": "jump_shot", "None": "jump_shot"})
    sip = fg["seconds_into_possession"].fillna(12.0).to_numpy(dtype=np.float64)

    return pd.DataFrame({
        "game_id": fg["game_id"].astype(str).to_numpy(),
        "season": fg["season"].to_numpy(dtype=np.int16),
        "season_type": fg["season_type"].to_numpy(dtype=np.int8),
        "is_home_shot": (fg["team_id"] == fg["home_team_id"]).to_numpy(dtype=bool),
        "is_away_shot": (fg["team_id"] == fg["away_team_id"]).to_numpy(dtype=bool),
        "made": fg["is_made_shot"].to_numpy(dtype=np.int8),
        "pa": pa,
        "dist": dist.astype(np.float32),
        "y_raw": y.astype(np.float32),
        "zone": zone,
        "fam": fam.to_numpy(),
        "is_transition": fg["is_transition"].fillna(False).to_numpy(dtype=np.int8),
        "is_second_chance": fg["is_second_chance_play"].fillna(False).to_numpy(dtype=np.int8),
        "late_clock": (sip >= 20.0).astype(np.int8),
        "early_clock": (sip <= 6.0).astype(np.int8),
        "is_heave": (fg["is_end_period_heave"].fillna(False).to_numpy(dtype=bool) | (dist >= 36.0)).astype(np.int8),
        "is_garbage": fg["is_garbage_time"].fillna(False).to_numpy(dtype=np.int8),
    })


def _design_xfg_matrix(shots: pd.DataFrame, include_family: bool) -> np.ndarray:
    """Build strictly pre-shot feature matrix (14 zones + context [+ shot_family])."""
    n = len(shots)
    zv = shots["zone"].to_numpy(dtype=np.int64)
    z_oh = np.zeros((n, 14), dtype=np.float64)
    z_oh[np.arange(n), zv] = 1.0
    tr = shots["is_transition"].to_numpy(dtype=np.float64)
    sc = shots["is_second_chance"].to_numpy(dtype=np.float64)
    rim_m = (zv <= 2).astype(np.float64)
    thr_m = (zv >= 8).astype(np.float64)
    cols = [
        z_oh, tr[:, None], sc[:, None],
        shots["late_clock"].to_numpy(dtype=np.float64)[:, None],
        shots["early_clock"].to_numpy(dtype=np.float64)[:, None],
        shots["is_heave"].to_numpy(dtype=np.float64)[:, None],
        (rim_m * tr)[:, None], (thr_m * tr)[:, None], (rim_m * sc)[:, None],
    ]
    if include_family:
        fam_arr = shots["fam"].to_numpy()
        cols.append(np.column_stack([(fam_arr == f).astype(np.float64) for f in _SHOT_FAMILIES]))
    return np.hstack(cols)


def _fit_l2_logit(X: np.ndarray, y: np.ndarray, l2: float = 2.0, sw: Optional[np.ndarray] = None) -> np.ndarray:
    """Fast analytic-gradient L2 logistic regression (no intercept; zone indicators sum to 1)."""
    w_s = np.ones(len(y), dtype=np.float64) if sw is None else np.asarray(sw, dtype=np.float64)
    w_s = w_s / max(1e-9, float(np.mean(w_s)))
    inv_n = 1.0 / max(1.0, float(len(y)))

    def obj(w: np.ndarray) -> Tuple[float, np.ndarray]:
        p = expit(np.clip(X @ w, -30.0, 30.0))
        pc = np.clip(p, 1e-12, 1.0 - 1e-12)
        nll = -float(np.mean(w_s * (y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))))
        pen = 0.5 * l2 * inv_n * float(np.dot(w, w))
        return nll + pen, (X.T @ (w_s * (p - y))) * inv_n + (l2 * inv_n) * w

    res = minimize(obj, np.zeros(X.shape[1], dtype=np.float64), method="L-BFGS-B", jac=True, options={"maxiter": 150})
    return np.asarray(res.x, dtype=np.float64)


def _score_shots_pit_prior_2019(shots: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed NBA prior xFG% for 2019 (zero lookahead when no prior PBP season exists)."""
    zv = shots["zone"].to_numpy(dtype=np.int64)
    base = np.array(_DEFAULT_ZONE_PRIOR_FG, dtype=np.float64)[zv]
    tr = shots["is_transition"].to_numpy(dtype=np.float64)
    hv = shots["is_heave"].to_numpy(dtype=np.float64)
    xfg_sp = np.clip(base + 0.05 * ((zv <= 2) * tr) - 0.12 * hv, 0.02, 0.92)
    fam = shots["fam"].to_numpy()
    adj_f = np.where(fam == "dunk", 0.24, np.where(fam == "layup", -0.04, np.where(fam == "tip", -0.14, np.where(fam == "hook", -0.09, -0.04))))
    return np.clip(xfg_sp + adj_f * (zv <= 2), 0.02, 0.94), xfg_sp


def _aggregate_side_shots(shots: pd.DataFrame) -> pd.DataFrame:
    """Aggregate scored shots per (game_id, is_home_shot) into exact game-team sums."""
    sub = shots[shots["is_home_shot"] | shots["is_away_shot"]].copy()
    pa = sub["pa"].to_numpy(dtype=np.float64)
    made = sub["made"].to_numpy(dtype=np.float64)
    dist = sub["dist"].to_numpy(dtype=np.float64)
    y_raw = sub["y_raw"].to_numpy(dtype=np.float64)
    xfg = sub["xfg"].to_numpy(dtype=np.float64)
    xfg_sp = sub["xfg_sp"].to_numpy(dtype=np.float64)
    ng = (sub["is_garbage"].to_numpy() == 0).astype(np.float64)

    is_rim = ((pa == 2.0) & (dist <= 4.0)).astype(np.float64)
    is_paint = ((pa == 2.0) & (dist > 4.0) & (dist <= 10.0)).astype(np.float64)
    is_mid = ((pa == 2.0) & (dist > 10.0)).astype(np.float64)
    is_c3 = ((pa == 3.0) & (y_raw <= 9.0)).astype(np.float64)
    is_atb3 = ((pa == 3.0) & (y_raw > 9.0)).astype(np.float64)
    is_3 = (pa == 3.0).astype(np.float64)
    is_tr = sub["is_transition"].to_numpy(dtype=np.float64)

    agg_df = pd.DataFrame({
        "game_id": sub["game_id"].to_numpy(),
        "is_home": sub["is_home_shot"].to_numpy(dtype=np.int8),
        "fga": 1.0, "fgm": made, "fg3a": is_3, "fg3m": is_3 * made,
        "fg_pts": made * pa, "x_fg_pts": xfg * pa, "x_fg_pts_sp": xfg_sp * pa,
        "rim_fga": is_rim, "rim_fgm": is_rim * made, "rim_x_fgm": is_rim * xfg, "rim_x_fgm_sp": is_rim * xfg_sp,
        "paint_fga": is_paint, "paint_fgm": is_paint * made, "paint_x_fgm": is_paint * xfg, "paint_x_fgm_sp": is_paint * xfg_sp,
        "mid_fga": is_mid, "mid_fgm": is_mid * made, "mid_x_fgm": is_mid * xfg, "mid_x_fgm_sp": is_mid * xfg_sp,
        "c3_fga": is_c3, "c3_fgm": is_c3 * made, "c3_x_fgm": is_c3 * xfg,
        "atb3_fga": is_atb3, "atb3_fgm": is_atb3 * made, "atb3_x_fgm": is_atb3 * xfg,
        "trans_fga": is_tr, "trans_pts": is_tr * made * pa, "trans_x_pts": is_tr * xfg * pa,
        "sc_fga": sub["is_second_chance"].to_numpy(dtype=np.float64),
        "dunk_fga": (sub["fam"].to_numpy() == "dunk").astype(np.float64),
        "heave_fga": sub["is_heave"].to_numpy(dtype=np.float64),
        "ng_fga": ng, "ng_fg_pts": ng * made * pa, "ng_x_fg_pts": ng * xfg * pa, "ng_x_fg_pts_sp": ng * xfg_sp * pa,
    })
    return agg_df.groupby(["game_id", "is_home"], as_index=False).sum()


def build_pit_shot_quality_table(
    games_df: pd.DataFrame,
    *,
    raw_dir: Path = RAW_DATA_DIR,
    seasons: Sequence[int] = PBP_SEASONS,
    cache_path: Optional[Path] = DEFAULT_SHOT_QUALITY_CACHE,
    force_rebuild: bool = False,
    pbp_overrides: Optional[Dict[int, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """Build (or load) strictly PIT (`< eval_season` xFG weights) game-team shot-quality table."""
    if not force_rebuild and pbp_overrides is None and cache_path is not None and Path(cache_path).is_file():
        return pd.read_parquet(cache_path)

    shots_by_season: Dict[int, pd.DataFrame] = {}
    for s in sorted(set(int(x) for x in seasons)):
        if pbp_overrides is not None and s in pbp_overrides:
            shots_by_season[s] = pbp_overrides[s].copy()
        else:
            p = raw_dir / str(s) / f"play_by_play_{s}.parquet"
            if p.is_file():
                shots_by_season[s] = _extract_season_shots(p)

    agg_parts: List[pd.DataFrame] = []
    hist_frames: List[pd.DataFrame] = []
    for s in sorted(shots_by_season.keys()):
        cur = shots_by_season[s]
        if cur.empty:
            continue
        if not hist_frames:
            xfg_full, xfg_sp = _score_shots_pit_prior_2019(cur)
        else:
            tr = pd.concat(hist_frames, ignore_index=True)
            y_tr = tr["made"].to_numpy(dtype=np.float64)
            sw_tr = np.power(0.60, float(s - 1) - tr["season"].to_numpy(dtype=np.float64))
            w_sp = _fit_l2_logit(_design_xfg_matrix(tr, include_family=False), y_tr, l2=2.0, sw=sw_tr)
            w_full = _fit_l2_logit(_design_xfg_matrix(tr, include_family=True), y_tr, l2=2.0, sw=sw_tr)
            xfg_sp = expit(_design_xfg_matrix(cur, include_family=False) @ w_sp)
            xfg_full = expit(_design_xfg_matrix(cur, include_family=True) @ w_full)

        scored = cur.copy()
        scored["xfg"] = np.clip(xfg_full, 0.01, 0.97)
        scored["xfg_sp"] = np.clip(xfg_sp, 0.01, 0.97)
        agg_parts.append(_aggregate_side_shots(scored))
        hist_frames.append(cur)

    if not agg_parts:
        return pd.DataFrame()

    side_agg = pd.concat(agg_parts, ignore_index=True)
    h_agg = side_agg[side_agg["is_home"] == 1].drop(columns=["is_home"])
    a_agg = side_agg[side_agg["is_home"] == 0].drop(columns=["is_home"])

    cg = games_df[games_df["season"].isin(set(shots_by_season.keys())) & games_df["season_type"].isin([2, 3])].copy()
    cg["game_id"] = cg["game_id"].astype(str)
    m = cg[
        ["game_id", "season", "season_type", "game_date", "home_team", "away_team",
         "home_score", "away_score", "home_poss_est", "away_poss_est"]
    ].merge(h_agg, on="game_id", how="inner").merge(a_agg, on="game_id", how="inner", suffixes=("_h", "_a"))
    m["poss"] = np.clip(0.5 * (m["home_poss_est"] + m["away_poss_est"]), 65.0, 145.0)

    stat_cols = [c for c in h_agg.columns if c != "game_id"]
    gt_rows: List[pd.DataFrame] = []
    for side, opp, t_col, o_col, s_col, os_col, is_h in (
        ("h", "a", "home_team", "away_team", "home_score", "away_score", 1),
        ("a", "h", "away_team", "home_team", "away_score", "home_score", 0),
    ):
        d: Dict[str, Any] = {
            "game_id": m["game_id"].to_numpy(),
            "season": m["season"].to_numpy(dtype=np.int16),
            "season_type": m["season_type"].to_numpy(dtype=np.int8),
            "game_date": m["game_date"].astype(str).to_numpy(),
            "team": m[t_col].astype(str).to_numpy(),
            "opp_team": m[o_col].astype(str).to_numpy(),
            "is_home": np.full(len(m), is_h, dtype=np.int8),
            "poss": m["poss"].to_numpy(dtype=np.float64),
            "pts_off": m[s_col].to_numpy(dtype=np.float64),
            "pts_def": m[os_col].to_numpy(dtype=np.float64),
        }
        for c in stat_cols:
            d[c] = m[f"{c}_{side}"].to_numpy(dtype=np.float64)
            d[f"opp_{c}"] = m[f"{c}_{opp}"].to_numpy(dtype=np.float64)
        df_s = pd.DataFrame(d)
        fga = np.maximum(df_s["fga"], 1.0)
        ofga = np.maximum(df_s["opp_fga"], 1.0)
        ft_off = np.maximum(0.0, df_s["pts_off"] - df_s["fg_pts"])
        ft_def = np.maximum(0.0, df_s["pts_def"] - df_s["opp_fg_pts"])
        df_s["ft_pts_off"], df_s["ft_pts_def"] = ft_off, ft_def
        df_s["x_pts_off"], df_s["x_pts_def"] = df_s["x_fg_pts"] + ft_off, df_s["opp_x_fg_pts"] + ft_def
        df_s["x_pts_off_sp"], df_s["x_pts_def_sp"] = df_s["x_fg_pts_sp"] + ft_off, df_s["opp_x_fg_pts_sp"] + ft_def
        df_s["off_efg"], df_s["def_efg"] = df_s["fg_pts"] / (2.0 * fga), df_s["opp_fg_pts"] / (2.0 * ofga)
        df_s["off_xefg"], df_s["def_xefg"] = df_s["x_fg_pts"] / (2.0 * fga), df_s["opp_x_fg_pts"] / (2.0 * ofga)
        df_s["off_xefg_sp"], df_s["def_xefg_sp"] = df_s["x_fg_pts_sp"] / (2.0 * fga), df_s["opp_x_fg_pts_sp"] / (2.0 * ofga)
        df_s["off_shot_luck"], df_s["def_shot_luck"] = df_s["off_efg"] - df_s["off_xefg"], df_s["def_efg"] - df_s["def_xefg"]
        df_s["rim_rate"], df_s["paint_rate"], df_s["mid_rate"] = df_s["rim_fga"] / fga, df_s["paint_fga"] / fga, df_s["mid_fga"] / fga
        df_s["c3_rate"], df_s["atb3_rate"], df_s["three_rate"] = df_s["c3_fga"] / fga, df_s["atb3_fga"] / fga, df_s["fg3a"] / fga
        df_s["trans_rate"], df_s["opp_trans_rate"] = df_s["trans_fga"] / fga, df_s["opp_trans_fga"] / ofga
        df_s["opp_rim_rate"], df_s["opp_c3_rate"], df_s["opp_three_rate"] = df_s["opp_rim_fga"] / ofga, df_s["opp_c3_fga"] / ofga, df_s["opp_fg3a"] / ofga
        df_s["opp_rim_fg_vs_exp"] = (df_s["opp_rim_fgm"] - df_s["opp_rim_x_fgm"]) / np.maximum(df_s["opp_rim_fga"], 1.0)
        df_s["opp_rim_fg_vs_exp_sp"] = (df_s["opp_rim_fgm"] - df_s["opp_rim_x_fgm_sp"]) / np.maximum(df_s["opp_rim_fga"], 1.0)
        gt_rows.append(df_s)

    out = pd.concat(gt_rows, ignore_index=True).sort_values(["game_date", "game_id", "is_home"]).reset_index(drop=True)
    if cache_path is not None and pbp_overrides is None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache_path, index=False)
    return out


class _ChronologicalShotQualityState:
    """Strictly PIT (`game_date < d`) state machine for spatial Ridge, luck & style profiles."""

    _ACC_KEYS: Tuple[str, ...] = (
        "fga", "fg_pts", "x_fg_pts", "x_fg_pts_sp", "ng_fga", "ng_fg_pts", "ng_x_fg_pts", "ng_x_fg_pts_sp",
        "rim_fga", "rim_fgm", "rim_x_fgm", "rim_x_fgm_sp", "paint_fga", "paint_fgm", "paint_x_fgm",
        "mid_fga", "mid_fgm", "mid_x_fgm", "c3_fga", "c3_fgm", "c3_x_fgm",
        "atb3_fga", "atb3_fgm", "atb3_x_fgm", "fg3a", "fg3m", "trans_fga", "sc_fga", "dunk_fga",
        "opp_fga", "opp_fg_pts", "opp_x_fg_pts", "opp_x_fg_pts_sp", "opp_ng_fga", "opp_ng_fg_pts", "opp_ng_x_fg_pts",
        "opp_rim_fga", "opp_rim_fgm", "opp_rim_x_fgm", "opp_rim_x_fgm_sp", "opp_paint_fga", "opp_paint_fgm", "opp_paint_x_fgm",
        "opp_mid_fga", "opp_mid_fgm", "opp_mid_x_fgm", "opp_c3_fga", "opp_c3_fgm", "opp_c3_x_fgm",
        "opp_atb3_fga", "opp_atb3_fgm", "opp_atb3_x_fgm", "opp_fg3a", "opp_fg3m", "opp_trans_fga",
    )

    def __init__(self, teams: List[str], cfg: ShotQualityConfig) -> None:
        self.cfg = cfg
        self.teams = sorted(teams)
        self.n = len(self.teams)
        self.idx = {t: i for i, t in enumerate(self.teams)}
        self.current_season: Optional[int] = None
        self.last_date: Optional[date] = None
        self.has_pbp_data = False

        dim, self.n_rhs = 2 * self.n + 1, 7
        self.A_s, self.B_s, self.P_s = np.zeros((dim, dim)), np.zeros((dim, self.n_rhs)), np.zeros((dim, self.n_rhs))
        self.P_s[-1, :4] = 2.0
        self.A_f, self.B_f = np.zeros((dim, dim)), np.zeros((dim, self.n_rhs))
        self.reg_s, self.reg_f = np.eye(dim) * cfg.ridge_alpha, np.eye(dim) * cfg.ridge_alpha_fast
        self.reg_s[-1, -1] = self.reg_f[-1, -1] = cfg.hca_ridge_alpha
        self.off_s, self.def_s = np.zeros((self.n, self.n_rhs)), np.zeros((self.n, self.n_rhs))
        self.off_f, self.def_f = np.zeros((self.n, self.n_rhs)), np.zeros((self.n, self.n_rhs))

        self.lg_ortg_w = self.lg_poss_w = self.lg_xefg_num = self.lg_fga_w = 0.0
        self.prev_lg_ortg, self.prev_lg_xefg = _DEFAULT_LG_ORTG, _DEFAULT_LG_XEFG
        # 65d decayed accumulators (current rim protection & recent shot-luck profiles)
        self.acc: Dict[str, np.ndarray] = {k: np.zeros(self.n, dtype=np.float64) for k in self._ACC_KEYS}
        # Season-accumulated (no within-season decay, 0.45 offseason carry) scheme & shooter skill
        self._sk_keys: Tuple[str, ...] = (
            "fga", "fg3a", "c3_fgm", "c3_x_fgm", "atb3_fgm", "atb3_x_fgm",
            "paint_fga", "paint_fgm", "paint_x_fgm", "mid_fga", "mid_fgm", "mid_x_fgm",
            "opp_fga", "opp_fg3a",
        )
        self.sk_acc: Dict[str, np.ndarray] = {k: np.zeros(self.n, dtype=np.float64) for k in self._sk_keys}
        self.lg_acc: Dict[str, float] = {
            k: 0.0 for k in ("fga", "rim_fga", "rim_fgm", "rim_x_fgm", "rim_x_fgm_sp", "paint_fga", "mid_fga", "c3_fga", "atb3_fga", "fg3a", "trans_fga")
        }
        self.lg_sk: Dict[str, float] = {"fga": 0.0, "fg3a": 0.0}

    def _lg_ortg(self) -> float:
        return self.lg_ortg_w / self.lg_poss_w if self.lg_poss_w >= 200.0 else self.prev_lg_ortg

    def _lg_xefg(self) -> float:
        return self.lg_xefg_num / (2.0 * self.lg_fga_w) if self.lg_fga_w >= 1000.0 else self.prev_lg_xefg

    def _lg_rate(self, key: str, default: float) -> float:
        tot = self.lg_acc["fga"]
        return self.lg_acc[key] / tot if tot >= 1000.0 else default

    def _solve_ridge(self) -> None:
        if not self.has_pbp_data:
            self.off_s.fill(0.0); self.def_s.fill(0.0); self.off_f.fill(0.0); self.def_f.fill(0.0)
            return
        n = self.n
        bs = np.linalg.solve(self.A_s + self.reg_s, self.B_s + self.reg_s @ self.P_s)
        self.off_s = bs[:n] - bs[:n].mean(axis=0, keepdims=True)
        self.def_s = bs[n : 2 * n] - bs[n : 2 * n].mean(axis=0, keepdims=True)
        p_fast = np.vstack([self.off_s, self.def_s, bs[-1:]])
        bf = np.linalg.solve(self.A_f + self.reg_f, self.B_f + self.reg_f @ p_fast)
        self.off_f = bf[:n] - bf[:n].mean(axis=0, keepdims=True)
        self.def_f = bf[n : 2 * n] - bf[n : 2 * n].mean(axis=0, keepdims=True)

    def advance_to_date(self, season: int, cur_date: date) -> None:
        """Advance chronological state across season boundary or within-season days."""
        if self.current_season is None:
            self.current_season = season
            self._solve_ridge()
            return
        if season > self.current_season:
            self._solve_ridge()
            if self.has_pbp_data:
                self.prev_lg_ortg, self.prev_lg_xefg = self._lg_ortg(), self._lg_xefg()
                n = self.n
                self.P_s[:n] = self.cfg.prior_season_carry * self.off_s
                self.P_s[n : 2 * n] = self.cfg.prior_season_carry * self.def_s
                self.P_s[-1, :4], self.P_s[-1, 4:] = 2.0, 0.0
            self.A_s.fill(0.0); self.B_s.fill(0.0); self.A_f.fill(0.0); self.B_f.fill(0.0)
            self.lg_ortg_w = self.lg_poss_w = self.lg_xefg_num = self.lg_fga_w = 0.0
            sc = self.cfg.profile_season_carry
            for d_map in (self.acc, self.sk_acc, self.lg_acc, self.lg_sk):
                for k in d_map:
                    d_map[k] *= sc
            self.current_season, self.last_date = season, None
            self._solve_ridge()
            return
        if self.last_date is not None:
            dt = (cur_date - self.last_date).days
            if dt > 0:
                gs = math.exp(-math.log(2.0) * float(dt) / self.cfg.decay_half_life_days)
                gf = math.exp(-math.log(2.0) * float(dt) / self.cfg.half_life_fast_days)
                gp = math.exp(-math.log(2.0) * float(dt) / self.cfg.profile_half_life_days)
                self.A_s *= gs; self.B_s *= gs; self.A_f *= gf; self.B_f *= gf
                self.lg_ortg_w *= gs; self.lg_poss_w *= gs; self.lg_xefg_num *= gs; self.lg_fga_w *= gs
                for k in self.acc:
                    self.acc[k] *= gp
                for k in self.lg_acc:
                    self.lg_acc[k] *= gp
        self._solve_ridge()

    def league_baselines(self) -> Dict[str, float]:
        rim_f = self.lg_acc["rim_fga"]
        lg_rim_ex = (self.lg_acc["rim_fgm"] - self.lg_acc["rim_x_fgm"]) / rim_f if rim_f >= 500.0 else 0.0
        lg_rim_ex_sp = (self.lg_acc["rim_fgm"] - self.lg_acc["rim_x_fgm_sp"]) / rim_f if rim_f >= 500.0 else 0.0
        lg_3_scheme = self.lg_sk["fg3a"] / self.lg_sk["fga"] if self.lg_sk["fga"] >= 1000.0 else 0.385
        return {
            "lg_xefg": self._lg_xefg(), "lg_rim_rate": self._lg_rate("rim_fga", 0.32),
            "lg_paint_rate": self._lg_rate("paint_fga", 0.135), "lg_mid_rate": self._lg_rate("mid_fga", 0.16),
            "lg_c3_rate": self._lg_rate("c3_fga", 0.095), "lg_atb3_rate": self._lg_rate("atb3_fga", 0.29),
            "lg_three_rate": lg_3_scheme, "lg_trans_rate": self._lg_rate("trans_fga", 0.18),
            "lg_rim_excess": lg_rim_ex, "lg_rim_excess_sp": lg_rim_ex_sp,
        }

    def team_snapshot(self, team: str) -> Dict[str, float]:
        """Emit strictly PIT (`< cur_date`) shot-quality & style-profile scalars for `team`."""
        lg = self.league_baselines()
        if not self.has_pbp_data:
            base = {k: 0.0 for k in (
                "adj_xortg", "adj_xdrtg", "adj_xnet", "adj_xortg_sp", "adj_xdrtg_sp", "adj_xnet_sp",
                "adj_zreg_ortg", "adj_zreg_drtg", "adj_zreg_net", "fast_xnet_delta", "fast_xdrtg_delta",
                "fast_zreg_drtg_delta", "adj_off_xefg", "adj_def_xefg", "adj_shot_quality",
                "adj_off_xefg_sp", "adj_def_xefg_sp", "adj_off_xefg_luck", "adj_def_xefg_luck",
                "def_xpts_luck", "off_xpts_luck", "def_xpts_luck_sp", "off_xpts_luck_sp",
                "def_zreg_luck", "off_zreg_luck", "off_shot_luck", "def_shot_luck", "ng_shot_quality",
                "off_rim_fg_vs_exp", "off_rim_fg_vs_exp_sp", "off_mid_fg_vs_exp", "off_3p_fg_vs_exp",
                "opp_rim_fg_vs_exp", "opp_rim_fg_vs_exp_sp", "opp_mid_fg_vs_exp", "opp_3p_fg_vs_exp",
            )}
            base.update({
                "off_xefg": lg["lg_xefg"], "def_xefg": lg["lg_xefg"], "off_efg": lg["lg_xefg"], "def_efg": lg["lg_xefg"],
                "ng_off_xefg": lg["lg_xefg"], "ng_def_xefg": lg["lg_xefg"],
                "rim_rate": lg["lg_rim_rate"], "paint_rate": lg["lg_paint_rate"], "mid_rate": lg["lg_mid_rate"],
                "c3_rate": lg["lg_c3_rate"], "atb3_rate": lg["lg_atb3_rate"], "three_rate": lg["lg_three_rate"],
                "trans_rate": lg["lg_trans_rate"], "opp_rim_rate": lg["lg_rim_rate"], "opp_paint_rate": lg["lg_paint_rate"],
                "opp_mid_rate": lg["lg_mid_rate"], "opp_c3_rate": lg["lg_c3_rate"], "opp_atb3_rate": lg["lg_atb3_rate"],
                "opp_three_rate": lg["lg_three_rate"], "opp_trans_rate": lg["lg_trans_rate"],
            })
            return base

        i, a = self.idx[team], self.acc
        p_fga, p_z = self.cfg.prior_fga_rate, self.cfg.prior_zone_fga
        o_raw, d_raw = float(self.off_s[i, 0]), float(self.def_s[i, 0])
        o_xf, d_xf = float(self.off_s[i, 1]), float(self.def_s[i, 1])
        o_xs, d_xs = float(self.off_s[i, 2]), float(self.def_s[i, 2])
        o_zr, d_zr = float(self.off_s[i, 3]), float(self.def_s[i, 3])
        o_xr, d_xr = float(self.off_s[i, 4]), float(self.def_s[i, 4])
        o_er, d_er = float(self.off_s[i, 5]), float(self.def_s[i, 5])
        o_xsr, d_xsr = float(self.off_s[i, 6]), float(self.def_s[i, 6])

        fga, ofga = float(a["fga"][i]), float(a["opp_fga"][i])
        off_efg = (float(a["fg_pts"][i]) + 2.0 * p_fga * lg["lg_xefg"]) / (2.0 * (fga + p_fga))
        def_efg = (float(a["opp_fg_pts"][i]) + 2.0 * p_fga * lg["lg_xefg"]) / (2.0 * (ofga + p_fga))
        off_xefg = (float(a["x_fg_pts"][i]) + 2.0 * p_fga * lg["lg_xefg"]) / (2.0 * (fga + p_fga))
        def_xefg = (float(a["opp_x_fg_pts"][i]) + 2.0 * p_fga * lg["lg_xefg"]) / (2.0 * (ofga + p_fga))
        ng_off_xefg = (float(a["ng_x_fg_pts"][i]) + 2.0 * p_fga * lg["lg_xefg"]) / (2.0 * (float(a["ng_fga"][i]) + p_fga))
        ng_def_xefg = (float(a["opp_ng_x_fg_pts"][i]) + 2.0 * p_fga * lg["lg_xefg"]) / (2.0 * (float(a["opp_ng_fga"][i]) + p_fga))

        def _rt(num: float, den: float, pr: float) -> float:
            return (num + p_fga * pr) / (den + p_fga)

        def _ex(fgm: float, xfgm: float, zfga: float) -> float:
            return (fgm - xfgm) / (zfga + p_z)

        return {
            "adj_xortg": o_xf, "adj_xdrtg": d_xf, "adj_xnet": o_xf - d_xf,
            "adj_xortg_sp": o_xs, "adj_xdrtg_sp": d_xs, "adj_xnet_sp": o_xs - d_xs,
            "adj_zreg_ortg": o_zr, "adj_zreg_drtg": d_zr, "adj_zreg_net": o_zr - d_zr,
            "fast_xnet_delta": float(self.off_f[i, 1] - self.def_f[i, 1]) - (o_xf - d_xf),
            "fast_xdrtg_delta": float(self.def_f[i, 1]) - d_xf,
            "fast_zreg_drtg_delta": float(self.def_f[i, 3]) - d_zr,
            "adj_off_xefg": o_xr, "adj_def_xefg": d_xr, "adj_shot_quality": o_xr - d_xr,
            "adj_off_xefg_sp": o_xsr, "adj_def_xefg_sp": d_xsr,
            "adj_off_xefg_luck": o_er - o_xr, "adj_def_xefg_luck": d_er - d_xr,
            "def_xpts_luck": d_raw - d_xf, "off_xpts_luck": o_raw - o_xf,
            "def_xpts_luck_sp": d_raw - d_xs, "off_xpts_luck_sp": o_raw - o_xs,
            "def_zreg_luck": d_raw - d_zr, "off_zreg_luck": o_raw - o_zr,
            "off_xefg": off_xefg, "def_xefg": def_xefg, "off_efg": off_efg, "def_efg": def_efg,
            "off_shot_luck": off_efg - off_xefg, "def_shot_luck": def_efg - def_xefg,
            "ng_off_xefg": ng_off_xefg, "ng_def_xefg": ng_def_xefg, "ng_shot_quality": ng_off_xefg - ng_def_xefg,
            "rim_rate": _rt(float(a["rim_fga"][i]), fga, lg["lg_rim_rate"]),
            "paint_rate": _rt(float(a["paint_fga"][i]), fga, lg["lg_paint_rate"]),
            "mid_rate": _rt(float(a["mid_fga"][i]), fga, lg["lg_mid_rate"]),
            "c3_rate": _rt(float(a["c3_fga"][i]), fga, lg["lg_c3_rate"]),
            "atb3_rate": _rt(float(a["atb3_fga"][i]), fga, lg["lg_atb3_rate"]),
            "three_rate": _rt(float(self.sk_acc["fg3a"][i]), float(self.sk_acc["fga"][i]), lg["lg_three_rate"]),
            "trans_rate": _rt(float(a["trans_fga"][i]), fga, lg["lg_trans_rate"]),
            "opp_rim_rate": _rt(float(a["opp_rim_fga"][i]), ofga, lg["lg_rim_rate"]),
            "opp_paint_rate": _rt(float(a["opp_paint_fga"][i]), ofga, lg["lg_paint_rate"]),
            "opp_mid_rate": _rt(float(a["opp_mid_fga"][i]), ofga, lg["lg_mid_rate"]),
            "opp_c3_rate": _rt(float(a["opp_c3_fga"][i]), ofga, lg["lg_c3_rate"]),
            "opp_atb3_rate": _rt(float(a["opp_atb3_fga"][i]), ofga, lg["lg_atb3_rate"]),
            "opp_three_rate": _rt(float(self.sk_acc["opp_fg3a"][i]), float(self.sk_acc["opp_fga"][i]), lg["lg_three_rate"]),
            "opp_trans_rate": _rt(float(a["opp_trans_fga"][i]), ofga, lg["lg_trans_rate"]),
            "off_rim_fg_vs_exp": _ex(float(a["rim_fgm"][i]), float(a["rim_x_fgm"][i]), float(a["rim_fga"][i])),
            "off_rim_fg_vs_exp_sp": _ex(float(a["rim_fgm"][i]), float(a["rim_x_fgm_sp"][i]), float(a["rim_fga"][i])),
            "off_mid_fg_vs_exp": _ex(float(a["paint_fgm"][i] + a["mid_fgm"][i]), float(a["paint_x_fgm"][i] + a["mid_x_fgm"][i]), float(a["paint_fga"][i] + a["mid_fga"][i])),
            "off_3p_fg_vs_exp": _ex(float(a["c3_fgm"][i] + a["atb3_fgm"][i]), float(a["c3_x_fgm"][i] + a["atb3_x_fgm"][i]), float(a["c3_fga"][i] + a["atb3_fga"][i])),
            "opp_rim_fg_vs_exp": _ex(float(a["opp_rim_fgm"][i]), float(a["opp_rim_x_fgm"][i]), float(a["opp_rim_fga"][i])),
            "opp_rim_fg_vs_exp_sp": _ex(float(a["opp_rim_fgm"][i]), float(a["opp_rim_x_fgm_sp"][i]), float(a["opp_rim_fga"][i])),
            "opp_mid_fg_vs_exp": _ex(float(a["opp_paint_fgm"][i] + a["opp_mid_fgm"][i]), float(a["opp_paint_x_fgm"][i] + a["opp_mid_x_fgm"][i]), float(a["opp_paint_fga"][i] + a["opp_mid_fga"][i])),
            "opp_3p_fg_vs_exp": _ex(float(a["opp_c3_fgm"][i] + a["opp_atb3_fgm"][i]), float(a["opp_c3_x_fgm"][i] + a["opp_atb3_x_fgm"][i]), float(a["opp_c3_fga"][i] + a["opp_atb3_fga"][i])),
        }

    def ingest_date_games(self, cur_date: date, day_rows: List[Any], sq_lookup: Dict[str, Any]) -> None:
        """Ingest shot-quality outcomes for `cur_date` strictly AFTER emitting features."""
        n, lg_ortg, lg_xefg = self.n, self._lg_ortg(), self._lg_xefg()
        cap, p3_sk, pm_sk = self.cfg.margin_soft_cap, self.cfg.prior_skill_3p_fga, self.cfg.prior_skill_mid_fga

        for row in day_rows:
            sq = sq_lookup.get(str(row.game_id))
            if sq is None:
                continue
            self.has_pbp_data = True
            hi, ai = self.idx[str(row.home_team)], self.idx[str(row.away_team)]
            hca_sign = 0.0 if bool(row.is_neutral) else 1.0
            poss = float(sq["poss"])
            wt = poss / 100.0

            def _ortgs(p1: float, p2: float) -> Tuple[float, float]:
                sh = 0.5 * (_soft_cap_delta(p1 - p2, cap) - (p1 - p2))
                return 100.0 * (p1 + sh) / poss, 100.0 * (p2 - sh) / poss

            hp, ap = float(sq["pts_off"]), float(sq["pts_def"])
            o0_h, o0_a = _ortgs(hp, ap)
            o1_h, o1_a = _ortgs(float(sq["x_pts_off"]), float(sq["x_pts_def"]))
            o2_h, o2_a = _ortgs(float(sq["x_pts_off_sp"]), float(sq["x_pts_def_sp"]))

            sk = self.sk_acc
            h3_sk = (sk["c3_fgm"][hi] + sk["atb3_fgm"][hi] - sk["c3_x_fgm"][hi] - sk["atb3_x_fgm"][hi]) / (sk["fg3a"][hi] + p3_sk)
            a3_sk = (sk["c3_fgm"][ai] + sk["atb3_fgm"][ai] - sk["c3_x_fgm"][ai] - sk["atb3_x_fgm"][ai]) / (sk["fg3a"][ai] + p3_sk)
            hm_sk = (sk["paint_fgm"][hi] + sk["mid_fgm"][hi] - sk["paint_x_fgm"][hi] - sk["mid_x_fgm"][hi]) / (sk["paint_fga"][hi] + sk["mid_fga"][hi] + pm_sk)
            am_sk = (sk["paint_fgm"][ai] + sk["mid_fgm"][ai] - sk["paint_x_fgm"][ai] - sk["mid_x_fgm"][ai]) / (sk["paint_fga"][ai] + sk["mid_fga"][ai] + pm_sk)

            wm = self.cfg.zreg_mid_weight
            h_3l = 3.0 * ((sq["c3_fgm"] + sq["atb3_fgm"]) - (sq["c3_x_fgm"] + sq["atb3_x_fgm"]) - sq["fg3a"] * h3_sk)
            a_3l = 3.0 * ((sq["opp_c3_fgm"] + sq["opp_atb3_fgm"]) - (sq["opp_c3_x_fgm"] + sq["opp_atb3_x_fgm"]) - sq["opp_fg3a"] * a3_sk)
            h_ml = 2.0 * ((sq["paint_fgm"] + sq["mid_fgm"]) - (sq["paint_x_fgm"] + sq["mid_x_fgm"]) - (sq["paint_fga"] + sq["mid_fga"]) * hm_sk)
            a_ml = 2.0 * ((sq["opp_paint_fgm"] + sq["opp_mid_fgm"]) - (sq["opp_paint_x_fgm"] + sq["opp_mid_x_fgm"]) - (sq["opp_paint_fga"] + sq["opp_mid_fga"]) * am_sk)
            o3_h, o3_a = _ortgs(hp - h_3l - wm * h_ml, ap - a_3l - wm * a_ml)

            yh = np.array([o0_h - lg_ortg, o1_h - lg_ortg, o2_h - lg_ortg, o3_h - lg_ortg,
                           100.0 * (sq["off_xefg"] - lg_xefg), 100.0 * (sq["off_efg"] - lg_xefg), 100.0 * (sq["off_xefg_sp"] - lg_xefg)], dtype=np.float64)
            ya = np.array([o0_a - lg_ortg, o1_a - lg_ortg, o2_a - lg_ortg, o3_a - lg_ortg,
                           100.0 * (sq["def_xefg"] - lg_xefg), 100.0 * (sq["def_efg"] - lg_xefg), 100.0 * (sq["def_xefg_sp"] - lg_xefg)], dtype=np.float64)
            rank1_od_update(self.A_s, self.B_s, hi, ai, n, hca_sign, wt, yh, ya)
            rank1_od_update(self.A_f, self.B_f, hi, ai, n, hca_sign, wt, yh, ya)

            self.lg_ortg_w += hp + ap
            self.lg_poss_w += 2.0 * wt
            self.lg_xefg_num += float(sq["x_fg_pts"] + sq["opp_x_fg_pts"])
            self.lg_fga_w += float(sq["fga"] + sq["opp_fga"])
            for k in self.lg_acc:
                self.lg_acc[k] += float(sq[k] + sq[f"opp_{k}"])
            self.lg_sk["fga"] += float(sq["fga"] + sq["opp_fga"])
            self.lg_sk["fg3a"] += float(sq["fg3a"] + sq["opp_fg3a"])
            for k in self._ACC_KEYS:
                if k.startswith("opp_"):
                    self.acc[k][hi] += float(sq[k])
                    self.acc[k][ai] += float(sq[k[4:]])
                else:
                    self.acc[k][hi] += float(sq[k])
                    self.acc[k][ai] += float(sq[f"opp_{k}"]) if f"opp_{k}" in sq else 0.0
            for k in self._sk_keys:
                if k.startswith("opp_"):
                    self.sk_acc[k][hi] += float(sq[k])
                    self.sk_acc[k][ai] += float(sq[k[4:]])
                else:
                    self.sk_acc[k][hi] += float(sq[k])
                    self.sk_acc[k][ai] += float(sq[f"opp_{k}"])
        self.last_date = cur_date


def compute_shot_quality_matchup_features(
    hs: Dict[str, float], as_: Dict[str, float], lg: Dict[str, float]
) -> Dict[str, float]:
    """Compute exact antisymmetric (`f(H,A) - f(A,H)`) shot-quality & style-collision features."""
    lg_r, lg_p, lg_m = lg["lg_rim_rate"], lg["lg_paint_rate"], lg["lg_mid_rate"]
    lg_c3, lg_a3, lg_3, lg_tr = lg["lg_c3_rate"], lg["lg_atb3_rate"], lg["lg_three_rate"], lg["lg_trans_rate"]

    z_specs = (
        ("rim_rate", "opp_rim_rate", lg_r, 0.105),
        ("c3_rate", "opp_c3_rate", lg_c3, 0.045),
        ("atb3_rate", "opp_atb3_rate", lg_a3, 0.000),
        ("paint_rate", "opp_paint_rate", lg_p, -0.115),
        ("mid_rate", "opp_mid_rate", lg_m, -0.115),
    )
    zone_val_col = sum(
        val * ((hs[ok] - lgz) * (as_[dk] - lgz) - (as_[ok] - lgz) * (hs[dk] - lgz))
        for ok, dk, lgz, val in z_specs
    )
    h_prof = (hs["rim_rate"] + hs["c3_rate"] - hs["mid_rate"]) - (hs["opp_rim_rate"] + hs["opp_c3_rate"] - hs["opp_mid_rate"])
    a_prof = (as_["rim_rate"] + as_["c3_rate"] - as_["mid_rate"]) - (as_["opp_rim_rate"] + as_["opp_c3_rate"] - as_["opp_mid_rate"])

    return {
        "adj_xnet_diff": hs["adj_xnet"] - as_["adj_xnet"], "adj_xortg_diff": hs["adj_xortg"] - as_["adj_xortg"], "adj_xdrtg_diff": hs["adj_xdrtg"] - as_["adj_xdrtg"],
        "adj_xnet_sp_diff": hs["adj_xnet_sp"] - as_["adj_xnet_sp"], "adj_xortg_sp_diff": hs["adj_xortg_sp"] - as_["adj_xortg_sp"], "adj_xdrtg_sp_diff": hs["adj_xdrtg_sp"] - as_["adj_xdrtg_sp"],
        "adj_zreg_net_diff": hs["adj_zreg_net"] - as_["adj_zreg_net"], "adj_zreg_ortg_diff": hs["adj_zreg_ortg"] - as_["adj_zreg_ortg"], "adj_zreg_drtg_diff": hs["adj_zreg_drtg"] - as_["adj_zreg_drtg"],
        "fast_xnet_delta_diff": hs["fast_xnet_delta"] - as_["fast_xnet_delta"], "fast_xdrtg_delta_diff": hs["fast_xdrtg_delta"] - as_["fast_xdrtg_delta"], "fast_zreg_drtg_delta_diff": hs["fast_zreg_drtg_delta"] - as_["fast_zreg_drtg_delta"],
        "adj_off_xefg_diff": hs["adj_off_xefg"] - as_["adj_off_xefg"], "adj_def_xefg_diff": hs["adj_def_xefg"] - as_["adj_def_xefg"], "adj_shot_quality_diff": hs["adj_shot_quality"] - as_["adj_shot_quality"],
        "adj_shot_quality_sp_diff": (hs["adj_off_xefg_sp"] - hs["adj_def_xefg_sp"]) - (as_["adj_off_xefg_sp"] - as_["adj_def_xefg_sp"]),
        "adj_def_xefg_luck_diff": hs["adj_def_xefg_luck"] - as_["adj_def_xefg_luck"], "adj_off_xefg_luck_diff": hs["adj_off_xefg_luck"] - as_["adj_off_xefg_luck"],
        "def_xpts_luck_diff": hs["def_xpts_luck"] - as_["def_xpts_luck"], "off_xpts_luck_diff": hs["off_xpts_luck"] - as_["off_xpts_luck"],
        "def_xpts_luck_sp_diff": hs["def_xpts_luck_sp"] - as_["def_xpts_luck_sp"], "off_xpts_luck_sp_diff": hs["off_xpts_luck_sp"] - as_["off_xpts_luck_sp"],
        "def_zreg_luck_diff": hs["def_zreg_luck"] - as_["def_zreg_luck"], "off_zreg_luck_diff": hs["off_zreg_luck"] - as_["off_zreg_luck"],
        "shot_quality_diff": (hs["off_xefg"] - hs["def_xefg"]) - (as_["off_xefg"] - as_["def_xefg"]), "ng_shot_quality_diff": hs["ng_shot_quality"] - as_["ng_shot_quality"],
        "def_xefg_luck_diff": hs["def_shot_luck"] - as_["def_shot_luck"], "off_xefg_luck_diff": hs["off_shot_luck"] - as_["off_shot_luck"],
        "off_rim_skill_diff": hs["off_rim_fg_vs_exp"] - as_["off_rim_fg_vs_exp"], "off_rim_skill_sp_diff": hs["off_rim_fg_vs_exp_sp"] - as_["off_rim_fg_vs_exp_sp"],
        "def_rim_skill_diff": hs["opp_rim_fg_vs_exp"] - as_["opp_rim_fg_vs_exp"], "def_rim_skill_sp_diff": hs["opp_rim_fg_vs_exp_sp"] - as_["opp_rim_fg_vs_exp_sp"],
        "def_mid_luck_diff": hs["opp_mid_fg_vs_exp"] - as_["opp_mid_fg_vs_exp"], "def_3p_spatial_luck_diff": hs["opp_3p_fg_vs_exp"] - as_["opp_3p_fg_vs_exp"], "off_3p_spatial_luck_diff": hs["off_3p_fg_vs_exp"] - as_["off_3p_fg_vs_exp"],
        "rim_c3_profile_diff": h_prof - a_prof,
        "rim_collision_diff": hs["rim_rate"] * (as_["opp_rim_fg_vs_exp"] - lg.get("lg_rim_excess", 0.0)) - as_["rim_rate"] * (hs["opp_rim_fg_vs_exp"] - lg.get("lg_rim_excess", 0.0)),
        "rim_collision_sp_diff": hs["rim_rate"] * (as_["opp_rim_fg_vs_exp_sp"] - lg.get("lg_rim_excess_sp", 0.0)) - as_["rim_rate"] * (hs["opp_rim_fg_vs_exp_sp"] - lg.get("lg_rim_excess_sp", 0.0)),
        "rim_collision_ctr_diff": (hs["rim_rate"] - lg_r) * (as_["opp_rim_fg_vs_exp"] - lg.get("lg_rim_excess", 0.0)) - (as_["rim_rate"] - lg_r) * (hs["opp_rim_fg_vs_exp"] - lg.get("lg_rim_excess", 0.0)),
        "rim_vol_collision_diff": (hs["rim_rate"] - lg_r) * (as_["opp_rim_rate"] - lg_r) - (as_["rim_rate"] - lg_r) * (hs["opp_rim_rate"] - lg_r),
        "three_vol_collision_diff": (hs["three_rate"] - lg_3) * (as_["opp_three_rate"] - lg_3) - (as_["three_rate"] - lg_3) * (hs["opp_three_rate"] - lg_3),
        "three_vol_raw_collision_diff": hs["three_rate"] * as_["opp_three_rate"] - as_["three_rate"] * hs["opp_three_rate"],
        "c3_collision_diff": (hs["c3_rate"] - lg_c3) * (as_["opp_c3_rate"] - lg_c3) - (as_["c3_rate"] - lg_c3) * (hs["opp_c3_rate"] - lg_c3),
        "trans_collision_diff": (hs["trans_rate"] - lg_tr) * (as_["opp_trans_rate"] - lg_tr) - (as_["trans_rate"] - lg_tr) * (hs["opp_trans_rate"] - lg_tr),
        "zone_val_collision_diff": zone_val_col,
    }


def _build_home_sq_lookup(shot_quality_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    if shot_quality_df.empty:
        return {}
    home_rows = shot_quality_df[shot_quality_df["is_home"] == 1].copy()
    home_rows["game_id"] = home_rows["game_id"].astype(str)
    drop_cols = {"game_id", "season", "season_type", "game_date", "team", "opp_team", "is_home"}
    num_cols = [c for c in home_rows.columns if c not in drop_cols]
    gids = home_rows["game_id"].tolist()
    vals = home_rows[num_cols].to_numpy(dtype=np.float64)
    return {gids[i]: {num_cols[j]: float(vals[i, j]) for j in range(len(num_cols))} for i in range(len(gids))}


def build_pit_shot_quality_features(
    games_df: pd.DataFrame,
    shot_quality_df: Optional[pd.DataFrame] = None,
    *,
    config: Optional[ShotQualityConfig] = None,
    target_season_types: Sequence[int] = (2,),
    cache_path: Path = DEFAULT_SHOT_QUALITY_CACHE,
) -> pd.DataFrame:
    """Build strictly PIT (`game_date < d`) game-level shot-quality & collision features."""
    cfg = config or ShotQualityConfig()
    if shot_quality_df is None:
        shot_quality_df = build_pit_shot_quality_table(games_df, cache_path=cache_path)
    sq_lookup = _build_home_sq_lookup(shot_quality_df)
    geo_map = load_arenas_geo()

    st_keep = [2, 3] if cfg.include_prior_playoffs else [2]
    target_st = set(int(x) for x in target_season_types)
    ordered = games_df[games_df["season_type"].isin(st_keep)].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if ordered.empty:
        return pd.DataFrame()

    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)) | set(geo_map))
    state = _ChronologicalShotQualityState(teams, cfg)
    records: List[Dict[str, Any]] = []

    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str = str(game_date)
        cur_date = _parse_iso_date(date_str)
        day_rows = list(grp.itertuples(index=False))
        state.advance_to_date(max(int(r.season) for r in day_rows), cur_date)
        lg = state.league_baselines()

        for row in day_rows:
            if int(row.season_type) not in target_st:
                continue
            feats = compute_shot_quality_matchup_features(
                state.team_snapshot(str(row.home_team)),
                state.team_snapshot(str(row.away_team)),
                lg,
            )
            feats["game_id"], feats["season"], feats["season_type"], feats["game_date"] = (
                str(row.game_id), int(row.season), int(row.season_type), date_str,
            )
            records.append(feats)
        state.ingest_date_games(cur_date, day_rows, sq_lookup)

    return pd.DataFrame(records)


def export_latest_team_shot_quality(
    season: int = 2027,
    *,
    games_df: Optional[pd.DataFrame] = None,
    shot_quality_df: Optional[pd.DataFrame] = None,
    as_of_date: Optional[str] = None,
    config: Optional[ShotQualityConfig] = None,
    cache_path: Path = DEFAULT_SHOT_QUALITY_CACHE,
) -> Dict[str, Any]:
    """Export exact live per-team PIT shot-quality scalars + league baselines for serving parity."""
    cfg = config or ShotQualityConfig()
    if games_df is None:
        games_df = pd.read_parquet(RAW_DATA_DIR / "canonical_games.parquet")
    if shot_quality_df is None:
        shot_quality_df = build_pit_shot_quality_table(games_df, cache_path=cache_path)

    if as_of_date is not None:
        g_sub = games_df[games_df["game_date"].astype(str) < str(as_of_date)].copy()
        sq_sub = shot_quality_df[shot_quality_df["game_date"].astype(str) < str(as_of_date)].copy()
    else:
        g_sub, sq_sub = games_df, shot_quality_df

    sq_lookup = _build_home_sq_lookup(sq_sub)
    geo_map = load_arenas_geo()
    st_keep = [2, 3] if cfg.include_prior_playoffs else [2]
    ordered = g_sub[g_sub["season_type"].isin(st_keep)].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)) | set(geo_map))
    state = _ChronologicalShotQualityState(teams, cfg)
    last_d: Optional[date] = None
    for game_date, grp in ordered.groupby("game_date", sort=True):
        cur_d = _parse_iso_date(str(game_date))
        day_rows = list(grp.itertuples(index=False))
        state.advance_to_date(max(int(r.season) for r in day_rows), cur_d)
        state.ingest_date_games(cur_d, day_rows, sq_lookup)
        last_d = cur_d

    target_d = _parse_iso_date(as_of_date) if as_of_date is not None else (last_d or date.today())
    state.advance_to_date(season, target_d)
    return {
        "season": int(season),
        "as_of_date": str(target_d),
        "league_baselines": {k: round(float(v), 6) for k, v in state.league_baselines().items()},
        "teams": {tid: {k: round(float(v), 6) for k, v in state.team_snapshot(tid).items()} for tid in teams},
    }
