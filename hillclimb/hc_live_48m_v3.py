"""Phase 6 Quant Research & Pure-JSON Export: HoopsLab Live 48m Engine v3 (`nba_live_48m_v3`).

Trains on 2019-2024 dense 2-min PBP, selects strictly on 2025 PBP Val + 2022-2025
rolling OOT CV (zero peeking at 2026/2027), and evaluates ONCE on frozen 2026 Holdout
(std5 + dense23 + OT) and unseen 2027 PBP OOS.

Locked `live_48m_v3` architecture (14 pure-JSON params = 11 PowOU v2 + 3 orthogonal v3 pillars):
  1. Live On-Court 5-Man Lineup Impact (`w_oncourt`):
     `clip((oncourt_bpm_h - exp5_h) - (oncourt_bpm_a - exp5_a), -25, 25) * in_play * started * tau^0.25`
  2. Live Spatial 9-Zone xEFG Shot-Quality Dominance (`w_xefg_qual`):
     `clip(10 * ((xpts_h + 12*1.07)/(fga_h + 12) - (xpts_a + 12*1.07)/(fga_a + 12)), -4, 4) * started * sqrt(tau)`
  3. Late-Q4 / Clutch 4-Minute Scoring Run (`w_run4m`):
     `clip(score_diff(t) - score_diff(t - 240s), -20, 20) * started * exp(-tau / (180/2880))`
where `started = 1 - exp(-(1 - tau) / 0.015)` vanishes identically at pre-tip (`t=2880`).
Degrades cleanly to `live_48m_v2` whenever optional v3 fields are omitted (`0.0`).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import ndtr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import CalibrationBlock, LinearBlock, ModelArtifact
from ml.inference import verify_artifact_sha256
from ml.live_48m import (
    DEFAULT_LIVE_V1_ARTIFACT_PATH, DEFAULT_LIVE_V2_ARTIFACT_PATH, OT_SECONDS, QUARTER_SECONDS,
    RAW_DATA_DIR, REGULATION_SECONDS, compute_live_sha256, load_live_artifact, save_live_artifact, verify_live_sha256,
)
from ml.live_48m_pbp import (
    STD_NAMES, _brownian_probs, _build_live_design_matrix, _live_binary_metrics, _norm_cdf_vec,
    build_dense_specs, extract_pbp_dense, predict_pow_ou as predict_v2_pow_ou,
)
from ml.player_impact import PlayerImpactConfig, _PITPlayerImpactEngine
from ml.player_impact_helpers import iso_date_ordinal, prepare_pbox_by_date

OUT_RESULTS_PATH = REPO_ROOT / "hillclimb" / "hc_live_48m_v3_results.json"
OUT_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "live_48m_v3.json"
_SQRT_2 = math.sqrt(2.0)

SPATIAL_ZONE_NAMES: Tuple[str, ...] = (
    "2_rim_0_3", "2_paint_4_6", "2_paint_7_10", "2_mid_11_16", "2_mid_17p",
    "3_corner", "3_atb", "3_deep", "3_heave",
)
V2_MEAN_FEATS: Tuple[str, ...] = ("sc_tau_elap", "poss_live", "poss_qbrk", "excft_sqt", "pf_tot_tau")
V3_NEW_FEATS: Tuple[str, ...] = ("oncourt_vs_exp_t25", "xefg_qual_sp_sqt", "run4m_exp180")
V3_MEAN_FEATS: Tuple[str, ...] = V2_MEAN_FEATS + V3_NEW_FEATS
LIVE_48M_V3_PARAMS: Tuple[str, ...] = (
    "sig_pre", "alpha", "gamma", "k_sc", "p_sc", "w_se", "w_poss", "w_qbrk",
    "w_ft", "w_pf", "w_po", "w_oncourt", "w_xefg_qual", "w_run4m",
)
_FEAT_TO_PARAM: Dict[str, str] = {
    "sc_tau_elap": "w_se", "poss_live": "w_poss", "poss_qbrk": "w_qbrk",
    "excft_sqt": "w_ft", "pf_tot_tau": "w_pf", "oncourt_vs_exp_t25": "w_oncourt",
    "xefg_qual_sp_sqt": "w_xefg_qual", "run4m_exp180": "w_run4m",
}
_XEFG_PRIOR_K, _XEFG_PRIOR_MEAN = 12.0, 1.07
_STARTED_TAU_SCALE = 0.015
_RUN4M_DECAY_TAU = 180.0 / REGULATION_SECONDS


# ---------------------------------------------------------------------------
# Pure-JSON Zero-Dependency Inference Scorer & Physics Invariants (stdlib ONLY)
# ---------------------------------------------------------------------------


def score_live_v3_pure_json(req: Dict[str, Any], params: Dict[str, float]) -> Dict[str, float]:
    """Exact antisymmetric 48m NBA live v3 scorer using pure stdlib math + JSON params."""
    period = int(req.get("period", 1))
    secs_in_p = max(0.0, min(QUARTER_SECONDS if period <= 4 else OT_SECONDS, float(req.get("seconds_left_in_period", QUARTER_SECONDS))))
    secs_rem = (float(4 - period) * QUARTER_SECONDS + secs_in_p) if period <= 4 else secs_in_p
    sc, sp = float(req.get("score_diff_home", 0.0)), float(req.get("pregame_spread_home", 0.0))
    pace_factor = math.sqrt(max(140.0, float(req.get("pace_sum", 198.0))) / 198.0)

    if secs_rem <= 0.0 and sc != 0.0:
        p_h = 1.0 if sc > 0.0 else 0.0
        return {"win_prob_home": p_h, "win_prob_away": 1.0 - p_h, "brownian_win_prob": p_h,
                "expected_final_margin": sc, "sigma_remaining": 0.0, "tau": 0.0, "seconds_remaining": 0.0}

    tau = secs_rem / REGULATION_SECONDS
    tau_eff = (OT_SECONDS / REGULATION_SECONDS) if secs_rem <= 0.0 else max(tau, 1e-6)
    elap, sqrt_tau = max(0.0, min(1.0, 1.0 - tau_eff)), math.sqrt(tau_eff)
    sig_pre = float(params["sig_pre"])
    br_z = max(-36.0, min(36.0, (sc + sp * tau_eff) / (sig_pre * pace_factor * sqrt_tau)))
    br_p = 0.5 * (1.0 + math.erf(br_z / _SQRT_2))

    is_po = 1.0 if bool(req.get("is_playoffs", False)) else 0.0
    sigma_rem = sig_pre * pace_factor * (tau_eff ** float(params["alpha"])) * (1.0 + float(params.get("w_po", 0.0)) * is_po * elap)

    poss_live = max(-1.0, min(1.0, float(req.get("possession_home", 0.0))))
    poss_qbrk = max(-1.0, min(1.0, float(req.get("next_quarter_poss_home", 0.0))))
    excft = max(-16.0, min(16.0, float(req["live_ftm_diff"]) - 0.78 * float(req.get("live_fta_diff", 0.0)))) if req.get("live_ftm_diff") is not None else 0.0
    pf_diff = max(-15.0, min(15.0, float(req.get("live_pf_diff", 0.0))))

    started = 1.0 - math.exp(-elap / _STARTED_TAU_SCALE)
    in_play = 1.0 if secs_in_p > 0.0 else 0.0
    oncourt_vs_exp = max(-25.0, min(25.0, float(req.get("oncourt_bpm_vs_exp_diff", 0.0))))
    xefg_qual_diff = max(-4.0, min(4.0, float(req.get("live_xefg_qual_diff", 0.0))))
    run4m_diff = max(-20.0, min(20.0, float(req.get("live_run_4m_diff", 0.0))))

    sc_scale = math.exp(-float(params["k_sc"]) * (tau_eff ** float(params["p_sc"]))) + float(params.get("w_se", 0.0)) * tau_eff * elap
    exp_m = (
        sc * sc_scale + sp * (tau_eff ** float(params["gamma"]))
        + float(params.get("w_poss", 0.0)) * poss_live + float(params.get("w_qbrk", 0.0)) * poss_qbrk
        + float(params.get("w_ft", 0.0)) * excft * sqrt_tau + float(params.get("w_pf", 0.0)) * pf_diff * tau_eff
        + float(params.get("w_oncourt", 0.0)) * oncourt_vs_exp * in_play * started * (tau_eff ** 0.25)
        + float(params.get("w_xefg_qual", 0.0)) * xefg_qual_diff * started * sqrt_tau
        + float(params.get("w_run4m", 0.0)) * run4m_diff * started * math.exp(-tau_eff / _RUN4M_DECAY_TAU)
    )
    p_h = 0.5 * (1.0 + math.erf(max(-36.0, min(36.0, exp_m / sigma_rem)) / _SQRT_2))
    return {"win_prob_home": p_h, "win_prob_away": 1.0 - p_h, "brownian_win_prob": br_p,
            "expected_final_margin": exp_m, "sigma_remaining": sigma_rem, "tau": tau, "seconds_remaining": secs_rem}


def verify_pure_json_invariants(params: Dict[str, float]) -> Dict[str, Any]:
    """Verify exact antisymmetry <=1e-12, pre-tip match, t=0 lock, OT, monotonicity & zero-dep runtime."""
    max_asym, pretip_err, mono_ok = 0.0, 0.0, True
    for period, secs in ((1, 600.0), (1, 0.0), (2, 180.0), (3, 360.0), (4, 360.0), (4, 120.0), (5, 120.0)):
        base = {"period": period, "seconds_left_in_period": secs, "pace_sum": 203.0, "is_playoffs": True}
        pos = {"pregame_spread_home": 4.5, "score_diff_home": 7.0, "possession_home": 1.0 if secs > 0 else 0.0,
               "next_quarter_poss_home": 0.0 if secs > 0 else -1.0, "live_ftm_diff": 5.0, "live_fta_diff": 4.0,
               "live_pf_diff": 3.0, "oncourt_bpm_vs_exp_diff": 6.2, "live_xefg_qual_diff": 0.85, "live_run_4m_diff": 8.0}
        oa = score_live_v3_pure_json({**base, **pos}, params)
        ob = score_live_v3_pure_json({**base, **{k: -v for k, v in pos.items()}}, params)
        max_asym = max(max_asym, abs((oa["win_prob_home"] + ob["win_prob_home"]) - 1.0),
                       abs(oa["expected_final_margin"] + ob["expected_final_margin"]))

    for sp in (-9.5, -3.0, 0.0, 5.5, 12.0):
        for po in (False, True):
            o = score_live_v3_pure_json({"pregame_spread_home": sp, "score_diff_home": 0.0, "period": 1, "seconds_left_in_period": 720.0,
                                         "is_playoffs": po, "oncourt_bpm_vs_exp_diff": 4.0, "live_xefg_qual_diff": 0.5, "live_run_4m_diff": 3.0}, params)
            pretip_err = max(pretip_err, abs(o["win_prob_home"] - o["brownian_win_prob"]))

    fh = score_live_v3_pure_json({"pregame_spread_home": -5.0, "score_diff_home": 2.0, "period": 4, "seconds_left_in_period": 0.0}, params)
    fa = score_live_v3_pure_json({"pregame_spread_home": 5.0, "score_diff_home": -1.0, "period": 4, "seconds_left_in_period": 0.0}, params)
    td = score_live_v3_pure_json({"pregame_spread_home": 3.0, "score_diff_home": 0.0, "period": 4, "seconds_left_in_period": 0.0}, params)
    for period, secs in ((1, 300.0), (2, 180.0), (3, 240.0), (4, 120.0), (5, 120.0)):
        ps = [score_live_v3_pure_json({"pregame_spread_home": 0.0, "score_diff_home": float(sd), "period": period, "seconds_left_in_period": secs}, params)["win_prob_home"]
              for sd in (-15, -6, 0, 6, 15)]
        if ps != sorted(ps) or not (ps[0] < ps[2] < ps[-1]) or abs(ps[2] - 0.5) > 1e-12:
            mono_ok = False

    code = (
        f"import json, math, sys; p = json.loads({json.dumps(params)!r}); "
        "t = 120.0/2880.0; e = 1.0-t; st = 1.0 - math.exp(-e/0.015); "
        "m = 4.0*(math.exp(-p['k_sc']*(t**p['p_sc'])) + p['w_se']*t*e) + 2.5*(t**p['gamma']) "
        "+ p['w_oncourt']*5.0*st*(t**0.25) + p['w_xefg_qual']*0.6*st*math.sqrt(t) + p['w_run4m']*6.0*st*math.exp(-t/(180.0/2880.0)); "
        "prob = 0.5*(1.0 + math.erf((m/(p['sig_pre']*(t**p['alpha'])))/math.sqrt(2.0))); assert 0.5 < prob < 1.0; "
        "assert all(k not in sys.modules for k in ('sklearn','lightgbm','scipy','pickle','numpy')); print('PURE_JSON_V3_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return {
        "max_antisymmetry_error": float(max_asym), "antisymmetry_pass_1e12": bool(max_asym <= 1e-12),
        "max_pretip_boundary_error": float(pretip_err), "pretip_pass_1e12": bool(pretip_err <= 1e-12),
        "t0_home_win_exact": bool(fh["win_prob_home"] == 1.0 and fh["win_prob_away"] == 0.0),
        "t0_away_win_exact": bool(fa["win_prob_home"] == 0.0 and fa["win_prob_away"] == 1.0),
        "t0_tied_ot_prior_valid": bool(0.5 < td["win_prob_home"] < 0.7),
        "monotonicity_and_zero_center_pass": bool(mono_ok),
        "zero_dep_subprocess_pass": bool("PURE_JSON_V3_OK" in proc.stdout),
    }


# ---------------------------------------------------------------------------
# Strictly PIT Player BPM + Spatial xPts + Causal v3 PBP Enrichment
# ---------------------------------------------------------------------------


def build_pit_player_bpm_maps(
    games_df: pd.DataFrame, pbox_df: pd.DataFrame, min_season: int = 2019
) -> Tuple[Dict[int, Dict[int, float]], Dict[int, Tuple[float, float]], Dict[int, Tuple[List[int], List[int]]]]:
    """Run strictly PIT (`game_date < d`) Bayesian Joint-RAPM + Box BPM across 2015-2027."""
    cfg = PlayerImpactConfig()
    ordered, tm_min_sum, by_date = prepare_pbox_by_date(games_df, pbox_df, use_emp_box=cfg.use_emp_box_weights)
    engine = _PITPlayerImpactEngine(cfg)

    pb_sub = pbox_df[pbox_df["season"] >= min_season][["game_id", "team_id", "player_id", "starter", "minutes"]].copy()
    pb_sub["gid_int"], pb_sub["pid_int"] = pb_sub["game_id"].astype(np.int64), pb_sub["player_id"].astype(np.int64)
    pb_sub = pb_sub.sort_values(["gid_int", "team_id", "starter", "minutes"], ascending=[True, True, False, False])
    gt_players: Dict[Tuple[int, str], List[Tuple[int, bool]]] = {}
    for r in pb_sub.itertuples(index=False):
        gt_players.setdefault((int(r.gid_int), str(r.team_id)), []).append((int(r.pid_int), bool(r.starter)))

    game_player_bpm, game_team_exp5, game_starters = {}, {}, {}
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str, d_ord = str(game_date), iso_date_ordinal(str(game_date))
        day_rows = list(grp.itertuples(index=False))
        max_s = max(int(r.season) for r in day_rows)
        lg_r36 = engine.advance_date_before_emit(max_s, d_ord)
        if max_s >= min_season:
            for r in day_rows:
                s = int(r.season)
                if s < min_season:
                    continue
                gid_i, ht, at = int(r.game_id), str(r.home_team), str(r.away_team)
                h_exp5, _ = engine._share_net(ht, engine.share_med, lg_r36, 1.0)
                a_exp5, _ = engine._share_net(at, engine.share_med, lg_r36, 1.0)
                if abs(h_exp5) < 1e-9:
                    h_exp5 = engine.snapshot_team(s, ht, lg_r36)[0]["roster_par_net"]
                if abs(a_exp5) < 1e-9:
                    a_exp5 = engine.snapshot_team(s, at, lg_r36)[0]["roster_par_net"]
                game_team_exp5[gid_i] = (float(h_exp5), float(a_exp5))
                pmap, h_st, a_st = {}, [], []
                for is_h, tid_s in ((True, ht), (False, at)):
                    cands, st_l = set(), (h_st if is_h else a_st)
                    for pid_i, is_st in gt_players.get((gid_i, tid_s), ()):
                        cands.add(pid_i)
                        if is_st and len(st_l) < 5:
                            st_l.append(pid_i)
                    for pid_s in engine.team_rosters.get(tid_s, ()):
                        if pid_s.isdigit():
                            cands.add(int(pid_s))
                    for pid_i in cands:
                        ps = engine.players.get(str(pid_i))
                        pmap[pid_i] = float(engine.player_bpm(ps, lg_r36)) if ps is not None else float(cfg.bpm_prior)
                game_player_bpm[gid_i], game_starters[gid_i] = pmap, (h_st, a_st)
        engine.ingest_date(date_str, day_rows, by_date.get(date_str, {}), tm_min_sum, lg_r36)
    return game_player_bpm, game_team_exp5, game_starters


def _classify_spatial_shots(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(is_3, spatial_zone_code[0..8])` handling 2021-2024 null `points_attempted`."""
    is_fg = df["is_field_goal"].fillna(False).to_numpy(dtype=bool)
    made = df["is_made_shot"].fillna(False).to_numpy(dtype=bool)
    sv = df["score_value"].fillna(0).to_numpy(dtype=np.float64)
    pa = df["points_attempted"].to_numpy(dtype=np.float64) if "points_attempted" in df.columns else np.full(len(df), np.nan)
    has_pa = np.isfinite(pa) & ((pa == 2.0) | (pa == 3.0))
    txt3 = (df["text"].fillna("").str.contains("three point|3-pt|3pt", case=False).to_numpy()
            | df["type_text"].fillna("").str.contains("Three Point|3pt", case=False).to_numpy())
    dist = df["shot_distance"].fillna(-1.0).to_numpy(dtype=np.float64)
    xr = df["coordinate_x_raw"].fillna(25.0).to_numpy(dtype=np.float64)
    yr = df["coordinate_y_raw"].fillna(0.0).to_numpy(dtype=np.float64)
    geom3 = (dist >= 24.0) | ((np.abs(xr - 25.0) >= 21.5) & (yr <= 10.5) & (dist >= 22.0))
    is_3 = is_fg & np.where(has_pa, pa == 3.0, np.where(made & (sv == 3.0), True, np.where(made & (sv == 2.0), False, txt3 | geom3)))
    is_c3 = is_3 & (np.abs(xr - 25.0) >= 21.0) & (yr <= 10.5)
    is_heave = is_3 & (df["is_end_period_heave"].fillna(False).to_numpy(dtype=bool) | (dist >= 38.0))
    z_sp = np.where(
        is_3, np.where(is_heave, 8, np.where(is_c3, 5, np.where(dist <= 27.0, 6, 7))),
        np.where(dist <= 3.0, 0, np.where(dist <= 6.0, 1, np.where(dist <= 10.0, 2, np.where(dist <= 16.0, 3, 4)))),
    ).astype(np.int8)
    return is_3, z_sp


def build_pit_spatial_xpts(
    seasons: Sequence[int], raw_dir: Path = RAW_DATA_DIR
) -> Tuple[Dict[int, np.ndarray], Dict[str, float], Dict[str, float]]:
    """Build strictly out-of-season PIT 9-zone spatial xPts tables (`< s` for all `s >= 2020`)."""
    pts_s, cnt_s = {}, {}
    cols_need = ["is_field_goal", "is_made_shot", "score_value", "shot_distance",
                 "coordinate_x_raw", "coordinate_y_raw", "is_end_period_heave", "text", "type_text"]
    for s in sorted(set(int(x) for x in seasons)):
        p = raw_dir / str(s) / f"play_by_play_{s}.parquet"
        if not p.is_file():
            continue
        avail = set(pq.ParquetFile(p).schema_arrow.names)
        df = pd.read_parquet(p, columns=[c for c in cols_need + ["points_attempted"] if c in avail])
        fg = df[df["is_field_goal"].fillna(False)].reset_index(drop=True)
        is_3, z_sp = _classify_spatial_shots(fg)
        pts = np.where(fg["is_made_shot"].fillna(False).to_numpy(bool), np.where(is_3, 3.0, 2.0), 0.0)
        pts_s[s], cnt_s[s] = np.bincount(z_sp, weights=pts, minlength=9), np.bincount(z_sp, minlength=9).astype(float)

    all_s = sorted(cnt_s.keys())
    tab_pit = {s: sum(pts_s[ps] for ps in ([x for x in all_s if x < s] or [s]))
               / np.maximum(1.0, sum(cnt_s[ps] for ps in ([x for x in all_s if x < s] or [s]))) for s in all_s}
    agg = lambda yrs: {k: round(float(v), 5) for k, v in zip(
        SPATIAL_ZONE_NAMES, sum(pts_s[ps] for ps in yrs if ps in pts_s) / np.maximum(1.0, sum(cnt_s[ps] for ps in yrs if ps in cnt_s))
    )}
    return tab_pit, agg(range(2019, 2025)), agg(range(2019, 2026))


def extract_pbp_v3_dense(
    seasons: Sequence[int] = tuple(range(2019, 2028)), raw_dir: Path = RAW_DATA_DIR
) -> Tuple[pd.DataFrame, Dict[str, float], Dict[str, float]]:
    """Build exact v2 dense-23 + OT base via `extract_pbp_dense`, enriched with causal v3 fields."""
    base_df = extract_pbp_dense(seasons=seasons, include_ot=True, raw_dir=raw_dir)
    games_df = pd.read_parquet(raw_dir / "canonical_games.parquet")
    pbox_df = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    game_player_bpm, game_team_exp5, game_starters = build_pit_player_bpm_maps(games_df, pbox_df, min_season=min(seasons))
    tab_pit, zones_1924, zones_1925 = build_pit_spatial_xpts(seasons, raw_dir=raw_dir)

    valid_gids = set(base_df["game_id"].astype(np.int64).unique())
    specs = build_dense_specs(include_ot=True)
    n_specs, bpm_default = len(specs), PlayerImpactConfig().bpm_prior
    cp_periods, cp_qsecs = [x[1] for x in specs], [x[2] for x in specs]
    v3_cols = [
        "game_id", "period", "start_quarter_seconds_remaining", "home_score", "away_score",
        "home_team_id", "away_team_id", "team_id", "home_team_spread", "game_spread_available",
        "is_field_goal", "is_made_shot", "score_value", "shot_distance", "text", "type_text",
        "coordinate_x_raw", "coordinate_y_raw", "is_end_period_heave",
        "is_substitution", "sub_in_player_id", "sub_out_player_id",
        "is_timeout", "timeout_type", "challenge_timeout_retained",
    ]
    e_frames: List[pd.DataFrame] = []

    for season in seasons:
        p = raw_dir / str(season) / f"play_by_play_{season}.parquet"
        if not p.is_file():
            continue
        avail = set(pq.ParquetFile(p).schema_arrow.names)
        df = pd.read_parquet(p, columns=[c for c in v3_cols + ["points_attempted"] if c in avail])
        df = df[df["game_id"].isin(valid_gids) & df["game_spread_available"].fillna(False).astype(bool) & df["home_team_spread"].notna()]
        if df.empty:
            continue
        df = df.iloc[np.argsort(df["game_id"].to_numpy(dtype=np.int64), kind="mergesort")].reset_index(drop=True)
        n_rows = len(df)
        gids, per = df["game_id"].to_numpy(dtype=np.int64), df["period"].to_numpy(dtype=np.int32)
        qsec = np.clip(df["start_quarter_seconds_remaining"].fillna(0.0).to_numpy(float), 0.0, 720.0)
        tid = df["team_id"].fillna(-1).to_numpy(float)
        is_h, is_a = (tid == df["home_team_id"].fillna(-2).to_numpy(float)), (tid == df["away_team_id"].fillna(-3).to_numpy(float))
        is_fg = df["is_field_goal"].fillna(False).to_numpy(bool)
        is_made = df["is_made_shot"].fillna(False).to_numpy(bool)
        is_3, z_sp = _classify_spatial_shots(df)
        fg_pts = np.where(is_fg & is_made, np.where(is_3, 3.0, 2.0), 0.0)
        xpts_sp = np.where(is_fg, tab_pit[int(season)][z_sp], 0.0)

        idx_all = np.arange(n_rows, dtype=np.int32)
        g_starts = np.where(np.r_[True, gids[1:] != gids[:-1]])[0]
        g_ends, u_gids = np.r_[g_starts[1:], n_rows], gids[g_starts]
        n_g = len(u_gids)
        cs_fg = np.cumsum(np.column_stack([
            is_fg & is_h, is_fg & is_a,
            np.where(is_h, fg_pts, 0.0), np.where(is_a, fg_pts, 0.0),
            np.where(is_h, xpts_sp, 0.0), np.where(is_a, xpts_sp, 0.0),
        ]), axis=0)

        cp_last_i, cp_ok = np.full((n_specs, n_g), -1, dtype=np.int32), np.zeros((n_specs, n_g), dtype=bool)
        for ci, (_, cp_p, cp_qs, _) in enumerate(specs):
            cond = (per <= cp_p) if (cp_p <= 4 and cp_qs <= 0.0) else ((per < cp_p) | ((per == cp_p) & (qsec >= cp_qs)))
            li = np.maximum.reduceat(np.where(cond, idx_all, -1), g_starts)
            cp_last_i[ci] = li
            cp_ok[ci] = (li >= 0) if cp_p <= 4 else ((np.maximum.reduceat(np.where(per >= cp_p, 1, 0), g_starts) > 0) & (li >= 0))

        is_sub = df["is_substitution"].fillna(False).to_numpy(bool)
        sub_in, sub_out = df["sub_in_player_id"].fillna(-1).to_numpy(np.int64), df["sub_out_player_id"].fillna(-1).to_numpy(np.int64)
        is_to = df["is_timeout"].fillna(False).to_numpy(bool) & df["timeout_type"].fillna("").isin(["full", "short"]).to_numpy(bool)
        chall_ret = df["challenge_timeout_retained"].fillna(False).to_numpy(bool)
        ev_mask = is_sub | is_to | chall_ret
        h_sc, a_sc = df["home_score"].to_numpy(float), df["away_score"].to_numpy(float)

        on_ex = np.zeros((n_specs, n_g))
        on_st = np.zeros((n_specs, n_g))
        to_d = np.zeros((n_specs, n_g))
        run4 = np.zeros((n_specs, n_g))
        l5_ok = np.zeros((n_specs, n_g))

        for gi in range(n_g):
            gid_i, s0, s1 = int(u_gids[gi]), int(g_starts[gi]), int(g_ends[gi])
            pmap = game_player_bpm.get(gid_i, {})
            h_exp5, a_exp5 = game_team_exp5.get(gid_i, (0.0, 0.0))
            h_st_l, a_st_l = game_starters.get(gid_i, ([], []))
            hon, aon = set(h_st_l), set(a_st_l)
            h_st5 = sum(pmap.get(pid, bpm_default) for pid in h_st_l) * (5.0 / len(h_st_l)) if h_st_l else h_exp5
            a_st5 = sum(pmap.get(pid, bpm_default) for pid in a_st_l) * (5.0 / len(a_st_l)) if a_st_l else a_exp5
            ret_keys = {(int(per[ic]), int(round(qsec[ic])), bool(is_h[ic]))
                        for ic in (np.where(chall_ret[s0:s1])[0] + s0) if is_h[ic] or is_a[ic]}
            cp_at_row: Dict[int, List[int]] = {}
            for ci in range(n_specs):
                if cp_ok[ci, gi]:
                    cp_at_row.setdefault(int(cp_last_i[ci, gi]), []).append(ci)
            if not cp_at_row:
                continue

            g_per, g_qsec = per[s0:s1], qsec[s0:s1]
            g_elap = np.where(g_per <= 4, (g_per - 1) * 720.0 + (720.0 - g_qsec), 2880.0 + (g_per - 5) * 300.0 + (300.0 - g_qsec))
            g_sd = h_sc[s0:s1] - a_sc[s0:s1]
            local_m = ev_mask[s0:s1].copy()
            for r_cp in cp_at_row:
                local_m[r_cp - s0] = True
            if s1 - s0 > 1:
                local_m[1:] |= (g_per[1:] != g_per[:-1])

            rem_h, rem_a, cur_p, cap3 = 7, 7, 1, False
            for r_idx in (np.where(local_m)[0] + s0):
                rp, rqs = int(per[r_idx]), float(qsec[r_idx])
                if rp > cur_p:
                    for ps in range(cur_p + 1, rp + 1):
                        if ps == 4:
                            rem_h, rem_a = min(rem_h, 4), min(rem_a, 4)
                        elif ps >= 5:
                            rem_h, rem_a = 2, 2
                    cur_p = rp
                if cur_p == 4 and (not cap3) and rqs <= 180.0:
                    rem_h, rem_a, cap3 = min(rem_h, 2), min(rem_a, 2), True
                if is_sub[r_idx]:
                    si, so = int(sub_in[r_idx]), int(sub_out[r_idx])
                    if si > 0 and so > 0:
                        if is_h[r_idx]:
                            hon.discard(so); hon.add(si)
                        elif is_a[r_idx]:
                            aon.discard(so); aon.add(si)
                if is_to[r_idx]:
                    if is_h[r_idx] and (rp, int(round(rqs)), True) not in ret_keys:
                        rem_h = max(0, rem_h - 1)
                    elif is_a[r_idx] and (rp, int(round(rqs)), False) not in ret_keys:
                        rem_a = max(0, rem_a - 1)
                if r_idx in cp_at_row:
                    hb = sum(pmap.get(pid, bpm_default) for pid in hon) * (5.0 / len(hon)) if hon else h_exp5
                    ab = sum(pmap.get(pid, bpm_default) for pid in aon) * (5.0 / len(aon)) if aon else a_exp5
                    both5, cur_sd, sub_e = (1.0 if len(hon) == 5 and len(aon) == 5 else 0.0), float(g_sd[r_idx - s0]), g_elap[: r_idx - s0 + 1]
                    for ci in cp_at_row[r_idx]:
                        cp_p, cp_qs = cp_periods[ci], cp_qsecs[ci]
                        rh_c, ra_c = (min(rem_h, 2), min(rem_a, 2)) if (cp_p == 4 and cp_qs <= 180.0) else (rem_h, rem_a)
                        on_ex[ci, gi], on_st[ci, gi] = (hb - h_exp5) - (ab - a_exp5), (hb - h_st5) - (ab - a_st5)
                        to_d[ci, gi], l5_ok[ci, gi] = float(rh_c - ra_c), both5
                        cur_e = (cp_p - 1) * 720.0 + (720.0 - cp_qs) if cp_p <= 4 else 2880.0 + (cp_p - 5) * 300.0 + (300.0 - cp_qs)
                        tgt = max(0.0, cur_e - 240.0)
                        pos4 = int(np.searchsorted(sub_e, tgt, side="right")) - 1 if tgt > 0.0 else -1
                        run4[ci, gi] = cur_sd - (float(g_sd[pos4]) if pos4 >= 0 else 0.0)

        for ci, (cp_name, _, _, _) in enumerate(specs):
            ok = cp_ok[ci]
            if not ok.any():
                continue
            li, gs0 = cp_last_i[ci, ok], g_starts[ok]
            tf = cs_fg[li] - np.where(gs0[:, None] > 0, cs_fg[np.maximum(gs0 - 1, 0)], 0.0)
            hfga, afga = tf[:, 0], tf[:, 1]
            xq = 10.0 * ((tf[:, 4] + _XEFG_PRIOR_K * _XEFG_PRIOR_MEAN) / (hfga + _XEFG_PRIOR_K)
                         - (tf[:, 5] + _XEFG_PRIOR_K * _XEFG_PRIOR_MEAN) / (afga + _XEFG_PRIOR_K))
            xl = 10.0 * ((tf[:, 2] - tf[:, 4]) / (hfga + 15.0) - (tf[:, 3] - tf[:, 5]) / (afga + 15.0))
            e_frames.append(pd.DataFrame({
                "season": int(season), "game_id": u_gids[ok], "checkpoint": cp_name,
                "oncourt_bpm_vs_exp_diff": on_ex[ci, ok], "oncourt_bpm_vs_st_diff": on_st[ci, ok],
                "rem_to_diff": to_d[ci, ok], "live_xefg_qual_diff": xq, "live_xefg_luck_diff": xl,
                "live_run_4m_diff": run4[ci, ok], "lineup5_ok": l5_ok[ci, ok],
            }))

    merged = base_df.merge(pd.concat(e_frames, ignore_index=True), on=["season", "game_id", "checkpoint"], how="inner")
    assert len(merged) == len(base_df), f"Row mismatch after v3 merge: {len(merged)} vs {len(base_df)}"
    return merged, zones_1924, zones_1925


# ---------------------------------------------------------------------------
# Vectorized Exact-Gradient PowOU v3 Fitter & Evaluator
# ---------------------------------------------------------------------------


def _v3_feature_dict(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    tau = np.maximum(df["seconds_remaining"].to_numpy(float) / REGULATION_SECONDS, 1e-6)
    elap, sqrt_t = np.clip(1.0 - tau, 0.0, 1.0), np.sqrt(tau)
    sc, srem = df["score_diff_home"].to_numpy(float), df["seconds_remaining"].to_numpy(float)
    in_play = (df["secs_in_period"].to_numpy(float) > 0.0).astype(float)
    started = 1.0 - np.exp(-elap / _STARTED_TAU_SCALE)
    close_6, close_8 = np.exp(-((sc / 6.0) ** 2)), np.exp(-((sc / 8.0) ** 2))
    return {
        "sc_tau_elap": sc * tau * elap,
        "poss_live": df["poss_live"].to_numpy(float),
        "poss_qbrk": df["poss_qbrk"].to_numpy(float),
        "excft_sqt": np.clip((df["h_ftm"] - df["h_fta"] * 0.78) - (df["a_ftm"] - df["a_fta"] * 0.78), -16.0, 16.0).to_numpy(float) * sqrt_t,
        "pf_tot_tau": np.clip((df["h_pf"] - df["a_pf"]).to_numpy(float), -15.0, 15.0) * tau,
        "oncourt_vs_exp_t25": np.clip(df["oncourt_bpm_vs_exp_diff"].to_numpy(float), -25.0, 25.0) * in_play * started * (tau ** 0.25),
        "xefg_qual_sp_sqt": np.clip(df["live_xefg_qual_diff"].to_numpy(float), -4.0, 4.0) * started * sqrt_t,
        "run4m_exp180": np.clip(df["live_run_4m_diff"].to_numpy(float), -20.0, 20.0) * started * np.exp(-tau / _RUN4M_DECAY_TAU),
        "rej_oncourt_vs_st": np.clip(df["oncourt_bpm_vs_st_diff"].to_numpy(float), -25.0, 25.0) * in_play * started,
        "rej_timeouts_q4_6m_c8": df["rem_to_diff"].to_numpy(float) * (srem <= 360.0).astype(float) * close_8,
        "rej_timeouts_q4_2m_c6": df["rem_to_diff"].to_numpy(float) * (srem <= 120.0).astype(float) * close_6,
        "rej_xefg_luck_tau": np.clip(df["live_xefg_luck_diff"].to_numpy(float), -6.0, 6.0) * started * tau,
        "rej_bonus_q4_2m_c6": (df["home_in_bonus"] - df["away_in_bonus"]).to_numpy(float) * (srem <= 120.0).astype(float) * close_6,
    }


def fit_pow_ou_v3(df: pd.DataFrame, feat_names: Sequence[str] = V3_MEAN_FEATS, l2: float = 5.0) -> Dict[str, float]:
    """Fit pure-JSON PowOU v3 probit model via exact analytic gradients (L-BFGS-B)."""
    tau = np.maximum(df["seconds_remaining"].to_numpy(float) / REGULATION_SECONDS, 1e-6)
    elap, log_tau = np.clip(1.0 - tau, 0.0, 1.0), np.log(tau)
    sc, sp = df["score_diff_home"].to_numpy(float), df["pregame_spread_home"].to_numpy(float)
    pf = np.sqrt(np.maximum(140.0, df["pace_sum"].to_numpy(float)) / 198.0)
    po, y = (df["season_type"].to_numpy() == 3).astype(float), df["home_win"].to_numpy(float)
    fdict, nf = _v3_feature_dict(df), len(feat_names)
    X = np.column_stack([fdict[k] for k in feat_names]) if nf > 0 else np.zeros((len(y), 0))
    inv_n = 1.0 / max(1.0, float(len(y)))
    p0 = [12.22, 0.404, 0.805, 0.760, 0.460, 0.05] + [0.0] * nf
    bnds = [(9.0, 17.0), (0.25, 0.75), (0.45, 1.25), (0.0, 2.5), (0.20, 2.0), (-0.2, 0.3)] + [(-3.0, 3.0)] * nf

    def obj_grad(th: np.ndarray) -> Tuple[float, np.ndarray]:
        sig_pre, alpha, gamma, k_sc, p_sc, w_po = th[:6]
        wf = th[6:]
        tp_sc, tg = tau ** p_sc, tau ** gamma
        ek = np.exp(-k_sc * tp_sc)
        mean = sc * ek + sp * tg + (X @ wf if nf > 0 else 0.0)
        s_core, po_adj = sig_pre * (tau ** alpha), 1.0 + w_po * po * elap
        sig = pf * po_adj * s_core
        z = mean / sig
        zc = np.clip(z, -36.0, 36.0)
        pr = np.clip(ndtr(zc), 1e-12, 1.0 - 1e-12)
        nll = -float(np.mean(y * np.log(pr) + (1.0 - y) * np.log(1.0 - pr)))
        reg = 0.5 * (l2 * inv_n) * (w_po ** 2 + float(np.sum(wf ** 2)))
        dL_dz = inv_n * ((pr - y) / np.maximum(pr * (1.0 - pr), 1e-12)) * (np.exp(-0.5 * zc * zc) / math.sqrt(2.0 * math.pi))
        dL_dm, dL_ds = dL_dz / sig, -dL_dz * (z / sig)
        g = np.zeros(len(th), dtype=np.float64)
        g[0] = float(np.dot(dL_ds, pf * po_adj * (tau ** alpha)))
        g[1] = float(np.dot(dL_ds, sig * log_tau))
        g[2] = float(np.dot(dL_dm, sp * tg * log_tau))
        g[3] = float(np.dot(dL_dm, -sc * ek * tp_sc))
        g[4] = float(np.dot(dL_dm, -sc * ek * k_sc * tp_sc * log_tau))
        g[5] = float(np.dot(dL_ds, pf * s_core * po * elap)) + (l2 * inv_n) * w_po
        if nf > 0:
            g[6:] = X.T @ dL_dm + (l2 * inv_n) * wf
        return nll + reg, g

    th = minimize(obj_grad, p0, jac=True, method="L-BFGS-B", bounds=bnds, options={"maxiter": 600, "ftol": 1e-12, "gtol": 1e-8}).x
    out: Dict[str, float] = {k: 0.0 for k in LIVE_48M_V3_PARAMS}
    for k, v in zip(("sig_pre", "alpha", "gamma", "k_sc", "p_sc", "w_po"), th[:6]):
        out[k] = round(float(v), 6)
    for fn, val in zip(feat_names, th[6:]):
        out[_FEAT_TO_PARAM.get(fn, fn)] = round(float(val), 6)
    return out


def predict_pow_ou_v3(
    params: Dict[str, float], df: pd.DataFrame, v2_fallback_only: bool = False, extra_feats: Sequence[str] = ()
) -> np.ndarray:
    tau = np.maximum(df["seconds_remaining"].to_numpy(float) / REGULATION_SECONDS, 1e-6)
    elap = np.clip(1.0 - tau, 0.0, 1.0)
    pf = np.sqrt(np.maximum(140.0, df["pace_sum"].to_numpy(float)) / 198.0)
    po = (df["season_type"].to_numpy() == 3).astype(float)
    fd = _v3_feature_dict(df)
    mean = (
        df["score_diff_home"].to_numpy(float) * np.exp(-params["k_sc"] * (tau ** params["p_sc"]))
        + df["pregame_spread_home"].to_numpy(float) * (tau ** params["gamma"])
        + params["w_se"] * fd["sc_tau_elap"] + params["w_poss"] * fd["poss_live"]
        + params["w_qbrk"] * fd["poss_qbrk"] + params["w_ft"] * fd["excft_sqt"] + params["w_pf"] * fd["pf_tot_tau"]
    )
    if not v2_fallback_only:
        mean = (mean + params.get("w_oncourt", 0.0) * fd["oncourt_vs_exp_t25"]
                + params.get("w_xefg_qual", 0.0) * fd["xefg_qual_sp_sqt"] + params.get("w_run4m", 0.0) * fd["run4m_exp180"])
        for ef in extra_feats:
            if ef in params:
                mean = mean + params[ef] * fd[ef]
    return _norm_cdf_vec(mean / (pf * (1.0 + params["w_po"] * po * elap) * params["sig_pre"] * (tau ** params["alpha"])))


def _eval_split(df: pd.DataFrame, p: np.ndarray, ref_v2_std5: float, ref_v2_d23: float) -> Dict[str, Any]:
    y, m_std = df["home_win"].to_numpy(float), df["is_std"].to_numpy(bool)
    std_m, dense_m = _live_binary_metrics(y[m_std], p[m_std]), _live_binary_metrics(y, p)
    std_m["n_games"] = dense_m["n_games"] = int(df["game_id"].nunique())
    std_m["delta_ll_vs_v2"] = round(std_m["log_loss"] - ref_v2_std5, 5)
    dense_m["delta_ll_vs_v2"] = round(dense_m["log_loss"] - ref_v2_d23, 5)
    by_cp = {n: _live_binary_metrics(y[df["checkpoint"].to_numpy() == n], p[df["checkpoint"].to_numpy() == n]) for n in STD_NAMES}
    std_m["q4_6m_lock_accuracy_pct"] = by_cp["q4_6m"]["accuracy_pct"]
    by_st = {lbl: {**_live_binary_metrics(y[m_std & (df["season_type"].to_numpy() == st)], p[m_std & (df["season_type"].to_numpy() == st)]),
                   "n_games": int(df.loc[m_std & (df["season_type"].to_numpy() == st), "game_id"].nunique())}
             for st, lbl in ((2, "regseason"), (3, "playoffs")) if (m_std & (df["season_type"].to_numpy() == st)).any()}
    return {"std5": std_m, "dense23": dense_m, "by_checkpoint": by_cp, "by_season_type_std5": by_st}


def _posthoc_pillar_attribution(params: Dict[str, float], df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Read-only post-hoc per-pillar dLL vs v3 fallback (diagnostic only; NOT used for selection)."""
    y, ms = df["home_win"].to_numpy(float), df["is_std"].to_numpy(bool)
    p_fb = predict_pow_ou_v3(params, df, v2_fallback_only=True)
    b_d23 = _live_binary_metrics(y, p_fb)["log_loss"]
    b_s5 = _live_binary_metrics(y[ms], p_fb[ms])["log_loss"] if ms.any() else b_d23
    out: Dict[str, Dict[str, float]] = {}
    for k in ("w_oncourt", "w_xefg_qual", "w_run4m"):
        p_one = {**params, "w_oncourt": 0.0, "w_xefg_qual": 0.0, "w_run4m": 0.0, k: params[k]}
        pr = predict_pow_ou_v3(p_one, df, v2_fallback_only=False)
        out[k] = {
            "dLL_std5_vs_fallback": round((_live_binary_metrics(y[ms], pr[ms])["log_loss"] if ms.any() else _live_binary_metrics(y, pr)["log_loss"]) - b_s5, 5),
            "dLL_dense23_vs_fallback": round(_live_binary_metrics(y, pr)["log_loss"] - b_d23, 5),
        }
    return out


def main() -> None:
    t0 = time.time()
    print("[hc-live-48m-v3] Extracting strictly causal 2019-2027 PBP dense-23 + OT checkpoints...")
    df_all, zones_1924, zones_1925 = extract_pbp_v3_dense(list(range(2019, 2028)))
    print(f"[hc-live-48m-v3] Extracted {len(df_all):,} rows across {df_all['game_id'].nunique():,} games (5v5 exact={df_all['lineup5_ok'].mean():.4f}) in {time.time() - t0:.1f}s")

    df_reg = df_all[~df_all["is_ot"]].reset_index(drop=True)
    tr_d, va_d = df_reg[df_reg["season"] <= 2024].reset_index(drop=True), df_reg[df_reg["season"] == 2025].reset_index(drop=True)
    trva_d, ho_d = df_reg[df_reg["season"] <= 2025].reset_index(drop=True), df_reg[df_reg["season"] == 2026].reset_index(drop=True)
    ho_ot, y27_d = df_all[(df_all["season"] == 2026) & df_all["is_ot"]].reset_index(drop=True), df_reg[df_reg["season"] == 2027].reset_index(drop=True)

    v1_art, v2_art = load_live_artifact(DEFAULT_LIVE_V1_ARTIFACT_PATH), load_live_artifact(DEFAULT_LIVE_V2_ARTIFACT_PATH)
    assert v1_art is not None and v2_art is not None
    v1_coef, v1_sigma = np.array(v1_art.linear.coef, dtype=float), float(v1_art.sigma_margin)
    v2_p24, v2_p25 = v2_art.metadata["params_val_2019_2024"], v2_art.metadata["params"]

    # 1. 4-Season Rolling OOT CV (2022-2025) single-hypothesis ablations on top of full v2
    print("[hc-live-48m-v3] Running 4-season rolling OOT CV (2022-2025) on top of full v2...")
    oot_base: Dict[int, Tuple[float, float, float]] = {}
    for vs in (2022, 2023, 2024, 2025):
        trs, vas = df_reg[df_reg["season"] < vs], df_reg[df_reg["season"] == vs]
        pb = predict_pow_ou_v3(fit_pow_ou_v3(trs, feat_names=V2_MEAN_FEATS, l2=5.0), vas, v2_fallback_only=True)
        yv, ms, m2 = vas["home_win"].to_numpy(float), vas["is_std"].to_numpy(bool), vas["checkpoint"].to_numpy() == "q4_2m"
        oot_base[vs] = (_live_binary_metrics(yv[ms], pb[ms])["log_loss"], _live_binary_metrics(yv, pb)["log_loss"], _live_binary_metrics(yv[m2], pb[m2])["log_loss"])

    ablation_specs = (
        ("oncourt_vs_exp_t25", "ACCEPTED", "Live 5-man PIT BPM vs team expected 5 BPM (* in_play * started * tau^0.25)"),
        ("xefg_qual_sp_sqt", "ACCEPTED", "Live 9-zone spatial xEFG shot-quality dominance (* started * sqrt(tau))"),
        ("run4m_exp180", "ACCEPTED", "Late-Q4 4-minute clutch scoring run (* started * exp(-tau / (180/2880)))"),
        ("rej_oncourt_vs_st", "REJECTED", "On-court BPM vs tonight's starters (1H rest vs Q4 clutch sign flip)"),
        ("rej_timeouts_q4_6m_c8", "REJECTED", "Q4 <=6m close-game timeouts remaining diff (selection confounding)"),
        ("rej_timeouts_q4_2m_c6", "REJECTED", "Q4 <=2m close-game timeouts remaining diff (null/negative after poss_live)"),
        ("rej_xefg_luck_tau", "REJECTED", "Live spatial shot-making luck regression (unstable 2/4 OOT; 2024 fail)"),
        ("rej_bonus_q4_2m_c6", "REJECTED", "Q4 <=2m close-game bonus differential (zero incremental OOT signal)"),
    )
    oot_ablation: Dict[str, Any] = {}
    for fn, status, desc in ablation_specs:
        ds5_l, dd23_l, d2m_l, ws = [], [], [], []
        for vs in (2022, 2023, 2024, 2025):
            trs, vas = df_reg[df_reg["season"] < vs], df_reg[df_reg["season"] == vs]
            mf = fit_pow_ou_v3(trs, feat_names=V2_MEAN_FEATS + (fn,), l2=5.0)
            pf_v = predict_pow_ou_v3(mf, vas, extra_feats=(fn,) if fn not in V3_NEW_FEATS else ())
            yv, ms, m2 = vas["home_win"].to_numpy(float), vas["is_std"].to_numpy(bool), vas["checkpoint"].to_numpy() == "q4_2m"
            ds5_l.append(_live_binary_metrics(yv[ms], pf_v[ms])["log_loss"] - oot_base[vs][0])
            dd23_l.append(_live_binary_metrics(yv, pf_v)["log_loss"] - oot_base[vs][1])
            d2m_l.append(_live_binary_metrics(yv[m2], pf_v[m2])["log_loss"] - oot_base[vs][2])
            ws.append(mf[_FEAT_TO_PARAM.get(fn, fn)])
        oot_ablation[fn] = {
            "status": status, "description": desc, "mean_weight": round(float(np.mean(ws)), 5),
            "val_2025_dLL_std5": round(float(ds5_l[-1]), 6), "val_2025_dLL_dense23": round(float(dd23_l[-1]), 6),
            "val_2025_dLL_q4_2m": round(float(d2m_l[-1]), 6), "oot4_mean_dLL_std5": round(float(np.mean(ds5_l)), 6),
            "oot4_mean_dLL_dense23": round(float(np.mean(dd23_l)), 6), "oot4_mean_dLL_q4_2m": round(float(np.mean(d2m_l)), 6),
            "oot4_wins_std5": int(sum(x < 0.0 for x in ds5_l)), "oot4_wins_dense23": int(sum(x < 0.0 for x in dd23_l)),
            "dLL_dense23_by_season": {str(y): round(float(v), 5) for y, v in zip((2022, 2023, 2024, 2025), dd23_l)},
        }
        print(f"  [{status:8s}] {fn:24s} | w={np.mean(ws):+.5f} | v25 s5={ds5_l[-1]:+.5f} d23={dd23_l[-1]:+.5f} 2m={d2m_l[-1]:+.5f} | oot4 s5={np.mean(ds5_l):+.5f} ({sum(x<0 for x in ds5_l)}/4) d23={np.mean(dd23_l):+.5f} ({sum(x<0 for x in dd23_l)}/4)")

    v3_oot_s5, v3_oot_d23, v3_oot_2m = {}, {}, {}
    for vs in (2022, 2023, 2024, 2025):
        trs, vas = df_reg[df_reg["season"] < vs], df_reg[df_reg["season"] == vs]
        pv3 = predict_pow_ou_v3(fit_pow_ou_v3(trs, feat_names=V3_MEAN_FEATS, l2=5.0), vas)
        yv, ms, m2 = vas["home_win"].to_numpy(float), vas["is_std"].to_numpy(bool), vas["checkpoint"].to_numpy() == "q4_2m"
        v3_oot_s5[str(vs)] = round(_live_binary_metrics(yv[ms], pv3[ms])["log_loss"] - oot_base[vs][0], 5)
        v3_oot_d23[str(vs)] = round(_live_binary_metrics(yv, pv3)["log_loss"] - oot_base[vs][1], 5)
        v3_oot_2m[str(vs)] = round(_live_binary_metrics(yv[m2], pv3[m2])["log_loss"] - oot_base[vs][2], 5)

    # 2. Strictly OOS 2025 Val incremental ladder
    p_va_v2 = predict_v2_pow_ou(v2_p24, va_d, tier1_only=False)
    yv25, ms25 = va_d["home_win"].to_numpy(float), va_d["is_std"].to_numpy(bool)
    v2_va_s5, v2_va_d23 = _live_binary_metrics(yv25[ms25], p_va_v2[ms25])["log_loss"], _live_binary_metrics(yv25, p_va_v2)["log_loss"]
    val_ladder = []
    for step, desc, fns in (
        ("V2_base", "Frozen live_48m_v2 PowOU (11p, 2019-2024)", V2_MEAN_FEATS),
        ("V3_step1", "+ Live 5-man on-court PIT BPM vs team expected 5 BPM (12p)", V2_MEAN_FEATS + ("oncourt_vs_exp_t25",)),
        ("V3_step2", "+ Live 9-zone spatial xEFG shot-quality dominance (13p)", V2_MEAN_FEATS + ("oncourt_vs_exp_t25", "xefg_qual_sp_sqt")),
        ("V3_full", "+ Late-Q4 4-minute clutch scoring run (14p Champion)", V3_MEAN_FEATS),
    ):
        pv = p_va_v2 if step == "V2_base" else predict_pow_ou_v3(fit_pow_ou_v3(tr_d, feat_names=fns, l2=5.0), va_d)
        ev = _eval_split(va_d, pv, v2_va_s5, v2_va_d23)
        val_ladder.append({"step": step, "description": desc, **ev})
        print(f"  {step:10s} | std5={ev['std5']['log_loss']:.5f} (d_v2={ev['std5']['delta_ll_vs_v2']:+.5f}) | d23={ev['dense23']['log_loss']:.5f} (d_v2={ev['dense23']['delta_ll_vs_v2']:+.5f}) | q4_2m={ev['by_checkpoint']['q4_2m']['log_loss']:.5f}")

    # 3. Fit locked models & evaluate ONCE on frozen 2026 Holdout + unseen 2027 OOS
    params_1924, params_1925 = fit_pow_ou_v3(tr_d, V3_MEAN_FEATS, 5.0), fit_pow_ou_v3(trva_d, V3_MEAN_FEATS, 5.0)

    def _eval_full_split(df_e: pd.DataFrame, v2_p: Dict[str, float]) -> Dict[str, Any]:
        p_v2 = predict_v2_pow_ou(v2_p, df_e, tier1_only=False)
        ye, me = df_e["home_win"].to_numpy(float), df_e["is_std"].to_numpy(bool)
        r_s5, r_d23 = _live_binary_metrics(ye[me], p_v2[me])["log_loss"], _live_binary_metrics(ye, p_v2)["log_loss"]
        p_v1 = _norm_cdf_vec(_build_live_design_matrix(df_e, v1_sigma)[0] @ v1_coef)
        preds = {
            "pure_brownian_12.2": _brownian_probs(df_e, 12.2), "frozen_live_48m_v1": p_v1, "frozen_live_48m_v2": p_v2,
            "live_48m_v3_v2_fallback": predict_pow_ou_v3(params_1925, df_e, v2_fallback_only=True),
            "live_48m_v3_2019_2024": predict_pow_ou_v3(params_1924, df_e, v2_fallback_only=False),
            "live_48m_v3_refit_2019_2025": predict_pow_ou_v3(params_1925, df_e, v2_fallback_only=False),
        }
        return {k: _eval_split(df_e, p, r_s5, r_d23) for k, p in preds.items()}

    val_2025_res = {
        "frozen_live_48m_v2": _eval_split(va_d, p_va_v2, v2_va_s5, v2_va_d23),
        "live_48m_v3_v2_fallback": _eval_split(va_d, predict_pow_ou_v3(params_1924, va_d, v2_fallback_only=True), v2_va_s5, v2_va_d23),
        "live_48m_v3_2019_2024": _eval_split(va_d, predict_pow_ou_v3(params_1924, va_d, v2_fallback_only=False), v2_va_s5, v2_va_d23),
    }
    ho_2026_res, oos_2027_res = _eval_full_split(ho_d, v2_p25), _eval_full_split(y27_d, v2_p25)
    y_ot = ho_ot["home_win"].to_numpy(float)
    ot_2026_res = {
        "n_ot_checkpoints": int(len(ho_ot)), "n_ot_games": int(ho_ot["game_id"].nunique()),
        "pure_brownian_12.2": _live_binary_metrics(y_ot, _brownian_probs(ho_ot, 12.2)),
        "frozen_live_48m_v2": _live_binary_metrics(y_ot, predict_v2_pow_ou(v2_p25, ho_ot, tier1_only=False)),
        "live_48m_v3_v2_fallback": _live_binary_metrics(y_ot, predict_pow_ou_v3(params_1925, ho_ot, v2_fallback_only=True)),
        "live_48m_v3_refit_2019_2025": _live_binary_metrics(y_ot, predict_pow_ou_v3(params_1925, ho_ot, v2_fallback_only=False)),
    }

    # Verify exact vectorized vs pure-JSON parity on 200 holdout rows & all invariants
    sample_ho = ho_d.iloc[:: max(1, len(ho_d) // 200)].reset_index(drop=True)
    p_vec_s = predict_pow_ou_v3(params_1925, sample_ho, v2_fallback_only=False)
    max_parity_err = max(
        abs(score_live_v3_pure_json({
            "pregame_spread_home": float(r.pregame_spread_home), "score_diff_home": float(r.score_diff_home),
            "period": int(r.period), "seconds_left_in_period": float(r.secs_in_period), "pace_sum": float(r.pace_sum),
            "live_fta_diff": float(r.h_fta - r.a_fta), "live_ftm_diff": float(r.h_ftm - r.a_ftm), "live_pf_diff": float(r.h_pf - r.a_pf),
            "possession_home": float(r.poss_live), "next_quarter_poss_home": float(r.poss_qbrk),
            "is_playoffs": bool(int(r.season_type) == 3), "oncourt_bpm_vs_exp_diff": float(r.oncourt_bpm_vs_exp_diff),
            "live_xefg_qual_diff": float(r.live_xefg_qual_diff), "live_run_4m_diff": float(r.live_run_4m_diff),
        }, params_1925)["win_prob_home"] - float(p_vec_s[idx]))
        for idx, r in enumerate(sample_ho.itertuples(index=False))
    )
    invariants = verify_pure_json_invariants(params_1925)
    invariants.update({"max_vectorized_vs_pure_json_parity_err": float(max_parity_err), "parity_pass_1e12": bool(max_parity_err <= 1e-12)})
    assert all(invariants[k] for k in ("antisymmetry_pass_1e12", "pretip_pass_1e12", "t0_home_win_exact", "t0_away_win_exact",
                                       "t0_tied_ot_prior_valid", "monotonicity_and_zero_center_pass", "zero_dep_subprocess_pass", "parity_pass_1e12"))

    # Export frozen pure-JSON data/models/live_48m_v3.json
    _f = lambda d: {k: float(v) for k, v in d.items()}
    artifact = ModelArtifact(
        schema_version=1, kind="nba_live_48m_v3", version="3.0.0",
        trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=[2019, 2020, 2021, 2022, 2023, 2024], val_seasons=[2025], holdout_seasons=[2026],
        link="probit", sigma_margin=round(float(params_1925["sig_pre"]), 6),
        linear=LinearBlock(features=list(LIVE_48M_V3_PARAMS), coef=[round(float(params_1925[k]), 6) for k in LIVE_48M_V3_PARAMS],
                           mean=[0.0] * len(LIVE_48M_V3_PARAMS), std=[1.0] * len(LIVE_48M_V3_PARAMS), intercept=0.0),
        margin_linear=None,
        calibration={"home": CalibrationBlock(temp=1.0, intercept=0.0), "neutral": CalibrationBlock(temp=1.0, intercept=0.0)},
        metrics={
            "val_2025": _f(val_2025_res["live_48m_v3_2019_2024"]["std5"]),
            "val_2025_dense23": _f(val_2025_res["live_48m_v3_2019_2024"]["dense23"]),
            "holdout_2026": _f(ho_2026_res["live_48m_v3_refit_2019_2025"]["std5"]),
            "holdout_2026_dense23": _f(ho_2026_res["live_48m_v3_refit_2019_2025"]["dense23"]),
            "holdout_2026_v2_fallback": _f(ho_2026_res["live_48m_v3_v2_fallback"]["std5"]),
            "holdout_2026_overtime": _f(ot_2026_res["live_48m_v3_refit_2019_2025"]),
            "baseline_2026_v2": _f(ho_2026_res["frozen_live_48m_v2"]["std5"]),
            "oos_2027": _f(oos_2027_res["live_48m_v3_refit_2019_2025"]["std5"]),
            "oos_2027_dense23": _f(oos_2027_res["live_48m_v3_refit_2019_2025"]["dense23"]),
            "baseline_2027_v2": _f(oos_2027_res["frozen_live_48m_v2"]["std5"]),
        },
        metadata={
            "architecture": "pow_ou_v3", "fit_seasons": [2019, 2020, 2021, 2022, 2023, 2024, 2025], "training_grid": "dense_23_2min",
            "params": {k: round(float(params_1925[k]), 6) for k in LIVE_48M_V3_PARAMS},
            "params_val_2019_2024": {k: round(float(params_1924[k]), 6) for k in LIVE_48M_V3_PARAMS},
            "feature_formulas": {
                "started_gate": "1 - exp(-(1 - tau_eff) / 0.015)",
                "w_oncourt": "clip(oncourt_bpm_vs_exp_diff, -25, 25) * (secs_in_period > 0) * started * tau_eff^0.25",
                "w_xefg_qual": "clip(live_xefg_qual_diff, -4, 4) * started * sqrt(tau_eff); live_xefg_qual_diff = 10 * ((xpts_h + 12*1.07)/(fga_h + 12) - (xpts_a + 12*1.07)/(fga_a + 12))",
                "w_run4m": "clip(live_run_4m_diff, -20, 20) * started * exp(-tau_eff / (180/2880))",
            },
            "spatial_xpts_zones": zones_1925, "spatial_xpts_zones_2019_2024": zones_1924,
            "xefg_eb_prior_k": _XEFG_PRIOR_K, "xefg_eb_prior_mean": _XEFG_PRIOR_MEAN,
            "v2_graceful_fallback_supported": True,
        },
    )
    artifact = artifact.model_copy(update={"sha256": compute_live_sha256(artifact)})
    save_live_artifact(artifact, OUT_ARTIFACT_PATH)
    reloaded = ModelArtifact.model_validate(json.loads(OUT_ARTIFACT_PATH.read_text(encoding="utf-8")))
    assert verify_live_sha256(reloaded) and verify_artifact_sha256(reloaded), "SHA-256 verification failed!"
    invariants.update({"artifact_sha256": reloaded.sha256, "artifact_sha256_verified": True})

    print("\n=== FROZEN 2026 HOLDOUT & UNSEEN 2027 OOS ===")
    for tag, res in (("2026 Holdout", ho_2026_res), ("2027 OOS", oos_2027_res)):
        for mk in ("frozen_live_48m_v2", "live_48m_v3_v2_fallback", "live_48m_v3_2019_2024", "live_48m_v3_refit_2019_2025"):
            s5, d23 = res[mk]["std5"], res[mk]["dense23"]
            print(f"  [{tag:12s}] {mk:28s} | std5={s5['log_loss']:.5f} (d_v2={s5['delta_ll_vs_v2']:+.5f}, Acc={s5['accuracy_pct']:.2f}%) | d23={d23['log_loss']:.5f} (d_v2={d23['delta_ll_vs_v2']:+.5f})")
    print(f"  [2026 OT     ] v2={ot_2026_res['frozen_live_48m_v2']['log_loss']:.5f} vs v3={ot_2026_res['live_48m_v3_refit_2019_2025']['log_loss']:.5f}")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "agent": "live-v3-lineups", "artifact_path": str(OUT_ARTIFACT_PATH.relative_to(REPO_ROOT)), "artifact_sha256": reloaded.sha256,
        "data_summary": {
            "seasons_extracted": list(range(2019, 2028)),
            "exact_5v5_lineup_coverage_all": round(float(df_all["lineup5_ok"].mean()), 5),
            "exact_5v5_lineup_coverage_2025_2027": round(float(df_all[df_all["season"] >= 2025]["lineup5_ok"].mean()), 5),
            "train_2019_2024_games": int(tr_d["game_id"].nunique()), "val_2025_games": int(va_d["game_id"].nunique()),
            "holdout_2026_games": int(ho_d["game_id"].nunique()), "oos_2027_games": int(y27_d["game_id"].nunique()),
        },
        "oot4_2022_2025_single_feature_ablations": oot_ablation,
        "oot4_2022_2025_v3_combined_vs_v2": {
            "std5_dLL_by_season": v3_oot_s5, "std5_mean_dLL": round(float(np.mean(list(v3_oot_s5.values()))), 5), "std5_wins": int(sum(v < 0.0 for v in v3_oot_s5.values())),
            "dense23_dLL_by_season": v3_oot_d23, "dense23_mean_dLL": round(float(np.mean(list(v3_oot_d23.values()))), 5), "dense23_wins": int(sum(v < 0.0 for v in v3_oot_d23.values())),
            "q4_2m_dLL_by_season": v3_oot_2m, "q4_2m_mean_dLL": round(float(np.mean(list(v3_oot_2m.values()))), 5), "q4_2m_wins": int(sum(v < 0.0 for v in v3_oot_2m.values())),
        },
        "val_2025_incremental_ladder": val_ladder, "val_2025": val_2025_res,
        "holdout_2026": ho_2026_res, "holdout_2026_overtime": ot_2026_res, "oos_2027_ytd": oos_2027_res,
        "posthoc_attribution_diagnostic_not_used_for_selection": {
            "holdout_2026": _posthoc_pillar_attribution(params_1925, ho_d),
            "holdout_2026_overtime": _posthoc_pillar_attribution(params_1925, ho_ot),
            "oos_2027": _posthoc_pillar_attribution(params_1925, y27_d),
        },
        "winning_pure_json_params": {"trained_2019_2024": params_1924, "refit_2019_2025": params_1925, "spatial_xpts_zones_2019_2025": zones_1925},
        "runtime_invariants": invariants,
    }
    OUT_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[hc-live-48m-v3] Saved {OUT_ARTIFACT_PATH} & {OUT_RESULTS_PATH} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
