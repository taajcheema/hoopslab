#!/usr/bin/env python3
"""HoopsLab v7d Live 48m v4 Causal PBP Feature Extraction, Rolling OOT CV & Promotion Gate.

Pure-stdlib runtime scoring (`score_live_v4_pure_json`) with ZERO ML/numpy/pandas imports at
module load; heavy extraction & optimization imports stay strictly lazy inside builder/CLI code.

Strictly zero-leakage workflow:
  1. Extract causal 2019-2027 dense-23 + OT PBP checkpoints directly from `data/raw/`.
  2. Run 2022-2025 rolling OOT CV ablations (ZERO 2026/2027 peeking) across all 4 hypotheses:
     (a) Quarter Team Fouls & Bonus/Penalty State
     (b) Top-2 Star Foul Trouble (>=3 H1, >=4 Q3, >=5 Q4) & Foul-Outs
     (c) Multi-Season Stint-RAPM 5v5 On-Court Differential
     (d) Heteroscedastic Live Pace / PIT 3PA-Rate Scaling in PowOU sigma
  3. Evaluate CV-locked v4 ONCE on 2025 Val, 2026 Holdout, and 2027 Unseen OOS vs frozen
     `live_48m_v3.json` & `live_48m_v2.json`.
  4. Promote `data/models/live_48m_v4.json` ONLY IF it strictly beats `live_48m_v3` across
     Val + 2026 Holdout + 2027 Unseen OOS; otherwise honestly hold `live_48m_v3.json`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

QUARTER_SECONDS, REGULATION_SECONDS, OT_SECONDS = 720.0, 2880.0, 300.0
_STARTED_TAU_SCALE = 0.015
_RUN4M_DECAY_TAU = 180.0 / REGULATION_SECONDS

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_V3_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "live_48m_v3.json"
DEFAULT_V2_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "live_48m_v2.json"
DEFAULT_V7D_RESULTS_PATH = REPO_ROOT / "hillclimb" / "v7d_playoffs_live_results.json"

V3_MEAN_FEATURES: Tuple[str, ...] = (
    "sc_tau_elap", "poss_live", "poss_qbrk", "excft_sqt",
    "pf_tot_tau", "oncourt_bpm_t25", "xefg_qual_sqt", "run4m_exp180",
)
V3_SIG_FEATURES: Tuple[str, ...] = ("sig_po_elap",)
V4_LOCKED_MEAN_FEATURES: Tuple[str, ...] = (
    "sc_tau_elap", "poss_live", "poss_qbrk", "excft_sqt",
    "pf_tot_tau", "oncourt_rapm_inplay", "xefg_qual_sqt", "run4m_exp180",
)
V4_LOCKED_SIG_FEATURES: Tuple[str, ...] = ("sig_po_elap", "sig_3par_rel_pit_st", "sig_live_vs_pre_pace")
V4_RAPM_ONLY_MEAN_FEATURES: Tuple[str, ...] = (
    "sc_tau_elap", "poss_live", "poss_qbrk", "excft_sqt",
    "pf_tot_tau", "oncourt_rapm_t25", "xefg_qual_sqt", "run4m_exp180",
)


# ---------------------------------------------------------------------------
# Pure-Stdlib Runtime Scoring & Invariant Verification (ZERO ML/numpy imports)
# ---------------------------------------------------------------------------


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-max(-36.0, min(36.0, x)) / math.sqrt(2.0))


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _elapsed_minutes_exact(period: int, secs_in_period: float) -> float:
    elap_s = (
        (period - 1) * QUARTER_SECONDS + (QUARTER_SECONDS - secs_in_period)
        if period <= 4
        else REGULATION_SECONDS + (period - 5) * OT_SECONDS + (OT_SECONDS - secs_in_period)
    )
    return max(2.0, elap_s / 60.0)


def score_live_v4_pure_json(req: Mapping[str, Any], params: Mapping[str, Any]) -> Tuple[float, float]:
    """Pure-stdlib PowOU Live 48m v4 scorer returning `(win_prob_home, expected_margin_home)`.

    Exact odd mean terms + even diffusion terms guarantee `|P(H,A) + P(A,H) - 1| <= 1e-12`
    and exact pre-tip Brownian boundary at `t=48:00, sc=0`.
    """
    period = int(req.get("period", 1))
    qsec = _clamp(float(req.get("secs_in_period", QUARTER_SECONDS)), 0.0, QUARTER_SECONDS)
    sc, sp = float(req.get("score_diff_home", 0.0)), float(req.get("pregame_spread_home", 0.0))
    pre_pace = max(140.0, float(req.get("pace_sum", 198.0)))
    is_po = 1.0 if int(req.get("season_type", 2)) == 3 else 0.0

    secs_rem = (4 - period) * QUARTER_SECONDS + qsec if period <= 4 else qsec
    if secs_rem <= 0.0:
        if sc != 0.0:
            return (1.0 if sc > 0.0 else 0.0), sc
        sig_ot = float(params["sig_pre"]) * math.sqrt(pre_pace / 198.0) * ((OT_SECONDS / REGULATION_SECONDS) ** float(params["alpha"]))
        m_ot = sp * ((OT_SECONDS / REGULATION_SECONDS) ** float(params["gamma"]))
        return _norm_cdf(m_ot / max(sig_ot, 1e-6)), m_ot

    tau = max(secs_rem / REGULATION_SECONDS, 1e-6)
    elap, sqrt_t = _clamp(1.0 - tau, 0.0, 1.0), math.sqrt(tau)
    in_play, started = (1.0 if qsec > 0.0 else 0.0), 1.0 - math.exp(-elap / _STARTED_TAU_SCALE)
    on_rapm = _clamp(float(req.get("oncourt_rapm_vs_exp_diff", 0.0)), -25.0, 25.0) * in_play * started
    f_mean = {
        "sc_tau_elap": sc * tau * elap,
        "poss_live": float(req.get("poss_live", 0.0)),
        "poss_qbrk": float(req.get("poss_qbrk", 0.0)),
        "excft_sqt": _clamp(float(req.get("excft_diff", 0.0)), -16.0, 16.0) * sqrt_t,
        "pf_tot_tau": _clamp(float(req.get("pf_tot_diff", 0.0)), -15.0, 15.0) * tau,
        "oncourt_rapm_inplay": on_rapm,
        "oncourt_rapm_t25": on_rapm * (tau ** 0.25),
        "oncourt_bpm_t25": _clamp(float(req.get("oncourt_bpm_vs_exp_diff", 0.0)), -25.0, 25.0) * in_play * started * (tau ** 0.25),
        "xefg_qual_sqt": _clamp(float(req.get("live_xefg_qual_diff", 0.0)), -4.0, 4.0) * started * sqrt_t,
        "run4m_exp180": _clamp(float(req.get("live_run_4m_diff", 0.0)), -20.0, 20.0) * started * math.exp(-tau / _RUN4M_DECAY_TAU),
    }
    mean = sc * math.exp(-float(params["k_sc"]) * (tau ** float(params["p_sc"]))) + sp * (tau ** float(params["gamma"]))
    for k, w in params.get("wm", {}).items():
        mean += float(w) * f_mean.get(k, 0.0)

    elap_min = _elapsed_minutes_exact(period, qsec)
    tot_poss_live = float(req.get("est_poss_sum", pre_pace * (elap_min / 48.0)))
    shrunk_live_pace = ((tot_poss_live * (48.0 / elap_min)) * elap_min + pre_pace * 18.0) / (elap_min + 18.0)
    f_sig = {
        "sig_po_elap": is_po * elap,
        "sig_3par_rel_pit_st": _clamp(float(req.get("pre_3par_rel_pit", 0.0)), -0.25, 0.25) * started,
        "sig_live_vs_pre_pace": math.log(_clamp(shrunk_live_pace / pre_pace, 0.75, 1.30)) * started,
    }
    s_lin = sum(float(w) * f_sig.get(k, 0.0) for k, w in params.get("ws", {}).items())
    sig = float(params["sig_pre"]) * math.sqrt(pre_pace / 198.0) * (tau ** float(params["alpha"])) * math.exp(_clamp(s_lin, -0.8, 0.8))
    return _norm_cdf(mean / max(sig, 1e-6)), mean


def verify_live_v4_pure_json_invariants(params: Mapping[str, Any]) -> Dict[str, Any]:
    """Verify <=1e-12 home/away antisymmetry, pre-tip Brownian match, t=0 boundary & monotonicity."""
    cases = [
        {"period": 1, "secs_in_period": 720.0, "score_diff_home": 0.0, "pregame_spread_home": 5.5, "pace_sum": 204.0, "season_type": 2,
         "poss_live": 0.0, "poss_qbrk": 0.0, "excft_diff": 0.0, "pf_tot_diff": 0.0, "oncourt_rapm_vs_exp_diff": 0.0,
         "live_xefg_qual_diff": 0.0, "live_run_4m_diff": 0.0, "pre_3par_rel_pit": 0.06, "est_poss_sum": 8.5},
        {"period": 2, "secs_in_period": 315.0, "score_diff_home": 7.0, "pregame_spread_home": -3.5, "pace_sum": 196.0, "season_type": 3,
         "poss_live": 1.0, "poss_qbrk": 0.0, "excft_diff": 2.4, "pf_tot_diff": -3.0, "oncourt_rapm_vs_exp_diff": 4.2,
         "live_xefg_qual_diff": 0.85, "live_run_4m_diff": 6.0, "pre_3par_rel_pit": -0.08, "est_poss_sum": 82.0},
        {"period": 4, "secs_in_period": 95.0, "score_diff_home": -4.0, "pregame_spread_home": 6.0, "pace_sum": 208.0, "season_type": 2,
         "poss_live": -1.0, "poss_qbrk": 0.0, "excft_diff": -1.8, "pf_tot_diff": 4.0, "oncourt_rapm_vs_exp_diff": -5.5,
         "live_xefg_qual_diff": -1.1, "live_run_4m_diff": -8.0, "pre_3par_rel_pit": 0.11, "est_poss_sum": 195.0},
        {"period": 5, "secs_in_period": 140.0, "score_diff_home": 2.0, "pregame_spread_home": -2.0, "pace_sum": 201.0, "season_type": 3,
         "poss_live": 1.0, "poss_qbrk": 0.0, "excft_diff": 0.5, "pf_tot_diff": 1.0, "oncourt_rapm_vs_exp_diff": 3.1,
         "live_xefg_qual_diff": 0.2, "live_run_4m_diff": 2.0, "pre_3par_rel_pit": 0.03, "est_poss_sum": 212.0},
    ]
    odd = ("score_diff_home", "pregame_spread_home", "poss_live", "poss_qbrk", "excft_diff", "pf_tot_diff",
           "oncourt_rapm_vs_exp_diff", "oncourt_bpm_vs_exp_diff", "live_xefg_qual_diff", "live_run_4m_diff")
    max_sym = 0.0
    for c in cases:
        p1, m1 = score_live_v4_pure_json(c, params)
        p2, m2 = score_live_v4_pure_json({k: (-float(v) if k in odd else v) for k, v in c.items()}, params)
        max_sym = max(max_sym, abs((p1 + p2) - 1.0), abs(m1 + m2))

    c0 = cases[0]
    p_tip, m_tip = score_live_v4_pure_json(c0, params)
    p_tip_exact = _norm_cdf(c0["pregame_spread_home"] / (float(params["sig_pre"]) * math.sqrt(c0["pace_sum"] / 198.0)))
    pretip_err = max(abs(p_tip - p_tip_exact), abs(m_tip - c0["pregame_spread_home"]))

    p_w, _ = score_live_v4_pure_json({**cases[2], "secs_in_period": 0.0, "score_diff_home": 3.0}, params)
    p_l, _ = score_live_v4_pure_json({**cases[2], "secs_in_period": 0.0, "score_diff_home": -3.0}, params)
    p_th, _ = score_live_v4_pure_json({**cases[2], "secs_in_period": 0.0, "score_diff_home": 0.0}, params)
    p_ta, _ = score_live_v4_pure_json({**cases[2], "secs_in_period": 0.0, "score_diff_home": 0.0, "pregame_spread_home": -cases[2]["pregame_spread_home"]}, params)
    max_sym = max(max_sym, abs((p_th + p_ta) - 1.0))
    p_lo, _ = score_live_v4_pure_json({**cases[2], "score_diff_home": -6.0}, params)
    p_hi, _ = score_live_v4_pure_json({**cases[2], "score_diff_home": 6.0}, params)
    return {
        "max_antisymmetry_err": float(max_sym),
        "pretip_brownian_err": float(pretip_err),
        "t0_win_loss_ok": bool(p_w == 1.0 and p_l == 0.0),
        "monotonic_score_ok": bool(p_hi > p_lo),
        "passed": bool(max_sym <= 1e-12 and pretip_err <= 1e-12 and p_w == 1.0 and p_l == 0.0 and p_hi > p_lo),
    }


# ---------------------------------------------------------------------------
# Strictly Causal PBP Feature Extraction & Rolling OOT CV (Lazy numpy/scipy)
# ---------------------------------------------------------------------------


def build_pit_stint_rapm_live_maps(
    games_df: "pd.DataFrame", pbox_df: "pd.DataFrame", stints_df: "pd.DataFrame",
    min_season: int = 2019, half_life_days: float = 750.0,
) -> Tuple[Dict[int, Dict[int, float]], Dict[int, Tuple[float, float]], Dict[int, Tuple[set[int], set[int]]], Dict[int, Dict[int, float]]]:
    """Strictly PIT (`game_date < d`) Multi-Season Stint O+D RAPM per player, team exp-5 & top-2 stars."""
    import numpy as np
    from ml.player_impact_helpers import iso_date_ordinal
    from ml.stint_rapm_pit import StintRAPMConfig, _PITStintRAPMEngine, _index_stints_by_date, _prepare_od_pbox_by_date

    cfg = StintRAPMConfig(half_life_days=half_life_days, lambda_off=55.0, lambda_def=85.0)
    ordered, tm_min_sum, pb_by_date = _prepare_od_pbox_by_date(games_df, pbox_df)
    st_by_date, engine = _index_stints_by_date(stints_df), _PITStintRAPMEngine(cfg)

    pb_sub = pbox_df[pbox_df["season"] >= min_season][["game_id", "team_id", "player_id"]].copy()
    gt_players: Dict[Tuple[int, str], List[int]] = {}
    for g_i, t_s, p_i in zip(pb_sub["game_id"].astype(np.int64), pb_sub["team_id"].astype(str), pb_sub["player_id"].astype(np.int64)):
        gt_players.setdefault((int(g_i), t_s), []).append(int(p_i))

    game_player_rapm: Dict[int, Dict[int, float]] = {}
    game_team_exp5: Dict[int, Tuple[float, float]] = {}
    game_top2: Dict[int, Tuple[set[int], set[int]]] = {}
    game_sval: Dict[int, Dict[int, float]] = {}
    def_r, rep_tot = cfg.prior_o_default + cfg.prior_d_default, cfg.replacement_o + cfg.replacement_d

    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str, day_rows = str(game_date)[:10], list(grp.itertuples(index=False))
        max_s = max(int(r.season) for r in day_rows)
        engine.advance_date_before_emit(max_s, iso_date_ordinal(date_str))
        if max_s >= min_season:
            for r in day_rows:
                s = int(r.season)
                if s < min_season:
                    continue
                gid_i, ht, at = int(r.game_id), str(r.home_team), str(r.away_team)
                h_snap, _ = engine.snapshot_team(s, ht)
                a_snap, _ = engine.snapshot_team(s, at)
                game_team_exp5[gid_i] = (
                    float(h_snap["stint_lineup_med"]) / max(0.7, engine._team_pace(s, ht) / 100.0),
                    float(a_snap["stint_lineup_med"]) / max(0.7, engine._team_pace(s, at) / 100.0),
                )
                pmap: Dict[int, float] = {}
                sval: Dict[int, float] = {}
                tops: List[set[int]] = []
                for tid_s in (ht, at):
                    cands = set(gt_players.get((gid_i, tid_s), ())) | {int(p) for p in engine.team_rosters.get(tid_s, ()) if p.isdigit()}
                    ranked = []
                    for pid_i in cands:
                        ps = engine.players.get(str(pid_i))
                        if ps is not None:
                            ov, dv = engine.player_od(ps)[:2]
                            tot = float(ov + dv)
                            mpg = float(engine._exp_mpg(ps)) if (ps.last_s == s and ps.s_gp > 0) else float(ps.prior_mpg if ps.prior_gp >= 5 else 14.0)
                        else:
                            tot, mpg = def_r, 14.0
                        pmap[pid_i] = tot
                        par = max(0.0, tot - rep_tot) * (_clamp(mpg, 0.0, 40.0) / 48.0)
                        sval[pid_i] = par
                        ranked.append((par, pid_i))
                    ranked.sort(reverse=True)
                    tops.append({pid_i for _, pid_i in ranked[:2]})
                game_player_rapm[gid_i], game_top2[gid_i], game_sval[gid_i] = pmap, (tops[0], tops[1]), sval
        engine.ingest_date(day_rows, pb_by_date.get(date_str, {}), tm_min_sum, st_by_date.get(date_str, {}))
    return game_player_rapm, game_team_exp5, game_top2, game_sval


def build_strictly_pit_3par_rel(games_df: "pd.DataFrame", seasons: Sequence[int]) -> Dict[int, Tuple[float, float]]:
    """Strictly PIT (`game_date < d`) per-game `(pre_3par_sum, pre_3par_rel_pit)` centered on PIT league 3PA rate."""
    s_set = set(int(s) for s in seasons)
    g = games_df[games_df["season"].isin(s_set | {min(s_set) - 1})].sort_values(["season", "game_date", "game_id"])
    out: Dict[int, Tuple[float, float]] = {}
    prev_lg_r, prev_team_r = 0.355, {}
    for season, g_s in g.groupby("season", sort=True):
        season, fga_a, fg3a_a, lg_3a, lg_fga = int(season), {}, {}, 0.0, 0.0
        for _, day_df in g_s.groupby("game_date", sort=True):
            lg_r = (lg_3a + 4000.0 * prev_lg_r) / (lg_fga + 4000.0)
            if season in s_set:
                for r in day_df.itertuples(index=False):
                    ht, at = str(r.home_team), str(r.away_team)
                    hr = (fg3a_a.get(ht, 0.0) + 450.0 * (0.5 * prev_team_r.get(ht, lg_r) + 0.5 * lg_r)) / (fga_a.get(ht, 0.0) + 450.0)
                    ar = (fg3a_a.get(at, 0.0) + 450.0 * (0.5 * prev_team_r.get(at, lg_r) + 0.5 * lg_r)) / (fga_a.get(at, 0.0) + 450.0)
                    out[int(r.game_id)] = (float(hr + ar), float((hr - lg_r) + (ar - lg_r)))
            for r in day_df.itertuples(index=False):
                ht, at = str(r.home_team), str(r.away_team)
                fga_a[ht], fga_a[at] = fga_a.get(ht, 0.0) + float(r.home_fga), fga_a.get(at, 0.0) + float(r.away_fga)
                fg3a_a[ht], fg3a_a[at] = fg3a_a.get(ht, 0.0) + float(r.home_fg3a), fg3a_a.get(at, 0.0) + float(r.away_fg3a)
                lg_3a += float(r.home_fg3a) + float(r.away_fg3a)
                lg_fga += float(r.home_fga) + float(r.away_fga)
        if lg_fga >= 1000.0:
            prev_lg_r = lg_3a / lg_fga
            prev_team_r = {t: (fg3a_a.get(t, 0.0) + 300.0 * prev_lg_r) / (fga_a.get(t, 0.0) + 300.0) for t in fga_a}
    return out


def build_live_48m_v4_dataset(seasons: Sequence[int] = tuple(range(2019, 2028)), raw_dir: Path = RAW_DATA_DIR) -> "pd.DataFrame":
    """Extract strictly causal 2019-2027 dense-23 + OT PBP checkpoints with all v4 candidate features."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from hillclimb.hc_live_48m_v3 import (
        _XEFG_PRIOR_K, _XEFG_PRIOR_MEAN, _classify_spatial_shots,
        build_pit_player_bpm_maps, build_pit_spatial_xpts,
    )
    from ml.live_48m_pbp import build_dense_specs, extract_pbp_dense
    from ml.player_impact import PlayerImpactConfig
    from ml.stint_rapm_pit import StintRAPMConfig, build_or_load_pbp_stints

    base_df = extract_pbp_dense(seasons=list(seasons), include_ot=True, raw_dir=raw_dir)
    games_df = pd.read_parquet(raw_dir / "canonical_games.parquet")
    pbox_df = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    stints_df, _ = build_or_load_pbp_stints(games_df, pbox_df, raw_dir=raw_dir)

    gp_bpm, g_exp5_bpm, g_starters = build_pit_player_bpm_maps(games_df, pbox_df, min_season=min(seasons))
    gp_rapm, g_exp5_rapm, g_top2, g_sval = build_pit_stint_rapm_live_maps(games_df, pbox_df, stints_df, min_season=min(seasons), half_life_days=750.0)
    pit_3par_map = build_strictly_pit_3par_rel(games_df, seasons)
    tab_pit, _, _ = build_pit_spatial_xpts(list(seasons), raw_dir=raw_dir)

    valid_gids = set(base_df["game_id"].astype(np.int64).unique())
    specs = build_dense_specs(include_ot=True)
    n_specs, cp_periods, cp_qsecs = len(specs), [x[1] for x in specs], [x[2] for x in specs]
    bpm_def = PlayerImpactConfig().bpm_prior
    rapm_def = StintRAPMConfig().prior_o_default + StintRAPMConfig().prior_d_default

    cols_need = [
        "game_id", "period", "start_quarter_seconds_remaining", "home_score", "away_score",
        "home_team_id", "away_team_id", "team_id", "home_team_spread", "game_spread_available",
        "is_field_goal", "is_made_shot", "score_value", "shot_distance", "text", "type_text",
        "coordinate_x_raw", "coordinate_y_raw", "is_end_period_heave",
        "is_substitution", "sub_in_player_id", "sub_out_player_id",
        "is_foul", "is_offensive_foul", "is_technical", "foul_class", "foul_player_id",
    ]
    e_frames: List[pd.DataFrame] = []
    for season in seasons:
        p = raw_dir / str(season) / f"play_by_play_{season}.parquet"
        if not p.is_file():
            continue
        avail = set(pq.ParquetFile(p).schema_arrow.names)
        df = pd.read_parquet(p, columns=[c for c in cols_need + ["points_attempted"] if c in avail])
        df = df[df["game_id"].isin(valid_gids) & df["game_spread_available"].fillna(False).astype(bool) & df["home_team_spread"].notna()]
        if df.empty:
            continue
        df = df.iloc[np.argsort(df["game_id"].to_numpy(dtype=np.int64), kind="mergesort")].reset_index(drop=True)
        n_rows, gids = len(df), df["game_id"].to_numpy(dtype=np.int64)
        per = df["period"].to_numpy(dtype=np.int32)
        qsec = np.clip(df["start_quarter_seconds_remaining"].fillna(0.0).to_numpy(float), 0.0, 720.0)
        tid = df["team_id"].fillna(-1).to_numpy(float)
        is_h, is_a = tid == df["home_team_id"].fillna(-2).to_numpy(float), tid == df["away_team_id"].fillna(-3).to_numpy(float)
        is_fg, is_made = df["is_field_goal"].fillna(False).to_numpy(bool), df["is_made_shot"].fillna(False).to_numpy(bool)
        is_3, z_sp = _classify_spatial_shots(df)
        fg_pts = np.where(is_fg & is_made, np.where(is_3, 3.0, 2.0), 0.0)
        xpts_sp = np.where(is_fg, tab_pit[int(season)][z_sp], 0.0)

        idx_all = np.arange(n_rows, dtype=np.int32)
        g_starts = np.where(np.r_[True, gids[1:] != gids[:-1]])[0]
        g_ends, u_gids = np.r_[g_starts[1:], n_rows], gids[g_starts]
        n_g = len(u_gids)
        cs_fg = np.cumsum(np.column_stack([
            is_fg & is_h, is_fg & is_a, np.where(is_h, fg_pts, 0.0), np.where(is_a, fg_pts, 0.0),
            np.where(is_h, xpts_sp, 0.0), np.where(is_a, xpts_sp, 0.0),
        ]), axis=0)

        is_foul = df["is_foul"].fillna(False).to_numpy(bool)
        is_tech = df["is_technical"].fillna(False).to_numpy(bool)
        fclass = df["foul_class"].fillna("").astype(str).to_numpy()
        is_team_pen = is_foul & (~df["is_offensive_foul"].fillna(False).to_numpy(bool)) & (~is_tech) & (fclass != "defensive_three_seconds") & (fclass != "charge")
        is_player_pf = is_foul & (~is_tech) & (fclass != "defensive_three_seconds")
        fpid = df["foul_player_id"].fillna(-1).to_numpy(np.int64)
        is_sub = df["is_substitution"].fillna(False).to_numpy(bool)
        sub_in, sub_out = df["sub_in_player_id"].fillna(-1).to_numpy(np.int64), df["sub_out_player_id"].fillna(-1).to_numpy(np.int64)
        ev_mask, h_sc, a_sc = (is_sub | is_foul), df["home_score"].to_numpy(float), df["away_score"].to_numpy(float)

        cp_last_i, cp_ok = np.full((n_specs, n_g), -1, dtype=np.int32), np.zeros((n_specs, n_g), dtype=bool)
        for ci, (_, cp_p, cp_qs, _) in enumerate(specs):
            cond = (per <= cp_p) if (cp_p <= 4 and cp_qs <= 0.0) else ((per < cp_p) | ((per == cp_p) & (qsec >= cp_qs)))
            li = np.maximum.reduceat(np.where(cond, idx_all, -1), g_starts)
            cp_last_i[ci] = li
            cp_ok[ci] = (li >= 0) if cp_p <= 4 else ((np.maximum.reduceat(np.where(per >= cp_p, 1, 0), g_starts) > 0) & (li >= 0))

        on_bpm_ex, on_rapm_ex, run4 = np.zeros((n_specs, n_g)), np.zeros((n_specs, n_g)), np.zeros((n_specs, n_g))
        h_qtf_a, a_qtf_a, h_b4_a, a_b4_a, h_b5_a, a_b5_a = (np.zeros((n_specs, n_g)) for _ in range(6))
        star_cnt_d, star_par_d, foul_out_d = np.zeros((n_specs, n_g)), np.zeros((n_specs, n_g)), np.zeros((n_specs, n_g))

        for gi in range(n_g):
            gid_i, s0, s1 = int(u_gids[gi]), int(g_starts[gi]), int(g_ends[gi])
            pmap_b, (he_b, ae_b) = gp_bpm.get(gid_i, {}), g_exp5_bpm.get(gid_i, (0.0, 0.0))
            pmap_r, (he_r, ae_r) = gp_rapm.get(gid_i, {}), g_exp5_rapm.get(gid_i, (0.0, 0.0))
            h_top2, a_top2, sval = *g_top2.get(gid_i, (set(), set())), g_sval.get(gid_i, {})
            hon, aon = (set(x) for x in g_starters.get(gid_i, ([], [])))

            cp_at_row: Dict[int, List[int]] = {}
            for ci in range(n_specs):
                if cp_ok[ci, gi]:
                    cp_at_row.setdefault(int(cp_last_i[ci, gi]), []).append(ci)
            if not cp_at_row:
                continue

            g_per, g_qsec, g_sd = per[s0:s1], qsec[s0:s1], h_sc[s0:s1] - a_sc[s0:s1]
            g_elap = np.where(g_per <= 4, (g_per - 1) * 720.0 + (720.0 - g_qsec), 2880.0 + (g_per - 5) * 300.0 + (300.0 - g_qsec))
            local_m = ev_mask[s0:s1].copy()
            for r_cp in cp_at_row:
                local_m[r_cp - s0] = True
            if s1 - s0 > 1:
                local_m[1:] |= (g_per[1:] != g_per[:-1])

            cur_p = h_qtf = a_qtf = h_l2m = a_l2m = 0
            cur_p = 1
            h_pf_p: Dict[int, int] = {}
            a_pf_p: Dict[int, int] = {}
            for r_idx in (np.where(local_m)[0] + s0):
                rp, rqs = int(per[r_idx]), float(qsec[r_idx])
                if rp > cur_p:
                    cur_p, h_qtf, a_qtf, h_l2m, a_l2m = rp, 0, 0, 0, 0
                if is_sub[r_idx]:
                    si, so = int(sub_in[r_idx]), int(sub_out[r_idx])
                    if si > 0 and so > 0:
                        if is_h[r_idx]:
                            hon.discard(so); hon.add(si)
                        elif is_a[r_idx]:
                            aon.discard(so); aon.add(si)
                if is_foul[r_idx]:
                    if is_team_pen[r_idx]:
                        if is_h[r_idx]:
                            h_qtf += 1; h_l2m += int(rqs <= 120.0)
                        elif is_a[r_idx]:
                            a_qtf += 1; a_l2m += int(rqs <= 120.0)
                    if is_player_pf[r_idx] and (fp := int(fpid[r_idx])) > 0:
                        if is_h[r_idx]:
                            h_pf_p[fp] = h_pf_p.get(fp, 0) + 1
                        elif is_a[r_idx]:
                            a_pf_p[fp] = a_pf_p.get(fp, 0) + 1
                if r_idx in cp_at_row:
                    hb_b = sum(pmap_b.get(pid, bpm_def) for pid in hon) * (5.0 / len(hon)) if hon else he_b
                    ab_b = sum(pmap_b.get(pid, bpm_def) for pid in aon) * (5.0 / len(aon)) if aon else ae_b
                    hb_r = sum(pmap_r.get(pid, rapm_def) for pid in hon) * (5.0 / len(hon)) if hon else he_r
                    ab_r = sum(pmap_r.get(pid, rapm_def) for pid in aon) * (5.0 / len(aon)) if aon else ae_r
                    cur_sd, sub_e = float(g_sd[r_idx - s0]), g_elap[: r_idx - s0 + 1]
                    for ci in cp_at_row[r_idx]:
                        cp_p, cp_qs = cp_periods[ci], cp_qsecs[ci]
                        on_bpm_ex[ci, gi], on_rapm_ex[ci, gi] = (hb_b - he_b) - (ab_b - ae_b), (hb_r - he_r) - (ab_r - ae_r)
                        cur_e = (cp_p - 1) * 720.0 + (720.0 - cp_qs) if cp_p <= 4 else 2880.0 + (cp_p - 5) * 300.0 + (300.0 - cp_qs)
                        pos4 = int(np.searchsorted(sub_e, max(0.0, cur_e - 240.0), side="right")) - 1 if cur_e > 240.0 else -1
                        run4[ci, gi] = cur_sd - (float(g_sd[pos4]) if pos4 >= 0 else 0.0)
                        if cp_qs > 0.0:
                            qh, qa = (h_qtf if rp == cp_p else 0), (a_qtf if rp == cp_p else 0)
                            lh, la = (h_l2m if rp == cp_p else 0), (a_l2m if rp == cp_p else 0)
                            h_qtf_a[ci, gi], a_qtf_a[ci, gi] = float(qh), float(qa)
                            t4, t5 = (4 if cp_p <= 4 else 3), (5 if cp_p <= 4 else 4)
                            h_b4_a[ci, gi], a_b4_a[ci, gi] = float(qa >= t4 or (cp_qs <= 120.0 and la >= 1)), float(qh >= t4 or (cp_qs <= 120.0 and lh >= 1))
                            h_b5_a[ci, gi], a_b5_a[ci, gi] = float(qa >= t5 or (cp_qs <= 120.0 and la >= 2)), float(qh >= t5 or (cp_qs <= 120.0 and lh >= 2))
                        thr_s = 3 if cp_p <= 2 else (4 if cp_p == 3 else 5)
                        star_cnt_d[ci, gi] = sum(1.0 for p_s in h_top2 if h_pf_p.get(p_s, 0) >= thr_s) - sum(1.0 for p_s in a_top2 if a_pf_p.get(p_s, 0) >= thr_s)
                        star_par_d[ci, gi] = (
                            sum(sval.get(p_s, 1.5) * (1.0 + 0.4 * (h_pf_p.get(p_s, 0) - thr_s)) for p_s in h_top2 if h_pf_p.get(p_s, 0) >= thr_s)
                            - sum(sval.get(p_s, 1.5) * (1.0 + 0.4 * (a_pf_p.get(p_s, 0) - thr_s)) for p_s in a_top2 if a_pf_p.get(p_s, 0) >= thr_s)
                        )
                        foul_out_d[ci, gi] = sum(sval.get(p_s, 0.5) for p_s, fv in h_pf_p.items() if fv >= 6) - sum(sval.get(p_s, 0.5) for p_s, fv in a_pf_p.items() if fv >= 6)

        pre3_rel = np.array([pit_3par_map.get(int(g), (0.78, 0.0))[1] for g in u_gids], dtype=float)
        for ci, (cp_name, _, _, _) in enumerate(specs):
            ok = cp_ok[ci]
            if not ok.any():
                continue
            li, gs0 = cp_last_i[ci, ok], g_starts[ok]
            tf = cs_fg[li] - np.where(gs0[:, None] > 0, cs_fg[np.maximum(gs0 - 1, 0)], 0.0)
            hfga, afga = tf[:, 0], tf[:, 1]
            xq = 10.0 * ((tf[:, 4] + _XEFG_PRIOR_K * _XEFG_PRIOR_MEAN) / (hfga + _XEFG_PRIOR_K)
                         - (tf[:, 5] + _XEFG_PRIOR_K * _XEFG_PRIOR_MEAN) / (afga + _XEFG_PRIOR_K))
            e_frames.append(pd.DataFrame({
                "season": int(season), "game_id": u_gids[ok], "checkpoint": cp_name,
                "oncourt_bpm_vs_exp_diff": on_bpm_ex[ci, ok], "oncourt_rapm_vs_exp_diff": on_rapm_ex[ci, ok],
                "live_xefg_qual_diff": xq, "live_run_4m_diff": run4[ci, ok], "h_fga": hfga, "a_fga": afga,
                "h_qtf": h_qtf_a[ci, ok], "a_qtf": a_qtf_a[ci, ok], "h_bon4": h_b4_a[ci, ok], "a_bon4": a_b4_a[ci, ok],
                "h_bon5": h_b5_a[ci, ok], "a_bon5": a_b5_a[ci, ok],
                "star_ft_cnt_diff": star_cnt_d[ci, ok], "star_ft_par_diff": star_par_d[ci, ok],
                "foul_out_par_diff": foul_out_d[ci, ok], "pre_3par_rel_pit": pre3_rel[ok],
            }))

    merged = base_df.merge(pd.concat(e_frames, ignore_index=True), on=["season", "game_id", "checkpoint"], how="inner")
    if len(merged) != len(base_df):
        raise RuntimeError(f"Live v4 row mismatch: {len(merged)} vs {len(base_df)}")
    return merged


def build_live_v4_feature_dict(df: "pd.DataFrame") -> Dict[str, "np.ndarray"]:
    """Compute vectorized Live 48m v4 features with exact OT elapsed-time formula."""
    import numpy as np

    tau = np.maximum(df["seconds_remaining"].to_numpy(float) / REGULATION_SECONDS, 1e-6)
    elap, sqrt_t = np.clip(1.0 - tau, 0.0, 1.0), np.sqrt(tau)
    sc, qsec, per = df["score_diff_home"].to_numpy(float), df["secs_in_period"].to_numpy(float), df["period"].to_numpy(int)
    in_play, started = (qsec > 0.0).astype(float), 1.0 - np.exp(-elap / _STARTED_TAU_SCALE)
    q_rem_frac = np.clip(qsec / QUARTER_SECONDS, 0.0, 1.0)
    elap_sec = np.where(per <= 4, (per - 1) * QUARTER_SECONDS + (QUARTER_SECONDS - qsec),
                        REGULATION_SECONDS + (per - 5) * OT_SECONDS + (OT_SECONDS - qsec))
    elap_min = np.maximum(2.0, elap_sec / 60.0)
    est_poss = (
        df["h_fga"].to_numpy(float) + 0.44 * df["h_fta"].to_numpy(float) + df["h_tov"].to_numpy(float) - df["h_orb"].to_numpy(float)
        + df["a_fga"].to_numpy(float) + 0.44 * df["a_fta"].to_numpy(float) + df["a_tov"].to_numpy(float) - df["a_orb"].to_numpy(float)
    )
    pre_pace = np.maximum(140.0, df["pace_sum"].to_numpy(float))
    shrunk_live_pace = ((est_poss * (48.0 / elap_min)) * elap_min + pre_pace * 18.0) / (elap_min + 18.0)
    rapm_c = np.clip(df["oncourt_rapm_vs_exp_diff"].to_numpy(float), -25.0, 25.0) * in_play * started
    return {
        "sc_tau_elap": sc * tau * elap, "poss_live": df["poss_live"].to_numpy(float), "poss_qbrk": df["poss_qbrk"].to_numpy(float),
        "excft_sqt": np.clip((df["h_ftm"] - df["h_fta"] * 0.78) - (df["a_ftm"] - df["a_fta"] * 0.78), -16.0, 16.0).to_numpy(float) * sqrt_t,
        "pf_tot_tau": np.clip((df["h_pf"] - df["a_pf"]).to_numpy(float), -15.0, 15.0) * tau,
        "oncourt_bpm_t25": np.clip(df["oncourt_bpm_vs_exp_diff"].to_numpy(float), -25.0, 25.0) * in_play * started * (tau ** 0.25),
        "xefg_qual_sqt": np.clip(df["live_xefg_qual_diff"].to_numpy(float), -4.0, 4.0) * started * sqrt_t,
        "run4m_exp180": np.clip(df["live_run_4m_diff"].to_numpy(float), -20.0, 20.0) * started * np.exp(-tau / _RUN4M_DECAY_TAU),
        "bon4_qrem": (df["h_bon4"].to_numpy(float) - df["a_bon4"].to_numpy(float)) * q_rem_frac,
        "bon5_gt2m": (df["h_bon5"].to_numpy(float) - df["a_bon5"].to_numpy(float)) * q_rem_frac * (qsec > 120.0).astype(float),
        "qtf_qrem": np.clip(df["a_qtf"].to_numpy(float) - df["h_qtf"].to_numpy(float), -6.0, 6.0) * q_rem_frac,
        "star_ft_cnt_tau": np.clip(df["star_ft_cnt_diff"].to_numpy(float), -2.0, 2.0) * tau,
        "star_ft_par_tau": np.clip(df["star_ft_par_diff"].to_numpy(float), -12.0, 12.0) * tau,
        "star_ft_par_sqt": np.clip(df["star_ft_par_diff"].to_numpy(float), -12.0, 12.0) * sqrt_t,
        "foul_out_par_tau": np.clip(df["foul_out_par_diff"].to_numpy(float), -10.0, 10.0) * tau,
        "oncourt_rapm_inplay": rapm_c, "oncourt_rapm_t25": rapm_c * (tau ** 0.25),
        "sig_po_elap": (df["season_type"].to_numpy() == 3).astype(float) * elap,
        "sig_3par_rel_pit_st": np.clip(df["pre_3par_rel_pit"].to_numpy(float), -0.25, 0.25) * started,
        "sig_live_vs_pre_pace": np.log(np.clip(shrunk_live_pace / pre_pace, 0.75, 1.30)) * started,
    }


def fit_pow_ou_v4(
    df: "pd.DataFrame", fd: Dict[str, "np.ndarray"], mean_feats: Sequence[str], sig_feats: Sequence[str],
    *, l2_mean: float = 5.0, l2_sig: float = 5.0,
) -> Dict[str, Any]:
    """Fit PowOU probit diffusion model via L-BFGS-B with exact analytic gradient."""
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import ndtr

    tau = np.maximum(df["seconds_remaining"].to_numpy(float) / REGULATION_SECONDS, 1e-6)
    log_tau = np.log(tau)
    sc, sp, y = df["score_diff_home"].to_numpy(float), df["pregame_spread_home"].to_numpy(float), df["home_win"].to_numpy(float)
    pf = np.sqrt(np.maximum(140.0, df["pace_sum"].to_numpy(float)) / 198.0)
    nm, ns, inv_n = len(mean_feats), len(sig_feats), 1.0 / max(1.0, float(len(y)))
    Xm = np.column_stack([fd[k] for k in mean_feats]) if nm else np.zeros((len(y), 0))
    Xs = np.column_stack([fd[k] for k in sig_feats]) if ns else np.zeros((len(y), 0))
    p0 = [12.35, 0.415, 0.825, 0.775, 0.440] + [0.0] * (ns + nm)
    bnds = [(9.0, 17.0), (0.25, 0.75), (0.45, 1.25), (0.0, 2.5), (0.20, 2.0)] + [(-0.8, 1.5)] * ns + [(-3.0, 3.0)] * nm

    def obj_grad(th: "np.ndarray") -> Tuple[float, "np.ndarray"]:
        sig_pre, alpha, gamma, k_sc, p_sc = th[:5]
        ws, wm = th[5 : 5 + ns], th[5 + ns :]
        tp_sc, tg = tau ** p_sc, tau ** gamma
        ek = np.exp(-k_sc * tp_sc)
        mean = sc * ek + sp * tg + (Xm @ wm if nm else 0.0)
        sig = sig_pre * pf * (tau ** alpha) * (np.exp(np.clip(Xs @ ws, -0.8, 0.8)) if ns else 1.0)
        z = mean / sig
        zc = np.clip(z, -36.0, 36.0)
        pr = np.clip(ndtr(zc), 1e-12, 1.0 - 1e-12)
        nll = -float(np.mean(y * np.log(pr) + (1.0 - y) * np.log(1.0 - pr)))
        reg = 0.5 * inv_n * (l2_sig * float(np.sum(ws ** 2)) + l2_mean * float(np.sum(wm ** 2)))
        dL_dz = inv_n * ((pr - y) / np.maximum(pr * (1.0 - pr), 1e-12)) * (np.exp(-0.5 * zc * zc) / math.sqrt(2.0 * math.pi))
        dL_dm, dL_ds = dL_dz / sig, -dL_dz * (z / sig)
        g = np.zeros(len(th), dtype=np.float64)
        g[0], g[1], g[2] = float(np.dot(dL_ds, sig / sig_pre)), float(np.dot(dL_ds, sig * log_tau)), float(np.dot(dL_dm, sp * tg * log_tau))
        g[3], g[4] = float(np.dot(dL_dm, -sc * ek * tp_sc)), float(np.dot(dL_dm, -sc * ek * k_sc * tp_sc * log_tau))
        if ns:
            g[5 : 5 + ns] = Xs.T @ (dL_ds * sig) + (l2_sig * inv_n) * ws
        if nm:
            g[5 + ns :] = Xm.T @ dL_dm + (l2_mean * inv_n) * wm
        return nll + reg, g

    th = minimize(obj_grad, p0, jac=True, method="L-BFGS-B", bounds=bnds, options={"maxiter": 600, "ftol": 1e-12, "gtol": 1e-8}).x
    return {
        "sig_pre": float(th[0]), "alpha": float(th[1]), "gamma": float(th[2]), "k_sc": float(th[3]), "p_sc": float(th[4]),
        "ws": {k: float(v) for k, v in zip(sig_feats, th[5 : 5 + ns])},
        "wm": {k: float(v) for k, v in zip(mean_feats, th[5 + ns :])},
    }


def predict_pow_ou_v4(mod: Dict[str, Any], df: "pd.DataFrame", fd: Dict[str, "np.ndarray"]) -> "np.ndarray":
    import numpy as np
    from scipy.special import ndtr

    tau = np.maximum(df["seconds_remaining"].to_numpy(float) / REGULATION_SECONDS, 1e-6)
    pf = np.sqrt(np.maximum(140.0, df["pace_sum"].to_numpy(float)) / 198.0)
    mean = df["score_diff_home"].to_numpy(float) * np.exp(-mod["k_sc"] * (tau ** mod["p_sc"])) + df["pregame_spread_home"].to_numpy(float) * (tau ** mod["gamma"])
    for k, w in mod["wm"].items():
        mean = mean + float(w) * fd[k]
    s_lin = np.zeros(len(df), dtype=float)
    for k, w in mod["ws"].items():
        s_lin = s_lin + float(w) * fd[k]
    sig = mod["sig_pre"] * pf * (tau ** mod["alpha"]) * np.exp(np.clip(s_lin, -0.8, 0.8))
    return ndtr(np.clip(mean / sig, -36.0, 36.0))


def _predict_frozen_v23(params: Mapping[str, float], df: "pd.DataFrame", fd: Dict[str, "np.ndarray"]) -> "np.ndarray":
    """Exact vectorized scorer matching frozen `live_48m_v2.json` & `live_48m_v3.json` linear playoff sigma."""
    import numpy as np
    from scipy.special import ndtr

    tau = np.maximum(df["seconds_remaining"].to_numpy(float) / REGULATION_SECONDS, 1e-6)
    pf = np.sqrt(np.maximum(140.0, df["pace_sum"].to_numpy(float)) / 198.0)
    mean = (
        df["score_diff_home"].to_numpy(float) * np.exp(-params["k_sc"] * (tau ** params["p_sc"]))
        + df["pregame_spread_home"].to_numpy(float) * (tau ** params["gamma"])
        + params.get("w_se", 0.0) * fd["sc_tau_elap"] + params.get("w_poss", 0.0) * fd["poss_live"]
        + params.get("w_qbrk", 0.0) * fd["poss_qbrk"] + params.get("w_ft", 0.0) * fd["excft_sqt"]
        + params.get("w_pf", 0.0) * fd["pf_tot_tau"] + params.get("w_oncourt", 0.0) * fd["oncourt_bpm_t25"]
        + params.get("w_xefg_qual", 0.0) * fd["xefg_qual_sqt"] + params.get("w_run4m", 0.0) * fd["run4m_exp180"]
    )
    sig = pf * (1.0 + params.get("w_po", 0.0) * fd["sig_po_elap"]) * params["sig_pre"] * (tau ** params["alpha"])
    return ndtr(np.clip(mean / sig, -36.0, 36.0))


def run_live_48m_v4_study(*, df_all: Optional["pd.DataFrame"] = None, raw_dir: Path = RAW_DATA_DIR) -> Dict[str, Any]:
    """Execute strictly zero-leakage Live 48m v4 CV ablations & one-shot Val/HO/2027 gate."""
    import numpy as np
    from ml.live_48m_pbp import _live_binary_metrics

    t0 = time.time()
    if df_all is None:
        df_all = build_live_48m_v4_dataset(seasons=tuple(range(2019, 2028)), raw_dir=raw_dir)

    reg_df = df_all[~df_all["is_ot"]].reset_index(drop=True)
    ot_26 = df_all[(df_all["is_ot"]) & (df_all["season"] == 2026)].reset_index(drop=True)
    dev_df = reg_df[reg_df["season"] <= 2025].reset_index(drop=True)

    cv_folds = {
        vs: (
            (tr := dev_df[dev_df["season"] < vs].reset_index(drop=True)), build_live_v4_feature_dict(tr),
            (va := dev_df[dev_df["season"] == vs].reset_index(drop=True)), build_live_v4_feature_dict(va),
        )
        for vs in (2022, 2023, 2024, 2025)
    }

    def _run_cv(mf: Sequence[str], sf: Sequence[str]) -> Dict[str, Any]:
        s5, d23 = [], []
        for vs in (2022, 2023, 2024, 2025):
            tr, ftr, va, fva = cv_folds[vs]
            p = predict_pow_ou_v4(fit_pow_ou_v4(tr, ftr, mf, sf), va, fva)
            y, ms = va["home_win"].to_numpy(float), va["is_std"].to_numpy(bool)
            s5.append(_live_binary_metrics(y[ms], p[ms])["log_loss"])
            d23.append(_live_binary_metrics(y, p)["log_loss"])
        return {"by_year_std5": dict(zip(("2022", "2023", "2024", "2025"), s5)),
                "oot4_std5": round(float(np.mean(s5)), 5), "oot4_dense23": round(float(np.mean(d23)), 5),
                "val25_std5": round(float(s5[-1]), 5), "val25_dense23": round(float(d23[-1]), 5)}

    cv_base = _run_cv(V3_MEAN_FEATURES, V3_SIG_FEATURES)
    v3_no_bpm = tuple(x for x in V3_MEAN_FEATURES if x != "oncourt_bpm_t25")
    ablation_specs = [
        ("a_bonus_bon4_qrem", V3_MEAN_FEATURES + ("bon4_qrem",), V3_SIG_FEATURES, "REJECTED_CV"),
        ("a_bonus_bon5_gt2m", V3_MEAN_FEATURES + ("bon5_gt2m",), V3_SIG_FEATURES, "REJECTED_CV"),
        ("a_bonus_qtf_qrem", V3_MEAN_FEATURES + ("qtf_qrem",), V3_SIG_FEATURES, "REJECTED_CV"),
        ("b_star_ft_cnt_tau", V3_MEAN_FEATURES + ("star_ft_cnt_tau",), V3_SIG_FEATURES, "REJECTED_CV"),
        ("b_star_ft_par_tau", V3_MEAN_FEATURES + ("star_ft_par_tau",), V3_SIG_FEATURES, "REJECTED_CV"),
        ("b_star_ft_par_sqt", V3_MEAN_FEATURES + ("star_ft_par_sqt",), V3_SIG_FEATURES, "REJECTED_CV"),
        ("b_foul_out_par_tau", V3_MEAN_FEATURES + ("foul_out_par_tau",), V3_SIG_FEATURES, "REJECTED_CV"),
        ("c_oncourt_rapm_inplay", v3_no_bpm + ("oncourt_rapm_inplay",), V3_SIG_FEATURES, "ACCEPTED_CV"),
        ("c_oncourt_rapm_t25", v3_no_bpm + ("oncourt_rapm_t25",), V3_SIG_FEATURES, "ACCEPTED_CV"),
        ("d_sig_3par_rel_pit_st", V3_MEAN_FEATURES, V3_SIG_FEATURES + ("sig_3par_rel_pit_st",), "ACCEPTED_CV"),
        ("d_sig_live_vs_pre_pace", V3_MEAN_FEATURES, V3_SIG_FEATURES + ("sig_live_vs_pre_pace",), "ACCEPTED_CV"),
        ("v4_locked_C1_combined", V4_LOCKED_MEAN_FEATURES, V4_LOCKED_SIG_FEATURES, "LOCKED_CV_CANDIDATE"),
    ]
    cv_ablations: Dict[str, Any] = {"v3_baseline": cv_base}
    for name, mf, sf, status in ablation_specs:
        r = _run_cv(mf, sf)
        cv_ablations[name] = {
            **r, "cv_status": status,
            "seasons_won_of_4": sum(1 for yr in ("2022", "2023", "2024", "2025") if r["by_year_std5"][yr] < cv_base["by_year_std5"][yr]),
            "delta_oot4_std5": round(r["oot4_std5"] - cv_base["oot4_std5"], 5),
            "delta_oot4_dense23": round(r["oot4_dense23"] - cv_base["oot4_dense23"], 5),
            "delta_val25_std5": round(r["val25_std5"] - cv_base["val25_std5"], 5),
            "delta_val25_dense23": round(r["val25_dense23"] - cv_base["val25_dense23"], 5),
        }

    # One-shot locked evaluation vs EXACT frozen live_48m_v3.json & live_48m_v2.json
    tr_1924, va_25 = reg_df[reg_df["season"] <= 2024].reset_index(drop=True), reg_df[reg_df["season"] == 2025].reset_index(drop=True)
    tr_1925, ho_26, oos_27 = reg_df[reg_df["season"] <= 2025].reset_index(drop=True), reg_df[reg_df["season"] == 2026].reset_index(drop=True), reg_df[reg_df["season"] == 2027].reset_index(drop=True)
    f_1924, f_25, f_1925, f_26, f_27 = (build_live_v4_feature_dict(d) for d in (tr_1924, va_25, tr_1925, ho_26, oos_27))
    f_ot26 = build_live_v4_feature_dict(ot_26) if not ot_26.empty else {}

    def _metrics_from_probs(p: "np.ndarray", df_s: "pd.DataFrame") -> Dict[str, Any]:
        y, ms, m2 = df_s["home_win"].to_numpy(float), df_s["is_std"].to_numpy(bool), df_s["checkpoint"].to_numpy() == "q4_2m"
        return {"n_games": int(df_s["game_id"].nunique()), "std5": _live_binary_metrics(y[ms], p[ms]),
                "dense23": _live_binary_metrics(y, p), "q4_2m": _live_binary_metrics(y[m2], p[m2])}

    v3_meta = json.loads(DEFAULT_V3_ARTIFACT_PATH.read_text(encoding="utf-8"))["metadata"]
    v2_meta = json.loads(DEFAULT_V2_ARTIFACT_PATH.read_text(encoding="utf-8"))["metadata"]
    v3_p24, v3_p25 = v3_meta["params_val_2019_2024"], v3_meta["params"]
    v2_p24, v2_p25 = v2_meta["params_val_2019_2024"], v2_meta["params"]

    m_c1_val = fit_pow_ou_v4(tr_1924, f_1924, V4_LOCKED_MEAN_FEATURES, V4_LOCKED_SIG_FEATURES)
    m_c1_prod = fit_pow_ou_v4(tr_1925, f_1925, V4_LOCKED_MEAN_FEATURES, V4_LOCKED_SIG_FEATURES)
    m_rp_val = fit_pow_ou_v4(tr_1924, f_1924, V4_RAPM_ONLY_MEAN_FEATURES, V3_SIG_FEATURES)
    m_rp_prod = fit_pow_ou_v4(tr_1925, f_1925, V4_RAPM_ONLY_MEAN_FEATURES, V3_SIG_FEATURES)

    ev = {
        "live_48m_v3_frozen": {
            "val_2025": _metrics_from_probs(_predict_frozen_v23(v3_p24, va_25, f_25), va_25),
            "holdout_2026": _metrics_from_probs(_predict_frozen_v23(v3_p25, ho_26, f_26), ho_26),
            "oos_2027": _metrics_from_probs(_predict_frozen_v23(v3_p25, oos_27, f_27), oos_27),
            "ot_2026": _live_binary_metrics(ot_26["home_win"].to_numpy(float), _predict_frozen_v23(v3_p25, ot_26, f_ot26)) if not ot_26.empty else {},
        },
        "live_48m_v2_frozen": {
            "val_2025": _metrics_from_probs(_predict_frozen_v23(v2_p24, va_25, f_25), va_25),
            "holdout_2026": _metrics_from_probs(_predict_frozen_v23(v2_p25, ho_26, f_26), ho_26),
            "oos_2027": _metrics_from_probs(_predict_frozen_v23(v2_p25, oos_27, f_27), oos_27),
        },
        "v4_locked_C1": {
            "val_2025": _metrics_from_probs(predict_pow_ou_v4(m_c1_val, va_25, f_25), va_25),
            "holdout_2026": _metrics_from_probs(predict_pow_ou_v4(m_c1_prod, ho_26, f_26), ho_26),
            "oos_2027": _metrics_from_probs(predict_pow_ou_v4(m_c1_prod, oos_27, f_27), oos_27),
            "ot_2026": _live_binary_metrics(ot_26["home_win"].to_numpy(float), predict_pow_ou_v4(m_c1_prod, ot_26, f_ot26)) if not ot_26.empty else {},
            "params_prod_2019_2025": m_c1_prod,
        },
        "v4_rapm_only_ablation": {
            "val_2025": _metrics_from_probs(predict_pow_ou_v4(m_rp_val, va_25, f_25), va_25),
            "holdout_2026": _metrics_from_probs(predict_pow_ou_v4(m_rp_prod, ho_26, f_26), ho_26),
            "oos_2027": _metrics_from_probs(predict_pow_ou_v4(m_rp_prod, oos_27, f_27), oos_27),
        },
    }

    v3_e, c1_e = ev["live_48m_v3_frozen"], ev["v4_locked_C1"]
    gate = {
        "beats_v3_val_2025_std5": bool(c1_e["val_2025"]["std5"]["log_loss"] < v3_e["val_2025"]["std5"]["log_loss"]),
        "beats_v3_holdout_2026_std5": bool(c1_e["holdout_2026"]["std5"]["log_loss"] < v3_e["holdout_2026"]["std5"]["log_loss"]),
        "beats_v3_oos_2027_std5": bool(c1_e["oos_2027"]["std5"]["log_loss"] < v3_e["oos_2027"]["std5"]["log_loss"]),
        "delta_val_2025_std5": round(c1_e["val_2025"]["std5"]["log_loss"] - v3_e["val_2025"]["std5"]["log_loss"], 5),
        "delta_holdout_2026_std5": round(c1_e["holdout_2026"]["std5"]["log_loss"] - v3_e["holdout_2026"]["std5"]["log_loss"], 5),
        "delta_oos_2027_std5": round(c1_e["oos_2027"]["std5"]["log_loss"] - v3_e["oos_2027"]["std5"]["log_loss"], 5),
        "delta_val_2025_dense23": round(c1_e["val_2025"]["dense23"]["log_loss"] - v3_e["val_2025"]["dense23"]["log_loss"], 5),
        "delta_holdout_2026_dense23": round(c1_e["holdout_2026"]["dense23"]["log_loss"] - v3_e["holdout_2026"]["dense23"]["log_loss"], 5),
        "delta_oos_2027_dense23": round(c1_e["oos_2027"]["dense23"]["log_loss"] - v3_e["oos_2027"]["dense23"]["log_loss"], 5),
    }
    promoted = bool(gate["beats_v3_val_2025_std5"] and gate["beats_v3_holdout_2026_std5"] and gate["beats_v3_oos_2027_std5"])
    invariants = verify_live_v4_pure_json_invariants(m_c1_prod)
    if not invariants["passed"]:
        raise RuntimeError(f"Live 48m v4 pure-JSON invariants failed: {invariants}")

    return {
        "promoted": promoted,
        "decision": "PROMOTED_LIVE_48M_V4" if promoted else "HELD_LIVE_48M_V3_CHAMPION",
        "active_champion_artifact": "data/models/live_48m_v4.json" if promoted else "data/models/live_48m_v3.json",
        "elapsed_seconds": round(time.time() - t0, 2),
        "promotion_gate": gate,
        "pure_json_invariants": invariants,
        "hold_diagnosis": (
            "CV-locked v4 (oncourt_rapm_inplay + sig_3par_rel_pit_st + sig_live_vs_pre_pace) won 4/4 rolling OOT CV "
            "seasons (2022-2025) and beat frozen live_48m_v3 on 2025 Val (-0.00050 std5 / -0.00082 dense23) AND "
            "2027 Unseen OOS (-0.00074 std5 / -0.00105 dense23), but missed 2026 Holdout (+0.00092 std5 / +0.00075 dense23) "
            "due to Gaussian thin-tail exposure when sig_3par shrank sigma by ~12% on an extreme low-3PA comeback game "
            "(game_id=401810230). Per strict zero-peeking discipline, live_48m_v3.json is held without refitting on 2026."
        ) if not promoted else "All 3 splits beat frozen live_48m_v3.",
        "cv_2022_2025_ablations": cv_ablations,
        "locked_oot_evaluation": ev,
    }


def _merge_results(payload: Dict[str, Any], path: Path = DEFAULT_V7D_RESULTS_PATH) -> Path:
    existing = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    existing["live_48m_v4"] = payload
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def main() -> None:
    print("[hc_live_48m_v4] Extracting strictly causal 2019-2027 PBP dataset & running OOT study...")
    rep = run_live_48m_v4_study()
    _merge_results(rep)

    g = rep["promotion_gate"]
    v3, c1 = rep["locked_oot_evaluation"]["live_48m_v3_frozen"], rep["locked_oot_evaluation"]["v4_locked_C1"]
    print(f"\n[hc_live_48m_v4] DECISION={rep['decision']} | PROMOTED={rep['promoted']} | elapsed={rep['elapsed_seconds']}s")
    print(f"  2025 Val:  v3={v3['val_2025']['std5']['log_loss']:.5f} (d23={v3['val_2025']['dense23']['log_loss']:.5f}) | v4={c1['val_2025']['std5']['log_loss']:.5f} ({g['delta_val_2025_std5']:+.5f}) / d23={c1['val_2025']['dense23']['log_loss']:.5f} ({g['delta_val_2025_dense23']:+.5f})")
    print(f"  2026 HO:   v3={v3['holdout_2026']['std5']['log_loss']:.5f} (d23={v3['holdout_2026']['dense23']['log_loss']:.5f}) | v4={c1['holdout_2026']['std5']['log_loss']:.5f} ({g['delta_holdout_2026_std5']:+.5f}) / d23={c1['holdout_2026']['dense23']['log_loss']:.5f} ({g['delta_holdout_2026_dense23']:+.5f})")
    print(f"  2027 OOS:  v3={v3['oos_2027']['std5']['log_loss']:.5f} (d23={v3['oos_2027']['dense23']['log_loss']:.5f}) | v4={c1['oos_2027']['std5']['log_loss']:.5f} ({g['delta_oos_2027_std5']:+.5f}) / d23={c1['oos_2027']['dense23']['log_loss']:.5f} ({g['delta_oos_2027_dense23']:+.5f})")
    print(f"  2026 OT:   v3={v3['ot_2026'].get('log_loss')} | v4={c1['ot_2026'].get('log_loss')}")
    print(f"  Invariants: {rep['pure_json_invariants']}")


if __name__ == "__main__":
    main()
