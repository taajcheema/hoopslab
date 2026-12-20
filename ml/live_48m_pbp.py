"""Training & vectorized PBP extraction for HoopsLab Live 48m PowOU v2 (`nba_live_48m_v2`).

Imported lazily ONLY during offline training/evaluation so `ml/live_48m.py` stays
100% pure stdlib + Pydantic at runtime inference time (zero numpy/scipy/sklearn/pickle).

Implements `hc-live-48m`'s Tier-2 Full Pure-JSON Sub-Brownian Power-Law OU (`PowOU`)
Champion (11 pure-JSON params: `sig_pre`, `alpha`, `gamma`, `k_sc`, `p_sc`, `w_se`,
`w_poss`, `w_qbrk`, `w_ft`, `w_pf`, `w_po`) trained on 2019-2025 dense 2-min PBP
with honest `2019-2024 -> 2025 Val`, `2019-2025 -> 2026 Holdout` (std5 + dense23 + OT),
and unseen `2027` PBP OOS benchmarks vs frozen `live_48m_v1.json` and Brownian.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import ndtr

from api.shared.contracts import (
    CalibrationBlock,
    LinearBlock,
    LiveCalculateRequest,
    ModelArtifact,
)
from ml.live_48m import (
    DEFAULT_LIVE_V1_ARTIFACT_PATH,
    LIVE_48M_V2_PARAMS,
    OT_SECONDS,
    QUARTER_SECONDS,
    RAW_DATA_DIR,
    REGULATION_SECONDS,
    calculate_live_win_prob,
    compute_live_sha256,
    foul_trouble_threshold,
    load_live_artifact,
)

STD_NAMES: Tuple[str, ...] = ("end_q1", "halftime", "end_q3", "q4_6m", "q4_2m")
STD_SET = frozenset(STD_NAMES)
CHAMP_FEATS: Tuple[str, ...] = ("sc_tau_elap", "poss_live", "poss_qbrk", "excft_sqt", "pf_tot_tau")


def _norm_cdf_vec(z: np.ndarray) -> np.ndarray:
    return ndtr(np.clip(np.asarray(z, dtype=np.float64), -36.0, 36.0))


def _norm_pdf_vec(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=np.float64), -36.0, 36.0)
    return np.exp(-0.5 * zc * zc) / math.sqrt(2.0 * math.pi)


def build_dense_specs(include_ot: bool = True) -> List[Tuple[str, int, float, float]]:
    """23-checkpoint 2-minute regulation grid (exact superset of STD_NAMES) + optional OT."""
    std_by_gs = {2160.0: "end_q1", 1440.0: "halftime", 720.0: "end_q3", 360.0: "q4_6m", 120.0: "q4_2m"}
    specs: List[Tuple[str, int, float, float]] = []
    for p in range(1, 5):
        qsecs = (600.0, 480.0, 360.0, 240.0, 120.0, 0.0) if p < 4 else (600.0, 480.0, 360.0, 240.0, 120.0)
        for qs in qsecs:
            gs = float(4 - p) * QUARTER_SECONDS + qs
            specs.append((std_by_gs.get(gs, f"q{p}_{int(qs)}s"), p, qs, gs))
    if include_ot:
        specs.extend([("ot1_240s", 5, 240.0, 240.0), ("ot1_120s", 5, 120.0, 120.0), ("ot1_60s", 5, 60.0, 60.0)])
    return specs


def _build_pit_game_priors(
    games_df: pd.DataFrame, pbox_df: pd.DataFrame, seasons: Sequence[int]
) -> Tuple[Dict[str, Tuple[float, float, float]], Dict[Tuple[int, str], float]]:
    """Compute strictly PIT per-game `(pace_sum, pre_3p_home, pre_3p_away)` and prior-season player PAR."""
    seasons_set = set(int(s) for s in seasons)
    g = games_df[games_df["season"].isin(seasons_set)].sort_values(["season", "game_date", "game_id"])

    game_priors: Dict[str, Tuple[float, float, float]] = {}
    for _, g_s in g.groupby("season", sort=True):
        fg3m_acc: Dict[str, float] = {}
        fg3a_acc: Dict[str, float] = {}
        poss_acc: Dict[str, float] = {}
        gp_acc: Dict[str, int] = {}

        for _, day_df in g_s.groupby("game_date", sort=True):
            for r in day_df.itertuples(index=False):
                ht, at = str(r.home_team), str(r.away_team)
                h_pace = (poss_acc.get(ht, 0.0) / gp_acc[ht]) if gp_acc.get(ht, 0) > 0 else 99.0
                a_pace = (poss_acc.get(at, 0.0) / gp_acc[at]) if gp_acc.get(at, 0) > 0 else 99.0
                h_3p = (fg3m_acc.get(ht, 0.0) + 300.0 * 0.365) / (fg3a_acc.get(ht, 0.0) + 300.0)
                a_3p = (fg3m_acc.get(at, 0.0) + 300.0 * 0.365) / (fg3a_acc.get(at, 0.0) + 300.0)
                game_priors[str(r.game_id)] = (h_pace + a_pace, h_3p, a_3p)

            for r in day_df.itertuples(index=False):
                ht, at = str(r.home_team), str(r.away_team)
                p_avg = max(60.0, min(160.0, 0.5 * (float(r.home_poss_est) + float(r.away_poss_est))))
                gp_acc[ht] = gp_acc.get(ht, 0) + 1
                gp_acc[at] = gp_acc.get(at, 0) + 1
                poss_acc[ht] = poss_acc.get(ht, 0.0) + p_avg
                poss_acc[at] = poss_acc.get(at, 0.0) + p_avg
                fg3m_acc[ht] = fg3m_acc.get(ht, 0.0) + float(r.home_fg3m)
                fg3a_acc[ht] = fg3a_acc.get(ht, 0.0) + float(r.home_fg3a)
                fg3m_acc[at] = fg3m_acc.get(at, 0.0) + float(r.away_fg3m)
                fg3a_acc[at] = fg3a_acc.get(at, 0.0) + float(r.away_fg3a)

    prior_seasons = set(int(s) - 1 for s in seasons)
    pb = pbox_df[
        pbox_df["season"].isin(prior_seasons)
        & (~pbox_df["did_not_play"].astype(bool))
        & (pbox_df["minutes"] > 0)
    ]
    player_par_lookup: Dict[Tuple[int, str], float] = {}
    for prev_s, grp in pb.groupby("season", sort=True):
        target_s = int(prev_s) + 1
        agg = grp.groupby("player_id", as_index=False).agg(
            gp=("game_id", "nunique"), mins=("minutes", "sum"), pts=("pts", "sum"),
            orb=("orb", "sum"), drb=("drb", "sum"), ast=("ast", "sum"), stl=("stl", "sum"),
            blk=("blk", "sum"), tov=("tov", "sum"), pf=("pf", "sum"),
            fga=("fga", "sum"), fta=("fta", "sum"), fg3m=("fg3m", "sum"), pm=("plus_minus", "sum"),
        )
        mins = np.maximum(agg["mins"].to_numpy(dtype=np.float64), 1.0)
        sc = 36.0 / mins
        raw = (
            0.86 * (agg["pts"] * sc) + 0.72 * (agg["orb"] * sc) + 0.30 * (agg["drb"] * sc)
            + 0.65 * (agg["ast"] * sc) + 1.35 * (agg["stl"] * sc) + 0.90 * (agg["blk"] * sc)
            + 0.30 * (agg["fg3m"] * sc) - 0.72 * (agg["fga"] * sc) - 0.34 * (agg["fta"] * sc)
            - 1.15 * (agg["tov"] * sc) - 0.25 * (agg["pf"] * sc) + 0.14 * (agg["pm"] * sc)
        )
        lmean = float(np.average(raw, weights=mins))
        bpm = np.clip(((raw - lmean) * 0.72) * (mins / (mins + 240.0)) + (-1.5) * (240.0 / (mins + 240.0)), -6.5, 11.5)
        mpg = mins / np.maximum(agg["gp"].to_numpy(dtype=np.float64), 1.0)
        par = np.maximum(0.0, (bpm + 2.0) * (mpg / 48.0))
        for pid, pv in zip(agg["player_id"].astype(str), par):
            player_par_lookup[(target_s, pid)] = float(pv)

    return game_priors, player_par_lookup


def extract_pbp_dense(
    seasons: Sequence[int] = tuple(range(2019, 2028)),
    include_ot: bool = True,
    raw_dir: Path = RAW_DATA_DIR,
) -> pd.DataFrame:
    """Extract strictly causal vectorized PBP snapshots across dense 2-min grid (+ optional OT)."""
    games_df = pd.read_parquet(raw_dir / "canonical_games.parquet")
    pbox_df = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    game_priors, v1_par = _build_pit_game_priors(games_df, pbox_df, seasons)

    cg_sub = games_df[games_df["season"].isin(set(int(s) for s in seasons))].copy()
    cg_sub["gid_int"] = cg_sub["game_id"].astype(np.int64)
    win_map = dict(zip(cg_sub["gid_int"], cg_sub["home_win"].astype(int)))

    base_cols = [
        "game_id", "season_type", "period", "start_quarter_seconds_remaining", "home_score", "away_score",
        "home_team_id", "away_team_id", "team_id", "home_team_spread", "game_spread_available",
        "is_field_goal", "is_made_shot", "score_value", "shot_distance", "text", "type_text",
        "is_free_throw", "ft_number", "ft_attempts", "is_rebound", "is_offensive_rebound", "is_turnover",
        "is_foul", "foul_class", "is_offensive_foul", "is_technical", "foul_player_id", "offense_team_id", "in_penalty",
    ]
    specs = build_dense_specs(include_ot=include_ot)
    frames: List[pd.DataFrame] = []

    for season in seasons:
        pbp_path = raw_dir / str(season) / f"play_by_play_{season}.parquet"
        if not pbp_path.is_file():
            continue
        avail = set(pq.ParquetFile(pbp_path).schema_arrow.names)
        df = pd.read_parquet(pbp_path, columns=[c for c in base_cols + ["points_attempted"] if c in avail])
        df = df[df["game_id"].isin(win_map) & df["game_spread_available"].fillna(False).astype(bool) & df["home_team_spread"].notna()]
        if df.empty:
            continue

        order = np.argsort(df["game_id"].to_numpy(dtype=np.int64), kind="mergesort")
        df = df.iloc[order].reset_index(drop=True)
        gids = df["game_id"].to_numpy(dtype=np.int64)
        per = df["period"].to_numpy(dtype=np.int32)
        qsec = np.clip(df["start_quarter_seconds_remaining"].fillna(0.0).to_numpy(dtype=np.float64), 0.0, 720.0)

        tid = df["team_id"].fillna(-1).to_numpy(dtype=np.float64)
        htid = df["home_team_id"].fillna(-2).to_numpy(dtype=np.float64)
        atid = df["away_team_id"].fillna(-3).to_numpy(dtype=np.float64)
        is_h, is_a = (tid == htid), (tid == atid)
        sgn_t = np.where(is_h, 1, np.where(is_a, -1, 0))

        is_fg = df["is_field_goal"].fillna(False).to_numpy(dtype=bool)
        is_made = df["is_made_shot"].fillna(False).to_numpy(dtype=bool)
        sv = df["score_value"].fillna(0).to_numpy(dtype=np.float64)
        if "points_attempted" in df.columns:
            is_3 = is_fg & (df["points_attempted"].fillna(0).to_numpy(dtype=np.float64) == 3.0)
        else:
            txt3 = df["text"].fillna("").str.contains("three point|3-pt|3pt", case=False).to_numpy() | df["type_text"].fillna("").str.contains("Three Point|3pt", case=False).to_numpy()
            is_3 = is_fg & ((is_made & (sv == 3.0)) | ((~(is_made & (sv == 2.0))) & (txt3 | (df["shot_distance"].fillna(-1).to_numpy(float) >= 23.0))))
        is_ft = df["is_free_throw"].fillna(False).to_numpy(dtype=bool)
        is_ftm = is_ft & (sv >= 1.0)
        is_reb = df["is_rebound"].fillna(False).to_numpy(dtype=bool)
        is_orb = df["is_offensive_rebound"].fillna(False).to_numpy(dtype=bool)
        is_tov = df["is_turnover"].fillna(False).to_numpy(dtype=bool)
        is_foul = df["is_foul"].fillna(False).to_numpy(dtype=bool)
        is_tech = df["is_technical"].fillna(False).to_numpy(dtype=bool)

        # Strictly causal post-event ball possession (0 when missed shot is in air)
        ft_num = df["ft_number"].fillna(0).to_numpy(dtype=np.float64)
        ft_att = df["ft_attempts"].fillna(0).to_numpy(dtype=np.float64)
        post_poss = np.zeros(len(df), dtype=np.int8)
        post_poss = np.where(is_fg & is_made, -sgn_t, post_poss)
        post_poss = np.where(is_reb, sgn_t, post_poss)
        post_poss = np.where(is_tov, -sgn_t, post_poss)
        post_poss = np.where(is_ft & (ft_num < ft_att) & (ft_att > 0), sgn_t, post_poss)
        post_poss = np.where(is_ft & is_ftm & (ft_num == ft_att) & (ft_att > 0), -sgn_t, post_poss)
        post_poss = np.where(is_foul & (~is_tech), -sgn_t, post_poss)
        post_poss = np.where((is_fg & (~is_made)) | (is_ft & (~is_ftm) & (ft_num == ft_att) & (ft_att > 0)), 99, post_poss)

        gp_change = np.r_[True, (gids[1:] != gids[:-1]) | (per[1:] != per[:-1])]
        idx_all = np.arange(len(df), dtype=np.int32)
        last_idx = np.maximum.accumulate(np.where((post_poss != 0) | gp_change, idx_all, 0))
        poss_ff = np.where((post_poss[last_idx] == 99) | ((post_poss[last_idx] == 0) & gp_change[last_idx]), 0, post_poss[last_idx])

        off = df["offense_team_id"].fillna(-1).to_numpy(dtype=np.float64)
        sgn_off = np.where(off == htid, 1, np.where(off == atid, -1, 0))
        g_starts = np.where(np.r_[True, gids[1:] != gids[:-1]])[0]
        u_gids = gids[g_starts]
        first_off_i = np.minimum.reduceat(np.where((per == 1) & (sgn_off != 0), idx_all, len(df)), g_starts)
        tip_winner = np.where(first_off_i < len(df), sgn_off[np.minimum(first_off_i, len(df) - 1)], 0)

        cs = np.cumsum(np.column_stack([
            is_3 & is_h, is_3 & is_made & is_h, is_3 & is_a, is_3 & is_made & is_a,
            is_ft & is_h, is_ftm & is_h, is_ft & is_a, is_ftm & is_a,
            is_orb & is_h, is_orb & is_a, is_tov & is_h, is_tov & is_a, is_foul & is_h, is_foul & is_a,
        ]).astype(np.int32), axis=0)
        qpf_cs = np.cumsum(np.column_stack([is_foul & is_h, is_foul & is_a]).astype(np.int32), axis=0)

        h_sc, a_sc = df["home_score"].to_numpy(float), df["away_score"].to_numpy(float)
        spreads = df["home_team_spread"].to_numpy(float)[g_starts]
        stypes = df["season_type"].to_numpy(np.int32)[g_starts]
        hw_arr = np.array([win_map[g] for g in u_gids], dtype=np.int8)
        priors_list = [game_priors.get(str(g), (198.0, 0.365, 0.365)) for g in u_gids]
        pace_arr = np.array([x[0] for x in priors_list], dtype=float)
        p3h_arr = np.array([x[1] for x in priors_list], dtype=float)
        p3a_arr = np.array([x[2] for x in priors_list], dtype=float)

        fmask = is_foul & df["foul_player_id"].notna() & (is_h | is_a)
        gid_to_i = {g: i for i, g in enumerate(u_gids)}
        fpid = df["foul_player_id"].to_numpy()[fmask].astype(np.int64)
        kdf = pd.DataFrame({
            "gi": np.array([gid_to_i[g] for g in gids[fmask]], dtype=np.int32),
            "ih": is_h[fmask], "pid": fpid, "per": per[fmask], "qsec": qsec[fmask],
            "pv1": np.array([v1_par.get((int(season), str(pid)), 1.4) for pid in fpid], dtype=float),
        })
        kdf["pf_cum"] = kdf.groupby(["gi", "ih", "pid"], sort=False).cumcount() + 1
        t_rows = {tk: kdf[kdf["pf_cum"] == tk] for tk in (2, 3, 4, 5)}

        n_g = len(u_gids)
        for cp_name, cp_p, cp_qs, cp_gs in specs:
            cond = (per <= cp_p) if (cp_p <= 4 and cp_qs <= 0.0) else ((per < cp_p) | ((per == cp_p) & (qsec >= cp_qs)))
            last_i = np.maximum.reduceat(np.where(cond, idx_all, -1), g_starts)
            ok = (last_i >= 0) if cp_p <= 4 else ((np.maximum.reduceat(np.where(per >= cp_p, 1, 0), g_starts) > 0) & (last_i >= 0))
            if not ok.any():
                continue
            li, gs0 = last_i[ok], g_starts[ok]
            tot = cs[li] - np.where(gs0[:, None] > 0, cs[np.maximum(gs0 - 1, 0)], 0)
            if cp_qs > 0.0:
                q_cond = (per == cp_p) & (qsec >= cp_qs)
                qf = np.minimum.reduceat(np.where(q_cond, idx_all, len(df)), g_starts)[ok]
                ql = np.maximum.reduceat(np.where(q_cond, idx_all, -1), g_starts)[ok]
                qd = np.zeros((len(li), 2), dtype=np.int32)
                hq = ql >= 0
                if hq.any():
                    qd[hq] = qpf_cs[ql[hq]] - np.where(qf[hq, None] > 0, qpf_cs[np.maximum(qf[hq] - 1, 0)], 0)
                h_bon_v1, a_bon_v1 = (qd[:, 1] >= 5).astype(float), (qd[:, 0] >= 5).astype(float)
                poss_live, poss_qbrk = poss_ff[li].astype(float), np.zeros(len(li), dtype=float)
            else:
                h_bon_v1 = a_bon_v1 = np.zeros(len(li), dtype=float)
                poss_live = np.zeros(len(li), dtype=float)
                poss_qbrk = (-tip_winner[ok] if cp_p in (1, 2) else tip_winner[ok]).astype(float)

            tr_t = t_rows[foul_trouble_threshold(cp_p)]
            tp, tq = tr_t["per"].to_numpy(), tr_t["qsec"].to_numpy()
            fc = (tp <= cp_p) if cp_qs <= 0.0 else ((tp < cp_p) | ((tp == cp_p) & (tq >= cp_qs)))
            fgi_c, fih_c, fpv_c = tr_t["gi"].to_numpy()[fc], tr_t["ih"].to_numpy()[fc], tr_t["pv1"].to_numpy()[fc]
            h_fpar = np.bincount(fgi_c[fih_c], weights=fpv_c[fih_c], minlength=n_g)[ok]
            a_fpar = np.bincount(fgi_c[~fih_c], weights=fpv_c[~fih_c], minlength=n_g)[ok]

            frames.append(pd.DataFrame({
                "season": int(season), "game_id": u_gids[ok], "checkpoint": cp_name, "is_std": cp_name in STD_SET,
                "is_ot": cp_p >= 5, "period": cp_p, "secs_in_period": cp_qs, "seconds_remaining": cp_gs,
                "score_diff_home": h_sc[li] - a_sc[li], "pregame_spread_home": spreads[ok],
                "season_type": stypes[ok], "home_win": hw_arr[ok], "pace_sum": pace_arr[ok],
                "pre_3p_home": p3h_arr[ok], "pre_3p_away": p3a_arr[ok],
                "h_3pa": tot[:, 0], "h_3pm": tot[:, 1], "a_3pa": tot[:, 2], "a_3pm": tot[:, 3],
                "h_fta": tot[:, 4], "h_ftm": tot[:, 5], "a_fta": tot[:, 6], "a_ftm": tot[:, 7],
                "h_orb": tot[:, 8], "a_orb": tot[:, 9], "h_tov": tot[:, 10], "a_tov": tot[:, 11],
                "h_pf": tot[:, 12], "a_pf": tot[:, 13],
                "home_in_bonus": h_bon_v1, "away_in_bonus": a_bon_v1,
                "poss_live": poss_live, "poss_qbrk": poss_qbrk,
                "home_foul_trouble_par": h_fpar, "away_foul_trouble_par": a_fpar,
            }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _build_live_design_matrix(df: pd.DataFrame, sigma_base: float) -> Tuple[np.ndarray, np.ndarray]:
    """Legacy v1 design matrix (used for honest apples-to-apples frozen `live_48m_v1` evaluation)."""
    tau_eff = np.maximum(df["seconds_remaining"].to_numpy(dtype=np.float64) / REGULATION_SECONDS, 1e-6)
    sqrt_tau, elap = np.sqrt(tau_eff), np.clip(1.0 - tau_eff, 0.0, 1.0)
    pace_factor = np.sqrt(np.maximum(140.0, df["pace_sum"].to_numpy(dtype=np.float64)) / 198.0)
    sigma_rem = sigma_base * pace_factor * sqrt_tau
    score_diff, spread = df["score_diff_home"].to_numpy(float), df["pregame_spread_home"].to_numpy(float)
    brownian_mean = score_diff + spread * tau_eff

    h_3pa, h_3pm = df["h_3pa"].to_numpy(float), df["h_3pm"].to_numpy(float)
    a_3pa, a_3pm = df["a_3pa"].to_numpy(float), df["a_3pm"].to_numpy(float)
    h_pre3, a_pre3 = df["pre_3p_home"].to_numpy(float), df["pre_3p_away"].to_numpy(float)
    exc_3p = np.clip(np.where(h_3pa > 0, 3.0 * (h_3pm - h_3pa * h_pre3), 0.0) - np.where(a_3pa > 0, 3.0 * (a_3pm - a_3pa * a_pre3), 0.0), -24.0, 24.0)
    orb_d = np.clip(df["h_orb"].to_numpy(float) - df["a_orb"].to_numpy(float), -12.0, 12.0)
    tov_d = np.clip(df["h_tov"].to_numpy(float) - df["a_tov"].to_numpy(float), -12.0, 12.0)
    fta_d = np.clip(df["h_fta"].to_numpy(float) - df["a_fta"].to_numpy(float), -18.0, 18.0)
    bon_d = df["home_in_bonus"].to_numpy(float) - df["away_in_bonus"].to_numpy(float)
    foul_d = np.clip(df["home_foul_trouble_par"].to_numpy(float) - df["away_foul_trouble_par"].to_numpy(float), -12.0, 12.0)

    X = np.column_stack([
        brownian_mean / sigma_rem, (score_diff * elap) / sigma_rem, (spread * tau_eff * elap) / sigma_rem,
        (exc_3p * sqrt_tau) / sigma_rem, (orb_d * tau_eff) / sigma_rem, (tov_d * tau_eff) / sigma_rem,
        (fta_d * tau_eff) / sigma_rem, (bon_d * np.minimum(1.0, df["secs_in_period"].to_numpy(float) / 360.0)) / sigma_rem,
        (foul_d * sqrt_tau) / sigma_rem,
    ])
    return X, sigma_rem


def _live_binary_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    yv = np.asarray(y, dtype=np.float64)
    pv = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n = int(len(yv))
    if n == 0:
        return {"n_checkpoints": 0, "accuracy_pct": 0.0, "log_loss": 0.0, "brier": 0.0, "ece": 0.0}
    bins = np.linspace(0.0, 1.0, 11)
    ece = sum(
        (float(m.sum()) / n) * abs(float(pv[m].mean()) - float(yv[m].mean()))
        for i in range(10)
        for m in [(pv >= bins[i]) & (pv < bins[i + 1] if i < 9 else pv <= 1.0)]
        if m.any()
    )
    return {
        "n_checkpoints": n,
        "accuracy_pct": round(float(np.mean((pv >= 0.5) == (yv >= 0.5)) * 100.0), 2),
        "log_loss": round(float(-np.mean(yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv))), 5),
        "brier": round(float(np.mean((pv - yv) ** 2)), 5),
        "ece": round(float(ece), 5),
    }


def _pow_feature_dict(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    tau = np.maximum(df["seconds_remaining"].to_numpy(float) / REGULATION_SECONDS, 1e-6)
    elap, sqrt_t = np.clip(1.0 - tau, 0.0, 1.0), np.sqrt(tau)
    sc = df["score_diff_home"].to_numpy(float)
    return {
        "sc_tau_elap": sc * tau * elap,
        "poss_live": df["poss_live"].to_numpy(float),
        "poss_qbrk": df["poss_qbrk"].to_numpy(float),
        "excft_sqt": np.clip((df["h_ftm"] - df["h_fta"] * 0.78) - (df["a_ftm"] - df["a_fta"] * 0.78), -16.0, 16.0).to_numpy(float) * sqrt_t,
        "pf_tot_tau": np.clip((df["h_pf"] - df["a_pf"]).to_numpy(float), -15.0, 15.0) * tau,
    }


def fit_pow_ou(
    df: pd.DataFrame,
    feat_names: Sequence[str] = CHAMP_FEATS,
    fit_playoffs: bool = True,
    l2: float = 5.0,
) -> Dict[str, float]:
    """Fit pure-JSON PowOU probit model via exact analytic gradients (L-BFGS-B)."""
    tau = np.maximum(df["seconds_remaining"].to_numpy(float) / REGULATION_SECONDS, 1e-6)
    elap, log_tau = np.clip(1.0 - tau, 0.0, 1.0), np.log(tau)
    sc, sp = df["score_diff_home"].to_numpy(float), df["pregame_spread_home"].to_numpy(float)
    pf = np.sqrt(np.maximum(140.0, df["pace_sum"].to_numpy(float)) / 198.0)
    po, y = (df["season_type"].to_numpy() == 3).astype(float), df["home_win"].to_numpy(float)
    fdict, nf = _pow_feature_dict(df), len(feat_names)
    X = np.column_stack([fdict[k] for k in feat_names]) if nf > 0 else np.zeros((len(y), 0))
    inv_n = 1.0 / max(1.0, float(len(y)))
    sw = np.full(len(y), inv_n, dtype=np.float64)

    p0 = [12.25, 0.375, 0.785, 0.665, 0.645, 0.0] + [0.0] * nf
    bnds = [
        (9.0, 17.0), (0.25, 0.75), (0.45, 1.25), (0.0, 2.5), (0.25, 2.0),
        (-0.2, 0.3) if fit_playoffs else (0.0, 0.0),
    ] + [(-2.0, 2.0)] * nf

    def obj_grad(th: np.ndarray) -> Tuple[float, np.ndarray]:
        sig_pre, alpha, gamma, k_sc, p_sc, w_po = th[:6]
        wf = th[6:]
        tp_sc, tg = tau ** p_sc, tau ** gamma
        ek = np.exp(-k_sc * tp_sc)
        mean = sc * ek + sp * tg + (X @ wf if nf > 0 else 0.0)
        s_core = sig_pre * (tau ** alpha)
        po_adj = 1.0 + w_po * po * elap
        sig = pf * po_adj * s_core
        z = mean / sig
        zc = np.clip(z, -36.0, 36.0)
        pr = np.clip(ndtr(zc), 1e-12, 1.0 - 1e-12)
        nll = -float(np.sum(sw * (y * np.log(pr) + (1.0 - y) * np.log(1.0 - pr))))
        reg = 0.5 * (l2 * inv_n) * ((w_po ** 2 if fit_playoffs else 0.0) + float(np.sum(wf ** 2)))
        dL_dz = sw * ((pr - y) / np.maximum(pr * (1.0 - pr), 1e-12)) * (np.exp(-0.5 * zc * zc) / math.sqrt(2.0 * math.pi))
        dL_dm, dL_ds = dL_dz / sig, -dL_dz * (z / sig)

        g = np.zeros(len(th), dtype=np.float64)
        g[0] = float(np.dot(dL_ds, pf * po_adj * (tau ** alpha)))
        g[1] = float(np.dot(dL_ds, sig * log_tau))
        g[2] = float(np.dot(dL_dm, sp * tg * log_tau))
        g[3] = float(np.dot(dL_dm, -sc * ek * tp_sc))
        g[4] = float(np.dot(dL_dm, -sc * ek * k_sc * tp_sc * log_tau))
        g[5] = (float(np.dot(dL_ds, pf * s_core * po * elap)) + (l2 * inv_n) * w_po) if fit_playoffs else 0.0
        if nf > 0:
            g[6:] = X.T @ dL_dm + (l2 * inv_n) * wf
        return nll + reg, g

    res = minimize(obj_grad, p0, jac=True, method="L-BFGS-B", bounds=bnds, options={"maxiter": 600, "ftol": 1e-12, "gtol": 1e-8})
    th = res.x
    w_map = {k: float(v) for k, v in zip(feat_names, th[6:])}
    return {
        "sig_pre": round(float(th[0]), 6),
        "alpha": round(float(th[1]), 6),
        "gamma": round(float(th[2]), 6),
        "k_sc": round(float(th[3]), 6),
        "p_sc": round(float(th[4]), 6),
        "w_se": round(float(w_map.get("sc_tau_elap", 0.0)), 6),
        "w_poss": round(float(w_map.get("poss_live", 0.0)), 6),
        "w_qbrk": round(float(w_map.get("poss_qbrk", 0.0)), 6),
        "w_ft": round(float(w_map.get("excft_sqt", 0.0)), 6),
        "w_pf": round(float(w_map.get("pf_tot_tau", 0.0)), 6),
        "w_po": round(float(th[5]), 6),
    }


def predict_pow_ou(params: Dict[str, float], df: pd.DataFrame, tier1_only: bool = False) -> np.ndarray:
    tau = np.maximum(df["seconds_remaining"].to_numpy(float) / REGULATION_SECONDS, 1e-6)
    elap = np.clip(1.0 - tau, 0.0, 1.0)
    pf = np.sqrt(np.maximum(140.0, df["pace_sum"].to_numpy(float)) / 198.0)
    po = np.zeros(len(df), dtype=float) if tier1_only else (df["season_type"].to_numpy() == 3).astype(float)
    fd = _pow_feature_dict(df)
    mean = (
        df["score_diff_home"].to_numpy(float) * np.exp(-params["k_sc"] * (tau ** params["p_sc"]))
        + df["pregame_spread_home"].to_numpy(float) * (tau ** params["gamma"])
        + params["w_se"] * fd["sc_tau_elap"]
    )
    if not tier1_only:
        mean = (
            mean
            + params["w_poss"] * fd["poss_live"]
            + params["w_qbrk"] * fd["poss_qbrk"]
            + params["w_ft"] * fd["excft_sqt"]
            + params["w_pf"] * fd["pf_tot_tau"]
        )
    sig = pf * (1.0 + params["w_po"] * po * elap) * params["sig_pre"] * (tau ** params["alpha"])
    return _norm_cdf_vec(mean / sig)


def _brownian_probs(df: pd.DataFrame, sigma: float) -> np.ndarray:
    tau = np.maximum(df["seconds_remaining"].to_numpy(float) / REGULATION_SECONDS, 1e-6)
    pf = np.sqrt(np.maximum(140.0, df["pace_sum"].to_numpy(float)) / 198.0)
    return _norm_cdf_vec((df["score_diff_home"].to_numpy(float) + df["pregame_spread_home"].to_numpy(float) * tau) / (sigma * pf * np.sqrt(tau)))


def _eval_split_summary(
    df: pd.DataFrame,
    p: np.ndarray,
    ref_ll_brown: Optional[float] = None,
    ref_ll_v1: Optional[float] = None,
) -> Dict[str, Any]:
    y, m_std = df["home_win"].to_numpy(float), df["is_std"].to_numpy(bool)
    std_m, dense_m = _live_binary_metrics(y[m_std], p[m_std]), _live_binary_metrics(y, p)
    std_m["n_games"] = dense_m["n_games"] = int(df["game_id"].nunique())
    by_cp = {n: _live_binary_metrics(y[df["checkpoint"].to_numpy() == n], p[df["checkpoint"].to_numpy() == n]) for n in STD_NAMES}
    std_m["q4_6m_lock_accuracy_pct"] = by_cp["q4_6m"]["accuracy_pct"]
    if ref_ll_brown is not None:
        std_m["delta_ll_vs_bench"] = round(std_m["log_loss"] - ref_ll_brown, 5)
    if ref_ll_v1 is not None:
        std_m["delta_ll_vs_v1"] = round(std_m["log_loss"] - ref_ll_v1, 5)
    by_st: Dict[str, Any] = {}
    for st, lbl in ((2, "regseason"), (3, "playoffs")):
        sm = m_std & (df["season_type"].to_numpy() == st)
        if sm.any():
            by_st[lbl] = {**_live_binary_metrics(y[sm], p[sm]), "n_games": int(df.loc[sm, "game_id"].nunique())}
    return {"std5": std_m, "dense23": dense_m, "by_checkpoint": by_cp, "by_season_type_std5": by_st}


def train_and_evaluate_live_48m_v2(
    cp_df: pd.DataFrame,
    train_seasons: Sequence[int] = (2019, 2020, 2021, 2022, 2023, 2024),
    val_seasons: Sequence[int] = (2025,),
    holdout_seasons: Sequence[int] = (2026,),
    oos_seasons: Sequence[int] = (2027,),
) -> Tuple[ModelArtifact, Dict[str, Any]]:
    """Train Tier-2 Full Pure-JSON PowOU v2 on 2019-2025 dense PBP & evaluate 2025/2026/2027."""
    df_reg = cp_df[~cp_df["is_ot"]].reset_index(drop=True)
    tr_d = df_reg[df_reg["season"].isin(set(train_seasons))]
    va_d = df_reg[df_reg["season"].isin(set(val_seasons))].reset_index(drop=True)
    trva_d = df_reg[df_reg["season"].isin(set(train_seasons) | set(val_seasons))]
    ho_d = df_reg[df_reg["season"].isin(set(holdout_seasons))].reset_index(drop=True)
    ho_ot = cp_df[cp_df["season"].isin(set(holdout_seasons)) & cp_df["is_ot"]].reset_index(drop=True)
    y27_d = df_reg[df_reg["season"].isin(set(oos_seasons))].reset_index(drop=True)

    # 1. Strictly OOT 2019-2024 -> 2025 Val model
    params_1924 = fit_pow_ou(tr_d, feat_names=CHAMP_FEATS, fit_playoffs=True, l2=5.0)
    # 2. Final promoted 2019-2025 -> 2026 Holdout + 2027 OOS Champion (11 pure-JSON params)
    params_1925 = fit_pow_ou(trva_d, feat_names=CHAMP_FEATS, fit_playoffs=True, l2=5.0)

    v1_art = load_live_artifact(DEFAULT_LIVE_V1_ARTIFACT_PATH)
    v1_coef = np.array(v1_art.linear.coef, dtype=float) if v1_art is not None else None
    v1_sigma = float(v1_art.sigma_margin) if v1_art is not None else 14.8

    def _eval_df(df_e: pd.DataFrame, params_use: Dict[str, float]) -> Dict[str, Any]:
        p_br = _brownian_probs(df_e, 12.2)
        p_br148 = _brownian_probs(df_e, 14.8)
        m_std = df_e["is_std"].to_numpy(bool)
        y_std = df_e.loc[m_std, "home_win"].to_numpy(float)
        ll_br = _live_binary_metrics(y_std, p_br[m_std])["log_loss"]

        p_v1 = _norm_cdf_vec(_build_live_design_matrix(df_e, v1_sigma)[0] @ v1_coef) if v1_coef is not None else p_br148
        ll_v1 = _live_binary_metrics(y_std, p_v1[m_std])["log_loss"]

        p_v2 = predict_pow_ou(params_use, df_e, tier1_only=False)
        p_t1 = predict_pow_ou(params_use, df_e, tier1_only=True)
        return {
            "live_48m_v2": _eval_split_summary(df_e, p_v2, ref_ll_brown=ll_br, ref_ll_v1=ll_v1),
            "live_48m_v2_tier1_dropin": _eval_split_summary(df_e, p_t1, ref_ll_brown=ll_br, ref_ll_v1=ll_v1),
            "live_48m_v1": _eval_split_summary(df_e, p_v1, ref_ll_brown=ll_br, ref_ll_v1=ll_v1),
            "brownian_baseline": _eval_split_summary(df_e, p_br, ref_ll_brown=ll_br, ref_ll_v1=ll_v1),
            "brownian_tuned_14.8": _eval_split_summary(df_e, p_br148, ref_ll_brown=ll_br, ref_ll_v1=ll_v1),
        }

    ev_val = _eval_df(va_d, params_1924)
    ev_2026 = _eval_df(ho_d, params_1925)
    ev_2027 = _eval_df(y27_d, params_1925) if not y27_d.empty else {}

    ot_2026: Dict[str, Any] = {}
    if not ho_ot.empty:
        y_ot = ho_ot["home_win"].to_numpy(float)
        ot_v2 = _live_binary_metrics(y_ot, predict_pow_ou(params_1925, ho_ot, tier1_only=False))
        ot_br = _live_binary_metrics(y_ot, _brownian_probs(ho_ot, 12.2))
        ot_v1 = _live_binary_metrics(y_ot, _norm_cdf_vec(_build_live_design_matrix(ho_ot, v1_sigma)[0] @ v1_coef)) if v1_coef is not None else ot_br
        ot_v2["n_games"] = int(ho_ot["game_id"].nunique())
        ot_2026 = {"live_48m_v2": ot_v2, "live_48m_v1": ot_v1, "brownian_baseline": ot_br}

    metrics_payload: Dict[str, Dict[str, float]] = {
        "val_2025": {k: float(v) for k, v in ev_val["live_48m_v2"]["std5"].items()},
        "val_2025_dense23": {k: float(v) for k, v in ev_val["live_48m_v2"]["dense23"].items()},
        "holdout_2026": {k: float(v) for k, v in ev_2026["live_48m_v2"]["std5"].items()},
        "holdout_2026_dense23": {k: float(v) for k, v in ev_2026["live_48m_v2"]["dense23"].items()},
        "baseline_2026_brownian": {k: float(v) for k, v in ev_2026["brownian_baseline"]["std5"].items()},
        "baseline_2026_v1": {k: float(v) for k, v in ev_2026["live_48m_v1"]["std5"].items()},
    }
    if ot_2026:
        metrics_payload["holdout_2026_overtime"] = {k: float(v) for k, v in ot_2026["live_48m_v2"].items()}
    if ev_2027:
        metrics_payload["oos_2027"] = {k: float(v) for k, v in ev_2027["live_48m_v2"]["std5"].items()}
        metrics_payload["oos_2027_dense23"] = {k: float(v) for k, v in ev_2027["live_48m_v2"]["dense23"].items()}
        metrics_payload["baseline_2027_brownian"] = {k: float(v) for k, v in ev_2027["brownian_baseline"]["std5"].items()}
        metrics_payload["baseline_2027_v1"] = {k: float(v) for k, v in ev_2027["live_48m_v1"]["std5"].items()}

    artifact = ModelArtifact(
        schema_version=1,
        kind="nba_live_48m_v2",
        version="2.0.0",
        trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=[int(s) for s in train_seasons],
        val_seasons=[int(s) for s in val_seasons],
        holdout_seasons=[int(s) for s in holdout_seasons],
        link="probit",
        sigma_margin=round(float(params_1925["sig_pre"]), 6),
        linear=LinearBlock(
            features=list(LIVE_48M_V2_PARAMS),
            coef=[round(float(params_1925[k]), 6) for k in LIVE_48M_V2_PARAMS],
            mean=[0.0] * len(LIVE_48M_V2_PARAMS),
            std=[1.0] * len(LIVE_48M_V2_PARAMS),
            intercept=0.0,
        ),
        margin_linear=None,
        calibration={
            "home": CalibrationBlock(temp=1.0, intercept=0.0),
            "neutral": CalibrationBlock(temp=1.0, intercept=0.0),
        },
        metrics=metrics_payload,
        metadata={
            "architecture": "pow_ou_v2",
            "fit_seasons": [int(s) for s in list(train_seasons) + list(val_seasons)],
            "training_grid": "dense_23_2min",
            "params": {k: round(float(params_1925[k]), 6) for k in LIVE_48M_V2_PARAMS},
            "params_val_2019_2024": {k: round(float(params_1924[k]), 6) for k in LIVE_48M_V2_PARAMS},
            "tier1_dropin_fallback_supported": True,
        },
    )
    artifact = artifact.model_copy(update={"sha256": compute_live_sha256(artifact)})

    # Verify exact runtime parity on 100 sample rows of 2026 holdout
    sample_ho = ho_d.iloc[:: max(1, len(ho_d) // 100)].reset_index(drop=True)
    p_vec = predict_pow_ou(params_1925, sample_ho, tier1_only=False)
    max_parity_err = 0.0
    for idx, r in enumerate(sample_ho.itertuples(index=False)):
        req = LiveCalculateRequest(
            pregame_spread_home=float(r.pregame_spread_home),
            score_diff_home=float(r.score_diff_home),
            period=int(r.period),
            seconds_left_in_period=float(r.secs_in_period),
            pace_sum=float(r.pace_sum),
            live_fta_diff=float(r.h_fta - r.a_fta),
            live_ftm_diff=float(r.h_ftm - r.a_ftm),
            live_pf_diff=float(r.h_pf - r.a_pf),
            possession_home=float(r.poss_live),
            next_quarter_poss_home=float(r.poss_qbrk),
            is_playoffs=bool(int(r.season_type) == 3),
        )
        out = calculate_live_win_prob(req, artifact=artifact)
        max_parity_err = max(max_parity_err, abs(out.win_prob_home - float(p_vec[idx])))
    if max_parity_err > 1e-12:
        raise RuntimeError(f"Live 48m v2 pure-JSON parity error: {max_parity_err}")

    eval_report: Dict[str, Any] = {
        "model_kind": artifact.kind,
        "version": artifact.version,
        "link": artifact.link,
        "architecture": "pow_ou_v2",
        "params": {k: round(float(params_1925[k]), 6) for k in LIVE_48M_V2_PARAMS},
        "train_seasons": list(train_seasons),
        "val_seasons": list(val_seasons),
        "fit_seasons_final": list(train_seasons) + list(val_seasons),
        "holdout_seasons": list(holdout_seasons),
        "oos_seasons": list(oos_seasons),
        "n_train_val_dense23": int(len(trva_d)),
        "n_holdout_2026_std5": int(ho_d["is_std"].sum()),
        "n_holdout_2026_dense23": int(len(ho_d)),
        "n_holdout_2026_games": int(ho_d["game_id"].nunique()),
        "n_oos_2027_std5": int(y27_d["is_std"].sum()) if not y27_d.empty else 0,
        "n_oos_2027_dense23": int(len(y27_d)),
        "n_oos_2027_games": int(y27_d["game_id"].nunique()) if not y27_d.empty else 0,
        "pure_json_parity_err": float(max_parity_err),
        "val_2025": ev_val,
        "holdout_2026": ev_2026,
        "holdout_2026_overtime": ot_2026,
        "oos_2027": ev_2027,
    }
    return artifact, eval_report
