"""Phase 4 Hill-Climb Research & Verification: NBA Playoffs & Best-of-7 Series (`nba_playoffs_v2`).

Strictly zero-leakage Point-In-Time (PIT) feature engine, 2019-2025 expanding walk-forward
OOT CV ablation ladder (Hypotheses 1-4 + training window/season-age decay study), historical
Best-of-7 series backtest (2019-2026, 120 series), frozen 2026 holdout evaluation, and pure-JSON
`ModelArtifact` export compatible with `api/shared/inference_service.py` and `ml/series_sim.py`.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from collections import deque
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import CalibrationBlock, LinearBlock, ModelArtifact
from ml.features_pit import _soft_cap_delta as _soft_cap
from ml.inference import eval_linear_block
from ml.playoff_features import (
    _update_nba_elo as _update_elo,
    build_pit_dataset as build_v1_pit_dataset,
    haversine_miles,
    load_arenas_geo,
)
from ml.playoff_model import (
    PLAYOFF_MODEL_FEATURES,
    _apply_link_vec as link_cdf,
    _fit_single_fold as fit_v1_single_fold,
    _link_pdf_vec as link_pdf,
    binary_metrics,
    load_playoff_artifact,
    score_dataframe as score_v1_dataframe,
    score_playoff_features,
)
from ml.series_sim import _logit, _sigmoid, exact_series_dp

RAW_DIR = REPO_ROOT / "data" / "raw"
V1_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "playoffs_v1.json"
RESULTS_PATH = Path(__file__).resolve().parent / "hc_playoffs_series_results.json"

CV_SEASONS: Tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024, 2025)
ALL_EVAL_SEASONS: Tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026)

TOP5_MINS = (40.0, 38.0, 36.0, 33.0, 31.0)
TOP7_MINS = (40.0, 38.0, 36.0, 33.0, 31.0, 24.0, 20.0)
TOP8_MINS = (40.0, 38.0, 36.0, 33.0, 31.0, 24.0, 20.0, 18.0)
V1_TOP8_MINS = (40.0, 38.5, 36.5, 34.0, 31.0, 24.5, 20.0, 15.5)

NEUTRAL_ZERO_FEATURES = frozenset({"is_home", "is_home_playin", "hca", "travel_miles", "tz_delta", "altitude_shock"})
UNIT_SCALE_FEATURES = frozenset({
    "is_home", "is_home_playin", "altitude_shock", "prev_winner_home", "prev_blowout_15", "elim_diff", "down_02_diff",
})

# Locked winning specs (selected strictly on 2019-2025 OOT CV; zero 2026 peeking)
WINNING_RS_FEATURES: Tuple[str, ...] = (
    "luck_inridge_net_diff", "active_par_po_diff", "injury_adj_po_pts",
    "last10_net_diff", "win_pct_diff", "rest_diff", "altitude_shock", "pace_diff",
)
WINNING_DYN_DELTAS: Tuple[str, ...] = (
    "top2_par_diff", "best_par_diff", "pace_diff", "prev_winner_home", "prior_round_games_g12_diff",
)
WINNING_STATIC_DELTAS: Tuple[str, ...] = ("top2_par_diff", "best_par_diff", "pace_diff")
CANONICAL_ONLY_RS: Tuple[str, ...] = (
    "adj_net_diff", "active_par_po_diff", "injury_adj_po_pts",
    "last10_net_diff", "win_pct_diff", "rest_diff", "altitude_shock", "pace_diff",
)

_GH_X, _GH_W = np.polynomial.hermite.hermgauss(9)
_GH_Z, _GH_PROB = _GH_X * math.sqrt(2.0), _GH_W / math.sqrt(math.pi)


# ---------------------------------------------------------------------------
# 1. Strictly Zero-Leakage PIT Feature Engine (2015-2026)
# ---------------------------------------------------------------------------

def precompute_travel(geo: Dict[str, Dict[str, Any]]) -> Dict[Tuple[str, str], Tuple[float, float, float]]:
    return {
        (ht, at): (
            round(haversine_miles(float(h["lat"]), float(h["lon"]), float(a["lat"]), float(a["lon"])), 1),
            abs(float(h["tz_offset"]) - float(a["tz_offset"])),
            round(max(0.0, (float(h["elev_ft"]) - float(a["elev_ft"])) / 5280.0), 4) if float(h["elev_ft"]) >= 4000.0 and float(a["elev_ft"]) < 3000.0 else 0.0,
        )
        for ht, h in geo.items() for at, a in geo.items()
    }


def _weighted_bpm_sum(players: List[Dict[str, float]], target_mins: Tuple[float, ...], blend: float = 0.55) -> float:
    sub = players[: len(target_mins)]
    if not sub:
        return 0.0
    raw_m = [blend * target_mins[k] + (1.0 - blend) * min(41.0, max(12.0, r["mpg"])) for k, r in enumerate(sub)]
    scale = 240.0 / (sum(raw_m) or 240.0)
    return float(sum(r["bpm"] * (m * scale) / 48.0 for r, m in zip(sub, raw_m)))


def _team_player_metrics(
    tid: str, season: int, is_po_day: bool, pace: float, tseq: int, t_po_g: int,
    adj_net: float, roster_pids: set, pstate: Dict[str, Dict[str, Any]], lg_raw36: float,
) -> Dict[str, float]:
    rows: List[Dict[str, float]] = []
    for pid in roster_pids:
        ps = pstate[pid]
        if ps["team"] != tid or ps["last_season"] != season or ps["s_gp"] <= 0:
            continue
        if ps["eff_min"] > 1e-6:
            raw36 = (36.0 * ps["eff_box"] / ps["eff_min"]) + 0.14 * (36.0 * ps["eff_pm"] / ps["eff_min"]) * (ps["eff_min"] / (ps["eff_min"] + 720.0))
            sh = ps["eff_min"] / (ps["eff_min"] + 240.0)
            bpm = max(-6.5, min(11.5, ((raw36 - lg_raw36) * 0.72) * sh - 1.5 * (1.0 - sh)))
        else:
            bpm = -1.5
        w_pr = max(0.0, 4.0 - float(ps["s_gp"])) * 0.5
        mpg = (ps["s_min"] + w_pr * ps["prior_mpg"]) / (ps["s_gp"] + w_pr) if (ps["prior_gp"] >= 10 and ps["prior_mpg"] > 0 and w_pr > 0) else (ps["s_min"] / ps["s_gp"])
        full_par, missed = max(0.0, bpm + 2.0) * (pace / 100.0) * (mpg / 48.0), max(0, tseq - ps["last_tseq"])
        p_abs = 0.0 if missed <= 0 else (0.45 if missed == 1 else (0.72 if missed == 2 else (0.88 if missed <= 6 else (0.92 if missed <= 28 else 0.95))))
        if is_po_day and t_po_g == 0:
            p_abs_po = 0.05 if missed <= 2 else (0.30 if missed == 3 else (0.75 if missed <= 6 else (0.92 if missed <= 28 else 0.95)))
        elif is_po_day and t_po_g >= 1:
            po_m = max(0, t_po_g - max(0, ps["last_po_seq"]))
            p_abs_po = 0.0 if missed == 0 else (0.70 if (po_m >= 1 and missed == 1) else (0.90 if po_m >= 2 else p_abs))
        else:
            p_abs_po = p_abs
        rec_w = (1.0 if missed <= 12 else max(0.25, 1.0 - 0.05 * (missed - 12))) if (1 <= missed <= 28 and ps["s_gp"] >= 3 and mpg >= 10.0) else 0.0
        rows.append({"full_par": full_par, "act_par": full_par * (1.0 - p_abs), "miss_par": full_par * p_abs * rec_w,
                     "act_par_po": full_par * (1.0 - p_abs_po), "miss_par_po": full_par * p_abs_po * rec_w,
                     "bpm": bpm, "mpg": mpg, "avail_w": 1.0 - p_abs_po, "gp": float(ps["s_gp"]), "po_min_prev": float(ps["career_po_min_prev"])})
    rows.sort(key=lambda r: (r["full_par"], r["mpg"]), reverse=True)
    top15 = rows[:15]
    elig = sorted([r for r in top15 if r["gp"] >= 3.0 and r["avail_w"] > 0.15], key=lambda r: (r["act_par_po"], r["mpg"]), reverse=True)
    top5, top7, top8 = _weighted_bpm_sum(elig, TOP5_MINS), _weighted_bpm_sum(elig, TOP7_MINS), _weighted_bpm_sum(elig, TOP8_MINS)
    m12 = [r["mpg"] * r["avail_w"] for r in elig[:12]]
    reg_rot = float(sum(r["bpm"] * (m / (sum(m12) or 1.0)) * 5.0 for r, m in zip(elig[:12], m12)))
    t7, w7 = elig[:7], [TOP7_MINS[k] for k in range(min(7, len(elig)))]
    return {
        "active_par": float(sum(r["act_par"] for r in top15)), "missing_par": float(sum(r["miss_par"] for r in top15)),
        "active_par_po": float(sum(r["act_par_po"] for r in top15)), "missing_par_po": float(sum(r["miss_par_po"] for r in top15)),
        "playoff_top8_net": 0.65 * adj_net + 0.35 * (_weighted_bpm_sum(elig, V1_TOP8_MINS) * 2.2),
        "top5_bpm": top5, "top7_bpm": top7, "top8_bpm": top8, "top7_tighten": top7 - reg_rot,
        "best_par": elig[0]["act_par_po"] if elig else 0.0, "top2_par": float(sum(r["act_par_po"] for r in elig[:2])),
        "top3_par": float(sum(r["act_par_po"] for r in elig[:3])),
        "po_exp_top7": float(sum(math.log1p(r["po_min_prev"]) * w for r, w in zip(t7, w7)) / (sum(w7) or 1.0)) if t7 else 0.0,
    }


def _team_ff_snapshot(f: Dict[str, float], lg_3p: float) -> Tuple[float, float, Dict[str, float]]:
    p100, fga, ofga = max(1.0, f["poss"] / 100.0), max(1.0, f["fga"]), max(1.0, f["opp_fga"])
    return (
        3.0 * (f["fg3m"] - f["fg3a"] * lg_3p) / p100 if f["fg3a"] >= 50 else 0.0,
        3.0 * (f["opp_fg3m"] - f["opp_fg3a"] * lg_3p) / p100 if f["opp_fg3a"] >= 50 else 0.0,
        {"efg": (f["fgm"] + 0.5 * f["fg3m"]) / fga if f["fga"] >= 50 else 0.53, "oefg": (f["opp_fgm"] + 0.5 * f["opp_fg3m"]) / ofga if f["opp_fga"] >= 50 else 0.53,
         "tov": f["tov"] / max(1.0, f["poss"]) if f["poss"] >= 100 else 0.135, "otov": f["opp_tov"] / max(1.0, f["poss"]) if f["poss"] >= 100 else 0.135,
         "orb": f["orb"] / max(1.0, f["orb"] + f["opp_drb"]) if (f["orb"] + f["opp_drb"]) >= 50 else 0.24, "oorb": f["opp_orb"] / max(1.0, f["opp_orb"] + f["drb"]) if (f["opp_orb"] + f["drb"]) >= 50 else 0.24,
         "ftr": f["fta"] / fga if f["fga"] >= 50 else 0.24, "oftr": f["opp_fta"] / ofga if f["opp_fga"] >= 50 else 0.24},
    )


def build_playoff_pit_dataset(
    games_df: pd.DataFrame, pbox_df: pd.DataFrame, geo: Optional[Dict[str, Dict[str, Any]]] = None,
    seasons: Sequence[int] = tuple(range(2015, 2027)), ridge_alpha: float = 14.0,
    decay_half_life: float = 160.0, prior_carry: float = 0.65, emit_regseason_min_gp: int = 20,
) -> pd.DataFrame:
    """Strictly PIT chronological feature builder (`game_date < d` enforced structurally)."""
    geo = geo or load_arenas_geo()
    travel_map, teams = precompute_travel(geo), sorted(geo.keys())
    n_teams, idx_map = len(teams), {t: i for i, t in enumerate(teams)}
    dim, s_set = 2 * n_teams + 1, set(int(s) for s in seasons)

    g_all = games_df[games_df["season"].isin(s_set)].sort_values(["season", "game_date", "game_id"]).reset_index(drop=True)
    pb_all = pbox_df[
        pbox_df["season"].isin(s_set) & (~pbox_df["did_not_play"].astype(bool)) & (pbox_df["minutes"] > 0)
    ].sort_values(["season", "game_date", "game_id"]).reset_index(drop=True).copy()
    pb_all["box_total"] = (
        0.86 * pb_all["pts"] + 0.72 * pb_all["orb"] + 0.30 * pb_all["drb"] + 0.65 * pb_all["ast"]
        + 1.35 * pb_all["stl"] + 0.90 * pb_all["blk"] + 0.30 * pb_all["fg3m"]
        - 0.72 * pb_all["fga"] - 0.34 * pb_all["fta"] - 1.15 * pb_all["tov"] - 0.25 * pb_all["pf"]
    ).astype(np.float64)

    elo, prior_win_pct, prior_eff = {t: 1500.0 for t in teams}, {t: 0.5 for t in teams}, np.zeros(dim)
    prior_eff[-1] = 2.6
    prev_lg_ortg, prev_lg_pace, lg_raw_wsum, lg_min_wsum = 112.0, 99.5, 0.0, 0.0
    pstate: Dict[str, Dict[str, Any]] = {}
    team_rosters: Dict[str, set] = {t: set() for t in teams}
    reg_eff = np.eye(dim) * ridge_alpha; reg_eff[-1, -1] = 1.0
    ff_base = ("fgm", "fga", "fg3m", "fg3a", "fta", "orb", "drb", "tov")
    ff_keys = ff_base + tuple("opp_" + k for k in ff_base) + ("poss",)
    records: List[Dict[str, Any]] = []

    for season in sorted(s_set):
        for t in teams:
            elo[t] = 0.75 * elo[t] + 0.25 * 1500.0
        lg_raw_wsum *= 0.25; lg_min_wsum *= 0.25
        for ps in pstate.values():
            if ps["last_season"] == season - 1 and ps["s_gp"] > 0:
                ps["prior_mpg"], ps["prior_gp"], ps["prior_team"] = ps["s_min"] / ps["s_gp"], ps["s_gp"], ps["team"]
            elif ps["last_season"] < season - 1:
                ps["prior_gp"] = int(ps["prior_gp"] * 0.5)
            ps["career_po_min_prev"] += ps["cur_po_min"]; ps["cur_po_min"] = 0.0
            if ps["eff_min"] > 0.0:
                dm = min(ps["eff_min"] * 0.45, 1100.0); sc = dm / ps["eff_min"]
                ps["eff_min"], ps["eff_box"], ps["eff_pm"] = dm, ps["eff_box"] * sc, ps["eff_pm"] * sc
            ps["s_gp"], ps["s_min"], ps["last_tseq"], ps["last_po_seq"] = 0, 0.0, -1, -1

        g_s = g_all[g_all["season"] == season]
        if g_s.empty:
            continue
        pb_by_date = {str(d): grp for d, grp in pb_all[pb_all["season"] == season].groupby("game_date", sort=False)}
        A_eff, b_eff, A_luck, b_luck, A_rs, b_rs = np.zeros((dim, dim)), np.zeros(dim), np.zeros((dim, dim)), np.zeros(dim), np.zeros((dim, dim)), np.zeros(dim)
        lg_ortg_wsum = lg_poss_wsum = lg_3pm = lg_3pa = 0.0
        last_date_obj: Optional[date] = None
        t_gp, t_po_gp, t_wins, t_seq, t_pr_games, t_cur_games = ({t: 0 for t in teams} for _ in range(6))
        t_poss, t_nets10 = {t: 0.0 for t in teams}, {t: deque(maxlen=10) for t in teams}
        t_last_date, t_last_venue, t_cur_pair = ({t: None for t in teams} for _ in range(3))
        t_ff = {t: {k: 0.0 for k in ff_keys} for t in teams}
        series_wins: Dict[Tuple[str, str], Dict[str, int]] = {}
        series_prev: Dict[Tuple[str, str], Dict[str, Any]] = {}

        def _solve(A: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            beta = np.linalg.solve(A + reg_eff, b + reg_eff @ prior_eff)
            return beta[:n_teams] - float(np.mean(beta[:n_teams])), beta[n_teams : 2 * n_teams] - float(np.mean(beta[n_teams : 2 * n_teams]))

        for gdate_str, day_games in g_s.groupby("game_date", sort=True):
            gdate_str, gdate_obj = str(gdate_str), date.fromisoformat(str(gdate_str))
            if last_date_obj is not None and (dt := max(0, (gdate_obj - last_date_obj).days)) > 0:
                lam = 0.5 ** (dt / decay_half_life)
                A_eff *= lam; b_eff *= lam; A_luck *= lam; b_luck *= lam; lg_ortg_wsum *= lam; lg_poss_wsum *= lam
            last_date_obj = gdate_obj

            is_po_day = bool((day_games["season_type"] == 3).any())
            if is_po_day or any(t_gp[str(r.home_team)] >= emit_regseason_min_gp and t_gp[str(r.away_team)] >= emit_regseason_min_gp for r in day_games.itertuples(index=False)):
                off_e, def_e = _solve(A_eff, b_eff); off_lk, def_lk = _solve(A_luck, b_luck); off_rs, def_rs = _solve(A_rs, b_rs)
                lg_ortg = (lg_ortg_wsum / lg_poss_wsum) if lg_poss_wsum >= 200.0 else prev_lg_ortg
                lg_3p = (lg_3pm / lg_3pa) if lg_3pa >= 500.0 else 0.358
                t_adj_d = {t: lg_ortg + float(def_e[i]) for i, t in enumerate(teams)}
                t_adj_n = {t: float(off_e[i] - def_e[i]) for i, t in enumerate(teams)}
                t_luck_n = {t: float(off_lk[i] - def_lk[i]) for i, t in enumerate(teams)}
                t_rs_n = {t: float(off_rs[i] - def_rs[i]) for i, t in enumerate(teams)}
                t_pace = {t: (t_poss[t] / t_gp[t]) if t_gp[t] > 0 else prev_lg_pace for t in teams}
                t_l10 = {t: float(np.mean(t_nets10[t])) if t_nets10[t] else t_adj_n[t] for t in teams}
                t_wpct = {t: (t_wins[t] + 4.0 * prior_win_pct[t]) / (t_gp[t] + 4.0) for t in teams}
                ff_snap = {t: _team_ff_snapshot(t_ff[t], lg_3p) for t in teams}
                playing = {str(r.home_team) for r in day_games.itertuples(index=False)} | {str(r.away_team) for r in day_games.itertuples(index=False)}
                lg_raw36 = (lg_raw_wsum / lg_min_wsum) if lg_min_wsum >= 500.0 else 13.5
                pm = {tid: _team_player_metrics(tid, season, is_po_day, t_pace[tid], t_seq[tid], t_po_gp[tid], t_adj_n[tid], team_rosters[tid], pstate, lg_raw36) for tid in playing}

                for r in day_games.itertuples(index=False):
                    ht, at, st, is_pi, is_n = str(r.home_team), str(r.away_team), int(r.season_type), bool(r.is_playin), bool(r.is_neutral)
                    if st == 2 and (t_gp[ht] < emit_regseason_min_gp or t_gp[at] < emit_regseason_min_gp):
                        continue
                    h_rest = max(0, min(7, (gdate_obj - t_last_date[ht]).days - 1)) if t_last_date[ht] else 2
                    a_rest = max(0, min(7, (gdate_obj - t_last_date[at]).days - 1)) if t_last_date[at] else 2
                    dist, tz, alt = (0.0, 0.0, 0.0) if is_n else travel_map[(ht, t_last_venue[at] or at)]
                    if st == 3 and not is_pi:
                        pair = (ht, at) if ht < at else (at, ht)
                        h_pr = t_pr_games[ht] + (t_cur_games[ht] if (t_cur_pair[ht] is not None and t_cur_pair[ht] != pair) else 0)
                        a_pr = t_pr_games[at] + (t_cur_games[at] if (t_cur_pair[at] is not None and t_cur_pair[at] != pair) else 0)
                        sw = series_wins.get(pair)
                        s_hw, s_aw = (int(sw.get(ht, 0)), int(sw.get(at, 0))) if sw else (0, 0)
                        gnum, sp = s_hw + s_aw + 1, series_prev.get(pair)
                        prev_m_h = float(sp["margin"].get(ht, 0.0)) if sp else 0.0
                        prev_w_h = (1.0 if sp["winner"] == ht else (-1.0 if sp["winner"] == at else 0.0)) if sp else 0.0
                        elim_d = (1.0 if s_aw == 3 else 0.0) - (1.0 if s_hw == 3 else 0.0)
                        down_02 = (1.0 if (s_hw == 0 and s_aw == 2) else 0.0) - (1.0 if (s_aw == 0 and s_hw == 2) else 0.0)
                        pr_diff, pr_g12 = float(h_pr - a_pr), (float(h_pr - a_pr) if gnum <= 2 else 0.0)
                    else:
                        s_hw = s_aw = gnum = 0; prev_m_h = prev_w_h = elim_d = down_02 = pr_diff = pr_g12 = 0.0

                    hm, am, (ho_ex, hopp_ex, hff), (ao_ex, aopp_ex, aff), is_h = pm[ht], pm[at], ff_snap[ht], ff_snap[at], (0.0 if is_n else 1.0)
                    records.append({
                        "game_id": str(r.game_id), "season": int(season), "game_date": gdate_str, "season_type": st, "is_playin": is_pi, "is_neutral": is_n,
                        "home_team": ht, "away_team": at, "home_win": int(r.home_win), "margin_home": float(r.margin_home),
                        "adj_net_diff": t_adj_n[ht] - t_adj_n[at], "adj_drtg_diff": t_adj_d[ht] - t_adj_d[at],
                        "rs_only_net_diff": t_rs_n[ht] - t_rs_n[at], "luck_inridge_net_diff": t_luck_n[ht] - t_luck_n[at],
                        "luck_adj_net_diff": (t_adj_n[ht] - 0.25 * ho_ex + 0.75 * hopp_ex) - (t_adj_n[at] - 0.25 * ao_ex + 0.75 * aopp_ex),
                        "pace_diff": t_pace[ht] - t_pace[at], "last10_net_diff": t_l10[ht] - t_l10[at], "win_pct_diff": t_wpct[ht] - t_wpct[at], "elo_diff": float(elo[ht] - elo[at]),
                        "net_efg_diff": (hff["efg"] - hff["oefg"]) - (aff["efg"] - aff["oefg"]), "net_tov_diff": (hff["otov"] - hff["tov"]) - (aff["otov"] - aff["tov"]),
                        "net_orb_diff": (hff["orb"] - hff["oorb"]) - (aff["orb"] - aff["oorb"]), "net_ftr_diff": (hff["ftr"] - hff["oftr"]) - (aff["ftr"] - aff["oftr"]),
                        "playoff_top8_net_diff": hm["playoff_top8_net"] - am["playoff_top8_net"],
                        "active_par_diff": hm["active_par"] - am["active_par"], "injury_adj_pts": 0.85 * (am["missing_par"] - hm["missing_par"]),
                        "active_par_po_diff": hm["active_par_po"] - am["active_par_po"], "injury_adj_po_pts": 0.85 * (am["missing_par_po"] - hm["missing_par_po"]),
                        "top5_bpm_diff": hm["top5_bpm"] - am["top5_bpm"], "top7_bpm_diff": hm["top7_bpm"] - am["top7_bpm"],
                        "top8_bpm_diff": hm["top8_bpm"] - am["top8_bpm"], "top7_tighten_diff": hm["top7_tighten"] - am["top7_tighten"],
                        "best_par_diff": hm["best_par"] - am["best_par"], "top2_par_diff": hm["top2_par"] - am["top2_par"],
                        "top3_par_diff": hm["top3_par"] - am["top3_par"], "po_exp_top7_diff": hm["po_exp_top7"] - am["po_exp_top7"],
                        "is_home": is_h, "is_home_playin": is_h * (1.0 if is_pi else 0.0), "rest_diff": float(max(-3, min(3, h_rest - a_rest))),
                        "travel_miles": dist, "tz_delta": tz, "altitude_shock": alt, "series_lead_diff": float(s_hw - s_aw), "series_game_num": float(gnum),
                        "prev_winner_home": prev_w_h, "prev_margin_home": max(-25.0, min(25.0, prev_m_h)),
                        "prev_blowout_15": 1.0 if prev_m_h >= 15.0 else (-1.0 if prev_m_h <= -15.0 else 0.0),
                        "elim_diff": elim_d, "down_02_diff": down_02, "prior_round_games_diff": pr_diff, "prior_round_games_g12_diff": pr_g12,
                    })

            lg_3p_cur = (lg_3pm / lg_3pa) if lg_3pa >= 500.0 else 0.358
            for r in day_games.itertuples(index=False):
                ht, at = str(r.home_team), str(r.away_team)
                hi, ai, st, is_pi, is_n = idx_map[ht], idx_map[at], int(r.season_type), bool(r.is_playin), bool(r.is_neutral)
                hs, as_, p_avg = float(r.home_score), float(r.away_score), max(60.0, min(160.0, 0.5 * (float(r.home_poss_est) + float(r.away_poss_est))))
                lg_o = (lg_ortg_wsum / lg_poss_wsum) if lg_poss_wsum >= 200.0 else prev_lg_ortg
                h_o, a_o = 100.0 * hs / p_avg, 100.0 * as_ / p_avg
                raw_m = h_o - a_o; sh_m = 0.5 * (raw_m - _soft_cap(raw_m, 28.0)); h_oc, a_oc = h_o - sh_m, a_o + sh_m
                h_olk = h_oc - 0.60 * (3.0 * (float(r.home_fg3m) - float(r.home_fg3a) * lg_3p_cur) * (100.0 / p_avg))
                a_olk = a_oc - 0.60 * (3.0 * (float(r.away_fg3m) - float(r.away_fg3a) * lg_3p_cur) * (100.0 / p_avg))
                hca_s, wt, x1, x2 = (0.0 if is_n else 1.0), (p_avg / 100.0), np.zeros(dim), np.zeros(dim)
                x1[hi], x1[n_teams + ai], x1[-1] = 1.0, 1.0, 0.5 * hca_s
                x2[ai], x2[n_teams + hi], x2[-1] = 1.0, 1.0, -0.5 * hca_s
                xx = wt * (np.outer(x1, x1) + np.outer(x2, x2))
                A_eff += xx; b_eff += wt * ((h_oc - lg_o) * x1 + (a_oc - lg_o) * x2)
                A_luck += xx; b_luck += wt * ((h_olk - lg_o) * x1 + (a_olk - lg_o) * x2)
                if st == 2:
                    A_rs += xx; b_rs += wt * ((h_oc - lg_o) * x1 + (a_oc - lg_o) * x2)
                lg_ortg_wsum += hs + as_; lg_poss_wsum += 2.0 * wt
                lg_3pm += float(r.home_fg3m) + float(r.away_fg3m); lg_3pa += float(r.home_fg3a) + float(r.away_fg3a)
                t_gp[ht] += 1; t_gp[at] += 1; t_seq[ht] += 1; t_seq[at] += 1
                if st == 3:
                    t_po_gp[ht] += 1; t_po_gp[at] += 1
                t_wins[ht if int(r.home_win) == 1 else at] += 1; t_poss[ht] += p_avg; t_poss[at] += p_avg
                t_nets10[ht].append(raw_m); t_nets10[at].append(-raw_m); t_last_date[ht] = t_last_date[at] = gdate_obj
                if not is_n:
                    t_last_venue[ht] = t_last_venue[at] = ht
                for side, pfx, opfx in ((t_ff[ht], "home_", "away_"), (t_ff[at], "away_", "home_")):
                    for k in ff_base:
                        side[k] += float(getattr(r, pfx + k)); side["opp_" + k] += float(getattr(r, opfx + k))
                    side["poss"] += p_avg
                elo[ht], elo[at] = _update_elo(elo[ht], elo[at], float(r.margin_home), is_n)
                if st == 3 and not is_pi:
                    pair = (ht, at) if ht < at else (at, ht)
                    for t in (ht, at):
                        if t_cur_pair[t] is not None and t_cur_pair[t] != pair:
                            t_pr_games[t] += t_cur_games[t]; t_cur_games[t] = 0
                        t_cur_pair[t] = pair; t_cur_games[t] += 1
                    sw, win = series_wins.setdefault(pair, {ht: 0, at: 0}), (ht if int(r.home_win) == 1 else at)
                    sw[win] = sw.get(win, 0) + 1
                    series_prev[pair] = {"winner": win, "margin": {ht: float(r.margin_home), at: -float(r.margin_home)}}

            if (day_pb := pb_by_date.get(gdate_str)) is not None and not day_pb.empty:
                for pr in day_pb.itertuples(index=False):
                    pid, tid = str(pr.player_id), str(pr.team_id)
                    if tid not in team_rosters:
                        continue
                    mins, b_tot, pm_v = float(pr.minutes), float(pr.box_total), float(pr.plus_minus)
                    ps = pstate.get(pid)
                    if ps is None:
                        ps = pstate.setdefault(pid, {"eff_min": 0.0, "eff_box": 0.0, "eff_pm": 0.0, "prior_mpg": 0.0, "prior_gp": 0, "prior_team": "", "s_gp": 0, "s_min": 0.0, "last_tseq": -1, "last_po_seq": -1, "team": tid, "last_season": season, "career_po_min_prev": 0.0, "cur_po_min": 0.0})
                    else:
                        if ps["team"] != tid:
                            team_rosters.get(ps["team"], set()).discard(pid); ps["team"] = tid
                        ps["eff_min"] *= 0.992; ps["eff_box"] *= 0.992; ps["eff_pm"] *= 0.992
                    team_rosters[tid].add(pid); ps["eff_min"] += mins; ps["eff_box"] += b_tot; ps["eff_pm"] += pm_v
                    ps["s_gp"] += 1; ps["s_min"] += mins; ps["last_tseq"] = t_seq[tid]; ps["last_season"] = season
                    if int(pr.season_type) == 3:
                        ps["cur_po_min"] += mins; ps["last_po_seq"] = t_po_gp[tid]
                    lg_raw_wsum = lg_raw_wsum * 0.9995 + (b_tot + 0.14 * pm_v) * (36.0 / max(1.0, mins)) * mins
                    lg_min_wsum = lg_min_wsum * 0.9995 + mins

        off_end, def_end = _solve(A_eff, b_eff)
        prior_eff = np.zeros(dim); prior_eff[:n_teams], prior_eff[n_teams : 2 * n_teams], prior_eff[-1] = prior_carry * off_end, prior_carry * def_end, 2.6
        if lg_poss_wsum >= 200.0:
            prev_lg_ortg = lg_ortg_wsum / lg_poss_wsum
        for t in teams:
            prior_win_pct[t] = 0.45 * (t_wins[t] / max(1, t_gp[t])) + 0.55 * 0.5

    return pd.DataFrame(records)


def verify_zero_leakage(games_df: pd.DataFrame, pbox_df: pd.DataFrame) -> float:
    po25 = games_df[(games_df["season"] == 2025) & (games_df["season_type"] == 3)].sort_values("game_date")
    cut_date = str(po25.iloc[len(po25) // 2]["game_date"])
    g_mut, pb_mut = games_df.copy(), pbox_df.copy()
    g_mut.loc[g_mut["game_date"] >= cut_date, ["home_score", "margin_home"]] += 35
    pb_mut.loc[pb_mut["game_date"] >= cut_date, "pts"] += 20
    a, b = build_playoff_pit_dataset(games_df, pbox_df, seasons=(2024, 2025)), build_playoff_pit_dataset(g_mut, pb_mut, seasons=(2024, 2025))
    ea, eb = a[a["game_date"] < cut_date].reset_index(drop=True), b[b["game_date"] < cut_date].reset_index(drop=True)
    cols = [c for c in ea.columns if ea[c].dtype.kind in "fiu" and c not in ("home_win", "margin_home")]
    max_diff = float(np.max(np.abs(ea[cols].to_numpy(dtype=float) - eb[cols].to_numpy(dtype=float))))
    assert max_diff == 0.0, f"Zero-leakage check FAILED: {max_diff}"
    return max_diff


# ---------------------------------------------------------------------------
# 2. Bayesian Transfer Model, Pure-JSON Export & Antisymmetry Verification
# ---------------------------------------------------------------------------

def _std_scale(df_tr: pd.DataFrame, cols: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    X = df_tr[list(cols)].to_numpy(dtype=np.float64)
    stds = np.std(X, axis=0)
    for j, c in enumerate(cols):
        if c in UNIT_SCALE_FEATURES or stds[j] < 1e-6:
            stds[j] = 1.0
    return X / stds[None, :], stds


def fit_glm(
    X: np.ndarray, y: np.ndarray, link: str = "logit", l2_vec: Optional[np.ndarray] = None,
    prior: Optional[np.ndarray] = None, sample_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    n, d = X.shape
    w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    w = w / max(1e-9, float(np.mean(w)))
    l2 = np.zeros(d) if l2_vec is None else np.asarray(l2_vec, dtype=float)
    pr = np.zeros(d) if prior is None else np.asarray(prior, dtype=float)
    inv_n = 1.0 / max(1.0, float(n))

    def obj(coef: np.ndarray) -> Tuple[float, np.ndarray]:
        z = X @ coef
        p = np.clip(link_cdf(z, link), 1e-12, 1.0 - 1e-12)
        nll = -float(np.mean(w * (y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))
        diff = coef - pr
        pen = 0.5 * inv_n * float(np.sum(l2 * diff * diff))
        dz = (w * (p - y) * inv_n) if link == "logit" else (w * ((p - y) / np.maximum(p * (1.0 - p), 1e-12)) * link_pdf(z, link) * inv_n)
        return nll + pen, (X.T @ dz) + inv_n * (l2 * diff)

    return np.asarray(minimize(obj, pr.copy(), method="L-BFGS-B", jac=True, options={"maxiter": 400, "ftol": 1e-12}).x, dtype=float)


def fit_bayesian_transfer_model(
    tr_df: pd.DataFrame, target_season: int,
    rs_feats: Sequence[str] = WINNING_RS_FEATURES, delta_feats: Sequence[str] = WINNING_DYN_DELTAS, *,
    link: str = "logit", window_mode: str = "exp_decay", decay: float = 0.85,
    rs_l2: float = 60.0, alpha_l2: float = 250.0, hca_l2: float = 250.0, delta_l2: float = 80.0,
    fixed_alpha_hca: bool = False,
) -> Dict[str, Any]:
    """2-stage Bayesian Transfer algebraically collapsed into a single pure-JSON linear vector."""
    tr_use = tr_df[tr_df["season"] >= (target_season - (4 if window_mode == "last_4_seasons" else 3))] if window_mode in ("last_4_seasons", "last_3_seasons") else tr_df
    rs, po = tr_use[tr_use["season_type"] == 2], tr_use[tr_use["season_type"] == 3]
    rs_cols = tuple(rs_feats) + ("is_home",)
    X_rs, stds_rs = _std_scale(rs, rs_cols)
    X_po_rs = po[list(rs_cols)].to_numpy(dtype=float) / stds_rs[None, :]

    w_rs = np.power(decay, (target_season - 1) - rs["season"].to_numpy(dtype=float)) if (window_mode == "exp_decay" and decay < 1.0) else None
    w_po = np.power(decay, (target_season - 1) - po["season"].to_numpy(dtype=float)) if (window_mode == "exp_decay" and decay < 1.0) else None

    l2_rs = np.full(len(rs_cols), rs_l2); l2_rs[-1] = 1.0
    c_rs = fit_glm(X_rs, rs["home_win"].to_numpy(dtype=float), link, l2_rs, sample_weight=w_rs)
    z_rs_po, hca_rs = X_po_rs[:, :-1] @ c_rs[:-1], float(c_rs[-1])

    po_parts, stds_d = [z_rs_po[:, None], po["is_home"].to_numpy(dtype=float)[:, None]], np.array([], dtype=float)
    if delta_feats:
        Xd_po, stds_d = _std_scale(po, delta_feats)
        po_parts.append(Xd_po)
    X2 = np.hstack(po_parts)
    prior2 = np.zeros(X2.shape[1]); prior2[0], prior2[1] = 1.0, hca_rs
    l2_2 = np.full(X2.shape[1], delta_l2)
    l2_2[0], l2_2[1] = (1e6 if fixed_alpha_hca else alpha_l2), (1e6 if fixed_alpha_hca else hca_l2)
    c2 = fit_glm(X2, po["home_win"].to_numpy(dtype=float), link, l2_2, prior=prior2, sample_weight=w_po)

    scale_mult, hca_final = 1.0, float(c2[1])
    if window_mode in ("recent_hca_temp_4", "recent_hca_temp_3"):
        k_yr = 4 if window_mode == "recent_hca_temp_4" else 3
        rs_r, po_r = rs[rs["season"] >= (target_season - k_yr)], po[po["season"] >= (target_season - k_yr)]
        z_rr = (rs_r[list(rs_cols)].to_numpy(dtype=float) / stds_rs[None, :])[:, :-1] @ c_rs[:-1]
        c_hr = fit_glm(np.column_stack([z_rr, rs_r["is_home"].to_numpy(dtype=float)]), rs_r["home_win"].to_numpy(dtype=float), link, np.array([50.0, 2.0]), prior=np.array([1.0, hca_rs]))
        rm = (po["season"] >= (target_season - k_yr)).to_numpy()
        z_pn = X2[rm, 0] * c2[0] + (X2[rm, 2:] @ c2[2:] if X2.shape[1] > 2 else 0.0)
        c_cal = fit_glm(np.column_stack([z_pn, po_r["is_home"].to_numpy(dtype=float)]), po_r["home_win"].to_numpy(dtype=float), link, np.array([80.0, 40.0]), prior=np.array([1.0, float(c_hr[1])]))
        scale_mult, hca_final = float(c_cal[0]), float(c_cal[1])

    slopes: Dict[str, float] = {}
    for f, c, s in zip(rs_feats, c_rs[:-1], stds_rs[:-1]):
        slopes[f] = slopes.get(f, 0.0) + float(scale_mult * c2[0] * c / s)
    slopes["is_home"] = hca_final
    for f, c, s in zip(delta_feats, c2[2:], stds_d):
        slopes[f] = slopes.get(f, 0.0) + float(scale_mult * c / s)

    ordered = list(dict.fromkeys(list(rs_feats) + ["is_home"] + list(delta_feats)))
    _, po_stds = _std_scale(po, ordered)
    linear_coef = [float(slopes[f] * s) for f, s in zip(ordered, po_stds)]

    X_mp, X_mr = po[ordered].to_numpy(dtype=float) / po_stds[None, :], rs[ordered].to_numpy(dtype=float) / po_stds[None, :]
    wm = np.concatenate([np.ones(len(po)), np.full(len(rs), 0.15)])
    Xm_w = np.vstack([X_mp, X_mr]) * np.sqrt(wm)[:, None]
    y_mw = np.concatenate([po["margin_home"].to_numpy(dtype=float), rs["margin_home"].to_numpy(dtype=float)]) * np.sqrt(wm)
    pen_m = np.eye(len(ordered)) * 40.0; pen_m[ordered.index("is_home"), ordered.index("is_home")] = 1.0
    margin_coef = np.linalg.solve(Xm_w.T @ Xm_w + pen_m, Xm_w.T @ y_mw)
    sigma_margin = float(np.clip(np.std(po["margin_home"].to_numpy(dtype=float) - X_mp @ margin_coef), 11.0, 15.0))

    g2_m = ((po["series_game_num"] >= 2.0) & (po["prev_winner_home"] != 0.0)).to_numpy()
    zb = sum((w * po[f].to_numpy(dtype=float) for f, w in slopes.items() if f != "prev_winner_home"), np.zeros(len(po)))[g2_m]
    pw_v, yb = po.loc[g2_m, "prev_winner_home"].to_numpy(dtype=float), po.loc[g2_m, "home_win"].to_numpy(dtype=float)
    wb = (w_po[g2_m] if w_po is not None else np.ones(len(yb))); wb = wb / max(1e-9, float(np.mean(wb)))
    zz_res = minimize_scalar(
        lambda sh: -float(np.mean(wb * (yb * np.log(np.clip(link_cdf(zb - sh * pw_v, link), 1e-12, 1-1e-12)) + (1 - yb) * np.log(np.clip(1 - link_cdf(zb - sh * pw_v, link), 1e-12, 1-1e-12))))) + 0.004 * (sh - 0.08) ** 2,
        bounds=(0.03, 0.18), method="bounded",
    )
    return {
        "link": link, "features": ordered, "coef": linear_coef, "std": [float(s) for s in po_stds],
        "margin_coef": [float(c) for c in margin_coef], "sigma_margin": round(sigma_margin, 3),
        "slopes": slopes, "alpha_prior": round(float(c2[0] * scale_mult), 4),
        "hca_logit": round(hca_final, 4), "zigzag_logit_shift": round(float(zz_res.x), 4),
    }


def score_model_df(model: Dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    z, neut = np.zeros(len(df), dtype=float), df["is_neutral"].to_numpy(dtype=bool)
    for f, c, s in zip(model["features"], model["coef"], model["std"]):
        v = df[f].to_numpy(dtype=float)
        z += (c / s) * (np.where(neut, 0.0, v) if f in NEUTRAL_ZERO_FEATURES else v)
    return link_cdf(z, model["link"])


def export_pure_json_artifact(model: Dict[str, Any], train_seasons: List[int], holdout_seasons: List[int], metrics_payload: Dict[str, Any]) -> Tuple[Dict[str, Any], float]:
    n_f, stds_r = len(model["features"]), [round(x, 6) for x in model["std"]]
    compat = ModelArtifact(
        schema_version=1, kind="nba_playoffs_v1", version="2.0.0",
        trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=train_seasons, val_seasons=[], holdout_seasons=holdout_seasons, link=model["link"], sigma_margin=model["sigma_margin"],
        linear=LinearBlock(features=model["features"], coef=[round(x, 6) for x in model["coef"]], mean=[0.0] * n_f, std=stds_r, intercept=0.0),
        margin_linear=LinearBlock(features=model["features"], coef=[round(x, 6) for x in model["margin_coef"]], mean=[0.0] * n_f, std=stds_r, intercept=0.0),
        calibration={"home": CalibrationBlock(temp=1.0, intercept=0.0), "neutral": CalibrationBlock(temp=1.0, intercept=0.0)}, metrics={},
    )
    rng, max_sym = np.random.default_rng(42), 0.0
    for _ in range(100):
        f_ab = {f: float(rng.normal(0.0, s)) for f, s in zip(model["features"], model["std"])}
        f_ba = {f: (0.0 if f in NEUTRAL_ZERO_FEATURES else -v) for f, v in f_ab.items()}
        max_sym = max(max_sym, abs(score_playoff_features(compat, f_ab, neutral=True)[0] + score_playoff_features(compat, f_ba, neutral=True)[0] - 1.0),
                      abs(eval_linear_block(compat.linear, f_ab, neutral=True)[0] + eval_linear_block(compat.linear, f_ba, neutral=True)[0]))
    assert max_sym <= 1e-12, f"Neutral antisymmetry failed: {max_sym}"
    m_out = {k: dict(v) if isinstance(v, dict) else v for k, v in metrics_payload.items()}
    m_out.setdefault("integrity", {})["max_neutral_symmetry_err"] = float(max_sym)
    payload = compat.model_dump()
    payload["kind"], payload["metrics"], payload["sha256"] = "nba_playoffs_v2", m_out, None
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return payload, max_sym


def correlated_series_dp(p_seq: List[float], use_zigzag: bool = True, zigzag_shift: float = 0.10, series_shock_sigma: float = 0.0) -> Tuple[float, Dict[int, float]]:
    if series_shock_sigma <= 1e-9:
        ph, _, _, lp = exact_series_dp(p_seq, 0, 0, use_zigzag=use_zigzag, zigzag_logit_shift=zigzag_shift)
        return ph, {k: lp[f"higher_in_{k}"] + lp[f"lower_in_{k}"] for k in (4, 5, 6, 7)}
    bl, ph_tot, len_tot = [_logit(p) for p in p_seq], 0.0, {4: 0.0, 5: 0.0, 6: 0.0, 7: 0.0}
    for zn, wn in zip(_GH_Z, _GH_PROB):
        ph, _, _, lp = exact_series_dp([_sigmoid(x + float(series_shock_sigma * zn)) for x in bl], 0, 0, use_zigzag=use_zigzag, zigzag_logit_shift=zigzag_shift)
        ph_tot += float(wn) * ph
        for k in (4, 5, 6, 7):
            len_tot[k] += float(wn) * (lp[f"higher_in_{k}"] + lp[f"lower_in_{k}"])
    return ph_tot, len_tot


def extract_historical_series(df: pd.DataFrame, seasons: Sequence[int]) -> List[Dict[str, Any]]:
    bo7 = df[(df["season"].isin(set(seasons))) & (df["season_type"] == 3) & (~df["is_playin"])].sort_values(["season", "game_date", "game_id"])
    out: List[Dict[str, Any]] = []
    for season, grp in bo7.groupby("season"):
        by_pair: Dict[Tuple[str, str], List[Any]] = {}
        for _, row in grp.iterrows():
            pair = (str(row["home_team"]), str(row["away_team"]))
            by_pair.setdefault(pair if pair[0] < pair[1] else (pair[1], pair[0]), []).append(row)
        for games in by_pair.values():
            g1, higher, lower = games[0], str(games[0]["home_team"]), str(games[0]["away_team"])
            hw = sum(1 for gm in games if (str(gm["home_team"]) == higher and int(gm["home_win"]) == 1) or (str(gm["away_team"]) == higher and int(gm["home_win"]) == 0))
            out.append({"season": int(season), "higher": higher, "lower": lower, "is_neutral": bool(g1["is_neutral"]),
                        "g1_row": g1, "higher_won_series": 1 if hw == 4 else 0, "series_length": int(len(games))})
    return out


def score_series_metrics(series_list: List[Dict[str, Any]], preds: List[Tuple[float, Dict[int, float]]]) -> Dict[str, Any]:
    mw = binary_metrics(np.array([s["higher_won_series"] for s in series_list], dtype=float), np.array([pr[0] for pr in preds], dtype=float))
    lnll = [-math.log(max(1e-6, float(lp[s["series_length"]]))) for s, (_, lp) in zip(series_list, preds)]
    lbrier = [sum(((1.0 if k == s["series_length"] else 0.0) - float(lp[k])) ** 2 for k in (4, 5, 6, 7)) for s, (_, lp) in zip(series_list, preds)]
    lmae = [abs(s["series_length"] - sum(k * float(lp[k]) for k in (4, 5, 6, 7))) for s, (_, lp) in zip(series_list, preds)]
    return {
        "n_series": len(series_list), "winner_log_loss": mw["log_loss"], "winner_brier": mw["brier"],
        "winner_accuracy_pct": mw["accuracy_pct"], "length_nll": round(float(np.mean(lnll)), 4),
        "length_brier": round(float(np.mean(lbrier)), 4), "expected_games_mae": round(float(np.mean(lmae)), 3),
    }


def _v2_series_pseq(s_info: Dict[str, Any], slopes: Dict[str, float], travel_map: Dict[Tuple[str, str], Tuple[float, float, float]], use_fatigue: bool = True) -> List[float]:
    g1, higher, lower, neut = s_info["g1_row"], s_info["higher"], s_info["lower"], s_info["is_neutral"]
    alt_h, alt_l = (0.0, 0.0) if neut else (travel_map[(higher, lower)][2], travel_map[(lower, higher)][2])
    z_base = sum(w * float(g1[f]) for f, w in slopes.items() if f not in ("is_home", "altitude_shock", "rest_diff", "prev_winner_home", "prior_round_games_g12_diff"))
    hca, w_alt, w_rest = (0.0 if neut else float(slopes.get("is_home", 0.0))), float(slopes.get("altitude_shock", 0.0)), float(slopes.get("rest_diff", 0.0))
    w_fat = float(slopes.get("prior_round_games_g12_diff", 0.0)) if use_fatigue else 0.0
    return [
        _sigmoid((z_base + hca + w_alt * alt_h if host == "H" else z_base - hca - w_alt * alt_l)
                 + (w_rest * float(g1["rest_diff"]) if g_i == 1 else 0.0)
                 + (w_fat * float(g1["prior_round_games_g12_diff"]) if g_i <= 2 else 0.0))
        for g_i, host in enumerate(("H", "H", "A", "A", "H", "A", "H"), start=1)
    ]


# ---------------------------------------------------------------------------
# 4. Ablation Runner, Frozen Holdout Evaluation & Results Export
# ---------------------------------------------------------------------------

def _eval_baseline(tr: pd.DataFrame, te: pd.DataFrame, stype: int, col: str) -> np.ndarray:
    sub = tr[tr["season_type"] == stype]
    X_tr, stds = _std_scale(sub, (col, "is_home"))
    c = fit_glm(X_tr, sub["home_win"].to_numpy(dtype=float), "logit", np.array([5.0, 2.0]))
    return link_cdf((te[[col, "is_home"]].to_numpy(dtype=float) / stds[None, :]) @ c, "logit")


def _eval_vegas_oot(tr: pd.DataFrame, te: pd.DataFrame) -> np.ndarray:
    po_m = tr[(tr["season_type"] == 3) & (tr["home_team_spread"].notna())]
    if len(po_m) >= 60:
        s_tr, y_tr = po_m["home_team_spread"].to_numpy(dtype=float), po_m["home_win"].to_numpy(dtype=float)
        k = float(minimize_scalar(lambda kv: -float(np.mean(y_tr * np.log(np.clip(expit(s_tr / kv), 1e-12, 1-1e-12)) + (1 - y_tr) * np.log(np.clip(1 - expit(s_tr / kv), 1e-12, 1-1e-12)))), bounds=(5.0, 14.0), method="bounded").x)
    else:
        k = 8.2
    return expit(te["home_team_spread"].to_numpy(dtype=float) / k)


def run_ablation_cv(df_cv: pd.DataFrame, fn: Callable[[pd.DataFrame, pd.DataFrame, int], np.ndarray]) -> Dict[str, Any]:
    ys, ps, by_y = [], [], {}
    for y_s in CV_SEASONS:
        tr, te = df_cv[df_cv["season"] < y_s], df_cv[(df_cv["season"] == y_s) & (df_cv["season_type"] == 3)].reset_index(drop=True)
        p, yt = fn(tr, te, y_s), te["home_win"].to_numpy(dtype=float)
        ys.append(yt); ps.append(p); by_y[str(y_s)] = binary_metrics(yt, p)["log_loss"]
    return {
        "oot_2019_2025": binary_metrics(np.concatenate(ys), np.concatenate(ps)),
        "oot_2021_2025": binary_metrics(np.concatenate(ys[2:]), np.concatenate(ps[2:])),
        "by_season_ll": by_y,
    }


def _calibration_buckets(y: np.ndarray, p: np.ndarray) -> List[Dict[str, Any]]:
    conf, corr = np.maximum(p, 1.0 - p), ((p >= 0.5) == (y >= 0.5)).astype(float)
    out = []
    for lo, hi in ((0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 1.01)):
        m = (conf >= lo) & (conf < hi)
        if int(m.sum()) > 0:
            out.append({"bucket": f"[{lo:.2f},{min(1.0, hi):.2f})", "n": int(m.sum()), "pred_mean": round(float(conf[m].mean()), 4), "actual_acc": round(float(corr[m].mean()), 4)})
    return out


def main() -> None:
    t0 = time.time()
    games_df, pbox_df, mkt_df = pd.read_parquet(RAW_DIR / "canonical_games.parquet"), pd.read_parquet(RAW_DIR / "canonical_player_box.parquet"), pd.read_parquet(RAW_DIR / "historical_market_spreads.parquet")
    geo = load_arenas_geo()
    travel_map = precompute_travel(geo)

    print("[1/5] Building 2015-2026 strictly PIT dataset & zero-leakage mutation check...")
    pit_df = build_playoff_pit_dataset(games_df, pbox_df, geo=geo).merge(mkt_df[["game_id", "home_team_spread"]], on="game_id", how="left")
    leak_diff = verify_zero_leakage(games_df, pbox_df)
    print(f"      Built {pit_df.shape} (playoffs={int((pit_df.season_type==3).sum())}), zero_leakage_max_diff={leak_diff:.2e}")

    v1_pit, v1_frozen = build_v1_pit_dataset(games_df=games_df, pbox_df=pbox_df, geo=geo, seasons=tuple(range(2015, 2027))), load_playoff_artifact(V1_ARTIFACT_PATH)
    v1_folds: Dict[int, Tuple[ModelArtifact, float]] = {}
    for y_s in ALL_EVAL_SEASONS:
        if y_s == 2026 and v1_frozen is not None:
            v1_folds[y_s] = (v1_frozen, float(v1_frozen.metrics.get("integrity", {}).get("zigzag_logit_shift", 0.0931)))
        else:
            art, info = fit_v1_single_fold(v1_pit, train_seasons=list(range(2015, y_s - 1)), val_seasons=[y_s - 1], features=PLAYOFF_MODEL_FEATURES)
            v1_folds[y_s] = (art, float(info["zigzag_logit_shift"]))

    df_cv = pit_df[pit_df["season"] <= 2025].copy()
    rs_clean = ("adj_net_diff", "active_par_po_diff", "injury_adj_po_pts", "last10_net_diff", "win_pct_diff", "rest_diff", "altitude_shock")
    rs_raw = ("adj_net_diff", "active_par_diff", "injury_adj_pts", "last10_net_diff", "win_pct_diff", "rest_diff", "altitude_shock")
    _mk = lambda rs_f, d_f, **kw: (lambda tr, te, y_s: score_model_df(fit_bayesian_transfer_model(tr, y_s, rs_f, d_f, **kw), te))

    print("[2/5] Running 2019-2025 OOT CV ablation ladder (Hypotheses 1-4)...")
    ablation_specs: List[Tuple[str, str, Callable]] = [
        ("baseline", "B1_Elo_PO", lambda tr, te, y: _eval_baseline(tr, te, 3, "elo_diff")),
        ("baseline", "B2_RegSeason_AdjNet", lambda tr, te, y: _eval_baseline(tr, te, 2, "adj_net_diff")),
        ("baseline", "B0_Playoffs_v1_exact_14f", lambda tr, te, y: score_v1_dataframe(v1_folds[y][0], v1_pit[(v1_pit["season"] == y) & (v1_pit["season_type"] == 3)])),
        ("baseline", "B3_Vegas_Closing_Spread_OOT", lambda tr, te, y: _eval_vegas_oot(tr, te)),
        ("H1_transfer", "H1_ZeroShot_RawPAR_logit", _mk(rs_raw, (), window_mode="all_history", fixed_alpha_hca=True)),
        ("H1_transfer", "H1_ZeroShot_POCleanPAR_logit", _mk(rs_clean, (), window_mode="all_history", fixed_alpha_hca=True)),
        ("H1_transfer", "H1_Transfer_NoDelta_exp0.85_logit", _mk(rs_clean, (), window_mode="exp_decay", decay=0.85)),
        ("H1_transfer", "H1_Transfer_NoDelta_exp0.85_probit", _mk(rs_clean, (), window_mode="exp_decay", decay=0.85, link="probit")),
        ("H1_transfer", "H1_Transfer_NoDelta_exp0.85_t20", _mk(rs_clean, (), window_mode="exp_decay", decay=0.85, link="t20")),
        ("H3_halfcourt", "H3_SwapNet_luck_inridge_net", _mk(("luck_inridge_net_diff",) + rs_clean[1:], (), window_mode="exp_decay", decay=0.85)),
        ("H3_halfcourt", "H3_SwapNet_luck_post_net", _mk(("luck_adj_net_diff",) + rs_clean[1:], (), window_mode="exp_decay", decay=0.85)),
        ("H3_halfcourt", "H3_SwapNet_rs_only_net", _mk(("rs_only_net_diff",) + rs_clean[1:], (), window_mode="exp_decay", decay=0.85)),
        ("H3_halfcourt", "H3_Add_pace_diff_halfcourt", _mk(rs_clean + ("pace_diff",), ("pace_diff",), window_mode="exp_decay", decay=0.85)),
        ("combined", "V2_CanonicalOnly_ZeroNewSchema", _mk(CANONICAL_ONLY_RS, ("playoff_top8_net_diff", "pace_diff"), window_mode="exp_decay", decay=0.85)),
        ("combined", "V2_Static_3Delta_Locked", _mk(WINNING_RS_FEATURES, WINNING_STATIC_DELTAS, window_mode="exp_decay", decay=0.85)),
        ("combined", "V2_Dynamic_5Delta_Locked", _mk(WINNING_RS_FEATURES, WINNING_DYN_DELTAS, window_mode="exp_decay", decay=0.85)),
        ("combined", "V2_Dynamic_5Delta_probit_check", _mk(WINNING_RS_FEATURES, WINNING_DYN_DELTAS, window_mode="exp_decay", decay=0.85, link="probit")),
        ("combined", "V2_Dynamic_5Delta_t20_check", _mk(WINNING_RS_FEATURES, WINNING_DYN_DELTAS, window_mode="exp_decay", decay=0.85, link="t20")),
    ]
    for grp, feats in (("H2_stars", ("playoff_top8_net_diff", "top5_bpm_diff", "top7_bpm_diff", "top8_bpm_diff", "top7_tighten_diff", "best_par_diff", "top2_par_diff", "top3_par_diff", "po_exp_top7_diff")),
                       ("H3_halfcourt", ("adj_drtg_diff", "net_tov_diff", "net_orb_diff", "net_ftr_diff", "is_home_playin")),
                       ("H4_series", ("series_lead_diff", "prev_winner_home", "prev_margin_home", "prev_blowout_15", "elim_diff", "down_02_diff", "prior_round_games_diff", "prior_round_games_g12_diff"))):
        ablation_specs.extend((grp, f"{grp[:2]}_Delta_{f}", _mk(rs_clean, (f,), window_mode="exp_decay", decay=0.85)) for f in feats)
    ablation_table = [{"group": g, "model": n, **run_ablation_cv(df_cv, fn)} for g, n, fn in ablation_specs]

    print("[3/5] Running Training Window & Season-Age Decay study (2019-2025 & 2021-2025)...")
    window_study = [
        {"regime": lbl, "window_mode": wm, "decay": dec,
         "v2_dynamic": run_ablation_cv(df_cv, _mk(WINNING_RS_FEATURES, WINNING_DYN_DELTAS, window_mode=wm, decay=dec)),
         "v2_static": run_ablation_cv(df_cv, _mk(WINNING_RS_FEATURES, WINNING_STATIC_DELTAS, window_mode=wm, decay=dec))}
        for lbl, wm, dec in (("all_history (2015+)", "all_history", 1.0), ("last_4_seasons [y-4..y-1]", "last_4_seasons", 1.0),
                             ("last_3_seasons [y-3..y-1]", "last_3_seasons", 1.0), ("exp_season_decay (0.85)", "exp_decay", 0.85),
                             ("exp_season_decay (0.70)", "exp_decay", 0.70), ("exp_season_decay (0.55)", "exp_decay", 0.55),
                             ("recent_hca_temp_4yr", "recent_hca_temp_4", 1.0), ("recent_hca_temp_3yr", "recent_hca_temp_3", 1.0))
    ]

    print("[4/5] Evaluating LOCKED winners ONCE on frozen 2026 holdout, pooled 2024-2026 & pooled 2019-2026...")
    mkeys = ("v2_dynamic", "v2_static", "v2_canonical", "v1_exact", "regseason_net", "elo", "vegas_oot", "market_hybrid_diag")
    preds, y_by_s, v2_folds, elo_folds, rsnet_folds = {k: {} for k in mkeys}, {}, {}, {}, {}
    for y_s in ALL_EVAL_SEASONS:
        tr, te = pit_df[pit_df["season"] < y_s], pit_df[(pit_df["season"] == y_s) & (pit_df["season_type"] == 3)].reset_index(drop=True)
        y_by_s[y_s] = te["home_win"].to_numpy(dtype=float)
        m_dyn = fit_bayesian_transfer_model(tr, y_s, WINNING_RS_FEATURES, WINNING_DYN_DELTAS, window_mode="exp_decay", decay=0.85)
        m_sta = fit_bayesian_transfer_model(tr, y_s, WINNING_RS_FEATURES, WINNING_STATIC_DELTAS, window_mode="exp_decay", decay=0.85)
        m_can = fit_bayesian_transfer_model(tr, y_s, CANONICAL_ONLY_RS, ("playoff_top8_net_diff", "pace_diff"), window_mode="exp_decay", decay=0.85)
        v2_folds[y_s] = m_dyn
        preds["v2_dynamic"][y_s], preds["v2_static"][y_s], preds["v2_canonical"][y_s] = score_model_df(m_dyn, te), score_model_df(m_sta, te), score_model_df(m_can, te)
        preds["v1_exact"][y_s] = score_v1_dataframe(v1_folds[y_s][0], v1_pit[(v1_pit["season"] == y_s) & (v1_pit["season_type"] == 3)])
        preds["regseason_net"][y_s], preds["elo"][y_s], preds["vegas_oot"][y_s] = _eval_baseline(tr, te, 2, "adj_net_diff"), _eval_baseline(tr, te, 3, "elo_diff"), _eval_vegas_oot(tr, te)
        zf = np.log(np.clip(preds["v2_dynamic"][y_s], 1e-6, 1-1e-6) / np.clip(1 - preds["v2_dynamic"][y_s], 1e-6, 1-1e-6))
        zm = np.log(np.clip(preds["vegas_oot"][y_s], 1e-6, 1-1e-6) / np.clip(1 - preds["vegas_oot"][y_s], 1e-6, 1-1e-6))
        preds["market_hybrid_diag"][y_s] = expit(0.55 * zf + 0.45 * zm)
        for stype, col, store in ((3, "elo_diff", elo_folds), (2, "adj_net_diff", rsnet_folds)):
            sub = tr[tr["season_type"] == stype]; Xb, sb = _std_scale(sub, (col, "is_home"))
            store[y_s] = (fit_glm(Xb, sub["home_win"].to_numpy(dtype=float), "logit", np.array([5.0, 2.0])), sb)

    def _agg(seasons: Sequence[int]) -> Dict[str, Any]:
        yc = np.concatenate([y_by_s[s] for s in seasons])
        out = {m: binary_metrics(yc, np.concatenate([preds[m][s] for s in seasons])) for m in mkeys}
        for m in ("v2_dynamic", "v2_static", "v2_canonical"):
            for bk, tag in (("v1_exact", "v1"), ("regseason_net", "rsnet"), ("elo", "elo"), ("vegas_oot", "vegas")):
                out[m][f"delta_ll_vs_{tag}"] = round(out[m]["log_loss"] - out[bk]["log_loss"], 4)
        return out

    holdout_2026, pooled_2024_2026, pooled_2019_2025, pooled_2019_2026 = _agg([2026]), _agg([2024, 2025, 2026]), _agg(CV_SEASONS), _agg(ALL_EVAL_SEASONS)
    per_season = {str(y): {m: binary_metrics(y_by_s[y], preds[m][y]) for m in ("v2_dynamic", "v2_static", "v1_exact", "regseason_net", "elo", "vegas_oot")} for y in ALL_EVAL_SEASONS}
    po_ev = pit_df[(pit_df["season"].isin(set(ALL_EVAL_SEASONS))) & (pit_df["season_type"] == 3)].reset_index(drop=True)
    y_ev, p_d_all = po_ev["home_win"].to_numpy(dtype=float), np.concatenate([preds["v2_dynamic"][y] for y in ALL_EVAL_SEASONS])
    p_v1_all, p_vg_all = np.concatenate([preds["v1_exact"][y] for y in ALL_EVAL_SEASONS]), np.concatenate([preds["vegas_oot"][y] for y in ALL_EVAL_SEASONS])
    pi_m, nb_m = po_ev["is_playin"].to_numpy(dtype=bool), ~po_ev["is_neutral"].to_numpy(dtype=bool)
    slices = {nm: {"v2_dynamic": binary_metrics(y_ev[msk], p_d_all[msk]), "v1_exact": binary_metrics(y_ev[msk], p_v1_all[msk]), "vegas_oot": binary_metrics(y_ev[msk], p_vg_all[msk])}
              for nm, msk in (("playin_2019_2026", pi_m), ("bo7_2019_2026", ~pi_m), ("non_bubble_2019_2026", nb_m))}
    cal_diag = {"oot_2019_2025_v2_dynamic": _calibration_buckets(np.concatenate([y_by_s[s] for s in CV_SEASONS]), np.concatenate([preds["v2_dynamic"][s] for s in CV_SEASONS])),
                "pooled_2019_2026_v2_dynamic": _calibration_buckets(y_ev, p_d_all)}

    print("[5/5] Running Best-of-7 Series Backtest (2019-2026, 120 series) & pure-JSON export...")
    v1_g1_map = {str(r["game_id"]): r for _, r in v1_pit[(v1_pit["season"].isin(set(ALL_EVAL_SEASONS))) & (v1_pit["season_type"] == 3) & (~v1_pit["is_playin"])].iterrows()}

    def _run_series(seasons: Sequence[int]) -> Dict[str, Any]:
        s_list = extract_historical_series(pit_df, seasons)
        pmap: Dict[str, List[Tuple[float, Dict[int, float]]]] = {k: [] for k in ("v2_dp_iid", "v2_dp_zigzag_dropin", "v2_dp_zigzag_corr", "v1_dp_zigzag", "regseason_net_iid", "elo_iid", "vegas_g1_implied")}
        for s in s_list:
            y_s, g1, neut, mv2 = s["season"], s["g1_row"], s["is_neutral"], v2_folds[s["season"]]
            p_nf, p_f, zz = _v2_series_pseq(s, mv2["slopes"], travel_map, False), _v2_series_pseq(s, mv2["slopes"], travel_map, True), mv2["zigzag_logit_shift"]
            pmap["v2_dp_iid"].append(correlated_series_dp(p_nf, False, 0.0, 0.0))
            pmap["v2_dp_zigzag_dropin"].append(correlated_series_dp(p_f, True, zz, 0.0))
            pmap["v2_dp_zigzag_corr"].append(correlated_series_dp(p_f, True, zz, 0.25))
            art1, zz1 = v1_folds[y_s]; r1 = v1_g1_map[str(g1["game_id"])]
            f_h, f_a = {f: float(r1[f]) for f in PLAYOFF_MODEL_FEATURES}, {f: (0.0 if f in NEUTRAL_ZERO_FEATURES else -float(r1[f])) for f in PLAYOFF_MODEL_FEATURES}
            if not neut:
                da, _, aa = travel_map[(s["lower"], s["higher"])]; f_a["is_home"], f_a["travel_miles"], f_a["altitude_shock"] = 1.0, da, aa
            ph1, pl1 = score_playoff_features(art1, f_h, neutral=neut)[0], score_playoff_features(art1, f_a, neutral=neut)[0]
            pmap["v1_dp_zigzag"].append(correlated_series_dp([ph1, ph1, 1.0 - pl1, 1.0 - pl1, ph1, 1.0 - pl1, ph1], True, zz1, 0.0))
            for tag, (c_b, s_b), col in (("elo_iid", elo_folds[y_s], "elo_diff"), ("regseason_net_iid", rsnet_folds[y_s], "adj_net_diff")):
                z0, h0 = float(c_b[0] * g1[col] / s_b[0]), (0.0 if neut else float(c_b[1]))
                ph0, pa0 = _sigmoid(z0 + h0), _sigmoid(z0 - h0)
                pmap[tag].append(correlated_series_dp([ph0, ph0, pa0, pa0, ph0, pa0, ph0], False, 0.0, 0.0))
            sp1, hp = float(g1["home_team_spread"]), (0.0 if neut else 3.0)
            phv, pav = _sigmoid(sp1 / 8.9), _sigmoid((sp1 - 2.0 * hp) / 8.9)
            pmap["vegas_g1_implied"].append(correlated_series_dp([phv, phv, pav, pav, phv, pav, phv], True, 0.08, 0.25))
        return {k: score_series_metrics(s_list, v) for k, v in pmap.items()}

    series_bt = {"oot_2019_2025_105_series": _run_series(CV_SEASONS), "holdout_2026_15_series": _run_series([2026]), "pooled_2019_2026_120_series": _run_series(ALL_EVAL_SEASONS)}
    m_26, m_27 = v2_folds[2026], fit_bayesian_transfer_model(pit_df, 2027, WINNING_RS_FEATURES, WINNING_DYN_DELTAS, window_mode="exp_decay", decay=0.85)
    bm = {"holdout_2026": holdout_2026["v2_dynamic"], "pooled_2024_2026": pooled_2024_2026["v2_dynamic"], "pooled_2019_2026": pooled_2019_2026["v2_dynamic"]}
    art_26, sym_26 = export_pure_json_artifact(m_26, list(range(2015, 2026)), [2026], {**bm, "integrity": {"zigzag_logit_shift": m_26["zigzag_logit_shift"], "series_shock_sigma": 0.25}})
    art_27, sym_27 = export_pure_json_artifact(m_27, list(range(2015, 2027)), [], {**bm, "integrity": {"zigzag_logit_shift": m_27["zigzag_logit_shift"], "series_shock_sigma": 0.25}})

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "runtime_sec": round(time.time() - t0, 2),
        "integrity": {"zero_leakage_max_abs_diff": leak_diff, "max_neutral_symmetry_err_2026": sym_26, "max_neutral_symmetry_err_2027": sym_27,
                      "pure_json_model_artifact_compatible": True, "selection_strictly_on_2019_2025": True, "market_spreads_used_only_as_benchmark": True},
        "winning_spec": {
            "architecture": "Bayesian Transfer Prior (RS prior logit + 5-feature tightly regularized Playoff Delta, algebraically collapsed to single pure-JSON LinearBlock)",
            "link": "logit", "window_mode": "exp_decay", "season_age_decay": 0.85, "rs_prior_features": list(WINNING_RS_FEATURES) + ["is_home"],
            "playoff_delta_features_dynamic": list(WINNING_DYN_DELTAS), "playoff_delta_features_static": list(WINNING_STATIC_DELTAS),
            "penalties": {"rs_l2": 60.0, "alpha_l2": 250.0, "hca_l2": 250.0, "delta_l2": 80.0},
            "series_dp": {"zigzag_mode": "OOT_learned_G2plus_decayed", "series_shock_sigma": 0.25, "g12_prior_round_fatigue": True},
        },
        "ablation_2019_2025_oot_cv": ablation_table, "window_and_decay_study_2019_2025": window_study,
        "final_eval": {"holdout_2026_frozen_n91": holdout_2026, "pooled_2024_2026_oot_n269": pooled_2024_2026, "pooled_2019_2025_oot_n612": pooled_2019_2025,
                       "pooled_2019_2026_oot_n703": pooled_2019_2026, "by_season_2019_2026": per_season, "slices_2019_2026": slices, "calibration_diagnostics": cal_diag},
        "best_of_7_series_backtest": series_bt, "winning_artifact_2015_2025_eval2026": art_26, "winning_artifact_2015_2026_prod2027": art_27,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {RESULTS_PATH} in {payload['runtime_sec']:.2f}s | Neutral sym err: {sym_26:.2e} / {sym_27:.2e}")
    for lbl, blk in (("2019-2025 CV (n=612)", pooled_2019_2025), ("2026 Frozen (n=91)", holdout_2026), ("2024-2026 OOT (n=269)", pooled_2024_2026), ("2019-2026 OOT (n=703)", pooled_2019_2026)):
        print(f"  {lbl:22s}: v2_dyn={blk['v2_dynamic']['log_loss']:.4f} ({blk['v2_dynamic']['accuracy_pct']:.2f}%) | v2_sta={blk['v2_static']['log_loss']:.4f} | v1={blk['v1_exact']['log_loss']:.4f} | rsNet={blk['regseason_net']['log_loss']:.4f} | elo={blk['elo']['log_loss']:.4f} | vegas={blk['vegas_oot']['log_loss']:.4f}")


if __name__ == "__main__":
    main()
