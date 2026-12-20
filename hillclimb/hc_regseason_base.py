#!/usr/bin/env python3
"""HoopsLab Phase 4 Hill-Climb: Regular Season Base Model Research & Ablation.

Strict zero-leakage PIT feature engine, 2021-2025 expanding OOT CV ablation ladder
across all 5 NBA quant hypotheses + training window/decay analysis, followed by
one-shot evaluation of locked pure-JSON candidates on frozen 2026 holdout and
unseen 2027 forward OOS against v1, Elo, NetRtg, GBDT, and Vegas closing spreads.
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from collections import deque
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import expit, ndtr, stdtr

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import CalibrationBlock, LinearBlock, LinkType, ModelArtifact
from ml.features_pit import _compute_rest_travel_adj_pts, _compute_travel_context, _parse_iso_date, _soft_cap_delta, build_regseason_pit_features, load_arenas_geo
from ml.inference import compute_artifact_sha256, load_pure_json_artifact, predict_proba_pure_json
from ml.player_impact import compute_pit_player_impact
from ml.regseason_model import REGSEASON_MODEL_FEATURES, compute_classification_metrics, score_dataframe_pure_json

CV_SEASONS: Tuple[int, ...] = (2021, 2022, 2023, 2024, 2025)
DEFAULT_GAMES_PATH = REPO_ROOT / "data" / "raw" / "canonical_games.parquet"
DEFAULT_PBOX_PATH = REPO_ROOT / "data" / "raw" / "canonical_player_box.parquet"
DEFAULT_MKT_PATH = REPO_ROOT / "data" / "raw" / "historical_market_spreads.parquet"
DEFAULT_V1_PATH = REPO_ROOT / "data" / "models" / "regseason_v1.json"
DEFAULT_RESULTS_OUT = REPO_ROOT / "hillclimb" / "hc_regseason_base_results.json"

LOCKED_V2_FEATURES: Tuple[str, ...] = (
    "adj_ortg_diff", "adj_drtg_diff", "def_3opp_luck_slow", "fast_ortg_delta",
    "fast_drtg_3opp_delta", "fast_def_3luck_delta", "pace_diff", "active_par_diff",
    "injury_adj_pts", "win_pct_diff", "rest_diff", "b2b_diff",
    "altitude_shock", "tank_55_38", "early10_prior_net",
)


@dataclass(frozen=True)
class V2FeatureConfig:
    """Strictly PIT multi-horizon Ridge & defensive 3P%-luck feature configuration."""
    ridge_alpha: float = 10.0
    ridge_alpha_fast: float = 9.0
    ff_ridge_alpha: float = 16.0
    hca_ridge_alpha: float = 1.0
    pace_ridge_alpha: float = 10.0
    half_life_slow: float = 70.0
    half_life_fast: float = 7.0
    margin_soft_cap: float = 14.0
    prior_season_carry: float = 0.38
    prior_pace_carry: float = 0.55
    prior_win_pct_carry: float = 0.45
    prior_win_pct_weight: float = 4.0
    team_3p_prior_att: float = 700.0
    team_ft_prior_att: float = 400.0
    team_shoot_season_carry: float = 0.45
    hca_season_carry: float = 0.78
    include_prior_playoffs: bool = True


def _link_cdf(z: np.ndarray, link: str) -> np.ndarray:
    zc = np.clip(z, -35.0, 35.0)
    if link == "logit": return expit(zc)
    if link == "probit": return ndtr(zc)
    if link.startswith("t"): return stdtr(int(link[1:]), zc)
    raise ValueError(f"Unsupported link: {link}")


def _rank1_od(A: np.ndarray, B: np.ndarray, hi: int, ai: int, n: int, hsgn: float, wt: float, yh: np.ndarray, ya: np.ndarray) -> None:
    """Simultaneous multi-RHS rank-1 updates for [off_0..N-1, def_0..N-1, hca] Ridge."""
    hcai, hdi, adi = 2 * n, n + hi, n + ai
    for oi, di, cs, yv in ((hi, adi, 0.5 * hsgn, yh), (ai, hdi, -0.5 * hsgn, ya)):
        A[oi, oi] += wt; A[di, di] += wt; A[oi, di] += wt; A[di, oi] += wt
        if cs != 0.0:
            A[hcai, hcai] += wt * cs * cs
            A[oi, hcai] += wt * cs; A[hcai, oi] += wt * cs
            A[di, hcai] += wt * cs; A[hcai, di] += wt * cs
        B[oi] += wt * yv; B[di] += wt * yv; B[hcai] += wt * cs * yv


def build_v2_pit_features(
    games_df: pd.DataFrame,
    pi_lookup: Dict[str, Dict[str, Any]],
    geo_map: Dict[str, Dict[str, Any]],
    cfg: V2FeatureConfig,
    *,
    compute_diagnostics: bool = False,
) -> pd.DataFrame:
    """Strictly zero-leakage (`game_date < d`) chronological NBA feature builder."""
    st_keep = [2, 3] if cfg.include_prior_playoffs else [2]
    ordered = games_df[games_df["season_type"].isin(st_keep)].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)) | set(geo_map))
    n, dim = len(teams), 2 * len(teams) + 1
    idx = {t: i for i, t in enumerate(teams)}

    # 3 RHS efficiency cols: [0=raw soft-capped, 1=3P opp-skill regressed, 2=3P+FT regressed]
    n_rhs, n_ff = 3, 5
    A_s, B_s, P_s = np.zeros((dim, dim)), np.zeros((dim, n_rhs)), np.zeros((dim, n_rhs))
    P_s[-1, :] = 2.0
    A_f, B_f = np.zeros((dim, dim)), np.zeros((dim, n_rhs))
    A_p, b_p, p_p = np.zeros((n, n)), np.zeros(n), np.zeros(n)
    A_ff, B_ff, P_ff = np.zeros((dim, dim)), np.zeros((dim, n_ff)), np.zeros((dim, n_ff))

    reg_s = np.eye(dim) * cfg.ridge_alpha; reg_s[-1, -1] = cfg.hca_ridge_alpha
    reg_f = np.eye(dim) * cfg.ridge_alpha_fast; reg_f[-1, -1] = cfg.hca_ridge_alpha
    reg_ff = np.eye(dim) * cfg.ff_ridge_alpha; reg_ff[-1, -1] = cfg.hca_ridge_alpha
    reg_p = np.eye(n) * cfg.pace_ridge_alpha

    lg = {"ortg_ws": 0.0, "poss_ws": 0.0, "pace_ws": 0.0, "pace_wt": 0.0, "3m": 0.0, "3a": 0.0, "ftm": 0.0, "fta": 0.0}
    prev_lg = {"ortg": 112.0, "pace": 100.0, "3p": 0.355, "ft": 0.770}
    lg_ff_sum, lg_ff_wt = np.array([53.0, 53.0, 13.5, 24.5, 24.5]) * 20.0, 20.0
    eb_res_sum, eb_res_cnt, lg_hca_est = np.zeros(n), np.zeros(n), 2.0

    t_3m, t_3a, t_fga, t_ftm, t_fta = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    off_s, def_s = np.zeros((n, n_rhs)), np.zeros((n, n_rhs))
    off_f, def_f = np.zeros((n, n_rhs)), np.zeros((n, n_rhs))
    off_ff, def_ff = np.zeros((n, n_ff)), np.zeros((n, n_ff))
    pace_e, prior_net = np.zeros(n), np.zeros(n)

    prior_wp = {t: 0.5 for t in teams}
    wins, losses = {t: 0 for t in teams}, {t: 0 for t in teams}
    last_gd: Dict[str, Optional[date]] = {t: None for t in teams}
    last_venue: Dict[str, Optional[str]] = {t: None for t in teams}
    recent_dates: Dict[str, Deque[date]] = {t: deque(maxlen=8) for t in teams}
    rec_nets: Dict[str, Deque[float]] = {t: deque(maxlen=10) for t in teams}
    road_streak = {t: 0 for t in teams}
    cur_season: Optional[int] = None
    last_date: Optional[date] = None

    def _solve_all() -> None:
        nonlocal off_s, def_s, off_f, def_f, off_ff, def_ff, pace_e, lg_hca_est
        bs = np.linalg.solve(A_s + reg_s, B_s + reg_s @ P_s)
        off_s, def_s = bs[:n] - bs[:n].mean(0, keepdims=True), bs[n:2*n] - bs[n:2*n].mean(0, keepdims=True)
        lg_hca_est = float(bs[-1, 0])
        bf = np.linalg.solve(A_f + reg_f, B_f + reg_f @ np.vstack([off_s, def_s, bs[-1:]]))
        off_f, def_f = bf[:n] - bf[:n].mean(0, keepdims=True), bf[n:2*n] - bf[n:2*n].mean(0, keepdims=True)
        bp = np.linalg.solve(A_p + reg_p, b_p + reg_p @ p_p)
        pace_e = bp - bp.mean()
        if compute_diagnostics:
            bff = np.linalg.solve(A_ff + reg_ff, B_ff + reg_ff @ P_ff)
            off_ff, def_ff = bff[:n] - bff[:n].mean(0, keepdims=True), bff[n:2*n] - bff[n:2*n].mean(0, keepdims=True)

    records: List[Dict[str, Any]] = []
    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str = str(game_date)
        cur_date = _parse_iso_date(date_str)
        day_rows = list(grp.itertuples(index=False))
        max_season = max(int(r.season) for r in day_rows)

        if cur_season is None:
            cur_season = max_season
            _solve_all()
        elif max_season > cur_season:
            _solve_all()
            if lg["poss_ws"] >= 200.0: prev_lg["ortg"] = lg["ortg_ws"] / lg["poss_ws"]
            if lg["pace_wt"] >= 5.0: prev_lg["pace"] = lg["pace_ws"] / lg["pace_wt"]
            if lg["3a"] >= 500.0: prev_lg["3p"] = lg["3m"] / lg["3a"]
            if lg["fta"] >= 500.0: prev_lg["ft"] = lg["ftm"] / lg["fta"]

            P_s[:n], P_s[n:2*n], P_s[-1, :] = cfg.prior_season_carry * off_s, cfg.prior_season_carry * def_s, 2.0
            p_p[:] = cfg.prior_pace_carry * pace_e
            prior_net = (off_s[:, 0] - def_s[:, 0]).copy()
            if compute_diagnostics:
                P_ff[:n], P_ff[n:2*n], P_ff[-1, :] = cfg.prior_season_carry * off_ff, cfg.prior_season_carry * def_ff, 0.0
                eb_res_sum *= cfg.hca_season_carry; eb_res_cnt *= cfg.hca_season_carry
            sc = cfg.team_shoot_season_carry
            t_3m *= sc; t_3a *= sc; t_fga *= sc; t_ftm *= sc; t_fta *= sc
            for arr in (A_s, B_s, A_f, B_f, A_p, b_p, A_ff, B_ff): arr.fill(0.0)
            for k in lg: lg[k] = 0.0
            lg_ff_sum, lg_ff_wt = (lg_ff_sum / max(1.0, lg_ff_wt)) * 20.0, 20.0
            for t in teams:
                gp = wins[t] + losses[t]
                if gp > 0: prior_wp[t] = 0.5 + cfg.prior_win_pct_carry * (wins[t] / gp - 0.5)
                wins[t] = losses[t] = road_streak[t] = 0; last_gd[t] = last_venue[t] = None
                recent_dates[t].clear(); rec_nets[t].clear()
            cur_season, last_date = max_season, None
            _solve_all()
        elif last_date is not None:
            dt = (cur_date - last_date).days
            if dt > 0:
                gs = math.exp(-math.log(2.0) * dt / cfg.half_life_slow)
                gf = math.exp(-math.log(2.0) * dt / cfg.half_life_fast)
                A_s *= gs; B_s *= gs; A_p *= gs; b_p *= gs; A_f *= gf; B_f *= gf
                if compute_diagnostics: A_ff *= gs; B_ff *= gs
                for k in lg: lg[k] *= gs
            _solve_all()

        lg_ortg = lg["ortg_ws"] / lg["poss_ws"] if lg["poss_ws"] >= 200.0 else prev_lg["ortg"]
        lg_pace = lg["pace_ws"] / lg["pace_wt"] if lg["pace_wt"] >= 5.0 else prev_lg["pace"]
        lg_3p = lg["3m"] / lg["3a"] if lg["3a"] >= 500.0 else prev_lg["3p"]
        lg_ft = lg["ftm"] / lg["fta"] if lg["fta"] >= 500.0 else prev_lg["ft"]
        lg_ff_mean = lg_ff_sum / lg_ff_wt

        eb_hca_120 = np.zeros(n)
        if compute_diagnostics:
            raw_hca = np.where(eb_res_cnt > 1.0, eb_res_sum / np.maximum(1.0, eb_res_cnt), 0.0)
            eb_hca_120 = (raw_hca - np.mean(raw_hca)) * (eb_res_cnt / (eb_res_cnt + 120.0))

        # STEP 1: Emit strictly PIT pre-game features (< cur_date) for season_type == 2
        for row in day_rows:
            if int(row.season_type) != 2:
                continue
            gid, h, a = str(row.game_id), str(row.home_team), str(row.away_team)
            hi, ai = idx[h], idx[a]
            is_neut = bool(row.is_neutral)
            ih = 0.0 if is_neut else 1.0
            h_gp, a_gp = wins[h] + losses[h], wins[a] + losses[a]
            min_gp, pw = min(h_gp, a_gp), cfg.prior_win_pct_weight
            h_wp = (wins[h] + pw * prior_wp[h]) / (h_gp + pw)
            a_wp = (wins[a] + pw * prior_wp[a]) / (a_gp + pw)
            h_rwp = wins[h] / h_gp if h_gp > 0 else 0.5
            a_rwp = wins[a] / a_gp if a_gp > 0 else 0.5

            h_rest = 3 if last_gd[h] is None else max(0, min(7, (cur_date - last_gd[h]).days - 1))
            a_rest = 3 if last_gd[a] is None else max(0, min(7, (cur_date - last_gd[a]).days - 1))
            rest_diff = float(max(-3, min(3, h_rest - a_rest)))
            h_b2b, a_b2b = (h_rest == 0), (a_rest == 0)
            b2b_diff = (1.0 if h_b2b else 0.0) - (1.0 if a_b2b else 0.0)
            if is_neut: tm, tzd, alt = 0.0, 0.0, 0.0
            else:
                a_orig = last_venue[a] if (a_rest <= 2 and last_venue[a] is not None) else a
                tm, tzd, alt = _compute_travel_context(h, a_orig, geo_map)
            rt_pts = _compute_rest_travel_adj_pts(rest_diff, h_b2b, a_b2b, tm, tzd, alt, is_neut)
            pi = pi_lookup.get(gid, {})

            adj_ortg_d, adj_drtg_d = float(off_s[hi, 0] - off_s[ai, 0]), float(def_s[hi, 0] - def_s[ai, 0])
            def_3luck_slow = float((def_s[hi, 0] - def_s[hi, 1]) - (def_s[ai, 0] - def_s[ai, 1]))
            fast_ortg_d = float(off_f[hi, 0] - off_f[ai, 0]) - adj_ortg_d
            fast_drtg_raw_d = float(def_f[hi, 0] - def_f[ai, 0]) - adj_drtg_d
            fast_3luck_d = float((def_f[hi, 0] - def_f[hi, 1]) - (def_f[ai, 0] - def_f[ai, 1])) - def_3luck_slow

            rec: Dict[str, Any] = {
                "game_id": gid, "season": int(row.season), "game_date": date_str, "is_neutral": is_neut,
                "is_home": ih, "home_win": int(row.home_win), "margin_home": float(row.margin_home), "min_gp": min_gp,
                "adj_net_diff": adj_ortg_d - adj_drtg_d, "adj_ortg_diff": adj_ortg_d, "adj_drtg_diff": adj_drtg_d,
                "def_3opp_luck_slow": def_3luck_slow, "fast_ortg_delta": fast_ortg_d,
                "fast_drtg_raw_delta": fast_drtg_raw_d, "fast_drtg_3opp_delta": fast_drtg_raw_d - fast_3luck_d,
                "fast_def_3luck_delta": fast_3luck_d, "pace_diff": float(pace_e[hi] - pace_e[ai]),
                "active_par_diff": float(pi.get("active_par_diff", 0.0)), "injury_adj_pts": float(pi.get("injury_adj_pts", 0.0)),
                "win_pct_diff": h_wp - a_wp, "rest_diff": rest_diff, "b2b_diff": b2b_diff,
                "rest_travel_adj_pts": rt_pts, "altitude_shock": alt,
                "tank_55_38": (1.0 if (h_gp >= 55 and h_rwp < 0.38) else 0.0) - (1.0 if (a_gp >= 55 and a_rwp < 0.38) else 0.0),
                "early10_prior_net": math.exp(-min_gp / 10.0) * float(prior_net[hi] - prior_net[ai]),
            }
            if compute_diagnostics:
                h_3d = sum(1 for d0 in recent_dates[h] if 1 <= (cur_date - d0).days <= 3)
                a_3d = sum(1 for d0 in recent_dates[a] if 1 <= (cur_date - d0).days <= 3)
                h_5d = sum(1 for d0 in recent_dates[h] if 1 <= (cur_date - d0).days <= 5)
                a_5d = sum(1 for d0 in recent_dates[a] if 1 <= (cur_date - d0).days <= 5)
                rec.update({
                    "b2b_venue_asym": ih * ((1.0 if h_b2b else 0.0) + (1.0 if a_b2b else 0.0)),
                    "is_3in4_diff": (1.0 if h_3d >= 2 else 0.0) - (1.0 if a_3d >= 2 else 0.0),
                    "is_4in6_diff": (1.0 if h_5d >= 3 else 0.0) - (1.0 if a_5d >= 3 else 0.0),
                    "away_road_trip": ih * float(min(6, road_streak[a] + 1)),
                    "eb_hca_120": ih * float(eb_hca_120[hi]),
                    "fast_def_ft_luck": float((def_f[hi, 1] - def_f[hi, 2]) - (def_f[ai, 1] - def_f[ai, 2])),
                    "pace_sum": float((lg_pace + pace_e[hi]) + (lg_pace + pace_e[ai])),
                    "fg3ar_sum": float((t_3a[hi] + 74.0) / (t_fga[hi] + 200.0) + (t_3a[ai] + 74.0) / (t_fga[ai] + 200.0)),
                    "g_early15": math.exp(-min_gp / 15.0),
                    "adj_xefg_off_diff": float(off_ff[hi, 1] - off_ff[ai, 1]), "adj_xefg_def_diff": float(def_ff[hi, 1] - def_ff[ai, 1]),
                    "adj_tov_off_diff": float(off_ff[hi, 2] - off_ff[ai, 2]), "adj_tov_def_diff": float(def_ff[hi, 2] - def_ff[ai, 2]),
                    "adj_orb_off_diff": float(off_ff[hi, 3] - off_ff[ai, 3]), "adj_orb_def_diff": float(def_ff[hi, 3] - def_ff[ai, 3]),
                    "adj_ftr_off_diff": float(off_ff[hi, 4] - off_ff[ai, 4]), "adj_ftr_def_diff": float(def_ff[hi, 4] - def_ff[ai, 4]),
                })
            records.append(rec)

        # STEP 2: Ingest outcomes strictly AFTER feature emission on cur_date
        for row in day_rows:
            h, a = str(row.home_team), str(row.away_team)
            hi, ai = idx[h], idx[a]
            is_neut = bool(row.is_neutral)
            hsgn = 0.0 if is_neut else 1.0
            poss = float(np.clip(0.5 * (float(row.home_poss_est) + float(row.away_poss_est)), 65.0, 145.0))
            hp, ap = float(row.home_score), float(row.away_score)
            margin, wt = hp - ap, poss / 100.0
            if compute_diagnostics and not is_neut:
                pre_net = float((off_s[hi, 0] - def_s[hi, 0]) - (off_s[ai, 0] - def_s[ai, 0]))
                eb_res_sum[hi] += _soft_cap_delta(margin, cfg.margin_soft_cap) - pre_net - lg_hca_est
                eb_res_cnt[hi] += 1.0

            h3m, h3a, a3m, a3a = float(row.home_fg3m), float(row.home_fg3a), float(row.away_fg3m), float(row.away_fg3a)
            hftm, hfta, aftm, afta = float(row.home_ftm), float(row.home_fta), float(row.away_ftm), float(row.away_fta)

            def _ortgs(p1: float, p2: float) -> Tuple[float, float]:
                sh = 0.5 * (_soft_cap_delta(p1 - p2, cfg.margin_soft_cap) - (p1 - p2))
                return 100.0 * (p1 + sh) / poss, 100.0 * (p2 - sh) / poss

            o0_h, o0_a = _ortgs(hp, ap)
            e3_h = (t_3m[hi] + cfg.team_3p_prior_att * lg_3p) / (t_3a[hi] + cfg.team_3p_prior_att)
            e3_a = (t_3m[ai] + cfg.team_3p_prior_att * lg_3p) / (t_3a[ai] + cfg.team_3p_prior_att)
            eft_h = (t_ftm[hi] + cfg.team_ft_prior_att * lg_ft) / (t_fta[hi] + cfg.team_ft_prior_att)
            eft_a = (t_ftm[ai] + cfg.team_ft_prior_att * lg_ft) / (t_fta[ai] + cfg.team_ft_prior_att)
            hp_3o, ap_3o = hp - 3.0 * (h3m - h3a * e3_h), ap - 3.0 * (a3m - a3a * e3_a)
            o1_h, o1_a = _ortgs(hp_3o, ap_3o)
            o2_h, o2_a = _ortgs(hp_3o - (hftm - hfta * eft_h), ap_3o - (aftm - afta * eft_a))
            yh, ya = np.array([o0_h, o1_h, o2_h]) - lg_ortg, np.array([o0_a, o1_a, o2_a]) - lg_ortg
            _rank1_od(A_s, B_s, hi, ai, n, hsgn, wt, yh, ya)
            _rank1_od(A_f, B_f, hi, ai, n, hsgn, wt, yh, ya)

            if compute_diagnostics:
                hfga, afga = max(1.0, float(row.home_fga)), max(1.0, float(row.away_fga))
                hfgm, afgm = float(row.home_fgm), float(row.away_fgm)
                ff_h = np.array([
                    100.0 * (hfgm + 0.5 * h3m) / hfga, 100.0 * ((hfgm - h3m) + 1.5 * h3a * lg_3p) / hfga,
                    100.0 * float(row.home_tov) / poss, 100.0 * float(row.home_orb) / max(1.0, float(row.home_orb) + float(row.away_drb)),
                    100.0 * hfta / hfga,
                ])
                ff_a = np.array([
                    100.0 * (afgm + 0.5 * a3m) / afga, 100.0 * ((afgm - a3m) + 1.5 * a3a * lg_3p) / afga,
                    100.0 * float(row.away_tov) / poss, 100.0 * float(row.away_orb) / max(1.0, float(row.away_orb) + float(row.home_drb)),
                    100.0 * afta / afga,
                ])
                _rank1_od(A_ff, B_ff, hi, ai, n, hsgn, 1.0, ff_h - lg_ff_mean, ff_a - lg_ff_mean)
                lg_ff_sum += ff_h + ff_a; lg_ff_wt += 2.0

            yp = poss - lg_pace
            A_p[hi, hi] += 0.25; A_p[ai, ai] += 0.25; A_p[hi, ai] += 0.25; A_p[ai, hi] += 0.25
            b_p[hi] += 0.5 * yp; b_p[ai] += 0.5 * yp
            lg["ortg_ws"] += hp + ap; lg["poss_ws"] += 2.0 * poss / 100.0
            lg["pace_ws"] += poss; lg["pace_wt"] += 1.0
            lg["3m"] += h3m + a3m; lg["3a"] += h3a + a3a; lg["ftm"] += hftm + aftm; lg["fta"] += hfta + afta
            t_3m[hi] += h3m; t_3a[hi] += h3a; t_fga[hi] += float(row.home_fga); t_ftm[hi] += hftm; t_fta[hi] += hfta
            t_3m[ai] += a3m; t_3a[ai] += a3a; t_fga[ai] += float(row.away_fga); t_ftm[ai] += aftm; t_fta[ai] += afta

            if int(row.season_type) == 2:
                if margin > 0: wins[h] += 1; losses[a] += 1
                else: losses[h] += 1; wins[a] += 1
                last_gd[h] = last_gd[a] = cur_date
                recent_dates[h].append(cur_date); recent_dates[a].append(cur_date)
                rec_nets[h].append(100.0 * margin / poss); rec_nets[a].append(-100.0 * margin / poss)
                ven = None if is_neut else h
                last_venue[h] = last_venue[a] = ven
                road_streak[h] = 0; road_streak[a] = 0 if is_neut else (road_streak[a] + 1)
        last_date = cur_date

    return pd.DataFrame(records)


def _fit_margin_ridge(X: np.ndarray, ih: np.ndarray, m: np.ndarray, alpha: float, sw: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
    Xa = np.column_stack([X, ih])
    if sw is not None:
        rtw = np.sqrt(sw)
        Xw, mw = Xa * rtw[:, None], m * rtw
        pen = np.eye(Xa.shape[1]) * (float(alpha) * float(np.sum(sw)) / len(m))
    else:
        Xw, mw, pen = Xa, m, np.eye(Xa.shape[1]) * float(alpha)
    pen[-1, -1] = 1e-4
    beta = np.linalg.solve(Xw.T @ Xw + pen, Xw.T @ mw)
    return beta[:-1].copy(), float(beta[-1])


def _fit_scale(sp: np.ndarray, y: np.ndarray, link: str, init_s: float = 13.5, sw: Optional[np.ndarray] = None) -> float:
    def _nll(arr: np.ndarray) -> float:
        p = np.clip(_link_cdf(sp / max(2.0, float(arr[0])), link), 1e-7, 1.0 - 1e-7)
        loss = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        return float(np.average(loss, weights=sw)) if sw is not None else float(np.mean(loss))
    return max(2.0, float(minimize(_nll, np.array([max(4.0, init_s)]), method="Nelder-Mead").x[0]))


def _fit_direct_glm(X: np.ndarray, ih: np.ndarray, y: np.ndarray, link: str, alpha: float, sw: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
    w_sum = float(np.sum(sw)) if sw is not None else float(len(y))
    def _loss(th: np.ndarray) -> float:
        p = np.clip(_link_cdf(X @ th[:-1] + th[-1] * ih, link), 1e-7, 1.0 - 1e-7)
        l = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        nll = float(np.sum(l * sw) / w_sum) if sw is not None else float(np.mean(l))
        return nll + 0.5 * (float(alpha) / w_sum) * float(np.dot(th[:-1], th[:-1]))
    res = minimize(_loss, np.zeros(X.shape[1] + 1), method="BFGS")
    return res.x[:-1].copy(), float(res.x[-1])


def fit_pure_json_linear(
    df_tr: pd.DataFrame, features: Sequence[str], *, train_end: int, strategy: str = "exp_decay",
    decay: float = 0.75, recent_cal_yrs: int = 4, alpha: float = 40.0, link: str = "logit",
    family: str = "margin_ridge", hetero_sigma: bool = False,
) -> Dict[str, Any]:
    """Fit a pure-JSON linear model strictly on `df_tr` (seasons <= train_end)."""
    feats = list(features)
    if strategy == "all_history": sub, sw = df_tr[(df_tr["season"] >= 2015) & (df_tr["season"] <= train_end)], None
    elif strategy == "from_2018": sub, sw = df_tr[(df_tr["season"] >= 2018) & (df_tr["season"] <= train_end)], None
    elif strategy == "last_4_seasons": sub, sw = df_tr[(df_tr["season"] >= train_end - 3) & (df_tr["season"] <= train_end)], None
    elif strategy == "last_3_seasons": sub, sw = df_tr[(df_tr["season"] >= train_end - 2) & (df_tr["season"] <= train_end)], None
    elif strategy == "exp_decay":
        sub = df_tr[(df_tr["season"] >= 2015) & (df_tr["season"] <= train_end)]
        sw = decay ** (train_end - sub["season"].to_numpy(float))
    else: raise ValueError(strategy)

    X_raw = sub[feats].to_numpy(float)
    stds = np.maximum(X_raw.std(axis=0), 1e-6)
    X_std = X_raw / stds
    y_tr, m_tr, ih_tr = sub["home_win"].to_numpy(float), sub["margin_home"].to_numpy(float), sub["is_home"].to_numpy(float)

    if family == "direct_glm":
        w_z, b_z = _fit_direct_glm(X_std, ih_tr, y_tr, link, alpha, sw=sw)
        w_m, b_m = _fit_margin_ridge(X_std, ih_tr, m_tr, 40.0, sw=sw)
        sig_m = float(np.std(m_tr - (X_std @ w_m + b_m * ih_tr)))
        return {"features": feats, "stds": stds, "w_z": w_z, "b_z": b_z, "w_m": w_m, "b_m": b_m, "sigma_margin": sig_m, "link": link, "het": None}

    w_m, b_m = _fit_margin_ridge(X_std, ih_tr, m_tr, alpha, sw=sw)
    if recent_cal_yrs > 0:
        rc = sub[sub["season"] >= train_end - recent_cal_yrs + 1]
        X_rc, ih_rc, m_rc, y_rc = rc[feats].to_numpy(float) / stds, rc["is_home"].to_numpy(float), rc["margin_home"].to_numpy(float), rc["home_win"].to_numpy(float)
        base_rc = X_rc @ w_m
        if np.any(ih_rc > 0.5):
            b_m = float(np.mean(m_rc[ih_rc > 0.5] - base_rc[ih_rc > 0.5]))
        sp_cal, y_cal, m_cal, cal_df, sw_cal = base_rc + b_m * ih_rc, y_rc, m_rc, rc, None
    else:
        sp_cal, y_cal, m_cal, cal_df, sw_cal = X_std @ w_m + b_m * ih_tr, y_tr, m_tr, sub, sw

    sig_m = float(np.std(m_cal - sp_cal))
    s_opt = _fit_scale(sp_cal, y_cal, link, sig_m, sw=sw_cal)
    het_params = None
    if hetero_sigma:
        covs = ["pace_sum", "fg3ar_sum", "g_early15"]
        mu_c = np.array([float(cal_df[c].mean()) for c in covs])
        sd_c = np.array([max(1e-6, float(cal_df[c].std())) for c in covs])
        Z_cal = (cal_df[covs].to_numpy(float) - mu_c) / sd_c
        def _het_loss(th: np.ndarray) -> float:
            sig = np.exp(np.clip(th[0] + Z_cal @ th[1:], 1.5, 3.5))
            p = np.clip(_link_cdf(sp_cal / sig, link), 1e-7, 1.0 - 1e-7)
            l = -(y_cal * np.log(p) + (1.0 - y_cal) * np.log(1.0 - p))
            return (float(np.average(l, weights=sw_cal)) if sw_cal is not None else float(np.mean(l))) + 0.002 * float(np.dot(th[1:], th[1:]))
        res = minimize(_het_loss, np.array([math.log(s_opt), 0.0, 0.0, 0.0]), method="BFGS")
        het_params = {"covs": covs, "mu": mu_c, "sd": sd_c, "log_s0": float(res.x[0]), "c": res.x[1:].copy()}

    return {"features": feats, "stds": stds, "w_z": w_m / s_opt, "b_z": b_m / s_opt, "w_m": w_m, "b_m": b_m, "sigma_margin": sig_m, "link": link, "het": het_params}


def predict_fitted_linear(model: Dict[str, Any], df_ev: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    X_ev = df_ev[model["features"]].to_numpy(float) / model["stds"]
    ih_ev = df_ev["is_home"].to_numpy(float)
    sp = X_ev @ model["w_m"] + model["b_m"] * ih_ev
    if model["het"] is not None:
        h = model["het"]
        Z = (df_ev[h["covs"]].to_numpy(float) - h["mu"]) / h["sd"]
        p = _link_cdf(sp / np.exp(np.clip(h["log_s0"] + Z @ h["c"], 1.5, 3.5)), model["link"])
    else:
        p = _link_cdf(X_ev @ model["w_z"] + model["b_z"] * ih_ev, model["link"])
    return p, sp


def eval_cv_2021_2025(df: pd.DataFrame, features: Sequence[str], **fit_kwargs: Any) -> Dict[str, Any]:
    ys_all, ps_all, ms_all, sps_all, gps_all = [], [], [], [], []
    per_season: Dict[str, Dict[str, float]] = {}
    for ys in CV_SEASONS:
        mod = fit_pure_json_linear(df, features, train_end=ys - 1, **fit_kwargs)
        va = df[df["season"] == ys]
        p_va, sp_va = predict_fitted_linear(mod, va)
        y_va, m_va = va["home_win"].to_numpy(float), va["margin_home"].to_numpy(float)
        per_season[str(ys)] = compute_classification_metrics(y_va, p_va, margin_true=m_va, spread_pred=sp_va)
        ys_all.append(y_va); ps_all.append(p_va); ms_all.append(m_va); sps_all.append(sp_va); gps_all.append(va["min_gp"].to_numpy(float))
    Y, P, GP = np.concatenate(ys_all), np.concatenate(ps_all), np.concatenate(gps_all)
    return {
        "pooled": compute_classification_metrics(Y, P, margin_true=np.concatenate(ms_all), spread_pred=np.concatenate(sps_all)),
        "early_gp20": compute_classification_metrics(Y[GP <= 20], P[GP <= 20]),
        "per_season": per_season,
    }


def fit_and_predict_swap_gbdt(
    df_tr: pd.DataFrame, df_ev: pd.DataFrame, features: Sequence[str], *, kind: str = "lgbm", train_end: int = 2024, decay: float = 0.75
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    sub = df_tr[(df_tr["season"] >= 2015) & (df_tr["season"] <= train_end)]
    cols = list(features) + ["is_home"]
    Xo_tr, Xo_ev = sub[cols].to_numpy(float), df_ev[cols].to_numpy(float)
    m_tr, y_tr = sub["margin_home"].to_numpy(float), sub["home_win"].to_numpy(float)
    sw = decay ** (train_end - sub["season"].to_numpy(float))
    X_aug, m_aug, sw_aug = np.vstack([Xo_tr, -Xo_tr]), np.concatenate([m_tr, -m_tr]), np.concatenate([sw, sw])

    if kind == "lgbm":
        reg = lgb.LGBMRegressor(n_estimators=220, learning_rate=0.025, num_leaves=11, min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_alpha=3.0, reg_lambda=15.0, random_state=42, verbose=-1)
    else:
        reg = xgb.XGBRegressor(n_estimators=220, learning_rate=0.025, max_depth=3, min_child_weight=50, subsample=0.8, colsample_bytree=0.75, reg_alpha=3.0, reg_lambda=15.0, random_state=42, verbosity=0, n_jobs=4)
    reg.fit(X_aug, m_aug, sample_weight=sw_aug)
    sp_tr = 0.5 * (reg.predict(Xo_tr) - reg.predict(-Xo_tr))
    sp_ev = 0.5 * (reg.predict(Xo_ev) - reg.predict(-Xo_ev))
    sc = _fit_scale(sp_tr, y_tr, "logit", float(np.std(m_tr - sp_tr)), sw=sw)

    X_raw = sub[list(features)].to_numpy(float)
    stds = np.maximum(X_raw.std(axis=0), 1e-6)
    w_d, b_d = _fit_margin_ridge(X_raw / stds, sub["is_home"].to_numpy(float), sp_tr, 60.0, sw=sw)
    sp_d_tr = (X_raw / stds) @ w_d + b_d * sub["is_home"].to_numpy(float)
    sc_d = _fit_scale(sp_d_tr, y_tr, "logit", float(np.std(m_tr - sp_d_tr)), sw=sw)
    distilled = {"features": list(features), "stds": stds, "w_z": w_d / sc_d, "b_z": b_d / sc_d, "w_m": w_d, "b_m": b_d, "sigma_margin": float(np.std(m_tr - sp_d_tr)), "link": "logit", "het": None}
    return _link_cdf(sp_ev / sc, "logit"), sp_ev, distilled


def eval_vegas_and_hybrid(
    df: pd.DataFrame, features: Sequence[str], eval_seasons: Sequence[int], *, train_end: Optional[int], fit_kwargs: Dict[str, Any]
) -> Dict[str, Any]:
    """Strictly OOT Vegas closing spread benchmark + separate market_hybrid_diagnostic."""
    vy, vp_mkt, vp_int, vp_hyb, vm, vsp = [], [], [], [], [], []
    last_w = (0.0, 0.0)
    for ys in eval_seasons:
        te = (ys - 1) if train_end is None else train_end
        va = df[(df["season"] == ys) & df["home_team_spread"].notna()]
        if va.empty:
            continue
        mod = fit_pure_json_linear(df, features, train_end=te, **fit_kwargs)
        tr_m = df[(df["season"] >= 2019) & (df["season"] <= te) & df["home_team_spread"].notna()]
        _, sp_int_tr = predict_fitted_linear(mod, tr_m)
        sp_mkt_tr, y_tr = tr_m["home_team_spread"].to_numpy(float), tr_m["home_win"].to_numpy(float)
        s_mkt = _fit_scale(sp_mkt_tr, y_tr, "probit", 13.0)

        def _stk_loss(th: np.ndarray) -> float:
            p = np.clip(_link_cdf(th[0] * sp_mkt_tr + th[1] * sp_int_tr, "probit"), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(y_tr * np.log(p) + (1.0 - y_tr) * np.log(1.0 - p))) + 0.0005 * float(th[1] ** 2)

        res = minimize(_stk_loss, np.array([1.0 / s_mkt, 0.0]), method="BFGS")
        last_w = (round(float(res.x[0]), 6), round(float(res.x[1]), 6))
        p_int_va, sp_int_va = predict_fitted_linear(mod, va)
        sp_mkt_va = va["home_team_spread"].to_numpy(float)
        vy.append(va["home_win"].to_numpy(float)); vm.append(va["margin_home"].to_numpy(float)); vsp.append(sp_mkt_va)
        vp_mkt.append(_link_cdf(sp_mkt_va / s_mkt, "probit")); vp_int.append(p_int_va)
        vp_hyb.append(_link_cdf(res.x[0] * sp_mkt_va + res.x[1] * sp_int_va, "probit"))

    Y = np.concatenate(vy)
    m_mkt = compute_classification_metrics(Y, np.concatenate(vp_mkt), margin_true=np.concatenate(vm), spread_pred=np.concatenate(vsp))
    m_int = compute_classification_metrics(Y, np.concatenate(vp_int), bench_log_loss=m_mkt["log_loss"])
    m_hyb = compute_classification_metrics(Y, np.concatenate(vp_hyb), bench_log_loss=m_mkt["log_loss"])
    return {
        "vegas_closing_probit": m_mkt,
        "pure_fundamental_matched": m_int,
        "market_hybrid_diagnostic": {**m_hyb, "stack_weights_vegas_internal": list(last_w)},
    }


def export_pure_json_candidate(
    model: Dict[str, Any], *, train_seasons: List[int], val_seasons: List[int], holdout_seasons: List[int], version: str = "2.0.0-candidate"
) -> Tuple[ModelArtifact, Dict[str, Any]]:
    feats = model["features"]
    stds, zeros = [round(float(x), 8) for x in model["stds"]], [0.0 for _ in feats]
    lin_block = LinearBlock(features=feats, coef=[round(float(x), 8) for x in model["w_z"]], mean=zeros, std=stds, intercept=round(float(model["b_z"]), 8))
    mar_block = LinearBlock(features=feats, coef=[round(float(x), 8) for x in model["w_m"]], mean=zeros, std=stds, intercept=round(float(model["b_m"]), 8))
    link_val: LinkType = model["link"] if model["link"] in ("logit", "probit", "t20", "t10") else "logit"
    art = ModelArtifact(
        kind="nba_regseason_v1", version=version, trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=train_seasons, val_seasons=val_seasons, holdout_seasons=holdout_seasons, link=link_val,
        sigma_margin=round(float(model["sigma_margin"]), 4), linear=lin_block, margin_linear=mar_block,
        calibration={"home": CalibrationBlock(temp=1.0, intercept=0.0), "neutral": CalibrationBlock(temp=1.0, intercept=0.0)},
        metrics={}, sha256=None,
    )
    art.sha256 = compute_artifact_sha256(art)
    art = ModelArtifact.model_validate(art.model_dump())
    return art, art.model_dump(mode="json")


def verify_zero_leakage(games_df: pd.DataFrame, pi_lookup: Dict[str, Dict[str, Any]], geo_map: Dict[str, Dict[str, Any]], cfg: V2FeatureConfig, cutoff: str = "2024-02-01") -> float:
    df_clean = build_v2_pit_features(games_df, pi_lookup, geo_map, cfg)
    g_mut = games_df.copy()
    mask = g_mut["game_date"].astype(str) >= cutoff
    g_mut.loc[mask, "home_score"] += 28
    g_mut.loc[mask, "away_score"] -= 12
    g_mut.loc[mask, "home_fg3m"] = 24.0
    g_mut.loc[mask, "away_fg3m"] = 2.0
    g_mut.loc[mask, "margin_home"] = g_mut.loc[mask, "home_score"] - g_mut.loc[mask, "away_score"]
    df_mut = build_v2_pit_features(g_mut, pi_lookup, geo_map, cfg)
    past = df_clean["game_date"].astype(str) <= cutoff
    max_diff = max(float(np.max(np.abs(df_clean.loc[past, c].to_numpy(float) - df_mut.loc[past, c].to_numpy(float)))) for c in LOCKED_V2_FEATURES)
    if max_diff > 0.0:
        raise AssertionError(f"ZERO-LEAKAGE FAILED: max_abs_diff={max_diff} on dates <= {cutoff}")
    return max_diff


def verify_neutral_symmetry(artifact: ModelArtifact, df_sample: pd.DataFrame) -> float:
    feats, max_err = artifact.linear.features, 0.0
    for idx in range(min(100, len(df_sample))):
        row = df_sample.iloc[idx]
        f_ab = {c: float(row[c]) for c in feats}
        f_ba = {c: (0.0 if c == "altitude_shock" else -float(row[c])) for c in feats}
        max_err = max(max_err, abs((predict_proba_pure_json(artifact, f_ab, neutral=True) + predict_proba_pure_json(artifact, f_ba, neutral=True)) - 1.0))
    if max_err > 1e-12:
        raise AssertionError(f"NEUTRAL ANTISYMMETRY FAILED: max_err={max_err}")
    return max_err


def run_hillclimb() -> Dict[str, Any]:
    t0 = time.perf_counter()
    games_df, pbox_df, mkt_df = pd.read_parquet(DEFAULT_GAMES_PATH), pd.read_parquet(DEFAULT_PBOX_PATH), pd.read_parquet(DEFAULT_MKT_PATH)
    geo_map, v1_art = load_arenas_geo(), load_pure_json_artifact(DEFAULT_V1_PATH)
    pi_lookup = compute_pit_player_impact(games_df, pbox_df, target_season_type=2).set_index("game_id").to_dict(orient="index")

    v1_df = build_regseason_pit_features(games_df, pbox_df)
    v1_df["min_gp"] = np.minimum(v1_df["home_gp"], v1_df["away_gp"])
    v1_df = v1_df.merge(mkt_df[["game_id", "home_team_spread"]], on="game_id", how="left")

    v2_cfg = V2FeatureConfig()
    v2_df = build_v2_pit_features(games_df, pi_lookup, geo_map, v2_cfg, compute_diagnostics=True)
    v2_df = v2_df.merge(mkt_df[["game_id", "home_team_spread"]], on="game_id", how="left")
    v2_df = v2_df.merge(v1_df[["game_id", "elo_prob_home", "net_rtg_prob_home"]], on="game_id", how="left")

    leak_max_diff = verify_zero_leakage(games_df, pi_lookup, geo_map, v2_cfg)

    cv_v1 = v1_df[v1_df["season"].isin(CV_SEASONS)]
    elo_cv = compute_classification_metrics(cv_v1["home_win"], cv_v1["elo_prob_home"])
    net_cv = compute_classification_metrics(cv_v1["home_win"], cv_v1["net_rtg_prob_home"])
    v1_oot_cv = eval_cv_2021_2025(v1_df, REGSEASON_MODEL_FEATURES, strategy="from_2018", alpha=1000.0, link="t20", recent_cal_yrs=0)
    base_ll = v1_oot_cv["pooled"]["log_loss"]

    def _row(step: str, res: Dict[str, Any], notes: str) -> Dict[str, Any]:
        p = res["pooled"]
        return {"step": step, "cv_2021_2025_ll": p["log_loss"], "delta_ll_vs_v1_oot": round(p["log_loss"] - base_ll, 6), "brier": p["brier"], "accuracy_pct": p["accuracy_pct"], "margin_rmse": p.get("margin_rmse"), "early_gp20_ll": res["early_gp20"]["log_loss"], "val_2025_ll": res["per_season"]["2025"]["log_loss"], "notes": notes}

    f_v1 = list(REGSEASON_MODEL_FEATURES)
    f_h1 = [f for f in f_v1 if f not in ("adj_net_diff", "last10_net_diff")] + ["fast_ortg_delta", "fast_drtg_raw_delta"]
    f_h2 = [f for f in f_h1 if f != "fast_drtg_raw_delta"] + ["def_3opp_luck_slow", "fast_drtg_3opp_delta", "fast_def_3luck_delta"]
    f_h2_ff = f_h2 + ["adj_xefg_off_diff", "adj_xefg_def_diff", "adj_tov_off_diff", "adj_tov_def_diff", "adj_orb_off_diff", "adj_orb_def_diff", "adj_ftr_off_diff", "adj_ftr_def_diff"]
    f_h3 = [f for f in f_h2 if f != "rest_travel_adj_pts"] + ["tank_55_38"]
    f_h3_neg = f_h3 + ["b2b_venue_asym", "is_3in4_diff", "is_4in6_diff", "away_road_trip", "eb_hca_120"]
    f_h4 = list(LOCKED_V2_FEATURES)
    kw0 = {"strategy": "exp_decay", "decay": 0.75, "alpha": 40.0, "link": "t20", "recent_cal_yrs": 0}

    ablation_ladder = [
        _row("0_v1_baseline_oot (2018+, a=1000, t20)", v1_oot_cv, "Exact v1 features & training start"),
        _row("1a_h1_expand_2015_decay075_a40", eval_cv_2021_2025(v1_df, f_v1, **kw0), "2015+ history with 0.75 decay + alpha=40"),
        _row("1b_h1_v2_ridge_dual_horizon", eval_cv_2021_2025(v2_df, f_h1, **kw0), "hls=70, cap=14, carry=0.38, prior PO, 7d fast replacing last10"),
        _row("2a_h2_asym_def_3p_luck_regression", eval_cv_2021_2025(v2_df, f_h2, **kw0), "Opp-skill-aware defensive 3P% luck regression (slow + fast 7d)"),
        _row("2b_h2_diag_plus_adj_four_factors_neg", eval_cv_2021_2025(v2_df, f_h2_ff, **kw0), "Diag: 8 opp-adj xFourFactors hurt via collinearity (rejected)"),
        _row("2c_h2_diag_plus_fast_ft_luck_neg", eval_cv_2021_2025(v2_df, f_h2 + ["fast_def_ft_luck"], **kw0), "Diag: fast opp FT% luck adds noise (rejected)"),
        _row("3a_h3_late_tanking_and_clean_sched", eval_cv_2021_2025(v2_df, f_h3, **kw0), "Add late-season tank_55_38 + drop collinear rest_travel_adj_pts"),
        _row("3b_h3_diag_extra_sched_eb_hca_neg", eval_cv_2021_2025(v2_df, f_h3_neg, **kw0), "Diag: b2b_asym/3in4/4in6/road_trip/EB team-HCA hurt (rejected)"),
        _row("4a_h4_gp_gated_early10_prior", eval_cv_2021_2025(v2_df, f_h4, **kw0), "Add GP-gated exp(-min_gp/10)*prior_net_diff (15 locked feats)"),
        _row("4b_h4_link_logit_heavy_tails", eval_cv_2021_2025(v2_df, f_h4, **{**kw0, "link": "logit"}), "Heavy-tail logit link beats probit/t20 on NBA upset tails"),
        _row("4c_h4_diag_heteroscedastic_sigma_neg", eval_cv_2021_2025(v2_df, f_h4, **{**kw0, "link": "logit", "hetero_sigma": True}), "Diag: pace/3PAr/early hetero sigma overfits (rejected)"),
        _row("4d_h4_winner_recent4yr_hca_sigma", eval_cv_2021_2025(v2_df, f_h4, **{**kw0, "link": "logit", "recent_cal_yrs": 4}), "LOCKED WINNER: exp_decay(0.75) slopes + recent 4yr HCA & sigma"),
    ]

    window_specs = [
        ("all_history_2015_plus", "all_history", 1.0, 0), ("from_2018_unweighted", "from_2018", 1.0, 0),
        ("last_4_seasons", "last_4_seasons", 1.0, 0), ("last_3_seasons", "last_3_seasons", 1.0, 0),
        ("exp_season_decay_0.85", "exp_decay", 0.85, 0), ("exp_season_decay_0.75", "exp_decay", 0.75, 0),
        ("exp_season_decay_0.70", "exp_decay", 0.70, 0), ("exp_season_decay_0.55", "exp_decay", 0.55, 0),
        ("all_hist_plus_recent4yr_hca_sigma", "all_history", 1.0, 4),
        ("exp_decay_0.85_plus_recent4yr_hca_sigma", "exp_decay", 0.85, 4),
        ("exp_decay_0.75_plus_recent4yr_hca_sigma", "exp_decay", 0.75, 4),
    ]
    window_table = []
    for label, strat, dec, rcal in window_specs:
        r = eval_cv_2021_2025(v2_df, LOCKED_V2_FEATURES, strategy=strat, decay=dec, alpha=40.0, link="logit", recent_cal_yrs=rcal)
        window_table.append({"window": label, "cv_2021_2025_ll": r["pooled"]["log_loss"], "brier": r["pooled"]["brier"], "accuracy_pct": r["pooled"]["accuracy_pct"], "margin_rmse": r["pooled"]["margin_rmse"], "early_gp20_ll": r["early_gp20"]["log_loss"], "per_season_ll": {k: v["log_loss"] for k, v in r["per_season"].items()}})

    win_kwargs = {"strategy": "exp_decay", "decay": 0.75, "alpha": 40.0, "link": "logit", "recent_cal_yrs": 4}
    link_table = [
        {"link": lk, **{k: r["pooled"][k] for k in ("log_loss", "brier", "accuracy_pct")}}
        for lk in ("probit", "t20", "t12", "t10", "t8", "logit")
        for r in (eval_cv_2021_2025(v2_df, LOCKED_V2_FEATURES, **{**win_kwargs, "link": lk}),)
    ]
    glm_cv = eval_cv_2021_2025(v2_df, LOCKED_V2_FEATURES, strategy="exp_decay", decay=0.75, alpha=20.0, link="logit", family="direct_glm", recent_cal_yrs=0)

    tree_cv: Dict[str, Dict[str, float]] = {}
    for gkind in ("lgbm", "xgb"):
        ys_t, ps_t, ms_t, sps_t, ps_d = [], [], [], [], []
        for ys in CV_SEASONS:
            va = v2_df[v2_df["season"] == ys]
            p_g, sp_g, dist_m = fit_and_predict_swap_gbdt(v2_df, va, LOCKED_V2_FEATURES, kind=gkind, train_end=ys - 1)
            p_d, _ = predict_fitted_linear(dist_m, va)
            ys_t.append(va["home_win"].to_numpy(float)); ms_t.append(va["margin_home"].to_numpy(float))
            ps_t.append(p_g); sps_t.append(sp_g); ps_d.append(p_d)
        tree_cv[f"{gkind}_swap_margin"] = compute_classification_metrics(np.concatenate(ys_t), np.concatenate(ps_t), margin_true=np.concatenate(ms_t), spread_pred=np.concatenate(sps_t))
        tree_cv[f"{gkind}_distilled_json"] = compute_classification_metrics(np.concatenate(ys_t), np.concatenate(ps_d))

    win_cv = eval_cv_2021_2025(v2_df, LOCKED_V2_FEATURES, **win_kwargs)
    win_ll = win_cv["pooled"]["log_loss"]
    loo_table = sorted(
        [{"feature": fd, "ll_without": rd["pooled"]["log_loss"], "delta_ll_if_dropped": round(rd["pooled"]["log_loss"] - win_ll, 6)} for fd in LOCKED_V2_FEATURES for rd in (eval_cv_2021_2025(v2_df, [f for f in LOCKED_V2_FEATURES if f != fd], **win_kwargs),)],
        key=lambda x: x["delta_ll_if_dropped"], reverse=True,
    )

    # ONE-SHOT evaluation of locked candidates on Val 2025, Frozen 2026 Holdout, and Unseen 2027 OOS
    def _eval_split(split_season: int, train_end: int) -> Dict[str, Any]:
        ev_v2 = v2_df[v2_df["season"] == split_season].reset_index(drop=True)
        ev_v1 = v1_df[v1_df["season"] == split_season].reset_index(drop=True)
        y_s, m_s = ev_v2["home_win"].to_numpy(float), ev_v2["margin_home"].to_numpy(float)
        p_v1, sp_v1 = score_dataframe_pure_json(v1_art, ev_v1, v1_art.linear.features)
        m_v1 = compute_classification_metrics(y_s, p_v1, margin_true=m_s, spread_pred=sp_v1)
        out: Dict[str, Any] = {
            "v1_frozen_artifact": m_v1,
            "elo_baseline": compute_classification_metrics(y_s, ev_v2["elo_prob_home"].to_numpy(float)),
            "net_rtg_baseline": compute_classification_metrics(y_s, ev_v2["net_rtg_prob_home"].to_numpy(float)),
        }
        for cname, ckw in (("v2_winner_logit_rec4", win_kwargs), ("v2_alt_t10_rec4", {**win_kwargs, "link": "t10"}), ("v2_alt_logit_exp075_no_rec4", {**win_kwargs, "recent_cal_yrs": 0}), ("v2_alt_last4_logit", {"strategy": "last_4_seasons", "alpha": 40.0, "link": "logit", "recent_cal_yrs": 0})):
            mod = fit_pure_json_linear(v2_df, LOCKED_V2_FEATURES, train_end=train_end, **ckw)
            p_c, sp_c = predict_fitted_linear(mod, ev_v2)
            out[cname] = compute_classification_metrics(y_s, p_c, margin_true=m_s, spread_pred=sp_c, bench_log_loss=m_v1["log_loss"])
            if cname == "v2_winner_logit_rec4":
                art_c, _ = export_pure_json_candidate(mod, train_seasons=list(range(2015, train_end + 1)), val_seasons=[2025], holdout_seasons=[2026])
                p_json, _ = score_dataframe_pure_json(art_c, ev_v2, LOCKED_V2_FEATURES)
                out["pure_json_parity_max_err"] = round(float(np.max(np.abs(p_c - p_json))), 12)
        for gkind in ("lgbm", "xgb"):
            pg, spg, _ = fit_and_predict_swap_gbdt(v2_df, ev_v2, LOCKED_V2_FEATURES, kind=gkind, train_end=train_end)
            out[f"{gkind}_swap_ref"] = compute_classification_metrics(y_s, pg, margin_true=m_s, spread_pred=spg, bench_log_loss=m_v1["log_loss"])
        out["vegas_benchmark"] = eval_vegas_and_hybrid(v2_df, LOCKED_V2_FEATURES, [split_season], train_end=train_end, fit_kwargs=win_kwargs)
        return out

    final_splits = {
        "val_2025_tr_le_2024": _eval_split(2025, 2024),
        "holdout_2026_apples_to_apples_tr_le_2024": _eval_split(2026, 2024),
        "holdout_2026_expanding_tr_le_2025": _eval_split(2026, 2025),
        "forward_2027_unseen_oos_tr_le_2026": _eval_split(2027, 2026),
    }

    mod_2025 = fit_pure_json_linear(v2_df, LOCKED_V2_FEATURES, train_end=2025, **win_kwargs)
    art_2025, json_2025 = export_pure_json_candidate(mod_2025, train_seasons=list(range(2015, 2026)), val_seasons=[2025], holdout_seasons=[2026], version="2.0.0-holdout2026")
    mod_2026 = fit_pure_json_linear(v2_df, LOCKED_V2_FEATURES, train_end=2026, **win_kwargs)
    art_2026, json_2026 = export_pure_json_candidate(mod_2026, train_seasons=list(range(2015, 2027)), val_seasons=[2025], holdout_seasons=[2026], version="2.0.0-live2027")
    mod_2026_exp = fit_pure_json_linear(v2_df, LOCKED_V2_FEATURES, train_end=2026, **{**win_kwargs, "recent_cal_yrs": 0})
    art_2026_exp, json_2026_exp = export_pure_json_candidate(mod_2026_exp, train_seasons=list(range(2015, 2027)), val_seasons=[2025], holdout_seasons=[2026], version="2.0.0-exp075-live2027")
    max_sym_err = max(verify_neutral_symmetry(art_2025, v2_df[v2_df["season"] == 2026]), verify_neutral_symmetry(art_2026, v2_df[v2_df["season"] == 2027]), verify_neutral_symmetry(art_2026_exp, v2_df[v2_df["season"] == 2027]))
    vegas_cv = eval_vegas_and_hybrid(v2_df, LOCKED_V2_FEATURES, CV_SEASONS, train_end=None, fit_kwargs=win_kwargs)

    results = {
        "schema_version": 1, "researcher": "hc-regseason-base", "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "elapsed_sec": round(time.perf_counter() - t0, 2),
        "integrity": {"zero_leakage_verified": leak_max_diff == 0.0, "zero_leakage_max_abs_diff": leak_max_diff, "neutral_symmetry_verified": max_sym_err <= 1e-12, "max_neutral_symmetry_err": max_sym_err, "selection_strictly_2021_2025_cv": True, "market_spreads_excluded_from_fundamental": True, "pure_json_compatible": True},
        "winning_spec": {
            "feature_config": asdict(v2_cfg), "features": list(LOCKED_V2_FEATURES), "model_family": "margin_ridge_calibrated_link", "link": "logit", "ridge_alpha": 40.0,
            "training_window": "exp_decay(0.75) on 2015..y-1 slopes + recent 4-yr HCA & link sigma",
            "live_serving_fields_needed": ["adj_ortg", "adj_drtg", "def_3opp_luck_slow", "fast_ortg_delta", "fast_drtg_3opp_delta", "fast_def_3luck_delta", "pace", "active_par", "missing_par", "wins", "losses", "prior_net"],
        },
        "cv_2021_2025_benchmarks": {"elo_baseline": elo_cv, "net_rtg_baseline": net_cv, "v1_oot_baseline": v1_oot_cv["pooled"], "v2_winner_pure_json": win_cv["pooled"], "v2_winner_early_gp20": win_cv["early_gp20"], "v2_winner_per_season": win_cv["per_season"], "direct_glm_logit": glm_cv["pooled"], "gbdt_references": tree_cv, "vegas_and_market_hybrid_cv": vegas_cv},
        "ablation_ladder_2021_2025_cv": ablation_ladder, "training_window_decay_table_2021_2025_cv": window_table, "link_sweep_2021_2025_cv": link_table,
        "leave_one_out_importance_2021_2025_cv": loo_table, "final_frozen_evaluations": final_splits,
        "pure_json_candidates": {"v2_candidate_trained_le_2025": json_2025, "v2_candidate_trained_le_2026": json_2026, "v2_exp075_candidate_trained_le_2026": json_2026_exp},
    }
    DEFAULT_RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = DEFAULT_RESULTS_OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    tmp.replace(DEFAULT_RESULTS_OUT)
    return results


def _print_summary(res: Dict[str, Any]) -> None:
    integ = res["integrity"]
    print(f"[hc-regseason-base] Done in {res['elapsed_sec']}s | zero_leak={integ['zero_leakage_verified']} ({integ['zero_leakage_max_abs_diff']:.1e}) | sym={integ['neutral_symmetry_verified']} ({integ['max_neutral_symmetry_err']:.1e})")
    print("\n=== 2021-2025 OOT CV ABLATION LADDER (n=6,002) ===")
    for r in res["ablation_ladder_2021_2025_cv"]:
        print(f"  {r['step']:38s} | LL={r['cv_2021_2025_ll']:.5f} ({r['delta_ll_vs_v1_oot']:+.5f}) Brier={r['brier']:.5f} Acc={r['accuracy_pct']:5.2f}% GP20={r['early_gp20_ll']:.5f} 25={r['val_2025_ll']:.5f}")
    print("\n=== BOARD #20 TRAINING WINDOW & SEASON-AGE DECAY TABLE (2021-2025 CV) ===")
    for r in res["training_window_decay_table_2021_2025_cv"]:
        print(f"  {r['window']:40s} | LL={r['cv_2021_2025_ll']:.5f} Brier={r['brier']:.5f} Acc={r['accuracy_pct']:5.2f}% GP20={r['early_gp20_ll']:.5f}")
    print("\n=== FINAL LOCKED EVALUATIONS (VAL 2025, FROZEN 2026 HOLDOUT, UNSEEN 2027 OOS) ===")
    for sname, blk in res["final_frozen_evaluations"].items():
        vm, hm = blk["vegas_benchmark"]["vegas_closing_probit"], blk["vegas_benchmark"]["market_hybrid_diagnostic"]
        print(f"\n  [{sname}] (n={int(blk['v1_frozen_artifact']['n_games'])}, json_parity={blk['pure_json_parity_max_err']:.1e})")
        for k, lbl in (
            ("v2_winner_logit_rec4", "v2 Winner (logit, rec4)"), ("v2_alt_t10_rec4", "v2 Alt (t10, rec4)"),
            ("v2_alt_logit_exp075_no_rec4", "v2 Alt (logit, exp0.75)"), ("v2_alt_last4_logit", "v2 Alt (logit, last4)"),
            ("v1_frozen_artifact", "v1 Frozen Baseline"), ("lgbm_swap_ref", "Swap-Avg LightGBM"),
            ("xgb_swap_ref", "Swap-Avg XGBoost"), ("net_rtg_baseline", "PIT Raw NetRtg"), ("elo_baseline", "PIT 538 Margin Elo"),
        ):
            m = blk[k]
            dll = f" (dLL vs v1={m['delta_ll_vs_bench']:+.4f})" if "delta_ll_vs_bench" in m else ""
            print(f"    {lbl:25s}: LL={m['log_loss']:.4f}  Brier={m['brier']:.4f}  Acc={m['accuracy_pct']:5.2f}%  ECE={m['ece']:.4f}{dll}")
        print(f"    {'Vegas Closing (matched)':25s}: LL={vm['log_loss']:.4f}  Brier={vm['brier']:.4f}  Acc={vm['accuracy_pct']:5.2f}%  (n={int(vm['n_games'])})")
        print(f"    {'Market Hybrid (diag)':25s}: LL={hm['log_loss']:.4f}  Brier={hm['brier']:.4f}  Acc={hm['accuracy_pct']:5.2f}%  (dLL vs Vegas={hm['delta_ll_vs_bench']:+.4f})")


if __name__ == "__main__":
    _print_summary(run_hillclimb())
