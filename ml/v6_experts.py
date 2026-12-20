"""HoopsLab Regular Season v6 Layer-1 Diverse Experts, Ablations, Layer-2 Simplex & V7_EXTRA PIT Engine.

Provides strictly walk-forward (zero-leakage) routines for:
  - V7_EXTRA NBA-native PIT bonus signals (`close_win_luck_diff`, `close5_luck_diff`,
    `expected_fga_diff`, `pf_per100_diff`, `net_pf_per100_diff`) + zero-leakage audit.
  - Exact 2^4 track power-set ablation, V7_EXTRA bonus ablation, and heteroscedastic sigma check.
  - 6 diverse Layer-1 model families (`E1_ridge`, `E2_huber`, `E3_logreg`, `E4_lgbm`,
    `E5_xgb`, `E6_mlp`) + `E6b_extratrees`, all strictly swap-symmetrized on neutral.
  - Layer-2 regularized convex logit-simplex meta-stack & exact linear collapse.
  - Separate GP-dependent Market-Hybrid convex logit-simplex stack (`regseason_v6_market`).
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from datetime import date
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import expit, logit, ndtr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import HuberRegressor, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPRegressor

from ml.features_pit_helpers import _parse_iso_date
from ml.regseason_model import (
    CV_SEASONS,
    REGSEASON_V2_FEATURES,
    _eval_rolling_cv,
    _fit_scalar_link_scale,
    compute_classification_metrics,
    fit_margin_ridge_v2,
)

LAYER1_EXPERT_KEYS: Tuple[str, ...] = ("E1_ridge", "E2_huber", "E3_logreg", "E4_lgbm", "E5_xgb", "E6_mlp", "E6b_et")
CORE6_EXPERT_KEYS: Tuple[str, ...] = ("E1_ridge", "E2_huber", "E3_logreg", "E4_lgbm", "E5_xgb", "E6_mlp")
VENUE_ZERO_ON_SWAP: frozenset[str] = frozenset({"altitude_shock", "nat_tv_hca"})


def compute_metrics_with_auc(
    y_true: np.ndarray, probs: np.ndarray, *,
    margin_true: Optional[np.ndarray] = None, spread_pred: Optional[np.ndarray] = None,
    bench_log_loss: Optional[float] = None,
) -> Dict[str, float]:
    """Compute canonical classification metrics PLUS ROC-AUC."""
    out = compute_classification_metrics(y_true, probs, margin_true=margin_true, spread_pred=spread_pred, bench_log_loss=bench_log_loss)
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    out["roc_auc"] = round(float(roc_auc_score(y, p)), 6) if (len(y) > 0 and len(np.unique(y)) >= 2) else 0.5
    return out


def compute_pit_v7_extra_features(games_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly PIT (`game_date < d`) V7_EXTRA NBA-native bonus signals & even variance features."""
    rs = games_df[games_df["season_type"] == 2].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    teams = sorted(set(rs["home_team"].astype(str)) | set(rs["away_team"].astype(str)))
    carry, hl_days, prior_poss, prior_fga, vol_prior_g, vol_lg_std = 0.45, 65.0, 600.0, 500.0, 10.0, 13.5

    cur_season: Optional[int] = None
    last_date: Optional[date] = None
    wins, losses, close_w, close_g = ({t: 0 for t in teams} for _ in range(4))
    pts_for, pts_ag, pace_sum_acc, pace_cnt_acc = ({t: 0.0 for t in teams} for _ in range(4))
    recent_nets: Dict[str, Deque[float]] = {t: deque(maxlen=30) for t in teams}
    acc_keys = ("orb", "opp_orb", "drb", "opp_drb", "tov", "opp_tov", "fga", "opp_fga", "fg3a", "opp_fg3a", "fta", "opp_fta", "pf", "opp_pf", "poss")
    acc = {t: {k: 0.0 for k in acc_keys} for t in teams}
    sacc = {t: {k: 0.0 for k in acc_keys} for t in teams}
    lg_pf_sum = lg_poss_sum = lg_3a_sum = lg_fga_sum = 0.0

    def _snap(t: str) -> Dict[str, float]:
        gp = wins[t] + losses[t]
        raw_wp = wins[t] / float(gp) if gp > 0 else 0.5
        if gp > 0 and pts_for[t] > 0.0 and pts_ag[t] > 0.0:
            pyth_wp = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, 13.91 * math.log(pts_for[t] / pts_ag[t])))))
        else:
            pyth_wp = 0.5
        cwl = (float(gp) / (float(gp) + 15.0)) * (raw_wp - pyth_wp)
        cg = close_g[t]
        c5l = (float(cg) / (float(cg) + 8.0)) * ((close_w[t] / float(cg) if cg > 0 else 0.5) - 0.5)
        lg_pf100 = 100.0 * lg_pf_sum / lg_poss_sum if lg_poss_sum >= 500.0 else 20.0
        lg_3r = lg_3a_sum / lg_fga_sum if lg_fga_sum >= 500.0 else 0.37
        a, sa = acc[t], sacc[t]
        exp_fga = 100.0 * ((a["orb"] - a["tov"]) - (a["opp_orb"] - a["opp_tov"])) / (a["poss"] + prior_poss)
        orb_r = (sa["orb"] + 150.0 * 0.245) / (sa["orb"] + sa["opp_drb"] + 150.0)
        opp_orb_r = (sa["opp_orb"] + 150.0 * 0.245) / (sa["opp_orb"] + sa["drb"] + 150.0)
        tov_r = (sa["tov"] + 300.0 * 0.135) / (sa["poss"] + 300.0)
        opp_tov_r = (sa["opp_tov"] + 300.0 * 0.135) / (sa["poss"] + 300.0)
        pf100 = (100.0 * a["pf"] + prior_poss * lg_pf100) / (a["poss"] + prior_poss)
        net_pf100 = ((100.0 * a["opp_pf"] + prior_poss * lg_pf100) / (a["poss"] + prior_poss)) - pf100
        ftr_net = (a["fta"] + 250.0 * 0.25) / (a["fga"] + 250.0) - (a["opp_fta"] + 250.0 * 0.25) / (a["opp_fga"] + 250.0)
        rec = recent_nets[t]
        if len(rec) >= 3:
            v_emp = float(np.var(np.fromiter(rec, dtype=np.float64), ddof=1))
            mvol = math.sqrt((len(rec) * v_emp + vol_prior_g * (vol_lg_std ** 2)) / (len(rec) + vol_prior_g))
        else:
            mvol = vol_lg_std
        return {
            "close_win_luck": cwl, "close5_luck": c5l, "expected_fga": exp_fga,
            "orb_minus_tov": (orb_r - opp_orb_r) - (tov_r - opp_tov_r), "pf_per100": pf100,
            "net_pf_per100": net_pf100, "ftr_net": ftr_net,
            "three_rate": (sa["fg3a"] + prior_fga * lg_3r) / (sa["fga"] + prior_fga),
            "pace_pit": (pace_sum_acc[t] + 8.0 * 99.0) / (pace_cnt_acc[t] + 8.0), "margin_vol": mvol,
        }

    records: List[Dict[str, Any]] = []
    for gdate, grp in rs.groupby("game_date", sort=True):
        cur_d = _parse_iso_date(str(gdate))
        rows = list(grp.itertuples(index=False))
        s_max = max(int(r.season) for r in rows)
        if cur_season is None:
            cur_season = s_max
        elif s_max > cur_season:
            for t in teams:
                wins[t] = losses[t] = close_w[t] = close_g[t] = 0
                pts_for[t] = pts_ag[t] = 0.0
                pace_sum_acc[t] *= carry; pace_cnt_acc[t] *= carry
                recent_nets[t].clear()
                for k in acc_keys:
                    acc[t][k] *= carry; sacc[t][k] *= carry
            lg_pf_sum *= carry; lg_poss_sum *= carry; lg_3a_sum *= carry; lg_fga_sum *= carry
            cur_season, last_date = s_max, None
        elif last_date is not None and (dt := (cur_d - last_date).days) > 0:
            g = math.exp(-math.log(2.0) * float(dt) / hl_days)
            for t in teams:
                for k in acc_keys:
                    acc[t][k] *= g

        for r in rows:
            hs, as_ = _snap(str(r.home_team)), _snap(str(r.away_team))
            records.append({
                "game_id": str(r.game_id),
                "close_win_luck_diff": hs["close_win_luck"] - as_["close_win_luck"],
                "close5_luck_diff": hs["close5_luck"] - as_["close5_luck"],
                "home_close_win_luck": hs["close_win_luck"], "away_close_win_luck": as_["close_win_luck"],
                "expected_fga_diff": hs["expected_fga"] - as_["expected_fga"],
                "orb_minus_tov_rate_diff": hs["orb_minus_tov"] - as_["orb_minus_tov"],
                "pf_per100_diff": hs["pf_per100"] - as_["pf_per100"],
                "net_pf_per100_diff": hs["net_pf_per100"] - as_["net_pf_per100"],
                "ftr_net_diff": hs["ftr_net"] - as_["ftr_net"],
                "pace_sum_pit": hs["pace_pit"] + as_["pace_pit"],
                "three_rate_sum_box": hs["three_rate"] + as_["three_rate"],
                "margin_vol_sum_box": hs["margin_vol"] + as_["margin_vol"],
            })

        for r in rows:
            ht, at = str(r.home_team), str(r.away_team)
            hp, ap = float(r.home_score), float(r.away_score)
            m, hw = hp - ap, 1 if hp > ap else 0
            poss = float(np.clip(0.5 * (float(r.home_poss_est) + float(r.away_poss_est)), 65.0, 145.0))
            if hw:
                wins[ht] += 1; losses[at] += 1
            else:
                losses[ht] += 1; wins[at] += 1
            pts_for[ht] += hp; pts_ag[ht] += ap; pts_for[at] += ap; pts_ag[at] += hp
            if abs(m) <= 5.0:
                close_g[ht] += 1; close_g[at] += 1
                if hw: close_w[ht] += 1
                else: close_w[at] += 1
            pace_sum_acc[ht] += poss; pace_cnt_acc[ht] += 1.0; pace_sum_acc[at] += poss; pace_cnt_acc[at] += 1.0
            recent_nets[ht].append(100.0 * m / poss); recent_nets[at].append(-100.0 * m / poss)
            for side, opp, tm in (("home", "away", ht), ("away", "home", at)):
                for stat in ("orb", "drb", "tov", "fga", "fg3a", "fta", "pf"):
                    v, ov = float(getattr(r, f"{side}_{stat}")), float(getattr(r, f"{opp}_{stat}"))
                    acc[tm][stat] += v; acc[tm][f"opp_{stat}"] += ov; sacc[tm][stat] += v; sacc[tm][f"opp_{stat}"] += ov
                acc[tm]["poss"] += poss; sacc[tm]["poss"] += poss
            lg_pf_sum += float(r.home_pf) + float(r.away_pf); lg_poss_sum += 2.0 * poss
            lg_3a_sum += float(r.home_fg3a) + float(r.away_fg3a); lg_fga_sum += float(r.home_fga) + float(r.away_fga)
        last_date = cur_d
    return pd.DataFrame(records)


def verify_v7_extra_zero_leakage(games_df: pd.DataFrame, cutoff: str = "2025-01-15") -> Dict[str, Any]:
    """Mutate games >= cutoff and prove exact 0.0 pre-cutoff drift on all V7_EXTRA features."""
    g_sub = games_df[games_df["season"].isin([2024, 2025])].copy().reset_index(drop=True)
    base = compute_pit_v7_extra_features(g_sub)
    g_mut = g_sub.copy()
    g_mut.loc[g_mut["game_date"].astype(str) >= cutoff, ["home_score", "away_score", "margin_home", "home_orb", "home_tov", "home_pf"]] = [190, 50, 140, 35.0, 2.0, 5.0]
    mut = compute_pit_v7_extra_features(g_mut)
    gdates = g_sub[g_sub["season_type"] == 2][["game_id", "game_date"]].copy()
    gdates["game_id"] = gdates["game_id"].astype(str)
    c1, c2 = base.merge(gdates, on="game_id"), mut.merge(gdates, on="game_id")
    cols = [c for c in base.columns if c != "game_id"]
    pre, post = c1["game_date"].astype(str) <= cutoff, c1["game_date"].astype(str) > cutoff
    max_pre = float(np.max(np.abs(c1.loc[pre, cols].to_numpy() - c2.loc[pre, cols].to_numpy())))
    max_post = float(np.max(np.abs(c1.loc[post, cols].to_numpy() - c2.loc[post, cols].to_numpy())))
    return {"cutoff_date": cutoff, "checked_pre_games": int(pre.sum()), "max_abs_diff_pre_cutoff": max_pre, "max_abs_diff_post_cutoff": round(max_post, 4), "passed": max_pre == 0.0 and max_post > 1.0}


def run_dev_ablations_2021_2025(df_dev: pd.DataFrame, v6_feats: Sequence[str]) -> Dict[str, Any]:
    """Run strictly <=2025 OOT CV ablations: 2^4 power-set, V7_EXTRA bonus signals & heteroscedastic sigma."""
    v2_base = list(REGSEASON_V2_FEATURES)
    track_specs = {
        "T_v3_xefg": ({"adj_drtg_diff": "adj_zreg_drtg_diff"}, ["three_vol_collision_diff", "rim_collision_ctr_diff"]),
        "T_v4_stint_rapm": ({}, ["stint_lineup_orapm_diff", "stint_rapm_upgrade_diff", "stint_top2_rapm_diff", "prior_cont_played_diff", "cont_early_prior_diff", "dn_vol_diff"]),
        "T_v5_role_inj": ({}, ["rest_bounceback_par_diff", "multi_star_nl_conf_diff", "b2b_ot_fatigue_diff", "b2b_star_rest_diff", "return_rust_diff", "b2b_adj_missing_par_diff"]),
        "T_v5b_nattv": ({}, ["nat_tv_hca"]),
    }
    tnames = list(track_specs.keys())
    v2_cv = _eval_rolling_cv(df_dev, v2_base, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")
    v2_ll = v2_cv["pooled"]["log_loss"]

    powerset_rows: List[Dict[str, Any]] = []
    for bits in itertools.product([0, 1], repeat=4):
        feats = list(v2_base)
        active = [tnames[i] for i, b in enumerate(bits) if b]
        for t in active:
            rep, adds = track_specs[t]
            feats = [rep.get(f, f) for f in feats] + list(adds)
        r150 = _eval_rolling_cv(df_dev, feats, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")
        best_r, best_a = r150, 150.0
        for a in (200.0, 250.0, 300.0):
            ra = _eval_rolling_cv(df_dev, feats, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=a, link="logit")
            if ra["pooled"]["log_loss"] < best_r["pooled"]["log_loss"]:
                best_r, best_a = ra, a
        wins = sum(1 for k in v2_cv["per_season"] if best_r["per_season"][k]["log_loss"] < v2_cv["per_season"][k]["log_loss"])
        p = best_r["pooled"]
        powerset_rows.append({
            "subset": "+".join(active) if active else "v2_base", "tracks": active, "n_features": len(feats),
            "best_alpha": best_a, "ll_alpha_150": r150["pooled"]["log_loss"], "cv_log_loss": p["log_loss"],
            "delta_bps_vs_v2": round((p["log_loss"] - v2_ll) * 1e4, 2), "brier": p["brier"],
            "accuracy_pct": p["accuracy_pct"], "margin_rmse": p["margin_rmse"], "seasons_won_vs_v2": f"{wins}/5",
        })
    powerset_rows.sort(key=lambda r: r["cv_log_loss"])

    v6_list = list(v6_feats)
    b32_cv = _eval_rolling_cv(df_dev, v6_list, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=200.0, link="logit")
    b32_ll = b32_cv["pooled"]["log_loss"]

    v7_extra_rows: List[Dict[str, Any]] = []
    for label, f_cand in (
        ("replace_win_pct_with_close_win_luck", [f if f != "win_pct_diff" else "close_win_luck_diff" for f in v6_list]),
        ("add_close_win_luck_diff", v6_list + ["close_win_luck_diff"]),
        ("add_close5_luck_diff", v6_list + ["close5_luck_diff"]),
        ("add_expected_fga_diff", v6_list + ["expected_fga_diff"]),
        ("add_orb_minus_tov_rate_diff", v6_list + ["orb_minus_tov_rate_diff"]),
        ("add_pf_per100_diff", v6_list + ["pf_per100_diff"]),
        ("add_net_pf_per100_diff", v6_list + ["net_pf_per100_diff"]),
        ("add_ftr_net_diff", v6_list + ["ftr_net_diff"]),
        ("add_all3_close_fga_pf", v6_list + ["close_win_luck_diff", "expected_fga_diff", "pf_per100_diff"]),
    ):
        rc = _eval_rolling_cv(df_dev, f_cand, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=200.0, link="logit")
        wins = sum(1 for k in b32_cv["per_season"] if rc["per_season"][k]["log_loss"] < b32_cv["per_season"][k]["log_loss"])
        v7_extra_rows.append({
            "candidate": label, "cv_log_loss": rc["pooled"]["log_loss"],
            "delta_bps_vs_v6_32f": round((rc["pooled"]["log_loss"] - b32_ll) * 1e4, 2),
            "margin_rmse": rc["pooled"]["margin_rmse"], "seasons_won_vs_32f": f"{wins}/5", "adopted": False,
        })

    hetero_rows: List[Dict[str, Any]] = []
    for lk in ("logit", "probit", "t20"):
        rc = _eval_rolling_cv(df_dev, v6_list, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=200.0, link=lk)
        hetero_rows.append({"spec": f"constant_sigma_{lk}", "cv_log_loss": rc["pooled"]["log_loss"], "delta_bps_vs_const_logit": round((rc["pooled"]["log_loss"] - b32_ll) * 1e4, 2), "brier": rc["pooled"]["brier"]})
    for lk in ("probit", "logit"):
        for vname, vcols in (("pace_sum", ["pace_sum_pit"]), ("3par_sum", ["three_rate_sum_box"]), ("pace+3par+vol", ["pace_sum_pit", "three_rate_sum_box", "margin_vol_sum_box"])):
            ys_h, ps_h = [], []
            for yr in CV_SEASONS:
                f_h = fit_margin_ridge_v2(df_dev, v6_list, train_end=yr - 1, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=200.0, link=lk)
                tr_r = df_dev[(df_dev["season"] >= yr - 4) & (df_dev["season"] <= yr - 1)]
                va_r = df_dev[df_dev["season"] == yr]
                sp_t = (tr_r[v6_list].to_numpy(dtype=np.float64) / f_h["stds"]) @ f_h["w_m"] + f_h["b_m"] * tr_r["is_home"].to_numpy(dtype=np.float64)
                sp_v = (va_r[v6_list].to_numpy(dtype=np.float64) / f_h["stds"]) @ f_h["w_m"] + f_h["b_m"] * va_r["is_home"].to_numpy(dtype=np.float64)
                yt = tr_r["home_win"].to_numpy(dtype=np.float64)
                Vt_r = tr_r[vcols].to_numpy(dtype=np.float64)
                mu, sd = Vt_r.mean(axis=0), np.maximum(Vt_r.std(axis=0), 1e-6)
                Vt, Vv = (Vt_r - mu) / sd, (va_r[vcols].to_numpy(dtype=np.float64) - mu) / sd
                init_p = np.concatenate([[math.log(f_h["link_scale_s"])], np.zeros(len(vcols))])

                def _hnll(th: np.ndarray) -> float:
                    s = np.exp(np.clip(th[0] + Vt @ th[1:], math.log(2.0), math.log(40.0)))
                    z = np.clip(sp_t / s, -35.0, 35.0)
                    p = np.clip(ndtr(z) if lk == "probit" else expit(z), 1e-7, 1.0 - 1e-7)
                    return float(-np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)) + 5e-3 * np.sum(th[1:] ** 2))

                th_opt = minimize(_hnll, init_p, method="BFGS").x
                s_v = np.exp(np.clip(th_opt[0] + Vv @ th_opt[1:], math.log(2.0), math.log(40.0)))
                z_v = np.clip(sp_v / s_v, -35.0, 35.0)
                ps_h.append(ndtr(z_v) if lk == "probit" else expit(z_v))
                ys_h.append(va_r["home_win"].to_numpy(dtype=np.float64))
            mh = compute_metrics_with_auc(np.concatenate(ys_h), np.concatenate(ps_h))
            hetero_rows.append({"spec": f"heteroscedastic_{lk}_{vname}", "cv_log_loss": mh["log_loss"], "delta_bps_vs_const_logit": round((mh["log_loss"] - b32_ll) * 1e4, 2), "brier": mh["brier"]})

    return {"v2_cv": v2_cv, "powerset_rows": powerset_rows, "v7_extra_rows": v7_extra_rows, "hetero_rows": hetero_rows}


def _swap_negate(X: np.ndarray, feats: Sequence[str]) -> np.ndarray:
    Xn = -X.copy()
    for vf in VENUE_ZERO_ON_SWAP:
        if vf in feats:
            Xn[:, feats.index(vf)] = 0.0
    return Xn


def fit_simplex_weights(Z_mat: np.ndarray, y: np.ndarray, l2_reg: float = 0.0) -> np.ndarray:
    """Analytical-gradient convex simplex solver minimizing binary cross-entropy on logit matrix."""
    k = Z_mat.shape[1]

    def _loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        z = np.clip(Z_mat @ w, -30.0, 30.0)
        p = expit(z)
        pc = np.clip(p, 1e-12, 1.0 - 1e-12)
        nll = float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))) + 0.5 * l2_reg * float(np.sum(w * w))
        grad = (Z_mat.T @ (p - y)) / float(len(y)) + l2_reg * w
        return nll, grad

    res = minimize(
        _loss_and_grad, np.full(k, 1.0 / k, dtype=np.float64), jac=True, method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda _: np.ones(k)}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / max(1e-12, float(np.sum(w)))


def fit_e1_ridge_and_e2_huber(
    df_all: pd.DataFrame, feats: Sequence[str], *,
    train_end: int, train_start: int = 2016, ridge_alpha: float = 200.0,
    huber_eps: float = 2.0, huber_alpha: float = 10.0, season_decay: float = 0.75, recent_cal_yrs: int = 4,
) -> Dict[str, Any]:
    """Fit E1 Margin-Ridge & E2 Huber Robust Margin strictly on train_start..train_end."""
    feat_list = list(feats)
    tr = df_all[(df_all["season"] >= train_start) & (df_all["season"] <= train_end)].reset_index(drop=True)
    X_raw = tr[feat_list].to_numpy(dtype=np.float64)
    stds = np.maximum(X_raw.std(axis=0), 1e-6)
    X_std, ih = X_raw / stds, tr["is_home"].to_numpy(dtype=np.float64)
    y, m = tr["home_win"].to_numpy(dtype=np.float64), tr["margin_home"].to_numpy(dtype=np.float64)
    sw = season_decay ** (float(train_end) - tr["season"].to_numpy(dtype=np.float64))
    sw *= len(tr) / float(np.sum(sw))
    rm = tr["season"].to_numpy() >= (train_end - recent_cal_yrs + 1)

    e1 = fit_margin_ridge_v2(df_all, feat_list, train_end=train_end, train_start=train_start, season_decay=season_decay, recent_cal_yrs=recent_cal_yrs, alpha=ridge_alpha, link="logit")
    hub = HuberRegressor(epsilon=huber_eps, alpha=huber_alpha, fit_intercept=False, max_iter=500).fit(np.column_stack([X_std, ih]), m, sample_weight=sw)
    w_m2 = hub.coef_[:-1].copy()
    raw_r = X_std[rm] @ w_m2
    b_m2 = float(np.sum(ih[rm] * (m[rm] - raw_r)) / np.sum(ih[rm] ** 2))
    sp_r2 = raw_r + b_m2 * ih[rm]
    sig2 = float(np.std(m[rm] - sp_r2))
    s2 = _fit_scalar_link_scale(sp_r2, y[rm], "logit", sig2)
    e2 = {
        "features": feat_list, "stds": stds, "w_m": w_m2, "b_m": b_m2, "w_z": w_m2 / s2, "b_z": b_m2 / s2,
        "sigma_margin": sig2, "link_scale_s": s2, "link": "logit", "train_seasons": sorted(int(s) for s in tr["season"].unique()),
    }
    return {"E1_ridge": e1, "E2_huber": e2}


def combine_linear_experts(e1: Dict[str, Any], e2: Dict[str, Any], w1: float, w2: float) -> Dict[str, Any]:
    """Exact algebraic collapse of convex logit blend w1*E1 + w2*E2 into ONE LinearBlock."""
    s = max(1e-12, float(w1 + w2))
    a1, a2 = float(w1) / s, float(w2) / s
    return {
        "features": list(e1["features"]), "stds": e1["stds"].copy(),
        "w_z": a1 * e1["w_z"] + a2 * e2["w_z"], "b_z": a1 * float(e1["b_z"]) + a2 * float(e2["b_z"]),
        "w_m": a1 * e1["w_m"] + a2 * e2["w_m"], "b_m": a1 * float(e1["b_m"]) + a2 * float(e2["b_m"]),
        "sigma_margin": a1 * float(e1["sigma_margin"]) + a2 * float(e2["sigma_margin"]),
        "link_scale_s": a1 * float(e1["link_scale_s"]) + a2 * float(e2["link_scale_s"]),
        "link": "logit", "train_seasons": list(e1["train_seasons"]),
    }


def fit_and_predict_layer1_split(
    df_all: pd.DataFrame, feats: Sequence[str], *, train_end: int, eval_season: int, train_start: int = 2016
) -> Dict[str, Any]:
    """Fit all 6 diverse Layer-1 families (+ ExtraTrees) strictly on train_start..train_end, score eval_season."""
    feat_list = list(feats)
    tr = df_all[(df_all["season"] >= train_start) & (df_all["season"] <= train_end)].reset_index(drop=True)
    va = df_all[df_all["season"] == eval_season].reset_index(drop=True)
    X_tr_r, X_va_r = tr[feat_list].to_numpy(dtype=np.float64), va[feat_list].to_numpy(dtype=np.float64)
    stds = np.maximum(X_tr_r.std(axis=0), 1e-6)
    X_tr, X_va = X_tr_r / stds, X_va_r / stds
    ih_tr, ih_va = tr["is_home"].to_numpy(dtype=np.float64), va["is_home"].to_numpy(dtype=np.float64)
    y_tr, m_tr = tr["home_win"].to_numpy(dtype=np.float64), tr["margin_home"].to_numpy(dtype=np.float64)
    sw = 0.75 ** (float(train_end) - tr["season"].to_numpy(dtype=np.float64))
    sw *= len(tr) / float(np.sum(sw))
    rm = tr["season"].to_numpy() >= (train_end - 3)

    lin_pair = fit_e1_ridge_and_e2_huber(df_all, feat_list, train_end=train_end, train_start=train_start)
    e1, e2 = lin_pair["E1_ridge"], lin_pair["E2_huber"]
    z1, sp1 = (X_va_r / e1["stds"]) @ e1["w_z"] + e1["b_z"] * ih_va, (X_va_r / e1["stds"]) @ e1["w_m"] + e1["b_m"] * ih_va
    z2, sp2 = (X_va_r / e2["stds"]) @ e2["w_z"] + e2["b_z"] * ih_va, (X_va_r / e2["stds"]) @ e2["w_m"] + e2["b_m"] * ih_va

    lr = LogisticRegression(C=0.002, fit_intercept=False, max_iter=500, solver="lbfgs").fit(np.column_stack([X_tr, ih_tr]), y_tr.astype(int), sample_weight=sw)
    w_lr, b_lr = lr.coef_[0, :-1].copy(), float(lr.coef_[0, -1])
    z_lr_r, ih_r, y_r = X_tr[rm] @ w_lr, ih_tr[rm], y_tr[rm]
    plr = minimize(lambda par: float(-np.mean(y_r * np.log(np.clip(expit(z_lr_r * max(0.3, float(par[1])) + float(par[0]) * ih_r), 1e-7, 1 - 1e-7)) + (1 - y_r) * np.log(np.clip(1 - expit(z_lr_r * max(0.3, float(par[1])) + float(par[0]) * ih_r), 1e-7, 1 - 1e-7)))), np.array([b_lr, 1.0]), method="Nelder-Mead").x
    z3 = X_va @ (w_lr * max(0.3, float(plr[1]))) + float(plr[0]) * ih_va
    sp3 = z3 * e1["link_scale_s"]

    m_aug, sw_aug = np.concatenate([m_tr, -m_tr]), np.concatenate([sw, sw])
    X_va_pos, X_va_neg = np.column_stack([X_va, ih_va]), np.column_stack([_swap_negate(X_va, feat_list), -ih_va])
    cal_tr_m, cal_va_m = tr["season"].to_numpy() < train_end, tr["season"].to_numpy() == train_end

    def _fit_swap_nl(make_fn: Any, X_all_tr: np.ndarray, X_vp: np.ndarray, X_vn: np.ndarray, use_sw: bool) -> Tuple[np.ndarray, np.ndarray]:
        if np.sum(cal_tr_m) > 500 and np.sum(cal_va_m) > 200:
            X_cp, X_cn = np.column_stack([X_all_tr[cal_tr_m], ih_tr[cal_tr_m]]), np.column_stack([_swap_negate(X_all_tr[cal_tr_m], feat_list), -ih_tr[cal_tr_m]])
            m_cal = make_fn()
            if use_sw:
                m_cal.fit(np.vstack([X_cp, X_cn]), np.concatenate([m_tr[cal_tr_m], -m_tr[cal_tr_m]]), sample_weight=np.concatenate([sw[cal_tr_m], sw[cal_tr_m]]))
            else:
                m_cal.fit(np.vstack([X_cp, X_cn]), np.concatenate([m_tr[cal_tr_m], -m_tr[cal_tr_m]]))
            sp_oof = 0.5 * (m_cal.predict(np.column_stack([X_all_tr[cal_va_m], ih_tr[cal_va_m]])) - m_cal.predict(np.column_stack([_swap_negate(X_all_tr[cal_va_m], feat_list), -ih_tr[cal_va_m]])))
            s_use = 0.65 * _fit_scalar_link_scale(sp_oof, y_tr[cal_va_m], "logit", e1["link_scale_s"]) + 0.35 * e1["link_scale_s"]
        else:
            s_use = e1["link_scale_s"]
        m_full = make_fn()
        X_f = np.vstack([np.column_stack([X_all_tr, ih_tr]), np.column_stack([_swap_negate(X_all_tr, feat_list), -ih_tr])])
        if use_sw:
            m_full.fit(X_f, m_aug, sample_weight=sw_aug)
        else:
            m_full.fit(X_f, m_aug)
        sp_va = 0.5 * (m_full.predict(X_vp) - m_full.predict(X_vn))
        return sp_va / s_use, sp_va

    z4, sp4 = _fit_swap_nl(lambda: lgb.LGBMRegressor(n_estimators=220, learning_rate=0.02, max_depth=3, num_leaves=6, min_child_samples=120, subsample=0.75, subsample_freq=1, colsample_bytree=0.7, reg_alpha=15.0, reg_lambda=80.0, random_state=42 + train_end, verbosity=-1, n_jobs=4), X_tr, X_va_pos, X_va_neg, True)
    z5, sp5 = _fit_swap_nl(lambda: xgb.XGBRegressor(n_estimators=220, learning_rate=0.02, max_depth=3, min_child_weight=100, subsample=0.75, colsample_bytree=0.7, reg_alpha=15.0, reg_lambda=80.0, random_state=42 + train_end, verbosity=0, n_jobs=4), X_tr, X_va_pos, X_va_neg, True)
    X_tr_c, X_va_c = np.clip(X_tr, -5.0, 5.0), np.clip(X_va, -5.0, 5.0)
    z6, sp6 = _fit_swap_nl(lambda: MLPRegressor(hidden_layer_sizes=(32, 16), activation="tanh", alpha=80.0, learning_rate_init=0.002, max_iter=250, early_stopping=True, validation_fraction=0.15, n_iter_no_change=15, random_state=42 + train_end), X_tr_c, np.column_stack([X_va_c, ih_va]), np.column_stack([_swap_negate(X_va_c, feat_list), -ih_va]), False)
    z6b, sp6b = _fit_swap_nl(lambda: ExtraTreesRegressor(n_estimators=220, max_depth=6, min_samples_leaf=60, max_features=0.65, random_state=42 + train_end, n_jobs=4), X_tr, X_va_pos, X_va_neg, True)

    return {
        "z": {"E1_ridge": z1, "E2_huber": z2, "E3_logreg": z3, "E4_lgbm": z4, "E5_xgb": z5, "E6_mlp": z6, "E6b_et": z6b},
        "sp": {"E1_ridge": sp1, "E2_huber": sp2, "E3_logreg": sp3, "E4_lgbm": sp4, "E5_xgb": sp5, "E6_mlp": sp6, "E6b_et": sp6b},
        "E1_ridge": e1, "E2_huber": e2,
    }


def fit_market_probit_scale(df_all: pd.DataFrame, *, train_end: int) -> float:
    """Fit OOT Vegas closing-spread probit scale strictly on 2019..train_end."""
    tr = df_all[(df_all["season"] >= 2019) & (df_all["season"] <= train_end) & df_all["home_team_spread"].notna()]
    return _fit_scalar_link_scale(tr["home_team_spread"].to_numpy(dtype=np.float64), tr["home_win"].to_numpy(dtype=np.float64), "probit", 13.0)


def spreads_to_market_logit(spreads: np.ndarray, probit_scale: float) -> Tuple[np.ndarray, np.ndarray]:
    """Convert Vegas closing spreads to odd-symmetric market probability & log-odds."""
    p = np.clip(ndtr(np.asarray(spreads, dtype=np.float64) / float(probit_scale)), 1e-6, 1.0 - 1e-6)
    return p, logit(p)


def fit_gp_market_hybrid_params(
    z_v6: np.ndarray, z_mkt: np.ndarray, y: np.ndarray, min_gp: np.ndarray,
    *, gp_threshold: int = 20, diff_reg: float = 0.005,
) -> Dict[str, float]:
    """Fit GP-dependent convex logit-simplex stack weights (w_early for GP<=T, w_late for GP>T)."""
    is_early = min_gp <= float(gp_threshold)

    def _loss(par: np.ndarray) -> float:
        we, wl = float(par[0]), float(par[1])
        w = np.where(is_early, we, wl)
        p = np.clip(expit(np.clip(w * z_v6 + (1.0 - w) * z_mkt, -30.0, 30.0)), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)) + diff_reg * ((we - wl) ** 2))

    res = minimize(_loss, np.array([0.42, 0.34]), method="L-BFGS-B", bounds=[(0.0, 1.0), (0.0, 1.0)])
    we, wl = float(np.clip(res.x[0], 0.0, 1.0)), float(np.clip(res.x[1], 0.0, 1.0))
    return {
        "gp_threshold": float(gp_threshold),
        "w_internal_early": round(we, 6), "w_market_early": round(1.0 - we, 6),
        "w_internal_late": round(wl, 6), "w_market_late": round(1.0 - wl, 6),
    }
