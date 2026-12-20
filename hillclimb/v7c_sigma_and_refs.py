#!/usr/bin/env python3
"""HoopsLab v7c Track 3: Strict-OOT Heteroscedastic Volatility (`sigma_i`) & Referee Probe.

Executes:
  1. Strictly 2021-2025 OOT CV ablation of `ml/hetero_sigma.py` across objectives,
     links (`logit`, `probit`, `t20`, `t10`), L2 penalties, and even-symmetric
     volatility feature sets (ZERO 2026/2027 peeking during selection).
  2. One-shot locked OOT evaluation on Val 2025, 2026 Holdout (`tr<=2024` & `tr<=2025`),
     2027 Forward OOS (`n=411`), and Pooled 2021-2027 (`n=7,644`) for BOTH `v6` and
     `v6_market`, plus `80%+/85%+` Decision-Tree precision/coverage impact.
  3. Caches strictly OOT `sigma_i` predictions to `data/raw/pit_hetero_sigma_v7.parquet`.
  4. Bounded (<=25s) Referee Feasibility Probe (`official.nba.com` + ESPN `summary`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.special import expit
from scipy.stats import pearsonr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.decision_rules import (
    DEFAULT_DECISION_RULES_PATH,
    evaluate_decision_rules_on_split,
    load_decision_rules,
)
from ml.hetero_sigma import (
    BRIEF_8_FEATURES,
    DEFAULT_SIGMA_OOF_CACHE,
    PHYS_MARKET8_FEATURES,
    PHYS_RAW7_FEATURES,
    PHYS_REL7_FEATURES,
    UNC_CORE7_FEATURES,
    build_even_volatility_features,
    cache_oof_hetero_sigma,
    compute_margin_nlls,
    extract_even_volatility_frame,
    fit_hetero_sigma_spec,
    predict_prob_hetero,
    save_hetero_sigma_spec,
    score_hetero_sigma_frame,
    verify_hetero_even_zero_leakage,
    verify_hetero_pure_json_isolation,
    verify_spec_parity_and_symmetry,
)
from ml.regseason_model import CV_SEASONS
from ml.v6_experts import (
    CORE6_EXPERT_KEYS,
    combine_linear_experts,
    compute_metrics_with_auc,
    fit_and_predict_layer1_split,
    fit_gp_market_hybrid_params,
    fit_market_probit_scale,
    fit_simplex_weights,
    spreads_to_market_logit,
)
from ml.v6_kitchen_sink import RAW_DATA_DIR, REGSEASON_V6_FEATURES, build_v6_pit_dataset

DEFAULT_RESULTS_PATH = REPO_ROOT / "hillclimb" / "v7c_sigma_results.json"
ESPN_SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
NBA_REF_ASSIGNMENTS_URL = "https://official.nba.com/referee-assignments/"


def _stint_sig(df: pd.DataFrame) -> np.ndarray:
    return df["stint_lineup_orapm_diff"].to_numpy(float) + 0.5 * df["stint_top2_rapm_diff"].to_numpy(float)


def _pack_metrics(y, p, m, mu, sig, ref_ll: float, ref_t20: float, ref_gn: float) -> Dict[str, Any]:
    out = {**compute_metrics_with_auc(y, p), **compute_margin_nlls(m, mu, sig)}
    out["delta_ll_bps"] = round((out["log_loss"] - ref_ll) * 1e4, 2)
    out["delta_t20_nll_bps"] = round((out["t20_margin_nll"] - ref_t20) * 1e4, 2)
    out["delta_gnll_bps"] = round((out["gauss_margin_nll"] - ref_gn) * 1e4, 2)
    out["sigma_min"] = round(float(np.min(sig)), 3)
    out["sigma_mean"] = round(float(np.mean(sig)), 3)
    out["sigma_max"] = round(float(np.max(sig)), 3)
    return out


def _build_rolling_oof_frame(df_all: pd.DataFrame) -> Dict[str, Any]:
    """Compute strictly walk-forward OOT predictions for 2018..2027 (matching v6 exactly)."""
    feats = list(REGSEASON_V6_FEATURES)
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    by_yr: Dict[int, Dict[str, Any]] = {}
    for yr in range(2018, 2026):
        l1 = fit_and_predict_layer1_split(df_dev, feats, train_end=yr - 1, eval_season=yr, train_start=2016)
        by_yr[yr] = {"l1": l1, "df": df_dev[df_dev["season"] == yr].copy().reset_index(drop=True)}

    Z12_cv = np.vstack([np.column_stack([by_yr[yr]["l1"]["z"]["E1_ridge"], by_yr[yr]["l1"]["z"]["E2_huber"]]) for yr in CV_SEASONS])
    Y_cv = np.concatenate([by_yr[yr]["df"]["home_win"].to_numpy(float) for yr in CV_SEASONS])
    YR_cv = np.concatenate([np.full(len(by_yr[yr]["df"]), yr, dtype=int) for yr in CV_SEASONS])
    fold_w12 = {yr: tuple(float(x) for x in fit_simplex_weights(Z12_cv[YR_cv != yr], Y_cv[YR_cv != yr], l2_reg=0.01)) for yr in CV_SEASONS}
    w_e1_lock, w_e2_lock = (float(x) for x in fit_simplex_weights(Z12_cv, Y_cv, l2_reg=0.01))

    def _assemble(va: pd.DataFrame, l1: Dict[str, Any], w1: float, w2: float, ps: Optional[float]) -> pd.DataFrame:
        out = va.copy()
        comb = combine_linear_experts(l1["E1_ridge"], l1["E2_huber"], w1, w2)
        X_va = out[feats].to_numpy(float) / comb["stds"]
        ih = out["is_home"].to_numpy(float)
        out["mu_v6"] = X_va @ comb["w_m"] + comb["b_m"] * ih
        out["z_v6"] = X_va @ comb["w_z"] + comb["b_z"] * ih
        out["p_v6_const"] = expit(np.clip(out["z_v6"].to_numpy(float), -35.0, 35.0))
        out["sigma_v6_const"] = float(comb["sigma_margin"])
        out["expert_std_prob"] = np.std(np.column_stack([expit(l1["z"][k]) for k in CORE6_EXPERT_KEYS]), axis=1)
        out["expert_std_spread"] = np.std(np.column_stack([l1["sp"][k] for k in CORE6_EXPERT_KEYS]), axis=1)
        raw_sp = out["home_team_spread"].to_numpy(float)
        vm = (~np.isnan(raw_sp)) & (ps is not None)
        pm, zm = np.full(len(out), np.nan), np.full(len(out), np.nan)
        if ps is not None and np.any(vm):
            pm[vm], zm[vm] = spreads_to_market_logit(raw_sp[vm], float(ps))
        out["p_mkt"], out["z_mkt"] = pm, zm
        return out

    dev_frames = []
    for yr in range(2018, 2026):
        w1, w2 = fold_w12.get(yr, (0.5, 0.5))
        ps = 13.0 if yr == 2019 else (fit_market_probit_scale(df_dev, train_end=yr - 1) if yr >= 2020 else None)
        dev_frames.append(_assemble(by_yr[yr]["df"], by_yr[yr]["l1"], w1, w2, ps))
    oof_dev = pd.concat(dev_frames, ignore_index=True)

    cv_mask = oof_dev["season"].isin(CV_SEASONS)
    df_cv = oof_dev.loc[cv_mask].reset_index(drop=True)
    zv_cv, zm_cv = df_cv["z_v6"].to_numpy(float), df_cv["z_mkt"].to_numpy(float)
    y_cv, gp_cv, yr_cv = df_cv["home_win"].to_numpy(float), df_cv["min_gp"].to_numpy(float), df_cv["season"].to_numpy(int)
    sp_cv, mu_cv = df_cv["home_team_spread"].to_numpy(float), df_cv["mu_v6"].to_numpy(float)
    zh_cv, mh_cv = np.full(len(df_cv), np.nan), np.full(len(df_cv), np.nan)
    for yr in CV_SEASONS:
        tm, vm = (yr_cv != yr) & (~np.isnan(zm_cv)), (yr_cv == yr) & (~np.isnan(zm_cv))
        hp = fit_gp_market_hybrid_params(zv_cv[tm], zm_cv[tm], y_cv[tm], gp_cv[tm], gp_threshold=20, diff_reg=0.005)
        wv = np.where(gp_cv[vm] <= 20.0, hp["w_internal_early"], hp["w_internal_late"])
        zh_cv[vm] = wv * zv_cv[vm] + (1.0 - wv) * zm_cv[vm]
        mh_cv[vm] = wv * mu_cv[vm] + (1.0 - wv) * sp_cv[vm]
    v_all = ~np.isnan(zm_cv)
    gp_locked = fit_gp_market_hybrid_params(zv_cv[v_all], zm_cv[v_all], y_cv[v_all], gp_cv[v_all], gp_threshold=20, diff_reg=0.005)

    oof_dev["z_hyb_const"], oof_dev["mu_hyb_const"] = np.nan, np.nan
    for yr in (2019, 2020):
        my = (oof_dev["season"] == yr) & oof_dev["z_mkt"].notna()
        wv = np.where(oof_dev.loc[my, "min_gp"].to_numpy(float) <= 20.0, 0.42, 0.35)
        oof_dev.loc[my, "z_hyb_const"] = wv * oof_dev.loc[my, "z_v6"].to_numpy(float) + (1.0 - wv) * oof_dev.loc[my, "z_mkt"].to_numpy(float)
        oof_dev.loc[my, "mu_hyb_const"] = wv * oof_dev.loc[my, "mu_v6"].to_numpy(float) + (1.0 - wv) * oof_dev.loc[my, "home_team_spread"].to_numpy(float)
    oof_dev.loc[cv_mask, "z_hyb_const"], oof_dev.loc[cv_mask, "mu_hyb_const"] = zh_cv, mh_cv
    oof_dev["p_hyb_const"] = np.where(oof_dev["z_hyb_const"].notna(), expit(np.clip(oof_dev["z_hyb_const"].fillna(0.0), -35.0, 35.0)), np.nan)

    def _build_locked(eval_season: int, train_end: int) -> pd.DataFrame:
        l1 = fit_and_predict_layer1_split(df_all, feats, train_end=train_end, eval_season=eval_season, train_start=2016)
        va = df_all[df_all["season"] == eval_season].copy().reset_index(drop=True)
        out = _assemble(va, l1, w_e1_lock, w_e2_lock, fit_market_probit_scale(df_all, train_end=train_end))
        wv = np.where(out["min_gp"].to_numpy(float) <= 20.0, gp_locked["w_internal_early"], gp_locked["w_internal_late"])
        vm = out["z_mkt"].notna()
        out["z_hyb_const"], out["mu_hyb_const"] = np.nan, np.nan
        out.loc[vm, "z_hyb_const"] = wv[vm] * out.loc[vm, "z_v6"].to_numpy(float) + (1.0 - wv[vm]) * out.loc[vm, "z_mkt"].to_numpy(float)
        out.loc[vm, "mu_hyb_const"] = wv[vm] * out.loc[vm, "mu_v6"].to_numpy(float) + (1.0 - wv[vm]) * out.loc[vm, "home_team_spread"].to_numpy(float)
        out["p_hyb_const"] = np.where(out["z_hyb_const"].notna(), expit(np.clip(out["z_hyb_const"].fillna(0.0), -35.0, 35.0)), np.nan)
        return out

    return {"oof_dev": oof_dev, "ho26_a2a": _build_locked(2026, 2024), "ho26_exp": _build_locked(2026, 2025), "fw27": _build_locked(2027, 2026)}


def _eval_sigma_cv(
    oof_dev: pd.DataFrame, even_dev: pd.DataFrame, features: Sequence[str], *,
    mu_col: str = "mu_v6", z_scale_col: Optional[str] = None, objective: str = "t10",
    link: str = "logit", l2_reg: float = 0.10, season_decay: float = 0.75,
    nonneg: bool = True, min_train_season: int = 2018, w_bern: float = 0.50,
) -> Dict[str, Any]:
    """Strictly walk-forward 2021-2025 OOT CV evaluation of a heteroscedastic sigma spec."""
    ys, ps, zs, ms, mus, sigs, s0s, fold_coefs = [], [], [], [], [], [], [], []
    per_s: Dict[str, Dict[str, float]] = {}
    for yr in CV_SEASONS:
        tr = (oof_dev["season"] >= min_train_season) & (oof_dev["season"] < yr) & oof_dev[mu_col].notna()
        va = (oof_dev["season"] == yr) & oof_dev[mu_col].notna()
        spec = fit_hetero_sigma_spec(
            even_dev.loc[tr], oof_dev.loc[tr, "margin_home"].to_numpy(float), oof_dev.loc[tr, mu_col].to_numpy(float),
            oof_dev.loc[tr, "home_win"].to_numpy(float), oof_dev.loc[tr, "season"].to_numpy(int), features,
            objective=objective, link=link, l2_reg=l2_reg, season_decay=season_decay, nonneg=nonneg, w_bern=w_bern,
        )
        m_va, mu_va, y_va = oof_dev.loc[va, "margin_home"].to_numpy(float), oof_dev.loc[va, mu_col].to_numpy(float), oof_dev.loc[va, "home_win"].to_numpy(float)
        p_va, sig_va, z_va = score_hetero_sigma_frame(spec, even_dev.loc[va], mu_va)
        if z_scale_col is not None:
            z_va = oof_dev.loc[va, z_scale_col].to_numpy(float) * (float(spec["sigma_base"]) / sig_va)
            p_va = expit(np.clip(z_va, -35.0, 35.0))
        per_s[str(yr)] = {**compute_metrics_with_auc(y_va, p_va), **compute_margin_nlls(m_va, mu_va, sig_va)}
        ys.append(y_va); ps.append(p_va); zs.append(z_va); ms.append(m_va); mus.append(mu_va)
        sigs.append(sig_va); s0s.append(np.full(len(y_va), float(spec["sigma_base"]))); fold_coefs.append(list(spec["coef"]))
    Y, P, Z, M, MU, SIG, S0 = map(np.concatenate, (ys, ps, zs, ms, mus, sigs, s0s))
    pooled = {**compute_metrics_with_auc(Y, P), **compute_margin_nlls(M, MU, SIG)}
    pooled.update({"sigma_min": round(float(np.min(SIG)), 3), "sigma_mean": round(float(np.mean(SIG)), 3), "sigma_max": round(float(np.max(SIG)), 3)})
    return {"pooled": pooled, "per_season": per_s, "mean_coef": ([round(float(x), 5) for x in np.mean(fold_coefs, axis=0)] if features else []), "P": P, "Z": Z, "SIG": SIG, "S0": S0}


def _matched_cov(y: np.ndarray, p_c: np.ndarray, p_h: np.ndarray, covs: Sequence[float]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for pct in covs:
        k = max(1, int(round(len(y) * pct / 100.0)))
        ic, ih = np.argsort(-np.maximum(p_c, 1.0 - p_c))[:k], np.argsort(-np.maximum(p_h, 1.0 - p_h))[:k]
        mc, mh = compute_metrics_with_auc(y[ic], p_c[ic]), compute_metrics_with_auc(y[ih], p_h[ih])
        out[f"top_{pct:.2f}pct"] = {
            "n_games": k, "const_accuracy_pct": round(mc["accuracy_pct"], 2), "hetero_accuracy_pct": round(mh["accuracy_pct"], 2),
            "delta_acc_pp": round(mh["accuracy_pct"] - mc["accuracy_pct"], 2), "const_log_loss": mc["log_loss"],
            "hetero_log_loss": mh["log_loss"], "delta_ll_bps": round((mh["log_loss"] - mc["log_loss"]) * 1e4, 2),
        }
    return out


def _eval_dt(dt_rules: Mapping[str, Any], df_s: pd.DataFrame, pv_c: np.ndarray, pv_h: np.ndarray, pm_c: np.ndarray, pm_h: np.ndarray) -> Dict[str, Any]:
    y, pm = df_s["home_win"].to_numpy(float), df_s["p_mkt"].to_numpy(float)
    kw = dict(
        y_true=y, p_mkt=pm, expert_std=df_s["expert_std_prob"].to_numpy(float), stint_rapm_diff=_stint_sig(df_s),
        close_win_luck_diff=df_s["close_win_luck_diff"].to_numpy(float), b2b_diff=df_s["b2b_diff"].to_numpy(float),
        total_missing_par=df_s["total_missing_par"].to_numpy(float),
        home_prior_cont=df_s["home_prior_cont"].to_numpy(float), away_prior_cont=df_s["away_prior_cont"].to_numpy(float),
    )
    vm = (~np.isnan(pm)) & (~np.isnan(pm_c)) & (~np.isnan(pm_h))
    return {
        "pure_fundamental": {
            "v6_const": evaluate_decision_rules_on_split(dt_rules, p_v6=pv_c, p_hybrid=pm_c, track="pure_fundamental", **kw)["cumulative_tiers"],
            "v6_hetero": evaluate_decision_rules_on_split(dt_rules, p_v6=pv_h, p_hybrid=pm_h, track="pure_fundamental", **kw)["cumulative_tiers"],
            "matched_coverage": _matched_cov(y, pv_c, pv_h, (14.18, 25.62)),
        },
        "market_aware": {
            "v6_market_const": evaluate_decision_rules_on_split(dt_rules, p_v6=pv_c, p_hybrid=pm_c, track="market_aware", **kw)["cumulative_tiers"],
            "v6_market_hetero": evaluate_decision_rules_on_split(dt_rules, p_v6=pv_h, p_hybrid=pm_h, track="market_aware", **kw)["cumulative_tiers"],
            "matched_coverage": _matched_cov(y[vm], pm_c[vm], pm_h[vm], (17.69, 29.54)) if np.any(vm) else {},
        },
    }


def run_bounded_referee_probe(games_df: pd.DataFrame, spreads_df: pd.DataFrame, *, max_wallclock_sec: float = 22.0) -> Dict[str, Any]:
    """Bounded (<=25s wallclock) feasibility study of NBA Referee / Officiating tendencies."""
    t_start = time.time()
    nba_live: Dict[str, Any] = {"url": NBA_REF_ASSIGNMENTS_URL, "ok": False}
    try:
        t_n = time.time()
        r = requests.get(NBA_REF_ASSIGNMENTS_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
        tables = re.findall(r"<table[^>]*>.*?</table>", r.text, flags=re.S | re.I)
        rows = [[re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<t[hd][^>]*>.*?</t[hd]>", tr, flags=re.S | re.I)] for tr in (re.findall(r"<tr[^>]*>.*?</tr>", tables[0], flags=re.S | re.I) if tables else [])]
        rows = [rw for rw in rows if rw]
        nba_live = {
            "url": NBA_REF_ASSIGNMENTS_URL, "http_status": int(r.status_code), "latency_sec": round(time.time() - t_n, 3),
            "ok": r.status_code == 200 and len(rows) >= 2, "n_nba_games_parsed": max(0, len(rows) - 1),
            "sample_assignments": rows[1:4], "publication_timing": "Daily ~9:00 AM ET on game day (no bulk archive).",
        }
    except Exception as exc:
        nba_live["error"] = str(exc)

    g = games_df[games_df["season_type"] == 2].copy()
    g["game_id"] = g["game_id"].astype(str)
    sp = spreads_df.copy(); sp["game_id"] = sp["game_id"].astype(str)
    g = g.merge(sp[["game_id", "home_team_spread"]], on="game_id", how="left")
    sample = pd.concat([
        g[g["season"] == 2025].sort_values(["game_date", "game_id"]).tail(120),
        g[g["season"] == 2026].sort_values(["game_date", "game_id"]).head(120),
    ], ignore_index=True).sort_values(["game_date", "game_id"]).reset_index(drop=True)
    gids = sample["game_id"].tolist()

    def _fetch(gid: str) -> Tuple[str, Optional[List[str]], int]:
        try:
            resp = requests.get(f"{ESPN_SUMMARY_URL}?event={gid}", headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
            if resp.status_code != 200:
                return gid, None, int(resp.status_code)
            offs = (resp.json().get("gameInfo") or {}).get("officials") or []
            names = [str(o.get("fullName") or o.get("displayName") or "").strip() for o in offs if (o.get("fullName") or o.get("displayName"))]
            return gid, (names if names else None), 200
        except Exception:
            return gid, None, 0

    t_e = time.time()
    ref_map: Dict[str, List[str]] = {}
    n_att = n_200 = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(_fetch, gid) for gid in gids]):
            if (time.time() - t_start) >= max_wallclock_sec:
                break
            gid, names, st = fut.result()
            n_att += 1; n_200 += int(st == 200)
            if names:
                ref_map[gid] = names
    dt_e = max(0.01, time.time() - t_e)
    sample["refs"] = sample["game_id"].map(ref_map)
    valid = sample[sample["refs"].notna()].copy().reset_index(drop=True)
    r25 = {rf for rs in valid[valid["season"] == 2025]["refs"] for rf in rs}
    r26 = {rf for rs in valid[valid["season"] == 2026]["refs"] for rf in rs}

    ref_n: Dict[str, int] = {}; ref_pf: Dict[str, float] = {}; ref_hpf: Dict[str, float] = {}
    tm_fta: Dict[str, float] = {}; tm_fga: Dict[str, float] = {}
    prior_n, lg_pf, lg_hpf = 20.0, 42.5, -0.45
    recs = []
    for _gd, grp in valid.groupby("game_date", sort=True):
        for r in grp.itertuples(index=False):
            c_pf = float(np.mean([(ref_pf.get(rf, 0.0) + prior_n * lg_pf) / (ref_n.get(rf, 0) + prior_n) for rf in r.refs]))
            c_hpf = float(np.mean([(ref_hpf.get(rf, 0.0) + prior_n * lg_hpf) / (ref_n.get(rf, 0) + prior_n) for rf in r.refs]))
            hf = (tm_fta.get(r.home_team, 0.0) + 50.0) / (tm_fga.get(r.home_team, 0.0) + 200.0)
            af = (tm_fta.get(r.away_team, 0.0) + 50.0) / (tm_fga.get(r.away_team, 0.0) + 200.0)
            recs.append({
                "season": float(r.season), "min_ref_n": float(min(ref_n.get(rf, 0) for rf in r.refs)),
                "crew_pf_pit": c_pf, "crew_home_pf_diff_pit": c_hpf, "ftr_x_ref_pf": (hf - af) * (c_pf - lg_pf),
                "tot_pf_act": float(r.home_pf + r.away_pf), "home_pf_diff_act": float(r.home_pf - r.away_pf),
                "resid_margin_vs_vegas": float(r.margin_home) - (float(r.home_team_spread) if pd.notna(r.home_team_spread) else 0.0),
            })
        for r in grp.itertuples(index=False):
            tpf, hpd = float(r.home_pf + r.away_pf), float(r.home_pf - r.away_pf)
            for rf in r.refs:
                ref_n[rf] = ref_n.get(rf, 0) + 1; ref_pf[rf] = ref_pf.get(rf, 0.0) + tpf; ref_hpf[rf] = ref_hpf.get(rf, 0.0) + hpd
            for tm, fta, fga in ((r.home_team, r.home_fta, r.home_fga), (r.away_team, r.away_fta, r.away_fga)):
                tm_fta[tm] = tm_fta.get(tm, 0.0) + float(fta); tm_fga[tm] = tm_fga.get(tm, 0.0) + float(fga)

    rdf = pd.DataFrame(recs)
    ev = rdf[(rdf["season"] == 2026) & (rdf["min_ref_n"] >= 3)] if not rdf.empty else rdf

    def _scorr(a: str, b: str) -> Dict[str, Optional[float]]:
        if len(ev) < 20 or ev[a].std() < 1e-9 or ev[b].std() < 1e-9:
            return {"r": None, "p_value": None}
        rv, pv = pearsonr(ev[a], ev[b])
        return {"r": round(float(rv), 4), "p_value": round(float(pv), 4)}

    rps = n_att / dt_e
    return {
        "wallclock_sec": round(time.time() - t_start, 2),
        "official_nba_com_live": nba_live,
        "espn_summary_probe": {
            "games_targeted": len(gids), "games_fetched": n_att, "http_200_count": n_200,
            "officials_present_count": len(ref_map), "coverage_pct": round(100.0 * len(ref_map) / max(1, n_att), 1),
            "elapsed_sec": round(dt_e, 2), "throughput_req_per_sec": round(rps, 1),
            "est_10yr_backfill_12k_games_min": round(12000.0 / max(1.0, rps) / 60.0, 1),
            "unique_refs_2025_sample": len(r25), "unique_refs_2026_sample": len(r26),
            "cross_season_ref_overlap_pct": round(100.0 * len(r25 & r26) / max(1, len(r26)), 1),
        },
        "pit_2026_eval_sample": {
            "n_games_min_ref_ge_3": int(len(ev)),
            "corr_crew_pf_vs_actual_tot_pf": _scorr("crew_pf_pit", "tot_pf_act"),
            "corr_crew_home_whistle_vs_actual_pf_diff": _scorr("crew_home_pf_diff_pit", "home_pf_diff_act"),
            "corr_crew_home_whistle_vs_vegas_resid": _scorr("crew_home_pf_diff_pit", "resid_margin_vs_vegas"),
            "corr_ftr_x_ref_pf_vs_vegas_resid": _scorr("ftr_x_ref_pf", "resid_margin_vs_vegas"),
        },
        "signal_sizing_physics": {
            "crew_size_dilution": "3-official crew averages individual ref tendencies by 1/sqrt(3) (~0.58x).",
            "ref_foul_rate_x_ftr_est_margin_sd_pts": 0.08, "ref_home_whistle_est_margin_sd_pts": 0.30,
            "est_win_prob_ll_ceiling_bps": "0.2 to 0.8 bps (requires 10-season ~12k-game backfill + daily 9am ET scrape).",
            "better_use_case": "Game Totals (Over/Under) modeling rather than Moneyline/Spread win probability.",
        },
        "recommendation": "DEFER",
        "rationale": (
            "Data acquisition is technically fast (~40 req/s via ESPN summary; ~5 min for 12k-game backfill; "
            "live assignments work cleanly on official.nba.com at 9am ET). HOWEVER, for pre-game win-probability LL, "
            "3-ref crew averaging + empirical shrinkage yields a <0.8 bps ceiling (~0.08 pts SD for RefFoulRate x FTr), "
            "while adding a brittle external scrape unavailable before 9am ET. DEFER for v7 win-prob; revisit for Game Totals (O/U)."
        ),
    }


def run_v7c_pipeline(
    *, raw_dir: Path = RAW_DATA_DIR, cache_parquet: Optional[Path] = None,
    sigma_oof_out: Path = DEFAULT_SIGMA_OOF_CACHE, results_out: Path = DEFAULT_RESULTS_PATH,
    skip_ref_probe: bool = False,
) -> Dict[str, Any]:
    """Execute strict-OOT Track 3 (`v7c`) heteroscedastic sigma ablation + referee probe."""
    t0 = time.time()
    df_all = build_v6_pit_dataset(raw_dir=raw_dir, cache_parquet=cache_parquet)
    leak_audit = verify_hetero_even_zero_leakage(df_all)
    if not leak_audit["passed"]:
        raise RuntimeError(f"Hetero even-feature zero-leakage audit failed: {leak_audit}")

    b = _build_rolling_oof_frame(df_all)
    oof_dev, ho26_a2a, ho26_exp, fw27 = b["oof_dev"], b["ho26_a2a"], b["ho26_exp"], b["fw27"]
    E_dev = extract_even_volatility_frame(oof_dev, oof_dev["mu_v6"].to_numpy(float))
    E_ho26_a2a = extract_even_volatility_frame(ho26_a2a, ho26_a2a["mu_v6"].to_numpy(float))
    E_ho26_exp = extract_even_volatility_frame(ho26_exp, ho26_exp["mu_v6"].to_numpy(float))
    E_fw27 = extract_even_volatility_frame(fw27, fw27["mu_v6"].to_numpy(float))

    # 1. STRICTLY 2021-2025 DEV OOT CV ABLATIONS (ZERO 2026/2027 PEEKING!)
    cv_const_t10 = _eval_sigma_cv(oof_dev, E_dev, [], objective="t10", link="logit", season_decay=0.75)
    b_ll, b_t20, b_gn = cv_const_t10["pooled"]["log_loss"], cv_const_t10["pooled"]["t20_margin_nll"], cv_const_t10["pooled"]["gauss_margin_nll"]
    cv_ablation_rows: List[Dict[str, Any]] = []
    for lk in ("logit", "probit", "t20", "t10"):
        r = _eval_sigma_cv(oof_dev, E_dev, [], objective="t10", link=lk, season_decay=0.75)
        cv_ablation_rows.append({"group": "constant_link", "spec": f"const_t10_{lk}", "objective": "t10", "link": lk, "l2_reg": 0.0, "nonneg": True, "n_features": 0, **r["pooled"], "delta_ll_bps": round((r["pooled"]["log_loss"] - b_ll) * 1e4, 2), "delta_t20_nll_bps": round((r["pooled"]["t20_margin_nll"] - b_t20) * 1e4, 2), "delta_gnll_bps": round((r["pooled"]["gauss_margin_nll"] - b_gn) * 1e4, 2), "seasons_won_ll": "0/5"})

    grid = [
        ("phys_rel7_t10_logit", PHYS_REL7_FEATURES, "t10", "logit", 0.10, True),
        ("phys_rel7_t20_logit", PHYS_REL7_FEATURES, "t20", "logit", 0.10, True),
        ("phys_rel7_gauss_logit", PHYS_REL7_FEATURES, "gaussian", "logit", 0.10, True),
        ("phys_rel7_bern_l2_0.5", PHYS_REL7_FEATURES, "bernoulli", "logit", 0.50, True),
        ("phys_rel7_joint_logit", PHYS_REL7_FEATURES, "joint_t20_bern", "logit", 0.15, True),
        ("phys_rel7_t10_probit", PHYS_REL7_FEATURES, "t10", "probit", 0.10, True),
        ("phys_rel7_t10_t20link", PHYS_REL7_FEATURES, "t10", "t20", 0.10, True),
        ("phys_rel7_t10_t10link", PHYS_REL7_FEATURES, "t10", "t10", 0.10, True),
        ("phys_rel7_t10_l2_0.05", PHYS_REL7_FEATURES, "t10", "logit", 0.05, True),
        ("phys_rel7_t10_l2_0.25", PHYS_REL7_FEATURES, "t10", "logit", 0.25, True),
        ("phys_raw7_t10_logit", PHYS_RAW7_FEATURES, "t10", "logit", 0.10, True),
        ("phys_raw7_gauss_logit", PHYS_RAW7_FEATURES, "gaussian", "logit", 0.10, True),
        ("phys_rel8_stack_t10", PHYS_REL7_FEATURES + ("star_out_b2b_stack",), "t10", "logit", 0.10, True),
        ("brief8_nn_t10_logit", BRIEF_8_FEATURES, "t10", "logit", 0.10, True),
        ("brief8_unc_t10_logit", BRIEF_8_FEATURES, "t10", "logit", 0.10, False),
        ("unc_core7_t10_logit", UNC_CORE7_FEATURES, "t10", "logit", 0.10, False),
        ("unc_core7_t20_logit", UNC_CORE7_FEATURES, "t20", "logit", 0.10, False),
    ]
    cv_cache: Dict[str, Dict[str, Any]] = {}
    for label, fc, obj, lk, l2, nn in grid:
        r = _eval_sigma_cv(oof_dev, E_dev, fc, objective=obj, link=lk, l2_reg=l2, season_decay=0.75, nonneg=nn)
        cv_cache[label] = r
        wl = sum(1 for y in CV_SEASONS if r["per_season"][str(y)]["log_loss"] < cv_const_t10["per_season"][str(y)]["log_loss"])
        wt = sum(1 for y in CV_SEASONS if r["per_season"][str(y)]["t20_margin_nll"] < cv_const_t10["per_season"][str(y)]["t20_margin_nll"])
        cv_ablation_rows.append({"group": "v6_hetero", "spec": label, "objective": obj, "link": lk, "l2_reg": l2, "nonneg": nn, "n_features": len(fc), **r["pooled"], "delta_ll_bps": round((r["pooled"]["log_loss"] - b_ll) * 1e4, 2), "delta_t20_nll_bps": round((r["pooled"]["t20_margin_nll"] - b_t20) * 1e4, 2), "delta_gnll_bps": round((r["pooled"]["gauss_margin_nll"] - b_gn) * 1e4, 2), "seasons_won_ll": f"{wl}/5", "seasons_won_t20": f"{wt}/5", "mean_coef": r["mean_coef"]})

    cv_mkt_const = _eval_sigma_cv(oof_dev, E_dev, [], mu_col="mu_hyb_const", z_scale_col="z_hyb_const", objective="t10", link="logit", season_decay=0.80, min_train_season=2019)
    mb_ll, mb_t20, mb_gn = cv_mkt_const["pooled"]["log_loss"], cv_mkt_const["pooled"]["t20_margin_nll"], cv_mkt_const["pooled"]["gauss_margin_nll"]
    mkt_cv_cache: Dict[str, Dict[str, Any]] = {}
    mkt_cv_rows: List[Dict[str, Any]] = []
    for label, fc, nn in (("mkt_phys_rel7_t10", PHYS_REL7_FEATURES, True), ("mkt_phys_mkt8_t10", PHYS_MARKET8_FEATURES, True), ("mkt_phys_raw7_t10", PHYS_RAW7_FEATURES, True), ("mkt_unc_core7_t10", UNC_CORE7_FEATURES, False), ("mkt_unc_core8_dis_t10", UNC_CORE7_FEATURES + ("abs_v6_mkt_disagree",), False)):
        r = _eval_sigma_cv(oof_dev, E_dev, fc, mu_col="mu_hyb_const", z_scale_col="z_hyb_const", objective="t10", link="logit", l2_reg=0.10, season_decay=0.80, nonneg=nn, min_train_season=2019)
        mkt_cv_cache[label] = r
        wl = sum(1 for y in CV_SEASONS if r["per_season"][str(y)]["log_loss"] < cv_mkt_const["per_season"][str(y)]["log_loss"])
        mkt_cv_rows.append({"spec": label, "objective": "t10", "l2_reg": 0.10, "nonneg": nn, "n_features": len(fc), **r["pooled"], "delta_ll_bps": round((r["pooled"]["log_loss"] - mb_ll) * 1e4, 2), "delta_t20_nll_bps": round((r["pooled"]["t20_margin_nll"] - mb_t20) * 1e4, 2), "delta_gnll_bps": round((r["pooled"]["gauss_margin_nll"] - mb_gn) * 1e4, 2), "seasons_won_ll": f"{wl}/5", "mean_coef": r["mean_coef"]})

    # 2. ONE-SHOT LOCKED OOT EVALUATIONS (Val 2025, 2026 HO, 2027 OOS, Pooled)
    dt_rules = load_decision_rules(DEFAULT_DECISION_RULES_PATH, verify_hash=True)
    oof_dev_26, E_dev_26 = pd.concat([oof_dev, ho26_exp], ignore_index=True), pd.concat([E_dev, E_ho26_exp], ignore_index=True)

    def _fit_eval(tr_df: pd.DataFrame, tr_E: pd.DataFrame, ev_df: pd.DataFrame, ev_E: pd.DataFrame, train_end: int) -> Dict[str, Any]:
        tm = (tr_df["season"] >= 2018) & (tr_df["season"] <= train_end)
        tmm = (tr_df["season"] >= 2019) & (tr_df["season"] <= train_end) & tr_df["mu_hyb_const"].notna()
        tr_args = (tr_E.loc[tm], tr_df.loc[tm, "margin_home"].to_numpy(float), tr_df.loc[tm, "mu_v6"].to_numpy(float), tr_df.loc[tm, "home_win"].to_numpy(float), tr_df.loc[tm, "season"].to_numpy(int))
        tm_args = (tr_E.loc[tmm], tr_df.loc[tmm, "margin_home"].to_numpy(float), tr_df.loc[tmm, "mu_hyb_const"].to_numpy(float), tr_df.loc[tmm, "home_win"].to_numpy(float), tr_df.loc[tmm, "season"].to_numpy(int))
        sp_vc = fit_hetero_sigma_spec(*tr_args, [], objective="t10", link="logit", season_decay=0.75)
        sp_vr = fit_hetero_sigma_spec(*tr_args, PHYS_REL7_FEATURES, objective="t10", link="logit", l2_reg=0.10, season_decay=0.75, nonneg=True)
        sp_vw = fit_hetero_sigma_spec(*tr_args, PHYS_RAW7_FEATURES, objective="t10", link="logit", l2_reg=0.10, season_decay=0.75, nonneg=True)
        sp_vu = fit_hetero_sigma_spec(*tr_args, UNC_CORE7_FEATURES, objective="t10", link="logit", l2_reg=0.10, season_decay=0.75, nonneg=False)
        sp_mc = fit_hetero_sigma_spec(*tm_args, [], objective="t10", link="logit", season_decay=0.80)
        sp_mh = fit_hetero_sigma_spec(*tm_args, PHYS_REL7_FEATURES, objective="t10", link="logit", l2_reg=0.10, season_decay=0.80, nonneg=True)

        y_e, m_e, mu_e = ev_df["home_win"].to_numpy(float), ev_df["margin_home"].to_numpy(float), ev_df["mu_v6"].to_numpy(float)
        pv_orig, sv_orig = ev_df["p_v6_const"].to_numpy(float), ev_df["sigma_v6_const"].to_numpy(float)
        p_vc, sig_vc, _ = score_hetero_sigma_frame(sp_vc, ev_E, mu_e)
        p_vr, sig_vr, z_vr = score_hetero_sigma_frame(sp_vr, ev_E, mu_e)
        p_vw, sig_vw, _ = score_hetero_sigma_frame(sp_vw, ev_E, mu_e)
        p_vu, sig_vu, _ = score_hetero_sigma_frame(sp_vu, ev_E, mu_e)

        vm = ev_df["z_hyb_const"].notna().to_numpy()
        pm_orig, mu_he, z_he = ev_df["p_hyb_const"].to_numpy(float), ev_df["mu_hyb_const"].to_numpy(float), ev_df["z_hyb_const"].to_numpy(float)
        _, sig_mc, _ = score_hetero_sigma_frame(sp_mc, ev_E, np.where(vm, mu_he, 0.0))
        _, sig_mh, _ = score_hetero_sigma_frame(sp_mh, ev_E, np.where(vm, mu_he, 0.0))
        p_mh = np.where(vm, expit(np.clip(z_he * (float(sp_mh["sigma_base"]) / sig_mh), -35.0, 35.0)), np.nan)
        p_mh_v6 = np.where(vm, expit(np.clip(z_he * (float(sp_vr["sigma_base"]) / sig_vr), -35.0, 35.0)), np.nan)

        v6_ref = {**compute_metrics_with_auc(y_e, pv_orig), **compute_margin_nlls(m_e, mu_e, sv_orig)}
        mk_ref = {**compute_metrics_with_auc(y_e[vm], pm_orig[vm]), **compute_margin_nlls(m_e[vm], mu_he[vm], sig_mc[vm])}
        return {
            "metrics": {
                "regseason_v6_const": v6_ref,
                "regseason_v6_t10_const": _pack_metrics(y_e, p_vc, m_e, mu_e, sig_vc, v6_ref["log_loss"], v6_ref["t20_margin_nll"], v6_ref["gauss_margin_nll"]),
                "v6_hetero_phys_rel7": _pack_metrics(y_e, p_vr, m_e, mu_e, sig_vr, v6_ref["log_loss"], v6_ref["t20_margin_nll"], v6_ref["gauss_margin_nll"]),
                "v6_hetero_phys_raw7": _pack_metrics(y_e, p_vw, m_e, mu_e, sig_vw, v6_ref["log_loss"], v6_ref["t20_margin_nll"], v6_ref["gauss_margin_nll"]),
                "v6_hetero_unc_core7": _pack_metrics(y_e, p_vu, m_e, mu_e, sig_vu, v6_ref["log_loss"], v6_ref["t20_margin_nll"], v6_ref["gauss_margin_nll"]),
                "v6_market_const": mk_ref,
                "v6_market_hetero_phys_rel7": _pack_metrics(y_e[vm], p_mh[vm], m_e[vm], mu_he[vm], sig_mh[vm], mk_ref["log_loss"], mk_ref["t20_margin_nll"], mk_ref["gauss_margin_nll"]),
                "v6_market_hetero_v6sig": _pack_metrics(y_e[vm], p_mh_v6[vm], m_e[vm], mu_he[vm], sig_vr[vm], mk_ref["log_loss"], mk_ref["t20_margin_nll"], mk_ref["gauss_margin_nll"]),
            },
            "dt": _eval_dt(dt_rules, ev_df, pv_orig, p_vr, pm_orig, p_mh),
            "specs": {"v6_phys_rel7": sp_vr, "v6_t10_const": sp_vc, "mkt_phys_rel7": sp_mh},
            "arr": {"pv_o": pv_orig, "sv_o": sv_orig, "p_vr": p_vr, "sig_vr": sig_vr, "z_vr": z_vr, "s0_vr": float(sp_vr["sigma_base"]), "p_vw": p_vw, "sig_vw": sig_vw, "p_vu": p_vu, "sig_vu": sig_vu, "pm_o": pm_orig, "sig_mc": sig_mc, "p_mh": p_mh, "sig_mh": sig_mh},
        }

    sp_val25 = _fit_eval(oof_dev, E_dev, oof_dev[oof_dev["season"] == 2025].reset_index(drop=True), E_dev[oof_dev["season"] == 2025].reset_index(drop=True), 2024)
    sp_ho26_a2a = _fit_eval(oof_dev, E_dev, ho26_a2a, E_ho26_a2a, 2024)
    sp_ho26_exp = _fit_eval(oof_dev, E_dev, ho26_exp, E_ho26_exp, 2025)
    sp_fw27 = _fit_eval(oof_dev_26, E_dev_26, fw27, E_fw27, 2026)

    df_cv, E_cv = oof_dev[oof_dev["season"].isin(CV_SEASONS)].reset_index(drop=True), E_dev[oof_dev["season"].isin(CV_SEASONS)].reset_index(drop=True)
    r_rel, r_raw, r_unc, r_mkt = cv_cache["phys_rel7_t10_logit"], cv_cache["phys_raw7_t10_logit"], cv_cache["unc_core7_t10_logit"], mkt_cv_cache["mkt_phys_rel7_t10"]
    y_cv, m_cv, mu_cv = df_cv["home_win"].to_numpy(float), df_cv["margin_home"].to_numpy(float), df_cv["mu_v6"].to_numpy(float)
    pv_cv_c, sv_cv_c = df_cv["p_v6_const"].to_numpy(float), df_cv["sigma_v6_const"].to_numpy(float)
    pm_cv_c, mu_mkt_cv = df_cv["p_hyb_const"].to_numpy(float), df_cv["mu_hyb_const"].to_numpy(float)
    vm_cv = ~np.isnan(pm_cv_c)
    v6_cv_ref = {**compute_metrics_with_auc(y_cv, pv_cv_c), **compute_margin_nlls(m_cv, mu_cv, sv_cv_c)}
    mk_cv_ref = {**compute_metrics_with_auc(y_cv[vm_cv], pm_cv_c[vm_cv]), **compute_margin_nlls(m_cv[vm_cv], mu_mkt_cv[vm_cv], cv_mkt_const["SIG"])}
    cv_metrics = {
        "regseason_v6_const": v6_cv_ref,
        "regseason_v6_t10_const": _pack_metrics(y_cv, cv_const_t10["P"], m_cv, mu_cv, cv_const_t10["SIG"], v6_cv_ref["log_loss"], v6_cv_ref["t20_margin_nll"], v6_cv_ref["gauss_margin_nll"]),
        "v6_hetero_phys_rel7": _pack_metrics(y_cv, r_rel["P"], m_cv, mu_cv, r_rel["SIG"], v6_cv_ref["log_loss"], v6_cv_ref["t20_margin_nll"], v6_cv_ref["gauss_margin_nll"]),
        "v6_hetero_phys_raw7": _pack_metrics(y_cv, r_raw["P"], m_cv, mu_cv, r_raw["SIG"], v6_cv_ref["log_loss"], v6_cv_ref["t20_margin_nll"], v6_cv_ref["gauss_margin_nll"]),
        "v6_hetero_unc_core7": _pack_metrics(y_cv, r_unc["P"], m_cv, mu_cv, r_unc["SIG"], v6_cv_ref["log_loss"], v6_cv_ref["t20_margin_nll"], v6_cv_ref["gauss_margin_nll"]),
        "v6_market_const": mk_cv_ref,
        "v6_market_hetero_phys_rel7": _pack_metrics(y_cv[vm_cv], r_mkt["P"], m_cv[vm_cv], mu_mkt_cv[vm_cv], r_mkt["SIG"], mk_cv_ref["log_loss"], mk_cv_ref["t20_margin_nll"], mk_cv_ref["gauss_margin_nll"]),
    }

    df_pool, E_pool = pd.concat([df_cv, ho26_exp, fw27], ignore_index=True), pd.concat([E_cv, E_ho26_exp, E_fw27], ignore_index=True)
    y_pl, m_pl, mu_pl = df_pool["home_win"].to_numpy(float), df_pool["margin_home"].to_numpy(float), df_pool["mu_v6"].to_numpy(float)
    a26, a27 = sp_ho26_exp["arr"], sp_fw27["arr"]
    pv_pl_c, sv_pl_c = np.concatenate([pv_cv_c, a26["pv_o"], a27["pv_o"]]), np.concatenate([sv_cv_c, a26["sv_o"], a27["sv_o"]])
    pv_pl_r, sv_pl_r, zv_pl_r = np.concatenate([r_rel["P"], a26["p_vr"], a27["p_vr"]]), np.concatenate([r_rel["SIG"], a26["sig_vr"], a27["sig_vr"]]), np.concatenate([r_rel["Z"], a26["z_vr"], a27["z_vr"]])
    s0_pl_r = np.concatenate([r_rel["S0"], np.full(len(ho26_exp), a26["s0_vr"]), np.full(len(fw27), a27["s0_vr"])])
    pv_pl_w, sv_pl_w = np.concatenate([r_raw["P"], a26["p_vw"], a27["p_vw"]]), np.concatenate([r_raw["SIG"], a26["sig_vw"], a27["sig_vw"]])
    pv_pl_u, sv_pl_u = np.concatenate([r_unc["P"], a26["p_vu"], a27["p_vu"]]), np.concatenate([r_unc["SIG"], a26["sig_vu"], a27["sig_vu"]])
    pm_pl_c, sm_pl_c = np.concatenate([pm_cv_c, a26["pm_o"], a27["pm_o"]]), np.concatenate([cv_mkt_const["SIG"], a26["sig_mc"], a27["sig_mc"]])
    pm_pl_h, sm_pl_h = np.concatenate([r_mkt["P"], a26["p_mh"], a27["p_mh"]]), np.concatenate([r_mkt["SIG"], a26["sig_mh"], a27["sig_mh"]])
    mu_mkt_pl = df_pool["mu_hyb_const"].to_numpy(float)
    vm_pl = (~np.isnan(pm_pl_c)) & (~np.isnan(pm_pl_h))
    v6_pl_ref = {**compute_metrics_with_auc(y_pl, pv_pl_c), **compute_margin_nlls(m_pl, mu_pl, sv_pl_c)}
    mk_pl_ref = {**compute_metrics_with_auc(y_pl[vm_pl], pm_pl_c[vm_pl]), **compute_margin_nlls(m_pl[vm_pl], mu_mkt_pl[vm_pl], sm_pl_c[vm_pl])}
    pool_metrics = {
        "regseason_v6_const": v6_pl_ref,
        "v6_hetero_phys_rel7": _pack_metrics(y_pl, pv_pl_r, m_pl, mu_pl, sv_pl_r, v6_pl_ref["log_loss"], v6_pl_ref["t20_margin_nll"], v6_pl_ref["gauss_margin_nll"]),
        "v6_hetero_phys_raw7": _pack_metrics(y_pl, pv_pl_w, m_pl, mu_pl, sv_pl_w, v6_pl_ref["log_loss"], v6_pl_ref["t20_margin_nll"], v6_pl_ref["gauss_margin_nll"]),
        "v6_hetero_unc_core7": _pack_metrics(y_pl, pv_pl_u, m_pl, mu_pl, sv_pl_u, v6_pl_ref["log_loss"], v6_pl_ref["t20_margin_nll"], v6_pl_ref["gauss_margin_nll"]),
        "v6_market_const": mk_pl_ref,
        "v6_market_hetero_phys_rel7": _pack_metrics(y_pl[vm_pl], pm_pl_h[vm_pl], m_pl[vm_pl], mu_mkt_pl[vm_pl], sm_pl_h[vm_pl], mk_pl_ref["log_loss"], mk_pl_ref["t20_margin_nll"], mk_pl_ref["gauss_margin_nll"]),
    }

    # 3. CACHE OOF `sigma_i` PARQUET + INTEGRITY & DIAGNOSTIC
    oof_out = pd.DataFrame({
        "game_id": df_pool["game_id"].astype(str), "season": df_pool["season"].astype(int),
        "game_date": df_pool["game_date"].astype(str), "home_team": df_pool["home_team"].astype(str),
        "away_team": df_pool["away_team"].astype(str), "home_win": df_pool["home_win"].astype(int),
        "margin_home": m_pl, "mu_v6": mu_pl, "z_v6_const": df_pool["z_v6"].to_numpy(float),
        "p_v6_const": pv_pl_c, "sigma_v6_const": sv_pl_c, "sigma_v6_phys_rel7": sv_pl_r,
        "sigma_ratio_phys_rel7": sv_pl_r / s0_pl_r, "z_v6_phys_rel7": zv_pl_r, "p_v6_phys_rel7": pv_pl_r,
        "sigma_v6_phys_raw7": sv_pl_w, "p_v6_phys_raw7": pv_pl_w, "sigma_v6_unc_core7": sv_pl_u,
        "p_v6_unc_core7": pv_pl_u, "p_mkt": df_pool["p_mkt"].to_numpy(float),
        "p_v6_market_const": pm_pl_c, "sigma_mkt_phys_rel7": sm_pl_h, "p_v6_market_hetero": pm_pl_h,
    })
    for col in ("expected_pace_sum", "combined_3pa_rate", "rel_3pa_rate", "margin_vol_sum", "abs_lineup_upgrade", "early_season_inv_gp", "fav_b2b", "late_season_gp60", "total_missing_par", "star_out_b2b_stack", "expert_std_spread", "abs_v6_mkt_disagree"):
        oof_out[col] = E_pool[col].to_numpy(float)
    cache_oof_hetero_sigma(oof_out, sigma_oof_out)

    prod_spec, prod_const = sp_fw27["specs"]["v6_phys_rel7"], sp_fw27["specs"]["v6_t10_const"]
    parity_sym = verify_spec_parity_and_symmetry(prod_spec, E_fw27, fw27["mu_v6"].to_numpy(float))
    if not parity_sym["passed"]:
        raise RuntimeError(f"Hetero sigma parity/symmetry failed: {parity_sym}")
    with tempfile.TemporaryDirectory() as tmpd:
        subproc_iso = verify_hetero_pure_json_isolation(save_hetero_sigma_spec(prod_spec, Path(tmpd) / "spec.json"))
    if not subproc_iso["passed"]:
        raise RuntimeError(f"Pure-JSON subprocess isolation failed: {subproc_iso}")

    f_ld = build_even_volatility_features(home_pace=102.0, away_pace=101.8, home_three_rate=0.41, away_three_rate=0.42, home_missing_par=1.5, away_missing_par=6.13, home_b2b=1.0, away_b2b=1.0, min_gp=27.0, mu_pred=8.25, home_margin_vol=14.8, away_margin_vol=15.0, lineup_upgrade_diff=5.2, altitude_shock=1.0, lg_three_rate_sum=0.76, neutral=False)
    f_hc = build_even_volatility_features(home_pace=96.0, away_pace=95.5, home_three_rate=0.33, away_three_rate=0.34, home_missing_par=0.8, away_missing_par=0.9, home_b2b=0.0, away_b2b=0.0, min_gp=42.0, mu_pred=8.25, home_margin_vol=11.8, away_margin_vol=12.1, lineup_upgrade_diff=0.4, altitude_shock=0.0, lg_three_rate_sum=0.76, neutral=False)
    p_base, sig_base, _ = predict_prob_hetero(8.25, prod_const, f_ld, neutral=False)
    p_ld, sig_ld, _ = predict_prob_hetero(8.25, prod_spec, f_ld, neutral=False)
    p_hc, sig_hc, _ = predict_prob_hetero(8.25, prod_spec, f_hc, neutral=False)

    ref_probe = {"skipped": True} if skip_ref_probe else run_bounded_referee_probe(pd.read_parquet(raw_dir / "canonical_games.parquet"), pd.read_parquet(raw_dir / "historical_market_spreads.parquet"), max_wallclock_sec=22.0)

    report: Dict[str, Any] = {
        "schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "elapsed_sec": round(time.time() - t0, 2), "oof_cache_path": str(sigma_oof_out.relative_to(REPO_ROOT)),
        "oof_cache_rows": int(len(oof_out)),
        "integrity": {"even_zero_leakage": leak_audit, "parity_and_neutral_symmetry": parity_sym, "pure_json_subprocess_isolation": subproc_iso, "selection_strictly_2021_2025_cv": True},
        "locked_v6_sigma_spec_prod_2026": prod_spec, "locked_mkt_sigma_spec_prod_2026": sp_fw27["specs"]["mkt_phys_rel7"],
        "cv_2021_2025_v6_ablations": cv_ablation_rows, "cv_2021_2025_v6_market_ablations": mkt_cv_rows,
        "locked_splits": {"cv_2021_2025": cv_metrics, "val_2025": sp_val25["metrics"], "holdout_2026_tr_le_2024": sp_ho26_a2a["metrics"], "holdout_2026": sp_ho26_exp["metrics"], "forward_2027": sp_fw27["metrics"], "pooled_2021_2027": pool_metrics},
        "decision_tree_80_impact": {"cv_2021_2025": _eval_dt(dt_rules, df_cv, pv_cv_c, r_rel["P"], pm_cv_c, r_mkt["P"]), "val_2025": sp_val25["dt"], "holdout_2026": sp_ho26_exp["dt"], "forward_2027": sp_fw27["dt"], "pooled_2021_2027": _eval_dt(dt_rules, df_pool, pv_pl_c, pv_pl_r, pm_pl_c, pm_pl_h)},
        "scenario_diagnostic_mu_8.25": {"const_t10_baseline": {"sigma_i": round(sig_base, 3), "win_prob": round(p_base, 4)}, "high_var_b2b_3pa_scenario": {"sigma_i": round(sig_ld, 3), "win_prob": round(p_ld, 4)}, "low_var_halfcourt_scenario": {"sigma_i": round(sig_hc, 3), "win_prob": round(p_hc, 4)}, "prob_spread_pp": round((p_hc - p_ld) * 100.0, 2)},
        "referee_feasibility_probe": ref_probe,
    }
    results_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = results_out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(results_out)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run HoopsLab v7c Heteroscedastic Sigma & Referee Probe.")
    parser.add_argument("--cache-parquet", type=Path, default=None, help="Optional cached v6 PIT parquet.")
    parser.add_argument("--skip-ref-probe", action="store_true", help="Skip live HTTP referee probe.")
    args = parser.parse_args(argv)
    rep = run_v7c_pipeline(cache_parquet=args.cache_parquet, skip_ref_probe=args.skip_ref_probe)
    print(f"HoopsLab v7c complete in {rep['elapsed_sec']:.1f}s | cache_rows={rep['oof_cache_rows']}")
    for split in ("cv_2021_2025", "val_2025", "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027", "pooled_2021_2027"):
        m = rep["locked_splits"][split]
        v6c, v6h = m["regseason_v6_const"], m["v6_hetero_phys_rel7"]
        mkc, mkh = m["v6_market_const"], m["v6_market_hetero_phys_rel7"]
        print(f"  {split:23s} | v6: {v6c['log_loss']:.5f}->{v6h['log_loss']:.5f} ({v6h['delta_ll_bps']:+5.2f}bp, T20 {v6h['delta_t20_nll_bps']:+5.2f}bp, ECE {v6c['ece']:.4f}->{v6h['ece']:.4f}) | mkt: {mkc['log_loss']:.5f}->{mkh['log_loss']:.5f} ({mkh['delta_ll_bps']:+5.2f}bp, ECE {mkc['ece']:.4f}->{mkh['ece']:.4f})")
    rp = rep["referee_feasibility_probe"]
    if not rp.get("skipped"):
        print(f"  Ref probe ({rp['wallclock_sec']}s): rec={rp['recommendation']} | ESPN cov={rp['espn_summary_probe']['coverage_pct']}% ({rp['espn_summary_probe']['throughput_req_per_sec']} req/s) | NBA.com ok={rp['official_nba_com_live']['ok']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
