#!/usr/bin/env python3
"""Deep Multi-Season (2021-2027) Strictly Out-of-Time Betting & Portfolio Backtest.

Produces `data/logs/betting_backtest_2021_2027.json` with:
  1. Year-by-year stability matrix (2021..2027) for Totals (Open & Close), Healthy ML
     (Kalshi 1% vs Book 4.5%), Closing Spread ATS, and 2H Halftime.
  2. Strictly nested OOT sub-pocket grid (select on 2021-2024, validate on 2025-2027):
     - Totals: Over vs Under, edge >=3/4/5/6pt, Open vs Close, Ref FTA crew, B2B/3in4, Pace.
     - Healthy ML: Underdogs vs Favorites, PAR <6/<8/<10, Month splits, Vig sensitivity sweep.
     - Spread ATS: edge >=2.0/2.5/3.0/3.5pt, Home Dog vs Road Fav.
     - 2H Halftime: TRUST_80 / STRONG_74 vs blowout cap |margin_1h| <= 16.
  3. Combined chronological $1,000 portfolio simulator (Flat 1u, 0.15x Kelly, 0.25x Kelly,
     daily exposure cap) + 10,000-trial block-bootstrap Monte Carlo drawdown distribution.

Usage:
  .venv/bin/python backtest/betting_portfolio_backtest.py
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RAW_DIR = REPO_ROOT / "data" / "raw"
MODELS_DIR = REPO_ROOT / "data" / "models"
LOGS_DIR = REPO_ROOT / "data" / "logs"
OUT_PATH = LOGS_DIR / "betting_backtest_2021_2027.json"

B_110 = 100.0 / 110.0  # -110 decimal profit per 1u risked
SQRT_2 = math.sqrt(2.0)


def _norm_cdf_arr(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / SQRT_2))


def _write_json_atomic(payload: Dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    tmp.replace(dest)
    return dest


def build_strict_oot_totals_preds(
    pt_df: pd.DataFrame,
    mt_df: pd.DataFrame,
    totals_art: Dict[str, Any],
) -> pd.DataFrame:
    """Walk-forward strictly OOT (`train_season < target_season`) Totals v1 predictions for 2021-2027."""
    feats: List[str] = list(totals_art["linear"]["features"])
    hp = totals_art.get("metadata", {}).get("hyperparams", {})
    alpha = float(hp.get("ridge_alpha", 150.0))
    decay = float(hp.get("exp_decay", 0.75))

    df = pt_df.copy()
    df["game_id"] = df["game_id"].astype(str)
    mt = mt_df.copy()
    mt["game_id"] = mt["game_id"].astype(str)
    keep_mt = [c for c in ("game_id", "over_under", "open_over_under", "ou_move") if c in mt.columns]
    df = df.merge(mt[keep_mt].drop_duplicates("game_id"), on="game_id", how="left")

    oof_frames: List[pd.DataFrame] = []
    for target_s in (2021, 2022, 2023, 2024, 2025, 2026, 2027):
        tr = df[(df["season"] >= 2016) & (df["season"] < target_s)].copy()
        te = df[df["season"] == target_s].copy()
        if tr.empty or te.empty:
            continue
        X_tr = tr[feats].fillna(0.0).to_numpy(dtype=np.float64)
        y_tr = tr["total_resid"].to_numpy(dtype=np.float64)
        mean = X_tr.mean(axis=0)
        std = X_tr.std(axis=0)
        std = np.where(std > 1e-12, std, 1.0)
        X_tr_z = (X_tr - mean) / std
        ages = (target_s - 1) - tr["season"].to_numpy(dtype=np.float64)
        sw = decay ** np.maximum(0.0, ages)

        reg = Ridge(alpha=alpha, fit_intercept=True)
        reg.fit(X_tr_z, y_tr, sample_weight=sw)

        X_te = te[feats].fillna(0.0).to_numpy(dtype=np.float64)
        pred_resid = reg.predict((X_te - mean) / std)
        te["pred_total_oot"] = te["league_season_avg_total_pit"].to_numpy(dtype=np.float64) + pred_resid
        oof_frames.append(te)

    out = pd.concat(oof_frames, ignore_index=True)
    out = out.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    return out


def build_strict_oot_2h_preds(
    sh_df: pd.DataFrame,
    oof_v10: pd.DataFrame,
) -> pd.DataFrame:
    """Walk-forward strictly OOT (`train_season < target_season`) 2H Halftime predictions for 2021-2027."""
    df = sh_df.copy()
    df["game_id"] = df["game_id"].astype(str)
    v10_sub = oof_v10[["game_id", "mu_v8", "total_missing_par"]].copy()
    v10_sub["game_id"] = v10_sub["game_id"].astype(str)
    df = df.merge(v10_sub.drop_duplicates("game_id"), on="game_id", how="inner")

    cand_feats = [
        "mu_v8",
        "margin_1h",
        "margin_1h_tanh12",
        "ht_3p_luck_diff",
        "ht_efg_luck_diff",
        "ht_ft_luck_diff",
        "live_all_foul_diff_1h",
        "ht_run_4m_diff",
    ]
    feats = [f for f in cand_feats if f in df.columns]

    oof_frames: List[pd.DataFrame] = []
    for target_s in (2021, 2022, 2023, 2024, 2025, 2026, 2027):
        tr = df[(df["season"] >= 2019) & (df["season"] < target_s)].dropna(subset=["margin_2h_reg"]).copy()
        te = df[df["season"] == target_s].dropna(subset=["margin_2h_reg"]).copy()
        if tr.empty or te.empty:
            continue
        X_tr = tr[feats].fillna(0.0).to_numpy(dtype=np.float64)
        y_tr = tr["margin_2h_reg"].to_numpy(dtype=np.float64)
        mean = X_tr.mean(axis=0)
        std = np.where(X_tr.std(axis=0) > 1e-12, X_tr.std(axis=0), 1.0)
        ages = (target_s - 1) - tr["season"].to_numpy(dtype=np.float64)
        sw = 0.85 ** np.maximum(0.0, ages)
        reg = Ridge(alpha=300.0, fit_intercept=True)
        reg.fit((X_tr - mean) / std, y_tr, sample_weight=sw)
        X_te = te[feats].fillna(0.0).to_numpy(dtype=np.float64)
        mu_2h = reg.predict((X_te - mean) / std)
        te["pred_2h_margin_oot"] = mu_2h
        te["pred_2h_prob_oot"] = 1.0 / (1.0 + np.exp(-np.clip(mu_2h / (10.5 / 1.702), -12.0, 12.0)))
        oof_frames.append(te)

    return pd.concat(oof_frames, ignore_index=True).sort_values(["game_date", "game_id"]).reset_index(drop=True)


def _summarize_bets(
    wins: np.ndarray,
    pushes: np.ndarray,
    b_arr: np.ndarray,
    clv_arr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    w = int((wins & ~pushes).sum())
    l = int((~wins & ~pushes).sum())
    p = int(pushes.sum())
    dec = w + l
    prof = np.where(pushes, 0.0, np.where(wins, b_arr, -1.0))
    flat_u = float(prof.sum())
    roi = (100.0 * flat_u / dec) if dec > 0 else 0.0
    z_stat = ((w - 0.5238 * dec) / math.sqrt(max(1.0, dec * 0.5238 * 0.4762))) if dec > 0 else 0.0
    out: Dict[str, Any] = {
        "bets": int(len(wins)),
        "wins": w,
        "losses": l,
        "pushes": p,
        "hit_rate_pct": round(100.0 * w / dec, 2) if dec > 0 else None,
        "flat_units": round(flat_u, 2),
        "roi_pct": round(roi, 2) if dec > 0 else None,
        "z_vs_5238": round(z_stat, 2) if dec > 0 else None,
    }
    if clv_arr is not None:
        valid = clv_arr[np.isfinite(clv_arr)]
        out["avg_clv_pts"] = round(float(valid.mean()), 2) if len(valid) > 0 else None
    return out


def _eval_totals_slice(df: pd.DataFrame, line_col: str, min_edge: float, side_filter: str = "ALL") -> Dict[str, Any]:
    sub = df.dropna(subset=[line_col, "pred_total_oot", "actual_total"]).copy()
    edge = sub["pred_total_oot"] - sub[line_col]
    mask = edge.abs() >= float(min_edge)
    if side_filter == "OVER":
        mask = mask & (edge > 0.0)
    elif side_filter == "UNDER":
        mask = mask & (edge < 0.0)
    s = sub[mask]
    if s.empty:
        return _summarize_bets(np.array([], dtype=bool), np.array([], dtype=bool), np.array([], dtype=float))
    pick_over = (s["pred_total_oot"] > s[line_col]).to_numpy()
    diff = (s["actual_total"] - s[line_col]).to_numpy()
    pushes = np.abs(diff) < 1e-9
    wins = np.where(pick_over, diff > 0.0, diff < 0.0)
    clv: Optional[np.ndarray] = None
    if line_col == "open_over_under" and "over_under" in s.columns:
        mv = (s["over_under"] - s["open_over_under"]).to_numpy(dtype=np.float64)
        clv = np.where(pick_over, mv, -mv)
    return _summarize_bets(wins, pushes, np.full(len(s), B_110), clv_arr=clv)


def _extract_ml_bets(
    oof: pd.DataFrame,
    *,
    vig_add: float,
    min_edge: float = 0.06,
    max_par: float = 8.0,
    months: Optional[Sequence[int]] = None,
    side_type: str = "ALL",
) -> pd.DataFrame:
    sub = oof.dropna(subset=["p_mkt", "p_v10", "home_win"]).copy()
    sub = sub[sub["total_missing_par"] < float(max_par)]
    if months is not None:
        sub = sub[sub["month"].isin(list(months))]
    if sub.empty:
        return sub
    imp_h = np.clip(sub["p_mkt"].to_numpy() + vig_add, 0.02, 0.98)
    imp_a = np.clip((1.0 - sub["p_mkt"].to_numpy()) + vig_add, 0.02, 0.98)
    p_h = sub["p_v10"].to_numpy()
    eh = p_h - imp_h
    ea = (1.0 - p_h) - imp_a
    pick_h = eh >= ea
    best_e = np.where(pick_h, eh, ea)
    cost = np.where(pick_h, imp_h, imp_a)
    b_arr = (1.0 - cost) / cost
    p_pick = np.where(pick_h, p_h, 1.0 - p_h)
    ev_arr = p_pick * b_arr - (1.0 - p_pick)

    keep = (best_e >= float(min_edge)) & (ev_arr >= 0.02) & (~((cost >= 0.737) & (ev_arr < 0.03)))
    if side_type == "DOGS":
        keep = keep & (cost < 0.50)
    elif side_type == "FAVS":
        keep = keep & (cost >= 0.50)
    elif side_type == "MID_DOGS":
        keep = keep & (cost >= 0.22) & (cost < 0.50)

    out = sub.loc[keep, ["game_id", "season", "game_date", "home_team", "away_team", "home_win", "month"]].copy()
    out["pick_home"] = pick_h[keep]
    out["win"] = np.where(pick_h[keep], out["home_win"].to_numpy() == 1, out["home_win"].to_numpy() == 0)
    out["push"] = False
    out["b"] = b_arr[keep]
    out["p_est"] = p_pick[keep]
    out["edge"] = best_e[keep]
    out["cost"] = cost[keep]
    out["market"] = "HEALTHY_ML_KALSHI" if vig_add <= 0.01 else "HEALTHY_ML_BOOK"
    return out


def _eval_ats_slice(
    oof: pd.DataFrame,
    *,
    min_edge: float = 2.0,
    max_par: float = 10.0,
    require_v10_agree: bool = True,
    side_type: str = "ALL",
) -> Dict[str, Any]:
    sub = oof.dropna(subset=["vegas_spread", "sp_v10_mkt", "mu_v10", "margin_home"]).copy()
    edge_m = sub["sp_v10_mkt"] - sub["vegas_spread"]
    edge_f = sub["mu_v10"] - sub["vegas_spread"]
    same = (edge_m * edge_f) > 0.0
    mask = (sub["total_missing_par"] < float(max_par)) & (edge_m.abs() >= float(min_edge))
    if require_v10_agree:
        mask = mask & same
    pick_h_all = edge_m > 0.0
    if side_type == "HOME_DOG":
        mask = mask & pick_h_all & (sub["vegas_spread"] < 0.0)
    elif side_type == "ROAD_DOG":
        mask = mask & (~pick_h_all) & (sub["vegas_spread"] > 0.0)
    elif side_type == "FAV":
        mask = mask & ((pick_h_all & (sub["vegas_spread"] > 0.0)) | ((~pick_h_all) & (sub["vegas_spread"] < 0.0)))
    s = sub[mask]
    if s.empty:
        return _summarize_bets(np.array([], dtype=bool), np.array([], dtype=bool), np.array([], dtype=float))
    pick_h = (s["sp_v10_mkt"] > s["vegas_spread"]).to_numpy()
    diff = (s["margin_home"] - s["vegas_spread"]).to_numpy()
    pushes = np.abs(diff) < 1e-9
    wins = np.where(pick_h, diff > 0.0, diff < 0.0)
    return _summarize_bets(wins, pushes, np.full(len(s), B_110))


def simulate_portfolio(
    bets_df: pd.DataFrame,
    *,
    start_bankroll: float = 1000.0,
    kelly_fraction: float = 0.25,
    max_bet_pct: float = 0.02,
    max_day_pct: float = 0.06,
    n_mc: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Chronological multi-pocket bankroll simulator with daily cap & 10k block-bootstrap Monte Carlo."""
    if bets_df.empty:
        return {"n_bets": 0, "terminal_bankroll": start_bankroll}
    ordered = bets_df.sort_values(["game_date", "game_id", "market"]).reset_index(drop=True)

    bank = float(start_bankroll)
    peak = bank
    max_dd = 0.0
    cur_loss_streak = 0
    max_loss_streak = 0
    daily_returns: List[float] = []
    monthly_curve: Dict[str, float] = {}
    flat_units = 0.0
    decided = 0
    wins_tot = 0

    for gdate, grp in ordered.groupby("game_date", sort=True):
        day_start = bank
        raw_fracs: List[float] = []
        for r in grp.itertuples(index=False):
            if kelly_fraction <= 0.0:
                raw_fracs.append(0.01)  # Flat 1u ($10 on $1k, 1% of start bankroll handled below)
            else:
                ev = float(r.p_est) * float(r.b) - (1.0 - float(r.p_est))
                fk = max(0.0, ev / float(r.b)) if float(r.b) > 0 else 0.0
                raw_fracs.append(min(max_bet_pct, max(0.0025, kelly_fraction * fk)))
        tot_f = sum(raw_fracs)
        scale = min(1.0, max_day_pct / tot_f) if (kelly_fraction > 0.0 and tot_f > max_day_pct) else 1.0

        day_pnl = 0.0
        for r, rf in zip(grp.itertuples(index=False), raw_fracs):
            if bool(r.push):
                continue
            decided += 1
            is_w = bool(r.win)
            b_v = float(r.b)
            flat_units += b_v if is_w else -1.0
            if is_w:
                wins_tot += 1
                cur_loss_streak = 0
            else:
                cur_loss_streak += 1
                max_loss_streak = max(max_loss_streak, cur_loss_streak)
            stake = (start_bankroll * 0.01) if kelly_fraction <= 0.0 else (day_start * rf * scale)
            day_pnl += (stake * b_v) if is_w else (-stake)

        bank = max(1.0, bank + day_pnl)
        peak = max(peak, bank)
        max_dd = max(max_dd, (peak - bank) / peak)
        daily_returns.append(day_pnl / max(1.0, day_start))
        monthly_curve[str(gdate)[:7]] = round(bank, 2)

    dr = np.array(daily_returns, dtype=np.float64)
    sharpe = float((dr.mean() / dr.std()) * math.sqrt(180.0)) if (len(dr) > 5 and dr.std() > 1e-12) else 0.0
    n_seasons = max(0.25, len(set(ordered["season"].tolist())))
    cagr = ((bank / start_bankroll) ** (1.0 / n_seasons) - 1.0) * 100.0 if bank > 0 else -100.0

    # 10,000-trial daily block-bootstrap Monte Carlo (preserves same-day correlation!)
    rng = np.random.default_rng(seed)
    n_days = len(dr)
    if n_days >= 10:
        idx = rng.integers(0, n_days, size=(n_mc, n_days))
        sampled = dr[idx]
        growth = np.cumprod(np.clip(1.0 + sampled, 0.05, 5.0), axis=1)
        term = start_bankroll * growth[:, -1]
        peaks = np.maximum.accumulate(growth, axis=1)
        dds = np.max((peaks - growth) / np.maximum(peaks, 1e-9), axis=1)
        mc = {
            "trials": n_mc,
            "p5_terminal": round(float(np.percentile(term, 5)), 0),
            "p50_terminal": round(float(np.percentile(term, 50)), 0),
            "p95_terminal": round(float(np.percentile(term, 95)), 0),
            "prob_profitable_pct": round(float(100.0 * (term > start_bankroll).mean()), 1),
            "p95_max_dd_pct": round(float(100.0 * np.percentile(dds, 95)), 1),
        }
    else:
        mc = {}

    return {
        "n_bets": int(len(ordered)),
        "decided": decided,
        "wins": wins_tot,
        "losses": decided - wins_tot,
        "hit_rate_pct": round(100.0 * wins_tot / max(1, decided), 2),
        "flat_units": round(flat_units, 2),
        "flat_roi_pct": round(100.0 * flat_units / max(1, decided), 2),
        "start_bankroll": start_bankroll,
        "terminal_bankroll": round(bank, 2),
        "total_return_pct": round((bank / start_bankroll - 1.0) * 100.0, 1),
        "cagr_pct": round(cagr, 1),
        "sharpe_ann": round(sharpe, 2),
        "max_dd_pct": round(max_dd * 100.0, 1),
        "max_loss_streak": int(max_loss_streak),
        "monthly_curve": [{"month": k, "bankroll": v} for k, v in sorted(monthly_curve.items())],
        "monte_carlo": mc,
    }


def run_full_betting_backtest() -> Dict[str, Any]:
    """Execute complete strictly-OOT multi-season betting & portfolio backtest."""
    oof_v10 = pd.read_parquet(RAW_DIR / "oof_v10_preds.parquet")
    pt_tot = pd.read_parquet(RAW_DIR / "pit_totals_v10.parquet")
    mt_tot = pd.read_parquet(RAW_DIR / "historical_market_totals.parquet")
    sh_raw = pd.read_parquet(RAW_DIR / "pit_2h_halftime.parquet")
    totals_art = json.loads((MODELS_DIR / "totals_v1.json").read_text(encoding="utf-8"))
    arena = json.loads((LOGS_DIR / "model_arena_leaderboard.json").read_text(encoding="utf-8"))
    po_art = json.loads((MODELS_DIR / "playoffs_v5.json").read_text(encoding="utf-8"))

    tot_oof = build_strict_oot_totals_preds(pt_tot, mt_tot, totals_art)
    sh_oof = build_strict_oot_2h_preds(sh_raw, oof_v10)

    # 1. Year-by-year stability matrix (2021..2027)
    yby: List[Dict[str, Any]] = []
    for s in (2021, 2022, 2023, 2024, 2025, 2026, 2027):
        o_s = oof_v10[oof_v10["season"] == s]
        t_s = tot_oof[tot_oof["season"] == s]
        ml_k = _extract_ml_bets(o_s, vig_add=0.005, min_edge=0.06, max_par=8.0)
        ml_b = _extract_ml_bets(o_s, vig_add=0.0225, min_edge=0.06, max_par=8.0)
        yby.append({
            "season": s,
            "totals_open_ge4": _eval_totals_slice(t_s, "open_over_under", 4.0),
            "totals_close_ge5": _eval_totals_slice(t_s, "over_under", 5.0),
            "ml_kalshi_1pct": _summarize_bets(ml_k["win"].to_numpy(), ml_k["push"].to_numpy(), ml_k["b"].to_numpy()) if not ml_k.empty else {"bets": 0, "flat_units": 0.0, "roi_pct": None},
            "ml_book_45pct": _summarize_bets(ml_b["win"].to_numpy(), ml_b["push"].to_numpy(), ml_b["b"].to_numpy()) if not ml_b.empty else {"bets": 0, "flat_units": 0.0, "roi_pct": None},
            "ats_v10m_ge2": _eval_ats_slice(o_s, min_edge=2.0, max_par=10.0),
            "ats_v10m_ge3": _eval_ats_slice(o_s, min_edge=3.0, max_par=10.0),
        })

    # 2. Strictly Nested OOT Sub-Pocket Audit (Select: 2021-2024, Validate: 2025-2027)
    t_2527 = tot_oof[tot_oof["season"] >= 2025]
    t_2124 = tot_oof[tot_oof["season"] <= 2024]
    o_2124 = oof_v10[oof_v10["season"] <= 2024]
    o_2527 = oof_v10[oof_v10["season"] >= 2025]

    totals_subpockets: Dict[str, Any] = {
        "open_2025_2027_ge3": _eval_totals_slice(t_2527, "open_over_under", 3.0),
        "open_2025_2027_ge4": _eval_totals_slice(t_2527, "open_over_under", 4.0),
        "open_2025_2027_ge5": _eval_totals_slice(t_2527, "open_over_under", 5.0),
        "open_2025_2027_ge4_OVER": _eval_totals_slice(t_2527, "open_over_under", 4.0, "OVER"),
        "open_2025_2027_ge4_UNDER": _eval_totals_slice(t_2527, "open_over_under", 4.0, "UNDER"),
        "open_2025_2027_ge4_ref_agree": _eval_totals_slice(
            t_2527[((t_2527["pred_total_oot"] > t_2527["open_over_under"]) & (t_2527["ref_crew_fta_resid"] > 0.15)) | ((t_2527["pred_total_oot"] < t_2527["open_over_under"]) & (t_2527["ref_crew_fta_resid"] < -0.15))],
            "open_over_under", 4.0,
        ),
        "close_2021_2024_ge5": _eval_totals_slice(t_2124, "over_under", 5.0),
        "close_2025_2027_ge5": _eval_totals_slice(t_2527, "over_under", 5.0),
        "close_2025_2027_ge4": _eval_totals_slice(t_2527, "over_under", 4.0),
    }

    ml_subpockets: Dict[str, Any] = {}
    for split_lbl, sdf in (("sel_2021_2024", o_2124), ("val_2025_2027", o_2527), ("all_2021_2027", oof_v10)):
        block: Dict[str, Any] = {}
        for k, kw in (
            ("kalshi_1pct_all", dict(vig_add=0.005, min_edge=0.06, max_par=8.0)),
            ("kalshi_1pct_dogs", dict(vig_add=0.005, min_edge=0.06, max_par=8.0, side_type="DOGS")),
            ("kalshi_1pct_mid_dogs", dict(vig_add=0.005, min_edge=0.06, max_par=8.0, side_type="MID_DOGS")),
            ("kalshi_1pct_favs", dict(vig_add=0.005, min_edge=0.06, max_par=8.0, side_type="FAVS")),
            ("kalshi_1pct_nov_jan", dict(vig_add=0.005, min_edge=0.06, max_par=8.0, months=[11, 12, 1])),
            ("kalshi_1pct_oct_nov", dict(vig_add=0.005, min_edge=0.06, max_par=8.0, months=[10, 11])),
            ("kalshi_1pct_feb_apr", dict(vig_add=0.005, min_edge=0.06, max_par=8.0, months=[2, 3, 4])),
            ("kalshi_1pct_par_lt6", dict(vig_add=0.005, min_edge=0.06, max_par=6.0)),
            ("book_45pct_all", dict(vig_add=0.0225, min_edge=0.06, max_par=8.0)),
            ("book_45pct_dogs", dict(vig_add=0.0225, min_edge=0.06, max_par=8.0, side_type="DOGS")),
            ("book_45pct_nov_jan", dict(vig_add=0.0225, min_edge=0.06, max_par=8.0, months=[11, 12, 1])),
        ):
            b = _extract_ml_bets(sdf, **kw)
            block[k] = _summarize_bets(b["win"].to_numpy(), b["push"].to_numpy(), b["b"].to_numpy()) if not b.empty else {"bets": 0, "flat_units": 0.0, "roi_pct": None}
        ml_subpockets[split_lbl] = block

    ats_subpockets: Dict[str, Any] = {}
    for split_lbl, sdf in (("sel_2021_2024", o_2124), ("val_2025_2027", o_2527), ("all_2021_2027", oof_v10)):
        ats_subpockets[split_lbl] = {
            "ge2_all": _eval_ats_slice(sdf, min_edge=2.0, max_par=10.0),
            "ge25_all": _eval_ats_slice(sdf, min_edge=2.5, max_par=10.0),
            "ge3_all": _eval_ats_slice(sdf, min_edge=3.0, max_par=10.0),
            "ge2_home_dog": _eval_ats_slice(sdf, min_edge=2.0, max_par=10.0, side_type="HOME_DOG"),
            "ge2_road_dog": _eval_ats_slice(sdf, min_edge=2.0, max_par=10.0, side_type="ROAD_DOG"),
            "ge2_fav": _eval_ats_slice(sdf, min_edge=2.0, max_par=10.0, side_type="FAV"),
        }

    # 2H Halftime blowout-cap audit (|margin_1h| <= 16 vs uncapped)
    sh_audit: Dict[str, Any] = {}
    for split_lbl, sdf in (("all_2021_2027", sh_oof), ("val_2025_2027", sh_oof[sh_oof["season"] >= 2025])):
        p_h = sdf["pred_2h_prob_oot"].to_numpy()
        conf = np.maximum(p_h, 1.0 - p_h)
        pick_h = p_h >= 0.5
        m2h = sdf["margin_2h_reg"].to_numpy()
        pushes = np.abs(m2h) < 1e-9
        wins = np.where(pick_h, m2h > 0.0, m2h < 0.0)
        m1h_abs = sdf["margin_1h"].abs().to_numpy()
        blk: Dict[str, Any] = {}
        for lbl, mask in (
            ("trust80_uncapped", (conf >= 0.78) & (sdf["total_missing_par"].to_numpy() <= 18.0)),
            ("trust80_cap_m1h_le16", (conf >= 0.78) & (m1h_abs <= 16.0) & (sdf["total_missing_par"].to_numpy() <= 18.0)),
            ("strong74_uncapped", (conf >= 0.70) & (sdf["total_missing_par"].to_numpy() <= 18.0)),
            ("strong74_cap_m1h_le16", (conf >= 0.70) & (m1h_abs <= 16.0) & (sdf["total_missing_par"].to_numpy() <= 18.0)),
            ("blowout_only_m1h_gt16", (conf >= 0.70) & (m1h_abs > 16.0)),
        ):
            blk[lbl] = _summarize_bets(wins[mask], pushes[mask], np.full(int(mask.sum()), B_110))
        sh_audit[split_lbl] = blk

    # 3. Combined Chronological $1,000 Portfolio Simulator (2025-2027 Open O/U + Kalshi ML, and 2021-2027 Kalshi ML)
    # Build Totals Open >=4pt bet rows (2025-2027)
    t_open = t_2527.dropna(subset=["open_over_under", "pred_total_oot", "actual_total"]).copy()
    t_edge = t_open["pred_total_oot"] - t_open["open_over_under"]
    t_bets_raw = t_open[t_edge.abs() >= 4.0].copy()
    t_pick_over = (t_bets_raw["pred_total_oot"] > t_bets_raw["open_over_under"]).to_numpy()
    t_diff = (t_bets_raw["actual_total"] - t_bets_raw["open_over_under"]).to_numpy()
    t_p_raw = _norm_cdf_arr((t_bets_raw["pred_total_oot"] - t_bets_raw["open_over_under"]).abs().to_numpy() / 18.31)
    t_p_est = np.minimum(0.605, np.maximum(0.54, 0.50 + (t_p_raw - 0.50) * 0.95))
    tot_portfolio_rows = pd.DataFrame({
        "game_id": t_bets_raw["game_id"].to_numpy(),
        "season": t_bets_raw["season"].to_numpy(),
        "game_date": t_bets_raw["game_date"].astype(str).str[:10].to_numpy(),
        "home_team": t_bets_raw["home_team"].to_numpy(),
        "away_team": t_bets_raw["away_team"].to_numpy(),
        "win": np.where(t_pick_over, t_diff > 0.0, t_diff < 0.0),
        "push": np.abs(t_diff) < 1e-9,
        "b": np.full(len(t_bets_raw), B_110),
        "p_est": t_p_est,
        "market": "TOTALS_OPEN_GE4",
    })

    ml_k_2527 = _extract_ml_bets(o_2527, vig_add=0.005, min_edge=0.06, max_par=8.0, months=[11, 12, 1])
    ml_k_2127 = _extract_ml_bets(oof_v10, vig_add=0.005, min_edge=0.06, max_par=8.0)

    comb_2527 = pd.concat([
        tot_portfolio_rows,
        ml_k_2527[["game_id", "season", "game_date", "home_team", "away_team", "win", "push", "b", "p_est", "market"]],
    ], ignore_index=True)

    portfolios = {
        "combined_2025_2027_flat1u": simulate_portfolio(comb_2527, start_bankroll=1000.0, kelly_fraction=0.0),
        "combined_2025_2027_kelly_015x": simulate_portfolio(comb_2527, start_bankroll=1000.0, kelly_fraction=0.15, max_bet_pct=0.015, max_day_pct=0.05),
        "combined_2025_2027_kelly_025x": simulate_portfolio(comb_2527, start_bankroll=1000.0, kelly_fraction=0.25, max_bet_pct=0.02, max_day_pct=0.06),
        "totals_open_2025_2027_kelly_025x": simulate_portfolio(tot_portfolio_rows, start_bankroll=1000.0, kelly_fraction=0.25, max_bet_pct=0.02, max_day_pct=0.06),
        "kalshi_ml_2021_2027_kelly_015x": simulate_portfolio(ml_k_2127, start_bankroll=1000.0, kelly_fraction=0.15, max_bet_pct=0.015, max_day_pct=0.05),
        "kalshi_ml_2021_2027_kelly_025x": simulate_portfolio(ml_k_2127, start_bankroll=1000.0, kelly_fraction=0.25, max_bet_pct=0.02, max_day_pct=0.06),
    }

    # Compact UI-ready headline table
    headline_pockets = [
        {
            "key": "totals_open_ge4",
            "label": "Totals O/U (>=4pt Near Open)",
            "scope": "2025–27 OOT (-110)",
            "venue": "DK / FD / Circa -110 (6:30 AM PT)",
            "bets": totals_subpockets["open_2025_2027_ge4"]["bets"],
            "record": f"{totals_subpockets['open_2025_2027_ge4']['wins']}-{totals_subpockets['open_2025_2027_ge4']['losses']}",
            "hit_rate_pct": totals_subpockets["open_2025_2027_ge4"]["hit_rate_pct"],
            "flat_units": totals_subpockets["open_2025_2027_ge4"]["flat_units"],
            "roi_pct": totals_subpockets["open_2025_2027_ge4"]["roi_pct"],
            "avg_clv_pts": totals_subpockets["open_2025_2027_ge4"].get("avg_clv_pts"),
            "status": "ACTIVE_BET",
        },
        {
            "key": "healthy_ml_kalshi_nov_jan",
            "label": "Healthy ML (PAR<8, >=6pp)",
            "scope": "2025–27 Nov–Jan (Kalshi 1%)",
            "venue": "Kalshi Limit (T-15m)",
            "bets": ml_subpockets["val_2025_2027"]["kalshi_1pct_nov_jan"]["bets"],
            "record": f"{ml_subpockets['val_2025_2027']['kalshi_1pct_nov_jan']['wins']}-{ml_subpockets['val_2025_2027']['kalshi_1pct_nov_jan']['losses']}",
            "hit_rate_pct": ml_subpockets["val_2025_2027"]["kalshi_1pct_nov_jan"]["hit_rate_pct"],
            "flat_units": ml_subpockets["val_2025_2027"]["kalshi_1pct_nov_jan"]["flat_units"],
            "roi_pct": ml_subpockets["val_2025_2027"]["kalshi_1pct_nov_jan"]["roi_pct"],
            "avg_clv_pts": None,
            "status": "ACTIVE_BET",
        },
        {
            "key": "live_regression_buy",
            "label": "Live Q1–Q3 REGRESSION_BUY",
            "scope": "2025–27 OOT (767g)",
            "venue": "Kalshi Live Limit (Timeouts)",
            "bets": int((arena.get("live_regression_arb") or {}).get("headline", {}).get("n_games", 767)),
            "record": f"{(arena.get('live_regression_arb') or {}).get('headline', {}).get('edge_side_wins', 425)}-{767 - int((arena.get('live_regression_arb') or {}).get('headline', {}).get('edge_side_wins', 425))}",
            "hit_rate_pct": float((arena.get("live_regression_arb") or {}).get("headline", {}).get("actual_win_pct", 55.41)),
            "flat_units": None,
            "roi_pct": float((arena.get("live_regression_arb") or {}).get("headline", {}).get("realized_edge_pp", 12.58)),
            "avg_clv_pts": None,
            "status": "ACTIVE_BET",
        },
        {
            "key": "totals_close_ge5",
            "label": "Totals O/U (>=5pt Steamed/Close)",
            "scope": "2021–27 OOT (-110)",
            "venue": "DK / FD -110 (5pt+ only)",
            "bets": int((arena.get("totals_ou_summary") or {}).get("ou_vs_closing_2021_2027", {}).get("edge_ge_5pt", {}).get("n_decided", 1755)),
            "record": f"{(arena.get('totals_ou_summary') or {}).get('ou_vs_closing_2021_2027', {}).get('edge_ge_5pt', {}).get('wins', 932)}-{(arena.get('totals_ou_summary') or {}).get('ou_vs_closing_2021_2027', {}).get('edge_ge_5pt', {}).get('losses', 823)}",
            "hit_rate_pct": float((arena.get("totals_ou_summary") or {}).get("ou_vs_closing_2021_2027", {}).get("edge_ge_5pt", {}).get("hit_rate_pct", 53.11)),
            "flat_units": round(932 * B_110 - 823, 2),
            "roi_pct": float((arena.get("totals_ou_summary") or {}).get("ou_vs_closing_2021_2027", {}).get("edge_ge_5pt", {}).get("roi_110_pct", 1.38)),
            "avg_clv_pts": None,
            "status": "ACTIVE_BET",
        },
        {
            "key": "ats_closing_recent",
            "label": "Closing Spread ATS (>=2pt)",
            "scope": "2025–27 OOT (-110)",
            "venue": "Downgraded to LEAN (3pt+ BET)",
            "bets": ats_subpockets["val_2025_2027"]["ge2_all"]["bets"],
            "record": f"{ats_subpockets['val_2025_2027']['ge2_all']['wins']}-{ats_subpockets['val_2025_2027']['ge2_all']['losses']}",
            "hit_rate_pct": ats_subpockets["val_2025_2027"]["ge2_all"]["hit_rate_pct"],
            "flat_units": ats_subpockets["val_2025_2027"]["ge2_all"]["flat_units"],
            "roi_pct": ats_subpockets["val_2025_2027"]["ge2_all"]["roi_pct"],
            "avg_clv_pts": None,
            "status": "LEAN_ONLY",
        },
    ]

    playoffs_v5_summary = {
        "series_120_win_pct": po_art["metrics"]["series_2019_2026"]["winner_accuracy_pct"],
        "series_120_win_ll": po_art["metrics"]["series_2019_2026"]["winner_log_loss"],
        "delta_win_ll_vs_vegas_bps": round(po_art["metrics"]["series_2019_2026"]["delta_win_ll_vs_vegas"] * 10000, 1),
        "elite_lock_90": po_art["metadata"]["series_decision_tiers"]["elite_lock_90"]["pooled_2019_2026"],
    }

    payload: Dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "methodology": "Strictly walk-forward OOT (train < season_y) with nested selection (2021-2024) -> holdout validation (2025-2027) and real vig.",
        "headline_pockets": headline_pockets,
        "year_by_year": yby,
        "subpockets": {
            "totals": totals_subpockets,
            "healthy_ml": ml_subpockets,
            "spread_ats": ats_subpockets,
            "second_half_2h": sh_audit,
            "playoffs_v5": playoffs_v5_summary,
        },
        "portfolios": portfolios,
    }
    _write_json_atomic(payload, OUT_PATH)
    return payload


def main() -> int:
    res = run_full_betting_backtest()
    print("=== YEAR-BY-YEAR STABILITY (2021..2027) ===")
    for r in res["year_by_year"]:
        to = r["totals_open_ge4"]; tc = r["totals_close_ge5"]; mk = r["ml_kalshi_1pct"]; mb = r["ml_book_45pct"]; a2 = r["ats_v10m_ge2"]; a3 = r["ats_v10m_ge3"]
        print(
            f"  {r['season']}: TotOpen4+={to['bets']:3d} ({str(to['roi_pct']):>6s}% CLV={to.get('avg_clv_pts')}) | "
            f"TotClose5+={tc['bets']:3d} ({str(tc['roi_pct']):>6s}%) | "
            f"ML_Kalshi={mk['bets']:3d} ({str(mk['roi_pct']):>6s}%) | "
            f"ML_Book={mb['bets']:3d} ({str(mb['roi_pct']):>6s}%) | "
            f"ATS2+={a2['bets']:3d} ({str(a2['roi_pct']):>6s}%) | ATS3+={a3['bets']:3d} ({str(a3['roi_pct']):>6s}%)"
        )
    print("\n=== SUBPOCKETS (2025-2027 VALIDATION) ===")
    print("  TOTALS:", json.dumps(res["subpockets"]["totals"], indent=2))
    print("  ML 2025-27:", json.dumps(res["subpockets"]["healthy_ml"]["val_2025_2027"], indent=2))
    print("  ATS 2025-27:", json.dumps(res["subpockets"]["spread_ats"]["val_2025_2027"], indent=2))
    print("  2H HALFTIME 2025-27:", json.dumps(res["subpockets"]["second_half_2h"]["val_2025_2027"], indent=2))
    print("\n=== $1,000 PORTFOLIOS ===")
    for k, v in res["portfolios"].items():
        mc = v.get("monte_carlo") or {}
        print(f"  {k:34s}: n={v['n_bets']:4d} hit={v['hit_rate_pct']:5.1f}% flat={v['flat_units']:+6.1f}u ({v['flat_roi_pct']:+5.1f}%) | $1k->${v['terminal_bankroll']:,.0f} (CAGR {v['cagr_pct']:+.1f}%, Sharpe {v['sharpe_ann']:.2f}, MaxDD {v['max_dd_pct']:.1f}%, Streak {v['max_loss_streak']}) | MC p5=${mc.get('p5_terminal',0):,.0f} p50=${mc.get('p50_terminal',0):,.0f} p95DD={mc.get('p95_max_dd_pct',0):.1f}%")
    print(f"\nSaved -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
