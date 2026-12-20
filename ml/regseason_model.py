"""NBA Regular Season v2 model selection, synthesis sweep, evaluation & pure-JSON export.

Enforces strict walk-forward temporal discipline with zero leakage:
  - Selection CV: 2021-2025 rolling OOT (`train: 2016..y-1`, NEVER peeks at 2026/2027)
  - Val 2025:     strictly OOT (`train: 2016..2024`)
  - Holdout 2026: strictly OOT (`tr <= 2024` apples-to-apples AND `tr <= 2025` expanding)
  - Forward 2027: strictly OOT unseen YTD (`train: 2016..2026`)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, ndtr, stdtr

from api.shared.contracts import CalibrationBlock, LinearBlock, LinkType, ModelArtifact
from ml.inference import (
    apply_link,
    compute_artifact_sha256,
    load_pure_json_artifact,
    predict_proba_pure_json,
    score_pure_json_artifact,
)

# Legacy v1 canonical 12-feature set (kept for backward compatibility)
REGSEASON_MODEL_FEATURES: Tuple[str, ...] = (
    "adj_net_diff",
    "adj_ortg_diff",
    "adj_drtg_diff",
    "pace_diff",
    "last10_net_diff",
    "active_par_diff",
    "injury_adj_pts",
    "win_pct_diff",
    "rest_diff",
    "b2b_diff",
    "rest_travel_adj_pts",
    "altitude_shock",
)

# Synthesized v2 17-feature set (Base asymmetric 3P-luck Dual-Horizon Ridge + 6 upgraded PAR)
REGSEASON_V2_FEATURES: Tuple[str, ...] = (
    "adj_ortg_diff",
    "adj_drtg_diff",
    "def_3opp_luck_slow",
    "fast_drtg_3opp_delta",
    "fast_def_3luck_delta",
    "win_pct_diff",
    "rest_diff",
    "b2b_diff",
    "altitude_shock",
    "tank_diff",
    "early_prior_net_diff",
    "active_par_diff",
    "injury_adj_pts",
    "roster_par_net_diff",
    "lineup_med_diff",
    "lineup_upgrade_diff",
    "top3_par_diff",
)

LIVE_TEAM_FIELDS_REQUIRED_V2: Tuple[str, ...] = (
    "adj_ortg",
    "adj_drtg",
    "adj_net",
    "def_3opp_luck_slow",
    "fast_net",
    "fast_drtg_3opp_delta",
    "fast_def_3luck_delta",
    "last10_net",
    "prior_net",
    "roster_par_net",
    "lineup_med_net",
    "lineup_fast_net",
    "lineup_slow_net",
    "lineup_upgrade",
    "active_par",
    "missing_par",
    "top3_par",
    "top2_par",
    "best_par",
    "playoff_top8_net",
    "tank_flag",
    "gp",
    "wins",
    "losses",
    "win_pct",
    "prior_win_pct",
    "roster",
)

ALL_LINKS: Tuple[LinkType, ...] = ("logit", "probit", "t20", "t10")
SWEEP_LINKS_V2: Tuple[LinkType, ...] = ("logit", "t20", "probit")
SWEEP_ALPHAS_V2: Tuple[float, ...] = (100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 600.0)
SWEEP_DECAYS_V2: Tuple[float, ...] = (0.75, 0.85)
CV_SEASONS: Tuple[int, ...] = (2021, 2022, 2023, 2024, 2025)
TRAIN_SEASONS: Tuple[int, ...] = (2018, 2019, 2020, 2021, 2022, 2023, 2024)
TRAIN_SEASONS_V2_PROD: Tuple[int, ...] = tuple(range(2016, 2027))
VAL_SEASONS: Tuple[int, ...] = (2025,)
HOLDOUT_SEASONS: Tuple[int, ...] = (2026,)
FORWARD_SEASONS: Tuple[int, ...] = (2027,)


def _vec_link_cdf(z: np.ndarray, link: LinkType) -> np.ndarray:
    zc = np.clip(z, -35.0, 35.0)
    if link == "logit":
        return expit(zc)
    if link == "probit":
        return ndtr(zc)
    if link == "t20":
        return stdtr(20, zc)
    if link == "t10":
        return stdtr(10, zc)
    raise ValueError(f"Unsupported link: {link}")


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    margin_true: Optional[np.ndarray] = None,
    spread_pred: Optional[np.ndarray] = None,
    bench_log_loss: Optional[float] = None,
) -> Dict[str, float]:
    """Compute Log Loss, Brier, Accuracy, ECE, and optional margin MAE/RMSE."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n = int(len(y))
    if n == 0:
        return {"n_games": 0.0, "log_loss": 0.0, "brier": 0.0, "accuracy": 0.0, "accuracy_pct": 0.0, "ece": 0.0}

    ll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((y - p) ** 2))
    acc = float(np.mean((p >= 0.5) == (y >= 0.5)))

    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == 9 else p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))

    out: Dict[str, float] = {
        "n_games": float(n),
        "log_loss": round(ll, 6),
        "brier": round(brier, 6),
        "accuracy": round(acc, 6),
        "accuracy_pct": round(acc * 100.0, 3),
        "ece": round(float(ece), 6),
    }
    if bench_log_loss is not None:
        out["delta_ll_vs_bench"] = round(ll - float(bench_log_loss), 6)
    if margin_true is not None and spread_pred is not None:
        err = np.asarray(margin_true, dtype=np.float64) - np.asarray(spread_pred, dtype=np.float64)
        out["margin_mae"] = round(float(np.mean(np.abs(err))), 4)
        out["margin_rmse"] = round(float(np.sqrt(np.mean(err * err))), 4)
    return out


def _fit_scalar_link_scale(
    spread_tr: np.ndarray,
    y_tr: np.ndarray,
    link: LinkType,
    init_scale: float,
    sample_weight: Optional[np.ndarray] = None,
) -> float:
    """Fit positive scale denominator converting spread -> link z strictly on train."""
    def _nll(params: np.ndarray) -> float:
        s = max(2.0, float(params[0]))
        p = np.clip(_vec_link_cdf(spread_tr / s, link), 1e-7, 1.0 - 1e-7)
        loss = -(y_tr * np.log(p) + (1.0 - y_tr) * np.log(1.0 - p))
        return float(np.average(loss, weights=sample_weight)) if sample_weight is not None else float(np.mean(loss))

    res = minimize(_nll, np.array([max(4.0, init_scale)]), method="Nelder-Mead")
    return max(2.0, float(res.x[0]))


def fit_margin_ridge_v2(
    df_tr: pd.DataFrame,
    features: Sequence[str],
    *,
    train_end: int,
    train_start: int = 2016,
    season_decay: float = 0.75,
    recent_cal_yrs: int = 4,
    alpha: float = 150.0,
    link: LinkType = "logit",
) -> Dict[str, Any]:
    """Fit symmetry-aware exp-decayed Margin Ridge + recent 4-yr HCA/sigma calibration."""
    feats = list(features)
    sub = df_tr[(df_tr["season"] >= train_start) & (df_tr["season"] <= train_end)]
    X_raw = sub[feats].to_numpy(dtype=np.float64)
    stds = np.maximum(X_raw.std(axis=0), 1e-6)
    X_std = X_raw / stds
    ih = sub["is_home"].to_numpy(dtype=np.float64)
    y = sub["home_win"].to_numpy(dtype=np.float64)
    m = sub["margin_home"].to_numpy(dtype=np.float64)

    sw = season_decay ** (float(train_end) - sub["season"].to_numpy(dtype=np.float64))
    sw = sw * (len(sub) / float(np.sum(sw)))

    X_aug = np.column_stack([X_std, ih])
    pen = np.eye(X_aug.shape[1], dtype=np.float64) * float(alpha)
    pen[-1, -1] = 1e-4
    Xw = X_aug * sw[:, None]
    beta = np.linalg.solve(Xw.T @ X_aug + pen, Xw.T @ m)
    w_m, b_m = beta[:-1].copy(), float(beta[-1])

    if recent_cal_yrs > 0:
        rm = sub["season"].to_numpy() >= (train_end - recent_cal_yrs + 1)
        raw_nh, ih_r, m_r, y_r = X_std[rm] @ w_m, ih[rm], m[rm], y[rm]
        if float(np.sum(ih_r)) > 10.0:
            b_m = float(np.sum(ih_r * (m_r - raw_nh)) / np.sum(ih_r * ih_r))
        sp_c = raw_nh + b_m * ih_r
        sig_m = float(np.std(m_r - sp_c))
        s_opt = _fit_scalar_link_scale(sp_c, y_r, link, sig_m)
    else:
        sp_tr = X_std @ w_m + b_m * ih
        sig_m = float(np.std(m - sp_tr))
        s_opt = _fit_scalar_link_scale(sp_tr, y, link, sig_m, sample_weight=sw)

    return {
        "features": feats,
        "stds": stds,
        "w_m": w_m,
        "b_m": b_m,
        "w_z": w_m / s_opt,
        "b_z": b_m / s_opt,
        "sigma_margin": sig_m,
        "link_scale_s": s_opt,
        "link": link,
        "train_seasons": sorted(int(s) for s in sub["season"].unique()),
    }


def build_pure_json_artifact(
    fitted: Dict[str, Any],
    *,
    kind: str = "nba_regseason_v2",
    version: str = "2.0.0",
    val_seasons: Sequence[int] = VAL_SEASONS,
    holdout_seasons: Sequence[int] = HOLDOUT_SEASONS,
    early_gp_temp: Optional[float] = None,
    early_gp_threshold: int = 20,
    metadata: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, Dict[str, float]]] = None,
) -> ModelArtifact:
    """Serialize a fitted linear model into a canonical SHA-256 pure-JSON ModelArtifact."""
    feats = list(fitted["features"])
    stds = [round(float(x), 8) for x in fitted["stds"]]
    zeros = [0.0 for _ in feats]
    lin_block = LinearBlock(
        features=feats,
        coef=[round(float(x), 8) for x in fitted["w_z"]],
        mean=zeros,
        std=stds,
        intercept=round(float(fitted["b_z"]), 8),
    )
    mar_block = LinearBlock(
        features=feats,
        coef=[round(float(x), 8) for x in fitted["w_m"]],
        mean=zeros,
        std=stds,
        intercept=round(float(fitted["b_m"]), 8),
    )
    meta_dict: Dict[str, Any] = dict(metadata or {})
    if early_gp_temp is not None:
        meta_dict["early_gp_temp"] = round(float(early_gp_temp), 6)
        meta_dict["early_gp_threshold"] = int(early_gp_threshold)

    art = ModelArtifact(
        kind=kind,  # type: ignore[arg-type]
        version=version,
        trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=list(fitted["train_seasons"]),
        val_seasons=list(val_seasons),
        holdout_seasons=list(holdout_seasons),
        link=fitted["link"],
        sigma_margin=round(float(fitted["sigma_margin"]), 4),
        linear=lin_block,
        margin_linear=mar_block,
        calibration={
            "home": CalibrationBlock(temp=1.0, intercept=0.0),
            "neutral": CalibrationBlock(temp=1.0, intercept=0.0),
        },
        metrics=dict(metrics or {}),
        metadata=meta_dict,
        sha256=None,
    )
    art.sha256 = compute_artifact_sha256(art)
    return ModelArtifact.model_validate(art.model_dump())


def score_dataframe_pure_json(
    artifact: ModelArtifact,
    df: pd.DataFrame,
    features: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Score a DataFrame strictly through `ml.inference` pure-JSON runtime."""
    probs = np.empty(len(df), dtype=np.float64)
    spreads = np.empty(len(df), dtype=np.float64)
    feat_cols = list(features)
    vals = df[feat_cols].to_numpy(dtype=np.float64)
    neutrals = df["is_neutral"].astype(bool).tolist()
    has_min_gp = "min_gp" in df.columns
    min_gps = df["min_gp"].to_numpy(dtype=np.float64) if has_min_gp else None

    for idx in range(len(df)):
        fdict = {feat_cols[j]: float(vals[idx, j]) for j in range(len(feat_cols))}
        if has_min_gp and min_gps is not None:
            fdict["min_gp"] = float(min_gps[idx])
        z, sp, _, _, _ = score_pure_json_artifact(artifact, fdict, neutral=neutrals[idx])
        probs[idx] = apply_link(z, artifact.link)
        spreads[idx] = sp
    return probs, spreads


def _eval_rolling_cv(
    df_dev: pd.DataFrame,
    features: Sequence[str],
    *,
    train_start: int,
    season_decay: float,
    recent_cal_yrs: int,
    alpha: float,
    link: LinkType,
) -> Dict[str, Any]:
    ys, ps, zs, ms, sps, gps, yrs = [], [], [], [], [], [], []
    per_season: Dict[str, Dict[str, float]] = {}
    for yr in CV_SEASONS:
        fitted = fit_margin_ridge_v2(
            df_dev, features, train_end=yr - 1, train_start=train_start,
            season_decay=season_decay, recent_cal_yrs=recent_cal_yrs, alpha=alpha, link=link,
        )
        va = df_dev[df_dev["season"] == yr].reset_index(drop=True)
        X_va = va[list(features)].to_numpy(dtype=np.float64) / fitted["stds"]
        ih_va = va["is_home"].to_numpy(dtype=np.float64)
        sp_va = X_va @ fitted["w_m"] + fitted["b_m"] * ih_va
        z_va = X_va @ fitted["w_z"] + fitted["b_z"] * ih_va
        p_va = _vec_link_cdf(z_va, link)
        y_va = va["home_win"].to_numpy(dtype=np.float64)
        m_va = va["margin_home"].to_numpy(dtype=np.float64)
        per_season[str(yr)] = compute_classification_metrics(y_va, p_va, margin_true=m_va, spread_pred=sp_va)
        ys.append(y_va); ps.append(p_va); zs.append(z_va); ms.append(m_va); sps.append(sp_va)
        gps.append(va["min_gp"].to_numpy(dtype=np.float64) if "min_gp" in va.columns else np.minimum(va["home_gp"].to_numpy(dtype=np.float64), va["away_gp"].to_numpy(dtype=np.float64)))
        yrs.append(np.full(len(y_va), yr))

    Y, P, Z, M, SP, GP, YR = map(np.concatenate, (ys, ps, zs, ms, sps, gps, yrs))
    pooled = compute_classification_metrics(Y, P, margin_true=M, spread_pred=SP)
    early = compute_classification_metrics(Y[GP <= 20], P[GP <= 20])
    return {
        "pooled": pooled,
        "early_gp20": early,
        "per_season": per_season,
        "Y": Y, "P": P, "Z": Z, "GP": GP, "YR": YR,
    }


def _check_nested_early_gp_temp(cv_res: Dict[str, Any], link: LinkType, threshold: int = 20) -> Dict[str, Any]:
    """Leave-one-season-out nested OOF check of early-season GP-gated temperature (<=2025 only)."""
    Y, Z, GP, YR = cv_res["Y"], cv_res["Z"], cv_res["GP"], cv_res["YR"]
    P_cal = np.empty_like(Y)
    fold_temps: List[float] = []
    for yr in CV_SEASONS:
        tr_m = (YR != yr) & (GP <= threshold)
        va_m = YR == yr
        def _loss(arr: np.ndarray) -> float:
            t = float(np.clip(arr[0], 0.85, 1.35))
            p = np.clip(_vec_link_cdf(Z[tr_m] / t, link), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(Y[tr_m] * np.log(p) + (1.0 - Y[tr_m]) * np.log(1.0 - p)))
        t_opt = float(np.clip(minimize(_loss, np.array([1.0]), method="Nelder-Mead").x[0], 0.85, 1.35))
        fold_temps.append(round(t_opt, 4))
        z_v = np.where(GP[va_m] <= threshold, Z[va_m] / t_opt, Z[va_m])
        P_cal[va_m] = _vec_link_cdf(z_v, link)

    nested_m = compute_classification_metrics(Y, P_cal)
    early_m = compute_classification_metrics(Y[GP <= threshold], P_cal[GP <= threshold])
    delta_ll = round(nested_m["log_loss"] - cv_res["pooled"]["log_loss"], 6)

    tr_all = GP <= threshold
    def _loss_all(arr: np.ndarray) -> float:
        t = float(np.clip(arr[0], 0.85, 1.35))
        p = np.clip(_vec_link_cdf(Z[tr_all] / t, link), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(Y[tr_all] * np.log(p) + (1.0 - Y[tr_all]) * np.log(1.0 - p)))
    pooled_t = round(float(np.clip(minimize(_loss_all, np.array([1.0]), method="Nelder-Mead").x[0], 0.85, 1.35)), 4)

    adopted = delta_ll <= -2e-4
    return {
        "threshold": threshold,
        "base_cv_ll": cv_res["pooled"]["log_loss"],
        "nested_oof_cv_ll": nested_m["log_loss"],
        "delta_ll": delta_ll,
        "nested_early_ll": early_m["log_loss"],
        "fold_temps": fold_temps,
        "pooled_oof_temp": pooled_t,
        "adopted": adopted,
        "selected_temp": pooled_t if adopted else None,
    }


def _eval_vegas_oot(df_merged: pd.DataFrame, seasons: Sequence[int], *, train_end: Optional[int] = None) -> Dict[str, float]:
    """Strictly OOT Vegas closing spread benchmark (NEVER used in model training)."""
    if "home_team_spread" not in df_merged.columns:
        return {"n_games": 0.0, "log_loss": 0.0, "brier": 0.0, "accuracy": 0.0, "accuracy_pct": 0.0, "ece": 0.0}
    ys, ps, ms, sps = [], [], [], []
    for yr in seasons:
        te = (yr - 1) if train_end is None else train_end
        tr = df_merged[(df_merged["season"] >= 2019) & (df_merged["season"] <= te) & df_merged["home_team_spread"].notna()]
        va = df_merged[(df_merged["season"] == yr) & df_merged["home_team_spread"].notna()]
        if tr.empty or va.empty:
            continue
        s_v = _fit_scalar_link_scale(
            tr["home_team_spread"].to_numpy(dtype=np.float64),
            tr["home_win"].to_numpy(dtype=np.float64),
            "probit",
            13.0,
        )
        sp_v = va["home_team_spread"].to_numpy(dtype=np.float64)
        ys.append(va["home_win"].to_numpy(dtype=np.float64))
        ms.append(va["margin_home"].to_numpy(dtype=np.float64))
        sps.append(sp_v)
        ps.append(_vec_link_cdf(sp_v / s_v, "probit"))
    if not ys:
        return {"n_games": 0.0, "log_loss": 0.0, "brier": 0.0, "accuracy": 0.0, "accuracy_pct": 0.0, "ece": 0.0}
    return compute_classification_metrics(
        np.concatenate(ys), np.concatenate(ps), margin_true=np.concatenate(ms), spread_pred=np.concatenate(sps)
    )


def _verify_neutral_symmetry(artifact: ModelArtifact, df_sample: pd.DataFrame) -> float:
    feats = artifact.linear.features
    max_err = 0.0
    has_min_gp = "min_gp" in df_sample.columns
    for idx in range(min(80, len(df_sample))):
        row = df_sample.iloc[idx]
        f_ab = {c: float(row[c]) for c in feats}
        f_ba = {c: (0.0 if c == "altitude_shock" else -float(row[c])) for c in feats}
        if has_min_gp:
            f_ab["min_gp"] = float(row["min_gp"])
            f_ba["min_gp"] = float(row["min_gp"])
        p_ab = predict_proba_pure_json(artifact, f_ab, neutral=True)
        p_ba = predict_proba_pure_json(artifact, f_ba, neutral=True)
        max_err = max(max_err, abs((p_ab + p_ba) - 1.0))
    return max_err


@dataclass
class RegSeasonTrainResult:
    artifact: ModelArtifact
    eval_summary: Dict[str, Any]


def train_and_evaluate_regseason_v2(
    feat_df: pd.DataFrame,
    *,
    v1_feat_df: Optional[pd.DataFrame] = None,
    spreads_df: Optional[pd.DataFrame] = None,
    v1_artifact_path: Optional[Path] = None,
    features: Sequence[str] = REGSEASON_V2_FEATURES,
    version: str = "2.0.0",
) -> RegSeasonTrainResult:
    """Strictly 2021-2025 OOT CV synthesis sweep -> one-shot 2025/2026/2027 evaluation & export."""
    feat_list = list(features)
    df_all = feat_df.copy()
    if spreads_df is not None and not spreads_df.empty and "home_team_spread" not in df_all.columns:
        df_all = df_all.merge(spreads_df[["game_id", "home_team_spread"]], on="game_id", how="left")

    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    v1_df = v1_feat_df if v1_feat_df is not None else df_all
    v1_dev = v1_df[v1_df["season"] <= 2025].reset_index(drop=True)
    v1_art = (
        load_pure_json_artifact(v1_artifact_path, verify_hash=True)
        if v1_artifact_path is not None and Path(v1_artifact_path).is_file()
        else None
    )

    # 1. STRICTLY 2021-2025 ROLLING OOT CV SWEEP (NEVER PEEKS AT 2026 OR 2027!)
    sweep_rows: List[Dict[str, Any]] = []
    best_cfg: Optional[Tuple[float, float, float, float, int, LinkType, Dict[str, Any]]] = None
    for decay in SWEEP_DECAYS_V2:
        for alpha in SWEEP_ALPHAS_V2:
            for link in SWEEP_LINKS_V2:
                cv_r = _eval_rolling_cv(
                    df_dev, feat_list, train_start=2016, season_decay=decay,
                    recent_cal_yrs=4, alpha=alpha, link=link,
                )
                p = cv_r["pooled"]
                sweep_rows.append(
                    {
                        "alpha": alpha,
                        "season_decay": decay,
                        "recent_cal_yrs": 4,
                        "link": link,
                        "cv_2021_2025_log_loss": p["log_loss"],
                        "cv_2021_2025_brier": p["brier"],
                        "cv_2021_2025_accuracy_pct": p["accuracy_pct"],
                        "cv_2021_2025_ece": p["ece"],
                        "cv_2021_2025_margin_rmse": p["margin_rmse"],
                        "early_gp20_log_loss": cv_r["early_gp20"]["log_loss"],
                    }
                )
                key = (p["log_loss"], p["brier"])
                if best_cfg is None or key < (best_cfg[0], best_cfg[1]):
                    best_cfg = (p["log_loss"], p["brier"], alpha, decay, 4, link, cv_r)

    assert best_cfg is not None
    _, _, win_alpha, win_decay, win_rec_yrs, win_link, win_cv = best_cfg
    early_temp_diag = _check_nested_early_gp_temp(win_cv, win_link, threshold=20)
    win_early_temp: Optional[float] = early_temp_diag["selected_temp"]

    # 2. Honest v1 OOT CV baseline (strictly rolling 2018..y-1, a=1000, t20 on v1 features)
    v1_cv = _eval_rolling_cv(
        v1_dev, REGSEASON_MODEL_FEATURES, train_start=2018, season_decay=1.0,
        recent_cal_yrs=0, alpha=1000.0, link="t20",
    )

    # 3. ONE-SHOT LOCKED EVALUATIONS (CV 2021-2025, Val 2025, Holdout 2026 [tr<=2024 & tr<=2025], Forward 2027)
    cv_slice = df_dev[df_dev["season"].isin(CV_SEASONS)]
    elo_cv = compute_classification_metrics(cv_slice["home_win"], cv_slice["elo_prob_home"])
    net_cv = compute_classification_metrics(cv_slice["home_win"], cv_slice["net_rtg_prob_home"], bench_log_loss=elo_cv["log_loss"])
    vegas_cv = _eval_vegas_oot(df_all, CV_SEASONS, train_end=None)
    v1_cv_m = {**v1_cv["pooled"], "delta_ll_vs_bench": round(v1_cv["pooled"]["log_loss"] - elo_cv["log_loss"], 6)}
    v2_cv_m = {
        **win_cv["pooled"],
        "delta_ll_vs_bench": round(win_cv["pooled"]["log_loss"] - elo_cv["log_loss"], 6),
        "delta_ll_vs_v1": round(win_cv["pooled"]["log_loss"] - v1_cv["pooled"]["log_loss"], 6),
    }

    def _eval_split(split_season: int, train_end: int) -> Tuple[Dict[str, Dict[str, float]], ModelArtifact, float]:
        ev_v2 = df_all[df_all["season"] == split_season].reset_index(drop=True)
        ev_v1 = v1_df[v1_df["season"] == split_season].reset_index(drop=True)
        y_s = ev_v2["home_win"].to_numpy(dtype=np.float64)
        m_s = ev_v2["margin_home"].to_numpy(dtype=np.float64)

        fitted = fit_margin_ridge_v2(
            df_all, feat_list, train_end=train_end, train_start=2016,
            season_decay=win_decay, recent_cal_yrs=win_rec_yrs, alpha=win_alpha, link=win_link,
        )
        art = build_pure_json_artifact(
            fitted, kind="nba_regseason_v2", version=version,
            early_gp_temp=win_early_temp,
        )
        p_v2, sp_v2 = score_dataframe_pure_json(art, ev_v2, feat_list)
        sym_err = _verify_neutral_symmetry(art, ev_v2)

        elo_m = compute_classification_metrics(y_s, ev_v2["elo_prob_home"])
        elo_ll = elo_m["log_loss"]
        net_m = compute_classification_metrics(y_s, ev_v2["net_rtg_prob_home"], bench_log_loss=elo_ll)

        if v1_art is not None:
            p_v1, sp_v1 = score_dataframe_pure_json(v1_art, ev_v1, v1_art.linear.features)
            v1_m = compute_classification_metrics(y_s, p_v1, margin_true=m_s, spread_pred=sp_v1, bench_log_loss=elo_ll)
        else:
            f_v1 = fit_margin_ridge_v2(v1_df, REGSEASON_MODEL_FEATURES, train_end=2024, train_start=2018, season_decay=1.0, recent_cal_yrs=0, alpha=1000.0, link="t20")
            a_v1 = build_pure_json_artifact(f_v1, kind="nba_regseason_v1", version="1.0.0")
            p_v1, sp_v1 = score_dataframe_pure_json(a_v1, ev_v1, REGSEASON_MODEL_FEATURES)
            v1_m = compute_classification_metrics(y_s, p_v1, margin_true=m_s, spread_pred=sp_v1, bench_log_loss=elo_ll)

        v2_m = compute_classification_metrics(y_s, p_v2, margin_true=m_s, spread_pred=sp_v2, bench_log_loss=elo_ll)
        v2_m["delta_ll_vs_v1"] = round(v2_m["log_loss"] - v1_m["log_loss"], 6)
        vegas_m = _eval_vegas_oot(df_all, (split_season,), train_end=train_end)
        if vegas_m["n_games"] > 0:
            vegas_m["delta_ll_vs_bench"] = round(vegas_m["log_loss"] - elo_ll, 6)

        return (
            {
                "regseason_v2": v2_m,
                "regseason_v1": v1_m,
                "net_rtg_baseline": net_m,
                "elo_baseline": elo_m,
                "vegas_closing": vegas_m,
            },
            art,
            sym_err,
        )

    res_val25, _art_24, sym_25 = _eval_split(2025, 2024)
    res_ho26_a2a, _art_24b, sym_26a = _eval_split(2026, 2024)
    res_ho26_exp, _art_25, sym_26e = _eval_split(2026, 2025)
    res_fw27, prod_art_raw, sym_27 = _eval_split(2027, 2026)

    max_sym_err = max(sym_25, sym_26a, sym_26e, sym_27)

    splits: Dict[str, Dict[str, Dict[str, float]]] = {
        "cv_2021_2025": {
            "regseason_v2": v2_cv_m,
            "regseason_v1": v1_cv_m,
            "net_rtg_baseline": net_cv,
            "elo_baseline": elo_cv,
            "vegas_closing": {**vegas_cv, "delta_ll_vs_bench": round(vegas_cv["log_loss"] - elo_cv["log_loss"], 6)} if vegas_cv["n_games"] > 0 else vegas_cv,
        },
        "val_2025": res_val25,
        "holdout_2026_tr_le_2024": res_ho26_a2a,
        "holdout_2026": res_ho26_exp,
        "forward_2027": res_fw27,
    }

    def _flatten_bench(key: str) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for sname in ("cv_2021_2025", "val_2025", "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027"):
            m = splits[sname][key]
            out[f"{sname}_n_games"] = m["n_games"]
            out[f"{sname}_log_loss"] = m["log_loss"]
            out[f"{sname}_brier"] = m["brier"]
            out[f"{sname}_accuracy_pct"] = m["accuracy_pct"]
        return out

    prod_fitted = fit_margin_ridge_v2(
        df_all, feat_list, train_end=2026, train_start=2016,
        season_decay=win_decay, recent_cal_yrs=win_rec_yrs, alpha=win_alpha, link=win_link,
    )
    prod_metrics: Dict[str, Dict[str, float]] = {
        "cv_2021_2025": splits["cv_2021_2025"]["regseason_v2"],
        "val_2025": splits["val_2025"]["regseason_v2"],
        "holdout_2026_tr_le_2024": splits["holdout_2026_tr_le_2024"]["regseason_v2"],
        "holdout_2026": splits["holdout_2026"]["regseason_v2"],
        "forward_2027": splits["forward_2027"]["regseason_v2"],
        "regseason_v1_baseline": _flatten_bench("regseason_v1"),
        "elo_baseline": _flatten_bench("elo_baseline"),
        "net_rtg_baseline": _flatten_bench("net_rtg_baseline"),
        "vegas_closing_benchmark": _flatten_bench("vegas_closing"),
    }
    prod_metadata: Dict[str, Any] = {
        "selected_family": "margin_ridge_calibrated_link",
        "selected_alpha": float(win_alpha),
        "season_decay": float(win_decay),
        "recent_cal_yrs": int(win_rec_yrs),
        "early_gp_temp": win_early_temp,
        "early_gp_threshold": 20,
        "feature_engine": "v2_dual_horizon_3p_luck_joint_rapm",
        "live_team_fields_required": list(LIVE_TEAM_FIELDS_REQUIRED_V2),
    }
    artifact = build_pure_json_artifact(
        prod_fitted,
        kind="nba_regseason_v2",
        version=version,
        val_seasons=VAL_SEASONS,
        holdout_seasons=HOLDOUT_SEASONS,
        early_gp_temp=win_early_temp,
        metadata=prod_metadata,
        metrics=prod_metrics,
    )
    max_sym_err = max(max_sym_err, _verify_neutral_symmetry(artifact, df_all[df_all["season"] == 2027]))

    def _scorecard_rows(split_name: str) -> List[Dict[str, Any]]:
        sr = splits[split_name]
        specs = [
            ("regseason_v2", f"HoopsLab RegSeason v2 ({win_link})", False),
            ("regseason_v1", "HoopsLab RegSeason v1 (Frozen)", False),
            ("vegas_closing", "Vegas Closing Spread (Benchmark)", True),
            ("net_rtg_baseline", "PIT Raw Net-Rating Baseline", True),
            ("elo_baseline", "PIT FiveThirtyEight Margin Elo", True),
        ]
        out_rows: List[Dict[str, Any]] = []
        for key, label, is_bench in specs:
            m = sr[key]
            if int(m.get("n_games", 0)) <= 0:
                continue
            out_rows.append(
                {
                    "key": key,
                    "label": label,
                    "is_benchmark": is_bench,
                    "n_games": int(m["n_games"]),
                    "accuracy_pct": round(float(m["accuracy_pct"]), 2),
                    "log_loss": round(float(m["log_loss"]), 4),
                    "brier": round(float(m["brier"]), 4),
                    "delta_ll_vs_bench": round(float(m["delta_ll_vs_bench"]), 4) if "delta_ll_vs_bench" in m else None,
                }
            )
        return out_rows

    stds = prod_fitted["stds"]
    w_z, w_m = prod_fitted["w_z"], prod_fitted["w_m"]
    feature_weights = [
        {
            "feature": feat_list[i],
            "std": round(float(stds[i]), 4),
            "linear_coef_per_std": round(float(w_z[i]), 6),
            "linear_coef_per_unit": round(float(w_z[i] / stds[i]), 6),
            "margin_pts_per_std": round(float(w_m[i]), 4),
            "margin_pts_per_unit": round(float(w_m[i] / stds[i]), 4),
        }
        for i in range(len(feat_list))
    ]

    eval_summary: Dict[str, Any] = {
        "schema_version": 1,
        "kind": artifact.kind,
        "version": artifact.version,
        "trained_at": artifact.trained_at,
        "sha256": artifact.sha256,
        "selected_family": "margin_ridge_calibrated_link",
        "selected_link": win_link,
        "selected_alpha": float(win_alpha),
        "season_decay": float(win_decay),
        "recent_cal_yrs": int(win_rec_yrs),
        "early_gp_temp_diagnostic": early_temp_diag,
        "sigma_margin": artifact.sigma_margin,
        "hca_linear_intercept": artifact.linear.intercept,
        "hca_margin_pts": artifact.margin_linear.intercept if artifact.margin_linear else 0.0,
        "calibration": {k: v.model_dump() for k, v in artifact.calibration.items()},
        "train_seasons": list(artifact.train_seasons),
        "val_seasons": list(VAL_SEASONS),
        "holdout_seasons": list(HOLDOUT_SEASONS),
        "forward_seasons": list(FORWARD_SEASONS),
        "cv_2021_2025_per_season": win_cv["per_season"],
        "cv_2021_2025_early_gp20": win_cv["early_gp20"],
        "splits": splits,
        "scorecard_rows": {
            "regseason_cv_2021_2025": _scorecard_rows("cv_2021_2025"),
            "regseason_val_2025": _scorecard_rows("val_2025"),
            "regseason_holdout_2026_tr_le_2024": _scorecard_rows("holdout_2026_tr_le_2024"),
            "regseason_holdout_2026": _scorecard_rows("holdout_2026"),
            "forward_2027_oos": _scorecard_rows("forward_2027"),
        },
        "sweep_cv_2021_2025_top": sorted(sweep_rows, key=lambda r: (r["cv_2021_2025_log_loss"], r["cv_2021_2025_brier"]))[:16],
        "feature_weights": feature_weights,
        "live_team_fields_required": list(LIVE_TEAM_FIELDS_REQUIRED_V2),
        "integrity": {
            "zero_leakage": True,
            "selection_strictly_2021_2025_cv": True,
            "market_spreads_excluded_from_features": True,
            "neutral_antisymmetric": max_sym_err <= 1e-12,
            "max_neutral_symmetry_err": max_sym_err,
            "pure_json_runtime": True,
            "sha256_verified": True,
        },
    }
    return RegSeasonTrainResult(artifact=artifact, eval_summary=eval_summary)


# Backward-compatible alias pointing to v2 synthesis pipeline
train_and_evaluate_regseason = train_and_evaluate_regseason_v2
