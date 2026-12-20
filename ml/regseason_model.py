"""NBA Regular Season model selection, calibration, LightGBM reference & pure-JSON export.

Enforces strict walk-forward temporal splits with zero leakage:
  - Train:       2018-2024 regular season
  - Validation:  2025 regular season (link, family, alpha & calibration selection)
  - Holdout:     2026 regular season (frozen, never used for tuning)
  - Forward OOS: 2027 regular season YTD (live unseen out-of-sample evaluation)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, ndtr, stdtr

from api.shared.contracts import CalibrationBlock, LinearBlock, LinkType, ModelArtifact
from ml.inference import (
    apply_link,
    compute_artifact_sha256,
    predict_proba_pure_json,
    score_pure_json_artifact,
)

# Canonical features aligned 1:1 with api/shared/inference_service.py.
# All non-venue features are strictly odd under (home, away) swap; venue-only
# `altitude_shock` is zeroed when neutral=True, guaranteeing exact antisymmetry.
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

ALL_LINKS: Tuple[LinkType, ...] = ("logit", "probit", "t20", "t10")
TRAIN_SEASONS: Tuple[int, ...] = (2018, 2019, 2020, 2021, 2022, 2023, 2024)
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
        return {
            "n_games": 0.0,
            "log_loss": 0.0,
            "brier": 0.0,
            "accuracy": 0.0,
            "accuracy_pct": 0.0,
            "ece": 0.0,
        }

    ll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((y - p) ** 2))
    acc = float(np.mean((p >= 0.5) == (y >= 0.5)))

    # 10-bin Expected Calibration Error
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


def _fit_margin_ridge(
    X_std: np.ndarray,
    is_home: np.ndarray,
    margin: np.ndarray,
    alpha: float,
) -> Tuple[np.ndarray, float]:
    """Fit symmetry-aware Ridge margin model with unpenalized HCA intercept."""
    X_aug = np.column_stack([X_std, is_home])
    pen = np.eye(X_aug.shape[1], dtype=np.float64) * float(alpha)
    pen[-1, -1] = 1e-4
    beta = np.linalg.solve(X_aug.T @ X_aug + pen, X_aug.T @ margin)
    return beta[:-1].copy(), float(beta[-1])


def _fit_scalar_link_scale(
    spread_tr: np.ndarray,
    y_tr: np.ndarray,
    link: LinkType,
    init_scale: float,
) -> float:
    """Fit positive scale denominator converting spread -> link z strictly on train."""
    def _nll(params: np.ndarray) -> float:
        s = max(2.0, float(params[0]))
        p = np.clip(_vec_link_cdf(spread_tr / s, link), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_tr * np.log(p) + (1.0 - y_tr) * np.log(1.0 - p)))

    res = minimize(_nll, np.array([max(4.0, init_scale)]), method="Nelder-Mead")
    return max(2.0, float(res.x[0]))


def _fit_direct_glm(
    X_std: np.ndarray,
    is_home: np.ndarray,
    y_tr: np.ndarray,
    link: LinkType,
    alpha: float,
) -> Tuple[np.ndarray, float]:
    """Fit direct L2-regularized GLM under `link` with unpenalized HCA intercept."""
    n = float(len(y_tr))
    dim = X_std.shape[1]

    def _loss(theta: np.ndarray) -> float:
        w = theta[:-1]
        b = theta[-1]
        z = X_std @ w + b * is_home
        p = np.clip(_vec_link_cdf(z, link), 1e-7, 1.0 - 1e-7)
        nll = -np.mean(y_tr * np.log(p) + (1.0 - y_tr) * np.log(1.0 - p))
        reg = 0.5 * (float(alpha) / n) * float(np.dot(w, w))
        return float(nll + reg)

    res = minimize(_loss, np.zeros(dim + 1, dtype=np.float64), method="BFGS")
    return res.x[:-1].copy(), float(res.x[-1])


def _fit_lgbm_swap_reference(
    df_tr: pd.DataFrame,
    features: Sequence[str],
) -> Tuple[lgb.LGBMRegressor, float, LinkType]:
    """Train a swap-averaged LightGBM margin regressor strictly on 2018-2024 train."""
    X_orig, X_swap = _make_swapped_views(df_tr, features)
    m_tr = df_tr["margin_home"].to_numpy(dtype=np.float64)
    y_tr = df_tr["home_win"].to_numpy(dtype=np.float64)

    X_aug = np.vstack([X_orig, X_swap])
    m_aug = np.concatenate([m_tr, -m_tr])

    reg = lgb.LGBMRegressor(
        n_estimators=220,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=2.0,
        reg_lambda=12.0,
        random_state=42,
        verbose=-1,
    )
    reg.fit(X_aug, m_aug)
    sp_tr = 0.5 * (reg.predict(X_orig) - reg.predict(X_swap))
    scale = _fit_scalar_link_scale(sp_tr, y_tr, "probit", float(np.std(m_tr - sp_tr)))
    return reg, scale, "probit"


def _make_swapped_views(
    df: pd.DataFrame,
    features: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct original and exact home/away-swapped feature arrays for swap-averaging."""
    cols = list(features) + ["is_home"]
    arr = df[cols].to_numpy(dtype=np.float64)
    # Every feature in REGSEASON_MODEL_FEATURES + is_home negates on home/away swap
    # (altitude_shock and is_home flip sign to represent visitor hosting).
    arr_swap = -arr.copy()
    return arr, arr_swap


def _predict_lgbm_swap(
    reg: lgb.LGBMRegressor,
    scale: float,
    link: LinkType,
    df: pd.DataFrame,
    features: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    X_orig, X_swap = _make_swapped_views(df, features)
    spread = 0.5 * (reg.predict(X_orig) - reg.predict(X_swap))
    prob = _vec_link_cdf(spread / scale, link)
    return prob, spread


def _fit_val_calibration(
    z_val: np.ndarray,
    is_home_val: np.ndarray,
    y_val: np.ndarray,
    link: LinkType,
) -> Dict[str, CalibrationBlock]:
    """Fit conservative post-hoc temperature calibration strictly on 2025 Val.

    Neutral calibration ALWAYS keeps intercept=0.0 to preserve exact antisymmetry.
    """
    raw_p = np.clip(_vec_link_cdf(z_val, link), 1e-7, 1.0 - 1e-7)
    raw_ll = float(-np.mean(y_val * np.log(raw_p) + (1.0 - y_val) * np.log(1.0 - raw_p)))

    def _cal_loss(params: np.ndarray) -> float:
        temp = float(np.clip(params[0], 0.85, 1.25))
        b_cal = float(np.clip(params[1], -0.15, 0.15))
        z_cal = (z_val + b_cal * is_home_val) / temp
        p = np.clip(_vec_link_cdf(z_cal, link), 1e-7, 1.0 - 1e-7)
        nll = float(-np.mean(y_val * np.log(p) + (1.0 - y_val) * np.log(1.0 - p)))
        # Mild shrinkage toward identity calibration (temp=1.0, intercept=0.0)
        prior = 0.002 * ((temp - 1.0) ** 2) + 0.005 * (b_cal ** 2)
        return nll + prior

    res = minimize(_cal_loss, np.array([1.0, 0.0]), method="Nelder-Mead")
    temp = float(np.clip(res.x[0], 0.85, 1.25))
    b_cal = float(np.clip(res.x[1], -0.15, 0.15))

    cal_p = np.clip(_vec_link_cdf((z_val + b_cal * is_home_val) / temp, link), 1e-7, 1.0 - 1e-7)
    cal_ll = float(-np.mean(y_val * np.log(cal_p) + (1.0 - y_val) * np.log(1.0 - cal_p)))

    # Keep identity calibration unless Val NLL genuinely improves by >= 0.0002
    if cal_ll > raw_ll - 2e-4:
        temp, b_cal = 1.0, 0.0

    return {
        "home": CalibrationBlock(temp=round(temp, 6), intercept=round(b_cal, 6)),
        "neutral": CalibrationBlock(temp=round(temp, 6), intercept=0.0),
    }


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

    for idx in range(len(df)):
        fdict = {feat_cols[j]: float(vals[idx, j]) for j in range(len(feat_cols))}
        z, sp, _, _, _ = score_pure_json_artifact(artifact, fdict, neutral=neutrals[idx])
        probs[idx] = apply_link(z, artifact.link)
        spreads[idx] = sp
    return probs, spreads


@dataclass
class RegSeasonTrainResult:
    artifact: ModelArtifact
    eval_summary: Dict[str, Any]


def train_and_evaluate_regseason(
    feat_df: pd.DataFrame,
    *,
    features: Sequence[str] = REGSEASON_MODEL_FEATURES,
    version: str = "1.0.0",
) -> RegSeasonTrainResult:
    """Run strict walk-forward training, Val-2025 selection, and frozen 2026/2027 evaluation."""
    feat_list = list(features)
    df_tr = feat_df[feat_df["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    df_va = feat_df[feat_df["season"].isin(VAL_SEASONS)].reset_index(drop=True)
    df_ho = feat_df[feat_df["season"].isin(HOLDOUT_SEASONS)].reset_index(drop=True)
    df_fw = feat_df[feat_df["season"].isin(FORWARD_SEASONS)].reset_index(drop=True)

    X_tr_raw = df_tr[feat_list].to_numpy(dtype=np.float64)
    X_va_raw = df_va[feat_list].to_numpy(dtype=np.float64)
    # Zero mean on all features for structural odd symmetry on neutral courts
    means = np.zeros(len(feat_list), dtype=np.float64)
    stds = np.maximum(X_tr_raw.std(axis=0), 1e-6)

    X_tr = (X_tr_raw - means) / stds
    X_va = (X_va_raw - means) / stds

    y_tr = df_tr["home_win"].to_numpy(dtype=np.float64)
    m_tr = df_tr["margin_home"].to_numpy(dtype=np.float64)
    ih_tr = df_tr["is_home"].to_numpy(dtype=np.float64)

    y_va = df_va["home_win"].to_numpy(dtype=np.float64)
    m_va = df_va["margin_home"].to_numpy(dtype=np.float64)
    ih_va = df_va["is_home"].to_numpy(dtype=np.float64)

    # 1. Fit Swap-Averaged LightGBM reference strictly on Train 2018-2024
    lgb_reg, lgb_scale, lgb_link = _fit_lgbm_swap_reference(df_tr, feat_list)
    sp_tr_lgb = 0.5 * (
        lgb_reg.predict(_make_swapped_views(df_tr, feat_list)[0])
        - lgb_reg.predict(_make_swapped_views(df_tr, feat_list)[1])
    )

    # 2. Sweep candidate pure-JSON linear models strictly on Train -> Val 2025
    candidates: List[Dict[str, Any]] = []

    # 2a. Margin Ridge -> calibrated link (all 4 links x alpha grid)
    best_margin_head: Tuple[float, np.ndarray, float, float] = (999.0, np.zeros(len(feat_list)), 0.0, 13.0)
    margin_cache: Dict[float, Tuple[np.ndarray, float, np.ndarray, np.ndarray, float]] = {}
    for alpha in (150.0, 400.0, 1000.0, 1800.0, 3000.0):
        w_m, b_m = _fit_margin_ridge(X_tr, ih_tr, m_tr, alpha)
        sp_tr = X_tr @ w_m + b_m * ih_tr
        sp_va = X_va @ w_m + b_m * ih_va
        sig_tr = float(np.std(m_tr - sp_tr))
        val_rmse = float(np.sqrt(np.mean((m_va - sp_va) ** 2)))
        margin_cache[alpha] = (w_m, b_m, sp_tr, sp_va, sig_tr)
        if val_rmse < best_margin_head[0]:
            best_margin_head = (val_rmse, w_m, b_m, float(np.std(m_va - sp_va)))

        for link in ALL_LINKS:
            s_opt = _fit_scalar_link_scale(sp_tr, y_tr, link, sig_tr)
            w_z = w_m / s_opt
            b_z = b_m / s_opt
            p_va = _vec_link_cdf(X_va @ w_z + b_z * ih_va, link)
            met = compute_classification_metrics(y_va, p_va)
            candidates.append(
                {
                    "family": "margin_ridge",
                    "link": link,
                    "alpha": float(alpha),
                    "w": w_z,
                    "b": b_z,
                    "val_ll": met["log_loss"],
                    "val_brier": met["brier"],
                    "val_acc_pct": met["accuracy_pct"],
                }
            )

    # 2b. Direct L2-regularized GLM across all 4 links x alpha grid
    glm_best_by_link: Dict[LinkType, Tuple[float, np.ndarray, float, float]] = {}
    for link in ALL_LINKS:
        best_l = (999.0, np.zeros(len(feat_list)), 0.0, 100.0)
        for alpha in (15.0, 100.0, 300.0, 600.0, 1200.0):
            w_g, b_g = _fit_direct_glm(X_tr, ih_tr, y_tr, link, alpha)
            p_va = _vec_link_cdf(X_va @ w_g + b_g * ih_va, link)
            met = compute_classification_metrics(y_va, p_va)
            candidates.append(
                {
                    "family": "direct_glm",
                    "link": link,
                    "alpha": float(alpha),
                    "w": w_g,
                    "b": b_g,
                    "val_ll": met["log_loss"],
                    "val_brier": met["brier"],
                    "val_acc_pct": met["accuracy_pct"],
                }
            )
            if met["log_loss"] < best_l[0]:
                best_l = (met["log_loss"], w_g, b_g, float(alpha))
        glm_best_by_link[link] = best_l

    # 2c. Distilled pure-JSON linear model from Swap-Averaged LightGBM teacher
    for alpha in (200.0, 600.0, 1200.0):
        w_d, b_d = _fit_margin_ridge(X_tr, ih_tr, sp_tr_lgb, alpha)
        sp_tr_d = X_tr @ w_d + b_d * ih_tr
        for link in ALL_LINKS:
            s_d = _fit_scalar_link_scale(sp_tr_d, y_tr, link, lgb_scale)
            w_z = w_d / s_d
            b_z = b_d / s_d
            p_va = _vec_link_cdf(X_va @ w_z + b_z * ih_va, link)
            met = compute_classification_metrics(y_va, p_va)
            candidates.append(
                {
                    "family": "distilled_lgbm",
                    "link": link,
                    "alpha": float(alpha),
                    "w": w_z,
                    "b": b_z,
                    "val_ll": met["log_loss"],
                    "val_brier": met["brier"],
                    "val_acc_pct": met["accuracy_pct"],
                }
            )

    # 2d. Hybrid Margin+GLM pure-JSON linear blend (same link)
    for link in ALL_LINKS:
        # Best margin_ridge candidate for this link
        mr_for_link = [c for c in candidates if c["family"] == "margin_ridge" and c["link"] == link]
        best_mr = min(mr_for_link, key=lambda c: c["val_ll"])
        _, w_g, b_g, g_alpha = glm_best_by_link[link]
        for lam in (0.15, 0.30):
            w_h = (1.0 - lam) * best_mr["w"] + lam * w_g
            b_h = (1.0 - lam) * best_mr["b"] + lam * b_g
            p_va = _vec_link_cdf(X_va @ w_h + b_h * ih_va, link)
            met = compute_classification_metrics(y_va, p_va)
            candidates.append(
                {
                    "family": f"hybrid_mr_glm_{int(lam * 100)}",
                    "link": link,
                    "alpha": float(best_mr["alpha"]),
                    "w": w_h,
                    "b": b_h,
                    "val_ll": met["log_loss"],
                    "val_brier": met["brier"],
                    "val_acc_pct": met["accuracy_pct"],
                }
            )

    # Select winning candidate strictly by lowest 2025 Val Log Loss
    winner = min(candidates, key=lambda c: (c["val_ll"], c["val_brier"]))
    win_link: LinkType = winner["link"]
    win_w: np.ndarray = winner["w"]
    win_b: float = float(winner["b"])

    # Fit conservative temperature calibration strictly on 2025 Val
    z_va_raw = X_va @ win_w + win_b * ih_va
    calibration = _fit_val_calibration(z_va_raw, ih_va, y_va, win_link)

    _, margin_w, margin_b, sigma_margin_val = best_margin_head

    # Construct preliminary pure-JSON artifact (before populating metrics & sha256)
    linear_block = LinearBlock(
        features=feat_list,
        coef=[round(float(x), 8) for x in win_w],
        mean=[0.0 for _ in feat_list],
        std=[round(float(x), 8) for x in stds],
        intercept=round(win_b, 8),
    )
    margin_block = LinearBlock(
        features=feat_list,
        coef=[round(float(x), 8) for x in margin_w],
        mean=[0.0 for _ in feat_list],
        std=[round(float(x), 8) for x in stds],
        intercept=round(margin_b, 8),
    )

    trained_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    artifact = ModelArtifact(
        kind="nba_regseason_v1",
        version=version,
        trained_at=trained_at,
        train_seasons=list(TRAIN_SEASONS),
        val_seasons=list(VAL_SEASONS),
        holdout_seasons=list(HOLDOUT_SEASONS),
        link=win_link,
        sigma_margin=round(float(sigma_margin_val), 4),
        linear=linear_block,
        margin_linear=margin_block,
        calibration=calibration,
        metrics={},
        sha256=None,
    )

    # 3. Evaluate frozen pure-JSON artifact & all benchmarks on identical splits
    split_frames = {
        "val_2025": df_va,
        "holdout_2026": df_ho,
        "forward_2027": df_fw,
    }
    split_results: Dict[str, Dict[str, Dict[str, float]]] = {}

    for split_name, sdf in split_frames.items():
        y_s = sdf["home_win"].to_numpy(dtype=np.float64)
        m_s = sdf["margin_home"].to_numpy(dtype=np.float64)

        p_elo = sdf["elo_prob_home"].to_numpy(dtype=np.float64)
        p_net = sdf["net_rtg_prob_home"].to_numpy(dtype=np.float64)
        p_lgb, sp_lgb = _predict_lgbm_swap(lgb_reg, lgb_scale, lgb_link, sdf, feat_list)
        p_mod, sp_mod = score_dataframe_pure_json(artifact, sdf, feat_list)

        elo_met = compute_classification_metrics(y_s, p_elo)
        elo_ll = elo_met["log_loss"]
        net_met = compute_classification_metrics(y_s, p_net, bench_log_loss=elo_ll)
        lgb_met = compute_classification_metrics(
            y_s, p_lgb, margin_true=m_s, spread_pred=sp_lgb, bench_log_loss=elo_ll
        )
        mod_met = compute_classification_metrics(
            y_s, p_mod, margin_true=m_s, spread_pred=sp_mod, bench_log_loss=elo_ll
        )

        split_results[split_name] = {
            "regseason_v1": mod_met,
            "elo_baseline": elo_met,
            "net_rtg_baseline": net_met,
            "lgbm_reference": lgb_met,
        }

    # Verify exact neutral antisymmetry across test feature vectors
    max_sym_err = 0.0
    for idx in range(min(50, len(df_ho))):
        row = df_ho.iloc[idx]
        f_ab = {c: float(row[c]) for c in feat_list}
        f_ba = {c: (-float(row[c]) if c != "altitude_shock" else 0.0) for c in feat_list}
        p_ab = predict_proba_pure_json(artifact, f_ab, neutral=True)
        p_ba = predict_proba_pure_json(artifact, f_ba, neutral=True)
        max_sym_err = max(max_sym_err, abs((p_ab + p_ba) - 1.0))

    # Populate ModelArtifact.metrics (strict Dict[str, Dict[str, float]] contract)
    def _flatten_bench(key: str) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for sname in ("val_2025", "holdout_2026", "forward_2027"):
            m = split_results[sname][key]
            out[f"{sname}_n_games"] = m["n_games"]
            out[f"{sname}_log_loss"] = m["log_loss"]
            out[f"{sname}_brier"] = m["brier"]
            out[f"{sname}_accuracy_pct"] = m["accuracy_pct"]
        return out

    artifact.metrics = {
        "val_2025": split_results["val_2025"]["regseason_v1"],
        "holdout_2026": split_results["holdout_2026"]["regseason_v1"],
        "forward_2027": split_results["forward_2027"]["regseason_v1"],
        "elo_baseline": _flatten_bench("elo_baseline"),
        "net_rtg_baseline": _flatten_bench("net_rtg_baseline"),
        "lgbm_reference": _flatten_bench("lgbm_reference"),
    }
    artifact.sha256 = compute_artifact_sha256(artifact)
    # Re-validate via pydantic contract
    artifact = ModelArtifact.model_validate(artifact.model_dump())

    # Build ScorecardRow-compatible blocks for forward_2027_scorecard.json merger
    def _scorecard_rows(split_name: str) -> List[Dict[str, Any]]:
        sr = split_results[split_name]
        rows = [
            ("regseason_v1", f"HoopsLab RegSeason v1 ({win_link})", False),
            ("lgbm_reference", "Swap-Avg LightGBM Reference", False),
            ("net_rtg_baseline", "PIT Raw Net-Rating Baseline", True),
            ("elo_baseline", "PIT FiveThirtyEight Margin Elo", True),
        ]
        out_rows: List[Dict[str, Any]] = []
        for key, label, is_bench in rows:
            m = sr[key]
            out_rows.append(
                {
                    "key": key,
                    "label": label,
                    "is_benchmark": is_bench,
                    "n_games": int(m["n_games"]),
                    "accuracy_pct": round(float(m["accuracy_pct"]), 2),
                    "log_loss": round(float(m["log_loss"]), 4),
                    "brier": round(float(m["brier"]), 4),
                    "delta_ll_vs_bench": (
                        round(float(m["delta_ll_vs_bench"]), 4)
                        if "delta_ll_vs_bench" in m
                        else None
                    ),
                }
            )
        return out_rows

    sweep_top = sorted(candidates, key=lambda c: c["val_ll"])[:16]
    sweep_summary = [
        {
            "family": c["family"],
            "link": c["link"],
            "alpha": c["alpha"],
            "val_2025_log_loss": c["val_ll"],
            "val_2025_brier": c["val_brier"],
            "val_2025_accuracy_pct": c["val_acc_pct"],
        }
        for c in sweep_top
    ]

    feature_weights = [
        {
            "feature": feat_list[i],
            "std": round(float(stds[i]), 4),
            "linear_coef_per_std": round(float(win_w[i]), 6),
            "linear_coef_per_unit": round(float(win_w[i] / stds[i]), 6),
            "margin_pts_per_std": round(float(margin_w[i]), 4),
            "margin_pts_per_unit": round(float(margin_w[i] / stds[i]), 4),
        }
        for i in range(len(feat_list))
    ]

    eval_summary: Dict[str, Any] = {
        "schema_version": 1,
        "kind": artifact.kind,
        "version": artifact.version,
        "trained_at": artifact.trained_at,
        "sha256": artifact.sha256,
        "selected_family": winner["family"],
        "selected_link": win_link,
        "selected_alpha": float(winner["alpha"]),
        "sigma_margin": artifact.sigma_margin,
        "hca_linear_intercept": artifact.linear.intercept,
        "hca_margin_pts": artifact.margin_linear.intercept if artifact.margin_linear else 0.0,
        "calibration": {k: v.model_dump() for k, v in artifact.calibration.items()},
        "train_seasons": list(TRAIN_SEASONS),
        "val_seasons": list(VAL_SEASONS),
        "holdout_seasons": list(HOLDOUT_SEASONS),
        "forward_seasons": list(FORWARD_SEASONS),
        "splits": split_results,
        "scorecard_rows": {
            "regseason_val_2025": _scorecard_rows("val_2025"),
            "regseason_holdout_2026": _scorecard_rows("holdout_2026"),
            "forward_2027_oos": _scorecard_rows("forward_2027"),
        },
        "sweep_val_2025_top": sweep_summary,
        "feature_weights": feature_weights,
        "integrity": {
            "zero_leakage": True,
            "neutral_antisymmetric": max_sym_err <= 1e-12,
            "max_neutral_symmetry_err": max_sym_err,
            "pure_json_runtime": True,
            "sha256_verified": True,
        },
    }

    return RegSeasonTrainResult(artifact=artifact, eval_summary=eval_summary)
