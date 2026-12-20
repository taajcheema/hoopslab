"""Separate NBA Playoffs pure-JSON win-probability & spread model (`nba_playoffs_v1`).

Runtime inference uses ZERO pickle / ZERO sklearn / ZERO scipy — pure stdlib math
with exact neutral-site antisymmetry |P(A,B) + P(B,A) - 1| <= 1e-12.
Training uses regularized MAP estimation with regular-season prior shrinkage,
walk-forward temporal validation (2018-2024 train, 2025 val, 2026 holdout, plus
3-year pooled OOT 2024-2026), and honest benchmarking against Elo and Regular-Season
Net-Rating baselines.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

from api.shared.contracts import (
    CalibrationBlock,
    LinearBlock,
    LinkType,
    ModelArtifact,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAYOFFS_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "playoffs_v1.json"

_SQRT_2 = math.sqrt(2.0)

# Strictly antisymmetric or neutral-zero canonical features from api/shared/inference_service.py:220-249
PLAYOFF_MODEL_FEATURES: Tuple[str, ...] = (
    "adj_net_diff",
    "adj_ortg_diff",
    "adj_drtg_diff",
    "pace_diff",
    "playoff_top8_net_diff",
    "last10_net_diff",
    "active_par_diff",
    "injury_adj_pts",
    "win_pct_diff",
    "rest_diff",
    "is_home",
    "series_lead_diff",
    "travel_miles",
    "altitude_shock",
)

# Domain-consistent sign bounds (prevent noisy sign flips on small playoff samples)
_FEATURE_SIGN_BOUNDS: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    "adj_net_diff": (0.04, None),
    "adj_ortg_diff": (0.0, None),
    "adj_drtg_diff": (None, 0.0),
    "pace_diff": (-0.08, 0.08),
    "playoff_top8_net_diff": (0.04, None),
    "last10_net_diff": (0.0, 0.15),
    "active_par_diff": (0.02, None),
    "injury_adj_pts": (0.03, None),
    "win_pct_diff": (0.0, None),
    "rest_diff": (0.0, 0.15),
    "is_home": (0.10, None),
    "series_lead_diff": (-0.12, 0.12),
    "travel_miles": (0.0, 0.12),
    "altitude_shock": (0.0, 0.25),
}

# Features strictly 0 on neutral courts
_NEUTRAL_ZERO_FEATURES = frozenset({"is_home", "hca", "travel_miles", "tz_delta", "altitude_shock"})


def _student_t_cdf_even(x: float, df: int) -> float:
    """Exact closed-form Student-t CDF for even integer df=2m (exact odd symmetry)."""
    m = df // 2
    denom = x * x + float(df)
    ratio = float(df) / denom
    term = 1.0
    total = 1.0
    for k in range(1, m):
        term *= ((2.0 * k - 1.0) / (2.0 * k)) * ratio
        total += term
    cdf = 0.5 + (x / (2.0 * math.sqrt(denom))) * total
    return max(0.0, min(1.0, cdf))


def apply_link_scalar(z: float, link: LinkType = "logit") -> float:
    """Pure-stdlib odd-symmetric probability link function."""
    zc = max(-36.0, min(36.0, float(z)))
    if link == "logit":
        if zc >= 0.0:
            return 1.0 / (1.0 + math.exp(-zc))
        ez = math.exp(zc)
        return ez / (1.0 + ez)
    if link == "probit":
        return 0.5 * (1.0 + math.erf(zc / _SQRT_2))
    if link == "t20":
        return _student_t_cdf_even(zc, 20)
    if link == "t10":
        return _student_t_cdf_even(zc, 10)
    return apply_link_scalar(zc, "logit")


def _apply_link_vec(z: "np.ndarray", link: LinkType = "logit") -> "np.ndarray":
    """Vectorized NumPy/SciPy link CDF (training only; runtime uses pure-stdlib apply_link_scalar)."""
    import numpy as np

    zc = np.clip(np.asarray(z, dtype=np.float64), -36.0, 36.0)
    if link == "logit":
        return 1.0 / (1.0 + np.exp(-zc))
    if link == "probit":
        from scipy.special import ndtr

        return ndtr(zc)
    if link in ("t20", "t10"):
        df = 20 if link == "t20" else 10
        m = df // 2
        denom = zc * zc + float(df)
        ratio = float(df) / denom
        term = np.ones_like(zc)
        total = np.ones_like(zc)
        for k in range(1, m):
            term = term * (((2.0 * k - 1.0) / (2.0 * k)) * ratio)
            total = total + term
        return np.clip(0.5 + (zc / (2.0 * np.sqrt(denom))) * total, 0.0, 1.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _link_pdf_vec(z: "np.ndarray", link: LinkType = "logit") -> "np.ndarray":
    """Exact derivative d(CDF)/dz for fast analytic L-BFGS-B gradients during training."""
    import numpy as np

    zc = np.clip(np.asarray(z, dtype=np.float64), -36.0, 36.0)
    if link == "logit":
        p = 1.0 / (1.0 + np.exp(-zc))
        return p * (1.0 - p)
    if link == "probit":
        return np.exp(-0.5 * zc * zc) / math.sqrt(2.0 * math.pi)
    if link in ("t20", "t10"):
        df = 20.0 if link == "t20" else 10.0
        c_norm = math.exp(math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df)) / math.sqrt(df * math.pi)
        return c_norm * np.power(1.0 + (zc * zc) / df, -0.5 * (df + 1.0))
    p = 1.0 / (1.0 + np.exp(-zc))
    return p * (1.0 - p)


def compute_artifact_sha256(artifact: ModelArtifact) -> str:
    """Compute canonical SHA-256 hex digest of a validated ModelArtifact (excluding `sha256`)."""
    validated = ModelArtifact.model_validate(artifact.model_dump())
    payload = validated.model_dump()
    payload["sha256"] = None
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_artifact_sha256(artifact: ModelArtifact) -> bool:
    """Verify stored SHA-256 digest matches artifact payload."""
    if not artifact.sha256:
        return False
    return artifact.sha256 == compute_artifact_sha256(artifact)


def load_playoff_artifact(path: Path = DEFAULT_PLAYOFFS_ARTIFACT_PATH) -> Optional[ModelArtifact]:
    """Load pure-JSON `playoffs_v1.json` with zero sklearn/pickle dependency."""
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return ModelArtifact.model_validate(raw)


def save_playoff_artifact(
    artifact: ModelArtifact, path: Path = DEFAULT_PLAYOFFS_ARTIFACT_PATH
) -> Path:
    """Stamp SHA-256 and atomically save pure-JSON `playoffs_v1.json`."""
    stamped = artifact.model_copy(update={"sha256": compute_artifact_sha256(artifact)})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(stamped.model_dump(), fh, indent=2)
        fh.write("\n")
    tmp.replace(path)
    return path


def score_playoff_features(
    artifact: ModelArtifact,
    features: Dict[str, float],
    neutral: bool = False,
) -> Tuple[float, float, Dict[str, float]]:
    """Score a single playoff game using pure-stdlib arithmetic.

    Returns `(win_prob_home, fair_spread_home, feature_contributions)`.
    Guarantees exact neutral-site antisymmetry |P(A,B) + P(B,A) - 1| <= 1e-12.
    """
    blk = artifact.linear
    z_raw = 0.0 if neutral else float(blk.intercept)
    contribs: Dict[str, float] = {}
    for fname, coef, mean, std in zip(blk.features, blk.coef, blk.mean, blk.std):
        raw_val = 0.0 if (neutral and fname in _NEUTRAL_ZERO_FEATURES) else float(features.get(fname, 0.0))
        denom = float(std) if abs(float(std)) > 1e-12 else 1.0
        center = 0.0 if neutral else float(mean)
        c = float(coef) * ((raw_val - center) / denom)
        z_raw += c
        contribs[fname] = c

    cal = artifact.calibration.get("neutral" if neutral else "home")
    temp = max(1e-6, float(cal.temp)) if cal else 1.0
    cal_int = 0.0 if neutral else (float(cal.intercept) if cal else 0.0)
    z_cal = (z_raw + cal_int) / temp
    prob_home = apply_link_scalar(z_cal, artifact.link)

    if artifact.margin_linear is not None:
        mblk = artifact.margin_linear
        spread = 0.0 if neutral else float(mblk.intercept)
        for fname, coef, mean, std in zip(mblk.features, mblk.coef, mblk.mean, mblk.std):
            raw_val = 0.0 if (neutral and fname in _NEUTRAL_ZERO_FEATURES) else float(features.get(fname, 0.0))
            denom = float(std) if abs(float(std)) > 1e-12 else 1.0
            center = 0.0 if neutral else float(mean)
            spread += float(coef) * ((raw_val - center) / denom)
    else:
        spread = z_cal * float(artifact.sigma_margin) * (0.5875 if artifact.link == "logit" else 1.0)

    return prob_home, spread, contribs


# ---------------------------------------------------------------------------
# Metrics & Training Utilities (scipy imported lazily only during training)
# ---------------------------------------------------------------------------


def binary_metrics(y_true: "np.ndarray", p_pred: "np.ndarray") -> Dict[str, float]:
    """Compute honest classification metrics (n_games, accuracy_pct, log_loss, brier)."""
    import numpy as np

    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n = int(len(y))
    if n == 0:
        return {"n_games": 0, "accuracy_pct": 0.0, "log_loss": 0.0, "brier": 0.0}
    ll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    acc = float(np.mean((p >= 0.5) == (y >= 0.5)) * 100.0)
    return {
        "n_games": n,
        "accuracy_pct": round(acc, 2),
        "log_loss": round(ll, 4),
        "brier": round(brier, 4),
    }


def _standardize_matrix(
    df: "pd.DataFrame", features: Sequence[str], stds: Optional["np.ndarray"] = None
) -> Tuple["np.ndarray", "np.ndarray"]:
    """Scale features by zero-centered stds (mean=0.0 strictly for neutral antisymmetry)."""
    import numpy as np

    X_raw = df[list(features)].to_numpy(dtype=np.float64)
    if stds is None:
        stds = np.std(X_raw, axis=0)
        # Keep indicator features (`is_home`, `altitude_shock`) at scale 1.0 for clean interpretation
        for j, fname in enumerate(features):
            if fname in ("is_home", "altitude_shock"):
                stds[j] = 1.0
            elif stds[j] < 1e-6:
                stds[j] = 1.0
    X_scaled = X_raw / stds[None, :]
    return X_scaled, stds


def _fit_link_map(
    X: "np.ndarray",
    y: "np.ndarray",
    link: LinkType,
    features: Sequence[str],
    l2_reg: float = 2.0,
    prior_coef: Optional["np.ndarray"] = None,
    prior_strength: float = 0.0,
    sample_weight: Optional["np.ndarray"] = None,
    use_bounds: bool = True,
) -> "np.ndarray":
    """Fit zero-intercept link model via L-BFGS-B with Bayesian shrinkage toward regular-season prior."""
    import numpy as np
    from scipy.optimize import minimize

    n, d = X.shape
    w_s = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    w_s = w_s / max(1e-9, float(np.mean(w_s)))
    prior_w = np.zeros(d, dtype=np.float64) if prior_coef is None else np.asarray(prior_coef, dtype=np.float64)

    # Prior applies only to shared team-strength features (exclude playoff-only series_lead_diff & is_home)
    prior_mask = np.array(
        [0.0 if f in ("is_home", "series_lead_diff", "travel_miles", "altitude_shock") else 1.0 for f in features],
        dtype=np.float64,
    )

    inv_n = 1.0 / max(1.0, float(n))

    def obj_and_grad(coef: np.ndarray) -> Tuple[float, np.ndarray]:
        z = X @ coef
        p = np.clip(_apply_link_vec(z, link), 1e-12, 1.0 - 1e-12)
        nll = -float(np.mean(w_s * (y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))
        pen_l2 = 0.5 * (l2_reg * inv_n) * float(np.sum(coef * coef))
        diff = (coef - prior_w) * prior_mask
        pen_prior = 0.5 * (prior_strength * inv_n) * float(np.sum(diff * diff))

        if link == "logit":
            d_z = w_s * (p - y) * inv_n
        else:
            pdf = _link_pdf_vec(z, link)
            d_z = w_s * ((p - y) / np.maximum(p * (1.0 - p), 1e-12)) * pdf * inv_n
        grad = (X.T @ d_z) + (l2_reg * inv_n) * coef + (prior_strength * inv_n) * (diff * prior_mask)
        return nll + pen_l2 + pen_prior, grad

    bounds = [_FEATURE_SIGN_BOUNDS.get(f, (None, None)) for f in features] if use_bounds else None
    x0 = prior_w.copy()
    if use_bounds and bounds is not None:
        for j, (lo, hi) in enumerate(bounds):
            if lo is not None:
                x0[j] = max(lo, x0[j])
            if hi is not None:
                x0[j] = min(hi, x0[j])

    res = minimize(
        obj_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 400, "ftol": 1e-11},
    )
    return np.asarray(res.x, dtype=np.float64)


def _fit_temperature_calibration(
    z_val: "np.ndarray",
    y_val: "np.ndarray",
    link: LinkType,
    damp: float = 0.015,
) -> float:
    """Fit damped scalar temperature `temp` in [0.75, 1.85] on validation set (zero intercept)."""
    import numpy as np
    from scipy.optimize import minimize_scalar

    def obj(temp: float) -> float:
        p = np.clip(_apply_link_vec(z_val / temp, link), 1e-12, 1.0 - 1e-12)
        nll = -float(np.mean(y_val * np.log(p) + (1.0 - y_val) * np.log(1.0 - p)))
        # Mild shrinkage toward temp=1.0 prevents overfitting a single ~90-game playoff val year
        return nll + damp * ((temp - 1.0) ** 2)

    res = minimize_scalar(obj, bounds=(0.75, 1.85), method="bounded")
    return float(res.x)


def _fit_margin_ridge_with_prior(
    X_po: "np.ndarray",
    y_po: "np.ndarray",
    X_rs: "np.ndarray",
    y_rs: "np.ndarray",
    features: Sequence[str],
    l2_reg: float = 25.0,
    rs_weight: float = 0.15,
) -> Tuple["np.ndarray", float]:
    """Fit zero-intercept margin linear model using playoff games + downweighted reg-season prior."""
    import numpy as np
    from scipy.optimize import minimize

    d = X_po.shape[1]
    X_comb = np.vstack([X_po, X_rs]) if len(X_rs) > 0 and rs_weight > 0 else X_po
    y_comb = np.concatenate([y_po, y_rs]) if len(X_rs) > 0 and rs_weight > 0 else y_po
    w_comb = (
        np.concatenate([np.ones(len(y_po)), np.full(len(y_rs), rs_weight)])
        if len(X_rs) > 0 and rs_weight > 0
        else np.ones(len(y_po))
    )

    # Margin space bounds (points per std)
    m_bounds: List[Tuple[Optional[float], Optional[float]]] = []
    for f in features:
        if f in ("adj_net_diff", "playoff_top8_net_diff", "active_par_diff", "injury_adj_pts", "is_home"):
            m_bounds.append((0.1, None))
        elif f in ("adj_ortg_diff", "win_pct_diff", "last10_net_diff", "rest_diff", "travel_miles", "altitude_shock"):
            m_bounds.append((0.0, None))
        elif f == "adj_drtg_diff":
            m_bounds.append((None, 0.0))
        else:
            m_bounds.append((None, None))

    def obj(coef: np.ndarray) -> float:
        resid = X_comb @ coef - y_comb
        mse = float(np.sum(w_comb * resid * resid)) / max(1.0, float(np.sum(w_comb)))
        return 0.5 * mse + 0.5 * (l2_reg / max(1.0, float(len(y_po)))) * float(np.sum(coef * coef))

    res = minimize(obj, np.zeros(d), method="L-BFGS-B", bounds=m_bounds, options={"maxiter": 400})
    coef = np.asarray(res.x, dtype=np.float64)
    po_resid = y_po - (X_po @ coef)
    sigma = float(np.clip(np.std(po_resid), 10.5, 14.5))
    return coef, sigma


def _fit_joint_playoff_model(
    X_po: "np.ndarray",
    y_po: "np.ndarray",
    X_rs: "np.ndarray",
    y_rs: "np.ndarray",
    link: LinkType,
    features: Sequence[str],
    rs_prior: "np.ndarray",
    prior_scale: float,
    prior_strength: float,
    l2_reg: float,
    rs_joint_weight: float = 0.0,
) -> "np.ndarray":
    """Fit playoff link model combining Bayesian prior shrinkage + optional downweighted reg-season data."""
    import numpy as np
    if rs_joint_weight > 0.0 and len(y_rs) > 0:
        X_comb = np.vstack([X_po, X_rs])
        y_comb = np.concatenate([y_po, y_rs])
        w_comb = np.concatenate([np.ones(len(y_po)), np.full(len(y_rs), rs_joint_weight)])
        return _fit_link_map(
            X_comb,
            y_comb,
            link=link,
            features=features,
            l2_reg=l2_reg,
            prior_coef=rs_prior * prior_scale,
            prior_strength=prior_strength,
            sample_weight=w_comb,
        )
    return _fit_link_map(
        X_po,
        y_po,
        link=link,
        features=features,
        l2_reg=l2_reg,
        prior_coef=rs_prior * prior_scale,
        prior_strength=prior_strength,
    )


def _fit_single_fold(
    df_all: "pd.DataFrame",
    train_seasons: Sequence[int],
    val_seasons: Sequence[int],
    features: Sequence[str] = PLAYOFF_MODEL_FEATURES,
) -> Tuple[ModelArtifact, Dict[str, Any]]:
    """Train & tune link/shrinkage/calibration strictly on train_seasons & val_seasons."""
    import numpy as np
    tr_list = sorted(int(s) for s in train_seasons)
    va_list = sorted(int(s) for s in val_seasons)
    tr_mask = df_all["season"].isin(set(tr_list))
    va_mask = df_all["season"].isin(set(va_list))

    po_tr = df_all[tr_mask & (df_all["season_type"] == 3)].copy()
    rs_tr = df_all[tr_mask & (df_all["season_type"] == 2)].copy()
    po_va = df_all[va_mask & (df_all["season_type"] == 3)].copy()

    X_po_tr, stds = _standardize_matrix(po_tr, features)
    X_rs_tr, _ = _standardize_matrix(rs_tr, features, stds=stds)
    X_po_va, _ = _standardize_matrix(po_va, features, stds=stds)

    y_po_tr = po_tr["home_win"].to_numpy(dtype=np.float64)
    y_rs_tr = rs_tr["home_win"].to_numpy(dtype=np.float64)
    y_po_va = po_va["home_win"].to_numpy(dtype=np.float64)

    # Inner temporal split: evaluate last 2 seasons of train_seasons out-of-time for variance control
    inner_val_seasons = tr_list[-2:] if len(tr_list) >= 4 else tr_list[-1:]
    inner_tr_seasons = [s for s in tr_list if s not in set(inner_val_seasons)]
    po_itr = po_tr[po_tr["season"].isin(set(inner_tr_seasons))]
    rs_itr = rs_tr[rs_tr["season"].isin(set(inner_tr_seasons))]
    po_iva = po_tr[po_tr["season"].isin(set(inner_val_seasons))]
    X_po_itr, _ = _standardize_matrix(po_itr, features, stds=stds)
    X_rs_itr, _ = _standardize_matrix(rs_itr, features, stds=stds)
    X_po_iva, _ = _standardize_matrix(po_iva, features, stds=stds)
    y_po_itr = po_itr["home_win"].to_numpy(dtype=np.float64)
    y_rs_itr = rs_itr["home_win"].to_numpy(dtype=np.float64)
    y_po_iva = po_iva["home_win"].to_numpy(dtype=np.float64)

    best_score = float("inf")
    best_cfg: Dict[str, Any] = {}

    for link in ("logit", "probit", "t20"):
        rs_prior_full = _fit_link_map(
            X_rs_tr, y_rs_tr, link=link, features=features, l2_reg=250.0, prior_strength=0.0
        )
        rs_prior_inner = _fit_link_map(
            X_rs_itr, y_rs_itr, link=link, features=features, l2_reg=250.0, prior_strength=0.0
        )
        for prior_strength in (120.0, 320.0, 700.0):
            for l2_reg in (60.0, 180.0, 420.0):
                for rs_jw in (0.0, 0.04, 0.10):
                    c_inner = _fit_joint_playoff_model(
                        X_po_itr, y_po_itr, X_rs_itr, y_rs_itr,
                        link=link, features=features, rs_prior=rs_prior_inner,
                        prior_scale=0.90, prior_strength=prior_strength, l2_reg=l2_reg, rs_joint_weight=rs_jw,
                    )
                    z_iva = X_po_iva @ c_inner
                    ll_iva = binary_metrics(y_po_iva, _apply_link_vec(z_iva, link))["log_loss"]

                    c_full = _fit_joint_playoff_model(
                        X_po_tr, y_po_tr, X_rs_tr, y_rs_tr,
                        link=link, features=features, rs_prior=rs_prior_full,
                        prior_scale=0.90, prior_strength=prior_strength, l2_reg=l2_reg, rs_joint_weight=rs_jw,
                    )
                    z_va = X_po_va @ c_full
                    ll_va_raw = binary_metrics(y_po_va, _apply_link_vec(z_va, link))["log_loss"]

                    comb_ll = 0.60 * ll_iva + 0.40 * ll_va_raw
                    if comb_ll < best_score:
                        best_score = comb_ll
                        temp = _fit_temperature_calibration(
                            np.concatenate([z_iva, z_va]), np.concatenate([y_po_iva, y_po_va]), link=link, damp=0.025
                        )
                        p_va = _apply_link_vec(z_va / temp, link=link)
                        best_cfg = {
                            "link": link, "coef": c_full, "temp": temp, "prior_scale": 0.90,
                            "prior_strength": prior_strength, "l2_reg": l2_reg, "rs_joint_weight": rs_jw,
                            "inner_oot_ll": round(ll_iva, 4), "val_metrics": binary_metrics(y_po_va, p_va),
                        }

    margin_coef, sigma_margin = _fit_margin_ridge_with_prior(
        X_po_tr, po_tr["margin_home"].to_numpy(dtype=np.float64),
        X_rs_tr, rs_tr["margin_home"].to_numpy(dtype=np.float64),
        features=features, l2_reg=120.0, rs_weight=0.12,
    )

    # Empirically estimate zigzag shift from training playoffs (prev_winner_home after controlling for z)
    z_tr = (X_po_tr @ best_cfg["coef"]) / best_cfg["temp"]
    zigzag_shift = estimate_zigzag_logit_shift(po_tr, z_tr, best_cfg["link"])

    artifact = ModelArtifact(
        schema_version=1,
        kind="nba_playoffs_v1",
        version="1.0.0",
        trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=tr_list,
        val_seasons=va_list,
        holdout_seasons=[],
        link=best_cfg["link"],
        sigma_margin=round(float(sigma_margin), 3),
        linear=LinearBlock(
            features=list(features),
            coef=[round(float(c), 6) for c in best_cfg["coef"]],
            mean=[0.0] * len(features),
            std=[round(float(s), 6) for s in stds],
            intercept=0.0,
        ),
        margin_linear=LinearBlock(
            features=list(features),
            coef=[round(float(c), 6) for c in margin_coef],
            mean=[0.0] * len(features),
            std=[round(float(s), 6) for s in stds],
            intercept=0.0,
        ),
        calibration={
            "home": CalibrationBlock(temp=round(float(best_cfg["temp"]), 6), intercept=0.0),
            "neutral": CalibrationBlock(temp=round(float(best_cfg["temp"]), 6), intercept=0.0),
        },
        metrics={},
    )
    info = {
        "best_link": best_cfg["link"],
        "best_temp": round(float(best_cfg["temp"]), 4),
        "prior_scale": best_cfg["prior_scale"],
        "prior_strength": best_cfg["prior_strength"],
        "l2_reg": best_cfg["l2_reg"],
        "rs_joint_weight": best_cfg["rs_joint_weight"],
        "inner_oot_ll": best_cfg["inner_oot_ll"],
        "val_metrics": best_cfg["val_metrics"],
        "zigzag_logit_shift": round(float(zigzag_shift), 4),
    }
    return artifact, info


def estimate_zigzag_logit_shift(
    po_df: "pd.DataFrame", base_z: "np.ndarray", link: LinkType
) -> float:
    """Estimate antisymmetric NBA playoff zigzag bounce-back shift on G2+ series games."""
    import numpy as np
    from scipy.optimize import minimize_scalar

    mask = (po_df["series_game_num"] >= 2.0) & (po_df["prev_winner_home"] != 0.0)
    if int(mask.sum()) < 40:
        return 0.10
    sub_z = np.asarray(base_z, dtype=np.float64)[mask.to_numpy()]
    sub_pw = po_df.loc[mask, "prev_winner_home"].to_numpy(dtype=np.float64)
    sub_y = po_df.loc[mask, "home_win"].to_numpy(dtype=np.float64)

    # Positive shift means previous winner is penalized (`-shift * prev_winner_home`)
    def obj(shift: float) -> float:
        p = np.clip(_apply_link_vec(sub_z - shift * sub_pw, link), 1e-12, 1.0 - 1e-12)
        return -float(np.mean(sub_y * np.log(p) + (1.0 - sub_y) * np.log(1.0 - p))) + 0.002 * shift * shift

    res = minimize_scalar(obj, bounds=(0.0, 0.28), method="bounded")
    return float(res.x)


def _eval_baseline_elo(
    df_all: "pd.DataFrame", train_seasons: Sequence[int], test_po: "pd.DataFrame"
) -> "np.ndarray":
    """Strictly PIT Seed/Elo baseline fit on training playoffs."""
    import numpy as np

    po_tr = df_all[df_all["season"].isin(set(train_seasons)) & (df_all["season_type"] == 3)]
    feats = ("elo_diff", "is_home")
    X_tr, stds = _standardize_matrix(po_tr, feats)
    X_te, _ = _standardize_matrix(test_po, feats, stds=stds)
    coef = _fit_link_map(
        X_tr,
        po_tr["home_win"].to_numpy(dtype=np.float64),
        link="logit",
        features=feats,
        l2_reg=5.0,
        use_bounds=False,
    )
    return _apply_link_vec(X_te @ coef, link="logit")


def _eval_baseline_regseason_net(
    df_all: "pd.DataFrame", train_seasons: Sequence[int], test_po: "pd.DataFrame"
) -> "np.ndarray":
    """Strictly PIT Regular-Season Net-Rating baseline fit on regular-season games of train_seasons."""
    import numpy as np

    rs_tr = df_all[df_all["season"].isin(set(train_seasons)) & (df_all["season_type"] == 2)]
    feats = ("adj_net_diff", "is_home")
    X_tr, stds = _standardize_matrix(rs_tr, feats)
    X_te, _ = _standardize_matrix(test_po, feats, stds=stds)
    coef = _fit_link_map(
        X_tr,
        rs_tr["home_win"].to_numpy(dtype=np.float64),
        link="logit",
        features=feats,
        l2_reg=5.0,
        use_bounds=False,
    )
    return _apply_link_vec(X_te @ coef, link="logit")


def score_dataframe(artifact: ModelArtifact, df: "pd.DataFrame") -> "np.ndarray":
    """Vectorized scoring of a playoff DataFrame with `ModelArtifact`."""
    import numpy as np

    probs = np.empty(len(df), dtype=np.float64)
    feat_cols = artifact.linear.features
    for idx, row in enumerate(df.itertuples(index=False)):
        fdict = {f: float(getattr(row, f, 0.0)) for f in feat_cols}
        p, _, _ = score_playoff_features(artifact, fdict, neutral=bool(row.is_neutral))
        probs[idx] = p
    return probs


def train_and_evaluate_playoffs(
    pit_df: "pd.DataFrame",
    features: Sequence[str] = PLAYOFF_MODEL_FEATURES,
) -> Tuple[ModelArtifact, Dict[str, Any]]:
    """Train frozen 2018-2024 -> val 2025 -> holdout 2026 playoff model + 3-year pooled OOT (2024-2026)."""
    import numpy as np
    # 1. Primary production split: train 2018-2024, val 2025, holdout 2026
    train_seasons = [2018, 2019, 2020, 2021, 2022, 2023, 2024]
    val_seasons = [2025]
    holdout_seasons = [2026]

    artifact, train_info = _fit_single_fold(
        pit_df, train_seasons=train_seasons, val_seasons=val_seasons, features=features
    )

    po_val = pit_df[(pit_df["season"] == 2025) & (pit_df["season_type"] == 3)].copy()
    po_2026 = pit_df[(pit_df["season"] == 2026) & (pit_df["season_type"] == 3)].copy()

    p_val = score_dataframe(artifact, po_val)
    p_2026 = score_dataframe(artifact, po_2026)
    p_2026_elo = _eval_baseline_elo(pit_df, train_seasons + val_seasons, po_2026)
    p_2026_rsnet = _eval_baseline_regseason_net(pit_df, train_seasons + val_seasons, po_2026)

    y_2026 = po_2026["home_win"].to_numpy(dtype=np.float64)
    m_2026 = binary_metrics(y_2026, p_2026)
    m_2026_elo = binary_metrics(y_2026, p_2026_elo)
    m_2026_rsnet = binary_metrics(y_2026, p_2026_rsnet)
    m_2026["delta_ll_vs_bench"] = round(m_2026["log_loss"] - m_2026_rsnet["log_loss"], 4)
    m_2026["delta_ll_vs_elo"] = round(m_2026["log_loss"] - m_2026_elo["log_loss"], 4)

    # 2. Honest 3-year expanding-window walk-forward OOT (2024, 2025, 2026 = 269 games)
    pooled_y: List[np.ndarray] = []
    pooled_p: List[np.ndarray] = []
    pooled_elo: List[np.ndarray] = []
    pooled_rsnet: List[np.ndarray] = []
    per_season_oot: Dict[str, Any] = {}

    folds = [
        ([2018, 2019, 2020, 2021, 2022], [2023], 2024),
        ([2018, 2019, 2020, 2021, 2022, 2023], [2024], 2025),
        ([2018, 2019, 2020, 2021, 2022, 2023, 2024], [2025], 2026),
    ]
    for f_tr, f_va, f_te in folds:
        te_po = pit_df[(pit_df["season"] == f_te) & (pit_df["season_type"] == 3)].copy()
        y_te = te_po["home_win"].to_numpy(dtype=np.float64)
        if f_te == 2026:
            p_te = p_2026
            p_elo = p_2026_elo
            p_rs = p_2026_rsnet
            fold_link = artifact.link
        else:
            f_art, _ = _fit_single_fold(pit_df, train_seasons=f_tr, val_seasons=f_va, features=features)
            p_te = score_dataframe(f_art, te_po)
            p_elo = _eval_baseline_elo(pit_df, f_tr + f_va, te_po)
            p_rs = _eval_baseline_regseason_net(pit_df, f_tr + f_va, te_po)
            fold_link = f_art.link

        pooled_y.append(y_te)
        pooled_p.append(p_te)
        pooled_elo.append(p_elo)
        pooled_rsnet.append(p_rs)
        per_season_oot[str(f_te)] = {
            "link": fold_link,
            "playoffs_v1": binary_metrics(y_te, p_te),
            "baseline_elo": binary_metrics(y_te, p_elo),
            "baseline_regseason_net": binary_metrics(y_te, p_rs),
        }

    all_y = np.concatenate(pooled_y)
    all_p = np.concatenate(pooled_p)
    all_elo = np.concatenate(pooled_elo)
    all_rs = np.concatenate(pooled_rsnet)

    m_pooled = binary_metrics(all_y, all_p)
    m_pooled_elo = binary_metrics(all_y, all_elo)
    m_pooled_rs = binary_metrics(all_y, all_rs)
    m_pooled["delta_ll_vs_bench"] = round(m_pooled["log_loss"] - m_pooled_rs["log_loss"], 4)
    m_pooled["delta_ll_vs_elo"] = round(m_pooled["log_loss"] - m_pooled_elo["log_loss"], 4)

    # Neutral symmetry verification on real 2026 playoff matchups
    max_sym_err = 0.0
    for row in po_2026.itertuples(index=False):
        f_ab = {f: float(getattr(row, f, 0.0)) for f in features}
        f_ba = {f: (0.0 if f in _NEUTRAL_ZERO_FEATURES else -v) for f, v in f_ab.items()}
        p_ab, _, _ = score_playoff_features(artifact, f_ab, neutral=True)
        p_ba, _, _ = score_playoff_features(artifact, f_ba, neutral=True)
        max_sym_err = max(max_sym_err, abs((p_ab + p_ba) - 1.0))

    m_val = binary_metrics(po_val["home_win"].to_numpy(dtype=np.float64), p_val)
    final_artifact = artifact.model_copy(
        update={
            "holdout_seasons": holdout_seasons,
            "metrics": {
                "val_2025": m_val,
                "holdout_2026": m_2026,
                "pooled": m_pooled,
                "baseline_2026_elo": m_2026_elo,
                "baseline_2026_regseason_net": m_2026_rsnet,
                "baseline_pooled_elo": m_pooled_elo,
                "baseline_pooled_regseason_net": m_pooled_rs,
                "integrity": {
                    "max_neutral_symmetry_err": float(max_sym_err),
                    "zigzag_logit_shift": float(train_info["zigzag_logit_shift"]),
                },
            },
        }
    )
    final_artifact = final_artifact.model_copy(
        update={"sha256": compute_artifact_sha256(final_artifact)}
    )

    eval_report = {
        "model_kind": final_artifact.kind,
        "version": final_artifact.version,
        "link": final_artifact.link,
        "sigma_margin": final_artifact.sigma_margin,
        "train_seasons": train_seasons,
        "val_seasons": val_seasons,
        "holdout_seasons": holdout_seasons,
        "selection": train_info,
        "max_neutral_symmetry_err": float(max_sym_err),
        "holdout_2026": {
            "playoffs_v1": m_2026,
            "baseline_elo": m_2026_elo,
            "baseline_regseason_net": m_2026_rsnet,
        },
        "pooled_oot_2024_2026": {
            "playoffs_v1": m_pooled,
            "baseline_elo": m_pooled_elo,
            "baseline_regseason_net": m_pooled_rs,
            "by_season": per_season_oot,
        },
        "feature_weights": dict(zip(final_artifact.linear.features, final_artifact.linear.coef)),
    }
    return final_artifact, eval_report
