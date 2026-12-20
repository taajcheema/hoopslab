"""NBA Playoffs v2 pure-JSON win-probability & spread model (`nba_playoffs_v2`).

Runtime inference uses ZERO pickle / ZERO sklearn / ZERO scipy / ZERO numpy — pure
stdlib math with exact neutral-site antisymmetry |P(A,B) + P(B,A) - 1| <= 1e-12.

Training implements the winning Phase 4 Bayesian Transfer architecture:
  - Stage 1: Regular-season prior logit with `exp_decay=0.85` on In-Ridge
    3P%-luck-adjusted NetRtg (`adj_net_diff`), Playoff-G1-fixed PAR/injury,
    recent form, win%, rest, altitude, pace, and HCA.
  - Stage 2: Tightly regularized Playoff Delta (`top2_par_diff`, `best_par_diff`,
    half-court `pace_diff`, binary `prev_winner_home` zigzag, and
    `prior_round_games_g12_diff` G1-G2 fatigue) algebraically collapsed into a
    single flat pure-JSON `LinearBlock` (`kind="nba_playoffs_v2"`, `version="2.0.0"`).
  - Strictly OOT temperature calibration gate evaluated exclusively on 2019-2025
    OOT predictions (zero 2026 peeking).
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
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_PLAYOFFS_V1_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "playoffs_v1.json"
DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "playoffs_v2.json"
DEFAULT_PLAYOFFS_ARTIFACT_PATH = DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH

_SQRT_2 = math.sqrt(2.0)

# Legacy v1 canonical feature list (preserved for backward compatibility)
PLAYOFF_MODEL_FEATURES: Tuple[str, ...] = (
    "adj_net_diff", "adj_ortg_diff", "adj_drtg_diff", "pace_diff",
    "playoff_top8_net_diff", "last10_net_diff", "active_par_diff", "injury_adj_pts",
    "win_pct_diff", "rest_diff", "is_home", "series_lead_diff", "travel_miles", "altitude_shock",
)

# Winning Phase 4 Playoffs v2 specification (locked strictly on 2019-2025 OOT CV)
PLAYOFF_V2_RS_FEATURES: Tuple[str, ...] = (
    "adj_net_diff", "active_par_diff", "injury_adj_pts", "last10_net_diff",
    "win_pct_diff", "rest_diff", "altitude_shock", "pace_diff",
)
PLAYOFF_V2_DELTA_FEATURES: Tuple[str, ...] = (
    "top2_par_diff", "best_par_diff", "pace_diff", "prev_winner_home", "prior_round_games_g12_diff",
)
PLAYOFF_V2_FEATURES: Tuple[str, ...] = tuple(
    dict.fromkeys(list(PLAYOFF_V2_RS_FEATURES) + ["is_home"] + list(PLAYOFF_V2_DELTA_FEATURES))
)

CV_SEASONS: Tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024, 2025)
ALL_EVAL_SEASONS: Tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026)
DEFAULT_SIGMA_SERIES = 0.25

# Features strictly 0 on neutral courts
_NEUTRAL_ZERO_FEATURES = frozenset(
    {"is_home", "is_home_playin", "hca", "travel_miles", "tz_delta", "altitude_shock"}
)
_UNIT_SCALE_FEATURES = frozenset(
    {"is_home", "is_home_playin", "altitude_shock", "prev_winner_home"}
)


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
    """Vectorized link CDF (training only; runtime uses pure-stdlib apply_link_scalar)."""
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
    """Compute canonical SHA-256 hex digest matching `ml.inference.verify_artifact_sha256`."""
    validated = ModelArtifact.model_validate(artifact.model_dump(mode="json"))
    payload = validated.model_dump(mode="json")
    payload.pop("sha256", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_artifact_sha256(artifact: ModelArtifact) -> bool:
    """Verify stored SHA-256 digest matches canonical payload (supports v2 and legacy v1)."""
    if not artifact.sha256:
        return False
    if artifact.sha256 == compute_artifact_sha256(artifact):
        return True
    validated = ModelArtifact.model_validate(artifact.model_dump(mode="json"))
    payload = validated.model_dump(mode="json")
    payload["sha256"] = None
    alt = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    return artifact.sha256 == alt


def load_playoff_artifact(path: Optional[Path] = None) -> Optional[ModelArtifact]:
    """Load pure-JSON playoffs artifact (defaults to `playoffs_v2.json`, fallback `playoffs_v1.json`)."""
    candidates = [path] if path is not None else [DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH, DEFAULT_PLAYOFFS_V1_ARTIFACT_PATH]
    for cand in candidates:
        if cand is not None and cand.is_file():
            with cand.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
            return ModelArtifact.model_validate(raw)
    return None


def save_playoff_artifact(
    artifact: ModelArtifact, path: Path = DEFAULT_PLAYOFFS_ARTIFACT_PATH
) -> Path:
    """Stamp canonical SHA-256 and atomically save pure-JSON playoffs artifact."""
    stamped = artifact.model_copy(update={"sha256": compute_artifact_sha256(artifact)})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(stamped.model_dump(mode="json"), fh, indent=2)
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
# Metrics & Training Utilities (numpy/scipy imported lazily during training)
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


def _calibration_buckets(y_true: "np.ndarray", p_pred: "np.ndarray") -> List[Dict[str, Any]]:
    import numpy as np

    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    conf = np.maximum(p, 1.0 - p)
    corr = ((p >= 0.5) == (y >= 0.5)).astype(np.float64)
    out: List[Dict[str, Any]] = []
    for lo, hi in ((0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 1.01)):
        m = (conf >= lo) & (conf < hi)
        if int(m.sum()) > 0:
            out.append(
                {
                    "bucket": f"[{lo:.2f},{min(1.0, hi):.2f})",
                    "n": int(m.sum()),
                    "pred_mean": round(float(conf[m].mean()), 4),
                    "actual_acc": round(float(corr[m].mean()), 4),
                }
            )
    return out


def _standardize_matrix(
    df: "pd.DataFrame", features: Sequence[str], stds: Optional["np.ndarray"] = None
) -> Tuple["np.ndarray", "np.ndarray"]:
    import numpy as np

    X_raw = df[list(features)].to_numpy(dtype=np.float64)
    if stds is None:
        stds = np.std(X_raw, axis=0)
        for j, fname in enumerate(features):
            if fname in _UNIT_SCALE_FEATURES or stds[j] < 1e-6:
                stds[j] = 1.0
    return X_raw / stds[None, :], stds


def _fit_glm(
    X: "np.ndarray",
    y: "np.ndarray",
    link: LinkType = "logit",
    l2_vec: Optional["np.ndarray"] = None,
    prior: Optional["np.ndarray"] = None,
    sample_weight: Optional["np.ndarray"] = None,
) -> "np.ndarray":
    import numpy as np
    from scipy.optimize import minimize

    n, d = X.shape
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    w = w / max(1e-9, float(np.mean(w)))
    l2 = np.zeros(d, dtype=np.float64) if l2_vec is None else np.asarray(l2_vec, dtype=np.float64)
    pr = np.zeros(d, dtype=np.float64) if prior is None else np.asarray(prior, dtype=np.float64)
    inv_n = 1.0 / max(1.0, float(n))

    def obj(coef: np.ndarray) -> Tuple[float, np.ndarray]:
        z = X @ coef
        p = np.clip(_apply_link_vec(z, link), 1e-12, 1.0 - 1e-12)
        nll = -float(np.mean(w * (y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))
        diff = coef - pr
        pen = 0.5 * inv_n * float(np.sum(l2 * diff * diff))
        if link == "logit":
            dz = w * (p - y) * inv_n
        else:
            dz = w * ((p - y) / np.maximum(p * (1.0 - p), 1e-12)) * _link_pdf_vec(z, link) * inv_n
        return nll + pen, (X.T @ dz) + inv_n * (l2 * diff)

    res = minimize(obj, pr.copy(), method="L-BFGS-B", jac=True, options={"maxiter": 400, "ftol": 1e-12})
    return np.asarray(res.x, dtype=np.float64)


def _fit_oot_temperature(
    z_oot: "np.ndarray",
    y_oot: "np.ndarray",
    link: LinkType = "logit",
    damp: float = 0.01,
    bounds: Tuple[float, float] = (1.0, 1.5),
) -> float:
    """Fit damped scalar temperature strictly on out-of-fold logits (zero intercept)."""
    import numpy as np
    from scipy.optimize import minimize_scalar

    zv = np.asarray(z_oot, dtype=np.float64)
    yv = np.asarray(y_oot, dtype=np.float64)

    def obj(t: float) -> float:
        p = np.clip(_apply_link_vec(zv / t, link), 1e-12, 1.0 - 1e-12)
        return -float(np.mean(yv * np.log(p) + (1.0 - yv) * np.log(1.0 - p))) + damp * ((t - 1.0) ** 2)

    res = minimize_scalar(obj, bounds=bounds, method="bounded")
    return float(res.x)


def estimate_zigzag_logit_shift(
    po_df: "pd.DataFrame",
    base_z: "np.ndarray",
    link: LinkType = "logit",
    sample_weight: Optional["np.ndarray"] = None,
) -> float:
    """Estimate antisymmetric NBA playoff zigzag bounce-back shift on G2+ series games."""
    import numpy as np
    from scipy.optimize import minimize_scalar

    mask = ((po_df["series_game_num"] >= 2.0) & (po_df["prev_winner_home"] != 0.0)).to_numpy()
    if int(mask.sum()) < 40:
        return 0.10
    sub_z = np.asarray(base_z, dtype=np.float64)[mask]
    sub_pw = po_df.loc[mask, "prev_winner_home"].to_numpy(dtype=np.float64)
    sub_y = po_df.loc[mask, "home_win"].to_numpy(dtype=np.float64)
    wb = np.ones(len(sub_y), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)[mask]
    wb = wb / max(1e-9, float(np.mean(wb)))

    def obj(shift: float) -> float:
        p = np.clip(_apply_link_vec(sub_z - shift * sub_pw, link), 1e-12, 1.0 - 1e-12)
        return -float(np.mean(wb * (sub_y * np.log(p) + (1.0 - sub_y) * np.log(1.0 - p)))) + 0.004 * ((shift - 0.08) ** 2)

    res = minimize_scalar(obj, bounds=(0.03, 0.18), method="bounded")
    return float(res.x)


def fit_bayesian_transfer_model(
    tr_df: "pd.DataFrame",
    target_season: int,
    rs_feats: Sequence[str] = PLAYOFF_V2_RS_FEATURES,
    delta_feats: Sequence[str] = PLAYOFF_V2_DELTA_FEATURES,
    *,
    link: LinkType = "logit",
    decay: float = 0.85,
    rs_l2: float = 60.0,
    alpha_l2: float = 250.0,
    hca_l2: float = 250.0,
    delta_l2: float = 80.0,
) -> Dict[str, Any]:
    """2-stage Bayesian Transfer algebraically collapsed into a single pure-JSON linear vector."""
    import numpy as np

    rs = tr_df[tr_df["season_type"] == 2]
    po = tr_df[tr_df["season_type"] == 3]
    rs_cols = tuple(rs_feats) + ("is_home",)

    X_rs, stds_rs = _standardize_matrix(rs, rs_cols)
    X_po_rs, _ = _standardize_matrix(po, rs_cols, stds=stds_rs)

    w_rs = np.power(decay, (target_season - 1) - rs["season"].to_numpy(dtype=np.float64)) if decay < 1.0 else None
    w_po = np.power(decay, (target_season - 1) - po["season"].to_numpy(dtype=np.float64)) if decay < 1.0 else None

    l2_rs = np.full(len(rs_cols), rs_l2, dtype=np.float64)
    l2_rs[-1] = 1.0
    c_rs = _fit_glm(X_rs, rs["home_win"].to_numpy(dtype=np.float64), link, l2_rs, sample_weight=w_rs)
    z_rs_po = X_po_rs[:, :-1] @ c_rs[:-1]
    hca_rs = float(c_rs[-1])

    po_parts = [z_rs_po[:, None], po["is_home"].to_numpy(dtype=np.float64)[:, None]]
    stds_d = np.array([], dtype=np.float64)
    if delta_feats:
        Xd_po, stds_d = _standardize_matrix(po, delta_feats)
        po_parts.append(Xd_po)
    X2 = np.hstack(po_parts)

    prior2 = np.zeros(X2.shape[1], dtype=np.float64)
    prior2[0], prior2[1] = 1.0, hca_rs
    l2_2 = np.full(X2.shape[1], delta_l2, dtype=np.float64)
    l2_2[0], l2_2[1] = alpha_l2, hca_l2
    c2 = _fit_glm(X2, po["home_win"].to_numpy(dtype=np.float64), link, l2_2, prior=prior2, sample_weight=w_po)

    slopes: Dict[str, float] = {}
    for f, c, s in zip(rs_feats, c_rs[:-1], stds_rs[:-1]):
        slopes[f] = slopes.get(f, 0.0) + float(c2[0] * c / s)
    slopes["is_home"] = float(c2[1])
    for f, c, s in zip(delta_feats, c2[2:], stds_d):
        slopes[f] = slopes.get(f, 0.0) + float(c / s)

    ordered = list(dict.fromkeys(list(rs_feats) + ["is_home"] + list(delta_feats)))
    X_mp, po_stds = _standardize_matrix(po, ordered)
    X_mr, _ = _standardize_matrix(rs, ordered, stds=po_stds)
    linear_coef = [float(slopes[f] * s) for f, s in zip(ordered, po_stds)]

    wm = np.concatenate([np.ones(len(po)), np.full(len(rs), 0.15)])
    Xm_w = np.vstack([X_mp, X_mr]) * np.sqrt(wm)[:, None]
    y_mw = np.concatenate([po["margin_home"].to_numpy(dtype=np.float64), rs["margin_home"].to_numpy(dtype=np.float64)]) * np.sqrt(wm)
    pen_m = np.eye(len(ordered), dtype=np.float64) * 40.0
    pen_m[ordered.index("is_home"), ordered.index("is_home")] = 1.0
    margin_coef = np.linalg.solve(Xm_w.T @ Xm_w + pen_m, Xm_w.T @ y_mw)
    sigma_margin = float(np.clip(np.std(po["margin_home"].to_numpy(dtype=np.float64) - X_mp @ margin_coef), 11.0, 15.0))

    zb = np.zeros(len(po), dtype=np.float64)
    for f, wv in slopes.items():
        if f != "prev_winner_home":
            zb += wv * po[f].to_numpy(dtype=np.float64)
    zz_shift = estimate_zigzag_logit_shift(po, zb, link=link, sample_weight=w_po)

    return {
        "link": link,
        "features": ordered,
        "coef": linear_coef,
        "std": [float(s) for s in po_stds],
        "margin_coef": [float(c) for c in margin_coef],
        "sigma_margin": round(sigma_margin, 3),
        "slopes": slopes,
        "alpha_prior": round(float(c2[0]), 4),
        "hca_logit": round(float(c2[1]), 4),
        "zigzag_logit_shift": round(float(zz_shift), 4),
    }


def _score_model_logits(model: Dict[str, Any], df: "pd.DataFrame") -> "np.ndarray":
    import numpy as np

    z = np.zeros(len(df), dtype=np.float64)
    neut = df["is_neutral"].to_numpy(dtype=bool)
    for f, c, s in zip(model["features"], model["coef"], model["std"]):
        v = df[f].to_numpy(dtype=np.float64)
        z += (c / s) * (np.where(neut, 0.0, v) if f in _NEUTRAL_ZERO_FEATURES else v)
    return z


def score_dataframe(artifact: ModelArtifact, df: "pd.DataFrame") -> "np.ndarray":
    """Score a playoff DataFrame row-by-row with pure-JSON `ModelArtifact`."""
    import numpy as np

    probs = np.empty(len(df), dtype=np.float64)
    feat_cols = artifact.linear.features
    for idx, row in enumerate(df.itertuples(index=False)):
        fdict = {f: float(getattr(row, f, 0.0)) for f in feat_cols}
        p, _, _ = score_playoff_features(artifact, fdict, neutral=bool(row.is_neutral))
        probs[idx] = p
    return probs


def _eval_baseline_glm(tr_df: "pd.DataFrame", te_df: "pd.DataFrame", stype: int, col: str) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
    import numpy as np

    sub = tr_df[tr_df["season_type"] == stype]
    X_tr, stds = _standardize_matrix(sub, (col, "is_home"))
    coef = _fit_glm(X_tr, sub["home_win"].to_numpy(dtype=np.float64), "logit", np.array([5.0, 2.0]))
    X_te, _ = _standardize_matrix(te_df, (col, "is_home"), stds=stds)
    neut = te_df["is_neutral"].to_numpy(dtype=bool)
    X_te[:, 1] = np.where(neut, 0.0, X_te[:, 1])
    return _apply_link_vec(X_te @ coef, "logit"), coef, stds


def _eval_vegas_oot(tr_df: "pd.DataFrame", te_df: "pd.DataFrame") -> "np.ndarray":
    import numpy as np
    from scipy.optimize import minimize_scalar

    po_m = tr_df[(tr_df["season_type"] == 3) & (tr_df["home_team_spread"].notna())]
    if len(po_m) >= 60:
        s_tr = po_m["home_team_spread"].to_numpy(dtype=np.float64)
        y_tr = po_m["home_win"].to_numpy(dtype=np.float64)

        def obj(kv: float) -> float:
            p = np.clip(_apply_link_vec(s_tr / kv, "logit"), 1e-12, 1.0 - 1e-12)
            return -float(np.mean(y_tr * np.log(p) + (1.0 - y_tr) * np.log(1.0 - p)))

        k = float(minimize_scalar(obj, bounds=(5.0, 14.0), method="bounded").x)
    else:
        k = 8.2
    spreads = te_df["home_team_spread"].fillna(0.0).to_numpy(dtype=np.float64)
    return _apply_link_vec(spreads / k, "logit")


def _score_v1_on_df(v1_art: ModelArtifact, df: "pd.DataFrame") -> "np.ndarray":
    import numpy as np
    alias = {"adj_net_diff": "raw_adj_net_diff", "active_par_diff": "active_par_raw_diff", "injury_adj_pts": "injury_adj_raw_pts"}
    return np.array([
        score_playoff_features(
            v1_art,
            {f: float(getattr(row, alias.get(f, f), getattr(row, f, 0.0))) for f in v1_art.linear.features},
            neutral=bool(row.is_neutral),
        )[0]
        for row in df.itertuples(index=False)
    ], dtype=np.float64)


def _build_playoffs_v2_artifact(
    model: Dict[str, Any], temp: float, train_seasons: List[int], holdout_seasons: List[int],
    metrics_payload: Dict[str, Dict[str, float]], metadata_payload: Dict[str, Any],
) -> ModelArtifact:
    n_f, stds_r = len(model["features"]), [round(float(s), 6) for s in model["std"]]
    art = ModelArtifact(
        schema_version=1, kind="nba_playoffs_v2", version="2.0.0",
        trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=train_seasons, val_seasons=[], holdout_seasons=holdout_seasons,
        link=model["link"], sigma_margin=float(model["sigma_margin"]),
        linear=LinearBlock(features=list(model["features"]), coef=[round(float(c), 6) for c in model["coef"]], mean=[0.0] * n_f, std=stds_r, intercept=0.0),
        margin_linear=LinearBlock(features=list(model["features"]), coef=[round(float(c), 6) for c in model["margin_coef"]], mean=[0.0] * n_f, std=stds_r, intercept=0.0),
        calibration={"home": CalibrationBlock(temp=round(float(temp), 6), intercept=0.0), "neutral": CalibrationBlock(temp=round(float(temp), 6), intercept=0.0)},
        metrics=metrics_payload, metadata=metadata_payload,
    )
    return art.model_copy(update={"sha256": compute_artifact_sha256(art)})


def train_and_evaluate_playoffs(
    pit_df: "pd.DataFrame",
    raw_dir: Path = RAW_DATA_DIR,
) -> Tuple[ModelArtifact, Dict[str, Any]]:
    """Train & evaluate Playoffs v2 (Bayesian Transfer + OOT temp gate + benchmarks)."""
    import numpy as np
    import pandas as pd

    df = pit_df.copy()
    mkt_path = raw_dir / "historical_market_spreads.parquet"
    has_vegas = mkt_path.is_file()
    if has_vegas and "home_team_spread" not in df.columns:
        mkt_df = pd.read_parquet(mkt_path)
        df = df.merge(mkt_df[["game_id", "home_team_spread"]], on="game_id", how="left")
    elif "home_team_spread" not in df.columns:
        df["home_team_spread"] = np.nan

    v1_frozen = load_playoff_artifact(DEFAULT_PLAYOFFS_V1_ARTIFACT_PATH)
    hc_v1_path = REPO_ROOT / "hillclimb" / "hc_playoffs_series_results.json"
    hc_v1_ref: Optional[Dict[str, Any]] = json.loads(hc_v1_path.read_text(encoding="utf-8")) if hc_v1_path.is_file() else None

    v2_folds: Dict[int, Dict[str, Any]] = {}
    z_v2: Dict[int, np.ndarray] = {}
    y_by_s: Dict[int, np.ndarray] = {}
    p_rsnet: Dict[int, np.ndarray] = {}
    p_elo: Dict[int, np.ndarray] = {}
    p_vegas: Dict[int, np.ndarray] = {}
    rsnet_folds: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    elo_folds: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    for y_s in ALL_EVAL_SEASONS:
        tr = df[df["season"] < y_s]
        te = df[(df["season"] == y_s) & (df["season_type"] == 3)].reset_index(drop=True)
        y_by_s[y_s] = te["home_win"].to_numpy(dtype=np.float64)

        m_v2 = fit_bayesian_transfer_model(tr, y_s, PLAYOFF_V2_RS_FEATURES, PLAYOFF_V2_DELTA_FEATURES, link="logit", decay=0.85)
        v2_folds[y_s] = m_v2
        z_v2[y_s] = _score_model_logits(m_v2, te)

        p_rs, c_rs, s_rs = _eval_baseline_glm(tr, te, 2, "raw_adj_net_diff")
        p_el, c_el, s_el = _eval_baseline_glm(tr, te, 3, "elo_diff")
        p_rsnet[y_s], rsnet_folds[y_s] = p_rs, (c_rs, s_rs)
        p_elo[y_s], elo_folds[y_s] = p_el, (c_el, s_el)
        p_vegas[y_s] = _eval_vegas_oot(tr, te)

    # Strictly OOT Tail Temperature Calibration Gate (ONLY 2019-2025, ZERO 2026 peeking!)
    z_cv_all = np.concatenate([z_v2[s] for s in CV_SEASONS])
    y_cv_all = np.concatenate([y_by_s[s] for s in CV_SEASONS])
    t_oof_1925 = _fit_oot_temperature(z_cv_all, y_cv_all, link="logit", damp=0.01, bounds=(1.0, 1.5))

    exp_temps: Dict[int, float] = {}
    p_cv_exp_list: List[np.ndarray] = []
    for y_s in CV_SEASONS:
        if y_s <= 2020:
            ty = 1.0
        else:
            zp = np.concatenate([z_v2[s] for s in CV_SEASONS if s < y_s])
            yp = np.concatenate([y_by_s[s] for s in CV_SEASONS if s < y_s])
            ty = _fit_oot_temperature(zp, yp, link="logit", damp=0.01, bounds=(1.0, 1.5))
        exp_temps[y_s] = round(ty, 4)
        p_cv_exp_list.append(_apply_link_vec(z_v2[y_s] / ty, "logit"))

    cv_raw_m = binary_metrics(y_cv_all, _apply_link_vec(z_cv_all, "logit"))
    cv_exp_m = binary_metrics(y_cv_all, np.concatenate(p_cv_exp_list))
    cv_in_oof_m = binary_metrics(y_cv_all, _apply_link_vec(z_cv_all / t_oof_1925, "logit"))
    adopt_oof_temp = bool(cv_exp_m["log_loss"] < cv_raw_m["log_loss"])
    selected_temp = t_oof_1925 if adopt_oof_temp else 1.0

    # Score every season using selected_temp (for 2026: temp fit strictly <=2025; for CV: expanding temp if adopted else 1.0)
    p_v2_sel: Dict[int, np.ndarray] = {}
    p_v2_raw: Dict[int, np.ndarray] = {}
    p_v2_ooft: Dict[int, np.ndarray] = {}
    for y_s in ALL_EVAL_SEASONS:
        p_v2_raw[y_s] = _apply_link_vec(z_v2[y_s], "logit")
        t_use_diag = t_oof_1925 if y_s == 2026 else exp_temps[y_s]
        p_v2_ooft[y_s] = _apply_link_vec(z_v2[y_s] / t_use_diag, "logit")
        p_v2_sel[y_s] = p_v2_ooft[y_s] if adopt_oof_temp else p_v2_raw[y_s]

    def _agg(seasons: Sequence[int]) -> Dict[str, Any]:
        yc = np.concatenate([y_by_s[s] for s in seasons])
        m_v2 = binary_metrics(yc, np.concatenate([p_v2_sel[s] for s in seasons]))
        m_raw = binary_metrics(yc, np.concatenate([p_v2_raw[s] for s in seasons]))
        m_ot = binary_metrics(yc, np.concatenate([p_v2_ooft[s] for s in seasons]))
        m_rs = binary_metrics(yc, np.concatenate([p_rsnet[s] for s in seasons]))
        m_el = binary_metrics(yc, np.concatenate([p_elo[s] for s in seasons]))
        m_vg = binary_metrics(yc, np.concatenate([p_vegas[s] for s in seasons]))
        m_v2["delta_ll_vs_bench"] = round(m_v2["log_loss"] - m_rs["log_loss"], 4)
        m_v2["delta_ll_vs_elo"] = round(m_v2["log_loss"] - m_el["log_loss"], 4)
        m_v2["delta_ll_vs_vegas"] = round(m_v2["log_loss"] - m_vg["log_loss"], 4)
        out = {
            "playoffs_v2": m_v2,
            "playoffs_v2_uncalibrated": m_raw,
            "playoffs_v2_oof_temp": m_ot,
            "baseline_regseason_net": m_rs,
            "baseline_elo": m_el,
            "baseline_vegas_oot": m_vg,
        }
        return out

    agg_cv = _agg(CV_SEASONS)
    agg_2026 = _agg([2026])
    agg_2426 = _agg([2024, 2025, 2026])
    agg_1926 = _agg(ALL_EVAL_SEASONS)

    # Attach honest frozen playoffs_v1 references across splits
    v1_refs: Dict[str, Dict[str, float]] = {}
    if v1_frozen is not None:
        v1_26 = dict(v1_frozen.metrics.get("holdout_2026", {}))
        v1_2426 = dict(v1_frozen.metrics.get("pooled", {}))
        if v1_26:
            v1_refs["holdout_2026"] = v1_26
            agg_2026["playoffs_v1"] = v1_26
            agg_2026["playoffs_v2"]["delta_ll_vs_v1"] = round(agg_2026["playoffs_v2"]["log_loss"] - float(v1_26["log_loss"]), 4)
        if v1_2426:
            v1_refs["pooled_2024_2026"] = v1_2426
            agg_2426["playoffs_v1"] = v1_2426
            agg_2426["playoffs_v2"]["delta_ll_vs_v1"] = round(agg_2426["playoffs_v2"]["log_loss"] - float(v1_2426["log_loss"]), 4)
    if hc_v1_ref is not None:
        fe = hc_v1_ref.get("final_eval", {})
        for k_hc, tgt in (("pooled_2019_2025_oot_n612", agg_cv), ("pooled_2019_2026_oot_n703", agg_1926)):
            blk = fe.get(k_hc, {}).get("v1_exact")
            if isinstance(blk, dict):
                tgt["playoffs_v1"] = blk
                tgt["playoffs_v2"]["delta_ll_vs_v1"] = round(tgt["playoffs_v2"]["log_loss"] - float(blk["log_loss"]), 4)

    # Frozen production artifact trained strictly on 2015-2025 (2026 strictly untouched holdout!)
    m_final = v2_folds[2026]
    train_seasons = list(range(2015, 2026))
    holdout_seasons = [2026]

    # Build artifact first with placeholder integrity to run exact neutral-site antisymmetry check
    po_2026 = df[(df["season"] == 2026) & (df["season_type"] == 3)].reset_index(drop=True)
    tmp_art = _build_playoffs_v2_artifact(
        m_final, selected_temp, train_seasons, holdout_seasons, {}, {}
    )
    max_sym_err = 0.0
    for row in po_2026.itertuples(index=False):
        f_ab = {f: float(getattr(row, f, 0.0)) for f in PLAYOFF_V2_FEATURES}
        f_ba = {f: (0.0 if f in _NEUTRAL_ZERO_FEATURES else -v) for f, v in f_ab.items()}
        p_ab, s_ab, _ = score_playoff_features(tmp_art, f_ab, neutral=True)
        p_ba, s_ba, _ = score_playoff_features(tmp_art, f_ba, neutral=True)
        max_sym_err = max(max_sym_err, abs((p_ab + p_ba) - 1.0), abs(s_ab + s_ba))
    if max_sym_err > 1e-12:
        raise RuntimeError(f"Playoffs v2 neutral antisymmetry violated: {max_sym_err}")

    metrics_payload: Dict[str, Dict[str, float]] = {
        "cv_2019_2025": {k: float(v) for k, v in agg_cv["playoffs_v2"].items()},
        "holdout_2026": {k: float(v) for k, v in agg_2026["playoffs_v2"].items()},
        "pooled_2024_2026": {k: float(v) for k, v in agg_2426["playoffs_v2"].items()},
        "pooled": {k: float(v) for k, v in agg_1926["playoffs_v2"].items()},
        "pooled_2019_2026": {k: float(v) for k, v in agg_1926["playoffs_v2"].items()},
        "baseline_2026_elo": {k: float(v) for k, v in agg_2026["baseline_elo"].items()},
        "baseline_2026_regseason_net": {k: float(v) for k, v in agg_2026["baseline_regseason_net"].items()},
        "baseline_2026_vegas": {k: float(v) for k, v in agg_2026["baseline_vegas_oot"].items()},
        "baseline_pooled_elo": {k: float(v) for k, v in agg_1926["baseline_elo"].items()},
        "baseline_pooled_regseason_net": {k: float(v) for k, v in agg_1926["baseline_regseason_net"].items()},
        "baseline_pooled_vegas": {k: float(v) for k, v in agg_1926["baseline_vegas_oot"].items()},
        "integrity": {
            "max_neutral_symmetry_err": float(max_sym_err),
            "zigzag_logit_shift": float(m_final["zigzag_logit_shift"]),
            "sigma_series": float(DEFAULT_SIGMA_SERIES),
        },
    }
    metadata_payload: Dict[str, Any] = {
        "architecture": "bayesian_transfer_v2",
        "window_mode": "exp_decay",
        "season_age_decay": 0.85,
        "rs_prior_features": list(PLAYOFF_V2_RS_FEATURES) + ["is_home"],
        "playoff_delta_features": list(PLAYOFF_V2_DELTA_FEATURES),
        "zigzag_logit_shift": float(m_final["zigzag_logit_shift"]),
        "sigma_series": float(DEFAULT_SIGMA_SERIES),
        "oot_temp_fit_2019_2025": round(float(t_oof_1925), 6),
        "oot_temp_adopted": adopt_oof_temp,
        "selected_temp": round(float(selected_temp), 6),
        "alpha_prior": float(m_final["alpha_prior"]),
        "hca_logit": float(m_final["hca_logit"]),
    }
    final_artifact = _build_playoffs_v2_artifact(
        m_final, selected_temp, train_seasons, holdout_seasons, metrics_payload, metadata_payload
    )

    # Verify exact parity between pure-JSON artifact scoring and fold model on 2026 holdout
    p_art_26 = score_dataframe(final_artifact, po_2026)
    parity_err = float(np.max(np.abs(p_art_26 - p_v2_sel[2026])))

    per_season = {
        str(y): {
            "playoffs_v2": binary_metrics(y_by_s[y], p_v2_sel[y]),
            "playoffs_v2_oof_temp": binary_metrics(y_by_s[y], p_v2_ooft[y]),
            "baseline_regseason_net": binary_metrics(y_by_s[y], p_rsnet[y]),
            "baseline_elo": binary_metrics(y_by_s[y], p_elo[y]),
            "baseline_vegas_oot": binary_metrics(y_by_s[y], p_vegas[y]),
        }
        for y in ALL_EVAL_SEASONS
    }

    y_all = np.concatenate([y_by_s[s] for s in ALL_EVAL_SEASONS])
    p_all_sel = np.concatenate([p_v2_sel[s] for s in ALL_EVAL_SEASONS])
    p_all_ooft = np.concatenate([p_v2_ooft[s] for s in ALL_EVAL_SEASONS])

    eval_report: Dict[str, Any] = {
        "model_kind": final_artifact.kind, "version": final_artifact.version, "link": final_artifact.link,
        "sigma_margin": final_artifact.sigma_margin, "train_seasons": train_seasons, "val_seasons": [],
        "holdout_seasons": holdout_seasons,
        "selection": {
            "architecture": "bayesian_transfer_exp_decay_0.85",
            "alpha_prior": m_final["alpha_prior"], "hca_logit": m_final["hca_logit"],
            "zigzag_logit_shift": m_final["zigzag_logit_shift"], "sigma_series": DEFAULT_SIGMA_SERIES,
            "oot_temperature_check": {
                "cv_2019_2025_raw": cv_raw_m, "cv_2019_2025_expanding_oot_temp": cv_exp_m,
                "cv_2019_2025_in_oof_temp": cv_in_oof_m, "t_oof_1925": round(float(t_oof_1925), 6),
                "expanding_temps_by_season": {str(k): v for k, v in exp_temps.items()},
                "adopted_on_cv": adopt_oof_temp, "selected_temp": round(float(selected_temp), 6),
            },
        },
        "max_neutral_symmetry_err": float(max_sym_err), "pure_json_parity_err_2026": parity_err,
        "cv_oot_2019_2025": agg_cv, "holdout_2026": agg_2026,
        "pooled_oot_2024_2026": agg_2426, "pooled_oot_2019_2026": agg_1926,
        "by_season_2019_2026": per_season,
        "calibration_diagnostics": {
            "cv_2019_2025_selected": _calibration_buckets(y_cv_all, np.concatenate([p_v2_sel[s] for s in CV_SEASONS])),
            "cv_2019_2025_oof_temp": _calibration_buckets(y_cv_all, _apply_link_vec(z_cv_all / t_oof_1925, "logit")),
            "pooled_2019_2026_selected": _calibration_buckets(y_all, p_all_sel),
            "pooled_2019_2026_oof_temp": _calibration_buckets(y_all, p_all_ooft),
        },
        "feature_weights": dict(zip(final_artifact.linear.features, final_artifact.linear.coef)),
        "_folds_internal": {"v2_folds": v2_folds, "rsnet_folds": rsnet_folds, "elo_folds": elo_folds, "selected_temp": selected_temp},
    }
    return final_artifact, eval_report
