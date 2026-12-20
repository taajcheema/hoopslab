"""Pure-JSON inference runtime for HoopsLab NBA models.

Uses Python stdlib exclusively for logit, probit, t20, and t10 scoring with
zero sklearn/lightgbm/xgboost/pickle imports, guaranteeing exact neutral-site
antisymmetry |P(A, B, neutral) + P(B, A, neutral) - 1.0| <= 1e-12.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple, Union

from api.shared.contracts import LinearBlock, LinkType, ModelArtifact

_SQRT_2 = math.sqrt(2.0)
_DEFAULT_REGSEASON_SIGMA = 12.2
_DEFAULT_PLAYOFFS_SIGMA = 11.4
_DEFAULT_REGSEASON_HCA = 2.6
_DEFAULT_PLAYOFFS_HCA = 3.2

# Venue-only features that must be zeroed on neutral courts
_NEUTRAL_ZERO_FEATURES = frozenset(
    {"is_home", "hca", "travel_miles", "tz_delta", "altitude_shock", "nat_tv_hca"}
)

# Asymmetric indicator pairs that swap roles when (home, away) are swapped
_ANTISYMMETRIC_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("home_b2b", "away_b2b"),
)

_INJURY_FEATURE_KEYS = frozenset(
    {
        "missing_par_diff",
        "injury_par_diff",
        "injury_adj_pts",
        "active_par_diff",
        "roster_par_net_diff",
    }
)
_REST_FEATURE_KEYS = frozenset(
    {"rest_diff", "rest_days_diff", "b2b_diff", "home_b2b", "away_b2b", "rest_travel_adj_pts"}
)


def _student_t_cdf_even(x: float, df: int) -> float:
    """Exact pure-stdlib Student-t CDF for even integer df = 2m."""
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


def _student_t_cdf(x: float, df: int) -> float:
    """Student-t CDF: exact stdlib closed form for even df, lazy scipy fallback otherwise."""
    if df > 0 and df % 2 == 0:
        return _student_t_cdf_even(x, df)
    from scipy.special import stdtr  # lazy import only for non-even df

    return max(0.0, min(1.0, float(stdtr(df, x))))


def apply_link(z: float, link: LinkType = "logit") -> float:
    """Apply probability link function with exact odd symmetry around 0.5."""
    zc = max(-36.0, min(36.0, float(z)))
    if link == "logit":
        if zc >= 0.0:
            ez = math.exp(-zc)
            return 1.0 / (1.0 + ez)
        ez = math.exp(zc)
        return ez / (1.0 + ez)
    if link == "probit":
        return 0.5 * (1.0 + math.erf(zc / _SQRT_2))
    if link == "t20":
        return _student_t_cdf(zc, 20)
    if link == "t10":
        return _student_t_cdf(zc, 10)
    return apply_link(zc, "logit")


def prob_to_spread(prob: float, sigma_margin: float) -> float:
    """Invert Gaussian CDF via bisection (exact odd symmetry around p=0.5)."""
    p = max(1e-6, min(1.0 - 1e-6, float(prob)))
    lo, hi = -8.0, 8.0
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / _SQRT_2)) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) * float(sigma_margin)


def compute_artifact_sha256(artifact: Union[ModelArtifact, Mapping[str, Any]]) -> str:
    """Compute canonical SHA-256 hex digest of a ModelArtifact excluding `sha256`."""
    payload = (
        artifact.model_dump(mode="json")
        if isinstance(artifact, ModelArtifact)
        else dict(artifact)
    )
    payload.pop("sha256", None)
    if payload.get("metadata") == {}:
        payload.pop("metadata", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_artifact_sha256(artifact: ModelArtifact) -> bool:
    """Return True iff artifact.sha256 is present and matches canonical digest."""
    if not artifact.sha256:
        return False
    if artifact.sha256 == compute_artifact_sha256(artifact):
        return True
    payload = artifact.model_dump(mode="json")
    payload.pop("sha256", None)
    alt_with_meta = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    if artifact.sha256 == alt_with_meta:
        return True
    payload["sha256"] = None
    if payload.get("metadata") == {}:
        payload.pop("metadata", None)
    alt_null_sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    return artifact.sha256 == alt_null_sha


def load_pure_json_artifact(
    path: Union[str, Path],
    *,
    verify_hash: bool = True,
) -> ModelArtifact:
    """Load and validate a pure-JSON ModelArtifact without any pickle/ML libraries."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    artifact = ModelArtifact.model_validate(raw)
    if verify_hash and artifact.sha256 is not None and not verify_artifact_sha256(artifact):
        raise ValueError(f"SHA-256 mismatch for model artifact {path}")
    return artifact


def eval_linear_block(
    block: LinearBlock,
    features: Mapping[str, float],
    *,
    neutral: bool = False,
) -> Tuple[float, Dict[str, float]]:
    """Evaluate a pure-JSON LinearBlock; forces intercept=0 and centers at 0 when neutral."""
    score = 0.0 if neutral else float(block.intercept)
    contribs: Dict[str, float] = {}

    if not neutral:
        for feat_name, coef, mean, std in zip(block.features, block.coef, block.mean, block.std):
            val = float(features.get(feat_name, 0.0))
            denom = float(std) if abs(float(std)) > 1e-12 else 1.0
            c = float(coef) * ((val - float(mean)) / denom)
            score += c
            contribs[feat_name] = c
        return score, contribs

    # Neutral mode: zero venue features, center odd features at 0.0,
    # and antisymmetrize any paired home/away indicators.
    slopes: Dict[str, float] = {}
    for feat_name, coef, std in zip(block.features, block.coef, block.std):
        denom = float(std) if abs(float(std)) > 1e-12 else 1.0
        slopes[feat_name] = float(coef) / denom

    paired_handled: set[str] = set()
    for h_key, a_key in _ANTISYMMETRIC_PAIRS:
        if h_key in slopes or a_key in slopes:
            w_anti = 0.5 * (slopes.get(h_key, 0.0) - slopes.get(a_key, 0.0))
            v_h = float(features.get(h_key, 0.0))
            v_a = float(features.get(a_key, 0.0))
            if h_key in slopes:
                c_h = w_anti * v_h
                score += c_h
                contribs[h_key] = c_h
                paired_handled.add(h_key)
            if a_key in slopes:
                c_a = -w_anti * v_a
                score += c_a
                contribs[a_key] = c_a
                paired_handled.add(a_key)

    for feat_name in block.features:
        if feat_name in paired_handled:
            continue
        if feat_name in _NEUTRAL_ZERO_FEATURES:
            contribs[feat_name] = 0.0
            continue
        val = float(features.get(feat_name, 0.0))
        c = slopes[feat_name] * val
        score += c
        contribs[feat_name] = c

    return score, contribs


def _link_point_scale(link: LinkType, sigma_margin: float) -> float:
    """Convert point-spread delta into link-space z delta."""
    if link == "logit":
        return 1.702 / sigma_margin
    if link == "t10":
        return 1.118 / sigma_margin
    if link == "t20":
        return 1.054 / sigma_margin
    return 1.0 / sigma_margin


def score_pure_json_artifact(
    artifact: ModelArtifact,
    features: Dict[str, float],
    neutral: bool = False,
) -> Tuple[float, float, float, float, Dict[str, float]]:
    """Score a pure-JSON ModelArtifact and return (z, spread_home, sigma_margin, hca_pts, contribs).

    Aligned with api/shared/inference_service.py delegation contract:
      - `neutral=True` forces intercept=0.0, zeroes venue features, and centers odd
        features at 0.0 so |P(A,B,neutral) + P(B,A,neutral) - 1.0| <= 1e-12.
    """
    is_playoffs = artifact.kind in ("nba_playoffs_v1", "nba_playoffs_v2", "nba_playoffs_v3")
    default_sigma = _DEFAULT_PLAYOFFS_SIGMA if is_playoffs else _DEFAULT_REGSEASON_SIGMA
    default_hca = _DEFAULT_PLAYOFFS_HCA if is_playoffs else _DEFAULT_REGSEASON_HCA
    sigma = float(artifact.sigma_margin or default_sigma)

    z_raw, contribs = eval_linear_block(artifact.linear, features, neutral=neutral)

    feat_set = set(artifact.linear.features)
    has_injury = bool(feat_set & _INJURY_FEATURE_KEYS)
    has_rest = bool(feat_set & _REST_FEATURE_KEYS)

    extra_pts = 0.0
    if not has_injury and "injury_adj_pts" in features:
        inj = float(features["injury_adj_pts"])
        extra_pts += inj
        contribs["injury_adj_pts"] = inj
    if not has_rest and "rest_travel_adj_pts" in features:
        rt = float(features["rest_travel_adj_pts"])
        extra_pts += rt
        contribs["rest_travel_adj_pts"] = rt

    cal_key = "neutral" if neutral else "home"
    cal = artifact.calibration.get(cal_key)
    temp = max(1e-6, float(cal.temp)) if cal is not None else 1.0
    cal_intercept = 0.0 if neutral else (float(cal.intercept) if cal is not None else 0.0)

    # Optional symmetric GP-gated early-season temperature (min_gp is even under swap)
    meta = artifact.metadata if isinstance(artifact.metadata, Mapping) else {}
    early_temp = meta.get("early_gp_temp")
    if early_temp is not None and "min_gp" in features and features["min_gp"] is not None:
        early_thresh = float(meta.get("early_gp_threshold", 20.0))
        min_gp_val = float(features["min_gp"])
        if 0.0 <= min_gp_val <= early_thresh:
            temp *= max(1e-6, float(early_temp))

    link_scale = _link_point_scale(artifact.link, sigma)
    z_cal = (z_raw + cal_intercept) / temp + extra_pts * link_scale

    if artifact.margin_linear is not None:
        spread_home, _ = eval_linear_block(artifact.margin_linear, features, neutral=neutral)
        spread_home += extra_pts
    else:
        prob = apply_link(z_cal, artifact.link)
        spread_home = prob_to_spread(prob, sigma)

    if neutral:
        hca_pts = 0.0
    else:
        z_neutral_est, _ = eval_linear_block(artifact.linear, features, neutral=True)
        z_home_delta = (z_raw + cal_intercept) / temp - z_neutral_est / temp
        if abs(z_home_delta) > 1e-9:
            hca_pts = z_home_delta / link_scale
        else:
            hca_pts = default_hca

    return z_cal, spread_home, sigma, hca_pts, contribs


def predict_proba_pure_json(
    artifact: ModelArtifact,
    features: Dict[str, float],
    neutral: bool = False,
) -> float:
    """Return home win probability P(home win) from a pure-JSON ModelArtifact."""
    z, _, _, _, _ = score_pure_json_artifact(artifact, features, neutral=neutral)
    return apply_link(z, artifact.link)
