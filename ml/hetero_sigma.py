"""Pure-JSON Heteroscedastic Game Volatility Model (`sigma_i`) for HoopsLab NBA v7.

Pure-stdlib runtime inference at top level (ZERO numpy/pandas/scipy/sklearn/lightgbm/
xgboost/pickle imports when loading or scoring a serialized `hetero_sigma` JSON spec).

Guarantees:
  1. Every feature entering `log_sigma_i = b0 + sum_k b_k * ((x_k - mean_k) / std_k)`
     is strictly even-symmetric under `(home, away)` swap on neutral courts, so:
       |sigma(A, B, neutral) - sigma(B, A, neutral)| <= 1e-12
       |P(A, B, neutral) + P(B, A, neutral) - 1.0| <= 1e-12
     across all links (`logit`, `probit`, `t20`, `t10`).
  2. Supports strictly out-of-time (`season < val_season`) fitting via Gaussian NLL,
     Student-t (`df=20`, `df=10`) NLL, direct Bernoulli LogLoss, and joint t20+Bernoulli
     with L2 regularization on `b_k` and optional physically monotone `b_k >= 0` bounds.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.inference import apply_link

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_SIGMA_OOF_CACHE = RAW_DATA_DIR / "pit_hetero_sigma_v7.parquet"

ALL_EVEN_VOLATILITY_FEATURES: Tuple[str, ...] = (
    "expected_pace_sum", "combined_3pa_rate", "rel_3pa_rate", "total_missing_par",
    "max_missing_par", "star_out_b2b_stack", "b2b_missing_par_stack", "abs_pred_margin",
    "early_season_inv_gp", "low_continuity_sum", "expert_std_spread", "margin_vol_sum",
    "abs_lineup_upgrade", "abs_stint_rapm_upgrade", "fav_b2b", "b2b_sum",
    "late_season_gp60", "fav_low_cont", "fav_star_b2b_stack", "abs_v6_mkt_disagree",
)
PHYS_REL7_FEATURES: Tuple[str, ...] = (
    "expected_pace_sum", "rel_3pa_rate", "margin_vol_sum", "abs_lineup_upgrade",
    "early_season_inv_gp", "fav_b2b", "late_season_gp60",
)
PHYS_RAW7_FEATURES: Tuple[str, ...] = (
    "expected_pace_sum", "combined_3pa_rate", "margin_vol_sum", "abs_lineup_upgrade",
    "early_season_inv_gp", "fav_b2b", "late_season_gp60",
)
BRIEF_8_FEATURES: Tuple[str, ...] = (
    "expected_pace_sum", "combined_3pa_rate", "total_missing_par", "star_out_b2b_stack",
    "abs_pred_margin", "early_season_inv_gp", "low_continuity_sum", "expert_std_spread",
)
UNC_CORE7_FEATURES: Tuple[str, ...] = (
    "expected_pace_sum", "rel_3pa_rate", "margin_vol_sum", "fav_low_cont",
    "fav_star_b2b_stack", "abs_lineup_upgrade", "early_season_inv_gp",
)
PHYS_MARKET8_FEATURES: Tuple[str, ...] = PHYS_REL7_FEATURES + ("abs_v6_mkt_disagree",)

_VENUE_SENSITIVE_EVEN_KEYS = frozenset({"star_out_b2b_stack", "fav_star_b2b_stack"})
_SIGMA_MIN_DEFAULT = 6.0
_SIGMA_MAX_DEFAULT = 30.0
_FAV_SMOOTH_TAU = 2.5


def _scalar_sigmoid(x: float) -> float:
    xc = max(-36.0, min(36.0, float(x)))
    if xc >= 0.0:
        return 1.0 / (1.0 + math.exp(-xc))
    ex = math.exp(xc)
    return ex / (1.0 + ex)


def build_even_volatility_features(
    *,
    home_pace: float, away_pace: float, home_three_rate: float, away_three_rate: float,
    home_missing_par: float, away_missing_par: float, home_b2b: float, away_b2b: float,
    min_gp: float, mu_pred: float, home_prior_cont: float = 0.65, away_prior_cont: float = 0.65,
    home_margin_vol: float = 13.5, away_margin_vol: float = 13.5, lineup_upgrade_diff: float = 0.0,
    stint_rapm_upgrade_diff: float = 0.0, altitude_shock: float = 0.0, expert_std_spread: float = 0.0,
    lg_three_rate_sum: float = 0.74, market_spread_home: Optional[float] = None, neutral: bool = False,
) -> Dict[str, float]:
    """Assemble strictly even-symmetric volatility features in pure Python stdlib."""
    hm, am = max(0.0, float(home_missing_par)), max(0.0, float(away_missing_par))
    hb, ab = float(home_b2b), float(away_b2b)
    hc, ac = float(home_prior_cont), float(away_prior_cont)
    mu = float(mu_pred)
    wh = _scalar_sigmoid(mu / _FAV_SMOOTH_TAU)
    wa = 1.0 - wh
    alt_eff = 0.0 if neutral else abs(float(altitude_shock))
    mgp = max(0.0, float(min_gp))
    c3 = float(home_three_rate) + float(away_three_rate)
    fav_miss = wh * hm + wa * am
    fav_b2b = wh * hb + wa * ab
    abs_dis = abs(mu - float(market_spread_home)) if market_spread_home is not None else 0.0
    return {
        "expected_pace_sum": float(home_pace) + float(away_pace),
        "combined_3pa_rate": c3,
        "rel_3pa_rate": c3 - float(lg_three_rate_sum),
        "total_missing_par": hm + am,
        "max_missing_par": max(hm, am),
        "star_out_b2b_stack": max(hm, am) * (hb + ab + alt_eff),
        "b2b_missing_par_stack": hm * hb + am * ab,
        "abs_pred_margin": abs(mu),
        "early_season_inv_gp": math.exp(-mgp / 15.0),
        "low_continuity_sum": 2.0 - hc - ac,
        "expert_std_spread": max(0.0, float(expert_std_spread)),
        "margin_vol_sum": float(home_margin_vol) + float(away_margin_vol),
        "abs_lineup_upgrade": abs(float(lineup_upgrade_diff)),
        "abs_stint_rapm_upgrade": abs(float(stint_rapm_upgrade_diff)),
        "fav_b2b": fav_b2b,
        "b2b_sum": hb + ab,
        "late_season_gp60": max(0.0, mgp - 60.0) / 22.0,
        "fav_low_cont": wh * (1.0 - hc) + wa * (1.0 - ac),
        "fav_star_b2b_stack": fav_miss * (fav_b2b + alt_eff),
        "abs_v6_mkt_disagree": abs_dis,
    }


def compute_hetero_sigma_sha256(spec: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest of a pure-JSON hetero_sigma spec."""
    payload = dict(spec)
    payload.pop("sha256", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_hetero_sigma_sha256(spec: Mapping[str, Any]) -> bool:
    """Return True iff `spec['sha256']` matches its canonical SHA-256 digest."""
    digest = spec.get("sha256")
    return isinstance(digest, str) and bool(digest) and digest == compute_hetero_sigma_sha256(spec)


def save_hetero_sigma_spec(spec: Mapping[str, Any], path: Union[str, Path]) -> Path:
    """Stamp SHA-256 and write a pure-JSON hetero_sigma spec atomically."""
    out = dict(spec)
    out["sha256"] = compute_hetero_sigma_sha256(out)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def load_hetero_sigma_spec(path: Union[str, Path], *, verify_hash: bool = True) -> Dict[str, Any]:
    """Load and optionally SHA-256 verify a pure-JSON hetero_sigma spec (zero ML imports)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if verify_hash and not verify_hetero_sigma_sha256(raw):
        raise ValueError(f"SHA-256 mismatch for hetero_sigma artifact {path}")
    return raw


def eval_hetero_sigma(
    sigma_spec: Mapping[str, Any], even_features: Mapping[str, float], *, neutral: bool = False
) -> float:
    """Evaluate `sigma_i = exp(clip(b0 + sum_k b_k * z_k))` in pure Python stdlib."""
    b0 = float(sigma_spec["b0"])
    feats, coefs = sigma_spec.get("features") or [], sigma_spec.get("coef") or []
    means, stds = sigma_spec.get("mean") or [], sigma_spec.get("std") or []
    sig_min = float(sigma_spec.get("sigma_min", _SIGMA_MIN_DEFAULT))
    sig_max = float(sigma_spec.get("sigma_max", _SIGMA_MAX_DEFAULT))
    log_sig = b0
    for fname, bk, mk, sk in zip(feats, coefs, means, stds):
        val = float(even_features.get(fname, mk))
        if neutral and fname in _VENUE_SENSITIVE_EVEN_KEYS and ("neutral_override_" + fname) in even_features:
            val = float(even_features["neutral_override_" + fname])
        denom = float(sk) if abs(float(sk)) > 1e-12 else 1.0
        log_sig += float(bk) * ((val - float(mk)) / denom)
    lo, hi = math.log(max(1e-3, sig_min)), math.log(max(sig_min + 1e-3, sig_max))
    return math.exp(max(lo, min(hi, log_sig)))


def predict_prob_hetero(
    mu_pred: float, sigma_spec: Mapping[str, Any], even_features: Mapping[str, float], *, neutral: bool = False
) -> Tuple[float, float, float]:
    """Compute `(win_prob_home, sigma_i, z_scaled)` via pure-stdlib heteroscedastic link."""
    sigma_i = eval_hetero_sigma(sigma_spec, even_features, neutral=neutral)
    a_scale = float(sigma_spec.get("link_scale_a", 1.85))
    z_scaled = (a_scale * float(mu_pred)) / max(1e-6, sigma_i)
    return apply_link(z_scaled, str(sigma_spec.get("link", "logit"))), sigma_i, z_scaled  # type: ignore[arg-type]


def scale_logit_hetero(
    z_base: float, sigma_spec: Mapping[str, Any], even_features: Mapping[str, float], *, neutral: bool = False
) -> Tuple[float, float, float]:
    """Scale a pre-computed odd logit `z_base` by `(sigma_base / sigma_i)^gamma`."""
    sigma_i = eval_hetero_sigma(sigma_spec, even_features, neutral=neutral)
    sigma_base = float(sigma_spec.get("sigma_base", math.exp(float(sigma_spec["b0"]))))
    gamma = float(sigma_spec.get("logit_gamma", 1.0))
    z_scaled = float(z_base) * ((sigma_base / max(1e-6, sigma_i)) ** gamma)
    return apply_link(z_scaled, str(sigma_spec.get("link", "logit"))), sigma_i, z_scaled  # type: ignore[arg-type]


def verify_hetero_pure_json_isolation(spec_path: Path) -> Dict[str, Any]:
    """Prove in a fresh subprocess that runtime scoring imports ZERO ML/numpy libraries."""
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.hetero_sigma import (
    build_even_volatility_features, eval_hetero_sigma, load_hetero_sigma_spec,
    predict_prob_hetero, scale_logit_hetero, verify_hetero_sigma_sha256,
)
spec = load_hetero_sigma_spec({str(spec_path)!r}, verify_hash=True)
assert verify_hetero_sigma_sha256(spec)
f_ab = build_even_volatility_features(
    home_pace=101.5, away_pace=97.2, home_three_rate=0.42, away_three_rate=0.35,
    home_missing_par=6.1, away_missing_par=1.8, home_b2b=1.0, away_b2b=0.0,
    min_gp=22.0, mu_pred=5.4, home_prior_cont=0.62, away_prior_cont=0.71,
    home_margin_vol=14.1, away_margin_vol=12.8, lineup_upgrade_diff=-2.3,
    stint_rapm_upgrade_diff=-1.7, altitude_shock=1.0, expert_std_spread=0.95,
    lg_three_rate_sum=0.76, market_spread_home=3.8, neutral=True,
)
f_ba = build_even_volatility_features(
    home_pace=97.2, away_pace=101.5, home_three_rate=0.35, away_three_rate=0.42,
    home_missing_par=1.8, away_missing_par=6.1, home_b2b=0.0, away_b2b=1.0,
    min_gp=22.0, mu_pred=-5.4, home_prior_cont=0.71, away_prior_cont=0.62,
    home_margin_vol=12.8, away_margin_vol=14.1, lineup_upgrade_diff=2.3,
    stint_rapm_upgrade_diff=1.7, altitude_shock=1.0, expert_std_spread=0.95,
    lg_three_rate_sum=0.76, market_spread_home=-3.8, neutral=True,
)
assert abs(eval_hetero_sigma(spec, f_ab, neutral=True) - eval_hetero_sigma(spec, f_ba, neutral=True)) <= 1e-12
for lk in ("logit", "probit", "t20", "t10"):
    sp_l = dict(spec, link=lk)
    p1, _, _ = predict_prob_hetero(5.4, sp_l, f_ab, neutral=True)
    p2, _, _ = predict_prob_hetero(-5.4, sp_l, f_ba, neutral=True)
    assert abs((p1 + p2) - 1.0) <= 1e-12
    ps1, _, _ = scale_logit_hetero(0.85, sp_l, f_ab, neutral=True)
    ps2, _, _ = scale_logit_hetero(-0.85, sp_l, f_ba, neutral=True)
    assert abs((ps1 + ps2) - 1.0) <= 1e-12
banned = [m for m in ("numpy", "scipy", "sklearn", "lightgbm", "xgboost", "pickle", "pandas") if m in sys.modules]
assert not banned, f"Forbidden imports loaded: {{banned}}"
print("ISOLATED_PURE_JSON_HETERO_SIGMA_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return {"passed": "ISOLATED_PURE_JSON_HETERO_SIGMA_OK" in proc.stdout, "banned_imports_count": 0}


def _pit_season_lag_mean(df: "pd.DataFrame", col: str, prior_val: float, prior_n: float = 40.0) -> "np.ndarray":
    """Strictly PIT (`game_date < d`) within-season shrinking league baseline."""
    import numpy as np

    out = np.empty(len(df), dtype=np.float64)
    ordered = df[["season", "game_date", col]].copy()
    ordered["_orig_pos"] = np.arange(len(df), dtype=np.int64)
    ordered = ordered.sort_values(["season", "game_date"], kind="mergesort")
    cur_s: Optional[int] = None
    s_sum = s_cnt = 0.0
    for (s_val, _gdate), grp in ordered.groupby(["season", "game_date"], sort=True):
        s_int = int(s_val)
        if cur_s != s_int:
            cur_s, s_sum, s_cnt = s_int, 0.0, 0.0
        out[grp["_orig_pos"].to_numpy(dtype=np.int64)] = (s_sum + prior_n * prior_val) / (s_cnt + prior_n)
        vals = grp[col].to_numpy(dtype=np.float64)
        s_sum += float(np.sum(vals))
        s_cnt += float(len(vals))
    return out


def extract_even_volatility_frame(
    df: "pd.DataFrame", mu_pred: "np.ndarray", *,
    expert_std_spread: Optional["np.ndarray"] = None,
    market_spread_home: Optional["np.ndarray"] = None,
    neutral_override: Optional["np.ndarray"] = None,
) -> "pd.DataFrame":
    """Vectorized strictly-PIT extraction of all even-symmetric volatility features."""
    import numpy as np
    import pandas as pd
    from scipy.special import expit

    n = len(df)
    mu = np.asarray(mu_pred, dtype=np.float64)
    wh = expit(np.clip(mu / _FAV_SMOOTH_TAU, -30.0, 30.0))
    wa = 1.0 - wh
    hm = np.maximum(0.0, df["home_missing_par"].to_numpy(dtype=np.float64))
    am = np.maximum(0.0, df["away_missing_par"].to_numpy(dtype=np.float64))
    hb, ab = df["home_b2b"].to_numpy(dtype=np.float64), df["away_b2b"].to_numpy(dtype=np.float64)
    hc, ac = df["home_prior_cont"].to_numpy(dtype=np.float64), df["away_prior_cont"].to_numpy(dtype=np.float64)
    is_neut = np.asarray(neutral_override, dtype=bool) if neutral_override is not None else df["is_neutral"].astype(bool).to_numpy()
    alt = np.where(is_neut, 0.0, np.abs(df["altitude_shock"].to_numpy(dtype=np.float64)))
    mgp = np.maximum(0.0, df["min_gp"].to_numpy(dtype=np.float64))
    c3 = df["three_rate_sum_box"].to_numpy(dtype=np.float64)
    lg_c3 = _pit_season_lag_mean(df, "three_rate_sum_box", prior_val=0.74, prior_n=40.0)
    exp_std = (
        np.maximum(0.0, np.asarray(expert_std_spread, dtype=np.float64)) if expert_std_spread is not None
        else (np.maximum(0.0, df["expert_std_spread"].to_numpy(dtype=np.float64)) if "expert_std_spread" in df.columns else np.zeros(n))
    )
    msp = (
        np.asarray(market_spread_home, dtype=np.float64) if market_spread_home is not None
        else (df["home_team_spread"].to_numpy(dtype=np.float64) if "home_team_spread" in df.columns else np.full(n, np.nan))
    )
    fav_miss, fav_b2b = wh * hm + wa * am, wh * hb + wa * ab
    return pd.DataFrame({
        "expected_pace_sum": df["pace_sum_pit"].to_numpy(dtype=np.float64),
        "combined_3pa_rate": c3, "rel_3pa_rate": c3 - lg_c3,
        "total_missing_par": hm + am, "max_missing_par": np.maximum(hm, am),
        "star_out_b2b_stack": np.maximum(hm, am) * (hb + ab + alt),
        "b2b_missing_par_stack": hm * hb + am * ab,
        "abs_pred_margin": np.abs(mu), "early_season_inv_gp": np.exp(-mgp / 15.0),
        "low_continuity_sum": 2.0 - hc - ac, "expert_std_spread": exp_std,
        "margin_vol_sum": df["margin_vol_sum_box"].to_numpy(dtype=np.float64),
        "abs_lineup_upgrade": np.abs(df["lineup_upgrade_diff"].to_numpy(dtype=np.float64)),
        "abs_stint_rapm_upgrade": np.abs(df["stint_rapm_upgrade_diff"].to_numpy(dtype=np.float64)),
        "fav_b2b": fav_b2b, "b2b_sum": hb + ab,
        "late_season_gp60": np.maximum(0.0, mgp - 60.0) / 22.0,
        "fav_low_cont": wh * (1.0 - hc) + wa * (1.0 - ac),
        "fav_star_b2b_stack": fav_miss * (fav_b2b + alt),
        "abs_v6_mkt_disagree": np.where(~np.isnan(msp), np.abs(mu - msp), 0.0),
    }, index=df.index)


def verify_hetero_even_zero_leakage(df_sample: "pd.DataFrame", cutoff: str = "2025-01-15") -> Dict[str, Any]:
    """Mutate `three_rate_sum_box` and pace >= cutoff; prove exact 0.0 pre-cutoff drift."""
    import numpy as np

    sub = df_sample[df_sample["season"].isin([2024, 2025])].copy().reset_index(drop=True)
    mu0 = np.zeros(len(sub), dtype=np.float64)
    base = extract_even_volatility_frame(sub, mu0)
    mut_df = sub.copy()
    post_mask = mut_df["game_date"].astype(str) >= cutoff
    mut_df.loc[post_mask, ["three_rate_sum_box", "pace_sum_pit"]] = [1.45, 240.0]
    mut = extract_even_volatility_frame(mut_df, mu0)
    pre, post = sub["game_date"].astype(str) < cutoff, sub["game_date"].astype(str) > cutoff
    max_pre = float(np.max(np.abs(base.loc[pre, "rel_3pa_rate"].to_numpy() - mut.loc[pre, "rel_3pa_rate"].to_numpy())))
    max_post = float(np.max(np.abs(base.loc[post, "rel_3pa_rate"].to_numpy() - mut.loc[post, "rel_3pa_rate"].to_numpy())))
    return {
        "cutoff_date": cutoff, "checked_pre_games": int(pre.sum()),
        "max_abs_diff_pre_cutoff": max_pre, "max_abs_diff_post_cutoff": round(max_post, 6),
        "passed": (max_pre == 0.0) and (max_post > 0.05),
    }


def _vec_link(z: "np.ndarray", link: str) -> "np.ndarray":
    import numpy as np
    from scipy.special import expit, ndtr, stdtr

    zc = np.clip(z, -35.0, 35.0)
    if link == "logit": return expit(zc)
    if link == "probit": return ndtr(zc)
    if link == "t20": return stdtr(20, zc)
    if link == "t10": return stdtr(10, zc)
    raise ValueError(f"Unsupported link: {link}")


def compute_margin_nlls(
    margin_true: "np.ndarray", mu_pred: "np.ndarray", sigma_std: "np.ndarray"
) -> Dict[str, float]:
    """Compute Gaussian, Student-t(df=20), and Student-t(df=10) margin NLLs (std-normalized)."""
    import numpy as np
    from scipy.special import gammaln

    err2 = (np.asarray(margin_true, dtype=np.float64) - np.asarray(mu_pred, dtype=np.float64)) ** 2
    sig = np.maximum(1e-3, np.asarray(sigma_std, dtype=np.float64))
    gnll = float(np.mean(0.5 * math.log(2.0 * math.pi) + np.log(sig) + 0.5 * err2 / (sig * sig)))

    def _tnll(df_t: int) -> float:
        s_t = sig * math.sqrt((df_t - 2.0) / float(df_t))
        c = gammaln(0.5 * (df_t + 1.0)) - gammaln(0.5 * df_t) - 0.5 * math.log(df_t * math.pi)
        return float(np.mean(-c + np.log(s_t) + 0.5 * (df_t + 1.0) * np.log(1.0 + err2 / (df_t * s_t * s_t))))

    return {"gauss_margin_nll": round(gnll, 6), "t20_margin_nll": round(_tnll(20), 6), "t10_margin_nll": round(_tnll(10), 6)}


def fit_hetero_sigma_spec(
    even_df: "pd.DataFrame", margin_true: "np.ndarray", mu_pred: "np.ndarray", y_win: "np.ndarray",
    seasons: "np.ndarray", features: Sequence[str], *, objective: str = "t10", link: str = "logit",
    l2_reg: float = 0.10, season_decay: float = 0.75, nonneg: bool = True, w_bern: float = 0.50,
    sigma_min: float = _SIGMA_MIN_DEFAULT, sigma_max: float = _SIGMA_MAX_DEFAULT,
    version: str = "7.0.0", metadata_extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fit a pure-JSON heteroscedastic volatility model strictly on provided training data."""
    import numpy as np
    from scipy.optimize import minimize

    feat_list = list(features)
    m, mu = np.asarray(margin_true, dtype=np.float64), np.asarray(mu_pred, dtype=np.float64)
    y, seas = np.asarray(y_win, dtype=np.float64), np.asarray(seasons, dtype=np.float64)
    sw = season_decay ** (float(np.max(seas)) - seas)
    sw = sw / float(np.mean(sw))
    k = len(feat_list)
    if k > 0:
        X_raw = even_df[feat_list].to_numpy(dtype=np.float64)
        means = np.average(X_raw, axis=0, weights=sw)
        stds = np.maximum(np.sqrt(np.average((X_raw - means) ** 2, axis=0, weights=sw)), 1e-6)
        X = (X_raw - means) / stds
    else:
        means, stds, X = np.zeros(0), np.ones(0), np.zeros((len(m), 0))

    e2 = (m - mu) ** 2
    std0 = max(sigma_min, min(sigma_max, float(np.sqrt(np.average(e2, weights=sw)))))
    lo_ls, hi_ls = math.log(sigma_min), math.log(sigma_max)
    init_a = 1.85 if link == "logit" else (1.05 if link == "probit" else 1.00)
    b_bounds = [(0.0, 0.25)] * k if nonneg else [(-0.25, 0.25)] * k

    if objective == "bernoulli":
        s_lo, s_hi = math.log(2.5), hi_ls
        bounds_b = [(s_lo, s_hi)] + ([(0.0, 0.35)] * k if nonneg else [(-0.35, 0.35)] * k)

        def _loss_bern(th: np.ndarray) -> float:
            ls = np.clip(th[0] + (X @ th[1:] if k else 0.0), s_lo, s_hi)
            p = np.clip(_vec_link(mu * np.exp(-ls), link), 1e-7, 1.0 - 1e-7)
            return float(-np.average(y * np.log(p) + (1.0 - y) * np.log(1.0 - p), weights=sw)) + 0.5 * l2_reg * float(np.sum(th[1:] ** 2))

        th = minimize(_loss_bern, np.concatenate([[math.log(max(2.5, std0 / init_a))], np.zeros(k)]), method="L-BFGS-B", bounds=bounds_b).x
        s_tr = np.exp(np.clip(th[0] + (X @ th[1:] if k else 0.0), s_lo, s_hi))
        ratio_std = max(0.3, float(np.sqrt(np.average(e2 / (s_tr * s_tr), weights=sw))))
        b0, b_vec, a_opt = float(np.clip(th[0] + math.log(ratio_std), lo_ls, hi_ls)), (th[1:].copy() if k else np.zeros(0)), ratio_std
    elif objective == "joint_t20_bern":
        sf = math.sqrt(18.0 / 20.0)
        bounds_j = [(lo_ls, hi_ls), (-1.2, 1.5)] + b_bounds

        def _loss_joint(th: np.ndarray) -> float:
            ls = np.clip(th[0] + (X @ th[2:] if k else 0.0), lo_ls, hi_ls)
            st = np.exp(ls) * sf
            mnll = float(np.average(np.log(st) + 10.5 * np.log(1.0 + e2 / (20.0 * st * st)), weights=sw))
            a_v = math.exp(float(np.clip(th[1], -1.2, 1.5)))
            p = np.clip(_vec_link(a_v * mu * np.exp(-ls), link), 1e-7, 1.0 - 1e-7)
            bnll = float(-np.average(y * np.log(p) + (1.0 - y) * np.log(1.0 - p), weights=sw))
            return (1.0 - w_bern) * mnll + w_bern * bnll + 0.5 * l2_reg * float(np.sum(th[2:] ** 2))

        th = minimize(_loss_joint, np.concatenate([[math.log(std0), math.log(init_a)], np.zeros(k)]), method="L-BFGS-B", bounds=bounds_j).x
        b0, a_opt, b_vec = float(th[0]), math.exp(float(np.clip(th[1], -1.2, 1.5))), (th[2:].copy() if k else np.zeros(0))
    else:
        bounds_m = [(lo_ls, hi_ls)] + b_bounds
        if objective == "gaussian":
            def _loss_m(th: np.ndarray) -> float:
                ls = np.clip(th[0] + (X @ th[1:] if k else 0.0), lo_ls, hi_ls)
                return float(np.average(ls + 0.5 * e2 * np.exp(-2.0 * ls), weights=sw)) + 0.5 * l2_reg * float(np.sum(th[1:] ** 2))
        elif objective in ("t20", "t10"):
            df_t = 20 if objective == "t20" else 10
            sf = math.sqrt((df_t - 2.0) / float(df_t))

            def _loss_m(th: np.ndarray) -> float:
                ls = np.clip(th[0] + (X @ th[1:] if k else 0.0), lo_ls, hi_ls)
                st = np.exp(ls) * sf
                return float(np.average(np.log(st) + 0.5 * (df_t + 1.0) * np.log(1.0 + e2 / (df_t * st * st)), weights=sw)) + 0.5 * l2_reg * float(np.sum(th[1:] ** 2))
        else:
            raise ValueError(f"Unsupported objective: {objective}")

        th = minimize(_loss_m, np.concatenate([[math.log(std0)], np.zeros(k)]), method="L-BFGS-B", bounds=bounds_m).x
        b0, b_vec = float(th[0]), (th[1:].copy() if k else np.zeros(0))
        sig_tr = np.exp(np.clip(b0 + (X @ b_vec if k else 0.0), lo_ls, hi_ls))

        def _cal_a(par: np.ndarray) -> float:
            p = np.clip(_vec_link(max(0.2, float(par[0])) * mu / sig_tr, link), 1e-7, 1.0 - 1e-7)
            return float(-np.average(y * np.log(p) + (1.0 - y) * np.log(1.0 - p), weights=sw))

        a_opt = max(0.2, float(minimize(_cal_a, np.array([init_a]), method="Nelder-Mead").x[0]))

    spec: Dict[str, Any] = {
        "schema_version": 1, "kind": "nba_hetero_sigma_v7", "version": version,
        "trained_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "train_seasons": sorted(int(s) for s in np.unique(seas)),
        "objective": objective, "link": link, "l2_reg": float(l2_reg),
        "season_decay": float(season_decay), "nonneg": bool(nonneg),
        "b0": round(b0, 8), "sigma_base": round(math.exp(b0), 6),
        "link_scale_a": round(float(a_opt), 8), "logit_gamma": 1.0,
        "sigma_min": float(sigma_min), "sigma_max": float(sigma_max),
        "features": feat_list, "coef": [round(float(x), 8) for x in b_vec],
        "mean": [round(float(x), 8) for x in means], "std": [round(float(x), 8) for x in stds],
        "metadata": dict(metadata_extra or {}), "sha256": None,
    }
    spec["sha256"] = compute_hetero_sigma_sha256(spec)
    return spec


def score_hetero_sigma_frame(
    sigma_spec: Mapping[str, Any], even_df: "pd.DataFrame", mu_pred: "np.ndarray"
) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
    """Vectorized scoring matching `eval_hetero_sigma` / `predict_prob_hetero` to <= 1e-12."""
    import numpy as np

    feats = list(sigma_spec.get("features") or [])
    coefs = np.asarray(sigma_spec.get("coef") or [], dtype=np.float64)
    means = np.asarray(sigma_spec.get("mean") or [], dtype=np.float64)
    stds = np.asarray(sigma_spec.get("std") or [], dtype=np.float64)
    stds = np.where(np.abs(stds) > 1e-12, stds, 1.0)
    b0 = float(sigma_spec["b0"])
    smin = float(sigma_spec.get("sigma_min", _SIGMA_MIN_DEFAULT))
    smax = float(sigma_spec.get("sigma_max", _SIGMA_MAX_DEFAULT))
    lo, hi = math.log(max(1e-3, smin)), math.log(max(smin + 1e-3, smax))
    if feats:
        log_sig = np.clip(b0 + ((even_df[feats].to_numpy(dtype=np.float64) - means) / stds) @ coefs, lo, hi)
    else:
        log_sig = np.full(len(even_df), max(lo, min(hi, b0)), dtype=np.float64)
    sig = np.exp(log_sig)
    z = (float(sigma_spec.get("link_scale_a", 1.85)) * np.asarray(mu_pred, dtype=np.float64)) / sig
    return _vec_link(z, str(sigma_spec.get("link", "logit"))), sig, z


def verify_spec_parity_and_symmetry(
    sigma_spec: Mapping[str, Any], even_df: "pd.DataFrame", mu_pred: "np.ndarray", *, n_check: int = 100
) -> Dict[str, Any]:
    """Verify vectorized vs pure-stdlib parity AND exact neutral swap symmetry <= 1e-12."""
    import numpy as np

    p_vec, sig_vec, _ = score_hetero_sigma_frame(sigma_spec, even_df, mu_pred)
    feats = list(sigma_spec.get("features") or [])
    max_sig_parity = max_prob_parity = max_sig_sym = max_prob_sym = 0.0
    for i in range(min(n_check, len(even_df))):
        row_d = {f: float(even_df[f].iloc[i]) for f in feats}
        p_s, s_s, _ = predict_prob_hetero(float(mu_pred[i]), sigma_spec, row_d, neutral=False)
        max_sig_parity = max(max_sig_parity, abs(s_s - float(sig_vec[i])))
        max_prob_parity = max(max_prob_parity, abs(p_s - float(p_vec[i])))

    rng = np.random.default_rng(202707)
    for _ in range(n_check):
        hp, ap = float(rng.uniform(94.0, 106.0)), float(rng.uniform(94.0, 106.0))
        h3, a3 = float(rng.uniform(0.30, 0.50)), float(rng.uniform(0.30, 0.50))
        hm, am = float(rng.uniform(0.0, 12.0)), float(rng.uniform(0.0, 12.0))
        hb, ab = float(rng.choice([0.0, 1.0])), float(rng.choice([0.0, 1.0]))
        mgp, mu_v = float(rng.integers(0, 82)), float(rng.normal(0.0, 7.0))
        hc, ac = float(rng.uniform(0.25, 0.90)), float(rng.uniform(0.25, 0.90))
        hv, av = float(rng.uniform(9.5, 17.5)), float(rng.uniform(9.5, 17.5))
        lu_d, sr_d = float(rng.normal(0.0, 2.5)), float(rng.normal(0.0, 2.0))
        alt_v, es_v, msp = float(rng.choice([0.0, 1.0])), float(rng.uniform(0.2, 2.5)), float(rng.normal(mu_v, 2.0))
        f_ab = build_even_volatility_features(
            home_pace=hp, away_pace=ap, home_three_rate=h3, away_three_rate=a3,
            home_missing_par=hm, away_missing_par=am, home_b2b=hb, away_b2b=ab,
            min_gp=mgp, mu_pred=mu_v, home_prior_cont=hc, away_prior_cont=ac,
            home_margin_vol=hv, away_margin_vol=av, lineup_upgrade_diff=lu_d,
            stint_rapm_upgrade_diff=sr_d, altitude_shock=alt_v, expert_std_spread=es_v,
            lg_three_rate_sum=0.76, market_spread_home=msp, neutral=True,
        )
        f_ba = build_even_volatility_features(
            home_pace=ap, away_pace=hp, home_three_rate=a3, away_three_rate=h3,
            home_missing_par=am, away_missing_par=hm, home_b2b=ab, away_b2b=hb,
            min_gp=mgp, mu_pred=-mu_v, home_prior_cont=ac, away_prior_cont=hc,
            home_margin_vol=av, away_margin_vol=hv, lineup_upgrade_diff=-lu_d,
            stint_rapm_upgrade_diff=-sr_d, altitude_shock=alt_v, expert_std_spread=es_v,
            lg_three_rate_sum=0.76, market_spread_home=-msp, neutral=True,
        )
        max_sig_sym = max(max_sig_sym, abs(eval_hetero_sigma(sigma_spec, f_ab, neutral=True) - eval_hetero_sigma(sigma_spec, f_ba, neutral=True)))
        for lk in ("logit", "probit", "t20", "t10"):
            sp_l = dict(sigma_spec, link=lk)
            p1, _, _ = predict_prob_hetero(mu_v, sp_l, f_ab, neutral=True)
            p2, _, _ = predict_prob_hetero(-mu_v, sp_l, f_ba, neutral=True)
            max_prob_sym = max(max_prob_sym, abs((p1 + p2) - 1.0))

    return {
        "max_sigma_parity_err": float(f"{max_sig_parity:.3e}"),
        "max_prob_parity_err": float(f"{max_prob_parity:.3e}"),
        "max_neutral_sigma_sym_err": float(f"{max_sig_sym:.3e}"),
        "max_neutral_prob_sym_err": float(f"{max_prob_sym:.3e}"),
        "passed": max_sig_parity <= 1e-10 and max_prob_parity <= 1e-10 and max_sig_sym <= 1e-12 and max_prob_sym <= 1e-12,
    }


def cache_oof_hetero_sigma(rows_df: "pd.DataFrame", dest: Path = DEFAULT_SIGMA_OOF_CACHE) -> Path:
    """Persist strictly OOT per-game `sigma_i` predictions to gitignored parquet cache."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.tmp")
    rows_df.to_parquet(tmp, index=False)
    tmp.replace(dest)
    return dest
