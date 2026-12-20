"""48-Minute NBA Live In-Game Win Probability Engine (`nba_live_48m_v2` PowOU).

Pure-JSON runtime scorer (ZERO pickle / ZERO sklearn / ZERO scipy / ZERO numpy
at inference time) implementing the Phase 4 Tier-2 Sub-Brownian Power-Law OU
(`PowOU`) Champion trained on 2019-2025 dense 2-minute NBA play-by-play.

Guarantees:
  - `total_seconds = 2880.0` (4 x 720s quarters) + `300.0s` OT periods
  - Pre-tip (`t=2880.0`, `score_diff=0`, default live fields): exact Brownian
    pre-game match (`<= 1e-12`), including when `is_playoffs=True`
  - End-of-game (`t=0.0`, non-tied): exact lock (`1.0` / `0.0`); tied -> 5-min OT
  - Exact antisymmetry under full home/away swap (`<= 1e-12`)
  - Clean Tier-1 Drop-In degradation when optional Tier-2 fields (`possession_home`,
    `next_quarter_poss_home`, `live_ftm_diff`, `live_pf_diff`, `is_playoffs`) are
    omitted, plus backward-compatible scoring of explicit `nba_live_48m_v1` artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

from api.shared.contracts import (
    LiveCalculateRequest,
    LiveProbOutput,
    ModelArtifact,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_LIVE_V1_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "live_48m_v1.json"
DEFAULT_LIVE_V2_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "live_48m_v2.json"
DEFAULT_LIVE_V3_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "live_48m_v3.json"
DEFAULT_LIVE_ARTIFACT_PATH = DEFAULT_LIVE_V3_ARTIFACT_PATH

REGULATION_SECONDS = 2880.0
QUARTER_SECONDS = 720.0
OT_SECONDS = 300.0
_SQRT_2 = math.sqrt(2.0)
_STARTED_TAU_SCALE = 0.015
_RUN4M_DECAY_TAU = 180.0 / REGULATION_SECONDS

# Promoted Tier-2 PowOU v2 pure-JSON parameter order (11 params)
LIVE_48M_V2_PARAMS: Tuple[str, ...] = (
    "sig_pre",
    "alpha",
    "gamma",
    "k_sc",
    "p_sc",
    "w_se",
    "w_poss",
    "w_qbrk",
    "w_ft",
    "w_pf",
    "w_po",
)

# Promoted PowOU v3 pure-JSON parameter order (14 params: 11 v2 + 3 orthogonal v3 pillars)
LIVE_48M_V3_PARAMS: Tuple[str, ...] = LIVE_48M_V2_PARAMS + (
    "w_oncourt",
    "w_xefg_qual",
    "w_run4m",
)

# Fallback PowOU v2 parameters (used only if live_48m_v2.json is absent)
_FALLBACK_V2_PARAMS: Dict[str, float] = {
    "sig_pre": 12.217848,
    "alpha": 0.404289,
    "gamma": 0.801957,
    "k_sc": 0.758467,
    "p_sc": 0.459988,
    "w_se": 0.289843,
    "w_poss": 0.357513,
    "w_qbrk": 0.256352,
    "w_ft": 0.083717,
    "w_pf": 0.104709,
    "w_po": 0.165565,
    "w_oncourt": 0.0,
    "w_xefg_qual": 0.0,
    "w_run4m": 0.0,
}

# Fallback PowOU v3 parameters (used only if live_48m_v3.json is absent)
_FALLBACK_V3_PARAMS: Dict[str, float] = {
    "sig_pre": 12.392333,
    "alpha": 0.416685,
    "gamma": 0.826516,
    "k_sc": 0.780761,
    "p_sc": 0.433507,
    "w_se": 0.360609,
    "w_poss": 0.36428,
    "w_qbrk": 0.254766,
    "w_ft": 0.09209,
    "w_pf": 0.109909,
    "w_po": 0.171207,
    "w_oncourt": 0.084204,
    "w_xefg_qual": 0.787108,
    "w_run4m": 0.096648,
}

# Legacy v1 feature names & fallback coefficients (preserved for backward compatibility)
LIVE_48M_FEATURES: Tuple[str, ...] = (
    "z_brownian",
    "z_score_elap",
    "z_prior_elap",
    "z_3pt_reg",
    "z_orb",
    "z_tov",
    "z_fta",
    "z_bonus",
    "z_foul_trouble",
)
_FALLBACK_SIGMA_FULL = 12.2
_FALLBACK_COEFS: Dict[str, float] = {
    "z_brownian": 1.0,
    "z_score_elap": 0.06,
    "z_prior_elap": -0.05,
    "z_3pt_reg": -0.22,
    "z_orb": 0.28,
    "z_tov": -0.30,
    "z_fta": 0.14,
    "z_bonus": 0.85,
    "z_foul_trouble": -0.35,
}

CHECKPOINT_SPECS: Tuple[Tuple[str, int, float, float], ...] = (
    ("end_q1", 1, 0.0, 2160.0),
    ("halftime", 2, 0.0, 1440.0),
    ("end_q3", 3, 0.0, 720.0),
    ("q4_6m", 4, 360.0, 360.0),
    ("q4_2m", 4, 120.0, 120.0),
)


def foul_trouble_threshold(period: int) -> int:
    """Exact NBA 6-foul quarter thresholds matching `api/shared/live_poller.py`."""
    if period <= 1:
        return 2
    if period == 2:
        return 3
    if period == 3:
        return 4
    return 5


def _norm_cdf(z: float) -> float:
    zc = max(-36.0, min(36.0, float(z)))
    return 0.5 * (1.0 + math.erf(zc / _SQRT_2))


def compute_live_sha256(artifact: ModelArtifact) -> str:
    """Compute canonical SHA-256 hex digest matching `ml.inference.verify_artifact_sha256`."""
    validated = ModelArtifact.model_validate(artifact.model_dump(mode="json"))
    payload = validated.model_dump(mode="json")
    payload.pop("sha256", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_live_sha256(artifact: ModelArtifact) -> bool:
    """Verify stored SHA-256 digest (accepts canonical v2 and legacy v1 format)."""
    if not artifact.sha256:
        return False
    if artifact.sha256 == compute_live_sha256(artifact):
        return True
    validated = ModelArtifact.model_validate(artifact.model_dump(mode="json"))
    payload = validated.model_dump(mode="json")
    payload["sha256"] = None
    alt = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    return artifact.sha256 == alt


class _LiveArtifactCache:
    """Thread-safe mtime-cached loader for pure-JSON live artifacts (v2 -> v1 fallback)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: Dict[Path, Tuple[int, int, ModelArtifact]] = {}

    def _load_one(self, path: Path) -> Optional[ModelArtifact]:
        with self._lock:
            if not path.is_file():
                self._entries.pop(path, None)
                return None
            st = path.stat()
            sig = (st.st_mtime_ns, st.st_size)
            cached = self._entries.get(path)
            if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
                return cached[2]
            with path.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
            art = ModelArtifact.model_validate(raw)
            self._entries[path] = (sig[0], sig[1], art)
            return art

    def get(self, path: Optional[Path] = None) -> Optional[ModelArtifact]:
        if path is not None:
            return self._load_one(path)
        for cand in (
            DEFAULT_LIVE_V3_ARTIFACT_PATH,
            DEFAULT_LIVE_V2_ARTIFACT_PATH,
            DEFAULT_LIVE_V1_ARTIFACT_PATH,
        ):
            art = self._load_one(cand)
            if art is not None:
                return art
        return None


_ARTIFACT_CACHE = _LiveArtifactCache()

_VERSION_PATH_MAP: Dict[str, Path] = {
    "v3": DEFAULT_LIVE_V3_ARTIFACT_PATH,
    "live_48m_v3": DEFAULT_LIVE_V3_ARTIFACT_PATH,
    "nba_live_48m_v3": DEFAULT_LIVE_V3_ARTIFACT_PATH,
    "v2": DEFAULT_LIVE_V2_ARTIFACT_PATH,
    "live_48m_v2": DEFAULT_LIVE_V2_ARTIFACT_PATH,
    "nba_live_48m_v2": DEFAULT_LIVE_V2_ARTIFACT_PATH,
    "v1": DEFAULT_LIVE_V1_ARTIFACT_PATH,
    "live_48m_v1": DEFAULT_LIVE_V1_ARTIFACT_PATH,
    "nba_live_48m_v1": DEFAULT_LIVE_V1_ARTIFACT_PATH,
}


def load_live_artifact(
    path: Optional[Path] = None, *, version: Optional[str] = None
) -> Optional[ModelArtifact]:
    """Load frozen pure-JSON live artifact (defaults to `live_48m_v3.json` -> `v2` -> `v1`)."""
    if path is not None:
        return _ARTIFACT_CACHE.get(path)
    if version:
        v_key = str(version).strip().lower().split(":", 1)[0]
        target = _VERSION_PATH_MAP.get(v_key)
        if target is not None:
            art = _ARTIFACT_CACHE.get(target)
            if art is not None:
                return art
    return _ARTIFACT_CACHE.get(None)


def save_live_artifact(
    artifact: ModelArtifact, path: Path = DEFAULT_LIVE_ARTIFACT_PATH
) -> Path:
    """Stamp canonical SHA-256 and atomically save pure-JSON live artifact."""
    stamped = artifact.model_copy(update={"sha256": compute_live_sha256(artifact)})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(stamped.model_dump(mode="json"), fh, indent=2)
        fh.write("\n")
    tmp.replace(path)
    return path


def _extract_v2_params(artifact: Optional[ModelArtifact]) -> Tuple[Dict[str, float], str]:
    if artifact is None:
        return dict(_FALLBACK_V3_PARAMS), "nba_live_48m_v3:fallback"
    is_v3 = artifact.kind == "nba_live_48m_v3"
    params = dict(_FALLBACK_V3_PARAMS if is_v3 else _FALLBACK_V2_PARAMS)
    param_keys = LIVE_48M_V3_PARAMS if is_v3 else LIVE_48M_V2_PARAMS
    meta_p = (artifact.metadata or {}).get("params") if isinstance(artifact.metadata, dict) else None
    if isinstance(meta_p, dict):
        for k in param_keys:
            if k in meta_p:
                params[k] = float(meta_p[k])
    for fname, c, std in zip(artifact.linear.features, artifact.linear.coef, artifact.linear.std):
        if fname in params:
            denom = float(std) if abs(float(std)) > 1e-12 else 1.0
            params[fname] = float(c) / denom
    if not is_v3:
        params["w_oncourt"] = 0.0
        params["w_xefg_qual"] = 0.0
        params["w_run4m"] = 0.0
    return params, f"{artifact.kind}:{artifact.version}"


def _diagnostic_telemetry(
    req: LiveCalculateRequest,
    secs_in_period: float,
    tau_eff: float,
    sqrt_tau: float,
    v2_live_edge: float,
) -> Tuple[float, float, float]:
    """Compute odd-symmetric UI/API diagnostic breakdown fields without perturbing PowOU probabilities."""
    home_3p_exc = (
        3.0 * float(req.live_3pa_home) * (float(req.live_3p_pct_home) - float(req.pre_3p_pct_home))
        if req.live_3p_pct_home is not None and req.live_3pa_home > 0
        else 0.0
    )
    away_3p_exc = (
        3.0 * float(req.live_3pa_away) * (float(req.live_3p_pct_away) - float(req.pre_3p_pct_away))
        if req.live_3p_pct_away is not None and req.live_3pa_away > 0
        else 0.0
    )
    exc_3p_diff = max(-24.0, min(24.0, home_3p_exc - away_3p_exc))
    shooting_regression_pts = -0.04 * exc_3p_diff * sqrt_tau

    orb_c = max(-12.0, min(12.0, float(req.live_orb_diff)))
    tov_c = max(-12.0, min(12.0, float(req.live_tov_diff)))
    fta_c = max(-18.0, min(18.0, float(req.live_fta_diff)))
    bonus_diff = (1.0 if req.home_in_bonus else 0.0) - (1.0 if req.away_in_bonus else 0.0)
    diag_proc = (
        (0.03 * orb_c - 0.03 * tov_c + 0.02 * fta_c) * tau_eff
        + 0.10 * bonus_diff * min(1.0, secs_in_period / 360.0)
    )
    repeatable_edge_pts = v2_live_edge + diag_proc

    foul_par_diff = max(
        -12.0, min(12.0, float(req.home_foul_trouble_par) - float(req.away_foul_trouble_par))
    )
    foul_trouble_pts = -0.08 * foul_par_diff * sqrt_tau
    return shooting_regression_pts, repeatable_edge_pts, foul_trouble_pts


def _calculate_live_v2(
    req: LiveCalculateRequest,
    artifact: Optional[ModelArtifact],
    secs_in_period: float,
    seconds_remaining: float,
) -> LiveProbOutput:
    """Exact antisymmetric Tier-2 PowOU pure-JSON scorer (degrades cleanly to Tier-1 Drop-In)."""
    params, model_tag = _extract_v2_params(artifact)
    score_diff = float(req.score_diff_home)
    spread = float(req.pregame_spread_home)
    pace_factor = math.sqrt(max(140.0, float(req.pace_sum)) / 198.0)

    if seconds_remaining <= 0.0 and score_diff != 0.0:
        home_won = score_diff > 0.0
        p_home = 1.0 if home_won else 0.0
        return LiveProbOutput(
            win_prob_home=p_home,
            win_prob_away=1.0 - p_home,
            brownian_win_prob=p_home,
            expected_final_margin=score_diff,
            sigma_remaining=0.0,
            tau=0.0,
            seconds_remaining=0.0,
            shooting_regression_pts=0.0,
            repeatable_edge_pts=0.0,
            foul_trouble_pts=0.0,
            live_signal="Final — Home Win" if home_won else "Final — Away Win",
            model_tag=model_tag,
        )

    tau = seconds_remaining / REGULATION_SECONDS
    tau_eff = (OT_SECONDS / REGULATION_SECONDS) if seconds_remaining <= 0.0 else max(tau, 1e-6)
    elap = max(0.0, min(1.0, 1.0 - tau_eff))
    sqrt_tau = math.sqrt(tau_eff)
    sig_pre = params["sig_pre"]

    brownian_sigma = sig_pre * pace_factor * sqrt_tau
    brownian_win_prob = _norm_cdf((score_diff + spread * tau_eff) / brownian_sigma)

    is_po = 1.0 if bool(req.is_playoffs) else 0.0
    sigma_remaining = sig_pre * pace_factor * (tau_eff ** params["alpha"]) * (
        1.0 + params["w_po"] * is_po * elap
    )

    # Optional Tier-2 fields degrade cleanly to 0.0 (Tier-1 Drop-In) when omitted
    poss_live = max(-1.0, min(1.0, float(req.possession_home)))
    poss_qbrk = max(-1.0, min(1.0, float(req.next_quarter_poss_home)))
    has_ftm = ("live_ftm_diff" in req.model_fields_set) or (float(req.live_ftm_diff) != 0.0)
    excft = (
        max(-16.0, min(16.0, float(req.live_ftm_diff) - 0.78 * float(req.live_fta_diff)))
        if has_ftm
        else 0.0
    )
    pf_diff = max(-15.0, min(15.0, float(req.live_pf_diff)))

    sc_scale = math.exp(-params["k_sc"] * (tau_eff ** params["p_sc"])) + params["w_se"] * tau_eff * elap
    poss_pts = params["w_poss"] * poss_live + params["w_qbrk"] * poss_qbrk
    ft_pts = params["w_ft"] * excft * sqrt_tau
    pf_pts = params["w_pf"] * pf_diff * tau_eff

    # Optional v3 orthogonal pillars (vanish identically at pre-tip and when fields == 0.0)
    started = 1.0 - math.exp(-elap / _STARTED_TAU_SCALE)
    in_play = 1.0 if secs_in_period > 0.0 else 0.0
    oncourt_vs_exp = max(-25.0, min(25.0, float(req.oncourt_bpm_vs_exp)))
    xefg_qual_diff = max(-4.0, min(4.0, float(req.live_xefg_qual_diff)))
    run4m_diff = max(-20.0, min(20.0, float(req.run_4m_diff)))

    oncourt_pts = params["w_oncourt"] * oncourt_vs_exp * in_play * started * (tau_eff ** 0.25)
    xefg_pts = params["w_xefg_qual"] * xefg_qual_diff * started * sqrt_tau
    run4m_pts = params["w_run4m"] * run4m_diff * started * math.exp(-tau_eff / _RUN4M_DECAY_TAU)
    v3_pts = oncourt_pts + xefg_pts + run4m_pts

    expected_final_margin = (
        score_diff * sc_scale
        + spread * (tau_eff ** params["gamma"])
        + poss_pts
        + ft_pts
        + pf_pts
        + v3_pts
    )
    win_prob_home = _norm_cdf(expected_final_margin / sigma_remaining)
    win_prob_away = 1.0 - win_prob_home

    shooting_regression_pts, repeatable_edge_pts, foul_trouble_pts = _diagnostic_telemetry(
        req, secs_in_period, tau_eff, sqrt_tau, poss_pts + ft_pts + v3_pts
    )

    if seconds_remaining >= REGULATION_SECONDS and score_diff == 0.0:
        live_signal = "Pre-Tip"
    elif seconds_remaining <= 0.0 and score_diff == 0.0:
        live_signal = "Overtime Pending"
    elif abs(shooting_regression_pts) >= 1.0:
        live_signal = (
            "3PT Regression Risk (Home)"
            if shooting_regression_pts < 0.0
            else "3PT Regression Boost (Home)"
        )
    elif abs(foul_trouble_pts) >= 0.7:
        live_signal = "Foul Trouble Swing"
    elif abs(repeatable_edge_pts) >= 0.9:
        live_signal = "Repeatable Process Edge"
    else:
        live_signal = "On-Prior"

    return LiveProbOutput(
        win_prob_home=win_prob_home,
        win_prob_away=win_prob_away,
        brownian_win_prob=brownian_win_prob,
        expected_final_margin=expected_final_margin,
        sigma_remaining=sigma_remaining,
        tau=tau,
        seconds_remaining=seconds_remaining,
        shooting_regression_pts=shooting_regression_pts,
        repeatable_edge_pts=repeatable_edge_pts,
        foul_trouble_pts=foul_trouble_pts,
        live_signal=live_signal,
        model_tag=model_tag,
    )


def _calculate_live_v1(
    req: LiveCalculateRequest,
    artifact: ModelArtifact,
    secs_in_period: float,
    seconds_remaining: float,
) -> LiveProbOutput:
    """Backward-compatible scorer for explicit `nba_live_48m_v1` artifacts."""
    coefs = dict(_FALLBACK_COEFS)
    for fname, c, std in zip(artifact.linear.features, artifact.linear.coef, artifact.linear.std):
        denom = float(std) if abs(float(std)) > 1e-12 else 1.0
        coefs[fname] = float(c) / denom
    sigma_base = float(artifact.sigma_margin) if artifact.sigma_margin > 1.0 else _FALLBACK_SIGMA_FULL
    model_tag = f"{artifact.kind}:{artifact.version}"

    tau = seconds_remaining / REGULATION_SECONDS
    pace_factor = math.sqrt(max(140.0, float(req.pace_sum)) / 198.0)
    sigma_full = sigma_base * pace_factor
    score_diff = float(req.score_diff_home)
    spread = float(req.pregame_spread_home)

    if seconds_remaining <= 0.0 and score_diff != 0.0:
        p_home = 1.0 if score_diff > 0.0 else 0.0
        return LiveProbOutput(
            win_prob_home=p_home, win_prob_away=1.0 - p_home, brownian_win_prob=p_home,
            expected_final_margin=score_diff, sigma_remaining=0.0, tau=0.0, seconds_remaining=0.0,
            shooting_regression_pts=0.0, repeatable_edge_pts=0.0, foul_trouble_pts=0.0,
            live_signal="Final — Home Win" if score_diff > 0.0 else "Final — Away Win",
            model_tag=model_tag,
        )

    tau_eff = (OT_SECONDS / REGULATION_SECONDS) if seconds_remaining <= 0.0 else max(tau, 1e-6)
    sqrt_tau = math.sqrt(tau_eff)
    sigma_remaining = sigma_full * sqrt_tau
    elap = max(0.0, min(1.0, 1.0 - tau_eff))
    brownian_mean = score_diff + spread * tau_eff
    brownian_win_prob = _norm_cdf(brownian_mean / sigma_remaining)

    h3 = 3.0 * float(req.live_3pa_home) * (float(req.live_3p_pct_home) - float(req.pre_3p_pct_home)) if req.live_3p_pct_home is not None and req.live_3pa_home > 0 else 0.0
    a3 = 3.0 * float(req.live_3pa_away) * (float(req.live_3p_pct_away) - float(req.pre_3p_pct_away)) if req.live_3p_pct_away is not None and req.live_3pa_away > 0 else 0.0
    shooting_regression_pts = coefs["z_3pt_reg"] * max(-24.0, min(24.0, h3 - a3)) * sqrt_tau
    proc_pts = (
        coefs["z_orb"] * max(-12.0, min(12.0, float(req.live_orb_diff)))
        + coefs["z_tov"] * max(-12.0, min(12.0, float(req.live_tov_diff)))
        + coefs["z_fta"] * max(-18.0, min(18.0, float(req.live_fta_diff)))
    ) * tau_eff
    bonus_diff = (1.0 if req.home_in_bonus else 0.0) - (1.0 if req.away_in_bonus else 0.0)
    repeatable_edge_pts = proc_pts + coefs["z_bonus"] * bonus_diff * min(1.0, secs_in_period / 360.0)
    foul_trouble_pts = coefs["z_foul_trouble"] * max(-12.0, min(12.0, float(req.home_foul_trouble_par) - float(req.away_foul_trouble_par))) * sqrt_tau
    clock_adj_pts = coefs["z_score_elap"] * score_diff * elap + coefs["z_prior_elap"] * spread * tau_eff * elap

    expected_final_margin = coefs["z_brownian"] * brownian_mean + clock_adj_pts + shooting_regression_pts + repeatable_edge_pts + foul_trouble_pts
    win_prob_home = _norm_cdf(expected_final_margin / sigma_remaining)
    live_signal = "Pre-Tip" if (seconds_remaining >= REGULATION_SECONDS and score_diff == 0.0) else ("Overtime Pending" if seconds_remaining <= 0.0 else "On-Prior")
    return LiveProbOutput(
        win_prob_home=win_prob_home, win_prob_away=1.0 - win_prob_home, brownian_win_prob=brownian_win_prob,
        expected_final_margin=expected_final_margin, sigma_remaining=sigma_remaining, tau=tau,
        seconds_remaining=seconds_remaining, shooting_regression_pts=shooting_regression_pts,
        repeatable_edge_pts=repeatable_edge_pts, foul_trouble_pts=foul_trouble_pts,
        live_signal=live_signal, model_tag=model_tag,
    )


def calculate_live_win_prob(
    req: LiveCalculateRequest,
    artifact: Optional[ModelArtifact] = None,
    artifact_path: Optional[Path] = None,
) -> LiveProbOutput:
    """Evaluate exact antisymmetric 48-minute NBA live win probability (pure JSON, zero ML deps)."""
    art = artifact if artifact is not None else load_live_artifact(artifact_path, version=req.model_version)
    if req.period <= 4:
        secs_in_period = max(0.0, min(QUARTER_SECONDS, float(req.seconds_left_in_period)))
        seconds_remaining = float(4 - req.period) * QUARTER_SECONDS + secs_in_period
    else:
        secs_in_period = max(0.0, min(OT_SECONDS, float(req.seconds_left_in_period)))
        seconds_remaining = secs_in_period

    if art is not None and art.kind == "nba_live_48m_v1":
        return _calculate_live_v1(req, art, secs_in_period, seconds_remaining)
    return _calculate_live_v2(req, art, secs_in_period, seconds_remaining)


# ---------------------------------------------------------------------------
# Lazy training-only entrypoints (keeps pure-JSON inference free of numpy/scipy)
# ---------------------------------------------------------------------------


def _norm_cdf_vec(z: "np.ndarray") -> "np.ndarray":
    from ml.live_48m_pbp import _norm_cdf_vec as _fn
    return _fn(z)


def _norm_pdf_vec(z: "np.ndarray") -> "np.ndarray":
    from ml.live_48m_pbp import _norm_pdf_vec as _fn
    return _fn(z)


def _build_pit_game_priors(games_df: "pd.DataFrame", pbox_df: "pd.DataFrame", seasons: Sequence[int]):
    from ml.live_48m_pbp import _build_pit_game_priors as _fn
    return _fn(games_df, pbox_df, seasons)


def _build_live_design_matrix(df: "pd.DataFrame", sigma_base: float):
    from ml.live_48m_pbp import _build_live_design_matrix as _fn
    return _fn(df, sigma_base)


def extract_pbp_checkpoints(
    seasons: Sequence[int] = tuple(range(2019, 2028)),
    raw_dir: Path = RAW_DATA_DIR,
    include_ot: bool = True,
) -> "pd.DataFrame":
    """Extract dense 2-minute (+ optional OT) strictly causal NBA PBP checkpoints."""
    from ml.live_48m_pbp import extract_pbp_dense
    return extract_pbp_dense(seasons=seasons, include_ot=include_ot, raw_dir=raw_dir)


def train_and_evaluate_live_48m(
    cp_df: "pd.DataFrame",
    train_seasons: Sequence[int] = (2019, 2020, 2021, 2022, 2023, 2024),
    val_seasons: Sequence[int] = (2025,),
    holdout_seasons: Sequence[int] = (2026,),
    oos_seasons: Sequence[int] = (2027,),
) -> Tuple[ModelArtifact, Dict[str, Any]]:
    """Train Tier-2 Pure-JSON PowOU v2 on 2019-2025 dense PBP & evaluate 2025/2026/2027."""
    from ml.live_48m_pbp import train_and_evaluate_live_48m_v2
    return train_and_evaluate_live_48m_v2(
        cp_df,
        train_seasons=train_seasons,
        val_seasons=val_seasons,
        holdout_seasons=holdout_seasons,
        oos_seasons=oos_seasons,
    )
