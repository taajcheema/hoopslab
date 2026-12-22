"""DP & artifact-loading helpers for `ml/series_sim.py`."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from api.shared.contracts import ModelArtifact, PlayoffTeamOdds, PredictionRequest
from api.shared.storage import INJURY_WEIGHTS, LocalStorageService
from ml.playoff_model import (
    DEFAULT_PLAYOFFS_V1_ARTIFACT_PATH,
    DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH,
    load_playoff_artifact,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAYOFFS_V5_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "playoffs_v5.json"
DEFAULT_PLAYOFFS_V4_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "playoffs_v4.json"
DEFAULT_PLAYOFFS_V3_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "playoffs_v3.json"

# NBA Best-of-7 2-2-1-1-1 hosting pattern (Games 1..7)
SERIES_HOSTS: Tuple[str, ...] = ("higher", "higher", "lower", "lower", "higher", "lower", "higher")

DEFAULT_ZIGZAG_LOGIT_SHIFT = 0.18
DEFAULT_SIGMA_SERIES = 0.20

# Exact 9-point Gauss-Hermite quadrature nodes & normalized symmetric probabilities
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(9)
_GH_Z: Tuple[float, ...] = tuple(float(x * math.sqrt(2.0)) for x in _GH_X)
_GH_W_RAW = [float(w / math.sqrt(math.pi)) for w in _GH_W]
_GH_W_SUM = sum(_GH_W_RAW)
_GH_PROB: Tuple[float, ...] = tuple(w / _GH_W_SUM for w in _GH_W_RAW)


def _logit(p: float) -> float:
    pc = max(1e-9, min(1.0 - 1e-9, float(p)))
    return math.log(pc / (1.0 - pc))


def _sigmoid(z: float) -> float:
    zc = max(-36.0, min(36.0, float(z)))
    if zc >= 0.0:
        return 1.0 / (1.0 + math.exp(-zc))
    ez = math.exp(zc)
    return ez / (1.0 + ez)


def _get_zigzag_shift(artifact: Optional[ModelArtifact]) -> float:
    if artifact is not None:
        meta = artifact.metadata or {}
        if isinstance(meta, dict) and meta.get("zigzag_logit_shift") is not None:
            return max(0.03, min(0.25, float(meta["zigzag_logit_shift"])))
        integ = artifact.metrics.get("integrity", {})
        if isinstance(integ, dict) and integ.get("zigzag_logit_shift") is not None:
            return max(0.03, min(0.25, float(integ["zigzag_logit_shift"])))
    return DEFAULT_ZIGZAG_LOGIT_SHIFT


def _get_sigma_series(artifact: Optional[ModelArtifact]) -> float:
    if artifact is not None:
        meta = artifact.metadata or {}
        if isinstance(meta, dict) and meta.get("sigma_series") is not None:
            return max(0.0, min(0.60, float(meta["sigma_series"])))
        integ = artifact.metrics.get("integrity", {})
        if isinstance(integ, dict) and integ.get("sigma_series") is not None:
            return max(0.0, min(0.60, float(integ["sigma_series"])))
    return DEFAULT_SIGMA_SERIES


def _load_preferred_playoffs_artifact(
    storage: LocalStorageService, version: Optional[str] = None
) -> Optional[ModelArtifact]:
    """Load playoffs artifact (`playoffs_v5` default -> `v4` -> `v3` -> `v2` -> `v1`), honoring explicit `version`."""
    if version:
        art = storage.load_model_artifact("playoffs", version=version)
        if art is not None:
            return art
    for fname in ("playoffs_v5.json", "playoffs_v4.json", "playoffs_v3.json", "playoffs_v2.json", "playoffs_v1.json"):
        cand = storage.models_dir / fname
        art = load_playoff_artifact(cand)
        if art is not None:
            return art
    art = storage.load_model_artifact("playoffs")
    if art is not None:
        return art
    return (
        load_playoff_artifact(DEFAULT_PLAYOFFS_V5_ARTIFACT_PATH)
        or load_playoff_artifact(DEFAULT_PLAYOFFS_V4_ARTIFACT_PATH)
        or load_playoff_artifact(DEFAULT_PLAYOFFS_V3_ARTIFACT_PATH)
        or load_playoff_artifact(DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH)
        or load_playoff_artifact(DEFAULT_PLAYOFFS_V1_ARTIFACT_PATH)
    )


def _load_preferred_regseason_artifact(
    storage: LocalStorageService, version: Optional[str] = None
) -> Optional[ModelArtifact]:
    """Load regular-season artifact (`regseason_v10` default -> `v8` -> `v7` -> `v6` -> `v2` -> `v1`)."""
    if version:
        art = storage.load_model_artifact("regseason", version=version)
        if art is not None:
            return art
    for fname in ("regseason_v10.json", "regseason_v8.json", "regseason_v7.json", "regseason_v6.json", "regseason_v2.json", "regseason_v1.json"):
        cand = storage.models_dir / fname
        if cand.is_file():
            try:
                return ModelArtifact.model_validate(json.loads(cand.read_text(encoding="utf-8")))
            except Exception as exc:
                logger.debug("Skipping invalid regseason artifact %s: %s", cand.name, exc)
    return storage.load_model_artifact("regseason")


def exact_series_dp(
    p_higher_by_game: List[float],
    higher_wins: int = 0,
    lower_wins: int = 0,
    use_zigzag: bool = True,
    zigzag_logit_shift: float = DEFAULT_ZIGZAG_LOGIT_SHIFT,
) -> Tuple[float, float, float, Dict[str, float]]:
    """Exact dynamic programming for Best-of-7 (2-2-1-1-1) series with optional binary zigzag."""
    if len(p_higher_by_game) < 7:
        raise ValueError("p_higher_by_game must contain 7 probabilities (Games 1..7)")

    states: Dict[Tuple[int, int, Optional[str]], float] = {(int(higher_wins), int(lower_wins), None): 1.0}
    length_probs: Dict[str, float] = {f"{side}_in_{k}": 0.0 for side in ("higher", "lower") for k in (4, 5, 6, 7)}

    start_games = int(higher_wins) + int(lower_wins)
    shift = float(zigzag_logit_shift)

    for step in range(start_games, 7):
        next_states: Dict[Tuple[int, int, Optional[str]], float] = {}
        base_p = float(p_higher_by_game[step])
        base_logit = _logit(base_p)

        for (wh, wl, prev), prob_mass in states.items():
            if prob_mass == 0.0 or wh == 4 or wl == 4:
                continue

            if use_zigzag and prev == "higher":
                p_eff = _sigmoid(base_logit - shift)
            elif use_zigzag and prev == "lower":
                p_eff = _sigmoid(base_logit + shift)
            else:
                p_eff = base_p

            nh, nl = wh + 1, wl
            mass_h = prob_mass * p_eff
            if nh == 4:
                length_probs[f"higher_in_{nh + nl}"] += mass_h
            else:
                key = (nh, nl, "higher")
                next_states[key] = next_states.get(key, 0.0) + mass_h

            nh2, nl2 = wh, wl + 1
            mass_l = prob_mass * (1.0 - p_eff)
            if nl2 == 4:
                length_probs[f"lower_in_{nh2 + nl2}"] += mass_l
            else:
                key = (nh2, nl2, "lower")
                next_states[key] = next_states.get(key, 0.0) + mass_l

        states = next_states

    p_higher_total = sum(length_probs[f"higher_in_{k}"] for k in (4, 5, 6, 7))
    p_lower_total = sum(length_probs[f"lower_in_{k}"] for k in (4, 5, 6, 7))
    expected_games = sum(
        float(k) * (length_probs[f"higher_in_{k}"] + length_probs[f"lower_in_{k}"])
        for k in (4, 5, 6, 7)
    )
    return p_higher_total, p_lower_total, expected_games, length_probs


def correlated_series_dp(
    p_higher_by_game: List[float],
    higher_wins: int = 0,
    lower_wins: int = 0,
    use_zigzag: bool = True,
    zigzag_logit_shift: float = DEFAULT_ZIGZAG_LOGIT_SHIFT,
    series_shock_sigma: float = DEFAULT_SIGMA_SERIES,
) -> Tuple[float, float, float, Dict[str, float]]:
    """Gauss-Hermite correlated Best-of-7 DP with latent matchup shock `u ~ N(0, sigma_series^2)`."""
    sigma = float(series_shock_sigma)
    if sigma <= 1e-9:
        return exact_series_dp(
            p_higher_by_game,
            higher_wins=higher_wins,
            lower_wins=lower_wins,
            use_zigzag=use_zigzag,
            zigzag_logit_shift=zigzag_logit_shift,
        )

    base_logits = [_logit(p) for p in p_higher_by_game[:7]]
    length_probs: Dict[str, float] = {f"{side}_in_{k}": 0.0 for side in ("higher", "lower") for k in (4, 5, 6, 7)}

    for z_node, w_node in zip(_GH_Z, _GH_PROB):
        shock = sigma * z_node
        p_shifted = [_sigmoid(bl + shock) for bl in base_logits]
        _, _, _, lp = exact_series_dp(
            p_shifted,
            higher_wins=higher_wins,
            lower_wins=lower_wins,
            use_zigzag=use_zigzag,
            zigzag_logit_shift=zigzag_logit_shift,
        )
        for key in length_probs:
            length_probs[key] += w_node * lp[key]

    p_higher_total = sum(length_probs[f"higher_in_{k}"] for k in (4, 5, 6, 7))
    p_lower_total = sum(length_probs[f"lower_in_{k}"] for k in (4, 5, 6, 7))
    expected_games = sum(
        float(k) * (length_probs[f"higher_in_{k}"] + length_probs[f"lower_in_{k}"])
        for k in (4, 5, 6, 7)
    )
    return p_higher_total, p_lower_total, expected_games, length_probs


def _team_star_pars(
    profile: Dict[str, Any],
    override_out: Optional[Sequence[str]] = None,
    heal_frac: float = 0.0,
) -> Tuple[float, float]:
    """Compute active `(best_par, top2_par)` from team roster, honoring injuries & manual overrides."""
    roster = profile.get("roster") or []
    if not roster:
        return float(profile.get("best_par", 0.0)), float(profile.get("top2_par", 0.0))

    tokens = [str(x).strip().lower() for x in (override_out or ()) if str(x).strip()]
    pace_sc = float(profile.get("pace", 99.0)) / 100.0
    active_pars: List[float] = []
    for pl in roster:
        par = max(0.0, float(getattr(pl, "bpm_pit", 0.0)) + 2.0) * pace_sc * (float(getattr(pl, "mpg", 0.0)) / 48.0)
        status = str(getattr(pl, "injury_status", "Active"))
        note = str(getattr(pl, "injury_note", "") or "").lower()
        pid_l = str(getattr(pl, "player_id", "")).strip().lower()
        name_l = str(getattr(pl, "name", "")).strip().lower()
        is_overridden = any(tok == pid_l or tok == name_l or (len(tok) >= 4 and tok in name_l) for tok in tokens)
        is_perm = status == "Out" and any(kw in note for kw in ("out for season", "season-ending", "torn acl", "achilles"))
        if is_overridden:
            avail = 0.0
        else:
            eff_heal = 0.0 if is_perm else max(0.0, min(1.0, heal_frac))
            avail = max(0.0, 1.0 - float(INJURY_WEIGHTS.get(status, 0.0)) * (1.0 - eff_heal))
        if avail > 0.15:
            active_pars.append(par * avail)
    active_pars.sort(reverse=True)
    return (float(active_pars[0]) if active_pars else 0.0), (float(sum(active_pars[:2])) if active_pars else 0.0)


def _augment_playoff_features(
    home_prof: Dict[str, Any],
    away_prof: Dict[str, Any],
    req: PredictionRequest,
    ctx: Dict[str, Any],
    heal_frac: float = 0.0,
) -> Dict[str, float]:
    """Ensure Playoffs v2/v3 features (`top2_par_diff`, `best_par_diff`, `prev_winner_home`, `prior_round_games_g12_diff`) are populated."""
    feats = dict(ctx["features"])
    h_best, h_top2 = _team_star_pars(home_prof, req.home_out_players, heal_frac=heal_frac)
    a_best, a_top2 = _team_star_pars(away_prof, req.away_out_players, heal_frac=heal_frac)
    feats["best_par_diff"] = h_best - a_best
    feats["top2_par_diff"] = h_top2 - a_top2
    feats["prev_winner_home"] = float(getattr(req, "prev_winner_home", 0.0))
    gnum = int(req.series_home_wins) + int(req.series_away_wins) + 1
    pr_diff = float(getattr(req, "prior_round_games_diff", 0.0))
    feats["prior_round_games_diff"] = pr_diff
    feats["prior_round_games_g12_diff"] = pr_diff if gnum <= 2 else 0.0
    feats["series_prev_3p_lg_luck_diff"] = float(getattr(req, "series_prev_3p_lg_luck_diff", 0.0))
    qsq_fb = float(getattr(req, "series_prev_qsq_3p_luck_fb_diff", 0.0))
    feats["series_prev_qsq_3p_luck_fb_diff"] = qsq_fb if abs(qsq_fb) > 1e-12 else feats["series_prev_3p_lg_luck_diff"]
    return feats


def run_playin_tournament(
    seeded_conf: np.ndarray,
    p_single: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized NBA Play-In Tournament for one conference across `n_sims`."""
    n_sims = seeded_conf.shape[0]
    s7, s8, s9, s10 = seeded_conf[:, 6], seeded_conf[:, 7], seeded_conf[:, 8], seeded_conf[:, 9]

    w78_home = rng.random(n_sims) < p_single[s7, s8]
    seed7_win = np.where(w78_home, s7, s8)
    lose_78 = np.where(w78_home, s8, s7)

    w910_home = rng.random(n_sims) < p_single[s9, s10]
    win_910 = np.where(w910_home, s9, s10)

    w8_home = rng.random(n_sims) < p_single[lose_78, win_910]
    seed8_win = np.where(w8_home, lose_78, win_910)
    return seed7_win, seed8_win


def _slot_dict(
    label: str,
    h_num: int,
    l_num: int,
    hi: PlayoffTeamOdds,
    lo: PlayoffTeamOdds,
    p_key: str,
    p_val: float,
) -> Dict[str, object]:
    return {
        "label": label,
        "higher_seed_num": h_num,
        "lower_seed_num": l_num,
        "higher_seed": hi.team_id,
        "lower_seed": lo.team_id,
        "higher_abbr": hi.abbr,
        "lower_abbr": lo.abbr,
        "higher_name": hi.name,
        "lower_name": lo.name,
        "higher_color": hi.color,
        "lower_color": lo.color,
        p_key: round(p_val, 4),
    }
