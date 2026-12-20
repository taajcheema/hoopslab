"""Antisymmetry, pure-JSON runtime, SHA-256, and OOT benchmark tests for RegSeason v1.

Verifies:
  1. |P(A, B, neutral) + P(B, A, neutral) - 1.0| <= 1e-12 across all links & frozen artifact.
  2. Pure-JSON loading & scoring runs in a fresh subprocess with ZERO sklearn/lightgbm/xgboost/pickle imports.
  3. Canonical SHA-256 hash matches and detects tampering.
  4. Frozen `regseason_v1.json` beats naive FiveThirtyEight Margin Elo and Raw NetRtg
     on 2026 Holdout and 2027 Unseen OOS when re-scored strictly via pure-JSON runtime.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import CalibrationBlock, LinearBlock, ModelArtifact, PredictionRequest
from api.shared.inference_service import InferenceService
from api.shared.storage import LocalStorageService
from ml.features_pit import CANONICAL_REGSEASON_FEATURES, build_regseason_pit_features
from ml.inference import (
    apply_link,
    compute_artifact_sha256,
    load_pure_json_artifact,
    predict_proba_pure_json,
    score_pure_json_artifact,
    verify_artifact_sha256,
)
from ml.regseason_model import compute_classification_metrics, score_dataframe_pure_json

MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v1.json"
EVAL_PATH = REPO_ROOT / "data" / "logs" / "regseason_eval_v1.json"
GAMES_PATH = REPO_ROOT / "data" / "raw" / "canonical_games.parquet"
PBOX_PATH = REPO_ROOT / "data" / "raw" / "canonical_player_box.parquet"


def test_regseason_artifact_schema_canonical_features_and_sha256() -> None:
    """Validate frozen regseason_v1.json contract, canonical feature names, and SHA-256."""
    assert MODEL_PATH.is_file(), f"Missing trained model artifact: {MODEL_PATH}"
    assert EVAL_PATH.is_file(), f"Missing eval log artifact: {EVAL_PATH}"

    artifact = load_pure_json_artifact(MODEL_PATH, verify_hash=True)
    assert artifact.kind == "nba_regseason_v1"
    assert artifact.train_seasons == [2018, 2019, 2020, 2021, 2022, 2023, 2024]
    assert artifact.val_seasons == [2025]
    assert artifact.holdout_seasons == [2026]
    assert verify_artifact_sha256(artifact)
    assert artifact.sha256 == compute_artifact_sha256(artifact)

    # Neutral calibration intercept MUST be strictly 0.0
    assert artifact.calibration["neutral"].intercept == 0.0

    # Every feature must be in the exact canonical set from api/shared/inference_service.py
    canonical_set = set(CANONICAL_REGSEASON_FEATURES)
    assert set(artifact.linear.features).issubset(canonical_set)
    assert artifact.margin_linear is not None
    assert set(artifact.margin_linear.features).issubset(canonical_set)

    # Tampering with a single weight must invalidate SHA-256
    tampered = artifact.model_copy(deep=True)
    tampered.linear.coef[0] += 1e-5
    assert not verify_artifact_sha256(tampered)


def test_exact_neutral_antisymmetry_pure_json_and_api() -> None:
    """Prove |P(A,B,neutral) + P(B,A,neutral) - 1.0| <= 1e-12 directly & via InferenceService."""
    artifact = load_pure_json_artifact(MODEL_PATH, verify_hash=True)
    rng = np.random.default_rng(2027)

    odd_features = [f for f in artifact.linear.features if f != "altitude_shock"]
    for _ in range(30):
        f_ab = {f: float(rng.normal(0.0, 4.0)) for f in odd_features}
        # Deliberately inject non-zero venue features to confirm neutral=True zeroes them
        f_ab["altitude_shock"] = float(rng.uniform(0.0, 1.0))
        f_ab["travel_miles"] = float(rng.uniform(0.0, 2500.0))
        f_ab["tz_delta"] = float(rng.choice([0.0, 1.0, 2.0, 3.0]))
        f_ab["is_home"] = 1.0

        f_ba = {f: -f_ab[f] for f in odd_features}
        f_ba["altitude_shock"] = float(rng.uniform(0.0, 1.0))
        f_ba["travel_miles"] = float(rng.uniform(0.0, 2500.0))
        f_ba["tz_delta"] = float(rng.choice([0.0, 1.0, 2.0, 3.0]))
        f_ba["is_home"] = 1.0

        z_ab, sp_ab, _, hca_ab, _ = score_pure_json_artifact(artifact, f_ab, neutral=True)
        z_ba, sp_ba, _, hca_ba, _ = score_pure_json_artifact(artifact, f_ba, neutral=True)
        p_ab = apply_link(z_ab, artifact.link)
        p_ba = apply_link(z_ba, artifact.link)

        assert hca_ab == 0.0 and hca_ba == 0.0
        assert abs(z_ab + z_ba) <= 1e-12
        assert abs(sp_ab + sp_ba) <= 1e-12
        assert abs((p_ab + p_ba) - 1.0) <= 1e-12

    # Verify all 4 links + paired home_b2b/away_b2b antisymmetry
    for link in ("logit", "probit", "t20", "t10"):
        synth = ModelArtifact(
            kind="nba_regseason_v1",
            version="sym-test",
            trained_at="2026-12-20T00:00:00Z",
            train_seasons=[2018],
            val_seasons=[2025],
            holdout_seasons=[2026],
            link=link,  # type: ignore[arg-type]
            sigma_margin=13.0,
            linear=LinearBlock(
                features=["adj_net_diff", "home_b2b", "away_b2b", "is_home", "altitude_shock"],
                coef=[0.6, -0.14, 0.19, 0.25, 0.10],
                mean=[0.1, 0.15, 0.18, 0.98, 0.05],
                std=[5.0, 0.35, 0.38, 0.12, 0.20],
                intercept=0.22,
            ),
            calibration={
                "home": CalibrationBlock(temp=1.04, intercept=-0.03),
                "neutral": CalibrationBlock(temp=1.04, intercept=0.0),
            },
        )
        p1 = predict_proba_pure_json(
            synth,
            {"adj_net_diff": 6.3, "home_b2b": 1.0, "away_b2b": 0.0, "is_home": 1.0, "altitude_shock": 0.9},
            neutral=True,
        )
        p2 = predict_proba_pure_json(
            synth,
            {"adj_net_diff": -6.3, "home_b2b": 0.0, "away_b2b": 1.0, "is_home": 1.0, "altitude_shock": 0.0},
            neutral=True,
        )
        assert abs((p1 + p2) - 1.0) <= 1e-12

    # End-to-end API InferenceService neutral symmetry with asymmetric overrides
    storage = LocalStorageService(root=REPO_ROOT, season=2027)
    svc = InferenceService(storage=storage)
    r1 = svc.predict_matchup(
        PredictionRequest(
            home_team="bos",
            away_team="okc",
            mode="regseason",
            neutral=True,
            home_b2b=True,
            away_b2b=False,
            home_rest_days=0,
            away_rest_days=2,
        )
    )
    r2 = svc.predict_matchup(
        PredictionRequest(
            home_team="okc",
            away_team="bos",
            mode="regseason",
            neutral=True,
            home_b2b=False,
            away_b2b=True,
            home_rest_days=2,
            away_rest_days=0,
        )
    )
    assert r1.model_version == f"nba_regseason_v1:{artifact.version}"
    assert abs((r1.win_prob_home + r2.win_prob_home) - 1.0) <= 1e-12
    assert abs(r1.fair_spread_home + r2.fair_spread_home) <= 1e-12


def test_pure_json_subprocess_without_ml_or_pickle_imports() -> None:
    """Fresh subprocess loads & scores regseason_v1.json without sklearn/lightgbm/xgboost/pickle."""
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.inference import (
    load_pure_json_artifact,
    predict_proba_pure_json,
    score_pure_json_artifact,
    verify_artifact_sha256,
)

art = load_pure_json_artifact({str(MODEL_PATH)!r}, verify_hash=True)
assert verify_artifact_sha256(art)

f_ab = {{
    "adj_net_diff": 5.4,
    "adj_ortg_diff": 3.1,
    "adj_drtg_diff": -2.3,
    "pace_diff": 1.2,
    "last10_net_diff": 4.0,
    "active_par_diff": 2.5,
    "injury_adj_pts": 1.1,
    "win_pct_diff": 0.14,
    "rest_diff": 1.0,
    "b2b_diff": -1.0,
    "rest_travel_adj_pts": 2.15,
    "altitude_shock": 0.85,
    "is_home": 1.0,
}}
f_ba = {{k: (-v if k not in ("altitude_shock", "is_home") else 0.0) for k, v in f_ab.items()}}

p_home = predict_proba_pure_json(art, f_ab, neutral=False)
p_n_ab = predict_proba_pure_json(art, f_ab, neutral=True)
p_n_ba = predict_proba_pure_json(art, f_ba, neutral=True)

assert 0.5 < p_n_ab < p_home < 1.0
assert abs((p_n_ab + p_n_ba) - 1.0) <= 1e-12

forbidden = [
    m for m in ("sklearn", "lightgbm", "xgboost", "pickle", "scipy", "numpy")
    if m in sys.modules
]
assert not forbidden, f"Forbidden modules imported during pure-JSON runtime: {{forbidden}}"
print("PURE_JSON_SUBPROCESS_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PURE_JSON_SUBPROCESS_OK" in proc.stdout


def test_regseason_v1_beats_elo_on_2026_holdout_and_2027_oos() -> None:
    """Verify frozen regseason_v1.json beats naive Elo & Raw NetRtg on 2026 holdout & 2027 OOS."""
    artifact = load_pure_json_artifact(MODEL_PATH, verify_hash=True)
    eval_log = json.loads(EVAL_PATH.read_text(encoding="utf-8"))

    # 1. Verify stored metrics in both regseason_v1.json and regseason_eval_v1.json
    for split in ("val_2025", "holdout_2026", "forward_2027"):
        m_mod = artifact.metrics[split]
        m_elo_ll = artifact.metrics["elo_baseline"][f"{split}_log_loss"]
        m_elo_br = artifact.metrics["elo_baseline"][f"{split}_brier"]
        m_net_ll = artifact.metrics["net_rtg_baseline"][f"{split}_log_loss"]

        assert m_mod["log_loss"] < m_elo_ll, f"{split}: model LL did not beat Elo"
        assert m_mod["brier"] < m_elo_br, f"{split}: model Brier did not beat Elo"
        assert m_mod["log_loss"] < m_net_ll, f"{split}: model LL did not beat Raw NetRtg"
        assert abs(m_mod["log_loss"] - eval_log["splits"][split]["regseason_v1"]["log_loss"]) <= 1e-6

    # 2. Independently re-score real 2026 holdout & 2027 OOS games through pure-JSON runtime
    games = pd.read_parquet(GAMES_PATH)
    pbox = pd.read_parquet(PBOX_PATH)
    feat_df = build_regseason_pit_features(games, pbox)

    for split, season in (("holdout_2026", 2026), ("forward_2027", 2027)):
        sdf = feat_df[feat_df["season"] == season].reset_index(drop=True)
        y = sdf["home_win"].to_numpy(dtype=np.float64)
        p_mod, _ = score_dataframe_pure_json(artifact, sdf, artifact.linear.features)
        p_elo = sdf["elo_prob_home"].to_numpy(dtype=np.float64)

        mod_met = compute_classification_metrics(y, p_mod)
        elo_met = compute_classification_metrics(y, p_elo)

        assert mod_met["log_loss"] < elo_met["log_loss"]
        assert mod_met["brier"] < elo_met["brier"]
        assert abs(mod_met["log_loss"] - artifact.metrics[split]["log_loss"]) <= 1e-5
        assert abs(mod_met["brier"] - artifact.metrics[split]["brier"]) <= 1e-5
