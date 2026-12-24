"""Antisymmetry, pure-JSON runtime, SHA-256, and OOT benchmark tests for RegSeason v1 & v2.

Verifies:
  1. |P(A, B, neutral) + P(B, A, neutral) - 1.0| <= 1e-12 across all links, v1, v2, and early_gp_temp.
  2. Pure-JSON loading & scoring runs in a fresh subprocess with ZERO sklearn/lightgbm/xgboost/pickle imports.
  3. Canonical SHA-256 hash matches and detects tampering for both v1 and v2 artifacts.
  4. Frozen `regseason_v1.json` invariants remain intact on disk.
  5. Frozen `regseason_v2.json` beats `regseason_v1.json`, FiveThirtyEight Margin Elo, and Raw NetRtg
     on 2021-2025 OOT CV, 2025 Val, 2026 Holdout, AND 2027 Unseen OOS via pure-JSON runtime.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import CalibrationBlock, LinearBlock, ModelArtifact, PredictionRequest
from api.shared.inference_service import InferenceService
from api.shared.storage import LocalStorageService
from ml.features_pit import (
    CANONICAL_REGSEASON_FEATURES,
    PITFeatureConfig,
    build_regseason_pit_features,
)
from ml.inference import (
    apply_link,
    compute_artifact_sha256,
    load_pure_json_artifact,
    predict_proba_pure_json,
    score_pure_json_artifact,
    verify_artifact_sha256,
)
from ml.player_impact import PlayerImpactConfig
from ml.regseason_model import (
    REGSEASON_V2_FEATURES,
    compute_classification_metrics,
    score_dataframe_pure_json,
)

MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v1.json"
EVAL_PATH = REPO_ROOT / "data" / "logs" / "regseason_eval_v1.json"
MODEL_V2_PATH = REPO_ROOT / "data" / "models" / "regseason_v2.json"
EVAL_V2_PATH = REPO_ROOT / "data" / "logs" / "regseason_eval_v2.json"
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
    assert artifact.calibration["neutral"].intercept == 0.0

    canonical_set = set(CANONICAL_REGSEASON_FEATURES)
    assert set(artifact.linear.features).issubset(canonical_set)
    assert artifact.margin_linear is not None
    assert set(artifact.margin_linear.features).issubset(canonical_set)

    tampered = artifact.model_copy(deep=True)
    tampered.linear.coef[0] += 1e-5
    assert not verify_artifact_sha256(tampered)


def test_regseason_v2_artifact_schema_canonical_features_and_sha256() -> None:
    """Validate promoted regseason_v2.json contract, canonical feature names, and SHA-256."""
    assert MODEL_V2_PATH.is_file(), f"Missing trained v2 model artifact: {MODEL_V2_PATH}"
    assert EVAL_V2_PATH.is_file(), f"Missing v2 eval log artifact: {EVAL_V2_PATH}"

    artifact = load_pure_json_artifact(MODEL_V2_PATH, verify_hash=True)
    assert artifact.kind == "nba_regseason_v2"
    assert artifact.version == "2.0.0"
    assert artifact.train_seasons == list(range(2016, 2027))
    assert artifact.val_seasons == [2025]
    assert artifact.holdout_seasons == [2026]
    assert verify_artifact_sha256(artifact)
    assert artifact.sha256 == compute_artifact_sha256(artifact)
    assert artifact.calibration["neutral"].intercept == 0.0

    canonical_set = set(CANONICAL_REGSEASON_FEATURES)
    assert set(artifact.linear.features) == set(REGSEASON_V2_FEATURES)
    assert set(artifact.linear.features).issubset(canonical_set)
    assert artifact.margin_linear is not None
    assert set(artifact.margin_linear.features).issubset(canonical_set)
    assert "live_team_fields_required" in artifact.metadata

    tampered = artifact.model_copy(deep=True)
    tampered.linear.coef[0] += 1e-5
    assert not verify_artifact_sha256(tampered)


def _assert_artifact_neutral_symmetry(artifact: ModelArtifact, seed: int) -> None:
    rng = np.random.default_rng(seed)
    odd_features = [f for f in artifact.linear.features if f != "altitude_shock"]
    for _ in range(30):
        f_ab = {f: float(rng.normal(0.0, 4.0)) for f in odd_features}
        f_ab["altitude_shock"] = float(rng.uniform(0.0, 1.0))
        f_ab["travel_miles"] = float(rng.uniform(0.0, 2500.0))
        f_ab["tz_delta"] = float(rng.choice([0.0, 1.0, 2.0, 3.0]))
        f_ab["is_home"] = 1.0
        f_ab["min_gp"] = float(rng.integers(0, 60))

        f_ba = {f: -f_ab[f] for f in odd_features}
        f_ba["altitude_shock"] = float(rng.uniform(0.0, 1.0))
        f_ba["travel_miles"] = float(rng.uniform(0.0, 2500.0))
        f_ba["tz_delta"] = float(rng.choice([0.0, 1.0, 2.0, 3.0]))
        f_ba["is_home"] = 1.0
        f_ba["min_gp"] = f_ab["min_gp"]

        z_ab, sp_ab, _, hca_ab, _ = score_pure_json_artifact(artifact, f_ab, neutral=True)
        z_ba, sp_ba, _, hca_ba, _ = score_pure_json_artifact(artifact, f_ba, neutral=True)
        p_ab = apply_link(z_ab, artifact.link)
        p_ba = apply_link(z_ba, artifact.link)

        assert hca_ab == 0.0 and hca_ba == 0.0
        assert abs(z_ab + z_ba) <= 1e-12
        assert abs(sp_ab + sp_ba) <= 1e-12
        assert abs((p_ab + p_ba) - 1.0) <= 1e-12


def test_exact_neutral_antisymmetry_pure_json_and_api() -> None:
    """Prove |P(A,B,neutral) + P(B,A,neutral) - 1.0| <= 1e-12 for v1, v2, early_gp_temp & API."""
    art_v1 = load_pure_json_artifact(MODEL_PATH, verify_hash=True)
    art_v2 = load_pure_json_artifact(MODEL_V2_PATH, verify_hash=True)
    _assert_artifact_neutral_symmetry(art_v1, seed=2027)
    _assert_artifact_neutral_symmetry(art_v2, seed=2028)

    # Verify early_gp_temp metadata support preserves exact neutral antisymmetry <= 1e-12
    art_early = art_v2.model_copy(deep=True)
    art_early.metadata["early_gp_temp"] = 1.12
    art_early.metadata["early_gp_threshold"] = 20
    _assert_artifact_neutral_symmetry(art_early, seed=2029)
    f_pos = {f: (2.0 if f == "adj_ortg_diff" else 0.0) for f in art_early.linear.features}
    p_early = predict_proba_pure_json(art_early, {**f_pos, "min_gp": 8.0}, neutral=True)
    p_late = predict_proba_pure_json(art_early, {**f_pos, "min_gp": 40.0}, neutral=True)
    assert 0.5 < p_early < p_late < 1.0

    # Verify all 4 links + paired home_b2b/away_b2b antisymmetry
    for link in ("logit", "probit", "t20", "t10"):
        synth = ModelArtifact(
            kind="nba_regseason_v2",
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
    assert abs((r1.win_prob_home + r2.win_prob_home) - 1.0) <= 1e-12
    assert abs(r1.fair_spread_home + r2.fair_spread_home) <= 1e-12


def test_pure_json_subprocess_without_ml_or_pickle_imports() -> None:
    """Fresh subprocess loads & scores v1 and v2 artifacts with ZERO ML/pickle/scipy/numpy imports."""
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.inference import (
    load_pure_json_artifact,
    predict_proba_pure_json,
    verify_artifact_sha256,
)

for model_path in ({str(MODEL_PATH)!r}, {str(MODEL_V2_PATH)!r}):
    art = load_pure_json_artifact(model_path, verify_hash=True)
    assert verify_artifact_sha256(art), f"SHA-256 failed for {{model_path}}"

    f_ab = {{
        "adj_net_diff": 5.4,
        "adj_ortg_diff": 3.1,
        "adj_drtg_diff": -2.3,
        "def_3opp_luck_slow": 0.8,
        "fast_drtg_3opp_delta": -0.6,
        "fast_def_3luck_delta": 0.4,
        "pace_diff": 1.2,
        "last10_net_diff": 4.0,
        "active_par_diff": 2.5,
        "injury_adj_pts": 1.1,
        "roster_par_net_diff": 3.8,
        "lineup_med_diff": 4.2,
        "lineup_upgrade_diff": 0.9,
        "top3_par_diff": 1.7,
        "win_pct_diff": 0.14,
        "rest_diff": 1.0,
        "b2b_diff": -1.0,
        "rest_travel_adj_pts": 2.15,
        "altitude_shock": 0.85,
        "tank_diff": 0.0,
        "early_prior_net_diff": 0.5,
        "is_home": 1.0,
        "min_gp": 18.0,
    }}
    f_ba = {{
        k: (v if k == "min_gp" else (0.0 if k in ("altitude_shock", "is_home") else -v))
        for k, v in f_ab.items()
    }}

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


def test_regseason_v1_and_v2_oot_benchmarks() -> None:
    """Verify frozen v1 beats Elo/NetRtg AND promoted v2 beats v1/Elo/NetRtg on CV, 2026 & 2027."""
    art_v1 = load_pure_json_artifact(MODEL_PATH, verify_hash=True)
    art_v2 = load_pure_json_artifact(MODEL_V2_PATH, verify_hash=True)
    eval_v1 = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    eval_v2 = json.loads(EVAL_V2_PATH.read_text(encoding="utf-8"))

    # 1. Verify stored metrics in regseason_v1.json match regseason_eval_v1.json and beat Elo/NetRtg
    for split in ("val_2025", "holdout_2026", "forward_2027"):
        m_mod = art_v1.metrics[split]
        assert m_mod["log_loss"] < art_v1.metrics["elo_baseline"][f"{split}_log_loss"]
        assert m_mod["brier"] < art_v1.metrics["elo_baseline"][f"{split}_brier"]
        assert m_mod["log_loss"] < art_v1.metrics["net_rtg_baseline"][f"{split}_log_loss"]
        assert abs(m_mod["log_loss"] - eval_v1["splits"][split]["regseason_v1"]["log_loss"]) <= 1e-6

    # 2. Verify promoted regseason_v2.json beats regseason_v1.json, Elo & NetRtg on EVERY split
    for split in ("cv_2021_2025", "val_2025", "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027"):
        m_v2 = art_v2.metrics[split]
        v1_ll = art_v2.metrics["regseason_v1_baseline"][f"{split}_log_loss"]
        elo_ll = art_v2.metrics["elo_baseline"][f"{split}_log_loss"]
        net_ll = art_v2.metrics["net_rtg_baseline"][f"{split}_log_loss"]

        assert m_v2["log_loss"] < v1_ll, f"{split}: v2 ({m_v2['log_loss']}) did not beat v1 ({v1_ll})"
        assert m_v2["log_loss"] < elo_ll, f"{split}: v2 did not beat Elo"
        assert m_v2["log_loss"] < net_ll, f"{split}: v2 did not beat Raw NetRtg"
        assert abs(m_v2["log_loss"] - eval_v2["splits"][split]["regseason_v2"]["log_loss"]) <= 1e-6

    # 3. Independently re-score real 2026 holdout & 2027 unseen OOS games through pure-JSON runtime
    games = pd.read_parquet(GAMES_PATH)
    pbox = pd.read_parquet(PBOX_PATH)

    feat_v1 = build_regseason_pit_features(
        games, pbox, config=PITFeatureConfig.v1_legacy(), player_config=PlayerImpactConfig.v1_legacy()
    )
    for split, season in (("holdout_2026", 2026), ("forward_2027", 2027)):
        sdf = feat_v1[feat_v1["season"] == season].sort_values(["game_date", "game_id"]).reset_index(drop=True)
        n_frozen = int(art_v1.metrics[split].get("n_games", len(sdf)))
        if len(sdf) > n_frozen > 0:
            sdf = sdf.iloc[:n_frozen].reset_index(drop=True)
        y = sdf["home_win"].to_numpy(dtype=np.float64)
        p_mod, _ = score_dataframe_pure_json(art_v1, sdf, art_v1.linear.features)
        mod_met = compute_classification_metrics(y, p_mod)
        assert abs(mod_met["log_loss"] - art_v1.metrics[split]["log_loss"]) <= 1e-5
        assert abs(mod_met["brier"] - art_v1.metrics[split]["brier"]) <= 1e-5

    feat_v2 = build_regseason_pit_features(games, pbox)
    sdf_27 = feat_v2[feat_v2["season"] == 2027].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    n_frozen_v2 = int(art_v2.metrics["forward_2027"].get("n_games", len(sdf_27)))
    if len(sdf_27) > n_frozen_v2 > 0:
        sdf_27 = sdf_27.iloc[:n_frozen_v2].reset_index(drop=True)
    y_27 = sdf_27["home_win"].to_numpy(dtype=np.float64)
    p_v2_27, _ = score_dataframe_pure_json(art_v2, sdf_27, art_v2.linear.features)
    met_v2_27 = compute_classification_metrics(y_27, p_v2_27)
    met_elo_27 = compute_classification_metrics(y_27, sdf_27["elo_prob_home"])
    assert abs(met_v2_27["log_loss"] - art_v2.metrics["forward_2027"]["log_loss"]) <= 1e-5
    assert met_v2_27["log_loss"] < art_v1.metrics["forward_2027"]["log_loss"]
    assert met_v2_27["log_loss"] < met_elo_27["log_loss"]
