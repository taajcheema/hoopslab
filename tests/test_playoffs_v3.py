"""Comprehensive verification tests for HoopsLab NBA Playoffs v3 (`playoffs_v3.json`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import ModelArtifact
from ml.inference import predict_proba_pure_json, verify_artifact_sha256 as verify_inf_sha256
from ml.playoff_model import (
    DEFAULT_PLAYOFFS_V1_ARTIFACT_PATH,
    DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH,
    PLAYOFF_V2_FEATURES,
    verify_artifact_sha256 as verify_po_sha256,
)
from ml.playoff_v3 import (
    DEFAULT_PLAYOFFS_V3_ARTIFACT_PATH,
    DEFAULT_V3_RESULTS_PATH,
    LIVE_NEW_TEAM_FEATURE_KEYS_V3,
    PLAYOFF_V3_FEATURES,
    V3_SIGMA_SERIES,
    classify_series_decision_tier,
    load_playoffs_v3_artifact,
    score_playoffs_v3_features,
    verify_playoffs_v3_zero_leakage,
)


def test_playoffs_v3_schema_sha256_and_prior_artifacts_intact() -> None:
    """Verify playoffs_v3.json conforms to ModelArtifact, verifies SHA-256, and preserves v1/v2."""
    assert DEFAULT_PLAYOFFS_V1_ARTIFACT_PATH.is_file(), "playoffs_v1.json must stay untouched"
    assert DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH.is_file(), "playoffs_v2.json must stay untouched"
    assert DEFAULT_PLAYOFFS_V3_ARTIFACT_PATH.is_file(), "data/models/playoffs_v3.json must exist"

    raw = json.loads(DEFAULT_PLAYOFFS_V3_ARTIFACT_PATH.read_text(encoding="utf-8"))
    art = ModelArtifact.model_validate(raw)

    assert art.schema_version == 1
    assert art.kind == "nba_playoffs_v3"
    assert art.version == "3.0.0"
    assert art.link == "logit"
    assert art.train_seasons == list(range(2015, 2026))
    assert art.holdout_seasons == [2026]
    assert tuple(art.linear.features) == PLAYOFF_V3_FEATURES
    assert art.margin_linear is not None
    assert tuple(art.margin_linear.features) == PLAYOFF_V3_FEATURES
    assert art.linear.intercept == 0.0
    assert art.calibration["home"].intercept == 0.0
    assert art.calibration["neutral"].intercept == 0.0
    assert all(abs(m) <= 1e-12 for m in art.linear.mean)

    assert 0.03 <= float(art.metadata["zigzag_logit_shift"]) <= 0.18
    assert float(art.metadata["sigma_series"]) == V3_SIGMA_SERIES
    assert "series_decision_tiers" in art.metadata
    assert "live_new_team_feature_keys" in art.metadata
    assert verify_inf_sha256(art)
    assert verify_po_sha256(art)

    loaded = load_playoffs_v3_artifact()
    assert loaded is not None and loaded.sha256 == art.sha256


def test_playoffs_v3_pure_json_subprocess_isolation() -> None:
    """Loading & scoring playoffs_v3.json must import ZERO ML/numpy/scipy/pickle libraries."""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "from ml.playoff_v3 import load_playoffs_v3_artifact, score_playoffs_v3_features, classify_series_decision_tier; "
        "from ml.inference import predict_proba_pure_json, verify_artifact_sha256; "
        "art = load_playoffs_v3_artifact(); "
        "assert art is not None and art.kind == 'nba_playoffs_v3' and verify_artifact_sha256(art); "
        "f = {'adj_net_diff': 4.0, 'stint_top7_rapm_diff': 3.5, 'zone_val_collision_diff': 0.0001, 'is_home': 1.0}; "
        "p1, s1, _ = score_playoffs_v3_features(art, f, neutral=False); "
        "p2 = predict_proba_pure_json(art, f, neutral=False); "
        "assert 0.5 < p1 < 1.0 and abs(p1 - p2) <= 1e-12; "
        "tier = classify_series_decision_tier(0.76, 3.5); "
        "assert tier['tier'] == 'elite_lock_90'; "
        "forbidden = ('sklearn', 'pickle', 'scipy', 'numpy', 'pandas', 'lightgbm', 'xgboost'); "
        "loaded_bad = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded_bad, f'Forbidden runtime imports: {loaded_bad}'; "
        "print('PURE_JSON_V3_ISOLATED_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "PURE_JSON_V3_ISOLATED_OK" in proc.stdout


def test_playoffs_v3_exact_neutral_antisymmetry_and_parity() -> None:
    """Verify |P(A,B) + P(B,A) - 1| <= 1e-12 and exact parity across both pure-JSON runtimes."""
    art = load_playoffs_v3_artifact()
    assert art is not None

    f_ab = {
        "adj_net_diff": 4.2,
        "active_par_diff": 3.8,
        "injury_adj_pts": 1.4,
        "last10_net_diff": 2.9,
        "win_pct_diff": 0.11,
        "rest_diff": 1.0,
        "altitude_shock": 0.90,
        "pace_diff": -1.7,
        "def_zreg_luck_diff": 0.85,
        "stint_top7_rapm_diff": 3.6,
        "prior_cont_played_diff": 0.18,
        "is_home": 1.0,
        "top2_par_diff": 2.2,
        "best_par_diff": 1.3,
        "prev_winner_home": 1.0,
        "prior_round_games_g12_diff": -2.0,
        "def_mid_luck_diff": 0.015,
        "three_vol_collision_diff": -0.0009,
        "zone_val_collision_diff": 0.00012,
        "trans_net_pts_rate_diff": 2.8,
        "halfcourt_drtg_3adj_diff": -1.9,
    }
    f_ba = {k: (0.0 if k in ("is_home", "altitude_shock") else -v) for k, v in f_ab.items()}

    p_ab, s_ab, _ = score_playoffs_v3_features(art, f_ab, neutral=True)
    p_ba, s_ba, _ = score_playoffs_v3_features(art, f_ba, neutral=True)
    assert abs((p_ab + p_ba) - 1.0) <= 1e-12
    assert abs(s_ab + s_ba) <= 1e-12

    p_inf_ab = predict_proba_pure_json(art, f_ab, neutral=True)
    p_inf_ba = predict_proba_pure_json(art, f_ba, neutral=True)
    assert abs(p_inf_ab - p_ab) <= 1e-12
    assert abs((p_inf_ab + p_inf_ba) - 1.0) <= 1e-12

    # Home court strictly increases home win probability
    p_home, _, _ = score_playoffs_v3_features(art, f_ab, neutral=False)
    assert p_home > p_ab


def test_playoffs_v3_beats_v2_and_vegas_on_games_and_120_series() -> None:
    """Verify playoffs_v3 beats playoffs_v2 & Vegas on 2019-2025 CV, 2019-2026 pooled & 120 Bo7 series."""
    assert DEFAULT_V3_RESULTS_PATH.is_file(), "hillclimb/v6_playoffs_v3_results.json must exist"
    rep = json.loads(DEFAULT_V3_RESULTS_PATH.read_text(encoding="utf-8"))
    art = load_playoffs_v3_artifact()
    assert art is not None

    # 1. Single-game 2019-2025 OOT CV (n=612)
    cv = rep["locked_single_game_eval"]["cv_oot_2019_2025"]
    assert cv["playoffs_v3"]["n_games"] == 612
    assert cv["playoffs_v3"]["log_loss"] < cv["playoffs_v2"]["log_loss"]
    assert cv["playoffs_v3"]["log_loss"] < cv["baseline_vegas_oot"]["log_loss"]
    assert cv["playoffs_v3"]["log_loss"] < cv["baseline_regseason_net"]["log_loss"]
    assert cv["playoffs_v3"]["log_loss"] < cv["baseline_elo"]["log_loss"]

    # 2. Single-game 2019-2026 Pooled OOT (n=703)
    pooled = rep["locked_single_game_eval"]["pooled_oot_2019_2026"]
    assert pooled["playoffs_v3"]["n_games"] == 703
    assert pooled["playoffs_v3"]["log_loss"] < pooled["playoffs_v2"]["log_loss"]
    assert pooled["playoffs_v3"]["log_loss"] < pooled["baseline_vegas_oot"]["log_loss"]
    assert pooled["playoffs_v3"]["log_loss"] < pooled["baseline_regseason_net"]["log_loss"]
    assert pooled["playoffs_v3"]["log_loss"] < pooled["baseline_elo"]["log_loss"]
    assert pooled["playoffs_v3"]["log_loss"] < pooled["baseline_seed_winpct"]["log_loss"]

    # Artifact metrics parity with results report
    assert abs(art.metrics["cv_2019_2025"]["log_loss"] - cv["playoffs_v3"]["log_loss"]) <= 1e-6
    assert abs(art.metrics["pooled_2019_2026"]["log_loss"] - pooled["playoffs_v3"]["log_loss"]) <= 1e-6

    # 3. Best-of-7 120 historical series (2019-2026)
    s120 = rep["best_of_7_series_backtest"]["pooled_2019_2026_120_series"]
    v3_s, v2_s, vg_s = s120["v3_dp_zigzag_corr"], s120["v2_dp_zigzag_corr"], s120["vegas_g1_implied"]
    assert v3_s["n_series"] == 120
    assert v3_s["winner_log_loss"] < v2_s["winner_log_loss"]
    assert v3_s["winner_log_loss"] < vg_s["winner_log_loss"]
    assert v3_s["winner_accuracy_pct"] > v2_s["winner_accuracy_pct"]
    assert v3_s["winner_accuracy_pct"] > vg_s["winner_accuracy_pct"]
    assert v3_s["length_nll"] < v2_s["length_nll"]

    # 4. OOT High-Conviction 80%+ & 85%+ Series Decision Tiers on 120 historical series
    t120 = rep["series_decision_tiers_eval"]["pooled_2019_2026_120_series"]
    assert t120["high_conviction_80"]["accuracy_pct"] >= 80.0
    assert t120["high_conviction_80"]["coverage_pct"] >= 60.0
    assert t120["elite_lock_90"]["accuracy_pct"] >= 85.0
    assert t120["elite_lock_90"]["coverage_pct"] >= 50.0


def test_series_decision_tier_classifier_and_live_feature_keys() -> None:
    """Verify tier classifier respects Stint-RAPM agreement and all new live feature keys are listed."""
    # Strong prob + agreeing stint RAPM -> elite_lock_90
    assert classify_series_decision_tier(0.78, +3.2)["tier"] == "elite_lock_90"
    assert classify_series_decision_tier(0.22, -2.5)["tier"] == "elite_lock_90"
    # Strong prob + DISAGREEING stint RAPM -> downgraded to standard
    assert classify_series_decision_tier(0.78, -1.5)["tier"] == "standard"
    assert classify_series_decision_tier(0.67, +1.2)["tier"] == "high_conviction_80"
    assert classify_series_decision_tier(0.71, +1.2)["tier"] == "lock_85"
    assert classify_series_decision_tier(0.58, +4.0)["tier"] == "standard"

    # Every new feature beyond v2 must be explicitly documented for zero-skew live serving
    v2_set = set(PLAYOFF_V2_FEATURES)
    new_feats = {f for f in PLAYOFF_V3_FEATURES if f not in v2_set}
    documented = {
        f for spec in LIVE_NEW_TEAM_FEATURE_KEYS_V3.values() for f in spec["produces_matchup_features"]
    }
    assert new_feats == documented


def test_playoffs_v3_strict_zero_leakage() -> None:
    """Verify live PIT mutation test produces exact 0.0 drift on all 21 features <= cutoff."""
    chk = verify_playoffs_v3_zero_leakage(season=2025)
    assert chk["passed"] is True
    assert chk["max_abs_diff_le_cut"] <= 1e-12
    assert chk["future_mutation_effect"] > 0.5
