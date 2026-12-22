"""Comprehensive verification tests for HoopsLab v10e Playoffs v5."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import ModelArtifact
from ml.inference import predict_proba_pure_json, verify_artifact_sha256 as verify_inf_sha256
from ml.playoff_model import (
    DEFAULT_PLAYOFFS_V1_ARTIFACT_PATH,
    DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH,
    verify_artifact_sha256 as verify_po_sha256,
)
from ml.playoff_v3 import DEFAULT_PLAYOFFS_V3_ARTIFACT_PATH
from ml.playoff_v4 import DEFAULT_PLAYOFFS_V4_ARTIFACT_PATH, PLAYOFF_V4_FEATURES
from ml.playoff_v5 import (
    DEFAULT_PLAYOFFS_V5_ARTIFACT_PATH,
    DEFAULT_V10E_RESULTS_PATH,
    LIVE_NEW_TEAM_FEATURE_KEYS_V5,
    PLAYOFF_V5_FEATURES,
    V5_SIGMA_SERIES,
    _NEUTRAL_ZERO_FEATURES_V5,
    classify_series_decision_tier_v5,
    load_playoffs_v5_artifact,
    score_playoffs_v5_features,
    verify_playoffs_v5_zero_leakage,
)


def test_playoffs_v5_schema_sha256_and_prior_artifacts_intact() -> None:
    """Verify playoffs_v5.json conforms to ModelArtifact, verifies SHA-256 & leaves v1..v4 intact."""
    for prior in (
        DEFAULT_PLAYOFFS_V1_ARTIFACT_PATH,
        DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH,
        DEFAULT_PLAYOFFS_V3_ARTIFACT_PATH,
        DEFAULT_PLAYOFFS_V4_ARTIFACT_PATH,
    ):
        assert prior.is_file(), f"Prior artifact {prior.name} must remain untouched"

    assert DEFAULT_PLAYOFFS_V5_ARTIFACT_PATH.is_file(), "data/models/playoffs_v5.json must exist when promoted"
    raw = json.loads(DEFAULT_PLAYOFFS_V5_ARTIFACT_PATH.read_text(encoding="utf-8"))
    art = ModelArtifact.model_validate(raw)

    assert art.schema_version == 1
    assert art.kind == "nba_playoffs_v3"
    assert art.version == "5.0.0"
    assert art.metadata["model_family"] == "nba_playoffs_v5"
    assert art.link == "logit"
    assert art.train_seasons == list(range(2015, 2026))
    assert art.holdout_seasons == [2026]
    assert tuple(art.linear.features) == PLAYOFF_V5_FEATURES
    assert len(art.linear.features) == 28
    assert art.margin_linear is not None
    assert tuple(art.margin_linear.features) == PLAYOFF_V5_FEATURES
    assert art.linear.intercept == 0.0
    assert art.margin_linear.intercept == 0.0
    assert art.calibration["home"].intercept == 0.0
    assert art.calibration["neutral"].intercept == 0.0
    assert all(abs(m) <= 1e-12 for m in art.linear.mean)
    assert all(abs(m) <= 1e-12 for m in art.margin_linear.mean)
    assert float(art.metadata["sigma_series"]) == V5_SIGMA_SERIES

    assert verify_inf_sha256(art)
    assert verify_po_sha256(art)
    tampered = art.model_copy(deep=True)
    tampered.linear.coef[0] += 1e-5
    assert not verify_inf_sha256(tampered)

    loaded = load_playoffs_v5_artifact()
    assert loaded is not None and loaded.sha256 == art.sha256

    # Physical sign checks on all 4 upgraded/added v5 features & preserved v4 additions
    w_map = dict(zip(art.linear.features, art.linear.coef))
    assert w_map["churn_adj_net_diff"] > 0.0
    assert w_map["trade_x_darko_gap_diff"] > 0.0
    assert w_map["qsq_trans_net_diff"] > 0.0
    assert w_map["series_prev_qsq_3p_luck_fb_diff"] < 0.0, "In-series qSQ 3P luck must revert negatively"
    assert w_map["ms_top7_orapm_diff"] > 0.0
    assert w_map["orb_collision_diff"] > 0.0
    assert w_map["ftf_collision_diff"] > 0.0
    assert w_map["adj_xnet_diff"] > 0.0

    # Every new v5 feature beyond v4 is explicitly documented in LIVE_NEW_TEAM_FEATURE_KEYS_V5
    new_v5_feats = {f for f in PLAYOFF_V5_FEATURES if f not in set(PLAYOFF_V4_FEATURES)}
    documented = {f for spec in LIVE_NEW_TEAM_FEATURE_KEYS_V5.values() for f in spec["produces_matchup_features"]}
    assert new_v5_feats.issubset(documented)


def test_playoffs_v5_pure_json_subprocess_isolation() -> None:
    """Loading & scoring playoffs_v5.json must import ZERO ML/numpy/scipy/pandas/pickle libraries."""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "from ml.playoff_v5 import load_playoffs_v5_artifact, score_playoffs_v5_features, classify_series_decision_tier_v5; "
        "from ml.inference import predict_proba_pure_json, verify_artifact_sha256; "
        "art = load_playoffs_v5_artifact(); "
        "assert art is not None and art.version == '5.0.0' and verify_artifact_sha256(art); "
        "f = {'churn_adj_net_diff': 4.5, 'trade_x_darko_gap_diff': 1.8, 'qsq_trans_net_diff': 0.05, "
        "'series_prev_qsq_3p_luck_fb_diff': -7.5, 'ms_top7_orapm_diff': 2.5, 'is_home': 1.0}; "
        "p1, s1, _ = score_playoffs_v5_features(art, f, neutral=False); "
        "p2 = predict_proba_pure_json(art, f, neutral=False); "
        "assert 0.5 < p1 < 1.0 and abs(p1 - p2) <= 1e-12; "
        "assert classify_series_decision_tier_v5(0.77, 3.2)['tier'] == 'elite_lock_90'; "
        "forbidden = ('sklearn', 'pickle', 'scipy', 'numpy', 'pandas', 'lightgbm', 'xgboost', 'pyarrow'); "
        "loaded_bad = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded_bad, f'Forbidden runtime imports: {loaded_bad}'; "
        "print('PURE_JSON_V5_ISOLATED_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "PURE_JSON_V5_ISOLATED_OK" in proc.stdout


def test_playoffs_v5_exact_neutral_antisymmetry_and_parity() -> None:
    """Verify |P(A,B) + P(B,A) - 1| <= 1e-12, margin antisymmetry, and parity across pure-JSON scorers."""
    art = load_playoffs_v5_artifact()
    assert art is not None

    rng = np.random.default_rng(202605)
    zset = set(_NEUTRAL_ZERO_FEATURES_V5)
    for _ in range(50):
        f_ab = {f: (float(rng.uniform(-1.0, 1.0)) if f in zset else float(rng.normal(0.0, 2.0))) for f in PLAYOFF_V5_FEATURES}
        f_ba = {f: (0.0 if f in zset else -v) for f, v in f_ab.items()}
        f_ab_z = {f: (0.0 if f in zset else v) for f, v in f_ab.items()}

        p_ab, s_ab, _ = score_playoffs_v5_features(art, f_ab, neutral=True)
        p_ba, s_ba, _ = score_playoffs_v5_features(art, f_ba, neutral=True)
        assert abs((p_ab + p_ba) - 1.0) <= 1e-12
        assert abs(s_ab + s_ba) <= 1e-12

        pi_ab = predict_proba_pure_json(art, f_ab_z, neutral=True)
        pi_ba = predict_proba_pure_json(art, f_ba, neutral=True)
        assert abs(pi_ab - p_ab) <= 1e-12
        assert abs((pi_ab + pi_ba) - 1.0) <= 1e-12

    f_home = {f: 0.0 for f in PLAYOFF_V5_FEATURES}
    f_home.update({"churn_adj_net_diff": 3.0, "is_home": 1.0})
    p_h, s_h, _ = score_playoffs_v5_features(art, f_home, neutral=False)
    p_n, s_n, _ = score_playoffs_v5_features(art, f_home, neutral=True)
    assert p_h > p_n and s_h > s_n


def test_playoffs_v5_promotion_gate_beats_v4_and_vegas() -> None:
    """Verify playoffs_v5 strictly beats playoffs_v4 & Vegas on CV, Pooled LL, MAE/RMSE & 120 Bo7 series."""
    assert DEFAULT_V10E_RESULTS_PATH.is_file(), "hillclimb/v10e_playoffs_v5_results.json must exist"
    rep = json.loads(DEFAULT_V10E_RESULTS_PATH.read_text(encoding="utf-8"))
    art = load_playoffs_v5_artifact()
    assert art is not None
    assert rep["promoted"] is True
    assert all(rep["promotion_gate"].values())

    # 1. Single-game 2019-2025 OOT CV (n=612)
    cv = rep["locked_single_game_eval"]["cv_oot_2019_2025"]
    assert cv["playoffs_v5"]["n_games"] == 612
    assert abs(cv["playoffs_v4"]["log_loss"] - 0.619501) <= 1e-5
    assert cv["playoffs_v5"]["log_loss"] < cv["playoffs_v4"]["log_loss"]
    assert cv["playoffs_v5"]["log_loss"] < cv["baseline_vegas_oot"]["log_loss"]
    assert cv["playoffs_v5"]["games_correct"] > cv["playoffs_v4"]["games_correct"]
    assert cv["playoffs_v5"]["margin_mae"] < cv["playoffs_v4"]["margin_mae"]
    assert cv["playoffs_v5"]["margin_rmse"] < cv["playoffs_v4"]["margin_rmse"]

    # 2. Single-game 2019-2026 Pooled OOT (n=703)
    pl = rep["locked_single_game_eval"]["pooled_oot_2019_2026"]
    assert pl["playoffs_v5"]["n_games"] == 703
    assert abs(pl["playoffs_v4"]["log_loss"] - 0.626721) <= 1e-5
    assert pl["playoffs_v5"]["log_loss"] < pl["playoffs_v4"]["log_loss"]
    assert pl["playoffs_v5"]["log_loss"] < pl["baseline_vegas_oot"]["log_loss"]
    assert pl["playoffs_v5"]["games_correct"] > pl["playoffs_v4"]["games_correct"]
    assert pl["playoffs_v5"]["margin_mae"] < pl["playoffs_v4"]["margin_mae"]
    assert pl["playoffs_v5"]["margin_rmse"] < pl["playoffs_v4"]["margin_rmse"]

    # Artifact metrics parity with results JSON
    assert abs(art.metrics["cv_2019_2025"]["log_loss"] - cv["playoffs_v5"]["log_loss"]) <= 1e-6
    assert abs(art.metrics["pooled_2019_2026"]["log_loss"] - pl["playoffs_v5"]["log_loss"]) <= 1e-6

    # 3. Best-of-7 105 CV & 120 Pooled historical series (2019-2026)
    s105 = rep["best_of_7_series_backtest"]["oot_2019_2025_105_series"]
    assert s105["v5_dp_zigzag_corr"]["winner_log_loss"] < s105["v4_dp_zigzag_corr"]["winner_log_loss"]
    assert s105["v5_dp_zigzag_corr"]["winner_brier"] < s105["v4_dp_zigzag_corr"]["winner_brier"]

    s120 = rep["best_of_7_series_backtest"]["pooled_2019_2026_120_series"]
    v5_s, v4_s, vg_s = s120["v5_dp_zigzag_corr"], s120["v4_dp_zigzag_corr"], s120["vegas_g1_implied"]
    assert v5_s["n_series"] == 120
    assert v5_s["winner_log_loss"] < v4_s["winner_log_loss"]
    assert v5_s["winner_log_loss"] < vg_s["winner_log_loss"]
    assert v5_s["winner_brier"] < v4_s["winner_brier"]
    assert v5_s["series_correct"] >= v4_s["series_correct"]
    assert v5_s["series_correct"] > vg_s["series_correct"]

    # 4. Confirm strictly 2019-2025 CV solo adds, 2^4 power-set & bounded HP grid are recorded
    abl = rep["cv_2019_2025_ablations"]
    assert abl["cv_seasons"] == [2019, 2020, 2021, 2022, 2023, 2024, 2025]
    assert len(abl["powerset_2_4_sign_consistent"]) == 16
    assert abl["bounded_hp_grid_total_configs"] == 84


def test_playoffs_v5_strict_zero_leakage() -> None:
    """Verify PIT mutation test produces exact 0.0 drift on all 28 Playoffs v5 features <= cutoff."""
    chk = verify_playoffs_v5_zero_leakage(season=2025)
    assert chk["passed"] is True
    assert chk["n_features_checked"] == 28
    assert chk["max_abs_diff_le_cut"] <= 1e-12
    assert chk["future_mutation_effect"] > 0.5
    for fname, val in chk["new_v5_features_le_cut_max_diff"].items():
        assert val <= 1e-12, f"Leakage detected on new v5 feature {fname}: {val}"
