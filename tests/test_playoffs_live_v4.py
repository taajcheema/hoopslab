"""Comprehensive verification tests for HoopsLab v7d: Playoffs v4 & Live 48m v4."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import ModelArtifact
from hillclimb.hc_live_48m_v4 import (
    DEFAULT_V3_ARTIFACT_PATH,
    score_live_v4_pure_json,
    verify_live_v4_pure_json_invariants,
)
from ml.inference import predict_proba_pure_json, verify_artifact_sha256 as verify_inf_sha256
from ml.live_48m import verify_live_sha256
from ml.playoff_model import (
    DEFAULT_PLAYOFFS_V1_ARTIFACT_PATH,
    DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH,
    verify_artifact_sha256 as verify_po_sha256,
)
from ml.playoff_v3 import DEFAULT_PLAYOFFS_V3_ARTIFACT_PATH, PLAYOFF_V3_FEATURES
from ml.playoff_v4 import (
    DEFAULT_PLAYOFFS_V4_ARTIFACT_PATH,
    DEFAULT_V7D_RESULTS_PATH,
    LIVE_NEW_TEAM_FEATURE_KEYS_V4,
    PLAYOFF_V4_FEATURES,
    V4_SIGMA_SERIES,
    classify_series_decision_tier_v4,
    load_playoffs_v4_artifact,
    score_playoffs_v4_features,
    verify_playoffs_v4_zero_leakage,
)


def test_playoffs_v4_schema_sha256_and_prior_artifacts_intact() -> None:
    """Verify playoffs_v4.json conforms to ModelArtifact, verifies SHA-256, and leaves v1/v2/v3 intact."""
    assert DEFAULT_PLAYOFFS_V1_ARTIFACT_PATH.is_file(), "playoffs_v1.json must stay untouched"
    assert DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH.is_file(), "playoffs_v2.json must stay untouched"
    assert DEFAULT_PLAYOFFS_V3_ARTIFACT_PATH.is_file(), "playoffs_v3.json must stay untouched"
    assert DEFAULT_PLAYOFFS_V4_ARTIFACT_PATH.is_file(), "data/models/playoffs_v4.json must exist"

    raw = json.loads(DEFAULT_PLAYOFFS_V4_ARTIFACT_PATH.read_text(encoding="utf-8"))
    art = ModelArtifact.model_validate(raw)

    assert art.schema_version == 1
    assert art.kind == "nba_playoffs_v3"
    assert art.version == "4.0.0"
    assert art.metadata["model_family"] == "nba_playoffs_v4"
    assert art.link == "logit"
    assert art.train_seasons == list(range(2015, 2026))
    assert art.holdout_seasons == [2026]
    assert tuple(art.linear.features) == PLAYOFF_V4_FEATURES
    assert len(art.linear.features) == 26
    assert art.margin_linear is not None
    assert tuple(art.margin_linear.features) == PLAYOFF_V4_FEATURES
    assert art.linear.intercept == 0.0
    assert art.margin_linear.intercept == 0.0
    assert art.calibration["home"].intercept == 0.0
    assert art.calibration["neutral"].intercept == 0.0
    assert all(abs(m) <= 1e-12 for m in art.linear.mean)
    assert all(abs(m) <= 1e-12 for m in art.margin_linear.mean)

    assert float(art.metadata["sigma_series"]) == V4_SIGMA_SERIES
    assert verify_inf_sha256(art)
    assert verify_po_sha256(art)

    loaded = load_playoffs_v4_artifact()
    assert loaded is not None and loaded.sha256 == art.sha256

    # Physical sign checks on all 5 promoted v4 additions
    w_map = dict(zip(art.linear.features, art.linear.coef))
    assert w_map["series_prev_3p_lg_luck_diff"] < 0.0, "In-series 3P luck must revert negatively"
    assert w_map["ms_top7_orapm_diff"] > 0.0
    assert w_map["orb_collision_diff"] > 0.0
    assert w_map["ftf_collision_diff"] > 0.0
    assert w_map["adj_xnet_diff"] > 0.0


def test_playoffs_v4_pure_json_subprocess_isolation() -> None:
    """Loading & scoring playoffs_v4.json must import ZERO ML/numpy/scipy/pickle libraries."""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "from ml.playoff_v4 import load_playoffs_v4_artifact, score_playoffs_v4_features, classify_series_decision_tier_v4; "
        "from ml.inference import predict_proba_pure_json, verify_artifact_sha256; "
        "art = load_playoffs_v4_artifact(); "
        "assert art is not None and art.version == '4.0.0' and verify_artifact_sha256(art); "
        "f = {'adj_net_diff': 4.0, 'ms_top7_orapm_diff': 2.5, 'series_prev_3p_lg_luck_diff': -8.0, "
        "'orb_collision_diff': 0.002, 'ftf_collision_diff': 0.001, 'adj_xnet_diff': 3.2, 'is_home': 1.0}; "
        "p1, s1, _ = score_playoffs_v4_features(art, f, neutral=False); "
        "p2 = predict_proba_pure_json(art, f, neutral=False); "
        "assert 0.5 < p1 < 1.0 and abs(p1 - p2) <= 1e-12; "
        "assert classify_series_decision_tier_v4(0.77, 3.2)['tier'] == 'elite_lock_90'; "
        "forbidden = ('sklearn', 'pickle', 'scipy', 'numpy', 'pandas', 'lightgbm', 'xgboost'); "
        "loaded_bad = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded_bad, f'Forbidden runtime imports: {loaded_bad}'; "
        "print('PURE_JSON_V4_ISOLATED_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "PURE_JSON_V4_ISOLATED_OK" in proc.stdout


def test_playoffs_v4_exact_neutral_antisymmetry_and_parity() -> None:
    """Verify |P(A,B) + P(B,A) - 1| <= 1e-12, margin antisymmetry, and parity across pure-JSON scorers."""
    art = load_playoffs_v4_artifact()
    assert art is not None

    f_ab = {
        "adj_net_diff": 4.2, "active_par_diff": 3.8, "injury_adj_pts": 1.4, "last10_net_diff": 2.9,
        "win_pct_diff": 0.11, "rest_diff": 1.0, "altitude_shock": 0.90, "pace_diff": -1.7,
        "def_zreg_luck_diff": 0.85, "stint_top7_rapm_diff": 3.6, "prior_cont_played_diff": 0.18,
        "orb_collision_diff": 0.0018, "ftf_collision_diff": 0.0012, "adj_xnet_diff": 3.9,
        "is_home": 1.0, "top2_par_diff": 2.2, "best_par_diff": 1.3, "prev_winner_home": 1.0,
        "prior_round_games_g12_diff": -2.0, "def_mid_luck_diff": 0.015, "three_vol_collision_diff": -0.0009,
        "zone_val_collision_diff": 0.00012, "trans_net_pts_rate_diff": 2.8, "halfcourt_drtg_3adj_diff": -1.9,
        "series_prev_3p_lg_luck_diff": -9.5, "ms_top7_orapm_diff": 2.7,
    }
    f_ba = {k: (0.0 if k in ("is_home", "altitude_shock") else -v) for k, v in f_ab.items()}

    p_ab, s_ab, _ = score_playoffs_v4_features(art, f_ab, neutral=True)
    p_ba, s_ba, _ = score_playoffs_v4_features(art, f_ba, neutral=True)
    assert abs((p_ab + p_ba) - 1.0) <= 1e-12
    assert abs(s_ab + s_ba) <= 1e-12

    p_inf_ab = predict_proba_pure_json(art, f_ab, neutral=True)
    p_inf_ba = predict_proba_pure_json(art, f_ba, neutral=True)
    assert abs(p_inf_ab - p_ab) <= 1e-12
    assert abs((p_inf_ab + p_inf_ba) - 1.0) <= 1e-12

    p_home, s_home, _ = score_playoffs_v4_features(art, f_ab, neutral=False)
    assert p_home > p_ab and s_home > s_ab


def test_playoffs_v4_beats_v3_and_vegas_on_games_margin_and_120_series() -> None:
    """Verify playoffs_v4 strictly beats playoffs_v3 & Vegas on CV, Pooled LL, Margin MAE/RMSE & 120 Bo7 series."""
    assert DEFAULT_V7D_RESULTS_PATH.is_file(), "hillclimb/v7d_playoffs_live_results.json must exist"
    full_rep = json.loads(DEFAULT_V7D_RESULTS_PATH.read_text(encoding="utf-8"))
    rep = full_rep["playoffs_v4"]
    art = load_playoffs_v4_artifact()
    assert art is not None
    assert rep["promoted"] is True

    # 1. Single-game 2019-2025 OOT CV (n=612)
    cv = rep["locked_single_game_eval"]["cv_oot_2019_2025"]
    assert cv["playoffs_v4"]["n_games"] == 612
    assert cv["playoffs_v4"]["log_loss"] < cv["playoffs_v3"]["log_loss"]
    assert cv["playoffs_v4"]["log_loss"] < cv["baseline_vegas_oot"]["log_loss"]
    assert cv["playoffs_v4"]["margin_mae"] < cv["playoffs_v3"]["margin_mae"]
    assert cv["playoffs_v4"]["margin_rmse"] < cv["playoffs_v3"]["margin_rmse"]

    # 2. Single-game 2019-2026 Pooled OOT (n=703)
    pl = rep["locked_single_game_eval"]["pooled_oot_2019_2026"]
    assert pl["playoffs_v4"]["n_games"] == 703
    assert pl["playoffs_v4"]["log_loss"] < pl["playoffs_v3"]["log_loss"]
    assert pl["playoffs_v4"]["log_loss"] < pl["baseline_vegas_oot"]["log_loss"]
    assert pl["playoffs_v4"]["accuracy_pct"] > pl["playoffs_v3"]["accuracy_pct"]
    assert pl["playoffs_v4"]["margin_mae"] < pl["playoffs_v3"]["margin_mae"]
    assert pl["playoffs_v4"]["margin_mae"] < pl["baseline_vegas_oot"]["margin_mae"]
    assert pl["playoffs_v4"]["margin_rmse"] < pl["playoffs_v3"]["margin_rmse"]
    assert pl["playoffs_v4"]["margin_rmse"] < pl["baseline_vegas_oot"]["margin_rmse"]

    # Artifact metrics parity with results report
    assert abs(art.metrics["cv_2019_2025"]["log_loss"] - cv["playoffs_v4"]["log_loss"]) <= 1e-6
    assert abs(art.metrics["pooled_2019_2026"]["log_loss"] - pl["playoffs_v4"]["log_loss"]) <= 1e-6

    # 3. Best-of-7 120 historical series (2019-2026)
    s120 = rep["best_of_7_series_backtest"]["pooled_2019_2026_120_series"]
    v4_s, v3_s, vg_s = s120["v4_dp_zigzag_corr"], s120["v3_dp_zigzag_corr"], s120["vegas_g1_implied"]
    assert v4_s["n_series"] == 120
    assert v4_s["winner_log_loss"] < v3_s["winner_log_loss"]
    assert v4_s["winner_log_loss"] < vg_s["winner_log_loss"]
    assert v4_s["winner_brier"] < v3_s["winner_brier"]
    assert v4_s["winner_accuracy_pct"] > v3_s["winner_accuracy_pct"]
    assert v4_s["winner_accuracy_pct"] > vg_s["winner_accuracy_pct"]

    # 4. Every new v4 feature beyond v3 is explicitly documented in LIVE_NEW_TEAM_FEATURE_KEYS_V4
    v3_set = set(PLAYOFF_V3_FEATURES)
    new_v4_feats = {f for f in PLAYOFF_V4_FEATURES if f not in v3_set}
    documented = {f for spec in LIVE_NEW_TEAM_FEATURE_KEYS_V4.values() for f in spec["produces_matchup_features"]}
    assert new_v4_feats.issubset(documented)


def test_playoffs_v4_strict_zero_leakage() -> None:
    """Verify PIT mutation test produces exact 0.0 drift on all 26 Playoffs v4 features <= cutoff."""
    chk = verify_playoffs_v4_zero_leakage(season=2025)
    assert chk["passed"] is True
    assert chk["max_abs_diff_le_cut"] <= 1e-12
    assert chk["future_mutation_effect"] > 0.5


def test_live_48m_v4_pure_json_invariants_and_subprocess_isolation() -> None:
    """Verify pure-stdlib Live 48m v4 scoring isolation, <=1e-12 antisymmetry & boundary physics."""
    rep = json.loads(DEFAULT_V7D_RESULTS_PATH.read_text(encoding="utf-8"))["live_48m_v4"]
    params = rep["locked_oot_evaluation"]["v4_locked_C1"]["params_prod_2019_2025"]
    inv = verify_live_v4_pure_json_invariants(params)
    assert inv["passed"] is True
    assert inv["max_antisymmetry_err"] <= 1e-12
    assert inv["pretip_brownian_err"] <= 1e-12
    assert inv["t0_win_loss_ok"] is True
    assert inv["monotonic_score_ok"] is True

    # Direct check on OT symmetry & pre-tip match
    p_a, m_a = score_live_v4_pure_json(
        {"period": 5, "secs_in_period": 120.0, "score_diff_home": 3.0, "pregame_spread_home": -2.5,
         "pace_sum": 202.0, "season_type": 2, "oncourt_rapm_vs_exp_diff": 4.0, "pre_3par_rel_pit": 0.07},
        params,
    )
    p_b, m_b = score_live_v4_pure_json(
        {"period": 5, "secs_in_period": 120.0, "score_diff_home": -3.0, "pregame_spread_home": 2.5,
         "pace_sum": 202.0, "season_type": 2, "oncourt_rapm_vs_exp_diff": -4.0, "pre_3par_rel_pit": 0.07},
        params,
    )
    assert abs((p_a + p_b) - 1.0) <= 1e-12
    assert abs(m_a + m_b) <= 1e-12

    # Clean subprocess pure-stdlib isolation check
    code = (
        "import json, sys; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "from hillclimb.hc_live_48m_v4 import DEFAULT_V7D_RESULTS_PATH, verify_live_v4_pure_json_invariants; "
        "params = json.loads(DEFAULT_V7D_RESULTS_PATH.read_text())['live_48m_v4']['locked_oot_evaluation']['v4_locked_C1']['params_prod_2019_2025']; "
        "assert verify_live_v4_pure_json_invariants(params)['passed'] is True; "
        "forbidden = ('sklearn', 'pickle', 'scipy', 'numpy', 'pandas', 'lightgbm', 'xgboost'); "
        "loaded_bad = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded_bad, f'Forbidden runtime imports: {loaded_bad}'; "
        "print('LIVE_V4_PURE_JSON_ISOLATED_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "LIVE_V4_PURE_JSON_ISOLATED_OK" in proc.stdout


def test_live_48m_v4_honest_promotion_gate_and_v3_champion_intact() -> None:
    """Verify honest 3-split Live 48m gate held live_48m_v3.json without 2026 peeking & v3 SHA-256 is intact."""
    assert DEFAULT_V3_ARTIFACT_PATH.is_file(), "data/models/live_48m_v3.json champion must remain intact"
    assert not (REPO_ROOT / "data" / "models" / "live_48m_v4.json").exists(), "live_48m_v4.json must NOT be promoted when 2026 HO fails"

    v3_art = ModelArtifact.model_validate(json.loads(DEFAULT_V3_ARTIFACT_PATH.read_text(encoding="utf-8")))
    assert v3_art.kind == "nba_live_48m_v3"
    assert verify_inf_sha256(v3_art)
    assert verify_live_sha256(v3_art)

    rep = json.loads(DEFAULT_V7D_RESULTS_PATH.read_text(encoding="utf-8"))["live_48m_v4"]
    assert rep["promoted"] is False
    assert rep["active_champion_artifact"] == "data/models/live_48m_v3.json"
    gate = rep["promotion_gate"]
    assert gate["beats_v3_val_2025_std5"] is True
    assert gate["beats_v3_oos_2027_std5"] is True
    assert gate["beats_v3_holdout_2026_std5"] is False

    # Confirm all 4 hypothesis families (a/b/c/d) were rigorously evaluated on 2022-2025 CV
    abl = rep["cv_2022_2025_ablations"]
    for req_key in ("a_bonus_bon4_qrem", "b_star_ft_par_tau", "c_oncourt_rapm_inplay", "d_sig_3par_rel_pit_st", "v4_locked_C1_combined"):
        assert req_key in abl
