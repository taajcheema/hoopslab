"""Comprehensive verification tests for HoopsLab v9 Track 3: Student-t Live 48m & Q1-Q3 Regression Alert Engine."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import ModelArtifact
from hillclimb.hc_live_48m_v4_student_t import (
    DEFAULT_LIVE_REGRESSION_ALERT_SPEC,
    DEFAULT_V3_ARTIFACT_PATH,
    DEFAULT_V9_RESULTS_PATH,
    EVEN_DF_GRID,
    evaluate_live_regression_alert,
    score_live_v4_student_t_pure_json,
    student_t_cdf_even,
    student_t_std_cdf_even,
    verify_live_regression_alert_invariants,
    verify_live_v4_student_t_invariants,
)
from ml.inference import verify_artifact_sha256 as verify_inf_sha256
from ml.live_48m import verify_live_sha256


def test_student_t_even_cdf_exact_parity_and_odd_symmetry() -> None:
    """Verify pure-stdlib even-df Student-t CDF matches scipy.special.stdtr <= 1e-12 with exact 0.0 odd symmetry."""
    from scipy.special import stdtr

    for df in EVEN_DF_GRID:
        for z in (-15.0, -6.0, -3.5, -1.25, -0.4, 0.0, 0.4, 1.25, 3.5, 6.0, 15.0):
            c_pos = student_t_cdf_even(z, df)
            c_neg = student_t_cdf_even(-z, df)
            assert abs(c_pos - float(stdtr(df, z))) <= 1e-12
            assert abs((c_pos + c_neg) - 1.0) <= 1e-12

            cs_pos = student_t_std_cdf_even(z, df)
            cs_neg = student_t_std_cdf_even(-z, df)
            assert abs((cs_pos + cs_neg) - 1.0) <= 1e-12
            assert 0.0 <= cs_pos <= 1.0

    with pytest.raises(ValueError):
        student_t_cdf_even(1.0, 7)
    with pytest.raises(ValueError):
        student_t_std_cdf_even(1.0, 2)


def test_pure_json_subprocess_isolation_zero_ml_deps() -> None:
    """Loading & scoring Student-t PowOU and Live Regression Alerts must import ZERO ML/numpy/scipy/pickle."""
    code = "\n".join([
        "import json, sys",
        f"sys.path.insert(0, {str(REPO_ROOT)!r})",
        "from hillclimb.hc_live_48m_v4_student_t import ("
        "DEFAULT_V9_RESULTS_PATH, verify_live_v4_student_t_invariants, "
        "verify_live_regression_alert_invariants, student_t_cdf_even)",
        "rep = json.loads(DEFAULT_V9_RESULTS_PATH.read_text())",
        "for k in ('cv_winner_gauss_bounded_3psqt_pc', 'cv_winner_student_t30_bounded'):",
        "    assert verify_live_v4_student_t_invariants(rep['locked_oot_evaluation'][k]['params_prod_2019_2025'])['passed'] is True",
        "assert verify_live_regression_alert_invariants(rep['live_regression_alert_spec'])['passed'] is True",
        "assert abs(student_t_cdf_even(0.0, 10) - 0.5) <= 1e-12",
        "forbidden = ('sklearn', 'pickle', 'scipy', 'numpy', 'pandas', 'lightgbm', 'xgboost')",
        "loaded_bad = [m for m in forbidden if m in sys.modules]",
        "assert not loaded_bad, f'Forbidden runtime imports: {loaded_bad}'",
        "print('V9_LIVE_STUDENT_T_PURE_JSON_OK')",
    ])
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "V9_LIVE_STUDENT_T_PURE_JSON_OK" in proc.stdout


@pytest.mark.parametrize(
    "link_mode,df_t",
    [("gauss", None), ("const_t", 10), ("started_t", 30), ("elap_mix_t", 16), ("tau_mix_t", 12)],
)
def test_student_t_powou_antisymmetry_pretip_and_boundaries(link_mode: str, df_t: int | None) -> None:
    """Verify exact <=1e-12 antisymmetry, pre-tip Brownian invariance, t=0 locks & monotonicity across links."""
    rep = json.loads(DEFAULT_V9_RESULTS_PATH.read_text(encoding="utf-8"))
    base_params = dict(rep["locked_oot_evaluation"]["cv_winner_gauss_bounded_3psqt_pc"]["params_prod_2019_2025"])
    params = {**base_params, "link_mode": link_mode, "df_t": df_t}

    inv = verify_live_v4_student_t_invariants(params)
    assert inv["passed"] is True
    assert inv["max_antisymmetry_err"] <= 1e-12
    assert inv["pretip_boundary_err"] <= 1e-12
    assert inv["t0_win_loss_ok"] is True
    assert inv["t0_tied_ot_valid"] is True
    assert inv["monotonic_score_ok"] is True

    # For pre-tip Brownian-invariant modes, pre-tip MUST match Gaussian Brownian identically
    if link_mode in ("gauss", "started_t", "elap_mix_t", "tau_mix_t"):
        for sp in (-9.0, -3.5, 0.0, 4.5, 11.0):
            p_tip, m_tip = score_live_v4_student_t_pure_json(
                {"period": 1, "secs_in_period": 720.0, "score_diff_home": 0.0, "pregame_spread_home": sp,
                 "pace_sum": 202.0, "season_type": 3, "oncourt_rapm_vs_exp_diff": 6.0, "pre_3par_rel_pit": -0.15},
                params,
            )
            z_br = sp / (float(params["sig_pre"]) * math.sqrt(202.0 / 198.0))
            p_br = 0.5 * (1.0 + math.erf(z_br / math.sqrt(2.0)))
            assert abs(p_tip - p_br) <= 1e-12
            assert abs(m_tip - sp) <= 1e-12


def test_live_regression_alert_tier_invariants_and_xefg_trigger() -> None:
    """Verify exact odd symmetry, Q1-Q3 / min-attempt guards, and all 4 UI alert tiers (3P% & xEFG)."""
    spec = DEFAULT_LIVE_REGRESSION_ALERT_SPEC
    assert verify_live_regression_alert_invariants(spec)["passed"] is True

    # Spatial xEFG luck >= +12% (on >=12 FGA) triggers REGRESSION_BUY even if 3P% is normal
    req_xefg_h = {
        "period": 3, "seconds_left_in_period": 360.0, "pregame_spread_home": 4.5, "score_diff_home": -6.0,
        "live_3pa_away": 6, "live_3p_pct_away": 0.35, "pre_3p_pct_away": 0.36,
        "live_fga_away": 30, "away_xefg_luck": 0.14,
    }
    req_xefg_a = {
        "period": 3, "seconds_left_in_period": 360.0, "pregame_spread_home": -4.5, "score_diff_home": 6.0,
        "live_3pa_home": 6, "live_3p_pct_home": 0.35, "pre_3p_pct_home": 0.36,
        "live_fga_home": 30, "home_xefg_luck": 0.14,
    }
    out_h = evaluate_live_regression_alert(req_xefg_h, 0.54, 0.45, spec)
    out_a = evaluate_live_regression_alert(req_xefg_a, 0.46, 0.55, spec)
    assert out_h["tier"] == "REGRESSION_BUY" and out_h["alert_side"] == "home"
    assert out_a["tier"] == "REGRESSION_BUY" and out_a["alert_side"] == "away"
    assert abs(out_h["edge_home_pp"] + out_a["edge_home_pp"]) <= 1e-12

    # Insufficient FGA (<12) must NOT trigger hot shooting
    out_small = evaluate_live_regression_alert({**req_xefg_h, "live_fga_away": 8}, 0.52, 0.45, spec)
    assert out_small["opp_shooting_hot"] is False
    assert out_small["tier"] == "WATCH"

    # Underdog trailing does NOT trigger REGRESSION_BUY (falls through to STRONG_LIVE_EDGE)
    out_dog = evaluate_live_regression_alert({**req_xefg_h, "pregame_spread_home": -2.0}, 0.35, 0.28, spec)
    assert out_dog["is_trailing_pregame_fav"] is False
    assert out_dog["tier"] == "STRONG_LIVE_EDGE"

    # Overtime, Final, and tiny edge (<4pp) return NONE
    assert evaluate_live_regression_alert({**req_xefg_h, "period": 5, "seconds_left_in_period": 180.0}, 0.60, 0.45, spec)["tier"] == "NONE"
    assert evaluate_live_regression_alert({**req_xefg_h, "period": 4, "seconds_left_in_period": 0.0}, 1.0, 0.9, spec)["tier"] == "NONE"
    assert evaluate_live_regression_alert(req_xefg_h, 0.51, 0.49, spec)["tier"] == "NONE"


def test_v9_results_honest_hold_and_oot_arbitrage_edge() -> None:
    """Verify honest promotion gate held live_48m_v3.json cleanly and OOT Q1-Q3 arbitrage delivers positive edge."""
    assert DEFAULT_V9_RESULTS_PATH.is_file(), "hillclimb/v9_live_arb_results.json must exist"
    assert DEFAULT_V3_ARTIFACT_PATH.is_file(), "data/models/live_48m_v3.json must remain intact"
    assert not (REPO_ROOT / "data" / "models" / "live_48m_v4.json").exists(), "live_48m_v4.json must not be promoted when 2026 HO fails"

    v3_art = ModelArtifact.model_validate(json.loads(DEFAULT_V3_ARTIFACT_PATH.read_text(encoding="utf-8")))
    assert verify_inf_sha256(v3_art) and verify_live_sha256(v3_art)

    rep = json.loads(DEFAULT_V9_RESULTS_PATH.read_text(encoding="utf-8"))
    assert rep["promoted_live_48m_v4"] is False
    assert rep["active_champion_artifact"] == "data/models/live_48m_v3.json"

    # Confirm all even df values in [6, 8, 10, 12, 16, 20, 30] were audited on 2022-2025 CV
    cv = rep["cv_2022_2025_grid"]
    for df in EVEN_DF_GRID:
        assert f"A_const_t_df{df}" in cv
    assert "v3_gauss_inf" in cv and "B_gauss_3p+pc_090_112" in cv and "C_rapm_inplay_gauss" in cv

    # Confirm strictly positive OOT realized edge & LogLoss gain vs Brownian across 2025, 2026, 2027
    arb = rep["live_regression_arbitrage_audit"]
    for split in ("val_2025", "holdout_2026", "oos_2027", "pooled_2025_2027"):
        for thr in ("ge_4pp", "ge_6pp", "ge_8pp"):
            s = arb["edge_thresholds_q1_q3"][thr][split]
            assert s["n_checkpoints"] > 0
            assert s["realized_edge_vs_brownian_pp"] > 5.0
            assert s["delta_ll_vs_brownian_bps"] < -200.0
            assert s["checkpoints_acc_live_pct"] > s["checkpoints_acc_brownian_pct"]

        cb = arb["trailing_favorite_comebacks_q1_q3"]["trailing_fav_all_opp_3p_or_xefg_ge_12pct"][split]
        assert cb["realized_edge_vs_brownian_pp"] > 10.0
        assert cb["delta_ll_vs_brownian_bps"] < -400.0

        buy = arb["ui_alert_tiers_oot"]["REGRESSION_BUY"][split]
        assert buy["realized_edge_vs_brownian_pp"] > 10.0
        assert buy["causal_first_trigger_games"]["realized_edge_vs_brownian_pp"] > 8.0
