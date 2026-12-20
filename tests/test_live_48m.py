"""Comprehensive tests for 48-Minute NBA Live PowOU v2 Engine (`live_48m_v2`)."""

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

from api.shared.contracts import LiveCalculateRequest, LiveProbOutput, ModelArtifact
from ml.inference import verify_artifact_sha256 as verify_inf_sha256
from ml.live_48m import (
    DEFAULT_LIVE_V1_ARTIFACT_PATH,
    DEFAULT_LIVE_V2_ARTIFACT_PATH,
    LIVE_48M_V2_PARAMS,
    OT_SECONDS,
    REGULATION_SECONDS,
    calculate_live_win_prob,
    foul_trouble_threshold,
    load_live_artifact,
    verify_live_sha256,
)


def test_live_48m_v2_artifact_pure_json_sha256_and_benchmarks() -> None:
    """Verify live_48m_v2.json conforms to ModelArtifact, verifies SHA-256, and beats v1 & Brownian."""
    assert DEFAULT_LIVE_V1_ARTIFACT_PATH.is_file(), "live_48m_v1.json must remain untouched on disk"
    assert DEFAULT_LIVE_V2_ARTIFACT_PATH.is_file(), "data/models/live_48m_v2.json must be trained"

    raw = json.loads(DEFAULT_LIVE_V2_ARTIFACT_PATH.read_text(encoding="utf-8"))
    art = ModelArtifact.model_validate(raw)

    assert art.kind == "nba_live_48m_v2"
    assert art.version == "2.0.0"
    assert art.link == "probit"
    assert art.schema_version == 1
    assert tuple(art.linear.features) == LIVE_48M_V2_PARAMS
    assert len(art.linear.coef) == 11
    assert art.linear.intercept == 0.0
    assert all(abs(m) <= 1e-12 for m in art.linear.mean)
    assert verify_live_sha256(art)
    assert verify_inf_sha256(art)

    # Honest 2026 PBP holdout beats BOTH Brownian 12.2 and frozen live_48m_v1
    ho = art.metrics["holdout_2026"]
    br = art.metrics["baseline_2026_brownian"]
    v1 = art.metrics["baseline_2026_v1"]
    assert ho["n_games"] >= 1200
    assert ho["log_loss"] < br["log_loss"]
    assert ho["log_loss"] < v1["log_loss"]
    assert ho["brier"] < br["brier"]
    assert ho["brier"] < v1["brier"]
    assert ho["delta_ll_vs_bench"] < 0.0
    assert ho["delta_ll_vs_v1"] < 0.0

    # Unseen 2027 PBP OOS also beats BOTH Brownian 12.2 and frozen live_48m_v1
    o27 = art.metrics["oos_2027"]
    assert o27["n_games"] >= 400
    assert o27["log_loss"] < art.metrics["baseline_2027_brownian"]["log_loss"]
    assert o27["log_loss"] < art.metrics["baseline_2027_v1"]["log_loss"]

    # Zero sklearn/pickle/scipy/numpy/pandas runtime dependency check in clean subprocess
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "from api.shared.contracts import LiveCalculateRequest; "
        "from ml.live_48m import calculate_live_win_prob; "
        "out = calculate_live_win_prob(LiveCalculateRequest("
        "pregame_spread_home=4.0, score_diff_home=5.0, period=3, seconds_left_in_period=300.0, "
        "possession_home=1.0, live_ftm_diff=3.0, live_fta_diff=2.0, live_pf_diff=2.0, is_playoffs=True)); "
        "assert 0.5 < out.win_prob_home < 1.0; "
        "assert out.model_tag.startswith(('nba_live_48m_v3:', 'nba_live_48m_v2:')); "
        "assert all(m not in sys.modules for m in ('sklearn', 'pickle', 'scipy', 'numpy', 'pandas')); "
        "print('LIVE_V2_PURE_JSON_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "LIVE_V2_PURE_JSON_OK" in proc.stdout


def test_live_48m_pretip_and_end_of_game_boundaries() -> None:
    """Verify t=2880 matches pre-game Brownian prob (<=1e-12) and t=0 resolves cleanly (win/loss/OT)."""
    for is_po in (False, True):
        pretip = calculate_live_win_prob(
            LiveCalculateRequest(
                pregame_spread_home=5.5,
                score_diff_home=0.0,
                period=1,
                seconds_left_in_period=720.0,
                is_playoffs=is_po,
            )
        )
        assert isinstance(pretip, LiveProbOutput)
        assert math.isclose(pretip.seconds_remaining, REGULATION_SECONDS, abs_tol=1e-12)
        assert math.isclose(pretip.tau, 1.0, abs_tol=1e-12)
        assert abs(pretip.win_prob_home - pretip.brownian_win_prob) <= 1e-12
        assert pretip.live_signal == "Pre-Tip"
        assert pretip.model_tag.startswith(("nba_live_48m_v3:", "nba_live_48m_v2:"))

    fin_home = calculate_live_win_prob(
        LiveCalculateRequest(pregame_spread_home=-4.0, score_diff_home=1.0, period=4, seconds_left_in_period=0.0)
    )
    fin_away = calculate_live_win_prob(
        LiveCalculateRequest(pregame_spread_home=7.0, score_diff_home=-2.0, period=4, seconds_left_in_period=0.0)
    )
    assert fin_home.win_prob_home == 1.0 and fin_home.win_prob_away == 0.0
    assert fin_away.win_prob_home == 0.0 and fin_away.win_prob_away == 1.0
    assert fin_home.seconds_remaining == 0.0 and fin_home.tau == 0.0

    tied_q4 = calculate_live_win_prob(
        LiveCalculateRequest(pregame_spread_home=3.0, score_diff_home=0.0, period=4, seconds_left_in_period=0.0)
    )
    assert 0.5 < tied_q4.win_prob_home < 0.7
    assert tied_q4.live_signal == "Overtime Pending"


def test_live_48m_overtime_5min_periods() -> None:
    """Verify 300.0s NBA OT period handling and capping."""
    ot_start = calculate_live_win_prob(
        LiveCalculateRequest(pregame_spread_home=2.5, score_diff_home=0.0, period=5, seconds_left_in_period=300.0)
    )
    assert math.isclose(ot_start.seconds_remaining, OT_SECONDS, abs_tol=1e-12)
    assert 0.5 < ot_start.win_prob_home < 0.65

    ot_clamped = calculate_live_win_prob(
        LiveCalculateRequest(pregame_spread_home=2.5, score_diff_home=0.0, period=5, seconds_left_in_period=500.0)
    )
    assert math.isclose(ot_clamped.seconds_remaining, OT_SECONDS, abs_tol=1e-12)

    ot_end = calculate_live_win_prob(
        LiveCalculateRequest(pregame_spread_home=-3.0, score_diff_home=2.0, period=5, seconds_left_in_period=0.0)
    )
    assert ot_end.win_prob_home == 1.0


@pytest.mark.parametrize("period,secs", [(1, 400.0), (1, 0.0), (2, 180.0), (3, 360.0), (4, 150.0), (5, 120.0)])
@pytest.mark.parametrize("tier2", [False, True])
def test_live_48m_exact_antisymmetry_home_away_swap(period: int, secs: float, tier2: bool) -> None:
    """Verify |P(home, away) + P(away, home) - 1| <= 1e-12 for Tier-1 Drop-In and Tier-2 Full."""
    extra_a = (
        {
            "possession_home": 1.0 if secs > 0 else 0.0,
            "next_quarter_poss_home": 0.0 if secs > 0 else -1.0,
            "live_ftm_diff": 5.0,
            "live_pf_diff": 3.0,
            "is_playoffs": True,
        }
        if tier2
        else {}
    )
    extra_b = (
        {
            "possession_home": -1.0 if secs > 0 else 0.0,
            "next_quarter_poss_home": 0.0 if secs > 0 else 1.0,
            "live_ftm_diff": -5.0,
            "live_pf_diff": -3.0,
            "is_playoffs": True,
        }
        if tier2
        else {}
    )
    req_a = LiveCalculateRequest(
        pregame_spread_home=4.2, score_diff_home=6.0, period=period, seconds_left_in_period=secs,
        pace_sum=204.0, live_3p_pct_home=0.55, live_3pa_home=22, pre_3p_pct_home=0.37,
        live_3p_pct_away=0.25, live_3pa_away=20, pre_3p_pct_away=0.36,
        live_orb_diff=5.0, live_tov_diff=-4.0, live_fta_diff=6.0,
        home_foul_trouble_par=4.2, away_foul_trouble_par=1.1, home_in_bonus=True, away_in_bonus=False,
        **extra_a,
    )
    req_b = LiveCalculateRequest(
        pregame_spread_home=-4.2, score_diff_home=-6.0, period=period, seconds_left_in_period=secs,
        pace_sum=204.0, live_3p_pct_home=0.25, live_3pa_home=20, pre_3p_pct_home=0.36,
        live_3p_pct_away=0.55, live_3pa_away=22, pre_3p_pct_away=0.37,
        live_orb_diff=-5.0, live_tov_diff=4.0, live_fta_diff=-6.0,
        home_foul_trouble_par=1.1, away_foul_trouble_par=4.2, home_in_bonus=False, away_in_bonus=True,
        **extra_b,
    )
    out_a = calculate_live_win_prob(req_a)
    out_b = calculate_live_win_prob(req_b)

    assert abs((out_a.win_prob_home + out_b.win_prob_home) - 1.0) <= 1e-12
    assert abs((out_a.brownian_win_prob + out_b.brownian_win_prob) - 1.0) <= 1e-12
    assert abs(out_a.expected_final_margin + out_b.expected_final_margin) <= 1e-12
    assert abs(out_a.shooting_regression_pts + out_b.shooting_regression_pts) <= 1e-12
    assert abs(out_a.repeatable_edge_pts + out_b.repeatable_edge_pts) <= 1e-12
    assert abs(out_a.foul_trouble_pts + out_b.foul_trouble_pts) <= 1e-12


def test_live_48m_v2_physics_tier1_degradation_and_monotonicity() -> None:
    """Verify PowOU Tier-2 physics, clean Tier-1 degradation, telemetry signs, and score monotonicity."""
    assert foul_trouble_threshold(1) == 2
    assert foul_trouble_threshold(2) == 3
    assert foul_trouble_threshold(3) == 4
    assert foul_trouble_threshold(4) == 5

    base_req = LiveCalculateRequest(pregame_spread_home=0.0, score_diff_home=4.0, period=3, seconds_left_in_period=300.0)
    base_out = calculate_live_win_prob(base_req)

    # 1) Tier-1 Drop-In degradation: omitting live_ftm_diff must NOT leak a spurious -0.78*fta penalty
    fta_only = calculate_live_win_prob(base_req.model_copy(update={"live_fta_diff": 8.0}))
    assert abs(fta_only.win_prob_home - base_out.win_prob_home) <= 1e-12

    # 2) Tier-2 live ball possession, quarter-break possession, FT efficiency excess, foul equalization
    with_poss = calculate_live_win_prob(base_req.model_copy(update={"possession_home": 1.0}))
    assert with_poss.win_prob_home > base_out.win_prob_home

    with_qbrk = calculate_live_win_prob(
        LiveCalculateRequest(pregame_spread_home=0.0, score_diff_home=4.0, period=2, seconds_left_in_period=0.0, next_quarter_poss_home=1.0)
    )
    no_qbrk = calculate_live_win_prob(
        LiveCalculateRequest(pregame_spread_home=0.0, score_diff_home=4.0, period=2, seconds_left_in_period=0.0, next_quarter_poss_home=0.0)
    )
    assert with_qbrk.win_prob_home > no_qbrk.win_prob_home

    with_ft = calculate_live_win_prob(
        LiveCalculateRequest(pregame_spread_home=0.0, score_diff_home=4.0, period=3, seconds_left_in_period=300.0, live_ftm_diff=6.0, live_fta_diff=4.0)
    )
    assert with_ft.win_prob_home > base_out.win_prob_home

    with_pf = calculate_live_win_prob(base_req.model_copy(update={"live_pf_diff": 5.0}))
    assert with_pf.win_prob_home > base_out.win_prob_home

    # 3) Playoffs sigma scaling widens late-game variance slightly (positive w_po)
    po_out = calculate_live_win_prob(base_req.model_copy(update={"is_playoffs": True}))
    assert po_out.sigma_remaining > base_out.sigma_remaining

    # 4) Diagnostic telemetry fields preserve exact API/UI directional signs
    hot_3pt = calculate_live_win_prob(
        base_req.model_copy(update={"live_3p_pct_home": 0.60, "live_3pa_home": 20, "pre_3p_pct_home": 0.36, "live_3p_pct_away": 0.25, "live_3pa_away": 20, "pre_3p_pct_away": 0.36})
    )
    assert hot_3pt.shooting_regression_pts < 0.0

    rep_edge = calculate_live_win_prob(
        base_req.model_copy(update={"live_orb_diff": 6.0, "live_tov_diff": -5.0, "live_fta_diff": 8.0, "home_in_bonus": True, "away_in_bonus": False})
    )
    assert rep_edge.repeatable_edge_pts > 0.0

    foul_tr = calculate_live_win_prob(base_req.model_copy(update={"home_foul_trouble_par": 5.0, "away_foul_trouble_par": 0.0}))
    assert foul_tr.foul_trouble_pts < 0.0

    # 5) Score monotonicity across quarters & OT with exact 0.5 tie center
    for period, secs in ((1, 300.0), (2, 300.0), (3, 300.0), (4, 180.0), (5, 120.0)):
        probs = [
            calculate_live_win_prob(
                LiveCalculateRequest(pregame_spread_home=0.0, score_diff_home=float(sd), period=period, seconds_left_in_period=secs)
            ).win_prob_home
            for sd in (-12, -5, 0, 5, 12)
        ]
        assert probs == sorted(probs)
        assert probs[0] < probs[2] < probs[-1]
        assert abs(probs[2] - 0.5) <= 1e-12

    # 6) Explicit legacy v1 artifact scoring still works cleanly
    v1_art = load_live_artifact(DEFAULT_LIVE_V1_ARTIFACT_PATH)
    assert v1_art is not None
    v1_out = calculate_live_win_prob(base_req, artifact=v1_art)
    assert v1_out.model_tag.startswith("nba_live_48m_v1:")
    assert 0.5 < v1_out.win_prob_home < 1.0
