"""Comprehensive tests for 48-Minute NBA Live In-Game Win Probability Engine (`live_48m_v1`)."""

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
from ml.live_48m import (
    DEFAULT_LIVE_ARTIFACT_PATH,
    OT_SECONDS,
    REGULATION_SECONDS,
    calculate_live_win_prob,
    foul_trouble_threshold,
    load_live_artifact,
    verify_live_sha256,
)


def test_live_48m_artifact_pure_json_sha256_and_holdout_beats_brownian() -> None:
    """Verify live_48m_v1.json conforms to ModelArtifact, verifies SHA-256, and beats Brownian on 2026 PBP."""
    assert DEFAULT_LIVE_ARTIFACT_PATH.is_file(), "data/models/live_48m_v1.json must be trained"
    raw = json.loads(DEFAULT_LIVE_ARTIFACT_PATH.read_text(encoding="utf-8"))
    art = ModelArtifact.model_validate(raw)

    assert art.kind == "nba_live_48m_v1"
    assert art.schema_version == 1
    assert art.linear.intercept == 0.0
    assert all(abs(m) <= 1e-12 for m in art.linear.mean)
    assert verify_live_sha256(art)

    # Honest 2026 PBP holdout beats pure Brownian baseline on Log Loss & Brier
    ho = art.metrics["holdout_2026"]
    br = art.metrics["baseline_2026_brownian"]
    assert ho["n_games"] >= 1200
    assert ho["log_loss"] < br["log_loss"]
    assert ho["brier"] < br["brier"]
    assert ho["delta_ll_vs_bench"] < 0.0

    # Zero sklearn/pickle runtime dependency check in clean subprocess
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "from api.shared.contracts import LiveCalculateRequest; "
        "from ml.live_48m import calculate_live_win_prob; "
        "out = calculate_live_win_prob(LiveCalculateRequest("
        "pregame_spread_home=4.0, score_diff_home=5.0, period=3, seconds_left_in_period=300.0)); "
        "assert 0.5 < out.win_prob_home < 1.0; "
        "assert 'sklearn' not in sys.modules; "
        "assert 'pickle' not in sys.modules; "
        "print('LIVE_PURE_JSON_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "LIVE_PURE_JSON_OK" in proc.stdout


def test_live_48m_pretip_and_end_of_game_boundaries() -> None:
    """Verify t=2880 matches pre-game Brownian prob and t=0 resolves cleanly (win/loss/OT)."""
    # Pre-tip: Q1 12:00 (2880s remaining)
    pretip = calculate_live_win_prob(
        LiveCalculateRequest(
            pregame_spread_home=5.5,
            score_diff_home=0.0,
            period=1,
            seconds_left_in_period=720.0,
        )
    )
    assert isinstance(pretip, LiveProbOutput)
    assert math.isclose(pretip.seconds_remaining, REGULATION_SECONDS, abs_tol=1e-12)
    assert math.isclose(pretip.tau, 1.0, abs_tol=1e-12)
    assert abs(pretip.win_prob_home - pretip.brownian_win_prob) <= 1e-12
    assert pretip.live_signal == "Pre-Tip"
    assert pretip.model_tag.startswith("nba_live_48m_v1:")

    # End of game: home ahead -> 1.0; away ahead -> 0.0
    fin_home = calculate_live_win_prob(
        LiveCalculateRequest(
            pregame_spread_home=-4.0,
            score_diff_home=1.0,
            period=4,
            seconds_left_in_period=0.0,
        )
    )
    fin_away = calculate_live_win_prob(
        LiveCalculateRequest(
            pregame_spread_home=7.0,
            score_diff_home=-2.0,
            period=4,
            seconds_left_in_period=0.0,
        )
    )
    assert fin_home.win_prob_home == 1.0 and fin_home.win_prob_away == 0.0
    assert fin_away.win_prob_home == 0.0 and fin_away.win_prob_away == 1.0
    assert fin_home.seconds_remaining == 0.0 and fin_home.tau == 0.0

    # Tied at end of Q4 (0.0s) -> transitions cleanly into upcoming 5-min OT prior
    tied_q4 = calculate_live_win_prob(
        LiveCalculateRequest(
            pregame_spread_home=3.0,
            score_diff_home=0.0,
            period=4,
            seconds_left_in_period=0.0,
        )
    )
    assert 0.5 < tied_q4.win_prob_home < 0.7
    assert tied_q4.live_signal == "Overtime Pending"


def test_live_48m_overtime_5min_periods() -> None:
    """Verify 300.0s NBA OT period handling and capping."""
    ot_start = calculate_live_win_prob(
        LiveCalculateRequest(
            pregame_spread_home=2.5,
            score_diff_home=0.0,
            period=5,
            seconds_left_in_period=300.0,
        )
    )
    assert math.isclose(ot_start.seconds_remaining, OT_SECONDS, abs_tol=1e-12)
    assert 0.5 < ot_start.win_prob_home < 0.65

    # Period 5 with > 300s input clamps safely to 300s OT duration
    ot_clamped = calculate_live_win_prob(
        LiveCalculateRequest(
            pregame_spread_home=2.5,
            score_diff_home=0.0,
            period=5,
            seconds_left_in_period=500.0,
        )
    )
    assert math.isclose(ot_clamped.seconds_remaining, OT_SECONDS, abs_tol=1e-12)

    # End of OT with home up 2 -> exact lock 1.0
    ot_end = calculate_live_win_prob(
        LiveCalculateRequest(
            pregame_spread_home=-3.0,
            score_diff_home=2.0,
            period=5,
            seconds_left_in_period=0.0,
        )
    )
    assert ot_end.win_prob_home == 1.0


@pytest.mark.parametrize("period,secs", [(1, 400.0), (2, 180.0), (3, 360.0), (4, 150.0), (5, 120.0)])
def test_live_48m_exact_antisymmetry_home_away_swap(period: int, secs: float) -> None:
    """Verify |P(home, away) + P(away, home) - 1| <= 1e-12 across all quarters & OT."""
    req_a = LiveCalculateRequest(
        pregame_spread_home=4.2,
        score_diff_home=6.0,
        period=period,
        seconds_left_in_period=secs,
        pace_sum=204.0,
        live_3p_pct_home=0.55,
        live_3pa_home=22,
        pre_3p_pct_home=0.37,
        live_3p_pct_away=0.25,
        live_3pa_away=20,
        pre_3p_pct_away=0.36,
        live_orb_diff=5.0,
        live_tov_diff=-4.0,
        live_fta_diff=6.0,
        home_foul_trouble_par=4.2,
        away_foul_trouble_par=1.1,
        home_in_bonus=True,
        away_in_bonus=False,
    )
    req_b = LiveCalculateRequest(
        pregame_spread_home=-4.2,
        score_diff_home=-6.0,
        period=period,
        seconds_left_in_period=secs,
        pace_sum=204.0,
        live_3p_pct_home=0.25,
        live_3pa_home=20,
        pre_3p_pct_home=0.36,
        live_3p_pct_away=0.55,
        live_3pa_away=22,
        pre_3p_pct_away=0.37,
        live_orb_diff=-5.0,
        live_tov_diff=4.0,
        live_fta_diff=-6.0,
        home_foul_trouble_par=1.1,
        away_foul_trouble_par=4.2,
        home_in_bonus=False,
        away_in_bonus=True,
    )
    out_a = calculate_live_win_prob(req_a)
    out_b = calculate_live_win_prob(req_b)

    assert abs((out_a.win_prob_home + out_b.win_prob_home) - 1.0) <= 1e-12
    assert abs((out_a.brownian_win_prob + out_b.brownian_win_prob) - 1.0) <= 1e-12
    assert abs(out_a.expected_final_margin + out_b.expected_final_margin) <= 1e-12
    assert abs(out_a.shooting_regression_pts + out_b.shooting_regression_pts) <= 1e-12
    assert abs(out_a.repeatable_edge_pts + out_b.repeatable_edge_pts) <= 1e-12
    assert abs(out_a.foul_trouble_pts + out_b.foul_trouble_pts) <= 1e-12


def test_live_48m_basketball_physics_and_monotonicity() -> None:
    """Verify 3PT regression, repeatable ORB/TOV/FTA+bonus, 6-foul trouble PAR, and score monotonicity."""
    # Exact NBA 6-foul quarter thresholds
    assert foul_trouble_threshold(1) == 2
    assert foul_trouble_threshold(2) == 3
    assert foul_trouble_threshold(3) == 4
    assert foul_trouble_threshold(4) == 5

    base_req = LiveCalculateRequest(
        pregame_spread_home=0.0,
        score_diff_home=4.0,
        period=2,
        seconds_left_in_period=300.0,
    )
    base_out = calculate_live_win_prob(base_req)

    # 1) Hot home 3PT shooting mean-reverts downward
    hot_3pt = calculate_live_win_prob(
        base_req.model_copy(
            update={
                "live_3p_pct_home": 0.60,
                "live_3pa_home": 20,
                "pre_3p_pct_home": 0.36,
                "live_3p_pct_away": 0.25,
                "live_3pa_away": 20,
                "pre_3p_pct_away": 0.36,
            }
        )
    )
    assert hot_3pt.shooting_regression_pts < 0.0
    assert hot_3pt.win_prob_home < base_out.win_prob_home

    # 2) Repeatable ORB/TOV/FTA + bonus raises win probability
    rep_edge = calculate_live_win_prob(
        base_req.model_copy(
            update={
                "live_orb_diff": 6.0,
                "live_tov_diff": -5.0,
                "live_fta_diff": 8.0,
                "home_in_bonus": True,
                "away_in_bonus": False,
            }
        )
    )
    assert rep_edge.repeatable_edge_pts > 0.0
    assert rep_edge.win_prob_home > base_out.win_prob_home

    # 3) Home 6-foul trouble PAR penalty lowers win probability
    foul_trouble = calculate_live_win_prob(
        base_req.model_copy(
            update={
                "home_foul_trouble_par": 5.0,
                "away_foul_trouble_par": 0.0,
            }
        )
    )
    assert foul_trouble.foul_trouble_pts < 0.0
    assert foul_trouble.win_prob_home < base_out.win_prob_home

    # 4) Monotonicity in score_diff_home across quarters
    for period, secs in ((1, 300.0), (2, 300.0), (3, 300.0), (4, 180.0), (5, 120.0)):
        probs = [
            calculate_live_win_prob(
                LiveCalculateRequest(
                    pregame_spread_home=0.0,
                    score_diff_home=float(sd),
                    period=period,
                    seconds_left_in_period=secs,
                )
            ).win_prob_home
            for sd in (-12, -5, 0, 5, 12)
        ]
        assert probs == sorted(probs)
        assert probs[0] < probs[2] < probs[-1]
        assert abs(probs[2] - 0.5) <= 1e-12
