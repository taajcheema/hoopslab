"""Comprehensive API contract and quantitative invariant tests for HoopsLab."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
from fastapi.testclient import TestClient

from api.app.config import get_settings
from api.app.main import create_app
from api.app.schemas import (
    HealthResponse,
    LiveGamesResponse,
    SlateResponse,
    TeamDetailResponse,
    TeamsListResponse,
)
from api.shared.contracts import (
    CalibrationBlock,
    LinearBlock,
    LiveProbOutput,
    ModelArtifact,
    PlayoffSimResponse,
    PredictionRequest,
    PredictionResponse,
    RankingsResponse,
    ScorecardResponse,
    SeriesPredictResponse,
)
from api.shared.inference_service import InferenceService, apply_link
from api.shared.storage import LocalStorageService


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Create FastAPI TestClient in offline-safe mode for deterministic tests."""
    settings = get_settings()
    prev_offline = settings.live_offline_mode
    settings.live_offline_mode = True
    app = create_app()
    with TestClient(app) as tc:
        yield tc
    settings.live_offline_mode = prev_offline


# ---------------------------------------------------------------------------
# Health, Middleware & CORS
# ---------------------------------------------------------------------------


def test_health_and_request_id_and_cors(client: TestClient) -> None:
    resp = client.get(
        "/api/health",
        headers={
            "Origin": "https://hoopslab.taajcheema.com",
            "X-Request-ID": "test-req-123",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("X-Request-ID") == "test-req-123"
    assert resp.headers.get("access-control-allow-origin") == "https://hoopslab.taajcheema.com"
    parsed = HealthResponse.model_validate(resp.json())
    assert parsed.status == "healthy"
    assert parsed.service == "hoopslab-api"

    # Verify localhost:5174 and Vercel preview regex CORS
    for origin in ("http://localhost:5174", "https://hoopslab-pr-42.vercel.app"):
        r2 = client.get("/api/health", headers={"Origin": origin})
        assert r2.status_code == 200
        assert r2.headers.get("access-control-allow-origin") == origin


# ---------------------------------------------------------------------------
# Rankings & Teams
# ---------------------------------------------------------------------------


def test_rankings_all_and_conference_filters(client: TestClient) -> None:
    resp = client.get("/api/rankings")
    assert resp.status_code == 200
    data = RankingsResponse.model_validate(resp.json())
    assert len(data.rankings) == 30
    assert [r.rank for r in data.rankings] == list(range(1, 31))
    assert all(r.champ_pct is not None for r in data.rankings)

    east_resp = client.get("/api/rankings?conf=East")
    assert east_resp.status_code == 200
    east = RankingsResponse.model_validate(east_resp.json())
    assert len(east.rankings) == 15
    assert all(r.conf == "East" for r in east.rankings)

    west_resp = client.get("/api/rankings?conf=West")
    assert west_resp.status_code == 200
    west = RankingsResponse.model_validate(west_resp.json())
    assert len(west.rankings) == 15
    assert all(r.conf == "West" for r in west.rankings)

    bad_resp = client.get("/api/rankings?conf=North")
    assert bad_resp.status_code == 400


def test_teams_list_detail_aliases_and_404(client: TestClient) -> None:
    resp = client.get("/api/teams")
    assert resp.status_code == 200
    listed = TeamsListResponse.model_validate(resp.json())
    assert listed.count == 30

    # Canonical slug and ESPN alias normalization ('GS' -> 'gsw', 'NY' -> 'nyk', 'WSH' -> 'was')
    for alias, expected in (("bos", "bos"), ("GS", "gsw"), ("NY", "nyk"), ("WSH", "was")):
        det_resp = client.get(f"/api/teams/{alias}")
        assert det_resp.status_code == 200
        detail = TeamDetailResponse.model_validate(det_resp.json())
        assert detail.team.team_id == expected
        assert len(detail.roster) >= 1
        assert detail.playoff_odds is not None

    missing = client.get("/api/teams/not_an_nba_team")
    assert missing.status_code == 404
    body = missing.json()
    assert body["type"] == "error"
    assert body["error"]["code"] == "not_found"


# ---------------------------------------------------------------------------
# Matchup Predictions & Quantitative Invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["regseason", "playoffs"])
@pytest.mark.parametrize(
    "team_a,team_b",
    [("bos", "okc"), ("den", "lal"), ("nyk", "gsw"), ("cle", "was")],
)
def test_predictions_exact_neutral_symmetry(
    client: TestClient, mode: str, team_a: str, team_b: str
) -> None:
    r_ab = client.post(
        "/api/predictions",
        json={"home_team": team_a, "away_team": team_b, "mode": mode, "neutral": True},
    )
    r_ba = client.post(
        "/api/predictions",
        json={"home_team": team_b, "away_team": team_a, "mode": mode, "neutral": True},
    )
    assert r_ab.status_code == 200
    assert r_ba.status_code == 200

    p_ab = PredictionResponse.model_validate(r_ab.json())
    p_ba = PredictionResponse.model_validate(r_ba.json())

    assert abs((p_ab.win_prob_home + p_ba.win_prob_home) - 1.0) <= 1e-12
    assert abs(p_ab.win_prob_home - p_ba.win_prob_away) <= 1e-12
    assert abs(p_ab.fair_spread_home + p_ba.fair_spread_home) <= 1e-12
    assert p_ab.hca_pts == 0.0
    assert p_ba.hca_pts == 0.0


def test_predictions_hca_injuries_and_b2b_directionality(client: TestClient) -> None:
    # Home court advantage increases home win probability vs neutral
    neutral = PredictionResponse.model_validate(
        client.post(
            "/api/predictions",
            json={"home_team": "bos", "away_team": "den", "mode": "regseason", "neutral": True},
        ).json()
    )
    home = PredictionResponse.model_validate(
        client.post(
            "/api/predictions",
            json={"home_team": "bos", "away_team": "den", "mode": "regseason", "neutral": False},
        ).json()
    )
    assert home.win_prob_home > neutral.win_prob_home
    assert home.hca_pts > 0.0

    # Injury override: removing top home player reduces home win probability
    bos_detail = TeamDetailResponse.model_validate(client.get("/api/teams/bos").json())
    star_name = bos_detail.roster[0].name
    injured = PredictionResponse.model_validate(
        client.post(
            "/api/predictions",
            json={
                "home_team": "bos",
                "away_team": "den",
                "mode": "regseason",
                "neutral": False,
                "home_out_players": [star_name],
            },
        ).json()
    )
    assert injured.win_prob_home < home.win_prob_home
    assert injured.injury_adj_pts < home.injury_adj_pts
    assert any(p.name == star_name and p.injury_status == "Out" for p in injured.home_injuries)

    # Neutral symmetry holds even with asymmetric injury & rest overrides swapped
    inj_ab = PredictionResponse.model_validate(
        client.post(
            "/api/predictions",
            json={
                "home_team": "bos",
                "away_team": "den",
                "mode": "regseason",
                "neutral": True,
                "home_out_players": [star_name],
                "home_b2b": True,
                "away_rest_days": 3,
                "home_rest_days": 0,
            },
        ).json()
    )
    inj_ba = PredictionResponse.model_validate(
        client.post(
            "/api/predictions",
            json={
                "home_team": "den",
                "away_team": "bos",
                "mode": "regseason",
                "neutral": True,
                "away_out_players": [star_name],
                "away_b2b": True,
                "home_rest_days": 3,
                "away_rest_days": 0,
            },
        ).json()
    )
    assert abs((inj_ab.win_prob_home + inj_ba.win_prob_home) - 1.0) <= 1e-12

    # B2B directionality
    b2b_home = PredictionResponse.model_validate(
        client.post(
            "/api/predictions",
            json={"home_team": "bos", "away_team": "den", "home_b2b": True, "away_b2b": False},
        ).json()
    )
    b2b_away = PredictionResponse.model_validate(
        client.post(
            "/api/predictions",
            json={"home_team": "bos", "away_team": "den", "home_b2b": False, "away_b2b": True},
        ).json()
    )
    assert b2b_home.win_prob_home < home.win_prob_home < b2b_away.win_prob_home

    # Same-team error
    same = client.post("/api/predictions", json={"home_team": "bos", "away_team": "bos"})
    assert same.status_code == 400


def test_pure_json_model_artifact_links_and_symmetry(tmp_path: Path) -> None:
    """Verify pure-stdlib logit/probit/t20/t10 link evaluation & ModelArtifact loading."""
    # Exact odd symmetry for all 4 link functions
    for link in ("logit", "probit", "t20", "t10"):
        for z in (0.0, 0.37, 1.25, -2.4):
            p_pos = apply_link(z, link)  # type: ignore[arg-type]
            p_neg = apply_link(-z, link)  # type: ignore[arg-type]
            assert abs((p_pos + p_neg) - 1.0) <= 1e-14

    # Verify Student-t closed-form CDF matches scipy.stats.t.cdf to machine precision
    from scipy.stats import t as student_t

    for df, link in ((10, "t10"), (20, "t20")):
        for z in (-3.1, -0.75, 0.0, 0.88, 2.6):
            assert abs(apply_link(z, link) - float(student_t.cdf(z, df=df))) <= 1e-12

    # End-to-end pure-JSON ModelArtifact scoring in an isolated temp workspace
    data_dir = tmp_path / "data"
    models_dir = data_dir / "models"
    models_dir.mkdir(parents=True)
    geo_src = Path(__file__).resolve().parents[1] / "data" / "nba_arenas_geo.json"
    (data_dir / "nba_arenas_geo.json").write_text(geo_src.read_text(encoding="utf-8"), encoding="utf-8")

    artifact = ModelArtifact(
        kind="nba_regseason_v1",
        version="test-1.0",
        trained_at="2026-12-19T00:00:00Z",
        train_seasons=[2018, 2019, 2020, 2021, 2022, 2023, 2024],
        val_seasons=[2025],
        holdout_seasons=[2026],
        link="t20",
        sigma_margin=12.0,
        linear=LinearBlock(
            features=["adj_net_diff", "last10_net_diff", "rest_diff"],
            coef=[0.95, 0.15, 0.08],
            mean=[0.0, 0.0, 0.0],
            std=[8.5, 9.0, 1.2],
            intercept=0.22,
        ),
        calibration={
            "home": CalibrationBlock(temp=1.05, intercept=0.04),
            "neutral": CalibrationBlock(temp=1.02, intercept=0.0),
        },
    )
    (models_dir / "regseason_v1.json").write_text(
        json.dumps(artifact.model_dump()), encoding="utf-8"
    )

    iso_storage = LocalStorageService(root=tmp_path, season=2027)
    iso_inf = InferenceService(storage=iso_storage)
    p1 = iso_inf.predict_matchup(
        PredictionRequest(home_team="okc", away_team="bos", mode="regseason", neutral=True)
    )
    p2 = iso_inf.predict_matchup(
        PredictionRequest(home_team="bos", away_team="okc", mode="regseason", neutral=True)
    )
    assert p1.model_version == "nba_regseason_v1:test-1.0"
    assert abs((p1.win_prob_home + p2.win_prob_home) - 1.0) <= 1e-12


def test_predictions_slate(client: TestClient) -> None:
    resp = client.get("/api/predictions/slate")
    assert resp.status_code == 200
    slate = SlateResponse.model_validate(resp.json())
    assert slate.count == len(slate.games)


# ---------------------------------------------------------------------------
# Best-of-7 Series Predictor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_zigzag", [True, False])
def test_series_predict_contract_and_invariants(client: TestClient, use_zigzag: bool) -> None:
    resp = client.post(
        "/api/series/predict",
        json={
            "higher_seed": "okc",
            "lower_seed": "den",
            "higher_wins": 0,
            "lower_wins": 0,
            "use_zigzag": use_zigzag,
        },
    )
    assert resp.status_code == 200
    data = SeriesPredictResponse.model_validate(resp.json())

    # Exact sum == 1.0 invariants
    assert abs((data.series_win_prob_higher + data.series_win_prob_lower) - 1.0) <= 1e-12
    assert abs(sum(data.length_probs.values()) - 1.0) <= 1e-12
    assert set(data.length_probs.keys()) == {
        "higher_in_4",
        "higher_in_5",
        "higher_in_6",
        "higher_in_7",
        "lower_in_4",
        "lower_in_5",
        "lower_in_6",
        "lower_in_7",
    }
    assert 4.0 <= data.expected_games <= 7.0

    # Exact 2-2-1-1-1 host schedule
    assert len(data.games) == 7
    assert [g.host for g in data.games] == [
        "higher",
        "higher",
        "lower",
        "lower",
        "higher",
        "lower",
        "higher",
    ]


def test_series_predict_mid_series_state(client: TestClient) -> None:
    resp = client.post(
        "/api/series/predict",
        json={
            "higher_seed": "bos",
            "lower_seed": "mia",
            "higher_wins": 3,
            "lower_wins": 0,
            "use_zigzag": True,
        },
    )
    assert resp.status_code == 200
    data = SeriesPredictResponse.model_validate(resp.json())
    assert abs((data.series_win_prob_higher + data.series_win_prob_lower) - 1.0) <= 1e-12
    assert abs(sum(data.length_probs.values()) - 1.0) <= 1e-12
    assert data.length_probs["lower_in_4"] == 0.0
    assert data.length_probs["lower_in_5"] == 0.0
    assert data.length_probs["lower_in_6"] == 0.0
    assert data.series_win_prob_higher > 0.90


# ---------------------------------------------------------------------------
# Play-In & Playoffs Monte Carlo Simulator
# ---------------------------------------------------------------------------


def test_playoffs_simulate_get_and_post(client: TestClient) -> None:
    r_get = client.get("/api/playoffs/simulate?n_sims=2000&seed=42")
    assert r_get.status_code == 200
    sim_get = PlayoffSimResponse.model_validate(r_get.json())

    r_post = client.post("/api/playoffs/simulate", json={"n_sims": 2000, "seed": 42})
    assert r_post.status_code == 200
    sim_post = PlayoffSimResponse.model_validate(r_post.json())

    # Deterministic reproducibility for same seed
    assert [t.champ_pct for t in sim_get.team_odds] == [t.champ_pct for t in sim_post.team_odds]
    assert len(sim_get.team_odds) == 30

    # Conservation of probability mass across 30 NBA teams
    champ_sum = sum(t.champ_pct for t in sim_get.team_odds)
    finals_sum = sum(t.finals_pct for t in sim_get.team_odds)
    playoffs_sum = sum(t.make_playoffs_pct for t in sim_get.team_odds)
    assert abs(champ_sum - 100.0) <= 0.35
    assert abs(finals_sum - 200.0) <= 0.5
    assert abs(playoffs_sum - 1600.0) <= 1.0

    # Projected Play-In & Round 1 brackets populated for East and West
    assert len(sim_get.projected_playin.get("East", [])) == 2
    assert len(sim_get.projected_playin.get("West", [])) == 2
    assert len(sim_get.projected_r1.get("East", [])) == 4
    assert len(sim_get.projected_r1.get("West", [])) == 4


# ---------------------------------------------------------------------------
# Live 48m Scoreboard & Calculator
# ---------------------------------------------------------------------------


def test_live_games_and_404_detail(client: TestClient) -> None:
    resp = client.get("/api/live/games")
    assert resp.status_code == 200
    parsed = LiveGamesResponse.model_validate(resp.json())
    assert parsed.count == len(parsed.games)

    missing = client.get("/api/live/games/nonexistent-event-999999")
    assert missing.status_code == 404


def test_live_48m_calculator_invariants(client: TestClient) -> None:
    # 1) Pre-tip invariant: tau == 1.0, seconds_remaining == 2880.0
    pretip = LiveProbOutput.model_validate(
        client.post(
            "/api/live/calculate",
            json={
                "pregame_spread_home": 4.5,
                "score_diff_home": 0.0,
                "period": 1,
                "seconds_left_in_period": 720.0,
            },
        ).json()
    )
    assert math.isclose(pretip.tau, 1.0, abs_tol=1e-12)
    assert math.isclose(pretip.seconds_remaining, 2880.0, abs_tol=1e-12)
    assert abs(pretip.win_prob_home - pretip.brownian_win_prob) <= 1e-12

    # 2) Exact antisymmetry under full home/away swap
    payload_a = {
        "pregame_spread_home": 3.5,
        "score_diff_home": 7.0,
        "period": 3,
        "seconds_left_in_period": 420.0,
        "pace_sum": 202.0,
        "live_3p_pct_home": 0.52,
        "live_3pa_home": 25,
        "pre_3p_pct_home": 0.37,
        "live_3p_pct_away": 0.28,
        "live_3pa_away": 22,
        "pre_3p_pct_away": 0.36,
        "live_orb_diff": 4.0,
        "live_tov_diff": -3.0,
        "live_fta_diff": 5.0,
        "home_foul_trouble_par": 3.8,
        "away_foul_trouble_par": 1.2,
        "home_in_bonus": True,
        "away_in_bonus": False,
    }
    payload_b = {
        "pregame_spread_home": -3.5,
        "score_diff_home": -7.0,
        "period": 3,
        "seconds_left_in_period": 420.0,
        "pace_sum": 202.0,
        "live_3p_pct_home": 0.28,
        "live_3pa_home": 22,
        "pre_3p_pct_home": 0.36,
        "live_3p_pct_away": 0.52,
        "live_3pa_away": 25,
        "pre_3p_pct_away": 0.37,
        "live_orb_diff": -4.0,
        "live_tov_diff": 3.0,
        "live_fta_diff": -5.0,
        "home_foul_trouble_par": 1.2,
        "away_foul_trouble_par": 3.8,
        "home_in_bonus": False,
        "away_in_bonus": True,
    }
    out_a = LiveProbOutput.model_validate(client.post("/api/live/calculate", json=payload_a).json())
    out_b = LiveProbOutput.model_validate(client.post("/api/live/calculate", json=payload_b).json())

    assert abs((out_a.win_prob_home + out_b.win_prob_home) - 1.0) <= 1e-12
    assert abs((out_a.brownian_win_prob + out_b.brownian_win_prob) - 1.0) <= 1e-12
    assert abs(out_a.shooting_regression_pts + out_b.shooting_regression_pts) <= 1e-12
    assert abs(out_a.repeatable_edge_pts + out_b.repeatable_edge_pts) <= 1e-12
    assert abs(out_a.foul_trouble_pts + out_b.foul_trouble_pts) <= 1e-12

    # 3) Directional checks: hot home 3PT -> negative shooting regression; foul trouble hurts home
    assert out_a.shooting_regression_pts < 0.0
    assert out_a.foul_trouble_pts < 0.0
    assert out_a.repeatable_edge_pts > 0.0

    # 4) Monotonicity in score_diff_home
    p_down = LiveProbOutput.model_validate(
        client.post(
            "/api/live/calculate",
            json={"pregame_spread_home": 0.0, "score_diff_home": -6.0, "period": 4, "seconds_left_in_period": 180.0},
        ).json()
    )
    p_tie = LiveProbOutput.model_validate(
        client.post(
            "/api/live/calculate",
            json={"pregame_spread_home": 0.0, "score_diff_home": 0.0, "period": 4, "seconds_left_in_period": 180.0},
        ).json()
    )
    p_up = LiveProbOutput.model_validate(
        client.post(
            "/api/live/calculate",
            json={"pregame_spread_home": 0.0, "score_diff_home": 6.0, "period": 4, "seconds_left_in_period": 180.0},
        ).json()
    )
    assert p_down.win_prob_home < p_tie.win_prob_home < p_up.win_prob_home
    assert abs(p_tie.win_prob_home - 0.5) <= 1e-12

    # 5) End-of-game lock at 0.0s
    final_win = LiveProbOutput.model_validate(
        client.post(
            "/api/live/calculate",
            json={"pregame_spread_home": -3.0, "score_diff_home": 2.0, "period": 4, "seconds_left_in_period": 0.0},
        ).json()
    )
    final_loss = LiveProbOutput.model_validate(
        client.post(
            "/api/live/calculate",
            json={"pregame_spread_home": 6.0, "score_diff_home": -1.0, "period": 4, "seconds_left_in_period": 0.0},
        ).json()
    )
    assert final_win.win_prob_home == 1.0 and final_win.win_prob_away == 0.0
    assert final_loss.win_prob_home == 0.0 and final_loss.win_prob_away == 1.0

    # 6) Overtime period (5-minute OT)
    ot = LiveProbOutput.model_validate(
        client.post(
            "/api/live/calculate",
            json={"pregame_spread_home": 2.0, "score_diff_home": 0.0, "period": 5, "seconds_left_in_period": 150.0},
        ).json()
    )
    assert math.isclose(ot.seconds_remaining, 150.0, abs_tol=1e-12)
    assert 0.5 < ot.win_prob_home < 0.7


# ---------------------------------------------------------------------------
# Forward Scorecard
# ---------------------------------------------------------------------------


def test_forward_scorecard(client: TestClient) -> None:
    resp = client.get("/api/forward/scorecard")
    assert resp.status_code == 200
    sc = ScorecardResponse.model_validate(resp.json())
    assert sc.integrity.get("zero_leakage") is True
    assert sc.integrity.get("neutral_antisymmetric") is True
    assert sc.integrity.get("pure_json_runtime") is True


def test_kalshi_steam_matching_and_mtime_invalidation(tmp_path: Path) -> None:
    """Verify Kalshi KXNBAGAME steam matching (normal + flipped) and mtime reload."""
    data_dir = tmp_path / "data"
    snap_dir = data_dir / "snapshots" / "2027"
    snap_dir.mkdir(parents=True)
    geo_src = Path(__file__).resolve().parents[1] / "data" / "nba_arenas_geo.json"
    (data_dir / "nba_arenas_geo.json").write_text(geo_src.read_text(encoding="utf-8"), encoding="utf-8")

    kalshi_games_path = snap_dir / "latest_kalshi_games.json"
    game_row = {
        "event_ticker": "KXNBAGAME-26DEC20BOSOKC", "ticker": "KXNBAGAME-26DEC20BOSOKC-OKC",
        "home_team": "okc", "away_team": "bos", "market_home_prob": 0.68, "opening_home_prob": 0.56,
        "delta_pp": 12.0, "snapshots_count": 5, "updated_at": "2026-12-20T01:00:00Z",
    }
    kalshi_games_path.write_text(json.dumps({"games": [game_row]}), encoding="utf-8")

    storage = LocalStorageService(root=tmp_path, season=2027)
    steam = storage.get_kalshi_game_steam("okc", "bos")
    assert steam is not None and steam.has_alert is True and steam.severity == "critical"
    assert steam.delta_pp == 12.0 and steam.market_home_prob == 0.68

    steam_rev = storage.get_kalshi_game_steam("bos", "okc")
    assert steam_rev is not None and steam_rev.delta_pp == -12.0
    assert abs((steam_rev.market_home_prob or 0.0) - 0.32) <= 1e-4

    game_row.update({"market_home_prob": 0.58, "delta_pp": 2.0, "snapshots_count": 6, "updated_at": "2026-12-20T02:00:00Z"})
    kalshi_games_path.write_text(json.dumps({"games": [game_row]}), encoding="utf-8")
    steam_updated = storage.get_kalshi_game_steam("okc", "bos")
    assert steam_updated is not None and steam_updated.has_alert is False
    assert steam_updated.severity == "none" and steam_updated.delta_pp == 2.0


def test_live_poller_espn_parsing_and_foul_trouble() -> None:
    """Verify ESPN scoreboard & summary parsing including 3PT stats and 6-foul trouble PAR."""
    from api.shared.live_poller import LivePollerService

    poller = LivePollerService()
    mock_scoreboard = {
        "events": [{
            "id": "401800001", "date": "2026-12-20T00:00Z", "season": {"type": 2},
            "competitions": [{
                "status": {"period": 2, "displayClock": "4:30", "type": {"state": "in", "shortDetail": "4:30 - 2nd"}},
                "competitors": [
                    {
                        "homeAway": "home", "score": "54", "team": {"id": "2", "abbreviation": "BOS"},
                        "statistics": [
                            {"name": "3PT", "displayValue": "11-18"}, {"name": "offensiveRebounds", "displayValue": "6"},
                            {"name": "turnovers", "displayValue": "4"}, {"name": "FT", "displayValue": "9-10"},
                        ],
                    },
                    {
                        "homeAway": "away", "score": "48", "team": {"id": "18", "abbreviation": "NY"},
                        "statistics": [
                            {"name": "3PT", "displayValue": "5-17"}, {"name": "offensiveRebounds", "displayValue": "4"},
                            {"name": "turnovers", "displayValue": "7"}, {"name": "FT", "displayValue": "7-9"},
                        ],
                    },
                ],
            }],
        }]
    }
    mock_summary = {
        "boxscore": {"players": [{
            "team": {"id": "2", "abbreviation": "BOS"},
            "statistics": [{
                "labels": ["MIN", "PTS", "REB", "AST", "3PT", "PF"],
                "athletes": [{"starter": True, "athlete": {"displayName": "Celtics Lead Creator"}, "stats": ["18", "16", "4", "5", "3-5", "3"]}],
            }],
        }]}
    }

    poller.get_raw_scoreboard = lambda force_refresh=False: mock_scoreboard  # type: ignore[method-assign]
    poller.get_raw_summary = lambda event_id, force_refresh=False: mock_summary  # type: ignore[method-assign]

    games = poller.get_live_games()
    assert len(games) == 1
    g = games[0]
    assert g.event_id == "401800001"
    assert g.home["team_id"] == "bos" and g.away["team_id"] == "nyk"
    assert g.home["fg3m"] == 11 and g.home["fg3a"] == 18
    assert g.live.shooting_regression_pts < 0.0

    detail = poller.get_game_detail("401800001")
    assert detail is not None
    assert detail["foul_trouble_par"]["home"] > 0.0
    assert detail["game"].live.foul_trouble_pts < 0.0


def test_arena_version_switching_and_decision_tiers(client: TestClient) -> None:
    """Verify GET /api/arena, v1..v7/playoffs_v4/live_v3 version switching, nat_tv_hca, and decision_tier."""
    arena_r = client.get("/api/arena")
    assert arena_r.status_code == 200
    arena = arena_r.json()
    for key in (
        "as_of_date", "active_champions", "available_versions", "regseason_ladder",
        "layer1_families", "playoffs_ladder", "live_48m_ladder", "decision_tiers",
        "backtest_2025_2027", "espn_bpi_top10",
    ):
        assert key in arena
    assert arena["active_champions"]["regseason"] == "regseason_v8"
    assert arena["active_champions"]["regseason_market"] == "regseason_v8_market"
    assert arena["active_champions"]["playoffs"] == "playoffs_v4"
    assert arena["active_champions"]["live_48m"] == "live_48m_v3"
    assert arena["active_champions"]["first_half"] == "first_half_v1"
    assert arena["active_champions"]["first_quarter"] == "first_quarter_v1"
    assert [r["key"] for r in arena["regseason_ladder"]] == [
        "v8_market", "v8", "v7_market", "v7", "v6_market", "v6", "v5", "v4", "v3", "v2", "v1", "vegas_closing", "net_rtg", "elo",
    ]
    assert len(arena["layer1_families"]) == 8
    assert [r["key"] for r in arena["playoffs_ladder"]] == [
        "playoffs_v4", "playoffs_v3", "playoffs_v2", "playoffs_v1", "vegas_closing", "regseason_net", "elo",
    ]
    assert [r["key"] for r in arena["live_48m_ladder"]] == [
        "live_48m_v3", "live_48m_v4_held", "live_48m_v2", "live_48m_v1", "brownian_tuned", "brownian_pure",
    ]
    assert all(len(arena["decision_tiers"][k]) >= 4 for k in ("fundamental_rs", "market_aware_rs", "playoff_series"))
    assert len(arena["espn_bpi_top10"]) == 10

    # Default regseason -> v8 + decision_tier (ULTRA_90 capable), plus explicit v1..v8 + market switching & neutral symmetry
    default_p = client.post("/api/predictions", json={"home_team": "bos", "away_team": "was", "mode": "regseason"}).json()
    assert default_p["model_version"].startswith("nba_regseason_v8:")
    dt = default_p["decision_tier"]
    assert isinstance(dt, dict) and dt["tier"] in {"ULTRA_90", "LOCK_85", "TRUST_80", "STRONG_74", "LEAN_66", "PASS"}
    assert dt["pick_team"] in {"BOS", "WAS"} and dt["expected_oot_acc_pct"] > 50.0

    for ver in ("v1", "v2", "v3", "v4", "v5", "v6", "v6_market", "v7", "v7_market", "v8", "v8_market"):
        p_ab = client.post("/api/predictions", json={"home_team": "bos", "away_team": "nyk", "mode": "regseason", "model_version": ver, "neutral": True, "is_national_tv": True}).json()
        p_ba = client.post("/api/predictions", json={"home_team": "nyk", "away_team": "bos", "mode": "regseason", "model_version": ver, "neutral": True, "is_national_tv": True}).json()
        assert abs(p_ab["win_prob_home"] + p_ba["win_prob_home"] - 1.0) <= 1e-12
        if ver == "v6_market":
            assert p_ab["model_version"].startswith(("nba_regseason_v6_market:", "nba_regseason_v6:"))
        elif ver == "v7_market":
            assert p_ab["model_version"].startswith(("nba_regseason_v7_market:", "nba_regseason_v7:"))
        elif ver == "v8_market":
            assert p_ab["model_version"].startswith(("nba_regseason_v8_market:", "nba_regseason_v8:"))
        else:
            assert p_ab["model_version"].startswith(f"nba_regseason_{ver}:")

    p_no_tv = client.post("/api/predictions", json={"home_team": "bos", "away_team": "nyk", "mode": "regseason", "is_national_tv": False}).json()
    p_nat_tv = client.post("/api/predictions", json={"home_team": "bos", "away_team": "nyk", "mode": "regseason", "is_national_tv": True}).json()
    assert p_nat_tv["win_prob_home"] != p_no_tv["win_prob_home"]

    # Series default -> playoffs_v4 + decision_tier, plus explicit playoffs_v3/v2/v1 switching
    s_def = client.post("/api/series/predict", json={"higher_seed": "bos", "lower_seed": "was"}).json()
    assert s_def["model_version"].startswith("nba_playoffs_v4:")
    assert isinstance(s_def["decision_tier"], dict) and s_def["decision_tier"]["track"] == "playoff_series"
    s_v2 = client.post("/api/series/predict", json={"higher_seed": "bos", "lower_seed": "was", "model_version": "playoffs_v2"}).json()
    assert s_v2["model_version"].startswith("nba_playoffs_v2:")

    # Live 48m v3 new fields: antisymmetry + pre-tip invariance
    lv_a = client.post("/api/live/calculate", json={"pregame_spread_home": 3.5, "score_diff_home": 4.0, "period": 4, "seconds_left_in_period": 180.0, "oncourt_bpm_vs_exp": 3.2, "live_xefg_qual_diff": 0.04, "run_4m_diff": 6.0}).json()
    lv_b = client.post("/api/live/calculate", json={"pregame_spread_home": -3.5, "score_diff_home": -4.0, "period": 4, "seconds_left_in_period": 180.0, "oncourt_bpm_vs_exp": -3.2, "live_xefg_qual_diff": -0.04, "run_4m_diff": -6.0}).json()
    assert lv_a["model_tag"].startswith("nba_live_48m_v3:")
    assert abs(lv_a["win_prob_home"] + lv_b["win_prob_home"] - 1.0) <= 1e-12
    lv_pre = client.post("/api/live/calculate", json={"pregame_spread_home": 4.0, "score_diff_home": 0.0, "period": 1, "seconds_left_in_period": 720.0, "oncourt_bpm_vs_exp": 5.0, "live_xefg_qual_diff": 0.08, "run_4m_diff": 8.0}).json()
    assert abs(lv_pre["win_prob_home"] - lv_pre["brownian_win_prob"]) <= 1e-12


def test_private_access_token_and_serve_ui(tmp_path: Path) -> None:
    """Verify optional PRIVATE_ACCESS_TOKEN guard and SERVE_UI SPA static serving."""
    ui_dist = tmp_path / "ui" / "dist"
    (ui_dist / "assets").mkdir(parents=True)
    (ui_dist / "index.html").write_text("<html><body>HoopsLab SPA</body></html>", encoding="utf-8")
    (ui_dist / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    geo_src = Path(__file__).resolve().parents[1] / "data" / "nba_arenas_geo.json"
    (data_dir / "nba_arenas_geo.json").write_text(geo_src.read_text(encoding="utf-8"), encoding="utf-8")

    settings = get_settings()
    orig_vals = (settings.private_access_token, settings.serve_ui, settings.hoopslab_root, settings.live_offline_mode)
    try:
        settings.private_access_token = "secret-token-42"
        settings.serve_ui = True
        settings.hoopslab_root = str(tmp_path)
        settings.live_offline_mode = True

        app = create_app()
        with TestClient(app) as tc:
            # /api/health stays public
            assert tc.get("/api/health").status_code == 200
            # Protected /api routes require token
            assert tc.get("/api/rankings").status_code == 401
            assert tc.get("/api/rankings", headers={"X-Access-Token": "secret-token-42"}).status_code == 200
            # SPA serves index.html on frontend routes, not /api/unknown
            spa = tc.get("/playoffs")
            assert spa.status_code == 200
            assert "HoopsLab SPA" in spa.text
            assert tc.get("/api/does-not-exist", headers={"X-Access-Token": "secret-token-42"}).status_code == 404
    finally:
        settings.private_access_token, settings.serve_ui, settings.hoopslab_root, settings.live_offline_mode = orig_vals

