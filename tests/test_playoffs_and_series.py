"""Comprehensive tests for NBA Playoffs model, PIT features, Best-of-7 DP, and 10k Simulator."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import (
    ModelArtifact,
    PlayoffSimResponse,
    PredictionRequest,
    SeriesPredictRequest,
    SeriesPredictResponse,
)
from api.shared.inference_service import InferenceService, _build_matchup_context
from api.shared.storage import LocalStorageService
from ml.playoff_features import RAW_DATA_DIR, build_pit_dataset
from ml.playoff_model import (
    DEFAULT_PLAYOFFS_ARTIFACT_PATH,
    load_playoff_artifact,
    score_playoff_features,
    verify_artifact_sha256,
)
from ml.series_sim import (
    SERIES_HOSTS,
    exact_series_dp,
    predict_series_response,
    run_playin_tournament,
    simulate_playoffs_response,
)


def test_playoffs_artifact_pure_json_and_sha256() -> None:
    """Verify playoffs_v1.json exists, conforms to ModelArtifact, and verifies SHA-256."""
    assert DEFAULT_PLAYOFFS_ARTIFACT_PATH.is_file(), "data/models/playoffs_v1.json must be trained"
    raw = json.loads(DEFAULT_PLAYOFFS_ARTIFACT_PATH.read_text(encoding="utf-8"))
    art = ModelArtifact.model_validate(raw)

    assert art.kind == "nba_playoffs_v1"
    assert art.schema_version == 1
    assert art.linear.intercept == 0.0
    assert art.calibration["neutral"].intercept == 0.0
    assert all(abs(m) <= 1e-12 for m in art.linear.mean)
    assert verify_artifact_sha256(art)

    # Verify runtime import & scoring loads ZERO sklearn/pickle in a clean Python subprocess
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "from ml.playoff_model import load_playoff_artifact, score_playoff_features; "
        "art = load_playoff_artifact(); "
        "p, s, _ = score_playoff_features(art, {'adj_net_diff': 3.0, 'is_home': 1.0}, neutral=False); "
        "assert 0.5 < p < 1.0; "
        "assert 'sklearn' not in sys.modules; "
        "assert 'pickle' not in sys.modules; "
        "print('PURE_JSON_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "PURE_JSON_OK" in proc.stdout


def test_playoffs_feature_names_match_inference_service() -> None:
    """Verify 100% alignment between playoffs_v1.json features and api/shared/inference_service.py."""
    art = load_playoff_artifact()
    assert art is not None

    storage = LocalStorageService()
    profiles = storage.get_team_profiles()
    ctx = _build_matchup_context(
        profiles["bos"],
        profiles["okc"],
        PredictionRequest(home_team="bos", away_team="okc", mode="playoffs", neutral=False),
        storage,
    )
    canonical_keys = set(ctx["features"].keys())

    for fname in art.linear.features:
        assert fname in canonical_keys, f"Feature {fname!r} missing from inference_service.py"
    if art.margin_linear is not None:
        for fname in art.margin_linear.features:
            assert fname in canonical_keys, f"Margin feature {fname!r} missing from inference_service.py"


@pytest.mark.parametrize(
    "team_a,team_b",
    [("bos", "okc"), ("sas", "hou"), ("den", "lal"), ("nyk", "gsw"), ("min", "cle")],
)
def test_playoffs_exact_neutral_antisymmetry(team_a: str, team_b: str) -> None:
    """Verify |P(A,B) + P(B,A) - 1| <= 1e-12 directly and via InferenceService."""
    art = load_playoff_artifact()
    assert art is not None

    # 1) Direct scorer neutral symmetry on synthetic swapped feature dicts
    f_ab = {
        "adj_net_diff": 4.2,
        "adj_ortg_diff": 3.1,
        "adj_drtg_diff": -1.1,
        "pace_diff": -1.8,
        "playoff_top8_net_diff": 5.5,
        "last10_net_diff": 2.7,
        "active_par_diff": 3.9,
        "injury_adj_pts": 1.6,
        "win_pct_diff": 0.11,
        "rest_diff": 1.0,
        "is_home": 1.0,  # ignored when neutral=True
        "series_lead_diff": 1.0,
        "travel_miles": 1800.0,  # ignored when neutral=True
        "altitude_shock": 0.85,  # ignored when neutral=True
    }
    f_ba = {k: (0.0 if k in ("is_home", "travel_miles", "altitude_shock") else -v) for k, v in f_ab.items()}
    p_ab, s_ab, _ = score_playoff_features(art, f_ab, neutral=True)
    p_ba, s_ba, _ = score_playoff_features(art, f_ba, neutral=True)
    assert abs((p_ab + p_ba) - 1.0) <= 1e-12
    assert abs(s_ab + s_ba) <= 1e-12

    # 2) Through InferenceService with real team profiles
    inf = InferenceService()
    r1 = inf.predict_matchup(PredictionRequest(home_team=team_a, away_team=team_b, mode="playoffs", neutral=True))
    r2 = inf.predict_matchup(PredictionRequest(home_team=team_b, away_team=team_a, mode="playoffs", neutral=True))
    assert r1.model_version.startswith("nba_playoffs_v1:")
    assert abs((r1.win_prob_home + r2.win_prob_home) - 1.0) <= 1e-12
    assert abs(r1.fair_spread_home + r2.fair_spread_home) <= 1e-12
    assert r1.hca_pts == 0.0 and r2.hca_pts == 0.0

    # 3) Home court advantage strictly increases home win probability
    r_home = inf.predict_matchup(
        PredictionRequest(home_team=team_a, away_team=team_b, mode="playoffs", neutral=False)
    )
    assert r_home.win_prob_home > r1.win_prob_home
    assert r_home.hca_pts > 0.0


def test_pit_playoff_features_strictly_zero_leakage() -> None:
    """Mutating future games (>= d) must produce ZERO change in PIT features for earlier games."""
    games = pd.read_parquet(RAW_DATA_DIR / "canonical_games.parquet")
    pbox = pd.read_parquet(RAW_DATA_DIR / "canonical_player_box.parquet")

    g26 = games[games["season"] == 2026].copy()
    p26 = pbox[pbox["season"] == 2026].copy()
    po_dates = sorted(g26[g26["season_type"] == 3]["game_date"].unique())
    cutoff = po_dates[len(po_dates) // 2]

    pit_orig = build_pit_dataset(games_df=g26, pbox_df=p26, seasons=(2026,), include_regseason_after_gp=999)

    # Corrupt ALL scores and player stats on and after `cutoff`
    g26_mut = g26.copy()
    mask_g = g26_mut["game_date"] >= cutoff
    g26_mut.loc[mask_g, "home_score"] = 250
    g26_mut.loc[mask_g, "away_score"] = 10
    g26_mut.loc[mask_g, "home_win"] = 1
    g26_mut.loc[mask_g, "margin_home"] = 240

    p26_mut = p26.copy()
    mask_p = p26_mut["game_date"] >= cutoff
    p26_mut.loc[mask_p, "pts"] = 99.0
    p26_mut.loc[mask_p, "plus_minus"] = 80.0

    pit_mut = build_pit_dataset(games_df=g26_mut, pbox_df=p26_mut, seasons=(2026,), include_regseason_after_gp=999)

    # Every game with game_date <= cutoff must have BIT-FOR-BIT identical PIT features
    # (games ON cutoff use strictly `< cutoff`, so even games ON cutoff must be untouched!)
    before_orig = pit_orig[pit_orig["game_date"] <= cutoff].reset_index(drop=True)
    before_mut = pit_mut[pit_mut["game_date"] <= cutoff].reset_index(drop=True)
    assert len(before_orig) > 20
    feat_cols = [
        "adj_net_diff",
        "playoff_top8_net_diff",
        "active_par_diff",
        "injury_adj_pts",
        "last10_net_diff",
        "series_lead_diff",
        "elo_diff",
    ]
    for col in feat_cols:
        np.testing.assert_allclose(before_orig[col].to_numpy(), before_mut[col].to_numpy(), atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("use_zigzag", [True, False])
def test_best_of_7_dp_invariants_and_equal_teams_neutral(use_zigzag: bool) -> None:
    """Verify Best-of-7 DP sum(length_probs)==1.0, equal teams -> 0.5, and mid-series locks."""
    # Equal teams on neutral court -> exact 0.5
    p_hi, p_lo, exp_g, lprobs = exact_series_dp(
        [0.5] * 7, higher_wins=0, lower_wins=0, use_zigzag=use_zigzag
    )
    assert abs(p_hi - 0.5) <= 1e-12
    assert abs(p_lo - 0.5) <= 1e-12
    assert abs(sum(lprobs.values()) - 1.0) <= 1e-12
    for k in (4, 5, 6, 7):
        assert abs(lprobs[f"higher_in_{k}"] - lprobs[f"lower_in_{k}"]) <= 1e-12
    assert 5.5 <= exp_g <= 6.2

    # Asymmetric realistic 2-2-1-1-1 probabilities
    p_seq = [0.68, 0.68, 0.44, 0.44, 0.68, 0.44, 0.68]
    p_hi2, p_lo2, exp_g2, lprobs2 = exact_series_dp(p_seq, 0, 0, use_zigzag=use_zigzag)
    assert abs((p_hi2 + p_lo2) - 1.0) <= 1e-12
    assert abs(sum(lprobs2.values()) - 1.0) <= 1e-12
    assert p_hi2 > 0.65
    assert 4.0 <= exp_g2 <= 7.0

    # Game 7 tied 3-3 -> must end in 7 games
    p_hi7, p_lo7, exp_g7, lprobs7 = exact_series_dp(p_seq, 3, 3, use_zigzag=use_zigzag)
    assert abs((p_hi7 + p_lo7) - 1.0) <= 1e-12
    assert abs((lprobs7["higher_in_7"] + lprobs7["lower_in_7"]) - 1.0) <= 1e-12
    assert abs(exp_g7 - 7.0) <= 1e-12


def test_predict_series_response_hosts_and_injury_override() -> None:
    """Verify predict_series_response uses 2-2-1-1-1 schedule, playoffs_v1, and injury overrides."""
    base = predict_series_response(
        SeriesPredictRequest(higher_seed="bos", lower_seed="nyk", use_zigzag=True)
    )
    assert isinstance(base, SeriesPredictResponse)
    assert base.model_version.startswith("nba_playoffs_v1:")
    assert [g.host for g in base.games] == list(SERIES_HOSTS)
    assert abs((base.series_win_prob_higher + base.series_win_prob_lower) - 1.0) <= 1e-12
    assert abs(sum(base.length_probs.values()) - 1.0) <= 1e-12

    # Removing BOS top rotation player reduces BOS series win probability
    st = LocalStorageService()
    bos_star = st.get_team_profiles()["bos"]["roster"][0].name
    injured = predict_series_response(
        SeriesPredictRequest(
            higher_seed="bos",
            lower_seed="nyk",
            higher_out_players=[bos_star],
            use_zigzag=True,
        )
    )
    assert injured.series_win_prob_higher < base.series_win_prob_higher


def test_playin_produces_8_unique_east_and_8_unique_west_teams() -> None:
    """Verify Play-In Tournament always yields 8 unique playoff teams per conference."""
    rng = np.random.default_rng(123)
    n_sims = 500
    east_seeded = np.tile(np.arange(15, dtype=np.int32), (n_sims, 1))
    west_seeded = np.tile(np.arange(15, 30, dtype=np.int32), (n_sims, 1))
    p_single = np.full((30, 30), 0.58, dtype=np.float64)

    e7, e8 = run_playin_tournament(east_seeded, p_single, rng)
    w7, w8 = run_playin_tournament(west_seeded, p_single, rng)

    for s in range(n_sims):
        east_8 = set(east_seeded[s, :6].tolist()) | {int(e7[s]), int(e8[s])}
        west_8 = set(west_seeded[s, :6].tolist()) | {int(w7[s]), int(w8[s])}
        assert len(east_8) == 8
        assert len(west_8) == 8
        assert east_8.isdisjoint(west_8)
        # Seed 7 must be from {7, 8} (indices 6, 7); Seed 8 must be from {7, 8, 9, 10} (indices 6..9)
        assert int(e7[s]) in (6, 7)
        assert int(e8[s]) in (6, 7, 8, 9) and int(e8[s]) != int(e7[s])


def test_10k_playoff_simulator_conservation_and_fallback(tmp_path: Path) -> None:
    """Verify 10k MC simulation conserves champ_pct==100.0%, populates Kalshi edge, and supports fallback."""
    sim = simulate_playoffs_response(n_sims=10000, seed=42)
    assert isinstance(sim, PlayoffSimResponse)
    assert sim.n_sims == 10000
    assert len(sim.team_odds) == 30
    assert sim.model_version.startswith("nba_playoffs_v1:")

    champ_sum = sum(t.champ_pct for t in sim.team_odds)
    finals_sum = sum(t.finals_pct for t in sim.team_odds)
    playoffs_sum = sum(t.make_playoffs_pct for t in sim.team_odds)
    assert abs(champ_sum - 100.0) <= 0.25
    assert abs(finals_sum - 200.0) <= 0.40
    assert abs(playoffs_sum - 1600.0) <= 0.80

    # Projected brackets populated for both conferences
    assert len(sim.projected_playin["East"]) == 2
    assert len(sim.projected_playin["West"]) == 2
    assert len(sim.projected_r1["East"]) == 4
    assert len(sim.projected_r1["West"]) == 4

    # Kalshi KXNBA futures comparison populated on real snapshot
    with_kalshi = [t for t in sim.team_odds if t.kalshi_champ_pct is not None]
    assert len(with_kalshi) >= 15
    assert all(t.champ_edge_pp is not None for t in with_kalshi)

    # Graceful slim-Docker fallback when schedule parquet is absent
    sim_fb = simulate_playoffs_response(
        n_sims=1000, seed=7, schedule_path=tmp_path / "missing_schedule.parquet"
    )
    assert len(sim_fb.team_odds) == 30
    assert abs(sum(t.champ_pct for t in sim_fb.team_odds) - 100.0) <= 0.35
