"""Comprehensive tests for NBA Playoffs v2, PIT features, Correlated Bo7 DP, and 10k Simulator."""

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

from api.shared.contracts import (
    ModelArtifact,
    PlayoffSimResponse,
    PredictionRequest,
    SeriesPredictRequest,
    SeriesPredictResponse,
)
from api.shared.storage import LocalStorageService
from ml.inference import predict_proba_pure_json, verify_artifact_sha256 as verify_inf_sha256
from ml.playoff_features import PLAYOFF_V2_CANONICAL_FEATURES, RAW_DATA_DIR, build_pit_dataset
from ml.playoff_model import (
    DEFAULT_PLAYOFFS_V1_ARTIFACT_PATH,
    DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH,
    load_playoff_artifact,
    score_playoff_features,
    verify_artifact_sha256,
)
from ml.series_sim import (
    SERIES_HOSTS,
    correlated_series_dp,
    exact_series_dp,
    predict_series_response,
    run_playin_tournament,
    simulate_playoffs_response,
)


def test_playoffs_v2_artifact_pure_json_and_sha256() -> None:
    """Verify playoffs_v2.json conforms to ModelArtifact, keeps v1 intact, and verifies SHA-256."""
    assert DEFAULT_PLAYOFFS_V1_ARTIFACT_PATH.is_file(), "playoffs_v1.json must remain untouched on disk"
    assert DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH.is_file(), "data/models/playoffs_v2.json must be trained"

    raw = json.loads(DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH.read_text(encoding="utf-8"))
    art = ModelArtifact.model_validate(raw)

    assert art.kind == "nba_playoffs_v2"
    assert art.version == "2.0.0"
    assert art.link == "logit"
    assert art.schema_version == 1
    assert tuple(art.linear.features) == PLAYOFF_V2_CANONICAL_FEATURES
    assert art.linear.intercept == 0.0
    assert art.calibration["neutral"].intercept == 0.0
    assert all(abs(m) <= 1e-12 for m in art.linear.mean)
    assert 0.03 <= float(art.metadata["zigzag_logit_shift"]) <= 0.18
    assert float(art.metadata["sigma_series"]) == 0.25
    assert verify_artifact_sha256(art)
    assert verify_inf_sha256(art)

    # Pooled 2019-2026 OOT & 2019-2025 CV beat RegSeason Net, Elo, and Vegas
    pooled = art.metrics["pooled_2019_2026"]
    assert pooled["n_games"] >= 700
    assert pooled["log_loss"] < art.metrics["baseline_pooled_regseason_net"]["log_loss"]
    assert pooled["log_loss"] < art.metrics["baseline_pooled_elo"]["log_loss"]
    assert pooled["log_loss"] < art.metrics["baseline_pooled_vegas"]["log_loss"]
    assert art.metrics["series_2019_2026"]["n_series"] == 120
    assert art.metrics["series_2019_2026"]["winner_accuracy_pct"] >= 70.0

    # Verify runtime import & scoring loads ZERO sklearn/pickle/scipy/numpy in clean subprocess
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "from ml.playoff_model import load_playoff_artifact, score_playoff_features; "
        "art = load_playoff_artifact(); "
        "assert art.kind == 'nba_playoffs_v2'; "
        "p, s, _ = score_playoff_features(art, {'adj_net_diff': 3.5, 'is_home': 1.0}, neutral=False); "
        "assert 0.5 < p < 1.0; "
        "assert all(m not in sys.modules for m in ('sklearn', 'pickle', 'scipy', 'numpy')); "
        "print('PURE_JSON_V2_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "PURE_JSON_V2_OK" in proc.stdout


def test_playoffs_eval_v2_log_populated() -> None:
    """Verify data/logs/playoffs_live_eval_v2.json contains Playoffs, Bo7 Series, Live 48m & Sim."""
    eval_path = REPO_ROOT / "data" / "logs" / "playoffs_live_eval_v2.json"
    assert eval_path.is_file(), "data/logs/playoffs_live_eval_v2.json must be generated"
    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    assert ev["artifacts"]["playoffs_v2"]["kind"] == "nba_playoffs_v2"
    assert ev["artifacts"]["live_48m_v2"]["kind"] == "nba_live_48m_v2"
    assert "oot_2019_2025_105_series" in ev["series_backtest"]
    assert "pooled_2019_2026_120_series" in ev["series_backtest"]
    assert ev["series_backtest"]["pooled_2019_2026_120_series"]["v2_dp_zigzag_corr"]["n_series"] == 120


def test_playoffs_v2_exact_neutral_antisymmetry() -> None:
    """Verify |P(A,B) + P(B,A) - 1| <= 1e-12 in both ml.playoff_model and ml.inference."""
    art = load_playoff_artifact(DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH)
    assert art is not None

    f_ab = {
        "adj_net_diff": 4.2,
        "active_par_diff": 3.9,
        "injury_adj_pts": 1.6,
        "last10_net_diff": 2.7,
        "win_pct_diff": 0.11,
        "rest_diff": 1.0,
        "altitude_shock": 0.85,  # zeroed when neutral=True
        "pace_diff": -1.8,
        "is_home": 1.0,  # zeroed when neutral=True
        "top2_par_diff": 2.1,
        "best_par_diff": 1.4,
        "prev_winner_home": 1.0,
        "prior_round_games_g12_diff": -2.0,
    }
    f_ba = {k: (0.0 if k in ("is_home", "altitude_shock") else -v) for k, v in f_ab.items()}

    p_ab, s_ab, _ = score_playoff_features(art, f_ab, neutral=True)
    p_ba, s_ba, _ = score_playoff_features(art, f_ba, neutral=True)
    assert abs((p_ab + p_ba) - 1.0) <= 1e-12
    assert abs(s_ab + s_ba) <= 1e-12

    # ml.inference pure-JSON runtime parity & neutral antisymmetry
    p_inf_ab = predict_proba_pure_json(art, f_ab, neutral=True)
    p_inf_ba = predict_proba_pure_json(art, f_ba, neutral=True)
    assert abs(p_inf_ab - p_ab) <= 1e-12
    assert abs((p_inf_ab + p_inf_ba) - 1.0) <= 1e-12

    # Home court advantage strictly raises home win probability
    p_home, _, _ = score_playoff_features(art, f_ab, neutral=False)
    assert p_home > p_ab


def test_pit_playoff_features_strictly_zero_leakage() -> None:
    """Mutating future games (>= d) must produce ZERO change in PIT features for games <= d."""
    games = pd.read_parquet(RAW_DATA_DIR / "canonical_games.parquet")
    pbox = pd.read_parquet(RAW_DATA_DIR / "canonical_player_box.parquet")

    g26 = games[games["season"] == 2026].copy()
    p26 = pbox[pbox["season"] == 2026].copy()
    po_dates = sorted(g26[g26["season_type"] == 3]["game_date"].unique())
    cutoff = po_dates[len(po_dates) // 2]

    pit_orig = build_pit_dataset(games_df=g26, pbox_df=p26, seasons=(2026,), include_regseason_after_gp=999)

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

    before_orig = pit_orig[pit_orig["game_date"] <= cutoff].reset_index(drop=True)
    before_mut = pit_mut[pit_mut["game_date"] <= cutoff].reset_index(drop=True)
    assert len(before_orig) > 20
    feat_cols = [
        "adj_net_diff",
        "raw_adj_net_diff",
        "playoff_top8_net_diff",
        "active_par_diff",
        "injury_adj_pts",
        "top2_par_diff",
        "best_par_diff",
        "last10_net_diff",
        "pace_diff",
        "prev_winner_home",
        "prior_round_games_g12_diff",
        "series_lead_diff",
        "elo_diff",
    ]
    for col in feat_cols:
        np.testing.assert_allclose(before_orig[col].to_numpy(), before_mut[col].to_numpy(), atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("use_zigzag", [True, False])
@pytest.mark.parametrize("sigma_series", [0.0, 0.25])
def test_best_of_7_dp_invariants_and_equal_teams_neutral(use_zigzag: bool, sigma_series: float) -> None:
    """Verify correlated & exact Best-of-7 DP sum(length_probs)==1.0, equal teams -> 0.5, mid-series locks."""
    p_hi, p_lo, exp_g, lprobs = correlated_series_dp(
        [0.5] * 7, higher_wins=0, lower_wins=0, use_zigzag=use_zigzag, series_shock_sigma=sigma_series
    )
    assert abs(p_hi - 0.5) <= 1e-12
    assert abs(p_lo - 0.5) <= 1e-12
    assert abs(sum(lprobs.values()) - 1.0) <= 1e-12
    for k in (4, 5, 6, 7):
        assert abs(lprobs[f"higher_in_{k}"] - lprobs[f"lower_in_{k}"]) <= 1e-12
    assert 5.4 <= exp_g <= 6.2

    p_seq = [0.68, 0.68, 0.44, 0.44, 0.68, 0.44, 0.68]
    p_hi2, p_lo2, exp_g2, lprobs2 = correlated_series_dp(
        p_seq, 0, 0, use_zigzag=use_zigzag, series_shock_sigma=sigma_series
    )
    assert abs((p_hi2 + p_lo2) - 1.0) <= 1e-12
    assert abs(sum(lprobs2.values()) - 1.0) <= 1e-12
    assert p_hi2 > 0.65
    assert 4.0 <= exp_g2 <= 7.0

    # Game 7 tied 3-3 -> must end in 7 games
    p_hi7, p_lo7, exp_g7, lprobs7 = correlated_series_dp(
        p_seq, 3, 3, use_zigzag=use_zigzag, series_shock_sigma=sigma_series
    )
    assert abs((p_hi7 + p_lo7) - 1.0) <= 1e-12
    assert abs((lprobs7["higher_in_7"] + lprobs7["lower_in_7"]) - 1.0) <= 1e-12
    assert abs(exp_g7 - 7.0) <= 1e-12

    # Correlated shock softens extreme series favorite win prob vs i.i.d.
    if sigma_series > 0.0:
        p_iid = exact_series_dp(p_seq, 0, 0, use_zigzag=use_zigzag)[0]
        assert p_hi2 < p_iid


def test_predict_series_response_hosts_and_injury_override() -> None:
    """Verify predict_series_response uses playoffs_v2, correlated DP, 2-2-1-1-1 schedule, and injury overrides."""
    base = predict_series_response(
        SeriesPredictRequest(higher_seed="bos", lower_seed="nyk", use_zigzag=True)
    )
    assert isinstance(base, SeriesPredictResponse)
    assert base.model_version.startswith(("nba_playoffs_v5:", "nba_playoffs_v4:", "nba_playoffs_v3:", "nba_playoffs_v2:"))
    assert [g.host for g in base.games] == list(SERIES_HOSTS)
    assert abs((base.series_win_prob_higher + base.series_win_prob_lower) - 1.0) <= 1e-12
    assert abs(sum(base.length_probs.values()) - 1.0) <= 1e-12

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

    # Explicit v1 artifact fallback stays functional
    v1_art = load_playoff_artifact(DEFAULT_PLAYOFFS_V1_ARTIFACT_PATH)
    assert v1_art is not None
    v1_resp = predict_series_response(
        SeriesPredictRequest(higher_seed="bos", lower_seed="nyk", use_zigzag=True),
        playoffs_artifact=v1_art,
    )
    assert v1_resp.model_version.startswith("nba_playoffs_v1:")
    assert abs(sum(v1_resp.length_probs.values()) - 1.0) <= 1e-12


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
        assert int(e7[s]) in (6, 7)
        assert int(e8[s]) in (6, 7, 8, 9) and int(e8[s]) != int(e7[s])


def test_10k_playoff_simulator_conservation_and_fallback(tmp_path: Path) -> None:
    """Verify 10k MC simulation uses playoffs_v2, conserves champ_pct==100.0%, and supports slim fallback."""
    sim = simulate_playoffs_response(n_sims=10000, seed=42)
    assert isinstance(sim, PlayoffSimResponse)
    assert sim.n_sims == 10000
    assert len(sim.team_odds) == 30
    assert sim.model_version.startswith(("nba_playoffs_v5:", "nba_playoffs_v4:", "nba_playoffs_v3:", "nba_playoffs_v2:"))

    champ_sum = sum(t.champ_pct for t in sim.team_odds)
    finals_sum = sum(t.finals_pct for t in sim.team_odds)
    playoffs_sum = sum(t.make_playoffs_pct for t in sim.team_odds)
    assert abs(champ_sum - 100.0) <= 0.25
    assert abs(finals_sum - 200.0) <= 0.40
    assert abs(playoffs_sum - 1600.0) <= 0.80

    assert len(sim.projected_playin["East"]) == 2
    assert len(sim.projected_playin["West"]) == 2
    assert len(sim.projected_r1["East"]) == 4
    assert len(sim.projected_r1["West"]) == 4

    with_kalshi = [t for t in sim.team_odds if t.kalshi_champ_pct is not None]
    assert len(with_kalshi) >= 15
    assert all(t.champ_edge_pp is not None for t in with_kalshi)

    # Graceful slim-Docker fallback when schedule parquet is absent
    sim_fb = simulate_playoffs_response(
        n_sims=1000, seed=7, schedule_path=tmp_path / "missing_schedule.parquet"
    )
    assert len(sim_fb.team_odds) == 30
    assert abs(sum(t.champ_pct for t in sim_fb.team_odds) - 100.0) <= 0.35
