"""Tests for live PAR/DARKO fixes, Props Oracle auto-weighting, CLV grading & /api/bets/card."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.app.main import create_app
from api.shared.bet_card_service import evaluate_matchup_bet_signals
from api.shared.contracts import PredictionRequest
from api.shared.inference_service import (
    _UNKNOWN_OUT_PLAYER_FALLBACK_PAR,
    InferenceService,
)
from api.shared.inference_v10_helpers import extract_props_miss_weights, norm_player_token
from api.shared.inference_v7_helpers import resolve_override_vacated_mins
from api.shared.storage import LocalStorageService
from pipelines.grade_pretip import run_grade_pretip


def test_unmatched_out_fallback_and_normalized_matching() -> None:
    assert _UNKNOWN_OUT_PLAYER_FALLBACK_PAR == pytest.approx(0.25, abs=1e-9)
    assert norm_player_token("Jaren Jackson Jr.") == "jaren jackson"
    assert norm_player_token("Nikola Jokić") == "nikola jokic"

    stor = LocalStorageService(root=REPO_ROOT, season=2027)
    inf = InferenceService(storage=stor)
    prof = stor.get_team_profiles()["bos"]

    # Unmatched rookie / 2-way player adds only 0.25 PAR & 6.0 vacated mins (not 2.0 / 28.0)
    vac = resolve_override_vacated_mins(prof, ["Totally Unknown TwoWay"])
    assert vac == pytest.approx(6.0, abs=1e-6)

    base = inf.predict_matchup(
        PredictionRequest(home_team="bos", away_team="okc", model_version="v10"),
        disable_market=True,
    )
    with_unmatched = inf.predict_matchup(
        PredictionRequest(
            home_team="bos",
            away_team="okc",
            model_version="v10",
            home_out_players=["Totally Unknown TwoWay"],
        ),
        disable_market=True,
    )
    # Minimal movement (<< 1.0 pt) for an unmatched non-rotation DNP
    assert abs(base.fair_spread_home - with_unmatched.fair_spread_home) < 0.75
    assert abs(base.injury_adj_pts - with_unmatched.injury_adj_pts) == pytest.approx(0.85 * 0.25, abs=0.05)


def test_dynamic_override_neutral_antisymmetry_and_props_auto_apply() -> None:
    stor = LocalStorageService(root=REPO_ROOT, season=2027)
    inf = InferenceService(storage=stor)
    bos_star = stor.get_team_profiles()["bos"]["roster"][0].name

    p_ab = inf.predict_matchup(
        PredictionRequest(
            home_team="bos",
            away_team="okc",
            model_version="v10",
            neutral=True,
            home_out_players=[bos_star],
        ),
        disable_market=True,
    )
    p_ba = inf.predict_matchup(
        PredictionRequest(
            home_team="okc",
            away_team="bos",
            model_version="v10",
            neutral=True,
            away_out_players=[bos_star],
        ),
        disable_market=True,
    )
    assert abs(p_ab.win_prob_home + p_ba.win_prob_home - 1.0) <= 1e-12
    assert abs(p_ab.fair_spread_home + p_ba.fair_spread_home) <= 1e-12

    # Props Oracle weight extraction
    mock_oracle = {
        "available": True,
        "soft_scratches": [{"team_id": "bos", "player_id": "123", "name": bos_star, "suggested_miss_prob": 0.60}],
        "minutes_restrictions": [{"team_id": "okc", "player_id": "999", "name": "Some Starter", "effective_par_scale": 0.65, "implied_minutes": 20.0, "season_mpg": 31.0}],
    }
    hw, aw, notes = extract_props_miss_weights(mock_oracle, "bos", "okc")
    assert hw[norm_player_token(bos_star)] == pytest.approx(0.60, abs=1e-6)
    assert aw[norm_player_token("Some Starter")] == pytest.approx(0.35, abs=1e-6)
    assert len(notes) == 2

    # Neutral antisymmetry holds with apply_props_oracle=True
    p_pr_ab = inf.predict_matchup(
        PredictionRequest(home_team="bos", away_team="okc", model_version="v10", neutral=True, apply_props_oracle=True),
        disable_market=False,
    )
    p_pr_ba = inf.predict_matchup(
        PredictionRequest(home_team="okc", away_team="bos", model_version="v10", neutral=True, apply_props_oracle=True),
        disable_market=False,
    )
    assert abs(p_pr_ab.win_prob_home + p_pr_ba.win_prob_home - 1.0) <= 1e-12


def test_bet_card_guardrails_and_endpoint_smoke() -> None:
    # 1. Injury chaos (PAR >= 8) must block ML while Totals >= 4pt Open fires BET
    sigs, skips = evaluate_matchup_bet_signals(
        event_id="999001", state="pre", status_detail="7:00 PM ET", start_time=None,
        home_id="bos", away_id="okc", home_abbr="BOS", away_abbr="OKC",
        home_color="#007A33", away_color="#007AC1",
        v10_prob_home=0.68, v10_spread_home=6.5, v10m_prob_home=0.62, v10m_spread_home=4.8,
        sigma_margin=13.4, combined_missing_par=11.5,
        dk_open_spread=2.0, dk_close_spread=2.0, dk_home_ml=-130, dk_away_ml=110, dk_vig_pct=4.3,
        kalshi_prob_home=None,
        totals={"predicted_total": 225.5, "open_ou": 220.0, "market_ou": 221.0, "sigma_total": 18.3, "ref_crew_fta_resid": 0.45},
        props_oracle={"available": True, "auto_applied": True, "soft_scratches": [], "minutes_restrictions": []},
        decision_tier={"tier": "STRONG_74"},
        bankroll=1000.0, kelly_fraction=0.25,
    )
    markets = {s["market"]: s for s in sigs}
    assert "TOTALS_OU" in markets and markets["TOTALS_OU"]["action"] == "BET"
    assert markets["TOTALS_OU"]["ev_pct"] > 0.0 and 0.0 < markets["TOTALS_OU"]["kelly_units"] <= 2.0
    assert "MONEYLINE" not in markets
    assert "SPREAD_ATS" not in markets
    assert any("PAR 11.5 >= 8.0" in r for r in skips)

    # 2. Heavy -380 favorite ML with marginal EV (<3%) must be blocked
    sigs_h, skips_h = evaluate_matchup_bet_signals(
        event_id="999002", state="pre", status_detail="7:30 PM ET", start_time=None,
        home_id="mia", away_id="chi", home_abbr="MIA", away_abbr="CHI",
        home_color="#98002E", away_color="#CE1141",
        v10_prob_home=0.805, v10_spread_home=9.5, v10m_prob_home=0.79, v10m_spread_home=9.0,
        sigma_margin=13.4, combined_missing_par=2.5,
        dk_open_spread=8.5, dk_close_spread=8.5, dk_home_ml=-380, dk_away_ml=300, dk_vig_pct=4.5,
        kalshi_prob_home=None,
        totals=None, props_oracle=None, decision_tier={"tier": "TRUST_80"},
    )
    assert not any(s["market"] == "MONEYLINE" for s in sigs_h)
    assert any("Heavy ML juice" in r for r in skips_h)

    # 2b. Dead open O/U that already steamed 12 pts away must NOT fire a fake BET
    sigs_dead, skips_dead = evaluate_matchup_bet_signals(
        event_id="999003", state="pre", status_detail="12:00 PM ET", start_time=None,
        home_id="lal", away_id="phi", home_abbr="LAL", away_abbr="PHI",
        home_color="#552583", away_color="#006BB6",
        v10_prob_home=0.60, v10_spread_home=3.5, v10m_prob_home=0.60, v10m_spread_home=3.5,
        sigma_margin=13.4, combined_missing_par=9.0,
        dk_open_spread=1.5, dk_close_spread=3.5, dk_home_ml=-150, dk_away_ml=130, dk_vig_pct=4.0,
        kalshi_prob_home=None,
        totals={"predicted_total": 224.3, "open_ou": 234.5, "market_ou": 222.5, "sigma_total": 18.3, "ref_crew_fta_resid": 0.0},
        props_oracle=None, decision_tier=None,
    )
    assert not any(s["market"] == "TOTALS_OU" for s in sigs_dead)
    assert any("steamed -12.0" in r for r in skips_dead)

    # 3. Live endpoint smoke
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/api/bets/card?apply_props_oracle=true&bankroll=2000&kelly_fraction=0.25")
        assert resp.status_code == 200
        body = resp.json()
        assert body["bankroll"] == 2000.0
        assert body["kelly_fraction"] == 0.25
        assert isinstance(body["bets"], list)
        assert isinstance(body["passed_games"], list)
        assert "guardrails" in body


def test_grade_pretip_v10_totals_and_betting_ledger(tmp_path: Path) -> None:
    pretip_dir = tmp_path / "pretip"
    pretip_dir.mkdir(parents=True)
    g1: Dict[str, Any] = {
        "event_id": "401999001", "game_date": "2026-12-23", "home_team": "bos", "away_team": "okc",
        "pretip_locked": True, "state_at_freeze": "pre",
        "draftkings": {
            "available": True, "open_spread_home": 2.5, "close_spread_home": 3.5,
            "close_implied_home_prob": 0.60, "open_over_under": 218.0, "close_over_under": 220.5,
            "close_home_moneyline": -145, "close_away_moneyline": 125,
        },
        "kalshi": {"available": True, "pretip_home_prob": 0.61},
        "predictions": {
            "v10": {"win_prob_home": 0.68, "fair_spread_home": 6.5, "combined_missing_par": 3.0},
            "v10_market": {"win_prob_home": 0.65, "fair_spread_home": 6.0},
            "v6": {"win_prob_home": 0.66, "fair_spread_home": 5.5},
            "v6_market": {"win_prob_home": 0.64, "fair_spread_home": 5.0},
            "totals": {"predicted_total": 224.0, "market_hybrid_total": 221.5},
            "decision_tier_track_a": {"tier": "STRONG_74", "pick_side": "home", "pick_team": "BOS", "confidence": 0.68},
            "decision_tier_track_b": {"tier": "STRONG_74", "pick_side": "home", "pick_team": "BOS", "confidence": 0.65},
        },
    }
    (pretip_dir / "2026-12-23.json").write_text(json.dumps({"date": "2026-12-23", "games": {"401999001": g1}}), encoding="utf-8")
    scores = {"401999001": {"event_id": "401999001", "state": "post", "completed": True, "home": {"score": 118}, "away": {"score": 108}}}
    res = run_grade_pretip(
        season=2027, pretip_dir=pretip_dir,
        grades_path=tmp_path / "grades.jsonl", summary_path=tmp_path / "summary.json",
        scores_by_event=scores,
    )
    ledger = res["summary"]["betting_ledger"]
    assert ledger["totals_open_ge4pt"]["wins"] == 1
    assert ledger["totals_open_ge4pt"]["avg_clv_pts"] == pytest.approx(2.5, abs=1e-6)
    assert ledger["v10_market_ats_ge2pt"]["wins"] == 1
    assert ledger["v10_healthy_ml_ev"]["wins"] == 1
    assert ledger["combined"]["profit_units_1u"] > 2.0


def test_bet_card_service_pure_stdlib_subprocess_isolation() -> None:
    code = """
import sys
for mod in ('numpy', 'pandas', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle'):
    sys.modules[mod] = None
sys.path.insert(0, '.')
from api.shared.bet_card_service import evaluate_matchup_bet_signals
sigs, _ = evaluate_matchup_bet_signals(
    event_id='1', state='pre', status_detail='7pm', start_time=None,
    home_id='bos', away_id='okc', home_abbr='BOS', away_abbr='OKC',
    home_color='#007A33', away_color='#007AC1',
    v10_prob_home=0.65, v10_spread_home=5.5, v10m_prob_home=0.63, v10m_spread_home=5.0,
    sigma_margin=13.4, combined_missing_par=2.0,
    dk_open_spread=2.0, dk_close_spread=2.0, dk_home_ml=-125, dk_away_ml=105, dk_vig_pct=4.0,
    kalshi_prob_home=None,
    totals={'predicted_total': 226.0, 'open_ou': 220.0, 'market_ou': 221.0, 'sigma_total': 18.3, 'ref_crew_fta_resid': 0.2},
    props_oracle=None, decision_tier=None,
)
assert len(sigs) >= 2
print('PURE_STDLIB_BET_CARD_OK')
"""
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    assert "PURE_STDLIB_BET_CARD_OK" in proc.stdout
