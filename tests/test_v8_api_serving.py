"""End-to-end HoopsLab v8.0-frontier API serving, 1H/1Q, Live REGRESSION_BUY & pure-JSON tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest
from fastapi.testclient import TestClient

from api.app.config import get_settings
from api.app.main import create_app
from api.app.schemas import SlateResponse
from api.shared.contracts import (
    LiveCalculateRequest,
    LiveProbOutput,
    PredictionResponse,
    ScorecardResponse,
)
from api.shared.inference_v8_helpers import evaluate_live_regression_alert


@pytest.fixture(scope="module")
def client() -> TestClient:
    settings = get_settings()
    prev_offline = settings.live_offline_mode
    settings.live_offline_mode = True
    app = create_app()
    with TestClient(app) as tc:
        yield tc
    settings.live_offline_mode = prev_offline


def test_v8_pure_stdlib_runtime_isolation_subprocess() -> None:
    """Block sklearn/lightgbm/xgboost/pickle/numpy/pandas/scipy and score v8, v8_market, 1H/1Q & Live."""
    code = f"""
import sys
for banned in ("sklearn", "lightgbm", "xgboost", "pickle", "numpy", "pandas", "scipy"):
    sys.modules[banned] = None
sys.path.insert(0, {str(REPO_ROOT)!r})

from api.shared.contracts import LiveCalculateRequest, PredictionRequest
from api.shared.inference_service import get_inference_service
from api.shared.live_poller import calculate_live_win_prob

svc = get_inference_service()

# 1. RegSeason v8 explicit neutral antisymmetry + 1H/1Q + v8_context
r8_ab = svc.predict_matchup(
    PredictionRequest(home_team="bos", away_team="lal", mode="regseason", model_version="v8", neutral=True),
    disable_market=True,
)
r8_ba = svc.predict_matchup(
    PredictionRequest(home_team="lal", away_team="bos", mode="regseason", model_version="v8", neutral=True),
    disable_market=True,
)
assert r8_ab.model_version.startswith("nba_regseason_v8:")
assert abs((r8_ab.win_prob_home + r8_ba.win_prob_home) - 1.0) <= 1e-12
assert abs(r8_ab.fair_spread_home + r8_ba.fair_spread_home) <= 1e-12
assert abs(r8_ab.sigma_margin - r8_ba.sigma_margin) <= 1e-12
assert r8_ab.v8_context is not None and r8_ab.v8_context["west_to_east_tz_jetlag"] == 0.0

# 1H (v2 default / v1 compat) & 1Q neutral antisymmetry <= 1e-12 + even tie_prob_est
for seg_attr, pfx in (("first_half", ("nba_first_half_v2:", "nba_first_half_v1:")), ("first_quarter", ("nba_first_quarter_v1:",))):
    s_ab = getattr(r8_ab, seg_attr)
    s_ba = getattr(r8_ba, seg_attr)
    assert isinstance(s_ab, dict) and s_ab["model_version"].startswith(pfx)
    assert abs((s_ab["win_prob_home"] + s_ba["win_prob_home"]) - 1.0) <= 1e-12
    assert abs(s_ab["fair_margin_home"] + s_ba["fair_margin_home"]) <= 1e-12
    assert abs(s_ab["tie_prob_est"] - s_ba["tie_prob_est"]) <= 1e-12

# 2. RegSeason v8_market shock-gated blend neutral antisymmetry <= 1e-12
rm_ab = svc.predict_matchup(
    PredictionRequest(home_team="bos", away_team="okc", mode="regseason", model_version="v8_market", neutral=True),
    market_prob_override=0.63,
    game_date="2026-12-20",
)
rm_ba = svc.predict_matchup(
    PredictionRequest(home_team="okc", away_team="bos", mode="regseason", model_version="v8_market", neutral=True),
    market_prob_override=0.37,
    game_date="2026-12-20",
)
assert rm_ab.model_version.startswith("nba_regseason_v8_market:")
assert abs((rm_ab.win_prob_home + rm_ba.win_prob_home) - 1.0) <= 1e-12
assert abs(rm_ab.fair_spread_home + rm_ba.fair_spread_home) <= 1e-12
assert abs(rm_ab.sigma_margin - rm_ba.sigma_margin) <= 1e-12
assert rm_ab.v8_context["shock_gate_weight"] == rm_ba.v8_context["shock_gate_weight"]

# 3. Live 48m v3 + REGRESSION_BUY alert symmetry in pure stdlib
lv_h = calculate_live_win_prob(LiveCalculateRequest(
    pregame_spread_home=6.5, score_diff_home=-9.0, period=2, seconds_left_in_period=240.0,
    live_3pa_home=14, live_3p_pct_home=0.25, pre_3p_pct_home=0.37,
    live_3pa_away=12, live_3p_pct_away=0.60, pre_3p_pct_away=0.36,
    home_abbr="BOS", away_abbr="NYK",
))
lv_a = calculate_live_win_prob(LiveCalculateRequest(
    pregame_spread_home=-6.5, score_diff_home=9.0, period=2, seconds_left_in_period=240.0,
    live_3pa_home=12, live_3p_pct_home=0.60, pre_3p_pct_home=0.36,
    live_3pa_away=14, live_3p_pct_away=0.25, pre_3p_pct_away=0.37,
    home_abbr="NYK", away_abbr="BOS",
))
assert lv_h.model_tag.startswith("nba_live_48m_v3:")
assert abs((lv_h.win_prob_home + lv_a.win_prob_home) - 1.0) <= 1e-12
assert lv_h.regression_alert is not None and lv_a.regression_alert is not None
assert lv_h.regression_alert["tier"] == lv_a.regression_alert["tier"]
assert lv_h.regression_alert["edge_pp"] == lv_a.regression_alert["edge_pp"]

print("API_V8_PURE_STDLIB_ISOLATED_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "API_V8_PURE_STDLIB_ISOLATED_OK" in proc.stdout


def test_predictions_v8_first_half_quarter_v8_context_and_symmetry(client: TestClient) -> None:
    """Verify /api/predictions defaults to v8 and exposes 1H, 1Q, v8_context & <=1e-12 symmetry."""
    resp = client.post("/api/predictions", json={"home_team": "bos", "away_team": "lal", "mode": "regseason", "model_version": "v8"})
    assert resp.status_code == 200
    pred = PredictionResponse.model_validate(resp.json())
    assert pred.model_version.startswith("nba_regseason_v8:")

    # Additive 1H & 1Q payloads
    for attr, expected_pfx in (("first_half", ("nba_first_half_v2:", "nba_first_half_v1:")), ("first_quarter", ("nba_first_quarter_v1:",))):
        blk = getattr(pred, attr)
        assert isinstance(blk, dict)
        for k in (
            "win_prob_home", "win_prob_away", "fair_margin_home", "sigma_margin",
            "tie_prob_est", "tier", "pick_team", "model_version",
        ):
            assert k in blk
        assert blk["model_version"].startswith(expected_pfx)
        assert abs(blk["win_prob_home"] + blk["win_prob_away"] - 1.0) <= 1e-5
        assert 0.0 < blk["tie_prob_est"] < 0.15
        assert blk["tier"] in {"TRUST_80", "STRONG_74", "LEAN_66", "PASS"}
        assert blk["pick_team"] in {"BOS", "LAL"}

    # Additive v8_context payload
    ctx = pred.v8_context
    assert isinstance(ctx, dict)
    for k in (
        "clinched_seed_lock_diff", "playin_cutline_urgency_diff", "both_meaningless_net_diff",
        "home_churn_drtg", "away_churn_drtg", "departed_darko_70d_diff",
        "west_to_east_tz_jetlag", "shock_gate_weight", "nov_jan_ev_flag",
    ):
        assert k in ctx
    assert isinstance(ctx["nov_jan_ev_flag"], bool)

    # Neutral antisymmetry <= 1e-12 across v8, v8_market, first_half, first_quarter
    for ver in ("v8", "v8_market"):
        ab = PredictionResponse.model_validate(
            client.post("/api/predictions", json={"home_team": "bos", "away_team": "den", "mode": "regseason", "model_version": ver, "neutral": True}).json()
        )
        ba = PredictionResponse.model_validate(
            client.post("/api/predictions", json={"home_team": "den", "away_team": "bos", "mode": "regseason", "model_version": ver, "neutral": True}).json()
        )
        assert abs((ab.win_prob_home + ba.win_prob_home) - 1.0) <= 1e-12
        assert abs(ab.fair_spread_home + ba.fair_spread_home) <= 1e-12
        assert abs(ab.sigma_margin - ba.sigma_margin) <= 1e-12
        assert ab.first_half is not None and ba.first_half is not None
        assert abs((ab.first_half["win_prob_home"] + ba.first_half["win_prob_home"]) - 1.0) <= 1e-12
        assert ab.first_quarter is not None and ba.first_quarter is not None
        assert abs((ab.first_quarter["win_prob_home"] + ba.first_quarter["win_prob_home"]) - 1.0) <= 1e-12


def test_live_regression_buy_alert_triggers_and_symmetry(client: TestClient) -> None:
    """Verify /api/live/calculate returns REGRESSION_BUY / STRONG_LIVE_EDGE / WATCH / NONE with exact symmetry."""
    # 1. Direct classifier verification of all 4 tiers + symmetry
    buy_req_h = LiveCalculateRequest(
        pregame_spread_home=5.5, score_diff_home=-8.0, period=2, seconds_left_in_period=240.0,
        live_3pa_home=14, live_3p_pct_home=0.28, pre_3p_pct_home=0.37,
        live_3pa_away=12, live_3p_pct_away=0.58, pre_3p_pct_away=0.36,
        home_abbr="BOS", away_abbr="NYK",
    )
    buy_req_a = LiveCalculateRequest(
        pregame_spread_home=-5.5, score_diff_home=8.0, period=2, seconds_left_in_period=240.0,
        live_3pa_home=12, live_3p_pct_home=0.58, pre_3p_pct_home=0.36,
        live_3pa_away=14, live_3p_pct_away=0.28, pre_3p_pct_away=0.37,
        home_abbr="NYK", away_abbr="BOS",
    )
    al_h = evaluate_live_regression_alert(buy_req_h, 0.52, 0.42)
    al_a = evaluate_live_regression_alert(buy_req_a, 0.48, 0.58)
    assert al_h["tier"] == "REGRESSION_BUY" and al_a["tier"] == "REGRESSION_BUY"
    assert al_h["edge_side"] == "home" and al_a["edge_side"] == "away"
    assert al_h["edge_team"] == "BOS" and al_a["edge_team"] == "BOS"
    assert al_h["edge_pp"] == pytest.approx(10.0, abs=1e-9) and al_a["edge_pp"] == pytest.approx(10.0, abs=1e-9)
    assert al_h["is_trailing_fav"] is True and al_h["opp_hot_shooting"] is True
    assert al_h["expected_oot_edge_pp"] == pytest.approx(12.58, abs=1e-2)

    assert evaluate_live_regression_alert(buy_req_h.model_copy(update={"live_3p_pct_away": 0.35}), 0.52, 0.43)["tier"] == "STRONG_LIVE_EDGE"
    assert evaluate_live_regression_alert(buy_req_h.model_copy(update={"live_3p_pct_away": 0.35}), 0.50, 0.45)["tier"] == "WATCH"
    assert evaluate_live_regression_alert(buy_req_h.model_copy(update={"period": 4}), 0.52, 0.40)["tier"] == "NONE"
    assert evaluate_live_regression_alert(buy_req_h.model_copy(update={"period": 1, "seconds_left_in_period": 720.0}), 0.65, 0.50)["tier"] == "NONE"

    # 2. Live HTTP endpoint /api/live/calculate end-to-end trigger & symmetry
    payload_h = {
        "pregame_spread_home": 8.5, "score_diff_home": -12.0, "period": 2, "seconds_left_in_period": 300.0,
        "live_3pa_home": 14, "live_3p_pct_home": 0.22, "pre_3p_pct_home": 0.37,
        "live_3pa_away": 12, "live_3p_pct_away": 0.62, "pre_3p_pct_away": 0.36,
        "home_abbr": "OKC", "away_abbr": "WAS",
    }
    payload_a = {
        "pregame_spread_home": -8.5, "score_diff_home": 12.0, "period": 2, "seconds_left_in_period": 300.0,
        "live_3pa_home": 12, "live_3p_pct_home": 0.62, "pre_3p_pct_home": 0.36,
        "live_3pa_away": 14, "live_3p_pct_away": 0.22, "pre_3p_pct_away": 0.37,
        "home_abbr": "WAS", "away_abbr": "OKC",
    }
    out_h = LiveProbOutput.model_validate(client.post("/api/live/calculate", json=payload_h).json())
    out_a = LiveProbOutput.model_validate(client.post("/api/live/calculate", json=payload_a).json())
    assert out_h.model_tag.startswith("nba_live_48m_v3:")
    assert out_h.regression_alert is not None and out_a.regression_alert is not None
    assert out_h.regression_alert["tier"] == "REGRESSION_BUY"
    assert out_a.regression_alert["tier"] == "REGRESSION_BUY"
    assert out_h.regression_alert["edge_side"] == "home" and out_a.regression_alert["edge_side"] == "away"
    assert out_h.regression_alert["edge_team"] == "OKC" and out_a.regression_alert["edge_team"] == "OKC"
    assert abs(out_h.regression_alert["edge_pp"] - out_a.regression_alert["edge_pp"]) <= 1e-12


def test_arena_v8_ladders_period_models_live_arb_ev_pockets_and_nonlinear_audit(client: TestClient) -> None:
    """Verify GET /api/arena exposes v8/v8_market, 1H/1Q, Live Arb, EV Pockets, Nonlinear Audit & Backtest."""
    resp = client.get("/api/arena")
    assert resp.status_code == 200
    arena = resp.json()

    assert arena["active_champions"]["regseason"] in {"regseason_v10", "regseason_v8"}
    assert arena["active_champions"]["regseason_market"] in {"regseason_v10_market", "regseason_v8_market"}
    assert arena["active_champions"]["playoffs"] in {"playoffs_v5", "playoffs_v4"}
    assert arena["active_champions"]["live_48m"] == "live_48m_v3"
    assert arena["active_champions"]["first_half"] in {"first_half_v2", "first_half_v1"}
    assert arena["active_champions"]["first_quarter"] == "first_quarter_v1"
    rs_vers = [v["id"] for v in arena["available_versions"]["regseason"]]
    for expected_v in ("v8", "v8_market", "v7", "v7_market", "v6", "v6_market", "v5", "v4", "v3", "v2", "v1"):
        assert expected_v in rs_vers
    assert arena["available_versions"]["regseason"][0]["is_default"] is True

    rs_by_k = {r["key"]: r for r in arena["regseason_ladder"]}
    assert "v8" in rs_by_k and "v8_market" in rs_by_k
    assert rs_by_k["v8"]["pooled_ll"] == pytest.approx(0.6006, abs=0.0002)
    assert rs_by_k["v8"]["games_correct"] == 5175 and rs_by_k["v8"]["games_total"] == 7644
    assert rs_by_k["v8_market"]["pooled_ll"] == pytest.approx(0.5938, abs=0.0002)
    assert rs_by_k["v8_market"]["games_correct"] == 5214 and rs_by_k["v8_market"]["games_total"] == 7643

    # Dedicated 1H & 1Q period_models_ladder
    pm = {r["key"]: r for r in arena["period_models_ladder"]}
    assert {"first_half_v1", "first_half_scaled_v7", "first_quarter_v1", "first_quarter_scaled_v7"} <= set(pm.keys())
    assert pm["first_half_v1"]["delta_wins_vs_scaled_v7"] == 35
    assert pm["first_half_v1"]["trust_80_acc_pct"] == pytest.approx(82.62, abs=0.1)
    assert pm["first_quarter_v1"]["delta_wins_vs_scaled_v7"] == 25
    assert pm["first_quarter_v1"]["trust_80_acc_pct"] == pytest.approx(82.35, abs=0.1)

    # Live Q1-Q3 REGRESSION_BUY arbitrage audit
    arb = arena["live_regression_arb"]
    assert arb["champion_model"] == "live_48m_v3"
    assert arb["headline"]["realized_edge_pp"] == pytest.approx(12.58, abs=0.05)
    assert arb["headline"]["n_games"] == 767
    assert len(arb["tiers"]) == 3

    # Nov-Jan healthy +EV market pockets
    ev = arena["market_ev_pockets"]
    assert ev["headline"]["fair_ev_roi_pct"] == pytest.approx(14.62, abs=0.1)
    assert len(ev["pockets"]) >= 4

    # Honest nonlinear reject audit
    nl = arena["nonlinear_reject_audit"]
    assert len(nl["paradigms"]) == 3
    assert all(p["verdict"] == "REJECT" and p["promoted"] is False for p in nl["paradigms"])

    # Backtest matrix includes v8 and v8_market
    bt = arena["backtest_2025_2027"]
    assert "v8" in bt["models"] and "v8_market" in bt["models"]
    for sk in ("season_2025", "season_2026", "season_2027", "combined_2025_2027", "pooled_2021_2027"):
        assert "v8" in bt["splits"][sk] and "v8_market" in bt["splits"][sk]


def test_slate_manifest_21_artifacts_scorecard_and_v8_local_team_stats(client: TestClient) -> None:
    """Verify /api/predictions/slate (v8 + 1H/1Q), 21-artifact manifest, scorecard & v8 local_team_stats."""
    sl_r = client.get("/api/predictions/slate?model_version=v8")
    assert sl_r.status_code == 200
    slate = SlateResponse.model_validate(sl_r.json())
    assert slate.count == len(slate.games)
    for g in slate.games:
        if g.state == "pre":
            assert g.model_version.startswith("nba_regseason_v8:")
            assert g.first_half_prob_home is not None and 0.0 < g.first_half_prob_home < 1.0
            assert g.first_half_margin_home is not None
            assert g.first_half_tier in {"TRUST_80", "STRONG_74", "LEAN_66", "PASS"}
            assert g.first_quarter_prob_home is not None and 0.0 < g.first_quarter_prob_home < 1.0
            assert g.first_quarter_margin_home is not None

    sc = ScorecardResponse.model_validate(client.get("/api/forward/scorecard").json())
    assert sc.integrity.get("v8_frontier_promoted") is True

    # Manifest covers all v8+ frozen artifacts (all_versions >= 20 + 1 decision_tree_80)
    manifest = json.loads((REPO_ROOT / "data" / "models" / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["all_versions"]) >= 20
    assert "decision_tree_80" in manifest
    assert manifest["models"]["regseason"]["path"] in {"regseason_v10.json", "regseason_v8.json"}
    assert manifest["models"]["regseason_market"]["path"] in {"regseason_v10_market.json", "regseason_v8_market.json"}
    assert manifest["models"]["playoffs"]["path"] in {"playoffs_v5.json", "playoffs_v4.json"}
    assert manifest["models"]["live_48m"]["path"] == "live_48m_v3.json"
    assert manifest["models"]["first_half"]["path"] in {"first_half_v2.json", "first_half_v1.json"}
    assert manifest["models"]["first_quarter"]["path"] == "first_quarter_v1.json"

    # local_team_stats has v8a, v8b, v8c, 1h_1q exporters applied and key fields populated
    lts = json.loads((REPO_ROOT / "data" / "local_team_stats.json").read_text(encoding="utf-8"))
    for exp_tag in ("v7a", "v7b", "v8a", "v8b", "v8c", "1h_1q"):
        assert exp_tag in lts.get("exporters_applied", []), f"Missing exporter {exp_tag}"
    sample_t = lts["teams"]["bos"]
    for fk in (
        "clinched_seed_lock", "playin_cutline_urgency", "no_stakes_inv", "net_pit",
        "churn_adj_drtg", "departed_darko_70d", "roster_churn_l1", "trade_churn_l1",
        "body_tz", "darko_start5_net", "adj_1h_net", "adj_1q_3reg_net",
        "first_half_minus_full_3reg_net", "first_qtr_minus_full_net",
    ):
        assert fk in sample_t, f"Missing {fk} in local_team_stats['teams']['bos']"
