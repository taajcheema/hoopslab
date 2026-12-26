"""End-to-end HoopsLab v10.0-alpha API serving, Totals O/U, 2H Halftime, Props Oracle & pure-JSON tests."""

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
    PredictionResponse,
    ScorecardResponse,
    SecondHalfResponse,
    SeriesPredictResponse,
)


@pytest.fixture(scope="module")
def client() -> TestClient:
    settings = get_settings()
    prev_offline = settings.live_offline_mode
    settings.live_offline_mode = True
    app = create_app()
    with TestClient(app) as tc:
        yield tc
    settings.live_offline_mode = prev_offline


def test_v10_pure_stdlib_runtime_isolation_subprocess() -> None:
    """Block sklearn/lightgbm/xgboost/pickle/numpy/pandas/scipy and score ALL 7 v10 pure-JSON models."""
    code = f"""
import sys
for banned in ("sklearn", "lightgbm", "xgboost", "pickle", "numpy", "pandas", "scipy"):
    sys.modules[banned] = None
sys.path.insert(0, {str(REPO_ROOT)!r})

from api.shared.contracts import PredictionRequest, SecondHalfRequest
from api.shared.inference_service import get_inference_service

svc = get_inference_service()

# 1. RegSeason v10 default neutral odd symmetry + 1H v2 + Totals EVEN symmetry + qSQ + Props
r10_ab = svc.predict_matchup(
    PredictionRequest(
        home_team="bos", away_team="okc", mode="regseason", neutral=True,
        market_ou=228.5, open_ou=226.5, officials=["Scott Foster", "Karl Lane"],
    ),
    disable_market=True,
)
r10_ba = svc.predict_matchup(
    PredictionRequest(
        home_team="okc", away_team="bos", mode="regseason", neutral=True,
        market_ou=228.5, open_ou=226.5, officials=["Scott Foster", "Karl Lane"],
    ),
    disable_market=True,
)
assert r10_ab.model_version.startswith("nba_regseason_v10:")
assert abs((r10_ab.win_prob_home + r10_ba.win_prob_home) - 1.0) <= 1e-12
assert abs(r10_ab.fair_spread_home + r10_ba.fair_spread_home) <= 1e-12
assert abs(r10_ab.sigma_margin - r10_ba.sigma_margin) <= 1e-12
assert r10_ab.first_half is not None and r10_ab.first_half["model_version"].startswith("nba_first_half_v2:")
assert abs((r10_ab.first_half["win_prob_home"] + r10_ba.first_half["win_prob_home"]) - 1.0) <= 1e-12
assert r10_ab.totals is not None and r10_ba.totals is not None
assert r10_ab.totals["model_version"].startswith("nba_totals_v1:")
assert abs(r10_ab.totals["predicted_total"] - r10_ba.totals["predicted_total"]) <= 1e-12
assert abs(r10_ab.totals["market_hybrid_total"] - r10_ba.totals["market_hybrid_total"]) <= 1e-12
assert abs(r10_ab.totals["over_prob"] - r10_ba.totals["over_prob"]) <= 1e-12
assert r10_ab.qsq_profile is not None and r10_ab.qsq_profile["home_return_circadian_net"] == 0.0
assert r10_ab.props_oracle is not None

# 2. RegSeason v10_market shock-gated blend neutral symmetry <= 1e-12
rm_ab = svc.predict_matchup(
    PredictionRequest(home_team="bos", away_team="den", mode="regseason", model_version="v10_market", neutral=True),
    market_prob_override=0.61, game_date="2026-12-21",
)
rm_ba = svc.predict_matchup(
    PredictionRequest(home_team="den", away_team="bos", mode="regseason", model_version="v10_market", neutral=True),
    market_prob_override=0.39, game_date="2026-12-21",
)
assert rm_ab.model_version.startswith("nba_regseason_v10_market:")
assert abs((rm_ab.win_prob_home + rm_ba.win_prob_home) - 1.0) <= 1e-12
assert abs(rm_ab.fair_spread_home + rm_ba.fair_spread_home) <= 1e-12

# 3. Playoffs v5 default neutral symmetry <= 1e-12
po_ab = svc.predict_matchup(
    PredictionRequest(home_team="okc", away_team="bos", mode="playoffs", neutral=True, series_prev_qsq_3p_luck_fb_diff=4.2),
    disable_market=True,
)
po_ba = svc.predict_matchup(
    PredictionRequest(home_team="bos", away_team="okc", mode="playoffs", neutral=True, series_prev_qsq_3p_luck_fb_diff=-4.2),
    disable_market=True,
)
assert po_ab.model_version.startswith("nba_playoffs_v5:")
assert abs((po_ab.win_prob_home + po_ba.win_prob_home) - 1.0) <= 1e-12
assert abs(po_ab.fair_spread_home + po_ba.fair_spread_home) <= 1e-12

# 4. Second Half 2H v1 exact ODD neutral symmetry <= 1e-12
sh_ab = svc.predict_second_half(SecondHalfRequest(
    home_team="bos", away_team="lal", margin_1h=9.0, neutral=True,
    ht_3p_luck_diff=2.5, ht_xefg_qual_diff=0.04, ht_orb_diff=3.0,
    ht_q3_poss_home=1.0, ht_ft_luck_diff=1.5, ht_foul_trouble_diff=-1.2,
))
sh_ba = svc.predict_second_half(SecondHalfRequest(
    home_team="lal", away_team="bos", margin_1h=-9.0, neutral=True,
    ht_3p_luck_diff=-2.5, ht_xefg_qual_diff=-0.04, ht_orb_diff=-3.0,
    ht_q3_poss_home=-1.0, ht_ft_luck_diff=-1.5, ht_foul_trouble_diff=1.2,
))
assert sh_ab.model_version.startswith("nba_second_half_v1:")
assert abs((sh_ab.win_prob_2h_home + sh_ba.win_prob_2h_home) - 1.0) <= 1e-12
assert abs(sh_ab.fair_margin_2h_home + sh_ba.fair_margin_2h_home) <= 1e-12
assert abs(sh_ab.tie_prob_2h - sh_ba.tie_prob_2h) <= 1e-12
assert abs((sh_ab.full_game_win_prob_home + sh_ba.full_game_win_prob_home) - 1.0) <= 1e-12
assert abs(sh_ab.full_game_fair_margin_home + sh_ba.full_game_fair_margin_home) <= 1e-12

print("API_V10_PURE_STDLIB_ISOLATED_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "API_V10_PURE_STDLIB_ISOLATED_OK" in proc.stdout


def test_predictions_v10_totals_qsq_props_and_symmetries(client: TestClient) -> None:
    """Verify POST /api/predictions defaults to v10 + first_half_v2 + totals + qsq_profile + props_oracle."""
    resp = client.post(
        "/api/predictions",
        json={
            "home_team": "cha", "away_team": "phi", "mode": "regseason",
            "market_ou": 225.5, "open_ou": 224.0, "officials": ["Scott Foster", "Karl Lane"],
        },
    )
    assert resp.status_code == 200
    pred = PredictionResponse.model_validate(resp.json())
    assert pred.model_version.startswith("nba_regseason_v10:")
    assert pred.first_half is not None and pred.first_half["model_version"].startswith("nba_first_half_v2:")

    # Totals O/U contract
    tot = pred.totals
    assert isinstance(tot, dict)
    for k in (
        "predicted_total", "sigma_total", "market_ou", "open_ou", "market_hybrid_total",
        "over_prob", "under_prob", "edge_vs_market", "ou_pick", "ou_tier",
        "ref_crew_fta_resid", "model_version",
    ):
        assert k in tot, f"Missing totals key {k}"
    assert 180.0 < tot["predicted_total"] < 270.0
    assert tot["market_ou"] == pytest.approx(225.5, abs=1e-2)
    assert tot["open_ou"] == pytest.approx(224.0, abs=1e-2)
    assert tot["market_hybrid_total"] is not None
    assert abs((tot["over_prob"] + tot["under_prob"]) - 1.0) <= 1e-4
    assert tot["ou_pick"] in {"OVER", "UNDER", "PASS"}
    assert tot["ou_tier"] in {"STRONG_OVER", "LEAN_OVER", "STRONG_UNDER", "LEAN_UNDER", "PASS"}
    assert tot["model_version"].startswith("nba_totals_v1:")

    # qSQ profile contract
    qsq = pred.qsq_profile
    assert isinstance(qsq, dict)
    for k in (
        "home_qsq_off_pps", "away_qsq_off_pps", "home_qsq_def_pps", "away_qsq_def_pps",
        "home_qsq_net", "away_qsq_net", "qsq_rim_collision", "home_return_circadian_net", "source",
    ):
        assert k in qsq, f"Missing qsq_profile key {k}"
    assert 0.85 < qsq["home_qsq_off_pps"] < 1.35

    # Props oracle contract
    po = pred.props_oracle
    assert isinstance(po, dict)
    for k in (
        "available", "props_count", "props_par_adjustment_pts", "props_implied_total_signal",
        "soft_scratches", "minutes_restrictions", "usage_bumps",
    ):
        assert k in po, f"Missing props_oracle key {k}"

    # Verify a real game from latest_player_props.json surfaces available=True & props_count>0
    props_path = REPO_ROOT / "data" / "snapshots" / "2027" / "latest_player_props.json"
    if props_path.is_file():
        snap = json.loads(props_path.read_text(encoding="utf-8"))
        glist = snap.get("games_list") or list((snap.get("games") or {}).values())
        ok_g = next((g for g in glist if isinstance(g, dict) and int(g.get("deduped_props_count", 0) or 0) > 0), None)
        if ok_g:
            pr = PredictionResponse.model_validate(
                client.post("/api/predictions", json={"home_team": ok_g["home_team"], "away_team": ok_g["away_team"]}).json()
            )
            assert pr.props_oracle is not None and pr.props_oracle["available"] is True
            assert pr.props_oracle["props_count"] > 0

    # Neutral Totals EVEN symmetry <= 1e-12 & v10 / v10_market ODD symmetry <= 1e-12
    for ver in ("v10", "v10_market"):
        ab = PredictionResponse.model_validate(
            client.post("/api/predictions", json={
                "home_team": "bos", "away_team": "den", "mode": "regseason",
                "model_version": ver, "neutral": True, "market_ou": 227.5, "open_ou": 226.0,
            }).json()
        )
        ba = PredictionResponse.model_validate(
            client.post("/api/predictions", json={
                "home_team": "den", "away_team": "bos", "mode": "regseason",
                "model_version": ver, "neutral": True, "market_ou": 227.5, "open_ou": 226.0,
            }).json()
        )
        assert abs((ab.win_prob_home + ba.win_prob_home) - 1.0) <= 1e-12
        assert abs(ab.fair_spread_home + ba.fair_spread_home) <= 1e-12
        assert ab.totals is not None and ba.totals is not None
        assert abs(ab.totals["predicted_total"] - ba.totals["predicted_total"]) <= 1e-12
        assert abs(ab.totals["market_hybrid_total"] - ba.totals["market_hybrid_total"]) <= 1e-12


def test_second_half_endpoint_symmetry_directionality_and_live_attachment(client: TestClient) -> None:
    """Verify POST /api/live/second-half contract, <=1e-12 ODD symmetry, and live poller 2H attachment."""
    sh_ab = SecondHalfResponse.model_validate(
        client.post("/api/live/second-half", json={
            "home_team": "okc", "away_team": "nyk", "margin_1h": 12.0, "neutral": True,
            "ht_3p_luck_diff": 3.0, "ht_xefg_qual_diff": 0.05, "ht_orb_diff": 2.0,
            "ht_q3_poss_home": 1.0, "ht_ft_luck_diff": 1.0, "ht_foul_trouble_diff": -1.5,
        }).json()
    )
    sh_ba = SecondHalfResponse.model_validate(
        client.post("/api/live/second-half", json={
            "home_team": "nyk", "away_team": "okc", "margin_1h": -12.0, "neutral": True,
            "ht_3p_luck_diff": -3.0, "ht_xefg_qual_diff": -0.05, "ht_orb_diff": -2.0,
            "ht_q3_poss_home": -1.0, "ht_ft_luck_diff": -1.0, "ht_foul_trouble_diff": 1.5,
        }).json()
    )
    assert sh_ab.model_version.startswith("nba_second_half_v1:")
    assert abs((sh_ab.win_prob_2h_home + sh_ba.win_prob_2h_home) - 1.0) <= 1e-12
    assert abs(sh_ab.fair_margin_2h_home + sh_ba.fair_margin_2h_home) <= 1e-12
    assert abs(sh_ab.tie_prob_2h - sh_ba.tie_prob_2h) <= 1e-12
    assert abs((sh_ab.full_game_win_prob_home + sh_ba.full_game_win_prob_home) - 1.0) <= 1e-12
    assert abs(sh_ab.full_game_fair_margin_home + sh_ba.full_game_fair_margin_home) <= 1e-12
    assert sh_ab.tier_2h in {"TRUST_80", "STRONG_74", "LEAN_66", "PASS"}
    assert sh_ab.pick_2h_team in {"OKC", "NYK"}

    # Rubber-band & full-game directionality
    sh_even = SecondHalfResponse.model_validate(
        client.post("/api/live/second-half", json={"home_team": "bos", "away_team": "lal", "margin_1h": 0.0}).json()
    )
    sh_up18 = SecondHalfResponse.model_validate(
        client.post("/api/live/second-half", json={"home_team": "bos", "away_team": "lal", "margin_1h": 18.0}).json()
    )
    assert sh_up18.full_game_win_prob_home > sh_even.full_game_win_prob_home + 0.15
    assert sh_up18.full_game_win_prob_home > 0.90
    assert sh_up18.fair_margin_2h_home < sh_even.fair_margin_2h_home

    # LivePoller attaches `second_half` dict when period >= 2
    from api.shared.live_poller import LivePollerService

    poller = LivePollerService()
    poller.get_raw_scoreboard = lambda force_refresh=False: {  # type: ignore[method-assign]
        "events": [{
            "id": "401999001", "date": "2026-12-21T00:00Z", "season": {"type": 2},
            "competitions": [{
                "status": {"period": 2, "displayClock": "0:00", "type": {"state": "in", "shortDetail": "Halftime"}},
                "competitors": [
                    {"homeAway": "home", "score": "62", "linescores": [{"value": 30}, {"value": 32}], "team": {"id": "2", "abbreviation": "BOS"}, "statistics": [{"name": "3PT", "displayValue": "9-18"}]},
                    {"homeAway": "away", "score": "51", "linescores": [{"value": 25}, {"value": 26}], "team": {"id": "13", "abbreviation": "LAL"}, "statistics": [{"name": "3PT", "displayValue": "4-17"}]},
                ],
            }],
        }]
    }
    rows = poller.get_live_games()
    assert len(rows) == 1 and isinstance(rows[0].second_half, dict)
    assert rows[0].second_half["model_version"].startswith("nba_second_half_v1:")
    assert 0.0 < rows[0].second_half["full_game_win_prob_home"] < 1.0


def test_series_playoffs_v5_slate_arena_manifest_28_and_v10_team_stats(client: TestClient) -> None:
    """Verify Playoffs v5 default, Slate v10/Totals/Props fields, Arena v10 ladders, 28-artifact manifest & team stats."""
    # 1. Series predictor defaults to playoffs_v5 and supports explicit v5..v1
    s5 = SeriesPredictResponse.model_validate(
        client.post("/api/series/predict", json={"higher_seed": "okc", "lower_seed": "den"}).json()
    )
    assert s5.model_version.startswith("nba_playoffs_v5:")
    assert abs(s5.series_win_prob_higher + s5.series_win_prob_lower - 1.0) <= 1e-12
    assert abs(sum(s5.length_probs.values()) - 1.0) <= 1e-12
    assert isinstance(s5.decision_tier, dict) and s5.decision_tier["track"] == "playoff_series"
    for ver, pfx in (("v5", "nba_playoffs_v5:"), ("v4", "nba_playoffs_v4:"), ("v1", "nba_playoffs_v1:")):
        sv = SeriesPredictResponse.model_validate(
            client.post("/api/series/predict", json={"higher_seed": "bos", "lower_seed": "nyk", "model_version": ver}).json()
        )
        assert sv.model_version.startswith(pfx)

    # 2. Slate defaults to v10 on pre games & exposes Totals + Props columns
    slate = SlateResponse.model_validate(client.get("/api/predictions/slate").json())
    assert slate.count == len(slate.games)
    for g in slate.games:
        assert g.predicted_total is not None and 180.0 < g.predicted_total < 270.0
        assert g.ou_pick in {"OVER", "UNDER", "PASS"}
        assert isinstance(g.props_soft_scratch_count, int)
        assert isinstance(g.props_restriction_count, int)
        if g.state == "pre":
            assert g.model_version.startswith("nba_regseason_v10:")

    # 3. Arena exposes all 9 champions, v10/v10_market, playoffs_v5, 2H, 1H v2, totals_ladder & props_oracle_summary
    arena = client.get("/api/arena").json()
    assert arena["active_champions"] == {
        "regseason": "regseason_v10",
        "regseason_market": "regseason_v10_market",
        "playoffs": "playoffs_v5",
        "live_48m": "live_48m_v3",
        "first_half": "first_half_v2",
        "first_quarter": "first_quarter_v1",
        "second_half": "second_half_v1",
        "totals": "totals_v1",
        "totals_market": "totals_v1_market",
    }
    rs_vers = [v["id"] for v in arena["available_versions"]["regseason"]]
    assert rs_vers == ["v10", "v10_market", "v8", "v8_market", "v7", "v7_market", "v6", "v6_market", "v5", "v4", "v3", "v2", "v1"]
    po_vers = [v["id"] for v in arena["available_versions"]["playoffs"]]
    assert po_vers == ["playoffs_v5", "playoffs_v4", "playoffs_v3", "playoffs_v2", "playoffs_v1"]

    rs_k = {r["key"]: r for r in arena["regseason_ladder"]}
    assert rs_k["v10"]["pooled_ll"] == pytest.approx(0.6001, abs=0.0002)
    assert rs_k["v10_market"]["pooled_ll"] == pytest.approx(0.5934, abs=0.0002)

    po_k = {r["key"]: r for r in arena["playoffs_ladder"]}
    assert po_k["playoffs_v5"]["pooled_ll"] == pytest.approx(0.6238, abs=0.0002)
    assert po_k["playoffs_v5"]["series_ll"] == pytest.approx(0.5255, abs=0.0002)

    pm_k = {r["key"]: r for r in arena["period_models_ladder"]}
    assert {"second_half_v1", "first_half_v2", "first_half_v1", "first_quarter_v1"} <= set(pm_k.keys())
    assert pm_k["second_half_v1"]["delta_wins_vs_scaled_v8"] == 222
    assert pm_k["second_half_v1"]["delta_bps_vs_scaled_v8"] == pytest.approx(-205.26, abs=0.1)

    tot_k = {r["key"]: r for r in arena["totals_ladder"]}
    assert {"totals_v1_market", "totals_v1", "vegas_closing_ou"} <= set(tot_k.keys())
    assert tot_k["totals_v1_market"]["pooled_mae"] < tot_k["vegas_closing_ou"]["pooled_mae"]
    assert tot_k["totals_v1"]["ou_vs_opening_ge5_hit_pct"] == pytest.approx(60.55, abs=0.15)
    assert tot_k["totals_v1"]["ou_vs_opening_ge5_roi_pct"] == pytest.approx(15.59, abs=0.15)

    assert isinstance(arena["props_oracle_summary"], dict)
    assert "games_count" in arena["props_oracle_summary"]
    bt = arena["backtest_2025_2027"]
    assert "v10" in bt["models"] and "v10_market" in bt["models"]

    # 4. Manifest covers ALL 28 frozen artifacts (27 all_versions + 1 decision_tree_80)
    manifest = json.loads((REPO_ROOT / "data" / "models" / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["all_versions"]) == 27
    assert "decision_tree_80" in manifest
    assert manifest["models"]["regseason"]["path"] == "regseason_v10.json"
    assert manifest["models"]["regseason_market"]["path"] == "regseason_v10_market.json"
    assert manifest["models"]["playoffs"]["path"] == "playoffs_v5.json"
    assert manifest["models"]["first_half"]["path"] == "first_half_v2.json"
    assert manifest["models"]["second_half"]["path"] == "second_half_v1.json"
    assert manifest["models"]["totals"]["path"] == "totals_v1.json"
    assert manifest["models"]["totals_market"]["path"] == "totals_v1_market.json"

    sc = ScorecardResponse.model_validate(client.get("/api/forward/scorecard").json())
    assert sc.integrity.get("v10_frontier_promoted") is True

    lts = json.loads((REPO_ROOT / "data" / "local_team_stats.json").read_text(encoding="utf-8"))
    for tag in ("qsq_v10", "2h_v1", "totals_v10"):
        assert tag in lts.get("exporters_applied", []), f"Missing exporter {tag}"
    bos = lts["teams"]["bos"]
    for fk in ("qsq_off_pps", "qsq_ng_zreg_drtg", "qsq_trans_net", "adj_2h_3reg_net", "fast_2h_net_delta", "totals_v10"):
        assert fk in bos, f"Missing {fk} in local_team_stats['teams']['bos']"
