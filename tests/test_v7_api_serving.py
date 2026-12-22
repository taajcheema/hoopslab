"""End-to-end API serving, pure-JSON isolation, Decision-Tree v2 & v7 pipeline tests."""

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
    SeriesPredictResponse,
)
from api.shared.decision_tier_helpers import evaluate_game_decision_tier_v7
from ml.decision_rules import DEFAULT_DECISION_RULES_PATH, load_decision_rules


@pytest.fixture(scope="module")
def client() -> TestClient:
    settings = get_settings()
    prev_offline = settings.live_offline_mode
    settings.live_offline_mode = True
    app = create_app()
    with TestClient(app) as tc:
        yield tc
    settings.live_offline_mode = prev_offline


def test_v7_api_pure_json_runtime_isolation_subprocess() -> None:
    """Block sklearn/lightgbm/xgboost/pickle/numpy/pandas in sys.modules and score v7, v7_market & playoffs_v4."""
    code = f"""
import sys
for banned in ("sklearn", "lightgbm", "xgboost", "pickle", "numpy", "pandas", "scipy"):
    sys.modules[banned] = None
sys.path.insert(0, {str(REPO_ROOT)!r})

from api.shared.contracts import PredictionRequest
from api.shared.inference_service import get_inference_service

svc = get_inference_service()

# 1. RegSeason v7 neutral symmetry + dynamic sigma_i
r7_ab = svc.predict_matchup(PredictionRequest(home_team="bos", away_team="okc", mode="regseason", model_version="v7", neutral=True), disable_market=True)
r7_ba = svc.predict_matchup(PredictionRequest(home_team="okc", away_team="bos", mode="regseason", model_version="v7", neutral=True), disable_market=True)
assert r7_ab.model_version.startswith("nba_regseason_v7:")
assert abs((r7_ab.win_prob_home + r7_ba.win_prob_home) - 1.0) <= 1e-12
assert abs(r7_ab.fair_spread_home + r7_ba.fair_spread_home) <= 1e-12
assert abs(r7_ab.sigma_margin - r7_ba.sigma_margin) <= 1e-12
assert r7_ab.sigma_band_68 is not None and len(r7_ab.sigma_band_68) == 2
assert r7_ab.four_factors_mov is not None and r7_ab.darko_replacement is not None

# 2. RegSeason v7_market neutral symmetry
rm_ab = svc.predict_matchup(PredictionRequest(home_team="bos", away_team="okc", mode="regseason", model_version="v7_market", neutral=True), market_prob_override=0.62)
rm_ba = svc.predict_matchup(PredictionRequest(home_team="okc", away_team="bos", mode="regseason", model_version="v7_market", neutral=True), market_prob_override=0.38)
assert rm_ab.model_version.startswith("nba_regseason_v7_market:")
assert abs((rm_ab.win_prob_home + rm_ba.win_prob_home) - 1.0) <= 1e-12
assert abs(rm_ab.sigma_margin - rm_ba.sigma_margin) <= 1e-12

# 3. Playoffs v4 neutral symmetry
rp_ab = svc.predict_matchup(PredictionRequest(home_team="bos", away_team="den", mode="playoffs", model_version="v4", neutral=True), disable_market=True)
rp_ba = svc.predict_matchup(PredictionRequest(home_team="den", away_team="bos", mode="playoffs", model_version="v4", neutral=True), disable_market=True)
assert rp_ab.model_version.startswith("nba_playoffs_v4:")
assert abs((rp_ab.win_prob_home + rp_ba.win_prob_home) - 1.0) <= 1e-12
assert abs(rp_ab.fair_spread_home + rp_ba.fair_spread_home) <= 1e-12

print("API_V7_PURE_JSON_ISOLATED_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "API_V7_PURE_JSON_ISOLATED_OK" in proc.stdout


def test_predictions_v7_cards_sigma_and_neutral_symmetry(client: TestClient) -> None:
    """Verify /api/predictions exposes v7 explicit serving, dynamic sigma_i, Four-Factors MOV & DARKO cards."""
    r1 = client.post("/api/predictions", json={"home_team": "bos", "away_team": "okc", "mode": "regseason", "model_version": "v7"})
    assert r1.status_code == 200
    p1 = PredictionResponse.model_validate(r1.json())
    assert p1.model_version.startswith("nba_regseason_v7:")
    assert p1.sigma_band_68 is not None and len(p1.sigma_band_68) == 2
    assert p1.sigma_band_68[0] == pytest.approx(round(p1.fair_spread_home - p1.sigma_margin, 2), abs=0.02)
    assert p1.sigma_band_68[1] == pytest.approx(round(p1.fair_spread_home + p1.sigma_margin, 2), abs=0.02)
    assert p1.sigma_ratio == pytest.approx(round(p1.sigma_margin / 13.52, 4), abs=1e-3)

    # Dynamic heteroscedastic sigma_i varies across matchups with different pace/3PA/volatility
    r2 = client.post("/api/predictions", json={"home_team": "mia", "away_team": "orl", "mode": "regseason"})
    p2 = PredictionResponse.model_validate(r2.json())
    assert p1.sigma_margin != p2.sigma_margin

    # Four-Factors Skill-MOV card contract
    ff = p1.four_factors_mov
    assert isinstance(ff, dict)
    for k in (
        "home_ff_skill_mov", "away_ff_skill_mov", "ff_skill_mov_diff",
        "home_non_gt_ortg", "away_non_gt_ortg", "home_luck_resid", "away_luck_resid",
        "thesis_weights_pct", "home_factors", "away_factors",
    ):
        assert k in ff
    tw = ff["thesis_weights_pct"]
    assert abs(sum(float(tw[k]) for k in ("efg", "tov", "orb", "ftf")) - 100.0) <= 0.5

    # DARKO 240-min dynamic replacement card contract & B2B Q-sit prob response
    dk_rest = p1.darko_replacement
    assert isinstance(dk_rest, dict)
    for k in (
        "home_team_repl_bpm", "away_team_repl_bpm", "home_repl_savings_pts",
        "away_repl_savings_pts", "repl_savings_diff", "b2b_q_prob_home", "b2b_q_prob_away",
    ):
        assert k in dk_rest
    r_b2b = client.post(
        "/api/predictions",
        json={"home_team": "bos", "away_team": "okc", "mode": "regseason", "home_b2b": True, "away_b2b": False},
    )
    dk_b2b = PredictionResponse.model_validate(r_b2b.json()).darko_replacement
    assert dk_b2b is not None
    assert dk_b2b["b2b_q_prob_home"] > dk_b2b["b2b_q_prob_away"]

    # Exact neutral symmetry <= 1e-12 across v7, v7_market & playoffs_v4
    for mode, ver in (("regseason", "v7"), ("regseason", "v7_market"), ("playoffs", "v4")):
        ab = PredictionResponse.model_validate(
            client.post("/api/predictions", json={"home_team": "bos", "away_team": "den", "mode": mode, "model_version": ver, "neutral": True}).json()
        )
        ba = PredictionResponse.model_validate(
            client.post("/api/predictions", json={"home_team": "den", "away_team": "bos", "mode": mode, "model_version": ver, "neutral": True}).json()
        )
        assert abs((ab.win_prob_home + ba.win_prob_home) - 1.0) <= 1e-12
        assert abs(ab.fair_spread_home + ba.fair_spread_home) <= 1e-12
        assert abs(ab.sigma_margin - ba.sigma_margin) <= 1e-12


def test_decision_tree_v2_ultra_90_and_lal_den_dec19_guard() -> None:
    """Verify Decision-Tree v2 ULTRA_90 tier & exact Dec 19 LAL @ DEN downgrade out of TRUST_80."""
    rules = load_decision_rules(DEFAULT_DECISION_RULES_PATH, verify_hash=True)
    ultra = evaluate_game_decision_tier_v7(
        p_v7=0.88, home_id="okc", away_id="was", home_abbr="OKC", away_abbr="WAS",
        sigma_i=13.3, sigma_base=13.7813, panel_std=0.008, panel_unanimous=True,
        stint_rapm_diff=4.5, darko_240_net_diff=8.0, ff_skill_mov_diff=6.0,
        repl_savings_diff=0.5, star_out_b2b_stack=0.0, b2b_diff=0.0, total_missing_par=3.0,
        rules=rules,
    )
    assert ultra["tier"] == "ULTRA_90"
    assert ultra["label"] == "ULTRA 90%+"
    assert ultra["expected_oot_acc_pct"] >= 90.0
    assert ultra["rules_revision"] == 2

    # Exact Dec 19 LAL @ DEN audit inputs -> MUST downgrade out of TRUST_80 to STRONG_74!
    audit = rules["v7_lal_den_dec19_audit"]
    den_lal = evaluate_game_decision_tier_v7(
        p_v7=float(audit["v7_den_prob"]), home_id="den", away_id="lal", home_abbr="DEN", away_abbr="LAL",
        sigma_i=float(audit["sigma_i"]), sigma_base=13.7813, panel_std=0.015, panel_unanimous=True,
        stint_rapm_diff=3.0, darko_240_net_diff=4.0,
        ff_skill_mov_diff=float(audit["ff_asym_skill_mov_diff_den_minus_lal"]),
        repl_savings_diff=-float(audit["lal_repl_savings_shrunk_damped"]),
        star_out_b2b_stack=float(audit["star_out_b2b_stack"]), b2b_diff=-1.0, total_missing_par=6.13,
        rules=rules,
    )
    assert den_lal["tier"] == "STRONG_74"
    assert "ff_skill_disagrees" in den_lal["trap_flags"]
    assert "deep_bench_stack_trap" in den_lal["trap_flags"]
    assert "TRUST_80:ff_skill_disagrees" in den_lal["downgrade_reasons"]
    assert "TRUST_80:deep_bench_stack_trap" in den_lal["downgrade_reasons"]


def test_arena_v7_ladders_backtest_2025_2027_and_ultra_90(client: TestClient) -> None:
    """Verify GET /api/arena includes v7, v7_market, playoffs_v4, live_48m_v4 held note, ULTRA_90 & backtest_2025_2027."""
    resp = client.get("/api/arena")
    assert resp.status_code == 200
    arena = resp.json()

    assert arena["active_champions"]["regseason"] in {"regseason_v10", "regseason_v8", "regseason_v7"}
    assert arena["active_champions"]["regseason_market"] in {"regseason_v10_market", "regseason_v8_market", "regseason_v7_market"}
    assert arena["active_champions"]["playoffs"] in {"playoffs_v5", "playoffs_v4"}
    assert arena["active_champions"]["live_48m"] == "live_48m_v3"

    rs_vers = [v["id"] for v in arena["available_versions"]["regseason"]]
    for expected_v in ("v7", "v7_market", "v6", "v6_market", "v5", "v4", "v3", "v2", "v1"):
        assert expected_v in rs_vers
    assert arena["available_versions"]["regseason"][0]["is_default"] is True
    po_vers = [v["id"] for v in arena["available_versions"]["playoffs"]]
    for expected_po in ("playoffs_v4", "playoffs_v3", "playoffs_v2", "playoffs_v1"):
        assert expected_po in po_vers

    rs_by_k = {r["key"]: r for r in arena["regseason_ladder"]}
    for mk in ("v7", "v7_market"):
        assert mk in rs_by_k
        row = rs_by_k[mk]
        assert row["margin_mae"] is not None and row["margin_rmse"] is not None
        for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "pooled_2021_2027"):
            assert isinstance(row[sk], dict) and row[sk]["log_loss"] is not None

    po_by_k = {r["key"]: r for r in arena["playoffs_ladder"]}
    assert "playoffs_v4" in po_by_k
    assert po_by_k["playoffs_v4"]["series_acc"] == pytest.approx(75.0, abs=0.1)

    lv_by_k = {r["key"]: r for r in arena["live_48m_ladder"]}
    assert "live_48m_v3" in lv_by_k and "live_48m_v4_held" in lv_by_k
    assert lv_by_k["live_48m_v4_held"]["status"] == "HELD"
    assert isinstance(arena.get("live_48m_v4_audit"), dict)

    assert arena["decision_tiers"]["fundamental_rs"][0]["tier"] == "ULTRA_90"
    assert arena["decision_tiers"]["market_aware_rs"][0]["tier"] == "ULTRA_90"

    bt = arena.get("backtest_2025_2027")
    assert isinstance(bt, dict)
    for sk in ("season_2025", "season_2026", "season_2027", "combined_2025_2027", "pooled_2021_2027"):
        assert sk in bt["splits"]
        assert sk in bt["flip_and_consensus_analysis"]
    assert len(bt["decision_tree_v2_leaf_oot_table"]["pure_fundamental"]) >= 4
    assert len(bt["decision_tree_v2_leaf_oot_table"]["market_aware"]) >= 4


def test_slate_series_v4_scorecard_manifest_and_team_stats(client: TestClient) -> None:
    """Verify /api/predictions/slate, /api/series/predict (v4), /api/forward/scorecard, manifest & local_team_stats."""
    # Slate supports explicit v7 and exposes additive sigma_margin + starters fields
    sl_r = client.get("/api/predictions/slate?model_version=v7")
    assert sl_r.status_code == 200
    slate = SlateResponse.model_validate(sl_r.json())
    assert slate.count == len(slate.games)
    for g in slate.games:
        assert g.model_version.startswith("nba_regseason_v7:")
        assert g.sigma_margin is not None and 6.0 <= g.sigma_margin <= 30.0
        assert isinstance(g.confirmed_starters_home, list)
        assert isinstance(g.confirmed_starters_away, list)

    # Series predictor defaults to playoffs_v5 (or v4) and supports explicit v1..v4
    s4 = SeriesPredictResponse.model_validate(
        client.post("/api/series/predict", json={"higher_seed": "okc", "lower_seed": "den"}).json()
    )
    assert s4.model_version.startswith(("nba_playoffs_v5:", "nba_playoffs_v4:"))
    assert abs(s4.series_win_prob_higher + s4.series_win_prob_lower - 1.0) <= 1e-12
    assert abs(sum(s4.length_probs.values()) - 1.0) <= 1e-12
    for ver, pfx in (("v4", "nba_playoffs_v4:"), ("v3", "nba_playoffs_v3:"), ("v2", "nba_playoffs_v2:"), ("v1", "nba_playoffs_v1:")):
        sv = SeriesPredictResponse.model_validate(
            client.post("/api/series/predict", json={"higher_seed": "bos", "lower_seed": "nyk", "model_version": ver}).json()
        )
        assert sv.model_version.startswith(pfx)

    # Forward scorecard exposes live_pretip_summary, recent_pretip_grades & latest_pretip_slate
    sc = ScorecardResponse.model_validate(client.get("/api/forward/scorecard").json())
    assert sc.integrity.get("v7_frontier_promoted") is True
    assert isinstance(sc.live_pretip_summary, dict)
    assert isinstance(sc.recent_pretip_grades, list)
    assert isinstance(sc.latest_pretip_slate, dict) and sc.latest_pretip_slate["games_count"] >= 1

    # Manifest covers all v7+ frozen artifacts (all_versions >= 16 + decision_tree_80)
    manifest = json.loads((REPO_ROOT / "data" / "models" / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["all_versions"]) >= 16
    assert "regseason_v7" in manifest["all_versions"] and "regseason_v7_market" in manifest["all_versions"]
    assert "decision_tree_80" in manifest
    assert manifest["models"]["regseason"]["path"] in {"regseason_v10.json", "regseason_v8.json", "regseason_v7.json"}
    assert manifest["models"]["regseason_market"]["path"] in {"regseason_v10_market.json", "regseason_v8_market.json", "regseason_v7_market.json"}
    assert manifest["models"]["playoffs"]["path"] in {"playoffs_v5.json", "playoffs_v4.json"}
    assert manifest["models"]["live_48m"]["path"] == "live_48m_v3.json"

    # local_team_stats has v7a + v7b exporters applied and key team fields populated
    lts = json.loads((REPO_ROOT / "data" / "local_team_stats.json").read_text(encoding="utf-8"))
    assert "v7a" in lts.get("exporters_applied", [])
    assert "v7b" in lts.get("exporters_applied", [])
    assert isinstance(lts.get("four_factors_baselines"), dict) and "lg_ortg" in lts["four_factors_baselines"]
    assert isinstance(lts.get("thesis_lm_mov_weights"), dict) and "relative_pct" in lts["thesis_lm_mov_weights"]
    sample_t = lts["teams"]["bos"]
    for fk in (
        "non_gt_adj_ortg", "roster_true_ft_skill", "ff_skill_mov", "mov_ff_luck_resid",
        "team_repl_bpm", "team_repl_o", "repl_savings_shrunk_damped",
        "darko_lineup_upgrade", "darko_240_net", "ms_top7_orapm",
    ):
        assert fk in sample_t, f"Missing {fk} in local_team_stats['teams']['bos']"
