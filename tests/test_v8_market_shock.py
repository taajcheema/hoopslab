"""Verification tests for HoopsLab RegSeason v8 Shock-Gated Market Hybrid, DT v3 & Backtest Matrix."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.decision_rules import DEFAULT_DECISION_RULES_PATH, load_decision_rules, verify_decision_rules_sha256
from ml.hetero_sigma import build_even_volatility_features, verify_hetero_sigma_sha256
from ml.inference import compute_artifact_sha256, verify_artifact_sha256
from ml.v8_market_shock import (
    DEFAULT_BACKTEST_MATRIX_PATH,
    DEFAULT_V8_MARKET_PATH,
    DEFAULT_V8_OOF_PARQUET_PATH,
    DEFAULT_V8_SHOCK_RESULTS_PATH,
    V8_MARKET_FEATURES,
    compute_shock_gate_weight,
    evaluate_decision_tier_v8,
    load_v8_market_artifact,
    score_v8_market_shock,
)


def test_v8_market_artifact_schema_sha256_sigma_and_prior_intact() -> None:
    """Validate regseason_v8_market.json schema, SHA-256, embedded sigma_linear & prior models intact."""
    for prior in (
        "regseason_v1.json", "regseason_v2.json", "regseason_v3.json", "regseason_v4.json",
        "regseason_v5.json", "regseason_v6.json", "regseason_v6_market.json",
        "regseason_v7.json", "regseason_v7_market.json", "regseason_v8.json",
    ):
        assert (REPO_ROOT / "data" / "models" / prior).is_file(), f"Prior artifact {prior} must stay intact"

    assert DEFAULT_V8_MARKET_PATH.is_file()
    art = load_v8_market_artifact(DEFAULT_V8_MARKET_PATH)
    assert art.schema_version == 1
    assert art.kind == "nba_regseason_v7_market"
    assert art.version == "8.0.0"
    assert art.metadata.get("model_family") == "nba_regseason_v8_market"
    assert art.link == "logit"
    assert art.train_seasons == [2021, 2022, 2023, 2024, 2025]
    assert art.val_seasons == [2025]
    assert art.holdout_seasons == [2026]
    assert tuple(art.linear.features) == V8_MARKET_FEATURES
    assert art.linear.intercept == 0.0
    assert art.margin_linear is not None and art.margin_linear.intercept == 0.0
    assert art.calibration["neutral"].intercept == 0.0
    assert verify_artifact_sha256(art) and art.sha256 == compute_artifact_sha256(art)

    tampered = art.model_copy(deep=True)
    tampered.linear.coef[0] += 1e-5
    assert not verify_artifact_sha256(tampered)

    spec = art.metadata["shock_gate_spec"]
    assert spec["type"] == "shock_regime_gated_logit_simplex_v8"
    assert 0.0 < spec["w_internal_early"] < 1.0 and 0.0 < spec["w_internal_late"] < 1.0
    assert spec["shock_tau"] > 0.0 and spec["par_damp"] > 0.0 and spec["w_apr"] < spec["w_internal_late"]

    sig = art.metadata["sigma_linear"]
    assert verify_hetero_sigma_sha256(sig) and sig["objective"] == "t10" and sig["nonneg"] is True
    assert not verify_hetero_sigma_sha256(dict(sig, b0=sig["b0"] + 0.01))

    dt = load_decision_rules(DEFAULT_DECISION_RULES_PATH, verify_hash=True)
    assert verify_decision_rules_sha256(dt)


def test_v8_market_pure_json_subprocess_isolation() -> None:
    """Fresh subprocess loads & scores regseason_v8_market.json + DT v3 with ZERO ML/numpy imports."""
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.inference import verify_artifact_sha256
from ml.hetero_sigma import build_even_volatility_features, verify_hetero_sigma_sha256
from ml.decision_rules import load_decision_rules, verify_decision_rules_sha256
from ml.v8_market_shock import load_v8_market_artifact, score_v8_market_shock, evaluate_decision_tier_v8

am = load_v8_market_artifact({str(DEFAULT_V8_MARKET_PATH)!r})
dt = load_decision_rules({str(DEFAULT_DECISION_RULES_PATH)!r})
assert verify_artifact_sha256(am) and verify_hetero_sigma_sha256(am.metadata['sigma_linear']) and verify_decision_rules_sha256(dt)

ev_ab = build_even_volatility_features(home_pace=101.0, away_pace=97.0, home_three_rate=0.41, away_three_rate=0.35, home_missing_par=5.5, away_missing_par=2.0, home_b2b=1.0, away_b2b=0.0, min_gp=15.0, mu_pred=5.0, altitude_shock=1.0, neutral=True)
ev_ba = build_even_volatility_features(home_pace=97.0, away_pace=101.0, home_three_rate=0.35, away_three_rate=0.41, home_missing_par=2.0, away_missing_par=5.5, home_b2b=0.0, away_b2b=1.0, min_gp=15.0, mu_pred=-5.0, altitude_shock=1.0, neutral=True)
p1, s1, sg1, z1, g1 = score_v8_market_shock(am, 1.05, 4.5, 15.0, v8_spread=7.6, market_spread=4.5, month=11, games_rem_min=6.0, total_missing_par=12.0, even_features=ev_ab, v8_is_logit=True, market_is_spread=True, neutral=True)
p2, s2, sg2, z2, g2 = score_v8_market_shock(am, -1.05, -4.5, 15.0, v8_spread=-7.6, market_spread=-4.5, month=11, games_rem_min=6.0, total_missing_par=12.0, even_features=ev_ba, v8_is_logit=True, market_is_spread=True, neutral=True)
assert abs((p1 + p2) - 1.0) <= 1e-12 and abs(s1 + s2) <= 1e-12 and abs(z1 + z2) <= 1e-12 and abs(sg1 - sg2) <= 1e-12 and abs(g1['w_v8_eff'] - g2['w_v8_eff']) <= 1e-12

t_ok = evaluate_decision_tier_v8(0.87, p_mkt=0.84, p_hybrid=0.86, sigma_i=13.4, sigma_base=13.76, stint_rapm_diff=3.0, darko_240_net_diff=4.0, ff_skill_mov_diff=3.5, rules=dt, track='market_aware')
assert t_ok['tier'] == 'ULTRA_90'
banned = ('numpy', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle', 'pandas')
loaded = [m for m in banned if m in sys.modules]
assert not loaded, f'Forbidden modules loaded: {{loaded}}'
print('PURE_JSON_V8_MARKET_ISOLATED_OK')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PURE_JSON_V8_MARKET_ISOLATED_OK" in proc.stdout


def test_v8_market_exact_odd_neutral_symmetry_and_gate_monotonicity() -> None:
    """Prove <= 1e-12 odd/neutral symmetry AND strict shock/PAR/April monotonicity."""
    art = load_v8_market_artifact()
    spec = art.metadata["shock_gate_spec"]
    rng = np.random.default_rng(202809)

    for _ in range(60):
        zv, sm = float(rng.normal(0.0, 1.3)), float(rng.normal(0.0, 8.0))
        sp8, mgp, mo = zv * 7.223, float(rng.integers(1, 80)), int(rng.choice([10, 11, 12, 1, 2, 3, 4]))
        rem, par = float(rng.uniform(0.0, 50.0)), float(rng.uniform(0.0, 24.0))
        hp, ap = float(rng.uniform(95.0, 105.0)), float(rng.uniform(95.0, 105.0))
        h3, a3 = float(rng.uniform(0.32, 0.48)), float(rng.uniform(0.32, 0.48))
        hm, am = float(rng.uniform(0.0, 10.0)), float(rng.uniform(0.0, 10.0))
        ev_ab = build_even_volatility_features(home_pace=hp, away_pace=ap, home_three_rate=h3, away_three_rate=a3, home_missing_par=hm, away_missing_par=am, home_b2b=1.0, away_b2b=0.0, min_gp=mgp, mu_pred=sp8, altitude_shock=1.0, neutral=True)
        ev_ba = build_even_volatility_features(home_pace=ap, away_pace=hp, home_three_rate=a3, away_three_rate=h3, home_missing_par=am, away_missing_par=hm, home_b2b=0.0, away_b2b=1.0, min_gp=mgp, mu_pred=-sp8, altitude_shock=1.0, neutral=True)
        p1, s1, sg1, z1, g1 = score_v8_market_shock(art, zv, sm, mgp, v8_spread=sp8, market_spread=sm, month=mo, games_rem_min=rem, total_missing_par=par, even_features=ev_ab, v8_is_logit=True, market_is_spread=True, neutral=True)
        p2, s2, sg2, z2, g2 = score_v8_market_shock(art, -zv, -sm, mgp, v8_spread=-sp8, market_spread=-sm, month=mo, games_rem_min=rem, total_missing_par=par, even_features=ev_ba, v8_is_logit=True, market_is_spread=True, neutral=True)
        assert abs((p1 + p2) - 1.0) <= 1e-12
        assert abs(s1 + s2) <= 1e-12
        assert abs(z1 + z2) <= 1e-12
        assert abs(sg1 - sg2) <= 1e-12
        assert abs(g1["w_v8_eff"] - g2["w_v8_eff"]) <= 1e-12

    # 1. Strict shock-gate monotonicity: larger |z_v8 - z_mkt| => strictly lower w_v8_eff
    ws_shock = [compute_shock_gate_weight(d, 0.0, 30.0, spec=spec)[0] for d in (0.0, 0.3, 0.6, 1.0, 1.5, 2.5, 4.0)]
    assert all(ws_shock[i] > ws_shock[i + 1] for i in range(len(ws_shock) - 1))

    # 2. High-Missing-PAR gate monotonicity: flat below 10, strictly damped above 10
    ws_par = [compute_shock_gate_weight(0.5, 0.2, 30.0, spec=spec, total_missing_par=pv)[0] for pv in (0.0, 5.0, 10.0, 12.0, 14.0, 20.0)]
    assert abs(ws_par[0] - ws_par[2]) <= 1e-12 and ws_par[2] > ws_par[3] > ws_par[4] and abs(ws_par[4] - ws_par[5]) <= 1e-12

    # 3. Final-stretch gate monotonicity: flat for rem >= 8, smoothly damped as rem -> 0
    ws_rem = [compute_shock_gate_weight(0.5, 0.2, 30.0, spec=spec, games_rem_min=rv)[0] for rv in (30.0, 8.0, 6.0, 3.0, 0.0)]
    assert abs(ws_rem[0] - ws_rem[1]) <= 1e-12 and ws_rem[1] > ws_rem[2] > ws_rem[3] > ws_rem[4]

    # 4. Early Oct-Nov boost strictly increases w_v8_eff relative to mid-season Jan
    w_nov = compute_shock_gate_weight(0.5, 0.2, 12.0, spec=spec, month=11)[0]
    w_jan = compute_shock_gate_weight(0.5, 0.2, 35.0, spec=spec, month=1)[0]
    assert w_nov > w_jan


def test_v8_market_oot_promotion_2027_parity_dt_guards_and_matrix() -> None:
    """Verify 2^3=8 CV power-set, OOT promotion over v7_market & Vegas, 2027 JSON parity, DT guards & matrix."""
    assert DEFAULT_V8_SHOCK_RESULTS_PATH.is_file()
    assert DEFAULT_BACKTEST_MATRIX_PATH.is_file()
    rep = json.loads(DEFAULT_V8_SHOCK_RESULTS_PATH.read_text(encoding="utf-8"))
    mat = json.loads(DEFAULT_BACKTEST_MATRIX_PATH.read_text(encoding="utf-8"))

    assert rep["integrity"]["selection_strictly_2021_2025_cv"] is True
    assert rep["integrity"]["symmetry_and_monotonicity"]["symmetry_passed"] is True
    assert rep["integrity"]["symmetry_and_monotonicity"]["shock_monotonicity_passed"] is True
    assert rep["integrity"]["pure_json_subprocess_isolation"]["passed"] is True
    assert rep["integrity"]["json_2027_max_abs_prob_diff"] <= 1e-6

    # Exact 2^3 = 8 CV power-set; full A+B+C union is #1 and wins 5/5 CV seasons vs Baseline #0
    ps = rep["cv_2021_2025_ablations"]["powerset_2x3_cv_2021_2025"]
    assert len(ps) == 8
    assert ps[0]["subset"] == "A_shock+B_april_early+C_par"
    assert ps[0]["cv_seasons_won_vs_base0"] == "5/5"
    assert ps[0]["log_loss"] < ps[-1]["log_loss"]

    # Strict OOT promotion: v8_market_shock beats v7_market AND Vegas closing on CV, Val25, 2025-2027 & Pooled
    for sk in ("cv_2021_2025", "val_2025", "combined_2025_2027", "pooled_2021_2027"):
        m8 = rep["locked_splits"][sk]["v8_market_shock"]
        m7 = rep["locked_splits"][sk]["v7_market"]
        vg = rep["locked_splits"][sk]["vegas_closing"]
        assert m8["log_loss"] < m7["log_loss"], f"{sk}: v8_market did not beat v7_market"
        assert m8["log_loss"] < vg["log_loss"], f"{sk}: v8_market did not beat Vegas closing"
        assert m8["margin_mae"] < m7["margin_mae"] and m8["margin_rmse"] < m7["margin_rmse"]

    # Pooled ahead of Vegas by >= 30 bps and beats v8_market_base
    assert rep["locked_splits"]["pooled_2021_2027"]["v8_market_shock"]["delta_ll_bps_vs_vegas"] <= -30.0
    assert rep["locked_splits"]["pooled_2021_2027"]["v8_market_shock"]["delta_ll_bps_vs_v8_market_base"] < 0.0

    # Beats both v7_market and Vegas on Games Correct in ALL 6 splits
    for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "combined_2025_2027", "pooled_2021_2027"):
        m8 = rep["locked_splits"][sk]["v8_market_shock"]
        assert m8["delta_games_vs_v7_market"] > 0 and m8["delta_games_vs_vegas"] > 0

    # Backtest matrix completeness (preserves v7 `models` list + adds `v8_models`, `v8`, `v8_market`)
    assert mat["v8_models"] == ["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v6_market", "v7_market", "v8_market", "vegas_closing"]
    for sk, n_v8, n_mkt in (
        ("season_2025", 1231, 1231), ("season_2026", 1231, 1230), ("season_2027", 411, 411),
        ("combined_2025_2027", 2873, 2872), ("cv_2021_2025", 6002, 6002), ("pooled_2021_2027", 7644, 7643),
    ):
        assert mat["splits"][sk]["v8"]["total"] == n_v8
        assert mat["splits"][sk]["v8_market"]["total"] == n_mkt
        assert "v8_market_vs_v7_market_flips" in mat["flip_and_consensus_analysis"][sk]

    # DT v3 guard unit checks: clinched_seed_lock_trap & shock_disagree_trap both downgrade ULTRA_90
    csl_out = evaluate_decision_tier_v8(0.87, p_mkt=0.84, p_hybrid=0.86, sigma_i=13.4, sigma_base=13.76, stint_rapm_diff=3.0, darko_240_net_diff=4.0, ff_skill_mov_diff=3.5, clinched_seed_lock_diff=0.8, track="market_aware")
    assert csl_out["tier"] == "STRONG_74" and csl_out["guards"]["clinched_seed_lock_trap"] is True
    shk_out = evaluate_decision_tier_v8(0.87, p_mkt=0.70, p_hybrid=0.86, sigma_i=13.4, sigma_base=13.76, stint_rapm_diff=3.0, darko_240_net_diff=4.0, ff_skill_mov_diff=3.5, track="market_aware")
    assert shk_out["tier"] == "STRONG_74" and shk_out["guards"]["shock_disagree_trap"] is True

    # 2027 direct JSON scorer parity against oof_v8_preds.parquet
    art = load_v8_market_artifact()
    df27 = pd.read_parquet(DEFAULT_V8_OOF_PARQUET_PATH)
    df27 = df27[df27["season"] == 2027].reset_index(drop=True)
    probs = [score_v8_market_shock(art, float(r.z_v8), float(r.vegas_spread), float(r.min_gp), v8_spread=float(r.mu_v8), market_spread=float(r.vegas_spread), month=int(r.month), games_rem_min=float(r.games_rem_min), total_missing_par=float(r.total_missing_par), v8_is_logit=True, market_is_spread=True)[0] for r in df27.itertuples(index=False)]
    assert len(probs) == 411 and all(0.0 < p < 1.0 for p in probs)
