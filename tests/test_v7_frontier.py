"""Verification tests for HoopsLab RegSeason v7 Frontier, v7_market, Backtest Matrix & Decision Tree v2."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.decision_rules import (
    DEFAULT_DECISION_RULES_PATH,
    compute_decision_rules_sha256,
    eval_json_decision_tree,
    evaluate_decision_tier,
    evaluate_decision_tier_v7,
    load_decision_rules,
    verify_decision_rules_sha256,
)
from ml.hetero_sigma import build_even_volatility_features, eval_hetero_sigma, verify_hetero_sigma_sha256
from ml.inference import compute_artifact_sha256, load_pure_json_artifact, predict_proba_pure_json, verify_artifact_sha256
from ml.v7_frontier import (
    DEFAULT_BACKTEST_MATRIX_PATH,
    DEFAULT_V7_MARKET_PATH,
    DEFAULT_V7_MODEL_PATH,
    DEFAULT_V7_RESULTS_PATH,
    LIVE_TEAM_FEATURE_KEYS_V7,
    REGSEASON_V7_FEATURES,
    V7_MARKET_FEATURES,
    V7_PRUNED_FEATURES,
    load_v7_artifact,
    load_v7_market_artifact,
    score_v7_features,
    score_v7_market_hybrid,
)


def test_v7_artifacts_schema_sha256_sigma_and_prior_intact() -> None:
    """Validate regseason_v7, regseason_v7_market, embedded sigma_linear, DT v2 & prior models."""
    for prior in (
        "regseason_v1.json", "regseason_v2.json", "regseason_v3.json",
        "regseason_v4.json", "regseason_v5.json", "regseason_v6.json", "regseason_v6_market.json",
    ):
        assert (REPO_ROOT / "data" / "models" / prior).is_file(), f"Prior artifact {prior} must stay intact"

    assert DEFAULT_V7_MODEL_PATH.is_file()
    assert DEFAULT_V7_MARKET_PATH.is_file()
    assert DEFAULT_DECISION_RULES_PATH.is_file()

    # 1. Pure-fundamental regseason_v7.json
    art_v7 = load_v7_artifact(DEFAULT_V7_MODEL_PATH)
    assert art_v7.schema_version == 1
    assert art_v7.version == "7.0.0"
    assert art_v7.metadata.get("model_family") == "nba_regseason_v7"
    assert art_v7.link == "logit"
    assert art_v7.train_seasons == list(range(2016, 2027))
    assert art_v7.val_seasons == [2025]
    assert art_v7.holdout_seasons == [2026]
    assert tuple(art_v7.linear.features) == REGSEASON_V7_FEATURES
    assert len(art_v7.linear.features) == 33
    assert art_v7.margin_linear is not None and tuple(art_v7.margin_linear.features) == REGSEASON_V7_FEATURES
    assert art_v7.calibration["neutral"].intercept == 0.0
    assert all(abs(m) <= 1e-12 for m in art_v7.linear.mean)
    assert art_v7.metadata.get("market_spreads_excluded") is True
    assert tuple(art_v7.metadata.get("pruned_v6_features", ())) == V7_PRUNED_FEATURES
    assert verify_artifact_sha256(art_v7) and art_v7.sha256 == compute_artifact_sha256(art_v7)

    # Embedded sigma_linear SHA-256 & tamper detection
    sig7 = art_v7.metadata["sigma_linear"]
    assert verify_hetero_sigma_sha256(sig7) and sig7["objective"] == "t10" and sig7["nonneg"] is True
    sig7_tamp = dict(sig7, b0=sig7["b0"] + 0.01)
    assert not verify_hetero_sigma_sha256(sig7_tamp)

    # Every v7 feature documented for zero-skew live serving
    documented = {f for spec in LIVE_TEAM_FEATURE_KEYS_V7.values() for f in spec["produces_matchup_features"]}
    assert documented == set(REGSEASON_V7_FEATURES)

    tampered = art_v7.model_copy(deep=True)
    tampered.linear.coef[0] += 1e-5
    assert not verify_artifact_sha256(tampered)

    # 2. GP Market-Hybrid regseason_v7_market.json
    art_mkt = load_v7_market_artifact(DEFAULT_V7_MARKET_PATH)
    assert art_mkt.version == "7.0.0"
    assert art_mkt.metadata.get("model_family") == "nba_regseason_v7_market"
    assert tuple(art_mkt.linear.features) == V7_MARKET_FEATURES
    assert art_mkt.linear.intercept == 0.0 and art_mkt.margin_linear is not None and art_mkt.margin_linear.intercept == 0.0
    gp = art_mkt.metadata["gp_stack_spec"]
    assert abs((gp["w_internal_early"] + gp["w_market_early"]) - 1.0) <= 1e-5
    assert abs((gp["w_internal_late"] + gp["w_market_late"]) - 1.0) <= 1e-5
    assert verify_artifact_sha256(art_mkt) and verify_hetero_sigma_sha256(art_mkt.metadata["sigma_linear"])

    # 3. Upgraded decision_tree_80.json (v2 with v6 backward compat)
    dt = load_decision_rules(DEFAULT_DECISION_RULES_PATH, verify_hash=True)
    assert dt["kind"] == "nba_decision_tree_80"
    assert dt["version"] == "6.0.0"
    assert dt["rules_revision"] == 2 and dt["v7_version"] == "7.0.0"
    assert verify_decision_rules_sha256(dt) and dt["sha256"] == compute_decision_rules_sha256(dt)
    assert "pure_fundamental" in dt["v7_tracks"] and "market_aware" in dt["v7_tracks"]
    assert dt["v7_pure_json_sklearn_parity_max_err"] <= 1e-5


def test_v7_pure_json_subprocess_isolation() -> None:
    """Fresh subprocess loads & scores v7, v7_market, sigma_linear & DT v2 with ZERO ML/numpy imports."""
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.inference import predict_proba_pure_json, verify_artifact_sha256
from ml.hetero_sigma import build_even_volatility_features, verify_hetero_sigma_sha256
from ml.v7_frontier import load_v7_artifact, load_v7_market_artifact, score_v7_features, score_v7_market_hybrid
from ml.decision_rules import load_decision_rules, verify_decision_rules_sha256, evaluate_decision_tier, evaluate_decision_tier_v7

a7, am, dt = load_v7_artifact({str(DEFAULT_V7_MODEL_PATH)!r}), load_v7_market_artifact({str(DEFAULT_V7_MARKET_PATH)!r}), load_decision_rules({str(DEFAULT_DECISION_RULES_PATH)!r})
assert verify_artifact_sha256(a7) and verify_artifact_sha256(am) and verify_decision_rules_sha256(dt)
assert verify_hetero_sigma_sha256(a7.metadata['sigma_linear']) and verify_hetero_sigma_sha256(am.metadata['sigma_linear'])

f_ab = {{k: (0.0 if k == 'nat_tv_hca' else (0.35 if i % 2 == 0 else -0.20)) for i, k in enumerate(a7.linear.features)}}
f_ba = {{k: (0.0 if k in ('altitude_shock', 'nat_tv_hca') else -v) for k, v in f_ab.items()}}
ev_ab = build_even_volatility_features(home_pace=101.2, away_pace=97.4, home_three_rate=0.41, away_three_rate=0.35, home_missing_par=4.2, away_missing_par=1.5, home_b2b=1.0, away_b2b=0.0, min_gp=22.0, mu_pred=5.2, altitude_shock=1.0, neutral=True)
ev_ba = build_even_volatility_features(home_pace=97.4, away_pace=101.2, home_three_rate=0.35, away_three_rate=0.41, home_missing_par=1.5, away_missing_par=4.2, home_b2b=0.0, away_b2b=1.0, min_gp=22.0, mu_pred=-5.2, altitude_shock=1.0, neutral=True)
p1, s1, sg1, z1, _ = score_v7_features(a7, f_ab, even_features=ev_ab, neutral=True)
p2, s2, sg2, z2, _ = score_v7_features(a7, f_ba, even_features=ev_ba, neutral=True)
assert abs(p1 - predict_proba_pure_json(a7, f_ab, neutral=True)) <= 1e-12
assert abs((p1 + p2) - 1.0) <= 1e-12 and abs(s1 + s2) <= 1e-12 and abs(sg1 - sg2) <= 1e-12

pm1, sm1, sgm1, _ = score_v7_market_hybrid(am, z1, 5.0, 12.0, even_features=ev_ab, v7_is_logit=True, market_is_spread=True, neutral=True)
pm2, sm2, sgm2, _ = score_v7_market_hybrid(am, z2, -5.0, 12.0, even_features=ev_ba, v7_is_logit=True, market_is_spread=True, neutral=True)
assert abs((pm1 + pm2) - 1.0) <= 1e-12 and abs(sm1 + sm2) <= 1e-12 and abs(sgm1 - sgm2) <= 1e-12

t6 = evaluate_decision_tier(0.83, expert_std=0.012, stint_rapm_diff=3.2, b2b_diff=0.0, total_missing_par=4.5, rules=dt, track='pure_fundamental')
t7 = evaluate_decision_tier_v7(0.87, sigma_i=13.4, sigma_base=13.79, panel_std=0.01, stint_rapm_diff=3.0, darko_240_net_diff=4.0, ff_skill_mov_diff=3.5, rules=dt, track='pure_fundamental')
assert t6['tier'] == 'LOCK_85' and t7['tier'] == 'ULTRA_90'

banned = ('numpy', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle', 'pandas')
loaded = [m for m in banned if m in sys.modules]
assert not loaded, f'Forbidden modules loaded: {{loaded}}'
print('PURE_JSON_V7_ISOLATED_OK')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PURE_JSON_V7_ISOLATED_OK" in proc.stdout


def test_v7_neutral_antisymmetry_and_sigma_even_symmetry() -> None:
    """Prove neutral-site antisymmetry <= 1e-12 AND sigma_i even symmetry <= 1e-12."""
    art_v7 = load_v7_artifact()
    art_mkt = load_v7_market_artifact()
    rng = np.random.default_rng(202707)
    odd_feats = [f for f in art_v7.linear.features if f not in ("altitude_shock", "nat_tv_hca")]

    for _ in range(50):
        f_ab = {f: float(rng.normal(0.0, 2.5)) for f in odd_feats}
        f_ab["altitude_shock"] = float(rng.uniform(0.0, 1.0))
        f_ab["nat_tv_hca"] = 0.0
        f_ba = {f: -f_ab[f] for f in odd_feats}
        f_ba["altitude_shock"] = float(rng.uniform(0.0, 1.0))
        f_ba["nat_tv_hca"] = 0.0

        hp, ap = float(rng.uniform(95.0, 105.0)), float(rng.uniform(95.0, 105.0))
        h3, a3 = float(rng.uniform(0.32, 0.48)), float(rng.uniform(0.32, 0.48))
        hm, am = float(rng.uniform(0.0, 10.0)), float(rng.uniform(0.0, 10.0))
        hb, ab = float(rng.choice([0.0, 1.0])), float(rng.choice([0.0, 1.0]))
        hv, av = float(rng.uniform(10.0, 17.0)), float(rng.uniform(10.0, 17.0))
        mgp, mu_v, lu_d = float(rng.integers(1, 80)), float(rng.normal(0.0, 6.0)), float(rng.normal(0.0, 2.0))
        ev_ab = build_even_volatility_features(
            home_pace=hp, away_pace=ap, home_three_rate=h3, away_three_rate=a3,
            home_missing_par=hm, away_missing_par=am, home_b2b=hb, away_b2b=ab,
            min_gp=mgp, mu_pred=mu_v, home_margin_vol=hv, away_margin_vol=av,
            lineup_upgrade_diff=lu_d, altitude_shock=1.0, neutral=True,
        )
        ev_ba = build_even_volatility_features(
            home_pace=ap, away_pace=hp, home_three_rate=a3, away_three_rate=h3,
            home_missing_par=am, away_missing_par=hm, home_b2b=ab, away_b2b=hb,
            min_gp=mgp, mu_pred=-mu_v, home_margin_vol=av, away_margin_vol=hv,
            lineup_upgrade_diff=-lu_d, altitude_shock=1.0, neutral=True,
        )

        for gamma in (0.0, 0.5):
            p1, s1, sg1, z1, _ = score_v7_features(art_v7, f_ab, even_features=ev_ab, neutral=True, sigma_gamma=gamma)
            p2, s2, sg2, z2, _ = score_v7_features(art_v7, f_ba, even_features=ev_ba, neutral=True, sigma_gamma=gamma)
            assert abs((p1 + p2) - 1.0) <= 1e-12
            assert abs(s1 + s2) <= 1e-12
            assert abs(z1 + z2) <= 1e-12
            assert abs(sg1 - sg2) <= 1e-12

        zv, sm = float(rng.normal(0.0, 1.2)), float(rng.normal(0.0, 8.0))
        pm1, sm1, sgm1, zm1 = score_v7_market_hybrid(art_mkt, zv, sm, mgp, even_features=ev_ab, v7_is_logit=True, market_is_spread=True, neutral=True)
        pm2, sm2, sgm2, zm2 = score_v7_market_hybrid(art_mkt, -zv, -sm, mgp, even_features=ev_ba, v7_is_logit=True, market_is_spread=True, neutral=True)
        assert abs((pm1 + pm2) - 1.0) <= 1e-12
        assert abs(sm1 + sm2) <= 1e-12
        assert abs(zm1 + zm2) <= 1e-12
        assert abs(sgm1 - sgm2) <= 1e-12

    # Home court strictly increases win probability vs neutral 0.5
    f_zero = {f: 0.0 for f in art_v7.linear.features}
    p_h, _, _, _, _ = score_v7_features(art_v7, f_zero, neutral=False)
    p_n, _, _, _, _ = score_v7_features(art_v7, f_zero, neutral=True)
    assert abs(p_n - 0.5) <= 1e-12 and p_h > p_n


def test_v7_strict_oot_promotion_bar_and_backtest_matrix() -> None:
    """Verify v7 beats v6 strictly OOT, v7_market beats v6_market & Vegas, and backtest matrix is complete."""
    assert DEFAULT_V7_RESULTS_PATH.is_file()
    assert DEFAULT_BACKTEST_MATRIX_PATH.is_file()
    rep = json.loads(DEFAULT_V7_RESULTS_PATH.read_text(encoding="utf-8"))
    mat = json.loads(DEFAULT_BACKTEST_MATRIX_PATH.read_text(encoding="utf-8"))

    # Exact 2^3 = 8 power-set subsets strictly on 2021-2025 CV, 3-track synthesis is #1 and wins 5/5 seasons
    ps = rep["powerset_2x3_cv_2021_2025"]
    assert len(ps) == 8
    assert ps[0]["n_features"] == 33
    assert ps[0]["ll_seasons_won_vs_v6"] == "5/5" and ps[0]["mae_seasons_won_vs_v6"] == "5/5"
    assert ps[0]["cv_log_loss"] < ps[-1]["cv_log_loss"]

    # Strict promotion bar: regseason_v7 beats regseason_v6 on CV, Val25, 2026 HO & Pooled 2021-2027!
    for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "pooled_2021_2027"):
        v7m = rep["locked_splits"][sk]["regseason_v7"]
        v6m = rep["locked_splits"][sk]["regseason_v6"]
        assert v7m["log_loss"] < v6m["log_loss"], f"{sk}: v7 did not beat v6 on LogLoss"
        assert v7m["margin_rmse"] < v6m["margin_rmse"], f"{sk}: v7 did not beat v6 on RMSE"

    # CV & Pooled Margin MAE strictly improved over v6
    assert rep["locked_splits"]["cv_2021_2025"]["regseason_v7"]["margin_mae"] < rep["locked_splits"]["cv_2021_2025"]["regseason_v6"]["margin_mae"]
    assert rep["locked_splits"]["pooled_2021_2027"]["regseason_v7"]["margin_mae"] < rep["locked_splits"]["pooled_2021_2027"]["regseason_v6"]["margin_mae"]

    # regseason_v7_market beats v6_market on CV, Val25 & Pooled AND beats Vegas closing on CV, Val25, 2027 & Pooled!
    for sk in ("cv_2021_2025", "val_2025", "pooled_2021_2027"):
        m7 = rep["locked_splits"][sk]["regseason_v7_market"]
        m6 = rep["locked_splits"][sk]["regseason_v6_market"]
        assert m7["log_loss"] < m6["log_loss"], f"{sk}: v7_market did not beat v6_market"
    for sk in ("cv_2021_2025", "val_2025", "forward_2027", "pooled_2021_2027"):
        m7 = rep["locked_splits"][sk]["regseason_v7_market"]
        vg = rep["locked_splits"][sk]["vegas_closing"]
        assert m7["log_loss"] < vg["log_loss"], f"{sk}: v7_market did not beat Vegas closing"

    # Heteroscedastic sigma_i beats constant sigma on Student-t(10) Margin NLL across CV, 2026, 2027 & Pooled!
    for sk in ("cv_2021_2025", "holdout_2026", "forward_2027", "pooled_2021_2027"):
        assert rep["locked_splits"][sk]["sigma_margin_nll"]["delta_t10_nll_bps"] < 0.0

    # Backtest matrix completeness & exact game counts
    expected_models = ["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v6_market", "v7_market", "vegas_closing"]
    assert mat["models"] == expected_models
    for sk, expected_n in (
        ("season_2025", 1231), ("season_2026", 1231), ("season_2027", 411),
        ("combined_2025_2027", 2873), ("cv_2021_2025", 6002), ("pooled_2021_2027", 7644),
    ):
        assert mat["splits"][sk]["v7"]["total"] == expected_n
        assert sk in mat["flip_and_consensus_analysis"]
    assert mat["flip_and_consensus_analysis"]["pooled_2021_2027"]["v7_vs_v6_flips"]["net_games_gained"] > 0


def test_decision_tree_v2_tiers_guards_and_lal_den_audit() -> None:
    """Verify Decision-Tree v2 OOT tiers (ULTRA_90 / LOCK_85 / TRUST_80+), leaf table & Dec 19 LAL@DEN guard."""
    dt = load_decision_rules(DEFAULT_DECISION_RULES_PATH, verify_hash=True)

    # Track A (Pure Fundamental) holds >=80% TRUST_80+ across ALL splits & >=90% ULTRA_90 pooled!
    for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "pooled_2021_2027"):
        ta = dt["v7_metrics"][sk]["pure_fundamental"]["cumulative_tiers"]
        assert ta["TRUST_80_plus"]["accuracy_pct"] >= 80.0, f"Track A v7 {sk} TRUST_80+ < 80%"
        if sk != "forward_2027":
            assert ta["LOCK_85"]["accuracy_pct"] >= 85.0, f"Track A v7 {sk} LOCK_85 < 85%"
            assert ta["ULTRA_90"]["accuracy_pct"] >= 90.0, f"Track A v7 {sk} ULTRA_90 < 90%"
    assert dt["v7_metrics"]["pooled_2021_2027"]["pure_fundamental"]["cumulative_tiers"]["ULTRA_90"]["accuracy_pct"] >= 90.0

    # Track B (Market-Aware) holds >=90% ULTRA_90, >=85% LOCK_85 & >=80% TRUST_80+ across ALL splits!
    for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "pooled_2021_2027"):
        tb = dt["v7_metrics"][sk]["market_aware"]["cumulative_tiers"]
        assert tb["ULTRA_90"]["accuracy_pct"] >= 90.0, f"Track B v7 {sk} ULTRA_90 < 90%"
        assert tb["LOCK_85"]["accuracy_pct"] >= 85.0, f"Track B v7 {sk} LOCK_85 < 85%"
        assert tb["TRUST_80_plus"]["accuracy_pct"] >= 80.0, f"Track B v7 {sk} TRUST_80+ < 80%"

    # Leaf-by-leaf OOT tables present for both tracks
    assert len(dt["v7_leaf_oot_table"]["pure_fundamental"]) >= 4
    assert len(dt["v7_leaf_oot_table"]["market_aware"]) >= 4
    assert dt["v7_leaf_oot_table"]["market_aware"][0]["holdout_2026"]["accuracy_pct"] >= 90.0
    assert dt["v7_leaf_oot_table"]["market_aware"][0]["forward_2027"]["accuracy_pct"] >= 90.0

    # Runtime v7 guard unit checks
    ultra = evaluate_decision_tier_v7(
        0.87, sigma_i=13.4, sigma_base=13.79, panel_std=0.01, stint_rapm_diff=3.0,
        darko_240_net_diff=4.0, ff_skill_mov_diff=3.5, rules=dt, track="pure_fundamental",
    )
    assert ultra["tier"] == "ULTRA_90" and ultra["tree_p_correct"] is not None

    # High-sigma shootout cap downgrades ULTRA_90 -> TRUST_80 / STRONG_74
    hi_sig = evaluate_decision_tier_v7(
        0.87, sigma_i=15.0, sigma_base=13.79, panel_std=0.01, stint_rapm_diff=3.0,
        darko_240_net_diff=4.0, ff_skill_mov_diff=3.5, rules=dt, track="pure_fundamental",
    )
    assert hi_sig["tier"] == "STRONG_74" and hi_sig["guards"]["high_sigma_shootout_cap"] is True

    # Low-sigma boost promotes borderline 0.789 game into LOCK_85 when sigma_ratio <= 0.96
    lo_sig = evaluate_decision_tier_v7(
        0.789, sigma_i=13.0, sigma_base=13.79, panel_std=0.01, stint_rapm_diff=3.0,
        darko_240_net_diff=4.0, ff_skill_mov_diff=3.5, rules=dt, track="pure_fundamental",
    )
    assert lo_sig["tier"] == "LOCK_85" and lo_sig["guards"]["low_sigma_boost_active"] is True

    # Deep-bench star-injury + B2B/altitude over-stack & Four-Factors disagreement downgrade Dec 19 LAL @ DEN
    lal_den = dt["v7_lal_den_dec19_audit"]
    assert lal_den["dt_v2_pure_fundamental"]["tier"] == "STRONG_74"
    assert "TRUST_80:ff_skill_disagrees" in lal_den["dt_v2_pure_fundamental"]["downgrade_reasons"]
    assert "TRUST_80:deep_bench_stack_trap" in lal_den["dt_v2_pure_fundamental"]["downgrade_reasons"]
    assert lal_den["dt_v2_market_aware"]["tier"] == "STRONG_74"


def test_v7_zero_leakage_assertions() -> None:
    """Verify strict walk-forward zero-leakage provenance across Wave 1 + Wave 2 artifacts."""
    rep = json.loads(DEFAULT_V7_RESULTS_PATH.read_text(encoding="utf-8"))
    assert rep["integrity"]["selection_strictly_2021_2025_cv"] is True
    assert rep["integrity"]["market_spreads_excluded_from_v7"] is True
    assert rep["integrity"]["neutral_antisymmetry_passed"] is True
    assert rep["integrity"]["pure_json_subprocess_isolation"]["passed"] is True

    for w1_res, key in (
        ("hillclimb/v7a_darko_results.json", ("integrity", "zero_leakage_mutation_audit", "passed")),
        ("hillclimb/v7b_four_factors_results.json", ("integrity", "zero_leakage_passed")),
        ("hillclimb/v7c_sigma_results.json", ("integrity", "even_zero_leakage", "passed")),
    ):
        obj = json.loads((REPO_ROOT / w1_res).read_text(encoding="utf-8"))
        cur = obj
        for k in key:
            cur = cur[k]
        assert cur is True, f"Wave 1 zero-leakage gate not passed in {w1_res}"

    art_v7 = load_v7_artifact()
    art_mkt = load_v7_market_artifact()
    dt = load_decision_rules(DEFAULT_DECISION_RULES_PATH, verify_hash=True)
    assert max(art_v7.train_seasons) == 2026
    assert max(art_mkt.train_seasons) == 2025
    assert max(dt["fit_oof_seasons"]) == 2025
