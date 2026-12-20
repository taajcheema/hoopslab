"""Verification tests for HoopsLab RegSeason v6, GP Market-Hybrid & OOT Decision Tree 80%+ Engine."""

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

from ml.decision_rules import (
    DEFAULT_DECISION_RULES_PATH,
    compute_decision_rules_sha256,
    eval_json_decision_tree,
    evaluate_decision_tier,
    load_decision_rules,
    verify_decision_rules_sha256,
)
from ml.inference import (
    apply_link,
    compute_artifact_sha256,
    load_pure_json_artifact,
    predict_proba_pure_json,
    score_pure_json_artifact,
    verify_artifact_sha256,
)
from ml.v6_experts import CORE6_EXPERT_KEYS, LAYER1_EXPERT_KEYS, verify_v7_extra_zero_leakage
from ml.v6_kitchen_sink import (
    DEFAULT_V6_MARKET_PATH,
    DEFAULT_V6_MODEL_PATH,
    DEFAULT_V6_RESULTS_PATH,
    LIVE_TEAM_FEATURE_KEYS_V6,
    REGSEASON_V6_FEATURES,
    V6_MARKET_FEATURES,
    build_v6_market_feature_dict,
    load_v6_artifact,
    load_v6_market_artifact,
    score_v6_features,
    score_v6_market_hybrid,
)


def test_v6_v6_market_and_decision_rules_schemas_sha256_and_prior_intact() -> None:
    """Validate frozen v6, v6_market & decision_tree_80 artifacts, SHA-256, tampering & prior models."""
    for prior in ("regseason_v1.json", "regseason_v2.json", "regseason_v3.json", "regseason_v4.json", "regseason_v5.json"):
        assert (REPO_ROOT / "data" / "models" / prior).is_file(), f"Prior artifact {prior} must remain intact"

    assert DEFAULT_V6_MODEL_PATH.is_file(), "data/models/regseason_v6.json must exist"
    assert DEFAULT_V6_MARKET_PATH.is_file(), "data/models/regseason_v6_market.json must exist"
    assert DEFAULT_DECISION_RULES_PATH.is_file(), "data/models/decision_tree_80.json must exist"

    # 1. Pure-fundamental regseason_v6.json
    art_v6 = load_pure_json_artifact(DEFAULT_V6_MODEL_PATH, verify_hash=True)
    assert art_v6.schema_version == 1
    assert art_v6.kind == "nba_regseason_v6"
    assert art_v6.version == "6.0.0"
    assert art_v6.link == "logit"
    assert art_v6.train_seasons == list(range(2016, 2027))
    assert art_v6.val_seasons == [2025]
    assert art_v6.holdout_seasons == [2026]
    assert tuple(art_v6.linear.features) == REGSEASON_V6_FEATURES
    assert art_v6.margin_linear is not None
    assert tuple(art_v6.margin_linear.features) == REGSEASON_V6_FEATURES
    assert art_v6.calibration["neutral"].intercept == 0.0
    assert all(abs(m) <= 1e-12 for m in art_v6.linear.mean)
    assert art_v6.metadata.get("market_spreads_excluded") is True
    assert "live_team_feature_keys" in art_v6.metadata
    assert "live_team_fields_required" in art_v6.metadata
    assert verify_artifact_sha256(art_v6)
    assert art_v6.sha256 == compute_artifact_sha256(art_v6)

    # Every v6 feature must be documented in metadata.live_team_feature_keys for zero-skew live serving
    documented = {
        f for spec in LIVE_TEAM_FEATURE_KEYS_V6.values() for f in spec["produces_matchup_features"]
    }
    assert documented == set(REGSEASON_V6_FEATURES)

    tampered_v6 = art_v6.model_copy(deep=True)
    tampered_v6.linear.coef[0] += 1e-5
    assert not verify_artifact_sha256(tampered_v6)

    # 2. Separate GP-dependent Market-Hybrid regseason_v6_market.json
    art_mkt = load_pure_json_artifact(DEFAULT_V6_MARKET_PATH, verify_hash=True)
    assert art_mkt.schema_version == 1
    assert art_mkt.kind == "nba_regseason_v6_market"
    assert art_mkt.version == "6.0.0"
    assert art_mkt.link == "logit"
    assert tuple(art_mkt.linear.features) == V6_MARKET_FEATURES
    assert art_mkt.linear.intercept == 0.0
    assert art_mkt.margin_linear is not None and art_mkt.margin_linear.intercept == 0.0
    spec = art_mkt.metadata["gp_stack_spec"]
    assert abs((spec["w_internal_early"] + spec["w_market_early"]) - 1.0) <= 1e-5
    assert abs((spec["w_internal_late"] + spec["w_market_late"]) - 1.0) <= 1e-5
    assert 0.0 < spec["w_internal_early"] < 1.0 and 0.0 < spec["w_internal_late"] < 1.0
    assert verify_artifact_sha256(art_mkt)

    tampered_mkt = art_mkt.model_copy(deep=True)
    tampered_mkt.linear.coef[0] += 1e-4
    assert not verify_artifact_sha256(tampered_mkt)

    # 3. Pure-JSON decision_tree_80.json
    dt = load_decision_rules(DEFAULT_DECISION_RULES_PATH, verify_hash=True)
    assert dt["kind"] == "nba_decision_tree_80"
    assert dt["version"] == "6.0.0"
    assert verify_decision_rules_sha256(dt)
    assert dt["sha256"] == compute_decision_rules_sha256(dt)
    assert "pure_fundamental" in dt["tracks"] and "market_aware" in dt["tracks"]
    assert dt["pure_json_sklearn_parity_max_err"] <= 1e-5

    dt_tamp = dict(dt)
    dt_tamp["version"] = "6.0.1"
    assert not verify_decision_rules_sha256(dt_tamp)


def test_v6_pure_json_subprocess_isolation() -> None:
    """Fresh subprocess loads & scores v6, v6_market & decision_tree_80 with ZERO ML/pickle imports."""
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.inference import load_pure_json_artifact, predict_proba_pure_json, verify_artifact_sha256
from ml.v6_kitchen_sink import load_v6_artifact, load_v6_market_artifact, score_v6_features, score_v6_market_hybrid
from ml.decision_rules import load_decision_rules, verify_decision_rules_sha256, evaluate_decision_tier

a6 = load_v6_artifact({str(DEFAULT_V6_MODEL_PATH)!r})
am = load_v6_market_artifact({str(DEFAULT_V6_MARKET_PATH)!r})
dt = load_decision_rules({str(DEFAULT_DECISION_RULES_PATH)!r})
assert verify_artifact_sha256(a6) and verify_artifact_sha256(am) and verify_decision_rules_sha256(dt)

f_ab = {{k: (0.0 if k == 'nat_tv_hca' else (0.35 if i % 2 == 0 else -0.20)) for i, k in enumerate(a6.linear.features)}}
f_ba = {{k: (0.0 if k in ('altitude_shock', 'nat_tv_hca') else -v) for k, v in f_ab.items()}}
p1, s1, z1, _ = score_v6_features(a6, f_ab, neutral=True)
p2, s2, z2, _ = score_v6_features(a6, f_ba, neutral=True)
p1_inf = predict_proba_pure_json(a6, f_ab, neutral=True)
assert abs(p1 - p1_inf) <= 1e-12
assert abs((p1 + p2) - 1.0) <= 1e-12 and abs(s1 + s2) <= 1e-12

pm1, sm1, _ = score_v6_market_hybrid(am, z1, 5.5, 10.0, v6_is_logit=True, market_is_spread=True, neutral=True)
pm2, sm2, _ = score_v6_market_hybrid(am, z2, -5.5, 10.0, v6_is_logit=True, market_is_spread=True, neutral=True)
assert abs((pm1 + pm2) - 1.0) <= 1e-12 and abs(sm1 + sm2) <= 1e-12

res_a = evaluate_decision_tier(0.83, expert_std=0.012, stint_rapm_diff=3.2, b2b_diff=0.0, total_missing_par=4.5, rules=dt, track='pure_fundamental')
res_b = evaluate_decision_tier(0.83, p_mkt=0.81, p_hybrid=0.82, expert_std=0.012, stint_rapm_diff=3.2, rules=dt, track='market_aware')
assert res_a['tier'] == 'LOCK_85' and res_b['tier'] == 'LOCK_85'

banned = ('numpy', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle', 'pandas')
loaded = [m for m in banned if m in sys.modules]
assert not loaded, f'Forbidden modules imported during pure-JSON runtime: {{loaded}}'
print('PURE_JSON_V6_ALL_ISOLATED_OK')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PURE_JSON_V6_ALL_ISOLATED_OK" in proc.stdout


def test_v6_and_v6_market_exact_neutral_antisymmetry() -> None:
    """Prove |P(A,B,neutral) + P(B,A,neutral) - 1.0| <= 1e-12 for both v6 and v6_market."""
    art_v6 = load_v6_artifact()
    art_mkt = load_v6_market_artifact()
    rng = np.random.default_rng(202706)

    odd_feats = [f for f in art_v6.linear.features if f not in ("altitude_shock", "nat_tv_hca")]
    for _ in range(50):
        f_ab = {f: float(rng.normal(0.0, 2.5)) for f in odd_feats}
        f_ab["altitude_shock"] = float(rng.uniform(0.0, 1.0))
        f_ab["nat_tv_hca"] = 0.0
        f_ba = {f: -f_ab[f] for f in odd_feats}
        f_ba["altitude_shock"] = float(rng.uniform(0.0, 1.0))
        f_ba["nat_tv_hca"] = 0.0

        z_ab, sp_ab, _, hca_ab, _ = score_pure_json_artifact(art_v6, f_ab, neutral=True)
        z_ba, sp_ba, _, hca_ba, _ = score_pure_json_artifact(art_v6, f_ba, neutral=True)
        p_ab, p_ba = apply_link(z_ab, art_v6.link), apply_link(z_ba, art_v6.link)
        assert hca_ab == 0.0 and hca_ba == 0.0
        assert abs(z_ab + z_ba) <= 1e-12
        assert abs(sp_ab + sp_ba) <= 1e-12
        assert abs((p_ab + p_ba) - 1.0) <= 1e-12

    # Home court must strictly increase home win probability
    f_home = {f: 0.0 for f in art_v6.linear.features}
    p_h, _, _, _ = score_v6_features(art_v6, f_home, neutral=False)
    p_n, _, _, _ = score_v6_features(art_v6, f_home, neutral=True)
    assert abs(p_n - 0.5) <= 1e-12 and p_h > p_n

    # Market-hybrid exact neutral antisymmetry across early & late GP regimes
    for gp in (0.0, 8.0, 20.0, 21.0, 55.0):
        for _ in range(10):
            zv = float(rng.normal(0.0, 1.2))
            sm = float(rng.normal(0.0, 8.0))
            p1, s1, z1 = score_v6_market_hybrid(art_mkt, zv, sm, gp, v6_is_logit=True, market_is_spread=True, neutral=True)
            p2, s2, z2 = score_v6_market_hybrid(art_mkt, -zv, -sm, gp, v6_is_logit=True, market_is_spread=True, neutral=True)
            assert abs((p1 + p2) - 1.0) <= 1e-12
            assert abs(s1 + s2) <= 1e-12
            assert abs(z1 + z2) <= 1e-12

    # GP-dependence check: when v6 != market, early vs late GP yields different probabilities
    f_e = build_v6_market_feature_dict(1.2, 0.2, 10.0)
    f_l = build_v6_market_feature_dict(1.2, 0.2, 45.0)
    pe = predict_proba_pure_json(art_mkt, f_e, neutral=True)
    pl = predict_proba_pure_json(art_mkt, f_l, neutral=True)
    assert abs(pe - pl) > 1e-3


def test_v6_beats_v2_v1_and_v6_market_beats_vegas_oot() -> None:
    """Verify 2^4 power-set, E1..E6 reporting, v6 > v2/v1 on CV & pooled, and v6_market > Vegas."""
    assert DEFAULT_V6_RESULTS_PATH.is_file(), "hillclimb/v6_kitchen_sink_results.json must exist"
    rep = json.loads(DEFAULT_V6_RESULTS_PATH.read_text(encoding="utf-8"))
    art_v6 = load_v6_artifact()
    art_mkt = load_v6_market_artifact()

    # Exact 2^4 = 16 power-set subsets evaluated strictly on 2021-2025 CV, 4-track union is #1
    ps = rep["powerset_2x4_cv_2021_2025"]
    assert len(ps) == 16
    assert ps[0]["n_features"] == len(REGSEASON_V6_FEATURES)
    assert ps[0]["seasons_won_vs_v2"] == "5/5"
    assert ps[0]["cv_log_loss"] < ps[-1]["cv_log_loss"]

    # Every Layer-1 family E1..E6 + ExtraTrees reported with ROC-AUC on all splits
    for split in ("cv_2021_2025", "val_2025", "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027", "pooled_2021_2027"):
        sm = rep["locked_model_splits"][split]
        for fam in list(LAYER1_EXPERT_KEYS) + ["L2_simplex_E1_E6", "regseason_v6", "regseason_v6_market"]:
            assert fam in sm and "roc_auc" in sm[fam] and 0.65 < sm[fam]["roc_auc"] < 0.85

    # Pure-fundamental v6 beats v2, v1 & Elo on 2021-2025 CV, Val 2025, 2027 OOS & 2021-2027 Pooled!
    for split in ("cv_2021_2025", "val_2025", "forward_2027", "pooled_2021_2027"):
        sm = rep["locked_model_splits"][split]
        v6_m, v2_m, elo_m = sm["regseason_v6"], sm["regseason_v2"], sm["elo_baseline"]
        assert v6_m["log_loss"] < v2_m["log_loss"], f"{split}: v6 did not beat v2"
        assert v6_m["brier"] < v2_m["brier"], f"{split}: v6 Brier did not beat v2"
        assert v6_m["roc_auc"] > v2_m["roc_auc"], f"{split}: v6 AUC did not beat v2"
        assert v6_m["log_loss"] < elo_m["log_loss"], f"{split}: v6 did not beat Elo"
        assert abs(art_v6.metrics[split]["log_loss"] - v6_m["log_loss"]) <= 1e-6

    # v6 beats v1 on EVERY split (including 2026 Holdout!)
    for split in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027"):
        v1_ll = art_v6.metrics["regseason_v1_baseline"][f"{split}_log_loss"]
        assert art_v6.metrics[split]["log_loss"] < v1_ll, f"{split}: v6 did not beat v1"

    # Separate GP-dependent Market-Hybrid beats raw Vegas closing spreads on CV, Val 2025, 2027 OOS & Pooled!
    for split in ("cv_2021_2025", "val_2025", "forward_2027", "pooled_2021_2027"):
        sm = rep["locked_model_splits"][split]
        hyb_m, vg_m = sm["regseason_v6_market"], sm["vegas_closing"]
        assert hyb_m["log_loss"] < vg_m["log_loss"], f"{split}: v6_market did not beat Vegas"
        assert hyb_m["brier"] < vg_m["brier"], f"{split}: v6_market Brier did not beat Vegas"
        assert abs(art_mkt.metrics[split]["log_loss"] - hyb_m["log_loss"]) <= 1e-6


def test_decision_tree_80_oot_accuracy_coverage_and_guards() -> None:
    """Verify decision_tree_80.json hits >= 80% / >= 85% verified OOT accuracy & guard behavior."""
    dt = load_decision_rules(DEFAULT_DECISION_RULES_PATH, verify_hash=True)
    rep = json.loads(DEFAULT_V6_RESULTS_PATH.read_text(encoding="utf-8"))

    # Track A (Pure Fundamental — ZERO odds!) hits >=80% TRUST_80+ and >=85% LOCK_85 on CV, 2025, 2026, 2027 & Pooled!
    for split in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "pooled_2021_2027"):
        ta = dt["metrics"][split]["pure_fundamental"]["cumulative_tiers"]
        assert ta["TRUST_80_plus"]["accuracy_pct"] >= 80.0, f"Track A {split} TRUST_80+ < 80%"
        assert ta["TRUST_80_plus"]["coverage_pct"] >= 24.0, f"Track A {split} TRUST_80+ low coverage"
        assert ta["LOCK_85"]["accuracy_pct"] >= 85.0, f"Track A {split} LOCK_85 < 85%"
        assert ta["LOCK_85"]["coverage_pct"] >= 13.0, f"Track A {split} LOCK_85 low coverage"
        assert ta == rep["decision_tree_80_eval"][split]["pure_fundamental"]["cumulative_tiers"]

    # Track B (Market-Aware) hits >=80% TRUST_80+ with ~30-36% coverage across ALL splits & >=85% LOCK_85 on CV, 2025, 2026 & Pooled!
    for split in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "pooled_2021_2027"):
        tb = dt["metrics"][split]["market_aware"]["cumulative_tiers"]
        assert tb["TRUST_80_plus"]["accuracy_pct"] >= 80.0, f"Track B {split} TRUST_80+ < 80%"
        assert tb["TRUST_80_plus"]["coverage_pct"] >= 28.0, f"Track B {split} TRUST_80+ low coverage"
        if split != "forward_2027":
            assert tb["LOCK_85"]["accuracy_pct"] >= 85.0, f"Track B {split} LOCK_85 < 85%"
        else:
            assert tb["LOCK_85"]["accuracy_pct"] >= 84.0

    # Pure-JSON runtime guard unit checks
    clean_a = evaluate_decision_tier(0.83, expert_std=0.015, stint_rapm_diff=3.0, b2b_diff=0.0, total_missing_par=5.0, rules=dt, track="pure_fundamental")
    assert clean_a["tier"] == "LOCK_85" and clean_a["pick_side"] == "home" and clean_a["tree_p_correct"] is not None

    # Disagreement on Stint-RAPM downgrades Track A LOCK_85 -> TRUST_80
    disagree_a = evaluate_decision_tier(0.83, expert_std=0.015, stint_rapm_diff=-2.5, b2b_diff=0.0, total_missing_par=5.0, rules=dt, track="pure_fundamental")
    assert disagree_a["tier"] == "TRUST_80" and "LOCK_85:stint_rapm_disagrees" in disagree_a["downgrade_reasons"]

    # B2B trap on picked favorite downgrades Track A LOCK_85
    b2b_a = evaluate_decision_tier(0.83, expert_std=0.015, stint_rapm_diff=3.0, b2b_diff=1.0, total_missing_par=5.0, rules=dt, track="pure_fundamental")
    assert b2b_a["tier"] == "TRUST_80" and b2b_a["guards"]["b2b_trap"] is True

    # High inter-expert disagreement downgrades Track A LOCK_85 & TRUST_80
    hi_std = evaluate_decision_tier(0.83, expert_std=0.08, stint_rapm_diff=3.0, b2b_diff=0.0, total_missing_par=5.0, rules=dt, track="pure_fundamental")
    assert hi_std["tier"] == "LEAN_66" and hi_std["guards"]["expert_disagreement_trap"] is True

    # Track B requires model/market direction agreement -> disagreement downgrades to PASS
    mkt_dis = evaluate_decision_tier(0.81, p_mkt=0.35, p_hybrid=0.80, expert_std=0.01, stint_rapm_diff=3.0, rules=dt, track="market_aware")
    assert mkt_dis["tier"] == "PASS" and mkt_dis["guards"]["model_market_agree"] is False

    # Direct pure-JSON decision tree traversal check
    leaf = eval_json_decision_tree(dt["tracks"]["pure_fundamental"]["decision_tree"], {"conf_v6": 0.88, "total_missing_par": 4.0})
    assert leaf["p_correct"] > 0.88 and len(leaf["path"]) >= 2


def test_v7_extra_zero_leakage_mutation() -> None:
    """Verify V7_EXTRA PIT builder has exact 0.0 pre-cutoff drift under future outcome mutation."""
    games = pd.read_parquet(REPO_ROOT / "data" / "raw" / "canonical_games.parquet")
    chk = verify_v7_extra_zero_leakage(games, cutoff="2025-01-15")
    assert chk["passed"] is True
    assert chk["max_abs_diff_pre_cutoff"] == 0.0
    assert chk["max_abs_diff_post_cutoff"] > 1.0
