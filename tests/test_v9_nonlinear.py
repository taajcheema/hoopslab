"""Verification tests for HoopsLab v9 Track 5 Solo Non-Linear Paradigms on `v8` Residuals."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.bilinear_matchup import (
    DEF_STYLE_FEATURES_16,
    GBDT_ODD_FEATURES,
    GBDT_RESIDUAL_FEATURES,
    GBDT_VENUE_ZERO_FEATURES,
    OFF_STYLE_FEATURES_16,
    combine_v8_and_nonlinear,
    compute_nonlinear_spec_sha256,
    eval_bilinear_matchup,
    eval_interaction_residual,
    eval_json_tree_ensemble,
    fit_antisym_gbdt_residual_spec,
    fit_bilinear_residual_spec,
    fit_interaction_residual_spec,
    load_nonlinear_spec,
    save_nonlinear_spec,
    verify_nonlinear_pure_json_subprocess_isolation,
    verify_nonlinear_spec_sha256,
    verify_pit_team_style_zero_leakage,
)
from ml.v8_frontier import DEFAULT_V8_MODEL_PATH, DEFAULT_V8_OOF_PARQUET_PATH, load_v8_artifact, score_v8_features

RESULTS_PATH = REPO_ROOT / "hillclimb" / "v9_nonlinear_results.json"
NONLINEAR_MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v8_nonlinear.json"


def _make_synthetic_training_frame(n: int = 420, seed: int = 202905) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {
        "season": rng.choice([2021, 2022, 2023, 2024], size=n),
        "mu_v8": rng.normal(0.0, 6.0, size=n),
        "sigma_v8": rng.uniform(12.2, 15.2, size=n),
        "sigma_ratio_v8": rng.uniform(0.93, 1.09, size=n),
        "total_missing_par": rng.uniform(0.0, 14.0, size=n),
        "star_out_b2b_stack": rng.uniform(0.0, 8.0, size=n),
        "min_gp": rng.uniform(1.0, 80.0, size=n),
        "games_rem_min": rng.uniform(1.0, 80.0, size=n),
        "clinched_seed_lock_diff": rng.normal(0.0, 0.2, size=n),
        "max_churn": rng.uniform(0.0, 0.4, size=n),
        "opp_repl_savings_even": rng.normal(0.0, 1.5, size=n),
        "ff_skill_mov_diff": rng.normal(0.0, 3.0, size=n),
        "b2b_diff": rng.choice([-1.0, 0.0, 1.0], size=n),
        "altitude_shock": rng.choice([0.0, 1.0], size=n, p=[0.9, 0.1]),
        "west_to_east_tz_jetlag": rng.choice([-1.0, 0.0, 1.0], size=n, p=[0.1, 0.8, 0.1]),
        "active_par_diff": rng.normal(0.0, 5.0, size=n),
        "net_v8": rng.normal(0.0, 6.0, size=n),
        "injury_adj_pts": rng.normal(0.0, 2.5, size=n),
    }
    data["z_v8"] = data["mu_v8"] / 7.1
    data["margin_home"] = data["mu_v8"] + rng.normal(0.0, 13.0, size=n)
    data["home_win"] = (data["margin_home"] > 0.0).astype(float)
    for c in OFF_STYLE_FEATURES_16:
        data[f"h_off_{c}"] = rng.normal(0.0, 0.05, size=n)
        data[f"a_off_{c}"] = rng.normal(0.0, 0.05, size=n)
    for c in DEF_STYLE_FEATURES_16:
        data[f"h_def_{c}"] = rng.normal(0.0, 0.05, size=n)
        data[f"a_def_{c}"] = rng.normal(0.0, 0.05, size=n)
    return pd.DataFrame(data)


def test_all_three_paradigms_exact_neutral_antisymmetry_and_sha256(tmp_path: Path) -> None:
    """Prove <= 1e-12 neutral antisymmetry, SHA-256 verification, and tamper rejection across Paradigms A, B, C."""
    df = _make_synthetic_training_frame()
    sp_a = fit_bilinear_residual_spec(df, reg_lambda=500.0, rank=3, alpha=0.5, league_centered=True)
    sp_lgb_m = fit_antisym_gbdt_residual_spec(df, engine="lgb", target_space="margin", max_depth=3, min_child_samples=40, n_estimators=20, lam=0.5)
    sp_lgb_z = fit_antisym_gbdt_residual_spec(df, engine="lgb", target_space="logit", max_depth=2, min_child_samples=40, n_estimators=20, lam=0.5)
    sp_xgb_m = fit_antisym_gbdt_residual_spec(df, engine="xgb", target_space="margin", max_depth=3, min_child_samples=40, n_estimators=20, lam=0.5)
    sp_xgb_z = fit_antisym_gbdt_residual_spec(df, engine="xgb", target_space="logit", max_depth=2, min_child_samples=40, n_estimators=20, lam=0.5)
    sp_c = fit_interaction_residual_spec(
        df,
        [
            {"kind": "tanh_abs_even_centered", "sign_key": "mu_v8", "tau": 2.0, "mag_key": "net_v8", "even_key": "sigma_ratio_v8", "even_center": None},
            {"kind": "odd_x_even_centered", "odd_key": "active_par_diff", "even_key": "sigma_ratio_v8", "even_center": None},
            {"kind": "odd_x_abs_odd", "odd_key": "injury_adj_pts", "abs_key": "b2b_diff"},
            {"kind": "odd_x_exp_decay", "odd_key": "mu_v8", "decay_key": "min_gp", "decay_scale": 15.0},
            {"kind": "odd_x_late_ramp", "odd_key": "mu_v8", "rem_key": "games_rem_min", "ramp_cap": 15.0},
        ],
        reg_lambda=25.0, target_space="logit", update_margin=True,
    )

    for nm, sp in (("a", sp_a), ("lgb_m", sp_lgb_m), ("lgb_z", sp_lgb_z), ("xgb_m", sp_xgb_m), ("xgb_z", sp_xgb_z), ("c", sp_c)):
        p = save_nonlinear_spec(sp, tmp_path / f"{nm}.json")
        loaded = load_nonlinear_spec(p, verify_hash=True)
        assert verify_nonlinear_spec_sha256(loaded) and loaded["sha256"] == compute_nonlinear_spec_sha256(loaded)
        tampered = dict(loaded, link_scale_s=float(loaded["link_scale_s"]) + 0.05)
        assert not verify_nonlinear_spec_sha256(tampered)

    rng = np.random.default_rng(77)
    odd_s, ven_s = set(GBDT_ODD_FEATURES), set(GBDT_VENUE_ZERO_FEATURES)
    for _ in range(60):
        ho = {c: float(rng.normal(0.0, 0.08)) for c in OFF_STYLE_FEATURES_16}
        ao = {c: float(rng.normal(0.0, 0.08)) for c in OFF_STYLE_FEATURES_16}
        hd = {c: float(rng.normal(0.0, 0.08)) for c in DEF_STYLE_FEATURES_16}
        ad = {c: float(rng.normal(0.0, 0.08)) for c in DEF_STYLE_FEATURES_16}
        dm1, dz1 = eval_bilinear_matchup(sp_a, ho, ao, hd, ad)
        dm2, dz2 = eval_bilinear_matchup(sp_a, ao, ho, ad, hd)
        assert abs(dm1 + dm2) <= 1e-12 and abs(dz1 + dz2) <= 1e-12

        fab = {c: float(rng.normal(0.0, 3.0)) for c in GBDT_RESIDUAL_FEATURES}
        fba = {c: (float(rng.uniform(-1.0, 1.0)) if c in ven_s else (-v if c in odd_s else v)) for c, v in fab.items()}
        for sg in (sp_lgb_m, sp_lgb_z, sp_xgb_m, sp_xgb_z):
            g1, gz1 = eval_json_tree_ensemble(sg, fab, neutral=True)
            g2, gz2 = eval_json_tree_ensemble(sg, fba, neutral=True)
            assert abs(g1 + g2) <= 1e-12 and abs(gz1 + gz2) <= 1e-12

        mu_v, net_v, ap_v, inj_v, b2b_v = [float(rng.normal(0.0, 4.0)) for _ in range(5)]
        sr_v, mgp_v, grem_v = float(rng.uniform(0.92, 1.12)), float(rng.uniform(1.0, 75.0)), float(rng.uniform(1.0, 75.0))
        cab = {"mu_v8": mu_v, "net_v8": net_v, "active_par_diff": ap_v, "injury_adj_pts": inj_v, "b2b_diff": b2b_v, "sigma_ratio_v8": sr_v, "min_gp": mgp_v, "games_rem_min": grem_v, "altitude_shock": 1.0}
        cba = {"mu_v8": -mu_v, "net_v8": -net_v, "active_par_diff": -ap_v, "injury_adj_pts": -inj_v, "b2b_diff": -b2b_v, "sigma_ratio_v8": sr_v, "min_gp": mgp_v, "games_rem_min": grem_v, "altitude_shock": 0.2}
        cm1, cz1 = eval_interaction_residual(sp_c, cab, neutral=True)
        cm2, cz2 = eval_interaction_residual(sp_c, cba, neutral=True)
        p1, s1, z1 = combine_v8_and_nonlinear(mu_v / 7.1, mu_v, cm1, cz1)
        p2, s2, z2 = combine_v8_and_nonlinear(-mu_v / 7.1, -mu_v, cm2, cz2)
        assert abs(cm1 + cm2) <= 1e-12 and abs(cz1 + cz2) <= 1e-12
        assert abs((p1 + p2) - 1.0) <= 1e-12 and abs(s1 + s2) <= 1e-12 and abs(z1 + z2) <= 1e-12


def test_native_vs_pure_json_tree_and_subprocess_isolation(tmp_path: Path) -> None:
    """Verify bit-exact LightGBM/XGBoost JSON export parity and fresh-subprocess zero-ML-imports isolation."""
    df = _make_synthetic_training_frame(n=360, seed=911)
    fl = list(GBDT_RESIDUAL_FEATURES)
    sp_a = fit_bilinear_residual_spec(df, reg_lambda=500.0, rank=2, alpha=0.5, league_centered=True)
    sp_lgb = fit_antisym_gbdt_residual_spec(df, fl, engine="lgb", target_space="margin", max_depth=3, min_child_samples=30, n_estimators=25, learning_rate=0.04, lam=0.4, seed=123)
    sp_xgb = fit_antisym_gbdt_residual_spec(df, fl, engine="xgb", target_space="margin", max_depth=3, min_child_samples=30, n_estimators=25, learning_rate=0.04, lam=0.4, seed=123)
    sp_c = fit_interaction_residual_spec(df, [{"kind": "odd_x_even_centered", "odd_key": "active_par_diff", "even_key": "sigma_ratio_v8", "even_center": None}], reg_lambda=50.0, target_space="logit")

    # Verify native LightGBM & XGBoost match pure-stdlib JSON tree evaluation
    odd = set(GBDT_ODD_FEATURES)
    X = df[fl].to_numpy(float)
    X_sw = X.copy()
    for i, f in enumerate(fl):
        if f in odd:
            X_sw[:, i] = -X_sw[:, i]
    X_aug = np.vstack([X, X_sw])
    sw = 0.85 ** (float(df["season"].max()) - df["season"].to_numpy(float)); sw *= len(df) / float(np.sum(sw)); sw_aug = np.concatenate([sw, sw])
    r = df["margin_home"].to_numpy(float) - df["mu_v8"].to_numpy(float); y_aug = np.concatenate([r, -r])
    m_lgb = lgb.LGBMRegressor(max_depth=3, num_leaves=8, min_child_samples=30, n_estimators=25, learning_rate=0.04, colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_lambda=20.0, random_state=123, verbosity=-1, n_jobs=4).fit(X_aug, y_aug, sample_weight=sw_aug)
    m_xgb = xgb.XGBRegressor(max_depth=3, min_child_weight=30.0, n_estimators=25, learning_rate=0.04, colsample_bytree=0.7, subsample=0.8, reg_lambda=20.0, base_score=0.0, random_state=123, verbosity=0, n_jobs=4).fit(X_aug, y_aug, sample_weight=sw_aug)
    p_lgb = 0.4 * 0.5 * (m_lgb.predict(X[:40]) - m_lgb.predict(X_sw[:40]))
    p_xgb = 0.4 * 0.5 * (m_xgb.predict(X[:40]) - m_xgb.predict(X_sw[:40]))
    for i in range(40):
        fd = {c: float(X[i, j]) for j, c in enumerate(fl)}
        assert abs(eval_json_tree_ensemble(sp_lgb, fd, neutral=False)[0] - float(p_lgb[i])) <= 1e-12
        assert abs(eval_json_tree_ensemble(sp_xgb, fd, neutral=False)[0] - float(p_xgb[i])) <= 1e-6

    iso = verify_nonlinear_pure_json_subprocess_isolation(
        {
            "bilinear": save_nonlinear_spec(sp_a, tmp_path / "b.json"),
            "gbdt_lgb": save_nonlinear_spec(sp_lgb, tmp_path / "l.json"),
            "gbdt_xgb": save_nonlinear_spec(sp_xgb, tmp_path / "x.json"),
            "interaction": save_nonlinear_spec(sp_c, tmp_path / "c.json"),
        },
        v8_model_path=DEFAULT_V8_MODEL_PATH,
    )
    assert iso["passed"] is True and iso["banned_imports_count"] == 0


def test_pit_team_style_5v5_zero_leakage_mutation_audit() -> None:
    """Mutate canonical games & shot quality >= cutoff; prove exact 0.0 pre-cutoff drift."""
    games = pd.read_parquet(REPO_ROOT / "data" / "raw" / "canonical_games.parquet")
    sq = pd.read_parquet(REPO_ROOT / "data" / "raw" / "pit_shot_quality.parquet")
    audit = verify_pit_team_style_zero_leakage(games, sq, cutoff="2025-01-15")
    assert audit["passed"] is True
    assert audit["checked_pre_games"] > 1000
    assert audit["max_abs_diff_pre_cutoff"] == 0.0
    assert audit["max_abs_diff_post_cutoff"] > 0.01


def test_v9_nonlinear_results_integrity_and_honest_reject_gate() -> None:
    """Validate v9_nonlinear_results.json provenance, exact v8 baseline parity, and honest REJECT decision."""
    assert RESULTS_PATH.is_file(), "hillclimb/v9_nonlinear_results.json must exist"
    assert DEFAULT_V8_MODEL_PATH.is_file() and DEFAULT_V8_OOF_PARQUET_PATH.is_file()
    rep = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    integ = rep["integrity"]
    assert integ["selection_strictly_2021_2025_cv"] is True
    assert integ["zero_2026_2027_peeking"] is True
    assert integ["pit_team_style_zero_leakage_audit"]["passed"] is True
    assert integ["pit_team_style_zero_leakage_audit"]["max_abs_diff_pre_cutoff"] == 0.0
    pja = integ["pure_json_parity_antisymmetry_isolation"]
    assert pja["all_parity_passed"] is True
    assert pja["all_neutral_antisymmetry_passed"] is True
    assert pja["pure_json_subprocess_isolation"]["passed"] is True
    assert pja["pure_json_subprocess_isolation"]["banned_imports_count"] == 0

    # Exact linear v8 baseline verification
    v8b = rep["v8_linear_baseline"]
    assert v8b["cv_2021_2025"]["games_correct"] == 4044 and v8b["cv_2021_2025"]["games_total"] == 6002
    assert abs(v8b["cv_2021_2025"]["log_loss"] - 0.603424) <= 1e-5
    assert abs(v8b["holdout_2026"]["log_loss"] - 0.58290) <= 1e-5
    assert v8b["pooled_2021_2027"]["games_correct"] == 5175 and v8b["pooled_2021_2027"]["games_total"] == 7644
    assert abs(v8b["pooled_2021_2027"]["log_loss"] - 0.600649) <= 1e-5
    assert abs(v8b["pooled_2021_2027"]["margin_mae"] - 10.6675) <= 1e-4

    # All 3 paradigms evaluated across all 6 splits & honest REJECT (no bloated artifact written)
    for k in ("paradigm_A_bilinear_5v5", "paradigm_B_residual_gbdt", "paradigm_C_pairwise_interactions"):
        assert rep["verdicts"][k]["verdict"] == "REJECT"
        assert rep["verdicts"][k]["promoted"] is False
    assert integ["any_paradigm_promoted"] is False
    assert integ["nonlinear_model_artifact_written"] is False
    assert not NONLINEAR_MODEL_PATH.exists(), "Must NOT write regseason_v8_nonlinear.json when all paradigms REJECT"

    # Verify regseason_v8.json stays intact & neutral-antisymmetric
    art_v8 = load_v8_artifact(DEFAULT_V8_MODEL_PATH)
    pn, _, _, _, _ = score_v8_features(art_v8, {f: 0.0 for f in art_v8.linear.features}, neutral=True)
    assert abs(pn - 0.5) <= 1e-12
