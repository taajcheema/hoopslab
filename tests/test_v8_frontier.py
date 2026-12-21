"""Verification tests for HoopsLab RegSeason v8 Frontier, Embedded Sigma & OOF Parquet."""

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

from ml.hetero_sigma import build_even_volatility_features, verify_hetero_sigma_sha256
from ml.inference import compute_artifact_sha256, predict_proba_pure_json, verify_artifact_sha256
from ml.regseason_model import score_dataframe_pure_json
from ml.v8_frontier import (
    DEFAULT_V8_MODEL_PATH,
    DEFAULT_V8_OOF_PARQUET_PATH,
    DEFAULT_V8_RESULTS_PATH,
    LIVE_TEAM_FEATURE_KEYS_V8,
    REGSEASON_V8_FEATURES,
    V8_ADDED_FEATURES,
    V8_NEUTRAL_ZERO_FEATURES,
    load_v8_artifact,
    score_v8_features,
)


def test_v8_artifact_schema_sha256_sigma_and_prior_intact() -> None:
    """Validate regseason_v8.json schema, SHA-256, embedded sigma_linear & prior v1..v7 intact."""
    for prior in (
        "regseason_v1.json", "regseason_v2.json", "regseason_v3.json", "regseason_v4.json",
        "regseason_v5.json", "regseason_v6.json", "regseason_v6_market.json",
        "regseason_v7.json", "regseason_v7_market.json",
    ):
        assert (REPO_ROOT / "data" / "models" / prior).is_file(), f"Prior artifact {prior} must stay intact"

    assert DEFAULT_V8_MODEL_PATH.is_file()
    art_v8 = load_v8_artifact(DEFAULT_V8_MODEL_PATH)
    assert art_v8.schema_version == 1
    assert art_v8.kind == "nba_regseason_v7"
    assert art_v8.version == "8.0.0"
    assert art_v8.metadata.get("model_family") == "nba_regseason_v8"
    assert art_v8.link == "logit"
    assert art_v8.train_seasons == list(range(2016, 2027))
    assert art_v8.val_seasons == [2025]
    assert art_v8.holdout_seasons == [2026]
    assert len(art_v8.linear.features) == 39
    assert tuple(art_v8.linear.features) == REGSEASON_V8_FEATURES
    assert art_v8.margin_linear is not None and tuple(art_v8.margin_linear.features) == REGSEASON_V8_FEATURES
    assert art_v8.calibration["neutral"].intercept == 0.0
    assert all(abs(m) <= 1e-12 for m in art_v8.linear.mean)
    assert art_v8.metadata.get("market_spreads_excluded") is True
    assert tuple(art_v8.metadata.get("added_v8_features", ())) == V8_ADDED_FEATURES
    assert verify_artifact_sha256(art_v8) and art_v8.sha256 == compute_artifact_sha256(art_v8)

    tampered = art_v8.model_copy(deep=True)
    tampered.linear.coef[0] += 1e-5
    assert not verify_artifact_sha256(tampered)

    sig8 = art_v8.metadata["sigma_linear"]
    assert verify_hetero_sigma_sha256(sig8) and sig8["objective"] == "t10" and sig8["nonneg"] is True
    assert not verify_hetero_sigma_sha256(dict(sig8, b0=sig8["b0"] + 0.01))

    documented = {f for spec in LIVE_TEAM_FEATURE_KEYS_V8.values() for f in spec["produces_matchup_features"]}
    assert documented == set(REGSEASON_V8_FEATURES)


def test_v8_pure_json_subprocess_isolation() -> None:
    """Fresh subprocess loads & scores regseason_v8.json + sigma_linear with ZERO ML/numpy imports."""
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.inference import predict_proba_pure_json, verify_artifact_sha256
from ml.hetero_sigma import build_even_volatility_features, verify_hetero_sigma_sha256
from ml.v8_frontier import V8_NEUTRAL_ZERO_FEATURES, load_v8_artifact, score_v8_features

a8 = load_v8_artifact({str(DEFAULT_V8_MODEL_PATH)!r})
assert verify_artifact_sha256(a8) and verify_hetero_sigma_sha256(a8.metadata['sigma_linear'])

zset = set(V8_NEUTRAL_ZERO_FEATURES)
f_ab = {{k: (0.0 if k in zset else (0.35 if i % 2 == 0 else -0.20)) for i, k in enumerate(a8.linear.features)}}
f_ba = {{k: (0.0 if k in zset else -v) for k, v in f_ab.items()}}
ev_ab = build_even_volatility_features(home_pace=101.2, away_pace=97.4, home_three_rate=0.41, away_three_rate=0.35, home_missing_par=4.2, away_missing_par=1.5, home_b2b=1.0, away_b2b=0.0, min_gp=22.0, mu_pred=5.2, altitude_shock=1.0, neutral=True)
ev_ba = build_even_volatility_features(home_pace=97.4, away_pace=101.2, home_three_rate=0.35, away_three_rate=0.41, home_missing_par=1.5, away_missing_par=4.2, home_b2b=0.0, away_b2b=1.0, min_gp=22.0, mu_pred=-5.2, altitude_shock=1.0, neutral=True)
p1, s1, sg1, z1, _ = score_v8_features(a8, f_ab, even_features=ev_ab, neutral=True)
p2, s2, sg2, z2, _ = score_v8_features(a8, f_ba, even_features=ev_ba, neutral=True)
assert abs(p1 - predict_proba_pure_json(a8, f_ab, neutral=True)) <= 1e-12
assert abs((p1 + p2) - 1.0) <= 1e-12 and abs(s1 + s2) <= 1e-12 and abs(z1 + z2) <= 1e-12 and abs(sg1 - sg2) <= 1e-12

banned = ('numpy', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle', 'pandas')
loaded = [m for m in banned if m in sys.modules]
assert not loaded, f'Forbidden modules loaded: {{loaded}}'
print('PURE_JSON_V8_ISOLATED_OK')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PURE_JSON_V8_ISOLATED_OK" in proc.stdout


def test_v8_neutral_antisymmetry_and_sigma_even_symmetry() -> None:
    """Prove neutral-site antisymmetry <= 1e-12 AND sigma_i even symmetry <= 1e-12."""
    art_v8 = load_v8_artifact()
    rng = np.random.default_rng(202808)
    zset = set(V8_NEUTRAL_ZERO_FEATURES)
    odd_feats = [f for f in art_v8.linear.features if f not in zset]

    for _ in range(60):
        f_ab = {f: float(rng.normal(0.0, 2.5)) for f in odd_feats}
        f_ba = {f: -f_ab[f] for f in odd_feats}
        for zf in zset:
            f_ab[zf] = float(rng.uniform(-1.0, 1.0))
            f_ba[zf] = float(rng.uniform(-1.0, 1.0))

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
            p1, s1, sg1, z1, _ = score_v8_features(art_v8, f_ab, even_features=ev_ab, neutral=True, sigma_gamma=gamma)
            p2, s2, sg2, z2, _ = score_v8_features(art_v8, f_ba, even_features=ev_ba, neutral=True, sigma_gamma=gamma)
            assert abs((p1 + p2) - 1.0) <= 1e-12
            assert abs(s1 + s2) <= 1e-12
            assert abs(z1 + z2) <= 1e-12
            assert abs(sg1 - sg2) <= 1e-12

    f_zero = {f: 0.0 for f in art_v8.linear.features}
    p_h, _, _, _, _ = score_v8_features(art_v8, f_zero, neutral=False)
    p_n, _, _, _, _ = score_v8_features(art_v8, f_zero, neutral=True)
    assert abs(p_n - 0.5) <= 1e-12 and p_h > p_n


def test_v8_oof_parquet_contract_and_2027_json_parity() -> None:
    """Verify gitignored oof_v8_preds.parquet contract (7,644 rows, all required cols) & 2027 JSON parity."""
    assert DEFAULT_V8_OOF_PARQUET_PATH.is_file()
    df = pd.read_parquet(DEFAULT_V8_OOF_PARQUET_PATH)
    assert len(df) == 7644
    assert sorted(int(s) for s in df["season"].unique()) == [2021, 2022, 2023, 2024, 2025, 2026, 2027]

    required = [
        "game_id", "season", "game_date", "home_team", "away_team", "home_win", "margin_home",
        "mu_v8", "z_v8", "p_v8", "sigma_v8", "sigma_ratio_v8", "p_v7", "mu_v7", "p_mkt", "vegas_spread",
        "min_gp", "games_rem_min", "month", "total_missing_par", "star_out_b2b_stack",
        "ff_skill_mov_diff", "opp_repl_savings", "expert_std_spread", "stint_rapm_diff",
        "b2b_diff", "close_win_luck_diff", "home_prior_cont_played", "away_prior_cont_played",
        "max_churn", "clinched_seed_lock_diff", "playin_cutline_urgency_diff",
        *REGSEASON_V8_FEATURES,
    ]
    missing = [c for c in required if c not in df.columns]
    assert not missing, f"Missing columns in oof_v8_preds.parquet: {missing}"

    no_nan_cols = [c for c in required if c not in ("p_mkt", "vegas_spread")]
    for c in no_nan_cols:
        assert int(df[c].isna().sum()) == 0, f"Unexpected NaNs in {c}"

    # Verify exact reconstructed continuity parity against prior_cont_played_diff
    diff_err = float(np.max(np.abs((df["home_prior_cont_played"] - df["away_prior_cont_played"]) - df["prior_cont_played_diff"])))
    assert diff_err <= 1e-12

    # Verify production regseason_v8.json matches strictly-OOT 2027 rows in parquet
    art_v8 = load_v8_artifact()
    df27 = df[df["season"] == 2027].reset_index(drop=True)
    assert len(df27) == 411
    p27, sp27 = score_dataframe_pure_json(art_v8, df27, list(REGSEASON_V8_FEATURES))
    assert float(np.max(np.abs(p27 - df27["p_v8"].to_numpy()))) <= 1e-6
    assert float(np.max(np.abs(sp27 - df27["mu_v8"].to_numpy()))) <= 1e-4


def test_v8_zero_leakage_and_promotion_bar() -> None:
    """Verify Wave 1 + Wave 2 zero-leakage provenance, Stage 1-2 completeness & strict v8 > v7 promotion bar."""
    assert DEFAULT_V8_RESULTS_PATH.is_file()
    rep = json.loads(DEFAULT_V8_RESULTS_PATH.read_text(encoding="utf-8"))

    integ = rep["integrity"]
    assert integ["selection_strictly_2021_2025_cv"] is True
    assert integ["market_spreads_excluded_from_v8"] is True
    assert integ["promotion_gate_passed"] is True
    assert integ["neutral_antisymmetry_passed"] is True
    assert integ["pure_json_subprocess_isolation"]["passed"] is True

    # Wave 1 zero-leakage provenance
    for w1_path, key_path in (
        ("hillclimb/v8a_seeding_results.json", ("integrity", "zero_leakage_mutation_audit", "passed")),
        ("hillclimb/v8b_turnover_results.json", ("integrity", "zero_leakage_passed")),
        ("hillclimb/v8c_splits_results.json", ("integrity", "zero_leakage_passed")),
    ):
        obj = json.loads((REPO_ROOT / w1_path).read_text(encoding="utf-8"))
        for k in key_path:
            obj = obj[k]
        assert obj is True, f"Wave 1 zero-leakage gate failed for {w1_path}"

    # Stage 1 & 2 completeness
    ps = rep["stage1b_powerset_2x3_cv_2021_2025"]
    assert len(ps) == 8
    assert ps[0]["subset"] == "v8a+v8b+v8c" and ps[0]["n_features"] == 39
    assert ps[0]["ll_seasons_won_vs_v7"] == "5/5" and ps[0]["mae_seasons_won_vs_v7"] == "5/5"
    assert len(rep["stage2a_loo_backward_pruning_cv_2021_2025"]) == 33
    hp = rep["stage2b_bounded_hyperparam_and_simplex_grid_cv_2021_2025"]
    assert len(hp["ridge_alpha"]) == 5 and len(hp["huber_grid"]) == 12
    assert len(hp["link"]) == 4 and len(hp["recent_cal_yrs"]) == 4 and len(hp["simplex"]) == 6

    # Strict promotion bar: v8 beats v7 on CV 2021-2025 AND Pooled 2021-2027 on LL, Games Correct, MAE & RMSE
    for sk, exp_n in (
        ("cv_2021_2025", 6002), ("val_2025", 1231), ("holdout_2026", 1231),
        ("forward_2027", 411), ("recent_2025_2027", 2873), ("pooled_2021_2027", 7644),
    ):
        assert rep["locked_splits"][sk]["regseason_v8"]["games_total"] == exp_n

    for sk in ("cv_2021_2025", "pooled_2021_2027"):
        r = rep["locked_splits"][sk]["regseason_v8"]
        assert r["delta_ll_bps_vs_v7"] < 0.0, f"{sk}: v8 did not beat v7 on LogLoss"
        assert r["delta_games_vs_v7"] > 0, f"{sk}: v8 did not beat v7 on Games Correct"
        assert r["delta_mae_vs_v7"] < 0.0, f"{sk}: v8 did not beat v7 on Margin MAE"
        assert r["delta_rmse_vs_v7"] < 0.0, f"{sk}: v8 did not beat v7 on Margin RMSE"
        assert rep["locked_splits"][sk]["sigma_margin_nll"]["delta_t10_nll_bps"] < 0.0
