"""Verification tests for HoopsLab RegSeason v10 Frontier, v10 Market Hybrid & Dec 19-20 Audit."""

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
from ml.v8_frontier import load_v8_artifact
from ml.v8_market_shock import DEFAULT_BACKTEST_MATRIX_PATH, compute_shock_gate_weight, load_v8_market_artifact
from ml.v10_frontier import (
    DEFAULT_V10_MARKET_PATH,
    DEFAULT_V10_MODEL_PATH,
    DEFAULT_V10_OOF_PARQUET_PATH,
    DEFAULT_V10_RESULTS_PATH,
    LIVE_TEAM_FEATURE_KEYS_V10,
    REGSEASON_V10_FEATURES,
    V10_ADDED_FEATURES,
    V10_MARKET_FEATURES,
    V10_NEUTRAL_ZERO_FEATURES,
    V10_REPLACED_FEATURES,
    load_v10_artifact,
    load_v10_market_artifact,
    score_v10_features,
    score_v10_market_shock,
)


def test_v10_artifacts_schema_sha256_sigma_and_prior_intact() -> None:
    """Validate regseason_v10.json & regseason_v10_market.json schemas, SHA-256, sigma & prior v1..v8 intact."""
    for prior in (
        "regseason_v1.json", "regseason_v2.json", "regseason_v3.json", "regseason_v4.json",
        "regseason_v5.json", "regseason_v6.json", "regseason_v6_market.json",
        "regseason_v7.json", "regseason_v7_market.json", "regseason_v8.json", "regseason_v8_market.json",
    ):
        assert (REPO_ROOT / "data" / "models" / prior).is_file(), f"Prior artifact {prior} must stay intact"
    assert verify_artifact_sha256(load_v8_artifact())
    assert verify_artifact_sha256(load_v8_market_artifact())

    assert DEFAULT_V10_MODEL_PATH.is_file()
    art10 = load_v10_artifact(DEFAULT_V10_MODEL_PATH)
    assert art10.schema_version == 1 and art10.kind == "nba_regseason_v7" and art10.version == "10.0.0"
    assert art10.metadata.get("model_family") == "nba_regseason_v10"
    assert art10.link == "logit"
    assert art10.train_seasons == list(range(2016, 2027))
    assert art10.val_seasons == [2025] and art10.holdout_seasons == [2026]
    assert len(art10.linear.features) == 40 and tuple(art10.linear.features) == REGSEASON_V10_FEATURES
    assert art10.margin_linear is not None and tuple(art10.margin_linear.features) == REGSEASON_V10_FEATURES
    assert art10.calibration["neutral"].intercept == 0.0
    assert all(abs(m) <= 1e-12 for m in art10.linear.mean)
    assert art10.metadata.get("market_spreads_excluded") is True
    assert art10.metadata.get("replaced_v8_features") == V10_REPLACED_FEATURES
    assert tuple(art10.metadata.get("added_v10_features", ())) == V10_ADDED_FEATURES
    assert verify_artifact_sha256(art10) and art10.sha256 == compute_artifact_sha256(art10)

    tampered = art10.model_copy(deep=True)
    tampered.linear.coef[0] += 1e-5
    assert not verify_artifact_sha256(tampered)

    sig10 = art10.metadata["sigma_linear"]
    assert verify_hetero_sigma_sha256(sig10) and sig10["objective"] == "t10" and sig10["nonneg"] is True and sig10["version"] == "10.0.0"
    assert not verify_hetero_sigma_sha256(dict(sig10, b0=sig10["b0"] + 0.01))

    documented = {f for spec in LIVE_TEAM_FEATURE_KEYS_V10.values() for f in spec["produces_matchup_features"]}
    assert documented == set(REGSEASON_V10_FEATURES)

    assert DEFAULT_V10_MARKET_PATH.is_file()
    art10m = load_v10_market_artifact(DEFAULT_V10_MARKET_PATH)
    assert art10m.schema_version == 1 and art10m.kind == "nba_regseason_v7_market" and art10m.version == "10.0.0"
    assert art10m.metadata.get("model_family") == "nba_regseason_v10_market"
    assert art10m.link == "logit" and art10m.train_seasons == [2021, 2022, 2023, 2024, 2025]
    assert tuple(art10m.linear.features) == V10_MARKET_FEATURES
    assert art10m.linear.intercept == 0.0 and art10m.margin_linear is not None and art10m.margin_linear.intercept == 0.0
    assert art10m.calibration["neutral"].intercept == 0.0
    assert verify_artifact_sha256(art10m) and art10m.sha256 == compute_artifact_sha256(art10m)
    tm = art10m.model_copy(deep=True)
    tm.linear.coef[0] += 1e-5
    assert not verify_artifact_sha256(tm)

    spec = art10m.metadata["shock_gate_spec"]
    assert spec["type"] == "shock_regime_gated_logit_simplex_v10"
    assert 0.0 < spec["w_internal_early"] < 1.0 and 0.0 < spec["w_internal_late"] < 1.0
    assert spec["shock_tau"] > 0.0 and spec["par_damp"] > 0.0 and spec["w_apr"] < spec["w_internal_late"]
    assert verify_hetero_sigma_sha256(art10m.metadata["sigma_linear"])


def test_v10_pure_json_subprocess_isolation() -> None:
    """Fresh subprocess loads & scores regseason_v10.json + regseason_v10_market.json with ZERO ML/numpy imports."""
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.inference import predict_proba_pure_json, verify_artifact_sha256
from ml.hetero_sigma import build_even_volatility_features, verify_hetero_sigma_sha256
from ml.v10_frontier import (
    V10_NEUTRAL_ZERO_FEATURES, load_v10_artifact, score_v10_features,
    load_v10_market_artifact, score_v10_market_shock,
)
a10, a10m = load_v10_artifact({str(DEFAULT_V10_MODEL_PATH)!r}), load_v10_market_artifact({str(DEFAULT_V10_MARKET_PATH)!r})
assert verify_artifact_sha256(a10) and verify_artifact_sha256(a10m)
assert verify_hetero_sigma_sha256(a10.metadata['sigma_linear']) and verify_hetero_sigma_sha256(a10m.metadata['sigma_linear'])
zset = set(V10_NEUTRAL_ZERO_FEATURES)
f_ab = {{k: (0.0 if k in zset else (0.35 if i % 2 == 0 else -0.20)) for i, k in enumerate(a10.linear.features)}}
f_ba = {{k: (0.0 if k in zset else -v) for k, v in f_ab.items()}}
ev_ab = build_even_volatility_features(home_pace=101.2, away_pace=97.4, home_three_rate=0.41, away_three_rate=0.35, home_missing_par=4.2, away_missing_par=1.5, home_b2b=1.0, away_b2b=0.0, min_gp=22.0, mu_pred=5.2, altitude_shock=1.0, neutral=True)
ev_ba = build_even_volatility_features(home_pace=97.4, away_pace=101.2, home_three_rate=0.35, away_three_rate=0.41, home_missing_par=1.5, away_missing_par=4.2, home_b2b=0.0, away_b2b=1.0, min_gp=22.0, mu_pred=-5.2, altitude_shock=1.0, neutral=True)
p1, s1, sg1, z1, _ = score_v10_features(a10, f_ab, even_features=ev_ab, neutral=True)
p2, s2, sg2, z2, _ = score_v10_features(a10, f_ba, even_features=ev_ba, neutral=True)
assert abs(p1 - predict_proba_pure_json(a10, f_ab, neutral=True)) <= 1e-12
assert abs((p1 + p2) - 1.0) <= 1e-12 and abs(s1 + s2) <= 1e-12 and abs(z1 + z2) <= 1e-12 and abs(sg1 - sg2) <= 1e-12
pm1, sm1, sgm1, zm1, g1 = score_v10_market_shock(a10m, 1.05, 4.5, 15.0, v10_spread=7.6, market_spread=4.5, month=11, games_rem_min=6.0, total_missing_par=12.0, even_features=ev_ab, v10_is_logit=True, market_is_spread=True, neutral=True)
pm2, sm2, sgm2, zm2, g2 = score_v10_market_shock(a10m, -1.05, -4.5, 15.0, v10_spread=-7.6, market_spread=-4.5, month=11, games_rem_min=6.0, total_missing_par=12.0, even_features=ev_ba, v10_is_logit=True, market_is_spread=True, neutral=True)
assert abs((pm1 + pm2) - 1.0) <= 1e-12 and abs(sm1 + sm2) <= 1e-12 and abs(zm1 + zm2) <= 1e-12 and abs(sgm1 - sgm2) <= 1e-12 and abs(g1['w_v10_eff'] - g2['w_v10_eff']) <= 1e-12
banned = ('numpy', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle', 'pandas')
loaded = [m for m in banned if m in sys.modules]
assert not loaded, f'Forbidden modules loaded: {{loaded}}'
print('PURE_JSON_V10_ISOLATED_OK')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PURE_JSON_V10_ISOLATED_OK" in proc.stdout


def test_v10_neutral_antisymmetry_sigma_even_symmetry_and_gate_monotonicity() -> None:
    """Prove <= 1e-12 neutral antisymmetry & sigma_i even symmetry for v10 + v10_market and gate monotonicity."""
    art10, art10m = load_v10_artifact(), load_v10_market_artifact()
    rng = np.random.default_rng(202810)
    zset = set(V10_NEUTRAL_ZERO_FEATURES)
    odd_feats = [f for f in art10.linear.features if f not in zset]

    for _ in range(60):
        f_ab = {f: float(rng.normal(0.0, 2.5)) for f in odd_feats}
        f_ba = {f: -f_ab[f] for f in odd_feats}
        for zf in zset:
            f_ab[zf], f_ba[zf] = float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0))
        hp, ap, h3, a3, hm, am = (float(rng.uniform(*b)) for b in ((95, 105), (95, 105), (0.32, 0.48), (0.32, 0.48), (0, 10), (0, 10)))
        hv, av, mgp, mu_v, lu_d = float(rng.uniform(10, 17)), float(rng.uniform(10, 17)), float(rng.integers(1, 80)), float(rng.normal(0, 6)), float(rng.normal(0, 2))
        hb, ab = float(rng.choice([0.0, 1.0])), float(rng.choice([0.0, 1.0]))
        ev_ab = build_even_volatility_features(home_pace=hp, away_pace=ap, home_three_rate=h3, away_three_rate=a3, home_missing_par=hm, away_missing_par=am, home_b2b=hb, away_b2b=ab, min_gp=mgp, mu_pred=mu_v, home_margin_vol=hv, away_margin_vol=av, lineup_upgrade_diff=lu_d, altitude_shock=1.0, neutral=True)
        ev_ba = build_even_volatility_features(home_pace=ap, away_pace=hp, home_three_rate=a3, away_three_rate=h3, home_missing_par=am, away_missing_par=hm, home_b2b=ab, away_b2b=hb, min_gp=mgp, mu_pred=-mu_v, home_margin_vol=av, away_margin_vol=hv, lineup_upgrade_diff=-lu_d, altitude_shock=1.0, neutral=True)
        for gamma in (0.0, 0.5):
            p1, s1, sg1, z1, _ = score_v10_features(art10, f_ab, even_features=ev_ab, neutral=True, sigma_gamma=gamma)
            p2, s2, sg2, z2, _ = score_v10_features(art10, f_ba, even_features=ev_ba, neutral=True, sigma_gamma=gamma)
            assert abs((p1 + p2) - 1.0) <= 1e-12 and abs(s1 + s2) <= 1e-12 and abs(z1 + z2) <= 1e-12 and abs(sg1 - sg2) <= 1e-12

        zv, sm = float(rng.normal(0.0, 1.3)), float(rng.normal(0.0, 8.0))
        sp10, mo, rem, par = zv * 7.22, int(rng.choice([10, 11, 12, 1, 2, 3, 4])), float(rng.uniform(0, 50)), float(rng.uniform(0, 24))
        pm1, sm1, sgm1, zm1, g1 = score_v10_market_shock(art10m, zv, sm, mgp, v10_spread=sp10, market_spread=sm, month=mo, games_rem_min=rem, total_missing_par=par, even_features=ev_ab, v10_is_logit=True, market_is_spread=True, neutral=True)
        pm2, sm2, sgm2, zm2, g2 = score_v10_market_shock(art10m, -zv, -sm, mgp, v10_spread=-sp10, market_spread=-sm, month=mo, games_rem_min=rem, total_missing_par=par, even_features=ev_ba, v10_is_logit=True, market_is_spread=True, neutral=True)
        assert abs((pm1 + pm2) - 1.0) <= 1e-12 and abs(sm1 + sm2) <= 1e-12 and abs(zm1 + zm2) <= 1e-12 and abs(sgm1 - sgm2) <= 1e-12 and abs(g1["w_v10_eff"] - g2["w_v10_eff"]) <= 1e-12

    f_zero = {f: 0.0 for f in art10.linear.features}
    p_h, _, _, _, _ = score_v10_features(art10, f_zero, neutral=False)
    p_n, _, _, _, _ = score_v10_features(art10, f_zero, neutral=True)
    assert abs(p_n - 0.5) <= 1e-12 and p_h > p_n

    spec = art10m.metadata["shock_gate_spec"]
    ws_s = [compute_shock_gate_weight(d, 0.0, 30.0, spec=spec)[0] for d in (0.0, 0.4, 0.8, 1.2, 2.0, 3.0)]
    assert all(ws_s[i] > ws_s[i + 1] for i in range(len(ws_s) - 1))
    ws_p = [compute_shock_gate_weight(0.5, 0.2, 30.0, spec=spec, total_missing_par=pv)[0] for pv in (0.0, 10.0, 12.0, 14.0, 20.0)]
    assert abs(ws_p[0] - ws_p[1]) <= 1e-12 and ws_p[1] > ws_p[2] > ws_p[3] and abs(ws_p[3] - ws_p[4]) <= 1e-12
    ws_r = [compute_shock_gate_weight(0.5, 0.2, 30.0, spec=spec, games_rem_min=rv)[0] for rv in (20.0, 8.0, 5.0, 2.0, 0.0)]
    assert abs(ws_r[0] - ws_r[1]) <= 1e-12 and ws_r[1] > ws_r[2] > ws_r[3] > ws_r[4]
    assert compute_shock_gate_weight(0.5, 0.2, 12.0, spec=spec, month=11)[0] > compute_shock_gate_weight(0.5, 0.2, 35.0, spec=spec, month=1)[0]


def test_v10_oof_parquet_2027_parity_and_backtest_matrix() -> None:
    """Verify oof_v10_preds.parquet contract, 2027 JSON parity & backtest matrix v7/v8/v10 compatibility."""
    assert DEFAULT_V10_OOF_PARQUET_PATH.is_file()
    df = pd.read_parquet(DEFAULT_V10_OOF_PARQUET_PATH)
    assert len(df) == 7644 and sorted(int(s) for s in df["season"].unique()) == [2021, 2022, 2023, 2024, 2025, 2026, 2027]
    for c in ("mu_v10", "z_v10", "p_v10", "sigma_v10", *REGSEASON_V10_FEATURES):
        assert c in df.columns and int(df[c].isna().sum()) == 0

    df27 = df[df["season"] == 2027].reset_index(drop=True)
    assert len(df27) == 411
    art10, art10m = load_v10_artifact(), load_v10_market_artifact()
    p27, sp27 = score_dataframe_pure_json(art10, df27, list(REGSEASON_V10_FEATURES))
    assert float(np.max(np.abs(p27 - df27["p_v10"].to_numpy()))) <= 1e-6
    assert float(np.max(np.abs(sp27 - df27["mu_v10"].to_numpy()))) <= 1e-4

    p27m = np.array([score_v10_market_shock(art10m, float(r.z_v10), float(r.vegas_spread), float(r.min_gp), v10_spread=float(r.mu_v10), market_spread=float(r.vegas_spread), month=int(r.month), games_rem_min=float(r.games_rem_min), total_missing_par=float(r.total_missing_par), v10_is_logit=True, market_is_spread=True)[0] for r in df27.itertuples(index=False)])
    assert float(np.max(np.abs(p27m - df27["p_v10_mkt"].to_numpy()))) <= 1e-6

    mat = json.loads(DEFAULT_BACKTEST_MATRIX_PATH.read_text(encoding="utf-8"))
    assert mat["v8_models"] == ["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v6_market", "v7_market", "v8_market", "vegas_closing"]
    assert mat["v10_models"] == ["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v10", "v6_market", "v7_market", "v8_market", "v10_market", "vegas_closing"]
    for sk, n_p, n_m in (("season_2025", 1231, 1231), ("season_2026", 1231, 1230), ("season_2027", 411, 411), ("combined_2025_2027", 2873, 2872), ("cv_2021_2025", 6002, 6002), ("pooled_2021_2027", 7644, 7643)):
        assert mat["splits"][sk]["v10"]["total"] == n_p
        assert mat["splits"][sk]["v10_market"]["total"] == n_m
        assert "v10_vs_v8_flips" in mat["flip_and_consensus_analysis"][sk]
        assert "v10_market_vs_v8_market_flips" in mat["flip_and_consensus_analysis"][sk]


def test_v10_zero_leakage_cv_completeness_promotion_bar_and_dec19_20_audit() -> None:
    """Verify zero-leakage provenance, Stage 1-2 CV completeness, strict promotion bars & Dec 19-20 audit."""
    assert DEFAULT_V10_RESULTS_PATH.is_file()
    rep = json.loads(DEFAULT_V10_RESULTS_PATH.read_text(encoding="utf-8"))
    ig = rep["integrity"]
    assert ig["selection_strictly_2021_2025_cv"] is True
    assert ig["market_spreads_excluded_from_v10"] is True
    assert ig["v10a_zero_leakage_passed"] is True
    assert ig["v10_promotion_gate_passed"] is True
    assert ig["v10_market_promotion_gate_passed"] is True
    assert ig["neutral_antisymmetry_passed"] is True
    assert ig["pure_json_subprocess_isolation"]["passed"] is True

    v10a = json.loads((REPO_ROOT / "hillclimb" / "v10a_qsq_jetlag_results.json").read_text(encoding="utf-8"))
    assert v10a["integrity"]["zero_leakage_passed"] is True and v10a["integrity"]["max_abs_diff_pre_cutoff"] == 0.0

    assert len(rep["stage1a_powerset_2x4_cv_2021_2025"]) == 16
    assert len(rep["stage1b_loo_backward_pruning_cv_2021_2025"]) == 40
    assert not any(r["pruned"] for r in rep["stage1b_loo_backward_pruning_cv_2021_2025"])
    hp = rep["stage2a_bounded_hyperparam_and_simplex_grid_cv_2021_2025"]
    assert len(hp["huber_grid"]) == 15 and len(hp["ridge_alpha"]) == 4 and len(hp["simplex"]) == 6
    mps = rep["stage2b_v10_market_shock_cv_2021_2025"]["powerset_2x3_cv_2021_2025"]
    assert len(mps) == 8 and mps[0]["subset"] == "A_shock+B_april_early+C_par"

    for sk, exp_n in (("cv_2021_2025", 6002), ("val_2025", 1231), ("holdout_2026", 1231), ("forward_2027", 411), ("recent_2025_2027", 2873), ("pooled_2021_2027", 7644)):
        assert rep["locked_splits"][sk]["regseason_v10"]["games_total"] == exp_n

    # Strict promotion bar for regseason_v10 & regseason_v10_market on CV 2021-2025 AND Pooled 2021-2027
    for sk in ("cv_2021_2025", "pooled_2021_2027"):
        r = rep["locked_splits"][sk]["regseason_v10"]
        assert r["delta_ll_bps_vs_v8"] < 0.0 and r["delta_games_vs_v8"] > 0
        assert r["delta_mae_vs_v8"] < 0.0 and r["delta_rmse_vs_v8"] < 0.0
        sig = rep["locked_splits"][sk]["sigma_margin_nll"]
        assert sig["delta_t10_nll_bps_vs_const"] < 0.0 and sig["delta_t10_nll_bps_vs_v8"] < 0.0

        rm = rep["locked_splits"][sk]["regseason_v10_market"]
        assert rm["delta_ll_bps_vs_v8_market"] < 0.0 and rm["delta_games_vs_v8_market"] > 0
        assert rm["delta_ll_bps_vs_vegas"] < 0.0 and rm["delta_games_vs_vegas"] > 0

    # Real Dec 19 (4g) + Dec 20 (10g) = 14-game pre-tip live forward audit
    aud = rep["dec19_20_live_forward_audit"]
    assert aud["dec_19_4g"]["n_games"] == 4 and aud["dec_20_10g"]["n_games"] == 10
    assert aud["combined_dec_19_20_14g"]["n_games"] == 14 and len(aud["games"]) == 14
    assert aud["combined_dec_19_20_14g"]["v10"]["log_loss"] < aud["combined_dec_19_20_14g"]["dk_close"]["log_loss"]
