"""Verification tests for HoopsLab v7c Heteroscedastic Game Volatility (`ml/hetero_sigma.py`)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.hetero_sigma import (
    DEFAULT_SIGMA_OOF_CACHE,
    PHYS_REL7_FEATURES,
    build_even_volatility_features,
    compute_hetero_sigma_sha256,
    compute_margin_nlls,
    eval_hetero_sigma,
    extract_even_volatility_frame,
    fit_hetero_sigma_spec,
    load_hetero_sigma_spec,
    predict_prob_hetero,
    save_hetero_sigma_spec,
    scale_logit_hetero,
    score_hetero_sigma_frame,
    verify_hetero_even_zero_leakage,
    verify_hetero_pure_json_isolation,
    verify_hetero_sigma_sha256,
    verify_spec_parity_and_symmetry,
)

RESULTS_PATH = REPO_ROOT / "hillclimb" / "v7c_sigma_results.json"


def _make_synthetic_dataset(n: int = 800, seed: int = 2027) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    seasons = rng.choice([2021, 2022, 2023, 2024], size=n)
    days = rng.integers(0, 150, size=n)
    dates = [f"{int(s) - 1 + (1 if d >= 60 else 0)}-{(10 + d // 30 - 1) % 12 + 1:02d}-{(d % 28) + 1:02d}" for s, d in zip(seasons, days)]
    mu = rng.normal(0.0, 6.0, size=n)
    pace = rng.normal(200.0, 6.0, size=n)
    c3 = rng.normal(0.76, 0.06, size=n)
    mvol = rng.normal(27.0, 2.5, size=n)
    lin_upg = rng.normal(0.0, 2.0, size=n)
    min_gp = rng.integers(0, 82, size=n).astype(float)
    true_sig = np.exp(
        np.log(13.2) + 0.05 * ((pace - 200.0) / 6.0) + 0.05 * ((c3 - 0.76) / 0.06) + 0.03 * (np.abs(lin_upg) / 1.5)
    )
    margin = mu + rng.normal(0.0, true_sig)
    df = pd.DataFrame({
        "season": seasons,
        "game_date": dates,
        "is_neutral": rng.choice([False, True], size=n, p=[0.95, 0.05]),
        "pace_sum_pit": pace,
        "three_rate_sum_box": c3,
        "margin_vol_sum_box": mvol,
        "home_missing_par": np.abs(rng.normal(2.5, 2.0, size=n)),
        "away_missing_par": np.abs(rng.normal(2.5, 2.0, size=n)),
        "home_b2b": rng.choice([0.0, 1.0], size=n, p=[0.82, 0.18]),
        "away_b2b": rng.choice([0.0, 1.0], size=n, p=[0.82, 0.18]),
        "home_prior_cont": rng.uniform(0.35, 0.85, size=n),
        "away_prior_cont": rng.uniform(0.35, 0.85, size=n),
        "altitude_shock": rng.choice([0.0, 1.0], size=n, p=[0.93, 0.07]),
        "min_gp": min_gp,
        "lineup_upgrade_diff": lin_upg,
        "stint_rapm_upgrade_diff": rng.normal(0.0, 1.8, size=n),
        "home_team_spread": mu + rng.normal(0.0, 1.5, size=n),
        "margin_home": margin,
        "home_win": (margin > 0.0).astype(float),
    })
    return df, mu


def test_even_symmetry_all_links_and_objectives() -> None:
    """Verify exact neutral swap symmetry <= 1e-12, SHA-256, monotonicity & parity across objectives."""
    df, mu = _make_synthetic_dataset()
    E = extract_even_volatility_frame(df, mu)
    m = df["margin_home"].to_numpy(float)
    y = df["home_win"].to_numpy(float)
    seas = df["season"].to_numpy(int)

    for obj in ("gaussian", "t20", "t10", "bernoulli", "joint_t20_bern"):
        spec = fit_hetero_sigma_spec(
            E, m, mu, y, seas, PHYS_REL7_FEATURES,
            objective=obj, link="logit", l2_reg=0.10, nonneg=True,
        )
        assert verify_hetero_sigma_sha256(spec)
        assert spec["sha256"] == compute_hetero_sigma_sha256(spec)
        assert all(c >= -1e-12 for c in spec["coef"]), f"Non-negative violated for {obj}: {spec['coef']}"

        tampered = dict(spec)
        tampered["b0"] = float(spec["b0"]) + 1e-4
        assert not verify_hetero_sigma_sha256(tampered)

        chk = verify_spec_parity_and_symmetry(spec, E, mu, n_check=40)
        assert chk["passed"], f"Parity/symmetry failed for {obj}: {chk}"
        assert chk["max_neutral_sigma_sym_err"] <= 1e-12
        assert chk["max_neutral_prob_sym_err"] <= 1e-12

    # Margin NLL helper sanity check
    spec_t10 = fit_hetero_sigma_spec(E, m, mu, y, seas, PHYS_REL7_FEATURES, objective="t10", link="logit")
    p_v, sig_v, _ = score_hetero_sigma_frame(spec_t10, E, mu)
    nlls = compute_margin_nlls(m, mu, sig_v)
    assert nlls["gauss_margin_nll"] > 0.0 and nlls["t20_margin_nll"] > 0.0 and nlls["t10_margin_nll"] > 0.0
    assert np.all((p_v > 0.0) & (p_v < 1.0))

    # Pure-JSON subprocess isolation check
    with tempfile.TemporaryDirectory() as tmpd:
        p = save_hetero_sigma_spec(spec_t10, Path(tmpd) / "spec.json")
        loaded = load_hetero_sigma_spec(p, verify_hash=True)
        assert loaded["sha256"] == spec_t10["sha256"]
        iso = verify_hetero_pure_json_isolation(p)
        assert iso["passed"] and iso["banned_imports_count"] == 0


def test_even_feature_exact_swap_and_zero_leakage() -> None:
    """Prove exact H/A swap invariance (including mu=0) and 0.0 pre-cutoff leakage."""
    for mu_v in (-9.5, -1.2, 0.0, 3.7, 11.4):
        f_ab = build_even_volatility_features(
            home_pace=103.2, away_pace=96.4, home_three_rate=0.44, away_three_rate=0.33,
            home_missing_par=6.13, away_missing_par=1.4, home_b2b=1.0, away_b2b=0.0,
            min_gp=18.0, mu_pred=mu_v, home_prior_cont=0.55, away_prior_cont=0.78,
            home_margin_vol=14.6, away_margin_vol=12.2, lineup_upgrade_diff=-3.1,
            stint_rapm_upgrade_diff=-2.4, altitude_shock=1.0, expert_std_spread=1.3,
            lg_three_rate_sum=0.76, market_spread_home=mu_v - 1.5, neutral=True,
        )
        f_ba = build_even_volatility_features(
            home_pace=96.4, away_pace=103.2, home_three_rate=0.33, away_three_rate=0.44,
            home_missing_par=1.4, away_missing_par=6.13, home_b2b=0.0, away_b2b=1.0,
            min_gp=18.0, mu_pred=-mu_v, home_prior_cont=0.78, away_prior_cont=0.55,
            home_margin_vol=12.2, away_margin_vol=14.6, lineup_upgrade_diff=3.1,
            stint_rapm_upgrade_diff=2.4, altitude_shock=1.0, expert_std_spread=1.3,
            lg_three_rate_sum=0.76, market_spread_home=-(mu_v - 1.5), neutral=True,
        )
        for k in f_ab:
            assert abs(f_ab[k] - f_ba[k]) <= 1e-12, f"Feature {k} broke swap symmetry at mu={mu_v}: {f_ab[k]} vs {f_ba[k]}"

    df, _ = _make_synthetic_dataset(n=600)
    df.loc[:299, "season"] = 2024
    df.loc[300:, "season"] = 2025
    df.loc[300:449, "game_date"] = "2024-12-20"
    df.loc[450:, "game_date"] = "2025-02-10"
    audit = verify_hetero_even_zero_leakage(df, cutoff="2025-01-15")
    assert audit["passed"] and audit["max_abs_diff_pre_cutoff"] == 0.0


def test_v7c_results_and_oof_cache_artifacts() -> None:
    """Validate generated v7c JSON report & gitignored OOF sigma parquet if present."""
    if not RESULTS_PATH.is_file():
        return
    rep = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    assert rep["integrity"]["even_zero_leakage"]["passed"] is True
    assert rep["integrity"]["parity_and_neutral_symmetry"]["passed"] is True
    assert rep["integrity"]["pure_json_subprocess_isolation"]["passed"] is True
    assert verify_hetero_sigma_sha256(rep["locked_v6_sigma_spec_prod_2026"])
    assert verify_hetero_sigma_sha256(rep["locked_mkt_sigma_spec_prod_2026"])
    assert rep["referee_feasibility_probe"]["recommendation"] in ("KEEP", "DEFER")

    if DEFAULT_SIGMA_OOF_CACHE.is_file():
        oof = pd.read_parquet(DEFAULT_SIGMA_OOF_CACHE)
        assert len(oof) == 7644
        assert set(oof["season"].unique()) == {2021, 2022, 2023, 2024, 2025, 2026, 2027}
        assert oof["sigma_v6_phys_rel7"].isna().sum() == 0
        assert float(oof["sigma_v6_phys_rel7"].min()) >= 6.0
        assert float(oof["sigma_v6_phys_rel7"].max()) <= 30.0
