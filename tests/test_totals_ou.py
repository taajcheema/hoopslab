"""Verification suite for HoopsLab v10 Track 3 (`v10c`): Dedicated NBA O/U Game Totals Engine."""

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

from ml.inference import compute_artifact_sha256, verify_artifact_sha256
from ml.totals_model import (
    DEFAULT_HIST_TOTALS_PATH,
    DEFAULT_PIT_TOTALS_CACHE,
    DEFAULT_TOTALS_MARKET_PATH,
    DEFAULT_TOTALS_MODEL_PATH,
    RAW_DATA_DIR,
    TOTALS_ALL_FEATURES,
    VENUE_ZERO_ON_NEUTRAL_TOTALS,
    TotalsFeatureConfig,
    compute_pit_totals_features,
    compute_totals_matchup_features,
    evaluate_ou_tier,
    export_latest_team_totals_v10,
    load_totals_artifact,
    score_totals_artifact,
)

RESULTS_PATH = REPO_ROOT / "hillclimb" / "v10c_totals_results.json"


def test_historical_market_totals_coverage_and_schema() -> None:
    """Verify >95% Vegas closing/opening O/U & 3-referee coverage on 2025-2027 (plus 2024)."""
    assert DEFAULT_HIST_TOTALS_PATH.is_file(), "data/raw/historical_market_totals.parquet missing"
    df = pd.read_parquet(DEFAULT_HIST_TOTALS_PATH)
    for col in ("game_id", "season", "game_date", "actual_total", "over_under", "open_over_under", "ou_move", "over_odds", "under_odds", "is_over", "officials"):
        assert col in df.columns, f"Missing column: {col}"

    s25_27 = df[df["season"].isin([2025, 2026, 2027])]
    assert len(s25_27) == 2873, f"Expected 2873 RS games in 2025-2027, got {len(s25_27)}"
    assert float(s25_27["over_under"].notna().mean()) >= 0.95
    assert float(s25_27["open_over_under"].notna().mean()) >= 0.95
    assert float((s25_27["n_officials"] >= 3).mean()) >= 0.95

    s24 = df[df["season"] == 2024]
    assert len(s24) == 1231 and float(s24["over_under"].notna().mean()) >= 0.95

    # Exact total & push/over/under accounting
    assert np.allclose(s25_27["actual_total"], s25_27["home_score"] + s25_27["away_score"])
    assert (s25_27["over_under"].dropna().between(140.0, 310.0)).all()
    pushes = s25_27["actual_total"] == s25_27["over_under"]
    assert s25_27.loc[pushes, "is_over"].isna().all()
    overs = s25_27["actual_total"] > s25_27["over_under"]
    unders = s25_27["actual_total"] < s25_27["over_under"]
    assert (s25_27.loc[overs, "is_over"] == 1.0).all()
    assert (s25_27.loc[unders, "is_over"] == 0.0).all()


def test_pit_totals_zero_leakage_mutation_and_live_parity() -> None:
    """Mutate future outcomes >= cutoff; prove 0.0 pre-cutoff drift & exact live parity."""
    assert DEFAULT_PIT_TOTALS_CACHE.is_file(), "data/raw/pit_totals_v10.parquet missing"
    games = pd.read_parquet(RAW_DATA_DIR / "canonical_games.parquet")
    pbox = pd.read_parquet(RAW_DATA_DIR / "canonical_player_box.parquet")
    mkt = pd.read_parquet(DEFAULT_HIST_TOTALS_PATH)

    sub_g = games[games["season"].isin([2023, 2024, 2025])].copy().reset_index(drop=True)
    gids = set(sub_g["game_id"].astype(str))
    sub_p = pbox[pbox["game_id"].astype(str).isin(gids)].copy().reset_index(drop=True)
    sub_m = mkt[mkt["game_id"].astype(str).isin(gids)].copy().reset_index(drop=True)

    cutoff = "2025-01-15"
    g_mut, p_mut, m_mut = sub_g.copy(), sub_p.copy(), sub_m.copy()
    gmask = g_mut["game_date"].astype(str).str[:10] >= cutoff
    mut_ids = set(g_mut.loc[gmask, "game_id"].astype(str))
    g_mut.loc[gmask, ["home_score", "away_score", "home_fta", "away_fta"]] = [180, 170, 55, 55]
    p_mut.loc[p_mut["game_id"].astype(str).isin(mut_ids), ["pts", "fta", "ftm"]] = [55.0, 20.0, 19.0]
    mmask = m_mut["game_date"].astype(str).str[:10] > cutoff
    if mmask.any():
        m_mut.loc[mmask, "officials"] = pd.Series([["Mut Ref A", "Mut Ref B", "Mut Ref C"]] * int(mmask.sum()), index=m_mut.index[mmask])

    cfg = TotalsFeatureConfig()
    fa = compute_pit_totals_features(sub_g, sub_p, totals_mkt_df=sub_m, raw_dir=RAW_DATA_DIR, config=cfg)
    fb = compute_pit_totals_features(g_mut, p_mut, totals_mkt_df=m_mut, raw_dir=RAW_DATA_DIR, config=cfg)
    fcols = ["league_season_avg_total_pit"] + list(TOTALS_ALL_FEATURES)
    pre, post = fa["game_date"] <= cutoff, fa["game_date"] > cutoff
    assert int(pre.sum()) > 2000 and int(post.sum()) > 400
    max_pre = float(np.max(np.abs(fa.loc[pre, fcols].to_numpy(float) - fb.loc[pre, fcols].to_numpy(float))))
    max_post = float(np.max(np.abs(fa.loc[post, fcols].to_numpy(float) - fb.loc[post, fcols].to_numpy(float))))
    assert max_pre == 0.0, f"Pre-cutoff leakage detected: {max_pre}"
    assert max_post > 1.0, f"Post-cutoff mutation failed to propagate: {max_post}"

    snap_a = export_latest_team_totals_v10(2025, sub_g, RAW_DATA_DIR, player_box_df=sub_p, totals_mkt_df=sub_m, as_of_date=cutoff, config=cfg)
    snap_b = export_latest_team_totals_v10(2025, g_mut, RAW_DATA_DIR, player_box_df=p_mut, totals_mkt_df=m_mut, as_of_date=cutoff, config=cfg)
    assert snap_a == snap_b, "export_latest_team_totals_v10 leaked post-cutoff outcomes"
    json.dumps(snap_a)

    for t1, t2 in (("bos", "okc"), ("den", "lal"), ("mia", "nyk")):
        m_ab = compute_totals_matchup_features(snap_a["teams"][t1], snap_a["teams"][t2], snap_a["league_baselines"], is_neutral=True, is_altitude_venue=1.0, abs_w2e_jetlag=2.0, home_b2b=1.0, away_b2b=0.0, home_3in4=1.0, away_3in4=0.0, home_rest=0.0, away_rest=3.0)
        m_ba = compute_totals_matchup_features(snap_a["teams"][t2], snap_a["teams"][t1], snap_a["league_baselines"], is_neutral=True, is_altitude_venue=0.0, abs_w2e_jetlag=0.0, home_b2b=0.0, away_b2b=1.0, home_3in4=0.0, away_3in4=1.0, home_rest=3.0, away_rest=0.0)
        for c in fcols:
            assert abs(m_ab[c] - m_ba[c]) <= 1e-12, f"Neutral EVEN asymmetry on {c}"


def test_totals_artifacts_schema_and_sha256() -> None:
    """Validate pure-JSON totals_v1.json & totals_v1_market.json schema, SHA-256 & untouched priors."""
    for untouched in ("regseason_v8.json", "playoffs_v4.json", "live_48m_v3.json"):
        assert (REPO_ROOT / "data" / "models" / untouched).is_file()

    for path, fam in (
        (DEFAULT_TOTALS_MODEL_PATH, "nba_totals_v1"),
        (DEFAULT_TOTALS_MARKET_PATH, "nba_totals_v1_market"),
    ):
        assert path.is_file(), f"Missing artifact: {path}"
        art = load_totals_artifact(path)
        assert art.schema_version == 1
        assert art.kind == "nba_regseason_v7"
        assert art.version == "1.0.0"
        assert art.metadata.get("model_family") == fam
        assert art.metadata.get("symmetry") == "even_neutral_exact"
        assert art.val_seasons == [2025] and art.holdout_seasons == [2026]
        assert verify_artifact_sha256(art) and art.sha256 == compute_artifact_sha256(art)
        tampered = art.model_copy(deep=True)
        tampered.linear.coef[0] += 1e-5
        assert not verify_artifact_sha256(tampered)


def test_totals_pure_json_subprocess_isolation() -> None:
    """Fresh subprocess loads & scores BOTH totals artifacts with ZERO ML/numpy/pandas imports."""
    paths = [str(DEFAULT_TOTALS_MODEL_PATH), str(DEFAULT_TOTALS_MARKET_PATH)]
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.inference import verify_artifact_sha256
from ml.totals_model import load_totals_artifact, score_totals_artifact
for p in {paths!r}:
    art = load_totals_artifact(p)
    assert verify_artifact_sha256(art)
    fl = (art.metadata.get('fundamental_linear') or {{}}).get('features') or art.linear.features
    f_ab = {{'league_season_avg_total_pit': 226.8, 'min_gp': 28.0, 'ou_move': -1.0, 'is_altitude_venue': 1.0, 'abs_w2e_jetlag': 2.0, 'road_b2b_sum': 1.0}}
    f_ba = {{'league_season_avg_total_pit': 226.8, 'min_gp': 28.0, 'ou_move': -1.0, 'is_altitude_venue': 0.0, 'abs_w2e_jetlag': 0.0, 'road_b2b_sum': 0.0}}
    for i, k in enumerate(fl):
        if k not in f_ab:
            v = 0.55 if i % 2 == 0 else -0.40
            f_ab[k] = v; f_ba[k] = v
    r1 = score_totals_artifact(art, f_ab, market_ou=227.5, neutral=True)
    r2 = score_totals_artifact(art, f_ba, market_ou=227.5, neutral=True)
    for req in ('predicted_total', 'sigma_total', 'over_prob', 'under_prob', 'edge_vs_market', 'ou_tier'):
        assert req in r1
    assert abs(r1['predicted_total'] - r2['predicted_total']) <= 1e-12
    assert abs(r1['over_prob'] - r2['over_prob']) <= 1e-12
    assert abs((r1['over_prob'] + r1['under_prob']) - 1.0) <= 1e-12
banned = ('numpy', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle', 'pandas')
loaded = [m for m in banned if m in sys.modules]
assert not loaded, f'Forbidden modules loaded: {{loaded}}'
print('PURE_JSON_TOTALS_ISOLATED_OK')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PURE_JSON_TOTALS_ISOLATED_OK" in proc.stdout


def test_totals_exact_even_neutral_symmetry() -> None:
    """Monte-Carlo proof of |Total(A,B) - Total(B,A)| <= 1e-12 on neutral sites for both artifacts."""
    rng = np.random.default_rng(202710)
    for path in (DEFAULT_TOTALS_MODEL_PATH, DEFAULT_TOTALS_MARKET_PATH):
        art = load_totals_artifact(path)
        fl = (art.metadata.get("fundamental_linear") or {}).get("features") or art.linear.features
        for _ in range(50):
            lg_tot = float(rng.uniform(210.0, 238.0))
            mkt_ou = lg_tot + float(rng.normal(0.0, 6.0))
            base = {"league_season_avg_total_pit": lg_tot, "min_gp": float(rng.integers(5, 75)), "ou_move": float(rng.normal(0.0, 2.0))}
            for f in fl:
                if f not in VENUE_ZERO_ON_NEUTRAL_TOTALS:
                    base[f] = float(rng.normal(0.0, 2.0))
            f_ab = {**base, "is_altitude_venue": float(rng.choice([0.0, 1.0])), "abs_w2e_jetlag": float(rng.uniform(0.0, 3.0)), "road_b2b_sum": float(rng.choice([0.0, 1.0]))}
            f_ba = {**base, "is_altitude_venue": float(rng.choice([0.0, 1.0])), "abs_w2e_jetlag": float(rng.uniform(0.0, 3.0)), "road_b2b_sum": float(rng.choice([0.0, 1.0]))}
            r1 = score_totals_artifact(art, f_ab, market_ou=mkt_ou, neutral=True)
            r2 = score_totals_artifact(art, f_ba, market_ou=mkt_ou, neutral=True)
            assert abs(r1["predicted_total"] - r2["predicted_total"]) <= 1e-12
            assert abs(r1["over_prob"] - r2["over_prob"]) <= 1e-12
            assert abs((r1["over_prob"] + r1["under_prob"]) - 1.0) <= 1e-12
            assert abs(r1["edge_vs_market"] - (r1["predicted_total"] - mkt_ou)) <= 1e-12
            assert r1["ou_tier"] in ("STRONG_OVER", "LEAN_OVER", "STRONG_UNDER", "LEAN_UNDER", "PASS")
    assert evaluate_ou_tier(4.5) == "STRONG_OVER" and evaluate_ou_tier(-4.5) == "STRONG_UNDER"
    assert evaluate_ou_tier(2.5) == "LEAN_OVER" and evaluate_ou_tier(0.5) == "PASS" and evaluate_ou_tier(None) == "PASS"


def test_oot_ablation_integrity_and_modularity() -> None:
    """Verify strict CV-only selection, 2^4 stack, 45-config grid, OOT accuracy & line ceilings."""
    assert RESULTS_PATH.is_file(), "hillclimb/v10c_totals_results.json missing"
    rep = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    assert rep["integrity"]["selection_strictly_2021_2025_cv"] is True
    assert rep["integrity"]["zero_2026_2027_peeking"] is True
    assert rep["integrity"]["pit_zero_leakage_and_live_parity"]["passed"] is True
    assert rep["integrity"]["pure_json_subprocess_isolation"]["passed"] is True
    assert len(rep["powerset_2x4_cv_2021_2025"]) == 16
    assert rep["bounded_grid_total_configs"] == 45

    # Strict modularity ceilings
    assert len((REPO_ROOT / "pipelines" / "fetch_historical_totals.py").read_text(encoding="utf-8").splitlines()) < 350
    assert len((REPO_ROOT / "ml" / "totals_model.py").read_text(encoding="utf-8").splitlines()) < 800
    assert len((REPO_ROOT / "hillclimb" / "v10c_totals_ablation.py").read_text(encoding="utf-8").splitlines()) < 750
    assert len((REPO_ROOT / "tests" / "test_totals_ou.py").read_text(encoding="utf-8").splitlines()) < 350

    for split_k in ("full_oot_2016_2027", "cv_2021_2025", "val_2025", "holdout_2026_tr2025", "oos_2027", "pooled_2025_2027"):
        sp = rep["locked_splits"][split_k]
        assert sp["totals_v1"]["mae"] < sp["league_pit_baseline"]["mae"]
        assert sp["totals_v1"]["rmse"] < sp["league_pit_baseline"]["rmse"]
    assert rep["locked_splits"]["cv_2021_2025"]["n_games"] == 6002
    assert rep["locked_splits"]["pooled_2025_2027"]["n_games"] == 2873
    assert rep["locked_splits"]["full_oot_2016_2027"]["n_games"] == 13621
