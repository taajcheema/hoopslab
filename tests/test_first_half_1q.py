"""Verification tests for HoopsLab v9 Track 4: Dedicated 1H & 1Q Models."""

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

from ml.first_half_model import (
    DEFAULT_1H_MODEL_PATH,
    DEFAULT_1Q_MODEL_PATH,
    DEFAULT_PIT_1Q_1H_PATH,
    FIRST_HALF_V1_ADDED_FEATURES,
    FIRST_QUARTER_V1_ADDED_FEATURES,
    PIT_1Q_1H_ODD_FEATURES,
    RAW_DATA_DIR,
    VENUE_ZERO_ON_NEUTRAL_1H_1Q,
    FirstHalfConfig,
    compute_first_half_matchup_features,
    compute_pit_1q_1h_features,
    evaluate_period_decision_tier,
    export_latest_team_first_half,
    extract_pbp_1q_1h_outcomes,
    load_first_half_artifact,
    load_first_quarter_artifact,
    score_first_half_features,
    score_first_quarter_features,
)
from ml.inference import compute_artifact_sha256, predict_proba_pure_json, verify_artifact_sha256

RESULTS_PATH = REPO_ROOT / "hillclimb" / "v9_1h_1q_results.json"


def test_pit_1q_1h_zero_leakage_mutation_and_live_parity() -> None:
    """Mutate games & PBP outcomes >= cutoff; prove exact 0.0 pre-cutoff drift & <=1e-12 live parity."""
    assert DEFAULT_PIT_1Q_1H_PATH.is_file(), "data/raw/pit_1q_1h.parquet must exist"
    games = pd.read_parquet(RAW_DATA_DIR / "canonical_games.parquet")
    outcomes = extract_pbp_1q_1h_outcomes(raw_dir=RAW_DATA_DIR, seasons=(2023, 2024, 2025))
    sub_g = games[games["season"].isin([2023, 2024, 2025])].copy().reset_index(drop=True)
    sub_o = outcomes[outcomes["game_id"].isin(set(sub_g["game_id"].astype(str)))].copy().reset_index(drop=True)

    cutoff = "2025-01-15"
    g_mut, o_mut = sub_g.copy(), sub_o.copy()
    gmask = g_mut["game_date"].astype(str).str[:10] >= cutoff
    mut_ids = set(g_mut.loc[gmask, "game_id"].astype(str))
    g_mut.loc[gmask, ["home_score", "away_score", "margin_home"]] = [180, 60, 120.0]
    omask = o_mut["game_id"].astype(str).isin(mut_ids)
    o_mut.loc[omask, ["home_1q", "away_1q", "margin_1q", "home_1h", "away_1h", "margin_1h"]] = [60.0, 10.0, 50.0, 110.0, 20.0, 90.0]

    cfg = FirstHalfConfig()
    fa = compute_pit_1q_1h_features(sub_g, sub_o, config=cfg)
    fb = compute_pit_1q_1h_features(g_mut, o_mut, config=cfg)
    fcols = list(PIT_1Q_1H_ODD_FEATURES)
    pre, post = fa["game_date"] <= cutoff, fa["game_date"] > cutoff
    assert int(pre.sum()) > 2000 and int(post.sum()) > 400
    max_pre = float(np.max(np.abs(fa.loc[pre, fcols].to_numpy(dtype=np.float64) - fb.loc[pre, fcols].to_numpy(dtype=np.float64))))
    max_post = float(np.max(np.abs(fa.loc[post, fcols].to_numpy(dtype=np.float64) - fb.loc[post, fcols].to_numpy(dtype=np.float64))))
    assert max_pre == 0.0, f"Pre-cutoff leakage detected: {max_pre}"
    assert max_post > 1.0, f"Post-cutoff mutation should propagate: {max_post}"

    # Pure-JSON live exporter zero-leakage & feature antisymmetry
    snap_a = export_latest_team_first_half(2025, RAW_DATA_DIR, games_df=sub_g, outcomes_df=sub_o, as_of_date=cutoff, config=cfg)
    snap_b = export_latest_team_first_half(2025, RAW_DATA_DIR, games_df=g_mut, outcomes_df=o_mut, as_of_date=cutoff, config=cfg)
    assert snap_a == snap_b, "export_latest_team_first_half leaked post-cutoff data"
    json.dumps(snap_a)

    for t1, t2 in (("bos", "okc"), ("den", "lal"), ("mia", "nyk")):
        m_ab = compute_first_half_matchup_features(snap_a["teams"][t1], snap_a["teams"][t2], is_neutral=True)
        m_ba = compute_first_half_matchup_features(snap_a["teams"][t2], snap_a["teams"][t1], is_neutral=True)
        for c in fcols:
            assert abs(m_ab[c] + m_ba[c]) <= 1e-12

    # Live exporter exact parity on latest 2027 date
    pit_df = pd.read_parquet(DEFAULT_PIT_1Q_1H_PATH)
    s27 = pit_df[pit_df["season"] == 2027].sort_values(["game_date", "game_id"])
    chk_d = str(s27["game_date"].iloc[-1])
    snap_27 = export_latest_team_first_half(2027, RAW_DATA_DIR, games_df=games, as_of_date=chk_d, config=cfg)
    for r in s27[s27["game_date"] == chk_d].itertuples(index=False):
        mf = compute_first_half_matchup_features(snap_27["teams"][str(r.home_team)], snap_27["teams"][str(r.away_team)], is_neutral=bool(r.is_neutral))
        for c in fcols:
            assert abs(mf[c] - float(getattr(r, c))) <= 1e-12


def test_first_half_and_1q_artifacts_schema_and_sha256() -> None:
    """Validate pure-JSON 1H & 1Q artifacts, SHA-256 tamper checks & untouched prior models."""
    for untouched in ("regseason_v7.json", "playoffs_v4.json", "live_48m_v3.json"):
        assert (REPO_ROOT / "data" / "models" / untouched).is_file()

    rep = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    specs = [
        ("first_half_1h", DEFAULT_1H_MODEL_PATH, load_first_half_artifact, "nba_first_half_v1", "1H", FIRST_HALF_V1_ADDED_FEATURES),
        ("first_quarter_1q", DEFAULT_1Q_MODEL_PATH, load_first_quarter_artifact, "nba_first_quarter_v1", "1Q", FIRST_QUARTER_V1_ADDED_FEATURES),
    ]
    for sec_key, path, loader, fam, seg, added in specs:
        if not rep[sec_key]["artifact"]["promoted"]:
            continue
        assert path.is_file(), f"Promoted artifact missing: {path}"
        art = loader(path)
        assert art.schema_version == 1
        assert art.kind == "nba_regseason_v7"
        assert art.version == "1.0.0"
        assert art.metadata.get("model_family") == fam
        assert art.metadata.get("market_segment") == seg
        assert art.metadata.get("market_spreads_excluded") is True
        assert art.train_seasons == list(range(2019, 2027))
        assert art.val_seasons == [2025] and art.holdout_seasons == [2026]
        assert art.margin_linear is not None
        assert art.linear.features == art.margin_linear.features
        assert set(added).issubset(set(art.linear.features))
        assert art.calibration["neutral"].intercept == 0.0
        assert all(abs(m) <= 1e-12 for m in art.linear.mean)
        assert verify_artifact_sha256(art) and art.sha256 == compute_artifact_sha256(art)

        tampered = art.model_copy(deep=True)
        tampered.linear.coef[0] += 1e-5
        assert not verify_artifact_sha256(tampered)


def test_first_half_and_1q_pure_json_subprocess_isolation() -> None:
    """Fresh subprocess loads & scores 1H & 1Q artifacts with ZERO ML/numpy/pandas/pickle imports."""
    paths = [str(p) for p in (DEFAULT_1H_MODEL_PATH, DEFAULT_1Q_MODEL_PATH) if p.is_file()]
    assert paths, "Expected at least one promoted 1H/1Q artifact on disk"
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.inference import predict_proba_pure_json, verify_artifact_sha256
from ml.first_half_model import (
    VENUE_ZERO_ON_NEUTRAL_1H_1Q, load_first_half_artifact, score_period_features, evaluate_period_decision_tier,
)
for p in {paths!r}:
    art = load_first_half_artifact(p)
    assert verify_artifact_sha256(art)
    f_ab = {{k: (0.0 if k in VENUE_ZERO_ON_NEUTRAL_1H_1Q else (0.28 if i % 2 == 0 else -0.19)) for i, k in enumerate(art.linear.features)}}
    f_ba = {{k: (0.0 if k in VENUE_ZERO_ON_NEUTRAL_1H_1Q else -v) for k, v in f_ab.items()}}
    p1, s1, _, z1, _ = score_period_features(art, f_ab, neutral=True)
    p2, s2, _, z2, _ = score_period_features(art, f_ba, neutral=True)
    assert abs(p1 - predict_proba_pure_json(art, f_ab, neutral=True)) <= 1e-12
    assert abs((p1 + p2) - 1.0) <= 1e-12 and abs(s1 + s2) <= 1e-12 and abs(z1 + z2) <= 1e-12
    tiers = art.metadata.get('decision_tiers')
    if isinstance(tiers, dict):
        assert evaluate_period_decision_tier(p1, tier_rules=tiers)['tier'] in ('TRUST_80', 'STRONG_74', 'LEAN_66', 'PASS')
banned = ('numpy', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle', 'pandas')
loaded = [m for m in banned if m in sys.modules]
assert not loaded, f'Forbidden modules loaded: {{loaded}}'
print('PURE_JSON_1H_1Q_ISOLATED_OK')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PURE_JSON_1H_1Q_ISOLATED_OK" in proc.stdout


def test_first_half_and_1q_exact_neutral_antisymmetry() -> None:
    """Prove exact neutral-site antisymmetry <= 1e-12 and positive home-court edge on both 1H & 1Q."""
    rng = np.random.default_rng(202709)
    for path, loader, scorer in (
        (DEFAULT_1H_MODEL_PATH, load_first_half_artifact, score_first_half_features),
        (DEFAULT_1Q_MODEL_PATH, load_first_quarter_artifact, score_first_quarter_features),
    ):
        if not path.is_file():
            continue
        art = loader(path)
        feats = list(art.linear.features)
        odd = [f for f in feats if f not in VENUE_ZERO_ON_NEUTRAL_1H_1Q]
        ven = [f for f in feats if f in VENUE_ZERO_ON_NEUTRAL_1H_1Q]
        for _ in range(50):
            f_ab = {f: float(rng.normal(0.0, 2.0)) for f in odd}
            f_ba = {f: -f_ab[f] for f in odd}
            for vf in ven:
                f_ab[vf] = float(rng.uniform(-1.0, 1.0))
                f_ba[vf] = float(rng.uniform(-1.0, 1.0))
            p1, s1, _, z1, _ = scorer(art, f_ab, neutral=True)
            p2, s2, _, z2, _ = scorer(art, f_ba, neutral=True)
            assert abs((p1 + p2) - 1.0) <= 1e-12
            assert abs(s1 + s2) <= 1e-12
            assert abs(z1 + z2) <= 1e-12

        f_zero = {f: 0.0 for f in feats}
        p_h, s_h, _, _, _ = scorer(art, f_zero, neutral=False)
        p_n, s_n, _, _, _ = scorer(art, f_zero, neutral=True)
        assert abs(p_n - 0.5) <= 1e-12 and abs(s_n) <= 1e-12
        assert p_h > 0.5 and s_h > 0.0
        tiers = art.metadata.get("decision_tiers", {})
        if tiers:
            ev = evaluate_period_decision_tier(0.84, tier_rules=tiers, starter_net_diff=3.0, adj_period_net_diff=3.0, b2b_diff=0.0, total_missing_par=2.0)
            assert ev["tier"] == "TRUST_80"


def test_oot_promotion_bar_and_ablation_report() -> None:
    """Verify strict CV-only selection, 2^4 power-set, bounded grid & OOT promotion bar."""
    assert RESULTS_PATH.is_file(), "hillclimb/v9_1h_1q_results.json must exist"
    rep = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    assert rep["integrity"]["selection_strictly_2021_2025_cv"] is True
    assert rep["integrity"]["zero_2026_2027_peeking"] is True
    assert rep["integrity"]["pit_zero_leakage_and_live_parity"]["passed"] is True
    assert rep["integrity"]["pure_json_subprocess_isolation"]["passed"] is True

    # Modularity ceilings
    assert len((REPO_ROOT / "ml" / "first_half_model.py").read_text(encoding="utf-8").splitlines()) < 800
    assert len((REPO_ROOT / "hillclimb" / "v9_1h_1q_ablation.py").read_text(encoding="utf-8").splitlines()) < 800

    for sec_key in ("first_half_1h", "first_quarter_1q"):
        sec = rep[sec_key]
        assert len(sec["powerset_2x4_cv_2021_2025"]) == 16
        assert sec["bounded_grid_total_configs"] == 90
        cv_m, cv_b = sec["locked_splits"]["cv_2021_2025"]["model"], sec["locked_splits"]["cv_2021_2025"]["scaled_v7_baseline"]
        pl_m, pl_b = sec["locked_splits"]["pooled_2021_2027"]["model"], sec["locked_splits"]["pooled_2021_2027"]["scaled_v7_baseline"]
        assert cv_m["n_games"] == 6002 and pl_m["n_games"] == 7643
        assert cv_m["n_decided"] + cv_m["n_ties"] == cv_m["n_games"]
        if sec["artifact"]["promoted"]:
            assert cv_m["log_loss"] < cv_b["log_loss"]
            assert cv_m["margin_mae"] < cv_b["margin_mae"]
            assert cv_m["margin_rmse"] < cv_b["margin_rmse"]
            assert pl_m["log_loss"] < pl_b["log_loss"]
            assert pl_m["margin_mae"] < pl_b["margin_mae"]
            assert pl_m["margin_rmse"] < pl_b["margin_rmse"]
            assert pl_m["wins_correct"] > pl_b["wins_correct"]
