"""Verification tests for HoopsLab v10 Track 2 (v10b): Dedicated 2H Halftime Model & 1H v2."""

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

from ml.first_half_model import load_first_half_artifact, score_first_half_features
from ml.inference import compute_artifact_sha256, verify_artifact_sha256
from ml.second_half_model import (
    DEFAULT_1H_V2_MODEL_PATH,
    DEFAULT_2H_MODEL_PATH,
    DEFAULT_PIT_2H_PATH,
    HALFTIME_LIVE_ODD_FEATURES,
    PIT_2H_ODD_FEATURES,
    RAW_DATA_DIR,
    VENUE_ZERO_ON_NEUTRAL_2H,
    SecondHalfConfig,
    compute_halftime_live_features,
    compute_pit_2h_halftime_features,
    compute_second_half_matchup_features,
    evaluate_second_half_decision_tier,
    export_latest_team_second_half,
    extract_pbp_halftime_and_2h,
    load_second_half_artifact,
    score_second_half_artifact,
)

RESULTS_PATH = REPO_ROOT / "hillclimb" / "v10b_2h_1h_results.json"


def test_pit_2h_zero_leakage_mutation_and_live_parity() -> None:
    """Mutate games, player box & PBP >= cutoff; prove exact 0.0 pre-cutoff drift & <=1e-12 live parity."""
    assert DEFAULT_PIT_2H_PATH.is_file(), "data/raw/pit_2h_halftime.parquet must exist"
    games = pd.read_parquet(RAW_DATA_DIR / "canonical_games.parquet")
    pbox = pd.read_parquet(RAW_DATA_DIR / "canonical_player_box.parquet")
    outcomes, fouls_map = extract_pbp_halftime_and_2h(raw_dir=RAW_DATA_DIR, seasons=(2023, 2024, 2025))
    sub_g = games[games["season"].isin([2022, 2023, 2024, 2025])].copy().reset_index(drop=True)
    sub_pb = pbox[pbox["season"].isin([2022, 2023, 2024, 2025])].copy().reset_index(drop=True)
    sub_o = outcomes[outcomes["game_id"].isin(set(sub_g["game_id"].astype(str)))].copy().reset_index(drop=True)

    cutoff = "2025-01-15"
    g_mut, pb_mut, o_mut = sub_g.copy(), sub_pb.copy(), sub_o.copy()
    gmask = g_mut["game_date"].astype(str).str[:10] >= cutoff
    mut_ids = set(g_mut.loc[gmask, "game_id"].astype(str))
    g_mut.loc[gmask, ["home_score", "away_score", "margin_home"]] = [180, 60, 120.0]
    pb_mut.loc[pb_mut["game_date"].astype(str).str[:10] >= cutoff, "pts"] *= 2.0
    o_mut.loc[
        o_mut["game_id"].astype(str).isin(mut_ids),
        ["home_1h", "away_1h", "margin_1h", "home_q4", "away_q4", "margin_2h_reg"],
    ] = [110.0, 20.0, 90.0, 175.0, 55.0, 30.0]

    cfg = SecondHalfConfig()
    fa = compute_pit_2h_halftime_features(sub_g, sub_pb, sub_o, fouls_map, config=cfg)
    fb = compute_pit_2h_halftime_features(g_mut, pb_mut, o_mut, fouls_map, config=cfg)
    pit_cols = list(PIT_2H_ODD_FEATURES)
    live_cols = [c for c in HALFTIME_LIVE_ODD_FEATURES if c in fa.columns]
    pre_le = fa["game_date"] <= cutoff
    pre_lt = (fa["game_date"] < cutoff) & fa["has_pbp_2h"]
    post_gt = (fa["game_date"] > cutoff) & fa["has_pbp_2h"]
    assert int(pre_le.sum()) > 2000 and int(post_gt.sum()) > 400

    max_pre_pit = float(np.max(np.abs(fa.loc[pre_le, pit_cols].to_numpy(float) - fb.loc[pre_le, pit_cols].to_numpy(float))))
    max_pre_live = float(np.max(np.abs(fa.loc[pre_lt, live_cols].to_numpy(float) - fb.loc[pre_lt, live_cols].to_numpy(float))))
    max_post_pit = float(np.max(np.abs(fa.loc[post_gt, pit_cols].to_numpy(float) - fb.loc[post_gt, pit_cols].to_numpy(float))))
    assert max_pre_pit == 0.0, f"Pre-cutoff PIT leakage detected: {max_pre_pit}"
    assert max_pre_live == 0.0, f"Pre-cutoff halftime live leakage detected: {max_pre_live}"
    assert max_post_pit > 1.0, f"Post-cutoff mutation should propagate: {max_post_pit}"

    # Pure-JSON live exporter zero leakage & exact matchup feature antisymmetry
    snap_a = export_latest_team_second_half(2025, RAW_DATA_DIR, games_df=sub_g, pbox_df=sub_pb, outcomes_df=sub_o, as_of_date=cutoff, config=cfg)
    snap_b = export_latest_team_second_half(2025, RAW_DATA_DIR, games_df=g_mut, pbox_df=pb_mut, outcomes_df=o_mut, as_of_date=cutoff, config=cfg)
    assert snap_a == snap_b, "export_latest_team_second_half leaked post-cutoff data"
    json.dumps(snap_a)

    for t1, t2 in (("bos", "okc"), ("den", "lal"), ("mia", "nyk")):
        m_ab = compute_second_half_matchup_features(snap_a["teams"][t1], snap_a["teams"][t2], is_neutral=True)
        m_ba = compute_second_half_matchup_features(snap_a["teams"][t2], snap_a["teams"][t1], is_neutral=True)
        for c in pit_cols:
            assert abs(m_ab[c] + m_ba[c]) <= 1e-12

    # Live exporter exact parity on latest 2027 date
    pit_df = pd.read_parquet(DEFAULT_PIT_2H_PATH)
    s27 = pit_df[pit_df["season"] == 2027].sort_values(["game_date", "game_id"])
    chk_d = str(s27["game_date"].iloc[-1])
    snap_27 = export_latest_team_second_half(2027, RAW_DATA_DIR, games_df=games, pbox_df=pbox, as_of_date=chk_d, config=cfg)
    for r in s27[s27["game_date"] == chk_d].itertuples(index=False):
        mf = compute_second_half_matchup_features(snap_27["teams"][str(r.home_team)], snap_27["teams"][str(r.away_team)], is_neutral=bool(r.is_neutral))
        for c in pit_cols:
            assert abs(mf[c] - float(getattr(r, c))) <= 1e-12


def test_second_half_artifact_schema_and_sha256() -> None:
    """Validate pure-JSON second_half_v1.json, SHA-256 tamper check & untouched prior artifacts."""
    for untouched in ("regseason_v7.json", "regseason_v8.json", "first_half_v1.json", "playoffs_v4.json", "live_48m_v3.json"):
        assert (REPO_ROOT / "data" / "models" / untouched).is_file()

    rep = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    assert rep["second_half_2h"]["artifact"]["promoted"] is True, "second_half_v1 must be promoted"
    assert DEFAULT_2H_MODEL_PATH.is_file()
    art = load_second_half_artifact(DEFAULT_2H_MODEL_PATH)
    assert art.schema_version == 1
    assert art.kind == "nba_regseason_v7"
    assert art.version == "1.0.0"
    assert art.metadata.get("model_family") == "nba_second_half_v1"
    assert art.metadata.get("market_segment") == "2H"
    assert art.metadata.get("market_spreads_excluded") is True
    assert art.train_seasons == list(range(2019, 2027))
    assert art.val_seasons == [2025] and art.holdout_seasons == [2026]
    assert art.margin_linear is not None and art.linear.features == art.margin_linear.features
    assert art.calibration["neutral"].intercept == 0.0
    assert all(abs(m) <= 1e-12 for m in art.linear.mean)
    assert isinstance(art.metadata.get("halftime_final_win_spec"), dict)
    assert verify_artifact_sha256(art) and art.sha256 == compute_artifact_sha256(art)

    tampered = art.model_copy(deep=True)
    tampered.linear.coef[0] += 1e-5
    assert not verify_artifact_sha256(tampered)

    # Conditional first_half_v2.json check matching strict promotion gate
    if rep["first_half_v2"]["artifact"]["promoted"]:
        assert DEFAULT_1H_V2_MODEL_PATH.is_file()
        art1 = load_first_half_artifact(DEFAULT_1H_V2_MODEL_PATH)
        assert art1.kind == "nba_regseason_v7" and art1.version == "2.0.0"
        assert art1.metadata.get("model_family") == "nba_first_half_v2"
        assert verify_artifact_sha256(art1)
    else:
        assert not DEFAULT_1H_V2_MODEL_PATH.is_file()


def test_second_half_pure_json_subprocess_isolation() -> None:
    """Fresh subprocess loads & scores 2H (and 1H v2 if promoted) with ZERO ML/numpy/pandas/pickle imports."""
    assert DEFAULT_2H_MODEL_PATH.is_file()
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.inference import verify_artifact_sha256
from ml.second_half_model import (
    VENUE_ZERO_ON_NEUTRAL_2H, load_second_half_artifact,
    score_second_half_artifact, evaluate_second_half_decision_tier,
)
art = load_second_half_artifact({str(DEFAULT_2H_MODEL_PATH)!r})
assert verify_artifact_sha256(art)
f_ab = {{k: (0.0 if k in VENUE_ZERO_ON_NEUTRAL_2H else (0.29 if i % 2 == 0 else -0.21)) for i, k in enumerate(art.linear.features)}}
f_ab['margin_1h'] = 8.0
f_ba = {{k: (0.0 if k in VENUE_ZERO_ON_NEUTRAL_2H else -v) for k, v in f_ab.items()}}
ev = {{'pace_sum_pit': 202.0, 'ht_total_pts_pace': 5.0}}
o1 = score_second_half_artifact(art, f_ab, even_features=ev, neutral=True)
o2 = score_second_half_artifact(art, f_ba, even_features=ev, neutral=True)
assert abs((o1['win_prob_2h_home'] + o2['win_prob_2h_home']) - 1.0) <= 1e-12
assert abs(o1['fair_margin_2h_home'] + o2['fair_margin_2h_home']) <= 1e-12
assert abs(o1['z_2h'] + o2['z_2h']) <= 1e-12
assert abs((o1['win_prob_final_home'] + o2['win_prob_final_home']) - 1.0) <= 1e-12
assert abs(o1['expected_final_margin'] + o2['expected_final_margin']) <= 1e-12
assert abs(o1['sigma_final'] - o2['sigma_final']) <= 1e-12
assert evaluate_second_half_decision_tier(o1['win_prob_2h_home'], tier_rules=art.metadata['decision_tiers'])['tier'] in ('TRUST_80', 'STRONG_74', 'LEAN_66', 'PASS')
banned = ('numpy', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle', 'pandas', 'pyarrow')
loaded = [m for m in banned if m in sys.modules]
assert not loaded, f'Forbidden modules loaded: {{loaded}}'
print('PURE_JSON_2H_ISOLATED_OK')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PURE_JSON_2H_ISOLATED_OK" in proc.stdout


def test_second_half_exact_neutral_antisymmetry_and_physics() -> None:
    """Prove exact neutral antisymmetry <= 1e-12, halftime rubber-band physics & live feature symmetry."""
    art = load_second_half_artifact(DEFAULT_2H_MODEL_PATH)
    feats = list(art.linear.features)
    odd = [f for f in feats if f not in VENUE_ZERO_ON_NEUTRAL_2H]
    ven = [f for f in feats if f in VENUE_ZERO_ON_NEUTRAL_2H]
    rng = np.random.default_rng(202710)

    for _ in range(60):
        m1h = float(rng.normal(0.0, 11.0))
        f_ab = {f: float(rng.normal(0.0, 2.0)) for f in odd}
        f_ab["margin_1h"] = m1h
        f_ba = {f: -f_ab[f] for f in odd}
        for vf in ven:
            f_ab[vf], f_ba[vf] = float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0))
        ev = {"pace_sum_pit": float(rng.uniform(186.0, 212.0)), "ht_total_pts_pace": float(rng.normal(0.0, 10.0))}
        o1 = score_second_half_artifact(art, f_ab, margin_1h=m1h, even_features=ev, neutral=True)
        o2 = score_second_half_artifact(art, f_ba, margin_1h=-m1h, even_features=ev, neutral=True)
        assert abs((o1["win_prob_2h_home"] + o2["win_prob_2h_home"]) - 1.0) <= 1e-12
        assert abs(o1["fair_margin_2h_home"] + o2["fair_margin_2h_home"]) <= 1e-12
        assert abs(o1["z_2h"] + o2["z_2h"]) <= 1e-12
        assert abs((o1["win_prob_final_home"] + o2["win_prob_final_home"]) - 1.0) <= 1e-12
        assert abs(o1["expected_final_margin"] + o2["expected_final_margin"]) <= 1e-12
        assert abs(o1["z_final"] + o2["z_final"]) <= 1e-12
        assert abs(o1["sigma_final"] - o2["sigma_final"]) <= 1e-12

    # Neutral zero center + positive home HCA + NBA Halftime Rubber-Band physics
    f_zero = {f: 0.0 for f in feats}
    o_n = score_second_half_artifact(art, f_zero, margin_1h=0.0, neutral=True)
    o_h = score_second_half_artifact(art, f_zero, margin_1h=0.0, neutral=False)
    assert abs(o_n["win_prob_2h_home"] - 0.5) <= 1e-12 and abs(o_n["fair_margin_2h_home"]) <= 1e-12
    assert abs(o_n["win_prob_final_home"] - 0.5) <= 1e-12
    assert o_h["win_prob_2h_home"] > 0.5 and o_h["fair_margin_2h_home"] > 0.0

    # Equal teams, home leads +15 at half -> rubber-band pulls 2H negative yet full-game WP > 80%
    o_rb = score_second_half_artifact(art, f_zero, margin_1h=15.0, neutral=True)
    assert o_rb["fair_margin_2h_home"] < -1.5, f"Expected rubber-band < -1.5, got {o_rb['fair_margin_2h_home']}"
    assert o_rb["win_prob_final_home"] > 0.80, f"Expected +15 HT lead WP > 0.80, got {o_rb['win_prob_final_home']}"

    # Pure-stdlib halftime live boxscore helper odd/even symmetry
    hs = {"pit_fg3_pct": 0.37, "pit_efg_pct": 0.55, "pit_tov_per_poss": 0.13, "pit_1h_pts": 58.0, "pit_1h_poss": 50.5}
    as_ = {"pit_fg3_pct": 0.35, "pit_efg_pct": 0.52, "pit_tov_per_poss": 0.145, "pit_1h_pts": 54.0, "pit_1h_poss": 49.0}
    l_ab = compute_halftime_live_features(
        home_1h=62, away_1h=51, poss_1h=51.0, home_fgm_1h=23, home_fga_1h=44, away_fgm_1h=19, away_fga_1h=46,
        home_fg3m_1h=9, home_fg3a_1h=19, away_fg3m_1h=5, away_fg3a_1h=18, home_ftm_1h=7, home_fta_1h=9,
        away_ftm_1h=8, away_fta_1h=10, home_orb_1h=6, away_orb_1h=4, home_tov_1h=5, away_tov_1h=8,
        home_pf_1h=9, away_pf_1h=11, hs=hs, as_=as_, q3_poss_home=1.0, ht_xefg_qual_diff=0.45, ht_foul_trouble_diff=1.5,
    )
    l_ba = compute_halftime_live_features(
        home_1h=51, away_1h=62, poss_1h=51.0, home_fgm_1h=19, home_fga_1h=46, away_fgm_1h=23, away_fga_1h=44,
        home_fg3m_1h=5, home_fg3a_1h=18, away_fg3m_1h=9, away_fg3a_1h=19, home_ftm_1h=8, home_fta_1h=10,
        away_ftm_1h=7, away_fta_1h=9, home_orb_1h=4, away_orb_1h=6, home_tov_1h=8, away_tov_1h=5,
        home_pf_1h=11, away_pf_1h=9, hs=as_, as_=hs, q3_poss_home=-1.0, ht_xefg_qual_diff=-0.45, ht_foul_trouble_diff=-1.5,
    )
    for k in HALFTIME_LIVE_ODD_FEATURES:
        assert abs(l_ab[k] + l_ba[k]) <= 1e-12
    assert abs(l_ab["ht_total_pts_pace"] - l_ba["ht_total_pts_pace"]) <= 1e-12

    if DEFAULT_1H_V2_MODEL_PATH.is_file():
        art1 = load_first_half_artifact(DEFAULT_1H_V2_MODEL_PATH)
        f1 = {k: (0.0 if k in VENUE_ZERO_ON_NEUTRAL_2H else 0.25) for k in art1.linear.features}
        f1b = {k: (0.0 if k in VENUE_ZERO_ON_NEUTRAL_2H else -0.25) for k in art1.linear.features}
        p1, s1, _, z1, _ = score_first_half_features(art1, f1, neutral=True)
        p2, s2, _, z2, _ = score_first_half_features(art1, f1b, neutral=True)
        assert abs((p1 + p2) - 1.0) <= 1e-12 and abs(s1 + s2) <= 1e-12 and abs(z1 + z2) <= 1e-12


def test_v10b_oot_promotion_gates_and_modularity() -> None:
    """Verify strict CV-only selection, 2^4 power-set, 72-config grid, OOT promotion gates & file ceilings."""
    assert RESULTS_PATH.is_file(), "hillclimb/v10b_2h_1h_results.json must exist"
    rep = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    assert rep["integrity"]["selection_strictly_2021_2025_cv"] is True
    assert rep["integrity"]["zero_2026_2027_peeking"] is True
    assert rep["integrity"]["pit_2h_zero_leakage_and_live_parity"]["passed"] is True
    assert rep["integrity"]["pure_json_subprocess_isolation_2h"]["passed"] is True
    assert rep["integrity"]["pure_json_subprocess_isolation_1h_v2"]["passed"] is True

    # Modularity ceilings
    assert len((REPO_ROOT / "ml" / "second_half_model.py").read_text(encoding="utf-8").splitlines()) < 800
    assert len((REPO_ROOT / "hillclimb" / "v10b_2h_1h_ablation.py").read_text(encoding="utf-8").splitlines()) < 800
    assert len(Path(__file__).read_text(encoding="utf-8").splitlines()) < 350

    s2 = rep["second_half_2h"]
    assert len(s2["powerset_2x4_cv_2021_2025"]) == 16
    assert s2["bounded_grid_total_configs"] == 72
    cv_m, cv_b = s2["locked_splits"]["cv_2021_2025"]["model_2h_incl_ot"], s2["locked_splits"]["cv_2021_2025"]["scaled_v8_2h_incl_ot"]
    pl_m, pl_b = s2["locked_splits"]["pooled_2021_2027"]["model_2h_incl_ot"], s2["locked_splits"]["pooled_2021_2027"]["scaled_v8_2h_incl_ot"]
    assert cv_m["n_games"] == 6002 and pl_m["n_games"] == 7643
    assert cv_m["n_decided"] + cv_m["n_ties"] == cv_m["n_games"]
    assert s2["artifact"]["promoted"] is True
    assert cv_m["log_loss"] < cv_b["log_loss"] and cv_m["margin_mae"] < cv_b["margin_mae"] and cv_m["margin_rmse"] < cv_b["margin_rmse"]
    assert pl_m["log_loss"] < pl_b["log_loss"] and pl_m["margin_mae"] < pl_b["margin_mae"] and pl_m["margin_rmse"] < pl_b["margin_rmse"]
    assert pl_m["wins_correct"] > pl_b["wins_correct"]

    rec_fg, rec_v3 = s2["locked_splits"]["recent_2025_2027"]["halftime_final_win_model"], s2["locked_splits"]["recent_2025_2027"]["live_48m_v3_halftime_mu_v8"]
    pl_fg, pl_v3 = s2["locked_splits"]["pooled_2021_2027"]["halftime_final_win_model"], s2["locked_splits"]["pooled_2021_2027"]["live_48m_v3_halftime_mu_v8"]
    assert rec_fg["log_loss"] < rec_v3["log_loss"] and pl_fg["log_loss"] < pl_v3["log_loss"]

    # 1H v2 promotion consistency check
    s1 = rep["first_half_v2"]
    cv2, cv1 = s1["locked_splits"]["cv_2021_2025"]["first_half_v2"], s1["locked_splits"]["cv_2021_2025"]["first_half_v1_ref"]
    pl2, pl1 = s1["locked_splits"]["pooled_2021_2027"]["first_half_v2"], s1["locked_splits"]["pooled_2021_2027"]["first_half_v1_ref"]
    expected_1h_promo = (cv2["log_loss"] < cv1["log_loss"] and cv2["wins_correct"] > cv1["wins_correct"] and pl2["log_loss"] < pl1["log_loss"] and pl2["wins_correct"] > pl1["wins_correct"])
    assert s1["artifact"]["promoted"] is expected_1h_promo
