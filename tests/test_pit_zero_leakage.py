"""Zero-leakage Point-in-Time (PIT) invariant tests for HoopsLab Regular Season features.

Proves structurally and empirically that mutating or deleting games and player box
scores on or after `cutoff_date` changes ZERO feature values (bit-for-bit identical)
for all earlier games (`game_date < cutoff_date`) and pre-game features on `cutoff_date`.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.features_pit import (
    CANONICAL_REGSEASON_FEATURES,
    build_regseason_pit_features,
    export_latest_team_v2_snapshot,
)
from ml.player_impact import (
    compute_pit_player_impact,
    compute_pit_rosters_as_of,
    export_latest_team_par_features,
)
from ml.regseason_model import LIVE_TEAM_FIELDS_REQUIRED_V2, REGSEASON_V2_FEATURES

GAMES_PATH = REPO_ROOT / "data" / "raw" / "canonical_games.parquet"
PBOX_PATH = REPO_ROOT / "data" / "raw" / "canonical_player_box.parquet"


@pytest.fixture(scope="module")
def sample_slice() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load real 2025-2026 canonical games & player box slice (spans season boundary)."""
    games = pd.read_parquet(GAMES_PATH)
    pbox = pd.read_parquet(PBOX_PATH)
    g_sub = games[games["season"].isin([2025, 2026])].copy().reset_index(drop=True)
    p_sub = pbox[pbox["season"].isin([2025, 2026])].copy().reset_index(drop=True)
    return g_sub, p_sub


def _mutate_future_frames(
    games: pd.DataFrame,
    pbox: pd.DataFrame,
    cutoff_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggressively corrupt outcomes, box stats, and player logs for game_date >= cutoff."""
    g_mut = games.copy()
    mask_g = g_mut["game_date"].astype(str) >= cutoff_date
    orig_h = g_mut.loc[mask_g, "home_score"].copy()
    orig_a = g_mut.loc[mask_g, "away_score"].copy()
    g_mut.loc[mask_g, "home_score"] = orig_a + 37
    g_mut.loc[mask_g, "away_score"] = np.maximum(40, orig_h - 29)
    g_mut.loc[mask_g, "margin_home"] = g_mut.loc[mask_g, "home_score"] - g_mut.loc[mask_g, "away_score"]
    g_mut.loc[mask_g, "home_win"] = (g_mut.loc[mask_g, "margin_home"] > 0).astype(np.int8)
    g_mut.loc[mask_g, "home_poss_est"] = g_mut.loc[mask_g, "home_poss_est"] + 18.0
    g_mut.loc[mask_g, "away_poss_est"] = g_mut.loc[mask_g, "away_poss_est"] + 18.0
    for col in ("home_fgm", "home_fg3m", "home_orb", "away_tov"):
        g_mut.loc[mask_g, col] = g_mut.loc[mask_g, col] + 12.0

    p_mut = pbox.copy()
    mask_p = p_mut["game_date"].astype(str) >= cutoff_date
    p_mut.loc[mask_p, "pts"] = p_mut.loc[mask_p, "pts"] + 25.0
    p_mut.loc[mask_p, "plus_minus"] = -p_mut.loc[mask_p, "plus_minus"] + 15.0
    p_mut.loc[mask_p, "did_not_play"] = ~p_mut.loc[mask_p, "did_not_play"].astype(bool)
    p_mut.loc[mask_p, "minutes"] = np.where(p_mut.loc[mask_p, "did_not_play"], 0.0, 36.0)
    return g_mut, p_mut


def test_pit_features_bit_for_bit_zero_leakage_on_future_mutation(
    sample_slice: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Mutating games & box scores >= cutoff changes ZERO feature values for <= cutoff."""
    games, pbox = sample_slice
    cutoff = "2026-01-15"

    base_df = build_regseason_pit_features(games, pbox)
    g_mut, p_mut = _mutate_future_frames(games, pbox, cutoff)
    mut_df = build_regseason_pit_features(g_mut, p_mut)

    assert len(base_df) == len(mut_df)
    assert list(base_df["game_id"]) == list(mut_df["game_id"])

    excluded = {"home_win", "margin_home"}
    feature_cols = [c for c in base_df.columns if c not in excluded]

    pre_mask = base_df["game_date"].astype(str) <= cutoff
    assert int(pre_mask.sum()) > 1000
    assert int((base_df["game_date"].astype(str) == cutoff).sum()) > 0

    for col in feature_cols:
        a = base_df.loc[pre_mask, col].to_numpy()
        b = mut_df.loc[pre_mask, col].to_numpy()
        assert np.array_equal(a, b), f"LEAKAGE DETECTED in column `{col}` for game_date <= {cutoff}"

    # Sanity check: games strictly AFTER cutoff MUST reflect mutated past across v2 engines
    post_mask = base_df["game_date"].astype(str) > cutoff
    assert int(post_mask.sum()) > 300
    for col in (
        "adj_net_diff",
        "def_3opp_luck_slow",
        "fast_drtg_3opp_delta",
        "active_par_diff",
        "roster_par_net_diff",
        "lineup_med_diff",
    ):
        assert not np.array_equal(
            base_df.loc[post_mask, col].to_numpy(),
            mut_df.loc[post_mask, col].to_numpy(),
        ), f"Expected post-cutoff change in `{col}`"


def test_pit_features_bit_for_bit_identical_when_future_truncated(
    sample_slice: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Deleting all future games & player logs (> cutoff) leaves <= cutoff bit-for-bit identical."""
    games, pbox = sample_slice
    cutoff = "2025-12-20"

    full_df = build_regseason_pit_features(games, pbox)
    trunc_df = build_regseason_pit_features(
        games[games["game_date"].astype(str) <= cutoff].copy(),
        pbox[pbox["game_date"].astype(str) <= cutoff].copy(),
    )

    full_pre = full_df[full_df["game_date"].astype(str) <= cutoff].reset_index(drop=True)
    trunc_pre = trunc_df.reset_index(drop=True)
    assert len(full_pre) == len(trunc_pre) > 1000

    for col in full_pre.columns:
        assert np.array_equal(
            full_pre[col].to_numpy(),
            trunc_pre[col].to_numpy(),
        ), f"Truncation drift detected in `{col}`"


def test_pit_player_impact_and_rosters_zero_leakage(
    sample_slice: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Direct PIT invariance test on `ml.player_impact` functions & live PAR exporter."""
    games, pbox = sample_slice
    cutoff = "2026-02-01"
    g_mut, p_mut = _mutate_future_frames(games, pbox, cutoff)

    pi_base = compute_pit_player_impact(games, pbox)
    pi_mut = compute_pit_player_impact(g_mut, p_mut)

    pre = pi_base["game_date"].astype(str) <= cutoff
    for col in pi_base.columns:
        assert np.array_equal(
            pi_base.loc[pre, col].to_numpy(),
            pi_mut.loc[pre, col].to_numpy(),
        ), f"Player impact leakage detected in `{col}`"

    r_base = compute_pit_rosters_as_of(games, pbox, cutoff, season=2026)
    r_mut = compute_pit_rosters_as_of(g_mut, p_mut, cutoff, season=2026)
    assert r_base == r_mut

    par_base = export_latest_team_par_features(games, pbox, season=2026, as_of_date=cutoff)
    par_mut = export_latest_team_par_features(g_mut, p_mut, season=2026, as_of_date=cutoff)
    assert par_base == par_mut
    assert len(par_base) == 30


def test_export_latest_team_v2_snapshot_zero_leakage_and_parity(
    sample_slice: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify `export_latest_team_v2_snapshot` has zero leakage and bit-for-bit Ridge parity."""
    games, pbox = sample_slice
    cutoff = "2026-01-15"
    g_mut, p_mut = _mutate_future_frames(games, pbox, cutoff)

    snap_base = export_latest_team_v2_snapshot(games, pbox, season=2026, as_of_date=cutoff)
    snap_mut = export_latest_team_v2_snapshot(g_mut, p_mut, season=2026, as_of_date=cutoff)
    assert snap_base == snap_mut
    assert len(snap_base) == 30

    for tid, row in snap_base.items():
        for req_key in LIVE_TEAM_FIELDS_REQUIRED_V2:
            assert req_key in row, f"Missing live key `{req_key}` for team `{tid}`"
            if req_key != "roster":
                assert np.isfinite(float(row[req_key])), f"Non-finite `{req_key}` for `{tid}`"

    feat_df = build_regseason_pit_features(games, pbox)
    day_row = feat_df[feat_df["game_date"].astype(str) == cutoff].iloc[0]
    h_s, a_s = snap_base[str(day_row["home_team"])], snap_base[str(day_row["away_team"])]
    assert abs((h_s["adj_ortg"] - a_s["adj_ortg"]) - float(day_row["adj_ortg_diff"])) <= 1e-3
    assert abs((h_s["adj_drtg"] - a_s["adj_drtg"]) - float(day_row["adj_drtg_diff"])) <= 1e-3
    assert abs((h_s["adj_net"] - a_s["adj_net"]) - float(day_row["adj_net_diff"])) <= 1e-3
    assert abs((h_s["def_3opp_luck_slow"] - a_s["def_3opp_luck_slow"]) - float(day_row["def_3opp_luck_slow"])) <= 1e-3
    assert abs((h_s["fast_drtg_3opp_delta"] - a_s["fast_drtg_3opp_delta"]) - float(day_row["fast_drtg_3opp_delta"])) <= 1e-3
    assert abs((h_s["fast_def_3luck_delta"] - a_s["fast_def_3luck_delta"]) - float(day_row["fast_def_3luck_delta"])) <= 1e-3


def test_pit_feature_integrity_and_bounds(
    sample_slice: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify zero NaNs/infs, canonical & v2 feature completeness, and neutral-site zeroing."""
    games, pbox = sample_slice
    df = build_regseason_pit_features(games, pbox)

    assert not df.empty
    assert int(df.isna().sum().sum()) == 0
    for col in set(CANONICAL_REGSEASON_FEATURES) | set(REGSEASON_V2_FEATURES):
        assert col in df.columns
        vals = df[col].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(vals)), f"Non-finite values in {col}"

    assert (df["rest_diff"].between(-3.0, 3.0)).all()
    assert (df["elo_prob_home"].gt(0.0) & df["elo_prob_home"].lt(1.0)).all()
    assert (df["net_rtg_prob_home"].gt(0.0) & df["net_rtg_prob_home"].lt(1.0)).all()

    neut = df[df["is_neutral"]]
    if not neut.empty:
        assert (neut["is_home"] == 0.0).all()
        assert (neut["travel_miles"] == 0.0).all()
        assert (neut["tz_delta"] == 0.0).all()
        assert (neut["altitude_shock"] == 0.0).all()
