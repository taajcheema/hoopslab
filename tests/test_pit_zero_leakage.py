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

from ml.features_pit import CANONICAL_REGSEASON_FEATURES, build_regseason_pit_features
from ml.player_impact import compute_pit_player_impact, compute_pit_rosters_as_of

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
    # Flip winners and inject huge score/box perturbations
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

    # Exclude target columns (which we intentionally mutated on `== cutoff`)
    excluded = {"home_win", "margin_home"}
    feature_cols = [c for c in base_df.columns if c not in excluded]

    # Strictly earlier games (< cutoff) AND pre-game features ON cutoff (== cutoff)
    pre_mask = base_df["game_date"].astype(str) <= cutoff
    assert int(pre_mask.sum()) > 1000
    assert int((base_df["game_date"].astype(str) == cutoff).sum()) > 0

    for col in feature_cols:
        a = base_df.loc[pre_mask, col].to_numpy()
        b = mut_df.loc[pre_mask, col].to_numpy()
        assert np.array_equal(a, b), f"LEAKAGE DETECTED in column `{col}` for game_date <= {cutoff}"

    # Sanity check: games strictly AFTER cutoff MUST reflect the mutated past
    post_mask = base_df["game_date"].astype(str) > cutoff
    assert int(post_mask.sum()) > 300
    assert not np.array_equal(
        base_df.loc[post_mask, "adj_net_diff"].to_numpy(),
        mut_df.loc[post_mask, "adj_net_diff"].to_numpy(),
    )
    assert not np.array_equal(
        base_df.loc[post_mask, "active_par_diff"].to_numpy(),
        mut_df.loc[post_mask, "active_par_diff"].to_numpy(),
    )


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
    """Direct PIT invariance test on `ml.player_impact` functions."""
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


def test_pit_feature_integrity_and_bounds(
    sample_slice: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify zero NaNs/infs, canonical feature completeness, and neutral-site zeroing."""
    games, pbox = sample_slice
    df = build_regseason_pit_features(games, pbox)

    assert not df.empty
    assert int(df.isna().sum().sum()) == 0
    for col in CANONICAL_REGSEASON_FEATURES:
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
