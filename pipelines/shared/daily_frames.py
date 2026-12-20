"""Season SDV Parquet loader/upserter and recent-game-date collector for `collect_daily.py`."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

from pipelines.backfill_nba_history import (
    _write_parquet_atomic,
    process_season_games,
    process_season_player_box,
    run_backfill,
)
from pipelines.shared.sdv_loader import RAW_DATA_DIR, download_sdv_file

logger = logging.getLogger(__name__)


def load_or_refresh_season_frames(
    season: int,
    *,
    raw_dir: Path = RAW_DATA_DIR,
    refresh_sdv: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load/refresh season games, player_box, and schedule; rebuilds canonical Parquets when missing."""
    canonical_games_path = raw_dir / "canonical_games.parquet"
    canonical_pbox_path = raw_dir / "canonical_player_box.parquet"
    canonical_sched_path = raw_dir / f"canonical_schedule_{season}.parquet"

    if (
        not refresh_sdv
        and canonical_games_path.exists()
        and canonical_pbox_path.exists()
        and canonical_sched_path.exists()
    ):
        g_all = pd.read_parquet(canonical_games_path)
        g_s = g_all[(g_all["season"] == season) & (g_all["season_type"] == 2)].copy()
        if not g_s.empty:
            p_all = pd.read_parquet(canonical_pbox_path)
            p_s = p_all[(p_all["season"] == season) & (p_all["season_type"] == 2)].copy()
            sched_s = pd.read_parquet(canonical_sched_path)
            return g_s, p_s, sched_s

    # Fresh CI runner fix: rebuild canonical Parquets for [season-1, season] so v2..v5b exporters always run
    if not canonical_games_path.exists() or not canonical_pbox_path.exists():
        build_seasons = sorted({max(2018, int(season) - 1), int(season)})
        logger.info("Rebuilding missing canonical Parquets for seasons %s", build_seasons)
        run_backfill(
            seasons=build_seasons,
            include_pbp=False,
            raw_dir=raw_dir,
            force=False,
            refresh_seasons={int(season)} if refresh_sdv else set(),
        )
        g_all = pd.read_parquet(canonical_games_path)
        p_all = pd.read_parquet(canonical_pbox_path)
        g_s = g_all[(g_all["season"] == season) & (g_all["season_type"] == 2)].copy()
        p_s = p_all[(p_all["season"] == season) & (p_all["season_type"] == 2)].copy()
        if canonical_sched_path.exists():
            sched_s = pd.read_parquet(canonical_sched_path)
        else:
            sched_raw = download_sdv_file("schedule", season, raw_dir=raw_dir, force=False)
            tbox_raw = download_sdv_file("team_box", season, raw_dir=raw_dir, force=False)
            _, sched_s = process_season_games(season, sched_raw, tbox_raw)
            _write_parquet_atomic(sched_s, canonical_sched_path)
        return g_s, p_s, sched_s

    # Canonical Parquets exist: refresh ONLY `season` and upsert in place (preserving prior seasons!)
    sched_raw = download_sdv_file("schedule", season, raw_dir=raw_dir, force=refresh_sdv)
    tbox_raw = download_sdv_file("team_box", season, raw_dir=raw_dir, force=refresh_sdv)
    pbox_raw = download_sdv_file("player_box", season, raw_dir=raw_dir, force=refresh_sdv)

    games_s, sched_s = process_season_games(season, sched_raw, tbox_raw, player_box_path=pbox_raw)
    pbox_all_s = process_season_player_box(season, pbox_raw, games_s)

    if refresh_sdv:
        g_prev = pd.read_parquet(canonical_games_path)
        g_merged = (
            pd.concat([g_prev[g_prev["season"] != season], games_s], ignore_index=True)
            .drop_duplicates(subset=["game_id"], keep="last")
            .sort_values(["season", "game_date", "game_id"])
            .reset_index(drop=True)
        )
        _write_parquet_atomic(g_merged, canonical_games_path)

        p_prev = pd.read_parquet(canonical_pbox_path)
        p_merged = (
            pd.concat([p_prev[p_prev["season"] != season], pbox_all_s], ignore_index=True)
            .drop_duplicates(subset=["game_id", "team_id", "player_id"], keep="last")
            .sort_values(["season", "game_date", "game_id", "team_id", "player_id"])
            .reset_index(drop=True)
        )
        _write_parquet_atomic(p_merged, canonical_pbox_path)
        _write_parquet_atomic(sched_s, canonical_sched_path)

    games_reg = games_s[games_s["season_type"] == 2].copy()
    pbox_reg = pbox_all_s[pbox_all_s["season_type"] == 2].copy()
    return games_reg, pbox_reg, sched_s


def collect_recent_game_dates(
    games_s: pd.DataFrame,
    team_slugs: List[str],
    extra_completed_scoreboards: Sequence[Dict[str, Any]],
) -> Dict[str, List[str]]:
    """Build sorted recent completed game dates per team (SDV + yesterday/today ESPN finals)."""
    by_team: Dict[str, set[str]] = {t: set() for t in team_slugs}
    if not games_s.empty:
        for row in games_s.itertuples(index=False):
            gd = str(row.game_date)[:10]
            if row.home_team in by_team:
                by_team[row.home_team].add(gd)
            if row.away_team in by_team:
                by_team[row.away_team].add(gd)
    for sb in extra_completed_scoreboards:
        for g in (sb or {}).get("games") or []:
            if not (g.get("completed") or str(g.get("state") or "").lower() == "post"):
                continue
            gd = str(g.get("game_date") or "")[:10]
            if len(gd) != 10:
                continue
            for side in ("home", "away"):
                tid = (g.get(side) or {}).get("team_id")
                if tid in by_team:
                    by_team[tid].add(gd)
    return {t: sorted(ds)[-6:] for t, ds in by_team.items()}
