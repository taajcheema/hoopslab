"""SportsDataverse NBA Parquet downloader and local cache (`data/raw/{season}/`).

Downloads official SportsDataverse ESPN NBA Parquet releases:
  - Schedules:        `nba_schedule_{season}.parquet` (`2018..2027`)
  - Team boxscores:   `team_box_{season}.parquet` (`2018..2027`)
  - Player boxscores: `player_box_{season}.parquet` (`2018..2027`)
  - Play-by-play:     `play_by_play_{season}.parquet` (`2022..2026`, optional)
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import requests

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"

SDV_BASE_URL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"

SDV_DATASETS: Dict[str, Tuple[str, str]] = {
    "schedule": ("espn_nba_schedules", "nba_schedule_{season}.parquet"),
    "team_box": ("espn_nba_team_boxscores", "team_box_{season}.parquet"),
    "player_box": ("espn_nba_player_boxscores", "player_box_{season}.parquet"),
    "pbp": ("espn_nba_pbp", "play_by_play_{season}.parquet"),
}

DEFAULT_SEASONS: Tuple[int, ...] = tuple(range(2018, 2028))
DEFAULT_PBP_SEASONS: Tuple[int, ...] = tuple(range(2022, 2027))

HTTP_HEADERS = {
    "User-Agent": "HoopsLab/1.0 (+https://hoopslab.taajcheema.com)",
    "Accept": "application/octet-stream",
}


def build_sdv_url(dataset: str, season: int) -> str:
    """Return the SportsDataverse release URL for a dataset and season."""
    if dataset not in SDV_DATASETS:
        raise ValueError(f"Unknown SDV dataset '{dataset}'. Valid: {sorted(SDV_DATASETS)}")
    release_tag, filename_tpl = SDV_DATASETS[dataset]
    filename = filename_tpl.format(season=int(season))
    return f"{SDV_BASE_URL}/{release_tag}/{filename}"


def local_sdv_path(dataset: str, season: int, raw_dir: Path = RAW_DATA_DIR) -> Path:
    """Return the local cache path `data/raw/{season}/{filename}`."""
    if dataset not in SDV_DATASETS:
        raise ValueError(f"Unknown SDV dataset '{dataset}'. Valid: {sorted(SDV_DATASETS)}")
    _, filename_tpl = SDV_DATASETS[dataset]
    return raw_dir / str(int(season)) / filename_tpl.format(season=int(season))


def download_sdv_file(
    dataset: str,
    season: int,
    *,
    raw_dir: Path = RAW_DATA_DIR,
    force: bool = False,
    timeout: int = 120,
    max_retries: int = 3,
    session: Optional[requests.Session] = None,
) -> Path:
    """Download a single SportsDataverse Parquet file with atomic rename and caching."""
    dest = local_sdv_path(dataset, season, raw_dir=raw_dir)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest

    url = build_sdv_url(dataset, season)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".parquet.tmp")

    client = session or requests.Session()
    last_err: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            with client.get(url, headers=HTTP_HEADERS, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                with open(tmp_path, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        if chunk:
                            fh.write(chunk)
            if tmp_path.stat().st_size == 0:
                raise IOError(f"Empty download received from {url}")
            tmp_path.replace(dest)
            logger.info("Downloaded %s -> %s (%d bytes)", url, dest, dest.stat().st_size)
            return dest
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if attempt < max_retries:
                backoff = min(2.0 ** attempt, 10.0)
                logger.warning(
                    "Retry %d/%d for %s (%s) after error: %s",
                    attempt,
                    max_retries,
                    dataset,
                    season,
                    exc,
                )
                time.sleep(backoff)

    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts: {last_err}") from last_err


def download_sdv_seasons(
    seasons: Sequence[int] = DEFAULT_SEASONS,
    *,
    include_pbp: bool = False,
    pbp_seasons: Iterable[int] = DEFAULT_PBP_SEASONS,
    raw_dir: Path = RAW_DATA_DIR,
    force: bool = False,
    refresh_seasons: Optional[Set[int]] = None,
    max_workers: int = 4,
) -> Dict[str, Dict[int, Path]]:
    """Download & cache SDV Parquet files for all requested seasons.

    Returns `{dataset: {season: local_path}}`.
    """
    refresh_set = set(refresh_seasons or set())
    pbp_set = set(int(s) for s in pbp_seasons)
    season_list = sorted({int(s) for s in seasons})

    tasks: List[Tuple[str, int, bool]] = []
    for season in season_list:
        season_force = force or (season in refresh_set)
        for ds in ("schedule", "team_box", "player_box"):
            tasks.append((ds, season, season_force))
        if include_pbp and season in pbp_set:
            tasks.append(("pbp", season, season_force))

    results: Dict[str, Dict[int, Path]] = {
        "schedule": {},
        "team_box": {},
        "player_box": {},
        "pbp": {},
    }

    if max_workers <= 1:
        session = requests.Session()
        for ds, season, season_force in tasks:
            results[ds][season] = download_sdv_file(
                ds, season, raw_dir=raw_dir, force=season_force, session=session
            )
        return results

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {
            pool.submit(
                download_sdv_file,
                ds,
                season,
                raw_dir=raw_dir,
                force=season_force,
            ): (ds, season)
            for ds, season, season_force in tasks
        }
        for future in as_completed(future_map):
            ds, season = future_map[future]
            results[ds][season] = future.result()

    return results
