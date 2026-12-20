#!/usr/bin/env python3
"""Historical NBA backfill & canonical Parquet builder (`2018..2027`).

Downloads SportsDataverse NBA Parquet releases into `data/raw/{season}/` and
builds three clean, deduplicated, zero-leakage-ready canonical datasets:
  - `data/raw/canonical_games.parquet`
  - `data/raw/canonical_player_box.parquet`
  - `data/raw/canonical_schedule_2027.parquet`

Usage:
  .venv/bin/python pipelines/backfill_nba_history.py --seasons 2018-2027 --include-pbp
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.shared.sdv_loader import (
    DEFAULT_PBP_SEASONS,
    DEFAULT_SEASONS,
    RAW_DATA_DIR,
    download_sdv_seasons,
)
from pipelines.shared.team_map import export_team_map, resolve_team_slug

logger = logging.getLogger(__name__)

NEUTRAL_VENUES = {
    "lake buena vista",
    "las vegas",
    "mexico city",
    "paris",
    "london",
    "abu dhabi",
    "saitama",
    "mumbai",
    "macau",
    "berlin",
}

BOX_STAT_COLS = [
    "fgm",
    "fga",
    "fg3m",
    "fg3a",
    "ftm",
    "fta",
    "orb",
    "drb",
    "trb",
    "ast",
    "stl",
    "blk",
    "tov",
    "pf",
    "poss_est",
]

CANONICAL_GAME_COLUMNS = (
    [
        "game_id",
        "season",
        "game_date",
        "season_type",
        "is_playin",
        "is_neutral",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "home_win",
        "margin_home",
    ]
    + [f"home_{c}" for c in BOX_STAT_COLS]
    + [f"away_{c}" for c in BOX_STAT_COLS]
)

CANONICAL_PLAYER_COLUMNS = [
    "game_id",
    "season",
    "game_date",
    "season_type",
    "is_playin",
    "team_id",
    "opp_id",
    "player_id",
    "player_name",
    "position",
    "starter",
    "minutes",
    "pts",
    "reb",
    "orb",
    "drb",
    "ast",
    "stl",
    "blk",
    "tov",
    "pf",
    "fgm",
    "fga",
    "fg3m",
    "fg3a",
    "ftm",
    "fta",
    "plus_minus",
    "did_not_play",
]

CANONICAL_SCHEDULE_COLUMNS = [
    "game_id",
    "game_date",
    "home_team",
    "away_team",
    "completed",
    "home_score",
    "away_score",
    "is_neutral",
]


def parse_seasons_arg(spec: str) -> List[int]:
    """Parse season spec like '2018-2027', '2025,2026,2027', or '2027'."""
    out: Set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start, end = int(start_s.strip()), int(end_s.strip())
            if end < start:
                raise ValueError(f"Invalid season range: {token}")
            out.update(range(start, end + 1))
        else:
            out.add(int(token))
    if not out:
        raise ValueError(f"No seasons parsed from '{spec}'")
    return sorted(out)


def _clean_id_series(series: pd.Series) -> pd.Series:
    """Normalize numeric/string IDs like 401859967.0 -> '401859967'."""
    num = pd.to_numeric(series, errors="coerce")
    out = pd.Series(pd.NA, index=series.index, dtype="object")
    valid = num.notna()
    out.loc[valid] = num.loc[valid].astype("int64").astype(str)
    fallback = ~valid & series.notna()
    out.loc[fallback] = series.loc[fallback].astype(str).str.strip()
    return out


def _resolve_team_series(abbr_series: pd.Series, id_series: Optional[pd.Series] = None) -> pd.Series:
    """Resolve team slugs primarily via ESPN abbreviation with ESPN team_id fallback."""
    resolved = abbr_series.map(resolve_team_slug)
    if id_series is not None:
        missing = resolved.isna()
        if missing.any():
            resolved.loc[missing] = id_series.loc[missing].map(resolve_team_slug)
    return resolved


def _iso_date_series(df: pd.DataFrame) -> pd.Series:
    if "game_date" in df.columns:
        return pd.to_datetime(df["game_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    return pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")


def _detect_neutral(df: pd.DataFrame, season: int) -> pd.Series:
    neutral = df.get("neutral_site", pd.Series(False, index=df.index)).fillna(False).astype(bool)
    city = (
        df.get("venue_address_city", pd.Series("", index=df.index))
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )
    is_neutral_venue = city.isin(NEUTRAL_VENUES)
    if season == 2020:
        gdate = _iso_date_series(df).fillna("")
        is_neutral_venue = is_neutral_venue | ((gdate >= "2020-07-25") & (gdate <= "2020-10-15"))
    return (neutral | is_neutral_venue).astype(bool)


def _detect_playin(df: pd.DataFrame, raw_season_type: pd.Series) -> pd.Series:
    headlines = (
        df.get("notes_headline", pd.Series("", index=df.index))
        .fillna("")
        .astype(str)
    )
    return ((raw_season_type == 5) | headlines.str.contains("play-in", case=False, na=False)).astype(bool)


def _parse_plus_minus(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace("+", "", regex=False)
        .replace({"": np.nan, "--": np.nan, "nan": np.nan, "None": np.nan, "<NA>": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce").fillna(0.0).astype("float32")


def _build_team_box_wide(tb_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot team_box (2 rows per game) into one wide row per game_id."""
    if tb_df.empty:
        return pd.DataFrame(columns=["game_id"] + [f"home_{c}" for c in BOX_STAT_COLS] + [f"away_{c}" for c in BOX_STAT_COLS])

    work = tb_df.copy()
    work["game_id"] = _clean_id_series(work["game_id"])
    work["team_slug"] = _resolve_team_series(work["team_abbreviation"], work.get("team_id"))
    work["side"] = work["team_home_away"].astype(str).str.strip().str.lower()
    work = work[work["game_id"].notna() & work["team_slug"].notna() & work["side"].isin({"home", "away"})]

    def _num(col: str, fallback: Optional[str] = None) -> pd.Series:
        s = pd.to_numeric(work[col], errors="coerce") if col in work.columns else pd.Series(np.nan, index=work.index)
        if fallback and fallback in work.columns:
            s = s.fillna(pd.to_numeric(work[fallback], errors="coerce"))
        return s.fillna(0.0).astype("float32")

    fga = _num("field_goals_attempted")
    orb = _num("offensive_rebounds")
    fta = _num("free_throws_attempted")
    tov = _num("total_turnovers", fallback="turnovers")
    poss_est = (fga - orb + tov + 0.44 * fta).clip(lower=1.0).astype("float32")

    stats = pd.DataFrame(
        {
            "game_id": work["game_id"],
            "side": work["side"],
            "team_slug": work["team_slug"],
            "fgm": _num("field_goals_made"),
            "fga": fga,
            "fg3m": _num("three_point_field_goals_made"),
            "fg3a": _num("three_point_field_goals_attempted"),
            "ftm": _num("free_throws_made"),
            "fta": fta,
            "orb": orb,
            "drb": _num("defensive_rebounds"),
            "trb": _num("total_rebounds"),
            "ast": _num("assists"),
            "stl": _num("steals"),
            "blk": _num("blocks"),
            "tov": tov,
            "pf": _num("fouls"),
            "poss_est": poss_est,
        }
    )

    stats = stats[stats["fga"] >= 30.0].drop_duplicates(subset=["game_id", "side"], keep="last")
    home_df = stats[stats["side"] == "home"].drop(columns=["side", "team_slug"]).rename(
        columns={c: f"home_{c}" for c in BOX_STAT_COLS}
    )
    away_df = stats[stats["side"] == "away"].drop(columns=["side", "team_slug"]).rename(
        columns={c: f"away_{c}" for c in BOX_STAT_COLS}
    )
    merged = home_df.merge(away_df, on="game_id", how="inner")
    return merged[(merged["home_poss_est"] >= 65.0) & (merged["away_poss_est"] >= 65.0)]


def _build_team_box_from_player_box(
    pbox_df: pd.DataFrame,
    target_game_ids: Set[str],
    games_base: pd.DataFrame,
) -> pd.DataFrame:
    """Fallback team boxscore aggregation from player_box when team_box omits a game (e.g. 2021 Play-In)."""
    cols = ["game_id"] + [f"home_{c}" for c in BOX_STAT_COLS] + [f"away_{c}" for c in BOX_STAT_COLS]
    if not target_game_ids or pbox_df.empty:
        return pd.DataFrame(columns=cols)

    work = pbox_df.copy()
    work["game_id"] = _clean_id_series(work["game_id"])
    work = work[work["game_id"].isin(target_game_ids)].copy()
    if work.empty:
        return pd.DataFrame(columns=cols)

    work["team_slug"] = _resolve_team_series(work["team_abbreviation"], work.get("team_id"))
    gmap = games_base[["game_id", "home_team", "away_team"]].drop_duplicates("game_id")
    work = work.merge(gmap, on="game_id", how="inner")
    work["side"] = np.where(
        work["team_slug"] == work["home_team"],
        "home",
        np.where(work["team_slug"] == work["away_team"], "away", ""),
    )
    work = work[work["side"].isin({"home", "away"})]
    if work.empty:
        return pd.DataFrame(columns=cols)

    col_map = {
        "fgm": "field_goals_made",
        "fga": "field_goals_attempted",
        "fg3m": "three_point_field_goals_made",
        "fg3a": "three_point_field_goals_attempted",
        "ftm": "free_throws_made",
        "fta": "free_throws_attempted",
        "orb": "offensive_rebounds",
        "drb": "defensive_rebounds",
        "trb": "rebounds",
        "ast": "assists",
        "stl": "steals",
        "blk": "blocks",
        "tov": "turnovers",
        "pf": "fouls",
    }
    for short, raw in col_map.items():
        work[short] = pd.to_numeric(work.get(raw, 0.0), errors="coerce").fillna(0.0).astype("float32")

    agg = work.groupby(["game_id", "side"], as_index=False)[list(col_map.keys())].sum()
    agg["poss_est"] = (agg["fga"] - agg["orb"] + agg["tov"] + 0.44 * agg["fta"]).clip(lower=1.0).astype("float32")
    agg = agg[(agg["fga"] >= 30.0) & (agg["poss_est"] >= 65.0)]
    if agg.empty:
        return pd.DataFrame(columns=cols)

    home_df = agg[agg["side"] == "home"].drop(columns=["side"]).rename(
        columns={c: f"home_{c}" for c in BOX_STAT_COLS}
    )
    away_df = agg[agg["side"] == "away"].drop(columns=["side"]).rename(
        columns={c: f"away_{c}" for c in BOX_STAT_COLS}
    )
    return home_df.merge(away_df, on="game_id", how="inner")[cols]


def process_season_games(
    season: int,
    schedule_path: Path,
    team_box_path: Path,
    player_box_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Process one season's schedule + team_box into completed games & full schedule."""
    sched = pd.read_parquet(schedule_path)
    tbox = pd.read_parquet(team_box_path)

    work = sched.copy()
    work["game_id"] = _clean_id_series(work["game_id"])
    work["game_date_iso"] = _iso_date_series(work)
    raw_st = pd.to_numeric(work["season_type"], errors="coerce").fillna(-1).astype(int)
    work["is_playin"] = _detect_playin(work, raw_st)
    work["canonical_season_type"] = np.where(work["is_playin"], 3, raw_st)
    work["is_neutral"] = _detect_neutral(work, season)
    work["home_team"] = _resolve_team_series(work["home_abbreviation"], work.get("home_id"))
    work["away_team"] = _resolve_team_series(work["away_abbreviation"], work.get("away_id"))
    work["completed"] = work.get("status_type_completed", False).fillna(False).astype(bool)
    work["status_desc"] = (
        work.get("status_type_description", pd.Series("", index=work.index))
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Filter strictly to canonical 30 NBA teams and Regular Season / Playoffs (including Play-In)
    valid_nba = (
        work["game_id"].notna()
        & work["game_date_iso"].notna()
        & work["canonical_season_type"].isin({2, 3})
        & work["home_team"].notna()
        & work["away_team"].notna()
        & (work["home_team"] != work["away_team"])
    )
    work = work[valid_nba].copy()

    # Build regular-season schedule table (for 2027 simulator / upcoming slate)
    reg_sched = work[
        (work["canonical_season_type"] == 2)
        & (~work["status_desc"].isin({"postponed", "canceled", "cancelled"}))
    ].copy()
    reg_home_score = pd.to_numeric(reg_sched["home_score"], errors="coerce")
    reg_away_score = pd.to_numeric(reg_sched["away_score"], errors="coerce")
    reg_sched["home_score_clean"] = pd.Series(
        np.where(reg_sched["completed"], reg_home_score, np.nan), index=reg_sched.index
    ).astype("Int64")
    reg_sched["away_score_clean"] = pd.Series(
        np.where(reg_sched["completed"], reg_away_score, np.nan), index=reg_sched.index
    ).astype("Int64")

    schedule_out = pd.DataFrame(
        {
            "game_id": reg_sched["game_id"].astype(str),
            "game_date": reg_sched["game_date_iso"].astype(str),
            "home_team": reg_sched["home_team"].astype(str),
            "away_team": reg_sched["away_team"].astype(str),
            "completed": reg_sched["completed"].astype(bool),
            "home_score": reg_sched["home_score_clean"],
            "away_score": reg_sched["away_score_clean"],
            "is_neutral": reg_sched["is_neutral"].astype(bool),
        }
    ).drop_duplicates(subset=["game_id"], keep="last")
    schedule_out = schedule_out.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    # Completed games joined with team boxscores
    comp = work[work["completed"]].copy()
    comp["home_score"] = pd.to_numeric(comp["home_score"], errors="coerce")
    comp["away_score"] = pd.to_numeric(comp["away_score"], errors="coerce")
    comp = comp[
        comp["home_score"].notna()
        & comp["away_score"].notna()
        & (comp["home_score"] > 0)
        & (comp["away_score"] > 0)
        & (comp["home_score"] != comp["away_score"])
    ].copy()

    comp["home_score"] = comp["home_score"].astype("int32")
    comp["away_score"] = comp["away_score"].astype("int32")
    comp["home_win"] = (comp["home_score"] > comp["away_score"]).astype("int8")
    comp["margin_home"] = (comp["home_score"] - comp["away_score"]).astype("int32")
    comp["season"] = np.int32(season)

    games_base = pd.DataFrame(
        {
            "game_id": comp["game_id"].astype(str),
            "season": comp["season"],
            "game_date": comp["game_date_iso"].astype(str),
            "season_type": comp["canonical_season_type"].astype("int8"),
            "is_playin": comp["is_playin"].astype(bool),
            "is_neutral": comp["is_neutral"].astype(bool),
            "home_team": comp["home_team"].astype(str),
            "away_team": comp["away_team"].astype(str),
            "home_score": comp["home_score"],
            "away_score": comp["away_score"],
            "home_win": comp["home_win"],
            "margin_home": comp["margin_home"],
        }
    ).drop_duplicates(subset=["game_id"], keep="last")

    tbox_wide = _build_team_box_wide(tbox)
    missing_ids = set(games_base["game_id"]) - set(tbox_wide["game_id"])
    if missing_ids and player_box_path is not None and player_box_path.exists():
        pbox_raw = pd.read_parquet(player_box_path)
        fallback_wide = _build_team_box_from_player_box(pbox_raw, missing_ids, games_base)
        if not fallback_wide.empty:
            tbox_wide = pd.concat([tbox_wide, fallback_wide], ignore_index=True).drop_duplicates(
                subset=["game_id"], keep="first"
            )
            logger.info(
                "Season %d: recovered %d games via player_box fallback",
                season,
                len(fallback_wide),
            )

    games_merged = games_base.merge(tbox_wide, on="game_id", how="inner")
    dropped = len(games_base) - len(games_merged)
    if dropped > 0:
        logger.warning("Season %d: dropped %d completed games missing team boxscore", season, dropped)

    games_merged = games_merged[CANONICAL_GAME_COLUMNS].sort_values(
        ["season", "game_date", "game_id"]
    ).reset_index(drop=True)
    return games_merged, schedule_out


def process_season_player_box(
    season: int,
    player_box_path: Path,
    valid_games_df: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize one season's player boxscores and join strictly to valid games."""
    pbox = pd.read_parquet(player_box_path)
    if pbox.empty or valid_games_df.empty:
        return pd.DataFrame(columns=CANONICAL_PLAYER_COLUMNS)

    work = pbox.copy()
    work["game_id"] = _clean_id_series(work["game_id"])
    work["player_id"] = _clean_id_series(work["athlete_id"])
    work["team_id_slug"] = _resolve_team_series(work["team_abbreviation"], work.get("team_id"))
    work["opp_id_slug"] = _resolve_team_series(work["opponent_team_abbreviation"], work.get("opponent_team_id"))

    game_meta = valid_games_df[["game_id", "season", "game_date", "season_type", "is_playin"]].drop_duplicates(
        subset=["game_id"]
    )
    work = work.merge(game_meta, on="game_id", how="inner", suffixes=("_raw", ""))
    work = work[
        work["player_id"].notna()
        & work["team_id_slug"].notna()
        & work["opp_id_slug"].notna()
        & (work["team_id_slug"] != work["opp_id_slug"])
    ].copy()

    def _f32(col: str) -> pd.Series:
        if col not in work.columns:
            return pd.Series(0.0, index=work.index, dtype="float32")
        return pd.to_numeric(work[col], errors="coerce").fillna(0.0).astype("float32")

    dnp = work.get("did_not_play", pd.Series(False, index=work.index)).fillna(False).astype(bool)
    minutes = _f32("minutes")
    # Treat explicit 0-minute non-playing entries cleanly
    starter = work.get("starter", pd.Series(False, index=work.index)).fillna(False).astype(bool)
    pos = (
        work.get("athlete_position_abbreviation", pd.Series("", index=work.index))
        .fillna("")
        .astype(str)
        .str.strip()
    )
    name = (
        work.get("athlete_display_name", pd.Series("", index=work.index))
        .fillna("")
        .astype(str)
        .str.strip()
    )

    out = pd.DataFrame(
        {
            "game_id": work["game_id"].astype(str),
            "season": work["season"].astype("int32"),
            "game_date": work["game_date"].astype(str),
            "season_type": work["season_type"].astype("int8"),
            "is_playin": work["is_playin"].astype(bool),
            "team_id": work["team_id_slug"].astype(str),
            "opp_id": work["opp_id_slug"].astype(str),
            "player_id": work["player_id"].astype(str),
            "player_name": name,
            "position": pos,
            "starter": starter,
            "minutes": minutes,
            "pts": _f32("points"),
            "reb": _f32("rebounds"),
            "orb": _f32("offensive_rebounds"),
            "drb": _f32("defensive_rebounds"),
            "ast": _f32("assists"),
            "stl": _f32("steals"),
            "blk": _f32("blocks"),
            "tov": _f32("turnovers"),
            "pf": _f32("fouls"),
            "fgm": _f32("field_goals_made"),
            "fga": _f32("field_goals_attempted"),
            "fg3m": _f32("three_point_field_goals_made"),
            "fg3a": _f32("three_point_field_goals_attempted"),
            "ftm": _f32("free_throws_made"),
            "fta": _f32("free_throws_attempted"),
            "plus_minus": _parse_plus_minus(work["plus_minus"]) if "plus_minus" in work.columns else pd.Series(0.0, index=work.index, dtype="float32"),
            "did_not_play": dnp,
        }
    )

    out = (
        out.sort_values(["season", "game_date", "game_id", "team_id", "player_id", "minutes"])
        .drop_duplicates(subset=["game_id", "team_id", "player_id"], keep="last")
        .reset_index(drop=True)
    )
    return out[CANONICAL_PLAYER_COLUMNS]


def _write_parquet_atomic(df: pd.DataFrame, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False, engine="pyarrow")
    tmp_path.replace(dest)


def run_backfill(
    seasons: Sequence[int] = DEFAULT_SEASONS,
    *,
    include_pbp: bool = False,
    pbp_seasons: Iterable[int] = DEFAULT_PBP_SEASONS,
    raw_dir: Path = RAW_DATA_DIR,
    force: bool = False,
    refresh_seasons: Optional[Set[int]] = None,
    max_workers: int = 4,
) -> Dict[str, object]:
    """Download SDV seasons and build all canonical Parquet outputs."""
    export_team_map()
    paths = download_sdv_seasons(
        seasons,
        include_pbp=include_pbp,
        pbp_seasons=pbp_seasons,
        raw_dir=raw_dir,
        force=force,
        refresh_seasons=refresh_seasons,
        max_workers=max_workers,
    )

    all_games: List[pd.DataFrame] = []
    all_pbox: List[pd.DataFrame] = []
    schedule_2027: Optional[pd.DataFrame] = None

    for season in sorted({int(s) for s in seasons}):
        games_df, sched_df = process_season_games(
            season,
            paths["schedule"][season],
            paths["team_box"][season],
            player_box_path=paths["player_box"][season],
        )
        pbox_df = process_season_player_box(
            season,
            paths["player_box"][season],
            games_df,
        )
        all_games.append(games_df)
        all_pbox.append(pbox_df)
        if season == 2027:
            schedule_2027 = sched_df
        logger.info(
            "Season %d: games=%d (reg=%d, po=%d, playin=%d), player_rows=%d",
            season,
            len(games_df),
            int((games_df["season_type"] == 2).sum()),
            int((games_df["season_type"] == 3).sum()),
            int(games_df["is_playin"].sum()),
            len(pbox_df),
        )

    canonical_games = (
        pd.concat(all_games, ignore_index=True)
        .drop_duplicates(subset=["game_id"], keep="last")
        .sort_values(["season", "game_date", "game_id"])
        .reset_index(drop=True)
    )
    canonical_pbox = (
        pd.concat(all_pbox, ignore_index=True)
        .drop_duplicates(subset=["game_id", "team_id", "player_id"], keep="last")
        .sort_values(["season", "game_date", "game_id", "team_id", "player_id"])
        .reset_index(drop=True)
    )

    games_path = raw_dir / "canonical_games.parquet"
    pbox_path = raw_dir / "canonical_player_box.parquet"
    _write_parquet_atomic(canonical_games, games_path)
    _write_parquet_atomic(canonical_pbox, pbox_path)

    sched_2027_path = raw_dir / "canonical_schedule_2027.parquet"
    if schedule_2027 is not None:
        _write_parquet_atomic(schedule_2027, sched_2027_path)

    summary = {
        "seasons": sorted({int(s) for s in seasons}),
        "games_total": int(len(canonical_games)),
        "regseason_games": int((canonical_games["season_type"] == 2).sum()),
        "playoff_games": int((canonical_games["season_type"] == 3).sum()),
        "playin_games": int(canonical_games["is_playin"].sum()),
        "games_2027_completed": int((canonical_games["season"] == 2027).sum()),
        "player_box_rows": int(len(canonical_pbox)),
        "schedule_2027_total": int(len(schedule_2027)) if schedule_2027 is not None else 0,
        "schedule_2027_completed": int(schedule_2027["completed"].sum()) if schedule_2027 is not None else 0,
        "schedule_2027_remaining": int((~schedule_2027["completed"]).sum()) if schedule_2027 is not None else 0,
        "pbp_seasons": sorted(paths["pbp"].keys()),
        "paths": {
            "canonical_games": str(games_path),
            "canonical_player_box": str(pbox_path),
            "canonical_schedule_2027": str(sched_2027_path) if schedule_2027 is not None else None,
        },
    }
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill SportsDataverse NBA history into canonical Parquet files.")
    parser.add_argument("--seasons", default="2018-2027", help="Season range or comma list (default: 2018-2027)")
    parser.add_argument("--include-pbp", action="store_true", help="Also download 2022-2026 play-by-play Parquet files")
    parser.add_argument("--pbp-seasons", default="2022-2026", help="Play-by-play seasons when --include-pbp is set")
    parser.add_argument("--force", action="store_true", help="Re-download all cached Parquet files")
    parser.add_argument("--refresh-current", action="store_true", help="Force re-download of 2027 active season")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent download threads (default: 4)")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR, help="Raw data directory")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    seasons = parse_seasons_arg(args.seasons)
    pbp_seasons = parse_seasons_arg(args.pbp_seasons)
    refresh_set = {2027} if args.refresh_current else set()

    summary = run_backfill(
        seasons=seasons,
        include_pbp=args.include_pbp,
        pbp_seasons=pbp_seasons,
        raw_dir=args.raw_dir,
        force=args.force,
        refresh_seasons=refresh_set,
        max_workers=args.workers,
    )
    print(
        f"Backfill complete: {summary['games_total']} games "
        f"(reg={summary['regseason_games']}, playoffs={summary['playoff_games']}, playin={summary['playin_games']}), "
        f"{summary['player_box_rows']} player_box rows, "
        f"2027 sched={summary['schedule_2027_total']} ({summary['schedule_2027_completed']} done, {summary['schedule_2027_remaining']} rem), "
        f"PBP seasons={summary['pbp_seasons']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
