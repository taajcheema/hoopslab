"""Unit & data-integrity tests for HoopsLab NBA data ingestion, backfill, and live snapshots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import PlayerImpactRow, SteamSignal
from pipelines.backfill_nba_history import (
    CANONICAL_GAME_COLUMNS,
    CANONICAL_PLAYER_COLUMNS,
    CANONICAL_SCHEDULE_COLUMNS,
    parse_seasons_arg,
)
from pipelines.shared.espn_nba import VALID_INJURY_STATUSES, normalize_espn_injury_status
from pipelines.shared.kalshi_nba import (
    classify_steam_severity,
    enrich_games_with_steam,
    parse_kalshi_event_ticker,
)
from pipelines.shared.team_map import (
    TEAM_MAP_PATH,
    all_team_slugs,
    espn_id_to_slug,
    is_nba_team,
    kalshi_code_to_slug,
    load_team_map,
    resolve_team_slug,
)

RAW_DIR = REPO_ROOT / "data" / "raw"
SNAP_2027_DIR = REPO_ROOT / "data" / "snapshots" / "2027"
LOCAL_STATS_PATH = REPO_ROOT / "data" / "local_team_stats.json"


# ---------------------------------------------------------------------------
# 1. Canonical 30-team mapper unit tests
# ---------------------------------------------------------------------------


def test_team_map_has_all_30_canonical_teams():
    tmap = load_team_map()
    slugs = all_team_slugs()
    assert len(tmap) == 30
    assert len(slugs) == 30
    assert slugs[0] == "atl" and slugs[-1] == "was"
    assert TEAM_MAP_PATH.is_file()

    exported = json.loads(TEAM_MAP_PATH.read_text(encoding="utf-8"))
    assert exported["team_count"] == 30
    assert set(exported["teams"].keys()) == set(slugs)


@pytest.mark.parametrize(
    "raw_value,expected",
    [
        ("GS", "gsw"),
        ("GSW", "gsw"),
        ("Golden State Warriors", "gsw"),
        (9, "gsw"),
        ("NY", "nyk"),
        ("NYK", "nyk"),
        ("New York Knicks", "nyk"),
        ("18", "nyk"),
        ("NO", "nop"),
        ("NOP", "nop"),
        ("New Orleans Pelicans", "nop"),
        (3, "nop"),
        ("SA", "sas"),
        ("SAS", "sas"),
        ("San Antonio Spurs", "sas"),
        ("UTAH", "uta"),
        ("UTA", "uta"),
        ("Utah Jazz", "uta"),
        ("WSH", "was"),
        ("WAS", "was"),
        ("Washington Wizards", "was"),
        ("BRK", "bkn"),
        ("CHO", "cha"),
        ("PHO", "phx"),
        ("LA Clippers", "lac"),
        ("Los Angeles Lakers", "lal"),
    ],
)
def test_team_map_aliases_and_espn_abbreviations(raw_value, expected):
    assert resolve_team_slug(raw_value) == expected
    assert is_nba_team(raw_value) is True


def test_team_map_rejects_non_nba_and_allstar_teams():
    for non_nba in ("GIA", "LEB", "STARS", "STRIPES", "WORLD", "USA", "EAST", "WEST", "DUR", "999", ""):
        assert resolve_team_slug(non_nba) is None
        assert is_nba_team(non_nba) is False


def test_espn_id_and_kalshi_code_roundtrip():
    tmap = load_team_map()
    for slug, info in tmap.items():
        assert espn_id_to_slug(info["espn_id"]) == slug
        assert kalshi_code_to_slug(info["kalshi_code"]) == slug


# ---------------------------------------------------------------------------
# 2. Pure unit tests (parsers, injury normalization, steam alarms)
# ---------------------------------------------------------------------------


def test_parse_seasons_arg():
    assert parse_seasons_arg("2018-2020") == [2018, 2019, 2020]
    assert parse_seasons_arg("2022,2024-2026") == [2022, 2024, 2025, 2026]
    assert parse_seasons_arg("2027") == [2027]


def test_normalize_espn_injury_status():
    assert normalize_espn_injury_status("Out") == "Out"
    assert normalize_espn_injury_status("Suspension") == "Out"
    assert normalize_espn_injury_status("Day-To-Day", "Player is listed as doubtful for Friday.") == "Doubtful"
    assert normalize_espn_injury_status("Day-To-Day", "Expected to be probable for tonight.") == "Probable"
    assert normalize_espn_injury_status("Day-To-Day", "Ruled out for Tuesday's game.") == "Out"
    assert normalize_espn_injury_status("Day-To-Day", "Cleared to play against Boston.") == "Active"
    assert normalize_espn_injury_status("Day-To-Day", "Questionable with ankle soreness.") == "Questionable"
    assert normalize_espn_injury_status("") == "Active"


def test_parse_kalshi_event_ticker():
    assert parse_kalshi_event_ticker("KXNBAGAME-26DEC23INDPHX") == ("2026-12-23", "ind", "phx")
    assert parse_kalshi_event_ticker("KXNBAGAME-26DEC23OKCNOP") == ("2026-12-23", "okc", "nop")
    assert parse_kalshi_event_ticker("KXNBAGAME-26DEC23GSWLAC") == ("2026-12-23", "gsw", "lac")
    assert parse_kalshi_event_ticker("KXNBAGAME-26DEC23NYKUTA") == ("2026-12-23", "nyk", "uta")
    assert parse_kalshi_event_ticker("KXNBAGAME-26DEC23SASWAS") == ("2026-12-23", "sas", "was")
    assert parse_kalshi_event_ticker("INVALID-TICKER") is None


def test_steam_alarm_classification_and_enrichment():
    assert classify_steam_severity(0.0) == ("none", False)
    assert classify_steam_severity(3.9) == ("none", False)
    assert classify_steam_severity(4.5) == ("watch", False)
    assert classify_steam_severity(6.0) == ("high", True)
    assert classify_steam_severity(-7.5) == ("high", True)
    assert classify_steam_severity(10.0) == ("critical", True)
    assert classify_steam_severity(-12.3) == ("critical", True)

    games = [
        {
            "event_ticker": "KXNBAGAME-26DEC23BOSNYK",
            "ticker": "KXNBAGAME-26DEC23BOSNYK-NYK",
            "game_date": "2026-12-23",
            "home_team": "nyk",
            "away_team": "bos",
            "market_home_prob": 0.62,
            "updated_at": "2026-12-20T01:00:00Z",
        },
        {
            "event_ticker": "KXNBAGAME-26DEC23LALDEN",
            "ticker": "KXNBAGAME-26DEC23LALDEN-DEN",
            "game_date": "2026-12-23",
            "home_team": "den",
            "away_team": "lal",
            "market_home_prob": 0.48,
            "updated_at": "2026-12-20T01:00:00Z",
        },
    ]
    history = [
        {"event_ticker": "KXNBAGAME-26DEC23BOSNYK", "market_home_prob": 0.55},
        {"event_ticker": "KXNBAGAME-26DEC23BOSNYK", "market_home_prob": 0.62},
        {"event_ticker": "KXNBAGAME-26DEC23LALDEN", "market_home_prob": 0.60},
        {"event_ticker": "KXNBAGAME-26DEC23LALDEN", "market_home_prob": 0.48},
    ]
    enriched = enrich_games_with_steam(games, history)
    assert enriched[0]["severity"] == "high"
    assert enriched[0]["has_alert"] is True
    assert enriched[0]["delta_pp"] == pytest.approx(7.0, abs=0.01)
    assert enriched[1]["severity"] == "critical"
    assert enriched[1]["has_alert"] is True
    assert enriched[1]["delta_pp"] == pytest.approx(-12.0, abs=0.01)

    for g in enriched:
        sig = SteamSignal.model_validate(g["steam"])
        assert sig.has_alert is True


# ---------------------------------------------------------------------------
# 3. Canonical historical Parquet data-integrity tests
# ---------------------------------------------------------------------------


def test_canonical_games_parquet_integrity():
    path = RAW_DIR / "canonical_games.parquet"
    assert path.is_file(), f"Missing {path}"
    df = pd.read_parquet(path)

    assert list(df.columns) == CANONICAL_GAME_COLUMNS
    assert len(df) >= 11_000
    assert df["game_id"].is_unique
    assert df.isna().sum().sum() == 0

    valid_slugs = set(all_team_slugs())
    assert set(df["home_team"].unique()).issubset(valid_slugs)
    assert set(df["away_team"].unique()).issubset(valid_slugs)
    assert len(set(df["home_team"].unique())) == 30
    assert len(set(df["away_team"].unique())) == 30
    assert (df["home_team"] != df["away_team"]).all()

    # Must contain both Regular Season (2) and Playoffs (3) across 2018-2026 + 2027 YTD
    assert set(df["season_type"].unique()) == {2, 3}
    for yr in range(2018, 2027):
        sub = df[df["season"] == yr]
        assert (sub["season_type"] == 2).sum() >= 1000, f"Season {yr} missing regseason games"
        assert (sub["season_type"] == 3).sum() >= 80, f"Season {yr} missing playoff games"
    assert (df["season"] == 2027).sum() >= 300, "Missing 2026-27 YTD completed games"
    assert int(df["is_playin"].sum()) >= 30, "Play-In games should be tagged with is_playin=True"

    # 2020 Orlando Bubble neutrality check
    bubble = df[(df["season"] == 2020) & (df["game_date"] >= "2020-07-30")]
    assert len(bubble) >= 150
    assert bubble["is_neutral"].all()

    # Score, outcome, and possession sanity
    assert (df["home_score"] > 0).all() and (df["away_score"] > 0).all()
    assert (df["home_score"] != df["away_score"]).all()
    assert (df["margin_home"] == (df["home_score"] - df["away_score"])).all()
    assert (df["home_win"] == (df["home_score"] > df["away_score"]).astype("int8")).all()
    assert df["home_poss_est"].between(65.0, 160.0).all()
    assert df["away_poss_est"].between(65.0, 160.0).all()


def test_canonical_player_box_joins_cleanly_to_games():
    games = pd.read_parquet(RAW_DIR / "canonical_games.parquet")
    pbox_path = RAW_DIR / "canonical_player_box.parquet"
    assert pbox_path.is_file(), f"Missing {pbox_path}"
    pbox = pd.read_parquet(pbox_path)

    assert list(pbox.columns) == CANONICAL_PLAYER_COLUMNS
    assert len(pbox) >= 280_000
    assert pbox.isna().sum().sum() == 0
    assert not pbox.duplicated(subset=["game_id", "team_id", "player_id"]).any()

    valid_slugs = set(all_team_slugs())
    assert set(pbox["team_id"].unique()).issubset(valid_slugs)
    assert set(pbox["opp_id"].unique()).issubset(valid_slugs)
    assert (pbox["team_id"] != pbox["opp_id"]).all()

    # Every player box row must correspond to a canonical completed game
    game_ids = set(games["game_id"])
    pbox_game_ids = set(pbox["game_id"])
    assert pbox_game_ids.issubset(game_ids)
    coverage = len(pbox_game_ids) / len(game_ids)
    assert coverage >= 0.995, f"Expected >=99.5% game coverage in player_box, got {coverage:.4%}"


def test_canonical_schedule_2027_and_pbp_files():
    sched_path = RAW_DIR / "canonical_schedule_2027.parquet"
    assert sched_path.is_file(), f"Missing {sched_path}"
    sched = pd.read_parquet(sched_path)

    assert list(sched.columns) == CANONICAL_SCHEDULE_COLUMNS
    assert len(sched) >= 1200
    assert sched["game_id"].is_unique

    valid_slugs = set(all_team_slugs())
    assert set(sched["home_team"].unique()) == valid_slugs
    assert set(sched["away_team"].unique()) == valid_slugs

    done = sched[sched["completed"]]
    rem = sched[~sched["completed"]]
    assert len(done) >= 300
    assert len(rem) >= 100
    assert done["home_score"].notna().all() and done["away_score"].notna().all()
    assert rem["home_score"].isna().all() and rem["away_score"].isna().all()

    # Verify 2022..2026 Play-by-Play Parquet files exist on disk
    for yr in range(2022, 2027):
        pbp_path = RAW_DIR / str(yr) / f"play_by_play_{yr}.parquet"
        assert pbp_path.is_file(), f"Missing PBP file {pbp_path}"
        assert pbp_path.stat().st_size > 1_000_000


# ---------------------------------------------------------------------------
# 4. Live 2026-27 snapshot & local_team_stats schema validation tests
# ---------------------------------------------------------------------------


def test_live_injuries_and_standings_snapshots():
    inj_path = SNAP_2027_DIR / "latest_injuries.json"
    st_path = SNAP_2027_DIR / "latest_standings.json"
    assert inj_path.is_file() and st_path.is_file()

    valid_slugs = set(all_team_slugs())

    inj = json.loads(inj_path.read_text(encoding="utf-8"))
    assert inj["season"] == 2027
    assert set(inj["teams"].keys()) == valid_slugs
    for slug, entries in inj["teams"].items():
        assert isinstance(entries, list)
        for item in entries:
            assert item["team_id"] == slug
            assert item["injury_status"] in VALID_INJURY_STATUSES
            assert item["name"]

    st = json.loads(st_path.read_text(encoding="utf-8"))
    assert st["season"] == 2027
    assert set(st["teams"].keys()) == valid_slugs
    east_ranks = sorted(t["conf_rank"] for t in st["teams"].values() if t["conf"] == "East")
    west_ranks = sorted(t["conf_rank"] for t in st["teams"].values() if t["conf"] == "West")
    assert east_ranks == list(range(1, 16))
    assert west_ranks == list(range(1, 16))
    for row in st["teams"].values():
        assert row["wins"] + row["losses"] > 0


def test_live_kalshi_snapshots_and_history():
    games_path = SNAP_2027_DIR / "latest_kalshi_games.json"
    futures_path = SNAP_2027_DIR / "latest_kalshi_futures.json"
    hist_path = SNAP_2027_DIR / "line_steam_history.jsonl"
    assert games_path.is_file() and futures_path.is_file() and hist_path.is_file()

    valid_slugs = set(all_team_slugs())

    kg = json.loads(games_path.read_text(encoding="utf-8"))
    assert kg["series_ticker"] == "KXNBAGAME"
    assert kg["games_count"] == len(kg["games"])
    assert kg["games_count"] > 0
    for g in kg["games"]:
        assert g["home_team"] in valid_slugs
        assert g["away_team"] in valid_slugs
        assert 0.0 < g["market_home_prob"] < 1.0
        sig = SteamSignal.model_validate(g["steam"])
        assert sig.ticker == g["ticker"]

    kf = json.loads(futures_path.read_text(encoding="utf-8"))
    assert kf["series_ticker"] == "KXNBA"
    assert kf["market_count"] == 30
    assert set(kf["teams"].keys()) == valid_slugs
    norm_sum = sum(m["normalized_champ_pct"] for m in kf["markets"])
    assert 99.0 <= norm_sum <= 101.0

    hist_lines = [ln for ln in hist_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(hist_lines) >= kg["games_count"]
    sample = json.loads(hist_lines[0])
    assert sample["home_team"] in valid_slugs and sample["away_team"] in valid_slugs


def test_local_team_stats_schema_and_rosters():
    assert LOCAL_STATS_PATH.is_file()
    stats = json.loads(LOCAL_STATS_PATH.read_text(encoding="utf-8"))
    assert stats["season"] == 2027
    assert stats["team_count"] == 30
    assert set(stats["teams"].keys()) == set(all_team_slugs())

    for slug, row in stats["teams"].items():
        assert row["team_id"] == slug
        assert 90.0 <= row["adj_ortg"] <= 135.0
        assert 90.0 <= row["adj_drtg"] <= 135.0
        assert 85.0 <= row["pace"] <= 115.0
        assert len(row["roster"]) >= 8
        assert len(row["upcoming_schedule"]) >= 5
        for p in row["roster"]:
            validated = PlayerImpactRow.model_validate(p)
            assert validated.team_id == slug
