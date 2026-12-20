"""Comprehensive tests for HoopsLab Track 5: Live Injuries, Starters, Pre-Tip Freeze & Grading."""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import PredictionRequest
from api.shared.inference_service import InferenceService
from api.shared.slate_helpers import (
    compute_dynamic_rest_days,
    extract_game_injury_overrides,
    nba_game_date_et,
)
from api.shared.storage import LocalStorageService
from pipelines.grade_pretip import grade_single_game, run_grade_pretip, summarize_grades
from pipelines.shared.espn_live_enrichment import (
    fetch_slate_enrichment,
    parse_broadcasts,
    parse_event_summary,
    parse_officials,
    parse_pickcenter_odds,
    resolve_effective_game_injuries,
)
from pipelines.shared.kalshi_nba import apply_pretip_guard
from pipelines.shared.pretip_freeze import freeze_pretip_slate


def _build_isolated_workspace(tmp_path: Path) -> LocalStorageService:
    """Create a self-contained HoopsLab workspace with arenas geo + v6/decision artifacts."""
    data_dir = tmp_path / "data"
    models_dir = data_dir / "models"
    snap_dir = data_dir / "snapshots" / "2027"
    models_dir.mkdir(parents=True)
    snap_dir.mkdir(parents=True)

    src_data = REPO_ROOT / "data"
    (data_dir / "nba_arenas_geo.json").write_text(
        (src_data / "nba_arenas_geo.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    for fname in ("manifest.json", "regseason_v6.json", "regseason_v6_market.json", "decision_tree_80.json"):
        src_m = src_data / "models" / fname
        if src_m.is_file():
            (models_dir / fname).write_text(src_m.read_text(encoding="utf-8"), encoding="utf-8")
    return LocalStorageService(root=tmp_path, season=2027)


def _sample_espn_summary(
    *,
    state: str = "pre",
    spread_close: str = "-3.5",
    spread_open: str = "-2.0",
    home_ml_close: str = "-165",
    away_ml_close: str = "+140",
    home_ml_open: str = "-135",
    away_ml_open: str = "+115",
    broadcasts: list | None = None,
    officials: list | None = None,
    include_bitadze_starter: bool = False,
) -> Dict[str, Any]:
    bcs = broadcasts if broadcasts is not None else [
        {"market": {"type": "National"}, "media": {"shortName": "ESPN"}, "isNational": True},
        {"market": {"type": "Away"}, "media": {"shortName": "NBA League Pass"}, "isNational": False},
    ]
    offs = officials if officials is not None else [
        {"fullName": "Mark Lindsay", "displayName": "Mark Lindsay", "order": 2},
        {"fullName": "Zach Zarba", "displayName": "Zach Zarba", "order": 1},
        {"fullName": "Natalie Sago", "displayName": "Natalie Sago", "order": 3},
    ]
    orl_athletes = []
    if include_bitadze_starter:
        orl_athletes.append(
            {
                "starter": True,
                "active": True,
                "didNotPlay": False,
                "athlete": {"id": "4395725", "displayName": "Goga Bitadze", "position": {"abbreviation": "C"}},
                "stats": ["23", "4", "7", "2", "5", "2", "0", "1", "0", "2", "2-2", "0-0", "0-0", "+4"],
            }
        )
    return {
        "header": {"competitions": [{
            "date": "2026-12-21T00:00Z", "neutralSite": False,
            "status": {"period": 0 if state == "pre" else 4, "displayClock": "0:00", "type": {"state": state, "completed": state == "post", "shortDetail": "7:00 PM EST"}},
            "competitors": [
                {"homeAway": "home", "score": "0", "team": {"id": "1", "abbreviation": "ATL"}},
                {"homeAway": "away", "score": "0", "team": {"id": "19", "abbreviation": "ORL"}},
            ],
            "broadcasts": bcs,
        }]},
        "gameInfo": {"officials": offs},
        "pickcenter": [{
            "provider": {"id": "100", "name": "DraftKings"}, "details": f"ATL {spread_close}",
            "spread": float(spread_close), "overUnder": 223.5, "overOdds": -115, "underOdds": -105,
            "homeTeamOdds": {"moneyLine": int(home_ml_close)}, "awayTeamOdds": {"moneyLine": int(away_ml_close)},
            "pointSpread": {"home": {"open": {"line": spread_open}, "close": {"line": spread_close}}},
            "moneyline": {
                "home": {"open": {"odds": home_ml_open}, "close": {"odds": home_ml_close}},
                "away": {"open": {"odds": away_ml_open}, "close": {"odds": away_ml_close}},
            },
            "total": {"over": {"open": {"line": "o225.0"}, "close": {"line": "o223.5"}}},
        }],
        "boxscore": {"players": [{
            "team": {"id": "19", "abbreviation": "ORL"},
            "statistics": [{
                "keys": [
                    "minutes", "points", "rebounds", "offensiveRebounds", "defensiveRebounds", "assists", "steals",
                    "blocks", "turnovers", "fouls", "fieldGoalsMade-fieldGoalsAttempted",
                    "threePointFieldGoalsMade-threePointFieldGoalsAttempted", "freeThrowsMade-freeThrowsAttempted", "plusMinus",
                ],
                "athletes": orl_athletes,
            }],
        }]},
        "injuries": [{
            "team": {"id": "19", "abbreviation": "ORL"},
            "injuries": [
                {"athlete": {"id": "4395725", "displayName": "Goga Bitadze", "position": {"abbreviation": "C"}}, "status": "Out", "shortComment": "Stale report listing Bitadze Out."},
                {"athlete": {"id": "4566434", "displayName": "Franz Wagner", "position": {"abbreviation": "F"}}, "status": "Out", "shortComment": "Oblique strain."},
            ],
        }],
    }


# ---------------------------------------------------------------------------
# 1. Dynamic Rest & Back-to-Back Calculation + NBA Eastern Dates
# ---------------------------------------------------------------------------


def test_dynamic_rest_and_b2b_and_eastern_dates() -> None:
    # UTC midnight 2026-12-21T00:00Z is 7:00 PM ET on 2026-12-20
    assert nba_game_date_et("2026-12-21T00:00Z") == "2026-12-20"
    assert nba_game_date_et("2026-12-21T03:00Z") == "2026-12-20"
    assert nba_game_date_et("2026-12-20T00:00Z") == "2026-12-19"
    assert nba_game_date_et("2026-12-20") == "2026-12-20"

    # B2B: played yesterday (2026-12-19) -> rest=0, b2b=True
    assert compute_dynamic_rest_days({"last_game_date": "2026-12-19"}, "2026-12-20") == (0, True)
    # 1 day rest: played Dec 18 -> rest=1, b2b=False (even if stale is_b2b_live was True!)
    assert compute_dynamic_rest_days(
        {"last_game_date": "2026-12-18", "is_b2b_live": True, "rest_days_live": 0},
        "2026-12-20",
    ) == (1, False)
    # 2 days rest: played Dec 17 -> rest=2, b2b=False
    assert compute_dynamic_rest_days({"last_game_date": "2026-12-17"}, "2026-12-20") == (2, False)
    # Clamped upper bound at 7
    assert compute_dynamic_rest_days({"last_game_date": "2026-12-01"}, "2026-12-20") == (7, False)
    # Un-ingested yesterday game in upcoming_schedule catches Dec 19 ATL B2B before SDV updates!
    atl_prof = {
        "last_game_date": "2026-12-17",
        "upcoming_schedule": [{"game_date": "2026-12-19"}, {"game_date": "2026-12-20"}],
    }
    assert compute_dynamic_rest_days(atl_prof, "2026-12-20") == (0, True)
    # Historical date query uses strictly earlier date in recent_game_dates
    hist_prof = {"last_game_date": "2026-12-19", "recent_game_dates": ["2026-12-15", "2026-12-17", "2026-12-19"]}
    assert compute_dynamic_rest_days(hist_prof, "2026-12-19") == (1, False)


# ---------------------------------------------------------------------------
# 2. DraftKings Open->Close, National TV & Officials Parsing
# ---------------------------------------------------------------------------


def test_dk_open_close_national_tv_and_officials_parsing() -> None:
    raw = _sample_espn_summary(state="pre", spread_open="-2.0", spread_close="-3.5")
    parsed = parse_event_summary("401999001", raw)

    # NBA Eastern game date
    assert parsed["game_date"] == "2026-12-20"

    # DraftKings open -> close parsing (HoopsLab margin sign: + = home favored)
    odds = parsed["odds"]
    assert odds["available"] is True
    assert odds["provider"] == "DraftKings"
    assert odds["open_spread_espn_home_line"] == -2.0
    assert odds["spread_espn_home_line"] == -3.5
    assert odds["open_home_team_spread"] == 2.0
    assert odds["home_team_spread"] == 3.5
    assert odds["open_over_under"] == 225.0
    assert odds["over_under"] == 223.5
    assert odds["open_home_moneyline"] == -135 and odds["home_moneyline"] == -165
    assert abs((odds["implied_home_prob"] + odds["implied_away_prob"]) - 1.0) <= 1e-6
    assert odds["implied_home_prob"] > odds["open_implied_home_prob"]
    assert odds["vig_pct"] > 0.0

    # Officials sorted by `order`
    assert parsed["officials"] == ["Zach Zarba", "Mark Lindsay", "Natalie Sago"]
    assert parse_officials({"gameInfo": {}}) == []

    # National TV detection: ESPN/ABC/TNT/NBA TV/NBC/Peacock/Prime Video -> True
    assert parsed["is_national_tv"] is True
    assert "ESPN" in parsed["national_broadcasts"]

    for net in ("ESPN", "ABC", "TNT", "NBA TV", "NBC", "Peacock", "Prime Video"):
        b = parse_broadcasts({"header": {"competitions": [{"broadcasts": [{"media": {"shortName": net}}]}]}})
        assert b["is_national_tv"] is True, f"Expected national TV for {net}"

    # Regional networks including "NBC Sports Boston" and "NBA League Pass" -> False!
    for reg in ("NBA League Pass", "NBC Sports Boston", "NBC Sports Bay Area", "Spectrum Sports Net", "YES"):
        b = parse_broadcasts(
            {"header": {"competitions": [{"broadcasts": [{"media": {"shortName": reg}, "isNational": False}]}]}}
        )
        assert b["is_national_tv"] is False, f"Regional network {reg} must not be National TV"

    # PK / EVEN edge case
    pk_odds = parse_pickcenter_odds(
        {
            "pickcenter": [
                {
                    "provider": {"id": "100", "name": "DraftKings"},
                    "pointSpread": {"home": {"open": {"line": "PK"}, "close": {"line": "PK"}}},
                    "moneyline": {"home": {"close": {"odds": "EVEN"}}, "away": {"close": {"odds": "-120"}}},
                }
            ]
        }
    )
    assert pk_odds["open_home_team_spread"] == 0.0
    assert pk_odds["home_team_spread"] == 0.0


# ---------------------------------------------------------------------------
# 3. Starter-Overrides-Out Logic (Goga Bitadze Discrepancy) & Inference Parity
# ---------------------------------------------------------------------------


def test_starter_overrides_stale_out_and_updates_inference(tmp_path: Path) -> None:
    raw = _sample_espn_summary(state="in", include_bitadze_starter=True)
    parsed = parse_event_summary("401910146", raw)

    league_inj = [
        {"player_id": "4395725", "name": "Goga Bitadze", "injury_status": "Out", "injury_note": "Stale Out"},
        {"player_id": "4566434", "name": "Franz Wagner", "injury_status": "Out", "injury_note": "Oblique"},
    ]
    resolved = resolve_effective_game_injuries("orl", league_injuries=league_inj, enrichment_game=parsed)

    assert "Goga Bitadze" not in resolved["out_players"]
    assert "Franz Wagner" in resolved["out_players"]
    assert any(
        ov["name"] == "Goga Bitadze" and ov["previous_status"] == "Out" and ov["reason"] == "confirmed_starter"
        for ov in resolved["active_overrides"]
    )

    # Boxscore active non-starter with minutes > 0 also clears stale Out
    enr_bench = {
        "starters": {"orl": []},
        "boxscore_players": {
            "orl": [{"player_id": "4395725", "name": "Goga Bitadze", "starter": False, "active": False, "did_not_play": False, "minutes": 14.0}]
        },
        "game_injuries": {},
    }
    res_bench = resolve_effective_game_injuries("orl", league_injuries=league_inj, enrichment_game=enr_bench)
    assert "Goga Bitadze" not in res_bench["out_players"]
    assert res_bench["active_overrides"][0]["reason"] == "boxscore_active"

    # End-to-end InferenceService impact + exact neutral symmetry
    storage = _build_isolated_workspace(tmp_path)
    snap_dir = tmp_path / "data" / "snapshots" / "2027"
    (snap_dir / "latest_injuries.json").write_text(
        json.dumps(
            {
                "season": 2027,
                "teams": {
                    "orl": [
                        {
                            "player_id": "orl_p1",
                            "name": "Magic Lead Creator",
                            "team_id": "orl",
                            "injury_status": "Out",
                            "injury_note": "Stale Out",
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    inf = InferenceService(storage=storage)
    p_stale_out = inf.predict_matchup(
        PredictionRequest(home_team="atl", away_team="orl", mode="regseason", neutral=False),
        disable_market=True,
    )
    p_cleared = inf.predict_matchup(
        PredictionRequest(home_team="atl", away_team="orl", mode="regseason", neutral=False),
        away_active_players=["Magic Lead Creator"],
        disable_market=True,
    )
    # Clearing ORL's star from stale Out -> Active lowers ATL's home win prob and injury_adj_pts
    assert p_cleared.win_prob_home < p_stale_out.win_prob_home
    assert p_cleared.injury_adj_pts < p_stale_out.injury_adj_pts
    assert all(row.name != "Magic Lead Creator" for row in p_cleared.away_injuries)

    # Exact neutral-site antisymmetry with active override swapped
    n_ab = inf.predict_matchup(
        PredictionRequest(home_team="atl", away_team="orl", mode="regseason", neutral=True),
        away_active_players=["Magic Lead Creator"],
        disable_market=True,
    )
    n_ba = inf.predict_matchup(
        PredictionRequest(home_team="orl", away_team="atl", mode="regseason", neutral=True),
        home_active_players=["Magic Lead Creator"],
        disable_market=True,
    )
    assert abs((n_ab.win_prob_home + n_ba.win_prob_home) - 1.0) <= 1e-12


# ---------------------------------------------------------------------------
# 4. Fault-Tolerant Batch Enrichment & Pre-Tip Preservation on pre -> in/post
# ---------------------------------------------------------------------------


def test_fetch_slate_enrichment_fault_tolerance_and_pretip_preservation(tmp_path: Path, monkeypatch) -> None:
    import pipelines.shared.espn_live_enrichment as ele

    dest = tmp_path / "latest_slate_enrichment.json"
    pre_raw = _sample_espn_summary(state="pre", spread_open="-2.0", spread_close="-3.5")
    in_raw = _sample_espn_summary(state="in", spread_open="-9.5", spread_close="-12.5", include_bitadze_starter=True)

    # First batch run: game 1 succeeds (`pre`), game 2 raises timeout -> graceful fallback!
    def _mock_fetch_pre(eid: str, **kwargs):
        if eid == "401999002":
            raise RuntimeError("ESPN timeout")
        return parse_event_summary(eid, pre_raw)

    monkeypatch.setattr(ele, "fetch_live_game_enrichment", _mock_fetch_pre)
    sb_games = [
        {"event_id": "401999001", "home": {"team_id": "atl"}, "away": {"team_id": "orl"}, "game_date": "2026-12-20"},
        {"event_id": "401999002", "home": {"team_id": "bos"}, "away": {"team_id": "det"}, "game_date": "2026-12-20"},
    ]
    res1 = fetch_slate_enrichment(sb_games, season=2027, output_path=dest)
    assert dest.is_file()
    assert res1["games_count"] == 2
    assert res1["ok_count"] == 1
    assert res1["games"]["401999001"]["odds"]["home_team_spread"] == 3.5
    assert res1["games"]["401999002"]["ok"] is False

    # Second batch run: game 1 transitions pre -> in with live -12.5 line -> pre-tip 3.5 MUST be preserved!
    monkeypatch.setattr(ele, "fetch_live_game_enrichment", lambda eid, **kw: parse_event_summary(eid, in_raw))
    res2 = fetch_slate_enrichment([sb_games[0]], season=2027, output_path=dest)
    g1 = res2["games"]["401999001"]
    assert g1["state"] == "in"
    assert g1["pretip_odds"]["home_team_spread"] == 3.5
    assert g1["odds"]["home_team_spread"] == 3.5
    assert g1["live_odds"]["home_team_spread"] == 12.5


# ---------------------------------------------------------------------------
# 5. Kalshi Pre-Tip Guard (steam_monitor / kalshi_nba / storage)
# ---------------------------------------------------------------------------


def test_kalshi_pretip_guard_blocks_ingame_leakage(tmp_path: Path) -> None:
    tip_iso = "2026-12-21T00:00:00Z"
    states_pre = {("2026-12-20", "atl", "okc"): {"state": "pre", "start_time": tip_iso}}
    states_in = {("2026-12-20", "atl", "okc"): {"state": "in", "start_time": tip_iso}}

    base_game = {
        "event_ticker": "KXNBAGAME-26DEC20OKCATL",
        "ticker": "KXNBAGAME-26DEC20OKCATL-ATL",
        "game_date": "2026-12-20",
        "home_team": "atl",
        "away_team": "okc",
        "market_home_prob": 0.48,
        "market_away_prob": 0.52,
        "opening_home_prob": 0.44,
        "updated_at": "2026-12-20T22:15:00Z",
        "steam": {
            "has_alert": False,
            "severity": "watch",
            "market_home_prob": 0.48,
            "opening_home_prob": 0.44,
            "delta_pp": 4.0,
            "snapshots_count": 2,
            "ticker": "KXNBAGAME-26DEC20OKCATL-ATL",
            "updated_at": "2026-12-20T22:15:00Z",
        },
    }

    # Pre-tip capture at 22:15Z (before 00:00Z tipoff)
    g_pre = apply_pretip_guard(
        [base_game],
        game_states=states_pre,
        now_utc=datetime(2026, 12, 20, 22, 15, tzinfo=timezone.utc),
    )[0]
    assert g_pre["pretip_locked"] is False
    assert g_pre["pretip_home_prob"] == 0.48
    assert g_pre["pretip_away_prob"] == 0.52

    # Mid-game capture at 01:10Z: live Kalshi spikes to 0.91, pretip MUST stay 0.48!
    ingame = {**base_game, "market_home_prob": 0.91, "market_away_prob": 0.09, "updated_at": "2026-12-21T01:10:00Z"}
    ingame["steam"] = {**base_game["steam"], "market_home_prob": 0.91, "delta_pp": 47.0}
    g_in = apply_pretip_guard(
        [ingame],
        existing_games=[g_pre],
        game_states=states_in,
        now_utc=datetime(2026, 12, 21, 1, 10, tzinfo=timezone.utc),
    )[0]
    assert g_in["pretip_locked"] is True
    assert g_in["market_home_prob"] == 0.91
    assert g_in["pretip_home_prob"] == 0.48
    assert g_in["pretip_away_prob"] == 0.52
    assert g_in["has_alert"] is False  # 4.0 pp pretip delta, NOT fake 47.0 pp in-game alert!

    # Verify LocalStorageService.get_kalshi_game_steam reads 0.48 (NEVER 0.91!)
    storage = _build_isolated_workspace(tmp_path)
    (tmp_path / "data" / "snapshots" / "2027" / "latest_kalshi_games.json").write_text(
        json.dumps({"games": [g_in]}), encoding="utf-8"
    )
    steam = storage.get_kalshi_game_steam("atl", "okc", game_date="2026-12-20", prefer_pretip=True)
    assert steam is not None
    assert steam.market_home_prob == 0.48

    # Game tipped off with NO prior pretip snapshot -> pretip_home_prob must be None (no live leak!)
    g_no_prev = apply_pretip_guard(
        [ingame],
        existing_games=[],
        history_rows=[],
        game_states=states_in,
        now_utc=datetime(2026, 12, 21, 1, 10, tzinfo=timezone.utc),
    )[0]
    assert g_no_prev["pretip_locked"] is True
    assert g_no_prev["pretip_home_prob"] is None


# ---------------------------------------------------------------------------
# 6. Pre-Tip Freeze Immutability Invariant
# ---------------------------------------------------------------------------


def test_freeze_pretip_immutability_once_started(tmp_path: Path) -> None:
    storage = _build_isolated_workspace(tmp_path)
    inf = InferenceService(storage=storage)
    snap_root = tmp_path / "data" / "snapshots"

    sb_pre = {
        "date": "2026-12-20",
        "games": [
            {
                "event_id": "401999100",
                "game_date": "2026-12-20",
                "start_time": "2026-12-21T00:00Z",
                "state": "pre",
                "neutral_site": False,
                "home": {"team_id": "atl"},
                "away": {"team_id": "orl"},
            }
        ],
    }
    enr_1 = {
        "games": {
            "401999100": parse_event_summary("401999100", _sample_espn_summary(state="pre", spread_open="-2.0", spread_close="-3.5"))
        }
    }
    kal_1 = {
        "games": [
            {
                "event_ticker": "KXNBAGAME-26DEC20ORLATL",
                "ticker": "KXNBAGAME-26DEC20ORLATL-ATL",
                "game_date": "2026-12-20",
                "home_team": "atl",
                "away_team": "orl",
                "opening_home_prob": 0.56,
                "pretip_home_prob": 0.60,
                "market_home_prob": 0.60,
                "pretip_locked": False,
                "game_state": "pre",
            }
        ]
    }

    # 1) Initial pre-tip freeze
    r1 = freeze_pretip_slate(
        2027,
        slate_date="2026-12-20",
        scoreboard_payload=sb_pre,
        enrichment_payload=enr_1,
        kalshi_payload=kal_1,
        snapshots_root=snap_root,
        storage=storage,
        inference=inf,
    )
    g1 = r1["payload"]["games"]["401999100"]
    assert g1["pretip_locked"] is True
    assert g1["draftkings"]["open_spread_home"] == 2.0
    assert g1["draftkings"]["close_spread_home"] == 3.5
    assert g1["kalshi"]["pretip_home_prob"] == 0.60
    assert g1["predictions"]["v6"] is not None
    assert g1["predictions"]["v6_market"] is not None
    assert g1["predictions"]["decision_tier_track_a"]["track"] == "fundamental"
    assert g1["predictions"]["decision_tier_track_b"]["track"] == "market_aware"

    # 2) Pre-tip refresh while STILL `pre` (line moves to -4.5, Kalshi moves to 0.64) -> MUST update!
    enr_2 = {
        "games": {
            "401999100": parse_event_summary("401999100", _sample_espn_summary(state="pre", spread_open="-2.0", spread_close="-4.5"))
        }
    }
    kal_2 = {"games": [{**kal_1["games"][0], "pretip_home_prob": 0.64, "market_home_prob": 0.64}]}
    r2 = freeze_pretip_slate(
        2027,
        slate_date="2026-12-20",
        scoreboard_payload=sb_pre,
        enrichment_payload=enr_2,
        kalshi_payload=kal_2,
        snapshots_root=snap_root,
        storage=storage,
        inference=inf,
    )
    g2 = r2["payload"]["games"]["401999100"]
    assert g2["draftkings"]["open_spread_home"] == 2.0
    assert g2["draftkings"]["close_spread_home"] == 4.5
    assert g2["kalshi"]["pretip_home_prob"] == 0.64
    assert g2["updates_count"] == 2

    # 3) Game transitions to `in` with live Kalshi 0.96 & spread -15.5 -> MUST NOT overwrite frozen record!
    sb_in = {**sb_pre, "games": [{**sb_pre["games"][0], "state": "in"}]}
    enr_in = {
        "games": {
            "401999100": parse_event_summary("401999100", _sample_espn_summary(state="in", spread_open="-15.5", spread_close="-15.5"))
        }
    }
    kal_in = {"games": [{**kal_1["games"][0], "pretip_home_prob": 0.96, "market_home_prob": 0.96, "game_state": "in"}]}
    r3 = freeze_pretip_slate(
        2027,
        slate_date="2026-12-20",
        scoreboard_payload=sb_in,
        enrichment_payload=enr_in,
        kalshi_payload=kal_in,
        snapshots_root=snap_root,
        storage=storage,
        inference=inf,
    )
    assert r3["preserved_locked_count"] == 1
    assert r3["updated_count"] == 0
    g3 = r3["payload"]["games"]["401999100"]
    assert g3 == g2
    assert g3["kalshi"]["pretip_home_prob"] == 0.64
    assert g3["draftkings"]["close_spread_home"] == 4.5


# ---------------------------------------------------------------------------
# 7. Automated Nightly Pre-Tip Grading Ledger (`grade_pretip.py`)
# ---------------------------------------------------------------------------


def test_grade_pretip_scoring_ats_and_summary(tmp_path: Path) -> None:
    pretip_dir = tmp_path / "pretip"
    pretip_dir.mkdir(parents=True)
    grades_path = tmp_path / "live_pretip_grades.jsonl"
    summary_path = tmp_path / "live_pretip_summary.json"

    # Game 1: Home wins 115-105 (+10). DK close = +4.5. v6 fair = +7.5 (picks home ATS -> WIN), LOCK_85 home -> CORRECT
    g1 = {
        "event_id": "401900001",
        "game_date": "2026-12-20",
        "home_team": "bos",
        "away_team": "det",
        "pretip_locked": True,
        "state_at_freeze": "pre",
        "draftkings": {"available": True, "close_spread_home": 4.5, "close_implied_home_prob": 0.65},
        "kalshi": {"available": True, "pretip_home_prob": 0.68},
        "predictions": {
            "v6": {"win_prob_home": 0.80, "fair_spread_home": 7.5},
            "v6_market": {"win_prob_home": 0.76, "fair_spread_home": 6.5},
            "decision_tier_track_a": {"tier": "LOCK_85", "pick_side": "home", "pick_team": "BOS", "confidence": 0.80},
            "decision_tier_track_b": {"tier": "TRUST_80", "pick_side": "home", "pick_team": "BOS", "confidence": 0.76},
        },
    }
    # Game 2: Home wins 108-104 (+4). DK close = +4.0 (EXACT PUSH!). v6 fair = +1.0 (away ATS -> push), SU home -> CORRECT
    g2 = {
        "event_id": "401900002",
        "game_date": "2026-12-20",
        "home_team": "atl",
        "away_team": "orl",
        "pretip_locked": True,
        "state_at_freeze": "pre",
        "draftkings": {"available": True, "close_spread_home": 4.0, "close_implied_home_prob": 0.60},
        "kalshi": {"available": True, "pretip_home_prob": 0.58},
        "predictions": {
            "v6": {"win_prob_home": 0.55, "fair_spread_home": 1.0},
            "v6_market": {"win_prob_home": 0.57, "fair_spread_home": 2.0},
            "decision_tier_track_a": {"tier": "PASS", "pick_side": "home", "pick_team": "ATL", "confidence": 0.55},
            "decision_tier_track_b": {"tier": "PASS", "pick_side": "home", "pick_team": "ATL", "confidence": 0.57},
        },
    }
    # Game 3: Away wins 112-102 (-10). DK close = +2.5. v6 fair = +5.0 (home SU & ATS -> LOSS!), TRUST_80 home -> WRONG
    g3 = {
        "event_id": "401900003",
        "game_date": "2026-12-20",
        "home_team": "mia",
        "away_team": "sac",
        "pretip_locked": True,
        "state_at_freeze": "pre",
        "draftkings": {"available": True, "close_spread_home": 2.5, "close_implied_home_prob": 0.56},
        "kalshi": {"available": True, "pretip_home_prob": 0.55},
        "predictions": {
            "v6": {"win_prob_home": 0.70, "fair_spread_home": 5.0},
            "v6_market": {"win_prob_home": 0.64, "fair_spread_home": 4.0},
            "decision_tier_track_a": {"tier": "TRUST_80", "pick_side": "home", "pick_team": "MIA", "confidence": 0.70},
            "decision_tier_track_b": {"tier": "STRONG_74", "pick_side": "home", "pick_team": "MIA", "confidence": 0.64},
        },
    }

    (pretip_dir / "2026-12-20.json").write_text(
        json.dumps({"date": "2026-12-20", "games": {g["event_id"]: g for g in (g1, g2, g3)}}),
        encoding="utf-8",
    )

    scores = {
        "401900001": {"event_id": "401900001", "state": "post", "completed": True, "home": {"score": 115}, "away": {"score": 105}},
        "401900002": {"event_id": "401900002", "state": "post", "completed": True, "home": {"score": 108}, "away": {"score": 104}},
        "401900003": {"event_id": "401900003", "state": "post", "completed": True, "home": {"score": 102}, "away": {"score": 112}},
    }

    # Unfinished game must return None
    assert grade_single_game(g1, {"event_id": "401900001", "state": "in", "completed": False, "home": {"score": 50}, "away": {"score": 45}}) is None

    res = run_grade_pretip(
        season=2027,
        pretip_dir=pretip_dir,
        grades_path=grades_path,
        summary_path=summary_path,
        scores_by_event=scores,
    )
    assert res["newly_graded"] == 3
    assert res["total_graded"] == 3
    assert grades_path.is_file() and summary_path.is_file()

    s = res["summary"]
    v6m = s["models"]["v6"]
    assert v6m["n_games"] == 3
    assert v6m["su_wins"] == 2 and v6m["su_losses"] == 1
    assert v6m["ats_wins"] == 1 and v6m["ats_losses"] == 1 and v6m["ats_pushes"] == 1
    assert v6m["ats_win_pct"] == 50.0
    # Exact Margin MAE: (|10-7.5| + |4-1.0| + |-10-5.0|) / 3 = (2.5 + 3.0 + 15.0) / 3 = 6.833
    assert v6m["margin_mae"] == pytest.approx(20.5 / 3.0, abs=1e-3)
    # Exact Brier: ((0.8-1)^2 + (0.55-1)^2 + (0.7-0)^2) / 3 = (0.04 + 0.2025 + 0.49) / 3 = 0.24417
    assert v6m["brier"] == pytest.approx(0.7325 / 3.0, abs=1e-4)
    # Exact LogLoss
    expected_ll = (-math.log(0.80) - math.log(0.55) - math.log(0.30)) / 3.0
    assert v6m["log_loss"] == pytest.approx(expected_ll, abs=1e-4)

    # Track A & Track B decision tier accuracy
    ta = s["decision_tiers"]["track_a"]
    assert ta["exclusive"]["LOCK_85"]["wins"] == 1 and ta["exclusive"]["LOCK_85"]["accuracy_pct"] == 100.0
    assert ta["cumulative"]["TRUST_80_plus"]["n_games"] == 2 and ta["cumulative"]["TRUST_80_plus"]["accuracy_pct"] == 50.0
    tb = s["decision_tiers"]["track_b"]
    assert tb["exclusive"]["TRUST_80"]["wins"] == 1 and tb["exclusive"]["TRUST_80"]["accuracy_pct"] == 100.0

    # Idempotent re-run does not duplicate rows
    res2 = run_grade_pretip(
        season=2027,
        pretip_dir=pretip_dir,
        grades_path=grades_path,
        summary_path=summary_path,
        scores_by_event=scores,
    )
    assert res2["newly_graded"] == 0
    assert res2["total_graded"] == 3
    assert len(grades_path.read_text(encoding="utf-8").strip().splitlines()) == 3


# ---------------------------------------------------------------------------
# 8. FastAPI GET /api/predictions/slate Integration (Dynamic Rest + Locked Pre-Tip)
# ---------------------------------------------------------------------------


def test_predictions_slate_router_dynamic_rest_dk_and_locked_pretip(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient
    from api.app.main import create_app
    from api.app.routers import predictions as pred_router
    from api.app.schemas import SlateResponse
    from api.shared.contracts import LiveGameRow, LiveProbOutput

    storage = _build_isolated_workspace(tmp_path)
    inf = InferenceService(storage=storage)
    snap_dir = tmp_path / "data" / "snapshots" / "2027"
    (snap_dir / "pretip").mkdir(parents=True, exist_ok=True)

    # Seed local_team_stats with exact last_game_date (ATL played Dec 19 -> B2B; OKC played Dec 18 -> 1d rest)
    (tmp_path / "data" / "local_team_stats.json").write_text(
        json.dumps({
            "season": 2027, "as_of_date": "2026-12-19",
            "teams": {
                "atl": {"team_id": "atl", "last_game_date": "2026-12-19", "is_b2b": False, "rest_days": 3},
                "okc": {"team_id": "okc", "last_game_date": "2026-12-18", "is_b2b": True, "rest_days": 0},
                "bos": {"team_id": "bos", "last_game_date": "2026-12-18", "is_b2b": True, "rest_days": 0},
                "det": {"team_id": "det", "last_game_date": "2026-12-17", "is_b2b": True, "rest_days": 0},
            },
        }),
        encoding="utf-8",
    )
    enr_pre = parse_event_summary("401888001", _sample_espn_summary(state="pre", spread_open="-2.0", spread_close="-3.5"))
    enr_pre["home_team"], enr_pre["away_team"] = "atl", "okc"
    (snap_dir / "latest_slate_enrichment.json").write_text(
        json.dumps({"date": "2026-12-20", "games": {"401888001": enr_pre}}), encoding="utf-8"
    )
    # Frozen pre-tip record for an IN-GAME matchup (BOS vs DET) with locked pretip_home_prob=0.71
    # while live Kalshi in latest_kalshi_games.json has jumped to 0.96!
    (snap_dir / "latest_kalshi_games.json").write_text(
        json.dumps({"games": [{
            "event_ticker": "KXNBAGAME-26DEC20DETBOS", "ticker": "KXNBAGAME-26DEC20DETBOS-BOS",
            "game_date": "2026-12-20", "home_team": "bos", "away_team": "det",
            "market_home_prob": 0.96, "pretip_home_prob": 0.71, "pretip_locked": True, "game_state": "in",
        }]}),
        encoding="utf-8",
    )
    (snap_dir / "pretip" / "2026-12-20.json").write_text(
        json.dumps({"date": "2026-12-20", "games": {"401888002": {
            "event_id": "401888002", "game_date": "2026-12-20", "home_team": "bos", "away_team": "det",
            "pretip_locked": True, "home_rest_days": 1, "away_rest_days": 2, "home_b2b": False, "away_b2b": False,
            "is_national_tv": True, "officials": ["Scott Foster", "Tony Brothers"],
            "draftkings": {"available": True, "open_spread_home": 6.5, "close_spread_home": 7.5, "close_implied_home_prob": 0.708},
            "kalshi": {
                "available": True, "ticker": "KXNBAGAME-26DEC20DETBOS-BOS", "opening_home_prob": 0.70,
                "pretip_home_prob": 0.71, "pretip_away_prob": 0.29, "delta_pp": 1.0,
                "severity": "none", "has_alert": False, "snapshots_count": 3,
            },
            "effective_injuries": {"bos": [], "det": []},
            "predictions": {
                "v6": {"model_version": "nba_regseason_v6:6.0.0", "win_prob_home": 0.785, "win_prob_away": 0.215, "fair_spread_home": 9.8, "injury_adj_pts": 0.0},
                "v6_market": {"model_version": "nba_regseason_v6_market:6.0.0", "win_prob_home": 0.742, "win_prob_away": 0.258, "fair_spread_home": 8.1},
                "decision_tier": {"tier": "TRUST_80", "pick_team": "BOS", "pick_side": "home"},
            },
        }}}),
        encoding="utf-8",
    )

    dummy_live = LiveProbOutput(
        win_prob_home=0.5, win_prob_away=0.5, brownian_win_prob=0.5, expected_final_margin=0.0,
        sigma_remaining=12.0, tau=1.0, seconds_remaining=2880.0, shooting_regression_pts=0.0,
        repeatable_edge_pts=0.0, foul_trouble_pts=0.0, live_signal="Pre-Tip", model_tag="test",
    )

    class _MockPoller:
        def get_live_games(self):
            return [
                LiveGameRow(
                    event_id="401888001", state="pre", status_detail="7:00 PM EST", period=1, display_clock="12:00",
                    start_time="2026-12-21T00:00Z", home={"team_id": "atl"}, away={"team_id": "okc"},
                    pregame_spread_home=0.0, pregame_prob_home=0.5, live=dummy_live,
                ),
                LiveGameRow(
                    event_id="401888002", state="in", status_detail="Q3 4:00", period=3, display_clock="4:00",
                    start_time="2026-12-21T01:00Z", home={"team_id": "bos"}, away={"team_id": "det"},
                    pregame_spread_home=9.8, pregame_prob_home=0.785, live=dummy_live,
                ),
            ]

    monkeypatch.setattr(pred_router, "get_storage", lambda: storage)
    monkeypatch.setattr(pred_router, "get_inference_service", lambda: inf)
    monkeypatch.setattr(pred_router, "get_live_poller", lambda: _MockPoller())

    app = create_app()
    with TestClient(app) as tc:
        resp = tc.get("/api/predictions/slate")
        assert resp.status_code == 200
        slate = SlateResponse.model_validate(resp.json())
        assert slate.count == 2
        by_id = {g.event_id: g for g in slate.games}

        # Pre-tip game uses true dynamic rest/B2B (ignoring stale local_team_stats is_b2b!) + DK + TV + officials
        g_pre = by_id["401888001"]
        assert g_pre.home_rest_days == 0 and g_pre.home_b2b is True
        assert g_pre.away_rest_days == 1 and g_pre.away_b2b is False
        assert g_pre.is_national_tv is True
        assert g_pre.dk_open_spread == 2.0 and g_pre.dk_close_spread == 3.5
        assert g_pre.dk_implied_home_prob is not None
        assert g_pre.officials == ["Zach Zarba", "Mark Lindsay", "Natalie Sago"]

        # In-game matchup serves locked pre-tip odds (0.71, NEVER live 0.96!) & frozen predictions (0.785)
        g_in = by_id["401888002"]
        assert g_in.pretip_locked is True
        assert g_in.win_prob_home == pytest.approx(0.785, abs=1e-6)
        assert g_in.fair_spread_home == pytest.approx(9.8, abs=1e-2)
        assert g_in.steam is not None and g_in.steam.market_home_prob == 0.71
        assert g_in.dk_open_spread == 6.5 and g_in.dk_close_spread == 7.5
        assert g_in.home_rest_days == 1 and g_in.away_rest_days == 2
        assert g_in.officials == ["Scott Foster", "Tony Brothers"]

