"""Deterministic offline unit tests for Track 4 live player-props oracle & NBA ref/injury parsers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.shared.espn_player_props import (
    NBA_INJURY_REPORT_URL_TEMPLATE,
    NBA_REFEREE_ASSIGNMENTS_URL,
    compute_player_implied_minutes,
    compute_player_per_minute_rates,
    evaluate_game_props_oracle,
    fetch_event_player_props,
    fetch_slate_player_props,
    parse_nba_injury_report_index_html,
    parse_nba_referee_assignments_html,
    parse_prop_bets_items,
)


def _prop_item(aid: str, type_name: str, type_id: str, cur: float, opn: float | None = None, dec: str = "1.90", am: str = "-112") -> Dict[str, Any]:
    it: Dict[str, Any] = {
        "athlete": {"$ref": f"http://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/seasons/2027/athletes/{aid}?lang=en"},
        "type": {"id": type_id, "name": type_name},
        "odds": {"american": {"value": am}, "decimal": {"value": dec}, "total": {"value": str(cur)}},
        "current": {"target": {"value": cur, "displayValue": str(cur)}},
        "lastUpdated": "2026-12-21T23:00Z",
    }
    if opn is not None:
        it["open"] = {"target": {"value": opn, "displayValue": str(opn)}}
        it["odds"]["total"]["open"] = str(opn)
    return it


class _MockResponse:
    def __init__(self, *, json_data: Any = None, text: str = "", status_code: int = 200) -> None:
        self._json = json_data
        self.text = text
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._json


class _MockSession:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: List[tuple] = []

    def get(self, url: str, params=None, headers=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        return self._handler(url, params or {})


def _sample_local_team_stats() -> Dict[str, Any]:
    return {
        "teams": {
            "lal": {
                "team_id": "lal",
                "roster": [
                    {"player_id": "101", "name": "Star Guard", "mpg": 35.0, "par_pts": 5.0, "bpm_pit": 4.0, "injury_status": "Active"},
                    {"player_id": "102", "name": "Wing Starter", "mpg": 30.0, "par_pts": 3.0, "bpm_pit": 1.2, "injury_status": "Questionable"},
                    {"player_id": "103", "name": "Secondary Guard", "mpg": 28.0, "par_pts": 2.8, "bpm_pit": 0.9, "injury_status": "Active"},
                    {"player_id": "104", "name": "Big Man", "mpg": 32.0, "par_pts": 3.4, "bpm_pit": 1.5, "injury_status": "Active"},
                    {"player_id": "105", "name": "Stretch Four", "mpg": 26.0, "par_pts": 2.0, "bpm_pit": 0.2, "injury_status": "Active"},
                    {"player_id": "106", "name": "Sixth Man", "mpg": 24.0, "par_pts": 1.6, "bpm_pit": -0.3, "injury_status": "Active"},
                    {"player_id": "107", "name": "Already Out Star", "mpg": 33.0, "par_pts": 4.5, "bpm_pit": 3.0, "injury_status": "Out"},
                    {"player_id": "108", "name": "Deep Bench", "mpg": 14.0, "par_pts": 0.6, "bpm_pit": -1.5, "injury_status": "Active"},
                ],
            },
            "den": {
                "team_id": "den",
                "roster": [
                    {"player_id": "201", "name": "Away Star", "mpg": 36.0, "par_pts": 6.0, "bpm_pit": 4.5, "injury_status": "Active"},
                    {"player_id": "202", "name": "Away Guard", "mpg": 32.0, "par_pts": 3.5, "bpm_pit": 1.4, "injury_status": "Active"},
                    {"player_id": "203", "name": "Away Wing", "mpg": 28.0, "par_pts": 2.4, "bpm_pit": 0.5, "injury_status": "Active"},
                    {"player_id": "204", "name": "Away Forward", "mpg": 27.0, "par_pts": 2.2, "bpm_pit": 0.4, "injury_status": "Active"},
                    {"player_id": "205", "name": "Away Rested Star", "mpg": 31.0, "par_pts": 3.2, "bpm_pit": 1.8, "injury_status": "Active"},
                ],
            },
        }
    }


def _uniform_rates(lts: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    rates: Dict[str, Dict[str, Any]] = {}
    for slug, t in lts["teams"].items():
        for p in t["roster"]:
            rates[p["player_id"]] = {
                "player_id": p["player_id"], "name": p["name"], "team_id": slug,
                "season_mpg": p["mpg"], "pts_per_min": 0.50, "reb_per_min": 0.20,
                "ast_per_min": 0.10, "fg3m_per_min": 0.06, "pra_per_min": 0.80,
            }
    return rates


def test_pagination_and_over_under_deduplication() -> None:
    page1 = {
        "count": 7, "pageIndex": 1, "pageSize": 5, "pageCount": 2,
        "items": [
            _prop_item("101", "Total Points", "1", 24.5, 23.5, "1.89", "-112"),
            _prop_item("101", "Total Points", "1", 24.5, 23.5, "1.87", "-114"),
            _prop_item("101", "Total Points", "1", 30.5, None, "4.20", "+320"),
            {"type": {"id": "98", "name": "Team Total Points"}, "current": {"target": {"value": 112.5}}},
            _prop_item("101", "Total 3-Point Field Goals", "4", 2.5, 2.5, "1.91", "-110"),
        ],
    }
    page2 = {
        "count": 7, "pageIndex": 2, "pageSize": 5, "pageCount": 2,
        "items": [
            _prop_item("101", "Total 3-Pointers Made", "4", 2.5, 2.5, "1.89", "-112"),
            _prop_item("102", "Total Rebounds", "3", 7.5, 6.5, "1.90", "-111"),
            _prop_item("102", "Total Rebounds", "3", 7.5, 6.5, "1.90", "-111"),
        ],
    }
    session = _MockSession(lambda url, params: _MockResponse(json_data=page1 if params.get("page") == 1 else page2))
    res = fetch_event_player_props("401999001", session=session)

    assert res["ok"] is True
    assert res["pages_fetched"] == 2
    assert res["raw_items_count"] == 8
    assert res["deduped_props_count"] == 3
    assert res["athletes_with_props_count"] == 2
    p101 = res["props_by_athlete"]["101"]
    assert p101["pts"]["line"] == 24.5
    assert p101["pts"]["open_line"] == 23.5
    assert p101["pts"]["line_move"] == 1.0
    assert p101["3pm"]["line"] == 2.5
    assert res["props_by_athlete"]["102"]["reb"]["line"] == 7.5
    assert res["props_by_athlete"]["102"]["reb"]["line_move"] == 1.0


def test_compute_player_per_minute_rates_eb_pit_and_fallback() -> None:
    lts = _sample_local_team_stats()
    rows = [
        # High-sample star in 2027 (20 games * 35m = 700m, 1.0 pts/m)
        *[{"season": 2027, "game_date": f"2026-11-{d:02d}", "team_id": "lal", "player_id": "101", "player_name": "Star Guard",
           "minutes": 35.0, "pts": 35.0, "reb": 7.0, "ast": 7.0, "fg3m": 3.0, "did_not_play": False} for d in range(1, 21)],
        # Future game on/after as_of_date -> MUST be excluded for PIT safety
        {"season": 2027, "game_date": "2026-12-21", "team_id": "lal", "player_id": "101", "player_name": "Star Guard",
         "minutes": 40.0, "pts": 120.0, "reb": 20.0, "ast": 20.0, "fg3m": 20.0, "did_not_play": False},
        # DNP row -> excluded
        {"season": 2027, "game_date": "2026-12-10", "team_id": "lal", "player_id": "101", "player_name": "Star Guard",
         "minutes": 0.0, "pts": 0.0, "reb": 0.0, "ast": 0.0, "fg3m": 0.0, "did_not_play": True},
        # Low-sample player (1 game * 10m = 10m, 1.5 pts/m -> EB shrinks heavily toward league rate)
        {"season": 2027, "game_date": "2026-12-12", "team_id": "lal", "player_id": "108", "player_name": "Deep Bench",
         "minutes": 10.0, "pts": 15.0, "reb": 2.0, "ast": 1.0, "fg3m": 2.0, "did_not_play": False},
    ]
    rates = compute_player_per_minute_rates(
        player_box_path=None, local_team_stats=lts, season=2027, as_of_date="2026-12-21", prior_minutes=60.0, box_df=pd.DataFrame(rows)
    )
    assert rates["101"]["source"] == "canonical_player_box"
    assert rates["101"]["gp"] == 20
    assert 0.95 <= rates["101"]["pts_per_min"] <= 1.01
    assert rates["108"]["pts_per_min"] < 1.15  # shrunk from 1.50 toward league avg
    assert rates["102"]["source"] == "local_team_stats_fallback"
    assert rates["102"]["season_mpg"] == 30.0

    # Pure fallback when parquet path does not exist
    fb = compute_player_per_minute_rates(player_box_path=Path("/nonexistent/box.parquet"), local_team_stats=lts)
    assert fb["101"]["source"] == "local_team_stats_fallback"
    assert fb["101"]["pts_per_min"] > fb["108"]["pts_per_min"]


def test_implied_minutes_blend_and_clamp() -> None:
    rate = {"pts_per_min": 0.50, "reb_per_min": 0.20, "ast_per_min": 0.10, "pra_per_min": 0.80}
    props = {"pts": {"line": 15.0}, "reb": {"line": 5.0}, "ast": {"line": 4.0}}
    # pts_imp = 15 / 0.50 = 30.0; pra_imp = 24 / 0.80 = 30.0 -> blend = 30.0
    out = compute_player_implied_minutes(props, rate, season_mpg=30.0)
    assert out["prop_pra"] == 24.0
    assert out["implied_minutes"] == 30.0
    assert out["minutes_ratio"] == 1.0

    # Weighted blend check: pts_imp = 10/0.5=20, pra_imp = 24/0.8=30 -> 0.6*20 + 0.4*30 = 24.0
    out_blend = compute_player_implied_minutes({"pts": {"line": 10.0}, "reb": {"line": 8.0}, "ast": {"line": 6.0}}, rate, season_mpg=32.0)
    assert out_blend["implied_minutes"] == 24.0
    assert out_blend["minutes_ratio"] == pytest.approx(24.0 / 32.0, abs=1e-4)

    # Lower clamp [8.0] & max(10.0, season_mpg) floor
    out_lo = compute_player_implied_minutes({"pts": {"line": 1.5}}, rate, season_mpg=7.0)
    assert out_lo["implied_minutes"] == 8.0
    assert out_lo["minutes_ratio"] == 0.8

    # Upper clamp [42.0]
    out_hi = compute_player_implied_minutes({"pts": {"line": 30.0}}, rate, season_mpg=35.0)
    assert out_hi["implied_minutes"] == 42.0
    assert out_hi["minutes_ratio"] == pytest.approx(42.0 / 35.0, abs=1e-4)


def test_soft_scratch_detection_and_under_four_guardrail() -> None:
    lts = _sample_local_team_stats()
    rates = _uniform_rates(lts)

    # Home (LAL) has 4 posted pts props (103,104,105,106); 101 (Active) & 102 (Questionable) have 0 props -> SOFT_SCRATCH!
    # 107 is Out (not soft scratch), 108 has mpg=14 & par=0.6 (not soft scratch).
    # Away (DEN) has ONLY 3 posted pts props (201,202,203) -> guardrail MUST block SOFT_SCRATCH on 204 & 205!
    props_by_ath = {
        "103": {"pts": {"line": 14.0}}, "104": {"pts": {"line": 16.0}},
        "105": {"pts": {"line": 13.0}}, "106": {"pts": {"line": 12.0}},
        "201": {"pts": {"line": 18.0}}, "202": {"pts": {"line": 16.0}}, "203": {"pts": {"line": 14.0}},
    }
    res = evaluate_game_props_oracle(props_by_ath, home_team="lal", away_team="den", local_team_stats=lts, player_rates=rates)

    ss_by_pid = {s["player_id"]: s for s in res["soft_scratches"]}
    assert set(ss_by_pid.keys()) == {"101", "102"}
    assert ss_by_pid["101"]["suggested_miss_prob"] == 0.45
    assert ss_by_pid["101"]["incremental_miss_prob"] == 0.45
    assert ss_by_pid["101"]["soft_scratch_par_delta"] == pytest.approx(-2.25, abs=1e-3)
    assert ss_by_pid["102"]["suggested_miss_prob"] == 0.70
    assert ss_by_pid["102"]["incremental_miss_prob"] == 0.35
    assert ss_by_pid["102"]["soft_scratch_par_delta"] == pytest.approx(-1.05, abs=1e-3)
    assert res["away_props_players_count"] == 3
    assert res["home_props_players_count"] == 4
    assert res["props_par_adjustment_pts"] < 0.0  # home lost PAR -> negative home margin adjustment


def test_minutes_restriction_usage_bump_and_antisymmetry() -> None:
    lts = _sample_local_team_stats()
    rates = _uniform_rates(lts)
    # 101 (mpg=35, par=5.0) at 12.25 pts -> 24.5 imp min -> ratio=0.70 -> MINUTES_RESTRICTION (-1.50 par delta)
    # 103 (mpg=28, par=2.8) at 17.50 pts -> 35.0 imp min -> ratio=1.25 -> USAGE_BUMP
    props_by_ath = {
        "101": {"pts": {"line": 12.25}}, "103": {"pts": {"line": 17.5}},
        "104": {"pts": {"line": 16.0}}, "105": {"pts": {"line": 13.0}},
        "201": {"pts": {"line": 18.0}}, "202": {"pts": {"line": 16.0}},
        "203": {"pts": {"line": 14.0}}, "204": {"pts": {"line": 13.5}},
        "205": {"pts": {"line": 15.5}},
    }
    res_hl = evaluate_game_props_oracle(props_by_ath, home_team="lal", away_team="den", local_team_stats=lts, player_rates=rates)
    mr_by_pid = {m["player_id"]: m for m in res_hl["minutes_restrictions"]}
    ub_by_pid = {u["player_id"]: u for u in res_hl["usage_bumps"]}

    assert "101" in mr_by_pid
    assert mr_by_pid["101"]["effective_par_scale"] == pytest.approx(0.70, abs=1e-4)
    assert mr_by_pid["101"]["minutes_par_delta"] == pytest.approx(-1.50, abs=1e-3)
    assert "103" in ub_by_pid
    assert ub_by_pid["103"]["minutes_ratio"] == pytest.approx(1.25, abs=1e-4)

    # Antisymmetry check: swapping home & away negates spread/PAR adjustments and preserves total signal
    res_swapped = evaluate_game_props_oracle(props_by_ath, home_team="den", away_team="lal", local_team_stats=lts, player_rates=rates)
    assert res_hl["props_par_adjustment_pts"] == pytest.approx(-res_swapped["props_par_adjustment_pts"], abs=1e-4)
    assert res_hl["props_implied_spread_signal"] == pytest.approx(-res_swapped["props_implied_spread_signal"], abs=1e-4)
    assert res_hl["props_implied_total_signal"] == pytest.approx(res_swapped["props_implied_total_signal"], abs=1e-4)


def test_referee_and_injury_report_html_parsers() -> None:
    ref_html = """
    <div class="entry-meta">December 21, 2026</div>
    <table class="table">
      <thead><tr><th>Game</th><th>Crew Chief</th><th>Referee</th><th>Umpire</th><th>Alternate</th></tr></thead>
      <tbody>
        <tr><td>Indiana @ L.A. Lakers</td><td><a>Kevin Cutler (#34)</a></td><td>Jason Goldenberg (#35)</td><td>Derrick Collins (#11)</td><td></td></tr>
        <tr><td>Denver @ LA Clippers</td><td>JB DeRosa (#14)</td><td>Jacyn Goble (#68)</td><td>Rodney Mott (#71)</td><td>Matt Myers (#43)</td></tr>
      </tbody>
    </table>
    <table class="table">
      <thead><tr><th>Game</th><th>Crew Chief</th><th>Referee</th><th>Umpire</th><th>Alternate</th></tr></thead>
      <tbody><tr><td>Grand Rapids @ Valley</td><td>Ian McClenny (#59)</td><td>Ref Two (#50)</td><td>Ref Three (#22)</td><td></td></tr></tbody>
    </table>
    """
    refs = parse_nba_referee_assignments_html(ref_html)
    assert refs["ok"] is True
    assert refs["date"] == "2026-12-21"
    assert refs["games_count"] == 2
    assert "ind@lal" in refs["by_matchup"]
    assert "den@lac" in refs["by_matchup"]
    assert refs["by_matchup"]["ind@lal"]["officials"] == ["Kevin Cutler", "Jason Goldenberg", "Derrick Collins"]
    assert refs["by_matchup"]["den@lac"]["alternate"] == "Matt Myers"
    assert refs["by_matchup"]["den@lac"]["officials_detailed"][0] == {"role": "crew_chief", "name": "JB DeRosa", "number": 14}

    inj_html = """
    <a href="https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-12-21_08_30PM.pdf">8:30 p.m. ET report</a>
    <a href="https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-12-20_05_00PM.pdf">5:00 p.m. ET report</a>
    <a href="https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-12-21_07_15PM.pdf">7:15 p.m. ET report</a>
    """
    inj = parse_nba_injury_report_index_html(inj_html)
    assert inj["ok"] is True
    assert inj["latest_report_date"] == "2026-12-21"
    assert inj["latest_report_time_et"] == "08:30 PM ET"
    assert inj["latest_pdf_url"].endswith("Injury-Report_2026-12-21_08_30PM.pdf")
    assert inj["reports_on_latest_date"] == 2
    assert isinstance(inj["pdf_text_extraction_available"], bool)


def test_slate_orchestration_fault_tolerance_and_pure_json(tmp_path: Path) -> None:
    lts = _sample_local_team_stats()
    rates = _uniform_rates(lts)
    ref_html = """
    <div class="entry-meta">December 21, 2026</div>
    <table><thead><tr><th>Game</th><th>Crew Chief</th><th>Referee</th><th>Umpire</th><th>Alternate</th></tr></thead>
    <tbody><tr><td>Denver @ L.A. Lakers</td><td>Scott Foster (#48)</td><td>Marc Davis (#8)</td><td>Ed Malloy (#7)</td><td></td></tr></tbody></table>
    """
    inj_html = '<a href="https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-12-21_08_30PM.pdf">8:30 p.m. ET report</a>'
    props_ok = {"count": 2, "pageIndex": 1, "pageCount": 1, "items": [
        _prop_item("101", "Total Points", "1", 17.5, 17.5),
        _prop_item("101", "Total Points", "1", 17.5, 17.5),
    ]}

    def _route(url: str, params: Dict[str, Any]):
        if url == NBA_REFEREE_ASSIGNMENTS_URL:
            return _MockResponse(text=ref_html)
        if url == NBA_INJURY_REPORT_URL_TEMPLATE.format(season_slug="2026-27"):
            return _MockResponse(text=inj_html)
        if "/events/401000001/" in url:
            return _MockResponse(json_data=props_ok)
        raise requests.Timeout("simulated timeout")

    sb = {
        "date": "2026-12-21",
        "games": [
            {"event_id": "401000001", "game_date": "2026-12-21", "state": "pre", "home": {"team_id": "lal"}, "away": {"team_id": "den"}},
            {"event_id": "401000002", "game_date": "2026-12-21", "state": "pre", "home": {"team_id": "den"}, "away": {"team_id": "lal"}},
        ],
    }
    out_file = tmp_path / "latest_player_props.json"
    payload = fetch_slate_player_props(
        sb, lts, player_rates=rates, output_path=out_file, write_file=True, session=_MockSession(_route)
    )

    assert payload["games_count"] == 2
    assert payload["ok_count"] == 1
    assert payload["games"]["401000001"]["ok"] is True
    assert payload["games"]["401000001"]["officials"] == ["Scott Foster", "Marc Davis", "Ed Malloy"]
    assert payload["games"]["401000002"]["ok"] is False
    assert "timeout" in payload["games"]["401000002"]["error"].lower()
    assert out_file.is_file()
    encoded = json.dumps(payload, allow_nan=False)
    reloaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert reloaded["date"] == "2026-12-21"
    assert len(encoded) > 100
