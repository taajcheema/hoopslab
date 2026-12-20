"""Free ESPN NBA public API collectors (scoreboard, summary, injuries, standings).

All team identifiers are normalized to canonical 30-team slugs (`atl`..`was`) via
`pipelines.shared.team_map`. Injury statuses are strictly normalized to the frozen
`InjuryStatus` contract: `Active`, `Probable`, `Questionable`, `Doubtful`, `Out`.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import requests

from pipelines.shared.team_map import all_team_slugs, load_team_map, resolve_team_slug

logger = logging.getLogger(__name__)

ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ESPN_SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
ESPN_STANDINGS_URL = "https://site.web.api.espn.com/apis/v2/sports/basketball/nba/standings"

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}

_ATHLETE_ID_RE = re.compile(r"/id/(\d+)")

VALID_INJURY_STATUSES = ("Active", "Probable", "Questionable", "Doubtful", "Out")


_ET_TZ = ZoneInfo("America/New_York")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def nba_game_date_et(iso_str: Optional[str], fallback: str = "") -> str:
    """Convert an ISO UTC tipoff timestamp to the official US Eastern NBA game date."""
    s = str(iso_str or "").strip()
    if not s:
        return fallback
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return s
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(_ET_TZ).strftime("%Y-%m-%d")
    except ValueError:
        return s[:10] if len(s) >= 10 else fallback


def _get_json(
    url: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    timeout: int = 20,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    client = session or requests.Session()
    resp = client.get(url, params=params, headers=HTTP_HEADERS, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def normalize_espn_injury_status(
    raw_status: Optional[str],
    comment: Optional[str] = None,
    type_name: Optional[str] = None,
) -> str:
    """Normalize ESPN injury status + comment text into the 5 frozen InjuryStatus values."""
    s = (raw_status or "").strip().lower()
    t = (type_name or "").strip().lower()
    c = (comment or "").strip().lower()

    if (
        s in {"out", "o", "suspension", "suspended", "inactive", "injured reserve"}
        or "injury_status_out" in t
        or "out for season" in c
    ):
        return "Out"
    if "doubtful" in s or "injury_status_doubtful" in t:
        return "Doubtful"
    if "probable" in s or "injury_status_probable" in t:
        return "Probable"
    if s in {"active", "available", "healthy"} or "injury_status_active" in t:
        return "Active"

    # Refine ESPN's umbrella "Day-To-Day" using official beat-report status text
    if any(tok in c for tok in ("ruled out", "will not play", "won't play", "out for ", "sidelined", "out indefinitely")):
        return "Out"
    if "doubtful" in c:
        return "Doubtful"
    if any(tok in c for tok in ("available to play", "cleared to play", "will play", "expected to play", "not on the injury report")):
        return "Active"
    if "probable" in c or "likely to play" in c:
        return "Probable"
    if "questionable" in s or "day-to-day" in s or "dtd" in s or "gtd" in s or "questionable" in c:
        return "Questionable"

    return "Questionable" if s else "Active"


def _extract_athlete_id(athlete: Dict[str, Any]) -> str:
    direct = athlete.get("id")
    if direct is not None and str(direct).strip():
        return str(direct).strip()
    for link in athlete.get("links") or []:
        href = str(link.get("href") or "")
        match = _ATHLETE_ID_RE.search(href)
        if match:
            return match.group(1)
    return ""


def _parse_made_attempted(val: str) -> tuple[int, int]:
    parts = str(val or "0-0").split("-")
    if len(parts) != 2:
        return 0, 0
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return 0, 0


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "" or val == "--":
            return default
        return float(str(val).replace("+", "").strip())
    except (ValueError, TypeError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or val == "" or val == "--":
            return default
        return int(float(str(val).replace("+", "").strip()))
    except (ValueError, TypeError):
        return default


def fetch_scoreboard(
    date_str: Optional[str] = None,
    *,
    timeout: int = 20,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Fetch & normalize NBA scoreboard games for a date (`YYYYMMDD` or `YYYY-MM-DD`)."""
    params: Dict[str, Any] = {}
    if date_str:
        params["dates"] = date_str.replace("-", "").strip()

    raw = _get_json(ESPN_SCOREBOARD_URL, params=params, timeout=timeout, session=session)
    games: List[Dict[str, Any]] = []

    for ev in raw.get("events") or []:
        comps = ev.get("competitions") or []
        if not comps:
            continue
        comp = comps[0]
        competitors = comp.get("competitors") or []
        home_raw = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away_raw = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home_raw or not away_raw:
            continue

        h_team = home_raw.get("team") or {}
        a_team = away_raw.get("team") or {}
        h_slug = resolve_team_slug(h_team.get("abbreviation")) or resolve_team_slug(h_team.get("id"))
        a_slug = resolve_team_slug(a_team.get("abbreviation")) or resolve_team_slug(a_team.get("id"))
        if not h_slug or not a_slug:
            continue

        status_obj = comp.get("status") or ev.get("status") or {}
        stype = status_obj.get("type") or {}
        state = str(stype.get("state") or "pre").lower()
        if state not in {"pre", "in", "post"}:
            state = "pre"

        def _side(c: Dict[str, Any], t: Dict[str, Any], slug: str) -> Dict[str, Any]:
            rec_str = ""
            for rec in c.get("records") or []:
                if rec.get("type") == "total" or rec.get("name") == "overall":
                    rec_str = str(rec.get("summary") or "")
                    break
            return {
                "team_id": slug,
                "espn_id": str(t.get("id") or ""),
                "abbr": str(t.get("abbreviation") or slug.upper()),
                "name": str(t.get("displayName") or ""),
                "score": _safe_int(c.get("score"), 0),
                "record": rec_str,
                "linescores": [_safe_int(ls.get("value"), 0) for ls in (c.get("linescores") or [])],
            }

        ev_date = str(ev.get("date") or "")
        games.append(
            {
                "event_id": str(ev.get("id") or ""),
                "game_date": nba_game_date_et(ev_date, fallback=str(date_str or "")[:10]),
                "start_time": ev_date,
                "state": state,
                "completed": bool(stype.get("completed", False)),
                "status_detail": str(stype.get("shortDetail") or stype.get("detail") or ""),
                "period": _safe_int(status_obj.get("period"), 0),
                "display_clock": str(status_obj.get("displayClock") or "0:00"),
                "neutral_site": bool(comp.get("neutralSite", False)),
                "home": _side(home_raw, h_team, h_slug),
                "away": _side(away_raw, a_team, a_slug),
            }
        )

    return {
        "schema_version": 1,
        "date": date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "updated_at": _utc_now_iso(),
        "games_count": len(games),
        "games": games,
    }


def fetch_game_summary(
    event_id: str,
    *,
    timeout: int = 20,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Fetch & normalize NBA game summary (live team boxscore + player fouls/minutes)."""
    raw = _get_json(ESPN_SUMMARY_URL, params={"event": str(event_id)}, timeout=timeout, session=session)
    boxscore = raw.get("boxscore") or {}

    teams_stats: Dict[str, Dict[str, Any]] = {}
    for t_entry in boxscore.get("teams") or []:
        t_info = t_entry.get("team") or {}
        slug = resolve_team_slug(t_info.get("abbreviation")) or resolve_team_slug(t_info.get("id"))
        if not slug:
            continue
        stat_map = {s.get("name"): s.get("displayValue") for s in (t_entry.get("statistics") or [])}
        fgm, fga = _parse_made_attempted(stat_map.get("fieldGoalsMade-fieldGoalsAttempted", "0-0"))
        fg3m, fg3a = _parse_made_attempted(
            stat_map.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted", "0-0")
        )
        ftm, fta = _parse_made_attempted(stat_map.get("freeThrowsMade-freeThrowsAttempted", "0-0"))
        teams_stats[slug] = {
            "team_id": slug,
            "home_away": str(t_entry.get("homeAway") or ""),
            "fgm": fgm,
            "fga": fga,
            "fg3m": fg3m,
            "fg3a": fg3a,
            "fg3_pct": round(fg3m / fg3a, 4) if fg3a > 0 else None,
            "ftm": ftm,
            "fta": fta,
            "orb": _safe_int(stat_map.get("offensiveRebounds"), 0),
            "drb": _safe_int(stat_map.get("defensiveRebounds"), 0),
            "trb": _safe_int(stat_map.get("totalRebounds"), 0),
            "ast": _safe_int(stat_map.get("assists"), 0),
            "stl": _safe_int(stat_map.get("steals"), 0),
            "blk": _safe_int(stat_map.get("blocks"), 0),
            "tov": _safe_int(stat_map.get("totalTurnovers") or stat_map.get("turnovers"), 0),
            "pf": _safe_int(stat_map.get("fouls"), 0),
        }

    players_by_team: Dict[str, List[Dict[str, Any]]] = {}
    for p_group in boxscore.get("players") or []:
        t_info = p_group.get("team") or {}
        slug = resolve_team_slug(t_info.get("abbreviation")) or resolve_team_slug(t_info.get("id"))
        if not slug:
            continue
        plist: List[Dict[str, Any]] = []
        for stat_block in p_group.get("statistics") or []:
            keys = stat_block.get("keys") or []
            for ath_row in stat_block.get("athletes") or []:
                ath = ath_row.get("athlete") or {}
                vals = ath_row.get("stats") or []
                kv = dict(zip(keys, vals))
                fgm, fga = _parse_made_attempted(kv.get("fieldGoalsMade-fieldGoalsAttempted", "0-0"))
                fg3m, fg3a = _parse_made_attempted(
                    kv.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted", "0-0")
                )
                ftm, fta = _parse_made_attempted(kv.get("freeThrowsMade-freeThrowsAttempted", "0-0"))
                plist.append(
                    {
                        "player_id": _extract_athlete_id(ath),
                        "name": str(ath.get("displayName") or ""),
                        "position": str((ath.get("position") or {}).get("abbreviation") or ""),
                        "starter": bool(ath_row.get("starter", False)),
                        "did_not_play": bool(ath_row.get("didNotPlay", False)),
                        "minutes": _safe_float(kv.get("minutes"), 0.0),
                        "pts": _safe_int(kv.get("points"), 0),
                        "reb": _safe_int(kv.get("rebounds"), 0),
                        "ast": _safe_int(kv.get("assists"), 0),
                        "tov": _safe_int(kv.get("turnovers"), 0),
                        "pf": _safe_int(kv.get("fouls"), 0),
                        "fgm": fgm,
                        "fga": fga,
                        "fg3m": fg3m,
                        "fg3a": fg3a,
                        "ftm": ftm,
                        "fta": fta,
                        "plus_minus": _safe_float(kv.get("plusMinus"), 0.0),
                    }
                )
        players_by_team[slug] = plist

    header = raw.get("header") or {}
    comp = (header.get("competitions") or [{}])[0]
    status_obj = comp.get("status") or {}
    stype = status_obj.get("type") or {}

    return {
        "schema_version": 1,
        "event_id": str(event_id),
        "updated_at": _utc_now_iso(),
        "state": str(stype.get("state") or "pre").lower(),
        "period": _safe_int(status_obj.get("period"), 0),
        "display_clock": str(status_obj.get("displayClock") or "0:00"),
        "status_detail": str(stype.get("shortDetail") or stype.get("detail") or ""),
        "teams": teams_stats,
        "players": players_by_team,
    }


def fetch_injuries(
    season: int = 2027,
    *,
    timeout: int = 20,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Fetch & normalize ESPN NBA injury reports across all 30 teams."""
    raw = _get_json(ESPN_INJURIES_URL, timeout=timeout, session=session)
    by_team: Dict[str, List[Dict[str, Any]]] = {slug: [] for slug in all_team_slugs()}
    total_count = 0

    for team_block in raw.get("injuries") or []:
        slug = resolve_team_slug(team_block.get("id")) or resolve_team_slug(team_block.get("displayName"))
        if not slug:
            continue
        entries: List[Dict[str, Any]] = []
        for item in team_block.get("injuries") or []:
            ath = item.get("athlete") or {}
            details = item.get("details") or {}
            itype = item.get("type") or {}
            short_comment = str(item.get("shortComment") or "").strip()
            long_comment = str(item.get("longComment") or "").strip()
            raw_status = str(item.get("status") or "").strip()
            norm_status = normalize_espn_injury_status(
                raw_status,
                comment=short_comment or long_comment,
                type_name=str(itype.get("name") or ""),
            )
            body_part = " ".join(
                p for p in [str(details.get("side") or ""), str(details.get("type") or ""), str(details.get("detail") or "")] if p
            ).strip()
            note = short_comment or body_part or long_comment

            entries.append(
                {
                    "player_id": _extract_athlete_id(ath),
                    "name": str(ath.get("displayName") or "").strip(),
                    "team_id": slug,
                    "position": str((ath.get("position") or {}).get("abbreviation") or ""),
                    "injury_status": norm_status,
                    "raw_status": raw_status,
                    "injury_note": note,
                    "body_part": body_part,
                    "return_date": details.get("returnDate"),
                    "updated_at": str(item.get("date") or _utc_now_iso()),
                }
            )
        by_team[slug] = entries
        total_count += len(entries)

    now_iso = _utc_now_iso()
    return {
        "schema_version": 1,
        "season": int(season),
        "as_of_date": now_iso[:10],
        "updated_at": now_iso,
        "source": "espn_nba_injuries",
        "team_count": len(by_team),
        "total_injuries": total_count,
        "teams": by_team,
    }


def fetch_standings(
    season: int = 2027,
    *,
    timeout: int = 20,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Fetch & normalize NBA standings (W-L, conference rank, streak, point diff) for all 30 teams."""
    raw = _get_json(ESPN_STANDINGS_URL, timeout=timeout, session=session)
    tmap = load_team_map()
    teams_out: Dict[str, Dict[str, Any]] = {}

    for child in raw.get("children") or []:
        conf_name = str(child.get("name") or "")
        conf = "East" if "east" in conf_name.lower() else ("West" if "west" in conf_name.lower() else "")
        entries = (child.get("standings") or {}).get("entries") or []
        for entry in entries:
            t_obj = entry.get("team") or {}
            slug = resolve_team_slug(t_obj.get("abbreviation")) or resolve_team_slug(t_obj.get("id"))
            if not slug:
                continue
            stats_val = {s.get("name"): s.get("value") for s in (entry.get("stats") or [])}
            stats_disp = {s.get("name"): s.get("displayValue") for s in (entry.get("stats") or [])}

            wins = _safe_int(stats_val.get("wins"), 0)
            losses = _safe_int(stats_val.get("losses"), 0)
            gp = wins + losses
            win_pct = round(wins / gp, 4) if gp > 0 else 0.0
            conf_rank = _safe_int(stats_val.get("playoffSeed"), 0)
            info = tmap[slug]

            teams_out[slug] = {
                "team_id": slug,
                "name": info["name"],
                "abbr": info["abbr"],
                "conf": conf or info["conf"],
                "div": info["div"],
                "wins": wins,
                "losses": losses,
                "gp": gp,
                "win_pct": win_pct,
                "conf_rank": conf_rank,
                "games_behind": _safe_float(stats_val.get("gamesBehind"), 0.0),
                "streak": str(stats_disp.get("streak") or ""),
                "ppg": round(_safe_float(stats_val.get("avgPointsFor"), 0.0), 2),
                "opp_ppg": round(_safe_float(stats_val.get("avgPointsAgainst"), 0.0), 2),
                "point_diff": round(_safe_float(stats_val.get("differential"), 0.0), 2),
                "home_record": str(stats_disp.get("Home") or ""),
                "away_record": str(stats_disp.get("Road") or ""),
                "last10_record": str(stats_disp.get("Last Ten Games") or ""),
            }

    # Ensure deterministic conf_rank (1..15) in each conference if any rank is 0
    for conf in ("East", "West"):
        conf_list = [r for r in teams_out.values() if r["conf"] == conf]
        if any(r["conf_rank"] <= 0 for r in conf_list):
            conf_list.sort(key=lambda r: (r["win_pct"], r["wins"], r["point_diff"]), reverse=True)
            for idx, row in enumerate(conf_list, start=1):
                if row["conf_rank"] <= 0:
                    row["conf_rank"] = idx

    now_iso = _utc_now_iso()
    return {
        "schema_version": 1,
        "season": int(season),
        "as_of_date": now_iso[:10],
        "updated_at": now_iso,
        "source": "espn_nba_standings",
        "team_count": len(teams_out),
        "teams": dict(sorted(teams_out.items())),
    }
