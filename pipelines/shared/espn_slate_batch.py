"""Fault-tolerant batch slate enrichment and effective game-injury override resolver.

Re-exported by `pipelines.shared.espn_live_enrichment` so callers import
`fetch_slate_enrichment` and `resolve_effective_game_injuries` from one place.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import requests

from pipelines.shared.espn_nba import nba_game_date_et, normalize_espn_injury_status

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _write_json_atomic(payload: Dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    tmp_path.replace(dest)
    return dest


def resolve_effective_game_injuries(
    team_slug: str,
    league_injuries: Optional[Sequence[Dict[str, Any]]] = None,
    enrichment_game: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Merge league-wide & game-specific injuries; confirmed starters/active players override stale Out tags."""
    eg = enrichment_game or {}
    starters_raw = list((eg.get("starters") or {}).get(team_slug) or [])
    box_raw = list((eg.get("boxscore_players") or {}).get(team_slug) or [])
    dnp_raw = list((eg.get("inactive_dnp") or {}).get(team_slug) or [])
    game_inj_raw = list((eg.get("game_injuries") or {}).get(team_slug) or [])

    confirmed_starters: List[Dict[str, Any]] = []
    confirmed_active: List[Dict[str, Any]] = []
    starter_ids: set[str] = set()
    starter_names: set[str] = set()
    active_ids: set[str] = set()
    active_names: set[str] = set()
    seen_active: set[str] = set()

    for p in starters_raw:
        if not isinstance(p, dict) or bool(p.get("did_not_play", False)):
            continue
        pid = str(p.get("player_id") or "").strip()
        name = str(p.get("name") or "").strip()
        if not pid and not name:
            continue
        if pid:
            starter_ids.add(pid)
            active_ids.add(pid)
        if name:
            starter_names.add(name.lower())
            active_names.add(name.lower())
        rec = {"player_id": pid, "name": name, "position": str(p.get("position") or ""), "starter": True}
        confirmed_starters.append(rec)
        key = pid or name.lower()
        if key not in seen_active:
            seen_active.add(key)
            confirmed_active.append(rec)

    for p in box_raw:
        if not isinstance(p, dict) or bool(p.get("did_not_play", False)):
            continue
        played = bool(p.get("starter", False)) or bool(p.get("active", False)) or float(p.get("minutes") or 0.0) > 0.0
        if not played:
            continue
        pid = str(p.get("player_id") or "").strip()
        name = str(p.get("name") or "").strip()
        if not pid and not name:
            continue
        if pid:
            active_ids.add(pid)
        if name:
            active_names.add(name.lower())
        key = pid or name.lower()
        if key not in seen_active:
            seen_active.add(key)
            confirmed_active.append(
                {
                    "player_id": pid,
                    "name": name,
                    "position": str(p.get("position") or ""),
                    "starter": bool(p.get("starter", False)),
                }
            )

    merged: Dict[str, Dict[str, Any]] = {}
    name_to_key: Dict[str, str] = {}
    league_status_by_key: Dict[str, str] = {}

    def _upsert(item: Dict[str, Any], source_tag: str) -> str:
        pid = str(item.get("player_id") or "").strip()
        name = str(item.get("name") or "").strip()
        nlow = name.lower()
        key = pid if (pid and pid in merged) else (name_to_key.get(nlow) or pid or nlow)
        if not key:
            return ""
        status = normalize_espn_injury_status(
            item.get("injury_status") or item.get("raw_status"),
            comment=str(item.get("injury_note") or ""),
        )
        prev = merged.get(key)
        entry = dict(prev or {})
        entry.update(
            {
                "player_id": pid or entry.get("player_id", ""),
                "name": name or entry.get("name", ""),
                "team_id": team_slug,
                "position": str(item.get("position") or entry.get("position") or ""),
                "injury_status": status,
                "injury_note": item.get("injury_note") or entry.get("injury_note") or "",
                "source": source_tag,
            }
        )
        if item.get("updated_at"):
            entry["updated_at"] = item["updated_at"]
        merged[key] = entry
        if nlow:
            name_to_key[nlow] = key
        return key

    for item in league_injuries or []:
        if isinstance(item, dict):
            k = _upsert(item, "espn_league_injuries")
            if k:
                league_status_by_key[k] = merged[k]["injury_status"]

    late_scratches: List[Dict[str, Any]] = []
    for item in game_inj_raw:
        if isinstance(item, dict):
            k = _upsert(item, "espn_game_summary")
            if k and merged[k]["injury_status"] == "Out" and league_status_by_key.get(k) != "Out":
                late_scratches.append(
                    {
                        "player_id": merged[k]["player_id"],
                        "name": merged[k]["name"],
                        "previous_status": league_status_by_key.get(k, "Active"),
                    }
                )

    for p in dnp_raw:
        if not isinstance(p, dict):
            continue
        reason = str(p.get("dnp_reason") or "").strip()
        if not reason or "coach" in reason.lower():
            continue
        pid = str(p.get("player_id") or "").strip()
        name = str(p.get("name") or "").strip()
        if (pid and pid in active_ids) or (name and name.lower() in active_names):
            continue
        k = _upsert(
            {
                "player_id": pid,
                "name": name,
                "position": p.get("position", ""),
                "injury_status": "Out",
                "injury_note": f"DNP: {reason}",
            },
            "espn_boxscore_dnp",
        )
        if k and league_status_by_key.get(k) != "Out":
            late_scratches.append(
                {
                    "player_id": merged[k]["player_id"],
                    "name": merged[k]["name"],
                    "previous_status": league_status_by_key.get(k, "Active"),
                }
            )

    effective_injuries: List[Dict[str, Any]] = []
    active_overrides: List[Dict[str, Any]] = []
    for entry in merged.values():
        pid = str(entry.get("player_id") or "").strip()
        nlow = str(entry.get("name") or "").strip().lower()
        is_starter = (bool(pid) and pid in starter_ids) or (bool(nlow) and nlow in starter_names)
        is_active = is_starter or (bool(pid) and pid in active_ids) or (bool(nlow) and nlow in active_names)
        if is_active:
            if entry["injury_status"] != "Active":
                active_overrides.append(
                    {
                        "player_id": pid,
                        "name": entry.get("name", ""),
                        "previous_status": entry["injury_status"],
                        "reason": "confirmed_starter" if is_starter else "boxscore_active",
                    }
                )
            continue
        if entry["injury_status"] != "Active":
            effective_injuries.append(entry)

    cleared_names = {a["name"].lower() for a in active_overrides if a.get("name")}
    cleared_ids = {a["player_id"] for a in active_overrides if a.get("player_id")}
    late_scratches = [
        s
        for s in late_scratches
        if not (
            (s.get("player_id") and s["player_id"] in cleared_ids)
            or (s.get("name") and s["name"].lower() in cleared_names)
        )
    ]

    return {
        "team_id": team_slug,
        "effective_injuries": effective_injuries,
        "out_players": [e["name"] for e in effective_injuries if e["injury_status"] == "Out" and e.get("name")],
        "confirmed_starters": confirmed_starters,
        "confirmed_active": confirmed_active,
        "active_overrides": active_overrides,
        "late_scratches": late_scratches,
    }


def merge_pretip_preservation(fresh: Dict[str, Any], prev: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Preserve pre-tip odds/starters/injuries when a game transitions from `pre` to `in`/`post`."""
    merged = dict(fresh)
    state = str(merged.get("state") or "pre").lower()
    prev_state = str((prev or {}).get("state") or "").lower()

    if state == "pre":
        odds = dict(merged.get("odds") or {})
        prev_odds = (prev or {}).get("pretip_odds") or (prev or {}).get("odds") or {}
        if prev_odds.get("available"):
            for open_k in (
                "open_home_team_spread",
                "open_spread_espn_home_line",
                "open_over_under",
                "open_home_moneyline",
                "open_away_moneyline",
                "open_implied_home_prob",
                "open_implied_away_prob",
            ):
                if odds.get(open_k) is None and prev_odds.get(open_k) is not None:
                    odds[open_k] = prev_odds[open_k]
        merged["odds"] = odds
        merged["pretip_odds"] = odds
        merged["pretip_starters"] = merged.get("starters") or {}
        merged["pretip_game_injuries"] = merged.get("game_injuries") or {}
        merged["pretip_captured_at"] = merged.get("fetched_at") or _utc_now_iso()
        return merged

    prev_pretip_odds = (prev or {}).get("pretip_odds") or (
        (prev or {}).get("odds") if prev_state == "pre" else None
    )
    if isinstance(prev_pretip_odds, dict) and prev_pretip_odds.get("available"):
        merged["live_odds"] = merged.get("odds") or {"available": False}
        merged["odds"] = prev_pretip_odds
        merged["pretip_odds"] = prev_pretip_odds
    else:
        merged["pretip_odds"] = merged.get("odds") or {"available": False}

    prev_pretip_starters = (prev or {}).get("pretip_starters") or (
        (prev or {}).get("starters") if prev_state == "pre" else None
    )
    has_prev_starters = isinstance(prev_pretip_starters, dict) and any(prev_pretip_starters.values())
    merged["pretip_starters"] = prev_pretip_starters if has_prev_starters else (merged.get("starters") or {})

    prev_pretip_inj = (prev or {}).get("pretip_game_injuries") or (
        (prev or {}).get("game_injuries") if prev_state == "pre" else None
    )
    merged["pretip_game_injuries"] = (
        prev_pretip_inj if isinstance(prev_pretip_inj, dict) else (merged.get("game_injuries") or {})
    )
    merged["pretip_captured_at"] = (prev or {}).get("pretip_captured_at") or (
        (prev or {}).get("fetched_at") if prev_state == "pre" else None
    )
    return merged


def run_slate_enrichment_batch(
    games: Any,
    fetcher: Callable[..., Dict[str, Any]],
    offline_fallback_fn: Callable[[str, Exception], Dict[str, Any]],
    *,
    session: Optional[requests.Session] = None,
    season: int = 2027,
    output_path: Optional[Path] = None,
    existing_payload: Optional[Dict[str, Any]] = None,
    league_injuries: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    timeout: int = 8,
    force_refresh: bool = True,
    write_file: bool = True,
) -> Dict[str, Any]:
    """Execute fault-tolerant batch enrichment over scoreboard games and persist atomically."""
    dest = output_path or (SNAPSHOTS_DIR / str(int(season)) / "latest_slate_enrichment.json")
    if isinstance(games, dict) and isinstance(games.get("games"), list):
        slate_date_hint = str(games.get("date") or "")
        game_items: Sequence[Any] = games["games"]
    else:
        slate_date_hint = ""
        game_items = list(games or [])

    prev_map: Dict[str, Dict[str, Any]] = {}
    if existing_payload is None and dest.is_file():
        try:
            existing_payload = json.loads(dest.read_text(encoding="utf-8"))
        except Exception:
            existing_payload = None
    if isinstance(existing_payload, dict):
        raw_prev = existing_payload.get("games")
        if isinstance(raw_prev, dict):
            prev_map = {str(k): v for k, v in raw_prev.items() if isinstance(v, dict)}
        elif isinstance(raw_prev, list):
            prev_map = {str(v.get("event_id")): v for v in raw_prev if isinstance(v, dict) and v.get("event_id")}

    client = session or requests.Session()
    enriched_by_id: Dict[str, Dict[str, Any]] = {}
    ordered_games: List[Dict[str, Any]] = []
    ok_count = 0

    for item in game_items:
        eid = str(item.get("event_id") or item.get("id") or "").strip() if isinstance(item, dict) else str(item).strip()
        if not eid:
            continue
        prev = prev_map.get(eid)
        try:
            fresh = fetcher(
                eid,
                timeout=timeout,
                ttl_seconds=0.0 if force_refresh else 30.0,
                force_refresh=force_refresh,
                session=client,
            )
        except Exception as exc:
            logger.warning("Batch enrichment unexpected error for event %s: %s", eid, exc)
            fresh = offline_fallback_fn(eid, exc)

        if not fresh.get("ok") and prev is not None:
            record = {**prev, "stale_cache": True, "fetch_error": fresh.get("error")}
        else:
            record = merge_pretip_preservation(fresh, prev)
            if record.get("ok"):
                ok_count += 1

        home_slug = record.get("home_team")
        away_slug = record.get("away_team")
        if isinstance(item, dict):
            home_slug = home_slug or (item.get("home") or {}).get("team_id") or item.get("home_team")
            away_slug = away_slug or (item.get("away") or {}).get("team_id") or item.get("away_team")
            if not record.get("game_date"):
                record["game_date"] = nba_game_date_et(
                    item.get("start_time") or item.get("game_date"), fallback=slate_date_hint
                )
        eff_map: Dict[str, Dict[str, Any]] = {}
        for slug in [s for s in (home_slug, away_slug) if s]:
            eff_map[str(slug)] = resolve_effective_game_injuries(
                str(slug),
                league_injuries=(league_injuries or {}).get(str(slug)),
                enrichment_game=record,
            )
        record["effective_injuries"] = eff_map
        enriched_by_id[eid] = record
        ordered_games.append(record)

    dates_seen = [g.get("game_date") for g in ordered_games if g.get("game_date")]
    slate_date = slate_date_hint or (dates_seen[0] if dates_seen else nba_game_date_et(_utc_now_iso()))
    payload: Dict[str, Any] = {
        "schema_version": 2,
        "season": int(season),
        "date": slate_date,
        "updated_at": _utc_now_iso(),
        "source": "espn_nba_summary_batch",
        "games_count": len(ordered_games),
        "ok_count": ok_count,
        "games": enriched_by_id,
        "games_list": ordered_games,
    }
    if write_file:
        _write_json_atomic(payload, dest)
    return payload
