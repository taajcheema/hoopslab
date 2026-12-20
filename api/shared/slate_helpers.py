"""Shared dynamic rest/B2B, enrichment lookup, and pre-tip override helpers.

Used by both `api/app/routers/predictions.py` and `pipelines/shared/pretip_freeze.py`
so live API serving and pre-tip freezing share one exact zero-skew implementation.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from api.shared.contracts import SteamSignal

_ET_TZ = ZoneInfo("America/New_York")


def current_nba_date_et() -> str:
    """Return today's NBA slate date (`YYYY-MM-DD`) in US Eastern Time."""
    return datetime.now(_ET_TZ).strftime("%Y-%m-%d")


def nba_game_date_et(iso_or_date: Optional[str], fallback: Optional[str] = None) -> str:
    """Convert an ISO UTC tipoff timestamp to its US Eastern NBA game date (`YYYY-MM-DD`)."""
    fb = fallback if fallback is not None else current_nba_date_et()
    s = str(iso_or_date or "").strip()
    if not s:
        return fb
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return s
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(_ET_TZ).strftime("%Y-%m-%d")
    except ValueError:
        return s[:10] if len(s) >= 10 else fb


def _parse_iso_date(val: Any) -> Optional[date]:
    s = str(val or "").strip()
    if len(s) < 10:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def compute_dynamic_rest_days(
    team_profile: Dict[str, Any],
    game_date: str,
    *,
    default_rest: int = 2,
) -> Tuple[int, bool]:
    """Compute true `(rest_days, is_b2b)` strictly from `(game_date - prev_game_date).days - 1`, clamped `[0, 7]`.

    Uses `last_game_date`, `recent_game_dates`, and any prior un-ingested games in `upcoming_schedule`
    strictly before `game_date`. Never falls back to stale prior-day `is_b2b_live`.
    """
    target_d = _parse_iso_date(game_date)
    if target_d is None:
        return default_rest, False

    prior_dates: List[date] = []
    lgd = _parse_iso_date(team_profile.get("last_game_date"))
    if lgd is not None and lgd < target_d:
        prior_dates.append(lgd)

    for raw_d in team_profile.get("recent_game_dates") or []:
        pd_val = _parse_iso_date(raw_d)
        if pd_val is not None and pd_val < target_d:
            prior_dates.append(pd_val)

    for sched_item in team_profile.get("upcoming_schedule") or []:
        if not isinstance(sched_item, dict):
            continue
        sd = _parse_iso_date(sched_item.get("game_date"))
        if sd is not None and sd < target_d:
            prior_dates.append(sd)

    if not prior_dates:
        return default_rest, False

    prev_d = max(prior_dates)
    rest_days = max(0, min(7, (target_d - prev_d).days - 1))
    return rest_days, (rest_days == 0)


def find_enrichment_for_game(
    enrichment_payload: Optional[Dict[str, Any]],
    event_id: str,
    home_team: str,
    away_team: str,
    game_date: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Lookup a game's ESPN summary enrichment by `event_id` or `(home_team, away_team, game_date)`."""
    if not isinstance(enrichment_payload, dict):
        return None
    games_obj = enrichment_payload.get("games")
    if isinstance(games_obj, dict) and event_id and str(event_id) in games_obj:
        rec = games_obj[str(event_id)]
        if isinstance(rec, dict):
            return rec

    candidates: List[Dict[str, Any]] = []
    if isinstance(games_obj, dict):
        candidates = [v for v in games_obj.values() if isinstance(v, dict)]
    elif isinstance(games_obj, list):
        candidates = [v for v in games_obj if isinstance(v, dict)]
    elif isinstance(enrichment_payload.get("games_list"), list):
        candidates = [v for v in enrichment_payload["games_list"] if isinstance(v, dict)]

    fallback_match: Optional[Dict[str, Any]] = None
    for rec in candidates:
        if str(rec.get("event_id") or "") == str(event_id) and event_id:
            return rec
        if rec.get("home_team") == home_team and rec.get("away_team") == away_team:
            if game_date and str(rec.get("game_date") or "")[:10] == str(game_date)[:10]:
                return rec
            fallback_match = rec
    return fallback_match


def find_pretip_record_for_game(
    pretip_payload: Optional[Dict[str, Any]],
    event_id: str,
    home_team: str,
    away_team: str,
) -> Optional[Dict[str, Any]]:
    """Lookup an immutable frozen pre-tip record by `event_id` or `(home_team, away_team)`."""
    if not isinstance(pretip_payload, dict):
        return None
    games_obj = pretip_payload.get("games")
    if isinstance(games_obj, dict):
        if event_id and str(event_id) in games_obj and isinstance(games_obj[str(event_id)], dict):
            return games_obj[str(event_id)]
        for rec in games_obj.values():
            if isinstance(rec, dict) and rec.get("home_team") == home_team and rec.get("away_team") == away_team:
                return rec
    elif isinstance(games_obj, list):
        for rec in games_obj:
            if not isinstance(rec, dict):
                continue
            if event_id and str(rec.get("event_id") or "") == str(event_id):
                return rec
            if rec.get("home_team") == home_team and rec.get("away_team") == away_team:
                return rec
    return None


def extract_game_injury_overrides(
    team_id: str,
    team_profile: Dict[str, Any],
    enrichment_game: Optional[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """Return `(extra_out_players, active_override_players)` for one team from game enrichment.

    - `active_override_players`: players confirmed starting or active in game boxscore who are
      marked injured/Out on `team_profile['roster']` (clears stale league-wide Out tags!).
    - `extra_out_players`: players marked Out in game-specific report who are NOT confirmed active
      and NOT already Out on `team_profile['roster']`.
    """
    if not isinstance(enrichment_game, dict):
        return [], []

    roster = team_profile.get("roster") or []
    roster_status_by_id: Dict[str, str] = {}
    roster_status_by_name: Dict[str, str] = {}
    for p in roster:
        if isinstance(p, dict):
            pid = str(p.get("player_id") or "").strip()
            name = str(p.get("name") or "").strip().lower()
            st = str(p.get("injury_status") or "Active")
        else:
            pid = str(getattr(p, "player_id", "") or "").strip()
            name = str(getattr(p, "name", "") or "").strip().lower()
            st = str(getattr(p, "injury_status", "Active") or "Active")
        if pid:
            roster_status_by_id[pid] = st
        if name:
            roster_status_by_name[name] = st

    eff_team = (enrichment_game.get("effective_injuries") or {}).get(team_id)
    active_ids: set[str] = set()
    active_names: set[str] = set()
    active_override_players: List[str] = []
    seen_active_ov: set[str] = set()

    def _register_active(pid: str, name: str) -> None:
        if pid:
            active_ids.add(pid)
        if name:
            active_names.add(name.lower())
        cur_st = roster_status_by_id.get(pid) or roster_status_by_name.get(name.lower())
        if cur_st and cur_st != "Active":
            tok = name or pid
            if tok and tok.lower() not in seen_active_ov:
                seen_active_ov.add(tok.lower())
                active_override_players.append(tok)

    if isinstance(eff_team, dict):
        for p in (eff_team.get("confirmed_starters") or []) + (eff_team.get("confirmed_active") or []):
            if isinstance(p, dict):
                _register_active(str(p.get("player_id") or "").strip(), str(p.get("name") or "").strip())
        for ov in eff_team.get("active_overrides") or []:
            if isinstance(ov, dict):
                _register_active(str(ov.get("player_id") or "").strip(), str(ov.get("name") or "").strip())
    else:
        for p in (enrichment_game.get("starters") or {}).get(team_id) or []:
            if isinstance(p, dict) and not p.get("did_not_play"):
                _register_active(str(p.get("player_id") or "").strip(), str(p.get("name") or "").strip())
        for p in (enrichment_game.get("boxscore_players") or {}).get(team_id) or []:
            if isinstance(p, dict) and not p.get("did_not_play"):
                if p.get("starter") or p.get("active") or float(p.get("minutes") or 0.0) > 0.0:
                    _register_active(str(p.get("player_id") or "").strip(), str(p.get("name") or "").strip())

    extra_out_players: List[str] = []
    seen_out: set[str] = set()
    raw_eff_list = (
        eff_team.get("effective_injuries")
        if isinstance(eff_team, dict)
        else ((enrichment_game.get("game_injuries") or {}).get(team_id) or [])
    )
    for inj in raw_eff_list or []:
        if not isinstance(inj, dict):
            continue
        if str(inj.get("injury_status") or "") != "Out":
            continue
        pid = str(inj.get("player_id") or "").strip()
        name = str(inj.get("name") or "").strip()
        if (pid and pid in active_ids) or (name and name.lower() in active_names):
            continue
        cur_st = roster_status_by_id.get(pid) or roster_status_by_name.get(name.lower())
        if cur_st == "Out":
            continue
        tok = name or pid
        if tok and tok.lower() not in seen_out:
            seen_out.add(tok.lower())
            extra_out_players.append(tok)

    return extra_out_players, active_override_players


def extract_dk_fields(
    source_game: Optional[Dict[str, Any]],
    *,
    prefer_pretip: bool = True,
) -> Dict[str, Optional[float]]:
    """Extract normalized DraftKings open/close spread (HoopsLab home-margin sign) & de-vigged prob."""
    empty: Dict[str, Optional[float]] = {
        "dk_open_spread": None,
        "dk_close_spread": None,
        "dk_implied_home_prob": None,
    }
    if not isinstance(source_game, dict):
        return empty

    if isinstance(source_game.get("draftkings"), dict):
        dk = source_game["draftkings"]
        if not dk.get("available"):
            return empty
        return {
            "dk_open_spread": dk.get("open_spread_home"),
            "dk_close_spread": dk.get("close_spread_home"),
            "dk_implied_home_prob": dk.get("close_implied_home_prob"),
        }

    odds = (
        (source_game.get("pretip_odds") if prefer_pretip else None)
        or source_game.get("odds")
        or {}
    )
    if not isinstance(odds, dict) or not odds.get("available"):
        return empty
    return {
        "dk_open_spread": odds.get("open_home_team_spread"),
        "dk_close_spread": odds.get("home_team_spread"),
        "dk_implied_home_prob": odds.get("implied_home_prob"),
    }


def build_locked_steam_signal(kalshi_block: Optional[Dict[str, Any]]) -> Optional[SteamSignal]:
    """Construct a pre-tip locked `SteamSignal` from a frozen `pretip/{date}.json` Kalshi block."""
    if not isinstance(kalshi_block, dict) or not kalshi_block.get("available"):
        return None
    p_pre = kalshi_block.get("pretip_home_prob")
    if p_pre is None:
        return None
    return SteamSignal(
        has_alert=bool(kalshi_block.get("has_alert", False)),
        severity=str(kalshi_block.get("severity") or "none"),  # type: ignore[arg-type]
        market_home_prob=float(p_pre),
        opening_home_prob=(
            float(kalshi_block["opening_home_prob"])
            if kalshi_block.get("opening_home_prob") is not None
            else float(p_pre)
        ),
        delta_pp=(
            float(kalshi_block["delta_pp"]) if kalshi_block.get("delta_pp") is not None else 0.0
        ),
        snapshots_count=int(kalshi_block.get("snapshots_count", 1) or 1),
        ticker=kalshi_block.get("ticker"),
        updated_at=kalshi_block.get("updated_at"),
    )
