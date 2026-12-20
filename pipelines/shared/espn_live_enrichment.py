"""Cached, fault-tolerant ESPN NBA live summary enrichment collector.

Parses `https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={gid}`
into per-game live enrichment mapped to HoopsLab's 30 canonical team slugs:
  - Confirmed pre-tip/live starters, boxscore players, inactive/DNP lists, & game injuries
  - Game-specific DraftKings closing/live spread, O/U, & de-vigged moneyline probabilities
  - Live on-court 5-man player IDs reconstructed from starters + substitution plays
  - Official NBA timeouts remaining (7 reg, <=4 Q4, <=2 <=3:00 Q4, 2/OT, Challenge refunds)
  - Latest ESPN live `winprobability` point for comparison
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

from pipelines.shared.espn_nba import (
    ESPN_SUMMARY_URL,
    HTTP_HEADERS,
    fetch_scoreboard,
    nba_game_date_et,
    normalize_espn_injury_status,
)
from pipelines.shared.espn_slate_batch import (
    SNAPSHOTS_DIR,
    merge_pretip_preservation,
    resolve_effective_game_injuries,
    run_slate_enrichment_batch,
)
from pipelines.shared.team_map import resolve_team_slug

logger = logging.getLogger(__name__)

_ATHLETE_ID_RE = re.compile(r"/id/(\d+)")
_LINE_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_SUB_TEXT_RE = re.compile(r"^(.+?)\s+enters the game for\s+(.+?)\.?$", re.IGNORECASE)
_NAT_TV_PATTERNS = (
    re.compile(r"\bespn\b|\bespn\s*2\b|\bespn\+", re.IGNORECASE),
    re.compile(r"\babc\b", re.IGNORECASE),
    re.compile(r"\btnt\b|\btrutv\b", re.IGNORECASE),
    re.compile(r"\bnba\s*tv\b|\bnbatv\b", re.IGNORECASE),
    re.compile(r"\bpeacock\b", re.IGNORECASE),
    re.compile(r"\bprime\s*video\b|\bamazon\s*prime\b", re.IGNORECASE),
    re.compile(r"\bnbc\b(?!\s+sports)", re.IGNORECASE),
)
_SUMMARY_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or val in ("", "--"):
        return default
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    s = str(val).strip()
    if s.upper() in {"EVEN", "EV", "PK", "PICK"}:
        return 100.0 if s.upper() in {"EVEN", "EV"} else 0.0
    m = _LINE_NUM_RE.search(s)
    return float(m.group(0)) if m else default

def _safe_int(val: Any, default: int = 0) -> int:
    f = _safe_float(val, None)
    return int(round(f)) if f is not None else default

def _parse_clock_seconds(display_clock: str, period: int = 1) -> float:
    txt = str(display_clock or "").strip()
    if not txt:
        return 720.0 if period <= 4 else 300.0
    try:
        if ":" in txt:
            m_s, s_s = txt.split(":", 1)
            return max(0.0, float(m_s) * 60.0 + float(s_s))
        return max(0.0, float(txt))
    except ValueError:
        return 0.0

def _parse_ma(val: Any) -> Tuple[int, int]:
    parts = str(val or "0-0").split("-")
    return (_safe_int(parts[0]), _safe_int(parts[1])) if len(parts) == 2 else (0, 0)

def _extract_athlete_id(athlete: Dict[str, Any]) -> str:
    if athlete.get("id") is not None and str(athlete["id"]).strip():
        return str(athlete["id"]).strip()
    for link in athlete.get("links") or []:
        if m := _ATHLETE_ID_RE.search(str(link.get("href") or "")):
            return m.group(1)
    return ""

def american_odds_to_raw_prob(odds: Optional[float]) -> Optional[float]:
    """Convert American moneyline odds (e.g. -249, +205) to raw implied probability."""
    if odds is None or odds == 0.0:
        return None
    return ((-odds) / (-odds + 100.0)) if odds < 0.0 else (100.0 / (odds + 100.0))


def de_vig_american_moneylines(
    home_ml: Optional[float], away_ml: Optional[float]
) -> Dict[str, Optional[float]]:
    """Convert home/away American moneylines to exact sum-to-1.0 de-vigged probabilities."""
    p_h_raw, p_a_raw = american_odds_to_raw_prob(home_ml), american_odds_to_raw_prob(away_ml)
    if p_h_raw is None or p_a_raw is None or (p_h_raw + p_a_raw) <= 1e-9:
        return {
            "raw_home_prob": round(p_h_raw, 6) if p_h_raw is not None else None,
            "raw_away_prob": round(p_a_raw, 6) if p_a_raw is not None else None,
            "implied_home_prob": None, "implied_away_prob": None, "vig_pct": None,
        }
    tot = p_h_raw + p_a_raw
    p_h = p_h_raw / tot
    return {
        "raw_home_prob": round(p_h_raw, 6), "raw_away_prob": round(p_a_raw, 6),
        "implied_home_prob": round(p_h, 6), "implied_away_prob": round(1.0 - p_h, 6),
        "vig_pct": round((tot - 1.0) * 100.0, 3),
    }


def _select_pickcenter_entry(pickcenter: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for entry in pickcenter:
        prov = entry.get("provider") or {}
        if str(prov.get("id") or "") == "100" or "draftkings" in str(prov.get("name") or "").lower():
            return entry
    return pickcenter[0] if pickcenter else None


def parse_pickcenter_odds(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Parse DraftKings (or primary provider) spread, O/U, and de-vigged ML probabilities."""
    pc = _select_pickcenter_entry(raw.get("pickcenter") or [])
    if not pc:
        return {"available": False, "provider": None}
    prov = pc.get("provider") or {}
    h_o, a_o = pc.get("homeTeamOdds") or {}, pc.get("awayTeamOdds") or {}
    ml, ps, tot = pc.get("moneyline") or {}, pc.get("pointSpread") or {}, pc.get("total") or {}
    _g = lambda d, k1, k2, k3: ((d.get(k1) or {}).get(k2) or {}).get(k3)
    sp_e = _safe_float(pc.get("spread"))
    sp_e = _safe_float(_g(ps, "home", "close", "line")) if sp_e is None else sp_e
    op_sp = _safe_float(_g(ps, "home", "open", "line"))
    h_ml = _safe_float(h_o.get("moneyLine"))
    h_ml = _safe_float(_g(ml, "home", "close", "odds")) if h_ml is None else h_ml
    a_ml = _safe_float(a_o.get("moneyLine"))
    a_ml = _safe_float(_g(ml, "away", "close", "odds")) if a_ml is None else a_ml
    op_h_ml, op_a_ml = _safe_float(_g(ml, "home", "open", "odds")), _safe_float(_g(ml, "away", "open", "odds"))
    ou = _safe_float(pc.get("overUnder"))
    ou = _safe_float(_g(tot, "over", "close", "line")) if ou is None else ou
    op_ou = _safe_float(_g(tot, "over", "open", "line"))
    dv, dv_op = de_vig_american_moneylines(h_ml, a_ml), de_vig_american_moneylines(op_h_ml, op_a_ml)
    def _neg_spread(v: Optional[float]) -> Optional[float]:
        if v is None:
            return None
        r = round(-v, 2)
        return 0.0 if abs(r) < 1e-9 else r

    return {
        "available": True, "provider": str(prov.get("name") or "Unknown"),
        "provider_id": str(prov.get("id") or ""), "details": str(pc.get("details") or ""),
        "spread_espn_home_line": sp_e,
        "open_spread_espn_home_line": op_sp,
        "home_team_spread": _neg_spread(sp_e),
        "open_home_team_spread": _neg_spread(op_sp),
        "over_under": ou, "open_over_under": op_ou,
        "over_odds": _safe_float(pc.get("overOdds")), "under_odds": _safe_float(pc.get("underOdds")),
        "home_moneyline": int(round(h_ml)) if h_ml is not None else None,
        "away_moneyline": int(round(a_ml)) if a_ml is not None else None,
        "open_home_moneyline": int(round(op_h_ml)) if op_h_ml is not None else None,
        "open_away_moneyline": int(round(op_a_ml)) if op_a_ml is not None else None,
        **dv, "open_implied_home_prob": dv_op["implied_home_prob"], "open_implied_away_prob": dv_op["implied_away_prob"],
    }


def _parse_header_meta(raw: Dict[str, Any]) -> Dict[str, Any]:
    header = raw.get("header") or {}
    comp = (header.get("competitions") or [{}])[0]
    status_obj = comp.get("status") or {}
    stype = status_obj.get("type") or {}
    st = str(stype.get("state") or "pre").lower()
    state = st if st in {"pre", "in", "post"} else "pre"
    period = _safe_int(status_obj.get("period"), 0)
    plays = raw.get("plays") or []
    if period == 0 and plays:
        period = max(_safe_int((p.get("period") or {}).get("number"), 0) for p in plays[-5:])
    display_clock = str(status_obj.get("displayClock") or "0:00")
    home_slug = away_slug = None
    home_score = away_score = 0
    tid_map: Dict[str, str] = {}
    for c in comp.get("competitors") or []:
        t = c.get("team") or {}
        slug = resolve_team_slug(t.get("abbreviation")) or resolve_team_slug(t.get("id"))
        if not slug:
            continue
        if t.get("id") is not None:
            tid_map[str(t["id"])] = slug
        if c.get("homeAway") == "home": home_slug, home_score = slug, _safe_int(c.get("score"))
        elif c.get("homeAway") == "away": away_slug, away_score = slug, _safe_int(c.get("score"))
    ev_date = str(comp.get("date") or header.get("date") or "")
    return {
        "game_date": nba_game_date_et(ev_date), "start_time": ev_date,
        "state": state, "completed": bool(stype.get("completed", False)), "period": period,
        "display_clock": display_clock, "clock_seconds": round(_parse_clock_seconds(display_clock, period or 1), 1),
        "status_detail": str(stype.get("shortDetail") or stype.get("detail") or ""),
        "neutral_site": bool(comp.get("neutralSite", False)), "home_team": home_slug, "away_team": away_slug,
        "home_score": home_score, "away_score": away_score, "team_id_to_slug": tid_map,
    }


def _is_national_network_name(name: str) -> bool:
    txt = str(name or "").strip()
    if not txt or "league pass" in txt.lower():
        return False
    return any(pat.search(txt) for pat in _NAT_TV_PATTERNS)


def parse_broadcasts(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Extract ordered broadcast network names and `is_national_tv` from ESPN summary JSON."""
    header = raw.get("header") or {}
    comp = (header.get("competitions") or [{}])[0]
    sources: List[Dict[str, Any]] = []
    for key in ("broadcasts", "geoBroadcasts"):
        for item in comp.get(key) or []:
            if isinstance(item, dict):
                sources.append(item)
    for item in raw.get("broadcasts") or []:
        if isinstance(item, dict):
            sources.append(item)

    broadcasts: List[str] = []
    national_broadcasts: List[str] = []
    seen: set[str] = set()
    seen_nat: set[str] = set()
    is_nat = False

    for entry in sources:
        names: List[str] = []
        media = entry.get("media") if isinstance(entry.get("media"), dict) else {}
        for cand in (media.get("shortName"), media.get("name"), entry.get("station")):
            if cand and str(cand).strip():
                names.append(str(cand).strip())
        for n in entry.get("names") or []:
            if n and str(n).strip():
                names.append(str(n).strip())

        market = entry.get("market") if isinstance(entry.get("market"), dict) else {}
        flag_nat = bool(entry.get("isNational", False)) or str(market.get("type") or "").strip().lower() == "national"

        for nm in names:
            key_l = nm.lower()
            if key_l not in seen:
                seen.add(key_l)
                broadcasts.append(nm)
            entry_is_nat = _is_national_network_name(nm) or (
                flag_nat and "league pass" not in key_l and "nbc sports" not in key_l
            )
            if entry_is_nat:
                is_nat = True
                if key_l not in seen_nat:
                    seen_nat.add(key_l)
                    national_broadcasts.append(nm)

    return {
        "broadcasts": broadcasts,
        "national_broadcasts": national_broadcasts,
        "is_national_tv": is_nat,
    }


def parse_officials(raw: Dict[str, Any]) -> List[str]:
    """Extract ordered referee crew names from `gameInfo.officials`."""
    game_info = raw.get("gameInfo") or {}
    raw_officials = [o for o in (game_info.get("officials") or []) if isinstance(o, dict)]
    raw_officials.sort(key=lambda o: _safe_int(o.get("order"), 99))
    out: List[str] = []
    seen: set[str] = set()
    for off in raw_officials:
        name = str(off.get("displayName") or off.get("fullName") or "").strip()
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out


def parse_lineups_and_injuries(
    raw: Dict[str, Any], team_id_to_slug: Dict[str, str]
) -> Dict[str, Any]:
    """Extract confirmed starters, boxscore players, inactive/DNP rows, and game injuries."""
    boxscore = raw.get("boxscore") or {}
    players_by_team: Dict[str, List[Dict[str, Any]]] = {}
    starters_by_team: Dict[str, List[Dict[str, Any]]] = {}
    inactive_dnp_by_team: Dict[str, List[Dict[str, Any]]] = {}

    for p_group in boxscore.get("players") or []:
        t_info = p_group.get("team") or {}
        slug = resolve_team_slug(t_info.get("abbreviation")) or resolve_team_slug(t_info.get("id"))
        if not slug:
            continue
        if t_info.get("id") is not None:
            team_id_to_slug[str(t_info["id"])] = slug
        plist, slist, dlist = [], [], []
        for stat_block in p_group.get("statistics") or []:
            keys = stat_block.get("keys") or []
            for ath_row in stat_block.get("athletes") or []:
                ath, kv = ath_row.get("athlete") or {}, dict(zip(keys, ath_row.get("stats") or []))
                fgm, fga = _parse_ma(kv.get("fieldGoalsMade-fieldGoalsAttempted"))
                fg3m, fg3a = _parse_ma(kv.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted"))
                ftm, fta = _parse_ma(kv.get("freeThrowsMade-freeThrowsAttempted"))
                row = {
                    "player_id": _extract_athlete_id(ath), "name": str(ath.get("displayName") or ""),
                    "team_id": slug, "position": str((ath.get("position") or {}).get("abbreviation") or ""),
                    "starter": bool(ath_row.get("starter", False)), "did_not_play": bool(ath_row.get("didNotPlay", False)),
                    "active": bool(ath_row.get("active", False)), "ejected": bool(ath_row.get("ejected", False)),
                    "dnp_reason": str(ath_row.get("reason") or "") if ath_row.get("didNotPlay") else "",
                    "minutes": _safe_float(kv.get("minutes"), 0.0) or 0.0,
                    "pts": _safe_int(kv.get("points")), "reb": _safe_int(kv.get("rebounds")),
                    "orb": _safe_int(kv.get("offensiveRebounds")), "drb": _safe_int(kv.get("defensiveRebounds")),
                    "ast": _safe_int(kv.get("assists")), "stl": _safe_int(kv.get("steals")),
                    "blk": _safe_int(kv.get("blocks")), "tov": _safe_int(kv.get("turnovers")),
                    "pf": _safe_int(kv.get("fouls")), "fgm": fgm, "fga": fga,
                    "fg3m": fg3m, "fg3a": fg3a, "ftm": ftm, "fta": fta,
                    "plus_minus": _safe_float(kv.get("plusMinus"), 0.0) or 0.0,
                }
                plist.append(row)
                if row["starter"]: slist.append(row)
                if row["did_not_play"]: dlist.append(row)
        players_by_team[slug], starters_by_team[slug], inactive_dnp_by_team[slug] = plist, slist, dlist

    injuries_by_team: Dict[str, List[Dict[str, Any]]] = {}
    for block in raw.get("injuries") or []:
        t_info = block.get("team") or {}
        slug = (
            resolve_team_slug(t_info.get("abbreviation"))
            or resolve_team_slug(t_info.get("id"))
            or resolve_team_slug(t_info.get("displayName"))
        )
        if not slug:
            continue
        entries: List[Dict[str, Any]] = []
        for item in block.get("injuries") or []:
            ath, details, itype = item.get("athlete") or {}, item.get("details") or {}, item.get("type") or {}
            sc, lc = str(item.get("shortComment") or "").strip(), str(item.get("longComment") or "").strip()
            raw_st = str(item.get("status") or "").strip()
            body = " ".join(p for p in [str(details.get("side") or ""), str(details.get("type") or ""), str(details.get("detail") or "")] if p).strip()
            entries.append({
                "player_id": _extract_athlete_id(ath), "name": str(ath.get("displayName") or "").strip(),
                "team_id": slug, "position": str((ath.get("position") or {}).get("abbreviation") or ""),
                "injury_status": normalize_espn_injury_status(raw_st, comment=sc or lc, type_name=str(itype.get("name") or "")),
                "raw_status": raw_st, "injury_note": sc or body or lc, "body_part": body,
                "return_date": details.get("returnDate"), "updated_at": str(item.get("date") or _utc_now_iso()),
            })
        injuries_by_team[slug] = entries

    return {
        "players_by_team": players_by_team, "starters_by_team": starters_by_team,
        "inactive_dnp_by_team": inactive_dnp_by_team, "game_injuries_by_team": injuries_by_team,
    }


def _resolve_play_team(play: Dict[str, Any], tid_map: Dict[str, str]) -> Optional[str]:
    t_obj = play.get("team") or {}
    tid = t_obj.get("id")
    if tid is not None and str(tid) in tid_map:
        return tid_map[str(tid)]
    return resolve_team_slug(tid) or resolve_team_slug(t_obj.get("abbreviation"))


def reconstruct_on_court_and_timeouts(
    raw: Dict[str, Any],
    players_by_team: Dict[str, List[Dict[str, Any]]],
    team_id_to_slug: Dict[str, str],
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Reconstruct current 5-man on-court lineups and exact NBA timeouts remaining."""
    slugs = list(dict.fromkeys([s for s in (meta.get("home_team"), meta.get("away_team"), *players_by_team) if s]))
    on_court = {s: {p["player_id"] for p in players_by_team.get(s, []) if p.get("starter") and p.get("player_id")} for s in slugs}
    name_to_pid = {s: {p["name"].strip().lower(): p["player_id"] for p in players_by_team.get(s, []) if p.get("player_id")} for s in slugs}
    pid_info = {s: {p["player_id"]: p for p in players_by_team.get(s, []) if p.get("player_id")} for s in slugs}

    to_rem = {s: 7 for s in slugs}
    to_used = {s: [0, 0, 0, 0] for s in slugs}  # [total, q4, ot, challenges_overturned]
    q4_cap = q4_3m_cap = False
    cur_ot, stage_cap, sub_cnt = 4, 7, 0

    def _advance_stage(p_num: int, clk_s: float) -> None:
        nonlocal q4_cap, q4_3m_cap, cur_ot, stage_cap
        if p_num == 4:
            if not q4_cap:
                for s in slugs: to_rem[s] = min(to_rem[s], 4)
                q4_cap, stage_cap = True, 4
            if clk_s <= 180.0 and not q4_3m_cap:
                for s in slugs: to_rem[s] = min(to_rem[s], 2)
                q4_3m_cap, stage_cap = True, 2
        elif p_num >= 5 and p_num > cur_ot:
            for s in slugs: to_rem[s] = 2
            cur_ot, stage_cap = p_num, 2

    plays = sorted(raw.get("plays") or [], key=lambda p: _safe_int(p.get("sequenceNumber")))
    for play in plays:
        p_num = _safe_int((play.get("period") or {}).get("number"), 1)
        _advance_stage(p_num, _parse_clock_seconds(str((play.get("clock") or {}).get("displayValue") or ""), p_num))
        ptype = play.get("type") or {}
        pid_t, ptxt_t = str(ptype.get("id") or ""), str(ptype.get("text") or "").lower()
        txt, txt_low = str(play.get("text") or ""), str(play.get("text") or "").lower()
        slug = _resolve_play_team(play, team_id_to_slug)
        if not slug or slug not in to_rem:
            continue

        if pid_t == "584" or "substitution" in ptxt_t or "enters the game for" in txt_low:
            parts = play.get("participants") or []
            pin = str(((parts[0].get("athlete") or {}).get("id")) or "").strip() if len(parts) >= 2 else ""
            pout = str(((parts[1].get("athlete") or {}).get("id")) or "").strip() if len(parts) >= 2 else ""
            if (not pin or not pout) and (m := _SUB_TEXT_RE.match(txt.strip())):
                pin = pin or name_to_pid[slug].get(m.group(1).strip().lower(), "")
                pout = pout or name_to_pid[slug].get(m.group(2).strip().lower(), "")
            if pout: on_court[slug].discard(pout)
            if pin:
                on_court[slug].add(pin)
                sub_cnt += 1
        elif pid_t == "215" or "retain their timeout" in txt_low or "retains their timeout" in txt_low:
            to_rem[slug] = min(stage_cap, to_rem[slug] + 1)
            to_used[slug][0] = max(0, to_used[slug][0] - 1)
            if p_num == 4: to_used[slug][1] = max(0, to_used[slug][1] - 1)
            elif p_num >= 5: to_used[slug][2] = max(0, to_used[slug][2] - 1)
            to_used[slug][3] += 1
        elif (
            "official" not in ptxt_t and "official" not in txt_low and "tv timeout" not in txt_low
            and (pid_t in {"16", "17", "18"} or any(k in ptxt_t for k in ("full timeout", "short timeout", "20 sec")) or "full timeout" in txt_low)
        ):
            to_rem[slug] = max(0, to_rem[slug] - 1)
            to_used[slug][0] += 1
            if p_num == 4: to_used[slug][1] += 1
            elif p_num >= 5: to_used[slug][2] += 1

    if meta.get("state") in {"in", "post"} and int(meta.get("period", 0)) >= 4:
        _advance_stage(int(meta["period"]), float(meta.get("clock_seconds", 0.0)))

    on_court_out, timeouts_out = {}, {}
    for s in slugs:
        box_act = sorted(p["player_id"] for p in players_by_team.get(s, []) if p.get("active") and p.get("player_id"))
        rec_ids = sorted(on_court.get(s, set()))
        final_ids, src = (
            (rec_ids, "plays_reconstructed") if len(rec_ids) == 5 else (
                (box_act, "boxscore_active_fallback") if len(box_act) == 5 else (
                    (rec_ids or box_act), ("partial" if (rec_ids or box_act) else "unavailable")
                )
            )
        )
        on_court_out[s] = {
            "player_ids": final_ids, "reconstructed_ids": rec_ids, "boxscore_active_ids": box_act,
            "matches_boxscore_active": bool(box_act) and (set(rec_ids) == set(box_act)), "source": src,
            "players": [
                {
                    "player_id": pid, "name": pid_info[s].get(pid, {}).get("name", ""),
                    "position": pid_info[s].get(pid, {}).get("position", ""),
                    "pf": pid_info[s].get(pid, {}).get("pf", 0),
                    "minutes": pid_info[s].get(pid, {}).get("minutes", 0.0),
                }
                for pid in final_ids
            ],
        }
        timeouts_out[s] = {
            "remaining": int(to_rem[s]), "used_total": to_used[s][0],
            "used_q4": to_used[s][1], "used_ot": to_used[s][2], "challenges_overturned": to_used[s][3],
        }
    return {"plays_count": len(plays), "substitutions_count": sub_cnt, "on_court": on_court_out, "timeouts": timeouts_out}


def parse_win_probability(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Extract latest and opening ESPN winprobability points."""
    wp_list = raw.get("winprobability") or []
    if not wp_list:
        return {"available": False, "points_count": 0, "home_win_prob": None, "away_win_prob": None, "tie_prob": None, "open_home_win_prob": None, "latest_play_id": None}
    first, last = wp_list[0] or {}, wp_list[-1] or {}
    h_p, tie_p = _safe_float(last.get("homeWinPercentage")), _safe_float(last.get("tiePercentage"), 0.0) or 0.0
    open_hp = _safe_float(first.get("homeWinPercentage"))
    return {
        "available": h_p is not None, "points_count": len(wp_list),
        "home_win_prob": round(h_p, 6) if h_p is not None else None,
        "away_win_prob": round(max(0.0, 1.0 - h_p - tie_p), 6) if h_p is not None else None,
        "tie_prob": round(tie_p, 6), "open_home_win_prob": round(open_hp, 6) if open_hp is not None else None,
        "latest_play_id": str(last.get("playId") or ""),
    }


def parse_espn_summary_enrichment(event_id: str, raw: Dict[str, Any]) -> Dict[str, Any]:
    """Pure parser converting raw ESPN NBA summary JSON into normalized live enrichment."""
    meta = _parse_header_meta(raw)
    tid_map = dict(meta.pop("team_id_to_slug"))
    lineups = parse_lineups_and_injuries(raw, tid_map)
    live_state = reconstruct_on_court_and_timeouts(raw, lineups["players_by_team"], tid_map, meta)
    bcast = parse_broadcasts(raw)
    officials = parse_officials(raw)
    result = {
        "schema_version": 2, "ok": True, "event_id": str(event_id),
        "fetched_at": _utc_now_iso(), "source": "espn_nba_summary", **meta,
        "broadcasts": bcast["broadcasts"], "national_broadcasts": bcast["national_broadcasts"],
        "is_national_tv": bcast["is_national_tv"], "officials": officials,
        "odds": parse_pickcenter_odds(raw), "starters": lineups["starters_by_team"],
        "inactive_dnp": lineups["inactive_dnp_by_team"], "game_injuries": lineups["game_injuries_by_team"],
        "boxscore_players": lineups["players_by_team"], "on_court": live_state["on_court"],
        "timeouts": live_state["timeouts"], "plays_count": live_state["plays_count"],
        "substitutions_count": live_state["substitutions_count"], "espn_win_probability": parse_win_probability(raw),
    }
    team_slugs = [s for s in (meta.get("home_team"), meta.get("away_team")) if s]
    result["effective_injuries"] = {
        s: resolve_effective_game_injuries(s, league_injuries=None, enrichment_game=result)
        for s in team_slugs
    }
    return result


parse_event_summary = parse_espn_summary_enrichment


def _offline_fallback(eid: str, exc: Exception) -> Dict[str, Any]:
    return {
        "schema_version": 2, "ok": False, "event_id": eid, "fetched_at": _utc_now_iso(),
        "source": "espn_nba_summary_offline_fallback", "state": "unknown", "error": str(exc),
        "broadcasts": [], "national_broadcasts": [], "is_national_tv": False, "officials": [],
        "odds": {"available": False}, "starters": {}, "inactive_dnp": {}, "game_injuries": {},
        "effective_injuries": {}, "boxscore_players": {}, "on_court": {}, "timeouts": {},
        "espn_win_probability": {"available": False, "points_count": 0},
    }


def fetch_slate_enrichment(
    games: Any,
    session: Optional[requests.Session] = None,
    *,
    season: int = 2027,
    output_path: Optional[Path] = None,
    existing_payload: Optional[Dict[str, Any]] = None,
    league_injuries: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    timeout: int = 8,
    force_refresh: bool = True,
    write_file: bool = True,
) -> Dict[str, Any]:
    """Fault-tolerant batch enrichment for all scoreboard games -> `latest_slate_enrichment.json`."""
    return run_slate_enrichment_batch(
        games,
        fetch_live_game_enrichment,
        _offline_fallback,
        session=session,
        season=season,
        output_path=output_path,
        existing_payload=existing_payload,
        league_injuries=league_injuries,
        timeout=timeout,
        force_refresh=force_refresh,
        write_file=write_file,
    )

def fetch_live_game_enrichment(
    event_id: str, *, timeout: int = 15, ttl_seconds: float = 30.0,
    cache_dir: Optional[Path] = None, force_refresh: bool = False, session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Fetch, cache, and parse ESPN NBA summary enrichment with offline fallback."""
    eid, now_mono = str(event_id).strip(), time.monotonic()
    if not force_refresh and eid in _SUMMARY_CACHE:
        ts, cached = _SUMMARY_CACHE[eid]
        if (now_mono - ts) <= (max(ttl_seconds, 3600.0) if cached.get("state") == "post" else ttl_seconds):
            return cached
    disk_path = (Path(cache_dir) / f"espn_summary_{eid}.json") if cache_dir else None
    try:
        resp = (session or requests.Session()).get(ESPN_SUMMARY_URL, params={"event": eid}, headers=HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        payload = parse_espn_summary_enrichment(eid, resp.json())
        _SUMMARY_CACHE[eid] = (now_mono, payload)
        if disk_path is not None:
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            disk_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
    except Exception as exc:
        logger.warning("ESPN summary fetch failed for event %s: %s", eid, exc)
        if eid in _SUMMARY_CACHE:
            return {**_SUMMARY_CACHE[eid][1], "stale_cache": True, "fetch_error": str(exc)}
        if disk_path is not None and disk_path.is_file():
            try: return {**json.loads(disk_path.read_text(encoding="utf-8")), "stale_cache": True, "fetch_error": str(exc)}
            except Exception: pass
        return _offline_fallback(eid, exc)


def enrich_scoreboard_date(
    date_str: Optional[str] = None, *, timeout: int = 15, ttl_seconds: float = 30.0,
    cache_dir: Optional[Path] = None, session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Fetch NBA scoreboard for a date and attach live ESPN summary enrichment to every event."""
    client = session or requests.Session()
    try:
        sb = fetch_scoreboard(date_str, timeout=timeout, session=client)
    except Exception as exc:
        logger.warning("ESPN scoreboard fetch failed (date=%s): %s", date_str, exc)
        return {
            "schema_version": 1, "ok": False, "date": date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "fetched_at": _utc_now_iso(), "error": str(exc), "games_count": 0, "games": [],
        }
    enriched = [
        fetch_live_game_enrichment(str(g["event_id"]), timeout=timeout, ttl_seconds=ttl_seconds, cache_dir=cache_dir, session=client)
        for g in (sb.get("games") or []) if g.get("event_id")
    ]
    return {"schema_version": 1, "ok": True, "date": sb.get("date"), "fetched_at": _utc_now_iso(), "games_count": len(enriched), "games": enriched}


def clear_enrichment_cache() -> None:
    """Clear in-memory ESPN summary cache."""
    _SUMMARY_CACHE.clear()


def _main() -> None:
    ap = argparse.ArgumentParser(description="Live ESPN NBA summary enrichment smoke test.")
    ap.add_argument("--date", default=None, help="Optional YYYYMMDD or YYYY-MM-DD scoreboard date.")
    res = enrich_scoreboard_date(ap.parse_args().date)
    print(f"Scoreboard date={res.get('date')} ok={res.get('ok')} games={res.get('games_count')}")
    for g in res.get("games") or []:
        ht, at, odds, wp = g.get("home_team"), g.get("away_team"), g.get("odds") or {}, g.get("espn_win_probability") or {}
        to, oc, st, dnp, inj = g.get("timeouts") or {}, g.get("on_court") or {}, g.get("starters") or {}, g.get("inactive_dnp") or {}, g.get("game_injuries") or {}
        print(
            f"  [{g.get('state')}] {g.get('event_id')} {at}@{ht} ({g.get('away_score')}-{g.get('home_score')} P{g.get('period')} {g.get('display_clock')}) | "
            f"DK sp={odds.get('home_team_spread')} O/U={odds.get('over_under')} ML_pH={odds.get('implied_home_prob')} vig={odds.get('vig_pct')}% | "
            f"st=({len(st.get(at, []))},{len(st.get(ht, []))}) dnp=({len(dnp.get(at, []))},{len(dnp.get(ht, []))}) inj=({len(inj.get(at, []))},{len(inj.get(ht, []))}) | "
            f"on5=({len((oc.get(at) or {}).get('player_ids', []))},{len((oc.get(ht) or {}).get('player_ids', []))}) "
            f"match=({(oc.get(at) or {}).get('matches_boxscore_active')},{(oc.get(ht) or {}).get('matches_boxscore_active')}) | "
            f"TO=({(to.get(at) or {}).get('remaining')},{(to.get(ht) or {}).get('remaining')}) | ESPN_wpH={wp.get('home_win_prob')}"
        )


if __name__ == "__main__":
    _main()
