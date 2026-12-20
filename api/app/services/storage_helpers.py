"""Static NBA baseline priors, geo math, and snapshot parsers for LocalStorageService."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

from api.shared.contracts import InjuryStatus, PlayerImpactRow

# Standard ESPN numeric NBA team IDs -> canonical slug fallback
ESPN_ID_TO_SLUG: Dict[str, str] = {
    "1": "atl",
    "2": "bos",
    "3": "nop",
    "4": "chi",
    "5": "cle",
    "6": "dal",
    "7": "den",
    "8": "det",
    "9": "gsw",
    "10": "hou",
    "11": "ind",
    "12": "lac",
    "13": "lal",
    "14": "mia",
    "15": "mil",
    "16": "min",
    "17": "bkn",
    "18": "nyk",
    "19": "orl",
    "20": "phi",
    "21": "phx",
    "22": "por",
    "23": "sac",
    "24": "sas",
    "25": "okc",
    "26": "uta",
    "27": "was",
    "28": "tor",
    "29": "mem",
    "30": "cha",
}

INJURY_WEIGHTS: Dict[str, float] = {
    "Active": 0.0,
    "Probable": 0.10,
    "Questionable": 0.35,
    "Doubtful": 0.75,
    "Out": 1.0,
}

# Deterministic NBA baseline priors (adj_ortg, adj_drtg, pace, playoff_top8_net, wins, losses)
# Used only when data/local_team_stats.json has not yet been written by pipelines/ML.
BASELINE_TEAM_PRIORS: Dict[str, Tuple[float, float, float, float, int, int]] = {
    "okc": (119.6, 107.8, 100.2, 11.4, 22, 5),
    "cle": (120.4, 110.2, 99.6, 9.8, 21, 6),
    "bos": (120.1, 110.6, 97.4, 10.2, 20, 7),
    "nyk": (119.0, 112.1, 97.8, 7.6, 18, 9),
    "den": (118.2, 112.5, 99.4, 7.4, 17, 10),
    "hou": (115.6, 109.9, 98.9, 5.8, 17, 10),
    "min": (116.4, 111.1, 98.1, 6.2, 16, 11),
    "mem": (117.8, 112.8, 102.4, 4.9, 16, 11),
    "dal": (117.5, 112.9, 99.5, 5.5, 16, 11),
    "gsw": (116.1, 111.9, 100.1, 5.1, 15, 12),
    "lal": (116.8, 113.0, 99.2, 4.8, 15, 12),
    "mil": (116.5, 113.2, 99.7, 4.4, 15, 12),
    "orl": (112.4, 109.1, 96.8, 3.8, 15, 12),
    "ind": (117.6, 114.6, 101.8, 3.2, 14, 13),
    "lac": (114.8, 112.1, 98.0, 3.4, 14, 13),
    "mia": (114.2, 112.2, 96.5, 2.7, 14, 13),
    "phx": (116.0, 114.4, 98.6, 2.5, 13, 14),
    "sas": (114.4, 113.1, 99.8, 2.1, 13, 14),
    "det": (113.8, 112.9, 99.1, 1.4, 13, 14),
    "atl": (115.4, 115.0, 102.0, 0.8, 13, 14),
    "sac": (115.8, 115.5, 100.4, 0.7, 12, 15),
    "phi": (113.9, 114.2, 97.9, 1.2, 11, 16),
    "chi": (114.1, 116.3, 101.5, -1.9, 11, 16),
    "tor": (112.8, 115.9, 100.3, -2.8, 10, 17),
    "por": (111.9, 116.1, 99.9, -3.9, 9, 18),
    "bkn": (111.5, 116.5, 97.6, -4.7, 9, 18),
    "cha": (111.2, 116.9, 99.3, -5.2, 8, 19),
    "nop": (111.0, 117.4, 99.0, -5.6, 7, 20),
    "uta": (111.6, 118.8, 100.6, -6.9, 6, 21),
    "was": (109.2, 118.4, 101.2, -8.8, 5, 22),
}

_BASELINE_ROSTER_ARCHETYPES: List[Tuple[str, str, float, float, float]] = [
    ("Lead Creator", "PG", 35.2, 5.4, 4.6),
    ("Primary Wing", "SF", 34.4, 4.1, 3.8),
    ("Anchor Big", "C", 31.8, 3.5, 3.2),
    ("Secondary Guard", "SG", 30.6, 2.1, 2.3),
    ("Stretch Forward", "PF", 28.4, 1.4, 1.8),
    ("Sixth Man", "SG", 24.5, 0.9, 1.3),
    ("Backup Wing", "SF", 20.2, 0.2, 0.8),
    ("Backup Big", "C", 16.8, -0.3, 0.5),
]


def normalize_injury_status(raw: Optional[str]) -> InjuryStatus:
    """Normalize arbitrary injury status strings to frozen InjuryStatus."""
    if not raw:
        return "Active"
    s = str(raw).strip().lower()
    if s in {"out", "o", "inactive", "suspended", "injured reserve"} or "out" in s:
        return "Out"
    if "doubt" in s or s == "d":
        return "Doubtful"
    if "quest" in s or "day-to-day" in s or "dtd" in s or "gtd" in s or s == "q":
        return "Questionable"
    if "prob" in s or s == "p":
        return "Probable"
    return "Active"


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in statute miles between two WGS84 points."""
    r = 3958.7613
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def build_baseline_roster(team_id: str, team_short: str, adj_net: float) -> List[PlayerImpactRow]:
    """Build deterministic 8-man baseline rotation when real player stats aren't present."""
    scale = max(0.45, min(1.35, 1.0 + adj_net / 28.0))
    return [
        PlayerImpactRow(
            player_id=f"{team_id}_p{idx}",
            name=f"{team_short} {role}",
            team_id=team_id,
            position=pos,
            mpg=mpg,
            gp=24,
            bpm_pit=round(bpm * scale, 2),
            par_pts=round(max(0.2, par * scale), 2),
            injury_status="Active",
            injury_note=None,
        )
        for idx, (role, pos, mpg, bpm, par) in enumerate(_BASELINE_ROSTER_ARCHETYPES, start=1)
    ]


def parse_standings_snapshot(
    raw: Any, resolve_team_id: Callable[[Optional[str]], Optional[str]]
) -> Dict[str, Dict[str, Any]]:
    """Parse latest_standings.json supporting dict/list/conference layouts."""
    out: Dict[str, Dict[str, Any]] = {}
    if not raw:
        return out

    def _ingest(row: Dict[str, Any], key_hint: Optional[str] = None) -> None:
        tid = resolve_team_id(
            row.get("team_id") or row.get("slug") or row.get("abbr") or row.get("team") or key_hint
        )
        if not tid:
            return
        out[tid] = {
            "wins": int(row["wins"]) if row.get("wins") is not None else None,
            "losses": int(row["losses"]) if row.get("losses") is not None else None,
            "conf_rank": (
                int(row["conf_rank"])
                if row.get("conf_rank") is not None
                else (int(row["seed"]) if row.get("seed") is not None else None)
            ),
        }

    if isinstance(raw, list):
        for r in raw:
            if isinstance(r, dict):
                _ingest(r)
    elif isinstance(raw, dict):
        container = raw.get("teams") if raw.get("teams") is not None else raw.get("standings", raw)
        if isinstance(container, list):
            for r in container:
                if isinstance(r, dict):
                    _ingest(r)
        elif isinstance(container, dict):
            for k, v in container.items():
                if isinstance(v, dict):
                    _ingest(v, k)
                elif isinstance(v, list):
                    for r in v:
                        if isinstance(r, dict):
                            _ingest(r)
    return out


def parse_injuries_snapshot(
    raw: Any, resolve_team_id: Callable[[Optional[str]], Optional[str]]
) -> Dict[str, List[Dict[str, Any]]]:
    """Parse latest_injuries.json supporting team-keyed dict or flat list layouts."""
    by_team: Dict[str, List[Dict[str, Any]]] = {}
    if not raw:
        return by_team

    def _add(item: Dict[str, Any], team_hint: Optional[str] = None) -> None:
        tid = resolve_team_id(
            item.get("team_id") or item.get("team") or item.get("abbr") or team_hint
        )
        if tid:
            by_team.setdefault(tid, []).append(item)

    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                _add(item)
    elif isinstance(raw, dict):
        container = raw.get("teams") if raw.get("teams") is not None else raw.get("injuries", raw)
        if isinstance(container, list):
            for item in container:
                if isinstance(item, dict):
                    _add(item)
        elif isinstance(container, dict):
            for k, v in container.items():
                if isinstance(v, list):
                    for item in v:
                        if isinstance(item, dict):
                            _add(item, k)
                elif isinstance(v, dict):
                    nested = v.get("injuries") or v.get("players")
                    if isinstance(nested, list):
                        for item in nested:
                            if isinstance(item, dict):
                                _add(item, k)
                    else:
                        _add(v, k)
    return by_team


def parse_kalshi_futures(
    raw: Any, resolve_team_id: Callable[[Optional[str]], Optional[str]]
) -> Dict[str, float]:
    """Parse latest_kalshi_futures.json into team_id -> championship % (0..100)."""
    out: Dict[str, float] = {}
    if not raw:
        return out

    def _to_pct(val: Any, already_pct: bool = False) -> Optional[float]:
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
        if f < 0.0:
            return None
        if already_pct:
            return round(min(100.0, f), 2)
        return round(f * 100.0, 2) if f <= 1.0 else round(min(100.0, f), 2)

    def _extract(d: Dict[str, Any]) -> Optional[float]:
        for field in ("kalshi_champ_pct", "champ_pct"):
            if d.get(field) is not None:
                return _to_pct(d[field], already_pct=True)
        for field in (
            "implied_prob",
            "prob",
            "mid_prob",
            "yes_prob",
            "last_price",
            "yes_bid",
        ):
            if d.get(field) is not None:
                return _to_pct(d[field], already_pct=False)
        return None

    items: List[Tuple[Optional[str], Any]] = []
    if isinstance(raw, list):
        items = [(None, x) for x in raw]
    elif isinstance(raw, dict):
        container = raw.get("markets") or raw.get("teams") or raw.get("futures") or raw
        if isinstance(container, list):
            items = [(None, x) for x in container]
        elif isinstance(container, dict):
            items = list(container.items())

    for key_hint, entry in items:
        if isinstance(entry, (int, float)):
            tid = resolve_team_id(key_hint)
            pct = _to_pct(entry)
            if tid and pct is not None:
                out[tid] = pct
        elif isinstance(entry, dict):
            tid = resolve_team_id(
                entry.get("team_id")
                or entry.get("slug")
                or entry.get("team")
                or entry.get("abbr")
                or entry.get("yes_sub_title")
                or key_hint
            )
            pct = _extract(entry)
            if tid and pct is not None:
                out[tid] = pct
    return out


def classify_steam(delta_pp: Optional[float]) -> Tuple[str, bool]:
    """Classify Kalshi pre-tip steam magnitude matching pipelines/shared/kalshi_nba.py."""
    mag = abs(delta_pp) if delta_pp is not None else 0.0
    if mag >= 10.0:
        return "critical", True
    if mag >= 6.0:
        return "high", True
    if mag >= 4.0:
        return "watch", False
    return "none", False
