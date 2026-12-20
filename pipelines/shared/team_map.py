"""Canonical 30-team NBA mapper across SportsDataverse, ESPN, and Kalshi.

Single source of truth for resolving NBA team identifiers (slugs, ESPN IDs,
ESPN/Basketball-Reference abbreviations, Kalshi ticker codes, and team/city
display names) to the 30 canonical slugs (`atl`..`was`) defined in
`data/nba_arenas_geo.json`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
ARENAS_GEO_PATH = REPO_ROOT / "data" / "nba_arenas_geo.json"
TEAM_MAP_PATH = REPO_ROOT / "data" / "team_map.json"

SCHEMA_VERSION = 1

# Verified against https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams
ESPN_TEAM_IDS: Dict[str, int] = {
    "atl": 1,
    "bos": 2,
    "nop": 3,
    "chi": 4,
    "cle": 5,
    "dal": 6,
    "den": 7,
    "det": 8,
    "gsw": 9,
    "hou": 10,
    "ind": 11,
    "lac": 12,
    "lal": 13,
    "mia": 14,
    "mil": 15,
    "min": 16,
    "bkn": 17,
    "nyk": 18,
    "orl": 19,
    "phi": 20,
    "phx": 21,
    "por": 22,
    "sac": 23,
    "sas": 24,
    "okc": 25,
    "uta": 26,
    "was": 27,
    "tor": 28,
    "mem": 29,
    "cha": 30,
}

# Verified against live Kalshi KXNBA & KXNBAGAME market tickers
KALSHI_TEAM_CODES: Dict[str, str] = {
    "atl": "ATL",
    "bos": "BOS",
    "bkn": "BKN",
    "cha": "CHA",
    "chi": "CHI",
    "cle": "CLE",
    "dal": "DAL",
    "den": "DEN",
    "det": "DET",
    "gsw": "GSW",
    "hou": "HOU",
    "ind": "IND",
    "lac": "LAC",
    "lal": "LAL",
    "mem": "MEM",
    "mia": "MIA",
    "mil": "MIL",
    "min": "MIN",
    "nop": "NOP",
    "nyk": "NYK",
    "okc": "OKC",
    "orl": "ORL",
    "phi": "PHI",
    "phx": "PHX",
    "por": "POR",
    "sac": "SAC",
    "sas": "SAS",
    "tor": "TOR",
    "uta": "UTA",
    "was": "WAS",
}

EXTRA_ALIASES: Dict[str, List[str]] = {
    "atl": ["Atlanta", "ATL Hawks"],
    "bos": ["Boston", "BOS Celtics"],
    "bkn": ["Brooklyn", "BRK", "NJN", "BKN Nets"],
    "cha": ["Charlotte", "CHO", "CHH", "CHA Hornets"],
    "chi": ["Chicago", "CHI Bulls"],
    "cle": ["Cleveland", "Cavs", "CLE Cavaliers"],
    "dal": ["Dallas", "Mavs", "DAL Mavericks"],
    "den": ["Denver", "DEN Nuggets"],
    "det": ["Detroit", "DET Pistons"],
    "gsw": ["Golden State", "GS", "GS Warriors", "GSW Warriors"],
    "hou": ["Houston", "HOU Rockets"],
    "ind": ["Indiana", "IND Pacers"],
    "lac": ["Los Angeles Clippers", "L.A. Clippers", "Los Angeles C", "LA C", "Clippers"],
    "lal": ["Los Angeles Lakers", "L.A. Lakers", "Los Angeles L", "LA L", "Lakers"],
    "mem": ["Memphis", "MEM Grizzlies"],
    "mia": ["Miami", "MIA Heat"],
    "mil": ["Milwaukee", "MIL Bucks"],
    "min": ["Minnesota", "Wolves", "T-Wolves", "MIN Timberwolves"],
    "nop": ["New Orleans", "NO", "NOH", "NOK", "NO Pelicans", "NOP Pelicans"],
    "nyk": ["New York", "NY", "NY Knicks", "NYK Knicks"],
    "okc": ["Oklahoma City", "OKC Thunder"],
    "orl": ["Orlando", "ORL Magic"],
    "phi": ["Philadelphia", "Sixers", "Philly", "PHI 76ers"],
    "phx": ["Phoenix", "PHO", "PHX Suns"],
    "por": ["Portland", "Blazers", "POR Trail Blazers"],
    "sac": ["Sacramento", "SAC Kings"],
    "sas": ["San Antonio", "SA", "SA Spurs", "SAS Spurs"],
    "tor": ["Toronto", "TOR Raptors"],
    "uta": ["Utah", "UTAH", "UTA Jazz", "UTAH Jazz"],
    "was": ["Washington", "WSH", "WSH Wizards", "WAS Wizards"],
}

_CLEAN_RE = re.compile(r"[^a-z0-9]+")

_CACHE: Optional[Dict[str, Any]] = None


def _norm_key(text: str) -> str:
    return _CLEAN_RE.sub(" ", text.strip().lower()).strip()


def build_team_map_payload(arenas_path: Path = ARENAS_GEO_PATH) -> Dict[str, Any]:
    """Build the complete 30-team canonical mapping dictionary."""
    with open(arenas_path, "r", encoding="utf-8") as fh:
        raw_geo = json.load(fh)

    geo_teams: Dict[str, Dict[str, Any]] = raw_geo["teams"]
    if len(geo_teams) != 30:
        raise ValueError(f"Expected 30 NBA teams in {arenas_path}, got {len(geo_teams)}")

    teams: Dict[str, Dict[str, Any]] = {}
    by_espn_id: Dict[str, str] = {}
    by_abbr: Dict[str, str] = {}
    by_kalshi_code: Dict[str, str] = {}
    by_alias: Dict[str, str] = {}

    for slug in sorted(geo_teams.keys()):
        info = geo_teams[slug]
        espn_id = ESPN_TEAM_IDS[slug]
        kalshi_code = KALSHI_TEAM_CODES[slug]
        espn_abbrs = list(dict.fromkeys([a.upper() for a in info.get("espn_abbrs", [])] + [info["abbr"].upper()]))
        city_only = info["city"].split(",")[0].strip()

        aliases = list(
            dict.fromkeys(
                [
                    slug,
                    info["abbr"],
                    kalshi_code,
                    *espn_abbrs,
                    info["name"],
                    info["short"],
                    *EXTRA_ALIASES.get(slug, []),
                ]
            )
        )
        # Avoid ambiguous city-only alias for Los Angeles / Inglewood
        if slug not in {"lac", "lal"} and city_only not in aliases:
            aliases.append(city_only)

        entry = {
            "team_id": slug,
            "espn_id": espn_id,
            "name": info["name"],
            "short": info["short"],
            "abbr": info["abbr"].upper(),
            "espn_abbr": espn_abbrs[0],
            "espn_abbrs": espn_abbrs,
            "kalshi_code": kalshi_code,
            "conf": info["conf"],
            "div": info["div"],
            "arena": info["arena"],
            "city": info["city"],
            "lat": float(info["lat"]),
            "lon": float(info["lon"]),
            "elev_ft": int(info["elev_ft"]),
            "tz_offset": int(info["tz_offset"]),
            "color": info["color"],
            "aliases": aliases,
        }
        teams[slug] = entry
        by_espn_id[str(espn_id)] = slug
        by_kalshi_code[kalshi_code] = slug
        for ab in espn_abbrs + [info["abbr"].upper(), kalshi_code]:
            by_abbr[ab.upper()] = slug
        for alias in aliases:
            by_alias[_norm_key(alias)] = slug

    return {
        "schema_version": SCHEMA_VERSION,
        "team_count": len(teams),
        "teams": teams,
        "by_espn_id": by_espn_id,
        "by_abbr": by_abbr,
        "by_kalshi_code": by_kalshi_code,
        "by_alias": by_alias,
    }


def _get_cache() -> Dict[str, Any]:
    global _CACHE
    if _CACHE is None:
        _CACHE = build_team_map_payload()
    return _CACHE


def load_team_map() -> Dict[str, Dict[str, Any]]:
    """Return canonical slug -> team metadata dict for all 30 NBA teams."""
    return _get_cache()["teams"]


def all_team_slugs() -> List[str]:
    """Return sorted list of all 30 canonical NBA team slugs."""
    return sorted(_get_cache()["teams"].keys())


def espn_id_to_slug(espn_id: Any) -> Optional[str]:
    """Resolve an ESPN numeric team ID to a canonical NBA slug."""
    if espn_id is None:
        return None
    try:
        key = str(int(float(str(espn_id).strip())))
    except (ValueError, TypeError):
        return None
    return _get_cache()["by_espn_id"].get(key)


def kalshi_code_to_slug(code: str) -> Optional[str]:
    """Resolve a Kalshi ticker team code (e.g. GSW, NYK, NOP) to canonical slug."""
    if not code:
        return None
    c = code.strip().upper()
    cache = _get_cache()
    return cache["by_kalshi_code"].get(c) or cache["by_abbr"].get(c)


def resolve_team_slug(value: Any) -> Optional[str]:
    """Resolve any team identifier (slug, ESPN ID, abbr, Kalshi code, name).

    Returns None for non-NBA exhibition/All-Star teams (e.g., GIA, LEB, STARS).
    """
    if value is None:
        return None
    cache = _get_cache()

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            key = str(int(value))
            if float(value) == int(value):
                return cache["by_espn_id"].get(key)
        except (ValueError, OverflowError):
            return None

    raw = str(value).strip()
    if not raw:
        return None

    low = raw.lower()
    if low in cache["teams"]:
        return low

    # Numeric string -> ESPN ID
    if raw.isdigit():
        return cache["by_espn_id"].get(str(int(raw)))

    up = raw.upper()
    if up in cache["by_abbr"]:
        return cache["by_abbr"][up]
    if up in cache["by_kalshi_code"]:
        return cache["by_kalshi_code"][up]

    return cache["by_alias"].get(_norm_key(raw))


def is_nba_team(value: Any) -> bool:
    """Return True iff the identifier resolves to one of the 30 NBA teams."""
    return resolve_team_slug(value) is not None


def export_team_map(out_path: Path = TEAM_MAP_PATH) -> Path:
    """Export the canonical 30-team mapping JSON to `data/team_map.json`."""
    payload = build_team_map_payload()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
        fh.write("\n")
    tmp_path.replace(out_path)
    return out_path


if __name__ == "__main__":
    path = export_team_map()
    print(f"Exported 30-team canonical map to {path}")
