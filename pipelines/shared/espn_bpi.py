"""Live ESPN NBA Basketball Power Index (BPI) collector and snapshot manager.

Fetches all 30 NBA teams from ESPN's public FITT v3 powerindex endpoint, maps
every team cleanly to HoopsLab's canonical 30-team slugs (`atl`..`was`) via
`pipelines.shared.team_map`, and atomically writes
`data/snapshots/{season}/latest_espn_bpi.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from pipelines.shared.team_map import (
    REPO_ROOT,
    all_team_slugs,
    espn_id_to_slug,
    load_team_map,
    resolve_team_slug,
)

logger = logging.getLogger(__name__)

ESPN_BPI_URL = (
    "https://site.web.api.espn.com/apis/fitt/v3/sports/basketball/nba/powerindex"
)
DEFAULT_SEASON = 2027
SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots"
SCHEMA_VERSION = 1

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}

_RANK_INT_RE = re.compile(r"(\d+)")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _safe_float(val: Any) -> Optional[float]:
    if val is None or val in ("", "--", "-"):
        return None
    if isinstance(val, bool):
        return None
    try:
        out = float(val)
        return out if out == out else None  # guard NaN
    except (ValueError, TypeError):
        return None


def _safe_int(val: Any) -> Optional[int]:
    f = _safe_float(val)
    return int(round(f)) if f is not None else None


def _parse_rank_str(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return int(round(val))
    m = _RANK_INT_RE.search(str(val))
    return int(m.group(1)) if m else None


def _pct_to_prob(val: Any) -> Optional[float]:
    f = _safe_float(val)
    if f is None:
        return None
    return round(max(0.0, min(1.0, f / 100.0)), 6)


def _round_opt(val: Optional[float], digits: int = 3) -> Optional[float]:
    return round(val, digits) if val is not None else None


def _build_category_schemas(raw: Dict[str, Any]) -> Dict[str, List[str]]:
    schemas: Dict[str, List[str]] = {}
    for cat in raw.get("categories") or []:
        name = str(cat.get("name") or "").strip().lower()
        names = [str(n).strip().lower() for n in (cat.get("names") or [])]
        if name and names:
            schemas[name] = names
    return schemas


def _extract_team_categories(
    entry: Dict[str, Any], schemas: Dict[str, List[str]]
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Optional[int]]]]:
    vals_by_cat: Dict[str, Dict[str, Any]] = {}
    ranks_by_cat: Dict[str, Dict[str, Optional[int]]] = {}
    for cat in entry.get("categories") or []:
        cname = str(cat.get("name") or "").strip().lower()
        names = schemas.get(cname) or []
        values = cat.get("values") or []
        ranks = cat.get("ranks") or []
        vmap: Dict[str, Any] = {}
        rmap: Dict[str, Optional[int]] = {}
        for idx, field in enumerate(names):
            vmap[field] = values[idx] if idx < len(values) else None
            rmap[field] = _parse_rank_str(ranks[idx]) if idx < len(ranks) else None
        vals_by_cat[cname] = vmap
        ranks_by_cat[cname] = rmap
    return vals_by_cat, ranks_by_cat


def _resolve_bpi_team_slug(team_obj: Dict[str, Any]) -> Optional[str]:
    return (
        espn_id_to_slug(team_obj.get("id"))
        or resolve_team_slug(team_obj.get("abbreviation"))
        or resolve_team_slug(team_obj.get("displayName"))
    )


def parse_espn_bpi_payload(raw: Dict[str, Any], season: int) -> Dict[str, Any]:
    """Parse raw ESPN FITT v3 powerindex payload into canonical 30-team snapshot."""
    team_meta = load_team_map()
    schemas = _build_category_schemas(raw)
    teams_out: Dict[str, Dict[str, Any]] = {}
    unmapped: List[str] = []

    for entry in raw.get("teams") or []:
        team_obj = entry.get("team") or {}
        slug = _resolve_bpi_team_slug(team_obj)
        if not slug or slug not in team_meta:
            unmapped.append(str(team_obj.get("displayName") or team_obj.get("id") or "unknown"))
            continue

        vals, ranks = _extract_team_categories(entry, schemas)
        bpi_v = vals.get("bpi", {})
        bpi_r = ranks.get("bpi", {})
        proj_v = vals.get("projections", {})
        po_v = vals.get("playoffs", {})
        meta = team_meta[slug]

        bpi_val = _safe_float(bpi_v.get("bpi"))
        bpi_off = _safe_float(bpi_v.get("bpioffense"))
        bpi_def = _safe_float(bpi_v.get("bpidefense"))
        pbpi_val = _safe_float(po_v.get("playoffbpi"))
        if pbpi_val is None:
            pbpi_val = _safe_float(bpi_v.get("playoffbpi"))

        wins = _safe_int(bpi_v.get("numwins"))
        losses = _safe_int(bpi_v.get("numlosses"))
        gp = (wins + losses) if (wins is not None and losses is not None) else None

        playoff_prob = _pct_to_prob(po_v.get("probmakeplayoffs"))
        if playoff_prob is None:
            playoff_prob = _pct_to_prob(proj_v.get("probmakeplayoffs"))

        teams_out[slug] = {
            "team_id": slug,
            "espn_id": int(meta["espn_id"]),
            "name": str(meta["name"]),
            "abbr": str(meta["abbr"]),
            "espn_abbr": str(team_obj.get("abbreviation") or meta["espn_abbr"]),
            "conf": str(meta["conf"]),
            "div": str(meta["div"]),
            "wins": wins,
            "losses": losses,
            "gp": gp,
            "bpi": _round_opt(bpi_val, 3),
            "bpi_rank": _safe_int(bpi_v.get("bpirank")) or bpi_r.get("bpi"),
            "bpi_off": _round_opt(bpi_off, 3),
            "bpi_off_rank": bpi_r.get("bpioffense"),
            "bpi_def": _round_opt(bpi_def, 3),
            "bpi_def_rank": bpi_r.get("bpidefense"),
            "playoff_bpi": _round_opt(pbpi_val, 3),
            "playoff_bpi_off": _round_opt(_safe_float(po_v.get("playoffoff")), 3),
            "playoff_bpi_def": _round_opt(_safe_float(po_v.get("playoffdef")), 3),
            "off_talent_rank": _safe_int(bpi_v.get("offtalent")),
            "def_talent_rank": _safe_int(bpi_v.get("deftalent")),
            "proj_wins": _round_opt(_safe_float(proj_v.get("projectedw")), 3),
            "proj_losses": _round_opt(_safe_float(proj_v.get("projectedl")), 3),
            "proj_seed": _round_opt(_safe_float(proj_v.get("playoffseed")), 2),
            "proj_draft_slot": _round_opt(_safe_float(proj_v.get("projdraftslot")), 3),
            "win_div_prob": _pct_to_prob(proj_v.get("probwindiv")),
            "top6_prob": _pct_to_prob(proj_v.get("top6seed")),
            "playin_prob": _pct_to_prob(proj_v.get("playinchance")),
            "playoff_prob": playoff_prob,
            "conf_semi_prob": _pct_to_prob(po_v.get("probmakeconfsemi")),
            "conf_finals_prob": _pct_to_prob(po_v.get("probmakeconfchamp")),
            "finals_prob": _pct_to_prob(po_v.get("probmaketitlegame")),
            "champ_prob": _pct_to_prob(po_v.get("probwintitle")),
            "no1_pick_prob": _pct_to_prob(proj_v.get("probno1draftpick")),
        }

    expected = set(all_team_slugs())
    missing = sorted(expected - set(teams_out.keys()))
    if missing:
        raise ValueError(
            f"Incomplete ESPN BPI response for season {season}: missing {len(missing)} teams ({missing}); unmapped={unmapped}"
        )

    ordered_teams = {slug: teams_out[slug] for slug in sorted(teams_out.keys())}
    rankings = sorted(
        ordered_teams.keys(),
        key=lambda s: (
            ordered_teams[s]["bpi_rank"] if ordered_teams[s]["bpi_rank"] is not None else 999,
            -(ordered_teams[s]["bpi"] if ordered_teams[s]["bpi"] is not None else -999.0),
            s,
        ),
    )

    now_iso = _utc_now_iso()
    req_season = raw.get("requestedSeason") or {}
    return {
        "schema_version": SCHEMA_VERSION,
        "season": int(req_season.get("year") or season),
        "season_display": str(req_season.get("displayName") or f"{season - 1}-{str(season)[-2:]}"),
        "as_of_date": now_iso[:10],
        "updated_at": now_iso,
        "espn_last_updated": str(raw.get("lastUpdated") or ""),
        "source": "espn_nba_bpi_fitt_v3",
        "team_count": len(ordered_teams),
        "bpi_ranking_order": rankings,
        "teams": ordered_teams,
    }


def fetch_espn_bpi(
    season: int = DEFAULT_SEASON,
    *,
    timeout: int = 20,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Fetch and normalize live ESPN NBA BPI for all 30 teams."""
    client = session or requests.Session()
    params = {"region": "us", "lang": "en", "season": int(season), "limit": 30, "page": 1}
    resp = client.get(ESPN_BPI_URL, params=params, headers=HTTP_HEADERS, timeout=timeout)
    resp.raise_for_status()
    raw = resp.json()

    # Defensive pagination handling in case ESPN ever lowers default page size
    pagination = raw.get("pagination") or {}
    total_pages = int(pagination.get("pages") or 1)
    if total_pages > 1:
        all_entries = list(raw.get("teams") or [])
        for page in range(2, total_pages + 1):
            p_resp = client.get(
                ESPN_BPI_URL,
                params={**params, "page": page},
                headers=HTTP_HEADERS,
                timeout=timeout,
            )
            p_resp.raise_for_status()
            all_entries.extend(p_resp.json().get("teams") or [])
        raw = {**raw, "teams": all_entries}

    return parse_espn_bpi_payload(raw, season=season)


def default_snapshot_path(season: int = DEFAULT_SEASON) -> Path:
    return SNAPSHOTS_DIR / str(int(season)) / "latest_espn_bpi.json"


def save_espn_bpi_snapshot(
    payload: Dict[str, Any], out_path: Optional[Path] = None
) -> Path:
    """Atomically write canonical ESPN BPI snapshot JSON to disk."""
    season = int(payload.get("season") or DEFAULT_SEASON)
    target = Path(out_path) if out_path is not None else default_snapshot_path(season)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
        fh.write("\n")
    tmp.replace(target)
    return target


def refresh_espn_bpi_snapshot(
    season: int = DEFAULT_SEASON,
    *,
    out_path: Optional[Path] = None,
    timeout: int = 20,
    session: Optional[requests.Session] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Fetch live ESPN NBA BPI and atomically persist snapshot JSON."""
    payload = fetch_espn_bpi(season=season, timeout=timeout, session=session)
    written = save_espn_bpi_snapshot(payload, out_path=out_path)
    return written, payload


def load_espn_bpi_snapshot(
    season: int = DEFAULT_SEASON, path: Optional[Path] = None
) -> Optional[Dict[str, Any]]:
    """Load cached ESPN BPI snapshot JSON if present."""
    target = Path(path) if path is not None else default_snapshot_path(season)
    if not target.is_file():
        return None
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch live ESPN NBA BPI snapshot.")
    parser.add_argument("--season", type=int, default=DEFAULT_SEASON)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--timeout", type=int, default=20)
    args = parser.parse_args(argv)

    written, payload = refresh_espn_bpi_snapshot(
        season=args.season, out_path=args.out, timeout=args.timeout
    )
    top5 = payload["bpi_ranking_order"][:5]
    top_str = ", ".join(
        f"{t.upper()}({payload['teams'][t]['bpi']:+.2f}, title={payload['teams'][t]['champ_prob']*100:.1f}%)"
        for t in top5
    )
    print(
        f"Saved ESPN NBA BPI season={payload['season']} teams={payload['team_count']} "
        f"espn_updated={payload['espn_last_updated']} -> {written}"
    )
    print(f"Top 5 BPI: {top_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
