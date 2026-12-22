"""Fault-tolerant live `stats.nba.com` Closest-Defender Tracking & PBP qSQ snapshot collector.

Fetches team defensive closest-defender impact (`leaguedashptteamdefend`: 3 Pointers,
Less Than 6Ft, Overall) and offensive closest-defender shot distribution
(`leaguedashteamptshot`: Wide Open 6+ft, Open 4-6ft, Tight 2-4ft, Very Tight 0-2ft)
for the active NBA season (`2026-27`, auto-falling back to `2025-26` if empty),
maps all 30 teams to HoopsLab canonical slugs (`atl`..`was`), enriches with 2nd-gen
PBP `qSQ` scalars, and atomically writes `data/snapshots/{season}/latest_nba_tracking_qsq.json`.

If `stats.nba.com` is unreachable or rate-limited/tarpitted, gracefully degrades to
previous live tracking (if cached) or PBP-derived `qSQ` scalars without raising.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import requests

from pipelines.shared.team_map import REPO_ROOT, all_team_slugs, load_team_map, resolve_team_slug

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DEFAULT_SEASON = 2027
SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots"
NBA_DEFEND_URL = "https://stats.nba.com/stats/leaguedashptteamdefend"
NBA_PTSHOT_URL = "https://stats.nba.com/stats/leaguedashteamptshot"

NBA_STATS_HEADERS: Dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nba.com",
    "Referer": "https://www.nba.com/",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    "Connection": "keep-alive",
}

CLOSE_DEF_BUCKETS: Tuple[Tuple[str, str], ...] = (
    ("wide_open", "6+ Feet - Wide Open"),
    ("open", "4-6 Feet - Open"),
    ("tight", "2-4 Feet - Tight"),
    ("very_tight", "0-2 Feet - Very Tight"),
)

DEFEND_CATEGORIES: Tuple[Tuple[str, str], ...] = (
    ("3pt", "3 Pointers"),
    ("rim_lt6", "Less Than 6Ft"),
    ("overall", "Overall"),
)

# Official NBA.com numeric TEAM_ID -> HoopsLab canonical 30-team slug
NBA_STATS_TEAM_IDS: Dict[int, str] = {
    1610612737: "atl", 1610612738: "bos", 1610612751: "bkn", 1610612766: "cha", 1610612741: "chi",
    1610612739: "cle", 1610612742: "dal", 1610612743: "den", 1610612765: "det", 1610612744: "gsw",
    1610612745: "hou", 1610612754: "ind", 1610612746: "lac", 1610612747: "lal", 1610612763: "mem",
    1610612748: "mia", 1610612749: "mil", 1610612750: "min", 1610612740: "nop", 1610612752: "nyk",
    1610612760: "okc", 1610612753: "orl", 1610612755: "phi", 1610612756: "phx", 1610612757: "por",
    1610612758: "sac", 1610612759: "sas", 1610612761: "tor", 1610612762: "uta", 1610612764: "was",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def season_to_nba_str(season: int) -> str:
    """Convert HoopsLab end-year season (2027) -> NBA.com string ('2026-27')."""
    s = int(season)
    return f"{s - 1}-{str(s)[-2:]}"


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool) or val in ("", "--", "-"):
        return None
    try:
        out = float(val)
        return out if out == out else None
    except (TypeError, ValueError):
        return None


def _round_opt(val: Optional[float], digits: int = 4) -> Optional[float]:
    return round(float(val), digits) if val is not None else None


def resolve_nba_stats_team(row: Mapping[str, Any]) -> Optional[str]:
    """Resolve an NBA.com tracking row to a canonical HoopsLab 30-team slug."""
    tid = row.get("TEAM_ID")
    if tid is not None:
        try:
            slug = NBA_STATS_TEAM_IDS.get(int(tid))
            if slug:
                return slug
        except (TypeError, ValueError):
            pass
    for key in ("TEAM_ABBREVIATION", "TEAM_NAME"):
        val = row.get(key)
        if val:
            slug = resolve_team_slug(val)
            if slug:
                return slug
    return None


def _parse_result_set(payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Extract first resultSet from a `stats.nba.com` JSON response into row dicts."""
    rsets = payload.get("resultSets")
    if isinstance(rsets, list) and rsets:
        rs = rsets[0]
    elif isinstance(payload.get("resultSet"), Mapping):
        rs = payload["resultSet"]
    else:
        return []
    headers = rs.get("headers") or []
    rows = rs.get("rowSet") or []
    return [{str(headers[i]): (r[i] if i < len(r) else None) for i in range(len(headers))} for r in rows]


def _request_nba_json(
    client: requests.Session,
    url: str,
    params: Dict[str, Any],
    *,
    timeout: float = 12.0,
    retries: int = 2,
    backoff_sec: float = 1.0,
) -> Dict[str, Any]:
    last_exc: Optional[Exception] = None
    for attempt in range(max(1, retries)):
        try:
            resp = client.get(url, params=params, headers=NBA_STATS_HEADERS, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(backoff_sec * (attempt + 1))
    raise RuntimeError(f"{url} failed after {retries} attempts: {type(last_exc).__name__}: {last_exc}")


def _base_defend_params(nba_season: str, defense_category: str) -> Dict[str, Any]:
    return {
        "Conference": "", "DateFrom": "", "DateTo": "", "DefenseCategory": defense_category,
        "Division": "", "GameSegment": "", "LastNGames": 0, "LeagueID": "00", "Location": "",
        "Month": 0, "OpponentTeamID": 0, "Outcome": "", "PORound": 0, "PerMode": "PerGame",
        "Period": 0, "Season": nba_season, "SeasonSegment": "", "SeasonType": "Regular Season",
        "TeamID": 0, "VsConference": "", "VsDivision": "",
    }


def _base_ptshot_params(nba_season: str, close_def_range: str) -> Dict[str, Any]:
    return {
        "CloseDefDistRange": close_def_range, "Conference": "", "DateFrom": "", "DateTo": "",
        "Division": "", "DribbleRange": "", "GameSegment": "", "GeneralRange": "",
        "LastNGames": 0, "LeagueID": "00", "Location": "", "Month": 0, "OpponentTeamID": 0,
        "Outcome": "", "PORound": 0, "PaceAdjust": "N", "PerMode": "PerGame", "Period": 0,
        "PlusMinus": "N", "Rank": "N", "Season": nba_season, "SeasonSegment": "",
        "SeasonType": "Regular Season", "ShotClockRange": "", "ShotDistRange": "",
        "StarterBench": "", "TeamID": 0, "TouchTimeRange": "", "VsConference": "", "VsDivision": "",
    }


def parse_nba_tracking_payloads(
    defend_raw: Mapping[str, Mapping[str, Any]],
    ptshot_raw: Mapping[str, Mapping[str, Any]],
    *,
    season: int,
    nba_season_used: str,
    pbp_qsq_snap: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Parse raw `stats.nba.com` defend & ptshot payloads into canonical 30-team JSON schema."""
    team_meta = load_team_map()
    pbp_teams = (pbp_qsq_snap or {}).get("teams") or {}
    teams_out: Dict[str, Dict[str, Any]] = {}

    for slug in all_team_slugs():
        meta = team_meta[slug]
        teams_out[slug] = {
            "team_id": slug,
            "name": str(meta["name"]),
            "abbr": str(meta["abbr"]),
            "tracking_available": False,
            "off_close_def": {},
            "def_tracking": {},
            "pbp_qsq": dict(pbp_teams.get(slug, {})) if slug in pbp_teams else {},
        }

    # Parse leaguedashteamptshot across all 4 CloseDefDistRange buckets
    shot_mapped = 0
    for bkey, _ in CLOSE_DEF_BUCKETS:
        rows = _parse_result_set(ptshot_raw.get(bkey) or {})
        for r in rows:
            slug = resolve_nba_stats_team(r)
            if not slug or slug not in teams_out:
                continue
            shot_mapped += 1
            teams_out[slug]["off_close_def"][bkey] = {
                "fga_freq": _round_opt(_safe_float(r.get("FGA_FREQUENCY")), 4),
                "fga": _round_opt(_safe_float(r.get("FGA")), 3),
                "fg_pct": _round_opt(_safe_float(r.get("FG_PCT")), 4),
                "efg_pct": _round_opt(_safe_float(r.get("EFG_PCT")), 4),
                "fg2a_freq": _round_opt(_safe_float(r.get("FG2A_FREQUENCY")), 4),
                "fg2_pct": _round_opt(_safe_float(r.get("FG2_PCT")), 4),
                "fg3a_freq": _round_opt(_safe_float(r.get("FG3A_FREQUENCY")), 4),
                "fg3_pct": _round_opt(_safe_float(r.get("FG3_PCT")), 4),
            }

    # Parse leaguedashptteamdefend across 3PT, <6ft Rim, and Overall
    def_mapped = 0
    for dkey, _ in DEFEND_CATEGORIES:
        rows = _parse_result_set(defend_raw.get(dkey) or {})
        for r in rows:
            slug = resolve_nba_stats_team(r)
            if not slug or slug not in teams_out:
                continue
            def_mapped += 1
            fga_k = "FG3A" if dkey == "3pt" else ("FGA_LT_06" if dkey == "rim_lt6" else "D_FGA")
            pct_k = "FG3_PCT" if dkey == "3pt" else ("LT_06_PCT" if dkey == "rim_lt6" else "D_FG_PCT")
            norm_k = "NS_FG3_PCT" if dkey == "3pt" else ("NS_LT_06_PCT" if dkey == "rim_lt6" else "NORMAL_FG_PCT")
            teams_out[slug]["def_tracking"][dkey] = {
                "fga": _round_opt(_safe_float(r.get(fga_k) or r.get("D_FGA")), 3),
                "d_fg_pct": _round_opt(_safe_float(r.get(pct_k) or r.get("D_FG_PCT")), 4),
                "normal_fg_pct": _round_opt(_safe_float(r.get(norm_k) or r.get("NORMAL_FG_PCT")), 4),
                "pct_plusminus": _round_opt(_safe_float(r.get("PLUSMINUS") or r.get("PCT_PLUSMINUS")), 4),
            }

    # Compute summary openness & contest composites per team
    live_teams = 0
    for slug, rec in teams_out.items():
        ocd = rec["off_close_def"]
        dt = rec["def_tracking"]
        wo, op = ocd.get("wide_open") or {}, ocd.get("open") or {}
        tg, vt = ocd.get("tight") or {}, ocd.get("very_tight") or {}
        if wo or op or dt:
            rec["tracking_available"] = True
            live_teams += 1
        wo_f, op_f = wo.get("fga_freq") or 0.0, op.get("fga_freq") or 0.0
        tg_f, vt_f = tg.get("fga_freq") or 0.0, vt.get("fga_freq") or 0.0
        wo_3f, op_3f = wo.get("fg3a_freq") or 0.0, op.get("fg3a_freq") or 0.0
        d3_pm = (dt.get("3pt") or {}).get("pct_plusminus")
        dr_pm = (dt.get("rim_lt6") or {}).get("pct_plusminus")
        rec["summary"] = {
            "wide_open_fga_freq": _round_opt(wo.get("fga_freq"), 4),
            "open_plus_wide_open_fga_freq": _round_opt(wo_f + op_f, 4) if (wo or op) else None,
            "open_plus_wide_open_3pa_freq": _round_opt(wo_3f + op_3f, 4) if (wo or op) else None,
            "contested_fga_freq": _round_opt(tg_f + vt_f, 4) if (tg or vt) else None,
            "tracking_openness_score": _round_opt(1.5 * wo_f + 0.5 * op_f - 0.5 * tg_f - 1.5 * vt_f, 4) if (wo or op or tg or vt) else None,
            "def_3p_diff_pct": d3_pm,
            "def_rim_lt6_diff_pct": dr_pm,
            "tracking_def_contest_score": _round_opt(-(d3_pm or 0.0) - (dr_pm or 0.0), 4) if (d3_pm is not None or dr_pm is not None) else None,
        }

    now_iso = _utc_now_iso()
    return {
        "schema_version": SCHEMA_VERSION,
        "season": int(season),
        "nba_season_used": nba_season_used,
        "as_of_date": now_iso[:10],
        "updated_at": now_iso,
        "source": "stats_nba_com_live" if live_teams >= 25 else "pbp_qsq_fallback",
        "nba_stats_status": "ok" if live_teams >= 25 else "partial_or_empty",
        "nba_stats_error": None,
        "team_count": len(teams_out),
        "live_tracking_teams": live_teams,
        "shot_rows_mapped": shot_mapped,
        "defend_rows_mapped": def_mapped,
        "pbp_qsq_as_of_date": (pbp_qsq_snap or {}).get("as_of_date"),
        "pbp_qsq_baselines": (pbp_qsq_snap or {}).get("league_baselines") or {},
        "teams": teams_out,
    }


def _load_pbp_qsq_safe(season: int) -> Optional[Dict[str, Any]]:
    try:
        from ml.qsq_shot_quality_pit import export_latest_team_qsq_v10

        return export_latest_team_qsq_v10(season=season)
    except Exception as exc:
        logger.warning("Could not load PBP qSQ enrichment: %s", exc)
        return None


def fetch_nba_tracking_qsq(
    season: int = DEFAULT_SEASON,
    *,
    timeout: float = 10.0,
    retries: int = 2,
    session: Optional[requests.Session] = None,
    include_pbp_qsq: bool = True,
) -> Dict[str, Any]:
    """Fetch live `stats.nba.com` defender-distance tracking with `2026-27 -> 2025-26` & PBP fallback."""
    client = session or requests.Session()
    pbp_snap = _load_pbp_qsq_safe(season) if include_pbp_qsq else None
    season_candidates: Tuple[str, ...] = (season_to_nba_str(season), season_to_nba_str(season - 1))
    errors: List[str] = []

    for nba_s in season_candidates:
        try:
            # Probe 3PT defense first to detect empty season or unreachable host quickly
            defend_raw: Dict[str, Dict[str, Any]] = {}
            probe = _request_nba_json(
                client, NBA_DEFEND_URL, _base_defend_params(nba_s, "3 Pointers"),
                timeout=timeout, retries=retries,
            )
            if not _parse_result_set(probe):
                errors.append(f"{nba_s}: leaguedashptteamdefend returned 0 rows")
                continue
            defend_raw["3pt"] = probe
            for dkey, dcat in DEFEND_CATEGORIES[1:]:
                time.sleep(0.35)
                defend_raw[dkey] = _request_nba_json(
                    client, NBA_DEFEND_URL, _base_defend_params(nba_s, dcat),
                    timeout=timeout, retries=retries,
                )
            ptshot_raw: Dict[str, Dict[str, Any]] = {}
            for bkey, bval in CLOSE_DEF_BUCKETS:
                time.sleep(0.35)
                ptshot_raw[bkey] = _request_nba_json(
                    client, NBA_PTSHOT_URL, _base_ptshot_params(nba_s, bval),
                    timeout=timeout, retries=retries,
                )
            return parse_nba_tracking_payloads(
                defend_raw, ptshot_raw, season=season, nba_season_used=nba_s, pbp_qsq_snap=pbp_snap
            )
        except Exception as exc:
            err_msg = f"{nba_s}: {exc}"
            errors.append(err_msg)
            logger.warning("stats.nba.com fetch failed (%s)", err_msg)
            # If the host itself timed out or refused connection, fail fast to fallback
            if "Timeout" in str(exc) or "ConnectionError" in str(exc):
                break

    # Graceful fault-tolerant fallback using verified PBP 2nd-gen qSQ scalars
    fallback = parse_nba_tracking_payloads(
        {}, {}, season=season, nba_season_used=season_candidates[0], pbp_qsq_snap=pbp_snap
    )
    fallback["source"] = "pbp_qsq_fallback"
    fallback["nba_stats_status"] = "timeout_or_unreachable"
    fallback["nba_stats_error"] = " | ".join(errors) if errors else "unknown_error"
    return fallback


def default_tracking_snapshot_path(season: int = DEFAULT_SEASON) -> Path:
    return SNAPSHOTS_DIR / str(int(season)) / "latest_nba_tracking_qsq.json"


def save_nba_tracking_snapshot(payload: Dict[str, Any], out_path: Optional[Path] = None) -> Path:
    """Atomically write `latest_nba_tracking_qsq.json` to disk."""
    season = int(payload.get("season") or DEFAULT_SEASON)
    target = Path(out_path) if out_path is not None else default_tracking_snapshot_path(season)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
        fh.write("\n")
    tmp.replace(target)
    return target


def refresh_nba_tracking_snapshot(
    season: int = DEFAULT_SEASON,
    *,
    out_path: Optional[Path] = None,
    timeout: float = 10.0,
    retries: int = 2,
    session: Optional[requests.Session] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Fetch live tracking (or preserve prior live tracking + refresh PBP qSQ) and persist JSON."""
    target = Path(out_path) if out_path is not None else default_tracking_snapshot_path(season)
    prior_live: Optional[Dict[str, Any]] = None
    if target.is_file():
        try:
            prev = json.loads(target.read_text(encoding="utf-8"))
            if prev.get("live_tracking_teams", 0) >= 25:
                prior_live = prev
        except Exception:
            prior_live = None

    payload = fetch_nba_tracking_qsq(season=season, timeout=timeout, retries=retries, session=session)
    if payload["live_tracking_teams"] < 25 and prior_live is not None:
        # Keep cached live stats.nba.com closest-defender values while updating PBP qSQ
        for slug, rec in payload["teams"].items():
            prev_t = (prior_live.get("teams") or {}).get(slug)
            if prev_t and prev_t.get("tracking_available"):
                rec["off_close_def"] = prev_t.get("off_close_def") or {}
                rec["def_tracking"] = prev_t.get("def_tracking") or {}
                rec["summary"] = prev_t.get("summary") or {}
                rec["tracking_available"] = True
        payload["source"] = "cached_live_plus_pbp_qsq"
        payload["live_tracking_teams"] = int(prior_live.get("live_tracking_teams", 0))
    written = save_nba_tracking_snapshot(payload, out_path=target)
    return written, payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch live stats.nba.com closest-defender qSQ snapshot.")
    parser.add_argument("--season", type=int, default=DEFAULT_SEASON)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--retries", type=int, default=1)
    args = parser.parse_args(argv)
    written, payload = refresh_nba_tracking_snapshot(
        season=args.season, out_path=args.out, timeout=args.timeout, retries=args.retries
    )
    print(
        f"Saved NBA tracking qSQ snapshot -> {written} | source={payload['source']} "
        f"| status={payload['nba_stats_status']} | teams={payload['team_count']} "
        f"| live_tracking_teams={payload['live_tracking_teams']}"
    )
    if payload.get("nba_stats_error"):
        print(f"  nba_stats_error: {payload['nba_stats_error']}")
    top5 = sorted(
        payload["teams"].items(),
        key=lambda kv: float((kv[1].get("pbp_qsq") or {}).get("qsq_net", -99.0)),
        reverse=True,
    )[:5]
    print("  Top 5 PBP qSQ Net:", ", ".join(f"{t.upper()}({v['pbp_qsq'].get('qsq_net', 0):+.4f})" for t, v in top5))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
