#!/usr/bin/env python3
"""Historical NBA Vegas Over/Under (Closing & Opening) & Referee Backfill.

Fetches historical closing/opening game totals (`over_under`, `open_over_under`,
`ou_move`, `over_odds`, `under_odds`) and assigned 3-referee crews (`officials`) for
canonical regular-season NBA games (`season_type == 2`), using ESPN's lightweight
`sports.core.api.espn.com` odds & officials endpoints with automatic fallback to
`site.api.espn.com/.../summary?event={game_id}`. Cached incrementally by `game_id`
into gitignored `data/raw/historical_market_totals.parquet`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import math
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.shared.espn_live_enrichment import parse_pickcenter_odds
from pipelines.shared.espn_nba import ESPN_SUMMARY_URL, HTTP_HEADERS

logger = logging.getLogger(__name__)

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_GAMES_PATH = RAW_DATA_DIR / "canonical_games.parquet"
DEFAULT_OUT_PATH = RAW_DATA_DIR / "historical_market_totals.parquet"
DEFAULT_SEASONS: Tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026, 2027)

ESPN_CORE_ODDS_TMPL = (
    "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/"
    "events/{gid}/competitions/{gid}/odds"
)
ESPN_CORE_OFFICIALS_TMPL = (
    "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/"
    "events/{gid}/competitions/{gid}/officials"
)

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_MIN_VALID_OU, _MAX_VALID_OU = 140.0, 310.0
_THREAD_LOCAL = threading.local()


def _parse_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(float(val)) else None
    s = str(val).strip()
    if not s or s == "--":
        return None
    if s.upper() in {"EVEN", "EV"}:
        return 100.0
    m = _NUM_RE.search(s)
    return float(m.group(0)) if (m and math.isfinite(float(m.group(0)))) else None


def _parse_valid_total(val: Any) -> Optional[float]:
    f = _parse_float(val)
    return round(f, 2) if (f is not None and _MIN_VALID_OU <= f <= _MAX_VALID_OU) else None


def _extract_node_total(node: Any) -> Optional[float]:
    """Extract O/U line from ESPN core open/close node without confusing decimal odds."""
    if not isinstance(node, dict):
        return _parse_valid_total(node)
    for sub, keys in (
        (node.get("total"), ("alternateDisplayValue", "american", "displayValue", "value")),
        (node.get("over"), ("line", "alternateDisplayValue", "displayValue", "value")),
    ):
        if isinstance(sub, dict):
            for k in keys:
                if (cand := _parse_valid_total(sub.get(k))) is not None:
                    return cand
        elif sub is not None and (cand := _parse_valid_total(sub)) is not None:
            return cand
    return None


def _provider_rank(item: Dict[str, Any]) -> Tuple[int, int]:
    """Prefer DraftKings > ESPN BET > Caesars > Consensus > other; reject live odds."""
    prov = item.get("provider") if isinstance(item.get("provider"), dict) else {}
    pid, name = str(prov.get("id") or "").strip(), str(prov.get("name") or "").strip().lower()
    if "live" in name or pid in {"44", "46", "59"}:
        return (99, 99)
    ho = 0 if _extract_node_total(item.get("open")) is not None else 1
    if pid in {"100", "40"} or "draftkings" in name: return (0, ho)
    if pid == "58" or "espn bet" in name: return (1, ho)
    if pid in {"38", "31", "52", "45"} or "caesars" in name: return (2, ho)
    if pid == "1004" or "consensus" in name: return (3, ho)
    return (4, ho) if any(k in name for k in ("mgm", "fanduel", "pointsbet")) else (5, ho)


def parse_core_odds_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Extract closing/opening O/U and over/under American odds from ESPN core odds JSON."""
    cands: List[Tuple[Tuple[int, int], Dict[str, Any], float]] = []
    for it in payload.get("items") or []:
        if not isinstance(it, dict):
            continue
        rank = _provider_rank(it)
        if rank[0] >= 99:
            continue
        ou = _parse_valid_total(it.get("overUnder")) or _extract_node_total(it.get("close"))
        if ou is not None:
            cands.append((rank, it, ou))
    if not cands:
        return {}
    cands.sort(key=lambda x: x[0])
    _, chosen, ou = cands[0]
    prov = chosen.get("provider") if isinstance(chosen.get("provider"), dict) else {}
    open_ou = _extract_node_total(chosen.get("open"))
    if open_ou is None:
        for _, other, _ in cands[1:]:
            if (open_ou := _extract_node_total(other.get("open"))) is not None:
                break
    return {
        "provider": str(prov.get("name") or "Unknown"),
        "over_under": ou,
        "open_over_under": open_ou,
        "over_odds": _parse_float(chosen.get("overOdds")),
        "under_odds": _parse_float(chosen.get("underOdds")),
    }


def parse_officials_names(items: Sequence[Any]) -> List[str]:
    names: List[str] = []
    for it in items or []:
        if not isinstance(it, dict):
            continue
        raw = it.get("fullName") or it.get("displayName") or f"{it.get('firstName') or ''} {it.get('lastName') or ''}"
        clean = " ".join(str(raw).split()).strip()
        if clean and clean not in names:
            names.append(clean)
    return names[:4]


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update(HTTP_HEADERS)
        _THREAD_LOCAL.session = sess
    return sess


def _fetch_json_retry(
    url: str, *, params: Optional[Dict[str, Any]] = None, timeout: float = 12.0, retries: int = 3
) -> Optional[Dict[str, Any]]:
    sess = _get_session()
    for attempt in range(retries):
        try:
            resp = sess.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (400, 404):
                return None
        except requests.RequestException:
            pass
        if attempt + 1 < retries:
            time.sleep(0.25 * (2**attempt))
    return None


def fetch_single_game_market_totals(
    game_row: Dict[str, Any], *, fetch_officials: bool = True, timeout: float = 12.0
) -> Dict[str, Any]:
    """Fetch closing/opening O/U, odds & referee crew for one canonical regular-season game."""
    gid = str(game_row["game_id"])
    odds_info: Dict[str, Any] = {}
    officials: List[str] = []
    source = "none"

    if (core_odds := _fetch_json_retry(ESPN_CORE_ODDS_TMPL.format(gid=gid), timeout=timeout)):
        odds_info = parse_core_odds_payload(core_odds)
        if odds_info:
            source = "espn_core"
    if fetch_officials and (core_off := _fetch_json_retry(ESPN_CORE_OFFICIALS_TMPL.format(gid=gid), timeout=timeout)):
        officials = parse_officials_names(core_off.get("items") or [])

    if (not odds_info) or (fetch_officials and not officials):
        if (raw_sum := _fetch_json_retry(ESPN_SUMMARY_URL, params={"event": gid}, timeout=timeout)):
            if not odds_info:
                pc = parse_pickcenter_odds(raw_sum)
                if (ou_sum := _parse_valid_total(pc.get("over_under"))) is not None:
                    odds_info = {
                        "provider": str(pc.get("provider") or "DraftKings"),
                        "over_under": ou_sum,
                        "open_over_under": _parse_valid_total(pc.get("open_over_under")),
                        "over_odds": _parse_float(pc.get("over_odds")),
                        "under_odds": _parse_float(pc.get("under_odds")),
                    }
                    source = "espn_summary"
            if fetch_officials and not officials:
                ginfo = raw_sum.get("gameInfo") if isinstance(raw_sum.get("gameInfo"), dict) else {}
                officials = parse_officials_names(ginfo.get("officials") or [])

    h_score, a_score = float(game_row["home_score"]), float(game_row["away_score"])
    actual_total = h_score + a_score
    ou, open_ou = odds_info.get("over_under"), odds_info.get("open_over_under")
    ou_move = round(ou - open_ou, 2) if (ou is not None and open_ou is not None) else float("nan")
    is_over = float("nan") if (ou is None or actual_total == ou) else (1.0 if actual_total > ou else 0.0)
    return {
        "game_id": gid, "season": int(game_row["season"]), "game_date": str(game_row["game_date"])[:10],
        "home_team": str(game_row["home_team"]), "away_team": str(game_row["away_team"]),
        "home_score": h_score, "away_score": a_score, "actual_total": actual_total,
        "over_under": float(ou) if ou is not None else float("nan"),
        "open_over_under": float(open_ou) if open_ou is not None else float("nan"),
        "ou_move": ou_move,
        "over_odds": float(odds_info["over_odds"]) if odds_info.get("over_odds") is not None else float("nan"),
        "under_odds": float(odds_info["under_odds"]) if odds_info.get("under_odds") is not None else float("nan"),
        "is_over": is_over, "officials": officials, "officials_json": json.dumps(officials, ensure_ascii=True),
        "n_officials": len(officials), "provider": str(odds_info.get("provider") or ""), "source": source,
    }


def _materialize_frame(by_id: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    if not by_id:
        return pd.DataFrame()
    return pd.DataFrame(list(by_id.values())).sort_values(["season", "game_date", "game_id"]).reset_index(drop=True)


def _save_atomic_parquet(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out_path)


def backfill_historical_totals(
    *,
    games_path: Path = DEFAULT_GAMES_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
    seasons: Sequence[int] = DEFAULT_SEASONS,
    officials_seasons: Optional[Sequence[int]] = None,
    max_workers: int = 20,
    timeout: float = 12.0,
    checkpoint_every: int = 500,
    refresh_missing: bool = True,
) -> pd.DataFrame:
    """Incrementally backfill historical Vegas O/U & referee crews into parquet."""
    t0 = time.perf_counter()
    games = pd.read_parquet(games_path)
    rs = games[(games["season_type"] == 2) & (games["season"].isin([int(s) for s in seasons]))].copy()
    rs["game_id"], rs["game_date"] = rs["game_id"].astype(str), rs["game_date"].astype(str).str[:10]
    rs = rs.sort_values(["season", "game_date", "game_id"]).reset_index(drop=True)
    ref_set = set(int(s) for s in (officials_seasons if officials_seasons is not None else seasons))

    cached: Dict[str, Dict[str, Any]] = {}
    if out_path.is_file():
        prev = pd.read_parquet(out_path)
        prev["game_id"] = prev["game_id"].astype(str)
        for rec in prev.to_dict(orient="records"):
            offs = rec.get("officials")
            rec["officials"] = [str(x) for x in (offs.tolist() if isinstance(offs, np.ndarray) else (offs or []))]
            cached[str(rec["game_id"])] = rec

    todo: List[Tuple[Dict[str, Any], bool]] = []
    for rec in rs.to_dict(orient="records"):
        gid, want_refs = str(rec["game_id"]), int(rec["season"]) in ref_set
        prev_row = cached.get(gid)
        if prev_row is not None:
            has_ou = pd.notna(prev_row.get("over_under"))
            has_refs = (not want_refs) or (len(prev_row.get("officials") or []) >= 2)
            if (has_ou and has_refs) or not refresh_missing:
                continue
        todo.append((rec, want_refs))

    logger.info("Backfill targets=%d cached=%d to_fetch=%d workers=%d", len(rs), len(cached), len(todo), max_workers)
    if todo:
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(fetch_single_game_market_totals, r, fetch_officials=w, timeout=timeout) for r, w in todo]
            for fut in concurrent.futures.as_completed(futs):
                row = fut.result()
                cached[row["game_id"]] = row
                done += 1
                if done % checkpoint_every == 0:
                    _save_atomic_parquet(_materialize_frame(cached), out_path)
                    logger.info("Checkpoint %d/%d (%.1fs)", done, len(todo), time.perf_counter() - t0)

    out_df = _materialize_frame(cached)
    _save_atomic_parquet(out_df, out_path)
    logger.info("Saved %d rows to %s in %.1fs", len(out_df), out_path, time.perf_counter() - t0)
    return out_df


def summarize_coverage(df: pd.DataFrame) -> Dict[int, Dict[str, Any]]:
    summary: Dict[int, Dict[str, Any]] = {}
    for season, grp in df.groupby("season", sort=True):
        n = int(len(grp))
        n_ou, n_op, n_r = int(grp["over_under"].notna().sum()), int(grp["open_over_under"].notna().sum()), int((grp["n_officials"] >= 3).sum())
        summary[int(season)] = {
            "games": n, "closing_ou": n_ou, "closing_ou_pct": round(100.0 * n_ou / max(1, n), 2),
            "opening_ou": n_op, "opening_ou_pct": round(100.0 * n_op / max(1, n), 2),
            "refs_3": n_r, "refs_3_pct": round(100.0 * n_r / max(1, n), 2),
        }
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Backfill historical NBA Vegas O/U & referee crews.")
    ap.add_argument("--seasons", default="2021,2022,2023,2024,2025,2026,2027")
    ap.add_argument("--officials-seasons", default="")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--out", default=str(DEFAULT_OUT_PATH))
    ap.add_argument("--no-refresh-missing", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    seasons = [int(s.strip()) for s in args.seasons.split(",") if s.strip()]
    off_s = [int(s.strip()) for s in args.officials_seasons.split(",") if s.strip()] if args.officials_seasons.strip() else seasons
    df = backfill_historical_totals(
        out_path=Path(args.out), seasons=seasons, officials_seasons=off_s,
        max_workers=args.workers, refresh_missing=not args.no_refresh_missing,
    )
    print(json.dumps({"total_rows": len(df), "coverage_by_season": summarize_coverage(df)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
