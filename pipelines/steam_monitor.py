#!/usr/bin/env python3
"""Kalshi NBA single-game (`KXNBAGAME`) & championship futures (`KXNBA`) steam monitor.

Captures live Kalshi public market odds, appends single-game snapshots to
`data/snapshots/{season}/line_steam_history.jsonl`, updates
`latest_kalshi_games.json` and `latest_kalshi_futures.json`, and reports
pre-tip steam alerts (`>= 6.0 pp` high, `>= 10.0 pp` critical).

Usage:
  .venv/bin/python pipelines/steam_monitor.py --snapshot
  .venv/bin/python pipelines/steam_monitor.py --check
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.shared.espn_nba import fetch_scoreboard
from pipelines.shared.kalshi_nba import (
    SNAPSHOTS_DIR,
    apply_pretip_guard,
    load_game_states_from_snapshots,
    snapshot_kalshi_markets,
)

logger = logging.getLogger(__name__)
_ET_TZ = ZoneInfo("America/New_York")


def fetch_live_espn_game_states(
    season: int = 2027,
    *,
    snapshots_dir: Optional[Path] = None,
    session: Optional[requests.Session] = None,
) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    """Build current `(game_date, home_team, away_team) -> {state, start_time}` from snapshots + live ESPN."""
    out_dir = snapshots_dir or (SNAPSHOTS_DIR / str(int(season)))
    states = load_game_states_from_snapshots(out_dir)
    today_et = datetime.now(_ET_TZ).strftime("%Y-%m-%d")
    try:
        sb = fetch_scoreboard(today_et, timeout=10, session=session)
        for g in sb.get("games") or []:
            h = (g.get("home") or {}).get("team_id")
            a = (g.get("away") or {}).get("team_id")
            gd = str(g.get("game_date") or today_et)[:10]
            if h and a:
                rec = {
                    "state": str(g.get("state") or "pre").lower(),
                    "start_time": g.get("start_time"),
                    "event_id": str(g.get("event_id") or ""),
                    "game_date": gd,
                }
                states[(gd, h, a)] = rec
                states[("", h, a)] = rec
    except Exception as exc:
        logger.warning("Could not refresh live ESPN scoreboard for pre-tip guard (using local snapshots): %s", exc)
    return states


def run_steam_snapshot(
    season: int = 2027,
    *,
    snapshots_dir: Optional[Path] = None,
    append_history: bool = True,
    session: Optional[requests.Session] = None,
    game_states: Optional[Dict[Tuple[str, str, str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run Kalshi snapshot with ESPN `state == 'pre'` / tipoff-time guard."""
    client = session or requests.Session()
    states = game_states if game_states is not None else fetch_live_espn_game_states(
        season=season, snapshots_dir=snapshots_dir, session=client
    )
    return snapshot_kalshi_markets(
        season=season,
        snapshots_dir=snapshots_dir,
        append_history=append_history,
        session=client,
        game_states=states,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Monitor Kalshi NBA KXNBAGAME steam and KXNBA futures.")
    parser.add_argument("--season", type=int, default=2027, help="Target NBA season year (default: 2027)")
    parser.add_argument("--snapshot", action="store_true", help="Fetch live Kalshi odds and append steam snapshot")
    parser.add_argument("--check", action="store_true", help="Inspect current steam alerts without writing history")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.check and not args.snapshot:
        games_path = SNAPSHOTS_DIR / str(args.season) / "latest_kalshi_games.json"
        if not games_path.exists():
            print(f"No snapshot found at {games_path}; run with --snapshot first.")
            return 1
        with open(games_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        alerts = [g for g in payload.get("games", []) if g.get("has_alert")]
        print(
            f"Steam check (season={args.season}): {payload.get('games_count', 0)} games, "
            f"{len(alerts)} active alerts"
        )
        for a in alerts:
            pt_tag = "LOCKED" if a.get("pretip_locked") else "PRE"
            pt_p = a.get("pretip_home_prob")
            pt_str = f"{pt_p:.1%}" if isinstance(pt_p, (int, float)) else "n/a"
            print(
                f"  [{a['severity'].upper()} {pt_tag}] {a['away_team']}@{a['home_team']} "
                f"({a['game_date']}): {a['opening_home_prob']:.1%} -> live={a['market_home_prob']:.1%} "
                f"pretip={pt_str} ({a['delta_pp']:+.2f} pp, n={a['snapshots_count']})"
            )
        return 0

    result = run_steam_snapshot(season=args.season, append_history=True)
    print(
        f"Kalshi snapshot complete (season={args.season}): "
        f"{result['games_count']} KXNBAGAME markets, {result['futures_count']} KXNBA futures, "
        f"{result['alerts_count']} alerts, {result['history_rows']} history rows"
    )
    for alert in result["alerts"]:
        print(
            f"  [STEAM {alert['severity'].upper()}] {alert['away_team']}@{alert['home_team']}: "
            f"{alert['delta_pp']:+.2f} pp ({alert['ticker']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
