#!/usr/bin/env python3
"""HoopsLab BET-Tier Alert Agent (macOS Notification + iMessage + ntfy.sh + Audit Log).

Zero-spam deduplicated alerting agent supporting:
  - `--mode pretip`: Scans today's Bet Card (local or remote API) and dispatches ONLY `BET`-tier signals
    (Near-Open Totals >=4pt, Healthy ML Dogs >=6pp on Kalshi 1%, ATS >=3pt, Live REGRESSION_BUY / 2H TRUST_80).
  - `--mode watch-live`: Polls live NBA games every `--interval` seconds during active games, alerting once
    per qualifying `REGRESSION_BUY` or Halftime `2H TRUST_80` trigger.
  - `--mode morning-recap`: Sends one daily summary of yesterday's graded W-L/CLV + any fresh Opening O/U BETs.
  - `--mode test`: Sends a single verification ping across configured sinks.

Secrets/recipients are read strictly from environment variables or `~/.config/hoopslab/alerts.env` (never git).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.slate_helpers import current_nba_date_et

logger = logging.getLogger(__name__)

LOGS_DIR = REPO_ROOT / "data" / "logs"
DEFAULT_STATE_PATH = LOGS_DIR / "alert_state.json"
DEFAULT_AUDIT_LOG = LOGS_DIR / "bet_alerts.jsonl"
DEFAULT_ENV_FILE = Path.home() / ".config" / "hoopslab" / "alerts.env"
LIVE_SITE_URL = "https://hoopslab.taajcheema.com/bets"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_local_env(env_path: Path = DEFAULT_ENV_FILE) -> None:
    """Load simple KEY=VALUE lines from `~/.config/hoopslab/alerts.env` without overriding existing env."""
    if not env_path.is_file():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip().removeprefix("export ").strip()
            val = v.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception as exc:
        logger.debug("Ignoring unreadable alerts env file %s: %s", env_path, exc)


def load_alert_state(state_path: Path = DEFAULT_STATE_PATH) -> Dict[str, Any]:
    if not state_path.is_file():
        return {"schema_version": 1, "sent": {}}
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("sent"), dict):
            return raw
    except Exception:
        pass
    return {"schema_version": 1, "sent": {}}


def save_alert_state(state: Dict[str, Any], state_path: Path = DEFAULT_STATE_PATH) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    # Prune entries older than 7 days to keep file tiny
    sent = state.get("sent") or {}
    if len(sent) > 400:
        ordered = sorted(sent.items(), key=lambda kv: str((kv[1] or {}).get("sent_at", "")))
        state["sent"] = dict(ordered[-300:])
    state["updated_at"] = _utc_now_iso()
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(state_path)


def append_audit_log(entry: Dict[str, Any], log_path: Path = DEFAULT_AUDIT_LOG) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def should_dispatch_signal(
    sig: Mapping[str, Any],
    slate_date: str,
    state: Mapping[str, Any],
) -> Tuple[bool, str]:
    """Deduplicate alerts; re-fire ONLY if edge improved >=1.5 pts / +3pp EV or pick flipped."""
    key = f"{slate_date}:{sig.get('signal_id')}"
    prev = (state.get("sent") or {}).get(key)
    if not isinstance(prev, Mapping):
        return True, "new_signal"
    if str(prev.get("pick_label")) != str(sig.get("pick_label")):
        return True, "pick_changed"
    prev_ev = float(prev.get("ev_pct", 0.0) or 0.0)
    cur_ev = float(sig.get("ev_pct", 0.0) or 0.0)
    prev_edge = float(prev.get("edge_value", 0.0) or 0.0)
    cur_edge = float(sig.get("edge_value", 0.0) or 0.0)
    if (cur_ev - prev_ev) >= 3.0 or (cur_edge - prev_edge) >= 1.5:
        return True, "edge_improved"
    return False, "duplicate_suppressed"


def mark_dispatched(sig: Mapping[str, Any], slate_date: str, state: Dict[str, Any]) -> None:
    key = f"{slate_date}:{sig.get('signal_id')}"
    state.setdefault("sent", {})[key] = {
        "sent_at": _utc_now_iso(),
        "pick_label": sig.get("pick_label"),
        "ev_pct": sig.get("ev_pct"),
        "edge_value": sig.get("edge_value"),
        "market": sig.get("market"),
    }


def format_signal_alert(sig: Mapping[str, Any]) -> Tuple[str, str]:
    """Return `(title, body)` concise actionable message for one qualifying BET."""
    matchup = f"{sig.get('away_abbr', '?')} @ {sig.get('home_abbr', '?')}"
    title = f"HoopsLab BET · {matchup} · {sig.get('pick_label', '')}"
    props_tag = " · Props Auto-Adj" if sig.get("props_auto_applied") else ""
    body = (
        f"{sig.get('pick_label')} ({sig.get('edge_display')}, +{float(sig.get('ev_pct', 0.0)):.1f}% EV) | "
        f"Stake: {float(sig.get('kelly_units', 0.0)):.2f}u (${float(sig.get('stake_dollars', 0.0)):.0f}) | "
        f"{sig.get('venue_hint')} · {sig.get('timing')}{props_tag}\n"
        f"{sig.get('model_line')} vs {sig.get('market_line')} · {LIVE_SITE_URL}"
    )
    return title, body


def _esc_applescript(text: str) -> str:
    return str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def send_macos_notification(title: str, body: str) -> bool:
    if sys.platform != "darwin":
        return False
    script = f'display notification "{_esc_applescript(body)}" with title "{_esc_applescript(title)}" sound name "Glass"'
    try:
        subprocess.run(["osascript", "-e", script], check=True, timeout=8, capture_output=True)
        return True
    except Exception as exc:
        logger.warning("macOS notification failed: %s", exc)
        return False


def send_imessage(recipient: str, text: str) -> bool:
    if sys.platform != "darwin" or not recipient.strip():
        return False
    script = (
        'tell application "Messages"\n'
        '  set targetService to 1st account whose service type = iMessage\n'
        f'  set targetBuddy to participant "{_esc_applescript(recipient.strip())}" of targetService\n'
        f'  send "{_esc_applescript(text)}" to targetBuddy\n'
        'end tell'
    )
    try:
        subprocess.run(["osascript", "-e", script], check=True, timeout=12, capture_output=True)
        return True
    except Exception as exc:
        logger.warning("iMessage dispatch failed: %s", exc)
        return False


def send_ntfy(topic: str, title: str, body: str, *, session: Optional[requests.Session] = None) -> bool:
    clean = topic.strip().strip("/")
    if not clean:
        return False
    url = clean if clean.startswith(("http://", "https://")) else f"https://ntfy.sh/{clean}"
    client = session or requests.Session()
    try:
        resp = client.post(
            url,
            data=body.encode("utf-8"),
            headers={"Title": title[:120], "Priority": "high", "Click": LIVE_SITE_URL, "Tags": "basketball,chart_with_upwards_trend"},
            timeout=10,
        )
        return 200 <= resp.status_code < 300
    except Exception as exc:
        logger.warning("ntfy push failed: %s", exc)
        return False


def send_discord(webhook_url: str, title: str, body: str, *, session: Optional[requests.Session] = None) -> bool:
    if not webhook_url.strip():
        return False
    client = session or requests.Session()
    try:
        resp = client.post(webhook_url.strip(), json={"content": f"**{title}**\n{body}"}, timeout=10)
        return 200 <= resp.status_code < 300
    except Exception as exc:
        logger.warning("Discord webhook failed: %s", exc)
        return False


def dispatch_message(
    title: str,
    body: str,
    *,
    sinks: Sequence[str],
    dry_run: bool = False,
    session: Optional[requests.Session] = None,
) -> Dict[str, bool]:
    """Deliver `(title, body)` across configured sinks; never logs secret values."""
    results: Dict[str, bool] = {}
    if dry_run:
        print(f"[DRY-RUN] {title}\n  {body}")
        return {"dry_run": True}

    imsg_to = os.environ.get("HOOPSLAB_IMESSAGE_TO", "").strip()
    ntfy_topic = os.environ.get("HOOPSLAB_NTFY_TOPIC", "").strip()
    discord_url = os.environ.get("HOOPSLAB_DISCORD_WEBHOOK", "").strip()

    for sink in sinks:
        s = sink.strip().lower()
        if s == "macos":
            results["macos"] = send_macos_notification(title, body)
        elif s == "imessage" and imsg_to:
            results["imessage"] = send_imessage(imsg_to, f"{title}\n{body}")
        elif s == "ntfy" and ntfy_topic:
            results["ntfy"] = send_ntfy(ntfy_topic, title, body, session=session)
        elif s == "discord" and discord_url:
            results["discord"] = send_discord(discord_url, title, body, session=session)
        elif s == "stdout":
            print(f"[ALERT] {title}\n  {body}")
            results["stdout"] = True
    return results


def fetch_bet_card(
    *,
    api_url: Optional[str] = None,
    bankroll: float = 1000.0,
    kelly_fraction: float = 0.25,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Fetch Bet Card from remote Render API if `api_url` set, else compute locally in-process."""
    if api_url and api_url.strip():
        base = api_url.strip().rstrip("/")
        url = f"{base}/api/bets/card?apply_props_oracle=true&bankroll={bankroll}&kelly_fraction={kelly_fraction}"
        client = session or requests.Session()
        try:
            resp = client.get(url, timeout=45)
            if resp.status_code == 200:
                return resp.json()
        except Exception as exc:
            logger.warning("Remote API fetch failed (%s), falling back to local engine", exc)
    from api.shared.bet_card_service import build_daily_bet_card

    return build_daily_bet_card(apply_props_oracle=True, bankroll=bankroll, kelly_fraction=kelly_fraction)


def run_alert_pass(
    *,
    mode: str = "pretip",
    sinks: Sequence[str] = ("macos", "imessage", "ntfy", "discord", "stdout"),
    include_leans: bool = False,
    dry_run: bool = False,
    api_url: Optional[str] = None,
    bankroll: float = 1000.0,
    kelly_fraction: float = 0.25,
    state_path: Path = DEFAULT_STATE_PATH,
    audit_path: Path = DEFAULT_AUDIT_LOG,
    allow_future_date: bool = False,
    card_override: Optional[Dict[str, Any]] = None,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Run one alert check pass (pretip, live-once, morning-recap, or test)."""
    if mode == "test":
        title = "HoopsLab Alert Agent · Test Ping"
        body = f"BET-only alert pipeline online ({_utc_now_iso()[:16]}Z) · {LIVE_SITE_URL}"
        res = dispatch_message(title, body, sinks=sinks, dry_run=dry_run, session=session)
        return {"mode": "test", "dispatched": 1, "sinks": res}

    card = card_override if card_override is not None else fetch_bet_card(
        api_url=api_url, bankroll=bankroll, kelly_fraction=kelly_fraction, session=session
    )
    today_et = current_nba_date_et()
    slate_date = str(card.get("date") or today_et)[:10]
    state = load_alert_state(state_path)

    # Guard against alerting on future-day Kalshi fallback slates (e.g., Dec 27 game firing on Dec 25!)
    if not allow_future_date and card_override is None and slate_date > today_et:
        logger.info("Skipping future slate_date=%s (today_et=%s)", slate_date, today_et)
        return {
            "mode": mode,
            "date": slate_date,
            "candidates": 0,
            "dispatched": 0,
            "suppressed": 0,
            "skipped_future_date": True,
            "alerts": [],
        }

    candidates: List[Dict[str, Any]] = list(card.get("bets") or [])
    if include_leans:
        candidates.extend(card.get("leans") or [])
    if mode == "live-once":
        candidates = [c for c in candidates if str(c.get("market")) in ("LIVE_48M", "SECOND_HALF")]
    else:
        # Skip completed games so historical post-game reviews don't spam alerts
        candidates = [c for c in candidates if str(c.get("state")) != "post"]

    dispatched: List[Dict[str, Any]] = []
    suppressed = 0

    for sig in candidates:
        ok, reason = should_dispatch_signal(sig, slate_date, state)
        if not ok:
            suppressed += 1
            continue
        title, body = format_signal_alert(sig)
        sink_res = dispatch_message(title, body, sinks=sinks, dry_run=dry_run, session=session)
        if not dry_run:
            mark_dispatched(sig, slate_date, state)
        rec = {
            "timestamp": _utc_now_iso(),
            "mode": mode,
            "date": slate_date,
            "reason": reason,
            "signal_id": sig.get("signal_id"),
            "market": sig.get("market"),
            "pick_label": sig.get("pick_label"),
            "ev_pct": sig.get("ev_pct"),
            "kelly_units": sig.get("kelly_units"),
            "sinks": sink_res,
        }
        append_audit_log(rec, audit_path)
        dispatched.append(rec)

    if mode == "morning-recap":
        ledger = (card.get("ledger_summary") or {}).get("combined") if isinstance(card.get("ledger_summary"), dict) else None
        recap_key = f"{slate_date}:morning_recap"
        if recap_key not in (state.get("sent") or {}):
            if ledger and int(ledger.get("decided_bets", 0) or 0) > 0:
                clv_s = f"{float(ledger['avg_clv_pts']):+.2f}pt" if ledger.get("avg_clv_pts") is not None else "—"
                l_txt = f"Ledger: {ledger['decided_bets']} bets · {float(ledger['profit_units_1u']):+.2f}u · CLV {clv_s}"
            else:
                l_txt = "Ledger: awaiting first graded v10 pre-tip slate"
            title = f"HoopsLab Morning Recap · {slate_date}"
            body = f"{l_txt} | Today: {card.get('bets_count', 0)} BETs, {card.get('leans_count', 0)} leans · {LIVE_SITE_URL}"
            dispatch_message(title, body, sinks=sinks, dry_run=dry_run, session=session)
            if not dry_run:
                state.setdefault("sent", {})[recap_key] = {"sent_at": _utc_now_iso(), "pick_label": "morning_recap"}

    if not dry_run:
        save_alert_state(state, state_path)
        if mode == "live-once" and dispatched:
            try:
                from pipelines.auto_paper_trader import run_auto_paper_pass

                run_auto_paper_pass(mode="run", live_only=True, card_override=card)
            except Exception as exc:
                logger.debug("Non-fatal live auto-paper sync skipped: %s", exc)

    return {
        "mode": mode,
        "date": slate_date,
        "candidates": len(candidates),
        "dispatched": len(dispatched),
        "suppressed": suppressed,
        "alerts": dispatched,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    load_local_env()
    parser = argparse.ArgumentParser(description="HoopsLab BET-tier Alert Agent.")
    parser.add_argument("--mode", choices=("pretip", "live-once", "watch-live", "morning-recap", "test"), default="pretip")
    parser.add_argument("--sinks", default="macos,imessage,ntfy,discord,stdout", help="Comma-separated sinks")
    parser.add_argument("--include-leans", action="store_true", help="Also alert on LEAN plays (default BET-only)")
    parser.add_argument("--dry-run", action="store_true", help="Print alerts without external dispatch or state mutation")
    parser.add_argument("--api-url", default=os.environ.get("HOOPSLAB_API_URL", ""), help="Optional remote API URL")
    parser.add_argument("--bankroll", type=float, default=float(os.environ.get("HOOPSLAB_BANKROLL", "1000")))
    parser.add_argument("--kelly", type=float, default=float(os.environ.get("HOOPSLAB_KELLY", "0.25")))
    parser.add_argument("--interval", type=int, default=120, help="Seconds between polls in watch-live mode")
    parser.add_argument("--max-polls", type=int, default=180, help="Max polls in watch-live mode (~6h default)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sinks = [s.strip() for s in args.sinks.split(",") if s.strip()]

    if args.mode == "watch-live":
        for i in range(max(1, args.max_polls)):
            res = run_alert_pass(
                mode="live-once", sinks=sinks, include_leans=args.include_leans,
                dry_run=args.dry_run, api_url=args.api_url or None,
                bankroll=args.bankroll, kelly_fraction=args.kelly,
            )
            logger.info("Live poll %d: dispatched=%d suppressed=%d", i + 1, res["dispatched"], res["suppressed"])
            if i + 1 < args.max_polls:
                time.sleep(max(30, args.interval))
        return 0

    res = run_alert_pass(
        mode=args.mode, sinks=sinks, include_leans=args.include_leans,
        dry_run=args.dry_run, api_url=args.api_url or None,
        bankroll=args.bankroll, kelly_fraction=args.kelly,
    )
    print(f"Alert pass complete ({res['mode']}): dispatched={res['dispatched']} suppressed={res.get('suppressed', 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
