#!/usr/bin/env python3
"""Hands-free $1,000 Automated Paper-Trading Bot with realistic Kalshi orderbook fills.

Reads live `BET`-tier signals from HoopsLab's Bet Card + live Kalshi `KXNBAGAME` bid/ask
quotes (`data/snapshots/{season}/latest_kalshi_games.json`), enforces strict quant risk
guardrails, logs realistic fills, and auto-grades settled games via ESPN finals:

  - Kalshi ML / Live 48m: simulates realistic `min(ask, bid + 1¢)` limit fill (never fantasy
    midpoint), requires spread <= 8¢ and volume >= $500, and verifies EV > 0 at actual fill.
  - Near-Open Totals (>=4pt) & Shock ATS (>=3pt): logs realistic `-110` fill at live line.
  - Hard Risk Caps: Flat 1% ($10 on $1k) default sizing, max 2%/game, max 5%/day exposure,
    automatic -20% stop-loss circuit breaker, and strict `(game_date, signal_id)` dedup.
  - Persistent Ledger: `data/logs/paper_trades_2027.jsonl` & `data/logs/paper_trades_summary.json`.

Usage:
  .venv/bin/python pipelines/auto_paper_trader.py --mode run
  .venv/bin/python pipelines/auto_paper_trader.py --mode grade
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.bet_card_service import build_daily_bet_card
from api.shared.paper_trader_helpers import fill_payout_b, grade_paper_bets_batch
from api.shared.slate_helpers import current_nba_date_et

logger = logging.getLogger(__name__)

LOGS_DIR = REPO_ROOT / "data" / "logs"
SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots"
DEFAULT_TRADES_PATH = LOGS_DIR / "paper_trades_2027.jsonl"
DEFAULT_SUMMARY_PATH = LOGS_DIR / "paper_trades_summary.json"

DEFAULT_START_BANKROLL = 1000.0
DEFAULT_STAKE_PCT = 0.01  # Flat 1% ($10 on $1,000) for Phase 1
MAX_GAME_EXPOSURE_PCT = 0.02
MAX_DAY_EXPOSURE_PCT = 0.05
STOP_LOSS_DD_PCT = 20.0
MAX_KALSHI_SPREAD_CENTS = 8.0
MIN_KALSHI_VOLUME = 500.0


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def _write_jsonl_atomic(rows: Sequence[Mapping[str, Any]], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    tmp.replace(dest)
    return dest


def _write_json_atomic(payload: Mapping[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def _load_kalshi_orderbooks(season: int = 2027) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Index live Kalshi `KXNBAGAME` bid/ask orderbook quotes by `(home_team, away_team)`."""
    path = SNAPSHOTS_DIR / str(int(season)) / "latest_kalshi_games.json"
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for g in raw.get("games") or []:
        if not isinstance(g, dict):
            continue
        h = str(g.get("home_team") or "").strip().lower()
        a = str(g.get("away_team") or "").strip().lower()
        if h and a:
            out[(h, a)] = g
    return out


def compute_ledger_summary(
    trades: Sequence[Mapping[str, Any]],
    *,
    start_bankroll: float = DEFAULT_START_BANKROLL,
) -> Dict[str, Any]:
    """Compute virtual $1,000 bankroll equity, ROI, real-fill CLV, drawdown & 50-bet gate."""
    ordered = sorted(trades, key=lambda r: str(r.get("created_at") or ""))
    wins = losses = pushes = pending = 0
    pending_exp = realized_pnl = staked_settled = 0.0
    clv_pts: List[float] = []
    clv_pp: List[float] = []

    eq = float(start_bankroll)
    peak = eq
    max_dd = 0.0
    for r in ordered:
        st = str(r.get("status") or "pending").lower()
        stk = float(r.get("stake_dollars", 0.0) or 0.0)
        if st == "pending":
            pending += 1
            pending_exp += stk
            continue
        pnl = float(r.get("pnl_dollars", 0.0) or 0.0)
        realized_pnl += pnl
        eq += pnl
        if eq > peak:
            peak = eq
        if peak > 0:
            max_dd = max(max_dd, ((peak - eq) / peak) * 100.0)
        if st == "win":
            wins += 1
            staked_settled += stk
        elif st == "loss":
            losses += 1
            staked_settled += stk
        elif st == "push":
            pushes += 1
        cv = r.get("clv_value")
        if cv is not None:
            try:
                fcv = float(cv)
                if str(r.get("clv_unit") or "") == "pp":
                    clv_pp.append(fcv)
                else:
                    clv_pts.append(fcv)
            except (TypeError, ValueError):
                pass

    settled = wins + losses
    cur_bank = round(float(start_bankroll) + realized_pnl, 2)
    roi_pct = round(100.0 * realized_pnl / staked_settled, 2) if staked_settled > 0 else None
    avg_clv_pts = round(sum(clv_pts) / len(clv_pts), 2) if clv_pts else None
    avg_clv_pp = round(sum(clv_pp) / len(clv_pp), 2) if clv_pp else None
    dd_from_start = ((start_bankroll - cur_bank) / start_bankroll) * 100.0 if start_bankroll > 0 else 0.0
    cb_tripped = dd_from_start >= STOP_LOSS_DD_PCT
    clv_pos = (avg_clv_pts is not None and avg_clv_pts > 0.0) or (avg_clv_pp is not None and avg_clv_pp > 0.0)
    grad_passed = (settled >= 50) and ((roi_pct or -1.0) > 0.0) and clv_pos and (not cb_tripped)

    return {
        "schema_version": 1,
        "updated_at": _utc_now_iso(),
        "start_bankroll": round(float(start_bankroll), 2),
        "current_bankroll": cur_bank,
        "pending_exposure": round(pending_exp, 2),
        "available_cash": round(max(0.0, cur_bank - pending_exp), 2),
        "realized_pnl": round(realized_pnl, 2),
        "total_staked_settled": round(staked_settled, 2),
        "roi_pct": roi_pct,
        "total_trades": len(ordered),
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "pending_count": pending,
        "settled_count": settled,
        "avg_clv_pts": avg_clv_pts,
        "avg_clv_pp": avg_clv_pp,
        "max_dd_pct": round(max_dd, 1),
        "circuit_breaker_tripped": cb_tripped,
        "graduation_pct": min(100, int(round(100.0 * settled / 50.0))),
        "graduation_passed": grad_passed,
    }


def _simulate_realistic_fill(
    sig: Mapping[str, Any],
    kalshi_books: Mapping[Tuple[str, str], Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Compute realistic fill price & liquidity check; return None if illiquid or negative post-fill EV."""
    market = str(sig.get("market") or "").upper()
    pick_label = str(sig.get("pick_label") or "")
    home_id = str(sig.get("home_team") or "").lower()
    away_id = str(sig.get("away_team") or "").lower()
    pick_is_home = str(sig.get("pick_team") or "").upper() == str(sig.get("home_abbr") or "").upper()
    p_win = float(sig.get("win_prob_pick", 0.5) or 0.5)

    if market in ("MONEYLINE", "LIVE_48M"):
        kbook = kalshi_books.get((home_id, away_id))
        flipped = False
        if kbook is None:
            kbook = kalshi_books.get((away_id, home_id))
            flipped = kbook is not None

        if isinstance(kbook, Mapping):
            use_home_side = (not pick_is_home) if flipped else pick_is_home
            bid_raw = kbook.get("home_bid") if use_home_side else kbook.get("away_bid")
            ask_raw = kbook.get("home_ask") if use_home_side else kbook.get("away_ask")
            vol = float(kbook.get("volume", 0.0) or 0.0)
            ticker = str((kbook.get("home_ticker") if use_home_side else kbook.get("away_ticker")) or kbook.get("ticker") or "")
            if bid_raw is not None and ask_raw is not None:
                bid_c = round(float(bid_raw) * 100.0, 1)
                ask_c = round(float(ask_raw) * 100.0, 1)
                spread_c = max(0.0, ask_c - bid_c)
                if spread_c > MAX_KALSHI_SPREAD_CENTS or vol < MIN_KALSHI_VOLUME:
                    return None
                # Realistic passive limit fill: best_bid + 1¢ (capped at ask)
                fill_c = min(ask_c, bid_c + 1.0)
                if fill_c <= 1.0 or fill_c >= 99.0:
                    return None
                b_mult, imp_p = fill_payout_b("kalshi_cents", fill_c)
                ev_real = (p_win * b_mult - (1.0 - p_win)) * 100.0
                if ev_real < 1.5:
                    return None
                return {
                    "odds_format": "kalshi_cents",
                    "fill_price": fill_c,
                    "line": None,
                    "venue": "Kalshi Limit",
                    "kalshi_ticker": ticker,
                    "bid_cents": bid_c,
                    "ask_cents": ask_c,
                    "spread_cents": round(spread_c, 1),
                    "kalshi_volume": round(vol, 0),
                    "post_fill_ev_pct": round(ev_real, 2),
                    "fill_assumption": "kalshi_limit_bid_plus_1c",
                }

        # Fallback if Kalshi ticker not open: use American ML from pick_label
        ml_m = re.search(r"([+-]\d{3,4})", pick_label)
        if not ml_m:
            return None
        ml_val = float(ml_m.group(1))
        b_mult, _ = fill_payout_b("american", ml_val)
        ev_real = (p_win * b_mult - (1.0 - p_win)) * 100.0
        if ev_real < 1.5:
            return None
        return {
            "odds_format": "american",
            "fill_price": ml_val,
            "line": None,
            "venue": str(sig.get("venue_hint") or "DK ML"),
            "kalshi_ticker": None,
            "bid_cents": None,
            "ask_cents": None,
            "spread_cents": None,
            "kalshi_volume": None,
            "post_fill_ev_pct": round(ev_real, 2),
            "fill_assumption": "sportsbook_ml_live",
        }

    # Totals O/U, Spread ATS, 2H Halftime -> realistic -110 fill at live line
    num_m = re.search(r"([+-]?\d+(?:\.\d+)?)", pick_label)
    line_val = float(num_m.group(1)) if num_m else None
    b_mult, _ = fill_payout_b("american", -110.0)
    ev_real = (p_win * b_mult - (1.0 - p_win)) * 100.0
    if ev_real < 0.5:
        return None
    return {
        "odds_format": "american",
        "fill_price": -110.0,
        "line": line_val,
        "venue": str(sig.get("venue_hint") or "DK -110"),
        "kalshi_ticker": None,
        "bid_cents": None,
        "ask_cents": None,
        "spread_cents": None,
        "kalshi_volume": None,
        "post_fill_ev_pct": round(ev_real, 2),
        "fill_assumption": "sportsbook_110_live",
    }


def run_auto_paper_pass(
    *,
    mode: str = "run",
    season: int = 2027,
    live_only: bool = False,
    start_bankroll: float = DEFAULT_START_BANKROLL,
    trades_path: Path = DEFAULT_TRADES_PATH,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
    allow_future_date: bool = False,
    card_override: Optional[Mapping[str, Any]] = None,
    kalshi_books_override: Optional[Mapping[Tuple[str, str], Mapping[str, Any]]] = None,
    finals_override: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Grade pending paper trades and optionally auto-log new realistic-fill BET trades."""
    trades = _read_jsonl(trades_path)
    newly_graded = 0

    # 1. Auto-grade any pending trades against ESPN finals
    pending = [t for t in trades if str(t.get("status") or "pending").lower() == "pending"]
    if pending:
        g_res = grade_paper_bets_batch(pending, finals_override=finals_override)
        by_id = {str(r["id"]): r for r in g_res.get("results") or []}
        for t in trades:
            hit = by_id.get(str(t.get("id") or ""))
            if hit and hit.get("status") in ("win", "loss", "push"):
                t["status"] = hit["status"]
                t["pnl_dollars"] = hit.get("pnl_dollars", 0.0)
                t["clv_value"] = hit.get("clv_value")
                t["clv_unit"] = hit.get("clv_unit")
                t["final_score_label"] = hit.get("final_score_label")
                t["graded_at"] = _utc_now_iso()
                newly_graded += 1

    summary = compute_ledger_summary(trades, start_bankroll=start_bankroll)
    newly_logged = 0
    skipped_illiquid = 0
    skipped_cap = 0

    # 2. Log new BET-tier paper trades unless mode == 'grade' or stop-loss tripped
    if mode == "run" and not summary["circuit_breaker_tripped"]:
        cur_bank = float(summary["current_bankroll"])
        card = dict(card_override) if card_override is not None else build_daily_bet_card(
            apply_props_oracle=True, bankroll=cur_bank, kelly_fraction=0.15
        )
        today_et = current_nba_date_et()
        slate_date = str(card.get("date") or today_et)[:10]
        if not allow_future_date and card_override is None and slate_date > today_et:
            logger.info("Skipping auto-paper logging for future slate_date=%s (today_et=%s)", slate_date, today_et)
            summary = compute_ledger_summary(trades, start_bankroll=start_bankroll)
            _write_jsonl_atomic(trades, trades_path)
            _write_json_atomic(summary, summary_path)
            return {
                "mode": mode, "newly_graded": newly_graded, "newly_logged": 0,
                "skipped_illiquid": 0, "skipped_cap": 0, "skipped_future_date": True, "summary": summary,
            }
        kalshi_books = (
            dict(kalshi_books_override) if kalshi_books_override is not None else _load_kalshi_orderbooks(season)
        )

        existing_keys = {(str(t.get("game_date") or "")[:10], str(t.get("signal_id") or "")) for t in trades}
        day_staked = sum(
            float(t.get("stake_dollars", 0.0) or 0.0)
            for t in trades
            if str(t.get("game_date") or "")[:10] == slate_date
        )
        game_staked: Dict[str, float] = {}
        for t in trades:
            if str(t.get("game_date") or "")[:10] == slate_date:
                eid_k = str(t.get("event_id") or "")
                game_staked[eid_k] = game_staked.get(eid_k, 0.0) + float(t.get("stake_dollars", 0.0) or 0.0)

        max_day_usd = cur_bank * MAX_DAY_EXPOSURE_PCT
        max_game_usd = cur_bank * MAX_GAME_EXPOSURE_PCT
        unit_usd = round(max(1.0, cur_bank * DEFAULT_STAKE_PCT), 2)

        for sig in card.get("bets") or []:
            if str(sig.get("action") or "").upper() != "BET":
                continue
            if str(sig.get("state") or "").lower() == "post":
                continue
            if live_only and str(sig.get("market") or "").upper() not in ("LIVE_48M", "SECOND_HALF"):
                continue

            sid = str(sig.get("signal_id") or "")
            if (slate_date, sid) in existing_keys:
                continue

            eid = str(sig.get("event_id") or "")
            rem_day = max(0.0, max_day_usd - day_staked)
            rem_game = max(0.0, max_game_usd - game_staked.get(eid, 0.0))
            stake = round(min(unit_usd, rem_day, rem_game), 2)
            if stake < 1.0:
                skipped_cap += 1
                continue

            fill = _simulate_realistic_fill(sig, kalshi_books)
            if fill is None:
                skipped_illiquid += 1
                continue

            entry: Dict[str, Any] = {
                "id": f"auto_{slate_date}_{sid}",
                "signal_id": sid,
                "created_at": _utc_now_iso(),
                "event_id": eid,
                "game_date": slate_date,
                "home_abbr": str(sig.get("home_abbr") or ""),
                "away_abbr": str(sig.get("away_abbr") or ""),
                "market": str(sig.get("market") or ""),
                "pocket": str(sig.get("pocket") or ""),
                "pick_team": str(sig.get("pick_team") or ""),
                "pick_label": str(sig.get("pick_label") or ""),
                "line": fill["line"],
                "odds_format": fill["odds_format"],
                "fill_price": fill["fill_price"],
                "stake_dollars": stake,
                "model_ev_pct": fill["post_fill_ev_pct"],
                "venue": fill["venue"],
                "kalshi_ticker": fill["kalshi_ticker"],
                "bid_cents": fill["bid_cents"],
                "ask_cents": fill["ask_cents"],
                "spread_cents": fill["spread_cents"],
                "kalshi_volume": fill["kalshi_volume"],
                "fill_assumption": fill["fill_assumption"],
                "status": "pending",
                "pnl_dollars": None,
                "clv_value": None,
                "clv_unit": None,
                "final_score_label": None,
                "graded_at": None,
            }
            trades.append(entry)
            existing_keys.add((slate_date, sid))
            day_staked += stake
            game_staked[eid] = game_staked.get(eid, 0.0) + stake
            newly_logged += 1

    summary = compute_ledger_summary(trades, start_bankroll=start_bankroll)
    _write_jsonl_atomic(trades, trades_path)
    _write_json_atomic(summary, summary_path)

    return {
        "mode": mode,
        "newly_graded": newly_graded,
        "newly_logged": newly_logged,
        "skipped_illiquid": skipped_illiquid,
        "skipped_cap": skipped_cap,
        "summary": summary,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HoopsLab Automated $1,000 Paper-Trading Bot.")
    parser.add_argument("--mode", choices=("run", "grade"), default="run")
    parser.add_argument("--season", type=int, default=2027)
    parser.add_argument("--live-only", action="store_true", help="Only log Live 48m / 2H Halftime triggers")
    parser.add_argument("--start-bankroll", type=float, default=DEFAULT_START_BANKROLL)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    res = run_auto_paper_pass(
        mode=args.mode, season=args.season, live_only=args.live_only, start_bankroll=args.start_bankroll
    )
    s = res["summary"]
    print(
        f"Auto-Paper ({res['mode']}): logged={res['newly_logged']} graded={res['newly_graded']} "
        f"skipped_illiquid={res['skipped_illiquid']} skipped_cap={res['skipped_cap']} | "
        f"Bankroll=${s['current_bankroll']:.2f} ({s['wins']}-{s['losses']}-{s['pushes']}, "
        f"pending={s['pending_count']}, ROI={s['roi_pct']}%, gate={s['settled_count']}/50)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
