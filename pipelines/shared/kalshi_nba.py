"""Free Kalshi public NBA market collector (`KXNBAGAME` & `KXNBA`) + steam detector.

Fetches public market data from `https://api.elections.kalshi.com/trade-api/v2/markets`
without authentication:
  - `KXNBAGAME`: Single-game NBA winner markets -> paired into home/away records,
    appended to `data/snapshots/{season}/line_steam_history.jsonl`, and summarized
    into `data/snapshots/{season}/latest_kalshi_games.json` with steam alarm signals.
  - `KXNBA`: NBA Championship futures -> mapped to canonical 30 NBA slugs and saved
    to `data/snapshots/{season}/latest_kalshi_futures.json`.

Steam alarm thresholds (percentage points vs. opening snapshot):
  - `>= 10.0 pp` -> `critical` (`has_alert=True`)
  - `>=  6.0 pp` -> `high`     (`has_alert=True`)
  - `>=  4.0 pp` -> `watch`    (`has_alert=False`)
  - `<   4.0 pp` -> `none`     (`has_alert=False`)
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

from pipelines.shared.team_map import kalshi_code_to_slug, resolve_team_slug

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots"

KALSHI_MARKETS_URL = "https://api.elections.kalshi.com/trade-api/v2/markets"

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}

# Example event_ticker: KXNBAGAME-26DEC23INDPHX -> date=26DEC23, matchup=INDPHX
_EVENT_TICKER_RE = re.compile(r"^KXNBAGAME-(\d{2}[A-Z]{3}\d{2})([A-Z]{4,8})$")
_FUTURES_TICKER_RE = re.compile(r"^KXNBA-(\d{2})-([A-Z]{2,4})$")

STEAM_WATCH_PP = 4.0
STEAM_HIGH_PP = 6.0
STEAM_CRITICAL_PP = 10.0


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_iso_utc(val: Optional[str]) -> Optional[datetime]:
    s = str(val or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except ValueError:
        return None


def load_game_states_from_snapshots(snapshots_dir: Path) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    """Build `(game_date, home_team, away_team) -> {state, start_time, event_id}` from local ESPN snapshots."""
    states: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for fname in ("latest_scoreboard.json", "latest_slate_enrichment.json"):
        p = snapshots_dir / fname
        if not p.is_file():
            continue
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        items = raw.get("games_list") or raw.get("games") or []
        if isinstance(items, dict):
            items = list(items.values())
        for g in items:
            if not isinstance(g, dict):
                continue
            h = resolve_team_slug((g.get("home") or {}).get("team_id") or g.get("home_team"))
            a = resolve_team_slug((g.get("away") or {}).get("team_id") or g.get("away_team"))
            gd = str(g.get("game_date") or "")[:10]
            if not h or not a:
                continue
            rec = {
                "state": str(g.get("state") or "").lower(),
                "start_time": g.get("start_time"),
                "event_id": str(g.get("event_id") or ""),
                "game_date": gd,
            }
            if gd:
                states[(gd, h, a)] = rec
            states[("", h, a)] = rec
    return states


def apply_pretip_guard(
    games: List[Dict[str, Any]],
    *,
    existing_games: Optional[Sequence[Dict[str, Any]]] = None,
    history_rows: Optional[Sequence[Dict[str, Any]]] = None,
    game_states: Optional[Dict[Tuple[str, str, str], Dict[str, Any]]] = None,
    now_utc: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Preserve `pretip_home_prob`/`pretip_away_prob` strictly before tipoff; never leak in-game Kalshi prices."""
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    now_iso = now_dt.isoformat().replace("+00:00", "Z")

    prev_by_et: Dict[str, Dict[str, Any]] = {}
    prev_by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for row in existing_games or []:
        if not isinstance(row, dict):
            continue
        et = str(row.get("event_ticker") or "")
        if et:
            prev_by_et[et] = row
        h = resolve_team_slug(row.get("home_team"))
        a = resolve_team_slug(row.get("away_team"))
        gd = str(row.get("game_date") or "")[:10]
        if gd and h and a:
            prev_by_key[(gd, h, a)] = row

    hist_by_et: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in history_rows or []:
        if isinstance(row, dict) and row.get("event_ticker"):
            hist_by_et[str(row["event_ticker"])].append(row)

    states = game_states or {}
    guarded: List[Dict[str, Any]] = []

    for g in games:
        item = dict(g)
        et = str(item.get("event_ticker") or "")
        gd = str(item.get("game_date") or "")[:10]
        h = resolve_team_slug(item.get("home_team")) or str(item.get("home_team") or "")
        a = resolve_team_slug(item.get("away_team")) or str(item.get("away_team") or "")

        prev = prev_by_et.get(et) or prev_by_key.get((gd, h, a))
        meta = states.get((gd, h, a))
        if meta is None and states.get(("", h, a)):
            cand = states[("", h, a)]
            if not cand.get("game_date") or cand.get("game_date") == gd:
                meta = cand

        tipoff_iso = (
            (meta or {}).get("start_time")
            or (prev or {}).get("tipoff_time")
        )
        tipoff_dt = _parse_iso_utc(tipoff_iso)
        if tipoff_dt is None and item.get("expected_expiration_time"):
            exp_dt = _parse_iso_utc(item.get("expected_expiration_time"))
            if exp_dt is not None:
                tipoff_dt = exp_dt - timedelta(hours=3)
                tipoff_iso = tipoff_dt.isoformat().replace("+00:00", "Z")

        espn_state = str((meta or {}).get("state") or "").lower()
        if espn_state in ("in", "post"):
            is_pretip = False
        elif tipoff_dt is not None and now_dt >= tipoff_dt:
            is_pretip = False
        else:
            is_pretip = True

        live_home = round(float(item["market_home_prob"]), 4)
        if is_pretip:
            pretip_home: Optional[float] = live_home
            pretip_away: Optional[float] = round(1.0 - live_home, 4)
            pretip_locked = False
            pretip_captured_at: Optional[str] = str(item.get("updated_at") or now_iso)
            game_state = "pre"
        else:
            pretip_home = None
            pretip_captured_at = None
            if prev is not None and prev.get("pretip_home_prob") is not None:
                pretip_home = round(float(prev["pretip_home_prob"]), 4)
                pretip_captured_at = prev.get("pretip_captured_at") or prev.get("updated_at")
            elif prev is not None and prev.get("market_home_prob") is not None:
                prev_dt = _parse_iso_utc(prev.get("updated_at"))
                if prev.get("game_state") == "pre" or (
                    prev_dt is not None and tipoff_dt is not None and prev_dt < tipoff_dt
                ):
                    pretip_home = round(float(prev["market_home_prob"]), 4)
                    pretip_captured_at = prev.get("updated_at")

            if pretip_home is None:
                for hrow in reversed(hist_by_et.get(et, [])):
                    if hrow.get("market_home_prob") is None:
                        continue
                    h_dt = _parse_iso_utc(hrow.get("timestamp") or hrow.get("updated_at"))
                    if hrow.get("is_pretip") is True or (
                        h_dt is not None and tipoff_dt is not None and h_dt < tipoff_dt
                    ):
                        pretip_home = round(float(hrow["market_home_prob"]), 4)
                        pretip_captured_at = hrow.get("timestamp") or hrow.get("updated_at")
                        break

            pretip_away = round(1.0 - pretip_home, 4) if pretip_home is not None else None
            pretip_locked = True
            game_state = espn_state if espn_state in ("in", "post") else "in"

        item.update(
            {
                "game_state": game_state,
                "tipoff_time": tipoff_iso,
                "pretip_locked": pretip_locked,
                "pretip_home_prob": pretip_home,
                "pretip_away_prob": pretip_away,
                "pretip_captured_at": pretip_captured_at,
            }
        )
        # Re-anchor steam delta on pre-tip prob once locked so in-game swings never trigger false pre-tip alerts
        if isinstance(item.get("steam"), dict):
            steam_blk = dict(item["steam"])
            steam_blk["pretip_home_prob"] = pretip_home
            steam_blk["pretip_locked"] = pretip_locked
            steam_blk["game_state"] = game_state
            if pretip_locked:
                if pretip_home is not None and steam_blk.get("opening_home_prob") is not None:
                    d_pp = round((pretip_home - float(steam_blk["opening_home_prob"])) * 100.0, 2)
                    sev, has_al = classify_steam_severity(d_pp)
                    steam_blk["delta_pp"] = d_pp
                    steam_blk["severity"] = sev
                    steam_blk["has_alert"] = has_al
                    item["delta_pp"] = d_pp
                    item["severity"] = sev
                    item["has_alert"] = has_al
                else:
                    steam_blk["severity"] = "none"
                    steam_blk["has_alert"] = False
                    item["severity"] = "none"
                    item["has_alert"] = False
            item["steam"] = steam_blk

        guarded.append(item)
    return guarded


def _parse_price(market: Dict[str, Any], dollar_key: str, cent_key: str) -> Optional[float]:
    """Parse Kalshi probability in [0, 1] supporting both `*_dollars` and legacy cents."""
    val = market.get(dollar_key)
    if val is not None and str(val).strip() != "":
        try:
            f = float(val)
            if 0.0 <= f <= 1.0:
                return f
        except (ValueError, TypeError):
            pass

    cval = market.get(cent_key)
    if cval is not None and str(cval).strip() != "":
        try:
            f = float(cval)
            return f / 100.0 if f > 1.0 else f
        except (ValueError, TypeError):
            pass
    return None


def _parse_float(val: Any, default: float = 0.0) -> float:
    if val is None or str(val).strip() == "":
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def _market_implied_prob(market: Dict[str, Any]) -> Optional[float]:
    """Compute a clean implied yes-probability in (0, 1) from bid/ask/last."""
    bid = _parse_price(market, "yes_bid_dollars", "yes_bid")
    ask = _parse_price(market, "yes_ask_dollars", "yes_ask")
    last = _parse_price(market, "last_price_dollars", "last_price")

    if bid is not None and ask is not None and ask > 0.0:
        spread = ask - bid
        mid = 0.5 * (bid + ask)
        if spread <= 0.20:
            return round(mid, 4)
        if last is not None and 0.0 < last < 1.0:
            return round(last, 4)
        return round(mid, 4)

    if last is not None and 0.0 < last < 1.0:
        return round(last, 4)
    if ask is not None and 0.0 < ask <= 1.0:
        return round(ask, 4)
    if bid is not None and 0.0 <= bid <= 1.0:
        return round(bid, 4)
    return None


def parse_kalshi_event_ticker(event_ticker: str) -> Optional[Tuple[str, str, str]]:
    """Parse `KXNBAGAME-26DEC23INDPHX` into `(game_date_iso, away_slug, home_slug)`."""
    if not event_ticker:
        return None
    m = _EVENT_TICKER_RE.match(event_ticker.strip().upper())
    if not m:
        return None
    date_tok, matchup_tok = m.group(1), m.group(2)
    try:
        dt = datetime.strptime(date_tok, "%y%b%d")
        game_date = dt.strftime("%Y-%m-%d")
    except ValueError:
        return None

    # Prefer 3+3 split (standard Kalshi NBA codes), fallback to 2/4-char variants
    split_order = [3, 2, 4]
    for idx in split_order:
        if 2 <= idx <= len(matchup_tok) - 2:
            away_slug = kalshi_code_to_slug(matchup_tok[:idx])
            home_slug = kalshi_code_to_slug(matchup_tok[idx:])
            if away_slug and home_slug and away_slug != home_slug:
                return game_date, away_slug, home_slug
    return None


def classify_steam_severity(delta_pp: Optional[float]) -> Tuple[str, bool]:
    """Classify line-movement magnitude into `(severity, has_alert)`.

    Thresholds:
      - `>= 10.0 pp`: `("critical", True)`
      - `>=  6.0 pp`: `("high", True)`
      - `>=  4.0 pp`: `("watch", False)`
      - `<   4.0 pp`: `("none", False)`
    """
    if delta_pp is None:
        return "none", False
    mag = abs(float(delta_pp))
    if mag >= STEAM_CRITICAL_PP:
        return "critical", True
    if mag >= STEAM_HIGH_PP:
        return "high", True
    if mag >= STEAM_WATCH_PP:
        return "watch", False
    return "none", False


def fetch_kalshi_series_markets(
    series_ticker: str,
    *,
    status: str = "open",
    limit: int = 200,
    max_pages: int = 10,
    timeout: int = 20,
    session: Optional[requests.Session] = None,
) -> List[Dict[str, Any]]:
    """Paginate all Kalshi markets for a series ticker."""
    client = session or requests.Session()
    all_markets: List[Dict[str, Any]] = []
    cursor: Optional[str] = None

    for _ in range(max_pages):
        params: Dict[str, Any] = {
            "series_ticker": series_ticker,
            "limit": limit,
        }
        if status:
            params["status"] = status
        if cursor:
            params["cursor"] = cursor
        resp = client.get(KALSHI_MARKETS_URL, params=params, headers=HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("markets") or []
        all_markets.extend(batch)
        cursor = payload.get("cursor")
        if not cursor or not batch:
            break

    return all_markets


def fetch_kalshi_game_markets(
    *,
    status: str = "open",
    timeout: int = 20,
    session: Optional[requests.Session] = None,
) -> List[Dict[str, Any]]:
    """Fetch & pair `KXNBAGAME` single-game markets into canonical home/away game records."""
    raw_markets = fetch_kalshi_series_markets(
        "KXNBAGAME", status=status, timeout=timeout, session=session
    )
    by_event: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for m in raw_markets:
        et = str(m.get("event_ticker") or "").strip()
        if et:
            by_event[et].append(m)

    now_iso = _utc_now_iso()
    games: List[Dict[str, Any]] = []

    for event_ticker, legs in sorted(by_event.items()):
        parsed = parse_kalshi_event_ticker(event_ticker)
        if not parsed:
            continue
        game_date, away_slug, home_slug = parsed

        home_leg: Optional[Dict[str, Any]] = None
        away_leg: Optional[Dict[str, Any]] = None
        for leg in legs:
            ticker = str(leg.get("ticker") or "")
            code = ticker.rsplit("-", 1)[-1] if "-" in ticker else ""
            leg_slug = kalshi_code_to_slug(code) or resolve_team_slug(leg.get("yes_sub_title"))
            if leg_slug == home_slug:
                home_leg = leg
            elif leg_slug == away_slug:
                away_leg = leg

        if home_leg is None and away_leg is None:
            continue

        p_home_raw = _market_implied_prob(home_leg) if home_leg else None
        p_away_raw = _market_implied_prob(away_leg) if away_leg else None

        if p_home_raw is not None and p_away_raw is not None and (p_home_raw + p_away_raw) > 0:
            market_home_prob = round(p_home_raw / (p_home_raw + p_away_raw), 4)
        elif p_home_raw is not None:
            market_home_prob = round(p_home_raw, 4)
        elif p_away_raw is not None:
            market_home_prob = round(1.0 - p_away_raw, 4)
        else:
            continue

        market_home_prob = max(0.005, min(0.995, market_home_prob))
        market_away_prob = round(1.0 - market_home_prob, 4)

        vol_home = _parse_float((home_leg or {}).get("volume_fp") or (home_leg or {}).get("volume"), 0.0)
        vol_away = _parse_float((away_leg or {}).get("volume_fp") or (away_leg or {}).get("volume"), 0.0)
        oi_home = _parse_float((home_leg or {}).get("open_interest_fp") or (home_leg or {}).get("open_interest"), 0.0)
        oi_away = _parse_float((away_leg or {}).get("open_interest_fp") or (away_leg or {}).get("open_interest"), 0.0)

        primary = home_leg or away_leg or {}
        games.append(
            {
                "event_ticker": event_ticker,
                "ticker": str((home_leg or primary).get("ticker") or event_ticker),
                "home_ticker": str(home_leg.get("ticker")) if home_leg else None,
                "away_ticker": str(away_leg.get("ticker")) if away_leg else None,
                "game_date": game_date,
                "home_team": home_slug,
                "away_team": away_slug,
                "market_home_prob": market_home_prob,
                "market_away_prob": market_away_prob,
                "home_bid": _parse_price(home_leg, "yes_bid_dollars", "yes_bid") if home_leg else None,
                "home_ask": _parse_price(home_leg, "yes_ask_dollars", "yes_ask") if home_leg else None,
                "away_bid": _parse_price(away_leg, "yes_bid_dollars", "yes_bid") if away_leg else None,
                "away_ask": _parse_price(away_leg, "yes_ask_dollars", "yes_ask") if away_leg else None,
                "home_last": _parse_price(home_leg, "last_price_dollars", "last_price") if home_leg else None,
                "away_last": _parse_price(away_leg, "last_price_dollars", "last_price") if away_leg else None,
                "volume": round(vol_home + vol_away, 2),
                "open_interest": round(oi_home + oi_away, 2),
                "status": str(primary.get("status") or "active"),
                "close_time": primary.get("close_time"),
                "expected_expiration_time": primary.get("expected_expiration_time"),
                "updated_at": now_iso,
            }
        )

    games.sort(key=lambda g: (g["game_date"], g["event_ticker"]))
    return games


def fetch_kalshi_championship_futures(
    season: int = 2027,
    *,
    status: str = "open",
    timeout: int = 20,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Fetch `KXNBA` NBA Championship futures mapped to canonical 30 NBA slugs."""
    raw_markets = fetch_kalshi_series_markets(
        "KXNBA", status=status, timeout=timeout, session=session
    )
    season_suffix = str(int(season))[-2:]

    filtered = []
    for m in raw_markets:
        ticker = str(m.get("ticker") or "").upper()
        match = _FUTURES_TICKER_RE.match(ticker)
        if match and match.group(1) == season_suffix:
            filtered.append(m)
    if not filtered:
        filtered = raw_markets

    markets_out: List[Dict[str, Any]] = []
    for m in filtered:
        ticker = str(m.get("ticker") or "")
        code = ticker.rsplit("-", 1)[-1] if "-" in ticker else ""
        slug = kalshi_code_to_slug(code) or resolve_team_slug(m.get("yes_sub_title"))
        if not slug:
            continue
        prob = _market_implied_prob(m)
        if prob is None:
            prob = 0.005
        markets_out.append(
            {
                "team_id": slug,
                "ticker": ticker,
                "title": str(m.get("yes_sub_title") or m.get("title") or slug.upper()),
                "implied_prob": round(prob, 4),
                "kalshi_champ_pct": round(prob * 100.0, 2),
                "yes_bid": _parse_price(m, "yes_bid_dollars", "yes_bid"),
                "yes_ask": _parse_price(m, "yes_ask_dollars", "yes_ask"),
                "last_price": _parse_price(m, "last_price_dollars", "last_price"),
                "volume": round(_parse_float(m.get("volume_fp") or m.get("volume"), 0.0), 2),
                "open_interest": round(_parse_float(m.get("open_interest_fp") or m.get("open_interest"), 0.0), 2),
                "status": str(m.get("status") or "active"),
            }
        )

    total_raw_prob = sum(m["implied_prob"] for m in markets_out)
    for m in markets_out:
        m["normalized_champ_pct"] = (
            round((m["implied_prob"] / total_raw_prob) * 100.0, 2) if total_raw_prob > 0 else 0.0
        )

    markets_out.sort(key=lambda m: m["kalshi_champ_pct"], reverse=True)
    now_iso = _utc_now_iso()
    return {
        "schema_version": 1,
        "season": int(season),
        "as_of_date": now_iso[:10],
        "updated_at": now_iso,
        "source": "kalshi_kxnba",
        "series_ticker": "KXNBA",
        "market_count": len(markets_out),
        "overround_pct": round(total_raw_prob * 100.0, 2),
        "markets": markets_out,
        "teams": {m["team_id"]: m for m in markets_out},
    }


def load_steam_history(history_path: Path) -> List[Dict[str, Any]]:
    """Read append-only `line_steam_history.jsonl`."""
    if not history_path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(history_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
    return rows


def enrich_games_with_steam(
    games: List[Dict[str, Any]],
    history_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Compute opening probability, delta_pp, and steam alarm severity per game."""
    by_event: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in history_rows:
        et = str(row.get("event_ticker") or "")
        if et:
            by_event[et].append(row)

    enriched: List[Dict[str, Any]] = []
    for game in games:
        et = game["event_ticker"]
        hist = by_event.get(et, [])
        current_prob = float(game["market_home_prob"])

        if hist:
            opening_prob = float(hist[0].get("market_home_prob", current_prob))
            snap_count = len(hist)
        else:
            opening_prob = current_prob
            snap_count = 1

        delta_pp = round((current_prob - opening_prob) * 100.0, 2)
        severity, has_alert = classify_steam_severity(delta_pp)

        steam_block = {
            "has_alert": has_alert,
            "severity": severity,
            "market_home_prob": round(current_prob, 4),
            "opening_home_prob": round(opening_prob, 4),
            "delta_pp": delta_pp,
            "snapshots_count": snap_count,
            "ticker": game["ticker"],
            "updated_at": game["updated_at"],
        }
        item = dict(game)
        item.update(
            {
                "opening_home_prob": steam_block["opening_home_prob"],
                "delta_pp": delta_pp,
                "snapshots_count": snap_count,
                "severity": severity,
                "has_alert": has_alert,
                "steam": steam_block,
            }
        )
        enriched.append(item)

    return enriched


def _write_json_atomic(payload: Dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    tmp_path.replace(dest)
    return dest


def snapshot_kalshi_markets(
    season: int = 2027,
    *,
    snapshots_dir: Optional[Path] = None,
    append_history: bool = True,
    session: Optional[requests.Session] = None,
    game_states: Optional[Dict[Tuple[str, str, str], Dict[str, Any]]] = None,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Fetch live Kalshi NBA games & futures, preserve pre-tip odds, update steam history, and save snapshots."""
    out_dir = snapshots_dir or (SNAPSHOTS_DIR / str(int(season)))
    out_dir.mkdir(parents=True, exist_ok=True)

    history_path = out_dir / "line_steam_history.jsonl"
    games_path = out_dir / "latest_kalshi_games.json"
    futures_path = out_dir / "latest_kalshi_futures.json"

    existing_games: List[Dict[str, Any]] = []
    if games_path.is_file():
        try:
            prev_payload = json.loads(games_path.read_text(encoding="utf-8"))
            if isinstance(prev_payload, dict) and isinstance(prev_payload.get("games"), list):
                existing_games = [r for r in prev_payload["games"] if isinstance(r, dict)]
        except Exception:
            existing_games = []

    merged_states = load_game_states_from_snapshots(out_dir)
    if game_states:
        merged_states.update(game_states)

    client = session or requests.Session()
    games = fetch_kalshi_game_markets(session=client)
    futures = fetch_kalshi_championship_futures(season=season, session=client)

    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    now_iso = now_dt.isoformat().replace("+00:00", "Z")

    pre_existing_history = load_steam_history(history_path)
    pre_guarded = apply_pretip_guard(
        games,
        existing_games=existing_games,
        history_rows=pre_existing_history,
        game_states=merged_states,
        now_utc=now_dt,
    )

    if append_history and pre_guarded:
        with open(history_path, "a", encoding="utf-8") as fh:
            for g in pre_guarded:
                rec = {
                    "timestamp": now_iso,
                    "updated_at": now_iso,
                    "event_ticker": g["event_ticker"],
                    "ticker": g["ticker"],
                    "game_date": g["game_date"],
                    "home_team": g["home_team"],
                    "away_team": g["away_team"],
                    "market_home_prob": g["market_home_prob"],
                    "market_away_prob": g["market_away_prob"],
                    "pretip_home_prob": g.get("pretip_home_prob"),
                    "is_pretip": not bool(g.get("pretip_locked", False)),
                    "game_state": g.get("game_state", "pre"),
                    "tipoff_time": g.get("tipoff_time"),
                    "volume": g["volume"],
                }
                fh.write(json.dumps(rec) + "\n")

    history_rows = load_steam_history(history_path)
    enriched_games = enrich_games_with_steam(pre_guarded, history_rows)
    enriched_games = apply_pretip_guard(
        enriched_games,
        existing_games=existing_games,
        history_rows=history_rows,
        game_states=merged_states,
        now_utc=now_dt,
    )
    alerts = [g for g in enriched_games if g["has_alert"]]

    games_payload = {
        "schema_version": 1,
        "season": int(season),
        "as_of_date": now_iso[:10],
        "updated_at": now_iso,
        "source": "kalshi_kxnbagame",
        "series_ticker": "KXNBAGAME",
        "games_count": len(enriched_games),
        "alerts_count": len(alerts),
        "games": enriched_games,
    }

    _write_json_atomic(games_payload, games_path)
    _write_json_atomic(futures, futures_path)

    return {
        "games_count": len(enriched_games),
        "alerts_count": len(alerts),
        "futures_count": futures["market_count"],
        "history_rows": len(history_rows),
        "paths": {
            "history": str(history_path),
            "games": str(games_path),
            "futures": str(futures_path),
        },
        "alerts": alerts,
    }
