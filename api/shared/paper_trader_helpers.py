"""Pure-stdlib ESPN paper-bet auto-grader & real-fill CLV calculator.

Grades user-logged paper bets (stored client-side so Render free-tier restarts
never wipe user history) against live ESPN final scores and closing lines.
Strictly zero numpy/pandas/sklearn/pickle imports.
"""

from __future__ import annotations

import json
import math
import urllib.request
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_ESPN_SB_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={yyyymmdd}"
_ESPN_SUM_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={eid}"
_UA = {"User-Agent": "Mozilla/5.0 (HoopsLab PaperTrader/1.0)"}


def _get_json(url: str, timeout: int = 10) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fill_payout_b(odds_format: str, fill_price: float) -> Tuple[float, float]:
    """Return `(net_profit_multiplier_b, implied_prob)` for `kalshi_cents` or `american` odds."""
    fmt = str(odds_format or "american").strip().lower()
    val = float(fill_price)
    if fmt == "kalshi_cents":
        c = max(1.0, min(99.0, val))
        p = c / 100.0
        return (1.0 - p) / p, p
    # American odds (e.g. -110, +250)
    if abs(val) < 1e-6:
        val = -110.0
    if val > 0.0:
        b = val / 100.0
        return b, 100.0 / (val + 100.0)
    b = 100.0 / abs(val)
    return b, abs(val) / (abs(val) + 100.0)


def _norm_abbr(raw: str) -> str:
    m = {"GS": "GSW", "NY": "NYK", "NO": "NOP", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}
    s = str(raw or "").strip().upper()
    return m.get(s, s)


def fetch_espn_finals_for_dates(dates: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Fetch ESPN scoreboard games indexed by `event_id` for a set of `YYYY-MM-DD` dates."""
    out: Dict[str, Dict[str, Any]] = {}
    unique_dates = sorted({str(d)[:10] for d in dates if len(str(d)) >= 10})
    for ds in unique_dates[:12]:
        ymd = ds.replace("-", "")
        try:
            sb = _get_json(_ESPN_SB_URL.format(yyyymmdd=ymd), timeout=10)
        except Exception:
            continue
        for ev in sb.get("events") or []:
            eid = str(ev.get("id") or "")
            if not eid:
                continue
            comp = (ev.get("competitions") or [{}])[0]
            st = (comp.get("status") or {}).get("type") or {}
            comps = {c.get("homeAway"): c for c in (comp.get("competitors") or [])}
            h, a = comps.get("home") or {}, comps.get("away") or {}
            h_ls = [int(float(x.get("value", 0) or 0)) for x in (h.get("linescores") or [])]
            a_ls = [int(float(x.get("value", 0) or 0)) for x in (a.get("linescores") or [])]
            odds = (comp.get("odds") or [{}])[0] if comp.get("odds") else {}
            spread_raw = odds.get("spread")
            ou_raw = odds.get("overUnder")
            out[eid] = {
                "event_id": eid,
                "completed": bool(st.get("completed")) or str(st.get("state") or "").lower() == "post",
                "state": str(st.get("state") or "pre").lower(),
                "status_detail": str(st.get("shortDetail") or ""),
                "home_abbr": _norm_abbr((h.get("team") or {}).get("abbreviation", "")),
                "away_abbr": _norm_abbr((a.get("team") or {}).get("abbreviation", "")),
                "home_score": int(float(h.get("score") or 0)),
                "away_score": int(float(a.get("score") or 0)),
                "h_ls": h_ls,
                "a_ls": a_ls,
                "close_spread_home": (-float(spread_raw)) if spread_raw is not None else None,
                "close_ou": float(ou_raw) if ou_raw is not None else None,
            }
    return out


def grade_single_paper_bet(
    bet: Mapping[str, Any],
    game: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Grade one paper bet against its ESPN final score + compute realized $ P&L and real-fill CLV."""
    bid = str(bet.get("id") or "")
    if not isinstance(game, Mapping) or not game.get("completed"):
        return {
            "id": bid,
            "status": "pending",
            "status_detail": (game or {}).get("status_detail") if isinstance(game, Mapping) else None,
        }

    hs = int(game.get("home_score", 0) or 0)
    as_ = int(game.get("away_score", 0) or 0)
    if hs <= 0 or as_ <= 0:
        return {"id": bid, "status": "pending"}

    market = str(bet.get("market") or "MONEYLINE").upper()
    pick_team = _norm_abbr(str(bet.get("pick_team") or ""))
    home_abbr = _norm_abbr(str(bet.get("home_abbr") or game.get("home_abbr") or ""))
    away_abbr = _norm_abbr(str(bet.get("away_abbr") or game.get("away_abbr") or ""))
    stake = max(0.0, float(bet.get("stake_dollars", 10.0) or 10.0))
    odds_fmt = str(bet.get("odds_format") or "american")
    fill_price = float(bet.get("fill_price", -110.0) or -110.0)
    line_val = float(bet["line"]) if bet.get("line") is not None else None

    b_mult, imp_prob = fill_payout_b(odds_fmt, fill_price)
    margin_home = float(hs - as_)
    total_pts = float(hs + as_)
    pick_is_home = (pick_team == home_abbr)

    result = "loss"
    clv_value: Optional[float] = None
    clv_unit: Optional[str] = None

    if market == "TOTALS_OU":
        ref_line = line_val if line_val is not None else (float(game["close_ou"]) if game.get("close_ou") is not None else None)
        if ref_line is None:
            return {"id": bid, "status": "pending"}
        diff = total_pts - ref_line
        if abs(diff) < 1e-9:
            result = "push"
        else:
            is_over = pick_team in ("OVER", "O")
            result = "win" if ((is_over and diff > 0.0) or ((not is_over) and diff < 0.0)) else "loss"
        if game.get("close_ou") is not None:
            mv = float(game["close_ou"]) - ref_line
            clv_value = round(mv if pick_team in ("OVER", "O") else -mv, 2)
            clv_unit = "pt"
    elif market == "SPREAD_ATS":
        # `line` is stored from the picked team's perspective (e.g. +5.5 or -3.5)
        team_margin = margin_home if pick_is_home else -margin_home
        if line_val is None:
            return {"id": bid, "status": "pending"}
        cover = team_margin + line_val
        if abs(cover) < 1e-9:
            result = "push"
        else:
            result = "win" if cover > 0.0 else "loss"
        if game.get("close_spread_home") is not None:
            close_team_line = (-float(game["close_spread_home"])) if pick_is_home else float(game["close_spread_home"])
            clv_value = round(line_val - close_team_line, 2)
            clv_unit = "pt"
    elif market == "SECOND_HALF":
        h_ls = list(game.get("h_ls") or [])
        a_ls = list(game.get("a_ls") or [])
        if len(h_ls) >= 4 and len(a_ls) >= 4:
            m2h_home = float((h_ls[2] + h_ls[3]) - (a_ls[2] + a_ls[3]))
            team_m2h = m2h_home if pick_is_home else -m2h_home
            spread_2h = line_val if line_val is not None else 0.0
            cover = team_m2h + spread_2h
            result = "push" if abs(cover) < 1e-9 else ("win" if cover > 0.0 else "loss")
        else:
            return {"id": bid, "status": "pending"}
    else:
        # MONEYLINE or LIVE_48M (straight winner)
        if hs == as_:
            result = "push"
        else:
            won = (hs > as_) if pick_is_home else (as_ > hs)
            result = "win" if won else "loss"
        if game.get("close_spread_home") is not None:
            # Probit-implied closing prob for the picked team
            sp_h = float(game["close_spread_home"])
            p_close_h = 0.5 * (1.0 + math.erf(sp_h / (12.327625 * math.sqrt(2.0))))
            p_close_pick = p_close_h if pick_is_home else (1.0 - p_close_h)
            clv_value = round((p_close_pick - imp_prob) * 100.0, 2)
            clv_unit = "pp"

    if result == "win":
        pnl = round(stake * b_mult, 2)
    elif result == "loss":
        pnl = round(-stake, 2)
    else:
        pnl = 0.0

    return {
        "id": bid,
        "status": result,
        "home_score": hs,
        "away_score": as_,
        "pnl_dollars": pnl,
        "clv_value": clv_value,
        "clv_unit": clv_unit,
        "final_score_label": f"{away_abbr} {as_} @ {home_abbr} {hs}",
    }


def grade_paper_bets_batch(
    bets: Sequence[Mapping[str, Any]],
    *,
    finals_override: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Grade a batch of pending paper bets against live ESPN final scores."""
    dates = [str(b.get("game_date") or "")[:10] for b in bets if b.get("game_date")]
    finals = dict(finals_override) if finals_override is not None else fetch_espn_finals_for_dates(dates)
    results: List[Dict[str, Any]] = []
    graded_count = 0
    for b in bets:
        eid = str(b.get("event_id") or "")
        g = finals.get(eid)
        if g is None:
            # Fallback match by (away_abbr, home_abbr) if event_id was manually entered
            ha = _norm_abbr(str(b.get("home_abbr") or ""))
            aa = _norm_abbr(str(b.get("away_abbr") or ""))
            for cand in finals.values():
                if cand.get("home_abbr") == ha and cand.get("away_abbr") == aa:
                    g = cand
                    break
        graded = grade_single_paper_bet(b, g)
        if graded.get("status") in ("win", "loss", "push"):
            graded_count += 1
        results.append(graded)
    return {"graded_count": graded_count, "results": results}
