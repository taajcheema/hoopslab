"""Tests for multi-season betting backtest, GitHub Actions YAML, and Betting Alert Agent."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.app.main import create_app
from pipelines.bet_alert_agent import (
    format_signal_alert,
    run_alert_pass,
    should_dispatch_signal,
)


def test_github_workflows_have_no_secrets_in_if_expressions() -> None:
    wf_dir = REPO_ROOT / ".github/workflows"
    for name in ("daily-collect.yml", "steam-monitor.yml"):
        text = (wf_dir / name).read_text(encoding="utf-8")
        for idx, line in enumerate(text.splitlines(), 1):
            if re.match(r"^\s*if:\s*", line):
                assert "secrets." not in line, f"{name}:{idx} references secrets.* inside if:"
            if re.match(r'^\s*-\s*cron:\s*"0\s+', line):
                raise AssertionError(f"{name}:{idx} uses top-of-hour :00 cron stampede")
    sm_text = (wf_dir / "steam-monitor.yml").read_text(encoding="utf-8")
    assert "auto_paper_trader.py" in sm_text and "paper_trades_2027.jsonl" in sm_text


def test_betting_backtest_artifact_integrity_and_nested_oot() -> None:
    bt_path = REPO_ROOT / "data" / "logs" / "betting_backtest_2021_2027.json"
    assert bt_path.is_file(), "Run backtest/betting_portfolio_backtest.py first"
    bt = json.loads(bt_path.read_text(encoding="utf-8"))
    assert len(bt["year_by_year"]) == 7
    assert bt["subpockets"]["totals"]["open_2025_2027_ge4"]["hit_rate_pct"] >= 58.0
    assert bt["subpockets"]["totals"]["open_2025_2027_ge4"]["roi_pct"] >= 10.0
    assert bt["subpockets"]["healthy_ml"]["val_2025_2027"]["kalshi_1pct_dogs"]["roi_pct"] >= 10.0
    comb = bt["portfolios"]["combined_2025_2027_kelly_025x"]
    assert comb["terminal_bankroll"] > 2000.0
    assert comb["monte_carlo"]["trials"] == 10000
    assert comb["monte_carlo"]["prob_profitable_pct"] >= 95.0

    # Exposed cleanly on GET /api/bets/card
    app = create_app()
    with TestClient(app) as client:
        r = client.get("/api/bets/card")
        assert r.status_code == 200
        body = r.json()
        assert body["backtest_summary"] is not None
        assert len(body["backtest_summary"]["headline_pockets"]) >= 4
        assert isinstance(body["recent_graded_bets"], list)


def test_bet_alert_agent_deduplication_and_edge_upgrade(tmp_path: Path) -> None:
    state_path = tmp_path / "alert_state.json"
    audit_path = tmp_path / "bet_alerts.jsonl"

    sig_base: Dict[str, Any] = {
        "signal_id": "401999:totals",
        "state": "pre",
        "away_abbr": "DEN",
        "home_abbr": "GSW",
        "market": "TOTALS_OU",
        "action": "BET",
        "pick_label": "UNDER 236.5",
        "model_line": "v10 Total 232.0",
        "market_line": "DK 236.5 (Near Open)",
        "edge_value": 4.5,
        "edge_display": "-4.5 pts",
        "ev_pct": 12.1,
        "kelly_units": 1.6,
        "stake_dollars": 16.0,
        "venue_hint": "DK -110",
        "timing": "Strike Early",
        "props_auto_applied": True,
    }
    lean_sig = {**sig_base, "signal_id": "401999:lean", "action": "LEAN"}
    card = {"date": "2026-12-25", "bets_count": 1, "leans_count": 1, "bets": [sig_base], "leans": [lean_sig]}

    title, body = format_signal_alert(sig_base)
    assert "DEN @ GSW" in title and "UNDER 236.5" in title
    assert "Props Auto-Adj" in body and "hoopslab.taajcheema.com/bets" in body

    # 1st pass dispatches BET only (ignores LEAN)
    r1 = run_alert_pass(
        mode="pretip", sinks=("stdout",), include_leans=False, dry_run=False,
        state_path=state_path, audit_path=audit_path, card_override=card,
    )
    assert r1["dispatched"] == 1 and r1["suppressed"] == 0

    # 2nd identical pass must suppress duplicate
    r2 = run_alert_pass(
        mode="pretip", sinks=("stdout",), include_leans=False, dry_run=False,
        state_path=state_path, audit_path=audit_path, card_override=card,
    )
    assert r2["dispatched"] == 0 and r2["suppressed"] == 1

    # 3rd pass with >=1.5pt edge improvement must re-alert
    upgraded = {**sig_base, "edge_value": 6.2, "edge_display": "-6.2 pts", "ev_pct": 15.5}
    ok, reason = should_dispatch_signal(upgraded, "2026-12-25", json.loads(state_path.read_text()))
    assert ok and reason == "edge_improved"
    r3 = run_alert_pass(
        mode="pretip", sinks=("stdout",), include_leans=False, dry_run=False,
        state_path=state_path, audit_path=audit_path,
        card_override={**card, "bets": [upgraded]},
    )
    assert r3["dispatched"] == 1
    assert len(audit_path.read_text().strip().splitlines()) == 2


def test_paper_trader_grading_clv_and_endpoint() -> None:
    from api.shared.paper_trader_helpers import fill_payout_b, grade_paper_bets_batch

    b_k, p_k = fill_payout_b("kalshi_cents", 32.0)
    assert p_k == pytest.approx(0.32, abs=1e-6)
    assert b_k == pytest.approx(68.0 / 32.0, abs=1e-6)

    finals = {
        "401999111": {
            "event_id": "401999111", "completed": True, "state": "post", "status_detail": "Final",
            "home_abbr": "GSW", "away_abbr": "DEN", "home_score": 116, "away_score": 110,
            "h_ls": [28, 30, 30, 28], "a_ls": [30, 26, 26, 28],
            "close_spread_home": -2.5, "close_ou": 233.5,
        }
    }
    bets = [
        {
            "id": "p1", "event_id": "401999111", "game_date": "2026-12-25",
            "home_abbr": "GSW", "away_abbr": "DEN", "market": "MONEYLINE",
            "pick_team": "GSW", "line": None, "odds_format": "kalshi_cents",
            "fill_price": 32.0, "stake_dollars": 10.0,
        },
        {
            "id": "p2", "event_id": "401999111", "game_date": "2026-12-25",
            "home_abbr": "GSW", "away_abbr": "DEN", "market": "TOTALS_OU",
            "pick_team": "UNDER", "line": 235.5, "odds_format": "american",
            "fill_price": -110.0, "stake_dollars": 11.0,
        },
    ]
    out = grade_paper_bets_batch(bets, finals_override=finals)
    assert out["graded_count"] == 2
    by_id = {r["id"]: r for r in out["results"]}
    assert by_id["p1"]["status"] == "win"
    assert by_id["p1"]["pnl_dollars"] == pytest.approx(21.25, abs=0.02)
    assert by_id["p1"]["clv_unit"] == "pp" and by_id["p1"]["clv_value"] > 0.0
    assert by_id["p2"]["status"] == "win"
    assert by_id["p2"]["pnl_dollars"] == pytest.approx(10.0, abs=0.02)
    assert by_id["p2"]["clv_value"] == pytest.approx(2.0, abs=0.01)

    app = create_app()
    with TestClient(app) as client:
        resp = client.post("/api/bets/paper/grade", json={"bets": []})
        assert resp.status_code == 200
        assert resp.json()["graded_count"] == 0


def test_auto_paper_trader_kalshi_bid_plus_1c_caps_and_grading(tmp_path: Path) -> None:
    from pipelines.auto_paper_trader import run_auto_paper_pass

    trades_p = tmp_path / "paper_trades.jsonl"
    sum_p = tmp_path / "paper_summary.json"
    card = {
        "date": "2026-12-25",
        "bets": [
            {
                "signal_id": "401999:ml_ev", "event_id": "401999", "state": "pre",
                "home_team": "gsw", "away_team": "den", "home_abbr": "GSW", "away_abbr": "DEN",
                "market": "MONEYLINE", "pocket": "HEALTHY_ML_DOG_STRONG", "action": "BET",
                "pick_team": "GSW", "pick_label": "GSW ML (+180)", "win_prob_pick": 0.45,
                "ev_pct": 25.0, "venue_hint": "Kalshi Limit",
            },
            {
                # Illiquid book (spread 12c > 8c) must be rejected!
                "signal_id": "402000:ml_ev", "event_id": "402000", "state": "pre",
                "home_team": "nyk", "away_team": "sas", "home_abbr": "NYK", "away_abbr": "SAS",
                "market": "MONEYLINE", "pocket": "HEALTHY_ML_DOG_STRONG", "action": "BET",
                "pick_team": "NYK", "pick_label": "NYK ML (+160)", "win_prob_pick": 0.45,
                "ev_pct": 18.0, "venue_hint": "Kalshi Limit",
            },
        ],
    }
    kalshi_books = {
        ("gsw", "den"): {"home_bid": 0.35, "home_ask": 0.37, "away_bid": 0.64, "away_ask": 0.65, "volume": 150000.0, "home_ticker": "KXNBAGAME-26DEC25DENGSW-GSW"},
        ("nyk", "sas"): {"home_bid": 0.30, "home_ask": 0.42, "away_bid": 0.58, "away_ask": 0.70, "volume": 20000.0, "home_ticker": "KXNBAGAME-26DEC25SASNYK-NYK"},
    }
    r1 = run_auto_paper_pass(
        mode="run", trades_path=trades_p, summary_path=sum_p,
        card_override=card, kalshi_books_override=kalshi_books,
    )
    assert r1["newly_logged"] == 1
    assert r1["skipped_illiquid"] == 1
    assert r1["summary"]["pending_count"] == 1
    logged = json.loads(trades_p.read_text().strip().splitlines()[0])
    assert logged["fill_price"] == pytest.approx(36.0, abs=1e-6)  # realistic bid + 1c!
    assert logged["stake_dollars"] == pytest.approx(10.0, abs=1e-6)  # flat 1% of $1,000

    # Deduplication on 2nd run (keep offline with empty finals_override)
    r2 = run_auto_paper_pass(
        mode="run", trades_path=trades_p, summary_path=sum_p,
        card_override=card, kalshi_books_override=kalshi_books, finals_override={},
    )
    assert r2["newly_logged"] == 0

    # Auto-grade when GSW wins 115-109
    finals = {
        "401999": {
            "event_id": "401999", "completed": True, "state": "post", "status_detail": "Final",
            "home_abbr": "GSW", "away_abbr": "DEN", "home_score": 115, "away_score": 109,
            "h_ls": [28, 30, 29, 28], "a_ls": [27, 28, 27, 27],
            "close_spread_home": -2.5, "close_ou": 235.5,
        }
    }
    r3 = run_auto_paper_pass(
        mode="grade", trades_path=trades_p, summary_path=sum_p, finals_override=finals,
    )
    assert r3["newly_graded"] == 1
    assert r3["summary"]["wins"] == 1
    assert r3["summary"]["current_bankroll"] == pytest.approx(1000.0 + 10.0 * (64.0 / 36.0), abs=0.05)


def test_future_date_guard_blocks_alerts_and_auto_paper(tmp_path: Path, monkeypatch) -> None:
    import pipelines.bet_alert_agent as baa
    import pipelines.auto_paper_trader as apt

    future_card = {
        "date": "2099-12-27",
        "bets_count": 1,
        "leans_count": 0,
        "bets": [{
            "signal_id": "future:ml_ev", "event_id": "999", "state": "pre",
            "home_team": "nyk", "away_team": "bkn", "home_abbr": "NYK", "away_abbr": "BKN",
            "market": "MONEYLINE", "action": "BET", "pick_team": "BKN",
            "pick_label": "BKN YES (27c)", "win_prob_pick": 0.40, "ev_pct": 32.0,
        }],
        "leans": [],
    }
    monkeypatch.setattr(baa, "fetch_bet_card", lambda **kw: future_card)
    res_a = baa.run_alert_pass(
        mode="pretip", sinks=("stdout",), dry_run=True,
        state_path=tmp_path / "st.json", audit_path=tmp_path / "au.jsonl",
    )
    assert res_a["dispatched"] == 0 and res_a.get("skipped_future_date") is True

    monkeypatch.setattr(apt, "build_daily_bet_card", lambda **kw: future_card)
    res_p = apt.run_auto_paper_pass(
        mode="run", trades_path=tmp_path / "pt.jsonl", summary_path=tmp_path / "ps.json",
    )
    assert res_p["newly_logged"] == 0 and res_p.get("skipped_future_date") is True
