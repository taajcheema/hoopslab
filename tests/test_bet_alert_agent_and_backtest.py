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
    wf_dir = REPO_ROOT / ".github" / "workflows"
    for name in ("daily-collect.yml", "steam-monitor.yml"):
        text = (wf_dir / name).read_text(encoding="utf-8")
        for idx, line in enumerate(text.splitlines(), 1):
            if re.match(r"^\s*if:\s*", line):
                assert "secrets." not in line, f"{name}:{idx} references secrets.* inside if:"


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
