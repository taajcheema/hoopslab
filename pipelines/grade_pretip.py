#!/usr/bin/env python3
"""Automated nightly pre-tip grading ledger for HoopsLab.

Scans immutable pre-tip freeze records in `data/snapshots/{season}/pretip/*.json`,
fetches final scores from ESPN's NBA scoreboard, and appends/updates:
  - `data/logs/live_pretip_grades.jsonl` (per-game graded records, keyed by event_id)
  - `data/logs/live_pretip_summary.json` (SU W-L, ATS vs DK close, LogLoss, Brier,
    Margin MAE, and Decision-Tier Track A / Track B accuracy)

Usage:
  .venv/bin/python pipelines/grade_pretip.py --season 2027
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.shared.espn_nba import fetch_scoreboard

logger = logging.getLogger(__name__)

SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots"
LOGS_DIR = REPO_ROOT / "data" / "logs"
DEFAULT_GRADES_PATH = LOGS_DIR / "live_pretip_grades.jsonl"
DEFAULT_SUMMARY_PATH = LOGS_DIR / "live_pretip_summary.json"

_TIERS_ORDER = ("LOCK_85", "TRUST_80", "STRONG_74", "LEAN_66", "PASS")
_CUMULATIVE_MAP = {
    "LOCK_85": {"LOCK_85"},
    "TRUST_80_plus": {"LOCK_85", "TRUST_80"},
    "STRONG_74_plus": {"LOCK_85", "TRUST_80", "STRONG_74"},
    "LEAN_66_plus": {"LOCK_85", "TRUST_80", "STRONG_74", "LEAN_66"},
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _write_json_atomic(payload: Dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    tmp.replace(dest)
    return dest


def _write_jsonl_atomic(rows: Sequence[Dict[str, Any]], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    tmp.replace(dest)
    return dest


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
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


def _clip_prob(p: float) -> float:
    return max(1e-6, min(1.0 - 1e-6, float(p)))


def _score_model_entry(
    prob_home: Optional[float],
    pred_spread_home: Optional[float],
    actual_home_win: int,
    actual_margin_home: float,
    dk_close_spread: Optional[float],
    *,
    evaluate_ats: bool = True,
) -> Optional[Dict[str, Any]]:
    if prob_home is None:
        return None
    p = _clip_prob(prob_home)
    y = int(actual_home_win)
    su_pick = "home" if p >= 0.5 else "away"
    su_correct = (su_pick == "home" and y == 1) or (su_pick == "away" and y == 0)
    ll = -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    brier = (p - float(y)) ** 2
    mae = abs(actual_margin_home - float(pred_spread_home)) if pred_spread_home is not None else None

    ats_pick: Optional[str] = None
    ats_result: Optional[str] = None
    if evaluate_ats and pred_spread_home is not None and dk_close_spread is not None:
        diff_actual = actual_margin_home - float(dk_close_spread)
        diff_model = float(pred_spread_home) - float(dk_close_spread)
        if abs(diff_model) < 1e-9:
            ats_pick = "pass"
            ats_result = "pass"
        elif abs(diff_actual) < 1e-9:
            ats_pick = "home" if diff_model > 0 else "away"
            ats_result = "push"
        else:
            ats_pick = "home" if diff_model > 0 else "away"
            home_covered = diff_actual > 0.0
            ats_result = (
                "win"
                if ((ats_pick == "home" and home_covered) or (ats_pick == "away" and not home_covered))
                else "loss"
            )

    return {
        "win_prob_home": round(p, 6),
        "fair_spread_home": round(float(pred_spread_home), 2) if pred_spread_home is not None else None,
        "su_pick": su_pick,
        "su_correct": bool(su_correct),
        "log_loss": round(ll, 6),
        "brier": round(brier, 6),
        "margin_abs_error": round(mae, 4) if mae is not None else None,
        "ats_pick": ats_pick,
        "ats_result": ats_result,
    }


def _score_decision_tier(tier_block: Optional[Dict[str, Any]], actual_home_win: int) -> Optional[Dict[str, Any]]:
    if not isinstance(tier_block, dict) or not tier_block.get("tier"):
        return None
    pick_side = str(tier_block.get("pick_side") or "").lower()
    if pick_side not in ("home", "away"):
        return None
    correct = (pick_side == "home" and actual_home_win == 1) or (pick_side == "away" and actual_home_win == 0)
    return {
        "tier": str(tier_block["tier"]),
        "pick_side": pick_side,
        "pick_team": str(tier_block.get("pick_team") or ""),
        "confidence": tier_block.get("confidence"),
        "correct": bool(correct),
    }


def grade_single_game(
    frozen_game: Dict[str, Any],
    score_row: Dict[str, Any],
    *,
    season: int = 2027,
) -> Optional[Dict[str, Any]]:
    """Grade one immutable frozen pre-tip game against its final ESPN scoreboard result."""
    state = str(score_row.get("state") or "").lower()
    completed = bool(score_row.get("completed", False)) or state == "post"
    if not completed:
        return None

    home_obj = score_row.get("home") if isinstance(score_row.get("home"), dict) else {}
    away_obj = score_row.get("away") if isinstance(score_row.get("away"), dict) else {}
    home_score = int(home_obj.get("score") if "score" in home_obj else (score_row.get("home_score") or 0))
    away_score = int(away_obj.get("score") if "score" in away_obj else (score_row.get("away_score") or 0))
    if home_score <= 0 or away_score <= 0 or home_score == away_score:
        return None

    actual_margin = float(home_score - away_score)
    actual_home_win = 1 if home_score > away_score else 0

    dk = frozen_game.get("draftkings") or {}
    dk_close_spread = dk.get("close_spread_home") if dk.get("available") else None
    dk_close_prob = dk.get("close_implied_home_prob") if dk.get("available") else None

    kalshi = frozen_game.get("kalshi") or {}
    kalshi_prob = kalshi.get("pretip_home_prob") if kalshi.get("available") else None

    preds = frozen_game.get("predictions") or {}
    v6 = preds.get("v6") if isinstance(preds.get("v6"), dict) else {}
    v6_mkt = preds.get("v6_market") if isinstance(preds.get("v6_market"), dict) else {}

    return {
        "event_id": str(frozen_game["event_id"]),
        "season": int(season),
        "game_date": str(frozen_game.get("game_date") or "")[:10],
        "home_team": str(frozen_game.get("home_team") or ""),
        "away_team": str(frozen_game.get("away_team") or ""),
        "home_score": home_score,
        "away_score": away_score,
        "actual_margin_home": actual_margin,
        "actual_home_win": actual_home_win,
        "dk_close_spread": dk_close_spread,
        "pretip_locked": bool(frozen_game.get("pretip_locked", True)),
        "state_at_freeze": str(frozen_game.get("state_at_freeze") or "pre"),
        "frozen_at": frozen_game.get("frozen_at"),
        "graded_at": _utc_now_iso(),
        "models": {
            "v6": _score_model_entry(
                v6.get("win_prob_home"),
                v6.get("fair_spread_home"),
                actual_home_win,
                actual_margin,
                dk_close_spread,
                evaluate_ats=True,
            ),
            "v6_market": _score_model_entry(
                v6_mkt.get("win_prob_home"),
                v6_mkt.get("fair_spread_home"),
                actual_home_win,
                actual_margin,
                dk_close_spread,
                evaluate_ats=True,
            ),
            "draftkings_close": _score_model_entry(
                dk_close_prob,
                dk_close_spread,
                actual_home_win,
                actual_margin,
                dk_close_spread,
                evaluate_ats=False,
            ),
            "kalshi_pretip": _score_model_entry(
                kalshi_prob,
                None,
                actual_home_win,
                actual_margin,
                dk_close_spread,
                evaluate_ats=False,
            ),
        },
        "decision_tiers": {
            "track_a": _score_decision_tier(preds.get("decision_tier_track_a"), actual_home_win),
            "track_b": _score_decision_tier(preds.get("decision_tier_track_b"), actual_home_win),
        },
    }


def summarize_grades(rows: Sequence[Dict[str, Any]], *, season: int = 2027) -> Dict[str, Any]:
    """Aggregate SU W-L, ATS vs DK close, LogLoss, Brier, Margin MAE, and Decision-Tier accuracy."""
    dates = sorted({str(r.get("game_date") or "")[:10] for r in rows if r.get("game_date")})

    models_summary: Dict[str, Dict[str, Any]] = {}
    for mkey in ("v6", "v6_market", "draftkings_close", "kalshi_pretip"):
        entries = [
            (r.get("models") or {}).get(mkey)
            for r in rows
            if isinstance((r.get("models") or {}).get(mkey), dict)
        ]
        n = len(entries)
        su_w = sum(1 for e in entries if e.get("su_correct"))
        su_l = n - su_w
        ats_w = sum(1 for e in entries if e.get("ats_result") == "win")
        ats_l = sum(1 for e in entries if e.get("ats_result") == "loss")
        ats_p = sum(1 for e in entries if e.get("ats_result") == "push")
        ats_decided = ats_w + ats_l
        maes = [float(e["margin_abs_error"]) for e in entries if e.get("margin_abs_error") is not None]
        models_summary[mkey] = {
            "n_games": n,
            "su_wins": su_w,
            "su_losses": su_l,
            "su_accuracy_pct": round(100.0 * su_w / n, 2) if n > 0 else None,
            "ats_wins": ats_w,
            "ats_losses": ats_l,
            "ats_pushes": ats_p,
            "ats_win_pct": round(100.0 * ats_w / ats_decided, 2) if ats_decided > 0 else None,
            "log_loss": round(sum(float(e["log_loss"]) for e in entries) / n, 5) if n > 0 else None,
            "brier": round(sum(float(e["brier"]) for e in entries) / n, 5) if n > 0 else None,
            "margin_mae": round(sum(maes) / len(maes), 3) if maes else None,
        }

    def _agg_track(track_key: str) -> Dict[str, Any]:
        entries = [
            (r.get("decision_tiers") or {}).get(track_key)
            for r in rows
            if isinstance((r.get("decision_tiers") or {}).get(track_key), dict)
        ]
        excl: Dict[str, Dict[str, Any]] = {}
        for tier in _TIERS_ORDER:
            sub = [e for e in entries if e.get("tier") == tier]
            w = sum(1 for e in sub if e.get("correct"))
            excl[tier] = {
                "n_games": len(sub),
                "wins": w,
                "losses": len(sub) - w,
                "accuracy_pct": round(100.0 * w / len(sub), 2) if sub else None,
            }
        cum: Dict[str, Dict[str, Any]] = {}
        for cname, allowed in _CUMULATIVE_MAP.items():
            sub = [e for e in entries if e.get("tier") in allowed]
            w = sum(1 for e in sub if e.get("correct"))
            cum[cname] = {
                "n_games": len(sub),
                "wins": w,
                "losses": len(sub) - w,
                "accuracy_pct": round(100.0 * w / len(sub), 2) if sub else None,
            }
        return {"exclusive": excl, "cumulative": cum}

    return {
        "schema_version": 1,
        "season": int(season),
        "updated_at": _utc_now_iso(),
        "n_games_graded": len(rows),
        "dates_covered": dates,
        "models": models_summary,
        "decision_tiers": {
            "track_a": _agg_track("track_a"),
            "track_b": _agg_track("track_b"),
        },
    }


def run_grade_pretip(
    season: int = 2027,
    *,
    pretip_dir: Optional[Path] = None,
    grades_path: Path = DEFAULT_GRADES_PATH,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
    date_filter: Optional[str] = None,
    regrade: bool = False,
    scores_by_event: Optional[Dict[str, Dict[str, Any]]] = None,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Scan frozen pre-tip JSONs, fetch ESPN final scores, and update grades JSONL + summary JSON."""
    pdir = pretip_dir or (SNAPSHOTS_DIR / str(int(season)) / "pretip")
    existing_rows = _read_jsonl(grades_path)
    graded_by_id: Dict[str, Dict[str, Any]] = {
        str(r["event_id"]): r for r in existing_rows if r.get("event_id")
    }

    client = session or requests.Session()
    newly_graded = 0
    files_scanned = 0

    pretip_files = sorted(pdir.glob("*.json")) if pdir.is_dir() else []
    for pfile in pretip_files:
        slate_date = pfile.stem[:10]
        if date_filter and slate_date != str(date_filter)[:10]:
            continue
        files_scanned += 1
        try:
            doc = json.loads(pfile.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Skipping unreadable pre-tip file %s: %s", pfile, exc)
            continue

        raw_games = doc.get("games") or {}
        frozen_list: List[Dict[str, Any]] = (
            list(raw_games.values()) if isinstance(raw_games, dict) else (raw_games if isinstance(raw_games, list) else [])
        )
        pending = [
            g for g in frozen_list
            if isinstance(g, dict) and g.get("event_id") and (regrade or str(g["event_id"]) not in graded_by_id)
        ]
        if not pending:
            continue

        if scores_by_event is not None:
            score_map = scores_by_event
        else:
            try:
                sb = fetch_scoreboard(slate_date, timeout=12, session=client)
                score_map = {str(g["event_id"]): g for g in (sb.get("games") or []) if g.get("event_id")}
            except Exception as exc:
                logger.warning("Failed to fetch ESPN scoreboard for %s: %s", slate_date, exc)
                continue

        for fg in pending:
            eid = str(fg["event_id"])
            sc = score_map.get(eid)
            if not isinstance(sc, dict):
                continue
            graded = grade_single_game(fg, sc, season=season)
            if graded is not None:
                graded_by_id[eid] = graded
                newly_graded += 1

    ordered = sorted(
        graded_by_id.values(),
        key=lambda r: (str(r.get("game_date") or ""), str(r.get("event_id") or "")),
    )
    _write_jsonl_atomic(ordered, grades_path)
    summary = summarize_grades(ordered, season=season)
    _write_json_atomic(summary, summary_path)

    return {
        "season": int(season),
        "files_scanned": files_scanned,
        "newly_graded": newly_graded,
        "total_graded": len(ordered),
        "grades_path": str(grades_path),
        "summary_path": str(summary_path),
        "summary": summary,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Grade frozen pre-tip NBA slates against ESPN final scores.")
    parser.add_argument("--season", type=int, default=2027, help="Target NBA season year (default: 2027)")
    parser.add_argument("--date", default=None, help="Optional single YYYY-MM-DD slate date to grade")
    parser.add_argument("--regrade", action="store_true", help="Regrade already-logged event IDs")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    res = run_grade_pretip(season=args.season, date_filter=args.date, regrade=args.regrade)
    m_v6 = res["summary"]["models"]["v6"]
    print(
        f"Pre-tip grading complete (season={res['season']}): scanned={res['files_scanned']} files, "
        f"newly_graded={res['newly_graded']}, total_graded={res['total_graded']} | "
        f"v6 SU={m_v6['su_wins']}-{m_v6['su_losses']} ATS={m_v6['ats_wins']}-{m_v6['ats_losses']}-{m_v6['ats_pushes']} "
        f"LL={m_v6['log_loss']} Brier={m_v6['brier']} MAE={m_v6['margin_mae']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
