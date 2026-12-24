"""Immutable pre-tip slate freezer (`data/snapshots/{season}/pretip/{YYYY-MM-DD}.json`).

Locks pre-game context (dynamic rest/B2B, National TV, officials, confirmed starters,
effective injuries with starter-overrides-Out applied, DraftKings open & close lines,
pre-tip Kalshi probabilities, and frozen v6 / v6_market / Decision Tier Track A & B
predictions).

IMMUTABILITY INVARIANT:
Once a game's `state` becomes `"in"` or `"post"`, its frozen pre-tip odds, injuries,
starters, and predictions are NEVER overwritten. While `state == "pre"`, repeated
refreshes (e.g. 5:15 PM ET and 7:15 PM ET) cleanly update late scratches, confirmed
starters, and closing line movement while preserving opening lines.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from api.shared.contracts import PredictionRequest
from api.shared.inference_service import InferenceService
from api.shared.slate_helpers import (
    build_locked_steam_signal,
    compute_dynamic_rest_days,
    current_nba_date_et,
    extract_game_injury_overrides,
    find_enrichment_for_game,
    nba_game_date_et,
)
from api.shared.storage import LocalStorageService

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _write_json_atomic(payload: Dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    tmp_path.replace(dest)
    return dest


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except Exception:
        return None


def _match_kalshi_row(
    kalshi_games: List[Dict[str, Any]],
    home_team: str,
    away_team: str,
    game_date: str,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Match a Kalshi KXNBAGAME row for `(home_team, away_team, game_date)`."""
    fallback: Tuple[Optional[Dict[str, Any]], bool] = (None, False)
    for row in kalshi_games:
        if not isinstance(row, dict):
            continue
        rh = str(row.get("home_team") or "").lower()
        ra = str(row.get("away_team") or "").lower()
        rgd = str(row.get("game_date") or "")[:10]
        if rh == home_team and ra == away_team:
            if rgd == game_date:
                return row, False
            if fallback[0] is None:
                fallback = (row, False)
        elif rh == away_team and ra == home_team:
            if rgd == game_date:
                return row, True
            if fallback[0] is None:
                fallback = (row, True)
    return fallback


def _build_draftkings_block(
    enr: Optional[Dict[str, Any]],
    prev_dk: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    odds = ((enr or {}).get("pretip_odds") or (enr or {}).get("odds") or {}) if isinstance(enr, dict) else {}
    prev_dk = prev_dk if isinstance(prev_dk, dict) else {}
    if not odds.get("available"):
        return prev_dk if prev_dk.get("available") else {"available": False, "provider": None}

    def _keep_open(new_val: Any, prev_key: str) -> Any:
        return new_val if new_val is not None else prev_dk.get(prev_key)

    return {
        "available": True,
        "provider": odds.get("provider") or "DraftKings",
        "details": odds.get("details") or "",
        "open_spread_home": _keep_open(odds.get("open_home_team_spread"), "open_spread_home"),
        "close_spread_home": odds.get("home_team_spread"),
        "open_spread_espn_home_line": _keep_open(
            odds.get("open_spread_espn_home_line"), "open_spread_espn_home_line"
        ),
        "close_spread_espn_home_line": odds.get("spread_espn_home_line"),
        "open_over_under": _keep_open(odds.get("open_over_under"), "open_over_under"),
        "close_over_under": odds.get("over_under"),
        "open_home_moneyline": _keep_open(odds.get("open_home_moneyline"), "open_home_moneyline"),
        "open_away_moneyline": _keep_open(odds.get("open_away_moneyline"), "open_away_moneyline"),
        "close_home_moneyline": odds.get("home_moneyline"),
        "close_away_moneyline": odds.get("away_moneyline"),
        "open_implied_home_prob": _keep_open(odds.get("open_implied_home_prob"), "open_implied_home_prob"),
        "open_implied_away_prob": _keep_open(odds.get("open_implied_away_prob"), "open_implied_away_prob"),
        "close_implied_home_prob": odds.get("implied_home_prob"),
        "close_implied_away_prob": odds.get("implied_away_prob"),
        "vig_pct": odds.get("vig_pct"),
    }


def _build_kalshi_block(
    krow: Optional[Dict[str, Any]],
    flipped: bool,
    cur_state: str,
    prev_kalshi: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    prev_k = prev_kalshi if isinstance(prev_kalshi, dict) else {}
    if not isinstance(krow, dict):
        return prev_k if prev_k.get("available") else {"available": False}

    raw_pt = krow.get("pretip_home_prob")
    if cur_state == "pre":
        p_home = raw_pt if raw_pt is not None else krow.get("market_home_prob")
    else:
        # Strict pre-tip guard: never read live market_home_prob once game is in/post!
        p_home = raw_pt

    if p_home is None:
        return prev_k if prev_k.get("available") else {"available": False, "ticker": krow.get("ticker")}

    p_h = round(1.0 - float(p_home) if flipped else float(p_home), 4)
    p_a = round(1.0 - p_h, 4)

    open_raw = krow.get("opening_home_prob")
    if prev_k.get("opening_home_prob") is not None:
        open_h = round(float(prev_k["opening_home_prob"]), 4)
    elif open_raw is not None:
        open_h = round(1.0 - float(open_raw) if flipped else float(open_raw), 4)
    else:
        open_h = p_h

    delta_pp = round((p_h - open_h) * 100.0, 2)
    return {
        "available": True,
        "event_ticker": krow.get("event_ticker"),
        "ticker": krow.get("ticker"),
        "opening_home_prob": open_h,
        "pretip_home_prob": p_h,
        "pretip_away_prob": p_a,
        "delta_pp": delta_pp,
        "severity": str(krow.get("severity") or "none"),
        "has_alert": bool(krow.get("has_alert", False)),
        "snapshots_count": int(krow.get("snapshots_count", 1) or 1),
        "updated_at": krow.get("pretip_captured_at") or krow.get("updated_at"),
    }


def _infer_storage_root(snapshots_root: Path) -> Path:
    """Resolve HoopsLab root directory matching a custom or default `snapshots_root`."""
    cand = snapshots_root.resolve().parent.parent
    if (cand / "data" / "nba_arenas_geo.json").is_file():
        return cand
    return REPO_ROOT


def freeze_pretip_slate(
    season: int = 2027,
    *,
    slate_date: Optional[str] = None,
    scoreboard_payload: Optional[Dict[str, Any]] = None,
    enrichment_payload: Optional[Dict[str, Any]] = None,
    kalshi_payload: Optional[Dict[str, Any]] = None,
    snapshots_root: Path = SNAPSHOTS_DIR,
    storage: Optional[LocalStorageService] = None,
    inference: Optional[InferenceService] = None,
) -> Dict[str, Any]:
    """Create or update the immutable pre-tip slate file `data/snapshots/{season}/pretip/{YYYY-MM-DD}.json`."""
    season_dir = snapshots_root / str(int(season))
    sb = scoreboard_payload if scoreboard_payload is not None else (_read_json_safe(season_dir / "latest_scoreboard.json") or {})
    enr_all = enrichment_payload if enrichment_payload is not None else (_read_json_safe(season_dir / "latest_slate_enrichment.json") or {})
    kal_all = kalshi_payload if kalshi_payload is not None else (_read_json_safe(season_dir / "latest_kalshi_games.json") or {})

    sb_games = list(sb.get("games") or [])
    if slate_date:
        target_date = str(slate_date)[:10]
    elif sb_games:
        first_gd = nba_game_date_et(sb_games[0].get("start_time") or sb_games[0].get("game_date"))
        target_date = first_gd or str(sb.get("date") or current_nba_date_et())[:10]
    else:
        target_date = str(sb.get("date") or current_nba_date_et())[:10]

    pretip_path = season_dir / "pretip" / f"{target_date}.json"
    existing_doc = _read_json_safe(pretip_path) or {}
    existing_raw = existing_doc.get("games") or {}
    existing_games: Dict[str, Dict[str, Any]] = {}
    if isinstance(existing_raw, dict):
        existing_games = {str(k): v for k, v in existing_raw.items() if isinstance(v, dict)}
    elif isinstance(existing_raw, list):
        existing_games = {str(v.get("event_id")): v for v in existing_raw if isinstance(v, dict) and v.get("event_id")}

    stor = storage or LocalStorageService(root=_infer_storage_root(snapshots_root), season=int(season))
    inf = inference or InferenceService(storage=stor)
    profiles = stor.get_team_profiles()

    kalshi_games = kal_all.get("games") if isinstance(kal_all, dict) else []
    kalshi_games = kalshi_games if isinstance(kalshi_games, list) else []

    now_iso = _utc_now_iso()
    frozen_games: Dict[str, Dict[str, Any]] = dict(existing_games)
    updated_count = 0
    preserved_locked_count = 0

    for g in sb_games:
        if not isinstance(g, dict):
            continue
        eid = str(g.get("event_id") or "").strip()
        if not eid:
            continue
        cur_state = str(g.get("state") or "pre").lower()
        h_raw = (g.get("home") or {}).get("team_id") or g.get("home_team")
        a_raw = (g.get("away") or {}).get("team_id") or g.get("away_team")
        home_id = stor.resolve_team_id(h_raw)
        away_id = stor.resolve_team_id(a_raw)
        if not home_id or not away_id or home_id == away_id:
            continue

        prev = existing_games.get(eid)
        # IMMUTABILITY INVARIANT: once state becomes "in" or "post", NEVER overwrite a frozen record!
        if prev is not None and cur_state != "pre":
            frozen_games[eid] = prev
            preserved_locked_count += 1
            continue

        g_date = nba_game_date_et(g.get("start_time") or g.get("game_date"), fallback=target_date)
        enr = find_enrichment_for_game(enr_all, eid, home_id, away_id, game_date=g_date)
        hp, ap = profiles[home_id], profiles[away_id]

        h_rest, h_b2b = compute_dynamic_rest_days(hp, g_date)
        a_rest, a_b2b = compute_dynamic_rest_days(ap, g_date)

        is_nat_tv = bool((enr or {}).get("is_national_tv", False))
        broadcasts = list((enr or {}).get("broadcasts") or [])
        officials = list((enr or {}).get("officials") or [])
        if not officials and prev:
            officials = list(prev.get("officials") or [])

        eff_inj_enr = (enr or {}).get("effective_injuries") or {}
        h_extra_out, h_active_ov = extract_game_injury_overrides(home_id, hp, enr)
        a_extra_out, a_active_ov = extract_game_injury_overrides(away_id, ap, enr)

        dk_block = _build_draftkings_block(enr, (prev or {}).get("draftkings"))
        krow, kflip = _match_kalshi_row(kalshi_games, home_id, away_id, g_date)
        kalshi_block = _build_kalshi_block(krow, kflip, cur_state, (prev or {}).get("kalshi"))

        if kalshi_block.get("available") and kalshi_block.get("pretip_home_prob") is not None:
            mkt_prob_home: Optional[float] = float(kalshi_block["pretip_home_prob"])
            mkt_source: Optional[str] = "kalshi_pretip"
        elif dk_block.get("available") and dk_block.get("close_implied_home_prob") is not None:
            mkt_prob_home = float(dk_block["close_implied_home_prob"])
            mkt_source = "draftkings_ml"
        else:
            mkt_prob_home = None
            mkt_source = None

        pretip_steam = build_locked_steam_signal(kalshi_block)
        neutral = bool(g.get("neutral_site", False))
        dk_close_ou = dk_block.get("close_over_under") if dk_block.get("available") else None
        dk_open_ou = dk_block.get("open_over_under") if dk_block.get("available") else None
        base_req = PredictionRequest(
            home_team=home_id,
            away_team=away_id,
            mode="regseason",
            model_version="v10",
            neutral=neutral,
            home_rest_days=h_rest,
            away_rest_days=a_rest,
            home_b2b=h_b2b,
            away_b2b=a_b2b,
            home_out_players=h_extra_out,
            away_out_players=a_extra_out,
            is_national_tv=is_nat_tv,
            market_ou=dk_close_ou,
            open_ou=dk_open_ou,
            officials=officials,
        )

        # Track A: Pure fundamental v10 (strictly market-free) + v7/v6 compatibility records
        pred_v10 = inf.predict_matchup(
            base_req,
            home_active_players=h_active_ov,
            away_active_players=a_active_ov,
            disable_market=True,
            game_date=g_date,
        )
        # Track B: Market-aware v10_market using ONLY clean pre-tip market prob + Props Oracle
        pred_v10_mkt = (
            inf.predict_matchup(
                base_req.model_copy(update={"model_version": "v10_market", "apply_props_oracle": (cur_state == "pre")}),
                home_active_players=h_active_ov,
                away_active_players=a_active_ov,
                market_prob_override=mkt_prob_home,
                steam_override=pretip_steam,
                game_date=g_date,
            )
            if mkt_prob_home is not None
            else None
        )
        pred_v7 = inf.predict_matchup(
            base_req.model_copy(update={"model_version": "v7"}),
            home_active_players=h_active_ov,
            away_active_players=a_active_ov,
            disable_market=True,
            game_date=g_date,
        )
        pred_v7_mkt = (
            inf.predict_matchup(
                base_req.model_copy(update={"model_version": "v7_market"}),
                home_active_players=h_active_ov,
                away_active_players=a_active_ov,
                market_prob_override=mkt_prob_home,
                steam_override=pretip_steam,
                game_date=g_date,
            )
            if mkt_prob_home is not None
            else None
        )
        pred_v6 = inf.predict_matchup(
            base_req.model_copy(update={"model_version": "v6"}),
            home_active_players=h_active_ov,
            away_active_players=a_active_ov,
            disable_market=True,
            game_date=g_date,
        )
        pred_v6_mkt = (
            inf.predict_matchup(
                base_req.model_copy(update={"model_version": "v6_market"}),
                home_active_players=h_active_ov,
                away_active_players=a_active_ov,
                market_prob_override=mkt_prob_home,
                steam_override=pretip_steam,
                game_date=g_date,
            )
            if mkt_prob_home is not None
            else None
        )

        confirmed_starters = {
            home_id: (eff_inj_enr.get(home_id) or {}).get("confirmed_starters")
            or [
                {"player_id": p.get("player_id", ""), "name": p.get("name", ""), "position": p.get("position", "")}
                for p in ((enr or {}).get("starters") or {}).get(home_id, [])
            ],
            away_id: (eff_inj_enr.get(away_id) or {}).get("confirmed_starters")
            or [
                {"player_id": p.get("player_id", ""), "name": p.get("name", ""), "position": p.get("position", "")}
                for p in ((enr or {}).get("starters") or {}).get(away_id, [])
            ],
        }
        effective_injuries = {
            home_id: [p.model_dump() for p in pred_v7.home_injuries],
            away_id: [p.model_dump() for p in pred_v7.away_injuries],
            "active_overrides": {
                home_id: h_active_ov,
                away_id: a_active_ov,
            },
            "extra_out_overrides": {
                home_id: h_extra_out,
                away_id: a_extra_out,
            },
        }

        comb_miss_par = round(
            sum(float(p.par_pts) for p in pred_v10.home_injuries if p.injury_status in ("Out", "Doubtful"))
            + sum(float(p.par_pts) for p in pred_v10.away_injuries if p.injury_status in ("Out", "Doubtful")),
            2,
        )
        predictions_block: Dict[str, Any] = {
            "v10": {
                "model_version": pred_v10.model_version,
                "win_prob_home": round(pred_v10.win_prob_home, 6),
                "win_prob_away": round(pred_v10.win_prob_away, 6),
                "fair_spread_home": round(pred_v10.fair_spread_home, 2),
                "sigma_margin": round(pred_v10.sigma_margin, 3),
                "sigma_ratio": pred_v10.sigma_ratio,
                "injury_adj_pts": round(pred_v10.injury_adj_pts, 2),
                "rest_travel_adj_pts": round(pred_v10.rest_travel_adj_pts, 2),
                "hca_pts": round(pred_v10.hca_pts, 2),
                "combined_missing_par": comb_miss_par,
            },
            "v10_market": (
                {
                    "model_version": pred_v10_mkt.model_version,
                    "win_prob_home": round(pred_v10_mkt.win_prob_home, 6),
                    "win_prob_away": round(pred_v10_mkt.win_prob_away, 6),
                    "fair_spread_home": round(pred_v10_mkt.fair_spread_home, 2),
                    "sigma_margin": round(pred_v10_mkt.sigma_margin, 3),
                    "sigma_ratio": pred_v10_mkt.sigma_ratio,
                    "market_home_prob_used": round(mkt_prob_home, 6) if mkt_prob_home is not None else None,
                    "market_prob_source": mkt_source,
                    "props_auto_applied": bool((pred_v10_mkt.props_oracle or {}).get("auto_applied", False)),
                }
                if pred_v10_mkt is not None
                else None
            ),
            "totals": pred_v10.totals,
            "first_half": pred_v10.first_half,
            "first_quarter": pred_v10.first_quarter,
            "props_oracle": (pred_v10_mkt.props_oracle if pred_v10_mkt is not None else pred_v10.props_oracle),
            "v7": {
                "model_version": pred_v7.model_version,
                "win_prob_home": round(pred_v7.win_prob_home, 6),
                "win_prob_away": round(pred_v7.win_prob_away, 6),
                "fair_spread_home": round(pred_v7.fair_spread_home, 2),
                "sigma_margin": round(pred_v7.sigma_margin, 3),
                "sigma_ratio": pred_v7.sigma_ratio,
                "injury_adj_pts": round(pred_v7.injury_adj_pts, 2),
                "rest_travel_adj_pts": round(pred_v7.rest_travel_adj_pts, 2),
                "hca_pts": round(pred_v7.hca_pts, 2),
            },
            "v7_market": (
                {
                    "model_version": pred_v7_mkt.model_version,
                    "win_prob_home": round(pred_v7_mkt.win_prob_home, 6),
                    "win_prob_away": round(pred_v7_mkt.win_prob_away, 6),
                    "fair_spread_home": round(pred_v7_mkt.fair_spread_home, 2),
                    "sigma_margin": round(pred_v7_mkt.sigma_margin, 3),
                    "sigma_ratio": pred_v7_mkt.sigma_ratio,
                    "market_home_prob_used": round(mkt_prob_home, 6) if mkt_prob_home is not None else None,
                    "market_prob_source": mkt_source,
                }
                if pred_v7_mkt is not None
                else None
            ),
            "v6": {
                "model_version": pred_v6.model_version,
                "win_prob_home": round(pred_v6.win_prob_home, 6),
                "win_prob_away": round(pred_v6.win_prob_away, 6),
                "fair_spread_home": round(pred_v6.fair_spread_home, 2),
                "sigma_margin": round(pred_v6.sigma_margin, 3),
                "injury_adj_pts": round(pred_v6.injury_adj_pts, 2),
                "rest_travel_adj_pts": round(pred_v6.rest_travel_adj_pts, 2),
                "hca_pts": round(pred_v6.hca_pts, 2),
            },
            "v6_market": (
                {
                    "model_version": pred_v6_mkt.model_version,
                    "win_prob_home": round(pred_v6_mkt.win_prob_home, 6),
                    "win_prob_away": round(pred_v6_mkt.win_prob_away, 6),
                    "fair_spread_home": round(pred_v6_mkt.fair_spread_home, 2),
                    "sigma_margin": round(pred_v6_mkt.sigma_margin, 3),
                    "market_home_prob_used": round(mkt_prob_home, 6) if mkt_prob_home is not None else None,
                    "market_prob_source": mkt_source,
                }
                if pred_v6_mkt is not None
                else None
            ),
            "sigma_margin": round(pred_v10.sigma_margin, 3),
            "decision_tier_track_a": pred_v10.decision_tier,
            "decision_tier_track_b": pred_v10_mkt.decision_tier if pred_v10_mkt is not None else None,
            "decision_tier": (pred_v10_mkt.decision_tier if pred_v10_mkt is not None else pred_v10.decision_tier),
        }

        frozen_games[eid] = {
            "event_id": eid,
            "game_date": g_date,
            "start_time": g.get("start_time") or (enr or {}).get("start_time"),
            "home_team": home_id,
            "away_team": away_id,
            "home_abbr": hp["abbr"],
            "away_abbr": ap["abbr"],
            "neutral_site": neutral,
            "pretip_locked": True,
            "state_at_freeze": cur_state,
            "late_freeze": cur_state != "pre",
            "first_frozen_at": (prev or {}).get("first_frozen_at") or now_iso,
            "frozen_at": now_iso,
            "updates_count": int((prev or {}).get("updates_count", 0)) + 1,
            "home_rest_days": h_rest,
            "away_rest_days": a_rest,
            "home_b2b": h_b2b,
            "away_b2b": a_b2b,
            "is_national_tv": is_nat_tv,
            "broadcasts": broadcasts,
            "officials": officials,
            "confirmed_starters": confirmed_starters,
            "effective_injuries": effective_injuries,
            "draftkings": dk_block,
            "kalshi": kalshi_block,
            "predictions": predictions_block,
        }
        updated_count += 1

    ordered_list = sorted(
        frozen_games.values(),
        key=lambda r: (str(r.get("start_time") or ""), str(r.get("event_id") or "")),
    )
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "season": int(season),
        "date": target_date,
        "updated_at": now_iso,
        "games_count": len(ordered_list),
        "updated_count": updated_count,
        "preserved_locked_count": preserved_locked_count,
        "games": {str(r["event_id"]): r for r in ordered_list},
        "games_list": ordered_list,
    }
    _write_json_atomic(payload, pretip_path)
    return {
        "date": target_date,
        "path": str(pretip_path),
        "games_count": len(ordered_list),
        "updated_count": updated_count,
        "preserved_locked_count": preserved_locked_count,
        "payload": payload,
    }
