"""Pure-stdlib Positive-EV Daily Bet Card engine for HoopsLab v10.

Filters today's NBA slate strictly through the 4 OOT-verified profitable pockets:
  1. Totals O/U (`totals_v1` >= 4.0 pt vs Open O/U -> 59.8% / +14.1% OOT ROI)
  2. Healthy +EV Moneyline (`v10` edge >= 4-6pp vs vig-implied, PAR < 8 -> +14.6% OOT EV)
  3. Shock-Gated Spread ATS (`v10_market` >= 2.0 pt vs DK spread, PAR < 10 -> 54.2% OOT)
  4. Live In-Game (`REGRESSION_BUY` Q1-Q3 +12.6pp edge & Halftime `2H TRUST_80` 82.8%)

Strictly zero numpy/pandas/sklearn/pickle imports so pure-stdlib runtime holds.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from api.shared.contracts import PredictionRequest
from api.shared.inference_service import InferenceService, get_inference_service
from api.shared.inference_v10_helpers import extract_ou_lines_from_game, lookup_props_oracle
from api.shared.live_poller import get_live_poller
from api.shared.slate_helpers import (
    build_locked_steam_signal,
    compute_dynamic_rest_days,
    current_nba_date_et,
    extract_dk_fields,
    extract_game_injury_overrides,
    find_enrichment_for_game,
    find_pretip_record_for_game,
    nba_game_date_et,
)
from api.shared.storage import LocalStorageService, get_storage

_STD_VIG_B = 100.0 / 110.0  # -110 decimal profit per 1u risked
_SQRT_2 = math.sqrt(2.0)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(float(z) / _SQRT_2))


def _american_to_b(ml: Optional[float]) -> Optional[float]:
    if ml is None:
        return None
    v = float(ml)
    if abs(v) < 1e-6:
        return None
    return (v / 100.0) if v > 0.0 else (100.0 / abs(v))


def _format_ml(ml: Optional[float]) -> str:
    if ml is None:
        return "—"
    v = int(round(float(ml)))
    return f"+{v}" if v > 0 else str(v)


def _kelly_units(p: float, b: float, kelly_fraction: float, max_units: float = 2.0) -> Tuple[float, float]:
    """Return `(ev_pct, recommended_units)` where 1.0u = 1% bankroll, capped at `max_units`."""
    p_c = max(0.01, min(0.99, float(p)))
    ev = p_c * b - (1.0 - p_c)
    ev_pct = round(ev * 100.0, 2)
    if ev <= 0.0 or b <= 0.0:
        return ev_pct, 0.0
    full_k = ev / b
    units = min(float(max_units), max(0.0, full_k * float(kelly_fraction) * 100.0))
    return ev_pct, round(units, 2)


def _extract_moneylines(source_game: Optional[Mapping[str, Any]]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Return `(home_ml, away_ml, vig_pct)` from frozen DK block or ESPN enrichment odds."""
    if not isinstance(source_game, Mapping):
        return None, None, None
    dk = source_game.get("draftkings")
    if isinstance(dk, Mapping) and dk.get("available"):
        h_ml = dk.get("close_home_moneyline") if dk.get("close_home_moneyline") is not None else dk.get("open_home_moneyline")
        a_ml = dk.get("close_away_moneyline") if dk.get("close_away_moneyline") is not None else dk.get("open_away_moneyline")
        return (float(h_ml) if h_ml is not None else None), (float(a_ml) if a_ml is not None else None), (
            float(dk["vig_pct"]) if dk.get("vig_pct") is not None else None
        )
    odds = source_game.get("pretip_odds") or source_game.get("odds") or {}
    if isinstance(odds, Mapping) and odds.get("available"):
        h_ml = odds.get("home_moneyline") if odds.get("home_moneyline") is not None else odds.get("open_home_moneyline")
        a_ml = odds.get("away_moneyline") if odds.get("away_moneyline") is not None else odds.get("open_away_moneyline")
        return (float(h_ml) if h_ml is not None else None), (float(a_ml) if a_ml is not None else None), (
            float(odds["vig_pct"]) if odds.get("vig_pct") is not None else None
        )
    return None, None, None


def _fmt_spread_pick(team_abbr: str, team_line: float) -> str:
    if abs(team_line) < 0.05:
        return f"{team_abbr} PK"
    return f"{team_abbr} {team_line:+.1f}"


def evaluate_matchup_bet_signals(
    *,
    event_id: str,
    state: str,
    status_detail: str,
    start_time: Optional[str],
    home_id: str,
    away_id: str,
    home_abbr: str,
    away_abbr: str,
    home_color: str,
    away_color: str,
    v10_prob_home: float,
    v10_spread_home: float,
    v10m_prob_home: float,
    v10m_spread_home: float,
    sigma_margin: float,
    combined_missing_par: float,
    dk_open_spread: Optional[float],
    dk_close_spread: Optional[float],
    dk_home_ml: Optional[float],
    dk_away_ml: Optional[float],
    dk_vig_pct: Optional[float],
    kalshi_prob_home: Optional[float],
    totals: Optional[Mapping[str, Any]],
    props_oracle: Optional[Mapping[str, Any]],
    decision_tier: Optional[Mapping[str, Any]],
    live_regression: Optional[Mapping[str, Any]] = None,
    live_second_half: Optional[Mapping[str, Any]] = None,
    bankroll: float = 1000.0,
    kelly_fraction: float = 0.25,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Evaluate one matchup across all 4 verified EV pockets. Returns `(signals, skip_reasons)`."""
    signals: List[Dict[str, Any]] = []
    skip_reasons: List[str] = []
    is_post = state == "post"
    is_live = state == "in"
    props_applied = bool((props_oracle or {}).get("auto_applied", False))
    props_scratches = len((props_oracle or {}).get("soft_scratches") or [])
    props_caps = len((props_oracle or {}).get("minutes_restrictions") or [])

    base_meta = {
        "event_id": event_id,
        "state": state,
        "status_detail": status_detail,
        "start_time": start_time,
        "home_team": home_id,
        "away_team": away_id,
        "home_abbr": home_abbr,
        "away_abbr": away_abbr,
        "home_color": home_color,
        "away_color": away_color,
        "combined_missing_par": round(combined_missing_par, 2),
        "props_auto_applied": props_applied,
        "props_soft_scratches": props_scratches,
        "props_minutes_caps": props_caps,
        "decision_tier": (decision_tier or {}).get("tier"),
    }

    # 1. LIVE IN-GAME ARBITRAGE (Q1-Q3 REGRESSION_BUY + Halftime 2H TRUST_80)
    if is_live and isinstance(live_regression, Mapping) and live_regression.get("triggered"):
        ltier = str(live_regression.get("tier") or "")
        if ltier in ("REGRESSION_BUY", "STRONG_LIVE_EDGE"):
            edge_pp = float(live_regression.get("edge_pp", 0.0) or 0.0)
            p_live = float(live_regression.get("target_live_prob", 0.55) or 0.55)
            p_br = float(live_regression.get("target_brownian_prob", 0.45) or 0.45)
            b_live = (1.0 - max(0.05, min(0.95, p_br))) / max(0.05, min(0.95, p_br))
            ev_pct, units = _kelly_units(p_live, b_live * 0.96, kelly_fraction, max_units=1.5)
            signals.append({
                **base_meta,
                "signal_id": f"{event_id}:live_arb",
                "market": "LIVE_48M",
                "pocket": ltier,
                "action": "BET" if ltier == "REGRESSION_BUY" else "LEAN",
                "pick_team": str(live_regression.get("target_abbr") or home_abbr),
                "pick_label": f"{live_regression.get('target_abbr', home_abbr)} Live ML",
                "model_line": f"{p_live * 100.0:.1f}% Live v3",
                "market_line": f"{p_br * 100.0:.1f}% Score-Implied",
                "edge_value": round(edge_pp, 1),
                "edge_display": f"+{abs(edge_pp):.1f} pp",
                "win_prob_pick": round(p_live, 4),
                "ev_pct": ev_pct,
                "kelly_units": units,
                "stake_dollars": round(bankroll * units / 100.0, 2),
                "timing": "Live Now (Q1–Q3)",
                "venue_hint": "Kalshi / Live Book",
                "oot_proof": "55.4% vs 42.8% Brownian (+12.6pp OOT)",
                "rationale": str(live_regression.get("reason") or "Trailing favorite vs unsustainably hot opponent shooting"),
            })

    if is_live and isinstance(live_second_half, Mapping):
        t2h = str(live_second_half.get("tier_2h") or "")
        if t2h in ("TRUST_80", "STRONG_74"):
            p2h_h = float(live_second_half.get("win_prob_2h_home", 0.5))
            pick_h = p2h_h >= 0.5
            p_pick = p2h_h if pick_h else (1.0 - p2h_h)
            pick_ab = str(live_second_half.get("pick_2h_team") or (home_abbr if pick_h else away_abbr))
            m2h = float(live_second_half.get("fair_margin_2h_home", 0.0))
            ev_pct, units = _kelly_units(min(0.68, p_pick), _STD_VIG_B, kelly_fraction, max_units=1.5)
            signals.append({
                **base_meta,
                "signal_id": f"{event_id}:second_half",
                "market": "SECOND_HALF",
                "pocket": f"2H_{t2h}",
                "action": "BET" if t2h == "TRUST_80" else "LEAN",
                "pick_team": pick_ab,
                "pick_label": f"{pick_ab} 2H ML / Spread",
                "model_line": f"{pick_ab} {-abs(m2h):.1f} ({p_pick * 100.0:.1f}%)",
                "market_line": "Halftime 2H Line",
                "edge_value": round((p_pick - 0.5238) * 100.0, 1),
                "edge_display": f"{p_pick * 100.0:.1f}% 2H",
                "win_prob_pick": round(p_pick, 4),
                "ev_pct": ev_pct,
                "kelly_units": units,
                "stake_dollars": round(bankroll * units / 100.0, 2),
                "timing": "Halftime Window",
                "venue_hint": "2H -110 / ML",
                "oot_proof": "82.8% 2H TRUST_80 OOT (-205 bps)",
                "rationale": f"Halftime rubber-band + 1H shot-quality reversion favors {pick_ab} in 2H.",
            })

    # 2. TOTALS OVER/UNDER — ALWAYS price against CURRENT tradable market_ou (never a dead open line!)
    # Nested-OOT finding: Near-Open >=4pt = +14.1% ROI (2025-27); Steamed/Closing >=5pt = -2.4% (LEAN only).
    if isinstance(totals, Mapping) and totals.get("predicted_total") is not None:
        pred_tot = float(totals["predicted_total"])
        open_ou = float(totals["open_ou"]) if totals.get("open_ou") is not None else None
        close_ou = float(totals["market_ou"]) if totals.get("market_ou") is not None else None
        ref_line = close_ou if close_ou is not None else open_ou
        near_open = (
            open_ou is not None
            and close_ou is not None
            and abs(close_ou - open_ou) <= 1.5
        ) or (close_ou is None and open_ou is not None)
        steam_move = (close_ou - open_ou) if (open_ou is not None and close_ou is not None) else 0.0
        line_tag = "DK Live (Near Open)" if near_open else ("DK Live (Steamed)" if close_ou is not None else "Open O/U")
        if ref_line is not None:
            edge_tot = pred_tot - ref_line
            abs_e = abs(edge_tot)
            side = "OVER" if edge_tot > 0.0 else "UNDER"
            sigma_tot = max(12.0, float(totals.get("sigma_total", 18.31) or 18.31))
            raw_p = _norm_cdf(abs_e / sigma_tot)
            p_cap = 0.605 if near_open else 0.555
            p_win = min(p_cap, max(0.50, 0.50 + (raw_p - 0.50) * (0.95 if near_open else 0.65)))
            ev_pct, units = _kelly_units(p_win, _STD_VIG_B, kelly_fraction, max_units=2.0)
            ref_fta = float(totals.get("ref_crew_fta_resid", 0.0) or 0.0)
            steam_note = f" (opened {open_ou:.1f}, moved {steam_move:+.1f})" if (open_ou is not None and abs(steam_move) >= 0.5) else ""
            if near_open and abs_e >= 4.0 and ev_pct >= 1.5:
                signals.append({
                    **base_meta,
                    "signal_id": f"{event_id}:totals",
                    "market": "TOTALS_OU",
                    "pocket": "TOTALS_OPEN_STRONG",
                    "action": "BET",
                    "pick_team": side,
                    "pick_label": f"{side} {ref_line:.1f}",
                    "model_line": f"v10 Total {pred_tot:.1f}",
                    "market_line": f"DK {ref_line:.1f} ({line_tag})",
                    "edge_value": round(abs_e, 2),
                    "edge_display": f"{edge_tot:+.1f} pts",
                    "win_prob_pick": round(p_win, 4),
                    "ev_pct": ev_pct,
                    "kelly_units": units,
                    "stake_dollars": round(bankroll * units / 100.0, 2),
                    "timing": "Strike Early (6:30–8 AM PT)" if not is_post else "Locked Pre-Tip",
                    "venue_hint": "DK / FD / Circa -110",
                    "oot_proof": "59.8% OOT (+14.1% ROI, +2.89pt CLV)",
                    "rationale": f"totals_v1 projects {pred_tot:.1f} vs live {ref_line:.1f}{steam_note} (ref FTA {ref_fta:+.2f}).",
                })
            elif ((abs_e >= 2.5 and near_open) or abs_e >= 3.0) and ev_pct >= 0.5:
                signals.append({
                    **base_meta,
                    "signal_id": f"{event_id}:totals",
                    "market": "TOTALS_OU",
                    "pocket": "TOTALS_OPEN_LEAN" if near_open else "TOTALS_CLOSE_LEAN",
                    "action": "LEAN",
                    "pick_team": side,
                    "pick_label": f"{side} {ref_line:.1f}",
                    "model_line": f"v10 Total {pred_tot:.1f}",
                    "market_line": f"DK {ref_line:.1f} ({line_tag})",
                    "edge_value": round(abs_e, 2),
                    "edge_display": f"{edge_tot:+.1f} pts",
                    "win_prob_pick": round(p_win, 4),
                    "ev_pct": ev_pct,
                    "kelly_units": units,
                    "stake_dollars": round(bankroll * units / 100.0, 2),
                    "timing": ("Strike Early (Near Open)" if near_open else "Steamed Line — Watch") if not is_post else "Locked Pre-Tip",
                    "venue_hint": "DK -110 O/U",
                    "oot_proof": "57.3% OOT (>=3pt Open)" if near_open else "Steamed close (BET requires near-open >=4pt)",
                    "rationale": f"totals_v1 leans {side} ({pred_tot:.1f} vs live {ref_line:.1f}{steam_note}).",
                })
            else:
                skip_reasons.append(
                    f"Totals edge {edge_tot:+.1f}pt vs live {ref_line:.1f}"
                    + (f" (steamed {steam_move:+.1f} from {open_ou:.1f} open)" if (open_ou is not None and abs(steam_move) >= 2.0) else " (<3.0pt)")
                )
    else:
        skip_reasons.append("No DK O/U line posted")

    # 3. HEALTHY +EV MONEYLINE (Nested-OOT: Underdogs +20.9% ROI on Kalshi 1%, Favs -2.5% -> LEAN only)
    if combined_missing_par >= 8.0:
        skip_reasons.append(f"Injury chaos (PAR {combined_missing_par:.1f} >= 8.0 blocks ML)")
    else:
        best_ml_sig: Optional[Dict[str, Any]] = None
        if dk_home_ml is not None and dk_away_ml is not None:
            bh, ba = _american_to_b(dk_home_ml), _american_to_b(dk_away_ml)
            if bh and ba:
                imp_h, imp_a = 1.0 / (1.0 + bh), 1.0 / (1.0 + ba)
                eh, ea = v10_prob_home - imp_h, (1.0 - v10_prob_home) - imp_a
                pick_home = eh >= ea
                edge_pp = (eh if pick_home else ea) * 100.0
                p_pick = v10_prob_home if pick_home else (1.0 - v10_prob_home)
                ml_pick = dk_home_ml if pick_home else dk_away_ml
                b_pick = bh if pick_home else ba
                cost_pick = 1.0 / (1.0 + b_pick)
                is_dog = cost_pick < 0.50
                ev_pct, units = _kelly_units(p_pick, b_pick, kelly_fraction, max_units=1.5)
                heavy_fav_trap = (ml_pick <= -280.0 and ev_pct < 3.0)
                if heavy_fav_trap:
                    skip_reasons.append(f"Heavy ML juice {_format_ml(ml_pick)} (EV {ev_pct:+.1f}%)")
                elif edge_pp >= 4.0 and ev_pct >= 2.0:
                    is_bet = (edge_pp >= 6.0 and is_dog)
                    best_ml_sig = {
                        **base_meta,
                        "signal_id": f"{event_id}:ml_ev",
                        "market": "MONEYLINE",
                        "pocket": "HEALTHY_ML_DOG_STRONG" if is_bet else "HEALTHY_ML_LEAN",
                        "action": "BET" if is_bet else "LEAN",
                        "pick_team": home_abbr if pick_home else away_abbr,
                        "pick_label": f"{home_abbr if pick_home else away_abbr} ML ({_format_ml(ml_pick)})",
                        "model_line": f"v10 {p_pick * 100.0:.1f}%",
                        "market_line": f"DK {_format_ml(ml_pick)} ({cost_pick * 100.0:.1f}% imp)",
                        "edge_value": round(edge_pp, 1),
                        "edge_display": f"+{edge_pp:.1f} pp",
                        "win_prob_pick": round(p_pick, 4),
                        "ev_pct": ev_pct,
                        "kelly_units": units,
                        "stake_dollars": round(bankroll * units / 100.0, 2),
                        "timing": "Wait T-15m (Starters)" if not is_post else "Locked Pre-Tip",
                        "venue_hint": "Kalshi Limit (~1% vig)" if ((dk_vig_pct or 4.5) >= 3.5 or not is_dog) else f"DK {_format_ml(ml_pick)}",
                        "oot_proof": "+20.9% OOT ROI (Mid-Dogs on Kalshi 1%)" if is_dog else "ML Favorites (-2.5% in 2025–27 -> LEAN only)",
                        "rationale": (
                            f"Healthy dog (PAR {combined_missing_par:.1f} < 8) with +{edge_pp:.1f}pp v10 edge — execute via Kalshi limit."
                            if is_dog
                            else f"Healthy favorite +{edge_pp:.1f}pp edge (downgraded to LEAN: OOT edge concentrates in underdogs)."
                        ),
                    }
                else:
                    skip_reasons.append(f"ML edge {edge_pp:+.1f}pp / EV {ev_pct:+.1f}% (<+4pp)")
        elif kalshi_prob_home is not None:
            kp_h = max(0.03, min(0.97, float(kalshi_prob_home)))
            eh = v10_prob_home - (kp_h + 0.005)
            ea = (1.0 - v10_prob_home) - ((1.0 - kp_h) + 0.005)
            pick_home = eh >= ea
            edge_pp = (eh if pick_home else ea) * 100.0
            p_pick = v10_prob_home if pick_home else (1.0 - v10_prob_home)
            cost = min(0.98, (kp_h if pick_home else (1.0 - kp_h)) + 0.005)
            is_dog = cost < 0.50
            b_k = (1.0 - cost) / cost
            ev_pct, units = _kelly_units(p_pick, b_k, kelly_fraction, max_units=1.5)
            if edge_pp >= 4.0 and ev_pct >= 2.0:
                is_bet = (edge_pp >= 6.0 and is_dog)
                best_ml_sig = {
                    **base_meta,
                    "signal_id": f"{event_id}:ml_ev",
                    "market": "MONEYLINE",
                    "pocket": "HEALTHY_ML_DOG_STRONG" if is_bet else "HEALTHY_ML_LEAN",
                    "action": "BET" if is_bet else "LEAN",
                    "pick_team": home_abbr if pick_home else away_abbr,
                    "pick_label": f"{home_abbr if pick_home else away_abbr} YES ({int(round(cost * 100))}c)",
                    "model_line": f"v10 {p_pick * 100.0:.1f}%",
                    "market_line": f"Kalshi {int(round(cost * 100))}c",
                    "edge_value": round(edge_pp, 1),
                    "edge_display": f"+{edge_pp:.1f} pp",
                    "win_prob_pick": round(p_pick, 4),
                    "ev_pct": ev_pct,
                    "kelly_units": units,
                    "stake_dollars": round(bankroll * units / 100.0, 2),
                    "timing": "Wait T-15m (Starters)" if not is_post else "Locked Pre-Tip",
                    "venue_hint": "Kalshi Limit (~1% vig)",
                    "oot_proof": "+20.9% OOT ROI (Mid-Dogs on Kalshi 1%)" if is_dog else "ML Favorites (-2.5% in 2025–27 -> LEAN only)",
                    "rationale": f"Healthy slate (PAR {combined_missing_par:.1f} < 8) with +{edge_pp:.1f}pp edge vs Kalshi.",
                }
        if best_ml_sig is not None:
            signals.append(best_ml_sig)

    # 4. SHOCK-GATED SPREAD ATS (Nested-OOT: >=3.0pt = 56.0% / +7.0% ROI in 2025-27; 2.0-2.9pt -> LEAN)
    if dk_close_spread is not None:
        if combined_missing_par >= 10.0:
            skip_reasons.append(f"Injury chaos (PAR {combined_missing_par:.1f} >= 10.0 blocks ATS)")
        else:
            ats_edge_m = v10m_spread_home - float(dk_close_spread)
            ats_edge_f = v10_spread_home - float(dk_close_spread)
            same_side = (ats_edge_m * ats_edge_f) > 0.0
            abs_m = abs(ats_edge_m)
            pick_home = ats_edge_m > 0.0
            bet_line = (-float(dk_close_spread)) if pick_home else float(dk_close_spread)
            pick_ab = home_abbr if pick_home else away_abbr
            sig_m = max(10.0, float(sigma_margin or 13.46))
            raw_p_ats = _norm_cdf(abs_m / sig_m)
            p_ats = min(0.575, max(0.50, 0.50 + (raw_p_ats - 0.50) * 0.72))
            ev_pct, units = _kelly_units(p_ats, _STD_VIG_B, kelly_fraction, max_units=1.5)
            is_strong = (abs_m >= 3.0 and same_side)
            if is_strong and ev_pct >= 1.0:
                signals.append({
                    **base_meta,
                    "signal_id": f"{event_id}:ats",
                    "market": "SPREAD_ATS",
                    "pocket": "V10M_ATS_STRONG_3PT",
                    "action": "BET",
                    "pick_team": pick_ab,
                    "pick_label": _fmt_spread_pick(pick_ab, bet_line),
                    "model_line": f"v10m {_fmt_spread_pick(home_abbr, -v10m_spread_home)}",
                    "market_line": f"DK {_fmt_spread_pick(home_abbr, -float(dk_close_spread))}",
                    "edge_value": round(abs_m, 2),
                    "edge_display": f"+{abs_m:.1f} pts",
                    "win_prob_pick": round(p_ats, 4),
                    "ev_pct": ev_pct,
                    "kelly_units": units,
                    "stake_dollars": round(bankroll * units / 100.0, 2),
                    "timing": "Pre-Tip (T-15m)" if not is_post else "Locked Pre-Tip",
                    "venue_hint": "DK -110 Spread",
                    "oot_proof": "56.0% ATS OOT (+7.0% ROI in 2025–27 >=3pt)",
                    "rationale": f"v10_market ({v10m_spread_home:+.1f}) & v10 both beat DK ({dk_close_spread:+.1f}) by >=3.0 pts ({abs_m:.1f}).",
                })
            elif abs_m >= 2.0 and same_side and ev_pct > 0.0:
                signals.append({
                    **base_meta,
                    "signal_id": f"{event_id}:ats",
                    "market": "SPREAD_ATS",
                    "pocket": "V10M_ATS_LEAN",
                    "action": "LEAN",
                    "pick_team": pick_ab,
                    "pick_label": _fmt_spread_pick(pick_ab, bet_line),
                    "model_line": f"v10m {_fmt_spread_pick(home_abbr, -v10m_spread_home)}",
                    "market_line": f"DK {_fmt_spread_pick(home_abbr, -float(dk_close_spread))}",
                    "edge_value": round(abs_m, 2),
                    "edge_display": f"+{abs_m:.1f} pts",
                    "win_prob_pick": round(p_ats, 4),
                    "ev_pct": ev_pct,
                    "kelly_units": units,
                    "stake_dollars": round(bankroll * units / 100.0, 2),
                    "timing": "Pre-Tip (T-15m)" if not is_post else "Locked Pre-Tip",
                    "venue_hint": "DK -110 Spread",
                    "oot_proof": "2.0–2.9pt closing ATS = LEAN (BET requires >=3.0pt)",
                    "rationale": f"v10_market & v10 both lean {pick_ab} ATS (+{abs_m:.1f} pts; below 3.0pt BET bar).",
                })
            else:
                skip_reasons.append(f"ATS edge {abs_m:.1f}pt (<2.0pt)")
    else:
        skip_reasons.append("No DK spread posted")

    return signals, skip_reasons


def build_daily_bet_card(
    *,
    storage: Optional[LocalStorageService] = None,
    inference: Optional[InferenceService] = None,
    poller: Optional[Any] = None,
    apply_props_oracle: bool = True,
    bankroll: float = 1000.0,
    kelly_fraction: float = 0.25,
) -> Dict[str, Any]:
    """Build today's complete Positive-EV Daily Bet Card across all slate games + graded CLV ledger."""
    stor = storage or get_storage()
    inf = inference or get_inference_service()
    poll = poller or get_live_poller()

    live_games_all = poll.get_live_games()
    profiles = stor.get_team_profiles()
    enrichment_snap = stor.get_slate_enrichment_snapshot()
    props_snap = stor.get_player_props_snapshot()
    today_et = current_nba_date_et()
    pretip_by_date: Dict[str, Dict[str, Any]] = {}

    # Strictly scope to today_et when games exist today; only fall forward to next slate on off-days
    dated_games = [(g, nba_game_date_et(g.start_time, fallback=today_et)) for g in live_games_all]
    today_games = [(g, gd) for g, gd in dated_games if gd == today_et]
    if today_games:
        live_games = [g for g, _ in today_games]
        active_date = today_et
    else:
        avail_dates = sorted({gd for _, gd in dated_games if gd})
        active_date = avail_dates[0] if avail_dates else today_et
        live_games = [g for g, gd in dated_games if gd == active_date]

    bets: List[Dict[str, Any]] = []
    leans: List[Dict[str, Any]] = []
    passed_games: List[Dict[str, Any]] = []
    slate_dates: List[str] = [active_date] if live_games else []

    for g in live_games:
        home_id = str(g.home["team_id"])
        away_id = str(g.away["team_id"])
        if home_id not in profiles or away_id not in profiles:
            continue
        hp, ap = profiles[home_id], profiles[away_id]
        g_date = nba_game_date_et(g.start_time, fallback=today_et)
        slate_dates.append(g_date)
        enr = find_enrichment_for_game(enrichment_snap, g.event_id, home_id, away_id, game_date=g_date)
        if g_date not in pretip_by_date:
            pretip_by_date[g_date] = stor.get_pretip_slate(g_date)
        frozen = find_pretip_record_for_game(pretip_by_date[g_date], g.event_id, home_id, away_id)

        is_started = g.state in ("in", "post")
        if is_started and frozen and frozen.get("home_rest_days") is not None and frozen.get("away_rest_days") is not None:
            h_rest, a_rest = int(frozen["home_rest_days"]), int(frozen["away_rest_days"])
            h_b2b, a_b2b = bool(frozen.get("home_b2b", h_rest == 0)), bool(frozen.get("away_b2b", a_rest == 0))
        else:
            h_rest, h_b2b = compute_dynamic_rest_days(hp, g_date)
            a_rest, a_b2b = compute_dynamic_rest_days(ap, g_date)

        ctx_src = frozen if (is_started and frozen) else (enr or frozen or {})
        is_nat_tv = bool(ctx_src.get("is_national_tv", False))
        neutral = bool(ctx_src.get("neutral_site", False))
        officials = list((enr or {}).get("officials") or (frozen or {}).get("officials") or [])
        dk_src = frozen if (is_started and frozen and (frozen.get("draftkings") or {}).get("available")) else (enr or frozen)
        dk_fields = extract_dk_fields(dk_src, prefer_pretip=True)
        ou_fields = extract_ou_lines_from_game(dk_src, prefer_pretip=True)
        dk_h_ml, dk_a_ml, dk_vig = _extract_moneylines(dk_src)
        _, props_refs = lookup_props_oracle(props_snap, home_id, away_id)
        if not officials and props_refs:
            officials = props_refs

        h_extra_out, h_active_ov = extract_game_injury_overrides(home_id, hp, enr)
        a_extra_out, a_active_ov = extract_game_injury_overrides(away_id, ap, enr)
        locked_steam = (
            build_locked_steam_signal(frozen.get("kalshi"))
            if (is_started and frozen)
            else stor.get_kalshi_game_steam(home_id, away_id, game_date=g_date, prefer_pretip=True)
        )
        kalshi_prob = locked_steam.market_home_prob if (locked_steam and locked_steam.market_home_prob is not None) else None
        mkt_prob = kalshi_prob if kalshi_prob is not None else dk_fields["dk_implied_home_prob"]

        req_base = PredictionRequest(
            home_team=home_id, away_team=away_id, mode="regseason", model_version="v10",
            neutral=neutral, home_rest_days=h_rest, away_rest_days=a_rest,
            home_b2b=h_b2b, away_b2b=a_b2b,
            home_out_players=h_extra_out, away_out_players=a_extra_out,
            is_national_tv=is_nat_tv, market_ou=ou_fields["dk_over_under"],
            open_ou=ou_fields["open_over_under"], officials=officials,
            apply_props_oracle=(apply_props_oracle and not is_started),
        )
        p10 = inf.predict_matchup(
            req_base, home_active_players=h_active_ov, away_active_players=a_active_ov,
            market_prob_override=mkt_prob, steam_override=locked_steam,
            disable_market=(not apply_props_oracle and mkt_prob is None), game_date=g_date,
        )
        p10m = inf.predict_matchup(
            req_base.model_copy(update={"model_version": "v10_market"}),
            home_active_players=h_active_ov, away_active_players=a_active_ov,
            market_prob_override=mkt_prob, steam_override=locked_steam,
            disable_market=(mkt_prob is None), game_date=g_date,
        )
        comb_miss_par = (
            sum(float(p.par_pts) for p in p10.home_injuries if p.injury_status in ("Out", "Doubtful"))
            + sum(float(p.par_pts) for p in p10.away_injuries if p.injury_status in ("Out", "Doubtful"))
        )

        sigs, skips = evaluate_matchup_bet_signals(
            event_id=g.event_id, state=g.state, status_detail=g.status_detail, start_time=g.start_time,
            home_id=home_id, away_id=away_id, home_abbr=hp["abbr"], away_abbr=ap["abbr"],
            home_color=hp["color"], away_color=ap["color"],
            v10_prob_home=p10.win_prob_home, v10_spread_home=p10.fair_spread_home,
            v10m_prob_home=p10m.win_prob_home, v10m_spread_home=p10m.fair_spread_home,
            sigma_margin=p10.sigma_margin, combined_missing_par=comb_miss_par,
            dk_open_spread=dk_fields["dk_open_spread"], dk_close_spread=dk_fields["dk_close_spread"],
            dk_home_ml=dk_h_ml, dk_away_ml=dk_a_ml, dk_vig_pct=dk_vig,
            kalshi_prob_home=kalshi_prob, totals=p10.totals, props_oracle=p10.props_oracle,
            decision_tier=p10m.decision_tier,
            live_regression=g.live.regression_alert if g.live else None,
            live_second_half=g.second_half,
            bankroll=bankroll, kelly_fraction=kelly_fraction,
        )
        has_bet = False
        for s in sigs:
            if s["action"] == "BET":
                bets.append(s)
                has_bet = True
            else:
                leans.append(s)
        if not has_bet:
            passed_games.append({
                "event_id": g.event_id,
                "state": g.state,
                "status_detail": g.status_detail,
                "home_team": home_id,
                "away_team": away_id,
                "home_abbr": hp["abbr"],
                "away_abbr": ap["abbr"],
                "home_color": hp["color"],
                "away_color": ap["color"],
                "v10_prob_home": round(p10.win_prob_home, 4),
                "v10m_spread_home": round(p10m.fair_spread_home, 2),
                "dk_close_spread": dk_fields["dk_close_spread"],
                "predicted_total": (p10.totals or {}).get("predicted_total"),
                "dk_over_under": ou_fields["dk_over_under"],
                "combined_missing_par": round(comb_miss_par, 2),
                "decision_tier": (p10m.decision_tier or {}).get("tier"),
                "has_lean": any(s["event_id"] == g.event_id for s in leans),
                "skip_reasons": skips[:3] if skips else ["No positive-EV edge above vig threshold"],
            })

    bets.sort(key=lambda x: (-float(x.get("ev_pct", 0.0)), -float(x.get("edge_value", 0.0))))
    leans.sort(key=lambda x: (-float(x.get("ev_pct", 0.0)), -float(x.get("edge_value", 0.0))))

    sc_extras = stor.get_scorecard()
    pretip_sum = sc_extras.live_pretip_summary if sc_extras is not None else None
    ledger_summary = (pretip_sum or {}).get("betting_ledger") if isinstance(pretip_sum, dict) else None

    recent_graded_bets: List[Dict[str, Any]] = []
    for gr in (sc_extras.recent_pretip_grades if sc_extras is not None else []) or []:
        if not isinstance(gr, Mapping):
            continue
        pockets = gr.get("betting_pockets") or {}
        if isinstance(pockets, Mapping) and pockets:
            for pkey, pval in pockets.items():
                if not isinstance(pval, Mapping):
                    continue
                recent_graded_bets.append({
                    "event_id": gr.get("event_id"),
                    "game_date": gr.get("game_date"),
                    "home_team": gr.get("home_team"),
                    "away_team": gr.get("away_team"),
                    "home_score": gr.get("home_score"),
                    "away_score": gr.get("away_score"),
                    "pocket": pkey,
                    "pick": pval.get("pick"),
                    "edge": pval.get("edge_pts") if pval.get("edge_pts") is not None else pval.get("edge_pp"),
                    "result": pval.get("result"),
                    "profit_1u": pval.get("profit_1u"),
                    "clv_pts": pval.get("clv_pts"),
                })

    backtest_summary: Optional[Dict[str, Any]] = None
    bt_path = Path(stor.root) / "data" / "logs" / "betting_backtest_2021_2027.json"
    if bt_path.is_file():
        try:
            bt_raw = json.loads(bt_path.read_text(encoding="utf-8"))
            if isinstance(bt_raw, dict):
                backtest_summary = {
                    "generated_at": bt_raw.get("generated_at"),
                    "headline_pockets": bt_raw.get("headline_pockets") or [],
                    "year_by_year": bt_raw.get("year_by_year") or [],
                    "portfolios": {
                        k: {kk: vv for kk, vv in v.items() if kk != "monthly_curve"}
                        for k, v in (bt_raw.get("portfolios") or {}).items()
                        if isinstance(v, Mapping)
                    },
                }
        except Exception:
            backtest_summary = None

    auto_paper_ledger: Optional[Dict[str, Any]] = None
    ap_sum_path = Path(stor.root) / "data" / "logs" / "paper_trades_summary.json"
    ap_trades_path = Path(stor.root) / "data" / "logs" / "paper_trades_2027.jsonl"
    if ap_sum_path.is_file():
        try:
            ap_sum = json.loads(ap_sum_path.read_text(encoding="utf-8"))
            ap_rows: List[Dict[str, Any]] = []
            if ap_trades_path.is_file():
                for raw_l in ap_trades_path.read_text(encoding="utf-8").splitlines():
                    if raw_l.strip():
                        try:
                            obj = json.loads(raw_l)
                            if isinstance(obj, dict):
                                ap_rows.append(obj)
                        except json.JSONDecodeError:
                            continue
            auto_paper_ledger = {
                "summary": ap_sum,
                "trades": list(reversed(ap_rows[-60:])),
            }
        except Exception:
            auto_paper_ledger = None

    total_rec_units = round(sum(float(b.get("kelly_units", 0.0)) for b in bets), 2)
    avg_ev = round(sum(float(b.get("ev_pct", 0.0)) for b in bets) / len(bets), 2) if bets else 0.0

    return {
        "season": stor.season,
        "date": slate_dates[0] if slate_dates else today_et,
        "as_of_date": (sc_extras.as_of_date if sc_extras is not None else today_et),
        "apply_props_oracle": bool(apply_props_oracle),
        "bankroll": round(float(bankroll), 2),
        "kelly_fraction": round(float(kelly_fraction), 3),
        "slate_games_count": len(live_games),
        "bets_count": len(bets),
        "leans_count": len(leans),
        "passed_count": len(passed_games),
        "avg_bet_ev_pct": avg_ev,
        "total_recommended_units": total_rec_units,
        "total_recommended_dollars": round(float(bankroll) * total_rec_units / 100.0, 2),
        "bets": bets,
        "leans": leans,
        "passed_games": passed_games,
        "ledger_summary": ledger_summary,
        "recent_graded_bets": recent_graded_bets[:30],
        "backtest_summary": backtest_summary,
        "auto_paper_ledger": auto_paper_ledger,
        "guardrails": {
            "totals_open_min_edge_pts": 4.0,
            "ml_healthy_max_combined_par": 8.0,
            "ml_min_edge_pp": 6.0,
            "ats_max_combined_par": 10.0,
            "ats_min_edge_pts": 3.0,
            "max_units_per_bet": 2.0,
        },
    }
