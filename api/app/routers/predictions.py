"""Predictions router: POST /api/predictions and GET /api/predictions/slate."""

from __future__ import annotations

from typing import Any, Dict, Optional
from fastapi import APIRouter, Query

from api.app.schemas import SlateGameRow, SlateResponse
from api.shared.bet_card_service import _extract_moneylines, evaluate_matchup_bet_signals
from api.shared.contracts import ModeType, PredictionRequest, PredictionResponse
from api.shared.inference_service import get_inference_service
from api.shared.inference_v10_helpers import (
    extract_ou_lines_from_game,
    lookup_props_oracle,
    score_totals_payload,
)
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
from api.shared.storage import get_storage

router = APIRouter()

_FROZEN_V10_ALIASES = {None, "v10", "regseason_v10", "nba_regseason_v10"}
_FROZEN_V10_MKT_ALIASES = {"v10_market", "regseason_v10_market", "nba_regseason_v10_market"}
_FROZEN_V8_ALIASES = {"v8", "regseason_v8", "nba_regseason_v8"}
_FROZEN_V8_MKT_ALIASES = {"v8_market", "regseason_v8_market", "nba_regseason_v8_market"}
_FROZEN_V7_ALIASES = {"v7", "regseason_v7", "nba_regseason_v7"}
_FROZEN_V7_MKT_ALIASES = {"v7_market", "regseason_v7_market", "nba_regseason_v7_market"}
_FROZEN_V6_ALIASES = {"v6", "regseason_v6", "nba_regseason_v6"}
_FROZEN_V6_MKT_ALIASES = {"v6_market", "regseason_v6_market", "nba_regseason_v6_market"}


def _extract_starter_names(
    enr: Optional[Dict[str, Any]], frozen: Optional[Dict[str, Any]], team_id: str
) -> list[str]:
    """Return confirmed starter display names for `team_id` from enrichment or frozen pre-tip record."""
    for src in (enr, frozen):
        if not isinstance(src, dict):
            continue
        eff_t = (src.get("effective_injuries") or {}).get(team_id)
        raw_list = None
        if isinstance(eff_t, dict) and eff_t.get("confirmed_starters"):
            raw_list = eff_t["confirmed_starters"]
        elif isinstance(src.get("confirmed_starters"), dict) and src["confirmed_starters"].get(team_id):
            raw_list = src["confirmed_starters"][team_id]
        elif isinstance(src.get("starters"), dict) and src["starters"].get(team_id):
            raw_list = src["starters"][team_id]
        if isinstance(raw_list, list) and raw_list:
            names: list[str] = []
            for item in raw_list:
                if isinstance(item, str) and item.strip():
                    names.append(item.strip())
                elif isinstance(item, dict) and not item.get("did_not_play"):
                    nm = str(item.get("name") or item.get("displayName") or "").strip()
                    if nm:
                        names.append(nm)
            if names:
                return names[:5]
    return []


def _select_frozen_prediction(preds: Dict[str, Any], ver_clean: Optional[str]) -> Optional[Dict[str, Any]]:
    """Select the requested frozen prediction block (`v10` default -> `v8`/`v7`/`v6` fallback)."""
    if ver_clean in _FROZEN_V10_ALIASES:
        cand = preds.get("v10") or preds.get("v8") or preds.get("v7") or preds.get("v6")
        return cand if isinstance(cand, dict) else None
    if ver_clean in _FROZEN_V10_MKT_ALIASES:
        cand = preds.get("v10_market") or preds.get("v10") or preds.get("v8_market") or preds.get("v8") or preds.get("v7_market") or preds.get("v7")
        return cand if isinstance(cand, dict) else None
    if ver_clean in _FROZEN_V8_ALIASES:
        cand = preds.get("v8") or preds.get("v7") or preds.get("v6")
        return cand if isinstance(cand, dict) else None
    if ver_clean in _FROZEN_V8_MKT_ALIASES:
        cand = preds.get("v8_market") or preds.get("v8") or preds.get("v7_market") or preds.get("v7") or preds.get("v6_market") or preds.get("v6")
        return cand if isinstance(cand, dict) else None
    if ver_clean in _FROZEN_V7_ALIASES:
        cand = preds.get("v7") or preds.get("v6")
        return cand if isinstance(cand, dict) else None
    if ver_clean in _FROZEN_V7_MKT_ALIASES:
        cand = preds.get("v7_market") or preds.get("v7") or preds.get("v6_market") or preds.get("v6")
        return cand if isinstance(cand, dict) else None
    if ver_clean in _FROZEN_V6_ALIASES:
        cand = preds.get("v6")
        return cand if isinstance(cand, dict) else None
    if ver_clean in _FROZEN_V6_MKT_ALIASES:
        cand = preds.get("v6_market") or preds.get("v6")
        return cand if isinstance(cand, dict) else None
    return None


@router.post("/predictions", response_model=PredictionResponse)
async def create_prediction(request: PredictionRequest) -> PredictionResponse:
    """Predict NBA matchup win probability, fair spread, injury impact, and Kalshi steam."""
    return get_inference_service().predict_matchup(request)


@router.get("/predictions/slate", response_model=SlateResponse)
async def get_todays_slate(
    mode: ModeType = Query(default="regseason", description="Scoring mode: regseason or playoffs"),
    model_version: Optional[str] = Query(default=None, description="Optional explicit model version (e.g. v10, v10_market, v8, v8_market, v7, v6, v2)"),
) -> SlateResponse:
    """Return today's NBA slate with dynamic rest/B2B, game-specific injuries, DK lines, O/U Totals & Props Oracle."""
    storage = get_storage()
    inference = get_inference_service()
    poller = get_live_poller()

    live_games = poller.get_live_games()
    profiles = storage.get_team_profiles()
    enrichment_snap = storage.get_slate_enrichment_snapshot()
    props_snap = storage.get_player_props_snapshot()
    today_et = current_nba_date_et()
    pretip_by_date: Dict[str, Dict[str, Any]] = {}
    ver_clean = str(model_version).strip().lower() if model_version else None

    slate_rows: list[SlateGameRow] = []
    slate_dates: list[str] = []

    for g in live_games:
        home_id = str(g.home["team_id"])
        away_id = str(g.away["team_id"])
        hp = profiles[home_id]
        ap = profiles[away_id]

        g_date = nba_game_date_et(g.start_time, fallback=today_et)
        slate_dates.append(g_date)
        enr = find_enrichment_for_game(enrichment_snap, g.event_id, home_id, away_id, game_date=g_date)
        if g_date not in pretip_by_date:
            pretip_by_date[g_date] = storage.get_pretip_slate(g_date)
        frozen = find_pretip_record_for_game(pretip_by_date[g_date], g.event_id, home_id, away_id)

        is_started = g.state in ("in", "post")
        if is_started and frozen and frozen.get("home_rest_days") is not None and frozen.get("away_rest_days") is not None:
            h_rest = int(frozen["home_rest_days"])
            a_rest = int(frozen["away_rest_days"])
            h_b2b = bool(frozen.get("home_b2b", h_rest == 0))
            a_b2b = bool(frozen.get("away_b2b", a_rest == 0))
        else:
            h_rest, h_b2b = compute_dynamic_rest_days(hp, g_date)
            a_rest, a_b2b = compute_dynamic_rest_days(ap, g_date)

        ctx_src = frozen if (is_started and frozen) else (enr or frozen or {})
        is_nat_tv = bool(ctx_src.get("is_national_tv", False))
        officials = list((enr or {}).get("officials") or (frozen or {}).get("officials") or [])
        dk_src = frozen if (is_started and frozen and (frozen.get("draftkings") or {}).get("available")) else (enr or frozen)
        dk_fields = extract_dk_fields(dk_src, prefer_pretip=True)
        ou_fields = extract_ou_lines_from_game(dk_src, prefer_pretip=True)
        props_info, props_refs = lookup_props_oracle(props_snap, home_id, away_id)
        if not officials and props_refs:
            officials = props_refs
        h_extra_out, h_active_ov = extract_game_injury_overrides(home_id, hp, enr)
        a_extra_out, a_active_ov = extract_game_injury_overrides(away_id, ap, enr)

        pretip_locked = bool(frozen and frozen.get("pretip_locked"))
        neutral = bool(ctx_src.get("neutral_site", False))
        starters_home = _extract_starter_names(enr, frozen, home_id)
        starters_away = _extract_starter_names(enr, frozen, away_id)

        served_frozen = False
        if is_started and frozen and mode == "regseason" and isinstance(frozen.get("predictions"), dict):
            preds = frozen["predictions"]
            chosen = _select_frozen_prediction(preds, ver_clean)
            if isinstance(chosen, dict) and chosen.get("win_prob_home") is not None:
                locked_steam = build_locked_steam_signal(frozen.get("kalshi"))
                eff_inj = frozen.get("effective_injuries") or {}
                h_inj_cnt = len(eff_inj.get(home_id) or []) if isinstance(eff_inj.get(home_id), list) else 0
                a_inj_cnt = len(eff_inj.get(away_id) or []) if isinstance(eff_inj.get(away_id), list) else 0
                base_block = preds.get("v8") or preds.get("v7") or preds.get("v6") or {}
                sig_val = chosen.get("sigma_margin") if chosen.get("sigma_margin") is not None else base_block.get("sigma_margin")
                fh_f = preds.get("first_half") if isinstance(preds.get("first_half"), dict) else {}
                fq_f = preds.get("first_quarter") if isinstance(preds.get("first_quarter"), dict) else {}
                tot_f = preds.get("totals") if isinstance(preds.get("totals"), dict) else score_totals_payload(
                    storage=storage, home_prof=hp, away_prof=ap, h_rest=float(h_rest), a_rest=float(a_rest),
                    h_3in4=1.0 if bool(hp.get("is_3in4")) else 0.0, a_3in4=1.0 if bool(ap.get("is_3in4")) else 0.0,
                    is_national_tv=is_nat_tv, neutral=neutral,
                    market_ou=ou_fields["dk_over_under"], open_ou=ou_fields["open_over_under"], officials=officials,
                ) or {}
                slate_rows.append(
                    SlateGameRow(
                        event_id=g.event_id,
                        state=g.state,
                        status_detail=g.status_detail,
                        start_time=g.start_time,
                        home_team=home_id,
                        away_team=away_id,
                        home_abbr=hp["abbr"],
                        away_abbr=ap["abbr"],
                        home_name=hp["name"],
                        away_name=ap["name"],
                        home_color=hp["color"],
                        away_color=ap["color"],
                        win_prob_home=float(chosen["win_prob_home"]),
                        win_prob_away=float(chosen["win_prob_away"]),
                        fair_spread_home=round(float(chosen["fair_spread_home"]), 2),
                        sigma_margin=round(float(sig_val), 3) if sig_val is not None else None,
                        injury_adj_pts=round(float(base_block.get("injury_adj_pts", 0.0)), 2),
                        home_b2b=h_b2b,
                        away_b2b=a_b2b,
                        home_rest_days=h_rest,
                        away_rest_days=a_rest,
                        is_national_tv=is_nat_tv,
                        dk_open_spread=dk_fields["dk_open_spread"],
                        dk_close_spread=dk_fields["dk_close_spread"],
                        dk_implied_home_prob=dk_fields["dk_implied_home_prob"],
                        pretip_locked=True,
                        officials=officials,
                        confirmed_starters_home=starters_home,
                        confirmed_starters_away=starters_away,
                        home_injury_count=h_inj_cnt,
                        away_injury_count=a_inj_cnt,
                        steam=locked_steam,
                        decision_tier=preds.get("decision_tier"),
                        model_version=str(chosen.get("model_version") or "nba_regseason_v10:frozen"),
                        first_half_prob_home=fh_f.get("win_prob_home"),
                        first_half_margin_home=fh_f.get("fair_margin_home"),
                        first_half_tier=fh_f.get("tier"),
                        first_quarter_prob_home=fq_f.get("win_prob_home"),
                        first_quarter_margin_home=fq_f.get("fair_margin_home"),
                        predicted_total=tot_f.get("predicted_total"),
                        dk_over_under=ou_fields["dk_over_under"],
                        ou_pick=tot_f.get("ou_pick"),
                        ou_edge_pts=tot_f.get("edge_vs_market"),
                        props_soft_scratch_count=len(props_info.get("soft_scratches") or []),
                        props_restriction_count=len(props_info.get("minutes_restrictions") or []),
                        props_par_adj_pts=props_info["props_par_adjustment_pts"] if props_info.get("available") else None,
                    )
                )
                served_frozen = True

        if served_frozen:
            continue

        req = PredictionRequest(
            home_team=home_id,
            away_team=away_id,
            mode=mode,
            model_version=model_version,
            neutral=neutral,
            home_rest_days=h_rest,
            away_rest_days=a_rest,
            home_b2b=h_b2b,
            away_b2b=a_b2b,
            home_out_players=h_extra_out,
            away_out_players=a_extra_out,
            is_national_tv=is_nat_tv,
            market_ou=ou_fields["dk_over_under"],
            open_ou=ou_fields["open_over_under"],
            officials=officials,
            apply_props_oracle=(not is_started),
        )

        if is_started:
            locked_steam = (
                build_locked_steam_signal(frozen.get("kalshi"))
                if frozen
                else storage.get_kalshi_game_steam(home_id, away_id, game_date=g_date, prefer_pretip=True)
            )
            locked_mkt_prob = (
                locked_steam.market_home_prob
                if (locked_steam is not None and locked_steam.market_home_prob is not None)
                else dk_fields["dk_implied_home_prob"]
            )
            pred = inference.predict_matchup(
                req,
                home_active_players=h_active_ov,
                away_active_players=a_active_ov,
                market_prob_override=locked_mkt_prob,
                steam_override=locked_steam,
                disable_market=(locked_mkt_prob is None),
                game_date=g_date,
            )
        else:
            pred = inference.predict_matchup(
                req,
                home_active_players=h_active_ov,
                away_active_players=a_active_ov,
                game_date=g_date,
            )

        dk_h_ml, dk_a_ml, dk_vig = _extract_moneylines(dk_src)
        comb_miss_par = (
            sum(float(p.par_pts) for p in pred.home_injuries if p.injury_status in ("Out", "Doubtful"))
            + sum(float(p.par_pts) for p in pred.away_injuries if p.injury_status in ("Out", "Doubtful"))
        )
        slate_sigs, _ = evaluate_matchup_bet_signals(
            event_id=g.event_id, state=g.state, status_detail=g.status_detail, start_time=g.start_time,
            home_id=home_id, away_id=away_id, home_abbr=hp["abbr"], away_abbr=ap["abbr"],
            home_color=hp["color"], away_color=ap["color"],
            v10_prob_home=pred.win_prob_home, v10_spread_home=pred.fair_spread_home,
            v10m_prob_home=pred.win_prob_home, v10m_spread_home=pred.fair_spread_home,
            sigma_margin=pred.sigma_margin, combined_missing_par=comb_miss_par,
            dk_open_spread=dk_fields["dk_open_spread"], dk_close_spread=dk_fields["dk_close_spread"],
            dk_home_ml=dk_h_ml, dk_away_ml=dk_a_ml, dk_vig_pct=dk_vig,
            kalshi_prob_home=(pred.steam.market_home_prob if pred.steam else None),
            totals=pred.totals, props_oracle=pred.props_oracle, decision_tier=pred.decision_tier,
            live_regression=g.live.regression_alert if g.live else None,
            live_second_half=g.second_half,
        )
        top_bet = next((s for s in sorted(slate_sigs, key=lambda x: -float(x.get("ev_pct", 0.0))) if s["action"] == "BET"), None)

        slate_rows.append(
            SlateGameRow(
                event_id=g.event_id,
                state=g.state,
                status_detail=g.status_detail,
                start_time=g.start_time,
                home_team=home_id,
                away_team=away_id,
                home_abbr=hp["abbr"],
                away_abbr=ap["abbr"],
                home_name=hp["name"],
                away_name=ap["name"],
                home_color=hp["color"],
                away_color=ap["color"],
                win_prob_home=pred.win_prob_home,
                win_prob_away=pred.win_prob_away,
                fair_spread_home=round(pred.fair_spread_home, 2),
                sigma_margin=round(pred.sigma_margin, 3),
                injury_adj_pts=round(pred.injury_adj_pts, 2),
                home_b2b=h_b2b,
                away_b2b=a_b2b,
                home_rest_days=h_rest,
                away_rest_days=a_rest,
                is_national_tv=is_nat_tv,
                dk_open_spread=dk_fields["dk_open_spread"],
                dk_close_spread=dk_fields["dk_close_spread"],
                dk_implied_home_prob=dk_fields["dk_implied_home_prob"],
                pretip_locked=pretip_locked,
                officials=officials,
                confirmed_starters_home=starters_home,
                confirmed_starters_away=starters_away,
                home_injury_count=len(pred.home_injuries),
                away_injury_count=len(pred.away_injuries),
                steam=pred.steam,
                decision_tier=pred.decision_tier,
                model_version=pred.model_version,
                first_half_prob_home=pred.first_half.get("win_prob_home") if isinstance(pred.first_half, dict) else None,
                first_half_margin_home=pred.first_half.get("fair_margin_home") if isinstance(pred.first_half, dict) else None,
                first_half_tier=pred.first_half.get("tier") if isinstance(pred.first_half, dict) else None,
                first_quarter_prob_home=pred.first_quarter.get("win_prob_home") if isinstance(pred.first_quarter, dict) else None,
                first_quarter_margin_home=pred.first_quarter.get("fair_margin_home") if isinstance(pred.first_quarter, dict) else None,
                predicted_total=pred.totals.get("predicted_total") if isinstance(pred.totals, dict) else None,
                dk_over_under=ou_fields["dk_over_under"],
                ou_pick=pred.totals.get("ou_pick") if isinstance(pred.totals, dict) else None,
                ou_edge_pts=pred.totals.get("edge_vs_market") if isinstance(pred.totals, dict) else None,
                props_soft_scratch_count=len((pred.props_oracle or {}).get("soft_scratches") or []),
                props_restriction_count=len((pred.props_oracle or {}).get("minutes_restrictions") or []),
                props_par_adj_pts=(
                    pred.props_oracle["props_par_adjustment_pts"]
                    if isinstance(pred.props_oracle, dict) and pred.props_oracle.get("available")
                    else None
                ),
                bet_action=top_bet["action"] if top_bet else None,
                bet_market=top_bet["market"] if top_bet else None,
                bet_pick_label=top_bet["pick_label"] if top_bet else None,
                bet_ev_pct=top_bet["ev_pct"] if top_bet else None,
            )
        )

    return SlateResponse(
        season=storage.season,
        date=slate_dates[0] if slate_dates else today_et,
        count=len(slate_rows),
        games=slate_rows,
    )
