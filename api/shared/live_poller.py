"""20s-TTL cached ESPN NBA live scoreboard/summary poller & 48-minute win-prob engine.

Delegates live win-probability evaluation to ml.live_48m when available and
provides an exact antisymmetric 48-minute NBA Brownian + 3PT shooting regression
+ repeatable process edge + 6-foul trouble evaluator as built-in pure-stdlib
fallback. Gracefully degrades offline without failing HTTP requests.
"""

from __future__ import annotations

import importlib
import logging
import math
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx

from api.app.config import get_settings
from api.shared.contracts import (
    LiveCalculateRequest,
    LiveGameRow,
    LiveProbOutput,
    PredictionRequest,
    SecondHalfRequest,
)
from api.shared.inference_service import InferenceService, get_inference_service
from api.shared.inference_v8_helpers import evaluate_live_regression_alert
from api.shared.storage import LocalStorageService, get_storage

logger = logging.getLogger(__name__)

ESPN_NBA_SCOREBOARD_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
)
ESPN_NBA_SUMMARY_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
)

_REGULATION_SECONDS = 2880.0  # 4 quarters * 12 minutes
_QUARTER_SECONDS = 720.0
_OT_SECONDS = 300.0
_SQRT_2 = math.sqrt(2.0)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / _SQRT_2))


def _try_ml_live():
    try:
        return importlib.import_module("ml.live_48m")
    except Exception:
        return None


def _attach_regression_alert(
    out: LiveProbOutput,
    req: LiveCalculateRequest,
    *,
    home_abbr: Optional[str] = None,
    away_abbr: Optional[str] = None,
) -> LiveProbOutput:
    alert = evaluate_live_regression_alert(
        req, out.win_prob_home, out.brownian_win_prob,
        home_abbr=home_abbr, away_abbr=away_abbr,
    )
    return out.model_copy(update={"regression_alert": alert})


def calculate_live_win_prob(
    req: LiveCalculateRequest,
    *,
    home_abbr: Optional[str] = None,
    away_abbr: Optional[str] = None,
) -> LiveProbOutput:
    """Evaluate exact antisymmetric 48-minute NBA live win probability + Q1-Q3 regression alert."""
    ml_mod = _try_ml_live()
    ml_fn = getattr(ml_mod, "calculate_live_win_prob", None) if ml_mod else None
    if callable(ml_fn):
        try:
            res = ml_fn(req)
            if isinstance(res, LiveProbOutput):
                return _attach_regression_alert(res, req, home_abbr=home_abbr, away_abbr=away_abbr)
        except Exception as exc:
            logger.debug("ml.live_48m delegation fallback: %s", exc)

    if req.period <= 4:
        secs_in_period = max(0.0, min(_QUARTER_SECONDS, float(req.seconds_left_in_period)))
        seconds_remaining = float(4 - req.period) * _QUARTER_SECONDS + secs_in_period
    else:
        secs_in_period = max(0.0, min(_OT_SECONDS, float(req.seconds_left_in_period)))
        seconds_remaining = secs_in_period

    tau = seconds_remaining / _REGULATION_SECONDS
    pace_factor = math.sqrt(max(140.0, float(req.pace_sum)) / 198.0)
    sigma_full = 12.2 * pace_factor

    # Exact end-of-game lock when clock hits 0.0 and score is not tied
    if seconds_remaining <= 0.0 and req.score_diff_home != 0.0:
        home_won = req.score_diff_home > 0.0
        p_home = 1.0 if home_won else 0.0
        return _attach_regression_alert(
            LiveProbOutput(
                win_prob_home=p_home,
                win_prob_away=1.0 - p_home,
                brownian_win_prob=p_home,
                expected_final_margin=float(req.score_diff_home),
                sigma_remaining=0.0,
                tau=0.0,
                seconds_remaining=0.0,
                shooting_regression_pts=0.0,
                repeatable_edge_pts=0.0,
                foul_trouble_pts=0.0,
                live_signal="Final — Home Win" if home_won else "Final — Away Win",
                model_tag="live_48m_brownian_v1",
            ),
            req,
            home_abbr=home_abbr,
            away_abbr=away_abbr,
        )

    # Effective remaining fraction: if tied at 0.0s, model upcoming 5-min OT period
    tau_eff = (_OT_SECONDS / _REGULATION_SECONDS) if seconds_remaining <= 0.0 else max(tau, 1e-6)
    sqrt_tau = math.sqrt(tau_eff)
    sigma_remaining = sigma_full * sqrt_tau

    # Pure Brownian motion prior baseline
    brownian_mean = float(req.score_diff_home) + float(req.pregame_spread_home) * tau_eff
    brownian_win_prob = _norm_cdf(brownian_mean / sigma_remaining)

    # 1) 3-Point shooting mean-reversion adjustment (exact antisymmetric)
    home_3p_excess = (
        3.0 * float(req.live_3pa_home) * (float(req.live_3p_pct_home) - float(req.pre_3p_pct_home))
        if req.live_3p_pct_home is not None and req.live_3pa_home > 0
        else 0.0
    )
    away_3p_excess = (
        3.0 * float(req.live_3pa_away) * (float(req.live_3p_pct_away) - float(req.pre_3p_pct_away))
        if req.live_3p_pct_away is not None and req.live_3pa_away > 0
        else 0.0
    )
    shooting_regression_pts = -0.22 * (home_3p_excess - away_3p_excess) * sqrt_tau

    # 2) Repeatable physical/process edge: ORB (+), TOV (-), FTA (+), and quarter bonus
    raw_rep = (
        0.28 * float(req.live_orb_diff)
        - 0.30 * float(req.live_tov_diff)
        + 0.14 * float(req.live_fta_diff)
    )
    clamped_rep = max(-6.0, min(6.0, raw_rep)) * tau_eff
    bonus_diff = (1.0 if req.home_in_bonus else 0.0) - (1.0 if req.away_in_bonus else 0.0)
    bonus_pts = 0.85 * bonus_diff * min(1.0, secs_in_period / 360.0)
    repeatable_edge_pts = clamped_rep + bonus_pts

    # 3) NBA 6-foul trouble PAR swing (exact antisymmetric)
    foul_trouble_pts = (
        -0.35 * (float(req.home_foul_trouble_par) - float(req.away_foul_trouble_par)) * sqrt_tau
    )

    expected_final_margin = (
        float(req.score_diff_home)
        + float(req.pregame_spread_home) * tau_eff
        + shooting_regression_pts
        + repeatable_edge_pts
        + foul_trouble_pts
    )

    win_prob_home = _norm_cdf(expected_final_margin / sigma_remaining)
    win_prob_away = 1.0 - win_prob_home

    # Concise diagnostic signal tag
    if seconds_remaining >= _REGULATION_SECONDS and req.score_diff_home == 0.0:
        live_signal = "Pre-Tip"
    elif seconds_remaining <= 0.0 and req.score_diff_home == 0.0:
        live_signal = "Overtime Pending"
    elif abs(shooting_regression_pts) >= 1.25:
        live_signal = (
            "3PT Regression Risk (Home)" if shooting_regression_pts < 0 else "3PT Regression Boost (Home)"
        )
    elif abs(foul_trouble_pts) >= 0.8:
        live_signal = "Foul Trouble Swing"
    elif abs(repeatable_edge_pts) >= 1.0:
        live_signal = "Repeatable Process Edge"
    else:
        live_signal = "On-Prior"

    return _attach_regression_alert(
        LiveProbOutput(
            win_prob_home=win_prob_home,
            win_prob_away=win_prob_away,
            brownian_win_prob=brownian_win_prob,
            expected_final_margin=expected_final_margin,
            sigma_remaining=sigma_remaining,
            tau=tau,
            seconds_remaining=seconds_remaining,
            shooting_regression_pts=shooting_regression_pts,
            repeatable_edge_pts=repeatable_edge_pts,
            foul_trouble_pts=foul_trouble_pts,
            live_signal=live_signal,
            model_tag="live_48m_brownian_v1",
        ),
        req,
        home_abbr=home_abbr,
        away_abbr=away_abbr,
    )


def _parse_clock_seconds(display_clock: str, period: int, state: str) -> float:
    """Parse ESPN display clock ('5:42', '42.3', '0.0') into seconds remaining in period."""
    if state == "pre":
        return _QUARTER_SECONDS
    if state == "post":
        return 0.0
    txt = str(display_clock or "").strip()
    if not txt:
        return _QUARTER_SECONDS if period <= 4 else _OT_SECONDS
    try:
        if ":" in txt:
            mins, secs = txt.split(":", 1)
            return max(0.0, float(mins) * 60.0 + float(secs))
        return max(0.0, float(txt))
    except ValueError:
        return _QUARTER_SECONDS if period <= 4 else _OT_SECONDS


def _parse_made_att(val: Any) -> Tuple[int, int]:
    """Parse ESPN 'made-attempted' strings like '11-29'."""
    if val is None:
        return 0, 0
    txt = str(val).strip()
    if "-" in txt:
        parts = txt.split("-", 1)
        try:
            return int(float(parts[0])), int(float(parts[1]))
        except ValueError:
            return 0, 0
    return 0, 0


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _foul_trouble_threshold(period: int) -> int:
    """Standard NBA 6-foul trouble thresholds by quarter."""
    if period <= 1:
        return 2
    if period == 2:
        return 3
    if period == 3:
        return 4
    return 5


class LivePollerService:
    """20s-TTL cached ESPN NBA live scoreboard and game summary poller."""

    def __init__(
        self,
        storage: Optional[LocalStorageService] = None,
        inference: Optional[InferenceService] = None,
    ) -> None:
        self.storage = storage or get_storage()
        self.inference = inference or get_inference_service()
        self._lock = threading.RLock()
        self._scoreboard_ts: float = 0.0
        self._scoreboard_raw: Optional[Dict[str, Any]] = None
        self._summary_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

    def _fetch_json(self, url: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        settings = get_settings()
        if settings.live_offline_mode:
            return None
        try:
            with httpx.Client(timeout=settings.espn_timeout_seconds) as client:
                resp = client.get(url, params=params, headers={"User-Agent": "HoopsLab/1.0"})
                resp.raise_for_status()
                data = resp.json()
                return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning("ESPN fetch failed (%s): %s", url, exc)
            return None

    def get_raw_scoreboard(self, force_refresh: bool = False) -> Optional[Dict[str, Any]]:
        """Fetch and cache raw ESPN NBA scoreboard JSON for live_poll_ttl_seconds."""
        ttl = get_settings().live_poll_ttl_seconds
        now = time.monotonic()
        with self._lock:
            if not force_refresh and self._scoreboard_raw is not None and (now - self._scoreboard_ts) < ttl:
                return self._scoreboard_raw

        fresh = self._fetch_json(ESPN_NBA_SCOREBOARD_URL)
        with self._lock:
            if fresh is not None:
                self._scoreboard_raw = fresh
                self._scoreboard_ts = time.monotonic()
                return fresh
            return self._scoreboard_raw

    def get_raw_summary(self, event_id: str, force_refresh: bool = False) -> Optional[Dict[str, Any]]:
        """Fetch and cache raw ESPN NBA game summary JSON for live_poll_ttl_seconds."""
        ttl = get_settings().live_poll_ttl_seconds
        now = time.monotonic()
        with self._lock:
            cached = self._summary_cache.get(event_id)
            if not force_refresh and cached is not None and (now - cached[0]) < ttl:
                return cached[1]

        fresh = self._fetch_json(ESPN_NBA_SUMMARY_URL, params={"event": event_id})
        with self._lock:
            if fresh is not None:
                self._summary_cache[event_id] = (time.monotonic(), fresh)
                return fresh
            return cached[1] if cached is not None else None

    def _parse_competitor_stats(self, comp: Dict[str, Any]) -> Dict[str, float]:
        stats_map: Dict[str, str] = {}
        for st in comp.get("statistics", []) or []:
            if isinstance(st, dict) and st.get("name"):
                stats_map[str(st["name"]).lower()] = str(st.get("displayValue", ""))

        fg3m, fg3a = _parse_made_att(
            stats_map.get("threepointfieldgoalsmade-threepointfieldgoalsattempted")
            or stats_map.get("3pt")
        )
        fg3_pct = (fg3m / fg3a) if fg3a > 0 else None
        if fg3_pct is None and "threepointfieldgoalpct" in stats_map:
            pct_v = _safe_float(stats_map["threepointfieldgoalpct"], -1.0)
            if pct_v >= 0.0:
                fg3_pct = pct_v / 100.0 if pct_v > 1.0 else pct_v

        _, fga = _parse_made_att(
            stats_map.get("fieldgoalsmade-fieldgoalsattempted") or stats_map.get("fg")
        )
        _, fta = _parse_made_att(
            stats_map.get("freethrowsmade-freethrowsattempted") or stats_map.get("ft")
        )
        ftm, _ = _parse_made_att(
            stats_map.get("freethrowsmade-freethrowsattempted") or stats_map.get("ft")
        )
        return {
            "fg3m": float(fg3m),
            "fg3a": float(fg3a),
            "fg3_pct": fg3_pct if fg3_pct is not None else -1.0,
            "fga": float(fga),
            "orb": _safe_float(stats_map.get("offensiverebounds"), 0.0),
            "tov": _safe_float(stats_map.get("turnovers"), 0.0),
            "ftm": float(ftm),
            "fta": float(fta),
        }

    def _build_live_game_row(
        self,
        event: Dict[str, Any],
        extra_foul_par: Optional[Tuple[float, float]] = None,
    ) -> Optional[LiveGameRow]:
        comps = event.get("competitions") or []
        if not comps or not isinstance(comps[0], dict):
            return None
        comp0 = comps[0]
        competitors = comp0.get("competitors") or []
        home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home_c or not away_c:
            return None

        h_team_obj = home_c.get("team") or {}
        a_team_obj = away_c.get("team") or {}
        home_id = self.storage.resolve_team_id(
            h_team_obj.get("abbreviation") or h_team_obj.get("id") or h_team_obj.get("displayName")
        )
        away_id = self.storage.resolve_team_id(
            a_team_obj.get("abbreviation") or a_team_obj.get("id") or a_team_obj.get("displayName")
        )
        if not home_id or not away_id or home_id == away_id:
            return None

        profiles = self.storage.get_team_profiles()
        h_prof = profiles[home_id]
        a_prof = profiles[away_id]

        status_obj = comp0.get("status") or event.get("status") or {}
        status_type = status_obj.get("type") or {}
        raw_state = str(status_type.get("state") or "pre").lower()
        state = raw_state if raw_state in {"pre", "in", "post"} else "pre"
        status_detail = str(
            status_type.get("shortDetail") or status_type.get("detail") or status_type.get("description") or "Scheduled"
        )
        period = max(1, int(status_obj.get("period") or 1))
        display_clock = str(status_obj.get("displayClock") or ("12:00" if state == "pre" else "0:00"))
        secs_left = _parse_clock_seconds(display_clock, period, state)

        home_score = int(_safe_float(home_c.get("score"), 0.0))
        away_score = int(_safe_float(away_c.get("score"), 0.0))

        # Detect playoffs vs regular season from ESPN season type
        season_type = (event.get("season") or {}).get("type")
        mode = "playoffs" if str(season_type) == "3" else "regseason"

        pred = self.inference.predict_matchup(
            PredictionRequest(home_team=home_id, away_team=away_id, mode=mode, neutral=False)
        )

        h_stats = self._parse_competitor_stats(home_c)
        a_stats = self._parse_competitor_stats(away_c)

        home_foul_par, away_foul_par = extra_foul_par or (0.0, 0.0)
        live_req = LiveCalculateRequest(
            pregame_spread_home=pred.fair_spread_home,
            score_diff_home=float(home_score - away_score),
            period=period if state != "pre" else 1,
            seconds_left_in_period=secs_left if state != "post" else 0.0,
            pace_sum=float(h_prof["pace"]) + float(a_prof["pace"]),
            live_3p_pct_home=h_stats["fg3_pct"] if h_stats["fg3_pct"] >= 0.0 else None,
            live_3pa_home=int(h_stats["fg3a"]),
            pre_3p_pct_home=float(h_prof.get("pre_3p_pct", 0.365)),
            live_3p_pct_away=a_stats["fg3_pct"] if a_stats["fg3_pct"] >= 0.0 else None,
            live_3pa_away=int(a_stats["fg3a"]),
            pre_3p_pct_away=float(a_prof.get("pre_3p_pct", 0.365)),
            live_orb_diff=h_stats["orb"] - a_stats["orb"],
            live_tov_diff=h_stats["tov"] - a_stats["tov"],
            live_fta_diff=h_stats["fta"] - a_stats["fta"],
            live_fga_home=int(h_stats.get("fga", 0.0)),
            live_fga_away=int(a_stats.get("fga", 0.0)),
            home_foul_trouble_par=home_foul_par,
            away_foul_trouble_par=away_foul_par,
            home_abbr=str(h_prof["abbr"]),
            away_abbr=str(a_prof["abbr"]),
        )
        live_out = calculate_live_win_prob(
            live_req, home_abbr=str(h_prof["abbr"]), away_abbr=str(a_prof["abbr"])
        )

        second_half_payload: Optional[Dict[str, Any]] = None
        if period >= 2 and state in ("in", "post"):
            try:
                h_ls = home_c.get("linescores") or []
                a_ls = away_c.get("linescores") or []
                if len(h_ls) >= 2 and len(a_ls) >= 2:
                    h_1h = _safe_float(h_ls[0].get("value") if isinstance(h_ls[0], dict) else h_ls[0]) + _safe_float(h_ls[1].get("value") if isinstance(h_ls[1], dict) else h_ls[1])
                    a_1h = _safe_float(a_ls[0].get("value") if isinstance(a_ls[0], dict) else a_ls[0]) + _safe_float(a_ls[1].get("value") if isinstance(a_ls[1], dict) else a_ls[1])
                    m1h = h_1h - a_1h
                else:
                    m1h = float(home_score - away_score)
                h_3l = h_stats["fg3m"] - h_stats["fg3a"] * float(h_prof.get("pit_fg3_pct", h_prof.get("pre_3p_pct", 0.365)))
                a_3l = a_stats["fg3m"] - a_stats["fg3a"] * float(a_prof.get("pit_fg3_pct", a_prof.get("pre_3p_pct", 0.365)))
                ht_ft_luck = (h_stats.get("ftm", 0.0) - 0.78 * h_stats["fta"]) - (a_stats.get("ftm", 0.0) - 0.78 * a_stats["fta"])
                sh_res = self.inference.predict_second_half(
                    SecondHalfRequest(
                        home_team=home_id, away_team=away_id, margin_1h=m1h, neutral=False,
                        ht_3p_luck_diff=h_3l - a_3l,
                        ht_orb_diff=h_stats["orb"] - a_stats["orb"],
                        ht_ft_luck_diff=ht_ft_luck,
                        ht_foul_trouble_diff=home_foul_par - away_foul_par,
                    )
                )
                second_half_payload = sh_res.model_dump()
            except Exception as exc:
                logger.debug("Skipping 2H live enrichment for %s vs %s: %s", home_id, away_id, exc)

        def _record_str(c: Dict[str, Any], prof: Dict[str, Any]) -> str:
            recs = c.get("records") or []
            if recs and isinstance(recs[0], dict) and recs[0].get("summary"):
                return str(recs[0]["summary"])
            return f"{prof['wins']}-{prof['losses']}"

        return LiveGameRow(
            event_id=str(event.get("id") or f"{away_id}_{home_id}"),
            state=state,  # type: ignore[arg-type]
            status_detail=status_detail,
            period=period,
            display_clock=display_clock,
            start_time=event.get("date"),
            home={
                "team_id": home_id,
                "name": h_prof["name"],
                "short": h_prof["short"],
                "abbr": h_prof["abbr"],
                "color": h_prof["color"],
                "score": home_score,
                "record": _record_str(home_c, h_prof),
                "fg3m": int(h_stats["fg3m"]),
                "fg3a": int(h_stats["fg3a"]),
                "fg3_pct": round(h_stats["fg3_pct"], 4) if h_stats["fg3_pct"] >= 0.0 else None,
                "orb": int(h_stats["orb"]),
                "tov": int(h_stats["tov"]),
                "fta": int(h_stats["fta"]),
                "foul_trouble_par": round(home_foul_par, 2),
            },
            away={
                "team_id": away_id,
                "name": a_prof["name"],
                "short": a_prof["short"],
                "abbr": a_prof["abbr"],
                "color": a_prof["color"],
                "score": away_score,
                "record": _record_str(away_c, a_prof),
                "fg3m": int(a_stats["fg3m"]),
                "fg3a": int(a_stats["fg3a"]),
                "fg3_pct": round(a_stats["fg3_pct"], 4) if a_stats["fg3_pct"] >= 0.0 else None,
                "orb": int(a_stats["orb"]),
                "tov": int(a_stats["tov"]),
                "fta": int(a_stats["fta"]),
                "foul_trouble_par": round(away_foul_par, 2),
            },
            pregame_spread_home=round(pred.fair_spread_home, 2),
            pregame_prob_home=pred.win_prob_home,
            live=live_out,
            steam=pred.steam,
            second_half=second_half_payload,
        )

    def _fallback_kalshi_slate_games(self) -> List[LiveGameRow]:
        """Fallback pre-game LiveGameRow list built from local Kalshi snapshot if ESPN offline."""
        kalshi_games = self.storage.get_kalshi_games_snapshot()
        if not kalshi_games:
            return []
        profiles = self.storage.get_team_profiles()
        rows: List[LiveGameRow] = []
        seen = set()
        for g in kalshi_games:
            h = self.storage.resolve_team_id(g.get("home_team") or g.get("home") or g.get("home_abbr"))
            a = self.storage.resolve_team_id(g.get("away_team") or g.get("away") or g.get("away_abbr"))
            if not h or not a or h == a or (h, a) in seen:
                continue
            seen.add((h, a))
            pred = self.inference.predict_matchup(
                PredictionRequest(home_team=h, away_team=a, mode="regseason", neutral=False)
            )
            hp, ap = profiles[h], profiles[a]
            live_out = calculate_live_win_prob(
                LiveCalculateRequest(
                    pregame_spread_home=pred.fair_spread_home,
                    score_diff_home=0.0,
                    period=1,
                    seconds_left_in_period=_QUARTER_SECONDS,
                    pace_sum=float(hp["pace"]) + float(ap["pace"]),
                    home_abbr=str(hp["abbr"]),
                    away_abbr=str(ap["abbr"]),
                ),
                home_abbr=str(hp["abbr"]),
                away_abbr=str(ap["abbr"]),
            )
            rows.append(
                LiveGameRow(
                    event_id=str(g.get("event_id") or g.get("ticker") or f"{a}_at_{h}"),
                    state="pre",
                    status_detail=str(g.get("status_detail") or "Scheduled"),
                    period=1,
                    display_clock="12:00",
                    start_time=g.get("start_time") or g.get("close_time"),
                    home={
                        "team_id": h,
                        "name": hp["name"],
                        "short": hp["short"],
                        "abbr": hp["abbr"],
                        "color": hp["color"],
                        "score": 0,
                        "record": f"{hp['wins']}-{hp['losses']}",
                    },
                    away={
                        "team_id": a,
                        "name": ap["name"],
                        "short": ap["short"],
                        "abbr": ap["abbr"],
                        "color": ap["color"],
                        "score": 0,
                        "record": f"{ap['wins']}-{ap['losses']}",
                    },
                    pregame_spread_home=round(pred.fair_spread_home, 2),
                    pregame_prob_home=pred.win_prob_home,
                    live=live_out,
                    steam=pred.steam,
                )
            )
        return rows

    def get_live_games(self, state_filter: Optional[str] = None) -> List[LiveGameRow]:
        """Return today's NBA games with live 48m win probabilities and Kalshi steam."""
        raw = self.get_raw_scoreboard()
        rows: List[LiveGameRow] = []
        if raw and isinstance(raw.get("events"), list):
            for event in raw["events"]:
                if isinstance(event, dict):
                    row = self._build_live_game_row(event)
                    if row is not None:
                        rows.append(row)
        else:
            rows = self._fallback_kalshi_slate_games()

        if state_filter and state_filter.lower() in {"pre", "in", "post"}:
            target = state_filter.lower()
            rows = [r for r in rows if r.state == target]

        # Sort: live games first, then upcoming, then final
        order_rank = {"in": 0, "pre": 1, "post": 2}
        rows.sort(key=lambda r: (order_rank.get(r.state, 3), r.start_time or ""))
        return rows

    def get_game_detail(self, event_id: str) -> Optional[Dict[str, Any]]:
        """Return single LiveGameRow enriched with ESPN summary box score & foul trouble."""
        games = self.get_live_games()
        base_row = next((g for g in games if g.event_id == event_id), None)

        summary = self.get_raw_summary(event_id)
        if base_row is None and summary is None:
            return None

        box_players: Dict[str, List[Dict[str, Any]]] = {"home": [], "away": []}
        foul_par = {"home": 0.0, "away": 0.0}

        if summary and isinstance(summary.get("boxscore"), dict):
            profiles = self.storage.get_team_profiles()
            players_blocks = summary["boxscore"].get("players") or []
            home_tid = str(base_row.home["team_id"]) if base_row else None
            away_tid = str(base_row.away["team_id"]) if base_row else None
            threshold = _foul_trouble_threshold(base_row.period if base_row else 1)

            for block in players_blocks:
                if not isinstance(block, dict):
                    continue
                t_info = block.get("team") or {}
                tid = self.storage.resolve_team_id(t_info.get("abbreviation") or t_info.get("id"))
                side = "home" if tid == home_tid else ("away" if tid == away_tid else None)
                if not side or not tid:
                    continue
                roster_par = {p.name.lower(): p.par_pts for p in profiles.get(tid, {}).get("roster", [])}
                stat_groups = block.get("statistics") or []
                if not stat_groups or not isinstance(stat_groups[0], dict):
                    continue
                labels = [str(l).upper() for l in (stat_groups[0].get("labels") or [])]
                athletes = stat_groups[0].get("athletes") or []
                for ath in athletes:
                    if not isinstance(ath, dict):
                        continue
                    a_obj = ath.get("athlete") or {}
                    name = str(a_obj.get("displayName") or a_obj.get("shortName") or "")
                    vals = ath.get("stats") or []
                    stat_dict = dict(zip(labels, vals))
                    pf = int(_safe_float(stat_dict.get("PF"), 0.0))
                    if pf >= threshold:
                        foul_par[side] += max(0.8, float(roster_par.get(name.lower(), 1.5)))
                    box_players[side].append(
                        {
                            "name": name,
                            "starter": bool(ath.get("starter", False)),
                            "min": stat_dict.get("MIN", "0"),
                            "pts": stat_dict.get("PTS", "0"),
                            "reb": stat_dict.get("REB", "0"),
                            "ast": stat_dict.get("AST", "0"),
                            "fg3": stat_dict.get("3PT", "0-0"),
                            "pf": pf,
                            "foul_trouble": pf >= threshold,
                        }
                    )

        if base_row is None and summary and isinstance(summary.get("header"), dict):
            header = summary["header"]
            row = self._build_live_game_row(
                {"id": event_id, "competitions": header.get("competitions") or []},
                extra_foul_par=(foul_par["home"], foul_par["away"]),
            )
            base_row = row

        if base_row is None:
            return None

        # Recompute live probability with extracted player foul-trouble PAR if non-zero
        if (foul_par["home"] > 0.0 or foul_par["away"] > 0.0) and base_row.state == "in":
            h_ab = str(base_row.home.get("abbr") or "HOME")
            a_ab = str(base_row.away.get("abbr") or "AWAY")
            updated_live = calculate_live_win_prob(
                LiveCalculateRequest(
                    pregame_spread_home=base_row.pregame_spread_home,
                    score_diff_home=float(int(base_row.home["score"]) - int(base_row.away["score"])),
                    period=base_row.period,
                    seconds_left_in_period=_parse_clock_seconds(
                        base_row.display_clock, base_row.period, base_row.state
                    ),
                    live_3p_pct_home=base_row.home.get("fg3_pct"),  # type: ignore[arg-type]
                    live_3pa_home=int(base_row.home.get("fg3a") or 0),
                    live_3p_pct_away=base_row.away.get("fg3_pct"),  # type: ignore[arg-type]
                    live_3pa_away=int(base_row.away.get("fg3a") or 0),
                    live_orb_diff=float(base_row.home.get("orb") or 0) - float(base_row.away.get("orb") or 0),
                    live_tov_diff=float(base_row.home.get("tov") or 0) - float(base_row.away.get("tov") or 0),
                    live_fta_diff=float(base_row.home.get("fta") or 0) - float(base_row.away.get("fta") or 0),
                    home_foul_trouble_par=foul_par["home"],
                    away_foul_trouble_par=foul_par["away"],
                    home_abbr=h_ab,
                    away_abbr=a_ab,
                ),
                home_abbr=h_ab,
                away_abbr=a_ab,
            )
            base_row = base_row.model_copy(update={"live": updated_live})

        return {
            "game": base_row,
            "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "home_box": box_players["home"],
            "away_box": box_players["away"],
            "foul_trouble_par": foul_par,
        }


_live_singleton: Optional[LivePollerService] = None


def get_live_poller() -> LivePollerService:
    """Return process-wide LivePollerService singleton."""
    global _live_singleton
    if _live_singleton is None:
        _live_singleton = LivePollerService()
    return _live_singleton
