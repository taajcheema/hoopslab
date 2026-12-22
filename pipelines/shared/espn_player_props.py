"""Live DraftKings player-props implied minutes & soft-injury oracle + official NBA refs/injury metadata.

Fetches zero-API-key ESPN DraftKings `propBets` (provider 100), computes Empirical-Bayes
per-minute scoring/PRA rates from `canonical_player_box.parquet`, derives Vegas implied
minutes & ratio vs season MPG, and surfaces actionable pre-tip / live oracle flags:
  - `SOFT_SCRATCH`: rotation player missing all props while >= 4 teammates have Total Points props
  - `MINUTES_RESTRICTION`: implied minutes <= 78% of season MPG with scaled PAR delta
  - `USAGE_BUMP`: implied minutes >= 118% of season MPG corroborating usage absorption
Also parses `official.nba.com/referee-assignments/` and `official.nba.com/nba-injury-report-2026-27-season/`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import requests

from pipelines.shared.espn_nba import HTTP_HEADERS, fetch_scoreboard, nba_game_date_et, normalize_espn_injury_status
from pipelines.shared.team_map import resolve_team_slug

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots"
DEFAULT_PLAYER_BOX_PATH = REPO_ROOT / "data" / "raw" / "canonical_player_box.parquet"
DEFAULT_LOCAL_TEAM_STATS_PATH = REPO_ROOT / "data" / "local_team_stats.json"

ESPN_PROP_BETS_URL_TEMPLATE = (
    "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/"
    "events/{event_id}/competitions/{event_id}/odds/{provider_id}/propBets"
)
NBA_REFEREE_ASSIGNMENTS_URL = "https://official.nba.com/referee-assignments/"
NBA_INJURY_REPORT_URL_TEMPLATE = "https://official.nba.com/nba-injury-report-{season_slug}-season/"
_HTML_HEADERS = {"User-Agent": HTTP_HEADERS["User-Agent"], "Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}

_ET_TZ = ZoneInfo("America/New_York")
_ATHLETE_REF_RE = re.compile(r"/athletes/(\d+)")
_REF_NUM_RE = re.compile(r"^(.*?)\s*\(#(\d+)\)\s*$")
_DATE_TEXT_RE = re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),\s+(\d{4})\b")
_INJURY_PDF_RE = re.compile(r"Injury-Report_(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})(AM|PM)\.pdf", re.IGNORECASE)

DEFAULT_LEAGUE_RATES: Dict[str, float] = {"pts_per_min": 0.4675, "reb_per_min": 0.1800, "ast_per_min": 0.1091, "fg3m_per_min": 0.0550, "pra_per_min": 0.7566}
INJURY_BASE_MISS_PROB: Dict[str, float] = {"Active": 0.0, "Probable": 0.10, "Questionable": 0.35, "Doubtful": 0.75, "Out": 1.0}
PROP_TYPE_NAME_MAP: Dict[str, str] = {
    "total points": "pts", "total rebounds": "reb", "total assists": "ast",
    "total 3-pointers made": "3pm", "total 3-point field goals": "3pm",
    "total points, rebounds, and assists": "pra", "total points + rebounds + assists": "pra",
}
PROP_TYPE_ID_MAP: Dict[str, str] = {"1": "pts", "2": "ast", "3": "reb", "4": "3pm", "90": "pra"}

SOFT_SCRATCH_MIN_TEAM_PROPS = 4
SOFT_SCRATCH_MIN_MPG = 22.0
SOFT_SCRATCH_MIN_PAR = 1.2
SOFT_SCRATCH_ELIGIBLE_STATUSES = frozenset({"Active", "Probable", "Questionable"})
MINUTES_RESTRICTION_RATIO_MAX = 0.78
USAGE_BUMP_RATIO_MIN = 1.18
IMPLIED_MINUTES_MIN, IMPLIED_MINUTES_MAX = 8.0, 42.0

_REF_TEAM_ALIASES: Dict[str, str] = {
    "la lakers": "lal", "l.a. lakers": "lal", "los angeles lakers": "lal",
    "la clippers": "lac", "l.a. clippers": "lac", "los angeles clippers": "lac",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or isinstance(val, bool): return default
    if isinstance(val, (int, float)): return float(val) if math.isfinite(float(val)) else default
    s = str(val).strip()
    if not s or s in {"--", "N/A", "null", "None"}: return default
    try:
        f = float(s.replace("+", ""))
        return f if math.isfinite(f) else default
    except ValueError: return default

def _write_json_atomic(payload: Dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False); fh.write("\n")
    tmp.replace(dest)
    return dest

def _extract_teams_dict(local_team_stats: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    if not isinstance(local_team_stats, dict): return {}
    teams = local_team_stats.get("teams")
    return teams if isinstance(teams, dict) else local_team_stats

def _resolve_nba_ref_team_slug(raw_name: str) -> Optional[str]:
    cleaned = re.sub(r"\s+", " ", str(raw_name or "")).strip()
    return (_REF_TEAM_ALIASES.get(cleaned.lower()) or resolve_team_slug(cleaned)) if cleaned else None


def compute_player_per_minute_rates(
    player_box_path: Optional[Path] = DEFAULT_PLAYER_BOX_PATH, *, local_team_stats: Optional[Dict[str, Any]] = None,
    season: int = 2027, as_of_date: Optional[str] = None, prior_minutes: float = 60.0,
    prev_season_weight: float = 0.35, prev_season_cap_minutes: float = 240.0, box_df: Optional[Any] = None,
) -> Dict[str, Dict[str, Any]]:
    """Compute Empirical-Bayes shrunk per-minute PTS/REB/AST/3PM/PRA rates and season MPG."""
    roster_meta: Dict[str, Dict[str, Any]] = {}
    for slug, tdata in _extract_teams_dict(local_team_stats).items():
        for p in (tdata.get("roster") or []) if isinstance(tdata, dict) else []:
            if isinstance(p, dict) and (pid := str(p.get("player_id") or "").strip()):
                roster_meta[pid] = {
                    "player_id": pid, "name": str(p.get("name") or ""), "team_id": str(p.get("team_id") or slug),
                    "mpg": _safe_float(p.get("mpg"), 0.0) or 0.0, "gp": int(_safe_float(p.get("gp"), 0.0) or 0),
                    "bpm_pit": _safe_float(p.get("bpm_pit"), 0.0) or 0.0,
                }

    df = box_df
    if df is None and player_box_path is not None and Path(player_box_path).is_file():
        try:
            import pandas as pd
            cols = ["season", "game_date", "team_id", "player_id", "player_name", "minutes", "pts", "reb", "ast", "fg3m", "did_not_play"]
            df = pd.read_parquet(player_box_path, columns=cols)
        except Exception as exc:
            logger.warning("Could not read player box parquet %s: %s", player_box_path, exc)
            df = None

    rates: Dict[str, Dict[str, Any]] = {}
    lg = dict(DEFAULT_LEAGUE_RATES)

    if df is not None and len(df) > 0:
        w = df.copy()
        if "did_not_play" in w.columns: w = w[~w["did_not_play"].fillna(False).astype(bool)]
        w["minutes"] = w["minutes"].astype(float)
        w = w[w["minutes"] > 0.0]
        if "season" in w.columns: w = w[w["season"].astype(int).isin([int(season), int(season) - 1])]
        if as_of_date and "game_date" in w.columns: w = w[w["game_date"].astype(str) < str(as_of_date)]
        for col in ("pts", "reb", "ast", "fg3m"):
            w[col] = w[col].fillna(0.0).astype(float) if col in w.columns else 0.0
        w["pra"] = w["pts"] + w["reb"] + w["ast"]
        w["player_id"] = w["player_id"].astype(str).str.strip()

        cur_df = w[w["season"].astype(int) == int(season)] if "season" in w.columns else w
        prev_df = w[w["season"].astype(int) == int(season) - 1] if "season" in w.columns else w.iloc[0:0]
        lg_src = cur_df if len(cur_df) > 0 else w
        if (lg_min := float(lg_src["minutes"].sum()) if len(lg_src) > 0 else 0.0) > 0.0:
            lg = {f"{k}_per_min": float(lg_src[k].sum() / lg_min) for k in ("pts", "reb", "ast", "fg3m", "pra")}

        def _agg(frame: Any) -> Dict[str, Dict[str, Any]]:
            if len(frame) == 0: return {}
            return frame.groupby("player_id", sort=False).agg(
                gp=("minutes", "count"), minutes=("minutes", "sum"), pts=("pts", "sum"),
                reb=("reb", "sum"), ast=("ast", "sum"), fg3m=("fg3m", "sum"), pra=("pra", "sum"),
                name=("player_name", "last") if "player_name" in frame.columns else ("player_id", "last"),
                team_id=("team_id", "last") if "team_id" in frame.columns else ("player_id", "last"),
            ).to_dict(orient="index")

        cur_agg, prev_agg, prior_m = _agg(cur_df), _agg(prev_df), max(0.0, float(prior_minutes))
        for pid in set(cur_agg) | set(prev_agg):
            c, p = cur_agg.get(pid) or {}, prev_agg.get(pid) or {}
            c_min, p_min = float(c.get("minutes", 0.0)), float(p.get("minutes", 0.0))
            p_eff = min(p_min * max(0.0, float(prev_season_weight)), max(0.0, float(prev_season_cap_minutes)))
            p_scale = (p_eff / p_min) if p_min > 0.0 else 0.0
            denom = c_min + p_eff + prior_m
            if denom <= 0.0: continue
            eb = lambda stat, k: round((float(c.get(stat, 0.0)) + p_scale * float(p.get(stat, 0.0)) + prior_m * lg[k]) / denom, 5)
            rm = roster_meta.get(pid) or {}
            c_gp, p_gp = int(c.get("gp", 0)), int(p.get("gp", 0))
            box_mpg = (c_min / c_gp) if c_gp > 0 else ((p_min / p_gp) if p_gp > 0 else 0.0)
            s_mpg = float(rm["mpg"]) if rm.get("mpg", 0.0) > 0.0 else box_mpg
            raw_pts = (float(c.get("pts", 0.0)) / c_min) if c_min > 0.0 else (float(p.get("pts", 0.0)) / p_min if p_min > 0.0 else lg["pts_per_min"])
            raw_pra = (float(c.get("pra", 0.0)) / c_min) if c_min > 0.0 else (float(p.get("pra", 0.0)) / p_min if p_min > 0.0 else lg["pra_per_min"])
            rates[pid] = {
                "player_id": pid, "name": rm.get("name") or str(c.get("name") or p.get("name") or ""),
                "team_id": rm.get("team_id") or str(c.get("team_id") or p.get("team_id") or ""),
                "gp": c_gp or int(rm.get("gp", 0)), "total_minutes": round(c_min, 1), "season_mpg": round(s_mpg, 2),
                "pts_per_min": eb("pts", "pts_per_min"), "reb_per_min": eb("reb", "reb_per_min"),
                "ast_per_min": eb("ast", "ast_per_min"), "fg3m_per_min": eb("fg3m", "fg3m_per_min"),
                "pra_per_min": eb("pra", "pra_per_min"), "raw_pts_per_min": round(raw_pts, 5),
                "raw_pra_per_min": round(raw_pra, 5), "source": "canonical_player_box",
            }

    for pid, rm in roster_meta.items():
        if pid in rates: continue
        bpm = float(rm.get("bpm_pit", 0.0))
        mult = max(0.65, min(1.55, 1.0 + 0.04 * bpm))
        pts_pm, ast_pm = round(lg["pts_per_min"] * mult, 5), round(lg["ast_per_min"] * mult, 5)
        reb_pm = round(lg["reb_per_min"] * max(0.80, min(1.25, 1.0 + 0.02 * bpm)), 5)
        pra_pm = round(pts_pm + reb_pm + ast_pm, 5)
        rates[pid] = {
            "player_id": pid, "name": rm["name"], "team_id": rm["team_id"], "gp": int(rm.get("gp", 0)),
            "total_minutes": round(float(rm.get("gp", 0)) * float(rm.get("mpg", 0.0)), 1),
            "season_mpg": round(float(rm.get("mpg", 0.0)), 2), "pts_per_min": pts_pm, "reb_per_min": reb_pm,
            "ast_per_min": ast_pm, "fg3m_per_min": round(lg["fg3m_per_min"] * mult, 5), "pra_per_min": pra_pm,
            "raw_pts_per_min": pts_pm, "raw_pra_per_min": pra_pm, "source": "local_team_stats_fallback",
        }
    return rates


def _extract_prop_athlete_id(item: Dict[str, Any]) -> str:
    ath = item.get("athlete")
    if not isinstance(ath, dict): return ""
    if ath.get("id") is not None and str(ath["id"]).strip(): return str(ath["id"]).strip()
    m = _ATHLETE_REF_RE.search(str(ath.get("$ref") or ""))
    return m.group(1) if m else ""

def _resolve_prop_key(item: Dict[str, Any]) -> Optional[str]:
    pt = item.get("type")
    if not isinstance(pt, dict): return None
    return PROP_TYPE_NAME_MAP.get(str(pt.get("name") or "").strip().lower()) or PROP_TYPE_ID_MAP.get(str(pt.get("id") or "").strip())

def parse_prop_bets_items(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Deduplicate over/under DraftKings propBets pairs by `(athlete_id, prop_type)`."""
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    matched_raw = 0
    for item in items or []:
        if not isinstance(item, dict): continue
        aid, pkey = _extract_prop_athlete_id(item), _resolve_prop_key(item)
        if not aid or not pkey: continue
        odds = item.get("odds") or {}
        cur_val = _safe_float(((item.get("current") or {}).get("target") or {}).get("value"))
        if cur_val is None: cur_val = _safe_float((odds.get("total") or {}).get("value"))
        if cur_val is None: continue
        open_val = _safe_float(((item.get("open") or {}).get("target") or {}).get("value"))
        if open_val is None: open_val = _safe_float((odds.get("total") or {}).get("open"))
        am_val = (odds.get("american") or {}).get("value")
        grouped.setdefault((aid, pkey), []).append({
            "line": round(cur_val, 3), "open_line": round(open_val, 3) if open_val is not None else None,
            "decimal": _safe_float((odds.get("decimal") or {}).get("value")),
            "american": str(am_val).strip() if am_val is not None else None, "last_updated": str(item.get("lastUpdated") or ""),
        })
        matched_raw += 1

    by_athlete: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for (aid, pkey), entries in grouped.items():
        by_target: Dict[float, List[Dict[str, Any]]] = {}
        for ent in entries: by_target.setdefault(ent["line"], []).append(ent)
        def _rank(kv: Tuple[float, List[Dict[str, Any]]]) -> Tuple[int, float, float]:
            decs = [e["decimal"] for e in kv[1] if e["decimal"] is not None]
            return (0 if len(kv[1]) >= 2 else 1, sum(abs(d - 1.91) for d in decs) / len(decs) if decs else 5.0, kv[0])
        best_line, best_ents = min(by_target.items(), key=_rank)
        open_line = next((e["open_line"] for e in best_ents if e["open_line"] is not None), None)
        by_athlete.setdefault(aid, {})[pkey] = {
            "line": round(best_line, 2), "open_line": round(open_line, 2) if open_line is not None else None,
            "line_move": round(best_line - open_line, 2) if open_line is not None else None,
            "american_odds": [e["american"] for e in best_ents if e["american"]][:2],
            "raw_pair_count": len(best_ents), "last_updated": max((e["last_updated"] for e in best_ents if e["last_updated"]), default=""),
        }
    return {"props_by_athlete": by_athlete, "matched_raw_items": matched_raw, "deduped_props_count": len(grouped), "athletes_with_props_count": len(by_athlete)}

def compute_player_implied_minutes(
    athlete_props: Dict[str, Dict[str, Any]], rate_info: Optional[Dict[str, Any]], season_mpg: float
) -> Dict[str, Any]:
    """Compute DraftKings-implied minutes (60% PTS + 40% PRA, clamped [8, 42]) and ratio."""
    pts_o, reb_o, ast_o = athlete_props.get("pts") or {}, athlete_props.get("reb") or {}, athlete_props.get("ast") or {}
    tpm_o, pra_o = athlete_props.get("3pm") or {}, athlete_props.get("pra") or {}
    p_pts, p_reb, p_ast = _safe_float(pts_o.get("line")), _safe_float(reb_o.get("line")), _safe_float(ast_o.get("line"))
    p_3pm, p_pra_post = _safe_float(tpm_o.get("line")), _safe_float(pra_o.get("line"))
    summed_pra = round(p_pts + p_reb + p_ast, 2) if None not in (p_pts, p_reb, p_ast) else None
    p_pra = p_pra_post if p_pra_post is not None else summed_pra

    r = rate_info or DEFAULT_LEAGUE_RATES
    pts_pm = _safe_float(r.get("pts_per_min"), DEFAULT_LEAGUE_RATES["pts_per_min"]) or DEFAULT_LEAGUE_RATES["pts_per_min"]
    reb_pm = _safe_float(r.get("reb_per_min"), DEFAULT_LEAGUE_RATES["reb_per_min"]) or DEFAULT_LEAGUE_RATES["reb_per_min"]
    ast_pm = _safe_float(r.get("ast_per_min"), DEFAULT_LEAGUE_RATES["ast_per_min"]) or DEFAULT_LEAGUE_RATES["ast_per_min"]
    pra_pm = _safe_float(r.get("pra_per_min"), DEFAULT_LEAGUE_RATES["pra_per_min"]) or DEFAULT_LEAGUE_RATES["pra_per_min"]

    pts_imp = (p_pts / pts_pm) if (p_pts is not None and pts_pm > 0.05) else None
    pra_num = summed_pra if summed_pra is not None else p_pra_post
    pra_imp = (pra_num / pra_pm) if (pra_num is not None and pra_pm > 0.08) else None

    if pts_imp is not None and pra_imp is not None: raw_imp: Optional[float] = 0.60 * pts_imp + 0.40 * pra_imp
    elif pts_imp is not None: raw_imp = pts_imp
    elif pra_imp is not None: raw_imp = pra_imp
    elif p_reb is not None and reb_pm > 0.03: raw_imp = p_reb / reb_pm
    elif p_ast is not None and ast_pm > 0.03: raw_imp = p_ast / ast_pm
    else: raw_imp = None

    imp_min = round(max(IMPLIED_MINUTES_MIN, min(IMPLIED_MINUTES_MAX, raw_imp)), 2) if (raw_imp is not None and math.isfinite(raw_imp)) else None
    m_ratio = round(imp_min / max(10.0, float(season_mpg)), 4) if imp_min is not None else None
    return {
        "prop_pts": p_pts, "prop_reb": p_reb, "prop_ast": p_ast, "prop_3pm": p_3pm, "prop_pra": p_pra,
        "open_prop_pts": _safe_float(pts_o.get("open_line")), "prop_pts_move": _safe_float(pts_o.get("line_move")),
        "open_prop_pra": _safe_float(pra_o.get("open_line")), "prop_pra_move": _safe_float(pra_o.get("line_move")),
        "pts_per_min": round(pts_pm, 5), "reb_per_min": round(reb_pm, 5), "ast_per_min": round(ast_pm, 5),
        "pra_per_min": round(pra_pm, 5), "implied_minutes": imp_min, "minutes_ratio": m_ratio,
    }

def _resolve_live_injury_map(live_injuries: Optional[Dict[str, List[Dict[str, Any]]]], slug: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    by_pid, by_name = {}, {}
    for item in (live_injuries.get(slug) or []) if isinstance(live_injuries, dict) else []:
        if not isinstance(item, dict): continue
        st = normalize_espn_injury_status(item.get("injury_status") or item.get("raw_status"), comment=str(item.get("injury_note") or ""))
        if pid := str(item.get("player_id") or "").strip(): by_pid[pid] = st
        if nm := str(item.get("name") or "").strip().lower(): by_name[nm] = st
    return by_pid, by_name

def evaluate_game_props_oracle(
    props_by_athlete: Dict[str, Dict[str, Dict[str, Any]]], *, home_team: str, away_team: str,
    local_team_stats: Dict[str, Any], player_rates: Dict[str, Dict[str, Any]],
    live_injuries: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Evaluate per-player implied minutes, oracle flags, and game-level PAR/total signals."""
    teams_map = _extract_teams_dict(local_team_stats)
    players_by_team, soft_scratches, min_restrictions, usage_bumps, team_sums = {}, [], [], [], {}

    for slug in (away_team, home_team):
        roster = list((teams_map.get(slug) or {}).get("roster") or []) if isinstance(teams_map.get(slug), dict) else []
        live_pid, live_nm = _resolve_live_injury_map(live_injuries, slug)
        pts_cnt = sum(1 for p in roster if (pid := str(p.get("player_id") or "").strip()) in props_by_athlete and "pts" in props_by_athlete[pid])
        team_out, seen_pids = [], set()
        pts_sum = base_pts_sum = team_par_delta = 0.0

        for p in roster:
            if not isinstance(p, dict) or not (pid := str(p.get("player_id") or "").strip()): continue
            seen_pids.add(pid)
            name, rate_info = str(p.get("name") or ""), player_rates.get(pid)
            s_mpg = _safe_float(p.get("mpg"), 0.0) or (_safe_float((rate_info or {}).get("season_mpg"), 0.0) or 0.0)
            par_pts, bpm_pit = _safe_float(p.get("par_pts"), 0.0) or 0.0, _safe_float(p.get("bpm_pit"), 0.0) or 0.0
            raw_st, st_src = p.get("injury_status") or "Active", "local_team_stats"
            if pid in live_pid: raw_st, st_src = live_pid[pid], "live_injuries"
            elif name.strip().lower() in live_nm: raw_st, st_src = live_nm[name.strip().lower()], "live_injuries"
            inj_st = normalize_espn_injury_status(str(raw_st))
            base_miss = INJURY_BASE_MISS_PROB.get(inj_st, 0.0)
            aprops = props_by_athlete.get(pid) or {}
            has_props = bool(aprops)
            calc = compute_player_implied_minutes(aprops, rate_info, s_mpg)
            if calc["prop_pts"] is not None:
                pts_sum += float(calc["prop_pts"]); base_pts_sum += s_mpg * float(calc["pts_per_min"])

            flags: List[str] = []
            sug_miss = eff_scale = min_par_d = ss_par_d = None
            if not has_props and pts_cnt >= SOFT_SCRATCH_MIN_TEAM_PROPS and s_mpg >= SOFT_SCRATCH_MIN_MPG and par_pts >= SOFT_SCRATCH_MIN_PAR and inj_st in SOFT_SCRATCH_ELIGIBLE_STATUSES:
                flags.append("SOFT_SCRATCH")
                sug_miss = 0.70 if inj_st == "Questionable" else 0.45
                inc_miss = max(0.0, sug_miss - base_miss)
                ss_par_d = round(-par_pts * inc_miss, 3)
                team_par_delta += ss_par_d
                soft_scratches.append({
                    "team_id": slug, "player_id": pid, "name": name, "injury_status": inj_st,
                    "season_mpg": round(s_mpg, 2), "par_pts": round(par_pts, 2), "team_posted_pts_props": pts_cnt,
                    "suggested_miss_prob": sug_miss, "incremental_miss_prob": round(inc_miss, 4), "soft_scratch_par_delta": ss_par_d,
                })
            m_ratio = calc["minutes_ratio"]
            if has_props and m_ratio is not None and m_ratio <= MINUTES_RESTRICTION_RATIO_MAX:
                flags.append("MINUTES_RESTRICTION")
                eff_scale = round(max(0.25, min(1.0, m_ratio)), 4)
                min_par_d = round(par_pts * (eff_scale - 1.0), 3)
                team_par_delta += round(min_par_d * (1.0 - base_miss), 3)
                min_restrictions.append({
                    "team_id": slug, "player_id": pid, "name": name, "injury_status": inj_st, "season_mpg": round(s_mpg, 2),
                    "implied_minutes": calc["implied_minutes"], "minutes_ratio": m_ratio, "prop_pts": calc["prop_pts"],
                    "prop_pra": calc["prop_pra"], "par_pts": round(par_pts, 2), "effective_par_scale": eff_scale, "minutes_par_delta": min_par_d,
                })
            if has_props and m_ratio is not None and m_ratio >= USAGE_BUMP_RATIO_MIN:
                flags.append("USAGE_BUMP")
                usage_bumps.append({
                    "team_id": slug, "player_id": pid, "name": name, "injury_status": inj_st, "season_mpg": round(s_mpg, 2),
                    "implied_minutes": calc["implied_minutes"], "minutes_ratio": m_ratio, "prop_pts": calc["prop_pts"],
                    "prop_pra": calc["prop_pra"], "par_pts": round(par_pts, 2),
                })
            if has_props or flags:
                team_out.append({
                    "player_id": pid, "name": name, "team_id": slug, "position": str(p.get("position") or ""),
                    "injury_status": inj_st, "status_source": st_src, "season_mpg": round(s_mpg, 2),
                    "bpm_pit": round(bpm_pit, 2), "par_pts": round(par_pts, 2), "has_props": has_props, **calc,
                    "flags": flags, "suggested_miss_prob": sug_miss, "effective_par_scale": eff_scale,
                    "minutes_par_delta": min_par_d, "soft_scratch_par_delta": ss_par_d,
                })

        for pid, aprops in props_by_athlete.items():
            if pid in seen_pids or str((player_rates.get(pid) or {}).get("team_id") or "") != slug: continue
            rinfo = player_rates[pid]
            s_mpg = _safe_float(rinfo.get("season_mpg"), 12.0) or 12.0
            calc = compute_player_implied_minutes(aprops, rinfo, s_mpg)
            if calc["prop_pts"] is not None:
                pts_sum, base_pts_sum, pts_cnt = pts_sum + float(calc["prop_pts"]), base_pts_sum + s_mpg * float(calc["pts_per_min"]), pts_cnt + 1
            team_out.append({
                "player_id": pid, "name": str(rinfo.get("name") or ""), "team_id": slug, "position": "",
                "injury_status": "Active", "status_source": "player_rates_fallback", "season_mpg": round(s_mpg, 2),
                "bpm_pit": 0.0, "par_pts": 0.0, "has_props": True, **calc, "flags": [],
                "suggested_miss_prob": None, "effective_par_scale": None, "minutes_par_delta": None, "soft_scratch_par_delta": None,
            })

        team_out.sort(key=lambda x: (-(x.get("prop_pts") or -1.0), -(x.get("season_mpg") or 0.0)))
        players_by_team[slug] = team_out
        team_sums[slug] = {
            "props_players_count": pts_cnt, "props_implied_pts_sum": round(pts_sum, 2), "baseline_pts_sum": round(base_pts_sum, 2),
            "props_pts_vs_baseline": round(pts_sum - base_pts_sum, 2), "props_par_delta_pts": round(max(-10.0, min(4.0, team_par_delta)), 3),
        }

    soft_scratches.sort(key=lambda x: -(x.get("par_pts") or 0.0))
    min_restrictions.sort(key=lambda x: (x.get("minutes_par_delta") or 0.0))
    usage_bumps.sort(key=lambda x: -(x.get("minutes_ratio") or 0.0))
    h_s, a_s = team_sums[home_team], team_sums[away_team]
    return {
        "home_team": home_team, "away_team": away_team,
        "home_props_players_count": h_s["props_players_count"], "away_props_players_count": a_s["props_players_count"],
        "home_props_implied_pts_sum": h_s["props_implied_pts_sum"], "away_props_implied_pts_sum": a_s["props_implied_pts_sum"],
        "home_baseline_pts_sum": h_s["baseline_pts_sum"], "away_baseline_pts_sum": a_s["baseline_pts_sum"],
        "props_implied_pts_combined": round(h_s["props_implied_pts_sum"] + a_s["props_implied_pts_sum"], 2),
        "props_implied_total_signal": round(h_s["props_pts_vs_baseline"] + a_s["props_pts_vs_baseline"], 2),
        "props_implied_spread_signal": round(h_s["props_pts_vs_baseline"] - a_s["props_pts_vs_baseline"], 2),
        "home_props_par_delta_pts": h_s["props_par_delta_pts"], "away_props_par_delta_pts": a_s["props_par_delta_pts"],
        "props_par_adjustment_pts": round(0.85 * (h_s["props_par_delta_pts"] - a_s["props_par_delta_pts"]), 3),
        "soft_scratches": soft_scratches, "minutes_restrictions": min_restrictions, "usage_bumps": usage_bumps, "players": players_by_team,
    }

def fetch_event_player_props(
    event_id: str, *, home_team: Optional[str] = None, away_team: Optional[str] = None,
    local_team_stats: Optional[Dict[str, Any]] = None, player_rates: Optional[Dict[str, Dict[str, Any]]] = None,
    live_injuries: Optional[Dict[str, List[Dict[str, Any]]]] = None, provider_id: str = "100",
    limit: int = 500, max_pages: int = 10, timeout: int = 15, session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Fetch paginated DraftKings `propBets` for an event, deduplicate pairs, and run oracle."""
    eid = str(event_id).strip()
    url = ESPN_PROP_BETS_URL_TEMPLATE.format(event_id=eid, provider_id=str(provider_id))
    client, all_items, pages_fetched, total_reported = session or requests.Session(), [], 0, 0
    try:
        page, page_count = 1, 1
        while page <= page_count and page <= max(1, int(max_pages)):
            resp = client.get(url, params={"limit": int(limit), "page": page}, headers=HTTP_HEADERS, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict): raise ValueError("Unexpected non-dict propBets JSON payload")
            page_items = data.get("items") or []
            if isinstance(page_items, list): all_items.extend(page_items)
            pages_fetched += 1
            if page == 1: total_reported, page_count = int(data.get("count") or len(page_items)), max(1, int(data.get("pageCount") or 1))
            if not page_items: break
            page += 1
    except Exception as exc:
        logger.warning("ESPN propBets fetch failed for event %s: %s", eid, exc)
        return {
            "schema_version": 1, "ok": False, "event_id": eid, "provider_id": str(provider_id), "fetched_at": _utc_now_iso(),
            "source": "espn_draftkings_propbets", "error": str(exc), "home_team": home_team, "away_team": away_team,
            "pages_fetched": pages_fetched, "raw_items_count": len(all_items), "deduped_props_count": 0,
            "athletes_with_props_count": 0, "home_props_players_count": 0, "away_props_players_count": 0,
            "home_props_implied_pts_sum": 0.0, "away_props_implied_pts_sum": 0.0, "props_implied_total_signal": 0.0,
            "props_par_adjustment_pts": 0.0, "soft_scratches": [], "minutes_restrictions": [], "usage_bumps": [], "players": {},
        }

    parsed = parse_prop_bets_items(all_items)
    res: Dict[str, Any] = {
        "schema_version": 1, "ok": True, "event_id": eid, "provider_id": str(provider_id), "fetched_at": _utc_now_iso(),
        "source": "espn_draftkings_propbets", "pages_fetched": pages_fetched, "reported_count": total_reported,
        "raw_items_count": len(all_items), "matched_raw_items": parsed["matched_raw_items"],
        "deduped_props_count": parsed["deduped_props_count"], "athletes_with_props_count": parsed["athletes_with_props_count"],
    }
    if home_team and away_team and local_team_stats is not None:
        rates = player_rates if player_rates is not None else compute_player_per_minute_rates(local_team_stats=local_team_stats)
        res.update(evaluate_game_props_oracle(
            parsed["props_by_athlete"], home_team=home_team, away_team=away_team,
            local_team_stats=local_team_stats, player_rates=rates, live_injuries=live_injuries,
        ))
    else:
        res.update({"home_team": home_team, "away_team": away_team, "props_by_athlete": parsed["props_by_athlete"]})
    return res


class _PageHTMLParser(HTMLParser):
    """Minimal stdlib HTML parser extracting <table> cell matrices and <a> (href, text) links."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: List[List[List[str]]] = []
        self.anchors: List[Tuple[str, str]] = []
        self._in_tbl = self._in_tr = self._in_td = False
        self._tbl, self._tr, self._td, self._a_href, self._a_txt = [], [], [], None, []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t == "table": self._in_tbl, self._tbl = True, []
        elif self._in_tbl and t == "tr": self._in_tr, self._tr = True, []
        elif self._in_tr and t in ("td", "th"): self._in_td, self._td = True, []
        elif t == "a":
            if href := dict((k.lower(), v or "") for k, v in attrs).get("href", "").strip():
                self._a_href, self._a_txt = href, []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "a" and self._a_href is not None:
            self.anchors.append((self._a_href, re.sub(r"\s+", " ", "".join(self._a_txt)).strip()))
            self._a_href, self._a_txt = None, []
        elif self._in_td and t in ("td", "th"):
            self._in_td = False
            self._tr.append(re.sub(r"\s+", " ", "".join(self._td)).strip())
        elif self._in_tr and t == "tr":
            self._in_tr = False
            if self._tr: self._tbl.append(self._tr)
        elif self._in_tbl and t == "table":
            self._in_tbl = False
            if self._tbl: self.tables.append(self._tbl)

    def handle_data(self, data: str) -> None:
        if self._in_td: self._td.append(data)
        if self._a_href is not None: self._a_txt.append(data)


def _parse_referee_cell(cell_text: str) -> Optional[Dict[str, Any]]:
    txt = re.sub(r"\s+", " ", str(cell_text or "")).strip()
    if not txt:
        return None
    m = _REF_NUM_RE.match(txt)
    return {"name": m.group(1).strip(), "number": int(m.group(2))} if m else {"name": txt, "number": None}


def parse_nba_referee_assignments_html(html: str) -> Dict[str, Any]:
    """Parse `official.nba.com/referee-assignments/` HTML into NBA 3-ref crews by canonical slug."""
    date_iso, date_label = None, ""
    if m_date := _DATE_TEXT_RE.search(html or ""):
        date_label = m_date.group(0)
        try: date_iso = datetime.strptime(date_label, "%B %d, %Y").strftime("%Y-%m-%d")
        except ValueError: date_iso = None

    parser = _PageHTMLParser()
    parser.feed(html or "")
    games: List[Dict[str, Any]] = []
    for table in parser.tables:
        headers = [h.strip().lower() for h in table[0]] if len(table) >= 2 else []
        if not (any("game" in h for h in headers) and any("crew chief" in h for h in headers)):
            continue
        nba_rows: List[Dict[str, Any]] = []
        for row in table[1:]:
            if len(row) < 4:
                continue
            parts = re.split(r"\s*@\s*|\s+at\s+", row[0].strip(), maxsplit=1, flags=re.IGNORECASE)
            if len(parts) != 2:
                continue
            away_slug, home_slug = _resolve_nba_ref_team_slug(parts[0]), _resolve_nba_ref_team_slug(parts[1])
            if not away_slug or not home_slug:
                continue
            cc, ref, ump = _parse_referee_cell(row[1]), _parse_referee_cell(row[2]), _parse_referee_cell(row[3])
            alt = _parse_referee_cell(row[4]) if len(row) >= 5 else None
            nba_rows.append({
                "matchup": f"{away_slug}@{home_slug}", "raw_game": row[0].strip(), "away_team": away_slug, "home_team": home_slug,
                "crew_chief": cc["name"] if cc else None, "referee": ref["name"] if ref else None,
                "umpire": ump["name"] if ump else None, "alternate": alt["name"] if alt else None,
                "officials": [x["name"] for x in (cc, ref, ump) if x and x.get("name")],
                "officials_detailed": [
                    {"role": role, "name": o["name"], "number": o["number"]}
                    for role, o in (("crew_chief", cc), ("referee", ref), ("umpire", ump), ("alternate", alt))
                    if o and o.get("name")
                ],
            })
        if nba_rows:
            games = nba_rows
            break

    return {
        "schema_version": 1, "ok": True, "source": "official_nba_referees", "url": NBA_REFEREE_ASSIGNMENTS_URL,
        "date": date_iso, "date_label": date_label, "fetched_at": _utc_now_iso(),
        "games_count": len(games), "games": games, "by_matchup": {g["matchup"]: g for g in games},
    }


def fetch_nba_daily_referees(*, timeout: int = 15, session: Optional[requests.Session] = None) -> Dict[str, Any]:
    """Fetch & parse official NBA daily referee assignments mapped to canonical team slugs."""
    try:
        resp = (session or requests.Session()).get(NBA_REFEREE_ASSIGNMENTS_URL, headers=_HTML_HEADERS, timeout=timeout)
        resp.raise_for_status()
        return parse_nba_referee_assignments_html(resp.text)
    except Exception as exc:
        logger.warning("Official NBA referee assignments fetch failed: %s", exc)
        return {
            "schema_version": 1, "ok": False, "source": "official_nba_referees", "url": NBA_REFEREE_ASSIGNMENTS_URL,
            "date": None, "date_label": "", "fetched_at": _utc_now_iso(), "error": str(exc),
            "games_count": 0, "games": [], "by_matchup": {},
        }


def _has_pdf_extractor() -> bool:
    return any(importlib.util.find_spec(mod) is not None for mod in ("pypdf", "PyPDF2", "pdfplumber", "fitz"))


def parse_nba_injury_report_index_html(
    html: str, *, index_url: str = NBA_INJURY_REPORT_URL_TEMPLATE.format(season_slug="2026-27")
) -> Dict[str, Any]:
    """Parse latest official NBA injury report PDF URL & ET timestamp from index HTML."""
    parser = _PageHTMLParser()
    parser.feed(html or "")
    reports, seen = [], set()
    for href, label in parser.anchors:
        if ".pdf" not in href.lower() or href in seen or not (m := _INJURY_PDF_RE.search(href)):
            continue
        seen.add(href)
        date_s, hh_s, mm_s, ampm = m.group(1), m.group(2), m.group(3), m.group(4).upper()
        try:
            dt_et = datetime.strptime(f"{date_s} {hh_s}:{mm_s} {ampm}", "%Y-%m-%d %I:%M %p").replace(tzinfo=_ET_TZ)
        except ValueError:
            continue
        reports.append((dt_et, {
            "report_date": date_s, "report_time_et": dt_et.strftime("%I:%M %p ET"), "timestamp_et": dt_et.isoformat(),
            "timestamp_utc": dt_et.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
            "pdf_url": href, "label": label or dt_et.strftime("%-I:%M %p ET report"),
        }))
    reports.sort(key=lambda pair: pair[0])
    latest = reports[-1][1] if reports else None
    return {
        "schema_version": 1, "ok": latest is not None, "source": "official_nba_injury_report",
        "index_url": index_url, "fetched_at": _utc_now_iso(),
        "latest_report_date": latest["report_date"] if latest else None,
        "latest_report_time_et": latest["report_time_et"] if latest else None,
        "latest_report_timestamp_et": latest["timestamp_et"] if latest else None,
        "latest_report_timestamp_utc": latest["timestamp_utc"] if latest else None,
        "latest_pdf_url": latest["pdf_url"] if latest else None,
        "latest_label": latest["label"] if latest else None,
        "reports_on_latest_date": sum(1 for _, r in reports if latest and r["report_date"] == latest["report_date"]),
        "total_reports_indexed": len(reports), "recent_reports": [r for _, r in reports[-5:]],
        "pdf_text_extraction_available": _has_pdf_extractor(),
    }


def fetch_nba_official_injury_report_meta(
    *, season_slug: str = "2026-27", timeout: int = 15, session: Optional[requests.Session] = None
) -> Dict[str, Any]:
    """Fetch official NBA injury report index and parse the latest PDF link & ET timestamp."""
    url = NBA_INJURY_REPORT_URL_TEMPLATE.format(season_slug=season_slug)
    try:
        resp = (session or requests.Session()).get(url, headers=_HTML_HEADERS, timeout=timeout)
        resp.raise_for_status()
        return parse_nba_injury_report_index_html(resp.text, index_url=url)
    except Exception as exc:
        logger.warning("Official NBA injury report index fetch failed: %s", exc)
        return {
            "schema_version": 1, "ok": False, "source": "official_nba_injury_report", "index_url": url,
            "fetched_at": _utc_now_iso(), "error": str(exc), "latest_report_date": None, "latest_report_time_et": None,
            "latest_report_timestamp_et": None, "latest_report_timestamp_utc": None, "latest_pdf_url": None,
            "latest_label": None, "reports_on_latest_date": 0, "total_reports_indexed": 0,
            "recent_reports": [], "pdf_text_extraction_available": _has_pdf_extractor(),
        }


def fetch_slate_player_props(
    games: Any, local_team_stats: Dict[str, Any], *, player_rates: Optional[Dict[str, Dict[str, Any]]] = None,
    player_box_path: Optional[Path] = DEFAULT_PLAYER_BOX_PATH, live_injuries: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    season: int = 2027, provider_id: str = "100", include_referees: bool = True, include_injury_report_meta: bool = True,
    output_path: Optional[Path] = None, write_file: bool = True, timeout: int = 15, session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Fetch DraftKings player props & oracle flags across a full NBA slate and persist JSON."""
    slate_date, game_items = (str(games.get("date") or ""), games["games"]) if (isinstance(games, dict) and isinstance(games.get("games"), list)) else ("", list(games or []))
    rates = player_rates if player_rates is not None else compute_player_per_minute_rates(player_box_path=player_box_path, local_team_stats=local_team_stats, season=season)
    client = session or requests.Session()
    daily_refs = fetch_nba_daily_referees(timeout=timeout, session=client) if include_referees else None
    injury_meta = fetch_nba_official_injury_report_meta(timeout=timeout, session=client) if include_injury_report_meta else None
    refs_by_matchup = (daily_refs or {}).get("by_matchup") or {}
    games_by_id, ordered_games, all_ss, all_mr, all_ub = {}, [], [], [], []
    ok_cnt = tot_raw = tot_ded = tot_ath = 0

    for item in game_items:
        if not isinstance(item, dict): continue
        eid = str(item.get("event_id") or item.get("id") or "").strip()
        h_slug = resolve_team_slug((item.get("home") or {}).get("team_id") if isinstance(item.get("home"), dict) else item.get("home_team"))
        a_slug = resolve_team_slug((item.get("away") or {}).get("team_id") if isinstance(item.get("away"), dict) else item.get("away_team"))
        if not eid or not h_slug or not a_slug: continue
        g_res = fetch_event_player_props(
            eid, home_team=h_slug, away_team=a_slug, local_team_stats=local_team_stats,
            player_rates=rates, live_injuries=live_injuries, provider_id=provider_id, timeout=timeout, session=client,
        )
        mkey = f"{a_slug}@{h_slug}"
        ref_entry = refs_by_matchup.get(mkey)
        g_res.update({
            "game_date": str(item.get("game_date") or nba_game_date_et(item.get("start_time"), fallback=slate_date)),
            "start_time": str(item.get("start_time") or ""), "state": str(item.get("state") or "pre"),
            "status_detail": str(item.get("status_detail") or ""), "matchup": mkey,
            "officials": list(ref_entry["officials"]) if ref_entry else [], "referee_crew": ref_entry,
        })
        ok_cnt += int(bool(g_res.get("ok")))
        tot_raw += int(g_res.get("raw_items_count") or 0); tot_ded += int(g_res.get("deduped_props_count") or 0)
        tot_ath += int(g_res.get("athletes_with_props_count") or 0)
        all_ss.extend({"event_id": eid, "matchup": mkey, **x} for x in g_res.get("soft_scratches") or [])
        all_mr.extend({"event_id": eid, "matchup": mkey, **x} for x in g_res.get("minutes_restrictions") or [])
        all_ub.extend({"event_id": eid, "matchup": mkey, **x} for x in g_res.get("usage_bumps") or [])
        games_by_id[eid] = g_res; ordered_games.append(g_res)

    dates_seen = [g.get("game_date") for g in ordered_games if g.get("game_date")]
    resolved_date = slate_date or (dates_seen[0] if dates_seen else nba_game_date_et(_utc_now_iso()))
    dest = output_path or (SNAPSHOTS_DIR / str(int(season)) / "latest_player_props.json")
    payload: Dict[str, Any] = {
        "schema_version": 1, "season": int(season), "date": resolved_date, "updated_at": _utc_now_iso(),
        "source": "espn_draftkings_propbets_oracle", "provider_id": str(provider_id),
        "games_count": len(ordered_games), "ok_count": ok_cnt, "total_raw_items": tot_raw,
        "total_deduped_props": tot_ded, "total_athletes_with_props": tot_ath,
        "soft_scratches_count": len(all_ss), "minutes_restrictions_count": len(all_mr), "usage_bumps_count": len(all_ub),
        "soft_scratches": all_ss, "minutes_restrictions": all_mr, "usage_bumps": all_ub,
        "daily_referees": daily_refs, "official_injury_report": injury_meta,
        "games": games_by_id, "games_list": ordered_games,
    }
    if write_file: _write_json_atomic(payload, dest)
    return payload

def _main() -> None:
    ap = argparse.ArgumentParser(description="Live DraftKings player-props oracle & NBA ref/injury fetcher.")
    ap.add_argument("--date", default=None); ap.add_argument("--season", type=int, default=2027); ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    with open(DEFAULT_LOCAL_TEAM_STATS_PATH, "r", encoding="utf-8") as fh: local_team_stats = json.load(fh)
    payload = fetch_slate_player_props(fetch_scoreboard(args.date or nba_game_date_et(_utc_now_iso())), local_team_stats, season=args.season, write_file=not args.no_write)
    print(f"Slate {payload['date']}: games={payload['ok_count']}/{payload['games_count']} raw={payload['total_raw_items']} deduped={payload['total_deduped_props']} ath={payload['total_athletes_with_props']} | SS={payload['soft_scratches_count']} MR={payload['minutes_restrictions_count']} UB={payload['usage_bumps_count']}")
    for g in payload["games_list"]:
        print(f"  [{g['state']}] {g['event_id']} {g['matchup']} | pts=({g['away_props_players_count']},{g['home_props_players_count']}) sum=({g['away_props_implied_pts_sum']},{g['home_props_implied_pts_sum']}) tot={g['props_implied_total_signal']:+.2f} par={g['props_par_adjustment_pts']:+.3f} | SS={len(g['soft_scratches'])} MR={len(g['minutes_restrictions'])} UB={len(g['usage_bumps'])} | refs={g['officials']}")
    refs, inj = payload.get("daily_referees") or {}, payload.get("official_injury_report") or {}
    print(f"Referees: ok={refs.get('ok')} date={refs.get('date')} games={refs.get('games_count')} | InjuryPDF: ok={inj.get('ok')} {inj.get('latest_report_date')} {inj.get('latest_report_time_et')} {inj.get('latest_pdf_url')}")

if __name__ == "__main__":
    _main()
