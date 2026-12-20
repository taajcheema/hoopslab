#!/usr/bin/env python3
"""Daily NBA 2026-27 snapshot collector & local team/player stats builder.

Produces:
  - `data/snapshots/{season}/latest_injuries.json`
  - `data/snapshots/{season}/latest_standings.json`
  - `data/snapshots/{season}/latest_scoreboard.json`
  - `data/local_team_stats.json` (30-team opponent-adjusted ratings, Four Factors,
    player BPM/PAR rosters overlaid with live ESPN injuries, and upcoming schedule)

Usage:
  .venv/bin/python pipelines/collect_daily.py --season 2027
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.slate_helpers import current_nba_date_et
from pipelines.shared.daily_frames import (
    collect_recent_game_dates as _collect_recent_game_dates,
    load_or_refresh_season_frames as _load_season_frames,
)
from pipelines.shared.espn_live_enrichment import fetch_slate_enrichment
from pipelines.shared.espn_nba import fetch_injuries, fetch_scoreboard, fetch_standings
from pipelines.shared.pretip_freeze import freeze_pretip_slate
from pipelines.shared.sdv_loader import RAW_DATA_DIR
from pipelines.shared.team_map import all_team_slugs, export_team_map, load_team_map

logger = logging.getLogger(__name__)

SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots"
LOCAL_TEAM_STATS_PATH = REPO_ROOT / "data" / "local_team_stats.json"

INJURY_WEIGHTS: Dict[str, float] = {
    "Active": 0.0,
    "Probable": 0.10,
    "Questionable": 0.35,
    "Doubtful": 0.75,
    "Out": 1.0,
}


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


def compute_ridge_efficiency(
    games_df: pd.DataFrame,
    team_slugs: List[str],
    ridge_alpha: float = 12.0,
) -> Dict[str, Dict[str, float]]:
    """Compute Ridge opponent-adjusted ORtg/DRtg/NetRtg + raw Four Factors for all 30 teams."""
    n_teams = len(team_slugs)
    idx_map = {t: i for i, t in enumerate(team_slugs)}

    if games_df.empty:
        return {
            t: {
                "adj_ortg": 114.0,
                "adj_drtg": 114.0,
                "adj_net": 0.0,
                "raw_ortg": 114.0,
                "raw_drtg": 114.0,
                "raw_net": 0.0,
                "pace": 99.5,
                "last10_net": 0.0,
                "fg3_pct": 0.365,
                "pre_3p_pct": 0.365,
                "efg_pct": 0.540,
                "tov_pct": 0.135,
                "orb_pct": 0.250,
                "ftr": 0.240,
                "opp_efg_pct": 0.540,
                "opp_tov_pct": 0.135,
                "opp_orb_pct": 0.250,
                "opp_ftr": 0.240,
            }
            for t in team_slugs
        }

    poss_avg = 0.5 * (games_df["home_poss_est"].to_numpy(dtype=float) + games_df["away_poss_est"].to_numpy(dtype=float))
    poss_avg = np.clip(poss_avg, 60.0, 160.0)
    h_pts = games_df["home_score"].to_numpy(dtype=float)
    a_pts = games_df["away_score"].to_numpy(dtype=float)
    h_ortg = 100.0 * h_pts / poss_avg
    a_ortg = 100.0 * a_pts / poss_avg

    league_ortg = float(np.average(np.concatenate([h_ortg, a_ortg]), weights=np.concatenate([poss_avg, poss_avg])))

    # Design matrix: [off_0..off_29, def_0..def_29, hca]
    n_games = len(games_df)
    n_obs = 2 * n_games
    X = np.zeros((n_obs, 2 * n_teams + 1), dtype=float)
    y = np.zeros(n_obs, dtype=float)
    w = np.zeros(n_obs, dtype=float)

    home_teams = games_df["home_team"].tolist()
    away_teams = games_df["away_team"].tolist()
    neutral_flags = games_df["is_neutral"].astype(bool).tolist()

    for i in range(n_games):
        hi = idx_map[home_teams[i]]
        ai = idx_map[away_teams[i]]
        hca_sign = 0.0 if neutral_flags[i] else 1.0
        wt = poss_avg[i] / 100.0

        # Home offense vs away defense
        X[2 * i, hi] = 1.0
        X[2 * i, n_teams + ai] = 1.0
        X[2 * i, 2 * n_teams] = 0.5 * hca_sign
        y[2 * i] = h_ortg[i] - league_ortg
        w[2 * i] = wt

        # Away offense vs home defense
        X[2 * i + 1, ai] = 1.0
        X[2 * i + 1, n_teams + hi] = 1.0
        X[2 * i + 1, 2 * n_teams] = -0.5 * hca_sign
        y[2 * i + 1] = a_ortg[i] - league_ortg
        w[2 * i + 1] = wt

    Xw = X * w[:, None]
    A = Xw.T @ X
    reg = np.eye(2 * n_teams + 1) * ridge_alpha
    reg[-1, -1] = 1.0
    beta = np.linalg.solve(A + reg, Xw.T @ y)

    off_eff = beta[:n_teams]
    def_eff = beta[n_teams : 2 * n_teams]
    off_eff = off_eff - np.mean(off_eff)
    def_eff = def_eff - np.mean(def_eff)

    # Accumulate raw box totals + game-by-game net rating for Last-10
    acc: Dict[str, Dict[str, float]] = {
        t: {
            "gp": 0.0,
            "pts": 0.0,
            "opp_pts": 0.0,
            "poss": 0.0,
            "fgm": 0.0,
            "fga": 0.0,
            "fg3m": 0.0,
            "fg3a": 0.0,
            "fta": 0.0,
            "orb": 0.0,
            "drb": 0.0,
            "tov": 0.0,
            "opp_fgm": 0.0,
            "opp_fga": 0.0,
            "opp_fg3m": 0.0,
            "opp_fg3a": 0.0,
            "opp_fta": 0.0,
            "opp_orb": 0.0,
            "opp_drb": 0.0,
            "opp_tov": 0.0,
        }
        for t in team_slugs
    }
    game_nets: Dict[str, List[float]] = {t: [] for t in team_slugs}

    ordered = games_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    for row in ordered.itertuples(index=False):
        p_avg = max(60.0, 0.5 * (float(row.home_poss_est) + float(row.away_poss_est)))
        for side, opp, t_slug, o_slug in (
            ("home", "away", row.home_team, row.away_team),
            ("away", "home", row.away_team, row.home_team),
        ):
            d = acc[t_slug]
            pts = float(getattr(row, f"{side}_score"))
            opts = float(getattr(row, f"{opp}_score"))
            d["gp"] += 1.0
            d["pts"] += pts
            d["opp_pts"] += opts
            d["poss"] += p_avg
            for stat in ("fgm", "fga", "fg3m", "fg3a", "fta", "orb", "drb", "tov"):
                d[stat] += float(getattr(row, f"{side}_{stat}"))
                d[f"opp_{stat}"] += float(getattr(row, f"{opp}_{stat}"))
            game_nets[t_slug].append(100.0 * (pts - opts) / p_avg)

    out: Dict[str, Dict[str, float]] = {}
    for i, t in enumerate(team_slugs):
        d = acc[t]
        poss = max(1.0, d["poss"])
        gp = max(1.0, d["gp"])
        raw_ortg = 100.0 * d["pts"] / poss
        raw_drtg = 100.0 * d["opp_pts"] / poss
        adj_ortg = league_ortg + float(off_eff[i])
        adj_drtg = league_ortg + float(def_eff[i])

        fg3a = d["fg3a"]
        raw_fg3 = d["fg3m"] / fg3a if fg3a > 0 else 0.365
        # Empirical Bayes shrinkage toward league 0.365 (prior weight = 300 3PA)
        shrunk_fg3 = (d["fg3m"] + 300.0 * 0.365) / (fg3a + 300.0)

        recent = game_nets[t][-10:]
        last10_net = float(np.mean(recent)) if recent else (adj_ortg - adj_drtg)

        raw_gp = int(d["gp"])
        pts_for_t, pts_ag_t = float(d["pts"]), float(d["opp_pts"])
        wins_t = sum(1 for n in game_nets[t] if n > 0.0)
        raw_wp = wins_t / float(raw_gp) if raw_gp > 0 else 0.5
        if raw_gp > 0 and pts_for_t > 0.0 and pts_ag_t > 0.0:
            pyth_wp = 1.0 / (1.0 + float(np.exp(-np.clip(13.91 * np.log(pts_for_t / pts_ag_t), -30.0, 30.0))))
        else:
            pyth_wp = 0.5
        close_win_luck = (float(raw_gp) / (float(raw_gp) + 15.0)) * (raw_wp - pyth_wp)

        out[t] = {
            "adj_ortg": round(adj_ortg, 2),
            "adj_drtg": round(adj_drtg, 2),
            "adj_net": round(adj_ortg - adj_drtg, 2),
            "raw_ortg": round(raw_ortg, 2),
            "raw_drtg": round(raw_drtg, 2),
            "raw_net": round(raw_ortg - raw_drtg, 2),
            "pace": round(poss / gp, 2),
            "last10_net": round(last10_net, 2),
            "close_win_luck": round(close_win_luck, 5),
            "fg3_pct": round(raw_fg3, 4),
            "pre_3p_pct": round(shrunk_fg3, 4),
            "efg_pct": round((d["fgm"] + 0.5 * d["fg3m"]) / max(1.0, d["fga"]), 4),
            "tov_pct": round(d["tov"] / poss, 4),
            "orb_pct": round(d["orb"] / max(1.0, d["orb"] + d["opp_drb"]), 4),
            "ftr": round(d["fta"] / max(1.0, d["fga"]), 4),
            "opp_efg_pct": round((d["opp_fgm"] + 0.5 * d["opp_fg3m"]) / max(1.0, d["opp_fga"]), 4),
            "opp_tov_pct": round(d["opp_tov"] / poss, 4),
            "opp_orb_pct": round(d["opp_orb"] / max(1.0, d["opp_orb"] + d["drb"]), 4),
            "opp_ftr": round(d["opp_fta"] / max(1.0, d["opp_fga"]), 4),
        }
    return out


def compute_player_rosters(
    pbox_df: pd.DataFrame,
    injuries_by_team: Dict[str, List[Dict[str, Any]]],
    team_paces: Dict[str, float],
    team_adj_nets: Dict[str, float],
) -> Dict[str, Dict[str, Any]]:
    """Build per-team player BPM/PAR rosters overlaid with live ESPN injury reports."""
    team_slugs = all_team_slugs()
    rosters: Dict[str, List[Dict[str, Any]]] = {t: [] for t in team_slugs}

    if not pbox_df.empty:
        active = pbox_df[(~pbox_df["did_not_play"]) & (pbox_df["minutes"] > 0)].copy()
        if not active.empty:
            active = active.sort_values(["game_date", "game_id"])
            latest_team = active.groupby("player_id")["team_id"].last().to_dict()
            latest_name = active.groupby("player_id")["player_name"].last().to_dict()
            latest_pos = active.groupby("player_id")["position"].last().to_dict()

            agg = active.groupby("player_id", as_index=False).agg(
                gp=("game_id", "nunique"),
                total_min=("minutes", "sum"),
                pts=("pts", "sum"),
                orb=("orb", "sum"),
                drb=("drb", "sum"),
                ast=("ast", "sum"),
                stl=("stl", "sum"),
                blk=("blk", "sum"),
                tov=("tov", "sum"),
                pf=("pf", "sum"),
                fga=("fga", "sum"),
                fta=("fta", "sum"),
                fg3m=("fg3m", "sum"),
                plus_minus=("plus_minus", "sum"),
            )

            # Per-36 box-score impact index shrunk toward replacement (-2.0) by sample minutes
            mins = np.maximum(agg["total_min"].to_numpy(dtype=float), 1.0)
            scale36 = 36.0 / mins
            raw_score = (
                0.86 * (agg["pts"] * scale36)
                + 0.72 * (agg["orb"] * scale36)
                + 0.30 * (agg["drb"] * scale36)
                + 0.65 * (agg["ast"] * scale36)
                + 1.35 * (agg["stl"] * scale36)
                + 0.90 * (agg["blk"] * scale36)
                + 0.30 * (agg["fg3m"] * scale36)
                - 0.72 * (agg["fga"] * scale36)
                - 0.34 * (agg["fta"] * scale36)
                - 1.15 * (agg["tov"] * scale36)
                - 0.25 * (agg["pf"] * scale36)
                + 0.14 * (agg["plus_minus"] * scale36)
            )
            # Center using minute-weighted league average so avg NBA rotation player ~= 0.0
            league_mean = float(np.average(raw_score, weights=mins))
            centered = (raw_score - league_mean) * 0.72
            shrink = mins / (mins + 240.0)
            bpm_shrunk = np.clip(centered * shrink + (-1.5) * (1.0 - shrink), -6.5, 11.5)
            agg["bpm_pit"] = bpm_shrunk

            for row in agg.itertuples(index=False):
                pid = str(row.player_id)
                tid = latest_team.get(pid)
                if tid not in rosters:
                    continue
                gp = int(row.gp)
                mpg = float(row.total_min) / max(1, gp)
                pace = team_paces.get(tid, 99.5)
                bpm = float(row.bpm_pit)
                par_pts = max(0.0, (bpm - (-2.0)) * (mpg / 48.0) * (pace / 100.0))

                rosters[tid].append(
                    {
                        "player_id": pid,
                        "name": str(latest_name.get(pid) or pid),
                        "team_id": tid,
                        "position": str(latest_pos.get(pid) or ""),
                        "mpg": round(mpg, 1),
                        "gp": gp,
                        "bpm_pit": round(bpm, 2),
                        "par_pts": round(par_pts, 2),
                        "injury_status": "Active",
                        "injury_note": None,
                    }
                )

    out: Dict[str, Dict[str, Any]] = {}
    for tid in team_slugs:
        roster = rosters[tid]
        by_id = {p["player_id"]: p for p in roster if p["player_id"]}
        by_name = {p["name"].lower(): p for p in roster if p["name"]}

        for inj in injuries_by_team.get(tid, []):
            pid = str(inj.get("player_id") or "").strip()
            pname = str(inj.get("name") or "").strip()
            status = str(inj.get("injury_status") or "Questionable")
            note = inj.get("injury_note")
            matched = (by_id.get(pid) if pid else None) or (by_name.get(pname.lower()) if pname else None)
            if matched is not None:
                matched["injury_status"] = status
                matched["injury_note"] = note
            elif pname:
                entry = {
                    "player_id": pid or f"{tid}_inj_{len(roster)}",
                    "name": pname,
                    "team_id": tid,
                    "position": str(inj.get("position") or ""),
                    "mpg": 0.0,
                    "gp": 0,
                    "bpm_pit": 0.0,
                    "par_pts": 1.0,
                    "injury_status": status,
                    "injury_note": note,
                }
                roster.append(entry)
                by_name[pname.lower()] = entry

        roster.sort(key=lambda r: (r["par_pts"], r["mpg"], r["gp"]), reverse=True)
        # Keep top 15 rotation/injured players per team
        trimmed = [p for p in roster if p["gp"] >= 1 or p["injury_status"] != "Active"][:15]

        total_par = sum(max(0.0, float(p["par_pts"])) for p in trimmed)
        missing_par = sum(
            max(0.0, float(p["par_pts"])) * INJURY_WEIGHTS.get(p["injury_status"], 0.0)
            for p in trimmed
        )
        active_par = max(0.0, total_par - missing_par)

        # Playoff top-8 net estimate blends team adj_net with top-8 minute-weighted BPM concentration
        top8 = [p for p in trimmed if p["gp"] >= 3][:8]
        if top8:
            top8_bpm_sum = sum(float(p["bpm_pit"]) * min(40.0, max(12.0, float(p["mpg"]))) / 48.0 for p in top8)
            playoff_top8_net = 0.65 * team_adj_nets.get(tid, 0.0) + 0.35 * (top8_bpm_sum * 2.2)
        else:
            playoff_top8_net = team_adj_nets.get(tid, 0.0) * 0.92

        out[tid] = {
            "roster": trimmed,
            "active_par": round(active_par, 2),
            "missing_par": round(missing_par, 2),
            "playoff_top8_net": round(playoff_top8_net, 2),
        }

    return out


def build_upcoming_schedules(sched_df: pd.DataFrame, max_games: int = 10) -> Dict[str, List[Dict[str, Any]]]:
    """Return each team's next `max_games` unplayed regular-season games."""
    upcoming: Dict[str, List[Dict[str, Any]]] = {t: [] for t in all_team_slugs()}
    if sched_df.empty:
        return upcoming

    rem = sched_df[~sched_df["completed"].astype(bool)].sort_values(["game_date", "game_id"])
    for row in rem.itertuples(index=False):
        h, a = str(row.home_team), str(row.away_team)
        if h in upcoming and len(upcoming[h]) < max_games:
            upcoming[h].append(
                {
                    "game_id": str(row.game_id),
                    "game_date": str(row.game_date),
                    "opponent": a,
                    "is_home": True,
                    "is_neutral": bool(row.is_neutral),
                }
            )
        if a in upcoming and len(upcoming[a]) < max_games:
            upcoming[a].append(
                {
                    "game_id": str(row.game_id),
                    "game_date": str(row.game_date),
                    "opponent": h,
                    "is_home": False,
                    "is_neutral": bool(row.is_neutral),
                }
            )
    return upcoming


def run_daily_collect(
    season: int = 2027,
    *,
    refresh_sdv: bool = False,
    freeze_pretip: bool = False,
    date_str: Optional[str] = None,
    raw_dir: Path = RAW_DATA_DIR,
    snapshots_root: Path = SNAPSHOTS_DIR,
    local_stats_path: Path = LOCAL_TEAM_STATS_PATH,
) -> Dict[str, Any]:
    """Run full daily NBA data collection and write snapshots + `local_team_stats.json`."""
    export_team_map()
    session = requests.Session()
    season_snap_dir = snapshots_root / str(int(season))
    season_snap_dir.mkdir(parents=True, exist_ok=True)

    target_date = str(date_str)[:10] if date_str else current_nba_date_et()
    injuries_payload = fetch_injuries(season=season, session=session)
    standings_payload = fetch_standings(season=season, session=session)
    scoreboard_payload = fetch_scoreboard(target_date, session=session)

    yesterday_sb: Dict[str, Any] = {}
    try:
        y_date = (date.fromisoformat(target_date) - timedelta(days=1)).strftime("%Y-%m-%d")
        yesterday_sb = fetch_scoreboard(y_date, timeout=10, session=session)
    except Exception as exc:
        logger.debug("Skipping yesterday scoreboard lookup: %s", exc)

    inj_path = _write_json_atomic(injuries_payload, season_snap_dir / "latest_injuries.json")
    st_path = _write_json_atomic(standings_payload, season_snap_dir / "latest_standings.json")
    sb_path = _write_json_atomic(scoreboard_payload, season_snap_dir / "latest_scoreboard.json")

    enrichment_path: Optional[Path] = None
    enrichment_payload: Optional[Dict[str, Any]] = None
    try:
        dest_enr = season_snap_dir / "latest_slate_enrichment.json"
        enrichment_payload = fetch_slate_enrichment(
            scoreboard_payload,
            session=session,
            season=season,
            output_path=dest_enr,
            league_injuries=injuries_payload["teams"],
        )
        enrichment_path = dest_enr
        logger.info(
            "Enriched %d/%d slate games -> %s",
            enrichment_payload.get("ok_count", 0),
            enrichment_payload.get("games_count", 0),
            dest_enr.name,
        )
    except Exception as exc:
        logger.warning("Skipping live slate enrichment refresh: %s", exc)

    bpi_path: Optional[Path] = None
    try:
        from pipelines.shared.espn_bpi import fetch_espn_bpi

        bpi_payload = fetch_espn_bpi(season=season, session=session)
        bpi_path = _write_json_atomic(bpi_payload, season_snap_dir / "latest_espn_bpi.json")
        logger.info("Refreshed ESPN BPI snapshot for %d teams", bpi_payload.get("team_count", 0))
    except Exception as exc:
        logger.warning("Skipping live ESPN BPI refresh (preserving existing snapshot if any): %s", exc)

    games_s, pbox_s, sched_s = _load_season_frames(season, raw_dir=raw_dir, refresh_sdv=refresh_sdv)

    tmap = load_team_map()
    team_slugs = all_team_slugs()
    eff_map = compute_ridge_efficiency(games_s, team_slugs)
    paces = {t: eff_map[t]["pace"] for t in team_slugs}
    adj_nets = {t: eff_map[t]["adj_net"] for t in team_slugs}
    rosters_map = compute_player_rosters(pbox_s, injuries_payload["teams"], paces, adj_nets)
    upcoming_map = build_upcoming_schedules(sched_s, max_games=10)
    recent_dates_map = _collect_recent_game_dates(games_s, team_slugs, [yesterday_sb, scoreboard_payload])

    # Overlay exact v2..v7b PIT team scalars when canonical history Parquet exists
    v2_map: Dict[str, Dict[str, Any]] = {}
    v3_teams: Dict[str, Dict[str, Any]] = {}
    v4_teams: Dict[str, Dict[str, Any]] = {}
    v5_teams: Dict[str, Dict[str, Any]] = {}
    v5b_teams: Dict[str, Dict[str, Any]] = {}
    v7a_teams: Dict[str, Dict[str, Any]] = {}
    v7b_teams: Dict[str, Dict[str, Any]] = {}
    league_baselines: Dict[str, float] = {}
    context_baselines: Dict[str, float] = {}
    ff_baselines: Dict[str, float] = {}
    thesis_weights: Dict[str, Any] = {}
    exporters_ok: List[str] = []

    canon_games_path = raw_dir / "canonical_games.parquet"
    canon_pbox_path = raw_dir / "canonical_player_box.parquet"
    if canon_games_path.is_file() and canon_pbox_path.is_file():
        all_games = pd.read_parquet(canon_games_path)
        all_pbox = pd.read_parquet(canon_pbox_path)

        try:
            from ml.features_pit import export_latest_team_v2_snapshot

            v2_map = export_latest_team_v2_snapshot(
                all_games, all_pbox, int(season), injuries_by_team=injuries_payload["teams"]
            )
            exporters_ok.append("v2")
            logger.info("Computed v2 PIT snapshot scalars for %d teams", len(v2_map))
        except Exception as exc:
            logger.warning("Skipping v2 PIT exporter: %s", exc)

        try:
            from ml.shot_quality_pit import export_latest_team_shot_quality

            v3_snap = export_latest_team_shot_quality(
                int(season), games_df=all_games, cache_path=raw_dir / "pit_shot_quality.parquet"
            )
            v3_teams = v3_snap.get("teams") or {}
            league_baselines = dict(v3_snap.get("league_baselines") or {})
            exporters_ok.append("v3")
            logger.info("Computed v3 spatial shot-quality scalars for %d teams", len(v3_teams))
        except Exception as exc:
            logger.warning("Skipping v3 shot-quality exporter: %s", exc)

        try:
            from ml.stint_rapm_pit import export_latest_team_stint_rapm

            v4_teams = export_latest_team_stint_rapm(
                int(season),
                games_df=all_games,
                player_box_df=all_pbox,
                injuries_by_team=injuries_payload["teams"],
                raw_dir=raw_dir,
            )
            exporters_ok.append("v4")
            logger.info("Computed v4 5v5 stint-RAPM scalars for %d teams", len(v4_teams))
        except Exception as exc:
            logger.warning("Skipping v4 stint-RAPM exporter: %s", exc)

        try:
            from ml.injury_role_model import export_latest_team_injury_roles

            v5_teams = export_latest_team_injury_roles(
                int(season),
                injuries_by_team=injuries_payload["teams"],
                games_df=all_games,
                player_box_df=all_pbox,
            )
            exporters_ok.append("v5")
            logger.info("Computed v5 role-aware injury scalars for %d teams", len(v5_teams))
        except Exception as exc:
            logger.warning("Skipping v5 injury-role exporter: %s", exc)

        try:
            from ml.nba_context_pit import export_latest_team_context

            v5b_snap = export_latest_team_context(int(season), games_df=all_games, raw_dir=raw_dir)
            v5b_teams = v5b_snap.get("teams") or {}
            context_baselines = dict(v5b_snap.get("league_baselines") or {})
            exporters_ok.append("v5b")
            logger.info("Computed v5b schedule/play-style context scalars for %d teams", len(v5b_teams))
        except Exception as exc:
            logger.warning("Skipping v5b context exporter: %s", exc)

        try:
            from ml.darko_rapm_pit import export_latest_team_darko_240

            v7a_teams = export_latest_team_darko_240(
                int(season), games_df=all_games, player_box_df=all_pbox,
                injuries_by_team=injuries_payload["teams"], raw_dir=raw_dir,
            )
            exporters_ok.append("v7a")
            logger.info("Computed v7a DARKO 240-min replacement scalars for %d teams", len(v7a_teams))
        except Exception as exc:
            logger.warning("Skipping v7a DARKO exporter: %s", exc)

        try:
            from ml.four_factors_skill_pit import export_latest_team_four_factors_v7

            v7b_snap = export_latest_team_four_factors_v7(
                int(season), games_df=all_games, player_box_df=all_pbox,
                raw_dir=raw_dir, injuries_by_team=injuries_payload["teams"],
            )
            v7b_teams = v7b_snap.get("teams") or {}
            ff_baselines = dict(v7b_snap.get("league_baselines") or {})
            thesis_weights = dict(v7b_snap.get("thesis_lm_mov_weights") or {})
            exporters_ok.append("v7b")
            logger.info("Computed v7b Four-Factors Skill-MOV scalars for %d teams", len(v7b_teams))
        except Exception as exc:
            logger.warning("Skipping v7b Four-Factors exporter: %s", exc)

    standings_teams = standings_payload["teams"]
    now_iso = _utc_now_iso()
    as_of_date = str(games_s["game_date"].max()) if not games_s.empty else now_iso[:10]

    teams_stats: Dict[str, Dict[str, Any]] = {}
    for tid in team_slugs:
        meta = tmap[tid]
        st = standings_teams.get(tid, {})
        eff = eff_map[tid]
        rost = rosters_map[tid]
        entry: Dict[str, Any] = {
            "team_id": tid,
            "espn_id": meta["espn_id"],
            "name": meta["name"],
            "short": meta["short"],
            "abbr": meta["abbr"],
            "conf": meta["conf"],
            "div": meta["div"],
            "color": meta["color"],
            "wins": int(st.get("wins", 0)),
            "losses": int(st.get("losses", 0)),
            "conf_rank": int(st.get("conf_rank", 0)),
            "games_behind": float(st.get("games_behind", 0.0)),
            "streak": str(st.get("streak", "")),
            "ppg": float(st.get("ppg", 0.0)),
            "opp_ppg": float(st.get("opp_ppg", 0.0)),
            "point_diff": float(st.get("point_diff", 0.0)),
            **eff,
            "playoff_top8_net": rost["playoff_top8_net"],
            "active_par": rost["active_par"],
            "missing_par": rost["missing_par"],
            "roster": rost["roster"],
            "upcoming_schedule": upcoming_map[tid],
        }
        v2 = v2_map.get(tid, {})
        if v2:
            for k, val in v2.items():
                if k in ("wins", "losses"):
                    continue
                if k == "roster" and not val:
                    continue
                entry[k] = val
        for k, val in (v3_teams.get(tid) or {}).items():
            entry[k] = val
        for k, val in (v4_teams.get(tid) or {}).items():
            if k in ("roster", "gp"):
                continue
            entry[k] = val
        for k, val in (v5_teams.get(tid) or {}).items():
            if k == "roster":
                continue
            entry[k] = val
        for k, val in (v5b_teams.get(tid) or {}).items():
            entry[k] = val
        v7a = v7a_teams.get(tid) or {}
        if v7a:
            for k, val in v7a.items():
                if k not in ("roster", "replacement_bench", "gp", "is_b2b"):
                    entry[k] = val
            d_rost = sorted(
                (r for r in (v7a.get("roster") or []) if float(r.get("base_mpg", 0.0)) >= 6.0),
                key=lambda r: (float(r.get("darko_net", 0.0)), float(r.get("base_mpg", 0.0))),
                reverse=True,
            )
            top7_w = (40.0, 38.0, 36.0, 33.0, 31.0, 24.0, 20.0)
            entry["ms_top7_orapm"] = round(
                sum((top7_w[idx7] / 48.0) * float(r.get("darko_orapm", 0.0)) for idx7, r in enumerate(d_rost[:7]))
                * (float(entry.get("pace", 100.0)) / 100.0),
                4,
            )
        v7b = v7b_teams.get(tid) or {}
        if v7b:
            for k, val in v7b.items():
                entry[k] = val
            lg_ft = float(ff_baselines.get("lg_ft", 0.78))
            entry["off_orb_pct"] = v7b.get("orb_off", entry.get("orb_pct", 0.255))
            entry["def_orb_allowed_pct"] = v7b.get("opp_orb_def", entry.get("opp_orb_pct", 0.255))
            entry["off_ftf"] = round(float(v7b.get("ftr_off", 0.26)) * lg_ft, 6)
            entry["def_ftf_allowed"] = round(float(v7b.get("opp_ftr_def", 0.26)) * lg_ft, 6)
            entry["ff_factors"] = {
                k: v7b.get(k) for k in ("ff_efg_pts100", "ff_tov_pts100", "ff_orb_pts100", "ff_ftf_pts100", "ff_skill_mov", "mov_ff_luck_resid")
            }
        # Ensure `last_game_date` & `recent_game_dates` reflect completed yesterday/SDV games
        rec_dates = sorted(
            {d for d in (recent_dates_map.get(tid) or []) + ([entry.get("last_game_date")] if entry.get("last_game_date") else []) if d}
        )[-6:]
        entry["recent_game_dates"] = rec_dates
        if rec_dates:
            entry["last_game_date"] = rec_dates[-1]
        teams_stats[tid] = entry

    local_payload: Dict[str, Any] = {
        "schema_version": 2,
        "season": int(season),
        "as_of_date": as_of_date,
        "updated_at": now_iso,
        "source": "sportsdataverse_espn_nba",
        "exporters_applied": exporters_ok,
        "games_processed": int(len(games_s)),
        "team_count": len(teams_stats),
        "league_baselines": league_baselines,
        "context_league_baselines": context_baselines,
        "four_factors_baselines": ff_baselines,
        "thesis_lm_mov_weights": thesis_weights,
        "teams": teams_stats,
    }
    stats_path = _write_json_atomic(local_payload, local_stats_path)

    pretip_res: Optional[Dict[str, Any]] = None
    if freeze_pretip:
        try:
            from pipelines.steam_monitor import run_steam_snapshot

            run_steam_snapshot(season=season, snapshots_dir=season_snap_dir, append_history=True, session=session)
        except Exception as exc:
            logger.warning("Pre-tip Kalshi snapshot warning (continuing with existing/DK odds): %s", exc)
        pretip_res = freeze_pretip_slate(
            season=season,
            slate_date=target_date,
            scoreboard_payload=scoreboard_payload,
            enrichment_payload=enrichment_payload,
            snapshots_root=snapshots_root,
        )
        logger.info(
            "Pre-tip freeze complete (%s): %d games (%d updated, %d locked preserved)",
            pretip_res["date"],
            pretip_res["games_count"],
            pretip_res["updated_count"],
            pretip_res["preserved_locked_count"],
        )

    return {
        "season": int(season),
        "date": target_date,
        "as_of_date": as_of_date,
        "games_processed": int(len(games_s)),
        "teams_count": len(teams_stats),
        "exporters_applied": exporters_ok,
        "injuries_total": int(injuries_payload["total_injuries"]),
        "scoreboard_games": int(scoreboard_payload["games_count"]),
        "pretip_frozen_games": int(pretip_res["games_count"]) if pretip_res else 0,
        "paths": {
            "injuries": str(inj_path),
            "standings": str(st_path),
            "scoreboard": str(sb_path),
            "slate_enrichment": str(enrichment_path) if enrichment_path is not None else None,
            "espn_bpi": str(bpi_path) if bpi_path is not None else None,
            "local_team_stats": str(stats_path),
            "pretip": pretip_res["path"] if pretip_res else None,
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Collect daily NBA standings, injuries, and team stats.")
    parser.add_argument("--season", type=int, default=2027, help="Target NBA season year (default: 2027)")
    parser.add_argument("--refresh-sdv", action="store_true", help="Force re-download of season SDV Parquet files")
    parser.add_argument("--freeze-pretip", action="store_true", help="Freeze immutable pre-tip slate JSON for today")
    parser.add_argument("--date", default=None, help="Optional NBA slate date YYYY-MM-DD (default: today US/Eastern)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = run_daily_collect(
        season=args.season,
        refresh_sdv=args.refresh_sdv,
        freeze_pretip=args.freeze_pretip,
        date_str=args.date,
    )
    print(
        f"Daily collect complete (season={summary['season']}, date={summary['date']}, as_of={summary['as_of_date']}): "
        f"{summary['teams_count']} teams, {summary['games_processed']} YTD games, "
        f"{summary['injuries_total']} injuries, {summary['scoreboard_games']} scoreboard games"
        + (f", pretip_frozen={summary['pretip_frozen_games']}" if args.freeze_pretip else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
