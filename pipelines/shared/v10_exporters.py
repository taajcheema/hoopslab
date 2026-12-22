"""HoopsLab v10 PIT exporters (qSQ, 2H Halftime, Totals O/U) & live Props/Tracking refresh.

Runs zero-leakage point-in-time v10 exporters from canonical Parquet caches and
fault-tolerantly refreshes live DraftKings Player-Props Oracle (`latest_player_props.json`)
and NBA Tracking qSQ (`latest_nba_tracking_qsq.json`) snapshots without clobbering
existing snapshots on network timeouts.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

_QSQ_SKIP_KEYS = frozenset({"has_pbp", "rest_days", "is_b2b", "last_game_date"})


def _write_json_atomic(payload: Dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    tmp_path.replace(dest)
    return dest


def run_v10_pit_exporters(
    season: int,
    *,
    raw_dir: Path,
) -> Dict[str, Any]:
    """Run v10 PIT team exporters (`qsq_v10`, `2h_v1`, `totals_v10`) from canonical Parquets."""
    bundle: Dict[str, Any] = {
        "qsq_teams": {},
        "qsq_baselines": {},
        "sh_teams": {},
        "sh_baselines": {},
        "totals_teams": {},
        "totals_baselines": {},
        "totals_referees": {},
        "exporters_ok": [],
    }
    canon_games_path = raw_dir / "canonical_games.parquet"
    canon_pbox_path = raw_dir / "canonical_player_box.parquet"
    if not (canon_games_path.is_file() and canon_pbox_path.is_file()):
        return bundle

    all_games = pd.read_parquet(canon_games_path)
    all_pbox = pd.read_parquet(canon_pbox_path)
    exporters_ok: List[str] = bundle["exporters_ok"]

    try:
        from ml.qsq_shot_quality_pit import export_latest_team_qsq_v10

        qsq_snap = export_latest_team_qsq_v10(int(season), games_df=all_games, raw_dir=raw_dir)
        bundle["qsq_teams"] = qsq_snap.get("teams") or {}
        bundle["qsq_baselines"] = dict(qsq_snap.get("league_baselines") or {})
        exporters_ok.append("qsq_v10")
        logger.info("Computed v10 2nd-Gen qSQ & Circadian scalars for %d teams", len(bundle["qsq_teams"]))
    except Exception as exc:
        logger.warning("Skipping qsq_v10 exporter: %s", exc)

    try:
        from ml.second_half_model import export_latest_team_second_half

        sh_snap = export_latest_team_second_half(
            int(season), raw_dir=raw_dir, games_df=all_games, pbox_df=all_pbox
        )
        bundle["sh_teams"] = sh_snap.get("teams") or {}
        bundle["sh_baselines"] = dict(sh_snap.get("league_baselines") or {})
        exporters_ok.append("2h_v1")
        logger.info("Computed v10 2H Halftime scalars for %d teams", len(bundle["sh_teams"]))
    except Exception as exc:
        logger.warning("Skipping 2h_v1 exporter: %s", exc)

    try:
        from ml.totals_model import export_latest_team_totals_v10

        tot_snap = export_latest_team_totals_v10(
            int(season), games_df=all_games, raw_dir=raw_dir, player_box_df=all_pbox
        )
        bundle["totals_teams"] = tot_snap.get("teams") or {}
        bundle["totals_baselines"] = dict(tot_snap.get("league_baselines") or {})
        bundle["totals_referees"] = dict(tot_snap.get("referees") or {})
        exporters_ok.append("totals_v10")
        logger.info(
            "Computed v10 Totals O/U scalars for %d teams (%d refs)",
            len(bundle["totals_teams"]),
            len(bundle["totals_referees"]),
        )
    except Exception as exc:
        logger.warning("Skipping totals_v10 exporter: %s", exc)

    return bundle


def merge_v10_team_scalars(
    entry: Dict[str, Any], tid: str, v10_bundle: Dict[str, Any]
) -> None:
    """Merge v10 qSQ, 2H Halftime & nested `totals_v10` scalars onto a team entry in-place."""
    qsq = (v10_bundle.get("qsq_teams") or {}).get(tid) or {}
    if qsq:
        entry["qsq_has_pbp"] = bool(qsq.get("has_pbp", False))
        for k, val in qsq.items():
            if k not in _QSQ_SKIP_KEYS:
                entry[k] = val

    sh = (v10_bundle.get("sh_teams") or {}).get(tid) or {}
    for k, val in sh.items():
        entry[k] = val

    tot = (v10_bundle.get("totals_teams") or {}).get(tid) or {}
    if tot:
        entry["totals_v10"] = dict(tot)


def refresh_v10_live_snapshots(
    season: int,
    *,
    scoreboard_payload: Dict[str, Any],
    local_payload: Dict[str, Any],
    injuries_by_team: Dict[str, List[Dict[str, Any]]],
    season_snap_dir: Path,
    raw_dir: Path,
    session: Optional[requests.Session] = None,
) -> Dict[str, Optional[str]]:
    """Fault-tolerantly refresh `latest_player_props.json` & `latest_nba_tracking_qsq.json`."""
    props_dest = season_snap_dir / "latest_player_props.json"
    qsq_dest = season_snap_dir / "latest_nba_tracking_qsq.json"
    out_paths: Dict[str, Optional[str]] = {
        "player_props": str(props_dest) if props_dest.is_file() else None,
        "nba_tracking_qsq": str(qsq_dest) if qsq_dest.is_file() else None,
    }

    try:
        from pipelines.shared.espn_player_props import fetch_slate_player_props

        pbox_path = raw_dir / "canonical_player_box.parquet"
        props_res = fetch_slate_player_props(
            scoreboard_payload,
            local_payload,
            player_box_path=pbox_path if pbox_path.is_file() else None,
            live_injuries=injuries_by_team,
            season=int(season),
            output_path=props_dest,
            write_file=False,
            timeout=12,
            session=session,
        )
        ok_cnt = int(props_res.get("ok_count", 0) or 0) if isinstance(props_res, dict) else 0
        if isinstance(props_res, dict) and (ok_cnt > 0 or not props_dest.is_file()):
            _write_json_atomic(props_res, props_dest)
            out_paths["player_props"] = str(props_dest)
            logger.info(
                "Refreshed DraftKings Player-Props Oracle (%d/%d games, %d props, %d soft scratches)",
                ok_cnt,
                int(props_res.get("games_count", 0) or 0),
                int(props_res.get("total_deduped_props", 0) or 0),
                int(props_res.get("soft_scratches_count", 0) or 0),
            )
        else:
            logger.warning("Player-Props refresh returned 0 ok games; preserving existing %s", props_dest.name)
    except Exception as exc:
        logger.warning("Skipping Player-Props Oracle refresh (preserving existing snapshot): %s", exc)

    try:
        from pipelines.shared.nba_tracking_qsq import fetch_nba_tracking_qsq

        existing_live = 0
        if qsq_dest.is_file():
            try:
                old_doc = json.loads(qsq_dest.read_text(encoding="utf-8"))
                existing_live = int(old_doc.get("live_tracking_teams", 0) or 0)
            except Exception:
                existing_live = 0

        qsq_res = fetch_nba_tracking_qsq(
            season=int(season), timeout=6.0, retries=1, session=session, include_pbp_qsq=True
        )
        t_cnt = int(qsq_res.get("team_count", 0) or 0) if isinstance(qsq_res, dict) else 0
        fresh_live = int(qsq_res.get("live_tracking_teams", 0) or 0) if isinstance(qsq_res, dict) else 0
        if isinstance(qsq_res, dict) and t_cnt >= 30 and (fresh_live >= existing_live or not qsq_dest.is_file()):
            _write_json_atomic(qsq_res, qsq_dest)
            out_paths["nba_tracking_qsq"] = str(qsq_dest)
            logger.info(
                "Refreshed NBA Tracking qSQ snapshot (%d teams, live_tracking=%d, source=%s)",
                t_cnt,
                fresh_live,
                qsq_res.get("source"),
            )
        else:
            logger.warning("NBA Tracking qSQ refresh degraded; preserving existing %s", qsq_dest.name)
    except Exception as exc:
        logger.warning("Skipping NBA Tracking qSQ refresh (preserving existing snapshot): %s", exc)

    return out_paths
