"""PIT v2..v8 & 1H/1Q team scalar exporter orchestration for `pipelines/collect_daily.py`.

Runs all zero-leakage point-in-time exporters (`v2`, `v3`, `v4`, `v5`, `v5b`, `v7a`, `v7b`,
`v8a` seeding leverage, `v8b` trade-turnover cosine DRtg + departed DARKO, `v8c` lineup
splits, and `1h_1q` first-half / first-quarter splits) and merges per-team scalars cleanly
into `data/local_team_stats.json` while keeping `collect_daily.py` modular and < 780 lines.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

logger = logging.getLogger(__name__)

_V8A_SKIP_KEYS = frozenset({"conf", "conf_rank", "wins", "losses", "gp", "win_pct"})
_V8C_SKIP_KEYS = frozenset({
    "gp", "wins", "losses", "is_b2b", "rest_days", "missing_par", "active_par",
    "adj_net", "adj_ortg", "adj_drtg", "pace", "roster", "live_tov_rate",
})


def run_pit_exporters(
    season: int,
    *,
    injuries_by_team: Dict[str, List[Dict[str, Any]]],
    raw_dir: Path,
) -> Dict[str, Any]:
    """Run all available PIT team exporters (v2..v8c + 1H/1Q) from canonical Parquets."""
    bundle: Dict[str, Any] = {
        "v2_map": {},
        "v3_teams": {},
        "v4_teams": {},
        "v5_teams": {},
        "v5b_teams": {},
        "v7a_teams": {},
        "v7b_teams": {},
        "v8a_teams": {},
        "v8b_teams": {},
        "v8c_teams": {},
        "fh_teams": {},
        "league_baselines": {},
        "context_baselines": {},
        "ff_baselines": {},
        "thesis_weights": {},
        "splits_v8_baselines": {},
        "first_half_baselines": {},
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
        from ml.features_pit import export_latest_team_v2_snapshot

        bundle["v2_map"] = export_latest_team_v2_snapshot(
            all_games, all_pbox, int(season), injuries_by_team=injuries_by_team
        )
        exporters_ok.append("v2")
        logger.info("Computed v2 PIT snapshot scalars for %d teams", len(bundle["v2_map"]))
    except Exception as exc:
        logger.warning("Skipping v2 PIT exporter: %s", exc)

    try:
        from ml.shot_quality_pit import export_latest_team_shot_quality

        v3_snap = export_latest_team_shot_quality(
            int(season), games_df=all_games, cache_path=raw_dir / "pit_shot_quality.parquet"
        )
        bundle["v3_teams"] = v3_snap.get("teams") or {}
        bundle["league_baselines"] = dict(v3_snap.get("league_baselines") or {})
        exporters_ok.append("v3")
        logger.info("Computed v3 spatial shot-quality scalars for %d teams", len(bundle["v3_teams"]))
    except Exception as exc:
        logger.warning("Skipping v3 shot-quality exporter: %s", exc)

    try:
        from ml.stint_rapm_pit import export_latest_team_stint_rapm

        bundle["v4_teams"] = export_latest_team_stint_rapm(
            int(season), games_df=all_games, player_box_df=all_pbox,
            injuries_by_team=injuries_by_team, raw_dir=raw_dir,
        )
        exporters_ok.append("v4")
        logger.info("Computed v4 5v5 stint-RAPM scalars for %d teams", len(bundle["v4_teams"]))
    except Exception as exc:
        logger.warning("Skipping v4 stint-RAPM exporter: %s", exc)

    try:
        from ml.injury_role_model import export_latest_team_injury_roles

        bundle["v5_teams"] = export_latest_team_injury_roles(
            int(season), injuries_by_team=injuries_by_team, games_df=all_games, player_box_df=all_pbox
        )
        exporters_ok.append("v5")
        logger.info("Computed v5 role-aware injury scalars for %d teams", len(bundle["v5_teams"]))
    except Exception as exc:
        logger.warning("Skipping v5 injury-role exporter: %s", exc)

    try:
        from ml.nba_context_pit import export_latest_team_context

        v5b_snap = export_latest_team_context(int(season), games_df=all_games, raw_dir=raw_dir)
        bundle["v5b_teams"] = v5b_snap.get("teams") or {}
        bundle["context_baselines"] = dict(v5b_snap.get("league_baselines") or {})
        exporters_ok.append("v5b")
        logger.info("Computed v5b schedule/play-style context scalars for %d teams", len(bundle["v5b_teams"]))
    except Exception as exc:
        logger.warning("Skipping v5b context exporter: %s", exc)

    try:
        from ml.darko_rapm_pit import export_latest_team_darko_240

        bundle["v7a_teams"] = export_latest_team_darko_240(
            int(season), games_df=all_games, player_box_df=all_pbox,
            injuries_by_team=injuries_by_team, raw_dir=raw_dir,
        )
        exporters_ok.append("v7a")
        logger.info("Computed v7a DARKO 240-min replacement scalars for %d teams", len(bundle["v7a_teams"]))
    except Exception as exc:
        logger.warning("Skipping v7a DARKO exporter: %s", exc)

    try:
        from ml.four_factors_skill_pit import export_latest_team_four_factors_v7

        v7b_snap = export_latest_team_four_factors_v7(
            int(season), games_df=all_games, player_box_df=all_pbox,
            raw_dir=raw_dir, injuries_by_team=injuries_by_team,
        )
        bundle["v7b_teams"] = v7b_snap.get("teams") or {}
        bundle["ff_baselines"] = dict(v7b_snap.get("league_baselines") or {})
        bundle["thesis_weights"] = dict(v7b_snap.get("thesis_lm_mov_weights") or {})
        exporters_ok.append("v7b")
        logger.info("Computed v7b Four-Factors Skill-MOV scalars for %d teams", len(bundle["v7b_teams"]))
    except Exception as exc:
        logger.warning("Skipping v7b Four-Factors exporter: %s", exc)

    try:
        from ml.seeding_leverage_pit import export_latest_team_seeding_v8

        bundle["v8a_teams"] = export_latest_team_seeding_v8(int(season), all_games, all_pbox)
        exporters_ok.append("v8a")
        logger.info("Computed v8a seeding-leverage scalars for %d teams", len(bundle["v8a_teams"]))
    except Exception as exc:
        logger.warning("Skipping v8a seeding-leverage exporter: %s", exc)

    try:
        from ml.trade_turnover_pit import export_latest_team_turnover_v8

        v8b_snap = export_latest_team_turnover_v8(
            int(season), games_df=all_games, player_box_df=all_pbox, raw_dir=raw_dir
        )
        bundle["v8b_teams"] = v8b_snap.get("teams") or {}
        exporters_ok.append("v8b")
        logger.info("Computed v8b trade-turnover DRtg scalars for %d teams", len(bundle["v8b_teams"]))
    except Exception as exc:
        logger.warning("Skipping v8b trade-turnover exporter: %s", exc)

    try:
        from ml.lineup_splits_pit import export_latest_team_splits_v8

        v8c_snap = export_latest_team_splits_v8(
            int(season), games_df=all_games, player_box_df=all_pbox,
            raw_dir=raw_dir, injuries_by_team=injuries_by_team,
        )
        bundle["v8c_teams"] = v8c_snap.get("teams") or {}
        bundle["splits_v8_baselines"] = dict(v8c_snap.get("league_baselines") or {})
        exporters_ok.append("v8c")
        logger.info("Computed v8c lineup-splits scalars for %d teams", len(bundle["v8c_teams"]))
    except Exception as exc:
        logger.warning("Skipping v8c lineup-splits exporter: %s", exc)

    try:
        from ml.first_half_model import export_latest_team_first_half

        fh_snap = export_latest_team_first_half(int(season), raw_dir=raw_dir, games_df=all_games)
        bundle["fh_teams"] = fh_snap.get("teams") or {}
        bundle["first_half_baselines"] = dict(fh_snap.get("league_baselines") or {})
        exporters_ok.append("1h_1q")
        logger.info("Computed 1H/1Q period-split scalars for %d teams", len(bundle["fh_teams"]))
    except Exception as exc:
        logger.warning("Skipping 1H/1Q period-split exporter: %s", exc)

    return bundle


def merge_pit_team_scalars(
    entry: Dict[str, Any], tid: str, bundle: Dict[str, Any]
) -> None:
    """Merge v2..v8c & 1H/1Q exported scalars onto a single team entry in-place."""
    v2 = bundle["v2_map"].get(tid, {})
    if v2:
        for k, val in v2.items():
            if k in ("wins", "losses") or (k == "roster" and not val):
                continue
            entry[k] = val
    for k, val in (bundle["v3_teams"].get(tid) or {}).items():
        entry[k] = val
    for k, val in (bundle["v4_teams"].get(tid) or {}).items():
        if k not in ("roster", "gp"):
            entry[k] = val
    for k, val in (bundle["v5_teams"].get(tid) or {}).items():
        if k != "roster":
            entry[k] = val
    for k, val in (bundle["v5b_teams"].get(tid) or {}).items():
        entry[k] = val

    v7a = bundle["v7a_teams"].get(tid) or {}
    if v7a:
        for k, val in v7a.items():
            if k not in ("roster", "replacement_bench", "gp", "is_b2b"):
                entry[k] = val
        d_raw = list(v7a.get("roster") or [])
        d_rost = sorted(
            (r for r in d_raw if float(r.get("base_mpg", 0.0)) >= 6.0),
            key=lambda r: (float(r.get("darko_net", 0.0)), float(r.get("base_mpg", 0.0))),
            reverse=True,
        )
        top7_w = (40.0, 38.0, 36.0, 33.0, 31.0, 24.0, 20.0)
        entry["ms_top7_orapm"] = round(
            sum((top7_w[i7] / 48.0) * float(r.get("darko_orapm", 0.0)) for i7, r in enumerate(d_rost[:7]))
            * (float(entry.get("pace", 100.0)) / 100.0),
            4,
        )
        # Shrink short-sample live roster BPM/PAR toward 3-year Kalman DARKO prior
        if d_raw and isinstance(entry.get("roster"), list) and entry["roster"]:
            d_by_id = {str(r.get("player_id") or "").strip(): r for r in d_raw if r.get("player_id")}
            d_by_name = {str(r.get("name") or "").strip().lower(): r for r in d_raw if r.get("name")}
            inj_w = {"Active": 0.0, "Probable": 0.10, "Questionable": 0.35, "Doubtful": 0.75, "Out": 1.0}
            pace_sc = float(entry.get("pace", 99.5)) / 100.0
            eff_pars: List[float] = []
            tot_par, miss_par = 0.0, 0.0
            for p in entry["roster"]:
                if not isinstance(p, dict):
                    continue
                pid_s = str(p.get("player_id") or "").strip()
                pnm_s = str(p.get("name") or "").strip().lower()
                dm = (d_by_id.get(pid_s) if pid_s else None) or (d_by_name.get(pnm_s) if pnm_s else None)
                gp_p = int(p.get("gp", 0) or 0)
                mpg_p = float(p.get("mpg", 0.0) or 0.0)
                bpm_p = float(p.get("bpm_pit", 0.0) or 0.0)
                if dm is not None:
                    d_net = float(dm.get("darko_net", bpm_p))
                    d_mpg = float(dm.get("base_mpg", mpg_p) or 0.0)
                    w_darko = 18.0 / (float(gp_p) + 18.0)
                    bpm_blend = (1.0 - w_darko) * bpm_p + w_darko * d_net
                    mpg_eff = mpg_p if (gp_p >= 3 and mpg_p > 0.0) else (d_mpg if d_mpg > 0.0 else mpg_p)
                    par_new = max(0.0, (bpm_blend - (-4.0)) * (mpg_eff / 48.0) * pace_sc)
                    p["bpm_pit"] = round(bpm_blend, 2)
                    p["par_pts"] = round(par_new, 2)
                    if mpg_p <= 0.0 and mpg_eff > 0.0:
                        p["mpg"] = round(mpg_eff, 1)
                par_v = max(0.0, float(p.get("par_pts", 0.0) or 0.0))
                w_st = inj_w.get(str(p.get("injury_status") or "Active"), 0.0)
                tot_par += par_v
                miss_par += par_v * w_st
                eff_pars.append(par_v * (1.0 - w_st))
            entry["roster"].sort(key=lambda r: (float(r.get("par_pts", 0.0)), float(r.get("mpg", 0.0))), reverse=True)
            eff_pars.sort(reverse=True)
            entry["active_par"] = round(max(0.0, tot_par - miss_par), 2)
            entry["missing_par"] = round(miss_par, 2)
            entry["top3_par"] = round(sum(eff_pars[:3]), 2)
            entry["top2_par"] = round(sum(eff_pars[:2]), 2)
            entry["best_par"] = round(eff_pars[0] if eff_pars else 0.0, 2)

    v7b = bundle["v7b_teams"].get(tid) or {}
    if v7b:
        for k, val in v7b.items():
            entry[k] = val
        lg_ft = float(bundle["ff_baselines"].get("lg_ft", 0.78))
        entry["off_orb_pct"] = v7b.get("orb_off", entry.get("orb_pct", 0.255))
        entry["def_orb_allowed_pct"] = v7b.get("opp_orb_def", entry.get("opp_orb_pct", 0.255))
        entry["off_ftf"] = round(float(v7b.get("ftr_off", 0.26)) * lg_ft, 6)
        entry["def_ftf_allowed"] = round(float(v7b.get("opp_ftr_def", 0.26)) * lg_ft, 6)
        entry["ff_factors"] = {
            k: v7b.get(k)
            for k in ("ff_efg_pts100", "ff_tov_pts100", "ff_orb_pts100", "ff_ftf_pts100", "ff_skill_mov", "mov_ff_luck_resid")
        }

    for k, val in (bundle["v8a_teams"].get(tid) or {}).items():
        if k not in _V8A_SKIP_KEYS:
            entry[k] = val
    for k, val in (bundle["v8b_teams"].get(tid) or {}).items():
        entry[k] = val
    for k, val in (bundle["v8c_teams"].get(tid) or {}).items():
        if k not in _V8C_SKIP_KEYS:
            entry[k] = val
    for k, val in (bundle["fh_teams"].get(tid) or {}).items():
        entry[k] = val
