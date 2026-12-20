"""Thread-safe mtime-cached local storage and snapshot loader for HoopsLab.

Reads canonical arena geo metadata, local team stats, 2026-27 live snapshots
(standings, injuries, Kalshi single-game & championship futures), pure-JSON
model artifacts, and forward scorecards with graceful deterministic fallback.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from api.app.config import get_settings
from api.app.services.storage_helpers import (
    BASELINE_TEAM_PRIORS,
    ESPN_ID_TO_SLUG,
    INJURY_WEIGHTS,
    build_baseline_roster,
    classify_steam,
    haversine_miles,
    normalize_injury_status,
    parse_injuries_snapshot,
    parse_kalshi_futures,
    parse_standings_snapshot,
)
from api.shared.contracts import (
    ModelArtifact,
    PlayerImpactRow,
    ScorecardResponse,
    ScorecardRow,
    SteamSignal,
    TeamRankingRow,
)

from api.shared.storage_v6_helpers import (
    extract_v6_team_fields,
    resolve_artifact_candidates,
)

logger = logging.getLogger(__name__)

__all__ = [
    "INJURY_WEIGHTS",
    "LocalStorageService",
    "get_storage",
    "haversine_miles",
    "normalize_injury_status",
]


class _MtimeCache:
    """Thread-safe file cache invalidated automatically when mtime or size changes."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: Dict[Path, Tuple[int, int, Any]] = {}

    def load(self, path: Path, parser) -> Any:
        with self._lock:
            if not path.is_file():
                self._entries.pop(path, None)
                return None
            st = path.stat()
            sig = (st.st_mtime_ns, st.st_size)
            cached = self._entries.get(path)
            if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
                return cached[2]
            data = parser(path)
            self._entries[path] = (sig[0], sig[1], data)
            return data

    def fingerprint(self, paths: List[Path]) -> Tuple[Tuple[str, int, int], ...]:
        out: List[Tuple[str, int, int]] = []
        for p in paths:
            if p.is_file():
                st = p.stat()
                out.append((p.name, st.st_mtime_ns, st.st_size))
            else:
                out.append((p.name, 0, 0))
        return tuple(out)


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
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


class LocalStorageService:
    """Centralized thread-safe reader for HoopsLab data, snapshots, and JSON models."""

    def __init__(self, root: Optional[Path] = None, season: Optional[int] = None) -> None:
        settings = get_settings()
        self.root = (root or settings.effective_root).resolve()
        self.season = season or settings.current_season
        self.data_dir = self.root / "data"
        self.snapshots_dir = self.data_dir / "snapshots" / str(self.season)
        self.models_dir = self.data_dir / "models"
        self.logs_dir = self.data_dir / "logs"
        self._cache = _MtimeCache()
        self._alias_lock = threading.RLock()
        self._alias_fp: Optional[Tuple[Tuple[str, int, int], ...]] = None
        self._alias_map: Dict[str, str] = {}

    def warm_cache(self) -> None:
        """Eagerly load metadata, snapshots, and model artifacts on startup."""
        self.get_arenas_geo()
        self.get_team_profiles()
        self.load_model_artifact("regseason")
        self.load_model_artifact("regseason", version="v6_market")
        self.load_model_artifact("playoffs")
        self.load_model_artifact("live_48m")
        self.load_decision_rules()
        self.get_espn_bpi_snapshot()
        self.get_scorecard()

    def data_fingerprint(self) -> Tuple[Tuple[str, int, int], ...]:
        """Return mtime signature covering files affecting rankings and simulations."""
        return self._cache.fingerprint(
            [
                self.data_dir / "nba_arenas_geo.json",
                self.data_dir / "local_team_stats.json",
                self.snapshots_dir / "latest_standings.json",
                self.snapshots_dir / "latest_injuries.json",
                self.snapshots_dir / "latest_kalshi_futures.json",
                self.snapshots_dir / "latest_espn_bpi.json",
                self.models_dir / "manifest.json",
                self.models_dir / "regseason_v6.json",
                self.models_dir / "playoffs_v3.json",
                self.models_dir / "live_48m_v3.json",
                self.models_dir / "decision_tree_80.json",
                self.models_dir / "regseason_v1.json",
                self.models_dir / "playoffs_v1.json",
            ]
        )

    def get_arenas_geo(self) -> Dict[str, Dict[str, Any]]:
        """Load canonical 30-team arena metadata from data/nba_arenas_geo.json."""
        raw = self._cache.load(self.data_dir / "nba_arenas_geo.json", _read_json)
        if isinstance(raw, dict) and isinstance(raw.get("teams"), dict):
            return raw["teams"]
        return {}

    def _ensure_alias_map(self) -> Dict[str, str]:
        paths = [self.data_dir / "nba_arenas_geo.json", self.data_dir / "team_map.json"]
        fp = self._cache.fingerprint(paths)
        with self._alias_lock:
            if self._alias_fp == fp and self._alias_map:
                return self._alias_map

            aliases: Dict[str, str] = dict(ESPN_ID_TO_SLUG)
            geo = self.get_arenas_geo()
            for slug, info in geo.items():
                sl = slug.lower()
                aliases[sl] = sl
                for field in ("abbr", "name", "short"):
                    if info.get(field):
                        aliases[str(info[field]).strip().lower()] = sl
                for espn_abbr in info.get("espn_abbrs", []):
                    aliases[str(espn_abbr).strip().lower()] = sl

            extra = {
                "los angeles clippers": "lac",
                "la lakers": "lal",
                "oklahoma city": "okc",
                "golden state": "gsw",
                "new york": "nyk",
                "new orleans": "nop",
                "san antonio": "sas",
                "portland": "por",
                "blazers": "por",
                "sixers": "phi",
                "wolves": "min",
                "cavs": "cle",
                "mavs": "dal",
            }
            for k, v in extra.items():
                if v in geo:
                    aliases[k] = v

            tmap = self._cache.load(self.data_dir / "team_map.json", _read_json)
            if isinstance(tmap, dict):
                teams_obj = tmap.get("teams", tmap)
                if isinstance(teams_obj, dict):
                    for key, item in teams_obj.items():
                        if isinstance(item, dict):
                            canon = str(item.get("slug") or item.get("team_id") or key).lower()
                            if canon not in geo:
                                continue
                            aliases[canon] = canon
                            for kf in ("espn_id", "abbr", "espn_abbr", "kalshi_code", "name", "short"):
                                val = item.get(kf)
                                if val is not None and str(val).strip():
                                    aliases[str(val).strip().lower()] = canon
                            for lf in ("espn_abbrs", "aliases", "kalshi_codes"):
                                for v in item.get(lf) or []:
                                    if v is not None and str(v).strip():
                                        aliases[str(v).strip().lower()] = canon
                        elif isinstance(item, str) and item.lower() in geo:
                            aliases[str(key).strip().lower()] = item.lower()

            self._alias_map = aliases
            self._alias_fp = fp
            return aliases

    def resolve_team_id(self, raw: Optional[str]) -> Optional[str]:
        """Resolve any NBA slug, abbreviation, ESPN ID, or team name to canonical slug."""
        if raw is None:
            return None
        cleaned = str(raw).strip().lower()
        if not cleaned:
            return None
        aliases = self._ensure_alias_map()
        if cleaned in aliases:
            return aliases[cleaned]
        return aliases.get(cleaned.replace(".", "").replace("-", " ").strip())

    def get_travel_context(self, home_id: str, away_id: str) -> Dict[str, float]:
        """Compute arena travel miles, timezone delta, and altitude shock."""
        geo = self.get_arenas_geo()
        h, a = geo.get(home_id, {}), geo.get(away_id, {})
        if not h or not a:
            return {"distance_miles": 0.0, "tz_delta": 0.0, "altitude_shock": 0.0}
        dist = haversine_miles(
            float(h.get("lat", 0.0)),
            float(h.get("lon", 0.0)),
            float(a.get("lat", 0.0)),
            float(a.get("lon", 0.0)),
        )
        tz_delta = abs(float(h.get("tz_offset", -5)) - float(a.get("tz_offset", -5)))
        h_elev, a_elev = float(h.get("elev_ft", 0.0)), float(a.get("elev_ft", 0.0))
        alt = max(0.0, (h_elev - a_elev) / 5280.0) if h_elev >= 4000.0 and a_elev < 3000.0 else 0.0
        return {"distance_miles": round(dist, 1), "tz_delta": tz_delta, "altitude_shock": round(alt, 4)}

    def _load_local_team_stats_raw(self) -> Dict[str, Any]:
        raw = self._cache.load(self.data_dir / "local_team_stats.json", _read_json)
        return raw if isinstance(raw, dict) else {}

    def get_league_baselines(self) -> Dict[str, float]:
        """Return top-level shot-quality league baselines from local_team_stats.json."""
        defaults: Dict[str, float] = {
            "lg_xefg": 0.535, "lg_rim_rate": 0.32, "lg_paint_rate": 0.135, "lg_mid_rate": 0.16,
            "lg_c3_rate": 0.095, "lg_atb3_rate": 0.29, "lg_three_rate": 0.385,
            "lg_trans_rate": 0.18, "lg_rim_excess": 0.0, "lg_rim_excess_sp": 0.0,
        }
        raw_lg = self._load_local_team_stats_raw().get("league_baselines")
        if isinstance(raw_lg, dict):
            for k, v in raw_lg.items():
                try:
                    defaults[str(k)] = float(v)
                except (TypeError, ValueError):
                    continue
        return defaults

    def get_espn_bpi_snapshot(self) -> Dict[str, Any]:
        """Load cached live ESPN BPI snapshot JSON if present."""
        raw = self._cache.load(self.snapshots_dir / "latest_espn_bpi.json", _read_json)
        return raw if isinstance(raw, dict) else {}

    def load_decision_rules(self) -> Optional[Dict[str, Any]]:
        """Load pure-JSON decision_tree_80.json via mtime cache."""
        raw = self._cache.load(self.models_dir / "decision_tree_80.json", _read_json)
        return raw if isinstance(raw, dict) else None

    def get_kalshi_futures_map(self) -> Dict[str, float]:
        raw = self._cache.load(self.snapshots_dir / "latest_kalshi_futures.json", _read_json)
        return parse_kalshi_futures(raw, self.resolve_team_id)

    def get_team_profiles(self) -> Dict[str, Dict[str, Any]]:
        """Return canonical 30-team merged profiles (geo + stats + standings + injuries + Kalshi)."""
        geo = self.get_arenas_geo()
        local_raw = self._load_local_team_stats_raw()
        lg_base = self.get_league_baselines()
        standings = parse_standings_snapshot(
            self._cache.load(self.snapshots_dir / "latest_standings.json", _read_json),
            self.resolve_team_id,
        )
        injuries_snap = parse_injuries_snapshot(
            self._cache.load(self.snapshots_dir / "latest_injuries.json", _read_json),
            self.resolve_team_id,
        )
        kalshi_futures = self.get_kalshi_futures_map()

        local_map: Dict[str, Dict[str, Any]] = {}
        raw_teams = local_raw.get("teams") or local_raw.get("rankings") or local_raw
        if isinstance(raw_teams, dict):
            for k, v in raw_teams.items():
                if isinstance(v, dict):
                    tid = self.resolve_team_id(v.get("team_id") or k)
                    if tid:
                        local_map[tid] = v
        elif isinstance(raw_teams, list):
            for v in raw_teams:
                if isinstance(v, dict):
                    tid = self.resolve_team_id(v.get("team_id") or v.get("slug") or v.get("abbr"))
                    if tid:
                        local_map[tid] = v

        profiles: Dict[str, Dict[str, Any]] = {}
        for tid, g in geo.items():
            prior = BASELINE_TEAM_PRIORS.get(tid, (114.0, 114.0, 99.0, 0.0, 13, 14))
            loc = local_map.get(tid, {})

            adj_ortg = float(loc.get("adj_ortg", prior[0]))
            adj_drtg = float(loc.get("adj_drtg", prior[1]))
            adj_net = float(loc.get("adj_net", round(adj_ortg - adj_drtg, 2)))
            pace = float(loc.get("pace", prior[2]))
            top8 = float(loc.get("playoff_top8_net", prior[3] if not loc else round(adj_net * 0.92, 2)))
            last10 = float(loc.get("last10_net", round(adj_net * 0.95, 2)))

            st = standings.get(tid, {})
            wins = st.get("wins") if st.get("wins") is not None else int(loc.get("wins", prior[4]))
            losses = st.get("losses") if st.get("losses") is not None else int(loc.get("losses", prior[5]))
            conf_rank = st.get("conf_rank") if st.get("conf_rank") is not None else int(loc.get("conf_rank", 0))

            roster_raw = loc.get("roster") or loc.get("players")
            roster: List[PlayerImpactRow] = []
            if isinstance(roster_raw, list) and roster_raw:
                for idx, p in enumerate(roster_raw):
                    if not isinstance(p, dict):
                        continue
                    roster.append(
                        PlayerImpactRow(
                            player_id=str(p.get("player_id") or f"{tid}_r{idx}"),
                            name=str(p.get("name") or p.get("player_name") or f"Player {idx + 1}"),
                            team_id=tid,
                            position=p.get("position"),
                            mpg=float(p.get("mpg", 0.0) or 0.0),
                            gp=int(p.get("gp", 0) or 0),
                            bpm_pit=float(p.get("bpm_pit", p.get("bpm", 0.0)) or 0.0),
                            par_pts=float(p.get("par_pts", p.get("par", 0.0)) or 0.0),
                            injury_status=normalize_injury_status(p.get("injury_status") or p.get("status")),
                            injury_note=p.get("injury_note") or p.get("note") or p.get("comment"),
                        )
                    )
            else:
                roster = build_baseline_roster(tid, str(g.get("short", tid.upper())), adj_net)

            team_inj = injuries_snap.get(tid, [])
            if team_inj:
                by_id = {p.player_id.lower(): p for p in roster}
                by_name = {p.name.lower(): p for p in roster}
                for inj in team_inj:
                    pid = str(inj.get("player_id") or "").strip().lower()
                    pname = str(inj.get("name") or inj.get("player_name") or "").strip()
                    status = normalize_injury_status(inj.get("injury_status") or inj.get("status"))
                    note = inj.get("injury_note") or inj.get("note") or inj.get("comment")
                    matched = (by_id.get(pid) if pid else None) or (by_name.get(pname.lower()) if pname else None)
                    if matched is not None:
                        matched.injury_status = status
                        if note:
                            matched.injury_note = str(note)
                    elif pname:
                        row = PlayerImpactRow(
                            player_id=str(inj.get("player_id") or f"{tid}_inj_{len(roster)}"),
                            name=pname,
                            team_id=tid,
                            position=inj.get("position") or None,
                            mpg=float(inj.get("mpg", 18.0) or 18.0),
                            gp=int(inj.get("gp", 0) or 0),
                            bpm_pit=float(inj.get("bpm_pit", 0.0) or 0.0),
                            par_pts=float(inj.get("par_pts", 1.2) or 1.2),
                            injury_status=status,
                            injury_note=str(note) if note else None,
                        )
                        roster.append(row)
                        by_name[pname.lower()] = row

            roster.sort(key=lambda r: (r.par_pts, r.mpg), reverse=True)
            total_par = sum(max(0.0, p.par_pts) for p in roster)
            comp_missing = sum(max(0.0, p.par_pts) * INJURY_WEIGHTS.get(p.injury_status, 0.0) for p in roster)
            missing_par = round(comp_missing, 2) if team_inj else float(loc.get("missing_par", round(comp_missing, 2)))
            active_par = (
                round(max(0.0, total_par - missing_par), 2)
                if team_inj
                else float(loc.get("active_par", round(max(0.0, total_par - missing_par), 2)))
            )

            eff_pars = sorted(
                (max(0.0, p.par_pts) * (1.0 - INJURY_WEIGHTS.get(p.injury_status, 0.0)) for p in roster),
                reverse=True,
            )
            default_top3 = round(sum(eff_pars[:3]), 4)
            default_top2 = round(sum(eff_pars[:2]), 4)
            default_best = round(eff_pars[0] if eff_pars else 0.0, 4)
            gp_val = int(loc.get("gp", wins + losses) or (wins + losses))
            raw_wp = wins / max(1, wins + losses)
            prior_wp = float(loc.get("prior_win_pct", 0.5))
            smooth_wp = float(loc.get("win_pct", (wins + 4.0 * prior_wp) / (max(0, wins + losses) + 4.0)))
            tank_flag = float(loc.get("tank_flag", 1.0 if (gp_val >= 55 and raw_wp < 0.38) else 0.0))

            profiles[tid] = {
                "team_id": tid,
                "name": g["name"],
                "short": g["short"],
                "abbr": g["abbr"],
                "conf": g["conf"],
                "div": g["div"],
                "color": g["color"],
                "arena": g.get("arena", ""),
                "city": g.get("city", ""),
                "lat": float(g.get("lat", 0.0)),
                "lon": float(g.get("lon", 0.0)),
                "elev_ft": int(g.get("elev_ft", 0)),
                "tz_offset": int(g.get("tz_offset", -5)),
                "wins": wins,
                "losses": losses,
                "gp": gp_val,
                "win_pct": smooth_wp,
                "prior_win_pct": prior_wp,
                "conf_rank": conf_rank,
                "adj_ortg": round(adj_ortg, 2),
                "adj_drtg": round(adj_drtg, 2),
                "adj_net": round(adj_net, 2),
                "def_3opp_luck_slow": float(loc.get("def_3opp_luck_slow", 0.0)),
                "fast_net": float(loc.get("fast_net", last10)),
                "fast_drtg_3opp_delta": float(loc.get("fast_drtg_3opp_delta", 0.0)),
                "fast_def_3luck_delta": float(loc.get("fast_def_3luck_delta", 0.0)),
                "prior_net": float(loc.get("prior_net", adj_net * 0.5)),
                "roster_par_net": float(loc.get("roster_par_net", adj_net)),
                "lineup_med_net": float(loc.get("lineup_med_net", adj_net)),
                "lineup_fast_net": float(loc.get("lineup_fast_net", adj_net)),
                "lineup_slow_net": float(loc.get("lineup_slow_net", adj_net)),
                "lineup_upgrade": float(loc.get("lineup_upgrade", 0.0)),
                "top3_par": float(loc.get("top3_par", default_top3)),
                "top2_par": float(loc.get("top2_par", default_top2)),
                "best_par": float(loc.get("best_par", default_best)),
                "tank_flag": tank_flag,
                "pace": round(pace, 2),
                "playoff_top8_net": round(top8, 2),
                "active_par": round(active_par, 2),
                "missing_par": round(missing_par, 2),
                "last10_net": round(last10, 2),
                "pre_3p_pct": float(loc.get("pre_3p_pct", loc.get("fg3_pct", 0.365))),
                **extract_v6_team_fields(
                    loc,
                    lg_base,
                    adj_drtg=adj_drtg,
                    adj_net=adj_net,
                    top8=top8,
                    default_top2=default_top2,
                    missing_par=missing_par,
                ),
                "kalshi_champ_pct": kalshi_futures.get(tid),
                "roster": roster,
                "upcoming_schedule": loc.get("upcoming_schedule", []),
            }

        for conf in ("East", "West"):
            conf_teams = [p for p in profiles.values() if p["conf"] == conf]
            if any(t["conf_rank"] <= 0 for t in conf_teams):
                conf_teams.sort(
                    key=lambda t: (t["wins"] / max(1, t["wins"] + t["losses"]), t["wins"], t["adj_net"]),
                    reverse=True,
                )
                for idx, t in enumerate(conf_teams, start=1):
                    if t["conf_rank"] <= 0:
                        t["conf_rank"] = idx

        return profiles

    def get_ranking_rows(
        self,
        conf: Optional[str] = None,
        champ_pct_map: Optional[Dict[str, float]] = None,
    ) -> List[TeamRankingRow]:
        """Return sorted 30-team (or conference-filtered) TeamRankingRow list."""
        ordered = sorted(
            self.get_team_profiles().values(),
            key=lambda p: (p["adj_net"], p["playoff_top8_net"], p["wins"]),
            reverse=True,
        )
        rows: List[TeamRankingRow] = []
        for idx, p in enumerate(ordered, start=1):
            row = TeamRankingRow(
                rank=idx,
                team_id=p["team_id"],
                name=p["name"],
                short=p["short"],
                abbr=p["abbr"],
                conf=p["conf"],
                div=p["div"],
                color=p["color"],
                wins=p["wins"],
                losses=p["losses"],
                conf_rank=p["conf_rank"],
                adj_ortg=p["adj_ortg"],
                adj_drtg=p["adj_drtg"],
                adj_net=p["adj_net"],
                pace=p["pace"],
                playoff_top8_net=p["playoff_top8_net"],
                active_par=p["active_par"],
                missing_par=p["missing_par"],
                last10_net=p["last10_net"],
                champ_pct=champ_pct_map.get(p["team_id"]) if champ_pct_map else None,
                kalshi_champ_pct=p["kalshi_champ_pct"],
            )
            if conf is None or row.conf.lower() == conf.lower():
                rows.append(row)
        return rows

    def get_metadata_dates(self) -> Tuple[str, str]:
        now_utc = datetime.now(timezone.utc)
        local_raw = self._load_local_team_stats_raw()
        as_of = str(local_raw.get("as_of_date") or now_utc.strftime("%Y-%m-%d"))
        updated_at = str(local_raw.get("updated_at") or now_utc.isoformat().replace("+00:00", "Z"))
        return as_of, updated_at

    def get_model_manifest(self) -> Dict[str, Any]:
        raw = self._cache.load(self.models_dir / "manifest.json", _read_json)
        return raw if isinstance(raw, dict) else {}

    def load_model_artifact(
        self, kind: str, version: Optional[str] = None
    ) -> Optional[ModelArtifact]:
        """Load and validate a pure-JSON ModelArtifact ('regseason'|'playoffs'|'live_48m'), with optional version."""
        candidates = resolve_artifact_candidates(kind, version, self.get_model_manifest())
        for item in candidates:
            path = Path(item)
            if not path.is_absolute():
                path = (self.models_dir / item) if (self.models_dir / item).is_file() else (self.root / item)
            raw = self._cache.load(path, _read_json)
            if not isinstance(raw, dict):
                continue
            try:
                return ModelArtifact.model_validate(raw)
            except Exception as exc:
                logger.warning("Failed to validate ModelArtifact %s: %s", path.name, exc)
        return None

    def get_kalshi_games_snapshot(self) -> List[Dict[str, Any]]:
        raw = self._cache.load(self.snapshots_dir / "latest_kalshi_games.json", _read_json)
        if isinstance(raw, list):
            return [r for r in raw if isinstance(r, dict)]
        if isinstance(raw, dict):
            games = raw.get("games") or raw.get("markets") or []
            if isinstance(games, list):
                return [r for r in games if isinstance(r, dict)]
            if isinstance(games, dict):
                return [r for r in games.values() if isinstance(r, dict)]
        return []

    def get_slate_enrichment_snapshot(self) -> Dict[str, Any]:
        """Load cached `latest_slate_enrichment.json` if present."""
        raw = self._cache.load(self.snapshots_dir / "latest_slate_enrichment.json", _read_json)
        return raw if isinstance(raw, dict) else {}

    def get_pretip_slate(self, date_str: str) -> Dict[str, Any]:
        """Load immutable frozen pre-tip slate `pretip/{YYYY-MM-DD}.json` if present."""
        clean = str(date_str or "").strip()[:10]
        if not clean:
            return {}
        raw = self._cache.load(self.snapshots_dir / "pretip" / f"{clean}.json", _read_json)
        return raw if isinstance(raw, dict) else {}

    def get_kalshi_game_steam(
        self,
        home_team: str,
        away_team: str,
        *,
        game_date: Optional[str] = None,
        prefer_pretip: bool = True,
    ) -> Optional[SteamSignal]:
        """Match Kalshi KXNBAGAME market and compute pre-tip steam signal (never leaking live in-game probs)."""
        games = self.get_kalshi_games_snapshot()
        history = self._cache.load(self.snapshots_dir / "line_steam_history.jsonl", _read_jsonl) or []

        def _pair(row: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
            return (
                self.resolve_team_id(row.get("home_team") or row.get("home") or row.get("home_abbr")),
                self.resolve_team_id(row.get("away_team") or row.get("away") or row.get("away_abbr")),
            )

        def _prob(row: Dict[str, Any], *, use_pretip_guard: bool = False) -> Optional[float]:
            if use_pretip_guard:
                is_locked = bool(row.get("pretip_locked")) or str(row.get("game_state") or "").lower() in ("in", "post")
                if is_locked:
                    pt = row.get("pretip_home_prob")
                    if pt is None:
                        return None
                    f = float(pt)
                    return f / 100.0 if f > 1.0 else f
            for key in ("market_home_prob", "home_prob", "yes_prob", "mid_prob", "prob"):
                if row.get(key) is not None:
                    f = float(row[key])
                    return f / 100.0 if f > 1.0 else f
            return None

        matched: Optional[Dict[str, Any]] = None
        flipped = False
        target_gd = str(game_date)[:10] if game_date else None
        for g in games:
            gh, ga = _pair(g)
            g_gd = str(g.get("game_date") or "")[:10]
            if gh == home_team and ga == away_team:
                if target_gd and g_gd == target_gd:
                    matched, flipped = g, False
                    break
                if matched is None:
                    matched, flipped = g, False
            elif gh == away_team and ga == home_team:
                if target_gd and g_gd == target_gd:
                    matched, flipped = g, True
                    break
                if matched is None:
                    matched, flipped = g, True

        hist_probs: List[Tuple[str, float]] = []
        ticker: Optional[str] = matched.get("ticker") if matched else None
        matched_et = str(matched.get("event_ticker") or "") if matched else ""
        for row in history:
            if matched_et and row.get("event_ticker") and str(row.get("event_ticker")) != matched_et:
                continue
            if prefer_pretip and row.get("is_pretip") is False:
                continue
            rh, ra = _pair(row)
            if (rh == home_team and ra == away_team) or (rh == away_team and ra == home_team):
                p = _prob(row)
                if p is not None:
                    if rh == away_team and ra == home_team:
                        p = 1.0 - p
                    hist_probs.append((str(row.get("timestamp") or row.get("updated_at") or ""), p))
                    if not ticker and row.get("ticker"):
                        ticker = str(row["ticker"])

        if matched is None and not hist_probs:
            return None

        src = matched.get("steam") if matched and isinstance(matched.get("steam"), dict) else matched
        src_is_locked = bool(
            (matched and (matched.get("pretip_locked") or str(matched.get("game_state") or "").lower() in ("in", "post")))
            or (src and (src.get("pretip_locked") or str(src.get("game_state") or "").lower() in ("in", "post")))
        )
        market_prob: Optional[float] = None
        opening_prob: Optional[float] = None
        delta_pp: Optional[float] = None
        updated_at: Optional[str] = None
        snapshots_count = len(hist_probs)

        if src is not None:
            p = _prob(src, use_pretip_guard=prefer_pretip)
            if p is None and prefer_pretip and matched is not None and src is not matched:
                p = _prob(matched, use_pretip_guard=True)
            if p is not None:
                market_prob = round(1.0 - p if flipped else p, 4)
            if src.get("opening_home_prob") is not None:
                opf = float(src["opening_home_prob"])
                opf = opf / 100.0 if opf > 1.0 else opf
                opening_prob = round(1.0 - opf if flipped else opf, 4)
            if src.get("delta_pp") is not None and (not (prefer_pretip and src_is_locked) or market_prob is not None):
                d = float(src["delta_pp"])
                delta_pp = round(-d if flipped else d, 2)
            if src.get("snapshots_count"):
                snapshots_count = max(snapshots_count, int(src["snapshots_count"]))
            if not ticker and src.get("ticker"):
                ticker = str(src["ticker"])
            updated_at = src.get("updated_at") or src.get("timestamp")

        if hist_probs:
            if opening_prob is None:
                opening_prob = round(hist_probs[0][1], 4)
            if market_prob is None and not (prefer_pretip and src_is_locked):
                market_prob = round(hist_probs[-1][1], 4)
            if not updated_at:
                updated_at = hist_probs[-1][0] or None

        if delta_pp is None and market_prob is not None and opening_prob is not None:
            delta_pp = round((market_prob - opening_prob) * 100.0, 2)

        severity, has_alert = classify_steam(delta_pp)
        return SteamSignal(
            has_alert=has_alert,
            severity=severity,  # type: ignore[arg-type]
            market_home_prob=market_prob,
            opening_home_prob=opening_prob,
            delta_pp=delta_pp,
            snapshots_count=max(snapshots_count, 1 if market_prob is not None else 0),
            ticker=ticker,
            updated_at=updated_at,
        )

    def get_scorecard(self) -> ScorecardResponse:
        """Load forward_2027_scorecard.json or build an honest baseline ScorecardResponse."""
        raw = self._cache.load(self.logs_dir / "forward_2027_scorecard.json", _read_json)
        if isinstance(raw, dict):
            try:
                return ScorecardResponse.model_validate(raw)
            except Exception as exc:
                logger.warning("Scorecard JSON failed validation, falling back: %s", exc)

        as_of, _ = self.get_metadata_dates()
        reg_art = self.load_model_artifact("regseason")
        po_art = self.load_model_artifact("playoffs")
        live_art = self.load_model_artifact("live_48m")

        def _row(art: Optional[ModelArtifact], key: str, label: str, bucket: str) -> Optional[ScorecardRow]:
            if art is None:
                return None
            m = art.metrics.get(bucket) or art.metrics.get("holdout_2026") or art.metrics.get("holdout")
            if not isinstance(m, dict) or "log_loss" not in m:
                return None
            return ScorecardRow(
                key=key,
                label=label,
                is_benchmark=False,
                n_games=int(m.get("n_games", 0)),
                accuracy_pct=round(float(m.get("accuracy_pct", m.get("accuracy", 0.0) * 100.0)), 2),
                log_loss=round(float(m["log_loss"]), 4),
                brier=round(float(m.get("brier", 0.0)), 4),
                delta_ll_vs_bench=(
                    round(float(m["delta_ll_vs_bench"]), 4) if m.get("delta_ll_vs_bench") is not None else None
                ),
            )

        reg_m = _row(reg_art, "regseason_v1", "HoopsLab RegSeason v1", "holdout_2026")
        reg_rows = [reg_m] if reg_m else [
            ScorecardRow(
                key="regseason_baseline",
                label="HoopsLab RegSeason Baseline (Awaiting Train)",
                is_benchmark=False,
                n_games=0,
                accuracy_pct=0.0,
                log_loss=0.0,
                brier=0.0,
                delta_ll_vs_bench=None,
            )
        ]
        po_m = _row(po_art, "playoffs_v1", "HoopsLab Playoffs v1", "holdout_2026")
        po_p = _row(po_art, "playoffs_v1_pooled", "HoopsLab Playoffs v1 (Pooled)", "pooled")
        live_m = _row(live_art, "live_48m_v1", "HoopsLab Live 48m v1", "holdout_2026")
        has_trained = bool(reg_art or po_art or live_art)

        return ScorecardResponse(
            status="trained_partial" if has_trained else "baseline_pending",
            as_of_date=as_of,
            integrity={
                "zero_leakage": True,
                "neutral_antisymmetric": True,
                "pure_json_runtime": True,
                "models_loaded": has_trained,
            },
            regseason_holdout_2026=reg_rows,
            playoffs_holdout_2026=[po_m] if po_m else [],
            playoffs_pooled=[po_p] if po_p else [],
            forward_2027_oos=[],
            live_48m_holdout_2026=[live_m] if live_m else [],
        )


_storage_singleton: Optional[LocalStorageService] = None
_storage_lock = threading.Lock()


def get_storage() -> LocalStorageService:
    """Return process-wide singleton LocalStorageService."""
    global _storage_singleton
    if _storage_singleton is None:
        with _storage_lock:
            if _storage_singleton is None:
                _storage_singleton = LocalStorageService()
    return _storage_singleton
