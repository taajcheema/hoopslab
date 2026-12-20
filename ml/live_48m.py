"""48-Minute NBA Live In-Game Win Probability Engine (`nba_live_48m_v1`).

Pure-JSON runtime scorer (ZERO pickle / ZERO sklearn / ZERO scipy at inference time)
trained on real NBA play-by-play checkpoints (`2022-2025` train/val, `2026` holdout).

Guarantees:
- `total_seconds = 2880.0` (4 x 720s quarters) + `300.0s` OT periods
- Pre-tip (`t=2880.0`, `score_diff=0`, zero live stats): matches Brownian pre-game prob (`<= 1e-12`)
- End-of-game (`t=0.0`, non-tied): exact lock (`1.0` / `0.0`); tied -> 5-min OT prior
- Exact antisymmetry under full home/away swap (`<= 1e-12`)
- Physically signed 3PT shooting regression, repeatable ORB/TOV/FTA + bonus edge,
  and NBA 6-foul quarter-specific foul-trouble PAR penalty.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

from api.shared.contracts import (
    CalibrationBlock,
    LinearBlock,
    LiveCalculateRequest,
    LiveProbOutput,
    ModelArtifact,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_LIVE_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "live_48m_v1.json"

REGULATION_SECONDS = 2880.0
QUARTER_SECONDS = 720.0
OT_SECONDS = 300.0
_SQRT_2 = math.sqrt(2.0)

# Strictly odd-symmetric standardized live features in probit (1 / sigma_rem) units
LIVE_48M_FEATURES: Tuple[str, ...] = (
    "z_brownian",
    "z_score_elap",
    "z_prior_elap",
    "z_3pt_reg",
    "z_orb",
    "z_tov",
    "z_fta",
    "z_bonus",
    "z_foul_trouble",
)

# Default physically grounded fallback parameters (used only if live_48m_v1.json absent)
_FALLBACK_SIGMA_FULL = 12.2
_FALLBACK_COEFS: Dict[str, float] = {
    "z_brownian": 1.0,
    "z_score_elap": 0.06,
    "z_prior_elap": -0.05,
    "z_3pt_reg": -0.22,
    "z_orb": 0.28,
    "z_tov": -0.30,
    "z_fta": 0.14,
    "z_bonus": 0.85,
    "z_foul_trouble": -0.35,
}

# Exact NBA 6-foul quarter thresholds matching api/shared/live_poller.py
def foul_trouble_threshold(period: int) -> int:
    if period <= 1:
        return 2
    if period == 2:
        return 3
    if period == 3:
        return 4
    return 5


def _norm_cdf(z: float) -> float:
    zc = max(-36.0, min(36.0, float(z)))
    return 0.5 * (1.0 + math.erf(zc / _SQRT_2))


def _norm_cdf_vec(z: "np.ndarray") -> "np.ndarray":
    import numpy as np
    from scipy.special import ndtr

    return ndtr(np.clip(np.asarray(z, dtype=np.float64), -36.0, 36.0))


def _norm_pdf_vec(z: "np.ndarray") -> "np.ndarray":
    import numpy as np

    zc = np.clip(np.asarray(z, dtype=np.float64), -36.0, 36.0)
    return np.exp(-0.5 * zc * zc) / math.sqrt(2.0 * math.pi)


def compute_live_sha256(artifact: ModelArtifact) -> str:
    validated = ModelArtifact.model_validate(artifact.model_dump())
    payload = validated.model_dump()
    payload["sha256"] = None
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_live_sha256(artifact: ModelArtifact) -> bool:
    return bool(artifact.sha256) and artifact.sha256 == compute_live_sha256(artifact)


class _LiveArtifactCache:
    """Thread-safe mtime-cached loader for pure-JSON `live_48m_v1.json`."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._path: Optional[Path] = None
        self._sig: Tuple[int, int] = (0, 0)
        self._artifact: Optional[ModelArtifact] = None

    def get(self, path: Path = DEFAULT_LIVE_ARTIFACT_PATH) -> Optional[ModelArtifact]:
        with self._lock:
            if not path.is_file():
                self._artifact = None
                self._sig = (0, 0)
                return None
            st = path.stat()
            sig = (st.st_mtime_ns, st.st_size)
            if self._artifact is not None and self._path == path and self._sig == sig:
                return self._artifact
            with path.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
            art = ModelArtifact.model_validate(raw)
            self._path = path
            self._sig = sig
            self._artifact = art
            return art


_ARTIFACT_CACHE = _LiveArtifactCache()


def load_live_artifact(path: Path = DEFAULT_LIVE_ARTIFACT_PATH) -> Optional[ModelArtifact]:
    """Load frozen pure-JSON `live_48m_v1.json` with mtime caching."""
    return _ARTIFACT_CACHE.get(path)


def save_live_artifact(
    artifact: ModelArtifact, path: Path = DEFAULT_LIVE_ARTIFACT_PATH
) -> Path:
    """Stamp SHA-256 and atomically save `live_48m_v1.json`."""
    stamped = artifact.model_copy(update={"sha256": compute_live_sha256(artifact)})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(stamped.model_dump(), fh, indent=2)
        fh.write("\n")
    tmp.replace(path)
    return path


def _artifact_coef_map(artifact: Optional[ModelArtifact]) -> Tuple[float, Dict[str, float], str]:
    if artifact is None:
        return _FALLBACK_SIGMA_FULL, dict(_FALLBACK_COEFS), "live_48m_fallback_v1"
    coefs = dict(_FALLBACK_COEFS)
    for fname, c, std in zip(artifact.linear.features, artifact.linear.coef, artifact.linear.std):
        denom = float(std) if abs(float(std)) > 1e-12 else 1.0
        coefs[fname] = float(c) / denom
    sigma = float(artifact.sigma_margin) if artifact.sigma_margin > 1.0 else _FALLBACK_SIGMA_FULL
    return sigma, coefs, f"{artifact.kind}:{artifact.version}"


def calculate_live_win_prob(
    req: LiveCalculateRequest,
    artifact: Optional[ModelArtifact] = None,
    artifact_path: Path = DEFAULT_LIVE_ARTIFACT_PATH,
) -> LiveProbOutput:
    """Evaluate exact antisymmetric 48-minute NBA live win probability (pure JSON, zero sklearn)."""
    art = artifact if artifact is not None else load_live_artifact(artifact_path)
    sigma_base, coefs, model_tag = _artifact_coef_map(art)

    if req.period <= 4:
        secs_in_period = max(0.0, min(QUARTER_SECONDS, float(req.seconds_left_in_period)))
        seconds_remaining = float(4 - req.period) * QUARTER_SECONDS + secs_in_period
    else:
        secs_in_period = max(0.0, min(OT_SECONDS, float(req.seconds_left_in_period)))
        seconds_remaining = secs_in_period

    tau = seconds_remaining / REGULATION_SECONDS
    pace_factor = math.sqrt(max(140.0, float(req.pace_sum)) / 198.0)
    sigma_full = sigma_base * pace_factor

    # End-of-game exact resolution when clock hits 0.0 and game is not tied
    if seconds_remaining <= 0.0 and req.score_diff_home != 0.0:
        home_won = req.score_diff_home > 0.0
        p_home = 1.0 if home_won else 0.0
        return LiveProbOutput(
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
            model_tag=model_tag,
        )

    tau_eff = (OT_SECONDS / REGULATION_SECONDS) if seconds_remaining <= 0.0 else max(tau, 1e-6)
    sqrt_tau = math.sqrt(tau_eff)
    sigma_remaining = sigma_full * sqrt_tau
    elap = max(0.0, min(1.0, 1.0 - tau_eff))

    score_diff = float(req.score_diff_home)
    spread = float(req.pregame_spread_home)

    # Pure Brownian baseline
    brownian_mean = score_diff + spread * tau_eff
    brownian_win_prob = _norm_cdf(brownian_mean / sigma_remaining)

    # 1) 3-Point shooting mean-reversion adjustment (exact odd symmetry)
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
    excess_3p_diff = max(-24.0, min(24.0, home_3p_excess - away_3p_excess))
    shooting_regression_pts = coefs["z_3pt_reg"] * excess_3p_diff * sqrt_tau

    # 2) Repeatable physical/process edge: ORB (+), TOV (-), FTA (+), and quarter bonus
    orb_c = max(-12.0, min(12.0, float(req.live_orb_diff)))
    tov_c = max(-12.0, min(12.0, float(req.live_tov_diff)))
    fta_c = max(-18.0, min(18.0, float(req.live_fta_diff)))
    proc_pts = (
        coefs["z_orb"] * orb_c + coefs["z_tov"] * tov_c + coefs["z_fta"] * fta_c
    ) * tau_eff
    bonus_diff = (1.0 if req.home_in_bonus else 0.0) - (1.0 if req.away_in_bonus else 0.0)
    bonus_pts = coefs["z_bonus"] * bonus_diff * min(1.0, secs_in_period / 360.0)
    repeatable_edge_pts = proc_pts + bonus_pts

    # 3) NBA 6-foul trouble PAR swing (exact odd symmetry)
    foul_par_diff = max(
        -12.0, min(12.0, float(req.home_foul_trouble_par) - float(req.away_foul_trouble_par))
    )
    foul_trouble_pts = coefs["z_foul_trouble"] * foul_par_diff * sqrt_tau

    # 4) Learned non-Brownian elapsed score & pregame-prior persistence adjustment (0 at pre-tip!)
    clock_adj_pts = (
        coefs["z_score_elap"] * score_diff * elap
        + coefs["z_prior_elap"] * spread * tau_eff * elap
    )

    expected_final_margin = (
        coefs["z_brownian"] * brownian_mean
        + clock_adj_pts
        + shooting_regression_pts
        + repeatable_edge_pts
        + foul_trouble_pts
    )
    win_prob_home = _norm_cdf(expected_final_margin / sigma_remaining)
    win_prob_away = 1.0 - win_prob_home

    # Concise diagnostic live signal
    if seconds_remaining >= REGULATION_SECONDS and score_diff == 0.0:
        live_signal = "Pre-Tip"
    elif seconds_remaining <= 0.0 and score_diff == 0.0:
        live_signal = "Overtime Pending"
    elif abs(shooting_regression_pts) >= 1.0:
        live_signal = (
            "3PT Regression Risk (Home)"
            if shooting_regression_pts < 0.0
            else "3PT Regression Boost (Home)"
        )
    elif abs(foul_trouble_pts) >= 0.7:
        live_signal = "Foul Trouble Swing"
    elif abs(repeatable_edge_pts) >= 0.9:
        live_signal = "Repeatable Process Edge"
    else:
        live_signal = "On-Prior"

    return LiveProbOutput(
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
        model_tag=model_tag,
    )


# ---------------------------------------------------------------------------
# PBP Checkpoint Extraction & Training (2022-2025 Train/Val -> 2026 Holdout)
# ---------------------------------------------------------------------------

CHECKPOINT_SPECS: Tuple[Tuple[str, int, float, float], ...] = (
    # (name, period, secs_left_in_period, game_secs_remaining)
    ("end_q1", 1, 0.0, 2160.0),
    ("halftime", 2, 0.0, 1440.0),
    ("end_q3", 3, 0.0, 720.0),
    ("q4_6m", 4, 360.0, 360.0),
    ("q4_2m", 4, 120.0, 120.0),
)

_PBP_COLS = [
    "game_id",
    "season",
    "season_type",
    "period",
    "start_quarter_seconds_remaining",
    "start_game_seconds_remaining",
    "home_score",
    "away_score",
    "home_team_id",
    "away_team_id",
    "team_id",
    "home_team_spread",
    "game_spread_available",
    "points_attempted",
    "is_field_goal",
    "is_made_shot",
    "is_free_throw",
    "is_offensive_rebound",
    "is_turnover",
    "is_foul",
    "foul_player_id",
]


def _build_pit_game_priors(
    games_df: "pd.DataFrame", pbox_df: "pd.DataFrame", seasons: Sequence[int]
) -> Tuple[Dict[str, Tuple[float, float, float]], Dict[Tuple[int, str], float]]:
    """Compute strictly PIT per-game (pace_sum, pre_3p_home, pre_3p_away) and prior-season player PAR."""
    import numpy as np
    seasons_set = set(int(s) for s in seasons)
    g = games_df[games_df["season"].isin(seasons_set)].sort_values(["season", "game_date", "game_id"])

    game_priors: Dict[str, Tuple[float, float, float]] = {}
    for season, g_s in g.groupby("season", sort=True):
        fg3m_acc: Dict[str, float] = {}
        fg3a_acc: Dict[str, float] = {}
        poss_acc: Dict[str, float] = {}
        gp_acc: Dict[str, int] = {}

        for _, day_df in g_s.groupby("game_date", sort=True):
            for r in day_df.itertuples(index=False):
                ht, at = str(r.home_team), str(r.away_team)
                h_pace = (poss_acc.get(ht, 0.0) / gp_acc[ht]) if gp_acc.get(ht, 0) > 0 else 99.0
                a_pace = (poss_acc.get(at, 0.0) / gp_acc[at]) if gp_acc.get(at, 0) > 0 else 99.0
                h_3p = (fg3m_acc.get(ht, 0.0) + 300.0 * 0.365) / (fg3a_acc.get(ht, 0.0) + 300.0)
                a_3p = (fg3m_acc.get(at, 0.0) + 300.0 * 0.365) / (fg3a_acc.get(at, 0.0) + 300.0)
                game_priors[str(r.game_id)] = (h_pace + a_pace, h_3p, a_3p)

            for r in day_df.itertuples(index=False):
                ht, at = str(r.home_team), str(r.away_team)
                p_avg = max(60.0, min(160.0, 0.5 * (float(r.home_poss_est) + float(r.away_poss_est))))
                gp_acc[ht] = gp_acc.get(ht, 0) + 1
                gp_acc[at] = gp_acc.get(at, 0) + 1
                poss_acc[ht] = poss_acc.get(ht, 0.0) + p_avg
                poss_acc[at] = poss_acc.get(at, 0.0) + p_avg
                fg3m_acc[ht] = fg3m_acc.get(ht, 0.0) + float(r.home_fg3m)
                fg3a_acc[ht] = fg3a_acc.get(ht, 0.0) + float(r.home_fg3a)
                fg3m_acc[at] = fg3m_acc.get(at, 0.0) + float(r.away_fg3m)
                fg3a_acc[at] = fg3a_acc.get(at, 0.0) + float(r.away_fg3a)

    # Strictly prior-season player PAR lookup: (season, player_id) uses season-1 box totals (zero leakage)
    prior_seasons = set(int(s) - 1 for s in seasons)
    pb = pbox_df[
        pbox_df["season"].isin(prior_seasons)
        & (~pbox_df["did_not_play"].astype(bool))
        & (pbox_df["minutes"] > 0)
    ]
    player_par_lookup: Dict[Tuple[int, str], float] = {}
    for prev_s, grp in pb.groupby("season", sort=True):
        target_s = int(prev_s) + 1
        agg = grp.groupby("player_id", as_index=False).agg(
            gp=("game_id", "nunique"),
            mins=("minutes", "sum"),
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
            pm=("plus_minus", "sum"),
        )
        mins = np.maximum(agg["mins"].to_numpy(dtype=np.float64), 1.0)
        sc = 36.0 / mins
        raw = (
            0.86 * (agg["pts"] * sc)
            + 0.72 * (agg["orb"] * sc)
            + 0.30 * (agg["drb"] * sc)
            + 0.65 * (agg["ast"] * sc)
            + 1.35 * (agg["stl"] * sc)
            + 0.90 * (agg["blk"] * sc)
            + 0.30 * (agg["fg3m"] * sc)
            - 0.72 * (agg["fga"] * sc)
            - 0.34 * (agg["fta"] * sc)
            - 1.15 * (agg["tov"] * sc)
            - 0.25 * (agg["pf"] * sc)
            + 0.14 * (agg["pm"] * sc)
        )
        lmean = float(np.average(raw, weights=mins))
        bpm = np.clip(((raw - lmean) * 0.72) * (mins / (mins + 240.0)) + (-1.5) * (240.0 / (mins + 240.0)), -6.5, 11.5)
        mpg = mins / np.maximum(agg["gp"].to_numpy(dtype=np.float64), 1.0)
        par = np.maximum(0.0, (bpm + 2.0) * (mpg / 48.0))
        for pid, pv in zip(agg["player_id"].astype(str), par):
            player_par_lookup[(target_s, pid)] = float(pv)

    return game_priors, player_par_lookup


def extract_pbp_checkpoints(
    seasons: Sequence[int] = (2022, 2023, 2024, 2025, 2026),
    raw_dir: Path = RAW_DATA_DIR,
) -> "pd.DataFrame":
    """Extract vectorized live checkpoints (End Q1, Halftime, End Q3, 6:00 Q4, 2:00 Q4) from PBP parquet."""
    import numpy as np
    import pandas as pd
    games_df = pd.read_parquet(raw_dir / "canonical_games.parquet")
    pbox_df = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    game_priors, player_par_lookup = _build_pit_game_priors(games_df, pbox_df, seasons)

    # Canonical game win labels keyed by integer game_id
    cg_sub = games_df[games_df["season"].isin(set(int(s) for s in seasons))].copy()
    cg_sub["gid_int"] = cg_sub["game_id"].astype(np.int64)
    win_map = dict(zip(cg_sub["gid_int"], cg_sub["home_win"].astype(int)))
    margin_map = dict(zip(cg_sub["gid_int"], cg_sub["margin_home"].astype(float)))

    frames: List[pd.DataFrame] = []

    for season in seasons:
        pbp_path = raw_dir / str(season) / f"play_by_play_{season}.parquet"
        if not pbp_path.is_file():
            continue
        df = pd.read_parquet(pbp_path, columns=_PBP_COLS)
        # Keep only canonical NBA games with valid pregame spreads
        df = df[df["game_id"].isin(win_map)].copy()
        df = df[df["game_spread_available"].fillna(False).astype(bool) & df["home_team_spread"].notna()].copy()
        if df.empty:
            continue

        # Identify home/away event indicators cleanly in vectorized NumPy
        tid = df["team_id"].fillna(-1).to_numpy(dtype=np.float64)
        htid = df["home_team_id"].fillna(-2).to_numpy(dtype=np.float64)
        atid = df["away_team_id"].fillna(-3).to_numpy(dtype=np.float64)
        is_h = tid == htid
        is_a = tid == atid

        is_fg = df["is_field_goal"].fillna(False).to_numpy(dtype=bool)
        is_made = df["is_made_shot"].fillna(False).to_numpy(dtype=bool)
        is_3 = is_fg & (df["points_attempted"].fillna(0).to_numpy(dtype=np.float64) == 3.0)
        is_ft = df["is_free_throw"].fillna(False).to_numpy(dtype=bool)
        is_orb = df["is_offensive_rebound"].fillna(False).to_numpy(dtype=bool)
        is_tov = df["is_turnover"].fillna(False).to_numpy(dtype=bool)
        is_foul = df["is_foul"].fillna(False).to_numpy(dtype=bool)

        df["h_3pa"] = (is_3 & is_h).astype(np.int16)
        df["h_3pm"] = (is_3 & is_made & is_h).astype(np.int16)
        df["a_3pa"] = (is_3 & is_a).astype(np.int16)
        df["a_3pm"] = (is_3 & is_made & is_a).astype(np.int16)
        df["h_orb"] = (is_orb & is_h).astype(np.int16)
        df["a_orb"] = (is_orb & is_a).astype(np.int16)
        df["h_tov"] = (is_tov & is_h).astype(np.int16)
        df["a_tov"] = (is_tov & is_a).astype(np.int16)
        df["h_fta"] = (is_ft & is_h).astype(np.int16)
        df["a_fta"] = (is_ft & is_a).astype(np.int16)
        df["h_pf_q"] = (is_foul & is_h).astype(np.int16)
        df["a_pf_q"] = (is_foul & is_a).astype(np.int16)

        period_arr = df["period"].to_numpy(dtype=np.int16)
        qsec_arr = df["start_quarter_seconds_remaining"].fillna(0.0).to_numpy(dtype=np.float64)

        # Precompute per-game static metadata
        g_meta = df.groupby("game_id", sort=False).agg(
            pregame_spread_home=("home_team_spread", "first"),
            season_type=("season_type", "first"),
        )
        g_meta["home_win"] = g_meta.index.map(win_map).astype(np.int8)
        g_meta["final_margin"] = g_meta.index.map(margin_map).astype(np.float64)
        g_meta["pace_sum"] = [game_priors.get(str(gid), (198.0, 0.365, 0.365))[0] for gid in g_meta.index]
        g_meta["pre_3p_home"] = [game_priors.get(str(gid), (198.0, 0.365, 0.365))[1] for gid in g_meta.index]
        g_meta["pre_3p_away"] = [game_priors.get(str(gid), (198.0, 0.365, 0.365))[2] for gid in g_meta.index]

        # Pre-filter player foul events for fast quarter-threshold foul-trouble PAR aggregation
        foul_mask = is_foul & df["foul_player_id"].notna() & (is_h | is_a)
        fouls_df = df.loc[
            foul_mask, ["game_id", "period", "start_quarter_seconds_remaining", "foul_player_id"]
        ].copy()
        fouls_df["is_home_foul"] = is_h[foul_mask]
        fouls_df["pid_str"] = fouls_df["foul_player_id"].astype(np.int64).astype(str)
        fouls_df["par_val"] = [
            player_par_lookup.get((int(season), pid), 1.4) for pid in fouls_df["pid_str"]
        ]
        f_period = fouls_df["period"].to_numpy(dtype=np.int16)
        f_qsec = fouls_df["start_quarter_seconds_remaining"].fillna(0.0).to_numpy(dtype=np.float64)

        for cp_name, cp_period, cp_qsec, cp_gsec in CHECKPOINT_SPECS:
            if cp_qsec <= 0.0:
                mask = period_arr <= cp_period
                f_mask = f_period <= cp_period
                q_mask = period_arr == cp_period
            else:
                mask = (period_arr < cp_period) | ((period_arr == cp_period) & (qsec_arr >= cp_qsec))
                f_mask = (f_period < cp_period) | ((f_period == cp_period) & (f_qsec >= cp_qsec))
                q_mask = (period_arr == cp_period) & (qsec_arr >= cp_qsec)

            sub = df.loc[mask]
            agg = sub.groupby("game_id", sort=False).agg(
                home_score=("home_score", "last"),
                away_score=("away_score", "last"),
                h_3pa=("h_3pa", "sum"),
                h_3pm=("h_3pm", "sum"),
                a_3pa=("a_3pa", "sum"),
                a_3pm=("a_3pm", "sum"),
                h_orb=("h_orb", "sum"),
                a_orb=("a_orb", "sum"),
                h_tov=("h_tov", "sum"),
                a_tov=("a_tov", "sum"),
                h_fta=("h_fta", "sum"),
                a_fta=("a_fta", "sum"),
            )

            # Current-quarter team fouls for NBA 5-foul bonus indicator
            if cp_qsec > 0.0:
                q_sub = df.loc[q_mask].groupby("game_id", sort=False)[["h_pf_q", "a_pf_q"]].sum()
                agg["home_in_bonus"] = (q_sub["a_pf_q"].reindex(agg.index).fillna(0) >= 5).astype(np.float64)
                agg["away_in_bonus"] = (q_sub["h_pf_q"].reindex(agg.index).fillna(0) >= 5).astype(np.float64)
            else:
                agg["home_in_bonus"] = 0.0
                agg["away_in_bonus"] = 0.0

            # Quarter-specific NBA 6-foul trouble PAR sum
            thresh = foul_trouble_threshold(cp_period)
            f_sub = fouls_df.loc[f_mask]
            agg["home_foul_trouble_par"] = 0.0
            agg["away_foul_trouble_par"] = 0.0
            if not f_sub.empty:
                pf_cnt = f_sub.groupby(["game_id", "is_home_foul", "pid_str"], sort=False).agg(
                    pf=("par_val", "size"), par=("par_val", "first")
                )
                in_trouble = pf_cnt[pf_cnt["pf"] >= thresh].reset_index()
                if not in_trouble.empty:
                    h_ft = in_trouble[in_trouble["is_home_foul"]].groupby("game_id")["par"].sum()
                    a_ft = in_trouble[~in_trouble["is_home_foul"]].groupby("game_id")["par"].sum()
                    agg["home_foul_trouble_par"] = h_ft.reindex(agg.index).fillna(0.0)
                    agg["away_foul_trouble_par"] = a_ft.reindex(agg.index).fillna(0.0)

            cp_df = agg.join(g_meta, how="inner").reset_index()
            cp_df["season"], cp_df["checkpoint"], cp_df["period"] = int(season), cp_name, int(cp_period)
            cp_df["secs_in_period"], cp_df["seconds_remaining"] = float(cp_qsec), float(cp_gsec)
            cp_df["score_diff_home"] = cp_df["home_score"].astype(np.float64) - cp_df["away_score"].astype(np.float64)
            frames.append(cp_df)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _build_live_design_matrix(df: "pd.DataFrame", sigma_base: float) -> Tuple["np.ndarray", "np.ndarray"]:
    """Build exact standardized feature matrix matching `calculate_live_win_prob`."""
    import numpy as np
    tau_eff = np.maximum(df["seconds_remaining"].to_numpy(dtype=np.float64) / REGULATION_SECONDS, 1e-6)
    sqrt_tau, elap = np.sqrt(tau_eff), np.clip(1.0 - tau_eff, 0.0, 1.0)
    pace_factor = np.sqrt(np.maximum(140.0, df["pace_sum"].to_numpy(dtype=np.float64)) / 198.0)
    sigma_rem = sigma_base * pace_factor * sqrt_tau

    score_diff = df["score_diff_home"].to_numpy(dtype=np.float64)
    spread = df["pregame_spread_home"].to_numpy(dtype=np.float64)
    brownian_mean = score_diff + spread * tau_eff

    h_3pa, h_3pm = df["h_3pa"].to_numpy(dtype=np.float64), df["h_3pm"].to_numpy(dtype=np.float64)
    a_3pa, a_3pm = df["a_3pa"].to_numpy(dtype=np.float64), df["a_3pm"].to_numpy(dtype=np.float64)
    h_pre3, a_pre3 = df["pre_3p_home"].to_numpy(dtype=np.float64), df["pre_3p_away"].to_numpy(dtype=np.float64)

    h_exc = np.where(h_3pa > 0, 3.0 * (h_3pm - h_3pa * h_pre3), 0.0)
    a_exc = np.where(a_3pa > 0, 3.0 * (a_3pm - a_3pa * a_pre3), 0.0)
    exc_3p_diff = np.clip(h_exc - a_exc, -24.0, 24.0)

    orb_diff = np.clip(df["h_orb"].to_numpy(dtype=np.float64) - df["a_orb"].to_numpy(dtype=np.float64), -12.0, 12.0)
    tov_diff = np.clip(df["h_tov"].to_numpy(dtype=np.float64) - df["a_tov"].to_numpy(dtype=np.float64), -12.0, 12.0)
    fta_diff = np.clip(df["h_fta"].to_numpy(dtype=np.float64) - df["a_fta"].to_numpy(dtype=np.float64), -18.0, 18.0)
    bonus_diff = df["home_in_bonus"].to_numpy(dtype=np.float64) - df["away_in_bonus"].to_numpy(dtype=np.float64)
    secs_in_p = df["secs_in_period"].to_numpy(dtype=np.float64)
    foul_diff = np.clip(
        df["home_foul_trouble_par"].to_numpy(dtype=np.float64) - df["away_foul_trouble_par"].to_numpy(dtype=np.float64),
        -12.0, 12.0,
    )

    X = np.column_stack([
        brownian_mean / sigma_rem,
        (score_diff * elap) / sigma_rem,
        (spread * tau_eff * elap) / sigma_rem,
        (exc_3p_diff * sqrt_tau) / sigma_rem,
        (orb_diff * tau_eff) / sigma_rem,
        (tov_diff * tau_eff) / sigma_rem,
        (fta_diff * tau_eff) / sigma_rem,
        (bonus_diff * np.minimum(1.0, secs_in_p / 360.0)) / sigma_rem,
        (foul_diff * sqrt_tau) / sigma_rem,
    ])
    return X, sigma_rem


def _live_binary_metrics(y: "np.ndarray", p: "np.ndarray") -> Dict[str, float]:
    import numpy as np

    yv = np.asarray(y, dtype=np.float64)
    pv = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n = int(len(yv))
    if n == 0:
        return {"n_checkpoints": 0, "accuracy_pct": 0.0, "log_loss": 0.0, "brier": 0.0}
    ll = float(-np.mean(yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv)))
    br = float(np.mean((pv - yv) ** 2))
    acc = float(np.mean((pv >= 0.5) == (yv >= 0.5)) * 100.0)
    return {
        "n_checkpoints": n,
        "accuracy_pct": round(acc, 2),
        "log_loss": round(ll, 4),
        "brier": round(br, 4),
    }


def train_and_evaluate_live_48m(
    cp_df: "pd.DataFrame",
    train_seasons: Sequence[int] = (2022, 2023, 2024),
    val_seasons: Sequence[int] = (2025,),
    holdout_seasons: Sequence[int] = (2026,),
) -> Tuple[ModelArtifact, Dict[str, Any]]:
    """Train pure-JSON `nba_live_48m_v1` on 2022-2025 PBP and evaluate on 2026 PBP holdout."""
    import numpy as np
    from scipy.optimize import minimize

    tr_df = cp_df[cp_df["season"].isin(set(train_seasons))].copy()
    va_df = cp_df[cp_df["season"].isin(set(val_seasons))].copy()
    ho_df = cp_df[cp_df["season"].isin(set(holdout_seasons))].copy()
    trva_df = cp_df[cp_df["season"].isin(set(train_seasons) | set(val_seasons))].copy()

    y_tr = tr_df["home_win"].to_numpy(dtype=np.float64)
    y_va = va_df["home_win"].to_numpy(dtype=np.float64)
    y_ho = ho_df["home_win"].to_numpy(dtype=np.float64)
    y_trva = trva_df["home_win"].to_numpy(dtype=np.float64)

    # Physically signed bounds: z_brownian pinned to 1.0 for exact pre-tip Brownian consistency
    bounds = [
        (1.0, 1.0), (-0.45, 0.50), (-0.55, 0.65),
        (-0.60, -0.04), (0.03, 0.70), (-0.70, -0.03),
        (0.02, 0.45), (0.10, 1.60), (-0.75, -0.08),
    ]
    x0 = np.array([_FALLBACK_COEFS[f] for f in LIVE_48M_FEATURES], dtype=np.float64)

    # Tune full-game sigma_base & L2 regularization strictly on 2025 validation PBP
    best_val_ll = float("inf")
    best_sigma = 14.2
    best_l2 = 5.0

    def _fit_probit(X_mat: np.ndarray, y_vec: np.ndarray, l2_val: float) -> np.ndarray:
        inv_n = 1.0 / max(1.0, float(len(y_vec)))

        def obj_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
            z = X_mat @ w
            p = np.clip(_norm_cdf_vec(z), 1e-12, 1.0 - 1e-12)
            nll = -float(np.mean(y_vec * np.log(p) + (1.0 - y_vec) * np.log(1.0 - p)))
            reg = 0.5 * (l2_val * inv_n) * float(np.sum(w[1:] ** 2))
            pdf = _norm_pdf_vec(z)
            d_z = ((p - y_vec) / np.maximum(p * (1.0 - p), 1e-12)) * pdf * inv_n
            grad = X_mat.T @ d_z
            grad[1:] += (l2_val * inv_n) * w[1:]
            grad[0] = 0.0
            return nll + reg, grad

        res = minimize(obj_grad, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 300})
        return np.asarray(res.x, dtype=np.float64)

    for sigma_cand in (12.2, 13.0, 13.6, 14.2, 14.8):
        X_tr, _ = _build_live_design_matrix(tr_df, sigma_cand)
        X_va, _ = _build_live_design_matrix(va_df, sigma_cand)
        for l2_cand in (1.0, 5.0, 20.0):
            w_cand = _fit_probit(X_tr, y_tr, l2_cand)
            p_va = _norm_cdf_vec(X_va @ w_cand)
            val_ll = _live_binary_metrics(y_va, p_va)["log_loss"]
            if val_ll < best_val_ll:
                best_val_ll = val_ll
                best_sigma = sigma_cand
                best_l2 = l2_cand

    # Refit final parameters on full 2022-2025 PBP (2026 strictly untouched holdout!)
    X_trva, _ = _build_live_design_matrix(trva_df, best_sigma)
    coef_final = _fit_probit(X_trva, y_trva, best_l2)

    # Evaluate honestly on 2026 PBP holdout vs Pure Brownian baseline (sigma=12.2) AND tuned-sigma Brownian
    X_ho, _ = _build_live_design_matrix(ho_df, best_sigma)
    p_ho_ml = _norm_cdf_vec(X_ho @ coef_final)

    X_ho_brown, _ = _build_live_design_matrix(ho_df, 12.2)
    p_ho_brown = _norm_cdf_vec(X_ho_brown[:, 0])
    p_ho_brown_tuned = _norm_cdf_vec(X_ho[:, 0])

    m_ho_ml = _live_binary_metrics(y_ho, p_ho_ml)
    m_ho_brown = _live_binary_metrics(y_ho, p_ho_brown)
    m_ho_brown_tuned = _live_binary_metrics(y_ho, p_ho_brown_tuned)
    m_ho_ml["n_games"] = int(ho_df["game_id"].nunique())
    m_ho_brown["n_games"] = int(ho_df["game_id"].nunique())
    m_ho_brown_tuned["n_games"] = int(ho_df["game_id"].nunique())
    m_ho_ml["delta_ll_vs_bench"] = round(m_ho_ml["log_loss"] - m_ho_brown["log_loss"], 4)
    m_ho_ml["delta_ll_vs_tuned_brownian"] = round(m_ho_ml["log_loss"] - m_ho_brown_tuned["log_loss"], 4)

    by_checkpoint: Dict[str, Any] = {}
    for cp_name, _, _, _ in CHECKPOINT_SPECS:
        cm = ho_df["checkpoint"].to_numpy() == cp_name
        c_ml = _live_binary_metrics(y_ho[cm], p_ho_ml[cm])
        c_br = _live_binary_metrics(y_ho[cm], p_ho_brown[cm])
        c_ml["delta_ll_vs_brownian"] = round(c_ml["log_loss"] - c_br["log_loss"], 4)
        by_checkpoint[cp_name] = {"live_48m_v1": c_ml, "brownian_baseline": c_br}

    q4_6m_acc = by_checkpoint["q4_6m"]["live_48m_v1"]["accuracy_pct"]
    q4_6m_br_acc = by_checkpoint["q4_6m"]["brownian_baseline"]["accuracy_pct"]
    m_ho_ml["q4_6m_lock_accuracy_pct"] = q4_6m_acc
    m_ho_brown["q4_6m_lock_accuracy_pct"] = q4_6m_br_acc

    # Also compute 2025 val metrics for reference
    X_va_best, _ = _build_live_design_matrix(va_df, best_sigma)
    m_va = _live_binary_metrics(y_va, _norm_cdf_vec(X_va_best @ coef_final))
    m_va["n_games"] = int(va_df["game_id"].nunique())

    artifact = ModelArtifact(
        schema_version=1,
        kind="nba_live_48m_v1",
        version="1.0.0",
        trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=[int(s) for s in train_seasons],
        val_seasons=[int(s) for s in val_seasons],
        holdout_seasons=[int(s) for s in holdout_seasons],
        link="probit",
        sigma_margin=round(float(best_sigma), 3),
        linear=LinearBlock(
            features=list(LIVE_48M_FEATURES),
            coef=[round(float(c), 6) for c in coef_final],
            mean=[0.0] * len(LIVE_48M_FEATURES),
            std=[1.0] * len(LIVE_48M_FEATURES),
            intercept=0.0,
        ),
        margin_linear=None,
        calibration={
            "home": CalibrationBlock(temp=1.0, intercept=0.0),
            "neutral": CalibrationBlock(temp=1.0, intercept=0.0),
        },
        metrics={
            "val_2025": m_va,
            "holdout_2026": m_ho_ml,
            "baseline_2026_brownian": m_ho_brown,
        },
    )
    artifact = artifact.model_copy(update={"sha256": compute_live_sha256(artifact)})

    eval_report = {
        "model_kind": artifact.kind,
        "version": artifact.version,
        "link": artifact.link,
        "sigma_full": artifact.sigma_margin,
        "selected_l2": best_l2,
        "train_seasons": list(train_seasons),
        "val_seasons": list(val_seasons),
        "holdout_seasons": list(holdout_seasons),
        "n_train_val_checkpoints": int(len(trva_df)),
        "n_holdout_2026_checkpoints": int(len(ho_df)),
        "n_holdout_2026_games": int(ho_df["game_id"].nunique()),
        "holdout_2026": {
            "live_48m_v1": m_ho_ml,
            "brownian_baseline": m_ho_brown,
            "brownian_tuned_sigma_baseline": m_ho_brown_tuned,
            "by_checkpoint": by_checkpoint,
        },
        "feature_weights": dict(zip(artifact.linear.features, artifact.linear.coef)),
    }
    return artifact, eval_report
