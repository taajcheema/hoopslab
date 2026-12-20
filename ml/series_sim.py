"""Exact Best-of-7 (2-2-1-1-1) Series Predictor & 10k Play-In / Playoff Monte Carlo Simulator.

Consumed by `api/shared/series_service.py` via:
  - `predict_series_response(req: SeriesPredictRequest) -> SeriesPredictResponse`
  - `simulate_playoffs_response(n_sims: int = 10000, seed: int = 42) -> PlayoffSimResponse`

Uses frozen pure-JSON `data/models/playoffs_v1.json` (and `regseason_v1.json` when present)
plus the REAL remaining 820 regular-season games from `data/raw/canonical_schedule_2027.parquet`
with graceful standings-based fallback when Parquet files are absent in slim Docker builds.
"""

from __future__ import annotations

import logging
import math
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from api.shared.contracts import (
    ModelArtifact,
    PlayoffSimResponse,
    PlayoffTeamOdds,
    PredictionRequest,
    SeriesGameSlot,
    SeriesPredictRequest,
    SeriesPredictResponse,
)
from api.shared.inference_service import _build_matchup_context, _score_artifact, _score_baseline, apply_link
from api.shared.storage import LocalStorageService, get_storage
from ml.playoff_model import DEFAULT_PLAYOFFS_ARTIFACT_PATH, load_playoff_artifact, score_playoff_features

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEDULE_2027_PATH = REPO_ROOT / "data" / "raw" / "canonical_schedule_2027.parquet"

# NBA Best-of-7 2-2-1-1-1 hosting pattern (Games 1..7)
SERIES_HOSTS: Tuple[str, ...] = (
    "higher",
    "higher",
    "lower",
    "lower",
    "higher",
    "lower",
    "higher",
)

DEFAULT_ZIGZAG_LOGIT_SHIFT = 0.08


def _logit(p: float) -> float:
    pc = max(1e-9, min(1.0 - 1e-9, float(p)))
    return math.log(pc / (1.0 - pc))


def _sigmoid(z: float) -> float:
    zc = max(-36.0, min(36.0, float(z)))
    if zc >= 0.0:
        return 1.0 / (1.0 + math.exp(-zc))
    ez = math.exp(zc)
    return ez / (1.0 + ez)


def _get_zigzag_shift(artifact: Optional[ModelArtifact]) -> float:
    if artifact is not None:
        integ = artifact.metrics.get("integrity", {})
        if isinstance(integ, dict) and integ.get("zigzag_logit_shift") is not None:
            val = float(integ["zigzag_logit_shift"])
            return max(0.03, min(0.18, val))
    return DEFAULT_ZIGZAG_LOGIT_SHIFT


def exact_series_dp(
    p_higher_by_game: List[float],
    higher_wins: int = 0,
    lower_wins: int = 0,
    use_zigzag: bool = True,
    zigzag_logit_shift: float = DEFAULT_ZIGZAG_LOGIT_SHIFT,
) -> Tuple[float, float, float, Dict[str, float]]:
    """Exact dynamic programming for Best-of-7 (2-2-1-1-1) series with optional zigzag.

    State: `(w_higher, w_lower, prev_winner)` where `prev_winner` in `{None, 'higher', 'lower'}`.
    Guarantees:
      - `series_win_prob_higher + series_win_prob_lower == 1.0` (`<= 1e-12`)
      - `sum(length_probs.values()) == 1.0` (`<= 1e-12`)
      - Equal neutral teams (`p = 0.5` all games, 0-0) -> exact `0.5` even with `use_zigzag=True`.
    """
    if len(p_higher_by_game) < 7:
        raise ValueError("p_higher_by_game must contain 7 probabilities (Games 1..7)")

    states: Dict[Tuple[int, int, Optional[str]], float] = {
        (int(higher_wins), int(lower_wins), None): 1.0
    }
    length_probs: Dict[str, float] = {
        "higher_in_4": 0.0,
        "higher_in_5": 0.0,
        "higher_in_6": 0.0,
        "higher_in_7": 0.0,
        "lower_in_4": 0.0,
        "lower_in_5": 0.0,
        "lower_in_6": 0.0,
        "lower_in_7": 0.0,
    }

    start_games = int(higher_wins) + int(lower_wins)
    shift = float(zigzag_logit_shift)

    for step in range(start_games, 7):
        next_states: Dict[Tuple[int, int, Optional[str]], float] = {}
        base_p = float(p_higher_by_game[step])
        base_logit = _logit(base_p)

        for (wh, wl, prev), prob_mass in states.items():
            if prob_mass == 0.0 or wh == 4 or wl == 4:
                continue

            if use_zigzag and prev == "higher":
                p_eff = _sigmoid(base_logit - shift)
            elif use_zigzag and prev == "lower":
                p_eff = _sigmoid(base_logit + shift)
            else:
                p_eff = base_p

            # Higher seed wins game (step + 1)
            nh, nl = wh + 1, wl
            mass_h = prob_mass * p_eff
            if nh == 4:
                length_probs[f"higher_in_{nh + nl}"] += mass_h
            else:
                key = (nh, nl, "higher")
                next_states[key] = next_states.get(key, 0.0) + mass_h

            # Lower seed wins game (step + 1)
            nh2, nl2 = wh, wl + 1
            mass_l = prob_mass * (1.0 - p_eff)
            if nl2 == 4:
                length_probs[f"lower_in_{nh2 + nl2}"] += mass_l
            else:
                key = (nh2, nl2, "lower")
                next_states[key] = next_states.get(key, 0.0) + mass_l

        states = next_states

    p_higher_total = sum(length_probs[f"higher_in_{k}"] for k in (4, 5, 6, 7))
    p_lower_total = sum(length_probs[f"lower_in_{k}"] for k in (4, 5, 6, 7))
    expected_games = sum(
        float(k) * (length_probs[f"higher_in_{k}"] + length_probs[f"lower_in_{k}"])
        for k in (4, 5, 6, 7)
    )
    return p_higher_total, p_lower_total, expected_games, length_probs


def _score_single_game_with_artifact(
    home_prof: Dict[str, Any],
    away_prof: Dict[str, Any],
    req: PredictionRequest,
    storage: LocalStorageService,
    artifact: Optional[ModelArtifact],
) -> Tuple[float, float, str]:
    """Score one game using pure-JSON artifact (exact inference_service alignment) or baseline."""
    ctx = _build_matchup_context(home_prof, away_prof, req, storage)
    if artifact is not None:
        if req.mode == "playoffs":
            prob_h, spread_h, _ = score_playoff_features(artifact, ctx["features"], neutral=req.neutral)
            return prob_h, spread_h, f"{artifact.kind}:{artifact.version}"
        z_cal, spread_h, _, _, _ = _score_artifact(artifact, ctx, req.mode, neutral=req.neutral)
        return apply_link(z_cal, artifact.link), spread_h, f"{artifact.kind}:{artifact.version}"

    z_b, spread_b, _, _, _ = _score_baseline(ctx, req.mode, neutral=req.neutral)
    return apply_link(z_b, "probit"), spread_b, f"nba_{req.mode}_baseline_v1"


def predict_series_response(
    req: SeriesPredictRequest,
    storage: Optional[LocalStorageService] = None,
    playoffs_artifact: Optional[ModelArtifact] = None,
) -> SeriesPredictResponse:
    """Predict Best-of-7 (2-2-1-1-1) series win probs, expected games, 8-bar distribution, and G1..G7."""
    st = storage or get_storage()
    higher_id = st.resolve_team_id(req.higher_seed) or req.higher_seed.lower()
    lower_id = st.resolve_team_id(req.lower_seed) or req.lower_seed.lower()

    profiles = st.get_team_profiles()
    higher_prof = profiles[higher_id]
    lower_prof = profiles[lower_id]

    art = playoffs_artifact or st.load_model_artifact("playoffs") or load_playoff_artifact(DEFAULT_PLAYOFFS_ARTIFACT_PATH)
    zigzag_shift = _get_zigzag_shift(art)

    p_h_home, s_h_home, model_version = _score_single_game_with_artifact(
        higher_prof,
        lower_prof,
        PredictionRequest(
            home_team=higher_id,
            away_team=lower_id,
            mode="playoffs",
            neutral=False,
            home_out_players=req.higher_out_players,
            away_out_players=req.lower_out_players,
            series_home_wins=req.higher_wins,
            series_away_wins=req.lower_wins,
        ),
        st,
        art,
    )
    p_l_home, s_l_home, _ = _score_single_game_with_artifact(
        lower_prof,
        higher_prof,
        PredictionRequest(
            home_team=lower_id,
            away_team=higher_id,
            mode="playoffs",
            neutral=False,
            home_out_players=req.lower_out_players,
            away_out_players=req.higher_out_players,
            series_home_wins=req.lower_wins,
            series_away_wins=req.higher_wins,
        ),
        st,
        art,
    )
    p_h_away = 1.0 - p_l_home
    s_h_away = -s_l_home

    games: List[SeriesGameSlot] = []
    p_by_game: List[float] = []
    for idx, host in enumerate(SERIES_HOSTS, start=1):
        if host == "higher":
            p_g, s_g = p_h_home, s_h_home
            home_t, away_t = higher_id, lower_id
        else:
            p_g, s_g = p_h_away, s_h_away
            home_t, away_t = lower_id, higher_id
        p_by_game.append(p_g)
        games.append(
            SeriesGameSlot(
                game_num=idx,
                host=host,  # type: ignore[arg-type]
                home_team=home_t,
                away_team=away_t,
                prob_higher=p_g,
                fair_spread_higher=round(s_g, 2),
            )
        )

    p_higher, p_lower, exp_games, length_probs = exact_series_dp(
        p_by_game,
        higher_wins=req.higher_wins,
        lower_wins=req.lower_wins,
        use_zigzag=req.use_zigzag,
        zigzag_logit_shift=zigzag_shift,
    )

    return SeriesPredictResponse(
        higher_seed=higher_id,
        lower_seed=lower_id,
        higher_wins=req.higher_wins,
        lower_wins=req.lower_wins,
        series_win_prob_higher=p_higher,
        series_win_prob_lower=p_lower,
        expected_games=round(exp_games, 3),
        length_probs=length_probs,
        games=games,
        model_version=model_version,
    )


def _build_playoff_pairwise_matrices(
    team_ids: List[str],
    profiles: Dict[str, Dict[str, Any]],
    storage: LocalStorageService,
    playoffs_art: Optional[ModelArtifact],
    rem_season_frac: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Build exact 30x30 single-game playoff P(i beats j at i) and Best-of-7 P(i beats j).

    When simulating April-June playoffs from mid-season (`rem_season_frac > 0`),
    temporary current-date injuries partially heal and short-window `last10_net`
    regresses smoothly toward season `adj_net`. At playoff tipoff (`rem_season_frac == 0`),
    100% of current injuries and recent form apply directly.
    """
    n = len(team_ids)
    p_single = np.full((n, n), 0.5, dtype=np.float64)
    p_series = np.full((n, n), 0.5, dtype=np.float64)
    zigzag_shift = _get_zigzag_shift(playoffs_art)
    model_version = f"{playoffs_art.kind}:{playoffs_art.version}" if playoffs_art else "nba_playoffs_baseline_v1"

    rem_f = max(0.0, min(1.0, float(rem_season_frac)))
    heal_frac = min(0.82, rem_f * 1.25)

    # Precompute projected-April playoff profiles (healing mid-season temporary injuries)
    po_active_par: Dict[str, float] = {}
    po_missing_par: Dict[str, float] = {}
    po_l10: Dict[str, float] = {}
    for tid in team_ids:
        p = profiles[tid]
        cur_miss = float(p["missing_par"])
        cur_act = float(p["active_par"])
        po_missing_par[tid] = cur_miss * (1.0 - heal_frac)
        po_active_par[tid] = cur_act + cur_miss * heal_frac
        po_l10[tid] = (1.0 - rem_f) * float(p["last10_net"]) + rem_f * float(p["adj_net"])

    for i in range(n):
        hi = team_ids[i]
        hp = profiles[hi]
        for j in range(n):
            if i == j:
                continue
            aj = team_ids[j]
            ap = profiles[aj]
            req = PredictionRequest(home_team=hi, away_team=aj, mode="playoffs", neutral=False)
            ctx = _build_matchup_context(hp, ap, req, storage)
            feats = dict(ctx["features"])
            if rem_f > 0.0:
                inj_adj = 0.85 * (po_missing_par[aj] - po_missing_par[hi])
                feats["active_par_diff"] = po_active_par[hi] - po_active_par[aj]
                feats["missing_par_diff"] = po_missing_par[hi] - po_missing_par[aj]
                feats["injury_par_diff"] = po_missing_par[aj] - po_missing_par[hi]
                feats["injury_adj_pts"] = inj_adj
                feats["last10_net_diff"] = po_l10[hi] - po_l10[aj]
                feats["l10_net_diff"] = po_l10[hi] - po_l10[aj]
                ctx["features"] = feats
                ctx["injury_adj_pts"] = inj_adj

            if playoffs_art is not None:
                p_ih, _, _ = score_playoff_features(playoffs_art, feats, neutral=False)
            else:
                z_b, _, _, _, _ = _score_baseline(ctx, "playoffs", neutral=False)
                p_ih = apply_link(z_b, "probit")
            p_single[i, j] = p_ih

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            p_ih = float(p_single[i, j])
            p_ia = 1.0 - float(p_single[j, i])
            p_seq = [p_ih, p_ih, p_ia, p_ia, p_ih, p_ia, p_ih]
            p_ser, _, _, _ = exact_series_dp(
                p_seq, 0, 0, use_zigzag=True, zigzag_logit_shift=zigzag_shift
            )
            p_series[i, j] = p_ser

    return p_single, p_series, model_version


def _load_remaining_schedule_games(
    schedule_path: Path,
    idx_map: Dict[str, int],
    profiles: Dict[str, Dict[str, Any]],
    storage: LocalStorageService,
    reg_art: Optional[ModelArtifact],
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load real remaining 2026-27 schedule games and precompute base home logits.

    Returns `(home_idx_arr, away_idx_arr, base_home_logits)` or `None` if Parquet absent.
    """
    if not schedule_path.is_file():
        return None
    try:
        import pandas as pd

        sched = pd.read_parquet(schedule_path)
    except Exception as exc:
        logger.debug("Schedule parquet unavailable, using standings fallback: %s", exc)
        return None

    if sched.empty or "completed" not in sched.columns:
        return None

    sched = sched.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    completed_df = sched[sched["completed"].astype(bool)]
    rem_df = sched[~sched["completed"].astype(bool)]
    if rem_df.empty:
        return None

    # Track last played game date per team from completed games so rest/B2B on remaining slate is exact
    last_date: Dict[str, date] = {}
    for r in completed_df.itertuples(index=False):
        try:
            gd = date.fromisoformat(str(r.game_date)[:10])
        except ValueError:
            continue
        ht, at = str(r.home_team), str(r.away_team)
        if ht in idx_map:
            last_date[ht] = gd
        if at in idx_map:
            last_date[at] = gd

    home_indices: List[int] = []
    away_indices: List[int] = []
    base_logits: List[float] = []

    first_rem_date: Optional[date] = None
    for r in rem_df.itertuples(index=False):
        try:
            first_rem_date = date.fromisoformat(str(r.game_date)[:10])
            break
        except ValueError:
            continue

    for r in rem_df.itertuples(index=False):
        ht = str(r.home_team)
        at = str(r.away_team)
        if ht not in idx_map or at not in idx_map or ht == at:
            continue
        is_neutral = bool(getattr(r, "is_neutral", False))
        days_ahead = 0.0
        try:
            gd = date.fromisoformat(str(r.game_date)[:10])
            h_rest = max(0, min(5, (gd - last_date[ht]).days - 1)) if ht in last_date else 2
            a_rest = max(0, min(5, (gd - last_date[at]).days - 1)) if at in last_date else 2
            if first_rem_date is not None:
                days_ahead = max(0.0, float((gd - first_rem_date).days))
            last_date[ht] = gd
            last_date[at] = gd
        except ValueError:
            h_rest, a_rest = 2, 2

        # Temporary current-date injuries & short streaks decay smoothly over future months (~21d half-life)
        inj_decay = math.exp(-days_ahead / 30.0)
        heal_frac = 1.0 - inj_decay
        req = PredictionRequest(
            home_team=ht,
            away_team=at,
            mode="regseason",
            neutral=is_neutral,
            home_rest_days=h_rest,
            away_rest_days=a_rest,
            home_b2b=(h_rest == 0),
            away_b2b=(a_rest == 0),
        )
        ctx = _build_matchup_context(profiles[ht], profiles[at], req, storage)
        if heal_frac > 1e-6:
            hp, ap = profiles[ht], profiles[at]
            h_miss = float(hp["missing_par"]) * inj_decay
            a_miss = float(ap["missing_par"]) * inj_decay
            h_act = float(hp["active_par"]) + float(hp["missing_par"]) * heal_frac
            a_act = float(ap["active_par"]) + float(ap["missing_par"]) * heal_frac
            h_l10 = inj_decay * float(hp["last10_net"]) + heal_frac * float(hp["adj_net"])
            a_l10 = inj_decay * float(ap["last10_net"]) + heal_frac * float(ap["adj_net"])
            inj_adj = 0.85 * (a_miss - h_miss)
            feats = dict(ctx["features"])
            feats["active_par_diff"] = h_act - a_act
            feats["missing_par_diff"] = h_miss - a_miss
            feats["injury_par_diff"] = a_miss - h_miss
            feats["injury_adj_pts"] = inj_adj
            feats["last10_net_diff"] = h_l10 - a_l10
            feats["l10_net_diff"] = h_l10 - a_l10
            ctx["features"] = feats
            ctx["injury_adj_pts"] = inj_adj

        if reg_art is not None:
            z_cal, _, _, _, _ = _score_artifact(reg_art, ctx, "regseason", neutral=is_neutral)
            p_home = apply_link(z_cal, reg_art.link)
        else:
            z_b, _, _, _, _ = _score_baseline(ctx, "regseason", neutral=is_neutral)
            p_home = apply_link(z_b, "probit")

        home_indices.append(idx_map[ht])
        away_indices.append(idx_map[at])
        base_logits.append(_logit(p_home))

    if not home_indices:
        return None
    return (
        np.array(home_indices, dtype=np.int32),
        np.array(away_indices, dtype=np.int32),
        np.array(base_logits, dtype=np.float64),
    )


def run_playin_tournament(
    seeded_conf: np.ndarray,
    p_single: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized NBA Play-In Tournament for one conference across `n_sims`.

    Rules:
      - Seed 7 hosts Seed 8: winner claims #7 playoff seed.
      - Seed 9 hosts Seed 10: loser eliminated.
      - Loser(7v8) hosts Winner(9v10): winner claims #8 playoff seed.
    Returns `(seed7_winners, seed8_winners)`, each shape `(n_sims,)`.
    """
    n_sims = seeded_conf.shape[0]
    s7, s8, s9, s10 = seeded_conf[:, 6], seeded_conf[:, 7], seeded_conf[:, 8], seeded_conf[:, 9]

    # 7 hosts 8
    w78_home = rng.random(n_sims) < p_single[s7, s8]
    seed7_win = np.where(w78_home, s7, s8)
    lose_78 = np.where(w78_home, s8, s7)

    # 9 hosts 10
    w910_home = rng.random(n_sims) < p_single[s9, s10]
    win_910 = np.where(w910_home, s9, s10)

    # Loser(7v8) hosts Winner(9v10) for Seed 8
    w8_home = rng.random(n_sims) < p_single[lose_78, win_910]
    seed8_win = np.where(w8_home, lose_78, win_910)
    return seed7_win, seed8_win


def simulate_playoffs_response(
    n_sims: int = 10000,
    seed: int = 42,
    storage: Optional[LocalStorageService] = None,
    schedule_path: Optional[Path] = None,
) -> PlayoffSimResponse:
    """Run vectorized Monte Carlo simulation of remaining 2026-27 season + Play-In + Best-of-7 Playoffs."""
    st = storage or get_storage()
    profiles = st.get_team_profiles()
    team_ids = sorted(profiles.keys())
    n_teams = len(team_ids)
    idx_map = {tid: i for i, tid in enumerate(team_ids)}

    east_idx = np.array([i for i, t in enumerate(team_ids) if profiles[t]["conf"] == "East"], dtype=np.int32)
    west_idx = np.array([i for i, t in enumerate(team_ids) if profiles[t]["conf"] == "West"], dtype=np.int32)

    rng = np.random.default_rng(int(seed))
    cur_wins = np.array([int(profiles[t]["wins"]) for t in team_ids], dtype=np.int32)
    cur_losses = np.array([int(profiles[t]["losses"]) for t in team_ids], dtype=np.int32)
    rem_games_team = np.maximum(0, 82 - cur_wins - cur_losses)
    avg_rem_frac = float(np.mean(rem_games_team / 82.0))

    reg_art = st.load_model_artifact("regseason")
    playoffs_art = st.load_model_artifact("playoffs") or load_playoff_artifact(DEFAULT_PLAYOFFS_ARTIFACT_PATH)
    p_single, p_series, model_version = _build_playoff_pairwise_matrices(
        team_ids, profiles, st, playoffs_art, rem_season_frac=avg_rem_frac
    )

    reg_strength = np.array(
        [
            0.75 * float(profiles[t]["adj_net"])
            + 0.15 * float(profiles[t]["playoff_top8_net"])
            + 0.10 * float(profiles[t]["last10_net"])
            - 0.60 * float(profiles[t]["missing_par"])
            for t in team_ids
        ],
        dtype=np.float64,
    )
    reg_strength -= float(np.mean(reg_strength))

    # Correlated rest-of-season team-form latent shock (0 when rem_games == 0)
    rem_frac = np.sqrt(np.maximum(0.0, rem_games_team / 82.0))
    team_logit_shock = rng.normal(0.0, 0.28, size=(n_sims, n_teams)) * rem_frac[None, :]

    # 1. Simulate remaining regular season using REAL 820-game schedule (or standings fallback)
    sched_file = schedule_path if schedule_path is not None else (st.data_dir / "raw" / f"canonical_schedule_{st.season}.parquet")
    if not sched_file.is_file() and schedule_path is None:
        sched_file = DEFAULT_SCHEDULE_2027_PATH

    sched_data = _load_remaining_schedule_games(sched_file, idx_map, profiles, st, reg_art)

    if sched_data is not None:
        h_idx, a_idx, base_logits = sched_data
        n_rem = len(h_idx)

        add_wins = np.zeros((n_sims, n_teams), dtype=np.int32)
        chunk_size = 2500
        for start in range(0, n_sims, chunk_size):
            end = min(n_sims, start + chunk_size)
            m = end - start
            shock_diff = team_logit_shock[start:end, h_idx] - team_logit_shock[start:end, a_idx]
            logits = np.clip(base_logits[None, :] + shock_diff, -12.0, 12.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            home_wins = rng.random((m, n_rem)) < probs

            # Vectorized accumulation of simulated wins for each of the 30 teams
            sim_offsets = np.repeat(np.arange(m, dtype=np.int32), n_rem)
            winners_flat = np.where(home_wins, h_idx[None, :], a_idx[None, :]).ravel()
            np.add.at(add_wins[start:end], (sim_offsets, winners_flat), 1)

        total_wins = cur_wins[None, :] + add_wins
    else:
        # Slim Docker fallback: standings-based binomial simulation with realistic volatility
        form_noise = team_logit_shock * 7.2
        eff_strength = reg_strength[None, :] + form_noise
        win_prob_rem = 1.0 / (1.0 + np.exp(-eff_strength / 7.2))
        add_wins = rng.binomial(rem_games_team[None, :], win_prob_rem)
        total_wins = cur_wins[None, :] + add_wins

    # Tiebreaker score: projected wins + tiny team strength tiebreaker + uniform jitter
    tie_score = (
        total_wins.astype(np.float64)
        + 1e-3 * reg_strength[None, :]
        + rng.uniform(0.0, 1e-5, size=(n_sims, n_teams))
    )

    seed_sum = np.zeros(n_teams, dtype=np.float64)
    playin_cnt = np.zeros(n_teams, dtype=np.int64)
    playoffs_cnt = np.zeros(n_teams, dtype=np.int64)
    top4_cnt = np.zeros(n_teams, dtype=np.int64)
    semis_cnt = np.zeros(n_teams, dtype=np.int64)
    conf_finals_cnt = np.zeros(n_teams, dtype=np.int64)
    finals_cnt = np.zeros(n_teams, dtype=np.int64)
    champ_cnt = np.zeros(n_teams, dtype=np.int64)

    # Precompute logit of p_series so simulated rest-of-season team evolution shifts playoff series probs cleanly
    p_ser_clipped = np.clip(p_series, 1e-6, 1.0 - 1e-6)
    logit_series = np.log(p_ser_clipped / (1.0 - p_ser_clipped))
    sim_rows_all = np.arange(n_sims)

    def _play_series(highers: np.ndarray, lowers: np.ndarray) -> np.ndarray:
        base_l = logit_series[highers, lowers]
        if avg_rem_frac > 0.0:
            # Propagate rest-of-season latent strength/health evolution into April-June Best-of-7
            evo = 1.65 * (team_logit_shock[sim_rows_all, highers] - team_logit_shock[sim_rows_all, lowers])
            eff_p = 1.0 / (1.0 + np.exp(-np.clip(base_l + evo, -12.0, 12.0)))
        else:
            eff_p = p_series[highers, lowers]
        return np.where(rng.random(n_sims) < eff_p, highers, lowers)

    def _sim_conference(conf_indices: np.ndarray) -> np.ndarray:
        conf_scores = tie_score[:, conf_indices]
        order = np.argsort(-conf_scores, axis=1)
        seeded = conf_indices[order]  # (n_sims, 15)

        for s_pos in range(len(conf_indices)):
            np.add.at(seed_sum, seeded[:, s_pos], float(s_pos + 1))
        for s_pos in range(4):
            np.add.at(top4_cnt, seeded[:, s_pos], 1)
        for s_pos in range(6):
            np.add.at(playoffs_cnt, seeded[:, s_pos], 1)
        for s_pos in range(6, 10):
            np.add.at(playin_cnt, seeded[:, s_pos], 1)

        s7_win, s8_win = run_playin_tournament(seeded, p_single, rng)
        np.add.at(playoffs_cnt, s7_win, 1)
        np.add.at(playoffs_cnt, s8_win, 1)

        s1, s2, s3, s4, s5, s6 = (seeded[:, 0], seeded[:, 1], seeded[:, 2], seeded[:, 3], seeded[:, 4], seeded[:, 5])

        # Round 1 (Best-of-7): 1v8, 4v5, 3v6, 2v7
        r1_18, r1_45, r1_36, r1_27 = _play_series(s1, s8_win), _play_series(s4, s5), _play_series(s3, s6), _play_series(s2, s7_win)
        for w in (r1_18, r1_45, r1_36, r1_27):
            np.add.at(semis_cnt, w, 1)

        # Conference Semis: better seed hosts 2-2-1-1-1
        r1_18_rk, r1_45_rk = np.where(r1_18 == s1, 1, 8), np.where(r1_45 == s4, 4, 5)
        sf1_hi, sf1_lo = np.where(r1_18_rk < r1_45_rk, r1_18, r1_45), np.where(r1_18_rk < r1_45_rk, r1_45, r1_18)
        sf1_win = _play_series(sf1_hi, sf1_lo)

        r1_27_rk, r1_36_rk = np.where(r1_27 == s2, 2, 7), np.where(r1_36 == s3, 3, 6)
        sf2_hi, sf2_lo = np.where(r1_27_rk < r1_36_rk, r1_27, r1_36), np.where(r1_27_rk < r1_36_rk, r1_36, r1_27)
        sf2_win = _play_series(sf2_hi, sf2_lo)

        np.add.at(conf_finals_cnt, sf1_win, 1)
        np.add.at(conf_finals_cnt, sf2_win, 1)

        # Conference Finals: better projected regular-season record hosts
        sim_rows = np.arange(n_sims)
        sf1_better = tie_score[sim_rows, sf1_win] >= tie_score[sim_rows, sf2_win]
        cf_hi = np.where(sf1_better, sf1_win, sf2_win)
        cf_lo = np.where(sf1_better, sf2_win, sf1_win)
        conf_champ = _play_series(cf_hi, cf_lo)
        np.add.at(finals_cnt, conf_champ, 1)
        return conf_champ

    east_champ = _sim_conference(east_idx)
    west_champ = _sim_conference(west_idx)

    # NBA Finals: team with better projected regular-season record gets 2-2-1-1-1 HCA
    sim_rows = np.arange(n_sims)
    east_better = tie_score[sim_rows, east_champ] >= tie_score[sim_rows, west_champ]
    fin_hi = np.where(east_better, east_champ, west_champ)
    fin_lo = np.where(east_better, west_champ, east_champ)
    nba_champ = _play_series(fin_hi, fin_lo)
    np.add.at(champ_cnt, nba_champ, 1)

    proj_wins_avg = np.mean(total_wins, axis=0)
    scale = 100.0 / float(n_sims)

    team_odds: List[PlayoffTeamOdds] = []
    for i, tid in enumerate(team_ids):
        p = profiles[tid]
        pw = round(float(proj_wins_avg[i]), 1)
        pl = round(max(0.0, 82.0 - pw), 1)
        c_pct = round(float(champ_cnt[i]) * scale, 2)
        k_pct = p["kalshi_champ_pct"]
        edge = round(c_pct - float(k_pct), 2) if k_pct is not None else None
        team_odds.append(
            PlayoffTeamOdds(
                team_id=tid,
                name=p["name"],
                abbr=p["abbr"],
                conf=p["conf"],
                color=p["color"],
                current_wins=p["wins"],
                current_losses=p["losses"],
                proj_wins=pw,
                proj_losses=pl,
                avg_seed=round(float(seed_sum[i]) / float(n_sims), 2),
                make_playin_pct=round(float(playin_cnt[i]) * scale, 2),
                make_playoffs_pct=round(float(playoffs_cnt[i]) * scale, 2),
                top4_pct=round(float(top4_cnt[i]) * scale, 2),
                conf_semis_pct=round(float(semis_cnt[i]) * scale, 2),
                conf_finals_pct=round(float(conf_finals_cnt[i]) * scale, 2),
                finals_pct=round(float(finals_cnt[i]) * scale, 2),
                champ_pct=c_pct,
                kalshi_champ_pct=k_pct,
                champ_edge_pp=edge,
            )
        )

    team_odds.sort(key=lambda r: (r.champ_pct, r.finals_pct, r.proj_wins), reverse=True)

    # Projected Play-In & Round 1 brackets per conference
    projected_playin: Dict[str, List[Dict[str, object]]] = {"East": [], "West": []}
    projected_r1: Dict[str, List[Dict[str, object]]] = {"East": [], "West": []}

    for conf in ("East", "West"):
        conf_ranked = sorted(
            [o for o in team_odds if o.conf == conf],
            key=lambda o: (o.avg_seed, -o.proj_wins),
        )
        if len(conf_ranked) >= 10:
            s7, s8, s9, s10 = conf_ranked[6], conf_ranked[7], conf_ranked[8], conf_ranked[9]
            projected_playin[conf] = [
                {
                    "label": "7 vs 8 Play-In",
                    "higher_seed_num": 7,
                    "lower_seed_num": 8,
                    "higher_seed": s7.team_id,
                    "lower_seed": s8.team_id,
                    "higher_abbr": s7.abbr,
                    "lower_abbr": s8.abbr,
                    "higher_name": s7.name,
                    "lower_name": s8.name,
                    "higher_color": s7.color,
                    "lower_color": s8.color,
                    "higher_win_prob": round(float(p_single[idx_map[s7.team_id], idx_map[s8.team_id]]), 4),
                },
                {
                    "label": "9 vs 10 Play-In",
                    "higher_seed_num": 9,
                    "lower_seed_num": 10,
                    "higher_seed": s9.team_id,
                    "lower_seed": s10.team_id,
                    "higher_abbr": s9.abbr,
                    "lower_abbr": s10.abbr,
                    "higher_name": s9.name,
                    "lower_name": s10.name,
                    "higher_color": s9.color,
                    "lower_color": s10.color,
                    "higher_win_prob": round(float(p_single[idx_map[s9.team_id], idx_map[s10.team_id]]), 4),
                },
            ]
        if len(conf_ranked) >= 8:
            pairings = [(1, 8), (4, 5), (3, 6), (2, 7)]
            r1_list: List[Dict[str, object]] = []
            for h_num, l_num in pairings:
                hi = conf_ranked[h_num - 1]
                lo = conf_ranked[l_num - 1]
                p_ser = float(p_series[idx_map[hi.team_id], idx_map[lo.team_id]])
                r1_list.append(
                    {
                        "label": f"{h_num} vs {l_num}",
                        "higher_seed_num": h_num,
                        "lower_seed_num": l_num,
                        "higher_seed": hi.team_id,
                        "lower_seed": lo.team_id,
                        "higher_abbr": hi.abbr,
                        "lower_abbr": lo.abbr,
                        "higher_name": hi.name,
                        "lower_name": lo.name,
                        "higher_color": hi.color,
                        "lower_color": lo.color,
                        "series_win_prob_higher": round(p_ser, 4),
                    }
                )
            projected_r1[conf] = r1_list

    as_of, _ = st.get_metadata_dates()
    return PlayoffSimResponse(
        season=st.season,
        as_of_date=as_of,
        n_sims=int(n_sims),
        seed=int(seed),
        model_version=model_version,
        team_odds=team_odds,
        projected_playin=projected_playin,
        projected_r1=projected_r1,
    )
