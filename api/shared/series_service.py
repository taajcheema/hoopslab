"""Best-of-7 2-2-1-1-1 Series Predictor and NBA Play-In / Playoff Monte Carlo Simulator.

Delegates to ml.series_sim when available and provides an exact built-in DP
Best-of-7 engine plus a fast vectorized NumPy Monte Carlo simulator for full
30-team remaining-season, Play-In (7v8/9v10), and 16-team Best-of-7 bracket odds.
"""

from __future__ import annotations

import importlib
import logging
import math
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from api.app.exceptions import TeamNotFoundError, ValidationError
from api.shared.contracts import (
    PlayoffSimResponse,
    PlayoffTeamOdds,
    PredictionRequest,
    SeriesGameSlot,
    SeriesPredictRequest,
    SeriesPredictResponse,
)
from api.shared.decision_tier_helpers import evaluate_series_decision_tier
from api.shared.inference_service import InferenceService, get_inference_service
from api.shared.storage import LocalStorageService, get_storage

logger = logging.getLogger(__name__)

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

# Subtle antisymmetric NBA zigzag bounce-back shift in logit space (~1.1 pts)
_ZIGZAG_LOGIT_SHIFT = 0.12


def _try_ml_series_sim():
    try:
        return importlib.import_module("ml.series_sim")
    except Exception:
        return None


def _logit(p: float) -> float:
    pc = max(1e-9, min(1.0 - 1e-9, p))
    return math.log(pc / (1.0 - pc))


def _sigmoid(z: float) -> float:
    zc = max(-36.0, min(36.0, z))
    if zc >= 0.0:
        return 1.0 / (1.0 + math.exp(-zc))
    ez = math.exp(zc)
    return ez / (1.0 + ez)


def exact_series_dp(
    p_higher_by_game: List[float],
    higher_wins: int = 0,
    lower_wins: int = 0,
    use_zigzag: bool = True,
) -> Tuple[float, float, float, Dict[str, float]]:
    """Exact dynamic programming for Best-of-7 2-2-1-1-1 series with optional zigzag.

    State: (w_h, w_l, prev_winner) where prev_winner in {None, 'higher', 'lower'}.
    Guarantees series_win_prob_higher + series_win_prob_lower == 1.0 and
    sum(length_probs.values()) == 1.0 to IEEE-754 machine precision.
    """
    states: Dict[Tuple[int, int, Optional[str]], float] = {
        (higher_wins, lower_wins, None): 1.0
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

    start_games = higher_wins + lower_wins
    for step in range(start_games, 7):
        next_states: Dict[Tuple[int, int, Optional[str]], float] = {}
        base_p = p_higher_by_game[step]
        base_logit = _logit(base_p)

        for (wh, wl, prev), prob_mass in states.items():
            if prob_mass == 0.0:
                continue
            if wh == 4 or wl == 4:
                continue

            if use_zigzag and prev == "higher":
                p_eff = _sigmoid(base_logit - _ZIGZAG_LOGIT_SHIFT)
            elif use_zigzag and prev == "lower":
                p_eff = _sigmoid(base_logit + _ZIGZAG_LOGIT_SHIFT)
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


class SeriesService:
    """Adapter for Best-of-7 series predictions and Play-In/Playoff Monte Carlo sims."""

    def __init__(
        self,
        storage: Optional[LocalStorageService] = None,
        inference: Optional[InferenceService] = None,
    ) -> None:
        self.storage = storage or get_storage()
        self.inference = inference or get_inference_service()
        self._sim_lock = threading.RLock()
        self._sim_cache: Dict[Tuple[int, int, Tuple[Any, ...]], PlayoffSimResponse] = {}

    def predict_series(self, req: SeriesPredictRequest) -> SeriesPredictResponse:
        """Predict Best-of-7 2-2-1-1-1 series outcome and 8-bar length distribution."""
        higher_id = self.storage.resolve_team_id(req.higher_seed)
        if not higher_id:
            raise TeamNotFoundError(req.higher_seed)
        lower_id = self.storage.resolve_team_id(req.lower_seed)
        if not lower_id:
            raise TeamNotFoundError(req.lower_seed)
        if higher_id == lower_id:
            raise ValidationError("higher_seed and lower_seed must be different teams")

        ml_mod = _try_ml_series_sim()
        ml_fn = getattr(ml_mod, "predict_series_response", None) if ml_mod else None
        if callable(ml_fn):
            try:
                res = ml_fn(
                    req.model_copy(update={"higher_seed": higher_id, "lower_seed": lower_id})
                )
                if isinstance(res, SeriesPredictResponse):
                    return res
            except Exception as exc:
                logger.debug("ml.series_sim predict_series fallback: %s", exc)

        # Evaluate higher-hosted game and lower-hosted game once each
        pred_higher_home = self.inference.predict_matchup(
            PredictionRequest(
                home_team=higher_id,
                away_team=lower_id,
                mode="playoffs",
                model_version=req.model_version,
                neutral=False,
                home_out_players=req.higher_out_players,
                away_out_players=req.lower_out_players,
                series_home_wins=req.higher_wins,
                series_away_wins=req.lower_wins,
            )
        )
        pred_lower_home = self.inference.predict_matchup(
            PredictionRequest(
                home_team=lower_id,
                away_team=higher_id,
                mode="playoffs",
                model_version=req.model_version,
                neutral=False,
                home_out_players=req.lower_out_players,
                away_out_players=req.higher_out_players,
                series_home_wins=req.lower_wins,
                series_away_wins=req.higher_wins,
            )
        )

        p_h_home = pred_higher_home.win_prob_home
        s_h_home = pred_higher_home.fair_spread_home
        p_h_away = 1.0 - pred_lower_home.win_prob_home
        s_h_away = -pred_lower_home.fair_spread_home

        games: List[SeriesGameSlot] = []
        p_by_game: List[float] = []
        for idx, host in enumerate(SERIES_HOSTS, start=1):
            if host == "higher":
                p_g = p_h_home
                s_g = s_h_home
                home_t, away_t = higher_id, lower_id
            else:
                p_g = p_h_away
                s_g = s_h_away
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
        )

        profiles = self.storage.get_team_profiles()
        po_art = self.storage.load_model_artifact("playoffs", version=req.model_version or "v5")
        stint_diff = float(profiles[higher_id].get("stint_top7_rapm", profiles[higher_id]["playoff_top8_net"])) - float(
            profiles[lower_id].get("stint_top7_rapm", profiles[lower_id]["playoff_top8_net"])
        )
        decision_tier = evaluate_series_decision_tier(
            p_higher=p_higher,
            higher_id=higher_id,
            lower_id=lower_id,
            higher_abbr=str(profiles[higher_id]["abbr"]),
            lower_abbr=str(profiles[lower_id]["abbr"]),
            stint_top7_rapm_diff=stint_diff,
            playoffs_metadata=(po_art.metadata if po_art is not None else None),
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
            model_version=pred_higher_home.model_version,
            decision_tier=decision_tier,
        )

    def _build_pairwise_matrices(
        self, team_ids: List[str], profiles: Dict[str, Dict[str, Any]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Precompute 30x30 single-game playoff P(i beats j at i) and Best-of-7 P(i beats j)."""
        n = len(team_ids)
        p_single = np.full((n, n), 0.5, dtype=np.float64)
        p_series = np.full((n, n), 0.5, dtype=np.float64)

        # Fast vectorized playoff rating evaluation consistent with inference_service
        art = self.storage.load_model_artifact("playoffs")
        sigma = float(art.sigma_margin) if art and art.sigma_margin else 11.4
        hca = 3.2

        ratings = np.array(
            [
                0.45 * float(profiles[t]["adj_net"])
                + 0.50 * float(profiles[t]["playoff_top8_net"])
                + 0.05 * float(profiles[t]["last10_net"])
                - 0.85 * float(profiles[t]["missing_par"])
                for t in team_ids
            ],
            dtype=np.float64,
        )

        sqrt2 = math.sqrt(2.0)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                spread_i_home = (ratings[i] - ratings[j]) + hca
                p_single[i, j] = 0.5 * (1.0 + math.erf((spread_i_home / sigma) / sqrt2))

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                p_ih = p_single[i, j]
                p_ia = 1.0 - p_single[j, i]
                p_seq = [p_ih, p_ih, p_ia, p_ia, p_ih, p_ia, p_ih]
                p_ser, _, _, _ = exact_series_dp(p_seq, 0, 0, use_zigzag=True)
                p_series[i, j] = p_ser

        return p_single, p_series

    def simulate_playoffs(self, n_sims: int = 10000, seed: int = 42) -> PlayoffSimResponse:
        """Run vectorized Monte Carlo simulation of remaining NBA season + Play-In + Playoffs."""
        if n_sims < 100 or n_sims > 50000:
            raise ValidationError("n_sims must be between 100 and 50000")

        fp = self.storage.data_fingerprint()
        cache_key = (n_sims, seed, fp)
        with self._sim_lock:
            cached = self._sim_cache.get(cache_key)
            if cached is not None:
                return cached

        ml_mod = _try_ml_series_sim()
        ml_sim_fn = getattr(ml_mod, "simulate_playoffs_response", None) if ml_mod else None
        if callable(ml_sim_fn):
            try:
                res = ml_sim_fn(n_sims=n_sims, seed=seed)
                if isinstance(res, PlayoffSimResponse):
                    with self._sim_lock:
                        self._sim_cache[cache_key] = res
                    return res
            except Exception as exc:
                logger.debug("ml.series_sim simulate_playoffs fallback: %s", exc)

        profiles = self.storage.get_team_profiles()
        team_ids = sorted(profiles.keys())
        n_teams = len(team_ids)
        idx_map = {tid: i for i, tid in enumerate(team_ids)}

        east_idx = np.array([i for i, t in enumerate(team_ids) if profiles[t]["conf"] == "East"], dtype=np.int32)
        west_idx = np.array([i for i, t in enumerate(team_ids) if profiles[t]["conf"] == "West"], dtype=np.int32)

        p_single, p_series = self._build_pairwise_matrices(team_ids, profiles)
        rng = np.random.default_rng(seed)

        cur_wins = np.array([int(profiles[t]["wins"]) for t in team_ids], dtype=np.int32)
        cur_losses = np.array([int(profiles[t]["losses"]) for t in team_ids], dtype=np.int32)
        rem_games = np.maximum(0, 82 - cur_wins - cur_losses)

        # Effective regular-season strength (net rating minus current injury PAR)
        reg_strength = np.array(
            [
                0.85 * float(profiles[t]["adj_net"])
                + 0.15 * float(profiles[t]["last10_net"])
                - 0.65 * float(profiles[t]["missing_par"])
                for t in team_ids
            ],
            dtype=np.float64,
        )
        reg_strength -= np.mean(reg_strength)

        # Simulate remaining regular season wins with realistic rest-of-season team volatility
        # Shape: (n_sims, n_teams)
        rem_frac = np.sqrt(np.maximum(0.0, rem_games / 82.0))
        form_noise = rng.normal(0.0, 2.0, size=(n_sims, n_teams)) * rem_frac[None, :]
        eff_strength = reg_strength[None, :] + form_noise
        win_prob_rem = 1.0 / (1.0 + np.exp(-eff_strength / 7.2))
        add_wins = rng.binomial(rem_games[None, :], win_prob_rem)
        total_wins = cur_wins[None, :] + add_wins

        # Tiebreaker score: wins + tiny strength preference + tiny uniform jitter
        tie_score = (
            total_wins.astype(np.float64)
            + 1e-3 * reg_strength[None, :]
            + rng.uniform(0.0, 1e-5, size=(n_sims, n_teams))
        )

        # Outcome counters
        seed_sum = np.zeros(n_teams, dtype=np.float64)
        playin_cnt = np.zeros(n_teams, dtype=np.int64)
        playoffs_cnt = np.zeros(n_teams, dtype=np.int64)
        top4_cnt = np.zeros(n_teams, dtype=np.int64)
        semis_cnt = np.zeros(n_teams, dtype=np.int64)
        conf_finals_cnt = np.zeros(n_teams, dtype=np.int64)
        finals_cnt = np.zeros(n_teams, dtype=np.int64)
        champ_cnt = np.zeros(n_teams, dtype=np.int64)

        def _play_single(hosts: np.ndarray, guests: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            probs = p_single[hosts, guests]
            host_wins = rng.random(n_sims) < probs
            winners = np.where(host_wins, hosts, guests)
            losers = np.where(host_wins, guests, hosts)
            return winners, losers

        def _play_series(highers: np.ndarray, lowers: np.ndarray) -> np.ndarray:
            probs = p_series[highers, lowers]
            return np.where(rng.random(n_sims) < probs, highers, lowers)

        def _sim_conference(conf_indices: np.ndarray) -> np.ndarray:
            conf_scores = tie_score[:, conf_indices]
            order = np.argsort(-conf_scores, axis=1)  # descending
            seeded = conf_indices[order]  # (n_sims, 15)

            for s_pos in range(len(conf_indices)):
                teams_at_seed = seeded[:, s_pos]
                np.add.at(seed_sum, teams_at_seed, float(s_pos + 1))

            # Seeds 1..4 -> top4; 1..6 -> direct playoffs; 7..10 -> play-in
            for s_pos in range(4):
                np.add.at(top4_cnt, seeded[:, s_pos], 1)
            for s_pos in range(6):
                np.add.at(playoffs_cnt, seeded[:, s_pos], 1)
            for s_pos in range(6, 10):
                np.add.at(playin_cnt, seeded[:, s_pos], 1)

            # NBA Play-In Tournament:
            # 7 hosts 8 -> winner is Seed 7; loser hosts winner of (9 hosts 10) -> winner is Seed 8
            s7_win, s78_lose = _play_single(seeded[:, 6], seeded[:, 7])
            s910_win, _ = _play_single(seeded[:, 8], seeded[:, 9])
            s8_win, _ = _play_single(s78_lose, s910_win)

            np.add.at(playoffs_cnt, s7_win, 1)
            np.add.at(playoffs_cnt, s8_win, 1)

            # Round 1 (Best-of-7): 1v8, 4v5, 3v6, 2v7
            s1, s2, s3, s4, s5, s6 = (
                seeded[:, 0],
                seeded[:, 1],
                seeded[:, 2],
                seeded[:, 3],
                seeded[:, 4],
                seeded[:, 5],
            )
            r1_18 = _play_series(s1, s8_win)
            r1_45 = _play_series(s4, s5)
            r1_36 = _play_series(s3, s6)
            r1_27 = _play_series(s2, s7_win)

            for w in (r1_18, r1_45, r1_36, r1_27):
                np.add.at(semis_cnt, w, 1)

            # Conference Semis: winner(1v8) vs winner(4v5), winner(2v7) vs winner(3v6)
            # Better seed has home court
            r1_18_rank = np.where(r1_18 == s1, 1, 8)
            r1_45_rank = np.where(r1_45 == s4, 4, 5)
            sf1_hi = np.where(r1_18_rank < r1_45_rank, r1_18, r1_45)
            sf1_lo = np.where(r1_18_rank < r1_45_rank, r1_45, r1_18)
            sf1_win = _play_series(sf1_hi, sf1_lo)

            r1_27_rank = np.where(r1_27 == s2, 2, 7)
            r1_36_rank = np.where(r1_36 == s3, 3, 6)
            sf2_hi = np.where(r1_27_rank < r1_36_rank, r1_27, r1_36)
            sf2_lo = np.where(r1_27_rank < r1_36_rank, r1_36, r1_27)
            sf2_win = _play_series(sf2_hi, sf2_lo)

            np.add.at(conf_finals_cnt, sf1_win, 1)
            np.add.at(conf_finals_cnt, sf2_win, 1)

            # Conference Finals: better regular-season tie_score hosts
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

        # Build projected Play-In & projected R1 brackets per conference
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

        as_of, _ = self.storage.get_metadata_dates()
        response = PlayoffSimResponse(
            season=self.storage.season,
            as_of_date=as_of,
            n_sims=n_sims,
            seed=seed,
            model_version=self.inference.get_model_version("playoffs"),
            team_odds=team_odds,
            projected_playin=projected_playin,
            projected_r1=projected_r1,
        )

        with self._sim_lock:
            # Keep cache bounded to recent parameter combinations
            if len(self._sim_cache) > 16:
                self._sim_cache.clear()
            self._sim_cache[cache_key] = response
        return response


_series_singleton: Optional[SeriesService] = None


def get_series_service() -> SeriesService:
    """Return process-wide SeriesService singleton."""
    global _series_singleton
    if _series_singleton is None:
        _series_singleton = SeriesService()
    return _series_singleton
