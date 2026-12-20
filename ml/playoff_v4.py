#!/usr/bin/env python3
"""HoopsLab NBA Playoffs v4 (`playoffs_v4.json`) pure-JSON model, 120-series DP & Margin engine.

Pure-stdlib runtime inference (ZERO pickle/sklearn/scipy/numpy/pandas imports at module load),
exact neutral-site antisymmetry |P(A,B) + P(B,A) - 1| <= 1e-12, canonical SHA-256 verification
via `ml.inference`, and 2-stage Bayesian-Transfer margin regression (`margin_linear`).

All feature selection (5 additions on top of Playoffs v3), L2 shrinkage, and series DP settings
are locked strictly on 2019-2025 expanding OOT CV (n=612 games / 105 Bo7 series; ZERO 2026 peeking),
then evaluated ONCE on frozen 2026 Holdout (n=91 / 15) and 2019-2026 Pooled (n=703 / 120).
"""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import CalibrationBlock, LinearBlock, ModelArtifact
from ml.inference import (
    compute_artifact_sha256 as compute_inf_sha256,
    predict_proba_pure_json,
    verify_artifact_sha256 as verify_inf_sha256,
)
from ml.playoff_model import (
    ALL_EVAL_SEASONS,
    CV_SEASONS,
    RAW_DATA_DIR,
    apply_link_scalar,
    score_playoff_features,
)
from ml.playoff_v3 import (
    LIVE_NEW_TEAM_FEATURE_KEYS_V3,
    PLAYOFF_V3_DELTA_FEATURES,
    PLAYOFF_V3_RS_FEATURES,
    SERIES_DECISION_TIERS_V3,
    V3_ALPHA_L2,
    V3_DECAY,
    V3_DELTA_L2,
    V3_HCA_L2,
    V3_RS_L2,
    V3_SIGMA_SERIES,
    classify_series_decision_tier,
)

DEFAULT_PLAYOFFS_V4_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "playoffs_v4.json"
DEFAULT_V7D_RESULTS_PATH = REPO_ROOT / "hillclimb" / "v7d_playoffs_live_results.json"

# Locked Playoffs v4 additions (selected strictly on 2019-2025 OOT CV; ZERO 2026 peeking)
V4_RS_ADDITIONS: Tuple[str, ...] = ("orb_collision_diff", "ftf_collision_diff", "adj_xnet_diff")
V4_DELTA_ADDITIONS: Tuple[str, ...] = ("series_prev_3p_lg_luck_diff", "ms_top7_orapm_diff")

PLAYOFF_V4_RS_FEATURES: Tuple[str, ...] = tuple(PLAYOFF_V3_RS_FEATURES) + V4_RS_ADDITIONS
PLAYOFF_V4_DELTA_FEATURES: Tuple[str, ...] = tuple(PLAYOFF_V3_DELTA_FEATURES) + V4_DELTA_ADDITIONS
PLAYOFF_V4_FEATURES: Tuple[str, ...] = tuple(
    dict.fromkeys(list(PLAYOFF_V4_RS_FEATURES) + ["is_home"] + list(PLAYOFF_V4_DELTA_FEATURES))
)

V4_DECAY, V4_RS_L2, V4_ALPHA_L2, V4_HCA_L2, V4_DELTA_L2 = (
    V3_DECAY, V3_RS_L2, V3_ALPHA_L2, V3_HCA_L2, V3_DELTA_L2,
)
V4_MARGIN_RS_L2, V4_MARGIN_ALPHA_L2, V4_MARGIN_HCA_L2, V4_MARGIN_DELTA_L2 = 200.0, 350.0, 200.0, 250.0
V4_MS_RAPM_HALF_LIFE_DAYS = 900.0
V4_SIGMA_SERIES = V3_SIGMA_SERIES

_NEUTRAL_ZERO_FEATURES = frozenset(
    {"is_home", "is_home_playin", "hca", "travel_miles", "tz_delta", "altitude_shock", "travel_22111_fatigue"}
)
_SERIES_SKIP_FEATURES = frozenset(
    {
        "is_home", "altitude_shock", "rest_diff", "prev_winner_home",
        "prior_round_games_g12_diff", "series_prev_3p_lg_luck_diff",
        "series_prev_3p_luck_diff", "series_cum_3p_luck_diff",
        "series_prev_efg_luck_diff", "series_cum_efg_luck_diff",
        "elim_game_home_diff", "series_cum_min_top6_diff", "travel_22111_fatigue",
    }
)

LIVE_NEW_TEAM_FEATURE_KEYS_V4: Dict[str, Any] = {
    **LIVE_NEW_TEAM_FEATURE_KEYS_V3,
    "shot_quality_pit_v4": {
        "exporter": "ml.shot_quality_pit.export_latest_team_shot_quality",
        "team_keys": ["adj_xnet"],
        "league_baseline_keys": [],
        "produces_matchup_features": ["adj_xnet_diff"],
    },
    "four_factors_collisions_pit": {
        "exporter": "ml.playoff_v4.build_playoffs_v4_extra_features",
        "team_keys": ["off_orb_pct", "def_orb_allowed_pct", "off_ftf", "def_ftf_allowed"],
        "league_baseline_keys": ["lg_orb_pct", "lg_ftf"],
        "produces_matchup_features": ["orb_collision_diff", "ftf_collision_diff"],
    },
    "multiseason_stint_rapm_pit": {
        "exporter": "ml.playoff_v4.build_multiseason_top7_od_rapm",
        "team_keys": ["ms_top7_orapm"],
        "league_baseline_keys": [],
        "produces_matchup_features": ["ms_top7_orapm_diff"],
    },
    "in_series_shooting_luck": {
        "exporter": "ml.playoff_v4.build_playoffs_v4_extra_features",
        "team_keys": ["prev_series_game_3p_lg_luck_per100"],
        "league_baseline_keys": ["lg_3p_pct"],
        "produces_matchup_features": ["series_prev_3p_lg_luck_diff"],
    },
}


# ---------------------------------------------------------------------------
# Pure-Stdlib Runtime Inference (ZERO ML / numpy / pandas / scipy imports)
# ---------------------------------------------------------------------------


def load_playoffs_v4_artifact(path: Path = DEFAULT_PLAYOFFS_V4_ARTIFACT_PATH) -> Optional[ModelArtifact]:
    """Load and SHA-256-verify pure-JSON playoffs_v4 artifact (zero ML/numpy runtime imports)."""
    if not path.is_file():
        return None
    art = ModelArtifact.model_validate(json.loads(path.read_text(encoding="utf-8")))
    if not verify_inf_sha256(art):
        raise ValueError(f"SHA-256 verification failed for {path}")
    return art


def score_playoffs_v4_features(
    artifact: ModelArtifact, features: Mapping[str, float], neutral: bool = False
) -> Tuple[float, float, Dict[str, float]]:
    """Pure-stdlib scoring wrapper with exact neutral antisymmetry <= 1e-12."""
    return score_playoff_features(artifact, dict(features), neutral=neutral)


def classify_series_decision_tier_v4(
    p_higher: float, stint_top7_rapm_diff: float, tiers: Mapping[str, Mapping[str, Any]] = SERIES_DECISION_TIERS_V3
) -> Dict[str, Any]:
    """Classify a Best-of-7 series into the highest matching OOT conviction tier (pure stdlib)."""
    return classify_series_decision_tier(p_higher, stint_top7_rapm_diff, tiers=tiers)


def save_playoffs_v4_artifact(artifact: ModelArtifact, path: Path = DEFAULT_PLAYOFFS_V4_ARTIFACT_PATH) -> Path:
    """Stamp canonical SHA-256 matching `ml.inference.verify_artifact_sha256` and save atomically."""
    stamped = artifact.model_copy(update={"sha256": compute_inf_sha256(artifact)})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stamped.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


# ---------------------------------------------------------------------------
# Strictly Zero-Leakage PIT Feature Engineering (Lazy numpy/pandas imports)
# ---------------------------------------------------------------------------


def build_playoffs_v4_extra_features(
    games_df: "pd.DataFrame",
    stints_df: "pd.DataFrame",
    sq_df: "pd.DataFrame",
    pbox_df: "pd.DataFrame",
    geo: Dict[str, Dict[str, Any]],
    *,
    seasons: Sequence[int] = tuple(range(2015, 2027)),
) -> "pd.DataFrame":
    """Compute strictly PIT (`game_date < d`) Playoffs v4 features across `seasons`:
    - Four-Factors matchup collisions (`orb_collision_diff`, `ftf_collision_diff`, `tov_collision_diff`, `ftr_collision_diff`)
    - In-series shooting-luck reversion (`series_prev_3p_lg_luck_diff`, `series_prev_3p_luck_diff`,
      `series_cum_3p_luck_diff`, `series_prev_efg_luck_diff`, `series_cum_efg_luck_diff`)
    - Non-garbage-time efficiency (`non_gt_adj_net_diff`)
    - Series-state fatigue & elimination (`elim_game_home_diff`, `series_cum_min_top6_diff`, `travel_22111_fatigue`)
    """
    import numpy as np
    import pandas as pd
    from ml.features_pit_helpers import _soft_cap_delta, rank1_od_update
    from ml.playoff_features import precompute_travel

    s_set = set(int(s) for s in seasons)
    travel_map = precompute_travel(geo)
    teams = sorted(geo.keys())
    n, idx = len(teams), {t: i for i, t in enumerate(teams)}
    dim = 2 * n + 1

    ng_map: Dict[str, Tuple[float, ...]] = {}
    if stints_df is not None and not stints_df.empty:
        ng_st = stints_df[(~stints_df["is_garbage_time"].astype(bool)) & (stints_df["season"].isin(s_set))].copy()
        if not ng_st.empty:
            ng_st["game_id"] = ng_st["game_id"].astype(str)
            ng_g = ng_st.groupby("game_id", as_index=True)[
                ["home_pts", "away_pts", "home_poss", "away_poss", "home_fg3m", "home_fg3a", "away_fg3m", "away_fg3a"]
            ].sum()
            ng_map = {
                str(gid): (
                    float(r.home_pts), float(r.away_pts), float(r.home_poss), float(r.away_poss),
                    float(r.home_fg3m), float(r.home_fg3a), float(r.away_fg3m), float(r.away_fg3a),
                )
                for gid, r in ng_g.iterrows()
            }

    sq_map: Dict[str, Tuple[float, float]] = {}
    if sq_df is not None and not sq_df.empty:
        sq_h = sq_df[(sq_df["is_home"] == 1) & (sq_df["season"].isin(s_set))].copy()
        if not sq_h.empty:
            sq_h["game_id"] = sq_h["game_id"].astype(str)
            sq_map = {str(r.game_id): (float(r.off_shot_luck), float(r.def_shot_luck)) for r in sq_h.itertuples(index=False)}

    pb_by_gt: Dict[Tuple[str, str], List[float]] = {}
    if pbox_df is not None and not pbox_df.empty:
        pb_act = pbox_df[pbox_df["season"].isin(s_set) & (~pbox_df["did_not_play"].astype(bool)) & (pbox_df["minutes"] > 0.0)]
        for r in pb_act.itertuples(index=False):
            pb_by_gt.setdefault((str(r.game_id), str(r.team_id)), []).append(float(r.minutes))

    g_all = games_df[games_df["season"].isin(s_set)].sort_values(["season", "game_date", "game_id"]).reset_index(drop=True)

    A_ng, B_ng, P_ng = np.zeros((dim, dim)), np.zeros((dim, 1)), np.zeros((dim, 1))
    P_ng[-1, 0] = 2.6
    reg_ng = np.eye(dim) * 14.0
    reg_ng[-1, -1] = 1.0

    ff_keys = (
        "tov", "poss", "orb", "orb_ch", "ftm", "fta", "fga", "fg3m", "fg3a",
        "opp_tov", "opp_poss", "opp_orb", "opp_orb_ch", "opp_ftm", "opp_fta", "opp_fga",
    )
    ff_acc = {k: np.zeros(n, dtype=np.float64) for k in ff_keys}
    lg_ff = {k: 0.0 for k in ("tov", "poss", "orb", "orb_ch", "ftm", "fta", "fga", "fg3m", "fg3a")}
    prev_lg_ortg, prev_lg_3p = 112.0, 0.358
    prev_lg_ff = {"tov": 0.135, "orb": 0.235, "ftf": 0.200, "ftr": 0.258}

    records: List[Dict[str, Any]] = []
    first_season = int(g_all["season"].min()) if not g_all.empty else 2015

    for season, g_s in g_all.groupby("season", sort=True):
        season = int(season)
        if season > first_season:
            beta_ng = np.linalg.solve(A_ng + reg_ng, B_ng + reg_ng @ P_ng)
            P_ng[:n] = 0.55 * (beta_ng[:n] - beta_ng[:n].mean(axis=0, keepdims=True))
            P_ng[n : 2 * n] = 0.55 * (beta_ng[n : 2 * n] - beta_ng[n : 2 * n].mean(axis=0, keepdims=True))
            P_ng[-1, 0] = 2.6
            A_ng.fill(0.0); B_ng.fill(0.0)
            for k in ff_acc:
                ff_acc[k] *= 0.40
            for k in lg_ff:
                lg_ff[k] *= 0.40

        lg_pts_w = lg_poss_w = 0.0
        last_d: Optional[date] = None
        series_wins: Dict[Tuple[str, str], Dict[str, int]] = {}
        series_hist: Dict[Tuple[str, str], List[Tuple[float, float, float]]] = {}
        po_series_top6_min: Dict[Tuple[Tuple[str, str], str], float] = {}
        t_last_venue: Dict[str, Optional[str]] = {t: None for t in teams}

        for gdate_str, day_df in g_s.groupby("game_date", sort=True):
            cur_d = date.fromisoformat(str(gdate_str))
            if last_d is not None and (dt := max(0, (cur_d - last_d).days)) > 0:
                lam_ng, lam_ff = 0.5 ** (dt / 120.0), 0.5 ** (dt / 65.0)
                A_ng *= lam_ng; B_ng *= lam_ng; lg_pts_w *= lam_ng; lg_poss_w *= lam_ng
                for k in ff_acc:
                    ff_acc[k] *= lam_ff
                for k in lg_ff:
                    lg_ff[k] *= lam_ff
            last_d = cur_d

            beta_ng = np.linalg.solve(A_ng + reg_ng, B_ng + reg_ng @ P_ng)[:, 0]
            ng_net = (beta_ng[:n] - float(np.mean(beta_ng[:n]))) - (beta_ng[n : 2 * n] - float(np.mean(beta_ng[n : 2 * n])))

            lg_tov = lg_ff["tov"] / lg_ff["poss"] if lg_ff["poss"] >= 1000.0 else prev_lg_ff["tov"]
            lg_orb = lg_ff["orb"] / lg_ff["orb_ch"] if lg_ff["orb_ch"] >= 500.0 else prev_lg_ff["orb"]
            lg_ftf = lg_ff["ftm"] / lg_ff["fga"] if lg_ff["fga"] >= 1000.0 else prev_lg_ff["ftf"]
            lg_ftr = lg_ff["fta"] / lg_ff["fga"] if lg_ff["fga"] >= 1000.0 else prev_lg_ff["ftr"]
            lg_3p = lg_ff["fg3m"] / lg_ff["fg3a"] if lg_ff["fg3a"] >= 500.0 else prev_lg_3p

            p_p, p_o, p_f = 600.0, 250.0, 500.0
            o_tov = (ff_acc["tov"] + p_p * lg_tov) / (ff_acc["poss"] + p_p)
            d_tov = (ff_acc["opp_tov"] + p_p * lg_tov) / (ff_acc["opp_poss"] + p_p)
            o_orb = (ff_acc["orb"] + p_o * lg_orb) / (ff_acc["orb_ch"] + p_o)
            d_orb = (ff_acc["opp_orb"] + p_o * lg_orb) / (ff_acc["opp_orb_ch"] + p_o)
            o_ftf = (ff_acc["ftm"] + p_f * lg_ftf) / (ff_acc["fga"] + p_f)
            d_ftf = (ff_acc["opp_ftm"] + p_f * lg_ftf) / (ff_acc["opp_fga"] + p_f)
            o_ftr = (ff_acc["fta"] + p_f * lg_ftr) / (ff_acc["fga"] + p_f)
            d_ftr = (ff_acc["opp_fta"] + p_f * lg_ftr) / (ff_acc["opp_fga"] + p_f)
            t_exp_3p = (ff_acc["fg3m"] + 350.0 * lg_3p) / (ff_acc["fg3a"] + 350.0)

            # Phase 1: Emit strictly PIT features BEFORE ingesting outcomes on cur_d
            for r in day_df.itertuples(index=False):
                gid, ht, at = str(r.game_id), str(r.home_team), str(r.away_team)
                hi, ai = idx[ht], idx[at]
                st, is_pi, is_n = int(r.season_type), bool(r.is_playin), bool(r.is_neutral)

                tov_col = (o_tov[ai] - lg_tov) * (d_tov[hi] - lg_tov) - (o_tov[hi] - lg_tov) * (d_tov[ai] - lg_tov)
                orb_col = (o_orb[hi] - lg_orb) * (d_orb[ai] - lg_orb) - (o_orb[ai] - lg_orb) * (d_orb[hi] - lg_orb)
                ftf_col = (o_ftf[hi] - lg_ftf) * (d_ftf[ai] - lg_ftf) - (o_ftf[ai] - lg_ftf) * (d_ftf[hi] - lg_ftf)
                ftr_col = (o_ftr[hi] - lg_ftr) * (d_ftr[ai] - lg_ftr) - (o_ftr[ai] - lg_ftr) * (d_ftr[hi] - lg_ftr)

                sp_3lg = sc_3lg = sp_3tm = sc_3tm = sp_efg = sc_efg = elim_d = ser_t6 = trav_22111 = 0.0
                if st == 3 and not is_pi:
                    pair = (ht, at) if ht < at else (at, ht)
                    sw = series_wins.get(pair, {})
                    s_hw, s_aw = int(sw.get(ht, 0)), int(sw.get(at, 0))
                    elim_d = (1.0 if s_aw == 3 else 0.0) - (1.0 if s_hw == 3 else 0.0)
                    if hist := series_hist.get(pair):
                        sgn = 1.0 if ht == pair[0] else -1.0
                        sp_3lg, sp_3tm, sp_efg = sgn * hist[-1][0], sgn * hist[-1][1], sgn * hist[-1][2]
                        sc_3lg = sgn * float(np.mean([h[0] for h in hist]))
                        sc_3tm = sgn * float(np.mean([h[1] for h in hist]))
                        sc_efg = sgn * float(np.mean([h[2] for h in hist]))
                    ser_t6 = (po_series_top6_min.get((pair, ht), 0.0) - po_series_top6_min.get((pair, at), 0.0)) / 100.0
                    if not is_n:
                        trav_22111 = (
                            travel_map[(ht, t_last_venue[at] or at)][0] - travel_map[(ht, t_last_venue[ht] or ht)][0]
                        ) / 1000.0

                records.append({
                    "game_id": gid,
                    "orb_collision_diff": float(orb_col),
                    "ftf_collision_diff": float(ftf_col),
                    "ftr_collision_diff": float(ftr_col),
                    "tov_collision_diff": float(tov_col),
                    "series_prev_3p_lg_luck_diff": float(sp_3lg),
                    "series_cum_3p_lg_luck_diff": float(sc_3lg),
                    "series_prev_3p_luck_diff": float(sp_3tm),
                    "series_cum_3p_luck_diff": float(sc_3tm),
                    "series_prev_efg_luck_diff": float(sp_efg),
                    "series_cum_efg_luck_diff": float(sc_efg),
                    "non_gt_adj_net_diff": float(ng_net[hi] - ng_net[ai]),
                    "elim_game_home_diff": float(elim_d),
                    "series_cum_min_top6_diff": float(ser_t6),
                    "travel_22111_fatigue": float(trav_22111),
                })

            # Phase 2: Ingest outcomes strictly AFTER emitting cur_d
            lg_o_cur = (lg_pts_w / lg_poss_w) if lg_poss_w >= 200.0 else prev_lg_ortg
            for r in day_df.itertuples(index=False):
                gid, ht, at = str(r.game_id), str(r.home_team), str(r.away_team)
                hi, ai = idx[ht], idx[at]
                st, is_pi, is_n = int(r.season_type), bool(r.is_playin), bool(r.is_neutral)
                hca_s = 0.0 if is_n else 1.0

                ng_rec = ng_map.get(gid)
                if ng_rec is not None and ng_rec[2] >= 35.0 and ng_rec[3] >= 35.0:
                    hp, ap, hpos, apos, h3m, h3a, a3m, a3a = ng_rec
                    p_avg = 0.5 * (hpos + apos)
                else:
                    hp, ap = float(r.home_score), float(r.away_score)
                    p_avg = max(60.0, min(160.0, 0.5 * (float(r.home_poss_est) + float(r.away_poss_est))))
                    hpos = apos = p_avg
                    h3m, h3a, a3m, a3a = float(r.home_fg3m), float(r.home_fg3a), float(r.away_fg3m), float(r.away_fg3a)

                ho_r, ao_r = 100.0 * hp / hpos, 100.0 * ap / apos
                sh14 = 0.5 * ((ho_r - ao_r) - _soft_cap_delta(ho_r - ao_r, 14.0))
                ho14 = (ho_r - sh14) - 0.65 * (3.0 * (h3m - h3a * t_exp_3p[hi]) * (100.0 / hpos))
                ao14 = (ao_r + sh14) - 0.65 * (3.0 * (a3m - a3a * t_exp_3p[ai]) * (100.0 / apos))
                wt = p_avg / 100.0
                rank1_od_update(A_ng, B_ng, hi, ai, n, hca_s, wt, np.array([ho14 - lg_o_cur]), np.array([ao14 - lg_o_cur]))
                lg_pts_w += hp + ap; lg_poss_w += 2.0 * wt

                poss_g = max(60.0, min(160.0, 0.5 * (float(r.home_poss_est) + float(r.away_poss_est))))
                hfga, afga = max(1.0, float(r.home_fga)), max(1.0, float(r.away_fga))
                htov, atov = float(r.home_tov), float(r.away_tov)
                horb, aorb = float(r.home_orb), float(r.away_orb)
                horb_ch, aorb_ch = max(1.0, horb + float(r.away_drb)), max(1.0, aorb + float(r.home_drb))
                hftm, aftm, hfta, afta = float(r.home_ftm), float(r.away_ftm), float(r.home_fta), float(r.away_fta)

                for k, hv, av in (
                    ("tov", htov, atov), ("poss", poss_g, poss_g), ("orb", horb, aorb), ("orb_ch", horb_ch, aorb_ch),
                    ("ftm", hftm, aftm), ("fta", hfta, afta), ("fga", hfga, afga),
                ):
                    ff_acc[k][hi] += hv; ff_acc[k][ai] += av
                    ff_acc["opp_" + k][hi] += av; ff_acc["opp_" + k][ai] += hv
                    lg_ff[k] += hv + av
                ff_acc["fg3m"][hi] += float(r.home_fg3m); ff_acc["fg3m"][ai] += float(r.away_fg3m)
                ff_acc["fg3a"][hi] += float(r.home_fg3a); ff_acc["fg3a"][ai] += float(r.away_fg3a)
                lg_ff["fg3m"] += float(r.home_fg3m) + float(r.away_fg3m)
                lg_ff["fg3a"] += float(r.home_fg3a) + float(r.away_fg3a)

                if st == 3 and not is_pi:
                    pair = (ht, at) if ht < at else (at, ht)
                    sgn = 1.0 if ht == pair[0] else -1.0
                    sw = series_wins.setdefault(pair, {ht: 0, at: 0})
                    win = ht if int(r.home_win) == 1 else at
                    sw[win] = sw.get(win, 0) + 1
                    h3_lg = 3.0 * (float(r.home_fg3m) - float(r.home_fg3a) * lg_3p) * (100.0 / poss_g)
                    a3_lg = 3.0 * (float(r.away_fg3m) - float(r.away_fg3a) * lg_3p) * (100.0 / poss_g)
                    h3_tm = 3.0 * (float(r.home_fg3m) - float(r.home_fg3a) * t_exp_3p[hi]) * (100.0 / poss_g)
                    a3_tm = 3.0 * (float(r.away_fg3m) - float(r.away_fg3a) * t_exp_3p[ai]) * (100.0 / poss_g)
                    sqr = sq_map.get(gid)
                    efg_lk = 100.0 * (sqr[0] - sqr[1]) if sqr is not None else 0.0
                    series_hist.setdefault(pair, []).append((
                        sgn * max(-30.0, min(30.0, h3_lg - a3_lg)),
                        sgn * max(-30.0, min(30.0, h3_tm - a3_tm)),
                        sgn * max(-25.0, min(25.0, efg_lk)),
                    ))
                    for tid_s in (ht, at):
                        t6 = float(sum(sorted(pb_by_gt.get((gid, tid_s), []), reverse=True)[:6]))
                        po_series_top6_min[(pair, tid_s)] = po_series_top6_min.get((pair, tid_s), 0.0) + t6
                if not is_n:
                    t_last_venue[ht] = ht; t_last_venue[at] = ht

        if lg_poss_w >= 200.0:
            prev_lg_ortg = lg_pts_w / lg_poss_w
        if lg_ff["fg3a"] >= 500.0:
            prev_lg_3p = lg_ff["fg3m"] / lg_ff["fg3a"]
        if lg_ff["poss"] >= 1000.0:
            prev_lg_ff = {
                "tov": lg_ff["tov"] / lg_ff["poss"],
                "orb": lg_ff["orb"] / max(1.0, lg_ff["orb_ch"]),
                "ftf": lg_ff["ftm"] / max(1.0, lg_ff["fga"]),
                "ftr": lg_ff["fta"] / max(1.0, lg_ff["fga"]),
            }

    return pd.DataFrame(records)


def build_multiseason_top7_od_rapm(
    games_df: "pd.DataFrame",
    pbox_df: "pd.DataFrame",
    stints_df: "pd.DataFrame",
    *,
    seasons: Sequence[int] = tuple(range(2015, 2027)),
    half_life_days: float = V4_MS_RAPM_HALF_LIFE_DAYS,
) -> "pd.DataFrame":
    """Strictly PIT multi-season (2.5-yr decay) Stint Top-7 O/D-RAPM with G1-only load-mgmt guard."""
    import pandas as pd
    from ml.player_impact_helpers import iso_date_ordinal
    from ml.stint_rapm_pit import StintRAPMConfig, _PITStintRAPMEngine, _index_stints_by_date, _prepare_od_pbox_by_date

    s_set, max_s = set(int(s) for s in seasons), max(int(s) for s in seasons)
    cfg = StintRAPMConfig(half_life_days=half_life_days, lambda_off=55.0, lambda_def=85.0)
    g_sub = games_df[games_df["season"].isin(s_set)].copy()
    p_sub = pbox_df[pbox_df["season"].isin(s_set)].copy()
    st_sub = stints_df[stints_df["season"] <= max_s].copy()

    ordered, tm_min_sum, pb_by_date = _prepare_od_pbox_by_date(g_sub, p_sub)
    st_by_date = _index_stints_by_date(st_sub)
    engine = _PITStintRAPMEngine(cfg)

    top7_mins = (40.0, 38.0, 36.0, 33.0, 31.0, 24.0, 20.0)
    t_po_gp: Dict[Tuple[int, str], int] = {}
    records: List[Dict[str, Any]] = []

    for game_date, grp in ordered.groupby("game_date", sort=True):
        date_str = str(game_date)[:10]
        day_rows = list(grp.itertuples(index=False))
        engine.advance_date_before_emit(max(int(r.season) for r in day_rows), iso_date_ordinal(date_str))

        for r in day_rows:
            s, gid, ht, at, st_type = int(r.season), str(r.game_id), str(r.home_team), str(r.away_team), int(r.season_type)
            if st_type not in (2, 3):
                continue

            def _top7_od(tid: str) -> Tuple[float, float]:
                po_g1 = (st_type == 3) and (t_po_gp.get((s, tid), 0) == 0)
                _, roster = engine.snapshot_team(s, tid, playoff_g1_mode=po_g1)
                pace_sc = engine._team_pace(s, tid) / 100.0
                cands = []
                for pl in roster:
                    ps = engine.players.get(str(pl["player_id"]))
                    if ps is None:
                        continue
                    ov, dv = engine.player_od(ps)[:2]
                    mpg_v = float(pl["mpg"])
                    if mpg_v >= 6.0:
                        cands.append((ov + dv, mpg_v, ov, dv))
                cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
                o7 = d7 = used = 0.0
                for idx7, (_, _, ov, dv) in enumerate(cands[:7]):
                    o7 += (top7_mins[idx7] / 48.0) * ov
                    d7 += (top7_mins[idx7] / 48.0) * dv
                    used += top7_mins[idx7]
                if used < 240.0:
                    rem = (240.0 - used) / 48.0
                    o7 += rem * (cands[7][2] if len(cands) > 7 else cfg.replacement_o)
                    d7 += rem * (cands[7][3] if len(cands) > 7 else cfg.replacement_d)
                return o7 * pace_sc, d7 * pace_sc

            ho7, hd7 = _top7_od(ht)
            ao7, ad7 = _top7_od(at)
            records.append({"game_id": gid, "ms_top7_orapm_diff": ho7 - ao7, "ms_top7_drapm_diff": hd7 - ad7})

        engine.ingest_date(day_rows, pb_by_date.get(date_str, {}), tm_min_sum, st_by_date.get(date_str, {}))
        for r in day_rows:
            if int(r.season_type) == 3:
                s = int(r.season)
                t_po_gp[(s, str(r.home_team))] = t_po_gp.get((s, str(r.home_team)), 0) + 1
                t_po_gp[(s, str(r.away_team))] = t_po_gp.get((s, str(r.away_team)), 0) + 1

    return pd.DataFrame(records)


def build_playoffs_v4_pit_dataset(
    *,
    games_df: Optional["pd.DataFrame"] = None,
    pbox_df: Optional["pd.DataFrame"] = None,
    stints_df: Optional["pd.DataFrame"] = None,
    sq_table_df: Optional["pd.DataFrame"] = None,
    ctx_df: Optional["pd.DataFrame"] = None,
    seasons: Sequence[int] = tuple(range(2015, 2027)),
    raw_dir: Path = RAW_DATA_DIR,
) -> "pd.DataFrame":
    """Join strictly PIT Playoffs v3 dataset with v4 Four-Factors, in-series luck & multi-season Top-7 O/D-RAPM."""
    import pandas as pd
    from ml.playoff_features import load_arenas_geo
    from ml.playoff_v3 import build_playoffs_v3_pit_dataset
    from ml.shot_quality_pit import build_pit_shot_quality_table
    from ml.stint_rapm_pit import build_or_load_pbp_stints

    if games_df is None:
        games_df = pd.read_parquet(raw_dir / "canonical_games.parquet")
    if pbox_df is None:
        pbox_df = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    if stints_df is None:
        stints_df, _ = build_or_load_pbp_stints(games_df, pbox_df, raw_dir=raw_dir)
    if sq_table_df is None:
        sq_table_df = build_pit_shot_quality_table(games_df, cache_path=raw_dir / "pit_shot_quality.parquet")

    base = build_playoffs_v3_pit_dataset(
        games_df=games_df, pbox_df=pbox_df, stints_df=stints_df, sq_table_df=sq_table_df,
        ctx_df=ctx_df, seasons=seasons, raw_dir=raw_dir,
    )
    geo = load_arenas_geo()
    extra = build_playoffs_v4_extra_features(games_df, stints_df, sq_table_df, pbox_df, geo, seasons=seasons)
    ms_od = build_multiseason_top7_od_rapm(games_df, pbox_df, stints_df, seasons=seasons)

    df = base.merge(extra, on="game_id", how="left").merge(ms_od, on="game_id", how="left")
    new_cols = [c for c in list(extra.columns) + list(ms_od.columns) if c != "game_id"]
    for c in new_cols:
        df[c] = df[c].fillna(0.0)
    return df


def verify_playoffs_v4_zero_leakage(*, season: int = 2025, raw_dir: Path = RAW_DATA_DIR) -> Dict[str, Any]:
    """Mutate future games, box scores, shot-quality, stints & PBP >= cutoff; assert 0.0 drift <= cutoff on ALL 26 v4 features."""
    import numpy as np
    import pandas as pd
    from ml.nba_context_pit import _load_all_pbp_stats, _load_schedule_context, build_pit_nba_context
    from ml.shot_quality_pit import build_pit_shot_quality_table
    from ml.stint_rapm_pit import build_or_load_pbp_stints

    games = pd.read_parquet(raw_dir / "canonical_games.parquet")
    pbox = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    g_s = games[games["season"] == season].copy().reset_index(drop=True)
    p_s = pbox[pbox["season"] == season].copy().reset_index(drop=True)
    sq_s = build_pit_shot_quality_table(games, cache_path=raw_dir / "pit_shot_quality.parquet")
    sq_s = sq_s[sq_s["season"] == season].copy().reset_index(drop=True)
    st_all, _ = build_or_load_pbp_stints(games, pbox, raw_dir=raw_dir)
    st_s = st_all[st_all["season"] == season].copy().reset_index(drop=True)

    po_dates = sorted(g_s[g_s["season_type"] == 3]["game_date"].astype(str).unique().tolist())
    cutoff = po_dates[len(po_dates) // 2]
    gids = set(g_s["game_id"].astype(str).tolist())
    sched_base = _load_schedule_context([season], gids, raw_dir=raw_dir)
    pbp_base = _load_all_pbp_stats([season], gids, raw_dir=raw_dir)
    ctx_orig = build_pit_nba_context(g_s, raw_dir=raw_dir, cache_path=None, use_cache=False, save_cache=False, sched_lookup=sched_base, pbp_lookup=pbp_base)
    df_orig = build_playoffs_v4_pit_dataset(games_df=g_s, pbox_df=p_s, stints_df=st_s, sq_table_df=sq_s, ctx_df=ctx_orig, seasons=(season,), raw_dir=raw_dir)

    rng = np.random.default_rng(77)
    g_mut, p_mut, sq_mut, st_mut = g_s.copy(), p_s.copy(), sq_s.copy(), st_s.copy()
    mg = g_mut["game_date"].astype(str) >= cutoff
    g_mut.loc[mg, ["home_score", "away_score", "margin_home", "home_win", "home_fg3m", "home_orb", "home_ftm"]] = [210, 45, 165, 1, 28, 25, 35]
    p_mut.loc[p_mut["game_date"].astype(str) >= cutoff, ["pts", "plus_minus"]] = [85.0, 60.0]
    msq = sq_mut["game_date"].astype(str) >= cutoff
    for col in ("fg_pts", "opp_fg_pts", "x_fg_pts", "mid_fgm", "opp_mid_fgm", "fg3a", "opp_fg3a"):
        if col in sq_mut.columns:
            sq_mut.loc[msq, col] = sq_mut.loc[msq, col] * 1.8 + 5.0
    st_mut.loc[st_mut["game_date"].astype(str) >= cutoff, "home_pts"] += 12
    ge_gids = set(g_mut.loc[mg, "game_id"].astype(str).tolist())
    pbp_mut = {g: ({k: float(v * rng.uniform(0.3, 2.2) + 4.0) for k, v in d.items()} if g in ge_gids else d) for g, d in pbp_base.items()}
    ctx_mut = build_pit_nba_context(g_mut, raw_dir=raw_dir, cache_path=None, use_cache=False, save_cache=False, sched_lookup=sched_base, pbp_lookup=pbp_mut)
    df_mut = build_playoffs_v4_pit_dataset(games_df=g_mut, pbox_df=p_mut, stints_df=st_mut, sq_table_df=sq_mut, ctx_df=ctx_mut, seasons=(season,), raw_dir=raw_dir)

    cols = list(PLAYOFF_V4_FEATURES)
    k_o, k_m = df_orig["game_date"].astype(str) <= cutoff, df_mut["game_date"].astype(str) <= cutoff
    f_o, f_m = df_orig["game_date"].astype(str) > cutoff, df_mut["game_date"].astype(str) > cutoff
    max_diff = float(np.max(np.abs(df_orig.loc[k_o, cols].to_numpy(dtype=np.float64) - df_mut.loc[k_m, cols].to_numpy(dtype=np.float64))))
    fut_diff = float(np.max(np.abs(df_orig.loc[f_o, cols].to_numpy(dtype=np.float64) - df_mut.loc[f_m, cols].to_numpy(dtype=np.float64))))
    return {
        "season": int(season), "cutoff_date": cutoff, "checked_rows_le_cut": int(k_o.sum()),
        "mutated_games_ge_cut": int(mg.sum()), "max_abs_diff_le_cut": max_diff,
        "future_mutation_effect": round(fut_diff, 4), "passed": bool(max_diff <= 1e-12 and fut_diff > 0.5),
    }


# ---------------------------------------------------------------------------
# 2-Stage Bayesian Transfer Win-Prob + 2-Stage Bayesian Transfer Margin
# ---------------------------------------------------------------------------


def fit_bayesian_transfer_margin_v4(
    tr_df: "pd.DataFrame",
    target_season: int,
    rs_feats: Sequence[str] = PLAYOFF_V4_RS_FEATURES,
    delta_feats: Sequence[str] = PLAYOFF_V4_DELTA_FEATURES,
    *,
    decay: float = V4_DECAY,
    rs_l2: float = V4_MARGIN_RS_L2,
    alpha_l2: float = V4_MARGIN_ALPHA_L2,
    hca_l2: float = V4_MARGIN_HCA_L2,
    delta_l2: float = V4_MARGIN_DELTA_L2,
    po_stds: Optional["np.ndarray"] = None,
) -> Tuple[List[float], float]:
    """2-stage Bayesian Transfer Ridge for Point-Differential Margin collapsed to `ordered` features."""
    import numpy as np
    from ml.playoff_model import _standardize_matrix

    rs, po = tr_df[tr_df["season_type"] == 2], tr_df[tr_df["season_type"] == 3]
    rs_cols = tuple(rs_feats) + ("is_home",)
    X_rs, stds_rs = _standardize_matrix(rs, rs_cols)
    X_po_rs, _ = _standardize_matrix(po, rs_cols, stds=stds_rs)
    w_rs = np.power(decay, (target_season - 1) - rs["season"].to_numpy(dtype=np.float64))
    w_po = np.power(decay, (target_season - 1) - po["season"].to_numpy(dtype=np.float64))
    w_rs, w_po = w_rs / max(1e-9, float(np.mean(w_rs))), w_po / max(1e-9, float(np.mean(w_po)))

    Xr_w = X_rs * np.sqrt(w_rs)[:, None]
    yr_w = rs["margin_home"].to_numpy(dtype=np.float64) * np.sqrt(w_rs)
    pen_rs = np.eye(len(rs_cols), dtype=np.float64) * rs_l2
    pen_rs[-1, -1] = 1.0
    c_rs = np.linalg.solve(Xr_w.T @ Xr_w + pen_rs, Xr_w.T @ yr_w)
    m_rs_po, hca_rs = X_po_rs[:, :-1] @ c_rs[:-1], float(c_rs[-1])

    parts = [m_rs_po[:, None], po["is_home"].to_numpy(dtype=np.float64)[:, None]]
    stds_d = np.array([], dtype=np.float64)
    if delta_feats:
        Xd_po, stds_d = _standardize_matrix(po, delta_feats)
        parts.append(Xd_po)
    X2 = np.hstack(parts)
    X2_w = X2 * np.sqrt(w_po)[:, None]
    y2_w = po["margin_home"].to_numpy(dtype=np.float64) * np.sqrt(w_po)
    prior2 = np.zeros(X2.shape[1], dtype=np.float64)
    prior2[0], prior2[1] = 1.0, hca_rs
    pen2 = np.diag([alpha_l2, hca_l2] + [delta_l2] * len(delta_feats))
    c2 = np.linalg.solve(X2_w.T @ X2_w + pen2, X2_w.T @ y2_w + pen2 @ prior2)

    slopes: Dict[str, float] = {}
    for f, c, s in zip(rs_feats, c_rs[:-1], stds_rs[:-1]):
        slopes[f] = slopes.get(f, 0.0) + float(c2[0] * c / s)
    slopes["is_home"] = float(c2[1])
    for f, c, s in zip(delta_feats, c2[2:], stds_d):
        slopes[f] = slopes.get(f, 0.0) + float(c / s)

    ordered = list(dict.fromkeys(list(rs_feats) + ["is_home"] + list(delta_feats)))
    X_mp, stds_use = _standardize_matrix(po, ordered, stds=po_stds)
    margin_coef = np.array([float(slopes[f] * s) for f, s in zip(ordered, stds_use)], dtype=np.float64)
    sigma_margin = float(np.clip(np.std(po["margin_home"].to_numpy(dtype=np.float64) - X_mp @ margin_coef), 11.0, 15.0))
    return [float(c) for c in margin_coef], round(sigma_margin, 3)


def fit_playoffs_v4_fold(
    tr_df: "pd.DataFrame",
    target_season: int,
    rs_feats: Sequence[str] = PLAYOFF_V4_RS_FEATURES,
    delta_feats: Sequence[str] = PLAYOFF_V4_DELTA_FEATURES,
    *,
    link: str = "logit",
    decay: float = V4_DECAY,
    rs_l2: float = V4_RS_L2,
    alpha_l2: float = V4_ALPHA_L2,
    hca_l2: float = V4_HCA_L2,
    delta_l2: float = V4_DELTA_L2,
) -> Dict[str, Any]:
    """Fit Playoffs v4 2-stage Bayesian Transfer win-prob + 2-stage BT margin model."""
    import numpy as np
    from ml.playoff_model import fit_bayesian_transfer_model

    mod = fit_bayesian_transfer_model(
        tr_df, target_season, rs_feats=rs_feats, delta_feats=delta_feats,
        link=link, decay=decay, rs_l2=rs_l2, alpha_l2=alpha_l2, hca_l2=hca_l2, delta_l2=delta_l2,
    )
    m_coef, sig_m = fit_bayesian_transfer_margin_v4(
        tr_df, target_season, rs_feats=rs_feats, delta_feats=delta_feats,
        decay=decay, po_stds=np.asarray(mod["std"], dtype=np.float64),
    )
    mod["margin_coef"] = m_coef
    mod["sigma_margin"] = sig_m
    return mod


def _score_margin_vec(mod: Dict[str, Any], df: "pd.DataFrame") -> "np.ndarray":
    import numpy as np

    m = np.zeros(len(df), dtype=np.float64)
    neut = df["is_neutral"].to_numpy(dtype=bool)
    for f, c, s in zip(mod["features"], mod["margin_coef"], mod["std"]):
        v = df[f].to_numpy(dtype=np.float64)
        m += (c / s) * (np.where(neut, 0.0, v) if f in _NEUTRAL_ZERO_FEATURES else v)
    return m


def _series_pseq_v4(
    s: Dict[str, Any], mod: Dict[str, Any], temp: float,
    travel_map: Dict[Tuple[str, str], Tuple[float, float, float]], use_fatigue: bool = True,
) -> List[float]:
    g1, higher, lower, neut = s["g1_row"], s["higher"], s["lower"], s["is_neutral"]
    alt_h, alt_l = (0.0, 0.0) if neut else (travel_map[(higher, lower)][2], travel_map[(lower, higher)][2])
    slopes, link = mod["slopes"], mod["link"]
    z_base = sum(w * float(g1[f]) for f, w in slopes.items() if f not in _SERIES_SKIP_FEATURES)
    hca = 0.0 if neut else float(slopes.get("is_home", 0.0))
    w_alt, w_rest = float(slopes.get("altitude_shock", 0.0)), float(slopes.get("rest_diff", 0.0))
    w_fat = float(slopes.get("prior_round_games_g12_diff", 0.0)) if use_fatigue else 0.0
    inv_t = 1.0 / max(1e-6, float(temp))
    return [
        apply_link_scalar(
            ((z_base + hca + w_alt * alt_h if host == "H" else z_base - hca - w_alt * alt_l)
             + (w_rest * float(g1["rest_diff"]) if gi == 1 else 0.0)
             + (w_fat * float(g1["prior_round_games_g12_diff"]) if gi <= 2 else 0.0)) * inv_t,
            link,
        )
        for gi, host in enumerate(("H", "H", "A", "A", "H", "A", "H"), start=1)
    ]


def _build_playoffs_v4_artifact(
    model: Dict[str, Any], temp: float, train_seasons: List[int], holdout_seasons: List[int],
    metrics_payload: Dict[str, Dict[str, float]], metadata_payload: Dict[str, Any],
) -> ModelArtifact:
    n_f, stds_r = len(model["features"]), [round(float(s), 10) for s in model["std"]]
    # Use kind="nba_playoffs_v3", version="4.0.0" for strict ModelArtifact contract compatibility
    # without touching api/shared/contracts.py (metadata["model_family"] = "nba_playoffs_v4").
    art = ModelArtifact(
        schema_version=1, kind="nba_playoffs_v3", version="4.0.0",
        trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=train_seasons, val_seasons=[], holdout_seasons=holdout_seasons,
        link=model["link"], sigma_margin=float(model["sigma_margin"]),
        linear=LinearBlock(features=list(model["features"]), coef=[round(float(c), 10) for c in model["coef"]], mean=[0.0] * n_f, std=stds_r, intercept=0.0),
        margin_linear=LinearBlock(features=list(model["features"]), coef=[round(float(c), 10) for c in model["margin_coef"]], mean=[0.0] * n_f, std=stds_r, intercept=0.0),
        calibration={"home": CalibrationBlock(temp=round(float(temp), 6), intercept=0.0), "neutral": CalibrationBlock(temp=round(float(temp), 6), intercept=0.0)},
        metrics=metrics_payload, metadata=metadata_payload,
    )
    return art.model_copy(update={"sha256": compute_inf_sha256(art)})

