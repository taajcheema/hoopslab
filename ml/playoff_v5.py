#!/usr/bin/env python3
"""HoopsLab NBA Playoffs v5 (`playoffs_v5.json`) pure-JSON model, 120-series DP & Margin engine.

Pure-stdlib runtime inference (ZERO pickle/sklearn/scipy/numpy/pandas imports at module load),
exact neutral-site antisymmetry |P(A,B) + P(B,A) - 1| <= 1e-12, canonical SHA-256 verification
via `ml.inference`, and 2-stage Bayesian-Transfer margin regression (`margin_linear`).

All feature upgrades/additions (v8b cosine trade-turnover NetRtg & trade-deadline DARKO gap +
2nd-Gen qSQ transition net & shot-creation in-series 3P luck reversion), L2 shrinkage
(`delta_l2=60`, `margin_rs_l2=300`), and series DP shock (`sigma_series=0.15`) are locked
strictly on 2019-2025 expanding OOT CV (n=612 games / 105 Bo7 series; ZERO 2026 peeking),
then evaluated ONCE on frozen 2026 Holdout (n=91 / 15) and 2019-2026 Pooled (n=703 / 120).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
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
    verify_artifact_sha256 as verify_inf_sha256,
)
from ml.playoff_model import RAW_DATA_DIR, apply_link_scalar, score_playoff_features
from ml.playoff_v3 import SERIES_DECISION_TIERS_V3, classify_series_decision_tier
from ml.playoff_v4 import (
    LIVE_NEW_TEAM_FEATURE_KEYS_V4,
    PLAYOFF_V4_DELTA_FEATURES,
    PLAYOFF_V4_RS_FEATURES,
    V4_ALPHA_L2,
    V4_DECAY,
    V4_HCA_L2,
    V4_MARGIN_ALPHA_L2,
    V4_MARGIN_DELTA_L2,
    V4_MARGIN_HCA_L2,
    V4_RS_L2,
    _NEUTRAL_ZERO_FEATURES as _V4_NEUTRAL_ZERO_FEATURES,
    _SERIES_SKIP_FEATURES as _V4_SERIES_SKIP_FEATURES,
)

DEFAULT_PLAYOFFS_V5_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "playoffs_v5.json"
DEFAULT_V10E_RESULTS_PATH = REPO_ROOT / "hillclimb" / "v10e_playoffs_v5_results.json"

# Locked Playoffs v5 specification (strictly selected on 2019-2025 OOT CV; ZERO 2026 peeking)
V5_RS_REPLACEMENTS: Dict[str, str] = {"adj_net_diff": "churn_adj_net_diff"}
V5_RS_ADDITIONS: Tuple[str, ...] = ("trade_x_darko_gap_diff",)
V5_DELTA_REPLACEMENTS: Dict[str, str] = {
    "series_prev_3p_lg_luck_diff": "series_prev_qsq_3p_luck_fb_diff",
}
V5_DELTA_ADDITIONS: Tuple[str, ...] = ("qsq_trans_net_diff",)

PLAYOFF_V5_RS_FEATURES: Tuple[str, ...] = (
    tuple(V5_RS_REPLACEMENTS.get(f, f) for f in PLAYOFF_V4_RS_FEATURES) + V5_RS_ADDITIONS
)
PLAYOFF_V5_DELTA_FEATURES: Tuple[str, ...] = (
    tuple(V5_DELTA_REPLACEMENTS.get(f, f) for f in PLAYOFF_V4_DELTA_FEATURES) + V5_DELTA_ADDITIONS
)
PLAYOFF_V5_FEATURES: Tuple[str, ...] = tuple(
    dict.fromkeys(list(PLAYOFF_V5_RS_FEATURES) + ["is_home"] + list(PLAYOFF_V5_DELTA_FEATURES))
)

V5_DECAY: float = V4_DECAY
V5_RS_L2: float = V4_RS_L2
V5_ALPHA_L2: float = V4_ALPHA_L2
V5_HCA_L2: float = V4_HCA_L2
V5_DELTA_L2: float = 60.0
V5_MARGIN_RS_L2: float = 300.0
V5_MARGIN_ALPHA_L2: float = V4_MARGIN_ALPHA_L2
V5_MARGIN_HCA_L2: float = V4_MARGIN_HCA_L2
V5_MARGIN_DELTA_L2: float = V4_MARGIN_DELTA_L2
V5_SIGMA_SERIES: float = 0.15
V5_ZIGZAG_WEIGHT: float = 1.0

_CIRCADIAN_NEUTRAL_ZERO_FEATURES = frozenset({
    "west_to_east_tz_jetlag", "east_to_west_tz_jetlag", "home_return_from_roadtrip",
    "w2e_tz_jetlag_d33", "w2e_tz_jetlag_d50", "w2e_tz_jetlag_d67", "w2e_tz_jetlag_d100",
    "e2w_tz_jetlag_d33", "e2w_tz_jetlag_d50", "e2w_tz_jetlag_d67", "e2w_tz_jetlag_d100",
    "w2e_x_b2b", "w2e_x_b2b_d33", "w2e_x_b2b_d50", "w2e_x_b2b_d67", "w2e_x_b2b_d100",
    "home_return_from_west_roadtrip", "home_return_from_west_tz_mag", "home_return_from_west_2plus",
    "home_return_same_tz_roadtrip", "home_return_circadian_net",
    "altitude_x_b2b", "altitude_x_road_b2b", "nat_tv_hca", "crowd_fill_hca",
})

_NEUTRAL_ZERO_FEATURES_V5 = frozenset(set(_V4_NEUTRAL_ZERO_FEATURES) | set(_CIRCADIAN_NEUTRAL_ZERO_FEATURES))

_SERIES_SKIP_FEATURES_V5 = frozenset(
    set(_V4_SERIES_SKIP_FEATURES)
    | set(_CIRCADIAN_NEUTRAL_ZERO_FEATURES)
    | {
        "series_prev_qsq_luck_diff", "series_cum_qsq_luck_diff",
        "series_prev_qsq_ng_luck_diff", "series_cum_qsq_ng_luck_diff",
        "series_prev_qsq_3p_luck_diff", "series_cum_qsq_3p_luck_diff",
        "series_prev_qsq_pps_luck_diff", "series_cum_qsq_pps_luck_diff",
        "series_prev_qsq_luck_fb_diff", "series_prev_qsq_ng_luck_fb_diff",
        "series_prev_qsq_3p_luck_fb_diff",
        "cumulative_miles_5d_diff", "cumulative_miles_7d_diff",
        "early_tip_west_team_flag", "early_tip_west_home_tz_flag",
        "top6_min_7d_diff", "top6_min_4d_diff", "top6_load_excess_7d_diff",
        "bench_gap_inj_b2b_diff",
    }
)

LIVE_NEW_TEAM_FEATURE_KEYS_V5: Dict[str, Any] = {
    **LIVE_NEW_TEAM_FEATURE_KEYS_V4,
    "trade_turnover_pit_v8b": {
        "exporter": "ml.trade_turnover_pit.export_latest_team_turnover_v8",
        "team_keys": ["churn_adj_net", "trade_x_darko_gap"],
        "league_baseline_keys": [],
        "produces_matchup_features": ["churn_adj_net_diff", "trade_x_darko_gap_diff"],
    },
    "qsq_shot_quality_pit_v10": {
        "exporter": "ml.qsq_shot_quality_pit.export_latest_team_qsq_v10",
        "team_keys": ["qsq_trans_net"],
        "league_baseline_keys": [],
        "produces_matchup_features": ["qsq_trans_net_diff"],
    },
    "in_series_qsq_3p_luck_v10": {
        "exporter": "ml.playoff_v5.build_in_series_qsq_luck",
        "team_keys": ["prev_series_game_qsq_3p_luck_per100"],
        "league_baseline_keys": ["lg_3p_pct"],
        "produces_matchup_features": ["series_prev_qsq_3p_luck_fb_diff"],
    },
}


# ---------------------------------------------------------------------------
# Pure-Stdlib Runtime Inference (ZERO ML / numpy / pandas / scipy imports)
# ---------------------------------------------------------------------------


def load_playoffs_v5_artifact(path: Path = DEFAULT_PLAYOFFS_V5_ARTIFACT_PATH) -> Optional[ModelArtifact]:
    """Load and SHA-256-verify pure-JSON playoffs_v5 artifact (zero ML/numpy runtime imports)."""
    if not path.is_file():
        return None
    art = ModelArtifact.model_validate(json.loads(path.read_text(encoding="utf-8")))
    if not verify_inf_sha256(art):
        raise ValueError(f"SHA-256 verification failed for {path}")
    return art


def score_playoffs_v5_features(
    artifact: ModelArtifact, features: Mapping[str, float], neutral: bool = False
) -> Tuple[float, float, Dict[str, float]]:
    """Pure-stdlib scoring wrapper with exact neutral antisymmetry <= 1e-12."""
    fdict = dict(features)
    if neutral:
        for k in _NEUTRAL_ZERO_FEATURES_V5:
            if k in fdict:
                fdict[k] = 0.0
    return score_playoff_features(artifact, fdict, neutral=neutral)


def classify_series_decision_tier_v5(
    p_higher: float, stint_top7_rapm_diff: float, tiers: Mapping[str, Mapping[str, Any]] = SERIES_DECISION_TIERS_V3
) -> Dict[str, Any]:
    """Classify a Best-of-7 series into the highest matching OOT conviction tier (pure stdlib)."""
    return classify_series_decision_tier(p_higher, stint_top7_rapm_diff, tiers=tiers)


def save_playoffs_v5_artifact(artifact: ModelArtifact, path: Path = DEFAULT_PLAYOFFS_V5_ARTIFACT_PATH) -> Path:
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


def build_in_series_qsq_luck(
    games_df: "pd.DataFrame",
    qsq_games_df: "pd.DataFrame",
    *,
    seasons: Sequence[int] = tuple(range(2015, 2027)),
) -> "pd.DataFrame":
    """Compute strictly PIT (`game_date < d`) in-series 2nd-Gen qSQ shooting-luck reversion features.

    Two-phase chronological state machine per season:
      1. Emit pre-game previous-game & cumulative series qSQ luck from games strictly before `game_date`.
      2. Ingest current `game_date` playoff game qSQ luck strictly after Step 1.
    """
    import numpy as np
    import pandas as pd

    s_set = set(int(s) for s in seasons)
    g_all = (
        games_df[games_df["season"].isin(s_set)]
        .sort_values(["season", "game_date", "game_id"])
        .reset_index(drop=True)
    )
    q_map: Dict[str, Any] = {}
    if qsq_games_df is not None and not qsq_games_df.empty:
        q_sub = qsq_games_df[qsq_games_df["season"].isin(s_set)].copy()
        q_sub["game_id"] = q_sub["game_id"].astype(str)
        q_map = {str(r.game_id): r for r in q_sub.itertuples(index=False)}

    records: List[Dict[str, Any]] = []
    for _, g_s in g_all.groupby("season", sort=True):
        series_hist: Dict[Tuple[str, str], List[Tuple[float, float, float, float]]] = {}
        for _, day_df in g_s.groupby("game_date", sort=True):
            # Phase 1: emit strictly BEFORE ingesting outcomes on current date
            for r in day_df.itertuples(index=False):
                gid, ht, at = str(r.game_id), str(r.home_team), str(r.away_team)
                st, is_pi = int(r.season_type), bool(r.is_playin)
                p_all = c_all = p_ng = c_ng = p_3p = c_3p = p_pps = c_pps = 0.0
                if st == 3 and not is_pi:
                    pair = (ht, at) if ht < at else (at, ht)
                    if hist := series_hist.get(pair):
                        sgn = 1.0 if ht == pair[0] else -1.0
                        p_all, p_ng, p_3p, p_pps = (sgn * hist[-1][k] for k in range(4))
                        c_all = sgn * float(np.mean([h[0] for h in hist]))
                        c_ng = sgn * float(np.mean([h[1] for h in hist]))
                        c_3p = sgn * float(np.mean([h[2] for h in hist]))
                        c_pps = sgn * float(np.mean([h[3] for h in hist]))
                records.append({
                    "game_id": gid,
                    "series_prev_qsq_luck_diff": float(p_all),
                    "series_cum_qsq_luck_diff": float(c_all),
                    "series_prev_qsq_ng_luck_diff": float(p_ng),
                    "series_cum_qsq_ng_luck_diff": float(c_ng),
                    "series_prev_qsq_3p_luck_diff": float(p_3p),
                    "series_cum_qsq_3p_luck_diff": float(c_3p),
                    "series_prev_qsq_pps_luck_diff": float(p_pps),
                    "series_cum_qsq_pps_luck_diff": float(c_pps),
                })

            # Phase 2: ingest outcomes strictly AFTER emitting current date
            for r in day_df.itertuples(index=False):
                gid, ht, at = str(r.game_id), str(r.home_team), str(r.away_team)
                st, is_pi = int(r.season_type), bool(r.is_playin)
                if st == 3 and not is_pi:
                    pair = (ht, at) if ht < at else (at, ht)
                    sgn = 1.0 if ht == pair[0] else -1.0
                    q = q_map.get(gid)
                    if q is not None and float(q.fga_h) >= 20.0 and float(q.fga_a) >= 20.0:
                        poss = float(q.poss)
                        lk_all = max(-30.0, min(30.0, ((float(q.fg_pts_h) - float(q.qsq_pts_h)) - (float(q.fg_pts_a) - float(q.qsq_pts_a))) * (100.0 / poss)))
                        ng_sh = max(1.0, float(q.ng_fga_h)) / float(q.fga_h)
                        ng_sa = max(1.0, float(q.ng_fga_a)) / float(q.fga_a)
                        ng_poss = max(20.0, poss * 0.5 * (ng_sh + ng_sa))
                        lk_ng = max(-30.0, min(30.0, ((float(q.ng_fg_pts_h) - float(q.ng_qsq_pts_h)) - (float(q.ng_fg_pts_a) - float(q.ng_qsq_pts_a))) * (100.0 / ng_poss)))
                        lk_3p = max(-30.0, min(30.0, 3.0 * ((float(q.fg3m_h) - float(q.qsq_3m_h)) - (float(q.fg3m_a) - float(q.qsq_3m_a))) * (100.0 / poss)))
                        lk_pps = max(-35.0, min(35.0, 100.0 * ((float(q.fg_pts_h) - float(q.qsq_pts_h)) / float(q.fga_h) - (float(q.fg_pts_a) - float(q.qsq_pts_a)) / float(q.fga_a))))
                        series_hist.setdefault(pair, []).append((sgn * lk_all, sgn * lk_ng, sgn * lk_3p, sgn * lk_pps))
                    else:
                        series_hist.setdefault(pair, []).append((0.0, 0.0, 0.0, 0.0))

    return pd.DataFrame(records)


def build_playoffs_v5_pit_dataset(
    *,
    games_df: Optional["pd.DataFrame"] = None,
    pbox_df: Optional["pd.DataFrame"] = None,
    stints_df: Optional["pd.DataFrame"] = None,
    sq_table_df: Optional["pd.DataFrame"] = None,
    ctx_df: Optional["pd.DataFrame"] = None,
    qsq_games_df: Optional["pd.DataFrame"] = None,
    qsq_rs_po_df: Optional["pd.DataFrame"] = None,
    turnover_df: Optional["pd.DataFrame"] = None,
    splits_df: Optional["pd.DataFrame"] = None,
    include_splits: bool = True,
    seasons: Sequence[int] = tuple(range(2015, 2027)),
    raw_dir: Path = RAW_DATA_DIR,
) -> "pd.DataFrame":
    """Join strictly PIT Playoffs v4 dataset with v8b turnover, 2nd-Gen qSQ, circadian context & v8c splits."""
    import numpy as np
    import pandas as pd
    from ml.lineup_splits_pit import compute_pit_splits_v8_features
    from ml.nba_context_pit import build_pit_nba_context
    from ml.playoff_v4 import build_playoffs_v4_pit_dataset
    from ml.qsq_shot_quality_pit import build_pit_qsq_games_table, build_pit_qsq_v10
    from ml.shot_quality_pit import build_pit_shot_quality_table
    from ml.stint_rapm_pit import build_or_load_pbp_stints
    from ml.trade_turnover_pit import build_pit_turnover_v8_features

    s_set = set(int(s) for s in seasons)
    if games_df is None:
        games_df = pd.read_parquet(raw_dir / "canonical_games.parquet")
    if pbox_df is None:
        pbox_df = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    if stints_df is None:
        stints_df, _ = build_or_load_pbp_stints(games_df, pbox_df, raw_dir=raw_dir)
    if sq_table_df is None:
        sq_table_df = build_pit_shot_quality_table(games_df, cache_path=raw_dir / "pit_shot_quality.parquet")

    g_sub = games_df[games_df["season"].isin(s_set)].copy()
    p_sub = pbox_df[pbox_df["season"].isin(s_set)].copy()
    st_sub = stints_df[stints_df["season"].isin(s_set)].copy()
    sq_sub = sq_table_df[sq_table_df["season"].isin(s_set)].copy()

    base = build_playoffs_v4_pit_dataset(
        games_df=g_sub, pbox_df=p_sub, stints_df=st_sub, sq_table_df=sq_sub,
        ctx_df=ctx_df, seasons=seasons, raw_dir=raw_dir,
    )

    if turnover_df is None:
        turnover_df = build_pit_turnover_v8_features(
            games_df=g_sub, player_box_df=p_sub, stints_df=st_sub, shot_quality_df=sq_sub,
            raw_dir=raw_dir, target_season_types=(2, 3), cache_path=None, force_rebuild=True,
        )

    if splits_df is None and include_splits:
        splits_df = compute_pit_splits_v8_features(
            g_sub, p_sub, st_sub, target_season_types=(2, 3), raw_dir=raw_dir,
        )

    if qsq_games_df is None:
        qsq_games_df = build_pit_qsq_games_table(
            games_df, raw_dir=raw_dir, cache_path=raw_dir / "pit_qsq_games_v10.parquet",
        )
    qsq_g_sub = qsq_games_df[qsq_games_df["season"].isin(s_set)].copy()

    if qsq_rs_po_df is None:
        q_reg_p, q_po_p = raw_dir / "pit_qsq_v10.parquet", raw_dir / "pit_qsq_playoffs_v10.parquet"
        if games_df is not None and qsq_games_df is not None and len(s_set) < 12:
            q_r, q_p = build_pit_qsq_v10(
                games_df=g_sub, qsq_games_df=qsq_g_sub, raw_dir=raw_dir,
                reg_cache_path=None, po_cache_path=None, games_cache_path=None, force_rebuild=True,
            )
            qsq_rs_po_df = pd.concat([q_r, q_p], ignore_index=True)
        elif q_reg_p.is_file() and q_po_p.is_file():
            qsq_rs_po_df = pd.concat([pd.read_parquet(q_reg_p), pd.read_parquet(q_po_p)], ignore_index=True)
            qsq_rs_po_df = qsq_rs_po_df[qsq_rs_po_df["season"].isin(s_set)].copy()
        else:
            q_r, q_p = build_pit_qsq_v10(
                games_df=g_sub, qsq_games_df=qsq_g_sub, raw_dir=raw_dir,
                reg_cache_path=None, po_cache_path=None, games_cache_path=None, force_rebuild=True,
            )
            qsq_rs_po_df = pd.concat([q_r, q_p], ignore_index=True)

    ctx_use = build_pit_nba_context(raw_dir=raw_dir, use_cache=True) if ctx_df is None else ctx_df
    ctx_use = ctx_use[ctx_use["season"].isin(s_set)].copy()
    ser_qsq = build_in_series_qsq_luck(g_sub, qsq_g_sub, seasons=seasons)

    meta_skip = {"game_id", "season", "season_type", "game_date", "home_team", "away_team", "is_neutral"}
    df = base.copy()
    df["game_id"] = df["game_id"].astype(str)
    added_cols: List[str] = []

    for extra_df in (turnover_df, splits_df, qsq_rs_po_df, ser_qsq):
        if extra_df is None or extra_df.empty:
            continue
        ef = extra_df.copy()
        ef["game_id"] = ef["game_id"].astype(str)
        keep = [c for c in ef.columns if c not in df.columns and c not in meta_skip]
        if keep:
            df = df.merge(ef[["game_id"] + keep], on="game_id", how="left")
            added_cols.extend(keep)

    ctx_keep = [
        "west_to_east_tz_jetlag", "east_to_west_tz_jetlag", "home_return_from_roadtrip",
        "road_trip_len_diff", "prev_road_trip_diff", "nat_tv_hca", "crowd_fill_hca",
    ]
    if not ctx_use.empty:
        cu = ctx_use.copy()
        cu["game_id"] = cu["game_id"].astype(str)
        c_keep = [c for c in ctx_keep if c in cu.columns and c not in df.columns]
        if c_keep:
            df = df.merge(cu[["game_id"] + c_keep], on="game_id", how="left")
            added_cols.extend(c_keep)

    if added_cols:
        df[added_cols] = df[added_cols].fillna(0.0)

    # Strictly PIT pre-2019 fallbacks (when qsq_has_pbp == 0)
    pre_m = df["qsq_has_pbp"].to_numpy(dtype=np.float64) < 0.5 if "qsq_has_pbp" in df.columns else np.zeros(len(df), dtype=bool)
    fb_frame = pd.DataFrame(
        {
            "qsq_ng_zreg_drtg_fb_diff": np.where(pre_m, df["adj_zreg_drtg_diff"], df["qsq_ng_zreg_drtg_diff"]),
            "qsq_zreg_drtg_fb_diff": np.where(pre_m, df["adj_zreg_drtg_diff"], df["qsq_zreg_drtg_diff"]),
            "qsq_ng_net_fb_diff": np.where(pre_m, df["adj_xnet_diff"], df["qsq_ng_net_diff"]),
            "qsq_rim_collision_ctr_fb_diff": np.where(pre_m, df["rim_collision_ctr_diff"], df["qsq_rim_collision_ctr_diff"]),
            "series_prev_qsq_luck_fb_diff": np.where(pre_m, df["series_prev_3p_lg_luck_diff"], df["series_prev_qsq_luck_diff"]),
            "series_prev_qsq_ng_luck_fb_diff": np.where(pre_m, df["series_prev_3p_lg_luck_diff"], df["series_prev_qsq_ng_luck_diff"]),
            "series_prev_qsq_3p_luck_fb_diff": np.where(pre_m, df["series_prev_3p_lg_luck_diff"], df["series_prev_qsq_3p_luck_diff"]),
        },
        index=df.index,
    )
    return pd.concat([df, fb_frame], axis=1)


def verify_playoffs_v5_zero_leakage(*, season: int = 2025, raw_dir: Path = RAW_DATA_DIR) -> Dict[str, Any]:
    """Mutate future games, box scores, shot-quality, stints, PBP & qSQ games >= cutoff; assert 0.0 drift <= cutoff on ALL 28 v5 features."""
    import numpy as np
    import pandas as pd
    from ml.nba_context_pit import _load_all_pbp_stats, _load_schedule_context, build_pit_nba_context
    from ml.qsq_shot_quality_pit import build_pit_qsq_games_table, build_pit_qsq_v10
    from ml.shot_quality_pit import build_pit_shot_quality_table
    from ml.stint_rapm_pit import build_or_load_pbp_stints

    games = pd.read_parquet(raw_dir / "canonical_games.parquet")
    pbox = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    g_s = games[games["season"] == season].copy().reset_index(drop=True)
    p_s = pbox[pbox["season"] == season].copy().reset_index(drop=True)
    sq_all = build_pit_shot_quality_table(games, cache_path=raw_dir / "pit_shot_quality.parquet")
    sq_s = sq_all[sq_all["season"] == season].copy().reset_index(drop=True)
    st_all, _ = build_or_load_pbp_stints(games, pbox, raw_dir=raw_dir)
    st_s = st_all[st_all["season"] == season].copy().reset_index(drop=True)
    qg_all = build_pit_qsq_games_table(games, raw_dir=raw_dir, cache_path=raw_dir / "pit_qsq_games_v10.parquet")
    qg_s = qg_all[qg_all["season"] == season].copy().reset_index(drop=True)

    po_dates = sorted(g_s[g_s["season_type"] == 3]["game_date"].astype(str).unique().tolist())
    cutoff = po_dates[len(po_dates) // 2]
    gids = set(g_s["game_id"].astype(str).tolist())
    sched_base = _load_schedule_context([season], gids, raw_dir=raw_dir)
    pbp_base = _load_all_pbp_stats([season], gids, raw_dir=raw_dir)

    ctx_orig = build_pit_nba_context(
        g_s, raw_dir=raw_dir, cache_path=None, use_cache=False, save_cache=False,
        sched_lookup=sched_base, pbp_lookup=pbp_base,
    )
    qr_orig, qp_orig = build_pit_qsq_v10(
        games_df=g_s, qsq_games_df=qg_s, raw_dir=raw_dir,
        reg_cache_path=None, po_cache_path=None, games_cache_path=None, force_rebuild=True,
    )
    df_orig = build_playoffs_v5_pit_dataset(
        games_df=g_s, pbox_df=p_s, stints_df=st_s, sq_table_df=sq_s, ctx_df=ctx_orig,
        qsq_games_df=qg_s, qsq_rs_po_df=pd.concat([qr_orig, qp_orig], ignore_index=True),
        include_splits=False, seasons=(season,), raw_dir=raw_dir,
    )

    rng = np.random.default_rng(105)
    g_mut, p_mut, sq_mut, st_mut, qg_mut = g_s.copy(), p_s.copy(), sq_s.copy(), st_s.copy(), qg_s.copy()
    mg = g_mut["game_date"].astype(str) >= cutoff
    g_mut.loc[mg, ["home_score", "away_score", "margin_home", "home_win", "home_fg3m", "home_orb", "home_ftm"]] = [210, 45, 165, 1, 28, 25, 35]
    p_mut.loc[p_mut["game_date"].astype(str) >= cutoff, ["pts", "plus_minus"]] = [85.0, 60.0]
    msq = sq_mut["game_date"].astype(str) >= cutoff
    for col in ("fg_pts", "opp_fg_pts", "x_fg_pts", "mid_fgm", "opp_mid_fgm", "fg3a", "opp_fg3a"):
        if col in sq_mut.columns:
            sq_mut.loc[msq, col] = sq_mut.loc[msq, col] * 1.8 + 5.0
    st_mut.loc[st_mut["game_date"].astype(str) >= cutoff, "home_pts"] += 12
    mqg = qg_mut["game_date"].astype(str) >= cutoff
    for col in ("fg_pts_h", "qsq_pts_h", "tr_qsq_pts_h", "tr_fg_pts_h", "fg3m_h", "qsq_3m_h"):
        if col in qg_mut.columns:
            qg_mut[col] = qg_mut[col].astype(np.float64)
            qg_mut.loc[mqg, col] = qg_mut.loc[mqg, col] * 1.7 + 4.0
    if "home_score" in qg_mut.columns:
        qg_mut.loc[mqg, "home_score"] = 210
    ge_gids = set(g_mut.loc[mg, "game_id"].astype(str).tolist())
    pbp_mut = {g: ({k: float(v * rng.uniform(0.3, 2.2) + 4.0) for k, v in d.items()} if g in ge_gids else d) for g, d in pbp_base.items()}

    ctx_mut = build_pit_nba_context(
        g_mut, raw_dir=raw_dir, cache_path=None, use_cache=False, save_cache=False,
        sched_lookup=sched_base, pbp_lookup=pbp_mut,
    )
    qr_mut, qp_mut = build_pit_qsq_v10(
        games_df=g_mut, qsq_games_df=qg_mut, raw_dir=raw_dir,
        reg_cache_path=None, po_cache_path=None, games_cache_path=None, force_rebuild=True,
    )
    df_mut = build_playoffs_v5_pit_dataset(
        games_df=g_mut, pbox_df=p_mut, stints_df=st_mut, sq_table_df=sq_mut, ctx_df=ctx_mut,
        qsq_games_df=qg_mut, qsq_rs_po_df=pd.concat([qr_mut, qp_mut], ignore_index=True),
        include_splits=False, seasons=(season,), raw_dir=raw_dir,
    )

    cols = list(PLAYOFF_V5_FEATURES)
    k_o, k_m = df_orig["game_date"].astype(str) <= cutoff, df_mut["game_date"].astype(str) <= cutoff
    f_o, f_m = df_orig["game_date"].astype(str) > cutoff, df_mut["game_date"].astype(str) > cutoff
    max_diff = float(np.max(np.abs(df_orig.loc[k_o, cols].to_numpy(dtype=np.float64) - df_mut.loc[k_m, cols].to_numpy(dtype=np.float64))))
    fut_diff = float(np.max(np.abs(df_orig.loc[f_o, cols].to_numpy(dtype=np.float64) - df_mut.loc[f_m, cols].to_numpy(dtype=np.float64))))
    new_v5_cols = ("churn_adj_net_diff", "trade_x_darko_gap_diff", "qsq_trans_net_diff", "series_prev_qsq_3p_luck_fb_diff")
    new_le_max = {
        c: float(np.max(np.abs(df_orig.loc[k_o, c].to_numpy(dtype=np.float64) - df_mut.loc[k_m, c].to_numpy(dtype=np.float64))))
        for c in new_v5_cols
    }
    new_gt_max = {
        c: round(float(np.max(np.abs(df_orig.loc[f_o, c].to_numpy(dtype=np.float64) - df_mut.loc[f_m, c].to_numpy(dtype=np.float64)))), 6)
        for c in new_v5_cols
    }
    return {
        "season": int(season), "cutoff_date": cutoff, "checked_rows_le_cut": int(k_o.sum()),
        "mutated_games_ge_cut": int(mg.sum()), "n_features_checked": len(cols),
        "max_abs_diff_le_cut": max_diff, "future_mutation_effect": round(fut_diff, 4),
        "new_v5_features_le_cut_max_diff": new_le_max, "new_v5_features_gt_cut_effect": new_gt_max,
        "passed": bool(max_diff <= 1e-12 and fut_diff > 0.5),
    }


# ---------------------------------------------------------------------------
# 2-Stage Bayesian Transfer Win-Prob + 2-Stage Bayesian Transfer Margin
# ---------------------------------------------------------------------------


def fit_playoffs_v5_fold(
    tr_df: "pd.DataFrame",
    target_season: int,
    rs_feats: Sequence[str] = PLAYOFF_V5_RS_FEATURES,
    delta_feats: Sequence[str] = PLAYOFF_V5_DELTA_FEATURES,
    *,
    link: str = "logit",
    decay: float = V5_DECAY,
    rs_l2: float = V5_RS_L2,
    alpha_l2: float = V5_ALPHA_L2,
    hca_l2: float = V5_HCA_L2,
    delta_l2: float = V5_DELTA_L2,
    margin_rs_l2: float = V5_MARGIN_RS_L2,
    margin_alpha_l2: float = V5_MARGIN_ALPHA_L2,
    margin_hca_l2: float = V5_MARGIN_HCA_L2,
    margin_delta_l2: float = V5_MARGIN_DELTA_L2,
) -> Dict[str, Any]:
    """Fit Playoffs v5 2-stage Bayesian Transfer win-prob + 2-stage BT margin model."""
    import numpy as np
    from ml.playoff_model import fit_bayesian_transfer_model
    from ml.playoff_v4 import fit_bayesian_transfer_margin_v4

    mod = fit_bayesian_transfer_model(
        tr_df, target_season, rs_feats=rs_feats, delta_feats=delta_feats,
        link=link, decay=decay, rs_l2=rs_l2, alpha_l2=alpha_l2, hca_l2=hca_l2, delta_l2=delta_l2,
    )
    m_coef, sig_m = fit_bayesian_transfer_margin_v4(
        tr_df, target_season, rs_feats=rs_feats, delta_feats=delta_feats,
        decay=decay, rs_l2=margin_rs_l2, alpha_l2=margin_alpha_l2, hca_l2=margin_hca_l2,
        delta_l2=margin_delta_l2, po_stds=np.asarray(mod["std"], dtype=np.float64),
    )
    mod["margin_coef"] = m_coef
    mod["sigma_margin"] = sig_m
    return mod


def _score_logits_v5(mod: Dict[str, Any], df: "pd.DataFrame") -> "np.ndarray":
    import numpy as np

    z = np.zeros(len(df), dtype=np.float64)
    neut = df["is_neutral"].to_numpy(dtype=bool)
    for f, c, s in zip(mod["features"], mod["coef"], mod["std"]):
        v = df[f].to_numpy(dtype=np.float64)
        z += (c / s) * (np.where(neut, 0.0, v) if f in _NEUTRAL_ZERO_FEATURES_V5 else v)
    return z


def _score_margin_v5(mod: Dict[str, Any], df: "pd.DataFrame") -> "np.ndarray":
    import numpy as np

    m = np.zeros(len(df), dtype=np.float64)
    neut = df["is_neutral"].to_numpy(dtype=bool)
    for f, c, s in zip(mod["features"], mod["margin_coef"], mod["std"]):
        v = df[f].to_numpy(dtype=np.float64)
        m += (c / s) * (np.where(neut, 0.0, v) if f in _NEUTRAL_ZERO_FEATURES_V5 else v)
    return m


def _series_pseq_v5(
    s: Dict[str, Any], mod: Dict[str, Any], temp: float,
    travel_map: Dict[Tuple[str, str], Tuple[float, float, float]], use_fatigue: bool = True,
) -> List[float]:
    g1, higher, lower, neut = s["g1_row"], s["higher"], s["lower"], s["is_neutral"]
    alt_h, alt_l = (0.0, 0.0) if neut else (travel_map[(higher, lower)][2], travel_map[(lower, higher)][2])
    slopes, link = mod["slopes"], mod["link"]
    z_base = sum(w * float(g1[f]) for f, w in slopes.items() if f not in _SERIES_SKIP_FEATURES_V5)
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


def _build_playoffs_v5_artifact(
    model: Dict[str, Any], temp: float, train_seasons: List[int], holdout_seasons: List[int],
    metrics_payload: Dict[str, Dict[str, float]], metadata_payload: Dict[str, Any],
) -> ModelArtifact:
    n_f, stds_r = len(model["features"]), [round(float(s), 10) for s in model["std"]]
    # Preserve kind="nba_playoffs_v3" with version="5.0.0" & metadata["model_family"]="nba_playoffs_v5"
    # for strict ModelArtifact contract compatibility without touching api/shared/contracts.py.
    art = ModelArtifact(
        schema_version=1, kind="nba_playoffs_v3", version="5.0.0",
        trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=train_seasons, val_seasons=[], holdout_seasons=holdout_seasons,
        link=model["link"], sigma_margin=float(model["sigma_margin"]),
        linear=LinearBlock(features=list(model["features"]), coef=[round(float(c), 10) for c in model["coef"]], mean=[0.0] * n_f, std=stds_r, intercept=0.0),
        margin_linear=LinearBlock(features=list(model["features"]), coef=[round(float(c), 10) for c in model["margin_coef"]], mean=[0.0] * n_f, std=stds_r, intercept=0.0),
        calibration={"home": CalibrationBlock(temp=round(float(temp), 6), intercept=0.0), "neutral": CalibrationBlock(temp=round(float(temp), 6), intercept=0.0)},
        metrics=metrics_payload, metadata=metadata_payload,
    )
    return art.model_copy(update={"sha256": compute_inf_sha256(art)})
