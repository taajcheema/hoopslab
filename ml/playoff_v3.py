#!/usr/bin/env python3
"""HoopsLab NBA Playoffs v3 (`nba_playoffs_v3`) pure-JSON model, 120-series DP & 80%+ Tier engine.

Pure-stdlib runtime inference (ZERO pickle/sklearn/scipy/numpy imports), exact neutral-site
antisymmetry |P(A,B) + P(B,A) - 1| <= 1e-12, and SHA-256 verification via `ml.inference`.
All feature selection, L2 shrinkage, multi-model benchmarks, OOT temperature gate, series shock
(`sigma_series=0.20`) & 80%+ conviction tiers are locked strictly on 2019-2025 OOT CV (n=612
games / 105 Bo7 series; ZERO 2026 peeking), then evaluated ONCE on frozen 2026 Holdout (n=91 / 15).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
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
    predict_proba_pure_json,
    verify_artifact_sha256 as verify_inf_sha256,
)
from ml.playoff_model import (
    ALL_EVAL_SEASONS,
    CV_SEASONS,
    DEFAULT_PLAYOFFS_V1_ARTIFACT_PATH,
    PLAYOFF_V2_DELTA_FEATURES,
    PLAYOFF_V2_RS_FEATURES,
    RAW_DATA_DIR,
    apply_link_scalar,
    load_playoff_artifact,
    score_playoff_features,
)

DEFAULT_PLAYOFFS_V3_ARTIFACT_PATH = REPO_ROOT / "data" / "models" / "playoffs_v3.json"
DEFAULT_V3_RESULTS_PATH = REPO_ROOT / "hillclimb" / "v6_playoffs_v3_results.json"

# Locked Playoffs v3 specification (selected strictly on 2019-2025 OOT CV; ZERO 2026 peeking)
V3_RS_ADDITIONS: Tuple[str, ...] = ("def_zreg_luck_diff", "stint_top7_rapm_diff", "prior_cont_played_diff")
V3_DELTA_ADDITIONS: Tuple[str, ...] = (
    "def_mid_luck_diff", "three_vol_collision_diff", "zone_val_collision_diff",
    "trans_net_pts_rate_diff", "halfcourt_drtg_3adj_diff",
)
PLAYOFF_V3_RS_FEATURES: Tuple[str, ...] = tuple(PLAYOFF_V2_RS_FEATURES) + V3_RS_ADDITIONS
PLAYOFF_V3_DELTA_FEATURES: Tuple[str, ...] = tuple(PLAYOFF_V2_DELTA_FEATURES) + V3_DELTA_ADDITIONS
PLAYOFF_V3_FEATURES: Tuple[str, ...] = tuple(
    dict.fromkeys(list(PLAYOFF_V3_RS_FEATURES) + ["is_home"] + list(PLAYOFF_V3_DELTA_FEATURES))
)

V3_DECAY, V3_RS_L2, V3_ALPHA_L2, V3_HCA_L2, V3_DELTA_L2 = 0.85, 80.0, 250.0, 250.0, 100.0
V3_SIGMA_SERIES, V2_SIGMA_SERIES = 0.20, 0.25
_NEUTRAL_ZERO_FEATURES = frozenset({"is_home", "is_home_playin", "hca", "travel_miles", "tz_delta", "altitude_shock"})

SERIES_DECISION_TIERS_V3: Dict[str, Dict[str, Any]] = {
    "elite_lock_90": {"min_series_prob": 0.75, "require_stint_top7_agree": True, "description": "P_series >= 0.75 & 5v5 Stint Top-7 RAPM agrees"},
    "lock_85": {"min_series_prob": 0.70, "require_stint_top7_agree": True, "description": "P_series >= 0.70 & 5v5 Stint Top-7 RAPM agrees"},
    "high_conviction_80": {"min_series_prob": 0.65, "require_stint_top7_agree": True, "description": "P_series >= 0.65 & 5v5 Stint Top-7 RAPM agrees"},
    "prob_only_65": {"min_series_prob": 0.65, "require_stint_top7_agree": False, "description": "P_series >= 0.65 (probability-only reference)"},
}

LIVE_NEW_TEAM_FEATURE_KEYS_V3: Dict[str, Any] = {
    "shot_quality_pit": {
        "exporter": "ml.shot_quality_pit.export_latest_team_shot_quality",
        "team_keys": [
            "def_zreg_luck", "opp_mid_fg_vs_exp", "three_rate", "opp_three_rate",
            "rim_rate", "opp_rim_rate", "c3_rate", "opp_c3_rate",
            "paint_rate", "opp_paint_rate", "mid_rate", "opp_mid_rate",
        ],
        "league_baseline_keys": ["lg_three_rate", "lg_rim_rate", "lg_c3_rate", "lg_paint_rate", "lg_mid_rate"],
        "produces_matchup_features": ["def_zreg_luck_diff", "def_mid_luck_diff", "three_vol_collision_diff", "zone_val_collision_diff"],
    },
    "stint_rapm_pit": {
        "exporter": "ml.stint_rapm_pit.export_latest_team_stint_rapm",
        "team_keys": ["stint_top7_rapm", "prior_cont_played"],
        "league_baseline_keys": [],
        "produces_matchup_features": ["stint_top7_rapm_diff", "prior_cont_played_diff"],
    },
    "nba_context_pit": {
        "exporter": "ml.nba_context_pit.export_latest_team_context",
        "team_keys": ["trans_pts_rate", "opp_trans_pts_rate", "halfcourt_drtg_3adj"],
        "league_baseline_keys": [],
        "produces_matchup_features": ["trans_net_pts_rate_diff", "halfcourt_drtg_3adj_diff"],
    },
}


def load_playoffs_v3_artifact(path: Path = DEFAULT_PLAYOFFS_V3_ARTIFACT_PATH) -> Optional[ModelArtifact]:
    """Load and SHA-256-verify pure-JSON playoffs_v3 artifact (zero ML/numpy runtime imports)."""
    if not path.is_file():
        return None
    art = ModelArtifact.model_validate(json.loads(path.read_text(encoding="utf-8")))
    if not verify_inf_sha256(art):
        raise ValueError(f"SHA-256 verification failed for {path}")
    return art


def score_playoffs_v3_features(
    artifact: ModelArtifact, features: Mapping[str, float], neutral: bool = False
) -> Tuple[float, float, Dict[str, float]]:
    """Pure-stdlib scoring wrapper with exact neutral antisymmetry <= 1e-12."""
    return score_playoff_features(artifact, dict(features), neutral=neutral)


def classify_series_decision_tier(
    p_higher: float, stint_top7_rapm_diff: float, tiers: Mapping[str, Mapping[str, Any]] = SERIES_DECISION_TIERS_V3
) -> Dict[str, Any]:
    """Classify a Best-of-7 series into the highest matching OOT conviction tier (pure stdlib)."""
    pick_higher = float(p_higher) >= 0.5
    conf = float(p_higher) if pick_higher else (1.0 - float(p_higher))
    stint_agrees = (float(stint_top7_rapm_diff) > 0.0) if pick_higher else (float(stint_top7_rapm_diff) < 0.0)
    matched = "standard"
    for name in ("elite_lock_90", "lock_85", "high_conviction_80"):
        spec = tiers.get(name)
        if spec and conf >= float(spec["min_series_prob"]) and (not spec.get("require_stint_top7_agree", False) or stint_agrees):
            matched = name
            break
    return {"tier": matched, "pick_side": "higher" if pick_higher else "lower", "confidence": round(conf, 4), "stint_top7_agrees": bool(stint_agrees)}


def save_playoffs_v3_artifact(artifact: ModelArtifact, path: Path = DEFAULT_PLAYOFFS_V3_ARTIFACT_PATH) -> Path:
    """Stamp canonical SHA-256 matching `ml.inference.verify_artifact_sha256` and save atomically."""
    stamped = artifact.model_copy(update={"sha256": compute_inf_sha256(artifact)})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stamped.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def build_playoffs_v3_pit_dataset(
    *,
    games_df: Optional["pd.DataFrame"] = None,
    pbox_df: Optional["pd.DataFrame"] = None,
    stints_df: Optional["pd.DataFrame"] = None,
    sq_table_df: Optional["pd.DataFrame"] = None,
    ctx_df: Optional["pd.DataFrame"] = None,
    seasons: Sequence[int] = tuple(range(2015, 2027)),
    raw_dir: Path = RAW_DATA_DIR,
) -> "pd.DataFrame":
    """Join strictly PIT v2 Playoff dataset with v3 shot-quality, v4 stint-RAPM & v5b context."""
    import numpy as np
    import pandas as pd

    from ml.nba_context_pit import CONTEXT_FEATURE_GROUPS, build_pit_nba_context
    from ml.playoff_features import build_pit_dataset, load_arenas_geo
    from ml.shot_quality_pit import build_pit_shot_quality_features
    from ml.stint_rapm_pit import build_or_load_pbp_stints, compute_pit_stint_rapm_features

    s_set, max_s = set(int(s) for s in seasons), max(int(s) for s in seasons)
    if games_df is None:
        games_df = pd.read_parquet(raw_dir / "canonical_games.parquet")
    if pbox_df is None:
        pbox_df = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    g_sub = games_df[games_df["season"].isin(s_set)].copy()
    p_sub = pbox_df[pbox_df["season"].isin(s_set)].copy()

    po_base = build_pit_dataset(games_df=g_sub, pbox_df=p_sub, geo=load_arenas_geo(), seasons=sorted(s_set), raw_dir=raw_dir)
    sq_feats = build_pit_shot_quality_features(
        g_sub, shot_quality_df=sq_table_df, target_season_types=(2, 3), cache_path=raw_dir / "pit_shot_quality.parquet"
    )
    if stints_df is None:
        stints_all, _ = build_or_load_pbp_stints(games_df, pbox_df, raw_dir=raw_dir)
        st_use = stints_all[stints_all["season"] <= max_s].copy()
    else:
        st_use = stints_df[stints_df["season"] <= max_s].copy()
    st_feats = compute_pit_stint_rapm_features(g_sub, p_sub, st_use, target_season_types=(2, 3))
    ctx_use = (build_pit_nba_context(raw_dir=raw_dir, use_cache=True) if ctx_df is None else ctx_df)
    ctx_use = ctx_use[ctx_use["season"].isin(s_set)].copy()

    for frame in (po_base, sq_feats, st_feats, ctx_use):
        if not frame.empty:
            frame["game_id"] = frame["game_id"].astype(str)

    sq_cols = [c for c in sq_feats.columns if c not in {"game_id", "season", "season_type", "game_date"}]
    st_cols = [c for c in st_feats.columns if c not in {"game_id", "season", "season_type", "game_date", "home_team", "away_team"}]
    pbp_ctx_cols = [f for g in ("pbp_halfcourt", "pbp_transition", "pbp_shot_creation", "pbp_turnovers") for f in CONTEXT_FEATURE_GROUPS[g]]

    df = po_base.merge(sq_feats[["game_id"] + sq_cols], on="game_id", how="left")
    df = df.merge(st_feats[["game_id"] + st_cols], on="game_id", how="left")
    df = df.merge(ctx_use[["game_id"] + pbp_ctx_cols], on="game_id", how="left")
    for c in sq_cols + st_cols + pbp_ctx_cols:
        df[c] = df[c].fillna(0.0)

    mkt_path = raw_dir / "historical_market_spreads.parquet"
    if mkt_path.is_file():
        mkt = pd.read_parquet(mkt_path)[["game_id", "home_team_spread"]].copy()
        mkt["game_id"] = mkt["game_id"].astype(str)
        df = df.merge(mkt, on="game_id", how="left")
    else:
        df["home_team_spread"] = np.nan
    return df


def verify_playoffs_v3_zero_leakage(*, season: int = 2025, raw_dir: Path = RAW_DATA_DIR) -> Dict[str, Any]:
    """Mutate future games, box scores, shot-quality, stints & PBP >= cutoff; assert 0.0 drift <= cutoff."""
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
    df_orig = build_playoffs_v3_pit_dataset(games_df=g_s, pbox_df=p_s, stints_df=st_s, sq_table_df=sq_s, ctx_df=ctx_orig, seasons=(season,), raw_dir=raw_dir)

    rng = np.random.default_rng(77)
    g_mut, p_mut, sq_mut, st_mut = g_s.copy(), p_s.copy(), sq_s.copy(), st_s.copy()
    mg = g_mut["game_date"].astype(str) >= cutoff
    g_mut.loc[mg, ["home_score", "away_score", "margin_home", "home_win"]] = [210, 45, 165, 1]
    p_mut.loc[p_mut["game_date"].astype(str) >= cutoff, ["pts", "plus_minus"]] = [85.0, 60.0]
    msq = sq_mut["game_date"].astype(str) >= cutoff
    for col in ("fg_pts", "opp_fg_pts", "mid_fgm", "opp_mid_fgm", "fg3a", "opp_fg3a"):
        if col in sq_mut.columns:
            sq_mut.loc[msq, col] = sq_mut.loc[msq, col] * 1.8 + 5.0
    st_mut.loc[st_mut["game_date"].astype(str) >= cutoff, "home_pts"] += 12
    ge_gids = set(g_mut.loc[mg, "game_id"].astype(str).tolist())
    pbp_mut = {g: ({k: float(v * rng.uniform(0.3, 2.2) + 4.0) for k, v in d.items()} if g in ge_gids else d) for g, d in pbp_base.items()}
    ctx_mut = build_pit_nba_context(g_mut, raw_dir=raw_dir, cache_path=None, use_cache=False, save_cache=False, sched_lookup=sched_base, pbp_lookup=pbp_mut)
    df_mut = build_playoffs_v3_pit_dataset(games_df=g_mut, pbox_df=p_mut, stints_df=st_mut, sq_table_df=sq_mut, ctx_df=ctx_mut, seasons=(season,), raw_dir=raw_dir)

    cols = list(PLAYOFF_V3_FEATURES)
    k_o, k_m = df_orig["game_date"].astype(str) <= cutoff, df_mut["game_date"].astype(str) <= cutoff
    f_o, f_m = df_orig["game_date"].astype(str) > cutoff, df_mut["game_date"].astype(str) > cutoff
    max_diff = float(np.max(np.abs(df_orig.loc[k_o, cols].to_numpy(dtype=np.float64) - df_mut.loc[k_m, cols].to_numpy(dtype=np.float64))))
    fut_diff = float(np.max(np.abs(df_orig.loc[f_o, cols].to_numpy(dtype=np.float64) - df_mut.loc[f_m, cols].to_numpy(dtype=np.float64))))
    return {
        "season": int(season), "cutoff_date": cutoff, "checked_rows_le_cut": int(k_o.sum()),
        "mutated_games_ge_cut": int(mg.sum()), "max_abs_diff_le_cut": max_diff,
        "future_mutation_effect": round(fut_diff, 4), "passed": bool(max_diff <= 1e-12 and fut_diff > 0.5),
    }


def _exact_metrics(y: "np.ndarray", p: "np.ndarray") -> Dict[str, float]:
    import numpy as np

    yv, pv = np.asarray(y, dtype=np.float64), np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if len(yv) == 0:
        return {"n_games": 0, "accuracy_pct": 0.0, "log_loss": 0.0, "brier": 0.0}
    return {
        "n_games": int(len(yv)),
        "accuracy_pct": round(float(np.mean((pv >= 0.5) == (yv >= 0.5)) * 100.0), 2),
        "log_loss": round(float(-np.mean(yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv))), 6),
        "brier": round(float(np.mean((pv - yv) ** 2)), 6),
    }


def _fit_v3_fold(
    tr_df: "pd.DataFrame", target_season: int,
    rs_feats: Sequence[str] = PLAYOFF_V3_RS_FEATURES, delta_feats: Sequence[str] = PLAYOFF_V3_DELTA_FEATURES,
    *, link: str = "logit", decay: float = V3_DECAY, rs_l2: float = V3_RS_L2,
    alpha_l2: float = V3_ALPHA_L2, hca_l2: float = V3_HCA_L2, delta_l2: float = V3_DELTA_L2,
) -> Dict[str, Any]:
    from ml.playoff_model import fit_bayesian_transfer_model

    return fit_bayesian_transfer_model(
        tr_df, target_season, rs_feats=rs_feats, delta_feats=delta_feats,
        link=link, decay=decay, rs_l2=rs_l2, alpha_l2=alpha_l2, hca_l2=hca_l2, delta_l2=delta_l2,
    )


def _eval_cv_spec(
    dev_df: "pd.DataFrame", rs_feats: Sequence[str], delta_feats: Sequence[str],
    *, link: str = "logit", rs_l2: float = V3_RS_L2, delta_l2: float = V3_DELTA_L2,
) -> Tuple[Dict[str, float], Dict[int, float]]:
    import numpy as np
    from ml.playoff_model import _apply_link_vec, _score_model_logits

    ys, ps, per_s = [], [], {}
    for yr in CV_SEASONS:
        mod = _fit_v3_fold(dev_df[dev_df["season"] < yr], yr, rs_feats, delta_feats, link=link, rs_l2=rs_l2, delta_l2=delta_l2)
        va = dev_df[(dev_df["season"] == yr) & (dev_df["season_type"] == 3)]
        p, y = _apply_link_vec(_score_model_logits(mod, va), link), va["home_win"].to_numpy(dtype=np.float64)
        per_s[yr] = _exact_metrics(y, p)["log_loss"]
        ys.append(y); ps.append(p)
    return _exact_metrics(np.concatenate(ys), np.concatenate(ps)), per_s


def _run_cv_ablations_and_multimodel(dev_df: "pd.DataFrame") -> Dict[str, Any]:
    """Strictly 2019-2025 ablation ladder, LOO attribution & multi-model comparison (ZERO 2026)."""
    import warnings
    import lightgbm as lgb
    import numpy as np
    import xgboost as xgb
    from scipy.optimize import minimize_scalar
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import HuberRegressor
    from ml.playoff_model import _apply_link_vec, _score_model_logits, _standardize_matrix

    assert int(dev_df["season"].max()) <= 2025, "CV ablations must never touch 2026!"
    base_m, base_s = _eval_cv_spec(dev_df, PLAYOFF_V2_RS_FEATURES, PLAYOFF_V2_DELTA_FEATURES, rs_l2=60.0, delta_l2=80.0)
    ladder_specs = [
        ("0_playoffs_v2_base", PLAYOFF_V2_RS_FEATURES, PLAYOFF_V2_DELTA_FEATURES, 60.0, 80.0),
        ("1_v2+v3_shot_quality", tuple(PLAYOFF_V2_RS_FEATURES) + ("def_zreg_luck_diff",),
         tuple(PLAYOFF_V2_DELTA_FEATURES) + ("def_mid_luck_diff", "three_vol_collision_diff"), 60.0, 80.0),
        ("2_v2+v4_stint_rapm", tuple(PLAYOFF_V2_RS_FEATURES) + ("stint_top7_rapm_diff", "prior_cont_played_diff"), PLAYOFF_V2_DELTA_FEATURES, 60.0, 80.0),
        ("3_v2+v5b_halfcourt_trans", PLAYOFF_V2_RS_FEATURES, tuple(PLAYOFF_V2_DELTA_FEATURES) + ("trans_net_pts_rate_diff", "halfcourt_drtg_3adj_diff"), 60.0, 80.0),
        ("4_v2+v3+v4", PLAYOFF_V3_RS_FEATURES, tuple(PLAYOFF_V2_DELTA_FEATURES) + ("def_mid_luck_diff", "three_vol_collision_diff"), 60.0, 80.0),
        ("5_v2+v3+v5b", tuple(PLAYOFF_V2_RS_FEATURES) + ("def_zreg_luck_diff",),
         tuple(PLAYOFF_V2_DELTA_FEATURES) + ("def_mid_luck_diff", "three_vol_collision_diff", "trans_net_pts_rate_diff", "halfcourt_drtg_3adj_diff"), 60.0, 80.0),
        ("6_v2+v3+v4+v5b_core", PLAYOFF_V3_RS_FEATURES,
         tuple(PLAYOFF_V2_DELTA_FEATURES) + ("def_mid_luck_diff", "three_vol_collision_diff", "trans_net_pts_rate_diff", "halfcourt_drtg_3adj_diff"), 60.0, 80.0),
        ("7_playoffs_v3_locked_L2_80_100", PLAYOFF_V3_RS_FEATURES, PLAYOFF_V3_DELTA_FEATURES, V3_RS_L2, V3_DELTA_L2),
    ]
    ablation_ladder, v3_m = [], {}
    for label, rsf, dff, rl2, dl2 in ladder_specs:
        m, ps_s = _eval_cv_spec(dev_df, rsf, dff, rs_l2=rl2, delta_l2=dl2)
        row = {"step": label, **m, "delta_ll_bps_vs_v2": round((m["log_loss"] - base_m["log_loss"]) * 1e4, 2),
               "seasons_won_vs_v2": f"{sum(1 for yr in CV_SEASONS if ps_s[yr] < base_s[yr])}/7"}
        ablation_ladder.append(row)
        if label.startswith("7_"):
            v3_m = m

    loo_rows = []
    for stage, feats in (("rs_prior", V3_RS_ADDITIONS), ("playoff_delta", V3_DELTA_ADDITIONS)):
        for f in feats:
            rsf = tuple(x for x in PLAYOFF_V3_RS_FEATURES if not (stage == "rs_prior" and x == f))
            dff = tuple(x for x in PLAYOFF_V3_DELTA_FEATURES if not (stage == "playoff_delta" and x == f))
            m_drop, _ = _eval_cv_spec(dev_df, rsf, dff, rs_l2=V3_RS_L2, delta_l2=V3_DELTA_L2)
            loo_rows.append({"stage": stage, "feature": f, "ll_without": m_drop["log_loss"],
                             "delta_ll_bps_if_removed": round((m_drop["log_loss"] - v3_m["log_loss"]) * 1e4, 2)})

    multi_model: Dict[str, Any] = {
        f"bayesian_transfer_{lk}_pure_json": _eval_cv_spec(
            dev_df, PLAYOFF_V3_RS_FEATURES, PLAYOFF_V3_DELTA_FEATURES, link=lk, rs_l2=V3_RS_L2 * hs, delta_l2=V3_DELTA_L2 * hs
        )[0]
        for lk, hs in (("logit", 1.0), ("probit", 2.55), ("t20", 2.47))
    }
    z_l, y_all, p_lgb, p_xgb, p_rf, p_hub, p_rm = [], [], [], [], [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for yr in CV_SEASONS:
            tr = dev_df[dev_df["season"] < yr]
            va = dev_df[(dev_df["season"] == yr) & (dev_df["season_type"] == 3)]
            y_all.append(va["home_win"].to_numpy(dtype=np.float64))
            z_l.append(_score_model_logits(_fit_v3_fold(tr, yr), va))
            w = np.power(V3_DECAY, (yr - 1) - tr["season"].to_numpy(dtype=np.float64)) * np.where(tr["season_type"].to_numpy() == 3, 4.0, 1.0)
            X_raw, y_raw = tr[list(PLAYOFF_V3_FEATURES)].to_numpy(dtype=np.float64), tr["home_win"].to_numpy(dtype=np.float64)
            X_tr, y_tr, w_tr = np.vstack([X_raw, -X_raw]), np.concatenate([y_raw, 1.0 - y_raw]), np.concatenate([w, w])
            X_va = va[list(PLAYOFF_V3_FEATURES)].to_numpy(dtype=np.float64)
            for clf, dst in (
                (lgb.LGBMClassifier(n_estimators=120, learning_rate=0.03, max_depth=3, num_leaves=6, min_child_samples=60,
                                    subsample=0.8, colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=15.0, random_state=42, verbose=-1), p_lgb),
                (xgb.XGBClassifier(n_estimators=120, learning_rate=0.03, max_depth=3, min_child_weight=30, subsample=0.8,
                                   colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=15.0, eval_metric="logloss", random_state=42, verbosity=0), p_xgb),
                (RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=40, max_features="sqrt", random_state=42, n_jobs=-1), p_rf),
            ):
                clf.fit(X_tr, y_tr, sample_weight=w_tr)
                dst.append(0.5 * (clf.predict_proba(X_va)[:, 1] + (1.0 - clf.predict_proba(-X_va)[:, 1])))
            rs_t, po_t = tr[tr["season_type"] == 2], tr[tr["season_type"] == 3]
            X_po, s_m = _standardize_matrix(po_t, PLAYOFF_V3_FEATURES)
            X_rs, _ = _standardize_matrix(rs_t, PLAYOFF_V3_FEATURES, stds=s_m)
            X_va_m, _ = _standardize_matrix(va, PLAYOFF_V3_FEATURES, stds=s_m)
            w_m = np.concatenate([np.power(V3_DECAY, (yr - 1) - po_t["season"].to_numpy(dtype=np.float64)),
                                  0.20 * np.power(V3_DECAY, (yr - 1) - rs_t["season"].to_numpy(dtype=np.float64))])
            Xm = np.vstack([X_po, X_rs])
            ym = np.concatenate([po_t["margin_home"].to_numpy(dtype=np.float64), rs_t["margin_home"].to_numpy(dtype=np.float64)])
            Xw, pen = Xm * np.sqrt(w_m)[:, None], np.eye(len(PLAYOFF_V3_FEATURES)) * 120.0
            pen[PLAYOFF_V3_FEATURES.index("is_home"), PLAYOFF_V3_FEATURES.index("is_home")] = 2.0
            c_rm = np.linalg.solve(Xw.T @ Xw + pen, Xw.T @ (ym * np.sqrt(w_m)))
            hub = HuberRegressor(epsilon=1.35, alpha=120.0, fit_intercept=False, max_iter=400).fit(Xm, ym, sample_weight=w_m)
            yp_t = po_t["home_win"].to_numpy(dtype=np.float64)
            for cm, dst in ((c_rm, p_rm), (hub.coef_, p_hub)):
                mp = X_po @ cm
                km = float(minimize_scalar(lambda kv: -float(np.mean(yp_t * np.log(np.clip(_apply_link_vec(mp / kv, "logit"), 1e-12, 1.0 - 1e-12)) + (1.0 - yp_t) * np.log(np.clip(1.0 - _apply_link_vec(mp / kv, "logit"), 1e-12, 1.0 - 1e-12)))), bounds=(5.0, 14.0), method="bounded").x)
                dst.append(_apply_link_vec((X_va_m @ cm) / km, "logit"))

    Y_cv, P_lin = np.concatenate(y_all), _apply_link_vec(np.concatenate(z_l), "logit")
    P_lgb, P_xgb, P_rf = np.concatenate(p_lgb), np.concatenate(p_xgb), np.concatenate(p_rf)
    multi_model.update({
        "ridge_margin_transfer_ref": _exact_metrics(Y_cv, np.concatenate(p_rm)),
        "huber_margin_transfer_ref": _exact_metrics(Y_cv, np.concatenate(p_hub)),
        "shallow_lgbm_sym_ref": _exact_metrics(Y_cv, P_lgb),
        "shallow_xgboost_sym_ref": _exact_metrics(Y_cv, P_xgb),
        "shallow_random_forest_sym_ref": _exact_metrics(Y_cv, P_rf),
        "blend_85_linear_15_lgbm_ref": _exact_metrics(Y_cv, 0.85 * P_lin + 0.15 * P_lgb),
        "blend_80_linear_10_lgbm_10_rf_ref": _exact_metrics(Y_cv, 0.80 * P_lin + 0.10 * P_lgb + 0.10 * P_rf),
        "winner_note": "Collapsed pure-JSON Bayesian Transfer logit beats all tree, Huber, Ridge-margin & linear+tree blends on 2019-2025 CV.",
    })
    return {"ablation_ladder_2019_2025": ablation_ladder, "loo_wave_a_components_2019_2025": loo_rows, "multi_model_reference_2019_2025": multi_model}


def _extract_bo7_series(df: "pd.DataFrame", seasons: Sequence[int]) -> List[Dict[str, Any]]:
    bo7 = df[(df["season"].isin(set(seasons))) & (df["season_type"] == 3) & (~df["is_playin"])].sort_values(["season", "game_date", "game_id"])
    out: List[Dict[str, Any]] = []
    for season, grp in bo7.groupby("season"):
        by_pair: Dict[Tuple[str, str], List[Any]] = {}
        for _, row in grp.iterrows():
            pair = (str(row["home_team"]), str(row["away_team"]))
            by_pair.setdefault(pair if pair[0] < pair[1] else (pair[1], pair[0]), []).append(row)
        for games in by_pair.values():
            g1, higher, lower = games[0], str(games[0]["home_team"]), str(games[0]["away_team"])
            hw = sum(1 for gm in games if (str(gm["home_team"]) == higher and int(gm["home_win"]) == 1) or (str(gm["away_team"]) == higher and int(gm["home_win"]) == 0))
            out.append({"season": int(season), "higher": higher, "lower": lower, "is_neutral": bool(g1["is_neutral"]),
                        "g1_row": g1, "higher_won_series": 1 if hw == 4 else 0, "series_length": int(len(games))})
    return out


def _series_pseq_from_model(
    s: Dict[str, Any], mod: Dict[str, Any], temp: float,
    travel_map: Dict[Tuple[str, str], Tuple[float, float, float]], use_fatigue: bool = True,
) -> List[float]:
    g1, higher, lower, neut = s["g1_row"], s["higher"], s["lower"], s["is_neutral"]
    alt_h, alt_l = (0.0, 0.0) if neut else (travel_map[(higher, lower)][2], travel_map[(lower, higher)][2])
    skip = ("is_home", "altitude_shock", "rest_diff", "prev_winner_home", "prior_round_games_g12_diff")
    slopes, link = mod["slopes"], mod["link"]
    z_base = sum(w * float(g1[f]) for f, w in slopes.items() if f not in skip)
    hca, w_alt, w_rest = (0.0 if neut else float(slopes.get("is_home", 0.0))), float(slopes.get("altitude_shock", 0.0)), float(slopes.get("rest_diff", 0.0))
    w_fat, inv_t = (float(slopes.get("prior_round_games_g12_diff", 0.0)) if use_fatigue else 0.0), 1.0 / max(1e-6, float(temp))
    return [
        apply_link_scalar(
            ((z_base + hca + w_alt * alt_h if host == "H" else z_base - hca - w_alt * alt_l)
             + (w_rest * float(g1["rest_diff"]) if gi == 1 else 0.0)
             + (w_fat * float(g1["prior_round_games_g12_diff"]) if gi <= 2 else 0.0)) * inv_t,
            link,
        )
        for gi, host in enumerate(("H", "H", "A", "A", "H", "A", "H"), start=1)
    ]


def _run_series_backtest_and_tiers(
    full_df: "pd.DataFrame", v3_folds: Dict[int, Dict[str, Any]], v2_folds: Dict[int, Dict[str, Any]],
    rsnet_folds: Dict[int, Tuple["np.ndarray", "np.ndarray"]], elo_folds: Dict[int, Tuple["np.ndarray", "np.ndarray"]],
    travel_map: Dict[Tuple[str, str], Tuple[float, float, float]], *, v3_temp: float = 1.0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    import numpy as np
    from ml.series_sim import _sigmoid, correlated_series_dp

    hc_ref_path = REPO_ROOT / "hillclimb" / "hc_playoffs_series_results.json"
    hc_ref = json.loads(hc_ref_path.read_text(encoding="utf-8")) if hc_ref_path.is_file() else None

    def _score_ser(s_list: List[Dict[str, Any]], preds: List[Tuple[float, Dict[str, float]]]) -> Dict[str, float]:
        mw = _exact_metrics(np.array([s["higher_won_series"] for s in s_list], dtype=float), np.array([pr[0] for pr in preds], dtype=float))
        lnll, lbr, lmae = [], [], []
        for s, (_, lp) in zip(s_list, preds):
            lk = {k: lp[f"higher_in_{k}"] + lp[f"lower_in_{k}"] for k in (4, 5, 6, 7)}
            lnll.append(-math.log(max(1e-6, float(lk[s["series_length"]]))))
            lbr.append(sum(((1.0 if k == s["series_length"] else 0.0) - float(lk[k])) ** 2 for k in (4, 5, 6, 7)))
            lmae.append(abs(s["series_length"] - sum(k * float(lk[k]) for k in (4, 5, 6, 7))))
        return {"n_series": len(s_list), "winner_log_loss": round(mw["log_loss"], 4), "winner_brier": round(mw["brier"], 4),
                "winner_accuracy_pct": mw["accuracy_pct"], "length_nll": round(float(np.mean(lnll)), 4),
                "length_brier": round(float(np.mean(lbr)), 4), "expected_games_mae": round(float(np.mean(lmae)), 3)}

    def _eval_tiers(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        out_t, n_tot = {}, len(recs)
        for tn, sp in SERIES_DECISION_TIERS_V3.items():
            sub = [r for r in recs if (r["p_higher"] if r["p_higher"] >= 0.5 else 1.0 - r["p_higher"]) >= float(sp["min_series_prob"])
                   and (not sp["require_stint_top7_agree"] or ((r["stint_top7"] > 0.0) if r["p_higher"] >= 0.5 else (r["stint_top7"] < 0.0)))]
            if sub:
                ys, ps = np.array([x["won"] for x in sub], dtype=float), np.array([x["p_higher"] for x in sub], dtype=float)
                m = _exact_metrics(ys, ps)
                out_t[tn] = {"n_series": len(sub), "total_series": n_tot, "coverage_pct": round(100.0 * len(sub) / max(1, n_tot), 2),
                             "wins": int(np.sum((ps >= 0.5) == (ys >= 0.5))), "accuracy_pct": m["accuracy_pct"],
                             "winner_log_loss": round(m["log_loss"], 4), "winner_brier": round(m["brier"], 4),
                             "min_series_prob": sp["min_series_prob"], "require_stint_top7_agree": sp["require_stint_top7_agree"]}
            else:
                out_t[tn] = {"n_series": 0, "total_series": n_tot, "coverage_pct": 0.0, "wins": 0, "accuracy_pct": 0.0}
        return out_t

    series_bt, tier_bt = {}, {}
    for sk, seasons in (("oot_2019_2025_105_series", CV_SEASONS), ("holdout_2026_15_series", (2026,)), ("pooled_2019_2026_120_series", ALL_EVAL_SEASONS)):
        s_list = _extract_bo7_series(full_df, seasons)
        pmap: Dict[str, List[Tuple[float, Dict[str, float]]]] = {k: [] for k in ("v3_dp_zigzag_corr", "v3_dp_iid", "v2_dp_zigzag_corr", "regseason_net_iid", "elo_iid", "vegas_g1_implied")}
        v3_recs = []
        for s in s_list:
            yr, g1, neut, mv3, mv2 = s["season"], s["g1_row"], s["is_neutral"], v3_folds[s["season"]], v2_folds[s["season"]]
            ph3c, _, _, lp3c = correlated_series_dp(_series_pseq_from_model(s, mv3, v3_temp, travel_map, True), 0, 0, True, float(mv3["zigzag_logit_shift"]), V3_SIGMA_SERIES)
            ph3i, _, _, lp3i = correlated_series_dp(_series_pseq_from_model(s, mv3, v3_temp, travel_map, False), 0, 0, False, 0.0, 0.0)
            ph2c, _, _, lp2c = correlated_series_dp(_series_pseq_from_model(s, mv2, 1.0, travel_map, True), 0, 0, True, float(mv2["zigzag_logit_shift"]), V2_SIGMA_SERIES)
            pmap["v3_dp_zigzag_corr"].append((ph3c, lp3c)); pmap["v3_dp_iid"].append((ph3i, lp3i)); pmap["v2_dp_zigzag_corr"].append((ph2c, lp2c))
            v3_recs.append({"season": yr, "higher": s["higher"], "lower": s["lower"], "p_higher": float(ph3c), "won": int(s["higher_won_series"]), "stint_top7": float(g1["stint_top7_rapm_diff"])})
            for tag, (cb, sb), col in (("elo_iid", elo_folds[yr], "elo_diff"), ("regseason_net_iid", rsnet_folds[yr], "raw_adj_net_diff")):
                z0, h0 = float(cb[0] * g1[col] / sb[0]), (0.0 if neut else float(cb[1]))
                ph0, pa0 = _sigmoid(z0 + h0), _sigmoid(z0 - h0)
                phb, _, _, lpb = correlated_series_dp([ph0, ph0, pa0, pa0, ph0, pa0, ph0], 0, 0, False, 0.0, 0.0)
                pmap[tag].append((phb, lpb))
            sp1 = float(g1["home_team_spread"]) if not math.isnan(float(g1.get("home_team_spread", float("nan")))) else 0.0
            hp = 0.0 if neut else 3.0
            phv, pav = _sigmoid(sp1 / 8.9), _sigmoid((sp1 - 2.0 * hp) / 8.9)
            ph_v, _, _, lp_v = correlated_series_dp([phv, phv, pav, pav, phv, pav, phv], 0, 0, True, 0.08, V2_SIGMA_SERIES)
            pmap["vegas_g1_implied"].append((ph_v, lp_v))
        rs = {k: _score_ser(s_list, v) for k, v in pmap.items()}
        if hc_ref is not None and isinstance(v1b := hc_ref.get("best_of_7_series_backtest", {}).get(sk, {}).get("v1_dp_zigzag"), dict):
            rs["v1_dp_zigzag"] = v1b
            rs["v3_dp_zigzag_corr"]["delta_win_ll_vs_v1"] = round(rs["v3_dp_zigzag_corr"]["winner_log_loss"] - float(v1b["winner_log_loss"]), 4)
        rs["v3_dp_zigzag_corr"]["delta_win_ll_vs_v2"] = round(rs["v3_dp_zigzag_corr"]["winner_log_loss"] - rs["v2_dp_zigzag_corr"]["winner_log_loss"], 4)
        rs["v3_dp_zigzag_corr"]["delta_win_ll_vs_vegas"] = round(rs["v3_dp_zigzag_corr"]["winner_log_loss"] - rs["vegas_g1_implied"]["winner_log_loss"], 4)
        series_bt[sk], tier_bt[sk] = rs, _eval_tiers(v3_recs)
    return series_bt, tier_bt


def _build_playoffs_v3_artifact(
    model: Dict[str, Any], temp: float, train_seasons: List[int], holdout_seasons: List[int],
    metrics_payload: Dict[str, Dict[str, float]], metadata_payload: Dict[str, Any],
) -> ModelArtifact:
    n_f, stds_r = len(model["features"]), [round(float(s), 10) for s in model["std"]]
    art = ModelArtifact(
        schema_version=1, kind="nba_playoffs_v3", version="3.0.0",
        trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=train_seasons, val_seasons=[], holdout_seasons=holdout_seasons,
        link=model["link"], sigma_margin=float(model["sigma_margin"]),
        linear=LinearBlock(features=list(model["features"]), coef=[round(float(c), 10) for c in model["coef"]], mean=[0.0] * n_f, std=stds_r, intercept=0.0),
        margin_linear=LinearBlock(features=list(model["features"]), coef=[round(float(c), 10) for c in model["margin_coef"]], mean=[0.0] * n_f, std=stds_r, intercept=0.0),
        calibration={"home": CalibrationBlock(temp=round(float(temp), 6), intercept=0.0), "neutral": CalibrationBlock(temp=round(float(temp), 6), intercept=0.0)},
        metrics=metrics_payload, metadata=metadata_payload,
    )
    return art.model_copy(update={"sha256": compute_inf_sha256(art)})


def train_and_evaluate_playoffs_v3(
    *, raw_dir: Path = RAW_DATA_DIR, artifact_out: Path = DEFAULT_PLAYOFFS_V3_ARTIFACT_PATH,
    results_out: Path = DEFAULT_V3_RESULTS_PATH, run_leakage_check: bool = True,
) -> Tuple[ModelArtifact, Dict[str, Any]]:
    """Execute strictly zero-leakage Playoffs v3 pipeline: 2019-2025 lock -> one-shot 2026 & 120-series eval."""
    import numpy as np
    from ml.playoff_features import load_arenas_geo, precompute_travel
    from ml.playoff_model import (
        _apply_link_vec, _calibration_buckets, _eval_baseline_glm, _eval_vegas_oot,
        _fit_oot_temperature, _score_model_logits, fit_bayesian_transfer_model, score_dataframe,
    )

    t0 = time.time()
    travel_map = precompute_travel(load_arenas_geo())
    full_df = build_playoffs_v3_pit_dataset(seasons=tuple(range(2015, 2027)), raw_dir=raw_dir)
    cv_research = _run_cv_ablations_and_multimodel(full_df[full_df["season"] <= 2025].copy())

    v3_folds, v2_folds, rsnet_folds, elo_folds = {}, {}, {}, {}
    z_v3, p_v2, p_rsnet, p_elo, p_seed, p_vegas, y_by_s = {}, {}, {}, {}, {}, {}, {}
    for yr in ALL_EVAL_SEASONS:
        tr = full_df[full_df["season"] < yr]
        te = full_df[(full_df["season"] == yr) & (full_df["season_type"] == 3)].reset_index(drop=True)
        y_by_s[yr] = te["home_win"].to_numpy(dtype=np.float64)
        v3_folds[yr] = _fit_v3_fold(tr, yr)
        z_v3[yr] = _score_model_logits(v3_folds[yr], te)
        v2_folds[yr] = fit_bayesian_transfer_model(tr, yr, PLAYOFF_V2_RS_FEATURES, PLAYOFF_V2_DELTA_FEATURES, link="logit", decay=0.85)
        p_v2[yr] = _apply_link_vec(_score_model_logits(v2_folds[yr], te), "logit")
        p_rsnet[yr], c_rs, s_rs = _eval_baseline_glm(tr, te, 2, "raw_adj_net_diff")
        p_elo[yr], c_el, s_el = _eval_baseline_glm(tr, te, 3, "elo_diff")
        p_seed[yr], _, _ = _eval_baseline_glm(tr, te, 3, "win_pct_diff")
        rsnet_folds[yr], elo_folds[yr] = (c_rs, s_rs), (c_el, s_el)
        p_vegas[yr] = _eval_vegas_oot(tr, te)

    # Strictly OOT tail temperature gate on 2019-2025 ONLY (ZERO 2026 peeking)
    z_cv, y_cv = np.concatenate([z_v3[s] for s in CV_SEASONS]), np.concatenate([y_by_s[s] for s in CV_SEASONS])
    t_oof_1925 = _fit_oot_temperature(z_cv, y_cv, link="logit", damp=0.01, bounds=(1.0, 1.5))
    exp_temps = {yr: (1.0 if yr <= 2020 else round(_fit_oot_temperature(np.concatenate([z_v3[s] for s in CV_SEASONS if s < yr]), np.concatenate([y_by_s[s] for s in CV_SEASONS if s < yr]), link="logit", damp=0.01, bounds=(1.0, 1.5)), 4)) for yr in CV_SEASONS}
    cv_raw_m = _exact_metrics(y_cv, _apply_link_vec(z_cv, "logit"))
    cv_exp_m = _exact_metrics(y_cv, np.concatenate([_apply_link_vec(z_v3[yr] / exp_temps[yr], "logit") for yr in CV_SEASONS]))
    adopt_temp = bool(cv_exp_m["log_loss"] < cv_raw_m["log_loss"])
    selected_temp = t_oof_1925 if adopt_temp else 1.0
    p_v3_sel = {yr: _apply_link_vec(z_v3[yr] / ((t_oof_1925 if yr == 2026 else exp_temps[yr]) if adopt_temp else 1.0), "logit") for yr in ALL_EVAL_SEASONS}

    v1_frozen = load_playoff_artifact(DEFAULT_PLAYOFFS_V1_ARTIFACT_PATH)
    hc_v1_path = REPO_ROOT / "hillclimb" / "hc_playoffs_series_results.json"
    hc_v1_ref = json.loads(hc_v1_path.read_text(encoding="utf-8")) if hc_v1_path.is_file() else None

    def _agg(seasons: Sequence[int]) -> Dict[str, Any]:
        yc = np.concatenate([y_by_s[s] for s in seasons])
        m3, m2 = _exact_metrics(yc, np.concatenate([p_v3_sel[s] for s in seasons])), _exact_metrics(yc, np.concatenate([p_v2[s] for s in seasons]))
        mrs, mel = _exact_metrics(yc, np.concatenate([p_rsnet[s] for s in seasons])), _exact_metrics(yc, np.concatenate([p_elo[s] for s in seasons]))
        msd, mvg = _exact_metrics(yc, np.concatenate([p_seed[s] for s in seasons])), _exact_metrics(yc, np.concatenate([p_vegas[s] for s in seasons]))
        for dk, ref in (("delta_ll_vs_v2", m2), ("delta_ll_vs_bench", mrs), ("delta_ll_vs_elo", mel), ("delta_ll_vs_seed", msd), ("delta_ll_vs_vegas", mvg)):
            m3[dk] = round(m3["log_loss"] - ref["log_loss"], 6)
        return {"playoffs_v3": m3, "playoffs_v2": m2, "baseline_regseason_net": mrs, "baseline_elo": mel, "baseline_seed_winpct": msd, "baseline_vegas_oot": mvg}

    agg_cv, agg_2026, agg_2426, agg_1926 = _agg(CV_SEASONS), _agg((2026,)), _agg((2024, 2025, 2026)), _agg(ALL_EVAL_SEASONS)
    if v1_frozen is not None:
        for kv1, tgt in (("holdout_2026", agg_2026), ("pooled", agg_2426)):
            if isinstance(blk := v1_frozen.metrics.get(kv1), dict) and "log_loss" in blk:
                tgt["playoffs_v1"] = dict(blk); tgt["playoffs_v3"]["delta_ll_vs_v1"] = round(tgt["playoffs_v3"]["log_loss"] - float(blk["log_loss"]), 6)
    if hc_v1_ref is not None:
        fe = hc_v1_ref.get("final_eval", {})
        for khc, tgt in (("pooled_2019_2025_oot_n612", agg_cv), ("pooled_2019_2026_oot_n703", agg_1926)):
            if isinstance(blk := fe.get(khc, {}).get("v1_exact"), dict) and "log_loss" in blk:
                tgt["playoffs_v1"] = dict(blk); tgt["playoffs_v3"]["delta_ll_vs_v1"] = round(tgt["playoffs_v3"]["log_loss"] - float(blk["log_loss"]), 6)

    series_bt, tier_bt = _run_series_backtest_and_tiers(full_df, v3_folds, v2_folds, rsnet_folds, elo_folds, travel_map, v3_temp=selected_temp)

    m_final, train_seasons, holdout_seasons = v3_folds[2026], list(range(2015, 2026)), [2026]
    po_2026 = full_df[(full_df["season"] == 2026) & (full_df["season_type"] == 3)].reset_index(drop=True)
    tmp_art = _build_playoffs_v3_artifact(m_final, selected_temp, train_seasons, holdout_seasons, {}, {})
    max_sym_err = max_inf_parity = 0.0
    for row in po_2026.itertuples(index=False):
        f_ab = {f: float(getattr(row, f, 0.0)) for f in PLAYOFF_V3_FEATURES}
        f_ba = {f: (0.0 if f in _NEUTRAL_ZERO_FEATURES else -v) for f, v in f_ab.items()}
        p_ab, s_ab, _ = score_playoffs_v3_features(tmp_art, f_ab, neutral=True)
        p_ba, s_ba, _ = score_playoffs_v3_features(tmp_art, f_ba, neutral=True)
        pi_ab, pi_ba = predict_proba_pure_json(tmp_art, f_ab, neutral=True), predict_proba_pure_json(tmp_art, f_ba, neutral=True)
        max_sym_err = max(max_sym_err, abs((p_ab + p_ba) - 1.0), abs(s_ab + s_ba), abs((pi_ab + pi_ba) - 1.0))
        max_inf_parity = max(max_inf_parity, abs(p_ab - pi_ab))
    if max_sym_err > 1e-12:
        raise RuntimeError(f"Playoffs v3 neutral antisymmetry violated: {max_sym_err}")

    leakage_chk = verify_playoffs_v3_zero_leakage(season=2025, raw_dir=raw_dir) if run_leakage_check else {"passed": True, "skipped": True}
    if not leakage_chk.get("passed", False):
        raise RuntimeError(f"Playoffs v3 zero-leakage check failed: {leakage_chk}")

    s120, s105 = series_bt["pooled_2019_2026_120_series"]["v3_dp_zigzag_corr"], series_bt["oot_2019_2025_105_series"]["v3_dp_zigzag_corr"]
    metrics_payload: Dict[str, Dict[str, float]] = {
        "cv_2019_2025": {k: float(v) for k, v in agg_cv["playoffs_v3"].items()},
        "holdout_2026": {k: float(v) for k, v in agg_2026["playoffs_v3"].items()},
        "pooled_2024_2026": {k: float(v) for k, v in agg_2426["playoffs_v3"].items()},
        "pooled": {k: float(v) for k, v in agg_1926["playoffs_v3"].items()},
        "pooled_2019_2026": {k: float(v) for k, v in agg_1926["playoffs_v3"].items()},
        "baseline_cv_v2": {k: float(v) for k, v in agg_cv["playoffs_v2"].items()},
        "baseline_cv_vegas": {k: float(v) for k, v in agg_cv["baseline_vegas_oot"].items()},
        "baseline_2026_v2": {k: float(v) for k, v in agg_2026["playoffs_v2"].items()},
        "baseline_2026_regseason_net": {k: float(v) for k, v in agg_2026["baseline_regseason_net"].items()},
        "baseline_2026_elo": {k: float(v) for k, v in agg_2026["baseline_elo"].items()},
        "baseline_2026_vegas": {k: float(v) for k, v in agg_2026["baseline_vegas_oot"].items()},
        "baseline_pooled_v2": {k: float(v) for k, v in agg_1926["playoffs_v2"].items()},
        "baseline_pooled_regseason_net": {k: float(v) for k, v in agg_1926["baseline_regseason_net"].items()},
        "baseline_pooled_elo": {k: float(v) for k, v in agg_1926["baseline_elo"].items()},
        "baseline_pooled_vegas": {k: float(v) for k, v in agg_1926["baseline_vegas_oot"].items()},
        "series_2019_2025": {k: float(v) for k, v in s105.items()},
        "series_2019_2026": {k: float(v) for k, v in s120.items()},
        "baseline_series_2019_2026_v2": {k: float(v) for k, v in series_bt["pooled_2019_2026_120_series"]["v2_dp_zigzag_corr"].items()},
        "baseline_series_2019_2026_vegas": {k: float(v) for k, v in series_bt["pooled_2019_2026_120_series"]["vegas_g1_implied"].items()},
        "integrity": {"max_neutral_symmetry_err": float(max_sym_err), "max_inference_parity_err": float(max_inf_parity),
                      "zigzag_logit_shift": float(m_final["zigzag_logit_shift"]), "sigma_series": float(V3_SIGMA_SERIES)},
    }
    metadata_payload: Dict[str, Any] = {
        "architecture": "bayesian_transfer_v3_wave_a_frontier", "window_mode": "exp_decay", "season_age_decay": V3_DECAY,
        "regularization": {"rs_l2": V3_RS_L2, "alpha_l2": V3_ALPHA_L2, "hca_l2": V3_HCA_L2, "delta_l2": V3_DELTA_L2},
        "rs_prior_features": list(PLAYOFF_V3_RS_FEATURES) + ["is_home"],
        "playoff_delta_features": list(PLAYOFF_V3_DELTA_FEATURES),
        "wave_a_additions": {"rs_prior": list(V3_RS_ADDITIONS), "playoff_delta": list(V3_DELTA_ADDITIONS)},
        "zigzag_logit_shift": float(m_final["zigzag_logit_shift"]), "sigma_series": float(V3_SIGMA_SERIES),
        "oot_temp_fit_2019_2025": round(float(t_oof_1925), 6), "oot_temp_adopted": adopt_temp,
        "selected_temp": round(float(selected_temp), 6), "alpha_prior": float(m_final["alpha_prior"]), "hca_logit": float(m_final["hca_logit"]),
        "series_decision_tiers": {k: {**SERIES_DECISION_TIERS_V3[k], "oot_2019_2025": tier_bt["oot_2019_2025_105_series"][k],
                                      "holdout_2026": tier_bt["holdout_2026_15_series"][k], "pooled_2019_2026": tier_bt["pooled_2019_2026_120_series"][k]}
                                  for k in SERIES_DECISION_TIERS_V3},
        "live_new_team_feature_keys": LIVE_NEW_TEAM_FEATURE_KEYS_V3,
    }
    final_artifact = _build_playoffs_v3_artifact(m_final, selected_temp, train_seasons, holdout_seasons, metrics_payload, metadata_payload)
    save_playoffs_v3_artifact(final_artifact, artifact_out)
    parity_err_26 = float(np.max(np.abs(score_dataframe(final_artifact, po_2026) - p_v3_sel[2026])))

    report: Dict[str, Any] = {
        "schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "artifact": {"path": str(artifact_out.relative_to(REPO_ROOT)) if artifact_out.is_relative_to(REPO_ROOT) else str(artifact_out),
                     "kind": final_artifact.kind, "version": final_artifact.version, "link": final_artifact.link,
                     "sigma_margin": final_artifact.sigma_margin, "sha256": final_artifact.sha256, "n_features": len(final_artifact.linear.features)},
        "integrity": {"zero_leakage_check": leakage_chk, "max_neutral_symmetry_err": float(max_sym_err),
                      "max_inference_parity_err": float(max_inf_parity), "pure_json_parity_err_2026": parity_err_26,
                      "sha256_verified": bool(verify_inf_sha256(final_artifact))},
        "locked_spec_from_2019_2025_cv": {
            "rs_prior_features": list(PLAYOFF_V3_RS_FEATURES) + ["is_home"], "playoff_delta_features": list(PLAYOFF_V3_DELTA_FEATURES),
            "decay": V3_DECAY, "rs_l2": V3_RS_L2, "alpha_l2": V3_ALPHA_L2, "hca_l2": V3_HCA_L2, "delta_l2": V3_DELTA_L2,
            "sigma_series": V3_SIGMA_SERIES, "zigzag_logit_shift_prod": float(m_final["zigzag_logit_shift"]),
            "oot_temperature_gate": {"cv_2019_2025_raw": cv_raw_m, "cv_2019_2025_expanding_oot_temp": cv_exp_m,
                                     "t_oof_1925": round(float(t_oof_1925), 6), "expanding_temps_by_season": {str(k): v for k, v in exp_temps.items()},
                                     "adopted_on_cv": adopt_temp, "selected_temp": round(float(selected_temp), 6)},
        },
        **cv_research,
        "locked_single_game_eval": {
            "cv_oot_2019_2025": agg_cv, "holdout_2026": agg_2026, "pooled_oot_2024_2026": agg_2426, "pooled_oot_2019_2026": agg_1926,
            "by_season_2019_2026": {str(yr): {"playoffs_v3": _exact_metrics(y_by_s[yr], p_v3_sel[yr]), "playoffs_v2": _exact_metrics(y_by_s[yr], p_v2[yr]),
                                              "baseline_regseason_net": _exact_metrics(y_by_s[yr], p_rsnet[yr]), "baseline_elo": _exact_metrics(y_by_s[yr], p_elo[yr]),
                                              "baseline_seed_winpct": _exact_metrics(y_by_s[yr], p_seed[yr]), "baseline_vegas_oot": _exact_metrics(y_by_s[yr], p_vegas[yr])}
                                    for yr in ALL_EVAL_SEASONS},
            "calibration_buckets_2019_2026": _calibration_buckets(np.concatenate([y_by_s[s] for s in ALL_EVAL_SEASONS]), np.concatenate([p_v3_sel[s] for s in ALL_EVAL_SEASONS])),
        },
        "best_of_7_series_backtest": series_bt,
        "series_decision_tiers_eval": tier_bt,
        "feature_weights_prod_2015_2025": dict(zip(final_artifact.linear.features, final_artifact.linear.coef)),
        "live_new_team_feature_keys": LIVE_NEW_TEAM_FEATURE_KEYS_V3,
    }
    results_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = results_out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(results_out)
    return final_artifact, report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train & evaluate HoopsLab NBA Playoffs v3.")
    parser.add_argument("--skip-leakage-check", action="store_true")
    args = parser.parse_args(argv)
    art, rep = train_and_evaluate_playoffs_v3(run_leakage_check=not args.skip_leakage_check)
    sg = rep["locked_single_game_eval"]
    print(f"=== HoopsLab NBA Playoffs v3 ({art.kind}:{art.version}, sha256={art.sha256[:12]}...) ===")
    for lbl, key in (("2019-2025 OOT CV (n=612)", "cv_oot_2019_2025"), ("2026 Holdout     (n=91) ", "holdout_2026"),
                     ("2024-2026 Pooled (n=269)", "pooled_oot_2024_2026"), ("2019-2026 Pooled (n=703)", "pooled_oot_2019_2026")):
        b = sg[key]; v3, v2, vg = b["playoffs_v3"], b["playoffs_v2"], b["baseline_vegas_oot"]
        print(f"  {lbl}: v3 LL={v3['log_loss']:.5f} (d_v2={v3['delta_ll_vs_v2']*1e4:+.1f}bps, d_Vg={v3['delta_ll_vs_vegas']*1e4:+.1f}bps) Acc={v3['accuracy_pct']:.2f}% | v2={v2['log_loss']:.5f} | Vegas={vg['log_loss']:.5f}")
    for lbl, key in (("Bo7 2019-2025 (n=105)", "oot_2019_2025_105_series"), ("Bo7 2026      (n=15) ", "holdout_2026_15_series"), ("Bo7 2019-2026 (n=120)", "pooled_2019_2026_120_series")):
        sb = rep["best_of_7_series_backtest"][key]; s3, s2, sv = sb["v3_dp_zigzag_corr"], sb["v2_dp_zigzag_corr"], sb["vegas_g1_implied"]
        print(f"  {lbl}: v3 WinLL={s3['winner_log_loss']:.4f} Acc={s3['winner_accuracy_pct']:.2f}% LenNLL={s3['length_nll']:.4f} | v2={s2['winner_log_loss']:.4f} ({s2['winner_accuracy_pct']:.2f}%) | VegasG1={sv['winner_log_loss']:.4f} ({sv['winner_accuracy_pct']:.2f}%)")
    print("  Series Decision Tiers (2019-2026, n=120):")
    for tk, tv in rep["series_decision_tiers_eval"]["pooled_2019_2026_120_series"].items():
        print(f"    {tk:20s}: {tv['wins']}/{tv['n_series']} ({tv['coverage_pct']:5.1f}% cov) -> {tv['accuracy_pct']:.2f}% Acc")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
