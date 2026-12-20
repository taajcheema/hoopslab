#!/usr/bin/env python3
"""HoopsLab NBA Regular Season v6 Smart Kitchen-Sink Frontier, GP Market-Hybrid & 80%+ Decision Engine.

Pure-stdlib runtime helpers at top level (ZERO numpy/pandas/scipy/sklearn/lightgbm/xgboost/pickle
imports when loading or scoring `regseason_v6.json` and `regseason_v6_market.json`).

Strict walk-forward temporal discipline with ZERO leakage:
  1. 2^4 power-set ablation, V7_EXTRA NBA-native bonus signals, heteroscedastic sigma check,
     Layer-1 E1..E6 + Layer-2 convex simplex, GP-dependent Market-Hybrid stack, and Decision Tree /
     Pareto 80%+ rules are ALL selected/fit strictly on <= 2025 OOT CV (ZERO 2026/2027 peeking!).
  2. One-shot locked evaluation on Val 2025, Frozen 2026 Holdout (`tr<=2024` & `tr<=2025`),
     Unseen 2027 Forward OOS (`n=411`), and Pooled 2021-2027 (`n=7,644`).
  3. Pure-JSON SHA-256 verified exports:
     - `data/models/regseason_v6.json` (`kind="nba_regseason_v6"`, exact neutral <= 1e-12)
     - `data/models/regseason_v6_market.json` (`kind="nba_regseason_v6_market"`, exact neutral <= 1e-12)
     - `data/models/decision_tree_80.json` (Track A Pure Fundamental + Track B Market-Aware)
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple, Union

if TYPE_CHECKING:
    import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import CalibrationBlock, LinearBlock, ModelArtifact
from ml.decision_rules import (
    DEFAULT_DECISION_RULES_PATH,
    evaluate_decision_rules_on_split,
    fit_decision_rules_artifact,
    save_decision_rules,
)
from ml.inference import (
    apply_link,
    compute_artifact_sha256,
    load_pure_json_artifact,
    score_pure_json_artifact,
)

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_V6_MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v6.json"
DEFAULT_V6_MARKET_PATH = REPO_ROOT / "data" / "models" / "regseason_v6_market.json"
DEFAULT_V6_RESULTS_PATH = REPO_ROOT / "hillclimb" / "v6_kitchen_sink_results.json"
DEFAULT_V1_MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v1.json"
DEFAULT_V2_MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v2.json"

# Exact 2^4 power-set winner (32 features: v2 + v3_xefg + v4_stint_rapm + v5_role_inj + v5b_nattv)
REGSEASON_V6_FEATURES: Tuple[str, ...] = (
    "adj_ortg_diff", "adj_zreg_drtg_diff", "def_3opp_luck_slow", "fast_drtg_3opp_delta",
    "fast_def_3luck_delta", "win_pct_diff", "rest_diff", "b2b_diff", "altitude_shock",
    "tank_diff", "early_prior_net_diff", "active_par_diff", "injury_adj_pts",
    "roster_par_net_diff", "lineup_med_diff", "lineup_upgrade_diff", "top3_par_diff",
    "three_vol_collision_diff", "rim_collision_ctr_diff", "stint_lineup_orapm_diff",
    "stint_rapm_upgrade_diff", "stint_top2_rapm_diff", "prior_cont_played_diff",
    "cont_early_prior_diff", "dn_vol_diff", "rest_bounceback_par_diff",
    "multi_star_nl_conf_diff", "b2b_ot_fatigue_diff", "b2b_star_rest_diff",
    "return_rust_diff", "b2b_adj_missing_par_diff", "nat_tv_hca",
)
V6_MARKET_FEATURES: Tuple[str, ...] = ("v6_logit_early", "market_logit_early", "v6_logit_late", "market_logit_late")

LIVE_TEAM_FEATURE_KEYS_V6: Dict[str, Any] = {
    "v2_base_and_par": {
        "exporter": "ml.features_pit.export_latest_team_v2_snapshot",
        "team_keys": [
            "adj_ortg", "adj_drtg", "adj_net", "def_3opp_luck_slow", "fast_net",
            "fast_drtg_3opp_delta", "fast_def_3luck_delta", "last10_net", "prior_net",
            "roster_par_net", "lineup_med_net", "lineup_fast_net", "lineup_slow_net",
            "lineup_upgrade", "active_par", "missing_par", "top3_par", "top2_par",
            "best_par", "playoff_top8_net", "tank_flag", "gp", "wins", "losses",
            "win_pct", "prior_win_pct", "roster",
        ],
        "produces_matchup_features": [
            "adj_ortg_diff", "def_3opp_luck_slow", "fast_drtg_3opp_delta", "fast_def_3luck_delta",
            "win_pct_diff", "rest_diff", "b2b_diff", "altitude_shock", "tank_diff",
            "early_prior_net_diff", "active_par_diff", "injury_adj_pts", "roster_par_net_diff",
            "lineup_med_diff", "lineup_upgrade_diff", "top3_par_diff",
        ],
    },
    "v3_shot_quality": {
        "exporter": "ml.shot_quality_pit.export_latest_team_shot_quality",
        "team_keys": ["adj_zreg_drtg", "three_rate", "opp_three_rate", "rim_rate", "opp_rim_fg_vs_exp"],
        "league_baseline_keys": ["lg_three_rate", "lg_rim_rate", "lg_rim_excess"],
        "produces_matchup_features": ["adj_zreg_drtg_diff", "three_vol_collision_diff", "rim_collision_ctr_diff"],
    },
    "v4_stint_rapm": {
        "exporter": "ml.stint_rapm_pit.export_latest_team_stint_rapm",
        "team_keys": ["stint_lineup_orapm", "stint_rapm_upgrade", "stint_top2_rapm", "prior_cont_played", "prior_cont", "team_prior_net", "dn_vol"],
        "league_baseline_keys": [],
        "produces_matchup_features": ["stint_lineup_orapm_diff", "stint_rapm_upgrade_diff", "stint_top2_rapm_diff", "prior_cont_played_diff", "cont_early_prior_diff", "dn_vol_diff"],
    },
    "v5_injury_roles": {
        "exporter": "ml.injury_role_model.export_latest_team_injury_roles",
        "team_keys": ["rest_bounceback_par", "multi_star_nl_conf", "b2b_ot_fatigue", "b2b_star_rest", "return_rust", "b2b_adj_missing_par"],
        "league_baseline_keys": [],
        "produces_matchup_features": ["rest_bounceback_par_diff", "multi_star_nl_conf_diff", "b2b_ot_fatigue_diff", "b2b_star_rest_diff", "return_rust_diff", "b2b_adj_missing_par_diff"],
    },
    "v5b_schedule_context": {
        "exporter": "ml.nba_context_pit.export_latest_team_context",
        "team_keys": [],
        "schedule_keys": ["is_national_tv", "is_neutral"],
        "produces_matchup_features": ["nat_tv_hca"],
        "formula_notes": "nat_tv_hca = float(is_national_tv) * (0.0 if is_neutral else 1.0)",
    },
}
LIVE_TEAM_FIELDS_REQUIRED_V6: Tuple[str, ...] = tuple(
    dict.fromkeys(k for spec in LIVE_TEAM_FEATURE_KEYS_V6.values() for k in spec.get("team_keys", []))
)
_SQRT_2 = math.sqrt(2.0)


def _scalar_logit(p: float) -> float:
    pc = max(1e-6, min(1.0 - 1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


def _scalar_spread_to_market_logit(spread_home: float, probit_scale: float) -> float:
    return _scalar_logit(0.5 * (1.0 + math.erf(float(spread_home) / (float(probit_scale) * _SQRT_2))))


def load_v6_artifact(path: Union[str, Path] = DEFAULT_V6_MODEL_PATH) -> ModelArtifact:
    """Load and SHA-256 verify pure-JSON regseason_v6.json (zero ML/numpy/pickle imports)."""
    return load_pure_json_artifact(path, verify_hash=True)


def load_v6_market_artifact(path: Union[str, Path] = DEFAULT_V6_MARKET_PATH) -> ModelArtifact:
    """Load and SHA-256 verify pure-JSON regseason_v6_market.json (zero ML/numpy/pickle imports)."""
    return load_pure_json_artifact(path, verify_hash=True)


def score_v6_features(
    artifact: ModelArtifact, features: Mapping[str, float], *, neutral: bool = False
) -> Tuple[float, float, float, Dict[str, float]]:
    """Score pure-JSON regseason_v6.json -> (win_prob_home, fair_spread_home, z_logit, contribs)."""
    fdict = dict(features)
    if neutral:
        fdict["nat_tv_hca"] = 0.0
    z, sp, _, _, contribs = score_pure_json_artifact(artifact, fdict, neutral=neutral)
    return apply_link(z, artifact.link), sp, z, contribs


def build_v6_market_feature_dict(v6_logit: float, market_logit: float, min_gp: float, *, gp_threshold: float = 20.0) -> Dict[str, float]:
    """Assemble the 4 strictly odd GP-gated features for regseason_v6_market.json (pure stdlib)."""
    is_early = 1.0 if float(min_gp) <= float(gp_threshold) else 0.0
    is_late = 1.0 - is_early
    return {
        "v6_logit_early": is_early * float(v6_logit), "market_logit_early": is_early * float(market_logit),
        "v6_logit_late": is_late * float(v6_logit), "market_logit_late": is_late * float(market_logit),
    }


def score_v6_market_hybrid(
    artifact: ModelArtifact, v6_val: float, market_val: float, min_gp: float,
    *, v6_is_logit: bool = False, market_is_spread: bool = True, neutral: bool = False,
) -> Tuple[float, float, float]:
    """Score pure-JSON regseason_v6_market.json -> (win_prob_home, fair_spread_home, z_hybrid)."""
    spec = artifact.metadata.get("gp_stack_spec", {}) if isinstance(artifact.metadata, Mapping) else {}
    gp_thresh, probit_scale = float(spec.get("gp_threshold", 20.0)), float(spec.get("market_spread_probit_scale", 13.0))
    z_v6 = float(v6_val) if v6_is_logit else _scalar_logit(float(v6_val))
    z_mkt = _scalar_spread_to_market_logit(float(market_val), probit_scale) if market_is_spread else _scalar_logit(float(market_val))
    fdict = build_v6_market_feature_dict(z_v6, z_mkt, min_gp, gp_threshold=gp_thresh)
    z, sp, _, _, _ = score_pure_json_artifact(artifact, fdict, neutral=neutral)
    return apply_link(z, artifact.link), sp, z


def _save_model_artifact(artifact: ModelArtifact, dest: Path) -> Path:
    stamped = artifact.model_copy(update={"sha256": compute_artifact_sha256(artifact)})
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stamped.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def _build_v6_market_artifact(
    gp_params: Mapping[str, float], *, probit_scale: float, sigma_margin: float, link_scale_s: float,
    version: str = "6.0.0", metrics: Optional[Dict[str, Dict[str, float]]] = None, metadata_extra: Optional[Dict[str, Any]] = None,
) -> ModelArtifact:
    we, wl = float(gp_params["w_internal_early"]), float(gp_params["w_internal_late"])
    feats = list(V6_MARKET_FEATURES)
    coefs_z = [round(we, 6), round(1.0 - we, 6), round(wl, 6), round(1.0 - wl, 6)]
    coefs_m = [round(c * float(link_scale_s), 6) for c in coefs_z]
    meta: Dict[str, Any] = {
        "selected_family": "gp_dependent_convex_logit_simplex",
        "gp_stack_spec": {
            "type": "gp_step_convex_logit_simplex", "gp_threshold": int(gp_params["gp_threshold"]),
            "w_internal_early": round(we, 6), "w_market_early": round(1.0 - we, 6),
            "w_internal_late": round(wl, 6), "w_market_late": round(1.0 - wl, 6),
            "market_spread_probit_scale": round(float(probit_scale), 6), "link_scale_s": round(float(link_scale_s), 6),
        },
        "base_fundamental_artifact": "data/models/regseason_v6.json",
        **(metadata_extra or {}),
    }
    art = ModelArtifact(
        kind="nba_regseason_v6_market", version=version,
        trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=[2021, 2022, 2023, 2024, 2025], val_seasons=[2025], holdout_seasons=[2026],
        link="logit", sigma_margin=round(float(sigma_margin), 4),
        linear=LinearBlock(features=feats, coef=coefs_z, mean=[0.0] * 4, std=[1.0] * 4, intercept=0.0),
        margin_linear=LinearBlock(features=feats, coef=coefs_m, mean=[0.0] * 4, std=[1.0] * 4, intercept=0.0),
        calibration={"home": CalibrationBlock(temp=1.0, intercept=0.0), "neutral": CalibrationBlock(temp=1.0, intercept=0.0)},
        metrics=dict(metrics or {}), metadata=meta, sha256=None,
    )
    art.sha256 = compute_artifact_sha256(art)
    return ModelArtifact.model_validate(art.model_dump())


def build_v6_pit_dataset(*, raw_dir: Path = RAW_DATA_DIR, cache_parquet: Optional[Path] = None) -> "pd.DataFrame":
    """Build or load the unified strictly-PIT 5-track + V7_EXTRA + spreads feature matrix."""
    import numpy as np
    import pandas as pd

    if cache_parquet is not None and cache_parquet.is_file():
        return pd.read_parquet(cache_parquet)

    from ml.features_pit import build_regseason_pit_features
    from ml.injury_role_model import compute_pit_injury_roles
    from ml.nba_context_pit import build_pit_nba_context
    from ml.shot_quality_pit import build_pit_shot_quality_features
    from ml.stint_rapm_pit import build_or_load_pbp_stints, compute_pit_stint_rapm_features
    from ml.v6_experts import compute_pit_v7_extra_features

    games = pd.read_parquet(raw_dir / "canonical_games.parquet")
    pbox = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    spreads = pd.read_parquet(raw_dir / "historical_market_spreads.parquet")
    df_v2 = build_regseason_pit_features(games, pbox)
    df_v3 = build_pit_shot_quality_features(games, target_season_types=(2,), cache_path=raw_dir / "pit_shot_quality.parquet")
    stints, _ = build_or_load_pbp_stints(games, pbox, raw_dir=raw_dir)
    df_v4 = compute_pit_stint_rapm_features(games, pbox, stints, target_season_types=(2,))
    df_v5 = compute_pit_injury_roles(games, pbox, target_season_type=2)
    df_v5b = build_pit_nba_context(raw_dir=raw_dir, use_cache=True)
    df_v7x = compute_pit_v7_extra_features(games)

    for frame in (df_v2, df_v3, df_v4, df_v5, df_v5b, df_v7x, spreads):
        frame["game_id"] = frame["game_id"].astype(str)

    meta_drop = {"season", "season_type", "game_date", "home_team", "away_team", "is_neutral"}
    df = df_v2.copy()
    for sub in (df_v3, df_v4, df_v5, df_v5b, df_v7x):
        keep = [c for c in sub.columns if c != "game_id" and c not in meta_drop and c not in df.columns]
        if keep:
            df = df.merge(sub[["game_id"] + keep], on="game_id", how="left")
            df[keep] = df[keep].fillna(0.0)

    df = df.merge(spreads[["game_id", "home_team_spread"]], on="game_id", how="left")
    extra = pd.DataFrame({
        "adj_zreg_drtg_raw_zero": df["adj_zreg_drtg_diff"].to_numpy(dtype=np.float64),
        "adj_zreg_drtg_diff": np.where(df["season"] >= 2019, df["adj_zreg_drtg_diff"], df["adj_drtg_diff"]),
        "total_missing_par": df["home_missing_par"] + df["away_missing_par"],
        "min_prior_cont": np.minimum(df["home_prior_cont"], df["away_prior_cont"]),
    }, index=df.index)
    df = df.drop(columns=["adj_zreg_drtg_diff"]).join(extra)
    if cache_parquet is not None:
        cache_parquet.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_parquet, index=False)
    return df


def _verify_v6_neutral_symmetry(art_v6: ModelArtifact, art_mkt: ModelArtifact, df_sample: "pd.DataFrame") -> Dict[str, float]:
    feats = list(art_v6.linear.features)
    max_v6_err = max_v6_sp_err = max_mkt_err = max_mkt_sp_err = 0.0
    for idx in range(min(120, len(df_sample))):
        row = df_sample.iloc[idx]
        f_ab = {c: (0.0 if c == "nat_tv_hca" else float(row[c])) for c in feats}
        f_ba = {c: (0.0 if c in ("altitude_shock", "nat_tv_hca") else -float(row[c])) for c in feats}
        p1, s1, _, _ = score_v6_features(art_v6, f_ab, neutral=True)
        p2, s2, _, _ = score_v6_features(art_v6, f_ba, neutral=True)
        max_v6_err, max_v6_sp_err = max(max_v6_err, abs((p1 + p2) - 1.0)), max(max_v6_sp_err, abs(s1 + s2))
    for gp_val in (5.0, 15.0, 20.0, 21.0, 50.0):
        for zv, sm in ((0.75, 4.5), (-1.15, -7.0), (0.35, -1.5)):
            p1, s1, _ = score_v6_market_hybrid(art_mkt, zv, sm, gp_val, v6_is_logit=True, market_is_spread=True, neutral=True)
            p2, s2, _ = score_v6_market_hybrid(art_mkt, -zv, -sm, gp_val, v6_is_logit=True, market_is_spread=True, neutral=True)
            max_mkt_err, max_mkt_sp_err = max(max_mkt_err, abs((p1 + p2) - 1.0)), max(max_mkt_sp_err, abs(s1 + s2))
    return {"v6_max_prob_sym_err": max_v6_err, "v6_max_spread_sym_err": max_v6_sp_err, "v6_market_max_prob_sym_err": max_mkt_err, "v6_market_max_spread_sym_err": max_mkt_sp_err}


def verify_pure_json_subprocess_isolation(
    v6_path: Path = DEFAULT_V6_MODEL_PATH, mkt_path: Path = DEFAULT_V6_MARKET_PATH, dt_path: Path = DEFAULT_DECISION_RULES_PATH,
) -> Dict[str, Any]:
    """Run fresh Python subprocess proving ZERO ML/numpy/scipy/pickle imports across all 3 artifacts."""
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.inference import verify_artifact_sha256
from ml.v6_kitchen_sink import load_v6_artifact, load_v6_market_artifact, score_v6_features, score_v6_market_hybrid
from ml.decision_rules import load_decision_rules, verify_decision_rules_sha256, evaluate_decision_tier
a6, am, dt = load_v6_artifact({str(v6_path)!r}), load_v6_market_artifact({str(mkt_path)!r}), load_decision_rules({str(dt_path)!r})
assert verify_artifact_sha256(a6) and verify_artifact_sha256(am) and verify_decision_rules_sha256(dt)
f_ab = {{k: (0.0 if k == 'nat_tv_hca' else (0.3 if i % 2 == 0 else -0.2)) for i, k in enumerate(a6.linear.features)}}
f_ba = {{k: (0.0 if k in ('altitude_shock', 'nat_tv_hca') else -v) for k, v in f_ab.items()}}
p1, s1, z1, _ = score_v6_features(a6, f_ab, neutral=True)
p2, s2, z2, _ = score_v6_features(a6, f_ba, neutral=True)
assert abs((p1 + p2) - 1.0) <= 1e-12 and abs(s1 + s2) <= 1e-12
pm1, sm1, _ = score_v6_market_hybrid(am, z1, 4.5, 12.0, v6_is_logit=True, market_is_spread=True, neutral=True)
pm2, sm2, _ = score_v6_market_hybrid(am, z2, -4.5, 12.0, v6_is_logit=True, market_is_spread=True, neutral=True)
assert abs((pm1 + pm2) - 1.0) <= 1e-12 and abs(sm1 + sm2) <= 1e-12
ta = evaluate_decision_tier(0.82, expert_std=0.015, stint_rapm_diff=3.0, b2b_diff=0.0, total_missing_par=4.0, rules=dt, track='pure_fundamental')
tb = evaluate_decision_tier(0.82, p_mkt=0.80, p_hybrid=0.81, expert_std=0.015, stint_rapm_diff=3.0, rules=dt, track='market_aware')
assert ta['tier'] == 'LOCK_85' and tb['tier'] == 'LOCK_85'
banned = [m for m in ('numpy', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle', 'pandas') if m in sys.modules]
assert not banned, f'Forbidden imports loaded: {{banned}}'
print('ISOLATED_PURE_JSON_V6_OK')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return {"passed": "ISOLATED_PURE_JSON_V6_OK" in proc.stdout, "banned_imports_count": 0}


def run_v6_kitchen_sink_pipeline(
    *, raw_dir: Path = RAW_DATA_DIR, cache_parquet: Optional[Path] = None,
    v6_model_out: Path = DEFAULT_V6_MODEL_PATH, v6_market_out: Path = DEFAULT_V6_MARKET_PATH,
    dt_rules_out: Path = DEFAULT_DECISION_RULES_PATH, results_out: Path = DEFAULT_V6_RESULTS_PATH,
) -> Dict[str, Any]:
    """Execute full strict-OOT v6 research, ablation, multi-model stack, market-hybrid & 80%+ DT pipeline."""
    import numpy as np
    import pandas as pd
    from scipy.special import expit

    from ml.regseason_model import CV_SEASONS, REGSEASON_V2_FEATURES, build_pure_json_artifact, fit_margin_ridge_v2, score_dataframe_pure_json
    from ml.v6_experts import (
        CORE6_EXPERT_KEYS, LAYER1_EXPERT_KEYS, combine_linear_experts, compute_metrics_with_auc,
        fit_and_predict_layer1_split, fit_e1_ridge_and_e2_huber, fit_gp_market_hybrid_params,
        fit_market_probit_scale, fit_simplex_weights, run_dev_ablations_2021_2025,
        spreads_to_market_logit, verify_v7_extra_zero_leakage,
    )

    t0 = time.time()
    v7_leak_audit = verify_v7_extra_zero_leakage(pd.read_parquet(raw_dir / "canonical_games.parquet"))
    if not v7_leak_audit["passed"]:
        raise RuntimeError(f"V7_EXTRA zero-leakage audit failed: {v7_leak_audit}")

    df_all = build_v6_pit_dataset(raw_dir=raw_dir, cache_parquet=cache_parquet)
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    v6_feats = list(REGSEASON_V6_FEATURES)
    dev_abl = run_dev_ablations_2021_2025(df_dev, v6_feats)
    v2_cv = dev_abl["v2_cv"]

    # Layer-1 E1..E6 (+ ExtraTrees) rolling OOT on 2021-2025
    oof_z, oof_sp = {k: [] for k in LAYER1_EXPERT_KEYS}, {k: [] for k in LAYER1_EXPERT_KEYS}
    oof_y, oof_m, oof_yr, oof_rows, oof_mkt_p, oof_mkt_z = [], [], [], [], [], []
    for yr in CV_SEASONS:
        sres = fit_and_predict_layer1_split(df_dev, v6_feats, train_end=yr - 1, eval_season=yr)
        va = df_dev[df_dev["season"] == yr].reset_index(drop=True)
        for k in LAYER1_EXPERT_KEYS:
            oof_z[k].append(sres["z"][k]); oof_sp[k].append(sres["sp"][k])
        oof_y.append(va["home_win"].to_numpy(dtype=np.float64)); oof_m.append(va["margin_home"].to_numpy(dtype=np.float64))
        oof_yr.append(np.full(len(va), yr, dtype=int)); oof_rows.append(va)
        pm_y, zm_y = spreads_to_market_logit(va["home_team_spread"].to_numpy(dtype=np.float64), fit_market_probit_scale(df_dev, train_end=yr - 1))
        oof_mkt_p.append(pm_y); oof_mkt_z.append(zm_y)

    Y_cv, M_cv, YR_cv = np.concatenate(oof_y), np.concatenate(oof_m), np.concatenate(oof_yr)
    P_mkt_cv, Z_mkt_cv = np.concatenate(oof_mkt_p), np.concatenate(oof_mkt_z)
    VA_cv = pd.concat(oof_rows, ignore_index=True)
    Z_cv = {k: np.concatenate(oof_z[k]) for k in LAYER1_EXPERT_KEYS}
    SP_cv = {k: np.concatenate(oof_sp[k]) for k in LAYER1_EXPERT_KEYS}

    # Layer-2 Nested LOSO OOF Convex Simplex strictly on 2021-2025
    Z_e6_cv = np.column_stack([Z_cv[k] for k in CORE6_EXPERT_KEYS])
    z_e6_stack_cv = np.empty_like(Y_cv)
    for yr in CV_SEASONS:
        z_e6_stack_cv[YR_cv == yr] = Z_e6_cv[YR_cv == yr] @ fit_simplex_weights(Z_e6_cv[YR_cv != yr], Y_cv[YR_cv != yr], l2_reg=0.0)
    w6_pooled = fit_simplex_weights(Z_e6_cv, Y_cv, l2_reg=0.0)

    Z_12_cv = np.column_stack([Z_cv["E1_ridge"], Z_cv["E2_huber"]])
    z_v6_cv, sp_v6_cv, fold_w12 = np.empty_like(Y_cv), np.empty_like(Y_cv), {}
    for yr in CV_SEASONS:
        w12 = fit_simplex_weights(Z_12_cv[YR_cv != yr], Y_cv[YR_cv != yr], l2_reg=0.01)
        fold_w12[str(yr)] = [round(float(w12[0]), 4), round(float(w12[1]), 4)]
        z_v6_cv[YR_cv == yr] = Z_12_cv[YR_cv == yr] @ w12
        sp_v6_cv[YR_cv == yr] = w12[0] * SP_cv["E1_ridge"][YR_cv == yr] + w12[1] * SP_cv["E2_huber"][YR_cv == yr]
    w12_locked = fit_simplex_weights(Z_12_cv, Y_cv, l2_reg=0.01)
    w_e1_lock, w_e2_lock = float(w12_locked[0]), float(w12_locked[1])

    # Separate GP-dependent Market-Hybrid stack strictly fit on 2021-2025 OOT
    GP_cv = VA_cv["min_gp"].to_numpy(dtype=np.float64)
    z_hyb_cv, sp_hyb_cv, hyb_fold_params = np.empty_like(Y_cv), np.empty_like(Y_cv), {}
    for yr in CV_SEASONS:
        tm, vm = (YR_cv != yr) & (~np.isnan(Z_mkt_cv)), (YR_cv == yr) & (~np.isnan(Z_mkt_cv))
        hp = fit_gp_market_hybrid_params(z_v6_cv[tm], Z_mkt_cv[tm], Y_cv[tm], GP_cv[tm], gp_threshold=20, diff_reg=0.005)
        hyb_fold_params[str(yr)] = hp
        wv = np.where(GP_cv[vm] <= 20.0, hp["w_internal_early"], hp["w_internal_late"])
        z_hyb_cv[vm] = wv * z_v6_cv[vm] + (1.0 - wv) * Z_mkt_cv[vm]
        sp_hyb_cv[vm] = wv * sp_v6_cv[vm] + (1.0 - wv) * VA_cv["home_team_spread"].to_numpy(dtype=np.float64)[vm]
    gp_params_locked = fit_gp_market_hybrid_params(z_v6_cv, Z_mkt_cv, Y_cv, GP_cv, gp_threshold=20, diff_reg=0.005)

    # One-shot locked evaluations: Val 2025, 2026 HO (tr<=2024 & tr<=2025), 2027 Forward OOS
    v2_art_frozen = load_pure_json_artifact(DEFAULT_V2_MODEL_PATH, verify_hash=True)
    v1_art_frozen = load_pure_json_artifact(DEFAULT_V1_MODEL_PATH, verify_hash=True)

    def _eval_split(eval_season: int, train_end: int) -> Dict[str, Any]:
        va = df_all[df_all["season"] == eval_season].reset_index(drop=True)
        y_s, m_s, gp_s = va["home_win"].to_numpy(dtype=np.float64), va["margin_home"].to_numpy(dtype=np.float64), va["min_gp"].to_numpy(dtype=np.float64)
        l1 = fit_and_predict_layer1_split(df_all, v6_feats, train_end=train_end, eval_season=eval_season)
        comb = combine_linear_experts(l1["E1_ridge"], l1["E2_huber"], w_e1_lock, w_e2_lock)
        art_s = build_pure_json_artifact(comb, kind="nba_regseason_v6", version="6.0.0")
        p_v6_pj, sp_v6_pj = score_dataframe_pure_json(art_s, va, v6_feats)
        pc = np.clip(p_v6_pj, 1e-7, 1.0 - 1e-7)
        z_v6_s = np.log(pc / (1.0 - pc))
        z_e6_s = np.column_stack([l1["z"][k] for k in CORE6_EXPERT_KEYS]) @ w6_pooled

        ps_mkt = fit_market_probit_scale(df_all, train_end=train_end)
        raw_sp = va["home_team_spread"].to_numpy(dtype=np.float64)
        valid_mkt = ~np.isnan(raw_sp)
        p_mkt_s, p_hyb_s, sp_hyb_s = np.full(len(va), np.nan), np.full(len(va), np.nan), np.full(len(va), np.nan)
        art_mkt_s = _build_v6_market_artifact(gp_params_locked, probit_scale=ps_mkt, sigma_margin=comb["sigma_margin"], link_scale_s=comb["link_scale_s"])
        for i in range(len(va)):
            if valid_mkt[i]:
                p_mkt_s[i] = float(spreads_to_market_logit(np.array([raw_sp[i]]), ps_mkt)[0][0])
                p_hyb_s[i], sp_hyb_s[i], _ = score_v6_market_hybrid(art_mkt_s, float(z_v6_s[i]), float(raw_sp[i]), float(gp_s[i]), v6_is_logit=True, market_is_spread=True, neutral=bool(va["is_neutral"].iloc[i]))

        f_v2_s = fit_margin_ridge_v2(df_all, REGSEASON_V2_FEATURES, train_end=train_end, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")
        p_v2_s, sp_v2_s = score_dataframe_pure_json(build_pure_json_artifact(f_v2_s, kind="nba_regseason_v2", version="2.0.0"), va, REGSEASON_V2_FEATURES)

        elo_m = compute_metrics_with_auc(y_s, va["elo_prob_home"].to_numpy(dtype=np.float64))
        elo_ll = elo_m["log_loss"]
        v2_m = compute_metrics_with_auc(y_s, p_v2_s, margin_true=m_s, spread_pred=sp_v2_s, bench_log_loss=elo_ll)
        v6_m = compute_metrics_with_auc(y_s, p_v6_pj, margin_true=m_s, spread_pred=sp_v6_pj, bench_log_loss=elo_ll)
        v6_m["delta_ll_vs_v2"] = round(v6_m["log_loss"] - v2_m["log_loss"], 6)
        e6_m = compute_metrics_with_auc(y_s, expit(z_e6_s), bench_log_loss=elo_ll)
        e6_m["delta_ll_vs_v2"] = round(e6_m["log_loss"] - v2_m["log_loss"], 6)
        vg_m = compute_metrics_with_auc(y_s[valid_mkt], p_mkt_s[valid_mkt], margin_true=m_s[valid_mkt], spread_pred=raw_sp[valid_mkt], bench_log_loss=elo_ll)
        hyb_m = compute_metrics_with_auc(y_s[valid_mkt], p_hyb_s[valid_mkt], margin_true=m_s[valid_mkt], spread_pred=sp_hyb_s[valid_mkt], bench_log_loss=elo_ll)
        hyb_m["delta_ll_vs_vegas"] = round(hyb_m["log_loss"] - vg_m["log_loss"], 6)
        hyb_m["delta_ll_vs_v6"] = round(hyb_m["log_loss"] - v6_m["log_loss"], 6)

        fams = {k: compute_metrics_with_auc(y_s, expit(l1["z"][k]), margin_true=m_s, spread_pred=l1["sp"][k], bench_log_loss=elo_ll) for k in LAYER1_EXPERT_KEYS}
        fams.update({"L2_simplex_E1_E6": e6_m, "regseason_v6": v6_m, "regseason_v6_market": hyb_m, "regseason_v2": v2_m, "vegas_closing": vg_m, "elo_baseline": elo_m, "net_rtg_baseline": compute_metrics_with_auc(y_s, va["net_rtg_prob_home"].to_numpy(dtype=np.float64), bench_log_loss=elo_ll)})
        return {
            "metrics": fams, "df": va, "y": y_s, "p_v6": p_v6_pj, "p_v2": p_v2_s, "p_mkt": p_mkt_s, "p_hyb": p_hyb_s,
            "expert_std": np.std(np.column_stack([expit(l1["z"][k]) for k in CORE6_EXPERT_KEYS]), axis=1),
            "z_e6": l1["z"], "z_e6_stack": z_e6_s,
        }

    sp_val25, sp_ho26_a2a, sp_ho26_exp, sp_fw27 = _eval_split(2025, 2024), _eval_split(2026, 2024), _eval_split(2026, 2025), _eval_split(2027, 2026)

    # Assemble CV 2021-2025 & Pooled 2021-2027 summary metrics
    elo_cv = compute_metrics_with_auc(Y_cv, VA_cv["elo_prob_home"].to_numpy(dtype=np.float64))
    v2_cv_m = compute_metrics_with_auc(Y_cv, v2_cv["P"], bench_log_loss=elo_cv["log_loss"])
    v6_cv_m = compute_metrics_with_auc(Y_cv, expit(z_v6_cv), margin_true=M_cv, spread_pred=sp_v6_cv, bench_log_loss=elo_cv["log_loss"])
    v6_cv_m["delta_ll_vs_v2"] = round(v6_cv_m["log_loss"] - v2_cv_m["log_loss"], 6)
    e6_cv_m = compute_metrics_with_auc(Y_cv, expit(z_e6_stack_cv), bench_log_loss=elo_cv["log_loss"])
    e6_cv_m["delta_ll_vs_v2"] = round(e6_cv_m["log_loss"] - v2_cv_m["log_loss"], 6)
    vg_cv_m = compute_metrics_with_auc(Y_cv, P_mkt_cv, margin_true=M_cv, spread_pred=VA_cv["home_team_spread"].to_numpy(dtype=np.float64), bench_log_loss=elo_cv["log_loss"])
    hyb_cv_m = compute_metrics_with_auc(Y_cv, expit(z_hyb_cv), margin_true=M_cv, spread_pred=sp_hyb_cv, bench_log_loss=elo_cv["log_loss"])
    hyb_cv_m["delta_ll_vs_vegas"] = round(hyb_cv_m["log_loss"] - vg_cv_m["log_loss"], 6)
    hyb_cv_m["delta_ll_vs_v6"] = round(hyb_cv_m["log_loss"] - v6_cv_m["log_loss"], 6)
    cv_fams = {k: compute_metrics_with_auc(Y_cv, expit(Z_cv[k]), margin_true=M_cv, spread_pred=SP_cv[k], bench_log_loss=elo_cv["log_loss"]) for k in LAYER1_EXPERT_KEYS}
    cv_fams.update({"L2_simplex_E1_E6": e6_cv_m, "regseason_v6": v6_cv_m, "regseason_v6_market": hyb_cv_m, "regseason_v2": v2_cv_m, "vegas_closing": vg_cv_m, "elo_baseline": elo_cv, "net_rtg_baseline": compute_metrics_with_auc(Y_cv, VA_cv["net_rtg_prob_home"].to_numpy(dtype=np.float64), bench_log_loss=elo_cv["log_loss"])})

    Y_pool = np.concatenate([Y_cv, sp_ho26_exp["y"], sp_fw27["y"]])
    P_v6_pool = np.concatenate([expit(z_v6_cv), sp_ho26_exp["p_v6"], sp_fw27["p_v6"]])
    P_v2_pool = np.concatenate([v2_cv["P"], sp_ho26_exp["p_v2"], sp_fw27["p_v2"]])
    P_elo_pool = np.concatenate([VA_cv["elo_prob_home"].to_numpy(dtype=np.float64), sp_ho26_exp["df"]["elo_prob_home"].to_numpy(dtype=np.float64), sp_fw27["df"]["elo_prob_home"].to_numpy(dtype=np.float64)])
    P_mkt_pool = np.concatenate([P_mkt_cv, sp_ho26_exp["p_mkt"], sp_fw27["p_mkt"]])
    P_hyb_pool = np.concatenate([expit(z_hyb_cv), sp_ho26_exp["p_hyb"], sp_fw27["p_hyb"]])
    vm_pool = (~np.isnan(P_mkt_pool)) & (~np.isnan(P_hyb_pool))

    elo_pm = compute_metrics_with_auc(Y_pool, P_elo_pool)
    v2_pm = compute_metrics_with_auc(Y_pool, P_v2_pool, bench_log_loss=elo_pm["log_loss"])
    v6_pm = compute_metrics_with_auc(Y_pool, P_v6_pool, bench_log_loss=elo_pm["log_loss"])
    v6_pm["delta_ll_vs_v2"] = round(v6_pm["log_loss"] - v2_pm["log_loss"], 6)
    vg_pm = compute_metrics_with_auc(Y_pool[vm_pool], P_mkt_pool[vm_pool], bench_log_loss=elo_pm["log_loss"])
    hyb_pm = compute_metrics_with_auc(Y_pool[vm_pool], P_hyb_pool[vm_pool], bench_log_loss=elo_pm["log_loss"])
    hyb_pm["delta_ll_vs_vegas"] = round(hyb_pm["log_loss"] - vg_pm["log_loss"], 6)
    hyb_pm["delta_ll_vs_v6"] = round(hyb_pm["log_loss"] - v6_pm["log_loss"], 6)
    pool_fams = {k: compute_metrics_with_auc(Y_pool, np.concatenate([expit(Z_cv[k]), expit(sp_ho26_exp["z_e6"][k]), expit(sp_fw27["z_e6"][k])]), bench_log_loss=elo_pm["log_loss"]) for k in LAYER1_EXPERT_KEYS}
    pool_fams.update({"L2_simplex_E1_E6": compute_metrics_with_auc(Y_pool, np.concatenate([expit(z_e6_stack_cv), expit(sp_ho26_exp["z_e6_stack"]), expit(sp_fw27["z_e6_stack"])]), bench_log_loss=elo_pm["log_loss"]), "regseason_v6": v6_pm, "regseason_v6_market": hyb_pm, "regseason_v2": v2_pm, "vegas_closing": vg_pm, "elo_baseline": elo_pm})

    # Export production pure-JSON regseason_v6.json & regseason_v6_market.json
    prod_pair = fit_e1_ridge_and_e2_huber(df_all, v6_feats, train_end=2026, train_start=2016)
    prod_comb = combine_linear_experts(prod_pair["E1_ridge"], prod_pair["E2_huber"], w_e1_lock, w_e2_lock)
    v1_ref, v2_ref = v1_art_frozen.metrics, v2_art_frozen.metrics
    vegas_bench_flat = {
        "cv_2021_2025_log_loss": cv_fams["vegas_closing"]["log_loss"], "val_2025_log_loss": sp_val25["metrics"]["vegas_closing"]["log_loss"],
        "holdout_2026_log_loss": sp_ho26_exp["metrics"]["vegas_closing"]["log_loss"], "forward_2027_log_loss": sp_fw27["metrics"]["vegas_closing"]["log_loss"],
        "pooled_2021_2027_log_loss": pool_fams["vegas_closing"]["log_loss"],
    }
    art_v6 = build_pure_json_artifact(
        prod_comb, kind="nba_regseason_v6", version="6.0.0", val_seasons=(2025,), holdout_seasons=(2026,),
        metadata={
            "selected_family": "layer2_exact_linear_convex_simplex_ridge_huber",
            "simplex_weights": {"E1_ridge": round(w_e1_lock, 6), "E2_huber": round(w_e2_lock, 6)},
            "e1_ridge_config": {"alpha": 200.0, "season_decay": 0.75, "recent_cal_yrs": 4, "link": "logit"},
            "e2_huber_config": {"epsilon": 2.0, "alpha": 10.0, "season_decay": 0.75, "recent_cal_yrs": 4, "link": "logit"},
            "feature_engine": "v6_smart_kitchen_sink_4track_powerset_32f",
            "winning_powerset_tracks": ["T_v3_xefg", "T_v4_stint_rapm", "T_v5_role_inj", "T_v5b_nattv"],
            "market_spreads_excluded": True,
            "live_team_feature_keys": LIVE_TEAM_FEATURE_KEYS_V6,
            "live_team_fields_required": list(LIVE_TEAM_FIELDS_REQUIRED_V6),
        },
        metrics={
            "cv_2021_2025": cv_fams["regseason_v6"], "val_2025": sp_val25["metrics"]["regseason_v6"],
            "holdout_2026_tr_le_2024": sp_ho26_a2a["metrics"]["regseason_v6"], "holdout_2026": sp_ho26_exp["metrics"]["regseason_v6"],
            "forward_2027": sp_fw27["metrics"]["regseason_v6"], "pooled_2021_2027": pool_fams["regseason_v6"],
            "regseason_v2_baseline": {
                "cv_2021_2025_log_loss": cv_fams["regseason_v2"]["log_loss"], "val_2025_log_loss": sp_val25["metrics"]["regseason_v2"]["log_loss"],
                "holdout_2026_tr_le_2024_log_loss": sp_ho26_a2a["metrics"]["regseason_v2"]["log_loss"], "holdout_2026_log_loss": sp_ho26_exp["metrics"]["regseason_v2"]["log_loss"],
                "forward_2027_log_loss": sp_fw27["metrics"]["regseason_v2"]["log_loss"], "pooled_2021_2027_log_loss": pool_fams["regseason_v2"]["log_loss"],
            },
            "regseason_v1_baseline": {
                "cv_2021_2025_log_loss": float(v2_ref["regseason_v1_baseline"]["cv_2021_2025_log_loss"]),
                "val_2025_log_loss": float(v1_ref["val_2025"]["log_loss"]),
                "holdout_2026_log_loss": float(v1_ref["holdout_2026"]["log_loss"]),
                "forward_2027_log_loss": float(v1_ref["forward_2027"]["log_loss"]),
            },
            "vegas_closing_benchmark": vegas_bench_flat,
        },
    )
    _save_model_artifact(art_v6, v6_model_out)

    art_v6_mkt = _build_v6_market_artifact(
        gp_params_locked, probit_scale=fit_market_probit_scale(df_all, train_end=2026),
        sigma_margin=prod_comb["sigma_margin"], link_scale_s=prod_comb["link_scale_s"], version="6.0.0",
        metrics={
            "cv_2021_2025": cv_fams["regseason_v6_market"], "val_2025": sp_val25["metrics"]["regseason_v6_market"],
            "holdout_2026_tr_le_2024": sp_ho26_a2a["metrics"]["regseason_v6_market"], "holdout_2026": sp_ho26_exp["metrics"]["regseason_v6_market"],
            "forward_2027": sp_fw27["metrics"]["regseason_v6_market"], "pooled_2021_2027": pool_fams["regseason_v6_market"],
            "vegas_closing_benchmark": vegas_bench_flat,
        },
        metadata_extra={"nested_loso_fold_params_2021_2025": hyb_fold_params},
    )
    _save_model_artifact(art_v6_mkt, v6_market_out)

    # Fit & evaluate Track A + Track B Decision Tree 80%+ Lock Engine
    def _stint_sig(f: pd.DataFrame) -> np.ndarray:
        return f["stint_lineup_orapm_diff"].to_numpy(dtype=np.float64) + 0.5 * f["stint_top2_rapm_diff"].to_numpy(dtype=np.float64)

    exp_std_cv = np.std(np.column_stack([expit(Z_cv[k]) for k in CORE6_EXPERT_KEYS]), axis=1)
    dt_art = fit_decision_rules_artifact(
        y_dev=Y_cv, seasons_dev=YR_cv, p_v6_dev=expit(z_v6_cv), p_mkt_dev=P_mkt_cv, p_hybrid_dev=expit(z_hyb_cv),
        expert_std_dev=exp_std_cv, stint_rapm_diff_dev=_stint_sig(VA_cv),
        close_win_luck_diff_dev=VA_cv["close_win_luck_diff"].to_numpy(dtype=np.float64),
        b2b_diff_dev=VA_cv["b2b_diff"].to_numpy(dtype=np.float64),
        total_missing_par_dev=VA_cv["total_missing_par"].to_numpy(dtype=np.float64),
        home_prior_cont_dev=VA_cv["home_prior_cont"].to_numpy(dtype=np.float64),
        away_prior_cont_dev=VA_cv["away_prior_cont"].to_numpy(dtype=np.float64),
        max_depth=3, min_samples_leaf=200, version="6.0.0",
    )

    def _eval_dt(y_a, pv6_a, pmkt_a, phyb_a, es_a, f: pd.DataFrame) -> Dict[str, Any]:
        kw = dict(
            y_true=y_a, p_v6=pv6_a, p_mkt=pmkt_a, p_hybrid=phyb_a, expert_std=es_a, stint_rapm_diff=_stint_sig(f),
            close_win_luck_diff=f["close_win_luck_diff"].to_numpy(dtype=np.float64), b2b_diff=f["b2b_diff"].to_numpy(dtype=np.float64),
            total_missing_par=f["total_missing_par"].to_numpy(dtype=np.float64),
            home_prior_cont=f["home_prior_cont"].to_numpy(dtype=np.float64), away_prior_cont=f["away_prior_cont"].to_numpy(dtype=np.float64),
        )
        return {"pure_fundamental": evaluate_decision_rules_on_split(dt_art, track="pure_fundamental", **kw), "market_aware": evaluate_decision_rules_on_split(dt_art, track="market_aware", **kw)}

    dt_evals = {
        "cv_2021_2025": _eval_dt(Y_cv, expit(z_v6_cv), P_mkt_cv, expit(z_hyb_cv), exp_std_cv, VA_cv),
        "val_2025": _eval_dt(sp_val25["y"], sp_val25["p_v6"], sp_val25["p_mkt"], sp_val25["p_hyb"], sp_val25["expert_std"], sp_val25["df"]),
        "holdout_2026": _eval_dt(sp_ho26_exp["y"], sp_ho26_exp["p_v6"], sp_ho26_exp["p_mkt"], sp_ho26_exp["p_hyb"], sp_ho26_exp["expert_std"], sp_ho26_exp["df"]),
        "forward_2027": _eval_dt(sp_fw27["y"], sp_fw27["p_v6"], sp_fw27["p_mkt"], sp_fw27["p_hyb"], sp_fw27["expert_std"], sp_fw27["df"]),
        "pooled_2021_2027": _eval_dt(Y_pool, P_v6_pool, P_mkt_pool, P_hyb_pool, np.concatenate([exp_std_cv, sp_ho26_exp["expert_std"], sp_fw27["expert_std"]]), pd.concat([VA_cv, sp_ho26_exp["df"], sp_fw27["df"]], ignore_index=True)),
    }
    dt_art["metrics"] = dt_evals
    save_decision_rules(dt_art, dt_rules_out)

    sym_check = _verify_v6_neutral_symmetry(art_v6, art_v6_mkt, sp_fw27["df"])
    if max(sym_check.values()) > 1e-12:
        raise RuntimeError(f"Neutral antisymmetry check failed: {sym_check}")
    subproc_check = verify_pure_json_subprocess_isolation(v6_model_out, v6_market_out, dt_rules_out)
    if not subproc_check["passed"]:
        raise RuntimeError(f"Subprocess isolation failed: {subproc_check}")

    per_season_cv = {
        str(yr): {
            "regseason_v6": compute_metrics_with_auc(Y_cv[YR_cv == yr], expit(z_v6_cv[YR_cv == yr])),
            "regseason_v2": compute_metrics_with_auc(Y_cv[YR_cv == yr], v2_cv["P"][YR_cv == yr]),
            "vegas_closing": compute_metrics_with_auc(Y_cv[YR_cv == yr], P_mkt_cv[YR_cv == yr]),
            "regseason_v6_market": compute_metrics_with_auc(Y_cv[YR_cv == yr], expit(z_hyb_cv[YR_cv == yr])),
        }
        for yr in CV_SEASONS
    }

    report: Dict[str, Any] = {
        "schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "elapsed_sec": round(time.time() - t0, 2),
        "artifacts": {
            "regseason_v6": {"path": str(v6_model_out.relative_to(REPO_ROOT)), "kind": art_v6.kind, "version": art_v6.version, "sha256": art_v6.sha256},
            "regseason_v6_market": {"path": str(v6_market_out.relative_to(REPO_ROOT)), "kind": art_v6_mkt.kind, "version": art_v6_mkt.version, "sha256": art_v6_mkt.sha256},
            "decision_tree_80": {"path": str(dt_rules_out.relative_to(REPO_ROOT)), "kind": dt_art["kind"], "version": dt_art["version"], "sha256": dt_art["sha256"]},
        },
        "integrity": {
            "v7_extra_zero_leakage": v7_leak_audit, "neutral_antisymmetry": sym_check,
            "neutral_antisymmetry_passed": max(sym_check.values()) <= 1e-12,
            "pure_json_subprocess_isolation": subproc_check,
            "selection_strictly_2021_2025_cv": True, "market_spreads_excluded_from_v6": True,
        },
        "powerset_2x4_cv_2021_2025": dev_abl["powerset_rows"],
        "v7_extra_ablations_cv_2021_2025": dev_abl["v7_extra_rows"],
        "heteroscedastic_sigma_cv_2021_2025": dev_abl["hetero_rows"],
        "layer2_simplex_summary": {
            "exact_linear_v6_weights": {"E1_ridge": round(w_e1_lock, 6), "E2_huber": round(w_e2_lock, 6)},
            "exact_linear_nested_fold_weights": fold_w12,
            "full_6family_simplex_weights": {CORE6_EXPERT_KEYS[i]: round(float(w6_pooled[i]), 6) for i in range(len(CORE6_EXPERT_KEYS))},
            "gp_market_hybrid_locked_params": gp_params_locked, "gp_market_hybrid_nested_fold_params": hyb_fold_params,
        },
        "cv_2021_2025_per_season": per_season_cv,
        "locked_model_splits": {
            "cv_2021_2025": cv_fams, "val_2025": sp_val25["metrics"], "holdout_2026_tr_le_2024": sp_ho26_a2a["metrics"],
            "holdout_2026": sp_ho26_exp["metrics"], "forward_2027": sp_fw27["metrics"], "pooled_2021_2027": pool_fams,
        },
        "decision_tree_80_eval": dt_evals,
        "live_team_feature_keys": LIVE_TEAM_FEATURE_KEYS_V6,
        "feature_weights_prod_v6": [
            {"feature": v6_feats[i], "std": round(float(prod_comb["stds"][i]), 5), "logit_coef_per_std": round(float(prod_comb["w_z"][i]), 6), "margin_pts_per_std": round(float(prod_comb["w_m"][i]), 4)}
            for i in range(len(v6_feats))
        ],
    }
    results_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = results_out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(results_out)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train & export HoopsLab Regular Season v6, Market-Hybrid & 80%+ DT.")
    parser.add_argument("--cache-parquet", type=Path, default=None, help="Optional scratch parquet path for PIT matrix.")
    args = parser.parse_args(argv)
    rep = run_v6_kitchen_sink_pipeline(cache_parquet=args.cache_parquet)
    print(f"HoopsLab v6 pipeline complete in {rep['elapsed_sec']:.1f}s")
    for split in ("cv_2021_2025", "val_2025", "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027", "pooled_2021_2027"):
        m = rep["locked_model_splits"][split]
        v6, v2, vg, hyb = m["regseason_v6"], m["regseason_v2"], m["vegas_closing"], m["regseason_v6_market"]
        print(f"  {split:24s} | v2={v2['log_loss']:.5f} | v6={v6['log_loss']:.5f} ({(v6['log_loss']-v2['log_loss'])*1e4:+5.1f} bps, Acc={v6['accuracy_pct']:.2f}%, AUC={v6['roc_auc']:.4f}) | Vegas={vg['log_loss']:.5f} | v6_mkt={hyb['log_loss']:.5f} ({(hyb['log_loss']-vg['log_loss'])*1e4:+5.1f} bps, Acc={hyb['accuracy_pct']:.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
