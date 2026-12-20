#!/usr/bin/env python3
"""HoopsLab NBA Regular Season v7 Frontier Synthesis, Heteroscedastic Sigma, Market-Hybrid & DT v2.

Pure-stdlib runtime helpers at top level (ZERO numpy/pandas/scipy/sklearn/lightgbm/xgboost/pickle
imports when loading or scoring `regseason_v7.json`, `regseason_v7_market.json`, `sigma_linear`,
or `decision_tree_80.json` v2).

Strict walk-forward temporal discipline with ZERO leakage:
  1. Feature synthesis (`v6` pruned of 3 double-stacked/unstable terms + `v7b` CTG Non-GT Offense &
     Career-FT% Skill + `v7a` DARKO/240-min Replacement Savings, Bench Repl O & Lineup Upgrade),
     2^3 power-set ablation, `sigma_i` scaling check, GP Market-Hybrid stack, and Decision-Tree v2
     rules are ALL selected/fitted strictly on 2021-2025 OOT CV (ZERO 2026/2027 peeking!).
  2. One-shot locked evaluation on Val 2025 (1,231), Holdout 2026 (tr<=2024 & tr<=2025, 1,231),
     Forward 2027 Unseen OOS (411), and Pooled 2021-2027 (7,644).
  3. Pure-JSON SHA-256 verified exports (`ModelArtifact` compatible without touching `api/`):
     - `data/models/regseason_v7.json` (`version="7.0.0"`, `metadata["model_family"]="nba_regseason_v7"`, `sigma_linear`)
     - `data/models/regseason_v7_market.json` (`version="7.0.0"`, `metadata["model_family"]="nba_regseason_v7_market"`, `sigma_linear`)
     - `data/models/decision_tree_80.json` (upgraded `v2`, 100% backward-compatible with v6)
     - `hillclimb/v7_stack_results.json` & `data/logs/backtest_2025_2027_game_matrix.json`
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
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import CalibrationBlock, LinearBlock, ModelArtifact
from ml.decision_rules import (
    DEFAULT_DECISION_RULES_PATH,
    evaluate_decision_tier_v7,
    load_decision_rules,
    save_decision_rules,
)
from ml.hetero_sigma import (
    PHYS_REL7_FEATURES,
    build_even_volatility_features,
    eval_hetero_sigma,
    verify_hetero_sigma_sha256,
)
from ml.inference import (
    apply_link,
    compute_artifact_sha256,
    load_pure_json_artifact,
    score_pure_json_artifact,
)
from ml.v6_kitchen_sink import LIVE_TEAM_FEATURE_KEYS_V6, REGSEASON_V6_FEATURES

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_V7_MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v7.json"
DEFAULT_V7_MARKET_PATH = REPO_ROOT / "data" / "models" / "regseason_v7_market.json"
DEFAULT_V7_RESULTS_PATH = REPO_ROOT / "hillclimb" / "v7_stack_results.json"
DEFAULT_BACKTEST_MATRIX_PATH = REPO_ROOT / "data" / "logs" / "backtest_2025_2027_game_matrix.json"

# Pruned on strictly <=2025 CV LOO: double-stacked B2B, sign-unstable rust & flat-(-4.0) lineup upgrade
V7_PRUNED_FEATURES: Tuple[str, ...] = ("b2b_diff", "return_rust_diff", "lineup_upgrade_diff")

# Locked strictly on 2021-2025 CV (33 features: v6 pruned + v7b non-GT/FT% + v7a DARKO 240-min)
REGSEASON_V7_FEATURES: Tuple[str, ...] = tuple(
    [
        ("non_gt_adj_ortg_diff" if f == "adj_ortg_diff" else f)
        for f in REGSEASON_V6_FEATURES
        if f not in V7_PRUNED_FEATURES
    ]
    + [
        "roster_true_ft_skill_diff",
        "repl_savings_shrunk_damped_diff",
        "team_repl_o_diff",
        "darko_lineup_upgrade_diff",
    ]
)
V7_MARKET_FEATURES: Tuple[str, ...] = (
    "v7_logit_early", "market_logit_early", "v7_logit_late", "market_logit_late",
)

LIVE_TEAM_FEATURE_KEYS_V7: Dict[str, Any] = {
    "v2_base_and_par": {
        **LIVE_TEAM_FEATURE_KEYS_V6["v2_base_and_par"],
        "produces_matchup_features": [
            f for f in LIVE_TEAM_FEATURE_KEYS_V6["v2_base_and_par"]["produces_matchup_features"]
            if f not in ("adj_ortg_diff", "b2b_diff", "lineup_upgrade_diff")
        ],
    },
    "v3_shot_quality": LIVE_TEAM_FEATURE_KEYS_V6["v3_shot_quality"],
    "v4_stint_rapm": LIVE_TEAM_FEATURE_KEYS_V6["v4_stint_rapm"],
    "v5_injury_roles": {
        **LIVE_TEAM_FEATURE_KEYS_V6["v5_injury_roles"],
        "produces_matchup_features": [
            f for f in LIVE_TEAM_FEATURE_KEYS_V6["v5_injury_roles"]["produces_matchup_features"]
            if f != "return_rust_diff"
        ],
    },
    "v5b_schedule_context": LIVE_TEAM_FEATURE_KEYS_V6["v5b_schedule_context"],
    "v7b_non_gt_four_factors": {
        "exporter": "ml.four_factors_skill_pit.export_latest_team_four_factors_v7",
        "team_keys": ["non_gt_adj_ortg", "roster_true_ft_skill", "ff_asym_skill_mov"],
        "league_baseline_keys": ["lg_ortg", "lg_ft_shoot"],
        "produces_matchup_features": ["non_gt_adj_ortg_diff", "roster_true_ft_skill_diff"],
    },
    "v7a_darko_240": {
        "exporter": "ml.darko_rapm_pit.export_latest_team_darko_240",
        "team_keys": ["repl_savings_shrunk_damped", "team_repl_o", "darko_lineup_upgrade", "darko_240_net", "team_repl_bpm"],
        "league_baseline_keys": [],
        "produces_matchup_features": [
            "repl_savings_shrunk_damped_diff", "team_repl_o_diff", "darko_lineup_upgrade_diff",
        ],
    },
}
LIVE_TEAM_FIELDS_REQUIRED_V7: Tuple[str, ...] = tuple(
    dict.fromkeys(k for spec in LIVE_TEAM_FEATURE_KEYS_V7.values() for k in spec.get("team_keys", []))
)
_SQRT_2 = math.sqrt(2.0)


def _scalar_logit(p: float) -> float:
    pc = max(1e-6, min(1.0 - 1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


def _scalar_spread_to_market_logit(spread_home: float, probit_scale: float) -> float:
    return _scalar_logit(0.5 * (1.0 + math.erf(float(spread_home) / (float(probit_scale) * _SQRT_2))))


def load_v7_artifact(path: Union[str, Path] = DEFAULT_V7_MODEL_PATH) -> ModelArtifact:
    """Load & SHA-256 verify pure-JSON regseason_v7.json and its embedded sigma_linear spec."""
    art = load_pure_json_artifact(path, verify_hash=True)
    sig = art.metadata.get("sigma_linear") if isinstance(art.metadata, Mapping) else None
    if isinstance(sig, Mapping) and not verify_hetero_sigma_sha256(sig):
        raise ValueError(f"Embedded sigma_linear SHA-256 mismatch in {path}")
    return art


def load_v7_market_artifact(path: Union[str, Path] = DEFAULT_V7_MARKET_PATH) -> ModelArtifact:
    """Load & SHA-256 verify pure-JSON regseason_v7_market.json and its embedded sigma_linear spec."""
    art = load_pure_json_artifact(path, verify_hash=True)
    sig = art.metadata.get("sigma_linear") if isinstance(art.metadata, Mapping) else None
    if isinstance(sig, Mapping) and not verify_hetero_sigma_sha256(sig):
        raise ValueError(f"Embedded sigma_linear SHA-256 mismatch in {path}")
    return art


def score_v7_features(
    artifact: ModelArtifact,
    features: Mapping[str, float],
    *,
    even_features: Optional[Mapping[str, float]] = None,
    neutral: bool = False,
    sigma_gamma: float = 0.0,
) -> Tuple[float, float, float, float, Dict[str, float]]:
    """Score pure-JSON regseason_v7.json -> (win_prob_home, fair_spread_home, sigma_i, z_logit, contribs)."""
    fdict = dict(features)
    if neutral:
        fdict["nat_tv_hca"] = 0.0
    z, sp, sigma_const, _, contribs = score_pure_json_artifact(artifact, fdict, neutral=neutral)
    sig_spec = artifact.metadata.get("sigma_linear") if isinstance(artifact.metadata, Mapping) else None
    if isinstance(sig_spec, Mapping) and even_features is not None:
        sigma_i = eval_hetero_sigma(sig_spec, even_features, neutral=neutral)
        if abs(float(sigma_gamma)) > 1e-12:
            s_base = float(sig_spec.get("sigma_base", sigma_const))
            z = z * ((s_base / max(1e-6, sigma_i)) ** float(sigma_gamma))
    else:
        sigma_i = sigma_const
    return apply_link(z, artifact.link), sp, sigma_i, z, contribs


def build_v7_market_feature_dict(
    v7_logit: float, market_logit: float, min_gp: float, *, gp_threshold: float = 20.0
) -> Dict[str, float]:
    """Assemble the 4 strictly odd GP-gated features for regseason_v7_market.json (pure stdlib)."""
    is_early = 1.0 if float(min_gp) <= float(gp_threshold) else 0.0
    is_late = 1.0 - is_early
    return {
        "v7_logit_early": is_early * float(v7_logit),
        "market_logit_early": is_early * float(market_logit),
        "v7_logit_late": is_late * float(v7_logit),
        "market_logit_late": is_late * float(market_logit),
    }


def score_v7_market_hybrid(
    artifact: ModelArtifact,
    v7_val: float,
    market_val: float,
    min_gp: float,
    *,
    even_features: Optional[Mapping[str, float]] = None,
    v7_is_logit: bool = False,
    market_is_spread: bool = True,
    neutral: bool = False,
) -> Tuple[float, float, float, float]:
    """Score pure-JSON regseason_v7_market.json -> (win_prob_home, fair_spread_home, sigma_i, z_hybrid)."""
    spec = artifact.metadata.get("gp_stack_spec", {}) if isinstance(artifact.metadata, Mapping) else {}
    gp_thresh = float(spec.get("gp_threshold", 20.0))
    probit_scale = float(spec.get("market_spread_probit_scale", 13.0))
    z_v7 = float(v7_val) if v7_is_logit else _scalar_logit(float(v7_val))
    z_mkt = _scalar_spread_to_market_logit(float(market_val), probit_scale) if market_is_spread else _scalar_logit(float(market_val))
    fdict = build_v7_market_feature_dict(z_v7, z_mkt, min_gp, gp_threshold=gp_thresh)
    z, sp, sigma_const, _, _ = score_pure_json_artifact(artifact, fdict, neutral=neutral)
    sig_spec = artifact.metadata.get("sigma_linear") if isinstance(artifact.metadata, Mapping) else None
    sigma_i = (
        eval_hetero_sigma(sig_spec, even_features, neutral=neutral)
        if (isinstance(sig_spec, Mapping) and even_features is not None)
        else sigma_const
    )
    return apply_link(z, artifact.link), sp, sigma_i, z


def _save_model_artifact(artifact: ModelArtifact, dest: Path) -> Path:
    stamped = artifact.model_copy(update={"sha256": compute_artifact_sha256(artifact)})
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stamped.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def _build_v7_market_artifact(
    gp_params: Mapping[str, float],
    *,
    probit_scale: float,
    sigma_margin: float,
    link_scale_s: float,
    sigma_linear: Mapping[str, Any],
    version: str = "7.0.0",
    metrics: Optional[Dict[str, Dict[str, float]]] = None,
    metadata_extra: Optional[Dict[str, Any]] = None,
) -> ModelArtifact:
    we, wl = float(gp_params["w_internal_early"]), float(gp_params["w_internal_late"])
    feats = list(V7_MARKET_FEATURES)
    coefs_z = [round(we, 6), round(1.0 - we, 6), round(wl, 6), round(1.0 - wl, 6)]
    coefs_m = [round(c * float(link_scale_s), 6) for c in coefs_z]
    meta: Dict[str, Any] = {
        "model_family": "nba_regseason_v7_market",
        "selected_family": "gp_dependent_convex_logit_simplex_v7",
        "gp_stack_spec": {
            "type": "gp_step_convex_logit_simplex",
            "gp_threshold": int(gp_params["gp_threshold"]),
            "w_internal_early": round(we, 6), "w_market_early": round(1.0 - we, 6),
            "w_internal_late": round(wl, 6), "w_market_late": round(1.0 - wl, 6),
            "market_spread_probit_scale": round(float(probit_scale), 6),
            "link_scale_s": round(float(link_scale_s), 6),
        },
        "base_fundamental_artifact": "data/models/regseason_v7.json",
        "sigma_linear": dict(sigma_linear),
        **(metadata_extra or {}),
    }
    art = ModelArtifact(
        kind="nba_regseason_v6_market",
        version=version,
        trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=[2021, 2022, 2023, 2024, 2025],
        val_seasons=[2025],
        holdout_seasons=[2026],
        link="logit",
        sigma_margin=round(float(sigma_margin), 4),
        linear=LinearBlock(features=feats, coef=coefs_z, mean=[0.0] * 4, std=[1.0] * 4, intercept=0.0),
        margin_linear=LinearBlock(features=feats, coef=coefs_m, mean=[0.0] * 4, std=[1.0] * 4, intercept=0.0),
        calibration={"home": CalibrationBlock(temp=1.0, intercept=0.0), "neutral": CalibrationBlock(temp=1.0, intercept=0.0)},
        metrics=dict(metrics or {}),
        metadata=meta,
        sha256=None,
    )
    art.sha256 = compute_artifact_sha256(art)
    return ModelArtifact.model_validate(art.model_dump())


# ---------------------------------------------------------------------------
# Strictly PIT Dataset, CV Power-Set Ablation & One-Shot Locked Pipeline
# ---------------------------------------------------------------------------


def build_v7_pit_dataset(*, raw_dir: Path = RAW_DATA_DIR, cache_parquet: Optional[Path] = None) -> "pd.DataFrame":
    """Load or assemble the unified strictly-PIT v6 + v7a (DARKO 240m) + v7b (Non-GT/FF) frame."""
    import pandas as pd

    if cache_parquet is not None and cache_parquet.is_file():
        return pd.read_parquet(cache_parquet)

    from ml.darko_rapm_pit import build_or_load_pit_darko_240
    from ml.four_factors_skill_pit import build_pit_four_factors_v7_features
    from ml.v6_kitchen_sink import build_v6_pit_dataset

    df_v6 = build_v6_pit_dataset(raw_dir=raw_dir)
    df_a = build_or_load_pit_darko_240(raw_dir=raw_dir)
    df_b = build_pit_four_factors_v7_features(raw_dir=raw_dir)
    for frame in (df_v6, df_a, df_b):
        frame["game_id"] = frame["game_id"].astype(str)
    meta_drop = {"season", "season_type", "game_date", "home_team", "away_team", "is_neutral"}
    df = df_v6.copy()
    for sub in (df_a, df_b):
        keep = [c for c in sub.columns if c != "game_id" and c not in meta_drop and c not in df.columns]
        if keep:
            df = df.merge(sub[["game_id"] + keep], on="game_id", how="left")
            df[keep] = df[keep].fillna(0.0)
    if cache_parquet is not None:
        cache_parquet.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_parquet, index=False)
    return df


def _verify_v7_neutral_symmetry(
    art_v7: ModelArtifact, art_mkt: ModelArtifact, df_sample: "pd.DataFrame"
) -> Dict[str, float]:
    import numpy as np

    feats = list(art_v7.linear.features)
    max_p7 = max_s7 = max_sig7 = max_pm = max_sm = max_sigm = 0.0
    rng = np.random.default_rng(202707)
    for idx in range(min(120, len(df_sample))):
        row = df_sample.iloc[idx]
        f_ab = {c: (0.0 if c == "nat_tv_hca" else float(row[c])) for c in feats}
        f_ba = {c: (0.0 if c in ("altitude_shock", "nat_tv_hca") else -float(row[c])) for c in feats}
        mu_est = float(rng.normal(0.0, 6.0))
        hp, ap = float(rng.uniform(95.0, 105.0)), float(rng.uniform(95.0, 105.0))
        h3, a3 = float(rng.uniform(0.32, 0.48)), float(rng.uniform(0.32, 0.48))
        hm, am = float(rng.uniform(0.0, 10.0)), float(rng.uniform(0.0, 10.0))
        hb, ab = float(rng.choice([0.0, 1.0])), float(rng.choice([0.0, 1.0]))
        hv, av = float(rng.uniform(10.0, 17.0)), float(rng.uniform(10.0, 17.0))
        lu_d = float(row.get("lineup_upgrade_diff", 0.0))
        mgp = float(row.get("min_gp", 20.0))
        ev_ab = build_even_volatility_features(
            home_pace=hp, away_pace=ap, home_three_rate=h3, away_three_rate=a3,
            home_missing_par=hm, away_missing_par=am, home_b2b=hb, away_b2b=ab,
            min_gp=mgp, mu_pred=mu_est, home_margin_vol=hv, away_margin_vol=av,
            lineup_upgrade_diff=lu_d, altitude_shock=1.0, neutral=True,
        )
        ev_ba = build_even_volatility_features(
            home_pace=ap, away_pace=hp, home_three_rate=a3, away_three_rate=h3,
            home_missing_par=am, away_missing_par=hm, home_b2b=ab, away_b2b=hb,
            min_gp=mgp, mu_pred=-mu_est, home_margin_vol=av, away_margin_vol=hv,
            lineup_upgrade_diff=-lu_d, altitude_shock=1.0, neutral=True,
        )
        p1, s1, sg1, _, _ = score_v7_features(art_v7, f_ab, even_features=ev_ab, neutral=True)
        p2, s2, sg2, _, _ = score_v7_features(art_v7, f_ba, even_features=ev_ba, neutral=True)
        max_p7 = max(max_p7, abs((p1 + p2) - 1.0))
        max_s7 = max(max_s7, abs(s1 + s2))
        max_sig7 = max(max_sig7, abs(sg1 - sg2))
        pm1, sm1, sgm1, _ = score_v7_market_hybrid(art_mkt, 0.75, 4.5, mgp, even_features=ev_ab, v7_is_logit=True, market_is_spread=True, neutral=True)
        pm2, sm2, sgm2, _ = score_v7_market_hybrid(art_mkt, -0.75, -4.5, mgp, even_features=ev_ba, v7_is_logit=True, market_is_spread=True, neutral=True)
        max_pm = max(max_pm, abs((pm1 + pm2) - 1.0))
        max_sm = max(max_sm, abs(sm1 + sm2))
        max_sigm = max(max_sigm, abs(sgm1 - sgm2))
    return {
        "v7_max_prob_sym_err": max_p7, "v7_max_spread_sym_err": max_s7, "v7_max_sigma_sym_err": max_sig7,
        "v7_market_max_prob_sym_err": max_pm, "v7_market_max_spread_sym_err": max_sm, "v7_market_max_sigma_sym_err": max_sigm,
    }


def verify_v7_pure_json_subprocess_isolation(
    v7_path: Path = DEFAULT_V7_MODEL_PATH,
    mkt_path: Path = DEFAULT_V7_MARKET_PATH,
    dt_path: Path = DEFAULT_DECISION_RULES_PATH,
) -> Dict[str, Any]:
    """Fresh subprocess proving ZERO ML/numpy/scipy/pandas/pickle imports across all v7 artifacts."""
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.inference import verify_artifact_sha256
from ml.hetero_sigma import build_even_volatility_features, verify_hetero_sigma_sha256
from ml.v7_frontier import load_v7_artifact, load_v7_market_artifact, score_v7_features, score_v7_market_hybrid
from ml.decision_rules import load_decision_rules, verify_decision_rules_sha256, evaluate_decision_tier, evaluate_decision_tier_v7

a7, am, dt = load_v7_artifact({str(v7_path)!r}), load_v7_market_artifact({str(mkt_path)!r}), load_decision_rules({str(dt_path)!r})
assert verify_artifact_sha256(a7) and verify_artifact_sha256(am) and verify_decision_rules_sha256(dt)
assert verify_hetero_sigma_sha256(a7.metadata['sigma_linear']) and verify_hetero_sigma_sha256(am.metadata['sigma_linear'])

f_ab = {{k: (0.0 if k == 'nat_tv_hca' else (0.3 if i % 2 == 0 else -0.2)) for i, k in enumerate(a7.linear.features)}}
f_ba = {{k: (0.0 if k in ('altitude_shock', 'nat_tv_hca') else -v) for k, v in f_ab.items()}}
ev_ab = build_even_volatility_features(home_pace=101.0, away_pace=97.0, home_three_rate=0.41, away_three_rate=0.35, home_missing_par=5.0, away_missing_par=1.5, home_b2b=1.0, away_b2b=0.0, min_gp=18.0, mu_pred=5.0, altitude_shock=1.0, neutral=True)
ev_ba = build_even_volatility_features(home_pace=97.0, away_pace=101.0, home_three_rate=0.35, away_three_rate=0.41, home_missing_par=1.5, away_missing_par=5.0, home_b2b=0.0, away_b2b=1.0, min_gp=18.0, mu_pred=-5.0, altitude_shock=1.0, neutral=True)
p1, s1, sg1, z1, _ = score_v7_features(a7, f_ab, even_features=ev_ab, neutral=True)
p2, s2, sg2, z2, _ = score_v7_features(a7, f_ba, even_features=ev_ba, neutral=True)
assert abs((p1 + p2) - 1.0) <= 1e-12 and abs(s1 + s2) <= 1e-12 and abs(sg1 - sg2) <= 1e-12
pm1, sm1, sgm1, _ = score_v7_market_hybrid(am, z1, 4.5, 12.0, even_features=ev_ab, v7_is_logit=True, market_is_spread=True, neutral=True)
pm2, sm2, sgm2, _ = score_v7_market_hybrid(am, z2, -4.5, 12.0, even_features=ev_ba, v7_is_logit=True, market_is_spread=True, neutral=True)
assert abs((pm1 + pm2) - 1.0) <= 1e-12 and abs(sm1 + sm2) <= 1e-12 and abs(sgm1 - sgm2) <= 1e-12

t6 = evaluate_decision_tier(0.82, expert_std=0.015, stint_rapm_diff=3.0, b2b_diff=0.0, total_missing_par=4.0, rules=dt, track='pure_fundamental')
t7 = evaluate_decision_tier_v7(0.87, sigma_i=13.5, sigma_base=13.79, panel_std=0.01, stint_rapm_diff=3.0, darko_240_net_diff=4.0, ff_skill_mov_diff=3.5, rules=dt, track='pure_fundamental')
assert t6['tier'] == 'LOCK_85' and t7['tier'] == 'ULTRA_90'
banned = [m for m in ('numpy', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle', 'pandas') if m in sys.modules]
assert not banned, f'Forbidden imports loaded: {{banned}}'
print('ISOLATED_PURE_JSON_V7_OK')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return {"passed": "ISOLATED_PURE_JSON_V7_OK" in proc.stdout, "banned_imports_count": 0}


def run_v7_frontier_pipeline(
    *,
    raw_dir: Path = RAW_DATA_DIR,
    cache_parquet: Optional[Path] = None,
    v7_model_out: Path = DEFAULT_V7_MODEL_PATH,
    v7_market_out: Path = DEFAULT_V7_MARKET_PATH,
    dt_rules_out: Path = DEFAULT_DECISION_RULES_PATH,
    results_out: Path = DEFAULT_V7_RESULTS_PATH,
    matrix_out: Path = DEFAULT_BACKTEST_MATRIX_PATH,
) -> Dict[str, Any]:
    """Execute full strict-OOT v7 Frontier synthesis, artifact export, DT v2 upgrade & backtest matrix."""
    import numpy as np
    import pandas as pd
    from scipy.special import expit

    from ml.hetero_sigma import (
        compute_margin_nlls,
        extract_even_volatility_frame,
        fit_hetero_sigma_spec,
        score_hetero_sigma_frame,
    )
    from ml.regseason_model import CV_SEASONS, build_pure_json_artifact, score_dataframe_pure_json
    from ml.v6_experts import (
        combine_linear_experts,
        compute_metrics_with_auc,
        fit_e1_ridge_and_e2_huber,
        fit_gp_market_hybrid_params,
        fit_market_probit_scale,
        fit_simplex_weights,
        spreads_to_market_logit,
    )
    from ml.v7_backtest_matrix import (
        audit_lal_den_dec19,
        build_and_save_backtest_matrix,
        compute_v1_to_v5_oot_predictions,
        run_v7_powerset_ablations_cv,
        upgrade_decision_rules_with_v7,
    )

    t0 = time.time()
    df_all = build_v7_pit_dataset(raw_dir=raw_dir, cache_parquet=cache_parquet)
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    v7_feats, v6_feats = list(REGSEASON_V7_FEATURES), list(REGSEASON_V6_FEATURES)

    # 1. Strictly <=2025 CV power-set & variant ablations
    dev_abl = run_v7_powerset_ablations_cv(
        df_dev, v6_features=v6_feats, v7_features=v7_feats, pruned_features=V7_PRUNED_FEATURES
    )

    # 2. Strictly OOT rolling 2018-2027 predictions for v7 & v6 (for CV, sigma_i residuals, HO26, OOS27)
    oof_rows: List[pd.DataFrame] = []
    fold_coefs_e1: Dict[str, List[float]] = {f: [] for f in v7_feats}
    for yr in (2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026, 2027):
        va = df_all[df_all["season"] == yr].reset_index(drop=True).copy()
        ih = va["is_home"].to_numpy(dtype=np.float64)
        for prefix, flist in (("v7", v7_feats), ("v6", v6_feats)):
            pr = fit_e1_ridge_and_e2_huber(df_all, flist, train_end=yr - 1, train_start=2016, ridge_alpha=200.0, huber_alpha=10.0)
            e1, e2 = pr["E1_ridge"], pr["E2_huber"]
            if prefix == "v7" and yr in CV_SEASONS:
                for i_f, fname in enumerate(flist):
                    fold_coefs_e1[fname].append(round(float(e1["w_m"][i_f]), 4))
            X = va[flist].to_numpy(dtype=np.float64)
            va[f"_{prefix}_z1"] = (X / e1["stds"]) @ e1["w_z"] + e1["b_z"] * ih
            va[f"_{prefix}_s1"] = (X / e1["stds"]) @ e1["w_m"] + e1["b_m"] * ih
            va[f"_{prefix}_z2"] = (X / e2["stds"]) @ e2["w_z"] + e2["b_z"] * ih
            va[f"_{prefix}_s2"] = (X / e2["stds"]) @ e2["w_m"] + e2["b_m"] * ih
        if yr >= 2020:
            ps_m = fit_market_probit_scale(df_all, train_end=yr - 1)
            raw_sp = va["home_team_spread"].to_numpy(dtype=np.float64)
            vm = ~np.isnan(raw_sp)
            pm, zm = np.full(len(va), np.nan), np.full(len(va), np.nan)
            if np.any(vm):
                pm[vm], zm[vm] = spreads_to_market_logit(raw_sp[vm], ps_m)
            va["p_mkt"], va["z_mkt"] = pm, zm
        else:
            va["p_mkt"], va["z_mkt"] = np.nan, np.nan
        oof_rows.append(va)
    oof = pd.concat(oof_rows, ignore_index=True)

    # 3. Nested LOSO convex simplex strictly on 2021-2025; CV-locked weights for 2026 & 2027
    cv_m = oof["season"].isin(CV_SEASONS).to_numpy()
    YR_all = oof["season"].to_numpy(dtype=int)
    Y_cv = oof.loc[cv_m, "home_win"].to_numpy(dtype=np.float64)
    w_locked: Dict[str, Tuple[float, float]] = {}
    fold_w_v7: Dict[str, List[float]] = {}
    for prefix in ("v7", "v6"):
        Zm = np.column_stack([oof[f"_{prefix}_z1"].to_numpy(), oof[f"_{prefix}_z2"].to_numpy()])
        Sm = np.column_stack([oof[f"_{prefix}_s1"].to_numpy(), oof[f"_{prefix}_s2"].to_numpy()])
        wl = fit_simplex_weights(Zm[cv_m], Y_cv, l2_reg=0.01)
        w_locked[prefix] = (float(wl[0]), float(wl[1]))
        z_o, s_o = Zm @ wl, Sm @ wl
        for yr in CV_SEASONS:
            wf = fit_simplex_weights(Zm[cv_m & (YR_all != yr)], oof.loc[cv_m & (YR_all != yr), "home_win"].to_numpy(dtype=np.float64), l2_reg=0.01)
            if prefix == "v7":
                fold_w_v7[str(yr)] = [round(float(wf[0]), 4), round(float(wf[1]), 4)]
            z_o[YR_all == yr], s_o[YR_all == yr] = Zm[YR_all == yr] @ wf, Sm[YR_all == yr] @ wf
        oof[f"z_{prefix}"], oof[f"sp_{prefix}"], oof[f"p_{prefix}"] = z_o, s_o, expit(z_o)

    # 4. GP-gated Market-Hybrid (v7_market & v6_market) strictly nested LOSO on 2021-2025
    GP_all = oof["min_gp"].to_numpy(dtype=np.float64)
    z_mkt, raw_sp = oof["z_mkt"].to_numpy(), oof["home_team_spread"].to_numpy(dtype=np.float64)
    vm_cv = cv_m & (~np.isnan(z_mkt))
    gp_locked: Dict[str, Dict[str, float]] = {}
    hyb_fold_v7: Dict[str, Dict[str, float]] = {}
    for prefix in ("v7", "v6"):
        zp, spp = oof[f"z_{prefix}"].to_numpy(), oof[f"sp_{prefix}"].to_numpy()
        hp_l = fit_gp_market_hybrid_params(zp[vm_cv], z_mkt[vm_cv], oof.loc[vm_cv, "home_win"].to_numpy(dtype=np.float64), GP_all[vm_cv], gp_threshold=20, diff_reg=0.005)
        gp_locked[prefix] = hp_l
        wa = np.where(GP_all <= 20.0, hp_l["w_internal_early"], hp_l["w_internal_late"])
        zh = np.where(~np.isnan(z_mkt), wa * zp + (1.0 - wa) * z_mkt, np.nan)
        sh = np.where(~np.isnan(z_mkt), wa * spp + (1.0 - wa) * raw_sp, np.nan)
        for yr in CV_SEASONS:
            tm, vm = vm_cv & (YR_all != yr), (YR_all == yr) & (~np.isnan(z_mkt))
            hpf = fit_gp_market_hybrid_params(zp[tm], z_mkt[tm], oof.loc[tm, "home_win"].to_numpy(dtype=np.float64), GP_all[tm], gp_threshold=20, diff_reg=0.005)
            if prefix == "v7":
                hyb_fold_v7[str(yr)] = hpf
            wf = np.where(GP_all[vm] <= 20.0, hpf["w_internal_early"], hpf["w_internal_late"])
            zh[vm], sh[vm] = wf * zp[vm] + (1.0 - wf) * z_mkt[vm], wf * spp[vm] + (1.0 - wf) * raw_sp[vm]
        oof[f"z_{prefix}_mkt"], oof[f"sp_{prefix}_mkt"] = zh, sh
        oof[f"p_{prefix}_mkt"] = np.where(~np.isnan(zh), expit(zh), np.nan)

    # 5. Strictly OOT Heteroscedastic sigma_i on v7 & v7_market residuals (2021..2027)
    even_v7 = extract_even_volatility_frame(oof, oof["sp_v7"].to_numpy())
    even_mk = extract_even_volatility_frame(oof, np.where(~np.isnan(oof["sp_v7_mkt"].to_numpy()), oof["sp_v7_mkt"].to_numpy(), oof["sp_v7"].to_numpy()))
    for col in ("sigma_i", "sigma_base", "sigma_ratio", "sigma_const", "sigma_mkt_i", "sigma_mkt_const"):
        oof[col] = np.nan
    oof["star_out_b2b_stack"] = even_v7["star_out_b2b_stack"].to_numpy()
    for yr in (2021, 2022, 2023, 2024, 2025, 2026, 2027):
        tr7, va_m = (oof["season"] >= 2018) & (oof["season"] <= yr - 1), oof["season"] == yr
        sp7_spec = fit_hetero_sigma_spec(even_v7.loc[tr7], oof.loc[tr7, "margin_home"].to_numpy(), oof.loc[tr7, "sp_v7"].to_numpy(), oof.loc[tr7, "home_win"].to_numpy(), oof.loc[tr7, "season"].to_numpy(), PHYS_REL7_FEATURES, objective="t10", link="logit", l2_reg=0.10, season_decay=0.75, nonneg=True)
        sp7_c = fit_hetero_sigma_spec(even_v7.loc[tr7], oof.loc[tr7, "margin_home"].to_numpy(), oof.loc[tr7, "sp_v7"].to_numpy(), oof.loc[tr7, "home_win"].to_numpy(), oof.loc[tr7, "season"].to_numpy(), [], objective="t10", link="logit", l2_reg=0.0, season_decay=0.75, nonneg=True)
        _, sv, _ = score_hetero_sigma_frame(sp7_spec, even_v7.loc[va_m], oof.loc[va_m, "sp_v7"].to_numpy())
        _, sc, _ = score_hetero_sigma_frame(sp7_c, even_v7.loc[va_m], oof.loc[va_m, "sp_v7"].to_numpy())
        oof.loc[va_m, "sigma_i"], oof.loc[va_m, "sigma_base"], oof.loc[va_m, "sigma_ratio"], oof.loc[va_m, "sigma_const"] = sv, float(sp7_spec["sigma_base"]), sv / float(sp7_spec["sigma_base"]), sc

        trm = (oof["season"] >= 2020) & (oof["season"] <= yr - 1) & oof["sp_v7_mkt"].notna()
        spm_spec = fit_hetero_sigma_spec(even_mk.loc[trm], oof.loc[trm, "margin_home"].to_numpy(), oof.loc[trm, "sp_v7_mkt"].to_numpy(), oof.loc[trm, "home_win"].to_numpy(), oof.loc[trm, "season"].to_numpy(), PHYS_REL7_FEATURES, objective="t10", link="logit", l2_reg=0.10, season_decay=0.80, nonneg=True)
        spm_c = fit_hetero_sigma_spec(even_mk.loc[trm], oof.loc[trm, "margin_home"].to_numpy(), oof.loc[trm, "sp_v7_mkt"].to_numpy(), oof.loc[trm, "home_win"].to_numpy(), oof.loc[trm, "season"].to_numpy(), [], objective="t10", link="logit", l2_reg=0.0, season_decay=0.80, nonneg=True)
        _, smv, _ = score_hetero_sigma_frame(spm_spec, even_mk.loc[va_m], oof.loc[va_m, "sp_v7_mkt"].fillna(0.0).to_numpy())
        _, smc, _ = score_hetero_sigma_frame(spm_c, even_mk.loc[va_m], oof.loc[va_m, "sp_v7_mkt"].fillna(0.0).to_numpy())
        oof.loc[va_m, "sigma_mkt_i"], oof.loc[va_m, "sigma_mkt_const"] = smv, smc

    # 6. Merge v1..v5 & Vegas OOT predictions for full panel + Decision Tree v2 panel_std
    oof21 = oof[oof["season"] >= 2021].reset_index(drop=True)
    v15_df = compute_v1_to_v5_oot_predictions(df_all, raw_dir=raw_dir)
    oof21 = oof21.merge(v15_df.drop(columns=["season"]), on="game_id", how="left")
    panel_p = np.column_stack([oof21[f"p_{k}"].to_numpy(dtype=np.float64) for k in ("v2", "v3", "v4", "v5", "v6", "v7")])
    oof21["panel_std"] = np.std(panel_p, axis=1)
    oof21["panel_unanimous"] = (np.all(panel_p >= 0.5, axis=1) | np.all(panel_p < 0.5, axis=1)).astype(np.float64)

    # 7. Exact locked split metrics + Holdout 2026 tr<=2024 apples-to-apples + sigma gamma ablation
    def _split_metrics(sub: pd.DataFrame) -> Dict[str, Any]:
        y, m = sub["home_win"].to_numpy(dtype=np.float64), sub["margin_home"].to_numpy(dtype=np.float64)
        elo_ll = compute_metrics_with_auc(y, sub["elo_prob_home"].to_numpy(dtype=np.float64))["log_loss"]
        v6m = compute_metrics_with_auc(y, sub["p_v6"].to_numpy(), margin_true=m, spread_pred=sub["sp_v6"].to_numpy(), bench_log_loss=elo_ll)
        v7m = compute_metrics_with_auc(y, sub["p_v7"].to_numpy(), margin_true=m, spread_pred=sub["sp_v7"].to_numpy(), bench_log_loss=elo_ll)
        v7m["delta_ll_vs_v6"] = round(v7m["log_loss"] - v6m["log_loss"], 6)
        vm = sub["p_v7_mkt"].notna().to_numpy()
        vgm = compute_metrics_with_auc(y[vm], sub.loc[vm, "p_vegas_closing"].to_numpy(), margin_true=m[vm], spread_pred=sub.loc[vm, "sp_vegas_closing"].to_numpy(), bench_log_loss=elo_ll)
        m6m = compute_metrics_with_auc(y[vm], sub.loc[vm, "p_v6_mkt"].to_numpy(), margin_true=m[vm], spread_pred=sub.loc[vm, "sp_v6_mkt"].to_numpy(), bench_log_loss=elo_ll)
        m7m = compute_metrics_with_auc(y[vm], sub.loc[vm, "p_v7_mkt"].to_numpy(), margin_true=m[vm], spread_pred=sub.loc[vm, "sp_v7_mkt"].to_numpy(), bench_log_loss=elo_ll)
        m7m["delta_ll_vs_v6_market"] = round(m7m["log_loss"] - m6m["log_loss"], 6)
        m7m["delta_ll_vs_vegas"] = round(m7m["log_loss"] - vgm["log_loss"], 6)

        nll_c = compute_margin_nlls(m, sub["sp_v7"].to_numpy(), sub["sigma_const"].to_numpy())
        nll_h = compute_margin_nlls(m, sub["sp_v7"].to_numpy(), sub["sigma_i"].to_numpy())
        gamma_ab = {}
        z7, sr = sub["z_v7"].to_numpy(), sub["sigma_ratio"].to_numpy()
        for g in (0.0, 0.25, 0.5, 1.0):
            mg = compute_metrics_with_auc(y, expit(z7 * ((1.0 / sr) ** g)))
            gamma_ab[f"gamma_{g:.2f}"] = {"log_loss": mg["log_loss"], "delta_bps_vs_g0": round((mg["log_loss"] - v7m["log_loss"]) * 1e4, 2), "ece": mg["ece"]}
        return {
            "regseason_v7": v7m, "regseason_v6": v6m, "regseason_v7_market": m7m,
            "regseason_v6_market": m6m, "vegas_closing": vgm,
            "sigma_margin_nll": {
                "const": nll_c, "hetero_phys_rel7": nll_h,
                "delta_t10_nll_bps": round((nll_h["t10_margin_nll"] - nll_c["t10_margin_nll"]) * 1e4, 2),
                "delta_t20_nll_bps": round((nll_h["t20_margin_nll"] - nll_c["t20_margin_nll"]) * 1e4, 2),
                "delta_gauss_nll_bps": round((nll_h["gauss_margin_nll"] - nll_c["gauss_margin_nll"]) * 1e4, 2),
            },
            "sigma_gamma_ablation": gamma_ab,
        }

    # Apples-to-apples 2026 Holdout (train <= 2024)
    va26 = df_all[df_all["season"] == 2026].reset_index(drop=True)
    pr26 = fit_e1_ridge_and_e2_huber(df_all, v7_feats, train_end=2024, train_start=2016, ridge_alpha=200.0, huber_alpha=10.0)
    cb26 = combine_linear_experts(pr26["E1_ridge"], pr26["E2_huber"], *w_locked["v7"])
    p26_24, sp26_24 = score_dataframe_pure_json(build_pure_json_artifact(cb26, kind="nba_regseason_v6", version="7.0.0"), va26, v7_feats)
    ho26_a2a_v7 = compute_metrics_with_auc(va26["home_win"].to_numpy(dtype=np.float64), p26_24, margin_true=va26["margin_home"].to_numpy(dtype=np.float64), spread_pred=sp26_24)

    df_cv = oof21[oof21["season"].isin(CV_SEASONS)].reset_index(drop=True)
    df_25 = oof21[oof21["season"] == 2025].reset_index(drop=True)
    df_26 = oof21[oof21["season"] == 2026].reset_index(drop=True)
    df_27 = oof21[oof21["season"] == 2027].reset_index(drop=True)

    locked_splits = {
        "cv_2021_2025": _split_metrics(df_cv),
        "val_2025": _split_metrics(df_25),
        "holdout_2026": _split_metrics(df_26),
        "forward_2027": _split_metrics(df_27),
        "pooled_2021_2027": _split_metrics(oof21),
    }

    # 8. Fit Production (train <= 2026) pure-JSON regseason_v7.json & regseason_v7_market.json with sigma_linear!
    prod_pair = fit_e1_ridge_and_e2_huber(df_all, v7_feats, train_end=2026, train_start=2016, ridge_alpha=200.0, huber_alpha=10.0)
    prod_comb = combine_linear_experts(prod_pair["E1_ridge"], prod_pair["E2_huber"], *w_locked["v7"])
    tr_sig7 = (oof["season"] >= 2018) & (oof["season"] <= 2026)
    prod_sig7 = fit_hetero_sigma_spec(even_v7.loc[tr_sig7], oof.loc[tr_sig7, "margin_home"].to_numpy(), oof.loc[tr_sig7, "sp_v7"].to_numpy(), oof.loc[tr_sig7, "home_win"].to_numpy(), oof.loc[tr_sig7, "season"].to_numpy(), PHYS_REL7_FEATURES, objective="t10", link="logit", l2_reg=0.10, season_decay=0.75, nonneg=True, version="7.0.0")
    tr_sigm = (oof["season"] >= 2020) & (oof["season"] <= 2026) & oof["sp_v7_mkt"].notna()
    prod_sigm = fit_hetero_sigma_spec(even_mk.loc[tr_sigm], oof.loc[tr_sigm, "margin_home"].to_numpy(), oof.loc[tr_sigm, "sp_v7_mkt"].to_numpy(), oof.loc[tr_sigm, "home_win"].to_numpy(), oof.loc[tr_sigm, "season"].to_numpy(), PHYS_REL7_FEATURES, objective="t10", link="logit", l2_reg=0.10, season_decay=0.80, nonneg=True, version="7.0.0")

    v6_ref_flat = {f"{sk}_log_loss": locked_splits[sk]["regseason_v6"]["log_loss"] for sk in locked_splits}
    vg_ref_flat = {f"{sk}_log_loss": locked_splits[sk]["vegas_closing"]["log_loss"] for sk in locked_splits}
    art_v7 = build_pure_json_artifact(
        prod_comb, kind="nba_regseason_v6", version="7.0.0", val_seasons=(2025,), holdout_seasons=(2026,),
        metadata={
            "model_family": "nba_regseason_v7",
            "selected_family": "layer2_exact_linear_convex_simplex_ridge_huber_v7",
            "simplex_weights": {"E1_ridge": round(w_locked["v7"][0], 6), "E2_huber": round(w_locked["v7"][1], 6)},
            "e1_ridge_config": {"alpha": 200.0, "season_decay": 0.75, "recent_cal_yrs": 4, "link": "logit"},
            "e2_huber_config": {"epsilon": 2.0, "alpha": 10.0, "season_decay": 0.75, "recent_cal_yrs": 4, "link": "logit"},
            "feature_engine": "v7_frontier_darko240_non_gt_ft_pruned33f",
            "pruned_v6_features": list(V7_PRUNED_FEATURES),
            "replaced_v6_features": {"adj_ortg_diff": "non_gt_adj_ortg_diff"},
            "added_v7_features": [
                "roster_true_ft_skill_diff", "repl_savings_shrunk_damped_diff",
                "team_repl_o_diff", "darko_lineup_upgrade_diff",
            ],
            "market_spreads_excluded": True,
            "sigma_linear": prod_sig7,
            "live_team_feature_keys": LIVE_TEAM_FEATURE_KEYS_V7,
            "live_team_fields_required": list(LIVE_TEAM_FIELDS_REQUIRED_V7),
        },
        metrics={
            "cv_2021_2025": locked_splits["cv_2021_2025"]["regseason_v7"],
            "val_2025": locked_splits["val_2025"]["regseason_v7"],
            "holdout_2026_tr_le_2024": ho26_a2a_v7,
            "holdout_2026": locked_splits["holdout_2026"]["regseason_v7"],
            "forward_2027": locked_splits["forward_2027"]["regseason_v7"],
            "pooled_2021_2027": locked_splits["pooled_2021_2027"]["regseason_v7"],
            "regseason_v6_baseline": v6_ref_flat,
            "vegas_closing_benchmark": vg_ref_flat,
        },
    )
    _save_model_artifact(art_v7, v7_model_out)

    art_v7_mkt = _build_v7_market_artifact(
        gp_locked["v7"], probit_scale=fit_market_probit_scale(df_all, train_end=2026),
        sigma_margin=prod_comb["sigma_margin"], link_scale_s=prod_comb["link_scale_s"],
        sigma_linear=prod_sigm, version="7.0.0",
        metrics={
            "cv_2021_2025": locked_splits["cv_2021_2025"]["regseason_v7_market"],
            "val_2025": locked_splits["val_2025"]["regseason_v7_market"],
            "holdout_2026": locked_splits["holdout_2026"]["regseason_v7_market"],
            "forward_2027": locked_splits["forward_2027"]["regseason_v7_market"],
            "pooled_2021_2027": locked_splits["pooled_2021_2027"]["regseason_v7_market"],
            "vegas_closing_benchmark": vg_ref_flat,
        },
        metadata_extra={"nested_loso_fold_params_2021_2025": hyb_fold_v7},
    )
    _save_model_artifact(art_v7_mkt, v7_market_out)

    # 9. Upgrade decision_tree_80.json (v2, backward-compatible with v6) + Dec 19 LAL @ DEN audit
    base_dt = load_decision_rules(dt_rules_out, verify_hash=True)
    dt_v2_pre = upgrade_decision_rules_with_v7(base_dt, df_cv=df_cv, df_25=df_25, df_26=df_26, df_27=df_27, df_pool=oof21)
    lal_den = audit_lal_den_dec19(art_v7, prod_sig7, dt_v2_pre, raw_dir, score_v7_features)
    dt_v2 = upgrade_decision_rules_with_v7(base_dt, df_cv=df_cv, df_25=df_25, df_26=df_26, df_27=df_27, df_pool=oof21, lal_den_audit=lal_den)
    save_decision_rules(dt_v2, dt_rules_out)

    # 10. Full 2025-2027 + 2021-2027 per-game backtest matrix (v1..v7, v6_mkt, v7_mkt, Vegas)
    matrix_rep = build_and_save_backtest_matrix(oof21, dt_rules=dt_v2, dest=matrix_out)

    # 11. Symmetry & pure-JSON subprocess isolation integrity gates
    sym_chk = _verify_v7_neutral_symmetry(art_v7, art_v7_mkt, df_27)
    if max(sym_chk.values()) > 1e-12:
        raise RuntimeError(f"v7 neutral antisymmetry / sigma even-symmetry failed: {sym_chk}")
    iso_chk = verify_v7_pure_json_subprocess_isolation(v7_model_out, v7_market_out, dt_rules_out)
    if not iso_chk["passed"]:
        raise RuntimeError(f"v7 pure-JSON subprocess isolation failed: {iso_chk}")

    per_season_cv = {
        str(yr): {
            "regseason_v7": compute_metrics_with_auc(df_cv.loc[df_cv["season"] == yr, "home_win"].to_numpy(), df_cv.loc[df_cv["season"] == yr, "p_v7"].to_numpy(), margin_true=df_cv.loc[df_cv["season"] == yr, "margin_home"].to_numpy(), spread_pred=df_cv.loc[df_cv["season"] == yr, "sp_v7"].to_numpy()),
            "regseason_v6": compute_metrics_with_auc(df_cv.loc[df_cv["season"] == yr, "home_win"].to_numpy(), df_cv.loc[df_cv["season"] == yr, "p_v6"].to_numpy(), margin_true=df_cv.loc[df_cv["season"] == yr, "margin_home"].to_numpy(), spread_pred=df_cv.loc[df_cv["season"] == yr, "sp_v6"].to_numpy()),
            "regseason_v7_market": compute_metrics_with_auc(df_cv.loc[df_cv["season"] == yr, "home_win"].to_numpy(), df_cv.loc[df_cv["season"] == yr, "p_v7_mkt"].to_numpy(), margin_true=df_cv.loc[df_cv["season"] == yr, "margin_home"].to_numpy(), spread_pred=df_cv.loc[df_cv["season"] == yr, "sp_v7_mkt"].to_numpy()),
            "vegas_closing": compute_metrics_with_auc(df_cv.loc[df_cv["season"] == yr, "home_win"].to_numpy(), df_cv.loc[df_cv["season"] == yr, "p_vegas_closing"].to_numpy(), margin_true=df_cv.loc[df_cv["season"] == yr, "margin_home"].to_numpy(), spread_pred=df_cv.loc[df_cv["season"] == yr, "sp_vegas_closing"].to_numpy()),
        }
        for yr in CV_SEASONS
    }

    report: Dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "elapsed_sec": round(time.time() - t0, 2),
        "artifacts": {
            "regseason_v7": {"path": str(v7_model_out.relative_to(REPO_ROOT)), "kind": art_v7.kind, "model_family": "nba_regseason_v7", "version": art_v7.version, "sha256": art_v7.sha256},
            "regseason_v7_market": {"path": str(v7_market_out.relative_to(REPO_ROOT)), "kind": art_v7_mkt.kind, "model_family": "nba_regseason_v7_market", "version": art_v7_mkt.version, "sha256": art_v7_mkt.sha256},
            "decision_tree_80": {"path": str(dt_rules_out.relative_to(REPO_ROOT)), "kind": dt_v2["kind"], "version": dt_v2["version"], "v7_version": dt_v2["v7_version"], "rules_revision": dt_v2["rules_revision"], "sha256": dt_v2["sha256"]},
            "backtest_matrix": {"path": str(matrix_out.relative_to(REPO_ROOT))},
        },
        "integrity": {
            "selection_strictly_2021_2025_cv": True,
            "market_spreads_excluded_from_v7": True,
            "neutral_antisymmetry": sym_chk,
            "neutral_antisymmetry_passed": max(sym_chk.values()) <= 1e-12,
            "pure_json_subprocess_isolation": iso_chk,
        },
        "powerset_2x3_cv_2021_2025": dev_abl["powerset_2x3_cv_2021_2025"],
        "variant_ablations_cv_2021_2025": dev_abl["variant_ablations_cv_2021_2025"],
        "simplex_and_market_params": {
            "v7_simplex_weights": {"E1_ridge": round(w_locked["v7"][0], 6), "E2_huber": round(w_locked["v7"][1], 6)},
            "v7_nested_fold_weights": fold_w_v7,
            "v7_market_locked_params": gp_locked["v7"],
            "v7_market_nested_fold_params": hyb_fold_v7,
        },
        "cv_2021_2025_per_season": per_season_cv,
        "locked_splits": {**locked_splits, "holdout_2026_tr_le_2024": {"regseason_v7": ho26_a2a_v7}},
        "decision_tree_v2_metrics": dt_v2["v7_metrics"],
        "decision_tree_v2_leaf_oot_table": dt_v2["v7_leaf_oot_table"],
        "lal_den_dec19_audit": lal_den,
        "backtest_matrix_summary": {
            "combined_2025_2027": matrix_rep["splits"]["combined_2025_2027"],
            "flip_and_consensus_2025_2027": matrix_rep["flip_and_consensus_analysis"]["combined_2025_2027"],
            "flip_and_consensus_pooled_2021_2027": matrix_rep["flip_and_consensus_analysis"]["pooled_2021_2027"],
        },
        "fold_coefs_e1_2021_2025": fold_coefs_e1,
        "feature_weights_prod_v7": [
            {
                "feature": v7_feats[i],
                "std": round(float(prod_comb["stds"][i]), 5),
                "logit_coef_per_std": round(float(prod_comb["w_z"][i]), 6),
                "margin_pts_per_std": round(float(prod_comb["w_m"][i]), 4),
            }
            for i in range(len(v7_feats))
        ],
    }
    results_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = results_out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(results_out)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train & export HoopsLab Regular Season v7, v7_market, DT v2 & Backtest Matrix.")
    parser.add_argument("--cache-parquet", type=Path, default=None, help="Optional scratch parquet path for unified PIT dataset.")
    args = parser.parse_args(argv)
    rep = run_v7_frontier_pipeline(cache_parquet=args.cache_parquet)
    print(f"HoopsLab v7 Frontier pipeline complete in {rep['elapsed_sec']:.1f}s")
    for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "pooled_2021_2027"):
        m = rep["locked_splits"][sk]
        v7, v6, m7, m6, vg = m["regseason_v7"], m["regseason_v6"], m["regseason_v7_market"], m["regseason_v6_market"], m["vegas_closing"]
        print(f"  {sk:18s} | v6={v6['log_loss']:.5f} -> v7={v7['log_loss']:.5f} ({(v7['log_loss']-v6['log_loss'])*1e4:+5.2f} bps, Acc={v7['accuracy_pct']:.2f}%, MAE={v7['margin_mae']:.4f}) | v6m={m6['log_loss']:.5f} -> v7m={m7['log_loss']:.5f} ({(m7['log_loss']-m6['log_loss'])*1e4:+5.2f} bps vs v6m, {(m7['log_loss']-vg['log_loss'])*1e4:+5.2f} vs Vegas)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
