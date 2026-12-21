#!/usr/bin/env python3
"""HoopsLab RegSeason v8 Shock- & Regime-Gated Market Hybrid, Decision-Tree v3 & Backtest Matrix.

Pure-stdlib runtime at top level (ZERO numpy/pandas/scipy/sklearn/lightgbm/xgboost/pickle imports
when loading or scoring `regseason_v8_market.json`, its embedded `sigma_linear`, or DT v3).
"""

from __future__ import annotations

import argparse, itertools, json, math, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple, Union

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import CalibrationBlock, LinearBlock, ModelArtifact
from ml.decision_rules import (
    DEFAULT_DECISION_RULES_PATH, TIER_ORDER_V7, _scalar_conf_sigma,
    compute_decision_rules_sha256, eval_json_decision_tree, load_decision_rules,
    save_decision_rules, serialize_sklearn_tree,
)
from ml.hetero_sigma import eval_hetero_sigma, verify_hetero_sigma_sha256
from ml.inference import apply_link, compute_artifact_sha256, load_pure_json_artifact, score_pure_json_artifact

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_V8_MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v8.json"
DEFAULT_V7_MARKET_PATH = REPO_ROOT / "data" / "models" / "regseason_v7_market.json"
DEFAULT_V8_MARKET_PATH = REPO_ROOT / "data" / "models" / "regseason_v8_market.json"
DEFAULT_V8_OOF_PARQUET_PATH = RAW_DATA_DIR / "oof_v8_preds.parquet"
DEFAULT_V8_SHOCK_RESULTS_PATH = REPO_ROOT / "hillclimb" / "v8_market_shock_results.json"
DEFAULT_BACKTEST_MATRIX_PATH = REPO_ROOT / "data" / "logs" / "backtest_2025_2027_game_matrix.json"

V8_MARKET_FEATURES: Tuple[str, ...] = ("v8_logit_early", "market_logit_early", "v8_logit_late", "market_logit_late")
CV_SEASONS: Tuple[int, ...] = (2021, 2022, 2023, 2024, 2025)
LOCKED_SHOCK_GATE_CFG: Dict[str, Any] = {
    "gp_threshold": 20.0, "diff_reg": 0.005, "w_early_cap": 0.60, "w_late_cap": 0.48,
    "early_boost_months": [10, 11], "early_boost": 0.15, "early_w_max": 0.70,
    "rem_threshold": 8.0, "w_apr": 0.15, "par_threshold": 10.0, "par_ramp_width": 4.0,
    "par_damp": 0.15, "shock_tau": 2.5,
}
TRACK_A_V8_TREE_FEATURES: Tuple[str, ...] = (
    "conf_sigma", "conf_main", "sigma_ratio", "expert_std_spread", "ff_skill_agrees",
    "darko_agrees", "b2b_trap", "total_missing_par", "opp_repl_savings", "clinched_seed_lock_trap",
)
TRACK_B_V8_TREE_FEATURES: Tuple[str, ...] = TRACK_A_V8_TREE_FEATURES + ("model_market_agree", "abs_v8_mkt_gap")

DEFAULT_TRACK_A_V8_TIERS: Dict[str, Dict[str, Any]] = {
    "ULTRA_90": {"min_conf": 0.855, "require_stint_rapm_agree": True, "require_darko_agree": True, "require_ff_skill_agree": True, "forbid_b2b_trap": True, "forbid_deep_bench_stack": True, "forbid_clinched_seed_lock": True, "max_total_missing_par": 18.0, "max_sigma_ratio": 1.045, "description": "Pure-fundamental v8 >= 90% ultra lock"},
    "LOCK_85": {"min_conf": 0.795, "low_sigma_thresh": 0.96, "low_sigma_boost": 0.008, "require_stint_rapm_agree": True, "require_darko_agree": True, "require_ff_skill_agree": True, "forbid_b2b_trap": True, "forbid_deep_bench_stack": True, "forbid_clinched_seed_lock": True, "max_total_missing_par": 18.0, "max_sigma_ratio": 1.055, "description": "Pure-fundamental v8 >= 85% lock"},
    "TRUST_80": {"min_conf": 0.740, "low_sigma_thresh": 0.96, "low_sigma_boost": 0.008, "require_ff_skill_agree": True, "forbid_b2b_trap_below_conf": 0.765, "forbid_deep_bench_stack": True, "forbid_clinched_seed_lock": True, "max_total_missing_par": 16.0, "max_sigma_ratio": 1.065, "description": "Pure-fundamental v8 >= 80% trust tier"},
    "STRONG_74": {"min_conf": 0.660, "description": "Pure-fundamental v8 >= 74% strong tier"},
    "LEAN_66": {"min_conf": 0.580, "description": "Pure-fundamental v8 >= 66% lean tier"},
}
DEFAULT_TRACK_B_V8_TIERS: Dict[str, Dict[str, Any]] = {
    "ULTRA_90": {"min_conf": 0.855, "require_market_agree": True, "require_stint_rapm_agree": True, "require_darko_agree": True, "require_ff_skill_agree": True, "forbid_b2b_trap": True, "forbid_deep_bench_stack": True, "forbid_clinched_seed_lock": True, "forbid_shock_disagree": True, "max_total_missing_par": 18.0, "max_sigma_ratio": 1.045, "description": "Market-aware v8_market >= 90% ultra lock"},
    "LOCK_85": {"min_conf": 0.795, "low_sigma_thresh": 0.96, "low_sigma_boost": 0.008, "require_market_agree": True, "require_darko_agree": True, "require_ff_skill_agree": True, "forbid_b2b_trap": True, "forbid_deep_bench_stack": True, "forbid_clinched_seed_lock": True, "forbid_shock_disagree": True, "max_total_missing_par": 18.0, "max_sigma_ratio": 1.055, "description": "Market-aware v8_market >= 85% lock"},
    "TRUST_80": {"min_conf": 0.730, "low_sigma_thresh": 0.96, "low_sigma_boost": 0.008, "require_market_agree": True, "require_stint_rapm_agree": True, "require_ff_skill_agree": True, "forbid_b2b_trap_below_conf": 0.755, "forbid_deep_bench_stack": True, "forbid_clinched_seed_lock": True, "forbid_shock_disagree": True, "max_total_missing_par": 16.0, "max_sigma_ratio": 1.065, "description": "Market-aware v8_market >= 80% trust tier"},
    "STRONG_74": {"min_conf": 0.650, "require_market_agree": True, "description": "Market-aware v8_market >= 74% strong tier"},
    "LEAN_66": {"min_conf": 0.580, "require_market_agree": True, "description": "Market-aware v8_market >= 66% lean tier"},
}
_SQRT_2 = math.sqrt(2.0)


def _scalar_logit(p: float) -> float:
    pc = max(1e-6, min(1.0 - 1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


def _scalar_spread_to_market_logit(spread_home: float, probit_scale: float) -> float:
    return _scalar_logit(0.5 * (1.0 + math.erf(float(spread_home) / (float(probit_scale) * _SQRT_2))))


def load_v8_market_artifact(path: Union[str, Path] = DEFAULT_V8_MARKET_PATH) -> ModelArtifact:
    """Load & SHA-256 verify pure-JSON regseason_v8_market.json and embedded sigma_linear."""
    art = load_pure_json_artifact(path, verify_hash=True)
    sig = art.metadata.get("sigma_linear") if isinstance(art.metadata, Mapping) else None
    if isinstance(sig, Mapping) and not verify_hetero_sigma_sha256(sig):
        raise ValueError(f"Embedded sigma_linear SHA-256 mismatch in {path}")
    return art


def build_v8_market_feature_dict(v8_logit: float, market_logit: float, min_gp: float, *, gp_threshold: float = 20.0) -> Dict[str, float]:
    """Assemble the 4 strictly odd fallback GP-step features for regseason_v8_market.json."""
    ie = 1.0 if float(min_gp) <= float(gp_threshold) else 0.0
    il = 1.0 - ie
    return {"v8_logit_early": ie * float(v8_logit), "market_logit_early": ie * float(market_logit), "v8_logit_late": il * float(v8_logit), "market_logit_late": il * float(market_logit)}


def compute_shock_gate_weight(
    z_v8: float, z_mkt: float, min_gp: float, *, spec: Mapping[str, Any],
    month: int = 1, games_rem_min: float = 40.0, total_missing_par: float = 0.0,
) -> Tuple[float, Dict[str, float]]:
    """Pure-stdlib even-symmetric shock & regime gate weight w_v8_eff in [0, 1]."""
    w = float(spec.get("w_internal_early", 0.514)) if float(min_gp) <= float(spec.get("gp_threshold", 20.0)) else float(spec.get("w_internal_late", 0.480))
    eb = float(spec.get("early_boost", 0.0))
    if eb > 0.0 and int(month) in (spec.get("early_boost_months") or ()):
        w = min(float(spec.get("early_w_max", 0.70)), w + eb)
    rem_th, w_apr, rem_frac = float(spec.get("rem_threshold", 8.0)), spec.get("w_apr"), 0.0
    if w_apr is not None and rem_th > 0.0 and float(games_rem_min) < rem_th:
        rem_frac = min(1.0, max(0.0, (rem_th - float(games_rem_min)) / rem_th))
        w = w * (1.0 - rem_frac) + float(w_apr) * rem_frac
    par_th, par_damp, par_gate = float(spec.get("par_threshold", 10.0)), float(spec.get("par_damp", 0.0)), 0.0
    if par_damp > 0.0 and float(total_missing_par) > par_th:
        par_gate = min(1.0, (float(total_missing_par) - par_th) / max(1e-6, float(spec.get("par_ramp_width", 4.0))))
        w = w * (1.0 - par_damp * par_gate)
    delta_z = abs(float(z_v8) - float(z_mkt))
    tau, shock_mult = spec.get("shock_tau"), 1.0
    if tau is not None and float(tau) > 0.0 and math.isfinite(float(tau)):
        shock_mult = math.exp(-((delta_z / float(tau)) ** 2))
        w = w * shock_mult
    w_eff = min(1.0, max(0.0, w))
    return w_eff, {"w_v8_eff": w_eff, "delta_z": delta_z, "shock_mult": shock_mult, "rem_frac": rem_frac, "par_gate": par_gate}


def score_v8_market_shock(
    artifact: ModelArtifact, v8_val: float, market_val: float, min_gp: float, *,
    v8_spread: Optional[float] = None, market_spread: Optional[float] = None,
    month: int = 1, games_rem_min: float = 40.0, total_missing_par: float = 0.0,
    even_features: Optional[Mapping[str, float]] = None, v8_is_logit: bool = False,
    market_is_spread: bool = True, neutral: bool = False,
) -> Tuple[float, float, float, float, Dict[str, float]]:
    """Pure-stdlib scorer for regseason_v8_market.json -> (prob_home, spread_home, sigma_i, z_blend, gate_info)."""
    meta = artifact.metadata if isinstance(artifact.metadata, Mapping) else {}
    spec, gp_spec = meta.get("shock_gate_spec"), meta.get("gp_stack_spec", {})
    ps = float((spec or gp_spec).get("market_spread_probit_scale", 12.327625))
    ls = float((spec or gp_spec).get("link_scale_s", 7.223012))
    z_v8 = float(v8_val) if v8_is_logit else _scalar_logit(float(v8_val))
    z_mkt = _scalar_spread_to_market_logit(float(market_val), ps) if market_is_spread else _scalar_logit(float(market_val))
    sp_mkt = float(market_spread) if market_spread is not None else (float(market_val) if market_is_spread else None)

    if isinstance(spec, Mapping):
        w_eff, ginfo = compute_shock_gate_weight(z_v8, z_mkt, min_gp, spec=spec, month=month, games_rem_min=games_rem_min, total_missing_par=total_missing_par)
        z_b = w_eff * z_v8 + (1.0 - w_eff) * z_mkt
        sp_b = (w_eff * float(v8_spread) + (1.0 - w_eff) * sp_mkt) if (v8_spread is not None and sp_mkt is not None) else (z_b * ls)
        sig_c = float(artifact.sigma_margin)
    else:
        gp_th = float(gp_spec.get("gp_threshold", 20.0))
        z_b, sp_b, sig_c, _, _ = score_pure_json_artifact(artifact, build_v8_market_feature_dict(z_v8, z_mkt, min_gp, gp_threshold=gp_th), neutral=neutral)
        w0 = float(gp_spec.get("w_internal_early", 0.49) if min_gp <= gp_th else gp_spec.get("w_internal_late", 0.43))
        ginfo = {"w_v8_eff": w0, "delta_z": abs(z_v8 - z_mkt), "shock_mult": 1.0, "rem_frac": 0.0, "par_gate": 0.0}

    sig_spec = meta.get("sigma_linear")
    sigma_i = eval_hetero_sigma(sig_spec, even_features, neutral=neutral) if (isinstance(sig_spec, Mapping) and even_features is not None) else sig_c
    return apply_link(z_b, artifact.link), sp_b, sigma_i, z_b, ginfo


def _check_tier_rule_v8(
    spec: Mapping[str, Any], *, conf: float, stint_ok: bool, darko_ok: bool, ff_ok: bool,
    mkt_ok: bool, b2b_trap: bool, deep_bench_stack: bool, clinched_lock_trap: bool,
    shock_disagree_trap: bool, total_missing_par: float, sigma_ratio: float,
) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    min_c = float(spec.get("min_conf", 0.5))
    if spec.get("low_sigma_thresh") is not None and sigma_ratio <= float(spec["low_sigma_thresh"]):
        min_c -= float(spec.get("low_sigma_boost", 0.0))
    if conf < min_c:
        return False, reasons
    checks = (
        (spec.get("require_market_agree") and not mkt_ok, "model_market_disagree"),
        (spec.get("require_stint_rapm_agree") and not stint_ok, "stint_rapm_disagrees"),
        (spec.get("require_darko_agree") and not darko_ok, "darko_240_disagrees"),
        (spec.get("require_ff_skill_agree") and not ff_ok, "ff_skill_disagrees"),
        (spec.get("forbid_b2b_trap") and b2b_trap, "b2b_trap"),
        (spec.get("forbid_b2b_trap_below_conf") is not None and b2b_trap and conf < float(spec["forbid_b2b_trap_below_conf"]), "b2b_soft_trap"),
        (spec.get("forbid_deep_bench_stack") and deep_bench_stack, "deep_bench_stack_trap"),
        (spec.get("forbid_clinched_seed_lock") and clinched_lock_trap, "clinched_seed_lock_trap"),
        (spec.get("forbid_shock_disagree") and shock_disagree_trap, "shock_disagree_trap"),
        (spec.get("max_total_missing_par") is not None and total_missing_par > float(spec["max_total_missing_par"]), "injury_chaos_trap"),
        (spec.get("max_sigma_ratio") is not None and sigma_ratio > float(spec["max_sigma_ratio"]), "high_sigma_shootout_cap"),
    )
    reasons = [tag for cond, tag in checks if cond]
    return (not reasons), reasons


def evaluate_decision_tier_v8(
    p_v8: float, *, p_mkt: Optional[float] = None, p_hybrid: Optional[float] = None,
    sigma_i: Optional[float] = None, sigma_base: float = 13.7577, expert_std_spread: float = 0.0,
    stint_rapm_diff: float = 0.0, darko_240_net_diff: float = 0.0, ff_skill_mov_diff: float = 0.0,
    repl_savings_diff: float = 0.0, star_out_b2b_stack: float = 0.0, b2b_diff: float = 0.0,
    total_missing_par: float = 0.0, clinched_seed_lock_diff: float = 0.0,
    rules: Optional[Mapping[str, Any]] = None, track: str = "auto",
) -> Dict[str, Any]:
    """Pure-stdlib Decision-Tree v3 (HoopsLab v8) tier evaluator with clinched-lock & shock guards."""
    use_mkt = (track == "market_aware") or (track == "auto" and p_mkt is not None)
    track_key = "market_aware" if use_mkt else "pure_fundamental"
    p8_c = max(1e-6, min(1.0 - 1e-6, float(p_v8)))
    if use_mkt:
        pm_c: Optional[float] = max(1e-6, min(1.0 - 1e-6, float(p_mkt if p_mkt is not None else p8_c)))
        p_main = max(1e-6, min(1.0 - 1e-6, float(p_hybrid if p_hybrid is not None else 0.45 * p8_c + 0.55 * pm_c)))
    else:
        pm_c, p_main = None, p8_c

    pick_h = p_main >= 0.5
    sgn, conf_main = (1.0 if pick_h else -1.0), (p_main if pick_h else 1.0 - p_main)
    conf_v8, mkt_ok = (p8_c if p8_c >= 0.5 else 1.0 - p8_c), (((p8_c >= 0.5) == (pm_c >= 0.5)) if pm_c is not None else True)
    abs_gap, shock_dis = (abs(p8_c - pm_c) if pm_c is not None else 0.0), ((abs(p8_c - pm_c) >= 0.12) if pm_c is not None else False)
    sbase, s_val = max(1.0, float(sigma_base)), float(sigma_i) if sigma_i is not None else max(1.0, float(sigma_base))
    srat, conf_sig = s_val / sbase, _scalar_conf_sigma(p_main, s_val / sbase, gamma=0.5)
    stint_ok, darko_ok, ff_ok = (sgn * float(stint_rapm_diff)) > 0.0, (sgn * float(darko_240_net_diff)) > 0.0, (sgn * float(ff_skill_mov_diff)) > 0.0
    b2b_trap, opp_repl = (sgn * float(b2b_diff)) > 0.5, -sgn * float(repl_savings_diff)
    deep_bench, csl_trap, miss_par = (opp_repl >= 1.5 and max(0.0, float(star_out_b2b_stack)) >= 4.0), ((sgn * float(clinched_seed_lock_diff)) > 0.25), max(0.0, float(total_missing_par))

    v8_cfg = (rules or {}).get("v8_tracks", {}).get(track_key, {}) if rules else {}
    tier_specs, tree_node = (v8_cfg.get("tiers") or (DEFAULT_TRACK_B_V8_TIERS if use_mkt else DEFAULT_TRACK_A_V8_TIERS)), v8_cfg.get("decision_tree")
    tree_out = eval_json_decision_tree(tree_node, {"conf_sigma": conf_sig, "conf_main": conf_main, "sigma_ratio": srat, "expert_std_spread": max(0.0, float(expert_std_spread)), "ff_skill_agrees": float(ff_ok), "darko_agrees": float(darko_ok), "b2b_trap": float(b2b_trap), "total_missing_par": miss_par, "opp_repl_savings": opp_repl, "clinched_seed_lock_trap": float(csl_trap), "model_market_agree": float(mkt_ok), "abs_v8_mkt_gap": abs_gap}) if isinstance(tree_node, Mapping) else None

    matched, downgrades = "PASS", []
    for tname in ("ULTRA_90", "LOCK_85", "TRUST_80", "STRONG_74", "LEAN_66"):
        spec = tier_specs.get(tname)
        if not spec:
            continue
        ok, reasons = _check_tier_rule_v8(spec, conf=conf_main, stint_ok=stint_ok, darko_ok=darko_ok, ff_ok=ff_ok, mkt_ok=mkt_ok, b2b_trap=b2b_trap, deep_bench_stack=deep_bench, clinched_lock_trap=csl_trap, shock_disagree_trap=shock_dis, total_missing_par=miss_par, sigma_ratio=srat)
        if ok:
            matched = tname
            break
        downgrades.extend(f"{tname}:{r}" for r in reasons if f"{tname}:{r}" not in downgrades)

    return {
        "track": track_key, "tier": matched, "pick_side": "home" if pick_h else "away",
        "win_prob_pick": round(conf_main, 6), "conf_v8": round(conf_v8, 6), "conf_sigma": round(conf_sig, 6),
        "sigma_i": round(s_val, 4), "sigma_ratio": round(srat, 5), "abs_v8_mkt_gap": round(abs_gap, 6),
        "tree_p_correct": round(tree_out["p_correct"], 6) if tree_out is not None else None,
        "tree_leaf_id": tree_out["leaf_id"] if tree_out is not None else None, "tree_path": tree_out["path"] if tree_out is not None else [],
        "guards": {"stint_rapm_agrees": stint_ok, "darko_240_agrees": darko_ok, "ff_skill_agrees": ff_ok, "model_market_agree": mkt_ok, "b2b_trap": b2b_trap, "deep_bench_stack_trap": deep_bench, "clinched_seed_lock_trap": csl_trap, "shock_disagree_trap": shock_dis, "injury_chaos_trap": miss_par > 16.0, "high_sigma_shootout_cap": srat > 1.055, "low_sigma_boost_active": srat <= 0.96},
        "downgrade_reasons": downgrades,
    }


def _write_json_atomic(payload: Any, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def _save_model_artifact(artifact: ModelArtifact, dest: Path) -> Path:
    return _write_json_atomic(artifact.model_copy(update={"sha256": compute_artifact_sha256(artifact)}).model_dump(mode="json"), dest)


def _split_defs(oof: "pd.DataFrame", *, matrix_names: bool = False) -> Tuple[Tuple[str, Any], ...]:
    s = oof["season"]
    if matrix_names:
        return (("season_2025", s == 2025), ("season_2026", s == 2026), ("season_2027", s == 2027), ("combined_2025_2027", s.isin([2025, 2026, 2027])), ("cv_2021_2025", s.isin(CV_SEASONS)), ("pooled_2021_2027", s.isin([2021, 2022, 2023, 2024, 2025, 2026, 2027])))
    return (("cv_2021_2025", s.isin(CV_SEASONS)), ("val_2025", s == 2025), ("holdout_2026", s == 2026), ("forward_2027", s == 2027), ("combined_2025_2027", s.isin([2025, 2026, 2027])), ("pooled_2021_2027", s.isin([2021, 2022, 2023, 2024, 2025, 2026, 2027])))


def verify_v8_market_pure_json_subprocess_isolation(
    mkt_path: Path = DEFAULT_V8_MARKET_PATH, dt_path: Path = DEFAULT_DECISION_RULES_PATH,
) -> Dict[str, Any]:
    """Fresh subprocess proving ZERO ML/numpy/scipy/pandas/pickle imports for v8_market & DT v3."""
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.inference import verify_artifact_sha256
from ml.hetero_sigma import build_even_volatility_features, verify_hetero_sigma_sha256
from ml.decision_rules import load_decision_rules, verify_decision_rules_sha256
from ml.v8_market_shock import load_v8_market_artifact, score_v8_market_shock, evaluate_decision_tier_v8

am, dt = load_v8_market_artifact({str(mkt_path)!r}), load_decision_rules({str(dt_path)!r})
assert verify_artifact_sha256(am) and verify_hetero_sigma_sha256(am.metadata['sigma_linear']) and verify_decision_rules_sha256(dt)
ev_ab = build_even_volatility_features(home_pace=101.0, away_pace=97.5, home_three_rate=0.41, away_three_rate=0.35, home_missing_par=5.0, away_missing_par=1.5, home_b2b=1.0, away_b2b=0.0, min_gp=18.0, mu_pred=5.0, altitude_shock=1.0, neutral=True)
ev_ba = build_even_volatility_features(home_pace=97.5, away_pace=101.0, home_three_rate=0.35, away_three_rate=0.41, home_missing_par=1.5, away_missing_par=5.0, home_b2b=0.0, away_b2b=1.0, min_gp=18.0, mu_pred=-5.0, altitude_shock=1.0, neutral=True)
p1, s1, sg1, z1, g1 = score_v8_market_shock(am, 1.1, 4.5, 14.0, v8_spread=7.9, market_spread=4.5, month=11, games_rem_min=5.0, total_missing_par=12.5, even_features=ev_ab, v8_is_logit=True, market_is_spread=True, neutral=True)
p2, s2, sg2, z2, g2 = score_v8_market_shock(am, -1.1, -4.5, 14.0, v8_spread=-7.9, market_spread=-4.5, month=11, games_rem_min=5.0, total_missing_par=12.5, even_features=ev_ba, v8_is_logit=True, market_is_spread=True, neutral=True)
assert abs((p1 + p2) - 1.0) <= 1e-12 and abs(s1 + s2) <= 1e-12 and abs(z1 + z2) <= 1e-12 and abs(sg1 - sg2) <= 1e-12 and abs(g1['w_v8_eff'] - g2['w_v8_eff']) <= 1e-12
assert evaluate_decision_tier_v8(0.87, p_mkt=0.84, p_hybrid=0.86, sigma_i=13.4, sigma_base=13.76, stint_rapm_diff=3.0, darko_240_net_diff=4.0, ff_skill_mov_diff=3.5, rules=dt, track='market_aware')['tier'] == 'ULTRA_90'
banned = [m for m in ('numpy', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle', 'pandas') if m in sys.modules]
assert not banned, f'Forbidden imports loaded: {{banned}}'
print('ISOLATED_PURE_JSON_V8_MARKET_OK')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"v8_market subprocess isolation failed:\n{proc.stdout}\n{proc.stderr}")
    return {"passed": "ISOLATED_PURE_JSON_V8_MARKET_OK" in proc.stdout, "banned_imports_count": 0}


# ---------------------------------------------------------------------------
# Strictly-CV Shock-Gate Fitting, Ablations, DT v3 & Backtest Matrix Refresh
# ---------------------------------------------------------------------------


def _vec_shock_weight(
    we: float, wl: float, gp: "np.ndarray", dz: "np.ndarray", rem: "np.ndarray", mo: "np.ndarray", par: "np.ndarray", *,
    gp_threshold: float = 20.0, use_shock: bool = True, shock_tau: float = 2.5,
    use_april_early: bool = True, early_boost: float = 0.15, early_mode: str = "oct_nov", early_w_max: float = 0.70,
    rem_threshold: float = 8.0, w_apr: Optional[float] = 0.15, apr_mode: str = "rem8_smooth",
    use_par: bool = True, par_threshold: float = 10.0, par_ramp_width: float = 4.0, par_damp: float = 0.15,
) -> "np.ndarray":
    import numpy as np

    w = np.where(gp <= gp_threshold, we, wl).astype(np.float64)
    if use_april_early:
        if early_boost > 0.0:
            em = np.isin(mo, [10, 11]) if early_mode == "oct_nov" else (gp <= gp_threshold)
            w = np.where(em, np.minimum(early_w_max, w + early_boost), w)
        if w_apr is not None:
            if apr_mode == "rem8_smooth":
                frac = np.clip((rem_threshold - rem) / max(1e-6, rem_threshold), 0.0, 1.0)
                w = w * (1.0 - frac) + float(w_apr) * frac
            elif apr_mode == "rem8_step":
                w = np.where(rem <= rem_threshold, float(w_apr), w)
            elif apr_mode == "month4":
                w = np.where(mo == 4, float(w_apr), w)
    if use_par and par_damp > 0.0:
        w = w * (1.0 - par_damp * np.clip((par - par_threshold) / max(1e-6, par_ramp_width), 0.0, 1.0))
    if use_shock and math.isfinite(shock_tau) and shock_tau > 0.0:
        w = w * np.exp(-((dz / shock_tau) ** 2))
    return np.clip(w, 0.0, 1.0)


def _fit_shock_base_weights(
    z8: "np.ndarray", zm: "np.ndarray", y: "np.ndarray", gp: "np.ndarray", rem: "np.ndarray", mo: "np.ndarray", par: "np.ndarray", *,
    diff_reg: float = 0.005, w_early_cap: float = 0.60, w_late_cap: float = 0.48, **gate_kw: Any,
) -> Tuple[float, float]:
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    dz = np.abs(z8 - zm)

    def _loss(pv: np.ndarray) -> float:
        we, wl = float(pv[0]), float(pv[1])
        w = _vec_shock_weight(we, wl, gp, dz, rem, mo, par, **gate_kw)
        p = np.clip(expit(np.clip(w * z8 + (1.0 - w) * zm, -30.0, 30.0)), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)) + diff_reg * ((we - wl) ** 2))

    res = minimize(_loss, np.array([min(0.49, w_early_cap), min(0.43, w_late_cap)]), method="L-BFGS-B", bounds=[(0.0, w_early_cap), (0.0, w_late_cap)])
    return float(np.clip(res.x[0], 0.0, w_early_cap)), float(np.clip(res.x[1], 0.0, w_late_cap))


def _nested_loso_cv_predict(
    df_cv: "pd.DataFrame", *, diff_reg: float = 0.005, w_early_cap: float = 0.60, w_late_cap: float = 0.48, **gate_kw: Any
) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray", Tuple[float, float], Dict[str, Dict[str, float]]]:
    import numpy as np
    from scipy.special import expit

    y, yrs = df_cv["home_win"].to_numpy(float), df_cv["season"].to_numpy(int)
    z8, s8, zm, sm = df_cv["z_v8"].to_numpy(float), df_cv["mu_v8"].to_numpy(float), df_cv["z_mkt"].to_numpy(float), df_cv["vegas_spread"].to_numpy(float)
    gp, rem, mo, par = df_cv["min_gp"].to_numpy(float), df_cv["games_rem_min"].to_numpy(float), df_cv["month"].to_numpy(int), df_cv["total_missing_par"].to_numpy(float)
    dz = np.abs(z8 - zm)

    z_out, s_out, fp = np.zeros_like(y), np.zeros_like(y), {}
    for yr in CV_SEASONS:
        tr, va = yrs != yr, yrs == yr
        we, wl = _fit_shock_base_weights(z8[tr], zm[tr], y[tr], gp[tr], rem[tr], mo[tr], par[tr], diff_reg=diff_reg, w_early_cap=w_early_cap, w_late_cap=w_late_cap, **gate_kw)
        fp[str(yr)] = {"w_internal_early": round(we, 6), "w_internal_late": round(wl, 6)}
        wv = _vec_shock_weight(we, wl, gp[va], dz[va], rem[va], mo[va], par[va], **gate_kw)
        z_out[va], s_out[va] = wv * z8[va] + (1.0 - wv) * zm[va], wv * s8[va] + (1.0 - wv) * sm[va]
    w_lock = _fit_shock_base_weights(z8, zm, y, gp, rem, mo, par, diff_reg=diff_reg, w_early_cap=w_early_cap, w_late_cap=w_late_cap, **gate_kw)
    return expit(z_out), s_out, z_out, w_lock, fp


def _ats_block(margin: "np.ndarray", sp_pred: "np.ndarray", sp_vg: "np.ndarray") -> Dict[str, Any]:
    import numpy as np

    valid = (~np.isnan(sp_pred)) & (~np.isnan(sp_vg))
    m, sp, vg = margin[valid], sp_pred[valid], sp_vg[valid]
    out: Dict[str, Any] = {}
    for thresh, key in ((0.0, "all_edges"), (1.0, "edge_ge_1pt"), (2.0, "edge_ge_2pt"), (3.0, "edge_ge_3pt")):
        edge = sp - vg
        act = (np.abs(edge) > 0.0) if thresh == 0.0 else (np.abs(edge) >= thresh)
        if not np.any(act):
            out[key] = {"wins": 0, "losses": 0, "pushes": 0, "n_bets": 0, "win_pct": 0.0}
            continue
        diff, bh = m[act] - vg[act], edge[act] > 0.0
        pushes = int(np.sum(np.abs(diff) < 1e-9))
        wins = int(np.sum((bh & (diff > 1e-9)) | ((~bh) & (diff < -1e-9))))
        losses = int(np.sum(act)) - wins - pushes
        out[key] = {"wins": wins, "losses": losses, "pushes": pushes, "n_bets": wins + losses, "win_pct": round(100.0 * wins / max(1, wins + losses), 2)}
    return out


def _flip_record(y: "np.ndarray", p_cand: "np.ndarray", p_ref: "np.ndarray") -> Dict[str, Any]:
    import numpy as np

    yi, pc, pr = (y >= 0.5), (p_cand >= 0.5), (p_ref >= 0.5)
    fl = pc != pr
    nf, cw = int(np.sum(fl)), int(np.sum(pc[fl] == yi[fl]))
    return {"n_flips": nf, "cand_wins": cw, "ref_wins": nf - cw, "net_games": 2 * cw - nf, "cand_win_pct": round(100.0 * cw / max(1, nf), 2)}


def _rich_market_eval(
    sub: "pd.DataFrame", p_cand: "np.ndarray", s_cand: "np.ndarray", *,
    p_v7m: "np.ndarray", s_v7m: "np.ndarray", p_b0: Optional["np.ndarray"] = None,
) -> Dict[str, Any]:
    import numpy as np
    from ml.v6_experts import compute_metrics_with_auc

    pm, sm = sub["p_mkt"].to_numpy(float), sub["vegas_spread"].to_numpy(float)
    vm = (~np.isnan(pm)) & (~np.isnan(p_cand)) & (~np.isnan(s_cand))
    y, m = sub["home_win"].to_numpy(float)[vm], sub["margin_home"].to_numpy(float)[vm]
    pc, sc, pv7, sv7, pvg, svg = p_cand[vm], s_cand[vm], p_v7m[vm], s_v7m[vm], pm[vm], sm[vm]
    p8 = sub["p_v8"].to_numpy(float)[vm]
    elo_ll = compute_metrics_with_auc(y, sub["elo_prob_home"].to_numpy(float)[vm])["log_loss"]

    mc = compute_metrics_with_auc(y, pc, margin_true=m, spread_pred=sc, bench_log_loss=elo_ll)
    m7 = compute_metrics_with_auc(y, pv7, margin_true=m, spread_pred=sv7, bench_log_loss=elo_ll)
    mv = compute_metrics_with_auc(y, pvg, margin_true=m, spread_pred=svg, bench_log_loss=elo_ll)
    gc, g7, gv, n = int(np.sum((pc >= 0.5) == (y >= 0.5))), int(np.sum((pv7 >= 0.5) == (y >= 0.5))), int(np.sum((pvg >= 0.5) == (y >= 0.5))), int(len(y))

    rem, mo, par = sub["games_rem_min"].to_numpy(float)[vm], sub["month"].to_numpy(int)[vm], sub["total_missing_par"].to_numpy(float)[vm]
    slices: Dict[str, Any] = {}
    for sn, smk in (("shock_ge_12pp", np.abs(p8 - pvg) >= 0.12), ("april_rem_le_8", rem <= 8.0), ("april_month_4", mo == 4), ("november_oct_nov", np.isin(mo, [10, 11])), ("high_par_ge_10", par >= 10.0)):
        ns = int(np.sum(smk))
        if ns < 5:
            slices[sn] = {"n_games": ns}
            continue
        llc, ll7, llv, ll8 = (compute_metrics_with_auc(y[smk], arr[smk])["log_loss"] for arr in (pc, pv7, pvg, p8))
        slices[sn] = {"n_games": ns, "cand_log_loss": llc, "v7_market_log_loss": ll7, "vegas_log_loss": llv, "v8_pure_log_loss": ll8, "delta_bps_vs_vegas": round((llc - llv) * 1e4, 2), "delta_bps_vs_v7_market": round((llc - ll7) * 1e4, 2), "v8_pure_vs_vegas_bps": round((ll8 - llv) * 1e4, 2), "cand_correct": int(np.sum((pc[smk] >= 0.5) == (y[smk] >= 0.5))), "vegas_correct": int(np.sum((pvg[smk] >= 0.5) == (y[smk] >= 0.5)))}

    out: Dict[str, Any] = {
        **mc, "correct": gc, "total": n, "record": f"{gc}/{n}", "accuracy_pct": round(100.0 * gc / max(1, n), 3),
        "delta_games_vs_v7_market": gc - g7, "delta_games_vs_vegas": gc - gv,
        "delta_ll_bps_vs_v7_market": round((mc["log_loss"] - m7["log_loss"]) * 1e4, 2), "delta_ll_bps_vs_vegas": round((mc["log_loss"] - mv["log_loss"]) * 1e4, 2),
        "delta_brier_bps_vs_vegas": round((mc["brier"] - mv["brier"]) * 1e4, 2),
        "delta_mae_vs_v7_market": round(mc["margin_mae"] - m7["margin_mae"], 4), "delta_rmse_vs_v7_market": round(mc["margin_rmse"] - m7["margin_rmse"], 4),
        "delta_mae_vs_vegas": round(mc["margin_mae"] - mv["margin_mae"], 4), "delta_rmse_vs_vegas": round(mc["margin_rmse"] - mv["margin_rmse"], 4),
        "flips_vs_v7_market": _flip_record(y, pc, pv7), "flips_vs_vegas": _flip_record(y, pc, pvg), "ats_vs_vegas": _ats_block(m, sc, svg), "slices": slices,
    }
    if p_b0 is not None:
        pb0 = p_b0[vm]
        out.update({"delta_ll_bps_vs_v8_market_base": round((mc["log_loss"] - compute_metrics_with_auc(y, pb0)["log_loss"]) * 1e4, 2), "delta_games_vs_v8_market_base": gc - int(np.sum((pb0 >= 0.5) == (y >= 0.5))), "flips_vs_v8_market_base": _flip_record(y, pc, pb0)})
    return out


def _flat_metrics(d: Mapping[str, Any]) -> Dict[str, float]:
    out = {k: float(v) for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    ats2 = d.get("ats_vs_vegas", {}).get("edge_ge_2pt") if isinstance(d.get("ats_vs_vegas"), Mapping) else None
    if isinstance(ats2, Mapping) and ats2.get("win_pct") is not None:
        out["ats_edge_2pt_win_pct"] = float(ats2["win_pct"])
    return out


def _run_cv_grids_and_powerset(df_cv: "pd.DataFrame", p_v7m_cv: "np.ndarray", s_v7m_cv: "np.ndarray") -> Dict[str, Any]:
    """Strictly 2021-2025 CV Baseline #0, Solo Adds A/B/C grids & exact 2^3=8 power-set."""
    from ml.v6_experts import compute_metrics_with_auc

    y, yrs = df_cv["home_win"].to_numpy(float), df_cv["season"].to_numpy(int)
    p_b0, s_b0, _, w_b0, fp_b0 = _nested_loso_cv_predict(df_cv, diff_reg=0.005, w_early_cap=1.0, w_late_cap=1.0, use_shock=False, use_april_early=False, use_par=False)
    b0_yr_ll = {yr: compute_metrics_with_auc(y[yrs == yr], p_b0[yrs == yr])["log_loss"] for yr in CV_SEASONS}

    def _summ(label: str, pc: "np.ndarray", sc: "np.ndarray", wl: Tuple[float, float]) -> Dict[str, Any]:
        ev = _rich_market_eval(df_cv, pc, sc, p_v7m=p_v7m_cv, s_v7m=s_v7m_cv, p_b0=p_b0)
        won = sum(compute_metrics_with_auc(y[yrs == yr], pc[yrs == yr])["log_loss"] < b0_yr_ll[yr] for yr in CV_SEASONS)
        return {"label": label, "w_locked_early": round(wl[0], 6), "w_locked_late": round(wl[1], 6), "cv_seasons_won_vs_base0": f"{won}/5", **ev}

    base0 = {**_summ("baseline_0_gp20_v8_market", p_b0, s_b0, w_b0), "nested_loso_fold_params": fp_b0}
    solo_a: List[Dict[str, Any]] = []
    for tau in (0.35, 0.50, 0.70, 1.00, 1.40, 2.00, 2.50, float("inf")):
        pc, sc, _, wl, _ = _nested_loso_cv_predict(df_cv, use_shock=math.isfinite(tau), shock_tau=tau, use_april_early=False, use_par=False)
        solo_a.append({"shock_tau": ("inf" if not math.isfinite(tau) else tau), **_summ(f"solo_A_tau_{tau}", pc, sc, wl)})
    solo_b: List[Dict[str, Any]] = []
    for apr_mode in ("rem8_smooth", "rem8_step", "month4"):
        for w_apr in (0.05, 0.15, 0.25):
            pc, sc, _, wl, _ = _nested_loso_cv_predict(df_cv, use_shock=False, use_april_early=True, early_boost=0.0, apr_mode=apr_mode, w_apr=w_apr, use_par=False)
            solo_b.append({"apr_mode": apr_mode, "w_apr": w_apr, "early_boost": 0.0, **_summ(f"solo_B_{apr_mode}_wapr_{w_apr}", pc, sc, wl)})
    for emode in ("gp20", "oct_nov"):
        for eb in (0.05, 0.10, 0.15):
            pc, sc, _, wl, _ = _nested_loso_cv_predict(df_cv, use_shock=False, use_april_early=True, early_boost=eb, early_mode=emode, w_apr=None, use_par=False)
            solo_b.append({"apr_mode": "none", "w_apr": None, "early_mode": emode, "early_boost": eb, **_summ(f"solo_B_early_{emode}_+{eb:.2f}", pc, sc, wl)})
    solo_c = [{"par_damp": pdamp, **_summ(f"solo_C_par_damp_{pdamp:.2f}", *r[:2], r[3])} for pdamp in (0.0, 0.15, 0.30, 0.50) for r in (_nested_loso_cv_predict(df_cv, use_shock=False, use_april_early=False, use_par=(pdamp > 0.0), par_damp=pdamp),)]

    cfg, powerset = LOCKED_SHOCK_GATE_CFG, []
    for a, b, c in itertools.product((0, 1), repeat=3):
        name = "+".join([t for fl, t in ((a, "A_shock"), (b, "B_april_early"), (c, "C_par")) if fl]) or "Base_0_gp20"
        caps = (1.0, 1.0) if (a == b == c == 0) else (cfg["w_early_cap"], cfg["w_late_cap"])
        pc, sc, _, wl, fp = _nested_loso_cv_predict(df_cv, diff_reg=cfg["diff_reg"], w_early_cap=caps[0], w_late_cap=caps[1], use_shock=bool(a), shock_tau=cfg["shock_tau"], use_april_early=bool(b), early_boost=cfg["early_boost"], early_mode="oct_nov", early_w_max=cfg["early_w_max"], rem_threshold=cfg["rem_threshold"], w_apr=cfg["w_apr"], use_par=bool(c), par_threshold=cfg["par_threshold"], par_ramp_width=cfg["par_ramp_width"], par_damp=cfg["par_damp"])
        row = {"subset": name, "A_shock": a, "B_april_early": b, "C_par": c, **_summ(name, pc, sc, wl)}
        if a == b == c == 1:
            row["nested_loso_fold_params"] = fp
        powerset.append(row)
    powerset.sort(key=lambda r: r["log_loss"])
    return {"baseline_0_v8_market_gp20": base0, "solo_add_A_shock_tau_cv": solo_a, "solo_add_B_april_early_cv": solo_b, "solo_add_C_par_gate_cv": solo_c, "powerset_2x3_cv_2021_2025": powerset}


def _evaluate_market_edge_pockets(oof: "pd.DataFrame") -> Dict[str, Any]:
    """Measure +EV market-edge pockets (v8 vs Vegas closing implied prob) across all OOT splits."""
    import numpy as np

    regimes = (("nov_jan_healthy_par_lt_8", lambda d: d["month"].isin([11, 12, 1]) & (d["total_missing_par"] < 8.0)), ("nov_jan_healthy_par_lt_10", lambda d: d["month"].isin([11, 12, 1]) & (d["total_missing_par"] < 10.0)), ("oct_nov_healthy_par_lt_10", lambda d: d["month"].isin([10, 11]) & (d["total_missing_par"] < 10.0)), ("non_april_healthy_par_lt_10", lambda d: (d["games_rem_min"] > 8.0) & (d["total_missing_par"] < 10.0)))
    out: Dict[str, Any] = {}
    for sn, smk in _split_defs(oof):
        sub = oof[smk & oof["p_mkt"].notna()].reset_index(drop=True)
        y, p8, pm = sub["home_win"].to_numpy(float) >= 0.5, sub["p_v8"].to_numpy(float), sub["p_mkt"].to_numpy(float)
        edge_h, s_out = p8 - pm, {}
        for rn, rfn in regimes:
            rmk, r_out = rfn(sub).to_numpy(bool), {}
            for th, tk in ((0.04, "edge_ge_4pp"), (0.06, "edge_ge_6pp"), (0.08, "edge_ge_8pp")):
                mk = rmk & (np.abs(edge_h) >= th)
                n = int(np.sum(mk))
                if not n:
                    r_out[tk] = {"n_games": 0}
                    continue
                bh = edge_h[mk] > 0.0
                won, vg_imp, v8_imp = np.where(bh, y[mk], ~y[mk]), np.where(bh, pm[mk], 1.0 - pm[mk]), np.where(bh, p8[mk], 1.0 - p8[mk])
                wr, vgp = 100.0 * float(np.mean(won)), 100.0 * float(np.mean(vg_imp))
                r_out[tk] = {"n_games": n, "wins": int(np.sum(won)), "win_rate_pct": round(wr, 2), "vegas_implied_pct": round(vgp, 2), "v8_avg_prob_pct": round(100.0 * float(np.mean(v8_imp)), 2), "edge_vs_vegas_pp": round(wr - vgp, 2), "fair_ev_roi_pct": round(100.0 * float(np.mean(won / np.clip(vg_imp, 0.05, 0.95) - 1.0)), 2)}
            s_out[rn] = r_out
        out[sn] = s_out
    return out


def _extract_v8_tree_matrix(df: "pd.DataFrame", *, use_market: bool) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
    import numpy as np

    p8, pm, ph, srat = df["p_v8"].to_numpy(float), df["p_mkt"].to_numpy(float), df["p_v8_mkt"].to_numpy(float), df["sigma_ratio_v8"].to_numpy(float)
    p_m = ph if use_market else p8
    valid = (~np.isnan(p_m)) & ((~np.isnan(pm)) if use_market else np.ones(len(df), dtype=bool))
    pick_h = p_m >= 0.5
    sgn, conf_m = np.where(pick_h, 1.0, -1.0), np.where(pick_h, p_m, 1.0 - p_m)
    conf_sig = np.array([_scalar_conf_sigma(float(p_m[i]), float(srat[i]), 0.5) if valid[i] else 0.5 for i in range(len(df))], dtype=np.float64)
    cols = [
        conf_sig, conf_m, srat, df["expert_std_spread"].to_numpy(float),
        (sgn * df["ff_asym_skill_mov_diff"].to_numpy(float) > 0.0).astype(float),
        (sgn * df["darko_240_net_diff"].to_numpy(float) > 0.0).astype(float),
        (sgn * df["b2b_diff"].to_numpy(float) > 0.5).astype(float), df["total_missing_par"].to_numpy(float),
        -sgn * df["repl_savings_shrunk_damped_diff"].to_numpy(float), (sgn * df["clinched_seed_lock_diff"].to_numpy(float) > 0.25).astype(float),
    ]
    if use_market:
        cols.extend([((p8 >= 0.5) == (pm >= 0.5)).astype(float), np.abs(p8 - pm)])
    return np.column_stack(cols), (pick_h == (df["home_win"].to_numpy(float) >= 0.5)).astype(int), valid


def _eval_dt_v8_on_split(rules: Mapping[str, Any], df: "pd.DataFrame", *, track: str) -> Dict[str, Any]:
    import numpy as np

    n, use_mkt = len(df), (track == "market_aware")
    p8, pm, ph, y = df["p_v8"].to_numpy(float), df["p_mkt"].to_numpy(float), df["p_v8_mkt"].to_numpy(float), df["home_win"].to_numpy(float)
    valid = (~np.isnan(pm) & ~np.isnan(ph)) if use_mkt else np.ones(n, dtype=bool)
    c = {k: df[k].to_numpy(float) for k in ("stint_rapm_diff", "darko_240_net_diff", "ff_asym_skill_mov_diff", "repl_savings_shrunk_damped_diff", "star_out_b2b_stack", "b2b_diff", "total_missing_par", "sigma_v8", "sigma_base_v8", "expert_std_spread", "clinched_seed_lock_diff")}
    tiers, cors, tps = [], np.zeros(n), np.full(n, 0.5)
    for i in range(n):
        if not valid[i]:
            tiers.append("PASS")
            continue
        ev = evaluate_decision_tier_v8(float(p8[i]), p_mkt=float(pm[i]) if use_mkt else None, p_hybrid=float(ph[i]) if use_mkt else None, sigma_i=float(c["sigma_v8"][i]), sigma_base=float(c["sigma_base_v8"][i]), expert_std_spread=float(c["expert_std_spread"][i]), stint_rapm_diff=float(c["stint_rapm_diff"][i]), darko_240_net_diff=float(c["darko_240_net_diff"][i]), ff_skill_mov_diff=float(c["ff_asym_skill_mov_diff"][i]), repl_savings_diff=float(c["repl_savings_shrunk_damped_diff"][i]), star_out_b2b_stack=float(c["star_out_b2b_stack"][i]), b2b_diff=float(c["b2b_diff"][i]), total_missing_par=float(c["total_missing_par"][i]), clinched_seed_lock_diff=float(c["clinched_seed_lock_diff"][i]), rules=rules, track=track)
        tiers.append(ev["tier"])
        cors[i] = float((ev["pick_side"] == "home") == (y[i] >= 0.5))
        tps[i] = float(ev["tree_p_correct"] if ev["tree_p_correct"] is not None else 0.5)

    idx = np.where(valid)[0]
    nv, ta, ca, tpa = int(len(idx)), np.array([tiers[i] for i in idx]), cors[idx], tps[idx]
    _st = lambda m: {"n_games": int(np.sum(m)), "correct": int(np.sum(ca[m])) if np.any(m) else 0, "coverage_pct": round(100.0 * int(np.sum(m)) / max(1, nv), 2), "accuracy_pct": round(100.0 * float(np.mean(ca[m])), 2) if np.any(m) else 0.0}
    return {
        "n_valid": nv,
        "cumulative_tiers": {"ULTRA_90": _st(ta == "ULTRA_90"), "LOCK_85": _st(np.isin(ta, ["ULTRA_90", "LOCK_85"])), "TRUST_80_plus": _st(np.isin(ta, ["ULTRA_90", "LOCK_85", "TRUST_80"])), "STRONG_74_plus": _st(np.isin(ta, ["ULTRA_90", "LOCK_85", "TRUST_80", "STRONG_74"])), "LEAN_66_plus": _st(np.isin(ta, ["ULTRA_90", "LOCK_85", "TRUST_80", "STRONG_74", "LEAN_66"])), "ALL": _st(np.ones(nv, dtype=bool))},
        "exclusive_tiers": {t: _st(ta == t) for t in TIER_ORDER_V7},
        "tree_leaf_bands": {f"tree_p_ge_{th:.2f}": _st(tpa >= th) for th in (0.90, 0.84, 0.79, 0.74)},
    }


def _build_dt_v3_candidate(
    base_rules: Mapping[str, Any], oof: "pd.DataFrame", pockets: Mapping[str, Any], *, max_depth: int = 3, min_samples_leaf: int = 220,
) -> Tuple[Dict[str, Any], bool, Dict[str, Any]]:
    """Fit DT v3 strictly on 2021-2025 OOF, evaluate one-shot OOT, and check promotion gate."""
    import numpy as np
    from sklearn.tree import DecisionTreeClassifier

    df_cv, df_25, df_26, df_27 = (oof[oof["season"].isin(CV_SEASONS)].reset_index(drop=True), *(oof[oof["season"] == yr].reset_index(drop=True) for yr in (2025, 2026, 2027)))
    seasons_cv, v8_tracks, leaf_oot, max_err = df_cv["season"].to_numpy(int), {}, {}, 0.0

    for tkey, use_mkt, fnames, tiers in (("pure_fundamental", False, TRACK_A_V8_TREE_FEATURES, DEFAULT_TRACK_A_V8_TIERS), ("market_aware", True, TRACK_B_V8_TREE_FEATURES, DEFAULT_TRACK_B_V8_TIERS)):
        X_cv, cor_cv, val_cv = _extract_v8_tree_matrix(df_cv, use_market=use_mkt)
        loso_p = np.full(len(df_cv), np.nan)
        for yr in CV_SEASONS:
            tm, vm = (seasons_cv != yr) & val_cv, (seasons_cv == yr) & val_cv
            loso_p[vm] = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=42).fit(X_cv[tm], cor_cv[tm]).predict_proba(X_cv[vm])[:, 1]
        dt_full = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=42).fit(X_cv[val_cv], cor_cv[val_cv])
        tree_js, Xv = serialize_sklearn_tree(dt_full, fnames), X_cv[val_cv]
        js_p = np.array([eval_json_decision_tree(tree_js, dict(zip(fnames, Xv[i])))["p_correct"] for i in range(min(200, len(Xv)))])
        max_err = max(max_err, float(np.max(np.abs(dt_full.predict_proba(Xv[:200])[:, 1] - js_p))))
        sp, sc = loso_p[val_cv], cor_cv[val_cv]
        _loso = lambda th: {"n_games": int(np.sum(sp >= th)), "coverage_pct": round(100.0 * int(np.sum(sp >= th)) / max(1, len(sp)), 2), "accuracy_pct": round(100.0 * float(np.mean(sc[sp >= th])), 2) if np.any(sp >= th) else 0.0}
        v8_tracks[tkey] = {"features": list(fnames), "tiers": tiers, "decision_tree": tree_js, "nested_loso_cv_2021_2025": {f"tree_p_ge_{th:.2f}": _loso(th) for th in (0.90, 0.84, 0.79)}}

        def _lc(df_s: "pd.DataFrame") -> Dict[int, Dict[str, Any]]:
            Xs, cs, vs = _extract_v8_tree_matrix(df_s, use_market=use_mkt)
            acc: Dict[int, Dict[str, Any]] = {}
            for i in np.where(vs)[0]:
                tr = eval_json_decision_tree(tree_js, dict(zip(fnames, Xs[i])))
                slot = acc.setdefault(int(tr["leaf_id"]), {"path": tr["path"], "p_cv": float(tr["p_correct"]), "n": 0, "c": 0})
                slot["n"] += 1
                slot["c"] += int(cs[i])
            return acc

        lc_cv, lc_26, lc_27 = _lc(df_cv), _lc(df_26), _lc(df_27)
        _fmt = lambda d: {"correct": d["c"], "n_games": d["n"], "accuracy_pct": round(100.0 * d["c"] / max(1, d["n"]), 2) if d["n"] else 0.0}
        leaf_oot[tkey] = [{"leaf_id": lid, "rule_path": " AND ".join(lc_cv[lid]["path"]), "path_clauses": lc_cv[lid]["path"], "cv_2021_2025": _fmt(lc_cv[lid]), "holdout_2026": _fmt(lc_26.get(lid, {"c": 0, "n": 0})), "forward_2027": _fmt(lc_27.get(lid, {"c": 0, "n": 0}))} for lid in sorted(lc_cv, key=lambda k: lc_cv[k]["p_cv"], reverse=True)]

    if max_err > 1e-5:
        raise RuntimeError(f"Pure-JSON DT v3 parity mismatch: {max_err}")

    out = {**base_rules, "v8_rules_revision": 3, "v8_version": "8.0.0", "v8_trained_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "v8_tree_hyperparams": {"max_depth": int(max_depth), "min_samples_leaf": int(min_samples_leaf)}, "v8_pure_json_sklearn_parity_max_err": float(f"{max_err:.3e}"), "v8_tracks": v8_tracks, "v8_leaf_oot_table": leaf_oot, "v8_market_edge_pockets": dict(pockets)}
    out["v8_metrics"] = {sn: {"pure_fundamental": _eval_dt_v8_on_split(out, sdf, track="pure_fundamental"), "market_aware": _eval_dt_v8_on_split(out, sdf, track="market_aware")} for sn, sdf in (("cv_2021_2025", df_cv), ("val_2025", df_25), ("holdout_2026", df_26), ("forward_2027", df_27), ("pooled_2021_2027", oof))}
    out["sha256"] = compute_decision_rules_sha256(out)

    tb26, tb27, tbpl = (out["v8_metrics"][sk]["market_aware"]["cumulative_tiers"] for sk in ("holdout_2026", "forward_2027", "pooled_2021_2027"))
    v2pl = base_rules["v7_metrics"]["pooled_2021_2027"]["market_aware"]["cumulative_tiers"]
    holds = all(t["ULTRA_90"]["accuracy_pct"] >= 90.0 and t["LOCK_85"]["accuracy_pct"] >= 85.0 and t["TRUST_80_plus"]["accuracy_pct"] >= 80.0 for t in (tb26, tb27, tbpl))
    matches_v2 = all(tbpl[k]["accuracy_pct"] >= v2pl[k]["accuracy_pct"] - 0.15 for k in ("ULTRA_90", "LOCK_85", "TRUST_80_plus"))
    promoted = bool(holds and matches_v2)
    ks = ("ULTRA_90", "LOCK_85", "TRUST_80_plus")
    return out, promoted, {"promoted": promoted, "holds_90_85_80_on_2026_2027_pooled": holds, "improves_or_matches_v2_pooled": matches_v2, "track_b_2026": {k: tb26[k] for k in ks}, "track_b_2027": {k: tb27[k] for k in ks}, "track_b_pooled_v3": {k: tbpl[k] for k in ks}, "track_b_pooled_v2": {k: v2pl[k] for k in ks}}


def _refresh_backtest_matrix(
    oof: "pd.DataFrame", *, existing_path: Path, dt_v3: Mapping[str, Any], dt_promoted: bool, pockets: Mapping[str, Any], dest: Path,
) -> Dict[str, Any]:
    """Refresh backtest_2025_2027_game_matrix.json adding v8 & v8_market while preserving v7 compat."""
    import numpy as np
    from ml.v6_experts import compute_metrics_with_auc

    mat = json.loads(existing_path.read_text(encoding="utf-8"))

    def _row(sub: "pd.DataFrame", pc: str, sc: str) -> Dict[str, Any]:
        p, sp = sub[pc].to_numpy(float), sub[sc].to_numpy(float)
        val = (~np.isnan(p)) & (~np.isnan(sp))
        y, m, vg, pv, spv = sub["home_win"].to_numpy(float)[val], sub["margin_home"].to_numpy(float)[val], sub["vegas_spread"].to_numpy(float)[val], p[val], sp[val]
        met = compute_metrics_with_auc(y, pv, margin_true=m, spread_pred=spv)
        cor, tot = int(np.sum((pv >= 0.5) == (y >= 0.5))), int(len(y))
        return {"correct": cor, "total": tot, "record": f"{cor}/{tot}", "accuracy_pct": round(100.0 * cor / max(1, tot), 3), "log_loss": met["log_loss"], "brier": met["brier"], "roc_auc": met["roc_auc"], "ece": met["ece"], "margin_mae": met["margin_mae"], "margin_rmse": met["margin_rmse"], "ats_vs_vegas": _ats_block(m, spv, vg)}

    for sn, mk in _split_defs(oof, matrix_names=True):
        sub = oof[mk].reset_index(drop=True)
        mat["splits"][sn]["v8"], mat["splits"][sn]["v8_market"] = _row(sub, "p_v8", "mu_v8"), _row(sub, "p_v8_mkt", "sp_v8_mkt")
        y, vm, p8, p7 = sub["home_win"].to_numpy(float), sub["p_mkt"].notna().to_numpy(), sub["p_v8"].to_numpy(float), sub["p_v7"].to_numpy(float)
        p8m, p7m, pm = sub["p_v8_mkt"].to_numpy(float)[vm], sub["p_v7_mkt"].to_numpy(float)[vm], sub["p_mkt"].to_numpy(float)[vm]
        mat["flip_and_consensus_analysis"][sn].update({"v8_vs_v7_flips": _flip_record(y, p8, p7), "v8_market_vs_v7_market_flips": _flip_record(y[vm], p8m, p7m), "v8_market_vs_vegas_flips": _flip_record(y[vm], p8m, pm), "v8_vs_vegas_flips": _flip_record(y[vm], p8[vm], pm)})

    mat.update({"v8_models": ["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v6_market", "v7_market", "v8_market", "vegas_closing"], "v8_generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "decision_tree_v3_promoted": bool(dt_promoted), "decision_tree_v3_leaf_oot_table": dt_v3.get("v8_leaf_oot_table", {}), "decision_tree_v3_metrics": dt_v3.get("v8_metrics", {}), "v8_market_edge_pockets": dict(pockets)})
    _write_json_atomic(mat, dest)
    return mat


def _verify_v8_market_symmetry_and_monotonicity(art_mkt: ModelArtifact) -> Dict[str, Any]:
    import numpy as np
    from ml.hetero_sigma import build_even_volatility_features

    rng, max_p, max_s, max_z, max_sig, max_w = np.random.default_rng(202809), 0.0, 0.0, 0.0, 0.0, 0.0
    for _ in range(100):
        zv, sm = float(rng.normal(0.0, 1.3)), float(rng.normal(0.0, 8.0))
        sp8, mgp, mo = zv * 7.223, float(rng.integers(1, 80)), int(rng.choice([10, 11, 12, 1, 2, 3, 4]))
        rem, par = float(rng.uniform(0.0, 45.0)), float(rng.uniform(0.0, 22.0))
        hp, ap, h3, a3, hm, am = (float(rng.uniform(*b)) for b in ((95, 105), (95, 105), (0.32, 0.48), (0.32, 0.48), (0, 10), (0, 10)))
        ev_ab = build_even_volatility_features(home_pace=hp, away_pace=ap, home_three_rate=h3, away_three_rate=a3, home_missing_par=hm, away_missing_par=am, home_b2b=1.0, away_b2b=0.0, min_gp=mgp, mu_pred=sp8, altitude_shock=1.0, neutral=True)
        ev_ba = build_even_volatility_features(home_pace=ap, away_pace=hp, home_three_rate=a3, away_three_rate=h3, home_missing_par=am, away_missing_par=hm, home_b2b=0.0, away_b2b=1.0, min_gp=mgp, mu_pred=-sp8, altitude_shock=1.0, neutral=True)
        p1, s1, sg1, z1, g1 = score_v8_market_shock(art_mkt, zv, sm, mgp, v8_spread=sp8, market_spread=sm, month=mo, games_rem_min=rem, total_missing_par=par, even_features=ev_ab, v8_is_logit=True, market_is_spread=True, neutral=True)
        p2, s2, sg2, z2, g2 = score_v8_market_shock(art_mkt, -zv, -sm, mgp, v8_spread=-sp8, market_spread=-sm, month=mo, games_rem_min=rem, total_missing_par=par, even_features=ev_ba, v8_is_logit=True, market_is_spread=True, neutral=True)
        max_p, max_s, max_z, max_sig, max_w = max(max_p, abs((p1 + p2) - 1.0)), max(max_s, abs(s1 + s2)), max(max_z, abs(z1 + z2)), max(max_sig, abs(sg1 - sg2)), max(max_w, abs(g1["w_v8_eff"] - g2["w_v8_eff"]))

    spec = art_mkt.metadata["shock_gate_spec"]
    ws_s = [compute_shock_gate_weight(d, 0.0, 30.0, spec=spec)[0] for d in (0.0, 0.4, 0.8, 1.2, 2.0, 3.0)]
    ws_p = [compute_shock_gate_weight(0.5, 0.2, 30.0, spec=spec, total_missing_par=pv)[0] for pv in (0.0, 10.0, 12.0, 14.0, 20.0)]
    ws_r = [compute_shock_gate_weight(0.5, 0.2, 30.0, spec=spec, games_rem_min=rv)[0] for rv in (20.0, 8.0, 4.0, 0.0)]
    return {"max_prob_sym_err": max_p, "max_spread_sym_err": max_s, "max_logit_sym_err": max_z, "max_sigma_sym_err": max_sig, "max_weight_sym_err": max_w, "symmetry_passed": max(max_p, max_s, max_z, max_sig, max_w) <= 1e-12, "shock_monotonicity_passed": all(ws_s[i] > ws_s[i + 1] for i in range(len(ws_s) - 1)), "par_monotonicity_passed": all(ws_p[i] >= ws_p[i + 1] for i in range(len(ws_p) - 1)) and ws_p[1] > ws_p[3], "rem_monotonicity_passed": all(ws_r[i] >= ws_r[i + 1] for i in range(len(ws_r) - 1)) and ws_r[1] > ws_r[3]}


def run_v8_market_shock_pipeline(
    *, oof_parquet: Path = DEFAULT_V8_OOF_PARQUET_PATH, v8_model_path: Path = DEFAULT_V8_MODEL_PATH,
    v7_market_path: Path = DEFAULT_V7_MARKET_PATH, v8_market_out: Path = DEFAULT_V8_MARKET_PATH,
    dt_rules_path: Path = DEFAULT_DECISION_RULES_PATH, matrix_path: Path = DEFAULT_BACKTEST_MATRIX_PATH,
    results_out: Path = DEFAULT_V8_SHOCK_RESULTS_PATH,
) -> Dict[str, Any]:
    """Execute strict-OOT v8 Shock-Gated Market Hybrid, DT v3 & Full Backtest Matrix pipeline."""
    import numpy as np
    import pandas as pd
    from scipy.special import expit
    from ml.v6_experts import fit_gp_market_hybrid_params

    t0 = time.time()
    oof = pd.read_parquet(oof_parquet).reset_index(drop=True)
    art_v8, art_v7m = load_pure_json_artifact(v8_model_path, verify_hash=True), load_pure_json_artifact(v7_market_path, verify_hash=True)
    probit_scale = float(art_v7m.metadata["gp_stack_spec"]["market_spread_probit_scale"])
    cz, cm = np.asarray(art_v8.linear.coef, float), np.asarray(art_v8.margin_linear.coef, float)
    link_scale_s = float(np.median(cm[np.abs(cz) > 1e-6] / cz[np.abs(cz) > 1e-6]))

    cv_m, yrs, gp = oof["season"].isin(CV_SEASONS).to_numpy(), oof["season"].to_numpy(int), oof["min_gp"].to_numpy(float)
    z7, s7, z8, s8 = oof["z_v7"].to_numpy(float), oof["mu_v7"].to_numpy(float), oof["z_v8"].to_numpy(float), oof["mu_v8"].to_numpy(float)
    zm, sm, y = oof["z_mkt"].to_numpy(float), oof["vegas_spread"].to_numpy(float), oof["home_win"].to_numpy(float)
    rem, mo, par = oof["games_rem_min"].to_numpy(float), oof["month"].to_numpy(int), oof["total_missing_par"].to_numpy(float)
    vm = ~np.isnan(zm)
    vm_cv = cv_m & vm

    hp7 = fit_gp_market_hybrid_params(z7[vm_cv], zm[vm_cv], y[vm_cv], gp[vm_cv], gp_threshold=20, diff_reg=0.005)
    w7a = np.where(gp <= 20.0, hp7["w_internal_early"], hp7["w_internal_late"])
    z7m, s7m = np.where(vm, w7a * z7 + (1.0 - w7a) * zm, np.nan), np.where(vm, w7a * s7 + (1.0 - w7a) * sm, np.nan)
    for yr in CV_SEASONS:
        tr, va = vm_cv & (yrs != yr), (yrs == yr) & vm
        hpf = fit_gp_market_hybrid_params(z7[tr], zm[tr], y[tr], gp[tr], gp_threshold=20, diff_reg=0.005)
        wf = np.where(gp[va] <= 20.0, hpf["w_internal_early"], hpf["w_internal_late"])
        z7m[va], s7m[va] = wf * z7[va] + (1.0 - wf) * zm[va], wf * s7[va] + (1.0 - wf) * sm[va]
    oof["p_v7_mkt"], oof["sp_v7_mkt"] = np.where(vm, expit(z7m), np.nan), s7m

    df_cv = oof[cv_m].reset_index(drop=True)
    cv_abl = _run_cv_grids_and_powerset(df_cv, oof.loc[cv_m, "p_v7_mkt"].to_numpy(float), oof.loc[cv_m, "sp_v7_mkt"].to_numpy(float))

    cfg, dz_all = LOCKED_SHOCK_GATE_CFG, np.abs(z8 - zm)

    def _fill_oot(z_cv: np.ndarray, w_lk: Tuple[float, float], fp: Dict[str, Dict[str, float]], **gkw: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        wa = _vec_shock_weight(w_lk[0], w_lk[1], gp, dz_all, rem, mo, par, **gkw)
        zo, so = np.where(vm, wa * z8 + (1.0 - wa) * zm, np.nan), np.where(vm, wa * s8 + (1.0 - wa) * sm, np.nan)
        zo[cv_m] = z_cv
        for yr in CV_SEASONS:
            va = (yrs == yr) & vm
            wf = _vec_shock_weight(fp[str(yr)]["w_internal_early"], fp[str(yr)]["w_internal_late"], gp[va], dz_all[va], rem[va], mo[va], par[va], **gkw)
            so[va] = wf * s8[va] + (1.0 - wf) * sm[va]
        return zo, so, np.where(vm, expit(zo), np.nan)

    b0_kw = dict(use_shock=False, use_april_early=False, use_par=False)
    _, _, z_b0_cv, w_b0_lock, fp_b0 = _nested_loso_cv_predict(df_cv, diff_reg=0.005, w_early_cap=1.0, w_late_cap=1.0, **b0_kw)
    _, oof["sp_v8_mkt_base"], oof["p_v8_mkt_base"] = _fill_oot(z_b0_cv, w_b0_lock, fp_b0, **b0_kw)

    gkw = dict(gp_threshold=cfg["gp_threshold"], use_shock=True, shock_tau=cfg["shock_tau"], use_april_early=True, early_boost=cfg["early_boost"], early_mode="oct_nov", early_w_max=cfg["early_w_max"], rem_threshold=cfg["rem_threshold"], w_apr=cfg["w_apr"], use_par=True, par_threshold=cfg["par_threshold"], par_ramp_width=cfg["par_ramp_width"], par_damp=cfg["par_damp"])
    _, _, z_abc_cv, w_abc_lock, fp_abc = _nested_loso_cv_predict(df_cv, diff_reg=cfg["diff_reg"], w_early_cap=cfg["w_early_cap"], w_late_cap=cfg["w_late_cap"], **gkw)
    oof["z_v8_mkt"], oof["sp_v8_mkt"], oof["p_v8_mkt"] = _fill_oot(z_abc_cv, w_abc_lock, fp_abc, **gkw)

    locked_splits = {}
    for sn, smk in _split_defs(oof):
        sub = oof[smk].reset_index(drop=True)
        pv7, sv7, pb0s, sb0s = sub["p_v7_mkt"].to_numpy(float), sub["sp_v7_mkt"].to_numpy(float), sub["p_v8_mkt_base"].to_numpy(float), sub["sp_v8_mkt_base"].to_numpy(float)
        locked_splits[sn] = {"v8_market_shock": _rich_market_eval(sub, sub["p_v8_mkt"].to_numpy(float), sub["sp_v8_mkt"].to_numpy(float), p_v7m=pv7, s_v7m=sv7, p_b0=pb0s), "v8_market_base": _rich_market_eval(sub, pb0s, sb0s, p_v7m=pv7, s_v7m=sv7), "v7_market": _rich_market_eval(sub, pv7, sv7, p_v7m=pv7, s_v7m=sv7), "vegas_closing": _rich_market_eval(sub, sub["p_mkt"].to_numpy(float), sub["vegas_spread"].to_numpy(float), p_v7m=pv7, s_v7m=sv7)}

    we_b0, wl_b0 = round(w_b0_lock[0], 6), round(w_b0_lock[1], 6)
    cz_out = [we_b0, round(1.0 - we_b0, 6), wl_b0, round(1.0 - wl_b0, 6)]
    cm_out = [round(c * link_scale_s, 6) for c in cz_out]
    shock_spec = {"type": "shock_regime_gated_logit_simplex_v8", "gp_threshold": int(cfg["gp_threshold"]), "w_internal_early": round(w_abc_lock[0], 6), "w_internal_late": round(w_abc_lock[1], 6), "early_boost_months": list(cfg["early_boost_months"]), "early_boost": float(cfg["early_boost"]), "early_w_max": float(cfg["early_w_max"]), "rem_threshold": float(cfg["rem_threshold"]), "w_apr": float(cfg["w_apr"]), "par_threshold": float(cfg["par_threshold"]), "par_ramp_width": float(cfg["par_ramp_width"]), "par_damp": float(cfg["par_damp"]), "shock_tau": float(cfg["shock_tau"]), "market_spread_probit_scale": round(probit_scale, 6), "link_scale_s": round(link_scale_s, 6)}
    art_v8_mkt = ModelArtifact(
        kind="nba_regseason_v7_market", version="8.0.0", trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=[2021, 2022, 2023, 2024, 2025], val_seasons=[2025], holdout_seasons=[2026], link="logit", sigma_margin=round(float(art_v8.sigma_margin), 4),
        linear=LinearBlock(features=list(V8_MARKET_FEATURES), coef=cz_out, mean=[0.0] * 4, std=[1.0] * 4, intercept=0.0),
        margin_linear=LinearBlock(features=list(V8_MARKET_FEATURES), coef=cm_out, mean=[0.0] * 4, std=[1.0] * 4, intercept=0.0),
        calibration={"home": CalibrationBlock(temp=1.0, intercept=0.0), "neutral": CalibrationBlock(temp=1.0, intercept=0.0)},
        metrics={**{sk: _flat_metrics(locked_splits[sk]["v8_market_shock"]) for sk in locked_splits}, "v7_market_benchmark": {f"{sk}_log_loss": locked_splits[sk]["v7_market"]["log_loss"] for sk in locked_splits}, "vegas_closing_benchmark": {f"{sk}_log_loss": locked_splits[sk]["vegas_closing"]["log_loss"] for sk in locked_splits}},
        metadata={"model_family": "nba_regseason_v8_market", "selected_family": "shock_regime_gated_convex_logit_simplex_v8", "base_fundamental_artifact": "data/models/regseason_v8.json", "gp_stack_spec": {"type": "gp_step_convex_logit_simplex", "gp_threshold": 20, "w_internal_early": we_b0, "w_market_early": round(1.0 - we_b0, 6), "w_internal_late": wl_b0, "w_market_late": round(1.0 - wl_b0, 6), "market_spread_probit_scale": round(probit_scale, 6), "link_scale_s": round(link_scale_s, 6)}, "shock_gate_spec": shock_spec, "sigma_linear": dict(art_v8.metadata["sigma_linear"]), "nested_loso_fold_params_2021_2025": fp_abc},
        sha256=None,
    )
    _save_model_artifact(art_v8_mkt, v8_market_out)
    art_v8_mkt = load_v8_market_artifact(v8_market_out)

    pockets = _evaluate_market_edge_pockets(oof)
    dt_v3, dt_promoted, dt_gate = _build_dt_v3_candidate(load_decision_rules(dt_rules_path, verify_hash=True), oof, pockets)
    if dt_promoted:
        save_decision_rules(dt_v3, dt_rules_path)
    _refresh_backtest_matrix(oof, existing_path=matrix_path, dt_v3=dt_v3, dt_promoted=dt_promoted, pockets=pockets, dest=matrix_path)

    sym_chk = _verify_v8_market_symmetry_and_monotonicity(art_v8_mkt)
    if not (sym_chk["symmetry_passed"] and sym_chk["shock_monotonicity_passed"]):
        raise RuntimeError(f"v8_market symmetry/monotonicity check failed: {sym_chk}")
    iso_chk = verify_v8_market_pure_json_subprocess_isolation(v8_market_out, dt_rules_path)
    df27 = oof[oof["season"] == 2027].reset_index(drop=True)
    p27_js = np.array([score_v8_market_shock(art_v8_mkt, float(r.z_v8), float(r.vegas_spread), float(r.min_gp), v8_spread=float(r.mu_v8), market_spread=float(r.vegas_spread), month=int(r.month), games_rem_min=float(r.games_rem_min), total_missing_par=float(r.total_missing_par), v8_is_logit=True, market_is_spread=True)[0] for r in df27.itertuples(index=False)])
    json_parity_2027 = float(np.max(np.abs(p27_js - df27["p_v8_mkt"].to_numpy(float))))

    report = {
        "schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "elapsed_sec": round(time.time() - t0, 2),
        "artifacts": {"regseason_v8_market": {"path": str(v8_market_out.relative_to(REPO_ROOT)), "kind": art_v8_mkt.kind, "model_family": "nba_regseason_v8_market", "version": art_v8_mkt.version, "sha256": art_v8_mkt.sha256}, "decision_tree_80": {"path": str(dt_rules_path.relative_to(REPO_ROOT)), "promoted_v3": dt_promoted, "sha256": load_decision_rules(dt_rules_path, verify_hash=True)["sha256"]}, "backtest_matrix": {"path": str(matrix_path.relative_to(REPO_ROOT))}},
        "integrity": {"selection_strictly_2021_2025_cv": True, "symmetry_and_monotonicity": sym_chk, "pure_json_subprocess_isolation": iso_chk, "json_2027_max_abs_prob_diff": round(json_parity_2027, 8)},
        "shock_gate_spec": shock_spec, "cv_2021_2025_ablations": cv_abl, "locked_splits": locked_splits,
        "market_edge_ev_pockets": pockets, "decision_tree_v3_gate": dt_gate, "decision_tree_v3_metrics": dt_v3["v8_metrics"], "decision_tree_v3_leaf_oot_table": dt_v3["v8_leaf_oot_table"],
    }
    _write_json_atomic(report, results_out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HoopsLab v8 Shock-Gated Market Hybrid, DT v3 & Backtest Matrix.")
    parser.add_argument("--oof-parquet", type=Path, default=DEFAULT_V8_OOF_PARQUET_PATH)
    args = parser.parse_args()
    rep = run_v8_market_shock_pipeline(oof_parquet=args.oof_parquet)
    for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "combined_2025_2027", "pooled_2021_2027"):
        m = rep["locked_splits"][sk]["v8_market_shock"]
        print(f"{sk:18s}: LL={m['log_loss']:.6f} ({m['delta_ll_bps_vs_vegas']:+6.2f}bp vg, {m['delta_ll_bps_vs_v7_market']:+6.2f}bp v7m) GC={m['record']} ({m['accuracy_pct']:.3f}%) MAE={m['margin_mae']:.4f} RMSE={m['margin_rmse']:.4f}")
    print("DT v3 promoted:", rep["decision_tree_v3_gate"]["promoted"])


if __name__ == "__main__":
    main()
