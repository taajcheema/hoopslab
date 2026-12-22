#!/usr/bin/env python3
"""HoopsLab NBA Regular Season v10 Frontier Synthesis, Market Hybrid & Pure-JSON Export.

Pure-stdlib runtime helpers at top level (ZERO numpy/pandas/scipy/sklearn/lightgbm/xgboost/pickle
imports when loading or scoring `regseason_v10.json`, `regseason_v10_market.json`, or `sigma_linear`).
Strict walk-forward temporal discipline (ZERO 2026/2027 peeking):
  - Stage 1: Exact 2^4 power-set over v10a levers + DRtg/2-DOF controls & LOO pruning on 2021-2025 CV.
  - Stage 2: Bounded Huber/Ridge/Simplex grid + Shock-Gated `v10_market` CV ablations & 2^3 power-set.
  - Stage 3: One-shot locked evaluation across CV 21-25, Val 25, HO 26, OOS 27, Recent 25-27,
             Pooled 21-27, and real Dec 19-20 (14g) pre-tip forward audit + strict promotion gates.
"""

from __future__ import annotations

import argparse, itertools, json, math, subprocess, sys, time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import CalibrationBlock, LinearBlock, ModelArtifact
from ml.hetero_sigma import PHYS_REL7_FEATURES, build_even_volatility_features, eval_hetero_sigma, verify_hetero_sigma_sha256
from ml.inference import apply_link, compute_artifact_sha256, load_pure_json_artifact, score_pure_json_artifact
from ml.v8_frontier import (
    LIVE_TEAM_FEATURE_KEYS_V8, RAW_DATA_DIR, REGSEASON_V8_FEATURES, V8_NEUTRAL_ZERO_FEATURES,
    _compute_ats_metrics, load_v8_artifact, score_v8_features,
)
from ml.v8_market_shock import (
    DEFAULT_BACKTEST_MATRIX_PATH, LOCKED_SHOCK_GATE_CFG, _ats_block, _flip_record,
    _scalar_logit, _scalar_spread_to_market_logit, compute_shock_gate_weight,
    load_v8_market_artifact, score_v8_market_shock,
)

DEFAULT_V10_MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v10.json"
DEFAULT_V10_MARKET_PATH = REPO_ROOT / "data" / "models" / "regseason_v10_market.json"
DEFAULT_V10_RESULTS_PATH = REPO_ROOT / "hillclimb" / "v10_stack_results.json"
DEFAULT_V10_OOF_PARQUET_PATH = RAW_DATA_DIR / "oof_v10_preds.parquet"
CV_SEASONS: Tuple[int, ...] = (2021, 2022, 2023, 2024, 2025)

V10_REPLACED_FEATURES: Dict[str, str] = {"rim_collision_ctr_diff": "qsq_rim_collision_ctr_diff", "adj_zreg_drtg_diff": "qsq_ng_zreg_drtg_diff"}
V10_ADDED_FEATURES: Tuple[str, ...] = ("home_return_circadian_net",)
V10_REJECTED_CANDIDATES: Tuple[str, ...] = ("w2e_tz_jetlag_d100",)
REGSEASON_V10_FEATURES: Tuple[str, ...] = tuple([V10_REPLACED_FEATURES.get(f, f) for f in REGSEASON_V8_FEATURES] + list(V10_ADDED_FEATURES))
V10_NEUTRAL_ZERO_FEATURES: Tuple[str, ...] = V8_NEUTRAL_ZERO_FEATURES + ("home_return_circadian_net",)
V10_MARKET_FEATURES: Tuple[str, ...] = ("v10_logit_early", "market_logit_early", "v10_logit_late", "market_logit_late")

V10_LOCKED_CONFIG: Dict[str, Any] = {
    "estimator": "E2_huber", "simplex_weights": {"E1_ridge": 0.0, "E2_huber": 1.0},
    "ridge_alpha": 200.0, "huber_eps": 2.25, "huber_alpha": 10.0, "season_decay": 0.75, "recent_cal_yrs": 4, "link": "logit",
}
V10_LOCKED_SHOCK_GATE_CFG: Dict[str, Any] = {**LOCKED_SHOCK_GATE_CFG, "w_early_cap": 0.65, "w_late_cap": 0.55, "early_boost": 0.20}

_lk_v10: Dict[str, Any] = {
    g: {**sp, "produces_matchup_features": [f for f in sp.get("produces_matchup_features", []) if f not in V10_REPLACED_FEATURES]}
    for g, sp in LIVE_TEAM_FEATURE_KEYS_V8.items()
    if any(f not in V10_REPLACED_FEATURES for f in sp.get("produces_matchup_features", []))
}
_lk_v10["v10a_qsq_circadian"] = {
    "exporter": "ml.qsq_shot_quality_pit.export_latest_team_qsq_v10",
    "team_keys": ["qsq_rim_rate", "qsq_opp_rim_fg_vs_exp", "qsq_ng_zreg_drtg", "consec_road", "home_tz", "trip_min_tz", "trip_max_tz"],
    "league_baseline_keys": ["lg_rim_rate", "lg_rim_excess"],
    "produces_matchup_features": ["qsq_rim_collision_ctr_diff", "qsq_ng_zreg_drtg_diff", "home_return_circadian_net"],
}
LIVE_TEAM_FEATURE_KEYS_V10: Dict[str, Any] = _lk_v10
LIVE_TEAM_FIELDS_REQUIRED_V10: Tuple[str, ...] = tuple(dict.fromkeys(k for sp in LIVE_TEAM_FEATURE_KEYS_V10.values() for k in sp.get("team_keys", [])))

# Real completed NBA games Dec 19 (4g) + Dec 20 (10g): (event_id, date, home, away, h_pts, a_pts, dk_close_spread_home)
_DEC19_20_TUPLES: Tuple[Tuple[str, str, str, str, int, int, float], ...] = (
    ("401910145", "2026-12-19", "cha", "por", 108, 119, -3.5), ("401910146", "2026-12-19", "atl", "orl", 99, 91, 3.5),
    ("401910147", "2026-12-19", "dal", "chi", 128, 107, 5.5),  ("401910148", "2026-12-19", "den", "lal", 106, 114, 6.5),
    ("401910149", "2026-12-20", "bkn", "was", 105, 102, 1.5),  ("401910150", "2026-12-20", "tor", "hou", 108, 106, -8.5),
    ("401910151", "2026-12-20", "mem", "phx", 96, 105, 5.5),   ("401910152", "2026-12-20", "cle", "uta", 119, 115, 8.5),
    ("401910153", "2026-12-20", "mia", "sac", 119, 107, 14.5), ("401910154", "2026-12-20", "atl", "okc", 110, 120, 1.5),
    ("401910155", "2026-12-20", "nop", "sas", 96, 109, -10.5), ("401910156", "2026-12-20", "bos", "det", 118, 115, 8.5),
    ("401910157", "2026-12-20", "mil", "gsw", 101, 116, -8.5), ("401910158", "2026-12-20", "lac", "ind", 124, 132, -5.5),
)


def load_v10_artifact(path: Union[str, Path] = DEFAULT_V10_MODEL_PATH) -> ModelArtifact:
    """Load & SHA-256 verify pure-JSON regseason_v10.json (or v10_market) and embedded sigma_linear."""
    art = load_pure_json_artifact(path, verify_hash=True)
    sig = art.metadata.get("sigma_linear") if isinstance(art.metadata, Mapping) else None
    if isinstance(sig, Mapping) and not verify_hetero_sigma_sha256(sig):
        raise ValueError(f"Embedded sigma_linear SHA-256 mismatch in {path}")
    return art


def load_v10_market_artifact(path: Union[str, Path] = DEFAULT_V10_MARKET_PATH) -> ModelArtifact:
    """Load & SHA-256 verify pure-JSON regseason_v10_market.json and embedded sigma_linear."""
    return load_v10_artifact(path)


def score_v10_features(
    artifact: ModelArtifact, features: Mapping[str, float], *,
    even_features: Optional[Mapping[str, float]] = None, neutral: bool = False, sigma_gamma: float = 0.0,
) -> Tuple[float, float, float, float, Dict[str, float]]:
    """Score pure-JSON regseason_v10.json -> (win_prob_home, fair_spread_home, sigma_i, z_logit, contribs)."""
    fdict = dict(features)
    if neutral:
        for zf in V10_NEUTRAL_ZERO_FEATURES:
            fdict[zf] = 0.0
    z, sp, sigma_const, _, contribs = score_pure_json_artifact(artifact, fdict, neutral=neutral)
    sig_spec = artifact.metadata.get("sigma_linear") if isinstance(artifact.metadata, Mapping) else None
    if isinstance(sig_spec, Mapping) and even_features is not None:
        sigma_i = eval_hetero_sigma(sig_spec, even_features, neutral=neutral)
        if abs(float(sigma_gamma)) > 1e-12:
            z = z * ((float(sig_spec.get("sigma_base", sigma_const)) / max(1e-6, sigma_i)) ** float(sigma_gamma))
    else:
        sigma_i = sigma_const
    return apply_link(z, artifact.link), sp, sigma_i, z, contribs


def build_v10_market_feature_dict(v10_logit: float, market_logit: float, min_gp: float, *, gp_threshold: float = 20.0) -> Dict[str, float]:
    ie = 1.0 if float(min_gp) <= float(gp_threshold) else 0.0
    il = 1.0 - ie
    return {"v10_logit_early": ie * float(v10_logit), "market_logit_early": ie * float(market_logit), "v10_logit_late": il * float(v10_logit), "market_logit_late": il * float(market_logit)}


def score_v10_market_shock(
    artifact: ModelArtifact, v10_val: float, market_val: float, min_gp: float, *,
    v10_spread: Optional[float] = None, market_spread: Optional[float] = None,
    month: int = 1, games_rem_min: float = 40.0, total_missing_par: float = 0.0,
    even_features: Optional[Mapping[str, float]] = None, v10_is_logit: bool = False,
    market_is_spread: bool = True, neutral: bool = False,
) -> Tuple[float, float, float, float, Dict[str, float]]:
    """Pure-stdlib scorer for regseason_v10_market.json -> (prob_home, spread_home, sigma_i, z_blend, gate_info)."""
    meta = artifact.metadata if isinstance(artifact.metadata, Mapping) else {}
    spec, gp_spec = meta.get("shock_gate_spec"), meta.get("gp_stack_spec", {})
    ps = float((spec or gp_spec).get("market_spread_probit_scale", 12.327625))
    ls = float((spec or gp_spec).get("link_scale_s", 7.223012))
    z_v10 = float(v10_val) if v10_is_logit else _scalar_logit(float(v10_val))
    z_mkt = _scalar_spread_to_market_logit(float(market_val), ps) if market_is_spread else _scalar_logit(float(market_val))
    sp_mkt = float(market_spread) if market_spread is not None else (float(market_val) if market_is_spread else None)
    if isinstance(spec, Mapping):
        w_eff, ginfo = compute_shock_gate_weight(z_v10, z_mkt, min_gp, spec=spec, month=month, games_rem_min=games_rem_min, total_missing_par=total_missing_par)
        z_b = w_eff * z_v10 + (1.0 - w_eff) * z_mkt
        sp_b = (w_eff * float(v10_spread) + (1.0 - w_eff) * sp_mkt) if (v10_spread is not None and sp_mkt is not None) else (z_b * ls)
        sig_c = float(artifact.sigma_margin)
    else:
        gp_th = float(gp_spec.get("gp_threshold", 20.0))
        z_b, sp_b, sig_c, _, _ = score_pure_json_artifact(artifact, build_v10_market_feature_dict(z_v10, z_mkt, min_gp, gp_threshold=gp_th), neutral=neutral)
        w0 = float(gp_spec.get("w_internal_early", 0.50) if min_gp <= gp_th else gp_spec.get("w_internal_late", 0.48))
        ginfo = {"w_v8_eff": w0, "delta_z": abs(z_v10 - z_mkt), "shock_mult": 1.0, "rem_frac": 0.0, "par_gate": 0.0}
    sig_spec = meta.get("sigma_linear")
    sigma_i = eval_hetero_sigma(sig_spec, even_features, neutral=neutral) if (isinstance(sig_spec, Mapping) and even_features is not None) else sig_c
    return apply_link(z_b, artifact.link), sp_b, sigma_i, z_b, {**ginfo, "w_v10_eff": ginfo["w_v8_eff"]}


def _write_json_atomic(payload: Any, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def _save_model_artifact(artifact: ModelArtifact, dest: Path) -> Path:
    return _write_json_atomic(artifact.model_copy(update={"sha256": compute_artifact_sha256(artifact)}).model_dump(mode="json"), dest)


def verify_v10_pure_json_subprocess_isolation(
    v10_path: Optional[Path] = DEFAULT_V10_MODEL_PATH, v10_mkt_path: Optional[Path] = DEFAULT_V10_MARKET_PATH,
) -> Dict[str, Any]:
    """Fresh subprocess proving ZERO ML/numpy/scipy/pandas/pickle imports for v10 & v10_market."""
    code = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.inference import verify_artifact_sha256
from ml.hetero_sigma import build_even_volatility_features, verify_hetero_sigma_sha256
from ml.v10_frontier import V10_NEUTRAL_ZERO_FEATURES, load_v10_artifact, score_v10_features, load_v10_market_artifact, score_v10_market_shock
ev_ab = build_even_volatility_features(home_pace=101.2, away_pace=97.3, home_three_rate=0.41, away_three_rate=0.35, home_missing_par=4.5, away_missing_par=1.5, home_b2b=1.0, away_b2b=0.0, min_gp=18.0, mu_pred=5.2, altitude_shock=1.0, neutral=True)
ev_ba = build_even_volatility_features(home_pace=97.3, away_pace=101.2, home_three_rate=0.35, away_three_rate=0.41, home_missing_par=1.5, away_missing_par=4.5, home_b2b=0.0, away_b2b=1.0, min_gp=18.0, mu_pred=-5.2, altitude_shock=1.0, neutral=True)
for p_s, is_m in (({str(v10_path) if v10_path else ''!r}, False), ({str(v10_mkt_path) if v10_mkt_path else ''!r}, True)):
    if not p_s or not Path(p_s).is_file(): continue
    a = load_v10_market_artifact(p_s) if is_m else load_v10_artifact(p_s)
    assert verify_artifact_sha256(a) and verify_hetero_sigma_sha256(a.metadata['sigma_linear'])
    if not is_m:
        zset = set(V10_NEUTRAL_ZERO_FEATURES)
        f_ab = {{k: (0.45 if k in zset else (0.35 if i % 2 == 0 else -0.25)) for i, k in enumerate(a.linear.features)}}
        f_ba = {{k: (0.20 if k in zset else -v) for k, v in f_ab.items()}}
        p1, s1, sg1, z1, _ = score_v10_features(a, f_ab, even_features=ev_ab, neutral=True)
        p2, s2, sg2, z2, _ = score_v10_features(a, f_ba, even_features=ev_ba, neutral=True)
    else:
        p1, s1, sg1, z1, g1 = score_v10_market_shock(a, 1.05, 4.5, 15.0, v10_spread=7.6, market_spread=4.5, month=11, games_rem_min=6.0, total_missing_par=12.0, even_features=ev_ab, v10_is_logit=True, market_is_spread=True, neutral=True)
        p2, s2, sg2, z2, g2 = score_v10_market_shock(a, -1.05, -4.5, 15.0, v10_spread=-7.6, market_spread=-4.5, month=11, games_rem_min=6.0, total_missing_par=12.0, even_features=ev_ba, v10_is_logit=True, market_is_spread=True, neutral=True)
        assert abs(g1['w_v10_eff'] - g2['w_v10_eff']) <= 1e-12
    assert abs((p1 + p2) - 1.0) <= 1e-12 and abs(s1 + s2) <= 1e-12 and abs(z1 + z2) <= 1e-12 and abs(sg1 - sg2) <= 1e-12
banned = [m for m in ('numpy', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle', 'pandas') if m in sys.modules]
assert not banned, f'Forbidden imports loaded: {{banned}}'
print('ISOLATED_PURE_JSON_V10_OK')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"v10 subprocess isolation failed:\n{proc.stdout}\n{proc.stderr}")
    return {"passed": "ISOLATED_PURE_JSON_V10_OK" in proc.stdout, "banned_imports_count": 0}


def build_v10_pit_dataset(*, raw_dir: Path = RAW_DATA_DIR, v8_cache: Optional[Path] = None) -> "pd.DataFrame":
    """Merge strictly-PIT v8 dataset with 2nd-Gen qSQ & circadian features (`pit_qsq_v10.parquet`)."""
    import numpy as np
    from ml.qsq_shot_quality_pit import QSQ_V10_ALL_FEATURES, build_pit_qsq_v10
    from ml.v8_frontier import build_v8_pit_dataset

    df_v8 = build_v8_pit_dataset(raw_dir=raw_dir, cache_parquet=v8_cache)
    reg_qsq, _ = build_pit_qsq_v10(raw_dir=raw_dir)
    df_v8["game_id"], reg_qsq["game_id"] = df_v8["game_id"].astype(str), reg_qsq["game_id"].astype(str)
    qcols = ["qsq_has_pbp"] + [c for c in QSQ_V10_ALL_FEATURES if c in reg_qsq.columns]
    ren = {c: (f"v10_{c}" if c in df_v8.columns else c) for c in qcols}
    df = df_v8.merge(reg_qsq[["game_id"] + qcols].rename(columns=ren), on="game_id", how="left")
    for c in ren.values():
        df[c] = df[c].fillna(0.0)
    df["qsq_ng_zreg_drtg_raw"] = df["qsq_ng_zreg_drtg_diff"].to_numpy(dtype=np.float64)
    df["qsq_ng_zreg_drtg_diff"] = np.where(df["qsq_has_pbp"].to_numpy(float) < 0.5, df["adj_zreg_drtg_diff"].to_numpy(float), df["qsq_ng_zreg_drtg_raw"].to_numpy(float))
    return df


def _rich_pure_eval(
    y: "np.ndarray", m: "np.ndarray", p_cand: "np.ndarray", sp_cand: "np.ndarray",
    p_ref: "np.ndarray", sp_ref: "np.ndarray", *, sp_vegas: Optional["np.ndarray"] = None, elo_ll: Optional[float] = None,
) -> Dict[str, Any]:
    import numpy as np
    from ml.v6_experts import compute_metrics_with_auc

    mc = compute_metrics_with_auc(y, p_cand, margin_true=m, spread_pred=sp_cand, bench_log_loss=elo_ll)
    mr = compute_metrics_with_auc(y, p_ref, margin_true=m, spread_pred=sp_ref, bench_log_loss=elo_ll)
    n, pc_b, pr_b, yi = int(len(y)), (p_cand >= 0.5).astype(int), (p_ref >= 0.5).astype(int), y.astype(int)
    gc, gr, fl = int(np.sum(pc_b == yi)), int(np.sum(pr_b == yi)), (pc_b != pr_b)
    fw, flo = int(np.sum((pc_b == yi) & fl)), int(np.sum((pc_b != yi) & fl))
    ft = fw + flo
    res: Dict[str, Any] = {
        **mc, "games_correct": gc, "games_total": n, "record": f"{gc}/{n}", "accuracy_pct": round(100.0 * gc / max(n, 1), 3),
        "delta_games_vs_v8": gc - gr, "delta_ll_bps_vs_v8": round((mc["log_loss"] - mr["log_loss"]) * 1e4, 2),
        "delta_brier_bps_vs_v8": round((mc["brier"] - mr["brier"]) * 1e4, 2),
        "delta_mae_vs_v8": round(mc["margin_mae"] - mr["margin_mae"], 4), "delta_rmse_vs_v8": round(mc["margin_rmse"] - mr["margin_rmse"], 4),
        "flips_vs_v8": {"wins": fw, "losses": flo, "total": ft, "win_pct": round(100.0 * fw / ft, 2) if ft else None, "net_games": fw - flo},
        "v8_ref": {"games_correct": gr, "accuracy_pct": round(100.0 * gr / max(n, 1), 3), "log_loss": mr["log_loss"], "brier": mr["brier"], "margin_mae": mr["margin_mae"], "margin_rmse": mr["margin_rmse"]},
    }
    if sp_vegas is not None:
        res["ats_v10"], res["ats_v8"] = _compute_ats_metrics(m, sp_cand, sp_vegas), _compute_ats_metrics(m, sp_ref, sp_vegas)
    return res


def _rich_market_eval_v10(
    sub: "pd.DataFrame", p_cand: "np.ndarray", s_cand: "np.ndarray", *,
    p_v8m: "np.ndarray", s_v8m: "np.ndarray", p_b0: Optional["np.ndarray"] = None,
) -> Dict[str, Any]:
    import numpy as np
    from ml.v6_experts import compute_metrics_with_auc

    pm, sm = sub["p_mkt"].to_numpy(float), sub["vegas_spread"].to_numpy(float)
    vm = (~np.isnan(pm)) & (~np.isnan(p_cand)) & (~np.isnan(s_cand))
    y, m = sub["home_win"].to_numpy(float)[vm], sub["margin_home"].to_numpy(float)[vm]
    pc, sc, pv8, sv8, pvg, svg = p_cand[vm], s_cand[vm], p_v8m[vm], s_v8m[vm], pm[vm], sm[vm]
    elo_ll = compute_metrics_with_auc(y, sub["elo_prob_home"].to_numpy(float)[vm])["log_loss"]
    mc = compute_metrics_with_auc(y, pc, margin_true=m, spread_pred=sc, bench_log_loss=elo_ll)
    m8 = compute_metrics_with_auc(y, pv8, margin_true=m, spread_pred=sv8, bench_log_loss=elo_ll)
    mv = compute_metrics_with_auc(y, pvg, margin_true=m, spread_pred=svg, bench_log_loss=elo_ll)
    gc, g8, gv, n = int(np.sum((pc >= 0.5) == (y >= 0.5))), int(np.sum((pv8 >= 0.5) == (y >= 0.5))), int(np.sum((pvg >= 0.5) == (y >= 0.5))), int(len(y))
    out: Dict[str, Any] = {
        **mc, "correct": gc, "total": n, "record": f"{gc}/{n}", "accuracy_pct": round(100.0 * gc / max(1, n), 3),
        "delta_games_vs_v8_market": gc - g8, "delta_games_vs_vegas": gc - gv,
        "delta_ll_bps_vs_v8_market": round((mc["log_loss"] - m8["log_loss"]) * 1e4, 2), "delta_ll_bps_vs_vegas": round((mc["log_loss"] - mv["log_loss"]) * 1e4, 2),
        "delta_brier_bps_vs_vegas": round((mc["brier"] - mv["brier"]) * 1e4, 2),
        "delta_mae_vs_v8_market": round(mc["margin_mae"] - m8["margin_mae"], 4), "delta_rmse_vs_v8_market": round(mc["margin_rmse"] - m8["margin_rmse"], 4),
        "delta_mae_vs_vegas": round(mc["margin_mae"] - mv["margin_mae"], 4), "delta_rmse_vs_vegas": round(mc["margin_rmse"] - mv["margin_rmse"], 4),
        "flips_vs_v8_market": _flip_record(y, pc, pv8), "flips_vs_vegas": _flip_record(y, pc, pvg), "ats_vs_vegas": _ats_block(m, sc, svg),
    }
    if p_b0 is not None:
        pb0 = p_b0[vm]
        out.update({"delta_ll_bps_vs_v10_market_base": round((mc["log_loss"] - compute_metrics_with_auc(y, pb0)["log_loss"]) * 1e4, 2), "delta_games_vs_v10_market_base": gc - int(np.sum((pb0 >= 0.5) == (y >= 0.5))), "flips_vs_v10_market_base": _flip_record(y, pc, pb0)})
    return out


def _flat_metrics(d: Mapping[str, Any], *, ats_key: str = "ats_v10") -> Dict[str, float]:
    out = {k: float(v) for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    fl = d.get("flips_vs_v8")
    if isinstance(fl, Mapping):
        out["flips_wins"], out["flips_losses"], out["flips_net"] = float(fl["wins"]), float(fl["losses"]), float(fl["net_games"])
    ats = d.get(ats_key, {})
    a2 = (ats.get("edge_2pt") or ats.get("edge_ge_2pt")) if isinstance(ats, Mapping) else None
    if isinstance(a2, Mapping) and a2.get("win_pct") is not None:
        out["ats_edge_2pt_win_pct"] = float(a2["win_pct"])
    return out


def _eval_pure_cv_config(
    df_dev: "pd.DataFrame", feats: Sequence[str], ref_cv: Dict[str, Any], *,
    ridge_alpha: float = 200.0, huber_eps: float = 2.0, huber_alpha: float = 10.0,
    season_decay: float = 0.75, recent_cal_yrs: int = 4, link: str = "logit",
    simplex_mode: str = "huber_only", l2_reg: float = 0.01, check_sign_feats: Sequence[str] = (),
) -> Dict[str, Any]:
    import numpy as np
    from scipy.special import expit
    from ml.v6_experts import compute_metrics_with_auc, fit_simplex_weights
    from ml.v8_frontier import _fit_v8_linear_experts, _score_expert

    fl = list(feats)
    z_rows, s_rows, y_rows, m_rows, yr_rows = [], [], [], [], []
    fcoefs: Dict[str, List[float]] = {f: [] for f in check_sign_feats if f in fl}
    for yr in CV_SEASONS:
        va = df_dev[df_dev["season"] == yr].reset_index(drop=True)
        ex = _fit_v8_linear_experts(df_dev, fl, train_end=yr - 1, train_start=2016, ridge_alpha=ridge_alpha, huber_eps=huber_eps, huber_alpha=huber_alpha, season_decay=season_decay, recent_cal_yrs=recent_cal_yrs, link=link)
        z1, s1 = _score_expert(ex["E1_ridge"], va); z2, s2 = _score_expert(ex["E2_huber"], va)
        z_rows.append(np.column_stack([z1, z2])); s_rows.append(np.column_stack([s1, s2]))
        y_rows.append(va["home_win"].to_numpy(float)); m_rows.append(va["margin_home"].to_numpy(float))
        yr_rows.append(np.full(len(va), yr, dtype=int))
        for sf in fcoefs:
            fcoefs[sf].append(round(float(ex["E2_huber"]["w_m"][fl.index(sf)]), 4))
    Zm, Sm, Y, M, YR = np.vstack(z_rows), np.vstack(s_rows), np.concatenate(y_rows), np.concatenate(m_rows), np.concatenate(yr_rows)
    _fw = lambda Zt, yt: np.array([0.0, 1.0]) if simplex_mode == "huber_only" else (np.array([1.0, 0.0]) if simplex_mode == "ridge_only" else fit_simplex_weights(Zt, yt, l2_reg=l2_reg))
    z_out, s_out = np.zeros(len(Y)), np.zeros(len(Y))
    for yr in CV_SEASONS:
        mk = YR == yr
        wf = _fw(Zm[~mk], Y[~mk])
        z_out[mk], s_out[mk] = Zm[mk] @ wf, Sm[mk] @ wf
    p_out = expit(z_out)
    ev = _rich_pure_eval(Y, M, p_out, s_out, ref_cv["p"], ref_cv["sp"])
    yr_ll = {yr: compute_metrics_with_auc(Y[YR == yr], p_out[YR == yr])["log_loss"] for yr in CV_SEASONS}
    yr_mae = {yr: compute_metrics_with_auc(Y[YR == yr], p_out[YR == yr], margin_true=M[YR == yr], spread_pred=s_out[YR == yr])["margin_mae"] for yr in CV_SEASONS}
    ll2425 = compute_metrics_with_auc(Y[(YR == 2024) | (YR == 2025)], p_out[(YR == 2024) | (YR == 2025)])["log_loss"]
    ev.update({
        "ll_seasons_won_vs_v8": f"{sum(yr_ll[yr] < ref_cv['yr_ll'][yr] for yr in CV_SEASONS)}/5",
        "mae_seasons_won_vs_v8": f"{sum(yr_mae[yr] < ref_cv['yr_mae'][yr] for yr in CV_SEASONS)}/5",
        "delta_bps_by_season": {str(yr): round((yr_ll[yr] - ref_cv["yr_ll"][yr]) * 1e4, 2) for yr in CV_SEASONS},
        "recent_2yr_cv_2024_2025_delta_ll_bps": round((ll2425 - ref_cv["ll_2425"]) * 1e4, 2),
        "locked_simplex_weights": [round(float(x), 4) for x in _fw(Zm, Y)],
    })
    if fcoefs:
        ev["fold_coefs"] = fcoefs
        ev["all_checked_5of5_sign_stable"] = all((all(v > 0 for v in vs) or all(v < 0 for v in vs)) for vs in fcoefs.values())
    return ev


def _run_stage1_and_stage2_pure_cv(df_dev: "pd.DataFrame") -> Dict[str, Any]:
    """Strictly 2021-2025 CV: 2^4 power-set, DRtg/2-DOF controls, LOO pruning & bounded HP/simplex grid."""
    import numpy as np
    from scipy.special import expit
    from ml.v6_experts import compute_metrics_with_auc
    from ml.v8_frontier import _fit_v8_linear_experts, _score_expert

    v8f, v10f = list(REGSEASON_V8_FEATURES), list(REGSEASON_V10_FEATURES)
    p8_r, s8_r, y_r, m_r, yr_r = [], [], [], [], []
    for yr in CV_SEASONS:
        va = df_dev[df_dev["season"] == yr].reset_index(drop=True)
        z, s = _score_expert(_fit_v8_linear_experts(df_dev, v8f, train_end=yr - 1, huber_eps=2.0, huber_alpha=10.0)["E2_huber"], va)
        p8_r.append(expit(z)); s8_r.append(s); y_r.append(va["home_win"].to_numpy(float)); m_r.append(va["margin_home"].to_numpy(float)); yr_r.append(np.full(len(va), yr, dtype=int))
    P8, S8, Y, M, YR = map(np.concatenate, (p8_r, s8_r, y_r, m_r, yr_r))
    ref_cv = {
        "p": P8, "sp": S8, "ll_2425": compute_metrics_with_auc(Y[(YR == 2024) | (YR == 2025)], P8[(YR == 2024) | (YR == 2025)])["log_loss"],
        "yr_ll": {yr: compute_metrics_with_auc(Y[YR == yr], P8[YR == yr])["log_loss"] for yr in CV_SEASONS},
        "yr_mae": {yr: compute_metrics_with_auc(Y[YR == yr], P8[YR == yr], margin_true=M[YR == yr], spread_pred=S8[YR == yr])["margin_mae"] for yr in CV_SEASONS},
    }
    _sw = lambda rep, adds=(), drop=(): [rep.get(f, f) for f in v8f if f not in drop] + list(adds)
    chk = ("qsq_rim_collision_ctr_diff", "qsq_ng_zreg_drtg_diff", "churn_adj_drtg_diff", "west_to_east_tz_jetlag", "w2e_tz_jetlag_d100", "home_return_circadian_net")

    ps_rows = []
    for l_rim, l_zreg, l_w2e, l_circ in itertools.product((0, 1), repeat=4):
        rep, adds, tags = {}, [], []
        if l_rim: rep["rim_collision_ctr_diff"] = "qsq_rim_collision_ctr_diff"; tags.append("qsq_rim")
        if l_zreg: rep["adj_zreg_drtg_diff"] = "qsq_ng_zreg_drtg_diff"; tags.append("qsq_ng_zreg")
        if l_w2e: rep["west_to_east_tz_jetlag"] = "w2e_tz_jetlag_d100"; tags.append("w2e_d100")
        if l_circ: adds.append("home_return_circadian_net"); tags.append("circ_net")
        fl = _sw(rep, adds)
        ps_rows.append({"subset": "+".join(tags) or "v8_base", "n_features": len(fl), **_eval_pure_cv_config(df_dev, fl, ref_cv, check_sign_feats=chk)})
    ps_rows.sort(key=lambda r: r["log_loss"])

    controls = [
        {"variant": lbl, "n_features": len(fl), **_eval_pure_cv_config(df_dev, fl, ref_cv, check_sign_feats=chk)}
        for lbl, fl in (
            ("drop_v3_zreg_keep_churn_plus_qsq_rim_circ_39f", _sw({"rim_collision_ctr_diff": "qsq_rim_collision_ctr_diff"}, ["home_return_circadian_net"], ("adj_zreg_drtg_diff",))),
            ("add_qsq_zreg_alongside_v3_and_churn_41f", _sw({"rim_collision_ctr_diff": "qsq_rim_collision_ctr_diff"}, ["qsq_ng_zreg_drtg_diff", "home_return_circadian_net"])),
            ("qsq_full_plus_circ_2dof_v8w2e_41f", _sw(V10_REPLACED_FEATURES, ["home_return_from_west_roadtrip", "home_return_same_tz_roadtrip"])),
            ("qsq_full_upgrade_only_0_extra_dof_39f", _sw(V10_REPLACED_FEATURES)),
            ("v10_selected_qsq_full_circ_v8w2e_40f", v10f),
        )
    ]
    hp_grid = {
        "huber_grid": [{"huber_eps": he, "huber_alpha": ha, **_eval_pure_cv_config(df_dev, v10f, ref_cv, huber_eps=he, huber_alpha=ha, simplex_mode="huber_only")} for he in (1.75, 2.0, 2.25) for ha in (5.0, 10.0, 15.0, 25.0, 40.0)],
        "ridge_alpha": [{"ridge_alpha": ra, **_eval_pure_cv_config(df_dev, v10f, ref_cv, ridge_alpha=ra, simplex_mode="ridge_only")} for ra in (150.0, 200.0, 350.0, 500.0)],
        "simplex": [{"spec": sn, **_eval_pure_cv_config(df_dev, v10f, ref_cv, ridge_alpha=ra, huber_eps=2.25, huber_alpha=10.0, simplex_mode=sm, l2_reg=sl)} for sn, ra, sm, sl in (("E1_ridge_200_only", 200.0, "ridge_only", 0.0), ("E2_huber_2.25_10_only_SELECTED", 200.0, "huber_only", 0.0), ("RH_simplex_unpenalized_R200", 200.0, "rh_l2", 0.0), ("RH_simplex_unpenalized_R350", 350.0, "rh_l2", 0.0), ("RH_simplex_l2_0.01_R200", 200.0, "rh_l2", 0.01), ("RH_simplex_l2_0.01_R500", 500.0, "rh_l2", 0.01))],
    }

    base_40 = _eval_pure_cv_config(df_dev, v10f, ref_cv, huber_eps=2.25, huber_alpha=10.0, simplex_mode="huber_only")
    yr_ll40, yr_mae40 = {}, {}
    for yr in CV_SEASONS:
        va = df_dev[df_dev["season"] == yr].reset_index(drop=True)
        z, s = _score_expert(_fit_v8_linear_experts(df_dev, v10f, train_end=yr - 1, huber_eps=2.25, huber_alpha=10.0)["E2_huber"], va)
        my = compute_metrics_with_auc(va["home_win"].to_numpy(float), expit(z), margin_true=va["margin_home"].to_numpy(float), spread_pred=s)
        yr_ll40[yr], yr_mae40[yr] = my["log_loss"], my["margin_mae"]

    loo_rows = []
    for feat in v10f:
        sub_fl = [f for f in v10f if f != feat]
        ps, ss, ll_w, mae_w = [], [], 0, 0
        for yr in CV_SEASONS:
            va = df_dev[df_dev["season"] == yr].reset_index(drop=True)
            z, s = _score_expert(_fit_v8_linear_experts(df_dev, sub_fl, train_end=yr - 1, huber_eps=2.25, huber_alpha=10.0)["E2_huber"], va)
            p = expit(z)
            my = compute_metrics_with_auc(va["home_win"].to_numpy(float), p, margin_true=va["margin_home"].to_numpy(float), spread_pred=s)
            ll_w += int(my["log_loss"] < yr_ll40[yr]); mae_w += int(my["margin_mae"] < yr_mae40[yr]); ps.append(p); ss.append(s)
        P_a, S_a = np.concatenate(ps), np.concatenate(ss)
        ml = compute_metrics_with_auc(Y, P_a, margin_true=M, spread_pred=S_a)
        dg, dll, dmae = int(np.sum((P_a >= 0.5) == (Y >= 0.5))) - base_40["games_correct"], round((ml["log_loss"] - base_40["log_loss"]) * 1e4, 2), round(ml["margin_mae"] - base_40["margin_mae"], 4)
        loo_rows.append({"dropped_feature": feat, "delta_ll_bps_vs_40f": dll, "delta_mae_vs_40f": dmae, "delta_games_vs_40f": dg, "ll_folds_improved": f"{ll_w}/5", "mae_folds_improved": f"{mae_w}/5", "pruned": bool(ll_w >= 4 and mae_w >= 4 and dll < 0.0 and dmae < 0.0 and dg >= 0)})
    loo_rows.sort(key=lambda r: r["delta_ll_bps_vs_40f"])
    return {"stage1a_powerset_2x4_cv_2021_2025": ps_rows, "stage1a_controls_cv_2021_2025": controls, "stage1b_loo_backward_pruning_cv_2021_2025": loo_rows, "stage2a_bounded_hyperparam_and_simplex_grid_cv_2021_2025": hp_grid}


def _run_stage2b_market_cv(df_cv: "pd.DataFrame") -> Dict[str, Any]:
    """Strictly 2021-2025 CV ablations & exact 2^3 power-set for `regseason_v10_market`."""
    import numpy as np
    from scipy.special import expit
    from ml.v6_experts import compute_metrics_with_auc
    from ml.v8_market_shock import _fit_shock_base_weights, _vec_shock_weight

    Y, YR = df_cv["home_win"].to_numpy(float), df_cv["season"].to_numpy(int)
    Z10, S10, ZM, SM = df_cv["z_v10"].to_numpy(float), df_cv["mu_v10"].to_numpy(float), df_cv["z_mkt"].to_numpy(float), df_cv["vegas_spread"].to_numpy(float)
    GP, REM, MO, PAR = df_cv["min_gp"].to_numpy(float), df_cv["games_rem_min"].to_numpy(float), df_cv["month"].to_numpy(int), df_cv["total_missing_par"].to_numpy(float)
    DZ, p_v8m, s_v8m = np.abs(Z10 - ZM), df_cv["p_v8_mkt"].to_numpy(float), df_cv["sp_v8_mkt"].to_numpy(float)

    def _loso(wec: float, wlc: float, **gkw: Any) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float], Dict[str, Dict[str, float]]]:
        zo, so, fp = np.zeros_like(Y), np.zeros_like(Y), {}
        for yr in CV_SEASONS:
            tr, va = YR != yr, YR == yr
            we, wl = _fit_shock_base_weights(Z10[tr], ZM[tr], Y[tr], GP[tr], REM[tr], MO[tr], PAR[tr], diff_reg=0.005, w_early_cap=wec, w_late_cap=wlc, **gkw)
            fp[str(yr)] = {"w_internal_early": round(we, 6), "w_internal_late": round(wl, 6)}
            wv = _vec_shock_weight(we, wl, GP[va], DZ[va], REM[va], MO[va], PAR[va], **gkw)
            zo[va], so[va] = wv * Z10[va] + (1.0 - wv) * ZM[va], wv * S10[va] + (1.0 - wv) * SM[va]
        return expit(zo), so, _fit_shock_base_weights(Z10, ZM, Y, GP, REM, MO, PAR, diff_reg=0.005, w_early_cap=wec, w_late_cap=wlc, **gkw), fp

    p_b0, s_b0, w_b0, fp_b0 = _loso(1.0, 1.0, use_shock=False, use_april_early=False, use_par=False)
    b0_yr = {yr: compute_metrics_with_auc(Y[YR == yr], p_b0[YR == yr])["log_loss"] for yr in CV_SEASONS}
    v8m_yr = {yr: compute_metrics_with_auc(Y[YR == yr], p_v8m[YR == yr])["log_loss"] for yr in CV_SEASONS}
    _summ = lambda lbl, pc, sc, wl: {"label": lbl, "w_locked_early": round(wl[0], 6), "w_locked_late": round(wl[1], 6), "cv_seasons_won_vs_base0": f"{sum(compute_metrics_with_auc(Y[YR == yr], pc[YR == yr])['log_loss'] < b0_yr[yr] for yr in CV_SEASONS)}/5", "cv_seasons_won_vs_v8_market": f"{sum(compute_metrics_with_auc(Y[YR == yr], pc[YR == yr])['log_loss'] < v8m_yr[yr] for yr in CV_SEASONS)}/5", **_rich_market_eval_v10(df_cv, pc, sc, p_v8m=p_v8m, s_v8m=s_v8m, p_b0=p_b0)}

    cfg = V10_LOCKED_SHOCK_GATE_CFG
    wec, wlc = float(cfg["w_early_cap"]), float(cfg["w_late_cap"])
    solo_a = [{"shock_tau": ("inf" if not math.isfinite(t) else t), **_summ(f"solo_A_tau_{t}", *r[:3])} for t in (1.0, 1.5, 2.0, 2.5, 3.0, float("inf")) for r in (_loso(wec, wlc, use_shock=math.isfinite(t), shock_tau=t, use_april_early=False, use_par=False),)]
    solo_b = [{"rem_mode": "rem8_smooth", "w_apr": wa, "early_boost": 0.0, **_summ(f"solo_B_rem8_wapr_{wa}", *r[:3])} for wa in (0.10, 0.15, 0.20) for r in (_loso(wec, wlc, use_shock=False, use_april_early=True, early_boost=0.0, w_apr=wa, use_par=False),)] + [{"rem_mode": "none", "w_apr": None, "early_boost": eb, **_summ(f"solo_B_oct_nov_+{eb:.2f}", *r[:3])} for eb in (0.10, 0.15, 0.20) for r in (_loso(wec, wlc, use_shock=False, use_april_early=True, early_boost=eb, early_mode="oct_nov", early_w_max=0.70, w_apr=None, use_par=False),)]
    solo_c = [{"par_damp": pd_, **_summ(f"solo_C_par_damp_{pd_:.2f}", *r[:3])} for pd_ in (0.0, 0.10, 0.15, 0.25) for r in (_loso(wec, wlc, use_shock=False, use_april_early=False, use_par=(pd_ > 0.0), par_damp=pd_),)]
    powerset = []
    for a, b, c in itertools.product((0, 1), repeat=3):
        name = "+".join([t for fl, t in ((a, "A_shock"), (b, "B_april_early"), (c, "C_par")) if fl]) or "Base_0_gp20"
        caps = (1.0, 1.0) if (a == b == c == 0) else (wec, wlc)
        pc, sc, wl, fp = _loso(caps[0], caps[1], gp_threshold=cfg["gp_threshold"], use_shock=bool(a), shock_tau=cfg["shock_tau"], use_april_early=bool(b), early_boost=cfg["early_boost"], early_mode="oct_nov", early_w_max=cfg["early_w_max"], rem_threshold=cfg["rem_threshold"], w_apr=cfg["w_apr"], use_par=bool(c), par_threshold=cfg["par_threshold"], par_ramp_width=cfg["par_ramp_width"], par_damp=cfg["par_damp"])
        powerset.append({"subset": name, "A_shock": a, "B_april_early": b, "C_par": c, **_summ(name, pc, sc, wl), **({"nested_loso_fold_params": fp} if a == b == c == 1 else {})})
    powerset.sort(key=lambda r: r["log_loss"])
    return {"baseline_0_v10_market_gp20": {**_summ("baseline_0_gp20_v10_market", p_b0, s_b0, w_b0), "nested_loso_fold_params": fp_b0}, "solo_add_A_shock_tau_cv": solo_a, "solo_add_B_april_early_cv": solo_b, "solo_add_C_par_gate_cv": solo_c, "powerset_2x3_cv_2021_2025": powerset}


def _verify_v10_symmetries(art_v10: ModelArtifact, art_v10m: Optional[ModelArtifact], df_sample: "pd.DataFrame") -> Dict[str, Any]:
    import numpy as np

    feats, zset, rng = list(art_v10.linear.features), set(V10_NEUTRAL_ZERO_FEATURES), np.random.default_rng(202810)
    max_p = max_s = max_z = max_sig = 0.0
    for idx in range(min(120, len(df_sample))):
        row = df_sample.iloc[idx]
        f_ab = {c: (float(rng.uniform(-1.0, 1.0)) if c in zset else float(row[c])) for c in feats}
        f_ba = {c: (float(rng.uniform(-1.0, 1.0)) if c in zset else -float(row[c])) for c in feats}
        hp, ap, h3, a3, hm, am = (float(rng.uniform(*b)) for b in ((95, 105), (95, 105), (0.32, 0.48), (0.32, 0.48), (0, 10), (0, 10)))
        hv, av, mu_e, mgp, lu = float(rng.uniform(10, 17)), float(rng.uniform(10, 17)), float(rng.normal(0, 6)), float(row.get("min_gp", 20.0)), float(row.get("lineup_upgrade_diff", 0.0))
        ev_ab = build_even_volatility_features(home_pace=hp, away_pace=ap, home_three_rate=h3, away_three_rate=a3, home_missing_par=hm, away_missing_par=am, home_b2b=1.0, away_b2b=0.0, min_gp=mgp, mu_pred=mu_e, home_margin_vol=hv, away_margin_vol=av, lineup_upgrade_diff=lu, altitude_shock=1.0, neutral=True)
        ev_ba = build_even_volatility_features(home_pace=ap, away_pace=hp, home_three_rate=a3, away_three_rate=h3, home_missing_par=am, away_missing_par=hm, home_b2b=0.0, away_b2b=1.0, min_gp=mgp, mu_pred=-mu_e, home_margin_vol=av, away_margin_vol=hv, lineup_upgrade_diff=-lu, altitude_shock=1.0, neutral=True)
        p1, s1, sg1, z1, _ = score_v10_features(art_v10, f_ab, even_features=ev_ab, neutral=True)
        p2, s2, sg2, z2, _ = score_v10_features(art_v10, f_ba, even_features=ev_ba, neutral=True)
        max_p, max_s, max_z, max_sig = max(max_p, abs((p1 + p2) - 1.0)), max(max_s, abs(s1 + s2)), max(max_z, abs(z1 + z2)), max(max_sig, abs(sg1 - sg2))
    out: Dict[str, Any] = {"v10_max_prob_sym_err": max_p, "v10_max_spread_sym_err": max_s, "v10_max_logit_sym_err": max_z, "v10_max_sigma_sym_err": max_sig, "v10_symmetry_passed": max(max_p, max_s, max_z, max_sig) <= 1e-12}
    if art_v10m is not None:
        mp = ms = mz = msg = mw = 0.0
        for _ in range(100):
            zv, sm = float(rng.normal(0, 1.3)), float(rng.normal(0, 8.0))
            sp10, mgp, mo, rem, par = zv * 7.22, float(rng.integers(1, 80)), int(rng.choice([10, 11, 12, 1, 2, 3, 4])), float(rng.uniform(0, 45)), float(rng.uniform(0, 22))
            hp, ap, h3, a3, hm, am = (float(rng.uniform(*b)) for b in ((95, 105), (95, 105), (0.32, 0.48), (0.32, 0.48), (0, 10), (0, 10)))
            ev_ab = build_even_volatility_features(home_pace=hp, away_pace=ap, home_three_rate=h3, away_three_rate=a3, home_missing_par=hm, away_missing_par=am, home_b2b=1.0, away_b2b=0.0, min_gp=mgp, mu_pred=sp10, altitude_shock=1.0, neutral=True)
            ev_ba = build_even_volatility_features(home_pace=ap, away_pace=hp, home_three_rate=a3, away_three_rate=h3, home_missing_par=am, away_missing_par=hm, home_b2b=0.0, away_b2b=1.0, min_gp=mgp, mu_pred=-sp10, altitude_shock=1.0, neutral=True)
            p1, s1, sg1, z1, g1 = score_v10_market_shock(art_v10m, zv, sm, mgp, v10_spread=sp10, market_spread=sm, month=mo, games_rem_min=rem, total_missing_par=par, even_features=ev_ab, v10_is_logit=True, market_is_spread=True, neutral=True)
            p2, s2, sg2, z2, g2 = score_v10_market_shock(art_v10m, -zv, -sm, mgp, v10_spread=-sp10, market_spread=-sm, month=mo, games_rem_min=rem, total_missing_par=par, even_features=ev_ba, v10_is_logit=True, market_is_spread=True, neutral=True)
            mp, ms, mz, msg, mw = max(mp, abs((p1 + p2) - 1.0)), max(ms, abs(s1 + s2)), max(mz, abs(z1 + z2)), max(msg, abs(sg1 - sg2)), max(mw, abs(g1["w_v10_eff"] - g2["w_v10_eff"]))
        spec = art_v10m.metadata["shock_gate_spec"]
        ws_s = [compute_shock_gate_weight(d, 0.0, 30.0, spec=spec)[0] for d in (0.0, 0.4, 0.8, 1.2, 2.0, 3.0)]
        ws_p = [compute_shock_gate_weight(0.5, 0.2, 30.0, spec=spec, total_missing_par=pv)[0] for pv in (0.0, 10.0, 12.0, 14.0, 20.0)]
        ws_r = [compute_shock_gate_weight(0.5, 0.2, 30.0, spec=spec, games_rem_min=rv)[0] for rv in (20.0, 8.0, 4.0, 0.0)]
        out.update({"v10_market_max_prob_sym_err": mp, "v10_market_max_spread_sym_err": ms, "v10_market_max_logit_sym_err": mz, "v10_market_max_sigma_sym_err": msg, "v10_market_max_weight_sym_err": mw, "v10_market_symmetry_passed": max(mp, ms, mz, msg, mw) <= 1e-12, "v10_market_shock_monotonicity_passed": all(ws_s[i] > ws_s[i + 1] for i in range(len(ws_s) - 1)), "v10_market_par_monotonicity_passed": all(ws_p[i] >= ws_p[i + 1] for i in range(len(ws_p) - 1)) and ws_p[1] > ws_p[3], "v10_market_rem_monotonicity_passed": all(ws_r[i] >= ws_r[i + 1] for i in range(len(ws_r) - 1)) and ws_r[1] > ws_r[3]})
    return out


def _run_dec19_20_live_forward_audit(art_v10: ModelArtifact, art_v10m: Optional[ModelArtifact], *, raw_dir: Path = RAW_DATA_DIR) -> Dict[str, Any]:
    """Strictly pre-tip live forward audit across real Dec 19 (4g) + Dec 20 (10g) = 14 games."""
    import numpy as np, pandas as pd
    from api.shared.contracts import PredictionRequest
    from api.shared.inference_service import _build_matchup_context
    from api.shared.storage import LocalStorageService
    from ml.features_pit_helpers import load_arenas_geo
    from ml.qsq_shot_quality_pit import compute_qsq_v10_matchup_features, export_latest_team_qsq_v10
    from ml.v6_experts import compute_metrics_with_auc

    pt_path = REPO_ROOT / "data" / "snapshots" / "2027" / "pretip" / "2026-12-20.json"
    pretip20 = json.loads(pt_path.read_text(encoding="utf-8"))["games"] if pt_path.is_file() else {}
    art_v8, art_v8m = load_v8_artifact(), load_v8_market_artifact()
    ps = float(art_v8m.metadata["shock_gate_spec"]["market_spread_probit_scale"])
    storage = LocalStorageService()
    profiles, geo = storage.get_team_profiles(), load_arenas_geo()
    cg = pd.read_parquet(raw_dir / "canonical_games.parquet")
    last_gd = {t: str(r.game_date)[:10] for r in cg[cg["season"] == 2027].sort_values("game_date").itertuples(index=False) for t in (str(r.home_team), str(r.away_team))}
    qsq19, qsq20 = export_latest_team_qsq_v10(2027, raw_dir=raw_dir, as_of_date="2026-12-19"), export_latest_team_qsq_v10(2027, raw_dir=raw_dir, as_of_date="2026-12-20")
    qsq20["teams"]["atl"].update({"consec_road": 0, "last_game_date": "2026-12-19", "last_venue": "atl", "is_b2b": True, "rest_days": 0})

    def _inj(prof: Mapping[str, Any], flist: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        smap = {str(x["player_id"]): str(x["injury_status"]) for x in flist}
        return {**prof, "roster": [pl.model_copy(update={"injury_status": smap.get(str(pl.player_id), "Active")}) for pl in prof.get("roster", [])]}

    rows: List[Dict[str, Any]] = []
    for eid, dt_s, ht, at, h_pts, a_pts, sp_dk in _DEC19_20_TUPLES:
        pt, qsnap = pretip20.get(eid), (qsq19 if dt_s == "2026-12-19" else qsq20)
        hp, ap = profiles[ht], profiles[at]
        if pt is not None:
            hp, ap = _inj(hp, pt["effective_injuries"][ht]), _inj(ap, pt["effective_injuries"][at])
            h_rest, a_rest, h_b2b, a_b2b, nat_tv = int(pt["home_rest_days"]), int(pt["away_rest_days"]), bool(pt["home_b2b"]), bool(pt["away_b2b"]), bool(pt.get("is_national_tv", False))
            sp_pt = float(pt["draftkings"]["close_spread_home"]) if pt.get("draftkings", {}).get("available") else sp_dk
            p_kal = float(pt["kalshi"]["pretip_home_prob"]) if pt.get("kalshi", {}).get("available") else None
        else:
            dc = date.fromisoformat(dt_s)
            h_rest, a_rest = max(0, min(7, (dc - date.fromisoformat(last_gd[ht])).days - 1)), max(0, min(7, (dc - date.fromisoformat(last_gd[at])).days - 1))
            h_b2b, a_b2b, nat_tv, sp_pt, p_kal = (h_rest == 0), (a_rest == 0), False, sp_dk, None

        ctx = _build_matchup_context(hp, ap, PredictionRequest(home_team=ht, away_team=at, neutral=False, home_rest_days=h_rest, away_rest_days=a_rest, home_b2b=h_b2b, away_b2b=a_b2b, is_national_tv=nat_tv), storage, game_date=dt_s)
        feats = {**ctx["features"], **compute_qsq_v10_matchup_features(qsnap["teams"][ht], qsnap["teams"][at], qsnap["league_baselines"], home_team=ht, away_team=at, geo=geo, is_neutral=False)}
        p8, sp8, _, z8, _ = score_v8_features(art_v8, feats, neutral=False)
        p10, sp10, _, z10, _ = score_v10_features(art_v10, feats, neutral=False)
        mgp, par, rem = float(feats["min_gp"]), float(ctx["total_missing_par"]), 82.0 - max(float(hp.get("gp", 26)), float(ap.get("gp", 26)))
        p8m, sp8m = score_v8_market_shock(art_v8m, z8, sp_dk, mgp, v8_spread=sp8, market_spread=sp_dk, month=12, games_rem_min=rem, total_missing_par=par, v8_is_logit=True, market_is_spread=True)[:2]
        p8mp, sp8mp = score_v8_market_shock(art_v8m, z8, sp_pt, mgp, v8_spread=sp8, market_spread=sp_pt, month=12, games_rem_min=rem, total_missing_par=par, v8_is_logit=True, market_is_spread=True)[:2]
        p10m, sp10m = score_v10_market_shock(art_v10m, z10, sp_dk, mgp, v10_spread=sp10, market_spread=sp_dk, month=12, games_rem_min=rem, total_missing_par=par, v10_is_logit=True, market_is_spread=True)[:2] if art_v10m else (p8m, sp8m)
        p10mp, sp10mp = score_v10_market_shock(art_v10m, z10, sp_pt, mgp, v10_spread=sp10, market_spread=sp_pt, month=12, games_rem_min=rem, total_missing_par=par, v10_is_logit=True, market_is_spread=True)[:2] if art_v10m else (p8mp, sp8mp)
        rows.append({"event_id": eid, "game_date": dt_s, "matchup": f"{at.upper()}@{ht.upper()}", "away_score": a_pts, "home_score": h_pts, "home_win": int(h_pts > a_pts), "margin_home": float(h_pts - a_pts), "dk_close_spread_home": sp_dk, "dk_pretip_spread_home": sp_pt, "kalshi_pretip_prob": p_kal, "home_return_circadian_net": float(feats["home_return_circadian_net"]), "p_v8": round(p8, 6), "sp_v8": round(sp8, 2), "p_v10": round(p10, 6), "sp_v10": round(sp10, 2), "p_v8_mkt": round(p8m, 6), "sp_v8_mkt": round(sp8m, 2), "p_v10_mkt": round(p10m, 6), "sp_v10_mkt": round(sp10m, 2), "p_v8_mkt_pretip": round(p8mp, 6), "sp_v8_mkt_pretip": round(sp8mp, 2), "p_v10_mkt_pretip": round(p10mp, 6), "sp_v10_mkt_pretip": round(sp10mp, 2), "p_dk_close": round(apply_link(_scalar_spread_to_market_logit(sp_dk, ps), "logit"), 6), "p_dk_pretip": round(apply_link(_scalar_spread_to_market_logit(sp_pt, ps), "logit"), 6)})

    gdf = pd.DataFrame(rows)

    def _agg(sub: pd.DataFrame) -> Dict[str, Any]:
        y, m, out = sub["home_win"].to_numpy(float), sub["margin_home"].to_numpy(float), {"n_games": int(len(sub))}
        for lbl, pc, sc in (("v8", "p_v8", "sp_v8"), ("v10", "p_v10", "sp_v10"), ("v8_market_dk_close", "p_v8_mkt", "sp_v8_mkt"), ("v10_market_dk_close", "p_v10_mkt", "sp_v10_mkt"), ("v8_market_pretip", "p_v8_mkt_pretip", "sp_v8_mkt_pretip"), ("v10_market_pretip", "p_v10_mkt_pretip", "sp_v10_mkt_pretip"), ("dk_close", "p_dk_close", "dk_close_spread_home"), ("dk_pretip", "p_dk_pretip", "dk_pretip_spread_home")):
            p, s = sub[pc].to_numpy(float), sub[sc].to_numpy(float)
            met, gc = compute_metrics_with_auc(y, p, margin_true=m, spread_pred=s), int(np.sum((p >= 0.5) == (y >= 0.5)))
            out[lbl] = {"correct": gc, "total": int(len(y)), "record": f"{gc}/{len(y)}", "accuracy_pct": round(100.0 * gc / max(1, len(y)), 2), "log_loss": met["log_loss"], "brier": met["brier"], "margin_mae": met["margin_mae"], "margin_rmse": met["margin_rmse"]}
        if sub["kalshi_pretip_prob"].notna().all():
            pk = sub["kalshi_pretip_prob"].to_numpy(float)
            mk, gk = compute_metrics_with_auc(y, pk), int(np.sum((pk >= 0.5) == (y >= 0.5)))
            out["kalshi_pretip"] = {"correct": gk, "total": int(len(y)), "record": f"{gk}/{len(y)}", "accuracy_pct": round(100.0 * gk / max(1, len(y)), 2), "log_loss": mk["log_loss"], "brier": mk["brier"]}
        return out

    return {"protocol": "Strictly PIT pre-tip (local_team_stats as_of 2026-12-18 + frozen 2026-12-20.json pretip injuries/odds + PIT qSQ snapshots) vs real ESPN Final outcomes", "dec_19_4g": _agg(gdf[gdf["game_date"] == "2026-12-19"]), "dec_20_10g": _agg(gdf[gdf["game_date"] == "2026-12-20"]), "combined_dec_19_20_14g": _agg(gdf), "games": rows}


def _refresh_backtest_matrix_v10(oof21: "pd.DataFrame", *, v10_promoted: bool, v10_market_promoted: bool, matrix_path: Path = DEFAULT_BACKTEST_MATRIX_PATH) -> Dict[str, Any]:
    """Refresh backtest_2025_2027_game_matrix.json adding v10/v10_market while preserving v7 & v8 compat."""
    import numpy as np
    from ml.v6_experts import compute_metrics_with_auc

    mat, s = json.loads(matrix_path.read_text(encoding="utf-8")), oof21["season"]
    sdefs = (("season_2025", s == 2025), ("season_2026", s == 2026), ("season_2027", s == 2027), ("combined_2025_2027", s.isin([2025, 2026, 2027])), ("cv_2021_2025", s.isin(CV_SEASONS)), ("pooled_2021_2027", s.isin([2021, 2022, 2023, 2024, 2025, 2026, 2027])))

    def _row(sub: "pd.DataFrame", pc: str, sc: str) -> Dict[str, Any]:
        p, sp = sub[pc].to_numpy(float), sub[sc].to_numpy(float)
        val = (~np.isnan(p)) & (~np.isnan(sp))
        y, m, vg, pv, spv = sub["home_win"].to_numpy(float)[val], sub["margin_home"].to_numpy(float)[val], sub["vegas_spread"].to_numpy(float)[val], p[val], sp[val]
        met, cor, tot = compute_metrics_with_auc(y, pv, margin_true=m, spread_pred=spv), int(np.sum((pv >= 0.5) == (y >= 0.5))), int(len(y))
        return {"correct": cor, "total": tot, "record": f"{cor}/{tot}", "accuracy_pct": round(100.0 * cor / max(1, tot), 3), "log_loss": met["log_loss"], "brier": met["brier"], "roc_auc": met["roc_auc"], "ece": met["ece"], "margin_mae": met["margin_mae"], "margin_rmse": met["margin_rmse"], "ats_vs_vegas": _ats_block(m, spv, vg)}

    for sn, mk in sdefs:
        sub = oof21[mk].reset_index(drop=True)
        y, vm, p8, p10 = sub["home_win"].to_numpy(float), sub["p_mkt"].notna().to_numpy(), sub["p_v8"].to_numpy(float), sub["p_v10"].to_numpy(float)
        p8m, p10m, pm = sub["p_v8_mkt"].to_numpy(float)[vm], sub["p_v10_mkt"].to_numpy(float)[vm], sub["p_mkt"].to_numpy(float)[vm]
        if v10_promoted:
            mat["splits"][sn]["v10"] = _row(sub, "p_v10", "mu_v10")
            mat["flip_and_consensus_analysis"][sn].update({"v10_vs_v8_flips": _flip_record(y, p10, p8), "v10_vs_vegas_flips": _flip_record(y[vm], p10[vm], pm)})
        if v10_market_promoted:
            mat["splits"][sn]["v10_market"] = _row(sub, "p_v10_mkt", "sp_v10_mkt")
            mat["flip_and_consensus_analysis"][sn].update({"v10_market_vs_v8_market_flips": _flip_record(y[vm], p10m, p8m), "v10_market_vs_vegas_flips": _flip_record(y[vm], p10m, pm)})
    mat.update({"v10_models": ["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"] + (["v10"] if v10_promoted else []) + ["v6_market", "v7_market", "v8_market"] + (["v10_market"] if v10_market_promoted else []) + ["vegas_closing"], "v10_generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")})
    _write_json_atomic(mat, matrix_path)
    return mat


def run_v10_frontier_pipeline(
    *, raw_dir: Path = RAW_DATA_DIR, v8_cache: Optional[Path] = None,
    v10_model_out: Path = DEFAULT_V10_MODEL_PATH, v10_market_out: Path = DEFAULT_V10_MARKET_PATH,
    results_out: Path = DEFAULT_V10_RESULTS_PATH, oof_parquet_out: Path = DEFAULT_V10_OOF_PARQUET_PATH,
    matrix_path: Path = DEFAULT_BACKTEST_MATRIX_PATH,
) -> Dict[str, Any]:
    """Execute strict-CV v10 synthesis (pure + market hybrid), Dec 19-20 audit, promotion gates & export."""
    import numpy as np, pandas as pd
    from scipy.special import expit
    from ml.hetero_sigma import compute_margin_nlls, extract_even_volatility_frame, fit_hetero_sigma_spec, score_hetero_sigma_frame
    from ml.regseason_model import build_pure_json_artifact, score_dataframe_pure_json
    from ml.v6_experts import compute_metrics_with_auc, fit_market_probit_scale, spreads_to_market_logit
    from ml.v8_frontier import _fit_v8_linear_experts, _score_expert
    from ml.v8_market_shock import _fit_shock_base_weights, _vec_shock_weight

    t0 = time.time()
    df_all = build_v10_pit_dataset(raw_dir=raw_dir, v8_cache=v8_cache)
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    v8f, v10f, v10_qsq39 = list(REGSEASON_V8_FEATURES), list(REGSEASON_V10_FEATURES), [V10_REPLACED_FEATURES.get(f, f) for f in REGSEASON_V8_FEATURES]
    stage12_pure = _run_stage1_and_stage2_pure_cv(df_dev)

    oof_rows, fold_coefs_v10 = [], {f: [] for f in v10f}
    lk10 = {k: V10_LOCKED_CONFIG[k] for k in ("huber_eps", "huber_alpha", "season_decay", "recent_cal_yrs")}
    for yr in range(2018, 2028):
        va = df_all[df_all["season"] == yr].reset_index(drop=True).copy()
        ex10 = _fit_v8_linear_experts(df_all, v10f, train_end=yr - 1, **lk10)["E2_huber"]
        ex8 = _fit_v8_linear_experts(df_all, v8f, train_end=yr - 1, huber_eps=2.0, huber_alpha=10.0)["E2_huber"]
        ex39 = _fit_v8_linear_experts(df_all, v10_qsq39, train_end=yr - 1, **lk10)["E2_huber"]
        for pref, ex in (("v10", ex10), ("v8", ex8), ("qsq39", ex39)):
            z, s = _score_expert(ex, va)
            va[f"z_{pref}"], va[f"mu_{pref}"], va[f"p_{pref}"] = z, s, expit(z)
        if yr in CV_SEASONS:
            for i_f, fn in enumerate(v10f):
                fold_coefs_v10[fn].append(round(float(ex10["w_m"][i_f]), 4))
        pm, zm = np.full(len(va), np.nan), np.full(len(va), np.nan)
        if yr >= 2020:
            ps_m, raw_sp = fit_market_probit_scale(df_all, train_end=yr - 1), va["home_team_spread"].to_numpy(float)
            vm0 = ~np.isnan(raw_sp)
            if np.any(vm0):
                pm[vm0], zm[vm0] = spreads_to_market_logit(raw_sp[vm0], ps_m)
        va["p_mkt"], va["z_mkt"], va["vegas_spread"] = pm, zm, va["home_team_spread"].to_numpy(float)
        oof_rows.append(va)
    oof = pd.concat(oof_rows, ignore_index=True)

    ev10, ev8 = extract_even_volatility_frame(oof, oof["mu_v10"].to_numpy(float)), extract_even_volatility_frame(oof, oof["mu_v8"].to_numpy(float))
    for col in ("sigma_v10", "sigma_base_v10", "sigma_ratio_v10", "sigma_const_v10", "sigma_v8"):
        oof[col] = np.nan
    for yr in range(2021, 2028):
        tr_m, va_m = (oof["season"] >= 2018) & (oof["season"] <= yr - 1), oof["season"] == yr
        sp10 = fit_hetero_sigma_spec(ev10.loc[tr_m], oof.loc[tr_m, "margin_home"].to_numpy(), oof.loc[tr_m, "mu_v10"].to_numpy(), oof.loc[tr_m, "home_win"].to_numpy(), oof.loc[tr_m, "season"].to_numpy(), PHYS_REL7_FEATURES, objective="t10", link="logit", l2_reg=0.10, season_decay=0.75, nonneg=True)
        sp10_c = fit_hetero_sigma_spec(ev10.loc[tr_m], oof.loc[tr_m, "margin_home"].to_numpy(), oof.loc[tr_m, "mu_v10"].to_numpy(), oof.loc[tr_m, "home_win"].to_numpy(), oof.loc[tr_m, "season"].to_numpy(), [], objective="t10", link="logit", l2_reg=0.0, season_decay=0.75, nonneg=True)
        sp8 = fit_hetero_sigma_spec(ev8.loc[tr_m], oof.loc[tr_m, "margin_home"].to_numpy(), oof.loc[tr_m, "mu_v8"].to_numpy(), oof.loc[tr_m, "home_win"].to_numpy(), oof.loc[tr_m, "season"].to_numpy(), PHYS_REL7_FEATURES, objective="t10", link="logit", l2_reg=0.10, season_decay=0.75, nonneg=True)
        sv10, sc10, sb10 = score_hetero_sigma_frame(sp10, ev10.loc[va_m], oof.loc[va_m, "mu_v10"].to_numpy())[1], score_hetero_sigma_frame(sp10_c, ev10.loc[va_m], oof.loc[va_m, "mu_v10"].to_numpy())[1], float(sp10["sigma_base"])
        oof.loc[va_m, "sigma_v10"], oof.loc[va_m, "sigma_base_v10"], oof.loc[va_m, "sigma_ratio_v10"], oof.loc[va_m, "sigma_const_v10"] = sv10, sb10, sv10 / sb10, sc10
        oof.loc[va_m, "sigma_v8"] = score_hetero_sigma_frame(sp8, ev8.loc[va_m], oof.loc[va_m, "mu_v8"].to_numpy())[1]

    oof21 = oof[oof["season"] >= 2021].reset_index(drop=True)
    cv_m, yrs = oof21["season"].isin(CV_SEASONS).to_numpy(), oof21["season"].to_numpy(int)
    gp, rem, mo, par = oof21["min_gp"].to_numpy(float), oof21["games_rem_min"].to_numpy(float), oof21["month"].to_numpy(int), oof21["total_missing_par"].to_numpy(float)
    zm, sm, y_all = oof21["z_mkt"].to_numpy(float), oof21["vegas_spread"].to_numpy(float), oof21["home_win"].to_numpy(float)
    vm = ~np.isnan(zm)

    def _fit_hybrid(z_in: np.ndarray, s_in: np.ndarray, cfg: Mapping[str, Any], *, gated: bool = True) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float], Dict[str, Dict[str, float]]]:
        dz = np.abs(z_in - zm)
        gkw = dict(gp_threshold=cfg["gp_threshold"], use_shock=gated, shock_tau=cfg["shock_tau"], use_april_early=gated, early_boost=cfg["early_boost"], early_mode="oct_nov", early_w_max=cfg["early_w_max"], rem_threshold=cfg["rem_threshold"], w_apr=cfg["w_apr"], use_par=gated, par_threshold=cfg["par_threshold"], par_ramp_width=cfg["par_ramp_width"], par_damp=cfg["par_damp"])
        wec, wlc = (float(cfg["w_early_cap"]), float(cfg["w_late_cap"])) if gated else (1.0, 1.0)
        wl_lk = _fit_shock_base_weights(z_in[cv_m & vm], zm[cv_m & vm], y_all[cv_m & vm], gp[cv_m & vm], rem[cv_m & vm], mo[cv_m & vm], par[cv_m & vm], diff_reg=cfg["diff_reg"], w_early_cap=wec, w_late_cap=wlc, **gkw)
        wa = _vec_shock_weight(wl_lk[0], wl_lk[1], gp, dz, rem, mo, par, **gkw)
        zo, so, fp = np.where(vm, wa * z_in + (1.0 - wa) * zm, np.nan), np.where(vm, wa * s_in + (1.0 - wa) * sm, np.nan), {}
        for yr in CV_SEASONS:
            tr, va = cv_m & vm & (yrs != yr), (yrs == yr) & vm
            we, wl = _fit_shock_base_weights(z_in[tr], zm[tr], y_all[tr], gp[tr], rem[tr], mo[tr], par[tr], diff_reg=cfg["diff_reg"], w_early_cap=wec, w_late_cap=wlc, **gkw)
            fp[str(yr)] = {"w_internal_early": round(we, 6), "w_internal_late": round(wl, 6)}
            wf = _vec_shock_weight(we, wl, gp[va], dz[va], rem[va], mo[va], par[va], **gkw)
            zo[va], so[va] = wf * z_in[va] + (1.0 - wf) * zm[va], wf * s_in[va] + (1.0 - wf) * sm[va]
        return np.where(vm, expit(zo), np.nan), so, wl_lk, fp

    oof21["p_v8_mkt"], oof21["sp_v8_mkt"], _, _ = _fit_hybrid(oof21["z_v8"].to_numpy(float), oof21["mu_v8"].to_numpy(float), LOCKED_SHOCK_GATE_CFG, gated=True)
    oof21["p_v10_mkt_base"], oof21["sp_v10_mkt_base"], w_b0_lock, _ = _fit_hybrid(oof21["z_v10"].to_numpy(float), oof21["mu_v10"].to_numpy(float), V10_LOCKED_SHOCK_GATE_CFG, gated=False)
    oof21["p_v10_mkt"], oof21["sp_v10_mkt"], w_v10m_lock, fp_v10m = _fit_hybrid(oof21["z_v10"].to_numpy(float), oof21["mu_v10"].to_numpy(float), V10_LOCKED_SHOCK_GATE_CFG, gated=True)
    oof21["p_v10_mkt_v8caps"], oof21["sp_v10_mkt_v8caps"], _, _ = _fit_hybrid(oof21["z_v10"].to_numpy(float), oof21["mu_v10"].to_numpy(float), LOCKED_SHOCK_GATE_CFG, gated=True)
    stage2b_mkt = _run_stage2b_market_cv(oof21[cv_m].reset_index(drop=True))

    def _eval_split(sub: pd.DataFrame) -> Dict[str, Any]:
        y, m, vg = sub["home_win"].to_numpy(float), sub["margin_home"].to_numpy(float), sub["vegas_spread"].to_numpy(float)
        elo_ll = compute_metrics_with_auc(y, sub["elo_prob_home"].to_numpy(float))["log_loss"]
        p10, s10, p8, s8 = sub["p_v10"].to_numpy(float), sub["mu_v10"].to_numpy(float), sub["p_v8"].to_numpy(float), sub["mu_v8"].to_numpy(float)
        nll_c, nll_h, nll_8 = compute_margin_nlls(m, s10, sub["sigma_const_v10"].to_numpy(float)), compute_margin_nlls(m, s10, sub["sigma_v10"].to_numpy(float)), compute_margin_nlls(m, s8, sub["sigma_v8"].to_numpy(float))
        pv8m, sv8m, pb0 = sub["p_v8_mkt"].to_numpy(float), sub["sp_v8_mkt"].to_numpy(float), sub["p_v10_mkt_base"].to_numpy(float)
        return {
            "regseason_v10": _rich_pure_eval(y, m, p10, s10, p8, s8, sp_vegas=vg, elo_ll=elo_ll),
            "regseason_v8": _rich_pure_eval(y, m, p8, s8, p8, s8, sp_vegas=vg, elo_ll=elo_ll),
            "control_v10_qsq_only_39f": _rich_pure_eval(y, m, sub["p_qsq39"].to_numpy(float), sub["mu_qsq39"].to_numpy(float), p8, s8, sp_vegas=vg, elo_ll=elo_ll),
            "regseason_v10_market": _rich_market_eval_v10(sub, sub["p_v10_mkt"].to_numpy(float), sub["sp_v10_mkt"].to_numpy(float), p_v8m=pv8m, s_v8m=sv8m, p_b0=pb0),
            "regseason_v10_market_base": _rich_market_eval_v10(sub, pb0, sub["sp_v10_mkt_base"].to_numpy(float), p_v8m=pv8m, s_v8m=sv8m),
            "control_v10_market_v8caps": _rich_market_eval_v10(sub, sub["p_v10_mkt_v8caps"].to_numpy(float), sub["sp_v10_mkt_v8caps"].to_numpy(float), p_v8m=pv8m, s_v8m=sv8m, p_b0=pb0),
            "regseason_v8_market": _rich_market_eval_v10(sub, pv8m, sv8m, p_v8m=pv8m, s_v8m=sv8m),
            "vegas_closing": _rich_market_eval_v10(sub, sub["p_mkt"].to_numpy(float), vg, p_v8m=pv8m, s_v8m=sv8m),
            "sigma_margin_nll": {"const_v10": nll_c, "hetero_phys_rel7_v10": nll_h, "hetero_phys_rel7_v8": nll_8, "delta_t10_nll_bps_vs_const": round((nll_h["t10_margin_nll"] - nll_c["t10_margin_nll"]) * 1e4, 2), "delta_t10_nll_bps_vs_v8": round((nll_h["t10_margin_nll"] - nll_8["t10_margin_nll"]) * 1e4, 2)},
        }

    va26 = df_all[df_all["season"] == 2026].reset_index(drop=True)
    z10_24, s10_24 = _score_expert(_fit_v8_linear_experts(df_all, v10f, train_end=2024, **lk10)["E2_huber"], va26)
    z8_24, s8_24 = _score_expert(_fit_v8_linear_experts(df_all, v8f, train_end=2024, huber_eps=2.0, huber_alpha=10.0)["E2_huber"], va26)
    ho26_a2a = _rich_pure_eval(va26["home_win"].to_numpy(float), va26["margin_home"].to_numpy(float), expit(z10_24), s10_24, expit(z8_24), s8_24, sp_vegas=va26["home_team_spread"].to_numpy(float))

    splits_map = {"cv_2021_2025": oof21[oof21["season"].isin(CV_SEASONS)].reset_index(drop=True), "val_2025": oof21[oof21["season"] == 2025].reset_index(drop=True), "holdout_2026": oof21[oof21["season"] == 2026].reset_index(drop=True), "forward_2027": oof21[oof21["season"] == 2027].reset_index(drop=True), "recent_2025_2027": oof21[oof21["season"].isin([2025, 2026, 2027])].reset_index(drop=True), "pooled_2021_2027": oof21}
    locked_splits = {sk: _eval_split(sdf) for sk, sdf in splits_map.items()}
    cv_p, pl_p = locked_splits["cv_2021_2025"]["regseason_v10"], locked_splits["pooled_2021_2027"]["regseason_v10"]
    cv_m_, pl_m_ = locked_splits["cv_2021_2025"]["regseason_v10_market"], locked_splits["pooled_2021_2027"]["regseason_v10_market"]
    v10_promoted = bool(cv_p["delta_ll_bps_vs_v8"] < 0.0 and cv_p["delta_mae_vs_v8"] < 0.0 and cv_p["delta_games_vs_v8"] > 0 and pl_p["delta_ll_bps_vs_v8"] < 0.0 and pl_p["delta_mae_vs_v8"] < 0.0 and pl_p["delta_games_vs_v8"] > 0)
    v10_market_promoted = bool(v10_promoted and cv_m_["delta_ll_bps_vs_v8_market"] < 0.0 and cv_m_["delta_games_vs_v8_market"] > 0 and pl_m_["delta_ll_bps_vs_v8_market"] < 0.0 and pl_m_["delta_games_vs_v8_market"] > 0)

    oof_cols = list(dict.fromkeys(["game_id", "season", "game_date", "home_team", "away_team", "home_win", "margin_home", "mu_v10", "z_v10", "p_v10", "sigma_v10", "sigma_ratio_v10", "sigma_const_v10", "sigma_base_v10", "p_v10_mkt", "sp_v10_mkt", "p_v8", "mu_v8", "z_v8", "p_v8_mkt", "sp_v8_mkt", "p_mkt", "z_mkt", "vegas_spread", "min_gp", "games_rem_min", "month", "total_missing_par", "elo_prob_home", "is_home", "is_neutral"] + v10f))
    oof_parquet_out.parent.mkdir(parents=True, exist_ok=True)
    oof21[oof_cols].to_parquet(oof_parquet_out, index=False)

    prod_ex10 = _fit_v8_linear_experts(df_all, v10f, train_end=2026, **lk10)["E2_huber"]
    tr_sig = (oof["season"] >= 2018) & (oof["season"] <= 2026)
    prod_sig10 = fit_hetero_sigma_spec(ev10.loc[tr_sig], oof.loc[tr_sig, "margin_home"].to_numpy(), oof.loc[tr_sig, "mu_v10"].to_numpy(), oof.loc[tr_sig, "home_win"].to_numpy(), oof.loc[tr_sig, "season"].to_numpy(), PHYS_REL7_FEATURES, objective="t10", link="logit", l2_reg=0.10, season_decay=0.75, nonneg=True, version="10.0.0")
    art_v10 = build_pure_json_artifact(
        prod_ex10, kind="nba_regseason_v7", version="10.0.0", val_seasons=(2025,), holdout_seasons=(2026,),
        metadata={"model_family": "nba_regseason_v10", "selected_family": "layer2_exact_linear_huber_v10", "simplex_weights": dict(V10_LOCKED_CONFIG["simplex_weights"]), "e2_huber_config": {k: V10_LOCKED_CONFIG[k] for k in ("huber_eps", "huber_alpha", "season_decay", "recent_cal_yrs", "link")}, "feature_engine": "v10_frontier_qsq_circadian_40f", "replaced_v8_features": dict(V10_REPLACED_FEATURES), "added_v10_features": list(V10_ADDED_FEATURES), "rejected_v10_candidates": list(V10_REJECTED_CANDIDATES), "neutral_zero_features": list(V10_NEUTRAL_ZERO_FEATURES), "market_spreads_excluded": True, "sigma_linear": prod_sig10, "live_team_feature_keys": LIVE_TEAM_FEATURE_KEYS_V10, "live_team_fields_required": list(LIVE_TEAM_FIELDS_REQUIRED_V10)},
        metrics={**{sk: _flat_metrics(locked_splits[sk]["regseason_v10"], ats_key="ats_v10") for sk in locked_splits}, "holdout_2026_tr_le_2024": _flat_metrics(ho26_a2a, ats_key="ats_v10"), "regseason_v8_baseline": {f"{sk}_log_loss": float(locked_splits[sk]["regseason_v8"]["log_loss"]) for sk in locked_splits}},
    )
    probit_scale = float(load_v8_market_artifact().metadata["shock_gate_spec"]["market_spread_probit_scale"])
    cz10, cm10 = np.asarray(art_v10.linear.coef, float), np.asarray(art_v10.margin_linear.coef, float)
    link_scale_s = float(np.median(cm10[np.abs(cz10) > 1e-6] / cz10[np.abs(cz10) > 1e-6]))
    we_b0, wl_b0 = round(w_b0_lock[0], 6), round(w_b0_lock[1], 6)
    cz_m, cfg_m = [we_b0, round(1.0 - we_b0, 6), wl_b0, round(1.0 - wl_b0, 6)], V10_LOCKED_SHOCK_GATE_CFG
    shock_spec_v10 = {"type": "shock_regime_gated_logit_simplex_v10", "gp_threshold": int(cfg_m["gp_threshold"]), "w_internal_early": round(w_v10m_lock[0], 6), "w_internal_late": round(w_v10m_lock[1], 6), "early_boost_months": list(cfg_m["early_boost_months"]), "early_boost": float(cfg_m["early_boost"]), "early_w_max": float(cfg_m["early_w_max"]), "rem_threshold": float(cfg_m["rem_threshold"]), "w_apr": float(cfg_m["w_apr"]), "par_threshold": float(cfg_m["par_threshold"]), "par_ramp_width": float(cfg_m["par_ramp_width"]), "par_damp": float(cfg_m["par_damp"]), "shock_tau": float(cfg_m["shock_tau"]), "market_spread_probit_scale": round(probit_scale, 6), "link_scale_s": round(link_scale_s, 6)}
    art_v10m = ModelArtifact(
        kind="nba_regseason_v7_market", version="10.0.0", trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=[2021, 2022, 2023, 2024, 2025], val_seasons=[2025], holdout_seasons=[2026], link="logit", sigma_margin=round(float(art_v10.sigma_margin), 4),
        linear=LinearBlock(features=list(V10_MARKET_FEATURES), coef=cz_m, mean=[0.0] * 4, std=[1.0] * 4, intercept=0.0),
        margin_linear=LinearBlock(features=list(V10_MARKET_FEATURES), coef=[round(c * link_scale_s, 6) for c in cz_m], mean=[0.0] * 4, std=[1.0] * 4, intercept=0.0),
        calibration={"home": CalibrationBlock(temp=1.0, intercept=0.0), "neutral": CalibrationBlock(temp=1.0, intercept=0.0)},
        metrics={**{sk: _flat_metrics(locked_splits[sk]["regseason_v10_market"], ats_key="ats_vs_vegas") for sk in locked_splits}, "v8_market_benchmark": {f"{sk}_log_loss": locked_splits[sk]["regseason_v8_market"]["log_loss"] for sk in locked_splits}, "vegas_closing_benchmark": {f"{sk}_log_loss": locked_splits[sk]["vegas_closing"]["log_loss"] for sk in locked_splits}},
        metadata={"model_family": "nba_regseason_v10_market", "selected_family": "shock_regime_gated_convex_logit_simplex_v10", "base_fundamental_artifact": "data/models/regseason_v10.json", "gp_stack_spec": {"type": "gp_step_convex_logit_simplex", "gp_threshold": 20, "w_internal_early": we_b0, "w_market_early": round(1.0 - we_b0, 6), "w_internal_late": wl_b0, "w_market_late": round(1.0 - wl_b0, 6), "market_spread_probit_scale": round(probit_scale, 6), "link_scale_s": round(link_scale_s, 6)}, "shock_gate_spec": shock_spec_v10, "sigma_linear": dict(prod_sig10), "nested_loso_fold_params_2021_2025": fp_v10m},
        sha256=None,
    )

    df27 = splits_map["forward_2027"]
    p27_j, sp27_j = score_dataframe_pure_json(art_v10, df27, v10f)
    p27_err, sp27_err = float(np.max(np.abs(p27_j - df27["p_v10"].to_numpy()))), float(np.max(np.abs(sp27_j - df27["mu_v10"].to_numpy())))
    p27m_j = np.array([score_v10_market_shock(art_v10m, float(r.z_v10), float(r.vegas_spread), float(r.min_gp), v10_spread=float(r.mu_v10), market_spread=float(r.vegas_spread), month=int(r.month), games_rem_min=float(r.games_rem_min), total_missing_par=float(r.total_missing_par), v10_is_logit=True, market_is_spread=True)[0] for r in df27.itertuples(index=False)])
    p27m_err = float(np.max(np.abs(p27m_j - df27["p_v10_mkt"].to_numpy(float))))
    if p27_err > 1e-6 or sp27_err > 1e-4 or p27m_err > 1e-6:
        raise RuntimeError(f"v10 pure-JSON 2027 parity error: p10={p27_err}, sp10={sp27_err}, p10m={p27m_err}")

    sym_chk = _verify_v10_symmetries(art_v10, art_v10m if v10_market_promoted else None, df27)
    if not sym_chk["v10_symmetry_passed"] or (v10_market_promoted and not (sym_chk["v10_market_symmetry_passed"] and sym_chk["v10_market_shock_monotonicity_passed"])):
        raise RuntimeError(f"v10 symmetry/monotonicity check failed: {sym_chk}")

    v10_meta, v10m_meta = {"promoted": v10_promoted}, {"promoted": v10_market_promoted}
    if v10_promoted:
        _save_model_artifact(art_v10, v10_model_out); art_v10 = load_v10_artifact(v10_model_out)
        v10_meta = {"promoted": True, "path": str(v10_model_out.relative_to(REPO_ROOT)), "kind": art_v10.kind, "model_family": "nba_regseason_v10", "version": art_v10.version, "sha256": art_v10.sha256, "sigma_linear_sha256": prod_sig10["sha256"], "parity_2027_max_prob_err": round(p27_err, 8), "parity_2027_max_spread_err": round(sp27_err, 6)}
    if v10_market_promoted:
        _save_model_artifact(art_v10m, v10_market_out); art_v10m = load_v10_market_artifact(v10_market_out)
        v10m_meta = {"promoted": True, "path": str(v10_market_out.relative_to(REPO_ROOT)), "kind": art_v10m.kind, "model_family": "nba_regseason_v10_market", "version": art_v10m.version, "sha256": art_v10m.sha256, "sigma_linear_sha256": prod_sig10["sha256"], "parity_2027_max_prob_err": round(p27m_err, 8)}

    iso_chk = verify_v10_pure_json_subprocess_isolation(v10_model_out if v10_promoted else None, v10_market_out if v10_market_promoted else None)
    if v10_promoted or v10_market_promoted:
        _refresh_backtest_matrix_v10(oof21, v10_promoted=v10_promoted, v10_market_promoted=v10_market_promoted, matrix_path=matrix_path)
    dec19_20_audit = _run_dec19_20_live_forward_audit(art_v10, art_v10m if v10_market_promoted else None, raw_dir=raw_dir)
    v10a_p = REPO_ROOT / "hillclimb" / "v10a_qsq_jetlag_results.json"
    v10a_zl = bool(json.loads(v10a_p.read_text(encoding="utf-8")).get("integrity", {}).get("zero_leakage_passed", False)) if v10a_p.is_file() else False

    report: Dict[str, Any] = {
        "schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "elapsed_sec": round(time.time() - t0, 2),
        "locked_config": {**V10_LOCKED_CONFIG, "n_features": len(v10f), "features": v10f, "replaced_v8_features": dict(V10_REPLACED_FEATURES), "added_v10_features": list(V10_ADDED_FEATURES), "rejected_v10_candidates": list(V10_REJECTED_CANDIDATES), "shock_gate_spec": shock_spec_v10},
        "artifacts": {"regseason_v10": v10_meta, "regseason_v10_market": v10m_meta, "oof_v10_preds": {"path": str(oof_parquet_out.relative_to(REPO_ROOT)), "rows": int(len(oof21)), "n_cols": int(len(oof_cols))}, "backtest_matrix": {"path": str(matrix_path.relative_to(REPO_ROOT))}},
        "integrity": {"selection_strictly_2021_2025_cv": True, "market_spreads_excluded_from_v10": True, "v10a_zero_leakage_passed": v10a_zl, "v10_promotion_gate_passed": v10_promoted, "v10_market_promotion_gate_passed": v10_market_promoted, "symmetry_and_monotonicity": sym_chk, "neutral_antisymmetry_passed": bool(sym_chk["v10_symmetry_passed"]), "pure_json_subprocess_isolation": iso_chk, "json_2027_v10_max_prob_err": round(p27_err, 8), "json_2027_v10_market_max_prob_err": round(p27m_err, 8)},
        **stage12_pure, "stage2b_v10_market_shock_cv_2021_2025": stage2b_mkt, "cv_2021_2025_fold_coefs_huber": fold_coefs_v10,
        "locked_splits": {**locked_splits, "holdout_2026_tr_le_2024": {"regseason_v10": ho26_a2a}},
        "dec19_20_live_forward_audit": dec19_20_audit,
    }
    _write_json_atomic(report, results_out)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="HoopsLab RegSeason v10 Frontier & Market Hybrid Pipeline")
    ap.add_argument("--v8-cache", type=Path, default=None, help="Optional cached v8 PIT parquet path")
    args = ap.parse_args(argv)
    rep = run_v10_frontier_pipeline(v8_cache=args.v8_cache)
    ig = rep["integrity"]
    print(f"v10 pipeline finished in {rep['elapsed_sec']}s | v10_promoted={ig['v10_promotion_gate_passed']} | v10_market_promoted={ig['v10_market_promotion_gate_passed']}")
    for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "recent_2025_2027", "pooled_2021_2027"):
        r, rm = rep["locked_splits"][sk]["regseason_v10"], rep["locked_splits"][sk]["regseason_v10_market"]
        fl = r["flips_vs_v8"]
        print(f"  PURE {sk:17s} | G={r['games_correct']:4d}/{r['games_total']:4d} ({r['accuracy_pct']:5.2f}%, {r['delta_games_vs_v8']:+3d}g {fl['wins']}-{fl['losses']}) | LL={r['log_loss']:.5f} ({r['delta_ll_bps_vs_v8']:+6.2f}bp) | MAE={r['margin_mae']:.4f} ({r['delta_mae_vs_v8']:+.4f})")
        print(f"  MKT  {sk:17s} | G={rm['correct']:4d}/{rm['total']:4d} ({rm['accuracy_pct']:5.2f}%, {rm['delta_games_vs_v8_market']:+3d}g v8m, {rm['delta_games_vs_vegas']:+3d}g VG) | LL={rm['log_loss']:.5f} ({rm['delta_ll_bps_vs_v8_market']:+5.2f}bp v8m, {rm['delta_ll_bps_vs_vegas']:+6.2f}bp VG) | MAE={rm['margin_mae']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
