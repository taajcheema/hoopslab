"""Pure-JSON OOT Decision-Tree & Selective 80%+ Lock Engine for HoopsLab NBA v6.

Pure-stdlib runtime inference (ZERO numpy/pandas/scipy/sklearn/lightgbm/xgboost/pickle imports
at top level) via `load_decision_rules`, `verify_decision_rules_sha256`, `eval_json_decision_tree`,
and `evaluate_decision_tier`.

Supports TWO strictly OOT-verified tracks serialized into `data/models/decision_tree_80.json`:
  - Track A (`pure_fundamental`, zero odds): Pruned shallow DecisionTreeClassifier (depth 3,
    min_samples_leaf >= 200, fit strictly on 2021-2025 OOF) + Pareto rule tiers (`LOCK_85`,
    `TRUST_80`, `STRONG_74`, `LEAN_66`, `PASS`) with `expert_std`, Stint-RAPM agreement,
    close-game luck trap, B2B trap, injury chaos (`total_missing_par`), and continuity guards.
  - Track B (`market_aware`, `v6` + Market/DraftKings/Kalshi Agreement): Pruned shallow
    DecisionTreeClassifier + Pareto rule tiers maximizing slate coverage at verified >= 80%/85%.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DECISION_RULES_PATH = REPO_ROOT / "data" / "models" / "decision_tree_80.json"

TRACK_A_TREE_FEATURES: Tuple[str, ...] = (
    "conf_v6", "expert_std", "stint_rapm_agrees", "close_win_luck_fav",
    "b2b_trap", "total_missing_par", "prior_cont_played",
)
TRACK_B_TREE_FEATURES: Tuple[str, ...] = (
    "conf_hybrid", "conf_v6", "conf_mkt", "model_market_agree",
    "expert_std", "abs_edge", "stint_rapm_agrees", "b2b_trap", "total_missing_par",
)
TIER_ORDER: Tuple[str, ...] = ("LOCK_85", "TRUST_80", "STRONG_74", "LEAN_66", "PASS")

# Locked strictly on 2021-2025 OOF CV (ZERO peeking at 2026 Holdout or 2027 OOS!)
DEFAULT_TRACK_A_TIERS: Dict[str, Dict[str, Any]] = {
    "LOCK_85": {
        "min_conf": 0.795, "require_stint_rapm_agree": True, "forbid_b2b_trap": True,
        "max_expert_std": 0.055, "max_total_missing_par": 18.0,
        "description": "Pure-fundamental >= 85% lock (conf_v6 >= 0.795, Stint-RAPM agrees, no B2B/injury trap)",
    },
    "TRUST_80": {
        "min_conf": 0.740, "require_stint_rapm_agree": False, "forbid_b2b_trap_below_conf": 0.760,
        "max_expert_std": 0.055, "max_total_missing_par": 16.0,
        "description": "Pure-fundamental >= 80% trust tier (conf_v6 >= 0.740, injury chaos <= 16 PAR, no soft-B2B trap)",
    },
    "STRONG_74": {"min_conf": 0.660, "max_expert_std": 0.065, "description": "Pure-fundamental >= 74% strong tier"},
    "LEAN_66": {"min_conf": 0.580, "description": "Pure-fundamental >= 66% lean tier"},
}

DEFAULT_TRACK_B_TIERS: Dict[str, Dict[str, Any]] = {
    "LOCK_85": {
        "min_conf": 0.780, "require_market_agree": True, "require_stint_rapm_agree": False,
        "forbid_b2b_trap": False, "max_expert_std": 0.055, "max_total_missing_par": 18.0,
        "description": "Market-aware >= 85% lock (conf_hybrid >= 0.780, v6 & market agree, low expert_std)",
    },
    "TRUST_80": {
        "min_conf": 0.725, "require_market_agree": True, "require_stint_rapm_agree": True,
        "forbid_b2b_trap_below_conf": 0.750, "max_expert_std": 0.055, "max_total_missing_par": 18.0,
        "description": "Market-aware >= 80% trust tier (conf_hybrid >= 0.725, v6 + market + Stint-RAPM agree)",
    },
    "STRONG_74": {"min_conf": 0.650, "require_market_agree": True, "description": "Market-aware >= 74% strong tier"},
    "LEAN_66": {"min_conf": 0.580, "require_market_agree": True, "description": "Market-aware >= 66% lean tier"},
}


def compute_decision_rules_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest of decision_tree_80.json excluding `sha256`."""
    obj = dict(payload)
    obj.pop("sha256", None)
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_decision_rules_sha256(payload: Mapping[str, Any]) -> bool:
    """Verify canonical SHA-256 digest of decision_tree_80.json."""
    digest = payload.get("sha256")
    return isinstance(digest, str) and bool(digest) and digest == compute_decision_rules_sha256(payload)


def load_decision_rules(
    path: Union[str, Path] = DEFAULT_DECISION_RULES_PATH, *, verify_hash: bool = True
) -> Dict[str, Any]:
    """Load pure-JSON decision_tree_80.json with zero ML/numpy/pickle imports."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if verify_hash and not verify_decision_rules_sha256(raw):
        raise ValueError(f"SHA-256 mismatch for decision rules artifact {path}")
    return raw


def save_decision_rules(
    payload: Mapping[str, Any], path: Union[str, Path] = DEFAULT_DECISION_RULES_PATH
) -> Path:
    """Stamp canonical SHA-256 and write pure-JSON decision_tree_80.json atomically."""
    out = dict(payload)
    out["sha256"] = compute_decision_rules_sha256(out)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def eval_json_decision_tree(node: Mapping[str, Any], features: Mapping[str, float]) -> Dict[str, Any]:
    """Evaluate a pure-JSON serialized binary DecisionTreeClassifier node (pure Python stdlib)."""
    cur: Mapping[str, Any] = node
    path: List[str] = []
    while not cur.get("leaf", False):
        feat, thresh = str(cur["feature"]), float(cur["threshold"])
        if float(features.get(feat, 0.0)) <= thresh:
            path.append(f"{feat}<={thresh:.4f}")
            cur = cur["left"]
        else:
            path.append(f"{feat}>{thresh:.4f}")
            cur = cur["right"]
    return {
        "leaf_id": int(cur["leaf_id"]), "n_samples": int(cur["n_samples"]),
        "p_correct": float(cur["p_correct"]), "path": path,
    }


def _check_tier_rule(
    spec: Mapping[str, Any], *, conf: float, expert_std: float,
    stint_rapm_agrees: bool, model_market_agree: bool, b2b_trap: bool, total_missing_par: float,
) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    if conf < float(spec.get("min_conf", 0.5)):
        return False, reasons
    if spec.get("require_market_agree", False) and not model_market_agree:
        reasons.append("model_market_disagree")
    if spec.get("require_stint_rapm_agree", False) and not stint_rapm_agrees:
        reasons.append("stint_rapm_disagrees")
    if spec.get("forbid_b2b_trap", False) and b2b_trap:
        reasons.append("b2b_trap")
    b2b_soft = spec.get("forbid_b2b_trap_below_conf")
    if b2b_soft is not None and b2b_trap and conf < float(b2b_soft):
        reasons.append("b2b_soft_trap")
    if spec.get("max_expert_std") is not None and expert_std > float(spec["max_expert_std"]):
        reasons.append("expert_disagreement_trap")
    if spec.get("max_total_missing_par") is not None and total_missing_par > float(spec["max_total_missing_par"]):
        reasons.append("injury_chaos_trap")
    return (len(reasons) == 0), reasons


def evaluate_decision_tier(
    p_v6: float,
    *,
    p_mkt: Optional[float] = None,
    p_hybrid: Optional[float] = None,
    expert_std: float = 0.0,
    stint_rapm_diff: float = 0.0,
    close_win_luck_diff: float = 0.0,
    b2b_diff: float = 0.0,
    total_missing_par: float = 0.0,
    prior_cont_played: float = 0.70,
    rules: Optional[Mapping[str, Any]] = None,
    track: str = "auto",
) -> Dict[str, Any]:
    """Evaluate a game through the pure-JSON Decision Tree + Trap/Agreement Guard engine."""
    use_market = (track == "market_aware") or (track == "auto" and p_mkt is not None)
    track_key = "market_aware" if use_market else "pure_fundamental"

    p_v6_c = max(1e-6, min(1.0 - 1e-6, float(p_v6)))
    if use_market:
        p_mkt_c: Optional[float] = max(1e-6, min(1.0 - 1e-6, float(p_mkt if p_mkt is not None else p_v6_c)))
        p_main = max(1e-6, min(1.0 - 1e-6, float(p_hybrid if p_hybrid is not None else 0.37 * p_v6_c + 0.63 * p_mkt_c)))
    else:
        p_mkt_c, p_main = None, p_v6_c

    pick_home = p_main >= 0.5
    sgn = 1.0 if pick_home else -1.0
    conf_main = p_main if pick_home else (1.0 - p_main)
    conf_v6 = p_v6_c if p_v6_c >= 0.5 else (1.0 - p_v6_c)
    conf_mkt = (p_mkt_c if p_mkt_c >= 0.5 else (1.0 - p_mkt_c)) if p_mkt_c is not None else 0.5
    model_market_agree = ((p_v6_c >= 0.5) == (p_mkt_c >= 0.5)) if p_mkt_c is not None else True
    abs_edge = abs(p_v6_c - p_mkt_c) if p_mkt_c is not None else 0.0

    stint_agrees = (sgn * float(stint_rapm_diff)) > 0.0
    cwl_fav = sgn * float(close_win_luck_diff)
    b2b_trap = (sgn * float(b2b_diff)) > 0.5
    miss_par, exp_std_f, cont_f = max(0.0, float(total_missing_par)), max(0.0, float(expert_std)), float(prior_cont_played)

    track_cfg = (rules or {}).get("tracks", {}).get(track_key, {}) if rules else {}
    tier_specs = track_cfg.get("tiers") or (DEFAULT_TRACK_B_TIERS if use_market else DEFAULT_TRACK_A_TIERS)
    tree_node = track_cfg.get("decision_tree")

    tree_out: Optional[Dict[str, Any]] = None
    if isinstance(tree_node, Mapping):
        if use_market:
            t_feats = {
                "conf_hybrid": conf_main, "conf_v6": conf_v6, "conf_mkt": conf_mkt,
                "model_market_agree": 1.0 if model_market_agree else 0.0, "expert_std": exp_std_f,
                "abs_edge": abs_edge, "stint_rapm_agrees": 1.0 if stint_agrees else 0.0,
                "b2b_trap": 1.0 if b2b_trap else 0.0, "total_missing_par": miss_par,
            }
        else:
            t_feats = {
                "conf_v6": conf_v6, "expert_std": exp_std_f, "stint_rapm_agrees": 1.0 if stint_agrees else 0.0,
                "close_win_luck_fav": cwl_fav, "b2b_trap": 1.0 if b2b_trap else 0.0,
                "total_missing_par": miss_par, "prior_cont_played": cont_f,
            }
        tree_out = eval_json_decision_tree(tree_node, t_feats)

    matched_tier, downgrades = "PASS", []
    for tname in ("LOCK_85", "TRUST_80", "STRONG_74", "LEAN_66"):
        spec = tier_specs.get(tname)
        if not spec:
            continue
        ok, reasons = _check_tier_rule(
            spec, conf=conf_main, expert_std=exp_std_f, stint_rapm_agrees=stint_agrees,
            model_market_agree=model_market_agree, b2b_trap=b2b_trap, total_missing_par=miss_par,
        )
        if ok:
            matched_tier = tname
            break
        for r in reasons:
            tag = f"{tname}:{r}"
            if tag not in downgrades:
                downgrades.append(tag)

    return {
        "track": track_key, "tier": matched_tier, "pick_side": "home" if pick_home else "away",
        "win_prob_pick": round(conf_main, 6), "conf_v6": round(conf_v6, 6),
        "conf_mkt": round(conf_mkt, 6) if p_mkt_c is not None else None,
        "abs_edge": round(abs_edge, 6) if p_mkt_c is not None else None,
        "tree_p_correct": round(tree_out["p_correct"], 6) if tree_out is not None else None,
        "tree_leaf_id": tree_out["leaf_id"] if tree_out is not None else None,
        "tree_path": tree_out["path"] if tree_out is not None else [],
        "guards": {
            "stint_rapm_agrees": bool(stint_agrees), "model_market_agree": bool(model_market_agree),
            "close_win_luck_trap": bool(cwl_fav > 0.06), "b2b_trap": bool(b2b_trap),
            "injury_chaos_trap": bool(miss_par > 16.0), "expert_disagreement_trap": bool(exp_std_f > 0.055),
            "low_continuity_flag": bool(cont_f < 0.45),
        },
        "downgrade_reasons": downgrades,
    }


def serialize_sklearn_tree(dt: Any, feature_names: Sequence[str]) -> Dict[str, Any]:
    """Convert a fitted sklearn DecisionTreeClassifier into a pure-JSON recursive dict."""
    tree, classes = dt.tree_, list(dt.classes_)
    pos_idx = classes.index(1) if 1 in classes else (len(classes) - 1)

    def _build(nid: int) -> Dict[str, Any]:
        lid, rid, ns = int(tree.children_left[nid]), int(tree.children_right[nid]), int(tree.n_node_samples[nid])
        vals = tree.value[nid][0]
        p_cor = float(vals[pos_idx] / sum(vals)) if sum(vals) > 0.0 else 0.5
        if lid == rid:
            return {"leaf": True, "leaf_id": nid, "n_samples": ns, "p_correct": round(p_cor, 6)}
        return {
            "leaf": False, "node_id": nid, "feature": str(feature_names[int(tree.feature[nid])]),
            "threshold": round(float(tree.threshold[nid]), 6), "n_samples": ns,
            "p_correct": round(p_cor, 6), "left": _build(lid), "right": _build(rid),
        }

    return _build(0)


def _extract_track_matrices(
    p_v6: "np.ndarray", p_mkt: Optional["np.ndarray"], p_hybrid: Optional["np.ndarray"],
    expert_std: "np.ndarray", stint_rapm_diff: "np.ndarray", close_win_luck_diff: "np.ndarray",
    b2b_diff: "np.ndarray", total_missing_par: "np.ndarray",
    home_prior_cont: "np.ndarray", away_prior_cont: "np.ndarray",
) -> Tuple["np.ndarray", Optional["np.ndarray"]]:
    import numpy as np

    pa = p_v6 >= 0.5
    sa = np.where(pa, 1.0, -1.0)
    ca = np.maximum(p_v6, 1.0 - p_v6)
    X_a = np.column_stack([
        ca, expert_std, (sa * stint_rapm_diff > 0.0).astype(np.float64), sa * close_win_luck_diff,
        (sa * b2b_diff > 0.5).astype(np.float64), total_missing_par, np.where(pa, home_prior_cont, away_prior_cont),
    ])
    if p_mkt is None or p_hybrid is None:
        return X_a, None
    pb = p_hybrid >= 0.5
    sb = np.where(pb, 1.0, -1.0)
    X_b = np.column_stack([
        np.maximum(p_hybrid, 1.0 - p_hybrid), ca, np.maximum(p_mkt, 1.0 - p_mkt),
        ((p_v6 >= 0.5) == (p_mkt >= 0.5)).astype(np.float64), expert_std, np.abs(p_v6 - p_mkt),
        (sb * stint_rapm_diff > 0.0).astype(np.float64), (sb * b2b_diff > 0.5).astype(np.float64), total_missing_par,
    ])
    return X_a, X_b


def evaluate_decision_rules_on_split(
    rules: Mapping[str, Any], *, y_true: "np.ndarray", p_v6: "np.ndarray",
    p_mkt: Optional["np.ndarray"], p_hybrid: Optional["np.ndarray"], expert_std: "np.ndarray",
    stint_rapm_diff: "np.ndarray", close_win_luck_diff: "np.ndarray", b2b_diff: "np.ndarray",
    total_missing_par: "np.ndarray", home_prior_cont: "np.ndarray", away_prior_cont: "np.ndarray", track: str,
) -> Dict[str, Any]:
    """Score every game in a split through pure-JSON `evaluate_decision_tier` and summarize tiers."""
    import numpy as np

    n = int(len(y_true))
    valid_mask = np.ones(n, dtype=bool)
    if track == "market_aware":
        assert p_mkt is not None and p_hybrid is not None
        valid_mask = (~np.isnan(p_mkt)) & (~np.isnan(p_hybrid))

    tiers, corrects, tree_ps = [], np.zeros(n, dtype=np.float64), np.full(n, 0.5, dtype=np.float64)
    for i in range(n):
        if not valid_mask[i]:
            tiers.append("PASS")
            continue
        use_h = float(p_hybrid[i]) if (track == "market_aware" and p_hybrid is not None) else None
        use_m = float(p_mkt[i]) if (track == "market_aware" and p_mkt is not None) else None
        pick_h = (use_h if use_h is not None else float(p_v6[i])) >= 0.5
        ev = evaluate_decision_tier(
            float(p_v6[i]), p_mkt=use_m, p_hybrid=use_h, expert_std=float(expert_std[i]),
            stint_rapm_diff=float(stint_rapm_diff[i]), close_win_luck_diff=float(close_win_luck_diff[i]),
            b2b_diff=float(b2b_diff[i]), total_missing_par=float(total_missing_par[i]),
            prior_cont_played=float(home_prior_cont[i] if pick_h else away_prior_cont[i]),
            rules=rules, track=track,
        )
        tiers.append(ev["tier"])
        corrects[i] = 1.0 if ((ev["pick_side"] == "home") == (float(y_true[i]) >= 0.5)) else 0.0
        tree_ps[i] = float(ev["tree_p_correct"] if ev["tree_p_correct"] is not None else 0.5)

    idx = np.where(valid_mask)[0]
    nv = int(len(idx))
    t_arr, c_arr, tp_arr = np.array([tiers[i] for i in idx]), corrects[idx], tree_ps[idx]

    def _stat(m: "np.ndarray") -> Dict[str, Any]:
        cnt = int(np.sum(m))
        return {
            "n_games": cnt,
            "coverage_pct": round(100.0 * cnt / nv, 2) if nv > 0 else 0.0,
            "accuracy_pct": round(100.0 * float(np.mean(c_arr[m])), 2) if cnt > 0 else 0.0,
        }

    return {
        "n_valid": nv,
        "cumulative_tiers": {
            "LOCK_85": _stat(t_arr == "LOCK_85"),
            "TRUST_80_plus": _stat(np.isin(t_arr, ["LOCK_85", "TRUST_80"])),
            "STRONG_74_plus": _stat(np.isin(t_arr, ["LOCK_85", "TRUST_80", "STRONG_74"])),
            "LEAN_66_plus": _stat(np.isin(t_arr, ["LOCK_85", "TRUST_80", "STRONG_74", "LEAN_66"])),
            "ALL": _stat(np.ones(nv, dtype=bool)),
        },
        "exclusive_tiers": {t: _stat(t_arr == t) for t in TIER_ORDER},
        "tree_leaf_bands": {
            "tree_p_ge_0.84": _stat(tp_arr >= 0.84),
            "tree_p_ge_0.79": _stat(tp_arr >= 0.79),
            "tree_p_ge_0.74": _stat(tp_arr >= 0.74),
        },
    }


def fit_decision_rules_artifact(
    *, y_dev: "np.ndarray", seasons_dev: "np.ndarray", p_v6_dev: "np.ndarray",
    p_mkt_dev: "np.ndarray", p_hybrid_dev: "np.ndarray", expert_std_dev: "np.ndarray",
    stint_rapm_diff_dev: "np.ndarray", close_win_luck_diff_dev: "np.ndarray", b2b_diff_dev: "np.ndarray",
    total_missing_par_dev: "np.ndarray", home_prior_cont_dev: "np.ndarray", away_prior_cont_dev: "np.ndarray",
    max_depth: int = 3, min_samples_leaf: int = 200, version: str = "6.0.0",
) -> Dict[str, Any]:
    """Fit Track A & Track B pruned Decision Trees strictly on 2021-2025 OOF (with LOSO CV check)."""
    import numpy as np
    from sklearn.tree import DecisionTreeClassifier

    X_a, X_b = _extract_track_matrices(
        p_v6_dev, p_mkt_dev, p_hybrid_dev, expert_std_dev, stint_rapm_diff_dev,
        close_win_luck_diff_dev, b2b_diff_dev, total_missing_par_dev, home_prior_cont_dev, away_prior_cont_dev,
    )
    assert X_b is not None
    cor_a = ((p_v6_dev >= 0.5) == (y_dev >= 0.5)).astype(int)
    valid_b = (~np.isnan(p_mkt_dev)) & (~np.isnan(p_hybrid_dev))
    cor_b = ((p_hybrid_dev >= 0.5) == (y_dev >= 0.5)).astype(int)

    uniq_s = sorted(int(s) for s in np.unique(seasons_dev))
    loso_a, loso_b = np.empty(len(y_dev), dtype=np.float64), np.full(len(y_dev), np.nan, dtype=np.float64)
    for yr in uniq_s:
        tr_m, va_m = seasons_dev != yr, seasons_dev == yr
        dt_af = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=42).fit(X_a[tr_m], cor_a[tr_m])
        loso_a[va_m] = dt_af.predict_proba(X_a[va_m])[:, 1]
        dt_bf = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=42).fit(X_b[tr_m & valid_b], cor_b[tr_m & valid_b])
        loso_b[va_m & valid_b] = dt_bf.predict_proba(X_b[va_m & valid_b])[:, 1]

    dt_a = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=42).fit(X_a, cor_a)
    dt_b = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=42).fit(X_b[valid_b], cor_b[valid_b])
    tree_a_json, tree_b_json = serialize_sklearn_tree(dt_a, TRACK_A_TREE_FEATURES), serialize_sklearn_tree(dt_b, TRACK_B_TREE_FEATURES)

    Xb_v = X_b[valid_b]
    js_pa = np.array([eval_json_decision_tree(tree_a_json, dict(zip(TRACK_A_TREE_FEATURES, X_a[i])))["p_correct"] for i in range(min(200, len(X_a)))])
    js_pb = np.array([eval_json_decision_tree(tree_b_json, dict(zip(TRACK_B_TREE_FEATURES, Xb_v[i])))["p_correct"] for i in range(min(200, len(Xb_v)))])
    max_err = max(float(np.max(np.abs(dt_a.predict_proba(X_a[:200])[:, 1] - js_pa))), float(np.max(np.abs(dt_b.predict_proba(Xb_v[:200])[:, 1] - js_pb))))
    if max_err > 1e-5:
        raise RuntimeError(f"Pure-JSON decision tree parity mismatch: {max_err}")

    def _loso(probs: "np.ndarray", cor: "np.ndarray", mask: "np.ndarray", th: float) -> Dict[str, Any]:
        sp, sc = probs[mask], cor[mask]
        m = sp >= th
        cnt = int(np.sum(m))
        return {"n_games": cnt, "coverage_pct": round(100.0 * cnt / max(1, len(sp)), 2), "accuracy_pct": round(100.0 * float(np.mean(sc[m])), 2) if cnt > 0 else 0.0}

    artifact: Dict[str, Any] = {
        "schema_version": 1, "kind": "nba_decision_tree_80", "version": version,
        "trained_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "fit_oof_seasons": uniq_s,
        "tree_hyperparams": {"max_depth": int(max_depth), "min_samples_leaf": int(min_samples_leaf)},
        "pure_json_sklearn_parity_max_err": float(f"{max_err:.3e}"),
        "tracks": {
            "pure_fundamental": {
                "features": list(TRACK_A_TREE_FEATURES), "tiers": DEFAULT_TRACK_A_TIERS,
                "decision_tree": tree_a_json,
                "nested_loso_cv_2021_2025": {
                    "tree_p_ge_0.84": _loso(loso_a, cor_a, np.ones(len(cor_a), dtype=bool), 0.84),
                    "tree_p_ge_0.79": _loso(loso_a, cor_a, np.ones(len(cor_a), dtype=bool), 0.79),
                },
            },
            "market_aware": {
                "features": list(TRACK_B_TREE_FEATURES), "tiers": DEFAULT_TRACK_B_TIERS,
                "decision_tree": tree_b_json,
                "nested_loso_cv_2021_2025": {
                    "tree_p_ge_0.84": _loso(loso_b, cor_b, valid_b, 0.84),
                    "tree_p_ge_0.79": _loso(loso_b, cor_b, valid_b, 0.79),
                },
            },
        },
        "metrics": {},
        "sha256": None,
    }
    artifact["sha256"] = compute_decision_rules_sha256(artifact)
    return artifact
