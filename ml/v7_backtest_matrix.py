"""HoopsLab v7 Full Per-Game Backtest Matrix (v1..v7, v6_market, v7_market, Vegas) & DT v2 Trainer.

Computes strictly out-of-time (`train <= season - 1`) predictions across 2021-2027 (`n=7,644`),
explicitly reporting side-by-side metrics for `2025` (1,231), `2026` (1,231), `2027` (411),
`2025-2027` combined (2,873), `2021-2025` CV (6,002), and `2021-2027` pooled (7,644):
  - Exact games correct (`correct / total` & `accuracy_pct`), LogLoss, Brier, ROC-AUC, ECE
  - Margin MAE, Margin RMSE, ATS vs Vegas closing spreads
  - Exact `v7 vs v6` flip record, unanimous `v2..v7` consensus accuracy, `v7 vs Vegas` divergence pockets
  - Decision-Tree v2 (`decision_tree_80.json`) strictly 2021-2025 OOF fitting & leaf-by-leaf OOT audit.
"""

from __future__ import annotations

import itertools
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit

from ml.decision_rules import (
    DEFAULT_TRACK_A_V7_TIERS,
    DEFAULT_TRACK_B_V7_TIERS,
    TRACK_A_V7_TREE_FEATURES,
    TRACK_B_V7_TREE_FEATURES,
    _scalar_conf_sigma,
    compute_decision_rules_sha256,
    eval_json_decision_tree,
    evaluate_decision_rules_v7_on_split,
    serialize_sklearn_tree,
)
from ml.features_pit import PITFeatureConfig, build_regseason_pit_features
from ml.inference import load_pure_json_artifact
from ml.player_impact import PlayerImpactConfig
from ml.regseason_model import (
    CV_SEASONS,
    REGSEASON_MODEL_FEATURES,
    REGSEASON_V2_FEATURES,
    build_pure_json_artifact,
    fit_margin_ridge_v2,
    score_dataframe_pure_json,
)
from ml.v6_experts import (
    compute_metrics_with_auc,
    fit_market_probit_scale,
    spreads_to_market_logit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BACKTEST_MATRIX_PATH = REPO_ROOT / "data" / "logs" / "backtest_2025_2027_game_matrix.json"

V3_FEATURES: Tuple[str, ...] = tuple(
    [("adj_zreg_drtg_diff" if f == "adj_drtg_diff" else f) for f in REGSEASON_V2_FEATURES]
    + ["three_vol_collision_diff", "rim_collision_ctr_diff"]
)
V4_FEATURES: Tuple[str, ...] = tuple(
    list(REGSEASON_V2_FEATURES)
    + [
        "stint_lineup_orapm_diff", "stint_rapm_upgrade_diff", "stint_top2_rapm_diff",
        "prior_cont_played_diff", "cont_early_prior_diff", "dn_vol_diff",
    ]
)
V5_FEATURES: Tuple[str, ...] = tuple(
    list(REGSEASON_V2_FEATURES)
    + [
        "rest_bounceback_par_diff", "multi_star_nl_conf_diff", "b2b_ot_fatigue_diff",
        "b2b_star_rest_diff", "return_rust_diff", "b2b_adj_missing_par_diff",
    ]
)


def _extract_v7_tree_matrix(df: pd.DataFrame, *, use_market: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p7 = df["p_v7"].to_numpy(dtype=np.float64)
    pm = df["p_mkt"].to_numpy(dtype=np.float64)
    ph = df["p_v7_mkt"].to_numpy(dtype=np.float64)
    srat = df["sigma_ratio"].to_numpy(dtype=np.float64)
    p_m = ph if use_market else p7
    valid = (~np.isnan(p_m)) & ((~np.isnan(pm)) if use_market else np.ones(len(df), dtype=bool))
    pick_h = p_m >= 0.5
    sgn = np.where(pick_h, 1.0, -1.0)
    conf_m = np.where(pick_h, p_m, 1.0 - p_m)
    conf_sig = np.array(
        [_scalar_conf_sigma(float(p_m[i]), float(srat[i]), 0.5) if valid[i] else 0.5 for i in range(len(df))],
        dtype=np.float64,
    )
    cols = [
        conf_sig, conf_m, srat, df["panel_std"].to_numpy(dtype=np.float64),
        (sgn * df["ff_asym_skill_mov_diff"].to_numpy(dtype=np.float64) > 0.0).astype(np.float64),
        (sgn * df["darko_240_net_diff"].to_numpy(dtype=np.float64) > 0.0).astype(np.float64),
        (sgn * df["b2b_diff"].to_numpy(dtype=np.float64) > 0.5).astype(np.float64),
        df["total_missing_par"].to_numpy(dtype=np.float64),
        -sgn * df["repl_savings_shrunk_damped_diff"].to_numpy(dtype=np.float64),
    ]
    if use_market:
        cols.append(((p7 >= 0.5) == (pm >= 0.5)).astype(np.float64))
    cor = (pick_h == (df["home_win"].to_numpy(dtype=np.float64) >= 0.5)).astype(int)
    return np.column_stack(cols), cor, valid


def upgrade_decision_rules_with_v7(
    base_rules: Mapping[str, Any],
    *,
    df_cv: pd.DataFrame,
    df_25: pd.DataFrame,
    df_26: pd.DataFrame,
    df_27: pd.DataFrame,
    df_pool: pd.DataFrame,
    lal_den_audit: Optional[Dict[str, Any]] = None,
    max_depth: int = 3,
    min_samples_leaf: int = 220,
) -> Dict[str, Any]:
    """Attach strictly 2021-2025 OOF v7 Decision-Tree v2 tracks, metrics & leaf table preserving v6 compat."""
    from sklearn.tree import DecisionTreeClassifier

    out = dict(base_rules)
    seasons_cv = df_cv["season"].to_numpy(dtype=int)
    uniq_s = sorted(int(s) for s in np.unique(seasons_cv))
    v7_tracks: Dict[str, Any] = {}
    leaf_oot_table: Dict[str, List[Dict[str, Any]]] = {}
    max_par_err = 0.0

    for tkey, use_mkt, fnames, tiers in (
        ("pure_fundamental", False, TRACK_A_V7_TREE_FEATURES, DEFAULT_TRACK_A_V7_TIERS),
        ("market_aware", True, TRACK_B_V7_TREE_FEATURES, DEFAULT_TRACK_B_V7_TIERS),
    ):
        X_cv, cor_cv, val_cv = _extract_v7_tree_matrix(df_cv, use_market=use_mkt)
        loso_p = np.full(len(df_cv), np.nan, dtype=np.float64)
        for yr in uniq_s:
            tm, vm = (seasons_cv != yr) & val_cv, (seasons_cv == yr) & val_cv
            dtf = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=42).fit(
                X_cv[tm], cor_cv[tm]
            )
            loso_p[vm] = dtf.predict_proba(X_cv[vm])[:, 1]
        dt_full = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=42).fit(
            X_cv[val_cv], cor_cv[val_cv]
        )
        tree_js = serialize_sklearn_tree(dt_full, fnames)
        Xv = X_cv[val_cv]
        js_p = np.array([eval_json_decision_tree(tree_js, dict(zip(fnames, Xv[i])))["p_correct"] for i in range(min(200, len(Xv)))])
        max_par_err = max(max_par_err, float(np.max(np.abs(dt_full.predict_proba(Xv[:200])[:, 1] - js_p))))

        def _loso(th: float) -> Dict[str, Any]:
            sp, sc = loso_p[val_cv], cor_cv[val_cv]
            m = sp >= th
            cnt = int(np.sum(m))
            return {
                "n_games": cnt,
                "coverage_pct": round(100.0 * cnt / max(1, len(sp)), 2),
                "accuracy_pct": round(100.0 * float(np.mean(sc[m])), 2) if cnt > 0 else 0.0,
            }

        v7_tracks[tkey] = {
            "features": list(fnames),
            "tiers": tiers,
            "decision_tree": tree_js,
            "nested_loso_cv_2021_2025": {
                "tree_p_ge_0.90": _loso(0.90),
                "tree_p_ge_0.84": _loso(0.84),
                "tree_p_ge_0.79": _loso(0.79),
            },
        }

        def _leaf_counts(df_s: pd.DataFrame) -> Dict[int, Dict[str, Any]]:
            Xs, cs, vs = _extract_v7_tree_matrix(df_s, use_market=use_mkt)
            acc_d: Dict[int, Dict[str, Any]] = {}
            for i in np.where(vs)[0]:
                tr = eval_json_decision_tree(tree_js, dict(zip(fnames, Xs[i])))
                lid = int(tr["leaf_id"])
                slot = acc_d.setdefault(lid, {"path": tr["path"], "p_cv": float(tr["p_correct"]), "n": 0, "c": 0})
                slot["n"] += 1
                slot["c"] += int(cs[i])
            return acc_d

        lc_cv, lc_26, lc_27 = _leaf_counts(df_cv), _leaf_counts(df_26), _leaf_counts(df_27)
        rows_l: List[Dict[str, Any]] = []
        for lid in sorted(lc_cv, key=lambda k: lc_cv[k]["p_cv"], reverse=True):
            a, b, c = lc_cv[lid], lc_26.get(lid, {"n": 0, "c": 0}), lc_27.get(lid, {"n": 0, "c": 0})
            rows_l.append({
                "leaf_id": lid,
                "rule_path": " AND ".join(a["path"]),
                "path_clauses": a["path"],
                "cv_2021_2025": {"correct": a["c"], "n_games": a["n"], "accuracy_pct": round(100.0 * a["c"] / max(1, a["n"]), 2)},
                "holdout_2026": {"correct": b["c"], "n_games": b["n"], "accuracy_pct": round(100.0 * b["c"] / max(1, b["n"]), 2) if b["n"] else 0.0},
                "forward_2027": {"correct": c["c"], "n_games": c["n"], "accuracy_pct": round(100.0 * c["c"] / max(1, c["n"]), 2) if c["n"] else 0.0},
            })
        leaf_oot_table[tkey] = rows_l

    if max_par_err > 1e-5:
        raise RuntimeError(f"Pure-JSON v7 decision tree parity mismatch: {max_par_err}")

    out["rules_revision"] = 2
    out["v7_version"] = "7.0.0"
    out["v7_trained_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    out["v7_tree_hyperparams"] = {"max_depth": int(max_depth), "min_samples_leaf": int(min_samples_leaf)}
    out["v7_pure_json_sklearn_parity_max_err"] = float(f"{max_par_err:.3e}")
    out["v7_tracks"] = v7_tracks
    out["v7_leaf_oot_table"] = leaf_oot_table

    v7_metrics: Dict[str, Any] = {}
    for sname, sdf in (
        ("cv_2021_2025", df_cv),
        ("val_2025", df_25),
        ("holdout_2026", df_26),
        ("forward_2027", df_27),
        ("pooled_2021_2027", df_pool),
    ):
        v7_metrics[sname] = {
            "pure_fundamental": evaluate_decision_rules_v7_on_split(out, sdf, track="pure_fundamental"),
            "market_aware": evaluate_decision_rules_v7_on_split(out, sdf, track="market_aware"),
        }
    out["v7_metrics"] = v7_metrics
    if lal_den_audit is not None:
        out["v7_lal_den_dec19_audit"] = lal_den_audit
    out["sha256"] = compute_decision_rules_sha256(out)
    return out


def compute_v1_to_v5_oot_predictions(
    df_all: pd.DataFrame, *, raw_dir: Path = REPO_ROOT / "data" / "raw"
) -> pd.DataFrame:
    """Compute strictly OOT predictions (prob & spread) for v1, v2, v3, v4, v5 across 2021-2027."""
    games = pd.read_parquet(raw_dir / "canonical_games.parquet")
    pbox = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    v1_df = build_regseason_pit_features(
        games, pbox, config=PITFeatureConfig.v1_legacy(), player_config=PlayerImpactConfig.v1_legacy()
    )
    v1_df["game_id"] = v1_df["game_id"].astype(str)
    v1_frozen = load_pure_json_artifact(REPO_ROOT / "data" / "models" / "regseason_v1.json", verify_hash=True)

    rows: List[pd.DataFrame] = []
    for yr in (2021, 2022, 2023, 2024, 2025, 2026, 2027):
        va = df_all[df_all["season"] == yr].reset_index(drop=True)
        ih = va["is_home"].to_numpy(dtype=np.float64)
        rec = pd.DataFrame({"game_id": va["game_id"].astype(str), "season": yr})

        # v1: frozen regseason_v1.json (tr 2018-2024) for 2025/2026/2027; strictly OOT rolling for 2021-2024
        va_v1 = v1_df[v1_df["season"] == yr].set_index("game_id").reindex(rec["game_id"]).reset_index()
        if yr >= 2025:
            p1, sp1 = score_dataframe_pure_json(v1_frozen, va_v1, v1_frozen.linear.features)
        else:
            f1 = fit_margin_ridge_v2(
                v1_df, REGSEASON_MODEL_FEATURES, train_end=yr - 1, train_start=2018,
                season_decay=1.0, recent_cal_yrs=0, alpha=1000.0, link="t20",
            )
            a1 = build_pure_json_artifact(f1, kind="nba_regseason_v1", version="1.0.0")
            p1, sp1 = score_dataframe_pure_json(a1, va_v1, REGSEASON_MODEL_FEATURES)
        rec["p_v1"], rec["sp_v1"] = p1, sp1

        for tag, fset, alpha in (
            ("v2", REGSEASON_V2_FEATURES, 150.0),
            ("v3", V3_FEATURES, 120.0),
            ("v4", V4_FEATURES, 200.0),
            ("v5", V5_FEATURES, 250.0),
        ):
            fm = fit_margin_ridge_v2(
                df_all, fset, train_end=yr - 1, train_start=2016,
                season_decay=0.75, recent_cal_yrs=4, alpha=alpha, link="logit",
            )
            X = va[list(fset)].to_numpy(dtype=np.float64)
            z = (X / fm["stds"]) @ fm["w_z"] + fm["b_z"] * ih
            sp = (X / fm["stds"]) @ fm["w_m"] + fm["b_m"] * ih
            rec[f"p_{tag}"], rec[f"sp_{tag}"] = expit(z), sp

        ps_m = fit_market_probit_scale(df_all, train_end=yr - 1)
        raw_sp = va["home_team_spread"].to_numpy(dtype=np.float64)
        vm = ~np.isnan(raw_sp)
        pm = np.full(len(va), np.nan, dtype=np.float64)
        if np.any(vm):
            pm[vm], _ = spreads_to_market_logit(raw_sp[vm], ps_m)
        rec["p_vegas_closing"] = pm
        rec["sp_vegas_closing"] = raw_sp
        rows.append(rec)

    return pd.concat(rows, ignore_index=True)


def _ats_vs_vegas(margin_true: np.ndarray, spread_pred: np.ndarray, vegas_spread: np.ndarray) -> Dict[str, Any]:
    valid = (~np.isnan(spread_pred)) & (~np.isnan(vegas_spread))
    m, sp, vg = margin_true[valid], spread_pred[valid], vegas_spread[valid]
    out: Dict[str, Any] = {}
    for thresh, key in ((0.0, "all_edges"), (1.0, "edge_ge_1pt"), (2.0, "edge_ge_2pt"), (3.0, "edge_ge_3pt")):
        edge = sp - vg
        act = np.abs(edge) > thresh if thresh == 0.0 else np.abs(edge) >= thresh
        if not np.any(act):
            out[key] = {"wins": 0, "losses": 0, "pushes": 0, "n_bets": 0, "win_pct": 0.0}
            continue
        diff = m[act] - vg[act]
        bet_home = edge[act] > 0.0
        pushes = int(np.sum(np.abs(diff) < 1e-9))
        wins = int(np.sum((bet_home & (diff > 1e-9)) | ((~bet_home) & (diff < -1e-9))))
        losses = int(np.sum(act)) - wins - pushes
        decided = wins + losses
        out[key] = {
            "wins": wins, "losses": losses, "pushes": pushes, "n_bets": decided,
            "win_pct": round(100.0 * wins / max(1, decided), 2),
        }
    return out


def _score_model_block(
    y: np.ndarray, m: np.ndarray, p: np.ndarray, sp: np.ndarray, vegas_sp: np.ndarray
) -> Dict[str, Any]:
    valid = (~np.isnan(p)) & (~np.isnan(sp))
    yv, mv, pv, spv, vgv = y[valid], m[valid], p[valid], sp[valid], vegas_sp[valid]
    met = compute_metrics_with_auc(yv, pv, margin_true=mv, spread_pred=spv)
    correct = int(np.sum((pv >= 0.5) == (yv >= 0.5)))
    total = int(len(yv))
    return {
        "correct": correct,
        "total": total,
        "record": f"{correct}/{total}",
        "accuracy_pct": round(100.0 * correct / max(1, total), 3),
        "log_loss": met["log_loss"],
        "brier": met["brier"],
        "roc_auc": met["roc_auc"],
        "ece": met["ece"],
        "margin_mae": met["margin_mae"],
        "margin_rmse": met["margin_rmse"],
        "ats_vs_vegas": _ats_vs_vegas(mv, spv, vgv),
    }


def _flip_and_consensus_block(df_s: pd.DataFrame) -> Dict[str, Any]:
    y = df_s["home_win"].to_numpy(dtype=np.float64) >= 0.5
    p6, p7 = df_s["p_v6"].to_numpy(dtype=np.float64), df_s["p_v7"].to_numpy(dtype=np.float64)
    pv = df_s["p_vegas_closing"].to_numpy(dtype=np.float64)
    pick6, pick7 = p6 >= 0.5, p7 >= 0.5

    flips = pick6 != pick7
    n_flips = int(np.sum(flips))
    v7_flip_wins = int(np.sum((pick7[flips] == y[flips])))
    v6_flip_wins = n_flips - v7_flip_wins

    panel = np.column_stack([df_s[f"p_{k}"].to_numpy(dtype=np.float64) >= 0.5 for k in ("v2", "v3", "v4", "v5", "v6", "v7")])
    unan = np.all(panel, axis=1) | np.all(~panel, axis=1)
    n_unan = int(np.sum(unan))
    unan_cor = int(np.sum(pick7[unan] == y[unan]))
    n_split = int(len(y) - n_unan)
    split_cor = int(np.sum(pick7[~unan] == y[~unan]))

    vm = ~np.isnan(pv)
    pick_v = pv >= 0.5
    dis = vm & (pick7 != pick_v)
    n_dis = int(np.sum(dis))
    v7_dis_wins = int(np.sum(pick7[dis] == y[dis]))

    pockets: Dict[str, Any] = {}
    for thresh, key in ((0.05, "abs_prob_diff_ge_5pp"), (0.08, "abs_prob_diff_ge_8pp")):
        pk = vm & (np.abs(p7 - pv) >= thresh)
        npk = int(np.sum(pk))
        if npk > 0:
            v7_w = int(np.sum(pick7[pk] == y[pk]))
            vg_w = int(np.sum(pick_v[pk] == y[pk]))
            v7_ll = compute_metrics_with_auc(y[pk].astype(float), p7[pk])["log_loss"]
            vg_ll = compute_metrics_with_auc(y[pk].astype(float), pv[pk])["log_loss"]
            pockets[key] = {
                "n_games": npk,
                "v7_correct": v7_w, "v7_accuracy_pct": round(100.0 * v7_w / npk, 2), "v7_log_loss": v7_ll,
                "vegas_correct": vg_w, "vegas_accuracy_pct": round(100.0 * vg_w / npk, 2), "vegas_log_loss": vg_ll,
                "delta_ll_v7_vs_vegas_bps": round((v7_ll - vg_ll) * 1e4, 2),
            }
        else:
            pockets[key] = {"n_games": 0}

    return {
        "n_games": int(len(y)),
        "v7_vs_v6_flips": {
            "n_flips": n_flips,
            "v7_wins": v7_flip_wins,
            "v6_wins": v6_flip_wins,
            "net_games_gained": v7_flip_wins - v6_flip_wins,
            "v7_flip_win_pct": round(100.0 * v7_flip_wins / max(1, n_flips), 2),
        },
        "panel_v2_to_v7_consensus": {
            "unanimous_n": n_unan,
            "unanimous_coverage_pct": round(100.0 * n_unan / max(1, len(y)), 2),
            "unanimous_correct": unan_cor,
            "unanimous_accuracy_pct": round(100.0 * unan_cor / max(1, n_unan), 2),
            "split_n": n_split,
            "split_v7_correct": split_cor,
            "split_v7_accuracy_pct": round(100.0 * split_cor / max(1, n_split), 2),
        },
        "v7_vs_vegas_divergence": {
            "side_disagreements_n": n_dis,
            "v7_wins": v7_dis_wins,
            "vegas_wins": n_dis - v7_dis_wins,
            "v7_win_pct": round(100.0 * v7_dis_wins / max(1, n_dis), 2),
            "prob_gap_pockets": pockets,
        },
    }


def build_and_save_backtest_matrix(
    oof_panel: pd.DataFrame,
    *,
    dt_rules: Mapping[str, Any],
    dest: Path = DEFAULT_BACKTEST_MATRIX_PATH,
) -> Dict[str, Any]:
    """Assemble comprehensive 2025/2026/2027 & 2021-2027 per-game backtest matrix & save JSON."""
    model_cols = (
        ("v1", "p_v1", "sp_v1"),
        ("v2", "p_v2", "sp_v2"),
        ("v3", "p_v3", "sp_v3"),
        ("v4", "p_v4", "sp_v4"),
        ("v5", "p_v5", "sp_v5"),
        ("v6", "p_v6", "sp_v6"),
        ("v7", "p_v7", "sp_v7"),
        ("v6_market", "p_v6_mkt", "sp_v6_mkt"),
        ("v7_market", "p_v7_mkt", "sp_v7_mkt"),
        ("vegas_closing", "p_vegas_closing", "sp_vegas_closing"),
    )
    split_defs = (
        ("season_2025", oof_panel["season"] == 2025),
        ("season_2026", oof_panel["season"] == 2026),
        ("season_2027", oof_panel["season"] == 2027),
        ("combined_2025_2027", oof_panel["season"].isin([2025, 2026, 2027])),
        ("cv_2021_2025", oof_panel["season"].isin(CV_SEASONS)),
        ("pooled_2021_2027", oof_panel["season"].isin([2021, 2022, 2023, 2024, 2025, 2026, 2027])),
    )

    splits_out: Dict[str, Dict[str, Any]] = {}
    flips_out: Dict[str, Dict[str, Any]] = {}
    for sname, mask in split_defs:
        sub = oof_panel[mask].reset_index(drop=True)
        y = sub["home_win"].to_numpy(dtype=np.float64)
        m = sub["margin_home"].to_numpy(dtype=np.float64)
        vg = sub["sp_vegas_closing"].to_numpy(dtype=np.float64)
        splits_out[sname] = {
            mname: _score_model_block(y, m, sub[pc].to_numpy(dtype=np.float64), sub[sc].to_numpy(dtype=np.float64), vg)
            for mname, pc, sc in model_cols
        }
        flips_out[sname] = _flip_and_consensus_block(sub)

    payload: Dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "protocol": "Strictly walk-forward OOT (train <= season - 1) across 2021-2027 (n=7,644; 2025-2027 n=2,873)",
        "models": [m[0] for m in model_cols],
        "splits": splits_out,
        "flip_and_consensus_analysis": flips_out,
        "decision_tree_v2_leaf_oot_table": dt_rules.get("v7_leaf_oot_table", {}),
        "decision_tree_v2_metrics": dt_rules.get("v7_metrics", {}),
        "lal_den_dec19_audit": dt_rules.get("v7_lal_den_dec19_audit", {}),
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return payload


def _eval_cv_simplex_linear(
    df_dev: pd.DataFrame, feats: Sequence[str], *, ridge_alpha: float = 200.0, huber_alpha: float = 10.0
) -> Dict[str, Any]:
    from ml.v6_experts import fit_e1_ridge_and_e2_huber, fit_simplex_weights

    flist = list(feats)
    z1s, z2s, s1s, s2s, ys, ms, yrs, gps = [], [], [], [], [], [], [], []
    for yr in CV_SEASONS:
        va = df_dev[df_dev["season"] == yr].reset_index(drop=True)
        pair = fit_e1_ridge_and_e2_huber(
            df_dev, flist, train_end=yr - 1, train_start=2016,
            ridge_alpha=ridge_alpha, huber_eps=2.0, huber_alpha=huber_alpha,
        )
        e1, e2 = pair["E1_ridge"], pair["E2_huber"]
        X, ih = va[flist].to_numpy(dtype=np.float64), va["is_home"].to_numpy(dtype=np.float64)
        z1s.append((X / e1["stds"]) @ e1["w_z"] + e1["b_z"] * ih)
        s1s.append((X / e1["stds"]) @ e1["w_m"] + e1["b_m"] * ih)
        z2s.append((X / e2["stds"]) @ e2["w_z"] + e2["b_z"] * ih)
        s2s.append((X / e2["stds"]) @ e2["w_m"] + e2["b_m"] * ih)
        ys.append(va["home_win"].to_numpy(dtype=np.float64))
        ms.append(va["margin_home"].to_numpy(dtype=np.float64))
        yrs.append(np.full(len(va), yr, dtype=int))
        gps.append(va["min_gp"].to_numpy(dtype=np.float64))

    Y, M, YR, GP = np.concatenate(ys), np.concatenate(ms), np.concatenate(yrs), np.concatenate(gps)
    Zm = np.column_stack([np.concatenate(z1s), np.concatenate(z2s)])
    Sm = np.column_stack([np.concatenate(s1s), np.concatenate(s2s)])
    z_out, sp_out = np.empty_like(Y), np.empty_like(Y)
    for yr in CV_SEASONS:
        w = fit_simplex_weights(Zm[YR != yr], Y[YR != yr], l2_reg=0.01)
        z_out[YR == yr], sp_out[YR == yr] = Zm[YR == yr] @ w, Sm[YR == yr] @ w
    p_out = expit(z_out)
    em = GP <= 20.0
    return {
        "pooled": compute_metrics_with_auc(Y, p_out, margin_true=M, spread_pred=sp_out),
        "early20": compute_metrics_with_auc(Y[em], p_out[em], margin_true=M[em], spread_pred=sp_out[em]),
        "late20": compute_metrics_with_auc(Y[~em], p_out[~em], margin_true=M[~em], spread_pred=sp_out[~em]),
        "per_season": {
            str(yr): compute_metrics_with_auc(Y[YR == yr], p_out[YR == yr], margin_true=M[YR == yr], spread_pred=sp_out[YR == yr])
            for yr in CV_SEASONS
        },
    }


def run_v7_powerset_ablations_cv(
    df_dev: pd.DataFrame, *, v6_features: Sequence[str], v7_features: Sequence[str], pruned_features: Sequence[str]
) -> Dict[str, Any]:
    """Run strictly <=2025 OOT CV 2^3 power-set of (T_prune, T_v7a_darko, T_v7b_non_gt_ff) + variants."""
    v6 = list(v6_features)
    pruned_set = set(pruned_features)
    base = _eval_cv_simplex_linear(df_dev, v6)
    b_ll, b_mae, b_rmse = base["pooled"]["log_loss"], base["pooled"]["margin_mae"], base["pooled"]["margin_rmse"]

    def _row(label: str, fset: Sequence[str], tracks: List[str], ra: float = 200.0, ha: float = 10.0) -> Dict[str, Any]:
        r = _eval_cv_simplex_linear(df_dev, fset, ridge_alpha=ra, huber_alpha=ha)
        p = r["pooled"]
        ll_w = sum(1 for yr in base["per_season"] if r["per_season"][yr]["log_loss"] < base["per_season"][yr]["log_loss"])
        mae_w = sum(1 for yr in base["per_season"] if r["per_season"][yr]["margin_mae"] < base["per_season"][yr]["margin_mae"])
        return {
            "subset": label, "tracks": tracks, "n_features": len(fset),
            "cv_log_loss": p["log_loss"], "delta_bps_vs_v6": round((p["log_loss"] - b_ll) * 1e4, 2),
            "early_gp20_delta_bps": round((r["early20"]["log_loss"] - base["early20"]["log_loss"]) * 1e4, 2),
            "late_gp20_delta_bps": round((r["late20"]["log_loss"] - base["late20"]["log_loss"]) * 1e4, 2),
            "brier": p["brier"], "accuracy_pct": p["accuracy_pct"], "roc_auc": p["roc_auc"],
            "margin_mae": p["margin_mae"], "delta_mae_vs_v6": round(p["margin_mae"] - b_mae, 4),
            "margin_rmse": p["margin_rmse"], "delta_rmse_vs_v6": round(p["margin_rmse"] - b_rmse, 4),
            "ll_seasons_won_vs_v6": f"{ll_w}/5", "mae_seasons_won_vs_v6": f"{mae_w}/5",
        }

    ps_rows: List[Dict[str, Any]] = []
    tnames = ("T_prune_stack", "T_v7a_darko", "T_v7b_non_gt_ff")
    for bits in itertools.product([0, 1], repeat=3):
        active = [tnames[i] for i, b in enumerate(bits) if b]
        feats = list(v6)
        if bits[0]:
            feats = [f for f in feats if f not in pruned_set]
        if bits[2]:
            feats = [("non_gt_adj_ortg_diff" if f == "adj_ortg_diff" else f) for f in feats] + ["roster_true_ft_skill_diff"]
        if bits[1]:
            feats = feats + ["repl_savings_shrunk_damped_diff", "team_repl_o_diff", "darko_lineup_upgrade_diff"]
        ps_rows.append(_row("+".join(active) if active else "v6_base", feats, active))
    ps_rows.sort(key=lambda r: r["cv_log_loss"])

    df_aug = df_dev.copy()
    mgp = np.maximum(0.0, df_aug["min_gp"].to_numpy(dtype=np.float64))
    w10 = mgp / (mgp + 10.0)
    df_aug["non_gt_ortg_blend_k10"] = w10 * df_aug["non_gt_adj_ortg_diff"] + (1.0 - w10) * df_aug["adj_ortg_diff"]
    v7_f = list(v7_features)
    extra_rows = [
        _row("v7_locked_33f_r200_h10", v7_f, list(tnames), 200.0, 10.0),
        _row("v7_33f_r250_h15", v7_f, list(tnames), 250.0, 15.0),
        _row("v7_33f_r300_h20", v7_f, list(tnames), 300.0, 20.0),
        _row("v7_both_ortg_34f", v7_f + ["adj_ortg_diff"], list(tnames)),
        _row("v7_no_ft_32f", [f for f in v7_f if f != "roster_true_ft_skill_diff"], list(tnames)),
        _row("v7_no_dlu_32f", [f for f in v7_f if f != "darko_lineup_upgrade_diff"], list(tnames)),
    ]
    r_bk = _eval_cv_simplex_linear(df_aug, [("non_gt_ortg_blend_k10" if f == "non_gt_adj_ortg_diff" else f) for f in v7_f])
    extra_rows.append({
        "subset": "v7_gp_shrunk_non_gt_k10_33f", "tracks": list(tnames), "n_features": 33,
        "cv_log_loss": r_bk["pooled"]["log_loss"],
        "delta_bps_vs_v6": round((r_bk["pooled"]["log_loss"] - b_ll) * 1e4, 2),
        "early_gp20_delta_bps": round((r_bk["early20"]["log_loss"] - base["early20"]["log_loss"]) * 1e4, 2),
        "late_gp20_delta_bps": round((r_bk["late20"]["log_loss"] - base["late20"]["log_loss"]) * 1e4, 2),
        "brier": r_bk["pooled"]["brier"], "accuracy_pct": r_bk["pooled"]["accuracy_pct"],
        "roc_auc": r_bk["pooled"]["roc_auc"], "margin_mae": r_bk["pooled"]["margin_mae"],
        "delta_mae_vs_v6": round(r_bk["pooled"]["margin_mae"] - b_mae, 4),
        "margin_rmse": r_bk["pooled"]["margin_rmse"],
        "delta_rmse_vs_v6": round(r_bk["pooled"]["margin_rmse"] - b_rmse, 4),
    })
    return {"powerset_2x3_cv_2021_2025": ps_rows, "variant_ablations_cv_2021_2025": extra_rows}


def audit_lal_den_dec19(
    art_v7: Any, sig_spec: Mapping[str, Any], dt_rules: Mapping[str, Any], raw_dir: Path, score_v7_fn: Any
) -> Dict[str, Any]:
    """Audit Dec 19 LAL @ DEN (Luka Out, LAL B2B at Denver altitude) on v6 vs v7 & Decision Tree v2."""
    from api.shared.contracts import PredictionRequest
    from api.shared.inference_service import InferenceService
    from api.shared.storage import LocalStorageService
    from ml.darko_rapm_pit import export_latest_team_darko_240
    from ml.decision_rules import evaluate_decision_tier_v7
    from ml.four_factors_skill_pit import compute_four_factors_v7_matchup_features, export_latest_team_four_factors_v7
    from ml.hetero_sigma import build_even_volatility_features
    from ml.v6_kitchen_sink import load_v6_artifact

    games = pd.read_parquet(raw_dir / "canonical_games.parquet")
    pbox = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    stints = pd.read_parquet(raw_dir / "pbp_stints_2019_2027.parquet")
    inj = {"lal": [{"name": "Luka Doncic", "status": "Out"}], "den": []}
    d_snap = export_latest_team_darko_240(
        2027, games, pbox, inj, raw_dir, stints_df=stints, as_of_date="2026-12-19", team_is_b2b={"lal": True, "den": False}
    )
    ff_exp = export_latest_team_four_factors_v7(
        2027, games, pbox, raw_dir, as_of_date="2026-12-19", injuries_by_team=inj, stints_df=stints
    )
    ff_m = compute_four_factors_v7_matchup_features(ff_exp["teams"]["den"], ff_exp["teams"]["lal"], ff_exp["league_baselines"])

    art_v6 = load_v6_artifact()
    svc = InferenceService(storage=LocalStorageService(root=REPO_ROOT, season=2027))
    r6 = svc.predict_matchup(PredictionRequest(
        home_team="den", away_team="lal", mode="regseason", neutral=False,
        home_rest_days=1, away_rest_days=0, home_b2b=False, away_b2b=True,
        away_out_players=["Luka Doncic"], model_version="v6",
    ))
    f_v6 = {
        fn: (mn + (float(r6.feature_contributions.get(fn, 0.0)) * sd / cf) if abs(cf) > 1e-12 else 0.0)
        for fn, cf, mn, sd in zip(art_v6.linear.features, art_v6.linear.coef, art_v6.linear.mean, art_v6.linear.std)
    }
    f_v7 = {
        **f_v6,
        "non_gt_adj_ortg_diff": ff_m["non_gt_adj_ortg_diff"],
        "roster_true_ft_skill_diff": ff_m["roster_true_ft_skill_diff"],
        "repl_savings_shrunk_damped_diff": d_snap["den"]["repl_savings_shrunk_damped"] - d_snap["lal"]["repl_savings_shrunk_damped"],
        "team_repl_o_diff": d_snap["den"]["team_repl_o"] - d_snap["lal"]["team_repl_o"],
        "darko_lineup_upgrade_diff": d_snap["den"]["darko_lineup_upgrade"] - d_snap["lal"]["darko_lineup_upgrade"],
    }
    ts_raw = json.loads((REPO_ROOT / "data" / "local_team_stats.json").read_text(encoding="utf-8"))
    teams_d = ts_raw.get("teams", ts_raw)
    den_s, lal_s = teams_d.get("den", {}), teams_d.get("lal", {})
    _, sp7_tmp, _, _, _ = score_v7_fn(art_v7, f_v7, neutral=False)
    ev_f = build_even_volatility_features(
        home_pace=float(den_s.get("pace", 99.0)), away_pace=float(lal_s.get("pace", 99.0)),
        home_three_rate=float(den_s.get("three_rate", 0.37)), away_three_rate=float(lal_s.get("three_rate", 0.37)),
        home_missing_par=0.0, away_missing_par=6.13, home_b2b=0.0, away_b2b=1.0,
        min_gp=float(min(den_s.get("gp", 25), lal_s.get("gp", 25))), mu_pred=sp7_tmp,
        home_prior_cont=float(den_s.get("prior_cont", 0.7)), away_prior_cont=float(lal_s.get("prior_cont", 0.7)),
        lineup_upgrade_diff=float(f_v6.get("lineup_upgrade_diff", 0.0)), altitude_shock=1.0,
        lg_three_rate_sum=2.0 * float(ff_exp["league_baselines"].get("lg_3p", 0.37)), neutral=False,
    )
    p7, sp7, sig_i, _, _ = score_v7_fn(art_v7, f_v7, even_features=ev_f, neutral=False)
    stint_sig = float(f_v6.get("stint_lineup_orapm_diff", 0.0)) + 0.5 * float(f_v6.get("stint_top2_rapm_diff", 0.0))
    darko_diff = d_snap["den"]["darko_240_net"] - d_snap["lal"]["darko_240_net"]
    dt_a = evaluate_decision_tier_v7(
        p7, sigma_i=sig_i, sigma_base=float(sig_spec["sigma_base"]), panel_std=0.015,
        stint_rapm_diff=stint_sig, darko_240_net_diff=darko_diff,
        ff_skill_mov_diff=ff_m["ff_asym_skill_mov_diff"],
        repl_savings_diff=f_v7["repl_savings_shrunk_damped_diff"],
        star_out_b2b_stack=ev_f["star_out_b2b_stack"], b2b_diff=-1.0, total_missing_par=6.13,
        rules=dt_rules, track="pure_fundamental",
    )
    dt_b = evaluate_decision_tier_v7(
        p7, p_mkt=0.685, p_hybrid=0.37 * p7 + 0.63 * 0.685,
        sigma_i=sig_i, sigma_base=float(sig_spec["sigma_base"]), panel_std=0.015,
        stint_rapm_diff=stint_sig, darko_240_net_diff=darko_diff,
        ff_skill_mov_diff=ff_m["ff_asym_skill_mov_diff"],
        repl_savings_diff=f_v7["repl_savings_shrunk_damped_diff"],
        star_out_b2b_stack=ev_f["star_out_b2b_stack"], b2b_diff=-1.0, total_missing_par=6.13,
        rules=dt_rules, track="market_aware",
    )
    return {
        "matchup": "LAL @ DEN (2026-12-19, Luka Doncic Out, LAL B2B at altitude, actual LAL 114-106)",
        "vegas_closing_den_prob": 0.685,
        "v6_den_prob": round(float(r6.win_prob_home), 4),
        "v6_fair_spread_den": round(float(r6.fair_spread_home), 2),
        "v7_den_prob": round(float(p7), 4),
        "v7_fair_spread_den": round(float(sp7), 2),
        "lal_team_repl_bpm": round(float(d_snap["lal"]["team_repl_bpm"]), 3),
        "lal_repl_savings_shrunk_damped": round(float(d_snap["lal"]["repl_savings_shrunk_damped"]), 3),
        "star_out_b2b_stack": round(float(ev_f["star_out_b2b_stack"]), 2),
        "ff_asym_skill_mov_diff_den_minus_lal": round(float(ff_m["ff_asym_skill_mov_diff"]), 3),
        "sigma_i": round(float(sig_i), 3),
        "dt_v2_pure_fundamental": {"tier": dt_a["tier"], "downgrade_reasons": dt_a["downgrade_reasons"], "guards": dt_a["guards"]},
        "dt_v2_market_aware": {"tier": dt_b["tier"], "downgrade_reasons": dt_b["downgrade_reasons"], "guards": dt_b["guards"]},
    }
