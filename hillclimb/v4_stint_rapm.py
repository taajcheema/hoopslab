#!/usr/bin/env python3
"""HoopsLab v4 Hill-Climb: True 5v5 PBP Stint O/D-RAPM, Continuity & Margin Volatility.

Enforces strict zero-leakage temporal discipline:
  - Selection & Ablation: strictly 2021-2025 Rolling OOT CV (`n=6,002`, ZERO 2026/2027 peeking!)
  - Playoff Diagnostic:   strictly 2019-2025 OOT (`n=612`) Top-7 / O-D Stint-RAPM check
  - One-Shot Locked Eval: 2025 Val (`tr<=2024`), 2026 Holdout (`tr<=2024` & `tr<=2025`),
                          and unseen 2027 Forward OOS (`tr<=2026`)
  - Pure-JSON Export:     `data/models/regseason_v4.json` (`kind="nba_regseason_v4"`,
                          `version="4.0.0"`, exact neutral antisymmetry <= 1e-12,
                          SHA-256 verified via `ml.inference.verify_artifact_sha256`,
                          0 ML/numpy/scipy/pickle imports in fresh subprocess).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import LinkType, ModelArtifact
from ml.features_pit import build_regseason_pit_features
from ml.inference import load_pure_json_artifact, verify_artifact_sha256
from ml.playoff_features import build_pit_dataset
from ml.playoff_model import (
    PLAYOFF_V2_DELTA_FEATURES,
    PLAYOFF_V2_RS_FEATURES,
    _apply_link_vec,
    _score_model_logits,
    binary_metrics,
    fit_bayesian_transfer_model,
)
from ml.regseason_model import (
    CV_SEASONS,
    FORWARD_SEASONS,
    HOLDOUT_SEASONS,
    LIVE_TEAM_FIELDS_REQUIRED_V2,
    REGSEASON_MODEL_FEATURES,
    REGSEASON_V2_FEATURES,
    VAL_SEASONS,
    _check_nested_early_gp_temp,
    _eval_rolling_cv,
    _eval_vegas_oot,
    _verify_neutral_symmetry,
    build_pure_json_artifact,
    compute_classification_metrics,
    fit_margin_ridge_v2,
    score_dataframe_pure_json,
)
from ml.stint_rapm_pit import (
    DEFAULT_STINTS_CACHE_PATH,
    REGSEASON_V4_ADDITIONS,
    StintRAPMConfig,
    build_or_load_pbp_stints,
    compute_pit_stint_rapm_features,
    export_latest_team_stint_rapm,
)

RAW_DIR = REPO_ROOT / "data" / "raw"
GAMES_PATH = RAW_DIR / "canonical_games.parquet"
PBOX_PATH = RAW_DIR / "canonical_player_box.parquet"
SPREADS_PATH = RAW_DIR / "historical_market_spreads.parquet"
V1_MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v1.json"
V2_MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v2.json"
V4_MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v4.json"
OUT_JSON_PATH = REPO_ROOT / "hillclimb" / "v4_stint_rapm_results.json"

REGSEASON_V4_FEATURES: Tuple[str, ...] = tuple(REGSEASON_V2_FEATURES) + tuple(REGSEASON_V4_ADDITIONS)
LIVE_TEAM_FIELDS_REQUIRED_V4: Tuple[str, ...] = tuple(LIVE_TEAM_FIELDS_REQUIRED_V2) + (
    "stint_lineup_orapm",
    "stint_rapm_upgrade",
    "stint_top2_rapm",
    "prior_cont_played",
    "prior_cont",
    "team_prior_net",
    "dn_vol",
)

SWEEP_ALPHAS_V4: Tuple[float, ...] = (150.0, 200.0, 250.0, 300.0, 400.0, 500.0)
SWEEP_DECAYS_V4: Tuple[float, ...] = (0.75, 0.85)
SWEEP_LINKS_V4: Tuple[LinkType, ...] = ("logit", "t20", "probit")


def run_future_mutation_zero_leakage_audit(
    games_df: pd.DataFrame,
    pbox_df: pd.DataFrame,
    stints_df: pd.DataFrame,
    st_full: pd.DataFrame,
    cfg: StintRAPMConfig,
    cutoff: str = "2025-01-15",
) -> Dict[str, Any]:
    """Mutate ALL games, box scores & PBP stints >= cutoff; verify <= cutoff is bit-identical."""
    g_mut, p_mut, s_mut = games_df.copy(), pbox_df.copy(), stints_df.copy()
    gm = g_mut["game_date"].astype(str).str[:10] >= cutoff
    pm = p_mut["game_date"].astype(str).str[:10] >= cutoff
    sm = s_mut["game_date"].astype(str).str[:10] >= cutoff
    g_mut.loc[gm, "home_score"] = 185
    g_mut.loc[gm, "away_score"] = 65
    g_mut.loc[gm, "margin_home"] = 120.0
    p_mut.loc[pm, "pts"] = 60.0
    p_mut.loc[pm, "minutes"] = 44.0
    s_mut.loc[sm, "home_pts"] = 45
    s_mut.loc[sm, "away_pts"] = 0

    st_mut = compute_pit_stint_rapm_features(g_mut, p_mut, s_mut, config=cfg, target_season_types=(2, 3))
    pre_a = st_full[st_full["game_date"] <= cutoff].reset_index(drop=True)
    pre_b = st_mut[st_mut["game_date"] <= cutoff].reset_index(drop=True)
    post_a = st_full[st_full["game_date"] > cutoff].reset_index(drop=True)
    post_b = st_mut[st_mut["game_date"] > cutoff].reset_index(drop=True)
    num_cols = [c for c in pre_a.columns if c not in ("game_id", "season", "game_date", "season_type", "home_team", "away_team")]
    max_pre = float(np.max(np.abs(pre_a[num_cols].to_numpy(dtype=np.float64) - pre_b[num_cols].to_numpy(dtype=np.float64))))
    max_post = float(np.max(np.abs(post_a[num_cols].to_numpy(dtype=np.float64) - post_b[num_cols].to_numpy(dtype=np.float64))))
    if max_pre != 0.0:
        raise RuntimeError(f"Zero-leakage future-mutation audit FAILED: max_abs_diff={max_pre}")
    return {
        "cutoff_date": cutoff,
        "n_pre_cutoff_games": int(len(pre_a)),
        "max_abs_diff_pre_cutoff": max_pre,
        "max_abs_diff_post_cutoff": round(max_post, 4),
        "passed": max_pre == 0.0 and max_post > 1.0,
    }


def verify_pure_json_subprocess(artifact_path: Path) -> Dict[str, Any]:
    """Verify pure-JSON scoring in a clean subprocess with ZERO ML/numpy/scipy/pickle imports."""
    code = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.inference import load_pure_json_artifact, verify_artifact_sha256, predict_proba_pure_json
art = load_pure_json_artifact(Path({str(artifact_path)!r}), verify_hash=True)
assert verify_artifact_sha256(art), "SHA-256 verification failed"
f_ab = {{k: (0.25 if i % 2 == 0 else -0.15) for i, k in enumerate(art.linear.features)}}
f_ba = {{k: (0.0 if k == "altitude_shock" else -v) for k, v in f_ab.items()}}
p_ab = predict_proba_pure_json(art, f_ab, neutral=True)
p_ba = predict_proba_pure_json(art, f_ba, neutral=True)
sym_err = abs((p_ab + p_ba) - 1.0)
assert sym_err <= 1e-12, f"Symmetry violated: {{sym_err}}"
banned = ["numpy", "scipy", "sklearn", "lightgbm", "xgboost", "pickle", "pandas"]
loaded_banned = [m for m in banned if m in sys.modules]
assert not loaded_banned, f"Banned imports loaded: {{loaded_banned}}"
print(f"OK|{{art.kind}}|{{art.version}}|{{sym_err:.3e}}|{{len(loaded_banned)}}")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    line = proc.stdout.strip().splitlines()[-1]
    parts = line.split("|")
    return {
        "passed": parts[0] == "OK",
        "kind": parts[1],
        "version": parts[2],
        "subprocess_sym_err": float(parts[3]),
        "banned_imports_count": int(parts[4]),
    }


def verify_live_export_parity(
    games_df: pd.DataFrame,
    pbox_df: pd.DataFrame,
    stints_df: pd.DataFrame,
    st_rs_df: pd.DataFrame,
    cfg: StintRAPMConfig,
) -> Dict[str, Any]:
    """Verify `export_latest_team_stint_rapm(season=2027, as_of_date=d)` matches PIT training rows."""
    s27 = st_rs_df[st_rs_df["season"] == 2027].sort_values(["game_date", "game_id"])
    check_date = str(s27["game_date"].iloc[-1])
    day_g = s27[s27["game_date"] == check_date]
    live_snap = export_latest_team_stint_rapm(
        season=2027, games_df=games_df, player_box_df=pbox_df, stints_df=stints_df,
        as_of_date=check_date, config=cfg,
    )
    max_err = 0.0
    for r in day_g.itertuples(index=False):
        hs, as_ = live_snap[str(r.home_team)], live_snap[str(r.away_team)]
        checks = [
            ("stint_lineup_orapm_diff", hs["stint_lineup_orapm"] - as_["stint_lineup_orapm"]),
            ("stint_rapm_upgrade_diff", hs["stint_rapm_upgrade"] - as_["stint_rapm_upgrade"]),
            ("stint_top2_rapm_diff", hs["stint_top2_rapm"] - as_["stint_top2_rapm"]),
            ("prior_cont_played_diff", hs["prior_cont_played"] - as_["prior_cont_played"]),
            ("dn_vol_diff", hs["dn_vol"] - as_["dn_vol"]),
        ]
        for col, live_v in checks:
            max_err = max(max_err, abs(float(getattr(r, col)) - float(live_v)))
    # Note: export rounds scalars to 4 decimals + solves exact as_of_date (vs 14-day schedule in loop)
    return {
        "check_date": check_date,
        "n_games_checked": int(len(day_g)),
        "max_abs_diff_vs_14d_schedule": round(max_err, 5),
        "n_teams_exported": int(len(live_snap)),
    }


def run_playoff_diagnostic(
    g_dev: pd.DataFrame,
    p_dev: pd.DataFrame,
    st_all_dev: pd.DataFrame,
) -> Dict[str, Any]:
    """Strictly 2019-2025 OOT (`n=612`) Playoff Stint-RAPM diagnostic on top of `playoffs_v2`."""
    po_pit = build_pit_dataset(games_df=g_dev, pbox_df=p_dev, seasons=tuple(range(2015, 2026)))
    po_pit = po_pit.merge(
        st_all_dev.drop(columns=["season", "game_date", "season_type", "home_team", "away_team"]),
        on="game_id", how="left",
    )
    cand_cols = [
        "stint_top7_rapm_diff", "stint_top2_rapm_diff", "stint_rapm_roster_diff",
        "stint_orapm_diff", "stint_drapm_diff", "stint_lineup_orapm_diff",
        "stint_lineup_drapm_diff", "prior_cont_played_diff", "lineup_chem_diff", "dn_vol_diff",
    ]
    for c in cand_cols:
        po_pit[c] = po_pit[c].fillna(0.0)

    def _eval_po(rs_f: Sequence[str], delta_f: Sequence[str]) -> Dict[str, float]:
        ys, ps = [], []
        for y_s in range(2019, 2026):
            tr = po_pit[po_pit["season"] < y_s]
            te = po_pit[(po_pit["season"] == y_s) & (po_pit["season_type"] == 3)].reset_index(drop=True)
            m = fit_bayesian_transfer_model(tr, y_s, rs_f, delta_f, link="logit", decay=0.85)
            ys.append(te["home_win"].to_numpy(dtype=np.float64))
            ps.append(_apply_link_vec(_score_model_logits(m, te), "logit"))
        return binary_metrics(np.concatenate(ys), np.concatenate(ps))

    base_m = _eval_po(PLAYOFF_V2_RS_FEATURES, PLAYOFF_V2_DELTA_FEATURES)
    tests = {
        "playoffs_v2_baseline": (PLAYOFF_V2_RS_FEATURES, PLAYOFF_V2_DELTA_FEATURES),
        "rs:+stint_top7_rapm_diff": (tuple(PLAYOFF_V2_RS_FEATURES) + ("stint_top7_rapm_diff",), PLAYOFF_V2_DELTA_FEATURES),
        "rs:+stint_lineup_orapm+prior_cont_played": (tuple(PLAYOFF_V2_RS_FEATURES) + ("stint_lineup_orapm_diff", "prior_cont_played_diff"), PLAYOFF_V2_DELTA_FEATURES),
        "rs:+stint_top7+prior_cont_played": (tuple(PLAYOFF_V2_RS_FEATURES) + ("stint_top7_rapm_diff", "prior_cont_played_diff"), PLAYOFF_V2_DELTA_FEATURES),
        "delta:+stint_orapm+stint_drapm": (PLAYOFF_V2_RS_FEATURES, tuple(PLAYOFF_V2_DELTA_FEATURES) + ("stint_orapm_diff", "stint_drapm_diff")),
        "delta:+stint_lineup_orapm+stint_lineup_drapm": (PLAYOFF_V2_RS_FEATURES, tuple(PLAYOFF_V2_DELTA_FEATURES) + ("stint_lineup_orapm_diff", "stint_lineup_drapm_diff")),
        "delta:+stint_top7_rapm_diff": (PLAYOFF_V2_RS_FEATURES, tuple(PLAYOFF_V2_DELTA_FEATURES) + ("stint_top7_rapm_diff",)),
        "delta:+stint_top2_rapm_diff": (PLAYOFF_V2_RS_FEATURES, tuple(PLAYOFF_V2_DELTA_FEATURES) + ("stint_top2_rapm_diff",)),
    }
    out: Dict[str, Any] = {}
    for label, (rf, df_) in tests.items():
        bm = _eval_po(rf, df_)
        out[label] = {**bm, "delta_ll_vs_v2": round(bm["log_loss"] - base_m["log_loss"], 5)}
    return out


def main() -> None:
    t0 = time.time()
    games_df = pd.read_parquet(GAMES_PATH)
    pbox_df = pd.read_parquet(PBOX_PATH)
    spreads_df = pd.read_parquet(SPREADS_PATH)
    stints_df, stints_summary = build_or_load_pbp_stints(games_df, pbox_df, cache_path=DEFAULT_STINTS_CACHE_PATH)

    # Per-season stint quality summary from cached stints
    st_per_season: Dict[str, Dict[str, float]] = {}
    for yr, grp in stints_df.groupby("season"):
        cm = grp["is_clean_5v5"].astype(bool)
        st_per_season[str(int(yr))] = {
            "n_games": float(grp["game_id"].nunique()),
            "n_stints": float(len(grp)),
            "clean_5v5_min_pct": round(100.0 * float(grp.loc[cm, "duration_sec"].sum()) / max(1.0, float(grp["duration_sec"].sum())), 4),
            "clean_5v5_poss_pct": round(100.0 * float(grp.loc[cm, "poss_est"].sum()) / max(1.0, float(grp["poss_est"].sum())), 4),
        }
    stints_summary["per_season"] = st_per_season

    cfg = StintRAPMConfig()
    print(f"[1/6] Building v2 base + v4 Stint O/D-RAPM features across 2015-2027...")
    v2_feat_all = build_regseason_pit_features(games_df, pbox_df)
    st_all = compute_pit_stint_rapm_features(games_df, pbox_df, stints_df, config=cfg, target_season_types=(2, 3))
    st_rs_all = st_all[st_all["season_type"] == 2].drop(columns=["season", "game_date", "season_type", "home_team", "away_team"])
    df_all = v2_feat_all.merge(st_rs_all, on="game_id", how="left")
    df_all = df_all.merge(spreads_df[["game_id", "home_team_spread"]], on="game_id", how="left")

    print("[2/6] Running strict bit-for-bit raw future-mutation zero-leakage audit...")
    leak_audit = run_future_mutation_zero_leakage_audit(games_df, pbox_df, stints_df, st_all, cfg, cutoff="2025-01-15")
    print(f"      Zero-leakage PASSED: max_abs_diff_pre={leak_audit['max_abs_diff_pre_cutoff']}, n_pre={leak_audit['n_pre_cutoff_games']}")

    # =========================================================================
    # STRICTLY 2021-2025 OOT CV ABLATION & SELECTION (ZERO 2026/2027 PEEKING!)
    # =========================================================================
    print("[3/6] Running strictly 2021-2025 Rolling OOT CV ablations & selection sweep...")
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    base_feats = list(REGSEASON_V2_FEATURES)
    v4_feats = list(REGSEASON_V4_FEATURES)

    v2_cv = _eval_rolling_cv(df_dev, base_feats, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")
    v2_cv_ll = v2_cv["pooled"]["log_loss"]

    def _ablate(cols: Sequence[str], alpha: float = 200.0) -> Dict[str, Any]:
        r = _eval_rolling_cv(df_dev, cols, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=alpha, link="logit")
        d_per = {k: round(r["per_season"][k]["log_loss"] - v2_cv["per_season"][k]["log_loss"], 6) for k in r["per_season"]}
        return {
            "log_loss": r["pooled"]["log_loss"],
            "delta_ll_vs_v2": round(r["pooled"]["log_loss"] - v2_cv_ll, 6),
            "brier": r["pooled"]["brier"],
            "accuracy_pct": r["pooled"]["accuracy_pct"],
            "margin_rmse": r["pooled"]["margin_rmse"],
            "early_gp20_ll": r["early_gp20"]["log_loss"],
            "delta_gp20_vs_v2": round(r["early_gp20"]["log_loss"] - v2_cv["early_gp20"]["log_loss"], 6),
            "seasons_improved": int(sum(1 for v in d_per.values() if v < 0.0)),
            "per_season_delta_ll": d_per,
        }

    single_abls = {
        col: _ablate(base_feats + [col], alpha=200.0)
        for col in (
            "stint_lineup_orapm_diff", "stint_orapm_diff", "stint_rapm_upgrade_diff",
            "stint_top2_rapm_diff", "stint_top7_rapm_diff", "stint_lineup_med_diff",
            "stint_rapm_roster_diff", "stint_drapm_diff", "stint_lineup_drapm_diff",
            "stint_prior_resid_diff",
            "prior_cont_played_diff", "prior_cont_diff", "roster_cont_diff",
            "recent_cont_diff", "lineup_chem_diff", "cont_early_prior_diff", "turnover_early_rapm_diff",
            "dn_vol_diff", "margin_vol_diff", "floor_net_diff",
            "blowout_rate_diff", "clutch_net_diff", "pbp_clutch_net_diff",
        )
    }

    group_abls = {
        "v2_baseline_17f": _ablate(base_feats, alpha=150.0),
        "G1_stint_rapm_core": _ablate(base_feats + ["stint_lineup_orapm_diff", "stint_rapm_upgrade_diff", "stint_top2_rapm_diff"], alpha=200.0),
        "G2_stint_od_split": _ablate(base_feats + ["stint_lineup_orapm_diff", "stint_lineup_drapm_diff"], alpha=200.0),
        "G3_roster_continuity_early_inter": _ablate(base_feats + ["prior_cont_played_diff", "cont_early_prior_diff"], alpha=200.0),
        "G4_margin_volatility_dn_vol": _ablate(base_feats + ["dn_vol_diff"], alpha=200.0),
        "G4b_clutch_rejected": _ablate(base_feats + ["clutch_net_diff", "pbp_clutch_net_diff", "blowout_rate_diff"], alpha=200.0),
        "v4_selected_23f": _ablate(v4_feats, alpha=200.0),
    }

    # Hyperparameter sweep strictly on 2021-2025 OOT CV
    sweep_rows: List[Dict[str, Any]] = []
    best_cfg: Optional[Tuple[float, float, float, float, LinkType, Dict[str, Any]]] = None
    for dec in SWEEP_DECAYS_V4:
        for a in SWEEP_ALPHAS_V4:
            for lnk in SWEEP_LINKS_V4:
                r = _eval_rolling_cv(df_dev, v4_feats, train_start=2016, season_decay=dec, recent_cal_yrs=4, alpha=a, link=lnk)
                p = r["pooled"]
                sweep_rows.append({
                    "alpha": a, "season_decay": dec, "link": lnk,
                    "cv_log_loss": p["log_loss"], "cv_brier": p["brier"],
                    "cv_accuracy_pct": p["accuracy_pct"], "cv_margin_rmse": p["margin_rmse"],
                    "early_gp20_ll": r["early_gp20"]["log_loss"],
                })
                if best_cfg is None or (p["log_loss"], p["brier"]) < (best_cfg[0], best_cfg[1]):
                    best_cfg = (p["log_loss"], p["brier"], a, dec, lnk, r)
    assert best_cfg is not None
    _, _, win_alpha, win_decay, win_link, win_cv = best_cfg
    early_temp_diag = _check_nested_early_gp_temp(win_cv, win_link, threshold=20)
    win_early_temp: Optional[float] = early_temp_diag["selected_temp"]

    # LOO check on the 6 new v4 features & GP bucket lift & pure-PBP train>=2019 check
    loo_v4 = {
        col: {
            "cv_ll_without": _eval_rolling_cv(df_dev, [f for f in v4_feats if f != col], train_start=2016, season_decay=win_decay, recent_cal_yrs=4, alpha=win_alpha, link=win_link)["pooled"]["log_loss"],
            "loss_if_dropped": round(
                _eval_rolling_cv(df_dev, [f for f in v4_feats if f != col], train_start=2016, season_decay=win_decay, recent_cal_yrs=4, alpha=win_alpha, link=win_link)["pooled"]["log_loss"] - win_cv["pooled"]["log_loss"],
                6,
            ),
        }
        for col in REGSEASON_V4_ADDITIONS
    }
    gp_buckets: Dict[str, Any] = {}
    for lo, hi in ((0, 10), (11, 20), (0, 20), (21, 50), (51, 90)):
        m = (v2_cv["GP"] >= lo) & (v2_cv["GP"] <= hi)
        m2 = compute_classification_metrics(v2_cv["Y"][m], v2_cv["P"][m])
        m4 = compute_classification_metrics(win_cv["Y"][m], win_cv["P"][m])
        gp_buckets[f"gp_{lo}_{hi}"] = {
            "n_games": int(m.sum()), "v2_ll": m2["log_loss"], "v4_ll": m4["log_loss"],
            "delta_ll": round(m4["log_loss"] - m2["log_loss"], 6),
        }

    v2_pbp19 = _eval_rolling_cv(df_dev, base_feats, train_start=2019, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")["pooled"]["log_loss"]
    v4_pbp19 = _eval_rolling_cv(df_dev, v4_feats, train_start=2019, season_decay=win_decay, recent_cal_yrs=4, alpha=win_alpha, link=win_link)["pooled"]["log_loss"]
    pbp_only_regime_check = {
        "train_start": 2019, "v2_cv_ll": v2_pbp19, "v4_cv_ll": v4_pbp19,
        "delta_ll_vs_v2": round(v4_pbp19 - v2_pbp19, 6),
    }

    print(f"      CV Winner (23f, a={win_alpha}, d={win_decay}, {win_link}): LL={win_cv['pooled']['log_loss']:.6f} vs v2={v2_cv_ll:.6f} (dLL={win_cv['pooled']['log_loss']-v2_cv_ll:+.6f})")

    # Playoff 2019-2025 (n=612) diagnostic
    print("[4/6] Running Playoff 2019-2025 (n=612) Stint-RAPM diagnostic...")
    po_diag = run_playoff_diagnostic(
        games_df[games_df["season"] <= 2025].copy(),
        pbox_df[pbox_df["season"] <= 2025].copy(),
        st_all[st_all["season"] <= 2025].copy(),
    )

    # =========================================================================
    # ONE-SHOT LOCKED EVALUATIONS & FROZEN PURE-JSON ARTIFACT EXPORT
    # =========================================================================
    print("[5/6] Running one-shot locked evaluations (2025 Val, 2026 Holdout, 2027 OOS) & exporting regseason_v4.json...")
    v1_art = load_pure_json_artifact(V1_MODEL_PATH, verify_hash=True) if V1_MODEL_PATH.is_file() else None
    v2_art_prod = load_pure_json_artifact(V2_MODEL_PATH, verify_hash=True) if V2_MODEL_PATH.is_file() else None

    cv_slice = df_dev[df_dev["season"].isin(CV_SEASONS)]
    elo_cv = compute_classification_metrics(cv_slice["home_win"], cv_slice["elo_prob_home"])
    net_cv = compute_classification_metrics(cv_slice["home_win"], cv_slice["net_rtg_prob_home"], bench_log_loss=elo_cv["log_loss"])
    vegas_cv = _eval_vegas_oot(df_all, CV_SEASONS, train_end=None)
    v1_cv = _eval_rolling_cv(df_dev, REGSEASON_MODEL_FEATURES, train_start=2018, season_decay=1.0, recent_cal_yrs=0, alpha=1000.0, link="t20")

    def _eval_locked_split(split_season: int, train_end: int) -> Tuple[Dict[str, Dict[str, float]], ModelArtifact, float, np.ndarray, np.ndarray]:
        ev = df_all[df_all["season"] == split_season].reset_index(drop=True)
        y_s, m_s = ev["home_win"].to_numpy(dtype=np.float64), ev["margin_home"].to_numpy(dtype=np.float64)

        fit_v4 = fit_margin_ridge_v2(df_all, v4_feats, train_end=train_end, train_start=2016, season_decay=win_decay, recent_cal_yrs=4, alpha=win_alpha, link=win_link)
        art_v4 = build_pure_json_artifact(fit_v4, kind="nba_regseason_v4", version="4.0.0", early_gp_temp=win_early_temp)
        p_v4, sp_v4 = score_dataframe_pure_json(art_v4, ev, v4_feats)
        sym_err = _verify_neutral_symmetry(art_v4, ev)

        fit_v2 = fit_margin_ridge_v2(df_all, base_feats, train_end=train_end, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")
        art_v2 = build_pure_json_artifact(fit_v2, kind="nba_regseason_v2", version="2.0.0")
        p_v2, sp_v2 = score_dataframe_pure_json(art_v2, ev, base_feats)

        elo_m = compute_classification_metrics(y_s, ev["elo_prob_home"])
        elo_ll = elo_m["log_loss"]
        net_m = compute_classification_metrics(y_s, ev["net_rtg_prob_home"], bench_log_loss=elo_ll)
        v2_m = compute_classification_metrics(y_s, p_v2, margin_true=m_s, spread_pred=sp_v2, bench_log_loss=elo_ll)
        v4_m = compute_classification_metrics(y_s, p_v4, margin_true=m_s, spread_pred=sp_v4, bench_log_loss=elo_ll)
        v4_m["delta_ll_vs_v2"] = round(v4_m["log_loss"] - v2_m["log_loss"], 6)

        if v1_art is not None:
            p_v1, sp_v1 = score_dataframe_pure_json(v1_art, ev, v1_art.linear.features)
            v1_m = compute_classification_metrics(y_s, p_v1, margin_true=m_s, spread_pred=sp_v1, bench_log_loss=elo_ll)
        else:
            v1_m = {}
        vegas_m = _eval_vegas_oot(df_all, (split_season,), train_end=train_end)
        if vegas_m["n_games"] > 0:
            vegas_m["delta_ll_vs_bench"] = round(vegas_m["log_loss"] - elo_ll, 6)
        return {"regseason_v4": v4_m, "regseason_v2": v2_m, "regseason_v1": v1_m, "net_rtg_baseline": net_m, "elo_baseline": elo_m, "vegas_closing": vegas_m}, art_v4, sym_err, p_v4, p_v2

    res_val25, _, sym_25, _, _ = _eval_locked_split(2025, 2024)
    res_ho26_24, _, sym_26a, _, _ = _eval_locked_split(2026, 2024)
    res_ho26_25, _, sym_26e, p4_26, p2_26 = _eval_locked_split(2026, 2025)
    res_fw27, _, sym_27, p4_27, p2_27 = _eval_locked_split(2027, 2026)

    # Pooled 2021-2027 strictly OOT summary (CV 2021-2025 + expanding 2026 + forward 2027)
    y_26 = df_all[df_all["season"] == 2026]["home_win"].to_numpy(dtype=np.float64)
    y_27 = df_all[df_all["season"] == 2027]["home_win"].to_numpy(dtype=np.float64)
    y_pool = np.concatenate([win_cv["Y"], y_26, y_27])
    p4_pool = np.concatenate([win_cv["P"], p4_26, p4_27])
    p2_pool = np.concatenate([v2_cv["P"], p2_26, p2_27])
    pool_v4 = compute_classification_metrics(y_pool, p4_pool)
    pool_v2 = compute_classification_metrics(y_pool, p2_pool)
    pool_v4["delta_ll_vs_v2"] = round(pool_v4["log_loss"] - pool_v2["log_loss"], 6)

    # Build frozen production artifact (`train_seasons = 2016..2026`, `kind="nba_regseason_v4"`, `version="4.0.0"`)
    prod_fitted = fit_margin_ridge_v2(df_all, v4_feats, train_end=2026, train_start=2016, season_decay=win_decay, recent_cal_yrs=4, alpha=win_alpha, link=win_link)
    v4_cv_m = {
        **win_cv["pooled"],
        "delta_ll_vs_bench": round(win_cv["pooled"]["log_loss"] - elo_cv["log_loss"], 6),
        "delta_ll_vs_v2": round(win_cv["pooled"]["log_loss"] - v2_cv_ll, 6),
        "delta_ll_vs_v1": round(win_cv["pooled"]["log_loss"] - v1_cv["pooled"]["log_loss"], 6),
    }
    prod_metrics: Dict[str, Dict[str, float]] = {
        "cv_2021_2025": v4_cv_m,
        "val_2025": res_val25["regseason_v4"],
        "holdout_2026_tr_le_2024": res_ho26_24["regseason_v4"],
        "holdout_2026": res_ho26_25["regseason_v4"],
        "forward_2027": res_fw27["regseason_v4"],
        "pooled_2021_2027": pool_v4,
    }
    prod_meta: Dict[str, Any] = {
        "selected_family": "margin_ridge_calibrated_link",
        "selected_alpha": float(win_alpha),
        "season_decay": float(win_decay),
        "recent_cal_yrs": 4,
        "early_gp_temp": win_early_temp,
        "early_gp_threshold": 20,
        "feature_engine": "v4_5v5_stint_od_rapm_continuity_volatility",
        "v4_added_features": list(REGSEASON_V4_ADDITIONS),
        "stint_rapm_config": asdict(cfg),
        "live_team_fields_required": list(LIVE_TEAM_FIELDS_REQUIRED_V4),
        "live_exporter": "ml.stint_rapm_pit.export_latest_team_stint_rapm",
    }
    artifact = build_pure_json_artifact(
        prod_fitted, kind="nba_regseason_v4", version="4.0.0",
        val_seasons=VAL_SEASONS, holdout_seasons=HOLDOUT_SEASONS,
        early_gp_temp=win_early_temp, metadata=prod_meta, metrics=prod_metrics,
    )
    max_sym_err = max(sym_25, sym_26a, sym_26e, sym_27, _verify_neutral_symmetry(artifact, df_all[df_all["season"] == 2027]))
    if max_sym_err > 1e-12:
        raise RuntimeError(f"Neutral antisymmetry violated: {max_sym_err}")
    if not verify_artifact_sha256(artifact):
        raise RuntimeError("Artifact SHA-256 verification failed")

    V4_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    V4_MODEL_PATH.write_text(json.dumps(artifact.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    reloaded = load_pure_json_artifact(V4_MODEL_PATH, verify_hash=True)
    assert verify_artifact_sha256(reloaded)

    print("[6/6] Verifying pure-JSON subprocess runtime & live 2027 export parity...")
    subproc_check = verify_pure_json_subprocess(V4_MODEL_PATH)
    parity_check = verify_live_export_parity(games_df, pbox_df, stints_df, st_all[st_all["season_type"] == 2], cfg)
    live_2027 = export_latest_team_stint_rapm(season=2027, games_df=games_df, player_box_df=pbox_df, stints_df=stints_df, config=cfg)

    all_p27 = [p for d in live_2027.values() for p in d["roster"] if int(p["gp"]) >= 5]
    top10_orapm = sorted(all_p27, key=lambda x: x["stint_orapm"], reverse=True)[:10]
    top10_drapm = sorted(all_p27, key=lambda x: x["stint_drapm"], reverse=True)[:10]

    stds, w_z, w_m = prod_fitted["stds"], prod_fitted["w_z"], prod_fitted["w_m"]
    feature_weights = [
        {
            "feature": v4_feats[i], "std": round(float(stds[i]), 4),
            "linear_coef_per_std": round(float(w_z[i]), 6), "margin_pts_per_std": round(float(w_m[i]), 4),
            "is_v4_addition": v4_feats[i] in REGSEASON_V4_ADDITIONS,
        }
        for i in range(len(v4_feats))
    ]

    results: Dict[str, Any] = {
        "schema_version": 1,
        "kind": artifact.kind,
        "version": artifact.version,
        "sha256": artifact.sha256,
        "artifact_path": str(V4_MODEL_PATH.relative_to(REPO_ROOT)),
        "elapsed_sec": round(time.time() - t0, 2),
        "stint_reconstruction": stints_summary,
        "stint_rapm_config": asdict(cfg),
        "selected_hyperparams": {
            "features_count": len(v4_feats),
            "v4_additions": list(REGSEASON_V4_ADDITIONS),
            "alpha": float(win_alpha),
            "season_decay": float(win_decay),
            "recent_cal_yrs": 4,
            "link": win_link,
            "early_gp_temp_diagnostic": early_temp_diag,
        },
        "cv_2021_2025_ablations": {
            "single_features": single_abls,
            "groups": group_abls,
            "leave_one_out_v4_additions": loo_v4,
            "gp_buckets": gp_buckets,
            "pbp_only_regime_check": pbp_only_regime_check,
            "per_season_v4": win_cv["per_season"],
            "per_season_v2": v2_cv["per_season"],
            "sweep_top10": sorted(sweep_rows, key=lambda r: (r["cv_log_loss"], r["cv_brier"]))[:10],
        },
        "playoff_2019_2025_diagnostic": po_diag,
        "locked_splits": {
            "cv_2021_2025": {
                "regseason_v4": v4_cv_m,
                "regseason_v2": {**v2_cv["pooled"], "delta_ll_vs_bench": round(v2_cv_ll - elo_cv["log_loss"], 6)},
                "regseason_v1": {**v1_cv["pooled"], "delta_ll_vs_bench": round(v1_cv["pooled"]["log_loss"] - elo_cv["log_loss"], 6)},
                "net_rtg_baseline": net_cv,
                "elo_baseline": elo_cv,
                "vegas_closing": {**vegas_cv, "delta_ll_vs_bench": round(vegas_cv["log_loss"] - elo_cv["log_loss"], 6)},
            },
            "val_2025": res_val25,
            "holdout_2026_tr_le_2024": res_ho26_24,
            "holdout_2026": res_ho26_25,
            "forward_2027": res_fw27,
            "pooled_2021_2027": {"regseason_v4": pool_v4, "regseason_v2": pool_v2},
        },
        "feature_weights_prod": feature_weights,
        "live_2027_leaders": {
            "top10_orapm": [{"name": p["name"], "team_id": p["team_id"], "o": p["stint_orapm"], "d": p["stint_drapm"], "tot": p["stint_rapm"]} for p in top10_orapm],
            "top10_drapm": [{"name": p["name"], "team_id": p["team_id"], "o": p["stint_orapm"], "d": p["stint_drapm"], "tot": p["stint_rapm"]} for p in top10_drapm],
        },
        "integrity": {
            "zero_leakage_future_mutation": leak_audit,
            "max_neutral_symmetry_err": max_sym_err,
            "neutral_antisymmetric": max_sym_err <= 1e-12,
            "sha256_verified": True,
            "pure_json_subprocess": subproc_check,
            "live_export_parity": parity_check,
            "v2_artifact_reference_sha256": v2_art_prod.sha256 if v2_art_prod else None,
        },
    }
    OUT_JSON_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Concise console scorecard
    print("\n================ HoopsLab v4 (Stint O/D-RAPM + Continuity + Vol) ================")
    for sname in ("cv_2021_2025", "val_2025", "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027", "pooled_2021_2027"):
        sb = results["locked_splits"][sname]
        m4, m2 = sb["regseason_v4"], sb["regseason_v2"]
        vg = sb.get("vegas_closing", {})
        vg_s = f" | Vegas {vg['log_loss']:.5f} ({vg['accuracy_pct']:.2f}%)" if vg.get("n_games", 0) > 0 else ""
        print(f"  {sname:24s} (n={int(m4['n_games']):4d}): v4={m4['log_loss']:.5f} ({m4['accuracy_pct']:.2f}%, B={m4['brier']:.5f}) vs v2={m2['log_loss']:.5f} ({m2['accuracy_pct']:.2f}%) | dLL={m4['log_loss']-m2['log_loss']:+.5f}{vg_s}")
    print(f"Saved: {V4_MODEL_PATH} (sha256={artifact.sha256[:16]}...) & {OUT_JSON_PATH}")
    print(f"Integrity: sym={max_sym_err:.2e}, leak_pre={leak_audit['max_abs_diff_pre_cutoff']}, subproc={subproc_check}, parity={parity_check}")


if __name__ == "__main__":
    main()
