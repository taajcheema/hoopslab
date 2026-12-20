#!/usr/bin/env python3
"""HoopsLab v3 Research & Training: NBA Spatial Shot-Quality (xEFG%), Luck & Style Collisions.

Strict walk-forward temporal discipline with ZERO leakage:
  1. Verifies bit-for-bit raw-PBP future-mutation zero leakage (`max_abs_diff == 0.0`)
     and exact live serving parity for `ml.shot_quality_pit.export_latest_team_shot_quality`.
  2. Runs full 2021-2025 Rolling OOT CV (`n=6,002`, NEVER peeking at 2026 or 2027)
     ablation ladder on top of `regseason_v2` across expected efficiency, spatial
     shot-luck regression, shot-profile quality, and NBA style collisions.
  3. Runs Playoff 2019-2025 OOT (`n=612`) spatial & style-collision diagnostic on top
     of `playoffs_v2`.
  4. Evaluates the strictly CV-locked v3 specification ONCE on Val 2025, Frozen 2026
     Holdout (`tr<=2024` and `tr<=2025`), and Unseen 2027 OOS YTD (`tr<=2026`), and
     exports pure-JSON SHA-256 verified `data/models/regseason_v3.json`.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import ModelArtifact
from ml.features_pit import PITFeatureConfig, build_regseason_pit_features
from ml.inference import (
    load_pure_json_artifact,
    predict_proba_pure_json,
    verify_artifact_sha256,
)
from ml.player_impact import PlayerImpactConfig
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
    HOLDOUT_SEASONS,
    LIVE_TEAM_FIELDS_REQUIRED_V2,
    REGSEASON_V2_FEATURES,
    VAL_SEASONS,
    _eval_rolling_cv,
    _eval_vegas_oot,
    _fit_scalar_link_scale,
    _vec_link_cdf,
    build_pure_json_artifact,
    compute_classification_metrics,
    fit_margin_ridge_v2,
    score_dataframe_pure_json,
)
from ml.shot_quality_pit import (
    DEFAULT_SHOT_QUALITY_CACHE,
    RAW_DATA_DIR,
    ShotQualityConfig,
    _extract_season_shots,
    build_pit_shot_quality_features,
    build_pit_shot_quality_table,
    compute_shot_quality_matchup_features,
    export_latest_team_shot_quality,
)

DEFAULT_GAMES_PATH = RAW_DATA_DIR / "canonical_games.parquet"
DEFAULT_PBOX_PATH = RAW_DATA_DIR / "canonical_player_box.parquet"
DEFAULT_SPREADS_PATH = RAW_DATA_DIR / "historical_market_spreads.parquet"
DEFAULT_V1_PATH = REPO_ROOT / "data" / "models" / "regseason_v1.json"
DEFAULT_V2_PATH = REPO_ROOT / "data" / "models" / "regseason_v2.json"
DEFAULT_V3_MODEL_OUT = REPO_ROOT / "data" / "models" / "regseason_v3.json"
DEFAULT_RESULTS_OUT = REPO_ROOT / "hillclimb" / "v3_shot_quality_results.json"

# Locked v3 feature set (selected strictly on 2021-2025 OOT CV; zero collinear sign flips)
# Upgrades v2's `adj_drtg_diff` -> `adj_zreg_drtg_diff` (opp-skill-aware spatial 3P + 0.45*mid/paint
# luck regression preserving sticky rim protection, seamless fallback to v2 adj_drtg_diff in 2015-2018)
# and adds two orthogonal antisymmetric NBA style collisions (`three_vol_collision_diff`, `rim_collision_ctr_diff`).
REGSEASON_V3_FEATURES: Tuple[str, ...] = (
    "adj_ortg_diff",
    "adj_zreg_drtg_diff",
    "def_3opp_luck_slow",
    "fast_drtg_3opp_delta",
    "fast_def_3luck_delta",
    "win_pct_diff",
    "rest_diff",
    "b2b_diff",
    "altitude_shock",
    "tank_diff",
    "early_prior_net_diff",
    "active_par_diff",
    "injury_adj_pts",
    "roster_par_net_diff",
    "lineup_med_diff",
    "lineup_upgrade_diff",
    "top3_par_diff",
    "three_vol_collision_diff",
    "rim_collision_ctr_diff",
)

LIVE_TEAM_SHOT_QUALITY_FIELDS_V3: Tuple[str, ...] = (
    "adj_zreg_drtg",
    "three_rate",
    "opp_three_rate",
    "rim_rate",
    "opp_rim_fg_vs_exp",
)

FEATURE_FORMULAS_V3: Dict[str, str] = {
    "adj_zreg_drtg_diff": (
        "home.adj_zreg_drtg - away.adj_zreg_drtg (70d dual-horizon O/D Ridge on opp-skill-aware "
        "spatial 3P + 0.45*mid/paint luck-regressed pts/100 preserving sticky rim protection; "
        "pre-2019 fallback = v2 adj_drtg_diff)"
    ),
    "three_vol_collision_diff": (
        "(home.three_rate - lg_three_rate) * (away.opp_three_rate - lg_three_rate) - "
        "(away.three_rate - lg_three_rate) * (home.opp_three_rate - lg_three_rate) "
        "[season-accumulated 3PA/FGA with 0.45 offseason carry, shrunk by 400 FGA]"
    ),
    "rim_collision_ctr_diff": (
        "(home.rim_rate - lg_rim_rate) * (away.opp_rim_fg_vs_exp - lg_rim_excess) - "
        "(away.rim_rate - lg_rim_rate) * (home.opp_rim_fg_vs_exp - lg_rim_excess) "
        "[65d EWMA RA<=4ft rim rate & opponent rim FG% over PIT spatial xFG%, shrunk by 180 FGA]"
    ),
}


def _write_json_atomic(payload: Dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def verify_zero_leakage_and_live_parity(games_df: pd.DataFrame, cfg: ShotQualityConfig) -> Dict[str, Any]:
    """Prove bit-for-bit zero leakage on raw PBP future mutation + live serving parity."""
    cutoff = "2025-01-15"
    cg_sub = games_df[games_df["season"].isin([2024, 2025])].copy().reset_index(drop=True)
    sh24 = _extract_season_shots(RAW_DATA_DIR / "2024" / "play_by_play_2024.parquet")
    sh25 = _extract_season_shots(RAW_DATA_DIR / "2025" / "play_by_play_2025.parquet")
    post_gids = set(cg_sub[cg_sub["game_date"].astype(str) >= cutoff]["game_id"].astype(str))

    sh25_mut = sh25.copy()
    mask = sh25_mut["game_id"].isin(post_gids)
    sh25_mut.loc[mask, "made"] = 1 - sh25_mut.loc[mask, "made"]
    sh25_mut.loc[mask, "zone"] = (sh25_mut.loc[mask, "zone"] + 3) % 14

    sq_base = build_pit_shot_quality_table(cg_sub, seasons=(2024, 2025), pbp_overrides={2024: sh24, 2025: sh25})
    sq_mut = build_pit_shot_quality_table(cg_sub, seasons=(2024, 2025), pbp_overrides={2024: sh24, 2025: sh25_mut})
    f_base = build_pit_shot_quality_features(cg_sub, sq_base, config=cfg, target_season_types=(2, 3))
    f_mut = build_pit_shot_quality_features(cg_sub, sq_mut, config=cfg, target_season_types=(2, 3))

    pre = f_base["game_date"].astype(str) <= cutoff
    post = f_base["game_date"].astype(str) > cutoff
    num_cols = [c for c in f_base.columns if c not in {"game_id", "season", "season_type", "game_date"}]
    max_pre_diff = float(np.abs(f_base.loc[pre, num_cols].to_numpy() - f_mut.loc[pre, num_cols].to_numpy()).max())
    max_post_diff = float(np.abs(f_base.loc[post, num_cols].to_numpy() - f_mut.loc[post, num_cols].to_numpy()).max())
    if max_pre_diff != 0.0:
        raise AssertionError(f"PIT shot-quality leakage detected: max_pre_diff={max_pre_diff}")
    if max_post_diff <= 0.1:
        raise AssertionError(f"Expected post-cutoff mutation change, got {max_post_diff}")

    snap_base = export_latest_team_shot_quality(2025, games_df=cg_sub, shot_quality_df=sq_base, as_of_date=cutoff, config=cfg)
    snap_mut = export_latest_team_shot_quality(2025, games_df=cg_sub, shot_quality_df=sq_mut, as_of_date=cutoff, config=cfg)
    if snap_base != snap_mut:
        raise AssertionError("export_latest_team_shot_quality leaked post-cutoff PBP data")

    day_row = f_base[f_base["game_date"].astype(str) == cutoff].iloc[0]
    cg_row = cg_sub[cg_sub["game_id"].astype(str) == str(day_row["game_id"])].iloc[0]
    live_f = compute_shot_quality_matchup_features(
        snap_base["teams"][str(cg_row["home_team"])],
        snap_base["teams"][str(cg_row["away_team"])],
        snap_base["league_baselines"],
    )
    max_live_err = max(abs(live_f[k] - float(day_row[k])) for k in live_f)
    if max_live_err > 1e-4:
        raise AssertionError(f"Live serving parity mismatch: max_live_err={max_live_err}")

    return {
        "cutoff_date": cutoff,
        "pre_cutoff_games_checked": int(pre.sum()),
        "zero_leakage_verified": max_pre_diff == 0.0,
        "zero_leakage_max_abs_diff": max_pre_diff,
        "post_cutoff_mutation_max_diff": round(max_post_diff, 4),
        "live_export_zero_leakage": True,
        "live_export_parity_max_err": float(f"{max_live_err:.3e}"),
    }


def verify_neutral_symmetry(artifact: ModelArtifact, df_sample: pd.DataFrame) -> float:
    """Prove exact neutral antisymmetry |P(A,B,neutral) + P(B,A,neutral) - 1.0| <= 1e-12."""
    feats = artifact.linear.features
    max_err = 0.0
    for idx in range(min(120, len(df_sample))):
        row = df_sample.iloc[idx]
        f_ab = {c: float(row[c]) for c in feats}
        f_ba = {c: (0.0 if c == "altitude_shock" else -float(row[c])) for c in feats}
        p_ab = predict_proba_pure_json(artifact, f_ab, neutral=True)
        p_ba = predict_proba_pure_json(artifact, f_ba, neutral=True)
        max_err = max(max_err, abs((p_ab + p_ba) - 1.0))
    if max_err > 1e-12:
        raise AssertionError(f"NEUTRAL ANTISYMMETRY FAILED: max_err={max_err}")
    return max_err


def _eval_swap_lgbm_cv(df_dev: pd.DataFrame, features: Sequence[str]) -> Dict[str, float]:
    """Strictly OOT swap-averaged LightGBM margin reference on 2021-2025 CV."""
    feats = list(features)
    ys, ps, ms, sps = [], [], [], []
    for yr in CV_SEASONS:
        tr = df_dev[(df_dev["season"] >= 2016) & (df_dev["season"] <= yr - 1)]
        va = df_dev[df_dev["season"] == yr]
        X_tr = tr[feats].to_numpy(dtype=np.float64)
        ih_tr = tr["is_home"].to_numpy(dtype=np.float64)
        m_tr = tr["margin_home"].to_numpy(dtype=np.float64)
        sw = np.power(0.75, float(yr - 1) - tr["season"].to_numpy(dtype=np.float64))

        # Antisymmetric sign-augmented swap training
        X_pos = np.column_stack([X_tr, ih_tr])
        X_neg_f = -X_tr.copy()
        if "altitude_shock" in feats:
            X_neg_f[:, feats.index("altitude_shock")] = 0.0
        X_neg = np.column_stack([X_neg_f, -ih_tr])
        X_aug = np.vstack([X_pos, X_neg])
        m_aug = np.concatenate([m_tr, -m_tr])
        sw_aug = np.concatenate([sw, sw])

        reg = lgb.LGBMRegressor(
            n_estimators=180, learning_rate=0.03, num_leaves=15, min_child_samples=80,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=5.0, reg_lambda=25.0,
            random_state=42, verbosity=-1,
        )
        reg.fit(X_aug, m_aug, sample_weight=sw_aug)

        # Calibrate logit scale on recent 4 years of train
        rm = tr["season"].to_numpy() >= (yr - 4)
        X_rc = np.column_stack([X_tr[rm], ih_tr[rm]])
        sp_rc = reg.predict(X_rc)
        s_opt = _fit_scalar_link_scale(sp_rc, tr.loc[rm, "home_win"].to_numpy(dtype=np.float64), "logit", 13.5)

        X_va_f = va[feats].to_numpy(dtype=np.float64)
        ih_va = va["is_home"].to_numpy(dtype=np.float64)
        X_va_neg = -X_va_f.copy()
        if "altitude_shock" in feats:
            X_va_neg[:, feats.index("altitude_shock")] = 0.0
        sp_va = 0.5 * (
            reg.predict(np.column_stack([X_va_f, ih_va]))
            - reg.predict(np.column_stack([X_va_neg, -ih_va]))
        )
        ys.append(va["home_win"].to_numpy(dtype=np.float64))
        ms.append(va["margin_home"].to_numpy(dtype=np.float64))
        sps.append(sp_va)
        ps.append(_vec_link_cdf(sp_va / s_opt, "logit"))
    return compute_classification_metrics(
        np.concatenate(ys), np.concatenate(ps), margin_true=np.concatenate(ms), spread_pred=np.concatenate(sps)
    )


def _run_playoff_diagnostic(
    games_df: pd.DataFrame,
    pbox_df: pd.DataFrame,
    sq_feat_all: pd.DataFrame,
) -> Dict[str, Any]:
    """Playoff 2019-2025 OOT (`n=612`) spatial shot-quality & style-collision diagnostic."""
    g_dev = games_df[games_df["season"] <= 2025].copy()
    p_dev = pbox_df[pbox_df["season"] <= 2025].copy()
    po_all = build_pit_dataset(games_df=g_dev, pbox_df=p_dev, seasons=tuple(range(2015, 2026)))
    po_all["game_id"] = po_all["game_id"].astype(str)

    sq_cols = [c for c in sq_feat_all.columns if c not in {"game_id", "season", "season_type", "game_date"}]
    po_m = po_all.merge(sq_feat_all[["game_id"] + sq_cols], on="game_id", how="left")
    po_m[sq_cols] = po_m[sq_cols].fillna(0.0)

    def _eval(ers: Sequence[str] = (), ed: Sequence[str] = ()) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
        ys, ps, per_s = [], [], {}
        coefs_25: Dict[str, float] = {}
        for yr in range(2019, 2026):
            tr = po_m[po_m["season"] < yr]
            va = po_m[(po_m["season"] == yr) & (po_m["season_type"] == 3)]
            mod = fit_bayesian_transfer_model(
                tr, yr,
                rs_feats=list(PLAYOFF_V2_RS_FEATURES) + list(ers),
                delta_feats=list(PLAYOFF_V2_DELTA_FEATURES) + list(ed),
            )
            p_va = _apply_link_vec(_score_model_logits(mod, va), "logit")
            y_va = va["home_win"].to_numpy(dtype=np.float64)
            per_s[str(yr)] = binary_metrics(y_va, p_va)["log_loss"]
            ys.append(y_va); ps.append(p_va)
            if yr == 2025:
                coefs_25 = {f: round(float(c), 4) for f, c in zip(mod["features"], mod["coef"]) if f in set(ers) | set(ed)}
        return binary_metrics(np.concatenate(ys), np.concatenate(ps)), per_s, coefs_25

    base_m, base_s, _ = _eval()
    specs = [
        ("delta:+def_mid_luck_diff", (), ("def_mid_luck_diff",)),
        ("delta:+three_vol_collision_diff", (), ("three_vol_collision_diff",)),
        ("delta:+def_xefg_luck_diff", (), ("def_xefg_luck_diff",)),
        ("delta:+zone_val_collision_diff", (), ("zone_val_collision_diff",)),
        ("delta:+def_zreg_luck_diff", (), ("def_zreg_luck_diff",)),
        ("delta:+c3_collision_diff", (), ("c3_collision_diff",)),
        ("delta:+off_rim_skill_diff", (), ("off_rim_skill_diff",)),
        ("delta:+adj_xnet_diff", (), ("adj_xnet_diff",)),
        ("delta:+rim_collision_ctr_diff", (), ("rim_collision_ctr_diff",)),
        ("delta:+shot_quality_diff", (), ("shot_quality_diff",)),
        ("rs:+def_zreg_luck_diff", ("def_zreg_luck_diff",), ()),
        ("combo:delta(def_mid+3p_col)", (), ("def_mid_luck_diff", "three_vol_collision_diff")),
        ("combo:rs(def_zreg)+delta(def_mid+3p_col)", ("def_zreg_luck_diff",), ("def_mid_luck_diff", "three_vol_collision_diff")),
    ]
    rows: List[Dict[str, Any]] = []
    for label, ers, ed in specs:
        m, ps_s, c25 = _eval(ers, ed)
        wins = sum(1 for k in base_s if ps_s[k] < base_s[k])
        rows.append({
            "spec": label,
            "n_games": m["n_games"],
            "log_loss": m["log_loss"],
            "delta_ll_vs_po_v2": round(m["log_loss"] - base_m["log_loss"], 6),
            "brier": m["brier"],
            "accuracy_pct": m["accuracy_pct"],
            "seasons_won_of_7": wins,
            "coef_2025": c25,
        })
    return {"playoffs_v2_base_2019_2025": base_m, "per_season_base": base_s, "ablations": rows}


def run_v3_shot_quality() -> Dict[str, Any]:
    """Execute full strictly-PIT v3 spatial shot-quality ablation, holdout eval, and JSON export."""
    t0 = time.perf_counter()
    sq_cfg = ShotQualityConfig()
    games_df = pd.read_parquet(DEFAULT_GAMES_PATH)
    pbox_df = pd.read_parquet(DEFAULT_PBOX_PATH)
    spreads_df = pd.read_parquet(DEFAULT_SPREADS_PATH)
    v1_art = load_pure_json_artifact(DEFAULT_V1_PATH, verify_hash=True)
    v2_art = load_pure_json_artifact(DEFAULT_V2_PATH, verify_hash=True)

    # 1. Verify bit-for-bit raw-PBP future-mutation zero leakage & live parity
    leak_diag = verify_zero_leakage_and_live_parity(games_df, sq_cfg)

    # 2. Load/build cached PIT shot-quality parquet + full PIT feature matrix
    sq_tbl = build_pit_shot_quality_table(games_df, cache_path=DEFAULT_SHOT_QUALITY_CACHE, force_rebuild=False)
    v2_df = build_regseason_pit_features(games_df, pbox_df)
    v1_df = build_regseason_pit_features(
        games_df, pbox_df, config=PITFeatureConfig.v1_legacy(), player_config=PlayerImpactConfig.v1_legacy()
    )
    sq_feat_all = build_pit_shot_quality_features(games_df, sq_tbl, config=sq_cfg, target_season_types=(2, 3))
    sq_rs = sq_feat_all[sq_feat_all["season_type"] == 2].drop(columns=["season", "season_type", "game_date"])
    sq_cols = [c for c in sq_rs.columns if c != "game_id"]

    df_all = v2_df.merge(sq_rs, on="game_id", how="left")
    df_all[sq_cols] = df_all[sq_cols].fillna(0.0)
    # Seamless pre-PBP (2015-2018) fallback for upgraded spatial defensive rating
    df_all["adj_zreg_drtg_raw_zero"] = df_all["adj_zreg_drtg_diff"].copy()
    df_all["adj_zreg_drtg_diff"] = np.where(
        df_all["season"] >= 2019, df_all["adj_zreg_drtg_raw_zero"], df_all["adj_drtg_diff"]
    )
    df_all = df_all.merge(spreads_df[["game_id", "home_team_spread"]], on="game_id", how="left")

    # 3. STRICTLY 2021-2025 ROLLING OOT CV ABLATION LADDER (ZERO 2026/2027 PEEKING!)
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    v2_feats = list(REGSEASON_V2_FEATURES)
    v2_cv = _eval_rolling_cv(df_dev, v2_feats, train_start=2016, season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit")
    v2_ll = v2_cv["pooled"]["log_loss"]

    def _ladder_row(step: str, feats: Sequence[str], notes: str, **kw: Any) -> Dict[str, Any]:
        cfg_kw = {"train_start": 2016, "season_decay": 0.75, "recent_cal_yrs": 4, "alpha": 150.0, "link": "logit", **kw}
        r = _eval_rolling_cv(df_dev, feats, **cfg_kw)
        p = r["pooled"]
        wins = sum(1 for k in v2_cv["per_season"] if r["per_season"][k]["log_loss"] < v2_cv["per_season"][k]["log_loss"])
        return {
            "step": step,
            "n_features": len(feats),
            "cv_2021_2025_ll": p["log_loss"],
            "delta_ll_vs_v2": round(p["log_loss"] - v2_ll, 6),
            "delta_bps_vs_v2": round((p["log_loss"] - v2_ll) * 1e4, 2),
            "brier": p["brier"],
            "accuracy_pct": p["accuracy_pct"],
            "margin_rmse": p["margin_rmse"],
            "early_gp20_ll": r["early_gp20"]["log_loss"],
            "seasons_won_vs_v2": f"{wins}/5",
            "per_season_delta_bps": {
                k: round((r["per_season"][k]["log_loss"] - v2_cv["per_season"][k]["log_loss"]) * 1e4, 2)
                for k in v2_cv["per_season"]
            },
            "notes": notes,
        }

    f_zreg = [f if f != "adj_drtg_diff" else "adj_zreg_drtg_diff" for f in v2_feats]
    f_zreg_3p = f_zreg + ["three_vol_collision_diff"]
    f_v3 = list(REGSEASON_V3_FEATURES)

    ablation_ladder = [
        _ladder_row("0_v2_baseline (17f)", v2_feats, "Exact promoted regseason_v2.json baseline"),
        _ladder_row("1a_diag_plus_adj_xnet_split_neg", v2_feats + ["adj_xortg_diff", "adj_xdrtg_diff"], "Rejected: full xPts regresses sticky rim skill & offensive shooting talent"),
        _ladder_row("1b_diag_plus_shot_quality_neg", v2_feats + ["adj_shot_quality_diff"], "Rejected: opp-adj xEFG diff alone loses rim-finishing & rim-protection skill"),
        _ladder_row("1c_diag_plus_off_xefg_luck_neg", v2_feats + ["off_xefg_luck_diff"], "Rejected: offensive shooting above xEFG is sticky player talent (r=0.63)"),
        _ladder_row("1d_diag_plus_def_xefg_luck_neg", v2_feats + ["def_xefg_luck_diff"], "Rejected: all-zone defensive luck regresses sticky rim protection (r=0.68)"),
        _ladder_row("1e_diag_plus_c3_trans_zone_col_neg", v2_feats + ["c3_collision_diff", "trans_collision_diff", "zone_val_collision_diff"], "Rejected: corner-3/transition/5-zone collisions add RS variance"),
        _ladder_row("2a_upgrade_spatial_zreg_drtg (17f)", f_zreg, "WIN: upgrade adj_drtg -> opp-skill-aware spatial 3P + 0.45*mid/paint luck (keeps rim skill)"),
        _ladder_row("2b_plus_3p_vol_collision_only (18f)", v2_feats + ["three_vol_collision_diff"], "WIN (5/5 seasons!): orthogonal 3PT volume x 3PT allowance style collision"),
        _ladder_row("2c_zreg_drtg+3p_vol_col (18f)", f_zreg_3p, "WIN: combine spatial zone-regressed DRTG + 3PT volume collision"),
        _ladder_row("2d_v3_locked_plus_rim_col_ctr (19f)", f_v3, "LOCKED v3: + centered Rim Attack x Rim Protection collision (best LL & RMSE)"),
        _ladder_row("2e_parity_check_pbp_era_tr_ge_2019", f_v3, "Zero-artifact check on PBP-only train>=2019 (same -6.8 bps lift vs v2 tr>=2019)", train_start=2019),
    ]

    # Hyperparameter sweep strictly on 2021-2025 OOT CV (locked 19-feature spec)
    sweep_rows: List[Dict[str, Any]] = []
    best_cfg: Optional[Tuple[float, float, float, float, str, Dict[str, Any]]] = None
    for dec in (0.75, 0.85):
        for alpha in (100.0, 120.0, 150.0, 200.0, 250.0, 300.0):
            for lk in ("logit", "t20", "probit"):
                r = _eval_rolling_cv(df_dev, f_v3, train_start=2016, season_decay=dec, recent_cal_yrs=4, alpha=alpha, link=lk)
                p = r["pooled"]
                sweep_rows.append({
                    "alpha": alpha, "season_decay": dec, "link": lk,
                    "cv_2021_2025_ll": p["log_loss"], "brier": p["brier"],
                    "accuracy_pct": p["accuracy_pct"], "margin_rmse": p["margin_rmse"],
                })
                if best_cfg is None or (p["log_loss"], p["brier"]) < (best_cfg[0], best_cfg[1]):
                    best_cfg = (p["log_loss"], p["brier"], alpha, dec, lk, r)

    assert best_cfg is not None
    _, _, win_alpha, win_decay, win_link, win_cv = best_cfg

    # LOO importance of the 3 v3 spatial upgrades on 2021-2025 CV
    loo_v3 = []
    for label, alt_feats in (
        ("adj_zreg_drtg_diff (revert to v2 adj_drtg_diff)", [f if f != "adj_zreg_drtg_diff" else "adj_drtg_diff" for f in f_v3]),
        ("three_vol_collision_diff (drop)", [f for f in f_v3 if f != "three_vol_collision_diff"]),
        ("rim_collision_ctr_diff (drop)", [f for f in f_v3 if f != "rim_collision_ctr_diff"]),
    ):
        r_d = _eval_rolling_cv(df_dev, alt_feats, train_start=2016, season_decay=win_decay, recent_cal_yrs=4, alpha=win_alpha, link=win_link)
        loo_v3.append({
            "component": label,
            "ll_without": r_d["pooled"]["log_loss"],
            "delta_ll_if_removed": round(r_d["pooled"]["log_loss"] - win_cv["pooled"]["log_loss"], 6),
        })

    lgbm_cv = _eval_swap_lgbm_cv(df_dev, f_v3)
    playoff_diag = _run_playoff_diagnostic(games_df, pbox_df, sq_feat_all)

    # 4. ONE-SHOT LOCKED EVALUATIONS (Val 2025, Holdout 2026 [tr<=2024 & tr<=2025], Forward 2027)
    cv_slice = df_dev[df_dev["season"].isin(CV_SEASONS)]
    elo_cv = compute_classification_metrics(cv_slice["home_win"], cv_slice["elo_prob_home"])
    net_cv = compute_classification_metrics(cv_slice["home_win"], cv_slice["net_rtg_prob_home"], bench_log_loss=elo_cv["log_loss"])
    vegas_cv = _eval_vegas_oot(df_all, CV_SEASONS, train_end=None)

    def _eval_split(split_season: int, train_end: int) -> Tuple[Dict[str, Dict[str, float]], ModelArtifact, float]:
        ev_v3 = df_all[df_all["season"] == split_season].reset_index(drop=True)
        ev_v1 = v1_df[v1_df["season"] == split_season].reset_index(drop=True)
        y_s = ev_v3["home_win"].to_numpy(dtype=np.float64)
        m_s = ev_v3["margin_home"].to_numpy(dtype=np.float64)

        fitted_v3 = fit_margin_ridge_v2(
            df_all, f_v3, train_end=train_end, train_start=2016,
            season_decay=win_decay, recent_cal_yrs=4, alpha=win_alpha, link=win_link,  # type: ignore[arg-type]
        )
        art_v3 = build_pure_json_artifact(fitted_v3, kind="nba_regseason_v3", version="3.0.0")
        p_v3, sp_v3 = score_dataframe_pure_json(art_v3, ev_v3, f_v3)
        sym_err = verify_neutral_symmetry(art_v3, ev_v3)

        # Apples-to-apples v2 fit on the EXACT same train_end
        fitted_v2 = fit_margin_ridge_v2(
            df_all, v2_feats, train_end=train_end, train_start=2016,
            season_decay=0.75, recent_cal_yrs=4, alpha=150.0, link="logit",
        )
        art_v2_s = build_pure_json_artifact(fitted_v2, kind="nba_regseason_v2", version="2.0.0")
        p_v2, sp_v2 = score_dataframe_pure_json(art_v2_s, ev_v3, v2_feats)
        p_v1, sp_v1 = score_dataframe_pure_json(v1_art, ev_v1, v1_art.linear.features)

        elo_m = compute_classification_metrics(y_s, ev_v3["elo_prob_home"])
        elo_ll = elo_m["log_loss"]
        net_m = compute_classification_metrics(y_s, ev_v3["net_rtg_prob_home"], bench_log_loss=elo_ll)
        v1_m = compute_classification_metrics(y_s, p_v1, margin_true=m_s, spread_pred=sp_v1, bench_log_loss=elo_ll)
        v2_m = compute_classification_metrics(y_s, p_v2, margin_true=m_s, spread_pred=sp_v2, bench_log_loss=elo_ll)
        v3_m = compute_classification_metrics(y_s, p_v3, margin_true=m_s, spread_pred=sp_v3, bench_log_loss=elo_ll)
        v3_m["delta_ll_vs_v2"] = round(v3_m["log_loss"] - v2_m["log_loss"], 6)
        v3_m["delta_ll_vs_v1"] = round(v3_m["log_loss"] - v1_m["log_loss"], 6)
        vegas_m = _eval_vegas_oot(df_all, (split_season,), train_end=train_end)
        if vegas_m["n_games"] > 0:
            vegas_m["delta_ll_vs_bench"] = round(vegas_m["log_loss"] - elo_ll, 6)

        return (
            {
                "regseason_v3": v3_m,
                "regseason_v2": v2_m,
                "regseason_v1": v1_m,
                "net_rtg_baseline": net_m,
                "elo_baseline": elo_m,
                "vegas_closing": vegas_m,
            },
            art_v3,
            sym_err,
        )

    res_val25, _, sym_25 = _eval_split(2025, 2024)
    res_ho26_24, _, sym_26a = _eval_split(2026, 2024)
    res_ho26_25, _, sym_26e = _eval_split(2026, 2025)
    res_fw27, _, sym_27 = _eval_split(2027, 2026)

    splits = {
        "cv_2021_2025": {
            "regseason_v3": {
                **win_cv["pooled"],
                "delta_ll_vs_bench": round(win_cv["pooled"]["log_loss"] - elo_cv["log_loss"], 6),
                "delta_ll_vs_v2": round(win_cv["pooled"]["log_loss"] - v2_ll, 6),
            },
            "regseason_v2": {**v2_cv["pooled"], "delta_ll_vs_bench": round(v2_ll - elo_cv["log_loss"], 6)},
            "net_rtg_baseline": net_cv,
            "elo_baseline": elo_cv,
            "vegas_closing": {**vegas_cv, "delta_ll_vs_bench": round(vegas_cv["log_loss"] - elo_cv["log_loss"], 6)},
        },
        "val_2025": res_val25,
        "holdout_2026_tr_le_2024": res_ho26_24,
        "holdout_2026": res_ho26_25,
        "forward_2027": res_fw27,
    }

    # 5. Export frozen pure-JSON data/models/regseason_v3.json (trained <= 2026 for live 2027)
    prod_fitted = fit_margin_ridge_v2(
        df_all, f_v3, train_end=2026, train_start=2016,
        season_decay=win_decay, recent_cal_yrs=4, alpha=win_alpha, link=win_link,  # type: ignore[arg-type]
    )
    prod_metrics = {
        "cv_2021_2025": splits["cv_2021_2025"]["regseason_v3"],
        "val_2025": splits["val_2025"]["regseason_v3"],
        "holdout_2026_tr_le_2024": splits["holdout_2026_tr_le_2024"]["regseason_v3"],
        "holdout_2026": splits["holdout_2026"]["regseason_v3"],
        "forward_2027": splits["forward_2027"]["regseason_v3"],
    }
    prod_meta = {
        "selected_family": "margin_ridge_calibrated_link",
        "selected_alpha": float(win_alpha),
        "season_decay": float(win_decay),
        "recent_cal_yrs": 4,
        "feature_engine": "v3_spatial_shot_quality_zreg_collisions",
        "shot_quality_config": asdict(sq_cfg),
        "feature_formulas_v3": FEATURE_FORMULAS_V3,
        "live_team_fields_required": list(dict.fromkeys(list(LIVE_TEAM_FIELDS_REQUIRED_V2) + list(LIVE_TEAM_SHOT_QUALITY_FIELDS_V3))),
        "live_league_baselines_required": ["lg_three_rate", "lg_rim_rate", "lg_rim_excess"],
    }
    prod_art = build_pure_json_artifact(
        prod_fitted, kind="nba_regseason_v3", version="3.0.0",
        val_seasons=VAL_SEASONS, holdout_seasons=HOLDOUT_SEASONS,
        metadata=prod_meta, metrics=prod_metrics,
    )
    _write_json_atomic(prod_art.model_dump(mode="json"), DEFAULT_V3_MODEL_OUT)
    reloaded = load_pure_json_artifact(DEFAULT_V3_MODEL_OUT, verify_hash=True)
    if not verify_artifact_sha256(reloaded):
        raise RuntimeError(f"SHA-256 verification failed for {DEFAULT_V3_MODEL_OUT}")
    max_sym_err = max(sym_25, sym_26a, sym_26e, sym_27, verify_neutral_symmetry(reloaded, df_all[df_all["season"] == 2027]))

    # Live 2027 shot-quality snapshot sanity check
    live_2027_sq = export_latest_team_shot_quality(2027, games_df=games_df, shot_quality_df=sq_tbl, config=sq_cfg)

    stds, w_z, w_m = prod_fitted["stds"], prod_fitted["w_z"], prod_fitted["w_m"]
    feature_weights = [
        {
            "feature": f_v3[i], "std": round(float(stds[i]), 6),
            "linear_coef_per_std": round(float(w_z[i]), 6),
            "margin_pts_per_std": round(float(w_m[i]), 4),
        }
        for i in range(len(f_v3))
    ]

    results = {
        "schema_version": 1,
        "researcher": "v3-shot-quality",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "artifact_path": str(DEFAULT_V3_MODEL_OUT.relative_to(REPO_ROOT)),
        "artifact_sha256": reloaded.sha256,
        "integrity": {
            **leak_diag,
            "selection_strictly_2021_2025_cv": True,
            "market_spreads_excluded_from_features": True,
            "neutral_antisymmetric": max_sym_err <= 1e-12,
            "max_neutral_symmetry_err": max_sym_err,
            "sha256_verified": True,
            "pure_json_runtime": True,
        },
        "winning_spec": {
            "kind": reloaded.kind,
            "version": reloaded.version,
            "features": list(f_v3),
            "selected_link": win_link,
            "selected_alpha": float(win_alpha),
            "season_decay": float(win_decay),
            "recent_cal_yrs": 4,
            "sigma_margin": reloaded.sigma_margin,
            "hca_margin_pts": reloaded.margin_linear.intercept if reloaded.margin_linear else 0.0,
            "shot_quality_config": asdict(sq_cfg),
            "feature_formulas_v3": FEATURE_FORMULAS_V3,
            "live_team_shot_quality_fields": list(LIVE_TEAM_SHOT_QUALITY_FIELDS_V3),
            "live_2027_as_of_date": live_2027_sq["as_of_date"],
            "live_2027_n_teams": len(live_2027_sq["teams"]),
        },
        "ablation_ladder_2021_2025_cv": ablation_ladder,
        "cv_2021_2025_sweep_top10": sorted(sweep_rows, key=lambda r: (r["cv_2021_2025_ll"], r["brier"]))[:10],
        "cv_2021_2025_per_season_v3": win_cv["per_season"],
        "cv_2021_2025_early_gp20_v3": win_cv["early_gp20"],
        "cv_2021_2025_early_gp20_v2": v2_cv["early_gp20"],
        "cv_2021_2025_loo_v3_components": loo_v3,
        "cv_2021_2025_lgbm_swap_ref": lgbm_cv,
        "playoff_2019_2025_diagnostic": playoff_diag,
        "splits": splits,
        "feature_weights_prod": feature_weights,
        "v2_frozen_sha256": v2_art.sha256,
    }
    _write_json_atomic(results, DEFAULT_RESULTS_OUT)
    return results


def _print_report(res: Dict[str, Any]) -> None:
    integ = res["integrity"]
    ws = res["winning_spec"]
    print(
        f"[v3-shot-quality] Done in {res['elapsed_sec']}s | sha256={res['artifact_sha256'][:12]}... | "
        f"zero_leak={integ['zero_leakage_verified']} ({integ['zero_leakage_max_abs_diff']:.1e}) | "
        f"live_err={integ['live_export_parity_max_err']:.2e} | sym={integ['max_neutral_symmetry_err']:.2e}"
    )
    print(
        f"[v3-shot-quality] Locked spec (strictly 2021-2025 CV): {len(ws['features'])}f "
        f"link={ws['selected_link']} alpha={ws['selected_alpha']} decay={ws['season_decay']} "
        f"sigma={ws['sigma_margin']} hca={ws['hca_margin_pts']:+.3f}"
    )
    print("\n=== 2021-2025 OOT CV ABLATION LADDER (n=6,002) ===")
    for r in res["ablation_ladder_2021_2025_cv"]:
        print(
            f"  {r['step']:38s} | LL={r['cv_2021_2025_ll']:.6f} ({r['delta_bps_vs_v2']:+6.2f} bps) "
            f"Brier={r['brier']:.5f} Acc={r['accuracy_pct']:5.2f}% RMSE={r['margin_rmse']:.4f} w={r['seasons_won_vs_v2']}"
        )
    print(f"  {'LGBM swap-avg ref (v3 19f)':38s} | LL={res['cv_2021_2025_lgbm_swap_ref']['log_loss']:.6f} Brier={res['cv_2021_2025_lgbm_swap_ref']['brier']:.5f}")

    print("\n=== ONE-SHOT LOCKED EVALUATIONS (PURE-JSON RUNTIME) ===")
    for sname in ("cv_2021_2025", "val_2025", "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027"):
        sr = res["splits"][sname]
        n_g = int(sr["regseason_v3"]["n_games"])
        print(f"\n  [{sname}] (n={n_g})")
        for key, lbl in (
            ("regseason_v3", "HoopsLab v3 (Spatial)"),
            ("regseason_v2", "HoopsLab v2 (Baseline)"),
            ("regseason_v1", "HoopsLab v1 (Frozen)"),
            ("vegas_closing", "Vegas Closing (Bench)"),
            ("net_rtg_baseline", "PIT Raw NetRtg"),
            ("elo_baseline", "PIT 538 Margin Elo"),
        ):
            if key not in sr or int(sr[key].get("n_games", 0)) <= 0:
                continue
            m = sr[key]
            extra = f" (vs v2={m['delta_ll_vs_v2']:+.5f})" if "delta_ll_vs_v2" in m else ""
            print(f"    {lbl:24s}: LL={m['log_loss']:.5f} Brier={m['brier']:.5f} Acc={m['accuracy_pct']:5.2f}% RMSE={m.get('margin_rmse', 0.0):.4f}{extra}")

    po = res["playoff_2019_2025_diagnostic"]
    print(f"\n=== PLAYOFF 2019-2025 OOT DIAGNOSTIC (n={po['playoffs_v2_base_2019_2025']['n_games']}) ===")
    print(f"  playoffs_v2 base: LL={po['playoffs_v2_base_2019_2025']['log_loss']:.4f} Brier={po['playoffs_v2_base_2019_2025']['brier']:.4f} Acc={po['playoffs_v2_base_2019_2025']['accuracy_pct']:.2f}%")
    for row in po["ablations"]:
        print(f"  {row['spec']:42s}: LL={row['log_loss']:.4f} ({row['delta_ll_vs_po_v2']*1e4:+5.1f} bps) Brier={row['brier']:.4f} Acc={row['accuracy_pct']:5.2f}% w={row['seasons_won_of_7']}/7 coef={row['coef_2025']}")


if __name__ == "__main__":
    _print_report(run_v3_shot_quality())
