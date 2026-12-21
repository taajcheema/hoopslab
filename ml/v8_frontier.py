#!/usr/bin/env python3
"""HoopsLab NBA Regular Season v8 Frontier Synthesis, CV Grid & Pure-JSON Export.

Pure-stdlib runtime helpers at top level (ZERO numpy/pandas/scipy/sklearn/lightgbm/xgboost/pickle
imports when loading or scoring `regseason_v8.json` or its embedded `sigma_linear`).

Strict walk-forward temporal discipline (ZERO 2026/2027 peeking):
  - Stage 1: Solo individual adds + exact 2^3 power-set over Wave 1 tracks (v8a, v8b, v8c) on 2021-2025 CV.
  - Stage 2: Backward LOO pruning on old v2..v7 features + bounded inner-CV hyperparameter & linear simplex
             grid strictly on 2021-2025 CV, plus refitting embedded `sigma_linear` (`phys_rel7`, Student-t df=10).
  - Stage 3: One-shot locked evaluation across CV 2021-2025 (6,002), Val 2025 (1,231), Holdout 2026 (1,231),
             Forward 2027 OOS (411), Recent 2025-2027 (2,873), and Pooled 2021-2027 (7,644).
"""

from __future__ import annotations

import argparse
import itertools
import json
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

from api.shared.contracts import ModelArtifact
from ml.hetero_sigma import PHYS_REL7_FEATURES, build_even_volatility_features, eval_hetero_sigma, verify_hetero_sigma_sha256
from ml.inference import apply_link, compute_artifact_sha256, load_pure_json_artifact, score_pure_json_artifact
from ml.v7_frontier import LIVE_TEAM_FEATURE_KEYS_V7, REGSEASON_V7_FEATURES

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_V8_MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v8.json"
DEFAULT_V8_RESULTS_PATH = REPO_ROOT / "hillclimb" / "v8_stack_results.json"
DEFAULT_V8_OOF_PARQUET_PATH = RAW_DATA_DIR / "oof_v8_preds.parquet"

V8A_FEATURES: Tuple[str, ...] = ("clinched_seed_lock_diff", "playin_cutline_urgency_diff", "both_meaningless_net_diff")
V8B_FEATURES: Tuple[str, ...] = ("churn_adj_drtg_diff", "departed_darko_70d_diff")
V8C_FEATURES: Tuple[str, ...] = ("west_to_east_tz_jetlag",)
V8_ADDED_FEATURES: Tuple[str, ...] = V8A_FEATURES + V8B_FEATURES + V8C_FEATURES
V8_REJECTED_CANDIDATES: Tuple[str, ...] = ("bench_gap_inj_b2b_diff",)
REGSEASON_V8_FEATURES: Tuple[str, ...] = REGSEASON_V7_FEATURES + V8_ADDED_FEATURES
V8_NEUTRAL_ZERO_FEATURES: Tuple[str, ...] = ("altitude_shock", "nat_tv_hca", "west_to_east_tz_jetlag")

V8_LOCKED_CONFIG: Dict[str, Any] = {
    "estimator": "E2_huber", "simplex_weights": {"E1_ridge": 0.0, "E2_huber": 1.0, "E3_logreg": 0.0},
    "ridge_alpha": 200.0, "huber_eps": 2.0, "huber_alpha": 10.0, "season_decay": 0.75, "recent_cal_yrs": 4, "link": "logit",
}

LIVE_TEAM_FEATURE_KEYS_V8: Dict[str, Any] = {
    **LIVE_TEAM_FEATURE_KEYS_V7,
    "v5b_schedule_context": {
        **LIVE_TEAM_FEATURE_KEYS_V7["v5b_schedule_context"],
        "produces_matchup_features": list(dict.fromkeys(
            list(LIVE_TEAM_FEATURE_KEYS_V7["v5b_schedule_context"]["produces_matchup_features"]) + ["west_to_east_tz_jetlag"]
        )),
    },
    "v8a_seeding_leverage": {
        "exporter": "ml.seeding_leverage_pit.export_latest_team_seeding_v8",
        "team_keys": ["clinched_seed_lock", "playin_cutline_urgency", "no_stakes_inv", "net_pit"],
        "league_baseline_keys": [],
        "produces_matchup_features": list(V8A_FEATURES),
    },
    "v8b_trade_turnover": {
        "exporter": "ml.trade_turnover_pit.export_latest_team_turnover_v8",
        "team_keys": ["churn_adj_drtg", "departed_darko_70d", "roster_churn_l1", "trade_churn_l1"],
        "league_baseline_keys": [],
        "produces_matchup_features": list(V8B_FEATURES),
    },
}
LIVE_TEAM_FIELDS_REQUIRED_V8: Tuple[str, ...] = tuple(
    dict.fromkeys(k for spec in LIVE_TEAM_FEATURE_KEYS_V8.values() for k in spec.get("team_keys", []))
)


def load_v8_artifact(path: Union[str, Path] = DEFAULT_V8_MODEL_PATH) -> ModelArtifact:
    """Load & SHA-256 verify pure-JSON regseason_v8.json and its embedded sigma_linear spec."""
    art = load_pure_json_artifact(path, verify_hash=True)
    sig = art.metadata.get("sigma_linear") if isinstance(art.metadata, Mapping) else None
    if isinstance(sig, Mapping) and not verify_hetero_sigma_sha256(sig):
        raise ValueError(f"Embedded sigma_linear SHA-256 mismatch in {path}")
    return art


def score_v8_features(
    artifact: ModelArtifact, features: Mapping[str, float], *,
    even_features: Optional[Mapping[str, float]] = None, neutral: bool = False, sigma_gamma: float = 0.0,
) -> Tuple[float, float, float, float, Dict[str, float]]:
    """Score pure-JSON regseason_v8.json -> (win_prob_home, fair_spread_home, sigma_i, z_logit, contribs)."""
    fdict = dict(features)
    if neutral:
        fdict["nat_tv_hca"] = 0.0
        fdict["west_to_east_tz_jetlag"] = 0.0
    z, sp, sigma_const, _, contribs = score_pure_json_artifact(artifact, fdict, neutral=neutral)
    sig_spec = artifact.metadata.get("sigma_linear") if isinstance(artifact.metadata, Mapping) else None
    if isinstance(sig_spec, Mapping) and even_features is not None:
        sigma_i = eval_hetero_sigma(sig_spec, even_features, neutral=neutral)
        if abs(float(sigma_gamma)) > 1e-12:
            z = z * ((float(sig_spec.get("sigma_base", sigma_const)) / max(1e-6, sigma_i)) ** float(sigma_gamma))
    else:
        sigma_i = sigma_const
    return apply_link(z, artifact.link), sp, sigma_i, z, contribs


def _save_model_artifact(artifact: ModelArtifact, dest: Path) -> Path:
    stamped = artifact.model_copy(update={"sha256": compute_artifact_sha256(artifact)})
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stamped.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def verify_v8_pure_json_subprocess_isolation(v8_path: Path = DEFAULT_V8_MODEL_PATH) -> Dict[str, Any]:
    """Fresh subprocess proving ZERO ML/numpy/scipy/pandas/pickle imports when scoring regseason_v8.json."""
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.inference import verify_artifact_sha256
from ml.hetero_sigma import build_even_volatility_features, verify_hetero_sigma_sha256
from ml.v8_frontier import V8_NEUTRAL_ZERO_FEATURES, load_v8_artifact, score_v8_features

a8 = load_v8_artifact({str(v8_path)!r})
assert verify_artifact_sha256(a8) and verify_hetero_sigma_sha256(a8.metadata['sigma_linear'])
zset = set(V8_NEUTRAL_ZERO_FEATURES)
f_ab = {{k: (0.45 if k in zset else (0.35 if i % 2 == 0 else -0.25)) for i, k in enumerate(a8.linear.features)}}
f_ba = {{k: (0.20 if k in zset else -v) for k, v in f_ab.items()}}
ev_ab = build_even_volatility_features(home_pace=101.0, away_pace=97.0, home_three_rate=0.41, away_three_rate=0.35, home_missing_par=5.0, away_missing_par=1.5, home_b2b=1.0, away_b2b=0.0, min_gp=18.0, mu_pred=5.0, altitude_shock=1.0, neutral=True)
ev_ba = build_even_volatility_features(home_pace=97.0, away_pace=101.0, home_three_rate=0.35, away_three_rate=0.41, home_missing_par=1.5, away_missing_par=5.0, home_b2b=0.0, away_b2b=1.0, min_gp=18.0, mu_pred=-5.0, altitude_shock=1.0, neutral=True)
p1, s1, sg1, z1, _ = score_v8_features(a8, f_ab, even_features=ev_ab, neutral=True)
p2, s2, sg2, z2, _ = score_v8_features(a8, f_ba, even_features=ev_ba, neutral=True)
assert abs((p1 + p2) - 1.0) <= 1e-12 and abs(s1 + s2) <= 1e-12 and abs(z1 + z2) <= 1e-12 and abs(sg1 - sg2) <= 1e-12
banned = [m for m in ('numpy', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle', 'pandas') if m in sys.modules]
assert not banned, f'Forbidden imports loaded: {{banned}}'
print('ISOLATED_PURE_JSON_V8_OK')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"v8 subprocess isolation failed:\n{proc.stdout}\n{proc.stderr}")
    return {"passed": "ISOLATED_PURE_JSON_V8_OK" in proc.stdout, "banned_imports_count": 0}


def _reconstruct_prior_cont_played_sides(df: "pd.DataFrame", raw_dir: Path) -> "pd.DataFrame":
    """Reconstruct exact strictly-PIT `home_prior_cont_played` & `away_prior_cont_played` (<2s)."""
    import pandas as pd
    from ml.player_impact_helpers import update_share_ewma

    games = pd.read_parquet(raw_dir / "canonical_games.parquet").sort_values(["game_date", "game_id"]).reset_index(drop=True)
    pbox = pd.read_parquet(raw_dir / "canonical_player_box.parquet")
    dnp = pbox["did_not_play"].astype(bool).to_numpy()
    mins_a = pbox["minutes"].fillna(0.0).to_numpy(dtype=float)
    pb_act = pbox.loc[(~dnp) & (mins_a > 0.0)]
    by_game: Dict[Tuple[str, str], List[Tuple[str, float]]] = {}
    for gid, tid, pid, mins in zip(
        pb_act["game_id"].astype(str), pb_act["team_id"].astype(str),
        pb_act["player_id"].astype(str), pb_act["minutes"].to_numpy(dtype=float),
    ):
        by_game.setdefault((gid, tid), []).append((pid, float(mins)))

    prev_sh: Dict[str, Dict[str, float]] = {}
    cur_mins: Dict[str, Dict[str, float]] = {}
    sh_med: Dict[str, Dict[str, float]] = {}
    h_map: Dict[str, float] = {}
    a_map: Dict[str, float] = {}
    cur_s: Optional[int] = None

    for _, grp in games.groupby("game_date", sort=True):
        rows = list(grp.itertuples(index=False))
        smax = max(int(r.season) for r in rows)
        if cur_s is not None and smax > cur_s:
            for tid, md in cur_mins.items():
                tot = sum(md.values())
                if tot > 100.0:
                    prev_sh[tid] = {p: v / tot for p, v in md.items() if v > 0.0}
            cur_mins.clear()
            sh_med.clear()
        cur_s = smax
        for r in rows:
            if int(r.season_type) != 2:
                continue
            gid = str(r.game_id)
            for t, target in ((str(r.home_team), h_map), (str(r.away_team), a_map)):
                ps, sm = prev_sh.get(t), sh_med.get(t)
                tsm = sum(sm.values()) if sm else 0.0
                target[gid] = sum(min(v / tsm, ps.get(p, 0.0)) for p, v in sm.items()) if (ps and sm and tsm > 1e-6) else float("nan")
        for r in rows:
            gid = str(r.game_id)
            for t in (str(r.home_team), str(r.away_team)):
                pl = by_game.get((gid, t), [])
                tot = sum(m for _, m in pl)
                if tot > 0.0:
                    t_len = max(48.0, tot / 5.0)
                    update_share_ewma(sh_med, t, {p: m / t_len for p, m in pl}, 0.07)
                    td = cur_mins.setdefault(t, {})
                    for p, m in pl:
                        td[p] = td.get(p, 0.0) + m

    out = df.copy()
    gids = out["game_id"].astype(str)
    hp, ap = gids.map(h_map), gids.map(a_map)
    out["home_prior_cont_played"] = hp.where(hp.notna(), out["home_prior_cont"]).fillna(0.65).astype(float)
    out["away_prior_cont_played"] = ap.where(ap.notna(), out["away_prior_cont"]).fillna(0.65).astype(float)
    return out


def build_v8_pit_dataset(*, raw_dir: Path = RAW_DATA_DIR, cache_parquet: Optional[Path] = None) -> "pd.DataFrame":
    """Load or assemble unified strictly-PIT v7 + v8a (Seeding) + v8b (Turnover) + v8c (Splits/W2E)."""
    import numpy as np
    import pandas as pd

    if cache_parquet is not None and cache_parquet.is_file():
        df = pd.read_parquet(cache_parquet)
    else:
        from ml.v7_frontier import build_v7_pit_dataset

        df = build_v7_pit_dataset(raw_dir=raw_dir)
        df["game_id"] = df["game_id"].astype(str)
        meta_drop = {"season", "season_type", "game_date", "home_team", "away_team", "is_neutral"}
        for fname in ("pit_seeding_v8.parquet", "pit_turnover_v8.parquet", "pit_splits_tov_v8.parquet"):
            sub = pd.read_parquet(raw_dir / fname)
            sub["game_id"] = sub["game_id"].astype(str)
            keep = [c for c in sub.columns if c != "game_id" and c not in meta_drop and c not in df.columns]
            if keep:
                df = df.merge(sub[["game_id"] + keep], on="game_id", how="left")
                df[keep] = df[keep].fillna(0.0)

    df["game_id"] = df["game_id"].astype(str)
    for col in ("month", "games_rem_min", "max_churn", "max_trade_churn"):
        if col == "month" and col not in df.columns: df["month"] = pd.to_datetime(df["game_date"]).dt.month.astype(int)
        elif col == "games_rem_min" and col not in df.columns: df["games_rem_min"] = df["min_games_rem"].to_numpy(float) if "min_games_rem" in df.columns else np.minimum(df["home_games_rem"].to_numpy(float), df["away_games_rem"].to_numpy(float))
        elif col == "max_churn" and col not in df.columns: df["max_churn"] = np.maximum(df["home_roster_churn_l1"].to_numpy(float), df["away_roster_churn_l1"].to_numpy(float))
        elif col == "max_trade_churn" and col not in df.columns: df["max_trade_churn"] = np.maximum(df["home_trade_churn_l1"].to_numpy(float), df["away_trade_churn_l1"].to_numpy(float))
    if "home_prior_cont_played" not in df.columns or "away_prior_cont_played" not in df.columns:
        df = _reconstruct_prior_cont_played_sides(df, raw_dir)
    if cache_parquet is not None and not cache_parquet.is_file():
        cache_parquet.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_parquet, index=False)
    return df


def _apply_link_vec(z: "np.ndarray", link: str) -> "np.ndarray":
    import numpy as np
    from scipy.special import expit, ndtr
    from scipy.stats import t as student_t

    zc = np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)
    if link == "logit": return expit(zc)
    if link == "probit": return ndtr(zc)
    if link == "t20": return student_t.cdf(zc, df=20)
    if link == "t10": return student_t.cdf(zc, df=10)
    raise ValueError(f"Unsupported link: {link}")


def _fit_v8_linear_experts(
    df_all: "pd.DataFrame", feats: Sequence[str], *, train_end: int, train_start: int = 2016,
    ridge_alpha: float = 200.0, huber_eps: float = 2.0, huber_alpha: float = 10.0,
    season_decay: float = 0.75, recent_cal_yrs: int = 4, link: str = "logit", fit_logreg: bool = False,
) -> Dict[str, Any]:
    """Fit antisymmetric E1_ridge, E2_huber (and optional E3_logreg) strictly on <= train_end."""
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit
    from sklearn.linear_model import HuberRegressor, LogisticRegression
    from ml.regseason_model import _fit_scalar_link_scale, fit_margin_ridge_v2

    fl = list(feats)
    tr = df_all[(df_all["season"] >= train_start) & (df_all["season"] <= train_end)].reset_index(drop=True)
    X_raw = tr[fl].to_numpy(dtype=np.float64)
    stds = np.maximum(X_raw.std(axis=0), 1e-6)
    X_std, ih = X_raw / stds, tr["is_home"].to_numpy(dtype=np.float64)
    y, m = tr["home_win"].to_numpy(dtype=np.float64), tr["margin_home"].to_numpy(dtype=np.float64)
    sw = season_decay ** (float(train_end) - tr["season"].to_numpy(dtype=np.float64))
    sw *= len(tr) / float(np.sum(sw))
    rm = tr["season"].to_numpy() >= (train_end - recent_cal_yrs + 1)

    e1 = fit_margin_ridge_v2(df_all, fl, train_end=train_end, train_start=train_start, season_decay=season_decay, recent_cal_yrs=recent_cal_yrs, alpha=ridge_alpha, link=link)
    hub = HuberRegressor(epsilon=huber_eps, alpha=huber_alpha, fit_intercept=False, max_iter=600).fit(np.column_stack([X_std, ih]), m, sample_weight=sw)
    w_m2 = hub.coef_[:-1].copy()
    raw_r = X_std[rm] @ w_m2
    b_m2 = float(np.sum(ih[rm] * (m[rm] - raw_r)) / np.sum(ih[rm] ** 2))
    sp_r2 = raw_r + b_m2 * ih[rm]
    sig2 = float(np.std(m[rm] - sp_r2))
    s2 = _fit_scalar_link_scale(sp_r2, y[rm], link, sig2)
    out: Dict[str, Any] = {
        "E1_ridge": e1,
        "E2_huber": {"features": fl, "stds": stds, "w_m": w_m2, "b_m": b_m2, "w_z": w_m2 / s2, "b_z": b_m2 / s2, "sigma_margin": sig2, "link_scale_s": s2, "link": link, "train_seasons": sorted(int(s) for s in tr["season"].unique())},
    }
    if fit_logreg:
        lr = LogisticRegression(C=0.002, fit_intercept=False, max_iter=500, solver="lbfgs").fit(np.column_stack([X_std, ih]), y.astype(int), sample_weight=sw)
        w_lr, b_lr = lr.coef_[0, :-1].copy(), float(lr.coef_[0, -1])
        z_lr_r, ih_r, y_r = X_std[rm] @ w_lr, ih[rm], y[rm]
        plr = minimize(lambda par: float(-np.mean(y_r * np.log(np.clip(expit(np.clip(z_lr_r * max(0.3, float(par[1])) + float(par[0]) * ih_r, -30.0, 30.0)), 1e-7, 1.0 - 1e-7)) + (1.0 - y_r) * np.log(1.0 - np.clip(expit(np.clip(z_lr_r * max(0.3, float(par[1])) + float(par[0]) * ih_r, -30.0, 30.0)), 1e-7, 1.0 - 1e-7)))), np.array([b_lr, 1.0]), method="Nelder-Mead").x
        w_z3, b_z3 = w_lr * max(0.3, float(plr[1])), float(plr[0])
        out["E3_logreg"] = {"features": fl, "stds": stds, "w_z": w_z3, "b_z": b_z3, "w_m": w_z3 * e1["link_scale_s"], "b_m": b_z3 * e1["link_scale_s"], "sigma_margin": e1["sigma_margin"], "link_scale_s": e1["link_scale_s"], "link": "logit", "train_seasons": e1["train_seasons"]}
    return out


def _score_expert(exp: Mapping[str, Any], va: "pd.DataFrame") -> Tuple["np.ndarray", "np.ndarray"]:
    import numpy as np

    X = va[list(exp["features"])].to_numpy(dtype=np.float64)
    ih = va["is_home"].to_numpy(dtype=np.float64)
    return (X / exp["stds"]) @ exp["w_z"] + float(exp["b_z"]) * ih, (X / exp["stds"]) @ exp["w_m"] + float(exp["b_m"]) * ih


def _compute_ats_metrics(margin: "np.ndarray", sp_model: "np.ndarray", sp_vegas: "np.ndarray") -> Dict[str, Any]:
    import numpy as np

    valid = (~np.isnan(sp_vegas)) & (~np.isnan(sp_model))
    out: Dict[str, Any] = {}
    for lbl, thresh in (("all", 0.0), ("edge_1pt", 1.0), ("edge_2pt", 2.0), ("edge_3pt", 3.0)):
        edge = sp_model - sp_vegas
        m = valid & (np.abs(edge) >= thresh) & (np.abs(margin - sp_vegas) > 1e-9)
        tot = int(np.sum(m))
        if tot == 0:
            out[lbl] = {"wins": 0, "losses": 0, "total": 0, "win_pct": None}
            continue
        wins = int(np.sum((edge[m] > 0.0) == (margin[m] > sp_vegas[m])))
        out[lbl] = {"wins": wins, "losses": tot - wins, "total": tot, "win_pct": round(100.0 * wins / tot, 2)}
    return out


def _compute_rich_eval(
    y: "np.ndarray", m: "np.ndarray", p_cand: "np.ndarray", sp_cand: "np.ndarray",
    p_ref: "np.ndarray", sp_ref: "np.ndarray", *,
    sp_vegas: Optional["np.ndarray"] = None, elo_ll: Optional[float] = None,
) -> Dict[str, Any]:
    import numpy as np
    from ml.v6_experts import compute_metrics_with_auc

    mc = compute_metrics_with_auc(y, p_cand, margin_true=m, spread_pred=sp_cand, bench_log_loss=elo_ll)
    mr = compute_metrics_with_auc(y, p_ref, margin_true=m, spread_pred=sp_ref, bench_log_loss=elo_ll)
    n = int(len(y))
    pc_b, pr_b, yi = (p_cand >= 0.5).astype(int), (p_ref >= 0.5).astype(int), y.astype(int)
    gc, gr = int(np.sum(pc_b == yi)), int(np.sum(pr_b == yi))
    flips = pc_b != pr_b
    fw, fl = int(np.sum((pc_b == yi) & flips)), int(np.sum((pc_b != yi) & flips))
    ft = fw + fl
    res: Dict[str, Any] = {
        **mc,
        "games_correct": gc, "games_total": n, "accuracy_pct": round(100.0 * gc / max(n, 1), 3),
        "delta_games_vs_v7": gc - gr,
        "delta_ll_bps_vs_v7": round((mc["log_loss"] - mr["log_loss"]) * 1e4, 2),
        "delta_brier_bps_vs_v7": round((mc["brier"] - mr["brier"]) * 1e4, 2),
        "delta_mae_vs_v7": round(mc["margin_mae"] - mr["margin_mae"], 4),
        "delta_rmse_vs_v7": round(mc["margin_rmse"] - mr["margin_rmse"], 4),
        "flips_vs_v7": {"wins": fw, "losses": fl, "total": ft, "win_pct": round(100.0 * fw / ft, 2) if ft else None, "net_games": fw - fl},
        "v7_ref": {
            "games_correct": gr, "accuracy_pct": round(100.0 * gr / max(n, 1), 3),
            "log_loss": mr["log_loss"], "brier": mr["brier"], "margin_mae": mr["margin_mae"], "margin_rmse": mr["margin_rmse"],
        },
    }
    if sp_vegas is not None:
        res["ats_v8"] = _compute_ats_metrics(m, sp_cand, sp_vegas)
        res["ats_v7"] = _compute_ats_metrics(m, sp_ref, sp_vegas)
    return res


def _flat_artifact_metrics(d: Mapping[str, Any]) -> Dict[str, float]:
    """Flatten numeric metrics for Pydantic ModelArtifact.metrics (Dict[str, Dict[str, float]])."""
    out = {k: float(v) for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    fl = d.get("flips_vs_v7")
    if isinstance(fl, Mapping):
        out["flips_wins"], out["flips_losses"], out["flips_net"] = float(fl["wins"]), float(fl["losses"]), float(fl["net_games"])
    ats = d.get("ats_v8", {}).get("edge_2pt") if isinstance(d.get("ats_v8"), Mapping) else None
    if isinstance(ats, Mapping) and ats.get("win_pct") is not None:
        out["ats_edge_2pt_win_pct"] = float(ats["win_pct"])
    return out


def _eval_cv_config(
    df_dev: "pd.DataFrame", feats: Sequence[str], ref_cv: Dict[str, Any], *,
    ridge_alpha: float = 200.0, huber_eps: float = 2.0, huber_alpha: float = 10.0,
    recent_cal_yrs: int = 4, link: str = "logit", simplex_mode: str = "rh_l2", l2_reg: float = 0.01,
) -> Dict[str, Any]:
    """Evaluate a candidate feature/hyperparameter config strictly on 2021-2025 OOT CV."""
    import numpy as np
    from scipy.optimize import minimize_scalar
    from ml.regseason_model import CV_SEASONS
    from ml.v6_experts import compute_metrics_with_auc, fit_simplex_weights

    need_lr = simplex_mode.startswith("rhl")
    z_rows, s_rows, y_rows, m_rows, yr_rows = [], [], [], [], []
    for yr in CV_SEASONS:
        va = df_dev[df_dev["season"] == yr].reset_index(drop=True)
        ex = _fit_v8_linear_experts(
            df_dev, feats, train_end=yr - 1, train_start=2016, ridge_alpha=ridge_alpha,
            huber_eps=huber_eps, huber_alpha=huber_alpha, recent_cal_yrs=recent_cal_yrs, link=link, fit_logreg=need_lr,
        )
        z1, s1 = _score_expert(ex["E1_ridge"], va)
        z2, s2 = _score_expert(ex["E2_huber"], va)
        if need_lr:
            z3, s3 = _score_expert(ex["E3_logreg"], va)
            z_rows.append(np.column_stack([z1, z2, z3])); s_rows.append(np.column_stack([s1, s2, s3]))
        else:
            z_rows.append(np.column_stack([z1, z2])); s_rows.append(np.column_stack([s1, s2]))
        y_rows.append(va["home_win"].to_numpy(dtype=np.float64))
        m_rows.append(va["margin_home"].to_numpy(dtype=np.float64))
        yr_rows.append(np.full(len(va), yr, dtype=int))

    Zm, Sm = np.vstack(z_rows), np.vstack(s_rows)
    Y, M, YR = np.concatenate(y_rows), np.concatenate(m_rows), np.concatenate(yr_rows)

    def _fit_w(Z_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
        if simplex_mode in ("huber_only", "ridge_only"):
            return np.array([0.0, 1.0] if simplex_mode == "huber_only" else [1.0, 0.0])
        if link == "logit":
            return fit_simplex_weights(Z_tr, y_tr, l2_reg=l2_reg)
        w2 = float(minimize_scalar(
            lambda w: float(-np.mean(y_tr * np.log(np.clip(_apply_link_vec((1.0 - w) * Z_tr[:, 0] + w * Z_tr[:, 1], link), 1e-12, 1.0 - 1e-12)) + (1.0 - y_tr) * np.log(1.0 - np.clip(_apply_link_vec((1.0 - w) * Z_tr[:, 0] + w * Z_tr[:, 1], link), 1e-12, 1.0 - 1e-12))) + 0.5 * l2_reg * ((1.0 - w) ** 2 + w ** 2)),
            bounds=(0.0, 1.0), method="bounded",
        ).x)
        return np.array([1.0 - w2, w2])

    z_out, s_out = np.zeros(len(Y)), np.zeros(len(Y))
    for yr in CV_SEASONS:
        msk = YR == yr
        wf = _fit_w(Zm[~msk], Y[~msk])
        z_out[msk], s_out[msk] = Zm[msk] @ wf, Sm[msk] @ wf
    w_lock = _fit_w(Zm, Y)
    p_out = _apply_link_vec(z_out, link)
    ev = _compute_rich_eval(Y, M, p_out, s_out, ref_cv["p"], ref_cv["sp"])
    ll_w = sum(compute_metrics_with_auc(Y[YR == yr], p_out[YR == yr])["log_loss"] < ref_cv["yr_ll"][yr] for yr in CV_SEASONS)
    mae_w = sum(compute_metrics_with_auc(Y[YR == yr], p_out[YR == yr], margin_true=M[YR == yr], spread_pred=s_out[YR == yr])["margin_mae"] < ref_cv["yr_mae"][yr] for yr in CV_SEASONS)
    ev.update({"ll_seasons_won_vs_v7": f"{ll_w}/5", "mae_seasons_won_vs_v7": f"{mae_w}/5", "locked_simplex_weights": [round(float(x), 4) for x in w_lock]})
    return ev


def _run_stage1_and_stage2_cv(df_dev: "pd.DataFrame") -> Dict[str, Any]:
    """Run Stage 1 (solo + 2^3 power-set) and Stage 2 (LOO pruning + bounded CV grid) strictly on <=2025."""
    import numpy as np
    from scipy.special import expit
    from ml.regseason_model import CV_SEASONS
    from ml.v6_experts import compute_metrics_with_auc, fit_simplex_weights

    v7f, v8f = list(REGSEASON_V7_FEATURES), list(REGSEASON_V8_FEATURES)
    z_r, s_r, y_r, m_r, yr_r = [], [], [], [], []
    for yr in CV_SEASONS:
        va = df_dev[df_dev["season"] == yr].reset_index(drop=True)
        ex = _fit_v8_linear_experts(df_dev, v7f, train_end=yr - 1)
        z1, s1 = _score_expert(ex["E1_ridge"], va)
        z2, s2 = _score_expert(ex["E2_huber"], va)
        z_r.append(np.column_stack([z1, z2])); s_r.append(np.column_stack([s1, s2]))
        y_r.append(va["home_win"].to_numpy(float)); m_r.append(va["margin_home"].to_numpy(float))
        yr_r.append(np.full(len(va), yr, dtype=int))
    Zm7, Sm7, Y, M, YR = np.vstack(z_r), np.vstack(s_r), np.concatenate(y_r), np.concatenate(m_r), np.concatenate(yr_r)
    z7, s7 = np.zeros(len(Y)), np.zeros(len(Y))
    for yr in CV_SEASONS:
        msk = YR == yr
        wf = fit_simplex_weights(Zm7[~msk], Y[~msk], l2_reg=0.01)
        z7[msk], s7[msk] = Zm7[msk] @ wf, Sm7[msk] @ wf
    p7 = expit(z7)
    ref_cv = {
        "p": p7, "sp": s7,
        "yr_ll": {yr: compute_metrics_with_auc(Y[YR == yr], p7[YR == yr])["log_loss"] for yr in CV_SEASONS},
        "yr_mae": {yr: compute_metrics_with_auc(Y[YR == yr], p7[YR == yr], margin_true=M[YR == yr], spread_pred=s7[YR == yr])["margin_mae"] for yr in CV_SEASONS},
    }
    rep_drtg = [("churn_adj_drtg_diff" if f == "adj_zreg_drtg_diff" else f) for f in v7f]
    solo_specs = [
        ("v7_base_33f", v7f), ("v8a_clinched_seed_lock", v7f + ["clinched_seed_lock_diff"]),
        ("v8a_playin_cutline_urgency", v7f + ["playin_cutline_urgency_diff"]), ("v8a_both_meaningless_net", v7f + ["both_meaningless_net_diff"]),
        ("v8a_bundle_3f", v7f + list(V8A_FEATURES)), ("v8b_churn_drtg_replace", rep_drtg),
        ("v8b_churn_drtg_keep", v7f + ["churn_adj_drtg_diff"]), ("v8b_departed_darko_70d", v7f + ["departed_darko_70d_diff"]),
        ("v8b_bundle_replace_34f", rep_drtg + ["departed_darko_70d_diff"]), ("v8b_bundle_keep_35f", v7f + list(V8B_FEATURES)),
        ("v8c_bench_gap_inj_b2b_REJECTED", v7f + ["bench_gap_inj_b2b_diff"]), ("v8c_west_to_east_tz_jetlag", v7f + ["west_to_east_tz_jetlag"]),
        ("v8c_bundle_2f", v7f + ["bench_gap_inj_b2b_diff", "west_to_east_tz_jetlag"]),
    ]
    solo_rows = [{"name": n, "n_features": len(fl), **_eval_cv_config(df_dev, fl, ref_cv)} for n, fl in solo_specs]
    powerset_rows = sorted(
        [
            {"subset": "+".join([t for b, t in ((a, "v8a"), (b, "v8b"), (c, "v8c")) if b]) or "v7_base", "v8a": a, "v8b": b, "v8c": c,
             "n_features": len(v7f) + 3 * a + 2 * b + c,
             **_eval_cv_config(df_dev, v7f + (list(V8A_FEATURES) if a else []) + (list(V8B_FEATURES) if b else []) + (list(V8C_FEATURES) if c else []), ref_cv)}
            for a, b, c in itertools.product((0, 1), repeat=3)
        ],
        key=lambda r: r["log_loss"],
    )
    raw_variant_rows = [
        {"variant": lbl, "n_features": len(fl), **_eval_cv_config(df_dev, fl, ref_cv)}
        for lbl, fl in (
            ("full_v8b_replace_with_bench_gap_39f", rep_drtg + list(V8A_FEATURES) + ["departed_darko_70d_diff", "bench_gap_inj_b2b_diff", "west_to_east_tz_jetlag"]),
            ("full_v8b_keep_with_bench_gap_40f", v8f + ["bench_gap_inj_b2b_diff"]),
            ("full_v8b_replace_drop_bench_gap_38f", rep_drtg + list(V8A_FEATURES) + ["departed_darko_70d_diff", "west_to_east_tz_jetlag"]),
            ("full_v8b_keep_drop_bench_gap_39f_SELECTED", v8f),
        )
    ]

    # Stage 2A: LOO Backward Pruning on all 33 old v2..v7 features inside 39f
    base_39 = _eval_cv_config(df_dev, v8f, ref_cv, simplex_mode="huber_only")
    yr_ll_39, yr_mae_39 = {}, {}
    for yr in CV_SEASONS:
        va = df_dev[df_dev["season"] == yr].reset_index(drop=True)
        z, s = _score_expert(_fit_v8_linear_experts(df_dev, v8f, train_end=yr - 1)["E2_huber"], va)
        my = compute_metrics_with_auc(va["home_win"].to_numpy(dtype=np.float64), expit(z), margin_true=va["margin_home"].to_numpy(dtype=np.float64), spread_pred=s)
        yr_ll_39[yr], yr_mae_39[yr] = my["log_loss"], my["margin_mae"]

    loo_rows = []
    for feat in v7f:
        sub_fl = [f for f in v8f if f != feat]
        ps, ss, ys, ms, ll_w, mae_w = [], [], [], [], 0, 0
        for yr in CV_SEASONS:
            va = df_dev[df_dev["season"] == yr].reset_index(drop=True)
            z, s = _score_expert(_fit_v8_linear_experts(df_dev, sub_fl, train_end=yr - 1)["E2_huber"], va)
            p, yv, mv = expit(z), va["home_win"].to_numpy(dtype=np.float64), va["margin_home"].to_numpy(dtype=np.float64)
            my = compute_metrics_with_auc(yv, p, margin_true=mv, spread_pred=s)
            ll_w += int(my["log_loss"] < yr_ll_39[yr]); mae_w += int(my["margin_mae"] < yr_mae_39[yr])
            ps.append(p); ss.append(s); ys.append(yv); ms.append(mv)
        p_a, s_a, y_a, m_a = np.concatenate(ps), np.concatenate(ss), np.concatenate(ys), np.concatenate(ms)
        ml = compute_metrics_with_auc(y_a, p_a, margin_true=m_a, spread_pred=s_a)
        dg = int(np.sum((p_a >= 0.5).astype(int) == y_a.astype(int))) - base_39["games_correct"]
        dll, dmae = round((ml["log_loss"] - base_39["log_loss"]) * 1e4, 2), round(ml["margin_mae"] - base_39["margin_mae"], 4)
        loo_rows.append({
            "dropped_feature": feat, "delta_ll_bps_vs_39f": dll, "delta_mae_vs_39f": dmae,
            "delta_games_vs_39f": dg, "ll_folds_improved": f"{ll_w}/5", "mae_folds_improved": f"{mae_w}/5",
            "pruned": bool(ll_w >= 4 and mae_w >= 4 and dll < 0.0 and dmae < 0.0 and dg >= 0),
        })
    loo_rows.sort(key=lambda r: r["delta_ll_bps_vs_39f"])

    # Stage 2B: Coarse Bounded Inner-CV Hyperparameter & Simplex Grid
    hp_grid = {
        "ridge_alpha": [{"ridge_alpha": ra, **_eval_cv_config(df_dev, v8f, ref_cv, ridge_alpha=ra, simplex_mode="ridge_only")} for ra in (80.0, 150.0, 200.0, 350.0, 600.0)],
        "huber_grid": [{"huber_eps": he, "huber_alpha": ha, **_eval_cv_config(df_dev, v8f, ref_cv, huber_eps=he, huber_alpha=ha, simplex_mode="huber_only")} for he in (1.5, 1.75, 2.0, 2.35) for ha in (5.0, 10.0, 25.0)],
        "link": [{"link": lk, **_eval_cv_config(df_dev, v8f, ref_cv, link=lk, simplex_mode="huber_only")} for lk in ("logit", "probit", "t20", "t10")],
        "recent_cal_yrs": [{"recent_cal_yrs": rcy, **_eval_cv_config(df_dev, v8f, ref_cv, recent_cal_yrs=rcy, simplex_mode="huber_only")} for rcy in (3, 4, 5, 99)],
        "simplex": [
            {"spec": sn, **_eval_cv_config(df_dev, v8f, ref_cv, simplex_mode=sm, l2_reg=sl)}
            for sn, sm, sl in (
                ("E1_ridge_200_only", "ridge_only", 0.0), ("E2_huber_2.0_10_only_SELECTED", "huber_only", 0.0),
                ("RH_simplex_l2_0.01", "rh_l2", 0.01), ("RH_simplex_unpenalized_l2_0.0", "rh_l2", 0.0),
                ("RHL_simplex_l2_0.01", "rhl_l2", 0.01), ("RHL_simplex_unpenalized_l2_0.0", "rhl_l2", 0.0),
            )
        ],
    }
    return {
        "stage1a_solo_adds_cv_2021_2025": solo_rows, "stage1b_powerset_2x3_cv_2021_2025": powerset_rows,
        "stage1c_v8b_keep_vs_replace_and_bench_gap_cv": raw_variant_rows,
        "stage2a_loo_backward_pruning_cv_2021_2025": loo_rows,
        "stage2b_bounded_hyperparam_and_simplex_grid_cv_2021_2025": hp_grid,
    }


def _verify_v8_neutral_symmetry(art_v8: ModelArtifact, df_sample: "pd.DataFrame") -> Dict[str, float]:
    import numpy as np

    feats, zset = list(art_v8.linear.features), set(V8_NEUTRAL_ZERO_FEATURES)
    max_p = max_s = max_z = max_sig = 0.0
    rng = np.random.default_rng(202808)
    for idx in range(min(120, len(df_sample))):
        row = df_sample.iloc[idx]
        f_ab = {c: (float(rng.uniform(-1.0, 1.0)) if c in zset else float(row[c])) for c in feats}
        f_ba = {c: (float(rng.uniform(-1.0, 1.0)) if c in zset else -float(row[c])) for c in feats}
        mu_e, mgp, lu = float(rng.normal(0.0, 6.0)), float(row.get("min_gp", 20.0)), float(row.get("lineup_upgrade_diff", 0.0))
        hp, ap = float(rng.uniform(95.0, 105.0)), float(rng.uniform(95.0, 105.0))
        h3, a3 = float(rng.uniform(0.32, 0.48)), float(rng.uniform(0.32, 0.48))
        hm, am = float(rng.uniform(0.0, 10.0)), float(rng.uniform(0.0, 10.0))
        hb, ab = float(rng.choice([0.0, 1.0])), float(rng.choice([0.0, 1.0]))
        hv, av = float(rng.uniform(10.0, 17.0)), float(rng.uniform(10.0, 17.0))
        ev_ab = build_even_volatility_features(home_pace=hp, away_pace=ap, home_three_rate=h3, away_three_rate=a3, home_missing_par=hm, away_missing_par=am, home_b2b=hb, away_b2b=ab, min_gp=mgp, mu_pred=mu_e, home_margin_vol=hv, away_margin_vol=av, lineup_upgrade_diff=lu, altitude_shock=1.0, neutral=True)
        ev_ba = build_even_volatility_features(home_pace=ap, away_pace=hp, home_three_rate=a3, away_three_rate=h3, home_missing_par=am, away_missing_par=hm, home_b2b=ab, away_b2b=hb, min_gp=mgp, mu_pred=-mu_e, home_margin_vol=av, away_margin_vol=hv, lineup_upgrade_diff=-lu, altitude_shock=1.0, neutral=True)
        p1, s1, sg1, z1, _ = score_v8_features(art_v8, f_ab, even_features=ev_ab, neutral=True)
        p2, s2, sg2, z2, _ = score_v8_features(art_v8, f_ba, even_features=ev_ba, neutral=True)
        max_p, max_s, max_z, max_sig = max(max_p, abs((p1 + p2) - 1.0)), max(max_s, abs(s1 + s2)), max(max_z, abs(z1 + z2)), max(max_sig, abs(sg1 - sg2))
    return {"v8_max_prob_sym_err": max_p, "v8_max_spread_sym_err": max_s, "v8_max_logit_sym_err": max_z, "v8_max_sigma_sym_err": max_sig}


def run_v8_frontier_pipeline(
    *, raw_dir: Path = RAW_DATA_DIR, cache_parquet: Optional[Path] = None,
    v8_model_out: Path = DEFAULT_V8_MODEL_PATH, results_out: Path = DEFAULT_V8_RESULTS_PATH,
    oof_parquet_out: Path = DEFAULT_V8_OOF_PARQUET_PATH,
) -> Dict[str, Any]:
    """Execute Stage 1+2 strictly on <=2025 CV, then Stage 3 one-shot locked evaluation & export."""
    import numpy as np
    import pandas as pd
    from scipy.special import expit
    from ml.hetero_sigma import compute_margin_nlls, extract_even_volatility_frame, fit_hetero_sigma_spec, score_hetero_sigma_frame
    from ml.regseason_model import CV_SEASONS, build_pure_json_artifact, score_dataframe_pure_json
    from ml.v6_experts import compute_metrics_with_auc, fit_market_probit_scale, fit_simplex_weights, spreads_to_market_logit

    t0 = time.time()
    df_all = build_v8_pit_dataset(raw_dir=raw_dir, cache_parquet=cache_parquet)
    df_dev = df_all[df_all["season"] <= 2025].reset_index(drop=True)
    v7f, v8f = list(REGSEASON_V7_FEATURES), list(REGSEASON_V8_FEATURES)

    stage12 = _run_stage1_and_stage2_cv(df_dev)

    # Strictly OOT rolling 2018-2027 predictions for locked v8 (E2_huber) & reference v7 (RH simplex)
    oof_rows: List[pd.DataFrame] = []
    fold_coefs_v8: Dict[str, List[float]] = {f: [] for f in v8f}
    lk_kw = {k: V8_LOCKED_CONFIG[k] for k in ("ridge_alpha", "huber_eps", "huber_alpha", "season_decay", "recent_cal_yrs", "link")}
    for yr in (2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026, 2027):
        va = df_all[df_all["season"] == yr].reset_index(drop=True).copy()
        ex8 = _fit_v8_linear_experts(df_all, v8f, train_end=yr - 1, **lk_kw, fit_logreg=(yr >= 2021))
        z8_1, s8_1 = _score_expert(ex8["E1_ridge"], va)
        z8_2, s8_2 = _score_expert(ex8["E2_huber"], va)
        va["z_v8"], va["mu_v8"], va["p_v8"] = z8_2, s8_2, expit(z8_2)
        va["expert_std_spread"] = np.std(np.column_stack([s8_1, s8_2, _score_expert(ex8["E3_logreg"], va)[1]]), axis=1) if yr >= 2021 else np.abs(s8_1 - s8_2) * 0.5
        if yr in CV_SEASONS:
            for i_f, fname in enumerate(v8f):
                fold_coefs_v8[fname].append(round(float(ex8["E2_huber"]["w_m"][i_f]), 4))
        ex7 = _fit_v8_linear_experts(df_all, v7f, train_end=yr - 1)
        va["_v7_z1"], va["_v7_s1"] = _score_expert(ex7["E1_ridge"], va)
        va["_v7_z2"], va["_v7_s2"] = _score_expert(ex7["E2_huber"], va)
        pm, zm = np.full(len(va), np.nan), np.full(len(va), np.nan)
        if yr >= 2020:
            ps_m, raw_sp = fit_market_probit_scale(df_all, train_end=yr - 1), va["home_team_spread"].to_numpy(float)
            vm = ~np.isnan(raw_sp)
            if np.any(vm):
                pm[vm], zm[vm] = spreads_to_market_logit(raw_sp[vm], ps_m)
        va["p_mkt"], va["z_mkt"] = pm, zm
        oof_rows.append(va)
    oof = pd.concat(oof_rows, ignore_index=True)

    cv_m, YR_all = oof["season"].isin(CV_SEASONS).to_numpy(), oof["season"].to_numpy(dtype=int)
    Zm7 = np.column_stack([oof["_v7_z1"].to_numpy(), oof["_v7_z2"].to_numpy()])
    Sm7 = np.column_stack([oof["_v7_s1"].to_numpy(), oof["_v7_s2"].to_numpy()])
    w7_lock = fit_simplex_weights(Zm7[cv_m], oof.loc[cv_m, "home_win"].to_numpy(dtype=np.float64), l2_reg=0.01)
    z7_o, s7_o = Zm7 @ w7_lock, Sm7 @ w7_lock
    for yr in CV_SEASONS:
        wf = fit_simplex_weights(Zm7[cv_m & (YR_all != yr)], oof.loc[cv_m & (YR_all != yr), "home_win"].to_numpy(dtype=np.float64), l2_reg=0.01)
        z7_o[YR_all == yr], s7_o[YR_all == yr] = Zm7[YR_all == yr] @ wf, Sm7[YR_all == yr] @ wf
    oof["z_v7"], oof["mu_v7"], oof["p_v7"] = z7_o, s7_o, expit(z7_o)

    # Strictly OOT Heteroscedastic sigma_v8 (phys_rel7, Student-t df=10) on v8 residuals
    even_v8 = extract_even_volatility_frame(oof, oof["mu_v8"].to_numpy(dtype=np.float64))
    oof["star_out_b2b_stack"] = even_v8["star_out_b2b_stack"].to_numpy(dtype=np.float64)
    for col in ("sigma_v8", "sigma_base_v8", "sigma_ratio_v8", "sigma_const_v8"):
        oof[col] = np.nan
    for yr in (2021, 2022, 2023, 2024, 2025, 2026, 2027):
        tr_m, va_m = (oof["season"] >= 2018) & (oof["season"] <= yr - 1), oof["season"] == yr
        sp8 = fit_hetero_sigma_spec(even_v8.loc[tr_m], oof.loc[tr_m, "margin_home"].to_numpy(), oof.loc[tr_m, "mu_v8"].to_numpy(), oof.loc[tr_m, "home_win"].to_numpy(), oof.loc[tr_m, "season"].to_numpy(), PHYS_REL7_FEATURES, objective="t10", link="logit", l2_reg=0.10, season_decay=0.75, nonneg=True)
        sp8_c = fit_hetero_sigma_spec(even_v8.loc[tr_m], oof.loc[tr_m, "margin_home"].to_numpy(), oof.loc[tr_m, "mu_v8"].to_numpy(), oof.loc[tr_m, "home_win"].to_numpy(), oof.loc[tr_m, "season"].to_numpy(), [], objective="t10", link="logit", l2_reg=0.0, season_decay=0.75, nonneg=True)
        _, sv, _ = score_hetero_sigma_frame(sp8, even_v8.loc[va_m], oof.loc[va_m, "mu_v8"].to_numpy())
        _, sc, _ = score_hetero_sigma_frame(sp8_c, even_v8.loc[va_m], oof.loc[va_m, "mu_v8"].to_numpy())
        sb = float(sp8["sigma_base"])
        oof.loc[va_m, "sigma_v8"], oof.loc[va_m, "sigma_base_v8"] = sv, sb
        oof.loc[va_m, "sigma_ratio_v8"], oof.loc[va_m, "sigma_const_v8"] = sv / sb, sc

    # Stage 3: One-Shot Locked Evaluation across ALL 6 splits + targeted slices
    oof21 = oof[oof["season"] >= 2021].reset_index(drop=True)
    oof21["vegas_spread"] = oof21["home_team_spread"].to_numpy(dtype=np.float64)
    oof21["stint_rapm_diff"] = oof21["stint_lineup_orapm_diff"].to_numpy(dtype=np.float64) + 0.5 * oof21["stint_top2_rapm_diff"].to_numpy(dtype=np.float64)
    oof21["opp_repl_savings"] = -np.where(oof21["p_v8"].to_numpy() >= 0.5, 1.0, -1.0) * oof21["repl_savings_shrunk_damped_diff"].to_numpy(dtype=np.float64)

    def _eval_split_full(sub: pd.DataFrame) -> Dict[str, Any]:
        y, m = sub["home_win"].to_numpy(dtype=np.float64), sub["margin_home"].to_numpy(dtype=np.float64)
        p8, s8, p7, s7 = sub["p_v8"].to_numpy(float), sub["mu_v8"].to_numpy(float), sub["p_v7"].to_numpy(float), sub["mu_v7"].to_numpy(float)
        sp_vg = sub["vegas_spread"].to_numpy(dtype=np.float64)
        elo_ll = compute_metrics_with_auc(y, sub["elo_prob_home"].to_numpy(dtype=np.float64))["log_loss"]
        main = _compute_rich_eval(y, m, p8, s8, p7, s7, sp_vegas=sp_vg, elo_ll=elo_ll)
        nll_c = compute_margin_nlls(m, s8, sub["sigma_const_v8"].to_numpy(float))
        nll_h = compute_margin_nlls(m, s8, sub["sigma_v8"].to_numpy(float))
        sig_block = {
            "const": nll_c, "hetero_phys_rel7": nll_h,
            "delta_t10_nll_bps": round((nll_h["t10_margin_nll"] - nll_c["t10_margin_nll"]) * 1e4, 2),
            "delta_gauss_nll_bps": round((nll_h["gauss_margin_nll"] - nll_c["gauss_margin_nll"]) * 1e4, 2),
        }
        masks = {
            "april": (sub["month"] == 4).to_numpy(),
            "feb_apr_post_deadline": sub["month"].isin([2, 3, 4]).to_numpy(),
            "high_injury_par10": (sub["total_missing_par"] >= 10.0).to_numpy(),
            "final_5g": (sub["games_rem_min"] <= 5.0).to_numpy(),
            "high_churn_020": (sub["max_churn"] >= 0.20).to_numpy(),
        }
        slices = {
            sn: (_compute_rich_eval(y[mk], m[mk], p8[mk], s8[mk], p7[mk], s7[mk], sp_vegas=sp_vg[mk]) if int(np.sum(mk)) >= 5 else {"games_total": int(np.sum(mk))})
            for sn, mk in masks.items()
        }
        return {"regseason_v8": main, "sigma_margin_nll": sig_block, "slices": slices}

    va26 = df_all[df_all["season"] == 2026].reset_index(drop=True)
    ex8_24, ex7_24 = _fit_v8_linear_experts(df_all, v8f, train_end=2024), _fit_v8_linear_experts(df_all, v7f, train_end=2024)
    z8_24, s8_24 = _score_expert(ex8_24["E2_huber"], va26)
    z7_24 = w7_lock[0] * _score_expert(ex7_24["E1_ridge"], va26)[0] + w7_lock[1] * _score_expert(ex7_24["E2_huber"], va26)[0]
    s7_24 = w7_lock[0] * _score_expert(ex7_24["E1_ridge"], va26)[1] + w7_lock[1] * _score_expert(ex7_24["E2_huber"], va26)[1]
    ho26_a2a = _compute_rich_eval(va26["home_win"].to_numpy(float), va26["margin_home"].to_numpy(float), expit(z8_24), s8_24, expit(z7_24), s7_24, sp_vegas=va26["home_team_spread"].to_numpy(float))

    splits_map = {
        "cv_2021_2025": oof21[oof21["season"].isin(CV_SEASONS)].reset_index(drop=True),
        "val_2025": oof21[oof21["season"] == 2025].reset_index(drop=True),
        "holdout_2026": oof21[oof21["season"] == 2026].reset_index(drop=True),
        "forward_2027": oof21[oof21["season"] == 2027].reset_index(drop=True),
        "recent_2025_2027": oof21[oof21["season"].isin([2025, 2026, 2027])].reset_index(drop=True),
        "pooled_2021_2027": oof21,
    }
    locked_splits = {sk: _eval_split_full(sdf) for sk, sdf in splits_map.items()}
    per_season_cv = {
        str(yr): _compute_rich_eval(
            oof21.loc[oof21["season"] == yr, "home_win"].to_numpy(float), oof21.loc[oof21["season"] == yr, "margin_home"].to_numpy(float),
            oof21.loc[oof21["season"] == yr, "p_v8"].to_numpy(float), oof21.loc[oof21["season"] == yr, "mu_v8"].to_numpy(float),
            oof21.loc[oof21["season"] == yr, "p_v7"].to_numpy(float), oof21.loc[oof21["season"] == yr, "mu_v7"].to_numpy(float),
            sp_vegas=oof21.loc[oof21["season"] == yr, "vegas_spread"].to_numpy(float),
        )
        for yr in CV_SEASONS
    }

    cv_r, pl_r = locked_splits["cv_2021_2025"]["regseason_v8"], locked_splits["pooled_2021_2027"]["regseason_v8"]
    promotion_passed = bool(cv_r["delta_ll_bps_vs_v7"] < 0.0 and cv_r["delta_games_vs_v7"] > 0 and pl_r["delta_ll_bps_vs_v7"] < 0.0 and pl_r["delta_games_vs_v7"] > 0)

    # Export gitignored data/raw/oof_v8_preds.parquet (7,644 rows across 2021-2027 for Wave 2B)
    oof_core = [
        "game_id", "season", "game_date", "home_team", "away_team", "home_win", "margin_home",
        "mu_v8", "z_v8", "p_v8", "sigma_v8", "sigma_ratio_v8", "sigma_const_v8", "sigma_base_v8",
        "p_v7", "mu_v7", "z_v7", "p_mkt", "z_mkt", "vegas_spread",
        "min_gp", "games_rem_min", "month", "total_missing_par", "home_missing_par", "away_missing_par",
        "star_out_b2b_stack", "ff_skill_mov_diff", "ff_asym_skill_mov_diff", "opp_repl_savings",
        "expert_std_spread", "stint_rapm_diff", "b2b_diff", "close_win_luck_diff",
        "home_prior_cont_played", "away_prior_cont_played", "max_churn", "max_trade_churn",
        "darko_240_net_diff", "motivation_net_diff", "elo_prob_home", "is_home", "is_neutral",
    ]
    oof_cols = list(dict.fromkeys(oof_core + v8f))
    oof_parquet_out.parent.mkdir(parents=True, exist_ok=True)
    oof21[oof_cols].to_parquet(oof_parquet_out, index=False)

    art_summary: Dict[str, Any] = {"promoted": promotion_passed}
    sym_chk: Dict[str, float] = {}
    iso_chk: Dict[str, Any] = {"passed": False}
    if promotion_passed:
        prod_ex = _fit_v8_linear_experts(df_all, v8f, train_end=2026, **{k: V8_LOCKED_CONFIG[k] for k in ("ridge_alpha", "huber_eps", "huber_alpha", "season_decay", "recent_cal_yrs", "link")})["E2_huber"]
        tr_sig = (oof["season"] >= 2018) & (oof["season"] <= 2026)
        prod_sig8 = fit_hetero_sigma_spec(even_v8.loc[tr_sig], oof.loc[tr_sig, "margin_home"].to_numpy(), oof.loc[tr_sig, "mu_v8"].to_numpy(), oof.loc[tr_sig, "home_win"].to_numpy(), oof.loc[tr_sig, "season"].to_numpy(), PHYS_REL7_FEATURES, objective="t10", link="logit", l2_reg=0.10, season_decay=0.75, nonneg=True, version="8.0.0")
        v7_ref_flat = {f"{sk}_log_loss": float(locked_splits[sk]["regseason_v8"]["v7_ref"]["log_loss"]) for sk in locked_splits}
        art_v8 = build_pure_json_artifact(
            prod_ex, kind="nba_regseason_v7", version="8.0.0", val_seasons=(2025,), holdout_seasons=(2026,),
            metadata={
                "model_family": "nba_regseason_v8", "selected_family": "layer2_exact_linear_simplex_huber_v8",
                "simplex_weights": dict(V8_LOCKED_CONFIG["simplex_weights"]),
                "e2_huber_config": {k: V8_LOCKED_CONFIG[k] for k in ("huber_eps", "huber_alpha", "season_decay", "recent_cal_yrs", "link")},
                "feature_engine": "v8_frontier_seeding_turnover_w2e_39f",
                "added_v8_features": list(V8_ADDED_FEATURES), "rejected_v8_candidates": list(V8_REJECTED_CANDIDATES),
                "neutral_zero_features": list(V8_NEUTRAL_ZERO_FEATURES), "market_spreads_excluded": True,
                "sigma_linear": prod_sig8, "live_team_feature_keys": LIVE_TEAM_FEATURE_KEYS_V8,
                "live_team_fields_required": list(LIVE_TEAM_FIELDS_REQUIRED_V8),
            },
            metrics={**{sk: _flat_artifact_metrics(locked_splits[sk]["regseason_v8"]) for sk in locked_splits}, "holdout_2026_tr_le_2024": _flat_artifact_metrics(ho26_a2a), "regseason_v7_baseline": v7_ref_flat},
        )
        df_27 = splits_map["forward_2027"]
        p27_j, sp27_j = score_dataframe_pure_json(art_v8, df_27, v8f)
        max_27_p, max_27_sp = float(np.max(np.abs(p27_j - df_27["p_v8"].to_numpy()))), float(np.max(np.abs(sp27_j - df_27["mu_v8"].to_numpy())))
        if max_27_p > 1e-6 or max_27_sp > 1e-4:
            raise RuntimeError(f"v8 pure-JSON parity err on 2027: p={max_27_p}, sp={max_27_sp}")
        _save_model_artifact(art_v8, v8_model_out)
        sym_chk = _verify_v8_neutral_symmetry(art_v8, df_27)
        if max(sym_chk.values()) > 1e-12:
            raise RuntimeError(f"v8 neutral antisymmetry / sigma even-symmetry failed: {sym_chk}")
        iso_chk = verify_v8_pure_json_subprocess_isolation(v8_model_out)
        art_summary = {"promoted": True, "path": str(v8_model_out.relative_to(REPO_ROOT)), "kind": art_v8.kind, "model_family": "nba_regseason_v8", "version": art_v8.version, "sha256": art_v8.sha256, "sigma_linear_sha256": prod_sig8["sha256"], "parity_2027_max_prob_err": max_27_p, "parity_2027_max_spread_err": max_27_sp}

    report: Dict[str, Any] = {
        "schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "elapsed_sec": round(time.time() - t0, 2),
        "locked_config": {**V8_LOCKED_CONFIG, "n_features": len(v8f), "features": v8f, "added_v8_features": list(V8_ADDED_FEATURES), "rejected_v8_candidates": list(V8_REJECTED_CANDIDATES)},
        "artifacts": {"regseason_v8": art_summary, "oof_v8_preds": {"path": str(oof_parquet_out.relative_to(REPO_ROOT)), "rows": int(len(oof21)), "n_cols": int(len(oof_cols)), "seasons": sorted(int(s) for s in oof21["season"].unique())}},
        "integrity": {"selection_strictly_2021_2025_cv": True, "market_spreads_excluded_from_v8": True, "promotion_gate_passed": promotion_passed, "neutral_antisymmetry": sym_chk, "neutral_antisymmetry_passed": bool(sym_chk) and max(sym_chk.values()) <= 1e-12, "pure_json_subprocess_isolation": iso_chk},
        **stage12, "cv_2021_2025_per_season": per_season_cv, "cv_2021_2025_fold_coefs_huber": fold_coefs_v8,
        "locked_splits": {**locked_splits, "holdout_2026_tr_le_2024": {"regseason_v8": ho26_a2a}},
    }
    results_out.parent.mkdir(parents=True, exist_ok=True)
    results_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="HoopsLab RegSeason v8 Frontier Pipeline")
    ap.add_argument("--cache-parquet", type=Path, default=None, help="Optional unified PIT parquet cache path")
    args = ap.parse_args(argv)
    rep = run_v8_frontier_pipeline(cache_parquet=args.cache_parquet)
    print(f"v8 pipeline finished in {rep['elapsed_sec']}s | promoted={rep['integrity']['promotion_gate_passed']}")
    for sk in ("cv_2021_2025", "val_2025", "holdout_2026", "forward_2027", "recent_2025_2027", "pooled_2021_2027"):
        r = rep["locked_splits"][sk]["regseason_v8"]
        fl = r["flips_vs_v7"]
        print(f"  {sk:17s} | G={r['games_correct']:4d}/{r['games_total']:4d} ({r['accuracy_pct']:5.2f}%, {r['delta_games_vs_v7']:+3d}g flip {fl['wins']}-{fl['losses']} {fl['win_pct']}%) | LL={r['log_loss']:.5f} ({r['delta_ll_bps_vs_v7']:+6.2f} bps) | MAE={r['margin_mae']:.4f} ({r['delta_mae_vs_v7']:+.4f}) | RMSE={r['margin_rmse']:.4f} ({r['delta_rmse_vs_v7']:+.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
