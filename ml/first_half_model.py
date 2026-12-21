"""Strictly PIT 1Q & 1H Feature Engine, Pure-JSON Training/Inference & Live Exporter.

Pure-stdlib top-level runtime (ZERO numpy/pandas/scipy/sklearn/lightgbm/xgboost/pickle
imports when loading or scoring `first_half_v1.json` or `first_quarter_v1.json`).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import CalibrationBlock, LinearBlock, LinkType, ModelArtifact
from ml.inference import apply_link, compute_artifact_sha256, load_pure_json_artifact, score_pure_json_artifact

__all__ = [
    "DEFAULT_1H_MODEL_PATH", "DEFAULT_1Q_MODEL_PATH", "DEFAULT_PIT_1Q_1H_PATH",
    "FIRST_HALF_V1_ADDED_FEATURES", "FIRST_HALF_V1_DECISION_TIERS",
    "FIRST_QUARTER_V1_ADDED_FEATURES", "FIRST_QUARTER_V1_DECISION_TIERS",
    "FirstHalfConfig", "PIT_1Q_1H_ODD_FEATURES", "RAW_DATA_DIR", "VENUE_ZERO_ON_NEUTRAL_1H_1Q",
    "build_or_load_pit_1q_1h", "build_period_pure_json_artifact", "combine_period_experts",
    "compute_first_half_matchup_features", "compute_period_metrics", "compute_pit_1q_1h_features",
    "evaluate_period_decision_tier", "evaluate_period_decision_tiers_on_split",
    "export_latest_team_first_half", "extract_pbp_1q_1h_outcomes",
    "fit_period_linear_experts", "load_first_half_artifact", "load_first_quarter_artifact",
    "save_period_artifact", "score_first_half_features", "score_first_quarter_features",
    "score_period_dataframe_pure_json", "score_period_features",
    "verify_period_pure_json_subprocess_isolation",
]

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_PIT_1Q_1H_PATH = RAW_DATA_DIR / "pit_1q_1h.parquet"
DEFAULT_1H_MODEL_PATH = REPO_ROOT / "data" / "models" / "first_half_v1.json"
DEFAULT_1Q_MODEL_PATH = REPO_ROOT / "data" / "models" / "first_quarter_v1.json"
VENUE_ZERO_ON_NEUTRAL_1H_1Q: frozenset[str] = frozenset({
    "is_home", "hca", "travel_miles", "tz_delta", "altitude_shock", "nat_tv_hca",
    "west_to_east_tz_jetlag", "east_to_west_tz_jetlag", "home_return_from_roadtrip", "team_eb_hca", "team_eb_hca_strong",
})

FIRST_HALF_V1_ADDED_FEATURES: Tuple[str, ...] = (
    "adj_1h_net_diff", "adj_1q_3reg_net_diff", "first_half_minus_full_3reg_net_diff",
    "first_qtr_minus_full_net_diff", "darko_start5_net_diff", "west_to_east_tz_jetlag",
    "is_3in4_diff", "clinched_seed_lock_diff", "motivation_net_diff", "playin_cutline_urgency_diff",
)
FIRST_QUARTER_V1_ADDED_FEATURES: Tuple[str, ...] = (
    "adj_1q_3reg_net_diff", "first_qtr_minus_full_3reg_net_diff", "first_half_minus_full_3reg_net_diff",
    "west_to_east_tz_jetlag", "is_3in4_diff", "clinched_seed_lock_diff", "motivation_net_diff",
)
_GUARD_SPEC: Dict[str, Any] = {"require_starter_agree": True, "require_period_agree": True, "forbid_b2b_trap": True, "max_total_missing_par": 18.0}
FIRST_HALF_V1_DECISION_TIERS: Dict[str, Dict[str, Any]] = {
    "TRUST_80": {"min_conf": 0.78, **_GUARD_SPEC, "description": "1H >= 80% selective trust tier (conf>=0.78, starter+1H agree, trap-guarded)"},
    "STRONG_74": {"min_conf": 0.70, **_GUARD_SPEC, "description": "1H >= 75% selective strong tier (conf>=0.70, starter+1H agree, trap-guarded)"},
    "LEAN_66": {"min_conf": 0.60, "description": "1H >= 68% selective lean tier (conf>=0.60)"},
}
FIRST_QUARTER_V1_DECISION_TIERS: Dict[str, Dict[str, Any]] = {
    "TRUST_80": {"min_conf": 0.75, **_GUARD_SPEC, "description": "1Q >= 80% selective trust tier (conf>=0.75, starter+1Q agree, trap-guarded)"},
    "STRONG_74": {"min_conf": 0.68, **_GUARD_SPEC, "description": "1Q >= 74% selective strong tier (conf>=0.68, starter+1Q agree, trap-guarded)"},
    "LEAN_66": {"min_conf": 0.60, **_GUARD_SPEC, "description": "1Q >= 66% selective lean tier (conf>=0.60, trap-guarded)"},
}
_ODD_TEAM_KEYS: Tuple[str, ...] = (
    "adj_1h_ortg", "adj_1h_drtg", "adj_1h_net", "adj_1h_raw_net", "adj_1h_3reg_net", "def_1h_3luck",
    "adj_1q_ortg", "adj_1q_drtg", "adj_1q_net", "adj_1q_raw_net", "adj_1q_3reg_net", "def_1q_3luck",
    "adj_1h_minus_full_net", "adj_1q_minus_full_net", "adj_1q_minus_1h_net",
    "first_half_minus_full_net", "first_half_minus_full_3reg_net",
    "first_qtr_minus_full_net", "first_qtr_minus_full_3reg_net", "first_qtr_minus_1h_net",
    "fast_1h_net_delta", "fast_1q_net_delta", "pace_1h", "pace_1q", "pace_1h_minus_full",
)
PIT_1Q_1H_ODD_FEATURES: Tuple[str, ...] = tuple(f"{k}_diff" for k in _ODD_TEAM_KEYS)


@dataclass(frozen=True)
class FirstHalfConfig:
    ridge_alpha_1h: float = 16.0; ridge_alpha_1q: float = 24.0; ridge_alpha_full: float = 10.0
    ridge_alpha_fast_1h: float = 14.0; ridge_alpha_fast_1q: float = 20.0
    hca_ridge_alpha: float = 1.5; pace_ridge_alpha: float = 12.0
    half_life_days: float = 70.0; fast_half_life_days: float = 14.0
    season_carry_1h: float = 0.36; season_carry_1q: float = 0.32; season_carry_full: float = 0.38
    season_carry_pace: float = 0.50; season_carry_split: float = 0.30
    margin_cap_1h: float = 12.0; margin_cap_1q: float = 9.0; margin_cap_full: float = 14.0
    split_cap_net: float = 24.0; split_prior_games: float = 22.0
    team_3p_prior_att: float = 700.0; team_shoot_season_carry: float = 0.45
    include_prior_playoffs: bool = True


def load_first_half_artifact(path: Union[str, Path] = DEFAULT_1H_MODEL_PATH) -> ModelArtifact:
    return load_pure_json_artifact(path, verify_hash=True)


def load_first_quarter_artifact(path: Union[str, Path] = DEFAULT_1Q_MODEL_PATH) -> ModelArtifact:
    return load_pure_json_artifact(path, verify_hash=True)


def score_period_features(
    artifact: ModelArtifact, features: Mapping[str, float], *, neutral: bool = False
) -> Tuple[float, float, float, float, Dict[str, float]]:
    """Score pure-JSON 1H/1Q ModelArtifact -> (win_prob_home, fair_spread_home, sigma, z, contribs)."""
    fdict = {str(k): (0.0 if (neutral and k in VENUE_ZERO_ON_NEUTRAL_1H_1Q) else float(v)) for k, v in features.items()}
    z, spread_home, sigma_margin, _, contribs = score_pure_json_artifact(artifact, fdict, neutral=neutral)
    return apply_link(z, artifact.link), spread_home, sigma_margin, z, contribs


score_first_half_features = score_period_features
score_first_quarter_features = score_period_features


def compute_first_half_matchup_features(
    hs: Mapping[str, float], as_: Mapping[str, float], *, is_neutral: bool = False
) -> Dict[str, float]:
    _ = is_neutral
    out: Dict[str, float] = {f"{k}_diff": float(hs[k]) - float(as_[k]) for k in _ODD_TEAM_KEYS}
    for k in ("pace_1h", "pace_1q", "margin_vol_1h", "margin_vol_1q"):
        out[f"{k}_sum"] = float(hs[k]) + float(as_[k])
    return out


def evaluate_period_decision_tier(
    win_prob_home: float, *, tier_rules: Mapping[str, Mapping[str, Any]],
    starter_net_diff: float = 0.0, adj_period_net_diff: float = 0.0,
    b2b_diff: float = 0.0, total_missing_par: float = 0.0,
) -> Dict[str, Any]:
    """Pure-stdlib high-conviction decision tier evaluator (TRUST_80 / STRONG_74 / LEAN_66 / PASS)."""
    p = max(1e-6, min(1.0 - 1e-6, float(win_prob_home)))
    pick_home = p >= 0.5
    sgn, conf = (1.0 if pick_home else -1.0), (p if pick_home else 1.0 - p)
    st_ok, pe_ok = (sgn * float(starter_net_diff)) >= 0.0, (sgn * float(adj_period_net_diff)) >= 0.0
    b2b_trap, miss_par = (sgn * float(b2b_diff)) > 0.5, max(0.0, float(total_missing_par))
    matched, downgrades = "PASS", []
    for tname in ("TRUST_80", "STRONG_74", "LEAN_66"):
        spec = tier_rules.get(tname)
        if not spec or conf < float(spec.get("min_conf", 1.0)):
            continue
        rs = [r for cond, r in (
            (spec.get("require_starter_agree", False) and not st_ok, "starter_unit_disagrees"),
            (spec.get("require_period_agree", False) and not pe_ok, "period_eff_disagrees"),
            (spec.get("forbid_b2b_trap", False) and b2b_trap, "b2b_trap"),
            (spec.get("max_total_missing_par") is not None and miss_par > float(spec["max_total_missing_par"]), "injury_chaos_trap"),
        ) if cond]
        if not rs:
            matched = tname; break
        downgrades.extend(t for r in rs if (t := f"{tname}:{r}") not in downgrades)
    return {
        "tier": matched, "pick_side": "home" if pick_home else "away", "win_prob_pick": round(conf, 6),
        "guards": {"starter_agrees": bool(st_ok), "period_eff_agrees": bool(pe_ok), "b2b_trap": bool(b2b_trap), "injury_chaos_trap": bool(miss_par > 18.0)},
        "downgrade_reasons": downgrades,
    }


def evaluate_period_decision_tiers_on_split(
    margin_true: Sequence[float], probs: Sequence[float], *, tier_rules: Mapping[str, Mapping[str, Any]],
    starter_net_diff: Sequence[float], adj_period_net_diff: Sequence[float],
    b2b_diff: Sequence[float], total_missing_par: Sequence[float],
) -> Dict[str, Any]:
    tiers, cors, n_ties = [], [], 0
    for i in range(len(margin_true)):
        m = float(margin_true[i])
        if math.isnan(m):
            continue
        if m == 0.0:
            n_ties += 1; continue
        ev = evaluate_period_decision_tier(
            float(probs[i]), tier_rules=tier_rules, starter_net_diff=float(starter_net_diff[i]),
            adj_period_net_diff=float(adj_period_net_diff[i]), b2b_diff=float(b2b_diff[i]), total_missing_par=float(total_missing_par[i]),
        )
        tiers.append(ev["tier"]); cors.append(1 if ((ev["pick_side"] == "home") == (m > 0.0)) else 0)
    n_dec = len(tiers)
    def _st(ok: set[str]) -> Dict[str, Any]:
        w = sum(cors[k] for k, t in enumerate(tiers) if t in ok)
        cnt = sum(1 for t in tiers if t in ok)
        return {"wins": w, "n_decided": cnt, "coverage_pct": round(100.0 * cnt / n_dec, 2) if n_dec else 0.0, "accuracy_pct": round(100.0 * w / cnt, 2) if cnt else 0.0}
    return {"n_decided": n_dec, "n_ties_pushed": n_ties, "TRUST_80": _st({"TRUST_80"}), "STRONG_74_plus": _st({"TRUST_80", "STRONG_74"}), "LEAN_66_plus": _st({"TRUST_80", "STRONG_74", "LEAN_66"}), "ALL": _st({"TRUST_80", "STRONG_74", "LEAN_66", "PASS"})}


def save_period_artifact(artifact: ModelArtifact, dest: Union[str, Path]) -> Path:
    stamped = artifact.model_copy(update={"sha256": compute_artifact_sha256(artifact)})
    path = Path(dest); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp"); tmp.write_text(json.dumps(stamped.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"); tmp.replace(path)
    return path


def verify_period_pure_json_subprocess_isolation(artifact_paths: Sequence[Union[str, Path]]) -> Dict[str, Any]:
    """Fresh subprocess proving ZERO ML/numpy/scipy/pandas/pickle imports for 1H/1Q scoring."""
    paths_str = [str(Path(p)) for p in artifact_paths if Path(p).is_file()]
    if not paths_str:
        return {"passed": True, "checked_paths": [], "banned_imports_count": 0}
    code = (
        f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from ml.inference import verify_artifact_sha256\n"
        "from ml.first_half_model import VENUE_ZERO_ON_NEUTRAL_1H_1Q, load_first_half_artifact, score_period_features, evaluate_period_decision_tier\n"
        f"for p in {paths_str!r}:\n"
        "    art = load_first_half_artifact(p); assert verify_artifact_sha256(art)\n"
        "    f_ab = {k: (0.0 if k in VENUE_ZERO_ON_NEUTRAL_1H_1Q else (0.31 if i % 2 == 0 else -0.22)) for i, k in enumerate(art.linear.features)}\n"
        "    f_ba = {k: (0.0 if k in VENUE_ZERO_ON_NEUTRAL_1H_1Q else -v) for k, v in f_ab.items()}\n"
        "    p1, s1, _, z1, _ = score_period_features(art, f_ab, neutral=True)\n"
        "    p2, s2, _, z2, _ = score_period_features(art, f_ba, neutral=True)\n"
        "    assert abs((p1 + p2) - 1.0) <= 1e-12 and abs(s1 + s2) <= 1e-12 and abs(z1 + z2) <= 1e-12\n"
        "    if isinstance(art.metadata.get('decision_tiers'), dict):\n"
        "        assert evaluate_period_decision_tier(p1, tier_rules=art.metadata['decision_tiers'])['tier'] in ('TRUST_80', 'STRONG_74', 'LEAN_66', 'PASS')\n"
        "loaded = [m for m in ('numpy', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle', 'pandas') if m in sys.modules]\n"
        "assert not loaded, f'Forbidden imports: {loaded}'; print('ISOLATED_PURE_JSON_1H_1Q_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    return {"passed": proc.returncode == 0 and ("ISOLATED_PURE_JSON_1H_1Q_OK" in proc.stdout), "checked_paths": paths_str, "banned_imports_count": 0 if proc.returncode == 0 else -1, "stderr": proc.stderr.strip() if proc.returncode != 0 else ""}


def extract_pbp_1q_1h_outcomes(raw_dir: Path = RAW_DATA_DIR, seasons: Optional[Sequence[int]] = None) -> "pd.DataFrame":
    """Extract exact end-of-Q1 & end-of-Q2 (1H) scores, possessions & 3P counts from PBP."""
    import numpy as np, pandas as pd, pyarrow.parquet as pq

    rdir = Path(raw_dir)
    pbp_files = sorted(rdir.glob("*/play_by_play_*.parquet")) if seasons is None else [
        p for s in sorted(set(seasons)) if (p := rdir / str(int(s)) / f"play_by_play_{int(s)}.parquet").is_file()
    ]
    base_cols = [
        "game_id", "qtr", "home_score", "away_score", "possession_number", "offense_team_id",
        "home_team_id", "away_team_id", "team_id", "is_field_goal", "is_made_shot",
        "score_value", "text", "shot_distance", "coordinate_x_raw", "coordinate_y_raw",
    ]
    frames: List[pd.DataFrame] = []
    for path in pbp_files:
        avail = set(pq.ParquetFile(path).schema.names)
        cols = [c for c in base_cols if c in avail] + (["points_attempted"] if "points_attempted" in avail else [])
        pbp = pd.read_parquet(path, columns=cols)
        pbp = pbp[pbp["qtr"].isin([1, 2])].copy()
        if pbp.empty:
            continue
        pbp["game_id"] = pbp["game_id"].astype(str)
        p1 = pbp[pbp["qtr"] == 1]
        out = p1.groupby("game_id", sort=False)[["home_score", "away_score"]].max().rename(columns={"home_score": "home_1q", "away_score": "away_1q"}).join(
            pbp.groupby("game_id", sort=False)[["home_score", "away_score"]].max().rename(columns={"home_score": "home_1h", "away_score": "away_1h"}), how="inner"
        )
        if out.empty:
            continue
        for lbl, sub, lo, hi, fb in (("1q", p1, 16.0, 36.0, 25.0), ("1h", pbp, 35.0, 68.0, 50.0)):
            hp = sub.loc[sub["offense_team_id"] == sub["home_team_id"]].groupby("game_id", sort=False)["possession_number"].nunique()
            ap = sub.loc[sub["offense_team_id"] == sub["away_team_id"]].groupby("game_id", sort=False)["possession_number"].nunique()
            out[f"poss_{lbl}"] = np.clip(0.5 * (out.index.map(hp).astype(float).fillna(fb) + out.index.map(ap).astype(float).fillna(fb)), lo, hi)

        fg = pbp[pbp["is_field_goal"] == True].copy()  # noqa: E712
        made, sv = fg["is_made_shot"].fillna(False).to_numpy(dtype=bool), fg["score_value"].fillna(0).to_numpy(dtype=np.float64)
        is3_txt = fg["text"].fillna("").str.contains("three point", case=False).to_numpy()
        ax = np.abs(fg["coordinate_x_raw"].fillna(25.0).to_numpy(dtype=np.float64) - 25.0) if "coordinate_x_raw" in fg.columns else np.zeros(len(fg))
        yy = fg["coordinate_y_raw"].fillna(0.0).to_numpy(dtype=np.float64) if "coordinate_y_raw" in fg.columns else np.zeros(len(fg))
        dist = fg["shot_distance"].fillna(0.0).to_numpy(dtype=np.float64) if "shot_distance" in fg.columns else np.zeros(len(fg))
        is3_geo = ((yy <= 9.0) & (ax >= 22.0)) | ((yy > 9.0) & (np.sqrt(ax * ax + yy * yy) >= 23.75)) | (dist >= 24.0)
        pa = fg["points_attempted"].fillna(0).to_numpy(dtype=np.float64) if "points_attempted" in fg.columns else np.zeros(len(fg))
        fg3_1h = fg[np.where(made, made & (sv == 3.0), np.where((pa == 2.0) | (pa == 3.0), pa == 3.0, is3_txt | is3_geo))]
        for lbl, sub in (("1q", fg3_1h[fg3_1h["qtr"] == 1]), ("1h", fg3_1h)):
            ih, ia, mk = sub["team_id"] == sub["home_team_id"], sub["team_id"] == sub["away_team_id"], sub["is_made_shot"] == True  # noqa: E712
            for s_lbl, mask in (("home_fg3a", ih), ("away_fg3a", ia), ("home_fg3m", ih & mk), ("away_fg3m", ia & mk)):
                out[f"{s_lbl}_{lbl}"] = out.index.map(sub.loc[mask].groupby("game_id", sort=False).size()).fillna(0.0).astype(float)

        for per in ("1q", "1h"):
            out[f"home_{per}"], out[f"away_{per}"] = out[f"home_{per}"].astype(float), out[f"away_{per}"].astype(float)
            out[f"margin_{per}"] = out[f"home_{per}"] - out[f"away_{per}"]
            out[f"is_tie_{per}"] = out[f"margin_{per}"] == 0.0
            out[f"home_win_{per}"] = np.where(out[f"margin_{per}"] > 0.0, 1.0, np.where(out[f"margin_{per}"] < 0.0, 0.0, np.nan))
        out["has_pbp_1q_1h"] = True
        frames.append(out.reset_index())
    if not frames:
        return pd.DataFrame(columns=["game_id", "home_1q", "away_1q", "margin_1q", "home_1h", "away_1h", "margin_1h"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["game_id"], keep="last")


def _soft_cap(val: float, cap: float) -> float:
    return val if abs(val) <= cap else (1.0 if val > 0.0 else -1.0) * (cap + 6.0 * math.tanh((abs(val) - cap) / 12.0))


class _ChronologicalFirstHalfEngine:
    """Two-phase strictly PIT (`game_date < d`) Ridge + Early-Start Split engine."""

    def __init__(self, teams: List[str], cfg: FirstHalfConfig) -> None:
        import numpy as np

        self.teams, self.n, self.cfg = sorted(teams), len(teams), cfg
        self.idx = {t: i for i, t in enumerate(self.teams)}
        self.cur_season: Optional[int] = None; self.last_date: Optional[date] = None; self.has_pbp = False
        n, dim = self.n, 2 * self.n + 1
        self.r_keys, self.p_keys = ("1h", "1q", "fl", "f1h", "f1q"), ("1h", "1q", "fl")
        alphas = {"1h": cfg.ridge_alpha_1h, "1q": cfg.ridge_alpha_1q, "fl": cfg.ridge_alpha_full, "f1h": cfg.ridge_alpha_fast_1h, "f1q": cfg.ridge_alpha_fast_1q}
        self.A = {k: np.zeros((dim, dim)) for k in self.r_keys}; self.B = {k: np.zeros((dim, 2)) for k in self.r_keys}
        self.P = {k: np.zeros((dim, 2)) for k in self.p_keys}
        self.P["1h"][-1, :] = 1.6; self.P["1q"][-1, :] = 1.6; self.P["fl"][-1, :] = 2.0
        self.reg = {}
        for k, a in alphas.items():
            rm = np.eye(dim) * a; rm[-1, -1] = cfg.hca_ridge_alpha; self.reg[k] = rm
        self.off = {k: np.zeros((n, 2)) for k in self.r_keys}; self.dfn = {k: np.zeros((n, 2)) for k in self.r_keys}
        self.Ap = {k: np.zeros((n, n)) for k in self.p_keys}; self.bp = {k: np.zeros(n) for k in self.p_keys}
        self.pr_p = {k: np.zeros(n) for k in self.p_keys}; self.pe = {k: np.zeros(n) for k in self.p_keys}
        self.reg_p = np.eye(n) * cfg.pace_ridge_alpha
        self.lg_s = {k: 0.0 for k in ("1h_p", "1h_po", "1q_p", "1q_po", "fl_p", "fl_po", "p1h_s", "p1h_w", "p1q_s", "p1q_w", "pfl_s", "pfl_w", "3m", "3a")}
        self.prev_lg = {"ortg_1h": 112.0, "ortg_1q": 112.0, "ortg_fl": 112.0, "pace_1h": 50.0, "pace_1q": 25.0, "pace_fl": 100.0, "fg3": 0.358}
        self.t_3m, self.t_3a = np.zeros(n), np.zeros(n)
        self.sp_keys = ("h1_fl", "h1_fl_3r", "q1_fl", "q1_fl_3r", "q1_h1")
        self.sp_num, self.sp_wt = {k: np.zeros(n) for k in self.sp_keys}, np.zeros(n)
        self.vol = {"1h": {t: deque(maxlen=30) for t in self.teams}, "1q": {t: deque(maxlen=30) for t in self.teams}}

    def league_baselines(self) -> Dict[str, float]:
        s, p = self.lg_s, self.prev_lg
        return {
            "ortg_1h": (100.0 * s["1h_p"] / s["1h_po"]) if s["1h_po"] >= 500.0 else p["ortg_1h"],
            "ortg_1q": (100.0 * s["1q_p"] / s["1q_po"]) if s["1q_po"] >= 250.0 else p["ortg_1q"],
            "ortg_fl": (100.0 * s["fl_p"] / s["fl_po"]) if s["fl_po"] >= 1000.0 else p["ortg_fl"],
            "pace_1h": (s["p1h_s"] / s["p1h_w"]) if s["p1h_w"] >= 8.0 else p["pace_1h"],
            "pace_1q": (s["p1q_s"] / s["p1q_w"]) if s["p1q_w"] >= 8.0 else p["pace_1q"],
            "pace_fl": (s["pfl_s"] / s["pfl_w"]) if s["pfl_w"] >= 8.0 else p["pace_fl"],
            "fg3": (s["3m"] / s["3a"]) if s["3a"] >= 500.0 else p["fg3"],
        }

    def _solve_all(self) -> None:
        import numpy as np

        n = self.n
        if not self.has_pbp:
            for k in self.r_keys:
                self.off[k].fill(0.0); self.dfn[k].fill(0.0)
            for k in self.p_keys:
                self.pe[k].fill(0.0)
            return
        hca_sol: Dict[str, np.ndarray] = {}
        for k in self.p_keys:
            b = np.linalg.solve(self.A[k] + self.reg[k], self.B[k] + self.reg[k] @ self.P[k])
            self.off[k], self.dfn[k], hca_sol[k] = b[:n] - b[:n].mean(axis=0, keepdims=True), b[n : 2 * n] - b[n : 2 * n].mean(axis=0, keepdims=True), b[-1:]
            bp = np.linalg.solve(self.Ap[k] + self.reg_p, self.bp[k] + self.reg_p @ self.pr_p[k])
            self.pe[k] = bp - float(np.mean(bp))
        for fk, sk in (("f1h", "1h"), ("f1q", "1q")):
            b = np.linalg.solve(self.A[fk] + self.reg[fk], self.B[fk] + self.reg[fk] @ np.vstack([self.off[sk], self.dfn[sk], hca_sol[sk]]))
            self.off[fk], self.dfn[fk] = b[:n] - b[:n].mean(axis=0, keepdims=True), b[n : 2 * n] - b[n : 2 * n].mean(axis=0, keepdims=True)

    def advance_to_date(self, season: int, cur_date: date) -> None:
        cfg, n = self.cfg, self.n
        if self.cur_season is None:
            self.cur_season = season; self._solve_all(); return
        if season > self.cur_season:
            self._solve_all(); self.prev_lg = self.league_baselines()
            if self.has_pbp:
                for k, c, hv in (("1h", cfg.season_carry_1h, 1.6), ("1q", cfg.season_carry_1q, 1.6), ("fl", cfg.season_carry_full, 2.0)):
                    self.P[k][:n], self.P[k][n : 2 * n], self.P[k][-1, :] = c * self.off[k], c * self.dfn[k], hv
                for k in self.p_keys:
                    self.pr_p[k] = cfg.season_carry_pace * self.pe[k]
            for k in self.r_keys: self.A[k].fill(0.0); self.B[k].fill(0.0)
            for k in self.p_keys: self.Ap[k].fill(0.0); self.bp[k].fill(0.0)
            for k in self.lg_s: self.lg_s[k] = 0.0
            self.t_3m *= cfg.team_shoot_season_carry; self.t_3a *= cfg.team_shoot_season_carry
            for k in self.sp_keys: self.sp_num[k] *= cfg.season_carry_split
            self.sp_wt *= cfg.season_carry_split
            for per in ("1h", "1q"):
                for t in self.teams: self.vol[per][t].clear()
            self.cur_season, self.last_date = season, None; self._solve_all(); return
        if self.last_date is not None and (dt := (cur_date - self.last_date).days) > 0:
            gs, gf = math.exp(-math.log(2.0) * float(dt) / cfg.half_life_days), math.exp(-math.log(2.0) * float(dt) / cfg.fast_half_life_days)
            for k in self.p_keys: self.A[k] *= gs; self.B[k] *= gs; self.Ap[k] *= gs; self.bp[k] *= gs
            for k in ("f1h", "f1q"): self.A[k] *= gf; self.B[k] *= gf
            for k in self.lg_s: self.lg_s[k] *= gs
            for k in self.sp_keys: self.sp_num[k] *= gs
            self.sp_wt *= gs
        self._solve_all()

    def team_snapshot(self, tid: str) -> Dict[str, float]:
        import numpy as np

        i, lg, cfg = self.idx[tid], self.league_baselines(), self.cfg
        o1h, d1h, o1q, d1q = self.off["1h"][i], self.dfn["1h"][i], self.off["1q"][i], self.dfn["1q"][i]
        a1h, a1q, afl = float(o1h[0] - d1h[1]), float(o1q[0] - d1q[1]), float(self.off["fl"][i, 0] - self.dfn["fl"][i, 1])
        denom = float(self.sp_wt[i]) + cfg.split_prior_games
        p1h, p1q, pfl = lg["pace_1h"] + float(self.pe["1h"][i]), lg["pace_1q"] + float(self.pe["1q"][i]), lg["pace_fl"] + float(self.pe["fl"][i])
        def _vol(per: str, pr: float) -> float:
            b = self.vol[per][tid]
            return pr if len(b) < 3 else math.sqrt((len(b) * float(np.var(np.fromiter(b, dtype=np.float64), ddof=1)) + 10.0 * pr * pr) / (len(b) + 10.0))
        return {
            "adj_1h_ortg": lg["ortg_1h"] + float(o1h[0]), "adj_1h_drtg": lg["ortg_1h"] + float(d1h[1]),
            "adj_1h_net": a1h, "adj_1h_raw_net": float(o1h[0] - d1h[0]), "adj_1h_3reg_net": float(o1h[1] - d1h[1]), "def_1h_3luck": float(d1h[0] - d1h[1]),
            "adj_1q_ortg": lg["ortg_1q"] + float(o1q[0]), "adj_1q_drtg": lg["ortg_1q"] + float(d1q[1]),
            "adj_1q_net": a1q, "adj_1q_raw_net": float(o1q[0] - d1q[0]), "adj_1q_3reg_net": float(o1q[1] - d1q[1]), "def_1q_3luck": float(d1q[0] - d1q[1]),
            "adj_1h_minus_full_net": a1h - afl, "adj_1q_minus_full_net": a1q - afl, "adj_1q_minus_1h_net": a1q - a1h,
            "first_half_minus_full_net": float(self.sp_num["h1_fl"][i]) / denom, "first_half_minus_full_3reg_net": float(self.sp_num["h1_fl_3r"][i]) / denom,
            "first_qtr_minus_full_net": float(self.sp_num["q1_fl"][i]) / denom, "first_qtr_minus_full_3reg_net": float(self.sp_num["q1_fl_3r"][i]) / denom,
            "first_qtr_minus_1h_net": float(self.sp_num["q1_h1"][i]) / denom,
            "fast_1h_net_delta": float(self.off["f1h"][i, 0] - self.dfn["f1h"][i, 1]) - a1h,
            "fast_1q_net_delta": float(self.off["f1q"][i, 0] - self.dfn["f1q"][i, 1]) - a1q,
            "pace_1h": p1h, "pace_1q": p1q, "pace_1h_minus_full": 2.0 * p1h - pfl,
            "margin_vol_1h": _vol("1h", 11.2), "margin_vol_1q": _vol("1q", 8.4),
        }

    def ingest_date(self, cur_date: date, day_rows: List[Any]) -> None:
        import numpy as np
        from ml.features_pit_helpers import rank1_od_update

        cfg, n, lg = self.cfg, self.n, self.league_baselines()
        lg3, att_p, s = lg["fg3"], cfg.team_3p_prior_att, self.lg_s
        for r in day_rows:
            if not bool(r.has_pbp_1q_1h):
                continue
            ht, at = str(r.home_team), str(r.away_team)
            hi, ai, hca = self.idx[ht], self.idx[at], 0.0 if bool(r.is_neutral) else 1.0
            self.has_pbp = True
            e3h = (float(self.t_3m[hi]) + att_p * lg3) / (float(self.t_3a[hi]) + att_p)
            e3a = (float(self.t_3m[ai]) + att_p * lg3) / (float(self.t_3a[ai]) + att_p)
            def _ortgs(p1: float, p2: float, po: float, cap: float) -> Tuple[float, float]:
                sh = 0.5 * (_soft_cap(p1 - p2, cap) - (p1 - p2))
                return 100.0 * (p1 + sh) / po, 100.0 * (p2 - sh) / po
            p1h, h1h, a1h = float(np.clip(float(r.poss_1h), 35.0, 68.0)), float(r.home_1h), float(r.away_1h)
            p1q, h1q, a1q = float(np.clip(float(r.poss_1q), 16.0, 36.0)), float(r.home_1q), float(r.away_1q)
            pfl, hfl, afl = float(np.clip(0.5 * (float(r.home_poss_est) + float(r.away_poss_est)), 65.0, 145.0)), float(r.home_score), float(r.away_score)
            h1h3, a1h3 = h1h - 3.0 * (float(r.home_fg3m_1h) - float(r.home_fg3a_1h) * e3h), a1h - 3.0 * (float(r.away_fg3m_1h) - float(r.away_fg3a_1h) * e3a)
            h1q3, a1q3 = h1q - 3.0 * (float(r.home_fg3m_1q) - float(r.home_fg3a_1q) * e3h), a1q - 3.0 * (float(r.away_fg3m_1q) - float(r.away_fg3a_1q) * e3a)
            hfl3, afl3 = hfl - 3.0 * (float(r.home_fg3m) - float(r.home_fg3a) * e3h), afl - 3.0 * (float(r.away_fg3m) - float(r.away_fg3a) * e3a)
            for k, fk, hp, ap, hp3, ap3, po, wd, cap in (("1h", "f1h", h1h, a1h, h1h3, a1h3, p1h, 50.0, cfg.margin_cap_1h), ("1q", "f1q", h1q, a1q, h1q3, a1q3, p1q, 25.0, cfg.margin_cap_1q), ("fl", None, hfl, afl, hfl3, afl3, pfl, 100.0, cfg.margin_cap_full)):
                o0h, o0a = _ortgs(hp, ap, po, cap); o1h, o1a = _ortgs(hp3, ap3, po, cap); lgo = lg[f"ortg_{k}"]
                yh, ya = np.array([o0h - lgo, o1h - lgo]), np.array([o0a - lgo, o1a - lgo])
                rank1_od_update(self.A[k], self.B[k], hi, ai, n, hca, po / wd, yh, ya)
                if fk is not None:
                    rank1_od_update(self.A[fk], self.B[fk], hi, ai, n, hca, po / wd, yh, ya)
                yp = po - lg[f"pace_{k}"]; Ap, bp = self.Ap[k], self.bp[k]
                Ap[hi, hi] += 0.25; Ap[ai, ai] += 0.25; Ap[hi, ai] += 0.25; Ap[ai, hi] += 0.25; bp[hi] += 0.5 * yp; bp[ai] += 0.5 * yp
            n1h, n1q, nfl = 100.0 * (h1h - a1h) / p1h, 100.0 * (h1q - a1q) / p1q, 100.0 * (hfl - afl) / pfl
            n1h3, n1q3, nfl3 = 100.0 * (h1h3 - a1h3) / p1h, 100.0 * (h1q3 - a1q3) / p1q, 100.0 * (hfl3 - afl3) / pfl
            for key, dv in (("h1_fl", n1h - nfl), ("h1_fl_3r", n1h3 - nfl3), ("q1_fl", n1q - nfl), ("q1_fl_3r", n1q3 - nfl3), ("q1_h1", n1q - n1h)):
                v = _soft_cap(dv, cfg.split_cap_net); self.sp_num[key][hi] += v; self.sp_num[key][ai] -= v
            self.sp_wt[hi] += 1.0; self.sp_wt[ai] += 1.0
            s["1h_p"] += h1h + a1h; s["1h_po"] += 2.0 * p1h; s["1q_p"] += h1q + a1q; s["1q_po"] += 2.0 * p1q; s["fl_p"] += hfl + afl; s["fl_po"] += 2.0 * pfl
            s["p1h_s"] += p1h; s["p1h_w"] += 1.0; s["p1q_s"] += p1q; s["p1q_w"] += 1.0; s["pfl_s"] += pfl; s["pfl_w"] += 1.0
            h3m, h3a, a3m, a3a = float(r.home_fg3m), float(r.home_fg3a), float(r.away_fg3m), float(r.away_fg3a)
            s["3m"] += h3m + a3m; s["3a"] += h3a + a3a; self.t_3m[hi] += h3m; self.t_3a[hi] += h3a; self.t_3m[ai] += a3m; self.t_3a[ai] += a3a
            if int(r.season_type) == 2:
                self.vol["1h"][ht].append(h1h - a1h); self.vol["1h"][at].append(a1h - h1h)
                self.vol["1q"][ht].append(h1q - a1q); self.vol["1q"][at].append(a1q - h1q)
        self.last_date = cur_date


def _merge_games_and_outcomes(games_df: "pd.DataFrame", outcomes_df: "pd.DataFrame", include_playoffs: bool) -> "pd.DataFrame":
    g = games_df[games_df["season_type"].isin([2, 3] if include_playoffs else [2])].copy()
    g["game_id"], g["game_date"] = g["game_id"].astype(str), g["game_date"].astype(str).str[:10]
    o = outcomes_df.copy(); o["game_id"] = o["game_id"].astype(str)
    m = g.merge(o, on="game_id", how="left"); m["has_pbp_1q_1h"] = m["has_pbp_1q_1h"].fillna(False).astype(bool)
    return m.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def compute_pit_1q_1h_features(
    games_df: "pd.DataFrame", outcomes_df: Optional["pd.DataFrame"] = None, *,
    config: Optional[FirstHalfConfig] = None, target_season_types: Sequence[int] = (2,), raw_dir: Path = RAW_DATA_DIR,
) -> "pd.DataFrame":
    import pandas as pd
    from ml.features_pit_helpers import _parse_iso_date

    cfg = config or FirstHalfConfig()
    out_df = outcomes_df if outcomes_df is not None else extract_pbp_1q_1h_outcomes(raw_dir=raw_dir)
    ordered = _merge_games_and_outcomes(games_df, out_df, include_playoffs=cfg.include_prior_playoffs)
    ordered = ordered[ordered["season"] >= (int(ordered.loc[ordered["has_pbp_1q_1h"], "season"].min()) if ordered["has_pbp_1q_1h"].any() else 2019)].reset_index(drop=True)
    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)))
    engine, target_st, records = _ChronologicalFirstHalfEngine(teams, cfg), set(int(x) for x in target_season_types), []
    for gdate, grp in ordered.groupby("game_date", sort=True):
        date_str = str(gdate)[:10]; cur_date, day_rows = _parse_iso_date(date_str), list(grp.itertuples(index=False))
        engine.advance_to_date(max(int(r.season) for r in day_rows), cur_date)
        for r in day_rows:
            if int(r.season_type) not in target_st:
                continue
            ht, at, ok = str(r.home_team), str(r.away_team), bool(r.has_pbp_1q_1h)
            records.append({
                "game_id": str(r.game_id), "season": int(r.season), "season_type": int(r.season_type), "game_date": date_str,
                "home_team": ht, "away_team": at, "is_neutral": bool(r.is_neutral), "has_pbp_1q_1h": ok,
                "home_1q": float(r.home_1q) if ok else float("nan"), "away_1q": float(r.away_1q) if ok else float("nan"),
                "margin_1q": float(r.margin_1q) if ok else float("nan"), "is_tie_1q": bool(r.is_tie_1q) if ok else False,
                "home_win_1q": float(r.home_win_1q) if ok else float("nan"), "poss_1q": float(r.poss_1q) if ok else float("nan"),
                "home_1h": float(r.home_1h) if ok else float("nan"), "away_1h": float(r.away_1h) if ok else float("nan"),
                "margin_1h": float(r.margin_1h) if ok else float("nan"), "is_tie_1h": bool(r.is_tie_1h) if ok else False,
                "home_win_1h": float(r.home_win_1h) if ok else float("nan"), "poss_1h": float(r.poss_1h) if ok else float("nan"),
                **compute_first_half_matchup_features(engine.team_snapshot(ht), engine.team_snapshot(at), is_neutral=bool(r.is_neutral)),
            })
        engine.ingest_date(cur_date, day_rows)
    return pd.DataFrame(records)


def build_or_load_pit_1q_1h(
    games_df: Optional["pd.DataFrame"] = None, outcomes_df: Optional["pd.DataFrame"] = None, *,
    config: Optional[FirstHalfConfig] = None, cache_path: Optional[Path] = DEFAULT_PIT_1Q_1H_PATH,
    raw_dir: Path = RAW_DATA_DIR, force_rebuild: bool = False,
) -> "pd.DataFrame":
    import pandas as pd

    if (not force_rebuild) and cache_path is not None and cache_path.is_file():
        return pd.read_parquet(cache_path)
    g_df = games_df if games_df is not None else pd.read_parquet(Path(raw_dir) / "canonical_games.parquet")
    df = compute_pit_1q_1h_features(g_df, outcomes_df, config=config, target_season_types=(2,), raw_dir=Path(raw_dir))
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".parquet.tmp"); df.to_parquet(tmp, index=False); tmp.replace(cache_path)
    return df


def export_latest_team_first_half(
    season: int = 2027, raw_dir: Path = RAW_DATA_DIR, *,
    games_df: Optional["pd.DataFrame"] = None, outcomes_df: Optional["pd.DataFrame"] = None,
    as_of_date: Optional[str] = None, config: Optional[FirstHalfConfig] = None,
) -> Dict[str, Any]:
    """Export pure-JSON per-team PIT 1H/1Q scalars for zero-skew live serving."""
    import pandas as pd
    from ml.features_pit_helpers import _parse_iso_date

    cfg, rdir = config or FirstHalfConfig(), Path(raw_dir)
    g_df = games_df if games_df is not None else pd.read_parquet(rdir / "canonical_games.parquet")
    o_df = outcomes_df if outcomes_df is not None else extract_pbp_1q_1h_outcomes(raw_dir=rdir)
    ordered = _merge_games_and_outcomes(g_df, o_df, include_playoffs=cfg.include_prior_playoffs)
    min_s = int(ordered.loc[ordered["has_pbp_1q_1h"], "season"].min()) if ordered["has_pbp_1q_1h"].any() else 2019
    ordered = ordered[(ordered["season"] >= min_s) & (ordered["season"] <= int(season))].copy()
    if as_of_date is not None:
        cut = str(as_of_date)[:10]; ordered = ordered[ordered["game_date"] < cut].copy(); target_d = _parse_iso_date(cut)
    else:
        target_d = _parse_iso_date(str(ordered["game_date"].max()) if not ordered.empty else f"{int(season)}-01-01")
    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)))
    engine = _ChronologicalFirstHalfEngine(teams, cfg)
    for gdate, grp in ordered.groupby("game_date", sort=True):
        cur_d, rows = _parse_iso_date(str(gdate)[:10]), list(grp.itertuples(index=False))
        engine.advance_to_date(max(int(r.season) for r in rows), cur_d); engine.ingest_date(cur_d, rows)
    engine.advance_to_date(int(season), target_d)
    return {
        "schema_version": 1, "season": int(season), "as_of_date": target_d.isoformat(),
        "league_baselines": {k: round(float(v), 6) for k, v in engine.league_baselines().items()},
        "team_keys": list(_ODD_TEAM_KEYS) + ["margin_vol_1h", "margin_vol_1q"],
        "teams": {t: {k: float(v) for k, v in engine.team_snapshot(t).items()} for t in teams},
    }


def compute_period_metrics(
    margin_true: "np.ndarray", probs: "np.ndarray", spread_pred: "np.ndarray", *, bench_log_loss: Optional[float] = None
) -> Dict[str, Any]:
    """Exact sportsbook 1Q/1H metrics: tie-excluded W/N & LogLoss + full-slate MAE/RMSE & tie rate."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    m, p, sp = np.asarray(margin_true, dtype=np.float64), np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6), np.asarray(spread_pred, dtype=np.float64)
    v = ~np.isnan(m); m, p, sp = m[v], p[v], sp[v]; n_tot = int(len(m))
    if n_tot == 0:
        return {"n_games": 0, "n_decided": 0, "n_ties": 0, "tie_rate_pct": 0.0, "wins_correct": 0, "accuracy": 0.0, "accuracy_pct": 0.0, "log_loss": 0.0, "brier": 0.0, "ece": 0.0, "roc_auc": 0.5, "margin_mae": 0.0, "margin_rmse": 0.0}
    dec = m != 0.0; n_dec, n_ties = int(np.sum(dec)), n_tot - int(np.sum(dec))
    y_d, p_d = (m[dec] > 0.0).astype(np.float64), p[dec]
    wins = int(np.sum((p_d >= 0.5) == (y_d >= 0.5)))
    acc = wins / float(n_dec) if n_dec else 0.0
    ll = float(-np.mean(y_d * np.log(p_d) + (1.0 - y_d) * np.log(1.0 - p_d))) if n_dec else 0.0
    brier = float(np.mean((y_d - p_d) ** 2)) if n_dec else 0.0
    auc = float(roc_auc_score(y_d, p_d)) if (n_dec and len(np.unique(y_d)) >= 2) else 0.5
    edges = np.linspace(0.0, 1.0, 11)
    ece = sum((int(np.sum(mk)) / float(n_dec)) * abs(float(np.mean(y_d[mk])) - float(np.mean(p_d[mk]))) for i in range(10) if int(np.sum(mk := (p_d >= edges[i]) & (p_d <= edges[i + 1] if i == 9 else p_d < edges[i + 1]))) > 0) if n_dec else 0.0
    err = m - sp
    out: Dict[str, Any] = {
        "n_games": n_tot, "n_decided": n_dec, "n_ties": n_ties, "tie_rate_pct": round(100.0 * n_ties / n_tot, 3),
        "wins_correct": wins, "accuracy": round(acc, 6), "accuracy_pct": round(100.0 * acc, 3),
        "log_loss": round(ll, 6), "brier": round(brier, 6), "ece": round(float(ece), 6), "roc_auc": round(auc, 6),
        "margin_mae": round(float(np.mean(np.abs(err))), 4), "margin_rmse": round(float(np.sqrt(np.mean(err * err))), 4),
    }
    if bench_log_loss is not None:
        out["delta_ll_vs_bench"] = round(ll - float(bench_log_loss), 6)
    return out


def _fit_period_link_scale(spread_tr: "np.ndarray", margin_tr: "np.ndarray", link: LinkType, init_scale: float) -> float:
    import numpy as np
    from scipy.optimize import minimize
    from ml.regseason_model import _vec_link_cdf

    dec = (~np.isnan(margin_tr)) & (margin_tr != 0.0)
    sp, y = spread_tr[dec], (margin_tr[dec] > 0.0).astype(np.float64)
    if len(y) < 50:
        return max(2.0, float(init_scale))
    def _nll(par: np.ndarray) -> float:
        p = np.clip(_vec_link_cdf(sp / max(1.5, float(par[0])), link), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    return max(1.5, float(minimize(_nll, np.array([max(2.5, float(init_scale))]), method="Nelder-Mead").x[0]))


def fit_period_linear_experts(
    df_all: "pd.DataFrame", added_features: Sequence[str], *, target_col: str, train_end: int, train_start: int = 2019,
    ridge_alpha: float = 800.0, huber_eps: float = 1.5, exp_decay: float = 0.85, recent_cal_yrs: int = 4,
    link: LinkType = "logit", prior_fit: Optional[Dict[str, Any]] = None, prior_scale: float = 0.0,
    include_prior_scale_delta: bool = True, freeze_prior_hca: bool = True,
) -> Dict[str, Any]:
    """Fit E1 Ridge + E2 Huber via Transfer-Prior (or Direct) collapsing to ONE pure-JSON LinearBlock."""
    import numpy as np
    from sklearn.linear_model import HuberRegressor

    tr = df_all[(df_all["season"] >= train_start) & (df_all["season"] <= train_end) & df_all[target_col].notna()].reset_index(drop=True)
    ih, m = tr["is_home"].to_numpy(dtype=np.float64), tr[target_col].to_numpy(dtype=np.float64)
    sw = exp_decay ** (float(train_end) - tr["season"].to_numpy(dtype=np.float64)); sw *= len(tr) / float(np.sum(sw))
    rm = tr["season"].to_numpy() >= (train_end - recent_cal_yrs + 1)
    if int(np.sum(rm)) < 400:
        rm = np.ones(len(tr), dtype=bool)
    use_prior = prior_fit is not None and abs(float(prior_scale)) > 1e-12
    base_feats, add_feats = (list(prior_fit["features"]) if use_prior else []), list(added_features)
    union_feats = list(dict.fromkeys(base_feats + add_feats))
    X_u = tr[union_feats].to_numpy(dtype=np.float64); stds_u = np.maximum(X_u.std(axis=0), 1e-6); u_idx = {f: i for i, f in enumerate(union_feats)}
    w_base_unit, b_prior = np.zeros(len(union_feats), dtype=np.float64), 0.0
    if use_prior and prior_fit is not None:
        for j, f in enumerate(base_feats):
            w_base_unit[u_idx[f]] = float(prior_fit["w_m"][j]) / float(prior_fit["stds"][j])
        b_prior = float(prior_scale) * float(prior_fit["b_m"])
        pr_nh = X_u @ w_base_unit; m_target = m - (float(prior_scale) * pr_nh + b_prior * ih)
    else:
        pr_nh, m_target = np.zeros(len(tr), dtype=np.float64), m

    add_idx = [u_idx[f] for f in add_feats]
    cols = [X_u[:, add_idx] / stds_u[add_idx]] if add_feats else []
    sd_p = max(float(np.std(pr_nh)), 1e-6) if (use_prior and include_prior_scale_delta) else 1.0
    if use_prior and include_prior_scale_delta:
        cols.append((pr_nh / sd_p)[:, None])
    fit_hca = (not use_prior) or (not freeze_prior_hca)
    if fit_hca:
        cols.append(ih[:, None])
    if cols:
        X_aug = np.hstack(cols); pen = np.eye(X_aug.shape[1], dtype=np.float64) * float(ridge_alpha)
        if fit_hca and (not use_prior):
            pen[-1, -1] = 1e-4
        b1 = np.linalg.solve((X_aug * sw[:, None]).T @ X_aug + pen, (X_aug * sw[:, None]).T @ m_target)
        b2 = HuberRegressor(epsilon=float(huber_eps), alpha=max(2.0, float(ridge_alpha) / 20.0), fit_intercept=False, max_iter=600).fit(X_aug, m_target, sample_weight=sw).coef_.copy()
    else:
        b1 = b2 = np.zeros(0, dtype=np.float64)

    def _pack(beta: np.ndarray) -> Dict[str, Any]:
        pos, scale_eff = 0, (float(prior_scale) if use_prior else 0.0)
        w_add_unit = np.zeros(len(union_feats), dtype=np.float64)
        if add_feats:
            for k, ui in enumerate(add_idx):
                w_add_unit[ui] += float(beta[k]) / float(stds_u[ui])
            pos += len(add_feats)
        if use_prior and include_prior_scale_delta:
            scale_eff += float(beta[pos]) / sd_p; pos += 1
        w_m = (scale_eff * w_base_unit + w_add_unit) * stds_u
        b_m = b_prior + (float(beta[pos]) if fit_hca else 0.0)
        sp_r = (X_u[rm] / stds_u) @ w_m + b_m * ih[rm]
        sig_m = float(np.std(m[rm] - sp_r))
        s_opt = _fit_period_link_scale(sp_r, m[rm], link, sig_m)
        return {
            "features": union_feats, "stds": stds_u.copy(), "w_m": w_m, "b_m": b_m, "w_z": w_m / s_opt, "b_z": b_m / s_opt,
            "sigma_margin": sig_m, "link_scale_s": s_opt, "effective_v7_scale": round(scale_eff, 6), "link": link,
            "train_seasons": sorted(int(s) for s in tr["season"].unique()),
        }
    return {"E1_ridge": _pack(b1), "E2_huber": _pack(b2)}


def combine_period_experts(e1: Dict[str, Any], e2: Dict[str, Any], w1: float, w2: float) -> Dict[str, Any]:
    s = max(1e-12, float(w1 + w2)); a1, a2 = float(w1) / s, float(w2) / s
    return {
        "features": list(e1["features"]), "stds": e1["stds"].copy(),
        "w_z": a1 * e1["w_z"] + a2 * e2["w_z"], "b_z": a1 * float(e1["b_z"]) + a2 * float(e2["b_z"]),
        "w_m": a1 * e1["w_m"] + a2 * e2["w_m"], "b_m": a1 * float(e1["b_m"]) + a2 * float(e2["b_m"]),
        "sigma_margin": a1 * float(e1["sigma_margin"]) + a2 * float(e2["sigma_margin"]),
        "link_scale_s": a1 * float(e1["link_scale_s"]) + a2 * float(e2["link_scale_s"]),
        "effective_v7_scale": round(a1 * float(e1.get("effective_v7_scale", 0.0)) + a2 * float(e2.get("effective_v7_scale", 0.0)), 6),
        "link": e1["link"], "train_seasons": list(e1["train_seasons"]),
    }


def build_period_pure_json_artifact(
    fitted: Dict[str, Any], *, model_family: str, market_segment: str, version: str = "1.0.0",
    val_seasons: Sequence[int] = (2025,), holdout_seasons: Sequence[int] = (2026,),
    metadata: Optional[Dict[str, Any]] = None, metrics: Optional[Dict[str, Dict[str, float]]] = None,
) -> ModelArtifact:
    feats = list(fitted["features"]); stds, zeros = [round(float(x), 8) for x in fitted["stds"]], [0.0 for _ in feats]
    art = ModelArtifact(
        kind="nba_regseason_v7", version=version, trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        train_seasons=list(fitted["train_seasons"]), val_seasons=list(val_seasons), holdout_seasons=list(holdout_seasons),
        link=fitted["link"], sigma_margin=round(float(fitted["sigma_margin"]), 4),
        linear=LinearBlock(features=feats, coef=[round(float(x), 8) for x in fitted["w_z"]], mean=zeros, std=stds, intercept=round(float(fitted["b_z"]), 8)),
        margin_linear=LinearBlock(features=feats, coef=[round(float(x), 8) for x in fitted["w_m"]], mean=zeros, std=stds, intercept=round(float(fitted["b_m"]), 8)),
        calibration={"home": CalibrationBlock(temp=1.0, intercept=0.0), "neutral": CalibrationBlock(temp=1.0, intercept=0.0)},
        metrics=dict(metrics or {}),
        metadata={"model_family": model_family, "market_segment": market_segment, "market_spreads_excluded": True, "venue_zero_on_neutral": sorted(VENUE_ZERO_ON_NEUTRAL_1H_1Q), **(metadata or {})},
        sha256=None,
    )
    art.sha256 = compute_artifact_sha256(art)
    return ModelArtifact.model_validate(art.model_dump())


def score_period_dataframe_pure_json(artifact: ModelArtifact, df: "pd.DataFrame") -> Tuple["np.ndarray", "np.ndarray"]:
    import numpy as np

    feats = list(artifact.linear.features)
    vals, neutrals = df[feats].to_numpy(dtype=np.float64), df["is_neutral"].astype(bool).tolist()
    probs, spreads = np.empty(len(df), dtype=np.float64), np.empty(len(df), dtype=np.float64)
    for i in range(len(df)):
        probs[i], spreads[i], _, _, _ = score_period_features(artifact, {feats[j]: float(vals[i, j]) for j in range(len(feats))}, neutral=neutrals[i])
    return probs, spreads
