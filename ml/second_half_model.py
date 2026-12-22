"""Strictly PIT 2H / Halftime Feature Engine, Pure-JSON Runtime & Live Exporter.

Pure-stdlib top-level runtime (ZERO numpy/pandas/scipy/sklearn/lightgbm/xgboost/pickle
imports when loading or scoring `second_half_v1.json`).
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
    import numpy as np; import pandas as pd
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path: sys.path.insert(0, str(REPO_ROOT))
from api.shared.contracts import CalibrationBlock, LinearBlock, LinkType, ModelArtifact
from ml.inference import apply_link, compute_artifact_sha256, load_pure_json_artifact, score_pure_json_artifact

__all__ = [
    "DEFAULT_1H_V2_MODEL_PATH", "DEFAULT_2H_MODEL_PATH", "DEFAULT_PIT_2H_PATH", "HALFTIME_LIVE_ODD_FEATURES",
    "PIT_2H_ODD_FEATURES", "RAW_DATA_DIR", "SECOND_HALF_V1_DECISION_TIERS", "SecondHalfConfig",
    "VENUE_ZERO_ON_NEUTRAL_2H", "build_or_load_pit_2h_halftime", "build_second_half_pure_json_artifact",
    "compute_halftime_live_features", "compute_second_half_matchup_features", "compute_pit_2h_halftime_features",
    "evaluate_second_half_decision_tier", "evaluate_second_half_decision_tiers_on_split", "export_latest_team_second_half",
    "extract_pbp_halftime_and_2h", "load_second_half_artifact", "save_second_half_artifact",
    "score_second_half_artifact", "score_second_half_dataframe_pure_json", "verify_second_half_pure_json_subprocess_isolation",
]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"; DEFAULT_PIT_2H_PATH = RAW_DATA_DIR / "pit_2h_halftime.parquet"
DEFAULT_2H_MODEL_PATH = REPO_ROOT / "data" / "models" / "second_half_v1.json"; DEFAULT_1H_V2_MODEL_PATH = REPO_ROOT / "data" / "models" / "first_half_v2.json"
VENUE_ZERO_ON_NEUTRAL_2H: frozenset[str] = frozenset({"is_home", "hca", "travel_miles", "tz_delta", "altitude_shock", "nat_tv_hca", "west_to_east_tz_jetlag", "east_to_west_tz_jetlag", "home_return_from_roadtrip", "team_eb_hca", "team_eb_hca_strong"})

_ODD_2H_TEAM_KEYS: Tuple[str, ...] = (
    "adj_2h_ortg", "adj_2h_drtg", "adj_2h_net", "adj_2h_raw_net", "adj_2h_3reg_net", "def_2h_3luck",
    "adj_2h_minus_1h_net", "second_half_minus_first_half_net", "second_half_minus_first_half_3reg_net",
    "second_half_minus_full_net", "fast_2h_net_delta", "pace_2h", "pace_2h_minus_1h",
)
PIT_2H_ODD_FEATURES: Tuple[str, ...] = tuple(f"{k}_diff" for k in _ODD_2H_TEAM_KEYS)
_BASELINE_TEAM_KEYS: Tuple[str, ...] = ("pit_fg3_pct", "pit_efg_pct", "pit_tov_per_poss", "pit_1h_pts", "pit_1h_poss")

HALFTIME_LIVE_ODD_FEATURES: Tuple[str, ...] = (
    "margin_1h", "margin_1h_tanh12", "ht_3p_luck_diff", "ht_efg_luck_diff", "ht_tov_luck_diff",
    "ht_fta_diff", "ht_ft_luck_diff", "ht_orb_diff", "ht_pf_diff", "ht_q3_poss_home",
    "ht_xefg_qual_diff", "ht_foul_trouble_diff", "ht_foul_trouble_cnt_diff", "ht_all_foul_trouble_par_diff",
)

SECOND_HALF_V1_DECISION_TIERS: Dict[str, Dict[str, Any]] = {
    "TRUST_80": {"min_conf": 0.78, "require_prior_or_rubber_support": True, "forbid_b2b_trap": True, "max_total_missing_par": 18.0, "description": "2H >= 80% selective trust tier (conf>=0.78, trap-guarded)"},
    "STRONG_74": {"min_conf": 0.70, "forbid_b2b_trap": True, "max_total_missing_par": 18.0, "description": "2H >= 74% selective strong tier (conf>=0.70, trap-guarded)"},
    "LEAN_66": {"min_conf": 0.60, "description": "2H >= 66% selective lean tier (conf>=0.60)"},
}
_XEFG_PRIOR_K, _XEFG_PRIOR_MEAN = 12.0, 1.07


@dataclass(frozen=True)
class SecondHalfConfig:
    ridge_alpha_2h: float = 16.0; ridge_alpha_1h: float = 16.0; ridge_alpha_full: float = 10.0
    ridge_alpha_fast_2h: float = 14.0; hca_ridge_alpha: float = 1.5; pace_ridge_alpha: float = 12.0
    half_life_days: float = 70.0; fast_half_life_days: float = 14.0
    season_carry_2h: float = 0.36; season_carry_1h: float = 0.36; season_carry_full: float = 0.38
    season_carry_pace: float = 0.50; season_carry_split: float = 0.30
    margin_cap_2h: float = 12.0; margin_cap_1h: float = 12.0; margin_cap_full: float = 14.0
    split_cap_net: float = 24.0; split_prior_games: float = 22.0
    team_3p_prior_att: float = 700.0; team_efg_prior_fga: float = 1400.0
    team_tov_prior_poss: float = 1800.0; team_1h_pts_prior_g: float = 16.0
    team_shoot_season_carry: float = 0.45; include_prior_playoffs: bool = True


# ---------------------------------------------------------------------------
# Pure-Stdlib Runtime Loaders, Feature Helpers, Scorer & Isolation Verifier
# ---------------------------------------------------------------------------


def load_second_half_artifact(path: Union[str, Path] = DEFAULT_2H_MODEL_PATH) -> ModelArtifact:
    return load_pure_json_artifact(path, verify_hash=True)


def compute_second_half_matchup_features(
    hs: Mapping[str, float], as_: Mapping[str, float], *, is_neutral: bool = False
) -> Dict[str, float]:
    _ = is_neutral
    out: Dict[str, float] = {f"{k}_diff": float(hs[k]) - float(as_[k]) for k in _ODD_2H_TEAM_KEYS}
    out["pace_2h_sum"] = float(hs["pace_2h"]) + float(as_["pace_2h"])
    out["margin_vol_2h_sum"] = float(hs["margin_vol_2h"]) + float(as_["margin_vol_2h"])
    return out


def compute_halftime_live_features(
    *,
    home_1h: float, away_1h: float, poss_1h: float,
    home_fgm_1h: float, home_fga_1h: float, away_fgm_1h: float, away_fga_1h: float,
    home_fg3m_1h: float, home_fg3a_1h: float, away_fg3m_1h: float, away_fg3a_1h: float,
    home_ftm_1h: float, home_fta_1h: float, away_ftm_1h: float, away_fta_1h: float,
    home_orb_1h: float, away_orb_1h: float, home_tov_1h: float, away_tov_1h: float,
    home_pf_1h: float, away_pf_1h: float, hs: Mapping[str, float], as_: Mapping[str, float],
    q3_poss_home: float = 0.0, ht_xefg_qual_diff: float = 0.0,
    ht_foul_trouble_diff: float = 0.0, ht_foul_trouble_cnt_diff: float = 0.0,
    ht_all_foul_trouble_par_diff: float = 0.0,
) -> Dict[str, float]:
    """Pure-stdlib causal Halftime live boxscore state from Q1+Q2 stats & PIT team baselines."""
    m1h, p1h = float(home_1h) - float(away_1h), max(35.0, min(68.0, float(poss_1h)))
    h_efg = (float(home_fgm_1h) + 0.5 * float(home_fg3m_1h)) / max(1.0, float(home_fga_1h))
    a_efg = (float(away_fgm_1h) + 0.5 * float(away_fg3m_1h)) / max(1.0, float(away_fga_1h))
    return {
        "margin_1h": m1h, "margin_1h_tanh12": math.tanh(m1h / 12.0),
        "ht_3p_luck_diff": (float(home_fg3m_1h) - float(home_fg3a_1h) * float(hs["pit_fg3_pct"])) - (float(away_fg3m_1h) - float(away_fg3a_1h) * float(as_["pit_fg3_pct"])),
        "ht_efg_luck_diff": (h_efg - float(hs["pit_efg_pct"])) - (a_efg - float(as_["pit_efg_pct"])),
        "ht_tov_luck_diff": (float(home_tov_1h) - p1h * float(hs["pit_tov_per_poss"])) - (float(away_tov_1h) - p1h * float(as_["pit_tov_per_poss"])),
        "ht_fta_diff": float(home_fta_1h) - float(away_fta_1h), "ht_ft_luck_diff": (float(home_ftm_1h) - 0.78 * float(home_fta_1h)) - (float(away_ftm_1h) - 0.78 * float(away_fta_1h)),
        "ht_orb_diff": float(home_orb_1h) - float(away_orb_1h), "ht_pf_diff": float(home_pf_1h) - float(away_pf_1h),
        "ht_q3_poss_home": float(q3_poss_home), "ht_xefg_qual_diff": float(ht_xefg_qual_diff),
        "ht_foul_trouble_diff": float(ht_foul_trouble_diff), "ht_foul_trouble_cnt_diff": float(ht_foul_trouble_cnt_diff), "ht_all_foul_trouble_par_diff": float(ht_all_foul_trouble_par_diff),
        "ht_total_pts_pace": (float(home_1h) + float(away_1h)) - (float(hs["pit_1h_pts"]) + float(as_["pit_1h_pts"])),
        "ht_poss_pace": p1h - 0.5 * (float(hs["pit_1h_poss"]) + float(as_["pit_1h_poss"])),
    }


def score_second_half_artifact(
    artifact: ModelArtifact, features: Mapping[str, float], *,
    margin_1h: Optional[float] = None, even_features: Optional[Mapping[str, float]] = None, neutral: bool = False,
) -> Dict[str, Any]:
    """Pure-stdlib runtime evaluator for `second_half_v1.json` (2H Winner/Margin + Halftime Final WP)."""
    fdict: Dict[str, float] = {str(k): (0.0 if (neutral and k in VENUE_ZERO_ON_NEUTRAL_2H) else float(v)) for k, v in features.items()}
    m1h = float(margin_1h) if margin_1h is not None else float(fdict.get("margin_1h", 0.0))
    fdict["margin_1h"], fdict["margin_1h_tanh12"] = m1h, math.tanh(m1h / 12.0)

    z_2h, mu_2h, sigma_2h, _, contribs = score_pure_json_artifact(artifact, fdict, neutral=neutral)
    p_2h = apply_link(z_2h, artifact.link)

    meta = artifact.metadata if isinstance(artifact.metadata, Mapping) else {}
    fg = meta.get("halftime_final_win_spec", {}) if isinstance(meta.get("halftime_final_win_spec"), Mapping) else {}
    fg_link: LinkType = fg.get("link", "probit")
    alpha_fg, beta_fg, gamma_t = float(fg.get("alpha_m1h", 1.0)), float(fg.get("beta_mu2h", 1.0)), float(fg.get("gamma_tanh12", 0.0))
    fg_scale_base = max(1.5, float(fg.get("scale_s", sigma_2h)))

    ev = even_features if even_features is not None else features
    raw_pace = float(ev.get("pace_sum_pit", ev.get("pace_sum", ev.get("pace_2h_sum", 198.0))))
    pace_sum = max(140.0, min(250.0, 2.0 * raw_pace if raw_pace < 130.0 else raw_pace))
    ht_pts_pace = max(-35.0, min(35.0, float(ev.get("ht_total_pts_pace", 0.0))))
    sig_mult = ((pace_sum / 198.0) ** float(fg.get("pace_power", 0.0))) * max(
        0.70, 1.0 + float(fg.get("c_abs_m1h", 0.0)) * (abs(m1h) / 15.0) + float(fg.get("c_ht_pace", 0.0)) * (ht_pts_pace / 15.0)
    )
    fg_scale = max(1.5, fg_scale_base * sig_mult)
    z_final = (alpha_fg * m1h + beta_fg * mu_2h + gamma_t * math.tanh(m1h / 12.0)) / fg_scale
    p_final = apply_link(z_final, fg_link)
    return {
        "win_prob_2h_home": p_2h, "win_prob_2h_away": 1.0 - p_2h, "fair_margin_2h_home": mu_2h,
        "sigma_2h": sigma_2h, "z_2h": z_2h, "win_prob_final_home": p_final, "win_prob_final_away": 1.0 - p_final,
        "expected_final_margin": m1h + mu_2h, "sigma_final": fg_scale, "z_final": z_final, "contribs_2h": contribs,
    }


def evaluate_second_half_decision_tier(
    win_prob_2h_home: float, *, tier_rules: Mapping[str, Mapping[str, Any]],
    prior_mu_home: float = 0.0, margin_1h: float = 0.0, b2b_diff: float = 0.0, total_missing_par: float = 0.0,
) -> Dict[str, Any]:
    """Pure-stdlib 2H high-conviction decision tier evaluator (TRUST_80 / STRONG_74 / LEAN_66 / PASS)."""
    p = max(1e-6, min(1.0 - 1e-6, float(win_prob_2h_home)))
    pick_home = p >= 0.5
    sgn, conf = (1.0 if pick_home else -1.0), (p if pick_home else 1.0 - p)
    pr_ok, rb_ok = (sgn * float(prior_mu_home)) >= 0.0, (sgn * (-float(margin_1h))) >= 0.0
    b2b_trap, miss_par = (sgn * float(b2b_diff)) > 0.5, max(0.0, float(total_missing_par))
    matched, downgrades = "PASS", []
    for tname in ("TRUST_80", "STRONG_74", "LEAN_66"):
        spec = tier_rules.get(tname)
        if not spec or conf < float(spec.get("min_conf", 1.0)):
            continue
        rs = [r for cond, r in (
            (spec.get("require_prior_agree", False) and not pr_ok, "prior_disagrees"),
            (spec.get("require_prior_or_rubber_support", False) and not (pr_ok or rb_ok), "no_prior_or_rubber_support"),
            (spec.get("forbid_b2b_trap", False) and b2b_trap, "b2b_trap"),
            (spec.get("max_total_missing_par") is not None and miss_par > float(spec["max_total_missing_par"]), "injury_chaos_trap"),
        ) if cond]
        if not rs:
            matched = tname; break
        downgrades.extend(t for r in rs if (t := f"{tname}:{r}") not in downgrades)
    return {
        "tier": matched, "pick_side": "home" if pick_home else "away", "win_prob_pick": round(conf, 6),
        "guards": {"prior_agrees": bool(pr_ok), "rubber_agrees": bool(rb_ok), "b2b_trap": bool(b2b_trap), "injury_chaos_trap": bool(miss_par > 18.0)},
        "downgrade_reasons": downgrades,
    }


def evaluate_second_half_decision_tiers_on_split(
    margin_2h_true: Sequence[float], probs_2h: Sequence[float], *, tier_rules: Mapping[str, Mapping[str, Any]],
    prior_mu_home: Sequence[float], margin_1h: Sequence[float], b2b_diff: Sequence[float], total_missing_par: Sequence[float],
) -> Dict[str, Any]:
    tiers, cors, n_ties = [], [], 0
    for i in range(len(margin_2h_true)):
        m = float(margin_2h_true[i])
        if math.isnan(m): continue
        if m == 0.0: n_ties += 1; continue
        ev = evaluate_second_half_decision_tier(
            float(probs_2h[i]), tier_rules=tier_rules, prior_mu_home=float(prior_mu_home[i]),
            margin_1h=float(margin_1h[i]), b2b_diff=float(b2b_diff[i]), total_missing_par=float(total_missing_par[i]),
        )
        tiers.append(ev["tier"]); cors.append(1 if ((ev["pick_side"] == "home") == (m > 0.0)) else 0)
    n_dec = len(tiers)
    def _st(ok: set[str]) -> Dict[str, Any]:
        w = sum(cors[k] for k, t in enumerate(tiers) if t in ok)
        cnt = sum(1 for t in tiers if t in ok)
        return {"wins": w, "n_decided": cnt, "coverage_pct": round(100.0 * cnt / n_dec, 2) if n_dec else 0.0, "accuracy_pct": round(100.0 * w / cnt, 2) if cnt else 0.0}
    return {"n_decided": n_dec, "n_ties_pushed": n_ties, "TRUST_80": _st({"TRUST_80"}), "STRONG_74_plus": _st({"TRUST_80", "STRONG_74"}), "LEAN_66_plus": _st({"TRUST_80", "STRONG_74", "LEAN_66"}), "ALL": _st({"TRUST_80", "STRONG_74", "LEAN_66", "PASS"})}


def save_second_half_artifact(artifact: ModelArtifact, dest: Union[str, Path]) -> Path:
    stamped = artifact.model_copy(update={"sha256": compute_artifact_sha256(artifact)})
    path = Path(dest); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp"); tmp.write_text(json.dumps(stamped.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"); tmp.replace(path)
    return path


def build_second_half_pure_json_artifact(
    fitted: Dict[str, Any], *, model_family: str = "nba_second_half_v1", market_segment: str = "2H",
    version: str = "1.0.0", val_seasons: Sequence[int] = (2025,), holdout_seasons: Sequence[int] = (2026,),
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
        metadata={"model_family": model_family, "market_segment": market_segment, "market_spreads_excluded": True, "venue_zero_on_neutral": sorted(VENUE_ZERO_ON_NEUTRAL_2H), **(metadata or {})},
        sha256=None,
    )
    art.sha256 = compute_artifact_sha256(art)
    return ModelArtifact.model_validate(art.model_dump())


def verify_second_half_pure_json_subprocess_isolation(artifact_paths: Sequence[Union[str, Path]]) -> Dict[str, Any]:
    """Fresh subprocess proving ZERO ML/numpy/scipy/pandas/pickle imports for 2H scoring."""
    paths_str = [str(Path(p)) for p in artifact_paths if Path(p).is_file()]
    if not paths_str:
        return {"passed": True, "checked_paths": [], "banned_imports_count": 0}
    code = (
        f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from ml.inference import verify_artifact_sha256\n"
        "from ml.second_half_model import VENUE_ZERO_ON_NEUTRAL_2H, load_second_half_artifact, score_second_half_artifact, evaluate_second_half_decision_tier\n"
        f"for p in {paths_str!r}:\n"
        "    art = load_second_half_artifact(p); assert verify_artifact_sha256(art)\n"
        "    f_ab = {k: (0.0 if k in VENUE_ZERO_ON_NEUTRAL_2H else (0.31 if i % 2 == 0 else -0.22)) for i, k in enumerate(art.linear.features)}\n"
        "    f_ab['margin_1h'] = 7.0\n"
        "    f_ba = {k: (0.0 if k in VENUE_ZERO_ON_NEUTRAL_2H else -v) for k, v in f_ab.items()}\n"
        "    ev = {'pace_2h_sum': 101.0, 'ht_total_pts_pace': 6.5}\n"
        "    o1, o2 = score_second_half_artifact(art, f_ab, even_features=ev, neutral=True), score_second_half_artifact(art, f_ba, even_features=ev, neutral=True)\n"
        "    assert abs((o1['win_prob_2h_home'] + o2['win_prob_2h_home']) - 1.0) <= 1e-12 and abs(o1['fair_margin_2h_home'] + o2['fair_margin_2h_home']) <= 1e-12 and abs(o1['z_2h'] + o2['z_2h']) <= 1e-12\n"
        "    assert abs((o1['win_prob_final_home'] + o2['win_prob_final_home']) - 1.0) <= 1e-12 and abs(o1['expected_final_margin'] + o2['expected_final_margin']) <= 1e-12 and abs(o1['sigma_final'] - o2['sigma_final']) <= 1e-12\n"
        "    if isinstance(art.metadata.get('decision_tiers'), dict):\n"
        "        assert evaluate_second_half_decision_tier(o1['win_prob_2h_home'], tier_rules=art.metadata['decision_tiers'])['tier'] in ('TRUST_80', 'STRONG_74', 'LEAN_66', 'PASS')\n"
        "loaded = [m for m in ('numpy', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle', 'pandas', 'pyarrow') if m in sys.modules]\n"
        "assert not loaded, f'Forbidden imports: {loaded}'; print('ISOLATED_PURE_JSON_2H_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    return {"passed": proc.returncode == 0 and ("ISOLATED_PURE_JSON_2H_OK" in proc.stdout), "checked_paths": paths_str, "banned_imports_count": 0 if proc.returncode == 0 else -1, "stderr": proc.stderr.strip() if proc.returncode != 0 else ""}


def score_second_half_dataframe_pure_json(
    artifact: ModelArtifact, df: "pd.DataFrame"
) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray", "np.ndarray"]:
    import numpy as np

    feats = list(artifact.linear.features)
    vals, m1h_arr = df[feats].to_numpy(dtype=np.float64), df["margin_1h"].to_numpy(dtype=np.float64)
    neutrals = df["is_neutral"].astype(bool).tolist()
    p_sum = df["pace_sum_pit"].to_numpy(dtype=np.float64) if "pace_sum_pit" in df.columns else (2.0 * df["pace_2h_sum"].to_numpy(dtype=np.float64) if "pace_2h_sum" in df.columns else np.full(len(df), 198.0))
    ht_pace = df["ht_total_pts_pace"].to_numpy(dtype=np.float64) if "ht_total_pts_pace" in df.columns else np.zeros(len(df))
    n = len(df)
    p_2h, mu_2h, p_fg, exp_fg = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        out = score_second_half_artifact(
            artifact, {feats[j]: float(vals[i, j]) for j in range(len(feats))},
            margin_1h=float(m1h_arr[i]), even_features={"pace_sum_pit": float(p_sum[i]), "ht_total_pts_pace": float(ht_pace[i])}, neutral=neutrals[i],
        )
        p_2h[i], mu_2h[i], p_fg[i], exp_fg[i] = out["win_prob_2h_home"], out["fair_margin_2h_home"], out["win_prob_final_home"], out["expected_final_margin"]
    return p_2h, mu_2h, p_fg, exp_fg


# ---------------------------------------------------------------------------
# Strictly Causal PBP Halftime Live Boxscore + 2H Outcomes Extraction
# ---------------------------------------------------------------------------


def _classify_shots_3p_and_zone(df: "pd.DataFrame") -> Tuple["np.ndarray", "np.ndarray"]:
    import numpy as np

    is_fg, made = df["is_field_goal"].fillna(False).to_numpy(dtype=bool), df["is_made_shot"].fillna(False).to_numpy(dtype=bool)
    sv = df["score_value"].fillna(0).to_numpy(dtype=np.float64)
    pa = df["points_attempted"].to_numpy(dtype=np.float64) if "points_attempted" in df.columns else np.full(len(df), np.nan)
    has_pa = np.isfinite(pa) & ((pa == 2.0) | (pa == 3.0))
    txt3 = df["text"].fillna("").str.contains("three point|3-pt|3pt", case=False).to_numpy() | df["type_text"].fillna("").str.contains("Three Point|3pt", case=False).to_numpy()
    dist = df["shot_distance"].fillna(-1.0).to_numpy(dtype=np.float64)
    xr, yr = df["coordinate_x_raw"].fillna(25.0).to_numpy(dtype=np.float64), df["coordinate_y_raw"].fillna(0.0).to_numpy(dtype=np.float64)
    geom3 = (dist >= 24.0) | ((np.abs(xr - 25.0) >= 21.5) & (yr <= 10.5) & (dist >= 22.0))
    is_3 = is_fg & np.where(has_pa, pa == 3.0, np.where(made & (sv == 3.0), True, np.where(made & (sv == 2.0), False, txt3 | geom3)))
    is_c3 = is_3 & (np.abs(xr - 25.0) >= 21.0) & (yr <= 10.5)
    is_heave = is_3 & (df["is_end_period_heave"].fillna(False).to_numpy(dtype=bool) | (dist >= 38.0))
    z_sp = np.where(is_3, np.where(is_heave, 8, np.where(is_c3, 5, np.where(dist <= 27.0, 6, 7))), np.where(dist <= 3.0, 0, np.where(dist <= 6.0, 1, np.where(dist <= 10.0, 2, np.where(dist <= 16.0, 3, 4))))).astype(np.int8)
    return is_3, z_sp


def extract_pbp_halftime_and_2h(
    raw_dir: Path = RAW_DATA_DIR, seasons: Optional[Sequence[int]] = None
) -> Tuple["pd.DataFrame", Dict[str, List[Tuple[bool, str, int]]]]:
    """Extract strictly-causal 1H live boxscore (Q1+Q2 ONLY) + 2H outcomes + 1H player fouls."""
    import numpy as np, pandas as pd, pyarrow.parquet as pq

    rdir = Path(raw_dir)
    pbp_files = sorted(rdir.glob("*/play_by_play_*.parquet")) if seasons is None else [
        p for s in sorted(set(int(x) for x in seasons)) if (p := rdir / str(s) / f"play_by_play_{s}.parquet").is_file()
    ]
    base_cols = [
        "game_id", "qtr", "home_score", "away_score", "start_quarter_seconds_remaining",
        "possession_number", "offense_team_id", "home_team_id", "away_team_id", "team_id",
        "is_field_goal", "is_made_shot", "score_value", "shot_distance",
        "coordinate_x_raw", "coordinate_y_raw", "is_end_period_heave", "text", "type_text",
        "is_free_throw", "is_offensive_rebound", "is_turnover", "is_foul", "is_technical", "foul_player_id",
    ]
    season_files = [(int(p.parent.name), p) for p in pbp_files]
    pts_by_s: Dict[int, np.ndarray] = {}; cnt_by_s: Dict[int, np.ndarray] = {}
    z_cols = ["is_field_goal", "is_made_shot", "score_value", "shot_distance", "coordinate_x_raw", "coordinate_y_raw", "is_end_period_heave", "text", "type_text"]
    for s_yr, path in season_files:
        avail = set(pq.ParquetFile(path).schema_arrow.names)
        fg_df = pd.read_parquet(path, columns=[c for c in z_cols + ["points_attempted"] if c in avail])
        fg_df = fg_df[fg_df["is_field_goal"].fillna(False)].reset_index(drop=True)
        is_3, z_sp = _classify_shots_3p_and_zone(fg_df)
        pts = np.where(fg_df["is_made_shot"].fillna(False).to_numpy(bool), np.where(is_3, 3.0, 2.0), 0.0)
        pts_by_s[s_yr], cnt_by_s[s_yr] = np.bincount(z_sp, weights=pts, minlength=9), np.bincount(z_sp, minlength=9).astype(float)

    all_s, default_tab = sorted(cnt_by_s.keys()), np.array([1.325, 0.845, 0.845, 0.865, 0.815, 1.155, 1.070, 0.995, 0.125])
    tab_pit = {s: (sum(pts_by_s[p] for p in prev) / np.maximum(1.0, sum(cnt_by_s[p] for p in prev))) if (prev := [x for x in all_s if x < s]) else default_tab for s in all_s}

    frames: List[pd.DataFrame] = []
    ht_player_fouls: Dict[str, List[Tuple[bool, str, int]]] = {}
    for s_yr, path in season_files:
        avail = set(pq.ParquetFile(path).schema_arrow.names)
        pbp = pd.read_parquet(path, columns=[c for c in base_cols + ["points_attempted"] if c in avail])
        if pbp.empty:
            continue
        pbp["game_id"] = pbp["game_id"].astype(str)
        qtr = pbp["qtr"].to_numpy(dtype=np.int32)
        p1h, p2h_reg, p2h_all = pbp[qtr <= 2].copy(), pbp[(qtr == 3) | (qtr == 4)], pbp[qtr >= 3]
        if p1h.empty:
            continue
        out = p1h.groupby("game_id", sort=False)[["home_score", "away_score"]].max().rename(columns={"home_score": "home_1h", "away_score": "away_1h"}).join(
            pbp[qtr <= 4].groupby("game_id", sort=False)[["home_score", "away_score"]].max().rename(columns={"home_score": "home_q4", "away_score": "away_q4"}), how="inner",
        )
        out["max_qtr"] = pbp.groupby("game_id", sort=False)["qtr"].max().reindex(out.index).fillna(4).astype(int)
        out["is_ot"] = out["max_qtr"] > 4
        for lbl, sub, lo, hi, fb in (("1h", p1h, 35.0, 68.0, 50.0), ("2h_reg", p2h_reg, 35.0, 68.0, 50.0), ("2h_incl_ot", p2h_all, 35.0, 82.0, 50.0)):
            hp = sub.loc[sub["offense_team_id"] == sub["home_team_id"]].groupby("game_id", sort=False)["possession_number"].nunique()
            ap = sub.loc[sub["offense_team_id"] == sub["away_team_id"]].groupby("game_id", sort=False)["possession_number"].nunique()
            out[f"poss_{lbl}"] = np.clip(0.5 * (hp.reindex(out.index).astype(float).fillna(fb) + ap.reindex(out.index).astype(float).fillna(fb)), lo, hi)

        tid, htid, atid = p1h["team_id"].fillna(-1).to_numpy(float), p1h["home_team_id"].fillna(-2).to_numpy(float), p1h["away_team_id"].fillna(-3).to_numpy(float)
        ih, ia = (tid == htid), (tid == atid)
        is_fg, is_mk, sv = p1h["is_field_goal"].fillna(False).to_numpy(bool), p1h["is_made_shot"].fillna(False).to_numpy(bool), p1h["score_value"].fillna(0).to_numpy(float)
        is_3, z_sp = _classify_shots_3p_and_zone(p1h)
        is_ft = p1h["is_free_throw"].fillna(False).to_numpy(bool); is_ftm = is_ft & (sv >= 1.0)
        is_orb, is_tov = p1h["is_offensive_rebound"].fillna(False).to_numpy(bool), p1h["is_turnover"].fillna(False).to_numpy(bool)
        is_foul, is_tech = p1h["is_foul"].fillna(False).to_numpy(bool), p1h["is_technical"].fillna(False).to_numpy(bool)
        is_pf, xpts = is_foul & (~is_tech), np.where(is_fg, tab_pit[s_yr][z_sp], 0.0)
        stat_df = pd.DataFrame({
            "game_id": p1h["game_id"].to_numpy(),
            "home_fga_1h": (is_fg & ih).astype(float), "home_fgm_1h": (is_fg & is_mk & ih).astype(float), "away_fga_1h": (is_fg & ia).astype(float), "away_fgm_1h": (is_fg & is_mk & ia).astype(float),
            "home_fg3a_1h": (is_3 & ih).astype(float), "home_fg3m_1h": (is_3 & is_mk & ih).astype(float), "away_fg3a_1h": (is_3 & ia).astype(float), "away_fg3m_1h": (is_3 & is_mk & ia).astype(float),
            "home_fta_1h": (is_ft & ih).astype(float), "home_ftm_1h": (is_ftm & ih).astype(float), "away_fta_1h": (is_ft & ia).astype(float), "away_ftm_1h": (is_ftm & ia).astype(float),
            "home_orb_1h": (is_orb & ih).astype(float), "away_orb_1h": (is_orb & ia).astype(float), "home_tov_1h": (is_tov & ih).astype(float), "away_tov_1h": (is_tov & ia).astype(float),
            "home_pf_1h": (is_pf & ih).astype(float), "away_pf_1h": (is_pf & ia).astype(float), "home_all_foul_1h": (is_foul & ih).astype(float), "away_all_foul_1h": (is_foul & ia).astype(float),
            "home_xpts_1h": np.where(ih, xpts, 0.0), "away_xpts_1h": np.where(ia, xpts, 0.0),
        })
        out = out.join(stat_df.groupby("game_id", sort=False).sum(), how="left")
        out["ht_xefg_qual_diff"] = np.clip(10.0 * ((out["home_xpts_1h"] + _XEFG_PRIOR_K * _XEFG_PRIOR_MEAN) / (out["home_fga_1h"] + _XEFG_PRIOR_K) - (out["away_xpts_1h"] + _XEFG_PRIOR_K * _XEFG_PRIOR_MEAN) / (out["away_fga_1h"] + _XEFG_PRIOR_K)), -4.0, 4.0)

        p_q1 = p1h[p1h["qtr"] == 1]
        off1, h1, a1 = p_q1["offense_team_id"].fillna(-1).to_numpy(float), p_q1["home_team_id"].fillna(-2).to_numpy(float), p_q1["away_team_id"].fillna(-3).to_numpy(float)
        sgn_o1 = np.where(off1 == h1, 1.0, np.where(off1 == a1, -1.0, 0.0))
        tip_win = pd.Series(sgn_o1, index=p_q1["game_id"].to_numpy())[sgn_o1 != 0.0].groupby(level=0, sort=False).first()
        out["q3_poss_home"] = -tip_win.reindex(out.index).fillna(0.0).astype(float)

        q2_4m = p1h[(p1h["qtr"] == 1) | ((p1h["qtr"] == 2) & (p1h["start_quarter_seconds_remaining"].fillna(0.0) >= 240.0))]
        sd_4m = q2_4m.groupby("game_id", sort=False)[["home_score", "away_score"]].last()
        h4m, a4m = sd_4m["home_score"].reindex(out.index).fillna(out["home_1h"]), sd_4m["away_score"].reindex(out.index).fillna(out["away_1h"])
        out["ht_run_4m_diff"] = np.clip((out["home_1h"] - out["away_1h"]) - (h4m - a4m), -20.0, 20.0)

        if not p2h_all.empty:
            fg2 = p2h_all[p2h_all["is_field_goal"].fillna(False)].copy()
            fg3_2 = fg2[_classify_shots_3p_and_zone(fg2)[0]]
            ih2, ia2, mk2 = fg3_2["team_id"] == fg3_2["home_team_id"], fg3_2["team_id"] == fg3_2["away_team_id"], fg3_2["is_made_shot"].fillna(False)
            for lbl, msk in (("home_fg3a_2h", ih2), ("away_fg3a_2h", ia2), ("home_fg3m_2h", ih2 & mk2), ("away_fg3m_2h", ia2 & mk2)):
                out[lbl] = fg3_2.loc[msk].groupby("game_id", sort=False).size().reindex(out.index).fillna(0.0).astype(float)
        else:
            for lbl in ("home_fg3a_2h", "away_fg3a_2h", "home_fg3m_2h", "away_fg3m_2h"):
                out[lbl] = 0.0

        fmask = is_pf & p1h["foul_player_id"].notna() & (ih | ia)
        if fmask.any():
            fcnt = pd.DataFrame({"game_id": p1h["game_id"].to_numpy()[fmask], "is_home": ih[fmask], "pid": p1h["foul_player_id"].to_numpy()[fmask].astype(np.int64).astype(str)}).groupby(["game_id", "is_home", "pid"], sort=False).size()
            for (gid_s, ih_b, pid_s), cnt_v in fcnt[fcnt >= 3].items():
                ht_player_fouls.setdefault(str(gid_s), []).append((bool(ih_b), str(pid_s), int(cnt_v)))

        out["home_1h"], out["away_1h"] = out["home_1h"].astype(float), out["away_1h"].astype(float)
        out["home_q4"], out["away_q4"] = out["home_q4"].astype(float), out["away_q4"].astype(float)
        out["margin_1h"] = out["home_1h"] - out["away_1h"]
        out["home_2h_reg"], out["away_2h_reg"] = out["home_q4"] - out["home_1h"], out["away_q4"] - out["away_1h"]
        out["margin_2h_reg"], out["has_pbp_2h"] = out["home_2h_reg"] - out["away_2h_reg"], True
        frames.append(out.reset_index())

    if not frames:
        return pd.DataFrame(columns=["game_id", "home_1h", "away_1h", "margin_1h", "margin_2h_reg", "has_pbp_2h"]), {}
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["game_id"], keep="last"), ht_player_fouls


# ---------------------------------------------------------------------------
# Strictly PIT (`game_date < d`) Chronological 2H Efficiency & Star-PAR Engine
# ---------------------------------------------------------------------------


def _soft_cap(val: float, cap: float) -> float:
    return val if abs(val) <= cap else (1.0 if val > 0.0 else -1.0) * (cap + 6.0 * math.tanh((abs(val) - cap) / 12.0))


class _ChronologicalSecondHalfEngine:
    """Two-phase strictly PIT (`game_date < d`) 2H Ridge + Coaching-Split + Star-PAR Engine."""

    def __init__(self, teams: List[str], cfg: SecondHalfConfig) -> None:
        import numpy as np

        self.teams, self.n, self.cfg = sorted(teams), len(teams), cfg
        self.idx = {t: i for i, t in enumerate(self.teams)}
        self.cur_season: Optional[int] = None; self.last_date: Optional[date] = None; self.has_pbp = False
        n, dim = self.n, 2 * self.n + 1
        self.r_keys, self.p_keys = ("2h", "1h", "fl", "f2h"), ("2h", "1h", "fl")
        alphas = {"2h": cfg.ridge_alpha_2h, "1h": cfg.ridge_alpha_1h, "fl": cfg.ridge_alpha_full, "f2h": cfg.ridge_alpha_fast_2h}
        self.A = {k: np.zeros((dim, dim)) for k in self.r_keys}; self.B = {k: np.zeros((dim, 2)) for k in self.r_keys}
        self.P = {k: np.zeros((dim, 2)) for k in self.p_keys}
        self.P["2h"][-1, :] = 1.1; self.P["1h"][-1, :] = 1.6; self.P["fl"][-1, :] = 2.0
        self.reg = {}
        for k, a in alphas.items():
            rm = np.eye(dim) * a; rm[-1, -1] = cfg.hca_ridge_alpha; self.reg[k] = rm
        self.off = {k: np.zeros((n, 2)) for k in self.r_keys}; self.dfn = {k: np.zeros((n, 2)) for k in self.r_keys}
        self.Ap = {k: np.zeros((n, n)) for k in self.p_keys}; self.bp = {k: np.zeros(n) for k in self.p_keys}
        self.pr_p = {k: np.zeros(n) for k in self.p_keys}; self.pe = {k: np.zeros(n) for k in self.p_keys}
        self.reg_p = np.eye(n) * cfg.pace_ridge_alpha
        self.lg_s = {k: 0.0 for k in ("2h_p", "2h_po", "1h_p", "1h_po", "fl_p", "fl_po", "p2h_s", "p2h_w", "p1h_s", "p1h_w", "pfl_s", "pfl_w", "3m", "3a", "efg_n", "fga", "tov", "tpos", "h1pts", "h1g")}
        self.prev_lg = {"ortg_2h": 112.0, "ortg_1h": 112.0, "ortg_fl": 112.0, "pace_2h": 50.0, "pace_1h": 50.0, "pace_fl": 100.0, "fg3": 0.358, "efg": 0.535, "tov_r": 0.138, "pts_1h": 56.0}
        self.t_3m, self.t_3a, self.t_efgn, self.t_fga = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        self.t_tov, self.t_tpos, self.t_1hpts, self.t_1hg = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        self.sp_keys = ("h2_h1", "h2_h1_3r", "h2_fl")
        self.sp_num, self.sp_wt = {k: np.zeros(n) for k in self.sp_keys}, np.zeros(n)
        self.vol_2h: Dict[str, Deque[float]] = {t: deque(maxlen=30) for t in self.teams}
        self.pl_min: Dict[str, float] = {}; self.pl_raw: Dict[str, float] = {}; self.pl_gp: Dict[str, float] = {}
        self.pl_team: Dict[str, str] = {}; self.team_pl_min: Dict[str, Dict[str, float]] = {t: {} for t in self.teams}
        self.lg_p_raw = self.lg_p_min = 0.0

    def league_baselines(self) -> Dict[str, float]:
        s, p = self.lg_s, self.prev_lg
        return {
            "ortg_2h": (100.0 * s["2h_p"] / s["2h_po"]) if s["2h_po"] >= 500.0 else p["ortg_2h"], "ortg_1h": (100.0 * s["1h_p"] / s["1h_po"]) if s["1h_po"] >= 500.0 else p["ortg_1h"], "ortg_fl": (100.0 * s["fl_p"] / s["fl_po"]) if s["fl_po"] >= 1000.0 else p["ortg_fl"],
            "pace_2h": (s["p2h_s"] / s["p2h_w"]) if s["p2h_w"] >= 8.0 else p["pace_2h"], "pace_1h": (s["p1h_s"] / s["p1h_w"]) if s["p1h_w"] >= 8.0 else p["pace_1h"], "pace_fl": (s["pfl_s"] / s["pfl_w"]) if s["pfl_w"] >= 8.0 else p["pace_fl"],
            "fg3": (s["3m"] / s["3a"]) if s["3a"] >= 500.0 else p["fg3"], "efg": (s["efg_n"] / s["fga"]) if s["fga"] >= 1000.0 else p["efg"],
            "tov_r": (s["tov"] / s["tpos"]) if s["tpos"] >= 1000.0 else p["tov_r"], "pts_1h": (s["h1pts"] / s["h1g"]) if s["h1g"] >= 16.0 else p["pts_1h"],
        }

    def _solve_all(self) -> None:
        import numpy as np

        n = self.n
        if not self.has_pbp:
            for k in self.r_keys: self.off[k].fill(0.0); self.dfn[k].fill(0.0)
            for k in self.p_keys: self.pe[k].fill(0.0)
            return
        hca_sol: Dict[str, np.ndarray] = {}
        for k in self.p_keys:
            b = np.linalg.solve(self.A[k] + self.reg[k], self.B[k] + self.reg[k] @ self.P[k])
            self.off[k], self.dfn[k], hca_sol[k] = b[:n] - b[:n].mean(axis=0, keepdims=True), b[n : 2 * n] - b[n : 2 * n].mean(axis=0, keepdims=True), b[-1:]
            bp = np.linalg.solve(self.Ap[k] + self.reg_p, self.bp[k] + self.reg_p @ self.pr_p[k])
            self.pe[k] = bp - float(np.mean(bp))
        bf = np.linalg.solve(self.A["f2h"] + self.reg["f2h"], self.B["f2h"] + self.reg["f2h"] @ np.vstack([self.off["2h"], self.dfn["2h"], hca_sol["2h"]]))
        self.off["f2h"], self.dfn["f2h"] = bf[:n] - bf[:n].mean(axis=0, keepdims=True), bf[n : 2 * n] - bf[n : 2 * n].mean(axis=0, keepdims=True)

    def advance_to_date(self, season: int, cur_date: date) -> None:
        cfg, n = self.cfg, self.n
        if self.cur_season is None:
            self.cur_season = season; self._solve_all(); return
        if season > self.cur_season:
            self._solve_all(); self.prev_lg = self.league_baselines()
            if self.has_pbp:
                for k, c, hv in (("2h", cfg.season_carry_2h, 1.1), ("1h", cfg.season_carry_1h, 1.6), ("fl", cfg.season_carry_full, 2.0)):
                    self.P[k][:n], self.P[k][n : 2 * n], self.P[k][-1, :] = c * self.off[k], c * self.dfn[k], hv
                for k in self.p_keys: self.pr_p[k] = cfg.season_carry_pace * self.pe[k]
            for k in self.r_keys: self.A[k].fill(0.0); self.B[k].fill(0.0)
            for k in self.p_keys: self.Ap[k].fill(0.0); self.bp[k].fill(0.0)
            for k in self.lg_s: self.lg_s[k] = 0.0
            for arr in (self.t_3m, self.t_3a, self.t_efgn, self.t_fga, self.t_tov, self.t_tpos, self.t_1hpts, self.t_1hg): arr *= cfg.team_shoot_season_carry
            for k in self.sp_keys: self.sp_num[k] *= cfg.season_carry_split
            self.sp_wt *= cfg.season_carry_split
            for t in self.teams:
                self.vol_2h[t].clear()
                self.team_pl_min[t] = {pid: m * 0.35 for pid, m in self.team_pl_min[t].items() if m * 0.35 >= 25.0}
            for pid in list(self.pl_min.keys()):
                self.pl_min[pid] *= 0.55; self.pl_raw[pid] *= 0.55; self.pl_gp[pid] *= 0.55
            self.lg_p_raw *= 0.55; self.lg_p_min *= 0.55
            self.cur_season, self.last_date = season, None; self._solve_all(); return
        if self.last_date is not None and (dt := (cur_date - self.last_date).days) > 0:
            gs, gf = math.exp(-math.log(2.0) * float(dt) / cfg.half_life_days), math.exp(-math.log(2.0) * float(dt) / cfg.fast_half_life_days)
            for k in self.p_keys: self.A[k] *= gs; self.B[k] *= gs; self.Ap[k] *= gs; self.bp[k] *= gs
            self.A["f2h"] *= gf; self.B["f2h"] *= gf
            for k in self.lg_s: self.lg_s[k] *= gs
            for k in self.sp_keys: self.sp_num[k] *= gs
            self.sp_wt *= gs
        self._solve_all()

    def player_pit_par(self, pid: str) -> float:
        mins = self.pl_min.get(pid, 0.0)
        if mins < 10.0:
            return 0.6
        lg_r36 = (36.0 * self.lg_p_raw / self.lg_p_min) if self.lg_p_min >= 500.0 else 14.0
        bpm = max(-6.5, min(11.5, (((36.0 * self.pl_raw.get(pid, 0.0) / mins) - lg_r36) * 0.72) * (mins / (mins + 240.0)) + (-1.5) * (240.0 / (mins + 240.0))))
        return max(0.0, (bpm + 2.0) * (min(40.0, mins / max(1.0, self.pl_gp.get(pid, 1.0))) / 48.0))

    def team_top3_players(self, tid: str) -> Dict[str, float]:
        tmap = self.team_pl_min.get(tid, {})
        scored = sorted(((self.player_pit_par(pid), pid) for pid, m in tmap.items() if m >= 20.0), reverse=True)
        return {pid: round(float(par), 6) for par, pid in scored[:3]}

    def score_halftime_foul_trouble(self, ht: str, at: str, fouls_list: Sequence[Tuple[bool, str, int]]) -> Tuple[float, float, float]:
        h_top3, a_top3 = self.team_top3_players(ht), self.team_top3_players(at)
        h_par = a_par = h_cnt = a_cnt = h_all = a_all = 0.0
        for is_h, pid, pf_cnt in fouls_list:
            if pf_cnt < 3: continue
            sev, ppar = (1.0 if pf_cnt == 3 else 1.6), self.player_pit_par(pid)
            if is_h:
                h_all += sev * ppar
                if pid in h_top3: h_par += sev * h_top3[pid]; h_cnt += 1.0 if pf_cnt == 3 else 1.5
            else:
                a_all += sev * ppar
                if pid in a_top3: a_par += sev * a_top3[pid]; a_cnt += 1.0 if pf_cnt == 3 else 1.5
        return h_par - a_par, h_cnt - a_cnt, h_all - a_all

    def team_snapshot(self, tid: str) -> Dict[str, float]:
        import numpy as np

        i, lg, cfg = self.idx[tid], self.league_baselines(), self.cfg
        o2h, d2h = self.off["2h"][i], self.dfn["2h"][i]
        a2h, a1h = float(o2h[0] - d2h[1]), float(self.off["1h"][i, 0] - self.dfn["1h"][i, 1])
        denom = float(self.sp_wt[i]) + cfg.split_prior_games
        p2h, p1h = lg["pace_2h"] + float(self.pe["2h"][i]), lg["pace_1h"] + float(self.pe["1h"][i])
        vb = self.vol_2h[tid]
        vol2h = 10.9 if len(vb) < 3 else math.sqrt((len(vb) * float(np.var(np.fromiter(vb, dtype=np.float64), ddof=1)) + 10.0 * 10.9 * 10.9) / (len(vb) + 10.0))
        return {
            "adj_2h_ortg": lg["ortg_2h"] + float(o2h[0]), "adj_2h_drtg": lg["ortg_2h"] + float(d2h[1]),
            "adj_2h_net": a2h, "adj_2h_raw_net": float(o2h[0] - d2h[0]), "adj_2h_3reg_net": float(o2h[1] - d2h[1]), "def_2h_3luck": float(d2h[0] - d2h[1]),
            "adj_2h_minus_1h_net": a2h - a1h,
            "second_half_minus_first_half_net": float(self.sp_num["h2_h1"][i]) / denom,
            "second_half_minus_first_half_3reg_net": float(self.sp_num["h2_h1_3r"][i]) / denom,
            "second_half_minus_full_net": float(self.sp_num["h2_fl"][i]) / denom,
            "fast_2h_net_delta": float(self.off["f2h"][i, 0] - self.dfn["f2h"][i, 1]) - a2h,
            "pace_2h": p2h, "pace_2h_minus_1h": p2h - p1h, "margin_vol_2h": vol2h,
            "pit_fg3_pct": (float(self.t_3m[i]) + cfg.team_3p_prior_att * lg["fg3"]) / (float(self.t_3a[i]) + cfg.team_3p_prior_att),
            "pit_efg_pct": (float(self.t_efgn[i]) + cfg.team_efg_prior_fga * lg["efg"]) / (float(self.t_fga[i]) + cfg.team_efg_prior_fga),
            "pit_tov_per_poss": (float(self.t_tov[i]) + cfg.team_tov_prior_poss * lg["tov_r"]) / (float(self.t_tpos[i]) + cfg.team_tov_prior_poss),
            "pit_1h_pts": (float(self.t_1hpts[i]) + cfg.team_1h_pts_prior_g * lg["pts_1h"]) / (float(self.t_1hg[i]) + cfg.team_1h_pts_prior_g),
            "pit_1h_poss": p1h,
        }

    def ingest_date(self, cur_date: date, day_rows: List[Any], pbox_day: Optional[List[Tuple[str, str, float, float]]] = None) -> None:
        import numpy as np
        from ml.features_pit_helpers import rank1_od_update

        cfg, n, lg = self.cfg, self.n, self.league_baselines()
        lg3, att_p, s = lg["fg3"], cfg.team_3p_prior_att, self.lg_s
        for r in day_rows:
            ht, at = str(r.home_team), str(r.away_team)
            hi, ai = self.idx[ht], self.idx[at]
            h_fga, a_fga = max(0.0, float(r.home_fga)), max(0.0, float(r.away_fga))
            h_efgn, a_efgn = float(r.home_fgm) + 0.5 * float(r.home_fg3m), float(r.away_fgm) + 0.5 * float(r.away_fg3m)
            h_pos, a_pos = float(np.clip(float(r.home_poss_est), 65.0, 145.0)), float(np.clip(float(r.away_poss_est), 65.0, 145.0))
            h3m, h3a, a3m, a3a = float(r.home_fg3m), float(r.home_fg3a), float(r.away_fg3m), float(r.away_fg3a)
            s["3m"] += h3m + a3m; s["3a"] += h3a + a3a; s["efg_n"] += h_efgn + a_efgn; s["fga"] += h_fga + a_fga
            s["tov"] += float(r.home_tov) + float(r.away_tov); s["tpos"] += h_pos + a_pos
            self.t_3m[hi] += h3m; self.t_3a[hi] += h3a; self.t_3m[ai] += a3m; self.t_3a[ai] += a3a
            self.t_efgn[hi] += h_efgn; self.t_fga[hi] += h_fga; self.t_efgn[ai] += a_efgn; self.t_fga[ai] += a_fga
            self.t_tov[hi] += float(r.home_tov); self.t_tpos[hi] += h_pos; self.t_tov[ai] += float(r.away_tov); self.t_tpos[ai] += a_pos
            if not bool(r.has_pbp_2h):
                continue
            self.has_pbp, hca = True, (0.0 if bool(r.is_neutral) else 1.0)
            e3h = (float(self.t_3m[hi]) + att_p * lg3) / (float(self.t_3a[hi]) + att_p)
            e3a = (float(self.t_3m[ai]) + att_p * lg3) / (float(self.t_3a[ai]) + att_p)
            def _ortgs(p1: float, p2: float, po: float, cap: float) -> Tuple[float, float]:
                sh = 0.5 * (_soft_cap(p1 - p2, cap) - (p1 - p2))
                return 100.0 * (p1 + sh) / po, 100.0 * (p2 - sh) / po
            p1h, h1h, a1h = float(np.clip(float(r.poss_1h), 35.0, 68.0)), float(r.home_1h), float(r.away_1h)
            pfl, hfl, afl = 0.5 * (h_pos + a_pos), float(r.home_score), float(r.away_score)
            p2h, h2h, a2h = float(np.clip(float(r.poss_2h_incl_ot), 35.0, 82.0)), hfl - h1h, afl - a1h
            h1h3, a1h3 = h1h - 3.0 * (float(r.home_fg3m_1h) - float(r.home_fg3a_1h) * e3h), a1h - 3.0 * (float(r.away_fg3m_1h) - float(r.away_fg3a_1h) * e3a)
            h2h3, a2h3 = h2h - 3.0 * (float(r.home_fg3m_2h) - float(r.home_fg3a_2h) * e3h), a2h - 3.0 * (float(r.away_fg3m_2h) - float(r.away_fg3a_2h) * e3a)
            hfl3, afl3 = hfl - 3.0 * (h3m - h3a * e3h), afl - 3.0 * (a3m - a3a * e3a)
            for k, fk, hp, ap, hp3, ap3, po, wd, cap in (("2h", "f2h", h2h, a2h, h2h3, a2h3, p2h, 50.0, cfg.margin_cap_2h), ("1h", None, h1h, a1h, h1h3, a1h3, p1h, 50.0, cfg.margin_cap_1h), ("fl", None, hfl, afl, hfl3, afl3, pfl, 100.0, cfg.margin_cap_full)):
                o0h, o0a = _ortgs(hp, ap, po, cap); o1h, o1a = _ortgs(hp3, ap3, po, cap); lgo = lg[f"ortg_{k}"]
                yh, ya = np.array([o0h - lgo, o1h - lgo]), np.array([o0a - lgo, o1a - lgo])
                rank1_od_update(self.A[k], self.B[k], hi, ai, n, hca, po / wd, yh, ya)
                if fk is not None: rank1_od_update(self.A[fk], self.B[fk], hi, ai, n, hca, po / wd, yh, ya)
                yp, Ap, bp = po - lg[f"pace_{k}"], self.Ap[k], self.bp[k]
                Ap[hi, hi] += 0.25; Ap[ai, ai] += 0.25; Ap[hi, ai] += 0.25; Ap[ai, hi] += 0.25; bp[hi] += 0.5 * yp; bp[ai] += 0.5 * yp
            n2h, n1h, nfl = 100.0 * (h2h - a2h) / p2h, 100.0 * (h1h - a1h) / p1h, 100.0 * (hfl - afl) / pfl
            n2h3, n1h3 = 100.0 * (h2h3 - a2h3) / p2h, 100.0 * (h1h3 - a1h3) / p1h
            for key, dv in (("h2_h1", n2h - n1h), ("h2_h1_3r", n2h3 - n1h3), ("h2_fl", n2h - nfl)):
                v = _soft_cap(dv, cfg.split_cap_net); self.sp_num[key][hi] += v; self.sp_num[key][ai] -= v
            self.sp_wt[hi] += 1.0; self.sp_wt[ai] += 1.0
            s["2h_p"] += h2h + a2h; s["2h_po"] += 2.0 * p2h; s["1h_p"] += h1h + a1h; s["1h_po"] += 2.0 * p1h; s["fl_p"] += hfl + afl; s["fl_po"] += 2.0 * pfl
            s["p2h_s"] += p2h; s["p2h_w"] += 1.0; s["p1h_s"] += p1h; s["p1h_w"] += 1.0; s["pfl_s"] += pfl; s["pfl_w"] += 1.0
            s["h1pts"] += h1h + a1h; s["h1g"] += 2.0; self.t_1hpts[hi] += h1h; self.t_1hg[hi] += 1.0; self.t_1hpts[ai] += a1h; self.t_1hg[ai] += 1.0
            if int(r.season_type) == 2:
                self.vol_2h[ht].append(h2h - a2h); self.vol_2h[at].append(a2h - h2h)
        if pbox_day:
            for tid_s, pid_s, mins, raw_val in pbox_day:
                prev_t = self.pl_team.get(pid_s)
                if prev_t is not None and prev_t != tid_s and prev_t in self.team_pl_min: self.team_pl_min[prev_t].pop(pid_s, None)
                self.pl_team[pid_s] = tid_s; self.pl_min[pid_s] = self.pl_min.get(pid_s, 0.0) + mins; self.pl_raw[pid_s] = self.pl_raw.get(pid_s, 0.0) + raw_val; self.pl_gp[pid_s] = self.pl_gp.get(pid_s, 0.0) + 1.0
                if tid_s in self.team_pl_min: self.team_pl_min[tid_s][pid_s] = self.team_pl_min[tid_s].get(pid_s, 0.0) + mins
                self.lg_p_raw += raw_val; self.lg_p_min += mins
        self.last_date = cur_date


def _index_pbox_by_date(pbox_df: "pd.DataFrame", min_season: int) -> Dict[str, List[Tuple[str, str, float, float]]]:
    pb = pbox_df[(pbox_df["season"] >= min_season) & (~pbox_df["did_not_play"].astype(bool)) & (pbox_df["minutes"].fillna(0.0) > 0.0)]
    raw = (
        0.86 * pb["pts"].fillna(0.0) + 0.72 * pb["orb"].fillna(0.0) + 0.30 * pb["drb"].fillna(0.0)
        + 0.65 * pb["ast"].fillna(0.0) + 1.35 * pb["stl"].fillna(0.0) + 0.90 * pb["blk"].fillna(0.0)
        + 0.30 * pb["fg3m"].fillna(0.0) - 0.72 * pb["fga"].fillna(0.0) - 0.34 * pb["fta"].fillna(0.0)
        - 1.15 * pb["tov"].fillna(0.0) - 0.25 * pb["pf"].fillna(0.0) + 0.14 * pb["plus_minus"].fillna(0.0)
    ).to_numpy(dtype=float)
    by_date: Dict[str, List[Tuple[str, str, float, float]]] = {}
    for d_s, tid_s, pid_s, m_v, r_v in zip(pb["game_date"].astype(str).str[:10], pb["team_id"].astype(str), pb["player_id"].astype(str), pb["minutes"].to_numpy(float), raw):
        by_date.setdefault(d_s, []).append((tid_s, pid_s, float(m_v), float(r_v)))
    return by_date


def _merge_games_and_2h(games_df: "pd.DataFrame", outcomes_df: "pd.DataFrame", include_playoffs: bool) -> "pd.DataFrame":
    g = games_df[games_df["season_type"].isin([2, 3] if include_playoffs else [2])].copy()
    g["game_id"], g["game_date"] = g["game_id"].astype(str), g["game_date"].astype(str).str[:10]
    o = outcomes_df.copy(); o["game_id"] = o["game_id"].astype(str)
    m = g.merge(o, on="game_id", how="left"); m["has_pbp_2h"] = m["has_pbp_2h"].fillna(False).astype(bool)
    return m.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def compute_pit_2h_halftime_features(
    games_df: "pd.DataFrame", pbox_df: Optional["pd.DataFrame"] = None,
    outcomes_df: Optional["pd.DataFrame"] = None, ht_player_fouls: Optional[Mapping[str, List[Tuple[bool, str, int]]]] = None,
    *, config: Optional[SecondHalfConfig] = None, target_season_types: Sequence[int] = (2,), raw_dir: Path = RAW_DATA_DIR,
) -> "pd.DataFrame":
    """Compute strictly PIT (`game_date < d`) 2H team splits + causal Halftime state (2019-2027)."""
    import pandas as pd
    from ml.features_pit_helpers import _parse_iso_date

    cfg = config or SecondHalfConfig()
    if outcomes_df is None or ht_player_fouls is None:
        o_ex, f_ex = extract_pbp_halftime_and_2h(raw_dir=raw_dir)
        out_df, f_map = (outcomes_df if outcomes_df is not None else o_ex), (ht_player_fouls if ht_player_fouls is not None else f_ex)
    else:
        out_df, f_map = outcomes_df, ht_player_fouls

    pb_df = pbox_df if pbox_df is not None else pd.read_parquet(Path(raw_dir) / "canonical_player_box.parquet")
    ordered = _merge_games_and_2h(games_df, out_df, include_playoffs=cfg.include_prior_playoffs)
    min_pbp_s = int(ordered.loc[ordered["has_pbp_2h"], "season"].min()) if ordered["has_pbp_2h"].any() else 2019
    warm_s = max(int(ordered["season"].min()), min_pbp_s - 1)
    ordered = ordered[ordered["season"] >= warm_s].reset_index(drop=True)
    pbox_by_date = _index_pbox_by_date(pb_df, min_season=warm_s)
    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)))
    engine, target_st, records = _ChronologicalSecondHalfEngine(teams, cfg), set(int(x) for x in target_season_types), []

    for gdate, grp in ordered.groupby("game_date", sort=True):
        date_str = str(gdate)[:10]; cur_date, day_rows = _parse_iso_date(date_str), list(grp.itertuples(index=False))
        engine.advance_to_date(max(int(r.season) for r in day_rows), cur_date)
        for r in day_rows:
            if int(r.season) < min_pbp_s or int(r.season_type) not in target_st:
                continue
            ht, at, ok, gid = str(r.home_team), str(r.away_team), bool(r.has_pbp_2h), str(r.game_id)
            hs, as_ = engine.team_snapshot(ht), engine.team_snapshot(at)
            m_feats = compute_second_half_matchup_features(hs, as_, is_neutral=bool(r.is_neutral))
            base = {"game_id": gid, "season": int(r.season), "season_type": int(r.season_type), "game_date": date_str, "home_team": ht, "away_team": at, "is_neutral": bool(r.is_neutral), "has_pbp_2h": ok, "final_margin": float(r.margin_home), "home_win_final": float(r.home_win), "pace_sum_pit": 2.0 * (float(hs["pit_1h_poss"]) + float(as_["pit_1h_poss"]))}
            if ok:
                ft_par, ft_cnt, ft_all = engine.score_halftime_foul_trouble(ht, at, f_map.get(gid, ()))
                live_f = compute_halftime_live_features(
                    home_1h=float(r.home_1h), away_1h=float(r.away_1h), poss_1h=float(r.poss_1h),
                    home_fgm_1h=float(r.home_fgm_1h), home_fga_1h=float(r.home_fga_1h), away_fgm_1h=float(r.away_fgm_1h), away_fga_1h=float(r.away_fga_1h),
                    home_fg3m_1h=float(r.home_fg3m_1h), home_fg3a_1h=float(r.home_fg3a_1h), away_fg3m_1h=float(r.away_fg3m_1h), away_fg3a_1h=float(r.away_fg3a_1h),
                    home_ftm_1h=float(r.home_ftm_1h), home_fta_1h=float(r.home_fta_1h), away_ftm_1h=float(r.away_ftm_1h), away_fta_1h=float(r.away_fta_1h),
                    home_orb_1h=float(r.home_orb_1h), away_orb_1h=float(r.away_orb_1h), home_tov_1h=float(r.home_tov_1h), away_tov_1h=float(r.away_tov_1h),
                    home_pf_1h=float(r.home_pf_1h), away_pf_1h=float(r.away_pf_1h), hs=hs, as_=as_,
                    q3_poss_home=float(r.q3_poss_home), ht_xefg_qual_diff=float(r.ht_xefg_qual_diff),
                    ht_foul_trouble_diff=ft_par, ht_foul_trouble_cnt_diff=ft_cnt, ht_all_foul_trouble_par_diff=ft_all,
                )
                m_1h, m_2h_reg = float(r.margin_1h), float(r.margin_2h_reg)
                m_2h_ot = float(r.margin_home) - m_1h
                records.append({
                    **base, "is_ot": bool(r.is_ot), "home_1h": float(r.home_1h), "away_1h": float(r.away_1h), "poss_1h": float(r.poss_1h),
                    "home_2h_reg": float(r.home_2h_reg), "away_2h_reg": float(r.away_2h_reg), "margin_2h_reg": m_2h_reg, "is_tie_2h_reg": m_2h_reg == 0.0,
                    "home_win_2h_reg": (1.0 if m_2h_reg > 0.0 else (0.0 if m_2h_reg < 0.0 else float("nan"))),
                    "home_2h_incl_ot": float(r.home_score) - float(r.home_1h), "away_2h_incl_ot": float(r.away_score) - float(r.away_1h),
                    "margin_2h_incl_ot": m_2h_ot, "is_tie_2h_incl_ot": m_2h_ot == 0.0,
                    "home_win_2h_incl_ot": (1.0 if m_2h_ot > 0.0 else (0.0 if m_2h_ot < 0.0 else float("nan"))),
                    "live_ftm_diff_1h": float(r.home_ftm_1h) - float(r.away_ftm_1h),
                    "live_all_foul_diff_1h": float(r.home_all_foul_1h) - float(r.away_all_foul_1h),
                    "ht_run_4m_diff": float(r.ht_run_4m_diff), **live_f, **m_feats,
                })
            else:
                nan = float("nan")
                records.append({
                    **base, "is_ot": False, "home_1h": nan, "away_1h": nan, "poss_1h": nan,
                    "home_2h_reg": nan, "away_2h_reg": nan, "margin_2h_reg": nan, "is_tie_2h_reg": False, "home_win_2h_reg": nan,
                    "home_2h_incl_ot": nan, "away_2h_incl_ot": nan, "margin_2h_incl_ot": nan, "is_tie_2h_incl_ot": False, "home_win_2h_incl_ot": nan,
                    "live_ftm_diff_1h": nan, "live_all_foul_diff_1h": nan, "ht_run_4m_diff": nan,
                    **{k: nan for k in HALFTIME_LIVE_ODD_FEATURES}, "ht_total_pts_pace": nan, "ht_poss_pace": nan, **m_feats,
                })
        engine.ingest_date(cur_date, day_rows, pbox_by_date.get(date_str))
    return pd.DataFrame(records)


def build_or_load_pit_2h_halftime(
    games_df: Optional["pd.DataFrame"] = None, pbox_df: Optional["pd.DataFrame"] = None, *,
    config: Optional[SecondHalfConfig] = None, cache_path: Optional[Path] = DEFAULT_PIT_2H_PATH,
    raw_dir: Path = RAW_DATA_DIR, force_rebuild: bool = False,
) -> "pd.DataFrame":
    import pandas as pd

    if (not force_rebuild) and cache_path is not None and cache_path.is_file():
        return pd.read_parquet(cache_path)
    g_df = games_df if games_df is not None else pd.read_parquet(Path(raw_dir) / "canonical_games.parquet")
    pb_df = pbox_df if pbox_df is not None else pd.read_parquet(Path(raw_dir) / "canonical_player_box.parquet")
    df = compute_pit_2h_halftime_features(g_df, pb_df, config=config, target_season_types=(2,), raw_dir=Path(raw_dir))
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".parquet.tmp"); df.to_parquet(tmp, index=False); tmp.replace(cache_path)
    return df


def export_latest_team_second_half(
    season: int = 2027, raw_dir: Path = RAW_DATA_DIR, *,
    games_df: Optional["pd.DataFrame"] = None, pbox_df: Optional["pd.DataFrame"] = None,
    outcomes_df: Optional["pd.DataFrame"] = None, as_of_date: Optional[str] = None,
    config: Optional[SecondHalfConfig] = None,
) -> Dict[str, Any]:
    """Export pure-JSON per-team PIT 2H splits, halftime baselines & top-3 star PARs."""
    import pandas as pd
    from ml.features_pit_helpers import _parse_iso_date

    cfg, rdir = config or SecondHalfConfig(), Path(raw_dir)
    g_df = games_df if games_df is not None else pd.read_parquet(rdir / "canonical_games.parquet")
    pb_df = pbox_df if pbox_df is not None else pd.read_parquet(rdir / "canonical_player_box.parquet")
    o_df = outcomes_df if outcomes_df is not None else extract_pbp_halftime_and_2h(raw_dir=rdir)[0]
    ordered = _merge_games_and_2h(g_df, o_df, include_playoffs=cfg.include_prior_playoffs)
    min_pbp_s = int(ordered.loc[ordered["has_pbp_2h"], "season"].min()) if ordered["has_pbp_2h"].any() else 2019
    warm_s = max(int(ordered["season"].min()), min_pbp_s - 1)
    ordered = ordered[(ordered["season"] >= warm_s) & (ordered["season"] <= int(season))].copy()
    if as_of_date is not None:
        cut = str(as_of_date)[:10]; ordered = ordered[ordered["game_date"] < cut].copy(); target_d = _parse_iso_date(cut)
    else:
        target_d = _parse_iso_date(str(ordered["game_date"].max()) if not ordered.empty else f"{int(season)}-01-01")
    pbox_by_date = _index_pbox_by_date(pb_df, min_season=warm_s)
    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)))
    engine = _ChronologicalSecondHalfEngine(teams, cfg)
    for gdate, grp in ordered.groupby("game_date", sort=True):
        d_str = str(gdate)[:10]; cur_d, rows = _parse_iso_date(d_str), list(grp.itertuples(index=False))
        engine.advance_to_date(max(int(r.season) for r in rows), cur_d); engine.ingest_date(cur_d, rows, pbox_by_date.get(d_str))
    engine.advance_to_date(int(season), target_d)
    return {
        "schema_version": 1, "season": int(season), "as_of_date": target_d.isoformat(),
        "league_baselines": {k: round(float(v), 6) for k, v in engine.league_baselines().items()},
        "team_keys": list(_ODD_2H_TEAM_KEYS) + ["margin_vol_2h"] + list(_BASELINE_TEAM_KEYS),
        "teams": {t: {k: float(v) for k, v in engine.team_snapshot(t).items()} for t in teams},
        "team_top3_star_par": {t: engine.team_top3_players(t) for t in teams},
    }
