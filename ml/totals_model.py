"""Strictly PIT, Strictly EVEN-SYMMETRIC Pure-JSON NBA Game Totals (O/U) Engine (`v10c`).

Pure-stdlib top-level runtime (ZERO numpy/pandas/scipy/sklearn/lightgbm/xgboost/pickle
imports when loading or scoring `totals_v1.json` or `totals_v1_market.json`).

Invariants:
  1. Target neutralization: predicts `total_resid = actual_total - league_season_avg_total_pit`
     so secular scoring drift (~200 pts in 2015 -> ~231 pts in 2026) never biases predictions.
  2. Exact EVEN neutral symmetry: `|Total(A, B, neutral=True) - Total(B, A, neutral=True)| <= 1e-12`.
  3. Structural zero future leakage (`game_date < d`): two-phase chronological state machine.
"""

from __future__ import annotations

import json, math, subprocess, sys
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

from api.shared.contracts import CalibrationBlock, LinearBlock, ModelArtifact
from ml.inference import compute_artifact_sha256, load_pure_json_artifact

RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_HIST_TOTALS_PATH = RAW_DATA_DIR / "historical_market_totals.parquet"
DEFAULT_PIT_TOTALS_CACHE = RAW_DATA_DIR / "pit_totals_v10.parquet"
DEFAULT_TOTALS_MODEL_PATH = REPO_ROOT / "data" / "models" / "totals_v1.json"
DEFAULT_TOTALS_MARKET_PATH = REPO_ROOT / "data" / "models" / "totals_v1_market.json"
_SQRT_2 = math.sqrt(2.0)

VENUE_ZERO_ON_NEUTRAL_TOTALS: frozenset[str] = frozenset({
    "is_altitude_venue", "abs_w2e_jetlag", "road_b2b_sum", "home_altitude", "home_w2e", "away_w2e", "is_home_venue",
})
EVEN_SYMMETRIC_PAIRS: Tuple[Tuple[str, str], ...] = (("home_b2b", "away_b2b"), ("home_w2e", "away_w2e"))
TOTALS_FEATURE_GROUPS: Dict[str, Tuple[str, ...]] = {
    "G1_pace_eff": ("non_gt_ortg_sum", "non_gt_drtg_sum", "zreg_drtg_sum", "churn_drtg_sum", "raw_ortg_sum", "raw_drtg_sum", "fast_eff_sum_delta", "expected_pace_sum", "fast_pace_delta_sum", "pace_min", "pace_diff_abs", "pace_x_eff_prod", "eff_matchup_sym", "lg_total_fast_delta"),
    "G2_shot_ff": ("combined_3pa_rate", "combined_opp_3pa_rate", "combined_ftr", "combined_def_ftr", "ftr_foul_collision_sym", "combined_tov_rate", "combined_def_tov_rate", "combined_orb_rate", "combined_def_orb_rate", "def_3opp_luck_sum", "off_3p_luck_sum", "roster_true_ft_skill_sum", "roster_true_3p_skill_sum", "xefg_off_sum", "xefg_def_sum"),
    "G3_fatigue_inj_ctx": ("any_b2b", "both_b2b", "b2b_sum", "road_b2b_sum", "is_3in4_sum", "rest_sum_capped", "abs_w2e_jetlag", "is_altitude_venue", "total_missing_par", "missing_orapm_sum", "missing_drapm_sum", "active_orapm_sum", "active_drapm_sum", "is_national_tv", "is_nba_cup", "abs_pred_spread", "ot_closeness", "both_meaningless_sum", "late_rest_mode_sum", "cutline_urgency_sum", "roster_churn_sum"),
    "G4_ref_crew": ("ref_crew_pts_resid", "ref_crew_fta_resid"),
}
TOTALS_ALL_FEATURES: Tuple[str, ...] = tuple(f for g in TOTALS_FEATURE_GROUPS.values() for f in g)


@dataclass(frozen=True)
class TotalsFeatureConfig:
    ridge_alpha: float = 10.0; ridge_alpha_fast: float = 5.0; hca_ridge_alpha: float = 1.0
    pace_ridge_alpha: float = 10.0; pace_ridge_alpha_fast: float = 5.0
    slow_half_life_days: float = 70.0; fast_half_life_days: float = 18.0
    profile_half_life_days: float = 65.0; lg_fast_half_life_days: float = 35.0
    prior_season_carry: float = 0.38; prior_pace_carry: float = 0.55; profile_season_carry: float = 0.45
    lg_total_prior_games: float = 30.0; lg_fast_prior_games: float = 25.0
    prior_fga_rate: float = 350.0; prior_poss_rate: float = 350.0
    prior_orb_chances: float = 200.0; prior_skill_3p_fga: float = 700.0
    career_season_carry: float = 0.92; eb_k_ft: float = 100.0; eb_k_3p: float = 600.0
    box_season_decay: float = 0.68; box_within_decay: float = 0.992
    box_max_eff_min: float = 1800.0; box_shrink_min: float = 400.0
    ref_eb_k: float = 30.0; ref_season_carry: float = 0.75; include_prior_playoffs: bool = True


def _norm_cdf(x: float) -> float: return 0.5 * (1.0 + math.erf(max(-12.0, min(12.0, float(x))) / _SQRT_2))
def load_totals_artifact(path: Union[str, Path] = DEFAULT_TOTALS_MODEL_PATH) -> ModelArtifact: return load_pure_json_artifact(path, verify_hash=True)


def save_totals_artifact(artifact: ModelArtifact, dest: Union[str, Path]) -> Path:
    stamped = artifact.model_copy(update={"sha256": compute_artifact_sha256(artifact)})
    path = Path(dest); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stamped.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"); tmp.replace(path)
    return path


def _eval_even_linear_block(
    block: Union[LinearBlock, Mapping[str, Any]], features: Mapping[str, float], *, neutral: bool = False
) -> Tuple[float, Dict[str, float]]:
    if isinstance(block, LinearBlock):
        feats, coefs, means, stds, score = block.features, block.coef, block.mean, block.std, float(block.intercept)
    else:
        feats, coefs, means, stds, score = list(block.get("features") or []), [float(x) for x in (block.get("coef") or [])], [float(x) for x in (block.get("mean") or [])], [float(x) for x in (block.get("std") or [])], float(block.get("intercept", 0.0))
    contribs: Dict[str, float] = {}
    if not neutral:
        for fn, c, m, s in zip(feats, coefs, means, stds):
            ck = float(c) * ((float(features.get(fn, m)) - float(m)) / (float(s) if abs(float(s)) > 1e-12 else 1.0))
            score += ck; contribs[fn] = ck
        return score, contribs
    slopes = {fn: float(c) / (float(s) if abs(float(s)) > 1e-12 else 1.0) for fn, c, s in zip(feats, coefs, stds)}
    m_map, handled = {fn: float(m) for fn, m in zip(feats, means)}, set()
    for hk, ak in EVEN_SYMMETRIC_PAIRS:
        if hk in slopes or ak in slopes:
            w_sym, m_sym = 0.5 * (slopes.get(hk, 0.0) + slopes.get(ak, 0.0)), 0.5 * (m_map.get(hk, 0.0) + m_map.get(ak, 0.0))
            for k in (hk, ak):
                if k in slopes:
                    ck = w_sym * ((0.0 if k in VENUE_ZERO_ON_NEUTRAL_TOTALS else float(features.get(k, m_sym))) - m_sym)
                    score += ck; contribs[k] = ck; handled.add(k)
    for fn in feats:
        if fn not in handled:
            ck = slopes[fn] * ((0.0 if fn in VENUE_ZERO_ON_NEUTRAL_TOTALS else float(features.get(fn, m_map[fn]))) - m_map[fn])
            score += ck; contribs[fn] = ck
    return score, contribs


def evaluate_ou_tier(edge_vs_market: Optional[float], *, tier_rules: Optional[Mapping[str, Any]] = None) -> str:
    if edge_vs_market is None or not math.isfinite(float(edge_vs_market)):
        return "PASS"
    e, rules = float(edge_vs_market), tier_rules or {}
    st, lt = float(rules.get("strong_edge_pts", 4.0)), float(rules.get("lean_edge_pts", 2.0))
    return "STRONG_OVER" if e >= st else ("LEAN_OVER" if e >= lt else ("STRONG_UNDER" if e <= -st else ("LEAN_UNDER" if e <= -lt else "PASS")))


def score_totals_artifact(
    artifact: ModelArtifact, features: Mapping[str, float],
    market_ou: Optional[float] = None, neutral: bool = False,
) -> Dict[str, Any]:
    """Pure-stdlib scorer for `totals_v1.json` / `totals_v1_market.json` (EVEN symmetry <= 1e-12)."""
    meta = artifact.metadata if isinstance(artifact.metadata, Mapping) else {}
    lg_avg = float(features.get("league_season_avg_total_pit", meta.get("default_league_avg_total", 226.0)))
    sigma_total = max(1.0, float(artifact.sigma_margin or 17.8))
    cal_key = "neutral" if neutral else "home"
    cal = artifact.calibration.get(cal_key)
    cal_int, cal_temp = (float(cal.intercept), max(1e-6, float(cal.temp))) if cal is not None else (0.0, 1.0)

    if str(meta.get("model_family") or "") == "nba_totals_v1_market":
        fund_block = meta.get("fundamental_linear")
        if features.get("model_pred_total") is not None:
            model_resid, fund_contribs = float(features["model_pred_total"]) - lg_avg, {}
        elif isinstance(fund_block, Mapping):
            model_resid, fund_contribs = _eval_even_linear_block(fund_block, features, neutral=neutral)
            model_resid += float(((meta.get("fundamental_calibration") or {}).get(cal_key) or {}).get("intercept", 0.0))
        else:
            model_resid, fund_contribs = 0.0, {}
        if market_ou is not None and math.isfinite(float(market_ou)):
            mkt_resid = float(market_ou) - lg_avg
            ou_mv = float(features.get("ou_move", 0.0))
            mv_clip = float(meta.get("ou_move_clip", 10.0))
            ou_mv = max(-mv_clip, min(mv_clip, ou_mv)) if math.isfinite(ou_mv) else 0.0
            ie = 1.0 if float(features.get("min_gp", 30.0)) <= float(meta.get("gp_threshold", 20.0)) else 0.0
            il = 1.0 - ie
            pred_resid, contribs = _eval_even_linear_block(artifact.linear, {
                "model_total_resid": model_resid, "market_ou_resid": mkt_resid,
                "model_resid_early": ie * model_resid, "market_resid_early": ie * mkt_resid,
                "model_resid_late": il * model_resid, "market_resid_late": il * mkt_resid, "ou_move": ou_mv,
            }, neutral=neutral)
            pred_resid += cal_int
        else:
            pred_resid, contribs = model_resid, fund_contribs
    else:
        pred_resid, contribs = _eval_even_linear_block(artifact.linear, features, neutral=neutral)
        pred_resid += cal_int

    pred_total = lg_avg + pred_resid
    if market_ou is not None and math.isfinite(float(market_ou)):
        edge: Optional[float] = pred_total - float(market_ou)
        over_prob = max(1e-6, min(1.0 - 1e-6, _norm_cdf(edge / (sigma_total * cal_temp))))
    else:
        edge, over_prob = None, 0.5
    return {
        "predicted_total": pred_total, "predicted_resid": pred_resid, "league_avg_total": lg_avg,
        "sigma_total": sigma_total, "over_prob": over_prob, "under_prob": 1.0 - over_prob,
        "edge_vs_market": edge, "ou_tier": evaluate_ou_tier(edge, tier_rules=meta.get("ou_tier_rules")),
        "feature_contributions": contribs,
    }


def compute_totals_matchup_features(
    hs: Mapping[str, float], as_: Mapping[str, float], lg: Mapping[str, float], *,
    is_neutral: bool = False, is_national_tv: float = 0.0, is_nba_cup: float = 0.0,
    is_altitude_venue: float = 0.0, abs_w2e_jetlag: float = 0.0,
    home_b2b: float = 0.0, away_b2b: float = 0.0, home_road_b2b: float = 0.0, away_road_b2b: float = 0.0,
    home_3in4: float = 0.0, away_3in4: float = 0.0, home_rest: float = 2.0, away_rest: float = 2.0,
    ref_crew_pts_resid: float = 0.0, ref_crew_fta_resid: float = 0.0,
) -> Dict[str, float]:
    """Assemble strictly EVEN-SYMMETRIC matchup features (`f(A,B) == f(B,A)` on neutral sites)."""
    ho, ao, hd, ad = float(hs["non_gt_ortg"]), float(as_["non_gt_ortg"]), float(hs["zreg_drtg"]), float(as_["zreg_drtg"])
    hp, ap = float(hs["pace_eff"]), float(as_["pace_eff"])
    ng_o_sum, zr_d_sum, pace_sum = ho + ao, hd + ad, hp + ap
    fast_eff = float(hs["fast_ortg"]) + float(as_["fast_ortg"]) + float(hs["fast_drtg"]) + float(as_["fast_drtg"])
    abs_sp, hb, ab = abs((ho - hd) - (ao - ad)), float(home_b2b), float(away_b2b)
    l3r, lftr, lpf = float(lg["lg_3pa_rate"]), float(lg["lg_ftr"]), float(lg["lg_pf"])
    ltov, lorb, lxefg, lft, l3p = float(lg["lg_tov"]), float(lg["lg_orb"]), float(lg["lg_xefg"]), float(lg["lg_ft"]), float(lg["lg_p3"])
    return {
        "league_season_avg_total_pit": float(lg["league_season_avg_total_pit"]),
        "min_gp": min(float(hs.get("gp", 25.0)), float(as_.get("gp", 25.0))),
        "non_gt_ortg_sum": ng_o_sum, "non_gt_drtg_sum": float(hs["non_gt_drtg"]) + float(as_["non_gt_drtg"]),
        "zreg_drtg_sum": zr_d_sum, "churn_drtg_sum": float(hs["churn_adj_drtg"]) + float(as_["churn_adj_drtg"]),
        "raw_ortg_sum": float(hs["raw_ortg"]) + float(as_["raw_ortg"]), "raw_drtg_sum": float(hs["raw_drtg"]) + float(as_["raw_drtg"]),
        "fast_eff_sum_delta": fast_eff - (ng_o_sum + float(hs["non_gt_drtg"]) + float(as_["non_gt_drtg"])),
        "expected_pace_sum": pace_sum, "fast_pace_delta_sum": (float(hs["fast_pace_eff"]) - hp) + (float(as_["fast_pace_eff"]) - ap),
        "pace_min": min(hp, ap), "pace_diff_abs": abs(hp - ap), "pace_x_eff_prod": 0.01 * pace_sum * (ng_o_sum + zr_d_sum),
        "eff_matchup_sym": 0.01 * (ho * ad + ao * hd), "lg_total_fast_delta": float(lg["lg_total_fast"]) - float(lg["league_season_avg_total_pit"]),
        "combined_3pa_rate": (float(hs["three_rate_off"]) - l3r) + (float(as_["three_rate_off"]) - l3r), "combined_opp_3pa_rate": (float(hs["three_rate_def"]) - l3r) + (float(as_["three_rate_def"]) - l3r),
        "combined_ftr": (float(hs["ftr_off"]) - lftr) + (float(as_["ftr_off"]) - lftr), "combined_def_ftr": (float(hs["ftr_def"]) - lftr) + (float(as_["ftr_def"]) - lftr),
        "ftr_foul_collision_sym": (float(hs["ftr_off"]) - lftr) * (float(as_["pf_rate_def"]) - lpf) + (float(as_["ftr_off"]) - lftr) * (float(hs["pf_rate_def"]) - lpf),
        "combined_tov_rate": (float(hs["tov_off"]) - ltov) + (float(as_["tov_off"]) - ltov), "combined_def_tov_rate": (float(hs["tov_def"]) - ltov) + (float(as_["tov_def"]) - ltov),
        "combined_orb_rate": (float(hs["orb_off"]) - lorb) + (float(as_["orb_off"]) - lorb), "combined_def_orb_rate": (float(hs["orb_def"]) - lorb) + (float(as_["orb_def"]) - lorb),
        "def_3opp_luck_sum": float(hs["def_3opp_luck"]) + float(as_["def_3opp_luck"]), "off_3p_luck_sum": float(hs["off_3p_luck"]) + float(as_["off_3p_luck"]),
        "roster_true_ft_skill_sum": (float(hs["roster_true_ft_skill"]) - lft) + (float(as_["roster_true_ft_skill"]) - lft), "roster_true_3p_skill_sum": (float(hs["roster_true_3p_skill"]) - l3p) + (float(as_["roster_true_3p_skill"]) - l3p),
        "xefg_off_sum": (float(hs["xefg_off"]) - lxefg) + (float(as_["xefg_off"]) - lxefg), "xefg_def_sum": (float(hs["xefg_def"]) - lxefg) + (float(as_["xefg_def"]) - lxefg),
        "any_b2b": 1.0 if (hb > 0.5 or ab > 0.5) else 0.0, "both_b2b": 1.0 if (hb > 0.5 and ab > 0.5) else 0.0,
        "b2b_sum": hb + ab, "road_b2b_sum": 0.0 if is_neutral else (float(home_road_b2b) + float(away_road_b2b)),
        "is_3in4_sum": float(home_3in4) + float(away_3in4), "rest_sum_capped": min(4.0, max(0.0, float(home_rest))) + min(4.0, max(0.0, float(away_rest))),
        "abs_w2e_jetlag": 0.0 if is_neutral else abs(float(abs_w2e_jetlag)), "is_altitude_venue": 0.0 if is_neutral else float(is_altitude_venue),
        "total_missing_par": float(hs["missing_par"]) + float(as_["missing_par"]), "missing_orapm_sum": float(hs["missing_orapm"]) + float(as_["missing_orapm"]),
        "missing_drapm_sum": float(hs["missing_drapm"]) + float(as_["missing_drapm"]), "active_orapm_sum": float(hs["active_orapm"]) + float(as_["active_orapm"]),
        "active_drapm_sum": float(hs["active_drapm"]) + float(as_["active_drapm"]), "is_national_tv": float(is_national_tv), "is_nba_cup": float(is_nba_cup),
        "abs_pred_spread": abs_sp, "ot_closeness": math.exp(-abs_sp / 6.0),
        "both_meaningless_sum": float(hs["playoff_elim"]) + float(as_["playoff_elim"]) + float(hs["clinched_seed_lock"]) + float(as_["clinched_seed_lock"]),
        "late_rest_mode_sum": float(hs["late_rest_mode"]) + float(as_["late_rest_mode"]), "cutline_urgency_sum": float(hs["cutline_urgency"]) + float(as_["cutline_urgency"]),
        "roster_churn_sum": float(hs["roster_churn_l1"]) + float(as_["roster_churn_l1"]), "ref_crew_pts_resid": float(ref_crew_pts_resid), "ref_crew_fta_resid": float(ref_crew_fta_resid),
    }


def verify_totals_pure_json_subprocess_isolation(artifact_paths: Sequence[Union[str, Path]]) -> Dict[str, Any]:
    paths_str = [str(Path(p)) for p in artifact_paths if Path(p).is_file()]
    if not paths_str:
        return {"passed": False, "checked_paths": [], "banned_imports_count": -1, "stderr": "No artifacts"}
    code = (
        f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from ml.inference import verify_artifact_sha256\n"
        "from ml.totals_model import load_totals_artifact, score_totals_artifact\n"
        f"for p in {paths_str!r}:\n"
        "    art = load_totals_artifact(p); assert verify_artifact_sha256(art)\n"
        "    f_ab = {'league_season_avg_total_pit': 227.4, 'min_gp': 32.0, 'ou_move': 1.5, 'is_altitude_venue': 1.0, 'abs_w2e_jetlag': 2.0, 'road_b2b_sum': 1.0}\n"
        "    f_ba = {'league_season_avg_total_pit': 227.4, 'min_gp': 32.0, 'ou_move': 1.5, 'is_altitude_venue': 0.0, 'abs_w2e_jetlag': 0.0, 'road_b2b_sum': 0.0}\n"
        "    fl = (art.metadata.get('fundamental_linear') or {}).get('features') or art.linear.features\n"
        "    for i, k in enumerate(fl):\n"
        "        if k not in f_ab: f_ab[k] = f_ba[k] = (0.45 if i % 2 == 0 else -0.35)\n"
        "    r1, r2 = score_totals_artifact(art, f_ab, market_ou=228.5, neutral=True), score_totals_artifact(art, f_ba, market_ou=228.5, neutral=True)\n"
        "    assert abs(r1['predicted_total'] - r2['predicted_total']) <= 1e-12 and abs(r1['over_prob'] - r2['over_prob']) <= 1e-12\n"
        "loaded = [m for m in ('numpy', 'scipy', 'sklearn', 'lightgbm', 'xgboost', 'pickle', 'pandas') if m in sys.modules]\n"
        "assert not loaded, f'Forbidden imports: {loaded}'; print('ISOLATED_PURE_JSON_TOTALS_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    return {"passed": proc.returncode == 0 and ("ISOLATED_PURE_JSON_TOTALS_OK" in proc.stdout), "checked_paths": paths_str, "banned_imports_count": 0 if proc.returncode == 0 else -1, "stderr": proc.stderr.strip() if proc.returncode != 0 else ""}


class _PlayerTotalsState:
    __slots__ = ("pid", "role", "tid", "last_s", "eff_min", "eff_o", "eff_d", "car_ftm", "car_fta", "car_3m", "car_3a", "prior_mpg", "prior_gp", "prior_team", "ewma_mpg", "s_gp", "s_min", "last_seq", "dnp_last", "last_played_min")

    def __init__(self, pid: str, role: str, tid: str, season: int) -> None:
        self.pid, self.role, self.tid, self.last_s = pid, role, tid, season
        self.eff_min = self.eff_o = self.eff_d = self.car_ftm = self.car_fta = self.car_3m = self.car_3a = 0.0
        self.prior_mpg = self.ewma_mpg = self.s_min = self.last_played_min = 0.0
        self.prior_gp = self.s_gp = 0; self.prior_team, self.last_seq, self.dnp_last = "", -1, False


class _ChronologicalTotalsState:
    _PROF_KEYS: Tuple[str, ...] = (
        "fga", "fg3m", "fg3a", "fta", "tov", "orb", "drb", "poss", "pf",
        "o_fga", "o_fg3m", "o_fg3a", "o_fta", "o_tov", "o_orb", "o_drb", "o_poss", "o_pf",
        "def_3luck_num", "off_3luck_num", "sq_xpts", "sq_fga", "sq_oxpts", "sq_ofga",
    )

    def __init__(self, teams: List[str], cfg: TotalsFeatureConfig, geo: Dict[str, Dict[str, Any]]) -> None:
        import numpy as np

        self.cfg, self.teams, self.geo = cfg, sorted(teams), geo
        self.n = len(self.teams); self.idx = {t: i for i, t in enumerate(self.teams)}; dim = 2 * self.n + 1
        self.A_s, self.B_s, self.P_s = np.zeros((dim, dim)), np.zeros((dim, 3)), np.zeros((dim, 3)); self.P_s[-1, :] = 2.0
        self.A_f, self.B_f = np.zeros((dim, dim)), np.zeros((dim, 1))
        self.A_p, self.b_p, self.prior_p = np.zeros((self.n, self.n)), np.zeros(self.n), np.zeros(self.n)
        self.A_pf, self.b_pf = np.zeros((self.n, self.n)), np.zeros(self.n)
        self.reg_s = np.eye(dim) * cfg.ridge_alpha; self.reg_s[-1, -1] = cfg.hca_ridge_alpha
        self.reg_f = np.eye(dim) * cfg.ridge_alpha_fast; self.reg_f[-1, -1] = cfg.hca_ridge_alpha
        self.reg_p, self.reg_pf = np.eye(self.n) * cfg.pace_ridge_alpha, np.eye(self.n) * cfg.pace_ridge_alpha_fast
        self.off_s, self.def_s = np.zeros((self.n, 3)), np.zeros((self.n, 3))
        self.off_f, self.def_f, self.pace_s, self.pace_f = np.zeros(self.n), np.zeros(self.n), np.zeros(self.n), np.zeros(self.n)
        self.lg_tot_sum = self.lg_tot_n = self.lg_fta_sum = self.lg_fast_wsum = self.lg_fast_fta_wsum = self.lg_fast_wt = 0.0
        self.prev_lg_tot, self.prev_lg_fta, self.prev_lg_ortg, self.prev_lg_pace = 200.0, 45.6, 105.6, 93.9
        self.lg_ortg_w = self.lg_poss_w = self.lg_pace_w = self.lg_pace_wt = 0.0
        self.lg_prof = {k: 0.0 for k in ("fga", "fg3m", "fg3a", "fta", "pf", "tov", "orb", "drb", "poss", "sq_xpts", "sq_fga")}
        self.prev_lg_prof = {"3p": 0.350, "3r": 0.270, "ftr": 0.270, "pf": 0.210, "tov": 0.135, "orb": 0.245, "xefg": 0.510}
        self.t_3m, self.t_3a, self.prof = np.zeros(self.n), np.zeros(self.n), {k: np.zeros(self.n) for k in self._PROF_KEYS}
        self.players: Dict[str, _PlayerTotalsState] = {}; self.team_rosters: Dict[str, set[str]] = {t: set() for t in self.teams}; self.team_seq: Dict[Tuple[int, str], int] = {}
        self.lg_o_w = self.lg_d_w = self.lg_bmin = self.lg_ftm = self.lg_fta_p = self.lg_p3m = self.lg_p3a = 0.0
        self.prev_lg_o36, self.prev_lg_d36, self.prev_lg_ft, self.prev_lg_p3 = 3.85, 2.55, 0.765, 0.355
        self.ref_pts: Dict[str, float] = {}; self.ref_fta: Dict[str, float] = {}; self.ref_n: Dict[str, float] = {}
        self.ref_pool_pts_mean = self.ref_pool_fta_mean = 0.0; self.cur_season: Optional[int] = None; self.last_date: Optional[date] = None
        self._reset_season_sched()

    def _reset_season_sched(self) -> None:
        self.gp = {t: 0 for t in self.teams}; self.last_game_d: Dict[str, Optional[date]] = {t: None for t in self.teams}
        self.last_venue: Dict[str, Optional[str]] = {t: None for t in self.teams}; self.last_was_away = {t: False for t in self.teams}
        self.recent_dates: Dict[str, Deque[date]] = {t: deque(maxlen=6) for t in self.teams}

    def league_baselines(self) -> Dict[str, float]:
        cfg, lp, pp = self.cfg, self.lg_prof, self.prev_lg_prof
        dn, df = cfg.lg_total_prior_games + self.lg_tot_n, cfg.lg_fast_prior_games + self.lg_fast_wt
        return {
            "league_season_avg_total_pit": (cfg.lg_total_prior_games * self.prev_lg_tot + self.lg_tot_sum) / dn,
            "lg_total_fast": (cfg.lg_fast_prior_games * self.prev_lg_tot + self.lg_fast_wsum) / df,
            "lg_fta_pit": (cfg.lg_total_prior_games * self.prev_lg_fta + self.lg_fta_sum) / dn,
            "lg_fta_fast": (cfg.lg_fast_prior_games * self.prev_lg_fta + self.lg_fast_fta_wsum) / df,
            "lg_ortg": self.lg_ortg_w / self.lg_poss_w if self.lg_poss_w >= 200.0 else self.prev_lg_ortg,
            "lg_pace": self.lg_pace_w / self.lg_pace_wt if self.lg_pace_wt >= 5.0 else self.prev_lg_pace,
            "lg_3p": lp["fg3m"] / lp["fg3a"] if lp["fg3a"] >= 500.0 else pp["3p"], "lg_3pa_rate": lp["fg3a"] / lp["fga"] if lp["fga"] >= 1500.0 else pp["3r"],
            "lg_ftr": lp["fta"] / lp["fga"] if lp["fga"] >= 1500.0 else pp["ftr"], "lg_pf": lp["pf"] / lp["poss"] if lp["poss"] >= 1500.0 else pp["pf"],
            "lg_tov": lp["tov"] / lp["poss"] if lp["poss"] >= 1500.0 else pp["tov"], "lg_orb": lp["orb"] / max(1.0, lp["orb"] + lp["drb"]) if (lp["orb"] + lp["drb"]) >= 1000.0 else pp["orb"],
            "lg_xefg": 0.5 * lp["sq_xpts"] / lp["sq_fga"] if lp["sq_fga"] >= 1500.0 else pp["xefg"],
            "lg_ft": self.lg_ftm / self.lg_fta_p if self.lg_fta_p >= 1000.0 else self.prev_lg_ft, "lg_p3": self.lg_p3m / self.lg_p3a if self.lg_p3a >= 1000.0 else self.prev_lg_p3,
        }

    def _solve_ratings(self) -> None:
        import numpy as np

        n = self.n
        sol_s = np.linalg.solve(self.A_s + self.reg_s, self.B_s + self.reg_s @ self.P_s)
        self.off_s = sol_s[:n] - np.mean(sol_s[:n], axis=0, keepdims=True)
        self.def_s = sol_s[n : 2 * n] - np.mean(sol_s[n : 2 * n], axis=0, keepdims=True)
        # Fast Ridge shrinks toward current slow ratings so (fast - slow) is pure orthogonal momentum
        p_fast = np.concatenate([self.off_s[:, :1], self.def_s[:, :1], np.array([[float(sol_s[-1, 0])]])], axis=0)
        sol_f = np.linalg.solve(self.A_f + self.reg_f, self.B_f + self.reg_f @ p_fast)
        self.off_f = sol_f[:n, 0] - float(np.mean(sol_f[:n, 0]))
        self.def_f = sol_f[n : 2 * n, 0] - float(np.mean(sol_f[n : 2 * n, 0]))
        ps = np.linalg.solve(self.A_p + self.reg_p, self.b_p + self.reg_p @ self.prior_p)
        self.pace_s = ps - float(np.mean(ps))
        pf = np.linalg.solve(self.A_pf + self.reg_pf, self.b_pf + self.reg_pf @ self.pace_s)
        self.pace_f = pf - float(np.mean(pf))
        k = self.cfg.ref_eb_k
        act_r = [r for r, nr in self.ref_n.items() if nr >= 5.0]
        if act_r:
            self.ref_pool_pts_mean = float(sum(self.ref_pts[r] / (self.ref_n[r] + k) for r in act_r) / len(act_r))
            self.ref_pool_fta_mean = float(sum(self.ref_fta[r] / (self.ref_n[r] + k) for r in act_r) / len(act_r))
        else:
            self.ref_pool_pts_mean = self.ref_pool_fta_mean = 0.0

    def advance_to_date(self, max_season: int, cur_d: date) -> None:
        cfg = self.cfg
        if self.cur_season is None:
            self.cur_season = max_season
        elif max_season > self.cur_season:
            self._solve_ratings(); lg = self.league_baselines()
            self.prev_lg_tot, self.prev_lg_fta = lg["league_season_avg_total_pit"], lg["lg_fta_pit"]
            self.prev_lg_ortg, self.prev_lg_pace = lg["lg_ortg"], lg["lg_pace"]
            self.prev_lg_prof = {"3p": lg["lg_3p"], "3r": lg["lg_3pa_rate"], "ftr": lg["lg_ftr"], "pf": lg["lg_pf"], "tov": lg["lg_tov"], "orb": lg["lg_orb"], "xefg": lg["lg_xefg"]}
            if self.lg_bmin >= 500.0:
                self.prev_lg_o36, self.prev_lg_d36 = 36.0 * self.lg_o_w / self.lg_bmin, 36.0 * self.lg_d_w / self.lg_bmin
            self.prev_lg_ft, self.prev_lg_p3 = lg["lg_ft"], lg["lg_p3"]
            c_r, c_p, c_pr = cfg.prior_season_carry, cfg.prior_pace_carry, cfg.profile_season_carry
            self.P_s[: self.n, :] = c_r * self.off_s; self.P_s[self.n : 2 * self.n, :] = c_r * self.def_s; self.P_s[-1, :] = 2.0
            self.prior_p = c_p * self.pace_s
            for arr in (self.A_s, self.B_s, self.A_f, self.B_f, self.A_p, self.b_p, self.A_pf, self.b_pf): arr.fill(0.0)
            self.lg_tot_sum = self.lg_tot_n = self.lg_fta_sum = self.lg_fast_wsum = self.lg_fast_fta_wsum = self.lg_fast_wt = 0.0
            self.lg_ortg_w = self.lg_poss_w = self.lg_pace_w = self.lg_pace_wt = 0.0
            for k in self.lg_prof: self.lg_prof[k] *= c_pr
            self.t_3m *= c_pr; self.t_3a *= c_pr
            for arr in self.prof.values(): arr *= c_pr
            for ps in self.players.values():
                if ps.last_s == self.cur_season and ps.s_gp > 0:
                    ps.prior_mpg, ps.prior_gp, ps.prior_team = ps.s_min / ps.s_gp, ps.s_gp, ps.tid
                elif ps.last_s < self.cur_season:
                    ps.prior_gp, ps.prior_mpg = int(ps.prior_gp * 0.5), ps.prior_mpg * 0.85
                ps.eff_min *= cfg.box_season_decay; ps.eff_o *= cfg.box_season_decay; ps.eff_d *= cfg.box_season_decay
                ps.car_ftm *= cfg.career_season_carry; ps.car_fta *= cfg.career_season_carry
                ps.car_3m *= cfg.career_season_carry; ps.car_3a *= cfg.career_season_carry
                ps.s_gp = 0; ps.s_min = ps.last_played_min = 0.0; ps.last_seq = -1; ps.dnp_last = False
            self.lg_o_w *= 0.5; self.lg_d_w *= 0.5; self.lg_bmin *= 0.5
            self.lg_ftm *= 0.5; self.lg_fta_p *= 0.5; self.lg_p3m *= 0.5; self.lg_p3a *= 0.5
            for r in list(self.ref_n):
                self.ref_pts[r] *= cfg.ref_season_carry; self.ref_fta[r] *= cfg.ref_season_carry; self.ref_n[r] *= cfg.ref_season_carry
            self._reset_season_sched(); self.cur_season = max_season; self.last_date = None

        if self.last_date is not None and (dd := max(0, (cur_d - self.last_date).days)) > 0:
            ds, df_ = math.pow(0.5, dd / cfg.slow_half_life_days), math.pow(0.5, dd / cfg.fast_half_life_days)
            dpr, dlf = math.pow(0.5, dd / cfg.profile_half_life_days), math.pow(0.5, dd / cfg.lg_fast_half_life_days)
            self.A_s *= ds; self.B_s *= ds; self.A_p *= ds; self.b_p *= ds
            self.A_f *= df_; self.B_f *= df_; self.A_pf *= df_; self.b_pf *= df_
            self.lg_fast_wsum *= dlf; self.lg_fast_fta_wsum *= dlf; self.lg_fast_wt *= dlf
            for arr in self.prof.values(): arr *= dpr
            for k in self.lg_prof: self.lg_prof[k] *= dpr
        self._solve_ratings()

    def _player_od_impact(self, season: int, tid: str, lg: Dict[str, float]) -> Tuple[float, float, float, float, float, float, float]:
        from ml.player_impact_helpers import absence_probability

        cfg, pids, lg_ft, lg_p3 = self.cfg, self.team_rosters.get(tid), lg["lg_ft"], lg["lg_p3"]
        if not pids:
            return 0.0, 0.0, 0.0, 0.0, 0.0, lg_ft, lg_p3
        lg_o36 = 36.0 * self.lg_o_w / self.lg_bmin if self.lg_bmin >= 500.0 else self.prev_lg_o36
        lg_d36 = 36.0 * self.lg_d_w / self.lg_bmin if self.lg_bmin >= 500.0 else self.prev_lg_d36
        seq, roster = self.team_seq.get((season, tid), 0), []
        for pid in pids:
            ps = self.players.get(pid)
            if ps is None or ps.tid != tid: continue
            if ps.last_s == season and ps.s_gp > 0:
                s_mpg = ps.s_min / ps.s_gp
                exp_m = 0.65 * s_mpg + 0.35 * (ps.ewma_mpg if ps.ewma_mpg > 0.0 else s_mpg)
                if ps.prior_gp >= 10 and ps.s_gp < 6:
                    w = ps.s_gp / 6.0; exp_m = w * exp_m + (1.0 - w) * ps.prior_mpg
                missed = max(0, (seq - 1) - ps.last_seq) if ps.last_seq >= 0 else seq
                p_abs = absence_probability(missed, ps.dnp_last, ps.last_played_min, exp_m, ps.s_gp, True, True, 28)
            elif ps.prior_gp >= 8 and ps.prior_team == tid and seq <= 4:
                exp_m, p_abs = ps.prior_mpg * (0.45 ** seq), (0.25 if seq > 0 else 0.0)
            else:
                continue
            if exp_m < 4.0: continue
            o_def = -1.35 + (-0.12 if ps.role == "G" else (0.05 if ps.role == "C" else 0.0))
            d_def = -1.25 + (-0.15 if ps.role == "G" else (0.20 if ps.role == "C" else 0.0))
            if ps.eff_min > 1e-6:
                sh = ps.eff_min / (ps.eff_min + cfg.box_shrink_min)
                o_v = max(-6.5, min(9.5, sh * ((36.0 / ps.eff_min) * ps.eff_o - lg_o36) + (1.0 - sh) * o_def))
                d_v = max(-6.5, min(9.5, sh * ((36.0 / ps.eff_min) * ps.eff_d - lg_d36) + (1.0 - sh) * d_def))
            else:
                o_v, d_v = o_def, d_def
            roster.append((exp_m, p_abs, o_v, d_v, (ps.car_ftm + cfg.eb_k_ft * lg_ft) / (ps.car_fta + cfg.eb_k_ft), (ps.car_3m + cfg.eb_k_3p * lg_p3) / (ps.car_3a + cfg.eb_k_3p)))
        if not roster:
            return 0.0, 0.0, 0.0, 0.0, 0.0, lg_ft, lg_p3
        roster.sort(key=lambda x: x[0], reverse=True)
        rem, h_o, h_d, a_o, a_d, vac_m, m_par, ft_n, p3_n, act_m, bo_n, bd_n, bm = 240.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for idx_r, (exp_m, p_abs, o_v, d_v, ft_sk, p3_sk) in enumerate(roster[:14]):
            mb = min(39.0, exp_m, rem); rem -= mb; ma, mv = mb * (1.0 - p_abs), mb * p_abs
            h_o += (mb / 48.0) * o_v; h_d += (mb / 48.0) * d_v
            a_o += (ma / 48.0) * o_v; a_d += (ma / 48.0) * d_v; vac_m += mv
            if idx_r >= 5 and ma > 0.5: bo_n += ma * o_v; bd_n += ma * d_v; bm += ma
            if mv > 0.1: m_par += (mv / 48.0) * max(0.0, (o_v + d_v) + 1.8)
            ft_n += ma * ft_sk; p3_n += ma * p3_sk; act_m += ma
        ro, rd = (bo_n / bm if bm > 10.0 else -1.6), (bd_n / bm if bm > 10.0 else -1.5)
        a_o += ((vac_m + rem) / 48.0) * ro; a_d += ((vac_m + rem) / 48.0) * rd
        h_o += (rem / 48.0) * ro; h_d += (rem / 48.0) * rd
        return a_o, a_d, h_o - a_o, h_d - a_d, m_par, (ft_n + 48.0 * lg_ft) / (act_m + 48.0), (p3_n + 48.0 * lg_p3) / (act_m + 48.0)

    def team_snapshot(self, season: int, tid: str, lg: Dict[str, float], *, extra: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
        cfg, i, pr, ex = self.cfg, self.idx[tid], self.prof, extra or {}
        pfga, pposs, porb = cfg.prior_fga_rate, cfg.prior_poss_rate, cfg.prior_orb_chances
        fga, ofga, poss, oposs, sq_f, sq_of = float(pr["fga"][i]), float(pr["o_fga"][i]), float(pr["poss"][i]), float(pr["o_poss"][i]), float(pr["sq_fga"][i]), float(pr["sq_ofga"][i])
        a_o, a_d, m_o, m_d, m_par, ft_sk, p3_sk = self._player_od_impact(season, tid, lg)
        return {
            "gp": float(self.gp[tid]), "non_gt_ortg": float(self.off_s[i, 0]), "non_gt_drtg": float(self.def_s[i, 0]),
            "zreg_drtg": float(self.def_s[i, 1]), "churn_adj_drtg": float(ex.get("churn_adj_drtg", self.def_s[i, 1])),
            "raw_ortg": float(self.off_s[i, 2]), "raw_drtg": float(self.def_s[i, 2]), "fast_ortg": float(self.off_f[i]), "fast_drtg": float(self.def_f[i]),
            "pace_eff": float(self.pace_s[i]), "fast_pace_eff": float(self.pace_f[i]),
            "three_rate_off": (float(pr["fg3a"][i]) + pfga * lg["lg_3pa_rate"]) / (fga + pfga), "three_rate_def": (float(pr["o_fg3a"][i]) + pfga * lg["lg_3pa_rate"]) / (ofga + pfga),
            "ftr_off": (float(pr["fta"][i]) + pfga * lg["lg_ftr"]) / (fga + pfga), "ftr_def": (float(pr["o_fta"][i]) + pfga * lg["lg_ftr"]) / (ofga + pfga),
            "pf_rate_def": (float(pr["pf"][i]) + pposs * lg["lg_pf"]) / (oposs + pposs),
            "tov_off": (float(pr["tov"][i]) + pposs * lg["lg_tov"]) / (poss + pposs), "tov_def": (float(pr["o_tov"][i]) + pposs * lg["lg_tov"]) / (oposs + pposs),
            "orb_off": (float(pr["orb"][i]) + porb * lg["lg_orb"]) / (float(pr["orb"][i]) + float(pr["o_drb"][i]) + porb), "orb_def": (float(pr["o_orb"][i]) + porb * lg["lg_orb"]) / (float(pr["o_orb"][i]) + float(pr["drb"][i]) + porb),
            "def_3opp_luck": float(pr["def_3luck_num"][i]) / (oposs + 350.0) * 100.0, "off_3p_luck": float(pr["off_3luck_num"][i]) / (poss + 350.0) * 100.0,
            "roster_true_ft_skill": ft_sk, "roster_true_3p_skill": p3_sk,
            "xefg_off": (0.5 * float(pr["sq_xpts"][i]) + pfga * lg["lg_xefg"]) / (sq_f + pfga) if sq_f > 1.0 else lg["lg_xefg"], "xefg_def": (0.5 * float(pr["sq_oxpts"][i]) + pfga * lg["lg_xefg"]) / (sq_of + pfga) if sq_of > 1.0 else lg["lg_xefg"],
            "active_orapm": a_o, "active_drapm": a_d, "missing_orapm": m_o, "missing_drapm": m_d, "missing_par": m_par,
            "playoff_elim": float(ex.get("playoff_elim", 0.0)), "clinched_seed_lock": float(ex.get("clinched_seed_lock", 0.0)),
            "late_rest_mode": float(ex.get("late_rest_mode", 0.0)), "cutline_urgency": float(ex.get("cutline_urgency", 0.0)), "roster_churn_l1": float(ex.get("roster_churn_l1", 0.0)),
        }

    def ref_crew_features(self, officials: Sequence[str]) -> Tuple[float, float]:
        if not officials: return 0.0, 0.0
        k = self.cfg.ref_eb_k
        pts = sum(self.ref_pts.get(r, 0.0) / (self.ref_n.get(r, 0.0) + k) for r in officials) / len(officials)
        fta = sum(self.ref_fta.get(r, 0.0) / (self.ref_n.get(r, 0.0) + k) for r in officials) / len(officials)
        return float(pts - self.ref_pool_pts_mean), float(fta - self.ref_pool_fta_mean)

    def team_sched_ctx(self, tid: str, cur_d: date, venue_tid: str, is_away: bool, is_neutral: bool) -> Tuple[float, float, float, float, float]:
        prev_d = self.last_game_d[tid]
        rest = 3.0 if prev_d is None else float(max(0, min(7, (cur_d - prev_d).days - 1)))
        b2b = 1.0 if (prev_d is not None and (cur_d - prev_d).days == 1) else 0.0
        rb2b = 1.0 if (b2b > 0.5 and is_away and self.last_was_away[tid] and not is_neutral) else 0.0
        is_34 = 1.0 if sum(1 for d0 in self.recent_dates[tid] if 1 <= (cur_d - d0).days <= 3) >= 2 else 0.0
        w2e = max(0.0, float((self.geo.get(venue_tid) or {}).get("tz_offset", -5)) - float((self.geo.get(self.last_venue[tid] or tid) or {}).get("tz_offset", -5))) if (not is_neutral and prev_d is not None and (cur_d - prev_d).days <= 3) else 0.0
        return rest, b2b, rb2b, is_34, w2e

    def ingest_date(
        self, cur_d: date, day_rows: List[Any], st_map: Dict[str, Dict[str, float]],
        sq_map: Dict[str, Tuple[float, float, float, float]], pb_day: Dict[Tuple[str, str], List[Any]], ref_map: Dict[str, List[str]],
    ) -> None:
        import numpy as np
        from ml.darko_allocator import coarse_role
        from ml.features_pit_helpers import rank1_od_update

        cfg, lg = self.cfg, self.league_baselines()
        lg_tot_f, lg_fta_f, lg_ortg, lg_pace, lg_3p = lg["lg_total_fast"], lg["lg_fta_fast"], lg["lg_ortg"], lg["lg_pace"], lg["lg_3p"]
        for r in day_rows:
            gid, s, stype, ht, at = str(r.game_id), int(r.season), int(r.season_type), str(r.home_team), str(r.away_team)
            hi, ai, hs, as_ = self.idx[ht], self.idx[at], float(r.home_score), float(r.away_score)
            poss = max(75.0, min(125.0, 0.5 * (float(r.home_poss_est) + float(r.away_poss_est))))
            wt, hca_sgn = (0.85 if stype == 3 else 1.0), (0.0 if bool(r.is_neutral) else 1.0)
            h_raw, a_raw = 100.0 * hs / poss, 100.0 * as_ / poss
            st = st_map.get(gid)
            h_ng, a_ng = (100.0 * st["cng_hp"] / st["cng_po"], 100.0 * st["cng_ap"] / st["cng_po"]) if (st and st.get("cng_po", 0.0) >= 35.0) else (h_raw, a_raw)
            h_3exp = (self.t_3m[hi] + cfg.prior_skill_3p_fga * lg_3p) / (self.t_3a[hi] + cfg.prior_skill_3p_fga)
            a_3exp = (self.t_3m[ai] + cfg.prior_skill_3p_fga * lg_3p) / (self.t_3a[ai] + cfg.prior_skill_3p_fga)
            h_3l, a_3l = 3.0 * (float(r.home_fg3m) - float(r.home_fg3a) * h_3exp), 3.0 * (float(r.away_fg3m) - float(r.away_fg3a) * a_3exp)
            yh = np.array([h_ng - lg_ortg, h_raw - 0.65 * (100.0 * h_3l / poss) - lg_ortg, h_raw - lg_ortg])
            ya = np.array([a_ng - lg_ortg, a_raw - 0.65 * (100.0 * a_3l / poss) - lg_ortg, a_raw - lg_ortg])
            rank1_od_update(self.A_s, self.B_s, hi, ai, self.n, hca_sgn, wt, yh, ya)
            rank1_od_update(self.A_f, self.B_f, hi, ai, self.n, hca_sgn, wt, yh[:1], ya[:1])
            dp = poss - lg_pace
            for Am, bv in ((self.A_p, self.b_p), (self.A_pf, self.b_pf)):
                Am[hi, hi] += wt; Am[ai, ai] += wt; Am[hi, ai] += wt; Am[ai, hi] += wt; bv[hi] += wt * dp; bv[ai] += wt * dp
            if stype == 2:
                tot, fta_t = hs + as_, float(r.home_fta) + float(r.away_fta)
                self.lg_tot_sum += tot; self.lg_tot_n += 1.0; self.lg_fta_sum += fta_t
                self.lg_fast_wsum += tot; self.lg_fast_fta_wsum += fta_t; self.lg_fast_wt += 1.0
                for ref in ref_map.get(gid, ()):
                    self.ref_pts[ref] = self.ref_pts.get(ref, 0.0) + (tot - lg_tot_f)
                    self.ref_fta[ref] = self.ref_fta.get(ref, 0.0) + (fta_t - lg_fta_f)
                    self.ref_n[ref] = self.ref_n.get(ref, 0.0) + 1.0
                self.gp[ht] += 1; self.gp[at] += 1
            self.lg_ortg_w += wt * (hs + as_) * 100.0; self.lg_poss_w += wt * 2.0 * poss; self.lg_pace_w += wt * poss; self.lg_pace_wt += wt
            lp, pr = self.lg_prof, self.prof
            h_v = (r.home_fga, r.home_fg3m, r.home_fg3a, r.home_fta, r.home_tov, r.home_orb, r.home_drb, r.home_pf)
            a_v = (r.away_fga, r.away_fg3m, r.away_fg3a, r.away_fta, r.away_tov, r.away_orb, r.away_drb, r.away_pf)
            for lk, hv, av in zip(("fga", "fg3m", "fg3a", "fta", "tov", "orb", "drb", "pf"), h_v, a_v): lp[lk] += float(hv) + float(av)
            lp["poss"] += 2.0 * poss; self.t_3m[hi] += float(r.home_fg3m); self.t_3a[hi] += float(r.home_fg3a); self.t_3m[ai] += float(r.away_fg3m); self.t_3a[ai] += float(r.away_fg3a)
            for ti, own, opp, dl, ol in ((hi, h_v, a_v, a_3l, h_3l), (ai, a_v, h_v, h_3l, a_3l)):
                for k, v in zip(("fga", "fg3m", "fg3a", "fta", "tov", "orb", "drb", "pf"), own): pr[k][ti] += float(v)
                for k, v in zip(("o_fga", "o_fg3m", "o_fg3a", "o_fta", "o_tov", "o_orb", "o_drb", "o_pf"), opp): pr[k][ti] += float(v)
                pr["poss"][ti] += poss; pr["o_poss"][ti] += poss; pr["def_3luck_num"][ti] += dl; pr["off_3luck_num"][ti] += ol
            if (sq := sq_map.get(gid)) is not None:
                hx, hf, ax_, af = sq
                pr["sq_xpts"][hi] += hx; pr["sq_fga"][hi] += hf; pr["sq_oxpts"][hi] += ax_; pr["sq_ofga"][hi] += af
                pr["sq_xpts"][ai] += ax_; pr["sq_fga"][ai] += af; pr["sq_oxpts"][ai] += hx; pr["sq_ofga"][ai] += hf
                lp["sq_xpts"] += hx + ax_; lp["sq_fga"] += hf + af
            for tid, is_a in ((ht, False), (at, True)):
                self.last_game_d[tid], self.last_venue[tid], self.last_was_away[tid] = cur_d, ht, is_a
                self.recent_dates[tid].append(cur_d)
                seq_v = self.team_seq.get((s, tid), 0); self.team_seq[(s, tid)] = seq_v + 1
                for pid, pos, mins, ob, db, dnp, ftm, fta, f3m, f3a in pb_day.get((gid, tid), ()):
                    ps = self.players.get(pid)
                    if ps is None:
                        ps = _PlayerTotalsState(pid, coarse_role(pos), tid, s); self.players[pid] = ps
                    elif ps.tid != tid:
                        self.team_rosters.get(ps.tid, set()).discard(pid); ps.tid = tid
                    self.team_rosters.setdefault(tid, set()).add(pid); ps.last_s = s
                    if dnp or mins <= 0.0:
                        ps.dnp_last = True; continue
                    ps.dnp_last = False; ps.last_seq = seq_v; ps.last_played_min = mins; ps.s_gp += 1; ps.s_min += mins
                    ps.ewma_mpg = mins if ps.ewma_mpg <= 0.0 else (0.86 * ps.ewma_mpg + 0.14 * mins)
                    ps.eff_min = min(cfg.box_max_eff_min, ps.eff_min * cfg.box_within_decay + mins)
                    ps.eff_o = ps.eff_o * cfg.box_within_decay + ob; ps.eff_d = ps.eff_d * cfg.box_within_decay + db
                    ps.car_ftm += ftm; ps.car_fta += fta; ps.car_3m += f3m; ps.car_3a += f3a
                    self.lg_o_w += ob; self.lg_d_w += db; self.lg_bmin += mins; self.lg_ftm += ftm; self.lg_fta_p += fta; self.lg_p3m += f3m; self.lg_p3a += f3a
        self.last_date = cur_d


def _prepare_aux_inputs(
    games_df: Optional["pd.DataFrame"], player_box_df: Optional["pd.DataFrame"],
    stints_df: Optional["pd.DataFrame"], shot_quality_df: Optional["pd.DataFrame"],
    totals_mkt_df: Optional["pd.DataFrame"], raw_dir: Path,
) -> Tuple["pd.DataFrame", Dict[str, Dict[str, float]], Dict[str, Tuple[float, float, float, float]], Dict[str, Dict[Tuple[str, str], List[Any]]], Dict[str, List[str]], Dict[str, Dict[str, float]]]:
    import numpy as np, pandas as pd
    from ml.darko_allocator import DARKO_STAT_COLS, W_DBPM_DARKO, W_OBPM_DARKO
    from ml.four_factors_skill_pit import aggregate_stints_non_gt

    rp = Path(raw_dir)
    g = games_df.copy() if games_df is not None else pd.read_parquet(rp / "canonical_games.parquet")
    pb = player_box_df if player_box_df is not None else pd.read_parquet(rp / "canonical_player_box.parquet")
    st = stints_df if stints_df is not None else (pd.read_parquet(rp / "pbp_stints_2019_2027.parquet") if (rp / "pbp_stints_2019_2027.parquet").is_file() else None)
    sq = shot_quality_df if shot_quality_df is not None else (pd.read_parquet(rp / "pit_shot_quality.parquet") if (rp / "pit_shot_quality.parquet").is_file() else None)
    tm = totals_mkt_df if totals_mkt_df is not None else (pd.read_parquet(rp / "historical_market_totals.parquet") if (rp / "historical_market_totals.parquet").is_file() else None)
    st_map = aggregate_stints_non_gt(st) if st is not None else {}
    sq_map = {str(r.game_id): (float(r.x_fg_pts_sp), float(r.fga), float(r.opp_x_fg_pts_sp), float(r.opp_fga)) for r in sq[sq["is_home"] == 1][["game_id", "x_fg_pts_sp", "fga", "opp_x_fg_pts_sp", "opp_fga"]].itertuples(index=False)} if (sq is not None and not sq.empty) else {}
    pb_by_date: Dict[str, Dict[Tuple[str, str], List[Any]]] = {}
    if pb is not None and not pb.empty:
        p2 = pb[pb["season_type"].isin([2, 3])]
        mat = p2[list(DARKO_STAT_COLS)].to_numpy(dtype=np.float64)
        ob, db = mat @ W_OBPM_DARKO, mat @ W_DBPM_DARKO
        for d, gi, ti, pi, po, mi, ov, dv, dn, fm, fa, f3m, f3a in zip(
            p2["game_date"].astype(str).str[:10].tolist(), p2["game_id"].astype(str).tolist(), p2["team_id"].astype(str).tolist(),
            p2["player_id"].astype(str).tolist(), p2["position"].astype(str).tolist(), p2["minutes"].to_numpy(dtype=np.float64),
            ob, db, p2["did_not_play"].astype(bool).to_numpy(), mat[:, 9], mat[:, 10], mat[:, 6], mat[:, 7],
        ):
            pb_by_date.setdefault(d, {}).setdefault((gi, ti), []).append((pi, po, float(mi), float(ov), float(dv), bool(dn), float(fm), float(fa), float(f3m), float(f3a)))
    ref_map: Dict[str, List[str]] = {}
    if tm is not None and not tm.empty and "officials" in tm.columns:
        for gi, offs in zip(tm["game_id"].astype(str).tolist(), tm["officials"].tolist()):
            arr = offs.tolist() if isinstance(offs, np.ndarray) else (offs if isinstance(offs, list) else [])
            if arr: ref_map[gi] = [str(x) for x in arr]
    aux_game: Dict[str, Dict[str, float]] = {}
    for fn, cols in (
        ("pit_turnover_v8.parquet", ["home_churn_adj_drtg", "away_churn_adj_drtg", "home_roster_churn_l1", "away_roster_churn_l1"]),
        ("pit_seeding_v8.parquet", ["home_playoff_elim", "away_playoff_elim", "home_clinched_seed_lock", "away_clinched_seed_lock", "home_late_rest_mode", "away_late_rest_mode", "home_cutline_urgency", "away_cutline_urgency"]),
        ("pit_nba_context.parquet", ["is_national_tv", "is_nba_cup"]),
    ):
        fp = rp / fn
        if fp.is_file():
            for row_t in pd.read_parquet(fp, columns=["game_id"] + cols).itertuples(index=False):
                d = aux_game.setdefault(str(row_t.game_id), {})
                for idx_c, c in enumerate(cols): d[c] = float(row_t[idx_c + 1])
    return g, st_map, sq_map, pb_by_date, ref_map, aux_game


def compute_pit_totals_features(
    games_df: Optional["pd.DataFrame"] = None, player_box_df: Optional["pd.DataFrame"] = None, *,
    stints_df: Optional["pd.DataFrame"] = None, shot_quality_df: Optional["pd.DataFrame"] = None,
    totals_mkt_df: Optional["pd.DataFrame"] = None, raw_dir: Path = RAW_DATA_DIR,
    config: Optional[TotalsFeatureConfig] = None, target_season_types: Sequence[int] = (2,),
) -> "pd.DataFrame":
    """Build strictly PIT (`game_date < d`) even-symmetric Totals features across 2015-2027."""
    import pandas as pd
    from ml.features_pit_helpers import _parse_iso_date, load_arenas_geo

    cfg = config or TotalsFeatureConfig()
    g, st_map, sq_map, pb_by_date, ref_map, aux_game = _prepare_aux_inputs(games_df, player_box_df, stints_df, shot_quality_df, totals_mkt_df, Path(raw_dir))
    geo = load_arenas_geo()
    ordered = g[g["season_type"].isin([2, 3] if cfg.include_prior_playoffs else [2])].copy()
    ordered["game_date"] = ordered["game_date"].astype(str).str[:10]
    ordered = ordered.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if ordered.empty: return pd.DataFrame()
    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)) | set(geo))
    state, target_st, records = _ChronologicalTotalsState(teams, cfg, geo), set(int(x) for x in target_season_types), []
    _aux_k = ("churn_adj_drtg", "roster_churn_l1", "playoff_elim", "clinched_seed_lock", "late_rest_mode", "cutline_urgency")
    for gdate, grp in ordered.groupby("game_date", sort=True):
        d_str, cur_d, day_rows = str(gdate), _parse_iso_date(str(gdate)), list(grp.itertuples(index=False))
        state.advance_to_date(max(int(r.season) for r in day_rows), cur_d); lg = state.league_baselines()
        for r in day_rows:
            if int(r.season_type) not in target_st: continue
            gid, s, ht, at, is_n = str(r.game_id), int(r.season), str(r.home_team), str(r.away_team), bool(r.is_neutral)
            ax = aux_game.get(gid, {})
            hx = {k: ax.get(f"home_{k}", state.def_s[state.idx[ht], 1] if k == "churn_adj_drtg" else 0.0) for k in _aux_k}
            ax_t = {k: ax.get(f"away_{k}", state.def_s[state.idx[at], 1] if k == "churn_adj_drtg" else 0.0) for k in _aux_k}
            hr, hb, hrb, h34, hw2e = state.team_sched_ctx(ht, cur_d, ht, False, is_n)
            ar, ab, arb, a34, aw2e = state.team_sched_ctx(at, cur_d, ht, True, is_n)
            is_alt = 1.0 if (float((geo.get(ht) or {}).get("elev_ft", 0.0)) >= 4000.0 and not is_n) else 0.0
            r_pts, r_fta = state.ref_crew_features(ref_map.get(gid, ()))
            feats = compute_totals_matchup_features(
                state.team_snapshot(s, ht, lg, extra=hx), state.team_snapshot(s, at, lg, extra=ax_t), lg,
                is_neutral=is_n, is_national_tv=ax.get("is_national_tv", 0.0), is_nba_cup=ax.get("is_nba_cup", 0.0),
                is_altitude_venue=is_alt, abs_w2e_jetlag=hw2e + aw2e, home_b2b=hb, away_b2b=ab,
                home_road_b2b=hrb, away_road_b2b=arb, home_3in4=h34, away_3in4=a34,
                home_rest=hr, away_rest=ar, ref_crew_pts_resid=r_pts, ref_crew_fta_resid=r_fta,
            )
            act_tot = float(r.home_score) + float(r.away_score)
            feats.update({"game_id": gid, "season": s, "season_type": int(r.season_type), "game_date": d_str, "home_team": ht, "away_team": at, "is_neutral": int(is_n), "actual_total": act_tot, "total_resid": act_tot - lg["league_season_avg_total_pit"]})
            records.append(feats)
        state.ingest_date(cur_d, day_rows, st_map, sq_map, pb_by_date.get(d_str, {}), ref_map)
    return pd.DataFrame(records)


def build_or_load_pit_totals(*, raw_dir: Path = RAW_DATA_DIR, cache_path: Path = DEFAULT_PIT_TOTALS_CACHE, force_rebuild: bool = False, config: Optional[TotalsFeatureConfig] = None) -> "pd.DataFrame":
    import pandas as pd
    cp = Path(cache_path)
    if not force_rebuild and cp.is_file():
        return pd.read_parquet(cp)
    df = compute_pit_totals_features(raw_dir=Path(raw_dir), config=config)
    cp.parent.mkdir(parents=True, exist_ok=True); tmp = cp.with_suffix(".parquet.tmp"); df.to_parquet(tmp, index=False); tmp.replace(cp)
    return df


def export_latest_team_totals_v10(
    season: int = 2027, games_df: Optional["pd.DataFrame"] = None, raw_dir: Path = RAW_DATA_DIR, *,
    player_box_df: Optional["pd.DataFrame"] = None, stints_df: Optional["pd.DataFrame"] = None,
    shot_quality_df: Optional["pd.DataFrame"] = None, totals_mkt_df: Optional["pd.DataFrame"] = None,
    as_of_date: Optional[str] = None, config: Optional[TotalsFeatureConfig] = None,
) -> Dict[str, Any]:
    """Export pure-JSON per-team totals snapshots, league baselines & PIT referee stats (`< as_of_date`)."""
    import pandas as pd
    from ml.features_pit_helpers import _parse_iso_date, load_arenas_geo

    cfg, rp = config or TotalsFeatureConfig(), Path(raw_dir)
    g, st_map, sq_map, pb_by_date, ref_map, _ = _prepare_aux_inputs(games_df, player_box_df, stints_df, shot_quality_df, totals_mkt_df, rp)
    g["game_date"] = g["game_date"].astype(str).str[:10]
    if as_of_date is not None:
        cut = str(as_of_date)[:10]; g = g[g["game_date"] < cut].copy(); pb_by_date = {d: v for d, v in pb_by_date.items() if d < cut}
    geo = load_arenas_geo()
    ordered = g[g["season_type"].isin([2, 3] if cfg.include_prior_playoffs else [2])].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)) | set(geo))
    state, last_d = _ChronologicalTotalsState(teams, cfg, geo), None
    for gdate, grp in ordered.groupby("game_date", sort=True):
        d_str, cur_d, day_rows = str(gdate), _parse_iso_date(str(gdate)), list(grp.itertuples(index=False))
        state.advance_to_date(max(int(r.season) for r in day_rows), cur_d)
        state.ingest_date(cur_d, day_rows, st_map, sq_map, pb_by_date.get(d_str, {}), ref_map); last_d = cur_d
    target_d = _parse_iso_date(as_of_date) if as_of_date is not None else (last_d or date.today())
    state.advance_to_date(int(season), target_d)
    lg, t_str, team_extra = state.league_baselines(), str(target_d), {}
    gid_teams = {str(r.game_id): (str(r.home_team), str(r.away_team)) for r in (games_df if games_df is not None else pd.read_parquet(rp / "canonical_games.parquet"))[["game_id", "home_team", "away_team"]].itertuples(index=False)}
    for fn, cols in (
        ("pit_turnover_v8.parquet", [("churn_adj_drtg", "home_churn_adj_drtg", "away_churn_adj_drtg"), ("roster_churn_l1", "home_roster_churn_l1", "away_roster_churn_l1")]),
        ("pit_seeding_v8.parquet", [("playoff_elim", "home_playoff_elim", "away_playoff_elim"), ("clinched_seed_lock", "home_clinched_seed_lock", "away_clinched_seed_lock"), ("late_rest_mode", "home_late_rest_mode", "away_late_rest_mode"), ("cutline_urgency", "home_cutline_urgency", "away_cutline_urgency")]),
    ):
        fp = rp / fn
        if fp.is_file():
            sub = pd.read_parquet(fp, columns=["game_id", "game_date"] + [c for _, hc, ac in cols for c in (hc, ac)])
            sub["game_date"] = sub["game_date"].astype(str).str[:10]
            for r in sub[sub["game_date"] <= t_str].sort_values("game_date").itertuples(index=False):
                if (ht_at := gid_teams.get(str(r.game_id))) is None: continue
                ht_s, at_s = ht_at
                for k, hc, ac in cols:
                    team_extra.setdefault(ht_s, {})[k] = float(getattr(r, hc)); team_extra.setdefault(at_s, {})[k] = float(getattr(r, ac))
    k_ref = cfg.ref_eb_k
    return {
        "season": int(season), "as_of_date": t_str,
        "league_baselines": {k: round(float(v), 8) for k, v in lg.items()},
        "teams": {t: {k: round(float(v), 8) for k, v in state.team_snapshot(int(season), t, lg, extra=team_extra.get(t)).items()} for t in teams},
        "team_sched": {t: {"last_game_date": str(state.last_game_d[t]) if state.last_game_d[t] else None, "last_venue": state.last_venue[t], "last_was_away": bool(state.last_was_away[t]), "recent_dates": [str(d0) for d0 in state.recent_dates[t]]} for t in teams},
        "referees": {r: {"pts_resid": round(state.ref_pts.get(r, 0.0) / (n + k_ref) - state.ref_pool_pts_mean, 6), "fta_resid": round(state.ref_fta.get(r, 0.0) / (n + k_ref) - state.ref_pool_fta_mean, 6), "eff_games": round(n, 2)} for r, n in sorted(state.ref_n.items()) if n >= 5.0},
    }


def fit_totals_linear_experts(df_tr: "pd.DataFrame", features: Sequence[str], *, ridge_alpha: float = 300.0, huber_eps: float = 2.0, exp_decay: float = 0.75) -> Dict[str, Any]:
    import numpy as np
    from sklearn.linear_model import HuberRegressor, Ridge

    feats = list(features)
    X_raw, y, seasons = df_tr[feats].to_numpy(dtype=np.float64), df_tr["total_resid"].to_numpy(dtype=np.float64), df_tr["season"].to_numpy(dtype=np.int64)
    sw = np.power(float(exp_decay), (int(np.max(seasons)) - seasons).astype(np.float64)); sw = sw / max(1e-12, float(np.mean(sw)))
    means = np.mean(X_raw, axis=0)
    for j, f in enumerate(feats):
        if f in VENUE_ZERO_ON_NEUTRAL_TOTALS: means[j] = 0.0
    stds = np.where((st_v := np.std(X_raw, axis=0)) < 1e-8, 1.0, st_v); Xs = (X_raw - means) / stds
    ridge = Ridge(alpha=float(ridge_alpha), fit_intercept=True).fit(Xs, y, sample_weight=sw)
    huber = HuberRegressor(epsilon=float(huber_eps), alpha=float(ridge_alpha), max_iter=500, fit_intercept=True).fit(Xs, y, sample_weight=sw)
    return {"features": feats, "means": means, "stds": stds, "ridge": {"coef": ridge.coef_.astype(np.float64), "intercept": float(ridge.intercept_), "sigma": float(np.sqrt(np.average((y - ridge.predict(Xs)) ** 2, weights=sw)))}, "huber": {"coef": huber.coef_.astype(np.float64), "intercept": float(huber.intercept_), "sigma": float(np.sqrt(np.average((y - huber.predict(Xs)) ** 2, weights=sw)))}}


def combine_totals_experts(fit: Dict[str, Any], w_ridge: float) -> Dict[str, Any]:
    wr = max(0.0, min(1.0, float(w_ridge))); wh = 1.0 - wr
    return {"features": list(fit["features"]), "means": fit["means"], "stds": fit["stds"], "coef": wr * fit["ridge"]["coef"] + wh * fit["huber"]["coef"], "intercept": float(wr * fit["ridge"]["intercept"] + wh * fit["huber"]["intercept"]), "sigma": float(wr * fit["ridge"]["sigma"] + wh * fit["huber"]["sigma"]), "w_ridge": wr, "w_huber": wh}


def predict_totals_from_comb(df: "pd.DataFrame", comb: Dict[str, Any]) -> Tuple["np.ndarray", "np.ndarray"]:
    import numpy as np

    feats, X = comb["features"], df[comb["features"]].to_numpy(dtype=np.float64).copy()
    if "is_neutral" in df.columns and np.any(nm := df["is_neutral"].to_numpy(dtype=np.float64) > 0.5):
        for j, f in enumerate(feats):
            if f in VENUE_ZERO_ON_NEUTRAL_TOTALS: X[nm, j] = 0.0
    resid = ((X - comb["means"]) / comb["stds"]) @ comb["coef"] + float(comb["intercept"])
    return df["league_season_avg_total_pit"].to_numpy(dtype=np.float64) + resid, resid


def compute_totals_metrics(actual_total: Sequence[float], pred_total: Sequence[float]) -> Dict[str, float]:
    import numpy as np

    y, p = np.asarray(actual_total, dtype=np.float64), np.asarray(pred_total, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(p); err = y[m] - p[m]
    return {"n_games": int(np.sum(m)), "mae": round(float(np.mean(np.abs(err))), 4) if len(err) else 0.0, "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4) if len(err) else 0.0, "bias": round(float(np.mean(p[m] - y[m])), 4) if len(err) else 0.0, "corr": round(float(np.corrcoef(y[m], p[m])[0, 1]), 5) if len(err) > 2 else 0.0}


def compute_ou_hit_rates(
    actual_total: Sequence[float], pred_total: Sequence[float], line_ou: Sequence[float],
    *, thresholds: Sequence[float] = (0.0, 2.0, 3.0, 4.0, 5.0),
) -> Dict[str, Dict[str, Any]]:
    import numpy as np

    y, p, ln = np.asarray(actual_total, dtype=np.float64), np.asarray(pred_total, dtype=np.float64), np.asarray(line_ou, dtype=np.float64)
    valid = np.isfinite(y) & np.isfinite(p) & np.isfinite(ln)
    y, p, ln = y[valid], p[valid], ln[valid]; edge, out = p - ln, {}
    for th in thresholds:
        key = "all" if th <= 0.0 else f"edge_ge_{int(th)}pt"
        mask = (np.abs(edge) >= th) & (y != ln) & (edge != 0.0)
        wins = int(np.sum(((edge[mask] > 0.0) & (y[mask] > ln[mask])) | ((edge[mask] < 0.0) & (y[mask] < ln[mask]))))
        n_dec, n_push = int(np.sum(mask)), int(np.sum((np.abs(edge) >= th) & (y == ln)))
        losses = n_dec - wins
        out[key] = {"wins": wins, "losses": losses, "pushes": n_push, "n_decided": n_dec, "hit_rate_pct": round(100.0 * wins / n_dec, 2) if n_dec else 0.0, "roi_110_pct": round(100.0 * (wins * (100.0 / 110.0) - losses) / n_dec, 2) if n_dec else 0.0}
    return out


def build_totals_pure_json_artifact(
    comb: Dict[str, Any], *, train_seasons: Sequence[int], val_seasons: Sequence[int],
    holdout_seasons: Sequence[int], sigma_total: float, default_league_avg_total: float,
    metrics: Dict[str, Dict[str, float]], metadata: Optional[Dict[str, Any]] = None,
) -> ModelArtifact:
    lb = LinearBlock(features=list(comb["features"]), coef=[round(float(x), 8) for x in comb["coef"]], mean=[round(float(x), 8) for x in comb["means"]], std=[round(float(x), 8) for x in comb["stds"]], intercept=round(float(comb["intercept"]), 8))
    meta = {"model_family": "nba_totals_v1", "symmetry": "even_neutral_exact", "target": "total_resid = actual_total - league_season_avg_total_pit", "default_league_avg_total": round(float(default_league_avg_total), 4), "ou_tier_rules": {"strong_edge_pts": 4.0, "lean_edge_pts": 2.0}, "venue_zero_on_neutral": sorted(VENUE_ZERO_ON_NEUTRAL_TOTALS), "market_totals_excluded": True, **(metadata or {})}
    art = ModelArtifact(kind="nba_regseason_v7", version="1.0.0", trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), train_seasons=[int(s) for s in train_seasons], val_seasons=[int(s) for s in val_seasons], holdout_seasons=[int(s) for s in holdout_seasons], link="probit", sigma_margin=round(float(sigma_total), 4), linear=lb, margin_linear=lb, calibration={"home": CalibrationBlock(temp=1.0, intercept=0.0), "neutral": CalibrationBlock(temp=1.0, intercept=0.0)}, metrics=metrics, metadata=meta)
    return art.model_copy(update={"sha256": compute_artifact_sha256(art)})


def build_totals_market_artifact(
    fund_artifact: ModelArtifact, *, w_model_early: float, w_model_late: float, w_ou_move: float,
    blend_intercept: float, gp_threshold: float, sigma_total: float, train_seasons: Sequence[int],
    val_seasons: Sequence[int], holdout_seasons: Sequence[int], metrics: Dict[str, Dict[str, float]],
    metadata: Optional[Dict[str, Any]] = None,
) -> ModelArtifact:
    lb = LinearBlock(features=["model_resid_early", "market_resid_early", "model_resid_late", "market_resid_late", "ou_move"], coef=[round(float(w_model_early), 8), round(1.0 - float(w_model_early), 8), round(float(w_model_late), 8), round(1.0 - float(w_model_late), 8), round(float(w_ou_move), 8)], mean=[0.0, 0.0, 0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0, 1.0, 1.0], intercept=round(float(blend_intercept), 8))
    meta = {"model_family": "nba_totals_v1_market", "symmetry": "even_neutral_exact", "target": "total_resid = actual_total - league_season_avg_total_pit", "default_league_avg_total": fund_artifact.metadata.get("default_league_avg_total", 226.0), "gp_threshold": float(gp_threshold), "ou_tier_rules": {"strong_edge_pts": 2.5, "lean_edge_pts": 1.25}, "fundamental_linear": fund_artifact.linear.model_dump(mode="json"), "fundamental_calibration": {k: v.model_dump(mode="json") for k, v in fund_artifact.calibration.items()}, "market_blend": {"w_model_early": round(float(w_model_early), 6), "w_model_late": round(float(w_model_late), 6), "w_ou_move": round(float(w_ou_move), 6), "intercept": round(float(blend_intercept), 6), "gp_threshold": float(gp_threshold)}, **(metadata or {})}
    art = ModelArtifact(kind="nba_regseason_v7", version="1.0.0", trained_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), train_seasons=[int(s) for s in train_seasons], val_seasons=[int(s) for s in val_seasons], holdout_seasons=[int(s) for s in holdout_seasons], link="probit", sigma_margin=round(float(sigma_total), 4), linear=lb, margin_linear=lb, calibration={"home": CalibrationBlock(temp=1.0, intercept=0.0), "neutral": CalibrationBlock(temp=1.0, intercept=0.0)}, metrics=metrics, metadata=meta)
    return art.model_copy(update={"sha256": compute_artifact_sha256(art)})


def score_totals_dataframe(artifact: ModelArtifact, df: "pd.DataFrame", *, use_market_ou: bool = False) -> "np.ndarray":
    import numpy as np

    preds, has_ou = np.empty(len(df), dtype=np.float64), use_market_ou and ("over_under" in df.columns)
    for i, rec in enumerate(df.to_dict(orient="records")):
        mkt = float(rec["over_under"]) if (has_ou and rec.get("over_under") == rec.get("over_under")) else None
        preds[i] = score_totals_artifact(artifact, rec, market_ou=mkt, neutral=bool(rec.get("is_neutral", 0)))["predicted_total"]
    return preds
