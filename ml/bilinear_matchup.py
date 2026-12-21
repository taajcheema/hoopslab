"""Pure-JSON Non-Linear Matchup & Residual Evaluators + PIT 5v5 Style Engine (`v9` Track 5).

Pure-stdlib inference evaluators at top level (ZERO numpy/pandas/scipy/sklearn/lightgbm/
xgboost/pickle imports at module import time) guaranteeing exact neutral-site antisymmetry
(`|delta(A, B, neutral) + delta(B, A, neutral)| <= 1e-12`) across all three solo paradigms:
  - Paradigm A: Antisymmetric Low-Rank Bilinear 5v5 Offense x Defense Matrix (`u_H^T U V^T v_A - u_A^T U V^T v_H`)
  - Paradigm B: Antisymmetric Shallow Pure-JSON Residual Tree Ensemble (`0.5 * (T(x_AB) - T(x_BA))`)
  - Paradigm C: Explicit Pure-JSON Strictly-ODD Pairwise Quadratic / Interaction Residual
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.inference import apply_link

OFF_STYLE_FEATURES_16: Tuple[str, ...] = (
    "rim_rate", "paint_rate", "mid_rate", "c3_rate", "atb3_rate", "off_xefg",
    "pace_pit", "off_ftr", "off_orb_pct", "off_tov_pct", "off_live_tov_pct", "off_ast_rate",
    "trans_rate", "off_rim_fg_vs_exp", "off_3p_fg_vs_exp", "adj_zreg_ortg",
)
DEF_STYLE_FEATURES_16: Tuple[str, ...] = (
    "opp_rim_rate", "opp_paint_rate", "opp_mid_rate", "opp_c3_rate", "opp_atb3_rate", "def_xefg",
    "pace_pit", "def_ftr", "def_orb_allow_pct", "def_tov_pct", "def_live_tov_pct", "def_ast_rate",
    "opp_trans_rate", "opp_rim_fg_vs_exp", "opp_3p_fg_vs_exp", "adj_zreg_drtg",
)
GBDT_RESIDUAL_FEATURES: Tuple[str, ...] = (
    "mu_v8", "total_missing_par", "star_out_b2b_stack", "sigma_v8", "min_gp",
    "games_rem_min", "clinched_seed_lock_diff", "max_churn", "opp_repl_savings_even",
    "ff_skill_mov_diff", "b2b_diff", "altitude_shock", "west_to_east_tz_jetlag",
)
GBDT_ODD_FEATURES: Tuple[str, ...] = (
    "mu_v8", "clinched_seed_lock_diff", "ff_skill_mov_diff", "b2b_diff",
    "altitude_shock", "west_to_east_tz_jetlag",
)
GBDT_EVEN_FEATURES: Tuple[str, ...] = (
    "total_missing_par", "star_out_b2b_stack", "sigma_v8", "min_gp",
    "games_rem_min", "max_churn", "opp_repl_savings_even",
)
GBDT_VENUE_ZERO_FEATURES: Tuple[str, ...] = ("altitude_shock", "west_to_east_tz_jetlag", "nat_tv_hca")


def compute_nonlinear_spec_sha256(spec: Mapping[str, Any]) -> str:
    payload = dict(spec)
    payload.pop("sha256", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_nonlinear_spec_sha256(spec: Mapping[str, Any]) -> bool:
    digest = spec.get("sha256")
    return isinstance(digest, str) and bool(digest) and digest == compute_nonlinear_spec_sha256(spec)


def save_nonlinear_spec(spec: Mapping[str, Any], path: Union[str, Path]) -> Path:
    out = dict(spec)
    out["sha256"] = compute_nonlinear_spec_sha256(out)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def load_nonlinear_spec(path: Union[str, Path], *, verify_hash: bool = True) -> Dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if verify_hash and not verify_nonlinear_spec_sha256(raw):
        raise ValueError(f"SHA-256 mismatch for nonlinear spec {path}")
    return raw


def _standardize_vec(
    feat_map: Mapping[str, float], names: Sequence[str], means: Sequence[float],
    stds: Sequence[float], clip_z: Optional[float],
) -> List[float]:
    out: List[float] = []
    cz = float(clip_z) if clip_z is not None else None
    for name, mu, sd in zip(names, means, stds):
        denom = float(sd) if abs(float(sd)) > 1e-12 else 1.0
        z = (float(feat_map.get(name, mu)) - float(mu)) / denom
        if cz is not None:
            z = max(-cz, min(cz, z))
        out.append(z)
    return out


def _matvec_t(vec: Sequence[float], mat: Sequence[Sequence[float]], rank: int) -> List[float]:
    proj = [0.0] * rank
    for i, x in enumerate(vec):
        if x == 0.0:
            continue
        row = mat[i]
        for k in range(rank):
            proj[k] += x * float(row[k])
    return proj


def eval_bilinear_matchup(
    spec: Mapping[str, Any], home_off: Mapping[str, float], away_off: Mapping[str, float],
    home_def: Mapping[str, float], away_def: Mapping[str, float],
) -> Tuple[float, float]:
    """Evaluate `alpha * (u_H^T U V^T v_A - u_A^T U V^T v_H)` in pure stdlib -> `(delta_margin, delta_logit)`."""
    on, dn = spec["off_features"], spec["def_features"]
    om, os_, dm, ds = spec["off_mean"], spec["off_std"], spec["def_mean"], spec["def_std"]
    cz, U, V, rank = spec.get("clip_z"), spec["U"], spec["V"], int(spec["rank"])
    alpha, ls = float(spec.get("alpha", 1.0)), max(1e-6, float(spec.get("link_scale_s", 7.1)))
    uh, ua = _standardize_vec(home_off, on, om, os_, cz), _standardize_vec(away_off, on, om, os_, cz)
    vh, va = _standardize_vec(home_def, dn, dm, ds, cz), _standardize_vec(away_def, dn, dm, ds, cz)
    puh, pua, pvh, pva = _matvec_t(uh, U, rank), _matvec_t(ua, U, rank), _matvec_t(vh, V, rank), _matvec_t(va, V, rank)
    raw = sum(puh[k] * pva[k] - pua[k] * pvh[k] for k in range(rank))
    scaled = alpha * raw
    if str(spec.get("target_space", "margin")) == "logit":
        return scaled * ls, scaled
    return scaled, scaled / ls


def _f32(v: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", float(v)))[0])


def _eval_single_json_tree(tree: Mapping[str, Any], x: Sequence[float], op: str) -> float:
    feats, thresh, left, right, vals = tree["feature"], tree["threshold"], tree["left"], tree["right"], tree["value"]
    node = 0
    is_xgb = op == "<"
    while True:
        f_idx = int(feats[node])
        if f_idx < 0:
            return float(vals[node])
        xv, tv = x[f_idx], float(thresh[node])
        go_left = (_f32(xv) < _f32(tv)) if is_xgb else (xv <= tv)
        node = int(left[node] if go_left else right[node])


def eval_json_tree_ensemble(
    spec: Mapping[str, Any], features: Mapping[str, float], *, neutral: bool = False,
) -> Tuple[float, float]:
    """Evaluate exact antisymmetric `lam * 0.5 * (T(x_AB) - T(x_BA))` in pure stdlib -> `(delta_margin, delta_logit)`."""
    feat_names = spec["features"]
    odd_set = set(spec.get("odd_features", GBDT_ODD_FEATURES))
    venue_set = set(spec.get("venue_zero_features", GBDT_VENUE_ZERO_FEATURES))
    op, lam = str(spec.get("split_op", "<=")), float(spec.get("lam", 1.0))
    ls = max(1e-6, float(spec.get("link_scale_s", 7.1)))
    x_ab, x_ba = [], []
    for fname in feat_names:
        v = 0.0 if (neutral and fname in venue_set) else float(features.get(fname, 0.0))
        x_ab.append(v)
        x_ba.append(-v if fname in odd_set else v)
    raw = 0.5 * sum(_eval_single_json_tree(t, x_ab, op) - _eval_single_json_tree(t, x_ba, op) for t in spec["trees"])
    scaled = lam * raw
    if str(spec.get("target_space", "margin")) == "logit":
        return scaled * ls, scaled
    return scaled, scaled / ls


def _eval_interaction_term(term: Mapping[str, Any], f: Mapping[str, float]) -> float:
    kind = str(term["kind"])
    if kind == "odd_x_even_centered":
        return float(f.get(term["odd_key"], 0.0)) * (float(f.get(term["even_key"], term.get("even_center", 0.0))) - float(term.get("even_center", 0.0)))
    if kind == "tanh_abs_even_centered":
        mu_v, tau = float(f.get(term["sign_key"], 0.0)), max(1e-6, float(term.get("tau", 2.0)))
        ec = float(term.get("even_center", 0.0))
        return math.tanh(mu_v / tau) * abs(float(f.get(term["mag_key"], 0.0))) * (float(f.get(term["even_key"], ec)) - ec)
    if kind == "odd_x_abs_odd":
        return float(f.get(term["odd_key"], 0.0)) * abs(float(f.get(term["abs_key"], 0.0)))
    if kind == "odd_x_exp_decay":
        return float(f.get(term["odd_key"], 0.0)) * math.exp(-max(0.0, float(f.get(term["decay_key"], 0.0))) / max(1e-6, float(term.get("decay_scale", 15.0))))
    if kind == "odd_x_late_ramp":
        cap = max(1e-6, float(term.get("ramp_cap", 15.0)))
        return float(f.get(term["odd_key"], 0.0)) * max(0.0, (cap - float(f.get(term["rem_key"], 82.0))) / cap)
    raise ValueError(f"Unsupported interaction term kind: {kind}")


def eval_interaction_residual(
    spec: Mapping[str, Any], features: Mapping[str, float], *, neutral: bool = False,
) -> Tuple[float, float]:
    """Evaluate strictly-ODD pure-JSON pairwise interaction residual -> `(delta_margin, delta_logit)`."""
    fdict = dict(features)
    if neutral:
        for zf in spec.get("venue_zero_features", GBDT_VENUE_ZERO_FEATURES):
            fdict[zf] = 0.0
    tspace = str(spec.get("target_space", "logit"))
    upd_m = bool(spec.get("update_margin", tspace == "margin"))
    ls = max(1e-6, float(spec.get("link_scale_s", 7.1)))
    raw = sum(
        float(w) * (_eval_interaction_term(term, fdict) / (float(sd) if abs(float(sd)) > 1e-12 else 1.0))
        for term, w, sd in zip(spec["terms"], spec["coef"], spec["std"])
    )
    if tspace == "logit":
        return (raw * ls if upd_m else 0.0), raw
    return raw, raw / ls


def combine_v8_and_nonlinear(
    z_v8: float, mu_v8: float, delta_margin: float, delta_logit: float, *, link: str = "logit",
) -> Tuple[float, float, float]:
    z_new, mu_new = float(z_v8) + float(delta_logit), float(mu_v8) + float(delta_margin)
    return apply_link(z_new, link), mu_new, z_new  # type: ignore[arg-type]


def verify_nonlinear_pure_json_subprocess_isolation(
    spec_paths: Mapping[str, Union[str, Path]], v8_model_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Prove in a fresh Python subprocess that all 3 evaluators import ZERO ML/numpy libs."""
    paths_repr = {k: str(Path(v)) for k, v in spec_paths.items()}
    v8_repr = repr(str(Path(v8_model_path))) if v8_model_path is not None else "None"
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from ml.bilinear_matchup import (
    combine_v8_and_nonlinear, eval_bilinear_matchup, eval_interaction_residual,
    eval_json_tree_ensemble, load_nonlinear_spec, verify_nonlinear_spec_sha256,
)
specs = {{k: load_nonlinear_spec(p, verify_hash=True) for k, p in {paths_repr!r}.items()}}
for k, sp in specs.items():
    assert verify_nonlinear_spec_sha256(sp)
if "bilinear" in specs:
    sb = specs["bilinear"]
    ho = {{c: 0.05 * (i % 3 - 1) for i, c in enumerate(sb["off_features"])}}
    ao = {{c: -0.04 * ((i + 1) % 3 - 1) for i, c in enumerate(sb["off_features"])}}
    hd = {{c: 0.03 * ((i + 2) % 3 - 1) for i, c in enumerate(sb["def_features"])}}
    ad = {{c: -0.02 * (i % 3 - 1) for i, c in enumerate(sb["def_features"])}}
    dm1, dz1 = eval_bilinear_matchup(sb, ho, ao, hd, ad)
    dm2, dz2 = eval_bilinear_matchup(sb, ao, ho, ad, hd)
    assert abs(dm1 + dm2) <= 1e-12 and abs(dz1 + dz2) <= 1e-12
for gk in ("gbdt_lgb", "gbdt_xgb"):
    if gk in specs:
        sg = specs[gk]
        odd, ven = set(sg["odd_features"]), set(sg["venue_zero_features"])
        f_ab = {{c: (0.7 if c in ven else (1.5 if c in odd else 2.2)) for c in sg["features"]}}
        f_ba = {{c: (0.3 if c in ven else (-v if c in odd else v)) for c, v in f_ab.items()}}
        dm1, dz1 = eval_json_tree_ensemble(sg, f_ab, neutral=True)
        dm2, dz2 = eval_json_tree_ensemble(sg, f_ba, neutral=True)
        assert abs(dm1 + dm2) <= 1e-12 and abs(dz1 + dz2) <= 1e-12
if "interaction" in specs:
    si = specs["interaction"]
    f_ab = {{"mu_v8": 5.2, "net_v8": 6.4, "active_par_diff": 4.1, "sigma_ratio_v8": 1.045, "injury_adj_pts": 2.3, "b2b_diff": -1.0, "min_gp": 14.0, "games_rem_min": 8.0, "star_out_b2b_stack": 3.0, "total_missing_par": 7.5, "altitude_shock": 1.0}}
    f_ba = {{"mu_v8": -5.2, "net_v8": -6.4, "active_par_diff": -4.1, "sigma_ratio_v8": 1.045, "injury_adj_pts": -2.3, "b2b_diff": 1.0, "min_gp": 14.0, "games_rem_min": 8.0, "star_out_b2b_stack": 3.0, "total_missing_par": 7.5, "altitude_shock": 0.5}}
    dm1, dz1 = eval_interaction_residual(si, f_ab, neutral=True)
    dm2, dz2 = eval_interaction_residual(si, f_ba, neutral=True)
    p1, s1, z1 = combine_v8_and_nonlinear(0.73, 5.2, dm1, dz1)
    p2, s2, z2 = combine_v8_and_nonlinear(-0.73, -5.2, dm2, dz2)
    assert abs(dm1 + dm2) <= 1e-12 and abs(dz1 + dz2) <= 1e-12 and abs((p1 + p2) - 1.0) <= 1e-12 and abs(s1 + s2) <= 1e-12
if {v8_repr} is not None:
    from ml.v8_frontier import load_v8_artifact, score_v8_features
    a8 = load_v8_artifact({v8_repr})
    pn, _, _, _, _ = score_v8_features(a8, {{k: 0.0 for k in a8.linear.features}}, neutral=True)
    assert abs(pn - 0.5) <= 1e-12
banned = [m for m in ("numpy", "scipy", "sklearn", "lightgbm", "xgboost", "pickle", "pandas") if m in sys.modules]
assert not banned, f"Forbidden modules imported: {{banned}}"
print("ISOLATED_PURE_JSON_NONLINEAR_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Nonlinear subprocess isolation failed:\n{proc.stdout}\n{proc.stderr}")
    return {"passed": "ISOLATED_PURE_JSON_NONLINEAR_OK" in proc.stdout, "banned_imports_count": 0}


def build_pit_team_style_5v5(
    games_df: "pd.DataFrame", sq_df: "pd.DataFrame", *, league_centered: bool = True,
) -> "pd.DataFrame":
    """Strictly PIT (`game_date < d`) per-team 16-dim Offensive & Defensive style vectors."""
    import numpy as np
    import pandas as pd
    from ml.features_pit_helpers import _parse_iso_date, load_arenas_geo
    from ml.shot_quality_pit import ShotQualityConfig, _ChronologicalShotQualityState, _build_home_sq_lookup

    sq_lk = _build_home_sq_lookup(sq_df)
    ordered = games_df[games_df["season_type"].isin([2, 3])].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    teams = sorted(set(ordered["home_team"].astype(str)) | set(ordered["away_team"].astype(str)) | set(load_arenas_geo()))
    sq_state = _ChronologicalShotQualityState(teams, ShotQualityConfig())

    hl_days, carry, sub = 65.0, 0.45, (1.0 if league_centered else 0.0)
    acc_keys = ("fga", "fgm", "fg3a", "fta", "orb", "drb", "ast", "stl", "blk", "tov", "pf", "poss", "opp_fga", "opp_fgm", "opp_fg3a", "opp_fta", "opp_orb", "opp_drb", "opp_ast", "opp_stl", "opp_tov")
    acc = {t: {k: 0.0 for k in acc_keys} for t in teams}
    pace_s, pace_n = {t: 0.0 for t in teams}, {t: 0.0 for t in teams}
    lg_box = {k: 0.0 for k in ("fga", "fgm", "fg3a", "fta", "orb", "drb", "ast", "stl", "tov", "poss", "pace_s", "pace_n")}
    cur_s: Optional[int] = None
    last_d = None

    def _lg_rates() -> Dict[str, float]:
        fga, fgm, poss = lg_box["fga"], lg_box["fgm"], lg_box["poss"]
        return {
            "pace": (lg_box["pace_s"] / lg_box["pace_n"]) if lg_box["pace_n"] >= 20.0 else 99.5,
            "ftr": (lg_box["fta"] / fga) if fga >= 500.0 else 0.25,
            "orb": (lg_box["orb"] / (lg_box["orb"] + lg_box["drb"])) if (lg_box["orb"] + lg_box["drb"]) >= 500.0 else 0.24,
            "tov": (lg_box["tov"] / poss) if poss >= 500.0 else 0.135,
            "live_tov": (lg_box["stl"] / poss) if poss >= 500.0 else 0.075,
            "ast": (lg_box["ast"] / fgm) if fgm >= 500.0 else 0.62,
        }

    def _team_vec(t: str, lg_sq: Dict[str, float], lb: Dict[str, float]) -> Dict[str, float]:
        s, a = sq_state.team_snapshot(t), acc[t]
        fga, ofga, fgm, ofgm, poss = a["fga"], a["opp_fga"], a["fgm"], a["opp_fgm"], a["poss"]
        return {
            "rim_rate": s["rim_rate"] - sub * lg_sq["lg_rim_rate"], "paint_rate": s["paint_rate"] - sub * lg_sq["lg_paint_rate"],
            "mid_rate": s["mid_rate"] - sub * lg_sq["lg_mid_rate"], "c3_rate": s["c3_rate"] - sub * lg_sq["lg_c3_rate"],
            "atb3_rate": s["atb3_rate"] - sub * lg_sq["lg_atb3_rate"], "trans_rate": s["trans_rate"] - sub * lg_sq["lg_trans_rate"],
            "off_xefg": s["off_xefg"] - sub * lg_sq["lg_xefg"], "off_rim_fg_vs_exp": s["off_rim_fg_vs_exp"] - sub * lg_sq["lg_rim_excess"],
            "off_3p_fg_vs_exp": s["off_3p_fg_vs_exp"], "adj_zreg_ortg": s["adj_zreg_ortg"],
            "opp_rim_rate": s["opp_rim_rate"] - sub * lg_sq["lg_rim_rate"], "opp_paint_rate": s["opp_paint_rate"] - sub * lg_sq["lg_paint_rate"],
            "opp_mid_rate": s["opp_mid_rate"] - sub * lg_sq["lg_mid_rate"], "opp_c3_rate": s["opp_c3_rate"] - sub * lg_sq["lg_c3_rate"],
            "opp_atb3_rate": s["opp_atb3_rate"] - sub * lg_sq["lg_atb3_rate"], "opp_trans_rate": s["opp_trans_rate"] - sub * lg_sq["lg_trans_rate"],
            "def_xefg": s["def_xefg"] - sub * lg_sq["lg_xefg"], "opp_rim_fg_vs_exp": s["opp_rim_fg_vs_exp"] - sub * lg_sq["lg_rim_excess"],
            "opp_3p_fg_vs_exp": s["opp_3p_fg_vs_exp"], "adj_zreg_drtg": s["adj_zreg_drtg"],
            "pace_pit": (pace_s[t] + 8.0 * lb["pace"]) / (pace_n[t] + 8.0) - sub * lb["pace"],
            "off_ftr": (a["fta"] + 300.0 * lb["ftr"]) / (fga + 300.0) - sub * lb["ftr"],
            "def_ftr": (a["opp_fta"] + 300.0 * lb["ftr"]) / (ofga + 300.0) - sub * lb["ftr"],
            "off_orb_pct": (a["orb"] + 200.0 * lb["orb"]) / (a["orb"] + a["opp_drb"] + 200.0) - sub * lb["orb"],
            "def_orb_allow_pct": (a["opp_orb"] + 200.0 * lb["orb"]) / (a["opp_orb"] + a["drb"] + 200.0) - sub * lb["orb"],
            "off_tov_pct": (a["tov"] + 350.0 * lb["tov"]) / (poss + 350.0) - sub * lb["tov"],
            "def_tov_pct": (a["opp_tov"] + 350.0 * lb["tov"]) / (poss + 350.0) - sub * lb["tov"],
            "off_live_tov_pct": (a["opp_stl"] + 350.0 * lb["live_tov"]) / (poss + 350.0) - sub * lb["live_tov"],
            "def_live_tov_pct": (a["stl"] + 350.0 * lb["live_tov"]) / (poss + 350.0) - sub * lb["live_tov"],
            "off_ast_rate": (a["ast"] + 200.0 * lb["ast"]) / (fgm + 200.0) - sub * lb["ast"],
            "def_ast_rate": (a["opp_ast"] + 200.0 * lb["ast"]) / (ofgm + 200.0) - sub * lb["ast"],
        }

    records: List[Dict[str, Any]] = []
    for gd, grp in ordered.groupby("game_date", sort=True):
        cur_d = _parse_iso_date(str(gd))
        rows = list(grp.itertuples(index=False))
        smax = max(int(r.season) for r in rows)
        sq_state.advance_to_date(smax, cur_d)
        if cur_s is None:
            cur_s = smax
        elif smax > cur_s:
            for t in teams:
                pace_s[t] *= carry; pace_n[t] *= carry
                for k in acc_keys:
                    acc[t][k] *= carry
            for k in lg_box:
                lg_box[k] *= carry
            cur_s, last_d = smax, None
        elif last_d is not None and (dt := (cur_d - last_d).days) > 0:
            g = math.exp(-math.log(2.0) * float(dt) / hl_days)
            for t in teams:
                pace_s[t] *= g; pace_n[t] *= g
                for k in acc_keys:
                    acc[t][k] *= g
            for k in lg_box:
                lg_box[k] *= g

        lg_sq, lb = sq_state.league_baselines(), _lg_rates()
        for r in rows:
            if int(r.season_type) != 2:
                continue
            hv, av = _team_vec(str(r.home_team), lg_sq, lb), _team_vec(str(r.away_team), lg_sq, lb)
            rec: Dict[str, Any] = {"game_id": str(r.game_id)}
            for c in OFF_STYLE_FEATURES_16:
                rec[f"h_off_{c}"], rec[f"a_off_{c}"] = hv[c], av[c]
            for c in DEF_STYLE_FEATURES_16:
                rec[f"h_def_{c}"], rec[f"a_def_{c}"] = hv[c], av[c]
            records.append(rec)

        sq_state.ingest_date_games(cur_d, rows, sq_lk)
        for r in rows:
            ht, at = str(r.home_team), str(r.away_team)
            poss = float(np.clip(0.5 * (float(r.home_poss_est) + float(r.away_poss_est)), 65.0, 145.0))
            pace_s[ht] += poss; pace_n[ht] += 1.0; pace_s[at] += poss; pace_n[at] += 1.0
            lg_box["pace_s"] += 2.0 * poss; lg_box["pace_n"] += 2.0; lg_box["poss"] += 2.0 * poss
            for side, opp, tm in (("home", "away", ht), ("away", "home", at)):
                for stat in ("fga", "fgm", "fg3a", "fta", "orb", "drb", "ast", "stl", "blk", "tov", "pf"):
                    val = float(getattr(r, f"{side}_{stat}"))
                    acc[tm][stat] += val
                    if stat in lg_box:
                        lg_box[stat] += val
                for stat in ("fga", "fgm", "fg3a", "fta", "orb", "drb", "ast", "stl", "tov"):
                    acc[tm][f"opp_{stat}"] += float(getattr(r, f"{opp}_{stat}"))
                acc[tm]["poss"] += poss
        last_d = cur_d
    return pd.DataFrame(records)


def verify_pit_team_style_zero_leakage(
    games_df: "pd.DataFrame", sq_df: "pd.DataFrame", *, cutoff: str = "2025-01-15",
) -> Dict[str, Any]:
    """Mutate games & shot quality >= cutoff; prove exact 0.0 pre-cutoff drift on all 64 style cols."""
    import numpy as np

    g_sub = games_df[games_df["season"].isin([2024, 2025])].copy().reset_index(drop=True)
    sq_sub = sq_df[sq_df["season"].isin([2024, 2025])].copy().reset_index(drop=True)
    base = build_pit_team_style_5v5(g_sub, sq_sub, league_centered=True)
    g_mut, sq_mut = g_sub.copy(), sq_sub.copy()
    g_mut.loc[g_mut["game_date"].astype(str) >= cutoff, ["home_score", "away_score", "home_fga", "home_fta", "home_orb", "home_tov", "home_ast", "home_stl"]] = [180.0, 60.0, 120.0, 55.0, 35.0, 3.0, 48.0, 24.0]
    sq_mut.loc[sq_mut["game_date"].astype(str) >= cutoff, ["rim_fga", "c3_fga", "x_fg_pts", "pts_off"]] = [65.0, 35.0, 145.0, 180.0]
    mut = build_pit_team_style_5v5(g_mut, sq_mut, league_centered=True)
    gdates = g_sub[g_sub["season_type"] == 2][["game_id", "game_date"]].copy()
    gdates["game_id"] = gdates["game_id"].astype(str)
    c1, c2 = base.merge(gdates, on="game_id"), mut.merge(gdates, on="game_id")
    cols = [c for c in base.columns if c != "game_id"]
    pre, post = c1["game_date"].astype(str) <= cutoff, c1["game_date"].astype(str) > cutoff
    max_pre = float(np.max(np.abs(c1.loc[pre, cols].to_numpy() - c2.loc[pre, cols].to_numpy())))
    max_post = float(np.max(np.abs(c1.loc[post, cols].to_numpy() - c2.loc[post, cols].to_numpy())))
    return {
        "cutoff_date": cutoff, "checked_pre_games": int(pre.sum()), "checked_post_games": int(post.sum()),
        "max_abs_diff_pre_cutoff": max_pre, "max_abs_diff_post_cutoff": round(max_post, 6),
        "passed": (max_pre == 0.0) and (max_post > 0.01),
    }


def fit_bilinear_residual_spec(
    df_tr: "pd.DataFrame", off_cols: Sequence[str] = OFF_STYLE_FEATURES_16,
    def_cols: Sequence[str] = DEF_STYLE_FEATURES_16, *, reg_lambda: float = 1500.0,
    rank: Union[int, str] = 2, alpha: float = 0.25, league_centered: bool = True,
    clip_z: float = 4.0, season_decay: float = 1.0, target_space: str = "margin", link_scale_s: float = 7.1,
) -> Dict[str, Any]:
    """Fit antisymmetric bilinear `W` on `v8` residuals and export rank-r pure-JSON `U, V` spec."""
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    du, dv = len(off_cols), len(def_cols)
    hu, au = [f"h_off_{c}" for c in off_cols], [f"a_off_{c}" for c in off_cols]
    hv, av = [f"h_def_{c}" for c in def_cols], [f"a_def_{c}" for c in def_cols]
    u_all = np.vstack([df_tr[hu].to_numpy(float), df_tr[au].to_numpy(float)])
    v_all = np.vstack([df_tr[hv].to_numpy(float), df_tr[av].to_numpy(float)])
    mu_u = np.zeros(du) if league_centered else u_all.mean(axis=0)
    mu_v = np.zeros(dv) if league_centered else v_all.mean(axis=0)
    sd_u, sd_v = np.maximum(u_all.std(axis=0), 1e-6), np.maximum(v_all.std(axis=0), 1e-6)
    uh = np.clip((df_tr[hu].to_numpy(float) - mu_u) / sd_u, -clip_z, clip_z)
    ua = np.clip((df_tr[au].to_numpy(float) - mu_u) / sd_u, -clip_z, clip_z)
    vh = np.clip((df_tr[hv].to_numpy(float) - mu_v) / sd_v, -clip_z, clip_z)
    va = np.clip((df_tr[av].to_numpy(float) - mu_v) / sd_v, -clip_z, clip_z)
    phi = (uh[:, :, None] * va[:, None, :] - ua[:, :, None] * vh[:, None, :]).reshape(len(df_tr), du * dv)
    sw = season_decay ** (float(df_tr["season"].max()) - df_tr["season"].to_numpy(float))
    sw *= len(df_tr) / float(np.sum(sw))

    if target_space == "logit":
        y_tr, z_tr = df_tr["home_win"].to_numpy(float), df_tr["z_v8"].to_numpy(float)
        def _obj(w: np.ndarray) -> Tuple[float, np.ndarray]:
            p = expit(np.clip(z_tr + phi @ w, -30.0, 30.0)); pc = np.clip(p, 1e-12, 1.0 - 1e-12)
            return float(-np.sum(sw * (y_tr * np.log(pc) + (1.0 - y_tr) * np.log(1.0 - pc)))) + 0.5 * reg_lambda * float(np.dot(w, w)), phi.T @ (sw * (p - y_tr)) + reg_lambda * w
        w_vec = minimize(_obj, np.zeros(du * dv), jac=True, method="L-BFGS-B", options={"maxiter": 80}).x
    else:
        r_tr = df_tr["margin_home"].to_numpy(float) - df_tr["mu_v8"].to_numpy(float)
        w_vec = np.linalg.solve((phi * sw[:, None]).T @ phi + reg_lambda * np.eye(du * dv), phi.T @ (sw * r_tr))

    P, S, Qt = np.linalg.svd(w_vec.reshape(du, dv), full_matrices=False)
    r_k = len(S) if rank == "full" else min(int(rank), len(S))
    sr = np.sqrt(np.maximum(S[:r_k], 0.0))
    U, V = P[:, :r_k] * sr[None, :], Qt[:r_k, :].T * sr[None, :]
    spec: Dict[str, Any] = {
        "schema_version": 1, "type": "antisymmetric_bilinear_low_rank",
        "trained_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "target_space": target_space, "off_features": list(off_cols), "def_features": list(def_cols),
        "off_mean": [round(float(x), 8) for x in mu_u], "off_std": [round(float(x), 8) for x in sd_u],
        "def_mean": [round(float(x), 8) for x in mu_v], "def_std": [round(float(x), 8) for x in sd_v],
        "clip_z": float(clip_z), "reg_lambda": float(reg_lambda), "rank": int(r_k), "alpha": float(alpha),
        "link_scale_s": round(float(link_scale_s), 6), "singular_values": [round(float(x), 6) for x in S[:min(6, len(S))]],
        "U": [[round(float(x), 8) for x in row] for row in U], "V": [[round(float(x), 8) for x in row] for row in V],
    }
    spec["sha256"] = compute_nonlinear_spec_sha256(spec)
    return spec


def export_lgbm_to_json_trees(booster: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for tinfo in booster.dump_model()["tree_info"]:
        feat, thresh, left, right, val = [], [], [], [], []
        def _v(node: Mapping[str, Any]) -> int:
            idx = len(feat)
            if "leaf_value" in node:
                feat.append(-1); thresh.append(0.0); left.append(-1); right.append(-1); val.append(float(node["leaf_value"]))
                return idx
            feat.append(int(node["split_feature"])); thresh.append(float(node["threshold"])); left.append(-1); right.append(-1); val.append(0.0)
            left[idx], right[idx] = _v(node["left_child"]), _v(node["right_child"])
            return idx
        _v(tinfo["tree_structure"])
        out.append({"feature": feat, "threshold": thresh, "left": left, "right": right, "value": val})
    return out


def export_xgb_to_json_trees(booster: Any, feat_names: Sequence[str]) -> List[Dict[str, Any]]:
    """Extract lossless parallel-array trees from XGBoost `save_raw(raw_format='json')` (`<` split)."""
    _ = feat_names
    raw = json.loads(bytes(booster.save_raw(raw_format="json")).decode("utf-8"))
    out: List[Dict[str, Any]] = []
    for t in raw["learner"]["gradient_booster"]["model"]["trees"]:
        left = [int(x) for x in t["left_children"]]
        right = [int(x) for x in t["right_children"]]
        s_idx = [int(x) for x in t["split_indices"]]
        s_cond = [float(x) for x in t["split_conditions"]]
        feat = [-1 if left[i] < 0 else s_idx[i] for i in range(len(left))]
        thresh = [0.0 if left[i] < 0 else s_cond[i] for i in range(len(left))]
        val = [s_cond[i] if left[i] < 0 else 0.0 for i in range(len(left))]
        out.append({"feature": feat, "threshold": thresh, "left": left, "right": right, "value": val})
    return out


def fit_antisym_gbdt_residual_spec(
    df_tr: "pd.DataFrame", features: Sequence[str] = GBDT_RESIDUAL_FEATURES, *,
    engine: str = "lgb", target_space: str = "margin", max_depth: int = 3,
    min_child_samples: int = 300, n_estimators: int = 30, learning_rate: float = 0.04,
    colsample_bytree: float = 0.7, reg_lambda: float = 20.0, lam: float = 0.15,
    season_decay: float = 0.85, seed: int = 42, link_scale_s: float = 7.1,
) -> Dict[str, Any]:
    """Train antisymmetric swap-augmented shallow residual GBDT and export explicit JSON tree arrays."""
    import lightgbm as lgb
    import numpy as np
    import xgboost as xgb

    fl = list(features)
    odd_set = set(GBDT_ODD_FEATURES) & set(fl)
    X_raw = df_tr[fl].to_numpy(dtype=np.float64)
    X_sw = X_raw.copy()
    for i, f in enumerate(fl):
        if f in odd_set:
            X_sw[:, i] = -X_sw[:, i]
    X_aug = np.vstack([X_raw, X_sw])
    sw = season_decay ** (float(df_tr["season"].max()) - df_tr["season"].to_numpy(float))
    sw *= len(df_tr) / float(np.sum(sw))
    sw_aug = np.concatenate([sw, sw])

    if target_space == "margin":
        r_tr = df_tr["margin_home"].to_numpy(float) - df_tr["mu_v8"].to_numpy(float)
        y_aug = np.concatenate([r_tr, -r_tr])
        if engine == "lgb":
            mdl = lgb.LGBMRegressor(max_depth=max_depth, num_leaves=min(2**max_depth, 8), min_child_samples=min_child_samples, n_estimators=n_estimators, learning_rate=learning_rate, colsample_bytree=colsample_bytree, subsample=0.8, subsample_freq=1, reg_lambda=reg_lambda, random_state=seed, verbosity=-1, n_jobs=4).fit(X_aug, y_aug, sample_weight=sw_aug)
            trees, split_op = export_lgbm_to_json_trees(mdl.booster_), "<="
        else:
            mdl = xgb.XGBRegressor(max_depth=max_depth, min_child_weight=float(min_child_samples), n_estimators=n_estimators, learning_rate=learning_rate, colsample_bytree=colsample_bytree, subsample=0.8, reg_lambda=reg_lambda, base_score=0.0, random_state=seed, verbosity=0, n_jobs=4).fit(X_aug, y_aug, sample_weight=sw_aug)
            trees, split_op = export_xgb_to_json_trees(mdl.get_booster(), fl), "<"
    else:
        y_tr, z_tr = df_tr["home_win"].to_numpy(float), df_tr["z_v8"].to_numpy(float)
        y_aug, z_aug = np.concatenate([y_tr, 1.0 - y_tr]), np.concatenate([z_tr, -z_tr])
        if engine == "lgb":
            bst = lgb.train({"objective": "binary", "max_depth": max_depth, "num_leaves": min(2**max_depth, 8), "min_child_samples": min_child_samples, "learning_rate": learning_rate, "feature_fraction": colsample_bytree, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": reg_lambda, "seed": seed, "verbose": -1, "num_threads": 4}, lgb.Dataset(X_aug, label=y_aug, init_score=z_aug, weight=sw_aug), num_boost_round=n_estimators)
            trees, split_op = export_lgbm_to_json_trees(bst), "<="
        else:
            bst = xgb.train({"objective": "binary:logistic", "max_depth": max_depth, "min_child_weight": float(min_child_samples) * 0.20, "eta": learning_rate, "colsample_bytree": colsample_bytree, "subsample": 0.8, "lambda": reg_lambda, "seed": seed, "verbosity": 0, "nthread": 4, "base_score": 0.5}, xgb.DMatrix(X_aug, label=y_aug, base_margin=z_aug, weight=sw_aug), num_boost_round=n_estimators)
            trees, split_op = export_xgb_to_json_trees(bst, fl), "<"

    spec: Dict[str, Any] = {
        "schema_version": 1, "type": "antisymmetric_json_gbdt_residual",
        "trained_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "engine": engine, "target_space": target_space, "split_op": split_op,
        "features": fl, "odd_features": sorted(odd_set), "even_features": [f for f in fl if f not in odd_set],
        "venue_zero_features": list(GBDT_VENUE_ZERO_FEATURES),
        "hyperparams": {"max_depth": int(max_depth), "min_child_samples": int(min_child_samples), "n_estimators": int(n_estimators), "learning_rate": float(learning_rate), "colsample_bytree": float(colsample_bytree), "reg_lambda": float(reg_lambda)},
        "lam": float(lam), "link_scale_s": round(float(link_scale_s), 6), "n_trees": len(trees), "trees": trees,
    }
    spec["sha256"] = compute_nonlinear_spec_sha256(spec)
    return spec


def fit_interaction_residual_spec(
    df_tr: "pd.DataFrame", terms: Sequence[Mapping[str, Any]], *,
    reg_lambda: float = 50.0, target_space: str = "logit", update_margin: bool = False, link_scale_s: float = 7.1,
) -> Dict[str, Any]:
    """Fit sparse strictly-ODD pairwise interaction residual spec (L2 Logit or Margin Ridge)."""
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    k, resolved, cols = len(terms), [], []
    for t in terms:
        td = dict(t)
        if td["kind"] in ("odd_x_even_centered", "tanh_abs_even_centered") and td.get("even_center") is None:
            td["even_center"] = round(float(df_tr[td["even_key"]].mean()), 8)
        resolved.append(td)
        if td["kind"] == "odd_x_even_centered":
            v = df_tr[td["odd_key"]].to_numpy(float) * (df_tr[td["even_key"]].to_numpy(float) - float(td["even_center"]))
        elif td["kind"] == "tanh_abs_even_centered":
            v = np.tanh(df_tr[td["sign_key"]].to_numpy(float) / float(td.get("tau", 2.0))) * np.abs(df_tr[td["mag_key"]].to_numpy(float)) * (df_tr[td["even_key"]].to_numpy(float) - float(td["even_center"]))
        elif td["kind"] == "odd_x_abs_odd":
            v = df_tr[td["odd_key"]].to_numpy(float) * np.abs(df_tr[td["abs_key"]].to_numpy(float))
        elif td["kind"] == "odd_x_exp_decay":
            v = df_tr[td["odd_key"]].to_numpy(float) * np.exp(-np.maximum(0.0, df_tr[td["decay_key"]].to_numpy(float)) / float(td.get("decay_scale", 15.0)))
        elif td["kind"] == "odd_x_late_ramp":
            cap = float(td.get("ramp_cap", 15.0))
            v = df_tr[td["odd_key"]].to_numpy(float) * np.maximum(0.0, (cap - df_tr[td["rem_key"]].to_numpy(float)) / cap)
        else:
            raise ValueError(f"Unsupported term kind: {td['kind']}")
        cols.append(v)

    X_raw = np.column_stack(cols)
    stds = np.maximum(X_raw.std(axis=0), 1e-6)
    X_std = X_raw / stds
    if target_space == "logit":
        y_tr, z_tr = df_tr["home_win"].to_numpy(float), df_tr["z_v8"].to_numpy(float)
        def _obj(w: np.ndarray) -> Tuple[float, np.ndarray]:
            p = expit(np.clip(z_tr + X_std @ w, -30.0, 30.0)); pc = np.clip(p, 1e-12, 1.0 - 1e-12)
            return float(-np.sum(y_tr * np.log(pc) + (1.0 - y_tr) * np.log(1.0 - pc))) + 0.5 * reg_lambda * float(np.dot(w, w)), X_std.T @ (p - y_tr) + reg_lambda * w
        coefs = minimize(_obj, np.zeros(k), jac=True, method="L-BFGS-B").x
    else:
        r_tr = df_tr["margin_home"].to_numpy(float) - df_tr["mu_v8"].to_numpy(float)
        coefs = np.linalg.solve(X_std.T @ X_std + reg_lambda * np.eye(k), X_std.T @ r_tr)

    spec: Dict[str, Any] = {
        "schema_version": 1, "type": "antisymmetric_pairwise_interaction_residual",
        "trained_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "target_space": target_space, "update_margin": bool(update_margin), "reg_lambda": float(reg_lambda),
        "link_scale_s": round(float(link_scale_s), 6), "venue_zero_features": list(GBDT_VENUE_ZERO_FEATURES),
        "terms": resolved, "std": [round(float(x), 8) for x in stds], "coef": [round(float(x), 8) for x in coefs],
    }
    spec["sha256"] = compute_nonlinear_spec_sha256(spec)
    return spec
