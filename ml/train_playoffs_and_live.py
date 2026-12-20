#!/usr/bin/env python3
"""Training & evaluation driver for HoopsLab NBA Playoffs v2 (`playoffs_v2.json`),
Correlated Best-of-7 Series DP (`ml/series_sim.py`), and Live 48m PowOU v2 (`live_48m_v2.json`).

Exports (leaving v1 artifacts untouched on disk):
  - `data/models/playoffs_v2.json`
  - `data/models/live_48m_v2.json`
  - `data/logs/playoffs_live_eval_v2.json`

Usage:
  .venv/bin/python ml/train_playoffs_and_live.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.live_48m import (
    DEFAULT_LIVE_V2_ARTIFACT_PATH,
    extract_pbp_checkpoints,
    save_live_artifact,
    train_and_evaluate_live_48m,
)
from ml.playoff_features import RAW_DATA_DIR, build_pit_dataset, load_arenas_geo, precompute_travel
from ml.playoff_model import (
    DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH,
    DEFAULT_SIGMA_SERIES,
    binary_metrics,
    compute_artifact_sha256,
    save_playoff_artifact,
    train_and_evaluate_playoffs,
)
from ml.series_sim import _sigmoid, correlated_series_dp, simulate_playoffs_response

DEFAULT_EVAL_LOG_PATH = REPO_ROOT / "data" / "logs" / "playoffs_live_eval_v2.json"


def run_historical_series_backtest(
    pit_df: pd.DataFrame,
    v2_folds: Dict[int, Dict[str, Any]],
    rsnet_folds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    elo_folds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    *,
    travel_map: Dict[Tuple[str, str], Tuple[float, float, float]],
    selected_temp: float = 1.0,
    sigma_series: float = DEFAULT_SIGMA_SERIES,
    raw_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Backtest Correlated Best-of-7 Series DP across 2019-2026 (120 real NBA series)."""
    df = pit_df.copy()
    mkt_path = (raw_dir or RAW_DATA_DIR) / "historical_market_spreads.parquet"
    if mkt_path.is_file() and "home_team_spread" not in df.columns:
        df = df.merge(pd.read_parquet(mkt_path)[["game_id", "home_team_spread"]], on="game_id", how="left")
    hc_ref_path = REPO_ROOT / "hillclimb" / "hc_playoffs_series_results.json"
    hc_ref = json.loads(hc_ref_path.read_text(encoding="utf-8")) if hc_ref_path.is_file() else None

    def _extract(seasons: Sequence[int]) -> List[Dict[str, Any]]:
        bo7 = df[(df["season"].isin(set(seasons))) & (df["season_type"] == 3) & (~df["is_playin"])].sort_values(["season", "game_date", "game_id"])
        out: List[Dict[str, Any]] = []
        for season, grp in bo7.groupby("season"):
            by_pair: Dict[Tuple[str, str], List[Any]] = {}
            for _, row in grp.iterrows():
                pair = (str(row["home_team"]), str(row["away_team"]))
                by_pair.setdefault(pair if pair[0] < pair[1] else (pair[1], pair[0]), []).append(row)
            for games in by_pair.values():
                g1 = games[0]
                higher, lower = str(g1["home_team"]), str(g1["away_team"])
                hw = sum(1 for gm in games if (str(gm["home_team"]) == higher and int(gm["home_win"]) == 1) or (str(gm["away_team"]) == higher and int(gm["home_win"]) == 0))
                out.append({"season": int(season), "higher": higher, "lower": lower, "is_neutral": bool(g1["is_neutral"]),
                            "g1_row": g1, "higher_won_series": 1 if hw == 4 else 0, "series_length": int(len(games))})
        return out

    def _v2_pseq(s_info: Dict[str, Any], slopes: Dict[str, float], use_fatigue: bool) -> List[float]:
        g1, higher, lower, neut = s_info["g1_row"], s_info["higher"], s_info["lower"], s_info["is_neutral"]
        alt_h, alt_l = (0.0, 0.0) if neut else (travel_map[(higher, lower)][2], travel_map[(lower, higher)][2])
        skip = ("is_home", "altitude_shock", "rest_diff", "prev_winner_home", "prior_round_games_g12_diff")
        z_base = sum(w * float(g1[f]) for f, w in slopes.items() if f not in skip)
        hca, w_alt, w_rest = (0.0 if neut else float(slopes.get("is_home", 0.0))), float(slopes.get("altitude_shock", 0.0)), float(slopes.get("rest_diff", 0.0))
        w_fat = float(slopes.get("prior_round_games_g12_diff", 0.0)) if use_fatigue else 0.0
        inv_t = 1.0 / max(1e-6, float(selected_temp))
        return [
            _sigmoid(((z_base + hca + w_alt * alt_h if host == "H" else z_base - hca - w_alt * alt_l)
                      + (w_rest * float(g1["rest_diff"]) if g_i == 1 else 0.0)
                      + (w_fat * float(g1["prior_round_games_g12_diff"]) if g_i <= 2 else 0.0)) * inv_t)
            for g_i, host in enumerate(("H", "H", "A", "A", "H", "A", "H"), start=1)
        ]

    def _score_series(s_list: List[Dict[str, Any]], preds: List[Tuple[float, Dict[str, float]]]) -> Dict[str, Any]:
        mw = binary_metrics(np.array([s["higher_won_series"] for s in s_list], dtype=float), np.array([pr[0] for pr in preds], dtype=float))
        lnll, lbrier, lmae = [], [], []
        for s, (_, lp) in zip(s_list, preds):
            lk = {k: lp[f"higher_in_{k}"] + lp[f"lower_in_{k}"] for k in (4, 5, 6, 7)}
            lnll.append(-math.log(max(1e-6, float(lk[s["series_length"]]))))
            lbrier.append(sum(((1.0 if k == s["series_length"] else 0.0) - float(lk[k])) ** 2 for k in (4, 5, 6, 7)))
            lmae.append(abs(s["series_length"] - sum(k * float(lk[k]) for k in (4, 5, 6, 7))))
        return {"n_series": len(s_list), "winner_log_loss": mw["log_loss"], "winner_brier": mw["brier"],
                "winner_accuracy_pct": mw["accuracy_pct"], "length_nll": round(float(np.mean(lnll)), 4),
                "length_brier": round(float(np.mean(lbrier)), 4), "expected_games_mae": round(float(np.mean(lmae)), 3)}

    def _eval_split(seasons: Sequence[int], split_key: str) -> Dict[str, Any]:
        s_list = _extract(seasons)
        pmap: Dict[str, List[Tuple[float, Dict[str, float]]]] = {
            k: [] for k in ("v2_dp_iid", "v2_dp_zigzag_dropin", "v2_dp_zigzag_corr", "regseason_net_iid", "elo_iid", "vegas_g1_implied")
        }
        for s in s_list:
            y_s, g1, neut, mv2 = s["season"], s["g1_row"], s["is_neutral"], v2_folds[s["season"]]
            p_nf, p_f, zz = _v2_pseq(s, mv2["slopes"], False), _v2_pseq(s, mv2["slopes"], True), float(mv2["zigzag_logit_shift"])
            ph1, _, _, lp1 = correlated_series_dp(p_nf, 0, 0, use_zigzag=False, zigzag_logit_shift=0.0, series_shock_sigma=0.0)
            ph2, _, _, lp2 = correlated_series_dp(p_f, 0, 0, use_zigzag=True, zigzag_logit_shift=zz, series_shock_sigma=0.0)
            ph3, _, _, lp3 = correlated_series_dp(p_f, 0, 0, use_zigzag=True, zigzag_logit_shift=zz, series_shock_sigma=sigma_series)
            pmap["v2_dp_iid"].append((ph1, lp1))
            pmap["v2_dp_zigzag_dropin"].append((ph2, lp2))
            pmap["v2_dp_zigzag_corr"].append((ph3, lp3))
            for tag, (c_b, s_b), col in (("elo_iid", elo_folds[y_s], "elo_diff"), ("regseason_net_iid", rsnet_folds[y_s], "raw_adj_net_diff")):
                z0, h0 = float(c_b[0] * g1[col] / s_b[0]), (0.0 if neut else float(c_b[1]))
                ph0, pa0 = _sigmoid(z0 + h0), _sigmoid(z0 - h0)
                ph_b, _, _, lp_b = correlated_series_dp([ph0, ph0, pa0, pa0, ph0, pa0, ph0], 0, 0, use_zigzag=False, zigzag_logit_shift=0.0, series_shock_sigma=0.0)
                pmap[tag].append((ph_b, lp_b))
            sp1 = float(g1["home_team_spread"]) if not math.isnan(float(g1.get("home_team_spread", float("nan")))) else 0.0
            hp = 0.0 if neut else 3.0
            phv, pav = _sigmoid(sp1 / 8.9), _sigmoid((sp1 - 2.0 * hp) / 8.9)
            ph_v, _, _, lp_v = correlated_series_dp([phv, phv, pav, pav, phv, pav, phv], 0, 0, use_zigzag=True, zigzag_logit_shift=0.08, series_shock_sigma=sigma_series)
            pmap["vegas_g1_implied"].append((ph_v, lp_v))
        out = {k: _score_series(s_list, v) for k, v in pmap.items()}
        if hc_ref is not None:
            v1_blk = hc_ref.get("best_of_7_series_backtest", {}).get(split_key, {}).get("v1_dp_zigzag")
            if isinstance(v1_blk, dict):
                out["v1_dp_zigzag"] = v1_blk
                out["v2_dp_zigzag_corr"]["delta_win_ll_vs_v1"] = round(out["v2_dp_zigzag_corr"]["winner_log_loss"] - float(v1_blk["winner_log_loss"]), 4)
        return out

    return {
        "oot_2019_2025_105_series": _eval_split(tuple(range(2019, 2026)), "oot_2019_2025_105_series"),
        "holdout_2026_15_series": _eval_split((2026,), "holdout_2026_15_series"),
        "pooled_2019_2026_120_series": _eval_split(tuple(range(2019, 2027)), "pooled_2019_2026_120_series"),
    }


def _write_json_atomic(payload: Dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    tmp.replace(dest)
    return dest


def run_training_pipeline(
    *,
    raw_dir: Path = RAW_DATA_DIR,
    playoffs_out: Path = DEFAULT_PLAYOFFS_V2_ARTIFACT_PATH,
    live_out: Path = DEFAULT_LIVE_V2_ARTIFACT_PATH,
    eval_out: Path = DEFAULT_EVAL_LOG_PATH,
    n_sims: int = 10000,
    sim_seed: int = 42,
) -> Dict[str, Any]:
    """Train Playoffs v2 + Live 48m PowOU v2, backtest 120 Bo7 series, and run 10k 2026-27 sim."""
    t_start = time.time()

    # 1. Playoffs v2 (Bayesian Transfer + OOT temp gate) + 120-series Correlated Bo7 backtest
    t0 = time.time()
    geo = load_arenas_geo()
    travel_map = precompute_travel(geo)
    pit_df = build_pit_dataset(geo=geo, seasons=tuple(range(2015, 2027)), raw_dir=raw_dir)
    po_artifact, po_report = train_and_evaluate_playoffs(pit_df, raw_dir=raw_dir)

    folds_internal = po_report.pop("_folds_internal")
    series_bt = run_historical_series_backtest(
        pit_df,
        folds_internal["v2_folds"],
        folds_internal["rsnet_folds"],
        folds_internal["elo_folds"],
        travel_map=travel_map,
        selected_temp=float(folds_internal["selected_temp"]),
        sigma_series=DEFAULT_SIGMA_SERIES,
        raw_dir=raw_dir,
    )
    po_report["best_of_7_series_backtest"] = series_bt

    # Stamp pooled 120-series backtest summary into artifact.metrics before final SHA-256 save
    s120 = series_bt["pooled_2019_2026_120_series"]["v2_dp_zigzag_corr"]
    updated_metrics = dict(po_artifact.metrics)
    updated_metrics["series_2019_2026"] = {k: float(v) for k, v in s120.items()}
    po_artifact = po_artifact.model_copy(update={"metrics": updated_metrics})
    po_artifact = po_artifact.model_copy(update={"sha256": compute_artifact_sha256(po_artifact)})
    save_playoff_artifact(po_artifact, playoffs_out)
    po_elapsed = round(time.time() - t0, 2)

    # 2. Live 48m PowOU v2 (2019-2025 dense 2-min PBP -> 2026 Holdout + 2027 OOS)
    t1 = time.time()
    cp_df = extract_pbp_checkpoints(seasons=tuple(range(2019, 2028)), raw_dir=raw_dir, include_ot=True)
    live_artifact, live_report = train_and_evaluate_live_48m(cp_df)
    save_live_artifact(live_artifact, live_out)
    live_elapsed = round(time.time() - t1, 2)

    # 3. 10k Monte Carlo Play-In + Best-of-7 Playoffs Simulation on real 2026-27 schedule
    t2 = time.time()
    sim_resp = simulate_playoffs_response(n_sims=n_sims, seed=sim_seed)
    sim_elapsed = round(time.time() - t2, 2)

    top_contenders = [
        {
            "rank": idx,
            "team_id": t.team_id,
            "abbr": t.abbr,
            "name": t.name,
            "conf": t.conf,
            "current_record": f"{t.current_wins}-{t.current_losses}",
            "proj_wins": t.proj_wins,
            "avg_seed": t.avg_seed,
            "make_playoffs_pct": t.make_playoffs_pct,
            "finals_pct": t.finals_pct,
            "champ_pct": t.champ_pct,
            "kalshi_champ_pct": t.kalshi_champ_pct,
            "champ_edge_pp": t.champ_edge_pp,
        }
        for idx, t in enumerate(sim_resp.team_odds[:10], start=1)
    ]

    summary: Dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "elapsed_seconds": {
            "playoffs": po_elapsed,
            "live_48m": live_elapsed,
            "sim_10k": sim_elapsed,
            "total": round(time.time() - t_start, 2),
        },
        "artifacts": {
            "playoffs_v2": {
                "path": str(playoffs_out.relative_to(REPO_ROOT))
                if playoffs_out.is_relative_to(REPO_ROOT)
                else str(playoffs_out),
                "kind": po_artifact.kind,
                "version": po_artifact.version,
                "sha256": po_artifact.sha256,
            },
            "live_48m_v2": {
                "path": str(live_out.relative_to(REPO_ROOT))
                if live_out.is_relative_to(REPO_ROOT)
                else str(live_out),
                "kind": live_artifact.kind,
                "version": live_artifact.version,
                "sha256": live_artifact.sha256,
            },
        },
        "playoffs": po_report,
        "series_backtest": series_bt,
        "live_48m": live_report,
        "sim_2027": {
            "n_sims": sim_resp.n_sims,
            "seed": sim_resp.seed,
            "as_of_date": sim_resp.as_of_date,
            "model_version": sim_resp.model_version,
            "sum_champ_pct": round(sum(t.champ_pct for t in sim_resp.team_odds), 2),
            "sum_finals_pct": round(sum(t.finals_pct for t in sim_resp.team_odds), 2),
            "sum_make_playoffs_pct": round(sum(t.make_playoffs_pct for t in sim_resp.team_odds), 2),
            "top_10_contenders": top_contenders,
        },
    }
    _write_json_atomic(summary, eval_out)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train HoopsLab Playoffs v2 & 48m Live PowOU v2 models and export pure-JSON artifacts."
    )
    parser.add_argument("--n-sims", type=int, default=10000, help="Monte Carlo sims for 2026-27 playoffs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for Monte Carlo simulator")
    args = parser.parse_args(argv)

    summary = run_training_pipeline(n_sims=args.n_sims, sim_seed=args.seed)

    po = summary["playoffs"]
    print("=== HoopsLab Playoffs v2, Series DP & Live 48m PowOU v2 Summary ===")
    for lbl, key in (
        ("Playoffs 2019-2025 OOT CV (n=612)", "cv_oot_2019_2025"),
        ("Playoffs 2026 Holdout     (n=91) ", "holdout_2026"),
        ("Playoffs 2024-2026 Pooled (n=269)", "pooled_oot_2024_2026"),
        ("Playoffs 2019-2026 Pooled (n=703)", "pooled_oot_2019_2026"),
    ):
        blk = po[key]
        v2 = blk["playoffs_v2"]
        v1_s = f"{blk['playoffs_v1']['log_loss']:.4f}" if "playoffs_v1" in blk else "N/A"
        print(
            f"  {lbl}: v2 LL={v2['log_loss']:.4f} Brier={v2['brier']:.4f} Acc={v2['accuracy_pct']:.2f}% | "
            f"v1={v1_s} | RegNet={blk['baseline_regseason_net']['log_loss']:.4f} | "
            f"Elo={blk['baseline_elo']['log_loss']:.4f} | Vegas={blk['baseline_vegas_oot']['log_loss']:.4f}"
        )

    s120 = summary["series_backtest"]["pooled_2019_2026_120_series"]
    sc = s120["v2_dp_zigzag_corr"]
    v1s = f"{s120['v1_dp_zigzag']['winner_log_loss']:.4f}" if "v1_dp_zigzag" in s120 else "N/A"
    print(
        f"  Best-of-7 Series (2019-2026, n=120): v2_corr WinLL={sc['winner_log_loss']:.4f} "
        f"Acc={sc['winner_accuracy_pct']:.2f}% LenNLL={sc['length_nll']:.4f} | "
        f"v1={v1s} | Vegas={s120['vegas_g1_implied']['winner_log_loss']:.4f}"
    )

    lv = summary["live_48m"]
    for lbl, key in (
        ("Live 48m 2025 Val    ", "val_2025"),
        ("Live 48m 2026 Holdout", "holdout_2026"),
        ("Live 48m 2027 OOS YTD", "oos_2027"),
    ):
        blk = lv.get(key)
        if not blk:
            continue
        v2s = blk["live_48m_v2"]["std5"]
        v2d = blk["live_48m_v2"]["dense23"]
        v1s = blk["live_48m_v1"]["std5"]
        brs = blk["brownian_baseline"]["std5"]
        print(
            f"  {lbl} ({v2s['n_games']}g): v2 std5={v2s['log_loss']:.5f} (d_v1={v2s['delta_ll_vs_v1']:+.5f}, "
            f"d_Br={v2s['delta_ll_vs_bench']:+.5f}, Acc={v2s['accuracy_pct']:.2f}%) d23={v2d['log_loss']:.5f} | "
            f"v1={v1s['log_loss']:.5f} | Br12.2={brs['log_loss']:.5f}"
        )

    print("Top 5 Projected 2026-27 NBA Championship Contenders (Playoffs v2 + Correlated DP):")
    for row in summary["sim_2027"]["top_10_contenders"][:5]:
        k_str = f"{row['kalshi_champ_pct']:.2f}%" if row["kalshi_champ_pct"] is not None else "N/A"
        e_str = f"{row['champ_edge_pp']:+.2f}pp" if row["champ_edge_pp"] is not None else "N/A"
        print(
            f"  #{row['rank']} {row['abbr']} ({row['current_record']} -> {row['proj_wins']}W): "
            f"Champ={row['champ_pct']:.2f}% vs Kalshi={k_str} (edge={e_str})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
