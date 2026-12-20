#!/usr/bin/env python3
"""Training & evaluation driver for HoopsLab NBA Playoffs (`playoffs_v1.json`)
and 48-Minute Live Win Probability (`live_48m_v1.json`) models.

Exports:
  - `data/models/playoffs_v1.json`
  - `data/models/live_48m_v1.json`
  - `data/logs/playoffs_live_eval_v1.json`

Usage:
  .venv/bin/python ml/train_playoffs_and_live.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.live_48m import (
    DEFAULT_LIVE_ARTIFACT_PATH,
    extract_pbp_checkpoints,
    save_live_artifact,
    train_and_evaluate_live_48m,
)
from ml.playoff_features import RAW_DATA_DIR, build_pit_dataset
from ml.playoff_model import (
    DEFAULT_PLAYOFFS_ARTIFACT_PATH,
    save_playoff_artifact,
    train_and_evaluate_playoffs,
)
from ml.series_sim import simulate_playoffs_response

DEFAULT_EVAL_LOG_PATH = REPO_ROOT / "data" / "logs" / "playoffs_live_eval_v1.json"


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
    playoffs_out: Path = DEFAULT_PLAYOFFS_ARTIFACT_PATH,
    live_out: Path = DEFAULT_LIVE_ARTIFACT_PATH,
    eval_out: Path = DEFAULT_EVAL_LOG_PATH,
    n_sims: int = 10000,
    sim_seed: int = 42,
) -> Dict[str, Any]:
    """Train Playoffs + Live 48m models, save pure-JSON artifacts, and run 10k 2026-27 sim."""
    t_start = time.time()

    # 1. Separate NBA Playoffs model (2018-2024 train, 2025 val, 2026 holdout + 2024-2026 OOT)
    t0 = time.time()
    pit_df = build_pit_dataset(raw_dir=raw_dir)
    po_artifact, po_report = train_and_evaluate_playoffs(pit_df)
    save_playoff_artifact(po_artifact, playoffs_out)
    po_elapsed = round(time.time() - t0, 2)

    # 2. 48-Minute Live In-Game Win Probability model (2022-2025 PBP train/val -> 2026 PBP holdout)
    t1 = time.time()
    cp_df = extract_pbp_checkpoints(raw_dir=raw_dir)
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
            "playoffs_v1": {
                "path": str(playoffs_out.relative_to(REPO_ROOT))
                if playoffs_out.is_relative_to(REPO_ROOT)
                else str(playoffs_out),
                "kind": po_artifact.kind,
                "sha256": po_artifact.sha256,
            },
            "live_48m_v1": {
                "path": str(live_out.relative_to(REPO_ROOT))
                if live_out.is_relative_to(REPO_ROOT)
                else str(live_out),
                "kind": live_artifact.kind,
                "sha256": live_artifact.sha256,
            },
        },
        "playoffs": po_report,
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
        description="Train HoopsLab Playoffs & 48m Live models and export pure-JSON artifacts."
    )
    parser.add_argument("--n-sims", type=int, default=10000, help="Monte Carlo sims for 2026-27 playoffs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for Monte Carlo simulator")
    args = parser.parse_args(argv)

    summary = run_training_pipeline(n_sims=args.n_sims, sim_seed=args.seed)

    po_26 = summary["playoffs"]["holdout_2026"]["playoffs_v1"]
    po_26_elo = summary["playoffs"]["holdout_2026"]["baseline_elo"]
    po_26_rs = summary["playoffs"]["holdout_2026"]["baseline_regseason_net"]
    po_pool = summary["playoffs"]["pooled_oot_2024_2026"]["playoffs_v1"]
    po_pool_elo = summary["playoffs"]["pooled_oot_2024_2026"]["baseline_elo"]
    po_pool_rs = summary["playoffs"]["pooled_oot_2024_2026"]["baseline_regseason_net"]

    l_26 = summary["live_48m"]["holdout_2026"]["live_48m_v1"]
    l_br = summary["live_48m"]["holdout_2026"]["brownian_baseline"]

    print("=== HoopsLab Playoffs & Live 48m Training Summary ===")
    print(
        f"Playoffs 2026 Holdout ({po_26['n_games']}g): "
        f"playoffs_v1 LL={po_26['log_loss']:.4f} Brier={po_26['brier']:.4f} Acc={po_26['accuracy_pct']:.2f}% | "
        f"RegNet LL={po_26_rs['log_loss']:.4f} | Elo LL={po_26_elo['log_loss']:.4f}"
    )
    print(
        f"Playoffs 2024-2026 Pooled OOT ({po_pool['n_games']}g): "
        f"playoffs_v1 LL={po_pool['log_loss']:.4f} Brier={po_pool['brier']:.4f} Acc={po_pool['accuracy_pct']:.2f}% | "
        f"RegNet LL={po_pool_rs['log_loss']:.4f} | Elo LL={po_pool_elo['log_loss']:.4f}"
    )
    print(
        f"Live 48m 2026 Holdout ({l_26['n_games']}g / {l_26['n_checkpoints']} ckpts): "
        f"live_48m_v1 LL={l_26['log_loss']:.4f} Brier={l_26['brier']:.4f} Acc={l_26['accuracy_pct']:.2f}% "
        f"(6:00 Q4 Acc={l_26['q4_6m_lock_accuracy_pct']:.2f}%) | "
        f"Brownian LL={l_br['log_loss']:.4f} Brier={l_br['brier']:.4f}"
    )
    print("Top 5 Projected 2026-27 NBA Championship Contenders vs Kalshi KXNBA:")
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
