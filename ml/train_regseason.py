#!/usr/bin/env python3
"""Train HoopsLab NBA Regular Season v2 pure-JSON model and export artifacts.

Leaves `data/models/regseason_v1.json` untouched on disk and writes:
  - `data/models/regseason_v2.json`
  - `data/logs/regseason_eval_v2.json`

Usage:
  .venv/bin/python ml/train_regseason.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.features_pit import PITFeatureConfig, build_regseason_pit_features
from ml.inference import load_pure_json_artifact, verify_artifact_sha256
from ml.player_impact import PlayerImpactConfig
from ml.regseason_model import train_and_evaluate_regseason_v2

DEFAULT_GAMES_PATH = REPO_ROOT / "data" / "raw" / "canonical_games.parquet"
DEFAULT_PBOX_PATH = REPO_ROOT / "data" / "raw" / "canonical_player_box.parquet"
DEFAULT_SPREADS_PATH = REPO_ROOT / "data" / "raw" / "historical_market_spreads.parquet"
DEFAULT_V1_MODEL_PATH = REPO_ROOT / "data" / "models" / "regseason_v1.json"
DEFAULT_MODEL_OUT = REPO_ROOT / "data" / "models" / "regseason_v2.json"
DEFAULT_EVAL_OUT = REPO_ROOT / "data" / "logs" / "regseason_eval_v2.json"


def _write_json_atomic(payload: Dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest


def run_training(
    *,
    games_path: Path = DEFAULT_GAMES_PATH,
    pbox_path: Path = DEFAULT_PBOX_PATH,
    spreads_path: Path = DEFAULT_SPREADS_PATH,
    v1_model_path: Path = DEFAULT_V1_MODEL_PATH,
    model_out: Path = DEFAULT_MODEL_OUT,
    eval_out: Path = DEFAULT_EVAL_OUT,
    version: str = "2.0.0",
) -> Dict[str, Any]:
    """Execute end-to-end PIT v2 feature build, strictly-CV training, and pure-JSON export."""
    if Path(model_out).resolve() == DEFAULT_V1_MODEL_PATH.resolve():
        raise ValueError("Refusing to overwrite frozen data/models/regseason_v1.json")

    t0 = time.perf_counter()
    games_df = pd.read_parquet(games_path)
    pbox_df = pd.read_parquet(pbox_path)
    spreads_df = pd.read_parquet(spreads_path) if Path(spreads_path).is_file() else None

    feat_v2 = build_regseason_pit_features(games_df, pbox_df)
    t_v2 = time.perf_counter() - t0
    feat_v1 = build_regseason_pit_features(
        games_df,
        pbox_df,
        config=PITFeatureConfig.v1_legacy(),
        player_config=PlayerImpactConfig.v1_legacy(),
    )
    t_feat = time.perf_counter() - t0

    result = train_and_evaluate_regseason_v2(
        feat_v2,
        v1_feat_df=feat_v1,
        spreads_df=spreads_df,
        v1_artifact_path=v1_model_path,
        version=version,
    )

    _write_json_atomic(result.artifact.model_dump(mode="json"), model_out)
    _write_json_atomic(result.eval_summary, eval_out)

    reloaded = load_pure_json_artifact(model_out, verify_hash=True)
    if not verify_artifact_sha256(reloaded):
        raise RuntimeError(f"Exported artifact failed SHA-256 verification: {model_out}")

    elapsed = time.perf_counter() - t0
    ev = result.eval_summary
    print(
        f"[regseason_v2] Built {len(feat_v2)} PIT v2 rows in {t_v2:.2f}s "
        f"(+v1 benchmark in {t_feat:.2f}s); trained & exported in {elapsed:.2f}s"
    )
    print(
        f"[regseason_v2] Selected (strictly 2021-2025 CV): link={ev['selected_link']} "
        f"alpha={ev['selected_alpha']} decay={ev['season_decay']} rec={ev['recent_cal_yrs']}yr "
        f"early_gp_temp={ev['early_gp_temp_diagnostic']['selected_temp']} "
        f"sigma_margin={ev['sigma_margin']:.3f} hca_pts={ev['hca_margin_pts']:+.3f} "
        f"sha256={ev['sha256'][:12]}..."
    )
    print(f"[regseason_v2] Integrity: {ev['integrity']}")

    for split_name in ("cv_2021_2025", "val_2025", "holdout_2026_tr_le_2024", "holdout_2026", "forward_2027"):
        sr = ev["splits"][split_name]
        print(f"\n=== {split_name.upper()} (n={int(sr['regseason_v2']['n_games'])}) ===")
        for key, label in (
            ("regseason_v2", "HoopsLab RegSeason v2"),
            ("regseason_v1", "HoopsLab RegSeason v1"),
            ("vegas_closing", "Vegas Closing (Bench)"),
            ("net_rtg_baseline", "PIT Raw NetRtg"),
            ("elo_baseline", "PIT 538 Margin Elo"),
        ):
            m = sr[key]
            if int(m.get("n_games", 0)) <= 0:
                continue
            extra = ""
            if "delta_ll_vs_v1" in m:
                extra += f" (vs v1={m['delta_ll_vs_v1']:+.4f})"
            elif "delta_ll_vs_bench" in m:
                extra += f" (vs Elo={m['delta_ll_vs_bench']:+.4f})"
            print(
                f"  {label:22s}: LL={m['log_loss']:.4f}  Brier={m['brier']:.4f}  "
                f"Acc={m['accuracy_pct']:5.2f}%  ECE={m['ece']:.4f}{extra}"
            )
    return ev


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HoopsLab NBA Regular Season v2 pure-JSON model.")
    parser.add_argument("--games", type=Path, default=DEFAULT_GAMES_PATH)
    parser.add_argument("--pbox", type=Path, default=DEFAULT_PBOX_PATH)
    parser.add_argument("--spreads", type=Path, default=DEFAULT_SPREADS_PATH)
    parser.add_argument("--v1-model", type=Path, default=DEFAULT_V1_MODEL_PATH)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_OUT)
    parser.add_argument("--eval-out", type=Path, default=DEFAULT_EVAL_OUT)
    parser.add_argument("--version", type=str, default="2.0.0")
    args = parser.parse_args()

    run_training(
        games_path=args.games,
        pbox_path=args.pbox,
        spreads_path=args.spreads,
        v1_model_path=args.v1_model,
        model_out=args.model_out,
        eval_out=args.eval_out,
        version=args.version,
    )


if __name__ == "__main__":
    main()
