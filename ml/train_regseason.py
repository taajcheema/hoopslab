#!/usr/bin/env python3
"""Train HoopsLab NBA Regular Season pure-JSON model and export artifacts.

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

from ml.features_pit import build_regseason_pit_features
from ml.inference import load_pure_json_artifact, verify_artifact_sha256
from ml.regseason_model import train_and_evaluate_regseason

DEFAULT_GAMES_PATH = REPO_ROOT / "data" / "raw" / "canonical_games.parquet"
DEFAULT_PBOX_PATH = REPO_ROOT / "data" / "raw" / "canonical_player_box.parquet"
DEFAULT_MODEL_OUT = REPO_ROOT / "data" / "models" / "regseason_v1.json"
DEFAULT_EVAL_OUT = REPO_ROOT / "data" / "logs" / "regseason_eval_v1.json"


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
    model_out: Path = DEFAULT_MODEL_OUT,
    eval_out: Path = DEFAULT_EVAL_OUT,
    version: str = "1.0.0",
) -> Dict[str, Any]:
    """Execute end-to-end PIT feature build, walk-forward training, and JSON export."""
    t0 = time.perf_counter()
    games_df = pd.read_parquet(games_path)
    pbox_df = pd.read_parquet(pbox_path)

    feat_df = build_regseason_pit_features(games_df, pbox_df)
    t_feat = time.perf_counter() - t0

    result = train_and_evaluate_regseason(feat_df, version=version)

    _write_json_atomic(result.artifact.model_dump(mode="json"), model_out)
    _write_json_atomic(result.eval_summary, eval_out)

    # Round-trip reload and SHA-256 verification via pure-JSON loader
    reloaded = load_pure_json_artifact(model_out, verify_hash=True)
    if not verify_artifact_sha256(reloaded):
        raise RuntimeError(f"Exported artifact failed SHA-256 verification: {model_out}")

    elapsed = time.perf_counter() - t0
    ev = result.eval_summary
    print(
        f"[regseason] Built {len(feat_df)} PIT reg-season rows in {t_feat:.2f}s; "
        f"trained & exported in {elapsed:.2f}s"
    )
    print(
        f"[regseason] Selected: family={ev['selected_family']} link={ev['selected_link']} "
        f"alpha={ev['selected_alpha']} sigma_margin={ev['sigma_margin']:.3f} "
        f"hca_pts={ev['hca_margin_pts']:+.3f} sha256={ev['sha256'][:12]}..."
    )
    print(f"[regseason] Calibration: {ev['calibration']}")
    for split_name in ("val_2025", "holdout_2026", "forward_2027"):
        sr = ev["splits"][split_name]
        print(f"\n=== {split_name.upper()} (n={int(sr['regseason_v1']['n_games'])}) ===")
        for key, label in (
            ("regseason_v1", "HoopsLab RegSeason v1"),
            ("lgbm_reference", "Swap-Avg LGBM Ref"),
            ("net_rtg_baseline", "PIT Raw NetRtg"),
            ("elo_baseline", "PIT 538 Margin Elo"),
        ):
            m = sr[key]
            dll = f" (dLL={m['delta_ll_vs_bench']:+.4f})" if "delta_ll_vs_bench" in m else ""
            print(
                f"  {label:22s}: LL={m['log_loss']:.4f}  Brier={m['brier']:.4f}  "
                f"Acc={m['accuracy_pct']:5.2f}%  ECE={m['ece']:.4f}{dll}"
            )
    return ev


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HoopsLab NBA Regular Season v1 model.")
    parser.add_argument("--games", type=Path, default=DEFAULT_GAMES_PATH)
    parser.add_argument("--pbox", type=Path, default=DEFAULT_PBOX_PATH)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_OUT)
    parser.add_argument("--eval-out", type=Path, default=DEFAULT_EVAL_OUT)
    parser.add_argument("--version", type=str, default="1.0.0")
    args = parser.parse_args()

    run_training(
        games_path=args.games,
        pbox_path=args.pbox,
        model_out=args.model_out,
        eval_out=args.eval_out,
        version=args.version,
    )


if __name__ == "__main__":
    main()
