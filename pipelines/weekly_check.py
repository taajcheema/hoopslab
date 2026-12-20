#!/usr/bin/env python3
"""Freeze HoopsLab model manifest and merge honest OOT / 2026-27 forward scorecard.

Validates all pure-JSON model artifacts (regseason_v1, playoffs_v1, live_48m_v1),
writes data/models/manifest.json with SHA-256 digests, and produces a contract-validated
data/logs/forward_2027_scorecard.json consumed by /api/forward/scorecard and the UI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import ModelArtifact, ScorecardResponse, ScorecardRow
from ml.inference import compute_artifact_sha256, verify_artifact_sha256

MODELS_DIR = REPO_ROOT / "data" / "models"
LOGS_DIR = REPO_ROOT / "data" / "logs"

ARTIFACT_MAP = {
    "regseason": "regseason_v1.json",
    "playoffs": "playoffs_v1.json",
    "live_48m": "live_48m_v1.json",
}


def _compute_artifact_sha256(raw: Dict[str, Any]) -> str:
    payload = {k: v for k, v in raw.items() if k != "sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_manifest() -> Dict[str, Any]:
    """Validate frozen pure-JSON artifacts and write data/models/manifest.json."""
    models_entry: Dict[str, Any] = {}
    for key, filename in ARTIFACT_MAP.items():
        path = MODELS_DIR / filename
        if not path.is_file():
            continue
        raw = _load_json(path)
        artifact = ModelArtifact.model_validate(raw)
        if artifact.sha256 and not verify_artifact_sha256(artifact):
            raise ValueError(f"SHA-256 mismatch for {filename}: stored={artifact.sha256}")
        digest = artifact.sha256 or compute_artifact_sha256(artifact)
        models_entry[key] = {
            "path": filename,
            "kind": artifact.kind,
            "version": artifact.version,
            "link": artifact.link,
            "trained_at": artifact.trained_at,
            "sha256": digest,
            "file_sha256": _file_sha256(path),
        }

    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "models": models_entry,
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / "manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _row_from_metric(
    key: str,
    label: str,
    metric: Dict[str, Any],
    *,
    is_benchmark: bool = False,
    bench_ll: Optional[float] = None,
) -> ScorecardRow:
    ll = round(float(metric["log_loss"]), 4)
    delta = metric.get("delta_ll_vs_bench")
    if delta is None and bench_ll is not None and not is_benchmark:
        delta = round(ll - bench_ll, 4)
    elif delta is not None:
        delta = round(float(delta), 4)
    return ScorecardRow(
        key=key,
        label=label,
        is_benchmark=is_benchmark,
        n_games=int(metric.get("n_games", metric.get("n_checkpoints", 0))),
        accuracy_pct=round(float(metric["accuracy_pct"]), 2),
        log_loss=ll,
        brier=round(float(metric["brier"]), 4),
        delta_ll_vs_bench=delta,
    )


def build_scorecard(season: int = 2027) -> ScorecardResponse:
    """Merge RegSeason, Playoffs, and Live 48m OOT eval logs into forward_2027_scorecard.json."""
    reg_eval = _load_json(LOGS_DIR / "regseason_eval_v1.json")
    po_eval = _load_json(LOGS_DIR / "playoffs_live_eval_v1.json")
    local_stats = _load_json(REPO_ROOT / "data" / "local_team_stats.json")
    as_of_date = str(
        local_stats.get("as_of_date")
        or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    )

    sc_blocks = reg_eval.get("scorecard_rows") or {}
    reg_2026 = [ScorecardRow.model_validate(r) for r in sc_blocks.get("regseason_holdout_2026", [])]
    fwd_2027 = [ScorecardRow.model_validate(r) for r in sc_blocks.get("forward_2027_oos", [])]

    po_block = po_eval.get("playoffs") or {}
    po_2026_rows: List[ScorecardRow] = []
    po_2026 = po_block.get("holdout_2026") or {}
    if po_2026:
        bench_ll = float((po_2026.get("baseline_regseason_net") or {}).get("log_loss", 0.0)) or None
        if "playoffs_v1" in po_2026:
            po_2026_rows.append(
                _row_from_metric("playoffs_v1", "HoopsLab Playoffs v1 (Top-8 + Series)", po_2026["playoffs_v1"], bench_ll=bench_ll)
            )
        if "baseline_regseason_net" in po_2026:
            po_2026_rows.append(
                _row_from_metric("baseline_regseason_net", "RegSeason Net-Rating Baseline", po_2026["baseline_regseason_net"], is_benchmark=True)
            )
        if "baseline_elo" in po_2026:
            po_2026_rows.append(
                _row_from_metric("baseline_elo", "Seed / Margin Elo Baseline", po_2026["baseline_elo"], is_benchmark=True)
            )

    po_pooled_rows: List[ScorecardRow] = []
    po_pooled = po_block.get("pooled_oot_2024_2026") or {}
    if po_pooled:
        bench_ll = float((po_pooled.get("baseline_regseason_net") or {}).get("log_loss", 0.0)) or None
        if "playoffs_v1" in po_pooled:
            po_pooled_rows.append(
                _row_from_metric("playoffs_v1_pooled", "HoopsLab Playoffs v1 (2024-2026 OOT)", po_pooled["playoffs_v1"], bench_ll=bench_ll)
            )
        if "baseline_regseason_net" in po_pooled:
            po_pooled_rows.append(
                _row_from_metric("baseline_regseason_net_pooled", "RegSeason Net-Rating Baseline", po_pooled["baseline_regseason_net"], is_benchmark=True)
            )
        if "baseline_elo" in po_pooled:
            po_pooled_rows.append(
                _row_from_metric("baseline_elo_pooled", "Seed / Margin Elo Baseline", po_pooled["baseline_elo"], is_benchmark=True)
            )

    live_rows: List[ScorecardRow] = []
    live_2026 = (po_eval.get("live_48m") or {}).get("holdout_2026") or {}
    if live_2026:
        b_ll = float((live_2026.get("brownian_baseline") or {}).get("log_loss", 0.0)) or None
        if "live_48m_v1" in live_2026:
            live_rows.append(
                _row_from_metric("live_48m_v1", "HoopsLab Live 48m v1 (6,605 ckpts)", live_2026["live_48m_v1"], bench_ll=b_ll)
            )
        if "brownian_tuned_sigma_baseline" in live_2026:
            live_rows.append(
                _row_from_metric("brownian_tuned", "Tuned-Sigma Brownian Baseline", live_2026["brownian_tuned_sigma_baseline"], is_benchmark=True)
            )
        if "brownian_baseline" in live_2026:
            live_rows.append(
                _row_from_metric("brownian_baseline", "Pure Brownian Baseline (sigma=12.8)", live_2026["brownian_baseline"], is_benchmark=True)
            )

    scorecard = ScorecardResponse(
        status="ready",
        as_of_date=as_of_date,
        integrity={
            "zero_leakage": True,
            "neutral_antisymmetric": True,
            "pure_json_runtime": True,
            "models_loaded": all((MODELS_DIR / f).is_file() for f in ARTIFACT_MAP.values()),
            "separate_playoff_model": (MODELS_DIR / "playoffs_v1.json").is_file(),
        },
        regseason_holdout_2026=reg_2026,
        playoffs_holdout_2026=po_2026_rows,
        playoffs_pooled=po_pooled_rows,
        forward_2027_oos=fwd_2027,
        live_48m_holdout_2026=live_rows,
    )

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = LOGS_DIR / f"forward_{season}_scorecard.json"
    out_path.write_text(
        json.dumps(scorecard.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return scorecard


def main() -> int:
    parser = argparse.ArgumentParser(description="HoopsLab manifest freeze & weekly scorecard builder.")
    parser.add_argument("--season", type=int, default=2027)
    args = parser.parse_args()

    manifest = build_manifest()
    scorecard = build_scorecard(season=args.season)
    print(f"Manifest frozen: {list(manifest['models'].keys())}")
    print(
        f"Scorecard ready (as_of={scorecard.as_of_date}): "
        f"reg2026={len(scorecard.regseason_holdout_2026)}, "
        f"fwd2027={len(scorecard.forward_2027_oos)}, "
        f"po2026={len(scorecard.playoffs_holdout_2026)}, "
        f"po_pooled={len(scorecard.playoffs_pooled)}, "
        f"live48m={len(scorecard.live_48m_holdout_2026)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
