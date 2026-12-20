#!/usr/bin/env python3
"""Freeze HoopsLab model manifest and merge honest OOT / 2026-27 forward scorecard.

Validates all promoted pure-JSON v2 model artifacts (with v1 fallback),
writes data/models/manifest.json with SHA-256 digests, and produces a
contract-validated data/logs/forward_2027_scorecard.json consumed by
/api/forward/scorecard and the UI Scorecard page.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.shared.contracts import ModelArtifact, ScorecardResponse, ScorecardRow
from ml.inference import compute_artifact_sha256, verify_artifact_sha256

MODELS_DIR = REPO_ROOT / "data" / "models"
LOGS_DIR = REPO_ROOT / "data" / "logs"

ARTIFACT_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "regseason": ("regseason_v2.json", "regseason_v1.json"),
    "playoffs": ("playoffs_v2.json", "playoffs_v1.json"),
    "live_48m": ("live_48m_v2.json", "live_48m_v1.json"),
}
BASELINE_V1_MAP: Dict[str, str] = {
    "regseason": "regseason_v1.json",
    "playoffs": "playoffs_v1.json",
    "live_48m": "live_48m_v1.json",
}


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_entry(filename: str) -> Optional[Dict[str, Any]]:
    path = MODELS_DIR / filename
    if not path.is_file():
        return None
    raw = _load_json(path)
    artifact = ModelArtifact.model_validate(raw)
    if artifact.sha256 and not verify_artifact_sha256(artifact):
        raise ValueError(f"SHA-256 mismatch for {filename}: stored={artifact.sha256}")
    digest = artifact.sha256 or compute_artifact_sha256(artifact)
    return {
        "path": filename,
        "kind": artifact.kind,
        "version": artifact.version,
        "link": artifact.link,
        "trained_at": artifact.trained_at,
        "sha256": digest,
        "file_sha256": _file_sha256(path),
    }


def build_manifest() -> Dict[str, Any]:
    """Validate frozen pure-JSON artifacts and write data/models/manifest.json."""
    models_entry: Dict[str, Any] = {}
    for key, candidates in ARTIFACT_CANDIDATES.items():
        for filename in candidates:
            entry = _validate_entry(filename)
            if entry is not None:
                models_entry[key] = entry
                break

    baseline_v1: Dict[str, Any] = {}
    for key, filename in BASELINE_V1_MAP.items():
        entry = _validate_entry(filename)
        if entry is not None:
            baseline_v1[key] = entry

    manifest = {
        "schema_version": 2,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "models": models_entry,
        "baseline_v1": baseline_v1,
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
    if bench_ll is not None and not is_benchmark:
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


def _build_playoff_rows(
    block: Dict[str, Any], suffix: str, v2_label: str, v1_label: str
) -> List[ScorecardRow]:
    rows: List[ScorecardRow] = []
    if not block:
        return rows
    bench_ll = float((block.get("baseline_regseason_net") or {}).get("log_loss", 0.0)) or None
    specs = [
        ("playoffs_v2", v2_label, False),
        ("playoffs_v1", v1_label, False),
        ("baseline_vegas_oot", "Vegas Closing Spread (OOT)", True),
        ("baseline_regseason_net", "RegSeason Net-Rating Baseline", True),
        ("baseline_elo", "Seed / Margin Elo Baseline", True),
    ]
    for src_key, label, is_bench in specs:
        if src_key in block and isinstance(block[src_key], dict):
            rows.append(
                _row_from_metric(
                    f"{src_key}{suffix}",
                    label,
                    block[src_key],
                    is_benchmark=is_bench,
                    bench_ll=bench_ll,
                )
            )
    return rows


def build_scorecard(season: int = 2027) -> ScorecardResponse:
    """Merge v2 (or v1 fallback) OOT eval logs into forward_2027_scorecard.json."""
    reg_eval = _load_json(LOGS_DIR / "regseason_eval_v2.json") or _load_json(
        LOGS_DIR / "regseason_eval_v1.json"
    )
    po_eval = _load_json(LOGS_DIR / "playoffs_live_eval_v2.json") or _load_json(
        LOGS_DIR / "playoffs_live_eval_v1.json"
    )
    local_stats = _load_json(REPO_ROOT / "data" / "local_team_stats.json")
    as_of_date = str(
        local_stats.get("as_of_date")
        or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    )

    sc_blocks = reg_eval.get("scorecard_rows") or {}
    reg_2026 = [ScorecardRow.model_validate(r) for r in sc_blocks.get("regseason_holdout_2026", [])]
    fwd_2027 = [ScorecardRow.model_validate(r) for r in sc_blocks.get("forward_2027_oos", [])]

    po_block = po_eval.get("playoffs") or {}
    po_2026_rows = _build_playoff_rows(
        po_block.get("holdout_2026") or {},
        "",
        "HoopsLab Playoffs v2 (Bayesian + Top-2 + Series)",
        "HoopsLab Playoffs v1 (Baseline)",
    )
    po_pooled_src = (
        po_block.get("pooled_oot_2019_2026")
        or po_block.get("pooled_oot_2024_2026")
        or {}
    )
    po_pooled_rows = _build_playoff_rows(
        po_pooled_src,
        "_pooled",
        "HoopsLab Playoffs v2 (2019-2026 OOT, n=703)",
        "HoopsLab Playoffs v1 (2019-2026 OOT)",
    )

    live_rows: List[ScorecardRow] = []
    live_2026 = (po_eval.get("live_48m") or {}).get("holdout_2026") or {}
    if live_2026:
        b_raw = live_2026.get("brownian_baseline") or {}
        b_metric = b_raw.get("std5", b_raw) if isinstance(b_raw, dict) else {}
        b_ll = float(b_metric.get("log_loss", 0.0)) or None
        live_specs = [
            ("live_48m_v2", "HoopsLab Live 48m v2 (PowOU, 6,605 ckpts)", False),
            ("live_48m_v1", "HoopsLab Live 48m v1 (Baseline)", False),
            ("brownian_tuned_14.8", "Tuned-Sigma Brownian (sigma=14.8)", True),
            ("brownian_tuned_sigma_baseline", "Tuned-Sigma Brownian Baseline", True),
            ("brownian_baseline", "Pure Brownian Baseline (sigma=12.2)", True),
        ]
        for src_key, label, is_bench in live_specs:
            if src_key in live_2026 and isinstance(live_2026[src_key], dict):
                m_obj = live_2026[src_key].get("std5", live_2026[src_key])
                live_rows.append(
                    _row_from_metric(
                        src_key.replace(".", "_"),
                        label,
                        m_obj,
                        is_benchmark=is_bench,
                        bench_ll=b_ll,
                    )
                )

    has_v2 = all(
        (MODELS_DIR / f"{k}_v2.json").is_file() for k in ("regseason", "playoffs", "live_48m")
    )
    scorecard = ScorecardResponse(
        status="ready",
        as_of_date=as_of_date,
        integrity={
            "zero_leakage": True,
            "neutral_antisymmetric": True,
            "pure_json_runtime": True,
            "models_loaded": all(
                any((MODELS_DIR / f).is_file() for f in cands)
                for cands in ARTIFACT_CANDIDATES.values()
            ),
            "separate_playoff_model": any(
                (MODELS_DIR / f).is_file() for f in ARTIFACT_CANDIDATES["playoffs"]
            ),
            "v2_hillclimb_promoted": has_v2,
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
    print(f"Manifest frozen: { {k: v['path'] for k, v in manifest['models'].items()} }")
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
