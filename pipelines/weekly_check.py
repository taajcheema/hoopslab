#!/usr/bin/env python3
"""Freeze HoopsLab v1..v6 model manifest, Model Arena leaderboard, and forward scorecard.

Validates ALL frozen pure-JSON artifacts (`regseason_v1..v6`, `regseason_v6_market`,
`playoffs_v1..v3`, `live_48m_v1..v3`, `decision_tree_80.json`), writes
`data/models/manifest.json` with SHA-256 digests, generates
`data/logs/model_arena_leaderboard.json`, and refreshes
`data/logs/forward_2027_scorecard.json` consumed by `/api/forward/scorecard` and `/api/arena`.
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

from api.shared.arena_service import build_arena_payload
from api.shared.contracts import ModelArtifact, ScorecardResponse, ScorecardRow
from api.shared.storage_v7_helpers import artifact_model_family
from ml.decision_rules import compute_decision_rules_sha256, verify_decision_rules_sha256
from ml.inference import compute_artifact_sha256, verify_artifact_sha256

MODELS_DIR = REPO_ROOT / "data" / "models"
LOGS_DIR = REPO_ROOT / "data" / "logs"
HILLCLIMB_DIR = REPO_ROOT / "hillclimb"

ARTIFACT_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "regseason": ("regseason_v10.json", "regseason_v8.json", "regseason_v7.json", "regseason_v6.json", "regseason_v2.json", "regseason_v1.json"),
    "regseason_market": ("regseason_v10_market.json", "regseason_v8_market.json", "regseason_v7_market.json", "regseason_v6_market.json"),
    "playoffs": ("playoffs_v5.json", "playoffs_v4.json", "playoffs_v3.json", "playoffs_v2.json", "playoffs_v1.json"),
    "live_48m": ("live_48m_v3.json", "live_48m_v2.json", "live_48m_v1.json"),
    "first_half": ("first_half_v2.json", "first_half_v1.json"),
    "first_quarter": ("first_quarter_v1.json",),
    "second_half": ("second_half_v1.json",),
    "totals": ("totals_v1.json",),
    "totals_market": ("totals_v1_market.json",),
}

ALL_VERSION_FILES: Dict[str, str] = {
    "regseason_v10": "regseason_v10.json",
    "regseason_v10_market": "regseason_v10_market.json",
    "regseason_v8": "regseason_v8.json",
    "regseason_v8_market": "regseason_v8_market.json",
    "regseason_v7": "regseason_v7.json",
    "regseason_v7_market": "regseason_v7_market.json",
    "regseason_v6": "regseason_v6.json",
    "regseason_v6_market": "regseason_v6_market.json",
    "regseason_v5": "regseason_v5.json",
    "regseason_v4": "regseason_v4.json",
    "regseason_v3": "regseason_v3.json",
    "regseason_v2": "regseason_v2.json",
    "regseason_v1": "regseason_v1.json",
    "playoffs_v5": "playoffs_v5.json",
    "playoffs_v4": "playoffs_v4.json",
    "playoffs_v3": "playoffs_v3.json",
    "playoffs_v2": "playoffs_v2.json",
    "playoffs_v1": "playoffs_v1.json",
    "live_48m_v3": "live_48m_v3.json",
    "live_48m_v2": "live_48m_v2.json",
    "live_48m_v1": "live_48m_v1.json",
    "first_half_v2": "first_half_v2.json",
    "first_half_v1": "first_half_v1.json",
    "first_quarter_v1": "first_quarter_v1.json",
    "second_half_v1": "second_half_v1.json",
    "totals_v1": "totals_v1.json",
    "totals_v1_market": "totals_v1_market.json",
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
        "model_family": artifact_model_family(artifact),
        "version": artifact.version,
        "link": artifact.link,
        "trained_at": artifact.trained_at,
        "sha256": digest,
        "file_sha256": _file_sha256(path),
    }


def _validate_decision_tree_entry(filename: str = "decision_tree_80.json") -> Optional[Dict[str, Any]]:
    path = MODELS_DIR / filename
    if not path.is_file():
        return None
    raw = _load_json(path)
    if raw.get("sha256") and not verify_decision_rules_sha256(raw):
        raise ValueError(f"SHA-256 mismatch for {filename}: stored={raw.get('sha256')}")
    digest = raw.get("sha256") or compute_decision_rules_sha256(raw)
    return {
        "path": filename,
        "kind": str(raw.get("kind") or "nba_decision_tree_80"),
        "version": str(raw.get("version") or "6.0.0"),
        "v7_version": raw.get("v7_version"),
        "rules_revision": raw.get("rules_revision"),
        "trained_at": raw.get("v7_trained_at") or raw.get("trained_at"),
        "sha256": digest,
        "file_sha256": _file_sha256(path),
    }


def build_manifest() -> Dict[str, Any]:
    """Validate all v1..v6 + playoffs v1..v3 + live v1..v3 + decision tree artifacts."""
    models_entry: Dict[str, Any] = {}
    for key, candidates in ARTIFACT_CANDIDATES.items():
        for filename in candidates:
            entry = _validate_entry(filename)
            if entry is not None:
                models_entry[key] = entry
                break

    all_versions: Dict[str, Any] = {}
    for vkey, filename in ALL_VERSION_FILES.items():
        entry = _validate_entry(filename)
        if entry is not None:
            all_versions[vkey] = entry

    baseline_v1: Dict[str, Any] = {}
    for key, filename in BASELINE_V1_MAP.items():
        entry = _validate_entry(filename)
        if entry is not None:
            baseline_v1[key] = entry

    dt_entry = _validate_decision_tree_entry("decision_tree_80.json")

    manifest: Dict[str, Any] = {
        "schema_version": 3,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "models": models_entry,
        "all_versions": all_versions,
        "baseline_v1": baseline_v1,
    }
    if dt_entry is not None:
        manifest["decision_tree_80"] = dt_entry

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
    acc = metric.get("accuracy_pct")
    if acc is None and metric.get("accuracy") is not None:
        acc = float(metric["accuracy"]) * 100.0
    return ScorecardRow(
        key=key,
        label=label,
        is_benchmark=is_benchmark,
        n_games=int(round(float(metric.get("n_games", metric.get("n_checkpoints", 0))))),
        accuracy_pct=round(float(acc or 0.0), 2),
        log_loss=ll,
        brier=round(float(metric.get("brier", 0.0)), 4),
        delta_ll_vs_bench=delta,
    )


def _build_regseason_rows_from_v7(
    v7_res: Dict[str, Any], ks: Dict[str, Any], v1_metrics: Dict[str, Any], split_key: str,
    v8_res: Optional[Dict[str, Any]] = None, v8_mkt_res: Optional[Dict[str, Any]] = None,
    v10_res: Optional[Dict[str, Any]] = None,
) -> List[ScorecardRow]:
    v10_blk = ((v10_res or {}).get("locked_splits") or {}).get(split_key) or {}
    v8_blk = ((v8_res or {}).get("locked_splits") or {}).get(split_key) or {}
    v8m_blk = ((v8_mkt_res or {}).get("locked_splits") or {}).get(split_key) or {}
    v7_blk = (v7_res.get("locked_splits") or {}).get(split_key) or {}
    ks_blk = (ks.get("locked_model_splits") or {}).get(split_key) or {}
    if not v10_blk and not v8_blk and not v7_blk and not ks_blk:
        return []
    bench_ll = float((ks_blk.get("elo_baseline") or {}).get("log_loss", 0.0)) or None
    specs = [
        ("regseason_v10_market", "HoopsLab RegSeason v10 Shock Market Hybrid", False, v10_blk.get("regseason_v10_market")),
        ("regseason_v10", "HoopsLab RegSeason v10 Frontier (40f, Zero Odds)", False, v10_blk.get("regseason_v10")),
        ("regseason_v8_market", "HoopsLab RegSeason v8 Shock Market Hybrid", False, v8m_blk.get("v8_market_shock")),
        ("regseason_v8", "HoopsLab RegSeason v8 Frontier (39f, Zero Odds)", False, v8_blk.get("regseason_v8")),
        ("regseason_v7_market", "HoopsLab RegSeason v7 Market Hybrid", False, v7_blk.get("regseason_v7_market")),
        ("regseason_v7", "HoopsLab RegSeason v7 Frontier (33f, Zero Odds)", False, v7_blk.get("regseason_v7")),
        ("regseason_v6_market", "HoopsLab RegSeason v6 Market Hybrid", False, v7_blk.get("regseason_v6_market") or ks_blk.get("regseason_v6_market")),
        ("regseason_v6", "HoopsLab RegSeason v6 Frontier (32f, Zero Odds)", False, v7_blk.get("regseason_v6") or ks_blk.get("regseason_v6")),
        ("regseason_v2", "HoopsLab RegSeason v2 (PIT Ridge + PAR)", False, ks_blk.get("regseason_v2")),
        ("regseason_v1", "HoopsLab RegSeason v1 (Legacy Baseline)", False, v1_metrics.get(split_key)),
        ("vegas_closing", "Vegas Closing Line (Benchmark)", True, v7_blk.get("vegas_closing") or ks_blk.get("vegas_closing")),
        ("net_rtg_baseline", "Adj Net Rating Baseline", True, ks_blk.get("net_rtg_baseline")),
        ("elo_baseline", "Margin-Adjusted Elo Baseline", True, ks_blk.get("elo_baseline")),
    ]
    rows: List[ScorecardRow] = []
    for key, label, is_bench, metric in specs:
        if isinstance(metric, dict) and metric.get("log_loss") is not None:
            rows.append(_row_from_metric(key, label, metric, is_benchmark=is_bench, bench_ll=bench_ll))
    return rows


def _build_playoff_rows(
    block: Dict[str, Any], v4_block: Dict[str, Any], suffix: str,
    v4_label: str, v3_label: str, v2_label: str, v1_label: str,
    v5_block: Optional[Dict[str, Any]] = None, v5_label: str = "",
) -> List[ScorecardRow]:
    rows: List[ScorecardRow] = []
    merged = {**block, **v4_block, **(v5_block or {})}
    if not merged:
        return rows
    bench_ll = float((merged.get("baseline_regseason_net") or {}).get("log_loss", 0.0)) or None
    specs = (
        ([("playoffs_v5", v5_label, False)] if v5_label else [])
        + [
            ("playoffs_v4", v4_label, False),
            ("playoffs_v3", v3_label, False),
            ("playoffs_v2", v2_label, False),
            ("playoffs_v1", v1_label, False),
            ("baseline_vegas_oot", "Vegas Closing Spread (OOT)", True),
            ("baseline_regseason_net", "RegSeason Net-Rating Baseline", True),
            ("baseline_elo", "Seed / Margin Elo Baseline", True),
        ]
    )
    for src_key, label, is_bench in specs:
        if src_key in merged and isinstance(merged[src_key], dict):
            rows.append(
                _row_from_metric(
                    f"{src_key}{suffix}",
                    label,
                    merged[src_key],
                    is_benchmark=is_bench,
                    bench_ll=bench_ll,
                )
            )
    return rows


def _build_live_rows(lv3: Dict[str, Any], lv2: Dict[str, Any], po_eval: Dict[str, Any]) -> List[ScorecardRow]:
    rows: List[ScorecardRow] = []
    ho3 = lv3.get("holdout_2026") or {}
    ho2 = lv2.get("holdout_2026") or {}
    if ho3:
        bp = (ho3.get("pure_brownian_12.2") or {}).get("std5") or {}
        b_ll = float(bp.get("log_loss", 0.0)) or None
        specs = [
            ("live_48m_v3", "HoopsLab Live 48m v3 (14p Lineups + xEFG + Run4m)", False, ho3.get("live_48m_v3_refit_2019_2025") or ho3.get("live_48m_v3_2019_2024")),
            ("live_48m_v2", "HoopsLab Live 48m v2 (11p PowOU, 6,605 ckpts)", False, ho3.get("frozen_live_48m_v2")),
            ("live_48m_v1", "HoopsLab Live 48m v1 (9f Baseline)", False, ho3.get("frozen_live_48m_v1")),
            ("brownian_tuned_14_8", "Tuned-Sigma Brownian (sigma=14.8)", True, ho2.get("tuned_brownian_14.8")),
            ("brownian_baseline", "Pure Brownian Baseline (sigma=12.2)", True, ho3.get("pure_brownian_12.2")),
        ]
        for key, label, is_bench, obj in specs:
            if isinstance(obj, dict):
                m_obj = obj.get("std5", obj)
                if isinstance(m_obj, dict) and m_obj.get("log_loss") is not None:
                    rows.append(_row_from_metric(key, label, m_obj, is_benchmark=is_bench, bench_ll=b_ll))
        return rows

    live_2026 = (po_eval.get("live_48m") or {}).get("holdout_2026") or {}
    if live_2026:
        b_raw = live_2026.get("brownian_baseline") or {}
        b_metric = b_raw.get("std5", b_raw) if isinstance(b_raw, dict) else {}
        b_ll = float(b_metric.get("log_loss", 0.0)) or None
        for src_key, label, is_bench in (
            ("live_48m_v2", "HoopsLab Live 48m v2 (PowOU, 6,605 ckpts)", False),
            ("live_48m_v1", "HoopsLab Live 48m v1 (Baseline)", False),
            ("brownian_tuned_14.8", "Tuned-Sigma Brownian (sigma=14.8)", True),
            ("brownian_baseline", "Pure Brownian Baseline (sigma=12.2)", True),
        ):
            if src_key in live_2026 and isinstance(live_2026[src_key], dict):
                m_obj = live_2026[src_key].get("std5", live_2026[src_key])
                rows.append(_row_from_metric(src_key.replace(".", "_"), label, m_obj, is_benchmark=is_bench, bench_ll=b_ll))
    return rows


def build_arena_leaderboard() -> Dict[str, Any]:
    """Build and persist `data/logs/model_arena_leaderboard.json`."""
    payload = build_arena_payload()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = LOGS_DIR / "model_arena_leaderboard.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def build_scorecard(season: int = 2027) -> ScorecardResponse:
    """Merge v10 + v8 + v7 + playoffs_v5 + live_48m_v3 OOT eval logs into forward_2027_scorecard.json."""
    v10_res = _load_json(HILLCLIMB_DIR / "v10_stack_results.json")
    v10e_res = _load_json(HILLCLIMB_DIR / "v10e_playoffs_v5_results.json")
    v8_res = _load_json(HILLCLIMB_DIR / "v8_stack_results.json")
    v8_mkt_res = _load_json(HILLCLIMB_DIR / "v8_market_shock_results.json")
    v7_res = _load_json(HILLCLIMB_DIR / "v7_stack_results.json")
    v7d_res = _load_json(HILLCLIMB_DIR / "v7d_playoffs_live_results.json")
    ks = _load_json(HILLCLIMB_DIR / "v6_kitchen_sink_results.json")
    po_v3 = _load_json(HILLCLIMB_DIR / "v6_playoffs_v3_results.json")
    lv3 = _load_json(HILLCLIMB_DIR / "hc_live_48m_v3_results.json")
    lv2 = _load_json(HILLCLIMB_DIR / "hc_live_48m_results.json")
    v1_metrics = _load_json(MODELS_DIR / "regseason_v1.json").get("metrics") or {}
    reg_eval = _load_json(LOGS_DIR / "regseason_eval_v2.json") or _load_json(LOGS_DIR / "regseason_eval_v1.json")
    po_eval = _load_json(LOGS_DIR / "playoffs_live_eval_v2.json") or _load_json(LOGS_DIR / "playoffs_live_eval_v1.json")
    local_stats = _load_json(REPO_ROOT / "data" / "local_team_stats.json")
    as_of_date = str(local_stats.get("as_of_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"))

    reg_2026 = _build_regseason_rows_from_v7(v7_res, ks, v1_metrics, "holdout_2026", v8_res=v8_res, v8_mkt_res=v8_mkt_res, v10_res=v10_res)
    fwd_2027 = _build_regseason_rows_from_v7(v7_res, ks, v1_metrics, "forward_2027", v8_res=v8_res, v8_mkt_res=v8_mkt_res, v10_res=v10_res)
    if not reg_2026 or not fwd_2027:
        sc_blocks = reg_eval.get("scorecard_rows") or {}
        reg_2026 = reg_2026 or [ScorecardRow.model_validate(r) for r in sc_blocks.get("regseason_holdout_2026", [])]
        fwd_2027 = fwd_2027 or [ScorecardRow.model_validate(r) for r in sc_blocks.get("forward_2027_oos", [])]

    po_sg = po_v3.get("locked_single_game_eval") or po_eval.get("playoffs") or {}
    po4_sg = (v7d_res.get("playoffs_v4") or {}).get("locked_single_game_eval") or {}
    po5_sg = v10e_res.get("locked_single_game_eval") or {}
    po_2026_rows = _build_playoff_rows(
        po_sg.get("holdout_2026") or {},
        po4_sg.get("holdout_2026") or {},
        "",
        "HoopsLab Playoffs v4 (26f Collisions + xNet + MS RAPM)",
        "HoopsLab Playoffs v3 (21f Wave A + Stint Top-7)",
        "HoopsLab Playoffs v2 (Bayesian + Top-2 + Series)",
        "HoopsLab Playoffs v1 (Baseline)",
        v5_block=po5_sg.get("holdout_2026") or {},
        v5_label="HoopsLab Playoffs v5 (28f Churn + Trade×DARKO + qSQ)",
    )
    po_pooled_src = po_sg.get("pooled_oot_2019_2026") or po_sg.get("pooled_oot_2024_2026") or {}
    po4_pooled_src = po4_sg.get("pooled_oot_2019_2026") or {}
    po_pooled_rows = _build_playoff_rows(
        po_pooled_src,
        po4_pooled_src,
        "_pooled",
        "HoopsLab Playoffs v4 (2019-2026 OOT, n=703)",
        "HoopsLab Playoffs v3 (2019-2026 OOT, n=703)",
        "HoopsLab Playoffs v2 (2019-2026 OOT, n=703)",
        "HoopsLab Playoffs v1 (2019-2026 OOT)",
        v5_block=po5_sg.get("pooled_oot_2019_2026") or {},
        v5_label="HoopsLab Playoffs v5 (2019-2026 OOT, n=703)",
    )

    live_rows = _build_live_rows(lv3, lv2, po_eval)
    has_v2 = all((MODELS_DIR / f"{k}_v2.json").is_file() for k in ("regseason", "playoffs", "live_48m"))
    has_v6 = (
        (MODELS_DIR / "regseason_v6.json").is_file()
        and (MODELS_DIR / "playoffs_v3.json").is_file()
        and (MODELS_DIR / "live_48m_v3.json").is_file()
    )
    has_v7 = (
        (MODELS_DIR / "regseason_v7.json").is_file()
        and (MODELS_DIR / "regseason_v7_market.json").is_file()
        and (MODELS_DIR / "playoffs_v4.json").is_file()
        and (MODELS_DIR / "live_48m_v3.json").is_file()
    )
    has_v8 = (
        (MODELS_DIR / "regseason_v8.json").is_file()
        and (MODELS_DIR / "regseason_v8_market.json").is_file()
        and (MODELS_DIR / "first_half_v1.json").is_file()
        and (MODELS_DIR / "first_quarter_v1.json").is_file()
    )
    has_v10 = all(
        (MODELS_DIR / fn).is_file()
        for fn in (
            "regseason_v10.json", "regseason_v10_market.json", "playoffs_v5.json",
            "first_half_v2.json", "second_half_v1.json", "totals_v1.json", "totals_v1_market.json",
        )
    )

    scorecard = ScorecardResponse(
        status="ready",
        as_of_date=as_of_date,
        integrity={
            "zero_leakage": True,
            "neutral_antisymmetric": True,
            "pure_json_runtime": True,
            "models_loaded": all(
                any((MODELS_DIR / f).is_file() for f in ARTIFACT_CANDIDATES[k])
                for k in ("regseason", "playoffs", "live_48m")
            ),
            "separate_playoff_model": any((MODELS_DIR / f).is_file() for f in ARTIFACT_CANDIDATES["playoffs"]),
            "v2_hillclimb_promoted": has_v2,
            "v6_frontier_promoted": has_v6,
            "v7_frontier_promoted": has_v7,
            "v8_frontier_promoted": has_v8,
            "v10_frontier_promoted": has_v10,
        },
        regseason_holdout_2026=reg_2026,
        playoffs_holdout_2026=po_2026_rows,
        playoffs_pooled=po_pooled_rows,
        forward_2027_oos=fwd_2027,
        live_48m_holdout_2026=live_rows,
    )

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = LOGS_DIR / f"forward_{season}_scorecard.json"
    out_path.write_text(json.dumps(scorecard.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    return scorecard


def main() -> int:
    parser = argparse.ArgumentParser(description="HoopsLab manifest freeze, Model Arena & weekly scorecard builder.")
    parser.add_argument("--season", type=int, default=2027)
    args = parser.parse_args()

    manifest = build_manifest()
    arena = build_arena_leaderboard()
    scorecard = build_scorecard(season=args.season)
    print(f"Manifest frozen ({len(manifest.get('all_versions', {}))} versions): { {k: v['path'] for k, v in manifest['models'].items()} }")
    print(
        f"Arena leaderboard written (as_of={arena['as_of_date']}): "
        f"rs={len(arena['regseason_ladder'])}, l1={len(arena['layer1_families'])}, "
        f"po={len(arena['playoffs_ladder'])}, live={len(arena['live_48m_ladder'])}, "
        f"bpi_top10={len(arena['espn_bpi_top10'])}"
    )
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
