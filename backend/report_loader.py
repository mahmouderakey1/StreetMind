from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .benchmarks import VERIFIED

EXPORTED_CHARTS = [
    {
        "name": "stage2_standalone_comparison",
        "title": "Stage 2: Standalone Model Comparison",
        "file": "stage2_standalone_comparison.png",
    },
    {
        "name": "stage3_retriever_training_curve",
        "title": "Stage 3: Retriever Fine-Tuning Curve",
        "file": "stage3_retriever_training_curve.png",
    },
    {
        "name": "stage4_ablation_charts",
        "title": "Stage 4: CV Component Ablation",
        "file": "stage4_ablation_charts.png",
    },
    {
        "name": "stage4_retrieval_ablation",
        "title": "Stage 4: Retrieval System Ablation",
        "file": "stage4_retrieval_ablation.png",
    },
    {
        "name": "final_look_contact_sheet",
        "title": "Stage 5: Final Look Gallery Contact Sheet",
        "file": "final_look_contact_sheet.png",
    },
]

EXPORTED_CHART_MAP = {item["name"]: item for item in EXPORTED_CHARTS}


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _f(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def _i(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except Exception:
        return default


def _cv_overall(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    output = []
    for row in rows:
        output.append(
            {
                "model": row.get("Model"),
                "split": str(row.get("Split", "")).upper(),
                "imgsz": _i(row.get("ImgSz")),
                "images": _i(row.get("Images")),
                "instances": _i(row.get("Instances")),
                "precision": _f(row.get("Precision")),
                "recall": _f(row.get("Recall")),
                "f1": _f(row.get("F1")),
                "map50": _f(row.get("mAP@50")),
                "map50_95": _f(row.get("mAP@50-95")),
                "inference_ms": _f(row.get("Inf (ms/img)")),
                "size_mb": _f(row.get("Size (MB)")),
            }
        )
    return output


def _cv_per_class(rows: List[Dict[str, Any]], existing: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    display_lookup = {
        (item.get("model"), item.get("class")): item.get("display_name")
        for item in (existing or [])
    }
    grouped: Dict[tuple, Dict[str, Any]] = {}
    for row in rows:
        key = (row.get("Model"), row.get("Class"))
        entry = grouped.setdefault(
            key,
            {
                "model": row.get("Model"),
                "class": row.get("Class"),
                "display_name": display_lookup.get(key) or row.get("Display Name") or row.get("Class"),
                "val_map50": None,
                "test_map50": None,
                "val_f1": None,
                "test_f1": None,
                "val_p": None,
                "val_r": None,
                "test_p": None,
                "test_r": None,
                "test_map50_95": None,
            },
        )
        row_display = row.get("Display Name")
        if row_display and str(row_display).strip().lower() != str(row.get("Class") or "").strip().lower():
            entry["display_name"] = row_display
        split = str(row.get("Split", "")).upper()
        prefix = "val" if split.startswith("VAL") else "test" if split.startswith("TEST") else split.lower()
        if prefix in {"val", "test"}:
            entry[f"{prefix}_map50"] = _f(row.get("mAP@50"))
            entry[f"{prefix}_f1"] = _f(row.get("F1"))
            entry[f"{prefix}_p"] = _f(row.get("Precision"))
            entry[f"{prefix}_r"] = _f(row.get("Recall"))
            if prefix == "test":
                entry["test_map50_95"] = _f(row.get("mAP@50-95"))
    return sorted(
        grouped.values(),
        key=lambda item: (item.get("val_map50") is None, -(item.get("val_map50") or 0.0)),
    )


def _cv_ablation(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "configuration": row.get("Configuration"),
            "asphalt_dets": _i(row.get("Asphalt Dets")),
            "hazard_dets": _i(row.get("Hazard Dets")),
            "ov_dets": _i(row.get("OV Dets")),
            "total_findings": _i(row.get("Total Findings")),
            "bg_filtered": _i(row.get("BG Filtered")),
            "conflicts_resolved": _i(row.get("Conflicts Resolved")),
            "remaining_overlaps": _i(row.get("Remaining Overlaps")),
            "compound_links": _i(row.get("Compound Links")),
            "mean_damaged_pct": _f(row.get("Mean Damaged %")),
            "mean_latency_ms": _f(row.get("Mean Latency (ms)")),
        }
        for row in rows
    ]


def _cv_components(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "module": row.get("Module"),
            "contribution": row.get("Measured Contribution on 100-Image Audit"),
            "latency_cost": row.get("Latency Cost"),
        }
        for row in rows
    ]


def _cv_gallery(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    output = []
    for row in rows:
        output.append(
            {
                "index": _i(row.get("#")),
                "category": row.get("Showcase Category"),
                "image": row.get("Image"),
                "status": row.get("Road Status"),
                "health": _f(row.get("Health")),
                "damaged_pct": _f(row.get("Damaged %")),
                "asphalt": _i(row.get("Asphalt")),
                "hazards": _i(row.get("Hazards")),
                "ov": _i(row.get("OV")),
                "resolved": _i(row.get("Resolved")),
                "overlaps": _i(row.get("Overlaps")),
                "latency_ms": _f(row.get("Latency (ms)")),
            }
        )
    return output


def _nlp_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "system": row.get("System"),
            "primary_at_1": _f(row.get("Primary@1")),
            "hit_at_1": _f(row.get("Hit@1")),
            "hit_at_3": _f(row.get("Hit@3")),
            "recall_at_5": _f(row.get("Recall@5")),
            "mrr_at_5": _f(row.get("MRR@5")),
            "ndcg_at_5": _f(row.get("NDCG@5")),
            "latency_ms": _f(row.get("Latency (ms)")),
        }
        for row in rows
    ]


def _nlp_language(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "system": row.get("System"),
            "lang": str(row.get("Lang", "")).upper(),
            "queries": _i(row.get("Queries")),
            "primary_at_1": _f(row.get("Primary@1")),
            "hit_at_1": _f(row.get("Hit@1")),
            "hit_at_3": _f(row.get("Hit@3")),
            "recall_at_5": _f(row.get("Recall@5")),
            "mrr_at_5": _f(row.get("MRR@5")),
            "ndcg_at_5": _f(row.get("NDCG@5")),
        }
        for row in rows
    ]


def _nlp_slices(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "system": row.get("System"),
            "slice": row.get("Slice"),
            "primary_at_1": _f(row.get("Primary@1")),
            "hit_at_3": _f(row.get("Hit@3")),
            "recall_at_5": _f(row.get("Recall@5")),
            "mrr_at_5": _f(row.get("MRR@5")),
            "ndcg_at_5": _f(row.get("NDCG@5")),
        }
        for row in rows
    ]


def _nlp_groundedness(data: Dict[str, Any], llm_backend: Optional[str]) -> Dict[str, Any]:
    cases = []
    for row in data.get("audit_table", []) or []:
        cases.append(
            {
                "image": row.get("Image"),
                "lang": str(row.get("Lang", "")).upper(),
                "status": row.get("V3 Status"),
                "health": _f(row.get("Health")),
                "retrieved": row.get("Retrieved Top-K"),
                "valid_cites": row.get("Valid Cites"),
                "hallucinated": _i(row.get("Hallucinated Cites")),
                "entity_coverage": _f(row.get("Entity Cov")),
                "groundedness_pct": _f(row.get("Groundedness %")),
                "generation_s": _f(row.get("Gen (s)")),
            }
        )
    return {
        "evaluated_reports": _i(data.get("evaluated_reports")),
        "mean_groundedness_pct": _f(data.get("mean_groundedness_pct")),
        "total_hallucinated_citations": _i(data.get("total_hallucinated_citations")),
        "mean_generation_time_s": _f(data.get("mean_generation_time_s")),
        "backend": llm_backend,
        "cases": cases,
    }


def _apply_cv(cv: Dict[str, Any], data: Dict[str, Any]) -> None:
    stage2 = data.get("standalone_evaluation_stage2") or {}
    stage4 = data.get("ablation_and_arbitration_stage4") or {}
    stage5 = data.get("final_look_gallery_stage5") or {}
    if stage2.get("overall"):
        cv["overall"] = _cv_overall(stage2["overall"])
    if stage2.get("per_class"):
        cv["per_class"] = _cv_per_class(stage2["per_class"], cv.get("per_class"))
    if stage4.get("ablation_table"):
        cv["ablation"] = _cv_ablation(stage4["ablation_table"])
    if stage4.get("component_contributions"):
        cv["components"] = _cv_components(stage4["component_contributions"])
    if isinstance(stage4.get("arbitration_rules_triggered"), dict):
        cv["arbitration_rules"] = stage4["arbitration_rules_triggered"]
    if isinstance(stage4.get("sam_area_stats"), dict):
        sam = stage4["sam_area_stats"]
        cv["sam_area_stats"] = {
            "evaluated_asphalt_images": _i(sam.get("evaluated_asphalt_images")),
            "mean_box_damaged_pct": _f(sam.get("mean_box_damaged_pct")),
            "mean_sam_damaged_pct": _f(sam.get("mean_sam_damaged_pct")),
            "area_overestimation_reduction_pct": _f(sam.get("area_overestimation_reduction_pct")),
        }
    if stage5.get("summary_table"):
        cv["gallery_summary"] = _cv_gallery(stage5["summary_table"])
    if stage4.get("audit_batch_size") is not None:
        cv["audit_batch_size"] = _i(stage4.get("audit_batch_size"))
    if stage4.get("compound_hazards_linked") is not None:
        cv["compound_hazards_linked"] = stage4.get("compound_hazards_linked")
    if stage5.get("total_showcase_images") is not None:
        cv["showcase_images"] = _i(stage5.get("total_showcase_images"))
    if data.get("engine_version"):
        cv["engine_version"] = data.get("engine_version")


def _apply_nlp(nlp: Dict[str, Any], data: Dict[str, Any]) -> None:
    stage2 = data.get("stage2_baselines") or {}
    stage4 = data.get("stage4_ablation_and_error_analysis") or {}
    stage5 = data.get("stage5_groundedness_summary") or {}
    if stage2.get("overall"):
        nlp["baseline"] = _nlp_rows(stage2["overall"])
    if stage2.get("by_language"):
        nlp["baseline_language"] = _nlp_language(stage2["by_language"])
    if stage4.get("ablation_overall"):
        ablation = _nlp_rows(stage4["ablation_overall"])
        base = next(
            (row for row in ablation if "base hybrid" in str(row.get("system", "")).lower()),
            None,
        )
        for row in ablation:
            if base is not None:
                row["delta_primary_vs_base_hybrid"] = round(
                    row["primary_at_1"] - base["primary_at_1"], 4
                )
                row["delta_ndcg_vs_base_hybrid"] = round(
                    row["ndcg_at_5"] - base["ndcg_at_5"], 4
                )
            else:
                row["delta_primary_vs_base_hybrid"] = 0.0
                row["delta_ndcg_vs_base_hybrid"] = 0.0
        nlp["ablation"] = ablation
    if stage4.get("ablation_by_language"):
        nlp["language"] = _nlp_language(stage4["ablation_by_language"])
    if stage4.get("ablation_by_slice"):
        nlp["slices"] = _nlp_slices(stage4["ablation_by_slice"])
    if stage4.get("win_loss_vs_base_hybrid") is not None:
        win_loss = stage4["win_loss_vs_base_hybrid"]
        existing = nlp.get("win_loss", {}) if isinstance(nlp.get("win_loss"), dict) else {}
        nlp["win_loss"] = {
            "primary1_fixed": _i(win_loss.get("primary1_wins", existing.get("primary1_fixed", 0))),
            "primary1_regressions": _i(
                win_loss.get("primary1_regressions", existing.get("primary1_regressions", 0))
            ),
            "remaining_hit3_misses": _i(
                win_loss.get("remaining_hit3_misses", existing.get("remaining_hit3_misses", 0))
            ),
            "total_queries": _i(win_loss.get("total_queries", existing.get("total_queries", 0))),
            "winner": stage4.get("winner_system") or existing.get("winner"),
        }
    if stage5:
        nlp["groundedness"] = _nlp_groundedness(stage5, data.get("llm_backend"))
    if data.get("sample_reports"):
        nlp["samples"] = data["sample_reports"]
    if data.get("interactive_qa_demos"):
        nlp["interactive_qa"] = data["interactive_qa_demos"]
    if data.get("pipeline_version"):
        nlp["pipeline_version"] = data["pipeline_version"]
    if data.get("retriever_checkpoint_dir"):
        nlp["retriever_checkpoint_dir"] = data["retriever_checkpoint_dir"]
    if data.get("llm_backend"):
        nlp["llm_backend"] = data["llm_backend"]


def _count_lines(path: Path) -> Optional[int]:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    except Exception:
        return None


def _apply_kb_counts(nlp: Dict[str, Any], data_dir: Path) -> None:
    kb = nlp.get("knowledge_base")
    if not isinstance(kb, dict):
        kb = {}
        nlp["knowledge_base"] = kb
    kb_path = data_dir / "kb_chunks.json"
    if kb_path.exists():
        try:
            with open(kb_path, "r", encoding="utf-8") as handle:
                chunks = json.load(handle)
            if isinstance(chunks, list):
                kb["chunks"] = len(chunks)
        except Exception:
            pass
    triplets = _count_lines(data_dir / "retriever_train_val.jsonl")
    if triplets is not None:
        kb["train_val_triplets"] = triplets
    golden = _count_lines(data_dir / "retriever_golden_test.jsonl")
    if golden is not None:
        kb["golden_queries"] = golden


def load_verified(base: Optional[Dict[str, Any]] = None, reports_dir: Optional[Path] = None,
                  data_dir: Optional[Path] = None) -> Dict[str, Any]:
    result = copy.deepcopy(base or VERIFIED)
    root = Path(__file__).resolve().parents[1]
    reports = Path(reports_dir) if reports_dir else root / "assets" / "reports"
    data = Path(data_dir) if data_dir else root / "data"
    cv_path = reports / "streetmind_cv_master_report.json"
    nlp_path = reports / "streetmind_nlp_master_report.json"
    stage2_path = reports / "stage2_standalone_eval.json"
    stage4_path = reports / "stage4_ablation_report.json"
    cv_data = _read_json(cv_path)
    nlp_data = _read_json(nlp_path)
    if cv_data:
        _apply_cv(result.setdefault("cv", {}), cv_data)
        result["source"] = (
            "Live master reports: streetmind_cv_master_report.json + "
            "streetmind_nlp_master_report.json"
        )
    if nlp_data:
        _apply_nlp(result.setdefault("nlp", {}), nlp_data)
        _apply_kb_counts(result["nlp"], data)
    result["artifacts"] = {
        "cv_master": str(cv_path) if cv_path.exists() else None,
        "nlp_master": str(nlp_path) if nlp_path.exists() else None,
        "stage2_standalone_eval": str(stage2_path) if stage2_path.exists() else None,
        "stage4_ablation_report": str(stage4_path) if stage4_path.exists() else None,
        "reports_source": "assets/reports",
    }
    return result


def exported_chart_items(charts_dir: Path) -> List[Dict[str, Any]]:
    items = []
    for spec in EXPORTED_CHARTS:
        path = charts_dir / spec["file"]
        if not path.exists():
            continue
        items.append(
            {
                "name": spec["name"],
                "title": spec["title"],
                "url": f"/api/charts/{spec['name']}.png",
                "bytes": path.stat().st_size,
                "format": "png",
                "source": "exported",
            }
        )
    return items
