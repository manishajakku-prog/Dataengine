"""Rigorous evaluation suite for the FSD Data Engine.

Computes:
1. CLIP vs. Keyword Search baseline Precision@K on retrieval queries.
2. Telemetry QA loop Precision, Recall, and F1 against data/telemetry_ground_truth.json.
3. VLM label agreement against human-reviewed / ground-truth labels.
4. Before vs. After YOLOv8n robustness retention across synthetic variations.

Usage:
    python eval/retrieval_eval.py --k 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.db import Frame, Label, ReviewItem, RobustnessResult, SessionLocal
from app.search import search_frames


def precision_at_k(
    retrieved_ids: List[str],
    relevant_substrings: List[str],
    frame_tags: Dict[str, str],
    k: int = 10,
) -> float:
    """Compute Precision@K against frame_id and real scene tags (time_of_day, VLM/YOLO objects)."""
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(
        1
        for fid in top_k
        if any(
            sub.lower() in f"{fid} {frame_tags.get(fid, '')}".lower()
            for sub in relevant_substrings
        )
    )
    return hits / len(top_k)


def _build_frame_tags(db) -> Dict[str, str]:
    """Build real scene tags for each frame from time_of_day and VLM/YOLO labels."""
    tags: Dict[str, str] = {}
    labels_by_id = {lb.frame_id: lb for lb in db.query(Label).all()}
    for f in db.query(Frame).all():
        parts = [f.time_of_day or ""]
        if f.is_blurry:
            parts.append("blurry")
        lb = labels_by_id.get(f.frame_id)
        if lb:
            parts.append(lb.weather or "")
            parts.append(lb.hazard or "")
            for obj in json.loads(lb.objects_json or "[]"):
                parts.append(str(obj.get("type", "")))
        tags[f.frame_id] = " ".join(parts)
    return tags


def keyword_baseline_search(db, query: str, k: int = 10) -> List[str]:
    """Simple metadata keyword baseline (no embeddings) for comparison against CLIP."""
    tokens = [t.lower() for t in query.split() if len(t) > 2]
    frames = db.query(Frame).all()
    scored = []
    for f in frames:
        haystack = f.frame_id.lower()
        score = sum(1 for tok in tokens if tok in haystack)
        scored.append((score, f.frame_id))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [fid for _, fid in scored[:k]]


def evaluate_qa_precision_recall(db) -> Dict[str, float]:
    """Compute QA Precision, Recall, and F1 against telemetry_ground_truth.json."""
    settings = get_settings()
    gt_path = settings.data_dir / "telemetry_ground_truth.json"
    if not gt_path.exists():
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "evaluated_frames": 0}

    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    true_mismatches = set(gt.get("mismatches", {}).keys())

    labeled_ids = {lb.frame_id for lb in db.query(Label).all()}
    if not labeled_ids:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "evaluated_frames": 0}

    flagged_ids = {
        r.frame_id for r in db.query(ReviewItem).all() if r.frame_id in labeled_ids
    }
    gt_in_labeled = true_mismatches & labeled_ids

    tp = len(flagged_ids & gt_in_labeled)
    fp = len(flagged_ids - gt_in_labeled)
    fn = len(gt_in_labeled - flagged_ids)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "evaluated_frames": len(labeled_ids),
    }


def evaluate_vlm_agreement(db) -> Dict[str, float]:
    """Compute VLM label agreement using human-reviewed outcomes (approved vs corrected)."""
    total_labels = db.query(Label).count()
    approved_auto = db.query(Label).filter(Label.is_approved.is_(True)).count()
    corrected = db.query(ReviewItem).filter(ReviewItem.status == "corrected").count()
    agreement = (total_labels - corrected) / total_labels if total_labels > 0 else 0.0
    return {
        "total_labels": total_labels,
        "auto_or_human_approved": approved_auto,
        "human_corrected": corrected,
        "agreement_rate": round(agreement, 4),
    }


def evaluate_robustness_runs(db) -> List[Dict[str, object]]:
    """Summarize robustness retention across runs (before vs. after weak-spot curation)."""
    runs = db.query(RobustnessResult.run_id, RobustnessResult.dataset_name).distinct().all()
    summaries = []
    for run_id, ds_name in runs:
        rows = db.query(RobustnessResult).filter(RobustnessResult.run_id == run_id).all()
        orig_sum = sum(r.orig_total for r in rows)
        var_sum = sum(r.var_total for r in rows)
        ret = round(min(1.0, var_sum / orig_sum), 4) if orig_sum > 0 else 1.0
        summaries.append(
            {
                "run_id": run_id,
                "dataset_name": ds_name,
                "overall_retention": ret,
                "weak_spot_count": sum(1 for r in rows if r.is_weak_spot),
            }
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Rigorous evaluation for FSD Data Engine.")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument(
        "--gt",
        type=Path,
        default=Path(__file__).resolve().parent / "ground_truth.json",
    )
    args = parser.parse_args()

    db = SessionLocal()
    try:
        # 1. CLIP vs Keyword Retrieval
        frame_tags = _build_frame_tags(db)
        queries = [
            {"query": "night driving dark road headlights", "relevant_substrings": ["night"]},
            {"query": "daytime highway sunny clear road", "relevant_substrings": ["day"]},
            {"query": "dusk evening twilight traffic", "relevant_substrings": ["dusk"]},
            {"query": "low light night street", "relevant_substrings": ["night"]},
            {"query": "bright day urban road", "relevant_substrings": ["day"]},
        ]
        clip_scores, kw_scores = [], []
        for item in queries:
            q, rel = item["query"], item["relevant_substrings"]
            clip_fids = [r["frame_id"] for r in search_frames(db=db, query=q, n=args.k)]
            kw_fids = keyword_baseline_search(db=db, query=q, k=args.k)
            clip_scores.append(precision_at_k(clip_fids, rel, frame_tags, k=args.k))
            kw_scores.append(precision_at_k(kw_fids, rel, frame_tags, k=args.k))

        print("=== 1. Retrieval: CLIP vs. Keyword Baseline ===")
        print(f"CLIP Mean Precision@{args.k}:    {sum(clip_scores)/len(clip_scores):.4f}")
        print(f"Keyword Mean Precision@{args.k}: {sum(kw_scores)/len(kw_scores):.4f}")

        # 2. QA Precision / Recall
        print("\n=== 2. Telemetry QA Precision & Recall ===")
        print(json.dumps(evaluate_qa_precision_recall(db), indent=2))

        # 3. VLM Agreement
        print("\n=== 3. VLM Label Agreement ===")
        print(json.dumps(evaluate_vlm_agreement(db), indent=2))

        # 4. Robustness Retention Across Runs
        print("\n=== 4. Robustness Retention Across Runs ===")
        print(json.dumps(evaluate_robustness_runs(db), indent=2))
    finally:
        db.close()


if __name__ == "__main__":
    main()
