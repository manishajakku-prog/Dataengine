"""Comprehensive, reproducible evaluation suite for the FSD Data Engine.

Runs:
1. Telemetry QA metrics across all 300 frames against telemetry_ground_truth.json
2. Fog augmentation brightness/contrast check + eval/fog_check.png
3. Stratified 120-frame (40 day / 40 dusk / 40 night) YOLOv8n robustness test
4. Stratified 50-frame Gemini VLM agreement (cached in eval/vlm_cache.json)
5. Before/After held-out robustness test on the weakest variation (conf=0.25 vs 0.15)
6. Hard-case score vs. CLIP-only Top-20 precision against proxy ground truth
7. Writes eval/results.json and eval/results.md
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from google import genai
from google.genai import types
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.db import Frame, SessionLocal
from app.search import search_frames
from app.synthetic import VARIATIONS, apply_variation, count_yolo_detections, get_yolo_model
from eval.run_fog_and_qa import run_fog_check, run_qa_all_frames

SEED = 42
EVAL_DIR = Path(__file__).resolve().parent
VLM_CACHE_PATH = EVAL_DIR / "vlm_cache.json"

VLM_EVAL_PROMPT = """Analyze this dashcam driving frame and return ONLY valid JSON:
{
  "time_of_day": "<day|dusk|night>",
  "weather": "<clear|overcast|rain|fog|snow>",
  "person_count": <int>,
  "car_count": <int>
}"""


def stratified_sample(db, per_bucket: Dict[str, int], seed: int = SEED, exclude_ids: set = None) -> List[Frame]:
    rng = random.Random(seed)
    exclude_ids = exclude_ids or set()
    chosen: List[Frame] = []
    for tod, k in per_bucket.items():
        pool = [
            f
            for f in db.query(Frame).filter(Frame.time_of_day == tod).order_by(Frame.id.asc()).all()
            if f.frame_id not in exclude_ids
        ]
        chosen.extend(rng.sample(pool, min(k, len(pool))))
    return chosen


def run_robustness_at_scale(frames: List[Frame]) -> Dict[str, Any]:
    model = get_yolo_model()
    per_var_orig = defaultdict(int)
    per_var_var = defaultdict(int)
    by_tod_orig: Dict[str, Dict[str, int]] = {t: defaultdict(int) for t in ("day", "dusk", "night")}
    by_tod_var: Dict[str, Dict[str, int]] = {t: defaultdict(int) for t in ("day", "dusk", "night")}

    for f in frames:
        img = cv2.imread(f.file_path)
        if img is None:
            continue
        orig_counts = count_yolo_detections(model, img, conf=0.25)
        orig_total = sum(orig_counts.values())
        tod = f.time_of_day if f.time_of_day in by_tod_orig else "day"

        for v in VARIATIONS:
            var_img = apply_variation(img, v)
            var_counts = count_yolo_detections(model, var_img, conf=0.25)
            var_total = sum(var_counts.values())

            per_var_orig[v] += orig_total
            per_var_var[v] += var_total
            by_tod_orig[tod][v] += orig_total
            by_tod_var[tod][v] += var_total

    overall = []
    for v in VARIATIONS:
        o = per_var_orig[v]
        vr = per_var_var[v]
        ret = round(min(1.0, vr / o), 4) if o > 0 else 1.0
        overall.append(
            {
                "variation": v,
                "baseline_detections": o,
                "variant_detections": vr,
                "retention": ret,
            }
        )

    split_tod: Dict[str, Dict[str, float]] = {}
    for tod in ("day", "dusk", "night"):
        split_tod[tod] = {}
        for v in VARIATIONS:
            o = by_tod_orig[tod][v]
            vr = by_tod_var[tod][v]
            split_tod[tod][v] = round(min(1.0, vr / o), 4) if o > 0 else 1.0

    weakest = min(overall, key=lambda x: x["retention"])["variation"]
    return {
        "frames_tested": len(frames),
        "per_variation": overall,
        "by_time_of_day": split_tod,
        "weakest_variation": weakest,
    }


def _encode_resized_jpeg(image_path: str, max_side: int = 640, quality: int = 80) -> bytes:
    """Resize image to max_side on long edge and encode as JPEG bytes."""
    pil_img = Image.open(image_path).convert("RGB")
    pil_img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def run_vlm_agreement(frames: List[Frame], max_vlm_calls: int = 15) -> Dict[str, Any]:
    settings = get_settings()
    model_name = settings.gemini_model
    prompt_hash = hashlib.sha256(VLM_EVAL_PROMPT.encode("utf-8")).hexdigest()[:12]

    cache: Dict[str, Any] = {}
    if VLM_CACHE_PATH.exists():
        cache = json.loads(VLM_CACHE_PATH.read_text(encoding="utf-8"))

    client = None
    if settings.gemini_api_key:
        client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(timeout=90000),
        )

    yolo = get_yolo_model()
    tod_labels = ["day", "dusk", "night"]
    tod_cm = {gt: {pred: 0 for pred in tod_labels} for gt in tod_labels}
    weather_counts: Counter[str] = Counter()
    tod_correct = 0
    person_errors: List[int] = []
    car_errors: List[int] = []
    evaluated = 0
    new_api_calls = 0
    quota_exceeded = False
    stopped_due_to_limit = False
    failed_frames: List[Dict[str, str]] = []

    for f in frames:
        cache_key = f"{f.frame_id}::{model_name}::{prompt_hash}"
        vlm_res = cache.get(cache_key)

        if vlm_res is None:
            if quota_exceeded:
                failed_frames.append({"frame_id": f.frame_id, "error": "HTTP 429 Quota Exceeded (stopped further calls)"})
                continue
            if new_api_calls >= max_vlm_calls:
                stopped_due_to_limit = True
                failed_frames.append({"frame_id": f.frame_id, "error": f"Stopped: reached --max-vlm-calls limit ({max_vlm_calls})"})
                continue

            if client is None:
                failed_frames.append({"frame_id": f.frame_id, "error": "GEMINI_API_KEY missing"})
                continue

            img_bytes = _encode_resized_jpeg(f.file_path, max_side=640, quality=80)
            img_part = types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")
            new_api_calls += 1
            delay = 2.0
            for attempt in range(4):
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=[img_part, VLM_EVAL_PROMPT],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            temperature=0.1,
                        ),
                    )
                    vlm_res = json.loads(resp.text or "{}")
                    cache[cache_key] = vlm_res
                    VLM_CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
                    break
                except Exception as exc:
                    err_str = str(exc)
                    is_429 = (
                        "429" in err_str
                        or "resource_exhausted" in err_str.lower()
                        or getattr(exc, "code", None) == 429
                    )
                    if is_429:
                        quota_exceeded = True
                        failed_frames.append({"frame_id": f.frame_id, "error": err_str[:220]})
                        vlm_res = None
                        break  # Stop immediately on 429, no retries!

                    if attempt < 3:
                        time.sleep(delay)
                        delay *= 2.0
                        continue
                    failed_frames.append({"frame_id": f.frame_id, "error": err_str[:220]})
                    vlm_res = None
                    break

        if not vlm_res:
            continue

        evaluated += 1
        gt_tod = f.time_of_day if f.time_of_day in tod_labels else "day"
        pred_tod = str(vlm_res.get("time_of_day", "day")).lower().strip()
        if pred_tod not in tod_labels:
            pred_tod = "day"
        tod_cm[gt_tod][pred_tod] += 1
        if gt_tod == pred_tod:
            tod_correct += 1

        weather_counts[str(vlm_res.get("weather", "clear")).lower().strip()] += 1

        img = cv2.imread(f.file_path)
        y_counts = count_yolo_detections(yolo, img, conf=0.25) if img is not None else {"person": 0, "car": 0}
        person_errors.append(abs(int(vlm_res.get("person_count", 0)) - y_counts.get("person", 0)))
        car_errors.append(abs(int(vlm_res.get("car_count", 0)) - y_counts.get("car", 0)))

    return {
        "gemini_model": model_name,
        "frames_requested": len(frames),
        "frames_evaluated": evaluated,
        "new_api_calls_made": new_api_calls,
        "max_vlm_calls_limit": max_vlm_calls,
        "quota_exceeded": quota_exceeded,
        "stopped_due_to_limit": stopped_due_to_limit,
        "errors_count": len(failed_frames),
        "failed_frames": failed_frames[:10],
        "time_of_day_accuracy": round(tod_correct / evaluated, 4) if evaluated else 0.0,
        "time_of_day_confusion_matrix": tod_cm,
        "weather_distribution": dict(weather_counts),
        "person_count_mae_vs_yolo": round(sum(person_errors) / evaluated, 4) if evaluated else 0.0,
        "car_count_mae_vs_yolo": round(sum(car_errors) / evaluated, 4) if evaluated else 0.0,
        "note": "dgural/bdd100k HuggingFace rows contain images without BDD JSON attribute labels; time_of_day is compared against calibrated brightness buckets and person/car counts against YOLOv8n reference detections.",
    }


def run_before_after(heldout_frames: List[Frame], weakest_variation: str) -> Dict[str, Any]:
    model = get_yolo_model()
    orig_before = var_before = 0
    orig_after = var_after = 0

    for f in heldout_frames:
        img = cv2.imread(f.file_path)
        if img is None:
            continue
        var_img = apply_variation(img, weakest_variation)

        # Before: YOLOv8n @ conf=0.25
        ob = sum(count_yolo_detections(model, img, conf=0.25).values())
        vb = sum(count_yolo_detections(model, var_img, conf=0.25).values())
        orig_before += ob
        var_before += vb

        # After: YOLOv8n @ conf=0.15 (inference threshold adjustment, NOT retraining)
        oa = sum(count_yolo_detections(model, img, conf=0.15).values())
        va = sum(count_yolo_detections(model, var_img, conf=0.15).values())
        orig_after += oa
        var_after += va

    ret_before = round(min(1.0, var_before / orig_before), 4) if orig_before > 0 else 1.0
    ret_after = round(min(1.0, var_after / orig_after), 4) if orig_after > 0 else 1.0

    return {
        "variation": weakest_variation,
        "heldout_frames": len(heldout_frames),
        "change_applied": "Lowered YOLOv8n inference confidence threshold from 0.25 to 0.15 (no model retraining).",
        "before": {"baseline_detections": orig_before, "variant_detections": var_before, "retention": ret_before},
        "after": {"baseline_detections": orig_after, "variant_detections": var_after, "retention": ret_after},
    }


def run_hard_case_eval(db) -> Dict[str, Any]:
    query = "pedestrian crossing at night in rain or fog"
    top_clip = search_frames(db, query=query, n=20, sort_by="similarity")
    top_hard = search_frames(db, query=query, n=20, sort_by="hard_case")

    yolo = get_yolo_model()

    def is_proxy_hard(item: Dict[str, Any]) -> bool:
        if item["time_of_day"] == "night":
            return True
        f = db.query(Frame).filter(Frame.frame_id == item["frame_id"]).first()
        if f and Path(f.file_path).exists():
            img = cv2.imread(f.file_path)
            if img is not None:
                counts = count_yolo_detections(yolo, img, conf=0.25)
                if counts.get("person", 0) >= 5:
                    return True
        return False

    clip_hits = sum(1 for x in top_clip if is_proxy_hard(x))
    hard_hits = sum(1 for x in top_hard if is_proxy_hard(x))

    return {
        "query": query,
        "proxy_ground_truth": "time_of_day == 'night' OR YOLOv8n person count >= 5",
        "clip_only_precision_at_20": round(clip_hits / max(1, len(top_clip)), 4),
        "hard_case_score_precision_at_20": round(hard_hits / max(1, len(top_hard)), 4),
        "clip_hits": clip_hits,
        "hard_case_hits": hard_hits,
    }


def write_markdown(results: Dict[str, Any], out_md: Path) -> None:
    qa = results["qa_all_frames"]
    fog = results["fog_check"]
    rob = results["robustness_at_scale"]
    vlm = results["vlm_agreement"]
    ba = results["robustness_before_after"]
    hc = results["hard_case_eval"]

    lines = [
        "# FSD Data Engine — Evaluation Report",
        "",
        f"- **Gemini Model**: `{results['gemini_model']}`",
        f"- **Random Seed**: `{results['seed']}`",
        "",
        "## 1. Telemetry QA Metrics (All 300 Frames)",
        f"- **Overall**: Precision = `{qa['precision']}`, Recall = `{qa['recall']}`, F1 = `{qa['f1']}` (`tp={qa['tp']}, fp={qa['fp']}, fn={qa['fn']}`)",
        "",
        "| Mismatch Type | Total | Caught | Recall |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for mtype, stats in qa["per_mismatch_type"].items():
        lines.append(f"| `{mtype}` | {stats['total']} | {stats['caught']} | {stats['recall']} |")
    lines.extend(
        [
            "",
            f"> Note: {qa['note']}",
            "",
            "## 2. Fog Augmentation Check (`eval/fog_check.png`)",
            f"- **Original Mean Brightness / Contrast**: `{fog['orig_mean_brightness']}` / `{fog['orig_mean_contrast']}`",
            f"- **Fog Mean Brightness / Contrast**: `{fog['fog_mean_brightness']}` / `{fog['fog_mean_contrast']}`",
            f"- **Washed Out**: `{fog['washed_out']}`",
            "",
            f"## 3. Robustness at Scale ({rob['frames_tested']} Stratified Frames)",
            "| Variation | Baseline Detections | Variant Detections | Retention | Day | Dusk | Night |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rob["per_variation"]:
        v = row["variation"]
        d = rob["by_time_of_day"]["day"][v]
        du = rob["by_time_of_day"]["dusk"][v]
        ni = rob["by_time_of_day"]["night"][v]
        lines.append(
            f"| `{v}` | {row['baseline_detections']} | {row['variant_detections']} | {row['retention']} | {d} | {du} | {ni} |"
        )

    lines.extend(
        [
            "",
            f"## 4. VLM Agreement ({vlm['frames_evaluated']}/{vlm['frames_requested']} Stratified Frames)",
            f"- **Frames Succeeded**: `{vlm['frames_evaluated']}` frames evaluated successfully.",
            f"- **New API Calls Made**: `{vlm.get('new_api_calls_made', 0)}` (call limit `--max-vlm-calls` = `{vlm.get('max_vlm_calls_limit', 15)}`).",
            (
                f"- **Quota Status**: Stopped immediately upon HTTP 429 quota exhaustion (no further retries attempted)."
                if vlm.get("quota_exceeded")
                else (
                    f"- **Call Limit Status**: Stopped after reaching `--max-vlm-calls` limit."
                    if vlm.get("stopped_due_to_limit")
                    else f"- **Status**: Completed."
                )
            ),
            f"- **Time-of-Day Accuracy**: `{vlm['time_of_day_accuracy']}`",
            f"- **Person Count MAE (vs YOLOv8n)**: `{vlm['person_count_mae_vs_yolo']}`",
            f"- **Car Count MAE (vs YOLOv8n)**: `{vlm['car_count_mae_vs_yolo']}`",
            f"- **Weather Distribution**: `{json.dumps(vlm['weather_distribution'])}`",
            f"- **Time-of-Day Confusion Matrix**: `{json.dumps(vlm['time_of_day_confusion_matrix'])}`",
            f"> Note: {vlm['note']}",
            "",
            f"## 5. Robustness Before / After (`{ba['variation']}` on {ba['heldout_frames']} Held-Out Frames)",
            f"- **Change**: {ba['change_applied']}",
            f"- **Before (`conf=0.25`)**: `{ba['before']['variant_detections']}/{ba['before']['baseline_detections']}` (**Retention = `{ba['before']['retention']}`**)",
            f"- **After (`conf=0.15`)**: `{ba['after']['variant_detections']}/{ba['after']['baseline_detections']}` (**Retention = `{ba['after']['retention']}`**)",
            "",
            "## 6. Hard-Case Score vs. CLIP-Only (Top 20)",
            f"- **Query**: `{hc['query']}`",
            f"- **Proxy Ground Truth**: `{hc['proxy_ground_truth']}`",
            f"- **CLIP-Only Precision@20**: `{hc['clip_only_precision_at_20']}` ({hc['clip_hits']}/20)",
            f"- **Hard-Case Score Precision@20**: `{hc['hard_case_score_precision_at_20']}` ({hc['hard_case_hits']}/20)",
        ]
    )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vlm-only", action="store_true", help="Only re-run VLM agreement and update existing results.json/md.")
    parser.add_argument("--max-vlm-calls", type=int, default=15, help="Maximum new Gemini VLM API calls before stopping (default: 15). Cached frames do not count.")
    args = parser.parse_args()

    settings = get_settings()
    db = SessionLocal()
    results_json_path = EVAL_DIR / "results.json"
    try:
        vlm_frames = stratified_sample(db, {"day": 17, "dusk": 17, "night": 16}, seed=SEED)
        vlm = run_vlm_agreement(vlm_frames, max_vlm_calls=args.max_vlm_calls)

        if args.vlm_only and results_json_path.exists():
            results = json.loads(results_json_path.read_text(encoding="utf-8"))
            results["vlm_agreement"] = vlm
        else:
            qa = run_qa_all_frames(db, settings.data_dir / "telemetry_ground_truth.json")
            fog = run_fog_check(db, EVAL_DIR / "fog_check.png", seed=SEED)

            rob_frames = stratified_sample(db, {"day": 40, "dusk": 40, "night": 40}, seed=SEED)
            rob_ids = {f.frame_id for f in rob_frames}
            rob = run_robustness_at_scale(rob_frames)

            heldout = stratified_sample(db, {"day": 10, "dusk": 10, "night": 10}, seed=SEED + 1, exclude_ids=rob_ids)
            before_after = run_before_after(heldout, rob["weakest_variation"])

            hard_case = run_hard_case_eval(db)

            results = {
                "gemini_model": settings.gemini_model,
                "seed": SEED,
                "qa_all_frames": qa,
                "fog_check": fog,
                "robustness_at_scale": rob,
                "vlm_agreement": vlm,
                "robustness_before_after": before_after,
                "hard_case_eval": hard_case,
            }

        results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        write_markdown(results, EVAL_DIR / "results.md")
        print(f"VLM AGREEMENT COMPLETE: {vlm['frames_evaluated']}/{vlm['frames_requested']} evaluated, {vlm['errors_count']} failed, quota_exceeded={vlm['quota_exceeded']}.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
