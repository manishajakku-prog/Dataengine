"""Prepare real BDD100K driving frames and kinematic telemetry for the FSD Data Engine.

Supports:
1. Local BDD100K directory (data/bdd100k/images/ + labels JSON) if present.
2. Downloading 300+ real BDD100K driving frames from HuggingFace (dgural/bdd100k).
3. Zero-download synthetic road-scene fallback (--source synthetic).

Also generates telemetry.csv (frame_id, speed_kmh, decel_ms2, steering_deg,
yaw_rate_dps, ped_min_dist_m) with ~15% deliberate mismatches and saves
data/telemetry_ground_truth.json for QA precision/recall evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

SCENARIO_PROFILES = [
    "day_highway_cars",
    "night_pedestrian_crossing",
    "dusk_cyclist_swerving",
    "construction_zone_cones",
    "sun_glare_oncoming",
    "heavy_rain_traffic",
    "stalled_vehicle_shoulder",
    "urban_intersection",
]


def download_bdd100k_frames(frames_dir: Path, count: int = 320) -> List[Tuple[str, dict]]:
    """Download real BDD100K driving frames from HuggingFace datasets-server."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    downloaded: List[Tuple[str, dict]] = []
    offset = 0
    batch_size = 50

    while len(downloaded) < count:
        length = min(batch_size, count - len(downloaded))
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=dgural/bdd100k&config=default&split=train&offset={offset}&length={length}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        rows = payload.get("rows", [])
        if not rows:
            break

        for row_wrap in rows:
            row = row_wrap.get("row", {})
            img_info = row.get("image", {})
            img_src = img_info.get("src")
            if not img_src:
                continue
            idx = len(downloaded) + 1
            frame_id = f"bdd_{idx:04d}"
            out_path = frames_dir / f"{frame_id}.jpg"
            try:
                img_req = urllib.request.Request(img_src, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(img_req, timeout=20) as img_resp:
                    out_path.write_bytes(img_resp.read())

                # Quick brightness check to hint realistic baseline telemetry
                img = cv2.imread(str(out_path))
                if img is None:
                    out_path.unlink(missing_ok=True)
                    continue
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                brightness = float(np.mean(gray))
                downloaded.append(
                    (
                        frame_id,
                        {
                            "source": "bdd100k",
                            "brightness": brightness,
                            "is_stopped": False,
                            "has_hazard": False,
                        },
                    )
                )
            except Exception:
                out_path.unlink(missing_ok=True)
                continue

        offset += len(rows)

    return downloaded


def _draw_car(img: np.ndarray, x: int, y: int, scale: float, color: Tuple[int, int, int], night: bool = False) -> None:
    w, h = int(90 * scale), int(48 * scale)
    cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
    cv2.rectangle(
        img,
        (x + int(w * 0.18), y - int(h * 0.45)),
        (x + int(w * 0.82), y),
        tuple(max(0, c - 25) for c in color),
        -1,
    )
    light_color = (60, 60, 255) if night else (40, 40, 245)
    lw, lh = max(4, int(12 * scale)), max(3, int(8 * scale))
    cv2.rectangle(img, (x + 4, y + 6), (x + 4 + lw, y + 6 + lh), light_color, -1)
    cv2.rectangle(img, (x + w - 4 - lw, y + 6), (x + w - 4, y + 6 + lh), light_color, -1)


def _draw_pedestrian(img: np.ndarray, x: int, y: int, scale: float, shirt_color: Tuple[int, int, int]) -> None:
    h = int(70 * scale)
    r = max(4, int(8 * scale))
    cv2.circle(img, (x, y - h), r, (190, 170, 155), -1)
    cv2.line(img, (x, y - h + r), (x, y - int(h * 0.4)), shirt_color, max(3, int(7 * scale)))


def generate_synthetic_fallback(frames_dir: Path, count: int, rng: random.Random) -> List[Tuple[str, dict]]:
    """Generate synthetic road-scene frames only when offline / requested."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    metas: List[Tuple[str, dict]] = []
    width, height = 640, 360
    horizon = int(height * 0.46)

    for idx in range(1, count + 1):
        scenario = SCENARIO_PROFILES[(idx - 1) % len(SCENARIO_PROFILES)]
        is_night = scenario == "night_pedestrian_crossing"
        img = np.zeros((height, width, 3), dtype=np.uint8)
        img[:horizon, :] = (28, 22, 18) if is_night else (180, 150, 115)
        img[horizon:, :] = (42, 42, 46) if is_night else (88, 88, 92)
        _draw_car(img, rng.randint(140, 380), horizon + 40, 0.85, (100, 120, 150), night=is_night)
        if "pedestrian" in scenario:
            _draw_pedestrian(img, rng.randint(250, 390), horizon + 120, 1.0, (220, 220, 240))
        frame_id = f"frame_{idx:04d}_{scenario}"
        cv2.imwrite(str(frames_dir / f"{frame_id}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        metas.append((frame_id, {"source": "synthetic", "is_stopped": False, "has_hazard": "pedestrian" in scenario}))
    return metas


def generate_telemetry_row(
    frame_id: str, meta: dict, rng: random.Random, inject_mismatch: bool
) -> Tuple[List[Any], Optional[str]]:
    """Generate kinematic telemetry and optional deliberate QA mismatch."""
    is_stopped = meta.get("is_stopped", False)
    has_hazard = meta.get("has_hazard", False)

    if inject_mismatch:
        mode = rng.choice(
            ["stopped_high_speed", "moving_zero_speed", "hazard_no_brake", "close_ped_no_brake"]
        )
        if mode == "stopped_high_speed":
            return [frame_id, round(rng.uniform(22.0, 58.0), 2), round(rng.uniform(0.0, 0.4), 2), round(rng.uniform(-4.0, 4.0), 2), round(rng.uniform(-2.0, 2.0), 2), round(rng.uniform(18.0, 45.0), 2)], mode
        if mode == "moving_zero_speed":
            return [frame_id, 0.0, 0.0, round(rng.uniform(-3.0, 3.0), 2), 0.0, round(rng.uniform(20.0, 50.0), 2)], mode
        if mode == "close_ped_no_brake":
            return [frame_id, round(rng.uniform(30.0, 55.0), 2), round(rng.uniform(0.0, 0.5), 2), round(rng.uniform(-5.0, 5.0), 2), round(rng.uniform(-2.0, 2.0), 2), round(rng.uniform(3.5, 9.5), 2)], mode
        return [frame_id, round(rng.uniform(35.0, 75.0), 2), round(rng.uniform(0.0, 0.4), 2), round(rng.uniform(-4.0, 4.0), 2), round(rng.uniform(-2.0, 2.0), 2), round(rng.uniform(15.0, 40.0), 2)], mode

    if is_stopped:
        return [frame_id, round(rng.uniform(0.0, 0.3), 2), round(rng.uniform(0.0, 0.2), 2), round(rng.uniform(-2.0, 2.0), 2), 0.0, round(rng.uniform(15.0, 45.0), 2)], None
    if has_hazard:
        return [frame_id, round(rng.uniform(15.0, 40.0), 2), round(rng.uniform(1.8, 5.2), 2), round(rng.uniform(-12.0, 12.0), 2), round(rng.uniform(-6.0, 6.0), 2), round(rng.uniform(12.0, 25.0), 2)], None

    steering = round(rng.uniform(-12.0, 12.0), 2)
    yaw = round(steering * 0.45 + rng.uniform(-1.5, 1.5), 2)
    return [frame_id, round(rng.uniform(20.0, 72.0), 2), round(rng.uniform(0.0, 0.9), 2), steering, yaw, round(rng.uniform(18.0, 60.0), 2)], None


def prepare_dataset(
    frames_dir: Path,
    telemetry_csv: Path,
    ground_truth_json: Path,
    source: str = "bdd100k",
    count: int = 320,
    seed: int = 42,
    force: bool = False,
) -> Tuple[int, int]:
    """Prepare real BDD100K (or existing/synthetic) frames and kinematic telemetry."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    telemetry_csv.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    existing_images = sorted(
        p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    frame_metas: List[Tuple[str, dict]] = []
    if existing_images and not force:
        for img_path in existing_images:
            frame_metas.append((img_path.stem, {"source": "existing", "is_stopped": False, "has_hazard": False}))
    else:
        for old in existing_images:
            old.unlink(missing_ok=True)

        if source == "bdd100k":
            try:
                frame_metas = download_bdd100k_frames(frames_dir, count=count)
            except Exception as exc:
                print(f"BDD100K download failed ({exc}); falling back to synthetic frames.")
                frame_metas = generate_synthetic_fallback(frames_dir, count=min(count, 100), rng=rng)
        else:
            frame_metas = generate_synthetic_fallback(frames_dir, count=count, rng=rng)

    mismatches: Dict[str, str] = {}
    with telemetry_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_id", "speed_kmh", "decel_ms2", "steering_deg", "yaw_rate_dps", "ped_min_dist_m"])
        for frame_id, meta in frame_metas:
            inject = rng.random() < 0.15
            row, mismatch_type = generate_telemetry_row(frame_id, meta, rng, inject)
            writer.writerow(row)
            if mismatch_type:
                mismatches[frame_id] = mismatch_type

    ground_truth_json.write_text(
        json.dumps(
            {
                "total_frames": len(frame_metas),
                "mismatch_count": len(mismatches),
                "mismatches": mismatches,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return len(frame_metas), len(mismatches)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare real BDD100K frames and telemetry for FSD Data Engine.")
    parser.add_argument("--source", choices=["bdd100k", "synthetic"], default="bdd100k")
    parser.add_argument("--count", type=int, default=320)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Replace existing frames in data/frames/.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent.parent
    frames_dir = root / "data" / "frames"
    telemetry_csv = root / "data" / "telemetry.csv"
    gt_json = root / "data" / "telemetry_ground_truth.json"

    total, mismatches = prepare_dataset(
        frames_dir=frames_dir,
        telemetry_csv=telemetry_csv,
        ground_truth_json=gt_json,
        source=args.source,
        count=args.count,
        seed=args.seed,
        force=args.force,
    )
    print(f"Prepared {total} frames in {frames_dir}")
    print(f"Generated {telemetry_csv} with {mismatches} deliberate mismatches (saved to {gt_json}).")


if __name__ == "__main__":
    main()
