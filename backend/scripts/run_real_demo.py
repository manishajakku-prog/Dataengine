"""Reset DB/Chroma for 300 real BDD100K frames and run live Agent, Auto-Label, and Synthetic Lab."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings

# Reset DB & ChromaDB cleanly before importing app/engine
settings = get_settings()
if settings.db_path.exists():
    settings.db_path.unlink()
if settings.chroma_dir.exists():
    shutil.rmtree(settings.chroma_dir, ignore_errors=True)
settings.ensure_dirs()

from fastapi.testclient import TestClient
from app.main import app


def main() -> None:
    with TestClient(app) as client:
        # 1. Ingest 300 real BDD100K frames
        r_ing = client.post("/ingest")
        assert r_ing.status_code == 200, r_ing.text
        print("INGEST:", r_ing.json())

        # Check time-of-day distribution on real BDD100K frames
        r_m = client.get("/metrics")
        print("REAL BDD100K TIME OF DAY:", r_m.json()["time_of_day_split"])

        # 2. Live Gemini Mining Agent
        r_agent = client.post(
            "/agent/run",
            json={"task": "Build a training set of night-time pedestrian and glare edge cases"},
        )
        print("LIVE AGENT STATUS:", r_agent.status_code)
        agent_data = r_agent.json()
        (settings.data_dir / "demo_agent_trace.json").write_text(
            json.dumps(agent_data, indent=2), encoding="utf-8"
        )
        print("AGENT DATASET:", agent_data.get("dataset_name"))
        print("AGENT STEPS:", [s["tool"] for s in agent_data.get("steps", [])])

        # 3. Live Gemini VLM Auto-Label + Kinematic QA (limit=10)
        r_auto = client.post("/autolabel/run", json={"limit": 10})
        print("LIVE AUTOLABEL STATUS:", r_auto.status_code)
        auto_data = r_auto.json()
        (settings.data_dir / "demo_autolabel_result.json").write_text(
            json.dumps(auto_data, indent=2), encoding="utf-8"
        )
        print("AUTOLABEL RESULT:", auto_data)

        # 4. Synthetic Robustness Test on real BDD100K dataset
        ds_name = agent_data.get("dataset_name")
        if ds_name:
            r_syn = client.post(
                "/synthetic/run",
                json={"dataset_name": ds_name, "max_frames": 8},
            )
            print("SYNTHETIC STATUS:", r_syn.status_code)
            if r_syn.status_code == 200:
                print(
                    "REAL BDD100K SYNTHETIC RETENTION:",
                    [
                        (x["variation"], x["orig_detections"], x["variant_detections"], x["retention"], x["is_weak_spot"])
                        for x in r_syn.json()["summary"]
                    ],
                )


if __name__ == "__main__":
    main()
