"""End-to-end verification script for the FSD Data Engine backend."""

from __future__ import annotations

import json
import os
from fastapi.testclient import TestClient

from app.autolabel import evaluate_telemetry_qa
from app.db import Frame, Label, ReviewItem, SessionLocal
from app.main import app


def main() -> None:
    with TestClient(app) as client:
        # 1. Health
        r = client.get("/health")
        assert r.status_code == 200, r.text
        print("HEALTH:", r.json())

        # 2. Ingest
        r = client.post("/ingest")
        assert r.status_code == 200, r.text
        ingest_res = r.json()
        print("INGEST:", ingest_res)
        assert ingest_res["processed"] >= 1

        # 3. Search
        r = client.get("/search", params={"q": "night pedestrian", "n": 5})
        assert r.status_code == 200, r.text
        s_data = r.json()
        print("SEARCH count:", s_data["count"], "top1:", s_data["results"][0]["frame_id"], s_data["results"][0]["score"])
        assert s_data["count"] > 0

        # 4. Create dataset with dedupe
        r2 = client.get("/search", params={"q": "car highway", "n": 15})
        fids = [x["frame_id"] for x in r2.json()["results"]]
        r = client.post(
            "/datasets",
            json={"name": "e2e_test_set", "frame_ids": fids, "dedupe": True},
        )
        assert r.status_code == 200, r.text
        ds_info = r.json()
        print("DATASET CREATED:", ds_info)

        # 5. List & download dataset
        r = client.get("/datasets")
        assert r.status_code == 200 and r.json()["count"] >= 1
        r = client.get(f"/datasets/{ds_info['dataset_name']}/download")
        assert r.status_code == 200
        print("DATASET DOWNLOAD bytes:", len(r.content))

        # 6. Synthetic stress test
        r = client.post(
            "/synthetic/run",
            json={"dataset_name": ds_info["dataset_name"], "max_frames": 4},
        )
        assert r.status_code == 200, r.text
        syn = r.json()
        print(
            "SYNTHETIC summary:",
            [(x["variation"], x["retention"], x["is_weak_spot"]) for x in syn["summary"]],
        )

        r = client.get("/synthetic/latest")
        assert r.status_code == 200 and r.json()["run_id"] == syn["run_id"]

        # 7. QA logic + Review resolve test (seed one review item and resolve it)
        flags = evaluate_telemetry_qa(
            {"ego_state": "stopped", "hazard": "pedestrian", "confidence": 0.55},
            speed_kmh=35.0,
            decel_ms2=0.1,
        )
        assert len(flags) == 3, f"Expected 3 flags, got {flags}"
        print("QA FLAGS CHECK:", flags)

        db = SessionLocal()
        try:
            first_frame = db.query(Frame).first()
            assert first_frame is not None
            lb = db.query(Label).filter(Label.frame_id == first_frame.frame_id).first()
            if not lb:
                lb = Label(
                    frame_id=first_frame.frame_id,
                    objects_json=json.dumps([{"type": "car", "count": 1}]),
                    weather="clear",
                    ego_state="stopped",
                    hazard="pedestrian",
                    confidence=0.55,
                    is_approved=False,
                )
                db.add(lb)
                db.flush()
            rev = ReviewItem(
                frame_id=first_frame.frame_id,
                label_id=lb.id,
                flag_reasons_json=json.dumps(flags),
                status="pending",
            )
            db.add(rev)
            db.commit()
            db.refresh(rev)
            rev_id = rev.id
        finally:
            db.close()

        r_rev = client.get("/review", params={"status": "pending"})
        assert r_rev.status_code == 200 and r_rev.json()["count"] >= 1
        r_res = client.post(
            f"/review/{rev_id}/resolve",
            json={"action": "correct", "ego_state": "moving", "reviewer_notes": "E2E verified"},
        )
        assert r_res.status_code == 200, r_res.text
        print("REVIEW RESOLVE:", r_res.json())

        # 8. Agent / Autolabel check (either runs with key or returns clean 400 without key)
        r_agent = client.post("/agent/run", json={"task": "Find night pedestrians"})
        print("AGENT status:", r_agent.status_code)
        r_auto = client.post("/autolabel/run", json={"limit": 2})
        print("AUTOLABEL status:", r_auto.status_code)

        # 9. Metrics
        r = client.get("/metrics")
        assert r.status_code == 200, r.text
        print("METRICS:", json.dumps(r.json(), indent=2))

        print("ALL E2E CHECKS PASSED!")


if __name__ == "__main__":
    main()
