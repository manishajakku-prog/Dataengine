# FSD Data Engine

An agentic data curation, auto-labeling QA, and synthetic robustness testing system for autonomous driving fleets. Built to run end-to-end on a laptop.

## Architecture

```mermaid
flowchart LR
    Raw["Raw Fleet Frames + telemetry.csv"] --> Ingest["Ingest (CLIP ViT-B-32 + OpenCV Metadata)"]
    Ingest --> Chroma[("ChromaDB (Cosine)")]
    Ingest --> SQLite[("SQLite (Frames, Labels, QA, Datasets)")]

    Chroma --> Search["Semantic Search"]
    Chroma --> Agent["Gemini 2.5 Flash Mining Agent"]
    Agent -->|"search / mine → dedupe → export"| Datasets[("Versioned JSON Datasets")]

    SQLite --> AutoLabel["VLM Auto-Labeler + Telemetry QA"]
    AutoLabel -->|"Flags mismatches"| Review["Human QA Review Queue"]
    Review -->|"Approve / Correct"| SQLite

    Datasets --> Synth["Synthetic Lab (Rain, Fog, Glare, Night, Motion Blur)"]
    Synth -->|"YOLOv8n Retention < 0.7"| Weak["Weak Spot Feedback"]
    Weak -->|"Mine more like this"| Agent
```

## Project Structure

```text
data_engine/
  backend/
    app/
      main.py            # FastAPI app, CORS, static mounts
      config.py          # Settings & paths
      db.py              # SQLAlchemy models (Frame, Label, ReviewItem, Dataset, RobustnessResult)
      ingest.py          # CLIP embeddings + brightness/blur/time_of_day
      search.py          # Text-to-frame search + cosine near-duplicate removal
      tools.py           # Agent tools: search_frames, mine_edge_cases, remove_duplicates, export_dataset
      agent.py           # Gemini 2.5 Flash tool-calling loop with backoff
      autolabel.py       # VLM JSON labeling + telemetry QA cross-checks
      synthetic.py       # Albumentations/OpenCV variants + YOLOv8n retention test
      video_analysis.py  # Offline video detection, tracking, path and risk prototype
      routers/           # frames, agent, labels, review, synthetic, datasets, metrics
    scripts/
      prepare_data.py    # Zero-download fallback generator + telemetry.csv (~15% mismatches)
    eval/
      retrieval_eval.py  # Precision@10 evaluation script
      ground_truth.json  # 20 test queries
    requirements.txt
  frontend/              # React + Vite + Tailwind + Recharts dashboard
  data/
    video_analysis/      # Local uploaded videos and saved JSON analyses
    frames/              # Place BDD100K / nuScenes-mini images here
    telemetry.csv        # frame_id,speed_kmh,decel_ms2
  .env.example
  README.md
```

## Where to Put Real Data

1. **Real Datasets (BDD100K / nuScenes-mini)**: Copy `.jpg` or `.png` camera frames into `data_engine/data/frames/`.
2. **Telemetry**: Place a `telemetry.csv` in `data_engine/data/telemetry.csv` with columns `frame_id,speed_kmh,decel_ms2` (where `frame_id` matches each image filename without extension).
3. **Zero-Download Fallback**: If `data/frames/` is empty, run `python scripts/prepare_data.py` to generate realistic synthetic road-scene frames (including near-duplicates) and a matching `telemetry.csv` with ~15% deliberate QA mismatches.

## Setup & Run

### 1. Environment Variables
```bash
cd data_engine
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your-google-ai-studio-key>
```

### 2. Backend (Python 3.11+)
```bash
cd data_engine/backend
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Generate sample frames & telemetry (skip if you placed real images in data/frames/)
python scripts/prepare_data.py --count 80

# Start FastAPI server
uvicorn app.main:app --reload
```

### 3. Frontend (React + Vite)
```bash
cd data_engine/frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/ingest` | Embed all frames in `data/frames/`, compute metadata, store in ChromaDB + SQLite |
| `GET` | `/ingest/status` | Poll ingestion progress |
| `GET` | `/search?q=&n=&time_of_day=` | CLIP text-to-frame semantic search with similarity scores |
| `POST` | `/agent/run` | Run Gemini mining agent (`{task}`) and return summary + tool trace |
| `POST` | `/autolabel/run` | VLM auto-labeling + telemetry QA cross-checks |
| `GET` | `/review` | List flagged frames awaiting human review |
| `POST` | `/review/{id}/resolve` | Approve or manually correct a flagged label |
| `POST` | `/synthetic/run` | Run 5 weather/sensor variations + YOLOv8n retention test (`{dataset_name}`) |
| `GET` | `/synthetic/latest` | Fetch latest synthetic robustness results |
| `GET` | `/datasets` | List curated versioned datasets |
| `POST` | `/datasets` | Create & export a dataset from selected frames |
| `GET` | `/datasets/{name}/download` | Download curated dataset JSON |
| `GET` | `/metrics` | System KPIs and chart data |
| `POST` | `/video-analysis` | Upload a local video and run offline YOLO tracking and image-plane risk estimates |
| `GET` | `/video-analysis` | List locally saved video analyses |
| `GET` | `/video-analysis/{analysis_id}` | Read a saved analysis |
| `GET` | `/video-analysis/{analysis_id}/export` | Download analysis JSON |

## Experimental Offline Video Analysis

Open **Offline Video Analysis** in the frontend and upload an `.mp4`, `.mov`, `.avi`, or `.mkv`
recording. The backend processes decoded frames locally with the configured `YOLO_MODEL`
checkpoint, assigns image-space object tracks, estimates pixel motion from timestamps, and saves
the source video and JSON output under `data/video_analysis/`. The page overlays detections,
observed track trails, candidate image-space road corridors, projected object paths up to two
seconds ahead, a 0–100 image-space risk heuristic, and warning times. The heuristic is not a
probability or calibrated safety score; when geometry or motion evidence is insufficient, it is
reported as unavailable rather than replaced with a guessed value. Exports are available as JSON;
no video is sent to an external service.

Uploads are limited by default to 150 MB and 120 seconds. Set `VIDEO_MAX_UPLOAD_MB` and
`VIDEO_MAX_DURATION_SECONDS` to adjust these server-side limits. The detector checkpoint can be
selected with `YOLO_MODEL` (for example, `YOLO_MODEL=backend/yolov8n.pt` when running from the
project root, or an absolute local path).

This is an offline demonstration only: it does not connect to or control a vehicle, and it is not
safety-certified. A displayed warning is an experimental risk estimate, not a claim that a crash
will occur. Paths and predicted movements are in 2D image pixels, not calibrated road coordinates.
The prototype does not infer object distance, depth, ego speed, or time-to-collision. If lane or
road boundaries cannot be supported by both sides of the image, the candidate path is unavailable;
if timestamps, track history, or path geometry are insufficient, risk is reported as unknown. The
included telemetry file remains simulated and is not used as video-analysis sensor input. YOLO
fine-tunes trained with model-generated pseudo-labels are experimental; select a checkpoint you
intend to review rather than treating its output as ground truth.

## 5-Minute Demo Script (Mine → Label → Stress-Test → Feed Back)

1. **Ingest**: On **Dashboard**, click **Ingest Fleet Frames**. Verify frame count and time-of-day distribution appear.
2. **Mine**: Open **Agent Console**, click the chip *"Build a training set of night-time pedestrian and glare edge cases"*, and click **Run Mining Agent**. Inspect the tool trace (`mine_edge_cases` → `remove_duplicates` → `export_dataset`).
3. **Label & QA**: Open **Auto-Label & Review**, click **Run Auto-Label & QA**. Review flagged frames where VLM `ego_state`/`hazard` conflicts with `speed_kmh`/`decel_ms2`, then approve or correct a label.
4. **Stress-Test**: Open **Synthetic Lab**, select the dataset exported in step 2, and click **Run Stress Test**. Inspect the retention bar chart and side-by-side variants (`rain`, `fog`, `glare`, `night`, `motion_blur`).
5. **Feed Back**: Click **Mine more like `<weak_spot>`** on any variation with `< 70%` retention to send a targeted mining prompt back to the **Agent Console**, closing the data engine loop.

## Evaluation

- **Retrieval Precision@10**: Run `python eval/retrieval_eval.py --k 10` from `data_engine/backend/` after ingesting frames. It evaluates 20 test queries defined in `eval/ground_truth.json` and reports mean Precision@10.
- **Duplicate Reduction %**: Tracked per dataset via `duplicates_removed / (frame_count + duplicates_removed)` in `/datasets` and `/metrics`.
- **VLM Label Agreement**: Compare `GET /labels` against a hand-labeled subset (or human-resolved `ReviewItem` records where `status == "approved"` vs `"corrected"`).
- **QA Flag Rate**: Reported directly by `GET /metrics` as `total_review_items / total_labels`.
- **Robustness Retention**: Computed per variation as `variant_detections / original_detections` across target classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`).

## Limitations

- **Public / Synthetic Data Proxy**: Public datasets (BDD100K/nuScenes-mini) or generated road scenes stand in for proprietary multi-camera fleet logs and CAN-bus telemetry.
- **2D Image Augmentation vs. 3D Simulation**: Albumentations/OpenCV weather and blur filters approximate environmental degradation but do not model 3D lighting, LiDAR/radar physics, or dynamic actor trajectories like a full simulator (e.g., CARLA).

## If the live API fails

Run `scripts/demo_backup.ps1` to start both the backend (`http://127.0.0.1:8000`) and frontend (`http://localhost:5173`) and print all URLs. If the live Gemini API hits free-tier rate limits or network issues during a presentation, open these saved artifacts directly:

- `data/demo_agent_trace.json` — Saved Gemini mining agent trace (`nighttime_pedestrian_glare_v1`, 31 frames)
- `data/demo_autolabel_result.json` — Saved auto-labeling batch summary (10 processed, 3 flagged, 7 auto-approved)
- `backend/eval/results.md` — Full evaluation summary with 5-fold CV, baseline, and robustness tables
- `backend/eval/fog_check.png` — Fog augmentation brightness/contrast verification image
- `backend/eval/qa_pr_curve.png` — Precision-Recall trade-off curve for QA operating points
