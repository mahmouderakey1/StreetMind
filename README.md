# StreetMind V3

StreetMind is a defense-ready graduation project that combines hybrid computer-vision road inspection with a domain-adapted hybrid retrieval-augmented generation (RAG) assistant. A FastAPI backend exposes the vision and retrieval engines, and a multi-page Streamlit frontend presents the live inspector, model and dataset explainer, benchmark dashboards and a curated final-look gallery.

The stack runs on a CPU laptop and automatically uses a CUDA GPU when available. Heavy models are lazy-loaded. Real YOLO, MobileSAM, YOLO-World and fine-tuned retriever artifacts are wired in by default; the local `.env` enables strict real-artifact mode, and simulation is available only as an explicit opt-in when weights are missing.

## Features

- Dual closed-set detectors: YOLO11s asphalt defect model (RDD 2022) and YOLO11s street hazard model (5 merged classes).
- SegFormer-B2 road masking that filters background false positives and gates road-bound hazards.
- Three-tier semantic arbitration that resolves cross-model collisions and links compound hazards.
- MobileSAM pixel refinement that reduces bounding-box damage-area overestimation by 30.2 percent.
- YOLO-World v2 open-vocabulary layer for rare road obstacles.
- Hybrid RAG: fine-tuned multilingual dense retrieval fused with bilingual BM25 using weighted reciprocal rank fusion (dense 0.60, BM25 0.40, k 60).
- Gemini grounded report generation with dynamic latest flash discovery, zero thinking budget, 503 failover, and a deterministic bilingual template fallback.
- Full V3 Mode and Fast Mode, device auto-detection, and a strict real-artifact default in the local `.env`.
- Conv X-Ray and preprocessing visualisation for the asphalt detector.
- Video inspection with sampled frame timeline, contact sheet, annotated MP4 attempt and worst-frame report.
- Interactive Plotly benchmark dashboards, exported PNG charts and a filterable 4x4 gallery contact sheet.

## Project Structure

```
StreetmindProject/
├── backend/
│   ├── __init__.py
│   ├── config.py          # env, paths, device detection, weight discovery
│   ├── benchmarks.py      # verified metrics, model catalog, class encyclopedia
│   ├── report_loader.py   # loads the real CV/NLP master reports and chart registry
│   ├── vision_engine.py   # V3 vision engine, X-Ray, video, strict real inference
│   ├── rag_engine.py      # BM25, fine-tuned dense, RRF, Gemini, grounding, templates
│   ├── schemas.py         # Pydantic request/response models
│   └── main.py            # FastAPI app, /api and /api/v1 routes
├── frontend/
│   ├── app.py             # Home / entry
│   ├── api_client.py      # backend HTTP wrapper
│   ├── ui.py              # dark engineering theme and shared components
│   └── pages/
│       ├── 1_Live_Inspector.py
│       ├── 2_Models_And_Datasets.py
│       ├── 3_Accuracy_And_Benchmarks.py
│       └── 4_Final_Look_Gallery.py
├── models/                # local real weights (gitignored)
│   ├── road_damage_best.pt
│   ├── street_hazards_best.pt
│   ├── mobile_sam.pt
│   ├── yolov8s-worldv2.pt
│   └── streetmind_retriever_ft/
├── data/
│   ├── kb_chunks.json                 # 50 knowledge-base chunks
│   ├── retriever_train_val.jsonl      # 300 train + 50 validation records
│   └── retriever_golden_test.jsonl    # 50 golden queries
├── assets/
│   ├── charts/            # exported benchmark charts
│   ├── reports/           # real CV/NLP master reports
│   └── gallery/           # real gallery images and contact sheet
├── requirements.txt
├── .env
├── .env.example
├── run_backend.bat
├── run_frontend.bat
├── warmup_models.py
└── warmup_models.bat
```

## Setup

1. Use an existing environment or create one. This workspace was verified with the existing Conda base interpreter:

   ```bat
   C:\Users\mnour\anaconda3\python.exe --version
   ```

   Verified environment: `C:\Users\mnour\anaconda3\python.exe` (Conda base, Python 3.13.5). It already contains
   `torch`, `ultralytics`, `transformers`, `sentence-transformers`, `fastapi`, `streamlit`, `opencv-python`,
   `google-genai` and the rest of the runtime stack. `run_backend.bat` and `run_frontend.bat` auto-detect this
   interpreter. They also prefer `.venv\Scripts\python.exe` when present. Override with `STREETMIND_PYTHON`:

   ```bat
   set STREETMIND_PYTHON=C:\path\to\python.exe
   ```

   If you need a version-pinned environment, create a Python 3.11/3.12 Conda env and install `requirements.txt`.
   `faiss-cpu` is optional; dense retrieval falls back to a NumPy index when FAISS is unavailable.

2. Install dependencies when using a new environment. For a CPU-only machine:

   ```bat
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

   For CUDA, install the matching torch wheel first, then the rest:

   ```bat
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   pip install -r requirements.txt
   ```

3. Configure `.env` (the local `.env` is already set to strict real-artifact mode):

   ```bat
   copy .env.example .env
   ```

   `STREETMIND_ALLOW_SIMULATION=0` prevents synthetic output when artifacts are missing. Set
   `GEMINI_API_KEY` to enable grounded LLM generation. Without a key, the deterministic bilingual
   engineering-template fallback is used automatically.

4. Real weights are already in `models/`. Optional `STREETMIND_MODEL_DIR` overrides the location:

   - `road_damage_best.pt` (required for real inference)
   - `street_hazards_best.pt` (required for real inference)
   - `mobile_sam.pt` (optional, Full V3)
   - `yolov8s-worldv2.pt` (optional, Full V3)
   - `streetmind_retriever_ft/` (fine-tuned multilingual bi-encoder)

   SegFormer-B2 lives in `models/segformer-b2-finetuned-cityscapes-1024-1024/` after warmup.

5. Warm up and cache every model once (avoids downloads during live HTTP requests):

   ```bat
   warmup_models.bat
   ```

   This pre-loads the closed-set YOLO detectors, SegFormer-B2, MobileSAM, YOLO-World (including its
   cached prompt embeddings) and the fine-tuned retriever, printing timing for each step. Add
   `--device cpu` to force CPU. After warmup, Full V3 requests reuse local files only.

6. Run the stack:

   ```bat
   run_backend.bat
   run_frontend.bat
   ```

   Default endpoints: API `http://127.0.0.1:8000` (docs at `/docs`), UI `http://127.0.0.1:8501`.
   The first grounded report loads the fine-tuned retriever and can take roughly 60–90 seconds on CPU;
   subsequent reports reuse the loaded model. On CPU, Full V3 image inspection is ~10–35s after the
   one-time model load (Fast Mode ~2–5s); the frontend uses a 420s request timeout.

## Modes

| Mode | Modules | Use case |
| --- | --- | --- |
| Full V3 | Closed-set detectors, SegFormer, arbitration, MobileSAM, YOLO-World | Best fidelity; CUDA or a modern CPU |
| Fast | Closed-set detectors and arbitration; optional modules forced off | Low-latency review |
| Simulation | Synthetic, clearly labelled findings only when weights are missing and explicitly enabled | Interface demonstration only |

The local `.env` sets `STREETMIND_ALLOW_SIMULATION=0`: with real weights installed the engine always runs real inference, and a missing model fails fast instead of silently simulating.

## Configuration

Key `.env` variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | empty | Enables Gemini generation and dynamic latest flash discovery |
| `STREETMIND_API_URL` | `http://127.0.0.1:8000` | Frontend to backend URL |
| `STREETMIND_HOST` / `STREETMIND_PORT` | `127.0.0.1` / `8000` | Backend bind address |
| `STREETMIND_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, or `cuda:0` |
| `STREETMIND_ALLOW_SIMULATION` | `1` (local `.env`: `0`) | Allow labelled simulation only when weights are missing |
| `STREETMIND_MODEL_DIR` | `models` | Weight directory |
| `STREETMIND_RUNTIME_DIR` | `.runtime` | Uploads and generated media |
| `STREETMIND_PRELOAD` | `0` | Preload dense retriever at startup |
| `STREETMIND_MAX_UPLOAD_MB` | `80` | Upload size limit |
| `STREETMIND_MAX_VIDEO_FRAMES` | `60` | Default video frame cap |

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/api/health` | Service and readiness summary |
| GET | `/api/status` | Paths, device, vision and RAG state |
| GET | `/api/models` | Model catalog, class encyclopedia, arbitration rules, runtime |
| GET | `/api/datasets` | RDD 2022, Street Hazards and knowledge-base composition |
| GET | `/api/benchmarks` | Full CV and NLP benchmark payloads |
| GET | `/api/benchmarks/cv` | Verified CV benchmarks |
| GET | `/api/benchmarks/nlp` | Verified NLP benchmarks |
| GET | `/api/charts` | Chart metadata and PNG URLs |
| GET | `/api/charts/{name}.png` | Rendered benchmark chart |
| GET | `/api/gallery` | Filterable gallery metadata |
| GET | `/api/gallery/contact-sheet` | 4x4 contact sheet |
| POST | `/api/inspect` | Image inspection with overlays |
| POST | `/api/inspect/xray` | Conv and preprocessing X-Ray |
| POST | `/api/inspect/video` | Sampled video inspection |
| POST | `/api/report` | Grounded work-order report |
| POST | `/api/chat` | Bilingual grounded chat |
| POST | `/api/retrieve` | Hybrid retrieval only |
| GET | `/api/knowledge/classes` | Class reference and arbitration rules |

Every route above also has an `/api/v1/...` alias, including `/api/v1/health`, `/api/v1/inspect/image`,
`/api/v1/gallery`, `/api/v1/charts`, `/api/v1/report` and `/api/v1/retrieve`. Generated media is served from
`/media`, static assets from `/assets`.

## Frontend Pages

- **Home** (`app.py`): live system state, verified headline results, architecture and run instructions.
- **Live Inspector**: image inspection with overlays and arbitration diagnostics, video inspection with timeline, Conv X-Ray, grounded work-order generation and bilingual chat.
- **Models and Datasets**: model catalog, dataset splits, class encyclopedia, arbitration policy and knowledge-base statistics.
- **Accuracy and Benchmarks**: interactive CV, ablation, NLP, language-slice and groundedness dashboards plus exported charts.
- **Final Look Gallery**: filterable tiles, 4x4 contact sheet and per-tile detail.

## Verified Benchmarks

Computer vision (held-out test):

| Model | Split | mAP@50 | mAP@50-95 | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Asphalt (RDD 2022) | TEST | 0.6590 | 0.3700 | 0.6804 | 0.6190 | 0.6482 |
| Street Hazards | TEST | 0.6558 | 0.4378 | 0.7256 | 0.6052 | 0.6599 |

V3 ablation:

| Configuration | Mean latency | Remaining overlaps |
| --- | --- | --- |
| A: RDD only | 34.4 ms | 0 |
| B: Naive merge | 46.1 ms | 8 |
| C: + SegFormer + arbitration | 117.2 ms | 2 |
| D: Full V3 (+ SAM + OV) | 170.6 ms | 2 |

SAM refinement reduced mean damaged-area estimate from 34.06 percent to 23.78 percent across 42 asphalt images (30.2 percent reduction).

Retrieval golden test (50 queries, 22 Arabic / 28 English):

| System | Primary@1 | Hit@3 | NDCG@5 |
| --- | --- | --- | --- |
| A: BM25 only | 0.40 | 0.80 | 0.4941 |
| B: Base dense | 0.44 | 0.78 | 0.5473 |
| C: Base hybrid | 0.48 | 0.86 | 0.5890 |
| D: Fine-tuned dense | 0.46 | 0.90 | 0.6457 |
| E: Fine-tuned hybrid | 0.58 | 0.94 | 0.7044 |

Groundedness: 6 reports, mean 100.0 percent, 0 hallucinated citations, mean generation 2.19 s.

Datasets: RDD 2022 splits 26,869 / 5,758 / 5,758 with 46,296 annotations; Street Hazards splits 6,031 / 1,129 / 535 across 5 classes.

## Notes and Troubleshooting

- Verified locally on the existing Conda base (Python 3.13.5). For a fully version-pinned setup, use Python 3.11/3.12. FAISS is optional; the retriever uses a NumPy index when FAISS is absent.
- `/api/health` reports the real artifact paths and `retriever_mode: "Fine-Tuned"`. `models_loaded: false` simply means the lazy models have not been loaded in this process yet; call `/api/health?warm=1` to force-load them.
- If the frontend cannot reach the backend, confirm `STREETMIND_API_URL` and that `run_backend.bat` is running.
- The first real inspection loads both YOLO detectors (about 10–15 seconds on CPU).
- The first grounded report loads the fine-tuned retriever (about 60–90 seconds on CPU). Use `STREETMIND_PRELOAD=1` to move that cost to backend startup.
- The first Full V3 request loads SegFormer, SAM and YOLO-World; run `warmup_models.bat` first to cache
  SegFormer and the YOLO-World prompt embeddings so live requests never download. On CPU, run SegFormer at
  512×512, downscale inputs to 960px wide, and cap MobileSAM to the top 10 prompts; the backend prints
  per-stage timings (`[V3][cpu] ...`) for every inspection.
- Uploaded files and generated media stay under `.runtime/` and are gitignored. Never commit `.env`, weights or runtime uploads.
- All benchmark numbers are read from verified notebook text outputs and are exposed by `/api/benchmarks`; the dashboards do not invent results.

## Academic Use

StreetMind is an academic graduation project. Simulation output and open-vocabulary detections must not be used for real engineering decisions. Always validate findings against current standards and a qualified engineer before dispatching repairs.
