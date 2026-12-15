<div align="center">

# 🛣️ StreetMind V3

### AI-Powered Road Inspection System — Hybrid Computer Vision & Bilingual (Arabic / English) Hybrid RAG

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-YOLO11s%20%7C%20SAM%20%7C%20SegFormer-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gemini](https://img.shields.io/badge/Gemini_Flash-Grounded_RAG-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![Release](https://img.shields.io/badge/Demo_Recording-Release_v1.0-1f6feb?style=for-the-badge&logo=github)](https://github.com/mahmouderakey1/StreetMind/releases/tag/v1.0)

**[System Architecture](#system-architecture)** •
**[UI Showcase](#live-application-showcase)** •
**[Conv X-Ray](#conv-x-ray--interpretability)** •
**[Benchmarks](#verified-benchmarks)** •
**[Gallery](#4x4-final-look-gallery)** •
**[Notebooks](#research--training-notebooks)** •
**[Quick Start](#quick-start)** •
**[Defense PDF](StreetMind_Defense_Presentation.pdf)**

<br/>

<img src="deliverables/captures/ui_01_home.png" alt="StreetMind V3 Home Dashboard" width="96%" />

</div>

---

## Overview

**StreetMind V3** is an end-to-end, defense-ready graduation project that unifies **multi-model computer-vision road inspection** with a **domain-adapted Arabic/English Hybrid RAG assistant**.

Given a road image or inspection video, StreetMind detects asphalt defects and street hazards, filters background false positives using road segmentation, resolves cross-model collisions through three-tier semantic arbitration, refines damaged area at pixel level with MobileSAM, detects open-vocabulary obstacles with YOLO-World v2, and generates **100% grounded bilingual engineering work orders** with interactive Q&A.

### Headline Verified Results

| Metric | Value | Scope |
| :--- | :---: | :--- |
| **Asphalt Defect Detector (YOLO11s · RDD 2022)** | **0.6590 mAP@50** | Held-out TEST (5,758 images) |
| **Street Hazard Detector (YOLO11s · 5 Classes)** | **0.6558 mAP@50** | Held-out TEST (535 images) |
| **MobileSAM Pixel Area Refinement** | **-30.2% Overestimation** | 34.06% → 23.78% mean area (42 images) |
| **Hybrid RAG Retrieval (Fine-Tuned Dense + BM25)** | **0.7044 NDCG@5 · 94% Hit@3** | 50 golden queries (22 AR / 28 EN) |
| **Report Groundedness** | **100.0% · 0 Hallucinations** | 6 full reports · 2.19s mean latency |
| **Full V3 End-to-End Inference** | **170.6 ms / frame** | Dual YOLO + SegFormer + Arbitration + SAM + OV |

---

## System Architecture

### 1. End-to-End Platform Architecture

```mermaid
flowchart TB
    User(["Engineer / Inspector"])

    subgraph FE["Streamlit Multi-Page Frontend (:8501)"]
        P0["Home Dashboard (app.py)"]
        P1["1 · Live Inspector (Image, Video, X-Ray, Report, Chat)"]
        P2["2 · Models & Datasets Encyclopedia"]
        P3["3 · Accuracy & Interactive Benchmarks"]
        P4["4 · Final Look 4x4 Gallery"]
    end

    subgraph BE["FastAPI Backend (:8000 · /api & /api/v1)"]
        API["REST API & Media Server"]
        VE["V3 Hybrid Vision Engine"]
        RE["Bilingual Hybrid RAG Engine"]
        RL["Verified Report & Chart Loader"]
    end

    subgraph DATA["Knowledge & Artifacts"]
        KB["50 Bilingual Engineering KB Chunks (data/kb_chunks.json)"]
        WT["Local Model Weights (models/)"]
        RP["Verified CV & NLP Reports (assets/)"]
    end

    User --> FE
    FE <-->|"HTTP / JSON + Media"| API
    API --> VE
    API --> RE
    API --> RL
    VE --> WT
    RE --> KB
    RE --> WT
    RL --> RP
```

### 2. V3 Computer Vision & 3-Tier Semantic Arbitration Pipeline

```mermaid
flowchart LR
    IN["Road Image / Video Frame"] --> D1["YOLO11s Asphalt Model (RDD 2022 · D00/D10/D20/D40)"]
    IN --> D2["YOLO11s Hazard Model (5 Merged Classes)"]
    IN --> SEG["SegFormer-B2 Road Mask (Cityscapes 1024)"]
    IN --> OV["YOLO-World v2 Open-Vocab Layer"]

    D1 --> ARB["3-Tier Semantic Arbitration (Collision Resolution & Compound Linking)"]
    D2 --> ARB
    SEG -->|"Road-Surface Gating"| ARB
    OV --> ARB

    ARB --> SAM["MobileSAM Pixel Mask Refinement (-30.2% Area Overestimation)"]
    SAM --> OUT["Annotated HUD + Conv X-Ray + Structured JSON Payload"]
```

### 3. Bilingual Hybrid RAG & Grounded Work-Order Pipeline

```mermaid
flowchart LR
    Q["Vision Payload + Arabic/English Query"] --> DENSE["Fine-Tuned Multilingual Dense Retriever (Weight 0.60)"]
    Q --> BM25["Bilingual BM25 Lexical Index (Weight 0.40)"]

    DENSE --> RRF["Weighted Reciprocal Rank Fusion (k = 60)"]
    BM25 --> RRF

    RRF --> TOPK["Top-K Grounded Engineering KB Chunks"]
    TOPK --> LLM["Gemini Flash (Dynamic Latest · Zero Thinking · 503 Failover)"]
    LLM -->|"API Unavailable / No Key"| FB["Deterministic Bilingual Engineering Template Fallback"]
    LLM --> REP["100% Grounded Bilingual Work Order & Chat Response"]
    FB --> REP
```

---

## Live Application Showcase

| Live Inspector (V3 Overlays & HUD) | Grounded Bilingual Work Order |
| :---: | :---: |
| <img src="deliverables/captures/ui_02_inspector_final_look.png" alt="Live Inspector" width="100%" /> | <img src="deliverables/captures/ui_04_work_order_tab.png" alt="Work Order Report" width="100%" /> |

| Ask StreetMind (Bilingual RAG Chat) | Accuracy & Interactive Benchmarks |
| :---: | :---: |
| <img src="deliverables/captures/ui_05_ask_streetmind_chat.png" alt="Ask StreetMind Chat" width="100%" /> | <img src="deliverables/captures/ui_07_accuracy_benchmarks.png" alt="Accuracy and Benchmarks" width="100%" /> |

| Models & Datasets Explorer | Final Look Gallery Page |
| :---: | :---: |
| <img src="deliverables/captures/ui_06_models_and_datasets.png" alt="Models and Datasets" width="100%" /> | <img src="deliverables/captures/ui_08_final_look_gallery.png" alt="Final Look Gallery UI" width="100%" /> |

---

## Conv X-Ray & Interpretability

StreetMind includes an interactive **Conv X-Ray** inspector showing input preprocessing stages, convolutional feature maps, activation heatmaps, SegFormer road masks, MobileSAM masks, and cross-model arbitration diffs.

<div align="center">
  <img src="deliverables/captures/ui_03_conv_xray_tab.png" alt="Conv X-Ray Tab" width="96%" />
</div>

| Preprocessing Pipeline | Conv Feature Maps | Activation Heatmap | Arbitration Diff |
| :---: | :---: | :---: | :---: |
| <img src="deliverables/captures/xray_preprocessing_sheet.png" alt="Preprocessing Sheet" width="100%" /> | <img src="deliverables/captures/xray_conv_feature_maps.png" alt="Conv Feature Maps" width="100%" /> | <img src="deliverables/captures/xray_activation_heatmap.png" alt="Activation Heatmap" width="100%" /> | <img src="deliverables/captures/xray_arbitration_diff.png" alt="Arbitration Diff" width="100%" /> |

---

## 4x4 Final Look Gallery

Curated 16-case evaluation contact sheet covering Dual-Domain Fusion, RDD 2022 asphalt defects (`D00`, `D10`, `D20`, `D40`), Street Hazards (manholes, speed bumps, water puddles, obstacles, damaged infrastructure), and clean-road control tests:

<div align="center">
  <img src="assets/gallery/contact_sheet.png" alt="StreetMind 4x4 Final Look Gallery Contact Sheet" width="96%" />
</div>

---

## Verified Benchmarks

### Computer Vision — Held-Out Test Performance

| Model | Split | mAP@50 | mAP@50-95 | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Asphalt Defects (RDD 2022 · YOLO11s)** | TEST | **0.6590** | 0.3700 | 0.6804 | 0.6190 | 0.6482 |
| **Street Hazards (5 Classes · YOLO11s)** | TEST | **0.6558** | 0.4378 | 0.7256 | 0.6052 | 0.6599 |

### V3 Pipeline Ablation

| Configuration | Mean Latency | Remaining Overlaps |
| :--- | :---: | :---: |
| **A:** RDD only | 34.4 ms | 0 |
| **B:** Naive merge (RDD + Hazards) | 46.1 ms | 8 |
| **C:** + SegFormer + 3-Tier Arbitration | 117.2 ms | **2** |
| **D:** Full V3 (+ MobileSAM + YOLO-World v2) | 170.6 ms | **2** |

| Standalone CV Comparison | V3 Pipeline Ablation | MobileSAM Area Refinement |
| :---: | :---: | :---: |
| <img src="assets/charts/stage2_standalone_comparison.png" alt="Stage 2 Standalone Comparison" width="100%" /> | <img src="assets/charts/stage4_ablation_charts.png" alt="Stage 4 Ablation Charts" width="100%" /> | <img src="assets/charts/sam_area.png" alt="MobileSAM Area Reduction" width="100%" /> |

### Bilingual Hybrid RAG — Golden Test Set (50 Queries: 22 Arabic / 28 English)

| System | Primary@1 | Hit@3 | NDCG@5 |
| :--- | :---: | :---: | :---: |
| **A:** BM25 only | 0.40 | 0.80 | 0.4941 |
| **B:** Base dense | 0.44 | 0.78 | 0.5473 |
| **C:** Base hybrid | 0.48 | 0.86 | 0.5890 |
| **D:** Fine-tuned dense | 0.46 | 0.90 | 0.6457 |
| **E:** **Fine-tuned hybrid (RRF 0.60/0.40)** | **0.58** | **0.94** | **0.7044** |

| Retriever Fine-Tuning Curve | Retrieval Ablation Comparison |
| :---: | :---: |
| <img src="assets/charts/stage3_retriever_training_curve.png" alt="Retriever Training Curve" width="100%" /> | <img src="assets/charts/stage4_retrieval_ablation.png" alt="Retrieval Ablation" width="100%" /> |

- **Groundedness Evaluation:** 6 full inspection reports · **100.0% grounded** · **0 hallucinated citations** · **2.19 s** mean generation time.
- **Datasets:** RDD 2022 (`26,869 / 5,758 / 5,758` splits · `46,296` annotations) & Street Hazards (`6,031 / 1,129 / 535` splits · `5` classes).

---

## Research & Training Notebooks

All five end-to-end training, pipeline integration, ablation, and RAG notebooks live in [`NoteBooks/`](NoteBooks/):

| # | Notebook | Focus |
| :-: | :--- | :--- |
| 01 | [`streetmind-cv-01-data-exploration.ipynb`](NoteBooks/streetmind-cv-01-data-exploration.ipynb) | RDD 2022 EDA, dataset preparation & YOLO11s asphalt detector training |
| 02 | [`streetmind-cv-02-visual-pipeline.ipynb`](NoteBooks/streetmind-cv-02-visual-pipeline.ipynb) | SegFormer-B2 road masking, MobileSAM refinement & YOLO-World v2 fusion |
| 03 | [`streetmind-cv-03-street-hazard.ipynb`](NoteBooks/streetmind-cv-03-street-hazard.ipynb) | 5-class Street Hazards dataset curation & YOLO11s training |
| 04 | [`streetmind-cv-04-eval-and-final-test.ipynb`](NoteBooks/streetmind-cv-04-eval-and-final-test.ipynb) | Held-out test evaluation, V3 ablation study & 4x4 Final Look Gallery |
| 05 | [`streetmind-nlp-05-hybrid-rag-agent.ipynb`](NoteBooks/streetmind-nlp-05-hybrid-rag-agent.ipynb) | Multilingual bi-encoder fine-tuning, weighted RRF & grounded Gemini RAG |

### Presentation & Demo Recording

- **Defense Presentation:** [`StreetMind_Defense_Presentation.pdf`](StreetMind_Defense_Presentation.pdf)
- **Full Demo Recording Archive (123 MB):** Download from [**Release v1.0**](https://github.com/mahmouderakey1/StreetMind/releases/tag/v1.0)

---

## Project Structure

```text
StreetMind/
├── backend/                     # FastAPI server, V3 vision engine, Hybrid RAG engine, schemas
│   ├── main.py                  # /api and /api/v1 REST endpoints + static media
│   ├── vision_engine.py         # Dual YOLO11s, SegFormer, 3-tier arbitration, MobileSAM, X-Ray, Video
│   ├── rag_engine.py            # BM25, fine-tuned dense retriever, RRF, Gemini + bilingual fallback
│   ├── benchmarks.py            # Verified metrics, model catalog & class encyclopedia
│   ├── report_loader.py         # Real CV/NLP master report & chart registry loader
│   ├── config.py                # Environment variables, paths, CPU/CUDA auto-detection
│   └── schemas.py               # Pydantic request/response schemas
├── frontend/                    # Multi-page Streamlit application
│   ├── app.py                   # Home dashboard & system readiness
│   ├── api_client.py            # Typed backend HTTP wrapper
│   ├── ui.py                    # Dark engineering theme & shared UI components
│   └── pages/                   # Live Inspector, Models & Datasets, Benchmarks, Final Look Gallery
├── NoteBooks/                   # All 5 CV & NLP research/training notebooks
├── data/                        # Bilingual KB (50 chunks), retriever train/val & golden test sets
├── assets/                      # Exported charts, 4x4 gallery images & verified JSON reports
├── deliverables/                # UI/X-Ray capture scripts & verified live captures
├── models/                      # Local model weights (gitignored — see Setup below)
├── StreetMind_Defense_Presentation.pdf
├── requirements.txt
├── .env.example
├── warmup_models.py / .bat
├── run_backend.bat
└── run_frontend.bat
```

---

## Quick Start

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/mahmouderakey1/StreetMind.git
cd StreetMind
```

Install PyTorch (CPU or CUDA), then the project requirements:

```bash
# CPU-only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Or CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
copy .env.example .env
```

Set `GEMINI_API_KEY` in `.env` to enable live Gemini Flash generation (without a key, the deterministic Arabic/English engineering template fallback runs automatically).

### 3. Place Model Weights & Warm Up

Place the local trained weights inside `models/` (gitignored by design — never commit weights or `.env`):
- `models/road_damage_best.pt`
- `models/street_hazards_best.pt`
- `models/mobile_sam.pt` *(optional, Full V3)*
- `models/yolov8s-worldv2.pt` *(optional, Full V3)*
- `models/streetmind_retriever_ft/` *(fine-tuned multilingual bi-encoder)*

Pre-cache SegFormer-B2 and YOLO-World prompt embeddings once:

```bat
warmup_models.bat
```

### 4. Launch Backend & Frontend

```bat
run_backend.bat
run_frontend.bat
```

- **FastAPI Backend & Swagger Docs:** `http://127.0.0.1:8000/docs`
- **Streamlit Web App:** `http://127.0.0.1:8501`

---

<details>
<summary><strong>API Endpoints Reference (/api & /api/v1)</strong></summary>

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service & readiness summary (`?warm=1` forces eager load) |
| `GET` | `/api/status` | Paths, device, vision & RAG state |
| `GET` | `/api/models` | Model catalog, class encyclopedia & arbitration rules |
| `GET` | `/api/datasets` | RDD 2022, Street Hazards & KB composition |
| `GET` | `/api/benchmarks` | Full CV & NLP benchmark payloads (`/cv`, `/nlp`) |
| `GET` | `/api/charts` | Benchmark chart metadata & PNG endpoints |
| `GET` | `/api/gallery` | Filterable gallery tiles & 4x4 contact sheet |
| `POST` | `/api/inspect` | Full V3 / Fast image inspection with HUD overlays |
| `POST` | `/api/inspect/xray` | Conv feature maps & preprocessing X-Ray |
| `POST` | `/api/inspect/video` | Sampled video inspection with worst-frame report |
| `POST` | `/api/report` | Grounded bilingual engineering work-order report |
| `POST` | `/api/chat` | Bilingual grounded RAG chat |
| `POST` | `/api/retrieve` | Hybrid retrieval inspection (Dense + BM25 + RRF) |

</details>

<details>
<summary><strong>Operating Modes & Key Environment Variables</strong></summary>

| Mode | Modules | Use Case |
| :--- | :--- | :--- |
| **Full V3** | Dual YOLO11s, SegFormer-B2, 3-Tier Arbitration, MobileSAM, YOLO-World v2 | Highest fidelity (CUDA or modern CPU) |
| **Fast** | Dual YOLO11s + 3-Tier Arbitration | Low-latency review (~2–5s on CPU) |
| **Simulation** | Explicitly opt-in labelled demo output (`STREETMIND_ALLOW_SIMULATION=1`) | UI demonstration without local weights |

Key `.env` variables: `GEMINI_API_KEY`, `STREETMIND_API_URL`, `STREETMIND_DEVICE` (`auto`/`cpu`/`cuda`), `STREETMIND_ALLOW_SIMULATION`, `STREETMIND_MODEL_DIR`, `STREETMIND_PRELOAD`, `STREETMIND_MAX_UPLOAD_MB`.

</details>

---

## Academic Notice

StreetMind is an academic graduation project. Simulation outputs and open-vocabulary detections must not be used for live field engineering decisions without validation against current municipal standards and review by a qualified civil engineer.
