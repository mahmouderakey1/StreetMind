from __future__ import annotations

import streamlit as st

import api_client as api
import ui

ui.configure_page("Home")

health = ui.backend_status_sidebar(api)

ui.page_header(
    "StreetMind V3",
    "Hybrid computer-vision road inspection and domain-adapted hybrid retrieval for maintenance triage.",
)

nav = st.columns(4)
pages = [
    ("Live Inspector", "pages/1_Live_Inspector.py", "Upload images or video, run V3 or Fast mode, inspect overlays and X-Ray."),
    ("Models and Datasets", "pages/2_Models_And_Datasets.py", "Understand every detector, dataset split and arbitration rule."),
    ("Accuracy and Benchmarks", "pages/3_Accuracy_And_Benchmarks.py", "Explore verified CV, NLP, ablation and groundedness results."),
    ("Final Look Gallery", "pages/4_Final_Look_Gallery.py", "Review curated defect, hazard and clean-road examples."),
]
for col, (title, target, caption) in zip(nav, pages):
    with col:
        st.markdown(f"**{title}**")
        st.caption(caption)
        if hasattr(st, "page_link"):
            try:
                st.page_link(target, label=f"Open {title}")
            except Exception:
                st.code(target)
        else:
            st.code(target)

ui.section_label("Live system state")
if health:
    ui.metric_grid(
        [
            {"label": "API Version", "value": str(health.get("version", "-"))},
            {"label": "Device", "value": str(health.get("device", "-"))},
            {"label": "Models Ready", "value": "Yes" if health.get("models_ready") else "No"},
            {"label": "KB Chunks", "value": str(health.get("knowledge_chunks", 0))},
            {"label": "Simulation", "value": "Enabled" if health.get("simulation_allowed") else "Strict"},
            {"label": "Gemini", "value": "Configured" if health.get("gemini_configured") else "Fallback"},
            {"label": "RAG Ready", "value": "Yes" if health.get("rag_ready") else "No"},
            {"label": "Service", "value": "Online"},
        ],
        columns=4,
    )
else:
    ui.card(
        "The backend is not reachable yet. Start it with <code>run_backend.bat</code>, then refresh this page. "
        "The interface is fully explorable once <code>/api/health</code> responds."
    )

ui.section_label("Verified headline results")
ui.metric_grid(
    [
        {"label": "Asphalt TEST mAP@50", "value": "0.6590", "sub": "RDD 2022 · 5,758 images"},
        {"label": "Hazards TEST mAP@50", "value": "0.6558", "sub": "Street Hazards · 535 images"},
        {"label": "NLP NDCG@5 (System E)", "value": "0.7044", "sub": "FT Hybrid RAG · 50 queries"},
        {"label": "Report Groundedness", "value": "100.0%", "sub": "6 reports · 0 hallucinated citations"},
    ],
    columns=4,
)

left, right = st.columns([1.15, 1])
with left:
    ui.section_label("How the pipeline works")
    st.markdown(
        "1. **Closed-set detectors** run YOLO11s asphalt and street-hazard models at 768 and 640 pixels.\n"
        "2. **SegFormer-B2** masks the drivable road and filters background false positives.\n"
        "3. **Semantic arbitration** resolves cross-model collisions using three tiers of confidence and overlap rules.\n"
        "4. **MobileSAM** refines asphalt boxes into pixel masks, cutting area overestimation by 30.2 percent.\n"
        "5. **YOLO-World v2** adds open-vocabulary coverage for rare road obstacles.\n"
        "6. **Hybrid RAG** runs weighted reciprocal rank fusion of fine-tuned dense retrieval and bilingual BM25.\n"
        "7. **Grounded generation** uses Gemini with deterministic engineering templates as an offline fallback."
    )
with right:
    ui.section_label("Run the stack")
    st.code(
        "python -m venv .venv\n"
        ".venv\\Scripts\\activate\n"
        "pip install -r requirements.txt\n"
        "copy .env.example .env\n"
        "run_backend.bat\n"
        "run_frontend.bat",
        language="bat",
    )
    st.caption("Default endpoints: API http://127.0.0.1:8000 · UI http://127.0.0.1:8501")

ui.section_label("Deployment modes")
mode_cols = st.columns(3)
with mode_cols[0]:
    ui.card(
        "<strong>Full V3 Mode</strong><br/>SegFormer, arbitration, MobileSAM and YOLO-World enabled. "
        "Highest fidelity, best on CUDA or a modern CPU."
    )
with mode_cols[1]:
    ui.card(
        "<strong>Fast Mode</strong><br/>Closed-set YOLO detectors plus arbitration only. "
        "Skips segmentation, SAM and open-vocabulary layers for low-latency review."
    )
with mode_cols[2]:
    ui.card(
        "<strong>Simulation Fallback</strong><br/>Clearly labelled synthetic findings when weights are absent. "
        "Keeps the interface demonstrable; never use it for engineering decisions."
    )

ui.footer()
