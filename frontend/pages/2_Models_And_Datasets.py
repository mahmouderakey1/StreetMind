from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api_client as api
import ui

try:
    import plotly.express as px
except Exception:
    px = None

ui.configure_page("Models and Datasets")
ui.backend_status_sidebar(api)
ui.require_backend(api)
ui.page_header(
    "Models and Datasets",
    "Architecture, dataset composition, arbitration policy and the knowledge base behind StreetMind V3.",
)


def bar_chart(frame: pd.DataFrame, x: str, y: str, title: str, color: str) -> None:
    if px is not None:
        fig = px.bar(frame, x=x, y=y, title=title, color_discrete_sequence=[color], text=y)
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=48, b=10),
            font=dict(color="#E6ECF3"),
            title_font=dict(size=16),
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(frame.set_index(x)[y])


try:
    model_data = api.models()
    dataset_data = api.datasets()
except Exception as exc:
    st.error(str(exc))
    st.stop()

catalog = model_data.get("catalog", [])
runtime = model_data.get("runtime", {})
classes = model_data.get("class_encyclopedia", dataset_data.get("class_encyclopedia", []))
rules = model_data.get("arbitration_rules", [])
datasets = dataset_data.get("datasets", {})
kb = dataset_data.get("knowledge_base", {})

ui.section_label("Runtime state")
ui.metric_grid(
    [
        {"label": "Device", "value": str(runtime.get("device", "-"))},
        {"label": "Core Weights", "value": "Ready" if runtime.get("core_ready") else "Missing"},
        {"label": "Core Loaded", "value": "Yes" if runtime.get("core_loaded") else "No"},
        {"label": "SegFormer", "value": "Loaded" if runtime.get("optional", {}).get("segformer") else "Lazy / off"},
        {"label": "MobileSAM", "value": "Loaded" if runtime.get("optional", {}).get("mobile_sam") else "Lazy / off"},
        {"label": "YOLO-World", "value": "Loaded" if runtime.get("optional", {}).get("yolo_world") else "Lazy / off"},
        {"label": "Simulation", "value": "Allowed" if runtime.get("simulation_available") else "Strict"},
        {"label": "Errors", "value": str(len(runtime.get("errors", {})))},
    ],
    columns=4,
)
if runtime.get("errors"):
    with st.expander("Runtime load errors"):
        st.json(runtime["errors"])

ui.section_label("Model catalog")
for index in range(0, len(catalog), 2):
    row = catalog[index:index + 2]
    cols = st.columns(len(row))
    for col, model in zip(cols, row):
        with col:
            with st.container(border=True):
                st.markdown(f"### {model.get('name')}")
                st.caption(f"{model.get('architecture')} · {model.get('task')}")
                verified = model.get("verified_test_map50")
                st.markdown(
                    ui.chips(
                        [
                            f"input {model.get('input_size')}",
                            f"weights {model.get('weights')}",
                            "test mAP@50 " + (f"{verified:.4f}" if verified is not None else "n/a"),
                        ]
                    ),
                    unsafe_allow_html=True,
                )
                st.write(model.get("role"))
                st.markdown(ui.chips(model.get("classes", [])), unsafe_allow_html=True)
                st.caption(model.get("device_note"))

ui.section_label("Dataset splits")
rdd = datasets.get("rdd2022", {})
hazards = datasets.get("street_hazards", {})

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.markdown(f"### {rdd.get('name', 'RDD 2022')}")
        st.caption(rdd.get("task", ""))
        splits = rdd.get("split_images", {})
        ui.metric_grid(
            [
                {"label": "Train", "value": f"{splits.get('train', 0):,}"},
                {"label": "Val", "value": f"{splits.get('val', 0):,}"},
                {"label": "Test", "value": f"{splits.get('test', 0):,}"},
                {"label": "Annotations", "value": f"{rdd.get('total_annotations', 0):,}"},
            ],
            columns=4,
        )
        class_rows = [
            {
                "Code": item.get("code"),
                "Class": item.get("name"),
                "Instances": item.get("instances"),
                "Share %": item.get("percentage"),
            }
            for item in rdd.get("classes", [])
        ]
        if class_rows:
            frame = pd.DataFrame(class_rows)
            st.dataframe(frame, use_container_width=True, hide_index=True)
            bar_chart(frame, "Code", "Instances", "RDD 2022 annotations by class", "#00C8E6")
with right:
    with st.container(border=True):
        st.markdown(f"### {hazards.get('name', 'Street Hazards')}")
        st.caption(hazards.get("task", ""))
        splits = hazards.get("split_images", {})
        ui.metric_grid(
            [
                {"label": "Train", "value": f"{splits.get('train', 0):,}"},
                {"label": "Val", "value": f"{splits.get('val', 0):,}"},
                {"label": "Test", "value": f"{splits.get('test', 0):,}"},
                {"label": "Classes", "value": str(len(hazards.get("train_instances", {})))},
            ],
            columns=4,
        )
        source_rows = [
            {
                "Source": source,
                "Train": counts.get("train"),
                "Val": counts.get("val"),
                "Test": counts.get("test"),
            }
            for source, counts in hazards.get("source_split_images", {}).items()
        ]
        if source_rows:
            st.caption("Merged Roboflow sources")
            st.dataframe(pd.DataFrame(source_rows), use_container_width=True, hide_index=True)
        instance_rows = []
        for name, count in hazards.get("train_instances", {}).items():
            instance_rows.append(
                {
                    "Class": name,
                    "Train Instances": count,
                    "Val Instances": hazards.get("val_instances", {}).get(name),
                }
            )
        if instance_rows:
            frame = pd.DataFrame(instance_rows)
            st.dataframe(frame, use_container_width=True, hide_index=True)
            bar_chart(frame, "Class", "Train Instances", "Street hazard training instances", "#FF9B00")

ui.section_label("Class encyclopedia")
if classes:
    frame = pd.DataFrame(
        [
            {
                "Code": item.get("code"),
                "Name": item.get("name"),
                "Group": item.get("group"),
                "Severity Weight": item.get("severity_weight"),
                "Priority Guidance": item.get("priority"),
                "Visual Signature": item.get("signature"),
            }
            for item in classes
        ]
    )
    st.dataframe(frame, use_container_width=True, hide_index=True)
    chosen = st.selectbox("Inspect a class", [item.get("code") for item in classes])
    selected = next((item for item in classes if item.get("code") == chosen), None)
    if selected:
        with st.container(border=True):
            st.markdown(f"### {selected.get('code')} · {selected.get('name')}")
            st.markdown(ui.chips([selected.get("group", ""), f"weight {selected.get('severity_weight')}"]), unsafe_allow_html=True)
            st.write(selected.get("signature"))
            st.markdown(f"**Priority guidance:** {selected.get('priority')}")

ui.section_label("Semantic arbitration policy")
if rules:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Rule": item.get("rule"),
                    "Condition": item.get("condition"),
                    "Action": item.get("action"),
                    "Tags": item.get("tags"),
                }
                for item in rules
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("Verified V3 test triggers: obstacle_over_asphalt 1, high_conf_asphalt_over_manhole 1, asphalt_over_obstacle 2, manhole_over_asphalt 1, generic_iou_asphalt_wins 1.")

ui.section_label("Knowledge base")
if kb:
    ui.metric_grid(
        [
            {"label": "Chunks", "value": str(kb.get("chunks", 0))},
            {"label": "Train/Val Triplets", "value": str(kb.get("train_val_triplets", 0))},
            {"label": "Golden Queries", "value": str(kb.get("golden_queries", 0))},
            {"label": "CV-Linked Queries", "value": str(kb.get("cv_linked_queries", 0))},
            {"label": "Embedding Model", "value": str(kb.get("embedding_model", "-"))},
            {"label": "Fine-Tuned Dim", "value": str(kb.get("fine_tuned_dim", "-"))},
            {"label": "Dense RRF Weight", "value": str(kb.get("rrf_weights", {}).get("dense", "-"))},
            {"label": "BM25 RRF Weight", "value": str(kb.get("rrf_weights", {}).get("bm25", "-"))},
        ],
        columns=4,
    )
    st.markdown(
        ui.chips([f"{lang}: {count}" for lang, count in kb.get("languages", {}).items()] + list(kb.get("categories", []))),
        unsafe_allow_html=True,
    )

ui.footer()
