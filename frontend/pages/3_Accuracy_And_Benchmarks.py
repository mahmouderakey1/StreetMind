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

ui.configure_page("Accuracy and Benchmarks")
ui.backend_status_sidebar(api)
ui.require_backend(api)
ui.page_header(
    "Accuracy and Benchmarks",
    "Verified held-out CV, retrieval and groundedness results, including ablations and language slices.",
)


def chart_bar(
    frame: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    color: str = "#00C8E6",
    color_field: str | None = None,
    barmode: str = "group",
    text: bool = True,
) -> None:
    if frame.empty:
        st.info("No data available for this chart.")
        return
    if px is not None:
        kwargs = {
            "data_frame": frame,
            "x": x,
            "y": y,
            "title": title,
            "barmode": barmode,
        }
        if color_field:
            kwargs["color"] = color_field
        else:
            kwargs["color_discrete_sequence"] = [color]
        if text:
            kwargs["text"] = y
        fig = px.bar(**kwargs)
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=48, b=10),
            font=dict(color="#E6ECF3"),
            title_font=dict(size=16),
            legend_title_text="",
        )
        if text:
            fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(frame.set_index(x)[y])


try:
    benchmark_data = api.benchmarks()
    static_charts = api.charts().get("charts", [])
except Exception as exc:
    st.error(str(exc))
    st.stop()

cv = benchmark_data.get("cv", {})
nlp = benchmark_data.get("nlp", {})

cv_tab, ablation_tab, nlp_tab, grounding_tab, charts_tab = st.tabs(
    ["CV Performance", "CV Ablation", "NLP Retrieval", "Groundedness", "Kaggle-Style Charts"]
)

with cv_tab:
    ui.section_label("Overall held-out performance")
    overall = cv.get("overall", [])
    if overall:
        frame = pd.DataFrame(
            [
                {
                    "Model": item.get("model"),
                    "Split": item.get("split"),
                    "Images": item.get("images"),
                    "Instances": item.get("instances"),
                    "Precision": item.get("precision"),
                    "Recall": item.get("recall"),
                    "F1": item.get("f1"),
                    "mAP@50": item.get("map50"),
                    "mAP@50-95": item.get("map50_95"),
                    "Inference ms": item.get("inference_ms"),
                    "Size MB": item.get("size_mb"),
                }
                for item in overall
            ]
        )
        st.dataframe(frame, use_container_width=True, hide_index=True)
        chart_frame = frame.assign(Label=frame["Model"].str.replace(" (RDD 2022)", "", regex=False) + " " + frame["Split"])
        chart_bar(chart_frame, "Label", "mAP@50", "mAP@50 by model and split", "#00C8E6", text=True)
        metric_frame = chart_frame.melt(
            id_vars=["Label"],
            value_vars=["Precision", "Recall", "F1"],
            var_name="Metric",
            value_name="Score",
        )
        chart_bar(metric_frame, "Label", "Score", "Precision / Recall / F1", color_field="Metric")
        map_frame = chart_frame.melt(
            id_vars=["Label"],
            value_vars=["mAP@50", "mAP@50-95"],
            var_name="Metric",
            value_name="Score",
        )
        chart_bar(map_frame, "Label", "Score", "mAP@50 vs mAP@50-95", color_field="Metric")

    ui.section_label("Per-class performance")
    per_class = cv.get("per_class", [])
    if per_class:
        frame = pd.DataFrame(
            [
                {
                    "Model": item.get("model"),
                    "Class": item.get("display_name"),
                    "VAL mAP@50": item.get("val_map50"),
                    "TEST mAP@50": item.get("test_map50"),
                    "VAL F1": item.get("val_f1"),
                    "TEST F1": item.get("test_f1"),
                    "VAL P": item.get("val_p"),
                    "VAL R": item.get("val_r"),
                    "TEST P": item.get("test_p"),
                    "TEST R": item.get("test_r"),
                    "TEST mAP@50-95": item.get("test_map50_95"),
                }
                for item in per_class
            ]
        )
        st.dataframe(frame, use_container_width=True, hide_index=True)
        map_melt = frame.melt(
            id_vars=["Class"],
            value_vars=["VAL mAP@50", "TEST mAP@50"],
            var_name="Split metric",
            value_name="Score",
        ).dropna()
        chart_bar(map_melt, "Class", "Score", "Per-class mAP@50", color_field="Split metric")

    cols = st.columns(2)
    sam = cv.get("sam_area_stats", {})
    with cols[0]:
        ui.section_label("SAM area refinement")
        ui.metric_grid(
            [
                {"label": "Images", "value": str(sam.get("evaluated_asphalt_images", 0))},
                {"label": "Box Area", "value": f"{sam.get('mean_box_damaged_pct', 0):.2f}%"},
                {"label": "SAM Area", "value": f"{sam.get('mean_sam_damaged_pct', 0):.2f}%"},
                {"label": "Reduction", "value": f"{sam.get('area_overestimation_reduction_pct', 0):.1f}%"},
            ],
            columns=2,
        )
        sam_frame = pd.DataFrame(
            {
                "Method": ["Bounding Box", "MobileSAM"],
                "Mean Damaged Area %": [sam.get("mean_box_damaged_pct", 0), sam.get("mean_sam_damaged_pct", 0)],
            }
        )
        chart_bar(sam_frame, "Method", "Mean Damaged Area %", "Damage-area refinement", "#FF9B00")
    with cols[1]:
        ui.section_label("Smoke test")
        smoke = cv.get("smoke", {})
        ui.metric_grid(
            [
                {"label": "Image", "value": str(smoke.get("image", "-"))[:24]},
                {"label": "Status", "value": str(smoke.get("status", "-"))},
                {"label": "Health", "value": f"{smoke.get('health_index', 0):.1f}"},
                {"label": "Latency", "value": f"{smoke.get('latency_ms', 0):.1f} ms"},
                {"label": "VRAM Allocated", "value": f"{smoke.get('vram_allocated_gb', 0):.2f} GB"},
                {"label": "VRAM Peak", "value": f"{smoke.get('vram_peak_gb', 0):.2f} GB"},
            ],
            columns=2,
        )

    ui.section_label("Component contributions")
    components = cv.get("components", [])
    if components:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Module": item.get("module"),
                        "Contribution": item.get("contribution"),
                        "Latency cost": item.get("latency_cost"),
                    }
                    for item in components
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

with ablation_tab:
    ui.section_label("V3 configuration ablation")
    ablation = cv.get("ablation", [])
    if ablation:
        frame = pd.DataFrame(
            [
                {
                    "Configuration": item.get("configuration"),
                    "Asphalt": item.get("asphalt_dets"),
                    "Hazards": item.get("hazard_dets"),
                    "Total findings": item.get("total_findings"),
                    "BG filtered": item.get("bg_filtered"),
                    "Conflicts resolved": item.get("conflicts_resolved"),
                    "Remaining overlaps": item.get("remaining_overlaps"),
                    "Mean damaged %": item.get("mean_damaged_pct"),
                    "Mean latency ms": item.get("mean_latency_ms"),
                }
                for item in ablation
            ]
        )
        st.dataframe(frame, use_container_width=True, hide_index=True)
        chart_bar(frame, "Configuration", "Mean latency ms", "Mean latency by configuration", "#FF4D5E")
        chart_bar(frame, "Configuration", "Remaining overlaps", "Remaining cross-model overlaps", "#D79B14")
        findings_melt = frame.melt(
            id_vars=["Configuration"],
            value_vars=["Asphalt", "Hazards"],
            var_name="Detector",
            value_name="Detections",
        )
        chart_bar(findings_melt, "Configuration", "Detections", "Detections by configuration", color_field="Detector")

    ui.section_label("Arbitration rules triggered on test set")
    rules = cv.get("arbitration_rules", {})
    if rules:
        rule_frame = pd.DataFrame(
            [{"Rule": rule, "Triggers": count} for rule, count in rules.items()]
        )
        st.dataframe(rule_frame, use_container_width=True, hide_index=True)
        chart_bar(rule_frame, "Rule", "Triggers", "Arbitration triggers", "#AF46FF")

with nlp_tab:
    ui.section_label("Retrieval systems")
    ablation = nlp.get("ablation", [])
    if ablation:
        frame = pd.DataFrame(
            [
                {
                    "System": item.get("system"),
                    "Primary@1": item.get("primary_at_1"),
                    "Hit@1": item.get("hit_at_1"),
                    "Hit@3": item.get("hit_at_3"),
                    "Recall@5": item.get("recall_at_5"),
                    "MRR@5": item.get("mrr_at_5"),
                    "NDCG@5": item.get("ndcg_at_5"),
                    "Latency ms": item.get("latency_ms"),
                    "Δ Primary": item.get("delta_primary_vs_base_hybrid"),
                    "Δ NDCG": item.get("delta_ndcg_vs_base_hybrid"),
                }
                for item in ablation
            ]
        )
        st.dataframe(frame, use_container_width=True, hide_index=True)
        metric_melt = frame.melt(
            id_vars=["System"],
            value_vars=["Primary@1", "Hit@3", "NDCG@5"],
            var_name="Metric",
            value_name="Score",
        )
        chart_bar(metric_melt, "System", "Score", "Retrieval quality by system", color_field="Metric")

    cols = st.columns(2)
    with cols[0]:
        ui.section_label("Language slices")
        language = nlp.get("language", [])
        if language:
            lang_frame = pd.DataFrame(
                [
                    {
                        "System": item.get("system"),
                        "Language": item.get("lang"),
                        "Queries": item.get("queries"),
                        "Primary@1": item.get("primary_at_1"),
                        "Hit@3": item.get("hit_at_3"),
                        "NDCG@5": item.get("ndcg_at_5"),
                    }
                    for item in language
                ]
            )
            st.dataframe(lang_frame, use_container_width=True, hide_index=True)
            chart_bar(lang_frame, "System", "NDCG@5", "NDCG@5 by language", color_field="Language")
    with cols[1]:
        ui.section_label("Query slices")
        slices = nlp.get("slices", [])
        if slices:
            slice_frame = pd.DataFrame(
                [
                    {
                        "System": item.get("system"),
                        "Slice": item.get("slice"),
                        "Primary@1": item.get("primary_at_1"),
                        "Hit@3": item.get("hit_at_3"),
                        "NDCG@5": item.get("ndcg_at_5"),
                    }
                    for item in slices
                ]
            )
            st.dataframe(slice_frame, use_container_width=True, hide_index=True)
            chart_bar(slice_frame, "System", "NDCG@5", "NDCG@5 by query slice", color_field="Slice")

    ui.section_label("Win/loss and fine-tuning validation")
    win_loss = nlp.get("win_loss", {})
    validation = nlp.get("validation", {})
    ui.metric_grid(
        [
            {"label": "Golden Queries", "value": str(win_loss.get("total_queries", 0))},
            {"label": "Primary@1 Fixed", "value": str(win_loss.get("primary1_fixed", 0))},
            {"label": "Regressions", "value": str(win_loss.get("primary1_regressions", 0))},
            {"label": "Hit@3 Misses", "value": str(win_loss.get("remaining_hit3_misses", 0))},
        ],
        columns=4,
    )
    if validation:
        before = validation.get("before", {})
        after = validation.get("after", {})
        gain = validation.get("gain", {})
        val_frame = pd.DataFrame(
            {
                "Metric": ["Accuracy@1", "Accuracy@3", "MRR@5", "NDCG@5"],
                "Before": [before.get("accuracy@1"), before.get("accuracy@3"), before.get("mrr@5"), before.get("ndcg@5")],
                "After": [after.get("accuracy@1"), after.get("accuracy@3"), after.get("mrr@5"), after.get("ndcg@5")],
                "Gain": [gain.get("accuracy@1"), gain.get("accuracy@3"), gain.get("mrr@5"), gain.get("ndcg@5")],
            }
        )
        st.dataframe(val_frame, use_container_width=True, hide_index=True)
        val_melt = val_frame.melt(id_vars=["Metric"], value_vars=["Before", "After"], var_name="Stage", value_name="Score")
        chart_bar(val_melt, "Metric", "Score", "Fine-tuning validation before vs after", color_field="Stage")

with grounding_tab:
    ui.section_label("Report groundedness")
    grounding = nlp.get("groundedness", {})
    ui.metric_grid(
        [
            {"label": "Reports Evaluated", "value": str(grounding.get("evaluated_reports", 0))},
            {"label": "Mean Groundedness", "value": f"{grounding.get('mean_groundedness_pct', 0):.1f}%"},
            {"label": "Hallucinated Citations", "value": str(grounding.get("total_hallucinated_citations", 0))},
            {"label": "Mean Generation", "value": f"{grounding.get('mean_generation_time_s', 0):.2f}s"},
        ],
        columns=4,
    )
    st.caption(f"Generation backend: {grounding.get('backend', '-')}")
    cases = grounding.get("cases", [])
    if cases:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Image": item.get("image"),
                        "Language": item.get("lang"),
                        "Status": item.get("status"),
                        "Health": item.get("health"),
                        "Retrieved": item.get("retrieved"),
                        "Valid citations": item.get("valid_cites"),
                        "Hallucinated": item.get("hallucinated"),
                        "Entity coverage": item.get("entity_coverage"),
                        "Groundedness %": item.get("groundedness_pct"),
                        "Generation s": item.get("generation_s"),
                    }
                    for item in cases
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        coverage_frame = pd.DataFrame(
            [
                {"Image": item.get("image"), "Language": item.get("lang"), "Groundedness %": item.get("groundedness_pct")}
                for item in cases
            ]
        )
        chart_bar(coverage_frame, "Image", "Groundedness %", "Per-report groundedness", "#22A055")

with charts_tab:
    ui.section_label("Exported benchmark charts")
    if not static_charts:
        st.info("No exported charts are available.")
    for index in range(0, len(static_charts), 2):
        row = static_charts[index:index + 2]
        cols = st.columns(len(row))
        for col, chart in zip(cols, row):
            with col:
                st.image(api.media_url(chart.get("url")), caption=chart.get("title"), use_container_width=True)
    st.caption("These PNG charts are rendered by the API from the verified benchmark JSON.")

ui.footer()
