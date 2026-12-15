from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api_client as api
import ui

ui.configure_page("Live Inspector")
health = ui.backend_status_sidebar(api)
if health is None:
    health = ui.require_backend(api)
backend_device = str((health or {}).get("device", "")).lower()
is_cpu = backend_device == "cpu"
ui.page_header(
    "Live Inspector",
    "Run the StreetMind V3 or Fast pipeline on images and video, inspect overlays, X-Ray the network, and generate grounded work orders.",
)

st.session_state.setdefault("sm_inspection", None)
st.session_state.setdefault("sm_inspect_meta", None)
st.session_state.setdefault("sm_report", None)
st.session_state.setdefault("sm_chat", [])

with st.sidebar:
    st.markdown("### Inspection controls")
    lang = ui.language_toggle("sm_live_lang", "en")
    mode_label = st.selectbox("Engine mode", ["Full V3 Mode", "Fast Mode"], index=0)
    mode = "full" if mode_label.startswith("Full") else "fast"
    with st.expander("Thresholds and modules", expanded=False):
        conf_asphalt = st.slider("Asphalt confidence", 0.05, 0.90, 0.25, 0.01)
        conf_hazard = st.slider("Hazard confidence", 0.05, 0.90, 0.32, 0.01)
        conf_open_vocab = st.slider("Open-vocabulary confidence", 0.05, 0.90, 0.28, 0.01)
        use_hazards = st.checkbox("Street hazard detector", value=True)
        use_arbitration = st.checkbox("Semantic arbitration", value=True)
        optional_disabled = mode == "fast"
        use_segformer = st.checkbox("SegFormer-B2 road mask", value=not optional_disabled, disabled=optional_disabled)
        use_sam = st.checkbox("MobileSAM refinement", value=not optional_disabled, disabled=optional_disabled)
        enable_open_vocab = st.checkbox("YOLO-World open vocabulary", value=not optional_disabled, disabled=optional_disabled)
    top_k = st.slider("Knowledge sources", 3, 10, 5)
    st.caption("Fast Mode forces SegFormer, SAM and YOLO-World off.")
    if is_cpu:
        st.info(
            "CPU mode detected (`device: cpu`): **Full V3** takes ~15–35s per image "
            "(longer on cold start); **Fast Mode** takes ~2–5s."
        )

image_tab, video_tab, xray_tab, report_tab, chat_tab = st.tabs(
    ["Inspect Image", "Inspect Video", "Conv X-Ray", "Work Order", "Ask StreetMind"]
)

with image_tab:
    upload = st.file_uploader(
        "Upload a road image",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        key="sm_image_upload",
    )
    if is_cpu:
        st.caption(
            "CPU mode active: Full V3 takes ~15–35s per image · Fast Mode takes ~2–5s "
            "(420s request timeout)."
        )
    inspect_clicked = st.button("Run inspection", type="primary", disabled=upload is None)

    if inspect_clicked and upload is not None:
        spinner_msg = (
            "Running StreetMind Full V3 inference on CPU (~15–35s)..."
            if (mode == "full" and is_cpu)
            else (
                "Running StreetMind Fast Mode inference on CPU (~2–5s)..."
                if is_cpu
                else "Running StreetMind V3 inference..."
            )
        )
        with st.spinner(spinner_msg):
            try:
                result = api.inspect_image(
                    upload.getvalue(),
                    upload.name,
                    mode=mode,
                    conf_asphalt=conf_asphalt,
                    conf_hazard=conf_hazard,
                    conf_open_vocab=conf_open_vocab,
                    use_segformer=use_segformer,
                    use_hazards=use_hazards,
                    use_arbitration=use_arbitration,
                    use_sam=use_sam,
                    enable_open_vocab=enable_open_vocab,
                    timeout=420,
                )
                st.session_state["sm_inspection"] = result["inspection"]
                st.session_state["sm_inspect_meta"] = result["overlays"]
                st.session_state["sm_report"] = None
            except Exception as exc:
                st.error(str(exc))

    payload = st.session_state.get("sm_inspection")
    overlays = st.session_state.get("sm_inspect_meta") or {}

    if not payload:
        st.info("Upload an image and run inspection. Simulation is used automatically when weights are absent.")
    else:
        status = payload.get("road_status", "")
        health_val = ui.safe_float(payload.get("road_health_index"), 0.0)
        damaged_val = ui.safe_float(payload.get("damaged_asphalt_pct"), 0.0)
        box_damaged_val = ui.safe_float(payload.get("box_damaged_asphalt_pct"), 0.0)
        coverage_val = ui.safe_float(payload.get("road_coverage_pct"), 0.0)
        latency_val = ui.safe_float(payload.get("arbitration_diagnostics", {}).get("inference_latency_ms"), 0.0)
        severity_val = ui.safe_float(payload.get("severity_breakdown", {}).get("total_severity"), 0.0)
        st.markdown(
            f"{ui.status_badge(status, lang)} "
            f"<span class='sm-chip'>Health {health_val:.1f}/100</span> "
            f"<span class='sm-chip'>{payload.get('engine_mode', '')}</span> "
            f"<span class='sm-chip'>{payload.get('device', '')}</span>",
            unsafe_allow_html=True,
        )
        if payload.get("is_simulated"):
            st.warning("Simulation output: model weights or optional modules are unavailable. Not for engineering decisions.")
        for warning in payload.get("warnings", []) or []:
            st.caption(f"Note: {warning}")

        counts = payload.get("counts", {})
        ui.metric_grid(
            [
                {"label": "Road Health", "value": f"{health_val:.1f}", "sub": "out of 100"},
                {"label": "Damaged Asphalt", "value": f"{damaged_val:.2f}%", "sub": f"box {box_damaged_val:.2f}%"},
                {"label": "Road Coverage", "value": f"{coverage_val:.1f}%", "sub": payload.get("segmentation_mode", "")},
                {"label": "Findings", "value": str(counts.get("total_findings", 0)), "sub": f"{counts.get('asphalt_defects', 0)} asphalt / {counts.get('street_hazards', 0)} hazards"},
                {"label": "Open Vocabulary", "value": str(counts.get("open_vocab_obstacles", 0)), "sub": "rare obstacles"},
                {"label": "Compound Hazards", "value": str(counts.get("compound_hazards", 0)), "sub": "linked pairs"},
                {"label": "Latency", "value": f"{latency_val:.0f} ms", "sub": "end to end"},
                {"label": "Total Severity", "value": f"{severity_val:.2f}", "sub": "weighted"},
            ],
            columns=4,
        )

        ui.section_label("Overlays")
        tabs = st.tabs(["Final Look", "Three Panel", "Road Mask", "Original"])
        for tab, key in zip(tabs, ["final_look", "three_panel", "road_mask", "original"]):
            with tab:
                url = api.media_url(overlays.get(key))
                if url:
                    st.image(url, use_container_width=True)
                else:
                    st.info("Overlay unavailable.")

        defect_rows = []
        for defect in payload.get("asphalt_defects", []) or []:
            defect_rows.append(
                {
                    "Code": defect.get("damage_code"),
                    "Name": defect.get("damage_name"),
                    "Confidence": defect.get("confidence"),
                    "Road Area %": defect.get("road_area_pct"),
                    "Location": defect.get("location"),
                }
            )
        hazard_rows = []
        for hazard in payload.get("street_hazards", []) or []:
            hazard_rows.append(
                {
                    "Hazard": hazard.get("hazard_type"),
                    "Name": hazard.get("display_name"),
                    "Confidence": hazard.get("confidence"),
                    "Location": hazard.get("location"),
                    "Rule": hazard.get("context_rule"),
                }
            )
        obstacle_rows = []
        for obstacle in payload.get("open_vocab_obstacles", []) or []:
            obstacle_rows.append(
                {
                    "Label": obstacle.get("obstacle_label"),
                    "Confidence": obstacle.get("confidence"),
                    "Location": obstacle.get("location"),
                    "Source": obstacle.get("source"),
                }
            )

        table_tabs = st.tabs(["Asphalt Defects", "Street Hazards", "Open Vocabulary", "Arbitration"])
        with table_tabs[0]:
            if defect_rows:
                st.dataframe(pd.DataFrame(defect_rows), use_container_width=True, hide_index=True)
            else:
                st.info("No asphalt defects detected.")
        with table_tabs[1]:
            if hazard_rows:
                st.dataframe(pd.DataFrame(hazard_rows), use_container_width=True, hide_index=True)
            else:
                st.info("No street hazards detected.")
        with table_tabs[2]:
            if obstacle_rows:
                st.dataframe(pd.DataFrame(obstacle_rows), use_container_width=True, hide_index=True)
            else:
                st.info("No open-vocabulary obstacles detected.")
        with table_tabs[3]:
            diagnostics = payload.get("arbitration_diagnostics", {})
            ui.metric_grid(
                [
                    {"label": "Resolved Conflicts", "value": str(diagnostics.get("cross_model_conflicts_resolved", 0))},
                    {"label": "Remaining Overlaps", "value": str(diagnostics.get("remaining_cross_model_overlaps", 0))},
                    {"label": "BG Filtered (Asphalt)", "value": str(diagnostics.get("bg_asphalt_filtered", 0))},
                    {"label": "BG Filtered (Hazards)", "value": str(diagnostics.get("bg_hazards_filtered", 0))},
                ],
                columns=4,
            )
            events = diagnostics.get("arbitration_events", []) or []
            if events:
                st.dataframe(pd.DataFrame(events), use_container_width=True, hide_index=True)
            else:
                st.caption("No arbitration events were triggered for this frame.")

        if st.button("Generate grounded work order", type="primary", key="sm_report_image_run"):
            with st.spinner("Retrieving standards and drafting report..."):
                try:
                    st.session_state["sm_report"] = api.report(payload, lang=lang, top_k=top_k)
                except Exception as exc:
                    st.error(str(exc))

        if st.session_state.get("sm_report"):
            ui.section_label("Work order")
            ui.render_report_bundle(st.session_state["sm_report"], lang=lang)

with video_tab:
    video_upload = st.file_uploader(
        "Upload a road video",
        type=["mp4", "mov", "avi", "mkv", "webm"],
        key="sm_video_upload",
    )
    video_cols = st.columns(4)
    with video_cols[0]:
        sample_fps = st.slider("Sample FPS", 0.25, 4.0, 1.0, 0.25, key="sm_sample_fps")
    with video_cols[1]:
        max_frames = st.number_input("Max frames (0 = server default)", 0, 500, 60, 5, key="sm_max_frames")
    with video_cols[2]:
        make_video = st.checkbox("Render annotated video", value=True, key="sm_make_video")
    with video_cols[3]:
        st.caption("Video uses the sidebar engine mode and module flags.")

    if st.button("Run video inspection", type="primary", disabled=video_upload is None, key="sm_video_run"):
        with st.spinner("Sampling and inspecting frames..."):
            try:
                video_result = api.inspect_video(
                    video_upload.getvalue(),
                    video_upload.name,
                    mode=mode,
                    sample_fps=sample_fps,
                    max_frames=int(max_frames),
                    conf_asphalt=conf_asphalt,
                    conf_hazard=conf_hazard,
                    conf_open_vocab=conf_open_vocab,
                    use_segformer=use_segformer,
                    use_hazards=use_hazards,
                    use_arbitration=use_arbitration,
                    use_sam=use_sam,
                    enable_open_vocab=enable_open_vocab,
                    make_video=make_video,
                )
                st.session_state["sm_video_result"] = video_result
            except Exception as exc:
                st.error(str(exc))

    video_result = st.session_state.get("sm_video_result")
    if video_result:
        summary = video_result.get("summary", {})
        timeline = video_result.get("timeline", []) or []
        overlays = video_result.get("overlays", {}) or {}
        ui.metric_grid(
            [
                {"label": "Frames Analyzed", "value": str(summary.get("frames_analyzed", 0)), "sub": f"{summary.get('duration_s', '-')} s source"},
                {"label": "Mean Health", "value": f"{ui.safe_float(summary.get('mean_health_index'), 0.0):.1f}", "sub": f"min {ui.safe_float(summary.get('min_health_index'), 0.0):.1f}"},
                {"label": "Worst Status", "value": str(summary.get("worst_status", "-"))},
                {"label": "Asphalt Findings", "value": str(summary.get("total_asphalt_defects", 0))},
                {"label": "Hazard Findings", "value": str(summary.get("total_street_hazards", 0))},
                {"label": "Resolution", "value": f"{summary.get('resolution', ['-', '-'])[0]}x{summary.get('resolution', ['-', '-'])[1]}"},
                {"label": "Source FPS", "value": str(summary.get("source_fps", "-"))},
                {"label": "Sampled FPS", "value": str(summary.get("sample_fps", "-"))},
            ],
            columns=4,
        )
        if timeline:
            frame = pd.DataFrame(timeline)
            st.markdown("#### Health index over time")
            st.line_chart(frame.set_index("timestamp_s")["road_health_index"])
            st.dataframe(frame, use_container_width=True, hide_index=True)
        media_cols = st.columns(2)
        with media_cols[0]:
            contact_url = api.media_url(overlays.get("contact_sheet"))
            if contact_url:
                st.image(contact_url, caption="Sampled frame contact sheet", use_container_width=True)
        with media_cols[1]:
            worst_url = api.media_url(overlays.get("worst_final_look"))
            if worst_url:
                st.image(worst_url, caption="Worst frame final look", use_container_width=True)
        video_url = api.media_url(overlays.get("sampled_video"))
        if video_url:
            st.video(video_url)
        representative = video_result.get("representative_payload")
        if representative:
            with st.expander("Worst-frame inspection payload"):
                st.json(representative)
            if st.button("Generate work order from worst frame", key="sm_video_report"):
                try:
                    st.session_state["sm_video_report"] = api.report(representative, lang=lang, top_k=top_k)
                except Exception as exc:
                    st.error(str(exc))
        if st.session_state.get("sm_video_report"):
            ui.render_report_bundle(st.session_state["sm_video_report"], lang=lang)

with xray_tab:
    st.caption("Visualise preprocessing and intermediate convolution activations of the asphalt detector.")
    xray_upload = st.file_uploader(
        "Upload an image for X-Ray",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        key="sm_xray_upload",
    )
    imgsz = st.select_slider("Network input size", options=[512, 640, 768, 1024], value=768, key="sm_xray_imgsz")
    if st.button("Run Conv X-Ray", type="primary", disabled=xray_upload is None, key="sm_xray_run"):
        with st.spinner("Capturing activations..."):
            try:
                st.session_state["sm_xray_result"] = api.inspect_xray(
                    xray_upload.getvalue(),
                    xray_upload.name,
                    imgsz=imgsz,
                )
            except Exception as exc:
                st.error(str(exc))

    xray_result = st.session_state.get("sm_xray_result")
    if xray_result:
        info = xray_result.get("xray", {})
        overlays = xray_result.get("overlays", {}) or {}
        ui.metric_grid(
            [
                {"label": "Conv Layers", "value": str(info.get("conv_layers_total", 0)), "sub": f"{info.get('captured_layers', 0)} captured"},
                {"label": "Best Layer", "value": str(info.get("best_layer", "-"))[:40]},
                {"label": "Device", "value": str(info.get("device", "-"))},
                {"label": "Input Size", "value": str(info.get("imgsz", "-"))},
            ],
            columns=4,
        )
        layer_tabs = st.tabs(["Best Activation Heatmap", "Layer Contact Sheet", "Preprocessing", "Original"])
        with layer_tabs[0]:
            heat_url = api.media_url(overlays.get("heatmap"))
            if heat_url:
                st.image(heat_url, use_container_width=True)
        with layer_tabs[1]:
            sheet_url = api.media_url(overlays.get("contact_sheet"))
            if sheet_url:
                st.image(sheet_url, use_container_width=True)
        with layer_tabs[2]:
            prep_url = api.media_url(overlays.get("preprocessing_sheet"))
            if prep_url:
                st.image(prep_url, use_container_width=True)
        with layer_tabs[3]:
            original_url = api.media_url(overlays.get("original"))
            if original_url:
                st.image(original_url, use_container_width=True)
        layers = info.get("layers", []) or []
        if layers:
            st.dataframe(pd.DataFrame(layers), use_container_width=True, hide_index=True)

with report_tab:
    payload = st.session_state.get("sm_inspection")
    ui.section_label("Work order generator")
    if not payload:
        st.info("Run an image inspection first, or paste an inspection payload below.")
        pasted = st.text_area("Inspection payload JSON", height=180, key="sm_paste_payload")
        if st.button("Load pasted payload", key="sm_load_payload"):
            try:
                st.session_state["sm_inspection"] = json.loads(pasted)
                payload = st.session_state["sm_inspection"]
                st.success("Payload loaded.")
            except Exception as exc:
                st.error(f"Invalid JSON: {exc}")
    if payload:
        health_val = ui.safe_float(payload.get("road_health_index"), 0.0)
        st.caption(
            f"{payload.get('image_name', 'frame')} · {payload.get('road_status', '')} · "
            f"health {health_val:.1f}/100"
        )
        if st.button("Generate grounded work order", type="primary", key="sm_report_run"):
            with st.spinner("Retrieving standards and drafting report..."):
                try:
                    st.session_state["sm_report"] = api.report(payload, lang=lang, top_k=top_k)
                except Exception as exc:
                    st.error(str(exc))
        bundle = st.session_state.get("sm_report")
        if bundle:
            ui.render_report_bundle(bundle, lang=lang)
            st.download_button(
                "Download report JSON",
                data=json.dumps(bundle, ensure_ascii=False, indent=2),
                file_name="streetmind_work_order.json",
                mime="application/json",
            )
            with st.expander("Raw inspection payload"):
                st.json(payload)

with chat_tab:
    st.caption("Ask about a defect, a repair standard, dispatch priority or a field procedure.")
    chat_cols = st.columns([3, 1])
    with chat_cols[1]:
        if st.button("Clear conversation", key="sm_chat_clear"):
            st.session_state["sm_chat"] = []
            st.rerun()

    for message in st.session_state.get("sm_chat", []):
        with st.chat_message(message.get("role", "assistant")):
            st.markdown(message.get("content", ""))
            if message.get("role") == "assistant":
                if message.get("grounding"):
                    ui.render_grounding(message["grounding"])
                if message.get("sources"):
                    with st.expander("Retrieved sources"):
                        ui.render_chunks(message["sources"], lang=lang)

    prompt = st.chat_input("Ask StreetMind about this inspection or a maintenance standard", key="sm_chat_input")
    if prompt:
        st.session_state.setdefault("sm_chat", []).append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving evidence and grounding the answer..."):
                try:
                    history = st.session_state["sm_chat"][:-1]
                    response = api.chat(prompt, lang=lang, history=history, top_k=top_k)
                    st.markdown(response.get("answer", ""))
                    if not response.get("is_llm") and response.get("fallback_reason"):
                        st.caption(f"Template fallback reason: {response['fallback_reason']}")
                    ui.render_grounding(response.get("groundedness", {}))
                    with st.expander("Retrieved sources", expanded=False):
                        ui.render_chunks(response.get("retrieved_chunks", []), lang=lang)
                    st.session_state["sm_chat"].append(
                        {
                            "role": "assistant",
                            "content": response.get("answer", ""),
                            "grounding": response.get("groundedness", {}),
                            "sources": response.get("retrieved_chunks", []),
                        }
                    )
                except Exception as exc:
                    st.error(str(exc))

    with st.expander("Retrieval-only search", expanded=False):
        query = st.text_input("Knowledge-base query", key="sm_retrieve_query")
        retrieve_k = st.slider("Results", 3, 10, top_k, key="sm_retrieve_k")
        if st.button("Search", key="sm_retrieve_run", disabled=not query):
            try:
                retrieval = api.retrieve(query, lang=lang, top_k=retrieve_k)
                st.caption(f"Backend: {retrieval.get('backend')}")
                ui.render_chunks(retrieval.get("results", []), lang=lang)
            except Exception as exc:
                st.error(str(exc))

ui.footer()
