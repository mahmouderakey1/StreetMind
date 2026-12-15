from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api_client as api
import ui

ui.configure_page("Final Look Gallery")
ui.backend_status_sidebar(api)
ui.require_backend(api)
ui.page_header(
    "Final Look Gallery",
    "Curated V3 detections across dual-domain fusion, asphalt defects, street hazards and clean-road controls.",
)

try:
    gallery_data = api.gallery()
except Exception as exc:
    st.error(str(exc))
    st.stop()

items = gallery_data.get("items", [])
if not items:
    st.info("The gallery is empty.")
    st.stop()

frame = pd.DataFrame(items)
statuses = sorted({str(value) for value in frame.get("status", []).dropna().unique()})
categories = sorted({str(value) for value in frame.get("category", []).dropna().unique()})

ui.section_label("Contact sheet")
sheet_cols = st.columns([3, 1])
with sheet_cols[1]:
    if st.button("Regenerate 4x4 sheet", key="sm_sheet_refresh"):
        try:
            api.contact_sheet(refresh=True)
            st.session_state["sm_sheet_stamp"] = time.time()
        except Exception as exc:
            st.error(str(exc))
    st.caption("16 curated tiles in a 4 by 4 contact sheet.")
try:
    sheet = api.contact_sheet(refresh=False)
    stamp = int(st.session_state.get("sm_sheet_stamp", 0))
    sheet_url = api.media_url(sheet.get("url"))
    if sheet_url:
        st.image(f"{sheet_url}?v={stamp}" if stamp else sheet_url, use_container_width=True)
except Exception as exc:
    st.warning(f"Contact sheet unavailable: {exc}")

ui.section_label("Filters")
filter_cols = st.columns(4)
with filter_cols[0]:
    category = st.selectbox("Category", ["All categories"] + categories, key="sm_gallery_category")
with filter_cols[1]:
    selected_statuses = st.multiselect("Status", statuses, default=statuses, key="sm_gallery_status")
with filter_cols[2]:
    max_health = float(frame.get("health", pd.Series([100.0])).max())
    min_health = st.slider("Minimum health", 0.0, 100.0, 0.0, 1.0, key="sm_gallery_health")
with filter_cols[3]:
    only_available = st.checkbox("Only tiles with source images", value=False, key="sm_gallery_available")

filtered = frame.copy()
if category != "All categories":
    filtered = filtered[filtered["category"] == category]
if selected_statuses:
    filtered = filtered[filtered["status"].isin(selected_statuses)]
filtered = filtered[filtered["health"].astype(float) >= min_health]
if only_available:
    filtered = filtered[filtered["image_available"] == True]

st.caption(f"Showing {len(filtered)} of {len(items)} tiles.")

ui.section_label("Gallery tiles")
if filtered.empty:
    st.info("No tiles match the current filters.")
else:
    records = filtered.to_dict("records")
    for start in range(0, len(records), 4):
        row = records[start:start + 4]
        cols = st.columns(len(row))
        for col, item in zip(cols, row):
            with col:
                with st.container(border=True):
                    url = api.media_url(item.get("url"))
                    if url:
                        st.image(url, use_container_width=True)
                    else:
                        st.markdown(
                            f"<div class='sm-card'><div style='font-size:1.4rem;font-weight:700;'>"
                            f"{item.get('category', '')}</div>"
                            f"<div style='color:#93A5B8;'>{item.get('image', '')}</div></div>",
                            unsafe_allow_html=True,
                        )
                    st.markdown(
                        ui.status_badge(str(item.get("status", "")), lang="en"),
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"**{item.get('category', '')}**")
                    st.caption(str(item.get("image", "")))
                    st.markdown(
                        ui.chips(
                            [
                                f"health {float(item.get('health', 0)):.1f}",
                                f"damaged {float(item.get('damaged_pct', 0)):.2f}%",
                                f"asphalt {item.get('asphalt', 0)}",
                                f"hazards {item.get('hazards', 0)}",
                                f"{float(item.get('latency_ms', 0)):.0f} ms",
                            ]
                        ),
                        unsafe_allow_html=True,
                    )

ui.section_label("Tile detail")
labels = [
    f"#{int(item.get('index', 0)):02d} · {item.get('category', '')} · {item.get('image', '')}"
    for item in items
]
choice = st.selectbox("Select a tile", labels, key="sm_gallery_detail")
selected = items[labels.index(choice)]
detail_cols = st.columns([1, 1.1])
with detail_cols[0]:
    url = api.media_url(selected.get("url"))
    if url:
        st.image(url, use_container_width=True)
    else:
        st.markdown(ui.status_badge(str(selected.get("status", ""))), unsafe_allow_html=True)
with detail_cols[1]:
    st.markdown(f"### {selected.get('category', '')}")
    st.markdown(ui.status_badge(str(selected.get("status", ""))), unsafe_allow_html=True)
    ui.metric_grid(
        [
            {"label": "Health", "value": f"{float(selected.get('health', 0)):.1f}"},
            {"label": "Damaged Asphalt", "value": f"{float(selected.get('damaged_pct', 0)):.2f}%"},
            {"label": "Asphalt Defects", "value": str(selected.get("asphalt", 0))},
            {"label": "Street Hazards", "value": str(selected.get("hazards", 0))},
            {"label": "Open Vocabulary", "value": str(selected.get("ov", 0))},
            {"label": "Conflicts Resolved", "value": str(selected.get("resolved", 0))},
            {"label": "Remaining Overlaps", "value": str(selected.get("overlaps", 0))},
            {"label": "Latency", "value": f"{float(selected.get('latency_ms', 0)):.0f} ms"},
        ],
        columns=4,
    )
    with st.expander("Raw tile metadata"):
        st.json(selected)

ui.footer()
