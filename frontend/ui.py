from __future__ import annotations

from html import escape
from typing import Any, Dict, Iterable, List, Optional, Sequence

import streamlit as st

STATUS_COLORS = {
    "CLEAR_GOOD": "#22A055",
    "MINOR_ADVISORY": "#D79B14",
    "MODERATE_WARNING": "#E66919",
    "RED_FLAG_CRITICAL": "#D2232D",
}

STATUS_LABELS = {
    "CLEAR_GOOD": "Clear / Good",
    "MINOR_ADVISORY": "Minor Advisory",
    "MODERATE_WARNING": "Moderate Warning",
    "RED_FLAG_CRITICAL": "Red Flag / Critical",
}

CSS = """
<style>
:root {
    --sm-bg: #0B0F14;
    --sm-panel: #121821;
    --sm-panel-2: #0E141C;
    --sm-border: #22303F;
    --sm-text: #E6ECF3;
    --sm-muted: #93A5B8;
    --sm-accent: #00C8E6;
    --sm-accent-2: #FF9B00;
    --sm-danger: #FF4D5E;
}
.stApp {
    background: radial-gradient(circle at 12% 0%, #10202B 0%, #0B0F14 42%, #080B10 100%);
    color: var(--sm-text);
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D141C 0%, #0A0F15 100%);
    border-right: 1px solid var(--sm-border);
}
h1, h2, h3, h4 { color: #F2F6FA !important; letter-spacing: 0.2px; }
p, label, span, div { color: var(--sm-text); }
a { color: var(--sm-accent) !important; }
.sm-header {
    border: 1px solid var(--sm-border);
    border-left: 4px solid var(--sm-accent);
    background: linear-gradient(90deg, rgba(0,200,230,0.09) 0%, rgba(18,24,33,0.85) 55%);
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 18px;
}
.sm-header .title { font-size: 1.55rem; font-weight: 700; color: #F2F6FA; }
.sm-header .subtitle { font-size: 0.92rem; color: var(--sm-muted); margin-top: 4px; }
.sm-card {
    background: var(--sm-panel);
    border: 1px solid var(--sm-border);
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 12px;
}
.sm-metric {
    background: linear-gradient(160deg, #141C26 0%, #0E141C 100%);
    border: 1px solid var(--sm-border);
    border-radius: 10px;
    padding: 14px 16px;
    min-height: 92px;
    overflow: hidden;
    box-sizing: border-box;
}
.sm-metric .label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: var(--sm-muted);
    overflow-wrap: anywhere;
    word-break: break-word;
}
.sm-metric .value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #F2F6FA;
    margin-top: 4px;
    line-height: 1.2;
    overflow-wrap: anywhere;
    word-break: break-word;
}
.sm-metric .value.compact {
    font-size: 1.02rem;
    line-height: 1.3;
}
.sm-metric .sub {
    font-size: 0.78rem;
    color: var(--sm-muted);
    margin-top: 2px;
    overflow-wrap: anywhere;
    word-break: break-word;
}
.sm-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.4px;
    color: #0B0F14;
}
.sm-chip {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 6px;
    font-size: 0.74rem;
    border: 1px solid var(--sm-border);
    color: var(--sm-muted);
    margin-right: 6px;
    margin-bottom: 6px;
}
.sm-section {
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: var(--sm-accent);
    border-bottom: 1px solid var(--sm-border);
    padding-bottom: 6px;
    margin: 18px 0 10px 0;
}
.sm-cite { color: var(--sm-accent); font-weight: 600; }
.stButton > button {
    background: linear-gradient(90deg, #00A9C4 0%, #00C8E6 100%);
    color: #05121A;
    border: none;
    border-radius: 8px;
    font-weight: 700;
    padding: 0.5rem 1.1rem;
}
.stButton > button:hover { filter: brightness(1.08); color: #05121A; }
.stDownloadButton > button {
    background: #1A2431; color: var(--sm-text); border: 1px solid var(--sm-border); border-radius: 8px;
}
div[data-testid="stMetricValue"] { color: #F2F6FA; }
div[data-testid="stMetricLabel"] { color: var(--sm-muted); }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--sm-border); }
.stTabs [data-baseweb="tab"] { background: #0F151D; border-radius: 8px 8px 0 0; color: var(--sm-muted); padding: 8px 16px; }
.stTabs [aria-selected="true"] { background: #16202B !important; color: var(--sm-accent) !important; }
.stExpander { border: 1px solid var(--sm-border); border-radius: 8px; }
div[data-testid="stDataFrame"] { border: 1px solid var(--sm-border); border-radius: 8px; }
.stAlert { border-radius: 8px; }
.sm-footer { color: var(--sm-muted); font-size: 0.78rem; margin-top: 26px; border-top: 1px solid var(--sm-border); padding-top: 10px; }
code { color: #7FE7F5 !important; }
</style>
"""


def configure_page(title: str, layout: str = "wide") -> None:
    st.set_page_config(
        page_title=f"{title} | StreetMind",
        page_icon=None,
        layout=layout,
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='sm-header'><div class='title'>{escape(title)}</div>"
        f"<div class='subtitle'>{escape(subtitle)}</div></div>",
        unsafe_allow_html=True,
    )


def section_label(text: str) -> None:
    st.markdown(f"<div class='sm-section'>{escape(text)}</div>", unsafe_allow_html=True)


def status_badge(status: str, lang: str = "en") -> str:
    label = STATUS_LABELS.get(status, status)
    if lang == "ar":
        from_ar = {
            "CLEAR_GOOD": "سليم / جيد",
            "MINOR_ADVISORY": "تنبيه بسيط",
            "MODERATE_WARNING": "تحذير متوسط",
            "RED_FLAG_CRITICAL": "خطر حرج",
        }
        label = from_ar.get(status, label)
    color = STATUS_COLORS.get(status, "#6B7A8C")
    return (
        f"<span class='sm-badge' style='background:{color};'>"
        f"{escape(label.replace('_', ' ').upper())}</span>"
    )


def chips(items: Iterable[str]) -> str:
    return "".join(f"<span class='sm-chip'>{escape(str(item))}</span>" for item in items)


def safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def metric_card(label: str, value: str, sub: Optional[str] = None) -> str:
    val_text = str(value)
    value_cls = "value compact" if len(val_text) > 10 else "value"
    sub_html = f"<div class='sub'>{escape(sub)}</div>" if sub else ""
    return (
        f"<div class='sm-metric'><div class='label'>{escape(label)}</div>"
        f"<div class='{value_cls}'>{escape(val_text)}</div>{sub_html}</div>"
    )


def metric_grid(items: Sequence[Dict[str, str]], columns: int = 4) -> None:
    if not items:
        return
    for start in range(0, len(items), columns):
        row = items[start:start + columns]
        cols = st.columns(len(row))
        for col, item in zip(cols, row):
            with col:
                st.markdown(
                    metric_card(item.get("label", ""), item.get("value", ""), item.get("sub")),
                    unsafe_allow_html=True,
                )


def card(html_body: str) -> None:
    st.markdown(f"<div class='sm-card'>{html_body}</div>", unsafe_allow_html=True)


def language_toggle(key: str, default: str = "en") -> str:
    options = {"English": "en", "العربية": "ar"}
    labels = list(options.keys())
    default_label = labels[1] if default == "ar" else labels[0]
    choice = st.radio(
        "Answer language",
        labels,
        index=labels.index(default_label),
        horizontal=True,
        key=key,
        label_visibility="collapsed",
    )
    return options[choice]


def backend_status_sidebar(client_module) -> Optional[Dict[str, Any]]:
    st.sidebar.markdown("### System")
    try:
        health = client_module.health()
    except Exception as exc:
        st.sidebar.error("Backend offline")
        st.sidebar.caption(str(exc)[:260])
        return None
    st.sidebar.success("Backend online")
    st.sidebar.markdown(
        f"Device: `{health.get('device', 'unknown')}`  \n"
        f"Models ready: `{health.get('models_ready')}`  \n"
        f"Simulation: `{health.get('simulation_allowed')}`  \n"
        f"KB chunks: `{health.get('knowledge_chunks', 0)}`  \n"
        f"Gemini: `{'configured' if health.get('gemini_configured') else 'fallback'}`"
    )
    st.sidebar.caption(f"API: {client_module.API_URL}")
    return health


def require_backend(client_module) -> Dict[str, Any]:
    try:
        return client_module.health()
    except Exception as exc:
        st.error(str(exc))
        st.info(
            "Start the API with run_backend.bat (or `uvicorn backend.main:app --host 127.0.0.1 --port 8000`) "
            "and confirm STREETMIND_API_URL in .env."
        )
        st.stop()


def render_chunks(chunks: Sequence[Dict[str, Any]], lang: str = "en") -> None:
    if not chunks:
        st.info("No retrieved knowledge-base chunks.")
        return
    for chunk in chunks:
        rank = chunk.get("rank") or chunk.get("dense_rank") or chunk.get("bm25_rank") or "-"
        title = chunk.get("title") or chunk.get("chunk_id")
        header = f"[{chunk.get('chunk_id')}] {title}"
        with st.expander(header, expanded=False):
            st.markdown(
                chips(
                    [
                        str(chunk.get("category", "")),
                        f"rrf {chunk.get('rrf_score', 0):.5f}",
                        f"dense rank {chunk.get('dense_rank')}",
                        f"bm25 rank {chunk.get('bm25_rank')}",
                        f"rank {rank}",
                    ]
                ),
                unsafe_allow_html=True,
            )
            source = chunk.get("source_standard")
            if source:
                st.caption(source)
            st.write(chunk.get("content") or chunk.get("content_preview") or "")


def render_grounding(grounding: Dict[str, Any]) -> None:
    if not grounding:
        return
    metric_grid(
        [
            {"label": "Groundedness", "value": f"{safe_float(grounding.get('groundedness_pct'), 0.0):.1f}%"},
            {"label": "Valid Citations", "value": str(len(grounding.get("valid_citations", []) or []))},
            {"label": "Hallucinated", "value": str(grounding.get("hallucinated_count", 0) if grounding.get("hallucinated_count") is not None else 0)},
            {"label": "Entity Coverage", "value": f"{safe_float(grounding.get('entity_coverage'), 0.0) * 100:.0f}%"},
        ],
        columns=4,
    )


def render_report_bundle(bundle: Dict[str, Any], lang: str = "en") -> None:
    report = bundle.get("report", {}) or {}
    st.markdown(f"### {escape(str(report.get('headline', 'Inspection Report')))}")
    st.write(report.get("summary", ""))
    actions = report.get("actions", []) or []
    if actions:
        section_label("Recommended actions")
        for index, action in enumerate(actions, start=1):
            st.markdown(f"**{index}.** {action}")
    citations = report.get("citations", []) or []
    if citations:
        st.markdown(
            "References: " + " ".join(f"<span class='sm-cite'>[{escape(str(c))}]</span>" for c in citations),
            unsafe_allow_html=True,
        )
    metric_grid(
        [
            {"label": "Priority", "value": str(report.get("priority") or "-")},
            {"label": "Backend", "value": str(bundle.get("backend") or "-")},
            {"label": "Generation", "value": f"{safe_float(bundle.get('generation_time_s'), 0.0):.2f}s"},
            {"label": "Retrieval", "value": str(bundle.get("retrieval_backend") or "-")},
        ],
        columns=4,
    )
    if not bundle.get("is_llm") and bundle.get("fallback_reason"):
        st.caption(f"Template fallback reason: {bundle['fallback_reason']}")
    render_grounding(bundle.get("groundedness", {}))
    chunks = bundle.get("retrieved_chunks", [])
    if chunks:
        section_label("Grounded sources")
        render_chunks(chunks, lang=lang)


def footer() -> None:
    st.markdown(
        "<div class='sm-footer'>StreetMind V3 · Hybrid CV inspection + domain-adapted hybrid RAG · "
        "CPU/CUDA auto-detect · academic defense build</div>",
        unsafe_allow_html=True,
    )
