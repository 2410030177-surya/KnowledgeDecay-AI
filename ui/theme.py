"""Enterprise dark-navy visual theme, semantic badges, and shared navigation helpers."""

from __future__ import annotations

import html

import streamlit as st

NAV_PAGES: tuple[str, ...] = (
    "Knowledge Health Dashboard",
    "Document Management",
    "Semantic Search",
    "Basic RAG",
    "Advanced Temporal RAG",
    "Contradiction Detection",
    "Duplicate & Outdated Detection",
    "Knowledge Graph & Change Impact",
    "AI Corrections & Human Review",
    "Local AI & System Status",
)


def navigate_to_page(page_name: str) -> None:
    """Callback helper allowing dashboard actions to jump cleanly to any section."""
    if page_name in NAV_PAGES:
        st.session_state["kd_nav_page"] = page_name


def inject_enterprise_styles() -> None:
    """Apply clean, minimal local CSS for accessible enterprise dark-navy contrast (no CDNs)."""
    st.markdown(
        """
        <style>
        [data-testid="stMetric"] {
            background-color: #111B2E;
            border: 1px solid #1E3050;
            border-radius: 10px;
            padding: 12px 14px;
        }
        [data-testid="stMetricLabel"] {
            color: #9FB3D1;
        }
        [data-testid="stMetricValue"] {
            color: #F1F5FB;
        }
        .kd-hero-card {
            background-color: #111B2E;
            border: 1px solid #243B61;
            border-left: 5px solid #3B82F6;
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 14px;
        }
        .kd-brand-bar {
            background-color: #0F1A2E;
            border: 1px solid #1E3050;
            border-radius: 10px;
            padding: 14px 18px;
            margin-bottom: 14px;
        }
        .kd-pill {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 6px;
        }
        .kd-pill-blue { background-color: #1D4ED8; color: #EFF6FF; }
        .kd-pill-green { background-color: #065F46; color: #ECFDF5; }
        .kd-pill-amber { background-color: #92400E; color: #FFFBEB; }
        .kd-pill-red { background-color: #991B1B; color: #FEF2F2; }
        .kd-pill-slate { background-color: #334155; color: #F1F5F9; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def status_pill_html(label: str, tone: str = "slate") -> str:
    """Return an HTML status badge using safe escaped label text."""
    safe_tone = tone if tone in ("blue", "green", "amber", "red", "slate") else "slate"
    return f'<span class="kd-pill kd-pill-{safe_tone}">{html.escape(label)}</span>'


def render_app_header(active_page: str) -> None:
    """Render consistent KnowledgeDecay AI branding banner at the top of each workspace page."""
    safe_page = html.escape(active_page)
    st.markdown(
        f"""
        <div class="kd-brand-bar">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <div style="font-size:1.35rem; font-weight:700; color:#F8FAFC;">
                        KnowledgeDecay AI
                    </div>
                    <div style="font-size:0.88rem; color:#94A3B8;">
                        Enterprise Document Governance, Temporal RAG, Change Impact &amp; Human-in-the-Loop Audit | Active View: <strong style="color:#60A5FA;">{safe_page}</strong>
                    </div>
                </div>
                <div>
                    <span class="kd-pill kd-pill-blue">Local C-Drive Processing</span>
                    <span class="kd-pill kd-pill-slate">Originals Read-Only</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
