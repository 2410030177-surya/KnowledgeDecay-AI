"""Simple Streamlit tab for Phase 10 Knowledge Graph and BFS Change Impact Analysis."""

from datetime import date
from typing import Any

import networkx as nx
import streamlit as st

from config.settings import Settings
from src.db.repository import DocumentRepository
from src.embeddings.vector_store import FaissVectorStore
from src.graph.knowledge_graph import (
    ALL_RELATIONSHIP_TYPES,
    ImpactedDocumentItem,
    KnowledgeGraphService,
)
from ui.pages_search import _get_lazy_embedder

_EDGE_COLORS: dict[str, str] = {
    "supersedes": "#2563EB",
    "references": "#0D9488",
    "outdated_against": "#D97706",
    "contradicts": "#DC2626",
    "duplicates": "#7C3AED",
    "related_to": "#6B7280",
}

_NODE_COLORS: dict[str, str] = {
    "active_dated": "#16A34A",
    "active_undated": "#65A30D",
    "active_but_superseded": "#EA580C",
    "historical_preserved": "#64748B",
    "unapproved_draft": "#9333EA",
    "future_effective": "#0284C7",
}


def _build_plotly_graph(
    graph: nx.MultiDiGraph,
    selected_types: list[str],
    max_nodes: int,
    highlight_doc_id: str | None = None,
) -> tuple[Any, int]:
    """Build a legible Plotly MultiDiGraph visualization with relationship legend."""
    import plotly.graph_objects as go
    node_ids = list(graph.nodes())
    if len(node_ids) > max_nodes:
        # Prioritize nodes with highest degree (plus highlighted doc) when truncating dense graphs.
        ranked = sorted(node_ids, key=lambda nid: graph.degree(nid), reverse=True)[:max_nodes]
        if highlight_doc_id and highlight_doc_id in graph and highlight_doc_id not in ranked:
            ranked[-1] = highlight_doc_id
        subgraph = graph.subgraph(ranked).copy()
    else:
        subgraph = graph

    pos = nx.spring_layout(subgraph, seed=42, k=0.9 / max(1, subgraph.number_of_nodes() ** 0.35))
    fig = go.Figure()

    # Add one legend trace per visible relationship type.
    for rel_type in ALL_RELATIONSHIP_TYPES:
        if rel_type not in selected_types:
            continue
        edges_of_type = [
            (u, v, data)
            for u, v, _, data in subgraph.edges(keys=True, data=True)
            if data.get("relationship_type") == rel_type
        ]
        if not edges_of_type:
            continue

        x_coords: list[float | None] = []
        y_coords: list[float | None] = []
        for u, v, _ in edges_of_type:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            x_coords.extend([x0, x1, None])
            y_coords.extend([y0, y1, None])

        dash = "dot" if rel_type == "related_to" else "solid"
        fig.add_trace(
            go.Scatter(
                x=x_coords,
                y=y_coords,
                mode="lines",
                name=f"{rel_type} ({len(edges_of_type)})",
                line={"width": 2.0 if rel_type != "related_to" else 1.3, "color": _EDGE_COLORS[rel_type], "dash": dash},
                hoverinfo="none",
            )
        )

    # Add directed arrowheads cleanly when edge count is modest so graph stays uncluttered.
    annotations = []
    visible_edges = [
        (u, v, data)
        for u, v, _, data in subgraph.edges(keys=True, data=True)
        if data.get("relationship_type") in selected_types
    ]
    if len(visible_edges) <= 35:
        for u, v, data in visible_edges:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            annotations.append(
                {
                    "ax": x0,
                    "ay": y0,
                    "x": x1,
                    "y": y1,
                    "xref": "x",
                    "yref": "y",
                    "axref": "x",
                    "ayref": "y",
                    "showarrow": True,
                    "arrowhead": 2,
                    "arrowsize": 1.1,
                    "arrowwidth": 1.2,
                    "arrowcolor": _EDGE_COLORS.get(data["relationship_type"], "#6B7280"),
                    "standoff": 14,
                    "startstandoff": 10,
                }
            )

    node_x, node_y, node_text, hover_text, marker_colors, marker_sizes = [], [], [], [], [], []
    for nid, data in subgraph.nodes(data=True):
        x, y = pos[nid]
        node_x.append(x)
        node_y.append(y)
        short_title = data["title"] if len(data["title"]) <= 24 else f"{data['title'][:21]}..."
        node_text.append(f"{nid}<br>{short_title}")
        hover_text.append(
            f"<b>{data['title']}</b> ({nid})<br>"
            f"Category: {data['category']} | Version: v{data['version']}<br>"
            f"Status: {data['approval_status']} ({data['lifecycle_status']})<br>"
            f"Scope: {data['applicable_scope']}<br>"
            f"Authority: {data['source_authority']} (Tier {data['authority_tier']})<br>"
            f"Effective: {data['effective_period']}"
        )
        marker_colors.append(_NODE_COLORS.get(data["lifecycle_status"], "#4B5563"))
        marker_sizes.append(24 if nid == highlight_doc_id else 17)

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            name="Documents",
            text=node_text,
            textposition="top center",
            hovertemplate="%{customdata}<extra></extra>",
            customdata=hover_text,
            marker={
                "size": marker_sizes,
                "color": marker_colors,
                "line": {"width": 2, "color": "#FFFFFF"},
            },
        )
    )

    fig.update_layout(
        height=470,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E5ECF6"},
        showlegend=True,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        annotations=annotations,
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
    )
    return fig, subgraph.number_of_nodes()


def _render_impact_items(items: list[ImpactedDocumentItem], title: str, empty_note: str) -> None:
    st.markdown(f"#### {title}")
    if not items:
        st.caption(empty_note)
        return
    for item in items:
        path_str = " -> ".join(item.path_nodes)
        edges_str = ", ".join(item.path_edge_types)
        badge = "ADVISORY" if item.advisory_only else "REVIEW"
        header = (
            f"[{badge} | Depth {item.impact_depth} | {item.edge_provenance}] {item.title} (`{item.doc_id}`) "
            f"— via `{edges_str}`"
        )
        with st.expander(header, expanded=not item.advisory_only and item.impact_depth == 1):
            st.caption(
                f"v{item.version} | Status: `{item.approval_status}` ({item.lifecycle_status}) | "
                f"Scope: `{item.applicable_scope}` | Effective: `{item.effective_period}` | "
                f"Authority: {item.source_authority} | Provenance: `{item.edge_provenance}` (`{item.review_status}`)"
            )
            st.markdown(f"**Path:** `{path_str}` (`{edges_str}`)")
            st.info(item.review_reason)


def render_knowledge_graph_tab(settings: Settings, repository: DocumentRepository) -> None:
    """Render NetworkX document knowledge graph controls and BFS change impact analysis."""
    st.subheader("Knowledge Graph & Change Impact Analysis")
    st.info(
        "Builds a directed NetworkX MultiDiGraph from SQLite metadata (`explicit_metadata`), "
        "auto-extracted references and contradiction/duplicate/outdated findings (`machine_detected`), "
        "and bounded FAISS cosine similarity links (`inferred_similarity`). "
        "Machine-detected and similarity-inferred edges are not human-confirmed facts and require review."
    )

    docs = repository.list_documents()
    if not docs:
        st.warning("No documents uploaded yet. Upload and index documents to build the knowledge graph.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ref_date = st.date_input("Reference Date", value=date.today(), key="kg_ref_date")
    with c2:
        sim_thresh = st.slider(
            "Semantic Similarity (related_to)",
            min_value=0.50,
            max_value=0.95,
            value=settings.graph_related_min_similarity,
            step=0.05,
            key="kg_sim_thresh",
        )
    with c3:
        max_vis_nodes = st.slider(
            "Max Visualization Nodes",
            min_value=10,
            max_value=100,
            value=settings.graph_max_visual_nodes,
            step=5,
            key="kg_max_nodes",
        )
    with c4:
        selected_rel_types = st.multiselect(
            "Visible Relationship Types",
            options=list(ALL_RELATIONSHIP_TYPES),
            default=list(ALL_RELATIONSHIP_TYPES),
            key="kg_rel_filter",
        )

    embedder = _get_lazy_embedder(
        model_id=settings.embedding_model_id,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
        query_instruction=settings.embedding_query_instruction,
    )
    vector_store = FaissVectorStore(settings=settings, repository=repository, embedder=embedder)
    kg_service = KnowledgeGraphService(settings=settings, repository=repository, vector_store=vector_store)

    refresh_clicked = st.button("Build / Refresh Graph", type="primary", key="kg_build_btn")
    if refresh_clicked or "last_kg_build" not in st.session_state:
        with st.spinner("Building NetworkX knowledge graph from SQLite and FAISS..."):
            build_res = kg_service.build_graph(
                reference_date=ref_date,
                related_min_similarity=sim_thresh,
                include_similarity_edges=True,
            )
        st.session_state["last_kg_build"] = build_res
    else:
        build_res = st.session_state["last_kg_build"]

    if build_res.status == "error":
        st.error(build_res.message)
        return
    if build_res.status == "empty":
        st.warning(build_res.message)
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Document Nodes", build_res.node_count)
    m2.metric("Total Edges", build_res.edge_count)
    m3.metric(
        "Explicit / Machine / Inferred",
        f"{build_res.explicit_metadata_edge_count} / {build_res.machine_detected_edge_count} / {build_res.inferred_similarity_edge_count}",
    )
    m4.metric("Graph Build Time", f"{build_res.build_seconds * 1000:.1f} ms")
    st.caption(f"Human-confirmed finding edges: {build_res.human_confirmed_edge_count} (requires explicit SQLite human review).")

    for note in build_res.consistency_notes:
        st.caption(f"Consistency Note: {note}")

    doc_labels = {f"{d['doc_id']} — {d['title']} (v{d['version']})": d["doc_id"] for d in docs}
    col_a, col_b = st.columns([3, 1])
    with col_a:
        chosen_doc_label = st.selectbox(
            "Select Changed / Replaced Document",
            list(doc_labels.keys()),
            key="kg_target_doc",
        )
        target_doc_id = doc_labels[chosen_doc_label]
    with col_b:
        max_depth = st.slider(
            "Max Traversal Depth (BFS)",
            min_value=1,
            max_value=5,
            value=settings.graph_default_max_depth,
            key="kg_max_depth",
        )

    fig, shown_nodes = _build_plotly_graph(
        build_res.graph,
        selected_types=selected_rel_types or list(ALL_RELATIONSHIP_TYPES),
        max_nodes=max_vis_nodes,
        highlight_doc_id=target_doc_id,
    )
    if shown_nodes < build_res.node_count:
        st.caption(f"Showing top {shown_nodes} connected document nodes out of {build_res.node_count}.")
    st.plotly_chart(fig, use_container_width=True)

    if st.button("Analyze Impact", type="primary", key="kg_analyze_btn"):
        impact = kg_service.analyze_impact(
            graph=build_res.graph,
            target_doc_id=target_doc_id,
            reference_date=ref_date,
            max_depth=max_depth,
        )
        st.session_state["last_kg_impact"] = impact

    impact = st.session_state.get("last_kg_impact")
    if impact is None:
        st.caption("Select a document and click **Analyze Impact** to run directed BFS impact analysis.")
        return

    if impact.status != "success":
        st.warning(impact.message)
        return

    if impact.source_lifecycle_warning:
        st.warning(impact.source_lifecycle_warning)

    i1, i2, i3, i4 = st.columns(4)
    i1.metric("Direct Review (Depth 1)", len(impact.directly_affected))
    i2.metric("Indirect Candidates (Depth 2+)", len(impact.indirectly_affected))
    i3.metric("Potential Similarity Reviews", len(impact.potential_inferred))
    i4.metric("BFS Traversal Time", f"{impact.traversal_seconds * 1000:.2f} ms")

    _render_impact_items(
        impact.directly_affected,
        "Directly Affected Documents (Depth 1 — Explicit Metadata & Machine-Detected Links)",
        "No directly impacted explicit metadata or machine-detected review candidates.",
    )
    _render_impact_items(
        impact.indirectly_affected,
        f"Indirectly Affected Candidates (Depth 2..{impact.max_depth} — Requires Human Review)",
        "No indirectly impacted documents within the selected traversal depth.",
    )
    _render_impact_items(
        impact.potential_inferred,
        "Potential Impacts Inferred via Semantic Similarity (Requires Human Review)",
        "No additional similarity-inferred review candidates.",
    )

    if impact.preserved_historical_notes or impact.preserved_scope_exceptions:
        with st.expander("Preserved Historical Policies & Scope Exceptions", expanded=False):
            for msg in impact.preserved_historical_notes:
                st.markdown(f"- {msg}")
            for msg in impact.preserved_scope_exceptions:
                st.markdown(f"- {msg}")
