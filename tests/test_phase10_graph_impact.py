"""Phase 10 tests for NetworkX knowledge graph, BFS change impact analysis, and Plotly UI."""

from pathlib import Path

import pytest

from config.settings import Settings
from src.analysis.contradiction_detector import ContradictionDetector
from src.analysis.duplicate_detector import DuplicateDetector
from src.analysis.nli_classifier import LocalNLIClassifier
from src.analysis.outdated_detector import OutdatedDetector
from src.db.repository import DocumentRepository
from src.db.schema import get_connection
from src.embeddings.embedder import LocalEmbedder
from src.embeddings.vector_store import FaissVectorStore
from src.graph.knowledge_graph import KnowledgeGraphService
from src.ingestion.service import IngestionService
from src.ingestion.validators import DocumentMetadataInput
from ui.pages_knowledge_graph import _build_plotly_graph


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        project_root=tmp_path,
        raw_data_dir=tmp_path / "raw",
        processed_data_dir=tmp_path / "processed",
        synthetic_corpus_dir=tmp_path / "synthetic_corpus",
        sqlite_db_path=tmp_path / "processed" / "test_phase10.db",
        faiss_index_path=tmp_path / "processed" / "test_phase10.faiss",
        **overrides,
    )


def _meta(
    doc_id: str,
    title: str,
    category: str = "Policy",
    version: str = "1.0",
    approval_status: str = "Approved",
    source_authority: str = "Corporate Policy Office",
    scope: str = "Standard Retail",
    start_date: str | None = None,
    end_date: str | None = None,
    superseded_doc_id: str | None = None,
) -> DocumentMetadataInput:
    return DocumentMetadataInput(
        doc_id=doc_id,
        title=title,
        category=category,
        version=version,
        approval_status=approval_status,
        source_authority=source_authority,
        applicable_scope=scope,
        effective_start_date=start_date,
        effective_end_date=end_date,
        superseded_doc_id=superseded_doc_id,
    )


@pytest.fixture(scope="module")
def shared_embedder() -> LocalEmbedder:
    embedder = LocalEmbedder(model_id="BAAI/bge-small-en-v1.5", device="cpu", batch_size=16)
    yield embedder
    embedder.unload()


@pytest.fixture(scope="module")
def shared_nli() -> LocalNLIClassifier:
    nli = LocalNLIClassifier(
        model_id="cross-encoder/nli-deberta-v3-small",
        device="cpu",
        batch_size=8,
    )
    yield nli
    nli.unload()


def test_empty_missing_and_circular_multi_path_graph_safety(tmp_path: Path) -> None:
    """Verify empty DB, missing target, cycles, multi-paths, depth limit, and no reverse refs."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    kg = KnowledgeGraphService(settings, repo, vector_store=None)

    empty_build = kg.build_graph(reference_date="2026-02-15")
    assert empty_build.status == "empty"
    assert kg.analyze_impact(empty_build.graph, "DOC-NONE", "2026-02-15").status == "empty"

    # Build a cyclic + diamond dependency graph without any FAISS index (additional policy topic: Leave).
    svc = IngestionService(settings, repo)
    svc.ingest_bytes(
        "leave_core.txt",
        b"1. Leave\nFull-time staff receive 20 days of annual paid leave per calendar year.",
        _meta("DOC-CORE", "Core Leave Policy", scope="Global", start_date="2025-01-01"),
    )
    svc.ingest_bytes(
        "leave_handbook.txt",
        b"1. Handbook\nSee Core Leave Policy (DOC-CORE) and HR Ops Guide (DOC-OPS) for leave booking steps.",
        _meta("DOC-HB", "Staff Leave Handbook", category="SOP", scope="Global", start_date="2025-01-01"),
    )
    svc.ingest_bytes(
        "leave_ops.txt",
        b"1. Operations\nRefer to Core Leave Policy and Staff Leave Handbook (DOC-HB) before approving leave.",
        _meta("DOC-OPS", "HR Ops Guide", category="SOP", scope="Global", start_date="2025-01-01"),
    )
    svc.ingest_bytes(
        "leave_portal.txt",
        b"1. Portal\nPortal FAQ mirrors rules defined in Staff Leave Handbook and HR Ops Guide.",
        _meta("DOC-PORTAL", "Self-Service Portal Guide", category="Other", scope="Global", start_date="2025-01-01"),
    )

    build = kg.build_graph(reference_date="2026-02-15", include_similarity_edges=False)
    assert build.status == "success"
    assert build.node_count == 4
    # Confirm cycle DOC-HB <-> DOC-OPS + diamond DOC-PORTAL -> (DOC-HB, DOC-OPS) -> DOC-CORE
    assert build.graph.has_edge("DOC-HB", "DOC-CORE", key="references")
    assert build.graph.has_edge("DOC-OPS", "DOC-CORE", key="references")
    assert build.graph.has_edge("DOC-HB", "DOC-OPS", key="references")
    assert build.graph.has_edge("DOC-OPS", "DOC-HB", key="references")

    # Depth 1 from DOC-CORE -> only DOC-HB and DOC-OPS (DOC-PORTAL excluded at depth 1).
    imp_d1 = kg.analyze_impact(build.graph, "DOC-CORE", "2026-02-15", max_depth=1)
    assert imp_d1.status == "success"
    assert {i.doc_id for i in imp_d1.directly_affected} == {"DOC-HB", "DOC-OPS"}
    assert imp_d1.indirectly_affected == []

    # Depth 2 from DOC-CORE -> DOC-PORTAL appears ONCE despite two diamond paths!
    imp_d2 = kg.analyze_impact(build.graph, "DOC-CORE", "2026-02-15", max_depth=2)
    indirect_ids = [i.doc_id for i in imp_d2.indirectly_affected]
    assert indirect_ids == ["DOC-PORTAL"]
    assert imp_d2.indirectly_affected[0].impact_depth == 2

    # Respect direction: changing leaf DOC-PORTAL must NOT back-propagate to mark DOC-CORE as affected.
    imp_leaf = kg.analyze_impact(build.graph, "DOC-PORTAL", "2026-02-15", max_depth=3)
    assert imp_leaf.directly_affected == []
    assert imp_leaf.indirectly_affected == []

    assert kg.analyze_impact(build.graph, "DOC-UNKNOWN", "2026-02-15").status == "not_found"


def test_live_full_refund_dependency_graph_and_consistency(
    tmp_path: Path, shared_embedder: LocalEmbedder, shared_nli: LocalNLIClassifier
) -> None:
    """Verify full 10-doc refund scenario, BFS depth, findings edges, similarity guards, and stale cleanup."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    svc = IngestionService(settings, repo)

    # 1. Historical 30-day refund policy (2025)
    svc.ingest_bytes(
        "hist_30.txt",
        b"1. Refunds\nCustomers may return unopened retail items for a full refund within 30 days of purchase.",
        _meta(
            "DOC-HIST-30",
            "Retail Refund Policy 2025",
            category="Finance",
            version="1.0",
            source_authority="Finance Department",
            scope="Standard Retail",
            start_date="2025-01-01",
            end_date="2025-12-31",
        ),
    )
    # 2. Approved replacement 7-day refund policy (2026+, supersedes DOC-HIST-30)
    svc.ingest_bytes(
        "repl_7.txt",
        b"1. Refunds\nCustomers may return unopened retail items for a full refund within 7 days of purchase.",
        _meta(
            "DOC-REPL-7",
            "Retail Refund Policy 2026",
            category="Policy",
            version="2.0",
            source_authority="Corporate Policy Office",
            scope="Standard Retail",
            start_date="2026-01-01",
            superseded_doc_id="DOC-HIST-30",
        ),
    )
    # 3. Active FAQ still containing the old 30-day rule
    svc.ingest_bytes(
        "faq_old.txt",
        b"1. Return FAQ\nCustomers are eligible for a full refund on retail purchases within 30 days of purchase.",
        _meta(
            "DOC-FAQ-OLD",
            "Customer Refund FAQ",
            category="Other",
            version="1.2",
            source_authority="Customer Support FAQ",
            scope="Standard Retail",
            start_date="2025-03-01",
        ),
    )
    # 4. Customer support manual referencing the FAQ (depth 2 indirect via DOC-FAQ-OLD)
    svc.ingest_bytes(
        "support_manual.txt",
        b"1. Agent Scripts\nSupport agents must follow the Customer Refund FAQ when approving ticket returns.",
        _meta(
            "DOC-MANUAL",
            "Customer Support Manual",
            category="SOP",
            version="1.0",
            source_authority="Support Operations",
            scope="Standard Retail",
            start_date="2025-04-01",
        ),
    )
    # 5. Employee training guide referencing the replacement policy (depth 1 direct)
    svc.ingest_bytes(
        "training_guide.txt",
        b"1. Return Module\nAll store associates must study the Retail Refund Policy 2026 before checkout shifts.",
        _meta(
            "DOC-TRAIN",
            "Employee Training Guide",
            category="SOP",
            version="1.0",
            source_authority="HR Training",
            scope="Standard Retail",
            start_date="2026-01-05",
        ),
    )
    # 6. Onboarding guide referencing the training guide (depth 2 indirect via DOC-TRAIN)
    svc.ingest_bytes(
        "onboarding_guide.txt",
        b"1. Week One Checklist\nNew hires must complete the Employee Training Guide within their first five days.",
        _meta(
            "DOC-ONBOARD",
            "New Hire Onboarding Guide",
            category="HR",
            version="1.0",
            source_authority="HR Department",
            scope="Standard Retail",
            start_date="2026-01-10",
        ),
    )
    # 7. Unapproved draft policy (semantic clone / draft proposal)
    svc.ingest_bytes(
        "draft_14.txt",
        b"1. Refund Draft\nProposed update: Customers may return unopened retail items for a full refund within 14 days of purchase.",
        _meta(
            "DOC-DRAFT-14",
            "Draft Refund Proposal",
            category="Policy",
            version="3.0-draft",
            approval_status="Draft",
            source_authority="Corporate Policy Office",
            scope="Standard Retail",
            start_date="2026-02-01",
        ),
    )
    # 8. Future-effective policy (effective 2027)
    svc.ingest_bytes(
        "future_2027.txt",
        b"1. Future Refunds\nBeginning next year, retail purchases qualify for a 10-day store credit return window.",
        _meta(
            "DOC-FUTURE-10",
            "Retail Refund Policy 2027",
            category="Policy",
            version="4.0",
            approval_status="Approved",
            source_authority="Executive Board",
            scope="Standard Retail",
            start_date="2027-01-01",
        ),
    )
    # 9. Valid Enterprise Hardware scope exception
    svc.ingest_bytes(
        "ent_excep.txt",
        b"1. Enterprise Refunds\nEnterprise hardware orders may be returned for a full refund within 30 days of purchase.",
        _meta(
            "DOC-EXCEP-ENT",
            "Enterprise Hardware Refund Policy",
            category="Policy",
            version="1.0",
            source_authority="Corporate Policy Office",
            scope="Enterprise Hardware",
            start_date="2025-01-01",
        ),
    )
    # 10. Unrelated IT security document
    svc.ingest_bytes(
        "it_sec.txt",
        b"1. VPN Security\nAll engineers must rotate SSH keys quarterly and enforce hardware token MFA on bastion hosts.",
        _meta(
            "DOC-IT-SEC",
            "Infrastructure SSH Security Standard",
            category="IT Security",
            version="1.0",
            source_authority="IT Security",
            scope="Engineering",
            start_date="2025-01-01",
        ),
    )
    # 11. Duplicate copy of training guide rule (tests duplicates edge cleanly alongside refund corpus)
    svc.ingest_bytes(
        "training_mirror.txt",
        b"1. Floor Checklist\nAll store associates must study the Retail Refund Policy 2026 prior to working checkout.",
        _meta(
            "DOC-TRAIN-DUP",
            "Retail Floor Training Summary",
            category="SOP",
            version="1.0",
            source_authority="Store Operations",
            scope="Standard Retail",
            start_date="2026-01-06",
        ),
    )

    store = FaissVectorStore(settings, repo, shared_embedder)
    assert store.index_pending_documents().status == "success"
    shared_embedder.unload()

    # Populate Phase 7 & 8 findings cleanly at reference_date = 2026-02-15.
    contra_res = ContradictionDetector(settings, repo, store, shared_nli).scan_documents(unload_after_scan=True)
    dup_res = DuplicateDetector(settings, repo, store, shared_nli).scan_documents(unload_after_scan=True)
    out_res = OutdatedDetector(settings, repo, store, shared_nli).scan_documents(
        reference_date="2026-02-15", unload_after_scan=True
    )
    assert contra_res.status in ("success", "up_to_date")
    assert dup_res.status in ("success", "up_to_date")
    assert out_res.status == "success"

    kg = KnowledgeGraphService(settings, repo, store)
    build = kg.build_graph(reference_date="2026-02-15", related_min_similarity=0.72)
    assert build.status == "success"
    assert build.node_count == 11
    assert build.human_confirmed_edge_count == 0
    assert build.explicit_metadata_edge_count == 1
    assert build.machine_detected_edge_count >= 5

    # Verify provenance distinction: supersession vs machine-detected refs/findings vs similarity.
    assert build.graph.has_edge("DOC-REPL-7", "DOC-HIST-30", key="supersedes")
    assert build.graph.edges["DOC-REPL-7", "DOC-HIST-30", "supersedes"]["provenance"] == "explicit_metadata"
    assert build.graph.has_edge("DOC-TRAIN", "DOC-REPL-7", key="references")
    assert build.graph.edges["DOC-TRAIN", "DOC-REPL-7", "references"]["provenance"] == "machine_detected"
    assert build.graph.has_edge("DOC-ONBOARD", "DOC-TRAIN", key="references")
    assert build.graph.has_edge("DOC-MANUAL", "DOC-FAQ-OLD", key="references")
    assert build.graph.has_edge("DOC-FAQ-OLD", "DOC-REPL-7", key="outdated_against")
    assert build.graph.edges["DOC-FAQ-OLD", "DOC-REPL-7", "outdated_against"]["provenance"] == "machine_detected"
    assert build.graph.edges["DOC-FAQ-OLD", "DOC-REPL-7", "outdated_against"]["review_status"] == "pending_review"
    assert build.edge_counts_by_type["contradicts"] >= 1
    assert build.edge_counts_by_type["duplicates"] >= 1
    for u, v, k, d in build.graph.edges(keys=True, data=True):
        if k == "related_to":
            assert d["provenance"] == "inferred_similarity"
        elif k in ("contradicts", "duplicates"):
            assert d["provenance"] == "machine_detected"

    # Ensure unrelated IT Security document has NO confirmed or inferred edge to DOC-REPL-7.
    assert not build.graph.has_edge("DOC-REPL-7", "DOC-IT-SEC")
    assert not build.graph.has_edge("DOC-IT-SEC", "DOC-REPL-7")

    # Analyze BFS impact when DOC-REPL-7 changes (depth 2).
    impact = kg.analyze_impact(build.graph, "DOC-REPL-7", reference_date="2026-02-15", max_depth=2)
    assert impact.status == "success"
    assert impact.source_lifecycle_warning is None

    direct_ids = {i.doc_id for i in impact.directly_affected}
    indirect_ids = {i.doc_id for i in impact.indirectly_affected}
    inferred_ids = {i.doc_id for i in impact.potential_inferred}
    all_flagged_ids = direct_ids | indirect_ids | inferred_ids

    # Direct impacts include Training Guide (references) and Outdated FAQ (outdated_against).
    assert {"DOC-TRAIN", "DOC-FAQ-OLD"}.issubset(direct_ids)
    # Indirect impacts include Onboarding Guide (depth 2) and Support Manual (depth 2 via FAQ) and stay advisory.
    assert {"DOC-ONBOARD", "DOC-MANUAL"}.issubset(indirect_ids)
    by_id_ind = {i.doc_id: i for i in impact.indirectly_affected}
    assert by_id_ind["DOC-ONBOARD"].path_nodes == ["DOC-REPL-7", "DOC-TRAIN", "DOC-ONBOARD"]
    assert by_id_ind["DOC-ONBOARD"].advisory_only is True
    assert by_id_ind["DOC-MANUAL"].path_nodes == ["DOC-REPL-7", "DOC-FAQ-OLD", "DOC-MANUAL"]
    assert by_id_ind["DOC-MANUAL"].advisory_only is True
    # Historical policy, Enterprise Hardware exception, and IT Security are NOT flagged as errors!
    assert "DOC-HIST-30" not in all_flagged_ids
    assert "DOC-EXCEP-ENT" not in all_flagged_ids
    assert "DOC-IT-SEC" not in all_flagged_ids
    assert any("DOC-HIST-30" in note for note in impact.preserved_historical_notes)
    assert any("DOC-EXCEP-ENT" in note for note in impact.preserved_scope_exceptions)

    # Draft & Future policies selected as source produce ONLY advisory impact warnings.
    imp_draft = kg.analyze_impact(build.graph, "DOC-DRAFT-14", reference_date="2026-02-15", max_depth=2)
    assert imp_draft.source_lifecycle_warning is not None
    assert "unapproved" in imp_draft.source_lifecycle_warning.lower()
    assert all(i.advisory_only for i in imp_draft.directly_affected + imp_draft.indirectly_affected + imp_draft.potential_inferred)

    imp_future = kg.analyze_impact(build.graph, "DOC-FUTURE-10", reference_date="2026-02-15", max_depth=2)
    assert imp_future.source_lifecycle_warning is not None
    assert "future-effective" in imp_future.source_lifecycle_warning.lower()

    # Reference-date change MUST NOT reuse stale outdated findings generated for 2026-02-15!
    build_2025 = kg.build_graph(reference_date="2025-06-01")
    assert build_2025.stale_outdated_findings_skipped >= 1
    assert not build_2025.graph.has_edge("DOC-FAQ-OLD", "DOC-REPL-7", key="outdated_against")

    # Relationship threshold change updates 'related_to' edges immediately.
    build_strict = kg.build_graph(reference_date="2026-02-15", related_min_similarity=0.99)
    assert build_strict.inferred_similarity_edge_count == 0

    # Metadata change + Reindex + Delete consistency checks:
    repo.update_document_metadata("DOC-MANUAL", title="Updated Support Agent Playbook")
    with get_connection(settings.sqlite_db_path) as conn:
        conn.execute(
            "UPDATE document_pages SET page_text = ? WHERE doc_id = ? AND page_number = 1",
            ("1. Agent Scripts\nSupport agents follow internal escalation tickets only.", "DOC-MANUAL"),
        )
    assert store.reindex_document("DOC-MANUAL").status == "success"
    shared_embedder.unload()
    assert store.remove_document("DOC-FAQ-OLD") is True

    build_after = kg.build_graph(reference_date="2026-02-15")
    assert "DOC-FAQ-OLD" not in build_after.graph
    assert not build_after.graph.has_edge("DOC-MANUAL", "DOC-FAQ-OLD")
    assert build_after.graph.nodes["DOC-MANUAL"]["title"] == "Updated Support Agent Playbook"

    # Plotly figure builds cleanly on populated graph.
    fig, shown = _build_plotly_graph(
        build_after.graph,
        selected_types=list(build_after.edge_counts_by_type.keys()),
        max_nodes=25,
        highlight_doc_id="DOC-REPL-7",
    )
    assert shown == build_after.node_count
    assert len(fig.data) >= 2


def test_streamlit_knowledge_graph_tab_renders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify the 9-tab Streamlit UI renders Knowledge Graph & Change Impact cleanly."""
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "processed" / "ui_phase10.db"
    raw_dir = tmp_path / "raw"
    faiss_path = tmp_path / "processed" / "ui_phase10.faiss"
    DocumentRepository(db_path)

    monkeypatch.setenv("SQLITE_DB_PATH", str(db_path))
    monkeypatch.setenv("RAW_DATA_DIR", str(raw_dir))
    monkeypatch.setenv("FAISS_INDEX_PATH", str(faiss_path))

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=15)
    assert not app.exception
    app.sidebar.radio[0].set_value("Knowledge Graph & Change Impact").run(timeout=15)
    assert not app.exception
    assert any("Knowledge Graph & Change Impact Analysis" in h.value for h in app.subheader)


def test_bfs_shortest_depth_beats_longer_higher_priority_path_and_uncertain_metadata(
    tmp_path: Path,
) -> None:
    """Verify shortest BFS depth wins over higher-priority depth-2 edges, and missing metadata warns."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    svc = IngestionService(settings, repo)

    # DOC-A (undated/missing metadata -> uncertainty warning), DOC-B references DOC-A, DOC-C references DOC-B.
    svc.ingest_bytes("a.txt", b"1. Rule\nEmployees receive 10 wellness days.", _meta("DOC-A", "Wellness Policy", start_date=None, source_authority="Unknown"))
    svc.ingest_bytes("b.txt", b"1. Guide\nFollow DOC-A for wellness benefits.", _meta("DOC-B", "Benefits Guide", category="SOP", start_date="2026-01-01"))
    svc.ingest_bytes("c.txt", b"1. Summary\nConsult Benefits Guide (DOC-B) before submitting wellness forms.", _meta("DOC-C", "Team Wellness Summary", category="Other", start_date="2026-01-01"))

    # Add a lower-priority depth-1 'contradicts' edge between DOC-A and DOC-C directly in SQLite.
    with get_connection(settings.sqlite_db_path) as conn:
        for cid, did, txt in (
            ("DOC-A#p1#c0", "DOC-A", "Employees receive 10 wellness days."),
            ("DOC-C#p1#c0", "DOC-C", "Employees receive 5 wellness days."),
        ):
            conn.execute(
                """
                INSERT INTO document_chunks (
                    chunk_id, doc_id, page_number, section_heading,
                    chunk_index, chunk_text, char_count, chunk_hash, indexed_at
                ) VALUES (?, ?, 1, '1. Rule', 0, ?, ?, ?, '2026-02-15T00:00:00Z')
                """,
                (cid, did, txt, len(txt), f"hash-{did}"),
            )
        conn.execute(
            """
            INSERT INTO contradiction_findings (
                finding_id, pair_key, doc_id_a, doc_id_b, chunk_id_a, chunk_id_b,
                page_number_a, page_number_b, section_a, section_b,
                passage_a, passage_b, nli_label, contradiction_prob,
                entailment_prob, neutral_prob, similarity_score,
                conflict_category, review_reason, review_status, detected_at
            ) VALUES (?, ?, ?, ?, ?, ?, 1, 1, '1. Rule', '1. Rule', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "FND-TEST-1",
                "DOC-A|DOC-C|test",
                "DOC-A",
                "DOC-C",
                "DOC-A#p1#c0",
                "DOC-C#p1#c0",
                "Employees receive 10 wellness days.",
                "Employees receive 5 wellness days.",
                "contradiction",
                0.92,
                0.02,
                0.06,
                0.85,
                "potential_contradiction",
                "Synthetic NLI test contradiction at depth 1.",
                "pending_review",
                "2026-02-15T00:00:00Z",
            ),
        )

    kg = KnowledgeGraphService(settings, repo, vector_store=None)
    build = kg.build_graph(reference_date="2026-02-15", include_similarity_edges=False)
    assert build.status == "success"
    assert build.human_confirmed_edge_count == 0
    assert build.machine_detected_edge_count == 3  # 2 auto refs + 1 contradicts

    impact = kg.analyze_impact(build.graph, "DOC-A", reference_date="2026-02-15", max_depth=3)
    assert impact.status == "success"
    assert impact.source_lifecycle_warning is not None
    assert "missing or ambiguous metadata" in impact.source_lifecycle_warning.lower()

    by_direct = {i.doc_id: i for i in impact.directly_affected}
    assert "DOC-C" in by_direct
    assert by_direct["DOC-C"].impact_depth == 1
    assert by_direct["DOC-C"].path_nodes == ["DOC-A", "DOC-C"]
    assert by_direct["DOC-C"].path_edge_types == ["contradicts"]
    assert by_direct["DOC-C"].edge_provenance == "machine_detected"
    assert by_direct["DOC-C"].review_status == "pending_review"
    # DOC-C must NOT be displaced to indirect depth 2 via DOC-A <- DOC-B <- DOC-C!
    assert all(i.doc_id != "DOC-C" for i in impact.indirectly_affected)
