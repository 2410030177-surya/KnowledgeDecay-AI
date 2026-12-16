"""Reproducible synthetic benchmark for Phase 10 Knowledge Graph & BFS Change Impact.

Safe for public repository inclusion: uses only synthetic in-memory policy texts,
temporary directories, and local CPU models/SQLite/FAISS without modifying repository files.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import psutil

from config.settings import Settings
from src.analysis.contradiction_detector import ContradictionDetector
from src.analysis.duplicate_detector import DuplicateDetector
from src.analysis.nli_classifier import LocalNLIClassifier
from src.analysis.outdated_detector import OutdatedDetector
from src.db.repository import DocumentRepository
from src.embeddings.embedder import LocalEmbedder
from src.embeddings.vector_store import FaissVectorStore
from src.graph.knowledge_graph import KnowledgeGraphService
from src.ingestion.service import IngestionService
from src.ingestion.validators import DocumentMetadataInput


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


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def run_benchmark() -> None:
    """Ingest 11 synthetic documents, run findings scans, build graph, and run BFS impact."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tp = Path(tmp_dir)
        settings = Settings(
            project_root=tp,
            raw_data_dir=tp / "raw",
            processed_data_dir=tp / "processed",
            synthetic_corpus_dir=tp / "synthetic_corpus",
            sqlite_db_path=tp / "processed" / "benchmark_phase10.db",
            faiss_index_path=tp / "processed" / "benchmark_phase10.faiss",
        )
        repo = DocumentRepository(settings.sqlite_db_path)
        svc = IngestionService(settings, repo)

        corpus = [
            (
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
            ),
            (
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
            ),
            (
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
            ),
            (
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
            ),
            (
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
            ),
            (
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
            ),
            (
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
            ),
            (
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
            ),
            (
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
            ),
            (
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
            ),
            (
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
            ),
        ]
        for fname, raw, meta in corpus:
            svc.ingest_bytes(fname, raw, meta)

        rss_start = _rss_mb()
        embedder = LocalEmbedder(settings.embedding_model_id, device="cpu", batch_size=16)
        nli = LocalNLIClassifier(settings.nli_model_id, device="cpu", batch_size=8)
        store = FaissVectorStore(settings, repo, embedder)
        store.index_pending_documents()
        embedder.unload()

        ContradictionDetector(settings, repo, store, nli).scan_documents(unload_after_scan=True)
        DuplicateDetector(settings, repo, store, nli).scan_documents(unload_after_scan=True)
        OutdatedDetector(settings, repo, store, nli).scan_documents(
            reference_date="2026-02-15", unload_after_scan=True
        )
        rss_after_scans = _rss_mb()

        kg = KnowledgeGraphService(settings, repo, store)
        build = kg.build_graph(reference_date="2026-02-15", related_min_similarity=0.72)
        impact = kg.analyze_impact(build.graph, "DOC-REPL-7", reference_date="2026-02-15", max_depth=2)
        rss_after_graph = _rss_mb()

        print("=== Phase 10 Knowledge Graph & BFS Benchmark ===")
        print(f"Nodes: {build.node_count} | Total Edges: {build.edge_count}")
        print(
            "Provenance Counts: "
            f"explicit_metadata={build.explicit_metadata_edge_count}, "
            f"machine_detected={build.machine_detected_edge_count}, "
            f"inferred_similarity={build.inferred_similarity_edge_count}, "
            f"human_confirmed={build.human_confirmed_edge_count}"
        )
        print(f"Edge Counts By Type: {build.edge_counts_by_type}")
        print(f"Graph Build Latency: {build.build_seconds * 1000:.2f} ms")
        print(f"BFS Traversal Latency: {impact.traversal_seconds * 1000:.3f} ms")
        print(
            f"RAM (RSS MB): start={rss_start:.1f}, after_scans={rss_after_scans:.1f}, "
            f"after_graph_and_bfs={rss_after_graph:.1f} (delta={rss_after_graph - rss_after_scans:+.1f} MB)"
        )
        print(f"\nDirect Affected ({len(impact.directly_affected)}):")
        for item in impact.directly_affected:
            print(
                f"  - {item.doc_id} (depth={item.impact_depth}, tier={item.impact_tier}, "
                f"provenance={item.edge_provenance}, review_status={item.review_status}, "
                f"advisory={item.advisory_only}) path={item.path_nodes} edges={item.path_edge_types}"
            )
        print(f"\nIndirect Affected ({len(impact.indirectly_affected)}):")
        for item in impact.indirectly_affected:
            print(
                f"  - {item.doc_id} (depth={item.impact_depth}, tier={item.impact_tier}, "
                f"provenance={item.edge_provenance}, review_status={item.review_status}, "
                f"advisory={item.advisory_only}) path={item.path_nodes} edges={item.path_edge_types}"
            )
        print(f"\nPotential Similarity Inferred ({len(impact.potential_inferred)}):")
        for item in impact.potential_inferred:
            print(
                f"  - {item.doc_id} (depth={item.impact_depth}, tier={item.impact_tier}, "
                f"provenance={item.edge_provenance}, review_status={item.review_status}, "
                f"advisory={item.advisory_only}) path={item.path_nodes}"
            )
        print(f"\nPreserved Historical ({len(impact.preserved_historical_notes)}):")
        for note in impact.preserved_historical_notes:
            print(f"  - {note}")
        print(f"Preserved Scope Exceptions ({len(impact.preserved_scope_exceptions)}):")
        for note in impact.preserved_scope_exceptions:
            print(f"  - {note}")


if __name__ == "__main__":
    run_benchmark()
