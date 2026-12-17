"""Reproducible Phase 12 benchmark for Knowledge Health Dashboard compute latency & RAM.

Safe for public repository inclusion: uses synthetic in-memory texts, temporary directories,
CPU BGE/DeBERTa scans, and pure-SQLite dashboard computation without modifying repository files.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import psutil

from config.settings import Settings
from src.analysis.contradiction_detector import ContradictionDetector
from src.analysis.duplicate_detector import DuplicateDetector
from src.analysis.health_dashboard import DashboardFilters, compute_knowledge_health
from src.analysis.nli_classifier import LocalNLIClassifier
from src.analysis.outdated_detector import OutdatedDetector
from src.db.repository import DocumentRepository
from src.embeddings.embedder import LocalEmbedder
from src.embeddings.vector_store import FaissVectorStore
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


def run_benchmark() -> None:
    """Ingest synthetic corpus, run real scans, unload AI models, and benchmark dashboard computation."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tp = Path(tmp_dir)
        settings = Settings(
            project_root=tp,
            raw_data_dir=tp / "raw",
            processed_data_dir=tp / "processed",
            synthetic_corpus_dir=tp / "synthetic_corpus",
            sqlite_db_path=tp / "processed" / "bench_phase12.db",
            faiss_index_path=tp / "processed" / "bench_phase12.faiss",
        )
        repo = DocumentRepository(settings.sqlite_db_path)
        svc = IngestionService(settings, repo)

        corpus = [
            ("h.txt", b"1. Refunds\nRetail purchases qualify for a 30-day refund.", _meta("DOC-HIST-30", "Refund 2025", start_date="2025-01-01", end_date="2025-12-31")),
            ("r.txt", b"1. Refunds\nRetail purchases qualify for a 7-day refund.", _meta("DOC-REPL-7", "Refund 2026", version="2.0", start_date="2026-01-01", superseded_doc_id="DOC-HIST-30")),
            ("f.txt", b"1. FAQ\nRetail purchases qualify for a 30-day refund window.", _meta("DOC-FAQ-OLD", "Refund FAQ", category="Other", source_authority="Customer Support FAQ", start_date="2025-03-01")),
            ("e.txt", b"1. Enterprise\nEnterprise hardware orders qualify for a 30-day refund.", _meta("DOC-EXCEP-ENT", "Enterprise Refund", scope="Enterprise Hardware", start_date="2025-01-01")),
            ("i.txt", b"1. SSH\nRotate SSH bastion host keys every 90 days.", _meta("DOC-IT-SEC", "SSH Standard", category="IT Security", source_authority="IT Security", scope="Engineering", start_date="2025-01-01")),
            ("d.txt", b"1. Draft\nProposed 14-day refund draft.", _meta("DOC-DRAFT-14", "Draft Refund", approval_status="Draft", start_date="2026-02-01")),
            ("u.txt", b"1. Future\nEffective 2027 retail refunds become 10 days store credit.", _meta("DOC-FUTURE-10", "Future Refund", source_authority="Executive Board", start_date="2027-01-01")),
        ]
        for fname, raw, meta in corpus:
            svc.ingest_bytes(fname, raw, meta)

        embedder = LocalEmbedder(settings.embedding_model_id, device="cpu", batch_size=16)
        nli = LocalNLIClassifier(settings.nli_model_id, device="cpu", batch_size=8)
        store = FaissVectorStore(settings, repo, embedder)
        store.index_pending_documents()
        embedder.unload()

        OutdatedDetector(settings, repo, store, nli).scan_documents(reference_date="2026-02-15", unload_after_scan=True)
        ContradictionDetector(settings, repo, store, nli).scan_documents(unload_after_scan=True)
        DuplicateDetector(settings, repo, store, nli).scan_documents(unload_after_scan=True)

        rss_before = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        report = compute_knowledge_health(
            repo, settings, DashboardFilters(reference_date="2026-02-15")
        )
        rss_after = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        free_ram_mb = psutil.virtual_memory().available / (1024 * 1024)

        print("=== Phase 12 Knowledge Health Dashboard Benchmark ===")
        print(f"Dashboard Compute Latency: {report.compute_seconds * 1000:.2f} ms")
        print(f"RSS Memory: before={rss_before:.1f} MB -> after={rss_after:.1f} MB (delta={rss_after - rss_before:+.2f} MB) | Free System RAM: {free_ram_mb:.1f} MB")
        print(
            f"Documents: total={report.total_documents}, active={report.active_approved_documents}, "
            f"historical={report.historical_documents}, draft_future={report.draft_and_future_documents}"
        )
        print(
            f"Findings: outdated={report.outdated_findings_count}, contradictions={report.contradiction_findings_count} "
            f"(unresolved={report.contradiction_unresolved_count}), duplicates={report.duplicate_findings_count}"
        )
        print(
            f"Coverage & Score: comprehensive={report.scan_coverage_pct:.1f}% (partial={report.partial_coverage_pct:.1f}%), "
            f"health_score={report.health_score}% ({report.health_status_label}), issue_free={report.issue_free_assessed_count}/{report.eligible_assessed_documents_count}"
        )


if __name__ == "__main__":
    run_benchmark()
