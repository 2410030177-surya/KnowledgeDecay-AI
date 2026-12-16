"""Reproducible Phase 11 benchmark for AI-generated corrections, HITL review, and resource usage.

Safe for public repository inclusion: uses synthetic in-memory texts, temporary directories,
CPU BGE/DeBERTa models, and localhost Ollama llama3.2:3b.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import psutil

from config.settings import Settings
from src.analysis.nli_classifier import LocalNLIClassifier
from src.analysis.outdated_detector import OutdatedDetector
from src.db.repository import ContradictionFindingRecord, DocumentRepository
from src.embeddings.embedder import LocalEmbedder
from src.embeddings.vector_store import FaissVectorStore
from src.ingestion.service import IngestionService
from src.ingestion.validators import DocumentMetadataInput
from src.rag.correction_engine import CorrectionEngine
from src.rag.llm_client import LocalLLMClient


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
    """Measure live AI correction generation, safeguards, HITL state transitions, and RAM."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tp = Path(tmp_dir)
        settings = Settings(
            project_root=tp,
            raw_data_dir=tp / "raw",
            processed_data_dir=tp / "processed",
            synthetic_corpus_dir=tp / "synthetic_corpus",
            sqlite_db_path=tp / "processed" / "bench_phase11.db",
            faiss_index_path=tp / "processed" / "bench_phase11.faiss",
        )
        repo = DocumentRepository(settings.sqlite_db_path)
        svc = IngestionService(settings, repo)

        svc.ingest_bytes(
            "hist_30.txt",
            b"1. Refunds\nCustomers may return unopened retail items for a full refund within 30 days of purchase.",
            _meta("DOC-HIST-30", "Retail Refund Policy 2025", category="Finance", source_authority="Finance Department", start_date="2025-01-01", end_date="2025-12-31"),
        )
        svc.ingest_bytes(
            "repl_7.txt",
            b"1. Refunds\nCustomers may return unopened retail items for a full refund within 7 days of purchase.",
            _meta("DOC-REPL-7", "Retail Refund Policy 2026", version="2.0", start_date="2026-01-01", superseded_doc_id="DOC-HIST-30"),
        )
        svc.ingest_bytes(
            "faq_old.txt",
            b"1. Return FAQ\nCustomers may return unopened retail items for a full refund within 30 days of purchase. Store receipt required.",
            _meta("DOC-FAQ-OLD", "Customer Refund FAQ", category="Other", version="1.2", source_authority="Customer Support FAQ", start_date="2025-03-01"),
        )
        svc.ingest_bytes(
            "draft_14.txt",
            b"1. Draft\nProposed update: Customers may return unopened retail items within 14 days of purchase.",
            _meta("DOC-DRAFT-14", "Draft Refund Proposal", version="3.0-draft", approval_status="Draft", start_date="2026-02-01"),
        )
        svc.ingest_bytes(
            "ent_excep.txt",
            b"1. Enterprise\nEnterprise hardware orders may be returned for a full refund within 30 days of purchase.",
            _meta("DOC-EXCEP-ENT", "Enterprise Hardware Policy", scope="Enterprise Hardware", start_date="2025-01-01"),
        )
        svc.ingest_bytes(
            "future_10.txt",
            b"1. Future\nEffective next year, retail purchases have a 10-day store credit return window.",
            _meta("DOC-FUTURE-10", "Retail Refund Policy 2027", version="4.0", source_authority="Executive Board", start_date="2027-01-01"),
        )
        svc.ingest_bytes(
            "eq_a.txt",
            b"1. Travel Stipend\nRemote employees receive an annual travel stipend of 500 USD.",
            _meta("DOC-EQ-A", "Remote Travel Policy A", scope="Global", start_date="2026-01-01"),
        )
        svc.ingest_bytes(
            "eq_b.txt",
            b"1. Travel Stipend\nRemote employees receive an annual travel stipend of 900 USD.",
            _meta("DOC-EQ-B", "Remote Travel Policy B", scope="Global", start_date="2026-01-01"),
        )

        rss_start = _rss_mb()
        embedder = LocalEmbedder(settings.embedding_model_id, device="cpu", batch_size=16)
        nli = LocalNLIClassifier(settings.nli_model_id, device="cpu", batch_size=8)
        store = FaissVectorStore(settings, repo, embedder)
        store.index_pending_documents()
        embedder.unload()

        OutdatedDetector(settings, repo, store, nli).scan_documents(reference_date="2026-02-15", unload_after_scan=True)
        out_f = next(
            f for f in repo.list_outdated_findings(finding_type="outdated_information")
            if f["outdated_doc_id"] == "DOC-FAQ-OLD" and f["authoritative_doc_id"] == "DOC-REPL-7"
        )
        c_a = repo.get_document_chunks("DOC-EQ-A")[0]
        c_b = repo.get_document_chunks("DOC-EQ-B")[0]
        repo.save_contradiction_findings(
            [
                ContradictionFindingRecord(
                    finding_id="CTR-BENCH-EQ",
                    pair_key="EQ-A|EQ-B",
                    doc_id_a="DOC-EQ-A",
                    doc_id_b="DOC-EQ-B",
                    chunk_id_a=c_a["chunk_id"],
                    chunk_id_b=c_b["chunk_id"],
                    page_number_a=1,
                    page_number_b=1,
                    section_a="1. Travel Stipend",
                    section_b="1. Travel Stipend",
                    passage_a=c_a["chunk_text"],
                    passage_b=c_b["chunk_text"],
                    nli_label="contradiction",
                    contradiction_prob=0.95,
                    entailment_prob=0.01,
                    neutral_prob=0.04,
                    similarity_score=0.95,
                    conflict_category="potential_contradiction",
                    review_reason="500 USD vs 900 USD",
                    review_status="pending_review",
                    detected_at="2026-02-15T00:00:00Z",
                )
            ]
        )

        llm_client = LocalLLMClient(settings)
        engine = CorrectionEngine(settings, repo, embedder, store, llm_client, nli)
        try:
            r1 = engine.generate_correction("outdated", out_f["finding_id"], reference_date="2026-02-15")
            r2 = engine.generate_correction("contradiction", "CTR-BENCH-EQ", reference_date="2026-02-15")
            rss_after = _rss_mb()

            c1 = r1.correction
            c2 = r2.correction
            edited = repo.save_edited_correction(
                c1["correction_id"],
                edited_text="Customers may return unopened retail items for a full refund within 7 days of purchase with store receipt [S1].",
                reviewer_label="bench_reviewer",
                notes="Preserved store receipt condition explicitly.",
            )
            approved = repo.approve_correction(
                c1["correction_id"],
                reviewer_label="bench_reviewer",
                notes="Approved after verifying Retail Refund Policy 2026.",
            )
            rejected = repo.reject_correction(
                c2["correction_id"],
                reviewer_label="bench_reviewer",
                notes="Escalating equal-authority stipend conflict to Executive Board.",
            )

            print("=== Phase 11 Correction & HITL Benchmark ===")
            print(f"RSS Start: {rss_start:.1f} MB | After Live Gen+NLI: {rss_after:.1f} MB | System Free RAM: {psutil.virtual_memory().available/1024**2:.1f} MB")
            print(f"Outdated FAQ Result -> status={r1.status}, review_status={c1['review_status']}, ret={r1.retrieval_seconds*1000:.1f} ms, gen={r1.generation_seconds:.2f} s, val={r1.validation_seconds*1000:.1f} ms")
            print(f"  Original Passage: {c1['original_passage']}")
            print(f"  AI Suggestion: {c1['suggested_correction']}")
            print(f"  Citations: {[cit['doc_id'] for cit in json.loads(c1['supporting_citations_json'])]}")
            print(f"  Warnings: {r1.warnings}")
            print(f"  After Edit (before approve): status={edited['review_status']} | After Approve: status={approved['review_status']}")
            print(f"Equal-Authority Result -> status={r2.status}, review_status={c2['review_status']} -> After Reject: {rejected['review_status']}")
            print(f"  Manual Review Message: {c2['suggested_correction']}")
        finally:
            llm_client.unload_model()
            embedder.unload()
            nli.unload()


if __name__ == "__main__":
    run_benchmark()
