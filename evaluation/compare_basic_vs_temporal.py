"""Reproducible synthetic comparison between Basic RAG and Temporal RAG.

Safe for public repository inclusion: uses only synthetic in-memory policy texts,
temporary C-drive directories, local CPU BGE/DeBERTa models, and localhost Ollama.
"""

import tempfile
from pathlib import Path

import psutil

from config.settings import Settings
from src.analysis.nli_classifier import LocalNLIClassifier
from src.db.repository import DocumentRepository
from src.embeddings.embedder import LocalEmbedder
from src.embeddings.vector_store import FaissVectorStore
from src.ingestion.service import IngestionService
from src.ingestion.validators import DocumentMetadataInput
from src.rag.basic_rag import BasicRAGPipeline
from src.rag.llm_client import LocalLLMClient
from src.rag.temporal_rag import TemporalRAGPipeline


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


def run_comparison() -> None:
    """Ingest synthetic refund/stipend policies and compare Basic vs. Temporal RAG."""
    proc = psutil.Process()
    with tempfile.TemporaryDirectory() as tmp_dir:
        tp = Path(tmp_dir)
        settings = Settings(
            project_root=tp,
            raw_data_dir=tp / "raw",
            processed_data_dir=tp / "processed",
            synthetic_corpus_dir=tp / "synthetic_corpus",
            sqlite_db_path=tp / "processed" / "compare.db",
            faiss_index_path=tp / "processed" / "compare.faiss",
        )
        repo = DocumentRepository(settings.sqlite_db_path)
        svc = IngestionService(settings, repo)

        corpus = [
            (
                "refund_2025.txt",
                "1. Standard Refunds\nApproved 2025 Policy: Standard retail purchases are eligible for a full refund within 30 days of delivery.",
                _meta("DOC-REF-2025", "Retail Refund Policy 2025", start_date="2025-01-01", end_date="2025-12-31"),
            ),
            (
                "refund_2026.txt",
                "1. Standard Refunds\nApproved 2026 Policy: Standard retail purchases are eligible for a full refund within 7 days of delivery.",
                _meta("DOC-REF-2026", "Retail Refund Policy 2026", version="2.0", start_date="2026-01-01", superseded_doc_id="DOC-REF-2025"),
            ),
            (
                "refund_faq.txt",
                "1. Support FAQ\nCustomers buying standard retail products can request a full refund within 30 days of delivery.",
                _meta("DOC-REF-FAQ", "Customer Refund FAQ", category="Other", version="1.2", source_authority="Customer Support FAQ", start_date="2025-03-01"),
            ),
            (
                "refund_draft.txt",
                "1. Refund Draft\nProposed draft rule: Standard retail purchases receive a refund within 14 days of delivery.",
                _meta("DOC-REF-DRAFT", "Draft Refund Proposal 14d", version="3.0-draft", approval_status="Draft", source_authority="Executive Board", start_date="2026-01-15"),
            ),
            (
                "refund_enterprise.txt",
                "1. Enterprise Refunds\nEnterprise Hardware purchases qualify for a 30 days return and full refund exception period.",
                _meta("DOC-REF-ENT", "Enterprise Hardware Refund Exception", scope="Enterprise Hardware", start_date="2025-01-01"),
            ),
            (
                "stipend_a.txt",
                "1. Stipend\nFull-time remote engineers receive a 500 USD home office equipment stipend.",
                _meta("DOC-STIP-A", "HR Remote Stipend A", source_authority="HR Department", scope="Remote Engineering", start_date="2025-01-01"),
            ),
            (
                "stipend_b.txt",
                "1. Stipend\nFull-time remote engineers receive a 900 USD home office equipment stipend.",
                _meta("DOC-STIP-B", "HR Remote Stipend B", version="2.0", source_authority="HR Department", scope="Remote Engineering", start_date="2026-01-01"),
            ),
        ]
        for fname, text, meta in corpus:
            svc.ingest_bytes(fname, text.encode("utf-8"), meta)

        embedder = LocalEmbedder()
        store = FaissVectorStore(settings, repo, embedder)
        store.index_pending_documents()
        embedder.unload()

        nli = LocalNLIClassifier()
        llm = LocalLLMClient(settings)
        basic = BasicRAGPipeline(settings, store, llm, embedder)
        temporal = TemporalRAGPipeline(settings, repo, store, llm, embedder, nli)

        queries = [
            ("Q1_DEC_2025", "What is the refund period for standard retail purchases in December 2025?", "Standard Retail"),
            ("Q2_FEB_2026", "What is the refund period for standard retail purchases in February 2026?", "Standard Retail"),
            ("Q3_ENTERPRISE", "What is the refund period for Enterprise Hardware in February 2026?", None),
            ("Q4_EQUAL_CONFLICT", "How much is the remote home office equipment stipend in February 2026?", "Remote Engineering"),
        ]

        print(
            f"RSS_BASELINE_MB={proc.memory_info().rss / (1024 * 1024):.1f} "
            f"AVAIL_RAM_MB={psutil.virtual_memory().available / (1024 * 1024):.1f}"
        )
        try:
            for tag, question, scope in queries:
                b_res = basic.answer_question(question, top_k=3)
                t_res = temporal.answer_question(question, scope_filter=scope, top_k=3)
                print(f"\n=== {tag} === RSS={proc.memory_info().rss / (1024 * 1024):.1f}MB")
                print(
                    f"BASIC   status={b_res.status} ret={b_res.retrieval_seconds * 1000:.1f}ms "
                    f"gen={b_res.generation_seconds:.2f}s docs={[c.doc_id for c in b_res.citations]} cited={b_res.cited_labels}"
                )
                print(f"BASIC_ANS: {b_res.answer}")
                print(
                    f"TEMPORAL status={t_res.status} ref={t_res.reference_date} ret={t_res.retrieval_seconds * 1000:.1f}ms "
                    f"gen={t_res.generation_seconds:.2f}s docs={[c.doc_id for c in t_res.citations]} "
                    f"cited={t_res.cited_labels} excl={[e.doc_id for e in t_res.excluded_candidates]} conflict={t_res.has_unresolved_conflict}"
                )
                print(f"TEMP_ANS:  {t_res.answer}")
        finally:
            llm.unload_model()
            print(
                f"\nAFTER_UNLOAD RSS_MB={proc.memory_info().rss / (1024 * 1024):.1f} "
                f"AVAIL_RAM_MB={psutil.virtual_memory().available / (1024 * 1024):.1f}"
            )


if __name__ == "__main__":
    run_comparison()
