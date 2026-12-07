"""FAISS CPU vector store (IndexIDMap2 + IndexFlatIP) synchronized with SQLite."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

from config.settings import Settings
from src.db.repository import DocumentRepository
from src.embeddings.embedder import LocalEmbedder
from src.ingestion.chunker import DocumentChunker


@dataclass(frozen=True)
class IndexingReport:
    """Summary returned after indexing pending documents or rebuilding the index."""

    status: str  # "success", "up_to_date", or "error"
    message: str
    documents_processed: int = 0
    chunks_indexed: int = 0
    total_vectors: int = 0


@dataclass(frozen=True)
class SearchResult:
    """One semantic search match with cosine similarity score and source citation fields."""

    rank: int
    score: float
    faiss_id: int
    chunk_id: str
    doc_id: str
    doc_title: str
    page_number: int
    section_heading: str | None
    chunk_text: str
    version: str
    approval_status: str
    applicable_scope: str


@dataclass(frozen=True)
class SearchResponse:
    """Complete semantic search response including status and retrieved matches."""

    status: str  # "success", "empty_index", or "error"
    message: str
    results: list[SearchResult]


class FaissVectorStore:
    """Manages persistent FAISS cosine-similarity index mapped to SQLite chunk IDs."""

    def __init__(
        self,
        settings: Settings,
        repository: DocumentRepository,
        embedder: LocalEmbedder,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.embedder = embedder
        self.index_path = settings.faiss_index_path
        self.dimension = settings.embedding_dim
        self.chunker = DocumentChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    def _new_empty_index(self) -> faiss.IndexIDMap2:
        """Create a fresh cosine-similarity FAISS index with explicit 64-bit SQLite IDs."""
        base_index = faiss.IndexFlatIP(self.dimension)
        return faiss.IndexIDMap2(base_index)

    def _save_index(self, index: faiss.Index) -> None:
        """Atomically persist the FAISS index to C drive."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.index_path.with_suffix(".faiss.tmp")
        faiss.write_index(index, str(temp_path))
        temp_path.replace(self.index_path)

    def load_index(self) -> tuple[faiss.Index | None, str | None]:
        """Load the saved FAISS index safely, returning (index, error_message)."""
        if not self.index_path.exists():
            return None, "FAISS index file does not exist yet."
        if self.index_path.stat().st_size == 0:
            return None, "FAISS index file is empty (0 bytes)."

        try:
            index = faiss.read_index(str(self.index_path))
        except Exception as exc:
            return None, f"Failed to read FAISS index: {exc}"

        if index.d != self.dimension:
            return (
                None,
                f"FAISS index dimension mismatch (found {index.d}, expected {self.dimension}).",
            )
        return index, None

    def get_faiss_ids(self, index: faiss.Index) -> set[int]:
        """Return the set of vector IDs currently stored in an IndexIDMap2 index."""
        if index.ntotal == 0:
            return set()
        id_map = getattr(index, "id_map", None)
        if id_map is None:
            return set()
        return {int(v) for v in faiss.vector_to_array(id_map)}

    def verify_consistency(self) -> dict[str, object]:
        """Check whether the saved FAISS index matches indexed rows in SQLite."""
        indexed_rows = self.repository.get_indexed_chunks()
        sqlite_ids = {int(row["faiss_id"]) for row in indexed_rows}

        index, load_err = self.load_index()
        if index is None:
            return {
                "index_exists": self.index_path.exists(),
                "is_consistent": len(sqlite_ids) == 0 and not self.index_path.exists(),
                "faiss_count": 0,
                "sqlite_indexed_count": len(sqlite_ids),
                "missing_in_faiss": len(sqlite_ids),
                "orphan_in_faiss": 0,
                "error": load_err,
            }

        faiss_ids = self.get_faiss_ids(index)
        missing_in_faiss = sqlite_ids - faiss_ids
        orphan_in_faiss = faiss_ids - sqlite_ids
        is_consistent = len(missing_in_faiss) == 0 and len(orphan_in_faiss) == 0

        return {
            "index_exists": True,
            "is_consistent": is_consistent,
            "faiss_count": int(index.ntotal),
            "sqlite_indexed_count": len(sqlite_ids),
            "missing_in_faiss": len(missing_in_faiss),
            "orphan_in_faiss": len(orphan_in_faiss),
            "error": None,
        }

    def index_pending_documents(self) -> IndexingReport:
        """Chunk any unchunked documents and add only unindexed vectors to FAISS."""
        docs = self.repository.list_documents()
        if not docs:
            return IndexingReport(
                status="up_to_date",
                message="No documents in SQLite to index.",
                total_vectors=0,
            )

        # Ensure every document has chunks stored in SQLite (skip already-chunked docs).
        docs_newly_chunked = 0
        for doc in docs:
            doc_id = doc["doc_id"]
            if not self.repository.get_document_chunks(doc_id):
                created_ids = self.chunker.chunk_and_store_document(
                    repository=self.repository,
                    doc_id=doc_id,
                    replace_existing=False,
                )
                if created_ids:
                    docs_newly_chunked += 1

        # If the existing index is corrupted or inconsistent with SQLite, rebuild cleanly first.
        consistency = self.verify_consistency()
        if not consistency["is_consistent"]:
            return self.rebuild_index()

        unindexed = self.repository.get_unindexed_chunks()
        index, _ = self.load_index()
        if index is None:
            index = self._new_empty_index()

        if not unindexed:
            return IndexingReport(
                status="up_to_date",
                message="All documents and chunks are already indexed.",
                documents_processed=0,
                chunks_indexed=0,
                total_vectors=int(index.ntotal),
            )

        texts = [row["chunk_text"] for row in unindexed]
        faiss_ids = np.array([int(row["faiss_id"]) for row in unindexed], dtype=np.int64)
        embeddings = self.embedder.embed_texts(texts)

        index.add_with_ids(embeddings, faiss_ids)
        self._save_index(index)

        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.repository.mark_chunks_indexed(faiss_ids.tolist(), now_iso)

        unique_docs = len({row["doc_id"] for row in unindexed})
        return IndexingReport(
            status="success",
            message=(
                f"Indexed {len(unindexed)} chunk(s) across {unique_docs} document(s). "
                f"Total vectors in FAISS: {index.ntotal}."
            ),
            documents_processed=max(unique_docs, docs_newly_chunked),
            chunks_indexed=len(unindexed),
            total_vectors=int(index.ntotal),
        )

    def reindex_document(self, doc_id: str) -> IndexingReport:
        """Re-chunk and re-embed a single changed document, removing its stale vectors."""
        doc = self.repository.get_document(doc_id)
        if doc is None:
            return IndexingReport(
                status="error",
                message=f"Document '{doc_id}' does not exist in SQLite.",
            )

        old_chunks = self.repository.get_document_chunks(doc_id)
        old_ids = [int(row["faiss_id"]) for row in old_chunks if row["indexed_at"] is not None]

        index, _ = self.load_index()
        if index is not None and old_ids:
            index.remove_ids(np.array(old_ids, dtype=np.int64))
            self._save_index(index)

        self.chunker.chunk_and_store_document(
            repository=self.repository,
            doc_id=doc_id,
            replace_existing=True,
        )
        return self.index_pending_documents()

    def remove_document(self, doc_id: str) -> bool:
        """Delete a document from SQLite and remove its vectors from the FAISS index."""
        chunks = self.repository.get_document_chunks(doc_id)
        old_ids = [int(row["faiss_id"]) for row in chunks if row["indexed_at"] is not None]

        deleted = self.repository.delete_document(doc_id)
        if not deleted:
            return False

        index, _ = self.load_index()
        if index is not None and old_ids:
            index.remove_ids(np.array(old_ids, dtype=np.int64))
            self._save_index(index)

        return True

    def rebuild_index(self) -> IndexingReport:
        """Rebuild all chunks and the FAISS index from scratch using SQLite documents."""
        docs = self.repository.list_documents()
        self.repository.clear_all_indexed_flags()

        if not docs:
            empty_index = self._new_empty_index()
            self._save_index(empty_index)
            return IndexingReport(
                status="up_to_date",
                message="No documents in SQLite. Created an empty FAISS index.",
                documents_processed=0,
                chunks_indexed=0,
                total_vectors=0,
            )

        for doc in docs:
            self.chunker.chunk_and_store_document(
                repository=self.repository,
                doc_id=doc["doc_id"],
                replace_existing=True,
            )

        all_chunks = self.repository.get_unindexed_chunks()
        index = self._new_empty_index()

        if all_chunks:
            texts = [row["chunk_text"] for row in all_chunks]
            faiss_ids = np.array([int(row["faiss_id"]) for row in all_chunks], dtype=np.int64)
            embeddings = self.embedder.embed_texts(texts)
            index.add_with_ids(embeddings, faiss_ids)

            now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self.repository.mark_chunks_indexed(faiss_ids.tolist(), now_iso)

        self._save_index(index)
        return IndexingReport(
            status="success",
            message=(
                f"Rebuilt FAISS index with {len(all_chunks)} chunk(s) "
                f"from {len(docs)} document(s)."
            ),
            documents_processed=len(docs),
            chunks_indexed=len(all_chunks),
            total_vectors=int(index.ntotal),
        )

    def search(self, query: str, top_k: int | None = None) -> SearchResponse:
        """Embed a natural-language query and retrieve top-K chunks by cosine similarity."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return SearchResponse(
                status="error",
                message="Please enter a non-empty search query.",
                results=[],
            )

        k = top_k if top_k is not None else self.settings.default_top_k
        if k <= 0:
            return SearchResponse(
                status="error",
                message="top_k must be at least 1.",
                results=[],
            )

        index, load_err = self.load_index()
        if index is None:
            return SearchResponse(
                status="empty_index",
                message=f"Vector index unavailable: {load_err} Please index your documents first.",
                results=[],
            )

        if index.ntotal == 0:
            return SearchResponse(
                status="empty_index",
                message="The FAISS index is empty. Upload and index documents before searching.",
                results=[],
            )

        query_vec = self.embedder.embed_query(cleaned_query)
        actual_k = min(k, int(index.ntotal))
        scores, raw_ids = index.search(query_vec, actual_k)

        valid_pairs = [
            (float(score), int(vec_id))
            for score, vec_id in zip(scores[0], raw_ids[0])
            if int(vec_id) != -1
        ]
        if not valid_pairs:
            return SearchResponse(
                status="success",
                message="No matching chunks found.",
                results=[],
            )

        chunk_map = self.repository.get_chunks_by_faiss_ids([vec_id for _, vec_id in valid_pairs])

        results: list[SearchResult] = []
        for score, vec_id in valid_pairs:
            row = chunk_map.get(vec_id)
            if row is None:
                # Skip orphan vectors if SQLite record was removed outside vector_store.
                continue
            results.append(
                SearchResult(
                    rank=len(results) + 1,
                    score=score,
                    faiss_id=vec_id,
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    doc_title=row["doc_title"],
                    page_number=int(row["page_number"]),
                    section_heading=row["section_heading"],
                    chunk_text=row["chunk_text"],
                    version=row["version"],
                    approval_status=row["approval_status"],
                    applicable_scope=row["applicable_scope"],
                )
            )

        return SearchResponse(
            status="success",
            message=f"Retrieved {len(results)} chunk(s).",
            results=results,
        )
