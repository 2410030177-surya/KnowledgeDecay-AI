"""Document chunking using LangChain text splitter with SQLite persistence."""

import hashlib
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.db.repository import DocumentChunkRecord, DocumentRepository


def _normalize_for_dedup(text: str) -> str:
    """Collapse whitespace so near-identical chunk text produces the same hash."""
    return re.sub(r"\s+", " ", text).strip()


def _chunk_sha256(text: str) -> str:
    """Compute SHA-256 hash of normalized chunk text to avoid duplicate chunks."""
    return hashlib.sha256(_normalize_for_dedup(text).encode("utf-8")).hexdigest()


class DocumentChunker:
    """Split extracted SQLite document pages into overlapping citation-ready chunks."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def chunk_pages(
        self,
        doc_id: str,
        pages: list[dict],
    ) -> list[DocumentChunkRecord]:
        """Split ordered page records into deduplicated, non-empty chunks."""
        chunks: list[DocumentChunkRecord] = []
        seen_hashes: set[str] = set()
        chunk_index = 0

        for page in pages:
            page_number = int(page["page_number"])
            section_heading = page.get("section_heading")
            page_text = (page.get("page_text") or "").strip()
            if not page_text:
                continue

            raw_pieces = self._splitter.split_text(page_text)
            for piece in raw_pieces:
                cleaned = piece.strip()
                if not cleaned:
                    continue

                text_hash = _chunk_sha256(cleaned)
                if text_hash in seen_hashes:
                    continue
                seen_hashes.add(text_hash)

                chunks.append(
                    DocumentChunkRecord(
                        chunk_id=f"{doc_id}_C{chunk_index:04d}",
                        doc_id=doc_id,
                        page_number=page_number,
                        section_heading=section_heading,
                        chunk_index=chunk_index,
                        chunk_text=cleaned,
                        chunk_hash=text_hash,
                    )
                )
                chunk_index += 1

        return chunks

    def chunk_and_store_document(
        self,
        repository: DocumentRepository,
        doc_id: str,
        replace_existing: bool = False,
    ) -> list[int]:
        """Load document pages from SQLite, split into chunks, and persist them."""
        if not replace_existing:
            existing = repository.get_document_chunks(doc_id)
            if existing:
                return [int(row["faiss_id"]) for row in existing]

        pages = repository.get_document_pages(doc_id)
        if not pages:
            return []

        chunks = self.chunk_pages(doc_id=doc_id, pages=pages)
        if not chunks:
            return []

        return repository.save_document_chunks(
            doc_id=doc_id,
            chunks=chunks,
            replace_existing=replace_existing,
        )
