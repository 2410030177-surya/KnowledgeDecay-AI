"""Phase 2 smoke tests for core environment and non-heavy libraries.

Heavy AI model smoke tests (Ollama LLM, BGE embeddings, DeBERTa NLI) are run
individually so memory consumption stays minimal on 12 GB RAM.
"""

import sqlite3
import sys
from pathlib import Path

import faiss
import networkx as nx
import numpy as np
import plotly
import pymupdf
import pytest
import sklearn
import streamlit
import torch
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import get_settings


def test_python_312_and_venv() -> None:
    """Verify Python 3.12 is running inside the project .venv on C drive."""
    assert sys.version_info[:2] == (3, 12), f"Expected Python 3.12, got {sys.version}"
    exe_path = Path(sys.executable).resolve()
    assert exe_path.drive.upper() == "C:", f"Expected C: drive, got {exe_path}"
    assert ".venv" in exe_path.parts, f"Expected .venv execution, got {exe_path}"


def test_cpu_only_pytorch() -> None:
    """Verify CPU-only PyTorch is installed without CUDA GPU dependency."""
    assert not torch.cuda.is_available(), "Expected CPU-only PyTorch build"
    assert torch.version.cuda is None, f"Unexpected CUDA build: {torch.version.cuda}"
    x = torch.tensor([1.0, 2.0]) + torch.tensor([3.0, 4.0])
    assert x.tolist() == [4.0, 6.0]


def test_sqlite_in_memory() -> None:
    """Verify SQLite standard library works."""
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.execute("CREATE TABLE health (id INTEGER PRIMARY KEY, status TEXT)")
    cur.execute("INSERT INTO health (status) VALUES (?)", ("ok",))
    conn.commit()
    row = cur.execute("SELECT status FROM health").fetchone()
    conn.close()
    assert row == ("ok",)


def test_pymupdf_roundtrip() -> None:
    """Verify PyMuPDF can create and extract text from an in-memory PDF."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "KnowledgeDecay AI Smoke Test")
    pdf_bytes = doc.tobytes()
    doc.close()

    reopened = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    extracted = reopened[0].get_text()
    reopened.close()
    assert "KnowledgeDecay AI Smoke Test" in extracted


def test_faiss_cpu_search() -> None:
    """Verify FAISS CPU L2/IP indexing and search works."""
    dim = 4
    index = faiss.IndexFlatIP(dim)
    vectors = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype="float32")
    index.add(vectors)
    distances, indices = index.search(np.array([[0.9, 0.1, 0.0, 0.0]], dtype="float32"), k=1)
    assert int(indices[0][0]) == 0
    assert float(distances[0][0]) > 0.8


def test_networkx_and_plotly_and_sklearn() -> None:
    """Verify NetworkX, Plotly, and Scikit-learn imports and basic operations."""
    graph = nx.DiGraph()
    graph.add_edge("doc_v1", "doc_v2", relation="superseded_by")
    assert graph.has_edge("doc_v1", "doc_v2")
    assert plotly.__version__
    assert sklearn.__version__


def test_langchain_text_splitter() -> None:
    """Verify minimal langchain-core and langchain-text-splitters work."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=10)
    docs = splitter.split_documents([Document(page_content="Policy A. " * 20)])
    assert len(docs) > 1


def test_streamlit_and_settings_c_drive() -> None:
    """Verify Streamlit import and C-drive-only configuration paths."""
    assert streamlit.__version__
    settings = get_settings()
    assert settings.project_root.drive.upper() == "C:"
    assert settings.sqlite_db_path.drive.upper() == "C:"
    assert settings.embedding_device == "cpu"
    assert settings.nli_device == "cpu"
