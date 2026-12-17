"""Phase 5 tests for local Ollama LLM integration, error handling, and Streamlit tab."""

from pathlib import Path
from types import SimpleNamespace

import httpx
import ollama
import pytest

from config.settings import Settings, get_settings
from src.db.repository import DocumentRepository
from src.rag.llm_client import LocalLLMClient


class _DummyEmbedder:
    """Tracks whether unload() is triggered before LLM inference."""

    def __init__(self, loaded: bool = True) -> None:
        self.is_loaded = loaded
        self.unload_called = False

    def unload(self) -> None:
        self.unload_called = True
        self.is_loaded = False


def test_non_localhost_ollama_url_is_rejected() -> None:
    """Ensure non-local endpoints are refused to preserve offline privacy."""
    bad_settings = Settings(ollama_base_url="https://api.example.com:11434")
    with pytest.raises(ValueError, match="Only localhost endpoints"):
        LocalLLMClient(bad_settings)


def test_empty_prompt_and_unavailable_service_handling() -> None:
    """Verify empty prompts and unreachable Ollama service return clean errors."""

    class _OfflineClient:
        def list(self):
            raise httpx.ConnectError("connection refused")

        def chat(self, **kwargs):
            raise httpx.ConnectError("connection refused")

    settings = get_settings()
    llm = LocalLLMClient(settings, client=_OfflineClient())

    status = llm.get_status()
    assert status.is_running is False
    assert status.model_available is False

    empty_res = llm.generate("   ")
    assert empty_res.status == "error"
    assert "empty" in empty_res.message.lower()

    offline_res = llm.generate("Hello local model")
    assert offline_res.status == "error"
    assert "not reachable" in offline_res.message.lower()

    ok, msg = llm.unload_model()
    assert ok is False
    assert "not running" in msg.lower()


def test_missing_model_timeout_and_oom_error_handling() -> None:
    """Verify missing model, request timeout, and insufficient-memory handling."""

    class _MissingModelClient:
        def list(self):
            return SimpleNamespace(models=[SimpleNamespace(model="other-model:latest")])

    settings = get_settings()
    missing_llm = LocalLLMClient(settings, client=_MissingModelClient())
    missing_res = missing_llm.generate("Test prompt")
    assert missing_res.status == "error"
    assert "not installed locally" in missing_res.message.lower()

    class _TimeoutClient:
        def list(self):
            return SimpleNamespace(models=[SimpleNamespace(model="llama3.2:3b")])

        def chat(self, **kwargs):
            raise httpx.ReadTimeout("timed out")

    timeout_llm = LocalLLMClient(settings, client=_TimeoutClient())
    timeout_res = timeout_llm.generate("Test prompt")
    assert timeout_res.status == "error"
    assert "timed out" in timeout_res.message.lower()

    class _OOMClient:
        def list(self):
            return SimpleNamespace(models=[SimpleNamespace(model="llama3.2:3b")])

        def chat(self, **kwargs):
            raise ollama.ResponseError("model requires more system memory than is available", 500)

    oom_llm = LocalLLMClient(settings, client=_OOMClient())
    oom_res = oom_llm.generate("Test prompt")
    assert oom_res.status == "error"
    assert "insufficient memory" in oom_res.message.lower()


def test_mocked_generation_options_and_embedder_unload() -> None:
    """Verify generation config options are forwarded and active embedder is unloaded."""
    captured: dict = {}

    class _MockClient:
        def list(self):
            return SimpleNamespace(models=[SimpleNamespace(model="llama3.2:3b")])

        def chat(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                message=SimpleNamespace(content="Mocked local response."),
                prompt_eval_count=12,
                eval_count=5,
            )

    settings = get_settings()
    embedder = _DummyEmbedder(loaded=True)
    llm = LocalLLMClient(settings, client=_MockClient())

    result = llm.generate("Explain cosine similarity briefly.", embedder=embedder)
    assert result.status == "success"
    assert result.text == "Mocked local response."
    assert result.prompt_tokens == 12
    assert result.completion_tokens == 5
    assert embedder.unload_called is True
    assert captured["model"] == "llama3.2:3b"
    assert captured["options"]["temperature"] == 0.1
    assert captured["options"]["num_ctx"] == 2048
    assert captured["options"]["num_predict"] == 256
    assert captured["keep_alive"] == "5m"

    ok, _ = llm.unload_model()
    assert ok is True
    assert captured["keep_alive"] == 0
    assert captured["messages"] == []


def test_live_ollama_availability_generation_and_unload() -> None:
    """Real integration test against localhost Ollama and llama3.2:3b."""
    settings = get_settings()
    llm = LocalLLMClient(settings)

    status = llm.get_status()
    assert status.is_running is True, status.message
    assert status.model_available is True, status.message
    assert "llama3.2:3b" in status.available_models

    res = llm.generate(
        "Define knowledge decay in company documentation in two concise sentences.",
        max_tokens=120,
    )
    assert res.status == "success", res.message
    assert len(res.text) > 15
    assert res.latency_seconds > 0

    unloaded, unload_msg = llm.unload_model()
    assert unloaded is True, unload_msg


def test_streamlit_local_ai_tab_renders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the 4-tab Streamlit UI renders Local AI Testing cleanly."""
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "processed" / "ui_phase5.db"
    raw_dir = tmp_path / "raw"
    faiss_path = tmp_path / "processed" / "ui.faiss"
    DocumentRepository(db_path)

    monkeypatch.setenv("SQLITE_DB_PATH", str(db_path))
    monkeypatch.setenv("RAW_DATA_DIR", str(raw_dir))
    monkeypatch.setenv("FAISS_INDEX_PATH", str(faiss_path))

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(str(app_path)).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Local AI & System Status").run()
    assert not app.exception
    assert any("Local LLM Testing Interface Only" in msg.value for msg in app.info)
