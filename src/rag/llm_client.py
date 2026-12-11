"""Simple local LLM client wrapping Ollama for offline Llama 3.2 3B inference."""

import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx
import ollama

from config.settings import Settings

_LOCALHOST_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True)
class OllamaHealthStatus:
    """Snapshot of local Ollama service and target model readiness."""

    is_running: bool
    available_models: list[str]
    model_available: bool
    message: str


@dataclass(frozen=True)
class GenerationResult:
    """Outcome of a single local LLM text-generation call."""

    status: str  # "success" or "error"
    text: str
    model: str
    latency_seconds: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    message: str = ""


def _validate_localhost_url(base_url: str) -> None:
    """Ensure the Ollama endpoint stays strictly on localhost for privacy."""
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or (parsed.hostname or "").lower() not in _LOCALHOST_HOSTS:
        raise ValueError(
            f"Refusing non-local Ollama URL '{base_url}'. Only localhost endpoints are permitted."
        )


def _extract_model_names(list_response: Any) -> list[str]:
    """Extract model name strings from an ollama.Client.list() response."""
    models = getattr(list_response, "models", None)
    if models is None and isinstance(list_response, dict):
        models = list_response.get("models", [])
    names: list[str] = []
    for item in models or []:
        name = getattr(item, "model", None) or getattr(item, "name", None)
        if name is None and isinstance(item, dict):
            name = item.get("model") or item.get("name")
        if name:
            names.append(str(name))
    return names


class LocalLLMClient:
    """Beginner-friendly wrapper around the local Ollama Python client."""

    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
    ) -> None:
        _validate_localhost_url(settings.ollama_base_url)
        self.settings = settings
        self._client = (
            client
            if client is not None
            else ollama.Client(
                host=settings.ollama_base_url,
                timeout=settings.ollama_timeout_seconds,
            )
        )

    def check_ollama_available(self) -> tuple[bool, list[str], str]:
        """Return (is_running, available_models, status_message)."""
        try:
            response = self._client.list()
            names = _extract_model_names(response)
            return True, names, f"Ollama is running on {self.settings.ollama_base_url}."
        except httpx.TimeoutException:
            return False, [], "Timed out connecting to local Ollama service."
        except (httpx.ConnectError, ConnectionError, OSError):
            return (
                False,
                [],
                f"Local Ollama service is not reachable at {self.settings.ollama_base_url}. "
                "Start Ollama and try again.",
            )
        except ollama.ResponseError as exc:
            return False, [], f"Ollama returned an error ({exc.status_code}): {exc.error}"
        except Exception as exc:
            return False, [], f"Unexpected error checking Ollama: {exc}"

    def is_model_available(self, model_name: str | None = None) -> tuple[bool, str]:
        """Check whether the requested model is already downloaded in Ollama."""
        target = (model_name or self.settings.ollama_model).strip()
        is_running, models, status_msg = self.check_ollama_available()
        if not is_running:
            return False, status_msg

        if target in models or (":" not in target and f"{target}:latest" in models):
            return True, f"Model '{target}' is available locally."

        return (
            False,
            f"Model '{target}' is not installed locally in Ollama. "
            f"Installed models: {models or ['none']}.",
        )

    def get_status(self, model_name: str | None = None) -> OllamaHealthStatus:
        """Return combined service and model availability status."""
        target = (model_name or self.settings.ollama_model).strip()
        is_running, models, status_msg = self.check_ollama_available()
        if not is_running:
            return OllamaHealthStatus(
                is_running=False,
                available_models=[],
                model_available=False,
                message=status_msg,
            )

        model_ok = target in models or (":" not in target and f"{target}:latest" in models)
        msg = (
            f"Connected to {self.settings.ollama_base_url}; '{target}' is ready."
            if model_ok
            else f"Connected to {self.settings.ollama_base_url}, but model '{target}' was not found."
        )
        return OllamaHealthStatus(
            is_running=True,
            available_models=models,
            model_available=model_ok,
            message=msg,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        model_name: str | None = None,
        temperature: float | None = None,
        num_ctx: int | None = None,
        max_tokens: int | None = None,
        keep_alive: str | int | None = None,
        embedder: Any | None = None,
    ) -> GenerationResult:
        """Send a prompt to the local Ollama model and return generated text."""
        target_model = (model_name or self.settings.ollama_model).strip()
        cleaned_prompt = (prompt or "").strip()
        if not cleaned_prompt:
            return GenerationResult(
                status="error",
                text="",
                model=target_model,
                latency_seconds=0.0,
                message="Prompt cannot be empty.",
            )

        # Free CPU RAM from the embedding model before loading the LLM if needed.
        if embedder is not None and getattr(embedder, "is_loaded", False):
            embedder.unload()

        model_ok, avail_msg = self.is_model_available(target_model)
        if not model_ok:
            return GenerationResult(
                status="error",
                text="",
                model=target_model,
                latency_seconds=0.0,
                message=avail_msg,
            )

        messages: list[dict[str, str]] = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": cleaned_prompt})

        options = {
            "temperature": (
                self.settings.ollama_temperature if temperature is None else temperature
            ),
            "num_ctx": self.settings.ollama_num_ctx if num_ctx is None else num_ctx,
            "num_predict": (
                self.settings.ollama_max_tokens if max_tokens is None else max_tokens
            ),
        }
        effective_keep_alive = (
            self.settings.ollama_keep_alive if keep_alive is None else keep_alive
        )

        start = time.perf_counter()
        try:
            response = self._client.chat(
                model=target_model,
                messages=messages,
                options=options,
                keep_alive=effective_keep_alive,
            )
            elapsed = time.perf_counter() - start
        except (httpx.TimeoutException, TimeoutError):
            elapsed = time.perf_counter() - start
            return GenerationResult(
                status="error",
                text="",
                model=target_model,
                latency_seconds=elapsed,
                message=(
                    f"Request to '{target_model}' timed out after {elapsed:.2f}s. "
                    "Try a shorter prompt or lower context window."
                ),
            )
        except (httpx.ConnectError, ConnectionError, OSError):
            elapsed = time.perf_counter() - start
            return GenerationResult(
                status="error",
                text="",
                model=target_model,
                latency_seconds=elapsed,
                message=f"Lost connection to local Ollama at {self.settings.ollama_base_url}.",
            )
        except ollama.ResponseError as exc:
            elapsed = time.perf_counter() - start
            err_text = str(exc.error or exc)
            if "memory" in err_text.lower() or "oom" in err_text.lower():
                friendly = (
                    f"Insufficient memory to run '{target_model}': {err_text}. "
                    "Try unloading other models or lowering num_ctx."
                )
            else:
                friendly = f"Ollama generation failed ({exc.status_code}): {err_text}"
            return GenerationResult(
                status="error",
                text="",
                model=target_model,
                latency_seconds=elapsed,
                message=friendly,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - start
            return GenerationResult(
                status="error",
                text="",
                model=target_model,
                latency_seconds=elapsed,
                message=f"Unexpected generation error: {exc}",
            )

        content = ""
        if hasattr(response, "message") and response.message is not None:
            content = str(getattr(response.message, "content", "") or "").strip()
        elif isinstance(response, dict):
            content = str(response.get("message", {}).get("content", "") or "").strip()

        prompt_tokens = int(getattr(response, "prompt_eval_count", 0) or 0)
        completion_tokens = int(getattr(response, "eval_count", 0) or 0)

        if not content:
            return GenerationResult(
                status="error",
                text="",
                model=target_model,
                latency_seconds=elapsed,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                message=f"Model '{target_model}' returned an empty response.",
            )

        return GenerationResult(
            status="success",
            text=content,
            model=target_model,
            latency_seconds=elapsed,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            message="Response generated locally.",
        )

    def unload_model(self, model_name: str | None = None) -> tuple[bool, str]:
        """Ask Ollama to unload the model from VRAM/RAM immediately (keep_alive=0)."""
        target_model = (model_name or self.settings.ollama_model).strip()
        try:
            self._client.chat(model=target_model, messages=[], keep_alive=0)
            return True, f"Unloaded '{target_model}' from memory."
        except (httpx.ConnectError, ConnectionError, OSError):
            return False, "Ollama service is not running; nothing to unload."
        except httpx.TimeoutException:
            return False, f"Timed out while unloading '{target_model}'."
        except ollama.ResponseError as exc:
            return False, f"Failed to unload '{target_model}': {exc.error}"
        except Exception as exc:
            return False, f"Unexpected error unloading '{target_model}': {exc}"
