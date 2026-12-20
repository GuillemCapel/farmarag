"""LLM backends. All of them are free to run:

* ``ollama``  – local models through Ollama (default, e.g. ``qwen2.5:3b``).
* ``openai``  – any OpenAI-compatible server: LM Studio, llama.cpp server, vLLM...
"""

from __future__ import annotations

from typing import Protocol

import httpx

from farmarag.config import Settings


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    def generate(self, system: str, user: str) -> str: ...


class OllamaLLM:
    def __init__(self, model: str, base_url: str, *, temperature: float = 0.0, timeout_s=120.0):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.name = f"ollama:{model}"
        self._client = httpx.Client(timeout=timeout_s)

    def generate(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": self.temperature, "num_ctx": 8192},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        try:
            resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            return resp.json()["message"]["content"].strip()
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise LLMError(
                f"Ollama call failed ({exc}). Is Ollama running and is the model pulled? "
                f"Try: ollama pull {self.model}"
            ) from exc


class OpenAICompatibleLLM:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        *,
        temperature: float = 0.0,
        timeout_s: float = 120.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.name = f"openai-compatible:{model}"
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(timeout=timeout_s, headers=headers)

    def generate(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        try:
            resp = self._client.post(f"{self.base_url}/chat/completions", json=payload)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"OpenAI-compatible call failed: {exc}") from exc


def build_llm(settings: Settings) -> LLM | None:
    """Return the configured LLM, or ``None`` for the extractive (LLM-free) mode."""
    if settings.llm_provider == "extractive":
        return None
    if settings.llm_provider == "ollama":
        return OllamaLLM(
            settings.llm_model,
            settings.ollama_url,
            temperature=settings.llm_temperature,
            timeout_s=settings.llm_timeout_s,
        )
    if settings.llm_provider == "openai":
        return OpenAICompatibleLLM(
            settings.llm_model,
            settings.openai_base_url,
            settings.openai_api_key,
            temperature=settings.llm_temperature,
            timeout_s=settings.llm_timeout_s,
        )
    raise ValueError(f"Unknown LLM provider {settings.llm_provider!r}")
