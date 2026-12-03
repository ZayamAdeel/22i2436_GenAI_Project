"""LLM backends. Default: a local model through Ollama. A mock backend is used in tests.

No model is trained; the LLM only (a) rewrites eligibility clauses in plain language and
(b) answers questions from retrieved passages. Both outputs are validated afterwards.
"""
from __future__ import annotations

import json
from typing import Callable, Protocol

import requests

from . import config


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    def generate_json(self, system: str, user: str, schema: dict, max_tokens: int = 600) -> dict: ...


class OllamaLLM:
    def __init__(self, model: str = config.OLLAMA_MODEL, host: str = config.OLLAMA_HOST,
                 embed_model: str = config.OLLAMA_EMBED_MODEL, num_ctx: int = config.OLLAMA_NUM_CTX):
        self.model, self.host, self.embed_model, self.num_ctx = model, host.rstrip("/"), embed_model, num_ctx
        self.name = f"ollama:{model}"

    # -- health ---------------------------------------------------------------------------
    def status(self) -> tuple[bool, str]:
        """(ok, message). Checks the server is up and the models are pulled."""
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=5)
            r.raise_for_status()
        except requests.RequestException as e:
            return False, f"Cannot reach Ollama at {self.host} ({e.__class__.__name__}). Start it with `ollama serve`."
        have = {m.get("name", "") for m in r.json().get("models", [])}
        def present(n): return any(h == n or h.startswith(n + ":") or h.split(":")[0] == n.split(":")[0] and ":" not in n for h in have)
        missing = [m for m in (self.model, self.embed_model) if not present(m)]
        if missing:
            return False, "Missing model(s): " + ", ".join(f"`ollama pull {m}`" for m in missing)
        return True, f"Ollama ready ({self.model}, {self.embed_model})."

    # -- generation -------------------------------------------------------------------------
    def generate_json(self, system: str, user: str, schema: dict, max_tokens: int = 600) -> dict:
        payload = {
            "model": self.model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "format": schema,   # structured outputs: the server constrains the reply to this JSON schema
            "options": {"temperature": config.LLM_TEMPERATURE, "num_ctx": self.num_ctx, "num_predict": max_tokens},
        }
        try:
            r = requests.post(f"{self.host}/api/chat", json=payload, timeout=config.OLLAMA_TIMEOUT_S)
            if r.status_code == 400:            # older Ollama without schema support: fall back to plain JSON mode
                payload["format"] = "json"
                r = requests.post(f"{self.host}/api/chat", json=payload, timeout=config.OLLAMA_TIMEOUT_S)
            r.raise_for_status()
            content = r.json()["message"]["content"]
        except requests.RequestException as e:
            raise LLMError(f"Ollama request failed: {e}") from e
        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            raise LLMError(f"Model did not return valid JSON: {content[:200]!r}") from e

    # -- embeddings ---------------------------------------------------------------------------
    def embed(self, texts: list[str], batch: int = 32) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), batch):
            try:
                r = requests.post(f"{self.host}/api/embed", json={"model": self.embed_model, "input": texts[i:i + batch]},
                                  timeout=config.OLLAMA_TIMEOUT_S)
                r.raise_for_status()
                out += r.json()["embeddings"]
            except (requests.RequestException, KeyError) as e:
                raise LLMError(f"Embedding request failed: {e}") from e
        return out


class MockLLM:
    """Deterministic stand-in for tests: `handler(system, user, schema) -> dict`."""
    name = "mock"

    def __init__(self, handler: Callable[[str, str, dict], dict]):
        self.handler = handler
        self.calls: list[tuple[str, str]] = []

    def generate_json(self, system, user, schema, max_tokens=600):
        self.calls.append((system, user))
        return self.handler(system, user, schema)
