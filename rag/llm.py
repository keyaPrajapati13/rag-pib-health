"""Thin LLM wrappers. Providers are imported lazily so only the one you use
needs to be installed / configured.

* ``openai``    - any OpenAI-compatible chat-completions endpoint: OpenAI, Groq,
                  Google Gemini (OpenAI-compatible URL), Ollama, OpenRouter ...
* ``anthropic`` - Claude via the Anthropic Messages API
* ``none``      - retrieval only (no generation)
"""

from __future__ import annotations

from typing import Protocol

from .config import Config


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    def generate(self, system: str, user: str) -> str: ...


class OpenAICompatibleLLM:
    def __init__(self, model: str, api_key: str, base_url: str = "", max_tokens: int = 500) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise LLMError("The 'openai' package is not installed. Run: pip install -r requirements.txt") from exc
        local = any(h in base_url for h in ("localhost", "127.0.0.1"))
        if not api_key and not local:
            raise LLMError("No API key found. Set LLM_API_KEY (or OPENAI_API_KEY) in your .env file.")
        self.name = f"openai-compatible:{model}"
        self.model = model
        self.max_tokens = max_tokens
        self.client = OpenAI(api_key=api_key or "not-needed", base_url=base_url or None)

    def generate(self, system: str, user: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,
            max_tokens=self.max_tokens,
        )
        content = response.choices[0].message.content
        return (content or "").strip()


class AnthropicLLM:
    def __init__(self, model: str, api_key: str, max_tokens: int = 500) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise LLMError("The 'anthropic' package is not installed. Run: pip install -r requirements.txt") from exc
        if not api_key:
            raise LLMError("No API key found. Set ANTHROPIC_API_KEY (or LLM_API_KEY) in your .env file.")
        self.name = f"anthropic:{model}"
        self.model = model
        self.max_tokens = max_tokens
        self.client = anthropic.Anthropic(api_key=api_key)

    def generate(self, system: str, user: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=0,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in response.content if getattr(b, "type", "") == "text").strip()


def build_llm(cfg: Config):
    """Return an LLM client, or ``None`` when generation is disabled."""
    if cfg.llm_provider == "none":
        return None
    if cfg.llm_provider == "openai":
        return OpenAICompatibleLLM(cfg.llm_model, cfg.llm_api_key, cfg.llm_base_url, cfg.llm_max_tokens)
    if cfg.llm_provider == "anthropic":
        return AnthropicLLM(cfg.llm_model, cfg.llm_api_key, cfg.llm_max_tokens)
    raise LLMError(f"Unknown LLM provider {cfg.llm_provider!r}")
