"""Central configuration. Every setting can be overridden with an environment
variable (or a ``.env`` file in the project root); see ``.env.example``."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIB_URL = "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2269699&reg=48&lang=2"
DOC_SLUG = "pib_health_transformation"

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
VALID_PROVIDERS = ("openai", "anthropic", "none")
DEFAULT_LLM_MODELS = {"openai": "gpt-4o-mini", "anthropic": "claude-haiku-5-5"}

# The assignment asks for chunks of 200-500 words.
SPEC_MIN_WORDS = 200
SPEC_MAX_WORDS = 500


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv is optional at runtime
        return
    load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class Config:
    source_url: str = PIB_URL
    data_dir: Path = PROJECT_ROOT / "data"

    # chunking (words)
    chunk_min_words: int = 200
    chunk_target_words: int = 260
    chunk_max_words: int = 320

    # retrieval
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    top_k: int = 5
    min_score: float = 0.0

    # generation
    llm_provider: str = "none"
    llm_model: str = ""
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_max_tokens: int = 500

    # ------------------------------------------------------------------ paths
    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def snapshot_dir(self) -> Path:
        return self.data_dir / "snapshot"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def raw_html_path(self) -> Path:
        return self.raw_dir / f"{DOC_SLUG}.html"

    @property
    def processed_text_path(self) -> Path:
        return self.processed_dir / f"{DOC_SLUG}.txt"

    @property
    def processed_meta_path(self) -> Path:
        return self.processed_dir / f"{DOC_SLUG}.meta.json"

    @property
    def snapshot_text_path(self) -> Path:
        return self.snapshot_dir / f"{DOC_SLUG}.txt"

    # ------------------------------------------------------------- validation
    def validate(self) -> "Config":
        if not (1 <= self.chunk_min_words < self.chunk_target_words <= self.chunk_max_words):
            raise ValueError(
                "Chunk sizes must satisfy min < target <= max "
                f"(got {self.chunk_min_words}/{self.chunk_target_words}/{self.chunk_max_words})."
            )
        if self.chunk_max_words > SPEC_MAX_WORDS:
            raise ValueError(f"CHUNK_MAX_WORDS may not exceed {SPEC_MAX_WORDS} (assignment limit).")
        if self.top_k < 1:
            raise ValueError("TOP_K must be >= 1.")
        if self.llm_provider not in VALID_PROVIDERS:
            raise ValueError(
                f"LLM_PROVIDER must be one of {VALID_PROVIDERS}, got {self.llm_provider!r}."
            )
        return self

    @classmethod
    def from_env(cls) -> "Config":
        _load_dotenv()

        provider = os.getenv("LLM_PROVIDER", "").strip().lower()
        if not provider:  # auto-detect from whichever key is present
            if os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"):
                provider = "openai"
            elif os.getenv("ANTHROPIC_API_KEY"):
                provider = "anthropic"
            else:
                provider = "none"

        if provider == "anthropic":
            api_key = os.getenv("LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or ""
            base_url = os.getenv("LLM_BASE_URL", "")
        else:
            api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
            base_url = os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or ""

        cfg = cls(
            chunk_min_words=_env_int("CHUNK_MIN_WORDS", 200),
            chunk_target_words=_env_int("CHUNK_TARGET_WORDS", 260),
            chunk_max_words=_env_int("CHUNK_MAX_WORDS", 320),
            embedding_model=os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL,
            top_k=_env_int("TOP_K", 5),
            min_score=_env_float("MIN_SCORE", 0.0),
            llm_provider=provider,
            llm_model=os.getenv("LLM_MODEL", "").strip() or DEFAULT_LLM_MODELS.get(provider, ""),
            llm_api_key=api_key.strip(),
            llm_base_url=base_url.strip(),
            llm_max_tokens=_env_int("LLM_MAX_TOKENS", 500),
        )
        return cfg.validate()
