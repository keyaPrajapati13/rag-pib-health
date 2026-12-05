"""End-to-end RAG: embed question -> top-k chunks -> prompt -> LLM answer."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from .config import Config
from .embeddings import Embedder
from .index import SearchHit, VectorIndex
from .prompts import NOT_FOUND, SYSTEM_PROMPT, build_user_prompt

log = logging.getLogger(__name__)

NO_LLM_NOTE = (
    "(Answer generation is disabled - set LLM_PROVIDER and an API key in .env. "
    "Showing the retrieved passages only.)"
)


@dataclass
class Answer:
    question: str
    text: str
    sources: list[SearchHit] = field(default_factory=list)
    llm_name: Optional[str] = None
    llm_error: Optional[str] = None


class RAGPipeline:
    def __init__(
        self,
        index: VectorIndex,
        embedder: Embedder,
        llm=None,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> None:
        indexed_model = index.meta.get("embedding_model")
        if indexed_model and indexed_model != embedder.model_name:
            raise RuntimeError(
                f"The index was built with '{indexed_model}' but the current embedding model is "
                f"'{embedder.model_name}'. Rebuild it with:  python -m rag index"
            )
        self.index, self.embedder, self.llm = index, embedder, llm
        self.top_k, self.min_score = top_k, min_score

    @classmethod
    def from_config(cls, cfg: Config, use_llm: bool = True) -> "RAGPipeline":
        from .embeddings import SentenceTransformerEmbedder
        from .llm import build_llm

        index = VectorIndex.load(cfg.index_dir)
        embedder = SentenceTransformerEmbedder(cfg.embedding_model)
        llm = build_llm(cfg) if use_llm else None
        return cls(index, embedder, llm, cfg.top_k, cfg.min_score)

    # ------------------------------------------------------------- retrieval
    def retrieve(self, question: str, k: Optional[int] = None) -> list[SearchHit]:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")
        hits = self.index.search(self.embedder.embed_query(question), k or self.top_k)
        return [h for h in hits if h.score >= self.min_score]

    # ---------------------------------------------------------------- answer
    def answer(self, question: str, k: Optional[int] = None) -> Answer:
        hits = self.retrieve(question, k)
        if not hits:
            return Answer(question, NOT_FOUND, [], getattr(self.llm, "name", None))
        if self.llm is None:
            return Answer(question, NO_LLM_NOTE, hits)

        try:
            text = self.llm.generate(SYSTEM_PROMPT, build_user_prompt(question, hits))
        except Exception as exc:  # network / quota / auth problems must not crash the UI
            log.error("LLM call failed: %s", exc)
            return Answer(
                question,
                "The language model call failed, so only the retrieved passages are shown.",
                hits,
                self.llm.name,
                llm_error=f"{type(exc).__name__}: {exc}",
            )
        return Answer(question, text or NOT_FOUND, hits, self.llm.name)
