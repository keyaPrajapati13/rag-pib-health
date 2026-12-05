"""Embedding backends.

The pipeline only needs the small ``Embedder`` interface below, so tests can
swap in a deterministic fake and the real model is loaded lazily.
"""

from __future__ import annotations

import logging
from typing import Optional, Protocol

import numpy as np

log = logging.getLogger(__name__)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    model_name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def default_prefixes(model_name: str) -> tuple[str, str]:
    """(query_prefix, document_prefix) recommended by the model authors."""
    name = model_name.lower()
    if "bge" in name and "m3" not in name:
        return BGE_QUERY_PREFIX, ""
    if "e5" in name:
        return "query: ", "passage: "
    return "", ""


class SentenceTransformerEmbedder:
    """Local embedding model served through the ``sentence-transformers`` library.

    Vectors are L2-normalised, so cosine similarity == dot product.
    """

    def __init__(self, model_name: str, device: Optional[str] = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "sentence-transformers is not installed. Run: pip install -r requirements.txt"
            ) from exc
        log.info("Loading embedding model %s (first run downloads it)...", model_name)
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.query_prefix, self.doc_prefix = default_prefixes(model_name)

    # ------------------------------------------------------------------ API
    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.query_prefix + text])[0]

    # ------------------------------------------------------ truncation check
    @property
    def max_tokens(self) -> int:
        return int(self.model.max_seq_length)

    def token_count(self, text: str) -> int:
        return len(self.model.tokenizer(self.doc_prefix + text, add_special_tokens=True)["input_ids"])
