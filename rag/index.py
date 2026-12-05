"""A tiny persistent vector index (NumPy matrix + JSON metadata).

For ~20 chunks an exhaustive dot-product search is exact and instantaneous,
so no vector database is needed. Files written to ``data/index/``:

* ``embeddings.npy``  - float32 matrix, shape (n_chunks, dim), rows L2-normalised
* ``chunks.json``     - chunk id, title, headings, text, word count (same row order)
* ``index_meta.json`` - embedding model, dimension, chunk settings, source hash
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from .chunking import Chunk, check_chunks, chunk_document
from .config import Config
from .embeddings import Embedder

log = logging.getLogger(__name__)


class IndexNotReadyError(RuntimeError):
    """Raised when the index is missing, stale or inconsistent."""


@dataclass
class SearchHit:
    rank: int
    score: float
    chunk: Chunk


class VectorIndex:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, meta: dict) -> None:
        if len(chunks) != embeddings.shape[0]:
            raise IndexNotReadyError(
                f"{len(chunks)} chunks but {embeddings.shape[0]} embeddings - rebuild the index."
            )
        self.chunks = chunks
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.meta = meta

    # --------------------------------------------------------------- search
    def search(self, query_embedding: np.ndarray, k: int = 5) -> list[SearchHit]:
        """Top-k chunks by cosine similarity (vectors are normalised -> dot product)."""
        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.embeddings.shape[1]:
            raise IndexNotReadyError(
                f"Query dimension {query.shape[0]} != index dimension {self.embeddings.shape[1]}. "
                "The index was built with a different embedding model - rebuild it."
            )
        norm = float(np.linalg.norm(query))
        if norm > 0:
            query = query / norm
        scores = self.embeddings @ query
        # sort by score (desc); ties broken by chunk order so results are deterministic
        order = np.lexsort((np.arange(len(scores)), -scores))[: max(1, k)]
        return [SearchHit(rank=r + 1, score=float(scores[i]), chunk=self.chunks[i]) for r, i in enumerate(order)]

    # ---------------------------------------------------------- persistence
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.embeddings)
        (directory / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (directory / "index_meta.json").write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "VectorIndex":
        files = [directory / n for n in ("embeddings.npy", "chunks.json", "index_meta.json")]
        if not all(f.exists() for f in files):
            raise IndexNotReadyError(
                f"No index found in {directory}. Build it first with:  python -m rag build"
            )
        embeddings = np.load(files[0], allow_pickle=False)
        chunks = [Chunk.from_dict(d) for d in json.loads(files[1].read_text(encoding="utf-8"))]
        meta = json.loads(files[2].read_text(encoding="utf-8"))
        return cls(chunks, embeddings, meta)

    # ---------------------------------------------------------------- build
    @classmethod
    def build(
        cls,
        chunks: list[Chunk],
        embedder: Embedder,
        source_sha256: str = "",
        chunk_params: Optional[dict] = None,
    ) -> "VectorIndex":
        if not chunks:
            raise IndexNotReadyError("Nothing to index: the document produced no chunks.")
        embeddings = embedder.embed_documents([c.embedding_text for c in chunks])

        meta = {
            "embedding_model": embedder.model_name,
            "dimension": int(embeddings.shape[1]),
            "num_chunks": len(chunks),
            "chunk_params": chunk_params or {},
            "source_sha256": source_sha256,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "chunks_over_token_limit": [],
        }
        # Warn if the embedding model would silently truncate any chunk.
        counter = getattr(embedder, "token_count", None)
        limit = getattr(embedder, "max_tokens", None)
        if callable(counter) and limit:
            meta["max_tokens"] = int(limit)
            meta["chunks_over_token_limit"] = [
                c.id for c in chunks if counter(c.embedding_text) > limit
            ]
            if meta["chunks_over_token_limit"]:
                log.warning(
                    "%d chunk(s) exceed the model's %d-token window and will be truncated when "
                    "embedded (the full text is still sent to the LLM): %s. Lower CHUNK_MAX_WORDS "
                    "or use a longer-context embedding model.",
                    len(meta["chunks_over_token_limit"]), limit, ", ".join(meta["chunks_over_token_limit"]),
                )
        return cls(chunks, embeddings, meta)


def build_and_save_index(cfg: Config, embedder: Optional[Embedder] = None) -> tuple[VectorIndex, list[str]]:
    """Chunk the processed document, embed the chunks and write the index to disk.

    Returns (index, warnings).
    """
    path = cfg.processed_text_path
    if not path.exists():
        raise IndexNotReadyError(f"{path} not found. Run ingestion first:  python -m rag ingest")
    text = path.read_text(encoding="utf-8")

    result = chunk_document(text, cfg.chunk_min_words, cfg.chunk_target_words, cfg.chunk_max_words)
    warnings = list(result.warnings)
    warnings += check_chunks(result.chunks, cfg.chunk_min_words, cfg.chunk_max_words)

    if embedder is None:
        from .embeddings import SentenceTransformerEmbedder

        embedder = SentenceTransformerEmbedder(cfg.embedding_model)

    index = VectorIndex.build(
        result.chunks,
        embedder,
        source_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        chunk_params={
            "min_words": cfg.chunk_min_words,
            "target_words": cfg.chunk_target_words,
            "max_words": cfg.chunk_max_words,
        },
    )
    index.save(cfg.index_dir)
    return index, warnings
