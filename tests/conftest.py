import hashlib
import re
from pathlib import Path

import numpy as np
import pytest

from rag.config import Config

SNAPSHOT = Path(__file__).resolve().parent.parent / "data" / "snapshot" / "pib_health_transformation.txt"
STOP = set("the of and a an in to is are was were for on with by as at from that this it its be has have how what which who when where many much do does did".split())


class HashingEmbedder:
    """Deterministic bag-of-words embedder used only in tests (no model download)."""

    model_name = "test-hashing-embedder"

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            if tok in STOP:
                continue
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    name = "fake-llm"

    def __init__(self, reply="Fake answer [1]."):
        self.reply, self.calls = reply, []

    def generate(self, system, user):
        self.calls.append((system, user))
        return self.reply


@pytest.fixture(scope="session")
def snapshot_text():
    return SNAPSHOT.read_text(encoding="utf-8")


@pytest.fixture()
def cfg(tmp_path):
    return Config(data_dir=tmp_path / "data").validate()


@pytest.fixture()
def embedder():
    return HashingEmbedder()
