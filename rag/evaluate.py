"""Retrieval evaluation: does the top-k contain the passage that answers the question?

``eval/questions.json`` lists questions with an ``evidence`` phrase that appears
verbatim in the source document. A retrieval is a *hit* at rank r if the r-th
retrieved chunk is the first one containing that phrase.
Questions with ``evidence: null`` are out-of-scope probes and are skipped here
(try them with ``python -m rag ask`` to check the assistant refuses to guess).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .pipeline import RAGPipeline


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


@dataclass
class EvalRow:
    question: str
    evidence: str
    rank: Optional[int]  # 1-based rank of the first chunk containing the evidence; None = miss


def evaluate_retrieval(pipeline: RAGPipeline, questions_path: Path, k: int) -> list[EvalRow]:
    items = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    rows: list[EvalRow] = []
    for item in items:
        evidence = item.get("evidence")
        if not evidence:
            continue
        hits = pipeline.retrieve(item["question"], k)
        rank = next((h.rank for h in hits if _norm(evidence) in _norm(h.chunk.text)), None)
        rows.append(EvalRow(item["question"], evidence, rank))
    return rows


def summarise(rows: list[EvalRow], k: int) -> dict:
    n = len(rows) or 1
    hits = [r for r in rows if r.rank is not None]
    return {
        "questions": len(rows),
        f"hit@{k}": len(hits) / n,
        "hit@1": sum(1 for r in rows if r.rank == 1) / n,
        "mrr": sum(1 / r.rank for r in hits) / n,
    }
