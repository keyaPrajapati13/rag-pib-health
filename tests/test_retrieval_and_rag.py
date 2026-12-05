import json

import numpy as np
import pytest

from rag.evaluate import evaluate_retrieval, summarise
from rag.index import IndexNotReadyError, VectorIndex, build_and_save_index
from rag.pipeline import NO_LLM_NOTE, RAGPipeline
from rag.prompts import NOT_FOUND, SYSTEM_PROMPT, build_user_prompt
from tests.conftest import FakeLLM, HashingEmbedder


@pytest.fixture()
def built(cfg, snapshot_text, embedder):
    cfg.processed_dir.mkdir(parents=True)
    cfg.processed_text_path.write_text(snapshot_text, encoding="utf-8")
    index, warnings = build_and_save_index(cfg, embedder)
    assert warnings == []
    return cfg, index


def test_index_roundtrip(built):
    cfg, index = built
    loaded = VectorIndex.load(cfg.index_dir)
    assert [c.id for c in loaded.chunks] == [c.id for c in index.chunks]
    assert np.allclose(loaded.embeddings, index.embeddings)
    assert loaded.meta["embedding_model"] == "test-hashing-embedder"
    assert loaded.meta["num_chunks"] == len(index.chunks)
    assert len(loaded.meta["source_sha256"]) == 64


def test_load_missing_index_gives_helpful_error(cfg):
    with pytest.raises(IndexNotReadyError, match="python -m rag build"):
        VectorIndex.load(cfg.index_dir)


def test_search_returns_sorted_cosine_scores(built, embedder):
    _, index = built
    hits = index.search(embedder.embed_query("insurance cover per family AB-PMJAY"), k=5)
    assert [h.rank for h in hits] == [1, 2, 3, 4, 5]
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0001 <= s <= 1.0001 for s in scores)


def test_search_finds_right_chunk(built, embedder):
    _, index = built
    hits = index.search(embedder.embed_query("What is the toll-free National Tobacco QuitLine number?"), k=1)
    assert "1800-112-356" in hits[0].chunk.text


def test_dimension_mismatch_is_detected(built):
    _, index = built
    with pytest.raises(IndexNotReadyError, match="rebuild"):
        index.search(np.ones(7, dtype=np.float32), k=3)


def test_pipeline_rejects_index_from_other_model(built):
    _, index = built

    class Other(HashingEmbedder):
        model_name = "some-other-model"

    with pytest.raises(RuntimeError, match="Rebuild"):
        RAGPipeline(index, Other(), None)


def test_prompt_contains_question_and_numbered_context(built, embedder):
    _, index = built
    hits = index.search(embedder.embed_query("12 free services"), k=3)
    prompt = build_user_prompt("How many free services?", hits)
    assert "Question: How many free services?" in prompt
    for n in (1, 2, 3):
        assert f"[{n}] Section:" in prompt
    assert hits[0].chunk.text in prompt
    assert "ONLY" in SYSTEM_PROMPT and NOT_FOUND in SYSTEM_PROMPT


def test_pipeline_answer_with_llm(built, embedder):
    _, index = built
    llm = FakeLLM("Each AAM offers 12 free services [1].")
    pipe = RAGPipeline(index, embedder, llm, top_k=4)
    answer = pipe.answer("How many free services does each Ayushman Arogya Mandir offer?")
    assert answer.text == "Each AAM offers 12 free services [1]."
    assert len(answer.sources) == 4 and len(llm.calls) == 1
    system, user = llm.calls[0]
    assert "12 free services" in user and "Question:" in user
    assert answer.llm_name == "fake-llm" and answer.llm_error is None


def test_pipeline_without_llm_returns_sources_only(built, embedder):
    _, index = built
    answer = RAGPipeline(index, embedder, None).answer("dialysis")
    assert answer.text == NO_LLM_NOTE and answer.sources


def test_llm_failure_is_handled(built, embedder):
    _, index = built

    class Broken:
        name = "broken"

        def generate(self, system, user):
            raise ConnectionError("network down")

    answer = RAGPipeline(index, embedder, Broken()).answer("dialysis")
    assert "failed" in answer.text and "network down" in answer.llm_error and answer.sources


def test_min_score_returns_not_found_without_calling_llm(built, embedder):
    _, index = built
    llm = FakeLLM()
    answer = RAGPipeline(index, embedder, llm, min_score=0.99).answer("zzzz qqqq unrelated")
    assert answer.text == NOT_FOUND and answer.sources == [] and llm.calls == []


def test_empty_question_rejected(built, embedder):
    _, index = built
    with pytest.raises(ValueError):
        RAGPipeline(index, embedder, None).answer("   ")


def test_eval_questions_are_valid_and_retrievable(built, embedder, snapshot_text):
    cfg, index = built
    import re
    from pathlib import Path

    qpath = Path(__file__).resolve().parent.parent / "eval" / "questions.json"
    items = json.loads(qpath.read_text(encoding="utf-8"))
    norm = lambda s: re.sub(r"\s+", " ", s).lower()
    for item in items:  # every evidence phrase really is in the document
        if item["evidence"]:
            assert norm(item["evidence"]) in norm(snapshot_text), item["question"]
    rows = evaluate_retrieval(RAGPipeline(index, embedder, None), qpath, k=5)
    stats = summarise(rows, 5)
    assert stats["questions"] == sum(1 for i in items if i["evidence"])
    assert stats["hit@5"] >= 0.7  # sanity floor with the crude test embedder
