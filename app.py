"""Streamlit UI:  streamlit run app.py"""

from __future__ import annotations

import streamlit as st

from rag.config import Config
from rag.index import IndexNotReadyError
from rag.llm import LLMError
from rag.pipeline import RAGPipeline

st.set_page_config(page_title="India's Health Transformation - RAG Q&A", page_icon="🩺", layout="centered")


@st.cache_resource(show_spinner="Loading embedding model and index...")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline.from_config(Config.from_env(), use_llm=True)


def build_index_now() -> None:
    from rag.ingest import run_ingest
    from rag.index import build_and_save_index

    cfg = Config.from_env()
    with st.spinner("Downloading the PIB page and building the index (first run downloads the embedding model)..."):
        result = run_ingest(cfg)
        build_and_save_index(cfg)
    st.success(f"Index built (ingestion method: {result.method}).")
    st.cache_resource.clear()


st.title("🩺 India's Health Transformation")
st.caption("Ask questions about the PIB backgrounder. Answers are generated only from that document.")

cfg = Config.from_env()
if not (cfg.index_dir / "embeddings.npy").exists():
    st.warning("No index found yet.")
    if st.button("Build index now"):
        build_index_now()
        st.rerun()
    st.stop()

try:
    pipeline = load_pipeline()
except (IndexNotReadyError, LLMError, RuntimeError) as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, cfg.top_k)
    st.write(f"**Embedding model:** `{pipeline.index.meta.get('embedding_model')}`")
    st.write(f"**LLM:** `{pipeline.llm.name if pipeline.llm else 'disabled (retrieval only)'}`")
    st.write(f"**Chunks indexed:** {len(pipeline.index.chunks)}")

with st.form("ask"):
    question = st.text_input("Your question", placeholder="e.g. How much insurance cover does AB-PMJAY give per family?")
    submitted = st.form_submit_button("Ask")

if submitted:
    if not question.strip():
        st.info("Please type a question.")
    else:
        with st.spinner("Searching and generating an answer..."):
            answer = pipeline.answer(question, k=top_k)
        st.subheader("Answer")
        st.write(answer.text)
        if answer.llm_error:
            st.error(f"LLM error: {answer.llm_error}")
        if answer.sources:
            st.subheader("Sources used")
            st.caption("Numbers match the [1], [2]... citations in the answer.")
            for hit in answer.sources:
                with st.expander(f"[{hit.rank}] {hit.chunk.title}  -  similarity {hit.score:.3f}"):
                    st.caption(f"{hit.chunk.id} - {hit.chunk.word_count} words")
                    st.text(hit.chunk.text)
