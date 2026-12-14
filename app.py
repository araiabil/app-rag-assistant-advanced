"""Local Streamlit interface for fictional application security policies."""

import json
from pathlib import Path

import streamlit as st

from rag.generation import DEFAULT_BASE_URL, DEFAULT_MODEL, generate_answer
from rag.hybrid import DEFAULT_MIN_SCORE, HybridRetriever


ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Application security policy assistant", page_icon="📚")
st.title("Application security policy assistant")
st.warning("Fictional example policies only — not your organization's rules. Do not rely on these answers for compliance or security decisions.")
st.caption("Hybrid retrieval and local answer generation. Answers may be inaccurate; check the sources.")


@st.cache_resource(show_spinner="Loading local retrieval models and indexing passages...")
def load_retriever(corpus):
    return HybridRetriever(json.loads(corpus))


with st.sidebar:
    st.subheader("Configuration")
    st.write("Local OpenAI-compatible server")
    st.code(f"RAG_LLM_BASE_URL (default {DEFAULT_BASE_URL})\nRAG_LLM_MODEL (default {DEFAULT_MODEL})")
    st.write(f"Reranker score threshold: {DEFAULT_MIN_SCORE}. Scores are not probabilities.")
    st.caption("Embedding and reranking models download on first use; questions are sent only to the local model server.")

question = st.text_input("Ask a question about the fictional application security policies")
if st.button("Search and answer", type="primary"):
    if not question.strip():
        st.warning("Enter a question.")
    else:
        try:
            corpus = (ROOT / "data" / "documents.json").read_text(encoding="utf-8")
            retriever = load_retriever(corpus)
            with st.spinner("Finding relevant passages..."):
                hits = retriever.search(question)
            if not hits:
                st.info("No sufficiently relevant passages found in the knowledge base.")
            else:
                st.subheader("Retrieved sources")
                for hit in hits:
                    with st.expander(f"{hit.document_id} — reranker score {hit.score:.2f}"):
                        st.write(hit.text)
                with st.spinner("Generating an answer locally..."):
                    answer = generate_answer(question, hits)
                st.subheader("Answer")
                st.write(answer)
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"Could not complete the request: {exc}")
