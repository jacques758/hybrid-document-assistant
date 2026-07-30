from __future__ import annotations

import os

import streamlit as st

from hybrid_assistant.ingest import DocumentError, chunk_documents, extract_document
from hybrid_assistant.providers import OllamaProvider, OpenAIProvider, ProviderError
from hybrid_assistant.service import answer_question

st.set_page_config(page_title="Hybrid Document Assistant", page_icon="📚", layout="wide")
st.title("Hybrid Document Assistant")
st.caption("Ask grounded questions across PDF, DOCX, and TXT files—with page and source citations.")

with st.sidebar:
    st.header("Answer mode")
    mode = st.radio(
        "Choose how your documents are processed",
        ["Retrieval only", "OpenAI hosted", "Private local (Ollama)"],
        help="Retrieval only runs without an API key. Ollama stays on your machine.",
    )
    provider = None
    if mode == "OpenAI hosted":
        st.warning(
            "Your extracted document text and question will be sent to OpenAI. "
            "The key stays only in this browser session and is not saved by this app."
        )
        api_key = st.text_input("OpenAI API key", type="password")
        model = st.text_input("Chat model", os.getenv("OPENAI_MODEL", "gpt-5.6-luna"))
        embedding_model = st.text_input(
            "Embedding model", os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        )
        if api_key:
            provider = OpenAIProvider(api_key, model, embedding_model)
    elif mode == "Private local (Ollama)":
        base_url = st.text_input("Ollama URL", os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
        chat_model = st.text_input("Chat model", os.getenv("OLLAMA_CHAT_MODEL", "llama3.2"))
        embed_model = st.text_input(
            "Embedding model", os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
        )
        provider = OllamaProvider(base_url, chat_model, embed_model)

uploads = st.file_uploader(
    "Upload up to 3 documents (10 MB each, 100 extracted pages total)",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
)

if len(uploads) > 3:
    st.error("Upload no more than three files.")
elif uploads:
    try:
        documents = [extract_document(item.name, item.getvalue()) for item in uploads]
        chunks = chunk_documents(documents)
        st.success(
            f"Ready: {len(documents)} document(s), "
            f"{sum(len(item.pages) for item in documents)} page(s), {len(chunks)} passage(s)."
        )
        question = st.text_input("Ask a question about these documents")
        if st.button("Find answer", type="primary", disabled=not question.strip()):
            if mode == "OpenAI hosted" and provider is None:
                st.error("Enter an OpenAI API key to use hosted mode.")
            else:
                with st.spinner("Searching the documents…"):
                    result = answer_question(question, chunks, provider)
                st.subheader("Answer")
                st.markdown(result.text)
                if result.sources:
                    with st.expander("Sources"):
                        for source in result.sources:
                            st.markdown(
                                f"**[{source.source_id}] {source.filename}, page {source.page}**"
                            )
                            st.write(source.text)
    except (DocumentError, ProviderError, ValueError) as exc:
        st.error(str(exc))
else:
    st.info("Files are processed in memory for this session and are not intentionally persisted.")

st.divider()
st.caption(
    "Limits: PDF/DOCX/TXT only · 3 files/session · 10 MB/file · 100 pages. "
    "Always verify important answers against the cited source."
)

