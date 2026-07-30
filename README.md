# Hybrid Document Assistant

[![CI](https://github.com/jacques758/hybrid-document-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/jacques758/hybrid-document-assistant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A privacy-aware Streamlit application for searching PDF, DOCX, and TXT files and answering questions with page-level source citations.

## Highlights

- **Retrieval only:** local TF-IDF search, no API key required.
- **OpenAI hosted:** visitor-supplied, session-only key; Responses API generation and semantic retrieval.
- **Private local:** configurable Ollama chat and embedding models.
- In-memory processing with no intentional document or API-key persistence.
- Public-demo guardrails: 3 files, 10 MB per file, and 100 extracted pages.
- Grounded prompts, insufficient-evidence handling, source IDs, filenames, and page citations.

## Architecture

```mermaid
flowchart LR
    A[PDF / DOCX / TXT] --> B[In-memory extraction]
    B --> C[Overlapping chunks]
    C --> D{Mode}
    D -->|No key| E[TF-IDF retrieval]
    D -->|OpenAI| F[Hosted embeddings]
    D -->|Ollama| G[Local embeddings]
    E --> H[Cited passages]
    F --> I[Grounded generation]
    G --> I
    I --> J[Answer + citations]
```

## Try it

Live demo: [hybrid-document-assistant.streamlit.app](https://hybrid-document-assistant.streamlit.app/). Retrieval-only mode is usable without an API key.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_MODEL` | `gpt-5.6-luna` | Hosted answer model |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Hosted semantic retrieval |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint |
| `OLLAMA_CHAT_MODEL` | `llama3.2` | Local answer model |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | Local retrieval model |

Copy `.env.example` only if you want environment-based defaults. Visitor API keys are entered in the password field and kept in Streamlit session memory; they are not written by the application.

## Privacy and safety

Retrieval-only processing stays inside the running app process. OpenAI hosted mode clearly warns before extracted content is transmitted to OpenAI. Ollama mode calls the URL you configure, normally your own machine. Hosting platforms may maintain infrastructure logs, so do not upload secrets or highly sensitive documents to a public demo.

## Tests

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest --cov=hybrid_assistant
```

Tests cover supported formats, empty/unsupported/oversized inputs, session limits, chunk-to-page mapping, retrieval, insufficient evidence, citation grounding, and mocked provider success/failure paths.

## Limitations

- DOCX has no stable page model, so extracted DOCX content is cited as page 1.
- Scanned PDFs require OCR before upload.
- Retrieval quality depends on document text quality and the chosen embedding model.
- Generated answers can be wrong; verify them against cited passages.

## Screenshot

```text
Ready: 2 document(s), 14 page(s), 32 passage(s).

Answer
Employees receive twenty days of annual vacation [S3].

Sources
[S3] employee-handbook.pdf, page 8
```
