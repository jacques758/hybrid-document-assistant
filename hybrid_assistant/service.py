from __future__ import annotations

from typing import Protocol

from .models import Answer, Chunk
from .retrieval import retrieve_semantic, retrieve_tfidf

INSUFFICIENT = "I found insufficient evidence in the uploaded documents to answer that question."


class Provider(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def answer(self, question: str, passages: list[Chunk]) -> str: ...


def answer_question(
    question: str,
    chunks: list[Chunk],
    provider: Provider | None = None,
    limit: int = 4,
) -> Answer:
    passages = (
        retrieve_semantic(question, chunks, provider.embed, limit)
        if provider
        else retrieve_tfidf(question, chunks, limit)
    )
    if not passages:
        return Answer(text=INSUFFICIENT, sources=[], grounded=False)
    if provider:
        answer = provider.answer(question, passages)
        return Answer(text=answer or INSUFFICIENT, sources=passages, grounded=bool(answer))
    summary = "\n\n".join(
        f"[{item.source_id}] {item.text}\n— {item.filename}, page {item.page}" for item in passages
    )
    return Answer(
        text="Most relevant passages (retrieval-only mode):\n\n" + summary,
        sources=passages,
    )

