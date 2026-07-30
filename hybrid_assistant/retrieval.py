from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import Chunk

Embedder = Callable[[list[str]], list[list[float]]]


def retrieve_tfidf(question: str, chunks: list[Chunk], limit: int = 4) -> list[Chunk]:
    if not question.strip() or not chunks:
        return []
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([chunk.text for chunk in chunks] + [question])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    ranked = [index for index in np.argsort(scores)[::-1] if scores[index] > 0]
    return [chunks[index] for index in ranked[:limit]]


def retrieve_semantic(
    question: str, chunks: list[Chunk], embedder: Embedder, limit: int = 4
) -> list[Chunk]:
    if not question.strip() or not chunks:
        return []
    vectors = np.asarray(embedder([question] + [chunk.text for chunk in chunks]), dtype=float)
    if vectors.shape[0] != len(chunks) + 1:
        raise ValueError("Embedding provider returned an unexpected number of vectors.")
    scores = cosine_similarity(vectors[:1], vectors[1:]).ravel()
    ranked = np.argsort(scores)[::-1][:limit]
    return [chunks[int(index)] for index in ranked if scores[int(index)] > 0]

