from __future__ import annotations

from dataclasses import dataclass

import requests
from openai import OpenAI

from .models import Chunk


class ProviderError(RuntimeError):
    """A friendly provider failure suitable for display in the UI."""


def grounded_prompt(question: str, passages: list[Chunk]) -> str:
    context = "\n\n".join(
        f"[{item.source_id}] {item.filename}, page {item.page}\n{item.text}" for item in passages
    )
    return (
        "Answer only from the supplied passages. Cite each factual statement with source IDs such "
        "as [S1]. If the passages do not support an answer, say that there is insufficient evidence."
        f"\n\nQuestion: {question}\n\nPassages:\n{context}"
    )


@dataclass
class OpenAIProvider:
    api_key: str
    model: str = "gpt-5.6-luna"
    embedding_model: str = "text-embedding-3-small"

    def _client(self) -> OpenAI:
        return OpenAI(api_key=self.api_key)

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            result = self._client().embeddings.create(model=self.embedding_model, input=texts)
            return [item.embedding for item in result.data]
        except Exception as exc:
            raise ProviderError("OpenAI embeddings failed. Check the key, model, and connection.") from exc

    def answer(self, question: str, passages: list[Chunk]) -> str:
        try:
            response = self._client().responses.create(
                model=self.model,
                input=grounded_prompt(question, passages),
            )
            return response.output_text.strip()
        except Exception as exc:
            raise ProviderError("OpenAI generation failed. Check the key, model, and connection.") from exc


@dataclass
class OllamaProvider:
    base_url: str = "http://localhost:11434"
    chat_model: str = "llama3.2"
    embedding_model: str = "nomic-embed-text"
    timeout: int = 90

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            response = requests.post(
                f"{self.base_url.rstrip('/')}/api/embed",
                json={"model": self.embedding_model, "input": texts},
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json()["embeddings"]
        except (requests.RequestException, KeyError, ValueError) as exc:
            raise ProviderError("Ollama embeddings failed. Confirm that Ollama and the model are ready.") from exc

    def answer(self, question: str, passages: list[Chunk]) -> str:
        try:
            response = requests.post(
                f"{self.base_url.rstrip('/')}/api/generate",
                json={
                    "model": self.chat_model,
                    "prompt": grounded_prompt(question, passages),
                    "stream": False,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json()["response"].strip()
        except (requests.RequestException, KeyError, ValueError) as exc:
            raise ProviderError("Ollama generation failed. Confirm that Ollama and the model are ready.") from exc

