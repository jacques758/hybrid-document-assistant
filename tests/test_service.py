import pytest

from hybrid_assistant.models import Chunk
from hybrid_assistant.providers import OllamaProvider, OpenAIProvider, ProviderError
from hybrid_assistant.service import INSUFFICIENT, answer_question


def test_retrieval_only_returns_citation() -> None:
    chunks = [Chunk("S1", "policy.txt", 2, "Vacation allowance is twenty days.")]
    result = answer_question("How much vacation is allowed?", chunks)
    assert "[S1]" in result.text
    assert result.sources[0].page == 2


def test_insufficient_evidence() -> None:
    chunks = [Chunk("S1", "policy.txt", 1, "Vacation allowance.")]
    result = answer_question("What is the moon made of?", chunks)
    assert result.text == INSUFFICIENT
    assert not result.grounded


class FakeProvider:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def answer(self, question: str, passages: list[Chunk]) -> str:
        return f"Twenty days [{passages[0].source_id}]"


def test_provider_answer_is_grounded_in_retrieved_source() -> None:
    chunks = [Chunk("S7", "policy.txt", 3, "Vacation allowance is twenty days.")]
    result = answer_question("vacation", chunks, FakeProvider())
    assert result.text == "Twenty days [S7]"


def test_openai_adapter_uses_responses_and_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class Response:
        output_text = "Grounded [S1]"

    class EmbeddingItem:
        def __init__(self) -> None:
            self.embedding = [1.0, 0.0]

    class Client:
        class responses:
            @staticmethod
            def create(**kwargs):
                calls.append(kwargs["model"])
                return Response()

        class embeddings:
            @staticmethod
            def create(**kwargs):
                calls.append(kwargs["model"])
                return type("EmbeddingResponse", (), {"data": [EmbeddingItem()]})()

    provider = OpenAIProvider("session-key")
    monkeypatch.setattr(provider, "_client", lambda: Client())
    assert provider.embed(["text"]) == [[1.0, 0.0]]
    assert provider.answer("question", [Chunk("S1", "a.txt", 1, "text")]) == "Grounded [S1]"
    assert calls == ["text-embedding-3-small", "gpt-5.6-luna"]


def test_ollama_failure_is_friendly(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args, **kwargs):
        raise __import__("requests").RequestException("offline")

    monkeypatch.setattr("hybrid_assistant.providers.requests.post", fail)
    with pytest.raises(ProviderError, match="Ollama embeddings failed"):
        OllamaProvider().embed(["text"])
