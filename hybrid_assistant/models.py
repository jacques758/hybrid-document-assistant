from dataclasses import dataclass, field


@dataclass(frozen=True)
class ExtractedDocument:
    name: str
    pages: list[str]


@dataclass(frozen=True)
class Chunk:
    source_id: str
    filename: str
    page: int
    text: str


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[Chunk] = field(default_factory=list)
    grounded: bool = True

