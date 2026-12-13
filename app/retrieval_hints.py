"""Retrieval scope, mode, and hints for cascading RAG."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class RetrievalScope(str, Enum):
    DEFAULT = "default"
    LOCAL = "local"
    WIDE = "wide"
    CORPUS = "corpus"


class RetrievalMode(str, Enum):
    DEFAULT = "default"
    DEPTH = "depth"


def parse_retrieval_scope(value: str | None) -> RetrievalScope:
    if value is None or value == "":
        return RetrievalScope.DEFAULT
    try:
        return RetrievalScope(value.lower())
    except ValueError:
        raise ValueError(
            f"Unknown retrieval_scope {value!r}; expected default|local|wide|corpus"
        )


def parse_retrieval_mode(value: str | None) -> RetrievalMode:
    if value is None or value == "":
        return RetrievalMode.DEFAULT
    try:
        return RetrievalMode(value.lower())
    except ValueError:
        raise ValueError(
            f"Unknown retrieval_mode {value!r}; expected default|depth"
        )


TIER_TO_REASON = {
    0: "seed_paper",
    1: "kg_neighbor",
    2: "citation_neighbor",
    3: "paper_ann",
    4: "chunk_ann",
}


@dataclass
class RetrievalHints:
    seed_paper_ids: list[int] = field(default_factory=list)
    seed_filenames: list[str] = field(default_factory=list)
    scope: RetrievalScope = RetrievalScope.DEFAULT
    mode: RetrievalMode = RetrievalMode.DEFAULT
    k: int = 4
    graph_id: str | None = None
    open_paper_id: int | None = None
    skipped_neighbors: list[dict] = field(default_factory=list)
