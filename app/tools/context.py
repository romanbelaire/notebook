"""Runtime context passed to tool executors during a send."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolContext:
    retrieval: Callable[..., list[tuple[str, dict]]]
    retrieval_service: Any
    graph_id: str | None = None
    open_paper_id: int | None = None
    mentions: list[dict[str, Any]] | None = field(default_factory=list)
    db_dir: str = "db"
