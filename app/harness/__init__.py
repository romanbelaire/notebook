"""Smart Harness: event log, flat task marks, critic V(s, tool_set), overnight train.

Also hosts notepad MCP (scratchpad edit, comments, suggesting) via
``app.mcp_server`` + ``rag_server.harness_routes``.

Headless agent picker (Claude Code / Codex / Cursor): ``app.harness.agents``.

Hosted by Constellar send + rag_server; native-ui posts task marks.
Train offline (CPU-only): `python -m app.harness.train`
"""

from app.harness.critic import (
    DEFAULT_CHECKPOINT_PATH,
    CriticScore,
    MiniLlmMlpCritic,
    ToolSetCandidate,
    get_critic,
    heuristic_shortlist,
    reload_critic,
)
from app.harness.event_log import EventLog, get_event_log
from app.harness.marks import TaskMarkStore, get_task_mark_store
from app.harness.schema import (
    EVENT_TYPES,
    SCHEMA_VERSION,
    HarnessEvent,
    PolicyMeta,
    make_event,
)

__all__ = [
    "DEFAULT_CHECKPOINT_PATH",
    "EVENT_TYPES",
    "SCHEMA_VERSION",
    "CriticScore",
    "EventLog",
    "HarnessEvent",
    "MiniLlmMlpCritic",
    "PolicyMeta",
    "TaskMarkStore",
    "ToolSetCandidate",
    "get_critic",
    "get_event_log",
    "get_task_mark_store",
    "heuristic_shortlist",
    "make_event",
    "reload_critic",
]
