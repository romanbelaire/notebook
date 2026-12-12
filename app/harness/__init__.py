"""Smart Harness: event log, flat task marks, critic V(s, tool_set).

Hosted by Constellar send + rag_server; native-ui posts task marks.
"""

from app.harness.critic import (
    CriticScore,
    MiniLlmMlpCritic,
    ToolSetCandidate,
    heuristic_shortlist,
    get_critic,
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
]
