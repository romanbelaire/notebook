"""Smart Harness: event log, flat task marks, critic V(s, tool_set), overnight train.

Also hosts notepad MCP (scratchpad edit, comments, suggesting) via
``app.mcp_server`` + ``rag_server.harness_routes``.

Headless agent picker (Claude Code / Codex / Cursor): ``app.harness.agents``.
Context builder (budget ledger + pluggable pack strategies) sits on
constellar.send after critic rank and before complete_messages.

Hosted by Constellar send + rag_server; native-ui posts task marks.
Train offline (CPU-only): `python -m app.harness.train`
"""

from app.harness.context_builder import (
    BUILDER_REV,
    ContextBuilder,
    ContextLedger,
    PackPlan,
    RagNode,
    ToolSpec,
    build_context_pack,
    register_pack_pipeline,
    register_pack_strategy,
)
from app.harness.packing import PackPipeline, PackState, get_registry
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
    "BUILDER_REV",
    "DEFAULT_CHECKPOINT_PATH",
    "EVENT_TYPES",
    "SCHEMA_VERSION",
    "ContextBuilder",
    "ContextLedger",
    "CriticScore",
    "EventLog",
    "HarnessEvent",
    "MiniLlmMlpCritic",
    "PackPipeline",
    "PackPlan",
    "PackState",
    "PolicyMeta",
    "RagNode",
    "TaskMarkStore",
    "ToolSetCandidate",
    "ToolSpec",
    "build_context_pack",
    "get_critic",
    "get_event_log",
    "get_registry",
    "get_task_mark_store",
    "heuristic_shortlist",
    "make_event",
    "register_pack_pipeline",
    "register_pack_strategy",
    "reload_critic",
]
