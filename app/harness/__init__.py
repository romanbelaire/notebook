"""Smart Harness: event log, flat task marks, critic V(s, tool_set), overnight train.

Also hosts notepad MCP (scratchpad edit, comments, suggesting) via
``app.mcp_server`` + ``rag_server.harness_routes``.

Headless agent picker (Claude Code / Codex / Cursor): ``app.harness.agents``.
Ephemeral subagent trajectories (DAG fork/merge, no lasting session):
``app.harness.subagents``.
Context builder (budget ledger + pluggable pack strategies) sits on
constellar.send after critic rank and before complete_messages.
Tool creation: allowlist + sandbox → register (``app.harness.tool_create``).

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
from app.harness.tool_create import (
    ALLOWLIST_REV,
    ToolProposal,
    ToolRegistry,
    get_tool_registry,
)

__all__ = [
    "ALLOWLIST_REV",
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
    "ToolProposal",
    "ToolRegistry",
    "ToolSetCandidate",
    "ToolSpec",
    "build_context_pack",
    "get_critic",
    "get_event_log",
    "get_registry",
    "get_task_mark_store",
    "get_tool_registry",
    "heuristic_shortlist",
    "make_event",
    "register_pack_pipeline",
    "register_pack_strategy",
    "reload_critic",
]
