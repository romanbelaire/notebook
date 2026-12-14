"""Mutable pack working set passed through the strategy pipeline.

Materials (mentions, RAG nodes, tool catalogs) enter here; strategies decide
what lands in messages / tools_in_pack under the shared budget ledger.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from app.harness.packing.ledger import (
    ContextLedger,
    CountFn,
    ToolSpec,
    count_tool_schemas,
    ledger_from_parts,
    messages_token_count,
    split_system,
    text_as_user_message_tokens,
)

SummarizeFn = Callable[[list[dict[str, str]]], str]


@dataclass
class RagNode:
    """One retrieval hit competing for message seats (LlamaIndex node mindset)."""

    text: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class PackState:
    """Working set for one build() pass. Strategies read/write this in order."""

    # Baseline from Constellar compile (path ∩ visible) — before mention/RAG inject.
    base_messages: list[dict[str, str]]
    messages: list[dict[str, str]]

    tools_selected: list[ToolSpec]
    tools_catalog: list[ToolSpec]
    tools_in_pack: list[ToolSpec] = field(default_factory=list)
    tools_deferred: list[ToolSpec] = field(default_factory=list)

    mention_blocks: list[str] = field(default_factory=list)
    rag_nodes: list[RagNode] = field(default_factory=list)

    skills_text: str = ""
    mcp_server_instructions: str = ""
    memory_files_text: str = ""
    custom_agents_text: str = ""

    budget_total: int = 0
    autocompact_buffer: int = 0
    auto_compact_threshold: int = 0
    count_messages: CountFn | None = None
    tokenizer_id: str = ""
    builder_rev: str = ""

    ledger: ContextLedger | None = None
    compacted: bool = False
    last_compact_time: str | None = None
    strategy_trace: list[str] = field(default_factory=list)

    # Optional LLM summarizer for SummarizeStrategy (LangChain middleware shape).
    summarize_fn: SummarizeFn | None = None
    # Per-strategy knobs (experiments); unknown keys ignored by default strategies.
    strategy_options: dict[str, Any] = field(default_factory=dict)

    def require_counter(self) -> CountFn:
        if self.count_messages is None:
            raise RuntimeError("PackState.count_messages is not set")
        return self.count_messages

    def fixed_static_tokens(self) -> tuple[int, int, int, int]:
        """skills, mcp, memory, agents token counts."""
        c = self.require_counter()
        return (
            text_as_user_message_tokens(self.skills_text, c),
            text_as_user_message_tokens(self.mcp_server_instructions, c),
            text_as_user_message_tokens(self.memory_files_text, c),
            text_as_user_message_tokens(self.custom_agents_text, c),
        )

    def refresh_ledger(self) -> ContextLedger:
        """Recompute Claude-style bucket ledger from current messages + tools."""
        c = self.require_counter()
        skills_t, mcp_t, memory_t, agents_t = self.fixed_static_tokens()
        tip = count_tool_schemas(self.tools_in_pack, c)
        tdef = count_tool_schemas(self.tools_deferred, c)
        _sys, rest = split_system(self.messages)
        msg_only = messages_token_count(rest, c) if rest else 0
        sys_only = messages_token_count(_sys, c) if _sys else 0
        self.ledger = ledger_from_parts(
            budget_total=self.budget_total,
            autocompact_buffer=self.autocompact_buffer,
            auto_compact_threshold=self.auto_compact_threshold,
            system_tokens=sys_only,
            tools_in_pack_tokens=tip,
            tools_deferred_tokens=tdef,
            mcp_tokens=mcp_t,
            skills_tokens=skills_t,
            memory_tokens=memory_t,
            agents_tokens=agents_t,
            messages_tokens=msg_only,
            last_compact_time=self.last_compact_time,
        )
        return self.ledger

    def over_budget(self) -> bool:
        if self.ledger is None:
            raise RuntimeError("refresh_ledger() before over_budget()")
        return (
            self.ledger.used >= self.auto_compact_threshold
            or self.ledger.free_space < 0
        )

    def record(self, strategy_name: str, note: str = "") -> None:
        entry = strategy_name if not note else f"{strategy_name}:{note}"
        self.strategy_trace.append(entry)
