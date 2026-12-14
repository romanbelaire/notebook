"""Context builder facade: Claude-style ledger + pluggable pack pipeline.

Implementation lives in ``app.harness.packing`` (strategies, registry, ledger).
This module re-exports the public surface used by ``constellar.send`` and keeps
``ContextBuilder`` / ``build_context_pack`` as the stable entry points.

Fail loud on budget equation skew beyond off-by-one tokenizer noise.
"""

from __future__ import annotations

from typing import Any, Literal

from app.harness.packing.ledger import (
    BUILDER_REV,
    DEFAULT_AUTOCOMPACT_BUFFER,
    ContextLedger,
    CountFn,
    PackPlan,
    ToolSpec,
    catalog_from_claude_fetch_tools,
    make_count_fn,
    trim_messages_last,
)
from app.harness.packing.pipeline import PackPipeline
from app.harness.packing.registry import get_registry
from app.harness.packing.state import PackState, RagNode, SummarizeFn

# Re-export private aliases for any in-tree callers that used them.
from app.harness.packing.ledger import (  # noqa: F401
    _count_tool_schemas,
    _ledger_from_parts,
    _messages_token_count,
    _split_system,
    _text_as_user_message_tokens,
    _utc_now_iso,
)

__all__ = [
    "BUILDER_REV",
    "DEFAULT_AUTOCOMPACT_BUFFER",
    "ContextBuilder",
    "ContextLedger",
    "CountFn",
    "PackPlan",
    "PackState",
    "RagNode",
    "ToolSpec",
    "build_context_pack",
    "catalog_from_claude_fetch_tools",
    "make_count_fn",
    "register_pack_pipeline",
    "register_pack_strategy",
    "trim_messages_last",
]


class ContextBuilder:
    """Run a registered packing pipeline under budget − autocompact_buffer."""

    def __init__(
        self,
        *,
        budget_total: int,
        count_messages: CountFn,
        tokenizer_id: str,
        autocompact_buffer: int = DEFAULT_AUTOCOMPACT_BUFFER,
        auto_compact_threshold: int | None = None,
        builder_rev: str = BUILDER_REV,
        pipeline_name: str = "default",
        strategy_names: list[str] | None = None,
    ) -> None:
        if budget_total <= 0:
            raise ValueError(f"budget_total must be > 0, got {budget_total}")
        if autocompact_buffer < 0:
            raise ValueError(f"autocompact_buffer must be >= 0, got {autocompact_buffer}")
        if autocompact_buffer >= budget_total:
            raise ValueError(
                f"autocompact_buffer ({autocompact_buffer}) must be < budget_total ({budget_total})"
            )
        self.budget_total = budget_total
        self.count_messages = count_messages
        self.tokenizer_id = tokenizer_id
        self.autocompact_buffer = autocompact_buffer
        self.auto_compact_threshold = (
            auto_compact_threshold
            if auto_compact_threshold is not None
            else budget_total - autocompact_buffer
        )
        if self.auto_compact_threshold <= 0:
            raise ValueError(
                f"auto_compact_threshold must be > 0, got {self.auto_compact_threshold}"
            )
        self.builder_rev = builder_rev
        if strategy_names is not None:
            self.pipeline = PackPipeline(strategy_names, name="custom")
        else:
            self.pipeline = PackPipeline.from_registry(pipeline_name)

    def build(
        self,
        messages: list[dict[str, str]],
        *,
        tools_selected: list[ToolSpec],
        tools_catalog: list[ToolSpec],
        skills_text: str = "",
        mcp_server_instructions: str = "",
        memory_files_text: str = "",
        custom_agents_text: str = "",
        mention_blocks: list[str] | None = None,
        rag_nodes: list[RagNode] | None = None,
        summarize_fn: SummarizeFn | None = None,
        strategy_options: dict[str, Any] | None = None,
    ) -> PackPlan:
        """Build pack via the configured strategy pipeline.

        ``messages`` are the Constellar compile baseline (path ∩ visible).
        Mention / RAG injection is owned by strategies when those materials are
        passed here (default pipeline). If mentions/RAG were already folded into
        ``messages``, use pipeline ``preassembled`` or omit materials.
        """
        if not messages:
            raise ValueError("context builder requires at least one message")

        state = PackState(
            base_messages=[dict(m) for m in messages],
            messages=[dict(m) for m in messages],
            tools_selected=list(tools_selected),
            tools_catalog=list(tools_catalog),
            mention_blocks=list(mention_blocks) if mention_blocks else [],
            rag_nodes=list(rag_nodes) if rag_nodes else [],
            skills_text=skills_text,
            mcp_server_instructions=mcp_server_instructions,
            memory_files_text=memory_files_text,
            custom_agents_text=custom_agents_text,
            budget_total=self.budget_total,
            autocompact_buffer=self.autocompact_buffer,
            auto_compact_threshold=self.auto_compact_threshold,
            count_messages=self.count_messages,
            tokenizer_id=self.tokenizer_id,
            builder_rev=self.builder_rev,
            summarize_fn=summarize_fn,
            strategy_options=dict(strategy_options) if strategy_options else {},
        )
        return self.pipeline.run(state)


def build_context_pack(
    messages: list[dict[str, str]],
    *,
    budget_total: int,
    provider: Literal["local", "openai"],
    model_id: str | None,
    tools_selected: list[ToolSpec] | None = None,
    tools_catalog: list[ToolSpec] | None = None,
    autocompact_buffer: int = DEFAULT_AUTOCOMPACT_BUFFER,
    auto_compact_threshold: int | None = None,
    skills_text: str = "",
    mcp_server_instructions: str = "",
    memory_files_text: str = "",
    custom_agents_text: str = "",
    mention_blocks: list[str] | None = None,
    rag_nodes: list[RagNode] | None = None,
    summarize_fn: SummarizeFn | None = None,
    strategy_options: dict[str, Any] | None = None,
    pipeline_name: str = "default",
    strategy_names: list[str] | None = None,
) -> PackPlan:
    """Convenience entry used by constellar.send."""
    count_fn, tokenizer_id = make_count_fn(provider, model_id)
    catalog = tools_catalog if tools_catalog is not None else catalog_from_claude_fetch_tools()
    selected = tools_selected if tools_selected is not None else []
    builder = ContextBuilder(
        budget_total=budget_total,
        count_messages=count_fn,
        tokenizer_id=tokenizer_id,
        autocompact_buffer=autocompact_buffer,
        auto_compact_threshold=auto_compact_threshold,
        pipeline_name=pipeline_name,
        strategy_names=strategy_names,
    )
    return builder.build(
        messages,
        tools_selected=selected,
        tools_catalog=catalog,
        skills_text=skills_text,
        mcp_server_instructions=mcp_server_instructions,
        memory_files_text=memory_files_text,
        custom_agents_text=custom_agents_text,
        mention_blocks=mention_blocks,
        rag_nodes=rag_nodes,
        summarize_fn=summarize_fn,
        strategy_options=strategy_options,
    )


def register_pack_strategy(name: str, factory, *, replace: bool = False) -> None:
    """Register an alternate strategy for experiments (see docs/context-builder.md)."""
    get_registry().register_strategy(name, factory, replace=replace)


def register_pack_pipeline(
    name: str,
    strategy_names: list[str],
    *,
    replace: bool = False,
) -> None:
    """Register a named ordered pipeline of strategy names."""
    get_registry().register_pipeline(name, strategy_names, replace=replace)
