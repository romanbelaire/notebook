"""Pluggable context packing pipeline.

Strategies register by name; swap pipelines for experiments without rewriting
``app.constellar.send``. See docs/context-builder.md § Strategy pipeline.
"""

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
from app.harness.packing.registry import (
    StrategyRegistry,
    get_registry,
    reset_registry_for_tests,
)
from app.harness.packing.state import PackState, RagNode, SummarizeFn
from app.harness.packing.strategy import PackStrategy

__all__ = [
    "BUILDER_REV",
    "DEFAULT_AUTOCOMPACT_BUFFER",
    "ContextLedger",
    "CountFn",
    "PackPipeline",
    "PackPlan",
    "PackState",
    "PackStrategy",
    "RagNode",
    "StrategyRegistry",
    "SummarizeFn",
    "ToolSpec",
    "catalog_from_claude_fetch_tools",
    "get_registry",
    "make_count_fn",
    "reset_registry_for_tests",
    "trim_messages_last",
]
