"""Strategy + pipeline profile registry.

Register alternate strategies / ordered pipelines for experiments without
touching constellar.send — swap via pipeline name or register_strategy().
"""

from __future__ import annotations

from typing import Callable

from app.harness.packing.strategy import PackStrategy

StrategyFactory = Callable[[], PackStrategy]


class StrategyRegistry:
    """Fail-loud registry: unknown names and duplicate keys raise."""

    def __init__(self) -> None:
        self._strategies: dict[str, StrategyFactory] = {}
        self._pipelines: dict[str, list[str]] = {}

    def register_strategy(
        self,
        name: str,
        factory: StrategyFactory,
        *,
        replace: bool = False,
    ) -> None:
        if not name:
            raise ValueError("strategy name must be non-empty")
        if name in self._strategies and not replace:
            raise ValueError(
                f"strategy {name!r} already registered; pass replace=True to override"
            )
        self._strategies[name] = factory

    def get_strategy(self, name: str) -> PackStrategy:
        if name not in self._strategies:
            known = sorted(self._strategies)
            raise KeyError(f"unknown pack strategy {name!r}; known={known}")
        return self._strategies[name]()

    def register_pipeline(
        self,
        name: str,
        strategy_names: list[str],
        *,
        replace: bool = False,
    ) -> None:
        if not name:
            raise ValueError("pipeline name must be non-empty")
        if not strategy_names:
            raise ValueError(f"pipeline {name!r} requires at least one strategy")
        if name in self._pipelines and not replace:
            raise ValueError(
                f"pipeline {name!r} already registered; pass replace=True to override"
            )
        for s in strategy_names:
            if s not in self._strategies:
                raise KeyError(
                    f"pipeline {name!r} references unknown strategy {s!r}; "
                    f"known={sorted(self._strategies)}"
                )
        self._pipelines[name] = list(strategy_names)

    def get_pipeline_names(self, name: str) -> list[str]:
        if name not in self._pipelines:
            known = sorted(self._pipelines)
            raise KeyError(f"unknown pack pipeline {name!r}; known={known}")
        return list(self._pipelines[name])

    def list_strategies(self) -> list[str]:
        return sorted(self._strategies)

    def list_pipelines(self) -> list[str]:
        return sorted(self._pipelines)


_REGISTRY: StrategyRegistry | None = None


def get_registry() -> StrategyRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = StrategyRegistry()
        _install_defaults(_REGISTRY)
    return _REGISTRY


def reset_registry_for_tests() -> None:
    """Drop singleton so next get_registry() reinstalls defaults. Research/tests only."""
    global _REGISTRY
    _REGISTRY = None


def _install_defaults(reg: StrategyRegistry) -> None:
    # Lazy imports so strategy modules can import registry helpers safely.
    from app.harness.packing.strategies.defer_tools import DeferToolsStrategy
    from app.harness.packing.strategies.graph_path import GraphPathStrategy
    from app.harness.packing.strategies.mentions import MentionsStrategy
    from app.harness.packing.strategies.rag import RagSeatStrategy
    from app.harness.packing.strategies.summarize import SummarizeStrategy
    from app.harness.packing.strategies.trim import TrimMessagesStrategy

    reg.register_strategy("graph_path", GraphPathStrategy)
    reg.register_strategy("mentions", MentionsStrategy)
    reg.register_strategy("rag", RagSeatStrategy)
    reg.register_strategy("defer_tools", DeferToolsStrategy)
    reg.register_strategy("summarize", SummarizeStrategy)
    reg.register_strategy("trim", TrimMessagesStrategy)

    # Default experiment order: assemble → defer tools → soft summarize → hard trim.
    reg.register_pipeline(
        "default",
        ["graph_path", "mentions", "rag", "defer_tools", "summarize", "trim"],
    )
    # Skip soft summarize (trim-only compact).
    reg.register_pipeline(
        "trim_only",
        ["graph_path", "mentions", "rag", "defer_tools", "trim"],
    )
    # Tools + trim only (mentions/RAG already folded into messages by caller).
    reg.register_pipeline(
        "preassembled",
        ["graph_path", "defer_tools", "summarize", "trim"],
    )
