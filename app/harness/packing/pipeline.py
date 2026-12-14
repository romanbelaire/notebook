"""Ordered PackStrategy runner. Ledger is refreshed after each step that mutates."""

from __future__ import annotations

import logging

from app.harness.packing.ledger import PackPlan
from app.harness.packing.registry import StrategyRegistry, get_registry
from app.harness.packing.state import PackState
from app.harness.packing.strategy import PackStrategy

_log = logging.getLogger("harness.packing")


class PackPipeline:
    """Run named strategies in order against a PackState."""

    def __init__(
        self,
        strategy_names: list[str],
        *,
        name: str = "custom",
        registry: StrategyRegistry | None = None,
    ) -> None:
        if not strategy_names:
            raise ValueError("PackPipeline requires at least one strategy")
        self.name = name
        self.strategy_names = list(strategy_names)
        self.registry = registry if registry is not None else get_registry()

    @classmethod
    def from_registry(
        cls,
        pipeline_name: str = "default",
        *,
        registry: StrategyRegistry | None = None,
    ) -> PackPipeline:
        reg = registry if registry is not None else get_registry()
        names = reg.get_pipeline_names(pipeline_name)
        return cls(names, name=pipeline_name, registry=reg)

    def strategies(self) -> list[PackStrategy]:
        return [self.registry.get_strategy(n) for n in self.strategy_names]

    def run(self, state: PackState) -> PackPlan:
        if not state.messages and not state.base_messages:
            raise ValueError("PackPipeline requires base_messages or messages")
        if state.count_messages is None:
            raise RuntimeError("PackState.count_messages is required")

        for strat in self.strategies():
            _log.debug("packing strategy start name=%s pipeline=%s", strat.name, self.name)
            state = strat.apply(state)
            if state.ledger is None:
                state.refresh_ledger()
            _log.info(
                "packing strategy done name=%s used=%s free=%s trace=%s",
                strat.name,
                state.ledger.used if state.ledger else None,
                state.ledger.free_space if state.ledger else None,
                state.strategy_trace[-1] if state.strategy_trace else strat.name,
            )

        if state.ledger is None:
            state.refresh_ledger()
        ledger = state.ledger
        if ledger.free_space < 0:
            raise RuntimeError(
                f"pack pipeline {self.name!r} still over budget: "
                f"used={ledger.used} free_space={ledger.free_space} "
                f"budget_total={ledger.budget_total} buffer={ledger.autocompact_buffer} "
                f"trace={state.strategy_trace}"
            )

        return PackPlan(
            messages=list(state.messages),
            tools_in_pack=list(state.tools_in_pack),
            tools_deferred=list(state.tools_deferred),
            ledger=ledger,
            compacted=state.compacted,
            tokenizer_id=state.tokenizer_id,
            builder_rev=state.builder_rev,
            strategy_trace=list(state.strategy_trace),
            pipeline_name=self.name,
        )
