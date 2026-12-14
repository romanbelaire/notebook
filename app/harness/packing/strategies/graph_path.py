"""Graph path / visibility strategy.

Baseline history is Constellar compile(path ∩ visible). This step seeds
messages from that baseline and fails loud if empty — it does not reinvent
DAG hide (see docs/context-builder.md: prefer visibility prune in compile).
"""

from __future__ import annotations

from app.harness.packing.state import PackState


class GraphPathStrategy:
    name = "graph_path"

    def apply(self, state: PackState) -> PackState:
        if not state.base_messages:
            raise ValueError(
                "graph_path strategy requires non-empty base_messages "
                "(Constellar compile path ∩ visible)"
            )
        # Start from compile output; later strategies inject mentions/RAG.
        state.messages = [dict(m) for m in state.base_messages]
        for m in state.messages:
            if "role" not in m or "content" not in m:
                raise ValueError(
                    f"graph_path message missing role/content: keys={sorted(m)}"
                )
        state.refresh_ledger()
        state.record(self.name, f"msgs={len(state.messages)}")
        return state
