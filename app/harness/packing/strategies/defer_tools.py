"""Claude Tool Search pattern: live schemas in used; deferred catalog excluded.

Prefer critic-selected tools for tools_in_pack; defer from the end until under
auto_compact_threshold / non-negative free_space.
"""

from __future__ import annotations

import logging

from app.harness.packing.state import PackState

_log = logging.getLogger("harness.packing.defer_tools")


class DeferToolsStrategy:
    name = "defer_tools"

    def apply(self, state: PackState) -> PackState:
        selected_ids = {t.tool_id for t in state.tools_selected}
        catalog_by_id = {t.tool_id: t for t in state.tools_catalog}
        for t in state.tools_selected:
            if t.tool_id not in catalog_by_id:
                catalog_by_id[t.tool_id] = t

        live = [catalog_by_id[t.tool_id] for t in state.tools_selected]
        deferred = [t for tid, t in catalog_by_id.items() if tid not in selected_ids]

        state.tools_in_pack = live
        state.tools_deferred = deferred
        ledger = state.refresh_ledger()

        deferred_count = 0
        while live and (
            ledger.used >= state.auto_compact_threshold or ledger.free_space < 0
        ):
            moved = live.pop()
            deferred.insert(0, moved)
            state.tools_in_pack = live
            state.tools_deferred = deferred
            ledger = state.refresh_ledger()
            deferred_count += 1
            _log.info(
                "defer tool_id=%s used=%s free=%s",
                moved.tool_id,
                ledger.used,
                ledger.free_space,
            )

        state.record(
            self.name,
            f"live={len(live)} deferred={len(deferred)} forced={deferred_count}",
        )
        return state
