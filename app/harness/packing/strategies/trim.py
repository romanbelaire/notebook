"""LangChain trim_messages (strategy=last, include_system, start_on=human)."""

from __future__ import annotations

import logging

from app.harness.packing.ledger import trim_messages_last, utc_now_iso
from app.harness.packing.state import PackState

_log = logging.getLogger("harness.packing.trim")


class TrimMessagesStrategy:
    name = "trim"

    def apply(self, state: PackState) -> PackState:
        ledger = state.ledger if state.ledger is not None else state.refresh_ledger()
        if not state.over_budget():
            state.record(self.name, "skip")
            return state

        fixed = (
            ledger.system_prompt
            + ledger.tools_in_pack
            + ledger.mcp_server_instructions
            + ledger.skills
            + ledger.memory_files
            + ledger.custom_agents
        )
        msg_budget = state.budget_total - state.autocompact_buffer - fixed
        if msg_budget < 0:
            raise RuntimeError(
                f"fixed buckets ({fixed}) exceed budget−buffer "
                f"({state.budget_total - state.autocompact_buffer}); cannot pack"
            )

        before = len(state.messages)
        state.messages = trim_messages_last(
            state.messages,
            max_tokens=msg_budget + ledger.system_prompt,
            count_messages=state.require_counter(),
            include_system=True,
            start_on="human",
        )
        state.compacted = True
        state.last_compact_time = utc_now_iso()
        state.refresh_ledger()
        _log.info(
            "trim messages %s→%s used=%s free=%s",
            before,
            len(state.messages),
            state.ledger.used,
            state.ledger.free_space,
        )
        state.record(self.name, f"{before}→{len(state.messages)}")
        return state
