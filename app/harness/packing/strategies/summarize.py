"""LangChain / LangGraph SummarizationMiddleware-shaped soft compact.

trigger: used >= auto_compact_threshold (tokens), matching OpenAI compact_threshold.
keep: trailing user/assistant turns (strategy_options['summarize_keep_messages'], default 4).

Requires PackState.summarize_fn when it would fire; if unset and over budget,
records skip and leaves trim strategy to hard-cut (fail loud only when
strategy_options['summarize_required']=True).
"""

from __future__ import annotations

import logging

from app.harness.packing.ledger import split_system, utc_now_iso
from app.harness.packing.state import PackState

_log = logging.getLogger("harness.packing.summarize")


class SummarizeStrategy:
    name = "summarize"

    def apply(self, state: PackState) -> PackState:
        if state.ledger is None:
            state.refresh_ledger()
        if not state.over_budget():
            state.record(self.name, "skip_under_threshold")
            return state

        required = bool(state.strategy_options.get("summarize_required", False))
        if state.summarize_fn is None:
            if required:
                raise RuntimeError(
                    "summarize strategy required but PackState.summarize_fn is None"
                )
            state.record(self.name, "skip_no_fn")
            return state

        keep_n = state.strategy_options.get("summarize_keep_messages", 4)
        if not isinstance(keep_n, int) or keep_n < 0:
            raise ValueError(
                f"summarize_keep_messages must be int >= 0, got {keep_n!r}"
            )

        system, rest = split_system(state.messages)
        if len(rest) <= keep_n:
            state.record(self.name, "skip_short")
            return state

        to_summarize = rest[: len(rest) - keep_n]
        kept = rest[len(rest) - keep_n :]
        summary_text = state.summarize_fn(to_summarize)
        if not isinstance(summary_text, str) or not summary_text.strip():
            raise RuntimeError("summarize_fn returned empty summary")

        summary_msg = {
            "role": "user",
            "content": f"[Conversation summary]\n{summary_text.strip()}",
        }
        # Align kept suffix to start_on=human when possible.
        while kept and kept[0]["role"] != "user":
            kept = kept[1:]

        state.messages = system + [summary_msg] + kept
        state.compacted = True
        state.last_compact_time = utc_now_iso()
        state.refresh_ledger()
        _log.info(
            "summarize dropped=%s kept=%s used=%s free=%s",
            len(to_summarize),
            len(kept),
            state.ledger.used,
            state.ledger.free_space,
        )
        state.record(self.name, f"dropped={len(to_summarize)} keep={len(kept)}")
        return state
