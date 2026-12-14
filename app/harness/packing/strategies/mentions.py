"""@-mention block injection into the last user turn.

Caller resolves mention text; this strategy decides whether/how much fits
under an optional token seat (strategy_options['mentions_max_tokens']).
"""

from __future__ import annotations

from app.harness.packing.ledger import text_as_user_message_tokens
from app.harness.packing.state import PackState


class MentionsStrategy:
    name = "mentions"

    def apply(self, state: PackState) -> PackState:
        blocks = list(state.mention_blocks)
        if not blocks:
            state.record(self.name, "skip")
            state.refresh_ledger()
            return state

        c = state.require_counter()
        max_tok = state.strategy_options.get("mentions_max_tokens")
        kept: list[str] = []
        if max_tok is None:
            kept = blocks
        else:
            if not isinstance(max_tok, int) or max_tok < 0:
                raise ValueError(
                    f"mentions_max_tokens must be int >= 0, got {max_tok!r}"
                )
            used = 0
            for b in blocks:
                t = text_as_user_message_tokens(b, c)
                if kept and used + t > max_tok:
                    break
                if not kept and t > max_tok:
                    # Single block exceeds seat — fail loud rather than silent truncate.
                    raise RuntimeError(
                        f"mention block alone exceeds mentions_max_tokens={max_tok} "
                        f"(tokens={t})"
                    )
                kept.append(b)
                used += t

        if not kept:
            state.record(self.name, "none_fit")
            state.refresh_ledger()
            return state

        prefix = "\n\n".join(kept)
        msgs = state.messages
        if not msgs or msgs[-1]["role"] != "user":
            raise RuntimeError(
                "mentions strategy requires last message role=user to inject blocks"
            )
        msgs[-1] = {
            "role": "user",
            "content": f"Referenced context:\n{prefix}\n\n{msgs[-1]['content']}",
        }
        state.messages = msgs
        state.refresh_ledger()
        state.record(self.name, f"blocks={len(kept)}/{len(blocks)}")
        return state
