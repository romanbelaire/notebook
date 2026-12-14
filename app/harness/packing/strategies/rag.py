"""RAG seat budget — LlamaIndex-style keep ranked nodes until token sum hits limit.

Nodes arrive pre-ranked from retrieval; we stop when the seat is full.
strategy_options['rag_max_tokens'] caps the injected context block (optional).
"""

from __future__ import annotations

from app.harness.packing.ledger import text_as_user_message_tokens
from app.harness.packing.state import PackState


class RagSeatStrategy:
    name = "rag"

    def apply(self, state: PackState) -> PackState:
        nodes = list(state.rag_nodes)
        if not nodes:
            state.record(self.name, "skip")
            state.refresh_ledger()
            return state

        c = state.require_counter()
        max_tok = state.strategy_options.get("rag_max_tokens")
        kept_texts: list[str] = []
        if max_tok is None:
            kept_texts = [n.text for n in nodes]
        else:
            if not isinstance(max_tok, int) or max_tok < 0:
                raise ValueError(f"rag_max_tokens must be int >= 0, got {max_tok!r}")
            used = 0
            for n in nodes:
                t = text_as_user_message_tokens(n.text, c)
                if kept_texts and used + t > max_tok:
                    break
                if not kept_texts and t > max_tok:
                    raise RuntimeError(
                        f"first RAG node exceeds rag_max_tokens={max_tok} (tokens={t})"
                    )
                kept_texts.append(n.text)
                used += t

        if not kept_texts:
            state.record(self.name, "none_fit")
            state.refresh_ledger()
            return state

        context_block = "\n---\n".join(kept_texts)
        msgs = state.messages
        if not msgs or msgs[-1]["role"] != "user":
            raise RuntimeError(
                "rag strategy requires last message role=user to inject context"
            )
        msgs[-1] = {
            "role": "user",
            "content": f"Context:\n{context_block}\n\n{msgs[-1]['content']}",
        }
        state.messages = msgs
        state.refresh_ledger()
        state.record(self.name, f"nodes={len(kept_texts)}/{len(nodes)}")
        return state
