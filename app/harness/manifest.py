"""Build the named context parts on the active path. No model call."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from app.constellar.graph_ops import collect_path_to_root
from app.constellar.models import ConversationGraph, Shard
from app.constellar.tokens import count_tokens
from app.harness.notepad_text import read_document_text


@dataclass
class ContextPart:
    name: str
    included: bool
    text: str
    token_count: int
    shard_ids: list[str] = field(default_factory=list)


def _tokens(text: str) -> int:
    if not text:
        return 0
    return count_tokens([{"role": "user", "content": text}], "openai")


def _turn_block(shard: Shard) -> str:
    lines: list[str] = []
    if shard.user_visible:
        user = shard.user_content or ""
        if shard.contexts:
            ctx = "\n---\n".join(shard.contexts)
            user = f"Context:\n{ctx}\n\n{user}"
        if shard.notes:
            notes_block = "\n".join(f"- {note}" for note in shard.notes)
            user = f"{user}\n\nUser notes on this message:\n{notes_block}"
        lines.append(f"user:\n{user}")
    if shard.assistant_content and shard.assistant_visible:
        lines.append(f"assistant:\n{shard.assistant_content}")
    return "\n\n".join(lines)


def build_parts(
    graph: ConversationGraph,
    leaf_id: str,
    *,
    open_paper_text: str,
    open_paper_id: int | None,
    retrieval_scope: str | None,
    retrieval_mode: str | None,
    scratchpad_text: str,
    scratchpad_visible: bool,
    scratchpad_document_id: str | None,
) -> list[ContextPart]:
    path = collect_path_to_root(graph, leaf_id)
    visible = [s for s in path if s.visible]

    transcript_chunks: list[str] = []
    transcript_ids: list[str] = []
    system_chunks: list[str] = []
    system_ids: list[str] = []
    attachment_chunks: list[str] = []
    attachment_ids: list[str] = []
    summary_chunks: list[str] = []
    summary_ids: list[str] = []

    for shard in visible:
        if shard.is_turn():
            block = _turn_block(shard)
            if block:
                transcript_chunks.append(block)
                transcript_ids.append(shard.id)
        elif shard.is_special() and shard.role == "system":
            system_chunks.append(shard.content or "")
            system_ids.append(shard.id)
        elif shard.is_special() and shard.role == "external":
            attachment_chunks.append(shard.content or "")
            attachment_ids.append(shard.id)
        elif shard.is_special() and shard.role == "summary":
            summary_chunks.append(shard.content or "")
            summary_ids.append(shard.id)

    transcript = "\n\n".join(transcript_chunks)
    system = "\n\n".join(system_chunks)
    attachments = "\n\n".join(attachment_chunks)
    summary = "\n\n".join(summary_chunks)
    policy_bits = []
    if retrieval_scope:
        policy_bits.append(f"scope={retrieval_scope}")
    if retrieval_mode:
        policy_bits.append(f"mode={retrieval_mode}")
    if open_paper_id is not None:
        policy_bits.append(f"open_paper_id={open_paper_id}")
    retrieval = " ".join(policy_bits) if policy_bits else "scope=default"
    scratch_included = scratchpad_visible and scratchpad_document_id is not None
    scratch_text = scratchpad_text if scratch_included else ""

    parts = [
        ContextPart("transcript", True, transcript, _tokens(transcript), transcript_ids),
        ContextPart("system", bool(system_ids), system, _tokens(system), system_ids),
        ContextPart("attachments", bool(attachment_ids), attachments, _tokens(attachments), attachment_ids),
        ContextPart("summary", bool(summary_ids), summary, _tokens(summary), summary_ids),
        ContextPart(
            "open_paper",
            open_paper_id is not None,
            open_paper_text if open_paper_id is not None else "",
            _tokens(open_paper_text) if open_paper_id is not None else 0,
            [],
        ),
        ContextPart("retrieval", True, retrieval, 0, []),
        ContextPart(
            "scratchpad",
            scratch_included,
            scratch_text,
            _tokens(scratch_text),
            [scratchpad_document_id] if scratchpad_document_id else [],
        ),
    ]
    return parts


def parts_to_dict(parts: list[ContextPart]) -> list[dict]:
    return [
        {
            "name": part.name,
            "included": part.included,
            "text": part.text,
            "token_count": part.token_count,
            "shard_ids": part.shard_ids,
        }
        for part in parts
    ]


def new_id() -> str:
    return uuid.uuid4().hex


def scratchpad_text_for(document_id: str | None) -> str:
    if document_id is None:
        return ""
    return read_document_text(document_id)
