"""Harness operations shared by HTTP routes and the MCP server."""

from __future__ import annotations

import uuid
from typing import Any

from app.constellar.graph_ops import GraphValidationError, add_shard, validate_shard
from app.constellar.models import Shard
from app.constellar.send import _resolve_one_mention
from app.constellar.storage import (
    active_graph_id,
    attached_client,
    delete_memory,
    get_memory,
    insert_memory,
    last_context_read,
    list_memories,
    list_todos,
    load_graph,
    load_graph_fields,
    record_context_read,
    replace_todos,
    save_graph,
    search_turn_text,
    set_active_session,
    set_attached_client,
    touch_graph,
    update_graph_fields,
    update_memory,
)
from app.metadata_db import get_chunk_texts_for_paper, get_connection, get_paper
from app.harness.manifest import build_parts, new_id, parts_to_dict, scratchpad_text_for
from app.harness.notepad_editor import run_edit
from app.harness.notepad_text import read_document_text, write_document_text

TODO_STATUSES = ("pending", "in_progress", "done")


def _open_paper_text(paper_id: int) -> str:
    conn = get_connection()
    paper = get_paper(conn, paper_id)
    texts = get_chunk_texts_for_paper(conn, paper_id)
    conn.close()
    fname = paper["filename"]
    title = paper["title"] or fname
    body = "\n\n".join(texts) if texts else "(no indexed text for this paper)"
    return f"[Open paper: {title}]\n{body}"


def resolve_graph_id(graph_id: str | None) -> str:
    if graph_id:
        return graph_id
    active = active_graph_id()
    if not active:
        raise KeyError("No active graph. Open a conversation in the UI first.")
    return active


def _touch_active() -> None:
    gid = active_graph_id()
    if gid:
        touch_graph(gid)


def ensure_scratchpad(graph_id: str) -> str:
    fields = load_graph_fields(graph_id)
    doc_id = fields["scratchpad_document_id"]
    if doc_id:
        return doc_id
    doc_id = uuid.uuid4().hex
    write_document_text(doc_id, "", title="Scratchpad")
    update_graph_fields(graph_id, scratchpad_document_id=doc_id)
    return doc_id


def manifest(graph_id: str | None = None, *, record: bool = False, client_name: str | None = None) -> dict:
    gid = resolve_graph_id(graph_id)
    graph, state = load_graph(gid)
    fields = load_graph_fields(gid)
    doc_id = fields["scratchpad_document_id"]
    if doc_id is None:
        doc_id = ensure_scratchpad(gid)
        fields = load_graph_fields(gid)
    open_paper_id = fields["open_paper_id"]
    open_text = ""
    if open_paper_id is not None:
        open_text = _open_paper_text(int(open_paper_id))
    parts = build_parts(
        graph,
        state.current_leaf_id,
        open_paper_text=open_text,
        open_paper_id=open_paper_id,
        retrieval_scope=fields["retrieval_scope"],
        retrieval_mode=fields["retrieval_mode"],
        scratchpad_text=scratchpad_text_for(doc_id),
        scratchpad_visible=fields["scratchpad_visible"],
        scratchpad_document_id=doc_id,
    )
    body = {
        "graph_id": gid,
        "leaf_id": state.current_leaf_id,
        "revision": fields["revision"],
        "parts": parts_to_dict(parts),
        "todos_included": False,
        "memories_included": False,
    }
    if record:
        client = client_name or attached_client()["client_name"] or "unknown"
        included = [p for p in parts if p.included]
        record_context_read(
            gid,
            client,
            [p.name for p in included],
            {p.name: p.token_count for p in included},
        )
    return body


def activate(
    graph_id: str,
    leaf_id: str | None = None,
    open_paper_id: int | None = None,
    retrieval_scope: str | None = None,
    retrieval_mode: str | None = None,
    set_open_paper: bool = False,
) -> dict:
    graph, state = load_graph(graph_id)
    stored = load_graph_fields(graph_id)
    if leaf_id:
        if leaf_id not in graph.shards:
            raise KeyError(f"Leaf {leaf_id} not in graph {graph_id}")
        if state.current_leaf_id != leaf_id:
            state.current_leaf_id = leaf_id
            save_graph(graph_id, graph, state)
    updates: dict[str, Any] = {}
    if set_open_paper and stored["open_paper_id"] != open_paper_id:
        updates["open_paper_id"] = open_paper_id
    if retrieval_scope is not None and stored["retrieval_scope"] != retrieval_scope:
        updates["retrieval_scope"] = retrieval_scope
    if retrieval_mode is not None and stored["retrieval_mode"] != retrieval_mode:
        updates["retrieval_mode"] = retrieval_mode
    if updates:
        update_graph_fields(graph_id, **updates)
    set_active_session(graph_id)
    ensure_scratchpad(graph_id)
    return status(graph_id)


def _insert_before_leaf(graph, state, shard: Shard) -> None:
    leaf = graph.shards[state.current_leaf_id]
    shard.parent_ids = list(leaf.parent_ids)
    validate_shard(shard)
    add_shard(graph, shard)
    leaf.parent_ids = [shard.id]


def _mention_dict(mention: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in mention.items() if v is not None}


def publish_turn(
    graph_id: str,
    leaf_id: str,
    user_draft: str,
    system_prompt: str | None = None,
    mentions: list[dict[str, Any]] | None = None,
    open_paper_id: int | None = None,
    retrieval_scope: str | None = None,
    retrieval_mode: str | None = None,
    retrieval_service: Any = None,
) -> dict:
    graph, state = load_graph(graph_id)
    if leaf_id not in graph.shards:
        raise KeyError(f"Leaf {leaf_id} not in graph {graph_id}")
    state.current_leaf_id = leaf_id
    created: list[str] = []
    if system_prompt and system_prompt.strip():
        shard = Shard(
            id=new_id(),
            parent_ids=[],
            created_at=_now(),
            content=system_prompt.strip(),
            role="system",
        )
        _insert_before_leaf(graph, state, shard)
        created.append(shard.id)
    for mention in mentions or []:
        cleaned = _mention_dict(mention)
        blocks = _resolve_one_mention(cleaned, set(), 0)
        text = "\n\n".join(blocks)
        shard = Shard(
            id=new_id(),
            parent_ids=[],
            created_at=_now(),
            content=text,
            role="external",
            metadata={"mention": cleaned},
        )
        _insert_before_leaf(graph, state, shard)
        created.append(shard.id)
    turn_id = None
    draft = user_draft.strip()
    if draft:
        turn = Shard(
            id=new_id(),
            parent_ids=[state.current_leaf_id],
            created_at=_now(),
            user_content=user_draft,
            assistant_content="",
        )
        add_shard(graph, turn)
        state.current_leaf_id = turn.id
        turn_id = turn.id
    elif not created:
        raise ValueError("Publish needs a draft, a system prompt, or a mention.")
    save_graph(graph_id, graph, state)
    policy: dict[str, Any] = {}
    if open_paper_id is not None:
        policy["open_paper_id"] = open_paper_id
    if retrieval_scope is not None:
        policy["retrieval_scope"] = retrieval_scope
    if retrieval_mode is not None:
        policy["retrieval_mode"] = retrieval_mode
    if policy:
        update_graph_fields(graph_id, **policy)
    set_active_session(graph_id)
    ensure_scratchpad(graph_id)
    fields = load_graph_fields(graph_id)
    if turn_id:
        from app.harness.events import emit, user_turn_event

        emit(user_turn_event(graph_id, turn_id, user_draft, fields["revision"]))
    return {
        "shard_id": turn_id,
        "new_leaf_id": state.current_leaf_id,
        "created_shard_ids": created,
        "revision": fields["revision"],
    }


def complete_turn(
    graph_id: str | None,
    assistant_content: str,
    contexts: list[str] | None = None,
    citations: list[dict] | None = None,
    shard_id: str | None = None,
) -> dict:
    gid = resolve_graph_id(graph_id)
    graph, state = load_graph(gid)
    target = shard_id or state.current_leaf_id
    shard = graph.shards[target]
    if not shard.is_turn():
        raise GraphValidationError(f"Shard {target} is not a turn.")
    shard.assistant_content = assistant_content
    if contexts is not None:
        shard.contexts = contexts
    if citations is not None:
        shard.citations = citations
    save_graph(gid, graph, state)
    return {"graph_id": gid, "shard_id": target, "revision": load_graph_fields(gid)["revision"]}


def scratchpad_read(graph_id: str | None = None) -> dict:
    gid = resolve_graph_id(graph_id)
    doc_id = ensure_scratchpad(gid)
    fields = load_graph_fields(gid)
    return {
        "graph_id": gid,
        "document_id": doc_id,
        "visible": fields["scratchpad_visible"],
        "text": read_document_text(doc_id),
    }


def scratchpad_replace(text: str, graph_id: str | None = None) -> dict:
    gid = resolve_graph_id(graph_id)
    doc_id = ensure_scratchpad(gid)
    write_document_text(doc_id, text, title="Scratchpad")
    touch_graph(gid)
    return scratchpad_read(gid)


def notepad_edit(
    command: str,
    path: str = "scratchpad",
    graph_id: str | None = None,
    view_range: list | None = None,
    old_str: str | None = None,
    new_str: str | None = None,
    insert_line: int | None = None,
    insert_text: str | None = None,
    file_text: str | None = None,
) -> str:
    """text_editor_20250728 against a notepad document. `scratchpad` is the open pad."""
    if "/" in path or "\\" in path or path.startswith("."):
        raise ValueError(
            f"The path {path} is a filesystem path. Notepad paths are `scratchpad`, `notepads`, or a document id."
        )
    kwargs = dict(
        view_range=view_range,
        old_str=old_str,
        new_str=new_str,
        insert_line=insert_line,
        insert_text=insert_text,
        file_text=file_text,
    )
    if path == "notepads":
        return run_edit(command, document_id=None, label="notepads", **kwargs)
    if path == "scratchpad":
        gid = resolve_graph_id(graph_id)
        set_active_session(gid)
        if command == "create":
            fields = load_graph_fields(gid)
            doc_id = fields["scratchpad_document_id"] or uuid.uuid4().hex
            output = run_edit(command, document_id=doc_id, label="scratchpad", **kwargs)
            update_graph_fields(gid, scratchpad_document_id=doc_id)
            return output
        doc_id = ensure_scratchpad(gid)
        output = run_edit(command, document_id=doc_id, label="scratchpad", **kwargs)
        if command != "view":
            touch_graph(gid)
        return output
    output = run_edit(command, document_id=path, label=path, **kwargs)
    if command != "view":
        gid = graph_id or active_graph_id()
        if gid and load_graph_fields(gid)["scratchpad_document_id"] == path:
            touch_graph(gid)
    return output


def scratchpad_append(text: str, graph_id: str | None = None) -> dict:
    current = scratchpad_read(graph_id)
    joined = current["text"]
    if joined and text:
        joined = joined + "\n" + text
    else:
        joined = joined + text
    return scratchpad_replace(joined, current["graph_id"])


def set_scratchpad_visible(graph_id: str, visible: bool) -> dict:
    update_graph_fields(graph_id, scratchpad_visible=visible)
    return scratchpad_read(graph_id)


def resolve_document_id(path: str = "scratchpad", graph_id: str | None = None) -> str:
    """Map notepad path (`scratchpad` or document id) to a concrete document id."""
    if path == "scratchpad":
        return ensure_scratchpad(resolve_graph_id(graph_id))
    if path == "notepads" or "/" in path or "\\" in path or path.startswith("."):
        raise ValueError(f"Invalid notepad document path: {path}")
    return path


def notepad_collab(path: str = "scratchpad", graph_id: str | None = None) -> dict:
    from app.harness.collab import collab_snapshot

    doc_id = resolve_document_id(path, graph_id)
    return collab_snapshot(doc_id)


def notepad_comment_add(
    body: str,
    path: str = "scratchpad",
    graph_id: str | None = None,
    block_id: str | None = None,
    start: int = 0,
    end: int = 0,
    author: str = "agent",
) -> dict:
    from app.harness.collab import add_comment

    doc_id = resolve_document_id(path, graph_id)
    return add_comment(doc_id, body, block_id=block_id, start=start, end=end, author=author)


def notepad_comment_resolve(
    comment_id: str,
    path: str = "scratchpad",
    graph_id: str | None = None,
) -> dict:
    from app.harness.collab import resolve_comment

    doc_id = resolve_document_id(path, graph_id)
    return resolve_comment(doc_id, comment_id)


def notepad_suggest(
    old_text: str,
    new_text: str,
    path: str = "scratchpad",
    graph_id: str | None = None,
    block_id: str | None = None,
    author: str = "agent",
) -> dict:
    from app.harness.collab import suggest_edit

    doc_id = resolve_document_id(path, graph_id)
    return suggest_edit(doc_id, old_text, new_text, block_id=block_id, author=author)


def notepad_suggestion_accept(
    suggestion_id: str,
    path: str = "scratchpad",
    graph_id: str | None = None,
) -> dict:
    from app.harness.collab import accept_suggestion

    doc_id = resolve_document_id(path, graph_id)
    result = accept_suggestion(doc_id, suggestion_id)
    gid = graph_id or active_graph_id()
    if gid:
        touch_graph(gid)
    return result


def notepad_suggestion_reject(
    suggestion_id: str,
    path: str = "scratchpad",
    graph_id: str | None = None,
) -> dict:
    from app.harness.collab import reject_suggestion

    doc_id = resolve_document_id(path, graph_id)
    return reject_suggestion(doc_id, suggestion_id)


def notepad_blocks(path: str = "scratchpad", graph_id: str | None = None) -> dict:
    from app.harness.notepad_text import format_blocks_view, read_document_blocks

    doc_id = resolve_document_id(path, graph_id)
    return {
        "document_id": doc_id,
        "blocks": read_document_blocks(doc_id),
        "view": format_blocks_view(doc_id),
    }


def notepad_block_insert(
    block_type: str,
    text: str = "",
    path: str = "scratchpad",
    graph_id: str | None = None,
    index: int | None = None,
    after_id: str | None = None,
    language: str | None = None,
    checked: bool = False,
    callout_type: str = "info",
    drawing: dict | None = None,
) -> dict:
    from app.harness.notepad_text import insert_block

    doc_id = resolve_document_id(path, graph_id)
    block = insert_block(
        doc_id,
        block_type,
        text,
        index=index,
        after_id=after_id,
        language=language,
        checked=checked,
        callout_type=callout_type,
        drawing=drawing,
    )
    gid = graph_id or active_graph_id()
    if gid:
        touch_graph(gid)
    return {"document_id": doc_id, "block": block}


def notepad_block_update(
    block_id: str,
    path: str = "scratchpad",
    graph_id: str | None = None,
    block_type: str | None = None,
    text: str | None = None,
    language: str | None = None,
    checked: bool | None = None,
    callout_type: str | None = None,
    drawing: dict | None = None,
) -> dict:
    from app.harness.notepad_text import update_block

    doc_id = resolve_document_id(path, graph_id)
    block = update_block(
        doc_id,
        block_id,
        block_type=block_type,
        text=text,
        language=language,
        checked=checked,
        callout_type=callout_type,
        drawing=drawing,
    )
    gid = graph_id or active_graph_id()
    if gid:
        touch_graph(gid)
    return {"document_id": doc_id, "block": block}


def notepad_block_delete(
    block_id: str,
    path: str = "scratchpad",
    graph_id: str | None = None,
) -> dict:
    from app.harness.notepad_text import delete_block

    doc_id = resolve_document_id(path, graph_id)
    result = delete_block(doc_id, block_id)
    gid = graph_id or active_graph_id()
    if gid:
        touch_graph(gid)
    return {"document_id": doc_id, **result}


def todo_read(graph_id: str | None = None) -> dict:
    gid = resolve_graph_id(graph_id)
    return {"graph_id": gid, "items": list_todos(gid)}


def todo_write(items: list[dict], graph_id: str | None = None) -> dict:
    gid = resolve_graph_id(graph_id)
    cleaned = []
    for item in items:
        status = item["status"]
        if status not in TODO_STATUSES:
            raise ValueError(f"Todo status must be one of {TODO_STATUSES}, got {status!r}")
        cleaned.append({"text": item["text"], "status": status})
    replace_todos(gid, cleaned)
    return todo_read(gid)


def memory_search(query: str) -> list[dict]:
    needle = query.casefold()
    return [m for m in list_memories() if needle in m["text"].casefold()]


def memory_save(text: str) -> dict:
    row = insert_memory(text)
    _touch_active()
    return row


def memory_update(memory_id: str, text: str) -> dict:
    row = update_memory(memory_id, text)
    _touch_active()
    return row


def memory_forget(memory_id: str) -> None:
    delete_memory(memory_id)
    _touch_active()


def pin_memory(graph_id: str, memory_id: str) -> dict:
    memory = get_memory(memory_id)
    graph, state = load_graph(graph_id)
    shard = Shard(
        id=new_id(),
        parent_ids=[],
        created_at=_now(),
        content=memory["text"],
        role="external",
        metadata={"memory_id": memory_id},
    )
    _insert_before_leaf(graph, state, shard)
    save_graph(graph_id, graph, state)
    set_active_session(graph_id)
    return {"shard_id": shard.id, "revision": load_graph_fields(graph_id)["revision"]}


def write_summary(text: str, graph_id: str | None = None) -> dict:
    gid = resolve_graph_id(graph_id)
    graph, state = load_graph(gid)
    shard = Shard(
        id=new_id(),
        parent_ids=[],
        created_at=_now(),
        content=text,
        role="summary",
    )
    _insert_before_leaf(graph, state, shard)
    save_graph(gid, graph, state)
    return {"graph_id": gid, "shard_id": shard.id, "revision": load_graph_fields(gid)["revision"]}


def search_history(query: str, limit: int = 20) -> list[dict]:
    if not query.strip():
        raise ValueError("query is required")
    return search_turn_text(query.strip(), limit)


def note_client(name: str, version: str) -> None:
    set_attached_client(name, version)


def graph_view_extra(graph_id: str) -> dict:
    fields = load_graph_fields(graph_id)
    if fields["scratchpad_document_id"] is None:
        ensure_scratchpad(graph_id)
        fields = load_graph_fields(graph_id)
    return {
        "revision": fields["revision"],
        "scratchpad_document_id": fields["scratchpad_document_id"],
        "scratchpad_visible": fields["scratchpad_visible"],
        "open_paper_id": fields["open_paper_id"],
        "retrieval_scope": fields["retrieval_scope"],
        "retrieval_mode": fields["retrieval_mode"],
        "todos": list_todos(graph_id),
    }


def status(graph_id: str | None = None) -> dict:
    client = attached_client()
    gid = graph_id or client["active_graph_id"]
    body: dict[str, Any] = {
        "active_graph_id": client["active_graph_id"],
        "client_name": client["client_name"],
        "client_version": client["client_version"],
        "last_read": last_context_read(),
        "memories": list_memories(),
    }
    if gid:
        view = manifest(gid, record=False)
        fields = load_graph_fields(gid)
        body.update(
            {
                "graph_id": gid,
                "revision": fields["revision"],
                "leaf_id": fields["current_leaf_id"],
                "scratchpad_document_id": fields["scratchpad_document_id"],
                "scratchpad_visible": fields["scratchpad_visible"],
                "open_paper_id": fields["open_paper_id"],
                "retrieval_scope": fields["retrieval_scope"],
                "retrieval_mode": fields["retrieval_mode"],
                "todos": list_todos(gid),
                "parts": [
                    {
                        "name": part["name"],
                        "included": part["included"],
                        "token_count": part["token_count"],
                    }
                    for part in view["parts"]
                ],
            }
        )
    return body


def default_seed_paper_ids(graph_id: str | None = None) -> list[int]:
    gid = resolve_graph_id(graph_id)
    graph, state = load_graph(gid)
    fields = load_graph_fields(gid)
    seeds: list[int] = []
    from app.constellar.graph_ops import collect_path_to_root

    for shard in collect_path_to_root(graph, state.current_leaf_id):
        if not shard.visible or shard.role != "external" or not shard.metadata:
            continue
        mention = shard.metadata["mention"] if "mention" in shard.metadata else None
        if mention and "paper_id" in mention and mention["paper_id"] is not None:
            pid = int(mention["paper_id"])
            if pid not in seeds:
                seeds.append(pid)
    if fields["open_paper_id"] is not None:
        pid = int(fields["open_paper_id"])
        if pid not in seeds:
            seeds.append(pid)
    return seeds


def _now() -> float:
    import time

    return time.time()
