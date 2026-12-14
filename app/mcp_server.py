"""MCP streamable-HTTP handler for the Notebook harness.

The PyPI ``mcp`` package requires Python 3.10. This process is the long-running
server, so the JSON-RPC methods live here and stay importable on 3.9. Clients
POST JSON-RPC to ``/mcp``. A stdio process in ``app.mcp_stdio`` forwards to that URL.
"""

from __future__ import annotations

import json
from typing import Any

from app.harness.service import (
    complete_turn,
    default_seed_paper_ids,
    manifest,
    memory_forget,
    memory_save,
    memory_search,
    memory_update,
    note_client,
    notepad_block_delete,
    notepad_block_insert,
    notepad_block_update,
    notepad_blocks,
    notepad_collab,
    notepad_comment_add,
    notepad_comment_resolve,
    notepad_edit,
    notepad_suggest,
    notepad_suggestion_accept,
    notepad_suggestion_reject,
    publish_turn,
    resolve_graph_id,
    scratchpad_append,
    scratchpad_read,
    scratchpad_replace,
    search_history,
    todo_read,
    todo_write,
    write_summary,
)
from app.tools.context import ToolContext
from app.tools.execute import execute_tool

PROTOCOL_VERSION = "2025-03-26"

_TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_context",
        "description": "Read the explicit context parts for the active graph. This is the only conversation context. Todos and unpinned memories are not included.",
        "inputSchema": {
            "type": "object",
            "properties": {"graph_id": {"type": "string"}},
        },
    },
    {
        "name": "search_corpus",
        "description": "Semantic search over indexed paper chunks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "scope": {"type": "string", "enum": ["default", "local", "wide", "corpus"]},
                "mode": {"type": "string", "enum": ["default", "depth"]},
                "k": {"type": "integer"},
                "seed_paper_ids": {"type": "array", "items": {"type": "integer"}},
                "graph_id": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_paper_outline",
        "description": "Return the section tree for a paper.",
        "inputSchema": {
            "type": "object",
            "properties": {"paper_id": {"type": "integer"}},
            "required": ["paper_id"],
        },
    },
    {
        "name": "get_section_chunks",
        "description": "Load indexed chunk text for one section of a paper.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "paper_id": {"type": "integer"},
                "section_path": {"type": "string"},
            },
            "required": ["paper_id", "section_path"],
        },
    },
    {
        "name": "get_paper_references",
        "description": "List bibliographic references cited by a paper.",
        "inputSchema": {
            "type": "object",
            "properties": {"paper_id": {"type": "integer"}},
            "required": ["paper_id"],
        },
    },
    {
        "name": "get_papers_citing",
        "description": "List library papers that cite a paper.",
        "inputSchema": {
            "type": "object",
            "properties": {"paper_id": {"type": "integer"}},
            "required": ["paper_id"],
        },
    },
    {
        "name": "get_kg_neighbors",
        "description": "Find knowledge-graph neighbor papers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "paper_ids": {"type": "array", "items": {"type": "integer"}},
                "hops": {"type": "integer"},
            },
            "required": ["paper_ids"],
        },
    },
    {
        "name": "list_paper_annotations",
        "description": "List user highlights and notes for a paper.",
        "inputSchema": {
            "type": "object",
            "properties": {"paper_id": {"type": "integer"}},
            "required": ["paper_id"],
        },
    },
    {
        "name": "scratchpad_read",
        "description": "Read the scratchpad for the active graph.",
        "inputSchema": {"type": "object", "properties": {"graph_id": {"type": "string"}}},
    },
    {
        "name": "scratchpad_append",
        "description": "Append text to the scratchpad.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "graph_id": {"type": "string"}},
            "required": ["text"],
        },
    },
    {
        "name": "scratchpad_replace",
        "description": "Replace the scratchpad text.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "graph_id": {"type": "string"}},
            "required": ["text"],
        },
    },
    {
        "name": "str_replace_based_edit_tool",
        "description": "Claude text editor (text_editor_20250728) for the open notepad. path `scratchpad` is the document shown in the notepad tab. path `notepads` lists documents. Any other path is a notepad document id. Commands: view, str_replace, insert, create. Do not pass a filesystem path. Prefer notepad_suggest when the user is reviewing proposals.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "enum": ["view", "create", "str_replace", "insert"]},
                "path": {"type": "string", "description": "scratchpad, notepads, or a notepad document id"},
                "view_range": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "1-indexed [start, end]. end -1 reads through the last line.",
                },
                "old_str": {"type": "string"},
                "new_str": {"type": "string"},
                "insert_line": {"type": "integer", "description": "Insert after this 1-indexed line. 0 inserts at the start."},
                "insert_text": {"type": "string"},
                "file_text": {"type": "string"},
                "graph_id": {"type": "string"},
            },
            "required": ["command", "path"],
        },
    },
    {
        "name": "notepad_collab",
        "description": "List open comments and pending suggestions on a notepad document.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "scratchpad or a notepad document id"},
                "graph_id": {"type": "string"},
            },
        },
    },
    {
        "name": "notepad_comment",
        "description": "Add an anchored comment on a notepad document. Prefer this over editing when giving feedback.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "body": {"type": "string"},
                "path": {"type": "string"},
                "block_id": {"type": "string"},
                "start": {"type": "integer"},
                "end": {"type": "integer"},
                "graph_id": {"type": "string"},
            },
            "required": ["body"],
        },
    },
    {
        "name": "notepad_comment_resolve",
        "description": "Mark a notepad comment resolved.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "comment_id": {"type": "string"},
                "path": {"type": "string"},
                "graph_id": {"type": "string"},
            },
            "required": ["comment_id"],
        },
    },
    {
        "name": "notepad_suggest",
        "description": "Propose a pending text replacement for the user to accept or reject in Suggesting mode. Does not modify the document until accepted.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
                "path": {"type": "string"},
                "block_id": {"type": "string"},
                "graph_id": {"type": "string"},
            },
            "required": ["old_text", "new_text"],
        },
    },
    {
        "name": "notepad_suggestion_accept",
        "description": "Accept a pending notepad suggestion and apply it to the document.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "suggestion_id": {"type": "string"},
                "path": {"type": "string"},
                "graph_id": {"type": "string"},
            },
            "required": ["suggestion_id"],
        },
    },
    {
        "name": "notepad_suggestion_reject",
        "description": "Reject a pending notepad suggestion without changing the document.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "suggestion_id": {"type": "string"},
                "path": {"type": "string"},
                "graph_id": {"type": "string"},
            },
            "required": ["suggestion_id"],
        },
    },
    {
        "name": "notepad_blocks",
        "description": "List Stylus blocks with ids, types, and text. Prefer this over plain scratchpad_read when structure matters (headings, code, lists, callouts).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "graph_id": {"type": "string"},
            },
        },
    },
    {
        "name": "notepad_block_insert",
        "description": "Insert a typed Stylus block. Types: Paragraph, Heading1-Heading5, Quote, List, NumberedList, Code, Checkbox, Callout, Latex, Mermaid, Divider, DrawingPad. Place with index (0-based) or after_id. DrawingPad accepts optional drawing={width,height,strokes,image_base64} (or text JSON of the same).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "block_type": {"type": "string"},
                "text": {"type": "string"},
                "path": {"type": "string"},
                "index": {"type": "integer"},
                "after_id": {"type": "string"},
                "language": {"type": "string"},
                "checked": {"type": "boolean"},
                "callout_type": {"type": "string"},
                "drawing": {"type": "object"},
                "graph_id": {"type": "string"},
            },
            "required": ["block_type"],
        },
    },
    {
        "name": "notepad_block_update",
        "description": "Change a block's type and/or text (and Code language / Checkbox checked / Callout callout_type / DrawingPad drawing).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "block_id": {"type": "string"},
                "block_type": {"type": "string"},
                "text": {"type": "string"},
                "path": {"type": "string"},
                "language": {"type": "string"},
                "checked": {"type": "boolean"},
                "callout_type": {"type": "string"},
                "drawing": {"type": "object"},
                "graph_id": {"type": "string"},
            },
            "required": ["block_id"],
        },
    },
    {
        "name": "notepad_block_delete",
        "description": "Delete a Stylus block by id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "block_id": {"type": "string"},
                "path": {"type": "string"},
                "graph_id": {"type": "string"},
            },
            "required": ["block_id"],
        },
    },
    {
        "name": "memory_search",
        "description": "Search durable memories. Unpinned memories are not part of get_context.",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "memory_save",
        "description": "Save a durable memory the user can see, edit, and delete.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
    {
        "name": "memory_update",
        "description": "Replace the text of a durable memory.",
        "inputSchema": {
            "type": "object",
            "properties": {"memory_id": {"type": "string"}, "text": {"type": "string"}},
            "required": ["memory_id", "text"],
        },
    },
    {
        "name": "memory_forget",
        "description": "Delete a durable memory.",
        "inputSchema": {
            "type": "object",
            "properties": {"memory_id": {"type": "string"}},
            "required": ["memory_id"],
        },
    },
    {
        "name": "todo_read",
        "description": "Read the task list for the active graph. Not part of get_context.",
        "inputSchema": {"type": "object", "properties": {"graph_id": {"type": "string"}}},
    },
    {
        "name": "todo_write",
        "description": "Replace the task list. Each item has text and status pending, in_progress, or done.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "items": {"type": "array"},
                "graph_id": {"type": "string"},
            },
            "required": ["items"],
        },
    },
    {
        "name": "write_summary",
        "description": "Insert a summary shard on the path to the active leaf. Do not delete older turns.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "graph_id": {"type": "string"}},
            "required": ["text"],
        },
    },
    {
        "name": "search_history",
        "description": "Search turn text across graphs.",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query"],
        },
    },
    {
        "name": "refresh_ui",
        "description": "Close the native Notebook window, rebuild the debug binary, and launch it again. The newest saved conversation opens.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "capture_ui",
        "description": "Capture the native Notebook window to a PNG. Pass element to crop to one region (header, tabs, sidebar, content, chat, transcript, composer, input, send).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "element": {
                    "type": "string",
                    "description": "Region name. Omit it to capture the whole window.",
                },
            },
        },
    },
    {
        "name": "publish_turn",
        "description": "Publish a user turn onto the active leaf. The UI is the normal way to do this.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "user_draft": {"type": "string"},
                "graph_id": {"type": "string"},
                "leaf_id": {"type": "string"},
                "system_prompt": {"type": "string"},
            },
            "required": ["user_draft"],
        },
    },
    {
        "name": "complete_turn",
        "description": "Write the assistant reply onto the open turn so the UI can show it.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "assistant_content": {"type": "string"},
                "contexts": {"type": "array", "items": {"type": "string"}},
                "citations": {"type": "array"},
                "shard_id": {"type": "string"},
                "graph_id": {"type": "string"},
            },
            "required": ["assistant_content"],
        },
    },
    {
        "name": "spawn_subagents",
        "description": (
            "Run ephemeral specialist trajectories: each writes sibling Constellar shards "
            "from parent_leaf_id and ends (no lasting subagent session). Optionally merge "
            "onto a shared multi-parent join leaf. Later agents only see the graph snapshot; "
            "inclusion is path/visibility/compile — authorship does not matter. "
            "Spawn CLI: builtin | claude_code | codex | cursor."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "parent_leaf_id": {"type": "string"},
                "specialists": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "task": {"type": "string"},
                            "agent": {"type": "string"},
                            "label": {"type": "string"},
                            "system_prompt": {"type": "string"},
                        },
                        "required": ["task"],
                    },
                },
                "join": {"type": "boolean"},
                "activate_join": {"type": "boolean"},
                "join_title": {"type": "string"},
                "join_kind": {
                    "type": "string",
                    "description": "summary (default) or turn",
                },
                "graph_id": {"type": "string"},
            },
            "required": ["parent_leaf_id", "specialists"],
        },
    },
    {
        "name": "join_subagents",
        "description": (
            "Reconverge existing trajectory shards onto one shared descendant with "
            "multi-parent edges (Constellar DAG merge). Does not resume subagent "
            "sessions — only shard ids + visibility matter."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "parent_leaf_id": {
                    "type": "string",
                    "description": "Fork point; every branch must be a DAG descendant.",
                },
                "branch_leaf_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "title": {"type": "string"},
                "activate": {"type": "boolean"},
                "join_kind": {"type": "string"},
                "user_draft": {"type": "string"},
                "graph_id": {"type": "string"},
            },
            "required": ["parent_leaf_id", "branch_leaf_ids"],
        },
    },
]


def _retrieval():
    from rag_server.main import _get_retrieval

    return _get_retrieval()


def _tool_context(graph_id: str | None) -> ToolContext:
    svc = _retrieval()
    gid = resolve_graph_id(graph_id)

    def retrieval_fn(q: str, k: int, hints=None):
        return svc.retrieve(q, k, hints=hints)

    return ToolContext(retrieval=retrieval_fn, retrieval_service=svc, graph_id=gid, mentions=[])


def _corpus(name: str, arguments: dict[str, Any]) -> str:
    graph_id = arguments.get("graph_id")
    tool_input = {k: v for k, v in arguments.items() if k != "graph_id"}
    if name == "search_corpus":
        tool_input.setdefault("scope", "default")
        tool_input.setdefault("mode", "default")
        tool_input.setdefault("k", 6)
        if not tool_input.get("seed_paper_ids"):
            tool_input["seed_paper_ids"] = default_seed_paper_ids(graph_id)
    if name == "get_kg_neighbors":
        tool_input.setdefault("hops", 1)
    return execute_tool(name, tool_input, _tool_context(graph_id))


def call_tool(name: str, arguments: dict[str, Any]) -> str:
    graph_id = arguments.get("graph_id")
    if name == "get_context":
        return json.dumps(manifest(graph_id, record=True))
    if name in {
        "search_corpus",
        "get_paper_outline",
        "get_section_chunks",
        "get_paper_references",
        "get_papers_citing",
        "get_kg_neighbors",
        "list_paper_annotations",
    }:
        return _corpus(name, arguments)
    if name == "scratchpad_read":
        return json.dumps(scratchpad_read(graph_id))
    if name == "scratchpad_append":
        return json.dumps(scratchpad_append(arguments["text"], graph_id))
    if name == "scratchpad_replace":
        return json.dumps(scratchpad_replace(arguments["text"], graph_id))
    if name == "str_replace_based_edit_tool":
        return notepad_edit(
            arguments["command"],
            path=arguments.get("path") or "scratchpad",
            graph_id=graph_id,
            view_range=arguments.get("view_range"),
            old_str=arguments.get("old_str"),
            new_str=arguments.get("new_str"),
            insert_line=arguments.get("insert_line"),
            insert_text=arguments.get("insert_text"),
            file_text=arguments.get("file_text"),
        )
    if name == "notepad_collab":
        return json.dumps(notepad_collab(arguments.get("path") or "scratchpad", graph_id))
    if name == "notepad_comment":
        return json.dumps(
            notepad_comment_add(
                arguments["body"],
                path=arguments.get("path") or "scratchpad",
                graph_id=graph_id,
                block_id=arguments.get("block_id"),
                start=int(arguments.get("start") or 0),
                end=int(arguments.get("end") or 0),
            )
        )
    if name == "notepad_comment_resolve":
        return json.dumps(
            notepad_comment_resolve(
                arguments["comment_id"],
                path=arguments.get("path") or "scratchpad",
                graph_id=graph_id,
            )
        )
    if name == "notepad_suggest":
        return json.dumps(
            notepad_suggest(
                arguments["old_text"],
                arguments["new_text"],
                path=arguments.get("path") or "scratchpad",
                graph_id=graph_id,
                block_id=arguments.get("block_id"),
            )
        )
    if name == "notepad_suggestion_accept":
        return json.dumps(
            notepad_suggestion_accept(
                arguments["suggestion_id"],
                path=arguments.get("path") or "scratchpad",
                graph_id=graph_id,
            )
        )
    if name == "notepad_suggestion_reject":
        return json.dumps(
            notepad_suggestion_reject(
                arguments["suggestion_id"],
                path=arguments.get("path") or "scratchpad",
                graph_id=graph_id,
            )
        )
    if name == "notepad_blocks":
        return json.dumps(notepad_blocks(arguments.get("path") or "scratchpad", graph_id))
    if name == "notepad_block_insert":
        return json.dumps(
            notepad_block_insert(
                arguments["block_type"],
                text=arguments.get("text") or "",
                path=arguments.get("path") or "scratchpad",
                graph_id=graph_id,
                index=arguments.get("index"),
                after_id=arguments.get("after_id"),
                language=arguments.get("language"),
                checked=bool(arguments.get("checked") or False),
                callout_type=arguments.get("callout_type") or "info",
                drawing=arguments.get("drawing"),
            )
        )
    if name == "notepad_block_update":
        return json.dumps(
            notepad_block_update(
                arguments["block_id"],
                path=arguments.get("path") or "scratchpad",
                graph_id=graph_id,
                block_type=arguments.get("block_type"),
                text=arguments.get("text"),
                language=arguments.get("language"),
                checked=arguments.get("checked"),
                callout_type=arguments.get("callout_type"),
                drawing=arguments.get("drawing"),
            )
        )
    if name == "notepad_block_delete":
        return json.dumps(
            notepad_block_delete(
                arguments["block_id"],
                path=arguments.get("path") or "scratchpad",
                graph_id=graph_id,
            )
        )
    if name == "memory_search":
        return json.dumps(memory_search(arguments["query"]))
    if name == "memory_save":
        return json.dumps(memory_save(arguments["text"]))
    if name == "memory_update":
        return json.dumps(memory_update(arguments["memory_id"], arguments["text"]))
    if name == "memory_forget":
        memory_forget(arguments["memory_id"])
        return json.dumps({"deleted": arguments["memory_id"]})
    if name == "todo_read":
        return json.dumps(todo_read(graph_id))
    if name == "todo_write":
        return json.dumps(todo_write(arguments["items"], graph_id))
    if name == "write_summary":
        return json.dumps(write_summary(arguments["text"], graph_id))
    if name == "search_history":
        return json.dumps(search_history(arguments["query"], int(arguments.get("limit", 20))))
    if name == "refresh_ui":
        from app.harness.refresh import refresh_ui

        return json.dumps(refresh_ui())
    if name == "capture_ui":
        from app.harness.capture import capture_ui

        return json.dumps(capture_ui(element=arguments.get("element") or ""))
    if name == "publish_turn":
        from app.constellar.storage import load_graph

        gid = resolve_graph_id(graph_id)
        _graph, state = load_graph(gid)
        return json.dumps(
            publish_turn(
                gid,
                arguments.get("leaf_id") or state.current_leaf_id,
                arguments["user_draft"],
                system_prompt=arguments.get("system_prompt"),
                retrieval_service=_retrieval(),
            )
        )
    if name == "complete_turn":
        return json.dumps(
            complete_turn(
                graph_id,
                arguments["assistant_content"],
                contexts=arguments.get("contexts") or [],
                citations=arguments.get("citations") or [],
                shard_id=arguments.get("shard_id"),
            )
        )
    if name == "spawn_subagents":
        from rag_server.main import _DEFAULT_LOCAL_MODEL_ID, _get_rag, _get_retrieval
        from app.harness.subagents import spawn_subagents

        gid = resolve_graph_id(graph_id)
        specialists = arguments["specialists"]
        if not specialists:
            raise ValueError("specialists must be non-empty")
        provider = arguments.get("provider") or "local"
        model_id = arguments.get("model_id") or (
            _DEFAULT_LOCAL_MODEL_ID if provider == "local" else None
        )
        needs_builtin = any(
            (s.get("agent") or "builtin") in ("", "builtin") for s in specialists
        )
        rag = _get_rag(model_id) if needs_builtin and provider == "local" else None
        retrieval = _get_retrieval().retrieve if needs_builtin else None
        return json.dumps(
            spawn_subagents(
                gid,
                arguments["parent_leaf_id"],
                specialists,
                join=bool(arguments.get("join", True)),
                activate_join=bool(arguments.get("activate_join", True)),
                join_title=arguments.get("join_title"),
                join_kind=arguments.get("join_kind") or "summary",
                join_user_draft=arguments.get("join_user_draft"),
                provider=provider,
                model_id=model_id,
                openai_model=arguments.get("openai_model"),
                rag=rag,
                retrieval=retrieval,
                session_id=gid,
            )
        )
    if name == "join_subagents":
        from app.harness.subagents import join_subagent_branches

        gid = resolve_graph_id(graph_id)
        return json.dumps(
            join_subagent_branches(
                gid,
                arguments["parent_leaf_id"],
                arguments["branch_leaf_ids"],
                title=arguments.get("title"),
                activate=bool(arguments.get("activate", True)),
                join_kind=arguments.get("join_kind") or "summary",
                user_draft=arguments.get("user_draft"),
                session_id=gid,
            )
        )
    raise ValueError(f"Unknown tool: {name}")


def handle_rpc(message: dict[str, Any]) -> dict[str, Any] | None:
    """Return a JSON-RPC response, or None for notifications."""
    method = message["method"]
    msg_id = message.get("id")
    params = message.get("params") or {}
    if method.startswith("notifications/"):
        return None
    if method == "initialize":
        client = params.get("clientInfo") or {}
        if client.get("name"):
            note_client(client["name"], client.get("version") or "")
        return _result(
            msg_id,
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "Notebook", "version": "1.0.0"},
            },
        )
    if method == "ping":
        return _result(msg_id, {})
    if method == "tools/list":
        return _result(msg_id, {"tools": _TOOLS})
    if method == "tools/call":
        name = params["name"]
        arguments = params.get("arguments") or {}
        try:
            text = call_tool(name, arguments)
            return _result(msg_id, {"content": [{"type": "text", "text": text}], "isError": False})
        except Exception as exc:
            return _result(
                msg_id,
                {"content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}], "isError": True},
            )
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _result(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}
