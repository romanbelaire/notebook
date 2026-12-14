"""HTTP routes for the agent harness. Registered onto the FastAPI app."""

from __future__ import annotations

import json
import queue
from typing import Any, Optional

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from app.mcp_server import handle_rpc

from app.constellar.graph_ops import GraphValidationError
from app.harness.events import open_user_turn, subscribe, unsubscribe
from app.harness.service import (
    activate,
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
    notepad_suggest,
    notepad_suggestion_accept,
    notepad_suggestion_reject,
    pin_memory,
    publish_turn,
    resolve_document_id,
    resolve_graph_id,
    scratchpad_append,
    scratchpad_read,
    scratchpad_replace,
    search_history,
    set_scratchpad_visible,
    status,
    todo_write,
    write_summary,
)
from app.tools.context import ToolContext
from app.tools.execute import execute_tool


class ActivateRequest(BaseModel):
    leaf_id: Optional[str] = None
    open_paper_id: Optional[int] = None
    retrieval_scope: Optional[str] = None
    retrieval_mode: Optional[str] = None
    set_open_paper: bool = False


class PublishRequest(BaseModel):
    current_leaf_id: str
    user_draft: str = ""
    system_prompt: Optional[str] = None
    mentions: list[dict[str, Any]] = Field(default_factory=list)
    open_paper_id: Optional[int] = None
    retrieval_scope: Optional[str] = None
    retrieval_mode: Optional[str] = None


class CompleteTurnRequest(BaseModel):
    assistant_content: str
    contexts: list[str] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    shard_id: Optional[str] = None


class ScratchpadTextRequest(BaseModel):
    text: str


class ScratchpadVisibleRequest(BaseModel):
    visible: bool


class TodoWriteRequest(BaseModel):
    items: list[dict[str, str]]


class MemoryTextRequest(BaseModel):
    text: str


class SummaryRequest(BaseModel):
    text: str


class ClientRequest(BaseModel):
    name: str
    version: str = ""


class ToolRequest(BaseModel):
    name: str
    input: dict[str, Any] = Field(default_factory=dict)
    graph_id: Optional[str] = None


class ScratchpadAppendRequest(BaseModel):
    text: str
    graph_id: Optional[str] = None


class NotepadCommentRequest(BaseModel):
    body: str
    path: str = "scratchpad"
    block_id: Optional[str] = None
    start: int = 0
    end: int = 0
    graph_id: Optional[str] = None


class NotepadSuggestRequest(BaseModel):
    old_text: str
    new_text: str
    path: str = "scratchpad"
    block_id: Optional[str] = None
    graph_id: Optional[str] = None


class NotepadSuggestionActionRequest(BaseModel):
    path: str = "scratchpad"
    graph_id: Optional[str] = None


class NotepadCommentResolveRequest(BaseModel):
    path: str = "scratchpad"
    graph_id: Optional[str] = None


class NotepadBlockInsertRequest(BaseModel):
    block_type: str
    text: str = ""
    path: str = "scratchpad"
    index: Optional[int] = None
    after_id: Optional[str] = None
    language: Optional[str] = None
    checked: bool = False
    callout_type: str = "info"
    drawing: Optional[dict] = None
    graph_id: Optional[str] = None


class NotepadBlockUpdateRequest(BaseModel):
    block_id: str
    path: str = "scratchpad"
    block_type: Optional[str] = None
    text: Optional[str] = None
    language: Optional[str] = None
    checked: Optional[bool] = None
    callout_type: Optional[str] = None
    drawing: Optional[dict] = None
    graph_id: Optional[str] = None


class NotepadBlockDeleteRequest(BaseModel):
    block_id: str
    path: str = "scratchpad"
    graph_id: Optional[str] = None


class SubagentSpecialist(BaseModel):
    task: str
    agent: str = "builtin"
    label: Optional[str] = None
    system_prompt: Optional[str] = None
    mentions: list[dict[str, Any]] = Field(default_factory=list)
    provider: Optional[str] = None
    model_id: Optional[str] = None
    openai_model: Optional[str] = None


class SubagentsSpawnRequest(BaseModel):
    """Ephemeral specialist trajectories from parent_leaf_id; optional DAG merge.

    Each specialist run ends after writing shards — no lasting subagent session.
    """

    parent_leaf_id: str
    specialists: list[SubagentSpecialist]
    join: bool = True
    activate_join: bool = True
    join_title: Optional[str] = None
    join_kind: str = "summary"
    join_user_draft: Optional[str] = None
    provider: str = "local"
    model_id: Optional[str] = None
    openai_model: Optional[str] = None
    temperature: float = 0.2
    max_tokens: int = 1024
    model_token_limit: int = 128000


class SubagentsJoinRequest(BaseModel):
    """Merge trajectory shards onto a shared multi-parent descendant.

    Authorship irrelevant — only shard existence + visibility/path/compile.
    """

    parent_leaf_id: str
    branch_leaf_ids: list[str]
    title: Optional[str] = None
    activate: bool = True
    join_kind: str = "summary"
    user_draft: Optional[str] = None


def _http(exc: Exception) -> HTTPException:
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, (ValueError, GraphValidationError)):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


def register_harness_routes(app) -> None:
    @app.get("/health")
    def health():
        """Used by ``python -m app.mcp_stdio`` before attaching."""
        return {"ok": True}

    @app.post("/mcp")
    async def mcp_endpoint(request: Request):
        message = await request.json()
        response = handle_rpc(message)
        if response is None:
            return Response(status_code=202)
        accept = request.headers.get("accept", "")
        if "text/event-stream" in accept and "application/json" not in accept:
            payload = json.dumps(response)
            return Response(
                f"event: message\ndata: {payload}\n\n",
                media_type="text/event-stream",
            )
        return JSONResponse(response)

    @app.get("/harness/listen")
    def harness_listen():
        """SSE fan-out for live agent attach. Tip keeps GET /harness/events for the event log."""

        def generate():
            box = subscribe()
            try:
                pending = open_user_turn()
                if pending:
                    yield f"event: user_turn\ndata: {json.dumps(pending)}\n\n"
                while True:
                    try:
                        event = box.get(timeout=15)
                    except queue.Empty:
                        yield ": ping\n\n"
                        continue
                    yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
            finally:
                unsubscribe(box)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/harness/status")
    def harness_status(graph_id: Optional[str] = None):
        try:
            return status(graph_id)
        except KeyError as exc:
            raise _http(exc) from exc

    @app.get("/harness/agents")
    def harness_agents():
        """Which headless agent CLIs are on PATH (Claude Code / Codex / Cursor)."""
        from app.harness.agents import agent_status

        return agent_status()

    @app.post("/graph/{graph_id}/subagents")
    def graph_spawn_subagents(graph_id: str, payload: SubagentsSpawnRequest):
        """Ephemeral specialist trajectories → shards; optional DAG multi-parent join."""
        from rag_server.main import _DEFAULT_LOCAL_MODEL_ID, _get_rag, _get_retrieval
        from app.harness.subagents import spawn_subagents

        if not payload.specialists:
            raise HTTPException(status_code=400, detail="specialists must be non-empty")

        model_id = payload.model_id
        if payload.provider == "local" and (not model_id or not str(model_id).strip()):
            model_id = _DEFAULT_LOCAL_MODEL_ID

        needs_builtin = any(
            (s.agent or "builtin") in ("", "builtin") for s in payload.specialists
        )
        rag = None
        retrieval = None
        if needs_builtin:
            rag = _get_rag(model_id) if payload.provider == "local" else None
            retrieval = _get_retrieval().retrieve

        specialists = []
        for s in payload.specialists:
            item = s.model_dump(exclude_none=True)
            if not item.get("mentions"):
                item.pop("mentions", None)
            specialists.append(item)

        try:
            return spawn_subagents(
                graph_id,
                payload.parent_leaf_id,
                specialists,
                join=payload.join,
                activate_join=payload.activate_join,
                join_title=payload.join_title,
                join_kind=payload.join_kind,  # type: ignore[arg-type]
                join_user_draft=payload.join_user_draft,
                provider=payload.provider,
                model_id=model_id,
                openai_model=payload.openai_model,
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
                model_token_limit=payload.model_token_limit,
                rag=rag,
                retrieval=retrieval,
                session_id=graph_id,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (KeyError, ValueError, GraphValidationError, RuntimeError, TimeoutError) as exc:
            raise _http(exc) from exc

    @app.post("/graph/{graph_id}/subagents/join")
    def graph_join_subagents(graph_id: str, payload: SubagentsJoinRequest):
        """Multi-parent merge of existing shards (no subagent session resume)."""
        from app.harness.subagents import join_subagent_branches

        try:
            return join_subagent_branches(
                graph_id,
                payload.parent_leaf_id,
                payload.branch_leaf_ids,
                title=payload.title,
                activate=payload.activate,
                join_kind=payload.join_kind,  # type: ignore[arg-type]
                user_draft=payload.user_draft,
                session_id=graph_id,
            )
        except (KeyError, ValueError, GraphValidationError, RuntimeError) as exc:
            raise _http(exc) from exc

    @app.get("/harness/context")
    def harness_context(graph_id: Optional[str] = None, record: bool = False):
        try:
            return manifest(graph_id, record=record)
        except KeyError as exc:
            raise _http(exc) from exc

    @app.post("/graph/{graph_id}/activate")
    def graph_activate(graph_id: str, payload: ActivateRequest):
        try:
            return activate(
                graph_id,
                leaf_id=payload.leaf_id,
                open_paper_id=payload.open_paper_id,
                retrieval_scope=payload.retrieval_scope,
                retrieval_mode=payload.retrieval_mode,
                set_open_paper=payload.set_open_paper,
            )
        except (KeyError, ValueError) as exc:
            raise _http(exc) from exc

    @app.post("/graph/{graph_id}/publish")
    def graph_publish(graph_id: str, payload: PublishRequest):
        from rag_server.main import _get_retrieval

        try:
            return publish_turn(
                graph_id,
                payload.current_leaf_id,
                payload.user_draft,
                system_prompt=payload.system_prompt,
                mentions=payload.mentions,
                open_paper_id=payload.open_paper_id,
                retrieval_scope=payload.retrieval_scope,
                retrieval_mode=payload.retrieval_mode,
                retrieval_service=_get_retrieval(),
            )
        except (KeyError, ValueError, GraphValidationError) as exc:
            raise _http(exc) from exc

    @app.post("/graph/{graph_id}/complete")
    def graph_complete(graph_id: str, payload: CompleteTurnRequest):
        try:
            return complete_turn(
                graph_id,
                payload.assistant_content,
                contexts=payload.contexts,
                citations=payload.citations,
                shard_id=payload.shard_id,
            )
        except (KeyError, ValueError, GraphValidationError) as exc:
            raise _http(exc) from exc

    @app.get("/graph/{graph_id}/scratchpad")
    def graph_scratchpad(graph_id: str):
        try:
            return scratchpad_read(graph_id)
        except KeyError as exc:
            raise _http(exc) from exc

    @app.put("/graph/{graph_id}/scratchpad")
    def graph_scratchpad_put(graph_id: str, payload: ScratchpadTextRequest):
        try:
            return scratchpad_replace(payload.text, graph_id)
        except KeyError as exc:
            raise _http(exc) from exc

    @app.patch("/graph/{graph_id}/scratchpad")
    def graph_scratchpad_visible(graph_id: str, payload: ScratchpadVisibleRequest):
        try:
            return set_scratchpad_visible(graph_id, payload.visible)
        except KeyError as exc:
            raise _http(exc) from exc

    @app.put("/graph/{graph_id}/todos")
    def graph_todos(graph_id: str, payload: TodoWriteRequest):
        try:
            return todo_write(payload.items, graph_id)
        except (KeyError, ValueError) as exc:
            raise _http(exc) from exc

    @app.get("/memories")
    def memories_list(q: str = ""):
        if q:
            return {"memories": memory_search(q)}
        from app.constellar.storage import list_memories

        return {"memories": list_memories()}

    @app.post("/memories", status_code=201)
    def memories_create(payload: MemoryTextRequest):
        return memory_save(payload.text)

    @app.patch("/memories/{memory_id}")
    def memories_patch(memory_id: str, payload: MemoryTextRequest):
        try:
            return memory_update(memory_id, payload.text)
        except KeyError as exc:
            raise _http(exc) from exc

    @app.delete("/memories/{memory_id}", status_code=204)
    def memories_delete(memory_id: str):
        try:
            memory_forget(memory_id)
        except KeyError as exc:
            raise _http(exc) from exc

    @app.post("/graph/{graph_id}/pin_memory")
    def graph_pin_memory(graph_id: str, memory_id: str):
        try:
            return pin_memory(graph_id, memory_id)
        except (KeyError, GraphValidationError) as exc:
            raise _http(exc) from exc

    @app.post("/graph/{graph_id}/summary")
    def graph_summary(graph_id: str, payload: SummaryRequest):
        try:
            return write_summary(payload.text, graph_id)
        except (KeyError, GraphValidationError) as exc:
            raise _http(exc) from exc

    @app.post("/harness/client")
    def harness_client(payload: ClientRequest):
        note_client(payload.name, payload.version)
        return {"ok": True}

    @app.get("/harness/scratchpad")
    def harness_scratchpad():
        try:
            return scratchpad_read(None)
        except KeyError as exc:
            raise _http(exc) from exc

    @app.post("/harness/scratchpad/append")
    def harness_scratchpad_append(payload: ScratchpadAppendRequest):
        try:
            return scratchpad_append(payload.text, payload.graph_id)
        except KeyError as exc:
            raise _http(exc) from exc

    @app.post("/harness/tool")
    def harness_tool(payload: ToolRequest):
        from rag_server.main import _get_retrieval

        try:
            gid = resolve_graph_id(payload.graph_id)
        except KeyError as exc:
            raise _http(exc) from exc
        tool_input = dict(payload.input)
        if payload.name == "search_corpus" and not tool_input.get("seed_paper_ids"):
            tool_input["seed_paper_ids"] = default_seed_paper_ids(gid)
        svc = _get_retrieval()

        def retrieval_fn(q: str, k: int, hints=None):
            return svc.retrieve(q, k, hints=hints)

        ctx = ToolContext(
            retrieval=retrieval_fn,
            retrieval_service=svc,
            graph_id=gid,
            mentions=[],
        )
        try:
            return {"result": execute_tool(payload.name, tool_input, ctx)}
        except (KeyError, ValueError) as exc:
            raise _http(exc) from exc

    @app.get("/harness/history")
    def harness_history(q: str, limit: int = 20):
        try:
            return {"hits": search_history(q, limit)}
        except ValueError as exc:
            raise _http(exc) from exc

    @app.get("/notepad/collab")
    def notepad_collab_get(path: str = "scratchpad", graph_id: Optional[str] = None):
        try:
            return notepad_collab(path, graph_id)
        except (KeyError, ValueError) as exc:
            raise _http(exc) from exc

    @app.get("/notepad/{document_id}/meta")
    def notepad_meta(document_id: str):
        from app.harness.collab import collab_snapshot

        try:
            return collab_snapshot(document_id)
        except KeyError as exc:
            raise _http(exc) from exc

    @app.post("/notepad/comment")
    def notepad_comment_post(payload: NotepadCommentRequest):
        try:
            return notepad_comment_add(
                payload.body,
                path=payload.path,
                graph_id=payload.graph_id,
                block_id=payload.block_id,
                start=payload.start,
                end=payload.end,
            )
        except (KeyError, ValueError) as exc:
            raise _http(exc) from exc

    @app.post("/notepad/comment/{comment_id}/resolve")
    def notepad_comment_resolve_post(comment_id: str, payload: NotepadCommentResolveRequest):
        try:
            return notepad_comment_resolve(comment_id, path=payload.path, graph_id=payload.graph_id)
        except (KeyError, ValueError) as exc:
            raise _http(exc) from exc

    @app.post("/notepad/suggest")
    def notepad_suggest_post(payload: NotepadSuggestRequest):
        try:
            return notepad_suggest(
                payload.old_text,
                payload.new_text,
                path=payload.path,
                graph_id=payload.graph_id,
                block_id=payload.block_id,
            )
        except (KeyError, ValueError) as exc:
            raise _http(exc) from exc

    @app.post("/notepad/suggestion/{suggestion_id}/accept")
    def notepad_suggestion_accept_post(suggestion_id: str, payload: NotepadSuggestionActionRequest):
        try:
            return notepad_suggestion_accept(
                suggestion_id, path=payload.path, graph_id=payload.graph_id
            )
        except (KeyError, ValueError) as exc:
            raise _http(exc) from exc

    @app.post("/notepad/suggestion/{suggestion_id}/reject")
    def notepad_suggestion_reject_post(suggestion_id: str, payload: NotepadSuggestionActionRequest):
        try:
            return notepad_suggestion_reject(
                suggestion_id, path=payload.path, graph_id=payload.graph_id
            )
        except (KeyError, ValueError) as exc:
            raise _http(exc) from exc

    @app.get("/notepad/blocks")
    def notepad_blocks_get(path: str = "scratchpad", graph_id: Optional[str] = None):
        try:
            return notepad_blocks(path, graph_id)
        except (KeyError, ValueError) as exc:
            raise _http(exc) from exc

    @app.post("/notepad/block/insert")
    def notepad_block_insert_post(payload: NotepadBlockInsertRequest):
        try:
            return notepad_block_insert(
                payload.block_type,
                text=payload.text,
                path=payload.path,
                graph_id=payload.graph_id,
                index=payload.index,
                after_id=payload.after_id,
                language=payload.language,
                checked=payload.checked,
                callout_type=payload.callout_type,
                drawing=payload.drawing,
            )
        except (KeyError, ValueError) as exc:
            raise _http(exc) from exc

    @app.post("/notepad/block/update")
    def notepad_block_update_post(payload: NotepadBlockUpdateRequest):
        try:
            return notepad_block_update(
                payload.block_id,
                path=payload.path,
                graph_id=payload.graph_id,
                block_type=payload.block_type,
                text=payload.text,
                language=payload.language,
                checked=payload.checked,
                callout_type=payload.callout_type,
                drawing=payload.drawing,
            )
        except (KeyError, ValueError) as exc:
            raise _http(exc) from exc

    @app.post("/notepad/block/delete")
    def notepad_block_delete_post(payload: NotepadBlockDeleteRequest):
        try:
            return notepad_block_delete(
                payload.block_id, path=payload.path, graph_id=payload.graph_id
            )
        except (KeyError, ValueError) as exc:
            raise _http(exc) from exc

    @app.get("/graph/{graph_id}/scratchpad/document_id")
    def graph_scratchpad_document_id(graph_id: str):
        try:
            return {"graph_id": graph_id, "document_id": resolve_document_id("scratchpad", graph_id)}
        except KeyError as exc:
            raise _http(exc) from exc
