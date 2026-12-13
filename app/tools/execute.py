"""Execute Claude tool calls against app services."""

from __future__ import annotations

import json
from typing import Any

from app.metadata_db import (
    get_connection,
    get_paper_filenames_by_ids,
    list_annotations,
    list_paper_references,
    list_paper_sections,
    list_papers_citing,
)
from app.retrieval_build import build_retrieval_hints
from app.tools.context import ToolContext

SEARCH_K_DEFAULT = 6
SEARCH_K_MAX = 12


def execute_tool(name: str, tool_input: dict[str, Any], ctx: ToolContext) -> str:
    if name == "search_corpus":
        return _search_corpus(tool_input, ctx)
    if name == "get_paper_outline":
        return _get_paper_outline(tool_input, ctx)
    if name == "get_section_chunks":
        return _get_section_chunks(tool_input, ctx)
    if name == "get_paper_references":
        return _get_paper_references(tool_input, ctx)
    if name == "get_papers_citing":
        return _get_papers_citing(tool_input, ctx)
    if name == "get_kg_neighbors":
        return _get_kg_neighbors(tool_input, ctx)
    if name == "list_paper_annotations":
        return _list_paper_annotations(tool_input, ctx)
    raise ValueError(f"Unknown tool: {name!r}")


def chunk_to_citation_meta(chunk: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper_id": chunk["paper_id"],
        "title": chunk["title"],
        "source": chunk["source"],
        "section": chunk.get("section"),
        "page": chunk["page"],
        "retrieval_tier": chunk["retrieval_tier"],
        "retrieval_reason": chunk["retrieval_reason"],
        "retrieval_scope": chunk["retrieval_scope"],
        "retrieval_mode": chunk["retrieval_mode"],
        "similarity_score": chunk["similarity_score"],
        "topic_gate": chunk["topic_gate"],
    }


def _chunk_payload(text: str, meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "text": text,
        "paper_id": meta["paper_id"],
        "title": meta["title"],
        "source": meta["source"],
        "section": meta.get("section_path") or meta.get("section"),
        "page": meta["page"],
        "retrieval_tier": meta.get("retrieval_tier"),
        "retrieval_reason": meta.get("retrieval_reason", "tool_search"),
        "retrieval_scope": meta.get("retrieval_scope"),
        "retrieval_mode": meta.get("retrieval_mode"),
        "similarity_score": meta.get("similarity_score"),
        "topic_gate": meta.get("topic_gate", "passed"),
    }


def _search_corpus(tool_input: dict[str, Any], ctx: ToolContext) -> str:
    query = tool_input["query"]
    scope = tool_input["scope"]
    mode = tool_input["mode"]
    k = min(max(1, tool_input["k"]), SEARCH_K_MAX)
    extra_seeds = tool_input["seed_paper_ids"]

    hints = build_retrieval_hints(
        mentions=ctx.mentions,
        retrieval_scope=scope,
        retrieval_mode=mode,
        graph_id=ctx.graph_id,
        open_paper_id=ctx.open_paper_id,
        k=k,
        db_dir=ctx.db_dir,
    )
    merged_seeds = list(dict.fromkeys(hints.seed_paper_ids + extra_seeds))
    hints.seed_paper_ids = merged_seeds

    retrieved = ctx.retrieval(query, k, hints=hints)
    chunks = [_chunk_payload(text, meta) for text, meta in retrieved]
    for chunk in chunks:
        chunk["retrieval_reason"] = "tool_search"
    return json.dumps({"chunks": chunks, "skipped_neighbors": hints.skipped_neighbors})


def _get_paper_outline(tool_input: dict[str, Any], ctx: ToolContext) -> str:
    paper_id = tool_input["paper_id"]
    conn = get_connection(ctx.db_dir)
    sections = list_paper_sections(conn, paper_id)
    conn.close()
    return json.dumps({"paper_id": paper_id, "sections": sections})


def _get_section_chunks(tool_input: dict[str, Any], ctx: ToolContext) -> str:
    paper_id = tool_input["paper_id"]
    section_path = tool_input["section_path"]
    chunks_raw = ctx.retrieval_service.get_section_chunks(paper_id, section_path)
    chunks = []
    for text, meta in chunks_raw:
        payload = _chunk_payload(text, meta)
        payload["retrieval_reason"] = "tool_search"
        chunks.append(payload)
    return json.dumps({"paper_id": paper_id, "section_path": section_path, "chunks": chunks})


def _get_paper_references(tool_input: dict[str, Any], ctx: ToolContext) -> str:
    paper_id = tool_input["paper_id"]
    conn = get_connection(ctx.db_dir)
    references = list_paper_references(conn, paper_id)
    conn.close()
    return json.dumps({"paper_id": paper_id, "references": references})


def _get_papers_citing(tool_input: dict[str, Any], ctx: ToolContext) -> str:
    paper_id = tool_input["paper_id"]
    conn = get_connection(ctx.db_dir)
    citing = list_papers_citing(conn, paper_id)
    conn.close()
    return json.dumps({"paper_id": paper_id, "citing_papers": citing})


def _get_kg_neighbors(tool_input: dict[str, Any], ctx: ToolContext) -> str:
    from app.knowledge_graph.store import KnowledgeGraphStore

    paper_ids = tool_input["paper_ids"]
    hops = tool_input["hops"]
    store = KnowledgeGraphStore(ctx.db_dir)
    neighbors = store.neighbor_paper_ids(
        paper_ids,
        graph_id=ctx.graph_id,
        max_hops=hops,
    )
    conn = get_connection(ctx.db_dir)
    filenames = get_paper_filenames_by_ids(conn, neighbors)
    conn.close()
    return json.dumps(
        {
            "seed_paper_ids": paper_ids,
            "neighbor_paper_ids": neighbors,
            "filenames": filenames,
        }
    )


def _list_paper_annotations(tool_input: dict[str, Any], ctx: ToolContext) -> str:
    paper_id = tool_input["paper_id"]
    conn = get_connection(ctx.db_dir)
    anns = list_annotations(conn, paper_id)
    conn.close()
    payload = [
        {
            "id": a["id"],
            "page": a["page"],
            "selected_text": a["selected_text"],
            "color": a["color"],
            "note": a["note"],
        }
        for a in anns
    ]
    return json.dumps({"paper_id": paper_id, "annotations": payload})
