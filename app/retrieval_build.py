"""Build RetrievalHints from send/chat request fields."""

from __future__ import annotations

from typing import Any, List, Optional

from app.metadata_db import get_connection, get_annotation
from app.retrieval_hints import (
    RetrievalHints,
    RetrievalMode,
    RetrievalScope,
    parse_retrieval_mode,
    parse_retrieval_scope,
)


def build_retrieval_hints(
    *,
    mentions: Optional[List[dict[str, Any]]] = None,
    retrieval_scope: Optional[str] = None,
    retrieval_mode: Optional[str] = None,
    graph_id: Optional[str] = None,
    open_paper_id: Optional[int] = None,
    k: int = 4,
    db_dir: str = "db",
) -> RetrievalHints:
    scope = parse_retrieval_scope(retrieval_scope)
    mode = parse_retrieval_mode(retrieval_mode)
    seed_paper_ids: List[int] = []
    seed_filenames: List[str] = []

    if open_paper_id is not None:
        seed_paper_ids.append(open_paper_id)

    annotation_ids: List[int] = []
    for m in mentions or []:
        if m.get("kind") == "paper" and m.get("paper_id") is not None:
            seed_paper_ids.append(int(m["paper_id"]))
        if m.get("kind") == "section" and m.get("paper_id") is not None:
            seed_paper_ids.append(int(m["paper_id"]))
        if m.get("kind") == "annotation" and m.get("annotation_id") is not None:
            annotation_ids.append(int(m["annotation_id"]))

    conn = get_connection(db_dir)
    for aid in annotation_ids:
        ann = get_annotation(conn, aid)
        seed_paper_ids.append(int(ann["paper_id"]))
    cur = conn.cursor()
    for pid in seed_paper_ids:
        cur.execute("SELECT filename FROM papers WHERE id = ?", (pid,))
        row = cur.fetchone()
        if row:
            seed_filenames.append(row[0])
    conn.close()

    return RetrievalHints(
        seed_paper_ids=list(dict.fromkeys(seed_paper_ids)),
        seed_filenames=seed_filenames,
        scope=scope,
        mode=mode,
        k=k,
        graph_id=graph_id,
        open_paper_id=open_paper_id,
    )
