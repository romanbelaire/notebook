"""Persist conversation graphs and snapshots. SQLite in db/constellar.db."""

from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid

from app.constellar.models import ActiveState, ConversationGraph, Shard, Snapshot


DB_DIR = "db"
DB_PATH = os.path.join(DB_DIR, "constellar.db")


_tables_ensured = False


def _conn() -> sqlite3.Connection:
    global _tables_ensured
    os.makedirs(DB_DIR, exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    if not _tables_ensured:
        _ensure_tables(c)
        _tables_ensured = True
    return c


def _ensure_tables(c: sqlite3.Connection) -> None:
    c.executescript("""
        CREATE TABLE IF NOT EXISTS graphs (
            id TEXT PRIMARY KEY,
            root_id TEXT NOT NULL,
            current_leaf_id TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS shards (
            id TEXT NOT NULL,
            graph_id TEXT NOT NULL,
            parent_ids TEXT NOT NULL,
            created_at REAL NOT NULL,
            visible INTEGER NOT NULL,
            metadata TEXT,
            user_content TEXT,
            assistant_content TEXT,
            contexts TEXT,
            citations TEXT,
            notes TEXT,
            content TEXT,
            role TEXT,
            PRIMARY KEY (id, graph_id),
            FOREIGN KEY (graph_id) REFERENCES graphs(id)
        );
        CREATE TABLE IF NOT EXISTS snapshots (
            id TEXT PRIMARY KEY,
            graph_id TEXT NOT NULL,
            timestamp REAL NOT NULL,
            compiled_shard_ids TEXT NOT NULL,
            serialized_prompt TEXT NOT NULL,
            model TEXT NOT NULL,
            temperature REAL NOT NULL,
            response TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS session (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            active_graph_id TEXT,
            client_name TEXT,
            client_version TEXT
        );
        CREATE TABLE IF NOT EXISTS context_reads (
            id TEXT PRIMARY KEY,
            graph_id TEXT NOT NULL,
            timestamp REAL NOT NULL,
            client_name TEXT NOT NULL,
            part_ids TEXT NOT NULL,
            token_counts TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS todos (
            graph_id TEXT NOT NULL,
            position INTEGER NOT NULL,
            text TEXT NOT NULL,
            status TEXT NOT NULL,
            PRIMARY KEY (graph_id, position)
        );
        CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
    """)
    columns = {row["name"] for row in c.execute("PRAGMA table_info(shards)").fetchall()}
    if "notes" not in columns:
        c.execute("ALTER TABLE shards ADD COLUMN notes TEXT")
    if "user_visible" not in columns:
        c.execute("ALTER TABLE shards ADD COLUMN user_visible INTEGER NOT NULL DEFAULT 1")
    if "assistant_visible" not in columns:
        c.execute("ALTER TABLE shards ADD COLUMN assistant_visible INTEGER NOT NULL DEFAULT 1")
    graph_columns = {row["name"] for row in c.execute("PRAGMA table_info(graphs)").fetchall()}
    if "revision" not in graph_columns:
        c.execute("ALTER TABLE graphs ADD COLUMN revision INTEGER NOT NULL DEFAULT 0")
    if "scratchpad_document_id" not in graph_columns:
        c.execute("ALTER TABLE graphs ADD COLUMN scratchpad_document_id TEXT")
    if "scratchpad_visible" not in graph_columns:
        c.execute("ALTER TABLE graphs ADD COLUMN scratchpad_visible INTEGER NOT NULL DEFAULT 1")
    if "open_paper_id" not in graph_columns:
        c.execute("ALTER TABLE graphs ADD COLUMN open_paper_id INTEGER")
    if "retrieval_scope" not in graph_columns:
        c.execute("ALTER TABLE graphs ADD COLUMN retrieval_scope TEXT")
    if "retrieval_mode" not in graph_columns:
        c.execute("ALTER TABLE graphs ADD COLUMN retrieval_mode TEXT")
    c.execute("INSERT OR IGNORE INTO session (id, active_graph_id, client_name, client_version) VALUES (1, NULL, NULL, NULL)")
    c.commit()


def _shard_from_row(row: sqlite3.Row) -> Shard:
    return Shard(
        id=row["id"],
        parent_ids=json.loads(row["parent_ids"]),
        created_at=row["created_at"],
        visible=bool(row["visible"]),
        user_visible=bool(row["user_visible"]),
        assistant_visible=bool(row["assistant_visible"]),
        metadata=json.loads(row["metadata"]) if row["metadata"] else None,
        user_content=row["user_content"],
        assistant_content=row["assistant_content"],
        contexts=json.loads(row["contexts"]) if row["contexts"] else [],
        citations=json.loads(row["citations"]) if row["citations"] else [],
        notes=json.loads(row["notes"]) if row["notes"] else [],
        content=row["content"],
        role=row["role"],
    )


def create_graph() -> tuple[str, str]:
    """Create a new graph with an empty root turn shard. Returns (graph_id, root_id)."""
    graph_id = uuid.uuid4().hex
    root_id = uuid.uuid4().hex
    now = time.time()
    root = Shard(
        id=root_id,
        parent_ids=[],
        created_at=now,
        visible=True,
        user_content="",
        assistant_content="",
    )
    graph = ConversationGraph(shards={root_id: root}, root_id=root_id)
    state = ActiveState(current_leaf_id=root_id)
    save_graph(graph_id, graph, state)
    return graph_id, root_id


def load_graph(graph_id: str) -> tuple[ConversationGraph, ActiveState]:
    """Load graph and active state. Raises KeyError if graph_id not found."""
    conn = _conn()
    try:
        row = conn.execute("SELECT root_id, current_leaf_id FROM graphs WHERE id = ?", (graph_id,)).fetchone()
        if row is None:
            raise KeyError(f"Graph {graph_id} not found")
        root_id = row["root_id"]
        current_leaf_id = row["current_leaf_id"]
        shards = {}
        for r in conn.execute("SELECT * FROM shards WHERE graph_id = ?", (graph_id,)):
            s = _shard_from_row(r)
            shards[s.id] = s
        graph = ConversationGraph(shards=shards, root_id=root_id)
        state = ActiveState(current_leaf_id=current_leaf_id)
        return graph, state
    finally:
        conn.close()


def _shard_row(graph_id: str, s: Shard) -> tuple:
    return (
        s.id,
        graph_id,
        json.dumps(s.parent_ids),
        s.created_at,
        1 if s.visible else 0,
        1 if s.user_visible else 0,
        1 if s.assistant_visible else 0,
        json.dumps(s.metadata) if s.metadata else None,
        s.user_content,
        s.assistant_content,
        json.dumps(s.contexts),
        json.dumps(s.citations),
        json.dumps(s.notes),
        s.content,
        s.role,
    )


_SHARD_UPSERT_SQL = """
    INSERT INTO shards (id, graph_id, parent_ids, created_at, visible, user_visible, assistant_visible, metadata, user_content, assistant_content, contexts, citations, notes, content, role)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(id, graph_id) DO UPDATE SET
        parent_ids=excluded.parent_ids,
        created_at=excluded.created_at,
        visible=excluded.visible,
        user_visible=excluded.user_visible,
        assistant_visible=excluded.assistant_visible,
        metadata=excluded.metadata,
        user_content=excluded.user_content,
        assistant_content=excluded.assistant_content,
        contexts=excluded.contexts,
        citations=excluded.citations,
        notes=excluded.notes,
        content=excluded.content,
        role=excluded.role
"""

_GRAPH_UPSERT_SQL = """
    INSERT INTO graphs (id, root_id, current_leaf_id, created_at, updated_at)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET root_id=excluded.root_id, current_leaf_id=excluded.current_leaf_id, updated_at=excluded.updated_at
"""


def _bump_revision(conn: sqlite3.Connection, graph_id: str) -> int:
    conn.execute(
        "UPDATE graphs SET revision = revision + 1, updated_at = ? WHERE id = ?",
        (time.time(), graph_id),
    )
    row = conn.execute("SELECT revision FROM graphs WHERE id = ?", (graph_id,)).fetchone()
    return int(row["revision"])


def save_graph(graph_id: str, graph: ConversationGraph, state: ActiveState) -> None:
    """Upsert graph and update current_leaf_id. Rewrites all shards for this graph (use append_shard for the send hot path)."""
    conn = _conn()
    try:
        now = time.time()
        conn.execute(_GRAPH_UPSERT_SQL, (graph_id, graph.root_id, state.current_leaf_id, now, now))
        conn.execute("DELETE FROM shards WHERE graph_id = ?", (graph_id,))
        conn.executemany(_SHARD_UPSERT_SQL, [_shard_row(graph_id, s) for s in graph.shards.values()])
        _bump_revision(conn, graph_id)
        conn.commit()
    finally:
        conn.close()


def append_shard(graph_id: str, root_id: str, shard: Shard, current_leaf_id: str) -> None:
    """Upsert a single shard and advance current_leaf_id without rewriting the rest of the graph."""
    conn = _conn()
    try:
        now = time.time()
        conn.execute(_GRAPH_UPSERT_SQL, (graph_id, root_id, current_leaf_id, now, now))
        conn.execute(_SHARD_UPSERT_SQL, _shard_row(graph_id, shard))
        _bump_revision(conn, graph_id)
        conn.commit()
    finally:
        conn.close()


def list_graphs() -> list[str]:
    """Return graph ids, newest first."""
    conn = _conn()
    try:
        rows = conn.execute("SELECT id FROM graphs ORDER BY updated_at DESC").fetchall()
        return [r["id"] for r in rows]
    finally:
        conn.close()


def append_snapshot(
    graph_id: str,
    compiled_shard_ids: list[str],
    serialized_prompt: str,
    model: str,
    temperature: float,
    response: str,
) -> None:
    snapshot_id = uuid.uuid4().hex
    conn = _conn()
    try:
        conn.execute(
            """INSERT INTO snapshots (id, graph_id, timestamp, compiled_shard_ids, serialized_prompt, model, temperature, response)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (snapshot_id, graph_id, time.time(), json.dumps(compiled_shard_ids), serialized_prompt, model, temperature, response),
        )
        conn.commit()
    finally:
        conn.close()


def graph_revision(graph_id: str) -> int:
    conn = _conn()
    try:
        row = conn.execute("SELECT revision FROM graphs WHERE id = ?", (graph_id,)).fetchone()
        if row is None:
            raise KeyError(f"Graph {graph_id} not found")
        return int(row["revision"])
    finally:
        conn.close()


def touch_graph(graph_id: str) -> int:
    conn = _conn()
    try:
        row = conn.execute("SELECT id FROM graphs WHERE id = ?", (graph_id,)).fetchone()
        if row is None:
            raise KeyError(f"Graph {graph_id} not found")
        revision = _bump_revision(conn, graph_id)
        conn.commit()
        return revision
    finally:
        conn.close()


def load_graph_fields(graph_id: str) -> dict:
    """Scratchpad, retrieval policy, open paper, and revision for one graph."""
    conn = _conn()
    try:
        row = conn.execute(
            """SELECT revision, scratchpad_document_id, scratchpad_visible, open_paper_id,
                      retrieval_scope, retrieval_mode, current_leaf_id
               FROM graphs WHERE id = ?""",
            (graph_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Graph {graph_id} not found")
        return {
            "revision": int(row["revision"]),
            "scratchpad_document_id": row["scratchpad_document_id"],
            "scratchpad_visible": bool(row["scratchpad_visible"]),
            "open_paper_id": row["open_paper_id"],
            "retrieval_scope": row["retrieval_scope"],
            "retrieval_mode": row["retrieval_mode"],
            "current_leaf_id": row["current_leaf_id"],
        }
    finally:
        conn.close()


def update_graph_fields(graph_id: str, **fields: object) -> None:
    """Update known graph columns and bump revision."""
    allowed = {
        "scratchpad_document_id",
        "scratchpad_visible",
        "open_paper_id",
        "retrieval_scope",
        "retrieval_mode",
        "current_leaf_id",
    }
    unknown = set(fields) - allowed
    if unknown:
        raise ValueError(f"Unknown graph fields: {sorted(unknown)}")
    if not fields:
        return
    assignments = []
    values: list[object] = []
    for key, value in fields.items():
        if key == "scratchpad_visible":
            value = 1 if value else 0
        assignments.append(f"{key} = ?")
        values.append(value)
    values.append(graph_id)
    conn = _conn()
    try:
        cur = conn.execute(
            f"UPDATE graphs SET {', '.join(assignments)} WHERE id = ?",
            values,
        )
        if cur.rowcount == 0:
            raise KeyError(f"Graph {graph_id} not found")
        _bump_revision(conn, graph_id)
        conn.commit()
    finally:
        conn.close()


def set_active_session(graph_id: str) -> None:
    conn = _conn()
    try:
        conn.execute("UPDATE session SET active_graph_id = ? WHERE id = 1", (graph_id,))
        conn.commit()
    finally:
        conn.close()


def active_graph_id() -> str | None:
    conn = _conn()
    try:
        row = conn.execute("SELECT active_graph_id FROM session WHERE id = 1").fetchone()
        return row["active_graph_id"]
    finally:
        conn.close()


def set_attached_client(name: str, version: str) -> None:
    conn = _conn()
    try:
        conn.execute(
            "UPDATE session SET client_name = ?, client_version = ? WHERE id = 1",
            (name, version),
        )
        conn.commit()
    finally:
        conn.close()


def attached_client() -> dict:
    conn = _conn()
    try:
        row = conn.execute(
            "SELECT active_graph_id, client_name, client_version FROM session WHERE id = 1"
        ).fetchone()
        return {
            "active_graph_id": row["active_graph_id"],
            "client_name": row["client_name"],
            "client_version": row["client_version"],
        }
    finally:
        conn.close()


def record_context_read(graph_id: str, client_name: str, part_ids: list[str], token_counts: dict) -> dict:
    read_id = uuid.uuid4().hex
    now = time.time()
    conn = _conn()
    try:
        conn.execute(
            """INSERT INTO context_reads (id, graph_id, timestamp, client_name, part_ids, token_counts)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (read_id, graph_id, now, client_name, json.dumps(part_ids), json.dumps(token_counts)),
        )
        conn.commit()
    finally:
        conn.close()
    return {
        "id": read_id,
        "graph_id": graph_id,
        "timestamp": now,
        "client_name": client_name,
        "part_ids": part_ids,
        "token_counts": token_counts,
    }


def last_context_read() -> dict | None:
    conn = _conn()
    try:
        row = conn.execute(
            "SELECT id, graph_id, timestamp, client_name, part_ids, token_counts FROM context_reads ORDER BY timestamp DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "graph_id": row["graph_id"],
            "timestamp": row["timestamp"],
            "client_name": row["client_name"],
            "part_ids": json.loads(row["part_ids"]),
            "token_counts": json.loads(row["token_counts"]),
        }
    finally:
        conn.close()


def list_todos(graph_id: str) -> list[dict]:
    conn = _conn()
    try:
        rows = conn.execute(
            "SELECT text, status FROM todos WHERE graph_id = ? ORDER BY position ASC",
            (graph_id,),
        ).fetchall()
        return [{"text": r["text"], "status": r["status"]} for r in rows]
    finally:
        conn.close()


def replace_todos(graph_id: str, items: list[dict]) -> None:
    conn = _conn()
    try:
        conn.execute("DELETE FROM todos WHERE graph_id = ?", (graph_id,))
        conn.executemany(
            "INSERT INTO todos (graph_id, position, text, status) VALUES (?, ?, ?, ?)",
            [(graph_id, i, item["text"], item["status"]) for i, item in enumerate(items)],
        )
        _bump_revision(conn, graph_id)
        conn.commit()
    finally:
        conn.close()


def list_memories() -> list[dict]:
    conn = _conn()
    try:
        rows = conn.execute(
            "SELECT id, text, created_at, updated_at FROM memories ORDER BY updated_at DESC"
        ).fetchall()
        return [
            {
                "id": r["id"],
                "text": r["text"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]
    finally:
        conn.close()


def insert_memory(text: str) -> dict:
    memory_id = uuid.uuid4().hex
    now = time.time()
    conn = _conn()
    try:
        conn.execute(
            "INSERT INTO memories (id, text, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (memory_id, text, now, now),
        )
        conn.commit()
    finally:
        conn.close()
    return {"id": memory_id, "text": text, "created_at": now, "updated_at": now}


def update_memory(memory_id: str, text: str) -> dict:
    now = time.time()
    conn = _conn()
    try:
        cur = conn.execute(
            "UPDATE memories SET text = ?, updated_at = ? WHERE id = ?",
            (text, now, memory_id),
        )
        if cur.rowcount == 0:
            raise KeyError(f"Memory {memory_id} not found")
        row = conn.execute(
            "SELECT id, text, created_at, updated_at FROM memories WHERE id = ?",
            (memory_id,),
        ).fetchone()
        conn.commit()
        return {
            "id": row["id"],
            "text": row["text"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
    finally:
        conn.close()


def delete_memory(memory_id: str) -> None:
    conn = _conn()
    try:
        cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        if cur.rowcount == 0:
            raise KeyError(f"Memory {memory_id} not found")
        conn.commit()
    finally:
        conn.close()


def get_memory(memory_id: str) -> dict:
    conn = _conn()
    try:
        row = conn.execute(
            "SELECT id, text, created_at, updated_at FROM memories WHERE id = ?",
            (memory_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Memory {memory_id} not found")
        return {
            "id": row["id"],
            "text": row["text"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
    finally:
        conn.close()


def search_turn_text(query: str, limit: int = 20) -> list[dict]:
    conn = _conn()
    try:
        rows = conn.execute(
            """SELECT graph_id, id, user_content, assistant_content, content, role
               FROM shards
               WHERE user_content LIKE ? OR assistant_content LIKE ? OR content LIKE ?
               ORDER BY created_at DESC
               LIMIT ?""",
            (f"%{query}%", f"%{query}%", f"%{query}%", limit),
        ).fetchall()
        hits = []
        for r in rows:
            excerpt = r["user_content"] or r["assistant_content"] or r["content"] or ""
            hits.append(
                {
                    "graph_id": r["graph_id"],
                    "shard_id": r["id"],
                    "role": r["role"],
                    "excerpt": excerpt[:500],
                }
            )
        return hits
    finally:
        conn.close()
