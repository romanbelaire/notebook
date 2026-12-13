import json
import os
import sqlite3
from datetime import datetime
from typing import List, Optional
import numpy as np

DB_FILENAME = "metadata.db"


def get_connection(db_dir: str = "db") -> sqlite3.Connection:
    """Return a SQLite connection creating the DB & tables if required."""
    os.makedirs(db_dir, exist_ok=True)
    db_path = os.path.join(db_dir, DB_FILENAME)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    _ensure_tables(conn)
    return conn


def _ensure_tables(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS papers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT UNIQUE,
            title TEXT,
            authors TEXT,
            year TEXT,
            added_at TEXT
        );
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            paper_id INTEGER,
            chunk_index INTEGER,
            text TEXT,
            FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
        );
        """
    )
    conn.commit()

    # ------------------------------------------------------------------
    # Lightweight migration: add missing columns if DB pre-exists.
    # ------------------------------------------------------------------
    existing_cols = {row[1] for row in cur.execute("PRAGMA table_info(papers);")}
    for col_name in ["authors", "year", "sha256"]:
        if col_name not in existing_cols:
            cur.execute(f"ALTER TABLE papers ADD COLUMN {col_name} TEXT;")

    # ------------------------------------------------------------------
    # New tables for collections and tagging (lightweight migration).
    # ------------------------------------------------------------------

    # Create simple lookup tables if they do not yet exist.
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS collections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE,
            created_at TEXT
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS collection_papers (
            collection_id INTEGER,
            paper_id INTEGER,
            PRIMARY KEY (collection_id, paper_id),
            FOREIGN KEY (collection_id) REFERENCES collections(id) ON DELETE CASCADE,
            FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS tags (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_tags (
            paper_id INTEGER,
            tag_id INTEGER,
            PRIMARY KEY (paper_id, tag_id),
            FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE,
            FOREIGN KEY (tag_id) REFERENCES tags(id) ON DELETE CASCADE
        );
        """
    )

    # Table for per-paper semantic vectors (stored as raw bytes)
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_embeddings (
            paper_id INTEGER PRIMARY KEY,
            vector BLOB,
            dim INTEGER,
            FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS citations (
            from_paper_id INTEGER NOT NULL,
            raw_ref TEXT NOT NULL,
            to_paper_id INTEGER,
            PRIMARY KEY (from_paper_id, raw_ref),
            FOREIGN KEY (from_paper_id) REFERENCES papers(id) ON DELETE CASCADE,
            FOREIGN KEY (to_paper_id) REFERENCES papers(id) ON DELETE SET NULL
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_sections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            paper_id INTEGER NOT NULL,
            section_path TEXT NOT NULL,
            section_level INTEGER NOT NULL,
            page_start INTEGER NOT NULL,
            parent_path TEXT,
            ordinal INTEGER NOT NULL,
            FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE,
            UNIQUE (paper_id, section_path)
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS annotations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            paper_id INTEGER NOT NULL,
            page INTEGER NOT NULL,
            char_start INTEGER NOT NULL,
            char_end INTEGER NOT NULL,
            quads_json TEXT NOT NULL,
            selected_text TEXT NOT NULL,
            color TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT '',
            created_at TEXT,
            FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS vector_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT NOT NULL,
            paper_id INTEGER,
            chunk_id INTEGER,
            annotation_id INTEGER,
            text TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            vector BLOB NOT NULL,
            FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE,
            FOREIGN KEY (annotation_id) REFERENCES annotations(id) ON DELETE CASCADE
        );
        """
    )

    # Ensure migrations persist
    conn.commit()


def upsert_paper(
    conn: sqlite3.Connection,
    filename: str,
    *,
    title: Optional[str] = None,
    authors: Optional[str] = None,
    year: Optional[str] = None,
    sha256: Optional[str] = None,
) -> int:
    """Insert the paper if new, returning its id."""
    cur = conn.cursor()
    cur.execute("SELECT id FROM papers WHERE filename = ?", (filename,))
    row = cur.fetchone()
    if row:
        paper_id = row["id"]
    else:
        cur.execute(
            "INSERT INTO papers (filename, title, authors, year, sha256, added_at) VALUES (?,?,?,?,?,?)",
            (
                filename,
                title or filename,
                authors,
                year,
                sha256,
                datetime.utcnow().isoformat(),
            ),
        )
        paper_id = cur.lastrowid
        conn.commit()

    # If new metadata arrives later, update row.
    cur.execute("SELECT title, authors, year, sha256 FROM papers WHERE id = ?", (paper_id,))
    current = cur.fetchone()
    updated_vals = {
        "title": title or current["title"],
        "authors": authors or current["authors"],
        "year": year or current["year"],
        "sha256": sha256 or current["sha256"],
    }
    cur.execute(
        "UPDATE papers SET title = :title, authors = :authors, year = :year, sha256 = :sha256 WHERE id = :pid",
        {**updated_vals, "pid": paper_id},
    )
    conn.commit()
    return paper_id


def replace_chunks(conn: sqlite3.Connection, paper_id: int, chunks: List[str]) -> None:
    """Delete previous chunks for paper and insert fresh ones."""
    cur = conn.cursor()
    cur.execute("DELETE FROM chunks WHERE paper_id = ?", (paper_id,))
    cur.executemany(
        "INSERT INTO chunks (paper_id, chunk_index, text) VALUES (?,?,?)",
        [(paper_id, i, chunk) for i, chunk in enumerate(chunks)],
    )
    conn.commit()


def get_chunk_texts_for_paper(conn: sqlite3.Connection, paper_id: int) -> List[str]:
    """Return stored chunk texts for a paper in order."""
    cur = conn.cursor()
    cur.execute(
        "SELECT text FROM chunks WHERE paper_id = ? ORDER BY chunk_index ASC",
        (paper_id,),
    )
    return [row[0] for row in cur.fetchall()]


def check_paper_by_sha256(conn: sqlite3.Connection, sha256: str) -> Optional[dict]:
    """Check if a paper with the given SHA256 hash already exists."""
    cur = conn.cursor()
    cur.execute("SELECT * FROM papers WHERE sha256 = ?", (sha256,))
    row = cur.fetchone()
    return dict(row) if row else None


# ---------------------------------------------------------------------------
# Convenience helpers for papers, collections & tagging
# ---------------------------------------------------------------------------


def list_papers(conn: sqlite3.Connection):
    cur = conn.cursor()
    cur.execute("SELECT * FROM papers ORDER BY added_at DESC;")
    rows = cur.fetchall()
    return [dict(row) for row in rows]


def create_collection(conn: sqlite3.Connection, name: str) -> int:
    cur = conn.cursor()
    cur.execute("INSERT OR IGNORE INTO collections (name, created_at) VALUES (?,?)", (name, datetime.utcnow().isoformat()))
    conn.commit()
    cur.execute("SELECT id FROM collections WHERE name = ?", (name,))
    row = cur.fetchone()
    if row is None:
        raise ValueError("Failed to create or retrieve collection.")
    return row["id"]


def list_collections(conn: sqlite3.Connection):
    cur = conn.cursor()
    cur.execute("SELECT * FROM collections ORDER BY created_at DESC;")
    return [dict(r) for r in cur.fetchall()]


def add_papers_to_collection(conn: sqlite3.Connection, collection_id: int, paper_ids: list[int]):
    cur = conn.cursor()
    cur.executemany(
        "INSERT OR IGNORE INTO collection_papers (collection_id, paper_id) VALUES (?,?)",
        [(collection_id, pid) for pid in paper_ids],
    )
    conn.commit()


def list_papers_for_collection(conn: sqlite3.Connection, collection_id: int):
    """Return paper rows belonging to *collection_id*."""
    cur = conn.cursor()
    cur.execute(
        """
        SELECT p.* FROM collection_papers cp
        JOIN papers p ON p.id = cp.paper_id
        WHERE cp.collection_id = ? ORDER BY p.added_at DESC;
        """,
        (collection_id,),
    )
    return [dict(r) for r in cur.fetchall()]


def get_filenames_for_collection(conn: sqlite3.Connection, collection_id: int):
    cur = conn.cursor()
    cur.execute(
        """SELECT p.filename FROM collection_papers cp JOIN papers p ON p.id = cp.paper_id WHERE cp.collection_id = ?;""",
        (collection_id,),
    )
    return {row[0] for row in cur.fetchall()}  # set of filenames


def rename_collection(conn: sqlite3.Connection, collection_id: int, new_name: str) -> None:
    """Rename a collection by ID."""
    cur = conn.cursor()
    cur.execute("UPDATE collections SET name = ? WHERE id = ?", (new_name, collection_id))
    if cur.rowcount == 0:
        raise ValueError(f"Collection with ID {collection_id} not found")
    conn.commit()


def delete_collection(conn: sqlite3.Connection, collection_id: int) -> None:
    """Delete a collection by ID. Papers are removed from collection but not deleted."""
    cur = conn.cursor()
    cur.execute("DELETE FROM collections WHERE id = ?", (collection_id,))
    if cur.rowcount == 0:
        raise ValueError(f"Collection with ID {collection_id} not found")
    conn.commit()


def remove_papers_from_collection(conn: sqlite3.Connection, collection_id: int, paper_ids: list[int]) -> None:
    """Remove specific papers from a collection."""
    cur = conn.cursor()
    cur.executemany(
        "DELETE FROM collection_papers WHERE collection_id = ? AND paper_id = ?",
        [(collection_id, pid) for pid in paper_ids],
    )
    conn.commit()


def load_all_paper_embeddings(conn: sqlite3.Connection) -> List[tuple]:
    """Return list of (paper_id, vector ndarray float32)."""
    cur = conn.cursor()
    cur.execute("SELECT paper_id, vector, dim FROM paper_embeddings;")
    rows = []
    for paper_id, blob, dim in cur.fetchall():
        vec = np.frombuffer(blob, dtype=np.float32)
        if vec.shape[0] != dim:
            vec = vec[:dim]
        rows.append((paper_id, vec))
    return rows


def get_paper_filenames_by_ids(conn: sqlite3.Connection, paper_ids: List[int]) -> List[str]:
    if not paper_ids:
        return []
    placeholders = ",".join("?" * len(paper_ids))
    cur = conn.cursor()
    cur.execute(
        f"SELECT filename FROM papers WHERE id IN ({placeholders});",
        paper_ids,
    )
    return [row[0] for row in cur.fetchall()]


def get_paper_titles_by_ids(conn: sqlite3.Connection, paper_ids: List[int]) -> dict:
    if not paper_ids:
        return {}
    placeholders = ",".join("?" * len(paper_ids))
    cur = conn.cursor()
    cur.execute(
        f"SELECT id, title FROM papers WHERE id IN ({placeholders});",
        paper_ids,
    )
    return {row[0]: row[1] or "" for row in cur.fetchall()}


def upsert_citation(
    conn: sqlite3.Connection,
    from_paper_id: int,
    raw_ref: str,
    to_paper_id: Optional[int],
) -> None:
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO citations (from_paper_id, raw_ref, to_paper_id)
        VALUES (?,?,?)
        ON CONFLICT(from_paper_id, raw_ref) DO UPDATE SET to_paper_id=excluded.to_paper_id;
        """,
        (from_paper_id, raw_ref, to_paper_id),
    )
    conn.commit()


def list_paper_references(conn: sqlite3.Connection, paper_id: int) -> List[dict]:
    cur = conn.cursor()
    cur.execute(
        """
        SELECT c.raw_ref, c.to_paper_id, p.title, p.year, p.filename
        FROM citations c
        LEFT JOIN papers p ON p.id = c.to_paper_id
        WHERE c.from_paper_id = ?
        ORDER BY c.raw_ref;
        """,
        (paper_id,),
    )
    references: List[dict] = []
    for raw_ref, to_paper_id, title, year, filename in cur.fetchall():
        references.append(
            {
                "paper_id": to_paper_id,
                "title": title,
                "year": year,
                "source": filename,
                "raw_ref": raw_ref,
            }
        )
    return references


def list_papers_citing(conn: sqlite3.Connection, paper_id: int) -> List[dict]:
    cur = conn.cursor()
    cur.execute(
        """
        SELECT c.raw_ref, c.from_paper_id, p.title, p.year, p.filename
        FROM citations c
        JOIN papers p ON p.id = c.from_paper_id
        WHERE c.to_paper_id = ?
        ORDER BY p.title;
        """,
        (paper_id,),
    )
    citing: List[dict] = []
    for raw_ref, from_paper_id, title, year, filename in cur.fetchall():
        citing.append(
            {
                "paper_id": from_paper_id,
                "title": title,
                "year": year,
                "source": filename,
                "raw_ref": raw_ref,
            }
        )
    return citing


def get_citation_neighbor_paper_ids(
    conn: sqlite3.Connection,
    seed_paper_ids: List[int],
) -> List[int]:
    if not seed_paper_ids:
        return []
    placeholders = ",".join("?" * len(seed_paper_ids))
    cur = conn.cursor()
    cur.execute(
        f"""
        SELECT DISTINCT to_paper_id FROM citations
        WHERE from_paper_id IN ({placeholders}) AND to_paper_id IS NOT NULL;
        """,
        seed_paper_ids,
    )
    return [row[0] for row in cur.fetchall()]


def resolve_paper_id_by_title_year(
    conn: sqlite3.Connection,
    title_hint: str,
    year_hint: Optional[str],
) -> Optional[int]:
    """Best-effort match of a bibliography line to a library paper."""
    title_hint = title_hint.strip().lower()
    if len(title_hint) < 6:
        return None
    cur = conn.cursor()
    cur.execute("SELECT id, title, year FROM papers;")
    best_id = None
    best_score = 0
    for pid, title, year in cur.fetchall():
        t = (title or "").lower()
        if title_hint in t or t in title_hint:
            score = len(t)
            if year_hint and year and str(year) == str(year_hint):
                score += 100
            if score > best_score:
                best_score = score
                best_id = pid
    return best_id


def upsert_paper_embedding(conn: sqlite3.Connection, paper_id: int, vector: "np.ndarray") -> None:  # type: ignore[name-defined]
    """Insert or update the semantic embedding for *paper_id*."""
    if not isinstance(vector, np.ndarray):
        vector = np.array(vector, dtype="float32")

    cur = conn.cursor()
    cur.execute(
        "INSERT INTO paper_embeddings (paper_id, vector, dim) VALUES (?,?,?) ON CONFLICT(paper_id) DO UPDATE SET vector=excluded.vector, dim=excluded.dim;",
        (paper_id, vector.tobytes(), vector.shape[0]),
    )
    conn.commit()


def _parent_path_from_section(section_path: str) -> Optional[str]:
    parts = [p.strip() for p in section_path.split(">")]
    if len(parts) <= 1:
        return None
    return " > ".join(parts[:-1])


def replace_paper_sections(
    conn: sqlite3.Connection,
    paper_id: int,
    sections: List[dict],
) -> None:
    cur = conn.cursor()
    cur.execute("DELETE FROM paper_sections WHERE paper_id = ?", (paper_id,))
    cur.executemany(
        """
        INSERT INTO paper_sections
            (paper_id, section_path, section_level, page_start, parent_path, ordinal)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                paper_id,
                s["section_path"],
                s["section_level"],
                s["page_start"],
                s["parent_path"],
                s["ordinal"],
            )
            for s in sections
        ],
    )
    conn.commit()


def list_paper_sections(conn: sqlite3.Connection, paper_id: int) -> List[dict]:
    cur = conn.cursor()
    cur.execute(
        """
        SELECT section_path, section_level, page_start, parent_path, ordinal
        FROM paper_sections
        WHERE paper_id = ?
        ORDER BY ordinal ASC;
        """,
        (paper_id,),
    )
    return [
        {
            "section_path": row[0],
            "section_level": row[1],
            "page_start": row[2],
            "parent_path": row[3],
            "ordinal": row[4],
        }
        for row in cur.fetchall()
    ]


def _annotation_row(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "paper_id": row["paper_id"],
        "page": row["page"],
        "char_start": row["char_start"],
        "char_end": row["char_end"],
        "quads": json.loads(row["quads_json"]),
        "selected_text": row["selected_text"],
        "color": row["color"],
        "note": row["note"],
        "created_at": row["created_at"],
    }


def list_annotations(conn: sqlite3.Connection, paper_id: int) -> List[dict]:
    cur = conn.cursor()
    cur.execute(
        """
        SELECT * FROM annotations
        WHERE paper_id = ?
        ORDER BY page ASC, char_start ASC, id ASC;
        """,
        (paper_id,),
    )
    return [_annotation_row(row) for row in cur.fetchall()]


def get_annotation(conn: sqlite3.Connection, annotation_id: int) -> dict:
    cur = conn.cursor()
    cur.execute("SELECT * FROM annotations WHERE id = ?", (annotation_id,))
    row = cur.fetchone()
    if row is None:
        raise KeyError(f"annotation {annotation_id} not found")
    return _annotation_row(row)


def create_annotation(
    conn: sqlite3.Connection,
    paper_id: int,
    page: int,
    char_start: int,
    char_end: int,
    quads: list,
    selected_text: str,
    color: str,
    note: str = "",
) -> dict:
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO annotations
            (paper_id, page, char_start, char_end, quads_json, selected_text, color, note, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            paper_id,
            page,
            char_start,
            char_end,
            json.dumps(quads),
            selected_text,
            color,
            note,
            datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()
    return get_annotation(conn, cur.lastrowid)


def update_annotation(
    conn: sqlite3.Connection,
    annotation_id: int,
    *,
    color: Optional[str] = None,
    note: Optional[str] = None,
) -> dict:
    current = get_annotation(conn, annotation_id)
    next_color = color if color is not None else current["color"]
    next_note = note if note is not None else current["note"]
    cur = conn.cursor()
    cur.execute(
        "UPDATE annotations SET color = ?, note = ? WHERE id = ?",
        (next_color, next_note, annotation_id),
    )
    conn.commit()
    return get_annotation(conn, annotation_id)


def delete_annotation(conn: sqlite3.Connection, annotation_id: int) -> dict:
    row = get_annotation(conn, annotation_id)
    cur = conn.cursor()
    cur.execute("DELETE FROM annotations WHERE id = ?", (annotation_id,))
    conn.commit()
    return row


def get_paper(conn: sqlite3.Connection, paper_id: int) -> dict:
    cur = conn.cursor()
    cur.execute("SELECT * FROM papers WHERE id = ?", (paper_id,))
    row = cur.fetchone()
    if row is None:
        raise KeyError(f"paper {paper_id} not found")
    return dict(row)


def insert_vector_item(
    conn: sqlite3.Connection,
    *,
    kind: str,
    paper_id: Optional[int],
    chunk_id: Optional[int],
    annotation_id: Optional[int],
    text: str,
    metadata: dict,
    vector: np.ndarray,
) -> int:
    vec = np.asarray(vector, dtype=np.float32)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO vector_items
            (kind, paper_id, chunk_id, annotation_id, text, metadata_json, vector)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            kind,
            paper_id,
            chunk_id,
            annotation_id,
            text,
            json.dumps(metadata),
            vec.tobytes(),
        ),
    )
    conn.commit()
    return cur.lastrowid


def delete_vector_items(conn: sqlite3.Connection, vector_ids: List[int]) -> None:
    if not vector_ids:
        return
    cur = conn.cursor()
    placeholders = ",".join("?" * len(vector_ids))
    cur.execute(f"DELETE FROM vector_items WHERE id IN ({placeholders})", vector_ids)
    conn.commit()


def count_vector_items(conn: sqlite3.Connection) -> int:
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM vector_items")
    return int(cur.fetchone()[0])


def load_all_vector_items(conn: sqlite3.Connection) -> List[dict]:
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, kind, paper_id, chunk_id, annotation_id, text, metadata_json, vector
        FROM vector_items
        ORDER BY id ASC
        """
    )
    items: List[dict] = []
    for row in cur.fetchall():
        meta = json.loads(row["metadata_json"])
        vec = np.frombuffer(row["vector"], dtype=np.float32).copy()
        items.append(
            {
                "id": row["id"],
                "kind": row["kind"],
                "paper_id": row["paper_id"],
                "chunk_id": row["chunk_id"],
                "annotation_id": row["annotation_id"],
                "text": row["text"],
                "metadata": meta,
                "vector": vec,
            }
        )
    return items


def vector_ids_for_paper_kind(conn: sqlite3.Connection, paper_id: int, kind: str) -> List[int]:
    cur = conn.cursor()
    cur.execute(
        "SELECT id FROM vector_items WHERE paper_id = ? AND kind = ?",
        (paper_id, kind),
    )
    return [row[0] for row in cur.fetchall()]


def vector_ids_for_paper(conn: sqlite3.Connection, paper_id: int) -> List[int]:
    cur = conn.cursor()
    cur.execute("SELECT id FROM vector_items WHERE paper_id = ?", (paper_id,))
    return [row[0] for row in cur.fetchall()]


def vector_ids_for_annotation(conn: sqlite3.Connection, annotation_id: int) -> List[int]:
    cur = conn.cursor()
    cur.execute(
        "SELECT id FROM vector_items WHERE annotation_id = ?",
        (annotation_id,),
    )
    return [row[0] for row in cur.fetchall()]


def list_chunks_for_paper(conn: sqlite3.Connection, paper_id: int) -> List[dict]:
    cur = conn.cursor()
    cur.execute(
        "SELECT id, chunk_index, text FROM chunks WHERE paper_id = ? ORDER BY chunk_index ASC",
        (paper_id,),
    )
    return [
        {"id": row["id"], "chunk_index": row["chunk_index"], "text": row["text"]}
        for row in cur.fetchall()
    ]
 