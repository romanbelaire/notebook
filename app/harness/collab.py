"""Notepad collaboration sidecar: anchored comments and pending suggestions.

Stored beside the Stylus document as ``data/documents/{id}.collab.json``.
Agents propose suggestions instead of silent overwrites when the pad is in
suggesting mode; the native UI accepts or rejects them.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from app.harness.notepad_text import (
    _block_text,
    _existing_path,
    _load,
    _set_block_text,
    document_path,
    documents_dir,
    write_document_text,
)


def collab_path(document_id: str) -> Path:
    return documents_dir() / f"{document_id}.collab.json"


def _empty() -> dict[str, Any]:
    return {"revision": 0, "comments": [], "suggestions": []}


def load_collab(document_id: str) -> dict[str, Any]:
    path = collab_path(document_id)
    if not path.is_file():
        return _empty()
    return json.loads(path.read_text(encoding="utf-8"))


def save_collab(document_id: str, data: dict[str, Any]) -> dict[str, Any]:
    path = collab_path(document_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    data["revision"] = int(data.get("revision", 0)) + 1
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def document_mtime(document_id: str) -> float | None:
    path = _existing_path(document_id)
    if path is None:
        return None
    mtime = path.stat().st_mtime
    collab = collab_path(document_id)
    if collab.is_file():
        mtime = max(mtime, collab.stat().st_mtime)
    return mtime


def list_comments(document_id: str, *, include_resolved: bool = False) -> list[dict]:
    data = load_collab(document_id)
    comments = data["comments"]
    if include_resolved:
        return comments
    return [c for c in comments if not c["resolved"]]


def add_comment(
    document_id: str,
    body: str,
    *,
    block_id: str | None = None,
    start: int = 0,
    end: int = 0,
    author: str = "agent",
) -> dict:
    if not body.strip():
        raise ValueError("Comment body is empty.")
    if _existing_path(document_id) is None:
        raise KeyError(f"Document {document_id} not found")
    data = load_collab(document_id)
    comment = {
        "id": uuid.uuid4().hex,
        "block_id": block_id,
        "start": int(start),
        "end": int(end),
        "body": body.strip(),
        "author": author,
        "resolved": False,
        "created_at": time.time(),
    }
    data["comments"].append(comment)
    save_collab(document_id, data)
    return comment


def resolve_comment(document_id: str, comment_id: str) -> dict:
    data = load_collab(document_id)
    for comment in data["comments"]:
        if comment["id"] == comment_id:
            comment["resolved"] = True
            save_collab(document_id, data)
            return comment
    raise KeyError(f"Comment {comment_id} not found")


def list_suggestions(document_id: str, *, status: str | None = "pending") -> list[dict]:
    data = load_collab(document_id)
    suggestions = data["suggestions"]
    if status is None:
        return suggestions
    return [s for s in suggestions if s["status"] == status]


def suggest_edit(
    document_id: str,
    old_text: str,
    new_text: str,
    *,
    block_id: str | None = None,
    author: str = "agent",
) -> dict:
    """Propose a replacement. Locates ``old_text`` in the document (optionally in one block)."""
    if old_text == new_text:
        raise ValueError("old_text and new_text are identical.")
    doc = _load(document_id)
    if doc is None:
        raise KeyError(f"Document {document_id} not found")
    blocks = doc["blocks"]
    target_block = None
    start = 0
    end = 0
    if block_id is not None:
        for block in blocks:
            if block["id"] == block_id:
                target_block = block
                break
        if target_block is None:
            raise KeyError(f"Block {block_id} not found")
        text = _block_text(target_block)
        idx = text.find(old_text)
        if idx < 0:
            raise ValueError(f"old_text not found in block {block_id}")
        start = idx
        end = idx + len(old_text)
    else:
        for block in blocks:
            text = _block_text(block)
            idx = text.find(old_text)
            if idx >= 0:
                target_block = block
                block_id = block["id"]
                start = idx
                end = idx + len(old_text)
                break
        if target_block is None:
            raise ValueError("old_text not found in document")
    data = load_collab(document_id)
    suggestion = {
        "id": uuid.uuid4().hex,
        "block_id": block_id,
        "start": start,
        "end": end,
        "old_text": old_text,
        "new_text": new_text,
        "author": author,
        "status": "pending",
        "created_at": time.time(),
    }
    data["suggestions"].append(suggestion)
    save_collab(document_id, data)
    return suggestion


def accept_suggestion(document_id: str, suggestion_id: str) -> dict:
    data = load_collab(document_id)
    suggestion = None
    for item in data["suggestions"]:
        if item["id"] == suggestion_id:
            suggestion = item
            break
    if suggestion is None:
        raise KeyError(f"Suggestion {suggestion_id} not found")
    if suggestion["status"] != "pending":
        raise ValueError(f"Suggestion {suggestion_id} is {suggestion['status']}")
    doc = _load(document_id)
    if doc is None:
        raise KeyError(f"Document {document_id} not found")
    block = None
    for candidate in doc["blocks"]:
        if candidate["id"] == suggestion["block_id"]:
            block = candidate
            break
    if block is None:
        raise KeyError(f"Block {suggestion['block_id']} not found")
    text = _block_text(block)
    start = suggestion["start"]
    end = suggestion["end"]
    span = text[start:end]
    if span != suggestion["old_text"]:
        # Fall back to first occurrence if anchors drifted.
        idx = text.find(suggestion["old_text"])
        if idx < 0:
            raise ValueError("Suggestion anchor no longer matches document text")
        start = idx
        end = idx + len(suggestion["old_text"])
    new_text = text[:start] + suggestion["new_text"] + text[end:]
    _set_block_text(block, new_text)
    title = doc["metadata"]["title"]
    lines = [_block_text(b) for b in doc["blocks"]]
    write_document_text(document_id, "\n".join(lines), title=title)
    suggestion["status"] = "accepted"
    save_collab(document_id, data)
    return suggestion


def reject_suggestion(document_id: str, suggestion_id: str) -> dict:
    data = load_collab(document_id)
    for suggestion in data["suggestions"]:
        if suggestion["id"] == suggestion_id:
            if suggestion["status"] != "pending":
                raise ValueError(f"Suggestion {suggestion_id} is {suggestion['status']}")
            suggestion["status"] = "rejected"
            save_collab(document_id, data)
            return suggestion
    raise KeyError(f"Suggestion {suggestion_id} not found")


def collab_snapshot(document_id: str) -> dict[str, Any]:
    data = load_collab(document_id)
    return {
        "document_id": document_id,
        "revision": data["revision"],
        "mtime": document_mtime(document_id),
        "comments": list_comments(document_id, include_resolved=False),
        "suggestions": list_suggestions(document_id, status="pending"),
        "path": str(document_path(document_id)),
    }
