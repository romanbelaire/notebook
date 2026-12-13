"""Read and write the plain text of a stylus notepad document.

The file format matches the Rust `Document` serde shape in native-ui.
Primary root is `data/documents` (same as Rust DocumentPersistence + send.py).
Reads also check `native-ui/data/documents` for pads written before path unify.
"""

from __future__ import annotations

import json
import time
import uuid
from difflib import SequenceMatcher
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]


def documents_dir() -> Path:
    return _REPO / "data" / "documents"


def legacy_documents_dir() -> Path:
    return _REPO / "native-ui" / "data" / "documents"


def document_path(document_id: str) -> Path:
    return documents_dir() / f"{document_id}.json"


def _existing_path(document_id: str) -> Path | None:
    primary = document_path(document_id)
    if primary.is_file():
        return primary
    legacy = legacy_documents_dir() / f"{document_id}.json"
    if legacy.is_file():
        return legacy
    return None


def document_exists(document_id: str) -> bool:
    return _existing_path(document_id) is not None


def _block_text(block: dict) -> str:
    content = block["content"]
    if "Text" in content:
        return content["Text"]["text"]
    if "Code" in content:
        return content["Code"]["code"]
    if "Checkbox" in content:
        return content["Checkbox"]["text"]
    if "Callout" in content:
        return content["Callout"]["text"]
    if "Latex" in content:
        return content["Latex"]["formula"]
    return ""


def _set_block_text(block: dict, line: str) -> None:
    content = block["content"]
    if "Text" in content:
        content["Text"]["text"] = line
    elif "Code" in content:
        content["Code"]["code"] = line
    elif "Checkbox" in content:
        content["Checkbox"]["text"] = line
    elif "Callout" in content:
        content["Callout"]["text"] = line
    elif "Latex" in content:
        content["Latex"]["formula"] = line
    else:
        block["block_type"] = "Paragraph"
        block["content"] = {"Text": {"text": line, "formats": []}}


def _paragraph(line: str) -> dict:
    return {
        "id": f"block_{uuid.uuid4().hex}",
        "block_type": "Paragraph",
        "content": {"Text": {"text": line, "formats": []}},
        "collapsed": False,
        "metadata": {},
    }


def _load(document_id: str) -> dict | None:
    path = _existing_path(document_id)
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_document_text(document_id: str) -> str:
    doc = _load(document_id)
    if doc is None:
        return ""
    return "\n".join(_block_text(block) for block in doc["blocks"])


def list_documents() -> list[dict]:
    found: dict[str, dict] = {}
    for folder in (documents_dir(), legacy_documents_dir()):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.json")):
            if path.stem in found:
                continue
            doc = json.loads(path.read_text(encoding="utf-8"))
            found[path.stem] = {"id": path.stem, "title": doc["metadata"]["title"]}
    return [found[key] for key in sorted(found)]


def _align_blocks(old_blocks: list[dict], lines: list[str]) -> list[dict]:
    old_lines = [_block_text(block) for block in old_blocks]
    blocks: list[dict] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(a=old_lines, b=lines, autojunk=False).get_opcodes():
        if tag == "equal":
            blocks.extend(old_blocks[i1:i2])
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            for block, line in zip(old_blocks[i1:i2], lines[j1:j2]):
                _set_block_text(block, line)
                blocks.append(block)
        elif tag == "replace" or tag == "insert":
            blocks.extend(_paragraph(line) for line in lines[j1:j2])
    if not blocks:
        blocks.append(_paragraph(""))
    return blocks


def write_document_text(document_id: str, text: str, title: str = "Scratchpad") -> None:
    path = document_path(document_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = int(time.time())
    existing = _load(document_id)
    if existing is None:
        created_at = now
        blocks = [_paragraph(line) for line in text.split("\n")] or [_paragraph("")]
    else:
        created_at = existing["metadata"]["created_at"]
        title = existing["metadata"]["title"] or title
        blocks = _align_blocks(existing["blocks"], text.split("\n"))
    doc = {
        "blocks": blocks,
        "metadata": {
            "title": title,
            "created_at": created_at,
            "updated_at": now,
            "theme": existing["metadata"]["theme"] if existing else "default",
            "plugins": existing["metadata"]["plugins"] if existing else [],
        },
    }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
