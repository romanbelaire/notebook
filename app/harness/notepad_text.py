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


# Block types the agent may create/edit. Names match Rust `BlockType` serde.
TEXT_BLOCK_TYPES = (
    "Paragraph",
    "Heading1",
    "Heading2",
    "Heading3",
    "Heading4",
    "Heading5",
    "Quote",
    "List",
    "NumberedList",
)
AGENT_BLOCK_TYPES = TEXT_BLOCK_TYPES + (
    "Code",
    "Checkbox",
    "Callout",
    "Latex",
    "Mermaid",
    "Divider",
    "DrawingPad",
)

DEFAULT_DRAWING_PAD = {
    "width": 640.0,
    "height": 240.0,
    "strokes": [],
    "image_base64": None,
}


def _drawing_pad_summary_text(pad: dict) -> str:
    strokes = pad["strokes"]
    image = pad.get("image_base64")
    n = len(strokes)
    parts = [f"{n} stroke{'s' if n != 1 else ''}"]
    if image:
        parts.append("image")
    return f"[DrawingPad {pad['width']:g}x{pad['height']:g}; " + ", ".join(parts) + "]"


def _parse_drawing_pad_payload(text: str = "", drawing: dict | None = None) -> dict:
    """Build DrawingPad content. Fail loud on invalid shapes."""
    if drawing is not None and text:
        raise ValueError("Pass either drawing= or text= JSON for DrawingPad, not both")
    if drawing is not None:
        payload = drawing
    elif text.strip():
        payload = json.loads(text)
    else:
        return {
            "width": DEFAULT_DRAWING_PAD["width"],
            "height": DEFAULT_DRAWING_PAD["height"],
            "strokes": [],
            "image_base64": None,
        }
    if "Canvas" in payload and "DrawingPad" not in payload:
        # Accidental full content wrapper
        raise ValueError(
            "DrawingPad payload must be the pad object "
            "{width, height, strokes, image_base64}, not a Canvas wrapper"
        )
    width = float(payload["width"]) if "width" in payload else DEFAULT_DRAWING_PAD["width"]
    height = float(payload["height"]) if "height" in payload else DEFAULT_DRAWING_PAD["height"]
    if width <= 0 or height <= 0:
        raise ValueError(f"DrawingPad width/height must be positive, got {width}x{height}")
    strokes = payload["strokes"] if "strokes" in payload else []
    for i, stroke in enumerate(strokes):
        points = stroke["points"]
        color = stroke["color"]
        sw = float(stroke["width"])
        if len(points) == 0:
            raise ValueError(f"DrawingPad stroke {i} must have a non-empty points list")
        if len(color) != 4:
            raise ValueError(f"DrawingPad stroke {i} color must be RGBA length 4")
        if sw <= 0:
            raise ValueError(f"DrawingPad stroke {i} width must be positive")
        for j, pt in enumerate(points):
            _x = float(pt["x"])
            _y = float(pt["y"])
            if _x != _x or _y != _y:
                raise ValueError(f"DrawingPad stroke {i} point {j} has NaN")
    image_base64 = payload["image_base64"] if "image_base64" in payload else None
    return {
        "width": width,
        "height": height,
        "strokes": strokes,
        "image_base64": image_base64,
    }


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
    if "Mermaid" in content:
        return content["Mermaid"]["diagram"]
    if "DrawingPad" in content:
        return _drawing_pad_summary_text(content["DrawingPad"])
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
    elif "Mermaid" in content:
        content["Mermaid"]["diagram"] = line
    else:
        block["block_type"] = "Paragraph"
        block["content"] = {"Text": {"text": line, "formats": []}}


def _content_for_type(
    block_type: str,
    text: str = "",
    *,
    language: str | None = None,
    checked: bool = False,
    callout_type: str = "info",
    drawing: dict | None = None,
) -> dict:
    if block_type not in AGENT_BLOCK_TYPES:
        raise ValueError(
            f"Unsupported block_type {block_type!r}. Allowed: {', '.join(AGENT_BLOCK_TYPES)}"
        )
    if block_type in TEXT_BLOCK_TYPES:
        return {"Text": {"text": text, "formats": []}}
    if block_type == "Code":
        return {"Code": {"code": text, "language": language}}
    if block_type == "Checkbox":
        return {"Checkbox": {"checked": bool(checked), "text": text}}
    if block_type == "Callout":
        return {"Callout": {"callout_type": callout_type or "info", "text": text}}
    if block_type == "Latex":
        return {"Latex": {"formula": text}}
    if block_type == "Mermaid":
        return {"Mermaid": {"diagram": text}}
    if block_type == "Divider":
        return "Divider"
    if block_type == "DrawingPad":
        return {"DrawingPad": _parse_drawing_pad_payload(text, drawing)}
    raise ValueError(f"Unsupported block_type {block_type!r}")


def make_block(
    block_type: str = "Paragraph",
    text: str = "",
    *,
    language: str | None = None,
    checked: bool = False,
    callout_type: str = "info",
    drawing: dict | None = None,
    block_id: str | None = None,
) -> dict:
    return {
        "id": block_id or f"block_{uuid.uuid4().hex}",
        "block_type": block_type,
        "content": _content_for_type(
            block_type,
            text,
            language=language,
            checked=checked,
            callout_type=callout_type,
            drawing=drawing,
        ),
        "collapsed": False,
        "metadata": {},
    }


def _paragraph(line: str) -> dict:
    return make_block("Paragraph", line)


def _block_summary(index: int, block: dict) -> dict:
    content = block["content"]
    summary: dict = {
        "index": index,
        "id": block["id"],
        "block_type": block["block_type"],
        "text": _block_text(block),
        "collapsed": bool(block["collapsed"]),
    }
    if "Code" in content:
        summary["language"] = content["Code"]["language"]
    if "Checkbox" in content:
        summary["checked"] = bool(content["Checkbox"]["checked"])
    if "Callout" in content:
        summary["callout_type"] = content["Callout"]["callout_type"]
    if "DrawingPad" in content:
        pad = content["DrawingPad"]
        summary["width"] = pad["width"]
        summary["height"] = pad["height"]
        summary["stroke_count"] = len(pad["strokes"])
        summary["has_image"] = bool(pad.get("image_base64"))
    return summary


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


def read_document_blocks(document_id: str) -> list[dict]:
    doc = _load(document_id)
    if doc is None:
        return []
    return [_block_summary(i, block) for i, block in enumerate(doc["blocks"])]


def format_blocks_view(document_id: str) -> str:
    """Human-readable typed block listing for agent view."""
    rows = read_document_blocks(document_id)
    if not rows:
        return "(empty document)"
    lines: list[str] = []
    for row in rows:
        extra = ""
        if "language" in row and row["language"]:
            extra = f" lang={row['language']}"
        elif "checked" in row:
            extra = f" checked={row['checked']}"
        elif "callout_type" in row:
            extra = f" callout={row['callout_type']}"
        elif row["block_type"] == "DrawingPad":
            extra = (
                f" {row['width']:g}x{row['height']:g}"
                f" strokes={row['stroke_count']}"
                f" image={row['has_image']}"
            )
        text = row["text"].replace("\n", "\\n")
        lines.append(
            f"{row['index'] + 1:6}\t[{row['block_type']}]{extra}\t{row['id']}\t{text}"
        )
    return "\n".join(lines)


def _save_doc(document_id: str, doc: dict) -> None:
    path = document_path(document_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc["metadata"]["updated_at"] = int(time.time())
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def insert_block(
    document_id: str,
    block_type: str,
    text: str = "",
    *,
    index: int | None = None,
    after_id: str | None = None,
    language: str | None = None,
    checked: bool = False,
    callout_type: str = "info",
    drawing: dict | None = None,
) -> dict:
    doc = _load(document_id)
    if doc is None:
        raise KeyError(f"Document {document_id} not found")
    blocks = doc["blocks"]
    if after_id is not None:
        positions = [i for i, b in enumerate(blocks) if b["id"] == after_id]
        if not positions:
            raise KeyError(f"Block {after_id} not found")
        index = positions[0] + 1
    if index is None:
        index = len(blocks)
    if index < 0 or index > len(blocks):
        raise ValueError(f"index {index} out of range [0, {len(blocks)}]")
    block = make_block(
        block_type,
        text,
        language=language,
        checked=checked,
        callout_type=callout_type,
        drawing=drawing,
    )
    blocks.insert(index, block)
    _save_doc(document_id, doc)
    return _block_summary(index, block)


def update_block(
    document_id: str,
    block_id: str,
    *,
    block_type: str | None = None,
    text: str | None = None,
    language: str | None = None,
    checked: bool | None = None,
    callout_type: str | None = None,
    drawing: dict | None = None,
) -> dict:
    doc = _load(document_id)
    if doc is None:
        raise KeyError(f"Document {document_id} not found")
    index = None
    block = None
    for i, candidate in enumerate(doc["blocks"]):
        if candidate["id"] == block_id:
            index = i
            block = candidate
            break
    if block is None or index is None:
        raise KeyError(f"Block {block_id} not found")
    current_type = block["block_type"]
    new_type = block_type or current_type
    if "Code" in block["content"]:
        current_lang = block["content"]["Code"]["language"]
    else:
        current_lang = None
    if "Checkbox" in block["content"]:
        current_checked = bool(block["content"]["Checkbox"]["checked"])
    else:
        current_checked = False
    if "Callout" in block["content"]:
        current_callout = block["content"]["Callout"]["callout_type"]
    else:
        current_callout = "info"
    if new_type == "DrawingPad":
        if drawing is None and text is None and "DrawingPad" in block["content"]:
            # Keep existing pad when neither drawing nor text is supplied.
            pad = block["content"]["DrawingPad"]
            drawing = {
                "width": pad["width"],
                "height": pad["height"],
                "strokes": pad["strokes"],
                "image_base64": pad.get("image_base64"),
            }
            new_text = ""
        else:
            new_text = "" if text is None else text
    else:
        current_text = _block_text(block)
        new_text = current_text if text is None else text
    block["block_type"] = new_type
    block["content"] = _content_for_type(
        new_type,
        new_text,
        language=current_lang if language is None else language,
        checked=current_checked if checked is None else checked,
        callout_type=current_callout if callout_type is None else callout_type,
        drawing=drawing,
    )
    _save_doc(document_id, doc)
    return _block_summary(index, block)


def delete_block(document_id: str, block_id: str) -> dict:
    doc = _load(document_id)
    if doc is None:
        raise KeyError(f"Document {document_id} not found")
    blocks = doc["blocks"]
    keep = [b for b in blocks if b["id"] != block_id]
    if len(keep) == len(blocks):
        raise KeyError(f"Block {block_id} not found")
    if not keep:
        keep = [_paragraph("")]
    doc["blocks"] = keep
    _save_doc(document_id, doc)
    return {"deleted": block_id, "remaining": len(keep)}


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
