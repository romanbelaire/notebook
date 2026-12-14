---
name: notebook-notepad
description: >-
  Edit the Notebook native-ui notepad (scratchpad and library docs) through the
  harness MCP tools, including comments and suggesting mode. Use when the user
  asks to draft, revise, comment on, or propose edits in the Notepad tab.
---

# Notebook notepad (agent)

Documents live under `data/documents/{id}.json`. Collaboration sidecars are
`data/documents/{id}.collab.json`. The Rust UI and MCP share that root.

## Launch (CLI)

From the repo root:

```bash
# 1) Backend (hosts POST /mcp + harness routes)
uvicorn rag_server.main:app --reload --port 8000

# 2a) Cursor / MCP stdio client (requires step 1)
python -m app.mcp_stdio

# 2b) Optional: print JSON lines for each UI user_turn
python -m app.harness.listen
```

Override the base URL with `NOTEBOOK_URL` (default `http://127.0.0.1:8000`).
HTTP MCP is also at `POST http://127.0.0.1:8000/mcp`.

### Agent picker (headless)

Settings → **Agent** cycles Built-in / Claude Code / Codex / Cursor. Non-builtin
sends spawn that CLI headlessly (`app/harness/agents.py`) with notebook MCP.
Install/auth: `native-ui/docs/guides/agent-clis.md` (also Library
`docs/agent-clis.md`). `GET /harness/agents` for PATH status. Missing
binaries fail loud on send.

## Session binding

1. Open or stay on a conversation so a `graph_id` is active.
2. Switch to the Notepad tab (UI activates the graph and opens its scratchpad).
3. MCP path `scratchpad` always means that graph’s scratchpad document.

Paths for edit tools:

| path | meaning |
|------|---------|
| `scratchpad` | Active graph scratchpad |
| `notepads` | List document ids/titles |
| `{document_id}` | Specific notepad library doc |

Do not pass filesystem paths.

## Direct edit vs suggesting

- **Editing mode (UI):** Hard writes are fine for automation.
  - `scratchpad_read` / `scratchpad_append` / `scratchpad_replace`
  - `str_replace_based_edit_tool` (`view`, `create`, `str_replace`, `insert`)
    — plain text only; new lines become Paragraphs
- **Block structure (preferred for headings/lists/code):**
  - `notepad_blocks` — list `{index, id, block_type, text, …}`
  - `notepad_block_insert` — typed block (`Heading1`, `Code`, `List`, …)
  - `notepad_block_update` — change type and/or text
  - `notepad_block_delete`
- **Suggesting mode (UI):** Prefer proposals the user accepts/rejects.
  - `notepad_suggest` with `old_text` / `new_text` (optional `block_id`)
  - `notepad_suggestion_accept` / `notepad_suggestion_reject` only when the user
    asks you to apply or drop a proposal from tools
- **Comments:** feedback without changing text.
  - `notepad_comment` (body + optional block/range)
  - `notepad_comment_resolve`
  - `notepad_collab` to list open comments and pending suggestions

When the UI mode button shows **Suggesting**, default to `notepad_suggest` and
`notepad_comment` instead of `str_replace`.

## Block types

Agent-writable Stylus types: `Paragraph`, `Heading1`–`Heading5`, `Quote`,
`List`, `NumberedList`, `Code` (optional `language`), `Checkbox` (optional
`checked`), `Callout` (optional `callout_type`), `Latex`, `Mermaid`, `Divider`,
`DrawingPad` (optional `drawing={width,height,strokes,image_base64}` or the
same object as `text` JSON). Strokes use pad-local `{x,y}` points, RGBA
`color`, and `width`. Empty insert creates a blank pad the user can draw on.

Place inserts with 0-based `index` or `after_id`.

## Live UI

The notepad polls document/collab mtimes. After you write, the open pad reloads
unless the user has unsaved local edits (then only collab overlays refresh).

## Minimal workflow

```text
get_context
notepad_blocks
notepad_block_insert block_type=Heading1 text=Overview
notepad_block_insert block_type=Paragraph text=…
notepad_suggest old_text=… new_text=…
notepad_comment body=…
```
