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

## Live UI

The notepad polls document/collab mtimes. After you write, the open pad reloads
unless the user has unsaved local edits (then only collab overlays refresh).

## Minimal workflow

```text
get_context
scratchpad_read  (or str_replace_based_edit_tool view path=scratchpad)
notepad_suggest old_text=… new_text=…
notepad_comment body=…
```
