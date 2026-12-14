# Agent CLIs (headless picker)

Last updated: 2026-12-14 (America/New_York)

Composer **+** menu (and Settings → **Agent**) pick **Built-in → Claude Code → Codex → Cursor**.  
Built-in keeps the existing Local / OpenAI model path. The other three spawn a headless CLI on each chat send so you do not open those apps first.

Backend: `app/harness/agents.py` via `POST /graph/{id}/send` (`agent` field).  
Status probe: `GET /harness/agents`.

---

## Shared prerequisites

1. Start the Notebook backend from the repo root:

```bash
uvicorn rag_server.main:app --reload --port 8000
```

2. Optional override: `NOTEBOOK_URL` (default `http://127.0.0.1:8000`).
3. Optional timeout: `NOTEBOOK_AGENT_TIMEOUT_SEC` (default `600`).
4. Missing binaries fail with HTTP 400 naming the install/auth docs (this page).

MCP attach uses `python -m app.mcp_stdio` (Claude / Codex) or writes `.cursor/mcp.json` (Cursor).

---

## Claude Code

| | |
|--|--|
| Binary | `claude` on `PATH` |
| Headless | `claude -p "…" --mcp-config … --allowedTools mcp__notebook__*` |
| Docs | https://code.claude.com/docs/en/headless |

**Install**

```bash
# Official installer (see Anthropic docs for current package)
npm install -g @anthropic-ai/claude-code
# or: curl -fsSL https://claude.ai/install.sh | bash
```

**Auth**

```bash
claude auth login
# or set ANTHROPIC_API_KEY in the environment
```

Verify: `claude -p "ping" --output-format text`

---

## Codex

| | |
|--|--|
| Binary | `codex` on `PATH` |
| Headless | `codex exec --trust --sandbox workspace-write -c 'mcp_servers.notebook=…' "…"` |
| Docs | https://learn.chatgpt.com/docs/non-interactive-mode |

**Install**

```bash
npm install -g @openai/codex
# or: brew install codex
```

**Auth**

```bash
codex login
# or set OPENAI_API_KEY
```

Verify: `codex exec "ping"`

---

## Cursor

| | |
|--|--|
| Binary | `agent` (preferred) or `cursor-agent` on `PATH` |
| Headless | `agent -p --force --approve-mcps --output-format text "…"` |
| Docs | https://cursor.com/docs/cli |

**Install**

```bash
curl https://cursor.com/install -fsS | bash
# ensure ~/.local/bin (or ~/.cursor/bin) is on PATH
```

**Auth**

```bash
agent login
# CI / headless: export CURSOR_API_KEY=…
```

On spawn, Notebook writes `.cursor/mcp.json` with the notebook stdio MCP shim.

Verify: `agent -p "ping"`

---

## Subagents (ephemeral DAG trajectories)

Each subagent run writes shards and **ends** — no lasting session. Parallel
specialists leave **sibling** shards under one fork; optional multi-parent
**join** reconverges onto a shared descendant. Later agents only observe the
graph; inclusion is path/visibility/compile (authorship irrelevant).
See Library `docs/agent-clis.md` and `POST /graph/{id}/subagents`.

---

## Turn flow (non-builtin)

```
UI send (agent=claude_code|codex|cursor)
  → publish_turn (open shard, SSE user_turn)
  → spawn CLI with MCP + prompt (complete_turn required)
  → if assistant empty, complete_turn from CLI stdout
  → GraphSendResponse
```

Built-in still uses `constellar.send` (Local HF or OpenAI).
