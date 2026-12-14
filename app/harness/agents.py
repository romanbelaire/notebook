"""Headless agent CLIs for Notebook turns (Claude Code, Codex, Cursor).

Selecting an agent in settings spawns that CLI for the turn so the user does
not have to open those apps manually. Missing binaries fail loud.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

from app.constellar.storage import load_graph
from app.harness.service import complete_turn, publish_turn

logger = logging.getLogger(__name__)

AgentId = Literal["builtin", "claude_code", "codex", "cursor"]

AGENT_IDS: tuple[AgentId, ...] = ("builtin", "claude_code", "codex", "cursor")

AGENT_LABELS: dict[AgentId, str] = {
    "builtin": "Built-in",
    "claude_code": "Claude Code",
    "codex": "Codex",
    "cursor": "Cursor",
}

# Binary names looked up on PATH (fail loud if missing when selected).
_AGENT_BINARIES: dict[str, tuple[str, ...]] = {
    "claude_code": ("claude",),
    "codex": ("codex",),
    "cursor": ("agent", "cursor-agent"),
}

_DEFAULT_TIMEOUT_SEC = int(os.environ.get("NOTEBOOK_AGENT_TIMEOUT_SEC", "600"))


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def notebook_url() -> str:
    return os.environ.get("NOTEBOOK_URL", "http://127.0.0.1:8000").rstrip("/")


def normalize_agent(agent: str | None) -> AgentId:
    if agent is None or agent == "":
        return "builtin"
    for known in AGENT_IDS:
        if agent == known:
            return known
    raise ValueError(
        f"Unknown agent {agent!r}. Expected one of: {', '.join(AGENT_IDS)}"
    )


def resolve_binary(agent: AgentId) -> str:
    if agent == "builtin":
        raise ValueError("builtin agent has no external binary")
    names = _AGENT_BINARIES[agent]
    for name in names:
        path = shutil.which(name)
        if path:
            return path
    label = AGENT_LABELS[agent]
    tried = ", ".join(names)
    raise FileNotFoundError(
        f"{label} CLI not found on PATH (tried: {tried}). "
        f"Install and authenticate it, then retry. "
        f"See native-ui/docs/guides/agent-clis.md."
    )


def agent_status() -> dict[str, Any]:
    """Report which agent CLIs are resolvable on PATH."""
    agents: list[dict[str, Any]] = []
    for agent_id in AGENT_IDS:
        if agent_id == "builtin":
            agents.append(
                {
                    "id": agent_id,
                    "label": AGENT_LABELS[agent_id],
                    "available": True,
                    "binary": None,
                }
            )
            continue
        binary = None
        available = False
        try:
            binary = resolve_binary(agent_id)
            available = True
        except FileNotFoundError:
            pass
        agents.append(
            {
                "id": agent_id,
                "label": AGENT_LABELS[agent_id],
                "available": available,
                "binary": binary,
            }
        )
    return {"agents": agents, "notebook_url": notebook_url()}


def _mcp_stdio_command() -> tuple[str, list[str], dict[str, str]]:
    """Command that speaks MCP over stdio and forwards to the running server."""
    python = sys.executable
    env = {"NOTEBOOK_URL": notebook_url()}
    return python, ["-m", "app.mcp_stdio"], env


def _write_claude_mcp_config(path: Path) -> None:
    python, args, env = _mcp_stdio_command()
    payload = {
        "mcpServers": {
            "notebook": {
                "command": python,
                "args": args,
                "env": env,
            }
        }
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _ensure_cursor_mcp_json(root: Path) -> Path:
    """Cursor CLI reads project `.cursor/mcp.json`. Keep notebook MCP wired."""
    cursor_dir = root / ".cursor"
    cursor_dir.mkdir(parents=True, exist_ok=True)
    path = cursor_dir / "mcp.json"
    python, args, env = _mcp_stdio_command()
    payload = {
        "mcpServers": {
            "notebook": {
                "command": python,
                "args": args,
                "env": env,
            }
        }
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _build_prompt(
    *,
    graph_id: str,
    shard_id: str,
    user_draft: str,
    system_prompt: str | None,
) -> str:
    parts: list[str] = [
        "You are attached to the Notebook harness via the MCP server named "
        '"notebook" (stdio shim → POST /mcp).',
        f"Active graph_id: {graph_id}",
        f"Open turn shard_id: {shard_id}",
        "",
        "Required workflow:",
        "1. Call get_context (pass graph_id) when you need conversation/context.",
        "2. Use other notebook MCP tools as needed (search, notepad, memory, …).",
        "3. Call complete_turn with assistant_content set to your reply "
        f"(graph_id={graph_id!r}, shard_id={shard_id!r}).",
        "4. Print the same final reply as plain text on stdout.",
        "",
    ]
    if system_prompt and system_prompt.strip():
        parts.append("System instructions:")
        parts.append(system_prompt.strip())
        parts.append("")
    parts.append("User message:")
    parts.append(user_draft)
    return "\n".join(parts)


def _cli_argv(agent: AgentId, binary: str, prompt: str, mcp_config: Path | None) -> list[str]:
    if agent == "claude_code":
        if mcp_config is None:
            raise ValueError("claude_code requires an mcp config path")
        return [
            binary,
            "-p",
            prompt,
            "--output-format",
            "text",
            "--mcp-config",
            str(mcp_config),
            "--allowedTools",
            "mcp__notebook__*",
        ]
    if agent == "codex":
        python, args, env = _mcp_stdio_command()
        # TOML table override for one-shot MCP attach.
        env_toml = ",".join(f'{k}="{v}"' for k, v in env.items())
        args_toml = ",".join(f'"{a}"' for a in args)
        mcp_override = (
            f'mcp_servers.notebook={{command="{python}",args=[{args_toml}],'
            f"env={{{env_toml}}}}}"
        )
        return [
            binary,
            "exec",
            "--trust",
            "--sandbox",
            "workspace-write",
            "-c",
            mcp_override,
            prompt,
        ]
    if agent == "cursor":
        return [
            binary,
            "-p",
            "--force",
            "--approve-mcps",
            "--output-format",
            "text",
            prompt,
        ]
    raise ValueError(f"No CLI argv for agent {agent!r}")


def _run_cli(argv: list[str], *, cwd: Path, timeout: int) -> str:
    logger.info("agent spawn: cwd=%s argv0=%s timeout=%s", cwd, argv[0], timeout)
    try:
        completed = subprocess.run(
            argv,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "NOTEBOOK_URL": notebook_url()},
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(
            f"Agent CLI timed out after {timeout}s: {' '.join(argv[:3])}…"
        ) from exc
    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        stdout = (completed.stdout or "").strip()
        detail = stderr or stdout or f"exit {completed.returncode}"
        raise RuntimeError(
            f"Agent CLI failed (exit {completed.returncode}): {detail}"
        )
    return (completed.stdout or "").strip()


def run_agent_turn(
    graph_id: str,
    current_leaf_id: str,
    user_draft: str,
    agent: AgentId,
    *,
    system_prompt: str | None = None,
    mentions: list[dict[str, Any]] | None = None,
    retrieval_service: Any = None,
    timeout_sec: int | None = None,
) -> tuple[str, str, int]:
    """Publish a turn, spawn the selected headless CLI, complete if needed.

    Returns (response_text, new_leaf_id, token_count_estimate).
    """
    agent = normalize_agent(agent)
    if agent == "builtin":
        raise ValueError("run_agent_turn requires a non-builtin agent")

    binary = resolve_binary(agent)
    root = repo_root()
    timeout = timeout_sec if timeout_sec is not None else _DEFAULT_TIMEOUT_SEC

    published = publish_turn(
        graph_id,
        current_leaf_id,
        user_draft,
        system_prompt=system_prompt,
        mentions=mentions,
        retrieval_service=retrieval_service,
    )
    shard_id = published["shard_id"]
    new_leaf_id = published["new_leaf_id"]
    if not shard_id:
        raise RuntimeError("publish_turn did not create a turn shard")

    prompt = _build_prompt(
        graph_id=graph_id,
        shard_id=shard_id,
        user_draft=user_draft,
        system_prompt=system_prompt,
    )

    with tempfile.TemporaryDirectory(prefix="notebook-agent-") as tmp:
        tmp_path = Path(tmp)
        mcp_config: Path | None = None
        if agent == "claude_code":
            mcp_config = tmp_path / "mcp.json"
            _write_claude_mcp_config(mcp_config)
        elif agent == "cursor":
            _ensure_cursor_mcp_json(root)

        argv = _cli_argv(agent, binary, prompt, mcp_config)
        stdout_text = _run_cli(argv, cwd=root, timeout=timeout)

    graph, state = load_graph(graph_id)
    shard = graph.shards[shard_id]
    response = shard.assistant_content or ""
    if not response.strip():
        if not stdout_text.strip():
            raise RuntimeError(
                f"{AGENT_LABELS[agent]} finished without calling complete_turn "
                "and produced empty stdout"
            )
        complete_turn(graph_id, stdout_text, shard_id=shard_id)
        response = stdout_text

    # Rough char/4 estimate; external agents do not share the HF/OpenAI tokenizer path.
    token_count = max(1, len(response) // 4)
    logger.info(
        "agent turn done agent=%s graph_id=%s shard_id=%s response_chars=%s",
        agent,
        graph_id,
        shard_id,
        len(response),
    )
    return response, new_leaf_id, token_count
