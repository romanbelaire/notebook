"""Subagents as ephemeral Constellar DAG trajectories (fork → multi-parent merge).

A subagent run is **ephemeral**: it writes shards along a short trajectory and
ends. There is no lasting subagent session identity to resume or reattach.
Later agents only observe the graph snapshot; **authorship does not matter** —
only that shards exist and can be included or excluded via path / visibility /
compile.

Constellar is a **DAG**, not a tree:

1. **Fork** — each specialist writes a child turn of ``parent_leaf_id`` (sibling
   edges out of the same fork point).
2. **Merge** — a shared **descendant** join shard lists every specialist leaf in
   ``parent_ids`` (multi-parent reconverge). ``compile(join)`` walks the union of
   paths ∩ visibility back through all branches to the fork and root.

Hide a specialist (``visible=false``) to drop that branch from the joined pack
without deleting the node. Soft ``role_hint`` on a shard is optional content
tagging for humans/join text — not ownership.

Reuses headless agent picker patterns from ``app.harness.agents`` (CLI choice
for the ephemeral run only; not bound to the branch afterward).
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Literal

from app.constellar.compiler import compile as compile_path
from app.constellar.graph_ops import (
    GraphValidationError,
    add_shard,
    collect_path_to_root,
)
from app.constellar.models import ConversationGraph, Shard
from app.constellar.send import send as constellar_send
from app.constellar.storage import load_graph, save_graph
from app.harness.agents import (
    AGENT_LABELS,
    AgentId,
    normalize_agent,
    run_agent_turn,
)
from app.harness.event_log import get_event_log
from app.harness.schema import PolicyMeta

logger = logging.getLogger(__name__)

JoinKind = Literal["summary", "turn"]
_DEFAULT_JOIN_KIND: JoinKind = "summary"


def _set_leaf(graph_id: str, leaf_id: str) -> None:
    graph, state = load_graph(graph_id)
    if leaf_id not in graph.shards:
        raise KeyError(f"Leaf {leaf_id} not in graph {graph_id}")
    if state.current_leaf_id != leaf_id:
        state.current_leaf_id = leaf_id
        save_graph(graph_id, graph, state)


def _ancestry_ids(graph: ConversationGraph, leaf_id: str) -> set[str]:
    return {s.id for s in collect_path_to_root(graph, leaf_id)}


def _require_descendant_of_fork(
    graph: ConversationGraph,
    fork_id: str,
    leaf_id: str,
) -> None:
    """Fail loud unless ``leaf_id`` reaches ``fork_id`` via parent edges (DAG path)."""
    if leaf_id == fork_id:
        raise GraphValidationError(
            f"branch leaf {leaf_id} is the fork point itself; refuse self-merge"
        )
    ancestry = _ancestry_ids(graph, leaf_id)
    if fork_id not in ancestry:
        raise GraphValidationError(
            f"branch leaf {leaf_id} is not a DAG descendant of fork {fork_id}"
        )


def _tag_trajectory_shard(
    graph_id: str,
    shard_id: str,
    *,
    fork_leaf_id: str,
    role_hint: str | None,
) -> None:
    """Mark a shard as written by an ephemeral subagent trajectory.

    No agent/owner/session identity is stored on the graph — only structural
    fork linkage and an optional soft role hint for join text. Spawn CLI choice
    and correlation ids live in the harness event log, not as lasting ownership.
    """
    graph, state = load_graph(graph_id)
    shard = graph.shards[shard_id]
    meta = dict(shard.metadata) if shard.metadata else {}
    traj: dict[str, Any] = {
        "ephemeral": True,
        "fork_leaf_id": fork_leaf_id,
    }
    if role_hint and role_hint.strip():
        traj["role_hint"] = role_hint.strip()
    meta["subagent_trajectory"] = traj
    # Drop legacy owner-shaped keys if present from older builds.
    meta.pop("subagent", None)
    shard.metadata = meta
    save_graph(graph_id, graph, state)


def spawn_subagent(
    graph_id: str,
    parent_leaf_id: str,
    task: str,
    agent: str | AgentId,
    *,
    label: str | None = None,
    system_prompt: str | None = None,
    mentions: list[dict[str, Any]] | None = None,
    provider: str = "local",
    model_id: str | None = None,
    openai_model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    model_token_limit: int = 128000,
    rag: Any = None,
    retrieval: Any = None,
    session_id: str | None = None,
    fanout_id: str | None = None,
    step_id: str | None = None,
    restore_leaf: bool = True,
) -> dict[str, Any]:
    """Run one ephemeral specialist trajectory as a child leaf of ``parent_leaf_id``.

    The CLI/builtin choice applies only to this run. When it finishes, the lasting
    artifact is the shard(s) — not a subagent session. Restores
    ``current_leaf_id`` to ``parent_leaf_id`` when ``restore_leaf`` so sibling
    specialists stay parallel branches (not a chain).

    ``session_id`` is the harness event-log session (usually ``graph_id``), not a
    subagent identity.
    """
    draft = task.strip()
    if not draft:
        raise ValueError("subagent task must be non-empty")

    agent_id = normalize_agent(agent)
    graph, _state = load_graph(graph_id)
    if parent_leaf_id not in graph.shards:
        raise KeyError(f"parent_leaf_id {parent_leaf_id} not in graph {graph_id}")

    # Event-log correlation only — not a lasting subagent session.
    harness_session = session_id or graph_id
    sid = step_id or uuid.uuid4().hex
    fid = fanout_id or sid
    elog = get_event_log()
    policy = PolicyMeta(heuristic=True)

    elog.emit(
        "env_state",
        session_id=harness_session,
        step_id=sid,
        payload={
            "kind": "subagent_spawn",
            "ephemeral": True,
            "graph_id": graph_id,
            "parent_leaf_id": parent_leaf_id,
            "spawn_agent": agent_id,
            "role_hint": label,
            "fanout_id": fid,
            "task": draft,
        },
        policy=policy,
    )
    elog.emit(
        "harness_element",
        session_id=harness_session,
        step_id=sid,
        payload={
            "kind": "subagent_trajectory",
            "ephemeral": True,
            "spawn_agent": agent_id,
            "role_hint": label,
            "parent_leaf_id": parent_leaf_id,
            "fanout_id": fid,
        },
        policy=policy,
    )
    elog.emit(
        "tool_call",
        session_id=harness_session,
        step_id=sid,
        payload={
            "tool": "subagent",
            "ephemeral": True,
            "spawn_agent": agent_id,
            "role_hint": label,
            "parent_leaf_id": parent_leaf_id,
        },
        policy=policy,
    )

    contexts: list[str] = []
    citations: list[dict] = []
    token_count = 0

    try:
        if agent_id == "builtin":
            if provider == "local" and rag is None:
                raise ValueError("rag required for builtin subagent with provider=local")
            response, new_leaf_id, token_count, contexts, citations = constellar_send(
                graph_id,
                parent_leaf_id,
                draft,
                provider,
                model_id=model_id,
                openai_model=openai_model,
                temperature=temperature,
                max_tokens=max_tokens,
                model_token_limit=model_token_limit,
                rag=rag,
                retrieval=retrieval,
                system_prompt=system_prompt,
                mentions=mentions,
                session_id=harness_session,
                harness_rank=True,
            )
        else:
            response, new_leaf_id, token_count = run_agent_turn(
                graph_id,
                parent_leaf_id,
                draft,
                agent_id,
                system_prompt=system_prompt,
                mentions=mentions,
                retrieval_service=None,
            )
    except Exception as exc:
        elog.emit(
            "tool_result",
            session_id=harness_session,
            step_id=sid,
            payload={
                "tool": "subagent",
                "ephemeral": True,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "spawn_agent": agent_id,
                "role_hint": label,
            },
            policy=policy,
        )
        raise

    _tag_trajectory_shard(
        graph_id,
        new_leaf_id,
        fork_leaf_id=parent_leaf_id,
        role_hint=label,
    )

    if restore_leaf:
        _set_leaf(graph_id, parent_leaf_id)

    elog.emit(
        "tool_result",
        session_id=harness_session,
        step_id=sid,
        payload={
            "tool": "subagent",
            "ephemeral": True,
            "ok": True,
            "spawn_agent": agent_id,
            "role_hint": label,
            "shard_id": new_leaf_id,
            "response_chars": len(response),
            "token_count": token_count,
        },
        policy=policy,
    )
    logger.info(
        "subagent trajectory done graph_id=%s fork=%s leaf=%s spawn_agent=%s role_hint=%s chars=%s",
        graph_id,
        parent_leaf_id,
        new_leaf_id,
        agent_id,
        label,
        len(response),
    )
    return {
        "role_hint": label,
        "spawn_agent": agent_id,
        "spawn_agent_label": AGENT_LABELS[agent_id],
        "shard_id": new_leaf_id,
        "leaf_id": new_leaf_id,
        "parent_leaf_id": parent_leaf_id,
        "response": response,
        "token_count": token_count,
        "contexts": contexts,
        "citations": citations,
        "step_id": sid,
        "fanout_id": fid,
        "ephemeral": True,
    }


def join_subagent_branches(
    graph_id: str,
    parent_leaf_id: str,
    branch_leaf_ids: list[str],
    *,
    title: str | None = None,
    activate: bool = True,
    join_kind: JoinKind = _DEFAULT_JOIN_KIND,
    user_draft: str | None = None,
    session_id: str | None = None,
    fanout_id: str | None = None,
    step_id: str | None = None,
) -> dict[str, Any]:
    """Reconverge trajectory shards onto one shared descendant leaf (DAG merge).

    Join does not care who wrote each branch — only shard ids + visibility.
    The join shard's ``parent_ids`` are the specialist leaves (multi-parent):

        fork ──► specialist_A ──┐
             └─► specialist_B ──┴─► join (shared descendant)

    ``compile(join)`` unions path-to-root over every parent edge ∩ visibility.
    ``add_shard`` validates the DAG (cycles fail loud).
    """
    if not branch_leaf_ids:
        raise ValueError("join_subagent_branches requires at least one branch_leaf_id")
    if join_kind not in ("summary", "turn"):
        raise ValueError(f"join_kind must be 'summary' or 'turn', got {join_kind!r}")

    graph, state = load_graph(graph_id)
    if parent_leaf_id not in graph.shards:
        raise KeyError(f"parent_leaf_id {parent_leaf_id} not in graph {graph_id}")

    parents: list[str] = []
    for lid in branch_leaf_ids:
        if lid not in graph.shards:
            raise KeyError(f"branch leaf {lid} not in graph {graph_id}")
        _require_descendant_of_fork(graph, parent_leaf_id, lid)
        if lid not in parents:
            parents.append(lid)

    if len(parents) < 1:
        raise ValueError("join requires at least one distinct branch leaf")

    pieces: list[str] = []
    for lid in parents:
        shard = graph.shards[lid]
        role_hint = None
        if shard.metadata:
            traj = shard.metadata.get("subagent_trajectory") or shard.metadata.get("subagent")
            if traj:
                role_hint = traj.get("role_hint") or traj.get("label")
        header = f"### shard {lid}" + (f" ({role_hint})" if role_hint else "")
        body_parts: list[str] = []
        if shard.user_content:
            body_parts.append(f"Task:\n{shard.user_content}")
        if shard.assistant_content:
            body_parts.append(f"Result:\n{shard.assistant_content}")
        if shard.content and shard.role:
            body_parts.append(f"{shard.role}:\n{shard.content}")
        if not body_parts:
            raise RuntimeError(f"branch leaf {lid} has no content to merge")
        pieces.append(header + "\n" + "\n\n".join(body_parts))

    heading = title.strip() if title and title.strip() else "Trajectory merge"
    merged_body = f"{heading}\n\n" + "\n\n".join(pieces)

    join_id = uuid.uuid4().hex
    now = time.time()
    meta = {
        "subagent_join": {
            "fork_leaf_id": parent_leaf_id,
            "branch_leaf_ids": list(parents),
            "join_kind": join_kind,
            "dag": "multi_parent_merge",
            # Observational only — not a session to resume.
            "ephemeral_fanout_id": fanout_id,
        }
    }

    if join_kind == "summary":
        join_shard = Shard(
            id=join_id,
            # Multi-parent: shared descendant of every specialist leaf.
            parent_ids=list(parents),
            created_at=now,
            visible=True,
            content=merged_body,
            role="summary",
            metadata=meta,
        )
    else:
        draft = (user_draft or "").strip()
        if not draft:
            draft = (
                "Merge the specialist branch results above into one reply. "
                "All parents of this shard are in the compiled path."
            )
        join_shard = Shard(
            id=join_id,
            parent_ids=list(parents),
            created_at=now,
            visible=True,
            user_content=draft,
            assistant_content="",
            metadata=meta,
        )

    # add_shard → validate_dag: refuses cycles if a parent somehow listed join.
    add_shard(graph, join_shard)
    if activate:
        state.current_leaf_id = join_id
    else:
        state.current_leaf_id = parent_leaf_id
    save_graph(graph_id, graph, state)

    messages, compiled_ids = compile_path(graph, join_id, "")
    if messages and messages[-1].get("role") == "user" and messages[-1].get("content") == "":
        messages = messages[:-1]

    # Sanity: every specialist leaf must appear on the joined compile path.
    compiled_set = set(compiled_ids)
    missing = [lid for lid in parents if lid not in compiled_set]
    if missing:
        raise RuntimeError(
            f"DAG merge failed: join compile path missing branch leaves {missing}"
        )
    if parent_leaf_id not in compiled_set:
        raise RuntimeError(
            f"DAG merge failed: join compile path missing fork leaf {parent_leaf_id}"
        )

    harness_session = session_id or graph_id
    sid = step_id or uuid.uuid4().hex
    elog = get_event_log()
    elog.emit(
        "harness_element",
        session_id=harness_session,
        step_id=sid,
        payload={
            "kind": "subagent_join",
            "ephemeral": True,
            "dag": "multi_parent_merge",
            "join_kind": join_kind,
            "join_leaf_id": join_id,
            "fork_leaf_id": parent_leaf_id,
            "branch_leaf_ids": list(parents),
            "compiled_shard_ids": compiled_ids,
            "fanout_id": fanout_id,
        },
        policy=PolicyMeta(heuristic=True),
    )
    elog.emit(
        "context_pack",
        session_id=harness_session,
        step_id=sid,
        payload={
            "pack_mode": "subagent_dag_merge",
            "join_leaf_id": join_id,
            "fork_leaf_id": parent_leaf_id,
            "compiled_shard_ids": compiled_ids,
            "n_messages": len(messages),
            "branch_leaf_ids": list(parents),
            "parent_ids": list(parents),
        },
        policy=PolicyMeta(heuristic=True),
    )
    logger.info(
        "subagent DAG merge graph_id=%s fork=%s join=%s parents=%s compiled=%s",
        graph_id,
        parent_leaf_id,
        join_id,
        parents,
        len(compiled_ids),
    )
    return {
        "join_leaf_id": join_id,
        "fork_leaf_id": parent_leaf_id,
        "branch_leaf_ids": list(parents),
        "parent_ids": list(parents),
        "join_kind": join_kind,
        "compiled_shard_ids": compiled_ids,
        "content": merged_body,
        "activated": activate,
        "dag": "multi_parent_merge",
        "ephemeral": True,
    }


def spawn_subagents(
    graph_id: str,
    parent_leaf_id: str,
    specialists: list[dict[str, Any]],
    *,
    join: bool = True,
    activate_join: bool = True,
    join_title: str | None = None,
    join_kind: JoinKind = _DEFAULT_JOIN_KIND,
    join_user_draft: str | None = None,
    session_id: str | None = None,
    provider: str = "local",
    model_id: str | None = None,
    openai_model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    model_token_limit: int = 128000,
    rag: Any = None,
    retrieval: Any = None,
) -> dict[str, Any]:
    """Run ephemeral specialist trajectories from ``parent_leaf_id``, then merge.

    Each specialist CLI/builtin run ends when its shard is written. After the
    fan-out, only graph shards remain — no subagent sessions to resume.
    Downstream inclusion is path ∩ visibility only.

    Graph shape (DAG diamond)::

        parent_leaf_id (fork)
            ├── specialist_0
            ├── specialist_1
            └── … ──► join_leaf (parent_ids = all specialist leaves)

    Execution is sequential (SQLite graph must not race). ``fanout_id`` correlates
    harness events for this one-shot fan-out; it is not a lasting session id.
    """
    if not specialists:
        raise ValueError("specialists must be a non-empty list")

    graph, _state = load_graph(graph_id)
    if parent_leaf_id not in graph.shards:
        raise KeyError(f"parent_leaf_id {parent_leaf_id} not in graph {graph_id}")

    fanout_id = uuid.uuid4().hex
    harness_session = session_id or graph_id
    elog = get_event_log()
    elog.emit(
        "task_start",
        session_id=harness_session,
        step_id=f"subagent_fanout:{fanout_id}",
        payload={
            "task_id": fanout_id,
            "graph_id": graph_id,
            "current_leaf_id": parent_leaf_id,
            "label": "subagent_fanout",
            "ephemeral": True,
            "n_specialists": len(specialists),
        },
        policy=PolicyMeta(heuristic=True),
    )

    branches: list[dict[str, Any]] = []
    try:
        for i, spec in enumerate(specialists):
            if "task" not in spec:
                raise ValueError(f"specialists[{i}] missing required field 'task'")
            agent = spec.get("agent", "builtin")
            label = spec.get("label")
            sys_prompt = spec.get("system_prompt")
            mentions = spec.get("mentions")
            branch = spawn_subagent(
                graph_id,
                parent_leaf_id,
                spec["task"],
                agent,
                label=label,
                system_prompt=sys_prompt,
                mentions=mentions,
                provider=spec.get("provider", provider),
                model_id=spec.get("model_id", model_id),
                openai_model=spec.get("openai_model", openai_model),
                temperature=float(spec.get("temperature", temperature)),
                max_tokens=int(spec.get("max_tokens", max_tokens)),
                model_token_limit=int(spec.get("model_token_limit", model_token_limit)),
                rag=rag,
                retrieval=retrieval,
                session_id=harness_session,
                fanout_id=fanout_id,
                restore_leaf=True,
            )
            branches.append(branch)
    except Exception as exc:
        elog.emit(
            "task_stop",
            session_id=harness_session,
            step_id=f"subagent_fanout:{fanout_id}",
            payload={
                "task_id": fanout_id,
                "graph_id": graph_id,
                "current_leaf_id": parent_leaf_id,
                "label": "subagent_fanout",
                "ephemeral": True,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "n_completed": len(branches),
            },
            policy=PolicyMeta(heuristic=True),
        )
        raise

    join_info: dict[str, Any] | None = None
    if join:
        join_info = join_subagent_branches(
            graph_id,
            parent_leaf_id,
            [b["leaf_id"] for b in branches],
            title=join_title,
            activate=activate_join,
            join_kind=join_kind,
            user_draft=join_user_draft,
            session_id=harness_session,
            fanout_id=fanout_id,
        )
    else:
        _set_leaf(graph_id, parent_leaf_id)

    elog.emit(
        "task_stop",
        session_id=harness_session,
        step_id=f"subagent_fanout:{fanout_id}",
        payload={
            "task_id": fanout_id,
            "graph_id": graph_id,
            "current_leaf_id": parent_leaf_id,
            "label": "subagent_fanout",
            "ephemeral": True,
            "ok": True,
            "n_specialists": len(branches),
            "branch_leaf_ids": [b["leaf_id"] for b in branches],
            "join_leaf_id": None if join_info is None else join_info["join_leaf_id"],
        },
        policy=PolicyMeta(heuristic=True),
    )

    return {
        "fanout_id": fanout_id,
        "parent_leaf_id": parent_leaf_id,
        "branches": branches,
        "join": join_info,
        "ephemeral": True,
    }
