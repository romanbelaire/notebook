"""Claude-style budget ledger + token helpers (shared by strategies).

Pattern sources (borrow, don't invent):
  · Anthropic / Claude Tool Search — live vs deferred tool schemas
  · LangChain trim_messages (strategy=last, include_system, start_on=human)
  · OpenAI compact_threshold / Agents compaction session lifecycle
  · LlamaIndex token-budget postprocessors + TokenCountingHandler mindset
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Literal

BUILDER_REV = "2"

# Claude /context-style reserved headroom before hard OOM.
DEFAULT_AUTOCOMPACT_BUFFER = 10_000

_log = logging.getLogger("harness.context_builder")

CountFn = Callable[[list[dict[str, str]]], int]


@dataclass
class ToolSpec:
    """One tool schema competing for live pack seats."""

    tool_id: str
    schema: dict[str, Any]

    def schema_text(self) -> str:
        return json.dumps(self.schema, separators=(",", ":"), sort_keys=True)


@dataclass
class ContextLedger:
    """Bucket ledger logged on context_pack (see docs/context-builder.md)."""

    budget_total: int
    messages: int
    system_prompt: int
    tools_in_pack: int
    tools_deferred: int
    free_space: int
    autocompact_buffer: int
    skills: int
    mcp_server_instructions: int
    memory_files: int
    custom_agents: int
    last_compact_time: str | None
    auto_compact_threshold: int
    per_bucket_counts: dict[str, int] = field(default_factory=dict)
    count_skew: int = 0

    @property
    def used(self) -> int:
        return (
            self.system_prompt
            + self.tools_in_pack
            + self.mcp_server_instructions
            + self.skills
            + self.memory_files
            + self.custom_agents
            + self.messages
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PackPlan:
    """Final pack handed to complete_messages + log payload."""

    messages: list[dict[str, str]]
    tools_in_pack: list[ToolSpec]
    tools_deferred: list[ToolSpec]
    ledger: ContextLedger
    compacted: bool
    tokenizer_id: str
    builder_rev: str = BUILDER_REV
    strategy_trace: list[str] = field(default_factory=list)
    pipeline_name: str = "default"

    def tool_ids_in_pack(self) -> list[str]:
        return [t.tool_id for t in self.tools_in_pack]

    def tool_ids_deferred(self) -> list[str]:
        return [t.tool_id for t in self.tools_deferred]

    def to_log_payload(
        self,
        *,
        packed_keys: list[str],
        rank: dict[str, Any] | None,
        pack_mode: str,
    ) -> dict[str, Any]:
        ledger = self.ledger.to_dict()
        return {
            "packed_keys": packed_keys,
            "n_messages": len(self.messages),
            "rank": rank,
            "pack_mode": pack_mode,
            "budget_total": self.ledger.budget_total,
            "auto_compact_threshold": self.ledger.auto_compact_threshold,
            "last_compact_time": self.ledger.last_compact_time,
            "free_space": self.ledger.free_space,
            "autocompact_buffer": self.ledger.autocompact_buffer,
            "per_bucket_counts": self.ledger.per_bucket_counts,
            "tools_in_pack": self.tool_ids_in_pack(),
            "tools_deferred": self.tool_ids_deferred(),
            "compacted": self.compacted,
            "ledger": ledger,
            "strategy_trace": list(self.strategy_trace),
            "pipeline": self.pipeline_name,
            "policy": {
                "builder_rev": self.builder_rev,
                "tokenizer_id": self.tokenizer_id,
                "pipeline": self.pipeline_name,
            },
        }


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def split_system(
    messages: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    system: list[dict[str, str]] = []
    rest: list[dict[str, str]] = []
    for m in messages:
        if m["role"] == "system":
            system.append(m)
        else:
            rest.append(m)
    return system, rest


def messages_token_count(
    messages: list[dict[str, str]],
    count_messages: CountFn,
) -> int:
    if not messages:
        return 0
    return count_messages(messages)


def text_as_user_message_tokens(text: str, count_messages: CountFn) -> int:
    if not text:
        return 0
    return count_messages([{"role": "user", "content": text}])


def make_count_fn(
    provider: Literal["local", "openai"],
    model_id: str | None,
) -> tuple[CountFn, str]:
    """Return (count_fn, tokenizer_id). Fail loud via count_tokens deps.

    Lazy-import constellar.tokens to avoid circular import
    (constellar.__init__ → send → context_builder).
    """
    from app.constellar.tokens import count_tokens

    def count_fn(messages: list[dict[str, str]]) -> int:
        return count_tokens(messages, provider, model_id=model_id)

    if provider == "openai":
        tokenizer_id = "tiktoken:cl100k_base"
    elif provider == "local":
        if not model_id:
            raise ValueError("model_id required for provider=local tokenizer")
        tokenizer_id = f"hf:{model_id}"
    else:
        raise ValueError(f"Unknown provider: {provider}")
    return count_fn, tokenizer_id


def trim_messages_last(
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    count_messages: CountFn,
    include_system: bool = True,
    start_on: Literal["human", "user"] = "human",
) -> list[dict[str, str]]:
    """LangChain trim_messages pattern: keep system + trailing turns under max_tokens.

    strategy=last, include_system=True, start_on=human/user.
    Preserves tool-call adjacency by dropping whole trailing windows from the front
    of the non-system list (no mid-pair slice).
    """
    if max_tokens < 0:
        raise ValueError(f"max_tokens must be >= 0, got {max_tokens}")
    system, rest = split_system(messages)
    if not include_system:
        system = []

    start_role = "user" if start_on in ("human", "user") else start_on

    n = len(rest)
    for drop in range(0, n + 1):
        suffix = rest[drop:]
        if suffix and suffix[0]["role"] != start_role:
            continue
        candidate = system + suffix
        tokens = messages_token_count(candidate, count_messages)
        if tokens <= max_tokens:
            return candidate

    if system:
        sys_tokens = messages_token_count(system, count_messages)
        if sys_tokens <= max_tokens:
            return list(system)
    raise RuntimeError(
        f"trim_messages_last cannot fit messages under max_tokens={max_tokens} "
        f"(system_msgs={len(system)} rest={n})"
    )


def build_per_bucket_counts(
    *,
    system_prompt: int,
    tools_in_pack: int,
    tools_deferred: int,
    mcp_server_instructions: int,
    skills: int,
    memory_files: int,
    custom_agents: int,
    messages: int,
    free_space: int,
    autocompact_buffer: int,
) -> dict[str, int]:
    return {
        "system_prompt": system_prompt,
        "tools_in_pack": tools_in_pack,
        "tools_deferred": tools_deferred,
        "mcp_server_instructions": mcp_server_instructions,
        "skills": skills,
        "memory_files": memory_files,
        "custom_agents": custom_agents,
        "messages": messages,
        "free_space": free_space,
        "autocompact_buffer": autocompact_buffer,
    }


def ledger_from_parts(
    *,
    budget_total: int,
    autocompact_buffer: int,
    auto_compact_threshold: int,
    system_tokens: int,
    tools_in_pack_tokens: int,
    tools_deferred_tokens: int,
    mcp_tokens: int,
    skills_tokens: int,
    memory_tokens: int,
    agents_tokens: int,
    messages_tokens: int,
    last_compact_time: str | None,
) -> ContextLedger:
    used = (
        system_tokens
        + tools_in_pack_tokens
        + mcp_tokens
        + skills_tokens
        + memory_tokens
        + agents_tokens
        + messages_tokens
    )
    free_space = budget_total - used - autocompact_buffer
    skew = (used + free_space + autocompact_buffer) - budget_total
    if abs(skew) > 1:
        raise RuntimeError(
            f"budget equation broken: used({used}) + free_space({free_space}) + "
            f"autocompact_buffer({autocompact_buffer}) = {used + free_space + autocompact_buffer} "
            f"!= budget_total({budget_total}) skew={skew}"
        )
    if abs(skew) == 1:
        _log.warning("context_builder count_skew=%s (tokenizer off-by-one)", skew)

    counts = build_per_bucket_counts(
        system_prompt=system_tokens,
        tools_in_pack=tools_in_pack_tokens,
        tools_deferred=tools_deferred_tokens,
        mcp_server_instructions=mcp_tokens,
        skills=skills_tokens,
        memory_files=memory_tokens,
        custom_agents=agents_tokens,
        messages=messages_tokens,
        free_space=free_space,
        autocompact_buffer=autocompact_buffer,
    )
    return ContextLedger(
        budget_total=budget_total,
        messages=messages_tokens,
        system_prompt=system_tokens,
        tools_in_pack=tools_in_pack_tokens,
        tools_deferred=tools_deferred_tokens,
        free_space=free_space,
        autocompact_buffer=autocompact_buffer,
        skills=skills_tokens,
        mcp_server_instructions=mcp_tokens,
        memory_files=memory_tokens,
        custom_agents=agents_tokens,
        last_compact_time=last_compact_time,
        auto_compact_threshold=auto_compact_threshold,
        per_bucket_counts=counts,
        count_skew=skew,
    )


def count_tool_schemas(tools: list[ToolSpec], count_messages: CountFn) -> int:
    if not tools:
        return 0
    blob = "\n".join(t.schema_text() for t in tools)
    return text_as_user_message_tokens(blob, count_messages)


def catalog_from_claude_fetch_tools(
    raw: list[dict[str, Any]] | None = None,
) -> list[ToolSpec]:
    """Wrap CLAUDE_FETCH_TOOLS (or override) as ToolSpec list."""
    if raw is None:
        from app.tools.schemas import CLAUDE_FETCH_TOOLS

        raw = CLAUDE_FETCH_TOOLS
    out: list[ToolSpec] = []
    for item in raw:
        name = item["name"]
        out.append(ToolSpec(tool_id=name, schema=item))
    return out


# Backward-compat private aliases used by older import sites / tests.
_utc_now_iso = utc_now_iso
_split_system = split_system
_messages_token_count = messages_token_count
_text_as_user_message_tokens = text_as_user_message_tokens
_build_per_bucket_counts = build_per_bucket_counts
_ledger_from_parts = ledger_from_parts
_count_tool_schemas = count_tool_schemas
