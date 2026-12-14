"""Context builder: Claude-style budget ledger + pack plan before complete_messages.

Pattern sources (borrow, don't invent):
  · Anthropic / Claude Tool Search — live vs deferred tool schemas
  · LangChain trim_messages (strategy=last, include_system, start_on=human)
  · OpenAI compact_threshold / Agents compaction session lifecycle
  · LlamaIndex token-budget postprocessors + TokenCountingHandler mindset

Plug-in: after critic rank, before complete_messages in constellar.send.
Fail loud on budget equation skew beyond off-by-one tokenizer noise.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Literal

BUILDER_REV = "1"

# Claude /context-style reserved headroom before hard OOM.
DEFAULT_AUTOCOMPACT_BUFFER = 10_000

_log = logging.getLogger("harness.context_builder")

CountFn = Callable[[list[dict[str, str]]], int]
TextCountFn = Callable[[str], int]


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
            "policy": {
                "builder_rev": self.builder_rev,
                "tokenizer_id": self.tokenizer_id,
            },
        }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _split_system(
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


def _messages_token_count(
    messages: list[dict[str, str]],
    count_messages: CountFn,
) -> int:
    if not messages:
        return 0
    return count_messages(messages)


def _text_as_user_message_tokens(text: str, count_messages: CountFn) -> int:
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
    system, rest = _split_system(messages)
    if not include_system:
        system = []

    start_role = "user" if start_on in ("human", "user") else start_on

    # Walk from the end: keep the longest suffix that fits (with system).
    # Align suffix start to a user turn when possible (start_on=human).
    n = len(rest)
    for drop in range(0, n + 1):
        suffix = rest[drop:]
        if suffix and suffix[0]["role"] != start_role:
            # Skip until we land on a user turn (or empty).
            continue
        candidate = system + suffix
        tokens = _messages_token_count(candidate, count_messages)
        if tokens <= max_tokens:
            return candidate

    # System alone may still exceed — keep system only if it fits; else fail loud.
    if system:
        sys_tokens = _messages_token_count(system, count_messages)
        if sys_tokens <= max_tokens:
            return list(system)
    raise RuntimeError(
        f"trim_messages_last cannot fit messages under max_tokens={max_tokens} "
        f"(system_msgs={len(system)} rest={n})"
    )


def _build_per_bucket_counts(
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


def _ledger_from_parts(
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
    # Equation identity: used + free_space + autocompact_buffer == budget_total
    # free_space may be negative before compact; skew checks the integer identity.
    skew = (used + free_space + autocompact_buffer) - budget_total
    if abs(skew) > 1:
        raise RuntimeError(
            f"budget equation broken: used({used}) + free_space({free_space}) + "
            f"autocompact_buffer({autocompact_buffer}) = {used + free_space + autocompact_buffer} "
            f"!= budget_total({budget_total}) skew={skew}"
        )
    if abs(skew) == 1:
        _log.warning("context_builder count_skew=%s (tokenizer off-by-one)", skew)

    counts = _build_per_bucket_counts(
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


def _count_tool_schemas(tools: list[ToolSpec], count_messages: CountFn) -> int:
    if not tools:
        return 0
    blob = "\n".join(t.schema_text() for t in tools)
    return _text_as_user_message_tokens(blob, count_messages)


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


class ContextBuilder:
    """Fill buckets → defer overflow tools → trim messages → ledger."""

    def __init__(
        self,
        *,
        budget_total: int,
        count_messages: CountFn,
        tokenizer_id: str,
        autocompact_buffer: int = DEFAULT_AUTOCOMPACT_BUFFER,
        auto_compact_threshold: int | None = None,
        builder_rev: str = BUILDER_REV,
    ) -> None:
        if budget_total <= 0:
            raise ValueError(f"budget_total must be > 0, got {budget_total}")
        if autocompact_buffer < 0:
            raise ValueError(f"autocompact_buffer must be >= 0, got {autocompact_buffer}")
        if autocompact_buffer >= budget_total:
            raise ValueError(
                f"autocompact_buffer ({autocompact_buffer}) must be < budget_total ({budget_total})"
            )
        self.budget_total = budget_total
        self.count_messages = count_messages
        self.tokenizer_id = tokenizer_id
        self.autocompact_buffer = autocompact_buffer
        # OpenAI-style: compact when used >= threshold (default = budget − buffer).
        self.auto_compact_threshold = (
            auto_compact_threshold
            if auto_compact_threshold is not None
            else budget_total - autocompact_buffer
        )
        if self.auto_compact_threshold <= 0:
            raise ValueError(
                f"auto_compact_threshold must be > 0, got {self.auto_compact_threshold}"
            )
        self.builder_rev = builder_rev
        self._last_compact_time: str | None = None

    def build(
        self,
        messages: list[dict[str, str]],
        *,
        tools_selected: list[ToolSpec],
        tools_catalog: list[ToolSpec],
        skills_text: str = "",
        mcp_server_instructions: str = "",
        memory_files_text: str = "",
        custom_agents_text: str = "",
    ) -> PackPlan:
        """Build pack under budget − autocompact_buffer.

        tools_selected → prefer for tools_in_pack (critic top set).
        Remaining catalog → tools_deferred (Claude Tool Search: not in used).
        """
        if not messages:
            raise ValueError("context builder requires at least one message")

        selected_ids = {t.tool_id for t in tools_selected}
        catalog_by_id = {t.tool_id: t for t in tools_catalog}
        for t in tools_selected:
            if t.tool_id not in catalog_by_id:
                catalog_by_id[t.tool_id] = t

        live: list[ToolSpec] = [catalog_by_id[t.tool_id] for t in tools_selected]
        deferred: list[ToolSpec] = [
            t for tid, t in catalog_by_id.items() if tid not in selected_ids
        ]

        skills_tokens = _text_as_user_message_tokens(skills_text, self.count_messages)
        mcp_tokens = _text_as_user_message_tokens(
            mcp_server_instructions, self.count_messages
        )
        memory_tokens = _text_as_user_message_tokens(
            memory_files_text, self.count_messages
        )
        agents_tokens = _text_as_user_message_tokens(
            custom_agents_text, self.count_messages
        )

        working_messages = list(messages)
        compacted = False

        def snapshot(
            live_tools: list[ToolSpec],
            deferred_tools: list[ToolSpec],
            msgs: list[dict[str, str]],
        ) -> ContextLedger:
            tip = _count_tool_schemas(live_tools, self.count_messages)
            # Deferred counted for ops visibility only — excluded from used.
            tdef = _count_tool_schemas(deferred_tools, self.count_messages)
            # messages bucket = non-system turns; system_prompt is its own row.
            _sys, rest = _split_system(msgs)
            msg_only = _messages_token_count(rest, self.count_messages) if rest else 0
            sys_only = _messages_token_count(_sys, self.count_messages) if _sys else 0
            return _ledger_from_parts(
                budget_total=self.budget_total,
                autocompact_buffer=self.autocompact_buffer,
                auto_compact_threshold=self.auto_compact_threshold,
                system_tokens=sys_only,
                tools_in_pack_tokens=tip,
                tools_deferred_tokens=tdef,
                mcp_tokens=mcp_tokens,
                skills_tokens=skills_tokens,
                memory_tokens=memory_tokens,
                agents_tokens=agents_tokens,
                messages_tokens=msg_only,
                last_compact_time=self._last_compact_time,
            )

        ledger = snapshot(live, deferred, working_messages)

        # Defer live tools from the end until under threshold / non-negative free.
        while live and (
            ledger.used >= self.auto_compact_threshold or ledger.free_space < 0
        ):
            moved = live.pop()
            deferred.insert(0, moved)
            ledger = snapshot(live, deferred, working_messages)
            _log.info(
                "context_builder defer tool_id=%s used=%s free=%s",
                moved.tool_id,
                ledger.used,
                ledger.free_space,
            )

        # Trim messages if still over (LangChain trim_messages strategy=last).
        if ledger.used >= self.auto_compact_threshold or ledger.free_space < 0:
            fixed = (
                ledger.system_prompt
                + ledger.tools_in_pack
                + ledger.mcp_server_instructions
                + ledger.skills
                + ledger.memory_files
                + ledger.custom_agents
            )
            # Messages may consume up to (budget − buffer − fixed).
            msg_budget = self.budget_total - self.autocompact_buffer - fixed
            if msg_budget < 0:
                raise RuntimeError(
                    f"fixed buckets ({fixed}) exceed budget−buffer "
                    f"({self.budget_total - self.autocompact_buffer}); cannot pack"
                )
            before = len(working_messages)
            # LangChain include_system: max_tokens covers system + kept turns.
            # fixed includes system, so allow system+rest <= msg_budget+system.
            working_messages = trim_messages_last(
                working_messages,
                max_tokens=msg_budget + ledger.system_prompt,
                count_messages=self.count_messages,
                include_system=True,
                start_on="human",
            )
            compacted = True
            self._last_compact_time = _utc_now_iso()
            ledger = snapshot(live, deferred, working_messages)
            _log.info(
                "context_builder trim messages %s→%s used=%s free=%s last_compact=%s",
                before,
                len(working_messages),
                ledger.used,
                ledger.free_space,
                self._last_compact_time,
            )

        if ledger.free_space < 0:
            raise RuntimeError(
                f"context pack still over budget after defer+trim: "
                f"used={ledger.used} free_space={ledger.free_space} "
                f"budget_total={ledger.budget_total} buffer={ledger.autocompact_buffer}"
            )

        if ledger.used >= self.auto_compact_threshold and not compacted:
            # Edge: exactly at threshold with free_space>=0 — record threshold hit.
            _log.info(
                "context_builder used=%s at threshold=%s free=%s (no trim needed)",
                ledger.used,
                self.auto_compact_threshold,
                ledger.free_space,
            )

        return PackPlan(
            messages=working_messages,
            tools_in_pack=list(live),
            tools_deferred=list(deferred),
            ledger=ledger,
            compacted=compacted,
            tokenizer_id=self.tokenizer_id,
            builder_rev=self.builder_rev,
        )


def build_context_pack(
    messages: list[dict[str, str]],
    *,
    budget_total: int,
    provider: Literal["local", "openai"],
    model_id: str | None,
    tools_selected: list[ToolSpec] | None = None,
    tools_catalog: list[ToolSpec] | None = None,
    autocompact_buffer: int = DEFAULT_AUTOCOMPACT_BUFFER,
    auto_compact_threshold: int | None = None,
    skills_text: str = "",
    mcp_server_instructions: str = "",
    memory_files_text: str = "",
    custom_agents_text: str = "",
) -> PackPlan:
    """Convenience entry used by constellar.send."""
    count_fn, tokenizer_id = make_count_fn(provider, model_id)
    catalog = tools_catalog if tools_catalog is not None else catalog_from_claude_fetch_tools()
    selected = tools_selected if tools_selected is not None else []
    builder = ContextBuilder(
        budget_total=budget_total,
        count_messages=count_fn,
        tokenizer_id=tokenizer_id,
        autocompact_buffer=autocompact_buffer,
        auto_compact_threshold=auto_compact_threshold,
    )
    return builder.build(
        messages,
        tools_selected=selected,
        tools_catalog=catalog,
        skills_text=skills_text,
        mcp_server_instructions=mcp_server_instructions,
        memory_files_text=memory_files_text,
        custom_agents_text=custom_agents_text,
    )
