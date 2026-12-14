"""LLM tool-set creation: allowlist → sandbox → register.

Architecture (§6 Safety for tool creation):
  propose → allowlist → sandbox → register → eligible for tool sets
Rejected proposals are still logged as ``tool_create_proposal``.
Non-allowlisted tools never pack for live use.

Sandbox pattern (stdlib-only, QDash / Promptise-style):
  · AST walk rejects bad imports, forbidden calls, dunder access
  · Restricted builtins (no open/eval/exec/__import__)
  · Module allowlist for pure compute
  · Timed probe of ``run(tool_input) -> str``
CPU-only; fail loud.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import asdict, dataclass, field
from typing import Any

from app.harness.event_log import EventLog, get_event_log
from app.harness.schema import PolicyMeta

ALLOWLIST_REV = "1"

# Create-name gate: explicit entries and/or research prefixes.
CREATE_NAME_PREFIXES: tuple[str, ...] = ("custom_", "sandbox_")
CREATE_NAME_ALLOWLIST: frozenset[str] = frozenset()

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,63}$")

ALLOWED_MODULES: frozenset[str] = frozenset(
    {
        "math",
        "json",
        "re",
        "collections",
        "itertools",
        "functools",
        "operator",
        "string",
        "decimal",
        "fractions",
        "statistics",
        "datetime",
        "typing",
    }
)

FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "memoryview",
        "help",
        "exit",
        "quit",
    }
)

FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__globals__",
        "__code__",
        "__builtins__",
        "__loader__",
        "__import__",
        "__dict__",
        "__class__",
    }
)

SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "format": format,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "RuntimeError": RuntimeError,
    "StopIteration": StopIteration,
}

PROBE_TIMEOUT_SEC = 2.0
DEFAULT_REGISTRY_PATH = os.path.join("db", "harness_tools.json")

_registry: ToolRegistry | None = None


@dataclass
class ToolProposal:
    name: str
    description: str
    input_schema: dict[str, Any]
    source: str
    session_id: str
    step_id: str | None = None
    probe_input: dict[str, Any] | None = None

    def source_digest(self) -> str:
        return hashlib.sha256(self.source.encode("utf-8")).hexdigest()


@dataclass
class SandboxReport:
    ast_ok: bool
    probe_ok: bool | None = None
    error: str | None = None
    probe_result_chars: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProposalOutcome:
    name: str
    description: str
    source_digest: str
    allowlist_ok: bool
    sandbox_ok: bool | None
    registered: bool
    rejection_reason: str | None
    allowlist_rev: str
    sandbox: SandboxReport | None = None
    event_id: str | None = None
    tool_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


@dataclass
class RegisteredTool:
    tool_id: str
    name: str
    description: str
    input_schema: dict[str, Any]
    source: str
    source_digest: str
    registered_at: float
    allowlist_rev: str
    schema: dict[str, Any] = field(default_factory=dict)

    def to_claude_schema(self) -> dict[str, Any]:
        if self.schema:
            return dict(self.schema)
        return {
            "name": self.name,
            "description": self.description,
            "strict": True,
            "input_schema": self.input_schema,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def builtin_tool_names() -> frozenset[str]:
    from app.tools.schemas import CLAUDE_FETCH_TOOLS

    return frozenset(t["name"] for t in CLAUDE_FETCH_TOOLS)


def create_name_allowed(name: str) -> bool:
    """True when a proposed name may enter the create pipeline."""
    if not NAME_RE.match(name):
        return False
    if name in builtin_tool_names():
        return False
    if name in CREATE_NAME_ALLOWLIST:
        return True
    return any(name.startswith(p) for p in CREATE_NAME_PREFIXES)


def pack_name_allowed(name: str, registered_names: set[str] | frozenset[str]) -> bool:
    """Live pack gate: builtins ∪ successfully registered customs only."""
    if name in builtin_tool_names():
        return True
    return name in registered_names


def _is_forbidden_name(name: str) -> bool:
    if name in FORBIDDEN_NAMES:
        return True
    if name.startswith("__") and name.endswith("__"):
        return True
    return False


def validate_tool_ast(source: str) -> None:
    """Fail loud on AST policy violations. Does not execute code."""
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"tool source SyntaxError: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in ALLOWED_MODULES:
                    raise ValueError(f"import not on module allowlist: {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            if node.module is None:
                raise ValueError("relative import not allowed in tool source")
            root = node.module.split(".", 1)[0]
            if root not in ALLOWED_MODULES:
                raise ValueError(f"import not on module allowlist: {node.module!r}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                raise ValueError(f"forbidden call: {node.func.id}()")
        elif isinstance(node, ast.Name):
            if _is_forbidden_name(node.id):
                raise ValueError(f"forbidden name: {node.id!r}")
        elif isinstance(node, ast.Attribute):
            if _is_forbidden_name(node.attr):
                raise ValueError(f"forbidden attribute: {node.attr!r}")
        elif isinstance(node, (ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await)):
            raise ValueError("async constructs not allowed in tool source")

    has_run = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run":
            has_run = True
            break
    if not has_run:
        raise ValueError("tool source must define top-level function run(tool_input)")


def _restricted_import(name: str, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
    root = name.split(".", 1)[0]
    if root not in ALLOWED_MODULES:
        raise ImportError(f"import not on module allowlist: {name!r}")
    return __import__(name, globals, locals, fromlist, level)


def _build_sandbox_globals() -> dict[str, Any]:
    builtins = dict(SAFE_BUILTINS)
    builtins["__import__"] = _restricted_import
    return {"__builtins__": builtins}


def run_sandbox_probe(
    source: str,
    probe_input: dict[str, Any] | None = None,
    *,
    timeout_sec: float = PROBE_TIMEOUT_SEC,
) -> str:
    """Compile + exec under restricted builtins; call run(probe_input). Fail loud."""
    validate_tool_ast(source)
    # Single namespace so imports bind where run()'s __globals__ looks them up.
    ns = _build_sandbox_globals()
    compiled = compile(source, "<tool_sandbox>", "exec")
    exec(compiled, ns, ns)  # noqa: S102 — intentional sandbox exec
    if "run" not in ns:
        raise ValueError("tool source must bind run after exec")
    run_fn = ns["run"]
    if not callable(run_fn):
        raise TypeError("run must be callable")
    args = probe_input if probe_input is not None else {}

    def _call() -> Any:
        return run_fn(args)

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_call)
        try:
            result = fut.result(timeout=timeout_sec)
        except FuturesTimeout as exc:
            raise TimeoutError(
                f"sandbox probe exceeded {timeout_sec}s"
            ) from exc
    if not isinstance(result, str):
        raise TypeError(f"run() must return str, got {type(result).__name__}")
    return result


def check_create_allowlist(proposal: ToolProposal) -> str | None:
    """Return rejection reason, or None if create-allowlist passes."""
    if not proposal.name or not proposal.name.strip():
        return "empty tool name"
    if not NAME_RE.match(proposal.name):
        return f"name must match {NAME_RE.pattern}, got {proposal.name!r}"
    if proposal.name in builtin_tool_names():
        return f"name collides with builtin tool: {proposal.name!r}"
    if not create_name_allowed(proposal.name):
        return (
            f"name not on create allowlist (rev={ALLOWLIST_REV}): "
            f"need prefix in {CREATE_NAME_PREFIXES} or explicit entry"
        )
    if not proposal.description or not proposal.description.strip():
        return "empty description"
    if not isinstance(proposal.input_schema, dict):
        return "input_schema must be a dict"
    if proposal.input_schema.get("type") != "object":
        return "input_schema.type must be 'object'"
    if not proposal.source or not proposal.source.strip():
        return "empty source"
    return None


class ToolRegistry:
    """Persist registered custom tools; gate pack eligibility; log every proposal."""

    def __init__(
        self,
        path: str = DEFAULT_REGISTRY_PATH,
        event_log: EventLog | None = None,
    ) -> None:
        self.path = path
        self._log = event_log if event_log is not None else get_event_log()
        self._tools: dict[str, RegisteredTool] = {}
        self._load()

    def _load(self) -> None:
        if not os.path.isfile(self.path):
            return
        with open(self.path, encoding="utf-8") as f:
            raw = json.load(f)
        tools = raw["tools"]
        for item in tools:
            tool = RegisteredTool(**item)
            self._tools[tool.name] = tool

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        payload = {
            "allowlist_rev": ALLOWLIST_REV,
            "tools": [t.to_dict() for t in self._tools.values()],
        }
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp, self.path)

    @property
    def allowlist_rev(self) -> str:
        return ALLOWLIST_REV

    def registered_names(self) -> set[str]:
        return set(self._tools)

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def list_registered(self) -> list[RegisteredTool]:
        return [self._tools[n] for n in sorted(self._tools)]

    def is_pack_allowed(self, name: str) -> bool:
        return pack_name_allowed(name, self.registered_names())

    def assert_packable(self, names: list[str]) -> None:
        bad = [n for n in names if not self.is_pack_allowed(n)]
        if bad:
            raise ValueError(
                f"refusing to pack non-allowlisted tools (rev={ALLOWLIST_REV}): {bad}"
            )

    def packable_schemas(self) -> list[dict[str, Any]]:
        """Catalog for context pack: builtins + registered customs only."""
        from app.tools.schemas import CLAUDE_FETCH_TOOLS

        out = [dict(t) for t in CLAUDE_FETCH_TOOLS]
        for tool in sorted(self._tools.values(), key=lambda t: t.name):
            out.append(tool.to_claude_schema())
        return out

    def packable_names(self) -> list[str]:
        return [t["name"] for t in self.packable_schemas()]

    def propose(self, proposal: ToolProposal) -> ProposalOutcome:
        """Allowlist → sandbox → register. Always emit tool_create_proposal."""
        step_id = proposal.step_id or f"tool_create:{uuid.uuid4().hex}"
        digest = proposal.source_digest()
        policy = PolicyMeta(heuristic=True, allowlist_rev=ALLOWLIST_REV)

        reject = check_create_allowlist(proposal)
        if reject is not None:
            outcome = ProposalOutcome(
                name=proposal.name,
                description=proposal.description,
                source_digest=digest,
                allowlist_ok=False,
                sandbox_ok=None,
                registered=False,
                rejection_reason=reject,
                allowlist_rev=ALLOWLIST_REV,
                sandbox=None,
            )
            event = self._log.emit(
                "tool_create_proposal",
                session_id=proposal.session_id,
                step_id=step_id,
                payload=outcome.to_dict(),
                policy=policy,
            )
            outcome.event_id = event.event_id
            return outcome

        sandbox_report = SandboxReport(ast_ok=False)
        try:
            validate_tool_ast(proposal.source)
            sandbox_report.ast_ok = True
            result = run_sandbox_probe(proposal.source, proposal.probe_input)
            sandbox_report.probe_ok = True
            sandbox_report.probe_result_chars = len(result)
        except Exception as exc:
            sandbox_report.probe_ok = False if sandbox_report.ast_ok else None
            sandbox_report.error = f"{type(exc).__name__}: {exc}"
            outcome = ProposalOutcome(
                name=proposal.name,
                description=proposal.description,
                source_digest=digest,
                allowlist_ok=True,
                sandbox_ok=False,
                registered=False,
                rejection_reason=sandbox_report.error,
                allowlist_rev=ALLOWLIST_REV,
                sandbox=sandbox_report,
            )
            event = self._log.emit(
                "tool_create_proposal",
                session_id=proposal.session_id,
                step_id=step_id,
                payload=outcome.to_dict(),
                policy=policy,
            )
            outcome.event_id = event.event_id
            return outcome

        if proposal.name in self._tools:
            existing = self._tools[proposal.name]
            if existing.source_digest != digest:
                raise ValueError(
                    f"tool {proposal.name!r} already registered with different source "
                    f"(existing={existing.source_digest[:12]}… new={digest[:12]}…)"
                )
            outcome = ProposalOutcome(
                name=proposal.name,
                description=proposal.description,
                source_digest=digest,
                allowlist_ok=True,
                sandbox_ok=True,
                registered=True,
                rejection_reason=None,
                allowlist_rev=ALLOWLIST_REV,
                sandbox=sandbox_report,
                tool_id=existing.tool_id,
            )
            event = self._log.emit(
                "tool_create_proposal",
                session_id=proposal.session_id,
                step_id=step_id,
                payload={**outcome.to_dict(), "idempotent": True},
                policy=policy,
            )
            outcome.event_id = event.event_id
            return outcome

        tool_id = uuid.uuid4().hex
        registered = RegisteredTool(
            tool_id=tool_id,
            name=proposal.name,
            description=proposal.description,
            input_schema=proposal.input_schema,
            source=proposal.source,
            source_digest=digest,
            registered_at=time.time(),
            allowlist_rev=ALLOWLIST_REV,
            schema={
                "name": proposal.name,
                "description": proposal.description,
                "strict": True,
                "input_schema": proposal.input_schema,
            },
        )
        self._tools[proposal.name] = registered
        self._save()

        outcome = ProposalOutcome(
            name=proposal.name,
            description=proposal.description,
            source_digest=digest,
            allowlist_ok=True,
            sandbox_ok=True,
            registered=True,
            rejection_reason=None,
            allowlist_rev=ALLOWLIST_REV,
            sandbox=sandbox_report,
            tool_id=tool_id,
        )
        event = self._log.emit(
            "tool_create_proposal",
            session_id=proposal.session_id,
            step_id=step_id,
            payload=outcome.to_dict(),
            policy=policy,
        )
        outcome.event_id = event.event_id
        return outcome


def get_tool_registry() -> ToolRegistry:
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry


def reset_tool_registry_for_tests() -> None:
    """Drop process singleton (tests / smoke only)."""
    global _registry
    _registry = None
