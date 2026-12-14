"""Harness event envelope + event type vocabulary.

Bias: log as much as possible. Large blobs should be content-addressed refs
(payload carries digests / paths), not dumped inline when oversized.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "1"

EVENT_TYPES = (
    "env_state",
    "harness_element",
    "tool_set_candidate",
    "critic_score",
    "context_pack",
    "llm_request",
    "llm_response",
    "tool_call",
    "tool_result",
    "tool_create_proposal",
    "task_start",
    "task_stop",
    "example_label",
    "train_job",
)


@dataclass
class PolicyMeta:
    critic_ckpt: str | None = None
    heuristic: bool = True
    allowlist_rev: str | None = None
    builder_rev: str | None = None
    tokenizer_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HarnessEvent:
    event_id: str
    ts: float
    session_id: str
    step_id: str
    event_type: str
    schema_version: str
    payload: dict[str, Any]
    policy: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_event(
    event_type: str,
    *,
    session_id: str,
    step_id: str,
    payload: dict[str, Any],
    policy: PolicyMeta | dict[str, Any] | None = None,
    event_id: str | None = None,
    ts: float | None = None,
) -> HarnessEvent:
    if event_type not in EVENT_TYPES:
        raise ValueError(f"Unknown harness event_type: {event_type!r}")
    if isinstance(policy, PolicyMeta):
        policy_dict = policy.to_dict()
    elif policy is None:
        policy_dict = PolicyMeta().to_dict()
    else:
        policy_dict = policy
    return HarnessEvent(
        event_id=event_id or uuid.uuid4().hex,
        ts=time.time() if ts is None else ts,
        session_id=session_id,
        step_id=step_id,
        event_type=event_type,
        schema_version=SCHEMA_VERSION,
        payload=payload,
        policy=policy_dict,
    )
