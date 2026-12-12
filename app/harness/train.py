"""Overnight / low-GPU critic train skeleton.

Replay harness event log + task rewards/labels → fit V(s, tool_set) MLP
→ write checkpoint. Runtime loads ckpt via get_critic / reload_critic.

CPU-only. Deterministic termination. Fail loud. No GPU.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import uuid
from dataclasses import dataclass
from typing import Any

from app.harness.critic import (
    DEFAULT_CHECKPOINT_PATH,
    MiniLlmMlpCritic,
    MlpValueHead,
    ToolSetCandidate,
    reload_critic,
)
from app.harness.event_log import EventLog, get_event_log
from app.harness.schema import PolicyMeta

# Force CPU path; never import torch / CUDA for this job.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


@dataclass
class TrainExample:
    session_id: str
    step_id: str
    state_text: str
    tool_set: ToolSetCandidate
    target: float
    source: str  # task_stop | example_label


@dataclass
class TrainResult:
    checkpoint_path: str
    n_events: int
    n_examples: int
    n_epochs: int
    final_mse: float
    seed: int
    ts_min: float | None
    ts_max: float | None
    job_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_path": self.checkpoint_path,
            "n_events": self.n_events,
            "n_examples": self.n_examples,
            "n_epochs": self.n_epochs,
            "final_mse": self.final_mse,
            "seed": self.seed,
            "ts_min": self.ts_min,
            "ts_max": self.ts_max,
            "job_id": self.job_id,
        }


_LABEL_REWARD = {
    "good": 1.0,
    "positive": 1.0,
    "pos": 1.0,
    "yes": 1.0,
    "bad": 0.0,
    "negative": 0.0,
    "neg": 0.0,
    "no": 0.0,
}


def reward_from_stop_payload(payload: dict[str, Any]) -> float:
    """Map task_stop reward/label → scalar target. Fail loud if neither usable."""
    if payload.get("reward") is not None:
        return float(payload["reward"])
    label = payload.get("label")
    if label is None:
        raise ValueError(
            f"task_stop missing reward and label: task_id={payload.get('task_id')}"
        )
    key = str(label).strip().lower()
    if key not in _LABEL_REWARD:
        raise ValueError(
            f"unrecognized task_stop label {label!r}; pass numeric reward or known label"
        )
    return _LABEL_REWARD[key]


def reward_from_example_label(payload: dict[str, Any]) -> float:
    if payload.get("reward") is not None:
        return float(payload["reward"])
    label = payload.get("label")
    if label is None:
        raise ValueError("example_label missing reward and label")
    key = str(label).strip().lower()
    if key not in _LABEL_REWARD:
        raise ValueError(f"unrecognized example_label {label!r}")
    return _LABEL_REWARD[key]


def _candidate_from_payload(payload: dict[str, Any]) -> ToolSetCandidate:
    return ToolSetCandidate(
        set_id=payload["set_id"],
        tools=list(payload.get("tools") or []),
        provenance=payload.get("provenance") or "unknown",
        context_keys=list(payload.get("context_keys") or []),
        meta=dict(payload.get("meta") or {}),
    )


def _state_text_from_env(payload: dict[str, Any]) -> str:
    draft = payload.get("user_draft") or ""
    shard_ids = payload.get("compiled_shard_ids") or []
    parts = [draft]
    if shard_ids:
        parts.append("shards:" + ",".join(shard_ids))
    text = "\n".join(p for p in parts if p)
    if not text.strip():
        raise ValueError("env_state produced empty state_text")
    return text


def build_examples(events: list[dict[str, Any]]) -> list[TrainExample]:
    """Credit task_stop reward over intervening steps; honor example_label too.

    Per step, preferred action = tool_set_candidate matching context_pack.rank.top_set_id,
    else the rank-0 critic_score's set among candidates for that step.
    """
    by_session: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        by_session.setdefault(ev["session_id"], []).append(ev)

    examples: list[TrainExample] = []
    for session_id, sess_events in by_session.items():
        open_task: dict[str, Any] | None = None
        # step_id -> accumulators
        steps: dict[str, dict[str, Any]] = {}

        def step_bucket(step_id: str) -> dict[str, Any]:
            if step_id not in steps:
                steps[step_id] = {
                    "env": None,
                    "candidates": {},
                    "scores": [],
                    "pack": None,
                }
            return steps[step_id]

        for ev in sess_events:
            et = ev["event_type"]
            payload = ev["payload"]
            step_id = ev["step_id"]

            if et == "task_start":
                if open_task is not None:
                    raise RuntimeError(
                        f"nested/overlapping task_start in session={session_id}: "
                        f"open={open_task.get('task_id')} new={payload.get('task_id')}"
                    )
                open_task = {
                    "task_id": payload["task_id"],
                    "started_at": ev["ts"],
                    "step_ids": [],
                }
                continue

            if et == "task_stop":
                if open_task is None:
                    raise RuntimeError(
                        f"task_stop without open task in session={session_id}"
                    )
                target = reward_from_stop_payload(payload)
                for sid in open_task["step_ids"]:
                    bucket = steps.get(sid)
                    if bucket is None or bucket["env"] is None:
                        continue
                    tool_set = _pick_action(bucket)
                    if tool_set is None:
                        continue
                    examples.append(
                        TrainExample(
                            session_id=session_id,
                            step_id=sid,
                            state_text=_state_text_from_env(bucket["env"]),
                            tool_set=tool_set,
                            target=target,
                            source="task_stop",
                        )
                    )
                open_task = None
                continue

            if et == "example_label":
                target = reward_from_example_label(payload)
                labeled_step = payload.get("step_id") or step_id
                bucket = steps.get(labeled_step)
                if bucket is None or bucket["env"] is None:
                    raise ValueError(
                        f"example_label references unknown/incomplete step_id={labeled_step}"
                    )
                tool_set = _pick_action(bucket)
                if tool_set is None:
                    raise ValueError(
                        f"example_label step_id={labeled_step} has no tool_set action"
                    )
                examples.append(
                    TrainExample(
                        session_id=session_id,
                        step_id=labeled_step,
                        state_text=_state_text_from_env(bucket["env"]),
                        tool_set=tool_set,
                        target=target,
                        source="example_label",
                    )
                )
                continue

            # Only credit steps that fall inside an open task window.
            if open_task is not None and not step_id.startswith("task:"):
                if step_id not in open_task["step_ids"]:
                    open_task["step_ids"].append(step_id)

            if et == "env_state":
                step_bucket(step_id)["env"] = payload
            elif et == "tool_set_candidate":
                cand = _candidate_from_payload(payload)
                step_bucket(step_id)["candidates"][cand.set_id] = cand
            elif et == "critic_score":
                step_bucket(step_id)["scores"].append(payload)
            elif et == "context_pack":
                step_bucket(step_id)["pack"] = payload

        if open_task is not None:
            raise RuntimeError(
                f"session={session_id} still has open task_id={open_task['task_id']} "
                "at end of window; refuse to train on incomplete episodes"
            )

    return examples


def _pick_action(bucket: dict[str, Any]) -> ToolSetCandidate | None:
    candidates: dict[str, ToolSetCandidate] = bucket["candidates"]
    pack = bucket["pack"]
    if pack is not None:
        rank = pack.get("rank") or {}
        top_id = rank.get("top_set_id")
        if top_id and top_id in candidates:
            return candidates[top_id]
    scores = bucket["scores"]
    if scores:
        best = min(scores, key=lambda s: s["rank"] if s.get("rank", -1) >= 0 else 10**9)
        sid = best["set_id"]
        if sid in candidates:
            return candidates[sid]
    if len(candidates) == 1:
        return next(iter(candidates.values()))
    return None


def fit_critic(
    examples: list[TrainExample],
    *,
    epochs: int,
    lr: float,
    seed: int,
) -> tuple[MiniLlmMlpCritic, float]:
    """Fit MLP value head with frozen HashMiniEncoder. CPU SGD. Fail loud."""
    if not examples:
        raise ValueError("fit_critic requires at least one training example")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    critic = MiniLlmMlpCritic(mlp=MlpValueHead(seed=seed), encoder_kind="hash")
    # Train path scores MLP only (cold_start off) while fitting toward targets.
    critic.cold_start = False
    final_mse = 0.0
    n = len(examples)
    for _epoch in range(epochs):
        total = 0.0
        # Deterministic order: stable by (session, step, set_id)
        ordered = sorted(
            examples, key=lambda e: (e.session_id, e.step_id, e.tool_set.set_id)
        )
        for ex in ordered:
            emb = critic.encode_pair(ex.state_text, ex.tool_set)
            loss = critic.mlp.sgd_step(emb, ex.target, lr)
            total += loss
        final_mse = total / n
    return critic, final_mse


def run_train_job(
    *,
    event_log: EventLog | None = None,
    checkpoint_path: str = DEFAULT_CHECKPOINT_PATH,
    ts_min: float | None = None,
    ts_max: float | None = None,
    session_id: str | None = None,
    epochs: int = 40,
    lr: float = 0.05,
    seed: int = 0,
    limit: int = 100_000,
    reload_runtime: bool = False,
) -> TrainResult:
    """Replay window → fit V → write ckpt → optional idle reload. Emits train_job."""
    job_id = uuid.uuid4().hex
    started = time.time()
    elog = event_log if event_log is not None else get_event_log()
    events = elog.list_window(
        ts_min=ts_min, ts_max=ts_max, session_id=session_id, limit=limit
    )
    if not events:
        raise RuntimeError(
            "no harness events in train window "
            f"(ts_min={ts_min}, ts_max={ts_max}, session_id={session_id})"
        )
    examples = build_examples(events)
    if not examples:
        raise RuntimeError(
            "no labeled (s, tool_set, reward) examples in window; "
            "need task_stop with reward/label covering steps that logged "
            "env_state + tool_set_candidate (+ pack/score)"
        )

    critic, final_mse = fit_critic(examples, epochs=epochs, lr=lr, seed=seed)
    meta = {
        "job_id": job_id,
        "n_examples": len(examples),
        "n_events": len(events),
        "epochs": epochs,
        "lr": lr,
        "seed": seed,
        "final_mse": final_mse,
        "ts_min": ts_min,
        "ts_max": ts_max,
        "session_id": session_id,
        "trained_at": time.time(),
    }
    critic.save_checkpoint(checkpoint_path, meta=meta)

    result = TrainResult(
        checkpoint_path=checkpoint_path,
        n_events=len(events),
        n_examples=len(examples),
        n_epochs=epochs,
        final_mse=final_mse,
        seed=seed,
        ts_min=ts_min,
        ts_max=ts_max,
        job_id=job_id,
    )
    elog.emit(
        "train_job",
        session_id=session_id or "train",
        step_id=f"train:{job_id}",
        payload={
            **result.to_dict(),
            "started_at": started,
            "finished_at": time.time(),
            "lr": lr,
            "reload_runtime": reload_runtime,
        },
        policy=PolicyMeta(critic_ckpt=checkpoint_path, heuristic=False),
    )
    if reload_runtime:
        reload_critic(checkpoint_path)
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Overnight Smart Harness critic train (CPU-only, deterministic)."
    )
    p.add_argument("--db", default=None, help="harness_events.db path (default: EventLog default)")
    p.add_argument(
        "--out",
        default=DEFAULT_CHECKPOINT_PATH,
        help=f"checkpoint path (default: {DEFAULT_CHECKPOINT_PATH})",
    )
    p.add_argument("--ts-min", type=float, default=None)
    p.add_argument("--ts-max", type=float, default=None)
    p.add_argument("--session-id", default=None)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=100_000)
    p.add_argument(
        "--reload-runtime",
        action="store_true",
        help="swap process critic singleton after write (idle boundary)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    elog = EventLog(args.db) if args.db else get_event_log()
    result = run_train_job(
        event_log=elog,
        checkpoint_path=args.out,
        ts_min=args.ts_min,
        ts_max=args.ts_max,
        session_id=args.session_id,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        limit=args.limit,
        reload_runtime=args.reload_runtime,
    )
    print(
        "train_ok"
        f" job_id={result.job_id}"
        f" examples={result.n_examples}"
        f" epochs={result.n_epochs}"
        f" mse={result.final_mse:.6f}"
        f" ckpt={result.checkpoint_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
