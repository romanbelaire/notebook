"""Flat task_start / task_stop marks. One open task per graph (marked stream)."""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any

from app.harness.event_log import EventLog, get_event_log
from app.harness.schema import PolicyMeta

_store: TaskMarkStore | None = None


@dataclass
class OpenTask:
    task_id: str
    graph_id: str
    current_leaf_id: str
    started_at: float
    label: str | None = None


class TaskMarkStore:
    """In-process open-task registry + event-log emission. Fail loud on double-open / missing stop."""

    def __init__(self, event_log: EventLog | None = None) -> None:
        self._open: dict[str, OpenTask] = {}
        self._log = event_log if event_log is not None else get_event_log()

    def open_task(self, graph_id: str) -> OpenTask | None:
        return self._open.get(graph_id)

    def task_start(
        self,
        graph_id: str,
        current_leaf_id: str,
        *,
        task_id: str | None = None,
        label: str | None = None,
        session_id: str | None = None,
    ) -> OpenTask:
        if graph_id in self._open:
            existing = self._open[graph_id]
            raise RuntimeError(
                f"task already open for graph_id={graph_id}: task_id={existing.task_id}"
            )
        tid = task_id or uuid.uuid4().hex
        task = OpenTask(
            task_id=tid,
            graph_id=graph_id,
            current_leaf_id=current_leaf_id,
            started_at=time.time(),
            label=label,
        )
        self._open[graph_id] = task
        sid = session_id or graph_id
        self._log.emit(
            "task_start",
            session_id=sid,
            step_id=f"task:{tid}",
            payload={
                "task_id": tid,
                "graph_id": graph_id,
                "current_leaf_id": current_leaf_id,
                "label": label,
            },
            policy=PolicyMeta(heuristic=True),
        )
        return task

    def task_stop(
        self,
        graph_id: str,
        *,
        task_id: str | None = None,
        reward: float | None = None,
        label: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        if graph_id not in self._open:
            raise RuntimeError(f"no open task for graph_id={graph_id}")
        task = self._open[graph_id]
        if task_id is not None and task_id != task.task_id:
            raise RuntimeError(
                f"task_id mismatch: open={task.task_id} stop={task_id}"
            )
        del self._open[graph_id]
        sid = session_id or graph_id
        payload = {
            "task_id": task.task_id,
            "graph_id": graph_id,
            "current_leaf_id": task.current_leaf_id,
            "started_at": task.started_at,
            "stopped_at": time.time(),
            "reward": reward,
            "label": label if label is not None else task.label,
            "start_label": task.label,
        }
        self._log.emit(
            "task_stop",
            session_id=sid,
            step_id=f"task:{task.task_id}",
            payload=payload,
            policy=PolicyMeta(heuristic=True),
        )
        return payload

    def to_public(self, task: OpenTask) -> dict[str, Any]:
        return asdict(task)


def get_task_mark_store() -> TaskMarkStore:
    global _store
    if _store is None:
        _store = TaskMarkStore()
    return _store
