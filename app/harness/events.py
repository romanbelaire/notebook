"""Fan-out for user turns published by the UI.

Listeners subscribe with a queue. ``publish_turn`` emits after the turn is saved.
The HTTP stream at ``/harness/events`` is what an attached agent blocks on.
"""

from __future__ import annotations

import queue
import threading
from typing import Any

_lock = threading.Lock()
_listeners: list[queue.Queue] = []


def subscribe() -> queue.Queue:
    box: queue.Queue = queue.Queue(maxsize=32)
    with _lock:
        _listeners.append(box)
    return box


def unsubscribe(box: queue.Queue) -> None:
    with _lock:
        if box in _listeners:
            _listeners.remove(box)


def emit(event: dict[str, Any]) -> None:
    with _lock:
        stale: list[queue.Queue] = []
        for box in _listeners:
            try:
                box.put_nowait(event)
            except queue.Full:
                stale.append(box)
        for box in stale:
            _listeners.remove(box)


def user_turn_event(graph_id: str, shard_id: str, text: str, revision: int) -> dict[str, Any]:
    return {
        "type": "user_turn",
        "graph_id": graph_id,
        "shard_id": shard_id,
        "text": text,
        "revision": revision,
    }


def open_user_turn() -> dict[str, Any] | None:
    """The active leaf, when the user has published and the reply is still empty."""
    from app.constellar.storage import active_graph_id, load_graph, load_graph_fields

    graph_id = active_graph_id()
    if not graph_id:
        return None
    graph, state = load_graph(graph_id)
    shard = graph.shards[state.current_leaf_id]
    if shard.user_content and shard.assistant_content == "":
        fields = load_graph_fields(graph_id)
        return user_turn_event(graph_id, shard.id, shard.user_content, fields["revision"])
    return None
