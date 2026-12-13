"""Block on the harness event stream and print one JSON line per user turn.

Run from the repo root:

    python -m app.harness.listen

The process stays up. Heartbeats are ignored. A dropped connection is retried.
"""

from __future__ import annotations

import os
import sys
import time
import urllib.error
import urllib.request


def _url() -> str:
    base = os.environ.get("NOTEBOOK_URL", "http://127.0.0.1:8000").rstrip("/")
    # Live SSE fan-out (user turns). Tip keeps GET /harness/events for the event log.
    return base + "/harness/listen"


def _stream() -> None:
    request = urllib.request.Request(_url(), headers={"Accept": "text/event-stream"})
    with urllib.request.urlopen(request, timeout=60) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if line.startswith("data:"):
                print(line[len("data:") :].strip(), flush=True)


def main() -> None:
    print(f"listening {_url()}", file=sys.stderr, flush=True)
    while True:
        try:
            _stream()
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            print(f"reconnecting: {exc}", file=sys.stderr, flush=True)
            time.sleep(1)


if __name__ == "__main__":
    main()
