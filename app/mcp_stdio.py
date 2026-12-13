"""Stdio MCP shim. Fails if the Notebook server is not already running.

Frames are LSP-style Content-Length messages. Each one is forwarded to
POST /mcp on 127.0.0.1:8000.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

BASE = os.environ.get("NOTEBOOK_URL", "http://127.0.0.1:8000").rstrip("/")


def _require_server() -> None:
    try:
        with urllib.request.urlopen(f"{BASE}/health", timeout=2) as resp:
            if resp.status != 200:
                raise SystemExit(f"Notebook health check returned {resp.status}. Launch the app first.")
    except urllib.error.URLError as exc:
        raise SystemExit(
            f"Notebook is not running at {BASE} ({exc}). Launch the backend before attaching an agent."
        ) from exc


def _read_message() -> dict | None:
    headers: dict[str, str] = {}
    while True:
        line = sys.stdin.buffer.readline()
        if line == b"":
            return None
        if line in (b"\r\n", b"\n"):
            break
        decoded = line.decode("utf-8").strip()
        if ":" in decoded:
            key, value = decoded.split(":", 1)
            headers[key.strip().lower()] = value.strip()
    length = int(headers["content-length"])
    body = sys.stdin.buffer.read(length)
    return json.loads(body.decode("utf-8"))


def _write_message(payload: dict) -> None:
    raw = json.dumps(payload).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii"))
    sys.stdout.buffer.write(raw)
    sys.stdout.buffer.flush()


def _post(message: dict) -> dict | None:
    data = json.dumps(message).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}/mcp",
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            if resp.status == 202:
                return None
            raw = resp.read()
            if not raw:
                return None
            return json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        return {
            "jsonrpc": "2.0",
            "id": message.get("id"),
            "error": {"code": -32000, "message": f"{exc.code} {detail}"},
        }


def main() -> None:
    _require_server()
    while True:
        message = _read_message()
        if message is None:
            return
        response = _post(message)
        if response is not None:
            _write_message(response)


if __name__ == "__main__":
    main()
