"""Close the native Notebook window, rebuild the debug binary, and launch it."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_NATIVE = _REPO / "native-ui"
_EXE = _NATIVE / "target" / "debug" / "notebook-native-ui.exe"
_IMAGE = "notebook-native-ui.exe"
_DETACHED = 0x00000008 | 0x00000200 | 0x01000000


def _running_pids() -> list[int]:
    listed = subprocess.run(
        ["tasklist", "/FI", f"IMAGENAME eq {_IMAGE}", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
        check=True,
    )
    pids = []
    for line in listed.stdout.splitlines():
        if _IMAGE not in line:
            continue
        pids.append(int(line.split(",")[1].strip('"')))
    return pids


def _stop() -> list[int]:
    pids = _running_pids()
    if not pids:
        return []
    killed = subprocess.run(
        ["taskkill", "/F", "/IM", _IMAGE],
        capture_output=True,
        text=True,
    )
    if killed.returncode != 0:
        raise RuntimeError(killed.stderr or killed.stdout)
    time.sleep(0.5)
    return pids


def _build() -> None:
    built = subprocess.run(
        ["cargo", "build", "--offline"],
        cwd=_NATIVE,
        capture_output=True,
        text=True,
    )
    if built.returncode != 0:
        raise RuntimeError(built.stderr or built.stdout)


def _launch() -> int:
    if not _EXE.is_file():
        raise RuntimeError(f"Missing {_EXE}")
    proc = subprocess.Popen(
        [str(_EXE)],
        cwd=_NATIVE,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=_DETACHED,
        close_fds=True,
    )
    return proc.pid


def _wait_for_window() -> None:
    from app.harness.capture import _find_window

    deadline = time.time() + 30
    last = ""
    while time.time() < deadline:
        try:
            _find_window()
            return
        except RuntimeError as exc:
            last = str(exc)
            time.sleep(0.25)
    raise RuntimeError(f"Notebook window did not open: {last}")


def refresh_ui() -> dict:
    stopped = _stop()
    _build()
    pid = _launch()
    _wait_for_window()
    return {"stopped": stopped, "pid": pid, "exe": str(_EXE)}
