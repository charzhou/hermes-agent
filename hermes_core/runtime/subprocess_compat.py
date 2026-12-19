"""Cross-platform subprocess compatibility helpers for ``hermes-core``.

Harvested from Hermes's ``hermes_cli/_subprocess_compat.py`` with strictly zero
implicit reads of ``os.environ`` and zero legacy dependencies.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from typing import Any

__all__ = [
    "IS_WINDOWS",
    "terminate_process_tree",
    "windows_hide_flags",
]

IS_WINDOWS: bool = sys.platform == "win32"

# Win32 CreationFlags (defined explicitly so code works identically across OSes)
_CREATE_NO_WINDOW = 0x08000000


def windows_hide_flags() -> int:
    """Win32 creationflags hiding a short-lived child console; 0 on POSIX."""
    return _CREATE_NO_WINDOW if IS_WINDOWS else 0


def terminate_process_tree(pid: int, *, grace_seconds: float = 5.0) -> None:
    """Parent-first termination of a process and its descendants.

    Preserves Hermes's parent-first teardown invariant: snapshot descendants
    first, signal parent gracefully (SIGTERM), wait up to ``grace_seconds``,
    then forcefully terminate any surviving parent or descendants.
    """
    try:
        import psutil  # type: ignore[import-untyped]
    except ImportError:
        _terminate_process_tree_stdlib(pid, grace_seconds=grace_seconds)
        return

    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return

    try:
        descendants = parent.children(recursive=True)
    except psutil.Error:
        descendants = []

    try:
        parent.terminate()
    except psutil.Error:
        pass

    deadline = time.monotonic() + max(0.0, grace_seconds)
    remaining_wait = max(0.0, deadline - time.monotonic())
    _, alive = psutil.wait_procs([parent], timeout=remaining_wait)

    survivors: list[Any] = list(alive)
    for child in descendants:
        try:
            if child.is_running():
                child.terminate()
                survivors.append(child)
        except psutil.Error:
            pass

    if survivors:
        _, still_alive = psutil.wait_procs(survivors, timeout=0.5)
        for proc in still_alive:
            try:
                proc.kill()
            except psutil.Error:
                pass


def _terminate_process_tree_stdlib(pid: int, *, grace_seconds: float = 5.0) -> None:
    if IS_WINDOWS:
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=max(1.0, grace_seconds),
                creationflags=windows_hide_flags(),
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass
        return

    try:
        pgid = os.getpgid(pid)
    except OSError:
        return

    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass

    deadline = time.monotonic() + max(0.0, grace_seconds)
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        except PermissionError:
            break
        time.sleep(0.05)

    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except OSError:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        if sig == signal.SIGTERM:
            time.sleep(0.1)
