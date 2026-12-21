"""Per-agent turn admission shared by threads and asyncio loops."""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from typing import Any


class TurnLock:
    """Hand off one permit in arrival order without polling a worker thread."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._held = False
        self._waiters: deque[threading.Event | asyncio.Future[None]] = deque()

    def __enter__(self) -> None:
        with self._guard:
            if not self._held:
                self._held = True
                return
            waiter = threading.Event()
            self._waiters.append(waiter)
        try:
            waiter.wait()
        except BaseException:
            self._withdraw(waiter)
            raise

    async def __aenter__(self) -> None:
        with self._guard:
            if not self._held:
                self._held = True
                return
            waiter = asyncio.get_running_loop().create_future()
            self._waiters.append(waiter)
        try:
            await waiter
        except BaseException:
            self._withdraw(waiter)
            raise

    def _withdraw(self, waiter: threading.Event | asyncio.Future[None]) -> None:
        with self._guard:
            try:
                self._waiters.remove(waiter)
            except ValueError:
                # The previous owner already passed us the permit. Relay it
                # even if the cancellation happened before our wakeup ran.
                self._handoff()

    @staticmethod
    def _wake(waiter: asyncio.Future[None]) -> None:
        if not waiter.done():
            waiter.set_result(None)

    def _handoff(self) -> None:
        while self._waiters:
            waiter = self._waiters.popleft()
            if isinstance(waiter, threading.Event):
                waiter.set()
            else:
                try:
                    waiter.get_loop().call_soon_threadsafe(self._wake, waiter)
                except RuntimeError:  # Owner loop is already closed.
                    continue
            return
        self._held = False

    def __exit__(self, *exc: Any) -> None:
        with self._guard:
            self._handoff()

    async def __aexit__(self, *exc: Any) -> None:
        self.__exit__(*exc)
