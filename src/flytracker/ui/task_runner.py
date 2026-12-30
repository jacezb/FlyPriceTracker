"""Thread-safe background task controller for non-blocking Streamlit actions."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

TaskStatus = Literal["idle", "running", "cancelling", "completed", "cancelled", "error"]
FlashLevel = Literal["success", "warning", "info", "error"]


@dataclass
class TaskResult:
    """Structured outcome returned by a background task worker."""

    message: str
    level: FlashLevel = "success"
    logs: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskSnapshot:
    """Immutable snapshot of background task state safe to read from Streamlit fragments."""

    kind: str = ""
    label: str = ""
    status: TaskStatus = "idle"
    phase: str = ""
    progress: float | None = None
    logs: tuple[str, ...] = ()
    result_level: FlashLevel = "info"
    result_message: str | None = None
    error_message: str | None = None
    started_at: float | None = None
    finished_at: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_active(self) -> bool:
        return self.status in ("running", "cancelling")

    @property
    def is_terminal(self) -> bool:
        return self.status in ("completed", "cancelled", "error")

    @property
    def elapsed_seconds(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return max(0.0, end - self.started_at)


class TaskContext:
    """Callbacks passed into a background worker function."""

    def __init__(self, controller: BackgroundTaskController) -> None:
        self._controller = controller

    def is_cancelled(self) -> bool:
        return self._controller.is_cancelled()

    def report_progress(self, phase: str, progress: float | None = None) -> None:
        self._controller.update_progress(phase, progress)

    def append_log(self, line: str) -> None:
        self._controller.append_log(line)

    def run_async(self, coro: Any) -> Any:
        """Run an async coroutine on a Playwright-compatible event loop in this thread."""
        loop = (
            asyncio.ProactorEventLoop()
            if sys.platform == "win32"
            else asyncio.new_event_loop()
        )
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


WorkerFn = Callable[[TaskContext], TaskResult]


class BackgroundTaskController:
    """Manages one background UI task at a time with progress reporting and cancellation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._kind: str = ""
        self._label: str = ""
        self._status: TaskStatus = "idle"
        self._phase: str = ""
        self._progress: float | None = None
        self._logs: list[str] = []
        self._result_level: FlashLevel = "info"
        self._result_message: str | None = None
        self._error_message: str | None = None
        self._started_at: float | None = None
        self._finished_at: float | None = None
        self._extra: dict[str, Any] = {}

    def get_snapshot(self) -> TaskSnapshot:
        with self._lock:
            return TaskSnapshot(
                kind=self._kind,
                label=self._label,
                status=self._status,
                phase=self._phase,
                progress=self._progress,
                logs=tuple(self._logs),
                result_level=self._result_level,
                result_message=self._result_message,
                error_message=self._error_message,
                started_at=self._started_at,
                finished_at=self._finished_at,
                extra=dict(self._extra),
            )

    def is_active(self) -> bool:
        with self._lock:
            return self._status in ("running", "cancelling")

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def update_progress(self, phase: str, progress: float | None = None) -> None:
        clamped: float | None = None
        if progress is not None:
            clamped = max(0.0, min(1.0, float(progress)))
        with self._lock:
            self._phase = phase
            if progress is not None:
                self._progress = clamped

    def append_log(self, line: str) -> None:
        with self._lock:
            self._logs.append(line)

    def cancel(self) -> None:
        """Request cooperative cancellation of the currently running task."""
        with self._lock:
            if self._status == "running":
                self._cancel_event.set()
                self._status = "cancelling"
                self._phase = "Stopping current process..."

    def consume_completion(self) -> TaskSnapshot | None:
        """Return and reset a terminal task snapshot so flash messages show once."""
        with self._lock:
            if self._status not in ("completed", "cancelled", "error"):
                return None
            snap = TaskSnapshot(
                kind=self._kind,
                label=self._label,
                status=self._status,
                phase=self._phase,
                progress=self._progress,
                logs=tuple(self._logs),
                result_level=self._result_level,
                result_message=self._result_message,
                error_message=self._error_message,
                started_at=self._started_at,
                finished_at=self._finished_at,
                extra=dict(self._extra),
            )
            self._reset_locked()
            return snap

    def _reset_locked(self) -> None:
        self._cancel_event.clear()
        self._kind = ""
        self._label = ""
        self._status = "idle"
        self._phase = ""
        self._progress = None
        self._logs = []
        self._result_level = "info"
        self._result_message = None
        self._error_message = None
        self._started_at = None
        self._finished_at = None
        self._extra = {}

    def set_state_for_testing(
        self,
        *,
        kind: str = "test",
        label: str = "Running task",
        status: TaskStatus = "running",
        phase: str = "Working...",
        progress: float | None = 0.5,
        logs: list[str] | None = None,
    ) -> None:
        """Seed controller state deterministically in headless UI tests."""
        with self._lock:
            self._cancel_event.clear()
            self._kind = kind
            self._label = label
            self._status = status
            self._phase = phase
            self._progress = progress
            self._logs = list(logs or [])
            self._result_level = "info"
            self._result_message = None
            self._error_message = None
            self._started_at = time.monotonic()
            self._finished_at = None
            self._extra = {}

    def wait(self, timeout: float | None = 10.0) -> bool:
        """Wait for the active worker thread to finish (primarily for tests)."""
        thread = self._thread
        if thread is None:
            return True
        thread.join(timeout=timeout)
        return not thread.is_alive()

    def start(
        self,
        *,
        kind: str,
        label: str,
        worker_fn: WorkerFn,
        initial_phase: str = "Starting...",
    ) -> bool:
        """Start a worker on a daemon thread. Returns False if another task is active."""
        with self._lock:
            if self._status in ("running", "cancelling"):
                return False
            self._reset_locked()
            self._kind = kind
            self._label = label
            self._status = "running"
            self._phase = initial_phase
            self._started_at = time.monotonic()

        ctx = TaskContext(self)

        def _runner() -> None:
            try:
                result = worker_fn(ctx)
                cancelled = self._cancel_event.is_set()
                with self._lock:
                    if result.logs:
                        existing = set(self._logs)
                        for line in result.logs:
                            if line not in existing:
                                self._logs.append(line)
                    self._extra = dict(result.extra)
                    if cancelled:
                        self._status = "cancelled"
                        self._result_level = "warning"
                        self._result_message = result.message or f"{label} stopped."
                    else:
                        self._status = "completed"
                        self._progress = 1.0
                        self._result_level = result.level
                        self._result_message = result.message
                    self._finished_at = time.monotonic()
            except Exception as exc:  # noqa: BLE001 - surface worker error in UI banner
                tb = traceback.format_exc()
                with self._lock:
                    self._logs.append(f"[ERROR] {type(exc).__name__}: {exc}\n{tb}")
                    if self._cancel_event.is_set():
                        self._status = "cancelled"
                        self._result_level = "warning"
                        self._result_message = f"{label} stopped."
                    else:
                        self._status = "error"
                        self._result_level = "error"
                        self._error_message = str(exc)
                    self._finished_at = time.monotonic()

        thread = threading.Thread(
            target=_runner,
            name=f"flytracker-ui-{kind}",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        return True
