"""In-process background task manager for long-running Web UI operations with secret redaction."""

from __future__ import annotations

import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from colab_studio.locking import redact_secrets


@dataclass(frozen=True)
class TaskHandle:
    """Interactive handle passed to managed tasks for logging, live metadata, and cooperative cancellation."""

    task_id: str
    log: Callable[[str], None]
    set_meta: Callable[..., None]
    cancel_event: threading.Event


class LocalTaskManager:
    """Runs blocking orchestration operations (download/deploy/up/stop) off the HTTP event loop."""

    def __init__(self, max_tasks: int = 50, secret_supplier: Callable[[], tuple[str, ...]] | None = None) -> None:
        self._max_tasks = max_tasks
        self._secret_supplier = secret_supplier
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._tasks: dict[str, dict[str, Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}

    def _scrub(self, text: str) -> str:
        extras = self._secret_supplier() if self._secret_supplier else ()
        return redact_secrets(text, extras)

    def _scrub_value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self._scrub(value)
        return value

    def _snapshot(self, item: dict[str, Any], *, max_logs: int | None = None) -> dict[str, Any]:
        logs = item["logs"][-max_logs:] if max_logs is not None else item["logs"]
        return {
            **item,
            "logs": list(logs),
            "meta": dict(item["meta"]),
        }

    def submit(
        self,
        kind: str,
        title: str,
        fn: Callable[[Callable[[str], None]], Any],
        *,
        dedupe_key: str | None = None,
    ) -> dict[str, Any]:
        return self.submit_managed(
            kind,
            title,
            lambda handle: fn(handle.log),
            dedupe_key=dedupe_key,
            cancellable=False,
        )

    def submit_managed(
        self,
        kind: str,
        title: str,
        fn: Callable[[TaskHandle], Any],
        *,
        dedupe_key: str | None = None,
        cancellable: bool = True,
    ) -> dict[str, Any]:
        cancel_event = threading.Event()
        with self._cond:
            if dedupe_key:
                for existing in self._tasks.values():
                    if existing.get("status") == "running" and existing.get("dedupe_key") == dedupe_key:
                        return {**self._snapshot(existing), "already_running": True}

            task_id = f"task_{datetime.now(UTC).strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
            entry: dict[str, Any] = {
                "id": task_id,
                "kind": kind,
                "title": self._scrub(title),
                "dedupe_key": dedupe_key,
                "cancellable": cancellable,
                "status": "running",
                "created_at": datetime.now(UTC).isoformat(),
                "finished_at": None,
                "logs": [],
                "meta": {},
                "result": None,
                "error": None,
            }
            self._tasks[task_id] = entry
            if cancellable:
                self._cancel_events[task_id] = cancel_event
            if len(self._tasks) > self._max_tasks:
                oldest = sorted(self._tasks.values(), key=lambda t: t["created_at"])[
                    : len(self._tasks) - self._max_tasks
                ]
                for item in oldest:
                    if item["status"] != "running":
                        self._tasks.pop(item["id"], None)
                        self._cancel_events.pop(item["id"], None)

        def log_fn(line: str) -> None:
            stamp = datetime.now(UTC).strftime("%H:%M:%S")
            safe_line = self._scrub(line)
            with self._cond:
                entry["logs"].append(f"[{stamp}] {safe_line}")
                self._cond.notify_all()

        def set_meta(**fields: Any) -> None:
            cleaned = {k: self._scrub_value(v) for k, v in fields.items()}
            with self._cond:
                entry["meta"].update(cleaned)
                self._cond.notify_all()

        handle = TaskHandle(
            task_id=task_id,
            log=log_fn,
            set_meta=set_meta,
            cancel_event=cancel_event,
        )

        def worker() -> None:
            try:
                result = fn(handle)
                with self._cond:
                    entry["status"] = "cancelled" if cancel_event.is_set() else "succeeded"
                    entry["result"] = result
                    entry["finished_at"] = datetime.now(UTC).isoformat()
                    self._cancel_events.pop(task_id, None)
                    self._cond.notify_all()
            except Exception as exc:  # noqa: BLE001
                safe_err = self._scrub(str(exc))
                with self._cond:
                    if cancel_event.is_set():
                        entry["status"] = "cancelled"
                        entry["error"] = safe_err
                    else:
                        entry["status"] = "failed"
                        entry["error"] = safe_err
                        entry["logs"].append(f"[ERROR] {type(exc).__name__}: {safe_err}")
                    entry["finished_at"] = datetime.now(UTC).isoformat()
                    self._cancel_events.pop(task_id, None)
                    self._cond.notify_all()
                if not cancel_event.is_set():
                    print(self._scrub(traceback.format_exc()), file=sys.stderr, flush=True)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        return self.get(task_id)

    def wait_for_meta(self, task_id: str, key: str, timeout: float = 4.0) -> dict[str, Any]:
        """Block until `meta[key]` appears or the task leaves `running` state (or timeout expires)."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            item = self._tasks.get(task_id)
            if item is None:
                raise KeyError(f"未找到任务 '{task_id}'")
            while item["status"] == "running" and not item["meta"].get(key):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)
            return self._snapshot(item)

    def cancel(self, task_id: str) -> dict[str, Any]:
        """Request cooperative cancellation for a running cancellable task."""
        with self._cond:
            item = self._tasks.get(task_id)
            if item is None:
                raise KeyError(f"未找到任务 '{task_id}'")
            if item["status"] != "running":
                return self._snapshot(item)
            ev = self._cancel_events.get(task_id)
            if ev is None:
                raise ValueError(f"任务 '{task_id}' 不支持取消")
            if not ev.is_set():
                ev.set()
                stamp = datetime.now(UTC).strftime("%H:%M:%S")
                item["logs"].append(f"[{stamp}] 已收到取消请求，正在终止任务...")
                self._cond.notify_all()
            return {**self._snapshot(item), "cancelling": True}

    def get(self, task_id: str) -> dict[str, Any]:
        with self._cond:
            item = self._tasks.get(task_id)
            if item is None:
                raise KeyError(f"未找到任务 '{task_id}'")
            return self._snapshot(item)

    def list(self) -> list[dict[str, Any]]:
        with self._cond:
            items = [self._snapshot(t, max_logs=20) for t in self._tasks.values()]
        items.sort(key=lambda t: t["created_at"], reverse=True)
        return items
