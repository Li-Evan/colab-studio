"""Cross-process file locking, unique-temp atomic writes, safe JSONL append/read, and secret redaction."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import re
import stat
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{8,}"),
    re.compile(r"(HF_TOKEN\s*=\s*)([^\s'\"`]+)"),
)


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Mask HuggingFace tokens and explicit secret strings before surfacing errors or logs."""
    out = text
    for secret in extra_secrets:
        if secret and len(secret) >= 4:
            out = out.replace(secret, "***REDACTED***")
    out = SECRET_PATTERNS[0].sub("hf_***REDACTED***", out)
    out = SECRET_PATTERNS[1].sub(r"\1***REDACTED***", out)
    return out


def lock_path_for(target: Path) -> Path:
    return target.with_name(f".{target.name}.lock")


@contextlib.contextmanager
def file_lock(lock_path: Path) -> Iterator[None]:
    """Acquire an exclusive cross-process POSIX file lock."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def cancellable_file_lock(
    lock_path: Path,
    *,
    cancel_event: threading.Event | None = None,
    poll_interval: float = 0.1,
    on_wait: Callable[[], None] | None = None,
    on_cancel: Callable[[], BaseException] | None = None,
) -> Iterator[None]:
    """Acquire an exclusive POSIX file lock while remaining responsive to cooperative cancellation."""
    if cancel_event is None and on_wait is None:
        with file_lock(lock_path):
            yield
        return

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        notified = False
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise (on_cancel() if on_cancel is not None else RuntimeError("已取消等待文件锁"))
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not notified and on_wait is not None:
                    notified = True
                    on_wait()
                if cancel_event is not None:
                    cancel_event.wait(timeout=max(0.02, poll_interval))
                else:
                    time.sleep(max(0.02, poll_interval))
        try:
            yield
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def atomic_write_text(path: Path, content: str, *, mode: int | None = None) -> None:
    """Atomically write UTF-8 text using a unique temp file in the target directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write binary bytes using a unique temp file in the target directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def append_jsonl_safe(history_file: Path, line_json: str) -> None:
    """Append one JSONL line under a cross-process lock, healing any prior SIGKILL half-line and truncating on failure."""
    encoded = (line_json + "\n").encode("utf-8")
    with file_lock(lock_path_for(history_file)):
        history_file.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(str(history_file), flags, 0o644)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise OSError(errno.EINVAL, "History file is not a regular file", str(history_file))
        except BaseException:
            os.close(fd)
            raise

        # Heal any trailing line missing '\n':
        # - Preserve a complete JSON object that only lacked a trailing newline (e.g. hand-edited/legacy file).
        # - Truncate only genuinely incomplete/corrupted fragments left by a prior hard crash.
        with os.fdopen(fd, "r+b") as fh:
            raw = fh.read()
            if raw and not raw.endswith(b"\n"):
                last_nl = raw.rfind(b"\n")
                tail = raw[last_nl + 1 :]
                tail_is_valid_record = False
                try:
                    parsed = json.loads(tail.decode("utf-8"))
                    tail_is_valid_record = isinstance(parsed, dict)
                except (UnicodeDecodeError, ValueError):
                    tail_is_valid_record = False

                if tail_is_valid_record:
                    orig_size = len(raw)
                    fh.seek(0, os.SEEK_END)
                    try:
                        fh.write(b"\n")
                        fh.flush()
                        os.fsync(fh.fileno())
                    except OSError:
                        try:
                            fh.truncate(orig_size)
                            fh.flush()
                        except OSError:
                            pass
                        raise
                else:
                    healed_size = last_nl + 1 if last_nl >= 0 else 0
                    fh.truncate(healed_size)
                    fh.flush()
                    os.fsync(fh.fileno())

            fh.seek(0, os.SEEK_END)
            prev_size = fh.tell()
            try:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())
            except OSError:
                try:
                    fh.truncate(prev_size)
                    fh.flush()
                except OSError:
                    pass
                raise
