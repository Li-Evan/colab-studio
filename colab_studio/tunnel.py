"""Managed SSH port-forward tunnel + reference-counted Jupyter kernel keepalive daemons."""

from __future__ import annotations

import errno
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from colab_studio.colab_cli import ColabClient, ColabCLIError
from colab_studio.config import Settings, ensure_loopback_no_proxy, validate_safe_identifier
from colab_studio.locking import atomic_write_text, file_lock


def _is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    proc = subprocess.run(["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True, check=False)
    stat_str = proc.stdout.strip()
    return bool(stat_str) and not stat_str.startswith("Z")


def _pgroup_matches_owner(pgid: int, markers: tuple[str, ...]) -> bool:
    """Return True only if `pgid` contains at least one live non-zombie process owned by our tunnel/keepalive worker.

    Prevents signaling an unrelated process group if the OS recycled `pgid` after our leader exited.
    """
    if pgid <= 0 or pgid == os.getpgrp():
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return False
    proc = subprocess.run(["ps", "-ax", "-o", "pgid=,stat=,args="], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return False
    for line in proc.stdout.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3 or not parts[0].isdigit() or int(parts[0]) != pgid:
            continue
        stat_str, cmdline = parts[1], parts[2]
        if stat_str.startswith("Z"):
            continue
        if any(m and m in cmdline for m in markers):
            return True
    return False


def _tunnel_owner_markers(session: str | None = None, local_port: int | None = None) -> tuple[str, ...]:
    markers = ["colab_studio.tunnel", "root@colab-runtime", "--proxy-mode"]
    if local_port:
        markers.append(f"127.0.0.1:{local_port}:")
    if session:
        markers.append(f"-s {session}")
    return tuple(markers)


def _keepalive_owner_markers(session: str | None = None) -> tuple[str, ...]:
    markers = ["colab_studio.tunnel"]
    if session:
        markers.append(f"exec -s {session}")
    return tuple(markers)


def _is_pgroup_running(pgid: int, owner_markers: tuple[str, ...] | None = None) -> bool:
    if pgid <= 0 or pgid == os.getpgrp():
        return False
    if owner_markers is not None:
        return _pgroup_matches_owner(pgid, owner_markers)
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    proc = subprocess.run(["ps", "-ax", "-o", "pgid=,stat="], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return True
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == pgid and not parts[1].startswith("Z"):
            return True
    return False


def _pid_matches_module(pid: int, needle: str) -> bool:
    if not _is_pid_running(pid):
        return False
    proc = subprocess.run(["ps", "-p", str(pid), "-o", "args="], capture_output=True, text=True, check=False)
    return needle in (proc.stdout or "")


def _is_tcp_listening(host: str, port: int, timeout: float = 0.3) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


def _is_port_occupied(host: str, port: int, timeout: float = 0.3) -> bool:
    """Reliably detect if a local TCP port is actively bound/listening, even when its listen backlog is full."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                return True
    return _is_tcp_listening(host, port, timeout=timeout)


def _terminate_process_group(
    pid: int,
    marker: str,
    *,
    pgid: int | None = None,
    owner_markers: tuple[str, ...] | None = None,
    timeout_sec: float = 6.0,
) -> tuple[bool, bool]:
    """Terminate an owned process group cleanly and verify the ENTIRE group exited.

    Handles both live leaders and orphaned child processes still alive in the recorded `pgid` after the leader exited,
    while verifying PGID ownership via `owner_markers` so a recycled OS PGID is NEVER signaled.
    Returns (was_running, group_exited).
    """
    effective_markers = owner_markers or (marker,)
    leader_alive = _pid_matches_module(pid, marker)
    target_pgid: int | None = None
    if leader_alive:
        try:
            cand_pgid = os.getpgid(pid)
            if cand_pgid > 0 and cand_pgid != os.getpgrp():
                target_pgid = cand_pgid
        except OSError:
            target_pgid = pgid if (pgid and pgid > 0 and pgid != os.getpgrp()) else None
    elif pgid and pgid > 0 and pgid != os.getpgrp() and _pgroup_matches_owner(pgid, effective_markers):
        target_pgid = pgid

    if not leader_alive and target_pgid is None:
        return False, True

    signaled = False
    if target_pgid is not None:
        try:
            os.killpg(target_pgid, signal.SIGTERM)
            signaled = True
        except OSError:
            pass
    if not signaled and leader_alive:
        try:
            os.kill(pid, signal.SIGTERM)
            signaled = True
        except OSError:
            return False, True

    def _still_alive() -> bool:
        return (leader_alive and _is_pid_running(pid)) or (
            target_pgid is not None and _is_pgroup_running(target_pgid, effective_markers)
        )

    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline and _still_alive():
        time.sleep(0.1)

    if _still_alive():
        if target_pgid is not None:
            try:
                os.killpg(target_pgid, signal.SIGKILL)
            except OSError:
                pass
        if leader_alive:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        end_kill = time.monotonic() + 3.0
        while time.monotonic() < end_kill and _still_alive():
            time.sleep(0.05)

    exited = not _still_alive()
    return True, exited


def _validate_port(port: int, label: str = "端口") -> int:
    if not isinstance(port, int) or isinstance(port, bool) or not 1024 <= port <= 65535:
        raise ValueError(f"{label}必须是 1024-65535 之间的整数，当前值：{port!r}")
    return port


class TunnelManager:
    """Starts, inspects, and stops the local SSH tunnel with process-group cleanup and port checks."""

    def __init__(self, settings: Settings, client: ColabClient) -> None:
        self.settings = settings
        self.client = client
        self.state_file = settings.state_dir / "tunnel.json"
        self._lock_path = settings.state_dir / ".tunnel.json.lock"
        self.log_file = settings.state_dir / "tunnel.log"

    def _load_unlocked(self) -> dict[str, Any] | None:
        if not self.state_file.exists():
            return None
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _save_unlocked(self, payload: dict[str, Any]) -> None:
        atomic_write_text(self.state_file, json.dumps(payload, ensure_ascii=False, indent=2))

    def _clear_unlocked(self) -> None:
        self.state_file.unlink(missing_ok=True)

    def status(self) -> dict[str, Any]:
        with file_lock(self._lock_path):
            data = self._load_unlocked()
            if not data:
                return {
                    "running": False,
                    "listening": _is_tcp_listening("127.0.0.1", self.settings.remote_port),
                    "local_port": self.settings.remote_port,
                }
            pid = int(data.get("pid", -1))
            pgid = int(data.get("pgid", pid))
            local_port = int(data.get("local_port", self.settings.remote_port))
            owner_markers = _tunnel_owner_markers(data.get("session"), local_port)
            leader_alive = _pid_matches_module(pid, "colab_studio.tunnel")
            group_alive = _pgroup_matches_owner(pgid, owner_markers)
            alive = leader_alive or group_alive
            listening = _is_port_occupied("127.0.0.1", local_port)
            if not alive:
                if not listening:
                    self._clear_unlocked()
                return {
                    "running": False,
                    "listening": listening,
                    "local_port": local_port,
                    "session": data.get("session") if listening else None,
                    "stale_port_occupied": listening,
                }
            return {
                "running": True,
                "leader_alive": leader_alive,
                "listening": listening,
                "pid": pid,
                "pgid": pgid,
                "session": data.get("session"),
                "hardware": data.get("hardware"),
                "local_port": local_port,
                "remote_port": data.get("remote_port"),
                "keepalive_interval": data.get("keepalive_interval"),
                "started_at": data.get("started_at"),
                "log_file": str(self.log_file),
            }

    def stop(
        self,
        *,
        expected_pid: int | None = None,
        expected_session: str | None = None,
    ) -> dict[str, Any]:
        with file_lock(self._lock_path):
            data = self._load_unlocked()
            if not data:
                return {"stopped": True, "was_running": False, "port_released": True}
            pid = int(data.get("pid", -1))
            if expected_pid is not None and pid != int(expected_pid):
                return {
                    "stopped": False,
                    "skipped_mismatch": True,
                    "was_running": True,
                    "session": data.get("session"),
                }
            if expected_session and data.get("session") != expected_session:
                return {
                    "stopped": False,
                    "skipped_mismatch": True,
                    "was_running": True,
                    "session": data.get("session"),
                }
            pgid = int(data.get("pgid", pid))
            local_port = int(data.get("local_port", self.settings.remote_port))
            owner_markers = _tunnel_owner_markers(data.get("session"), local_port)
            was_running, group_exited = _terminate_process_group(
                pid, "colab_studio.tunnel", pgid=pgid, owner_markers=owner_markers
            )
            port_deadline = time.monotonic() + 2.5
            while time.monotonic() < port_deadline and _is_port_occupied("127.0.0.1", local_port):
                time.sleep(0.1)
            port_released = not _is_port_occupied("127.0.0.1", local_port)
            if not group_exited or not port_released:
                raise ColabCLIError(
                    f"停止隧道进程组（PID={pid}, PGID={pgid}）未完全退出或端口 127.0.0.1:{local_port} 仍被占用，已保留状态文件以便重试清理。"
                )
            self._clear_unlocked()
            return {
                "stopped": True,
                "was_running": was_running,
                "port_released": port_released,
                "session": data.get("session"),
            }

    def start(
        self,
        session: str,
        *,
        local_port: int | None = None,
        remote_port: int | None = None,
        keepalive_interval: int | None = None,
        wait_ready_sec: float = 15.0,
    ) -> dict[str, Any]:
        clean_session = validate_safe_identifier(session, "会话名称")
        colab_bin = self.client.require_colab_bin()
        ssh_key = self.client.resolve_ssh_identity()
        info = self.client.inspect_session(clean_session)
        if not info.exists:
            raise ColabCLIError(
                f"会话 '{clean_session}' 不存在，已拦截直接建隧道（避免 google-colab-cli 自动创建空 CPU 实例）。"
            )

        l_port = _validate_port(local_port if local_port is not None else self.settings.remote_port, "本地隧道端口")
        r_port = _validate_port(remote_port if remote_port is not None else self.settings.remote_server_port, "远端服务端口")
        ka_interval = self.settings.keepalive_interval if keepalive_interval is None else int(keepalive_interval)
        if ka_interval < 0 or ka_interval > 3600:
            raise ValueError("keepalive_interval 必须在 0-3600 秒之间")

        with file_lock(self._lock_path):
            prev = self._load_unlocked()
            if prev:
                prev_pid = int(prev.get("pid", -1))
                prev_pgid = int(prev.get("pgid", prev_pid))
                prev_port = int(prev.get("local_port", self.settings.remote_port))
                prev_markers = _tunnel_owner_markers(prev.get("session"), prev_port)
                if (
                    _pid_matches_module(prev_pid, "colab_studio.tunnel")
                    and prev.get("session") == clean_session
                    and prev_port == l_port
                    and int(prev.get("remote_port", -1)) == r_port
                    and _is_tcp_listening("127.0.0.1", l_port)
                ):
                    return {**prev, "running": True, "listening": True, "reused": True}
                _, exited = _terminate_process_group(
                    prev_pid, "colab_studio.tunnel", pgid=prev_pgid, owner_markers=prev_markers
                )
                if not exited:
                    raise ColabCLIError(f"无法清理旧隧道进程组 PID={prev_pid}，已中止启动新隧道。")
                self._clear_unlocked()
                deadline_rel = time.monotonic() + 2.0
                while time.monotonic() < deadline_rel and _is_port_occupied("127.0.0.1", l_port):
                    time.sleep(0.1)

            if _is_port_occupied("127.0.0.1", l_port):
                raise ColabCLIError(
                    f"本地端口 127.0.0.1:{l_port} 已被其他进程占用，无法建立隧道（请更换 --local-port 或先释放占用进程）。"
                )

            self.settings.state_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                "-m",
                "colab_studio.tunnel",
                "--mode",
                "tunnel",
                "--colab-bin",
                colab_bin,
                "--session",
                clean_session,
                "--ssh-key",
                str(ssh_key),
                "--local-port",
                str(l_port),
                "--remote-port",
                str(r_port),
                "--keepalive-interval",
                str(ka_interval),
            ]

            log_fh = self.log_file.open("w", encoding="utf-8")
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    cwd=str(self.settings.root_dir),
                    env=ensure_loopback_no_proxy(),
                )
            finally:
                log_fh.close()

            state_payload = {
                "pid": proc.pid,
                "pgid": proc.pid,
                "session": clean_session,
                "hardware": info.hardware,
                "local_port": l_port,
                "remote_port": r_port,
                "keepalive_interval": ka_interval,
                "started_at": datetime.now(UTC).isoformat(),
            }
            self._save_unlocked(state_payload)

            owner_markers = _tunnel_owner_markers(clean_session, l_port)
            deadline = time.monotonic() + max(1.0, wait_ready_sec)
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    _, exited = _terminate_process_group(
                        proc.pid, "colab_studio.tunnel", pgid=proc.pid, owner_markers=owner_markers
                    )
                    if exited and not _is_port_occupied("127.0.0.1", l_port):
                        self._clear_unlocked()
                    err_tail = self.log_file.read_text(encoding="utf-8", errors="replace")[-1200:]
                    raise ColabCLIError(f"SSH 隧道进程提前退出（exit={proc.returncode}）：\n{err_tail}")
                if _is_tcp_listening("127.0.0.1", l_port):
                    return {**state_payload, "running": True, "listening": True, "reused": False}
                time.sleep(0.15)

            _, exited = _terminate_process_group(
                proc.pid, "colab_studio.tunnel", pgid=proc.pid, owner_markers=owner_markers
            )
            proc.poll()
            port_busy = _is_port_occupied("127.0.0.1", l_port)
            if exited and not port_busy:
                self._clear_unlocked()
                cleanup_msg = "已清理隧道进程"
            else:
                cleanup_msg = f"警告：进程组 PID={proc.pid} 清理未确认完全退出或端口仍被占用，已保留 tunnel.json 以便重试清理"
            err_tail = self.log_file.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise ColabCLIError(
                f"等待隧道端口 127.0.0.1:{l_port} 就绪超时（{wait_ready_sec}s），{cleanup_msg}：\n{err_tail}"
            )


class KeepaliveManager:
    """Reference-counted standalone Jupyter kernel heartbeat per session (safe for concurrent training jobs)."""

    def __init__(self, settings: Settings, client: ColabClient) -> None:
        self.settings = settings
        self.client = client
        self.dir = settings.state_dir / "keepalives"

    def _state_path(self, session: str) -> Path:
        clean = validate_safe_identifier(session, "会话名称")
        return self.dir / f"{clean}.json"

    def start(self, session: str, *, owner_id: str | None = None, interval: int | None = None) -> dict[str, Any]:
        clean_session = validate_safe_identifier(session, "会话名称")
        ka_interval = self.settings.keepalive_interval if interval is None else int(interval)
        if ka_interval <= 0:
            return {"running": False, "session": clean_session, "disabled": True}

        colab_bin = self.client.require_colab_bin()
        state_path = self._state_path(clean_session)
        lock_path = self.dir / f".{clean_session}.lock"
        with file_lock(lock_path):
            owners: list[str] = []
            if state_path.exists():
                try:
                    prev = json.loads(state_path.read_text(encoding="utf-8"))
                    if _pid_matches_module(int(prev.get("pid", -1)), "colab_studio.tunnel"):
                        owners = list(prev.get("owners") or [])
                        if owner_id and owner_id not in owners:
                            owners.append(owner_id)
                            prev["owners"] = owners
                            atomic_write_text(state_path, json.dumps(prev, ensure_ascii=False, indent=2))
                        return {**prev, "running": True, "reused": True}
                except (OSError, ValueError):
                    pass

            if owner_id:
                owners = [owner_id]
            log_path = self.dir / f"{clean_session}.log"
            self.dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                "-m",
                "colab_studio.tunnel",
                "--mode",
                "keepalive",
                "--colab-bin",
                colab_bin,
                "--session",
                clean_session,
                "--keepalive-interval",
                str(ka_interval),
            ]
            log_fh = log_path.open("w", encoding="utf-8")
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    cwd=str(self.settings.root_dir),
                    env=ensure_loopback_no_proxy(),
                )
            finally:
                log_fh.close()

            payload = {
                "pid": proc.pid,
                "pgid": proc.pid,
                "session": clean_session,
                "owners": owners,
                "keepalive_interval": ka_interval,
                "started_at": datetime.now(UTC).isoformat(),
            }
            atomic_write_text(state_path, json.dumps(payload, ensure_ascii=False, indent=2))
            return {**payload, "running": True, "reused": False}

    def stop(self, session: str, *, owner_id: str | None = None) -> dict[str, Any]:
        """Release one owner's claim idempotently; only stops the daemon when no other owners remain (or owner_id is None)."""
        clean_session = validate_safe_identifier(session, "会话名称")
        state_path = self._state_path(clean_session)
        lock_path = self.dir / f".{clean_session}.lock"
        with file_lock(lock_path):
            if not state_path.exists():
                return {"stopped": True, "was_running": False, "session": clean_session}
            try:
                prev = json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                prev = {}
            owners = list(prev.get("owners") or [])
            if owner_id is not None:
                changed = False
                if owner_id in owners:
                    owners.remove(owner_id)
                    changed = True
                if owners:
                    if changed:
                        prev["owners"] = owners
                        atomic_write_text(state_path, json.dumps(prev, ensure_ascii=False, indent=2))
                    return {"stopped": False, "was_running": True, "remaining_owners": owners, "session": clean_session}

            pid = int(prev.get("pid", -1))
            pgid = int(prev.get("pgid", pid))
            ka_markers = _keepalive_owner_markers(clean_session)
            was_running, _ = _terminate_process_group(
                pid, "colab_studio.tunnel", pgid=pgid, owner_markers=ka_markers
            )
            state_path.unlink(missing_ok=True)
            return {"stopped": True, "was_running": was_running, "session": clean_session}


def _terminate_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=3)
        except (OSError, subprocess.SubprocessError):
            return


def _run_keepalive_loop(
    colab_bin: str,
    session: str,
    interval: int,
    stop_event: threading.Event,
    child_lock: threading.Lock,
    child_holder: list[subprocess.Popen[Any] | None],
) -> None:
    while not stop_event.wait(interval):
        proc: subprocess.Popen[Any] | None = None
        try:
            proc = subprocess.Popen(
                [colab_bin, "exec", "-s", session, "--timeout", "15"],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            with child_lock:
                child_holder[0] = proc
                if stop_event.is_set():
                    _terminate_proc(proc)
                    break
            proc.communicate(input=b"1\n", timeout=20)
        except Exception:  # noqa: BLE001
            _terminate_proc(proc)
        finally:
            _terminate_proc(proc)
            with child_lock:
                child_holder[0] = None


def run_keepalive_only_worker(*, colab_bin: str, session: str, keepalive_interval: int) -> int:
    stop_event = threading.Event()
    child_lock = threading.Lock()
    child_holder: list[subprocess.Popen[Any] | None] = [None]

    def handle_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()
        with child_lock:
            if child_holder[0] is not None and child_holder[0].poll() is None:
                try:
                    child_holder[0].terminate()
                except OSError:
                    pass

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)
    print(f"[keepalive] session={session} interval={keepalive_interval}s", flush=True)
    _run_keepalive_loop(colab_bin, session, keepalive_interval, stop_event, child_lock, child_holder)
    return 0


def run_tunnel_worker(
    *,
    colab_bin: str,
    session: str,
    ssh_key: str,
    local_port: int,
    remote_port: int,
    keepalive_interval: int,
) -> int:
    """Foreground supervisor managing `ssh -N -L` + periodic Jupyter kernel heartbeat."""
    stop_event = threading.Event()
    ssh_proc: subprocess.Popen[Any] | None = None
    child_holder: list[subprocess.Popen[Any] | None] = [None]
    child_lock = threading.Lock()

    def handle_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()
        with child_lock:
            for p in (ssh_proc, child_holder[0]):
                if p is not None and p.poll() is None:
                    try:
                        p.terminate()
                    except OSError:
                        pass

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    ka_thread: threading.Thread | None = None
    if keepalive_interval > 0:
        ka_thread = threading.Thread(
            target=_run_keepalive_loop,
            args=(colab_bin, session, keepalive_interval, stop_event, child_lock, child_holder),
            daemon=True,
        )
        ka_thread.start()

    proxy_cmd = (
        f"{shlex.quote(colab_bin)} ssh --proxy-mode "
        f"-s {shlex.quote(session)} -i {shlex.quote(ssh_key)}"
    )
    ssh_cmd = [
        "ssh",
        "-N",
        "-i",
        ssh_key,
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        f"ProxyCommand={proxy_cmd}",
        "-L",
        f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
        "root@colab-runtime",
    ]

    print(
        f"[tunnel] 127.0.0.1:{local_port} -> Colab({session}) 127.0.0.1:{remote_port} "
        f"(keepalive={keepalive_interval}s)",
        flush=True,
    )

    rc = 0
    try:
        proc = subprocess.Popen(ssh_cmd)
        with child_lock:
            ssh_proc = proc
            if stop_event.is_set():
                _terminate_proc(proc)
        rc = proc.wait()
    finally:
        stop_event.set()
        with child_lock:
            _terminate_proc(ssh_proc)
            _terminate_proc(child_holder[0])
        if ka_thread is not None:
            ka_thread.join(timeout=4.0)
    return rc


def _worker_main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Colab Studio SSH tunnel + keepalive worker")
    parser.add_argument("--mode", choices=["tunnel", "keepalive"], default="tunnel")
    parser.add_argument("--colab-bin", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--ssh-key", default="")
    parser.add_argument("--local-port", type=int, default=8000)
    parser.add_argument("--remote-port", type=int, default=8000)
    parser.add_argument("--keepalive-interval", type=int, default=600)
    ns = parser.parse_args()
    if ns.mode == "keepalive":
        raise SystemExit(
            run_keepalive_only_worker(
                colab_bin=ns.colab_bin,
                session=ns.session,
                keepalive_interval=ns.keepalive_interval,
            )
        )
    raise SystemExit(
        run_tunnel_worker(
            colab_bin=ns.colab_bin,
            session=ns.session,
            ssh_key=ns.ssh_key,
            local_port=ns.local_port,
            remote_port=ns.remote_port,
            keepalive_interval=ns.keepalive_interval,
        )
    )


if __name__ == "__main__":
    _worker_main()
