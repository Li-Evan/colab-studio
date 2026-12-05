"""Safe, testable wrapper around `google-colab-cli` and `colab-ext`."""

from __future__ import annotations

import json
import os
import re
import selectors
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from colab_studio.config import Settings, ensure_loopback_no_proxy, normalize_gpu, validate_safe_identifier
from colab_studio.locking import file_lock, redact_secrets
from colab_studio.registry import validate_pip_package_spec

SESSION_LINE_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>[^|\s]*)\s*\|\s*(?P<rest>.*)$"
)
HARDWARE_RE = re.compile(r"Hardware:\s*([^|\s]+)", re.IGNORECASE)
STATUS_RE = re.compile(r"Status:\s*([^|\s]+)", re.IGNORECASE)
VARIANT_RE = re.compile(r"Variant:\s*([^|\s]+)", re.IGNORECASE)
SHAPE_RE = re.compile(r"Shape:\s*([^|\s]+)", re.IGNORECASE)

BALANCE_RE = re.compile(r"(?:balance|remaining|compute units|余额)[^0-9]*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
RATE_PATTERNS = (
    re.compile(
        r"(?:usage\s*rate|consumption\s*rate|rate)[^0-9\n]*([0-9]+(?:\.[0-9]+)?)\s*(?:/hr|/h|CCU/h|CU/h|units/h)?",
        re.IGNORECASE,
    ),
    re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(?:CCU/h|CU/h|units/h|/hr)", re.IGNORECASE),
)
ASSIGNMENTS_RE = re.compile(r"(?:active\s+assignments|assignments)[^0-9]*([0-9]+)", re.IGNORECASE)

# Explicit upstream empty-sessions phrases only (including google-colab-cli 0.8.0's exact phrase);
# blank/header-only/error outputs MUST NOT match!
EMPTY_SESSIONS_LINE_RE = re.compile(
    r"^(?:\[colab\]\s*)?(?:no\s+active\s+(?:colab\s+)?sessions?(?:\s+found(?:\s+on\s+server)?)?\.?|"
    r"no\s+sessions?\s+found(?:\s+on\s+server)?\.?|active\s+assignments:\s*0)$",
    re.IGNORECASE,
)
VALID_ENDPOINT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
BENIGN_HEADER_RE = re.compile(r"^(?:[-=]{3,}|active\s+sessions:?|sessions:?)$", re.IGNORECASE)
# Upstream google-colab-cli prints this informational line when cleaning up stale local session entries.
BENIGN_NOTICE_RE = re.compile(
    r"^(?:\[colab\]\s*)?pruned\s+\d+\s+stale\s+local\s+session(?:\(s\)|s)?\.?$",
    re.IGNORECASE,
)
GOOGLE_OAUTH_URL_RE = re.compile(r"https://accounts\.google\.com/o/oauth2/[^\s\"'<>]+")


class ColabCLIError(RuntimeError):
    """Raised when a google-colab-cli or colab-ext invocation fails."""


class DriveConsentCancelledError(ColabCLIError):
    """Raised when an interactive Google Drive consent flow is cancelled by the user."""


@dataclass
class SessionInfo:
    name: str
    exists: bool
    endpoint: str = ""
    hardware: str = ""
    shape: str = ""
    variant: str = ""
    status: str = ""
    raw_line: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UsageInfo:
    balance_ccu: float | None
    rate_ccu_per_hour: float | None
    active_assignments: int | None
    raw_output: str
    parse_status: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_session_line(line: str) -> SessionInfo | None:
    m = SESSION_LINE_RE.match(line.strip())
    if not m:
        return None
    name = m.group("name").strip()
    endpoint = m.group("endpoint").strip()
    rest = m.group("rest")
    hw_m = HARDWARE_RE.search(rest)
    # Every valid `colab status` / `colab sessions` line includes `Hardware: ...`;
    # rejecting lines without Hardware or with non-identifier endpoints blocks `[colab] Error: | unavailable`.
    if not hw_m:
        return None
    if endpoint and not VALID_ENDPOINT_RE.fullmatch(endpoint):
        return None
    st_m = STATUS_RE.search(rest)
    var_m = VARIANT_RE.search(rest)
    sh_m = SHAPE_RE.search(rest)
    return SessionInfo(
        name=name,
        exists=True,
        endpoint=endpoint,
        hardware=hw_m.group(1).strip().upper(),
        shape=(sh_m.group(1).strip() if sh_m else ""),
        variant=(var_m.group(1).strip() if var_m else ""),
        status=(st_m.group(1).strip() if st_m else ""),
        raw_line=line.strip(),
    )


def parse_sessions_output(output: str) -> list[SessionInfo]:
    """Strictly parse `colab sessions` output.

    Rejects empty output, header-only output, `[colab]` error lines, and mixed outputs containing
    any unrecognized line, so stop-verification can never mistake broken CLI output for 'no sessions'.
    """
    cleaned = output.strip()
    if not cleaned:
        raise ColabCLIError("`colab sessions` 返回空输出，无法确认当前活跃实例，已拒绝视为无实例。")

    items: list[SessionInfo] = []
    unrecognized_lines: list[str] = []
    saw_explicit_empty = False

    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parsed = parse_session_line(line)
        if parsed is not None:
            if not parsed.endpoint:
                unrecognized_lines.append(line)
            else:
                items.append(parsed)
            continue
        if EMPTY_SESSIONS_LINE_RE.match(line):
            saw_explicit_empty = True
            continue
        if BENIGN_HEADER_RE.match(line) or BENIGN_NOTICE_RE.match(line):
            continue
        unrecognized_lines.append(line)

    if unrecognized_lines:
        raise ColabCLIError(
            "无法识别 `colab sessions` 的部分输出（为避免漏检仍在计费的实例，已中止）：\n"
            + "\n".join(unrecognized_lines[:10])
        )
    if items and saw_explicit_empty:
        raise ColabCLIError("`colab sessions` 同时返回了活跃实例与无实例提示，输出自相矛盾，已中止核验。")
    if items:
        return items
    if saw_explicit_empty:
        return []
    raise ColabCLIError(
        "`colab sessions` 仅包含标题或分隔线，缺少明确空列表确认或实例行，已中止：\n" + cleaned[:400]
    )


def parse_usage_output(output: str) -> UsageInfo:
    bal_m = BALANCE_RE.search(output)
    rate_val: float | None = None
    for pattern in RATE_PATTERNS:
        m = pattern.search(output)
        if m:
            rate_val = float(m.group(1))
            break
    assign_m = ASSIGNMENTS_RE.search(output)
    parse_status = "ok" if rate_val is not None else "parse_failed"
    return UsageInfo(
        balance_ccu=float(bal_m.group(1)) if bal_m else None,
        rate_ccu_per_hour=rate_val,
        active_assignments=int(assign_m.group(1)) if assign_m else None,
        raw_output=output.strip(),
        parse_status=parse_status,
    )


def parse_drive_show_authorized(returncode: int, output: str) -> bool:
    """Strictly determine whether `colab drive show` reports saved DriveFS OAuth credentials."""
    if returncode != 0:
        return False
    text = output.strip()
    if not text:
        return False
    low = text.lower()
    if any(marker in low for marker in ("empty (run", "no refresh token", "no such command", "missing")):
        return False
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        if parsed.get("refresh_token"):
            return True
        scopes = parsed.get("scopes")
        return bool(isinstance(scopes, list) and any("drive" in str(s).lower() for s in scopes))
    return "drive" in low or "refresh_token" in low


def extract_google_consent_url(text: str) -> str | None:
    """Extract a strictly validated Google OAuth consent URL from `colab drive consent` output."""
    match = GOOGLE_OAUTH_URL_RE.search(text)
    if not match:
        return None
    candidate = match.group(0).rstrip(".,);]")
    parsed = urlparse(candidate)
    if parsed.scheme != "https" or parsed.netloc != "accounts.google.com":
        return None
    if not parsed.path.startswith("/o/oauth2/"):
        return None
    return candidate


def _prepare_consent_env(*, open_browser: bool) -> dict[str, str]:
    """Build subprocess env for `colab drive consent` without IDE browser-hook interference."""
    env = ensure_loopback_no_proxy()
    env["PYTHONUNBUFFERED"] = "1"
    if not open_browser:
        env.pop("BROWSER", None)
    else:
        browser = env.get("BROWSER", "")
        if any(marker in browser for marker in ("AUTH_URL", "process.stderr", "process.stdout")):
            env.pop("BROWSER", None)
    return env


class ColabClient:
    """Executes `google-colab-cli` and `colab-ext` commands cleanly with cross-process locking."""

    def __init__(self, settings: Settings, colab_bin: str | None = None) -> None:
        self.settings = settings
        self._explicit_bin = colab_bin

    def _secrets(self) -> tuple[str, ...]:
        return (self.settings.hf_token,) if self.settings.hf_token else ()

    def find_colab_bin(self) -> str | None:
        if self._explicit_bin:
            return self._explicit_bin
        found = shutil.which("colab")
        if found:
            return found
        fallback = Path.home() / ".local" / "bin" / "colab"
        if fallback.exists() and os.access(fallback, os.X_OK):
            return str(fallback)
        return None

    def require_colab_bin(self) -> str:
        binary = self.find_colab_bin()
        if not binary:
            raise ColabCLIError(
                "未找到 `colab` 命令。请先执行：\n"
                "  make install-cli    # 安装 google-colab-cli\n"
                "  make install-ext    # 安装 colab-ext（零浏览器挂载 Google Drive）"
            )
        return binary

    def resolve_ssh_identity(self) -> Path:
        if self.settings.ssh_identity:
            path = Path(self.settings.ssh_identity).expanduser()
            if not path.is_file():
                raise ColabCLIError(f"指定的 SSH 密钥不存在: {path}")
            return path
        for candidate in (Path.home() / ".ssh" / "id_ed25519", Path.home() / ".ssh" / "id_ecdsa"):
            if candidate.is_file():
                return candidate
        raise ColabCLIError(
            "未找到 ~/.ssh/id_ed25519 或 ~/.ssh/id_ecdsa（Colab 拒绝 RSA 密钥），请先运行: ssh-keygen -t ed25519"
        )

    def _run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        timeout: float | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        binary = self.require_colab_bin()
        cmd = [binary, *args]
        safe_cmd_str = redact_secrets(" ".join(cmd), self._secrets())
        try:
            proc = subprocess.run(
                cmd,
                input=input_text,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
                env=ensure_loopback_no_proxy(),
            )
        except subprocess.TimeoutExpired as exc:
            raise ColabCLIError(f"命令执行超时（{timeout}s）: {safe_cmd_str}") from exc
        except OSError as exc:
            raise ColabCLIError(f"执行命令失败: {safe_cmd_str} -> {redact_secrets(str(exc), self._secrets())}") from exc

        if check and proc.returncode != 0:
            detail = redact_secrets((proc.stderr or proc.stdout or "").strip(), self._secrets())
            raise ColabCLIError(f"命令失败（退出码 {proc.returncode}）: {safe_cmd_str}\n{detail}")
        return proc

    def doctor(self) -> dict[str, Any]:
        colab_bin = self.find_colab_bin()
        ssh_bin = shutil.which("ssh")
        uv_bin = shutil.which("uv")

        ssh_key: str | None = None
        ssh_key_error: str | None = None
        try:
            ssh_key = str(self.resolve_ssh_identity())
        except ColabCLIError as exc:
            ssh_key_error = str(exc)

        ext_ok = False
        ext_detail = "colab 未安装"
        drive_consent_ok = False
        drive_detail = "colab 未安装"

        if colab_bin:
            ext_proc = self._run(["ext", "doctor"], timeout=15, check=False)
            ext_out = (ext_proc.stdout + "\n" + ext_proc.stderr).strip()
            ext_ok = ext_proc.returncode == 0
            ext_detail = ext_out or ("已安装" if ext_ok else "未安装 colab-ext")

            drive_proc = self._run(["drive", "show"], timeout=15, check=False)
            drive_out = (drive_proc.stdout + "\n" + drive_proc.stderr).strip()
            drive_consent_ok = ext_ok and parse_drive_show_authorized(drive_proc.returncode, drive_out)
            drive_detail = "已授权 Google Drive" if drive_consent_ok else (drive_out or "尚未完成 colab drive consent")

        next_steps: list[str] = []
        if not colab_bin:
            next_steps.append("make install-cli")
        if colab_bin and not ext_ok:
            next_steps.append("make install-ext")
        if colab_bin and not drive_consent_ok:
            next_steps.append('no_proxy="localhost,127.0.0.1" colab drive consent')
        if not ssh_key:
            next_steps.append("ssh-keygen -t ed25519")

        return {
            "ready": bool(colab_bin and ssh_bin and ssh_key and ext_ok and drive_consent_ok),
            "colab_cli": {"installed": bool(colab_bin), "path": colab_bin},
            "colab_ext": {"installed": ext_ok, "detail": ext_detail},
            "drive_consent": {"authorized": drive_consent_ok, "detail": drive_detail},
            "ssh": {"installed": bool(ssh_bin), "path": ssh_bin},
            "ssh_key": {"ready": bool(ssh_key), "path": ssh_key, "error": ssh_key_error},
            "uv": {"installed": bool(uv_bin), "path": uv_bin},
            "next_steps": next_steps,
        }

    def ensure_drive_ready(self) -> None:
        """Fail fast with clear Chinese instructions if colab-ext or Drive OAuth consent is missing."""
        ext_proc = self._run(["ext", "doctor"], timeout=15, check=False)
        if ext_proc.returncode != 0:
            raise ColabCLIError(
                "尚未安装 colab-ext（Google Drive 静默挂载扩展）。\n"
                "请在终端执行一次：\n"
                "  make install-ext\n"
                '  no_proxy="localhost,127.0.0.1" colab drive consent'
            )
        drive_proc = self._run(["drive", "show"], timeout=15, check=False)
        drive_out = (drive_proc.stdout + "\n" + drive_proc.stderr).strip()
        if not parse_drive_show_authorized(drive_proc.returncode, drive_out):
            raise ColabCLIError(
                "尚未完成 Google Drive 一次性授权，无法挂载 Google Drive。\n"
                "请点击页面上方「一键授权 Google Drive」按钮，或在终端执行：\n"
                '  no_proxy="localhost,127.0.0.1" colab drive consent\n'
                "（在弹出的 Google 授权页勾选 Google Drive 权限并允许即可，以后永久免浏览器静默挂载）"
            )

    def drive_consent(
        self,
        *,
        log: Callable[[str], None] | None = None,
        timeout: float = 300.0,
        open_browser: bool = True,
        on_consent_url: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Run one-time `colab drive consent` (localhost loopback callback) and stream logs/auth URL."""
        binary = self.require_colab_bin()
        ext_proc = self._run(["ext", "doctor"], timeout=15, check=False)
        if ext_proc.returncode != 0:
            raise ColabCLIError("尚未安装 colab-ext，请先在终端执行 `make install-ext`。")

        def _emit(msg: str) -> None:
            if log is not None:
                log(msg)

        if open_browser:
            _emit("正在启动 Google Drive 一次性 OAuth 授权（将自动打开本机浏览器，请在页面中勾选 Google Drive 权限并点击允许）...")
        else:
            _emit("正在启动 Google Drive 一次性 OAuth 授权（正在获取授权链接并准备弹窗）...")

        cmd = [binary, "drive", "consent"]
        if not open_browser:
            cmd.append("--no-browser")

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            start_new_session=True,
            env=_prepare_consent_env(open_browser=open_browser),
        )
        lines: list[str] = []
        consent_url: str | None = None
        deadline = time.monotonic() + max(30.0, timeout)
        sel = selectors.DefaultSelector()

        def _terminate_proc() -> None:
            if proc.poll() is not None:
                return
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            except OSError:
                proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait(timeout=3)

        def _process_line(raw_line: bytes) -> None:
            nonlocal consent_url
            decoded = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            clean = redact_secrets(decoded, self._secrets())
            if not clean:
                return
            if consent_url is None:
                extracted = extract_google_consent_url(clean)
                if extracted:
                    consent_url = extracted
                    if on_consent_url is not None:
                        on_consent_url(extracted)
            if "AUTH_URL__" in clean:
                return
            lines.append(clean)
            _emit(clean)

        try:
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            sel.register(fd, selectors.EVENT_READ)
            buf = b""
            eof = False
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    _terminate_proc()
                    _emit("已取消 Google Drive 授权并关闭本地回调监听。")
                    raise DriveConsentCancelledError("用户取消了 Google Drive 授权。")

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    _terminate_proc()
                    raise ColabCLIError(f"等待 Google Drive 浏览器授权超时（{int(timeout)}s），请重试并在浏览器点击允许。")

                events = sel.select(timeout=min(0.25, remaining))
                if events:
                    chunk = os.read(fd, 4096)
                    if not chunk:
                        eof = True
                    else:
                        buf += chunk
                        while b"\n" in buf:
                            raw_line, buf = buf.split(b"\n", 1)
                            _process_line(raw_line)
                            if cancel_event is not None and cancel_event.is_set():
                                _terminate_proc()
                                _emit("已取消 Google Drive 授权并关闭本地回调监听。")
                                raise DriveConsentCancelledError("用户取消了 Google Drive 授权。")
                if eof:
                    if buf:
                        _process_line(buf)
                        buf = b""
                    break
                if not events and proc.poll() is not None:
                    # Drain any remaining bytes after process exit.
                    while True:
                        tail_chunk = os.read(fd, 4096)
                        if not tail_chunk:
                            break
                        buf += tail_chunk
                    for raw_line in buf.splitlines():
                        _process_line(raw_line)
                    break
            rc = proc.wait(timeout=5)
        except BaseException:
            _terminate_proc()
            raise
        finally:
            sel.close()

        if rc != 0:
            tail = "\n".join(lines[-20:])
            raise ColabCLIError(f"Google Drive 授权失败（退出码 {rc}）：\n{tail}")

        drive_proc = self._run(["drive", "show"], timeout=15, check=False)
        drive_out = (drive_proc.stdout + "\n" + drive_proc.stderr).strip()
        if not parse_drive_show_authorized(drive_proc.returncode, drive_out):
            raise ColabCLIError(f"授权流程已结束，但未检测到有效的 Google Drive 凭据：\n{drive_out}")
        _emit("Google Drive 一次性授权成功！现在可以直接使用「0 CCU 下载到 Drive」和「扫描 Drive 缓存」。")
        return {"authorized": True, "detail": drive_out}

    def usage(self) -> UsageInfo:
        proc = self._run(["usage"], timeout=30)
        return parse_usage_output((proc.stdout or "") + "\n" + (proc.stderr or ""))

    def sessions(self) -> list[SessionInfo]:
        proc = self._run(["sessions"], timeout=30)
        return parse_sessions_output((proc.stdout or "") + "\n" + (proc.stderr or ""))

    def inspect_session(self, session: str) -> SessionInfo:
        clean_session = validate_safe_identifier(session, "会话名称")
        proc = self._run(["status", "-s", clean_session], timeout=30, check=False)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if f"Session '{clean_session}' not found." in combined:
            return SessionInfo(name=clean_session, exists=False)
        if proc.returncode != 0:
            raise ColabCLIError(
                f"查询会话 '{clean_session}' 状态失败（退出码 {proc.returncode}）：\n"
                f"{redact_secrets(combined.strip(), self._secrets())}"
            )
        for line in combined.splitlines():
            if f"[{clean_session}] " in line:
                parsed = parse_session_line(line)
                if parsed is not None:
                    return parsed
        raise ColabCLIError(
            f"无法识别 `colab status -s {clean_session}` 输出，已中止以避免误判：\n{combined.strip()}"
        )

    def ensure_session(
        self,
        session: str,
        gpu: str = "CPU",
        *,
        on_locked: Callable[[SessionInfo, bool], None] | None = None,
    ) -> tuple[SessionInfo, bool]:
        """Ensure session exists with exact target hardware; acquires caller lease under the session lock
        and verifies compensating stop across BOTH session name and endpoint (including `[?]` anonymous rows)."""
        clean_session = validate_safe_identifier(session, "会话名称")
        want_gpu = normalize_gpu(gpu)
        lock_path = self.settings.state_dir / "locks" / f"session_{clean_session}.lock"

        with file_lock(lock_path):
            info = self.inspect_session(clean_session)
            if not info.exists:
                before_endpoints: set[str] | None = None
                try:
                    before_endpoints = {s.endpoint for s in self.sessions() if s.endpoint}
                except ColabCLIError:
                    before_endpoints = None

                args = ["new", "-s", clean_session]
                if want_gpu != "CPU":
                    args.extend(["--gpu", want_gpu])

                created_endpoint = ""
                try:
                    self._run(args, timeout=180)
                    after = self.inspect_session(clean_session)
                    if after.endpoint:
                        created_endpoint = after.endpoint
                    if not after.exists or not after.endpoint:
                        raise ColabCLIError(
                            f"已申请会话 '{clean_session}'，但 status 查询仍不可见或缺少 endpoint。"
                        )
                    if on_locked is not None:
                        on_locked(after, True)
                    return after, True
                except BaseException as exc:
                    # Compensating stop + release verification across BOTH session name and endpoint
                    # (catches `[?]` anonymous endpoints & partial `colab new` failures!).
                    stop_proc = self._run(["stop", "-s", clean_session], timeout=60, check=False)
                    stop_detail = redact_secrets((stop_proc.stderr or stop_proc.stdout or "").strip(), self._secrets())
                    stop_not_found = (
                        f"session '{clean_session}' not found" in stop_detail.lower()
                        or "not found" in stop_detail.lower()
                    )
                    cleanup_issue = ""
                    if stop_proc.returncode != 0 and not stop_not_found:
                        cleanup_issue = f"补偿停机命令失败（退出码 {stop_proc.returncode}）：{stop_detail}"
                    else:
                        try:
                            rem = self.sessions()
                            rem_eps = {s.endpoint for s in rem if s.endpoint}
                            if created_endpoint and created_endpoint in rem_eps:
                                cleanup_issue = (
                                    f"补偿停机后原实例 endpoint ({created_endpoint}) 仍出现在活跃列表中"
                                    "（可能已失去本地会话名映射并显示为 [?]）"
                                )
                            elif any(s.name == clean_session for s in rem):
                                cleanup_issue = f"补偿停机后会话 '{clean_session}' 仍出现在活跃列表中"
                            elif not created_endpoint:
                                if before_endpoints is not None:
                                    unexpected_new = sorted(rem_eps - before_endpoints)
                                    if unexpected_new:
                                        cleanup_issue = (
                                            f"补偿停机后检测到新增活跃实例 endpoint ({', '.join(unexpected_new)})，"
                                            "可能是本次新建但未写入本地映射的计费实例"
                                        )
                                elif rem:
                                    cleanup_issue = (
                                        "新建过程未能获取实例 endpoint 且缺少创建前快照，当前后端仍有活跃实例，"
                                        "无法确认本次分配是否已释放"
                                    )
                        except ColabCLIError as verify_exc:
                            cleanup_issue = f"补偿停机后无法通过 `colab sessions` 核验释放：{verify_exc}"
                    if cleanup_issue:
                        ep_hint = f" (endpoint={created_endpoint})" if created_endpoint else ""
                        raise ColabCLIError(
                            f"新建会话 '{clean_session}'{ep_hint} 过程失败（{exc}），且自动回收未确认成功（{cleanup_issue}），"
                            f"该实例可能仍在计费，请立即手动检查 `colab sessions` 并释放！"
                        ) from exc
                    if want_gpu != "CPU" and "超时" in str(exc):
                        raise ColabCLIError(
                            f"{exc}\n"
                            f"（已核验后端未新增计费实例。提示：Colab 当前代理区域对 {want_gpu} 显卡可能暂时缺卡或响应超时，"
                            "建议先改选 T4 或切换代理节点后再试。）"
                        ) from exc
                    raise

            actual_gpu = (info.hardware or "UNKNOWN").upper()
            if actual_gpu != want_gpu:
                raise ColabCLIError(
                    f"已有会话 '{clean_session}' 的硬件是 {actual_gpu}，与目标 {want_gpu} 不一致。"
                    f"请先执行 `cws machine stop -s {clean_session}` 释放旧实例，或换一个新的会话名。"
                )
            if on_locked is not None:
                on_locked(info, False)
            return info, False

    def stop_session(
        self,
        session: str,
        *,
        expected_endpoint: str = "",
        only_if_endpoint: str = "",
        pre_stop_check: Callable[[SessionInfo], bool] | None = None,
        verify_retries: int = 3,
        verify_delay: float = 2.0,
    ) -> dict[str, Any]:
        """Stop target session and verify its endpoint disappears from active backend list.

        When `only_if_endpoint` is specified (for failure rollback), refuses to stop the session if a
        different endpoint now occupies that session name.
        When `pre_stop_check` is specified, evaluates it atomically under the same session lock right before
        calling `colab stop`; returning False skips stop (e.g. another concurrent task holds an active lease).
        """
        clean_session = validate_safe_identifier(session, "会话名称")
        lock_path = self.settings.state_dir / "locks" / f"session_{clean_session}.lock"

        with file_lock(lock_path):
            info = self.inspect_session(clean_session)
            if not info.exists:
                remaining = self.sessions()
                usage_info, usage_status = self._safe_usage()
                check_ep = only_if_endpoint or expected_endpoint
                if check_ep:
                    active_eps = {s.endpoint for s in remaining if s.endpoint}
                    if check_ep in active_eps:
                        raise ColabCLIError(
                            f"会话名 '{clean_session}' 已不在本地状态，但历史记录的实例 endpoint "
                            f"({check_ep}) 仍处于活跃状态，可能仍在计费！请立即手动检查 `colab sessions`。"
                        )
                return {
                    "session": clean_session,
                    "already_stopped": True,
                    "skipped_endpoint_mismatch": False,
                    "skipped_active_leases": False,
                    "endpoint": check_ep,
                    "endpoint_verified_gone": True,
                    "hardware": "",
                    "remaining_sessions": [s.to_dict() for s in remaining],
                    "usage": usage_info.to_dict() if usage_info else None,
                    "usage_query_status": usage_status,
                }

            target_endpoint = info.endpoint
            if not target_endpoint:
                raise ColabCLIError(
                    f"无法从 `colab status` 输出解析会话 '{clean_session}' 的实例 endpoint，已中止停机以免漏检计费。"
                )

            if only_if_endpoint and target_endpoint != only_if_endpoint:
                return {
                    "session": clean_session,
                    "already_stopped": False,
                    "skipped_endpoint_mismatch": True,
                    "skipped_active_leases": False,
                    "endpoint": only_if_endpoint,
                    "current_endpoint": target_endpoint,
                    "endpoint_verified_gone": False,
                    "hardware": info.hardware,
                    "remaining_sessions": [],
                    "usage": None,
                    "usage_query_status": "skipped",
                }

            if pre_stop_check is not None and not pre_stop_check(info):
                return {
                    "session": clean_session,
                    "already_stopped": False,
                    "skipped_endpoint_mismatch": False,
                    "skipped_active_leases": True,
                    "endpoint": target_endpoint,
                    "endpoint_verified_gone": False,
                    "hardware": info.hardware,
                    "remaining_sessions": [],
                    "usage": None,
                    "usage_query_status": "skipped",
                }

            self._run(["stop", "-s", clean_session], timeout=60)

            released = False
            remaining: list[SessionInfo] = []
            for attempt in range(max(1, verify_retries)):
                remaining = self.sessions()
                active_endpoints = {s.endpoint for s in remaining if s.endpoint}
                if target_endpoint not in active_endpoints:
                    released = True
                    break
                if attempt + 1 < verify_retries and verify_delay > 0:
                    time.sleep(verify_delay)

            usage_info, usage_status = self._safe_usage()
            if not released:
                raise ColabCLIError(
                    f"目标实例 '{clean_session}' ({target_endpoint}) 仍出现在后端活跃列表中，可能仍在计费，请立即手动检查！"
                )

            return {
                "session": clean_session,
                "already_stopped": False,
                "skipped_endpoint_mismatch": False,
                "skipped_active_leases": False,
                "endpoint": target_endpoint,
                "endpoint_verified_gone": True,
                "hardware": info.hardware,
                "remaining_sessions": [s.to_dict() for s in remaining],
                "usage": usage_info.to_dict() if usage_info else None,
                "usage_query_status": usage_status,
            }

    def _safe_usage(self) -> tuple[UsageInfo | None, str]:
        try:
            info = self.usage()
            return info, info.parse_status
        except ColabCLIError:
            return None, "query_failed"

    def mount_drive(self, session: str, *, readonly: bool = False, force: bool = False) -> dict[str, Any]:
        """Mount Google Drive headlessly via `colab-ext` and create a local writable alias (safe for readonly)."""
        clean_session = validate_safe_identifier(session, "会话名称")
        args = ["drive", "mount", "-s", clean_session]
        if readonly:
            args.append("--readonly")
        if force:
            args.extend(["--force", "--purge-state"])
        try:
            proc = self._run(args, timeout=120)
        except ColabCLIError as exc:
            msg = str(exc).lower()
            if "no such command 'drive'" in msg:
                raise ColabCLIError(
                    "尚未安装 colab-ext，无法执行 `colab drive mount`。"
                    "请先在终端运行 `make install-ext`，再完成一次性授权 `colab drive consent`。"
                ) from exc
            if "no refresh token" in msg or "run `consent`" in msg or "dfs_credentials" in msg:
                raise ColabCLIError(
                    "Google Drive 尚未完成一次性授权。请点击页面上方「一键授权 Google Drive」，"
                    '或在终端执行 `no_proxy="localhost,127.0.0.1" colab drive consent`。'
                ) from exc
            raise

        alias_path = self.settings.drive_mount_root
        check_code = (
            "import os, pathlib\n"
            "candidates = ['/content/drive/MyDrive', '/content/drive/My Drive']\n"
            "real_dir = next((c for c in candidates if os.path.isdir(c)), None)\n"
            f"alias = pathlib.Path({alias_path!r})\n"
            "alias.parent.mkdir(parents=True, exist_ok=True)\n"
            "if real_dir:\n"
            f"    if not {bool(readonly)!r} and real_dir == '/content/drive/My Drive' and not os.path.exists('/content/drive/MyDrive'):\n"
            "        try:\n"
            "            os.symlink(real_dir, '/content/drive/MyDrive')\n"
            "        except OSError:\n"
            "            pass\n"
            "    if alias.is_symlink():\n"
            "        alias.unlink()\n"
            "    if not alias.exists():\n"
            "        os.symlink(real_dir, str(alias))\n"
            "print('DRIVE_READY=' + str(bool(real_dir and os.path.isdir(str(alias)))))\n"
            "print('DRIVE_REAL=' + str(real_dir or ''))\n"
        )
        check_proc = self.exec_python(clean_session, check_code, timeout=30)
        combined = (check_proc.stdout or "") + "\n" + (check_proc.stderr or "")
        if "DRIVE_READY=True" not in combined:
            raise ColabCLIError(
                "Google Drive 挂载后未检测到 MyDrive / My Drive 目录，请检查 `colab drive consent` 授权状态。\n"
                f"{combined.strip()}"
            )
        return {
            "session": clean_session,
            "mounted": True,
            "readonly": readonly,
            "mount_path": alias_path,
            "output": (proc.stdout or "").strip(),
        }

    def install_packages(self, session: str, packages: Sequence[str], *, timeout: float = 600) -> str:
        """Install validated pip package specs safely over SSH (avoiding upstream `colab install` Python interpolation)."""
        clean_session = validate_safe_identifier(session, "会话名称")
        if not packages:
            return ""
        validated = [validate_pip_package_spec(p) for p in packages]
        proc = self.ssh_run(
            clean_session,
            'python3 -m pip install -q --no-input -- "$@"',
            args=validated,
            timeout=timeout,
        )
        return (proc.stdout or "").strip()

    def upload(self, session: str, local_path: Path, remote_path: str, *, timeout: float = 300) -> str:
        clean_session = validate_safe_identifier(session, "会话名称")
        if not local_path.exists():
            raise ColabCLIError(f"待上传本地文件不存在: {local_path}")
        proc = self._run(["upload", "-s", clean_session, str(local_path), remote_path], timeout=timeout)
        return (proc.stdout or "").strip()

    def exec_python(self, session: str, code: str, *, timeout: float = 60) -> subprocess.CompletedProcess[str]:
        clean_session = validate_safe_identifier(session, "会话名称")
        return self._run(
            ["exec", "-s", clean_session, "--timeout", str(int(timeout))],
            input_text=code,
            timeout=timeout + 15,
        )

    def ssh_run(
        self,
        session: str,
        bash_script: str,
        *,
        args: Sequence[str] = (),
        timeout: float = 300,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        clean_session = validate_safe_identifier(session, "会话名称")
        ssh_key = self.resolve_ssh_identity()
        cmd = ["ssh", "-i", str(ssh_key), "-s", clean_session, "--", "bash", "-s", "--", *args]
        return self._run(cmd, input_text=bash_script, timeout=timeout, check=check)

    def tail_remote_log(self, session: str, remote_log: str = "/content/server.log", lines: int = 80) -> str:
        clean_session = validate_safe_identifier(session, "会话名称")
        safe_lines = max(1, min(int(lines), 1000))
        code = (
            "import pathlib\n"
            f"p = pathlib.Path({remote_log!r})\n"
            "if not p.exists():\n"
            "    print(f'[log missing: {p}]')\n"
            "else:\n"
            f"    content = p.read_text(encoding='utf-8', errors='replace').splitlines()[-{safe_lines}:]\n"
            "    print('\\n'.join(content))\n"
        )
        proc = self.exec_python(clean_session, code, timeout=30)
        return redact_secrets((proc.stdout or "").strip(), self._secrets())
