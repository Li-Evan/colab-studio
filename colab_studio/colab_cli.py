"""Safe, testable wrapper around `google-colab-cli` and `colab-ext`."""

from __future__ import annotations

import hashlib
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

from colab_studio.config import GPU_CATALOG, Settings, ensure_loopback_no_proxy, normalize_gpu, validate_safe_identifier
from colab_studio.locking import cancellable_file_lock, file_lock, redact_secrets
from colab_studio.network import _read_regular_file_tail, parse_colab_endpoint_region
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
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _strip_ansi(text: str) -> str:
    return ANSI_ESCAPE_RE.sub("", text)


def _parse_drive_failed_payload(detail: str) -> dict[str, Any] | None:
    text = _strip_ansi(detail or "").strip()
    marker = "[drive] FAILED:"
    idx = text.find(marker)
    if idx == -1:
        return None
    after = text[idx + len(marker) :].lstrip()
    if not after.startswith("{"):
        return None
    try:
        payload, _ = json.JSONDecoder().raw_decode(after)
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _is_transient_drive_mount_error(detail: str) -> bool:
    low = _strip_ansi(detail or "").lower()
    permanent_markers = (
        "no such command 'drive'",
        "no refresh token",
        "run `consent`",
        "dfs_credentials",
        "invalid_grant",
        "unauthorized",
        "forbidden",
        "lacks the drive",
        "drive scope",
        "insufficient",
        "permission denied",
    )
    if any(marker in low for marker in permanent_markers):
        return False

    payload = _parse_drive_failed_payload(detail)
    if payload is not None:
        stage = str(payload.get("stage") or "").strip().lower()
        err_blob = (str(payload.get("error") or "") + " " + str(payload.get("hint") or "")).lower()
        if stage in ("token", "auth", "consent", "creds", "credentials"):
            return False
        if any(marker in err_blob for marker in (*permanent_markers, "scope", "consent")):
            return False
        return stage in ("drive", "teardown", "mount")

    return any(marker in low for marker in ("drivefs", "mountpoint still mounted"))


def _summarize_drive_mount_error(raw_detail: str) -> str:
    """Turn verbose colab-ext DriveFS C++ dumps into a concise, actionable Chinese error."""
    text = _strip_ansi(raw_detail or "").strip()
    payload = _parse_drive_failed_payload(text)
    if payload is not None:
        stage = str(payload.get("stage") or "unknown").strip()
        rc = payload.get("rc")
        err = str(payload.get("error") or "").strip()
        hint = str(payload.get("hint") or "").strip()
        parts = [f"Google Drive 挂载失败（阶段: {stage}" + (f"，退出码: {rc}" if rc is not None else "") + "）。"]
        if err:
            parts.append(f"原因：{err}")
        else:
            parts.append("可能是 DriveFS 瞬态初始化异常或并发冲突，建议重试或重启该会话后再试。")
        if hint:
            parts.append(f"建议：{hint}")
        return " ".join(parts)

    clean_lines = [line.strip() for line in text.splitlines() if line.strip()]
    snippet = " | ".join(clean_lines[:3])
    if len(snippet) > 360:
        snippet = snippet[:357] + "..."
    return f"Google Drive 挂载失败：{snippet or '未知错误'}"


_NETWORK_DROP_MARKERS: tuple[str, ...] = (
    "proxyerror",
    "unable to connect to proxy",
    "remotedisconnected",
    "remote end closed connection",
    "connectionreseterror",
    "connection aborted",
    "sslerror",
    "connectionerror",
    "brokenpipeerror",
)


def _has_network_drop_marker(text: str) -> bool:
    low = _strip_ansi(text or "").lower()
    return any(marker in low for marker in _NETWORK_DROP_MARKERS)


def _compact_cli_error(raw_detail: str, *, include_retry_hint: bool = True) -> str:
    """Strip bulky Rich/Python tracebacks from CLI failures and translate proxy/network drops cleanly."""
    clean = _strip_ansi(raw_detail or "").strip()
    if not clean:
        return "未知错误"

    low = clean.lower()
    if _has_network_drop_marker(clean):
        tags: list[str] = []
        if "proxyerror" in low or "unable to connect to proxy" in low:
            tags.append("ProxyError")
        if "remotedisconnected" in low or "remote end closed connection" in low:
            tags.append("RemoteDisconnected")
        elif "connectionreseterror" in low:
            tags.append("ConnectionResetError")
        elif "sslerror" in low:
            tags.append("SSLError")
        elif "connectionerror" in low:
            tags.append("ConnectionError")
        elif "brokenpipeerror" in low:
            tags.append("BrokenPipeError")
        tag_str = f"（{' / '.join(tags)}）" if tags else ""
        retry_suffix = "；请等代理稳定后重试。" if include_retry_hint else ""
        return f"代理或网络连接在请求中途中断{tag_str}，通常是开卡过程中切换代理节点或代理波动导致{retry_suffix}"

    # Strip Rich box-drawing traceback frame blocks (`╭─...Traceback...╰─...╯`)
    lines = clean.splitlines()
    last_box_end = -1
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("╰") and "─" in line:
            last_box_end = idx
    if last_box_end != -1:
        tail = [
            ln.strip()
            for ln in lines[last_box_end + 1 :]
            if ln.strip() and not ln.strip().startswith("[colab] Creating session")
        ]
        if tail:
            summary = " ".join(tail)
            return summary[:360] + ("..." if len(summary) > 360 else "")

    # Strip plain Python tracebacks (`Traceback (most recent call last): ...`) keeping the final exception line.
    last_tb_idx = -1
    for idx, line in enumerate(lines):
        if line.strip().startswith("Traceback (most recent call last):"):
            last_tb_idx = idx
    if last_tb_idx != -1:
        for raw_ln in lines[last_tb_idx + 1 :]:
            stripped = raw_ln.strip()
            if not stripped:
                continue
            if raw_ln.startswith((" ", "\t")) or stripped.startswith('File "'):
                continue
            return stripped[:360] + ("..." if len(stripped) > 360 else "")

    return clean


def _friendly_assign_error(want_gpu: str, raw_detail: str) -> str | None:
    """Translate definite upstream `colab new` rejection responses (503/412/400) into Chinese guidance.

    NOTE: Never translate ReadTimeout, ProxyError/RemoteDisconnected, 502 Bad Gateway, or 504 Gateway Timeout here —
    those leave backend allocation outcome uncertain and must stay in the unconfirmed-billing path unless
    release is explicitly confirmed!
    """
    low = _strip_ansi(raw_detail or "").lower()
    if _has_network_drop_marker(low) or any(
        m in low for m in ("http 502", "http 504", "bad gateway", "gateway timeout")
    ):
        return None
    if any(m in low for m in ("http 503", "service unavailable", "capacity for this runtime")):
        if want_gpu == "CPU":
            return "Colab 全球池 CPU 运行时暂时不可用（后端返回 HTTP 503，已核验未新增计费实例），请稍后重试。"
        alt = "建议先改选 T4（通常可秒开），或错峰稍后再试。" if want_gpu != "T4" else "请稍后再试。"
        return (
            f"Colab 全球池当前申请 {want_gpu} 失败（后端返回 HTTP 503，通常是该档位暂时缺卡或高峰排队，"
            f"已核验未开出计费实例）。{alt}"
        )
    if any(m in low for m in ("too many active sessions", "precondition failed", "allocation refused")):
        return (
            f"Colab 拒绝分配 {want_gpu}（当前活跃会话已达上限或该档位暂被限流，已核验未新增计费实例）。"
            "请先关闭闲置机器后再试。"
        )
    if any(m in low for m in ("backend rejected accelerator", "quota or entitlement")):
        return f"当前 Colab 账号暂不支持分配 {want_gpu}（已核验未新增计费实例），建议改选 T4 或其他可用显卡。"
    return None


def _is_explicit_503_rejection(raw_detail: str) -> bool:
    """Return True ONLY when a single `colab new` attempt explicitly returned HTTP 503 without timeout/502/504/network drop/retry."""
    low = _strip_ansi(raw_detail or "").lower()
    if _has_network_drop_marker(low) or any(
        m in low
        for m in (
            "http 502",
            "http 504",
            "bad gateway",
            "gateway timeout",
            "timed out",
            "readtimeout",
            "超时",
            "retrying",
        )
    ):
        return False
    return "http 503" in low or "service unavailable" in low


class ColabCLIError(RuntimeError):
    """Raised when a google-colab-cli or colab-ext invocation fails."""


class TaskCancelledError(ColabCLIError):
    """Raised when a running Colab CLI operation is cooperatively cancelled by the user."""


class DriveConsentCancelledError(TaskCancelledError):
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
    region: str = ""
    zone: str = ""
    region_label: str = ""

    def __post_init__(self) -> None:
        if self.endpoint and not self.region:
            info = parse_colab_endpoint_region(self.endpoint)
            self.region = info["region"]
            self.zone = info["zone"]
            self.region_label = info["region_label"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_effective_cpu_session(info: SessionInfo) -> bool:
    """Return True only when a session is genuinely CPU (rejecting contradictory Hardware=CPU + Variant=GPU/TPU)."""
    hw = (getattr(info, "hardware", "") or "").strip().upper()
    variant = (getattr(info, "variant", "") or "").strip().upper()
    return hw == "CPU" and variant not in ("GPU", "TPU")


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


_SAFE_ACCOUNT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,63}$")


def _pin_account_args(pin_account: str) -> list[str]:
    clean = (pin_account or "").strip()
    if not clean:
        return []
    if not _SAFE_ACCOUNT_RE.match(clean):
        raise ValueError(f"非法账号名 '{pin_account}'")
    return ["-a", clean]


def is_unsupported_account_flag_error(text: str) -> bool:
    low = _strip_ansi(text or "").lower()
    return any(
        marker in low
        for marker in (
            "no such option: -a",
            "no such option: --account",
            "unrecognized arguments: -a",
            "unknown option: -a",
            "unknown option '-a'",
        )
    )


def _colab_cli_config_dir(env: dict[str, str] | None = None) -> Path:
    effective_env = os.environ if env is None else env
    # Match `colab-ext` `config_dir()` verbatim (do NOT strip significant trailing whitespace in paths).
    base = effective_env.get("COLAB_CLI_CONFIG_DIR") or "~/.config/colab-cli"
    return Path(os.path.abspath(os.path.expanduser(base)))


def read_active_colab_account_identity(
    accounts_path: Path | None = None,
    *,
    env: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Read `(profile_name, fingerprint)` of the active Colab compute account from `<COLAB_CLI_CONFIG_DIR>/accounts.json`."""
    effective_env = os.environ if env is None else env
    path = accounts_path or (_colab_cli_config_dir(effective_env) / "accounts.json")
    raw_bytes = _read_regular_file_tail(path, max_bytes=256 * 1024)
    if not raw_bytes:
        return "", ""
    try:
        parsed = json.loads(raw_bytes.decode("utf-8", errors="ignore"))
    except ValueError:
        return "", ""
    if not isinstance(parsed, dict):
        return "", ""
    accounts = parsed.get("accounts")
    if not isinstance(accounts, dict) or not accounts:
        return "", ""

    requested = str(effective_env.get("COLAB_ACCOUNT") or "").strip()
    chosen_key = ""
    chosen_entry: dict[str, Any] | None = None

    if requested:
        if isinstance(accounts.get(requested), dict):
            chosen_key = requested
            chosen_entry = accounts[requested]
        else:
            req_low = requested.lower()
            for key, entry in accounts.items():
                if isinstance(entry, dict) and str(entry.get("email") or "").strip().lower() == req_low:
                    chosen_key = str(key)
                    chosen_entry = entry
                    break
        if chosen_entry is None:
            return "", ""
    else:
        active_key = str(parsed.get("active") or "").strip()
        if active_key and isinstance(accounts.get(active_key), dict):
            chosen_key = active_key
            chosen_entry = accounts[active_key]
        else:
            return "", ""

    uid = str(chosen_entry.get("user_id") or "").strip()
    email = str(chosen_entry.get("email") or "").strip().lower()
    if uid:
        identity = f"uid:{uid}"
    elif email:
        identity = f"email:{email}"
    else:
        # Never authorize pruning from a reusable local profile name like "default" alone.
        return "", ""
    return chosen_key, hashlib.sha256(f"colab:{identity}".encode()).hexdigest()[:16]


def read_active_colab_account_fingerprint(
    accounts_path: Path | None = None,
    *,
    env: dict[str, str] | None = None,
) -> str:
    """Read active Colab compute account fingerprint from `<COLAB_CLI_CONFIG_DIR>/accounts.json` (read-only, symlink-safe)."""
    _, fp = read_active_colab_account_identity(accounts_path=accounts_path, env=env)
    return fp


def parse_drive_account_fingerprint(output: str) -> str:
    """Derive a privacy-safe 16-char hash from `colab drive show` output to isolate caches across accounts."""
    text = (output or "").strip()
    if not text:
        return ""
    identity = ""
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        user_id = str(parsed.get("user_id") or "").strip()
        email = str(parsed.get("email") or "").strip().lower()
        account = str(parsed.get("account") or "").strip()
        drive_account = str(parsed.get("drive_account") or "").strip()
        store = str(parsed.get("store") or "").strip()
        if user_id:
            identity = f"uid:{user_id}"
        elif email:
            identity = f"email:{email}"
        elif account or drive_account:
            identity = f"acct:{account}:{drive_account}:{store}"
    if not identity:
        identity = f"raw:{text}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]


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
        self._drive_fp_cache: tuple[float, str] | None = None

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
        cancel_event: threading.Event | None = None,
        env_defaults: dict[str, str] | None = None,
        env_overrides: dict[str, str] | None = None,
        on_line: Callable[[str], None] | None = None,
        heartbeat_sec: float | None = None,
        on_heartbeat: Callable[[float], None] | None = None,
        on_spawn: Callable[[], None] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        binary = self.require_colab_bin()
        cmd = [binary, *args]
        safe_cmd_str = redact_secrets(" ".join(cmd), self._secrets())
        run_env = ensure_loopback_no_proxy()
        if env_defaults:
            for key, val in env_defaults.items():
                run_env.setdefault(key, val)
        if env_overrides:
            for key, val in env_overrides.items():
                run_env[key] = val
        if on_line is not None:
            run_env.setdefault("PYTHONUNBUFFERED", "1")

        use_streaming = cancel_event is not None or on_line is not None or on_heartbeat is not None
        if use_streaming:
            if cancel_event is not None and cancel_event.is_set():
                raise TaskCancelledError("任务已取消")
            if on_spawn is not None:
                on_spawn()
            try:
                child = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                    start_new_session=True,
                    env=run_env,
                )
            except OSError as exc:
                raise ColabCLIError(f"执行命令失败: {safe_cmd_str} -> {redact_secrets(str(exc), self._secrets())}") from exc

            start_ts = time.monotonic()
            last_activity = start_ts
            deadline = (start_ts + timeout) if timeout is not None else None
            stdout_buf = bytearray()
            stderr_buf = bytearray()
            stdout_line_buf = bytearray()
            stderr_line_buf = bytearray()
            stdin_bytes = input_text.encode("utf-8") if input_text is not None else b""
            stdin_pos = 0

            def _emit_stream_lines(buf: bytearray, *, flush_all: bool = False) -> None:
                nonlocal last_activity
                if on_line is None:
                    return
                while True:
                    nl_idx = buf.find(b"\n")
                    if nl_idx == -1:
                        break
                    raw_line = bytes(buf[:nl_idx])
                    del buf[: nl_idx + 1]
                    text_line = _strip_ansi(raw_line.decode("utf-8", errors="replace")).rstrip("\r").strip()
                    if text_line:
                        last_activity = time.monotonic()
                        on_line(redact_secrets(text_line, self._secrets()))
                if flush_all and buf:
                    raw_line = bytes(buf)
                    buf.clear()
                    text_line = _strip_ansi(raw_line.decode("utf-8", errors="replace")).rstrip("\r").strip()
                    if text_line:
                        last_activity = time.monotonic()
                        on_line(redact_secrets(text_line, self._secrets()))

            sel = selectors.DefaultSelector()
            if child.stdin is not None:
                if stdin_bytes:
                    os.set_blocking(child.stdin.fileno(), False)
                    sel.register(child.stdin, selectors.EVENT_WRITE, "stdin")
                else:
                    child.stdin.close()
            if child.stdout is not None:
                os.set_blocking(child.stdout.fileno(), False)
                sel.register(child.stdout, selectors.EVENT_READ, "stdout")
            if child.stderr is not None:
                os.set_blocking(child.stderr.fileno(), False)
                sel.register(child.stderr, selectors.EVENT_READ, "stderr")

            def _group_alive(pgid: int) -> bool:
                try:
                    os.killpg(pgid, 0)
                    return True
                except ProcessLookupError:
                    return False
                except PermissionError:
                    return True
                except OSError:
                    return False

            def _kill_child_group() -> None:
                pgid = child.pid
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                except OSError:
                    if child.poll() is None:
                        child.terminate()
                if child.poll() is None:
                    try:
                        child.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
                grace_deadline = time.monotonic() + 0.3
                while _group_alive(pgid) and time.monotonic() < grace_deadline:
                    time.sleep(0.05)
                if child.poll() is None or _group_alive(pgid):
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    except OSError:
                        if child.poll() is None:
                            child.kill()
                    if child.poll() is None:
                        try:
                            child.wait(timeout=1.0)
                        except subprocess.TimeoutExpired:
                            pass

            def _close_registered(fileobj: Any) -> None:
                try:
                    sel.unregister(fileobj)
                except (KeyError, ValueError):
                    pass
                try:
                    fileobj.close()
                except OSError:
                    pass

            completed_normally = False
            try:
                while child.poll() is None or bool(sel.get_map()):
                    if cancel_event is not None and cancel_event.is_set():
                        _kill_child_group()
                        raise TaskCancelledError("已按请求取消当前操作")
                    now = time.monotonic()
                    if (
                        heartbeat_sec is not None
                        and heartbeat_sec > 0
                        and on_heartbeat is not None
                        and (now - last_activity) >= heartbeat_sec
                    ):
                        last_activity = now
                        on_heartbeat(now - start_ts)
                    wait_sec = 0.05
                    if deadline is not None:
                        remaining = deadline - now
                        if remaining <= 0:
                            _kill_child_group()
                            raise ColabCLIError(f"命令执行超时（{timeout}s）: {safe_cmd_str}")
                        wait_sec = min(wait_sec, remaining)

                    if sel.get_map():
                        events = sel.select(timeout=wait_sec)
                        for key, _mask in events:
                            tag = key.data
                            fobj = key.fileobj
                            fd = fobj.fileno()
                            if tag == "stdin":
                                try:
                                    written = os.write(fd, stdin_bytes[stdin_pos : stdin_pos + 65536])
                                    stdin_pos += written
                                    if stdin_pos >= len(stdin_bytes):
                                        _close_registered(fobj)
                                except BlockingIOError:
                                    pass
                                except (BrokenPipeError, OSError):
                                    _close_registered(fobj)
                            else:
                                try:
                                    chunk = os.read(fd, 8192)
                                except BlockingIOError:
                                    continue
                                except OSError:
                                    _close_registered(fobj)
                                    if tag == "stdout":
                                        _emit_stream_lines(stdout_line_buf, flush_all=True)
                                    else:
                                        _emit_stream_lines(stderr_line_buf, flush_all=True)
                                    continue
                                if not chunk:
                                    _close_registered(fobj)
                                    if tag == "stdout":
                                        _emit_stream_lines(stdout_line_buf, flush_all=True)
                                    else:
                                        _emit_stream_lines(stderr_line_buf, flush_all=True)
                                elif tag == "stdout":
                                    stdout_buf.extend(chunk)
                                    if on_line is not None:
                                        stdout_line_buf.extend(chunk)
                                        _emit_stream_lines(stdout_line_buf)
                                else:
                                    stderr_buf.extend(chunk)
                                    if on_line is not None:
                                        stderr_line_buf.extend(chunk)
                                        _emit_stream_lines(stderr_line_buf)
                    else:
                        time.sleep(wait_sec)
                _emit_stream_lines(stdout_line_buf, flush_all=True)
                _emit_stream_lines(stderr_line_buf, flush_all=True)
                completed_normally = True
            finally:
                if not completed_normally:
                    _kill_child_group()
                for key in list(sel.get_map().values()):
                    _close_registered(key.fileobj)
                sel.close()
                for stream in (child.stdin, child.stdout, child.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
            proc = subprocess.CompletedProcess(
                cmd,
                child.returncode,
                stdout_buf.decode("utf-8", errors="replace"),
                stderr_buf.decode("utf-8", errors="replace"),
            )
        else:
            if on_spawn is not None:
                on_spawn()
            try:
                proc = subprocess.run(
                    cmd,
                    input=input_text,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=False,
                    env=run_env,
                )
            except subprocess.TimeoutExpired as exc:
                raise ColabCLIError(f"命令执行超时（{timeout}s）: {safe_cmd_str}") from exc
            except OSError as exc:
                raise ColabCLIError(f"执行命令失败: {safe_cmd_str} -> {redact_secrets(str(exc), self._secrets())}") from exc

        if check and proc.returncode != 0:
            err_parts = [part.strip() for part in (proc.stderr, proc.stdout) if part and part.strip()]
            detail = redact_secrets("\n".join(err_parts), self._secrets())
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
            drive_acct_fp = parse_drive_account_fingerprint(drive_out) if drive_consent_ok else ""
        else:
            drive_acct_fp = ""
        self._drive_fp_cache = (time.monotonic(), drive_acct_fp)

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
            "drive_consent": {
                "authorized": drive_consent_ok,
                "detail": drive_detail,
                "account_fingerprint": drive_acct_fp,
            },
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
        _emit("Google Drive 一次性授权成功！现在可以直接使用「低耗 CPU 预下载到 Drive」和「扫描 Drive 缓存」。")
        self._drive_fp_cache = None
        return {"authorized": True, "detail": drive_out}

    def active_colab_account_identity(self) -> tuple[str, str]:
        """Return `(profile_name, fingerprint)` of the active Colab compute account, or `('', '')` if unknown."""
        return read_active_colab_account_identity()

    def colab_account_fingerprint_for_profile(self, profile: str) -> str:
        """Resolve the current fingerprint of a specific pinned profile name, or '' if missing/unidentified."""
        clean = (profile or "").strip()
        if not clean:
            return ""
        return read_active_colab_account_fingerprint(env={**os.environ, "COLAB_ACCOUNT": clean})

    def active_colab_account_fingerprint(self) -> str:
        """Return a privacy-safe 16-char fingerprint of the active Colab compute account, or '' if unknown."""
        return read_active_colab_account_fingerprint()

    def drive_account_fingerprint(self, *, force_refresh: bool = False) -> str:
        """Return a privacy-safe hash identifying the currently authorized Google Drive account, or '' if unauthorized."""
        now = time.monotonic()
        if not force_refresh and self._drive_fp_cache is not None and (now - self._drive_fp_cache[0]) < 5.0:
            return self._drive_fp_cache[1]
        if not self.find_colab_bin():
            self._drive_fp_cache = (now, "")
            return ""
        try:
            proc = self._run(["drive", "show"], timeout=15, check=False)
        except ColabCLIError:
            self._drive_fp_cache = (now, "")
            return ""
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if not parse_drive_show_authorized(proc.returncode, combined):
            self._drive_fp_cache = (now, "")
            return ""
        fp = parse_drive_account_fingerprint(proc.stdout or combined)
        self._drive_fp_cache = (now, fp)
        return fp

    def drive_token_and_account(self) -> tuple[str, str]:
        """Atomically mint a Drive access token and derive its matching account fingerprint in one CLI call."""
        proc = self._run(["drive", "token", "--whoami", "--json"], timeout=20, check=False)
        if proc.returncode != 0:
            # Backward fallback for older colab-ext builds without `--whoami`
            proc = self._run(["drive", "token", "--json"], timeout=20, check=False)
        if proc.returncode != 0:
            raise ColabCLIError("无法获取 Google Drive 访问令牌，请确认已完成一次性授权。")
        raw_out = (proc.stdout or "").strip()
        try:
            payload = json.loads(raw_out)
        except ValueError as exc:
            raise ColabCLIError("解析 Google Drive 令牌响应失败") from exc
        token = payload.get("access_token") if isinstance(payload, dict) else None
        if not isinstance(token, str) or not token.strip():
            raise ColabCLIError("Google Drive 令牌响应缺少 access_token")
        fp = ""
        if isinstance(payload, dict) and any(payload.get(k) for k in ("user_id", "email", "account", "drive_account")):
            fp = parse_drive_account_fingerprint(raw_out)
        if fp:
            self._drive_fp_cache = (time.monotonic(), fp)
        return token.strip(), fp

    def drive_access_token(self) -> str:
        """Mint a short-lived Google Drive OAuth access token via `colab drive token --json` (no VM needed)."""
        token, _ = self.drive_token_and_account()
        return token

    def usage(self) -> UsageInfo:
        proc = self._run(["usage"], timeout=30)
        return parse_usage_output((proc.stdout or "") + "\n" + (proc.stderr or ""))

    def sessions(self, *, pin_account: str = "") -> list[SessionInfo]:
        pin_args = _pin_account_args(pin_account)
        overrides = {"COLAB_ACCOUNT": pin_account.strip()} if pin_args else None
        proc = self._run([*pin_args, "sessions"], timeout=30, env_overrides=overrides)
        return parse_sessions_output((proc.stdout or "") + "\n" + (proc.stderr or ""))

    def inspect_session(self, session: str, *, pin_account: str = "") -> SessionInfo:
        clean_session = validate_safe_identifier(session, "会话名称")
        pin_args = _pin_account_args(pin_account)
        overrides = {"COLAB_ACCOUNT": pin_account.strip()} if pin_args else None
        proc = self._run([*pin_args, "status", "-s", clean_session], timeout=30, check=False, env_overrides=overrides)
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
        cancel_event: threading.Event | None = None,
        reuse_only: bool = False,
        expected_endpoint: str = "",
        cancel_verify_polls: int = 3,
        cancel_verify_delay: float = 1.5,
        assign_retry_delay: float = 5.0,
        pin_account: str = "",
        log: Callable[[str], None] | None = None,
    ) -> tuple[SessionInfo, bool]:
        """Ensure session exists with exact target hardware; acquires caller lease under the session lock
        and verifies compensating stop across BOTH session name and endpoint (including `[?]` anonymous rows)."""
        clean_session = validate_safe_identifier(session, "会话名称")
        want_gpu = normalize_gpu(gpu)
        lock_path = self.settings.state_dir / "locks" / f"session_{clean_session}.lock"

        def _is_suspect_session(s: SessionInfo) -> bool:
            """Match ONLY sessions that could plausibly belong to this `ensure_session` call.

            Excludes unrelated concurrently running named sessions (e.g. `cws-prep` CPU or `gpu-t4` T4),
            while preserving anonymous `[?]` rows whose hardware matches `want_gpu` OR is contradictory/unknown
            (e.g. Public API mapping an unrecognized GPU accelerator to `Hardware: CPU` + `Variant: GPU`).
            """
            if s.name not in (clean_session, "?", ""):
                return False
            if s.name == clean_session:
                return True
            hw = (s.hardware or "").strip().upper()
            variant = (s.variant or "").strip().upper()
            if not hw or hw == want_gpu:
                return True
            return bool(want_gpu != "CPU" and variant in ("GPU", "TPU") and (hw == "CPU" or hw not in GPU_CATALOG))

        with cancellable_file_lock(
            lock_path,
            cancel_event=cancel_event,
            on_wait=(
                (lambda: log(f"    等待会话 '{clean_session}' 上的并发操作完成..."))
                if log is not None
                else None
            ),
            on_cancel=lambda: TaskCancelledError("已取消启动机器"),
        ):
            if cancel_event is not None and cancel_event.is_set():
                raise TaskCancelledError("已取消启动机器")
            info = self.inspect_session(clean_session)
            if not info.exists:
                if reuse_only:
                    raise ColabCLIError(
                        f"要复用的机器 '{clean_session}' 已不存在，已中止操作，未开启新机器。"
                    )
                pin_args = _pin_account_args(pin_account)
                pin_overrides = {"COLAB_ACCOUNT": pin_account.strip()} if pin_args else None

                def _list_sessions() -> list[SessionInfo]:
                    return self.sessions(pin_account=pin_account) if pin_args else self.sessions()

                def _inspect_created() -> SessionInfo:
                    return (
                        self.inspect_session(clean_session, pin_account=pin_account)
                        if pin_args
                        else self.inspect_session(clean_session)
                    )

                before_endpoints: set[str] | None = None
                try:
                    before_endpoints = {s.endpoint for s in _list_sessions() if s.endpoint}
                except ColabCLIError as snap_exc:
                    if pin_args and is_unsupported_account_flag_error(str(snap_exc)):
                        raise
                    before_endpoints = None

                if cancel_event is not None and cancel_event.is_set():
                    raise TaskCancelledError("已取消启动机器")

                args = [*pin_args, "new", "-s", clean_session]
                if want_gpu != "CPU":
                    args.extend(["--gpu", want_gpu])

                def _on_new_line(line: str) -> None:
                    if log is None:
                        return
                    low = line.lower()
                    if line.startswith("[colab]") or "retrying" in low or "warning" in low:
                        log(f"    {line}")

                # Run upstream `colab new` with COLAB_CLI_ASSIGN_RETRIES=0 by default so an internal hidden
                # attempt-0 ReadTimeout can NEVER be masked by an attempt-1 HTTP 503/504! When the user did
                # not explicitly set COLAB_CLI_ASSIGN_RETRIES, Studio itself retries ONCE strictly on an
                # explicit HTTP 503 rejection (with cancel-aware sleep).
                # Outer timeout budgets 2x req_timeout per HTTP call because `requests` applies scalar timeout
                # separately to BOTH connect and read phases (GET + POST = 4 * req_timeout per attempt)!
                user_set_retries = "COLAB_CLI_ASSIGN_RETRIES" in os.environ
                env_defaults = {
                    "COLAB_CLI_ASSIGN_RETRIES": "0",
                    "COLAB_CLI_RETRY_BACKOFF": "5",
                    "COLAB_CLI_REQUEST_TIMEOUT": "35",
                }
                try:
                    eff_retries = max(
                        0,
                        int(os.environ.get("COLAB_CLI_ASSIGN_RETRIES", env_defaults["COLAB_CLI_ASSIGN_RETRIES"])),
                    )
                except ValueError:
                    eff_retries = 0
                try:
                    eff_backoff = max(
                        0.0,
                        float(os.environ.get("COLAB_CLI_RETRY_BACKOFF", env_defaults["COLAB_CLI_RETRY_BACKOFF"])),
                    )
                except ValueError:
                    eff_backoff = 5.0
                try:
                    eff_req_timeout = max(
                        5.0,
                        float(os.environ.get("COLAB_CLI_REQUEST_TIMEOUT", env_defaults["COLAB_CLI_REQUEST_TIMEOUT"])),
                    )
                except ValueError:
                    eff_req_timeout = 35.0
                backoff_total = sum(eff_backoff * (2**i) for i in range(eff_retries))
                outer_timeout = max(180.0, 4.0 * (eff_retries + 1) * eff_req_timeout + backoff_total + 30.0)
                studio_retry_budget = 1 if (not user_set_retries and eff_retries == 0) else 0

                created_endpoint = ""
                new_spawned = False
                new_succeeded = False
                cancelled_between_attempts = False

                def _mark_spawned() -> None:
                    nonlocal new_spawned
                    new_spawned = True

                def _run_new_once() -> None:
                    self._run(
                        args,
                        timeout=outer_timeout,
                        cancel_event=cancel_event,
                        env_defaults=env_defaults,
                        env_overrides=pin_overrides,
                        on_line=_on_new_line if log is not None else None,
                        heartbeat_sec=12.0 if log is not None else None,
                        on_heartbeat=(
                            (lambda elapsed: log(f"    仍在向 Google Colab 申请 {want_gpu} 实例（已等待 {int(elapsed)}s）..."))
                            if log is not None
                            else None
                        ),
                        on_spawn=_mark_spawned,
                    )

                try:
                    for studio_attempt in range(studio_retry_budget + 1):
                        try:
                            _run_new_once()
                            new_succeeded = True
                            break
                        except ColabCLIError as attempt_exc:
                            if (
                                studio_attempt < studio_retry_budget
                                and not isinstance(attempt_exc, TaskCancelledError)
                                and _is_explicit_503_rejection(str(attempt_exc))
                            ):
                                wait_s = max(0.0, float(assign_retry_delay))
                                if log is not None:
                                    log(f"    Google Colab 返回 HTTP 503（可能暂时缺卡），{wait_s:g}s 后自动重试一次...")
                                if wait_s > 0:
                                    if cancel_event is not None:
                                        if cancel_event.wait(wait_s):
                                            cancelled_between_attempts = True
                                            raise TaskCancelledError("已取消启动机器") from attempt_exc
                                    else:
                                        time.sleep(wait_s)
                                if cancel_event is not None and cancel_event.is_set():
                                    cancelled_between_attempts = True
                                    raise TaskCancelledError("已取消启动机器") from attempt_exc
                                continue
                            raise
                    after = _inspect_created()
                    if after.endpoint:
                        created_endpoint = after.endpoint
                    if not after.exists or not after.endpoint:
                        raise ColabCLIError(
                            f"已申请会话 '{clean_session}'，但 status 查询仍不可见或缺少 endpoint。"
                        )
                    # Cross-check server-authoritative `colab sessions` by endpoint BEFORE acquiring any lease!
                    # (`colab status` reads locally saved request fields, whereas `colab sessions` reflects live server assignment.)
                    server_sessions = _list_sessions()
                    server_match = next((s for s in server_sessions if s.endpoint == after.endpoint), None)
                    if server_match is None:
                        raise ColabCLIError(
                            f"新建会话 '{clean_session}' ({after.endpoint}) 未在服务端 `colab sessions` 活跃列表中核验到，"
                            "已触发自动停机回收。"
                        )
                    for label, candidate in (("本地状态", after), ("服务端分配", server_match)):
                        cand_gpu = (candidate.hardware or "UNKNOWN").upper()
                        cand_variant = (candidate.variant or "").strip().upper()
                        if want_gpu == "CPU" and not is_effective_cpu_session(candidate):
                            raise ColabCLIError(
                                f"新建会话 '{clean_session}' {label}的硬件/Variant 为 {cand_gpu}/{cand_variant or 'UNKNOWN'}"
                                "（疑似计费加速卡），与目标 CPU 不一致，已触发自动停机回收。"
                            )
                        if cand_gpu != want_gpu:
                            raise ColabCLIError(
                                f"新建会话 '{clean_session}' {label}的硬件为 {cand_gpu}，与目标 {want_gpu} 不一致，已触发自动停机回收。"
                            )
                    # Prefer server-authoritative hardware/variant metadata on the returned SessionInfo
                    if server_match.hardware:
                        after.hardware = server_match.hardware
                    if server_match.variant:
                        after.variant = server_match.variant
                    if on_locked is not None:
                        on_locked(after, True)
                    return after, True
                except BaseException as exc:
                    if isinstance(exc, TaskCancelledError) and not new_spawned:
                        # Cancelled before `colab new` process was even spawned: zero backend request sent!
                        raise
                    # Compensating stop + delayed release verification across BOTH session name and endpoint
                    # (catches `[?]` anonymous endpoints & delayed backend allocation visibility after interrupt!).
                    stop_not_found = False
                    explicit_release_confirmed = False
                    cleanup_issue = ""
                    try:
                        stop_proc = self._run(
                            [*pin_args, "stop", "-s", clean_session], timeout=60, check=False, env_overrides=pin_overrides
                        )
                        stop_detail = redact_secrets(
                            ((stop_proc.stdout or "") + "\n" + (stop_proc.stderr or "")).strip(),
                            self._secrets(),
                        )
                        stop_not_found = (
                            f"session '{clean_session}' not found" in stop_detail.lower()
                            or "not found" in stop_detail.lower()
                        )
                        # google-colab-cli 0.8.0 exits 0 even when printing "Session '<name>' not found." on stdout!
                        explicit_release_confirmed = stop_proc.returncode == 0 and not stop_not_found
                        if stop_proc.returncode != 0 and not stop_not_found:
                            compact_stop = _compact_cli_error(stop_detail, include_retry_hint=False)
                            cleanup_issue = f"补偿停机命令失败（退出码 {stop_proc.returncode}）：{compact_stop}"
                    except ColabCLIError as stop_exc:
                        compact_stop_exc = _compact_cli_error(str(stop_exc), include_retry_hint=False)
                        cleanup_issue = f"补偿停机命令异常：{compact_stop_exc}"
                        try:
                            rem_after_err = _list_sessions()
                            rem_err_eps = {s.endpoint for s in rem_after_err if s.endpoint}
                            if created_endpoint and created_endpoint in rem_err_eps:
                                cleanup_issue += f"；且原实例 endpoint ({created_endpoint}) 仍在活跃列表中"
                            elif any(s.name == clean_session for s in rem_after_err):
                                cleanup_issue += f"；且会话 '{clean_session}' 仍在活跃列表中"
                            elif before_endpoints is not None:
                                suspect_err_eps = {
                                    s.endpoint for s in rem_after_err if s.endpoint and _is_suspect_session(s)
                                }
                                new_eps = sorted(suspect_err_eps - before_endpoints)
                                if new_eps:
                                    cleanup_issue += f"；且检测到新增活跃实例 ({', '.join(new_eps)})"
                        except ColabCLIError as verify_exc:
                            compact_verify = _compact_cli_error(str(verify_exc), include_retry_hint=False)
                            cleanup_issue += f"；且无法核验 `colab sessions`（{compact_verify}）"
                    if not cleanup_issue:
                        polls = max(1, cancel_verify_polls) if (not created_endpoint and stop_not_found) else 1
                        try:
                            for attempt in range(polls):
                                rem = _list_sessions()
                                rem_eps = {s.endpoint for s in rem if s.endpoint}
                                if created_endpoint and created_endpoint in rem_eps:
                                    cleanup_issue = (
                                        f"补偿停机后原实例 endpoint ({created_endpoint}) 仍出现在活跃列表中"
                                        "（可能已失去本地会话名映射并显示为 [?]）"
                                    )
                                    break
                                if any(s.name == clean_session for s in rem):
                                    # Delayed session registration appeared after initial `stop`: try one more stop!
                                    try:
                                        retry_stop = self._run(
                                            [*pin_args, "stop", "-s", clean_session],
                                            timeout=60,
                                            check=False,
                                            env_overrides=pin_overrides,
                                        )
                                    except ColabCLIError as retry_exc:
                                        compact_retry = _compact_cli_error(str(retry_exc), include_retry_hint=False)
                                        cleanup_issue = f"延迟复查再次停机异常：{compact_retry}"
                                        break
                                    retry_detail = redact_secrets(
                                        ((retry_stop.stdout or "") + "\n" + (retry_stop.stderr or "")).strip(),
                                        self._secrets(),
                                    )
                                    retry_not_found = (
                                        f"session '{clean_session}' not found" in retry_detail.lower()
                                        or "not found" in retry_detail.lower()
                                    )
                                    rem_after = _list_sessions()
                                    if (retry_stop.returncode != 0 and not retry_not_found) or any(
                                        s.name == clean_session for s in rem_after
                                    ):
                                        cleanup_issue = f"补偿停机后会话 '{clean_session}' 仍出现在活跃列表中"
                                        break
                                    if retry_stop.returncode == 0 and not retry_not_found:
                                        explicit_release_confirmed = True
                                    rem = rem_after
                                    rem_eps = {s.endpoint for s in rem if s.endpoint}
                                if not created_endpoint:
                                    suspect_rem = [s for s in rem if _is_suspect_session(s)]
                                    suspect_eps = {s.endpoint for s in suspect_rem if s.endpoint}
                                    if before_endpoints is not None:
                                        unexpected_new = sorted(suspect_eps - before_endpoints)
                                        if unexpected_new:
                                            cleanup_issue = (
                                                f"补偿停机后检测到新增活跃实例 endpoint ({', '.join(unexpected_new)})，"
                                                "可能是本次新建但未写入本地映射的计费实例"
                                            )
                                            break
                                    elif suspect_rem:
                                        cleanup_issue = (
                                            "新建过程未能获取实例 endpoint 且缺少创建前快照，当前后端仍有匹配硬件的活跃实例，"
                                            "无法确认本次分配是否已释放"
                                        )
                                        break
                                if attempt + 1 < polls and cancel_verify_delay > 0:
                                    time.sleep(cancel_verify_delay)
                        except ColabCLIError as verify_exc:
                            compact_verify = _compact_cli_error(str(verify_exc), include_retry_hint=False)
                            cleanup_issue = f"补偿停机后无法通过 `colab sessions` 核验释放：{compact_verify}"
                    err_text = str(exc)
                    err_low = err_text.lower()
                    # Outcome is UNCERTAIN whenever:
                    # - `colab new` already succeeded and a post-create step (e.g. `inspect_session`) failed;
                    # - upstream internal retries were enabled (`eff_retries > 0`), because any earlier attempt
                    #   could have timed out before the final 412/500/503/504 without surfacing on stderr;
                    # - local cancel/timeout (excluding cancel during clean 503 backoff), upstream ReadTimeout,
                    #   gateway 502/504, network/proxy drop, or `retrying` text appeared!
                    uncertain_outcome = (
                        new_succeeded
                        or eff_retries > 0
                        or (isinstance(exc, TaskCancelledError) and not cancelled_between_attempts)
                        or "超时" in err_text
                        or "timed out" in err_low
                        or "readtimeout" in err_low
                        or "http 502" in err_low
                        or "http 504" in err_low
                        or "bad gateway" in err_low
                        or "gateway timeout" in err_low
                        or _has_network_drop_marker(err_low)
                        or "retrying" in err_low
                    )
                    if (
                        not cleanup_issue
                        and uncertain_outcome
                        and not created_endpoint
                        and stop_not_found
                        and not explicit_release_confirmed
                    ):
                        reason_prefix = (
                            "新建命令已返回成功但后续状态查询失败"
                            if new_succeeded
                            else "开卡请求被中途打断、超时或存在重试/网络代理不确定结果"
                        )
                        cleanup_issue = (
                            f"{reason_prefix}，未取得实例 endpoint 且停机返回会话不存在"
                            f"（已复查 {polls} 次均为空），无法排除 Colab 后端已分配或延迟分配的可能"
                        )
                    if cleanup_issue:
                        ep_hint = f" (endpoint={created_endpoint})" if created_endpoint else ""
                        billing_err = _compact_cli_error(err_text, include_retry_hint=False)
                        raise ColabCLIError(
                            f"停费未确认：请立即手动检查 `colab sessions` 并释放！"
                            f"新建会话 '{clean_session}'{ep_hint} 过程失败（{billing_err}），"
                            f"且自动回收未确认成功（{cleanup_issue}），该实例可能仍在计费。"
                        ) from exc
                    short_err = _compact_cli_error(err_text)
                    if not new_succeeded and not isinstance(exc, TaskCancelledError):
                        friendly = _friendly_assign_error(want_gpu, err_text)
                        if friendly:
                            raise ColabCLIError(friendly) from exc
                    if not new_succeeded and want_gpu != "CPU" and ("超时" in err_text or "timed out" in err_low):
                        raise ColabCLIError(
                            f"{short_err}\n"
                            f"（已确认回收该实例，未残留计费。提示：Colab 全球池当前对 {want_gpu} 显卡可能暂时缺卡或响应超时，"
                            "建议先改选 T4 或错峰稍后再试。）"
                        ) from exc
                    if short_err != err_text and not isinstance(exc, TaskCancelledError):
                        raise ColabCLIError(short_err) from exc
                    raise

            if expected_endpoint and info.endpoint != expected_endpoint:
                raise ColabCLIError(
                    f"会话 '{clean_session}' 的实例已变更（预期 {expected_endpoint}，当前 {info.endpoint or '未知'}），"
                    "已中止操作，请刷新页面后重新确认。"
                )
            actual_gpu = (info.hardware or "UNKNOWN").upper()
            actual_variant = (info.variant or "").strip().upper()
            if want_gpu == "CPU" and not is_effective_cpu_session(info):
                raise ColabCLIError(
                    f"已有会话 '{clean_session}' 的硬件/Variant 为 {actual_gpu}/{actual_variant or 'UNKNOWN'}（疑似计费加速卡），"
                    f"与目标 CPU 不一致。请先执行 `cws machine stop -s {clean_session}` 释放旧实例，或换一个新的会话名。"
                )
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
                # Preserve the new instance, AND verify the original endpoint isn't orphaned/still billing!
                try:
                    remaining = self.sessions()
                except ColabCLIError as verify_exc:
                    raise ColabCLIError(
                        f"停费未确认：会话 '{clean_session}' 已换绑为新实例 {target_endpoint}（已保留未停），"
                        f"且无法通过 `colab sessions` 核验原实例 endpoint ({only_if_endpoint}) 是否已释放：{verify_exc}"
                    ) from verify_exc
                active_eps = {s.endpoint for s in remaining if s.endpoint}
                if only_if_endpoint in active_eps:
                    raise ColabCLIError(
                        f"停费未确认：会话 '{clean_session}' 已换绑为新实例 {target_endpoint}（已保留未停），"
                        f"但原实例 endpoint ({only_if_endpoint}) 仍在后端活跃列表中（可能显示为 [?]），"
                        "可能仍在计费，请立即手动检查 `colab sessions` 并释放！"
                    )
                return {
                    "session": clean_session,
                    "already_stopped": False,
                    "skipped_endpoint_mismatch": True,
                    "skipped_active_leases": False,
                    "endpoint": only_if_endpoint,
                    "current_endpoint": target_endpoint,
                    "endpoint_verified_gone": True,
                    "hardware": info.hardware,
                    "remaining_sessions": [s.to_dict() for s in remaining],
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

    def mount_drive(
        self,
        session: str,
        *,
        readonly: bool = False,
        force: bool = False,
        cancel_event: threading.Event | None = None,
        log: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Mount Google Drive headlessly via `colab-ext` under a per-session lock (preventing concurrent
        `pkill -9` DriveFS collisions) with one automatic `--force --purge-state` retry on transient errors."""
        clean_session = validate_safe_identifier(session, "会话名称")
        mount_lock_path = self.settings.state_dir / "locks" / f"drive_mount_{clean_session}.lock"

        def _build_mount_args(*, use_force: bool) -> list[str]:
            cmd = ["drive", "mount", "-s", clean_session]
            if readonly:
                cmd.append("--readonly")
            if use_force:
                cmd.extend(["--force", "--purge-state"])
            return cmd

        def _raise_friendly_mount_error(exc: ColabCLIError) -> None:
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
            raise ColabCLIError(_summarize_drive_mount_error(str(exc))) from exc

        with cancellable_file_lock(
            mount_lock_path,
            cancel_event=cancel_event,
            on_wait=(
                (lambda: log(f"    等待会话 '{clean_session}' 上正在进行的 Google Drive 挂载完成..."))
                if log is not None
                else None
            ),
            on_cancel=lambda: TaskCancelledError("已取消 Google Drive 挂载"),
        ):
            args = _build_mount_args(use_force=force)
            heartbeat_cb = (
                (lambda elapsed: log(f"    仍在挂载 Google Drive（已等待 {int(elapsed)}s）..."))
                if log is not None
                else None
            )
            try:
                proc = self._run(
                    args,
                    timeout=120,
                    cancel_event=cancel_event,
                    heartbeat_sec=12.0 if log is not None else None,
                    on_heartbeat=heartbeat_cb,
                )
            except TaskCancelledError:
                raise
            except ColabCLIError as exc:
                if (
                    not force
                    and _is_transient_drive_mount_error(str(exc))
                    and (cancel_event is None or not cancel_event.is_set())
                ):
                    if log is not None:
                        log("    Google Drive 首次挂载遇到瞬态异常，正在清理 DriveFS 缓存并自动重试一次...")
                    try:
                        proc = self._run(
                            _build_mount_args(use_force=True),
                            timeout=120,
                            cancel_event=cancel_event,
                            heartbeat_sec=12.0 if log is not None else None,
                            on_heartbeat=heartbeat_cb,
                        )
                    except TaskCancelledError:
                        raise
                    except ColabCLIError as retry_exc:
                        _raise_friendly_mount_error(retry_exc)
                else:
                    _raise_friendly_mount_error(exc)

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
            check_proc = self.exec_python(clean_session, check_code, timeout=30, cancel_event=cancel_event)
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

    def install_packages(
        self,
        session: str,
        packages: Sequence[str],
        *,
        timeout: float = 600,
        cancel_event: threading.Event | None = None,
        on_line: Callable[[str], None] | None = None,
        heartbeat_sec: float | None = None,
        on_heartbeat: Callable[[float], None] | None = None,
    ) -> str:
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
            cancel_event=cancel_event,
            on_line=on_line,
            heartbeat_sec=heartbeat_sec,
            on_heartbeat=on_heartbeat,
        )
        return (proc.stdout or "").strip()

    def upload(
        self,
        session: str,
        local_path: Path,
        remote_path: str,
        *,
        timeout: float = 300,
        cancel_event: threading.Event | None = None,
    ) -> str:
        clean_session = validate_safe_identifier(session, "会话名称")
        if not local_path.exists():
            raise ColabCLIError(f"待上传本地文件不存在: {local_path}")
        proc = self._run(
            ["upload", "-s", clean_session, str(local_path), remote_path],
            timeout=timeout,
            cancel_event=cancel_event,
        )
        return (proc.stdout or "").strip()

    def exec_python(
        self,
        session: str,
        code: str,
        *,
        timeout: float = 60,
        cancel_event: threading.Event | None = None,
    ) -> subprocess.CompletedProcess[str]:
        clean_session = validate_safe_identifier(session, "会话名称")
        return self._run(
            ["exec", "-s", clean_session, "--timeout", str(int(timeout))],
            input_text=code,
            timeout=timeout + 15,
            cancel_event=cancel_event,
        )

    def ssh_run(
        self,
        session: str,
        bash_script: str,
        *,
        args: Sequence[str] = (),
        timeout: float = 300,
        check: bool = True,
        cancel_event: threading.Event | None = None,
        on_line: Callable[[str], None] | None = None,
        heartbeat_sec: float | None = None,
        on_heartbeat: Callable[[float], None] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        clean_session = validate_safe_identifier(session, "会话名称")
        ssh_key = self.resolve_ssh_identity()
        cmd = ["ssh", "-i", str(ssh_key), "-s", clean_session, "--", "bash", "-s", "--", *args]
        return self._run(
            cmd,
            input_text=bash_script,
            timeout=timeout,
            check=check,
            cancel_event=cancel_event,
            on_line=on_line,
            heartbeat_sec=heartbeat_sec,
            on_heartbeat=on_heartbeat,
        )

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
