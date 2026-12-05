"""Stage 1 & 2: Machine lifecycle, lease-safe rollback, Drive caching, NVMe staging, and remote runner deployment."""

from __future__ import annotations

import inspect
import json
import tempfile
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from colab_studio.colab_cli import ColabClient, ColabCLIError
from colab_studio.config import Settings, normalize_gpu, validate_safe_identifier
from colab_studio.locking import atomic_write_text, file_lock, redact_secrets
from colab_studio.meter import BillingMeter
from colab_studio.registry import (
    ModelRegistry,
    ModelSpec,
    evaluate_deploy_gpu,
    evaluate_download_gpu,
    validate_pip_package_spec,
)
from colab_studio.tunnel import KeepaliveManager, TunnelManager

LogFn = Callable[[str], None]

BASE_SERVER_PACKAGES = [
    "fastapi",
    "uvicorn[standard]",
    "pillow",
    "huggingface_hub",
    "safetensors",
]

RUNTIME_PACKAGES: dict[str, list[str]] = {
    "transformers": ["transformers>=4.46.0", "accelerate", "sentencepiece", "protobuf", "peft"],
    "vllm": ["vllm", "transformers>=4.46.0", "sentencepiece"],
    "llama_cpp": ["llama-cpp-python"],
    "diffusers_auraflow": [
        "diffusers>=0.32.0",
        "transformers",
        "accelerate",
        "sentencepiece",
        "protobuf",
        "peft",
        "gguf",
    ],
    "diffusers_flux": ["diffusers>=0.32.0", "transformers", "accelerate", "sentencepiece", "protobuf", "peft"],
    "diffusers_sdxl": ["diffusers>=0.32.0", "transformers", "accelerate", "peft"],
    "diffusers_auto": ["diffusers>=0.32.0", "transformers", "accelerate", "sentencepiece", "protobuf", "peft"],
    "diffusers_wan": ["diffusers>=0.32.0", "transformers", "accelerate", "ftfy", "imageio[ffmpeg]", "imageio-ffmpeg"],
    "diffusers_ltx": ["diffusers>=0.32.0", "transformers", "accelerate", "sentencepiece", "imageio[ffmpeg]", "imageio-ffmpeg"],
    "diffusers_cogvideox": ["diffusers>=0.32.0", "transformers", "accelerate", "sentencepiece", "imageio[ffmpeg]", "imageio-ffmpeg"],
}


def extract_cws_json(output: str) -> dict[str, Any]:
    start_marker = "CWS_JSON_START"
    end_marker = "CWS_JSON_END"
    end_idx = output.rfind(end_marker)
    if end_idx == -1:
        raise ColabCLIError(f"远端脚本未返回标准 JSON 结果，原始输出：\n{output[-1500:]}")
    start_idx = output.rfind(start_marker, 0, end_idx)
    if start_idx == -1:
        raise ColabCLIError(f"远端脚本 JSON 边界不完整，原始输出：\n{output[-1500:]}")
    raw_json = output[start_idx + len(start_marker) : end_idx].strip()
    try:
        parsed = json.loads(raw_json)
    except ValueError as exc:
        raise ColabCLIError(f"解析远端 JSON 输出失败：{exc}") from exc
    if not isinstance(parsed, dict):
        raise ColabCLIError("远端返回的 JSON 不是对象")
    return parsed


def packages_for_model(model: ModelSpec, *, load_in_4bit: bool = False) -> list[str]:
    pkgs = list(BASE_SERVER_PACKAGES)
    pkgs.extend(RUNTIME_PACKAGES.get(model.runtime, []))
    if load_in_4bit:
        pkgs.append("bitsandbytes")
    if model.supports_vision:
        pkgs.append("qwen-vl-utils")
    if model.gguf_file:
        pkgs.append("gguf")
    pkgs.extend(model.pip_packages)
    seen: set[str] = set()
    unique: list[str] = []
    for p in pkgs:
        validated = validate_pip_package_spec(p)
        if validated not in seen:
            seen.add(validated)
            unique.append(validated)
    return unique


def resolve_active_remote_url(
    settings: Settings,
    tunnel: TunnelManager | None = None,
    deployment: dict[str, Any] | None = None,
) -> str:
    """Resolve effective inference URL: explicit REMOTE_URL > live tunnel local_port > deployment port > settings."""
    if settings.remote_url and settings.remote_url.strip():
        return settings.remote_url.strip().rstrip("/")
    if tunnel is not None:
        st = tunnel.status()
        if st.get("running") and isinstance(st.get("local_port"), int):
            return f"http://127.0.0.1:{st['local_port']}"
    if deployment and isinstance(deployment.get("local_port"), int):
        return f"http://127.0.0.1:{deployment['local_port']}"
    return settings.effective_remote_url


LAUNCH_RUNNER_BASH = r"""
set -euo pipefail
WORK_ROOT="$1"
MODEL_KEY="$2"
MODEL_ID="$3"
MODEL_PATH="$4"
MODEL_REVISION="$5"
CAPABILITY="$6"
RUNTIME="$7"
SUPPORTS_VISION="$8"
TRUST_REMOTE_CODE="$9"
LORA_PATH="${10}"
CPU_OFFLOAD="${11}"
LOAD_IN_4BIT="${12}"
SERVER_PORT="${13}"
INSTANCE_ID="${14}"
HF_TOKEN_FILE="${15}"
GGUF_FILE="${16:-}"

PID_FILE="/content/server.pid"
LOG_FILE="/content/server.log"

HF_TOKEN_VAL=""
cleanup_token() {
  if [[ -n "$HF_TOKEN_FILE" ]]; then
    rm -f "$HF_TOKEN_FILE"
  fi
}
trap cleanup_token EXIT
if [[ -n "$HF_TOKEN_FILE" && -f "$HF_TOKEN_FILE" ]]; then
  HF_TOKEN_VAL="$(cat "$HF_TOKEN_FILE")"
  rm -f "$HF_TOKEN_FILE"
fi

if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    if ps -p "$OLD_PID" -o args= 2>/dev/null | grep -Eq 'uvicorn (runner|server):app'; then
      kill "$OLD_PID" 2>/dev/null || true
      for _ in $(seq 1 10); do
        kill -0 "$OLD_PID" 2>/dev/null || break
        sleep 0.5
      done
      kill -9 "$OLD_PID" 2>/dev/null || true
    fi
  fi
  rm -f "$PID_FILE"
fi

cd "${WORK_ROOT}/runtime"
MODEL_KEY="$MODEL_KEY" \
MODEL_ID="$MODEL_ID" \
MODEL_PATH="$MODEL_PATH" \
MODEL_REVISION="$MODEL_REVISION" \
CAPABILITY="$CAPABILITY" \
RUNTIME="$RUNTIME" \
SUPPORTS_VISION="$SUPPORTS_VISION" \
TRUST_REMOTE_CODE="$TRUST_REMOTE_CODE" \
LORA_PATH="$LORA_PATH" \
CPU_OFFLOAD="$CPU_OFFLOAD" \
LOAD_IN_4BIT="$LOAD_IN_4BIT" \
GGUF_FILE="$GGUF_FILE" \
SERVER_INSTANCE_ID="$INSTANCE_ID" \
HF_TOKEN="$HF_TOKEN_VAL" \
  nohup python3 -m uvicorn runner:app --host 127.0.0.1 --port "$SERVER_PORT" \
  </dev/null >"$LOG_FILE" 2>&1 &
NEW_PID=$!
echo "$NEW_PID" > "$PID_FILE"

python3 - "$NEW_PID" "$LOG_FILE" "$INSTANCE_ID" "$SERVER_PORT" <<'PYEOF'
import json, os, subprocess, sys, time, urllib.error, urllib.request

pid = int(sys.argv[1])
log_file = sys.argv[2]
expected_instance = sys.argv[3]
port = int(sys.argv[4])

def dump_log():
    if os.path.exists(log_file):
        with open(log_file, encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()[-40:]
        sys.stderr.write("".join(lines))

def is_running(target_pid: int) -> bool:
    try:
        os.kill(target_pid, 0)
    except OSError:
        return False
    res = subprocess.run(["ps", "-p", str(target_pid), "-o", "stat="], capture_output=True, text=True, check=False)
    stat_str = res.stdout.strip()
    return bool(stat_str) and not stat_str.startswith("Z")

for _ in range(30):
    if not is_running(pid):
        sys.stderr.write("远端 uvicorn 进程异常退出，最近日志如下：\n")
        dump_log()
        sys.exit(1)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("instance_id") != expected_instance:
            time.sleep(0.5)
            continue
        status = data.get("status")
        if status in ("loading", "ready"):
            print(f"[remote] runner 已监听（PID={pid}, status={status}, model={data.get('model_key')}, capability={data.get('capability')}）")
            sys.exit(0)
        sys.stderr.write(f"远端推理服务启动报错：{data.get('error') or data}\n")
        dump_log()
        sys.exit(1)
    except (urllib.error.URLError, ConnectionError, TimeoutError, ValueError):
        time.sleep(0.5)

sys.stderr.write("等待新启动的远端 /health 就绪超时（15 秒），最近日志如下：\n")
dump_log()
sys.exit(1)
PYEOF
"""


def _accepts_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    """Return True only when `fn` explicitly declares `kwarg_name` (never matching generic `**kwargs` stubs)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    param = sig.parameters.get(kwarg_name)
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


WAIT_RUNNER_READY_BASH = r"""
set -euo pipefail
INSTANCE_ID="$1"
SERVER_PORT="$2"
TIMEOUT_SEC="$3"
PID_FILE="/content/server.pid"
LOG_FILE="/content/server.log"

python3 - "$PID_FILE" "$LOG_FILE" "$INSTANCE_ID" "$SERVER_PORT" "$TIMEOUT_SEC" <<'PYEOF'
import json, os, subprocess, sys, time, urllib.error, urllib.request

pid_file = sys.argv[1]
log_file = sys.argv[2]
expected_instance = sys.argv[3]
port = int(sys.argv[4])
timeout_sec = max(5.0, float(sys.argv[5]))

def dump_log():
    if os.path.exists(log_file):
        with open(log_file, encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()[-40:]
        sys.stderr.write("".join(lines))

def is_running(target_pid: int) -> bool:
    try:
        os.kill(target_pid, 0)
    except OSError:
        return False
    res = subprocess.run(["ps", "-p", str(target_pid), "-o", "stat="], capture_output=True, text=True, check=False)
    stat_str = res.stdout.strip()
    return bool(stat_str) and not stat_str.startswith("Z")

pid = None
if os.path.exists(pid_file):
    try:
        pid = int(open(pid_file, encoding="utf-8").read().strip())
    except Exception:
        pid = None

deadline = time.monotonic() + timeout_sec
last_err = "no response"
while time.monotonic() < deadline:
    if pid is not None and not is_running(pid):
        sys.stderr.write("远端 uvicorn 进程在模型加载期间异常退出，最近日志如下：\n")
        dump_log()
        sys.exit(1)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not isinstance(data, dict):
            last_err = "远端 /health 返回了非对象 JSON"
        elif data.get("instance_id") != expected_instance:
            last_err = f"instance_id 不匹配: {data.get('instance_id')!r} != {expected_instance!r}"
        else:
            status = data.get("status")
            if status == "ready":
                print("CWS_JSON_START", flush=True)
                print(json.dumps(data, ensure_ascii=False), flush=True)
                print("CWS_JSON_END", flush=True)
                sys.exit(0)
            if status == "error":
                sys.stderr.write(f"远端模型加载失败：{data.get('error') or data}\n")
                dump_log()
                sys.exit(1)
            if status == "loading":
                last_err = f"模型仍在加载中（阶段：{data.get('load_stage') or 'loading'}）"
            else:
                sys.stderr.write(f"远端 /health 返回异常状态：{status!r}\n")
                sys.exit(1)
    except (urllib.error.URLError, ConnectionError, TimeoutError, ValueError) as exc:
        last_err = str(exc)
    time.sleep(0.5)

sys.stderr.write(f"等待远端模型就绪超时（{timeout_sec}s）：{last_err}\n")
dump_log()
sys.exit(1)
PYEOF
"""


class SessionLeaseStore:
    """Cross-process active lease registry with deferred creator-reclaim support.

    When a creator rolls back while a concurrent reuser holds a lease on the same endpoint, `reclaim_requested=True`
    is recorded on that endpoint so that if the reuser ALSO fails and becomes the last lease holder, it stops the
    orphaned GPU atomically inside `session_<name>.lock`.
    """

    def __init__(self, state_dir: Path) -> None:
        self.file_path = state_dir / "leases.json"
        self._lock_path = state_dir / ".leases.json.lock"

    @staticmethod
    def _normalize_entry(raw: Any) -> dict[str, Any]:
        if isinstance(raw, list):
            return {"leases": [e for e in raw if isinstance(e, dict)], "reclaim_requested": False}
        if isinstance(raw, dict):
            leases = raw.get("leases")
            return {
                "leases": [e for e in leases if isinstance(e, dict)] if isinstance(leases, list) else [],
                "reclaim_requested": bool(raw.get("reclaim_requested", False)),
            }
        return {"leases": [], "reclaim_requested": False}

    def _load_unlocked(self) -> dict[str, dict[str, Any]]:
        if not self.file_path.exists():
            return {}
        try:
            data = json.loads(self.file_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {str(ep): self._normalize_entry(val) for ep, val in data.items()}

    def _save_unlocked(self, data: dict[str, dict[str, Any]]) -> None:
        atomic_write_text(self.file_path, json.dumps(data, ensure_ascii=False, indent=2))

    def list_leases(self, endpoint: str) -> list[dict[str, Any]]:
        if not endpoint:
            return []
        with file_lock(self._lock_path):
            return list(self._load_unlocked().get(endpoint, {}).get("leases", []))

    def acquire(self, session: str, endpoint: str, lease_id: str) -> None:
        if not endpoint:
            return
        with file_lock(self._lock_path):
            data = self._load_unlocked()
            rec = self._normalize_entry(data.get(endpoint))
            entries = [e for e in rec["leases"] if e.get("lease_id") != lease_id]
            entries.append({"lease_id": lease_id, "session": session, "acquired_at": datetime.now(UTC).isoformat()})
            rec["leases"] = entries
            data[endpoint] = rec
            self._save_unlocked(data)

    def clear_reclaim_request(self, endpoint: str) -> None:
        """Clear pending creator reclaim once a healthy task finishes starting and takes ownership of `endpoint`."""
        if not endpoint:
            return
        with file_lock(self._lock_path):
            data = self._load_unlocked()
            if endpoint in data and data[endpoint].get("reclaim_requested"):
                data[endpoint]["reclaim_requested"] = False
                self._save_unlocked(data)

    def replace_session_leases(
        self,
        session: str,
        endpoint: str,
        *,
        prefix: str,
        keep_lease_id: str,
    ) -> None:
        """Keep `keep_lease_id`, remove any older leases matching `(session, prefix)` on `endpoint`, and clear reclaim."""
        if not endpoint:
            return
        with file_lock(self._lock_path):
            data = self._load_unlocked()
            rec = self._normalize_entry(data.get(endpoint))
            kept = [
                e
                for e in rec["leases"]
                if e.get("lease_id") == keep_lease_id
                or not (e.get("session") == session and str(e.get("lease_id", "")).startswith(prefix))
            ]
            if not any(e.get("lease_id") == keep_lease_id for e in kept):
                kept.append(
                    {"lease_id": keep_lease_id, "session": session, "acquired_at": datetime.now(UTC).isoformat()}
                )
            rec["leases"] = kept
            rec["reclaim_requested"] = False
            data[endpoint] = rec
            self._save_unlocked(data)

    def release(self, endpoint: str, lease_id: str) -> int:
        """Release lease_id on endpoint and return count of OTHER active leases still holding this endpoint."""
        if not endpoint:
            return 0
        with file_lock(self._lock_path):
            data = self._load_unlocked()
            rec = self._normalize_entry(data.get(endpoint))
            entries = [e for e in rec["leases"] if e.get("lease_id") != lease_id]
            if entries:
                rec["leases"] = entries
                data[endpoint] = rec
            else:
                data.pop(endpoint, None)
            self._save_unlocked(data)
            return len(entries)

    def release_for_rollback(
        self,
        endpoint: str,
        lease_id: str | None,
        *,
        request_reclaim: bool = False,
    ) -> tuple[int, bool]:
        """Best-effort release of `lease_id`, updating `reclaim_requested` and returning `(other_leases, should_stop_now)`.

        - If `request_reclaim=True` (creator rollback / temp-CPU auto-stop):
          stops immediately when `other_leases == 0`, otherwise persists `reclaim_requested=True` so the last
          remaining failing lease holder will stop the instance atomically inside `session_<name>.lock`.
        - If `request_reclaim=False` (reuser failure/release):
          stops ONLY when `other_leases == 0` AND a prior creator already marked `reclaim_requested=True`.
        Tolerates read-only/full local disk when updating `leases.json` so rollback still stops an unshared GPU.
        """
        if not endpoint:
            return 0, request_reclaim

        def _compute(data: dict[str, dict[str, Any]]) -> tuple[int, bool, bool]:
            rec = self._normalize_entry(data.get(endpoint))
            others = [e for e in rec["leases"] if not lease_id or e.get("lease_id") != lease_id]
            effective_reclaim = bool(rec.get("reclaim_requested", False)) or request_reclaim
            should_stop = len(others) == 0 and effective_reclaim
            if others:
                rec["leases"] = others
                rec["reclaim_requested"] = effective_reclaim
                data[endpoint] = rec
            elif should_stop:
                data.pop(endpoint, None)
            else:
                data.pop(endpoint, None)
            return len(others), should_stop, True

        try:
            with file_lock(self._lock_path):
                data = self._load_unlocked()
                other_count, should_stop, _ = _compute(data)
                try:
                    self._save_unlocked(data)
                except OSError:
                    pass
                return other_count, should_stop
        except OSError:
            data = self._load_unlocked()
            other_count, should_stop, _ = _compute(data)
            return other_count, should_stop

    def clear_endpoint(self, endpoint: str) -> None:
        if not endpoint:
            return
        with file_lock(self._lock_path):
            data = self._load_unlocked()
            if endpoint in data:
                data.pop(endpoint, None)
                self._save_unlocked(data)


class WorkstationManager:
    """High-level coordinator for Machine Lifecycle & Model Preparation."""

    def __init__(
        self,
        settings: Settings,
        registry: ModelRegistry,
        client: ColabClient,
        meter: BillingMeter,
        tunnel: TunnelManager,
        keepalive: KeepaliveManager | None = None,
        health_verifier: Callable[[int, str], dict[str, Any] | None] | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.client = client
        self.meter = meter
        self.tunnel = tunnel
        self.keepalive = keepalive or KeepaliveManager(settings, client)
        self.leases = SessionLeaseStore(settings.state_dir)
        self._health_verifier = health_verifier
        self.deployment_file = settings.state_dir / "deployment.json"
        self._deploy_lock = settings.state_dir / ".deployment.json.lock"

    def _emit(self, log: LogFn | None, msg: str) -> None:
        if log is not None:
            secrets = (self.settings.hf_token,) if self.settings.hf_token else ()
            log(redact_secrets(msg, secrets))

    def save_deployment_state(self, payload: dict[str, Any]) -> None:
        with file_lock(self._deploy_lock):
            atomic_write_text(self.deployment_file, json.dumps(payload, ensure_ascii=False, indent=2))

    def load_deployment_state(self) -> dict[str, Any] | None:
        with file_lock(self._deploy_lock):
            if not self.deployment_file.exists():
                return None
            try:
                data = json.loads(self.deployment_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            return data if isinstance(data, dict) else None

    def clear_deployment_if_session(self, session: str, endpoint: str = "") -> None:
        with file_lock(self._deploy_lock):
            if not self.deployment_file.exists():
                return
            try:
                data = json.loads(self.deployment_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return
            if isinstance(data, dict) and data.get("session") == session:
                dep_ep = str(data.get("endpoint", ""))
                if not endpoint or not dep_ep or dep_ep == endpoint:
                    self.deployment_file.unlink(missing_ok=True)

    def _ensure_remote_runtime_dir(self, session: str) -> None:
        work_root = self.settings.remote_work_root
        self.client.exec_python(
            session,
            f"import pathlib\nfor sub in ('runtime', 'models', 'jobs', 'loras'):\n    pathlib.Path({work_root!r}, sub).mkdir(parents=True, exist_ok=True)\n",
            timeout=30,
        )

    def _upload_helper(self, session: str, filename: str) -> str:
        self._ensure_remote_runtime_dir(session)
        local_file = self.settings.remote_dir / filename
        remote_file = f"{self.settings.remote_runtime_dir}/{filename}"
        self.client.upload(session, local_file, remote_file)
        return remote_file

    def upload_hf_token_file(self, session: str) -> str:
        """Deliver HF_TOKEN via a 0600 temporary file rather than CLI arguments (cleans up remote file on ANY failure/timeout)."""
        if not self.settings.hf_token:
            return ""
        remote_token_path = f"/tmp/.cws_hf_{uuid.uuid4().hex[:12]}"
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
            tf.write(self.settings.hf_token)
            local_tmp = Path(tf.name)
        try:
            local_tmp.chmod(0o600)
            self.client.upload(session, local_tmp, remote_token_path, timeout=60)
            self.client.ssh_run(session, 'chmod 600 "$1"', args=(remote_token_path,), timeout=30)
        except BaseException:
            # Always attempt remote cleanup even if `upload` timed out after bytes already reached the VM!
            self.cleanup_remote_token_file(session, remote_token_path)
            raise
        finally:
            local_tmp.unlink(missing_ok=True)
        return remote_token_path

    def cleanup_remote_token_file(self, session: str, remote_token_path: str) -> None:
        """Best-effort removal of remote temporary HF token file in caller `finally` blocks."""
        if not remote_token_path:
            return
        try:
            self.client.ssh_run(session, 'rm -f "$1"', args=(remote_token_path,), timeout=15, check=False)
        except ColabCLIError:
            return

    def _verify_forwarded_runner(
        self,
        local_port: int,
        expected_instance_id: str,
        *,
        wait_ready: bool = True,
        ready_timeout_sec: float = 600.0,
        poll_interval_sec: float = 0.5,
    ) -> dict[str, Any]:
        """Verify forwarded tunnel reaches OUR runner instance and reaches `ready` (failing immediately on `error`)."""
        if self._health_verifier is not None:
            res = self._health_verifier(local_port, expected_instance_id)
            data = res if isinstance(res, dict) else {"status": "ready", "instance_id": expected_instance_id}
            status = data.get("status")
            if status == "error":
                raise ColabCLIError(f"远端模型加载失败：{data.get('error') or data}")
            if wait_ready and status != "ready":
                raise ColabCLIError(f"远端模型未就绪（status={status!r}）")
            return data

        url = f"http://127.0.0.1:{local_port}/health"
        deadline = time.monotonic() + max(5.0, ready_timeout_sec if wait_ready else 15.0)
        last_err = "no response"

        while time.monotonic() < deadline:
            try:
                resp = httpx.get(url, timeout=3.0)
                if resp.status_code == 200:
                    data = resp.json()
                    if not isinstance(data, dict):
                        last_err = "远端 /health 返回了非对象 JSON"
                    elif data.get("instance_id") != expected_instance_id:
                        last_err = (
                            f"端口 {local_port} 返回了不匹配的 instance_id={data.get('instance_id')!r}"
                            f"（预期 {expected_instance_id!r}）"
                        )
                    else:
                        status = data.get("status")
                        if status == "ready":
                            return data
                        if status == "error":
                            raise ColabCLIError(f"远端模型加载失败：{data.get('error') or data}")
                        if status == "loading":
                            if not wait_ready:
                                return data
                            last_err = f"模型仍在加载中（阶段：{data.get('load_stage') or 'loading'}）"
                        else:
                            raise ColabCLIError(f"远端 /health 返回异常状态：{status!r}")
                else:
                    last_err = f"HTTP {resp.status_code}"
            except ColabCLIError:
                raise
            except (httpx.RequestError, ValueError) as exc:
                last_err = str(exc)
            time.sleep(poll_interval_sec)

        raise ColabCLIError(f"等待远端模型就绪超时（{url}）：{last_err}")

    def _verify_remote_runner_direct(
        self,
        session: str,
        remote_port: int,
        expected_instance_id: str,
        *,
        ready_timeout_sec: float = 600.0,
    ) -> dict[str, Any]:
        """Wait directly on the Colab VM for our runner instance to reach `ready` when `--no-tunnel` is used."""
        if self._health_verifier is not None:
            res = self._health_verifier(remote_port, expected_instance_id)
            data = res if isinstance(res, dict) else {"status": "ready", "instance_id": expected_instance_id}
            status = data.get("status")
            if status == "error":
                raise ColabCLIError(f"远端模型加载失败：{data.get('error') or data}")
            if status != "ready":
                raise ColabCLIError(f"远端模型未就绪（status={status!r}）")
            return data

        proc = self.client.ssh_run(
            session,
            WAIT_RUNNER_READY_BASH,
            args=(expected_instance_id, str(remote_port), str(max(5.0, float(ready_timeout_sec)))),
            timeout=max(30.0, float(ready_timeout_sec) + 30.0),
        )
        data = extract_cws_json((proc.stdout or "") + "\n" + (proc.stderr or ""))
        if data.get("instance_id") != expected_instance_id:
            raise ColabCLIError(
                f"远端直连校验返回了不匹配的 instance_id={data.get('instance_id')!r}（预期 {expected_instance_id!r}）"
            )
        status = data.get("status")
        if status == "ready":
            return data
        if status == "error":
            raise ColabCLIError(f"远端模型加载失败：{data.get('error') or data}")
        raise ColabCLIError(f"远端直连校验未达到 ready 状态（status={status!r}）")

    def _ensure_session_with_lease(
        self,
        session: str,
        gpu: str,
        *,
        lease_id: str | None = None,
    ) -> tuple[Any, bool, bool]:
        """Call `ensure_session` acquiring `lease_id` atomically inside `session_<name>.lock` whenever supported."""
        lease_acquired = False

        def _on_locked(info: Any, _created: bool) -> None:
            nonlocal lease_acquired
            if lease_id and info.endpoint:
                self.leases.acquire(session, info.endpoint, lease_id)
                lease_acquired = True

        if lease_id and _accepts_kwarg(self.client.ensure_session, "on_locked"):
            info, created = self.client.ensure_session(session, gpu, on_locked=_on_locked)
        else:
            info, created = self.client.ensure_session(session, gpu)
            if lease_id and info.endpoint:
                try:
                    _on_locked(info, created)
                except BaseException:
                    if created:
                        self._safe_rollback_new_session(session, endpoint=info.endpoint, lease_id=None)
                    raise
        return info, created, lease_acquired

    def _safe_rollback_new_session(
        self,
        session: str,
        *,
        endpoint: str,
        lease_id: str | None = None,
        log: LogFn | None = None,
    ) -> None:
        """Atomically release caller lease and roll back ONLY the endpoint created by this call if no other leases remain
        (otherwise marks `reclaim_requested=True` so the last failing lease holder stops the orphaned GPU)."""
        self._emit(log, f"⚠️ 步骤失败，正在检查并自动回收本次新建的 Colab 实例 '{session}' ({endpoint or 'unknown'})...")
        try:
            self.stop_machine(
                session=session,
                only_if_endpoint=endpoint,
                release_lease_id=lease_id,
                request_reclaim=True,
                log=log,
            )
        except Exception as cleanup_exc:
            self._emit(
                log,
                f"❌ 自动回收新建实例 '{session}' ({endpoint}) 失败，请立即手动核查并停机 `cws machine stop -s {session}`：{cleanup_exc}",
            )
            raise ColabCLIError(
                f"新建实例 '{session}' (endpoint={endpoint}) 回收失败，可能仍在计费，请手动停机：{cleanup_exc}"
            ) from cleanup_exc

    def _release_reused_lease(
        self,
        session: str,
        *,
        endpoint: str,
        lease_id: str,
        log: LogFn | None = None,
    ) -> dict[str, Any] | None:
        """Release a reuser's lease atomically inside `session_<name>.lock`, stopping the instance if and only if
        a prior creator already requested reclaim AND no other leases remain."""
        if not endpoint:
            return None
        try:
            return self.stop_machine(
                session=session,
                only_if_endpoint=endpoint,
                release_lease_id=lease_id,
                request_reclaim=False,
                log=log,
            )
        except Exception as cleanup_exc:
            self._emit(
                log,
                f"❌ 释放复用租约并检查延后回收实例 '{session}' ({endpoint}) 失败，请手动检查 `cws machine stop -s {session}`：{cleanup_exc}",
            )
            raise ColabCLIError(
                f"实例 '{session}' (endpoint={endpoint}) 延后回收失败，可能仍在计费，请手动停机：{cleanup_exc}"
            ) from cleanup_exc

    def start_machine(
        self,
        *,
        session: str,
        gpu: str = "L4",
        mount_drive: bool = True,
        readonly_drive: bool = False,
        note: str = "",
        lease_id: str | None = None,
        log: LogFn | None = None,
    ) -> dict[str, Any]:
        clean_session = validate_safe_identifier(session, "会话名称")
        norm_gpu = normalize_gpu(gpu)
        if mount_drive and hasattr(self.client, "ensure_drive_ready"):
            self.client.ensure_drive_ready()
        self._emit(log, f"[1/3] 准备 Colab 会话 '{clean_session}'（目标硬件: {norm_gpu}）...")

        start_balance: float | None = None
        try:
            start_balance = self.client.usage().balance_ccu
        except ColabCLIError:
            pass

        own_temp_lease = lease_id is None
        effective_lease_id = lease_id or f"up_{uuid.uuid4().hex[:8]}"

        info, created, lease_acquired = self._ensure_session_with_lease(
            clean_session, norm_gpu, lease_id=effective_lease_id
        )
        # Protect EVERY step after allocation (including meter recording!) so nothing can leak a newly allocated GPU
        try:
            meter_entry = self.meter.record_start(
                clean_session,
                norm_gpu,
                endpoint=info.endpoint,
                start_balance_ccu=start_balance,
                note=note or ("新建实例" if created else "复用实例"),
            )
            self._emit(
                log,
                f"    {'已新建' if created else '已复用'}会话 {clean_session}（硬件: {info.hardware}，endpoint: {info.endpoint}）",
            )

            drive_result: dict[str, Any] | None = None
            if mount_drive:
                self._emit(log, "[2/3] 正在通过 colab-ext 零浏览器静默挂载 Google Drive...")
                drive_result = self.client.mount_drive(clean_session, readonly=readonly_drive)
                self._emit(log, f"    Drive 已挂载至 {drive_result['mount_path']}")

            self._emit(log, "[3/3] 初始化云端工作目录 /content/workstation ...")
            self._ensure_remote_runtime_dir(clean_session)
        except BaseException:
            if created:
                self._safe_rollback_new_session(
                    clean_session,
                    endpoint=info.endpoint,
                    lease_id=effective_lease_id if lease_acquired else None,
                    log=log,
                )
            elif lease_acquired and info.endpoint:
                self._release_reused_lease(
                    clean_session,
                    endpoint=info.endpoint,
                    lease_id=effective_lease_id,
                    log=log,
                )
            raise

        if own_temp_lease and lease_acquired and info.endpoint:
            self.leases.clear_reclaim_request(info.endpoint)
            self.leases.release(info.endpoint, effective_lease_id)

        return {
            "session": info.to_dict(),
            "created": created,
            "drive": drive_result,
            "meter": {
                "gpu": meter_entry.gpu,
                "endpoint": meter_entry.endpoint,
                "rate_ccu_per_hour": meter_entry.rate_ccu_per_hour,
                "started_iso": meter_entry.started_iso,
            },
        }

    def stop_machine(
        self,
        *,
        session: str,
        only_if_endpoint: str = "",
        release_lease_id: str | None = None,
        request_reclaim: bool = True,
        verify_retries: int = 3,
        verify_delay: float = 2.0,
        log: LogFn | None = None,
    ) -> dict[str, Any]:
        clean_session = validate_safe_identifier(session, "会话名称")
        self._emit(log, f"[1/3] 检查本地隧道、保活与会话 '{clean_session}' 状态...")

        tracked = self.meter.get_entry(clean_session)
        expected_endpoint = only_if_endpoint or (str(tracked.get("endpoint", "")) if tracked else "")

        pre_stop_check: Callable[[Any], bool] | None = None
        if release_lease_id:
            def _check_and_release(info: Any) -> bool:
                ep = str(getattr(info, "endpoint", "") or expected_endpoint)
                _, should_stop = self.leases.release_for_rollback(
                    ep, release_lease_id, request_reclaim=request_reclaim
                )
                return should_stop

            pre_stop_check = _check_and_release

        self._emit(log, f"[2/3] 停止并核验释放 Colab 实例 '{clean_session}'...")
        if pre_stop_check is not None and _accepts_kwarg(self.client.stop_session, "pre_stop_check"):
            stop_res = self.client.stop_session(
                clean_session,
                expected_endpoint=expected_endpoint,
                only_if_endpoint=only_if_endpoint,
                pre_stop_check=pre_stop_check,
                verify_retries=verify_retries,
                verify_delay=verify_delay,
            )
        else:
            if pre_stop_check is not None:
                _, should_stop = self.leases.release_for_rollback(
                    expected_endpoint, release_lease_id, request_reclaim=request_reclaim
                )
                if not should_stop:
                    stop_res = {
                        "session": clean_session,
                        "already_stopped": False,
                        "skipped_endpoint_mismatch": False,
                        "skipped_active_leases": True,
                        "endpoint": expected_endpoint,
                        "endpoint_verified_gone": False,
                        "hardware": "",
                        "remaining_sessions": [],
                        "usage": None,
                        "usage_query_status": "skipped",
                    }
                else:
                    stop_res = self.client.stop_session(
                        clean_session,
                        expected_endpoint=expected_endpoint,
                        only_if_endpoint=only_if_endpoint,
                        verify_retries=verify_retries,
                        verify_delay=verify_delay,
                    )
            else:
                stop_res = self.client.stop_session(
                    clean_session,
                    expected_endpoint=expected_endpoint,
                    only_if_endpoint=only_if_endpoint,
                    verify_retries=verify_retries,
                    verify_delay=verify_delay,
                )

        if stop_res.get("skipped_endpoint_mismatch"):
            if release_lease_id and expected_endpoint:
                self.leases.release_for_rollback(expected_endpoint, release_lease_id, request_reclaim=False)
            self._emit(
                log,
                f"    会话 '{clean_session}' 当前已指向新实例 {stop_res.get('current_endpoint')}，跳过对旧实例 {only_if_endpoint} 的停机。",
            )
            return {"stop": stop_res, "billing": None}

        if stop_res.get("skipped_active_leases"):
            self._emit(
                log,
                f"⚠️ 实例 '{clean_session}' ({stop_res.get('endpoint') or expected_endpoint}) 仍有其他并发或运行中的任务租约（或非回收方），本次保留实例。",
            )
            return {"stop": stop_res, "billing": None}

        # Only tear down local tunnel/keepalive/deployment/meter AFTER stop_session confirmed release!
        t_status = self.tunnel.status()
        if t_status.get("running") and t_status.get("session") == clean_session:
            try:
                self.tunnel.stop()
                self._emit(log, "    已关闭关联的本地 SSH 隧道与防休眠保活进程")
            except ColabCLIError as exc:
                self._emit(log, f"    ⚠️ 清理本地隧道警告：{exc}")

        try:
            self.keepalive.stop(clean_session)
        except Exception as exc:  # noqa: BLE001
            self._emit(log, f"    ⚠️ 清理本地保活进程警告：{exc}")

        stopped_ep = stop_res.get("endpoint") or expected_endpoint
        if stopped_ep:
            try:
                self.leases.clear_endpoint(stopped_ep)
            except OSError as exc:
                self._emit(log, f"    ⚠️ 清理本地租约文件警告：{exc}")

        usage_data = stop_res.get("usage") or {}
        settlement: dict[str, Any] | None = None
        try:
            settlement = self.meter.settle_stop(
                clean_session,
                target_endpoint=stopped_ep,
                target_endpoint_verified_gone=bool(stop_res.get("endpoint_verified_gone", True)),
                fallback_gpu=stop_res.get("hardware") or None,
                end_balance_ccu=usage_data.get("balance_ccu"),
                current_rate_ccu_per_hour=usage_data.get("rate_ccu_per_hour"),
                usage_query_status=str(stop_res.get("usage_query_status", "query_failed")),
                remaining_sessions=stop_res.get("remaining_sessions") or [],
            )
        except OSError as exc:
            if not only_if_endpoint:
                raise
            self._emit(log, f"    ⚠️ GPU 已确认释放，但写入本地计费结账文件失败：{exc}")

        try:
            self.clear_deployment_if_session(clean_session, endpoint=stopped_ep)
        except OSError as exc:
            self._emit(log, f"    ⚠️ 清理本地部署状态警告：{exc}")

        if settlement is not None:
            self._emit(log, "[3/3] 释放核验完成：\n" + settlement["report_text"])
        return {
            "stop": stop_res,
            "billing": settlement,
        }

    def check_remote_model_cache(
        self,
        session: str,
        remote_sync_script: str,
        drive_model_dir: str,
        *,
        expected_repo: str,
        expected_revision: str = "",
    ) -> dict[str, Any]:
        proc = self.client.ssh_run(
            session,
            'python3 "$1" check-cache --dir "$2" --allowed-root "$3" --expected-repo "$4" --expected-revision "$5"',
            args=(
                remote_sync_script,
                drive_model_dir,
                self.settings.drive_models_dir,
                expected_repo,
                expected_revision,
            ),
            timeout=30,
        )
        return extract_cws_json((proc.stdout or "") + "\n" + (proc.stderr or ""))

    def scan_drive_cache(
        self,
        *,
        session: str | None = None,
        auto_start_cpu: bool = False,
        log: LogFn | None = None,
    ) -> dict[str, Any]:
        if hasattr(self.client, "ensure_drive_ready"):
            self.client.ensure_drive_ready()
        target_session = validate_safe_identifier(session, "会话名称") if session else None
        if not target_session:
            active = self.client.sessions()
            if active:
                cpu_sessions = [s for s in active if (s.hardware or "").upper() == "CPU"]
                target_session = cpu_sessions[0].name if cpu_sessions else active[0].name
            elif auto_start_cpu:
                target_session = self.settings.prep_session
                self.start_machine(session=target_session, gpu="CPU", mount_drive=True, note="扫描 Drive 缓存", log=log)
            else:
                raise ColabCLIError(
                    "当前没有活跃的 Colab 会话来扫描 Google Drive。"
                    "请先启动免费 CPU 会话（`cws machine up -s cws-prep --gpu CPU`）或传 `--auto-start-cpu`。"
                )

        self._emit(log, f"正在通过会话 '{target_session}' 扫描 Google Drive 缓存...")
        self.client.mount_drive(target_session, readonly=False)
        remote_script = self._upload_helper(target_session, "drive_sync.py")
        # Execute via Jupyter kernel (`colab exec`) rather than SSH so scanning NEVER conflicts
        # with an active SSH tunnel on the same Colab runtime (HTTP 429 single-SSH-slot limit).
        scan_code = (
            "import subprocess, sys\n"
            f"cmd = [sys.executable, {remote_script!r}, 'scan', '--drive-root', {self.settings.drive_studio_dir!r}, "
            f"'--nvme-root', {self.settings.remote_work_root!r}]\n"
            "res = subprocess.run(cmd, capture_output=True, text=True, check=False)\n"
            "if res.stdout:\n"
            "    print(res.stdout, end='')\n"
            "if res.stderr:\n"
            "    print(res.stderr, end='', file=sys.stderr)\n"
            "if res.returncode != 0:\n"
            "    raise SystemExit(res.returncode)\n"
        )
        proc = self.client.exec_python(target_session, scan_code, timeout=90)
        result = extract_cws_json((proc.stdout or "") + "\n" + (proc.stderr or ""))
        if not result.get("ok"):
            raise ColabCLIError(f"扫描 Drive 缓存失败：{result.get('error')}")
        result["scanned_via_session"] = target_session
        return result

    def download_model(
        self,
        model_key: str,
        *,
        session: str | None = None,
        allow_gpu_download: bool = False,
        keep_prep_session: bool = False,
        revision: str = "",
        log: LogFn | None = None,
    ) -> dict[str, Any]:
        """Stage 2a: Download HF weights into immutable Drive revision using 0 CCU CPU by default."""
        model = self.registry.get(model_key)
        target_session = validate_safe_identifier(session or self.settings.prep_session, "会话名称")

        existing = self.client.inspect_session(target_session)
        target_hw = existing.hardware if existing.exists else "CPU"
        guard = evaluate_download_gpu(target_hw, model.disk_gb, allow_gpu_download=allow_gpu_download)
        if guard.level == "block":
            raise ColabCLIError(guard.message)
        if guard.level == "warn":
            self._emit(log, f"⚠️ {guard.message}")

        lease_id = f"dl_{uuid.uuid4().hex[:8]}"
        self._emit(
            log,
            f"[1/4] 准备会话 '{target_session}'（{target_hw}）并确认 Google Drive 挂载...",
        )
        m_info = self.start_machine(
            session=target_session,
            gpu=target_hw,
            mount_drive=True,
            note=f"0 CCU 下载模型 {model.key}" if target_hw == "CPU" else f"下载模型 {model.key}",
            lease_id=lease_id,
            log=log,
        )
        created_cpu = bool(m_info.get("created"))
        endpoint = str((m_info.get("session") or {}).get("endpoint", ""))

        effective_revision = revision.strip() or (model.revision or "")
        drive_dest = f"{self.settings.drive_models_dir}/{model.key}"
        remote_token_file = ""
        try:
            self._emit(log, "[2/4] 安装 huggingface_hub 并上传远端同步脚本...")
            self.client.install_packages(target_session, ["huggingface_hub"])
            remote_script = self._upload_helper(target_session, "drive_sync.py")
            remote_token_file = self.upload_hf_token_file(target_session)

            self._emit(log, f"[3/4] 开始从 HuggingFace 下载 {model.repo_id} -> {drive_dest}（预计 {model.disk_gb}GB）...")
            proc = self.client.ssh_run(
                target_session,
                'python3 "$1" download --repo-id "$2" --model-key "$3" --dest "$4" '
                '--allowed-dst-root "$5" --hf-token-file "$6" --revision "$7"',
                args=(
                    remote_script,
                    model.repo_id,
                    model.key,
                    drive_dest,
                    self.settings.drive_models_dir,
                    remote_token_file,
                    effective_revision,
                ),
                timeout=3600,
            )
            res = extract_cws_json((proc.stdout or "") + "\n" + (proc.stderr or ""))
            if not res.get("ok"):
                raise ColabCLIError(f"模型下载失败：{res.get('error')}")
        except BaseException:
            if created_cpu and not keep_prep_session:
                self._safe_rollback_new_session(target_session, endpoint=endpoint, lease_id=lease_id, log=log)
            elif endpoint:
                self._release_reused_lease(target_session, endpoint=endpoint, lease_id=lease_id, log=log)
            raise
        finally:
            if remote_token_file:
                self.cleanup_remote_token_file(target_session, remote_token_file)

        stopped_prep = False
        if created_cpu and not keep_prep_session:
            self._emit(log, f"[4/4] 下载并校验完毕，自动检查并释放临时 CPU 会话 '{target_session}'...")
            stop_out = self.stop_machine(
                session=target_session,
                only_if_endpoint=endpoint,
                release_lease_id=lease_id,
                request_reclaim=True,
                log=log,
            )
            stop_detail = stop_out.get("stop") or {}
            stopped_prep = not bool(
                stop_detail.get("skipped_active_leases") or stop_detail.get("skipped_endpoint_mismatch")
            )
        elif keep_prep_session:
            if endpoint:
                self.leases.clear_reclaim_request(endpoint)
                self.leases.release(endpoint, lease_id)
            self._emit(log, "[4/4] 下载完成并已原子发布到 Google Drive。")
        else:
            if endpoint:
                stop_out = self._release_reused_lease(target_session, endpoint=endpoint, lease_id=lease_id, log=log)
                stop_detail = (stop_out or {}).get("stop") or {}
                stopped_prep = not bool(
                    stop_detail.get("skipped_active_leases") or stop_detail.get("skipped_endpoint_mismatch")
                )
            self._emit(log, "[4/4] 下载完成并已原子发布到 Google Drive。")

        return {
            "model_key": model.key,
            "repo_id": model.repo_id,
            "drive_path": drive_dest,
            "session": target_session,
            "stopped_prep_session": stopped_prep,
            "guardrail": guard.model_dump(),
            "manifest": res.get("manifest"),
        }

    def deploy_model(
        self,
        model_key: str,
        *,
        session: str | None = None,
        gpu: str | None = None,
        use_drive_cache: bool = True,
        cpu_offload: bool | None = None,
        load_in_4bit: bool = False,
        force_gpu: bool = False,
        start_tunnel: bool = True,
        wait_ready: bool = True,
        ready_timeout_sec: float = 600.0,
        local_port: int | None = None,
        log: LogFn | None = None,
    ) -> dict[str, Any]:
        """Stage 2b: Boot GPU VM, verify & stage Drive cache -> NVMe, launch runner & wait until ready."""
        model = self.registry.get(model_key)
        target_gpu = normalize_gpu(gpu or model.recommended_gpu)
        target_session = validate_safe_identifier(session or f"cws-{model.key}", "会话名称")

        if local_port is not None and not 1024 <= local_port <= 65535:
            raise ValueError(f"本地隧道端口必须在 1024-65535 之间，当前值：{local_port}")

        if model.runtime == "llama_cpp" and not use_drive_cache:
            raise ColabCLIError("llama_cpp 需要先通过 `cws model download <key>` 下载 .gguf 到 Drive 再部署，不能关闭 Drive 缓存。")
        if model.supports_vision and model.runtime in ("vllm", "llama_cpp"):
            raise ColabCLIError(f"运行时 '{model.runtime}' 暂不支持多模态视觉输入，请使用 'transformers'。")
        if model.lora_path and model.runtime == "llama_cpp":
            raise ColabCLIError("运行时 'llama_cpp' 暂不支持挂载 LoRA adapter。")

        guard = evaluate_deploy_gpu(model, target_gpu)
        if guard.level == "block" and not force_gpu:
            raise ColabCLIError(guard.message + "（如确认强制运行请传 --force-gpu）")
        if guard.level == "warn":
            self._emit(log, f"⚠️ {guard.message}")

        if not use_drive_cache:
            direct_dl_guard = evaluate_download_gpu(target_gpu, model.disk_gb, allow_gpu_download=force_gpu)
            if direct_dl_guard.level == "block":
                raise ColabCLIError(
                    f"已拦截防烧钱：关闭 Drive 缓存会让高价 {target_gpu} 直接从 HuggingFace 拉取约 {model.disk_gb:.1f}GB 模型。"
                    f"请先用 0 CCU CPU 运行 `cws model download {model.base_model_key or model.key}`，或传 --force-gpu 强制继续。"
                )

        effective_offload = guard.suggest_cpu_offload if cpu_offload is None else cpu_offload
        base_key = model.base_model_key or model.key
        lease_prefix = f"deploy_{target_session}_"
        lease_id = f"{lease_prefix}{uuid.uuid4().hex[:8]}"

        self._emit(log, f"[1/6] 启动或复用 GPU 会话 '{target_session}'（显卡: {target_gpu}）...")
        machine_info = self.start_machine(
            session=target_session,
            gpu=target_gpu,
            mount_drive=use_drive_cache or (bool(model.lora_path) and not str(model.lora_path).startswith("hf:")),
            note=f"部署模型 {model.key}",
            lease_id=lease_id,
            log=log,
        )
        created_new_gpu = bool(machine_info.get("created"))
        endpoint = str((machine_info.get("session") or {}).get("endpoint", ""))
        remote_token_file = ""

        try:
            # Colab allows only 1 concurrent SSH session per runtime; cleanly pause our own tunnel on the
            # same session before running SSH deploy commands, then reconnect at step [6/6].
            t_status = self.tunnel.status()
            if t_status.get("running") and t_status.get("session") == target_session:
                self._emit(
                    log,
                    f"    检测到会话 '{target_session}' 已有本地隧道占用 SSH 通道，先临时断开，部署就绪后自动重连...",
                )
                self.tunnel.stop()

            drive_model_dir = f"{self.settings.drive_models_dir}/{base_key}"
            nvme_model_dir = f"{self.settings.remote_models_dir}/{base_key}"
            resolved_model_path = model.repo_id
            stage_info: dict[str, Any] | None = None

            remote_sync_script = self._upload_helper(target_session, "drive_sync.py")
            if use_drive_cache:
                self._emit(log, "[2/6] 校验 Google Drive 缓存版本并拷贝至本地 NVMe SSD（避免 FUSE 限速）...")
                cache_chk = self.check_remote_model_cache(
                    target_session,
                    remote_sync_script,
                    drive_model_dir,
                    expected_repo=model.repo_id,
                    expected_revision=model.revision or "",
                )
                if cache_chk.get("hit"):
                    stage_proc = self.client.ssh_run(
                        target_session,
                        'python3 "$1" stage --src "$2" --dst "$3" '
                        '--allowed-src-root "$4" --allowed-dst-root "$5" '
                        '--expected-repo "$6" --expected-revision "$7" --workers 8',
                        args=(
                            remote_sync_script,
                            drive_model_dir,
                            nvme_model_dir,
                            self.settings.drive_models_dir,
                            self.settings.remote_models_dir,
                            model.repo_id,
                            model.revision or "",
                        ),
                        timeout=1800,
                    )
                    stage_info = extract_cws_json((stage_proc.stdout or "") + "\n" + (stage_proc.stderr or ""))
                    if not stage_info.get("ok"):
                        raise ColabCLIError(f"从 Drive 拷贝模型到本地 NVMe 失败：{stage_info.get('error')}")
                    resolved_model_path = nvme_model_dir
                    self._emit(
                        log,
                        f"    NVMe 校验拷贝完成：{stage_info.get('size_gb')}GB，耗时 {stage_info.get('elapsed_sec')}s（{stage_info.get('speed_mb_s')} MB/s）",
                    )
                else:
                    if model.runtime == "llama_cpp":
                        raise ColabCLIError(
                            f"Drive 中未找到匹配的 GGUF 缓存（{cache_chk.get('reason')}），请先执行 `cws model download {base_key}`。"
                        )
                    dl_guard = evaluate_download_gpu(target_gpu, model.disk_gb, allow_gpu_download=force_gpu)
                    if dl_guard.level == "block":
                        raise ColabCLIError(
                            f"Google Drive 中尚未缓存匹配版本的模型 '{base_key}'（原因：{cache_chk.get('reason')}），"
                            f"为防止高价卡 {target_gpu} 白烧额度，请先执行 `cws model download {base_key}`，"
                            "或显式传 `--force-gpu` 允许在 GPU 上直接拉取。"
                        )
                    self._emit(
                        log,
                        f"    Drive 缓存未命中（{cache_chk.get('reason')}），将由远端直接从 HuggingFace 拉取 {model.repo_id}。",
                    )
            else:
                self._emit(log, "[2/6] 已跳过 Drive 缓存，远端将直接从 HuggingFace 加载权重。")

            resolved_lora_path = ""
            if model.lora_path:
                if model.lora_path.startswith("hf:"):
                    resolved_lora_path = model.lora_path[3:]
                else:
                    src_lora = f"{self.settings.drive_checkpoints_dir}/{model.lora_path}"
                    dst_lora = f"{self.settings.remote_work_root}/loras/{model.key}"
                    self._emit(log, f"    正在将 LoRA 权重校验同步至本地 NVMe: {src_lora} -> {dst_lora}")
                    lora_proc = self.client.ssh_run(
                        target_session,
                        'python3 "$1" stage --src "$2" --dst "$3" '
                        '--allowed-src-root "$4" --allowed-dst-root "$5" --workers 4',
                        args=(
                            remote_sync_script,
                            src_lora,
                            dst_lora,
                            self.settings.drive_checkpoints_dir,
                            f"{self.settings.remote_work_root}/loras",
                        ),
                        timeout=300,
                    )
                    lora_res = extract_cws_json((lora_proc.stdout or "") + "\n" + (lora_proc.stderr or ""))
                    if not lora_res.get("ok"):
                        raise ColabCLIError(f"同步 LoRA 权重失败：{lora_res.get('error')}")
                    resolved_lora_path = dst_lora

            pkgs = packages_for_model(model, load_in_4bit=load_in_4bit)
            self._emit(log, f"[3/6] 在 Colab 实例安装运行时依赖（{len(pkgs)} 个包，跳过重装 torch）...")
            self.client.install_packages(target_session, pkgs)

            self._emit(log, "[4/6] 上传统一推理引擎 remote/runner.py ...")
            self._upload_helper(target_session, "runner.py")
            remote_token_file = self.upload_hf_token_file(target_session)

            effective_gguf_file = model.gguf_file or ""
            if (
                not effective_gguf_file
                and model.runtime == "diffusers_auraflow"
                and target_gpu == "T4"
                and model.repo_id == "purplesmartai/pony-v7-base"
            ):
                effective_gguf_file = "gguf/base-v7-Q8_0.gguf"

            instance_id = uuid.uuid4().hex
            self._emit(log, f"[5/6] 启动远端推理服务并校验新实例 /health（capability={model.capability}, runtime={model.runtime}）...")
            launch_proc = self.client.ssh_run(
                target_session,
                LAUNCH_RUNNER_BASH,
                args=(
                    self.settings.remote_work_root,
                    model.key,
                    model.repo_id,
                    resolved_model_path,
                    model.revision or "",
                    model.capability,
                    model.runtime,
                    "1" if model.supports_vision else "0",
                    "1" if model.trust_remote_code else "0",
                    resolved_lora_path,
                    "1" if effective_offload else "0",
                    "1" if load_in_4bit else "0",
                    str(self.settings.remote_server_port),
                    instance_id,
                    remote_token_file,
                    effective_gguf_file,
                ),
                timeout=120,
            )
            if launch_proc.stdout.strip():
                self._emit(log, "    " + launch_proc.stdout.strip())

            tunnel_info: dict[str, Any] | None = None
            runner_health: dict[str, Any] | None = None
            effective_local_port = local_port or self.settings.remote_port
            if start_tunnel:
                self._emit(log, "[6/6] 建立本地 SSH 隧道并等待远端模型加载就绪（自动拦截加载报错）...")
                tunnel_info = self.tunnel.start(
                    target_session,
                    local_port=effective_local_port,
                    remote_port=self.settings.remote_server_port,
                )
                effective_local_port = int(tunnel_info["local_port"])
                runner_health = self._verify_forwarded_runner(
                    effective_local_port,
                    instance_id,
                    wait_ready=wait_ready,
                    ready_timeout_sec=ready_timeout_sec,
                )
                self._emit(
                    log,
                    f"    隧道与模型校验通过（status={runner_health.get('status')}）：127.0.0.1:{effective_local_port} -> Colab({target_session})",
                )
            elif wait_ready:
                self._emit(log, "[6/6] 已跳过隧道，正在远端直接轮询模型加载直至就绪（自动拦截加载报错）...")
                runner_health = self._verify_remote_runner_direct(
                    target_session,
                    self.settings.remote_server_port,
                    instance_id,
                    ready_timeout_sec=ready_timeout_sec,
                )
                self._emit(
                    log,
                    f"    远端模型加载就绪（status={runner_health.get('status')}），可稍后执行 `cws tunnel start`。",
                )
            else:
                self._emit(log, "[6/6] 已按要求跳过隧道与就绪等待，可稍后执行 `cws tunnel start`。")

            deployment = {
                "session": target_session,
                "endpoint": endpoint,
                "lease_id": lease_id,
                "gpu": target_gpu,
                "model_key": model.key,
                "model_name": model.name,
                "repo_id": model.repo_id,
                "capability": model.capability,
                "runtime": model.runtime,
                "supports_vision": model.supports_vision,
                "lora_path": resolved_lora_path or None,
                "model_path": resolved_model_path,
                "staged_from_drive": stage_info is not None,
                "cpu_offload": effective_offload,
                "load_in_4bit": load_in_4bit,
                "instance_id": instance_id,
                "runner_status": (runner_health or {}).get("status", "loading"),
                "deployed_at": datetime.now(UTC).isoformat(),
                "local_port": effective_local_port,
            }
            self.save_deployment_state(deployment)
            # Keep ONLY this latest deployment lease for `(target_session, endpoint)` (handles interleaved A->B->A deploys)
            # and clear any pending creator reclaim since a healthy runner now owns the endpoint.
            if endpoint:
                self.leases.replace_session_leases(
                    target_session,
                    endpoint,
                    prefix=lease_prefix,
                    keep_lease_id=lease_id,
                )
        except BaseException:
            if created_new_gpu:
                self._safe_rollback_new_session(target_session, endpoint=endpoint, lease_id=lease_id, log=log)
            elif endpoint:
                self._release_reused_lease(target_session, endpoint=endpoint, lease_id=lease_id, log=log)
            raise
        finally:
            if remote_token_file:
                self.cleanup_remote_token_file(target_session, remote_token_file)

        return {
            "deployment": deployment,
            "machine": machine_info,
            "stage": stage_info,
            "tunnel": tunnel_info,
            "runner_health": runner_health,
            "guardrail": guard.model_dump(),
        }
