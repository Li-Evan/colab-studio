"""Stage 3b: CLI-first & Agent-friendly LoRA Training Manager with Drive uniqueness, lease-safe rollback & ref-counted keepalive."""

from __future__ import annotations

import json
import re
import tarfile
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from colab_studio.colab_cli import ColabClient, ColabCLIError
from colab_studio.config import Settings, normalize_gpu, validate_safe_identifier
from colab_studio.locking import atomic_write_text, file_lock
from colab_studio.prepare import LogFn, WorkstationManager, extract_cws_json
from colab_studio.registry import (
    ModelRegistry,
    ModelSpec,
    evaluate_deploy_gpu,
    evaluate_download_gpu,
)
from colab_studio.tunnel import KeepaliveManager

TrainTaskType = Literal["llm_lora", "image_lora"]
TERMINAL_TRAIN_STATUSES = frozenset({"completed", "failed", "cancelled"})

TRAIN_PACKAGES: dict[str, list[str]] = {
    "llm_lora": ["transformers>=4.46.0", "accelerate", "peft>=0.13.0", "bitsandbytes", "sentencepiece", "protobuf"],
    "image_lora": ["diffusers>=0.32.0", "transformers", "accelerate", "peft>=0.13.0", "torchvision", "pillow"],
}

LAUNCH_TRAIN_BASH = r"""
set -euo pipefail
JOB_DIR="$1"
TRAINER_SCRIPT="$2"
CONFIG_FILE="$3"
HF_TOKEN_FILE="$4"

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

mkdir -p "$JOB_DIR"
LOG_FILE="${JOB_DIR}/train.log"
PID_FILE="${JOB_DIR}/train.pid"

HF_TOKEN="$HF_TOKEN_VAL" nohup python3 "$TRAINER_SCRIPT" --config "$CONFIG_FILE" \
  </dev/null >"$LOG_FILE" 2>&1 &
NEW_PID=$!
echo "$NEW_PID" > "$PID_FILE"
sleep 1
if ! kill -0 "$NEW_PID" 2>/dev/null; then
  echo "训练进程启动后立即退出，最近日志：" >&2
  tail -n 40 "$LOG_FILE" >&2 || true
  exit 1
fi
echo "TRAIN_PID=${NEW_PID}"
"""

STOP_TRAIN_BASH = r"""
set -euo pipefail
PID_FILE="$1"
CONFIG_FILE="$2"

is_alive() {
  local p="$1"
  kill -0 "$p" 2>/dev/null || return 1
  local st
  st="$(ps -p "$p" -o stat= 2>/dev/null | tr -d '[:space:]' || true)"
  [[ -n "$st" && "$st" != Z* ]]
}

stop_one_pid() {
  local target_pid="$1"
  local args
  args="$(ps -p "$target_pid" -o args= 2>/dev/null || true)"
  if [[ "$args" != *"trainer.py"* ]] || [[ "$args" != *"$CONFIG_FILE"* ]]; then
    return 2
  fi
  kill "$target_pid" 2>/dev/null || true
  for _ in $(seq 1 16); do
    is_alive "$target_pid" || break
    sleep 0.5
  done
  if is_alive "$target_pid"; then
    kill -9 "$target_pid" 2>/dev/null || true
    sleep 0.5
  fi
  if is_alive "$target_pid"; then
    echo "错误：无法终止训练进程 PID ${target_pid}" >&2
    return 1
  fi
  return 0
}

find_matching_pids() {
  python3 - "$CONFIG_FILE" <<'PYEOF'
import subprocess, sys
cfg = sys.argv[1]
res = subprocess.run(["ps", "-eo", "pid=,stat=,args="], capture_output=True, text=True, check=True)
for line in res.stdout.splitlines():
    parts = line.strip().split(None, 2)
    if len(parts) < 3 or not parts[0].isdigit():
        continue
    pid, stat_str, cmd = parts[0], parts[1], parts[2]
    if stat_str.startswith("Z"):
        continue
    if "trainer.py" in cmd and cfg in cmd:
        print(pid)
PYEOF
}

stopped_any=0
if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$PID" ]] && is_alive "$PID"; then
    rc=0
    stop_one_pid "$PID" || rc=$?
    if [[ $rc -eq 2 ]]; then
      ARGS="$(ps -p "$PID" -o args= 2>/dev/null || true)"
      echo "错误：PID ${PID} 不属于当前训练任务（cmdline=${ARGS}），已拒绝发信号。" >&2
      exit 1
    elif [[ $rc -ne 0 ]]; then
      exit 1
    fi
    stopped_any=1
  fi
  rm -f "$PID_FILE"
fi

# Even if PID_FILE was missing or stale, scan live process table for any trainer.py running this exact CONFIG_FILE!
for mp in $(find_matching_pids); do
  stop_one_pid "$mp"
  stopped_any=1
done

REMAINING="$(find_matching_pids)"
if [[ -n "$REMAINING" ]]; then
  echo "错误：仍有属于当前训练任务的进程未退出（PID=${REMAINING}）" >&2
  exit 1
fi

if [[ "$stopped_any" -eq 1 ]]; then
  echo "STOP_RESULT=stopped"
else
  echo "STOP_RESULT=no_process_found"
fi
"""

VERIFIED_STOP_RESULTS = ("STOP_RESULT=stopped", "STOP_RESULT=already_exited", "STOP_RESULT=no_process_found")


class TrainStartParams(BaseModel):
    """Shared validation schema used by BOTH CLI and Web API before booting any paid GPU."""

    base_model_key: str = Field(..., min_length=1, max_length=64)
    dataset_name: str = Field(..., min_length=1, max_length=64)
    task_type: TrainTaskType = "llm_lora"
    session: str | None = Field(default=None, max_length=64)
    gpu: str | None = None
    job_id: str | None = Field(default=None, max_length=64)
    epochs: float = Field(default=2.0, gt=0.0, le=100.0)
    learning_rate: float | None = Field(default=None, gt=0.0, le=1.0)
    batch_size: int = Field(default=2, ge=1, le=64)
    grad_accum: int = Field(default=4, ge=1, le=128)
    lora_r: int = Field(default=16, ge=4, le=256)
    lora_alpha: int = Field(default=32, ge=4, le=512)
    max_seq_len: int = Field(default=1024, ge=128, le=16384)
    max_train_steps: int = Field(default=-1, ge=-1, le=100000)
    use_4bit: bool = True
    save_steps: int = Field(default=50, ge=1, le=10000)
    resolution: int = Field(default=1024, ge=256, le=1536)
    trigger_word: str = Field(default="", max_length=120)
    force_gpu: bool = False

    @field_validator("base_model_key")
    @classmethod
    def check_model_key(cls, value: str) -> str:
        return validate_safe_identifier(value, "模型 key")

    @field_validator("dataset_name")
    @classmethod
    def check_dataset(cls, value: str) -> str:
        return validate_safe_identifier(value, "数据集名称")

    @field_validator("session")
    @classmethod
    def check_session(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return validate_safe_identifier(value, "会话名称")

    @field_validator("job_id")
    @classmethod
    def check_job_id(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return validate_safe_identifier(value, "任务 ID")

    @field_validator("resolution")
    @classmethod
    def check_resolution(cls, value: int) -> int:
        if value % 16 != 0:
            raise ValueError("resolution 必须是 16 的倍数")
        return value


def validate_model_trainable(model: ModelSpec, task_type: TrainTaskType) -> None:
    """Strictly verify model supports the selected LoRA trainer BEFORE allocating any GPU."""
    if not model.supports_lora_training:
        raise ColabCLIError(
            f"模型 '{model.key}' 未开启 LoRA 训练支持（supports_lora_training=false），已拒绝启动付费训练。"
        )
    if task_type == "llm_lora":
        if model.capability != "chat" or model.runtime not in ("transformers", "vllm") or model.supports_vision:
            raise ColabCLIError(
                f"llm_lora 仅支持纯文本对话模型（capability=chat, runtime=transformers/vllm, supports_vision=false），"
                f"当前模型 '{model.key}' 不匹配。"
            )
    elif task_type == "image_lora" and (model.capability != "image" or model.runtime != "diffusers_sdxl"):
        raise ColabCLIError(
            f"image_lora 当前仅支持 SDXL 架构模型（runtime=diffusers_sdxl），"
            f"而模型 '{model.key}' 的 runtime 是 '{model.runtime}'。"
        )


class TrainingManager:
    """Manages datasets on Google Drive, background Colab training jobs, keepalives, and LoRA registration."""

    def __init__(
        self,
        settings: Settings,
        registry: ModelRegistry,
        client: ColabClient,
        workstation: WorkstationManager,
        keepalive: KeepaliveManager | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.client = client
        self.workstation = workstation
        self.keepalive = keepalive or workstation.keepalive
        self.jobs_file = settings.state_dir / "train_jobs.json"
        self._jobs_lock = settings.state_dir / ".train_jobs.json.lock"

    def _emit(self, log: LogFn | None, msg: str) -> None:
        if log is not None:
            log(msg)

    def _load_jobs_unlocked(self) -> dict[str, dict[str, Any]]:
        if not self.jobs_file.exists():
            return {}
        try:
            data = json.loads(self.jobs_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save_jobs_unlocked(self, jobs: dict[str, dict[str, Any]]) -> None:
        atomic_write_text(self.jobs_file, json.dumps(jobs, ensure_ascii=False, indent=2))

    def list_jobs(self) -> list[dict[str, Any]]:
        with file_lock(self._jobs_lock):
            jobs = list(self._load_jobs_unlocked().values())
        jobs.sort(key=lambda j: str(j.get("created_at", "")), reverse=True)
        return jobs

    def get_job_record(self, job_id: str) -> dict[str, Any]:
        with file_lock(self._jobs_lock):
            jobs = self._load_jobs_unlocked()
            if job_id not in jobs:
                raise KeyError(f"未找到训练任务 '{job_id}'")
            return dict(jobs[job_id])

    def _reserve_job_id(self, job_id: str, placeholder: dict[str, Any]) -> None:
        with file_lock(self._jobs_lock):
            jobs = self._load_jobs_unlocked()
            if job_id in jobs:
                raise ColabCLIError(f"训练任务 ID '{job_id}' 已存在，禁止覆盖历史任务，请换一个新的 --job-id。")
            jobs[job_id] = placeholder
            self._save_jobs_unlocked(jobs)

    def _update_job(self, job_id: str, record: dict[str, Any]) -> None:
        with file_lock(self._jobs_lock):
            jobs = self._load_jobs_unlocked()
            jobs[job_id] = record
            self._save_jobs_unlocked(jobs)

    def _assert_not_cancelled(self, job_id: str) -> None:
        with file_lock(self._jobs_lock):
            cur = self._load_jobs_unlocked().get(job_id)
            if isinstance(cur, dict) and cur.get("status") == "cancelled":
                raise ColabCLIError(f"训练任务 '{job_id}' 在启动过程中已被取消，已中止启动远端训练。")

    def _mark_job_running(self, job_id: str, record: dict[str, Any]) -> None:
        """Atomically transition a `starting` job to `running`; rejects transition if cancelled concurrently!"""
        with file_lock(self._jobs_lock):
            jobs = self._load_jobs_unlocked()
            cur = jobs.get(job_id)
            if isinstance(cur, dict) and cur.get("status") == "cancelled":
                raise ColabCLIError(f"训练任务 '{job_id}' 在启动过程中已被取消，拒绝覆写为 running。")
            jobs[job_id] = record
            self._save_jobs_unlocked(jobs)

    def _release_reservation(self, job_id: str) -> None:
        with file_lock(self._jobs_lock):
            jobs = self._load_jobs_unlocked()
            if jobs.get(job_id, {}).get("status") == "starting":
                jobs.pop(job_id, None)
                self._save_jobs_unlocked(jobs)

    def upload_dataset(
        self,
        local_path: Path,
        dataset_name: str,
        *,
        session: str | None = None,
        allow_gpu_upload: bool = False,
        keep_prep_session: bool = False,
        log: LogFn | None = None,
    ) -> dict[str, Any]:
        """Upload a local JSONL file or image+caption folder to Google Drive using low-cost CPU (~0.08 CCU/h) by default."""
        clean_name = validate_safe_identifier(dataset_name, "数据集名称")
        src = local_path.expanduser().resolve()
        if not src.exists():
            raise ColabCLIError(f"本地数据路径不存在: {src}")

        op_acct_fp = self.workstation.current_drive_account_fingerprint(force_refresh=True)
        target_session = validate_safe_identifier(session or self.settings.prep_session, "会话名称")
        existing = self.client.inspect_session(target_session)
        target_hw = existing.hardware if existing.exists else "CPU"
        guard = evaluate_download_gpu(target_hw, 1.0, allow_gpu_download=allow_gpu_upload)
        if guard.level == "block":
            raise ColabCLIError(guard.message)
        if guard.level == "warn":
            self._emit(log, f"⚠️ {guard.message}")

        lease_id = f"ds_{uuid.uuid4().hex[:8]}"
        self._emit(log, f"[1/3] 准备会话 '{target_session}'（{target_hw}）并挂载 Google Drive...")
        m_info = self.workstation.start_machine(
            session=target_session,
            gpu=target_hw,
            mount_drive=True,
            note=f"上传数据集 {clean_name}",
            lease_id=lease_id,
            log=log,
        )
        created_cpu = bool(m_info.get("created"))
        endpoint = str((m_info.get("session") or {}).get("endpoint", ""))

        drive_dest = f"{self.settings.drive_datasets_dir}/{clean_name}"
        try:
            self._emit(log, f"[2/3] 上传 {src} -> {drive_dest} ...")
            if src.is_file():
                remote_tmp = f"/tmp/cws_ds_{uuid.uuid4().hex[:8]}_{src.name}"
                self.client.upload(target_session, src, remote_tmp)
                self.client.ssh_run(
                    target_session,
                    'mkdir -p "$2" && mv "$1" "$2/$3" && ls -lh "$2/$3"',
                    args=(remote_tmp, drive_dest, src.name),
                    timeout=120,
                )
            else:
                with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp_tar:
                    tar_path = Path(tmp_tar.name)
                try:
                    with tarfile.open(tar_path, "w:gz") as tar:
                        for item in sorted(src.rglob("*")):
                            if item.is_file() and not item.name.startswith("."):
                                tar.add(item, arcname=str(item.relative_to(src)))
                    remote_tar = f"/tmp/cws_ds_{uuid.uuid4().hex[:8]}.tar.gz"
                    self.client.upload(target_session, tar_path, remote_tar)
                    self.client.ssh_run(
                        target_session,
                        'mkdir -p "$2" && tar -xzf "$1" -C "$2" && rm -f "$1"',
                        args=(remote_tar, drive_dest),
                        timeout=300,
                    )
                finally:
                    tar_path.unlink(missing_ok=True)
        except BaseException:
            if created_cpu and not keep_prep_session:
                self.workstation._safe_rollback_new_session(
                    target_session, endpoint=endpoint, lease_id=lease_id, log=log
                )
            elif endpoint:
                self.workstation._release_reused_lease(target_session, endpoint=endpoint, lease_id=lease_id, log=log)
            raise

        stopped_prep = False
        if created_cpu and not keep_prep_session:
            self._emit(log, f"[3/3] 数据集上传完成，自动检查并释放临时 CPU 会话 '{target_session}'...")
            stop_out = self.workstation.stop_machine(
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
                self.workstation.leases.clear_reclaim_request(endpoint)
                self.workstation.leases.release(endpoint, lease_id)
            self._emit(log, "[3/3] 数据集已写入 Google Drive。")
        else:
            if endpoint:
                stop_out = self.workstation._release_reused_lease(
                    target_session, endpoint=endpoint, lease_id=lease_id, log=log
                )
                stop_detail = (stop_out or {}).get("stop") or {}
                stopped_prep = not bool(
                    stop_detail.get("skipped_active_leases") or stop_detail.get("skipped_endpoint_mismatch")
                )
            self._emit(log, "[3/3] 数据集已写入 Google Drive。")

        if callable(getattr(self.client, "drive_token_and_account", None)):
            try:
                self.workstation.refresh_drive_cache_direct(log=log)
            except ColabCLIError:
                pass
        elif op_acct_fp is None:
            try:
                self.workstation.drive_cache.upsert_dataset(
                    name=clean_name,
                    drive_path=drive_dest,
                    drive_root=self.workstation.drive_scope_root(),
                    account_fingerprint=op_acct_fp,
                )
            except OSError:
                pass

        return {
            "dataset": clean_name,
            "local_source": str(src),
            "drive_path": drive_dest,
            "session": target_session,
            "stopped_prep_session": stopped_prep,
        }

    def start_training(
        self,
        *,
        base_model_key: str,
        dataset_name: str,
        task_type: TrainTaskType = "llm_lora",
        session: str | None = None,
        gpu: str | None = None,
        job_id: str | None = None,
        epochs: float = 2.0,
        learning_rate: float | None = None,
        batch_size: int = 2,
        grad_accum: int = 4,
        lora_r: int = 16,
        lora_alpha: int = 32,
        max_seq_len: int = 1024,
        max_train_steps: int = -1,
        use_4bit: bool = True,
        save_steps: int = 50,
        resolution: int = 1024,
        trigger_word: str = "",
        force_gpu: bool = False,
        log: LogFn | None = None,
    ) -> dict[str, Any]:
        """Submit a background LoRA training job on Colab GPU with Drive reservation, checkpoint sync & keepalive."""
        params = TrainStartParams(
            base_model_key=base_model_key,
            dataset_name=dataset_name,
            task_type=task_type,
            session=session,
            gpu=gpu,
            job_id=job_id,
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
            grad_accum=grad_accum,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            max_seq_len=max_seq_len,
            max_train_steps=max_train_steps,
            use_4bit=use_4bit,
            save_steps=save_steps,
            resolution=resolution,
            trigger_word=trigger_word,
            force_gpu=force_gpu,
        )

        model = self.registry.get(params.base_model_key)
        validate_model_trainable(model, params.task_type)

        clean_job_id = (
            params.job_id
            or f"train_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        )
        target_gpu = normalize_gpu(params.gpu or model.recommended_gpu)
        guard = evaluate_deploy_gpu(model, target_gpu)
        if guard.level == "block" and not params.force_gpu:
            raise ColabCLIError(guard.message + "（如确认强制运行请传 --force-gpu）")
        if guard.level == "warn":
            self._emit(log, f"⚠️ {guard.message}")

        target_session = params.session or validate_safe_identifier(f"cws-train-{model.key}", "会话名称")
        job_dir = f"{self.settings.remote_jobs_dir}/{clean_job_id}"
        drive_ckpt_dir = f"{self.settings.drive_checkpoints_dir}/{clean_job_id}"
        remote_cfg = f"{job_dir}/config.json"

        # Atomically reserve job_id locally (with full path fields so poll_status never KeyErrors during `starting`)
        self._reserve_job_id(
            clean_job_id,
            {
                "job_id": clean_job_id,
                "task_type": params.task_type,
                "base_model_key": model.key,
                "base_model_repo": model.repo_id,
                "dataset": params.dataset_name,
                "session": target_session,
                "gpu": target_gpu,
                "job_dir": job_dir,
                "config_file": remote_cfg,
                "status_file": f"{job_dir}/status.json",
                "log_file": f"{job_dir}/train.log",
                "drive_checkpoint_dir": drive_ckpt_dir,
                "status": "starting",
                "created_at": datetime.now(UTC).isoformat(),
            },
        )

        lease_id = f"train_{clean_job_id}"
        created_new_gpu = False
        endpoint = ""
        drive_ckpt_reserved = False
        remote_token_file = ""
        keepalive_started = False
        trainer_launch_attempted = False

        try:
            self._emit(log, f"[1/5] 启动训练 GPU 会话 '{target_session}'（显卡: {target_gpu}）...")
            machine_info = self.workstation.start_machine(
                session=target_session,
                gpu=target_gpu,
                mount_drive=True,
                note=f"训练任务 {clean_job_id} ({params.task_type})",
                lease_id=lease_id,
                log=log,
            )
            created_new_gpu = bool(machine_info.get("created"))
            endpoint = str((machine_info.get("session") or {}).get("endpoint", ""))
            self._assert_not_cancelled(clean_job_id)

            t_status = self.workstation.tunnel.status()
            if t_status.get("running") and t_status.get("session") == target_session:
                self._emit(log, f"    检测到会话 '{target_session}' 已有本地隧道占用 SSH 通道，已先断开以免冲突...")
                self.workstation.tunnel.stop()

            # Atomically reserve Drive checkpoint directory (prevents cross-workspace overwrite of same job_id!)
            reserve_proc = self.client.ssh_run(
                target_session,
                'mkdir -p "$1" && if mkdir "$2" 2>/dev/null; then echo "DRIVE_RESERVED"; else echo "DRIVE_EXISTS"; fi',
                args=(self.settings.drive_checkpoints_dir, drive_ckpt_dir),
                timeout=30,
            )
            if "DRIVE_EXISTS" in (reserve_proc.stdout or ""):
                raise ColabCLIError(
                    f"Google Drive 中已存在同名训练产物目录 '{drive_ckpt_dir}'，为避免覆盖旧权重已拒绝启动，请换一个新的 --job-id。"
                )
            drive_ckpt_reserved = True

            remote_sync = self.workstation._upload_helper(target_session, "drive_sync.py")
            drive_ds = f"{self.settings.drive_datasets_dir}/{params.dataset_name}"
            nvme_ds = f"{job_dir}/dataset"

            self._emit(log, f"[2/5] 将数据集从 Google Drive 拷贝至本地 NVMe: {drive_ds} -> {nvme_ds}")
            ds_proc = self.client.ssh_run(
                target_session,
                'python3 "$1" stage --src "$2" --dst "$3" '
                '--allowed-src-root "$4" --allowed-dst-root "$5" --workers 4',
                args=(
                    remote_sync,
                    drive_ds,
                    nvme_ds,
                    self.settings.drive_datasets_dir,
                    self.settings.remote_jobs_dir,
                ),
                timeout=600,
            )
            ds_res = extract_cws_json((ds_proc.stdout or "") + "\n" + (ds_proc.stderr or ""))
            if not ds_res.get("ok"):
                raise ColabCLIError(f"拷贝训练数据集失败（请先用 `cws train dataset-upload` 上传）：{ds_res.get('error')}")

            base_key = model.base_model_key or model.key
            drive_model_dir = f"{self.settings.drive_models_dir}/{base_key}"
            nvme_model_dir = f"{self.settings.remote_models_dir}/{base_key}"
            resolved_model_path = model.repo_id
            train_cache_lock = self.settings.state_dir / "locks" / f"model_cache_{base_key}.lock"
            with file_lock(train_cache_lock):
                cache_chk = self.workstation.check_remote_model_cache(
                    target_session,
                    remote_sync,
                    drive_model_dir,
                    expected_repo=model.repo_id,
                    expected_revision=model.revision or "",
                )
                if cache_chk.get("hit"):
                    self._emit(log, "    命中 Drive 模型缓存，正在校验拷贝基础权重至本地 NVMe...")
                    st_proc = self.client.ssh_run(
                        target_session,
                        'python3 "$1" stage --src "$2" --dst "$3" '
                        '--allowed-src-root "$4" --allowed-dst-root "$5" '
                        '--expected-repo "$6" --expected-revision "$7" --workers 8',
                        args=(
                            remote_sync,
                            drive_model_dir,
                            nvme_model_dir,
                            self.settings.drive_models_dir,
                            self.settings.remote_models_dir,
                            model.repo_id,
                            model.revision or "",
                        ),
                        timeout=1800,
                    )
                    st_res = extract_cws_json((st_proc.stdout or "") + "\n" + (st_proc.stderr or ""))
                    if not st_res.get("ok"):
                        raise ColabCLIError(f"拷贝基础模型至 NVMe 失败：{st_res.get('error')}")
                    resolved_model_path = nvme_model_dir
                else:
                    dl_guard = evaluate_download_gpu(target_gpu, model.disk_gb, allow_gpu_download=params.force_gpu)
                    if dl_guard.level == "block":
                        raise ColabCLIError(
                            f"Google Drive 中尚未缓存匹配版本的基础模型 '{base_key}'（原因：{cache_chk.get('reason')}），"
                            f"为防止高价训练卡 {target_gpu} 白烧下载额度，请先用低耗 CPU（约 0.08 CCU/h）运行 `cws model download {base_key}`，"
                            "或传 `--force-gpu` 强制拉取。"
                        )

            pkgs = TRAIN_PACKAGES[params.task_type]
            self._emit(log, f"[3/5] 安装训练依赖（{', '.join(pkgs)}）...")
            self.client.install_packages(target_session, pkgs)

            self._emit(log, "[4/5] 上传 remote/trainer.py 与任务配置...")
            remote_trainer = self.workstation._upload_helper(target_session, "trainer.py")

            config_payload = {
                "job_id": clean_job_id,
                "task_type": params.task_type,
                "base_model_key": model.key,
                "base_model_repo": model.repo_id,
                "revision": model.revision,
                "trust_remote_code": model.trust_remote_code,
                "model_path": resolved_model_path,
                "dataset_path": nvme_ds,
                "output_dir": f"{job_dir}/output",
                "drive_checkpoint_dir": drive_ckpt_dir,
                "status_file": f"{job_dir}/status.json",
                "epochs": params.epochs,
                "learning_rate": (
                    params.learning_rate
                    if params.learning_rate is not None
                    else (2e-4 if params.task_type == "llm_lora" else 1e-4)
                ),
                "batch_size": params.batch_size,
                "grad_accum": params.grad_accum,
                "lora_r": params.lora_r,
                "lora_alpha": params.lora_alpha,
                "max_seq_len": params.max_seq_len,
                "max_train_steps": params.max_train_steps,
                "use_4bit": params.use_4bit,
                "save_steps": params.save_steps,
                "resolution": params.resolution,
                "trigger_word": params.trigger_word,
            }

            with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as cfg_fh:
                json.dump(config_payload, cfg_fh, ensure_ascii=False, indent=2)
                local_cfg = Path(cfg_fh.name)

            try:
                self.client.ssh_run(target_session, 'mkdir -p "$1"', args=(job_dir,), timeout=30)
                self.client.upload(target_session, local_cfg, remote_cfg)
            finally:
                local_cfg.unlink(missing_ok=True)

            # Abort BEFORE uploading token or launching remote trainer if `stop_training` cancelled this job during setup!
            self._assert_not_cancelled(clean_job_id)

            # Upload HF token ONLY right before launching trainer, cleaned up in `finally`!
            remote_token_file = self.workstation.upload_hf_token_file(target_session)

            self._emit(log, f"[5/5] 后台 nohup 启动训练任务 {clean_job_id} 并开启 10 分钟内核心跳保活...")
            trainer_launch_attempted = True
            launch = self.client.ssh_run(
                target_session,
                LAUNCH_TRAIN_BASH,
                args=(job_dir, remote_trainer, remote_cfg, remote_token_file),
                timeout=60,
            )
            pid_match = re.search(r"TRAIN_PID=(\d+)", launch.stdout or "")
            remote_pid = int(pid_match.group(1)) if pid_match else None

            keepalive_info = None
            try:
                keepalive_info = self.keepalive.start(target_session, owner_id=clean_job_id)
                keepalive_started = True
            except ColabCLIError:
                keepalive_info = {"running": False, "note": "keepalive skipped"}

            record = {
                "job_id": clean_job_id,
                "task_type": params.task_type,
                "base_model_key": model.key,
                "base_model_repo": model.repo_id,
                "dataset": params.dataset_name,
                "session": target_session,
                "endpoint": endpoint,
                "lease_id": lease_id,
                "gpu": target_gpu,
                "remote_pid": remote_pid,
                "job_dir": job_dir,
                "config_file": remote_cfg,
                "status_file": f"{job_dir}/status.json",
                "log_file": f"{job_dir}/train.log",
                "drive_checkpoint_dir": drive_ckpt_dir,
                "keepalive": keepalive_info,
                "status": "running",
                "created_at": datetime.now(UTC).isoformat(),
                "config": config_payload,
            }
            self._mark_job_running(clean_job_id, record)
            if endpoint:
                self.workstation.leases.clear_reclaim_request(endpoint)
        except BaseException:
            # Every rollback action is isolated so a local disk error (e.g. `_release_reservation`) NEVER skips stopping
            # the remote trainer or reclaiming a newly allocated GPU!
            trainer_stopped = not trainer_launch_attempted
            if trainer_launch_attempted:
                try:
                    stop_proc = self.client.ssh_run(
                        target_session,
                        STOP_TRAIN_BASH,
                        args=(f"{job_dir}/train.pid", remote_cfg),
                        timeout=30,
                    )
                    out_text = (stop_proc.stdout or "") + "\n" + (stop_proc.stderr or "")
                    trainer_stopped = any(tok in out_text for tok in VERIFIED_STOP_RESULTS)
                    if not trainer_stopped:
                        self._emit(
                            log,
                            f"⚠️ 回滚停训回执未包含已确认停止标记（{out_text.strip()[:200]}），将保留 Drive 预占目录以防冲突。",
                        )
                except Exception as exc:  # noqa: BLE001
                    trainer_stopped = False
                    self._emit(log, f"⚠️ 回滚时停止远端训练进程失败（将保留 Drive 预占目录以防冲突）：{exc}")

            if keepalive_started:
                try:
                    self.keepalive.stop(target_session, owner_id=clean_job_id)
                except Exception as exc:  # noqa: BLE001
                    self._emit(log, f"⚠️ 回滚时清理保活进程失败：{exc}")

            if drive_ckpt_reserved and trainer_stopped:
                try:
                    self.client.ssh_run(
                        target_session, 'rmdir "$1" 2>/dev/null || true', args=(drive_ckpt_dir,), timeout=15, check=False
                    )
                except Exception as exc:  # noqa: BLE001
                    self._emit(log, f"⚠️ 清理空 Drive 预占目录失败：{exc}")

            try:
                self._release_reservation(clean_job_id)
            except Exception as exc:  # noqa: BLE001
                self._emit(log, f"⚠️ 释放本地任务预占记录失败（仍将继续回收 GPU）：{exc}")

            if created_new_gpu:
                self.workstation._safe_rollback_new_session(
                    target_session, endpoint=endpoint, lease_id=lease_id, log=log
                )
            elif endpoint:
                self.workstation._release_reused_lease(
                    target_session, endpoint=endpoint, lease_id=lease_id, log=log
                )
            raise
        finally:
            if remote_token_file:
                self.workstation.cleanup_remote_token_file(target_session, remote_token_file)

        # Keep `lease_id` active on `endpoint` for the lifetime of this running training job so no concurrent
        # rollback on the same GPU can kill it! Released when poll_status observes terminal state, stop_training, or stop_machine.
        return record

    def poll_status(self, job_id: str) -> dict[str, Any]:
        record = self.get_job_record(job_id)
        session = record["session"]
        endpoint = str(record.get("endpoint", ""))
        lease_id = str(record.get("lease_id") or f"train_{job_id}")
        info = self.client.inspect_session(session)
        if not info.exists:
            record["session_active"] = False
            if endpoint:
                self.workstation.leases.release_for_rollback(endpoint, lease_id)
            return record

        status_file = record.get("status_file")
        job_dir = record.get("job_dir")
        if record.get("status") == "starting" or not status_file or not job_dir:
            record["session_active"] = True
            return record

        code = (
            "import json, os, pathlib\n"
            f"sf = pathlib.Path({status_file!r})\n"
            f"pf = pathlib.Path({(job_dir + '/train.pid')!r})\n"
            "alive = False\n"
            "if pf.exists():\n"
            "    try:\n"
            "        os.kill(int(pf.read_text().strip()), 0)\n"
            "        alive = True\n"
            "    except Exception:\n"
            "        alive = False\n"
            "data = json.loads(sf.read_text(encoding='utf-8')) if sf.exists() else {'status': 'unknown'}\n"
            "data['process_alive'] = alive\n"
            "print('CWS_JSON_START')\n"
            "print(json.dumps(data, ensure_ascii=False))\n"
            "print('CWS_JSON_END')\n"
        )
        proc = self.client.exec_python(session, code, timeout=30)
        live = extract_cws_json((proc.stdout or "") + "\n" + (proc.stderr or ""))

        record["session_active"] = True
        record["live"] = live
        prev_status = record.get("status")
        live_status = live.get("status")
        if prev_status == "cancelled":
            # Never let a stale remote `running` status.json (or stopped process) overwrite an already-confirmed `cancelled`!
            record["status"] = "cancelled"
        else:
            if isinstance(live_status, str):
                record["status"] = live_status
            if live_status == "running" and live.get("process_alive") is False:
                record["status"] = "exited_unexpectedly"

        if record["status"] in TERMINAL_TRAIN_STATUSES or record["status"] == "exited_unexpectedly":
            self.keepalive.stop(session, owner_id=job_id)
            if endpoint:
                self.workstation.leases.release_for_rollback(endpoint, lease_id, request_reclaim=False)

        self._update_job(job_id, record)
        return record

    def tail_logs(self, job_id: str, lines: int = 80) -> str:
        record = self.get_job_record(job_id)
        log_file = record.get("log_file")
        if not log_file:
            return "[training job still initializing]"
        return self.client.tail_remote_log(record["session"], remote_log=log_file, lines=lines)

    def stop_training(self, job_id: str) -> dict[str, Any]:
        record = self.get_job_record(job_id)
        session = record["session"]
        endpoint = str(record.get("endpoint", ""))
        lease_id = str(record.get("lease_id") or f"train_{job_id}")
        if record.get("status") in TERMINAL_TRAIN_STATUSES:
            self.keepalive.stop(session, owner_id=job_id)
            if endpoint:
                self.workstation.leases.release_for_rollback(endpoint, lease_id)
            return {"job_id": job_id, "session": session, "status": record["status"], "already_terminal": True}

        # If still in `starting` phase, mark cancelled under lock first so any in-flight `start_training` aborts before launch!
        if record.get("status") == "starting":
            with file_lock(self._jobs_lock):
                jobs = self._load_jobs_unlocked()
                cur = jobs.get(job_id, record)
                if cur.get("status") in TERMINAL_TRAIN_STATUSES:
                    return {"job_id": job_id, "session": session, "status": cur["status"], "already_terminal": True}
                cur["status"] = "cancelled"
                jobs[job_id] = cur
                self._save_jobs_unlocked(jobs)
                record = dict(cur)
            # Also best-effort stop any remote trainer that may have just launched during the window
            if record.get("job_dir"):
                try:
                    info = self.client.inspect_session(session)
                    if info.exists:
                        pid_file = f"{record['job_dir']}/train.pid"
                        cfg_file = record.get("config_file") or f"{record['job_dir']}/config.json"
                        self.client.ssh_run(session, STOP_TRAIN_BASH, args=(pid_file, cfg_file), timeout=30)
                except ColabCLIError:
                    pass
            self.keepalive.stop(session, owner_id=job_id)
            if endpoint:
                self.workstation.leases.release_for_rollback(endpoint, lease_id, request_reclaim=False)
            return {"job_id": job_id, "session": session, "status": "cancelled", "already_terminal": False}

        # Check live remote status BEFORE sending SIGTERM so a job that already completed/failed is NEVER overwritten to `cancelled`!
        try:
            refreshed = self.poll_status(job_id)
            record = refreshed
            if record.get("status") in TERMINAL_TRAIN_STATUSES:
                self.keepalive.stop(session, owner_id=job_id)
                if endpoint:
                    self.workstation.leases.release_for_rollback(endpoint, lease_id, request_reclaim=False)
                return {
                    "job_id": job_id,
                    "session": session,
                    "status": record["status"],
                    "already_terminal": True,
                }
        except ColabCLIError:
            pass

        pid_file = f"{record['job_dir']}/train.pid"
        cfg_file = record.get("config_file") or f"{record['job_dir']}/config.json"
        self.client.ssh_run(
            session,
            STOP_TRAIN_BASH,
            args=(pid_file, cfg_file),
            timeout=30,
        )

        # Re-check status.json once more in case the job wrote a terminal status right as SIGTERM arrived.
        try:
            post_poll = self.poll_status(job_id)
            if post_poll.get("status") in TERMINAL_TRAIN_STATUSES:
                self.keepalive.stop(session, owner_id=job_id)
                if endpoint:
                    self.workstation.leases.release_for_rollback(endpoint, lease_id, request_reclaim=False)
                return {
                    "job_id": job_id,
                    "session": session,
                    "status": post_poll["status"],
                    "already_terminal": True,
                }
        except ColabCLIError:
            pass

        self.keepalive.stop(session, owner_id=job_id)
        if endpoint:
            self.workstation.leases.release_for_rollback(endpoint, lease_id, request_reclaim=False)
        record["status"] = "cancelled"
        self._update_job(job_id, record)
        return {"job_id": job_id, "session": session, "status": "cancelled", "already_terminal": False}

    def register_lora(
        self,
        *,
        job_id: str,
        new_model_key: str,
        display_name: str | None = None,
        notes: str | None = None,
        overwrite: bool = False,
    ) -> ModelSpec:
        """Register a verified completed LoRA checkpoint into `models.yaml` (refusing unverified/silent overwrite)."""
        record = self.get_job_record(job_id)
        if record.get("status") != "completed":
            raise ColabCLIError(
                f"训练任务 '{job_id}' 当前状态为 '{record.get('status')}'，尚未确认完成。"
                "请先执行 `cws train status <job_id>` 确认 status=completed 且权重已回存 Drive。"
            )
        live = record.get("live")
        if not isinstance(live, dict) or live.get("status") != "completed":
            raise ColabCLIError(
                f"训练任务 '{job_id}' 缺少远端实测的 completed 状态回报（live），请先执行 `cws train status {job_id}` 核验。"
            )
        synced_files = live.get("synced_files")
        adapter_drive_path = live.get("adapter_drive_path")
        if (
            not isinstance(adapter_drive_path, str)
            or not adapter_drive_path.strip()
            or not isinstance(synced_files, int)
            or isinstance(synced_files, bool)
            or synced_files <= 0
        ):
            raise ColabCLIError(
                f"训练任务 '{job_id}' 缺少已验证的 Drive adapter 同步记录（synced_files={synced_files!r}），拒绝注册。"
            )

        base = self.registry.get(record["base_model_key"])
        clean_key = validate_safe_identifier(new_model_key, "新模型 key")
        if clean_key == base.key and not overwrite:
            raise ValueError(f"新模型 key '{clean_key}' 不能直接覆盖底座模型，请使用不同的名称或显式 --overwrite")

        new_spec = ModelSpec(
            key=clean_key,
            name=display_name or f"{base.name} (LoRA: {job_id})",
            capability=base.capability,
            repo_id=base.repo_id,
            revision=base.revision,
            runtime=base.runtime,
            recommended_gpu=base.recommended_gpu,
            min_vram_gb=base.min_vram_gb,
            disk_gb=base.disk_gb,
            supports_vision=base.supports_vision,
            supports_lora_training=False,
            trust_remote_code=base.trust_remote_code,
            cpu_offload_gpus=list(base.cpu_offload_gpus),
            lora_path=validate_safe_identifier(job_id, "checkpoint ID"),
            base_model_key=base.base_model_key or base.key,
            default_params=dict(base.default_params),
            pip_packages=list(base.pip_packages),
            notes=notes or f"基于 {base.key} 微调得到的 LoRA（训练任务 {job_id}，数据集 {record['dataset']}）。",
        )
        return self.registry.upsert(new_spec, overwrite=overwrite)
