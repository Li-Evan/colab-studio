from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from colab_studio.colab_cli import ColabCLIError, SessionInfo, UsageInfo
from colab_studio.config import REPO_ROOT, load_settings
from colab_studio.jobs import LocalTaskManager
from colab_studio.meter import BillingMeter
from colab_studio.prepare import WorkstationManager
from colab_studio.registry import ModelRegistry
from colab_studio.training import TrainingManager
from remote.trainer import (
    compute_image_lora_steps,
    load_jsonl_texts,
    make_tokenized_llm_items,
    sync_dir_to_drive,
    write_status,
)


class FakeColabClient:
    """In-memory mock of ColabClient for orchestration & rollback tests."""

    def __init__(
        self,
        *,
        drive_cache_hit: bool = True,
        fail_on_launch: bool = False,
        drive_ckpt_exists: bool = False,
        direct_ready_status: str = "ready",
        direct_ready_error: str = "CUDA OOM",
    ) -> None:
        self.sessions_map: dict[str, SessionInfo] = {}
        self.calls: list[tuple[str, Any]] = []
        self.drive_cache_hit = drive_cache_hit
        self.fail_on_launch = fail_on_launch
        self.drive_ckpt_exists = drive_ckpt_exists
        self.direct_ready_status = direct_ready_status
        self.direct_ready_error = direct_ready_error
        self.live_train_status: dict[str, Any] = {
            "status": "completed",
            "stage": "completed",
            "step": 100,
            "total_steps": 100,
            "loss": 0.42,
            "synced_files": 3,
            "adapter_drive_path": "/content/workstation/mydrive/colab-studio/checkpoints/job-01",
            "process_alive": False,
        }

    def require_colab_bin(self) -> str:
        return "/usr/bin/true"

    def usage(self) -> UsageInfo:
        return UsageInfo(
            balance_ccu=1850.0,
            rate_ccu_per_hour=0.0,
            active_assignments=len(self.sessions_map),
            raw_output="Balance: 1850.00 | Usage rate: 0.00/hr",
            parse_status="ok",
        )

    def sessions(self) -> list[SessionInfo]:
        return list(self.sessions_map.values())

    def inspect_session(self, session: str) -> SessionInfo:
        return self.sessions_map.get(session, SessionInfo(name=session, exists=False))

    def ensure_session(self, session: str, gpu: str = "CPU", *, on_locked: Any = None) -> tuple[SessionInfo, bool]:
        self.calls.append(("ensure_session", (session, gpu)))
        if session in self.sessions_map:
            info = self.sessions_map[session]
            if on_locked is not None:
                on_locked(info, False)
            return info, False
        info = SessionInfo(name=session, exists=True, endpoint=f"m-s-{session}", hardware=gpu, status="IDLE")
        self.sessions_map[session] = info
        if on_locked is not None:
            on_locked(info, True)
        return info, True

    def stop_session(
        self,
        session: str,
        *,
        only_if_endpoint: str = "",
        pre_stop_check: Any = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        self.calls.append(("stop_session", (session, only_if_endpoint)))
        cur = self.sessions_map.get(session)
        if cur and only_if_endpoint and cur.endpoint != only_if_endpoint:
            return {
                "session": session,
                "already_stopped": False,
                "skipped_endpoint_mismatch": True,
                "skipped_active_leases": False,
                "endpoint": only_if_endpoint,
                "current_endpoint": cur.endpoint,
                "endpoint_verified_gone": False,
                "hardware": cur.hardware,
                "remaining_sessions": [s.to_dict() for s in self.sessions_map.values()],
                "usage": None,
                "usage_query_status": "skipped",
            }
        if cur and pre_stop_check is not None and not pre_stop_check(cur):
            return {
                "session": session,
                "already_stopped": False,
                "skipped_endpoint_mismatch": False,
                "skipped_active_leases": True,
                "endpoint": cur.endpoint,
                "endpoint_verified_gone": False,
                "hardware": cur.hardware,
                "remaining_sessions": [s.to_dict() for s in self.sessions_map.values()],
                "usage": None,
                "usage_query_status": "skipped",
            }
        removed = self.sessions_map.pop(session, None)
        return {
            "session": session,
            "already_stopped": removed is None,
            "skipped_endpoint_mismatch": False,
            "skipped_active_leases": False,
            "endpoint": removed.endpoint if removed else only_if_endpoint,
            "endpoint_verified_gone": True,
            "hardware": removed.hardware if removed else "",
            "remaining_sessions": [s.to_dict() for s in self.sessions_map.values()],
            "usage": self.usage().to_dict(),
            "usage_query_status": "ok",
        }

    def mount_drive(self, session: str, *, readonly: bool = False, force: bool = False) -> dict[str, Any]:
        self.calls.append(("mount_drive", (session, readonly)))
        return {"session": session, "mounted": True, "readonly": readonly, "mount_path": "/content/workstation/mydrive"}

    def install_packages(self, session: str, packages: list[str], **_kwargs: Any) -> str:
        self.calls.append(("install_packages", (session, list(packages))))
        return "ok"

    def upload(self, session: str, local_path: Path, remote_path: str, **_kwargs: Any) -> str:
        self.calls.append(("upload", (session, local_path.name, remote_path)))
        return "ok"

    def exec_python(self, session: str, code: str, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(("exec_python", session))
        if "status.json" in code:
            out = f"CWS_JSON_START\n{json.dumps(self.live_train_status)}\nCWS_JSON_END\n"
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=out, stderr="")
        if "'scan'" in code and "drive_sync.py" in code:
            payload = {"ok": True, "models": [], "datasets": [], "checkpoints": []}
            out = f"CWS_JSON_START\n{json.dumps(payload)}\nCWS_JSON_END\n"
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=out, stderr="")
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="ok", stderr="")

    def ssh_run(
        self, session: str, bash_script: str, *, args: tuple[str, ...] = (), **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append(("ssh_run", (session, args)))
        if "DRIVE_RESERVED" in bash_script:
            out = "DRIVE_EXISTS\n" if self.drive_ckpt_exists else "DRIVE_RESERVED\n"
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=out, stderr="")
        if "check-cache" in bash_script:
            payload = {"ok": True, "hit": self.drive_cache_hit, "reason": "ok" if self.drive_cache_hit else "missing"}
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout=f"CWS_JSON_START\n{json.dumps(payload)}\nCWS_JSON_END\n", stderr=""
            )
        if "download --repo-id" in bash_script:
            payload = {"ok": True, "dest": args[3], "manifest": {"model_key": args[2], "size_gb": 14.0}}
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout=f"CWS_JSON_START\n{json.dumps(payload)}\nCWS_JSON_END\n", stderr=""
            )
        if "stage --src" in bash_script:
            payload = {"ok": True, "src": args[1], "dst": args[2], "size_gb": 14.0, "elapsed_sec": 12.0, "speed_mb_s": 1100.0}
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout=f"CWS_JSON_START\n{json.dumps(payload)}\nCWS_JSON_END\n", stderr=""
            )
        if "TRAIN_PID=" in bash_script:
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="TRAIN_PID=43210\n", stderr="")
        if "STOP_RESULT=" in bash_script:
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="STOP_RESULT=stopped\n", stderr="")
        if "远端 uvicorn 进程在模型加载期间异常退出" in bash_script:
            if self.direct_ready_status == "error":
                raise ColabCLIError(f"远端模型加载失败：{self.direct_ready_error}")
            payload = {"status": self.direct_ready_status, "instance_id": args[0]}
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout=f"CWS_JSON_START\n{json.dumps(payload)}\nCWS_JSON_END\n", stderr=""
            )
        if "uvicorn runner:app" in bash_script and self.fail_on_launch:
            raise ColabCLIError("远端 uvicorn 进程异常退出")
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="[remote] runner 已监听\n", stderr="")

    def tail_remote_log(self, session: str, remote_log: str = "/content/server.log", lines: int = 80) -> str:
        return f"tail({session}:{remote_log}:{lines})"


class FakeTunnelManager:
    def __init__(self) -> None:
        self.running = False
        self.session: str | None = None
        self.local_port = 8000

    def status(self) -> dict[str, Any]:
        return {"running": self.running, "session": self.session, "local_port": self.local_port, "listening": self.running}

    def start(self, session: str, *, local_port: int | None = None, **_kwargs: Any) -> dict[str, Any]:
        self.running = True
        self.session = session
        self.local_port = local_port or 8000
        return {"running": True, "listening": True, "session": session, "local_port": self.local_port}

    def stop(self) -> dict[str, Any]:
        was = self.running
        self.running = False
        self.session = None
        return {"stopped": True, "was_running": was, "port_released": True}


class FakeKeepaliveManager:
    def __init__(self) -> None:
        self.owners: dict[str, set[str]] = {}

    def start(self, session: str, *, owner_id: str | None = None, **_kwargs: Any) -> dict[str, Any]:
        self.owners.setdefault(session, set())
        if owner_id:
            self.owners[session].add(owner_id)
        return {"running": True, "session": session}

    def stop(self, session: str, *, owner_id: str | None = None) -> dict[str, Any]:
        if owner_id is not None and session in self.owners:
            self.owners[session].discard(owner_id)
            if self.owners[session]:
                return {"stopped": False, "was_running": True, "session": session}
        was = session in self.owners
        self.owners.pop(session, None)
        return {"stopped": True, "was_running": was, "session": session}


def test_download_enforces_cpu_blocks_gpu_and_cleans_hf_token_file(tmp_path: Path) -> None:
    cfg = load_settings(models_file=REPO_ROOT / "models.yaml", state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    cfg.hf_token = "hf_supersecret_token_999999"
    reg = ModelRegistry(cfg.models_file)
    fake_cli = FakeColabClient()
    meter = BillingMeter(cfg.state_dir)
    tun = FakeTunnelManager()
    ka = FakeKeepaliveManager()
    mgr = WorkstationManager(cfg, reg, fake_cli, meter, tun, keepalive=ka, health_verifier=lambda _p, _i: {"status": "ready"})  # type: ignore[arg-type]

    fake_cli.sessions_map["my-g4"] = SessionInfo(name="my-g4", exists=True, endpoint="m-s-g4", hardware="G4")
    with pytest.raises(ColabCLIError, match="防烧钱"):
        mgr.download_model("qwen2.5-32b", session="my-g4")

    res = mgr.download_model("pony-v7")
    assert res["stopped_prep_session"] is True
    for kind, detail in fake_cli.calls:
        if kind == "ssh_run":
            assert "hf_supersecret_token_999999" not in str(detail)

    tasks = LocalTaskManager(secret_supplier=lambda: (cfg.hf_token or "",))
    t = tasks.submit("test", "secret test", lambda _log: (_ for _ in ()).throw(RuntimeError(f"boom {cfg.hf_token}")))
    for _ in range(30):
        st = tasks.get(t["id"])
        if st["status"] != "running":
            break
        time.sleep(0.02)
    assert "hf_supersecret_token_999999" not in (st["error"] or "")
    assert "***REDACTED***" in (st["error"] or "")


def test_start_machine_rolls_back_if_meter_write_fails_and_lease_protects_concurrent_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_settings(models_file=REPO_ROOT / "models.yaml", state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    reg = ModelRegistry(cfg.models_file)
    fake_cli = FakeColabClient()
    meter = BillingMeter(cfg.state_dir)
    tun = FakeTunnelManager()
    ka = FakeKeepaliveManager()
    mgr = WorkstationManager(cfg, reg, fake_cli, meter, tun, keepalive=ka)  # type: ignore[arg-type]

    # 1) If meter.record_start throws after GPU allocation, newly created GPU MUST be stopped!
    monkeypatch.setattr(meter, "record_start", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        mgr.start_machine(session="fail-meter", gpu="L4")
    assert fake_cli.sessions_map == {}

    # 2) If a concurrent lease B holds the same endpoint, A's rollback MUST NOT kill B's session!
    meter2 = BillingMeter(cfg.state_dir)
    mgr2 = WorkstationManager(cfg, reg, fake_cli, meter2, tun, keepalive=ka)  # type: ignore[arg-type]
    fake_cli.sessions_map["shared-gpu"] = SessionInfo(name="shared-gpu", exists=True, endpoint="m-s-shared", hardware="L4")
    mgr2.leases.acquire("shared-gpu", "m-s-shared", "lease-A")
    mgr2.leases.acquire("shared-gpu", "m-s-shared", "lease-B")
    mgr2._safe_rollback_new_session("shared-gpu", endpoint="m-s-shared", lease_id="lease-A")
    assert "shared-gpu" in fake_cli.sessions_map

    # 3) BillingMeter.settle_stop with old endpoint does NOT pop newer endpoint's meter record!
    meter2.record_start("shared-gpu", "L4", endpoint="m-s-newer")
    meter2.settle_stop("shared-gpu", target_endpoint="m-s-older")
    assert meter2.get_entry("shared-gpu")["endpoint"] == "m-s-newer"


def test_deploy_waits_for_ready_fails_on_runner_error_and_rolls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_settings(models_file=REPO_ROOT / "models.yaml", state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    reg = ModelRegistry(cfg.models_file)
    meter = BillingMeter(cfg.state_dir)
    tun = FakeTunnelManager()
    ka = FakeKeepaliveManager()

    # 1) Real _verify_forwarded_runner: if remote /health returns matching instance_id with status=error -> MUST fail & rollback!
    cli_err_load = FakeColabClient(drive_cache_hit=True)
    mgr_err = WorkstationManager(cfg, reg, cli_err_load, meter, tun, keepalive=ka)  # type: ignore[arg-type]

    captured_instance: list[str] = []
    orig_ssh = cli_err_load.ssh_run

    def spy_ssh(session: str, bash_script: str, *, args: tuple[str, ...] = (), **kwargs: Any):
        if "uvicorn runner:app" in bash_script:
            captured_instance.append(args[13])
        return orig_ssh(session, bash_script, args=args, **kwargs)

    monkeypatch.setattr(cli_err_load, "ssh_run", spy_ssh)
    monkeypatch.setattr(
        httpx,
        "get",
        lambda _url, timeout=3.0: httpx.Response(
            200, json={"instance_id": captured_instance[-1], "status": "error", "error": "CUDA OOM"}
        ),
    )

    with pytest.raises(ColabCLIError, match="CUDA OOM"):
        mgr_err.deploy_model("pony-v7", gpu="L4", ready_timeout_sec=5.0)
    assert cli_err_load.sessions_map == {}

    # 2) Closing Drive cache on G4 blocks BEFORE creating GPU
    cli_direct = FakeColabClient(drive_cache_hit=False)
    mgr_direct = WorkstationManager(cfg, reg, cli_direct, meter, tun, keepalive=ka)  # type: ignore[arg-type]
    with pytest.raises(ColabCLIError, match="防烧钱"):
        mgr_direct.deploy_model("qwen2.5-32b", gpu="G4", use_drive_cache=False)
    assert cli_direct.sessions_map == {}

    # 3) --no-tunnel with wait_ready=True MUST still wait for ready and roll back GPU on load error!
    cli_no_tun_err = FakeColabClient(drive_cache_hit=True, direct_ready_status="error", direct_ready_error="weights missing")
    mgr_no_tun_err = WorkstationManager(cfg, reg, cli_no_tun_err, meter, tun, keepalive=ka)  # type: ignore[arg-type]
    with pytest.raises(ColabCLIError, match="weights missing"):
        mgr_no_tun_err.deploy_model("pony-v7", gpu="L4", start_tunnel=False, wait_ready=True)
    assert cli_no_tun_err.sessions_map == {}

    cli_no_tun_ok = FakeColabClient(drive_cache_hit=True, direct_ready_status="ready")
    mgr_no_tun_ok = WorkstationManager(cfg, reg, cli_no_tun_ok, meter, tun, keepalive=ka)  # type: ignore[arg-type]
    dep_ok = mgr_no_tun_ok.deploy_model("pony-v7", gpu="L4", start_tunnel=False, wait_ready=True)
    assert dep_ok["deployment"]["runner_status"] == "ready"

    # 4) upload_hf_token_file cleans up uploaded remote token if `chmod 600` fails OR if `upload` times out!
    cfg_tok = load_settings(models_file=REPO_ROOT / "models.yaml", state_dir=tmp_path / "state_tok", output_dir=tmp_path / "out_tok")
    cfg_tok.hf_token = "hf_cleanup_secret_token"
    cli_tok = FakeColabClient()
    rm_paths: list[str] = []

    def tok_ssh(session: str, bash_script: str, *, args: tuple[str, ...] = (), **kwargs: Any):
        if "chmod 600" in bash_script:
            raise ColabCLIError("chmod denied")
        if "rm -f" in bash_script and args:
            rm_paths.append(args[0])
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli_tok, "ssh_run", tok_ssh)
    mgr_tok = WorkstationManager(cfg_tok, reg, cli_tok, BillingMeter(cfg_tok.state_dir), tun, keepalive=ka)  # type: ignore[arg-type]
    with pytest.raises(ColabCLIError, match="chmod denied"):
        mgr_tok.upload_hf_token_file("s1")
    assert len(rm_paths) == 1
    assert rm_paths[0].startswith("/tmp/.cws_hf_")

    # Upload timeout after partial/completed remote write MUST ALSO attempt remote `rm -f` cleanup!
    monkeypatch.setattr(cli_tok, "upload", lambda *_a, **_kw: (_ for _ in ()).throw(ColabCLIError("upload timeout")))
    with pytest.raises(ColabCLIError, match="upload timeout"):
        mgr_tok.upload_hf_token_file("s1")
    assert len(rm_paths) == 2
    assert rm_paths[1].startswith("/tmp/.cws_hf_")

    # 5) Interleaved A -> B -> A deployments MUST NOT leave duplicate deploy leases on A!
    cfg_aba = load_settings(models_file=REPO_ROOT / "models.yaml", state_dir=tmp_path / "state_aba", output_dir=tmp_path / "out_aba")
    cli_aba = FakeColabClient(drive_cache_hit=True, direct_ready_status="ready")
    mgr_aba = WorkstationManager(cfg_aba, reg, cli_aba, BillingMeter(cfg_aba.state_dir), tun, keepalive=ka)  # type: ignore[arg-type]
    mgr_aba.deploy_model("pony-v7", session="sess-A", gpu="L4", start_tunnel=False, wait_ready=True)
    mgr_aba.deploy_model("pony-v7", session="sess-B", gpu="L4", start_tunnel=False, wait_ready=True)
    mgr_aba.deploy_model("pony-v7", session="sess-A", gpu="L4", start_tunnel=False, wait_ready=True)
    assert len(mgr_aba.leases.list_leases("m-s-sess-A")) == 1
    assert len(mgr_aba.leases.list_leases("m-s-sess-B")) == 1

    # 6) Deferred creator reclaim: A creates GPU, B reuses GPU, A fails (sets reclaim_requested),
    # then B ALSO fails -> B atomically stops the orphaned GPU!
    cfg_def = load_settings(models_file=REPO_ROOT / "models.yaml", state_dir=tmp_path / "state_def", output_dir=tmp_path / "out_def")
    cli_def = FakeColabClient()
    mgr_def = WorkstationManager(cfg_def, reg, cli_def, BillingMeter(cfg_def.state_dir), tun, keepalive=ka)  # type: ignore[arg-type]
    m_a = mgr_def.start_machine(session="both-fail", gpu="L4", lease_id="creator-A")
    ep_both = m_a["session"]["endpoint"]
    # Simulate B acquiring lease on the same GPU, then A rolling back first, then B's mount_drive failing!
    def b_mount_fail(session: str, **_kw: Any):
        # While B is inside start_machine, A rolls back!
        mgr_def._safe_rollback_new_session("both-fail", endpoint=ep_both, lease_id="creator-A")
        assert "both-fail" in cli_def.sessions_map  # preserved while B still holds lease!
        raise ColabCLIError("B mount failed")

    monkeypatch.setattr(cli_def, "mount_drive", b_mount_fail)
    with pytest.raises(ColabCLIError, match="B mount failed"):
        mgr_def.start_machine(session="both-fail", gpu="L4", lease_id="reuser-B")
    assert cli_def.sessions_map == {}
    assert mgr_def.leases.list_leases(ep_both) == []


def test_training_drive_reservation_starting_poll_strict_register_and_terminal_stop(tmp_path: Path) -> None:
    models_copy = tmp_path / "models.yaml"
    models_copy.write_text((REPO_ROOT / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    cfg = load_settings(models_file=models_copy, state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    reg = ModelRegistry(models_copy)
    meter = BillingMeter(cfg.state_dir)
    tun = FakeTunnelManager()
    ka = FakeKeepaliveManager()

    # 1) Existing Drive checkpoint dir blocks start_training & rolls back new GPU!
    cli_dup_drive = FakeColabClient(drive_cache_hit=True, drive_ckpt_exists=True)
    ws_dup = WorkstationManager(cfg, reg, cli_dup_drive, meter, tun, keepalive=ka)  # type: ignore[arg-type]
    tm_dup = TrainingManager(cfg, reg, cli_dup_drive, ws_dup, keepalive=ka)  # type: ignore[arg-type]
    with pytest.raises(ColabCLIError, match="已存在同名训练产物目录"):
        tm_dup.start_training(
            base_model_key="qwen2.5-7b", dataset_name="demo-sft", task_type="llm_lora", gpu="L4", job_id="dup-drive"
        )
    assert cli_dup_drive.sessions_map == {}

    # 2) Normal training flow + poll_status on `starting` + strict register_lora + terminal stop protection
    fake_cli = FakeColabClient(drive_cache_hit=True)
    ws = WorkstationManager(cfg, reg, fake_cli, meter, tun, keepalive=ka)  # type: ignore[arg-type]
    tm = TrainingManager(cfg, reg, fake_cli, ws, keepalive=ka)  # type: ignore[arg-type]

    # Reserve a `starting` record and verify poll_status does NOT KeyError
    tm._reserve_job_id("init-job", {"job_id": "init-job", "session": "s1", "status": "starting"})
    fake_cli.sessions_map["s1"] = SessionInfo(name="s1", exists=True, endpoint="m-s-1", hardware="L4")
    polled_starting = tm.poll_status("init-job")
    assert polled_starting["status"] == "starting"
    assert polled_starting["session_active"] is True

    # Start real tracked job
    job = tm.start_training(
        base_model_key="qwen2.5-7b", dataset_name="demo-sft", task_type="llm_lora", gpu="L4", job_id="job-01"
    )
    assert "job-01" in ka.owners[job["session"]]

    # Forged local status="completed" WITHOUT verified live.synced_files MUST be rejected by register_lora!
    tm._update_job("job-01", {**job, "status": "completed"})
    with pytest.raises(ColabCLIError, match="缺少远端实测"):
        tm.register_lora(job_id="job-01", new_model_key="qwen2.5-7b-forged")

    # Poll returns real completed + synced_files=3 -> register succeeds!
    polled = tm.poll_status("job-01")
    assert polled["status"] == "completed"
    spec = tm.register_lora(job_id="job-01", new_model_key="qwen2.5-7b-demo")
    assert spec.lora_path == "job-01"

    # Stopping an already-completed job MUST NOT overwrite status to `cancelled`!
    stop_done = tm.stop_training("job-01")
    assert stop_done["already_terminal"] is True
    assert stop_done["status"] == "completed"
    assert tm.get_job_record("job-01")["status"] == "completed"


def test_training_persistent_disk_error_rollback_reused_gpu_stop_concurrent_lease_and_remote_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_copy = tmp_path / "models.yaml"
    models_copy.write_text((REPO_ROOT / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    cfg = load_settings(models_file=models_copy, state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    reg = ModelRegistry(models_copy)
    tun = FakeTunnelManager()
    ka = FakeKeepaliveManager()

    # 1) Persistent disk write failure on BOTH _mark_job_running AND _release_reservation (via _save_jobs_unlocked)
    # MUST still stop trainer AND new GPU!
    cli_disk = FakeColabClient(drive_cache_hit=True)
    ws_disk = WorkstationManager(cfg, reg, cli_disk, BillingMeter(cfg.state_dir), tun, keepalive=ka)  # type: ignore[arg-type]
    tm_disk = TrainingManager(cfg, reg, cli_disk, ws_disk, keepalive=ka)  # type: ignore[arg-type]
    orig_save_disk = tm_disk._save_jobs_unlocked
    save_calls_disk = 0

    def fail_after_reserve(jobs: dict[str, dict[str, Any]]) -> None:
        nonlocal save_calls_disk
        save_calls_disk += 1
        if save_calls_disk >= 2:
            raise OSError("ENOSPC")
        orig_save_disk(jobs)

    monkeypatch.setattr(tm_disk, "_save_jobs_unlocked", fail_after_reserve)
    with pytest.raises(OSError, match="ENOSPC"):
        tm_disk.start_training(
            base_model_key="qwen2.5-7b", dataset_name="demo-sft", task_type="llm_lora", gpu="L4", job_id="disk-fail"
        )
    assert save_calls_disk >= 3  # reserve + _mark_job_running (fail) + _release_reservation (fail)
    assert cli_disk.sessions_map == {}
    assert any(k == "stop_session" for k, _ in cli_disk.calls)

    # 2) Reused GPU + _mark_job_running failure -> stops remote trainer BEFORE rmdir, preserves reused GPU!
    cli_reuse = FakeColabClient(drive_cache_hit=True)
    cli_reuse.sessions_map["shared-train"] = SessionInfo(
        name="shared-train", exists=True, endpoint="m-s-shared-train", hardware="L4"
    )
    ssh_order: list[str] = []
    orig_reuse_ssh = cli_reuse.ssh_run

    def spy_reuse_ssh(session: str, bash_script: str, *, args: tuple[str, ...] = (), **kwargs: Any):
        if "STOP_RESULT=" in bash_script:
            ssh_order.append("stop_trainer")
        elif "rmdir" in bash_script:
            ssh_order.append("rmdir_drive")
        return orig_reuse_ssh(session, bash_script, args=args, **kwargs)

    monkeypatch.setattr(cli_reuse, "ssh_run", spy_reuse_ssh)
    ws_reuse = WorkstationManager(cfg, reg, cli_reuse, BillingMeter(cfg.state_dir), tun, keepalive=ka)  # type: ignore[arg-type]
    tm_reuse = TrainingManager(cfg, reg, cli_reuse, ws_reuse, keepalive=ka)  # type: ignore[arg-type]
    monkeypatch.setattr(tm_reuse, "_mark_job_running", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("write failed")))
    with pytest.raises(OSError, match="write failed"):
        tm_reuse.start_training(
            base_model_key="qwen2.5-7b",
            dataset_name="demo-sft",
            task_type="llm_lora",
            session="shared-train",
            gpu="L4",
            job_id="reuse-fail",
        )
    assert ssh_order == ["stop_trainer", "rmdir_drive"]
    assert "shared-train" in cli_reuse.sessions_map

    # 3) Concurrent lease: A creates GPU, B reuses and starts training (returns `running`), then A rolls back -> GPU MUST stay alive!
    cfg_conc = load_settings(models_file=models_copy, state_dir=tmp_path / "state_conc", output_dir=tmp_path / "out_conc")
    cli_conc = FakeColabClient(drive_cache_hit=True)
    ws_conc = WorkstationManager(cfg_conc, reg, cli_conc, BillingMeter(cfg_conc.state_dir), tun, keepalive=ka)  # type: ignore[arg-type]
    tm_conc = TrainingManager(cfg_conc, reg, cli_conc, ws_conc, keepalive=ka)  # type: ignore[arg-type]

    m_a = ws_conc.start_machine(session="conc-gpu", gpu="L4", lease_id="task-A")
    ep_a = m_a["session"]["endpoint"]
    job_b = tm_conc.start_training(
        base_model_key="qwen2.5-7b",
        dataset_name="demo-sft",
        task_type="llm_lora",
        session="conc-gpu",
        gpu="L4",
        job_id="job-B",
    )
    assert job_b["status"] == "running"
    ws_conc._safe_rollback_new_session("conc-gpu", endpoint=ep_a, lease_id="task-A")
    assert "conc-gpu" in cli_conc.sessions_map

    # 4) Remote job ALREADY completed while local status is still `running` -> stop_training refreshes & keeps `completed`!
    cli_conc.live_train_status = {
        "status": "completed",
        "synced_files": 2,
        "adapter_drive_path": "/content/workstation/mydrive/colab-studio/checkpoints/job-B",
        "process_alive": False,
    }
    stop_res = tm_conc.stop_training("job-B")
    assert stop_res["already_terminal"] is True
    assert stop_res["status"] == "completed"
    assert tm_conc.get_job_record("job-B")["status"] == "completed"
    # No STOP_TRAIN_BASH should have been sent to an already-completed job!
    assert not any(k == "ssh_run" and "train.pid" in str(d) for k, d in cli_conc.calls)

    # 5) Calling stop_training while start_training is still in `starting` MUST cancel start_training BEFORE launching trainer!
    cfg_can = load_settings(models_file=models_copy, state_dir=tmp_path / "state_can", output_dir=tmp_path / "out_can")
    cli_can = FakeColabClient(drive_cache_hit=True)
    ws_can = WorkstationManager(cfg_can, reg, cli_can, BillingMeter(cfg_can.state_dir), tun, keepalive=ka)  # type: ignore[arg-type]
    tm_can = TrainingManager(cfg_can, reg, cli_can, ws_can, keepalive=ka)  # type: ignore[arg-type]

    orig_install = cli_can.install_packages

    def cancel_during_install(session: str, pkgs: list[str], **kw: Any) -> str:
        cancel_res = tm_can.stop_training("cancel-mid-start")
        assert cancel_res["status"] == "cancelled"
        return orig_install(session, pkgs, **kw)

    monkeypatch.setattr(cli_can, "install_packages", cancel_during_install)
    with pytest.raises(ColabCLIError, match="已被取消"):
        tm_can.start_training(
            base_model_key="qwen2.5-7b",
            dataset_name="demo-sft",
            task_type="llm_lora",
            gpu="L4",
            job_id="cancel-mid-start",
        )
    # Trainer MUST NOT have been launched, status MUST stay `cancelled`, and newly created GPU MUST be rolled back!
    assert tm_can.get_job_record("cancel-mid-start")["status"] == "cancelled"
    assert cli_can.sessions_map == {}

    # 6) After a running job is cancelled, calling poll_status when remote status.json still says `running` + process_alive=False
    # MUST keep `cancelled` (NEVER overwrite to `exited_unexpectedly`!)
    cli_can.live_train_status = {"status": "running", "process_alive": True}
    monkeypatch.setattr(cli_can, "install_packages", orig_install)
    tm_can.start_training(
        base_model_key="qwen2.5-7b", dataset_name="demo-sft", task_type="llm_lora", gpu="L4", job_id="job-cancel-poll"
    )
    cancelled = tm_can.stop_training("job-cancel-poll")
    assert cancelled["status"] == "cancelled"
    cli_can.live_train_status = {"status": "running", "process_alive": False}
    polled_after_cancel = tm_can.poll_status("job-cancel-poll")
    assert polled_after_cancel["status"] == "cancelled"
    assert tm_can.get_job_record("job-cancel-poll")["status"] == "cancelled"

    # 7) Real STOP_TRAIN_BASH kills a live `trainer.py --config <cfg>` process even when `train.pid` is MISSING!
    from colab_studio.training import STOP_TRAIN_BASH

    fake_trainer = tmp_path / "trainer.py"
    fake_trainer.write_text("import signal, sys, time\nsignal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\ntime.sleep(30)\n", encoding="utf-8")
    fake_cfg = tmp_path / "missing_pid_config.json"
    fake_cfg.write_text("{}", encoding="utf-8")
    orphan_trainer = subprocess.Popen([sys.executable, str(fake_trainer), "--config", str(fake_cfg)])
    try:
        time.sleep(0.15)
        stop_proc = subprocess.run(
            ["bash", "-s", "--", str(tmp_path / "nonexistent.pid"), str(fake_cfg)],
            input=STOP_TRAIN_BASH,
            capture_output=True,
            text=True,
            check=False,
        )
        assert stop_proc.returncode == 0, stop_proc.stderr + stop_proc.stdout
        assert "STOP_RESULT=stopped" in stop_proc.stdout
        assert orphan_trainer.wait(timeout=3) == 0
    finally:
        if orphan_trainer.poll() is None:
            orphan_trainer.kill()
            orphan_trainer.wait(timeout=3)


def test_drive_sync_manifest_integrity_revision_check_and_symlink_rejection(tmp_path: Path) -> None:
    drive_models = tmp_path / "drive" / "models"
    model_root = drive_models / "demo-model"
    rev_dir = model_root / "revisions" / "rev_001"
    rev_dir.mkdir(parents=True)

    payload = b"AAAA1111"
    (rev_dir / "weights.bin").write_bytes(payload)
    manifest = {
        "revision_id": "rev_001",
        "model_key": "demo-model",
        "repo_id": "org/demo",
        "revision": "v1.0",
        "file_count": 1,
        "total_bytes": len(payload),
        "size_gb": 0.0,
        "files": {"weights.bin": {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}},
    }
    (rev_dir / ".cws_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (model_root / "current.json").write_text(
        json.dumps({"revision_id": "rev_001", "repo_id": "org/demo", "revision": "v1.0"}), encoding="utf-8"
    )

    # 1) check-cache matches repo + revision and rejects mismatch!
    chk_ok = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "remote" / "drive_sync.py"),
            "check-cache",
            "--dir",
            str(model_root),
            "--allowed-root",
            str(drive_models),
            "--expected-repo",
            "org/demo",
            "--expected-revision",
            "v1.0",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"hit": true' in chk_ok.stdout

    chk_mismatch = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "remote" / "drive_sync.py"),
            "check-cache",
            "--dir",
            str(model_root),
            "--allowed-root",
            str(drive_models),
            "--expected-repo",
            "org/demo",
            "--expected-revision",
            "v2.0",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"hit": false' in chk_mismatch.stdout

    # 2) Valid stage atomically swaps symlink to verified NVMe dir
    nvme_models = tmp_path / "nvme" / "models"
    nvme_dst = nvme_models / "demo-model"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "remote" / "drive_sync.py"),
            "stage",
            "--src",
            str(model_root),
            "--dst",
            str(nvme_dst),
            "--allowed-src-root",
            str(drive_models),
            "--allowed-dst-root",
            str(nvme_models),
            "--expected-repo",
            "org/demo",
            "--expected-revision",
            "v1.0",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (nvme_dst / "weights.bin").read_bytes() == b"AAAA1111"

    # 3) Tampering weights.bin on Drive with same-length bytes MUST FAIL integrity check (never silently stage corrupted file)!
    (rev_dir / "weights.bin").write_bytes(b"BBBB2222")
    tampered = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "remote" / "drive_sync.py"),
            "stage",
            "--src",
            str(model_root),
            "--dst",
            str(nvme_dst),
            "--allowed-src-root",
            str(drive_models),
            "--allowed-dst-root",
            str(nvme_models),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert tampered.returncode != 0
    assert "完整性校验失败" in tampered.stdout
    # And previous verified NVMe staging stays completely intact!
    assert (nvme_dst / "weights.bin").read_bytes() == b"AAAA1111"

    # 4) Symlink inside source tree is strictly rejected!
    sym_dir = drive_models / "sym-model"
    sym_dir.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")
    (sym_dir / "leak.txt").symlink_to(outside)
    sym_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "remote" / "drive_sync.py"),
            "stage",
            "--src",
            str(sym_dir),
            "--dst",
            str(nvme_models / "sym-model"),
            "--allowed-src-root",
            str(drive_models),
            "--allowed-dst-root",
            str(nvme_models),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert sym_proc.returncode != 0
    assert "符号链接" in sym_proc.stdout

    # 5) Stage with --expected-repo/--expected-revision MUST fail if manifest is missing!
    no_man_dir = drive_models / "no-manifest"
    no_man_dir.mkdir()
    (no_man_dir / "weights.bin").write_bytes(b"1234")
    no_man_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "remote" / "drive_sync.py"),
            "stage",
            "--src",
            str(no_man_dir),
            "--dst",
            str(nvme_models / "no-manifest"),
            "--allowed-src-root",
            str(drive_models),
            "--allowed-dst-root",
            str(nvme_models),
            "--expected-repo",
            "org/demo",
            "--expected-revision",
            "v1.0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert no_man_proc.returncode != 0
    assert "缺少有效的版本清单" in no_man_proc.stdout

    # 6) Symlinked current.json, symlinked .cws_manifest.json, and symlinked .revs MUST ALL be rejected!
    sym_ptr_dir = drive_models / "sym-ptr"
    sym_ptr_dir.mkdir()
    outside_ptr = tmp_path / "outside_ptr.json"
    outside_ptr.write_text('{"revision_id":"rev_001"}', encoding="utf-8")
    (sym_ptr_dir / "current.json").symlink_to(outside_ptr)
    sym_ptr_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "remote" / "drive_sync.py"),
            "stage",
            "--src",
            str(sym_ptr_dir),
            "--dst",
            str(nvme_models / "sym-ptr"),
            "--allowed-src-root",
            str(drive_models),
            "--allowed-dst-root",
            str(nvme_models),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert sym_ptr_proc.returncode != 0
    assert "符号链接" in sym_ptr_proc.stdout

    sym_man_dir = drive_models / "sym-man"
    sym_man_dir.mkdir()
    outside_man = tmp_path / "outside_man.json"
    outside_man.write_text('{"repo_id":"org/demo","files":{}}', encoding="utf-8")
    (sym_man_dir / ".cws_manifest.json").symlink_to(outside_man)
    (sym_man_dir / "weights.bin").write_bytes(b"ok")
    sym_man_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "remote" / "drive_sync.py"),
            "stage",
            "--src",
            str(sym_man_dir),
            "--dst",
            str(nvme_models / "sym-man"),
            "--allowed-src-root",
            str(drive_models),
            "--allowed-dst-root",
            str(nvme_models),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert sym_man_proc.returncode != 0
    assert "符号链接" in sym_man_proc.stdout

    # Symlinked `revisions` dir in Drive download target MUST be rejected BEFORE download!
    dl_escape = drive_models / "dl-escape"
    dl_escape.mkdir()
    outside_dl = tmp_path / "outside_dl"
    outside_dl.mkdir()
    (dl_escape / "revisions").symlink_to(outside_dl)
    dl_sym_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "remote" / "drive_sync.py"),
            "download",
            "--repo-id",
            "org/demo",
            "--model-key",
            "dl-escape",
            "--dest",
            str(dl_escape),
            "--allowed-dst-root",
            str(drive_models),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dl_sym_proc.returncode != 0
    assert "符号链接" in dl_sym_proc.stdout

    nvme_escape_root = tmp_path / "nvme_escape"
    nvme_escape_root.mkdir()
    outside_revs = tmp_path / "outside_revs"
    outside_revs.mkdir()
    (nvme_escape_root / ".revs").symlink_to(outside_revs)
    good_flat = drive_models / "good-flat"
    good_flat.mkdir()
    (good_flat / "data.bin").write_bytes(b"ok")
    revs_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "remote" / "drive_sync.py"),
            "stage",
            "--src",
            str(good_flat),
            "--dst",
            str(nvme_escape_root / "good-flat"),
            "--allowed-src-root",
            str(drive_models),
            "--allowed-dst-root",
            str(nvme_escape_root),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert revs_proc.returncode != 0
    assert "符号链接" in revs_proc.stdout

    # 7) Legacy non-symlink directory migration restores original directory if os.symlink fails!
    import argparse
    import os

    from remote import drive_sync

    nvme_leg = tmp_path / "nvme_legacy"
    leg_dst = nvme_leg / "good-flat"
    leg_dst.mkdir(parents=True)
    (leg_dst / "old_weights.bin").write_bytes(b"OLD_OK")

    orig_symlink = os.symlink

    def fail_symlink(_src: str, _dst: str) -> None:
        raise OSError("simulated symlink failure")

    os.symlink = fail_symlink  # type: ignore[assignment]
    try:
        with pytest.raises(OSError, match="simulated symlink failure"):
            drive_sync.cmd_stage(
                argparse.Namespace(
                    src=str(good_flat),
                    dst=str(leg_dst),
                    allowed_src_root=str(drive_models),
                    allowed_dst_root=str(nvme_leg),
                    expected_repo="",
                    expected_revision="",
                    workers=2,
                )
            )
    finally:
        os.symlink = orig_symlink  # type: ignore[assignment]

    assert leg_dst.is_dir() and not leg_dst.is_symlink()
    assert (leg_dst / "old_weights.bin").read_bytes() == b"OLD_OK"

    # 8) Double-failure in legacy migration (publish fails AND restore fails) reports BOTH errors + backup path!
    orig_replace = os.replace
    replace_calls = 0

    def fail_second_and_third_replace(src: Any, dst: Any) -> None:
        nonlocal replace_calls
        replace_calls += 1
        # Allow atomic manifest write (call 1) and legacy move-aside (call 2), then fail symlink publish (call 3) & restore (call 4)
        if ".tmp_link_" in str(src) or ".legacy_" in str(src):
            raise OSError(f"simulated replace failure on {src}")
        orig_replace(src, dst)

    os.replace = fail_second_and_third_replace  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="旧目录完整保留在备份路径"):
            drive_sync.cmd_stage(
                argparse.Namespace(
                    src=str(good_flat),
                    dst=str(leg_dst),
                    allowed_src_root=str(drive_models),
                    allowed_dst_root=str(nvme_leg),
                    expected_repo="",
                    expected_revision="",
                    workers=2,
                )
            )
    finally:
        os.replace = orig_replace  # type: ignore[assignment]

    # 9) Previous `.revs` cleanup MUST NOT delete another model's directory even if dst_link previously pointed there!
    nvme_other = tmp_path / "nvme_other"
    other_rev = nvme_other / ".revs" / "other-model_deadbeef"
    other_rev.mkdir(parents=True)
    (other_rev / "keep.bin").write_bytes(b"KEEP_ME")
    my_link = nvme_other / "good-flat"
    my_link.symlink_to(other_rev)
    drive_sync.cmd_stage(
        argparse.Namespace(
            src=str(good_flat),
            dst=str(my_link),
            allowed_src_root=str(drive_models),
            allowed_dst_root=str(nvme_other),
            expected_repo="",
            expected_revision="",
            workers=2,
        )
    )
    assert (other_rev / "keep.bin").read_bytes() == b"KEEP_ME"


def test_remote_trainer_sdxl_effective_batch_steps_and_variable_length_collation(tmp_path: Path) -> None:
    # Astra exact scenario: 8 images, 2 epochs, batch_size=2, grad_accum=4 -> effective batch=8 -> 2 steps = 16 sample views (NOT 64!)
    steps = compute_image_lora_steps(sample_count=8, epochs=2.0, batch_size=2, grad_accum=4, max_train_steps=-1)
    assert steps == 2
    assert steps * 4 * 2 == 16
    assert compute_image_lora_steps(sample_count=10, epochs=3.0, batch_size=2, grad_accum=1, max_train_steps=42) == 42

    class DummyTok:
        chat_template = "dummy"

        def apply_chat_template(self, msgs: list[dict[str, str]], **_kwargs: Any) -> str:
            return "|".join(f"{m['role']}:{m['content']}" for m in msgs)

        def __call__(self, text: str, truncation: bool = True, max_length: int = 128) -> dict[str, list[int]]:
            ids = [ord(c) for c in text[:max_length]]
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    ds = tmp_path / "sft.jsonl"
    ds.write_text(
        "\n".join(
            [
                json.dumps({"text": "short"}),
                json.dumps({"text": "a much longer variable-length training sample"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tok = DummyTok()
    items = make_tokenized_llm_items(load_jsonl_texts(ds, tok), tok, max_seq_len=128)
    assert len(items) == 2
    assert "labels" not in items[0] and "labels" not in items[1]

    src = tmp_path / "final_adapter"
    src.mkdir()
    (src / "adapter_model.safetensors").write_bytes(b"safetensors-payload")
    dst = tmp_path / "drive_ckpt"
    assert sync_dir_to_drive(src, dst)["files"] == 1

    st_file = tmp_path / "status.json"
    write_status(st_file, {"status": "running", "step": 5})
    assert json.loads(st_file.read_text(encoding="utf-8"))["step"] == 5


def test_scan_uses_exec_not_ssh_and_deploy_pauses_conflicting_tunnel_with_t4_gguf(tmp_path: Path) -> None:
    models_file = tmp_path / "models.yaml"
    models_file.write_text((REPO_ROOT / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    cfg = load_settings(models_file=models_file, state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    reg = ModelRegistry(models_file)
    cli = FakeColabClient()
    cli.sessions_map["pony-v7"] = SessionInfo(name="pony-v7", exists=True, endpoint="m-s-t4", hardware="T4")
    cli.sessions_map["cws-prep"] = SessionInfo(name="cws-prep", exists=True, endpoint="m-s-cpu", hardware="CPU")
    meter = BillingMeter(cfg.state_dir)
    tun = FakeTunnelManager()
    tun.start("pony-v7", local_port=8000)

    ws = WorkstationManager(
        cfg,
        reg,
        cli,
        meter,
        tun,
        health_verifier=lambda _p, iid: {"status": "ready", "instance_id": iid},
    )

    # 1) scan_drive_cache prefers CPU session and runs via exec_python (zero ssh_run calls -> no HTTP 429)
    scanned = ws.scan_drive_cache(auto_start_cpu=False)
    assert scanned["ok"] is True
    assert scanned["scanned_via_session"] == "cws-prep"
    assert not any(kind == "ssh_run" for kind, _ in cli.calls)

    # 2) deploy_model on pony-v7 (T4) stops conflicting active tunnel before SSH and passes Q8_0 GGUF file
    tunnel_stop_before_ssh = []
    orig_stop = tun.stop

    def spy_stop() -> dict[str, Any]:
        tunnel_stop_before_ssh.append(len([k for k, _ in cli.calls if k == "ssh_run"]))
        return orig_stop()

    tun.stop = spy_stop  # type: ignore[method-assign]
    res = ws.deploy_model("pony-v7", session="pony-v7", gpu="T4", use_drive_cache=False, start_tunnel=True)
    assert res["deployment"]["gpu"] == "T4"
    assert tunnel_stop_before_ssh == [0]
    launch_calls = [payload[1] for kind, payload in cli.calls if kind == "ssh_run" and len(payload[1]) >= 16]
    assert launch_calls and launch_calls[-1][15] == "gguf/base-v7-Q8_0.gguf"


def test_concurrent_downloads_serialize_support_queue_cancel_and_stream_progress(tmp_path: Path) -> None:
    import threading

    from colab_studio.colab_cli import TaskCancelledError

    models_file = tmp_path / "models.yaml"
    models_file.write_text((REPO_ROOT / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    cfg = load_settings(models_file=models_file, state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    reg = ModelRegistry(models_file)
    meter = BillingMeter(cfg.state_dir)
    tun = FakeTunnelManager()

    in_flight = 0
    max_concurrent = 0
    count_lock = threading.Lock()
    first_entered = threading.Event()
    release_first = threading.Event()

    class _StreamingFakeClient(FakeColabClient):
        def ssh_run(
            self,
            session: str,
            bash_script: str,
            *,
            args: tuple[str, ...] = (),
            timeout: float = 300,
            check: bool = True,
            cancel_event: threading.Event | None = None,
            on_line: Any = None,
            heartbeat_sec: float | None = None,
            on_heartbeat: Any = None,
        ) -> Any:
            nonlocal in_flight, max_concurrent
            with count_lock:
                in_flight += 1
                max_concurrent = max(max_concurrent, in_flight)
            try:
                if "download" in bash_script:
                    first_entered.set()
                    if args[2] == "pony-v7":
                        release_first.wait(timeout=5.0)
                    if on_line is not None:
                        on_line("[progress] 已下载 1.50 GB（3 个文件，平均 95.0 MB/s，已耗时 16s）...")
                        on_line("CWS_JSON_START")
                        on_line('{"ok": true}')
                        on_line("CWS_JSON_END")
                return super().ssh_run(session, bash_script, args=args, timeout=timeout, check=check)
            finally:
                with count_lock:
                    in_flight -= 1

    cli = _StreamingFakeClient()
    ws = WorkstationManager(cfg, reg, cli, meter, tun)

    logs_1: list[str] = []
    logs_2: list[str] = []
    logs_3: list[str] = []
    errors: list[BaseException] = []
    cancel_3 = threading.Event()
    err_3: list[BaseException] = []

    t1 = threading.Thread(target=lambda: ws.download_model("pony-v7", require_cpu=True, log=logs_1.append))
    t2 = threading.Thread(
        target=lambda: _capture(errors, lambda: ws.download_model("qwen2.5-7b", require_cpu=True, log=logs_2.append))
    )
    t3 = threading.Thread(
        target=lambda: _capture(
            err_3, lambda: ws.download_model("sdxl-base", require_cpu=True, cancel_event=cancel_3, log=logs_3.append)
        )
    )

    def _capture(bucket: list[BaseException], fn: Any) -> None:
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001
            bucket.append(exc)

    t1.start()
    assert first_entered.wait(timeout=5.0)
    t2.start()
    t3.start()
    time.sleep(0.15)
    # Cancel queued task #3 while task #1 is still running: must abort immediately!
    cancel_3.set()
    t3.join(timeout=3.0)
    assert len(err_3) == 1 and isinstance(err_3[0], TaskCancelledError)

    # Release task #1 so task #2 runs next sequentially
    release_first.set()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    assert not errors
    assert max_concurrent == 1, "Concurrent downloads on the same prep session MUST serialize!"
    assert any("已下载 1.50 GB" in line for line in logs_1)
    assert not any("CWS_JSON_START" in line or '{"ok": true}' in line for line in logs_1)
    assert any("已自动加入队列等待" in line for line in logs_2)


def test_drive_sync_progress_writes_to_stderr_only_never_corrupting_stdout_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Progress output must go strictly to stderr so even a slow progress scan can never interleave with stdout JSON."""
    import argparse
    import types

    from colab_studio.prepare import extract_cws_json
    from remote import drive_sync

    dest = tmp_path / "models" / "demo"
    dest.parent.mkdir(parents=True)

    def _fake_snapshot_download(**kwargs: Any) -> str:
        local_dir = Path(kwargs["local_dir"])
        (local_dir / "weights.bin").write_bytes(b"abc123")
        return str(local_dir)

    fake_hf = types.SimpleNamespace(snapshot_download=_fake_snapshot_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    drive_sync.cmd_download(
        argparse.Namespace(
            repo_id="org/demo",
            model_key="demo",
            dest=str(dest),
            allowed_dst_root=str(tmp_path / "models"),
            hf_token_file="",
            revision="",
            allow_pattern=[],
            workers=2,
        )
    )
    captured = capsys.readouterr()
    assert "[progress]" in captured.err
    assert "[progress]" not in captured.out
    assert "[drive_sync]" not in captured.out
    parsed = extract_cws_json(captured.out, captured.err)
    assert parsed["ok"] is True
    assert parsed["manifest"]["model_key"] == "demo"


def test_require_cpu_download_rejects_contradictory_cpu_hardware_with_gpu_variant(tmp_path: Path) -> None:
    """Round 3 High: `Hardware: CPU | Variant: GPU` (unknown accelerator fallback) must NEVER pass `require_cpu=True`."""
    models_file = tmp_path / "models.yaml"
    models_file.write_text((REPO_ROOT / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    cfg = load_settings(models_file=models_file, state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    reg = ModelRegistry(models_file)
    cli = FakeColabClient()
    cli.sessions_map["cws-prep"] = SessionInfo(
        name="cws-prep", exists=True, endpoint="gpu-mystery-1", hardware="CPU", variant="GPU"
    )
    ws = WorkstationManager(cfg, reg, cli, BillingMeter(cfg.state_dir), FakeTunnelManager())

    # 1) Explicit named session with Hardware=CPU & Variant=GPU -> BLOCKED (both with require_cpu=True and allow_gpu_download=True)!
    with pytest.raises(ColabCLIError, match="已拦截付费下载"):
        ws.download_model("pony-v7", session="cws-prep", require_cpu=True)
    with pytest.raises(ColabCLIError, match="未收录在工作站 GPU 目录"):
        ws.download_model("pony-v7", session="cws-prep", require_cpu=False, allow_gpu_download=True)

    # 1b) Round 5 Medium: Unlisted accelerator such as TPU V6E1 MUST raise clean ColabCLIError (never ValueError!)
    cli.sessions_map["tpu-box"] = SessionInfo(
        name="tpu-box", exists=True, endpoint="tpu-v6e1-1", hardware="V6E1", variant="TPU"
    )
    for allow_flag in (False, True):
        with pytest.raises(ColabCLIError, match="未收录在工作站 GPU 目录"):
            ws.download_model("pony-v7", session="tpu-box", require_cpu=False, allow_gpu_download=allow_flag)

    # 2) Default session omitted -> skips contradictory `cws-prep` and selects a clean CPU session `cws-prep-cpu`!
    res = ws.download_model("pony-v7", require_cpu=True)
    assert res["session"] == "cws-prep-cpu"


def test_download_model_passes_allow_and_ignore_patterns_json(tmp_path: Path) -> None:
    models_file = tmp_path / "models.yaml"
    models_file.write_text((REPO_ROOT / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    cfg = load_settings(models_file=models_file, state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    reg = ModelRegistry(models_file)
    cli = FakeColabClient()
    ws = WorkstationManager(cfg, reg, cli, BillingMeter(cfg.state_dir), FakeTunnelManager())

    ws.download_model("sdxl-base", require_cpu=True)
    dl_calls = [
        payload[1]
        for op, payload in cli.calls
        if op == "ssh_run" and isinstance(payload, tuple) and len(payload) == 2 and len(payload[1]) >= 9 and "sdxl-base" in payload[1]
    ]
    assert len(dl_calls) == 1
    allow_list = json.loads(dl_calls[0][7])
    ignore_list = json.loads(dl_calls[0][8])
    assert dl_calls[0][9] == "diffusers_sdxl"
    assert "unet/*.fp16*.safetensors" in allow_list
    assert "unet/*.fp16*.json" in allow_list
    assert "*.onnx" in ignore_list
    assert "*.msgpack" in ignore_list
    assert "*openvino*" in ignore_list


def test_drive_sync_download_passes_patterns_strips_hf_cache_and_preserves_siblings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import argparse
    import os
    import types

    from colab_studio.prepare import extract_cws_json
    from remote import drive_sync

    dest = tmp_path / "models" / "sdxl-base"
    revs = dest / "revisions"
    old_unconfirmed = revs / "20260101T000000Z_unconfirmed"
    old_unconfirmed.mkdir(parents=True)
    (old_unconfirmed / "partial.tmp").write_bytes(b"maybe_downloading")
    old_ts = time.time() - 7200
    os.utime(old_unconfirmed, (old_ts, old_ts))

    seen_kwargs: dict[str, Any] = {}

    def _fake_snapshot_download(**kwargs: Any) -> str:
        seen_kwargs.update(kwargs)
        local_dir = Path(kwargs["local_dir"])
        (local_dir / "model_index.json").write_text("{}", encoding="utf-8")
        (local_dir / "unet").mkdir(parents=True, exist_ok=True)
        (local_dir / "unet" / "diffusion_pytorch_model.fp16.safetensors").write_bytes(b"fp16")
        cache_dir = local_dir / ".cache" / "huggingface" / "download"
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "junk.metadata").write_text("meta", encoding="utf-8")
        return str(local_dir)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=_fake_snapshot_download))

    drive_sync.cmd_download(
        argparse.Namespace(
            repo_id="stabilityai/stable-diffusion-xl-base-1.0",
            model_key="sdxl-base",
            dest=str(dest),
            allowed_dst_root=str(tmp_path / "models"),
            hf_token_file="",
            revision="",
            allow_pattern=[],
            ignore_pattern=[],
            allow_patterns_json=json.dumps(["model_index.json", "unet/*.fp16*.safetensors"]),
            ignore_patterns_json=json.dumps(["*.onnx", "*.msgpack"]),
            workers=2,
        )
    )
    captured = capsys.readouterr()
    parsed = extract_cws_json(captured.out, captured.err)
    assert parsed["ok"] is True
    assert seen_kwargs["allow_patterns"] == ["model_index.json", "unet/*.fp16*.safetensors"]
    assert seen_kwargs["ignore_patterns"] == ["*.onnx", "*.msgpack"]

    rev_dir = Path(parsed["revision_dir"])
    assert not (rev_dir / ".cache").exists()
    manifest = json.loads((rev_dir / drive_sync.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert sorted(manifest["files"].keys()) == ["model_index.json", "unet/diffusion_pytorch_model.fp16.safetensors"]
    # Never delete unconfirmed sibling revisions heuristically!
    assert old_unconfirmed.exists()

    # Round 2 High #4: KeyboardInterrupt AFTER current.json replacement must NEVER delete the published revision!
    orig_atomic = drive_sync._atomic_write_json

    def _interrupt_after_ptr(path: Path, payload: dict[str, Any]) -> None:
        orig_atomic(path, payload)
        if path.name == drive_sync.CURRENT_PTR_NAME:
            raise KeyboardInterrupt("post-publish interrupt")

    monkeypatch.setattr(drive_sync, "_atomic_write_json", _interrupt_after_ptr)
    with pytest.raises(KeyboardInterrupt):
        drive_sync.cmd_download(
            argparse.Namespace(
                repo_id="stabilityai/stable-diffusion-xl-base-1.0",
                model_key="sdxl-base",
                dest=str(dest),
                allowed_dst_root=str(tmp_path / "models"),
                hf_token_file="",
                revision="",
                allow_pattern=[],
                ignore_pattern=[],
                allow_patterns_json=json.dumps(["model_index.json", "unet/*.fp16*.safetensors"]),
                ignore_patterns_json=json.dumps(["*.onnx"]),
                workers=2,
            )
        )
    published_ptr = json.loads((dest / drive_sync.CURRENT_PTR_NAME).read_text(encoding="utf-8"))
    published_rev_dir = dest / "revisions" / published_ptr["revision_id"]
    assert published_rev_dir.is_dir()
    assert (published_rev_dir / drive_sync.MANIFEST_NAME).is_file()

    # Round 3 High #3: config-only filtered download MUST fail before publishing current.json!
    monkeypatch.setattr(drive_sync, "_atomic_write_json", orig_atomic)
    cfg_only_dest = tmp_path / "models" / "cfg-only"

    def _fake_cfg_only(**kwargs: Any) -> str:
        local_dir = Path(kwargs["local_dir"])
        (local_dir / "model_index.json").write_text(
            json.dumps({"unet": ["diffusers", "UNet2DConditionModel"], "tokenizer": ["transformers", "CLIPTokenizer"]}),
            encoding="utf-8",
        )
        return str(local_dir)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=_fake_cfg_only))
    with pytest.raises(RuntimeError, match="不包含任何可加载模型权重文件"):
        drive_sync.cmd_download(
            argparse.Namespace(
                repo_id="org/cfg-only",
                model_key="cfg-only",
                dest=str(cfg_only_dest),
                allowed_dst_root=str(tmp_path / "models"),
                hf_token_file="",
                revision="",
                allow_pattern=[],
                ignore_pattern=[],
                allow_patterns_json=json.dumps(["model_index.json"]),
                ignore_patterns_json="[]",
                workers=1,
            )
        )
    assert not (cfg_only_dest / drive_sync.CURRENT_PTR_NAME).exists()

    # Round 4 P1 #1: Official SDXL model_index.json (with boolean `force_zeros_for_empty_prompt: true` & `[null, null]` disabled components) succeeds!
    sdxl_official_dest = tmp_path / "models" / "sdxl-official"

    def _fake_sdxl_official(**kwargs: Any) -> str:
        d = Path(kwargs["local_dir"])
        (d / "model_index.json").write_text(
            json.dumps(
                {
                    "_class_name": "StableDiffusionXLPipeline",
                    "_diffusers_version": "0.19.0.dev0",
                    "force_zeros_for_empty_prompt": True,
                    "feature_extractor": [None, None],
                    "scheduler": ["diffusers", "EulerDiscreteScheduler"],
                    "text_encoder": ["transformers", "CLIPTextModel"],
                    "text_encoder_2": ["transformers", "CLIPTextModelWithProjection"],
                    "tokenizer": ["transformers", "CLIPTokenizer"],
                    "tokenizer_2": ["transformers", "CLIPTokenizer"],
                    "unet": ["diffusers", "UNet2DConditionModel"],
                    "vae": ["diffusers", "AutoencoderKL"],
                }
            ),
            encoding="utf-8",
        )
        (d / "scheduler").mkdir()
        (d / "scheduler" / "scheduler_config.json").write_text("{}", encoding="utf-8")
        for tok in ("tokenizer", "tokenizer_2"):
            (d / tok).mkdir()
            (d / tok / "vocab.json").write_text("{}", encoding="utf-8")
            (d / tok / "merges.txt").write_text("a b\n", encoding="utf-8")
        for comp, wf in (
            ("text_encoder", "model.fp16.safetensors"),
            ("text_encoder_2", "model.fp16.safetensors"),
            ("unet", "diffusion_pytorch_model.fp16.safetensors"),
            ("vae", "diffusion_pytorch_model.fp16.safetensors"),
        ):
            (d / comp).mkdir()
            (d / comp / "config.json").write_text("{}", encoding="utf-8")
            (d / comp / wf).write_bytes(b"fp16")
        return str(d)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=_fake_sdxl_official))
    drive_sync.cmd_download(
        argparse.Namespace(
            repo_id="stabilityai/stable-diffusion-xl-base-1.0",
            model_key="sdxl-base",
            dest=str(sdxl_official_dest),
            allowed_dst_root=str(tmp_path / "models"),
            hf_token_file="",
            revision="",
            allow_pattern=[],
            ignore_pattern=[],
            allow_patterns_json="[]",
            ignore_patterns_json="[]",
            workers=1,
        )
    )
    assert (sdxl_official_dest / drive_sync.CURRENT_PTR_NAME).is_file()

    # Round 4 P1 #3: Filtered download with incomplete numbered shards OR missing index MUST fail before publishing!
    bad_shard_dest = tmp_path / "models" / "bad-shard"

    def _fake_incomplete_shard(**kwargs: Any) -> str:
        d = Path(kwargs["local_dir"])
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "model-00001-of-00002.safetensors").write_bytes(b"s1")
        return str(d)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=_fake_incomplete_shard))
    with pytest.raises(RuntimeError, match="缺少分片编号"):
        drive_sync.cmd_download(
            argparse.Namespace(
                repo_id="org/sharded",
                model_key="bad-shard",
                dest=str(bad_shard_dest),
                allowed_dst_root=str(tmp_path / "models"),
                hf_token_file="",
                revision="",
                allow_pattern=[],
                ignore_pattern=[],
                allow_patterns_json="[]",
                ignore_patterns_json="[]",
                workers=1,
            )
        )
    assert not (bad_shard_dest / drive_sync.CURRENT_PTR_NAME).exists()

    # Round 5 P1 #2: Diffusers download missing `unet/config.json` OR missing `model_index.json` fails before publish!
    no_unet_cfg_dest = tmp_path / "models" / "no-unet-cfg"

    def _fake_no_unet_cfg(**kwargs: Any) -> str:
        d = Path(kwargs["local_dir"])
        (d / "model_index.json").write_text(json.dumps({"unet": ["diffusers", "UNet2DConditionModel"]}), encoding="utf-8")
        (d / "unet").mkdir()
        (d / "unet" / "diffusion_pytorch_model.fp16.safetensors").write_bytes(b"fp16")
        return str(d)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=_fake_no_unet_cfg))
    with pytest.raises(RuntimeError, match="unet/config.json"):
        drive_sync.cmd_download(
            argparse.Namespace(
                repo_id="org/sdxl",
                model_key="sdxl",
                dest=str(no_unet_cfg_dest),
                allowed_dst_root=str(tmp_path / "models"),
                hf_token_file="",
                revision="",
                allow_pattern=[],
                ignore_pattern=[],
                allow_patterns_json="[]",
                ignore_patterns_json="[]",
                runtime="diffusers_sdxl",
                workers=1,
            )
        )
    assert not (no_unet_cfg_dest / drive_sync.CURRENT_PTR_NAME).exists()

    no_idx_dest = tmp_path / "models" / "no-idx"

    def _fake_no_model_index(**kwargs: Any) -> str:
        d = Path(kwargs["local_dir"])
        (d / "unet").mkdir()
        (d / "unet" / "config.json").write_text("{}", encoding="utf-8")
        (d / "unet" / "diffusion_pytorch_model.fp16.safetensors").write_bytes(b"fp16")
        return str(d)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=_fake_no_model_index))
    with pytest.raises(RuntimeError, match="model_index.json"):
        drive_sync.cmd_download(
            argparse.Namespace(
                repo_id="org/sdxl",
                model_key="sdxl",
                dest=str(no_idx_dest),
                allowed_dst_root=str(tmp_path / "models"),
                hf_token_file="",
                revision="",
                allow_pattern=[],
                ignore_pattern=[],
                allow_patterns_json="[]",
                ignore_patterns_json="[]",
                runtime="diffusers_sdxl",
                workers=1,
            )
        )
    assert not (no_idx_dest / drive_sync.CURRENT_PTR_NAME).exists()

    def _fake_shards_without_index(**kwargs: Any) -> str:
        d = Path(kwargs["local_dir"])
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "model-00001-of-00002.safetensors").write_bytes(b"s1")
        (d / "model-00002-of-00002.safetensors").write_bytes(b"s2")
        return str(d)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=_fake_shards_without_index))
    with pytest.raises(RuntimeError, match="缺少对应的 .index.json"):
        drive_sync.cmd_download(
            argparse.Namespace(
                repo_id="org/sharded",
                model_key="bad-shard",
                dest=str(bad_shard_dest),
                allowed_dst_root=str(tmp_path / "models"),
                hf_token_file="",
                revision="",
                allow_pattern=[],
                ignore_pattern=[],
                allow_patterns_json="[]",
                ignore_patterns_json="[]",
                workers=1,
            )
        )
    assert not (bad_shard_dest / drive_sync.CURRENT_PTR_NAME).exists()

    # Round 5 P1 #2: Diffusers download missing `unet/config.json` OR missing `model_index.json` fails before publish!
    no_unet_cfg_dest = tmp_path / "models" / "no-unet-cfg"

    def _fake_no_unet_cfg(**kwargs: Any) -> str:
        d = Path(kwargs["local_dir"])
        (d / "model_index.json").write_text(json.dumps({"unet": ["diffusers", "UNet2DConditionModel"]}), encoding="utf-8")
        (d / "unet").mkdir()
        (d / "unet" / "diffusion_pytorch_model.fp16.safetensors").write_bytes(b"fp16")
        return str(d)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=_fake_no_unet_cfg))
    with pytest.raises(RuntimeError, match="unet/config.json"):
        drive_sync.cmd_download(
            argparse.Namespace(
                repo_id="org/sdxl",
                model_key="sdxl",
                dest=str(no_unet_cfg_dest),
                allowed_dst_root=str(tmp_path / "models"),
                hf_token_file="",
                revision="",
                allow_pattern=[],
                ignore_pattern=[],
                allow_patterns_json="[]",
                ignore_patterns_json="[]",
                runtime="diffusers_sdxl",
                workers=1,
            )
        )
    assert not (no_unet_cfg_dest / drive_sync.CURRENT_PTR_NAME).exists()

    no_idx_dest = tmp_path / "models" / "no-idx"

    def _fake_no_model_index(**kwargs: Any) -> str:
        d = Path(kwargs["local_dir"])
        (d / "unet").mkdir()
        (d / "unet" / "config.json").write_text("{}", encoding="utf-8")
        (d / "unet" / "diffusion_pytorch_model.fp16.safetensors").write_bytes(b"fp16")
        return str(d)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=_fake_no_model_index))
    with pytest.raises(RuntimeError, match="model_index.json"):
        drive_sync.cmd_download(
            argparse.Namespace(
                repo_id="org/sdxl",
                model_key="sdxl",
                dest=str(no_idx_dest),
                allowed_dst_root=str(tmp_path / "models"),
                hf_token_file="",
                revision="",
                allow_pattern=[],
                ignore_pattern=[],
                allow_patterns_json="[]",
                ignore_patterns_json="[]",
                runtime="diffusers_sdxl",
                workers=1,
            )
        )
    assert not (no_idx_dest / drive_sync.CURRENT_PTR_NAME).exists()


def test_runner_and_trainer_fp16_variant_autodetection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    from remote import runner, trainer

    # 1) FP16-only SDXL directory (even with extra unreferenced dirs like vae_1_0) -> uses variant="fp16"
    sdxl_fp16 = tmp_path / "sdxl_fp16"
    (sdxl_fp16 / "unet").mkdir(parents=True)
    (sdxl_fp16 / "vae").mkdir(parents=True)
    (sdxl_fp16 / "vae_1_0").mkdir(parents=True)
    (sdxl_fp16 / "model_index.json").write_text(
        json.dumps({"_class_name": "StableDiffusionXLPipeline", "unet": ["diffusers", "UNet2DConditionModel"], "vae": ["diffusers", "AutoencoderKL"]}),
        encoding="utf-8",
    )
    (sdxl_fp16 / "unet" / "diffusion_pytorch_model.fp16.safetensors").write_bytes(b"x")
    (sdxl_fp16 / "vae" / "diffusion_pytorch_model.fp16.safetensors").write_bytes(b"x")
    (sdxl_fp16 / "vae_1_0" / "diffusion_pytorch_model.safetensors").write_bytes(b"x")
    assert runner._local_dir_fp16_status(str(sdxl_fp16)) == (True, False)
    assert trainer._local_dir_fp16_status(str(sdxl_fp16)) == (True, False)

    # 1b) Sharded FP16 weights + shard index JSON -> recognized as FP16-only (not default!)
    sharded_fp16 = tmp_path / "sharded_fp16"
    (sharded_fp16 / "unet").mkdir(parents=True)
    (sharded_fp16 / "model_index.json").write_text(
        json.dumps({"unet": ["diffusers", "UNet2DConditionModel"]}),
        encoding="utf-8",
    )
    (sharded_fp16 / "unet" / "model.fp16-00001-of-00002.safetensors").write_bytes(b"a")
    (sharded_fp16 / "unet" / "model.fp16-00002-of-00002.safetensors").write_bytes(b"b")
    (sharded_fp16 / "unet" / "model.fp16.safetensors.index.json").write_text("{}", encoding="utf-8")
    assert runner._local_dir_fp16_status(str(sharded_fp16)) == (True, False)
    assert trainer._local_dir_fp16_status(str(sharded_fp16)) == (True, False)

    # 1c) Orphan fp16 index JSON without fp16 shards alongside default weights -> does NOT falsely pick fp16
    orphan_idx = tmp_path / "orphan_idx"
    (orphan_idx / "unet").mkdir(parents=True)
    (orphan_idx / "model_index.json").write_text(
        json.dumps({"unet": ["diffusers", "UNet2DConditionModel"]}),
        encoding="utf-8",
    )
    (orphan_idx / "unet" / "model.fp16.safetensors.index.json").write_text("{}", encoding="utf-8")
    (orphan_idx / "unet" / "model.safetensors").write_bytes(b"full")
    assert runner._local_dir_fp16_status(str(orphan_idx)) == (False, True)
    assert trainer._local_dir_fp16_status(str(orphan_idx)) == (False, True)

    # 1d) Round 4 P2 #4: Mixed layout (FP16-only UNet + default-only VAE) -> MUST select variant="fp16"
    # so Diffusers loads FP16 UNet and falls back per-component to default VAE!
    mixed_fp16 = tmp_path / "mixed_fp16"
    (mixed_fp16 / "unet").mkdir(parents=True)
    (mixed_fp16 / "vae").mkdir(parents=True)
    (mixed_fp16 / "model_index.json").write_text(
        json.dumps(
            {
                "force_zeros_for_empty_prompt": True,
                "unet": ["diffusers", "UNet2DConditionModel"],
                "vae": ["diffusers", "AutoencoderKL"],
            }
        ),
        encoding="utf-8",
    )
    (mixed_fp16 / "unet" / "diffusion_pytorch_model.fp16.safetensors").write_bytes(b"u")
    (mixed_fp16 / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"v")
    assert runner._local_dir_fp16_status(str(mixed_fp16)) == (True, False)
    assert trainer._local_dir_fp16_status(str(mixed_fp16)) == (True, False)

    # 2) Mixed Pony V7 directory (transformer lacks .fp16.) -> does NOT pass pipeline-wide variant="fp16"
    pony_dir = tmp_path / "pony"
    (pony_dir / "transformer").mkdir(parents=True)
    (pony_dir / "text_encoder").mkdir(parents=True)
    (pony_dir / "model_index.json").write_text(
        json.dumps({"transformer": ["diffusers", "AuraFlowTransformer2DModel"], "text_encoder": ["transformers", "UMT5EncoderModel"]}),
        encoding="utf-8",
    )
    (pony_dir / "transformer" / "diffusion_pytorch_model-00001-of-00003.safetensors").write_bytes(b"x")
    (pony_dir / "text_encoder" / "model.fp16.safetensors").write_bytes(b"x")
    (pony_dir / "text_encoder" / "model.safetensors").write_bytes(b"x")
    assert runner._local_dir_fp16_status(str(pony_dir)) == (False, True)
    assert trainer._local_dir_fp16_status(str(pony_dir)) == (False, True)

    # 3) Verify _load_pipeline_prefer_fp16 passes variant="fp16" for local FP16-only and falls back cleanly for remote
    fake_torch = types.SimpleNamespace(float16="fp16", bfloat16="bf16")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    calls: list[dict[str, Any]] = []

    class FakePipe:
        @classmethod
        def from_pretrained(cls, src: str, **kwargs: Any) -> dict[str, Any]:
            calls.append({"src": src, **kwargs})
            if src == "org/no-fp16-repo" and kwargs.get("variant") == "fp16":
                raise OSError("no fp16 weights")
            return {"ok": True, "variant": kwargs.get("variant")}

    res_local = runner._load_pipeline_prefer_fp16(FakePipe, str(sdxl_fp16), "bf16", {"torch_dtype": "bf16"})
    assert res_local["variant"] == "fp16"

    res_sharded = runner._load_pipeline_prefer_fp16(FakePipe, str(sharded_fp16), "fp16", {"torch_dtype": "fp16"})
    assert res_sharded["variant"] == "fp16"

    res_pony = runner._load_pipeline_prefer_fp16(FakePipe, str(pony_dir), "bf16", {"torch_dtype": "bf16"})
    assert res_pony["variant"] is None

    res_remote = runner._load_pipeline_prefer_fp16(FakePipe, "org/no-fp16-repo", "fp16", {"torch_dtype": "fp16"})
    assert res_remote["variant"] is None
    assert len(calls) == 5

    res_train = trainer._load_sdxl_for_training(FakePipe, str(sharded_fp16), "bf16", {})
    assert res_train["variant"] == "fp16"

    res_mixed_run = runner._load_pipeline_prefer_fp16(FakePipe, str(mixed_fp16), "bf16", {"torch_dtype": "bf16"})
    assert res_mixed_run["variant"] == "fp16"
    res_mixed_train = trainer._load_sdxl_for_training(FakePipe, str(mixed_fp16), "bf16", {})
    assert res_mixed_train["variant"] == "fp16"

    # 4) Round 5 P2 #4: llama_cpp runner resolves nested split GGUF (`q4/model-00001-of-00002.gguf`)
    gguf_root = tmp_path / "split_gguf_staged"
    (gguf_root / "q4").mkdir(parents=True)
    shard1_p = gguf_root / "q4" / "model-00001-of-00002.gguf"
    shard2_p = gguf_root / "q4" / "model-00002-of-00002.gguf"
    shard1_p.write_bytes(b"gguf1")
    shard2_p.write_bytes(b"gguf2")
    loaded_paths: list[str] = []

    class FakeLlama:
        def __init__(self, *, model_path: str, **_kw: Any) -> None:
            loaded_paths.append(model_path)

    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=FakeLlama))
    monkeypatch.setattr(runner, "RUNTIME", "llama_cpp")
    monkeypatch.setattr(runner, "SUPPORTS_VISION", False)
    monkeypatch.setattr(runner, "LORA_PATH", None)
    monkeypatch.setattr(runner, "GGUF_FILE", "q4/model-00001-of-00002.gguf")
    runner._load_chat_engine(str(gguf_root), "fp16")
    assert loaded_paths[-1] == str(shard1_p.resolve())
    # Even when GGUF_FILE is empty, rglob finds nested shard 1 first
    monkeypatch.setattr(runner, "GGUF_FILE", "")
    runner._load_chat_engine(str(gguf_root), "fp16")
    assert loaded_paths[-1] == str(shard1_p)


def test_prune_drive_model_via_api_atomic_swap_guardrails_and_stage_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import argparse
    import hashlib

    import httpx

    from colab_studio.drive_cache import FOLDER_MIME, prune_drive_model_via_api
    from colab_studio.prepare import extract_cws_json
    from remote import drive_sync

    def _sha(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    idx_bytes = json.dumps(
        {
            "_class_name": "StableDiffusionXLPipeline",
            "unet": ["diffusers", "UNet2DConditionModel"],
            "vae": ["diffusers", "AutoencoderKL"],
        }
    ).encode("utf-8")
    unet_cfg_bytes = b'{"model":"unet"}'
    unet_fp16_bytes = b"unet-fp16-real-weights"
    unet_fp32_bytes = b"unet-fp32-redundant"
    unet_onnx_bytes = b"unet-onnx-redundant"
    vae_cfg_bytes = b'{"model":"vae"}'
    vae_fp16_bytes = b"vae-fp16-real-weights"
    single_bytes = b"comfyui-single-checkpoint"
    cache_bytes = b"hf-meta"

    def _make_drive() -> tuple[dict[str, dict[str, Any]], list[tuple[str, str]], dict[str, Any]]:
        nodes: dict[str, dict[str, Any]] = {
            "root_studio": {"id": "root_studio", "name": "colab-studio", "parent": "root", "mimeType": FOLDER_MIME},
            "dir_models": {"id": "dir_models", "name": "models", "parent": "root_studio", "mimeType": FOLDER_MIME},
            "dir_sdxl": {"id": "dir_sdxl", "name": "sdxl-base", "parent": "dir_models", "mimeType": FOLDER_MIME},
            "f_ptr": {
                "id": "f_ptr",
                "name": "current.json",
                "parent": "dir_sdxl",
                "mimeType": "application/json",
                "content": json.dumps({"revision_id": "rev_active", "repo_id": "stabilityai/stable-diffusion-xl-base-1.0"}).encode("utf-8"),
            },
            "dir_revs": {"id": "dir_revs", "name": "revisions", "parent": "dir_sdxl", "mimeType": FOLDER_MIME},
            "dir_rev_active": {"id": "dir_rev_active", "name": "rev_active", "parent": "dir_revs", "mimeType": FOLDER_MIME},
            "dir_rev_sibling": {"id": "dir_rev_sibling", "name": "rev_sibling", "parent": "dir_revs", "mimeType": FOLDER_MIME},
            "f_idx": {"id": "f_idx", "name": "model_index.json", "parent": "dir_rev_active", "mimeType": "application/json", "content": idx_bytes},
            "f_single": {"id": "f_single", "name": "sd_xl_base_1.0.safetensors", "parent": "dir_rev_active", "mimeType": "application/octet-stream", "content": single_bytes},
            "dir_unet": {"id": "dir_unet", "name": "unet", "parent": "dir_rev_active", "mimeType": FOLDER_MIME},
            "f_unet_cfg": {"id": "f_unet_cfg", "name": "config.json", "parent": "dir_unet", "mimeType": "application/json", "content": unet_cfg_bytes},
            "f_unet_fp16": {"id": "f_unet_fp16", "name": "diffusion_pytorch_model.fp16.safetensors", "parent": "dir_unet", "mimeType": "application/octet-stream", "content": unet_fp16_bytes},
            "f_unet_fp32": {"id": "f_unet_fp32", "name": "diffusion_pytorch_model.safetensors", "parent": "dir_unet", "mimeType": "application/octet-stream", "content": unet_fp32_bytes},
            "f_unet_onnx": {"id": "f_unet_onnx", "name": "model.onnx_data", "parent": "dir_unet", "mimeType": "application/octet-stream", "content": unet_onnx_bytes},
            "dir_vae": {"id": "dir_vae", "name": "vae", "parent": "dir_rev_active", "mimeType": FOLDER_MIME},
            "f_vae_cfg": {"id": "f_vae_cfg", "name": "config.json", "parent": "dir_vae", "mimeType": "application/json", "content": vae_cfg_bytes},
            "f_vae_fp16": {"id": "f_vae_fp16", "name": "diffusion_pytorch_model.fp16.safetensors", "parent": "dir_vae", "mimeType": "application/octet-stream", "content": vae_fp16_bytes},
            "dir_cache": {"id": "dir_cache", "name": ".cache", "parent": "dir_rev_active", "mimeType": FOLDER_MIME},
            "f_cache_meta": {"id": "f_cache_meta", "name": "junk.metadata", "parent": "dir_cache", "mimeType": "text/plain", "content": cache_bytes},
        }
        initial_manifest = {
            "revision_id": "rev_active",
            "model_key": "sdxl-base",
            "repo_id": "stabilityai/stable-diffusion-xl-base-1.0",
            "revision": "main",
            "files": {
                "model_index.json": {"size": len(idx_bytes), "sha256": _sha(idx_bytes)},
                "sd_xl_base_1.0.safetensors": {"size": len(single_bytes), "sha256": _sha(single_bytes)},
                "unet/config.json": {"size": len(unet_cfg_bytes), "sha256": _sha(unet_cfg_bytes)},
                "unet/diffusion_pytorch_model.fp16.safetensors": {"size": len(unet_fp16_bytes), "sha256": _sha(unet_fp16_bytes)},
                "unet/diffusion_pytorch_model.safetensors": {"size": len(unet_fp32_bytes), "sha256": _sha(unet_fp32_bytes)},
                "unet/model.onnx_data": {"size": len(unet_onnx_bytes), "sha256": _sha(unet_onnx_bytes)},
                "vae/config.json": {"size": len(vae_cfg_bytes), "sha256": _sha(vae_cfg_bytes)},
                "vae/diffusion_pytorch_model.fp16.safetensors": {"size": len(vae_fp16_bytes), "sha256": _sha(vae_fp16_bytes)},
                ".cache/junk.metadata": {"size": len(cache_bytes), "sha256": _sha(cache_bytes)},
            },
        }
        nodes["f_mf"] = {
            "id": "f_mf",
            "name": ".cws_manifest.json",
            "parent": "dir_rev_active",
            "mimeType": "application/json",
            "content": json.dumps(initial_manifest).encode("utf-8"),
        }
        mutations: list[tuple[str, str]] = []
        hooks: dict[str, Any] = {
            "seq": 0,
            "fail_patch_target": None,
            "swap_ptr_before_cas": False,
            "swap_ptr_between_get_and_patch": False,
            "fail_confirm_read_503": False,
            "omit_sha_for": set(),
            "ptr_etag_seq": 1,
            "enable_etag": True,
        }
        return nodes, mutations, hooks

    def _make_transport(nodes: dict[str, dict[str, Any]], mutations: list[tuple[str, str]], hooks: dict[str, Any]) -> httpx.MockTransport:
        def _delete_subtree(nid: str) -> None:
            for cid in [k for k, v in list(nodes.items()) if v.get("parent") == nid]:
                _delete_subtree(cid)
            nodes.pop(nid, None)

        def _item_json(item: dict[str, Any]) -> dict[str, Any]:
            out: dict[str, Any] = {"id": item["id"], "name": item["name"], "mimeType": item["mimeType"]}
            if "content" in item:
                out["size"] = str(len(item["content"]))
                if item["name"] not in hooks.get("omit_sha_for", set()):
                    out["sha256Checksum"] = _sha(item["content"])
            if item["id"] == "f_ptr":
                out["version"] = str(hooks["ptr_etag_seq"])
                out["headRevisionId"] = f"head_{hooks['ptr_etag_seq']}"
            return out

        def _handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if request.method == "GET" and path.endswith("/drive/v3/files"):
                q = request.url.params.get("q", "")
                matched = []
                for item in nodes.values():
                    if "'root' in parents" in q and item["parent"] != "root":
                        continue
                    if "' in parents" in q and "'root' in parents" not in q:
                        parent_id = q.split("' in parents")[0].rsplit("'", 1)[-1]
                        if item["parent"] != parent_id:
                            continue
                    if "name = '" in q:
                        want_name = q.split("name = '", 1)[1].split("'", 1)[0]
                        if item["name"] != want_name:
                            continue
                    if f"mimeType = '{FOLDER_MIME}'" in q and item["mimeType"] != FOLDER_MIME:
                        continue
                    if f"mimeType != '{FOLDER_MIME}'" in q and item["mimeType"] == FOLDER_MIME:
                        continue
                    matched.append(_item_json(item))
                return httpx.Response(200, json={"files": matched})
            if request.method == "GET" and "/drive/v3/files/" in path:
                fid = path.rsplit("/", 1)[-1]
                if request.url.params.get("alt") == "media":
                    if fid == "f_ptr" and hooks.get("fail_confirm_read_503") and hooks.get("ptr_patched"):
                        return httpx.Response(503, json={"error": "transient"})
                    return httpx.Response(200, content=nodes[fid]["content"])
                resp_headers = {"ETag": f'"etag-{hooks["ptr_etag_seq"]}"'} if (fid == "f_ptr" and hooks.get("enable_etag")) else {}
                return httpx.Response(200, json=_item_json(nodes[fid]), headers=resp_headers)
            if request.method == "POST" and path.endswith("/copy"):
                src_id = path.rsplit("/", 2)[-2]
                body = json.loads(request.content.decode("utf-8"))
                hooks["seq"] += 1
                new_id = f"copy_{hooks['seq']}"
                src = nodes[src_id]
                nodes[new_id] = {
                    "id": new_id,
                    "name": body["name"],
                    "parent": body["parents"][0],
                    "mimeType": src["mimeType"],
                    "content": bytes(src["content"]),
                }
                mutations.append(("COPY", new_id))
                return httpx.Response(200, json=_item_json(nodes[new_id]))
            if request.method == "POST" and path.endswith("/drive/v3/files"):
                body = json.loads(request.content.decode("utf-8"))
                hooks["seq"] += 1
                new_id = f"node_{hooks['seq']}"
                nodes[new_id] = {
                    "id": new_id,
                    "name": body["name"],
                    "parent": body["parents"][0],
                    "mimeType": body["mimeType"],
                    **({} if body["mimeType"] == FOLDER_MIME else {"content": b""}),
                }
                mutations.append(("CREATE", new_id))
                return httpx.Response(200, json=_item_json(nodes[new_id]))
            if request.method == "PATCH" and "/upload/drive/v3/files/" in path:
                fid = path.rsplit("/", 1)[-1]
                if hooks.get("fail_patch_target") == "any_manifest" and nodes[fid]["name"] == ".cws_manifest.json":
                    return httpx.Response(403, json={"error": "forbidden"})
                if hooks.get("fail_patch_target") == "ptr" and fid == "f_ptr":
                    return httpx.Response(403, json={"error": "forbidden"})
                if hooks.get("swap_ptr_before_cas") and nodes[fid]["name"] == ".cws_manifest.json":
                    nodes["f_ptr"]["content"] = json.dumps({"revision_id": "rev_sibling"}).encode("utf-8")
                    hooks["ptr_etag_seq"] += 1
                if fid == "f_ptr":
                    if hooks.get("swap_ptr_between_get_and_patch"):
                        # Simulate sibling publication landing RIGHT between final GET and PATCH!
                        nodes["f_ptr"]["content"] = json.dumps({"revision_id": "rev_sibling"}).encode("utf-8")
                        hooks["ptr_etag_seq"] += 1
                    if_match = request.headers.get("If-Match")
                    cur_etag = f'"etag-{hooks["ptr_etag_seq"]}"'
                    if if_match and if_match != cur_etag:
                        return httpx.Response(412, json={"error": "precondition failed"})
                    hooks["ptr_etag_seq"] += 1
                    hooks["ptr_patched"] = True
                mutations.append(("PATCH", fid))
                nodes[fid]["content"] = request.content
                return httpx.Response(200, json=_item_json(nodes[fid]))
            if request.method == "DELETE" and "/drive/v3/files/" in path:
                fid = path.rsplit("/", 1)[-1]
                mutations.append(("DELETE", fid))
                _delete_subtree(fid)
                return httpx.Response(204)
            return httpx.Response(404)

        return httpx.MockTransport(_handler)

    allow = [
        "model_index.json",
        "unet/config.json",
        "unet/*.fp16*.safetensors",
        "unet/*.fp16*.json",
        "vae/config.json",
        "vae/*.fp16*.safetensors",
        "vae/*.fp16*.json",
    ]
    ignore = ["*.onnx", "*.onnx_data", "*.msgpack"]

    # Round 2 Blocker (single-writer): pointer PATCH succeeds, confirmation GET returns 503 -> MUST NOT delete new rev!
    nodes, mutations, hooks = _make_drive()
    hooks["fail_confirm_read_503"] = True
    with pytest.raises(httpx.HTTPStatusError):
        prune_drive_model_via_api(
            "tok", "colab-studio", "sdxl-base", allow_patterns=allow, ignore_patterns=ignore, exclusive_writer=True, transport=_make_transport(nodes, mutations, hooks)
        )
    published_rev = json.loads(nodes["f_ptr"]["content"].decode("utf-8"))["revision_id"]
    assert published_rev != "rev_active"
    live_rev_names = {v["name"] for v in nodes.values() if v.get("parent") == "dir_revs"}
    assert published_rev in live_rev_names  # new published revision preserved, current.json does NOT dangle!
    assert "rev_active" in live_rev_names

    # Round 2 Blocker (concurrent writer): without ETag & without exclusive_writer -> refuses unguarded swap!
    nodes, mutations, hooks = _make_drive()
    hooks["enable_etag"] = False
    with pytest.raises(RuntimeError, match="ETag"):
        prune_drive_model_via_api(
            "tok", "colab-studio", "sdxl-base", allow_patterns=allow, ignore_patterns=ignore, exclusive_writer=False, transport=_make_transport(nodes, mutations, hooks)
        )
    assert mutations == []

    # Round 2 Blocker (concurrent writer with ETag): sibling publishes between GET & PATCH -> 412 prevents overwrite!
    nodes, mutations, hooks = _make_drive()
    hooks["swap_ptr_between_get_and_patch"] = True
    with pytest.raises(httpx.HTTPStatusError):
        prune_drive_model_via_api(
            "tok", "colab-studio", "sdxl-base", allow_patterns=allow, ignore_patterns=ignore, exclusive_writer=False, transport=_make_transport(nodes, mutations, hooks)
        )
    assert json.loads(nodes["f_ptr"]["content"].decode("utf-8"))["revision_id"] == "rev_sibling"

    # Round 2 High #5: Drive omits sha256Checksum AND manifest has wrong 64-hex digest -> caught via direct hash!
    nodes, mutations, hooks = _make_drive()
    hooks["omit_sha_for"] = {"diffusion_pytorch_model.fp16.safetensors"}
    mf_wrong_sha = json.loads(nodes["f_mf"]["content"].decode("utf-8"))
    mf_wrong_sha["files"]["unet/diffusion_pytorch_model.fp16.safetensors"]["sha256"] = "0" * 64
    nodes["f_mf"]["content"] = json.dumps(mf_wrong_sha).encode("utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 校验失败"):
        prune_drive_model_via_api(
            "tok", "colab-studio", "sdxl-base", allow_patterns=allow, ignore_patterns=ignore, exclusive_writer=True, transport=_make_transport(nodes, mutations, hooks)
        )
    assert mutations == []

    # Round 2 High #6: Sharded UNet with `diffusion_pytorch_model.safetensors.index.fp16.json`
    # -> dropping the index OR dropping one shard referenced in weight_map MUST abort before mutation!
    nodes, mutations, hooks = _make_drive()
    shard1 = b"shard-1-data"
    shard2 = b"shard-2-data"
    idx_fp16 = json.dumps(
        {
            "weight_map": {
                "a": "diffusion_pytorch_model.fp16-00001-of-00002.safetensors",
                "b": "diffusion_pytorch_model.fp16-00002-of-00002.safetensors",
            }
        }
    ).encode("utf-8")
    nodes.pop("f_unet_fp16")
    nodes["f_s1"] = {"id": "f_s1", "name": "diffusion_pytorch_model.fp16-00001-of-00002.safetensors", "parent": "dir_unet", "mimeType": "application/octet-stream", "content": shard1}
    nodes["f_s2"] = {"id": "f_s2", "name": "diffusion_pytorch_model.fp16-00002-of-00002.safetensors", "parent": "dir_unet", "mimeType": "application/octet-stream", "content": shard2}
    nodes["f_sidx"] = {"id": "f_sidx", "name": "diffusion_pytorch_model.safetensors.index.fp16.json", "parent": "dir_unet", "mimeType": "application/json", "content": idx_fp16}
    mf_sh = json.loads(nodes["f_mf"]["content"].decode("utf-8"))
    mf_sh["files"].pop("unet/diffusion_pytorch_model.fp16.safetensors")
    mf_sh["files"]["unet/diffusion_pytorch_model.fp16-00001-of-00002.safetensors"] = {"size": len(shard1), "sha256": _sha(shard1)}
    mf_sh["files"]["unet/diffusion_pytorch_model.fp16-00002-of-00002.safetensors"] = {"size": len(shard2), "sha256": _sha(shard2)}
    mf_sh["files"]["unet/diffusion_pytorch_model.safetensors.index.fp16.json"] = {"size": len(idx_fp16), "sha256": _sha(idx_fp16)}
    nodes["f_mf"]["content"] = json.dumps(mf_sh).encode("utf-8")
    # Bad filter omitting index.fp16.json -> refused!
    with pytest.raises(RuntimeError, match="分片索引文件"):
        prune_drive_model_via_api(
            "tok",
            "colab-studio",
            "sdxl-base",
            allow_patterns=["model_index.json", "unet/config.json", "unet/*.fp16*.safetensors", "vae/config.json", "vae/*.fp16*.safetensors"],
            ignore_patterns=ignore,
            exclusive_writer=True,
            transport=_make_transport(nodes, mutations, hooks),
        )
    assert mutations == []
    # Bad filter keeping index.fp16.json + shard 1 but dropping shard 2 -> refused via weight_map check!
    with pytest.raises(RuntimeError, match="引用的分片文件被过滤排除"):
        prune_drive_model_via_api(
            "tok",
            "colab-studio",
            "sdxl-base",
            allow_patterns=["model_index.json", "unet/config.json", "unet/*00001*.safetensors", "unet/*.fp16*.json", "vae/config.json", "vae/*.fp16*.safetensors"],
            ignore_patterns=ignore,
            exclusive_writer=True,
            transport=_make_transport(nodes, mutations, hooks),
        )
    assert mutations == []

    # Round 3 High #4: Suffix-FP16 shards (`model-00001-of-00002.fp16.safetensors`) with dropped index -> refused via weight_map!
    nodes, mutations, hooks = _make_drive()
    s_idx = json.dumps(
        {
            "weight_map": {
                "a": "model-00001-of-00002.fp16.safetensors",
                "b": "model-00002-of-00002.fp16.safetensors",
            }
        }
    ).encode("utf-8")
    nodes.pop("f_unet_fp16")
    nodes["f_sf1"] = {"id": "f_sf1", "name": "model-00001-of-00002.fp16.safetensors", "parent": "dir_unet", "mimeType": "application/octet-stream", "content": shard1}
    nodes["f_sf2"] = {"id": "f_sf2", "name": "model-00002-of-00002.fp16.safetensors", "parent": "dir_unet", "mimeType": "application/octet-stream", "content": shard2}
    nodes["f_sfidx"] = {"id": "f_sfidx", "name": "model.safetensors.index.fp16.json", "parent": "dir_unet", "mimeType": "application/json", "content": s_idx}
    mf_sf = json.loads(nodes["f_mf"]["content"].decode("utf-8"))
    mf_sf["files"].pop("unet/diffusion_pytorch_model.fp16.safetensors")
    mf_sf["files"]["unet/model-00001-of-00002.fp16.safetensors"] = {"size": len(shard1), "sha256": _sha(shard1)}
    mf_sf["files"]["unet/model-00002-of-00002.fp16.safetensors"] = {"size": len(shard2), "sha256": _sha(shard2)}
    mf_sf["files"]["unet/model.safetensors.index.fp16.json"] = {"size": len(s_idx), "sha256": _sha(s_idx)}
    nodes["f_mf"]["content"] = json.dumps(mf_sf).encode("utf-8")
    with pytest.raises(RuntimeError, match="分片索引文件"):
        prune_drive_model_via_api(
            "tok",
            "colab-studio",
            "sdxl-base",
            allow_patterns=["model_index.json", "unet/config.json", "unet/*.fp16.safetensors", "vae/config.json", "vae/*.fp16*.safetensors"],
            ignore_patterns=ignore,
            exclusive_writer=True,
            transport=_make_transport(nodes, mutations, hooks),
        )
    assert mutations == []

    # Round 3 High #3: Declared CLIPTokenizer losing vocab.json / merges.txt -> refused before any mutation!
    nodes, mutations, hooks = _make_drive()
    tok_idx_bytes = json.dumps(
        {
            "_class_name": "StableDiffusionXLPipeline",
            "unet": ["diffusers", "UNet2DConditionModel"],
            "vae": ["diffusers", "AutoencoderKL"],
            "tokenizer": ["transformers", "CLIPTokenizer"],
        }
    ).encode("utf-8")
    tok_cfg_b = b'{"model_max_length":77}'
    tok_vocab_b = b'{"a":0}'
    tok_merges_b = b"a b\n"
    nodes["f_idx"]["content"] = tok_idx_bytes
    nodes["dir_tok"] = {"id": "dir_tok", "name": "tokenizer", "parent": "dir_rev_active", "mimeType": FOLDER_MIME}
    nodes["f_tok_cfg"] = {"id": "f_tok_cfg", "name": "tokenizer_config.json", "parent": "dir_tok", "mimeType": "application/json", "content": tok_cfg_b}
    nodes["f_tok_vocab"] = {"id": "f_tok_vocab", "name": "vocab.json", "parent": "dir_tok", "mimeType": "application/json", "content": tok_vocab_b}
    nodes["f_tok_merges"] = {"id": "f_tok_merges", "name": "merges.txt", "parent": "dir_tok", "mimeType": "text/plain", "content": tok_merges_b}
    mf_tok = json.loads(nodes["f_mf"]["content"].decode("utf-8"))
    mf_tok["files"]["model_index.json"] = {"size": len(tok_idx_bytes), "sha256": _sha(tok_idx_bytes)}
    mf_tok["files"]["tokenizer/tokenizer_config.json"] = {"size": len(tok_cfg_b), "sha256": _sha(tok_cfg_b)}
    mf_tok["files"]["tokenizer/vocab.json"] = {"size": len(tok_vocab_b), "sha256": _sha(tok_vocab_b)}
    mf_tok["files"]["tokenizer/merges.txt"] = {"size": len(tok_merges_b), "sha256": _sha(tok_merges_b)}
    nodes["f_mf"]["content"] = json.dumps(mf_tok).encode("utf-8")
    with pytest.raises(RuntimeError, match="组件必需文件"):
        prune_drive_model_via_api(
            "tok",
            "colab-studio",
            "sdxl-base",
            allow_patterns=[*allow, "tokenizer/tokenizer_config.json"],
            ignore_patterns=ignore,
            exclusive_writer=True,
            transport=_make_transport(nodes, mutations, hooks),
        )
    assert mutations == []

    # Round 4 P1 #2: Flat Transformers cache (config.json + model.safetensors) MUST refuse pruning away its only weights!
    flat_cfg_b = b'{"architectures":["Qwen2ForCausalLM"]}'
    flat_wt_b = b"qwen-weights"
    flat_nodes: dict[str, dict[str, Any]] = {
        "root_studio": {"id": "root_studio", "name": "colab-studio", "parent": "root", "mimeType": FOLDER_MIME},
        "dir_models": {"id": "dir_models", "name": "models", "parent": "root_studio", "mimeType": FOLDER_MIME},
        "dir_qwen": {"id": "dir_qwen", "name": "qwen2.5-7b", "parent": "dir_models", "mimeType": FOLDER_MIME},
        "f_ptr": {
            "id": "f_ptr",
            "name": "current.json",
            "parent": "dir_qwen",
            "mimeType": "application/json",
            "content": json.dumps({"revision_id": "rev_1", "repo_id": "Qwen/Qwen2.5-7B-Instruct"}).encode("utf-8"),
        },
        "dir_revs": {"id": "dir_revs", "name": "revisions", "parent": "dir_qwen", "mimeType": FOLDER_MIME},
        "dir_rev_1": {"id": "dir_rev_1", "name": "rev_1", "parent": "dir_revs", "mimeType": FOLDER_MIME},
        "f_cfg": {"id": "f_cfg", "name": "config.json", "parent": "dir_rev_1", "mimeType": "application/json", "content": flat_cfg_b},
        "f_wt": {"id": "f_wt", "name": "model.safetensors", "parent": "dir_rev_1", "mimeType": "application/octet-stream", "content": flat_wt_b},
        "f_mf": {
            "id": "f_mf",
            "name": ".cws_manifest.json",
            "parent": "dir_rev_1",
            "mimeType": "application/json",
            "content": json.dumps(
                {
                    "revision_id": "rev_1",
                    "model_key": "qwen2.5-7b",
                    "repo_id": "Qwen/Qwen2.5-7B-Instruct",
                    "revision": "main",
                    "files": {
                        "config.json": {"size": len(flat_cfg_b), "sha256": _sha(flat_cfg_b)},
                        "model.safetensors": {"size": len(flat_wt_b), "sha256": _sha(flat_wt_b)},
                    },
                }
            ).encode("utf-8"),
        },
    }
    flat_mutations: list[tuple[str, str]] = []
    flat_hooks: dict[str, Any] = {"seq": 0, "ptr_etag_seq": 1, "enable_etag": True, "omit_sha_for": set()}
    with pytest.raises(RuntimeError, match="不包含任何可加载模型权重文件"):
        prune_drive_model_via_api(
            "tok",
            "colab-studio",
            "qwen2.5-7b",
            allow_patterns=["config.json"],
            ignore_patterns=ignore,
            runtime="transformers",
            exclusive_writer=True,
            transport=_make_transport(flat_nodes, flat_mutations, flat_hooks),
        )
    assert flat_mutations == []

    # Round 5 P1 #1: Transformers prune keeping config.json + optimizer.pt while deleting model.safetensors -> REFUSED!
    opt_b = b"optimizer-state"
    flat_nodes["f_opt"] = {"id": "f_opt", "name": "optimizer.pt", "parent": "dir_rev_1", "mimeType": "application/octet-stream", "content": opt_b}
    flat_mf_opt = json.loads(flat_nodes["f_mf"]["content"].decode("utf-8"))
    flat_mf_opt["files"]["optimizer.pt"] = {"size": len(opt_b), "sha256": _sha(opt_b)}
    flat_nodes["f_mf"]["content"] = json.dumps(flat_mf_opt).encode("utf-8")
    with pytest.raises(RuntimeError, match="不包含任何可加载模型权重文件"):
        prune_drive_model_via_api(
            "tok",
            "colab-studio",
            "qwen2.5-7b",
            allow_patterns=["config.json", "optimizer.pt"],
            ignore_patterns=ignore,
            runtime="transformers",
            exclusive_writer=True,
            transport=_make_transport(flat_nodes, flat_mutations, flat_hooks),
        )
    assert flat_mutations == []

    # Round 5 P1 #3: Direct API caller omitting `required_paths` still CANNOT discard an existing `model_index.json`!
    nodes, mutations, hooks = _make_drive()
    with pytest.raises(RuntimeError, match="model_index.json"):
        prune_drive_model_via_api(
            "tok",
            "colab-studio",
            "sdxl-base",
            allow_patterns=["unet/config.json", "unet/*.fp16*.safetensors", "vae/config.json", "vae/*.fp16*.safetensors"],
            ignore_patterns=ignore,
            exclusive_writer=True,
            transport=_make_transport(nodes, mutations, hooks),
        )
    assert mutations == []

    # Round 5 P2 #5: Valid llama_cpp GGUF prune dropping root config.json & unused quant succeeds cleanly!
    gguf_q4_b = b"q4-gguf-bytes"
    gguf_q8_b = b"q8-gguf-bytes"
    gguf_nodes: dict[str, dict[str, Any]] = {
        "root_studio": {"id": "root_studio", "name": "colab-studio", "parent": "root", "mimeType": FOLDER_MIME},
        "dir_models": {"id": "dir_models", "name": "models", "parent": "root_studio", "mimeType": FOLDER_MIME},
        "dir_gguf": {"id": "dir_gguf", "name": "my-gguf", "parent": "dir_models", "mimeType": FOLDER_MIME},
        "f_ptr": {
            "id": "f_ptr",
            "name": "current.json",
            "parent": "dir_gguf",
            "mimeType": "application/json",
            "content": json.dumps({"revision_id": "rev_1", "repo_id": "org/my-gguf"}).encode("utf-8"),
        },
        "dir_revs": {"id": "dir_revs", "name": "revisions", "parent": "dir_gguf", "mimeType": FOLDER_MIME},
        "dir_rev_1": {"id": "dir_rev_1", "name": "rev_1", "parent": "dir_revs", "mimeType": FOLDER_MIME},
        "f_cfg": {"id": "f_cfg", "name": "config.json", "parent": "dir_rev_1", "mimeType": "application/json", "content": flat_cfg_b},
        "f_q4": {"id": "f_q4", "name": "model-Q4_K_M.gguf", "parent": "dir_rev_1", "mimeType": "application/octet-stream", "content": gguf_q4_b},
        "f_q8": {"id": "f_q8", "name": "model-Q8_0.gguf", "parent": "dir_rev_1", "mimeType": "application/octet-stream", "content": gguf_q8_b},
        "f_mf": {
            "id": "f_mf",
            "name": ".cws_manifest.json",
            "parent": "dir_rev_1",
            "mimeType": "application/json",
            "content": json.dumps(
                {
                    "revision_id": "rev_1",
                    "model_key": "my-gguf",
                    "repo_id": "org/my-gguf",
                    "revision": "main",
                    "files": {
                        "config.json": {"size": len(flat_cfg_b), "sha256": _sha(flat_cfg_b)},
                        "model-Q4_K_M.gguf": {"size": len(gguf_q4_b), "sha256": _sha(gguf_q4_b)},
                        "model-Q8_0.gguf": {"size": len(gguf_q8_b), "sha256": _sha(gguf_q8_b)},
                    },
                }
            ).encode("utf-8"),
        },
    }
    gguf_muts: list[tuple[str, str]] = []
    gguf_hooks: dict[str, Any] = {"seq": 0, "ptr_etag_seq": 1, "enable_etag": True, "omit_sha_for": set()}
    gguf_res = prune_drive_model_via_api(
        "tok",
        "colab-studio",
        "my-gguf",
        allow_patterns=["model-Q4_K_M.gguf"],
        ignore_patterns=ignore,
        runtime="llama_cpp",
        required_weight_exts=(".gguf",),
        exclusive_writer=True,
        delete_old_revision=True,
        transport=_make_transport(gguf_nodes, gguf_muts, gguf_hooks),
    )
    assert gguf_res["ok"] is True and gguf_res["changed"] is True and gguf_res["after_file_count"] == 1
    assert gguf_res["old_revision_deleted"] is True

    # Blocker 1a: Incomplete manifest missing a wanted live FP16 file -> REFUSED before any mutation!
    nodes, mutations, hooks = _make_drive()
    mf_bad = json.loads(nodes["f_mf"]["content"].decode("utf-8"))
    mf_bad["files"].pop("unet/diffusion_pytorch_model.fp16.safetensors")
    nodes["f_mf"]["content"] = json.dumps(mf_bad).encode("utf-8")
    with pytest.raises(RuntimeError, match="未被 .cws_manifest.json 记录"):
        prune_drive_model_via_api("tok", "colab-studio", "sdxl-base", allow_patterns=allow, ignore_patterns=ignore, exclusive_writer=True, transport=_make_transport(nodes, mutations, hooks))
    assert mutations == [] and "f_unet_fp16" in nodes

    # Blocker 1b: Filter dropping all weights of a model_index component -> REFUSED before any mutation!
    nodes, mutations, hooks = _make_drive()
    with pytest.raises(RuntimeError, match="过滤后无任何可加载权重文件"):
        prune_drive_model_via_api(
            "tok",
            "colab-studio",
            "sdxl-base",
            allow_patterns=["model_index.json", "unet/config.json", "vae/config.json", "vae/*.fp16*.safetensors"],
            ignore_patterns=ignore,
            exclusive_writer=True,
            transport=_make_transport(nodes, mutations, hooks),
        )
    assert mutations == []

    # Blocker 2: Manifest PATCH 403 -> rolls back new revision, leaves old active revision 100% intact!
    nodes, mutations, hooks = _make_drive()
    hooks["fail_patch_target"] = "any_manifest"
    with pytest.raises(httpx.HTTPStatusError):
        prune_drive_model_via_api("tok", "colab-studio", "sdxl-base", allow_patterns=allow, ignore_patterns=ignore, exclusive_writer=True, transport=_make_transport(nodes, mutations, hooks))
    assert json.loads(nodes["f_ptr"]["content"].decode("utf-8"))["revision_id"] == "rev_active"
    assert "dir_rev_active" in nodes and "f_unet_fp16" in nodes
    rev_names = sorted(v["name"] for v in nodes.values() if v.get("parent") == "dir_revs")
    assert rev_names == ["rev_active", "rev_sibling"]

    # Blocker 3: Concurrent download swaps current.json before CAS -> aborts & preserves concurrent revision!
    nodes, mutations, hooks = _make_drive()
    hooks["swap_ptr_before_cas"] = True
    with pytest.raises(RuntimeError, match="保护并发下载"):
        prune_drive_model_via_api("tok", "colab-studio", "sdxl-base", allow_patterns=allow, ignore_patterns=ignore, exclusive_writer=True, transport=_make_transport(nodes, mutations, hooks))
    assert json.loads(nodes["f_ptr"]["content"].decode("utf-8"))["revision_id"] == "rev_sibling"
    assert "dir_rev_sibling" in nodes and "dir_rev_active" in nodes

    # High 4: Duplicate component folder with disjoint files -> REFUSED before any mutation!
    nodes, mutations, hooks = _make_drive()
    nodes["dir_unet_dup"] = {"id": "dir_unet_dup", "name": "unet", "parent": "dir_rev_active", "mimeType": FOLDER_MIME}
    nodes["f_unet_extra"] = {"id": "f_unet_extra", "name": "extra.bin", "parent": "dir_unet_dup", "mimeType": "application/octet-stream", "content": b"x"}
    with pytest.raises(RuntimeError, match="保留目录在 Drive 中数量异常"):
        prune_drive_model_via_api("tok", "colab-studio", "sdxl-base", allow_patterns=allow, ignore_patterns=ignore, exclusive_writer=True, transport=_make_transport(nodes, mutations, hooks))
    assert mutations == []

    # High 5: Missing / invalid sha256 in manifest -> REFUSED before any mutation!
    nodes, mutations, hooks = _make_drive()
    mf_nosh = json.loads(nodes["f_mf"]["content"].decode("utf-8"))
    mf_nosh["files"]["unet/diffusion_pytorch_model.fp16.safetensors"].pop("sha256")
    nodes["f_mf"]["content"] = json.dumps(mf_nosh).encode("utf-8")
    with pytest.raises(RuntimeError, match="SHA-256"):
        prune_drive_model_via_api("tok", "colab-studio", "sdxl-base", allow_patterns=allow, ignore_patterns=ignore, exclusive_writer=True, transport=_make_transport(nodes, mutations, hooks))
    assert mutations == []

    # Happy path: dry-run -> atomic copy-swap -> real `drive_sync.cmd_stage` verification -> idempotent no-op!
    nodes, mutations, hooks = _make_drive()
    transport = _make_transport(nodes, mutations, hooks)
    dry = prune_drive_model_via_api(
        "tok",
        "colab-studio",
        "sdxl-base",
        allow_patterns=allow,
        ignore_patterns=ignore,
        expected_repo="stabilityai/stable-diffusion-xl-base-1.0",
        required_paths=("model_index.json",),
        dry_run=True,
        transport=transport,
    )
    assert dry["ok"] is True and dry["changed"] is True and mutations == []
    assert dry["after_file_count"] == 5

    live = prune_drive_model_via_api(
        "tok",
        "colab-studio",
        "sdxl-base",
        allow_patterns=allow,
        ignore_patterns=ignore,
        expected_repo="stabilityai/stable-diffusion-xl-base-1.0",
        required_paths=("model_index.json",),
        exclusive_writer=True,
        delete_old_revision=True,
        dry_run=False,
        transport=transport,
    )
    assert live["ok"] is True and live["changed"] is True
    assert live["old_revision_deleted"] is True
    assert live["new_revision_id"] != "rev_active"
    assert "dir_rev_active" not in nodes
    assert "dir_rev_sibling" in nodes

    # Materialize virtual Drive model directory to disk and run REAL `remote/drive_sync.py::cmd_stage`!
    drive_disk = tmp_path / "drive" / "models" / "sdxl-base"
    nvme_disk = tmp_path / "nvme" / "models" / "sdxl-base"

    def _materialize(folder_id: str, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for item in nodes.values():
            if item.get("parent") != folder_id:
                continue
            if item["mimeType"] == FOLDER_MIME:
                _materialize(item["id"], out_dir / item["name"])
            else:
                (out_dir / item["name"]).write_bytes(item["content"])

    _materialize("dir_sdxl", drive_disk)
    drive_sync.cmd_stage(
        argparse.Namespace(
            src=str(drive_disk),
            dst=str(nvme_disk),
            allowed_src_root=str(tmp_path / "drive" / "models"),
            allowed_dst_root=str(tmp_path / "nvme" / "models"),
            expected_repo="stabilityai/stable-diffusion-xl-base-1.0",
            expected_revision="main",
            workers=2,
        )
    )
    stage_out = capsys.readouterr()
    stage_json = extract_cws_json(stage_out.out, stage_out.err)
    assert stage_json["ok"] is True
    assert stage_json["copied_files"] == 5
    assert (nvme_disk / "unet" / "diffusion_pytorch_model.fp16.safetensors").read_bytes() == unet_fp16_bytes

    # Second prune call is a clean no-op with zero mutations!
    mutations.clear()
    second = prune_drive_model_via_api(
        "tok",
        "colab-studio",
        "sdxl-base",
        allow_patterns=allow,
        ignore_patterns=ignore,
        expected_repo="stabilityai/stable-diffusion-xl-base-1.0",
        required_paths=("model_index.json",),
        exclusive_writer=True,
        delete_old_revision=True,
        dry_run=False,
        transport=transport,
    )
    assert second["changed"] is False
    assert mutations == []


def test_workstation_prune_blocks_while_any_colab_session_active_and_stage_restarts_on_pointer_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import argparse
    import hashlib
    import shutil

    from colab_studio.prepare import extract_cws_json
    from remote import drive_sync

    # 1) WorkstationManager.prune_drive_model refuses live prune while ANY Colab VM session is active
    models_file = tmp_path / "models.yaml"
    models_file.write_text((REPO_ROOT / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    cfg = load_settings(models_file=models_file, state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    reg = ModelRegistry(models_file)
    cli = FakeColabClient()
    cli.sessions_map["gpu-l4"] = SessionInfo(name="gpu-l4", exists=True, endpoint="ep-l4", hardware="L4", variant="GPU")
    ws = WorkstationManager(cfg, reg, cli, BillingMeter(cfg.state_dir), FakeTunnelManager())
    with pytest.raises(ColabCLIError, match="请先停止所有运行中的 Colab 机器"):
        ws.prune_drive_model("sdxl-base", dry_run=False, confirm_exclusive_writer=True)

    # 1b) Round 3 Blocker #1: Without confirm_exclusive_writer=True, no-ETag live prune is refused even with 0 sessions
    cli.sessions_map.clear()
    monkeypatch.setattr(cli, "drive_access_token", lambda: "tok", raising=False)
    seen_excl: list[bool] = []

    def _fake_prune_api(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        seen_excl.append(bool(kwargs.get("exclusive_writer")))
        if not kwargs.get("exclusive_writer"):
            raise RuntimeError("服务端未提供 current.json ETag")
        return {"ok": True, "changed": False}

    monkeypatch.setattr("colab_studio.prepare.prune_drive_model_via_api", _fake_prune_api)
    with pytest.raises(ColabCLIError, match="ETag"):
        ws.prune_drive_model("sdxl-base", dry_run=False)
    assert seen_excl == [False]

    # 2) Round 2+3 High #2: cmd_stage restarts cleanly BOTH when old rev vanishes during copy AND during resolve_active_revision_dir!
    drive_base = tmp_path / "drive2" / "models" / "demo"
    rev_old = drive_base / "revisions" / "rev_old"
    rev_new = drive_base / "revisions" / "rev_new"
    rev_old.mkdir(parents=True)
    rev_new.mkdir(parents=True)
    payload = b"clean-weights"
    digest = hashlib.sha256(payload).hexdigest()
    for rdir, rid in ((rev_old, "rev_old"), (rev_new, "rev_new")):
        (rdir / "w.safetensors").write_bytes(payload)
        (rdir / drive_sync.MANIFEST_NAME).write_text(
            json.dumps({"revision_id": rid, "repo_id": "org/demo", "revision": "main", "files": {"w.safetensors": {"size": len(payload), "sha256": digest}}}),
            encoding="utf-8",
        )
    (drive_base / drive_sync.CURRENT_PTR_NAME).write_text(json.dumps({"revision_id": "rev_old"}), encoding="utf-8")

    orig_resolve = drive_sync.resolve_active_revision_dir
    resolve_state = {"calls": 0}

    def _vanish_during_resolve(base: Path) -> tuple[Path, dict[str, Any]]:
        resolve_state["calls"] += 1
        if resolve_state["calls"] == 1:
            # Simulate rev_old disappearing right during initial resolution as current.json advances to rev_new!
            (drive_base / drive_sync.CURRENT_PTR_NAME).write_text(json.dumps({"revision_id": "rev_new"}), encoding="utf-8")
            shutil.rmtree(rev_old)
            raise RuntimeError("指针指向的版本目录不存在或越界")
        return orig_resolve(base)

    monkeypatch.setattr(drive_sync, "resolve_active_revision_dir", _vanish_during_resolve)
    nvme_dst = tmp_path / "nvme2" / "models" / "demo"
    drive_sync.cmd_stage(
        argparse.Namespace(
            src=str(drive_base),
            dst=str(nvme_dst),
            allowed_src_root=str(tmp_path / "drive2" / "models"),
            allowed_dst_root=str(tmp_path / "nvme2" / "models"),
            expected_repo="org/demo",
            expected_revision="main",
            workers=1,
        )
    )
    out = capsys.readouterr()
    res = extract_cws_json(out.out, out.err)
    assert res["ok"] is True
    assert resolve_state["calls"] == 2
    assert res["src"] == str(rev_new.resolve())
    assert (nvme_dst / "w.safetensors").read_bytes() == payload
