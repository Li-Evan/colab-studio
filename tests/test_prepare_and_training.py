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
