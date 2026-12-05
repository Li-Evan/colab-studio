import asyncio
import base64
import io
import json
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import _resolve_remote_url, create_app


def make_png_base64(width: int = 32, height: int = 32) -> str:
    img = Image.new("RGB", (width, height), color=(64, 128, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_index_serves_html(tmp_path: Path) -> None:
    app = create_app(output_dir=tmp_path)
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "Colab Image Studio" in resp.text


def test_remote_url_derives_from_remote_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REMOTE_URL", raising=False)
    monkeypatch.setenv("REMOTE_PORT", "9123")
    assert _resolve_remote_url(None) == "http://127.0.0.1:9123"


def test_health_ready_disconnected_and_malformed(tmp_path: Path) -> None:
    def ready_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health"
        return httpx.Response(
            200,
            json={
                "status": "ready",
                "model": "purplesmartai/pony-v7-base",
                "gpu": "NVIDIA L4",
                "vram_gb": 22.5,
                "busy": False,
            },
        )

    app_ready = create_app(output_dir=tmp_path, transport=httpx.MockTransport(ready_handler))
    with TestClient(app_ready) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ready"
        assert data["gpu"] == "NVIDIA L4"
        assert data["busy"] is False

    def down_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    app_down = create_app(output_dir=tmp_path, transport=httpx.MockTransport(down_handler))
    with TestClient(app_down) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "disconnected"
        assert "make tunnel" in data["detail"]

    for bad_payload in (
        ["not", "a", "dict"],
        {"status": "ready", "busy": "false"},
        {"status": "weird_status"},
        {"status": "ready", "vram_gb": "24GB"},
    ):
        app_bad = create_app(
            output_dir=tmp_path,
            transport=httpx.MockTransport(lambda _, p=bad_payload: httpx.Response(200, json=p)),
        )
        with TestClient(app_bad) as client:
            resp = client.get("/api/health")
            assert resp.status_code == 200
            assert resp.json()["status"] == "error"


def test_generate_saves_image_and_history(tmp_path: Path) -> None:
    png_b64 = make_png_base64()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/generate"
        body = json.loads(request.content.decode("utf-8"))
        assert body["prompt"] == "score_9, a red fox in neon rain"
        assert body["width"] == 1024
        return httpx.Response(
            200,
            json={
                "image_base64": png_b64,
                "seed": 123456,
                "elapsed_sec": 8.42,
                "width": 1024,
                "height": 1024,
                "steps": 30,
                "guidance_scale": 4.0,
                "model": "purplesmartai/pony-v7-base",
            },
        )

    app = create_app(output_dir=tmp_path, transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        resp = client.post(
            "/api/generate",
            json={"prompt": "score_9, a red fox in neon rain", "width": 1024, "height": 1024, "steps": 30},
        )
        assert resp.status_code == 200
        rec = resp.json()
        assert rec["seed"] == 123456
        assert rec["image_url"].startswith("/images/")
        assert Path(rec["image_file"]).exists()

        img_resp = client.get(rec["image_url"])
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/png"
        assert img_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

        hist_resp = client.get("/api/history")
        assert hist_resp.status_code == 200
        items = hist_resp.json()
        assert len(items) == 1
        assert items[0]["id"] == rec["id"]


@pytest.mark.parametrize(
    ("payload", "expected_snippet"),
    [
        (["unexpected"], "不是 JSON 对象"),
        ({"image_base64": None}, "image_base64"),
        ({"image_base64": base64.b64encode(b"hello").decode("ascii")}, "PNG"),
        ({"image_base64": base64.b64encode(b"\x89PNG\r\n\x1a\nIEND").decode("ascii")}, "PNG"),
        ({"image_base64": make_png_base64(), "seed": "<img src=x onerror=alert(1)>"}, "seed"),
        ({"image_base64": make_png_base64(), "elapsed_sec": "<script>alert(1)</script>"}, "elapsed_sec"),
        ({"image_base64": make_png_base64(), "seed": 2**32}, "seed"),
        ({"image_base64": make_png_base64(), "width": -16}, "width"),
        ({"image_base64": make_png_base64(), "height": 0}, "height"),
        ({"image_base64": make_png_base64(), "steps": 0}, "steps"),
        ({"image_base64": make_png_base64(), "guidance_scale": 99}, "guidance_scale"),
    ],
)
def test_generate_rejects_malformed_remote_payload(
    tmp_path: Path, payload: object, expected_snippet: str
) -> None:
    def bad_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    app = create_app(output_dir=tmp_path, transport=httpx.MockTransport(bad_handler))
    with TestClient(app) as client:
        resp = client.post("/api/generate", json={"prompt": "test prompt"})
        assert resp.status_code == 502
        assert expected_snippet in resp.json()["detail"]
        assert list((tmp_path / "images").glob("*.png")) == []


def test_generate_rolls_back_image_when_history_write_fails(tmp_path: Path) -> None:
    png_b64 = make_png_base64()

    def ok_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"image_base64": png_b64, "seed": 42, "elapsed_sec": 1.1, "model": "purplesmartai/pony-v7-base"},
        )

    (tmp_path / "history.jsonl").mkdir()

    app = create_app(output_dir=tmp_path, transport=httpx.MockTransport(ok_handler))
    with TestClient(app) as client:
        resp = client.post("/api/generate", json={"prompt": "test rollback"})
        assert resp.status_code == 500
        assert "已回滚本次图片" in resp.json()["detail"]
        assert list((tmp_path / "images").glob("*")) == []


def test_generate_propagates_remote_error_and_timeout(tmp_path: Path) -> None:
    def loading_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "模型仍在下载或加载中，请稍候 1-2 分钟再试"})

    app_loading = create_app(output_dir=tmp_path, transport=httpx.MockTransport(loading_handler))
    with TestClient(app_loading) as client:
        resp = client.post("/api/generate", json={"prompt": "test prompt"})
        assert resp.status_code == 503
        assert "模型仍在下载或加载中" in resp.json()["detail"]

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    app_timeout = create_app(output_dir=tmp_path, generate_timeout=15, transport=httpx.MockTransport(timeout_handler))
    with TestClient(app_timeout) as client:
        resp = client.post("/api/generate", json={"prompt": "test prompt"})
        assert resp.status_code == 504
        assert "15 秒" in resp.json()["detail"]


def test_corrupted_history_raises_500(tmp_path: Path) -> None:
    (tmp_path / "history.jsonl").write_text('{"id": "ok"}\nnot-json\n', encoding="utf-8")
    app = create_app(output_dir=tmp_path)
    with TestClient(app) as client:
        resp = client.get("/api/history")
        assert resp.status_code == 500
        assert "第 2 行" in resp.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": "test", "width": 1000, "height": 1024},
        {"prompt": "test", "seed": -1},
        {"prompt": "test", "seed": 2**32},
        {"prompt": "   "},
    ],
)
def test_validation_rejects_invalid_inputs(tmp_path: Path, body: dict) -> None:
    app = create_app(output_dir=tmp_path)
    with TestClient(app) as client:
        resp = client.post("/api/generate", json=body)
        assert resp.status_code == 422


def test_remote_server_endpoints_and_busy_429(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKIP_MODEL_LOAD", "1")
    from remote import server as remote_server

    monkeypatch.setattr(remote_server, "INSTANCE_ID", "inst-abc123")
    monkeypatch.setattr(remote_server.state, "status", "loading")
    monkeypatch.setattr(remote_server.state, "pipe", None)
    monkeypatch.setattr(remote_server.state, "error", None)
    monkeypatch.setattr(remote_server.state, "gpu_name", "unknown")
    monkeypatch.setattr(remote_server.state, "vram_gb", None)
    monkeypatch.setattr(remote_server.state, "busy", False)

    with TestClient(remote_server.app) as client:
        health_payload = client.get("/health").json()
        assert health_payload["status"] == "loading"
        assert health_payload["instance_id"] == "inst-abc123"
        assert client.post("/generate", json={"prompt": "a cat"}).status_code == 503

        monkeypatch.setattr(remote_server.state, "status", "ready")
        monkeypatch.setattr(remote_server.state, "gpu_name", "NVIDIA L4")
        monkeypatch.setattr(remote_server.state, "vram_gb", 22.5)
        monkeypatch.setattr(remote_server.state, "pipe", object())

        def fake_inference(req, seed):
            assert req.prompt == "a cat"
            assert seed == 42
            return make_png_base64(), 1.23

        monkeypatch.setattr(remote_server, "run_inference", fake_inference)

        ok_resp = client.post("/generate", json={"prompt": "a cat", "seed": 42})
        assert ok_resp.status_code == 200
        payload = ok_resp.json()
        assert payload["seed"] == 42
        assert payload["elapsed_sec"] == 1.23
        assert base64.b64decode(payload["image_base64"])[:8] == b"\x89PNG\r\n\x1a\n"

        assert client.post("/generate", json={"prompt": "a cat", "width": 777}).status_code == 422
        assert client.post("/generate", json={"prompt": "a cat", "seed": 2**32}).status_code == 422

        class LockedStub:
            def locked(self) -> bool:
                return True

        monkeypatch.setattr(remote_server.state, "lock", LockedStub())
        busy_resp = client.post("/generate", json={"prompt": "a cat"})
        assert busy_resp.status_code == 429
        assert "正在生成" in busy_resp.json()["detail"]

    assert not isinstance(remote_server.state.lock, asyncio.Lock) or not remote_server.state.lock.locked()


def _make_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def test_scripts_handle_v080_missing_session_and_both_make_override_forms(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    log_file = tmp_path / "colab_calls.log"
    fake_key = tmp_path / "id_ed25519"
    fake_key.write_text("dummy", encoding="utf-8")

    _make_executable(
        fake_bin / "colab",
        f"""#!/usr/bin/env bash
echo "$@" >> "{log_file}"
if [[ "$1" == "status" ]]; then
  echo "[colab] Session '$3' not found."
  exit 0
fi
if [[ "$1" == "sessions" ]]; then
  echo "[colab] No active sessions found on server."
  exit 0
fi
if [[ "$1" == "usage" ]]; then
  echo "Usage rate: 0.00/hr"
  exit 0
fi
if [[ "$1" == "ssh" ]]; then
  cat >/dev/null
  echo "[remote] HTTP 服务已监听（PID 123，status=loading）"
  exit 0
fi
exit 0
""",
    )

    # 1) make COLAB_SESSION=review-other up
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    res = subprocess.run(
        ["make", "COLAB_SESSION=review-other", "COLAB_GPU=L4", f"SSH_IDENTITY={fake_key}", "up"],
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    calls = log_file.read_text(encoding="utf-8")
    assert "status -s review-other" in calls
    assert "new -s review-other --gpu L4" in calls
    assert f"ssh -i {fake_key} -s review-other" in calls
    assert "-s pony-v7" not in calls

    # 2) COLAB_SESSION=env-other make stop (environment variable MUST NOT be overwritten by .env)
    log_file.write_text("", encoding="utf-8")
    env2 = env.copy()
    env2["COLAB_SESSION"] = "env-other"
    res_env_stop = subprocess.run(
        ["make", "stop"],
        cwd=str(ROOT_DIR),
        env=env2,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_env_stop.returncode == 0, res_env_stop.stderr + res_env_stop.stdout
    calls_stop = log_file.read_text(encoding="utf-8")
    assert "status -s env-other" in calls_stop
    assert "-s pony-v7" not in calls_stop

    # 3) tunnel.sh must abort if session is missing
    res_tunnel = subprocess.run(
        ["make", "COLAB_SESSION=review-other", f"SSH_IDENTITY={fake_key}", "tunnel"],
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_tunnel.returncode != 0
    assert "不存在" in res_tunnel.stderr


def test_colab_up_rejects_mismatched_gpu_hardware(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_key = tmp_path / "id_ed25519"
    fake_key.write_text("dummy", encoding="utf-8")

    _make_executable(
        fake_bin / "colab",
        """#!/usr/bin/env bash
if [[ "$1" == "status" ]]; then
  echo "[pony-v7] m-s-abc | Hardware: CPU | Shape: Standard | Variant: DEFAULT | Status: IDLE"
  exit 0
fi
exit 0
""",
    )

    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    res = subprocess.run(
        ["make", f"SSH_IDENTITY={fake_key}", "up"],
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0
    assert "不一致" in res.stderr


def test_colab_stop_verifies_target_endpoint_removal(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()

    # Case A: target endpoint lingers -> MUST fail non-zero
    _make_executable(
        fake_bin / "colab",
        """#!/usr/bin/env bash
case "$1" in
  status) echo "[pony-v7] m-s-target99 | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE" ;;
  stop) echo "[colab] Session terminated." ;;
  sessions) echo "[pony-v7] m-s-target99 | Hardware: L4 | Shape: Standard | Variant: GPU" ;;
  usage) echo "Rate: 1.71 CCU/h" ;;
esac
""",
    )
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["STOP_VERIFY_RETRIES"] = "2"
    env["STOP_VERIFY_DELAY"] = "0"
    res_linger = subprocess.run(
        ["make", "stop"], cwd=str(ROOT_DIR), env=env, capture_output=True, text=True, check=False
    )
    assert res_linger.returncode != 0
    assert "m-s-target99" in res_linger.stderr

    # Case B: target endpoint removed (even while another session is named after that endpoint) -> exits 0
    _make_executable(
        fake_bin / "colab",
        """#!/usr/bin/env bash
case "$1" in
  status) echo "[pony-v7] m-s-target99 | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE" ;;
  stop) echo "[colab] Session terminated." ;;
  sessions) echo "[m-s-target99] m-s-other11 | Hardware: T4 | Shape: Standard | Variant: GPU" ;;
  usage) echo "Rate: 1.19 CCU/h" ;;
esac
""",
    )
    res_ok = subprocess.run(
        ["make", "stop"], cwd=str(ROOT_DIR), env=env, capture_output=True, text=True, check=False
    )
    assert res_ok.returncode == 0, res_ok.stderr + res_ok.stdout

    # Case C: status line missing endpoint -> MUST fail non-zero instead of skipping verification
    _make_executable(
        fake_bin / "colab",
        """#!/usr/bin/env bash
case "$1" in
  status) echo "[pony-v7]  | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE" ;;
  *) exit 0 ;;
esac
""",
    )
    res_no_ep = subprocess.run(
        ["make", "stop"], cwd=str(ROOT_DIR), env=env, capture_output=True, text=True, check=False
    )
    assert res_no_ep.returncode != 0
    assert "endpoint" in res_no_ep.stderr


def test_tunnel_cleanup_leaves_no_orphan_children_on_sigterm_or_failure(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_key = tmp_path / "id_ed25519"
    fake_key.write_text("dummy", encoding="utf-8")
    ssh_pid_file = tmp_path / "fake_ssh.pid"

    _make_executable(
        fake_bin / "colab",
        """#!/usr/bin/env bash
if [[ "$1" == "status" ]]; then
  echo "[pony-v7] m-s-abc | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE"
  exit 0
fi
exit 0
""",
    )

    # Case 1: ssh fails immediately -> script exits 255 and leaves no keepalive child behind
    _make_executable(fake_bin / "ssh", "#!/usr/bin/env bash\nexit 255\n")
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["SSH_IDENTITY"] = str(fake_key)
    env["KEEPALIVE_INTERVAL"] = "597"

    res_fail = subprocess.run(
        ["bash", "scripts/tunnel.sh"],
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_fail.returncode == 255
    time.sleep(0.1)
    lingering = subprocess.run(["pgrep", "-f", "597.*pony-v7"], capture_output=True, text=True, check=False)
    assert lingering.returncode != 0

    # Case 2: SIGTERM sent directly to tunnel.sh PID -> kills both fake ssh and keepalive child
    _make_executable(
        fake_bin / "ssh",
        f"""#!/usr/bin/env bash
echo $$ > "{ssh_pid_file}"
exec sleep 300
""",
    )
    proc = subprocess.Popen(
        ["bash", "scripts/tunnel.sh"],
        cwd=str(ROOT_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(30):
            if ssh_pid_file.exists():
                break
            time.sleep(0.1)
        assert ssh_pid_file.exists()
        fake_ssh_pid = int(ssh_pid_file.read_text(encoding="utf-8").strip())
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
        time.sleep(0.2)
        with pytest.raises(ProcessLookupError):
            os.kill(fake_ssh_pid, 0)
        lingering2 = subprocess.run(["pgrep", "-f", "597.*pony-v7"], capture_output=True, text=True, check=False)
        assert lingering2.returncode != 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    # Case 3: in-flight keepalive `colab exec` takes 1s to exit on SIGTERM -> tunnel.sh waits & reaps it
    exec_pid_file = tmp_path / "slow_exec.pid"
    _make_executable(
        fake_bin / "colab",
        f"""#!/usr/bin/env bash
if [[ "$1" == "status" ]]; then
  echo "[pony-v7] m-s-abc | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE"
  exit 0
fi
if [[ "$1" == "exec" ]]; then
  echo $$ > "{exec_pid_file}"
  trap 'sleep 0.5; exit 0' TERM
  sleep 30 &
  wait $!
  exit 0
fi
exit 0
""",
    )
    env_fast = env.copy()
    env_fast["KEEPALIVE_INTERVAL"] = "1"
    proc3 = subprocess.Popen(
        ["bash", "scripts/tunnel.sh"],
        cwd=str(ROOT_DIR),
        env=env_fast,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(40):
            if exec_pid_file.exists():
                break
            time.sleep(0.1)
        assert exec_pid_file.exists()
        slow_exec_pid = int(exec_pid_file.read_text(encoding="utf-8").strip())
        os.kill(proc3.pid, signal.SIGTERM)
        proc3.wait(timeout=8)
        with pytest.raises(ProcessLookupError):
            os.kill(slow_exec_pid, 0)
    finally:
        if proc3.poll() is None:
            proc3.kill()
            proc3.wait(timeout=5)

    # Case 4: SIGTERM hits keepalive during Popen startup window -> child still terminated & reaped
    race_pid_file = tmp_path / "race_exec.pid"
    _make_executable(
        fake_bin / "colab",
        f"""#!/usr/bin/env bash
if [[ "$1" == "status" ]]; then
  echo "[pony-v7] m-s-abc | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE"
  exit 0
fi
if [[ "$1" == "exec" ]]; then
  echo $$ > "{race_pid_file}"
  kill -TERM "$PPID" 2>/dev/null || true
  exec sleep 30
fi
exit 0
""",
    )
    proc4 = subprocess.Popen(
        ["bash", "scripts/tunnel.sh"],
        cwd=str(ROOT_DIR),
        env=env_fast,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(40):
            if race_pid_file.exists():
                break
            time.sleep(0.1)
        assert race_pid_file.exists()
        race_pid = int(race_pid_file.read_text(encoding="utf-8").strip())
        # Give keepalive loop time to reap race_pid after receiving SIGTERM from child startup
        for _ in range(30):
            try:
                os.kill(race_pid, 0)
                time.sleep(0.1)
            except ProcessLookupError:
                break
        with pytest.raises(ProcessLookupError):
            os.kill(race_pid, 0)
    finally:
        os.kill(proc4.pid, signal.SIGTERM)
        proc4.wait(timeout=5)
