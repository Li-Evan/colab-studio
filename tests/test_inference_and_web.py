from __future__ import annotations

import base64
import json
import struct
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from colab_studio.config import REPO_ROOT, load_settings
from colab_studio.locking import append_jsonl_safe
from colab_studio.web import create_app


def _mp4_box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), box_type) + payload


def make_valid_mp4_base64() -> str:
    """Build a minimal structurally valid ISO BMFF MP4 containing ftyp + moov(trak(mdia(hdlr=vide)))."""
    ftyp = _mp4_box(b"ftyp", b"mp42\x00\x00\x00\x00mp42isom")
    hdlr = _mp4_box(b"hdlr", b"\x00\x00\x00\x00\x00\x00\x00\x00vide" + b"\x00" * 16)
    mdia = _mp4_box(b"mdia", hdlr)
    trak = _mp4_box(b"trak", mdia)
    moov = _mp4_box(b"moov", trak)
    mdat = _mp4_box(b"mdat", b"\x00" * 32)
    return base64.b64encode(ftyp + moov + mdat).decode("ascii")


def test_remote_unified_runner_chat_vision_guard_and_video(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKIP_MODEL_LOAD", "1")
    from remote import runner

    monkeypatch.setattr(runner, "INSTANCE_ID", "run-xyz")
    monkeypatch.setattr(runner, "MODEL_KEY", "qwen2.5-7b")
    monkeypatch.setattr(runner, "MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
    monkeypatch.setattr(runner, "CAPABILITY", "chat")
    monkeypatch.setattr(runner, "RUNTIME", "transformers")
    monkeypatch.setattr(runner, "SUPPORTS_VISION", False)
    monkeypatch.setattr(runner.state, "status", "ready")
    monkeypatch.setattr(runner.state, "engine", object())
    monkeypatch.setattr(runner.state, "gpu_name", "NVIDIA L4")
    monkeypatch.setattr(runner.state, "vram_gb", 22.5)
    monkeypatch.setattr(runner.state, "busy", False)
    monkeypatch.setattr(
        runner,
        "run_chat_inference",
        lambda req: {"reply": f"echo:{req.messages[-1].content}", "usage": {"total_tokens": 12}, "elapsed_sec": 0.42},
    )

    with TestClient(runner.app) as client:
        h = client.get("/health").json()
        assert h["status"] == "ready"
        assert h["capability"] == "chat"

        c = client.post("/chat", json={"messages": [{"role": "user", "content": "hello"}]})
        assert c.status_code == 200
        assert c.json()["reply"] == "echo:hello"

        # Multimodal image input on non-vision model MUST return 400 (never stringify Base64!)
        bad_img_chat = client.post(
            "/chat",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                            {"type": "text", "text": "describe"},
                        ],
                    }
                ]
            },
        )
        assert bad_img_chat.status_code == 400
        assert "不支持多模态图片" in bad_img_chat.json()["detail"]

        # Capability mismatch returns 400
        assert client.post("/generate", json={"prompt": "a cat"}).status_code == 400

        # Video capability works
        monkeypatch.setattr(runner, "CAPABILITY", "video")
        monkeypatch.setattr(runner, "run_video_inference", lambda req, seed: (make_valid_mp4_base64(), 3.21))
        v = client.post("/generate_video", json={"prompt": "ocean waves", "seed": 7})
        assert v.status_code == 200
        assert v.json()["mime_type"] == "video/mp4"


def test_web_v1_chat_video_models_custom_port_and_zero_inline_onclick(tmp_path: Path) -> None:
    # Verify static/index.html has ZERO inline onclick= handlers (XSS defense)
    html_src = (REPO_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert "onclick=" not in html_src

    models_copy = tmp_path / "models.yaml"
    models_copy.write_text((REPO_ROOT / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    mp4_b64 = make_valid_mp4_base64()

    # Verify create_app(settings=...) honors settings.remote_port (e.g. 9123)
    custom_cfg = load_settings(models_file=models_copy, state_dir=tmp_path / "state", output_dir=tmp_path / "outputs")
    custom_cfg.remote_port = 9123
    custom_cfg.remote_url = None
    seen_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(f"{request.url.host}:{request.url.port}")
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={"status": "ready", "model": "Qwen/Qwen2.5-7B-Instruct", "model_key": "qwen2.5-7b", "capability": "chat", "gpu": "NVIDIA L4", "vram_gb": 22.5, "busy": False},
            )
        if request.url.path == "/chat":
            body = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={"reply": f"答复:{body['messages'][-1]['content']}", "usage": {"total_tokens": 20}, "elapsed_sec": 0.8, "model": "Qwen/Qwen2.5-7B-Instruct", "model_key": "qwen2.5-7b"},
            )
        if request.url.path == "/generate_video":
            return httpx.Response(
                200,
                json={"video_base64": mp4_b64, "mime_type": "video/mp4", "seed": 99, "elapsed_sec": 12.5, "width": 832, "height": 480, "num_frames": 49, "fps": 16, "steps": 30, "guidance_scale": 5.0, "model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "model_key": "wan2.1-t2v-1.3b"},
            )
        return httpx.Response(404)

    app = create_app(settings=custom_cfg, transport=httpx.MockTransport(handler))

    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert h["remote_url"] == "http://127.0.0.1:9123"
        assert seen_hosts[-1] == "127.0.0.1:9123"

        ov = client.get("/api/v1/overview")
        assert ov.status_code == 200
        assert len(ov.json()["gpus"]) == 6

        # Invalid session name rejected by Web Pydantic validator (422)
        assert client.post("/api/v1/machines/up", json={"session": "../bad", "gpu": "L4"}).status_code == 422

        # Chat + history
        chat_resp = client.post("/api/v1/use/chat", json={"messages": [{"role": "user", "content": "你好"}]})
        assert chat_resp.status_code == 200
        assert len(client.get("/api/v1/history/chat").json()) == 1

        # Video + valid MP4 serving + history
        vid_resp = client.post("/api/v1/use/video", json={"prompt": "sunrise over sea"})
        assert vid_resp.status_code == 200
        vrec = vid_resp.json()
        served = client.get(vrec["video_url"])
        assert served.status_code == 200
        assert b"vide" in served.content

        # Background tasks
        t = app.state.tasks.submit("demo", "测试任务", lambda log: (log("step 1"), {"done": True})[1])
        for _ in range(30):
            polled = client.get(f"/api/v1/tasks/{t['id']}").json()
            if polled["status"] != "running":
                break
            time.sleep(0.05)
        assert polled["status"] == "succeeded"


@pytest.mark.parametrize(
    ("endpoint", "req_body", "bad_payload"),
    [
        # ftyp-only 16-byte fake MP4 with no moov/vide track MUST be rejected
        ("/api/v1/use/video", {"prompt": "test"}, {"video_base64": base64.b64encode(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom").decode("ascii")}),
        # MP4 with 'vide' only in a title/free box (NO mdia/hdlr handler_type=vide) MUST be rejected!
        (
            "/api/v1/use/video",
            {"prompt": "test"},
            {
                "video_base64": base64.b64encode(
                    _mp4_box(b"ftyp", b"mp42\x00\x00\x00\x00mp42isom")
                    + _mp4_box(b"moov", _mp4_box(b"trak", _mp4_box(b"free", b"not a vide track")))
                ).decode("ascii")
            },
        ),
        # Non-string (including explicit null!) model_key in video/chat/image metadata MUST be rejected with 502
        ("/api/v1/use/video", {"prompt": "test"}, {"video_base64": make_valid_mp4_base64(), "model_key": 12345}),
        ("/api/v1/use/video", {"prompt": "test"}, {"video_base64": make_valid_mp4_base64(), "model_key": None}),
        ("/api/v1/use/chat", {"messages": [{"role": "user", "content": "hi"}]}, {"reply": "ok", "model_key": None}),
        (
            "/api/generate",
            {"prompt": "test"},
            {
                "image_base64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a8b8AAAAASUVORK5CYII=",
                "model_key": None,
            },
        ),
        # XSS / non-int width in video metadata MUST be rejected
        ("/api/v1/use/video", {"prompt": "test"}, {"video_base64": make_valid_mp4_base64(), "width": "<img src=x onerror=alert(1)>"}),
        # Out-of-range fps MUST be rejected
        ("/api/v1/use/video", {"prompt": "test"}, {"video_base64": make_valid_mp4_base64(), "fps": 999}),
        # Malformed chat usage MUST be rejected
        ("/api/v1/use/chat", {"messages": [{"role": "user", "content": "hi"}]}, {"reply": "ok", "usage": {"tokens": "bad"}}),
    ],
)
def test_web_rejects_malformed_video_and_chat_payloads(
    tmp_path: Path, endpoint: str, req_body: dict, bad_payload: dict
) -> None:
    app = create_app(
        output_dir=tmp_path / "out",
        state_dir=tmp_path / "state",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=bad_payload)),
    )
    with TestClient(app) as client:
        resp = client.post(endpoint, json=req_body)
        assert resp.status_code == 502
        assert list((tmp_path / "out" / "videos").glob("*")) == []


def test_append_jsonl_safe_preserves_file_on_write_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hist = tmp_path / "history.jsonl"
    append_jsonl_safe(hist, json.dumps({"id": "first"}))
    before = hist.read_bytes()

    orig_open = Path.open

    class FailingWriter:
        def __init__(self, real_fh):
            self._fh = real_fh

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self._fh.__exit__(*args)

        def write(self, data: bytes) -> int:
            self._fh.write(data[:5])  # simulate partial write before ENOSPC!
            self._fh.flush()
            raise OSError("No space left on device")

        def truncate(self, size: int) -> int:
            return self._fh.truncate(size)

        def flush(self) -> None:
            self._fh.flush()

    def patched_open(self: Path, mode: str = "r", *args, **kwargs):
        fh = orig_open(self, mode, *args, **kwargs)
        if self == hist and mode == "ab":
            return FailingWriter(fh)
        return fh

    monkeypatch.setattr(Path, "open", patched_open)
    with pytest.raises(OSError, match="No space left"):
        append_jsonl_safe(hist, json.dumps({"id": "second"}))

    monkeypatch.setattr(Path, "open", orig_open)
    assert hist.read_bytes() == before

    # Self-heal a leftover SIGKILL partial line (missing trailing newline) before appending next valid line!
    hist.write_bytes(b'{"id": "first"}\n{"id": "truncated')
    append_jsonl_safe(hist, json.dumps({"id": "healed"}))
    lines = [json.loads(line) for line in hist.read_text(encoding="utf-8").splitlines()]
    assert [row["id"] for row in lines] == ["first", "healed"]

    # Preserve a COMPLETE trailing JSON object that only lacked a trailing '\n' (NEVER delete valid data!)
    hist.write_bytes(b'{"id": 1}')
    append_jsonl_safe(hist, json.dumps({"id": 2}))
    lines2 = [json.loads(line) for line in hist.read_text(encoding="utf-8").splitlines()]
    assert [row["id"] for row in lines2] == [1, 2]


def test_task_deduplication_loopback_trust_env_and_runner_t4_fp16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import types

    from colab_studio.inference import InferenceService
    from colab_studio.jobs import LocalTaskManager

    # 1) Loopback inference client must disable system proxy env so macOS Clash never intercepts 127.0.0.1
    svc_local = InferenceService(remote_url="http://127.0.0.1:8000", output_dir=tmp_path / "out")
    client_local = svc_local.build_client()
    assert client_local._trust_env is False

    # 2) LocalTaskManager deduplicates concurrent running tasks with the same dedupe_key
    gate = threading.Event()
    mgr = LocalTaskManager()
    t1 = mgr.submit("machine_up", "启动 cws-gpu", lambda _log: (gate.wait(2.0), {"ok": True})[1], dedupe_key="up:cws-gpu")
    t2 = mgr.submit("machine_up", "启动 cws-gpu", lambda _log: {"ok": False}, dedupe_key="up:cws-gpu")
    assert t2["id"] == t1["id"]
    assert t2.get("already_running") is True
    gate.set()
    for _ in range(40):
        if mgr.get(t1["id"])["status"] != "running":
            break
        time.sleep(0.05)
    t3 = mgr.submit("machine_up", "启动 cws-gpu", lambda _log: {"ok": True}, dedupe_key="up:cws-gpu")
    assert t3["id"] != t1["id"]
    assert not t3.get("already_running")

    # 3) remote/runner.py _detect_gpu MUST pick hardware float16 on T4 (sm_75) even if is_bf16_supported()=True
    from remote import runner

    class _FakeProps:
        name = "Tesla T4"
        total_memory = int(15.0 * (1024**3))

    fake_torch = types.SimpleNamespace(
        bfloat16="torch.bfloat16",
        float16="torch.float16",
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda _idx: _FakeProps(),
            get_device_capability=lambda _idx: (7, 5),
            is_bf16_supported=lambda: True,
        ),
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    _, _, dtype_t4 = runner._detect_gpu()
    assert dtype_t4 == "torch.float16"

    fake_torch.cuda.get_device_capability = lambda _idx: (8, 9)
    _, _, dtype_l4 = runner._detect_gpu()
    assert dtype_l4 == "torch.bfloat16"


def test_web_drive_consent_returns_auth_url_and_supports_cancel(tmp_path: Path) -> None:
    import threading

    from colab_studio.colab_cli import DriveConsentCancelledError

    auth_url = "https://accounts.google.com/o/oauth2/auth?response_type=code&client_id=test-client"

    class _FakeConsentClient:
        def doctor(self) -> dict[str, object]:
            return {"ready": False, "colab_ext": {"installed": True}, "drive_consent": {"authorized": False}}

        def drive_consent(
            self,
            *,
            log=None,
            timeout: float = 300.0,
            open_browser: bool = True,
            on_consent_url=None,
            cancel_event: threading.Event | None = None,
        ) -> dict[str, object]:
            assert open_browser is False
            if log:
                log("Consent URL ready")
            if on_consent_url:
                on_consent_url(auth_url)
            if cancel_event is not None:
                cancel_event.wait(timeout=5.0)
                if cancel_event.is_set():
                    raise DriveConsentCancelledError("cancelled")
            return {"authorized": True, "detail": "ok"}

    models_file = tmp_path / "models.yaml"
    models_file.write_text("version: 1\nmodels: []\n", encoding="utf-8")
    app = create_app(
        remote_url="http://remote.test",
        output_dir=tmp_path / "outputs",
        models_file=models_file,
        state_dir=tmp_path / "state",
        colab_client=_FakeConsentClient(),  # type: ignore[arg-type]
    )

    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert 'id="driveConsentDialog"' in page.text
        assert 'id="btnOpenConsentPopup"' in page.text

        r1 = client.post("/api/v1/drive/consent")
        assert r1.status_code == 200
        body1 = r1.json()
        assert body1["status"] == "running"
        assert body1["meta"]["auth_url"] == auth_url

        # Deduplicated second click reuses the same task and keeps auth_url
        r2 = client.post("/api/v1/drive/consent")
        assert r2.status_code == 200
        body2 = r2.json()
        assert body2["id"] == body1["id"]
        assert body2["already_running"] is True
        assert body2["meta"]["auth_url"] == auth_url

        # Cancel stops the waiting consent task cleanly
        rc = client.post(f"/api/v1/tasks/{body1['id']}/cancel")
        assert rc.status_code == 200
        final_status = None
        for _ in range(40):
            polled = client.get(f"/api/v1/tasks/{body1['id']}").json()
            if polled["status"] != "running":
                final_status = polled["status"]
                break
            time.sleep(0.05)
        assert final_status == "cancelled"
