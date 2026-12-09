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
    import os

    from colab_studio import locking

    hist = tmp_path / "history.jsonl"
    append_jsonl_safe(hist, json.dumps({"id": "first"}))
    before = hist.read_bytes()

    orig_fdopen = os.fdopen

    class FailingWriter:
        def __init__(self, real_fh):
            self._fh = real_fh

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self._fh.__exit__(*args)

        def read(self, *args, **kwargs):
            return self._fh.read(*args, **kwargs)

        def seek(self, *args, **kwargs):
            return self._fh.seek(*args, **kwargs)

        def tell(self):
            return self._fh.tell()

        def fileno(self):
            return self._fh.fileno()

        def write(self, data: bytes) -> int:
            self._fh.write(data[:5])  # simulate partial write before ENOSPC!
            self._fh.flush()
            raise OSError("No space left on device")

        def truncate(self, size: int) -> int:
            return self._fh.truncate(size)

        def flush(self) -> None:
            self._fh.flush()

    def patched_fdopen(fd: int, mode: str = "r", *args, **kwargs):
        fh = orig_fdopen(fd, mode, *args, **kwargs)
        if mode == "r+b":
            return FailingWriter(fh)
        return fh

    with monkeypatch.context() as mp:
        mp.setattr(locking.os, "fdopen", patched_fdopen)
        with pytest.raises(OSError, match="No space left"):
            append_jsonl_safe(hist, json.dumps({"id": "second"}))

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


def test_drive_cache_api_store_and_ux_invariants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from colab_studio import prepare as prepare_mod
    from colab_studio.drive_cache import DriveCacheStore, scan_drive_via_api

    # 1) HTML UX & security invariants: zero inline onclick=, zero blocking confirm()/prompt()
    html_src = (REPO_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert "onclick=" not in html_src
    assert "confirm(" not in html_src
    assert "prompt(" not in html_src
    assert 'id="startMachineDialog"' in html_src
    assert 'id="stopMachineDialog"' in html_src

    # 2) Direct Google Drive REST API scanner with MockTransport (current.json -> revisions -> .cws_manifest.json)
    def drive_handler(req: httpx.Request) -> httpx.Response:
        q = req.url.params.get("q", "")
        if req.url.path == "/drive/v3/files":
            if "name = 'colab-studio'" in q:
                return httpx.Response(200, json={"files": [{"id": "root-id", "name": "colab-studio", "mimeType": "application/vnd.google-apps.folder"}]})
            if "'root-id' in parents" in q:
                return httpx.Response(200, json={"files": [
                    {"id": "models-id", "name": "models", "mimeType": "application/vnd.google-apps.folder"},
                    {"id": "ds-id", "name": "datasets", "mimeType": "application/vnd.google-apps.folder"},
                ]})
            if "'models-id' in parents" in q:
                return httpx.Response(200, json={"files": [
                    {"id": "m1-id", "name": "qwen2.5-7b", "mimeType": "application/vnd.google-apps.folder"},
                ]})
            if "'m1-id' in parents" in q:
                return httpx.Response(200, json={"files": [
                    {"id": "ptr-id", "name": "current.json", "mimeType": "application/json"},
                    {"id": "revs-id", "name": "revisions", "mimeType": "application/vnd.google-apps.folder"},
                ]})
            if "'revs-id' in parents" in q:
                return httpx.Response(200, json={"files": [
                    {"id": "rev1-id", "name": "20261205T121227Z_abc", "mimeType": "application/vnd.google-apps.folder"},
                ]})
            if "'rev1-id' in parents" in q:
                return httpx.Response(200, json={"files": [
                    {"id": "mf-id", "name": ".cws_manifest.json", "mimeType": "application/json"},
                ]})
            if "'ds-id' in parents" in q:
                return httpx.Response(200, json={"files": [
                    {"id": "d1-id", "name": "demo-sft", "mimeType": "application/vnd.google-apps.folder"},
                ]})
        if req.url.path == "/drive/v3/files/ptr-id":
            return httpx.Response(200, json={"revision_id": "20261205T121227Z_abc", "repo_id": "Qwen/Qwen2.5-7B-Instruct"})
        if req.url.path == "/drive/v3/files/mf-id":
            return httpx.Response(200, json={
                "revision_id": "20261205T121227Z_abc",
                "repo_id": "Qwen/Qwen2.5-7B-Instruct",
                "size_gb": 14.2,
                "file_count": 45,
                "files": {"config.json": {"size": 100, "sha256": "abc"}},
            })
        return httpx.Response(200, json={"files": []})

    scanned = scan_drive_via_api("fake-token", "colab-studio", transport=httpx.MockTransport(drive_handler))
    assert scanned["ok"] is True
    assert len(scanned["models"]) == 1
    assert scanned["models"][0]["key"] == "qwen2.5-7b"
    assert scanned["models"][0]["ready"] is True
    assert scanned["models"][0]["size_gb"] == 14.2
    assert scanned["datasets"][0]["name"] == "demo-sft"

    # 3) Persistent DriveCacheStore + /api/v1/drive/cache/refresh + /api/v1/overview integration
    store = DriveCacheStore(tmp_path / "store")
    (tmp_path / "store").mkdir(parents=True, exist_ok=True)
    assert store.load()["scanned"] is False
    store.upsert_model(
        model_key="pony-v7",
        repo_id="purplesmartai/pony-v7-base",
        drive_path="/content/workstation/mydrive/colab-studio/models/pony-v7",
        manifest={"size_gb": 14.0, "file_count": 12},
    )
    loaded = store.load()
    assert loaded["scanned"] is True
    assert loaded["models"][0]["key"] == "pony-v7"

    class _FakeDriveClient:
        def ensure_drive_ready(self) -> None:
            return None

        def drive_access_token(self) -> str:
            return "fake-token"

    monkeypatch.setattr(
        prepare_mod,
        "scan_drive_via_api",
        lambda token, root, **kw: scan_drive_via_api(token, root, transport=httpx.MockTransport(drive_handler), **kw),
    )
    models_copy = tmp_path / "models.yaml"
    models_copy.write_text((REPO_ROOT / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    app = create_app(
        remote_url="http://remote.test",
        output_dir=tmp_path / "outputs",
        models_file=models_copy,
        state_dir=tmp_path / "web_state",
        colab_client=_FakeDriveClient(),  # type: ignore[arg-type]
    )
    with TestClient(app) as client:
        assert client.get("/api/v1/drive/cache").json()["scanned"] is False
        refreshed = client.post("/api/v1/drive/cache/refresh")
        assert refreshed.status_code == 200
        body = refreshed.json()
        assert body["scanned"] is True
        assert body["models"][0]["key"] == "qwen2.5-7b"
        ov = client.get("/api/v1/overview").json()
        assert ov["drive_cache"]["scanned"] is True
        assert ov["drive_cache"]["models"][0]["key"] == "qwen2.5-7b"

        # H3: gpu-check predicts anti-burn pre-download requirement before submit
        chk_32b = client.get("/api/v1/models/qwen2.5-32b/gpu-check?gpu=G4&use_drive_cache=true").json()
        assert chk_32b["cache_status"] == "missing"
        assert chk_32b["needs_pre_download"] is True
        chk_7b = client.get("/api/v1/models/qwen2.5-7b/gpu-check?gpu=L4&use_drive_cache=true").json()
        assert chk_7b["cache_status"] == "ready"
        assert chk_7b["needs_pre_download"] is False

        # L2: POST /api/v1/models refuses silent overwrite of existing/built-in models unless ?overwrite=true
        dup_resp = client.post(
            "/api/v1/models",
            json={
                "key": "pony-v7",
                "name": "Hijacked",
                "repo_id": "evil/repo",
                "capability": "image",
                "runtime": "diffusers_auraflow",
                "recommended_gpu": "L4",
                "min_vram_gb": 16,
                "disk_gb": 14,
            },
        )
        assert dup_resp.status_code == 409


def test_review_regressions_cancellation_isolation_pagination_and_cli_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json as json_mod
    import threading
    import time
    from typing import Any

    from colab_studio import cli as cli_mod
    from colab_studio import prepare as prepare_mod
    from colab_studio.colab_cli import ColabCLIError, SessionInfo, TaskCancelledError
    from colab_studio.config import load_settings
    from colab_studio.drive_cache import DriveCacheStore, scan_drive_via_api
    from colab_studio.jobs import LocalTaskManager
    from colab_studio.meter import BillingMeter
    from colab_studio.prepare import WorkstationManager
    from colab_studio.registry import ModelRegistry, ModelSpec
    from colab_studio.tunnel import TunnelManager

    # ── B1 & B2: LocalTaskManager status semantics ──
    tm = LocalTaskManager()
    # B1: cancel arrives AFTER operation already succeeded -> stays succeeded, never lies as cancelled
    t_late = tm.submit_managed(
        "machine_up",
        "late cancel",
        lambda h: (h.cancel_event.set(), {"created": True})[1],
        cancellable=True,
    )
    for _ in range(50):
        cur = tm.get(t_late["id"])
        if cur["status"] != "running":
            break
        time.sleep(0.02)
    assert cur["status"] == "succeeded"
    assert cur["meta"].get("cancel_arrived_late") is True

    # B2: rollback/cleanup failure while cancel_event is set -> status=failed (NOT cancelled) + logged!
    def _fail_cleanup(h: Any) -> Any:
        h.cancel_event.set()
        raise ColabCLIError("停费未确认：实例仍在计费")

    t_fail = tm.submit_managed("machine_up", "cleanup fail", _fail_cleanup, cancellable=True)
    for _ in range(50):
        cur_f = tm.get(t_fail["id"])
        if cur_f["status"] != "running":
            break
        time.sleep(0.02)
    assert cur_f["status"] == "failed"
    assert any("停费未确认" in line for line in cur_f["logs"])

    # Clean TaskCancelledError -> status=cancelled
    t_can = tm.submit_managed(
        "machine_up",
        "clean cancel",
        lambda h: (_ for _ in ()).throw(TaskCancelledError("已安全取消")),
        cancellable=True,
    )
    for _ in range(50):
        cur_c = tm.get(t_can["id"])
        if cur_c["status"] != "running":
            break
        time.sleep(0.02)
    assert cur_c["status"] == "cancelled"

    # ── B1 & H2 & M7 & M8: start_machine / deploy_model / download_model ──
    stopped_eps: list[str] = []
    ssh_scripts: list[str] = []

    class _CancelClient:
        def __init__(self, *, created: bool = True, exists: bool = True, endpoint: str = "ep-1") -> None:
            self.created = created
            self.exists = exists
            self.endpoint = endpoint

        def ensure_drive_ready(self) -> None:
            return None

        def usage(self) -> Any:
            return type("U", (), {"balance_ccu": 100.0, "rate_ccu_per_hour": 0.0})()

        def inspect_session(self, session: str) -> SessionInfo:
            if not self.exists:
                return SessionInfo(name=session, exists=False)
            return SessionInfo(name=session, exists=True, endpoint=self.endpoint, hardware="T4")

        def ensure_session(
            self,
            session: str,
            gpu: str = "CPU",
            *,
            on_locked: Any = None,
            cancel_event: threading.Event | None = None,
            reuse_only: bool = False,
            expected_endpoint: str = "",
        ) -> tuple[SessionInfo, bool]:
            if reuse_only and not self.exists:
                raise ColabCLIError(f"要复用的机器 '{session}' 已不存在")
            if expected_endpoint and self.endpoint != expected_endpoint:
                raise ColabCLIError("实例已变更")
            info = SessionInfo(name=session, exists=True, endpoint=self.endpoint, hardware=gpu)
            if on_locked:
                on_locked(info, self.created)
            return info, self.created

        def mount_drive(self, session: str, *, readonly: bool = False, cancel_event: threading.Event | None = None) -> dict[str, Any]:
            if cancel_event is not None:
                cancel_event.set()
            return {"mount_path": "/content/workstation/mydrive"}

        def exec_python(self, session: str, code: str, *, timeout: float = 60, cancel_event: threading.Event | None = None) -> Any:
            return type("P", (), {"stdout": "", "stderr": "", "returncode": 0})()

        def upload(self, session: str, local_path: Path, remote_path: str, *, cancel_event: threading.Event | None = None) -> str:
            return ""

        def install_packages(self, session: str, pkgs: Any, *, cancel_event: threading.Event | None = None) -> str:
            return ""

        def ssh_run(
            self,
            session: str,
            script: str,
            *,
            args: tuple[str, ...] = (),
            timeout: float = 300,
            check: bool = True,
            cancel_event: threading.Event | None = None,
        ) -> Any:
            ssh_scripts.append(script)
            if "download" in script:
                return type(
                    "P",
                    (),
                    {
                        "stdout": f'CWS_JSON_START\n{json_mod.dumps({"ok": True, "manifest": {"repo_id": "Qwen/Qwen2.5-7B-Instruct", "files": {"a": 1}, "size_gb": 14.2}})}\nCWS_JSON_END',
                        "stderr": "",
                        "returncode": 0,
                    },
                )
            return type("P", (), {"stdout": "", "stderr": "", "returncode": 0})()

        def stop_session(self, session: str, **kwargs: Any) -> dict[str, Any]:
            stopped_eps.append(str(kwargs.get("only_if_endpoint") or ""))
            return {"session": session, "endpoint": self.endpoint, "endpoint_verified_gone": True, "remaining_sessions": []}

    cfg = load_settings(state_dir=tmp_path / "ws_state", output_dir=tmp_path / "ws_out")
    cfg.ensure_local_dirs()
    models_file = tmp_path / "ws_models.yaml"
    models_file.write_text((REPO_ROOT / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    reg = ModelRegistry(models_file)
    reg.upsert(
        ModelSpec(
            key="qwen2.5-7b-my-lora",
            name="Qwen 7B LoRA",
            capability="chat",
            repo_id="Qwen/Qwen2.5-7B-Instruct",
            runtime="transformers",
            recommended_gpu="L4",
            min_vram_gb=16,
            disk_gb=15,
            base_model_key="qwen2.5-7b",
            lora_path="job_1",
        )
    )
    cli_b1 = _CancelClient(created=True, exists=True, endpoint="ep-b1")
    ws_b1 = WorkstationManager(cfg, reg, cli_b1, BillingMeter(cfg.state_dir), TunnelManager(cfg, cli_b1))  # type: ignore[arg-type]
    ev_b1 = threading.Event()
    with pytest.raises(TaskCancelledError):
        ws_b1.start_machine(session="gpu-t4-b1", gpu="T4", mount_drive=True, cancel_event=ev_b1)
    assert "ep-b1" in stopped_eps

    # M7: reuse_only refuses missing session instead of silently creating a new GPU
    cli_m7 = _CancelClient(created=False, exists=False, endpoint="")
    ws_m7 = WorkstationManager(cfg, reg, cli_m7, BillingMeter(cfg.state_dir), TunnelManager(cfg, cli_m7))  # type: ignore[arg-type]
    with pytest.raises(ColabCLIError, match="已不存在"):
        ws_m7.deploy_model("qwen2.5-7b", session="gone-gpu", gpu="T4", reuse_only=True)

    # M8: downloading a derived LoRA model downloads & upserts its base_model_key!
    cli_m8 = _CancelClient(created=False, exists=True, endpoint="ep-cpu")
    ws_m8 = WorkstationManager(cfg, reg, cli_m8, BillingMeter(cfg.state_dir), TunnelManager(cfg, cli_m8))  # type: ignore[arg-type]
    dl_res = ws_m8.download_model("qwen2.5-7b-my-lora", allow_gpu_download=True)
    assert dl_res["model_key"] == "qwen2.5-7b"
    assert dl_res["drive_path"].endswith("/qwen2.5-7b")

    # H2: cancelling a reused-GPU deploy after runner launch stops ONLY that runner instance and keeps the GPU alive!
    stopped_eps.clear()
    ssh_scripts.clear()
    ev_h2 = threading.Event()

    class _ReuseCancelClient(_CancelClient):
        def mount_drive(self, session: str, *, readonly: bool = False, cancel_event: threading.Event | None = None) -> dict[str, Any]:
            return {"mount_path": "/content/workstation/mydrive"}

        def ssh_run(
            self,
            session: str,
            script: str,
            *,
            args: tuple[str, ...] = (),
            timeout: float = 300,
            check: bool = True,
            cancel_event: threading.Event | None = None,
        ) -> Any:
            ssh_scripts.append(script)
            if "SERVER_INSTANCE_ID" in script:
                ev_h2.set()
            return type("P", (), {"stdout": "", "stderr": "", "returncode": 0})()

    cli_h2 = _ReuseCancelClient(created=False, exists=True, endpoint="ep-reuse")
    ws_h2 = WorkstationManager(cfg, reg, cli_h2, BillingMeter(cfg.state_dir), TunnelManager(cfg, cli_h2))  # type: ignore[arg-type]
    with pytest.raises(TaskCancelledError):
        ws_h2.deploy_model(
            "qwen2.5-7b",
            session="reuse-t4",
            gpu="T4",
            use_drive_cache=False,
            start_tunnel=False,
            wait_ready=True,
            reuse_only=True,
            expected_endpoint="ep-reuse",
            cancel_event=ev_h2,
        )
    assert any("server.instance_id" in s and "TARGET_ID" in s for s in ssh_scripts)
    assert not any(ep == "ep-reuse" for ep in stopped_eps)

    # ── H4, M1, M2, M3, M10: DriveCacheStore + scan_drive_via_api ──
    store_dir = tmp_path / "iso_store"
    store_dir.mkdir(parents=True, exist_ok=True)
    store = DriveCacheStore(store_dir)
    v0 = store.current_version()
    store.upsert_model(
        model_key="qwen2.5-7b",
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        drive_path="MyDrive/colab-studio/models/qwen2.5-7b",
        manifest={"files": {"w.bin": 1}, "size_gb": 14.2},
        drive_root="MyDrive/colab-studio",
        account_fingerprint="acct_aaa",
    )
    # H4: different account / unauthorized / different drive_root cannot see Account A cache
    assert store.load(expected_drive_root="MyDrive/colab-studio", expected_account_fingerprint="acct_aaa")["scanned"] is True
    assert store.load(expected_drive_root="MyDrive/colab-studio", expected_account_fingerprint="acct_bbb")["scanned"] is False
    assert store.load(expected_drive_root="MyDrive/colab-studio", expected_account_fingerprint="")["scanned"] is False
    assert store.load(expected_drive_root="MyDrive/other-root", expected_account_fingerprint="acct_aaa")["scanned"] is False

    # M3: older full scan starting at base_version=v0 does NOT clobber newer upsert_model!
    # M2: transient error on qwen2.5-7b preserves prior ready entry as stale=True!
    saved_after = store.save(
        {
            "drive_root": "MyDrive/colab-studio",
            "models": [{"key": "qwen2.5-7b", "ready": False, "status": "error", "scan_error": "HTTP 403"}],
            "datasets": [],
            "checkpoints": [],
        },
        base_version=v0,
        account_fingerprint="acct_aaa",
    )
    m_entry = next(m for m in saved_after["models"] if m["key"] == "qwen2.5-7b")
    assert m_entry["ready"] is True

    # M10: symlink refusal + unknown field stripping
    evil_target = tmp_path / "secret.json"
    evil_target.write_text('{"scanned": true, "leaked_secret": "xyz"}', encoding="utf-8")
    sym_dir = tmp_path / "sym_store"
    sym_dir.mkdir(parents=True, exist_ok=True)
    (sym_dir / "drive_cache.json").symlink_to(evil_target)
    sym_store = DriveCacheStore(sym_dir)
    assert sym_store.load()["scanned"] is False
    assert "leaked_secret" not in sym_store.load()

    # M1 (pagination) + M2 (strict files check + mismatch + 403 error) + H5 (checkpoints size_mb)
    def paged_drive_handler(req: httpx.Request) -> httpx.Response:
        q = req.url.params.get("q", "")
        pt = req.url.params.get("pageToken", "")
        if req.url.path == "/drive/v3/files":
            if "name = 'colab-studio'" in q:
                return httpx.Response(200, json={"files": [{"id": "root", "name": "colab-studio", "mimeType": "application/vnd.google-apps.folder"}]})
            if "'root' in parents" in q:
                return httpx.Response(200, json={"files": [
                    {"id": "m-dir", "name": "models", "mimeType": "application/vnd.google-apps.folder"},
                    {"id": "c-dir", "name": "checkpoints", "mimeType": "application/vnd.google-apps.folder"},
                ]})
            if "'m-dir' in parents" in q:
                if not pt:
                    return httpx.Response(200, json={
                        "nextPageToken": "page2",
                        "files": [{"id": "m1", "name": "pony-v7", "mimeType": "application/vnd.google-apps.folder"}],
                    })
                return httpx.Response(200, json={
                    "files": [
                        {"id": "m2", "name": "qwen2.5-7b", "mimeType": "application/vnd.google-apps.folder"},
                        {"id": "m3", "name": "sdxl-base", "mimeType": "application/vnd.google-apps.folder"},
                    ],
                })
            if "'m1' in parents" in q:
                return httpx.Response(200, json={"files": [{"id": "mf1", "name": ".cws_manifest.json"}]})
            if "'m2' in parents" in q:
                return httpx.Response(200, json={"files": [{"id": "mf2", "name": ".cws_manifest.json"}]})
            if "'m3' in parents" in q:
                return httpx.Response(200, json={"files": [{"id": "mf3", "name": ".cws_manifest.json"}]})
            if "'c-dir' in parents" in q:
                return httpx.Response(200, json={"files": [{"id": "ck1", "name": "job_lora_1", "mimeType": "application/vnd.google-apps.folder"}]})
            if "'ck1' in parents" in q:
                return httpx.Response(200, json={"files": [{"id": "f1", "name": "adapter.safetensors", "size": str(5 * 1024 * 1024)}]})
        if req.url.path == "/drive/v3/files/mf1":
            # file_count without files map -> must NOT be marked ready!
            return httpx.Response(200, json={"repo_id": "purplesmartai/pony-v7-base", "file_count": 10})
        if req.url.path == "/drive/v3/files/mf2":
            # repo mismatch -> mismatch!
            return httpx.Response(200, json={"repo_id": "Wrong/Repo", "files": {"a": 1}})
        if req.url.path == "/drive/v3/files/mf3":
            return httpx.Response(403, json={"error": "forbidden"})
        return httpx.Response(200, json={"files": []})

    paged = scan_drive_via_api(
        "tok",
        "colab-studio",
        expected_models={"qwen2.5-7b": ("Qwen/Qwen2.5-7B-Instruct", "")},
        transport=httpx.MockTransport(paged_drive_handler),
    )
    by_key = {m["key"]: m for m in paged["models"]}
    assert set(by_key.keys()) == {"pony-v7", "qwen2.5-7b", "sdxl-base"}
    assert by_key["pony-v7"]["ready"] is False
    assert by_key["qwen2.5-7b"]["status"] == "mismatch" and by_key["qwen2.5-7b"]["ready"] is False
    assert by_key["sdxl-base"]["status"] == "error" and paged["partial_error"] is True
    assert paged["checkpoints"][0]["job_id"] == "job_lora_1"
    assert paged["checkpoints"][0]["size_mb"] == 5.0

    # H5: CLI `cws model cache` & `--json` succeed with non-empty checkpoints (including size_mb=None)
    monkeypatch.setattr(
        WorkstationManager,
        "scan_drive_cache",
        lambda self, **kw: {
            "ok": True,
            "drive_root": "MyDrive/colab-studio",
            "models": [],
            "datasets": [{"name": "ds1", "size_mb": None}],
            "checkpoints": [{"job_id": "job_none", "size_mb": None}, {"job_id": "job_5m", "size_mb": 5.0}],
        },
    )
    assert cli_mod.run_cli(["model", "cache"], settings=cfg) == 0
    assert cli_mod.run_cli(["model", "cache", "--json"], settings=cfg) == 0

    # ── Round 2 regressions: M10 non-list JSON, M3 older full scan vs newer full scan, H3 full_scan flag, B1 release failure, H2 cleanup rc!=0, H3 require_cpu ──
    corrupt_dir = tmp_path / "corrupt_store"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    (corrupt_dir / "drive_cache.json").write_text(
        '{"scanned": true, "models": 123, "datasets": 456, "checkpoints": 789}', encoding="utf-8"
    )
    c_loaded = DriveCacheStore(corrupt_dir).load()
    assert c_loaded["models"] == [] and c_loaded["datasets"] == [] and c_loaded["checkpoints"] == []

    # M3: two concurrent full scans via begin_full_scan() -> LATER-started scan ALWAYS wins in BOTH completion orders!
    m3_dir = tmp_path / "m3_store"
    m3_dir.mkdir(parents=True, exist_ok=True)
    m3_store = DriveCacheStore(m3_dir)
    # Order A: scan2 (newer) commits first, scan1 (older) commits second -> scan2 stays!
    s1, v1 = m3_store.begin_full_scan()
    s2, v2 = m3_store.begin_full_scan()
    m3_store.save(
        {"drive_root": "MyDrive/colab-studio", "models": [], "datasets": [{"name": "scan2_ds"}], "checkpoints": []},
        base_version=v2,
        scan_seq=s2,
        account_fingerprint="acct1",
    )
    after_old = m3_store.save(
        {"drive_root": "MyDrive/colab-studio", "models": [], "datasets": [{"name": "scan1_ds"}], "checkpoints": []},
        base_version=v1,
        scan_seq=s1,
        account_fingerprint="acct1",
    )
    assert [d["name"] for d in after_old["datasets"]] == ["scan2_ds"]
    # Order B: scan3 (older) commits first, scan4 (newer) commits second -> scan4 wins!
    s3, v3 = m3_store.begin_full_scan()
    s4, v4 = m3_store.begin_full_scan()
    m3_store.save(
        {"drive_root": "MyDrive/colab-studio", "models": [], "datasets": [{"name": "scan3_ds"}], "checkpoints": []},
        base_version=v3,
        scan_seq=s3,
        account_fingerprint="acct1",
    )
    after_new = m3_store.save(
        {"drive_root": "MyDrive/colab-studio", "models": [], "datasets": [{"name": "scan4_ds"}], "checkpoints": []},
        base_version=v4,
        scan_seq=s4,
        account_fingerprint="acct1",
    )
    assert [d["name"] for d in after_new["datasets"]] == ["scan4_ds"]

    # H3/M2: dataset-only upsert must keep full_scan=False so models aren't falsely marked missing
    ds_only_dir = tmp_path / "ds_only_store"
    ds_only_dir.mkdir(parents=True, exist_ok=True)
    ds_store = DriveCacheStore(ds_only_dir)
    ds_snap = ds_store.upsert_dataset(
        name="my_ds",
        drive_path="MyDrive/colab-studio/datasets/my_ds",
        drive_root="MyDrive/colab-studio",
        account_fingerprint="acct1",
    )
    assert ds_snap["full_scan"] is False

    # H2: runner stop SSH returning rc=255 MUST raise ColabCLIError (NOT silently mark cancelled)
    class _FailCleanupClient(_ReuseCancelClient):
        def ssh_run(
            self,
            session: str,
            script: str,
            *,
            args: tuple[str, ...] = (),
            timeout: float = 300,
            check: bool = True,
            cancel_event: threading.Event | None = None,
        ) -> Any:
            if "TARGET_ID" in script:
                return type("P", (), {"stdout": "", "stderr": "ssh connection lost", "returncode": 255})()
            return super().ssh_run(session, script, args=args, timeout=timeout, check=check, cancel_event=cancel_event)

    ev_h2_fail = threading.Event()
    cli_h2_fail = _FailCleanupClient(created=False, exists=True, endpoint="ep-reuse2")

    def _set_ev_on_launch(
        session: str,
        script: str,
        *,
        args: tuple[str, ...] = (),
        timeout: float = 300,
        check: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        if "TARGET_ID" in script:
            return type("P", (), {"stdout": "", "stderr": "ssh connection lost", "returncode": 255})()
        if "SERVER_INSTANCE_ID" in script:
            ev_h2_fail.set()
        return type("P", (), {"stdout": "", "stderr": "", "returncode": 0})()

    cli_h2_fail.ssh_run = _set_ev_on_launch  # type: ignore[method-assign]
    ws_h2_fail = WorkstationManager(cfg, reg, cli_h2_fail, BillingMeter(cfg.state_dir), TunnelManager(cfg, cli_h2_fail))  # type: ignore[arg-type]
    with pytest.raises(ColabCLIError, match="清理未确认完成") as fail_info:
        ws_h2_fail.deploy_model(
            "qwen2.5-7b",
            session="reuse-t4-2",
            gpu="T4",
            use_drive_cache=False,
            start_tunnel=False,
            wait_ready=True,
            reuse_only=True,
            expected_endpoint="ep-reuse2",
            cancel_event=ev_h2_fail,
        )
    assert not isinstance(fail_info.value, TaskCancelledError)

    # B1: OSError during leases.release() inside start_machine STILL rolls back newly created GPU
    stopped_eps.clear()
    cli_b1_rel = _CancelClient(created=True, exists=True, endpoint="ep-rel-fail")
    cli_b1_rel.mount_drive = lambda session, **kw: {"mount_path": "/content/workstation/mydrive"}  # type: ignore[method-assign]
    ws_b1_rel = WorkstationManager(cfg, reg, cli_b1_rel, BillingMeter(cfg.state_dir), TunnelManager(cfg, cli_b1_rel))  # type: ignore[arg-type]
    monkeypatch.setattr(ws_b1_rel.leases, "release", lambda ep, lid: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        ws_b1_rel.start_machine(session="gpu-rel-fail", gpu="T4", mount_drive=True)
    assert "ep-rel-fail" in stopped_eps

    # H3: require_cpu=True auto-picks a free CPU session when default prep_session is a paid T4!
    class _PaidPrepClient(_CancelClient):
        def inspect_session(self, session: str) -> SessionInfo:
            if session == cfg.prep_session:
                return SessionInfo(name=session, exists=True, endpoint="ep-paid-t4", hardware="T4")
            return SessionInfo(name=session, exists=False)

        def mount_drive(self, session: str, *, readonly: bool = False, cancel_event: threading.Event | None = None) -> dict[str, Any]:
            return {"mount_path": "/content/workstation/mydrive"}

    cli_cpu = _PaidPrepClient(created=True, exists=True, endpoint="ep-free-cpu")
    ws_cpu = WorkstationManager(cfg, reg, cli_cpu, BillingMeter(cfg.state_dir), TunnelManager(cfg, cli_cpu))  # type: ignore[arg-type]
    dl_free = ws_cpu.download_model("qwen2.5-7b", require_cpu=True)
    assert dl_free["session"] != cfg.prep_session
    assert dl_free["session"].endswith("-cpu")

    # Round 3 regressions:
    # 1) H2a: reused tunnel (reused=True) MUST NOT be stopped when deploy cancels!
    # 2) H2b: cancel BEFORE LAUNCH_RUNNER_BASH completes MUST NOT delete healthy prev deployment record!
    tunnel_stops: list[Any] = []

    class _FakeReusedTunnel:
        def status(self) -> dict[str, Any]:
            return {"running": False, "listening": False}

        def start(self, session: str, **kw: Any) -> dict[str, Any]:
            return {"pid": 4242, "session": session, "local_port": 8000, "reused": True}

        def stop(self, **kw: Any) -> dict[str, Any]:
            tunnel_stops.append(kw)
            return {"stopped": True}

    ws_r3 = WorkstationManager(cfg, reg, cli_h2, BillingMeter(cfg.state_dir), _FakeReusedTunnel())  # type: ignore[arg-type]
    ws_r3.save_deployment_state({"session": "reuse-t4", "endpoint": "ep-reuse", "instance_id": "healthy-prev-id"})

    ev_pre_launch = threading.Event()

    def _cancel_before_launch(session: str, script: str, **kw: Any) -> Any:
        if "SERVER_INSTANCE_ID" in script:
            ev_pre_launch.set()
            raise TaskCancelledError("cancelled before remote launch")
        return type("P", (), {"stdout": "", "stderr": "", "returncode": 0})()

    cli_pre = _ReuseCancelClient(created=False, exists=True, endpoint="ep-reuse")
    cli_pre.ssh_run = _cancel_before_launch  # type: ignore[method-assign]
    ws_pre = WorkstationManager(cfg, reg, cli_pre, BillingMeter(cfg.state_dir), _FakeReusedTunnel())  # type: ignore[arg-type]
    with pytest.raises(TaskCancelledError):
        ws_pre.deploy_model(
            "qwen2.5-7b",
            session="reuse-t4",
            gpu="T4",
            use_drive_cache=False,
            start_tunnel=True,
            reuse_only=True,
            expected_endpoint="ep-reuse",
            cancel_event=ev_pre_launch,
        )
    # Healthy previous deployment MUST remain intact!
    assert (ws_pre.load_deployment_state() or {}).get("instance_id") == "healthy-prev-id"

    # Reused tunnel MUST NOT be stopped on cancel during health check!
    ev_tun = threading.Event()
    cli_tun = _ReuseCancelClient(created=False, exists=True, endpoint="ep-reuse")
    cli_tun.ssh_run = lambda session, script, **kw: type("P", (), {"stdout": "", "stderr": "", "returncode": 0})()  # type: ignore[method-assign]
    ws_tun = WorkstationManager(
        cfg,
        reg,
        cli_tun,  # type: ignore[arg-type]
        BillingMeter(cfg.state_dir),
        _FakeReusedTunnel(),  # type: ignore[arg-type]
        health_verifier=lambda port, iid: (_ for _ in ()).throw(TaskCancelledError("cancelled during wait")),
    )
    tunnel_stops.clear()
    with pytest.raises(TaskCancelledError):
        ws_tun.deploy_model(
            "qwen2.5-7b",
            session="reuse-t4",
            gpu="T4",
            use_drive_cache=False,
            start_tunnel=True,
            reuse_only=True,
            expected_endpoint="ep-reuse",
            cancel_event=ev_tun,
        )
    assert tunnel_stops == []

    # 3) H3: Cached v1 while model spec requires v2 -> fail fast BEFORE start_machine (0 CCU)!
    reg.upsert(
        ModelSpec(
            key="qwen2.5-32b",
            name="Qwen2.5-32B v2",
            capability="chat",
            repo_id="Qwen/Qwen2.5-32B-Instruct",
            revision="v2",
            runtime="vllm",
            recommended_gpu="G4",
            min_vram_gb=68,
            disk_gb=65,
        ),
        overwrite=True,
    )
    started_g4: list[str] = []
    ws_rev = WorkstationManager(cfg, reg, cli_tun, BillingMeter(cfg.state_dir), _FakeReusedTunnel())  # type: ignore[arg-type]
    ws_rev.drive_cache.save(
        {
            "drive_root": ws_rev.drive_scope_root(),
            "models": [
                {
                    "key": "qwen2.5-32b",
                    "ready": True,
                    "repo_id": "Qwen/Qwen2.5-32B-Instruct",
                    "revision": "v1",
                    "size_gb": 65.0,
                }
            ],
            "datasets": [],
            "checkpoints": [],
        },
        account_fingerprint=None,
    )
    monkeypatch.setattr(ws_rev, "start_machine", lambda **kw: started_g4.append("CALLED"))
    with pytest.raises(ColabCLIError, match="revision_mismatch"):
        ws_rev.deploy_model("qwen2.5-32b", gpu="G4", use_drive_cache=True)
    assert started_g4 == []

    # Round 4 regressions:
    # 1) Reverting config back to v1 on a previously-mismatch v1 snapshot entry dynamically restores "ready"!
    from colab_studio.drive_cache import match_cached_model_entry

    st_back, _ = match_cached_model_entry(
        {"key": "qwen2.5-32b", "ready": False, "status": "mismatch", "repo_id": "Qwen/Qwen2.5-32B-Instruct", "revision": "v1"},
        expected_repo="Qwen/Qwen2.5-32B-Instruct",
        expected_revision="v1",
    )
    assert st_back == "ready"

    # 2) Cross-account out-of-order scans: Account A starts first, Account B commits second (even with partial_error=True!),
    # stale A arrives last -> disk keeps Account B AND A's caller gets A's own data (NEVER Account B's data!).
    s_a, v_a = m3_store.begin_full_scan()
    s_b, v_b = m3_store.begin_full_scan()
    m3_store.save(
        {"drive_root": "MyDrive/colab-studio", "partial_error": True, "models": [], "datasets": [{"name": "b_ds"}], "checkpoints": []},
        base_version=v_b,
        scan_seq=s_b,
        account_fingerprint="acct_B",
        full_scan=False,
    )
    ret_a = m3_store.save(
        {"drive_root": "MyDrive/colab-studio", "models": [], "datasets": [{"name": "a_ds"}], "checkpoints": []},
        base_version=v_a,
        scan_seq=s_a,
        account_fingerprint="acct_A",
    )
    assert ret_a["account_fingerprint"] == "acct_A"
    assert [d["name"] for d in ret_a["datasets"]] == ["a_ds"]
    loaded_b = m3_store.load(expected_drive_root="MyDrive/colab-studio", expected_account_fingerprint="acct_B")
    assert loaded_b["scanned"] is True and [d["name"] for d in loaded_b["datasets"]] == ["b_ds"]

    # 3) Legacy extension (empty fingerprint -> non-persisted live scan) STILL blocks G4 before start_machine!
    class _LegacyExtClient(_CancelClient):
        def drive_token_and_account(self) -> tuple[str, str]:
            return "legacy-tok", ""

        def drive_account_fingerprint(self, *, force_refresh: bool = False) -> str:
            return "acct_legacy"

    cli_leg = _LegacyExtClient(created=False, exists=True, endpoint="ep-leg")
    ws_leg = WorkstationManager(cfg, reg, cli_leg, BillingMeter(cfg.state_dir), _FakeReusedTunnel())  # type: ignore[arg-type]
    monkeypatch.setattr(
        prepare_mod,
        "scan_drive_via_api",
        lambda token, root, **kw: {
            "ok": True,
            "source": "drive_api",
            "drive_root": f"MyDrive/{root}",
            "drive_exists": True,
            "partial_error": False,
            "truncated": False,
            "models": [],
            "datasets": [],
            "checkpoints": [],
        },
    )
    started_leg: list[str] = []
    monkeypatch.setattr(ws_leg, "start_machine", lambda **kw: started_leg.append("CALLED"))
    with pytest.raises(ColabCLIError, match="已提前拦截"):
        ws_leg.deploy_model("qwen2.5-32b", gpu="G4", use_drive_cache=True)
    assert started_leg == []

    # 4) Old runner died & new runner crashed during LAUNCH_RUNNER_BASH -> dead prev_instance_id IS cleared!
    ws_crash = WorkstationManager(cfg, reg, cli_pre, BillingMeter(cfg.state_dir), _FakeReusedTunnel())  # type: ignore[arg-type]
    ws_crash.save_deployment_state({"session": "reuse-t4", "endpoint": "ep-reuse", "instance_id": "dead-prev-id"})

    def _crash_after_killing_old(session: str, script: str, **kw: Any) -> Any:
        if "SERVER_INSTANCE_ID" in script:
            raise ColabCLIError("new runner exited on boot")
        if "PREV_RUNNER_ALIVE" in script:
            return type("P", (), {"stdout": "PREV_RUNNER_ALIVE=0\n", "stderr": "", "returncode": 0})()
        return type("P", (), {"stdout": "", "stderr": "", "returncode": 0})()

    cli_pre.ssh_run = _crash_after_killing_old  # type: ignore[method-assign]
    with pytest.raises(ColabCLIError, match="new runner exited"):
        ws_crash.deploy_model(
            "qwen2.5-7b",
            session="reuse-t4",
            gpu="T4",
            use_drive_cache=False,
            start_tunnel=False,
            reuse_only=True,
            expected_endpoint="ep-reuse",
        )
    assert ws_crash.load_deployment_state() is None

    # 5) Web API: machine_up records session/gpu metadata for booting cards, and CPU rate matches real Colab 0.08 CCU/h
    app = create_app(
        settings=cfg,
        colab_client=cli_pre,  # type: ignore[arg-type]
    )
    with TestClient(app) as tc:
        ov = tc.get("/api/v1/overview").json()
        cpu_spec = next(g for g in ov["gpus"] if g["name"] == "CPU")
        assert cpu_spec["ccu_per_hour"] == 0.08
        up_resp = tc.post("/api/v1/machines/up", json={"session": "gpu-t4-meta", "gpu": "T4", "mount_drive": False})
        assert up_resp.status_code == 200
        up_task = up_resp.json()
        assert up_task["meta"]["session"] == "gpu-t4-meta"
        assert up_task["meta"]["gpu"] == "T4"


def test_network_route_probe_region_decoding_and_api_caching(tmp_path: Path) -> None:
    from colab_studio.colab_cli import SessionInfo, parse_session_line
    from colab_studio.network import (
        detect_google_proxy_route,
        parse_colab_endpoint_region,
        parse_recent_colab_allocations,
        redact_proxy_url,
    )

    # 1) Endpoint GCP region decoding covers real US & Asia clusters and ignores unknown IDs
    assert parse_colab_endpoint_region("gpu-t4-s-usw4a3-3a4g696x24n36") == {
        "region": "us-west4",
        "zone": "us-west4-a",
        "region_label": "美国·内华达 (us-west4)",
    }
    assert parse_colab_endpoint_region("m-s-ase1a0-v1lq62cm7dqc") == {
        "region": "asia-east1",
        "zone": "asia-east1-a",
        "region_label": "台湾·彰化 (asia-east1)",
    }
    assert parse_colab_endpoint_region("gpu-t4-s-ass1c0-1im0afxzljdqq") == {
        "region": "asia-southeast1",
        "zone": "asia-southeast1-c",
        "region_label": "新加坡 (asia-southeast1)",
    }
    assert parse_colab_endpoint_region("m-s-usc1c9-2fkno1etwfg4q")["region"] == "us-central1"
    assert parse_colab_endpoint_region("custom-unknown-ep") == {"region": "", "zone": "", "region_label": ""}

    # SessionInfo automatically populates region & region_label from endpoint
    parsed = parse_session_line("[gpu-t4] gpu-t4-s-usw4a3-3a4g696x24n36 | Hardware: T4 | Variant: GPU")
    assert parsed is not None
    assert parsed.region == "us-west4"
    assert parsed.zone == "us-west4-a"
    assert "美国·内华达" in parsed.region_label
    assert SessionInfo(name="x", exists=True, endpoint="m-s-use4a8-30jdm82yrfhe9").to_dict()["region"] == "us-east4"

    # 2) Proxy credential redaction
    assert redact_proxy_url("http://user:secret@127.0.0.1:7897") == "http://127.0.0.1:7897"
    assert redact_proxy_url("socks5://127.0.0.1:7897") == "socks5://127.0.0.1:7897"
    assert redact_proxy_url("") == ""

    # 3) Recent Colab allocations parsed cleanly from colab.log tail
    fake_log = tmp_path / "colab.log"
    fake_log.write_text(
        (
            "2026-12-07 18:09:43,000 - DEBUG - Response Body: )]}'\n"
            '{"assignments":[{"endpoint":"gpu-t4-s-usw4a3-2p6z","variant":1,"accelerator":"T4","runtimeProxyInfo":{"url":"https://8080-gpu-t4-s-usw4a3-2p6z.us-west4.prod.r.colab.dev"}}]}\n'
            "2026-12-07 18:28:51,000 - DEBUG - Response Body: )]}'\n"
            '{"assignments":[{"endpoint":"gpu-t4-s-ass1c0-1im0","variant":1,"accelerator":"NONE","runtimeProxyInfo":{"url":"https://8080-gpu-t4-s-ass1c0-1im0.asia-southeast1.prod.r.colab.dev"}}]}\n'
            "2026-12-07 20:20:39,000 - DEBUG - Response Body: )]}'\n"
            '{"assignments":[{"endpoint":"m-s-usc1c9-2fkn","variant":0,"accelerator":"NONE","runtimeProxyInfo":{"url":"https://8080-m-s-usc1c9-2fkn.us-central1.prod.r.colab.dev"}}]}\n'
        ),
        encoding="utf-8",
    )
    allocs = parse_recent_colab_allocations(log_path=fake_log, limit=5)
    assert [a["region"] for a in allocs] == ["us-central1", "asia-southeast1", "us-west4"]
    assert allocs[0]["hardware"] == "CPU"
    assert allocs[1]["hardware"] == "GPU"  # variant=1 + accelerator=NONE classified as GPU!
    assert allocs[2]["hardware"] == "T4"

    # 4) Google exit country probe: news.google.com 302 -> CA; HK -> restricted warning; fallback to youtube.com GL
    def _ca_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "news.google.com":
            return httpx.Response(302, headers={"location": "https://news.google.com/home?hl=en-CA&gl=CA&ceid=CA:en"})
        return httpx.Response(404)

    res_ca = detect_google_proxy_route(
        transport=httpx.MockTransport(_ca_handler),
        log_path=fake_log,
        proxy_url_override="http://alice:pw@127.0.0.1:7897",
    )
    assert res_ca["ok"] is True
    assert res_ca["google_country_code"] == "CA"
    assert res_ca["google_country_label"] == "加拿大 (CA)"
    assert res_ca["restricted_region"] is False
    assert res_ca["proxy_url"] == "http://127.0.0.1:7897"
    assert res_ca["recent_regions"] == ["us-central1", "asia-southeast1", "us-west4"]

    def _hk_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "news.google.com":
            return httpx.Response(302, headers={"location": "https://news.google.com/home?hl=en-GB&gl=HK&ceid=HK:en"})
        return httpx.Response(404)

    res_hk = detect_google_proxy_route(
        transport=httpx.MockTransport(_hk_handler),
        log_path=fake_log,
        proxy_url_override="",
    )
    assert res_hk["google_country_code"] == "HK"
    assert res_hk["restricted_region"] is True
    assert res_hk["warning"] and "区域限制" in res_hk["warning"]

    def _yt_only_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "news.google.com":
            return httpx.Response(429)
        if request.url.host == "www.youtube.com":
            return httpx.Response(200, text='<html>var ytcfg = {"GL":"HK","hl":"en"};</html>')
        return httpx.Response(404)

    # YouTube-only observation must NOT populate google_country_code or trigger a Colab warning
    res_yt_only = detect_google_proxy_route(
        transport=httpx.MockTransport(_yt_only_handler),
        log_path=fake_log,
        proxy_url_override="",
    )
    assert res_yt_only["ok"] is False
    assert res_yt_only["google_country_code"] == ""
    assert res_yt_only["restricted_region"] is False
    assert res_yt_only["warning"] is None
    assert res_yt_only["youtube_country_code"] == "HK"
    assert res_yt_only["youtube_country_label"] == "香港 (HK)"
    assert res_yt_only["probe_error"] and "YouTube" in res_yt_only["probe_error"]

    # 5) FastAPI /api/v1/network/route caches within TTL and refreshes on ?refresh=true
    calls = {"count": 0}

    def _fake_detector(_proxy_url: str) -> dict[str, object]:
        calls["count"] += 1
        return {
            "ok": True,
            "proxy_enabled": True,
            "proxy_url": "http://127.0.0.1:7897",
            "google_country_code": "US" if calls["count"] > 1 else "TW",
            "google_country_label": "美国 (US)" if calls["count"] > 1 else "台湾 (TW)",
            "restricted_region": False,
            "recent_regions": ["us-west4"],
            "recent_allocations": [],
        }

    models_file = tmp_path / "models.yaml"
    models_file.write_text((REPO_ROOT / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    cfg = load_settings(models_file=models_file, state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    app = create_app(settings=cfg, route_detector=_fake_detector)
    with TestClient(app) as tc:
        idx = tc.get("/")
        assert idx.status_code == 200
        assert "no-store" in (idx.headers.get("cache-control") or "").lower()

        r1 = tc.get("/api/v1/network/route")
        assert r1.status_code == 200 and r1.json()["google_country_code"] == "TW"
        r2 = tc.get("/api/v1/network/route")
        assert r2.status_code == 200 and r2.json()["google_country_code"] == "TW"
        assert calls["count"] == 1  # served from short cache
        r3 = tc.get("/api/v1/network/route?refresh=true")
        assert r3.status_code == 200 and r3.json()["google_country_code"] == "US"
        assert calls["count"] == 2

    # Live /api/v1/machines reconciles ONLY stale zombie meter records for the SAME pinned Colab account,
    # preserving entries belonging to another account!
    class _EmptyColabClient:
        def __init__(self) -> None:
            self.seen_pin: str = ""

        def active_colab_account_identity(self) -> tuple[str, str]:
            return "prof-a", "acct-a"

        def colab_account_fingerprint_for_profile(self, profile: str) -> str:
            return "acct-a" if profile == "prof-a" else ""

        def sessions(self, *, pin_account: str = "") -> list[object]:
            self.seen_pin = pin_account
            return []

    empty_cli = _EmptyColabClient()
    cfg_reconcile = load_settings(
        models_file=models_file, state_dir=tmp_path / "state_rec", output_dir=tmp_path / "out_rec"
    )
    app_rec = create_app(settings=cfg_reconcile, colab_client=empty_cli)  # type: ignore[arg-type]
    app_rec.state.meter.record_start(
        "zombie-t4", "T4", endpoint="ep-zombie", account_fingerprint="acct-a", now_ts=1_700_000_000.0
    )
    app_rec.state.meter.record_start(
        "other-acct-l4", "L4", endpoint="ep-other", account_fingerprint="acct-b", now_ts=1_700_000_000.0
    )
    assert len(app_rec.state.meter.active_sessions()) == 2
    with TestClient(app_rec) as tc:
        m_resp = tc.get("/api/v1/machines")
        assert m_resp.status_code == 200
        assert empty_cli.seen_pin == "prof-a"
        assert m_resp.json()["sessions"] == []
        remaining = m_resp.json()["meter_active"]
        assert [item["session"] for item in remaining] == ["other-acct-l4"]

    # Verify stop_machine holds `stop_<session>.lock` through tunnel teardown until settle_stop finishes,
    # so concurrent reconciliation cannot erase duration/CCU from the settlement report.
    class _StopRaceClient:
        def stop_session(self, session: str, **_kwargs: object) -> dict[str, object]:
            return {
                "session": session,
                "endpoint": "ep-stop-race",
                "endpoint_verified_gone": True,
                "hardware": "T4",
                "remaining_sessions": [],
                "usage": {"balance_ccu": 995.0, "rate_ccu_per_hour": 0.0},
                "usage_query_status": "ok",
            }

    app_stop = create_app(settings=cfg_reconcile, colab_client=_StopRaceClient())  # type: ignore[arg-type]
    app_stop.state.meter.record_start(
        "race-t4",
        "T4",
        endpoint="ep-stop-race",
        start_balance_ccu=1000.0,
        account_fingerprint="acct-a",
        now_ts=1_700_000_000.0,
    )
    reconcile_called = {"removed": None}
    orig_tunnel_status = app_stop.state.tunnel.status

    def _racy_tunnel_status() -> dict[str, object]:
        # Simulate `/api/v1/machines` reconciling right after `stop_session` released `session_race-t4.lock`!
        reconcile_called["removed"] = app_stop.state.meter.reconcile_live_sessions(
            [], current_account_fingerprint="acct-a", min_age_sec=60.0
        )
        return orig_tunnel_status()

    app_stop.state.tunnel.status = _racy_tunnel_status  # type: ignore[method-assign]
    stop_out = app_stop.state.workstation.stop_machine(session="race-t4")
    assert reconcile_called["removed"] == []
    assert stop_out["billing"]["elapsed_sec"] is not None
    assert stop_out["billing"]["estimated_ccu"] is not None
    assert stop_out["billing"]["balance_delta_ccu"] == pytest.approx(5.0, abs=0.002)

    # A -> B -> A active-account flip during start_machine():
    # 1) A client that CANNOT pin `pin_account` must leave `account_fingerprint == ""` (never wrongly attribute A).
    # 2) A client that pins `pin_account="prof-a"` binds allocation to prof-a (immune to active A -> B -> A flips),
    #    unless prof-a itself is replaced by another user identity!
    class _UnpinnedAbaClient:
        def __init__(self) -> None:
            self.active = "acct-a"

        def active_colab_account_identity(self) -> tuple[str, str]:
            return self.active, self.active

        def colab_account_fingerprint_for_profile(self, profile: str) -> str:
            return profile

        def usage(self) -> object:
            return type("U", (), {"balance_ccu": 1000.0})()

        def ensure_session(self, session: str, gpu: str, **kwargs: object) -> tuple[SessionInfo, bool]:
            # Unpinned client: active flips A -> B -> A so B allocated it while before/after both saw A
            self.active = "acct-b"
            self.active = "acct-a"
            info = SessionInfo(name=session, exists=True, endpoint="ep-flip-b", hardware=gpu, variant="GPU")
            on_locked = kwargs.get("on_locked")
            if callable(on_locked):
                on_locked(info, True)
            return info, True

        def exec_python(self, *_args: object, **_kwargs: object) -> object:
            return type("P", (), {"stdout": "", "stderr": "", "returncode": 0})()

    cfg_flip = load_settings(
        models_file=models_file, state_dir=tmp_path / "state_flip", output_dir=tmp_path / "out_flip"
    )
    app_flip = create_app(settings=cfg_flip, colab_client=_UnpinnedAbaClient())  # type: ignore[arg-type]
    app_flip.state.workstation.start_machine(session="flip-sess", gpu="T4", mount_drive=False)
    flip_entry = app_flip.state.meter.get_entry("flip-sess")
    assert flip_entry is not None
    assert flip_entry["account_fingerprint"] == ""
    assert app_flip.state.meter.reconcile_live_sessions([], current_account_fingerprint="acct-a", min_age_sec=0.0) == []

    class _PinnedAbaClient:
        def __init__(self) -> None:
            self.active_profile = "prof-a"
            self.profiles = {"prof-a": "fp-a", "prof-b": "fp-b"}
            self.seen_pin = ""

        def active_colab_account_identity(self) -> tuple[str, str]:
            return self.active_profile, self.profiles[self.active_profile]

        def colab_account_fingerprint_for_profile(self, profile: str) -> str:
            return self.profiles.get(profile, "")

        def usage(self) -> object:
            return type("U", (), {"balance_ccu": 1000.0})()

        def ensure_session(
            self, session: str, gpu: str, *, pin_account: str = "", **kwargs: object
        ) -> tuple[SessionInfo, bool]:
            self.seen_pin = pin_account
            # Even if active_profile flips A -> B -> A, pin_account stays "prof-a"!
            self.active_profile = "prof-b"
            self.active_profile = "prof-a"
            info = SessionInfo(name=session, exists=True, endpoint="ep-pinned-a", hardware=gpu, variant="GPU")
            on_locked = kwargs.get("on_locked")
            if callable(on_locked):
                on_locked(info, True)
            return info, True

        def exec_python(self, *_args: object, **_kwargs: object) -> object:
            return type("P", (), {"stdout": "", "stderr": "", "returncode": 0})()

    pinned_cli = _PinnedAbaClient()
    cfg_pin = load_settings(
        models_file=models_file, state_dir=tmp_path / "state_pin", output_dir=tmp_path / "out_pin"
    )
    app_pin = create_app(settings=cfg_pin, colab_client=pinned_cli)  # type: ignore[arg-type]
    app_pin.state.workstation.start_machine(session="pin-sess", gpu="T4", mount_drive=False)
    assert pinned_cli.seen_pin == "prof-a"
    pin_entry = app_pin.state.meter.get_entry("pin-sess")
    assert pin_entry is not None and pin_entry["account_fingerprint"] == "fp-a"


def test_network_route_security_proxy_semantics_public_logs_and_concurrency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import os
    import threading

    from colab_studio import network
    from colab_studio.network import (
        detect_google_proxy_route,
        get_effective_https_proxy,
        parse_recent_colab_allocations,
        redact_proxy_url,
    )

    # Clear proxy env vars for deterministic resolution tests
    for key in list(os.environ):
        if key.lower().endswith("_proxy") or key.lower() == "no_proxy":
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(network.urllib.request, "proxy_bypass", lambda _host: False)

    # 1) Requests-compatible proxy precedence + ensure_loopback_no_proxy parity
    from colab_studio.config import ensure_loopback_no_proxy

    # Clean env: ensure_loopback_no_proxy does NOT inject `no_proxy`, preserving OS system proxy lookup
    clean_cli_env = ensure_loopback_no_proxy({})
    assert "no_proxy" not in clean_cli_env and "NO_PROXY" not in clean_cli_env
    monkeypatch.setattr(network.urllib.request, "getproxies", lambda: {"https": "http://127.0.0.1:7897"})
    assert get_effective_https_proxy() == "http://127.0.0.1:7897"

    # Only HTTP_PROXY set: HTTPS URL must NOT fall back to HTTP_PROXY
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:8001")
    assert get_effective_https_proxy() == ""
    monkeypatch.delenv("HTTP_PROXY", raising=False)

    # Only ALL_PROXY set: HTTPS URL uses ALL_PROXY
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:1080")
    assert get_effective_https_proxy() == "socks5://127.0.0.1:1080"

    # HTTPS_PROXY overrides ALL_PROXY
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7897")
    assert get_effective_https_proxy() == "http://127.0.0.1:7897"

    # Uppercase NO_PROXY=google.com must NOT be shadowed by lowercase loopback-only no_proxy
    monkeypatch.setenv("NO_PROXY", "google.com")
    cli_env_upper = ensure_loopback_no_proxy()
    assert "google.com" in cli_env_upper["no_proxy"]
    assert get_effective_https_proxy() == ""

    # Wildcard NO_PROXY=* stays "*" so urllib/Requests still honors wildcard bypass,
    # whereas trailing-comma / whitespace / mixed lists stay non-global (NOT rewritten to "*").
    monkeypatch.setenv("NO_PROXY", "*")
    assert ensure_loopback_no_proxy()["no_proxy"] == "*"
    assert get_effective_https_proxy() == ""

    for non_global in ("*,", " * ", ",*", "*,localhost"):
        monkeypatch.setenv("NO_PROXY", non_global)
        assert ensure_loopback_no_proxy()["no_proxy"] != "*"
        assert get_effective_https_proxy() == "http://127.0.0.1:7897"

    # Mixed-case empty override `HTTPS_proxy=""` clears uppercase `HTTPS_PROXY` (CPython urllib semantics)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.setenv("HTTPS_proxy", "")
    assert get_effective_https_proxy() == "socks5://127.0.0.1:1080"  # fell back to ALL_PROXY
    monkeypatch.delenv("ALL_PROXY", raising=False)
    assert get_effective_https_proxy() == ""
    monkeypatch.delenv("HTTPS_proxy", raising=False)

    # Port-qualified `no_proxy=google.com:443` must NOT bypass `https://colab.research.google.com` (Requests semantics)
    monkeypatch.setenv("no_proxy", "google.com:443")
    assert get_effective_https_proxy() == "http://127.0.0.1:7897"

    monkeypatch.setenv("no_proxy", "localhost, example.com")
    assert get_effective_https_proxy() == "http://127.0.0.1:7897"
    monkeypatch.setenv("no_proxy", "localhost, .google.com")
    assert get_effective_https_proxy() == ""

    for key in ("HTTPS_PROXY", "ALL_PROXY", "no_proxy", "NO_PROXY"):
        monkeypatch.delenv(key, raising=False)

    # 2) Credential-safe error paths: unsupported scheme + malformed URL + 503 never leak credentials/query tokens
    assert redact_proxy_url("http://user:pw@127.0.0.1:notaport?token=tok999") == ""
    res_bad_scheme = detect_google_proxy_route(
        proxy_url_override="ftp://alice:supersecret@127.0.0.1:9999?token=tok999",
        log_path=tmp_path / "missing.log",
    )
    assert res_bad_scheme["ok"] is False
    assert res_bad_scheme["proxy_url"] == "ftp://127.0.0.1:9999"
    assert res_bad_scheme["probe_error"]
    for leaked in ("alice", "supersecret", "tok999"):
        assert leaked not in res_bad_scheme["probe_error"]

    res_bad_url = detect_google_proxy_route(
        proxy_url_override="http://bob:pwsecret@127.0.0.1:notaport?token=tok888",
        log_path=tmp_path / "missing.log",
    )
    assert res_bad_url["ok"] is False
    assert res_bad_url["proxy_url"] == ""
    assert res_bad_url["probe_error"]
    for leaked in ("bob", "pwsecret", "tok888"):
        assert leaked not in res_bad_url["probe_error"]

    # 3) Offline SOCKS client construction (proves httpx[socks] / socksio works in standard install) & trust_env=False
    constructed: list[dict[str, object]] = []
    real_client_cls = httpx.Client

    def _recording_client(*args: object, **kwargs: object) -> httpx.Client:
        constructed.append(dict(kwargs))
        client = real_client_cls(*args, **kwargs)

        def _fake_get(url: str, **_kw: object) -> httpx.Response:
            return httpx.Response(302, headers={"location": "https://news.google.com/home?hl=en-GB&gl=JP&ceid=JP:en"})

        client.get = _fake_get  # type: ignore[method-assign]
        return client

    monkeypatch.setattr(network.httpx, "Client", _recording_client)
    res_socks = detect_google_proxy_route(
        proxy_url_override="socks5://carol:s3cr3t@127.0.0.1:1080",
        log_path=tmp_path / "missing.log",
    )
    assert res_socks["ok"] is True
    assert res_socks["google_country_code"] == "JP"
    assert res_socks["proxy_url"] == "socks5://127.0.0.1:1080"
    assert constructed[-1]["proxy"] == "socks5://carol:s3cr3t@127.0.0.1:1080"
    assert constructed[-1]["trust_env"] is False
    monkeypatch.setattr(network.httpx, "Client", real_client_cls)

    # 4) Safe log reader: rejects leaf symlink, parent symlink, FIFO, caps tail reads, and parses public API runtimes
    real_dir = tmp_path / "real_logs"
    real_dir.mkdir()
    public_log = real_dir / "colab.log"
    public_log.write_text(
        (
            "2026-12-08 09:00:00,000 - colab_cli.client - DEBUG - Response Body: {\n"
            '  "nextPageToken": "page-2",\n'
            '  "runtimes": [\n'
            "    {\n"
            '      "name": "runtimes/gpu-l4-s-use4b1-abc123",\n'
            '      "connectionInfo": {\n'
            '        "url": "https://8080-gpu-l4-s-use4b1-abc123.us-east4.prod.r.colab.dev",\n'
            '        "token": "tok",\n'
            '        "expireTime": "2026-12-08T12:00:00Z"\n'
            "      },\n"
            '      "runtimeSpec": {\n'
            '        "variant": "VARIANT_GPU",\n'
            '        "accelerator": "L4",\n'
            '        "shape": "SHAPE_STANDARD"\n'
            "      }\n"
            "    }\n"
            "  ]\n"
            "}\n"
        ),
        encoding="utf-8",
    )
    pub_allocs = parse_recent_colab_allocations(log_path=public_log, limit=5)
    assert len(pub_allocs) == 1
    assert pub_allocs[0]["endpoint"] == "gpu-l4-s-use4b1-abc123"
    assert pub_allocs[0]["hardware"] == "L4"
    assert pub_allocs[0]["region"] == "us-east4"
    assert pub_allocs[0]["zone"] == "us-east4-b"
    assert pub_allocs[0]["seen_at"] == "2026-12-08 09:00:00"

    leaf_link = tmp_path / "leaf_link.log"
    leaf_link.symlink_to(public_log)
    assert parse_recent_colab_allocations(log_path=leaf_link) == []

    dir_link = tmp_path / "dir_link"
    dir_link.symlink_to(real_dir)
    assert parse_recent_colab_allocations(log_path=dir_link / "colab.log") == []

    fifo_path = tmp_path / "pipe.log"
    os.mkfifo(fifo_path)
    assert parse_recent_colab_allocations(log_path=fifo_path) == []

    big_log = tmp_path / "big.log"
    # Padding > 512 KiB before a tail entry verifies bounded tail read
    padding = ("2026-12-01 00:00:00 - DEBUG - padding line\n" * 16000)
    tail_entry = (
        "2026-12-08 11:00:00,000 - DEBUG - Response Body: )]}'\n"
        '{"assignments":[{"endpoint":"gpu-t4-s-usw1a0-tail","variant":1,"accelerator":"T4"}]}\n'
    )
    big_log.write_text(padding + tail_entry, encoding="utf-8")
    assert big_log.stat().st_size > network._MAX_LOG_TAIL_BYTES
    tail_allocs = parse_recent_colab_allocations(log_path=big_log, limit=5)
    assert len(tail_allocs) == 1 and tail_allocs[0]["region"] == "us-west1"

    # 5) Concurrency + credential-fingerprint cache invalidation + 503 non-leakage on /api/v1/network/route
    active_proxy = {"url": "http://user-a:pwA@127.0.0.1:7897"}
    monkeypatch.setattr(network.urllib.request, "getproxies", lambda: {"https": active_proxy["url"]})

    a_started = threading.Event()
    release_a = threading.Event()
    detector_calls: list[str] = []

    def _racy_detector(proxy_url: str) -> dict[str, object]:
        detector_calls.append(proxy_url)
        if "user-a" in proxy_url:
            a_started.set()
            release_a.wait(timeout=5.0)
            return {"ok": True, "google_country_code": "US", "proxy_url": "http://127.0.0.1:7897"}
        return {"ok": True, "google_country_code": "JP", "proxy_url": "http://127.0.0.1:7897"}

    models_file = tmp_path / "models.yaml"
    models_file.write_text((REPO_ROOT / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    cfg = load_settings(models_file=models_file, state_dir=tmp_path / "state2", output_dir=tmp_path / "out2")
    app = create_app(settings=cfg, route_detector=_racy_detector)

    async def _run_concurrency_probe() -> None:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
            task_a = asyncio.create_task(ac.get("/api/v1/network/route"))
            while not a_started.is_set():
                await asyncio.sleep(0.01)

            # Switch proxy credentials at the SAME host:port while A is still in flight
            active_proxy["url"] = "http://user-b:pwB@127.0.0.1:7897"
            resp_b = await ac.get("/api/v1/network/route?refresh=true")
            assert resp_b.status_code == 200
            assert resp_b.json()["google_country_code"] == "JP"

            # Now let slow probe A finish; it must NOT overwrite B's cache
            release_a.set()
            resp_a = await task_a
            assert resp_a.status_code == 200
            assert resp_a.json()["google_country_code"] == "US"

            # Subsequent cached read must still serve B (JP), not A (US)
            resp_cached = await ac.get("/api/v1/network/route")
            assert resp_cached.status_code == 200
            assert resp_cached.json()["google_country_code"] == "JP"

            # Credential change on same host:port invalidates cache without ?refresh=true
            active_proxy["url"] = "http://user-c:pwC@127.0.0.1:7897"
            resp_c = await ac.get("/api/v1/network/route")
            assert resp_c.status_code == 200
            assert len(detector_calls) == 3

    asyncio.run(_run_concurrency_probe())

    # 6) Cache-hit snapshot race: pausing in log read must still return the matched proxy A payload, not B
    from colab_studio import web as web_mod

    cache_race_proxy = {"url": "http://127.0.0.1:7897"}
    monkeypatch.setattr(network.urllib.request, "getproxies", lambda: {"https": cache_race_proxy["url"]})
    log_read_entered = threading.Event()
    log_read_release = threading.Event()

    def _fake_default_detect(*, proxy_url_override: str | None = None, **_kwargs: object) -> dict[str, object]:
        resolved = cache_race_proxy["url"] if proxy_url_override is None else proxy_url_override
        is_b = resolved.endswith(":7898")
        return {
            "ok": True,
            "proxy_enabled": bool(resolved),
            "proxy_url": resolved,
            "google_country_code": "JP" if is_b else "US",
            "google_country_label": "日本 (JP)" if is_b else "美国 (US)",
            "restricted_region": False,
            "recent_regions": [],
            "recent_allocations": [],
        }

    def _blocking_allocs(*_args: object, **_kwargs: object) -> list[dict[str, str]]:
        log_read_entered.set()
        log_read_release.wait(timeout=5.0)
        return []

    monkeypatch.setattr(web_mod, "detect_google_proxy_route", _fake_default_detect)
    monkeypatch.setattr(web_mod, "parse_recent_colab_allocations", _blocking_allocs)
    app_snap = create_app(settings=cfg)

    async def _run_cache_snapshot_race() -> None:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_snap), base_url="http://test") as ac:
            r_init = await ac.get("/api/v1/network/route")
            assert r_init.status_code == 200 and r_init.json()["google_country_code"] == "US"

            # Trigger cache hit for proxy A; it blocks while reading recent allocations
            hit_task = asyncio.create_task(ac.get("/api/v1/network/route"))
            while not log_read_entered.is_set():
                await asyncio.sleep(0.01)

            # Switch to proxy B and refresh, replacing route_cache_payload with JP
            cache_race_proxy["url"] = "http://127.0.0.1:7898"
            r_refresh = await ac.get("/api/v1/network/route?refresh=true")
            assert r_refresh.status_code == 200 and r_refresh.json()["google_country_code"] == "JP"

            # Release the paused cache hit; it MUST still return proxy A's snapshot (US), not B (JP)
            log_read_release.set()
            r_hit = await hit_task
            assert r_hit.status_code == 200
            assert r_hit.json()["google_country_code"] == "US"
            assert r_hit.json()["proxy_url"] == "http://127.0.0.1:7897"

    asyncio.run(_run_cache_snapshot_race())

    # 7) A -> B -> A proxy flip during dispatch must still probe & cache A (never B under A's fingerprint)
    aba_proxy = {"url": "http://127.0.0.1:7897"}
    monkeypatch.setattr(network.urllib.request, "getproxies", lambda: {"https": aba_proxy["url"]})
    seen_overrides: list[str | None] = []

    def _aba_detect(*, proxy_url_override: str | None = None, **_kwargs: object) -> dict[str, object]:
        seen_overrides.append(proxy_url_override)
        # Simulate external flip to B and back to A while worker is running
        aba_proxy["url"] = "http://127.0.0.1:7898"
        aba_proxy["url"] = "http://127.0.0.1:7897"
        return {
            "ok": True,
            "proxy_enabled": bool(proxy_url_override),
            "proxy_url": proxy_url_override or "",
            "google_country_code": "US" if (proxy_url_override or "").endswith(":7897") else "JP",
            "google_country_label": "美国 (US)",
            "restricted_region": False,
            "recent_regions": [],
            "recent_allocations": [],
        }

    monkeypatch.setattr(web_mod, "detect_google_proxy_route", _aba_detect)
    monkeypatch.setattr(web_mod, "parse_recent_colab_allocations", lambda **_kw: [])
    app_aba = create_app(settings=cfg)
    with TestClient(app_aba) as tc:
        r_aba = tc.get("/api/v1/network/route")
        assert r_aba.status_code == 200
        assert r_aba.json()["proxy_url"] == "http://127.0.0.1:7897"
        assert r_aba.json()["google_country_code"] == "US"
        assert seen_overrides == ["http://127.0.0.1:7897"]

    # Also verify injected route_detector receives the captured proxy A (cannot cache B under A on A -> B -> A flip)
    injected_seen: list[str] = []

    def _aba_injected(proxy_url: str) -> dict[str, object]:
        injected_seen.append(proxy_url)
        aba_proxy["url"] = "http://127.0.0.1:7898"
        aba_proxy["url"] = "http://127.0.0.1:7897"
        return {
            "ok": True,
            "proxy_enabled": bool(proxy_url),
            "proxy_url": proxy_url,
            "google_country_code": "US" if proxy_url.endswith(":7897") else "JP",
            "google_country_label": "美国 (US)",
            "restricted_region": False,
            "recent_regions": [],
            "recent_allocations": [],
        }

    app_aba_inj = create_app(settings=cfg, route_detector=_aba_injected)
    with TestClient(app_aba_inj) as tc:
        r_aba_inj = tc.get("/api/v1/network/route")
        assert r_aba_inj.status_code == 200
        assert r_aba_inj.json()["google_country_code"] == "US"
        assert injected_seen == ["http://127.0.0.1:7897"]

    # 503 error detail never exposes raw exception strings containing credentials
    def _exploding_detector(_proxy_url: str) -> dict[str, object]:
        raise RuntimeError("boom http://secretuser:secretpass@127.0.0.1:7897?token=topsecret")

    app_err = create_app(settings=cfg, route_detector=_exploding_detector)
    with TestClient(app_err) as tc:
        r_err = tc.get("/api/v1/network/route")
        assert r_err.status_code == 503
        detail = r_err.json()["detail"]
        for secret in ("secretuser", "secretpass", "topsecret", "boom"):
            assert secret not in detail


def test_delete_image_history_end_to_end_and_security(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import os

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(12, 34, 56)).save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    models_copy = tmp_path / "models.yaml"
    models_copy.write_text((REPO_ROOT / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    out_dir = tmp_path / "outputs"
    cfg = load_settings(models_file=models_copy, state_dir=tmp_path / "state", output_dir=out_dir)

    counter = {"n": 0}

    def _gen_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/generate":
            counter["n"] += 1
            return httpx.Response(
                200,
                json={
                    "image_base64": png_b64,
                    "seed": 100 + counter["n"],
                    "elapsed_sec": 1.25,
                    "model": "stabilityai/stable-diffusion-xl-base-1.0",
                    "model_key": "sdxl-base",
                },
            )
        return httpx.Response(404)

    app = create_app(settings=cfg, transport=httpx.MockTransport(_gen_handler))
    with TestClient(app) as tc:
        # 1) Missing history file returns 404
        assert tc.delete("/api/history/20261209_120000_abcdef").status_code == 404

        # 2) Generate two real images and verify deleting one removes record + PNG while keeping the other
        r1 = tc.post("/api/generate", json={"prompt": "first prompt"})
        r2 = tc.post("/api/generate", json={"prompt": "second prompt"})
        assert r1.status_code == 200 and r2.status_code == 200
        rec1 = r1.json()
        rec2 = r2.json()
        p1 = Path(rec1["image_file"])
        p2 = Path(rec2["image_file"])
        assert p1.exists() and p2.exists()

        del1 = tc.delete(f"/api/history/{rec1['id']}")
        assert del1.status_code == 200
        body1 = del1.json()
        assert body1["deleted"] is True
        assert body1["id"] == rec1["id"]
        assert body1["file_deleted"] is True
        assert body1["remaining"] == 1
        assert not p1.exists()
        assert p2.exists()
        assert tc.get(rec1["image_url"]).status_code == 404
        assert tc.get(rec2["image_url"]).status_code == 200

        hist = tc.get("/api/history").json()
        assert [item["id"] for item in hist] == [rec2["id"]]

        # Deleting the same ID again returns 404
        assert tc.delete(f"/api/history/{rec1['id']}").status_code == 404

        # 3) Path traversal / invalid IDs are rejected and touch nothing
        for bad_id in (".hidden", "bad%20id", "..%5Csecret", "a" * 129):
            r_bad = tc.delete(f"/api/history/{bad_id}")
            assert r_bad.status_code == 400, (bad_id, r_bad.status_code, r_bad.text)
        assert tc.delete("/api/history/..%2Fsecret").status_code in (400, 404)
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc_info:
            app.state.inference._delete_image_sync("../secret")
        assert exc_info.value.status_code == 400
        assert p2.exists()

        # 4) Orphaned JSONL record (file already absent on disk) still deletes cleanly
        orphan_id = "20261209_120100_orphan"
        append_jsonl_safe(
            out_dir / "history.jsonl",
            json.dumps(
                {
                    "id": orphan_id,
                    "kind": "image",
                    "prompt": "orphan",
                    "image_url": f"/images/{orphan_id}.png",
                    "image_file": str(out_dir / "images" / f"{orphan_id}.png"),
                }
            ),
        )
        r_orphan = tc.delete(f"/api/history/{orphan_id}")
        assert r_orphan.status_code == 200
        assert r_orphan.json()["file_deleted"] is False

        # 5) Shared filename: deleting one record preserves the PNG still referenced by another
        shared_png = out_dir / "images" / "shared_img.png"
        shared_png.write_bytes(base64.b64decode(png_b64))
        for sid in ("shared_rec_1", "shared_rec_2"):
            append_jsonl_safe(
                out_dir / "history.jsonl",
                json.dumps(
                    {
                        "id": sid,
                        "kind": "image",
                        "prompt": sid,
                        "image_url": "/images/shared_img.png",
                        "image_file": str(shared_png),
                    }
                ),
            )
        r_sh1 = tc.delete("/api/history/shared_rec_1")
        assert r_sh1.status_code == 200
        assert r_sh1.json()["file_deleted"] is False
        assert shared_png.exists()

        # Deleting the second record removes the now-unreferenced file
        r_sh2 = tc.delete("/api/history/shared_rec_2")
        assert r_sh2.status_code == 200
        assert r_sh2.json()["file_deleted"] is True
        assert not shared_png.exists()

        # 6) Symlink target inside images_dir is refused with 400 (neither target nor record deleted)
        outside = tmp_path / "outside_secret.png"
        outside.write_bytes(b"SECRET")
        sym_png = out_dir / "images" / "sym_rec.png"
        sym_png.symlink_to(outside)
        append_jsonl_safe(
            out_dir / "history.jsonl",
            json.dumps(
                {
                    "id": "sym_rec",
                    "kind": "image",
                    "prompt": "symlink",
                    "image_url": "/images/sym_rec.png",
                    "image_file": str(sym_png),
                }
            ),
        )
        r_sym = tc.delete("/api/history/sym_rec")
        assert r_sym.status_code == 400
        assert outside.exists() and outside.read_bytes() == b"SECRET"
        assert sym_png.is_symlink()
        assert any(item["id"] == "sym_rec" for item in tc.get("/api/history").json())
        sym_png.unlink()

        # 7) Tampered image_url traversal in history record is refused with 400
        append_jsonl_safe(
            out_dir / "history.jsonl",
            json.dumps(
                {
                    "id": "evil_url_rec",
                    "kind": "image",
                    "prompt": "evil",
                    "image_url": "/images/../outside_secret.png",
                }
            ),
        )
        r_evil = tc.delete("/api/history/evil_url_rec")
        assert r_evil.status_code == 400
        assert outside.exists()

        # 8) Unlink failure rolls back history.jsonl and hides raw OS path
        def _fail_unlink(*_args: object, **_kwargs: object) -> None:
            raise PermissionError(13, "Permission denied", str(p2))

        with monkeypatch.context() as mp:
            mp.setattr(os, "unlink", _fail_unlink)
            r_perm = tc.delete(f"/api/history/{rec2['id']}")
        assert r_perm.status_code == 500
        assert str(p2) not in r_perm.json()["detail"]
        assert p2.exists()
        assert any(item["id"] == rec2["id"] for item in tc.get("/api/history").json())

    # 9) Symlinked images_dir itself is refused with 400
    out_sym = tmp_path / "outputs_sym"
    real_dir = tmp_path / "real_images_outside"
    real_dir.mkdir(parents=True)
    victim = real_dir / "victim.png"
    victim.write_bytes(b"KEEP_ME")
    out_sym.mkdir(parents=True)
    (out_sym / "images").symlink_to(real_dir)
    append_jsonl_safe(
        out_sym / "history.jsonl",
        json.dumps({"id": "dir_sym_rec", "kind": "image", "image_url": "/images/victim.png"}),
    )
    cfg_sym = load_settings(models_file=models_copy, state_dir=tmp_path / "state_sym", output_dir=out_sym)
    app_sym = create_app(settings=cfg_sym)
    with TestClient(app_sym) as tc_sym:
        r_dir_sym = tc_sym.delete("/api/history/dir_sym_rec")
        assert r_dir_sym.status_code == 400
        assert victim.exists()

    # 10) Regression tests for Astra Round 1 findings
    out_r2 = tmp_path / "outputs_r2"
    cfg_r2 = load_settings(models_file=models_copy, state_dir=tmp_path / "state_r2", output_dir=out_r2)
    app_r2 = create_app(settings=cfg_r2, transport=httpx.MockTransport(_gen_handler))
    with TestClient(app_r2) as tc2:
        imgs_r2 = out_r2 / "images"
        hist_r2 = out_r2 / "history.jsonl"

        # 10a) Duplicate IDs rejected with 409 before touching history or either PNG
        dup_a = imgs_r2 / "dup_a.png"
        dup_b = imgs_r2 / "dup_b.png"
        dup_a.write_bytes(base64.b64decode(png_b64))
        dup_b.write_bytes(base64.b64decode(png_b64))
        append_jsonl_safe(
            hist_r2,
            json.dumps({"id": "dup_id", "prompt": "first", "image_url": "/images/dup_a.png", "image_file": str(dup_a)}),
        )
        append_jsonl_safe(
            hist_r2,
            json.dumps({"id": "dup_id", "prompt": "second", "image_url": "/images/dup_b.png", "image_file": str(dup_b)}),
        )
        r_dup = tc2.delete("/api/history/dup_id")
        assert r_dup.status_code == 409
        assert dup_a.exists() and dup_b.exists()
        assert len([x for x in tc2.get("/api/history").json() if x["id"] == "dup_id"]) == 2

        # 10b) Filesystem identity shared-file protection (case alias on case-insensitive FS + hardlink everywhere)
        case_file = imgs_r2 / "CaseShared.png"
        case_file.write_bytes(base64.b64decode(png_b64))
        if (imgs_r2 / "caseshared.png").exists() and os.path.samefile(case_file, imgs_r2 / "caseshared.png"):
            append_jsonl_safe(
                hist_r2,
                json.dumps(
                    {
                        "id": "case_upper",
                        "prompt": "upper",
                        "image_url": "/images/CaseShared.png",
                        "image_file": str(imgs_r2 / "CaseShared.png"),
                    }
                ),
            )
            append_jsonl_safe(
                hist_r2,
                json.dumps(
                    {
                        "id": "case_lower",
                        "prompt": "lower",
                        "image_url": "/images/caseshared.png",
                        "image_file": str(imgs_r2 / "caseshared.png"),
                    }
                ),
            )
            r_case = tc2.delete("/api/history/case_upper")
            assert r_case.status_code == 200
            assert r_case.json()["file_deleted"] is False
            assert case_file.exists()
            assert tc2.get("/images/caseshared.png").status_code == 200

        hl_a = imgs_r2 / "hardlink_a.png"
        hl_b = imgs_r2 / "hardlink_b.png"
        hl_a.write_bytes(base64.b64decode(png_b64))
        os.link(hl_a, hl_b)
        append_jsonl_safe(
            hist_r2,
            json.dumps({"id": "hl_1", "prompt": "hl1", "image_url": "/images/hardlink_a.png", "image_file": str(hl_a)}),
        )
        append_jsonl_safe(
            hist_r2,
            json.dumps({"id": "hl_2", "prompt": "hl2", "image_url": "/images/hardlink_b.png", "image_file": str(hl_b)}),
        )
        r_hl = tc2.delete("/api/history/hl_1")
        assert r_hl.status_code == 200
        assert r_hl.json()["file_deleted"] is False
        assert hl_a.exists() and hl_b.exists()

        # 10b-ii) Retained URL-only records with query string (?v=1) or normalized dot segments (/images/./...) protect the PNG
        q_png = imgs_r2 / "shared_query.png"
        q_png.write_bytes(base64.b64decode(png_b64))
        append_jsonl_safe(
            hist_r2,
            json.dumps({"id": "q_plain", "prompt": "plain", "image_url": "/images/shared_query.png"}),
        )
        append_jsonl_safe(
            hist_r2,
            json.dumps({"id": "q_ver", "prompt": "versioned", "image_url": "/images/shared_query.png?v=1"}),
        )
        r_q = tc2.delete("/api/history/q_plain")
        assert r_q.status_code == 200
        assert r_q.json()["file_deleted"] is False
        assert q_png.exists()
        assert tc2.get("/images/shared_query.png?v=1").status_code == 200

        dot_png = imgs_r2 / "dot_shared.png"
        dot_png.write_bytes(base64.b64decode(png_b64))
        append_jsonl_safe(
            hist_r2,
            json.dumps({"id": "dot_plain", "prompt": "plain", "image_url": "/images/dot_shared.png"}),
        )
        append_jsonl_safe(
            hist_r2,
            json.dumps({"id": "dot_rel", "prompt": "dot", "image_url": "/images/./dot_shared.png"}),
        )
        r_dot = tc2.delete("/api/history/dot_plain")
        assert r_dot.status_code == 200
        assert r_dot.json()["file_deleted"] is False
        assert dot_png.exists()
        assert tc2.get("/images/./dot_shared.png").status_code == 200

        # 10b-iii) Surviving symlink inside images_dir pointing to the target PNG protects the PNG
        sym_target = imgs_r2 / "sym_kept_target.png"
        sym_alias = imgs_r2 / "sym_kept_alias.png"
        sym_target.write_bytes(base64.b64decode(png_b64))
        sym_alias.symlink_to(sym_target.name)
        append_jsonl_safe(
            hist_r2,
            json.dumps(
                {
                    "id": "sym_kept_orig",
                    "prompt": "orig",
                    "image_url": "/images/sym_kept_target.png",
                    "image_file": str(sym_target),
                }
            ),
        )
        append_jsonl_safe(
            hist_r2,
            json.dumps({"id": "sym_kept_alias", "prompt": "alias", "image_url": "/images/sym_kept_alias.png"}),
        )
        r_sym_kept = tc2.delete("/api/history/sym_kept_orig")
        assert r_sym_kept.status_code == 200
        assert r_sym_kept.json()["file_deleted"] is False
        assert sym_target.exists()
        assert tc2.get("/images/sym_kept_alias.png").status_code == 200

        # 10b-iv) Surviving percent-encoded / spaced alias (/images/My%20Cover.png) protects the PNG
        space_target = imgs_r2 / "space_target.png"
        space_alias = imgs_r2 / "My Cover.png"
        space_target.write_bytes(base64.b64decode(png_b64))
        space_alias.symlink_to(space_target.name)
        append_jsonl_safe(
            hist_r2,
            json.dumps(
                {
                    "id": "space_orig",
                    "prompt": "orig",
                    "image_url": "/images/space_target.png",
                    "image_file": str(space_target),
                }
            ),
        )
        append_jsonl_safe(
            hist_r2,
            json.dumps({"id": "space_alias", "prompt": "cover", "image_url": "/images/My%20Cover.png"}),
        )
        r_space = tc2.delete("/api/history/space_orig")
        assert r_space.status_code == 200
        assert r_space.json()["file_deleted"] is False
        assert space_target.exists()
        assert tc2.get("/images/My%20Cover.png").status_code == 200

        # 10b-v) Shared symlink target is still refused with 400 and leaves both rows untouched
        shared_sym_outside = tmp_path / "shared_sym_outside.png"
        shared_sym_outside.write_bytes(b"KEEP")
        shared_sym = imgs_r2 / "shared_sym.png"
        shared_sym.symlink_to(shared_sym_outside)
        append_jsonl_safe(
            hist_r2,
            json.dumps(
                {
                    "id": "shared_sym_1",
                    "prompt": "sym1",
                    "image_url": "/images/shared_sym.png",
                    "image_file": str(shared_sym),
                }
            ),
        )
        append_jsonl_safe(
            hist_r2,
            json.dumps(
                {
                    "id": "shared_sym_2",
                    "prompt": "sym2",
                    "image_url": "/images/shared_sym.png",
                    "image_file": str(shared_sym),
                }
            ),
        )
        assert tc2.delete("/api/history/shared_sym_1").status_code == 400
        surviving_ids = {item["id"] for item in tc2.get("/api/history").json()}
        assert {"shared_sym_1", "shared_sym_2"}.issubset(surviving_ids)
        assert shared_sym.is_symlink() and shared_sym_outside.exists()

        # 10c) Literal Unicode U+2028 / U+2029 in prompt works identically in GET and DELETE
        u_prompt = "line1\u2028line2\u2029end"
        ru1 = tc2.post("/api/generate", json={"prompt": u_prompt})
        ru2 = tc2.post("/api/generate", json={"prompt": "normal prompt"})
        assert ru1.status_code == 200 and ru2.status_code == 200
        u_rec1 = ru1.json()
        u_rec2 = ru2.json()
        assert any(item.get("prompt") == u_prompt for item in tc2.get("/api/history").json())
        assert tc2.delete(f"/api/history/{u_rec2['id']}").status_code == 200
        assert any(
            item["id"] == u_rec1["id"] and item.get("prompt") == u_prompt
            for item in tc2.get("/api/history").json()
        )
        assert tc2.delete(f"/api/history/{u_rec1['id']}").status_code == 200
        assert not Path(u_rec1["image_file"]).exists()

        # 10d) Conflicting image_url vs image_file and non-PNG filenames are rejected with 400
        f_a = imgs_r2 / "conflict_a.png"
        f_b = imgs_r2 / "conflict_b.png"
        f_txt = imgs_r2 / "notes.txt"
        f_a.write_bytes(base64.b64decode(png_b64))
        f_b.write_bytes(base64.b64decode(png_b64))
        f_txt.write_text("do not delete", encoding="utf-8")
        append_jsonl_safe(
            hist_r2,
            json.dumps(
                {
                    "id": "conflict_rec",
                    "prompt": "conflict",
                    "image_url": "/images/conflict_a.png",
                    "image_file": str(f_b),
                }
            ),
        )
        append_jsonl_safe(
            hist_r2,
            json.dumps(
                {
                    "id": "outside_file_rec",
                    "prompt": "outside",
                    "image_url": "/images/conflict_a.png",
                    "image_file": str(tmp_path / "conflict_a.png"),
                }
            ),
        )
        append_jsonl_safe(
            hist_r2,
            json.dumps({"id": "non_png_rec", "prompt": "txt", "image_url": "/images/notes.txt"}),
        )
        assert tc2.delete("/api/history/conflict_rec").status_code == 400
        assert tc2.delete("/api/history/outside_file_rec").status_code == 400
        assert tc2.delete("/api/history/non_png_rec").status_code == 400
        assert f_a.exists() and f_b.exists() and f_txt.exists()

        # Single-field legacy records (image_file only or image_url only) still delete cleanly
        leg_file = imgs_r2 / "legacy_only_file.png"
        leg_url = imgs_r2 / "legacy_only_url.png"
        leg_file.write_bytes(base64.b64decode(png_b64))
        leg_url.write_bytes(base64.b64decode(png_b64))
        append_jsonl_safe(hist_r2, json.dumps({"id": "legacy_file", "image_file": str(leg_file)}))
        append_jsonl_safe(hist_r2, json.dumps({"id": "legacy_url", "image_url": "/images/legacy_only_url.png"}))
        assert tc2.delete("/api/history/legacy_file").status_code == 200
        assert tc2.delete("/api/history/legacy_url").status_code == 200
        assert not leg_file.exists() and not leg_url.exists()

    # 10e) Symlinked history.jsonl is refused across GET, DELETE, and append_jsonl_safe
    out_hsym = tmp_path / "outputs_hsym"
    (out_hsym / "images").mkdir(parents=True)
    real_hist = tmp_path / "external_history.jsonl"
    real_png = out_hsym / "images" / "hsym_img.png"
    real_png.write_bytes(base64.b64decode(png_b64))
    real_hist.write_text(
        json.dumps({"id": "hsym_1", "image_url": "/images/hsym_img.png", "image_file": str(real_png)}) + "\n",
        encoding="utf-8",
    )
    (out_hsym / "history.jsonl").symlink_to(real_hist)
    cfg_hsym = load_settings(models_file=models_copy, state_dir=tmp_path / "state_hsym", output_dir=out_hsym)
    app_hsym = create_app(settings=cfg_hsym)
    with TestClient(app_hsym) as tc_h:
        assert tc_h.get("/api/history").status_code == 400
        assert tc_h.delete("/api/history/hsym_1").status_code == 400
        assert (out_hsym / "history.jsonl").is_symlink()
        assert real_png.exists()
    with pytest.raises(OSError):
        append_jsonl_safe(out_hsym / "history.jsonl", json.dumps({"id": "should_fail"}))
    assert "should_fail" not in real_hist.read_text(encoding="utf-8")

    # 10f) FIFO at history.jsonl fails fast with O_NONBLOCK inside a timeout-enforced subprocess
    if hasattr(os, "mkfifo"):
        import subprocess
        import sys

        out_fifo = tmp_path / "outputs_fifo"
        (out_fifo / "images").mkdir(parents=True)
        fifo_hist = out_fifo / "history.jsonl"
        os.mkfifo(fifo_hist)
        fifo_script = """
import json, sys
from pathlib import Path
from fastapi.testclient import TestClient
from colab_studio.config import load_settings
from colab_studio.locking import append_jsonl_safe
from colab_studio.web import create_app

models_file = Path(sys.argv[1])
state_dir = Path(sys.argv[2])
out_dir = Path(sys.argv[3])
cfg = load_settings(models_file=models_file, state_dir=state_dir, output_dir=out_dir)
app = create_app(settings=cfg)
with TestClient(app) as tc:
    assert tc.get("/api/history").status_code == 400
    assert tc.delete("/api/history/any_id").status_code == 400
try:
    append_jsonl_safe(out_dir / "history.jsonl", json.dumps({"id": "fifo_write"}))
except OSError:
    pass
else:
    raise AssertionError("append_jsonl_safe should fail on FIFO")
"""
        proc = subprocess.run(
            [sys.executable, "-c", fifo_script, str(models_copy), str(tmp_path / "state_fifo"), str(out_fifo)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert proc.returncode == 0, (proc.stdout, proc.stderr)

    # 11) Frontend markup wires delete button cleanly without inline onclick=
    html_src = (REPO_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert "onclick=" not in html_src
    assert "confirmDeleteImage" in html_src
    assert "removeImageCardLocally" in html_src
    assert "method: 'DELETE'" in html_src
    assert "/api/history/" in html_src
