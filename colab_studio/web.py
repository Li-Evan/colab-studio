"""Unified FastAPI Local Control Plane powering both the Web GUI and legacy endpoints."""

from __future__ import annotations

import asyncio
import inspect
import os
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from colab_studio.colab_cli import (
    VALID_ENDPOINT_RE,
    ColabClient,
    ColabCLIError,
    is_unsupported_account_flag_error,
)
from colab_studio.config import GPU_CATALOG, GPU_ORDER, Settings, load_settings, validate_safe_identifier
from colab_studio.drive_cache import match_cached_model_entry
from colab_studio.inference import (
    ChatRequest,
    GenerateRequest,
    InferenceService,
    VideoGenerateRequest,
    read_jsonl_records,
)
from colab_studio.jobs import LocalTaskManager
from colab_studio.meter import BillingMeter
from colab_studio.network import (
    detect_google_proxy_route,
    fingerprint_proxy_url,
    get_effective_https_proxy,
    parse_recent_colab_allocations,
)
from colab_studio.prepare import WorkstationManager, resolve_active_remote_url
from colab_studio.registry import Capability, ModelRegistry, ModelSpec, evaluate_deploy_gpu, evaluate_download_gpu
from colab_studio.training import TrainingManager, TrainStartParams
from colab_studio.tunnel import KeepaliveManager, TunnelManager


def resolve_remote_url(remote_url: str | None) -> str:
    if remote_url and remote_url.strip():
        return remote_url.strip().rstrip("/")
    env_url = os.getenv("REMOTE_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    remote_port = os.getenv("REMOTE_PORT", "8000").strip() or "8000"
    return f"http://127.0.0.1:{remote_port}"


def _opt_session(value: str | None) -> str | None:
    if value is None or not value.strip():
        return None
    return validate_safe_identifier(value, "会话名称")


class MachineUpRequest(BaseModel):
    session: str = Field(..., min_length=1, max_length=64)
    gpu: str = Field(default="L4")
    mount_drive: bool = True
    readonly_drive: bool = False

    @field_validator("session")
    @classmethod
    def check_session(cls, value: str) -> str:
        return validate_safe_identifier(value, "会话名称")


def _opt_endpoint(value: str | None) -> str:
    if value is None or not value.strip():
        return ""
    cleaned = value.strip()
    if not VALID_ENDPOINT_RE.match(cleaned):
        raise ValueError(f"非法实例 endpoint 标识：{cleaned!r}")
    return cleaned


class MachineStopRequest(BaseModel):
    session: str = Field(..., min_length=1, max_length=64)
    only_if_endpoint: str = ""

    @field_validator("session")
    @classmethod
    def check_session(cls, value: str) -> str:
        return validate_safe_identifier(value, "会话名称")

    @field_validator("only_if_endpoint")
    @classmethod
    def check_endpoint(cls, value: str) -> str:
        return _opt_endpoint(value)


class TunnelStartRequest(BaseModel):
    session: str = Field(..., min_length=1, max_length=64)
    local_port: int | None = Field(default=None, ge=1024, le=65535)
    remote_port: int | None = Field(default=None, ge=1024, le=65535)
    keepalive_interval: int | None = Field(default=None, ge=0, le=3600)

    @field_validator("session")
    @classmethod
    def check_session(cls, value: str) -> str:
        return validate_safe_identifier(value, "会话名称")


class CacheScanRequest(BaseModel):
    session: str | None = None
    auto_start_cpu: bool = False

    @field_validator("session")
    @classmethod
    def check_session(cls, value: str | None) -> str | None:
        return _opt_session(value)


class ModelDownloadRequest(BaseModel):
    session: str | None = None
    allow_gpu_download: bool = False
    require_cpu: bool = False
    keep_prep_session: bool = False
    revision: str = ""

    @field_validator("session")
    @classmethod
    def check_session(cls, value: str | None) -> str | None:
        return _opt_session(value)


class ModelDeployRequest(BaseModel):
    session: str | None = None
    gpu: str | None = None
    use_drive_cache: bool = True
    cpu_offload: bool | None = None
    load_in_4bit: bool = False
    force_gpu: bool = False
    start_tunnel: bool = True
    local_port: int | None = Field(default=None, ge=1024, le=65535)
    reuse_only: bool = False
    expected_endpoint: str = ""

    @field_validator("session")
    @classmethod
    def check_session(cls, value: str | None) -> str | None:
        return _opt_session(value)

    @field_validator("expected_endpoint")
    @classmethod
    def check_endpoint(cls, value: str) -> str:
        return _opt_endpoint(value)


class RegisterLoraRequest(BaseModel):
    new_model_key: str = Field(..., min_length=1, max_length=64)
    display_name: str | None = None
    notes: str | None = None
    overwrite: bool = False

    @field_validator("new_model_key")
    @classmethod
    def check_key(cls, value: str) -> str:
        return validate_safe_identifier(value, "新模型 key")


def create_app(
    *,
    settings: Settings | None = None,
    remote_url: str | None = None,
    output_dir: Path | None = None,
    models_file: Path | None = None,
    state_dir: Path | None = None,
    generate_timeout: float | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    colab_client: ColabClient | None = None,
    route_detector: Callable[[str], dict[str, Any]] | None = None,
) -> FastAPI:
    explicit_remote_override = bool(remote_url and remote_url.strip()) or bool(os.getenv("REMOTE_URL", "").strip())
    if settings is not None:
        cfg = settings
        resolved_remote = remote_url.strip().rstrip("/") if (remote_url and remote_url.strip()) else cfg.effective_remote_url
    else:
        resolved_remote = resolve_remote_url(remote_url)
        cfg = load_settings(
            output_dir=output_dir,
            models_file=models_file,
            state_dir=state_dir,
            remote_url=remote_url,
            generate_timeout=generate_timeout,
        )
    cfg.ensure_local_dirs()

    registry = ModelRegistry(cfg.models_file)
    client_cli = colab_client or ColabClient(cfg)
    meter = BillingMeter(cfg.state_dir)
    tunnel_mgr = TunnelManager(cfg, client_cli)
    keepalive_mgr = KeepaliveManager(cfg, client_cli)
    workstation = WorkstationManager(cfg, registry, client_cli, meter, tunnel_mgr, keepalive=keepalive_mgr)
    trainer = TrainingManager(cfg, registry, client_cli, workstation, keepalive=keepalive_mgr)
    tasks = LocalTaskManager(secret_supplier=lambda: (cfg.hf_token,) if cfg.hf_token else ())
    inference = InferenceService(
        remote_url=resolved_remote,
        output_dir=cfg.output_dir,
        timeout=cfg.generate_timeout,
        transport=transport,
    )

    def _dynamic_remote_override() -> str | None:
        if transport is not None or explicit_remote_override:
            return None
        active = resolve_active_remote_url(cfg, tunnel_mgr, workstation.load_deployment_state())
        return active if active != resolved_remote else None

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        async with inference.build_client() as http_client:
            application.state.http = http_client
            yield

    application = FastAPI(title="Colab Studio Workstation", lifespan=lifespan)
    application.state.settings = cfg
    application.state.registry = registry
    application.state.colab_client = client_cli
    application.state.meter = meter
    application.state.tunnel = tunnel_mgr
    application.state.workstation = workstation
    application.state.trainer = trainer
    application.state.tasks = tasks
    application.state.inference = inference
    active_drive_refresh: asyncio.Task[dict[str, Any]] | None = None
    active_route_probe: asyncio.Task[dict[str, Any]] | None = None
    active_route_probe_fp: str | None = None
    active_route_probe_gen: int = 0
    route_cache_payload: dict[str, Any] | None = None
    route_cache_ts: float = 0.0
    route_cache_fp: str | None = None

    def _default_route_detector(proxy_url: str) -> dict[str, Any]:
        return detect_google_proxy_route(proxy_url_override=proxy_url)

    effective_route_detector = route_detector or _default_route_detector

    application.mount("/images", StaticFiles(directory=str(inference.images_dir)), name="images")
    application.mount("/videos", StaticFiles(directory=str(inference.videos_dir)), name="videos")

    @application.get("/")
    async def index() -> FileResponse:
        return FileResponse(
            cfg.static_dir / "index.html",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    # ── Legacy & Core Inference Endpoints (100% backward compatible) ──

    @application.get("/api/health")
    async def health() -> dict[str, Any]:
        return await inference.health(application.state.http, base_url_override=_dynamic_remote_override())

    @application.get("/api/history")
    async def get_image_history() -> list[dict[str, Any]]:
        return await asyncio.to_thread(read_jsonl_records, inference.image_history_file)

    @application.delete("/api/history/{image_id}")
    async def delete_image_history(image_id: str) -> dict[str, Any]:
        return await inference.delete_image(image_id)

    @application.post("/api/generate")
    async def generate_image(req: GenerateRequest) -> dict[str, Any]:
        return await inference.generate_image(
            application.state.http, req, base_url_override=_dynamic_remote_override()
        )

    # ── Workstation v1 API: Overview, Diagnostics & Usage ──

    @application.get("/api/v1/overview")
    async def overview() -> dict[str, Any]:
        gpu_list = [asdict(GPU_CATALOG[name]) for name in GPU_ORDER]
        scoped_cache = await asyncio.to_thread(workstation.load_scoped_drive_cache)
        return {
            "gpus": gpu_list,
            "models": [m.model_dump() for m in registry.list()],
            "deployment": workstation.load_deployment_state(),
            "drive_cache": scoped_cache,
            "tunnel": tunnel_mgr.status(),
            "meter_active": meter.active_sessions(),
            "train_jobs": trainer.list_jobs(),
            "tasks": tasks.list(),
            "defaults": {
                "default_session": cfg.default_session,
                "prep_session": cfg.prep_session,
                "default_gpu": cfg.default_gpu,
                "remote_port": cfg.remote_port,
                "drive_studio_dir": cfg.drive_studio_dir,
            },
        }

    @application.get("/api/v1/doctor")
    async def doctor() -> dict[str, Any]:
        return await asyncio.to_thread(client_cli.doctor)

    @application.get("/api/v1/network/route")
    async def network_route(refresh: bool = Query(default=False)) -> dict[str, Any]:
        nonlocal active_route_probe, active_route_probe_fp, active_route_probe_gen
        nonlocal route_cache_payload, route_cache_ts, route_cache_fp
        now = time.monotonic()
        # Resolve the proxy ONCE so the fingerprint and the worker probe cannot diverge on A -> B -> A flips.
        captured_proxy = get_effective_https_proxy()
        current_fp = fingerprint_proxy_url(captured_proxy)
        if not refresh and route_cache_payload is not None and route_cache_fp == current_fp:
            cached_payload = route_cache_payload
            ttl = 10.0 if cached_payload.get("ok") else 5.0
            if (now - route_cache_ts) < ttl:
                if route_detector is None:
                    fresh_allocs = await asyncio.to_thread(parse_recent_colab_allocations, limit=8)
                    fresh_regions: list[str] = []
                    for item in fresh_allocs:
                        reg = item.get("region") or ""
                        if reg and reg not in fresh_regions:
                            fresh_regions.append(reg)
                    return {
                        **cached_payload,
                        "recent_regions": fresh_regions[:5],
                        "recent_allocations": fresh_allocs,
                    }
                return cached_payload

        async def _do_probe(gen: int, probe_fp: str, probe_proxy: str) -> dict[str, Any]:
            nonlocal route_cache_payload, route_cache_ts, route_cache_fp
            result = await asyncio.to_thread(effective_route_detector, probe_proxy)
            if gen == active_route_probe_gen:
                route_cache_payload = result
                route_cache_ts = time.monotonic()
                route_cache_fp = probe_fp
            return result

        can_reuse_inflight = (
            not refresh
            and active_route_probe is not None
            and not active_route_probe.done()
            and active_route_probe_fp == current_fp
        )
        if can_reuse_inflight:
            task_to_await = active_route_probe
        else:
            active_route_probe_gen += 1
            gen = active_route_probe_gen
            probe_fp = current_fp
            task = asyncio.create_task(_do_probe(gen, probe_fp, captured_proxy))
            active_route_probe = task
            active_route_probe_fp = probe_fp
            task_to_await = task

            def _clear_probe(done_task: asyncio.Task[dict[str, Any]]) -> None:
                nonlocal active_route_probe, active_route_probe_fp
                if active_route_probe is done_task:
                    active_route_probe = None
                    active_route_probe_fp = None
                if not done_task.cancelled():
                    done_task.exception()

            task.add_done_callback(_clear_probe)

        assert task_to_await is not None
        try:
            return await asyncio.shield(task_to_await)
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail="网络出口探测失败，请检查代理配置与连通性",
            ) from exc

    @application.get("/api/v1/drive/cache")
    async def get_drive_cache() -> dict[str, Any]:
        return await asyncio.to_thread(workstation.load_scoped_drive_cache)

    @application.post("/api/v1/drive/cache/refresh")
    async def refresh_drive_cache() -> dict[str, Any]:
        nonlocal active_drive_refresh

        async def _do_refresh() -> dict[str, Any]:
            # Return the live scan result directly so non-persisted legacy-extension scans still return live data.
            return await asyncio.to_thread(workstation.refresh_drive_cache_direct)

        if active_drive_refresh is None or active_drive_refresh.done():
            task = asyncio.create_task(_do_refresh())
            active_drive_refresh = task

            def _clear_when_done(done_task: asyncio.Task[dict[str, Any]]) -> None:
                nonlocal active_drive_refresh
                if active_drive_refresh is done_task:
                    active_drive_refresh = None
                if not done_task.cancelled():
                    done_task.exception()

            task.add_done_callback(_clear_when_done)
        current_task = active_drive_refresh
        try:
            return await asyncio.shield(current_task)
        except ColabCLIError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.post("/api/v1/drive/consent")
    async def drive_consent() -> dict[str, Any]:
        task = tasks.submit_managed(
            "drive_consent",
            "一次性授权 Google Drive (colab-ext)",
            lambda handle: client_cli.drive_consent(
                log=handle.log,
                open_browser=False,
                on_consent_url=lambda url: handle.set_meta(auth_url=url),
                cancel_event=handle.cancel_event,
            ),
            dedupe_key="drive_consent",
            cancellable=True,
        )
        ready = await asyncio.to_thread(tasks.wait_for_meta, task["id"], "auth_url", 4.0)
        if task.get("already_running"):
            ready["already_running"] = True
        return ready

    @application.get("/api/v1/usage")
    async def usage() -> dict[str, Any]:
        try:
            info = await asyncio.to_thread(client_cli.usage)
            return info.to_dict()
        except ColabCLIError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    # ── Machine & Tunnel Lifecycle ──

    @application.get("/api/v1/machines")
    async def list_machines() -> dict[str, Any]:
        id_fn = getattr(client_cli, "active_colab_account_identity", None)
        profile_fp_fn = getattr(client_cli, "colab_account_fingerprint_for_profile", None)
        pinned_profile = ""
        pinned_fp = ""
        if callable(id_fn) and callable(profile_fp_fn):
            res = await asyncio.to_thread(id_fn)
            if isinstance(res, tuple) and len(res) == 2:
                pinned_profile = str(res[0] or "").strip()
                pinned_fp = str(res[1] or "").strip()

        sessions_accepts_pin = "pin_account" in inspect.signature(client_cli.sessions).parameters
        can_pin = bool(pinned_profile and pinned_fp and sessions_accepts_pin)
        pinned_succeeded = False
        try:
            if can_pin:
                try:
                    sessions = await asyncio.to_thread(client_cli.sessions, pin_account=pinned_profile)
                    pinned_succeeded = True
                except ColabCLIError as pin_exc:
                    if not is_unsupported_account_flag_error(str(pin_exc)):
                        raise
                    # Base CLI without `colab-ext` rejected `-a`: still list machines, but DO NOT reconcile!
                    sessions = await asyncio.to_thread(client_cli.sessions)
            else:
                sessions = await asyncio.to_thread(client_cli.sessions)
        except ColabCLIError as exc:
            return {
                "available": False,
                "error": str(exc),
                "sessions": [],
                "meter_active": meter.active_sessions(),
                "tunnel": tunnel_mgr.status(),
            }
        # Reconcile stale zombie meter records ONLY when `sessions()` succeeded with explicit `-a <profile>`,
        # the pinned profile still maps to the exact same Google account identity, and no unnamed lifecycle task runs.
        running_tasks = [t for t in tasks.list() if t.get("status") == "running"]
        lifecycle_kinds = {"machine_up", "machine_stop", "model_deploy", "model_download", "train_start", "cache_scan"}
        has_unnamed_lifecycle = any(
            t.get("kind") in lifecycle_kinds and not (t.get("meta") or {}).get("session")
            for t in running_tasks
        )
        if pinned_succeeded and not has_unnamed_lifecycle:
            verified_fp = str(await asyncio.to_thread(profile_fp_fn, pinned_profile) or "").strip()
            if verified_fp == pinned_fp:
                protected = {
                    str((t.get("meta") or {}).get("session")).strip()
                    for t in running_tasks
                    if (t.get("meta") or {}).get("session")
                }
                await asyncio.to_thread(
                    meter.reconcile_live_sessions,
                    sessions,
                    current_account_fingerprint=pinned_fp,
                    protected_sessions=protected,
                )
        return {
            "available": True,
            "sessions": [s.to_dict() for s in sessions],
            "meter_active": meter.active_sessions(),
            "tunnel": tunnel_mgr.status(),
        }

    @application.post("/api/v1/machines/up")
    async def machine_up(req: MachineUpRequest) -> dict[str, Any]:
        target_gpu = req.gpu.upper()
        return tasks.submit_managed(
            "machine_up",
            f"开启 GPU 机器 {req.session} ({target_gpu})" if target_gpu != "CPU" else f"开启低耗 CPU {req.session}",
            lambda handle: workstation.start_machine(
                session=req.session,
                gpu=target_gpu,
                mount_drive=req.mount_drive,
                readonly_drive=req.readonly_drive,
                cancel_event=handle.cancel_event,
                log=handle.log,
            ),
            dedupe_key=f"machine_up:{req.session}",
            cancellable=True,
            initial_meta={"session": req.session, "gpu": target_gpu},
        )

    @application.post("/api/v1/machines/stop")
    async def machine_stop(req: MachineStopRequest) -> dict[str, Any]:
        def _stop_and_check(log: Any) -> dict[str, Any]:
            res = workstation.stop_machine(
                session=req.session,
                only_if_endpoint=req.only_if_endpoint,
                log=log,
            )
            stop_info = res.get("stop") or {}
            if req.only_if_endpoint and stop_info.get("skipped_endpoint_mismatch"):
                cur_ep = stop_info.get("current_endpoint") or "未知"
                raise ColabCLIError(
                    f"机器 '{req.session}' 的实例已变更为 {cur_ep}（原确认对象为 {req.only_if_endpoint}），"
                    "为避免误关新开的机器已中止停机，请刷新机器列表后重新确认。"
                )
            return res

        return tasks.submit(
            "machine_stop",
            f"停止并核验释放会话 {req.session}",
            _stop_and_check,
            dedupe_key=f"machine_stop:{req.session}",
        )

    @application.get("/api/v1/machines/{session}/logs")
    async def machine_logs(session: str, lines: int = Query(default=80, ge=1, le=500)) -> dict[str, Any]:
        try:
            clean_session = validate_safe_identifier(session, "会话名称")
            content = await asyncio.to_thread(client_cli.tail_remote_log, clean_session, "/content/server.log", lines)
            return {"session": clean_session, "logs": content}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ColabCLIError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @application.get("/api/v1/tunnel/status")
    async def tunnel_status() -> dict[str, Any]:
        return tunnel_mgr.status()

    @application.post("/api/v1/tunnel/start")
    async def tunnel_start(req: TunnelStartRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                tunnel_mgr.start,
                req.session,
                local_port=req.local_port,
                remote_port=req.remote_port,
                keepalive_interval=req.keepalive_interval,
            )
        except (ColabCLIError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/v1/tunnel/stop")
    async def tunnel_stop() -> dict[str, Any]:
        try:
            res = await asyncio.to_thread(tunnel_mgr.stop)
        except ColabCLIError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        st = tunnel_mgr.status()
        return {**res, "listening": bool(st.get("listening")), "local_port": st.get("local_port")}

    # ── Model Registry & Stage 2 Preparation ──

    @application.get("/api/v1/models")
    async def list_models(capability: Capability | None = None) -> list[dict[str, Any]]:
        return [m.model_dump() for m in registry.list(capability=capability)]

    @application.post("/api/v1/models")
    async def upsert_model(spec: ModelSpec, overwrite: bool = Query(default=False)) -> dict[str, Any]:
        try:
            saved = registry.upsert(spec, overwrite=overwrite)
            return saved.model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @application.delete("/api/v1/models/{key}")
    async def delete_model(key: str) -> dict[str, Any]:
        if not registry.remove(key):
            raise HTTPException(status_code=404, detail=f"未找到模型 '{key}'")
        return {"deleted": True, "key": key}

    @application.get("/api/v1/models/{key}/gpu-check")
    async def check_model_gpu(
        key: str,
        gpu: str,
        use_drive_cache: bool = Query(default=True),
    ) -> dict[str, Any]:
        try:
            spec = registry.get(key)
            vram_guard = evaluate_deploy_gpu(spec, gpu)
            dl_guard = evaluate_download_gpu(gpu, spec.disk_gb, allow_gpu_download=False)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        base_key = spec.base_model_key or spec.key
        snap = await asyncio.to_thread(workstation.load_scoped_drive_cache)
        match = next((m for m in (snap.get("models") or []) if m.get("key") == base_key), None)
        entry_status, _ = match_cached_model_entry(
            match,
            expected_repo=spec.repo_id,
            expected_revision=spec.revision or "",
        )
        if entry_status in ("ready", "mismatch", "unknown"):
            cache_status = entry_status
        elif snap.get("full_scan") and not snap.get("partial_error"):
            cache_status = "missing"
        else:
            cache_status = "unknown"
        needs_pre_download = bool(
            dl_guard.level == "block" and (not use_drive_cache or cache_status in ("missing", "mismatch"))
        )
        return {
            **vram_guard.model_dump(),
            "base_model_key": base_key,
            "cache_status": cache_status,
            "download_guard": dl_guard.model_dump(),
            "needs_pre_download": needs_pre_download,
        }

    @application.post("/api/v1/models/cache-scan")
    async def scan_cache(req: CacheScanRequest) -> dict[str, Any]:
        return tasks.submit(
            "cache_scan",
            "扫描 Google Drive 模型与数据集缓存",
            lambda log: workstation.scan_drive_cache(
                session=req.session,
                auto_start_cpu=req.auto_start_cpu,
                log=log,
            ),
            dedupe_key="cache_scan",
        )

    @application.post("/api/v1/models/{key}/download")
    async def download_model(key: str, req: ModelDownloadRequest) -> dict[str, Any]:
        try:
            spec = registry.get(key)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        cache_key = spec.base_model_key or spec.key
        return tasks.submit_managed(
            "model_download",
            f"预下载 {spec.name}",
            lambda handle: workstation.download_model(
                cache_key,
                session=req.session,
                allow_gpu_download=req.allow_gpu_download,
                require_cpu=req.require_cpu,
                keep_prep_session=req.keep_prep_session,
                revision=req.revision,
                cancel_event=handle.cancel_event,
                log=handle.log,
            ),
            dedupe_key=f"model_download:{cache_key}",
            cancellable=True,
            initial_meta={"model_key": cache_key},
        )

    @application.post("/api/v1/models/{key}/deploy")
    async def deploy_model(key: str, req: ModelDeployRequest) -> dict[str, Any]:
        try:
            spec = registry.get(key)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        target_gpu = (req.gpu or spec.recommended_gpu).upper()
        return tasks.submit_managed(
            "model_deploy",
            f"部署 {spec.name} 到 {target_gpu}",
            lambda handle: workstation.deploy_model(
                spec.key,
                session=req.session,
                gpu=target_gpu,
                use_drive_cache=req.use_drive_cache,
                cpu_offload=req.cpu_offload,
                load_in_4bit=req.load_in_4bit,
                force_gpu=req.force_gpu,
                start_tunnel=req.start_tunnel,
                local_port=req.local_port,
                reuse_only=req.reuse_only,
                expected_endpoint=req.expected_endpoint,
                cancel_event=handle.cancel_event,
                log=handle.log,
            ),
            dedupe_key=f"model_deploy:{req.session or spec.key}",
            cancellable=True,
            initial_meta={"model_key": spec.key, "target_gpu": target_gpu, "session": req.session},
        )

    # ── Stage 3a: Unified Playground (Chat / Image / Video) ──

    @application.post("/api/v1/use/chat")
    async def use_chat(req: ChatRequest) -> dict[str, Any]:
        return await inference.chat(application.state.http, req, base_url_override=_dynamic_remote_override())

    @application.get("/api/v1/history/chat")
    async def get_chat_history() -> list[dict[str, Any]]:
        return read_jsonl_records(inference.chat_history_file)

    @application.post("/api/v1/use/image")
    async def use_image(req: GenerateRequest) -> dict[str, Any]:
        return await inference.generate_image(
            application.state.http, req, base_url_override=_dynamic_remote_override()
        )

    @application.post("/api/v1/use/video")
    async def use_video(req: VideoGenerateRequest) -> dict[str, Any]:
        return await inference.generate_video(
            application.state.http, req, base_url_override=_dynamic_remote_override()
        )

    @application.get("/api/v1/history/video")
    async def get_video_history() -> list[dict[str, Any]]:
        return read_jsonl_records(inference.video_history_file)

    # ── Stage 3b: LoRA Training ──

    @application.get("/api/v1/train/jobs")
    async def list_train_jobs() -> list[dict[str, Any]]:
        return trainer.list_jobs()

    @application.post("/api/v1/train/start")
    async def start_train_job(req: TrainStartParams) -> dict[str, Any]:
        try:
            registry.get(req.base_model_key)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return tasks.submit(
            "train_start",
            f"启动训练 {req.base_model_key} ({req.task_type})",
            lambda log: trainer.start_training(
                base_model_key=req.base_model_key,
                dataset_name=req.dataset_name,
                task_type=req.task_type,
                session=req.session,
                gpu=req.gpu,
                job_id=req.job_id,
                epochs=req.epochs,
                learning_rate=req.learning_rate,
                batch_size=req.batch_size,
                grad_accum=req.grad_accum,
                lora_r=req.lora_r,
                lora_alpha=req.lora_alpha,
                max_seq_len=req.max_seq_len,
                max_train_steps=req.max_train_steps,
                use_4bit=req.use_4bit,
                save_steps=req.save_steps,
                resolution=req.resolution,
                trigger_word=req.trigger_word,
                force_gpu=req.force_gpu,
                log=log,
            ),
            dedupe_key=f"train_start:{req.base_model_key}:{req.dataset_name}",
        )

    @application.get("/api/v1/train/jobs/{job_id}/status")
    async def train_job_status(job_id: str) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(trainer.poll_status, job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ColabCLIError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @application.get("/api/v1/train/jobs/{job_id}/logs")
    async def train_job_logs(job_id: str, lines: int = Query(default=80, ge=1, le=500)) -> dict[str, Any]:
        try:
            content = await asyncio.to_thread(trainer.tail_logs, job_id, lines)
            return {"job_id": job_id, "logs": content}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ColabCLIError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @application.post("/api/v1/train/jobs/{job_id}/stop")
    async def train_job_stop(job_id: str) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(trainer.stop_training, job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ColabCLIError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @application.post("/api/v1/train/jobs/{job_id}/register-lora")
    async def register_lora(job_id: str, req: RegisterLoraRequest) -> dict[str, Any]:
        try:
            spec = trainer.register_lora(
                job_id=job_id,
                new_model_key=req.new_model_key,
                display_name=req.display_name,
                notes=req.notes,
                overwrite=req.overwrite,
            )
            return spec.model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, ColabCLIError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ── Background Task Logs ──

    @application.get("/api/v1/tasks")
    async def list_tasks() -> list[dict[str, Any]]:
        return tasks.list()

    @application.get("/api/v1/tasks/{task_id}")
    async def get_task(task_id: str) -> dict[str, Any]:
        try:
            return tasks.get(task_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.post("/api/v1/tasks/{task_id}/cancel")
    async def cancel_task(task_id: str) -> dict[str, Any]:
        try:
            return tasks.cancel(task_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return application
