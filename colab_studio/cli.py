"""Unified CLI (`cws`) for humans and AI Agents (Codex / Claude Code / Antigravity).

Every command supports `--json` (including parse/validation errors) for machine-readable output.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import mimetypes
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from pydantic import ValidationError

from colab_studio.colab_cli import ColabClient, ColabCLIError
from colab_studio.config import Settings, load_settings
from colab_studio.inference import (
    ChatMessageInput,
    ChatRequest,
    GenerateRequest,
    InferenceService,
    VideoGenerateRequest,
)
from colab_studio.locking import redact_secrets
from colab_studio.meter import BillingMeter
from colab_studio.prepare import WorkstationManager, resolve_active_remote_url
from colab_studio.registry import ModelRegistry, ModelSpec, evaluate_deploy_gpu
from colab_studio.training import TrainingManager
from colab_studio.tunnel import KeepaliveManager, TunnelManager


class CLIParseError(ValueError):
    """Raised by StudioArgumentParser instead of exiting directly so `--json` errors stay structured."""


class StudioArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise CLIParseError(message)


def _emit(payload: Any, *, as_json: bool, text: str | None = None) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif text is not None:
        print(text)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))


def _make_logger(as_json: bool):
    def log(msg: str) -> None:
        stream = sys.stderr if as_json else sys.stdout
        print(msg, file=stream, flush=True)

    return log


def _image_to_data_url(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"本地图片文件不存在: {path}")
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _build_services(settings: Settings):
    settings.ensure_local_dirs()
    registry = ModelRegistry(settings.models_file)
    client = ColabClient(settings)
    meter = BillingMeter(settings.state_dir)
    tunnel = TunnelManager(settings, client)
    keepalive = KeepaliveManager(settings, client)
    workstation = WorkstationManager(settings, registry, client, meter, tunnel, keepalive=keepalive)
    training = TrainingManager(settings, registry, client, workstation, keepalive=keepalive)
    active_remote = resolve_active_remote_url(settings, tunnel, workstation.load_deployment_state())
    inference = InferenceService(
        remote_url=active_remote,
        output_dir=settings.output_dir,
        timeout=settings.generate_timeout,
    )
    return registry, client, meter, tunnel, workstation, training, inference


def _active_model_defaults(registry: ModelRegistry, workstation: WorkstationManager) -> dict[str, Any]:
    dep = workstation.load_deployment_state()
    if not dep or not isinstance(dep.get("model_key"), str):
        return {}
    try:
        return dict(registry.get(dep["model_key"]).default_params)
    except KeyError:
        return {}


def build_parser() -> StudioArgumentParser:
    json_parent = StudioArgumentParser(add_help=False)
    json_parent.add_argument(
        "--json",
        action="store_const",
        const=True,
        dest="as_json",
        default=argparse.SUPPRESS,
        help="输出结构化 JSON（供 Agent / 脚本解析）",
    )

    parser = StudioArgumentParser(
        prog="cws",
        description="Colab Ultra Workstation 统一命令行：机器管控 / 模型下载部署 / 对话生图生视频 / LoRA 训练",
        parents=[json_parent],
    )
    sub = parser.add_subparsers(dest="group", required=True)

    # doctor / usage / web
    sub.add_parser("doctor", parents=[json_parent], help="检查 colab CLI、colab-ext、Drive 授权与 SSH 密钥")
    sub.add_parser("usage", parents=[json_parent], help="查看当前 Colab 算力余额与实时费率")

    p_web = sub.add_parser("web", parents=[json_parent], help="启动本地 Web 控制台")
    p_web.add_argument("--host", default=None)
    p_web.add_argument("--port", type=int, default=None)

    # machine
    p_machine = sub.add_parser("machine", parents=[json_parent], help="Colab 机器生命周期管理")
    m_sub = p_machine.add_subparsers(dest="action", required=True)

    m_sub.add_parser("list", parents=[json_parent], help="列出活跃 Colab 实例与本地计费打点")

    p_m_up = m_sub.add_parser("up", parents=[json_parent], help="启动/复用 Colab 实例并可选挂载 Google Drive")
    p_m_up.add_argument("-s", "--session", required=True)
    p_m_up.add_argument("--gpu", default="L4", help="CPU / T4 / L4 / A100 / G4 / H100")
    p_m_up.add_argument("--no-drive", action="store_true", help="跳过挂载 Google Drive")
    p_m_up.add_argument("--readonly-drive", action="store_true", help="以只读模式挂载 Drive")

    p_m_st = m_sub.add_parser("status", parents=[json_parent], help="查询单个 Colab 会话状态")
    p_m_st.add_argument("-s", "--session", required=True)

    p_m_stop = m_sub.add_parser("stop", parents=[json_parent], help="释放 Colab 实例并输出防幽灵扣费核验账单")
    p_m_stop.add_argument("-s", "--session", required=True)

    p_m_mnt = m_sub.add_parser("mount-drive", parents=[json_parent], help="零浏览器挂载 Google Drive")
    p_m_mnt.add_argument("-s", "--session", required=True)
    p_m_mnt.add_argument("--readonly", action="store_true")
    p_m_mnt.add_argument("--force", action="store_true")

    p_m_logs = m_sub.add_parser("logs", parents=[json_parent], help="查看远端推理服务日志")
    p_m_logs.add_argument("-s", "--session", required=True)
    p_m_logs.add_argument("--lines", type=int, default=80)

    # tunnel
    p_tun = sub.add_parser("tunnel", parents=[json_parent], help="SSH 隧道与 10 分钟防休眠保活管理")
    t_sub = p_tun.add_subparsers(dest="action", required=True)

    p_t_start = t_sub.add_parser("start", parents=[json_parent], help="后台启动 SSH 端口转发 + 内核保活")
    p_t_start.add_argument("-s", "--session", required=True)
    p_t_start.add_argument("--local-port", type=int, default=None)
    p_t_start.add_argument("--remote-port", type=int, default=None)
    p_t_start.add_argument("--keepalive", type=int, default=None)

    t_sub.add_parser("stop", parents=[json_parent], help="关闭本地 SSH 隧道与保活进程")
    t_sub.add_parser("status", parents=[json_parent], help="查看隧道状态")

    # model
    p_mod = sub.add_parser("model", parents=[json_parent], help="模型注册表、Drive 预下载与 GPU 部署")
    mod_sub = p_mod.add_subparsers(dest="action", required=True)

    p_ml = mod_sub.add_parser("list", parents=[json_parent], help="列出模型库中的模型")
    p_ml.add_argument("--capability", choices=["chat", "image", "video"], default=None)

    p_ms = mod_sub.add_parser("show", parents=[json_parent], help="查看模型详情")
    p_ms.add_argument("key")

    p_ma = mod_sub.add_parser("add", parents=[json_parent], help="向 models.yaml 添加或更新模型")
    p_ma.add_argument("key")
    p_ma.add_argument("--repo", required=True, help="HuggingFace owner/repo")
    p_ma.add_argument("--revision", default=None, help="可选固定 Git revision/tag/commit")
    p_ma.add_argument("--capability", required=True, choices=["chat", "image", "video"])
    p_ma.add_argument("--runtime", required=True)
    p_ma.add_argument("--name", default="")
    p_ma.add_argument("--gpu", default="L4")
    p_ma.add_argument("--min-vram", type=float, default=16.0)
    p_ma.add_argument("--disk-gb", type=float, default=15.0)
    p_ma.add_argument("--vision", action="store_true")
    p_ma.add_argument("--lora-trainable", action="store_true")
    p_ma.add_argument("--trust-remote-code", action="store_true")
    p_ma.add_argument("--lora-path", default=None)
    p_ma.add_argument("--notes", default="")

    p_mr = mod_sub.add_parser("remove", parents=[json_parent], help="从模型库移除模型")
    p_mr.add_argument("key")

    p_mc = mod_sub.add_parser("cache", parents=[json_parent], help="扫描 Google Drive 已缓存模型/数据集/LoRA")
    p_mc.add_argument("-s", "--session", default=None)
    p_mc.add_argument("--auto-start-cpu", action="store_true")

    p_md = mod_sub.add_parser("download", parents=[json_parent], help="用低耗 CPU (~0.08 CCU/h) 预下载模型到 Google Drive")
    p_md.add_argument("key")
    p_md.add_argument("-s", "--session", default=None)
    p_md.add_argument("--allow-gpu-download", action="store_true")
    p_md.add_argument("--keep-session", action="store_true")
    p_md.add_argument("--revision", default="")

    p_mdp = mod_sub.add_parser("deploy", parents=[json_parent], help="启动 GPU、同步 NVMe、部署模型并建隧道")
    p_mdp.add_argument("key")
    p_mdp.add_argument("-s", "--session", default=None)
    p_mdp.add_argument("--gpu", default=None)
    p_mdp.add_argument("--no-drive-cache", action="store_true")
    p_mdp.add_argument("--cpu-offload", action="store_true")
    p_mdp.add_argument("--no-cpu-offload", action="store_true")
    p_mdp.add_argument("--4bit", dest="load_in_4bit", action="store_true")
    p_mdp.add_argument("--force-gpu", action="store_true")
    p_mdp.add_argument("--no-tunnel", action="store_true")
    p_mdp.add_argument("--local-port", type=int, default=None)

    p_mg = mod_sub.add_parser("gpu-check", parents=[json_parent], help="校验模型与目标显卡是否匹配（防烧钱/OOM）")
    p_mg.add_argument("key")
    p_mg.add_argument("--gpu", required=True)

    # use (numeric args default to None so active model's default_params from models.yaml apply automatically!)
    p_use = sub.add_parser("use", parents=[json_parent], help="使用当前已部署模型（对话 / 生图 / 生视频）")
    u_sub = p_use.add_subparsers(dest="action", required=True)

    u_sub.add_parser("health", parents=[json_parent], help="检查当前隧道连接的远端模型状态")

    p_uc = u_sub.add_parser("chat", parents=[json_parent], help="与已部署的文字/视觉模型对话")
    p_uc.add_argument("prompt")
    p_uc.add_argument("--system", default="")
    p_uc.add_argument("--image", default=None, help="附带本地图片路径（需视觉模型支持）")
    p_uc.add_argument("--max-tokens", type=int, default=None)
    p_uc.add_argument("--temperature", type=float, default=None)
    p_uc.add_argument("--top-p", type=float, default=None)
    p_uc.add_argument("--seed", type=int, default=None)
    p_uc.add_argument("--conversation", default=None)

    p_ui = u_sub.add_parser("image", parents=[json_parent], help="用已部署生图模型出图并保存到本地 outputs/")
    p_ui.add_argument("prompt")
    p_ui.add_argument("--negative", default="")
    p_ui.add_argument("--width", type=int, default=None)
    p_ui.add_argument("--height", type=int, default=None)
    p_ui.add_argument("--steps", type=int, default=None)
    p_ui.add_argument("--cfg", type=float, default=None)
    p_ui.add_argument("--seed", type=int, default=None)

    p_uv = u_sub.add_parser("video", parents=[json_parent], help="用已部署视频模型生成 MP4 并保存到本地 outputs/")
    p_uv.add_argument("prompt")
    p_uv.add_argument("--negative", default="")
    p_uv.add_argument("--width", type=int, default=None)
    p_uv.add_argument("--height", type=int, default=None)
    p_uv.add_argument("--frames", type=int, default=None)
    p_uv.add_argument("--fps", type=int, default=None)
    p_uv.add_argument("--steps", type=int, default=None)
    p_uv.add_argument("--cfg", type=float, default=None)
    p_uv.add_argument("--seed", type=int, default=None)

    # train
    p_tr = sub.add_parser("train", parents=[json_parent], help="LoRA 微调工作流（CLI 优先，适配 Codex/Agent）")
    tr_sub = p_tr.add_subparsers(dest="action", required=True)

    p_td = tr_sub.add_parser("dataset-upload", parents=[json_parent], help="通过低耗 CPU (~0.08 CCU/h) 将本地数据上传到 Google Drive")
    p_td.add_argument("local_path")
    p_td.add_argument("--name", required=True, help="Drive 中的数据集名称")
    p_td.add_argument("-s", "--session", default=None)
    p_td.add_argument("--allow-gpu-upload", action="store_true")
    p_td.add_argument("--keep-session", action="store_true")

    p_ts = tr_sub.add_parser("start", parents=[json_parent], help="提交后台 LoRA 训练任务（自动同步 Checkpoint 回 Drive）")
    p_ts.add_argument("--model", required=True, dest="base_model_key")
    p_ts.add_argument("--dataset", required=True, dest="dataset_name")
    p_ts.add_argument("--type", dest="task_type", choices=["llm_lora", "image_lora"], default="llm_lora")
    p_ts.add_argument("-s", "--session", default=None)
    p_ts.add_argument("--gpu", default=None)
    p_ts.add_argument("--job-id", default=None)
    p_ts.add_argument("--epochs", type=float, default=2.0)
    p_ts.add_argument("--lr", type=float, default=None)
    p_ts.add_argument("--batch-size", type=int, default=2)
    p_ts.add_argument("--grad-accum", type=int, default=4)
    p_ts.add_argument("--lora-r", type=int, default=16)
    p_ts.add_argument("--lora-alpha", type=int, default=32)
    p_ts.add_argument("--max-seq-len", type=int, default=1024)
    p_ts.add_argument("--max-steps", type=int, default=-1)
    p_ts.add_argument("--no-4bit", action="store_true")
    p_ts.add_argument("--save-steps", type=int, default=50)
    p_ts.add_argument("--resolution", type=int, default=1024)
    p_ts.add_argument("--trigger-word", default="")
    p_ts.add_argument("--force-gpu", action="store_true")

    tr_sub.add_parser("list", parents=[json_parent], help="列出本地记录的训练任务")

    p_tst = tr_sub.add_parser("status", parents=[json_parent], help="查询远端训练任务实时步数、Loss 与状态")
    p_tst.add_argument("job_id")

    p_tl = tr_sub.add_parser("logs", parents=[json_parent], help="查看远端训练日志")
    p_tl.add_argument("job_id")
    p_tl.add_argument("--lines", type=int, default=80)

    p_tsp = tr_sub.add_parser("stop", parents=[json_parent], help="中止远端训练进程（不自动关机，方便核查）")
    p_tsp.add_argument("job_id")

    p_trl = tr_sub.add_parser("register-lora", parents=[json_parent], help="将训好的 LoRA 登记进 models.yaml 方便一键部署测试")
    p_trl.add_argument("job_id")
    p_trl.add_argument("--key", required=True, dest="new_model_key")
    p_trl.add_argument("--name", default=None)
    p_trl.add_argument("--notes", default=None)
    p_trl.add_argument("--overwrite", action="store_true", help="显式允许覆盖已存在的模型 key")

    return parser


def run_cli(argv: Sequence[str] | None = None, *, settings: Settings | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    wants_json_early = "--json" in raw_argv
    parser = build_parser()
    try:
        args = parser.parse_args(raw_argv)
    except CLIParseError as exc:
        if wants_json_early:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        else:
            print(f"参数错误：{exc}", file=sys.stderr)
        return 2

    as_json = bool(getattr(args, "as_json", False))
    cfg = settings or load_settings()
    secrets = (cfg.hf_token,) if cfg.hf_token else ()
    registry, client, meter, tunnel, workstation, training, inference = _build_services(cfg)
    log = _make_logger(as_json)

    try:
        if args.group == "doctor":
            res = client.doctor()
            lines = [
                f"环境就绪: {'是' if res['ready'] else '否'}",
                f"• colab CLI: {'已安装 (' + str(res['colab_cli']['path']) + ')' if res['colab_cli']['installed'] else '未安装'}",
                f"• colab-ext: {'已安装' if res['colab_ext']['installed'] else '未安装'}",
                f"• Drive 授权: {'已授权' if res['drive_consent']['authorized'] else '未授权'}",
                f"• SSH 密钥: {res['ssh_key']['path'] if res['ssh_key']['ready'] else res['ssh_key']['error']}",
            ]
            if res["next_steps"]:
                lines.append("建议执行:\n  " + "\n  ".join(res["next_steps"]))
            _emit(res, as_json=as_json, text="\n".join(lines))
            return 0

        if args.group == "usage":
            res = client.usage().to_dict()
            _emit(res, as_json=as_json, text=res["raw_output"])
            return 0

        if args.group == "web":
            import uvicorn

            host = args.host or cfg.local_host
            port = args.port or cfg.local_port
            if not 1024 <= port <= 65535:
                raise ValueError(f"本地 Web 端口必须在 1024-65535 之间，当前值：{port}")
            uvicorn.run("colab_studio.web:create_app", factory=True, host=host, port=port, reload=False)
            return 0

        if args.group == "machine":
            if args.action == "list":
                sessions = [s.to_dict() for s in client.sessions()]
                payload = {"sessions": sessions, "meter_active": meter.active_sessions(), "tunnel": tunnel.status()}
                lines = ["当前活跃 Colab 实例:"]
                if not sessions:
                    lines.append("  （无活跃实例）")
                for s in sessions:
                    lines.append(f"  - [{s['name']}] {s['hardware']} | {s['endpoint']} | {s['status']}")
                _emit(payload, as_json=as_json, text="\n".join(lines))
                return 0
            if args.action == "up":
                res = workstation.start_machine(
                    session=args.session,
                    gpu=args.gpu,
                    mount_drive=not args.no_drive,
                    readonly_drive=args.readonly_drive,
                    log=log,
                )
                _emit(res, as_json=as_json, text=f"会话 {args.session} 已就绪（{res['session']['hardware']}）。")
                return 0
            if args.action == "status":
                info = client.inspect_session(args.session).to_dict()
                text = (
                    f"[{info['name']}] {info['hardware']} | {info['endpoint']} | {info['status']}"
                    if info["exists"]
                    else f"会话 '{args.session}' 当前不存在。"
                )
                _emit(info, as_json=as_json, text=text)
                return 0
            if args.action == "stop":
                res = workstation.stop_machine(session=args.session, log=log)
                _emit(res, as_json=as_json, text=res["billing"]["report_text"])
                return 0
            if args.action == "mount-drive":
                res = client.mount_drive(args.session, readonly=args.readonly, force=args.force)
                _emit(res, as_json=as_json, text=f"Drive 已挂载到 {res['mount_path']}")
                return 0
            if args.action == "logs":
                out = client.tail_remote_log(args.session, lines=args.lines)
                _emit({"session": args.session, "logs": out}, as_json=as_json, text=out)
                return 0

        if args.group == "tunnel":
            if args.action == "start":
                res = tunnel.start(
                    args.session,
                    local_port=args.local_port,
                    remote_port=args.remote_port,
                    keepalive_interval=args.keepalive,
                )
                _emit(res, as_json=as_json, text=f"隧道已启动：127.0.0.1:{res['local_port']} -> Colab({res['session']})")
                return 0
            if args.action == "stop":
                res = tunnel.stop()
                _emit(res, as_json=as_json, text="本地隧道已停止。")
                return 0
            if args.action == "status":
                res = tunnel.status()
                text = (
                    f"隧道运行中：PID={res['pid']} session={res['session']} 127.0.0.1:{res['local_port']} (listening={res['listening']})"
                    if res.get("running")
                    else "当前无托管中的本地隧道。"
                )
                _emit(res, as_json=as_json, text=text)
                return 0

        if args.group == "model":
            if args.action == "list":
                models = registry.list(capability=args.capability)
                payload = [m.model_dump() for m in models]
                lines = [f"{'KEY':<20} {'CAP':<6} {'GPU':<5} {'DISK':<7} {'REPO'}"]
                for m in models:
                    lora_tag = " [LoRA]" if m.lora_path else ""
                    lines.append(f"{m.key:<20} {m.capability:<6} {m.recommended_gpu:<5} {m.disk_gb:<6.1f}G {m.repo_id}{lora_tag}")
                _emit(payload, as_json=as_json, text="\n".join(lines))
                return 0
            if args.action == "show":
                spec = registry.get(args.key).model_dump()
                _emit(spec, as_json=as_json)
                return 0
            if args.action == "add":
                spec = ModelSpec(
                    key=args.key,
                    name=args.name or args.key,
                    capability=args.capability,
                    repo_id=args.repo,
                    revision=args.revision,
                    runtime=args.runtime,
                    recommended_gpu=args.gpu,
                    min_vram_gb=args.min_vram,
                    disk_gb=args.disk_gb,
                    supports_vision=args.vision,
                    supports_lora_training=args.lora_trainable,
                    trust_remote_code=args.trust_remote_code,
                    lora_path=args.lora_path,
                    notes=args.notes,
                )
                saved = registry.upsert(spec).model_dump()
                _emit(saved, as_json=as_json, text=f"已保存模型 '{saved['key']}' ({saved['repo_id']}) 到 {cfg.models_file}")
                return 0
            if args.action == "remove":
                ok = registry.remove(args.key)
                if not ok:
                    raise KeyError(f"未找到模型 '{args.key}'")
                _emit({"deleted": True, "key": args.key}, as_json=as_json, text=f"已从模型库移除 '{args.key}'")
                return 0
            if args.action == "cache":
                res = workstation.scan_drive_cache(session=args.session, auto_start_cpu=args.auto_start_cpu, log=log)
                if as_json:
                    _emit(res, as_json=True)
                    return 0

                def _fmt_mb(val: Any) -> str:
                    return f"{val}MB" if val is not None else "未统计"

                lines = [f"Google Drive 缓存扫描（目录: {res.get('drive_root', 'unknown')}）："]
                lines.append(f"  模型缓存 ({len(res.get('models', []))}):")
                for item in res.get("models", []):
                    lines.append(
                        f"    - {item['key']} ({item.get('size_gb', 0.0)}GB, ready={item.get('ready')}, nvme={item.get('staged_on_nvme', False)})"
                    )
                lines.append(f"  数据集 ({len(res.get('datasets', []))}):")
                for item in res.get("datasets", []):
                    lines.append(f"    - {item['name']} ({_fmt_mb(item.get('size_mb'))})")
                lines.append(f"  训练 LoRA 产物 ({len(res.get('checkpoints', []))}):")
                for item in res.get("checkpoints", []):
                    lines.append(f"    - {item['job_id']} ({_fmt_mb(item.get('size_mb'))})")
                _emit(res, as_json=False, text="\n".join(lines))
                return 0
            if args.action == "download":
                res = workstation.download_model(
                    args.key,
                    session=args.session,
                    allow_gpu_download=args.allow_gpu_download,
                    keep_prep_session=args.keep_session,
                    revision=args.revision,
                    log=log,
                )
                _emit(res, as_json=as_json, text=f"模型 '{res['model_key']}' 已缓存至 {res['drive_path']}")
                return 0
            if args.action == "deploy":
                cpu_offload: bool | None = None
                if args.cpu_offload:
                    cpu_offload = True
                elif args.no_cpu_offload:
                    cpu_offload = False
                res = workstation.deploy_model(
                    args.key,
                    session=args.session,
                    gpu=args.gpu,
                    use_drive_cache=not args.no_drive_cache,
                    cpu_offload=cpu_offload,
                    load_in_4bit=args.load_in_4bit,
                    force_gpu=args.force_gpu,
                    start_tunnel=not args.no_tunnel,
                    local_port=args.local_port,
                    log=log,
                )
                dep = res["deployment"]
                _emit(
                    res,
                    as_json=as_json,
                    text=(
                        f"已部署 '{dep['model_key']}'（{dep['capability']}）到 {dep['session']} ({dep['gpu']})。\n"
                        f"本地隧道地址：http://127.0.0.1:{dep['local_port']}"
                    ),
                )
                return 0
            if args.action == "gpu-check":
                spec = registry.get(args.key)
                res = evaluate_deploy_gpu(spec, args.gpu).model_dump()
                _emit(res, as_json=as_json, text=f"[{res['level'].upper()}] {res['message']}")
                return 0

        if args.group == "use":
            model_defaults = _active_model_defaults(registry, workstation)

            async def _run_use() -> dict[str, Any]:
                async with inference.build_client() as http_client:
                    if args.action == "health":
                        return await inference.health(http_client)
                    if args.action == "chat":
                        msgs: list[ChatMessageInput] = []
                        if args.system.strip():
                            msgs.append(ChatMessageInput(role="system", content=args.system.strip()))
                        if args.image:
                            data_url = _image_to_data_url(Path(args.image))
                            msgs.append(
                                ChatMessageInput(
                                    role="user",
                                    content=[
                                        {"type": "image_url", "image_url": {"url": data_url}},
                                        {"type": "text", "text": args.prompt},
                                    ],
                                )
                            )
                        else:
                            msgs.append(ChatMessageInput(role="user", content=args.prompt))
                        req = ChatRequest(
                            messages=msgs,
                            conversation_id=args.conversation,
                            max_tokens=args.max_tokens if args.max_tokens is not None else int(model_defaults.get("max_tokens", 1024)),
                            temperature=args.temperature if args.temperature is not None else float(model_defaults.get("temperature", 0.7)),
                            top_p=args.top_p if args.top_p is not None else float(model_defaults.get("top_p", 0.9)),
                            seed=args.seed,
                        )
                        return await inference.chat(http_client, req)
                    if args.action == "image":
                        req = GenerateRequest(
                            prompt=args.prompt,
                            negative_prompt=args.negative,
                            width=args.width if args.width is not None else int(model_defaults.get("width", 1024)),
                            height=args.height if args.height is not None else int(model_defaults.get("height", 1024)),
                            steps=args.steps if args.steps is not None else int(model_defaults.get("steps", 30)),
                            guidance_scale=args.cfg if args.cfg is not None else float(model_defaults.get("guidance_scale", 4.0)),
                            seed=args.seed,
                        )
                        return await inference.generate_image(http_client, req)
                    if args.action == "video":
                        req = VideoGenerateRequest(
                            prompt=args.prompt,
                            negative_prompt=args.negative,
                            width=args.width if args.width is not None else int(model_defaults.get("width", 832)),
                            height=args.height if args.height is not None else int(model_defaults.get("height", 480)),
                            num_frames=args.frames if args.frames is not None else int(model_defaults.get("num_frames", 49)),
                            fps=args.fps if args.fps is not None else int(model_defaults.get("fps", 16)),
                            steps=args.steps if args.steps is not None else int(model_defaults.get("steps", 30)),
                            guidance_scale=args.cfg if args.cfg is not None else float(model_defaults.get("guidance_scale", 5.0)),
                            seed=args.seed,
                        )
                        return await inference.generate_video(http_client, req)
                    raise ValueError(f"未知操作: {args.action}")

            res = asyncio.run(_run_use())
            if args.action == "chat":
                _emit(res, as_json=as_json, text=res["reply"])
            elif args.action == "image":
                _emit(res, as_json=as_json, text=f"已生成图片: {res['image_file']} (seed={res['seed']}, {res['elapsed_sec']}s)")
            elif args.action == "video":
                _emit(res, as_json=as_json, text=f"已生成视频: {res['video_file']} (seed={res['seed']}, {res['elapsed_sec']}s)")
            else:
                _emit(res, as_json=as_json)
            return 0

        if args.group == "train":
            if args.action == "dataset-upload":
                res = training.upload_dataset(
                    Path(args.local_path),
                    args.name,
                    session=args.session,
                    allow_gpu_upload=args.allow_gpu_upload,
                    keep_prep_session=args.keep_session,
                    log=log,
                )
                _emit(res, as_json=as_json, text=f"数据集 '{res['dataset']}' 已上传至 {res['drive_path']}")
                return 0
            if args.action == "start":
                res = training.start_training(
                    base_model_key=args.base_model_key,
                    dataset_name=args.dataset_name,
                    task_type=args.task_type,
                    session=args.session,
                    gpu=args.gpu,
                    job_id=args.job_id,
                    epochs=args.epochs,
                    learning_rate=args.lr,
                    batch_size=args.batch_size,
                    grad_accum=args.grad_accum,
                    lora_r=args.lora_r,
                    lora_alpha=args.lora_alpha,
                    max_seq_len=args.max_seq_len,
                    max_train_steps=args.max_steps,
                    use_4bit=not args.no_4bit,
                    save_steps=args.save_steps,
                    resolution=args.resolution,
                    trigger_word=args.trigger_word,
                    force_gpu=args.force_gpu,
                    log=log,
                )
                _emit(
                    res,
                    as_json=as_json,
                    text=(
                        f"已提交训练任务 {res['job_id']}（session={res['session']}, gpu={res['gpu']}）。\n"
                        f"查看状态: cws train status {res['job_id']} --json\n"
                        f"查看日志: cws train logs {res['job_id']}"
                    ),
                )
                return 0
            if args.action == "list":
                jobs = training.list_jobs()
                lines = ["训练任务列表:"]
                for j in jobs:
                    lines.append(
                        f"  - {j['job_id']} | {j['task_type']} | {j['base_model_key']} | ds={j['dataset']} | status={j['status']}"
                    )
                if not jobs:
                    lines.append("  （暂无训练任务）")
                _emit(jobs, as_json=as_json, text="\n".join(lines))
                return 0
            if args.action == "status":
                res = training.poll_status(args.job_id)
                live = res.get("live") or {}
                text = (
                    f"[{res['job_id']}] status={res['status']} stage={live.get('stage')} "
                    f"step={live.get('step')}/{live.get('total_steps')} loss={live.get('loss')} "
                    f"drive={res.get('drive_checkpoint_dir')}"
                )
                _emit(res, as_json=as_json, text=text)
                return 0
            if args.action == "logs":
                out = training.tail_logs(args.job_id, lines=args.lines)
                _emit({"job_id": args.job_id, "logs": out}, as_json=as_json, text=out)
                return 0
            if args.action == "stop":
                res = training.stop_training(args.job_id)
                _emit(res, as_json=as_json, text=f"已向训练任务 {args.job_id} 发送停止信号（会话 {res['session']} 仍保留）。")
                return 0
            if args.action == "register-lora":
                spec = training.register_lora(
                    job_id=args.job_id,
                    new_model_key=args.new_model_key,
                    display_name=args.name,
                    notes=args.notes,
                    overwrite=args.overwrite,
                ).model_dump()
                _emit(
                    spec,
                    as_json=as_json,
                    text=f"已注册微调模型 '{spec['key']}'（LoRA: {spec['lora_path']}），可执行 `cws model deploy {spec['key']}` 测试。",
                )
                return 0

        raise ValueError("未匹配的命令")
    except (ColabCLIError, HTTPException, ValidationError, KeyError, ValueError, FileNotFoundError) as exc:
        raw_detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
        detail = redact_secrets(str(raw_detail), secrets)
        if as_json:
            print(json.dumps({"ok": False, "error": detail}, ensure_ascii=False, indent=2))
        else:
            print(f"错误：{detail}", file=sys.stderr)
        return 1


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
