"""Configuration, GPU catalog, identifier validation, and path conventions for Colab Studio."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_DIR = Path(__file__).resolve().parent
SAFE_IDENTIFIER_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


def validate_safe_identifier(value: str, label: str = "标识符") -> str:
    """Validate session names, model keys, dataset names, and job IDs against path/flag injection."""
    cleaned = value.strip()
    if not cleaned or not SAFE_IDENTIFIER_RE.match(cleaned) or cleaned in (".", ".."):
        raise ValueError(f"{label} '{value}' 非法：仅允许字母、数字、点、下划线和短横线（1-64 字符，且不能以符号开头）")
    return cleaned


def ensure_loopback_no_proxy(env: dict[str, str] | None = None) -> dict[str, str]:
    """Return an env dict that bypasses proxies for localhost/127.0.0.1 and includes ~/.local/bin on PATH."""
    out = dict(os.environ if env is None else env)
    has_proxy_env = any(
        val and (key.lower().endswith("_proxy") or key.lower() == "no_proxy")
        for key, val in out.items()
    )
    if has_proxy_env:
        # Preserve Requests/curl precedence (lowercase `no_proxy` wins when both are set)
        # without ever letting a generated lowercase `no_proxy` shadow an uppercase `NO_PROXY`.
        effective = out.get("no_proxy") or out.get("NO_PROXY") or ""
        if effective == "*":
            joined = "*"
        else:
            existing = [item.strip() for item in effective.split(",") if item.strip()]
            for host in ("localhost", "127.0.0.1"):
                if host not in existing:
                    existing.append(host)
            joined = ",".join(existing)
        out["no_proxy"] = joined
        out["NO_PROXY"] = joined

    local_bin = str(Path.home() / ".local" / "bin")
    path_parts = [p for p in out.get("PATH", "").split(os.pathsep) if p]
    if local_bin not in path_parts:
        out["PATH"] = os.pathsep.join([local_bin, *path_parts])
    return out


@dataclass(frozen=True)
class GpuSpec:
    name: str
    vram_gb: float
    ccu_per_hour: float
    arch: str
    summary: str


GPU_CATALOG: dict[str, GpuSpec] = {
    "CPU": GpuSpec(
        name="CPU",
        vram_gb=0.0,
        ccu_per_hour=0.08,
        arch="Host CPU",
        summary="低耗 CPU 实例（约 0.08 CCU/h）：模型预下载到 Google Drive、数据集上传专用，比 GPU 省 90%+ 算力",
    ),
    "T4": GpuSpec(
        name="T4",
        vram_gb=15.0,
        ccu_per_hour=1.19,
        arch="Turing",
        summary="省钱秒开：支持 Pony V7 (GGUF) 生图与 7B 量化对话",
    ),
    "L4": GpuSpec(
        name="L4",
        vram_gb=22.5,
        ccu_per_hour=1.71,
        arch="Ada (sm_89)",
        summary="性价比主力：常规生图、7B-14B 对话、轻量视频与 QLoRA 微调",
    ),
    "A100": GpuSpec(
        name="A100",
        vram_gb=40.0,
        ccu_per_hour=8.71,
        arch="Ampere",
        summary="40GB 高带宽显存：中大型模型推理与 LoRA 训练",
    ),
    "G4": GpuSpec(
        name="G4",
        vram_gb=96.0,
        ccu_per_hour=10.05,
        arch="RTX PRO 6000 Blackwell (sm_120a)",
        summary="96GB 超大显存主力：32B-70B 满血对话、14B 视频生成与大显存微调",
    ),
    "H100": GpuSpec(
        name="H100",
        vram_gb=80.0,
        ccu_per_hour=18.05,
        arch="Hopper",
        summary="极限算力档位（多数场景优先选 G4 96GB 更省额度）",
    ),
}

GPU_ORDER = ("CPU", "T4", "L4", "A100", "G4", "H100")


def normalize_gpu(gpu: str | None) -> str:
    if not gpu or not gpu.strip():
        return "CPU"
    upper = gpu.strip().upper()
    if upper in ("NONE", "DEFAULT"):
        return "CPU"
    if upper not in GPU_CATALOG:
        allowed = ", ".join(GPU_ORDER)
        raise ValueError(f"不支持的硬件档位 '{gpu}'，可选值：{allowed}")
    return upper


def gpu_rate(gpu: str | None) -> float:
    upper = (gpu or "CPU").strip().upper()
    spec = GPU_CATALOG.get(upper)
    return spec.ccu_per_hour if spec else 0.0


def _resolve_static_dir(root_dir: Path) -> Path:
    candidates = (
        root_dir / "static",
        PACKAGE_DIR / "_bundled" / "static",
        REPO_ROOT / "static",
    )
    for cand in candidates:
        if (cand / "index.html").is_file():
            return cand
    return root_dir / "static"


def _resolve_remote_dir(root_dir: Path) -> Path:
    candidates = (
        root_dir / "remote",
        REPO_ROOT / "remote",
    )
    for cand in candidates:
        if (cand / "runner.py").is_file():
            return cand
    try:
        import remote as remote_pkg

        if getattr(remote_pkg, "__file__", None):
            return Path(remote_pkg.__file__).resolve().parent
        pkg_paths = list(getattr(remote_pkg, "__path__", []))
        if pkg_paths:
            return Path(pkg_paths[0]).resolve()
    except ImportError:
        pass
    return root_dir / "remote"


def _resolve_default_models_file(root_dir: Path) -> Path:
    direct = root_dir / "models.yaml"
    if direct.is_file():
        return direct
    bundled = PACKAGE_DIR / "_bundled" / "models.yaml"
    if bundled.is_file():
        # Copy bundled preset into workspace on first use if root_dir is writable
        try:
            direct.parent.mkdir(parents=True, exist_ok=True)
            direct.write_text(bundled.read_text(encoding="utf-8"), encoding="utf-8")
            return direct
        except OSError:
            return bundled
    return direct


@dataclass
class Settings:
    root_dir: Path
    models_file: Path
    state_dir: Path
    output_dir: Path
    static_dir: Path
    remote_dir: Path
    default_session: str
    prep_session: str
    default_gpu: str
    remote_port: int
    remote_server_port: int
    remote_url: str | None
    local_host: str
    local_port: int
    drive_root_name: str
    remote_work_root: str
    generate_timeout: float
    keepalive_interval: int
    ssh_identity: str | None
    hf_token: str | None

    @property
    def drive_mount_root(self) -> str:
        # Local writable symlink created on Colab VM pointing to real MyDrive / "My Drive"
        return f"{self.remote_work_root}/mydrive"

    @property
    def drive_studio_dir(self) -> str:
        return f"{self.drive_mount_root}/{self.drive_root_name}"

    @property
    def drive_models_dir(self) -> str:
        return f"{self.drive_studio_dir}/models"

    @property
    def drive_datasets_dir(self) -> str:
        return f"{self.drive_studio_dir}/datasets"

    @property
    def drive_checkpoints_dir(self) -> str:
        return f"{self.drive_studio_dir}/checkpoints"

    @property
    def remote_models_dir(self) -> str:
        return f"{self.remote_work_root}/models"

    @property
    def remote_jobs_dir(self) -> str:
        return f"{self.remote_work_root}/jobs"

    @property
    def remote_runtime_dir(self) -> str:
        return f"{self.remote_work_root}/runtime"

    @property
    def effective_remote_url(self) -> str:
        if self.remote_url and self.remote_url.strip():
            return self.remote_url.strip().rstrip("/")
        return f"http://127.0.0.1:{self.remote_port}"

    def ensure_local_dirs(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        (self.state_dir / "locks").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "images").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "videos").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "chats").mkdir(parents=True, exist_ok=True)


def load_settings(
    *,
    root_dir: Path | None = None,
    models_file: Path | None = None,
    state_dir: Path | None = None,
    output_dir: Path | None = None,
    remote_url: str | None = None,
    generate_timeout: float | None = None,
) -> Settings:
    if root_dir is not None:
        resolved_root = root_dir.resolve()
    elif os.getenv("COLAB_STUDIO_ROOT"):
        resolved_root = Path(os.environ["COLAB_STUDIO_ROOT"]).expanduser().resolve()
    elif (REPO_ROOT / "models.yaml").is_file() and (REPO_ROOT / "pyproject.toml").is_file():
        resolved_root = REPO_ROOT
    else:
        # Wheel-installed outside repo checkout: use current working directory for writable workspace
        resolved_root = Path.cwd().resolve()

    env_file = resolved_root / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)

    resolved_models = (
        models_file
        if models_file is not None
        else (
            Path(os.environ["COLAB_MODELS_FILE"]).expanduser()
            if os.getenv("COLAB_MODELS_FILE")
            else _resolve_default_models_file(resolved_root)
        )
    )
    resolved_state = state_dir or Path(os.getenv("COLAB_STATE_DIR", str(resolved_root / ".state")))
    resolved_output = output_dir or Path(os.getenv("COLAB_OUTPUT_DIR", str(resolved_root / "outputs")))

    raw_remote_port = os.getenv("REMOTE_PORT", "8000").strip() or "8000"
    raw_remote_server_port = os.getenv("REMOTE_SERVER_PORT", "8000").strip() or "8000"
    raw_local_port = os.getenv("LOCAL_PORT", "3000").strip() or "3000"
    raw_timeout = (
        generate_timeout
        if generate_timeout is not None
        else float(os.getenv("GENERATE_TIMEOUT", "300").strip() or "300")
    )
    raw_keepalive = int(os.getenv("KEEPALIVE_INTERVAL", "600").strip() or "600")

    env_remote_url = os.getenv("REMOTE_URL", "").strip()
    effective_remote_override = (remote_url.strip() if remote_url and remote_url.strip() else env_remote_url) or None

    raw_drive_root = os.getenv("DRIVE_ROOT", "colab-studio").strip().strip("/") or "colab-studio"
    validate_safe_identifier(raw_drive_root, "DRIVE_ROOT")
    raw_work_root = os.getenv("REMOTE_WORK_ROOT", "/content/workstation").strip().rstrip("/") or "/content/workstation"

    return Settings(
        root_dir=resolved_root,
        models_file=resolved_models,
        state_dir=resolved_state,
        output_dir=resolved_output,
        static_dir=_resolve_static_dir(resolved_root),
        remote_dir=_resolve_remote_dir(resolved_root),
        default_session=validate_safe_identifier(os.getenv("COLAB_SESSION", "pony-v7").strip() or "pony-v7", "COLAB_SESSION"),
        prep_session=validate_safe_identifier(os.getenv("COLAB_PREP_SESSION", "cws-prep").strip() or "cws-prep", "COLAB_PREP_SESSION"),
        default_gpu=normalize_gpu(os.getenv("COLAB_GPU", "L4").strip().upper() or "L4"),
        remote_port=int(raw_remote_port),
        remote_server_port=int(raw_remote_server_port),
        remote_url=effective_remote_override,
        local_host=os.getenv("LOCAL_HOST", "127.0.0.1").strip() or "127.0.0.1",
        local_port=int(raw_local_port),
        drive_root_name=raw_drive_root,
        remote_work_root=raw_work_root,
        generate_timeout=raw_timeout,
        keepalive_interval=raw_keepalive,
        ssh_identity=os.getenv("SSH_IDENTITY", "").strip() or None,
        hf_token=os.getenv("HF_TOKEN", "").strip() or None,
    )
