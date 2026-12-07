"""YAML-backed Model Registry, strict input validation, and GPU guardrails."""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

from colab_studio.config import GPU_CATALOG, normalize_gpu, validate_safe_identifier
from colab_studio.locking import atomic_write_text, file_lock

Capability = Literal["chat", "image", "video"]
RuntimeType = Literal[
    "transformers",
    "vllm",
    "llama_cpp",
    "diffusers_auraflow",
    "diffusers_flux",
    "diffusers_sdxl",
    "diffusers_auto",
    "diffusers_wan",
    "diffusers_ltx",
    "diffusers_cogvideox",
]

SAFE_REPO_RE = re.compile(r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+$")
SAFE_REVISION_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._/-]{0,127}$")
SAFE_GGUF_FILE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._/-]{0,255}\.gguf$", re.IGNORECASE)
# Strict PEP-508-like package specifier: rejects CLI flags (-e, --index-url), URLs, quotes, shell/Python metachars
SAFE_PIP_SPEC_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}(\[[A-Za-z0-9,._-]{1,64}\])?"
    r"((?:==|!=|>=|<=|~=|===|>|<)[A-Za-z0-9._*+-]+(?:,(?:==|!=|>=|<=|~=|===|>|<)[A-Za-z0-9._*+-]+)*)?$"
)
SAFE_GLOB_PATTERN_RE = re.compile(r"^[A-Za-z0-9._/*?-]{1,160}$")

# Non-PyTorch framework weights that Colab Studio never loads (Flax/JAX, ONNX, OpenVINO, TF/CoreML).
DEFAULT_DOWNLOAD_IGNORE_PATTERNS: tuple[str, ...] = (
    "*.msgpack",
    "*.onnx",
    "*.onnx_data",
    "*openvino*",
    "*.tflite",
    "*.mlmodel",
    "*.h5",
)

RUNTIME_CAPABILITY_MAP: dict[str, Capability] = {
    "transformers": "chat",
    "vllm": "chat",
    "llama_cpp": "chat",
    "diffusers_auraflow": "image",
    "diffusers_flux": "image",
    "diffusers_sdxl": "image",
    "diffusers_auto": "image",
    "diffusers_wan": "video",
    "diffusers_ltx": "video",
    "diffusers_cogvideox": "video",
}


def validate_pip_package_spec(spec: str) -> str:
    cleaned = spec.strip()
    if not cleaned or cleaned.startswith("-") or not SAFE_PIP_SPEC_RE.match(cleaned):
        raise ValueError(
            f"不安全的 pip 依赖声明 '{spec}'：仅允许标准包名与版本约束（如 'peft>=0.13.0'），禁止参数标志、URL 或脚本字符"
        )
    return cleaned


def validate_download_pattern(pattern: str) -> str:
    cleaned = pattern.strip()
    if (
        not cleaned
        or cleaned.startswith(("-", "/"))
        or ".." in cleaned
        or not SAFE_GLOB_PATTERN_RE.match(cleaned)
    ):
        raise ValueError(
            f"不安全的下载过滤规则 '{pattern}'：仅允许相对路径 glob（字母/数字/._/*?-），禁止前导斜杠、'-' 或 '..'"
        )
    return cleaned


def validate_lora_reference(value: str | None) -> str | None:
    """Allow only safe checkpoint IDs (under Drive checkpoints/) or explicit `hf:owner/repo`."""
    if value is None:
        return None
    val = value.strip()
    if not val:
        return None
    if val.startswith("hf:"):
        repo = val[3:]
        if not SAFE_REPO_RE.match(repo):
            raise ValueError(f"lora_path '{value}' 的 hf: 格式无效，需为 'hf:owner/repo'")
        return val
    # Must be a safe single checkpoint directory name (no '/', no '..')
    return validate_safe_identifier(val, "lora_path")


class ModelSpec(BaseModel):
    key: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=120)
    capability: Capability
    repo_id: str = Field(..., min_length=3, max_length=200)
    revision: str | None = Field(default=None, max_length=128)
    runtime: RuntimeType
    recommended_gpu: str = Field(default="L4")
    min_vram_gb: float = Field(default=16.0, ge=0.0, le=192.0)
    disk_gb: float = Field(default=15.0, ge=0.1, le=2000.0)
    supports_vision: bool = False
    supports_lora_training: bool = False
    trust_remote_code: bool = False
    cpu_offload_gpus: list[str] = Field(default_factory=list)
    lora_path: str | None = None
    base_model_key: str | None = None
    gguf_file: str | None = Field(default=None, max_length=256)
    download_allow_patterns: list[str] = Field(default_factory=list)
    download_ignore_patterns: list[str] = Field(default_factory=list)
    default_params: dict[str, Any] = Field(default_factory=dict)
    pip_packages: list[str] = Field(default_factory=list)
    notes: str = ""

    @field_validator("key")
    @classmethod
    def validate_key(cls, value: str) -> str:
        return validate_safe_identifier(value, "模型 key")

    @field_validator("base_model_key")
    @classmethod
    def validate_base_model_key(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return validate_safe_identifier(value, "base_model_key")

    @field_validator("repo_id")
    @classmethod
    def validate_repo_id(cls, value: str) -> str:
        val = value.strip()
        if not SAFE_REPO_RE.match(val):
            raise ValueError("repo_id 必须为 HuggingFace 'owner/repo' 格式")
        return val

    @field_validator("revision")
    @classmethod
    def validate_revision(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        val = value.strip()
        if ".." in val or not SAFE_REVISION_RE.match(val):
            raise ValueError(f"revision '{value}' 格式非法")
        return val

    @field_validator("recommended_gpu")
    @classmethod
    def validate_gpu(cls, value: str) -> str:
        return normalize_gpu(value)

    @field_validator("cpu_offload_gpus")
    @classmethod
    def validate_offload_gpus(cls, values: list[str]) -> list[str]:
        return [normalize_gpu(g) for g in values]

    @field_validator("lora_path")
    @classmethod
    def validate_lora_path(cls, value: str | None) -> str | None:
        return validate_lora_reference(value)

    @field_validator("gguf_file")
    @classmethod
    def validate_gguf_file(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        val = value.strip()
        if ".." in val or val.startswith("/") or not SAFE_GGUF_FILE_RE.match(val):
            raise ValueError(f"gguf_file '{value}' 格式非法：须为相对仓库路径且以 .gguf 结尾")
        return val

    @field_validator("pip_packages")
    @classmethod
    def validate_pip_packages(cls, values: list[str]) -> list[str]:
        if len(values) > 20:
            raise ValueError("pip_packages 最多允许声明 20 个附加包")
        return [validate_pip_package_spec(pkg) for pkg in values]

    @field_validator("download_allow_patterns", "download_ignore_patterns")
    @classmethod
    def validate_download_patterns(cls, values: list[str]) -> list[str]:
        if len(values) > 50:
            raise ValueError("下载过滤规则最多允许声明 50 条")
        return [validate_download_pattern(pat) for pat in values]

    def model_post_init(self, context: Any, /) -> None:
        if self.runtime != "diffusers_auto":
            expected = RUNTIME_CAPABILITY_MAP.get(self.runtime)
            if expected and expected != self.capability:
                raise ValueError(f"运行时 '{self.runtime}' 对应的能力为 '{expected}'，与 '{self.capability}' 不一致")
        if self.supports_vision and self.runtime in ("vllm", "llama_cpp"):
            raise ValueError(f"运行时 '{self.runtime}' 暂不支持多模态视觉输入，请使用 'transformers'")
        if self.lora_path and self.runtime == "llama_cpp":
            raise ValueError("运行时 'llama_cpp' 暂不支持挂载 LoRA adapter")


_SPLIT_GGUF_RE = re.compile(r"^(.*)-\d{5}-of-(\d{5})\.gguf$", re.IGNORECASE)


def _gguf_allow_pattern(gguf_file: str) -> str:
    """Expand a split GGUF shard filename (e.g. `foo-00001-of-00002.gguf`) to preserve all sibling shards."""
    match = _SPLIT_GGUF_RE.match(gguf_file)
    if match:
        prefix, total = match.groups()
        return f"{prefix}-*-of-{total}.gguf"
    return gguf_file


def _normalize_repo_glob(pattern: str) -> str:
    """Align glob normalization with `huggingface_hub.utils._paths.filter_repo_objects`."""
    pat = pattern.strip()
    while pat.startswith("./"):
        pat = pat[2:]
    if pat.endswith("/"):
        pat = f"{pat}*"
    return pat


def resolve_download_patterns(model: ModelSpec) -> tuple[list[str], list[str]]:
    """Return normalized `(allow_patterns, ignore_patterns)` shared by both HuggingFace download and Drive prune."""
    allow: list[str] = []
    for raw_pat in model.download_allow_patterns:
        pat = _normalize_repo_glob(raw_pat)
        if pat and pat not in allow:
            allow.append(pat)
    if model.gguf_file:
        gguf_pat = _normalize_repo_glob(_gguf_allow_pattern(model.gguf_file))
        if gguf_pat and ((not allow and model.runtime == "llama_cpp") or (allow and gguf_pat not in allow)):
            allow.append(gguf_pat)

    ignore: list[str] = []
    for raw_pat in (*DEFAULT_DOWNLOAD_IGNORE_PATTERNS, *model.download_ignore_patterns):
        pat = _normalize_repo_glob(raw_pat)
        if pat and pat not in ignore:
            ignore.append(pat)
    return allow, ignore


def filter_repo_paths(
    paths: Iterable[str],
    *,
    allow_patterns: Sequence[str] = (),
    ignore_patterns: Sequence[str] = (),
) -> list[str]:
    """Filter relative POSIX repo paths using the same glob semantics as `huggingface_hub` on Linux."""
    norm_allow = [_normalize_repo_glob(pat) for pat in allow_patterns if pat and pat.strip()]
    norm_ignore = [_normalize_repo_glob(pat) for pat in ignore_patterns if pat and pat.strip()]
    kept: list[str] = []
    for raw in paths:
        rel = raw.lstrip("/")
        if not rel or rel == ".cache" or rel.startswith(".cache/"):
            continue
        if norm_allow and not any(fnmatch.fnmatchcase(rel, pat) for pat in norm_allow):
            continue
        if norm_ignore and any(fnmatch.fnmatchcase(rel, pat) for pat in norm_ignore):
            continue
        kept.append(rel)
    return kept


class GpuGuardrailResult(BaseModel):
    level: Literal["ok", "warn", "block"]
    gpu: str
    recommended_gpu: str
    gpu_ccu_per_hour: float
    recommended_ccu_per_hour: float
    message: str
    suggest_cpu_offload: bool = False
    suggest_4bit: bool = False


def evaluate_deploy_gpu(model: ModelSpec, target_gpu: str) -> GpuGuardrailResult:
    """Check whether target GPU fits model VRAM and avoids obvious CCU waste."""
    gpu = normalize_gpu(target_gpu)
    rec = normalize_gpu(model.recommended_gpu)
    spec = GPU_CATALOG[gpu]
    rec_spec = GPU_CATALOG[rec]
    preset_offload = gpu in model.cpu_offload_gpus

    if gpu == "CPU" and model.min_vram_gb > 0:
        return GpuGuardrailResult(
            level="block",
            gpu=gpu,
            recommended_gpu=rec,
            gpu_ccu_per_hour=spec.ccu_per_hour,
            recommended_ccu_per_hour=rec_spec.ccu_per_hour,
            message=f"模型 '{model.key}' 需要至少 {model.min_vram_gb:.0f}GB 显存，不能在纯 CPU 实例上部署推理（推荐 {rec}）。",
        )

    if spec.vram_gb < model.min_vram_gb:
        margin_ok = spec.vram_gb >= model.min_vram_gb * 0.72
        if margin_ok:
            if model.capability == "chat" and model.runtime == "transformers":
                return GpuGuardrailResult(
                    level="warn",
                    gpu=gpu,
                    recommended_gpu=rec,
                    gpu_ccu_per_hour=spec.ccu_per_hour,
                    recommended_ccu_per_hour=rec_spec.ccu_per_hour,
                    message=(
                        f"{gpu} 显存 {spec.vram_gb}GB 略低于推荐 {model.min_vram_gb}GB，"
                        f"建议开启 4-bit 量化（约占 5-6GB 显存）或改用 {rec}。"
                    ),
                    suggest_cpu_offload=True,
                    suggest_4bit=True,
                )
            if model.runtime == "diffusers_auraflow" and (
                model.gguf_file or model.repo_id == "purplesmartai/pony-v7-base"
            ):
                gguf_name = model.gguf_file or "gguf/base-v7-Q8_0.gguf"
                return GpuGuardrailResult(
                    level="warn",
                    gpu=gpu,
                    recommended_gpu=rec,
                    gpu_ccu_per_hour=spec.ccu_per_hour,
                    recommended_ccu_per_hour=rec_spec.ccu_per_hour,
                    message=(
                        f"{gpu} 显存 {spec.vram_gb}GB，将自动启用 GGUF Q8_0 量化（{gguf_name}）与硬件 FP16 推理，"
                        f"可稳定运行（如需更快满血精度可改用 {rec}）。"
                    ),
                    suggest_cpu_offload=False,
                )
            return GpuGuardrailResult(
                level="warn",
                gpu=gpu,
                recommended_gpu=rec,
                gpu_ccu_per_hour=spec.ccu_per_hour,
                recommended_ccu_per_hour=rec_spec.ccu_per_hour,
                message=(
                    f"{gpu} 显存 {spec.vram_gb}GB 略低于推荐 {model.min_vram_gb}GB，"
                    f"建议开启 cpu_offload 或改用 {rec}。"
                ),
                suggest_cpu_offload=True,
            )
        return GpuGuardrailResult(
            level="block",
            gpu=gpu,
            recommended_gpu=rec,
            gpu_ccu_per_hour=spec.ccu_per_hour,
            recommended_ccu_per_hour=rec_spec.ccu_per_hour,
            message=(
                f"{gpu} 显存仅 {spec.vram_gb}GB，远低于模型 '{model.key}' 最低需求 {model.min_vram_gb}GB，"
                f"请改用 {rec}（{rec_spec.vram_gb}GB）。"
            ),
        )

    if spec.ccu_per_hour >= 8.0 and rec_spec.ccu_per_hour <= 2.0:
        return GpuGuardrailResult(
            level="warn",
            gpu=gpu,
            recommended_gpu=rec,
            gpu_ccu_per_hour=spec.ccu_per_hour,
            recommended_ccu_per_hour=rec_spec.ccu_per_hour,
            message=(
                f"防烧钱提醒：模型 '{model.key}' 推荐用 {rec}（{rec_spec.ccu_per_hour} CCU/h），"
                f"当前所选 {gpu} 费率高达 {spec.ccu_per_hour} CCU/h，除非追求极致速度否则建议切回 {rec}。"
            ),
            suggest_cpu_offload=preset_offload,
        )

    if gpu == "H100" and rec == "G4":
        return GpuGuardrailResult(
            level="warn",
            gpu=gpu,
            recommended_gpu=rec,
            gpu_ccu_per_hour=spec.ccu_per_hour,
            recommended_ccu_per_hour=rec_spec.ccu_per_hour,
            message="防烧钱提醒：G4（96GB，10.05 CCU/h）显存更大且比 H100（18.05 CCU/h）便宜近一半，优先推荐 G4。",
            suggest_cpu_offload=preset_offload,
        )

    offload_note = "（已按模型预设自动开启 cpu_offload）" if preset_offload else ""
    return GpuGuardrailResult(
        level="ok",
        gpu=gpu,
        recommended_gpu=rec,
        gpu_ccu_per_hour=spec.ccu_per_hour,
        recommended_ccu_per_hour=rec_spec.ccu_per_hour,
        message=f"显卡档位匹配：{gpu}（{spec.vram_gb}GB，{spec.ccu_per_hour} CCU/h）{offload_note}。",
        suggest_cpu_offload=preset_offload,
    )


def evaluate_download_gpu(hardware: str, disk_gb: float, allow_gpu_download: bool = False) -> GpuGuardrailResult:
    """Enforce low-cost download rule: never download/upload heavy payloads using expensive GPUs."""
    gpu = normalize_gpu(hardware)
    spec = GPU_CATALOG[gpu]
    cpu_rate = GPU_CATALOG["CPU"].ccu_per_hour
    if gpu == "CPU":
        return GpuGuardrailResult(
            level="ok",
            gpu=gpu,
            recommended_gpu="CPU",
            gpu_ccu_per_hour=spec.ccu_per_hour,
            recommended_ccu_per_hour=cpu_rate,
            message=f"使用低耗 CPU 实例（约 {cpu_rate:.2f} CCU/h）处理下载/上传任务，相比 GPU 节省 90% 以上算力。",
        )

    if spec.ccu_per_hour >= 5.0 and not allow_gpu_download:
        return GpuGuardrailResult(
            level="block",
            gpu=gpu,
            recommended_gpu="CPU",
            gpu_ccu_per_hour=spec.ccu_per_hour,
            recommended_ccu_per_hour=cpu_rate,
            message=(
                f"已拦截防烧钱：禁止用高价 {gpu}（{spec.ccu_per_hour} CCU/h）直接下载/上传约 {disk_gb:.1f}GB 资源。"
                f"请先走低耗 CPU（约 {cpu_rate:.2f} CCU/h）会话落 Google Drive（如确需强制执行请传 --allow-gpu-download / --force-gpu）。"
            ),
        )

    return GpuGuardrailResult(
        level="warn",
        gpu=gpu,
        recommended_gpu="CPU",
        gpu_ccu_per_hour=spec.ccu_per_hour,
        recommended_ccu_per_hour=cpu_rate,
        message=f"提醒：正在使用 {gpu}（{spec.ccu_per_hour} CCU/h）执行下载/上传，常规建议改用低耗 CPU 会话（约 {cpu_rate:.2f} CCU/h）。",
    )


class ModelRegistry:
    """Loads and persists `models.yaml` with cross-process locking and atomic writes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock_path = path.with_name(f".{path.name}.lock")

    def _load_unlocked(self) -> list[ModelSpec]:
        if not self.path.exists():
            return []
        raw = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        if raw is None:
            return []
        if not isinstance(raw, dict) or not isinstance(raw.get("models", []), list):
            raise TypeError(f"模型注册表 {self.path} 格式无效：顶层需包含 models 列表")
        specs: list[ModelSpec] = []
        seen: set[str] = set()
        for item in raw.get("models", []):
            spec = ModelSpec.model_validate(item)
            if spec.key in seen:
                raise ValueError(f"模型注册表 {self.path} 中存在重复 key: '{spec.key}'")
            seen.add(spec.key)
            specs.append(spec)
        return specs

    def _save_unlocked(self, models: list[ModelSpec]) -> None:
        payload = {
            "version": 1,
            "models": [m.model_dump(exclude_none=True) for m in models],
        }
        text = yaml.safe_dump(payload, allow_unicode=True, sort_keys=False, width=100)
        atomic_write_text(self.path, text)

    def load_all(self) -> list[ModelSpec]:
        with file_lock(self._lock_path):
            return self._load_unlocked()

    def save_all(self, models: list[ModelSpec]) -> None:
        with file_lock(self._lock_path):
            self._save_unlocked(models)

    def list(self, capability: Capability | None = None) -> list[ModelSpec]:
        models = self.load_all()
        if capability:
            return [m for m in models if m.capability == capability]
        return models

    def get(self, key: str) -> ModelSpec:
        for model in self.load_all():
            if model.key == key:
                return model
        raise KeyError(f"未在模型库中找到模型 '{key}'，请先运行 `cws model list` 查看可用模型")

    def exists(self, key: str) -> bool:
        return any(m.key == key for m in self.load_all())

    def find_by_repo(self, repo_id: str) -> ModelSpec | None:
        for model in self.load_all():
            if model.repo_id == repo_id:
                return model
        return None

    def upsert(self, spec: ModelSpec, *, overwrite: bool = True) -> ModelSpec:
        with file_lock(self._lock_path):
            models = self._load_unlocked()
            replaced = False
            for idx, existing in enumerate(models):
                if existing.key == spec.key:
                    if not overwrite:
                        raise ValueError(f"模型 key '{spec.key}' 已存在，如需覆盖请显式传 --overwrite")
                    models[idx] = spec
                    replaced = True
                    break
            if not replaced:
                models.append(spec)
            self._save_unlocked(models)
        return spec

    def remove(self, key: str) -> bool:
        with file_lock(self._lock_path):
            models = self._load_unlocked()
            kept = [m for m in models if m.key != key]
            if len(kept) == len(models):
                return False
            self._save_unlocked(kept)
            return True
