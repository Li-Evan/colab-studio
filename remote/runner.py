"""Unified Remote Inference Runner executed on the Colab GPU VM.

Supports three capabilities behind one consistent FastAPI contract:
- chat  (transformers / vllm / llama_cpp, optional vision + optional PEFT LoRA)
- image (diffusers: AuraFlow / Flux / SDXL / AutoPipeline + optional LoRA)
- video (diffusers: Wan / LTX / CogVideoX / DiffusionPipeline -> MP4)
"""

from __future__ import annotations

import asyncio
import base64
import gc
import io
import os
import random
import tempfile
import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

MAX_SEED = 2**32 - 1

MODEL_KEY = os.getenv("MODEL_KEY", "pony-v7")
MODEL_ID = os.getenv("MODEL_ID", "purplesmartai/pony-v7-base")
MODEL_PATH = os.getenv("MODEL_PATH", "").strip() or MODEL_ID
MODEL_REVISION = os.getenv("MODEL_REVISION", "").strip() or None
CAPABILITY = os.getenv("CAPABILITY", "image").strip().lower()
RUNTIME = os.getenv("RUNTIME", "diffusers_auraflow").strip().lower()
SUPPORTS_VISION = os.getenv("SUPPORTS_VISION", "0") == "1"
TRUST_REMOTE_CODE = os.getenv("TRUST_REMOTE_CODE", "0") == "1"
LORA_PATH = os.getenv("LORA_PATH", "").strip() or None
CPU_OFFLOAD = os.getenv("CPU_OFFLOAD", "0") == "1"
LOAD_IN_4BIT = os.getenv("LOAD_IN_4BIT", "0") == "1"
GGUF_FILE = os.getenv("GGUF_FILE", "").strip()
INSTANCE_ID = os.getenv("SERVER_INSTANCE_ID", "")


class RuntimeState:
    def __init__(self) -> None:
        self.status: str = "loading"
        self.load_stage: str = "initializing"
        self.error: str | None = None
        self.engine: Any = None
        self.tokenizer: Any = None
        self.processor: Any = None
        self.gpu_name: str = "unknown"
        self.vram_gb: float | None = None
        self.dtype_name: str = "unknown"
        self.busy: bool = False
        self.lock: asyncio.Lock | None = None


state = RuntimeState()


def _detect_gpu() -> tuple[str, float, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("当前 Colab 实例没有可用 CUDA GPU，请确认开卡时选择了 GPU（如 T4 / L4 / A100 / G4）")
    props = torch.cuda.get_device_properties(0)
    gpu_name = props.name
    vram_gb = round(props.total_memory / (1024**3), 1)
    # Only Ampere (sm_80) and newer have native hardware BF16 Tensor Cores;
    # Turing (T4, sm_75) reports is_bf16_supported()=True via slow software emulation (~6x slower than FP16).
    major, _ = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if (major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    return gpu_name, vram_gb, dtype


def _revision_kwarg(source: str) -> dict[str, Any]:
    # Only pass revision when loading directly from HuggingFace Hub (not a staged local dir)
    if MODEL_REVISION and not Path(source).exists():
        return {"revision": MODEL_REVISION}
    return {}


def _load_chat_engine(source: str, dtype: Any) -> None:
    if SUPPORTS_VISION and RUNTIME in ("vllm", "llama_cpp"):
        raise RuntimeError(f"运行时 '{RUNTIME}' 暂不支持多模态视觉输入，请改用 'transformers'")

    if RUNTIME == "vllm":
        from vllm import LLM

        state.load_stage = "loading_vllm"
        vllm_kwargs: dict[str, Any] = {
            "model": source,
            "dtype": "bfloat16" if str(dtype).endswith("bfloat16") else "float16",
            "trust_remote_code": TRUST_REMOTE_CODE,
            "gpu_memory_utilization": float(os.getenv("VLLM_GPU_UTIL", "0.90")),
            **_revision_kwarg(source),
        }
        if LORA_PATH:
            vllm_kwargs["enable_lora"] = True
        state.engine = LLM(**vllm_kwargs)
        state.tokenizer = state.engine.get_tokenizer()
        return

    if RUNTIME == "llama_cpp":
        if LORA_PATH:
            raise RuntimeError("运行时 'llama_cpp' 暂不支持挂载 LoRA adapter")
        from llama_cpp import Llama

        state.load_stage = "loading_llama_cpp"
        model_file = Path(source)
        if not model_file.exists():
            raise RuntimeError(
                f"llama_cpp 需要已下载到本地/Drive 的 .gguf 文件或目录（当前路径不存在: {source}）。"
                "请先执行 `cws model download <key>` 预下载后再部署。"
            )
        if model_file.is_dir():
            if GGUF_FILE:
                configured = (model_file / GGUF_FILE).resolve()
                if not configured.is_relative_to(model_file.resolve()) or not configured.is_file():
                    raise RuntimeError(f"目录 {source} 中未找到指定的 GGUF 文件：{GGUF_FILE}")
                model_file = configured
            else:
                ggufs = sorted(p for p in model_file.rglob("*.gguf") if p.is_file())
                if not ggufs:
                    raise RuntimeError(f"目录 {source} 中未找到 .gguf 模型文件")
                first_shards = [p for p in ggufs if "-00001-of-" in p.name.lower()]
                model_file = first_shards[0] if first_shards else ggufs[0]
        state.engine = Llama(
            model_path=str(model_file),
            n_gpu_layers=-1,
            n_ctx=int(os.getenv("LLAMA_N_CTX", "8192")),
            verbose=False,
        )
        return

    # Default: HuggingFace transformers (+ optional 4-bit + optional vision + optional PEFT LoRA)
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    state.load_stage = "loading_transformers"
    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": TRUST_REMOTE_CODE,
        **_revision_kwarg(source),
    }
    if LOAD_IN_4BIT:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kwargs["torch_dtype"] = dtype

    if SUPPORTS_VISION:
        from transformers import AutoModelForImageTextToText

        state.processor = AutoProcessor.from_pretrained(
            source, trust_remote_code=TRUST_REMOTE_CODE, **_revision_kwarg(source)
        )
        model = AutoModelForImageTextToText.from_pretrained(source, **load_kwargs)
    else:
        state.tokenizer = AutoTokenizer.from_pretrained(
            source, trust_remote_code=TRUST_REMOTE_CODE, **_revision_kwarg(source)
        )
        model = AutoModelForCausalLM.from_pretrained(source, **load_kwargs)

    if LORA_PATH:
        from peft import PeftModel

        state.load_stage = "loading_lora_adapter"
        model = PeftModel.from_pretrained(model, LORA_PATH)

    model.eval()
    state.engine = model


def _is_fp16_weight_name(name: str) -> bool:
    """Recognize single and sharded Diffusers fp16 weight filenames."""
    import re

    return bool(
        re.search(
            r"(?:\.fp16(?:-\d+-of-\d+)?|-\d+-of-\d+\.fp16)\.(?:safetensors|bin)$",
            name,
        )
    )


def _component_weight_files(subdir: Path) -> list[str]:
    return [
        p.name
        for p in subdir.iterdir()
        if p.is_file() and (p.name.endswith(".safetensors") or p.name.endswith(".bin"))
    ]


def _local_dir_fp16_status(source: str) -> tuple[bool, bool]:
    """Inspect a local diffusers directory and return `(prefer_fp16_variant, all_have_default_weights)`.

    Requests `variant="fp16"` when every weight-bearing component offers `.fp16.` weights OR when at least
    one component ONLY has `.fp16.` weights and every remaining component has a usable `.fp16.` or default file
    (Diffusers falls back per-component to default weights when a component lacks the requested variant).
    """
    src = Path(source)
    if not src.is_dir():
        return False, False

    component_dirs: list[Path] = []
    index_file = src / "model_index.json"
    if index_file.is_file():
        try:
            import json

            index_data = json.loads(index_file.read_text(encoding="utf-8"))
            if isinstance(index_data, dict):
                for key, val in index_data.items():
                    if (
                        key.startswith("_")
                        or not isinstance(val, list)
                        or len(val) != 2
                        or not isinstance(val[0], str)
                        or not isinstance(val[1], str)
                    ):
                        continue
                    cand = src / key
                    if cand.is_dir():
                        component_dirs.append(cand)
        except (OSError, ValueError):
            component_dirs = []
    if not component_dirs:
        component_dirs = [p for p in src.iterdir() if p.is_dir() and not p.name.startswith(".")]

    comp_flags: list[tuple[bool, bool]] = []
    for sub in component_dirs:
        weight_files = _component_weight_files(sub)
        if not weight_files:
            continue
        has_fp16 = any(_is_fp16_weight_name(name) for name in weight_files)
        has_default = any(not _is_fp16_weight_name(name) for name in weight_files)
        comp_flags.append((has_fp16, has_default))

    if not comp_flags:
        return False, False
    all_have_fp16 = all(fp16 for fp16, _ in comp_flags)
    all_have_default = all(default for _, default in comp_flags)
    any_requires_fp16 = any(fp16 and not default for fp16, default in comp_flags)
    all_loadable_with_fp16 = all(fp16 or default for fp16, default in comp_flags)
    prefer_fp16 = all_have_fp16 or (any_requires_fp16 and all_loadable_with_fp16)
    return prefer_fp16, all_have_default


def _load_pipeline_prefer_fp16(pipeline_cls: Any, source: str, dtype: Any, kwargs: dict[str, Any]) -> Any:
    """Load half-precision pipelines using `variant="fp16"` when supported by the local dir or remote repo."""
    import torch

    if dtype in (torch.float16, torch.bfloat16) and "variant" not in kwargs:
        if Path(source).is_dir():
            supports_fp16, has_default = _local_dir_fp16_status(source)
            if supports_fp16:
                try:
                    return pipeline_cls.from_pretrained(source, variant="fp16", **kwargs)
                except (OSError, ValueError):
                    if not has_default:
                        raise
            return pipeline_cls.from_pretrained(source, **kwargs)
        try:
            return pipeline_cls.from_pretrained(source, variant="fp16", **kwargs)
        except (OSError, ValueError):
            return pipeline_cls.from_pretrained(source, **kwargs)
    return pipeline_cls.from_pretrained(source, **kwargs)


def _load_image_engine(source: str, dtype: Any) -> None:
    import diffusers
    import torch

    state.load_stage = f"loading_{RUNTIME}"
    kwargs: dict[str, Any] = {"torch_dtype": dtype, **_revision_kwarg(source)}

    if RUNTIME == "diffusers_auraflow" and GGUF_FILE:
        from huggingface_hub import hf_hub_download

        state.load_stage = "loading_auraflow_gguf"
        local_gguf = Path(source) / GGUF_FILE if Path(source).is_dir() else None
        if local_gguf is not None and local_gguf.is_file():
            gguf_path = str(local_gguf)
        else:
            gguf_path = hf_hub_download(repo_id=MODEL_ID, filename=GGUF_FILE, **_revision_kwarg(MODEL_ID))

        # Staged load for low-RAM T4 VMs (12GB host RAM): place quantized transformer directly on CUDA first,
        # then load text_encoder + VAE in fp16 variant when available to avoid CPU RAM OOM.
        transformer = diffusers.AuraFlowTransformer2DModel.from_single_file(
            gguf_path,
            quantization_config=diffusers.GGUFQuantizationConfig(compute_dtype=dtype),
            torch_dtype=dtype,
        )
        if not CPU_OFFLOAD:
            transformer = transformer.to("cuda")
        gc.collect()

        pipe_kwargs = {**kwargs, "transformer": transformer}
        if dtype == torch.float16:
            try:
                pipe = diffusers.AuraFlowPipeline.from_pretrained(source, variant="fp16", **pipe_kwargs)
            except (OSError, ValueError):
                pipe = diffusers.AuraFlowPipeline.from_pretrained(source, **pipe_kwargs)
        else:
            pipe = diffusers.AuraFlowPipeline.from_pretrained(source, **pipe_kwargs)
    elif RUNTIME == "diffusers_auraflow":
        pipe = diffusers.AuraFlowPipeline.from_pretrained(source, **kwargs)
    elif RUNTIME == "diffusers_flux":
        pipe = diffusers.FluxPipeline.from_pretrained(source, **kwargs)
    elif RUNTIME == "diffusers_sdxl":
        pipe = _load_pipeline_prefer_fp16(diffusers.StableDiffusionXLPipeline, source, dtype, kwargs)
    else:
        pipe = _load_pipeline_prefer_fp16(diffusers.AutoPipelineForText2Image, source, dtype, kwargs)

    if LORA_PATH:
        state.load_stage = "loading_lora_weights"
        pipe.load_lora_weights(LORA_PATH)

    if CPU_OFFLOAD:
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to("cuda")

    if hasattr(pipe, "vae"):
        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
    state.engine = pipe


def _load_video_engine(source: str, dtype: Any) -> None:
    import diffusers

    state.load_stage = f"loading_{RUNTIME}"
    kwargs: dict[str, Any] = {"torch_dtype": dtype, **_revision_kwarg(source)}
    if RUNTIME == "diffusers_wan" and hasattr(diffusers, "WanPipeline"):
        pipe = diffusers.WanPipeline.from_pretrained(source, **kwargs)
    elif RUNTIME == "diffusers_ltx" and hasattr(diffusers, "LTXPipeline"):
        pipe = diffusers.LTXPipeline.from_pretrained(source, **kwargs)
    elif RUNTIME == "diffusers_cogvideox" and hasattr(diffusers, "CogVideoXPipeline"):
        pipe = diffusers.CogVideoXPipeline.from_pretrained(source, **kwargs)
    else:
        pipe = diffusers.DiffusionPipeline.from_pretrained(source, **kwargs)

    if LORA_PATH:
        if not hasattr(pipe, "load_lora_weights"):
            raise RuntimeError(f"当前视频管线 {type(pipe).__name__} 不支持挂载 LoRA 权重（LORA_PATH={LORA_PATH}）")
        state.load_stage = "loading_lora_weights"
        pipe.load_lora_weights(LORA_PATH)

    if CPU_OFFLOAD:
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to("cuda")

    if hasattr(pipe, "vae"):
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
    state.engine = pipe


def load_model_engine() -> None:
    try:
        gpu_name, vram_gb, dtype = _detect_gpu()
        state.gpu_name = gpu_name
        state.vram_gb = vram_gb
        state.dtype_name = str(dtype).replace("torch.", "")

        source = MODEL_PATH
        if CAPABILITY == "chat":
            _load_chat_engine(source, dtype)
        elif CAPABILITY == "image":
            _load_image_engine(source, dtype)
        elif CAPABILITY == "video":
            _load_video_engine(source, dtype)
        else:
            raise RuntimeError(f"不支持的模型能力类型: {CAPABILITY}")

        state.load_stage = "ready"
        state.status = "ready"
    except Exception as exc:  # noqa: BLE001
        state.status = "error"
        state.load_stage = "failed"
        state.error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.lock = asyncio.Lock()
    if os.getenv("SKIP_MODEL_LOAD") != "1":
        thread = threading.Thread(target=load_model_engine, daemon=True)
        thread.start()
    yield


app = FastAPI(title="Colab Studio Unified Remote Runner", lifespan=lifespan)


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[dict[str, Any]]


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    negative_prompt: str = Field(default="", max_length=2000)
    width: int = Field(default=1024, ge=512, le=1536)
    height: int = Field(default=1024, ge=512, le=1536)
    steps: int = Field(default=30, ge=1, le=60)
    guidance_scale: float = Field(default=4.0, ge=0.0, le=15.0)
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED)

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("提示词不能为空")
        return stripped

    @field_validator("width", "height")
    @classmethod
    def must_be_multiple_of_16(cls, value: int) -> int:
        if value % 16 != 0:
            raise ValueError("宽高必须是 16 的倍数")
        return value


class VideoGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    negative_prompt: str = Field(default="", max_length=2000)
    width: int = Field(default=832, ge=256, le=1280)
    height: int = Field(default=480, ge=256, le=1280)
    num_frames: int = Field(default=49, ge=9, le=161)
    fps: int = Field(default=16, ge=6, le=30)
    steps: int = Field(default=30, ge=1, le=80)
    guidance_scale: float = Field(default=5.0, ge=0.0, le=15.0)
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED)

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("提示词不能为空")
        return stripped

    @field_validator("width", "height")
    @classmethod
    def must_be_multiple_of_16(cls, value: int) -> int:
        if value % 16 != 0:
            raise ValueError("宽高必须是 16 的倍数")
        return value


def _messages_have_images(messages: list[ChatMessage]) -> bool:
    for msg in messages:
        if isinstance(msg.content, list):
            for item in msg.content:
                if isinstance(item, dict) and item.get("type") in ("image_url", "image"):
                    return True
    return False


def _extract_plain_text_messages(messages: list[ChatMessage]) -> list[dict[str, str]]:
    """Extract strictly text-only messages, rejecting any image parts instead of stringifying Base64."""
    result: list[dict[str, str]] = []
    for msg in messages:
        if isinstance(msg.content, str):
            result.append({"role": msg.role, "content": msg.content})
            continue
        texts: list[str] = []
        for item in msg.content:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "text":
                texts.append(str(item.get("text", "")))
            elif item_type in ("image_url", "image"):
                raise HTTPException(
                    status_code=400,
                    detail=f"当前模型 '{MODEL_KEY}'（runtime={RUNTIME}, vision={SUPPORTS_VISION}）不支持图片输入",
                )
        result.append({"role": msg.role, "content": "\n".join(texts)})
    return result


def _extract_images_and_messages(messages: list[ChatMessage]) -> tuple[list[dict[str, Any]], list[Any]]:
    from PIL import Image

    normalized: list[dict[str, Any]] = []
    images: list[Any] = []

    for msg in messages:
        if isinstance(msg.content, str):
            normalized.append({"role": msg.role, "content": msg.content})
            continue

        parts: list[dict[str, Any]] = []
        for item in msg.content:
            item_type = item.get("type")
            if item_type == "text":
                parts.append({"type": "text", "text": str(item.get("text", ""))})
            elif item_type == "image_url":
                url = ""
                raw_img = item.get("image_url")
                if isinstance(raw_img, dict):
                    url = str(raw_img.get("url", ""))
                elif isinstance(raw_img, str):
                    url = raw_img
                if not url.startswith("data:image/") or "," not in url:
                    raise HTTPException(status_code=400, detail="多模态图片仅支持 data:image/*;base64,... 格式")
                raw_bytes = base64.b64decode(url.split(",", 1)[1])
                pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                images.append(pil_img)
                parts.append({"type": "image"})
        normalized.append({"role": msg.role, "content": parts if parts else ""})

    return normalized, images


def run_chat_inference(req: ChatRequest) -> dict[str, Any]:
    start = time.perf_counter()

    if RUNTIME == "llama_cpp":
        plain_msgs = _extract_plain_text_messages(req.messages)
        result = state.engine.create_chat_completion(
            messages=plain_msgs,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            seed=req.seed,
        )
        reply = result["choices"][0]["message"]["content"]
        usage = result.get("usage", {})
        elapsed = round(time.perf_counter() - start, 2)
        return {"reply": reply, "usage": usage, "elapsed_sec": elapsed}

    if RUNTIME == "vllm":
        from vllm import SamplingParams

        plain_msgs = _extract_plain_text_messages(req.messages)
        prompt = state.tokenizer.apply_chat_template(plain_msgs, tokenize=False, add_generation_prompt=True)
        params = SamplingParams(
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            seed=req.seed,
        )
        gen_kwargs: dict[str, Any] = {}
        if LORA_PATH:
            from vllm.lora.request import LoRARequest

            gen_kwargs["lora_request"] = LoRARequest("custom_lora", 1, LORA_PATH)
        outputs = state.engine.generate([prompt], params, **gen_kwargs)
        out = outputs[0]
        reply = out.outputs[0].text
        usage = {
            "prompt_tokens": len(out.prompt_token_ids),
            "completion_tokens": len(out.outputs[0].token_ids),
            "total_tokens": len(out.prompt_token_ids) + len(out.outputs[0].token_ids),
        }
        elapsed = round(time.perf_counter() - start, 2)
        return {"reply": reply, "usage": usage, "elapsed_sec": elapsed}

    # HuggingFace transformers path (text + optional vision)
    import torch

    if req.seed is not None:
        torch.manual_seed(req.seed)

    if SUPPORTS_VISION and state.processor is not None:
        norm_msgs, images = _extract_images_and_messages(req.messages)
        prompt = state.processor.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=True)
        proc_kwargs: dict[str, Any] = {"text": [prompt], "return_tensors": "pt", "padding": True}
        if images:
            proc_kwargs["images"] = images
        inputs = state.processor(**proc_kwargs).to(state.engine.device)
        prompt_len = inputs["input_ids"].shape[-1]
        gen_kwargs = {
            "max_new_tokens": req.max_tokens,
            "do_sample": req.temperature > 0,
        }
        if req.temperature > 0:
            gen_kwargs["temperature"] = req.temperature
            gen_kwargs["top_p"] = req.top_p
        with torch.inference_mode():
            out_ids = state.engine.generate(**inputs, **gen_kwargs)
        new_tokens = out_ids[0][prompt_len:]
        reply = state.processor.decode(new_tokens, skip_special_tokens=True)
        comp_len = int(new_tokens.shape[-1])
    else:
        plain_msgs = _extract_plain_text_messages(req.messages)
        prompt = state.tokenizer.apply_chat_template(plain_msgs, tokenize=False, add_generation_prompt=True)
        inputs = state.tokenizer(prompt, return_tensors="pt").to(state.engine.device)
        prompt_len = int(inputs["input_ids"].shape[-1])
        gen_kwargs = {
            "max_new_tokens": req.max_tokens,
            "do_sample": req.temperature > 0,
        }
        if req.temperature > 0:
            gen_kwargs["temperature"] = req.temperature
            gen_kwargs["top_p"] = req.top_p
        with torch.inference_mode():
            out_ids = state.engine.generate(**inputs, **gen_kwargs)
        new_tokens = out_ids[0][prompt_len:]
        reply = state.tokenizer.decode(new_tokens, skip_special_tokens=True)
        comp_len = int(new_tokens.shape[-1])

    elapsed = round(time.perf_counter() - start, 2)
    return {
        "reply": reply,
        "usage": {
            "prompt_tokens": prompt_len,
            "completion_tokens": comp_len,
            "total_tokens": prompt_len + comp_len,
        },
        "elapsed_sec": elapsed,
    }


def run_image_inference(req: GenerateRequest, seed: int) -> tuple[str, float]:
    import torch

    start = time.perf_counter()
    device = "cpu" if CPU_OFFLOAD else "cuda"
    generator = torch.Generator(device=device).manual_seed(seed)

    kwargs: dict[str, Any] = {
        "prompt": req.prompt,
        "width": req.width,
        "height": req.height,
        "num_inference_steps": req.steps,
        "guidance_scale": req.guidance_scale,
        "generator": generator,
    }
    if req.negative_prompt.strip() and RUNTIME != "diffusers_flux":
        kwargs["negative_prompt"] = req.negative_prompt.strip()

    with torch.inference_mode():
        image = state.engine(**kwargs).images[0]

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    elapsed = round(time.perf_counter() - start, 2)
    return base64.b64encode(buf.getvalue()).decode("ascii"), elapsed


def run_video_inference(req: VideoGenerateRequest, seed: int) -> tuple[str, float]:
    import torch
    from diffusers.utils import export_to_video

    start = time.perf_counter()
    device = "cpu" if CPU_OFFLOAD else "cuda"
    generator = torch.Generator(device=device).manual_seed(seed)

    kwargs: dict[str, Any] = {
        "prompt": req.prompt,
        "width": req.width,
        "height": req.height,
        "num_frames": req.num_frames,
        "num_inference_steps": req.steps,
        "guidance_scale": req.guidance_scale,
        "generator": generator,
    }
    if req.negative_prompt.strip():
        kwargs["negative_prompt"] = req.negative_prompt.strip()

    with torch.inference_mode():
        output = state.engine(**kwargs)
        frames = output.frames[0]

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        export_to_video(frames, str(tmp_path), fps=req.fps)
        video_bytes = tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)

    elapsed = round(time.perf_counter() - start, 2)
    return base64.b64encode(video_bytes).decode("ascii"), elapsed


def _require_ready(expected_capability: str) -> None:
    if CAPABILITY != expected_capability:
        raise HTTPException(
            status_code=400,
            detail=f"当前远端部署的是 '{CAPABILITY}' 模型（{MODEL_KEY}），不支持 '{expected_capability}' 接口",
        )
    if state.status == "loading":
        raise HTTPException(status_code=503, detail=f"模型仍在加载中（阶段：{state.load_stage}），请稍候再试")
    if state.status == "error" or state.engine is None:
        raise HTTPException(status_code=500, detail=f"模型加载失败：{state.error or '未知错误'}")
    if state.lock is None:
        state.lock = asyncio.Lock()
    if state.lock.locked():
        raise HTTPException(status_code=429, detail="当前 GPU 正在执行上一条推理任务，请等待完成后再试")


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": state.status,
        "load_stage": state.load_stage,
        "instance_id": INSTANCE_ID,
        "model_key": MODEL_KEY,
        "model": MODEL_ID,
        "model_path": MODEL_PATH,
        "capability": CAPABILITY,
        "runtime": RUNTIME,
        "supports_vision": SUPPORTS_VISION,
        "lora_path": LORA_PATH,
        "gpu": state.gpu_name,
        "vram_gb": state.vram_gb,
        "dtype": state.dtype_name,
        "busy": state.busy,
        "error": state.error,
    }


@app.post("/chat")
async def chat(req: ChatRequest) -> dict[str, Any]:
    _require_ready("chat")
    if _messages_have_images(req.messages) and (not SUPPORTS_VISION or RUNTIME in ("vllm", "llama_cpp")):
        raise HTTPException(
            status_code=400,
            detail=f"当前模型 '{MODEL_KEY}'（runtime={RUNTIME}, vision={SUPPORTS_VISION}）不支持多模态图片输入",
        )
    assert state.lock is not None
    async with state.lock:
        state.busy = True
        try:
            res = await asyncio.to_thread(run_chat_inference, req)
        except HTTPException:
            raise
        except Exception as exc:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"对话推理失败：{type(exc).__name__}: {exc}") from exc
        finally:
            state.busy = False
    return {
        "reply": res["reply"],
        "usage": res.get("usage", {}),
        "elapsed_sec": res["elapsed_sec"],
        "model": MODEL_ID,
        "model_key": MODEL_KEY,
    }


@app.post("/v1/chat/completions")
async def openai_chat_completions(req: ChatRequest) -> dict[str, Any]:
    res = await chat(req)
    return {
        "id": f"chatcmpl-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_KEY,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": res["reply"]},
                "finish_reason": "stop",
            }
        ],
        "usage": res.get("usage", {}),
    }


@app.post("/generate")
async def generate_image(req: GenerateRequest) -> dict[str, Any]:
    _require_ready("image")
    assert state.lock is not None
    seed = req.seed if req.seed is not None else random.randint(0, MAX_SEED)

    async with state.lock:
        state.busy = True
        try:
            image_b64, elapsed = await asyncio.to_thread(run_image_inference, req, seed)
        except Exception as exc:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"生图推理失败：{type(exc).__name__}: {exc}") from exc
        finally:
            state.busy = False

    return {
        "image_base64": image_b64,
        "seed": seed,
        "elapsed_sec": elapsed,
        "width": req.width,
        "height": req.height,
        "steps": req.steps,
        "guidance_scale": req.guidance_scale,
        "model": MODEL_ID,
        "model_key": MODEL_KEY,
    }


@app.post("/generate_video")
async def generate_video(req: VideoGenerateRequest) -> dict[str, Any]:
    _require_ready("video")
    assert state.lock is not None
    seed = req.seed if req.seed is not None else random.randint(0, MAX_SEED)

    async with state.lock:
        state.busy = True
        try:
            video_b64, elapsed = await asyncio.to_thread(run_video_inference, req, seed)
        except Exception as exc:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"生视频推理失败：{type(exc).__name__}: {exc}") from exc
        finally:
            state.busy = False

    return {
        "video_base64": video_b64,
        "mime_type": "video/mp4",
        "seed": seed,
        "elapsed_sec": elapsed,
        "width": req.width,
        "height": req.height,
        "num_frames": req.num_frames,
        "fps": req.fps,
        "steps": req.steps,
        "guidance_scale": req.guidance_scale,
        "model": MODEL_ID,
        "model_key": MODEL_KEY,
    }
