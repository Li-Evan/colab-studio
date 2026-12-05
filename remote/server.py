import asyncio
import base64
import io
import os
import random
import threading
import time
import traceback
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

MODEL_ID = os.getenv("MODEL_ID", "purplesmartai/pony-v7-base")
GGUF_FILE = os.getenv("GGUF_FILE", "").strip()
COMPUTE_DTYPE = os.getenv("COMPUTE_DTYPE", "auto").strip().lower()
INSTANCE_ID = os.getenv("SERVER_INSTANCE_ID", "")
MAX_SEED = 2**32 - 1


class RuntimeState:
    def __init__(self) -> None:
        self.status: str = "loading"
        self.error: str | None = None
        self.pipe: Any = None
        self.gpu_name: str = "unknown"
        self.vram_gb: float | None = None
        self.dtype_name: str = "unknown"
        self.busy: bool = False
        self.lock: asyncio.Lock | None = None


state = RuntimeState()


def _select_dtype(torch_mod: Any) -> Any:
    if COMPUTE_DTYPE == "bf16":
        return torch_mod.bfloat16
    if COMPUTE_DTYPE == "fp16":
        return torch_mod.float16
    # Turing (T4, sm_75) 无原生 BF16 Tensor Core，PyTorch 软模拟会慢 5-10 倍；仅 Ampere+ (sm_80+) 自动用 bf16
    major, _ = torch_mod.cuda.get_device_capability(0)
    return torch_mod.bfloat16 if major >= 8 else torch_mod.float16


def load_pipeline() -> None:
    try:
        import torch
        from diffusers import AuraFlowPipeline, AuraFlowTransformer2DModel, GGUFQuantizationConfig
        from huggingface_hub import hf_hub_download

        if not torch.cuda.is_available():
            raise RuntimeError("当前 Colab 实例没有可用 CUDA GPU，请确认开卡时带了 --gpu T4/L4/A100/G4")

        props = torch.cuda.get_device_properties(0)
        state.gpu_name = props.name
        state.vram_gb = round(props.total_memory / (1024**3), 1)

        dtype = _select_dtype(torch)
        state.dtype_name = str(dtype).replace("torch.", "")

        use_offload = os.getenv("CPU_OFFLOAD") == "1"

        if GGUF_FILE:
            gguf_path = hf_hub_download(repo_id=MODEL_ID, filename=GGUF_FILE)
            transformer = AuraFlowTransformer2DModel.from_single_file(
                gguf_path,
                config=MODEL_ID,
                subfolder="transformer",
                quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
                torch_dtype=dtype,
            )
            # 先把量化主干挪到显存释放主机内存，避免 12GB RAM 的 T4 在加载文本编码器时 OOM
            if not use_offload:
                transformer = transformer.to("cuda")
            pipe = AuraFlowPipeline.from_pretrained(
                MODEL_ID,
                transformer=transformer,
                torch_dtype=dtype,
                variant="fp16",
            )
        else:
            pipe = AuraFlowPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype)

        if use_offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to("cuda")

        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()

        state.pipe = pipe
        state.status = "ready"
    except Exception as exc:  # noqa: BLE001
        state.status = "error"
        state.error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.lock = asyncio.Lock()
    if os.getenv("SKIP_MODEL_LOAD") != "1":
        thread = threading.Thread(target=load_pipeline, daemon=True)
        thread.start()
    yield


app = FastAPI(title="Colab Pony V7 Inference Server", lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    negative_prompt: str = Field(default="", max_length=2000)
    width: int = Field(default=1024, ge=512, le=1536)
    height: int = Field(default=1024, ge=512, le=1536)
    steps: int = Field(default=30, ge=1, le=60)
    guidance_scale: float = Field(default=4.0, ge=1.0, le=15.0)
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
            raise ValueError("宽高必须是 16 的倍数（例如 768、832、1024、1216、1536）")
        return value


def run_inference(req: GenerateRequest, seed: int) -> tuple[str, float]:
    import torch

    start = time.perf_counter()
    generator = torch.Generator(device="cuda").manual_seed(seed)

    kwargs: dict[str, Any] = {
        "prompt": req.prompt,
        "width": req.width,
        "height": req.height,
        "num_inference_steps": req.steps,
        "guidance_scale": req.guidance_scale,
        "generator": generator,
    }
    if req.negative_prompt.strip():
        kwargs["negative_prompt"] = req.negative_prompt.strip()

    with torch.inference_mode():
        image = state.pipe(**kwargs).images[0]

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    elapsed = round(time.perf_counter() - start, 2)
    return base64.b64encode(buf.getvalue()).decode("ascii"), elapsed


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": state.status,
        "instance_id": INSTANCE_ID,
        "model": f"{MODEL_ID} ({GGUF_FILE})" if GGUF_FILE else MODEL_ID,
        "gpu": state.gpu_name,
        "vram_gb": state.vram_gb,
        "dtype": state.dtype_name,
        "busy": state.busy,
        "error": state.error,
    }


@app.post("/generate")
async def generate(req: GenerateRequest) -> dict[str, Any]:
    if state.status == "loading":
        raise HTTPException(status_code=503, detail="模型仍在下载或加载中，请稍候 1-2 分钟再试")
    if state.status == "error" or state.pipe is None:
        raise HTTPException(status_code=500, detail=f"模型加载失败：{state.error or '未知错误'}")

    if state.lock is None:
        state.lock = asyncio.Lock()
    if state.lock.locked():
        raise HTTPException(status_code=429, detail="当前 GPU 正在生成上一张图，请等当前任务完成后再试")

    seed = req.seed if req.seed is not None else random.randint(0, MAX_SEED)

    async with state.lock:
        state.busy = True
        try:
            image_b64, elapsed = await asyncio.to_thread(run_inference, req, seed)
        except Exception as exc:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"推理执行失败：{type(exc).__name__}: {exc}") from exc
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
        "model": f"{MODEL_ID} ({GGUF_FILE})" if GGUF_FILE else MODEL_ID,
    }
