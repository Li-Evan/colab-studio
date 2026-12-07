#!/usr/bin/env python3
"""Remote background LoRA trainer executed via `nohup` on the Colab GPU VM.

Supports:
- `llm_lora`: QLoRA / BF16 LoRA SFT using `transformers` + `peft` (+ optional `bitsandbytes`)
- `image_lora`: Diffusers SDXL UNet LoRA trainer with batch_size, grad_accum, periodic checkpoints, and proper PEFT export

Always writes atomic JSON status updates and syncs checkpoints + final adapter back to Google Drive.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def write_status(status_file: Path, payload: dict[str, Any]) -> None:
    status_file.parent.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = datetime.now(UTC).isoformat()
    tmp = status_file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, status_file)


def sync_dir_to_drive(src: Path, dst: Path) -> dict[str, Any]:
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    total_bytes = 0
    for item in src.rglob("*"):
        if not item.is_file():
            continue
        rel = item.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".tmp_{target.name}")
        shutil.copyfile(item, tmp)
        os.replace(tmp, target)
        size = target.stat().st_size
        if size <= 0:
            raise RuntimeError(f"同步到 Google Drive 校验失败，文件大小为 0: {target}")
        copied += 1
        total_bytes += size
    if copied == 0:
        raise RuntimeError(f"训练输出目录 {src} 中没有可同步的权重文件")
    return {"files": copied, "total_bytes": total_bytes, "drive_dir": str(dst)}


def compute_image_lora_steps(
    sample_count: int,
    epochs: float,
    batch_size: int,
    grad_accum: int = 1,
    max_train_steps: int = -1,
) -> int:
    """Resolve effective optimizer steps accounting for both batch_size and grad_accum."""
    if max_train_steps > 0:
        return max_train_steps
    effective_batch = max(1, batch_size) * max(1, grad_accum)
    steps_per_epoch = max(1, math.ceil(sample_count / effective_batch))
    return max(1, math.ceil(steps_per_epoch * max(0.1, float(epochs))))


def _format_record_as_text(rec: dict[str, Any], tokenizer: Any) -> str:
    if isinstance(rec.get("messages"), list):
        return str(tokenizer.apply_chat_template(rec["messages"], tokenize=False, add_generation_prompt=False))
    if "instruction" in rec and "output" in rec:
        inp = str(rec.get("input", "")).strip()
        user_msg = f"{rec['instruction']}\n\n{inp}" if inp else str(rec["instruction"])
        msgs = [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": str(rec["output"])},
        ]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
        return f"### Instruction:\n{user_msg}\n\n### Response:\n{rec['output']}"
    if "text" in rec:
        return str(rec["text"])
    raise ValueError("JSONL 记录必须包含 `messages`、`instruction`+`output` 或 `text` 字段")


def load_jsonl_texts(dataset_path: Path, tokenizer: Any) -> list[str]:
    files = [dataset_path] if dataset_path.is_file() else sorted(dataset_path.glob("*.jsonl"))
    if not files:
        raise RuntimeError(f"在 {dataset_path} 中未找到 .jsonl 训练数据文件")
    texts: list[str] = []
    for path in files:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not isinstance(rec, dict):
                    raise TypeError(f"{path.name} 第 {line_no} 行不是 JSON 对象")
                texts.append(_format_record_as_text(rec, tokenizer))
    if not texts:
        raise RuntimeError(f"数据集 {dataset_path} 中没有有效样本")
    return texts


def make_tokenized_llm_items(texts: list[str], tokenizer: Any, max_seq_len: int) -> list[dict[str, Any]]:
    """Tokenize variable-length samples WITHOUT pre-filled `labels` so DataCollatorForLanguageModeling pads cleanly."""
    items: list[dict[str, Any]] = []
    for text in texts:
        enc = tokenizer(text, truncation=True, max_length=max_seq_len)
        items.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})
    return items


def run_llm_lora(cfg: dict[str, Any], status: dict[str, Any], status_file: Path) -> Path:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA GPU，无法启动 LLM LoRA 训练")

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    source = cfg["model_path"]
    trust_remote_code = bool(cfg.get("trust_remote_code", False))
    revision = cfg.get("revision") or None
    rev_kwargs: dict[str, Any] = {"revision": revision} if (revision and not Path(source).exists()) else {}

    dataset_path = Path(cfg["dataset_path"])
    output_dir = Path(cfg["output_dir"])
    drive_ckpt_dir = Path(cfg["drive_checkpoint_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    status["stage"] = "loading_tokenizer_and_dataset"
    write_status(status_file, status)

    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=trust_remote_code, **rev_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    texts = load_jsonl_texts(dataset_path, tokenizer)
    max_seq_len = int(cfg.get("max_seq_len", 1024))
    status["sample_count"] = len(texts)
    status["stage"] = "loading_model"
    write_status(status_file, status)

    tokenized_items = make_tokenized_llm_items(texts, tokenizer, max_seq_len)

    class SimpleTextDataset(Dataset):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            # Return ONLY input_ids & attention_mask; DataCollatorForLanguageModeling pads and builds labels!
            return dict(self.items[idx])

    train_ds = SimpleTextDataset(tokenized_items)

    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": trust_remote_code,
        **rev_kwargs,
    }
    use_4bit = bool(cfg.get("use_4bit", True))
    if use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kwargs["torch_dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(source, **load_kwargs)
    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=cfg.get("target_modules") or ["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    start_ts = time.perf_counter()

    class StatusCallback(TrainerCallback):
        def on_log(self, args: Any, state_obj: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any):
            if logs:
                if "loss" in logs:
                    status["loss"] = round(float(logs["loss"]), 4)
                if "learning_rate" in logs:
                    status["learning_rate"] = float(logs["learning_rate"])
            status["step"] = int(state_obj.global_step)
            status["total_steps"] = int(state_obj.max_steps)
            status["epoch"] = round(float(state_obj.epoch or 0.0), 3)
            status["elapsed_sec"] = round(time.perf_counter() - start_ts, 1)
            write_status(status_file, status)

        def on_save(self, args: Any, state_obj: Any, control: Any, **kwargs: Any):
            ckpt_dir = output_dir / f"checkpoint-{state_obj.global_step}"
            if ckpt_dir.is_dir():
                sync_dir_to_drive(ckpt_dir, drive_ckpt_dir / ckpt_dir.name)

    epochs = float(cfg.get("epochs", 2))
    batch_size = int(cfg.get("batch_size", 2))
    grad_accum = int(cfg.get("grad_accum", 4))
    save_steps = int(cfg.get("save_steps", 50))
    max_steps = int(cfg.get("max_train_steps", -1))

    train_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(cfg.get("learning_rate", 2e-4)),
        logging_steps=max(1, int(cfg.get("logging_steps", 5))),
        save_steps=save_steps,
        save_total_limit=2,
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
        gradient_checkpointing=True,
        optim="paged_adamw_8bit" if use_4bit else "adamw_torch",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        callbacks=[StatusCallback()],
    )

    status["stage"] = "training"
    write_status(status_file, status)
    trainer.train()

    final_dir = output_dir / "final_adapter"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    return final_dir


def export_sdxl_unet_lora(pipe: Any, target_dir: Path) -> None:
    """Export trained PEFT UNet LoRA layers in standard Diffusers format."""
    from peft.utils import get_peft_model_state_dict

    target_dir.mkdir(parents=True, exist_ok=True)
    unet_lora_layers = get_peft_model_state_dict(pipe.unet)
    if not unet_lora_layers:
        raise RuntimeError("未从 UNet 提取到任何 LoRA adapter 权重")
    pipe.save_lora_weights(save_directory=str(target_dir), unet_lora_layers=unet_lora_layers)


def _is_fp16_weight_name(name: str) -> bool:
    """Recognize single and sharded Diffusers fp16 weight filenames."""
    import re

    return bool(
        re.search(
            r"(?:\.fp16(?:-\d+-of-\d+)?|-\d+-of-\d+\.fp16)\.(?:safetensors|bin)$",
            name,
        )
    )


def _local_dir_fp16_status(source: str) -> tuple[bool, bool]:
    """Inspect a local diffusers directory and return `(prefer_fp16_variant, all_have_default_weights)`."""
    src = Path(source)
    if not src.is_dir():
        return False, False

    component_dirs: list[Path] = []
    index_file = src / "model_index.json"
    if index_file.is_file():
        try:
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
        weight_files = [
            p.name
            for p in sub.iterdir()
            if p.is_file() and (p.name.endswith(".safetensors") or p.name.endswith(".bin"))
        ]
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


def _load_sdxl_for_training(pipeline_cls: Any, source: str, dtype: Any, rev_kwargs: dict[str, Any]) -> Any:
    if Path(source).is_dir():
        supports_fp16, has_default = _local_dir_fp16_status(source)
        if supports_fp16:
            try:
                return pipeline_cls.from_pretrained(source, torch_dtype=dtype, variant="fp16", **rev_kwargs)
            except (OSError, ValueError):
                if not has_default:
                    raise
        return pipeline_cls.from_pretrained(source, torch_dtype=dtype, **rev_kwargs)
    try:
        return pipeline_cls.from_pretrained(source, torch_dtype=dtype, variant="fp16", **rev_kwargs)
    except (OSError, ValueError):
        return pipeline_cls.from_pretrained(source, torch_dtype=dtype, **rev_kwargs)


def run_image_lora(cfg: dict[str, Any], status: dict[str, Any], status_file: Path) -> Path:
    """Diffusers SDXL UNet LoRA trainer with batching, grad accumulation, periodic checkpoints & proper PEFT export."""
    import torch
    import torch.nn.functional as F
    from diffusers import DDPMScheduler, StableDiffusionXLPipeline
    from peft import LoraConfig
    from PIL import Image
    from torchvision import transforms

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA GPU，无法启动 Image LoRA 训练")

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    source = cfg["model_path"]
    revision = cfg.get("revision") or None
    rev_kwargs: dict[str, Any] = {"revision": revision} if (revision and not Path(source).exists()) else {}

    dataset_dir = Path(cfg["dataset_path"])
    output_dir = Path(cfg["output_dir"])
    drive_ckpt_dir = Path(cfg["drive_checkpoint_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    status["stage"] = "loading_dataset"
    write_status(status_file, status)

    image_exts = {".png", ".jpg", ".jpeg", ".webp"}
    samples: list[tuple[Path, str]] = []
    if dataset_dir.is_dir():
        for img_path in sorted(dataset_dir.iterdir()):
            if img_path.suffix.lower() not in image_exts:
                continue
            caption_file = img_path.with_suffix(".txt")
            caption = caption_file.read_text(encoding="utf-8").strip() if caption_file.is_file() else ""
            trigger = str(cfg.get("trigger_word", "")).strip()
            full_prompt = f"{trigger}, {caption}".strip(", ") if trigger else (caption or img_path.stem)
            samples.append((img_path, full_prompt))
    if not samples:
        raise RuntimeError(f"图片目录 {dataset_dir} 中未找到 PNG/JPG/WEBP 训练图片")

    status["sample_count"] = len(samples)
    status["stage"] = "loading_model"
    write_status(status_file, status)

    pipe = _load_sdxl_for_training(StableDiffusionXLPipeline, source, dtype, rev_kwargs)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.text_encoder_2.requires_grad_(False)
    pipe.unet.requires_grad_(False)
    pipe = pipe.to("cuda")

    lora_cfg = LoraConfig(
        r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 16)),
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    pipe.unet.add_adapter(lora_cfg)
    trainable = [p for p in pipe.unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(cfg.get("learning_rate", 1e-4)))
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

    res = int(cfg.get("resolution", 1024))
    batch_size = max(1, int(cfg.get("batch_size", 1)))
    grad_accum = max(1, int(cfg.get("grad_accum", 4)))
    save_steps = max(1, int(cfg.get("save_steps", 50)))
    logging_steps = max(1, int(cfg.get("logging_steps", 5)))
    total_steps = compute_image_lora_steps(
        len(samples),
        float(cfg.get("epochs", 5)),
        batch_size,
        grad_accum,
        int(cfg.get("max_train_steps", -1)),
    )

    img_tf = transforms.Compose(
        [
            transforms.Resize(res, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(res),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    status["stage"] = "training"
    status["total_steps"] = total_steps
    write_status(status_file, status)

    start_ts = time.perf_counter()
    pipe.unet.train()
    cursor = 0
    optimizer.zero_grad()

    for step in range(1, total_steps + 1):
        accum_loss = 0.0
        for _ in range(grad_accum):
            batch_imgs = []
            batch_prompts = []
            for _b in range(batch_size):
                img_path, caption = samples[cursor % len(samples)]
                cursor += 1
                pil_img = Image.open(img_path).convert("RGB")
                batch_imgs.append(img_tf(pil_img))
                batch_prompts.append(caption)

            pixel_values = torch.stack(batch_imgs).to("cuda", dtype=dtype)
            bsz = pixel_values.shape[0]

            with torch.no_grad():
                latents = pipe.vae.encode(pixel_values).latent_dist.sample() * pipe.vae.config.scaling_factor
                prompt_embeds, _, pooled_embeds, _ = pipe.encode_prompt(
                    prompt=batch_prompts, device="cuda", do_classifier_free_guidance=False
                )

            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device="cuda").long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            add_time_ids = torch.tensor([[res, res, 0, 0, res, res]], device="cuda", dtype=dtype).repeat(bsz, 1)

            model_pred = pipe.unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=prompt_embeds,
                added_cond_kwargs={"text_embeds": pooled_embeds, "time_ids": add_time_ids},
            ).sample

            loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean") / grad_accum
            loss.backward()
            accum_loss += float(loss.detach().item())

        optimizer.step()
        optimizer.zero_grad()

        if step % logging_steps == 0 or step == total_steps:
            status["step"] = step
            status["epoch"] = round(cursor / max(1, len(samples)), 3)
            status["loss"] = round(accum_loss, 4)
            status["elapsed_sec"] = round(time.perf_counter() - start_ts, 1)
            write_status(status_file, status)

        if step < total_steps and step % save_steps == 0:
            ckpt_dir = output_dir / f"checkpoint-{step}"
            export_sdxl_unet_lora(pipe, ckpt_dir)
            sync_dir_to_drive(ckpt_dir, drive_ckpt_dir / ckpt_dir.name)

    final_dir = output_dir / "final_adapter"
    export_sdxl_unet_lora(pipe, final_dir)
    return final_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab Studio remote LoRA trainer")
    parser.add_argument("--config", required=True, help="Path to JSON training config")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    status_file = Path(cfg["status_file"])
    drive_ckpt_dir = Path(cfg["drive_checkpoint_dir"])

    status: dict[str, Any] = {
        "job_id": cfg["job_id"],
        "task_type": cfg["task_type"],
        "base_model_key": cfg["base_model_key"],
        "base_model_repo": cfg["base_model_repo"],
        "status": "running",
        "stage": "initializing",
        "step": 0,
        "total_steps": max(0, int(cfg.get("max_train_steps", 0))),
        "epoch": 0.0,
        "loss": None,
        "elapsed_sec": 0.0,
        "started_at": datetime.now(UTC).isoformat(),
        "adapter_drive_path": None,
        "error": None,
    }
    write_status(status_file, status)

    try:
        if cfg["task_type"] == "llm_lora":
            final_dir = run_llm_lora(cfg, status, status_file)
        elif cfg["task_type"] == "image_lora":
            final_dir = run_image_lora(cfg, status, status_file)
        else:
            raise ValueError(f"不支持的训练任务类型: {cfg['task_type']}")

        status["stage"] = "syncing_checkpoint"
        write_status(status_file, status)

        meta = {
            "job_id": cfg["job_id"],
            "task_type": cfg["task_type"],
            "base_model_key": cfg["base_model_key"],
            "base_model_repo": cfg["base_model_repo"],
            "lora_r": cfg.get("lora_r", 16),
            "lora_alpha": cfg.get("lora_alpha", 32),
            "completed_at": datetime.now(UTC).isoformat(),
            "final_loss": status.get("loss"),
            "steps": status.get("step"),
        }
        (final_dir / "adapter_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        sync_info = sync_dir_to_drive(final_dir, drive_ckpt_dir)
        status["status"] = "completed"
        status["stage"] = "completed"
        status["adapter_drive_path"] = sync_info["drive_dir"]
        status["synced_files"] = sync_info["files"]
        status["synced_bytes"] = sync_info["total_bytes"]
        write_status(status_file, status)
        print(f"[trainer] completed and synced to {sync_info['drive_dir']}", flush=True)
    except Exception as exc:  # noqa: BLE001
        status["status"] = "failed"
        status["stage"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        write_status(status_file, status)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
