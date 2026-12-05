from __future__ import annotations

from pathlib import Path

import pytest

from colab_studio.config import REPO_ROOT
from colab_studio.meter import BillingMeter
from colab_studio.registry import (
    ModelRegistry,
    ModelSpec,
    evaluate_deploy_gpu,
    evaluate_download_gpu,
)


def test_default_models_yaml_loads_presets() -> None:
    registry = ModelRegistry(REPO_ROOT / "models.yaml")
    models = registry.list()
    keys = {m.key for m in models}
    assert {"pony-v7", "flux-schnell", "sdxl-base", "qwen2.5-7b", "qwen2.5-vl-7b", "wan2.1-t2v-1.3b"} <= keys

    # Only actually implemented LoRA architectures are marked trainable
    assert registry.get("qwen2.5-7b").supports_lora_training is True
    assert registry.get("sdxl-base").supports_lora_training is True
    assert registry.get("flux-schnell").supports_lora_training is False
    assert registry.get("qwen2.5-vl-7b").supports_lora_training is False
    assert registry.get("pony-v7").supports_lora_training is False

    # trust_remote_code defaults to opt-in False
    assert all(m.trust_remote_code is False for m in models)

    # flux-schnell auto-enables cpu_offload on L4
    flux_guard = evaluate_deploy_gpu(registry.get("flux-schnell"), "L4")
    assert flux_guard.level == "ok"
    assert flux_guard.suggest_cpu_offload is True


def test_registry_crud_and_strict_security_validation(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "models.yaml")
    assert reg.list() == []

    spec = ModelSpec(
        key="my-chat",
        name="My Chat Model",
        capability="chat",
        repo_id="org/my-chat-7b",
        runtime="transformers",
        recommended_gpu="L4",
        min_vram_gb=16.0,
        disk_gb=14.0,
        pip_packages=["einops>=0.8.0", "transformers[torch]>=4.46.0"],
    )
    reg.upsert(spec)
    assert reg.get("my-chat").repo_id == "org/my-chat-7b"

    # overwrite=False protects existing entries
    with pytest.raises(ValueError, match="已存在"):
        reg.upsert(spec, overwrite=False)

    # Update existing with overwrite=True
    updated = spec.model_copy(update={"recommended_gpu": "G4"})
    reg.upsert(updated, overwrite=True)
    assert len(reg.list()) == 1
    assert reg.get("my-chat").recommended_gpu == "G4"

    assert reg.remove("my-chat") is True
    assert reg.remove("my-chat") is False
    with pytest.raises(KeyError):
        reg.get("my-chat")

    # Reject runtime/capability mismatch
    with pytest.raises(ValueError, match="不一致"):
        ModelSpec(
            key="bad-rt",
            name="Bad",
            capability="chat",
            repo_id="org/model",
            runtime="diffusers_flux",
        )

    # Reject malicious pip_packages (flags, URLs, code injection)
    for bad_pkg in (
        "--index-url=https://evil.example/simple",
        "-e git+https://github.com/evil/repo.git",
        "peft; import os; os.system('id')",
        "http://evil.example/pkg.whl",
        "pkg' + __import__('os').system('id') + '",
    ):
        with pytest.raises(ValueError, match="不安全的 pip 依赖"):
            ModelSpec(
                key="bad-pip",
                name="Bad",
                capability="chat",
                repo_id="org/model",
                runtime="transformers",
                pip_packages=[bad_pkg],
            )

    # Reject path traversal and arbitrary absolute paths in lora_path and base_model_key
    for bad_lora in ("../../etc/passwd", "/etc/passwd", "/content/drive/other/x", "hf:badformat"):
        with pytest.raises(ValueError):
            ModelSpec(
                key="bad-lora",
                name="Bad",
                capability="chat",
                repo_id="org/model",
                runtime="transformers",
                lora_path=bad_lora,
            )

    # Valid lora_path forms: safe checkpoint ID or explicit hf:owner/repo
    assert (
        ModelSpec(
            key="ok-lora-1", name="OK1", capability="chat", repo_id="org/model", runtime="transformers", lora_path="job-01"
        ).lora_path
        == "job-01"
    )
    assert (
        ModelSpec(
            key="ok-lora-2",
            name="OK2",
            capability="chat",
            repo_id="org/model",
            runtime="transformers",
            lora_path="hf:org/my-lora",
        ).lora_path
        == "hf:org/my-lora"
    )

    with pytest.raises(ValueError, match="base_model_key"):
        ModelSpec(
            key="bad-base",
            name="Bad",
            capability="chat",
            repo_id="org/model",
            runtime="transformers",
            base_model_key="../escape",
        )


def test_gpu_deploy_and_download_guardrails() -> None:
    small_chat = ModelSpec(
        key="qwen-7b",
        name="Qwen 7B",
        capability="chat",
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        runtime="transformers",
        recommended_gpu="L4",
        min_vram_gb=16.0,
        disk_gb=15.0,
    )
    big_video = ModelSpec(
        key="wan-14b",
        name="Wan 14B",
        capability="video",
        repo_id="Wan-AI/Wan2.1-T2V-14B-Diffusers",
        runtime="diffusers_wan",
        recommended_gpu="G4",
        min_vram_gb=48.0,
        disk_gb=35.0,
    )

    assert evaluate_deploy_gpu(small_chat, "L4").level == "ok"
    assert evaluate_deploy_gpu(small_chat, "CPU").level == "block"

    tight = evaluate_deploy_gpu(small_chat, "T4")
    assert tight.level == "warn"
    assert tight.suggest_cpu_offload is True

    overkill = evaluate_deploy_gpu(small_chat, "G4")
    assert overkill.level == "warn"
    assert "防烧钱" in overkill.message

    assert evaluate_deploy_gpu(big_video, "L4").level == "block"
    assert evaluate_deploy_gpu(big_video, "H100").level == "warn"

    assert evaluate_download_gpu("CPU", 65.0).level == "ok"
    assert evaluate_download_gpu("G4", 65.0, allow_gpu_download=False).level == "block"
    assert evaluate_download_gpu("G4", 65.0, allow_gpu_download=True).level == "warn"


def test_billing_meter_multi_session_and_unknown_rate_reporting(tmp_path: Path) -> None:
    meter = BillingMeter(tmp_path)
    t0 = 1_700_000_000.0

    meter.record_start("sess-a", "L4", endpoint="m-s-aaa", start_balance_ccu=1000.0, now_ts=t0)
    meter.record_start("sess-b", "G4", endpoint="m-s-bbb", start_balance_ccu=1000.0, now_ts=t0 + 60)

    # Re-recording same session preserves original start time & endpoint
    reused = meter.record_start("sess-a", "L4", endpoint="m-s-aaa", start_balance_ccu=999.0, now_ts=t0 + 120)
    assert reused.started_at == t0
    assert reused.endpoint == "m-s-aaa"

    # When usage rate is None (parse_failed or query_failed), NEVER report "0.00 CCU/h (已核验停止计费)"!
    unknown_settlement = meter.settle_stop(
        "sess-a",
        target_endpoint="m-s-aaa",
        end_balance_ccu=None,
        current_rate_ccu_per_hour=None,
        usage_query_status="parse_failed",
        remaining_sessions=[],
        now_ts=t0 + 3600,
    )
    assert "0.00 CCU/h" not in unknown_settlement["report_text"]
    assert "未知" in unknown_settlement["report_text"]
    assert "m-s-aaa" in unknown_settlement["report_text"]
    assert unknown_settlement["estimated_ccu"] == pytest.approx(1.71, abs=0.002)

    # Only observed 0.0 rate with 0 remaining sessions reports verified stop billing
    verified_zero = meter.settle_stop(
        "sess-b",
        target_endpoint="m-s-bbb",
        end_balance_ccu=990.0,
        current_rate_ccu_per_hour=0.0,
        usage_query_status="ok",
        remaining_sessions=[],
        now_ts=t0 + 3660,
    )
    assert "0.00 CCU/h (已核验停止计费)" in verified_zero["report_text"]
    assert verified_zero["balance_delta_ccu"] == pytest.approx(10.0, abs=0.002)
