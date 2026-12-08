from __future__ import annotations

from pathlib import Path

import pytest

from colab_studio.config import REPO_ROOT
from colab_studio.meter import BillingMeter
from colab_studio.registry import (
    DEFAULT_DOWNLOAD_IGNORE_PATTERNS,
    ModelRegistry,
    ModelSpec,
    evaluate_deploy_gpu,
    evaluate_download_gpu,
    filter_repo_paths,
    resolve_download_patterns,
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

    # Reusing the same live endpoint under a different active account OR mismatched GPU label
    # MUST preserve original start time and owner!
    meter.record_start("owner-a-sess", "T4", endpoint="ep-owner-a", account_fingerprint="acct-a", now_ts=t0)
    reused_diff_acct = meter.record_start(
        "owner-a-sess", "L4", endpoint="ep-owner-a", account_fingerprint="acct-b", now_ts=t0 + 7200
    )
    assert reused_diff_acct.started_at == t0
    assert reused_diff_acct.account_fingerprint == "acct-a"
    assert reused_diff_acct.gpu == "T4"
    # Active account B seeing [] must NOT prune A's reused session!
    assert meter.reconcile_live_sessions([], current_account_fingerprint="acct-b", min_age_sec=60.0, now_ts=t0 + 7300) == []

    # Reconcile stale zombie meter entries while preserving other accounts, legacy unscoped entries,
    # live, young, protected, endpoint-less-with-anonymous, dangling-symlink, and lock-held sessions.
    from colab_studio.locking import file_lock

    meter.record_start("stale-gone", "T4", endpoint="ep-stale", account_fingerprint="acct-a", now_ts=t0)
    meter.record_start("other-acct", "T4", endpoint="ep-other", account_fingerprint="acct-b", now_ts=t0)
    meter.record_start("legacy-unscoped", "T4", endpoint="ep-legacy", now_ts=t0)
    meter.record_start("still-live", "L4", endpoint="ep-live", account_fingerprint="acct-a", now_ts=t0)
    meter.record_start("brand-new", "T4", endpoint="ep-new", account_fingerprint="acct-a", now_ts=t0 + 990)
    meter.record_start("ui-protected", "T4", endpoint="ep-prot", account_fingerprint="acct-a", now_ts=t0)
    meter.record_start("lock-held", "T4", endpoint="ep-locked", account_fingerprint="acct-a", now_ts=t0)
    meter.record_start("stop-lock-held", "T4", endpoint="ep-stopping", account_fingerprint="acct-a", now_ts=t0)
    meter.record_start("dangling-lock", "T4", endpoint="ep-dangling", account_fingerprint="acct-a", now_ts=t0)
    meter.record_start("no-ep-anon", "T4", endpoint="", account_fingerprint="acct-a", now_ts=t0)

    # Empty account fingerprint refuses to prune anything
    assert meter.reconcile_live_sessions([], current_account_fingerprint="", min_age_sec=60.0, now_ts=t0 + 1000.0) == []

    locks_dir = tmp_path / "locks"
    locks_dir.mkdir(parents=True, exist_ok=True)
    (locks_dir / "session_dangling-lock.lock").symlink_to(tmp_path / "nonexistent_target")

    with file_lock(locks_dir / "session_lock-held.lock"), file_lock(locks_dir / "stop_stop-lock-held.lock"):
        removed = meter.reconcile_live_sessions(
            [
                {"name": "owner-a-sess", "endpoint": "ep-owner-a"},
                {"name": "still-live", "endpoint": "ep-live"},
                {"name": "?", "endpoint": "ep-anon-t4"},
            ],
            current_account_fingerprint="acct-a",
            protected_sessions={"ui-protected"},
            min_age_sec=60.0,
            now_ts=t0 + 1000.0,
        )
    assert removed == ["stale-gone"]
    remaining_names = {entry["session"] for entry in meter.active_sessions(now_ts=t0 + 1000.0)}
    assert remaining_names == {
        "owner-a-sess",
        "other-acct",
        "legacy-unscoped",
        "still-live",
        "brand-new",
        "ui-protected",
        "lock-held",
        "stop-lock-held",
        "dangling-lock",
        "no-ep-anon",
    }


def test_download_pattern_validation_and_preset_filtering() -> None:
    reg = ModelRegistry(REPO_ROOT / "models.yaml")

    # Reject unsafe glob patterns
    for bad_pat in ("-flag", "/etc/passwd", "../secret/*", "a; rm -rf /", ""):
        with pytest.raises(ValueError, match="不安全的下载过滤规则"):
            ModelSpec(
                key="bad-pat",
                name="Bad Pat",
                capability="image",
                repo_id="org/model",
                runtime="diffusers_sdxl",
                download_allow_patterns=[bad_pat],
            )

    # SDXL keeps ONLY FP16 weights + configs/tokenizers, dropping ONNX/OpenVINO/Flax/FP32/single-file/vae_1_0/.cache
    sdxl_allow, sdxl_ignore = resolve_download_patterns(reg.get("sdxl-base"))
    sdxl_repo_files = [
        "model_index.json",
        "scheduler/scheduler_config.json",
        "tokenizer/vocab.json",
        "tokenizer_2/vocab.json",
        "unet/config.json",
        "unet/diffusion_pytorch_model.fp16.safetensors",
        "unet/diffusion_pytorch_model.safetensors",
        "unet/diffusion_flax_model.msgpack",
        "unet/openvino_model.bin",
        "unet/model.onnx_data",
        "text_encoder/config.json",
        "text_encoder/model.fp16.safetensors",
        "text_encoder/model.safetensors",
        "text_encoder_2/config.json",
        "text_encoder_2/model.fp16.safetensors",
        "text_encoder_2/model.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.fp16.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
        "vae_1_0/diffusion_pytorch_model.fp16.safetensors",
        "sd_xl_base_1.0.safetensors",
        "sd_xl_base_1.0_0.9vae.safetensors",
        ".cache/huggingface/download/unet/model.metadata",
    ]
    kept_sdxl = filter_repo_paths(sdxl_repo_files, allow_patterns=sdxl_allow, ignore_patterns=sdxl_ignore)
    assert set(kept_sdxl) == {
        "model_index.json",
        "scheduler/scheduler_config.json",
        "tokenizer/vocab.json",
        "tokenizer_2/vocab.json",
        "unet/config.json",
        "unet/diffusion_pytorch_model.fp16.safetensors",
        "text_encoder/config.json",
        "text_encoder/model.fp16.safetensors",
        "text_encoder_2/config.json",
        "text_encoder_2/model.fp16.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.fp16.safetensors",
    }

    # Pony V7 keeps Diffusers pipeline + Q8_0 GGUF for T4, drops 12.8GB single-file & unused Q4_0 GGUF & workflows
    pony_allow, pony_ignore = resolve_download_patterns(reg.get("pony-v7"))
    pony_repo_files = [
        "model_index.json",
        "scheduler/scheduler_config.json",
        "tokenizer/tokenizer.json",
        "transformer/config.json",
        "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "text_encoder/model.fp16.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.fp16.safetensors",
        "gguf/base-v7-Q8_0.gguf",
        "gguf/base-v7-Q4_0.gguf",
        "safetensor/pony-v7-base.safetensors",
        "workflows/pony-v7-simple.png",
        ".cache/huggingface/download/foo.metadata",
    ]
    kept_pony = filter_repo_paths(pony_repo_files, allow_patterns=pony_allow, ignore_patterns=pony_ignore)
    assert "gguf/base-v7-Q8_0.gguf" in kept_pony
    assert "transformer/diffusion_pytorch_model-00001-of-00003.safetensors" in kept_pony
    assert "safetensor/pony-v7-base.safetensors" not in kept_pony
    assert "gguf/base-v7-Q4_0.gguf" not in kept_pony
    assert "workflows/pony-v7-simple.png" not in kept_pony
    assert ".cache/huggingface/download/foo.metadata" not in kept_pony

    # LTX-Video drops 210GB of root single-file safetensors & media gifs while keeping Diffusers weights
    ltx_allow, ltx_ignore = resolve_download_patterns(reg.get("ltx-video"))
    kept_ltx = filter_repo_paths(
        [
            "model_index.json",
            "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
            "text_encoder/model-00001-of-00004.safetensors",
            "vae/diffusion_pytorch_model.safetensors",
            "ltxv-13b-0.9.8-dev.safetensors",
            "media/trailer.gif",
        ],
        allow_patterns=ltx_allow,
        ignore_patterns=ltx_ignore,
    )
    assert "ltxv-13b-0.9.8-dev.safetensors" not in kept_ltx
    assert "media/trailer.gif" not in kept_ltx
    assert "transformer/diffusion_pytorch_model-00001-of-00002.safetensors" in kept_ltx

    # Custom llama_cpp model restricts download to its configured gguf_file
    llama_spec = ModelSpec(
        key="my-gguf",
        name="My GGUF",
        capability="chat",
        repo_id="org/my-gguf-repo",
        runtime="llama_cpp",
        gguf_file="model-Q4_K_M.gguf",
    )
    llama_allow, llama_ignore = resolve_download_patterns(llama_spec)
    assert llama_allow == ["model-Q4_K_M.gguf"]
    assert set(DEFAULT_DOWNLOAD_IGNORE_PATTERNS) <= set(llama_ignore)

    # Split GGUF preserves all sibling shards while excluding unrelated quants
    split_gguf = ModelSpec(
        key="split-gguf",
        name="Split GGUF",
        capability="chat",
        repo_id="org/split-gguf",
        runtime="llama_cpp",
        gguf_file="q4/model-00001-of-00002.gguf",
    )
    split_allow, split_ignore = resolve_download_patterns(split_gguf)
    assert split_allow == ["q4/model-*-of-00002.gguf"]
    kept_split = filter_repo_paths(
        [
            "q4/model-00001-of-00002.gguf",
            "q4/model-00002-of-00002.gguf",
            "q8/model-Q8_0.gguf",
        ],
        allow_patterns=split_allow,
        ignore_patterns=split_ignore,
    )
    assert kept_split == ["q4/model-00001-of-00002.gguf", "q4/model-00002-of-00002.gguf"]

    # Trailing-slash and leading `./` directory globs normalize identically for download & prune
    norm_spec = ModelSpec(
        key="norm-test",
        name="Norm Test",
        capability="image",
        repo_id="org/norm-test",
        runtime="diffusers_auto",
        download_allow_patterns=["./model_index.json", "./unet/"],
        download_ignore_patterns=["./extra/"],
    )
    norm_allow, norm_ignore = resolve_download_patterns(norm_spec)
    assert norm_allow == ["model_index.json", "unet/*"]
    assert "extra/*" in norm_ignore
    assert filter_repo_paths(
        ["model_index.json", "unet/config.json", "unet/w.safetensors", "extra/x.bin"],
        allow_patterns=norm_allow,
        ignore_patterns=norm_ignore,
    ) == ["model_index.json", "unet/config.json", "unet/w.safetensors"]

    # SDXL preset retains BOTH Diffusers sharded FP16 index naming forms (`*.fp16.safetensors.index.json` & `*.safetensors.index.fp16.json`)
    kept_sharded_sdxl = filter_repo_paths(
        [
            "model_index.json",
            "unet/config.json",
            "unet/diffusion_pytorch_model.fp16-00001-of-00002.safetensors",
            "unet/diffusion_pytorch_model.fp16-00002-of-00002.safetensors",
            "unet/diffusion_pytorch_model.fp16.safetensors.index.json",
            "unet/diffusion_pytorch_model.safetensors.index.fp16.json",
            "unet/diffusion_pytorch_model-00001-of-00002.safetensors",
            "unet/diffusion_pytorch_model.safetensors.index.json",
        ],
        allow_patterns=sdxl_allow,
        ignore_patterns=sdxl_ignore,
    )
    assert set(kept_sharded_sdxl) == {
        "model_index.json",
        "unet/config.json",
        "unet/diffusion_pytorch_model.fp16-00001-of-00002.safetensors",
        "unet/diffusion_pytorch_model.fp16-00002-of-00002.safetensors",
        "unet/diffusion_pytorch_model.fp16.safetensors.index.json",
        "unet/diffusion_pytorch_model.safetensors.index.fp16.json",
    }
