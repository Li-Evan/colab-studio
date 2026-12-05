from __future__ import annotations

import json
from pathlib import Path

import pytest

from colab_studio.cli import _active_model_defaults, run_cli
from colab_studio.config import REPO_ROOT, load_settings
from colab_studio.prepare import WorkstationManager
from colab_studio.registry import ModelRegistry


def test_cli_model_crud_json_flag_positions_and_structured_parse_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models_copy = tmp_path / "models.yaml"
    models_copy.write_text((REPO_ROOT / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    cfg = load_settings(models_file=models_copy, state_dir=tmp_path / "state", output_dir=tmp_path / "out")

    # --json AFTER subcommand
    rc = run_cli(["model", "list", "--capability", "image", "--json"], settings=cfg)
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert any(m["key"] == "pony-v7" for m in data)
    assert all(m["capability"] == "image" for m in data)

    # --json BEFORE subcommand
    rc2 = run_cli(
        [
            "--json",
            "model",
            "add",
            "cli-test-llm",
            "--repo",
            "Qwen/Qwen2.5-3B-Instruct",
            "--capability",
            "chat",
            "--runtime",
            "transformers",
            "--gpu",
            "T4",
            "--min-vram",
            "8",
            "--disk-gb",
            "7",
        ],
        settings=cfg,
    )
    assert rc2 == 0
    added = json.loads(capsys.readouterr().out)
    assert added["key"] == "cli-test-llm"
    assert added["trust_remote_code"] is False

    # gpu-check
    rc3 = run_cli(["model", "gpu-check", "cli-test-llm", "--gpu", "G4", "--json"], settings=cfg)
    assert rc3 == 0
    guard = json.loads(capsys.readouterr().out)
    assert guard["level"] == "warn"

    # remove
    rc4 = run_cli(["model", "remove", "cli-test-llm", "--json"], settings=cfg)
    assert rc4 == 0
    assert json.loads(capsys.readouterr().out)["deleted"] is True

    # Missing model returns exit code 1 with structured error JSON
    rc5 = run_cli(["model", "show", "nonexistent-key", "--json"], settings=cfg)
    assert rc5 == 1
    err = json.loads(capsys.readouterr().out)
    assert err["ok"] is False
    assert "nonexistent-key" in err["error"]

    # Argparse syntax error WITH --json emits structured JSON (exit 2) instead of raw stderr!
    rc6 = run_cli(["model", "add", "--json"], settings=cfg)
    assert rc6 == 2
    parse_err = json.loads(capsys.readouterr().out)
    assert parse_err["ok"] is False
    assert parse_err["error"]


def test_cli_validates_train_params_before_booting_gpu_and_loads_model_defaults(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = load_settings(models_file=REPO_ROOT / "models.yaml", state_dir=tmp_path / "state", output_dir=tmp_path / "out")

    # Invalid training hyperparams (--batch-size 0, --resolution 777) rejected cleanly BEFORE touching colab CLI!
    rc_bad_bs = run_cli(
        ["train", "start", "--model", "qwen2.5-7b", "--dataset", "ds1", "--batch-size", "0", "--json"],
        settings=cfg,
    )
    assert rc_bad_bs == 1
    err_bs = json.loads(capsys.readouterr().out)
    assert err_bs["ok"] is False

    rc_bad_res = run_cli(
        ["train", "start", "--model", "sdxl-base", "--dataset", "ds1", "--type", "image_lora", "--resolution", "777", "--json"],
        settings=cfg,
    )
    assert rc_bad_res == 1
    err_res = json.loads(capsys.readouterr().out)
    assert "16" in err_res["error"]

    # Active deployed model defaults (e.g. flux-schnell -> steps=4, guidance_scale=0.0) are loaded cleanly
    reg = ModelRegistry(cfg.models_file)
    ws = WorkstationManager(cfg, reg, None, None, None)  # type: ignore[arg-type]
    ws.save_deployment_state({"model_key": "flux-schnell", "local_port": 8000})
    defaults = _active_model_defaults(reg, ws)
    assert defaults["steps"] == 4
    assert defaults["guidance_scale"] == 0.0


def test_cli_doctor_and_train_list(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = load_settings(models_file=REPO_ROOT / "models.yaml", state_dir=tmp_path / "state", output_dir=tmp_path / "out")

    rc = run_cli(["doctor", "--json"], settings=cfg)
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert "colab_cli" in doc
    assert "drive_consent" in doc

    rc2 = run_cli(["train", "list", "--json"], settings=cfg)
    assert rc2 == 0
    assert json.loads(capsys.readouterr().out) == []
