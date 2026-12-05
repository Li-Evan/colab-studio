from __future__ import annotations

import os
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from colab_studio.colab_cli import (
    ColabClient,
    ColabCLIError,
    parse_session_line,
    parse_sessions_output,
    parse_usage_output,
)
from colab_studio.config import load_settings
from colab_studio.tunnel import TunnelManager


def _make_exec(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_parsers_handle_upstream_080_usage_and_unrecognized_sessions() -> None:
    line = "[pony-v7] m-s-abc123 | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE"
    info = parse_session_line(line)
    assert info is not None
    assert info.name == "pony-v7"
    assert info.endpoint == "m-s-abc123"
    assert info.hardware == "L4"

    # Upstream google-colab-cli v0.8.0 format: "Usage rate: 10.05/hr"
    u_080 = parse_usage_output("Balance: 1984.50\nUsage rate: 10.05/hr\nActive assignments: 1\n")
    assert u_080.balance_ccu == 1984.5
    assert u_080.rate_ccu_per_hour == 10.05
    assert u_080.parse_status == "ok"

    u_zero = parse_usage_output("Balance: 2000.00\nUsage rate: 0.00/hr\nActive assignments: 0\n")
    assert u_zero.rate_ccu_per_hour == 0.0
    assert u_zero.parse_status == "ok"

    u_bad = parse_usage_output("Unexpected response format")
    assert u_bad.rate_ccu_per_hour is None
    assert u_bad.parse_status == "parse_failed"

    # Sessions parser must accept explicit empty (including official 0.8.0 phrase & Pruned stale notice)
    # and reject blank, header-only, notice-only, error, or mixed outputs!
    assert parse_sessions_output("[colab] No active sessions found on server.") == []
    assert parse_sessions_output("Pruned 1 stale local session(s).\n[colab] No active sessions found on server.") == []
    assert parse_sessions_output("No active sessions.") == []
    assert parse_sessions_output("Active assignments: 0") == []
    for bad_sessions in (
        "",
        "   \n",
        "Active sessions:\n",
        "Pruned 1 stale local session(s).\n",
        "[colab] Error: token expired\n",
        "[colab] Error: | unavailable\n",
        "[colab] Error: | Hardware: L4\n",
        "ERROR: backend returned HTML 502 page",
        "[s1] m-s-1 | Hardware: L4 | Status: IDLE\nWARNING: failed to fetch remaining assignments\n",
        "[s1] m-s-1 | Hardware: L4 | Status: IDLE\n[colab] No active sessions found on server.\n",
    ):
        with pytest.raises(ColabCLIError):
            parse_sessions_output(bad_sessions)


def test_inspect_session_supports_both_v080_exit0_and_main_exit1(tmp_path: Path) -> None:
    cfg = load_settings(state_dir=tmp_path / "state", output_dir=tmp_path / "out")

    # 1) v0.8.0: exit 0 on not found
    bin_v080 = tmp_path / "colab_080"
    _make_exec(bin_v080, '#!/usr/bin/env bash\necho "[colab] Session \'$3\' not found."\nexit 0\n')
    assert ColabClient(cfg, colab_bin=str(bin_v080)).inspect_session("s1").exists is False

    # 2) upstream main: exit 1 on not found
    bin_main = tmp_path / "colab_main"
    _make_exec(bin_main, '#!/usr/bin/env bash\necho "[colab] Session \'$3\' not found." >&2\nexit 1\n')
    assert ColabClient(cfg, colab_bin=str(bin_main)).inspect_session("s1").exists is False

    # 3) real auth/network failure with exit 1 must still raise!
    bin_err = tmp_path / "colab_err"
    _make_exec(bin_err, '#!/usr/bin/env bash\necho "401 Unauthorized" >&2\nexit 1\n')
    with pytest.raises(ColabCLIError, match="401 Unauthorized"):
        ColabClient(cfg, colab_bin=str(bin_err)).inspect_session("s1")


def test_colab_client_ensure_stop_readonly_mount_and_safe_install(tmp_path: Path) -> None:
    fake_bin = tmp_path / "colab"
    fake_key = tmp_path / "id_ed25519"
    fake_key.write_text("dummy", encoding="utf-8")
    state_file = tmp_path / "sessions.txt"
    ssh_log = tmp_path / "ssh_calls.log"
    exec_log = tmp_path / "exec_calls.log"

    _make_exec(
        fake_bin,
        f"""#!/usr/bin/env bash
STATE="{state_file}"
case "$1" in
  status)
    SESS="$3"
    if [[ -f "$STATE" ]] && grep -Fq "[$SESS] " "$STATE"; then
      grep -F "[$SESS] " "$STATE"
    else
      echo "[colab] Session '$SESS' not found."
    fi
    ;;
  new)
    SESS="$3"
    GPU="CPU"
    if [[ "${{4:-}}" == "--gpu" ]]; then GPU="$5"; fi
    echo "[$SESS] m-s-${{SESS}} | Hardware: $GPU | Shape: Standard | Variant: DEFAULT | Status: IDLE" >> "$STATE"
    ;;
  sessions)
    [[ -s "$STATE" ]] && cat "$STATE" || echo "No active sessions."
    ;;
  stop)
    SESS="$3"
    if [[ -f "$STATE" ]]; then
      grep -Fv "[$SESS] " "$STATE" > "$STATE.tmp" || true
      mv "$STATE.tmp" "$STATE"
    fi
    ;;
  usage)
    echo "Balance: 1990.00 | Usage rate: 0.00/hr | Active assignments: 0"
    ;;
  drive)
    if [[ "$2" == "mount" ]]; then
      echo "Mounted /content/drive"
    elif [[ "$2" == "show" ]]; then
      echo "scopes: https://www.googleapis.com/auth/drive"
    fi
    ;;
  ext)
    echo "colab-ext ok"
    ;;
  exec)
    cat >> "{exec_log}"
    echo "DRIVE_READY=True"
    ;;
  ssh)
    echo "$@" >> "{ssh_log}"
    cat >/dev/null
    echo "pip ok"
    ;;
esac
""",
    )

    cfg = load_settings(state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    cfg.ssh_identity = str(fake_key)
    client = ColabClient(cfg, colab_bin=str(fake_bin))

    assert client.doctor()["ready"] is True

    # Invalid session name rejected immediately
    with pytest.raises(ValueError, match="会话名称"):
        client.inspect_session("../../escape")

    info, created = client.ensure_session("gpu-1", "L4")
    assert created is True
    assert info.hardware == "L4"

    # Readonly mount passes readonly flag and creates local alias without writing inside /content/drive
    mnt = client.mount_drive("gpu-1", readonly=True)
    assert mnt["mounted"] is True
    assert mnt["mount_path"] == cfg.drive_mount_root
    assert "if not True" in exec_log.read_text(encoding="utf-8")

    # install_packages runs via SSH pip (never `colab install`) and validates package specs
    client.install_packages("gpu-1", ["peft>=0.13.0", "pillow"])
    assert "ssh -i" in ssh_log.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="不安全的 pip 依赖"):
        client.install_packages("gpu-1", ["--index-url=https://evil.example"])

    stop_res = client.stop_session("gpu-1", verify_retries=2, verify_delay=0)
    assert stop_res["already_stopped"] is False
    assert stop_res["endpoint_verified_gone"] is True
    assert stop_res["usage_query_status"] == "ok"


def test_stop_session_checks_persisted_endpoint_even_when_session_name_missing(tmp_path: Path) -> None:
    fake_bin = tmp_path / "colab"
    _make_exec(
        fake_bin,
        """#!/usr/bin/env bash
case "$1" in
  status) echo "[colab] Session 'lost-name' not found." ;;
  sessions) echo "[untracked] m-s-orphan99 | Hardware: G4 | Shape: Standard | Variant: GPU" ;;
  usage) echo "Usage rate: 10.05/hr" ;;
esac
""",
    )
    cfg = load_settings(state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    client = ColabClient(cfg, colab_bin=str(fake_bin))
    with pytest.raises(ColabCLIError, match="m-s-orphan99"):
        client.stop_session("lost-name", expected_endpoint="m-s-orphan99")


def test_stop_session_skips_when_only_if_endpoint_mismatches_and_keepalive_refcounts(tmp_path: Path) -> None:
    from colab_studio.tunnel import KeepaliveManager

    fake_bin = tmp_path / "colab"
    stop_log = tmp_path / "stop.log"
    _make_exec(
        fake_bin,
        f"""#!/usr/bin/env bash
case "$1" in
  status) echo "[shared] m-s-newer | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE" ;;
  sessions) echo "[shared] m-s-newer | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE" ;;
  stop) echo "$@" >> "{stop_log}" ;;
  exec) cat >/dev/null; exit 0 ;;
esac
""",
    )
    cfg = load_settings(state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    client = ColabClient(cfg, colab_bin=str(fake_bin))

    res = client.stop_session("shared", only_if_endpoint="m-s-older")
    assert res["skipped_endpoint_mismatch"] is True
    assert not stop_log.exists()

    # Ref-counted KeepaliveManager: two jobs on same session -> stopping job-1 keeps daemon alive!
    ka = KeepaliveManager(cfg, client)
    st1 = ka.start("shared", owner_id="job-1", interval=60)
    assert st1["running"] is True
    st2 = ka.start("shared", owner_id="job-2", interval=60)
    assert st2["reused"] is True
    assert st2["pid"] == st1["pid"]

    rel1 = ka.stop("shared", owner_id="job-1")
    assert rel1["stopped"] is False
    assert rel1["remaining_owners"] == ["job-2"]

    # Calling stop a SECOND time for the already-released owner MUST NOT kill job-2's keepalive!
    rel1_dup = ka.stop("shared", owner_id="job-1")
    assert rel1_dup["stopped"] is False
    assert rel1_dup["remaining_owners"] == ["job-2"]

    rel2 = ka.stop("shared", owner_id="job-2")
    assert rel2["stopped"] is True

    # pre_stop_check returning False skips `colab stop` atomically under session lock
    res_lease = client.stop_session("shared", pre_stop_check=lambda _info: False)
    assert res_lease["skipped_active_leases"] is True
    assert not stop_log.exists()


def test_ensure_session_verifies_compensating_stop_when_post_new_status_fails(tmp_path: Path) -> None:
    # Case 1: stop command exits non-zero
    fake_bin = tmp_path / "colab"
    _make_exec(
        fake_bin,
        """#!/usr/bin/env bash
case "$1" in
  status)
    echo "[colab] Session '$3' not found."
    exit 0
    ;;
  sessions)
    echo "[colab] No active sessions found on server."
    exit 0
    ;;
  new)
    echo "created"
    exit 0
    ;;
  stop)
    echo "stop failed" >&2
    exit 1
    ;;
esac
""",
    )
    cfg = load_settings(state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    client = ColabClient(cfg, colab_bin=str(fake_bin))
    with pytest.raises(ColabCLIError, match="自动回收未确认成功"):
        client.ensure_session("leak-check", "L4")

    # Case 2: on_locked raises after endpoint is known, `colab stop` exits 0, YET endpoint lingers as `[?]`!
    fake_bin_anon = tmp_path / "colab_anon"
    created_flag = tmp_path / "anon_created"
    _make_exec(
        fake_bin_anon,
        f"""#!/usr/bin/env bash
case "$1" in
  status)
    if [[ -f "{created_flag}" ]]; then
      echo "[$3] m-s-anon99 | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE"
    else
      echo "[colab] Session '$3' not found."
    fi
    ;;
  new)
    touch "{created_flag}"
    echo "created"
    ;;
  stop)
    echo "stopped"
    exit 0
    ;;
  sessions)
    if [[ -f "{created_flag}" ]]; then
      echo "[?] m-s-anon99 | Hardware: L4 | Shape: Standard | Variant: GPU"
    else
      echo "[colab] No active sessions found on server."
    fi
    ;;
esac
""",
    )
    client_anon = ColabClient(cfg, colab_bin=str(fake_bin_anon))
    with pytest.raises(ColabCLIError, match="m-s-anon99"):
        client_anon.ensure_session(
            "anon-leak",
            "L4",
            on_locked=lambda _info, _c: (_ for _ in ()).throw(OSError("lease disk full")),
        )

    # Case 3: `colab new` itself fails partway AFTER allocating an anonymous `[?]` backend instance!
    fake_bin_partial = tmp_path / "colab_partial"
    partial_flag = tmp_path / "partial_created"
    _make_exec(
        fake_bin_partial,
        f"""#!/usr/bin/env bash
case "$1" in
  status)
    echo "[colab] Session '$3' not found."
    ;;
  new)
    touch "{partial_flag}"
    echo "failed writing local state" >&2
    exit 1
    ;;
  stop)
    exit 0
    ;;
  sessions)
    if [[ -f "{partial_flag}" ]]; then
      echo "[?] m-s-partial77 | Hardware: L4 | Shape: Standard | Variant: GPU"
    else
      echo "[colab] No active sessions found on server."
    fi
    ;;
esac
""",
    )
    client_partial = ColabClient(cfg, colab_bin=str(fake_bin_partial))
    with pytest.raises(ColabCLIError, match="m-s-partial77"):
        client_partial.ensure_session("partial-new", "L4")


def test_legacy_shell_scripts_anti_burn_rollback_and_strict_stop_verify(tmp_path: Path) -> None:
    from colab_studio.config import REPO_ROOT

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_key = tmp_path / "id_ed25519"
    fake_key.write_text("dummy", encoding="utf-8")
    calls_log = tmp_path / "calls.log"

    # 1) make up with COLAB_GPU=G4 blocked unless FORCE_GPU=1
    _make_exec(fake_bin / "colab", f'#!/usr/bin/env bash\necho "$@" >> "{calls_log}"\nexit 0\n')
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["SSH_IDENTITY"] = str(fake_key)
    env["COLAB_GPU"] = "G4"
    env["COLAB_SESSION"] = "sh-g4"
    res_block = subprocess.run(
        ["bash", "scripts/colab_up.sh"], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False
    )
    assert res_block.returncode != 0
    assert "拦截" in res_block.stderr
    assert not calls_log.exists()

    # 2) make up on L4 where ssh fails MUST roll back newly created session via `colab stop` when endpoint matches!
    rb_flag = tmp_path / "rb_created"
    _make_exec(
        fake_bin / "colab",
        f"""#!/usr/bin/env bash
echo "$@" >> "{calls_log}"
case "$1" in
  status)
    if [[ -f "{rb_flag}" ]]; then
      echo "[$3] m-s-rb1 | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE"
    else
      echo "[colab] Session '$3' not found." >&2
      exit 1
    fi
    ;;
  new)
    touch "{rb_flag}"
    exit 0
    ;;
  ssh) cat >/dev/null; exit 1 ;;
  *) exit 0 ;;
esac
""",
    )
    env["COLAB_GPU"] = "L4"
    env["COLAB_SESSION"] = "sh-rollback"
    env["COLAB_STATE_DIR"] = str(tmp_path / "custom_state")
    res_rb = subprocess.run(
        ["bash", "scripts/colab_up.sh"], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False
    )
    assert res_rb.returncode != 0
    logged = calls_log.read_text(encoding="utf-8")
    assert "new -s sh-rollback --gpu L4" in logged
    assert "stop -s sh-rollback" in logged
    # Verify colab_up.sh created its session lock inside COLAB_STATE_DIR!
    assert (tmp_path / "custom_state" / "locks" / "session_sh-rollback.lock").exists()

    # 3) make stop MUST fail non-zero when `colab sessions` returns empty or unrecognized output!
    _make_exec(
        fake_bin / "colab",
        """#!/usr/bin/env bash
case "$1" in
  status) echo "[sh-stop] m-s-ep1 | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE" ;;
  stop) echo "stopped" ;;
  sessions) echo "" ;;
  usage) echo "Usage rate: 0.00/hr" ;;
esac
""",
    )
    env["COLAB_SESSION"] = "sh-stop"
    env["STOP_VERIFY_RETRIES"] = "1"
    env["STOP_VERIFY_DELAY"] = "0"
    res_stop = subprocess.run(
        ["bash", "scripts/colab_stop.sh"], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False
    )
    assert res_stop.returncode != 0
    assert "空输出" in res_stop.stderr

    # 4) make stop accepts official 0.8.0 zero-session confirmation when stopping the last instance!
    _make_exec(
        fake_bin / "colab",
        """#!/usr/bin/env bash
case "$1" in
  status) echo "[sh-stop] m-s-ep1 | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE" ;;
  stop) echo "stopped" ;;
  sessions) echo "[colab] No active sessions found on server." ;;
  usage) echo "Usage rate: 0.00/hr" ;;
esac
""",
    )
    res_stop_ok = subprocess.run(
        ["bash", "scripts/colab_stop.sh"], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False
    )
    assert res_stop_ok.returncode == 0, res_stop_ok.stderr + res_stop_ok.stdout

    # 5) make stop rejects `[colab] Error: | unavailable` as unrecognized (NEVER mistaken for a session)
    _make_exec(
        fake_bin / "colab",
        """#!/usr/bin/env bash
case "$1" in
  status) echo "[sh-stop] m-s-ep1 | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE" ;;
  stop) echo "stopped" ;;
  sessions) echo "[colab] Error: | unavailable" ;;
  usage) echo "Usage rate: 0.00/hr" ;;
esac
""",
    )
    res_stop_err = subprocess.run(
        ["bash", "scripts/colab_stop.sh"], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False
    )
    assert res_stop_err.returncode != 0

    # 6) make stop on missing session MUST fail non-zero if sessions claims empty yet usage reports positive rate!
    _make_exec(
        fake_bin / "colab",
        """#!/usr/bin/env bash
case "$1" in
  status) echo "[colab] Session '$3' not found." ;;
  sessions) echo "[colab] No active sessions found on server." ;;
  usage) echo "Usage rate: 1.71/hr" ;;
esac
""",
    )
    res_missing_billing = subprocess.run(
        ["bash", "scripts/colab_stop.sh"], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False
    )
    assert res_missing_billing.returncode != 0
    assert "仍在计费" in res_missing_billing.stderr

    # 7) colab_up.sh rollback checks CREATED_ENDPOINT and skips stop if endpoint switched to another instance
    calls_ep_log = tmp_path / "calls_ep.log"
    state_count = tmp_path / "status_count.txt"
    _make_exec(
        fake_bin / "colab",
        f"""#!/usr/bin/env bash
echo "$@" >> "{calls_ep_log}"
case "$1" in
  status)
    n=0
    [[ -f "{state_count}" ]] && n="$(cat "{state_count}")"
    n=$((n + 1))
    echo "$n" > "{state_count}"
    if [[ $n -eq 1 ]]; then
      echo "[colab] Session '$3' not found."
    elif [[ $n -eq 2 ]]; then
      echo "[$3] m-s-orig | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE"
    else
      echo "[$3] m-s-replaced | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE"
    fi
    ;;
  ssh) cat >/dev/null; exit 1 ;;
  *) exit 0 ;;
esac
""",
    )
    env["COLAB_SESSION"] = "sh-ep-guard"
    res_ep = subprocess.run(
        ["bash", "scripts/colab_up.sh"], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False
    )
    assert res_ep.returncode != 0
    assert "stop -s sh-ep-guard" not in calls_ep_log.read_text(encoding="utf-8")

    # 8) colab_up.sh rollback refuses blind stop-by-name if status fails / endpoint cannot be read!
    calls_unreadable = tmp_path / "calls_unreadable.log"
    unreadable_count = tmp_path / "unreadable_count.txt"
    _make_exec(
        fake_bin / "colab",
        f"""#!/usr/bin/env bash
echo "$@" >> "{calls_unreadable}"
case "$1" in
  status)
    n=0
    [[ -f "{unreadable_count}" ]] && n="$(cat "{unreadable_count}")"
    n=$((n + 1))
    echo "$n" > "{unreadable_count}"
    if [[ $n -eq 1 ]]; then
      echo "[colab] Session '$3' not found."
    elif [[ $n -eq 2 ]]; then
      echo "[$3] m-s-orig2 | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE"
    else
      echo "network error" >&2
      exit 1
    fi
    ;;
  ssh) cat >/dev/null; exit 1 ;;
  *) exit 0 ;;
esac
""",
    )
    env["COLAB_SESSION"] = "sh-ep-unreadable"
    res_unr = subprocess.run(
        ["bash", "scripts/colab_up.sh"], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False
    )
    assert res_unr.returncode != 0
    assert "stop -s sh-ep-unreadable" not in calls_unreadable.read_text(encoding="utf-8")

    # 9) colab_stop.sh reads COLAB_STATE_DIR/meter.json and rejects lingering tracked endpoint AND double-empty output!
    custom_state = tmp_path / "stop_custom_state"
    custom_state.mkdir()
    (custom_state / "meter.json").write_text(
        '{"tracked-lost": {"endpoint": "m-s-linger88", "gpu": "G4"}}', encoding="utf-8"
    )
    _make_exec(
        fake_bin / "colab",
        """#!/usr/bin/env bash
case "$1" in
  status) echo "[colab] Session '$3' not found." ;;
  sessions) echo "[?] m-s-linger88 | Hardware: G4 | Shape: Standard | Variant: GPU" ;;
  usage) echo "Usage rate: 10.05/hr" ;;
esac
""",
    )
    env_custom = env.copy()
    env_custom["COLAB_STATE_DIR"] = str(custom_state)
    env_custom["COLAB_SESSION"] = "tracked-lost"
    res_custom = subprocess.run(
        ["bash", "scripts/colab_stop.sh"], cwd=str(REPO_ROOT), env=env_custom, capture_output=True, text=True, check=False
    )
    assert res_custom.returncode != 0
    assert "m-s-linger88" in res_custom.stderr

    # Double-empty sessions + usage on missing session MUST ALSO fail non-zero!
    _make_exec(
        fake_bin / "colab",
        """#!/usr/bin/env bash
case "$1" in
  status) echo "[colab] Session '$3' not found." ;;
  sessions) exit 0 ;;
  usage) exit 0 ;;
esac
""",
    )
    env_custom["COLAB_SESSION"] = "empty-missing"
    res_double_empty = subprocess.run(
        ["bash", "scripts/colab_stop.sh"], cwd=str(REPO_ROOT), env=env_custom, capture_output=True, text=True, check=False
    )
    assert res_double_empty.returncode != 0

    # `Pruned 1 stale local session(s).` + official empty phrase succeeds cleanly!
    _make_exec(
        fake_bin / "colab",
        """#!/usr/bin/env bash
case "$1" in
  status) echo "[colab] Session '$3' not found." ;;
  sessions)
    echo "Pruned 1 stale local session(s)."
    echo "[colab] No active sessions found on server."
    ;;
  usage) echo "Usage rate: 0.00/hr" ;;
esac
""",
    )
    res_pruned_ok = subprocess.run(
        ["bash", "scripts/colab_stop.sh"], cwd=str(REPO_ROOT), env=env_custom, capture_output=True, text=True, check=False
    )
    assert res_pruned_ok.returncode == 0, res_pruned_ok.stderr + res_pruned_ok.stdout


def test_tunnel_manager_rejects_occupied_port_timeout_and_cleans_pgroup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_dir = tmp_path / "bin"
    fake_dir.mkdir()
    fake_key = tmp_path / "id_ed25519"
    fake_key.write_text("dummy", encoding="utf-8")
    port = _find_free_port()

    _make_exec(
        fake_dir / "colab",
        """#!/usr/bin/env bash
case "$1" in
  status)
    if [[ "$3" == "missing-sess" ]]; then
      echo "[colab] Session 'missing-sess' not found."
    else
      echo "[live-sess] m-s-live | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE"
    fi
    ;;
  exec) cat >/dev/null; exit 0 ;;
esac
""",
    )

    # Case 1: Port already occupied by another process -> MUST fail fast instead of false ready!
    occupier = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    occupier.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    occupier.bind(("127.0.0.1", port))
    occupier.listen(1)

    _make_exec(fake_dir / "ssh", "#!/usr/bin/env bash\nsleep 30\n")
    monkeypatch.setenv("PATH", f"{fake_dir}:{os.environ['PATH']}")
    cfg = load_settings(state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    cfg.ssh_identity = str(fake_key)
    client = ColabClient(cfg, colab_bin=str(fake_dir / "colab"))
    mgr = TunnelManager(cfg, client)
    try:
        with pytest.raises(ColabCLIError, match="已被其他进程占用"):
            mgr.start("live-sess", local_port=port, wait_ready_sec=2.0)
    finally:
        occupier.close()

    # Case 2: SSH never binds port -> wait_ready_sec times out, kills worker, and raises error!
    with pytest.raises(ColabCLIError, match="超时"):
        mgr.start("live-sess", local_port=port, keepalive_interval=0, wait_ready_sec=1.0)
    assert mgr.status()["running"] is False

    # Case 3: Working fake ssh binds port; stop cleanly terminates process group and releases port
    _make_exec(
        fake_dir / "ssh",
        f"""#!{sys.executable}
import signal, socket, time

s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", {port}))
s.listen(5)

stop = False
def handler(_sig, _frame):
    global stop
    stop = True

signal.signal(signal.SIGTERM, handler)
while not stop:
    time.sleep(0.05)
s.close()
""",
    )
    started = mgr.start("live-sess", local_port=port, keepalive_interval=60, wait_ready_sec=8.0)
    try:
        assert started["running"] is True
        assert started["listening"] is True
        reused = mgr.start("live-sess", local_port=port, keepalive_interval=60)
        assert reused["reused"] is True
    finally:
        stopped = mgr.stop()
        assert stopped["was_running"] is True
        assert stopped["port_released"] is True

    time.sleep(0.15)
    check = subprocess.run(["pgrep", "-f", str(fake_dir / "ssh")], capture_output=True, text=True, check=False)
    assert check.returncode != 0

    # Case 4: Leader exited while orphan child in same pgid still holds port -> status keeps state, stop kills pgid & releases port!
    orphan_port = _find_free_port()
    orphan_child_script = tmp_path / "orphan_child.py"
    orphan_child_script.write_text(
        f"""import signal, socket, time
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", {orphan_port}))
s.listen(5)
stop = False
def _h(_sig, _f):
    global stop
    stop = True
signal.signal(signal.SIGTERM, _h)
while not stop:
    time.sleep(0.05)
s.close()
""",
        encoding="utf-8",
    )
    orphan_proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            f"import subprocess, sys; subprocess.Popen([sys.executable, {str(orphan_child_script)!r}, 'root@colab-runtime'])",
        ],
        start_new_session=True,
    )
    orphan_pgid = orphan_proc.pid
    orphan_proc.wait(timeout=5)
    for _ in range(40):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if probe.connect_ex(("127.0.0.1", orphan_port)) == 0:
                break
        time.sleep(0.05)

    mgr._save_unlocked(
        {
            "pid": orphan_pgid,
            "pgid": orphan_pgid,
            "session": "live-sess",
            "local_port": orphan_port,
            "remote_port": 8000,
        }
    )
    st_orphan = mgr.status()
    assert st_orphan["running"] is True
    assert st_orphan["listening"] is True
    assert mgr.state_file.exists()

    stop_orphan = mgr.stop()
    assert stop_orphan["was_running"] is True
    assert stop_orphan["port_released"] is True
    assert not mgr.state_file.exists()

    # Case 5: Leader & pgid already gone (was_running=False) BUT port STILL occupied -> stop MUST raise & keep tunnel.json!
    stale_port = _find_free_port()
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    holder.bind(("127.0.0.1", stale_port))
    holder.listen(1)
    try:
        mgr._save_unlocked(
            {
                "pid": 999999,
                "pgid": 999999,
                "session": "live-sess",
                "local_port": stale_port,
                "remote_port": 8000,
            }
        )
        assert mgr.status()["stale_port_occupied"] is True
        assert mgr.state_file.exists()
        with pytest.raises(ColabCLIError, match="仍被占用"):
            mgr.stop()
        assert mgr.state_file.exists()
    finally:
        holder.close()
        mgr.state_file.unlink(missing_ok=True)

    # Case 6: Recycled PGID belonging to an UNRELATED process MUST NEVER be signaled by TunnelManager.stop()!
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        unrelated_pgid = unrelated.pid
        free_p = _find_free_port()
        mgr._save_unlocked(
            {
                "pid": unrelated_pgid,
                "pgid": unrelated_pgid,
                "session": "live-sess",
                "local_port": free_p,
                "remote_port": 8000,
            }
        )
        res_unrel = mgr.stop()
        assert res_unrel["was_running"] is False
        assert unrelated.poll() is None
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=5)


def test_drive_show_parser_and_ensure_session_timeout_without_false_billing_alarm(tmp_path: Path) -> None:
    from colab_studio.colab_cli import parse_drive_show_authorized

    assert parse_drive_show_authorized(0, "[default] /tmp/dfs_credentials.json: empty (run `consent`)") is False
    assert parse_drive_show_authorized(2, "No such command 'drive'") is False
    assert parse_drive_show_authorized(0, '{"account": "default", "refresh_token": "<set>"}') is True
    assert parse_drive_show_authorized(0, "scopes: https://www.googleapis.com/auth/drive") is True

    # Simulate `colab new --gpu L4` failing/timing out BEFORE creating any VM where `colab stop` exits 1 "not found":
    # MUST verify `colab sessions` shows no new instance and NOT raise a false "可能仍在计费" alarm!
    fake_bin = tmp_path / "colab_no_leak"
    _make_exec(
        fake_bin,
        r"""#!/usr/bin/env bash
case "$1" in
  status) echo "[colab] Session '$3' not found." ;;
  sessions) echo "[pony-v7] m-s-existing | Hardware: T4 | Shape: Standard | Variant: GPU" ;;
  new) echo "timed out waiting for L4" >&2; exit 1 ;;
  stop) echo "[colab] Session '$3' not found." >&2; exit 1 ;;
  ext) echo "colab-ext ok" ;;
  drive)
    if [[ "$2" == "show" ]]; then
      echo "[default] /tmp/dfs_credentials.json: empty (run \`consent\`)"
      exit 0
    fi
    ;;
esac
""",
    )
    cfg = load_settings(state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    client = ColabClient(cfg, colab_bin=str(fake_bin))

    assert client.doctor()["drive_consent"]["authorized"] is False
    with pytest.raises(ColabCLIError, match="尚未完成 Google Drive 一次性授权"):
        client.ensure_drive_ready()

    with pytest.raises(ColabCLIError) as exc_info:
        client.ensure_session("cws-gpu", "L4")
    assert "自动回收未确认成功" not in str(exc_info.value)
    assert "timed out waiting for L4" in str(exc_info.value)

    # Now simulate an actual leaked anonymous `[?]` instance even when `colab stop` says not found:
    # MUST STILL raise the loud billing alarm!
    fake_bin_leak = tmp_path / "colab_anon_leak"
    flag = tmp_path / "leaked"
    _make_exec(
        fake_bin_leak,
        f"""#!/usr/bin/env bash
case "$1" in
  status) echo "[colab] Session '$3' not found." ;;
  sessions)
    if [[ -f "{flag}" ]]; then
      echo "[?] m-s-leaked88 | Hardware: L4 | Shape: Standard | Variant: GPU"
    else
      echo "[colab] No active sessions found on server."
    fi
    ;;
  new) touch "{flag}"; echo "failed" >&2; exit 1 ;;
  stop) echo "[colab] Session '$3' not found." >&2; exit 1 ;;
esac
""",
    )
    client_leak = ColabClient(cfg, colab_bin=str(fake_bin_leak))
    with pytest.raises(ColabCLIError, match="m-s-leaked88"):
        client_leak.ensure_session("cws-gpu", "L4")


def test_ensure_session_cooperative_cancel_terminates_colab_new_cleanly(tmp_path: Path) -> None:
    import threading

    from colab_studio.colab_cli import TaskCancelledError

    # Case 1: `stop` explicitly finds and releases the interrupted session -> clean TaskCancelledError
    fake_bin_ok = tmp_path / "colab_slow_new_stopped"
    _make_exec(
        fake_bin_ok,
        """#!/usr/bin/env bash
case "$1" in
  status) echo "[colab] Session '$3' not found." ;;
  sessions) echo "[colab] No active sessions found on server." ;;
  new) sleep 30 ;;
  stop) echo "Stopped session $3."; exit 0 ;;
esac
""",
    )
    cfg = load_settings(state_dir=tmp_path / "state_cancel", output_dir=tmp_path / "out_cancel")
    client_ok = ColabClient(cfg, colab_bin=str(fake_bin_ok))
    ev = threading.Event()
    timer = threading.Timer(0.25, ev.set)
    timer.start()
    t0 = time.monotonic()
    try:
        with pytest.raises(TaskCancelledError):
            client_ok.ensure_session(
                "gpu-l4-cancel", "L4", cancel_event=ev, cancel_verify_polls=2, cancel_verify_delay=0.05
            )
    finally:
        timer.cancel()
    assert time.monotonic() - t0 < 5.0

    # Case 2 (H1/B2): `stop` returns not found with EITHER exit 0 (google-colab-cli 0.8.0!) OR exit 1
    # -> MUST warn 停费未确认 (ColabCLIError), NEVER TaskCancelledError!
    for stop_rc in (0, 1):
        fake_bin_unconfirmed = tmp_path / f"colab_slow_new_not_found_rc{stop_rc}"
        _make_exec(
            fake_bin_unconfirmed,
            f"""#!/usr/bin/env bash
case "$1" in
  status) echo "[colab] Session '$3' not found." ;;
  sessions) echo "[colab] No active sessions found on server." ;;
  new) sleep 30 ;;
  stop) echo "[colab] Session '$3' not found."; echo "warning: transient notice" >&2; exit {stop_rc} ;;
esac
""",
        )
        client_unc = ColabClient(cfg, colab_bin=str(fake_bin_unconfirmed))
        ev2 = threading.Event()
        timer2 = threading.Timer(0.2, ev2.set)
        timer2.start()
        try:
            with pytest.raises(ColabCLIError, match="停费未确认") as exc_info:
                client_unc.ensure_session(
                    f"gpu-l4-unc-{stop_rc}", "L4", cancel_event=ev2, cancel_verify_polls=2, cancel_verify_delay=0.05
                )
            assert not isinstance(exc_info.value, TaskCancelledError)
        finally:
            timer2.cancel()

    # Case 3 (M4): parent exits immediately while BOTH same-group AND detached (setsid) descendants hold stdout open
    # -> selector-based `_run` aborts promptly without blocking on `stream.close()`!
    fake_bin_desc = tmp_path / "colab_descendant_pipe"
    _make_exec(
        fake_bin_desc,
        """#!/usr/bin/env bash
python3 -c 'import os, time; os.setsid(); time.sleep(4)' &
exit 0
""",
    )
    client_desc = ColabClient(cfg, colab_bin=str(fake_bin_desc))
    t_desc = time.monotonic()
    with pytest.raises(ColabCLIError, match="超时"):
        client_desc._run(["noop"], timeout=0.25, cancel_event=threading.Event())
    assert time.monotonic() - t_desc < 1.5

    # Case 4 (B2): stop_session with only_if_endpoint when session re-bound to new_ep while old_ep still active as [?] -> MUST raise!
    fake_bin_rebind = tmp_path / "colab_rebind_leak"
    _make_exec(
        fake_bin_rebind,
        """#!/usr/bin/env bash
case "$1" in
  status) echo "[gpu-x] m-s-new999 | Hardware: T4 | Status: running" ;;
  sessions)
    echo "[gpu-x] m-s-new999 | Hardware: T4 | Status: running"
    echo "[?] m-s-old111 | Hardware: T4 | Status: running"
    ;;
  stop) echo "SHOULD NOT STOP NEW INSTANCE" >&2; exit 99 ;;
esac
""",
    )
    client_rebind = ColabClient(cfg, colab_bin=str(fake_bin_rebind))
    with pytest.raises(ColabCLIError, match="停费未确认.*m-s-old111"):
        client_rebind.stop_session("gpu-x", only_if_endpoint="m-s-old111")

    # Case 5 (Round 5): compensating `stop` itself throws timeout -> MUST still verify sessions & raise 停费未确认!
    stop_timeout_calls: list[str] = []
    client_stop_to = ColabClient(cfg, colab_bin=str(fake_bin_ok))
    orig_run = client_stop_to._run

    def _run_stop_timeout(args: Any, **kw: Any) -> Any:
        if list(args)[:1] == ["stop"]:
            raise ColabCLIError("命令执行超时（60s）: colab stop")
        if list(args)[:1] == ["sessions"]:
            stop_timeout_calls.append("sessions")
        return orig_run(args, **kw)

    client_stop_to._run = _run_stop_timeout  # type: ignore[method-assign]
    ev_st = threading.Event()
    t_st = threading.Timer(0.2, ev_st.set)
    t_st.start()
    try:
        with pytest.raises(ColabCLIError, match="停费未确认.*补偿停机命令异常"):
            client_stop_to.ensure_session("gpu-stop-to", "L4", cancel_event=ev_st)
    finally:
        t_st.cancel()
    assert len(stop_timeout_calls) >= 2


def test_ensure_session_cancel_catches_delayed_cloud_allocation(tmp_path: Path) -> None:
    """H1: If cloud allocation appears slightly after interrupted `colab new`, delayed grace polls MUST catch it."""
    import threading

    counter_file = tmp_path / "sess_calls.txt"
    fake_bin = tmp_path / "colab_delayed_leak"
    _make_exec(
        fake_bin,
        f"""#!/usr/bin/env bash
case "$1" in
  status) echo "[colab] Session '$3' not found." ;;
  sessions)
    n=0
    [[ -f "{counter_file}" ]] && n=$(cat "{counter_file}")
    n=$((n + 1))
    echo "$n" > "{counter_file}"
    if [[ "$n" -le 2 ]]; then
      echo "[colab] No active sessions found on server."
    else
      echo "[?] m-s-delayed99 | Hardware: L4 | Status: running"
    fi
    ;;
  new) sleep 30 ;;
  stop) echo "[colab] Session '$3' not found." >&2; exit 1 ;;
esac
""",
    )
    cfg = load_settings(state_dir=tmp_path / "state_delay", output_dir=tmp_path / "out_delay")
    client = ColabClient(cfg, colab_bin=str(fake_bin))
    ev = threading.Event()
    timer = threading.Timer(0.25, ev.set)
    timer.start()
    try:
        with pytest.raises(ColabCLIError, match="停费未确认.*m-s-delayed99"):
            client.ensure_session(
                "gpu-l4-delay", "L4", cancel_event=ev, cancel_verify_polls=3, cancel_verify_delay=0.05
            )
    finally:
        timer.cancel()


def test_drive_consent_extracts_url_strips_browser_hook_and_supports_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from colab_studio.colab_cli import DriveConsentCancelledError, extract_google_consent_url

    valid_url = "https://accounts.google.com/o/oauth2/auth?response_type=code&client_id=123&redirect_uri=http%3A%2F%2Flocalhost%3A60649"
    assert extract_google_consent_url(f"  {valid_url}  ") == valid_url
    assert extract_google_consent_url("https://evil.example.com/o/oauth2/auth?foo=1") is None
    assert extract_google_consent_url("http://accounts.google.com/o/oauth2/auth?foo=1") is None
    assert extract_google_consent_url("https://accounts.google.com/other/path") is None

    args_log = tmp_path / "consent_args.txt"
    browser_log = tmp_path / "consent_browser.txt"
    fake_bin = tmp_path / "colab_consent"
    _make_exec(
        fake_bin,
        f"""#!/usr/bin/env bash
if [[ "$1" == "ext" && "$2" == "doctor" ]]; then
  echo "colab-ext ok"
  exit 0
fi
if [[ "$1" == "drive" && "$2" == "consent" ]]; then
  echo "$*" > "{args_log}"
  echo "${{BROWSER:-}}" > "{browser_log}"
  echo "Consent URL (already opened in your browser; loopback http://localhost:60649):"
  echo "  {valid_url}"
  echo '__IDE_AUTH_URL__"{valid_url}"'
  sleep 30
  exit 0
fi
exit 1
""",
    )
    monkeypatch.setenv("BROWSER", "fake-ide -e 'process.stderr.write(\"__IDE_AUTH_URL__\")'")
    cfg = load_settings(state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    client = ColabClient(cfg, colab_bin=str(fake_bin))

    seen_urls: list[str] = []
    seen_logs: list[str] = []
    cancel_ev = threading.Event()

    def _on_url(u: str) -> None:
        seen_urls.append(u)
        cancel_ev.set()

    with pytest.raises(DriveConsentCancelledError):
        client.drive_consent(
            log=seen_logs.append,
            open_browser=False,
            on_consent_url=_on_url,
            cancel_event=cancel_ev,
            timeout=30.0,
        )

    assert seen_urls == [valid_url]
    assert "--no-browser" in args_log.read_text(encoding="utf-8")
    assert browser_log.read_text(encoding="utf-8").strip() == ""
    assert not any("AUTH_URL__" in line for line in seen_logs)
