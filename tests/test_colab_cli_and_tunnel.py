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

    # Simulate `colab new --gpu L4` explicitly rejected by backend (HTTP 503) BEFORE creating any VM
    # where `colab stop` exits 1 "not found": MUST verify no new instance and NOT raise a false "可能仍在计费" alarm!
    fake_bin = tmp_path / "colab_no_leak"
    _make_exec(
        fake_bin,
        r"""#!/usr/bin/env bash
case "$1" in
  status) echo "[colab] Session '$3' not found." ;;
  sessions) echo "[pony-v7] m-s-existing | Hardware: T4 | Shape: Standard | Variant: GPU" ;;
  new) echo "[colab] Backend returned HTTP 503 while allocating L4." >&2; exit 1 ;;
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
        client.ensure_session(
            "cws-gpu", "L4", cancel_verify_polls=2, cancel_verify_delay=0.01, assign_retry_delay=0.01
        )
    assert "自动回收未确认成功" not in str(exc_info.value)
    assert "HTTP 503" in str(exc_info.value)
    assert "全球池" in str(exc_info.value)
    assert "当前区域" not in str(exc_info.value)
    assert "切换代理节点" not in str(exc_info.value)

    # Mixed 503 + RemoteDisconnected must NOT be treated as a definite 503 rejection
    from colab_studio.colab_cli import (
        _friendly_assign_error,
        _is_explicit_503_rejection,
        read_active_colab_account_fingerprint,
    )

    mixed_err = "HTTP 503: Remote end closed connection without response"
    assert _friendly_assign_error("L4", mixed_err) is None
    assert _is_explicit_503_rejection(mixed_err) is False

    # Active Colab account fingerprint honors COLAB_CLI_CONFIG_DIR + COLAB_ACCOUNT and refuses profile-name-only entries
    from colab_studio.colab_cli import _compact_cli_error

    cfg_dir_override = tmp_path / "custom_colab_cfg"
    cfg_dir_override.mkdir()
    accts_file = cfg_dir_override / "accounts.json"
    accts_file.write_text(
        (
            '{"active":"a1","accounts":{'
            '"a1":{"user_id":"111","email":"a@example.com"},'
            '"a2":{"user_id":"222","email":"b@example.com"},'
            '"anon_only":{"user_id":"","email":""}'
            "}}"
        ),
        encoding="utf-8",
    )
    fp_a1 = read_active_colab_account_fingerprint(env={"COLAB_CLI_CONFIG_DIR": str(cfg_dir_override)})
    fp_a2 = read_active_colab_account_fingerprint(
        env={"COLAB_CLI_CONFIG_DIR": str(cfg_dir_override), "COLAB_ACCOUNT": "b@example.com"}
    )
    assert fp_a1 and fp_a2 and fp_a1 != fp_a2
    assert (
        read_active_colab_account_fingerprint(
            env={"COLAB_CLI_CONFIG_DIR": str(cfg_dir_override), "COLAB_ACCOUNT": "anon_only"}
        )
        == ""
    )
    assert (
        read_active_colab_account_fingerprint(
            env={"COLAB_CLI_CONFIG_DIR": str(cfg_dir_override), "COLAB_ACCOUNT": "missing"}
        )
        == ""
    )

    # Trailing whitespace in COLAB_CLI_CONFIG_DIR is significant (must NOT collapse onto an adjacent dir)
    cfg_dir_space = tmp_path / "custom_colab_cfg "
    cfg_dir_space.mkdir()
    (cfg_dir_space / "accounts.json").write_text(
        '{"active":"b1","accounts":{"b1":{"user_id":"999","email":"space@example.com"}}}',
        encoding="utf-8",
    )
    fp_space = read_active_colab_account_fingerprint(env={"COLAB_CLI_CONFIG_DIR": str(cfg_dir_space)})
    assert fp_space and fp_space != fp_a1

    # Verify ColabClient.sessions(pin_account=...) and ensure_session(pin_account=...) pass explicit `-a <profile>`
    pin_log = tmp_path / "pin_env.log"
    fake_pin_bin = tmp_path / "colab_pin_check"
    _make_exec(
        fake_pin_bin,
        f"""#!/usr/bin/env bash
PIN=""
if [[ "$1" == "-a" ]]; then
  PIN="$2"
  shift 2
fi
echo "$1:${{PIN}}:${{COLAB_ACCOUNT:-}}" >> "{pin_log}"
case "$1" in
  status)
    if [[ -f "{tmp_path}/pin_created" ]]; then
      echo "[pin-gpu] gpu-t4-s-usw4a3-pin1 | Hardware: T4 | Shape: Standard | Variant: GPU"
    else
      echo "[colab] Session '$3' not found."
    fi
    ;;
  sessions)
    if [[ -f "{tmp_path}/pin_created" ]]; then
      echo "[pin-gpu] gpu-t4-s-usw4a3-pin1 | Hardware: T4 | Shape: Standard | Variant: GPU"
    else
      echo "[colab] No active sessions found on server."
    fi
    ;;
  new)
    touch "{tmp_path}/pin_created"
    echo "[colab] Created session 'pin-gpu'"
    ;;
esac
""",
    )
    pin_client = ColabClient(cfg, colab_bin=str(fake_pin_bin))
    pin_client.sessions(pin_account="prof-a")
    info_pin, created_pin = pin_client.ensure_session("pin-gpu", "T4", pin_account="prof-a")
    assert created_pin is True and info_pin.endpoint == "gpu-t4-s-usw4a3-pin1"
    recorded_pins = pin_log.read_text(encoding="utf-8").splitlines()
    assert "sessions:prof-a:prof-a" in recorded_pins
    assert "new:prof-a:prof-a" in recorded_pins

    # Base CLI rejecting `-a` (no colab-ext) must NOT authorize reconciliation in `/api/v1/machines`
    fake_base_cli = tmp_path / "colab_no_ext"
    _make_exec(
        fake_base_cli,
        """#!/usr/bin/env bash
if [[ "$1" == "-a" ]]; then
  echo "Error: No such option: -a" >&2
  exit 2
fi
if [[ "$1" == "sessions" ]]; then
  echo "[colab] No active sessions found on server."
  exit 0
fi
exit 1
""",
    )
    from fastapi.testclient import TestClient

    from colab_studio.config import REPO_ROOT
    from colab_studio.web import create_app

    base_client = ColabClient(cfg, colab_bin=str(fake_base_cli))
    base_client.active_colab_account_identity = lambda: ("prof-a", "acct-a")  # type: ignore[method-assign]
    base_client.colab_account_fingerprint_for_profile = lambda p: "acct-a" if p == "prof-a" else ""  # type: ignore[method-assign]
    models_file = tmp_path / "models.yaml"
    models_file.write_text((REPO_ROOT / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    cfg_noext = load_settings(models_file=models_file, state_dir=tmp_path / "state_noext", output_dir=tmp_path / "out_noext")
    app_noext = create_app(settings=cfg_noext, colab_client=base_client)
    app_noext.state.meter.record_start("alive-a", "T4", endpoint="ep-alive-a", account_fingerprint="acct-a", now_ts=1_700_000_000.0)
    with TestClient(app_noext) as tc:
        r_noext = tc.get("/api/v1/machines")
        assert r_noext.status_code == 200
        assert r_noext.json()["available"] is True
        assert [item["session"] for item in r_noext.json()["meter_active"]] == ["alive-a"]

    # Plain Python tracebacks (even with trailing stdout) compact to the final exception line only
    plain_tb = (
        "命令失败（退出码 1）: colab stop -s gpu-l4\n"
        "Traceback (most recent call last):\n"
        '  File "/pkg/cli.py", line 42, in main\n'
        "    boom()\n"
        "RuntimeError: unexpected backend state\n"
        "[colab] Creating session 'gpu-l4'..."
    )
    assert _compact_cli_error(plain_tb, include_retry_hint=False) == "RuntimeError: unexpected backend state"

    # Rich ProxyError / RemoteDisconnected traceback during BOTH `colab new` AND compensating `stop`/`sessions`
    # MUST stay billing-safe (`停费未确认`), compact BOTH errors, and put billing verification ahead of retry advice.
    fake_bin_proxy = tmp_path / "colab_proxy_drop"
    _make_exec(
        fake_bin_proxy,
        r"""#!/usr/bin/env bash
case "$1" in
  status) echo "[colab] Session '$3' not found." >&2; exit 1 ;;
  sessions)
    if [[ -f "${STATE_FLAG}" ]]; then
      cat >&2 <<'EOF'
╭───────────────────── Traceback (most recent call last) ──────────────────────╮
│ /fake/urllib3/connectionpool.py:793 in urlopen                               │
╰──────────────────────────────────────────────────────────────────────────────╯
ProxyError: Unable to connect to proxy (RemoteDisconnected)
EOF
      exit 1
    fi
    echo "[colab] No active sessions found on server."
    ;;
  new)
    touch "${STATE_FLAG}"
    cat >&2 <<'EOF'
╭───────────────────── Traceback (most recent call last) ──────────────────────╮
│ /fake/urllib3/connectionpool.py:793 in urlopen                               │
│   response = self._make_request(conn, method, url)                           │
╰──────────────────────────────────────────────────────────────────────────────╯
ProxyError: HTTPSConnectionPool(host='colab.research.google.com', port=443): Max
retries exceeded (Caused by ProxyError('Unable to connect to proxy',
RemoteDisconnected('Remote end closed connection without response')))
EOF
    exit 1
    ;;
  stop)
    cat >&2 <<'EOF'
╭───────────────────── Traceback (most recent call last) ──────────────────────╮
│ /fake/urllib3/connectionpool.py:793 in urlopen                               │
╰──────────────────────────────────────────────────────────────────────────────╯
ProxyError: Unable to connect to proxy (RemoteDisconnected)
EOF
    exit 1
    ;;
esac
""",
    )
    import os as _os

    _os.environ["STATE_FLAG"] = str(tmp_path / "proxy_down_flag")
    try:
        client_proxy = ColabClient(cfg, colab_bin=str(fake_bin_proxy))
        with pytest.raises(ColabCLIError) as proxy_exc:
            client_proxy.ensure_session("cws-gpu", "L4", cancel_verify_polls=2, cancel_verify_delay=0.01)
    finally:
        _os.environ.pop("STATE_FLAG", None)
    proxy_msg = str(proxy_exc.value)
    assert proxy_msg.startswith("停费未确认：请立即手动检查 `colab sessions` 并释放！")
    assert "代理或网络连接" in proxy_msg
    assert "请等代理稳定后重试" not in proxy_msg
    assert "Traceback (most recent call last)" not in proxy_msg
    assert "╭──" not in proxy_msg

    # Upstream ReadTimeout ("Allocation request for L4 timed out") has an UNCERTAIN server-side outcome
    # when `stop` returns not found -> MUST report `停费未确认` (NEVER claim "已核验后端未新增计费实例"!).
    fake_bin_rt = tmp_path / "colab_readtimeout"
    _make_exec(
        fake_bin_rt,
        r"""#!/usr/bin/env bash
case "$1" in
  status) echo "[colab] Session '$3' not found." >&2; exit 1 ;;
  sessions) echo "[colab] No active sessions found on server." ;;
  new) echo "[colab] Allocation request for L4 timed out. Run 'colab sessions' to check." >&2; exit 1 ;;
  stop) echo "[colab] Session '$3' not found." >&2; exit 1 ;;
esac
""",
    )
    client_rt = ColabClient(cfg, colab_bin=str(fake_bin_rt))
    with pytest.raises(ColabCLIError) as rt_exc:
        client_rt.ensure_session("cws-gpu", "L4", cancel_verify_polls=2, cancel_verify_delay=0.01)
    assert "停费未确认" in str(rt_exc.value)
    assert "已核验后端未新增计费实例" not in str(rt_exc.value)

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


def _cancel_after_marker(marker: Path, ev: Any) -> Any:
    """Wait until fake `colab new` touches `marker` before setting `ev`, avoiding timer races."""
    import threading

    stop_watch = threading.Event()

    def _watch() -> None:
        while not stop_watch.is_set():
            if marker.exists():
                ev.set()
                return
            stop_watch.wait(0.01)

    t = threading.Thread(target=_watch, daemon=True)
    t.start()
    return stop_watch, t


def test_ensure_session_cooperative_cancel_terminates_colab_new_cleanly(tmp_path: Path) -> None:
    import threading

    from colab_studio.colab_cli import TaskCancelledError

    # Case 1: `stop` explicitly finds and releases the interrupted session -> clean TaskCancelledError
    started_ok = tmp_path / "started_ok"
    fake_bin_ok = tmp_path / "colab_slow_new_stopped"
    _make_exec(
        fake_bin_ok,
        f"""#!/usr/bin/env bash
case "$1" in
  status) echo "[colab] Session '$3' not found." ;;
  sessions) echo "[colab] No active sessions found on server." ;;
  new) touch "{started_ok}"; sleep 30 ;;
  stop) echo "Stopped session $3."; exit 0 ;;
esac
""",
    )
    cfg = load_settings(state_dir=tmp_path / "state_cancel", output_dir=tmp_path / "out_cancel")
    client_ok = ColabClient(cfg, colab_bin=str(fake_bin_ok))
    ev = threading.Event()
    stop_w, tw = _cancel_after_marker(started_ok, ev)
    t0 = time.monotonic()
    try:
        with pytest.raises(TaskCancelledError):
            client_ok.ensure_session(
                "gpu-l4-cancel", "L4", cancel_event=ev, cancel_verify_polls=2, cancel_verify_delay=0.05
            )
    finally:
        stop_w.set()
        tw.join(timeout=2)
    assert time.monotonic() - t0 < 5.0

    # Case 2 (H1/B2): `stop` returns not found with EITHER exit 0 (google-colab-cli 0.8.0!) OR exit 1
    # -> MUST warn 停费未确认 (ColabCLIError), NEVER TaskCancelledError!
    for stop_rc in (0, 1):
        started_unc = tmp_path / f"started_unc_{stop_rc}"
        fake_bin_unconfirmed = tmp_path / f"colab_slow_new_not_found_rc{stop_rc}"
        _make_exec(
            fake_bin_unconfirmed,
            f"""#!/usr/bin/env bash
case "$1" in
  status) echo "[colab] Session '$3' not found." ;;
  sessions) echo "[colab] No active sessions found on server." ;;
  new) touch "{started_unc}"; sleep 30 ;;
  stop) echo "[colab] Session '$3' not found."; echo "warning: transient notice" >&2; exit {stop_rc} ;;
esac
""",
        )
        client_unc = ColabClient(cfg, colab_bin=str(fake_bin_unconfirmed))
        ev2 = threading.Event()
        stop_w2, tw2 = _cancel_after_marker(started_unc, ev2)
        try:
            with pytest.raises(ColabCLIError, match="停费未确认") as exc_info:
                client_unc.ensure_session(
                    f"gpu-l4-unc-{stop_rc}", "L4", cancel_event=ev2, cancel_verify_polls=2, cancel_verify_delay=0.05
                )
            assert not isinstance(exc_info.value, TaskCancelledError)
        finally:
            stop_w2.set()
            tw2.join(timeout=2)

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
    started_ok.unlink(missing_ok=True)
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
    stop_wst, twst = _cancel_after_marker(started_ok, ev_st)
    try:
        with pytest.raises(ColabCLIError, match="停费未确认.*补偿停机命令异常"):
            client_stop_to.ensure_session("gpu-stop-to", "L4", cancel_event=ev_st)
    finally:
        stop_wst.set()
        twst.join(timeout=2)
    assert len(stop_timeout_calls) >= 2


def test_ensure_session_cancel_catches_delayed_cloud_allocation(tmp_path: Path) -> None:
    """H1: If cloud allocation appears slightly after interrupted `colab new`, delayed grace polls MUST catch it."""
    import threading

    counter_file = tmp_path / "sess_calls.txt"
    started_delay = tmp_path / "started_delay"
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
  new) touch "{started_delay}"; sleep 30 ;;
  stop) echo "[colab] Session '$3' not found." >&2; exit 1 ;;
esac
""",
    )
    cfg = load_settings(state_dir=tmp_path / "state_delay", output_dir=tmp_path / "out_delay")
    client = ColabClient(cfg, colab_bin=str(fake_bin))
    ev = threading.Event()
    stop_wd, twd = _cancel_after_marker(started_delay, ev)
    try:
        with pytest.raises(ColabCLIError, match="停费未确认.*m-s-delayed99"):
            client.ensure_session(
                "gpu-l4-delay", "L4", cancel_event=ev, cancel_verify_polls=3, cancel_verify_delay=0.05
            )
    finally:
        stop_wd.set()
        twd.join(timeout=2)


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


def test_ensure_session_ignores_unrelated_concurrent_sessions_and_translates_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `colab new -s gpu-l4 --gpu L4` fails with HTTP 503/504 while `cws-prep` (CPU) & `gpu-t4` (T4)
    start concurrently, NEVER raise a false '停费未确认' alarm blaming `cws-prep`; still catch `[?] L4` and
    contradictory `[?] Hardware: CPU | Variant: GPU`; also avoid false stop when cancelled before spawn."""
    import threading

    from colab_studio.colab_cli import TaskCancelledError

    for var in ("COLAB_CLI_ASSIGN_RETRIES", "COLAB_CLI_RETRY_BACKOFF", "COLAB_CLI_REQUEST_TIMEOUT"):
        monkeypatch.delenv(var, raising=False)

    env_dump = tmp_path / "env_dump.txt"
    mode_file = tmp_path / "mode.txt"
    status_code_file = tmp_path / "http_code.txt"
    stop_calls = tmp_path / "stop_calls.txt"
    new_calls = tmp_path / "new_calls.txt"
    mode_file.write_text("unrelated", encoding="utf-8")
    status_code_file.write_text("503", encoding="utf-8")
    fake_bin = tmp_path / "colab_503"
    _make_exec(
        fake_bin,
        f"""#!/usr/bin/env bash
case "$1" in
  status)
    echo "[colab] Session '$3' not found." >&2
    exit 1
    ;;
  sessions)
    if [[ ! -f "{tmp_path / 'after_new'}" ]]; then
      echo "[colab] No active sessions found on server."
      exit 0
    fi
    MODE="$(cat "{mode_file}")"
    if [[ "$MODE" == "unrelated" ]]; then
      echo "[cws-prep] m-s-cpu-concurrent | Hardware: CPU | Shape: Standard | Variant: DEFAULT"
      echo "[gpu-t4] m-s-t4-concurrent | Hardware: T4 | Shape: Standard | Variant: GPU"
      exit 0
    fi
    if [[ "$MODE" == "anon_cpu_gpu_variant" ]]; then
      echo "[?] gpu-orphan-unknown | Hardware: CPU | Shape: Standard | Variant: GPU"
      exit 0
    fi
    echo "[?] m-s-anon-l4 | Hardware: L4 | Shape: Standard | Variant: GPU"
    exit 0
    ;;
  new)
    echo "new" >> "{new_calls}"
    echo "RETRIES=${{COLAB_CLI_ASSIGN_RETRIES:-}} BACKOFF=${{COLAB_CLI_RETRY_BACKOFF:-}} TIMEOUT=${{COLAB_CLI_REQUEST_TIMEOUT:-}}" > "{env_dump}"
    touch "{tmp_path / 'after_new'}"
    CODE="$(cat "{status_code_file}")"
    echo "[colab] Creating session 'gpu-l4'..."
    if [[ "$CODE" == "retry_then_504" ]]; then
      echo "Assignment request failed; retrying in 5s" >&2
      echo "[colab] Backend returned HTTP 504 while allocating L4." >&2
      exit 1
    fi
    echo "[colab] Backend returned HTTP $CODE while allocating L4. capacity for this runtime may be temporarily unavailable." >&2
    exit 1
    ;;
  stop)
    echo "stop $*" >> "{stop_calls}"
    echo "[colab] Session '$3' not found." >&2
    exit 1
    ;;
esac
""",
    )
    cfg = load_settings(state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    client = ColabClient(cfg, colab_bin=str(fake_bin))

    # 1) Default env sends COLAB_CLI_ASSIGN_RETRIES=0 to upstream and performs 1 clean Studio retry on explicit HTTP 503
    logs: list[str] = []
    with pytest.raises(ColabCLIError) as exc_info:
        client.ensure_session(
            "gpu-l4",
            "L4",
            cancel_verify_polls=2,
            cancel_verify_delay=0.01,
            assign_retry_delay=0.01,
            log=logs.append,
        )
    msg = str(exc_info.value)
    assert "停费未确认" not in msg
    assert "m-s-cpu-concurrent" not in msg
    assert "L4" in msg and "HTTP 503" in msg and "T4" in msg
    assert any("Creating session 'gpu-l4'" in line for line in logs)
    assert len(new_calls.read_text(encoding="utf-8").splitlines()) == 2
    assert env_dump.read_text(encoding="utf-8").strip() == "RETRIES=0 BACKOFF=5 TIMEOUT=35"

    # 2) HTTP 504 (Gateway Timeout, even after retry) MUST preserve 504 AND raise `停费未确认` (never claim verified-none!)
    (tmp_path / "after_new").unlink()
    new_calls.unlink()
    status_code_file.write_text("retry_then_504", encoding="utf-8")
    monkeypatch.setenv("COLAB_CLI_REQUEST_TIMEOUT", "46")
    monkeypatch.setenv("COLAB_CLI_ASSIGN_RETRIES", "1")
    seen_timeouts: list[float | None] = []
    orig_run_method = client._run

    def _spy_run(args: Any, **kw: Any) -> Any:
        if list(args)[:1] == ["new"]:
            seen_timeouts.append(kw.get("timeout"))
        return orig_run_method(args, **kw)

    monkeypatch.setattr(client, "_run", _spy_run)
    with pytest.raises(ColabCLIError) as exc_504:
        client.ensure_session(
            "gpu-l4", "L4", cancel_verify_polls=2, cancel_verify_delay=0.01, assign_retry_delay=0.01
        )
    msg_504 = str(exc_504.value)
    assert "停费未确认" in msg_504
    assert "HTTP 504" in msg_504
    assert "已核验未开出计费实例" not in msg_504
    assert env_dump.read_text(encoding="utf-8").strip() == "RETRIES=1 BACKOFF=5 TIMEOUT=46"
    # Outer timeout must cover separate connect+read (2 * 46s) across GET+POST for all retries: 4*(1+1)*46 + 5 + 30 = 403s
    assert seen_timeouts and seen_timeouts[-1] is not None and seen_timeouts[-1] >= 400.0
    monkeypatch.delenv("COLAB_CLI_ASSIGN_RETRIES", raising=False)
    monkeypatch.delenv("COLAB_CLI_REQUEST_TIMEOUT", raising=False)
    monkeypatch.setattr(client, "_run", orig_run_method)

    # 3) Anonymous `[?] Hardware: L4` appearing concurrently -> MUST trigger `停费未确认`!
    (tmp_path / "after_new").unlink()
    status_code_file.write_text("503", encoding="utf-8")
    mode_file.write_text("anon_l4", encoding="utf-8")
    with pytest.raises(ColabCLIError) as anon_exc:
        client.ensure_session(
            "gpu-l4", "L4", cancel_verify_polls=2, cancel_verify_delay=0.01, assign_retry_delay=0.01
        )
    assert "停费未确认" in str(anon_exc.value)
    assert "m-s-anon-l4" in str(anon_exc.value)

    # 4) Anonymous `[?] Hardware: CPU | Variant: GPU` (Public API unknown accelerator fallback) -> MUST trigger `停费未确认`!
    (tmp_path / "after_new").unlink()
    mode_file.write_text("anon_cpu_gpu_variant", encoding="utf-8")
    with pytest.raises(ColabCLIError) as var_exc:
        client.ensure_session(
            "gpu-l4", "L4", cancel_verify_polls=2, cancel_verify_delay=0.01, assign_retry_delay=0.01
        )
    assert "停费未确认" in str(var_exc.value)
    assert "gpu-orphan-unknown" in str(var_exc.value)

    # 5) Cancellation triggered during pre-create snapshot (before `colab new` spawns) -> clean TaskCancelledError, NO stop!
    (tmp_path / "after_new").unlink()
    stop_calls.unlink(missing_ok=True)
    cancel_ev = threading.Event()
    orig_sessions = client.sessions

    def _cancel_on_before_snapshot() -> list[Any]:
        cancel_ev.set()
        return orig_sessions()

    monkeypatch.setattr(client, "sessions", _cancel_on_before_snapshot)
    with pytest.raises(TaskCancelledError):
        client.ensure_session(
            "gpu-l4",
            "L4",
            cancel_event=cancel_ev,
            cancel_verify_polls=2,
            cancel_verify_delay=0.01,
            assign_retry_delay=0.01,
        )
    assert not stop_calls.exists(), "Cancelling before `colab new` spawns must not trigger compensating stop!"

    # 6) Round 3 Blocker 1: `new` succeeds (exit 0), then post-create `status` fails with HTTP 503 while `stop` says not found
    # -> MUST report `停费未确认` preserving status error (NEVER claim "申请 L4 失败 / 已核验未开出计费实例"!).
    fake_bin_post503 = tmp_path / "colab_post_new_status_503"
    created_flag = tmp_path / "post_new_created"
    _make_exec(
        fake_bin_post503,
        f"""#!/usr/bin/env bash
case "$1" in
  status)
    if [[ -f "{created_flag}" ]]; then
      echo "HTTP 503 Service Unavailable while querying status" >&2
      exit 1
    fi
    echo "[colab] Session '$3' not found." >&2
    exit 1
    ;;
  sessions)
    echo "[colab] No active sessions found on server."
    exit 0
    ;;
  new)
    touch "{created_flag}"
    echo "[colab] Session READY."
    exit 0
    ;;
  stop)
    echo "[colab] Session '$3' not found." >&2
    exit 1
    ;;
esac
""",
    )
    client_post503 = ColabClient(cfg, colab_bin=str(fake_bin_post503))
    with pytest.raises(ColabCLIError) as post_exc:
        client_post503.ensure_session(
            "gpu-l4-post503", "L4", cancel_verify_polls=2, cancel_verify_delay=0.01, assign_retry_delay=0.01
        )
    post_msg = str(post_exc.value)
    assert "停费未确认" in post_msg
    assert "查询会话 'gpu-l4-post503' 状态失败" in post_msg
    assert "已核验未开出计费实例" not in post_msg

    # 7) Round 3 Blocker 2: Explicit COLAB_CLI_ASSIGN_RETRIES=1 failing with 412 OR 500 (WITHOUT `retrying` text on stderr!)
    # -> MUST report `停费未确认` because attempt 0 could have timed out silently!
    for code_mode, err_line in (
        ("412", "[colab] Allocation refused (precondition failed)."),
        ("500", "[colab] Backend returned HTTP 500 Internal Server Error."),
    ):
        fake_bin_r1 = tmp_path / f"colab_r1_{code_mode}"
        _make_exec(
            fake_bin_r1,
            f"""#!/usr/bin/env bash
case "$1" in
  status) echo "[colab] Session '$3' not found." >&2; exit 1 ;;
  sessions) echo "[colab] No active sessions found on server."; exit 0 ;;
  new) echo "{err_line}" >&2; exit 1 ;;
  stop) echo "[colab] Session '$3' not found." >&2; exit 1 ;;
esac
""",
        )
        monkeypatch.setenv("COLAB_CLI_ASSIGN_RETRIES", "1")
        client_r1 = ColabClient(cfg, colab_bin=str(fake_bin_r1))
        with pytest.raises(ColabCLIError) as r1_exc:
            client_r1.ensure_session(
                f"gpu-r1-{code_mode}", "L4", cancel_verify_polls=2, cancel_verify_delay=0.01, assign_retry_delay=0.01
            )
        r1_msg = str(r1_exc.value)
        assert "停费未确认" in r1_msg
        assert "已核验未新增计费实例" not in r1_msg
        monkeypatch.delenv("COLAB_CLI_ASSIGN_RETRIES", raising=False)

    # 8) Round 3 High: Reusing a session with contradictory `Hardware: CPU | Variant: GPU` as CPU MUST be rejected!
    fake_bin_var_gpu = tmp_path / "colab_var_gpu"
    _make_exec(
        fake_bin_var_gpu,
        """#!/usr/bin/env bash
case "$1" in
  status) echo "[cws-prep] gpu-mystery-1 | Hardware: CPU | Shape: Standard | Variant: GPU" ;;
esac
""",
    )
    client_var_gpu = ColabClient(cfg, colab_bin=str(fake_bin_var_gpu))
    with pytest.raises(ColabCLIError, match="疑似计费加速卡"):
        client_var_gpu.ensure_session("cws-prep", "CPU")

    # 9) Round 4 High: Newly created session returning `Hardware: CPU | Variant: GPU` MUST be rejected,
    # stopped & verified gone BEFORE `on_locked` is ever called!
    new_var_flag = tmp_path / "new_var_created"
    new_var_stopped = tmp_path / "new_var_stopped"
    fake_bin_new_var = tmp_path / "colab_new_var_gpu"
    _make_exec(
        fake_bin_new_var,
        f"""#!/usr/bin/env bash
case "$1" in
  status)
    if [[ -f "{new_var_flag}" && ! -f "{new_var_stopped}" ]]; then
      echo "[cws-prep-new] gpu-mystery-new | Hardware: CPU | Shape: Standard | Variant: GPU"
      exit 0
    fi
    echo "[colab] Session '$3' not found." >&2
    exit 1
    ;;
  sessions)
    if [[ -f "{new_var_flag}" && ! -f "{new_var_stopped}" ]]; then
      echo "[cws-prep-new] gpu-mystery-new | Hardware: CPU | Shape: Standard | Variant: GPU"
    else
      echo "[colab] No active sessions found on server."
    fi
    exit 0
    ;;
  new)
    touch "{new_var_flag}"
    echo "[colab] Session READY."
    exit 0
    ;;
  stop)
    touch "{new_var_stopped}"
    echo "Stopped session $3."
    exit 0
    ;;
esac
""",
    )
    locked_calls: list[Any] = []
    client_new_var = ColabClient(cfg, colab_bin=str(fake_bin_new_var))
    with pytest.raises(ColabCLIError, match="疑似计费加速卡.*自动停机回收"):
        client_new_var.ensure_session("cws-prep-new", "CPU", on_locked=lambda info, c: locked_calls.append((info, c)))
    assert locked_calls == [], "Must NEVER acquire lease when newly allocated session has mismatched Variant=GPU!"
    assert new_var_stopped.exists(), "Must trigger compensating stop on newly created mismatched session!"

    # 10) Round 5 High: Local `status` reports `CPU/DEFAULT` while server `sessions()` reports `CPU/GPU` for same endpoint
    # -> MUST still reject via server-authoritative `sessions()` BEFORE `on_locked` and stop/verify gone!
    srv_flag = tmp_path / "srv_mismatch_created"
    srv_stopped = tmp_path / "srv_mismatch_stopped"
    fake_bin_srv_mismatch = tmp_path / "colab_srv_mismatch"
    _make_exec(
        fake_bin_srv_mismatch,
        f"""#!/usr/bin/env bash
case "$1" in
  status)
    if [[ -f "{srv_flag}" && ! -f "{srv_stopped}" ]]; then
      echo "[cws-srv] gpu-srv-mismatch | Hardware: CPU | Shape: Standard | Variant: DEFAULT"
      exit 0
    fi
    echo "[colab] Session '$3' not found." >&2
    exit 1
    ;;
  sessions)
    if [[ -f "{srv_flag}" && ! -f "{srv_stopped}" ]]; then
      echo "[cws-srv] gpu-srv-mismatch | Hardware: CPU | Shape: Standard | Variant: GPU"
    else
      echo "[colab] No active sessions found on server."
    fi
    exit 0
    ;;
  new)
    touch "{srv_flag}"
    echo "[colab] Session READY."
    exit 0
    ;;
  stop)
    touch "{srv_stopped}"
    echo "Stopped session $3."
    exit 0
    ;;
esac
""",
    )
    srv_locked_calls: list[Any] = []
    client_srv_mismatch = ColabClient(cfg, colab_bin=str(fake_bin_srv_mismatch))
    with pytest.raises(ColabCLIError, match="服务端分配.*疑似计费加速卡.*自动停机回收"):
        client_srv_mismatch.ensure_session(
            "cws-srv", "CPU", on_locked=lambda info, c: srv_locked_calls.append((info, c))
        )
    assert srv_locked_calls == [], "Must NEVER acquire lease when server `sessions()` contradicts local `status`!"
    assert srv_stopped.exists(), "Must trigger compensating stop when server `sessions()` shows mismatched GPU!"


def test_mount_drive_lock_serializes_concurrent_mounts_retries_rc7_and_formats_error(tmp_path: Path) -> None:
    import threading

    from colab_studio.colab_cli import TaskCancelledError

    active_file = tmp_path / "active_mount"
    overlap_file = tmp_path / "overlap"
    calls_file = tmp_path / "mount_calls.log"
    fail_mode = tmp_path / "fail_mode.txt"
    fail_mode.write_text("retry_once", encoding="utf-8")

    fake_bin = tmp_path / "colab_drive_lock"
    _make_exec(
        fake_bin,
        f"""#!/usr/bin/env bash
if [[ "$1" == "drive" && "$2" == "mount" ]]; then
  echo "$*" >> "{calls_file}"
  if [[ -f "{active_file}" ]]; then
    echo "OVERLAP" >> "{overlap_file}"
  fi
  touch "{active_file}"
  sleep 0.25
  rm -f "{active_file}"
  MODE="$(cat "{fail_mode}")"
  if [[ "$MODE" == "retry_once" && "$*" != *"--force"* ]]; then
    echo '[drive] cws-prep (default) -> /content/drive (shim mode), browser-free ...'
    echo '[drive] FAILED: {{"ok": false, "stage": "drive", "rc": 7, "mode": "shim", "drive_log": "phenotype_impl.cc noisy stack"}}' >&2
    exit 1
  fi
  if [[ "$MODE" == "always_fail" ]]; then
    echo '[drive] FAILED: {{"ok": false, "stage": "drive", "rc": 7, "error": "drivefs crashed", "hint": "retry later", "dfs_log_errors": "phenotype_impl.cc huge dump"}}' >&2
    exit 1
  fi
  if [[ "$MODE" == "token_scope" ]]; then
    echo '[drive] FAILED: {{"ok": false, "stage": "token", "error": "served token lacks the drive scope"}}' >&2
    exit 1
  fi
  echo "[drive] mounted ok"
  exit 0
fi
if [[ "$1" == "exec" ]]; then
  echo "DRIVE_READY=True"
  echo "DRIVE_REAL=/content/drive/MyDrive"
  exit 0
fi
exit 0
""",
    )
    cfg = load_settings(state_dir=tmp_path / "state", output_dir=tmp_path / "out")
    client = ColabClient(cfg, colab_bin=str(fake_bin))

    # 1) Two concurrent mount_drive calls on same session: strictly serialized (no overlap!) + transient rc=7 auto-retries!
    results: list[dict[str, Any]] = []
    errors: list[BaseException] = []
    logs_a: list[str] = []
    logs_b: list[str] = []

    def _run_mount(log_list: list[str]) -> None:
        try:
            results.append(client.mount_drive("cws-prep", log=log_list.append))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=_run_mount, args=(logs_a,))
    t2 = threading.Thread(target=_run_mount, args=(logs_b,))
    t1.start()
    time.sleep(0.05)
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert not errors
    assert len(results) == 2
    assert not overlap_file.exists(), "Concurrent mount_drive invocations must never overlap!"
    mount_lines = calls_file.read_text(encoding="utf-8").splitlines()
    assert any("--force --purge-state" in line for line in mount_lines)
    assert any("正在清理 DriveFS 缓存并自动重试一次" in line for line in logs_a + logs_b)

    # 2) Persistent DriveFS failure yields concise Chinese summary without raw C++ phenotype dump
    fail_mode.write_text("always_fail", encoding="utf-8")
    with pytest.raises(ColabCLIError) as err_info:
        client.mount_drive("cws-prep")
    summary = str(err_info.value)
    assert "Google Drive 挂载失败" in summary
    assert "drivefs crashed" in summary
    assert "phenotype_impl.cc" not in summary

    # 2b) Permanent token/scope error (`stage=token`) MUST NOT trigger `--force --purge-state` retry!
    calls_file.write_text("", encoding="utf-8")
    fail_mode.write_text("token_scope", encoding="utf-8")
    with pytest.raises(ColabCLIError, match="served token lacks the drive scope"):
        client.mount_drive("cws-prep")
    token_calls = calls_file.read_text(encoding="utf-8").splitlines()
    assert len(token_calls) == 1 and "--purge-state" not in token_calls[0]

    # 3) Waiting caller cancelled via cancel_event aborts promptly without waiting for holder
    fail_mode.write_text("ok", encoding="utf-8")
    lock_path = cfg.state_dir / "locks" / "drive_mount_cws-prep.lock"
    from colab_studio.locking import file_lock

    cancel_ev = threading.Event()
    wait_err: list[BaseException] = []

    def _blocked_mount() -> None:
        try:
            client.mount_drive("cws-prep", cancel_event=cancel_ev)
        except BaseException as exc:  # noqa: BLE001
            wait_err.append(exc)

    with file_lock(lock_path):
        tw = threading.Thread(target=_blocked_mount)
        tw.start()
        time.sleep(0.08)
        cancel_ev.set()
        tw.join(timeout=3)
    assert len(wait_err) == 1 and isinstance(wait_err[0], TaskCancelledError)
