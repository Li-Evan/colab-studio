#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/common.sh
source "$ROOT_DIR/scripts/common.sh"

load_env_defaults "$ROOT_DIR/.env"

COLAB_SESSION="${COLAB_SESSION:-pony-v7}"
STOP_VERIFY_RETRIES="${STOP_VERIFY_RETRIES:-3}"
STOP_VERIFY_DELAY="${STOP_VERIFY_DELAY:-2}"

validate_session_name "$COLAB_SESSION"
require_colab_bin

# 与 colab_up.sh / Python ColabClient 共用同一状态目录（COLAB_STATE_DIR）及按会话名加锁的互斥锁
resolve_state_dir "$ROOT_DIR"
LOCK_DIR="${STATE_DIR}/locks"
mkdir -p "$LOCK_DIR"
LOCK_FILE="${LOCK_DIR}/session_${COLAB_SESSION}.lock"
if [[ -z "${_CWS_STOP_LOCKED:-}" ]]; then
  export _CWS_STOP_LOCKED=1
  exec python3 - "$LOCK_FILE" "$0" "$@" <<'PYEOF'
import fcntl, subprocess, sys
lock_file, script, args = sys.argv[1], sys.argv[2], sys.argv[3:]
with open(lock_file, "a+", encoding="utf-8") as fh:
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    rc = subprocess.call(["bash", script, *args])
raise SystemExit(rc)
PYEOF
fi

verify_sessions_and_usage() {
  local target_ep="$1"
  local s_out="$2"
  local u_out="$3"
  SESSIONS_OUT="$s_out" USAGE_OUT="$u_out" python3 - "$target_ep" <<'PYEOF'
import os, re, sys

target = sys.argv[1]
s_text = os.environ.get("SESSIONS_OUT", "").strip()
u_text = os.environ.get("USAGE_OUT", "").strip()

if not s_text:
    print("colab sessions 返回空输出，无法确认已释放")
    sys.exit(2)

line_re = re.compile(r"^\[(?P<name>[^\]]+)\]\s+(?P<ep>[^|\s]*)\s*\|\s*(?P<rest>.*)$")
hw_re = re.compile(r"Hardware:\s*([^|\s]+)", re.IGNORECASE)
ep_re = re.compile(r"^[A-Za-z0-9._-]+$")
empty_re = re.compile(
    r"^(?:\[colab\]\s*)?(?:no\s+active\s+(?:colab\s+)?sessions?(?:\s+found(?:\s+on\s+server)?)?\.?|"
    r"no\s+sessions?\s+found(?:\s+on\s+server)?\.?|active\s+assignments:\s*0)$",
    re.IGNORECASE,
)
header_re = re.compile(r"^(?:[-=]{3,}|active\s+sessions:?|sessions:?)$", re.IGNORECASE)
notice_re = re.compile(r"^(?:\[colab\]\s*)?pruned\s+\d+\s+stale\s+local\s+session(?:\(s\)|s)?\.?$", re.IGNORECASE)
rate_patterns = (
    re.compile(r"(?:usage\s*rate|consumption\s*rate|rate)[^0-9\n]*([0-9]+(?:\.[0-9]+)?)\s*(?:/hr|/h|CCU/h|CU/h|units/h)?", re.IGNORECASE),
    re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(?:CCU/h|CU/h|units/h|/hr)", re.IGNORECASE),
)

endpoints = []
saw_empty = False
for raw in s_text.splitlines():
    line = raw.strip()
    if not line:
        continue
    m = line_re.match(line)
    if m and hw_re.search(m.group("rest")) and m.group("ep") and ep_re.fullmatch(m.group("ep")):
        endpoints.append(m.group("ep"))
        continue
    if empty_re.match(line):
        saw_empty = True
        continue
    if header_re.match(line) or notice_re.match(line):
        continue
    print(f"无法识别 colab sessions 输出行: {line}")
    sys.exit(2)

if endpoints and saw_empty:
    print("colab sessions 同时出现活跃实例与无实例提示，输出矛盾")
    sys.exit(2)

if not endpoints and not saw_empty:
    print("colab sessions 缺少明确空列表确认或实例行")
    sys.exit(2)

if target and target in endpoints:
    print(f"目标实例 endpoint {target} 仍在活跃列表中")
    sys.exit(1)

if u_text and not endpoints:
    rate_val = None
    for pat in rate_patterns:
        rm = pat.search(u_text)
        if rm:
            rate_val = float(rm.group(1))
            break
    if rate_val is not None and rate_val > 0.0:
        print(f"colab sessions 返回无活跃实例，但 colab usage 仍报告计费速率 {rate_val:.2f} CCU/h，可能仍在计费")
        sys.exit(3)

sys.exit(0)
PYEOF
}

echo "==> [1/3] 查询目标会话信息: ${COLAB_SESSION}"
inspect_session "$COLAB_SESSION"
if [[ "$SESSION_STATE" == "missing" ]]; then
  echo "    会话 '${COLAB_SESSION}' 当前不存在，无需释放。"
  tracked_ep="$(python3 - "${STATE_DIR}/meter.json" "$COLAB_SESSION" <<'PYEOF'
import json, pathlib, sys
p, sess = pathlib.Path(sys.argv[1]), sys.argv[2]
if p.is_file():
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get(sess), dict):
            print(str(data[sess].get("endpoint", "")).strip())
    except Exception:
        pass
PYEOF
  )"
  sessions_out="$("$COLAB_BIN" sessions 2>&1)"
  echo "$sessions_out"
  usage_out="$("$COLAB_BIN" usage 2>&1)"
  echo "$usage_out"
  verify_err=""
  v_rc=0
  verify_err="$(verify_sessions_and_usage "$tracked_ep" "$sessions_out" "$usage_out")" || v_rc=$?
  if [[ $v_rc -ne 0 ]]; then
    echo "错误：虽然会话名 '${COLAB_SESSION}' 不存在，但核验未通过（${verify_err}），请立即手动检查 'colab sessions' 与 'colab usage'！" >&2
    exit 1
  fi
  exit 0
fi

TARGET_ENDPOINT="$SESSION_ENDPOINT"
if [[ -z "$TARGET_ENDPOINT" ]]; then
  echo "错误：无法从 colab status 输出中解析会话 '${COLAB_SESSION}' 的实例 endpoint，已中止停机以免漏检计费。" >&2
  exit 1
fi

echo "    准备停止实例: ${COLAB_SESSION} (${TARGET_ENDPOINT} · ${SESSION_HARDWARE:-未知})"
"$COLAB_BIN" stop -s "$COLAB_SESSION"

echo "==> [2/3] 复查后端活跃列表，确认目标实例 ${TARGET_ENDPOINT} 已释放"
sessions_out=""
released=0
verify_err=""
for attempt in $(seq 1 "$STOP_VERIFY_RETRIES"); do
  s_rc=0
  sessions_out="$("$COLAB_BIN" sessions 2>&1)" || s_rc=$?
  if [[ $s_rc -eq 0 ]]; then
    parse_rc=0
    verify_err="$(verify_sessions_and_usage "$TARGET_ENDPOINT" "$sessions_out" "")" || parse_rc=$?
    if [[ $parse_rc -eq 0 ]]; then
      released=1
      break
    fi
  else
    verify_err="colab sessions 退出码 ${s_rc}"
  fi
  if [[ "$attempt" -lt "$STOP_VERIFY_RETRIES" ]]; then
    sleep "$STOP_VERIFY_DELAY"
  fi
done

echo "$sessions_out"
if [[ "$released" -ne 1 ]]; then
  echo "错误：目标实例 '${COLAB_SESSION}' (${TARGET_ENDPOINT}) 未通过释放核验（${verify_err:-仍出现在活跃列表}），可能仍在计费，请手动检查！" >&2
  "$COLAB_BIN" usage || true
  exit 1
fi

echo "==> [3/3] 核对当前账户算力余额与总费率"
usage_out="$("$COLAB_BIN" usage 2>&1)"
echo "$usage_out"
usage_err=""
u_rc=0
usage_err="$(verify_sessions_and_usage "$TARGET_ENDPOINT" "$sessions_out" "$usage_out")" || u_rc=$?
if [[ $u_rc -ne 0 ]]; then
  echo "错误：释放后费率核验异常（${usage_err}），请立即手动检查是否仍有幽灵计费！" >&2
  exit 1
fi
