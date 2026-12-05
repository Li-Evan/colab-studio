#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/common.sh
source "$ROOT_DIR/scripts/common.sh"

load_env_defaults "$ROOT_DIR/.env"

COLAB_SESSION="${COLAB_SESSION:-pony-v7}"
COLAB_GPU="${COLAB_GPU:-L4}"
MODEL_ID="${MODEL_ID:-purplesmartai/pony-v7-base}"
GGUF_FILE="${GGUF_FILE:-}"
COMPUTE_DTYPE="${COMPUTE_DTYPE:-auto}"
CPU_OFFLOAD="${CPU_OFFLOAD:-0}"
FORCE_GPU="${FORCE_GPU:-0}"

validate_session_name "$COLAB_SESSION"
require_colab_bin
resolve_ssh_identity

want_gpu="$(to_upper "$COLAB_GPU")"
# 防烧钱守门员：阻止在未显式允许时用高价卡走旧版直下脚本
if [[ "$want_gpu" == "G4" || "$want_gpu" == "A100" || "$want_gpu" == "H100" ]] && [[ "$FORCE_GPU" != "1" ]]; then
  echo "错误：旧版快捷脚本 'make up' 会直接在 GPU 上从 HuggingFace 下载权重，为防止 ${want_gpu} 空烧额度已拦截。" >&2
  echo "推荐改用标准两段式命令：cws model download <key> && cws model deploy <key> --gpu ${want_gpu}" >&2
  echo "如确需强制继续，请设置 FORCE_GPU=1。" >&2
  exit 1
fi

# 跨进程按会话名加锁，与 Python ColabClient 和 colab_stop.sh 共用同一状态目录与锁文件
resolve_state_dir "$ROOT_DIR"
LOCK_DIR="${STATE_DIR}/locks"
mkdir -p "$LOCK_DIR"
LOCK_FILE="${LOCK_DIR}/session_${COLAB_SESSION}.lock"
CREATED_NEW_SESSION=0
CREATED_ENDPOINT=""

cleanup_on_error() {
  local rc=$?
  if [[ $rc -ne 0 && "$CREATED_NEW_SESSION" -eq 1 ]]; then
    if [[ -z "$CREATED_ENDPOINT" ]]; then
      echo "⚠️ 启动流程失败，但未能获取新建会话 '${COLAB_SESSION}' 的实例 endpoint，为避免按名称误停其他实例已跳过自动停机；请立即手动执行 'colab sessions' 核查并释放！" >&2
      return
    fi
    local cur_out="" cur_rc=0 cur_line="" cur_ep=""
    cur_out="$("$COLAB_BIN" status -s "$COLAB_SESSION" 2>&1)" || cur_rc=$?
    if grep -Fq "Session '${COLAB_SESSION}' not found." <<<"$cur_out"; then
      echo "⚠️ 启动流程失败，会话名 '${COLAB_SESSION}' 当前不存在，请手动确认原实例 endpoint (${CREATED_ENDPOINT}) 未以 [?] 残留计费。" >&2
      return
    fi
    if [[ $cur_rc -ne 0 ]]; then
      echo "⚠️ 启动流程失败，且回滚前查询会话 '${COLAB_SESSION}' 状态失败（退出码 ${cur_rc}），无法核对 endpoint (${CREATED_ENDPOINT})，为避免误停其他实例已跳过自动停机；请手动核查 'colab sessions'！" >&2
      return
    fi
    cur_line="$(grep -F "[${COLAB_SESSION}] " <<<"$cur_out" | head -n 1 || true)"
    cur_ep="$(sed -nE 's/^\[[^]]+\][[:space:]]+([^|[:space:]]+).*/\1/p' <<<"$cur_line")"
    if [[ -z "$cur_ep" ]]; then
      echo "⚠️ 启动流程失败，且无法解析当前会话 '${COLAB_SESSION}' 的 endpoint（预期 ${CREATED_ENDPOINT}），已跳过自动停机，请立即手动检查 'colab sessions'！" >&2
      return
    fi
    if [[ "$cur_ep" != "$CREATED_ENDPOINT" ]]; then
      echo "⚠️ 启动流程失败，但会话 '${COLAB_SESSION}' 当前 endpoint (${cur_ep}) 与本次新建 (${CREATED_ENDPOINT}) 不同，已跳过停机以避免误杀其他实例。" >&2
      return
    fi
    echo "⚠️ 启动流程失败，正在自动回收本次新建的 Colab 会话 '${COLAB_SESSION}' (${CREATED_ENDPOINT}) 以防继续计费..." >&2
    "$COLAB_BIN" stop -s "$COLAB_SESSION" >&2 || true
  fi
}
trap cleanup_on_error EXIT

if [[ -z "${_CWS_UP_LOCKED:-}" ]]; then
  export _CWS_UP_LOCKED=1
  exec python3 - "$LOCK_FILE" "$0" "$@" <<'PYEOF'
import fcntl, os, subprocess, sys
lock_file, script, args = sys.argv[1], sys.argv[2], sys.argv[3:]
with open(lock_file, "a+", encoding="utf-8") as fh:
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    rc = subprocess.call(["bash", script, *args])
raise SystemExit(rc)
PYEOF
fi

echo "==> [1/4] 检查 Colab 会话: ${COLAB_SESSION}（目标显卡: ${COLAB_GPU}，密钥: ${SSH_IDENTITY}）"
inspect_session "$COLAB_SESSION"

if [[ "$SESSION_STATE" == "missing" ]]; then
  echo "    会话不存在，正在申请 ${COLAB_GPU} 实例..."
  "$COLAB_BIN" new -s "$COLAB_SESSION" --gpu "$COLAB_GPU"
  CREATED_NEW_SESSION=1
  post_out=""
  post_rc=0
  post_out="$("$COLAB_BIN" status -s "$COLAB_SESSION" 2>&1)" || post_rc=$?
  if [[ $post_rc -eq 0 ]]; then
    post_line="$(grep -F "[${COLAB_SESSION}] " <<<"$post_out" | head -n 1 || true)"
    if [[ -n "$post_line" ]]; then
      CREATED_ENDPOINT="$(sed -nE 's/^\[[^]]+\][[:space:]]+([^|[:space:]]+).*/\1/p' <<<"$post_line")"
    fi
  fi
else
  actual_gpu="$(to_upper "${SESSION_HARDWARE:-unknown}")"
  if [[ "$actual_gpu" != "$want_gpu" ]]; then
    echo "错误：已有会话 '${COLAB_SESSION}' 的硬件是 ${SESSION_HARDWARE:-未知}，与目标 ${COLAB_GPU} 不一致。" >&2
    echo "请先执行 make COLAB_SESSION=${COLAB_SESSION} stop 释放旧实例，或换一个新的 COLAB_SESSION 名称。" >&2
    exit 1
  fi
  echo "    复用已有会话 ${COLAB_SESSION}（硬件: ${SESSION_HARDWARE}）"
fi

echo "==> [2/4] 在 Colab 虚拟机安装推理依赖（跳过重装 torch）"
"$COLAB_BIN" install -s "$COLAB_SESSION" \
  "diffusers>=0.32.0" \
  transformers \
  accelerate \
  sentencepiece \
  protobuf \
  safetensors \
  gguf \
  huggingface-hub \
  fastapi \
  "uvicorn[standard]" \
  pillow

echo "==> [3/4] 上传远端推理服务 remote/server.py"
"$COLAB_BIN" upload -s "$COLAB_SESSION" "$ROOT_DIR/remote/server.py" /content/server.py

echo "==> [4/4] 后台启动远端推理服务并校验新实例 /health"
"$COLAB_BIN" ssh -i "$SSH_IDENTITY" -s "$COLAB_SESSION" -- bash -s -- "$MODEL_ID" "$CPU_OFFLOAD" "$GGUF_FILE" "$COMPUTE_DTYPE" <<'REMOTE_EOF'
set -euo pipefail
MODEL_ID="$1"
CPU_OFFLOAD="$2"
GGUF_FILE="$3"
COMPUTE_DTYPE="$4"
PID_FILE="/content/server.pid"
LOG_FILE="/content/server.log"

if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    if ps -p "$OLD_PID" -o args= 2>/dev/null | grep -q 'uvicorn server:app'; then
      kill "$OLD_PID" 2>/dev/null || true
      for _ in $(seq 1 10); do
        kill -0 "$OLD_PID" 2>/dev/null || break
        sleep 0.5
      done
      kill -9 "$OLD_PID" 2>/dev/null || true
    fi
  fi
  rm -f "$PID_FILE"
fi

INSTANCE_ID="$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"

cd /content
MODEL_ID="$MODEL_ID" CPU_OFFLOAD="$CPU_OFFLOAD" GGUF_FILE="$GGUF_FILE" COMPUTE_DTYPE="$COMPUTE_DTYPE" SERVER_INSTANCE_ID="$INSTANCE_ID" \
  nohup python3 -m uvicorn server:app --host 127.0.0.1 --port 8000 \
  </dev/null >"$LOG_FILE" 2>&1 &
NEW_PID=$!
echo "$NEW_PID" > "$PID_FILE"

python3 - "$NEW_PID" "$LOG_FILE" "$INSTANCE_ID" <<'PYEOF'
import json, os, subprocess, sys, time, urllib.error, urllib.request

pid = int(sys.argv[1])
log_file = sys.argv[2]
expected_instance = sys.argv[3]

def dump_log():
    if os.path.exists(log_file):
        with open(log_file, encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()[-40:]
        sys.stderr.write("".join(lines))

def is_process_running(target_pid: int) -> bool:
    try:
        os.kill(target_pid, 0)
    except OSError:
        return False
    res = subprocess.run(["ps", "-p", str(target_pid), "-o", "stat="], capture_output=True, text=True, check=False)
    stat_str = res.stdout.strip()
    return bool(stat_str) and not stat_str.startswith("Z")

for _ in range(30):
    if not is_process_running(pid):
        sys.stderr.write("远端 uvicorn 进程异常退出（可能是 8000 端口被未托管的旧进程占用），最近日志如下：\n")
        dump_log()
        sys.exit(1)

    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("instance_id") != expected_instance:
            time.sleep(0.5)
            continue
        status = data.get("status")
        if status in ("loading", "ready"):
            print(f"[remote] HTTP 服务已监听（PID {pid}，status={status}，model={data.get('model')}）")
            sys.exit(0)
        sys.stderr.write(f"远端推理服务启动报错：{data.get('error') or data}\n")
        dump_log()
        sys.exit(1)
    except (urllib.error.URLError, ConnectionError, TimeoutError, ValueError):
        time.sleep(0.5)

sys.stderr.write("等待新启动的远端 /health 就绪超时（15 秒），最近日志如下：\n")
dump_log()
sys.exit(1)
PYEOF
REMOTE_EOF

CREATED_NEW_SESSION=0
echo ""
echo "远端推理服务已启动（模型正在后台下载/加载，首次约需 1-3 分钟）。"
echo "接下来开两个终端："
echo "  终端 1: make tunnel   # 把 Colab 8000 端口映射到本机（自带 10 分钟防休眠保活）"
echo "  终端 2: make web      # 打开本地网页 http://${LOCAL_HOST:-127.0.0.1}:${LOCAL_PORT:-3000}"
echo "查看云端加载日志: make logs"
