#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/common.sh
source "$ROOT_DIR/scripts/common.sh"

load_env_defaults "$ROOT_DIR/.env"

COLAB_SESSION="${COLAB_SESSION:-pony-v7}"
REMOTE_PORT="${REMOTE_PORT:-8000}"
KEEPALIVE_INTERVAL="${KEEPALIVE_INTERVAL:-600}"

require_colab_bin
resolve_ssh_identity
inspect_session "$COLAB_SESSION"

if [[ "$SESSION_STATE" == "missing" ]]; then
  echo "会话 '${COLAB_SESSION}' 不存在，请先运行 make up 开卡并启动模型服务。" >&2
  echo "（已拦截直接建隧道，避免 google-colab-cli 自动创建一个没有模型服务的空 CPU 实例）" >&2
  exit 1
fi

printf -v PROXY_CMD '%q ssh --proxy-mode -s %q -i %q' "$COLAB_BIN" "$COLAB_SESSION" "$SSH_IDENTITY"

KEEPALIVE_PID=""
SSH_PID=""
CLEANED=0

cleanup() {
  [[ $CLEANED -eq 1 ]] && return 0
  CLEANED=1
  if [[ -n "$KEEPALIVE_PID" ]] && kill -0 "$KEEPALIVE_PID" 2>/dev/null; then
    kill "$KEEPALIVE_PID" 2>/dev/null || true
    wait "$KEEPALIVE_PID" 2>/dev/null || true
  fi
  if [[ -n "$SSH_PID" ]] && kill -0 "$SSH_PID" 2>/dev/null; then
    kill "$SSH_PID" 2>/dev/null || true
    wait "$SSH_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

# SSH 隧道请求绕过 Jupyter 内核；每 10 分钟向内核发一次轻量心跳，防止 Colab 误判空闲回收卡
# 使用单进程 Python 定时心跳，避免 bash 子 shell 衍生孤儿 sleep 进程
if [[ "$KEEPALIVE_INTERVAL" -gt 0 ]]; then
  python3 - "$KEEPALIVE_INTERVAL" "$COLAB_BIN" "$COLAB_SESSION" <<'PYEOF' &
import signal, subprocess, sys, threading

interval, colab_bin, session = int(sys.argv[1]), sys.argv[2], sys.argv[3]
stop_event = threading.Event()
child = None

def terminate_child(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

def handle_stop(_signum, _frame):
    stop_event.set()
    if child is not None and child.poll() is None:
        child.terminate()

signal.signal(signal.SIGTERM, handle_stop)
signal.signal(signal.SIGINT, handle_stop)

while not stop_event.wait(interval):
    proc = None
    try:
        proc = subprocess.Popen(
            [colab_bin, "exec", "-s", session, "--timeout", "15"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        child = proc
        if stop_event.is_set():
            terminate_child(proc)
            break
        proc.communicate(input=b"1\n", timeout=20)
    except Exception:
        terminate_child(proc)
    finally:
        terminate_child(proc)
        child = None
PYEOF
  KEEPALIVE_PID=$!
fi

echo "==> 正在建立隧道: 本机 127.0.0.1:${REMOTE_PORT} -> Colab(${COLAB_SESSION} · ${SESSION_HARDWARE:-GPU}) 127.0.0.1:8000"
echo "    使用密钥: ${SSH_IDENTITY}"
if [[ -n "$KEEPALIVE_PID" ]]; then
  echo "    已开启内核防休眠保活（每 ${KEEPALIVE_INTERVAL} 秒一次轻量心跳，关闭隧道时自动退出）"
fi
echo "    按 Ctrl+C 关闭隧道"

ssh -N \
  -i "$SSH_IDENTITY" \
  -o IdentitiesOnly=yes \
  -o StrictHostKeyChecking=no \
  -o UserKnownHostsFile=/dev/null \
  -o ServerAliveInterval=30 \
  -o ExitOnForwardFailure=yes \
  -o "ProxyCommand=${PROXY_CMD}" \
  -L "127.0.0.1:${REMOTE_PORT}:127.0.0.1:8000" \
  root@colab-runtime &
SSH_PID=$!

rc=0
wait "$SSH_PID" || rc=$?
exit "$rc"
