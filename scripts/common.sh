#!/usr/bin/env bash

# 只给环境里未设置的变量从 .env 补默认值，确保环境变量和命令行传参始终优先于 .env
load_env_defaults() {
  local env_file="$1"
  [[ -f "$env_file" ]] || return 0

  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    [[ -z "$line" || "$line" == \#* || "$line" != *=* ]] && continue
    local key="${line%%=*}"
    local val="${line#*=}"
    key="${key//[[:space:]]/}"
    [[ -z "$key" ]] && continue
    if [[ -z "${!key+x}" ]]; then
      export "${key}=${val}"
    fi
  done < "$env_file"
}

validate_session_name() {
  local session="$1"
  if [[ ! "$session" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$ ]]; then
    echo "错误：会话名称 '${session}' 非法，仅允许字母、数字、点、下划线和短横线（1-64 字符）。" >&2
    exit 1
  fi
}

require_colab_bin() {
  COLAB_BIN="$(command -v colab || true)"
  if [[ -z "$COLAB_BIN" && -x "$HOME/.local/bin/colab" ]]; then
    COLAB_BIN="$HOME/.local/bin/colab"
  fi
  if [[ -z "$COLAB_BIN" ]]; then
    echo "未找到 colab 命令，请先执行: make install-cli" >&2
    exit 1
  fi
}

resolve_ssh_identity() {
  if [[ -n "${SSH_IDENTITY:-}" ]]; then
    SSH_IDENTITY="${SSH_IDENTITY/#\~/$HOME}"
    if [[ ! -f "$SSH_IDENTITY" ]]; then
      echo "指定的 SSH 密钥不存在: ${SSH_IDENTITY}" >&2
      exit 1
    fi
    return 0
  fi

  if [[ -f "$HOME/.ssh/id_ed25519" ]]; then
    SSH_IDENTITY="$HOME/.ssh/id_ed25519"
  elif [[ -f "$HOME/.ssh/id_ecdsa" ]]; then
    SSH_IDENTITY="$HOME/.ssh/id_ecdsa"
  else
    echo "未找到 ~/.ssh/id_ed25519 或 ~/.ssh/id_ecdsa（Colab 拒绝 RSA 密钥），请先运行: ssh-keygen -t ed25519" >&2
    exit 1
  fi
}

# 检查指定 Colab 会话状态（兼容 google-colab-cli 0.8.0 返回 0 以及上游 main 返回 1 的“未找到”行为）
# 输出全局变量: SESSION_STATE (exists|missing), SESSION_HARDWARE, SESSION_ENDPOINT
inspect_session() {
  local session="$1"
  local status_out=""
  local rc=0

  validate_session_name "$session"
  status_out="$("$COLAB_BIN" status -s "$session" 2>&1)" || rc=$?

  if grep -Fq "Session '${session}' not found." <<<"$status_out"; then
    SESSION_STATE="missing"
    SESSION_HARDWARE=""
    SESSION_ENDPOINT=""
    return 0
  fi

  if [[ $rc -ne 0 ]]; then
    echo "查询 Colab 会话状态失败（退出码 ${rc}）：" >&2
    echo "$status_out" >&2
    exit "$rc"
  fi

  local session_line
  session_line="$(grep -F "[${session}] " <<<"$status_out" | head -n 1 || true)"
  if [[ -n "$session_line" ]]; then
    SESSION_STATE="exists"
    SESSION_HARDWARE="$(sed -nE 's/.*Hardware:[[:space:]]*([^|[:space:]]+).*/\1/p' <<<"$session_line")"
    SESSION_ENDPOINT="$(sed -nE 's/^\[[^]]+\][[:space:]]+([^|[:space:]]+).*/\1/p' <<<"$session_line")"
    return 0
  fi

  echo "无法识别 colab status 输出，已中止以避免误判：" >&2
  echo "$status_out" >&2
  exit 1
}

to_upper() {
  printf '%s' "$1" | tr '[:lower:]' '[:upper:]'
}

# 与 Python `colab_studio.config.load_settings` 对齐的状态目录（优先读取 COLAB_STATE_DIR）
resolve_state_dir() {
  local root_dir="$1"
  local raw="${COLAB_STATE_DIR:-${root_dir}/.state}"
  raw="${raw/#\~/$HOME}"
  STATE_DIR="$raw"
}
