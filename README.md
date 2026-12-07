# Colab Studio

[![CI](https://github.com/Li-Evan/colab-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/Li-Evan/colab-studio/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **A local-first control plane (Web UI + CLI + AI Agent Skill) that turns Google Colab / AI Ultra compute units into a reusable GPU workstation for LLM chat, image/video generation, and LoRA fine-tuning.**

Colab Studio 把 Google Colab 的机器开停、Google Drive 免浏览器静默挂载、模型预下载与部署、对话/生图/生视频交互，以及 LoRA 微调收进同一套本地 Python 引擎，同时提供**本地 Web 控制台**、**统一命令行（`cws`）**和**面向 Codex / Claude Code / Antigravity 的 Agent Skill**。

所有生成作品（图片、视频、对话历史）与配置保存在本机；大体积模型权重、训练数据和 LoRA Checkpoint 持久化在你的 Google Drive 中，Colab 机器随时关机回收也不丢数据。

---

## 解决什么问题

- **防止高价 GPU 空转烧额度**：内置低耗 CPU（约 `0.08 CCU/h`，比 GPU 省 90%+ 算力）预下载管线，先把 15GB～65GB 模型从 HuggingFace 拉进 Google Drive，开 GPU 时再从内网并发拷贝到机器本地 NVMe SSD（避开 FUSE 限速），同时在网页和 CLI 层自带显存与费率拦截提醒。
- **关机必核验，拒绝幽灵扣费**：停机自动断开本地隧道、释放远端会话、反复核查实例已消失，并输出运行时长、估算消耗 CCU 与剩余余额；建机异常失败时也会校验 endpoint 再回收。
- **开箱即用的多模态推理与训练**：一套远端服务支持文本/视觉对话（Transformers / vLLM / llama.cpp）、生图（AuraFlow / FLUX / SDXL，含 T4 硬件 FP16 与 GGUF 量化适配）、文生视频（Wan2.1 / LTX-Video），以及后台 `llm_lora` / `image_lora` 训练并一键回流模型库。
- **弹窗式一次性 Google Drive 授权**：内置弹窗引导，点击「一键授权 Google Drive」直接弹出 Google 登录小窗，授权完成后自动检测并关闭，后续全部静默挂载。

## 架构概览

```text
本地机器（Web http://127.0.0.1:3000  /  CLI `cws ... --json`  /  Agent via SKILL.md）
   │
   ├── 机器与存储层：google-colab-cli + colab-ext（静默挂 Drive）+ CCU 计费打点 + 关机核验
   ├── 隧道与保活层：SSH 加密端口转发（127.0.0.1:8000）+ 10 分钟 Jupyter 内核心跳防休眠
   │
   ▼
Google Colab 云端实例
   ├── 低耗 CPU 机 (~0.08 CCU/h) ──> HuggingFace 下载模型 / 上传数据集 -> Google Drive 持久化仓库
   └── GPU 机（T4/L4/A100/G4/H100）──> SHA-256 校验并发拷至本地 NVMe SSD
                                         ├── remote/runner.py  （统一对话 / 视觉 / 生图 / 生视频服务）
                                         └── remote/trainer.py （后台 nohup LoRA 训练 + 自动回存 Drive）
```

## 硬件档位与选卡参考

| 硬件 | 显存 | 参考费率 (CCU/h) | 适用场景 |
| :--- | :--- | :--- | :--- |
| **CPU** | 0 GB | **~0.08** | 模型预下载到 Google Drive、数据集上传与缓存扫描 |
| **T4** | 15 GB | 1.19 | 4-bit 轻量对话（7B）、GGUF 量化生图与低成本验证 |
| **L4** | 22.5 GB | 1.71 | 日常主力：常规生图、7B–14B 对话、轻量视频与 QLoRA 微调 |
| **A100** | 40 GB | 8.71 | 中大型模型推理与 LoRA 训练 |
| **G4** | 96 GB | 10.05 | 32B–70B 满血对话、14B 视频生成与大显存微调 |
| **H100** | 80 GB | 18.05 | 极限算力档位（多数重型场景优先选 G4 更省额度） |

## 快速开始

### 前置要求

- macOS 或 Linux，Python 3.11+，已安装 [`uv`](https://docs.astral.sh/uv/) 和 OpenSSH
- 一对 ED25519 或 ECDSA SSH 密钥（Colab 拒绝 RSA 密钥；如未生成可运行 `ssh-keygen -t ed25519`）
- Google Colab 账号（推荐 Colab Pro+ / Google AI Ultra 以获取充足 CCU 与 Google Drive 空间）

### 1. 安装依赖与工具链

```bash
git clone https://github.com/Li-Evan/colab-studio.git
cd colab-studio

make install       # 安装本地 Python 依赖并注册 `cws` 命令
make install-cli   # 安装 google-colab-cli（带 socksio 代理兼容）
make install-ext   # 安装 colab-ext（Google Drive 静默挂载扩展，可选）
make skill-link    # 可选：把 skill/colab-studio 软链到 ~/.agents/skills/ 供 AI Agent 使用
```

### 2. 完成首次登录与授权

先登录 Colab 账号（如果本机开了代理，保持 `localhost,127.0.0.1` 直连）：

```bash
no_proxy="localhost,127.0.0.1" colab usage
uv run cws doctor
```

如需使用 Google Drive 缓存模型或保存 LoRA 产物，可以在启动 Web 控制台后点击顶部的 **「一键授权 Google Drive」** 弹窗完成一次性授权，也可以在终端执行：

```bash
no_proxy="localhost,127.0.0.1" colab drive consent
```

> 不授权 Google Drive 也能正常使用：在网页取消勾选「启动时自动挂载 Google Drive」或部署时的 Drive 缓存，即可直接从 HuggingFace 拉模型运行。

### 3. 启动本地 Web 控制台

```bash
make web
# 或 uv run cws web
```

浏览器打开 `http://127.0.0.1:3000`，包含三个工作区：

1. **机器与模型**：开关 CPU/GPU 会话、管理本地 SSH 隧道、弹窗授权 Drive、直连网盘 API 扫描缓存、添加自定义模型、一键低耗 CPU 预下载到 Drive、一键部署到 GPU 并查看实时日志。
2. **模型使用**：自动匹配远端模型能力，直接进行**对话（支持 VLM 传图）/ 生图 / 生视频**，历史记录和作品自动保存到本地 `outputs/` 目录。
3. **LoRA 训练**：提交 `llm_lora` / `image_lora` 后台训练任务、查看步数/Loss/远端日志，训练完成后一键「注册 LoRA」回流到模型库测试。

## 统一 CLI（`cws`）

所有子命令都支持 `--json` 结构化输出，方便脚本和 AI Agent 调用。

### 模型准备

```bash
uv run cws doctor --json                     # 本机环境体检
uv run cws usage --json                      # 查询 CCU 余额与消耗速率
uv run cws model list                        # 查看 models.yaml 模型清单
uv run cws model download qwen2.5-7b         # 用低耗 CPU (~0.08 CCU/h) 预下载到 Google Drive（下完自动关机）
uv run cws model deploy qwen2.5-7b --gpu L4  # 开 L4 -> 拷本地 NVMe -> 启 runner -> 建隧道并保活
```

新增自定义 HuggingFace 模型可直接编辑 [`models.yaml`](models.yaml) 或执行：

```bash
uv run cws model add qwen3-8b \
  --repo Qwen/Qwen3-8B \
  --capability chat \
  --runtime transformers \
  --gpu L4 --min-vram 16 --disk-gb 15
```

### 模型推理

```bash
uv run cws use health
uv run cws use chat "用三句话解释 LoRA 微调"
uv run cws use image "a red fox in neon rain, cinematic lighting" --width 1024 --height 1024
uv run cws use video "A drone flying smoothly over snow mountains at sunrise" --frames 49 --fps 16
```

### LoRA 微调与回流

```bash
# 1) 用低耗 CPU (~0.08 CCU/h) 上传本地 JSONL 或图片目录到 Drive
uv run cws train dataset-upload ./my_sft.jsonl --name my-sft-v1 --json

# 2) 启动后台训练（Checkpoint 与最终权重自动回存 Drive）
uv run cws train start --model qwen2.5-7b --dataset my-sft-v1 --type llm_lora --gpu L4 --epochs 2 --json

# 3) 查看进度与日志
uv run cws train status <job_id> --json
uv run cws train logs <job_id>

# 4) 训完注册进模型库并直接部署验收
uv run cws train register-lora <job_id> --key qwen2.5-7b-my-lora --json
uv run cws model deploy qwen2.5-7b-my-lora --gpu L4
```

### 关机并核验账单

```bash
uv run cws machine stop -s <session>
```

会依次停止关联隧道、释放远端会话、核验活跃列表不再包含目标实例，并打印运行时长、估算消耗 CCU 与账户剩余额度。

## AI Agent Skill

仓库在 [`skill/colab-studio/SKILL.md`](skill/colab-studio/SKILL.md) 提供了一套精简的 Agent 操作规范，覆盖选卡防烧钱守则、`cws --json` 全链路命令和强制停机账单核验。执行 `make skill-link` 即可链接到 `~/.agents/skills/colab-studio` 供 Codex / Claude Code / Antigravity 自动识别。

## 环境变量与代理配置

按需复制 [`.env.example`](.env.example) 为 `.env` 自定义默认会话名、显卡档位、本地端口和超时时间（`.env` 已在 `.gitignore` 中排除）。

- 如果本机运行了 Clash / Surge 等代理，程序调用 `colab` 子进程与本地 `127.0.0.1` 隧道时会自动绕过回环地址代理，避免本地连接被拦截。
- 如需拉取 HuggingFace 受限模型，可在 `.env` 中设置 `HF_TOKEN`；所有任务日志与报错输出都会自动对 Token 脱敏。

## 目录结构

```text
colab-studio/
├── app.py                     # FastAPI Web 入口（uvicorn app:app）
├── models.yaml                # 预设与自定义模型注册表
├── colab_studio/              # 本地控制面核心包（CLI / Web API / 隧道 / 计费 / 训练管理）
├── remote/                    # 上传到 Colab 执行的远端服务（统一推理 / LoRA 训练 / Drive 同步）
├── static/index.html          # 单文件零构建本地 Web 控制台
├── scripts/                   # 兼容旧版的单模型快捷 Shell 脚本（make up/tunnel/stop）
├── skill/colab-studio/        # 供 AI Agent 使用的标准化 Skill
└── tests/                     # 单元与回归测试套件（不消耗真实算力）
```

## 开发与测试

```bash
make lint   # 代码风格检查（ruff）
make test   # 运行完整测试套件（pytest）
```

更多说明见 [`CONTRIBUTING.md`](CONTRIBUTING.md)。

## 免责声明与开源协议

- 本项目为第三方开源工具，与 Google 无官方隶属关系。使用时请遵守 Google Colab 与各模型仓库的服务条款及许可协议。
- 本项目基于 [MIT License](LICENSE) 开源。
