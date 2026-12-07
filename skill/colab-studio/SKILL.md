---
name: colab-studio
description: "Google AI Ultra / Colab 标准化工作站操作技能。当用户要在 Google Colab 上开机、挂载 Google Drive、下载/部署开源大模型（对话/生图/生视频）、通过本地隧道调用模型，或在 Colab GPU 上用数据微调 LoRA（llm_lora / image_lora）并管理 CCU 计费时激活此技能。"
---

# Colab Studio 操作规范（面向 Codex / Claude Code / Antigravity）

本技能对应工作站命令行 **`cws`**（若尚未全局安装，请在工作站仓库目录下使用 `uv run cws`；可用 `COLAB_STUDIO_ROOT` 指定工作目录）。全部命令支持 `--json` 结构化输出，请优先带 `--json` 解析结果。

## 1. 硬件选卡与防烧钱守则

| 硬件 | 显存 | 费率 (CCU/h) | 适用场景 | 铁律 |
| :--- | :--- | :--- | :--- | :--- |
| **`CPU`** | 0 GB | **~0.08** | 模型下载到 Google Drive、数据集上传与预处理 | **严禁开着 ≥5 CCU/h 的高价卡（A100/G4/H100）去从头下载大模型或传数据集**，必须先走 `cws model download` / `cws train dataset-upload`（默认低耗 CPU 机，约 `0.08 CCU/h`）。 |
| **`T4`** | 15 GB | 1.19 | 4-bit 轻量小模型（≤8B）验证 | 仅限轻量任务。 |
| **`L4`** | 22.5 GB | 1.71 | 生图（AuraFlow/Flux/SDXL）、7B-14B 对话、轻量视频（Wan 1.3B/LTX）、7B-14B QLoRA 微调 | 日常性价比首选；严禁开 G4 跑 L4 能轻松跑的小模型。 |
| **`A100`** | 40 GB | 8.71 | 中大型模型推理与 LoRA 训练 | 显存超过 40GB 时直接上 G4。 |
| **`G4`** | 96 GB | 10.05 | 32B-70B 满血对话、14B 视频生成、大显存微调 | 96GB Blackwell，多数重型场景直接替代 A100/H100。 |
| **`H100`** | 80 GB | 18.05 | 仅限明确要求 H100 时使用 | 常规场景一律优先选 G4。 |

其他三条硬规则：
1. **严禁直接从 FUSE 挂载的 Google Drive 加载百 GB 模型**：`cws model deploy` 与 `cws train start` 已内置将权重从 Drive 按 SHA-256 校验并发拷贝到机器本地 NVMe（`/content/workstation/`）再加载的逻辑，不要绕过它。
2. **所有长耗时推理/训练必须后台化 + 保活**：`cws tunnel start` 与 `cws train start` 均会自动挂载 10 分钟 Jupyter 内核心跳防空闲回收；训练每轮保存都会自动把 Checkpoint 同步回 Google Drive。
3. **任务结束必须停机核验账单**：每次完成交互或训练后，必须询问用户是否保留机器；确认释放时执行 `cws machine stop -s <session> --json`，并把返回结果中的 `billing.report_text` 如实输出给用户，逐项核对 `endpoint_verified_gone`、剩余活跃实例数和账户实时消耗速率（若费率显示「未知」，提醒用户手动执行 `colab usage` 复核）。

## 2. 环境自检（首次或报错时先跑）

```bash
cws doctor --json
cws usage --json
```

如果 `doctor` 返回 `ready: false`，只告诉用户需要执行的安装或授权命令（首次 Google Drive OAuth 授权 `colab drive consent` 必须由用户本人在浏览器亲自完成，Agent 不可代点）。

## 3. 模型准备阶段（Download → Deploy）

```bash
# 查看可用模型清单（可按 chat / image / video 过滤）
cws model list --json

# 扫描 Google Drive 已缓存的模型、数据集和 LoRA 产物
cws model cache --auto-start-cpu --json

# 如需新增自定义 HuggingFace 模型（如模型仓库包含自定义执行代码，才显式加 --trust-remote-code 并用 --revision 锁定版本）
cws model add my-model \
  --repo owner/repo \
  --capability chat \
  --runtime transformers \
  --gpu L4 --min-vram 16 --disk-gb 15 --json

# 第一步：用低耗 CPU (~0.08 CCU/h) 预下载模型到 Google Drive（下载完自动释放 CPU 机）
cws model download qwen2.5-7b --json

# 第二步：校验选卡并部署到 GPU（自动挂 Drive -> 拷 NVMe -> 启动 runner -> 建本地隧道并核对 instance_id）
cws model gpu-check qwen2.5-7b --gpu L4 --json
cws model deploy qwen2.5-7b --gpu L4 --json
```

## 4. 模型使用阶段（Chat / Image / Video）

```bash
# 检查远端模型是否加载完毕（status == "ready"）
cws use health --json

# 文字 / 多模态对话（如模型支持视觉可加 --image ./pic.png）
cws use chat "总结一下这份配置的核心参数" --json

# 生图（未显式传参时自动沿用 models.yaml 中该模型的推荐步数和 CFG）
cws use image "score_9, a red fox in neon rain" --json

# 生视频（自动落本地 outputs/videos/ 与 outputs/video_history.jsonl）
cws use video "A drone flying smoothly over snow mountains at sunrise" --json
```

## 5. LoRA 微调标准流程（Agent 主导）

面向你协助用户准备数据、迭代超参和验收微调效果的标准流程：

1. **先在本地 0 CCU 校验数据格式与模型支持**：
   - 仅 `supports_lora_training: true` 的模型支持微调：`llm_lora` 适用纯文本 `chat` 模型（JSONL 每行含 `messages`、`instruction`+`output` 或 `text`）；`image_lora` 当前适用 `diffusers_sdxl` 底座（图片目录配同名 `.txt` 描述）。
2. **用低耗 CPU (~0.08 CCU/h) 上传数据集到 Google Drive**：
   ```bash
   cws train dataset-upload ./data/train.jsonl --name my-sft-v1 --json
   ```
3. **确保底座模型已缓存（大体积模型先用低耗 CPU 预下载）并提交后台训练**：
   ```bash
   cws train start \
     --model qwen2.5-7b \
     --dataset my-sft-v1 \
     --type llm_lora \
     --gpu L4 \
     --epochs 2 \
     --lora-r 16 \
     --lora-alpha 32 \
     --json
   ```
4. **轮询状态与查看日志**（切勿使用阻塞死循环，按需间隔查询）：
   ```bash
   cws train status <job_id> --json
   cws train logs <job_id> --lines 60
   ```
5. **验收并回流到模型库**：
   - 当 `status == "completed"` 且 `adapter_drive_path` 同步成功后：
     ```bash
     cws train register-lora <job_id> --key qwen2.5-7b-sft-v1 --json
     cws model deploy qwen2.5-7b-sft-v1 --gpu L4 --json
     ```
6. **停机与强制计费核验**：
   ```bash
   cws machine stop -s <session> --json
   ```
   输出完整的 `billing.report_text`，确认实例已释放、速率归零。
