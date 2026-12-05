# Contributing to Colab Studio

欢迎提交 Issue 和 Pull Request。

## 本地开发环境

前置工具：`uv`（Python 3.11+）。

```bash
git clone https://github.com/Li-Evan/colab-studio.git
cd colab-studio
make install
```

## 提交前检查

改动代码后，请确保静态检查和单元测试全部通过：

```bash
make lint   # uv run ruff check .
make test   # uv run pytest -v
```

所有单测均通过 Fake/Stub 运行，不依赖真实 Google Colab 账号，也不会消耗 CCU 额度。

## 新增预设模型

可以直接在 [`models.yaml`](models.yaml) 中追加模型配置，字段需满足 `colab_studio/registry.py` 的校验规则（包括 `key`、`capability`、`runtime`、`recommended_gpu`、`min_vram_gb`、`disk_gb`）。涉及自定义执行代码的模型仓库默认关闭 `trust_remote_code`，如需开启请锁定明确的 `revision`。

## 安全与隐私要求

- 请勿提交 `.env`、`.state/`、`outputs/`、任何 OAuth 凭据、SSH 私钥或 HuggingFace Token。
- 文档和示例命令中不要包含本机绝对路径或个人账号信息。
- 修改后端子进程、SSH 隧道或停机核验逻辑时，请补充对应回归测试，确保异常退出不会遗留后台计费实例。
