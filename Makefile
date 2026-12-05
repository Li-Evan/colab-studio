.PHONY: install install-cli install-ext doctor usage up tunnel web logs status stop skill-link test lint

install:
	uv sync

install-cli:
	uv tool install --with socksio google-colab-cli

install-ext:
	curl -fsSL https://raw.githubusercontent.com/deluxebear/colab-ext/main/install.sh | sh
	colab ext doctor

doctor:
	uv run cws doctor

usage:
	colab usage

# 兼容原有单模型快捷流程（scripts/common.sh 保证环境变量和命令行参数优先于 .env）
up:
	bash scripts/colab_up.sh

tunnel:
	bash scripts/tunnel.sh

web:
	uv run python app.py

logs:
	bash -c 'source scripts/common.sh && load_env_defaults .env && echo "!tail -n 80 /content/server.log" | colab exec -s "$${COLAB_SESSION:-pony-v7}"'

status:
	bash -c 'source scripts/common.sh && load_env_defaults .env && colab status -s "$${COLAB_SESSION:-pony-v7}"'

stop:
	bash scripts/colab_stop.sh

# 将仓库自带的 Agent Skill 软链到全局技能目录（Codex / Claude Code / Antigravity 自动识别）
skill-link:
	mkdir -p "$(HOME)/.agents/skills"
	ln -sfn "$(CURDIR)/skill/colab-studio" "$(HOME)/.agents/skills/colab-studio"
	@echo "已链接 Skill -> $(HOME)/.agents/skills/colab-studio"

test:
	uv run pytest -v

lint:
	uv run ruff check .
