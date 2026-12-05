"""Backward-compatible FastAPI entrypoint for Colab Studio (`uvicorn app:app`)."""

from __future__ import annotations

import os

from colab_studio.web import create_app
from colab_studio.web import resolve_remote_url as _resolve_remote_url

__all__ = ["_resolve_remote_url", "app", "create_app"]

app = create_app()


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("LOCAL_HOST", "127.0.0.1")
    port = int(os.getenv("LOCAL_PORT", "3000"))
    uvicorn.run("app:app", host=host, port=port, reload=False)
