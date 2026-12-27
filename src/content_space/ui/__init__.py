"""Dual-mode UI bundle loader for Content Space (Antigravity MCP App + Standalone Web Panel)."""

from __future__ import annotations

import os
from pathlib import Path

APP_RESOURCE_URI = "ui://content-space/app.html"
APP_MIME_TYPE = "text/html;profile=mcp-app"

_DEFAULT_HTML_PATH = Path(__file__).resolve().parent / "app.html"


def get_app_html() -> str:
    """Return the self-contained UTF-8 HTML document for Content Space UI.

    Supports ``CONTENT_SPACE_UI_HTML`` environment variable override (either an
    alternate file path on disk for live dev hot-reload, or raw HTML markup).
    """
    override = os.environ.get("CONTENT_SPACE_UI_HTML", "").lstrip("\ufeff").strip()
    if override:
        if override.startswith("<"):
            return override
        override_path = Path(override).expanduser()
        return override_path.read_text(encoding="utf-8")
    return _DEFAULT_HTML_PATH.read_text(encoding="utf-8")


__all__ = [
    "APP_MIME_TYPE",
    "APP_RESOURCE_URI",
    "get_app_html",
]
