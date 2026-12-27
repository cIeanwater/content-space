"""Unit tests for the self-contained dual-mode UI bundle (MCP App + Standalone Web)."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from content_space.contracts import (
    AutonomyLevel,
    ConnectorMode,
    Modality,
    PlatformId,
    TaskCapability,
    VideoTier,
)
from content_space.ui import APP_MIME_TYPE, APP_RESOURCE_URI, get_app_html


REQUIRED_TOOLS = (
    "cs_get_dashboard",
    "cs_estimate_cost",
    "cs_adapt_content",
    "cs_publish_artifact",
    "cs_triage_comment",
    "cs_decide_reply",
    "cs_update_persona",
    "cs_update_routes",
    "cs_register_mcp_bridge",
)

REQUIRED_SEP1865_METHODS = (
    "ui/initialize",
    "ui/notifications/initialized",
    "ui/notifications/tool-input",
    "ui/notifications/tool-result",
    "ui/notifications/host-context-changed",
    "tools/call",
    "ui/message",
    "ui/update-model-context",
    "ui/open-link",
)

COST_EFFICIENT_MODELS = (
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-helium",
    "gpt-4o-mini",
    "deepseek-chat",
)


class _StrictBundleParser(HTMLParser):
    """Inspect HTML tags to enforce zero external resource dependencies."""

    def __init__(self) -> None:
        super().__init__()
        self.external_tags: list[tuple[str, dict[str, str | None]]] = []
        self.script_blocks: int = 0
        self.style_blocks: int = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        lower_tag = tag.lower()
        if lower_tag == "script":
            self.script_blocks += 1
            if "src" in attr_map:
                self.external_tags.append((lower_tag, attr_map))
        elif lower_tag == "style":
            self.style_blocks += 1
        elif lower_tag in {"link", "img", "audio", "video", "iframe"}:
            for url_attr in ("href", "src"):
                val = (attr_map.get(url_attr) or "").strip()
                if re.match(r"^(https?:)?//", val, flags=re.IGNORECASE):
                    self.external_tags.append((lower_tag, attr_map))


def test_resource_constants_and_bundle_size() -> None:
    assert APP_RESOURCE_URI == "ui://content-space/app.html"
    assert APP_MIME_TYPE == "text/html;profile=mcp-app"

    html = get_app_html()
    assert isinstance(html, str)
    assert len(html) > 5_000
    encoded = html.encode("utf-8")
    assert len(encoded) < 1_000_000, "UI bundle must stay under 1 MB"
    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert "</html>" in html


def test_env_var_override_hot_reload(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_file = tmp_path / "override_ui.html"
    custom_file.write_text("<!DOCTYPE html><html><body>override-from-file</body></html>", encoding="utf-8")

    monkeypatch.setenv("CONTENT_SPACE_UI_HTML", str(custom_file))
    assert "override-from-file" in get_app_html()

    monkeypatch.setenv("CONTENT_SPACE_UI_HTML", "<!DOCTYPE html><html><body>inline-override</body></html>")
    assert "inline-override" in get_app_html()


def test_strict_csp_zero_external_dependencies_and_zero_secrets() -> None:
    html = get_app_html()

    # Regex checks for external script/link/CSS imports
    assert not re.search(r"<script\b[^>]*\bsrc\s*=", html, flags=re.IGNORECASE)
    assert not re.search(r"<link\b[^>]*\bhref\s*=\s*['\"]?(?:https?:)?//", html, flags=re.IGNORECASE)
    assert not re.search(r"@import\s+url\(", html, flags=re.IGNORECASE)

    # Structural DOM tag check
    parser = _StrictBundleParser()
    parser.feed(html)
    assert parser.external_tags == []
    assert parser.style_blocks >= 1
    assert parser.script_blocks >= 1

    # Zero hardcoded credential patterns
    assert "GEMINI_API_KEY" not in html
    assert "OPENAI_API_KEY" not in html
    assert not re.search(r"AIza[0-9A-Za-z_-]{20,}", html)
    assert not re.search(r"sk-[0-9A-Za-z]{20,}", html)


def test_dual_bridge_sep1865_and_rest_fallback() -> None:
    html = get_app_html()

    for rpc_method in REQUIRED_SEP1865_METHODS:
        assert rpc_method in html, f"Missing SEP-1865 method: {rpc_method}"

    assert "2026-01-26" in html
    assert "/api/bootstrap" in html
    assert "/api/tools/" in html
    assert "/api/media" in html

    # Verify listener registration appears before ui/initialize invocation in init()
    init_pos = html.index("init: function ()")
    listener_pos = html.index('window.addEventListener("message"', init_pos)
    try_mcp_pos = html.index("self.tryInitializeMcpApp()", init_pos)
    assert listener_pos < try_mcp_pos


def test_all_nine_tools_and_domain_contracts_referenced() -> None:
    html = get_app_html()

    for tool_name in REQUIRED_TOOLS:
        assert tool_name in html, f"Missing backend tool contract: {tool_name}"

    for platform in PlatformId:
        assert platform.value in html, f"Missing PlatformId: {platform.value}"

    for capability in TaskCapability:
        assert capability.value in html, f"Missing TaskCapability: {capability.value}"
        assert capability.name in html, f"Missing TaskCapability badge: {capability.name}"

    for tier in VideoTier:
        assert tier.value in html, f"Missing VideoTier: {tier.value}"

    for autonomy in AutonomyLevel:
        assert autonomy.value in html, f"Missing AutonomyLevel: {autonomy.value}"
        assert autonomy.name in html, f"Missing AutonomyLevel code: {autonomy.name}"

    for modality in Modality:
        assert modality.value in html, f"Missing Modality: {modality.value}"

    for mode in ConnectorMode:
        assert mode.value in html, f"Missing ConnectorMode: {mode.value}"


def test_cost_efficient_models_and_preset_present() -> None:
    html = get_app_html()
    for model_name in COST_EFFICIENT_MODELS:
        assert model_name in html, f"Missing cost-efficient model option: {model_name}"
    assert "省钱高性价比预设 (Hydrogen + Flash-Lite)" in html


def test_pydantic_contract_field_names_referenced() -> None:
    html = get_app_html()
    expected_fields = (
        # CanonicalContentIR
        "core_thesis",
        "raw_text",
        "source_modality",
        "estimated_seconds",
        # AdaptedArtifact & PublishResult
        "subtitle_or_hook",
        "body_text",
        "rendered_html",
        "thread_items",
        "show_notes",
        "validation_passed",
        "validation_warnings",
        "connector_mode",
        "publish_status",
        "external_url_or_path",
        "actual_cost_usd",
        "destination",
        "manual_next_steps",
        # CostEstimateReport & ModelRouteConfig
        "total_estimated_cost_usd",
        "budget_threshold_usd",
        "requires_user_approval",
        "approval_reason",
        "estimated_cost_usd",
        "fallback_model",
        "max_cost_usd",
        # PlatformPersona & ReplyDraft
        "audience_profile",
        "tone_keywords",
        "style_instructions",
        "autonomy_level",
        "sentiment_score",
        "risk_score",
        "triage_reason",
        "should_notify_creator",
        "suggested_reply",
        "alternative_reply",
        # AccountMetrics & PlatformSpec
        "account_name",
        "account_handle",
        "followers",
        "followers_delta_7d",
        "total_views_30d",
        "total_likes_30d",
        "total_comments_30d",
        "pending_replies_count",
        "top_recent_post",
        "external_mcp_server",
        "preview_data_url",
    )
    for field_name in expected_fields:
        assert field_name in html, f"Missing Pydantic contract field in UI: {field_name}"


def test_five_workspaces_and_keyboard_shortcuts_present() -> None:
    html = get_app_html()
    for ws_id in ("ws-showcase", "ws-create", "ws-analytics", "ws-inbox", "ws-models"):
        assert f'id="{ws_id}"' in html
    for idx in range(1, 6):
        assert f"Alt+{idx}" in html

