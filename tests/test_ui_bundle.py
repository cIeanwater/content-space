"""Unit tests for the Minimalist AI Creator Studio dual-mode UI bundle (MCP App + Standalone Web)."""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
import re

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
    "cs_sync_live_updates",
    "cs_curate_valuable_feedback",
    "cs_send_direct_reply",
    "cs_get_platform_feed",
    "cs_polish_content",
    "cs_stage_media",
    "cs_refine_artifact",
    "cs_export_zip",
    "cs_ping_model",
    "cs_launch_platform_studio",
)

REQUIRED_SEP1865_METHODS = (
    "ui/initialize",
    "ui/notifications/initialized",
    "ui/notifications/tool-input",
    "ui/notifications/tool-result",
    "ui/notifications/host-context-changed",
    "ui/resource-teardown",
    "tools/call",
    "ui/message",
    "ui/update-model-context",
    "ui/open-link",
)

ANTIGRAVITY_MODELS = (
    ("Hydrogen", "gemini-4-hydrogen"),
    ("Helium", "gemini-helium"),
    ("Neon", "gemini-4-neon"),
    ("Carbon", "gemini-4-carbon"),
)


class _StrictBundleParser(HTMLParser):
    """Inspect HTML tags to enforce zero external resource dependencies."""

    def __init__(self) -> None:
        super().__init__()
        self.external_tags: list[tuple[str, dict[str, str | None]]] = []
        self.script_blocks: int = 0
        self.style_blocks: int = 0
        self.iframe_blocks: int = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        lower_tag = tag.lower()
        if lower_tag == "iframe":
            self.iframe_blocks += 1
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


def _extract_inline_js(html: str) -> str:
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S | re.I)
    assert len(scripts) == 1, "Expected exactly one inline <script> block"
    return scripts[0]


def _extract_call_tool_windows(js: str, tool_name: str, span: int = 460) -> str:
    matches = [m.start() for m in re.finditer(rf'callTool\(\s*"{re.escape(tool_name)}"', js)]
    assert matches, f"No bridge.callTool invocation found for {tool_name}"
    return "\n".join(js[pos : pos + span] for pos in matches)


def _extract_js_function_body(js: str, fn_name: str) -> str:
    """Extract the full source slice of a named JS function using balanced-brace scanning."""
    match = re.search(rf"\b(?:async\s+)?function\s+{re.escape(fn_name)}\s*\(", js)
    assert match, f"JS function not found: {fn_name}"
    start = match.start()
    brace_start = js.index("{", match.end())
    depth = 0
    i = brace_start
    n = len(js)
    while i < n:
        ch = js[i]
        if ch in ("'", '"', "`"):
            quote = ch
            i += 1
            while i < n and js[i] != quote:
                if js[i] == "\\":
                    i += 2
                    continue
                i += 1
            i += 1
            continue
        if ch == "/" and i + 1 < n and js[i + 1] == "/":
            i += 2
            while i < n and js[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and js[i + 1] == "*":
            i += 2
            while i + 1 < n and not (js[i] == "*" and js[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return js[start : i + 1]
        i += 1
    raise AssertionError(f"Unclosed braces in JS function: {fn_name}")


def test_resource_constants_and_bundle_size() -> None:
    assert APP_RESOURCE_URI == "ui://content-space/app.html"
    assert APP_MIME_TYPE == "text/html;profile=mcp-app"

    html = get_app_html()
    assert isinstance(html, str)
    assert len(html) > 5_000
    encoded = html.encode("utf-8")
    assert len(encoded) < 1_000_000, "UI bundle must stay under 1 MB"
    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert "Content Space" in html
    assert "</html>" in html


def test_env_var_override_hot_reload(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_file = tmp_path / "override_ui.html"
    custom_file.write_text("<!DOCTYPE html><html><body>override-from-file</body></html>", encoding="utf-8")

    monkeypatch.setenv("CONTENT_SPACE_UI_HTML", str(custom_file))
    assert "override-from-file" in get_app_html()

    monkeypatch.setenv("CONTENT_SPACE_UI_HTML", "<!DOCTYPE html><html><body>inline-override</body></html>")
    assert "inline-override" in get_app_html()

    monkeypatch.setenv("CONTENT_SPACE_UI_HTML", "\ufeff<!DOCTYPE html><html><body>bom-inline-override</body></html>")
    assert "bom-inline-override" in get_app_html()


def test_strict_csp_zero_external_dependencies_and_zero_secrets() -> None:
    html = get_app_html()

    assert not re.search(r"<script\b[^>]*\bsrc\s*=", html, flags=re.IGNORECASE)
    assert not re.search(r"<link\b[^>]*\bhref\s*=\s*['\"]?(?:https?:)?//", html, flags=re.IGNORECASE)
    assert not re.search(r"@import\s+url\(", html, flags=re.IGNORECASE)

    parser = _StrictBundleParser()
    parser.feed(html)
    assert parser.external_tags == []
    assert parser.style_blocks == 1
    assert parser.script_blocks == 1
    assert parser.iframe_blocks == 0, "Must never embed external platforms in broken X-Frame-Options iframes"

    assert "GEMINI_API_KEY" not in html
    assert "OPENAI_API_KEY" not in html
    assert not re.search(r"AIza[0-9A-Za-z_-]{20,}", html)
    assert not re.search(r"sk-[0-9A-Za-z]{20,}", html)


def test_dual_bridge_sep1865_and_rest_endpoints() -> None:
    html = get_app_html()

    for rpc_method in REQUIRED_SEP1865_METHODS:
        assert rpc_method in html, f"Missing SEP-1865 method: {rpc_method}"

    assert "2026-01-26" in html
    assert "/api/bootstrap" in html
    assert "/api/tools/" in html
    assert "/api/upload" in html
    assert "/api/media" in html

    init_pos = html.index("init: function ()")
    listener_pos = html.index('window.addEventListener("message"', init_pos)
    try_mcp_pos = html.index("self.tryInitializeMcpApp()", init_pos)
    assert listener_pos < try_mcp_pos


def test_minimalist_four_tab_ia_visual_craft_and_complete_jargon_elimination() -> None:
    """Verify clean 4-pill IA (创作与分发 / 平台直达 / 评论与数据 / 模型设置), frosted glass & spring tokens, and zero clutter."""
    html = get_app_html()

    # Frosted glass topbar, spring curve & calm shimmer skeleton
    assert "backdrop-filter: blur(16px)" in html
    assert "cubic-bezier(0.22, 1, 0.36, 1)" in html
    assert "@keyframes calmShimmer" in html
    assert '[data-theme="dark"]' in html

    # Exactly 4 top-level workspaces & navigation tabs
    for ws_id in ("ws-studio", "ws-portal", "ws-engage", "ws-settings"):
        assert f'id="{ws_id}"' in html

    nav_block_match = re.search(r'<nav\s+class="nav-pills"[^>]*>(.*?)</nav>', html, flags=re.S | re.I)
    assert nav_block_match, "Missing .nav-pills top navigation"
    nav_tabs = re.findall(r'data-tab="([a-z]+)"', nav_block_match.group(1))
    assert nav_tabs == ["studio", "portal", "engage", "settings"]
    for label in ("创作与分发", "平台直达", "评论与数据", "模型设置"):
        assert label in nav_block_match.group(1)

    # Subtle History picker popover instead of permanent left sidebar
    assert "最近创作" in html
    assert 'id="history-popover"' in html
    assert 'data-action="toggle-history-popover"' in html

    # Verify old 5-tab complexity and developer jargon are completely removed
    forbidden_clutter = (
        "ws-showcase",
        "八端展示器",
        "跨模态创作台",
        "全域账户数据",
        "模型与预算",
        "Content IR",
        "L0 分镜",
        "L1 动态",
        "L2 Gemini",
        "deterministic-cross-modal-v1",
        "GRADED_APPROVAL",
        "MANUAL_ONLY",
        "AUTO_SAFE",
        "$0.000",
        "Alt+1",
        "Alt+2",
        "Alt+3",
        "Alt+4",
        "Alt+5",
    )
    for token in forbidden_clutter:
        assert token not in html, f"Found developer clutter token that must be eliminated: {token}"


def test_all_nineteen_tools_and_domain_contracts_wired() -> None:
    html = get_app_html()
    js = _extract_inline_js(html)
    assert len(REQUIRED_TOOLS) == 19

    for tool_name in REQUIRED_TOOLS:
        assert f'"{tool_name}"' in js, f"Missing backend tool invocation/reference: {tool_name}"

    for platform in PlatformId:
        assert platform.value in js, f"Missing PlatformId: {platform.value}"

    for capability in TaskCapability:
        assert capability.value in js, f"Missing TaskCapability: {capability.value}"

    for tier in VideoTier:
        assert tier.value in js, f"Missing VideoTier: {tier.value}"

    for autonomy in AutonomyLevel:
        assert autonomy.value in js, f"Missing AutonomyLevel: {autonomy.value}"

    for modality in (
        Modality.ARTICLE_MARKDOWN,
        Modality.VISUAL_CARDS,
        Modality.VIDEO_LANDSCAPE,
        Modality.VIDEO_SHORT,
    ):
        assert modality.value in js, f"Missing Modality mapping: {modality.value}"

    for mode in (ConnectorMode.OFFICIAL_API, ConnectorMode.EXPORT_BUNDLE, ConnectorMode.EXTERNAL_MCP):
        assert mode.value in js, f"Missing ConnectorMode: {mode.value}"


def test_studio_canvas_media_upload_and_ai_polish_flow() -> None:
    """Verify 3-type creation canvas, /api/upload + cs_stage_media fallback, and cs_polish_content suggestion card."""
    html = get_app_html()
    js = _extract_inline_js(html)

    # 1. Three creation modes: 文字言论 | 图文 | 视频
    for kind, label in (("text", "📝 文字言论"), ("image_text", "🖼️ 图文"), ("video", "🎬 视频")):
        assert f'data-kind="{kind}"' in html
        assert label in html

    assert "输入标题（纯文字言论可留空自动提炼）" in html
    assert 'id="media-dropzone"' in html
    assert 'id="media-file-input"' in html
    assert 'accept="image/*,video/*"' in html
    assert "+ 添加图片或视频" in html
    assert 'id="staged-assets-list"' in html

    # 2. Media upload pipeline: Web POST /api/upload -> MCP cs_stage_media fallback + auto kind switching
    stage_fn = _extract_js_function_body(js, "stageSingleMediaFile")
    assert 'fetch("/api/upload"' in stage_fn
    assert "new FormData()" in stage_fn
    assert 'callTool("cs_stage_media"' in stage_fn
    for arg_key in ("filename", "mime_type", "data_base64", "kind"):
        assert f"{arg_key}:" in stage_fn

    add_asset_fn = _extract_js_function_body(js, "addOrUpdateStagedAsset")
    assert 'state.contentKind = "video"' in add_asset_fn
    assert 'state.contentKind = "image_text"' in add_asset_fn

    # 3. AI Polish styles, action call & suggestion card with adopt / keep / undo
    for style_val, style_label in (
        ("natural", "自然流畅"),
        ("engaging", "网感吸睛"),
        ("professional", "专业精炼"),
        ("expand", "扩写丰富"),
    ):
        assert f'value="{style_val}"' in html
        assert style_label in html

    assert "✨ AI 润色" in html
    polish_fn = _extract_js_function_body(js, "runAiPolish")
    assert 'callTool("cs_polish_content"' in polish_fn
    for key in ("title:", "raw_text:", "content_kind:", "style:", "model:", "thinking_level:", "allow_live_api: true"):
        assert key in polish_fn

    slot_fn = _extract_js_function_body(js, "renderPolishSuggestionSlot")
    assert "✓ 采用润色" in slot_fn
    assert "✕ 保持原稿" in slot_fn
    assert "summary_note" in slot_fn
    assert "polished_title" in slot_fn
    assert "polished_text" in slot_fn
    assert "title_suggestions" in slot_fn
    assert "✦ 备选标题 " in slot_fn
    assert 'data-action="select-polish-title"' in slot_fn
    assert "↺ 撤回润色" in html

    select_title_fn = _extract_js_function_body(js, "selectPolishTitle")
    assert "selected_title" in select_title_fn
    assert 'getElementById("studio-title")' in select_title_fn
    assert 'id="studio-canvas-card"' in html
    assert "setCanvasDragHighlight(" in js


def test_platform_selection_collapsed_tuning_and_adapt_contract() -> None:
    """Verify 8-platform selection, collapsed-by-default format disclosure, and cs_adapt_content source_assets."""
    html = get_app_html()
    js = _extract_inline_js(html)

    assert "分发到哪些平台？" in html
    assert "全选 8 平台" in html
    assert "按内容智能推荐" in html
    assert "🚀 一键生成多平台内容" in html

    # Format disclosure must be collapsed by default (no `open` attribute on #format-tuning-details)
    details_tag = re.search(r'<details[^>]*id="format-tuning-details"[^>]*>', html)
    assert details_tag, "Missing #format-tuning-details disclosure"
    assert "open" not in details_tag.group(0).lower()
    assert "⚙️ 格式与适配微调" in html

    # Human-readable video options mapped to backend VideoTier enums
    assert "自动合成配音动态视频" in js
    assert "仅生成分镜脚本与封面" in js
    assert "AI 生成视频画面" in js
    assert "16:9 横屏" in js and "9:16 竖屏" in js

    adapt_args_fn = _extract_js_function_body(js, "collectStudioAdaptArgs")
    for field in (
        "source_assets: state.stagedAssets.map(sanitizeStagedAssetForBackend)",
        "antigravity_model: getActiveAntigravityModelId()",
        "thinking_level: normalizeThinkingLevel(state.modelModeConfig.thinking_level)",
        "allow_live_api:",
    ):
        assert field in adapt_args_fn


def test_preview_card_wall_detail_modal_and_high_res_media_streaming() -> None:
    """Verify differentiated 8-platform preview wall, 1-click ZIP export, modal AI refine, and /api/media streaming."""
    html = get_app_html()
    js = _extract_inline_js(html)

    assert 'id="studio-previews-section"' in html
    assert 'id="artifact-detail-modal"' in html
    assert "查看详情 →" in js
    assert "← 上一个" in js and "下一个 →" in js
    assert "✏️ 微调文案" in js
    assert "复制内容" in js
    assert "复制富文本 HTML" in js
    assert "导出发布包 / 发布" in js
    assert "复制并直达后台 ↗" in js

    # Differentiated native platform card faces (text/thread-native vs visual/audio/video)
    visual_fn = _extract_js_function_body(js, "resolveCardPreviewVisual")
    assert "preview-face-x" in visual_fn and "串推" in visual_fn
    assert "preview-face-zhihu" in visual_fn and "知乎专栏" in visual_fn
    assert "preview-face-csdn" in visual_fn and "技术博文" in visual_fn
    assert "preview-face-xhs" in visual_fn and "张图卡" in visual_fn
    assert "preview-face-wechat" in visual_fn and "2.35:1 图文" in visual_fn
    assert "preview-face-podcast" in visual_fn and "🔊 播客音频" in visual_fn
    assert "▶ 视频 " in visual_fn

    # One-click all-platform ZIP export button & cs_export_zip + /api/export-zip wiring
    wall_fn = _extract_js_function_body(js, "renderStudioPreviewWall")
    assert "📦 一键打包下载全部素材 (.zip)" in wall_fn
    assert 'data-action="export-all-zip"' in wall_fn
    zip_fn = _extract_js_function_body(js, "runExportAllZip")
    assert 'callTool("cs_export_zip"' in zip_fn
    assert '"/api/export-zip"' in zip_fn
    assert "zip_path" in zip_fn

    # Single-platform AI refinement bar inside #artifact-detail-modal + keyboard guard
    modal_fn = _extract_js_function_body(js, "renderArtifactDetailModal")
    assert "✨ AI 单平台定向微调" in modal_fn
    for chip_label in ("更精炼简短", "更口语亲切", "强化深度干货", "更有互动网感"):
        assert chip_label in modal_fn
    assert "输入微调想法，回车单独重铸当前平台…" in modal_fn
    assert 'id="modal-refine-input"' in modal_fn
    refine_fn = _extract_js_function_body(js, "runRefineArtifact")
    assert 'callTool("cs_refine_artifact"' in refine_fn
    assert "artifact_id:" in refine_fn and "instruction:" in refine_fn and "allow_live_api: true" in refine_fn
    assert 'e.key === "ArrowLeft" || e.key === "ArrowRight"' in js
    assert "!isEditableTarget(e.target)" in js

    # High-res media streaming priority in Web mode + MIME-by-kind data: validation in MCP mode
    resolve_body = _extract_js_function_body(js, "resolveAssetUrl")
    web_media_pos = resolve_body.index('"/api/media?path=" + encodeURIComponent(p)')
    inline_fallback_pos = resolve_body.index("meta.preview_data_url")
    assert web_media_pos < inline_fallback_pos
    assert 'bridge.mode === "web"' in resolve_body[:web_media_pos]
    assert "isDataUrlMatchingKind(" in resolve_body[inline_fallback_pos:]

    cinema_body = _extract_js_function_body(js, "renderCinemaVideoCard")
    assert "<video " in cinema_body
    assert 'poster="' in cinema_body


def test_safari_arc_platform_browser_portal_and_companion_launcher() -> None:
    """Verify Tab 2 (平台直达) Safari/Arc browser dock, co-pilot copy pills, X prefill, and companion window."""
    html = get_app_html()
    js = _extract_inline_js(html)

    portal_fn = _extract_js_function_body(js, "renderPortalWorkspace")
    for dest_label in ("✍️ 创作发布页", "💬 评论后台", "📊 数据中心", "🏠 平台首页"):
        assert dest_label in js
    assert "🌐 打开应用窗口 ↗" in portal_fn
    assert "发稿伴侣工作区" in portal_fn
    for pill_label in ("复制标题", "复制正文 / 富文本 HTML", "复制话题标签", "下载该端素材"):
        assert pill_label in portal_fn
    assert "一键复制文案并打开 " in portal_fn

    url_fn = _extract_js_function_body(js, "resolvePortalTargetUrl")
    assert "https://x.com/intent/tweet?text=" in url_fn

    companion_fn = _extract_js_function_body(js, "openPlatformCompanionWindow")
    assert '"cs_platform_companion"' in companion_fn
    assert '"popup=yes,width=1140,height=860"' in companion_fn
    assert "bridge.openExternalUrl(cleanUrl)" in companion_fn

    launch_fn = _extract_js_function_body(js, "launchPlatformPortalAction")
    assert 'callTool("cs_launch_platform_studio"' in launch_fn


def test_engage_workspace_comments_persona_modal_and_direct_reply() -> None:
    """Verify clean Tab 2 (评论与数据), persona modal, auto-refresh lifecycle, and direct reply receipts."""
    html = get_app_html()
    js = _extract_inline_js(html)

    for label in (
        "🔄 刷新最新动态",
        "✨ AI 精选值得回",
        "全部最新评论",
        "已回复记录",
        "⚙️ 各平台回复人设",
        "更温暖",
        "更专业",
        "更简短",
    ):
        assert label in js

    tone_fn = _extract_js_function_body(js, "buildToneAdjustedReply")
    assert 'tone === "warmer"' in tone_fn
    assert 'tone === "professional"' in tone_fn

    assert 'id="persona-modal"' in html
    assert 'callTool("cs_update_persona"' in js

    direct_reply_block = _extract_call_tool_windows(js, "cs_send_direct_reply", span=340)
    for key in ("reply_id", "comment_id", "platform", "reply_text"):
        assert re.search(rf"\b{key}\s*:", direct_reply_block)

    mode_fn = _extract_js_function_body(js, "classifyDirectReplyMode")
    for mode_name in (
        "official_api",
        "official_api_queued",
        "external_mcp",
        "external_mcp_fallback_local",
        "local_direct_dispatch",
    ):
        assert f'"{mode_name}"' in mode_fn

    # Teardown & visibilitychange timer cleanup
    teardown_body = _extract_js_function_body(js, "pauseAllActiveMedia")
    assert "media.pause()" in teardown_body
    assert 'document.addEventListener("visibilitychange", onDocumentVisibilityChange)' in js
    assert "clearAllSyncTimers()" in js


def test_antigravity_model_and_thinking_level_settings() -> None:
    """Verify Tab 3 (模型设置) Antigravity model cards, thinking intensity selector, and cs_update_routes contract."""
    js = _extract_inline_js(get_app_html())

    assert "✦ 直接使用 Antigravity 模型" in js
    assert "推理思考强度 (Thinking Intensity)" in js
    assert "🔌 自定义外部模型 API 与平台连接" in js

    for display_name, model_id in ANTIGRAVITY_MODELS:
        assert f'name: "{display_name}"' in js
        assert f'id: "{model_id}"' in js

    for level_id, level_label in (
        ("low", "Low (极速)"),
        ("medium", "Medium (均衡)"),
        ("high", "High (深度思考)"),
        ("xhigh", "XHigh (极限深思)"),
    ):
        assert f'id: "{level_id}"' in js
        assert level_label in js

    assert "⚡ 测试模型响应" in js
    ping_fn = _extract_js_function_body(js, "runPingAntigravityModel")
    assert 'callTool("cs_ping_model"' in ping_fn
    assert "model:" in ping_fn and "thinking_level:" in ping_fn and "allow_live_api: true" in ping_fn
    assert "latency_ms" in ping_fn

    routes_windows = _extract_call_tool_windows(js, "cs_update_routes", span=340)
    assert 'model_mode: "antigravity"' in routes_windows
    assert "antigravity_model:" in routes_windows
    assert "thinking_level:" in routes_windows

    hydrate_fn = _extract_js_function_body(js, "hydrateState")
    assert "data.model_mode_config" in hydrate_fn


def test_html_css_js_lexical_balance_dom_ids_and_exact_action_parity() -> None:
    """Verify balanced HTML tags, CSS braces, JS syntax/brackets, DOM ID integrity, and 100% data-action parity."""
    html = get_app_html()
    js = _extract_inline_js(html)

    assert not re.search(r"\beval\s*\(", js)
    assert not re.search(r"\bnew\s+Function\s*\(", js)
    assert "document.write(" not in js

    void_tags = {
        "meta", "link", "img", "input", "br", "hr", "source",
        "track", "wbr", "area", "base", "col", "embed", "param",
    }

    class _TagBalanceParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.stack: list[tuple[str, tuple[int, int]]] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            t = tag.lower()
            if t not in void_tags:
                self.stack.append((t, self.getpos()))

        def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            pass

        def handle_endtag(self, tag: str) -> None:
            t = tag.lower()
            if t in void_tags:
                return
            assert self.stack, f"Unexpected closing </{t}> at {self.getpos()}"
            top, pos = self.stack.pop()
            assert top == t, f"Mismatched </{t}> at {self.getpos()} for <{top}> opened at {pos}"

    bp = _TagBalanceParser()
    bp.feed(html)
    assert bp.stack == []

    # CSS brace balance
    styles = re.findall(r"<style[^>]*>(.*?)</style>", html, flags=re.S | re.I)
    assert len(styles) == 1
    css = re.sub(r"/\*.*?\*/", "", styles[0], flags=re.S)
    css_depth = 0
    for ch in css:
        if ch == "{":
            css_depth += 1
        elif ch == "}":
            css_depth -= 1
            assert css_depth >= 0
    assert css_depth == 0

    # JS lexical & bracket balance
    n = len(js)
    i = 0
    line = 1
    stack: list[tuple[str, int]] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    prev_sig = ""
    last_word = ""
    regex_preceders = set("([{:;,=!?&|+-*%^~<>")
    regex_keywords = {"return", "case", "throw", "in", "of", "typeof", "void", "delete", "else"}

    while i < n:
        c = js[i]
        if c == "\n":
            line += 1
            i += 1
            continue
        if c.isspace():
            i += 1
            continue
        if c == "/" and i + 1 < n and js[i + 1] == "/":
            i += 2
            while i < n and js[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and js[i + 1] == "*":
            i += 2
            while i + 1 < n and not (js[i] == "*" and js[i + 1] == "/"):
                if js[i] == "\n":
                    line += 1
                i += 1
            assert i + 1 < n, "Unterminated JS block comment"
            i += 2
            continue
        if c in ("'", '"', "`"):
            quote = c
            i += 1
            while i < n and js[i] != quote:
                if js[i] == "\\":
                    i += 2
                    continue
                if js[i] == "\n":
                    assert quote == "`", f"Unescaped newline in {quote} string at JS line {line}"
                    line += 1
                i += 1
            assert i < n, f"Unterminated {quote} string at JS line {line}"
            i += 1
            prev_sig = "STR"
            last_word = ""
            continue
        if c == "/":
            if (not prev_sig) or (prev_sig in regex_preceders) or (last_word in regex_keywords):
                i += 1
                in_class = False
                while i < n:
                    rc = js[i]
                    if rc == "\\":
                        i += 2
                        continue
                    if rc == "[":
                        in_class = True
                    elif rc == "]":
                        in_class = False
                    elif rc == "/" and not in_class:
                        break
                    elif rc == "\n":
                        raise AssertionError(f"Unterminated regex at JS line {line}")
                    i += 1
                assert i < n
                i += 1
                while i < n and js[i].isalpha():
                    i += 1
                prev_sig = "REGEX"
                last_word = ""
                continue
            prev_sig = "/"
            last_word = ""
            i += 1
            continue
        if c.isalpha() or c in ("_", "$"):
            start = i
            while i < n and (js[i].isalnum() or js[i] in ("_", "$")):
                i += 1
            last_word = js[start:i]
            prev_sig = "ID"
            continue
        if c.isdigit():
            while i < n and (js[i].isalnum() or js[i] == "."):
                i += 1
            last_word = ""
            prev_sig = "NUM"
            continue
        if c in "([{":
            stack.append((c, line))
            prev_sig = c
            last_word = ""
            i += 1
            continue
        if c in ")]}":
            assert stack, f"Unmatched {c} at JS line {line}"
            top, open_line = stack.pop()
            assert top == pairs[c], f"Mismatched {c} at line {line} vs {top} at line {open_line}"
            prev_sig = c
            last_word = ""
            i += 1
            continue
        prev_sig = c
        last_word = ""
        i += 1

    assert stack == [], f"Unclosed JS brackets: {stack}"

    # Exact bidirectional data-action parity (zero unhandled actions AND zero dead handlers)
    emitted_actions = set(re.findall(r'data-action="([a-z0-9-]+)"', html))
    handled_actions = set(re.findall(r'action === "([a-z0-9-]+)"', js))
    assert emitted_actions == handled_actions, (
        f"Action mismatch! Unhandled: {emitted_actions - handled_actions}, "
        f"Dead handlers: {handled_actions - emitted_actions}"
    )

    # Every document.getElementById('...') literal must exist in static HTML or rendered templates
    declared_ids = set(re.findall(r'\bid="([A-Za-z0-9_-]+)"', html))
    queried_ids = set(re.findall(r'getElementById\(\s*"([A-Za-z0-9_-]+)"\s*\)', js))
    assert queried_ids - declared_ids == set(), f"Undeclared DOM IDs: {queried_ids - declared_ids}"

    # Guarded metadata lookups & rich-HTML sanitizer hardening
    assert re.findall(r"PLATFORM_STUDIO_URLS\[[^\]]+\]", js) == ["PLATFORM_STUDIO_URLS[pid]"]
    assert re.findall(r"PLATFORM_META\[[^\]]+\]", js) == ["PLATFORM_META[pid]"]

    san_body = _extract_js_function_body(js, "sanitizeRichHtml")
    assert 'name.indexOf("data-") === 0' in san_body
    assert '"button"' in san_body
    assert '"id"' in san_body and '"name"' in san_body

    # Narrow Aux Side Pane responsive breakpoints & keyboard IME guard
    assert "@media (max-width: 720px)" in html
    assert "@media (max-width: 440px)" in html
    assert "e.isComposing" in js
    assert "e.keyCode === 229" in js


def test_ux_audit_favicon_jargon_sanitization_warning_humanization_and_wechat_dedupe() -> None:
    """Verify inline data:image/svg+xml favicon, DB jargon softening, Chinese warning tips, and WeChat callout/button dedupe."""
    html = get_app_html()
    js = _extract_inline_js(html)

    # 1. CSP-safe inline data-URI favicon in <head>
    assert re.search(r'<link\s+rel="icon"\s+href="data:image/svg\+xml,', html)

    # 2. Unconditional DB jargon softening across comments, replies, history & preview cards
    soften_fn = _extract_js_function_body(js, "softenCreatorDisplayText")
    for pattern in ("CostEstimatorGate", "PlatformRegistry", "Content\\s*IR", "L0\\s*\\/\\s*L1\\s*\\/\\s*L2"):
        assert pattern in soften_fn

    unified_fn = _extract_js_function_body(js, "buildUnifiedFeedbackItems")
    for field_prefix in ("post_title: softenCreatorDisplayText(", "content: softenCreatorDisplayText(", "suggested_reply: softenCreatorDisplayText("):
        assert field_prefix in unified_fn

    history_fn = _extract_js_function_body(js, "renderHistoryPopover")
    assert "softenCreatorDisplayText(ir.title" in history_fn

    # 3. Humanized Chinese validation warnings in #artifact-detail-modal
    warn_fn = _extract_js_function_body(js, "humanizeValidationWarning")
    assert "Raw\\s+Markdown\\s+syntax" in warn_fn
    assert "检测到未转换的 Markdown 符号" in warn_fn
    modal_fn = _extract_js_function_body(js, "renderArtifactDetailModal")
    assert "humanizeValidationWarning(" in modal_fn

    # UX audit & Round-2 Apple Design Director polish checks
    assert "color-scheme: light;" in html
    assert "color-scheme: dark;" in html
    assert ".preview-card-thumb.is-video-thumb img" in html
    assert "border-radius: 14px;" in html

    visual_fn = _extract_js_function_body(js, "resolveCardPreviewVisual")
    assert "is-video-thumb" in visual_fn
    assert "white-space:nowrap;flex-shrink:0;\">&lt;/&gt; 技术博文" in visual_fn
    assert 'style="bottom:48px;"' not in visual_fn
    assert 'style="right:7px;bottom:7px;">2.35:1 图文' in visual_fn

    xhs_fn = _extract_js_function_body(js, "renderXiaohongshuCard")
    assert '!cur.url ? \'<span class="xhs-counter">\'' in xhs_fn

    engage_fn = _extract_js_function_body(js, "renderEngageWorkspace")
    assert 'class="plat-dot" data-plat="' in engage_fn
    assert 'class="plat-dot" data-plat="' in modal_fn

    portal_fn = _extract_js_function_body(js, "renderPortalWorkspace")
    assert "stripLeadingThreadNumber(" in portal_fn
    assert "object-fit: contain;" in html

    add_asset_fn = _extract_js_function_body(js, "addOrUpdateStagedAsset")
    assert "state.stagedAssets.concat([assetEntry])" in add_asset_fn
    assert "upsertById(state.stagedAssets" not in add_asset_fn

    # 4. WeChat mobile preview deduplication: single copy-wechat-html action (in modal footer only) & !useRenderedHtml hook guard
    wechat_fn = _extract_js_function_body(js, "renderWechatMpCard")
    assert 'data-action="copy-wechat-html"' not in wechat_fn
    assert "!useRenderedHtml" in wechat_fn
    assert 'data-action="copy-wechat-html"' in modal_fn

