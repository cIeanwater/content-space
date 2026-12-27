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
    "cs_sync_live_updates",
    "cs_curate_valuable_feedback",
    "cs_send_direct_reply",
    "cs_get_platform_feed",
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

    monkeypatch.setenv("CONTENT_SPACE_UI_HTML", "\ufeff<!DOCTYPE html><html><body>bom-inline-override</body></html>")
    assert "bom-inline-override" in get_app_html()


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


def test_all_thirteen_tools_and_domain_contracts_referenced() -> None:
    html = get_app_html()
    assert len(REQUIRED_TOOLS) == 13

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
    # Verify IME composition and editable input guards prevent hijacking typing
    assert "e.isComposing" in html
    assert "isEditableTarget(e.target)" in html


def test_html_css_js_lexical_balance_and_action_wiring() -> None:
    """Verify balanced HTML tags, CSS braces, JS strings/regexes/brackets, and 100% data-action coverage."""
    html = get_app_html()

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
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S | re.I)
    assert len(scripts) == 1
    js = scripts[0]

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

    # Verify every data-action attribute has a click handler branch
    emitted_actions = set(re.findall(r'data-action="([a-z0-9-]+)"', html))
    handled_actions = set(re.findall(r'action === "([a-z0-9-]+)"', js))
    assert emitted_actions - handled_actions == set()

    # Verify zero unguarded PLATFORM_META[...] lookups outside getPlatformMeta(pid)
    assert re.findall(r"PLATFORM_META\[[^\]]+\]", js) == ["PLATFORM_META[pid]"]


def test_sandboxed_clipboard_runtime_safety_and_sep1865_hardening() -> None:
    html = get_app_html()

    # Sandboxed iframe clipboard fallbacks (rich contenteditable + plain textarea execCommand)
    assert 'document.execCommand("copy")' in html
    assert 'richBox.setAttribute("contenteditable", "true")' in html
    assert 'document.createElement("textarea")' in html
    assert "restoreFocus()" in html

    # SEP-1865 host verification, teardown request handling, HTTP non-JSON resilience & URL scheme guard
    assert "event.source !== window.parent" in html
    assert "ui/resource-teardown" in html
    assert "parseHttpResponseSafe" in html
    assert "await resp.text()" in html
    assert "isSafeHttpUrl" in html
    assert "resolveEffectiveConnectorMode" in html
    assert "splitRoutesAndEnsureDefaults" in html


def test_narrow_pane_responsive_layout_and_bidirectional_seven_modalities() -> None:
    html = get_app_html()

    # Narrow-pane (360px-420px Antigravity Aux Side Pane) responsive classes & breakpoints
    assert "@media (max-width: 600px)" in html
    assert "@media (max-width: 440px)" in html
    assert ".composer-head-grid" in html
    assert ".sim-meta-grid" in html
    assert ".budget-control-row" in html
    assert "minmax(0, 1fr)" in html

    # Ensure rigid overflow inline styles were eliminated
    assert "grid-template-columns:minmax(0,1fr) 190px" not in html
    assert "grid-template-columns:130px 140px minmax(0,1fr)" not in html
    assert "min-width:290px" not in html

    # Bidirectional 7-modality Creation Desk: templates, live preview & IR round-trip loader
    assert "MODALITY_TEMPLATES" in html
    for mod in Modality:
        assert f"{mod.value}:" in html, f"Missing MODALITY_TEMPLATES entry for {mod.value}"
    assert 'id="comp-live-preview"' in html
    assert 'data-action="set-composer-mode"' in html
    assert 'data-action="load-ir-to-composer"' in html
    assert 'id="comp-thesis"' in html
    assert 'id="comp-audience"' in html
    assert "target_audience" in html
    assert "signature_phrases" in html
    assert "taboo_phrases" in html
    assert "escalation_keywords" in html
    assert "published_posts_count" in html
    assert "feasibility_note" in html


def _extract_inline_js(html: str) -> str:
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S | re.I)
    assert len(scripts) == 1, "Expected exactly one inline <script> block"
    return scripts[0]


def _extract_call_tool_windows(js: str, tool_name: str, span: int = 420) -> str:
    matches = [m.start() for m in re.finditer(rf'callTool\(\s*"{re.escape(tool_name)}"', js)]
    assert matches, f"No bridge.callTool invocation found for {tool_name}"
    return "\n".join(js[pos : pos + span] for pos in matches)


def test_all_thirteen_tool_exact_argument_keys_and_call_contracts() -> None:
    js = _extract_inline_js(get_app_html())

    # 1. cs_sync_live_updates({ platforms?, simulate_live_events })
    sync_fn_pos = js.index("async function runLiveSync")
    sync_window = js[sync_fn_pos : sync_fn_pos + 900]
    assert "cs_sync_live_updates" in sync_window
    assert re.search(r"simulate_live_events\s*:\s*true", sync_window)
    assert "syncArgs.platforms" in sync_window

    # 2. cs_curate_valuable_feedback({ platform?, min_value_score, limit })
    curate_fn_pos = js.index("async function runCurateFeedback")
    curate_window = js[curate_fn_pos : curate_fn_pos + 600]
    assert "cs_curate_valuable_feedback" in curate_window
    assert "min_value_score" in curate_window
    assert "limit" in curate_window
    assert "args.platform =" in curate_window

    # 3. cs_send_direct_reply({ reply_id, comment_id, platform, reply_text })
    direct_reply_block = _extract_call_tool_windows(js, "cs_send_direct_reply", span=340)
    for key in ("reply_id", "comment_id", "platform", "reply_text"):
        assert re.search(rf"\b{key}\s*:", direct_reply_block), (
            f"Missing exact argument key '{key}' in cs_send_direct_reply call"
        )

    # 4. cs_get_platform_feed({ platform })
    feed_block = _extract_call_tool_windows(js, "cs_get_platform_feed", span=220)
    assert re.search(r"\bplatform\s*:", feed_block)

    # 5. Core 9 tools exact argument keys verification
    assert "artifact_id" in _extract_call_tool_windows(js, "cs_publish_artifact", span=180)
    assert all(
        k in _extract_call_tool_windows(js, "cs_estimate_cost", span=260)
        for k in ("title", "raw_text", "target_platforms", "video_tier")
    )
    adapt_pos = js.index("async function runAdaptContent")
    assert "collectComposerInputs()" in js[adapt_pos : adapt_pos + 600]
    assert all(
        k in _extract_call_tool_windows(js, "cs_triage_comment", span=260)
        for k in ("platform", "post_title", "author_name", "content")
    )
    assert all(
        k in _extract_call_tool_windows(js, "cs_decide_reply", span=260)
        for k in ("reply_id", "action", "edited_reply")
    )
    assert all(
        k in _extract_call_tool_windows(js, "cs_update_persona", span=260)
        for k in ("platform", "autonomy_level", "style_instructions")
    )
    assert all(
        k in _extract_call_tool_windows(js, "cs_update_routes", span=260)
        for k in ("routes", "budget_threshold_usd")
    )
    assert all(
        k in _extract_call_tool_windows(js, "cs_register_mcp_bridge", span=260)
        for k in ("platform", "server_name", "command", "args")
    )


def test_hydrate_state_live_hub_curation_and_error_resilience() -> None:
    html = get_app_html()
    js = _extract_inline_js(html)

    for field in (
        "post_activities",
        "curated_feedback",
        "sync_status",
        "recent_events",
        "value_score",
        "why_valuable",
        "value_category",
    ):
        assert field in html, f"Missing live/curation contract field: {field}"

    hydrate_start = js.index("function hydrateState(")
    hydrate_end = js.index("function getArtifactsForContent(", hydrate_start)
    hydrate_body = js[hydrate_start:hydrate_end]

    for expected in (
        "data.post_activities",
        "data.curated_feedback",
        "data.sync_status",
        "recent_events",
        "cs_sync_live_updates",
        "cs_curate_valuable_feedback",
        "cs_send_direct_reply",
        "cs_get_platform_feed",
        "directReplyReceipts",
        "info.toolArgs",
        "data.success !== false",
    ):
        assert expected in hydrate_body, f"Missing hydrateState resilience check for: {expected}"


def test_auto_refresh_lifecycle_visibility_and_teardown_cleanup() -> None:
    html = get_app_html()
    js = _extract_inline_js(html)

    # Auto-refresh interval selector exact options: 0 / 30 / 60 / 300
    select_match = re.search(
        r'<select[^>]*id="auto-refresh-select"[^>]*>(.*?)</select>',
        html,
        flags=re.S | re.I,
    )
    assert select_match, "Missing #auto-refresh-select control"
    option_values = re.findall(r'<option[^>]*value="([^"]+)"', select_match.group(1))
    assert option_values == ["0", "30", "60", "300"]

    # Live status pill, pulse dot, recent events popover & sync button
    assert 'id="live-pulse-dot"' in html
    assert 'id="live-sync-reltime"' in html
    assert 'id="live-events-popover"' in html
    assert 'id="live-status-trigger"' in html
    assert 'data-action="toggle-live-events"' in html
    assert 'data-action="sync-live-now"' in html

    # Interval timer management & visibilitychange pause/resume
    assert "setInterval(" in js
    assert "clearInterval(" in js
    assert "clearAutoRefreshTimer" in js
    assert "clearAllSyncTimers" in js
    assert "document.hidden" in js
    assert 'document.addEventListener("visibilitychange", onDocumentVisibilityChange)' in js

    vis_start = js.index("function onDocumentVisibilityChange()")
    vis_body = js[vis_start : vis_start + 1100]
    assert "document.hidden" in vis_body
    assert "clearAutoRefreshTimer()" in vis_body
    assert "autoRefreshPausedByHidden" in vis_body

    # SEP-1865 ui/resource-teardown full cleanup
    teardown_start = js.index("teardown: function ()")
    teardown_body = js[teardown_start : teardown_start + 700]
    assert "state.isTornDown = true" in teardown_body
    assert "clearAllSyncTimers()" in teardown_body
    assert "clearTimeout(estimateDebounceTimer)" in teardown_body
    assert "clearTimeout(this.initDashboardTimer)" in teardown_body
    assert 'document.removeEventListener("visibilitychange", onDocumentVisibilityChange)' in teardown_body
    assert "media.pause()" in teardown_body

    # Background auto-refresh caret, IME composition & active media safeguards
    assert "renderWithPreservedFocus" in js
    assert "isImeComposing" in js
    assert 'document.addEventListener("compositionstart"' in js
    assert 'document.addEventListener("compositionend"' in js
    assert "hasPlayingMediaInShowcase" in js


def test_cross_platform_macos_windows_keyboard_shortcuts_and_ime_guard() -> None:
    html = get_app_html()
    js = _extract_inline_js(html)

    # macOS vs Windows/Linux detection & native shortcut hints
    assert "/Mac|iPhone|iPad/i.test(" in js
    assert "IS_MAC_OS" in js
    assert '"⌥" + idx' in js
    assert '"Alt+" + idx' in js
    assert "⌘↵ 直接回复" in js
    assert "Ctrl+Enter 直接回复" in js
    assert "syncOsShortcutHints()" in js

    # Static nav hints wired with data-nav-idx="1..5" and physical Digit1..Digit5 keycodes for macOS Option+1..5
    for idx in range(1, 6):
        assert f'data-nav-idx="{idx}"' in html
        assert f"Alt+{idx}" in html
        assert f'"Digit{idx}"' in js

    # Keydown ordering & guards: IME composition -> Escape -> Cmd/Ctrl+Enter direct reply -> Option/Alt+Digit1..5
    keydown_start = js.index('document.addEventListener("keydown"')
    keydown_body = js[keydown_start : keydown_start + 2500]
    ime_pos = keydown_body.index("e.isComposing")
    assert "e.keyCode === 229" in keydown_body[: ime_pos + 40]

    direct_pos = keydown_body.index("e.metaKey || e.ctrlKey")
    nav_pos = keydown_body.index("e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey")
    assert ime_pos < direct_pos < nav_pos

    assert "if (e.repeat) return;" in keydown_body
    assert 'activeEl.classList.contains("reply-edit-box")' in keydown_body
    assert 'e.key === "Enter"' in keydown_body
    assert 'e.code === "Enter"' in keydown_body
    assert 'e.code === "NumpadEnter"' in keydown_body
    assert "sendDirectReplyFromCard(" in keydown_body
    assert "inflightDirectReplyKeys" in js
    assert "Object.prototype.hasOwnProperty.call(codeMap, e.code)" in keydown_body


def test_platform_live_hub_ai_curation_and_direct_reply_contracts() -> None:
    html = get_app_html()
    js = _extract_inline_js(html)

    # Platform Live Hub actions & tokens
    for action in (
        "open-platform-hub",
        "close-platform-hub",
        "refresh-platform-feed",
        "set-hub-reply-tab",
        "jump-hub-artifact",
    ):
        assert f'data-action="{action}"' in html, f"Missing hub action: {action}"
        assert f'action === "{action}"' in js, f"Unhandled hub action: {action}"

    for token in (
        "查看平台全景 / 最新互动",
        "单平台全景视图",
        "pending_valuable",
        "agent_history",
        "待处理高价值互动",
        "Agent 已挑选/已发送历史",
        "views_delta",
        "likes_delta",
        "comments_delta",
    ):
        assert token in html, f"Missing Platform Live Hub token: {token}"

    # Inbox & AI High-Value Curation tabs, min_value_score 60+/75+/85+, and inline direct reply
    assert re.search(r'inboxFilter:\s*"ai_curated"', js)
    for tab_id in ("ai_curated", "all_latest", "critical_alerts", "replied_ledger"):
        assert f'id: "{tab_id}"' in js, f"Missing inbox tab: {tab_id}"

    assert "[60, 75, 85]" in js
    assert re.search(r"minValueScore:\s*75\b", js)
    assert 'data-action="set-min-value-score"' in html
    assert 'data-action="curate-feedback"' in html
    assert "why-valuable-bar" in html
    assert "为什么值得回：" in html

    for label in (
        "✨ AI 价值精选",
        "重新 AI 筛选",
        "AI人设拟稿 A",
        "备选拟稿 B",
        "清空手写",
        "🚀 直接回复",
        "已直接回复 ✓",
        "打开对应平台后台 ↗",
    ):
        assert label in html, f"Missing AI curation / direct-reply label: {label}"

    # Verify all 8 platforms have HTTPS studio deep-links
    studio_start = js.index("const PLATFORM_STUDIO_URLS = {")
    studio_end = js.index("};", studio_start)
    studio_block = js[studio_start:studio_end]
    for platform in PlatformId:
        assert re.search(
            rf'{re.escape(platform.value)}\s*:\s*"https://[^"]+"',
            studio_block,
        ), f"Missing HTTPS studio URL for {platform.value}"


def test_security_anti_clickjacking_and_exact_action_parity() -> None:
    html = get_app_html()
    js = _extract_inline_js(html)

    assert not re.search(r"\beval\s*\(", js)
    assert not re.search(r"\bnew\s+Function\s*\(", js)
    assert "document.write(" not in js
    assert re.findall(r"PLATFORM_STUDIO_URLS\[[^\]]+\]", js) == ["PLATFORM_STUDIO_URLS[pid]"]
    assert re.findall(r"PLATFORM_META\[[^\]]+\]", js) == ["PLATFORM_META[pid]"]

    # Rich-HTML sanitizer must strip data-* attributes, interactive controls & DOM-clobbering id/name
    san_start = js.index("function sanitizeRichHtml(")
    san_body = js[san_start : san_start + 1900]
    assert 'name.indexOf("data-") === 0' in san_body
    assert '"button"' in san_body
    assert '"id"' in san_body and '"name"' in san_body

    # Exact bidirectional parity: zero unhandled data-actions AND zero dead action branches
    emitted = set(re.findall(r'data-action="([a-z0-9-]+)"', html))
    handled = set(re.findall(r'action === "([a-z0-9-]+)"', js))
    assert emitted == handled, (
        f"Action mismatch! Unhandled: {emitted - handled}, Dead handlers: {handled - emitted}"
    )


def test_dom_element_id_and_helper_function_integrity() -> None:
    """Verify every document.getElementById('...') literal exists in HTML/templates and all core helpers are defined."""
    html = get_app_html()
    js = _extract_inline_js(html)

    declared_ids = set(re.findall(r'\bid="([A-Za-z0-9_-]+)"', html))
    queried_ids = set(re.findall(r'getElementById\(\s*"([A-Za-z0-9_-]+)"\s*\)', js))
    missing_ids = queried_ids - declared_ids
    assert missing_ids == set(), f"JS queries undeclared DOM IDs: {missing_ids}"

    required_functions = (
        "getPlatformStudioUrl",
        "formatNavShortcut",
        "formatDirectReplyShortcutHint",
        "syncOsShortcutHints",
        "clearAutoRefreshTimer",
        "clearAllSyncTimers",
        "startRelTimeTicker",
        "setAutoRefreshInterval",
        "onDocumentVisibilityChange",
        "formatRelativeTimeAgo",
        "normalizePostActivitiesList",
        "normalizeCuratedFeedbackList",
        "hydrateState",
        "getRecentSyncEvents",
        "renderLiveEventsPopover",
        "updateLiveSyncBarDom",
        "runLiveSync",
        "renderWithPreservedFocus",
        "hasPlayingMediaInShowcase",
        "deriveFeedbackValueMeta",
        "buildUnifiedFeedbackItems",
        "getPostActivitiesForPlatform",
        "renderFeedbackCardHtml",
        "openPlatformLiveHub",
        "runCurateFeedback",
        "sendDirectReplyFromCard",
        "renderPlatformLiveHub",
        "renderAnalytics",
        "renderInboxAndPersonas",
    )
    for fn_name in required_functions:
        assert re.search(rf"\bfunction\s+{re.escape(fn_name)}\s*\(", js), (
            f"Missing required JS function definition: {fn_name}"
        )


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


def test_video_playback_high_res_media_streaming_and_mime_kind_guard() -> None:
    """[P0] Verify Web /api/media priority, strict data: MIME-by-kind validation, and Slide 01 video poster fallback."""
    js = _extract_inline_js(get_app_html())

    img_guard = _extract_js_function_body(js, "isSafeImageDataUrl")
    aud_guard = _extract_js_function_body(js, "isSafeAudioDataUrl")
    vid_guard = _extract_js_function_body(js, "isSafeVideoDataUrl")
    kind_guard = _extract_js_function_body(js, "isDataUrlMatchingKind")

    assert "data:image\\/" in img_guard
    assert "data:audio\\/" in aud_guard
    assert "data:video\\/" in vid_guard
    assert 'k === "video"' in kind_guard and "isSafeVideoDataUrl(" in kind_guard
    assert 'k === "audio"' in kind_guard and "isSafeAudioDataUrl(" in kind_guard
    assert 'k === "image"' in kind_guard and "isSafeImageDataUrl(" in kind_guard

    resolve_body = _extract_js_function_body(js, "resolveAssetUrl")
    web_media_pos = resolve_body.index('"/api/media?path=" + encodeURIComponent(p)')
    inline_fallback_pos = resolve_body.index("meta.preview_data_url")
    assert web_media_pos < inline_fallback_pos, (
        "Web mode /api/media streaming must take precedence over downscaled preview_data_url thumbnails"
    )
    assert 'bridge.mode === "web"' in resolve_body[:web_media_pos]
    assert "isDataUrlMatchingKind(" in resolve_body[inline_fallback_pos:]

    cinema_body = _extract_js_function_body(js, "renderCinemaVideoCard")
    assert "videoAsset.metadata.preview_data_url" in cinema_body
    assert "isSafeImageDataUrl(videoAsset.metadata.preview_data_url)" in cinema_body
    assert "if (!coverUrl && videoPreviewDataUrl)" in cinema_body
    assert 'poster="' in cinema_body


def test_direct_reply_nested_dispatch_result_modes_sanitized_text_and_reload_hydration() -> None:
    """[P0] Verify nested dispatch_result unwrapping, 5-mode classification, sanitized reply text, and reload receipts."""
    js = _extract_inline_js(get_app_html())

    mode_fn = _extract_js_function_body(js, "classifyDirectReplyMode")
    for mode_name in (
        "official_api",
        "official_api_queued",
        "external_mcp",
        "external_mcp_fallback_local",
        "local_direct_dispatch",
    ):
        assert f'"{mode_name}"' in mode_fn, f"Missing dispatch mode handling for {mode_name}"
    assert "本地直回就绪（已复制，可直达后台粘贴）" in mode_fn

    send_fn = _extract_js_function_body(js, "sendDirectReplyFromCard")
    assert "res.dispatch_result" in send_fn
    assert "dr.success === false" in send_fn
    assert "res.reply_draft.suggested_reply" in send_fn
    assert "copyTextToClipboard(sanitizedReplyText)" in send_fn
    assert "reply_text: sanitizedReplyText" in send_fn
    assert "classifyDirectReplyMode(" in send_fn

    hydrate_fn = _extract_js_function_body(js, "hydrateState")
    assert "data.success !== false" in hydrate_fn
    assert "!data.dispatch_result || data.dispatch_result.success !== false" in hydrate_fn
    assert "data.dispatch_result" in hydrate_fn
    assert "singleReply.suggested_reply" in hydrate_fn
    assert "hydrateReceiptFromFeedbackItem" in hydrate_fn

    receipt_hydrator = _extract_js_function_body(js, "hydrateReceiptFromFeedbackItem")
    for field in ("replied_at", "replied_text", "dispatch_mode", "studio_url"):
        assert field in receipt_hydrator, f"Missing reload receipt hydration field: {field}"


def test_live_sync_multi_platform_filter_guard_engagement_delta_and_new_likes_delta() -> None:
    """[P0] Verify multi/all platform label & filter guard, engagement_delta recognition, and new_likes_delta toast."""
    js = _extract_inline_js(get_app_html())

    meta_fn = _extract_js_function_body(js, "getPlatformMeta")
    assert 'pid === "multi" || pid === "all"' in meta_fn
    assert "全域多平台" in meta_fn

    events_fn = _extract_js_function_body(js, "getRecentSyncEvents")
    assert 'kind === "engagement_delta"' in events_fn
    assert "likes_delta" in events_fn and "views_delta" in events_fn

    popover_fn = _extract_js_function_body(js, "renderLiveEventsPopover")
    assert 'ev.kind === "engagement_delta"' in popover_fn
    assert 'ev.priority === "critical_alert" || ev.kind === "alert"' in popover_fn
    assert '"🚨"' in popover_fn and '"🔥"' in popover_fn
    assert '"analytics"' in popover_fn and '"hub"' in popover_fn

    inbox_fn = _extract_js_function_body(js, "renderInboxAndPersonas")
    burst_pos = inbox_fn.index("⚡ 最新点赞波峰")
    burst_slice = inbox_fn[max(0, burst_pos - 650) : burst_pos + 750]
    assert 'ev.kind === "engagement_delta"' in burst_slice
    assert 'ev.platform === "multi"' in burst_slice

    jump_pos = js.index('action === "jump-live-event"')
    jump_slice = js[jump_pos : jump_pos + 650]
    assert 'PLATFORM_IDS.includes(plat) ? plat : "all"' in jump_slice

    sync_fn = _extract_js_function_body(js, "runLiveSync")
    new_likes_pos = sync_fn.index("res.new_likes_delta")
    sync_new_likes_pos = sync_fn.index("syncObj.new_likes_delta")
    legacy_likes_pos = sync_fn.index("syncObj.likes_delta")
    assert new_likes_pos < sync_new_likes_pos < legacy_likes_pos


def test_ai_feedback_curation_fidelity_is_curated_and_security_exclusions() -> None:
    """[P1] Verify prompt-injection/phishing/spam/low_noise exclusion from AI curation & strict backend is_curated gating."""
    js = _extract_inline_js(get_app_html())

    excl_fn = _extract_js_function_body(js, "isExcludedFromCuratedFeedback")
    for excluded_prefix in (
        "security_prompt_injection",
        "security_url_or_phishing_risk",
        "security_phishing",
        "spam",
        "leadgen",
        "low_noise",
    ):
        assert excluded_prefix in excl_fn, f"Missing security/noise curation exclusion: {excluded_prefix}"
    assert 'p === "low_noise"' in excl_fn

    derive_fn = _extract_js_function_body(js, "deriveFeedbackValueMeta")
    assert "security_prompt_injection" in derive_fn
    assert "security_url_or_phishing_risk" in derive_fn
    assert "安全拦截预警" in derive_fn
    # Ensure raw English debug triage_reason strings with spaces cannot leak into whyValuable
    assert r"!/^[a-z0-9_:-]+$/i.test(reasonRaw)" not in derive_fn

    unified_fn = _extract_js_function_body(js, "buildUnifiedFeedbackItems")
    assert "is_excluded_from_curated" in unified_fn
    assert "!excludedFromCurated && Boolean(" in unified_fn

    inbox_fn = _extract_js_function_body(js, "renderInboxAndPersonas")
    assert "if (x.is_excluded_from_curated || x.priority === \"low_noise\") return false;" in inbox_fn
    assert "if (state.curatedFeedbackLoaded)" in inbox_fn
    assert "return Boolean(x.is_curated) && x.value_score >= minScoreThreshold;" in inbox_fn
    assert "state.inboxMinScore" in inbox_fn


def test_hydrate_state_approval_gate_partial_mcp_merge_initial_tab_and_bridges_map() -> None:
    """[P1] Verify approval-gate phantom IR block, dashboardLoaded guard, partial MCP platform merge, initial_tab & bridges."""
    js = _extract_inline_js(get_app_html())
    hydrate_fn = _extract_js_function_body(js, "hydrateState")

    # 1. Approval gate phantom IR & artifact wipe prevention
    assert "var isApprovalGated = Boolean(data.requires_approval || data.requires_user_approval);" in hydrate_fn
    assert "if (!isApprovalGated && singleIr" in hydrate_fn
    assert "if (data.artifacts !== undefined && !isApprovalGated)" in hydrate_fn

    # 2. dashboardLoaded set ONLY on full dashboard keys (contents + platform_specs), NOT on partial metrics
    assert "var hasFullDashboardKeys = Array.isArray(rawContents) && Array.isArray(rawSpecs);" in hydrate_fn
    assert hydrate_fn.count("state.dashboardLoaded = true;") == 1

    # 3. Partial single-platform merge guard works even without info.toolName (MCP host tool-result)
    #    while preventing multi-platform duplication on cs_triage_comment / cs_send_direct_reply
    assert "var isPartialPlatformMerge = Boolean(scopedPlatform && data.contents === undefined && rawContents === undefined);" in hydrate_fn
    assert hydrate_fn.count("isPartialPlatformMerge") >= 5
    assert "allowArgPlatformScope" in hydrate_fn
    merge_fn = _extract_js_function_body(js, "mergePlatformScopedList")
    assert "hasOtherPlatInIncoming" in merge_fn
    assert "seenIds" in merge_fn

    # 4. initial_tab support from open_content_space(tab=...)
    tab_fn = _extract_js_function_body(js, "resolveInitialTabName")
    for alias in ("showcase", "create", "studio", "analytics", "inbox", "models", "routes"):
        assert f"{alias}:" in tab_fn
    assert "data.initial_tab" in hydrate_fn
    assert "switchTab(requestedInitialTab)" in hydrate_fn

    # 5. bridges Array -> platform-indexed map + bridge.enabled !== false check
    assert "if (Array.isArray(data.bridges))" in hydrate_fn
    assert "indexedBridges[String(b.platform)] = b;" in hydrate_fn
    conn_fn = _extract_js_function_body(js, "resolveEffectiveConnectorMode")
    assert "bridge.enabled !== false" in conn_fn


def test_vertical_9_16_video_aspect_allow_live_api_and_workspace5_presets() -> None:
    """[P1] Verify 9:16 vertical video stage, source_modality estimate, allow_live_api toggle, and Workspace 5 presets."""
    html = get_app_html()
    js = _extract_inline_js(html)

    # 1. 9:16 vertical video stage & composer aspect pill
    assert ".cinema-card.is-vertical" in html
    assert ".cinema-stage.is-vertical" in html
    assert "aspect-ratio: 9 / 16" in html
    assert 'id="comp-video-aspect"' in html
    assert 'data-action="select-video-aspect"' in html
    assert "16:9 横屏" in html and "9:16 竖屏" in html

    aspect_fn = _extract_js_function_body(js, "resolveVideoAspectArgForComposer")
    assert 'sourceModality === "video_short" ? "9:16" : "auto"' in aspect_fn

    composer_fn = _extract_js_function_body(js, "collectComposerInputs")
    assert "video_aspect_ratio: resolveVideoAspectArgForComposer(source_modality)" in composer_fn
    assert "allow_live_api: isAllowLiveApiEnabled()" in composer_fn

    # 2. cs_estimate_cost receives source_modality without unsupported kwargs
    est_window = _extract_call_tool_windows(js, "cs_estimate_cost", span=260)
    assert "source_modality: inp.source_modality" in est_window
    assert "allow_live_api" not in est_window
    assert "video_aspect_ratio" not in est_window

    # 3. allow_live_api checkbox & wiring across cs_adapt_content, cs_triage_comment, cs_curate_valuable_feedback
    assert "☁️ 调用实时云端模型改写 (allow_live_api)" in html
    assert re.search(r'<input\b[^>]*type="checkbox"[^>]*data-action="toggle-allow-live-api"', html)
    cloud_fn = _extract_js_function_body(js, "hasAnyLiveCloudProvider")
    assert "p.gemini || p.openai || p.deepseek || p.openai_compat" in cloud_fn
    assert "local_deterministic" not in cloud_fn
    assert "allow_live_api: isAllowLiveApiEnabled()" in _extract_call_tool_windows(js, "cs_triage_comment", span=260)
    assert "allow_live_api: isAllowLiveApiEnabled()" in _extract_js_function_body(js, "runCurateFeedback")

    # 4. Workspace 5 providers, Hydrogen defaults, and one-click preset persistence
    models_fn = _extract_js_function_body(js, "renderModelsAndBudget")
    prov_select = re.search(r'<select class="select route-provider".*?</select>', models_fn, flags=re.S)
    assert prov_select, "Missing .route-provider <select> in Workspace 5"
    prov_options = re.findall(r'option value="([^"]+)"', prov_select.group(0))
    assert prov_options == ["gemini", "openai", "deepseek", "openai_compat", "local_deterministic"]

    split_fn = _extract_js_function_body(js, "splitRoutesAndEnsureDefaults")
    assert re.search(r'deep_rewrite:\s*\{\s*provider:\s*"gemini",\s*model:\s*"gemini-4-hydrogen"', split_fn)
    assert re.search(r'fast_triage:\s*\{\s*provider:\s*"gemini",\s*model:\s*"gemini-3\.5-flash-lite"', split_fn)
    assert re.search(r'persona_reply:\s*\{\s*provider:\s*"gemini",\s*model:\s*"gemini-4-hydrogen"', split_fn)

    for preset_id in ("hydrogen_saver", "ultra_flash_lite", "openai_saver"):
        assert f'data-preset="{preset_id}"' in models_fn, f"Missing Workspace 5 preset button: {preset_id}"

    preset_fn = _extract_js_function_body(js, "applyRoutePreset")
    assert 'callTool("cs_update_routes"' in preset_fn
    assert "preset_name: p.presetName" in preset_fn
    assert "budget_threshold_usd: Number(state.draftBudgetUsd)" in preset_fn





