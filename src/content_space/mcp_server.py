"""Antigravity MCP Server & SEP-1865 MCP App entrypoint for Content Space.

Exposes:
- Self-contained Dual-Mode UI Resource: `ui://content-space/app.html` (`text/html;profile=mcp-app`)
- Primary Antigravity Aux-Pane & Global UI Entrypoint: `open_content_space` (and `cs_get_dashboard`)
- All 13 unified `cs_*` tools returning concise `TextContent` summaries + full `structured_content`
  strictly bounded under the 1 MiB MCP `CallToolResult` trajectory limit.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import copy
import os
from pathlib import Path
import sys
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

from content_space.core import RuntimeSettings, redact_secrets
from content_space.service import ContentSpaceService, redact_payload
from content_space.ui import APP_MIME_TYPE, APP_RESOURCE_URI, get_app_html

MAX_MCP_RESULT_BYTES = 900_000  # Strict safety buffer below Antigravity's 1 MiB (1,048,576 B) cap

PANE_META: dict[str, Any] = {
    "ui": {"resourceUri": APP_RESOURCE_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "Content Space", "hideFloatingComposer": False},
            {"type": "global", "title": "Content Space"},
        ]
    },
}


def _ensure_utf8_console_streams() -> None:
    """Ensure cross-platform UTF-8 text encoding on stderr without disturbing stdio binary FDs."""
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for stream_name in ("stderr",):
        stream = getattr(sys, stream_name, None)
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _strip_assets_data_urls(assets_list: Any) -> None:
    if not isinstance(assets_list, list):
        return
    for asset in assets_list:
        if isinstance(asset, dict):
            meta = asset.get("metadata")
            if isinstance(meta, dict):
                drop_keys = [
                    k
                    for k, v in meta.items()
                    if k in ("preview_data_url", "data_url", "audio_data_url", "video_data_url")
                    or (isinstance(v, str) and (v.startswith("data:") or len(v) > 1024))
                ]
                for k in drop_keys:
                    meta.pop(k, None)


def _strip_asset_inline_previews(obj_dict: dict[str, Any]) -> None:
    _strip_assets_data_urls(obj_dict.get("assets"))
    _strip_assets_data_urls(obj_dict.get("source_assets"))


def _truncate_ir_dict(ir_obj: dict[str, Any], max_str: int = 8000, max_sections: int = 16) -> None:
    _strip_asset_inline_previews(ir_obj)
    for fld in ("raw_text", "core_thesis"):
        val = ir_obj.get(fld)
        if isinstance(val, str) and len(val) > max_str:
            ir_obj[fld] = val[:max_str] + "…"
    secs = ir_obj.get("sections")
    if isinstance(secs, list):
        if len(secs) > max_sections:
            ir_obj["sections"] = secs[:max_sections]
        sec_cap = max(256, max_str // 3)
        for sec in ir_obj["sections"]:
            if isinstance(sec, dict):
                for sf in ("body_markdown", "narration_text", "code_snippet", "visual_prompt"):
                    sv = sec.get(sf)
                    if isinstance(sv, str) and len(sv) > sec_cap:
                        sec[sf] = sv[:sec_cap] + "…"
                kps = sec.get("key_points")
                if isinstance(kps, list):
                    sec["key_points"] = [
                        (kp[:256] + "…" if isinstance(kp, str) and len(kp) > 256 else kp)
                        for kp in kps[:8]
                    ]


def _truncate_artifact_dict(art_obj: dict[str, Any], max_str: int = 8000) -> None:
    for fld in ("rendered_html", "body_text", "show_notes", "subtitle_or_hook"):
        val = art_obj.get(fld)
        if isinstance(val, str) and len(val) > max_str:
            art_obj[fld] = val[:max_str] + "…"
    threads = art_obj.get("thread_items")
    if isinstance(threads, list):
        art_obj["thread_items"] = [
            (t[:320] + "…" if isinstance(t, str) and len(t) > 320 else t)
            for t in threads[:20]
        ]


def _truncate_reply_or_feedback_dict(obj: dict[str, Any], max_str: int = 2000) -> None:
    for fld in ("content", "suggested_reply", "alternative_reply", "why_valuable"):
        val = obj.get(fld)
        if isinstance(val, str) and len(val) > max_str:
            obj[fld] = val[:max_str] + "…"
    cmt = obj.get("comment")
    if isinstance(cmt, dict):
        cval = cmt.get("content")
        if isinstance(cval, str) and len(cval) > max_str:
            cmt["content"] = cval[:max_str] + "…"


def _shrink_generic_tree(node: Any, max_list: int, max_str: int) -> Any:
    if isinstance(node, str):
        return node[:max_str] + "…" if len(node) > max_str else node
    if isinstance(node, list):
        return [_shrink_generic_tree(x, max_list, max_str) for x in node[:max_list]]
    if isinstance(node, Mapping):
        return {k: _shrink_generic_tree(v, max_list, max_str) for k, v in node.items()}
    return node


def _measure_result_bytes(result: CallToolResult) -> int:
    return len(result.model_dump_json(by_alias=True).encode("utf-8"))


def _build_bounded_tool_result(
    summary: str,
    payload: dict[str, Any],
    settings: RuntimeSettings | None = None,
    *,
    max_bytes: int = MAX_MCP_RESULT_BYTES,
) -> CallToolResult:
    """Construct a secret-redacted `CallToolResult` guaranteed to serialize under `max_bytes` (< 1 MiB)."""
    summary_cap = min(4000, max(64, max_bytes // 8))
    raw_summary = settings.redact_text(summary) if settings is not None else redact_secrets(summary)
    safe_summary = raw_summary[:summary_cap] + "…" if len(raw_summary) > summary_cap else raw_summary

    safe_payload = redact_payload(payload, settings)
    result = CallToolResult(
        content=[TextContent(type="text", text=safe_summary)],
        structured_content=safe_payload,
    )
    if _measure_result_bytes(result) <= max_bytes:
        return result

    trimmed = copy.deepcopy(safe_payload)

    # Pass 1: Keep inline preview thumbnails ONLY on the newest Content IR's artifacts (first 8)
    artifacts = trimmed.get("artifacts")
    if isinstance(artifacts, list) and len(artifacts) > 8:
        for old_art in artifacts[8:]:
            if isinstance(old_art, dict):
                _strip_asset_inline_previews(old_art)
                if isinstance(old_art.get("rendered_html"), str) and len(old_art["rendered_html"]) > 4000:
                    old_art["rendered_html"] = old_art["rendered_html"][:4000] + "<!-- truncated -->"

    result = CallToolResult(
        content=[TextContent(type="text", text=safe_summary)],
        structured_content=trimmed,
    )
    if _measure_result_bytes(result) <= max_bytes:
        return result

    # Pass 2: Cap historical collections while keeping newest items intact
    for col_key, cap in (
        ("artifacts", 16),
        ("contents", 10),
        ("replies", 40),
        ("post_activities", 40),
        ("curated_feedback", 25),
    ):
        if isinstance(trimmed.get(col_key), list) and len(trimmed[col_key]) > cap:
            trimmed[col_key] = trimmed[col_key][:cap]

    result = CallToolResult(
        content=[TextContent(type="text", text=safe_summary)],
        structured_content=trimmed,
    )
    if _measure_result_bytes(result) <= max_bytes:
        return result

    # Pass 3: Strip inline data: URLs progressively from remaining artifacts & content IRs
    rem_artifacts = trimmed.get("artifacts")
    if isinstance(rem_artifacts, list):
        for art in reversed(rem_artifacts):
            if isinstance(art, dict):
                _strip_asset_inline_previews(art)
                result = CallToolResult(
                    content=[TextContent(type="text", text=safe_summary)],
                    structured_content=trimmed,
                )
                if _measure_result_bytes(result) <= max_bytes:
                    return result

    if isinstance(trimmed.get("asset"), dict):
        _strip_assets_data_urls([trimmed["asset"]])
    if isinstance(trimmed.get("artifact"), dict):
        _strip_asset_inline_previews(trimmed["artifact"])
    if isinstance(trimmed.get("content_ir"), dict):
        _strip_asset_inline_previews(trimmed["content_ir"])
    if isinstance(trimmed.get("contents"), list):
        for ir_item in trimmed["contents"]:
            if isinstance(ir_item, dict):
                _strip_asset_inline_previews(ir_item)

    result = CallToolResult(
        content=[TextContent(type="text", text=safe_summary)],
        structured_content=trimmed,
    )
    if _measure_result_bytes(result) <= max_bytes:
        return result

    # Pass 4: Structured truncation across IR sections, singular/plural artifacts, replies, and feedback
    if isinstance(trimmed.get("content_ir"), dict):
        _truncate_ir_dict(trimmed["content_ir"], max_str=8000, max_sections=12)
    if isinstance(trimmed.get("contents"), list):
        for ir_entry in trimmed["contents"]:
            if isinstance(ir_entry, dict):
                _truncate_ir_dict(ir_entry, max_str=6000, max_sections=10)
    if isinstance(trimmed.get("artifact"), dict):
        _truncate_artifact_dict(trimmed["artifact"], max_str=8000)
    if isinstance(trimmed.get("artifacts"), list):
        for art_entry in trimmed["artifacts"]:
            if isinstance(art_entry, dict):
                _truncate_artifact_dict(art_entry, max_str=6000)
    if isinstance(trimmed.get("reply_draft"), dict):
        _truncate_reply_or_feedback_dict(trimmed["reply_draft"], max_str=2000)
    for r_key in ("replies", "curated_feedback"):
        if isinstance(trimmed.get(r_key), list):
            for r_entry in trimmed[r_key]:
                if isinstance(r_entry, dict):
                    _truncate_reply_or_feedback_dict(r_entry, max_str=1500)

    result = CallToolResult(
        content=[TextContent(type="text", text=safe_summary)],
        structured_content=trimmed,
    )
    if _measure_result_bytes(result) <= max_bytes:
        return result

    # Pass 5: Guaranteed convergence loop for arbitrary extreme inputs or tight max_bytes budgets
    for max_list, max_str in ((10, 2000), (6, 800), (3, 256), (1, 96)):
        shrunk = _shrink_generic_tree(trimmed, max_list=max_list, max_str=max_str)
        short_sum = safe_summary[: max(32, min(len(safe_summary), max_str))]
        result = CallToolResult(
            content=[TextContent(type="text", text=short_sum)],
            structured_content=shrunk,
        )
        if _measure_result_bytes(result) <= max_bytes:
            return result

    fallback_sum = safe_summary[:64]
    return CallToolResult(
        content=[TextContent(type="text", text=fallback_sum)],
        structured_content={"_truncated": True, "summary": fallback_sum},
    )


def _error_tool_result(exc: Exception, settings: RuntimeSettings | None = None) -> CallToolResult:
    raw = f"{type(exc).__name__}: {exc}"
    safe_err = settings.redact_text(raw) if settings is not None else redact_secrets(raw)
    if len(safe_err) > 8000:
        safe_err = safe_err[:8000] + "…"
    return CallToolResult(
        content=[TextContent(type="text", text=safe_err)],
        structured_content={"error": safe_err, "isError": True},
        is_error=True,
    )


def create_mcp_server(
    service: ContentSpaceService | None = None,
    *,
    data_dir: Path | str | None = None,
) -> MCPServer:
    """Create and configure the Antigravity MCPServer instance with UI resource and all 14 tools."""
    svc = service if service is not None else ContentSpaceService(data_dir=data_dir)
    mcp = MCPServer("content-space")

    setattr(mcp, "content_space_service", svc)

    @mcp.resource(
        APP_RESOURCE_URI,
        name="content_space_app_ui",
        title="Content Space Unified Showcase & Creator Hub",
        description="Self-contained SEP-1865 MCP App UI for 8-platform cross-modal content adaptation & engagement.",
        mime_type=APP_MIME_TYPE,
        meta={"ui": {"prefersBorder": False}},
    )
    def read_content_space_app_html() -> str:
        return get_app_html()

    @mcp.tool(
        name="open_content_space",
        title="Open Content Space",
        description=(
            "Open the Content Space 8-platform cross-modal showcase, live analytics, "
            "valuable feedback curator, and persona reply workspace."
        ),
        meta=PANE_META,
    )
    async def open_content_space(tab: str | None = None) -> CallToolResult:
        try:
            payload = await svc.cs_get_dashboard(tab=tab)
            summary = (
                f"Content Space ready: {len(payload['contents'])} Content IR(s), "
                f"{len(payload['artifacts'])} adapted artifacts across 8 platforms, "
                f"{len(payload['curated_feedback'])} curated high-value feedback items."
            )
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_get_dashboard",
        title="Get Content Space Dashboard",
        description="Fetch complete 8-platform Content Space state (contents, artifacts, metrics, replies, personas, routes, sync status, post activities, curated feedback).",
        meta=PANE_META,
    )
    async def cs_get_dashboard() -> CallToolResult:
        try:
            payload = await svc.cs_get_dashboard()
            pending_cnt = sum(1 for r in payload["replies"] if r.get("status") == "pending_review")
            summary = (
                f"Dashboard loaded: {len(payload['contents'])} contents, {len(payload['artifacts'])} artifacts, "
                f"{pending_cnt} pending replies, {len(payload['curated_feedback'])} curated feedback items."
            )
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_estimate_cost",
        title="Estimate Cross-Modal Adaptation Cost",
        description="Pre-flight token and multimodal synthesis cost & feasibility estimate across target platforms.",
    )
    async def cs_estimate_cost(
        title: str = "未命名跨模态创作",
        raw_text: str = "",
        target_platforms: list[str] | None = None,
        video_tier: str = "l1_motion_slides",
        source_modality: str = "article_markdown",
    ) -> CallToolResult:
        try:
            payload = await svc.cs_estimate_cost(
                title=title,
                raw_text=raw_text,
                target_platforms=target_platforms,
                video_tier=video_tier,
                source_modality=source_modality,
            )
            est = payload["estimate"]
            gate_flag = "requires creator approval" if est.get("requires_user_approval") else "within auto-budget"
            summary = (
                f"Estimated cost: ${est['total_estimated_cost_usd']:.4f} "
                f"(tier={est['video_tier']}, threshold=${est['budget_threshold_usd']:.2f}, {gate_flag})."
            )
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_adapt_content",
        title="Adapt Content Across 8 Platforms",
        description="Parse any source modality into Canonical Content IR and synthesize native packages across up to 8 platforms with cost gating.",
    )
    async def cs_adapt_content(
        title: str,
        raw_text: str,
        source_modality: str = "article_markdown",
        target_platforms: list[str] | None = None,
        tags: list[str] | None = None,
        video_tier: str = "l1_motion_slides",
        video_aspect_ratio: str = "16:9",
        approved_high_cost: bool = False,
        allow_live_api: bool = False,
        source_assets: list[dict[str, Any]] | None = None,
        antigravity_model: str | None = None,
        thinking_level: str | None = None,
    ) -> CallToolResult:
        try:
            payload = await svc.cs_adapt_content(
                title=title,
                raw_text=raw_text,
                source_modality=source_modality,
                target_platforms=target_platforms,
                tags=tags,
                video_tier=video_tier,
                video_aspect_ratio=video_aspect_ratio,
                approved_high_cost=approved_high_cost,
                allow_live_api=allow_live_api,
                source_assets=source_assets,
                antigravity_model=antigravity_model,
                thinking_level=thinking_level,
            )
            if payload.get("requires_approval"):
                est = payload["estimate"]
                summary = (
                    f"Budget approval required before running high-cost adaptation "
                    f"(estimated ${est['total_estimated_cost_usd']:.4f} > ${est['budget_threshold_usd']:.2f} or L2 tier)."
                )
            else:
                arts = payload["artifacts"]
                plats = ", ".join(a["platform"] for a in arts)
                ir_title = (payload.get("content_ir") or {}).get("title", title)
                summary = f"Adapted '{ir_title}' into {len(arts)} platform artifact(s): {plats}."
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_publish_artifact",
        title="Publish or Export Platform Artifact",
        description="Publish an adapted artifact via External MCP / Official API or export a local publish-ready asset bundle.",
    )
    async def cs_publish_artifact(artifact_id: str) -> CallToolResult:
        try:
            payload = await svc.cs_publish_artifact(artifact_id=artifact_id)
            pub = payload["publish_result"]
            summary = (
                f"Artifact {pub['artifact_id']} ({pub['platform']}): status={pub['status']} "
                f"via {pub['connector_mode']} -> {pub['destination']}."
            )
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_triage_comment",
        title="Triage Reader Comment & Draft Persona Reply",
        description="Evaluate incoming comment priority/sentiment/risk and generate platform-authentic A/B persona reply drafts.",
    )
    async def cs_triage_comment(
        platform: str,
        author_name: str,
        content: str,
        post_title: str = "",
        post_id: str = "",
        likes: int = 0,
        allow_live_api: bool = False,
    ) -> CallToolResult:
        try:
            payload = await svc.cs_triage_comment(
                platform=platform,
                author_name=author_name,
                content=content,
                post_title=post_title,
                post_id=post_id,
                likes=likes,
                allow_live_api=allow_live_api,
            )
            draft = payload["reply_draft"]
            summary = (
                f"Triaged {platform} comment by {author_name}: "
                f"priority={draft['priority']}, status={draft['status']}, risk={draft['risk_score']:.2f}."
            )
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_decide_reply",
        title="Approve or Ignore Reply Draft",
        description="Approve (with optional edited reply text) or ignore a triaged comment reply draft.",
    )
    async def cs_decide_reply(
        reply_id: str,
        action: str,
        edited_reply: str | None = None,
    ) -> CallToolResult:
        try:
            payload = await svc.cs_decide_reply(
                reply_id=reply_id,
                action=action,
                edited_reply=edited_reply,
            )
            draft = payload["reply_draft"]
            summary = f"Reply draft {reply_id} updated to status={draft['status']}."
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_update_persona",
        title="Update Platform Audience Persona",
        description="Configure autonomy level, style instructions, whitelist patterns, or escalation keywords for a platform persona.",
    )
    async def cs_update_persona(
        platform: str,
        autonomy_level: str | None = None,
        style_instructions: str | None = None,
        auto_reply_whitelist_patterns: list[str] | None = None,
        escalation_keywords: list[str] | None = None,
    ) -> CallToolResult:
        try:
            payload = await svc.cs_update_persona(
                platform=platform,
                autonomy_level=autonomy_level,
                style_instructions=style_instructions,
                auto_reply_whitelist_patterns=auto_reply_whitelist_patterns,
                escalation_keywords=escalation_keywords,
            )
            p = payload["persona"]
            summary = f"Updated persona for {p['platform']} (autonomy_level={p['autonomy_level']})."
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_update_routes",
        title="Update Multi-Model Routes & Antigravity Model Settings",
        description="Configure Antigravity model (Hydrogen, Helium, Neon, Carbon) + thinking intensity (low, medium, high, xhigh), presets, or custom routing rules.",
    )
    async def cs_update_routes(
        routes: list[dict[str, Any]] | None = None,
        preset_name: str | None = None,
        budget_threshold_usd: float | None = None,
        model_mode: str | None = None,
        antigravity_model: str | None = None,
        thinking_level: str | None = None,
    ) -> CallToolResult:
        try:
            payload = await svc.cs_update_routes(
                routes=routes,
                preset_name=preset_name,
                budget_threshold_usd=budget_threshold_usd,
                model_mode=model_mode,
                antigravity_model=antigravity_model,
                thinking_level=thinking_level,
            )
            mode_cfg = payload.get("model_mode_config") or {}
            summary = (
                f"Updated {len(payload['routes'])} model route(s); "
                f"mode={mode_cfg.get('mode', 'antigravity')} ({mode_cfg.get('model', 'gemini-4-hydrogen')} / "
                f"{mode_cfg.get('thinking_level', 'medium')}); "
                f"budget_threshold_usd=${payload['budget_threshold_usd']:.2f}."
            )
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_register_mcp_bridge",
        title="Register External Platform MCP Bridge",
        description="Delegate publishing and optional live metrics for a platform to an external community MCP server.",
    )
    async def cs_register_mcp_bridge(
        platform: str,
        server_name: str,
        command: str,
        args: list[str] | None = None,
        publish_tool_name: str = "publish_post",
        enabled: bool = True,
        env_keys: list[str] | None = None,
        metrics_tool_name: str | None = None,
    ) -> CallToolResult:
        try:
            payload = await svc.cs_register_mcp_bridge(
                platform=platform,
                server_name=server_name,
                command=command,
                args=args,
                publish_tool_name=publish_tool_name,
                enabled=enabled,
                env_keys=env_keys,
                metrics_tool_name=metrics_tool_name,
            )
            summary = f"Registered external MCP bridge '{server_name}' for platform '{platform}' (enabled={enabled})."
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_sync_live_updates",
        title="Sync Live Platform Metrics & New Reader Comments",
        description="Refresh live account/post engagement metrics and ingest/triage fresh reader comments across target platforms.",
    )
    async def cs_sync_live_updates(
        platforms: list[str] | None = None,
        simulate_live_events: bool = True,
    ) -> CallToolResult:
        try:
            payload = await svc.cs_sync_live_updates(
                platforms=platforms,
                simulate_live_events=simulate_live_events,
            )
            st = payload["sync_status"]
            summary = (
                f"Live sync #{st['sync_count']} complete: +{payload['new_views_delta']} views, "
                f"+{payload['new_likes_delta']} likes, +{payload['new_comments_count']} new triaged comment(s)."
            )
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_curate_valuable_feedback",
        title="Curate High-Value Reader Feedback",
        description="Filter out noise/water comments and rank actionable technical questions, suggestions, business leads, and bug reports.",
    )
    async def cs_curate_valuable_feedback(
        platform: str | None = None,
        min_value_score: float = 55,
        limit: int = 25,
        allow_live_api: bool = False,
    ) -> CallToolResult:
        try:
            payload = await svc.cs_curate_valuable_feedback(
                platform=platform,
                min_value_score=min_value_score,
                limit=limit,
                allow_live_api=allow_live_api,
            )
            s = payload["summary"]
            summary = (
                f"Curated {s['valuable_count']} valuable feedback item(s) out of {s['total_scanned']} scanned "
                f"(filtered {s['filtered_noise_count']} noise/low-score items; top_platform={s['top_platform'] or 'n/a'})."
            )
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_send_direct_reply",
        title="Send Direct Reply to Platform Comment",
        description="Sanitize against platform taboo rules and dispatch a direct creator reply to a reader comment.",
    )
    async def cs_send_direct_reply(
        reply_text: str,
        reply_id: str | None = None,
        comment_id: str | None = None,
        platform: str | None = None,
    ) -> CallToolResult:
        try:
            payload = await svc.cs_send_direct_reply(
                reply_text=reply_text,
                reply_id=reply_id,
                comment_id=comment_id,
                platform=platform,
            )
            disp = payload["dispatch_result"]
            draft = payload["reply_draft"]
            summary = (
                f"Direct reply dispatched ({disp['mode']}) for {draft['comment']['platform']} "
                f"comment {draft['comment']['id']} -> status={draft['status']}."
            )
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_get_platform_feed",
        title="Get Unified Platform Feed Slice",
        description="Fetch unified metrics, artifacts, per-post activities, replies, and curated feedback for a single platform or all platforms.",
    )
    async def cs_get_platform_feed(platform: str | None = None) -> CallToolResult:
        try:
            payload = await svc.cs_get_platform_feed(platform=platform)
            label = payload["platform"] or "all"
            summary = (
                f"Platform feed ({label}): {len(payload['artifacts'])} artifacts, "
                f"{len(payload['post_activities'])} post activities, "
                f"{len(payload['curated_feedback'])} curated feedback items."
            )
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_polish_content",
        title="AI Polish Creator Content",
        description="Polish creator text, image-text copy, or video script using the selected Antigravity model and thinking intensity.",
    )
    async def cs_polish_content(
        raw_text: str,
        title: str = "",
        content_kind: str = "text",
        style: str = "natural",
        model: str | None = None,
        thinking_level: str | None = None,
        allow_live_api: bool = True,
    ) -> CallToolResult:
        try:
            payload = await svc.cs_polish_content(
                raw_text=raw_text,
                title=title,
                content_kind=content_kind,
                style=style,
                model=model,
                thinking_level=thinking_level,
                allow_live_api=allow_live_api,
            )
            summary = (
                f"AI polished '{payload['polished_title']}' via {payload['model_used']} "
                f"(thinking={payload['thinking_level']}): {payload['summary_note']}"
            )
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_stage_media",
        title="Stage Uploaded Creator Media Asset",
        description="Validate, decode, and stage an uploaded image, video, or audio asset for multi-platform content adaptation.",
    )
    async def cs_stage_media(
        filename: str,
        mime_type: str = "application/octet-stream",
        data_base64: str = "",
        kind: str | None = None,
        caption: str = "",
    ) -> CallToolResult:
        try:
            payload = await svc.cs_stage_media(
                filename=filename,
                mime_type=mime_type,
                data_base64=data_base64,
                kind=kind,
                caption=caption,
            )
            asset = payload["asset"]
            summary = (
                f"Staged {asset['kind']} asset '{asset['id']}' ({asset['mime_type']}) -> {asset['path']}."
            )
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_refine_artifact",
        title="AI Refine Single-Platform Artifact",
        description="Rewrite or refine a single platform's adapted artifact according to a natural-language instruction and re-validate platform constraints.",
    )
    async def cs_refine_artifact(
        artifact_id: str,
        instruction: str,
        allow_live_api: bool = True,
    ) -> CallToolResult:
        try:
            payload = await svc.cs_refine_artifact(
                artifact_id=artifact_id,
                instruction=instruction,
                allow_live_api=allow_live_api,
            )
            art = payload["artifact"]
            summary = (
                f"Refined {art['platform']} artifact '{art['id']}' via {payload['model_used']}: "
                f"{payload['summary_note']}"
            )
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_export_zip",
        title="Export Multi-Platform Asset Bundle (.zip)",
        description="Package all adapted platform copy, manifests, PNG covers/cards, WAV podcast audio, and MP4 video files for a Content IR into a single organized ZIP archive.",
    )
    async def cs_export_zip(content_id: str | None = None) -> CallToolResult:
        try:
            payload = await svc.cs_export_zip(content_id=content_id)
            summary = (
                f"Exported {payload['file_count']} files ({payload['size_bytes']} bytes) "
                f"for '{payload['content_id']}' -> {payload['zip_path']}."
            )
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_ping_model",
        title="Ping Model Connectivity & Latency",
        description="Test connectivity and measure latency (ms) for the active or specified Antigravity model and thinking intensity (low, medium, high, xhigh).",
    )
    async def cs_ping_model(
        model: str | None = None,
        thinking_level: str | None = None,
        allow_live_api: bool = True,
    ) -> CallToolResult:
        try:
            payload = await svc.cs_ping_model(
                model=model,
                thinking_level=thinking_level,
                allow_live_api=allow_live_api,
            )
            mode_str = "live" if payload["live_connected"] else "local-fallback"
            summary = (
                f"Model ping OK ({mode_str}): model={payload['model_used']}, "
                f"thinking={payload['thinking_level']}, latency={payload['latency_ms']} ms."
            )
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    @mcp.tool(
        name="cs_launch_platform_studio",
        title="Launch Platform Studio Portal & Copy Co-Pilot",
        description="Resolve direct creator portal URLs (publish, comments, analytics, home), X prefilled tweet intent URL, and copy-ready adapted draft fields for any of the 8 platforms.",
    )
    async def cs_launch_platform_studio(
        platform: str,
        destination: str = "publish",
        artifact_id: str | None = None,
    ) -> CallToolResult:
        try:
            payload = await svc.cs_launch_platform_studio(
                platform=platform,
                destination=destination,
                artifact_id=artifact_id,
            )
            summary = (
                f"Platform portal ready for {payload['platform']} ({payload['destination']}): "
                f"{payload['target_url']} (assets={payload['asset_count']})."
            )
            return _build_bounded_tool_result(summary, payload, svc.settings)
        except Exception as exc:
            return _error_tool_result(exc, svc.settings)

    return mcp


def run_stdio_server(data_dir: Path | str | None = None) -> None:
    """Start the Content Space MCP server over UTF-8 stdio transport."""
    _ensure_utf8_console_streams()
    resolved_dir = data_dir if data_dir is not None else os.environ.get("CONTENT_SPACE_DATA_DIR")
    service = ContentSpaceService(data_dir=resolved_dir, eager_seed=False)
    server = create_mcp_server(service=service)
    try:
        server.run(transport="stdio")
    finally:
        service.close()


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for `content-space-mcp`."""
    parser = argparse.ArgumentParser(
        prog="content-space-mcp",
        description="Content Space Antigravity MCP Server & SEP-1865 MCP App (stdio).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Directory for SQLite store, generated media, and export bundles (defaults to CONTENT_SPACE_DATA_DIR or .plugin_data).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    run_stdio_server(data_dir=args.data_dir)


if __name__ == "__main__":
    main()
