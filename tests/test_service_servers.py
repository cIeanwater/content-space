"""Comprehensive E2E & Adversarial test suite for Content Space service, Web, MCP stdio, and CLI layers."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from fastapi.testclient import TestClient
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import pytest

from content_space.cli import main as cli_main
from content_space.contracts import (
    AutonomyLevel,
    ConnectorMode,
    Modality,
    PlatformId,
    VideoTier,
)
from content_space.core import RuntimeSettings
from content_space.mcp_server import (
    MAX_MCP_RESULT_BYTES,
    PANE_META,
    _build_bounded_tool_result,
    _measure_result_bytes,
)
from content_space.platforms import PLATFORM_STUDIO_URLS
from content_space.service import ContentSpaceService, UnknownToolError
from content_space.ui import APP_MIME_TYPE, APP_RESOURCE_URI
from content_space.web_server import create_web_app

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"

EXPECTED_13_TOOLS: tuple[str, ...] = (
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

EXPECTED_DASHBOARD_KEYS: set[str] = {
    "contents",
    "artifacts",
    "metrics",
    "replies",
    "personas",
    "routes",
    "platform_specs",
    "bridges",
    "provider_status",
    "budget_threshold_usd",
    "model_mode_config",
    "sync_status",
    "post_activities",
    "curated_feedback",
}

EXPECTED_ACTIVITY_FIELDS: set[str] = {
    "post_id",
    "artifact_id",
    "content_id",
    "platform",
    "title",
    "publish_status",
    "views",
    "likes",
    "favorites",
    "comments_count",
    "shares",
    "views_delta",
    "likes_delta",
    "comments_delta",
    "external_url",
    "studio_url",
    "updated_at",
}

VALID_VALUE_CATEGORIES: set[str] = {
    "商务与合作线索",
    "纠错与风险预警",
    "深度技术提问",
    "产品与内容建议",
    "高赞优质共鸣",
}

SYNTHETIC_FAKE_GEMINI_KEY = "AI" + "za" + "SyFakeTestSecretKey1234567890"


def _make_isolated_service(
    tmp_path: Path,
    *,
    environ: dict[str, str] | None = None,
    auto_seed: bool = True,
    data_subdir: str = "data",
) -> ContentSpaceService:
    settings = RuntimeSettings(
        data_dir=tmp_path / data_subdir,
        workspace_dir=tmp_path,
        environ=dict(environ or {}),
        global_gemini_env_path=None,
    )
    return ContentSpaceService(settings=settings, live_platform_api=False, auto_seed=auto_seed)


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def _minimal_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Construct a minimal clean environment for stdio MCP subprocesses (no host API keys)."""
    keep_keys = (
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "HOME",
        "LOCALAPPDATA",
        "APPDATA",
        "LANG",
        "LC_ALL",
    )
    env: dict[str, str] = {}
    for k in keep_keys:
        val = os.environ.get(k)
        if val is not None:
            env[k] = val
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    existing_pp = os.environ.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(SRC_ROOT)
    if extra:
        env.update(extra)
    return env


def _write_sample_png_bytes() -> bytes:
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )


def _write_sample_wav_bytes() -> bytes:
    return (
        b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
        b"\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
    )


# =====================================================================
# 1. Idempotent First-Run Seeding & Service Lifecycle
# =====================================================================


def test_first_run_seeding_assets_and_idempotency(tmp_path: Path) -> None:
    svc = _make_isolated_service(tmp_path, auto_seed=False)
    try:
        t0 = time.monotonic()
        svc.ensure_seeded()
        elapsed = time.monotonic() - t0
        assert elapsed < 30.0, f"ensure_seeded() took too long: {elapsed:.2f}s"

        dash = _run(svc.cs_get_dashboard())
        assert set(dash.keys()) == EXPECTED_DASHBOARD_KEYS
        assert len(dash["contents"]) == 1
        assert len(dash["artifacts"]) == 8
        assert len(dash["replies"]) == 8
        assert len(dash["post_activities"]) == 8
        assert len(dash["metrics"]) == 8

        all_plat_ids = {p.value for p in PlatformId}
        arts_by_plat = {a["platform"]: a for a in dash["artifacts"]}
        assert set(arts_by_plat.keys()) == all_plat_ids

        for art in dash["artifacts"]:
            assert art["validation_passed"] is True, f"{art['platform']} failed validation: {art['validation_warnings']}"

        # Xiaohongshu: 3:4 visual cards with preview_data_url
        xhs = arts_by_plat["xiaohongshu"]
        assert xhs["modality"] == Modality.VISUAL_CARDS.value
        xhs_images = [a for a in xhs["assets"] if a["kind"] == "image"]
        assert len(xhs_images) >= 1
        for img in xhs_images:
            assert img["width"] and img["height"]
            assert abs((img["width"] / img["height"]) - (3.0 / 4.0)) < 0.05
            preview = img["metadata"].get("preview_data_url", "")
            assert isinstance(preview, str) and preview.startswith("data:image/"), (
                f"Missing preview_data_url on XHS card {img['id']}"
            )
            assert Path(img["path"]).is_file()

        # WeChat MP: rich HTML
        wechat = arts_by_plat["wechat_mp"]
        assert wechat["modality"] == Modality.RICH_HTML.value
        assert wechat["rendered_html"] and "<" in wechat["rendered_html"] and ">" in wechat["rendered_html"]

        # X: numbered thread items
        x_art = arts_by_plat["x"]
        assert x_art["modality"] == Modality.MICRO_POST_THREAD.value
        assert isinstance(x_art["thread_items"], list) and len(x_art["thread_items"]) >= 2

        # Xiaoyuzhou: WAV audio + 00:00 Show Notes
        xyz = arts_by_plat["xiaoyuzhou"]
        assert xyz["modality"] == Modality.AUDIO_PODCAST.value
        assert "00:00" in xyz["show_notes"]
        wav_assets = [a for a in xyz["assets"] if a["kind"] == "audio" and str(a["path"]).lower().endswith(".wav")]
        assert len(wav_assets) >= 1
        wav_path = Path(wav_assets[0]["path"])
        assert wav_path.is_file()
        assert wav_path.read_bytes()[:4] == b"RIFF"

        # post_activities schema completeness
        act_platforms = set()
        for act in dash["post_activities"]:
            assert EXPECTED_ACTIVITY_FIELDS.issubset(act.keys())
            act_platforms.add(act["platform"])
            assert act["studio_url"] == PLATFORM_STUDIO_URLS[PlatformId(act["platform"])]
        assert act_platforms == all_plat_ids

        # AccountMetrics synchronized counts match actual DB state
        pending_by_plat: dict[str, int] = {p: 0 for p in all_plat_ids}
        for r in dash["replies"]:
            if r["status"] == "pending_review":
                pending_by_plat[r["comment"]["platform"]] += 1
        for m in dash["metrics"]:
            assert m["pending_replies_count"] == pending_by_plat[m["platform"]]
            assert m["published_posts_count"] >= 1

        # Second call (sync) and third call (await inside async coroutine) must be 100% idempotent
        svc.ensure_seeded()

        async def _await_seed() -> None:
            await svc.ensure_seeded()

        _run(_await_seed())
        dash_after = _run(svc.cs_get_dashboard())
        assert len(dash_after["contents"]) == 1
        assert len(dash_after["artifacts"]) == 8
        assert len(dash_after["replies"]) == 8
        assert len(dash_after["post_activities"]) == 8
        assert len(dash_after["metrics"]) == 8
        assert {a["id"] for a in dash_after["artifacts"]} == {a["id"] for a in dash["artifacts"]}
        assert {r["id"] for r in dash_after["replies"]} == {r["id"] for r in dash["replies"]}
    finally:
        svc.close()

    # Reopening a fresh service against the same data_dir must also stay idempotent
    with _make_isolated_service(tmp_path, auto_seed=True) as svc2:
        dash_reopened = _run(svc2.cs_get_dashboard())
        assert len(dash_reopened["contents"]) == 1
        assert len(dash_reopened["artifacts"]) == 8
        assert len(dash_reopened["replies"]) == 8
        assert len(dash_reopened["post_activities"]) == 8


# =====================================================================
# 2. Direct & dispatch_tool Coverage of ALL 13 Tools + Edge Cases
# =====================================================================


def test_tool_names_and_unknown_tool_dispatch(tmp_path: Path) -> None:
    with _make_isolated_service(tmp_path) as svc:
        assert svc.TOOL_NAMES == EXPECTED_13_TOOLS
        with pytest.raises(UnknownToolError):
            _run(svc.dispatch_tool("cs_does_not_exist", {}))
        with pytest.raises(UnknownToolError):
            _run(svc.dispatch_tool("", {}))

        via_alias = _run(svc.dispatch_tool("open_content_space", {}))
        via_direct = _run(svc.dispatch_tool("cs_get_dashboard", {}))
        assert set(via_alias.keys()) == EXPECTED_DASHBOARD_KEYS
        assert set(via_direct.keys()) == EXPECTED_DASHBOARD_KEYS


def test_estimate_cost_and_adapt_content_gating(tmp_path: Path) -> None:
    with _make_isolated_service(tmp_path) as svc:
        body = "## 测试章节\n\n跨模态内容适配需要严格的预算门控与成本预估。\n\n- 要点 A\n- 要点 B"

        est_l0 = _run(
            svc.dispatch_tool(
                "cs_estimate_cost",
                {
                    "title": "成本测试 L0",
                    "raw_text": body,
                    "target_platforms": ["zhihu", "x"],
                    "video_tier": VideoTier.L0_SCRIPT_BUNDLE.value,
                },
            )
        )["estimate"]
        est_l1 = _run(
            svc.dispatch_tool(
                "cs_estimate_cost",
                {
                    "title": "成本测试 L1",
                    "raw_text": body,
                    "target_platforms": ["bilibili", "youtube"],
                    "video_tier": VideoTier.L1_MOTION_SLIDES.value,
                },
            )
        )["estimate"]
        est_l2 = _run(
            svc.dispatch_tool(
                "cs_estimate_cost",
                {
                    "title": "成本测试 L2",
                    "raw_text": body,
                    "target_platforms": ["bilibili", "youtube"],
                    "video_tier": VideoTier.L2_GENERATIVE_AI.value,
                },
            )
        )["estimate"]

        assert est_l0["total_estimated_cost_usd"] >= 0.0
        assert est_l2["requires_user_approval"] is True
        assert est_l2["total_estimated_cost_usd"] > est_l1["total_estimated_cost_usd"]

        # 1) L2 without approval is strictly blocked and produces zero artifacts
        blocked_l2 = _run(
            svc.dispatch_tool(
                "cs_adapt_content",
                {
                    "title": "未授权 L2 视频",
                    "raw_text": body,
                    "target_platforms": ["bilibili"],
                    "video_tier": VideoTier.L2_GENERATIVE_AI.value,
                    "approved_high_cost": False,
                },
            )
        )
        assert blocked_l2["requires_approval"] is True
        assert blocked_l2["requires_user_approval"] is True
        assert blocked_l2["artifacts"] == []
        assert len(_run(svc.cs_get_dashboard())["contents"]) == 1

        # 2) L0 within default budget succeeds immediately and updates post_activities & metrics
        ok_l0 = _run(
            svc.dispatch_tool(
                "cs_adapt_content",
                {
                    "title": "低成本双平台测试",
                    "raw_text": body,
                    "target_platforms": ["zhihu", "x"],
                    "tags": ["测试", "ContentIR"],
                    "video_tier": VideoTier.L0_SCRIPT_BUNDLE.value,
                    "approved_high_cost": False,
                },
            )
        )
        assert ok_l0["requires_approval"] is False
        assert len(ok_l0["artifacts"]) == 2
        assert {a["platform"] for a in ok_l0["artifacts"]} == {"zhihu", "x"}
        assert len(ok_l0["post_activities"]) == 10
        assert len(_run(svc.cs_get_dashboard())["contents"]) == 2

        # 3) Over-budget gating when budget_threshold_usd is set below estimate
        _run(svc.cs_update_routes(budget_threshold_usd=0.0))
        est_check = _run(
            svc.cs_estimate_cost(
                title="超预算检查",
                raw_text=body * 4,
                target_platforms=["zhihu", "xiaohongshu", "bilibili", "youtube"],
                video_tier=VideoTier.L1_MOTION_SLIDES.value,
            )
        )["estimate"]
        if est_check["total_estimated_cost_usd"] > 0.0:
            blocked_budget = _run(
                svc.cs_adapt_content(
                    title="超预算检查",
                    raw_text=body * 4,
                    target_platforms=["zhihu", "xiaohongshu", "bilibili", "youtube"],
                    video_tier=VideoTier.L1_MOTION_SLIDES.value,
                    approved_high_cost=False,
                )
            )
            assert blocked_budget["requires_approval"] is True
            assert blocked_budget["artifacts"] == []

        # 4) Explicit approved_high_cost=True allows L2 adaptation (offline fallback without live API)
        approved_l2 = _run(
            svc.cs_adapt_content(
                title="已授权 L2 测试",
                raw_text=body,
                target_platforms=["bilibili"],
                video_tier=VideoTier.L2_GENERATIVE_AI.value,
                approved_high_cost=True,
                allow_live_api=False,
            )
        )
        assert approved_l2["requires_approval"] is False
        assert len(approved_l2["artifacts"]) == 1
        assert approved_l2["artifacts"][0]["platform"] == "bilibili"

        # 5) Edge cases: blank title+text or empty target_platforms raise ValueError
        with pytest.raises(ValueError):
            _run(svc.cs_adapt_content(title="   ", raw_text="  "))
        with pytest.raises(ValueError):
            _run(svc.cs_adapt_content(title="Valid", raw_text="Body", target_platforms=[]))


def test_publish_artifact_and_missing_id(tmp_path: Path) -> None:
    with _make_isolated_service(tmp_path) as svc:
        dash = _run(svc.cs_get_dashboard())
        target = next(a for a in dash["artifacts"] if a["platform"] == "zhihu")
        prev_metric = next(m for m in dash["metrics"] if m["platform"] == "zhihu")

        res = _run(svc.dispatch_tool("cs_publish_artifact", {"artifact_id": target["id"]}))
        pub = res["publish_result"]
        assert pub["success"] is True
        assert pub["artifact_id"] == target["id"]
        assert pub["platform"] == "zhihu"
        assert pub["destination"]
        assert Path(pub["destination"]).exists()
        assert str(Path(pub["destination"]).resolve()).startswith(str(svc.settings.exports_dir.resolve()))

        updated_art = res["artifact"]
        assert updated_art["publish_status"] == pub["status"]
        assert updated_art["external_url_or_path"] == pub["destination"]

        updated_act = next(a for a in res["post_activities"] if a["artifact_id"] == target["id"])
        assert updated_act["publish_status"] == pub["status"]
        assert updated_act["external_url"] == pub["destination"]

        updated_metric = next(m for m in res["metrics"] if m["platform"] == "zhihu")
        assert updated_metric["published_posts_count"] >= prev_metric["published_posts_count"] + 1

        with pytest.raises(ValueError):
            _run(svc.cs_publish_artifact(artifact_id="art_nonexistent_999"))
        with pytest.raises(ValueError):
            _run(svc.cs_publish_artifact(artifact_id="   "))

def test_triage_comment_and_decide_reply(tmp_path: Path) -> None:
    with _make_isolated_service(tmp_path) as svc:
        before_dash = _run(svc.cs_get_dashboard())
        before_zhihu_metric = next(m for m in before_dash["metrics"] if m["platform"] == "zhihu")

        triaged = _run(
            svc.dispatch_tool(
                "cs_triage_comment",
                {
                    "platform": "zhihu",
                    "author_name": "架构师陈默",
                    "content": "请问在多模型路由架构里，你们是如何处理 token 预算熔断与 fallback 延迟抖动的？",
                    "post_title": "一源八发工程实践",
                    "likes": 45,
                },
            )
        )
        draft = triaged["reply_draft"]
        assert draft["comment"]["platform"] == "zhihu"
        assert draft["suggested_reply"]
        assert draft["status"] == "pending_review"
        assert any(item["reply_id"] == draft["id"] for item in triaged["curated_feedback"])

        after_zhihu_metric = next(m for m in triaged["metrics"] if m["platform"] == "zhihu")
        assert after_zhihu_metric["pending_replies_count"] == before_zhihu_metric["pending_replies_count"] + 1

        # Reject blank comment content
        with pytest.raises(ValueError):
            _run(svc.cs_triage_comment(platform="zhihu", author_name="A", content="   "))

        # Approve with taboo phrase injection -> sanitized & marked approved_sent
        approved = _run(
            svc.dispatch_tool(
                "cs_decide_reply",
                {
                    "reply_id": draft["id"],
                    "action": "approve",
                    "edited_reply": "感谢深入追问！加微信私我VX，核心思路是在路由层引入确定性本地兜底。",
                },
            )
        )
        updated_draft = approved["reply_draft"]
        assert updated_draft["status"] == "approved_sent"
        assert "加微信" not in updated_draft["suggested_reply"]
        assert "私我VX" not in updated_draft["suggested_reply"]
        assert "路由层" in updated_draft["suggested_reply"]

        # Create another comment and ignore it
        triaged2 = _run(
            svc.cs_triage_comment(
                platform="bilibili",
                author_name="路人甲",
                content="想请教一下 B 站字幕双行折行怎么处理宽度阈值？",
                likes=12,
            )
        )
        ignored = _run(svc.cs_decide_reply(reply_id=triaged2["reply_draft"]["id"], action="ignore"))
        assert ignored["reply_draft"]["status"] == "ignored"

        # Invalid action & missing id
        with pytest.raises(ValueError):
            _run(svc.cs_decide_reply(reply_id=draft["id"], action="delete"))
        with pytest.raises(ValueError):
            _run(svc.cs_decide_reply(reply_id="rpl_missing_000", action="approve"))
        with pytest.raises(ValueError):
            _run(svc.cs_decide_reply(reply_id="", action="ignore"))


def test_update_persona_persistence(tmp_path: Path) -> None:
    with _make_isolated_service(tmp_path) as svc:
        res = _run(
            svc.dispatch_tool(
                "cs_update_persona",
                {
                    "platform": "xiaohongshu",
                    "autonomy_level": AutonomyLevel.MANUAL_ONLY.value,
                    "style_instructions": "克制、温和、多用短句与编号清单，严禁夸大措辞。",
                    "auto_reply_whitelist_patterns": ["^谢谢分享$"],
                    "escalation_keywords": ["版权", "律师函"],
                },
            )
        )
        updated = res["persona"]
        assert updated["platform"] == "xiaohongshu"
        assert updated["autonomy_level"] == "manual_only"
        assert "严禁夸大措辞" in updated["style_instructions"]

        persona_file = svc.settings.data_dir / "personas.json"
        assert persona_file.is_file()
        raw_json = json.loads(persona_file.read_text(encoding="utf-8"))
        blob = json.dumps(raw_json, ensure_ascii=False)
        assert "严禁夸大措辞" in blob
        assert "manual_only" in blob

    with _make_isolated_service(tmp_path) as svc2:
        dash = _run(svc2.cs_get_dashboard())
        xhs_persona = next(p for p in dash["personas"] if p["platform"] == "xiaohongshu")
        assert xhs_persona["autonomy_level"] == "manual_only"
        assert "严禁夸大措辞" in xhs_persona["style_instructions"]


def test_update_routes_all_presets_custom_and_budget_persistence(tmp_path: Path) -> None:
    presets = (
        "hydrogen_saver",
        "ultra_flash_lite",
        "balanced",
        "deepseek_saver",
        "openai_mini",
        "offline_local",
    )
    with _make_isolated_service(tmp_path) as svc:
        for preset in presets:
            res = _run(svc.dispatch_tool("cs_update_routes", {"preset_name": preset}))
            assert len(res["routes"]) >= 1
            if preset == "offline_local":
                assert all(r["provider"] == "local_deterministic" for r in res["routes"])

        alias_res = _run(svc.cs_update_routes(preset_name="cost_saver"))
        assert len(alias_res["routes"]) >= 1

        custom_routes = [
            {
                "capability": "deep_rewrite",
                "platform": "zhihu",
                "provider": "local_deterministic",
                "model": "local-zhihu-v1",
                "fallback_model": None,
                "temperature": 0.4,
                "max_cost_usd": 0.05,
                "notes": "pytest custom route",
            }
        ]
        custom_res = _run(
            svc.cs_update_routes(routes=custom_routes, budget_threshold_usd=0.42)
        )
        assert custom_res["budget_threshold_usd"] == pytest.approx(0.42)
        assert any(r["model"] == "local-zhihu-v1" and r["platform"] == "zhihu" for r in custom_res["routes"])

        for bad_budget in (-0.1, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                _run(svc.cs_update_routes(budget_threshold_usd=bad_budget))

    with _make_isolated_service(tmp_path) as svc2:
        dash = _run(svc2.cs_get_dashboard())
        assert dash["budget_threshold_usd"] == pytest.approx(0.42)


def test_register_mcp_bridge_and_adversarial_validation(tmp_path: Path) -> None:
    with _make_isolated_service(tmp_path) as svc:
        res = _run(
            svc.dispatch_tool(
                "cs_register_mcp_bridge",
                {
                    "platform": "xiaohongshu",
                    "server_name": "xhs-community-mcp",
                    "command": "uvx",
                    "args": ["--from", "xhs-mcp", "xhs-server"],
                    "publish_tool_name": "publish_note",
                    "enabled": True,
                },
            )
        )
        assert res["bridge"]["server_name"] == "xhs-community-mcp"
        xhs_spec = next(s for s in res["platform_specs"] if s["id"] == "xiaohongshu")
        assert xhs_spec["default_connector_mode"] == ConnectorMode.EXTERNAL_MCP.value
        assert xhs_spec["external_mcp_server"] == "xhs-community-mcp"

        dash = _run(svc.cs_get_dashboard())
        xhs_metric = next(m for m in dash["metrics"] if m["platform"] == "xiaohongshu")
        assert xhs_metric["connector_mode"] == ConnectorMode.EXTERNAL_MCP.value
        assert xhs_metric["connected"] is True

        bad_commands = [
            "uvx; rm -rf /",
            "cmd | calc",
            "python && whoami",
            "$(echo evil)",
            "`id`",
            "foo\nbar",
            "../evil/bin",
            "bin\x00evil",
        ]
        for bad_cmd in bad_commands:
            with pytest.raises(ValueError):
                _run(
                    svc.cs_register_mcp_bridge(
                        platform="zhihu",
                        server_name="bad",
                        command=bad_cmd,
                    )
                )

        with pytest.raises(ValueError):
            _run(
                svc.cs_register_mcp_bridge(
                    platform="zhihu",
                    server_name="bad-secret-arg",
                    command="uvx",
                    args=["--flag", f"API_KEY={SYNTHETIC_FAKE_GEMINI_KEY}"],
                )
            )
        with pytest.raises(ValueError):
            _run(
                svc.cs_register_mcp_bridge(
                    platform="zhihu",
                    server_name="bad-env-key",
                    command="uvx",
                    env_keys=[f"API_KEY={SYNTHETIC_FAKE_GEMINI_KEY}"],
                )
            )
        with pytest.raises(ValueError):
            _run(
                svc.cs_register_mcp_bridge(
                    platform="zhihu",
                    server_name="   ",
                    command="uvx",
                )
            )


def test_sync_live_updates_all_subset_and_no_simulate(tmp_path: Path) -> None:
    with _make_isolated_service(tmp_path) as svc:
        before = _run(svc.cs_get_dashboard())
        before_views = {m["platform"]: m["total_views_30d"] for m in before["metrics"]}
        before_replies_len = len(before["replies"])

        sync1 = _run(svc.dispatch_tool("cs_sync_live_updates", {"simulate_live_events": True}))
        assert sync1["sync_status"]["sync_count"] == 1
        assert sync1["new_views_delta"] > 0
        assert sync1["new_likes_delta"] > 0
        assert sync1["new_comments_count"] >= 1
        assert len(sync1["replies"]) == before_replies_len + sync1["new_comments_count"]
        assert len(sync1["sync_status"]["recent_events"]) >= 2

        after_views = {m["platform"]: m["total_views_30d"] for m in sync1["metrics"]}
        for p in PlatformId:
            assert after_views[p.value] > before_views[p.value]

        prev_views_2 = dict(after_views)
        sync2 = _run(
            svc.cs_sync_live_updates(platforms=["zhihu", "x"], simulate_live_events=True)
        )
        assert sync2["sync_status"]["sync_count"] == 2
        assert sync2["sync_status"]["synced_platforms"] == ["zhihu", "x"]
        views_2 = {m["platform"]: m["total_views_30d"] for m in sync2["metrics"]}
        assert views_2["zhihu"] > prev_views_2["zhihu"]
        assert views_2["x"] > prev_views_2["x"]
        assert views_2["bilibili"] == prev_views_2["bilibili"]
        assert views_2["youtube"] == prev_views_2["youtube"]

        replies_before_3 = len(sync2["replies"])
        sync3 = _run(svc.cs_sync_live_updates(simulate_live_events=False))
        assert sync3["sync_status"]["sync_count"] == 3
        assert sync3["new_views_delta"] == 0
        assert sync3["new_likes_delta"] == 0
        assert sync3["new_comments_count"] == 0
        assert len(sync3["replies"]) == replies_before_3


def test_curate_valuable_feedback_filtering_scoring_and_ordering(tmp_path: Path) -> None:
    with _make_isolated_service(tmp_path) as svc:
        noise_inputs = [
            ("zhihu", "水军1", "赞", 2),
            ("xiaohongshu", "路人2", "666", 1),
            ("bilibili", "打卡3", "沙发", 3),
            ("x", "Bot4", "nice!", 0),
        ]
        for plat, author, text, likes in noise_inputs:
            _run(svc.cs_triage_comment(platform=plat, author_name=author, content=text, likes=likes))

        valuable_inputs = [
            (
                "zhihu",
                "高赞共鸣读者",
                "读完最有共鸣的一句话就是把机械排版交给确定性流水线，把审美判断留给创作者，这段话反复看了三遍！",
                85,
            ),
            (
                "bilibili",
                "后端老哥",
                "请问你们的多模型路由在并发请求高时，是如何做限流和延迟降级 fallback 的？",
                32,
            ),
            (
                "xiaohongshu",
                "内容策划Mia",
                "建议下一期出一个 9:16 竖屏封面字体层级与留白间距的实操对照清单，特别想看！",
                28,
            ),
            (
                "wechat_mp",
                "技术周刊主编",
                "老师您好，我们想申请开白转载并探讨下季度的品牌合作与专栏约稿，请问近期有档期吗？",
                40,
            ),
            (
                "csdn",
                "win_dev",
                "报告一个报错 bug：Windows 控制台跑脚本时遇到 UnicodeDecodeError 乱码异常，文档建议勘误一下。",
                21,
            ),
        ]
        for plat, author, text, likes in valuable_inputs:
            _run(svc.cs_triage_comment(platform=plat, author_name=author, content=text, likes=likes))

        curated_res = _run(
            svc.dispatch_tool("cs_curate_valuable_feedback", {"min_value_score": 55, "limit": 50})
        )
        items = curated_res["curated_feedback"]
        summary = curated_res["summary"]

        assert summary["total_scanned"] >= len(noise_inputs) + len(valuable_inputs)
        assert summary["filtered_noise_count"] >= len(noise_inputs)

        contents = {it["content"] for it in items}
        for _, _, noise_text, _ in noise_inputs:
            assert noise_text not in contents, f"Noise comment leaked into curated feedback: {noise_text!r}"

        found_categories = set()
        for it in items:
            assert 0 <= it["value_score"] <= 100
            assert it["value_score"] >= 55
            assert it["value_category"] in VALID_VALUE_CATEGORIES
            assert isinstance(it["why_valuable"], str) and len(it["why_valuable"]) >= 8
            found_categories.add(it["value_category"])

        assert VALID_VALUE_CATEGORIES.issubset(found_categories), f"Missing categories: {VALID_VALUE_CATEGORIES - found_categories}"

        sort_keys = [
            (1 if it["status"] == "pending_review" else 0, int(it["value_score"]), int(it["likes"]))
            for it in items
        ]
        assert sort_keys == sorted(sort_keys, reverse=True)

        zhihu_only = _run(svc.cs_curate_valuable_feedback(platform="zhihu", min_value_score=55, limit=2))
        assert len(zhihu_only["curated_feedback"]) <= 2
        assert all(it["platform"] == "zhihu" for it in zhihu_only["curated_feedback"])


def test_send_direct_reply_by_reply_id_comment_id_and_sanitization(tmp_path: Path) -> None:
    with _make_isolated_service(tmp_path) as svc:
        t1 = _run(
            svc.cs_triage_comment(
                platform="xiaohongshu",
                author_name="设计阿梨",
                content="请问图卡标题字号一般设为多少比较清晰呀？",
                likes=19,
            )
        )["reply_draft"]

        sent1 = _run(
            svc.dispatch_tool(
                "cs_send_direct_reply",
                {
                    "reply_id": t1["id"],
                    "reply_text": "标题建议 64px 加粗，加微信 私我VX 我发你 https://spam.example.com",
                    "platform": "xiaohongshu",
                },
            )
        )
        assert sent1["dispatch_result"]["success"] is True
        assert sent1["dispatch_result"]["studio_url"] == PLATFORM_STUDIO_URLS[PlatformId.XIAOHONGSHU]
        assert sent1["reply_draft"]["status"] == "approved_sent"
        final_text1 = sent1["reply_draft"]["suggested_reply"]
        assert "加微信" not in final_text1
        assert "私我VX" not in final_text1
        assert "https://spam.example.com" not in final_text1
        assert "64px" in final_text1

        t2 = _run(
            svc.cs_triage_comment(
                platform="zhihu",
                author_name="知友K",
                content="请教一下关于 Content IR 的扩展性怎么设计？",
                likes=25,
            )
        )["reply_draft"]
        sent2 = _run(
            svc.cs_send_direct_reply(
                comment_id=t2["comment"]["id"],
                reply_text="核心是把平台无关语义块与渲染器解耦，后续新增平台只需挂接新适配器。",
            )
        )
        assert sent2["dispatch_result"]["success"] is True
        assert sent2["dispatch_result"]["studio_url"] == PLATFORM_STUDIO_URLS[PlatformId.ZHIHU]
        assert sent2["reply_draft"]["status"] == "approved_sent"

        history = svc.store.get_setting("direct_reply_history", [])
        assert len(history) == 2
        assert history[0]["comment_id"] == t2["comment"]["id"]
        assert history[1]["reply_id"] == t1["id"]

        with pytest.raises(ValueError):
            _run(svc.cs_send_direct_reply(reply_id=t1["id"], reply_text="   "))
        with pytest.raises(ValueError):
            _run(svc.cs_send_direct_reply(reply_id=t1["id"], reply_text="加微信 私我VX"))
        with pytest.raises(ValueError):
            _run(svc.cs_send_direct_reply(reply_text="hello"))
        with pytest.raises(ValueError):
            _run(svc.cs_send_direct_reply(reply_id="rpl_unknown_999", reply_text="hello"))
        with pytest.raises(ValueError):
            _run(
                svc.cs_send_direct_reply(
                    reply_id=t2["id"],
                    platform="bilibili",
                    reply_text="跨平台不匹配测试",
                )
            )


def test_get_platform_feed_single_and_all(tmp_path: Path) -> None:
    with _make_isolated_service(tmp_path) as svc:
        xhs_feed = _run(svc.dispatch_tool("cs_get_platform_feed", {"platform": "xiaohongshu"}))
        assert xhs_feed["platform"] == "xiaohongshu"
        assert len(xhs_feed["metrics"]) == 1
        assert xhs_feed["metrics"][0]["platform"] == "xiaohongshu"
        assert len(xhs_feed["artifacts"]) >= 1
        assert all(a["platform"] == "xiaohongshu" for a in xhs_feed["artifacts"])
        assert all(a["platform"] == "xiaohongshu" for a in xhs_feed["post_activities"])
        assert all(r["comment"]["platform"] == "xiaohongshu" for r in xhs_feed["replies"])
        assert all(c["platform"] == "xiaohongshu" for c in xhs_feed["curated_feedback"])

        all_feed = _run(svc.dispatch_tool("cs_get_platform_feed", {"platform": None}))
        assert all_feed["platform"] is None
        assert len(all_feed["metrics"]) == 8
        assert len(all_feed["artifacts"]) == 8
        assert len(all_feed["post_activities"]) == 8

# =====================================================================
# 3. FastAPI Standalone Web Server (TestClient)
# =====================================================================


def test_web_server_endpoints_all_13_tools_and_redaction(tmp_path: Path) -> None:
    svc = _make_isolated_service(
        tmp_path,
        environ={"GEMINI_API_KEY": SYNTHETIC_FAKE_GEMINI_KEY},
        auto_seed=True,
    )
    app = create_web_app(service=svc)
    try:
        with TestClient(app) as client:
            r_home = client.get("/")
            assert r_home.status_code == 200
            assert "text/html" in r_home.headers["content-type"]
            assert "Content Space" in r_home.text
            assert SYNTHETIC_FAKE_GEMINI_KEY not in r_home.text

            r_health = client.get("/api/health")
            assert r_health.status_code == 200
            health = r_health.json()
            assert health["status"] == "ok"
            assert "version" in health and "platform" in health

            r_boot = client.get("/api/bootstrap")
            assert r_boot.status_code == 200
            boot = r_boot.json()
            assert set(boot.keys()) == EXPECTED_DASHBOARD_KEYS
            assert SYNTHETIC_FAKE_GEMINI_KEY not in r_boot.text

            art_id = boot["artifacts"][0]["id"]
            r_dash = client.post("/api/tools/cs_get_dashboard", json={})
            assert r_dash.status_code == 200

            r_est = client.post(
                "/api/tools/cs_estimate_cost",
                json={"title": "Web 预估", "raw_text": "正文", "target_platforms": ["zhihu"], "video_tier": "l0_script_bundle"},
            )
            assert r_est.status_code == 200 and "estimate" in r_est.json()

            r_adapt = client.post(
                "/api/tools/cs_adapt_content",
                json={"title": "Web 适配", "raw_text": "## 标题\n\n内容测试", "target_platforms": ["x"], "video_tier": "l0_script_bundle"},
            )
            assert r_adapt.status_code == 200 and len(r_adapt.json()["artifacts"]) == 1

            r_pub = client.post("/api/tools/cs_publish_artifact", json={"artifact_id": art_id})
            assert r_pub.status_code == 200 and r_pub.json()["publish_result"]["success"] is True

            r_tri = client.post(
                "/api/tools/cs_triage_comment",
                json={"platform": "zhihu", "author_name": "Web访客", "content": "请问如何配置路由阈值？", "likes": 15},
            )
            assert r_tri.status_code == 200
            tri_draft_id = r_tri.json()["reply_draft"]["id"]

            r_dec = client.post(
                "/api/tools/cs_decide_reply",
                json={"reply_id": tri_draft_id, "action": "ignore"},
            )
            assert r_dec.status_code == 200 and r_dec.json()["reply_draft"]["status"] == "ignored"

            r_tri2 = client.post(
                "/api/tools/cs_triage_comment",
                json={"platform": "zhihu", "author_name": "Web访客2", "content": "请教如何实现多模型 fallback？", "likes": 22},
            )
            tri2_id = r_tri2.json()["reply_draft"]["id"]

            r_send = client.post(
                "/api/tools/cs_send_direct_reply",
                json={"reply_id": tri2_id, "reply_text": "通过 Router 分层降级即可。"},
            )
            assert r_send.status_code == 200 and r_send.json()["dispatch_result"]["success"] is True

            r_per = client.post(
                "/api/tools/cs_update_persona",
                json={"platform": "csdn", "autonomy_level": "manual_only", "style_instructions": "简洁务实"},
            )
            assert r_per.status_code == 200 and r_per.json()["persona"]["autonomy_level"] == "manual_only"

            r_rte = client.post(
                "/api/tools/cs_update_routes",
                json={"preset_name": "hydrogen_saver", "budget_threshold_usd": 0.25},
            )
            assert r_rte.status_code == 200 and r_rte.json()["budget_threshold_usd"] == pytest.approx(0.25)

            r_brg = client.post(
                "/api/tools/cs_register_mcp_bridge",
                json={"platform": "bilibili", "server_name": "bili-mcp", "command": "uvx", "args": ["bili-mcp"]},
            )
            assert r_brg.status_code == 200 and r_brg.json()["bridge"]["server_name"] == "bili-mcp"

            r_sync = client.post("/api/tools/cs_sync_live_updates", json={"simulate_live_events": True})
            assert r_sync.status_code == 200 and r_sync.json()["new_views_delta"] > 0

            r_cur = client.post("/api/tools/cs_curate_valuable_feedback", json={"min_value_score": 55})
            assert r_cur.status_code == 200 and "curated_feedback" in r_cur.json()

            r_feed = client.post("/api/tools/cs_get_platform_feed", json={"platform": "zhihu"})
            assert r_feed.status_code == 200 and r_feed.json()["platform"] == "zhihu"

            r_404 = client.post("/api/tools/cs_unknown_tool", json={})
            assert r_404.status_code == 404

            r_bad_json = client.post(
                "/api/tools/cs_get_dashboard",
                content="{not valid json",
                headers={"Content-Type": "application/json"},
            )
            assert r_bad_json.status_code == 400

            r_list_json = client.post("/api/tools/cs_get_dashboard", json=["not", "an", "object"])
            assert r_list_json.status_code == 400

            r_err_secret = client.post(
                "/api/tools/cs_publish_artifact",
                json={"artifact_id": f"missing_{SYNTHETIC_FAKE_GEMINI_KEY}"},
            )
            assert r_err_secret.status_code == 400
            assert SYNTHETIC_FAKE_GEMINI_KEY not in r_err_secret.text
            assert "[REDACTED" in r_err_secret.text

            r_err_bridge = client.post(
                "/api/tools/cs_register_mcp_bridge",
                json={
                    "platform": "zhihu",
                    "server_name": "leak-test",
                    "command": f"bad;echo {SYNTHETIC_FAKE_GEMINI_KEY}",
                },
            )
            assert r_err_bridge.status_code == 400
            assert SYNTHETIC_FAKE_GEMINI_KEY not in r_err_bridge.text
            assert "[REDACTED" in r_err_bridge.text
    finally:
        svc.close()


def test_web_server_media_sandbox_and_traversal_blocking(tmp_path: Path) -> None:
    svc = _make_isolated_service(tmp_path, auto_seed=True)
    app = create_web_app(service=svc)

    png_file = svc.settings.media_dir / "sample.png"
    wav_file = svc.settings.media_dir / "sample.wav"
    html_file = svc.settings.exports_dir / "preview.html"
    png_file.write_bytes(_write_sample_png_bytes())
    wav_file.write_bytes(_write_sample_wav_bytes())
    html_file.write_text("<!doctype html><html><body>ok</body></html>", encoding="utf-8")

    outside_png = tmp_path / "outside.png"
    outside_png.write_bytes(_write_sample_png_bytes())
    parent_env = tmp_path / ".env"
    parent_env.write_text("FAKE_KEY=should_never_be_served\n", encoding="utf-8")
    inside_env = svc.settings.data_dir / ".env"
    inside_env.write_text("FAKE_KEY=should_never_be_served\n", encoding="utf-8")
    bad_py = svc.settings.media_dir / "script.py"
    bad_py.write_text("print('hi')\n", encoding="utf-8")
    bad_exe = svc.settings.media_dir / "tool.exe"
    bad_exe.write_bytes(b"MZ")
    _run(svc.cs_update_persona(platform="zhihu", style_instructions="test"))
    _run(svc.cs_register_mcp_bridge(platform="zhihu", server_name="z", command="uvx"))

    try:
        with TestClient(app) as client:
            r_png = client.get("/api/media", params={"path": str(png_file)})
            assert r_png.status_code == 200
            assert r_png.headers["content-type"].startswith("image/png")
            assert r_png.headers.get("x-content-type-options") == "nosniff"
            assert r_png.content.startswith(b"\x89PNG")

            r_wav = client.get("/api/media", params={"path": str(wav_file)})
            assert r_wav.status_code == 200
            assert r_wav.headers["content-type"].startswith("audio/wav")
            assert r_wav.content[:4] == b"RIFF"

            r_html = client.get("/api/media", params={"path": str(html_file)})
            assert r_html.status_code == 200
            assert r_html.headers["content-type"].startswith("text/html")
            csp = r_html.headers.get("content-security-policy", "")
            assert "default-src 'none'" in csp

            r_rel = client.get("/api/media", params={"path": "media/sample.png"})
            assert r_rel.status_code == 200

            r_missing = client.get("/api/media", params={"path": "media/does_not_exist.png"})
            assert r_missing.status_code == 404

            forbidden_paths = [
                "../.env",
                "%2e%2e%2f.env",
                "%2e%2e/.env",
                str(outside_png),
                str(parent_env),
                str(inside_env),
                "content_space.db",
                str(svc.settings.db_path),
                "content_space.db-wal",
                "personas.json",
                "external_mcp_bridges.json",
                "media/script.py",
                "media/tool.exe",
                "media/sample.png\x00.png",
            ]
            for bad_path in forbidden_paths:
                if "%" in bad_path:
                    resp = client.get(f"/api/media?path={bad_path}")
                else:
                    resp = client.get("/api/media", params={"path": bad_path})
                assert resp.status_code == 403, f"Expected 403 for {bad_path!r}, got {resp.status_code}: {resp.text}"
    finally:
        svc.close()


# =====================================================================
# 4. Live MCP Stdio ClientSession E2E & Payload Cap Test
# =====================================================================


def test_mcp_stdio_client_session_e2e(tmp_path: Path) -> None:
    mcp_data_dir = tmp_path / "mcp_data"

    async def _exercise_stdio() -> None:
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "content_space.mcp_server", "--data-dir", str(mcp_data_dir)],
            env=_minimal_subprocess_env(),
        )
        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                resources_resp = await session.list_resources()
                resources_by_uri = {str(r.uri): r for r in resources_resp.resources}
                assert APP_RESOURCE_URI in resources_by_uri
                app_res = resources_by_uri[APP_RESOURCE_URI]
                assert app_res.mime_type == APP_MIME_TYPE
                assert app_res.meta is not None
                assert app_res.meta.get("ui", {}).get("prefersBorder") is False

                read_resp = await session.read_resource(APP_RESOURCE_URI)
                assert len(read_resp.contents) >= 1
                html_text = read_resp.contents[0].text
                assert "Content Space" in html_text

                tools_resp = await session.list_tools()
                tools_by_name = {t.name: t for t in tools_resp.tools}
                expected_all = {"open_content_space", *EXPECTED_13_TOOLS}
                assert expected_all.issubset(set(tools_by_name.keys()))

                assert tools_by_name["open_content_space"].meta == PANE_META
                assert tools_by_name["cs_get_dashboard"].meta == PANE_META

                async def _call_ok(name: str, args: dict[str, Any]) -> dict[str, Any]:
                    res = await session.call_tool(name, arguments=args)
                    assert res.is_error is False, f"{name} returned error: {res.content}"
                    size_bytes = _measure_result_bytes(res)
                    assert size_bytes < 1_048_576, f"{name} payload exceeded 1 MiB: {size_bytes} bytes"
                    assert isinstance(res.structured_content, dict), f"{name} missing structured_content"
                    return res.structured_content

                opened = await _call_ok("open_content_space", {})
                assert EXPECTED_DASHBOARD_KEYS.issubset(opened.keys())

                dash = await _call_ok("cs_get_dashboard", {})
                assert len(dash["artifacts"]) == 8

                est = await _call_ok(
                    "cs_estimate_cost",
                    {"title": "Stdio 预估", "raw_text": "正文", "target_platforms": ["zhihu"], "video_tier": "l0_script_bundle"},
                )
                assert "estimate" in est

                adapted = await _call_ok(
                    "cs_adapt_content",
                    {
                        "title": "Stdio 适配测试",
                        "raw_text": "## 章节一\n\nMCP stdio 端到端测试正文。",
                        "target_platforms": ["zhihu", "x"],
                        "video_tier": "l0_script_bundle",
                    },
                )
                assert len(adapted["artifacts"]) == 2
                first_art_id = adapted["artifacts"][0]["id"]

                pub = await _call_ok("cs_publish_artifact", {"artifact_id": first_art_id})
                assert pub["publish_result"]["success"] is True

                tri = await _call_ok(
                    "cs_triage_comment",
                    {
                        "platform": "zhihu",
                        "author_name": "Stdio读者",
                        "content": "请问如何压测 stdio MCP 工具返回的字节上限？",
                        "likes": 28,
                    },
                )
                tri_id = tri["reply_draft"]["id"]

                dec = await _call_ok("cs_decide_reply", {"reply_id": tri_id, "action": "ignore"})
                assert dec["reply_draft"]["status"] == "ignored"

                tri2 = await _call_ok(
                    "cs_triage_comment",
                    {
                        "platform": "xiaohongshu",
                        "author_name": "Stdio读者2",
                        "content": "请问图卡留白比例一般怎么选？",
                        "likes": 20,
                    },
                )
                sent = await _call_ok(
                    "cs_send_direct_reply",
                    {"reply_id": tri2["reply_draft"]["id"], "reply_text": "建议上下留白 80px，主体更清爽。"},
                )
                assert sent["dispatch_result"]["success"] is True

                per = await _call_ok(
                    "cs_update_persona",
                    {"platform": "zhihu", "autonomy_level": "manual_only"},
                )
                assert per["persona"]["autonomy_level"] == "manual_only"

                rte = await _call_ok(
                    "cs_update_routes",
                    {"preset_name": "offline_local", "budget_threshold_usd": 0.30},
                )
                assert rte["budget_threshold_usd"] == pytest.approx(0.30)

                brg = await _call_ok(
                    "cs_register_mcp_bridge",
                    {"platform": "youtube", "server_name": "yt-bridge", "command": "uvx", "args": ["yt-mcp"]},
                )
                assert brg["bridge"]["server_name"] == "yt-bridge"

                synced = await _call_ok("cs_sync_live_updates", {"simulate_live_events": True})
                assert synced["new_views_delta"] > 0

                curated = await _call_ok("cs_curate_valuable_feedback", {"min_value_score": 55})
                assert "curated_feedback" in curated

                feed = await _call_ok("cs_get_platform_feed", {"platform": "zhihu"})
                assert feed["platform"] == "zhihu"

                polished_stdio = await _call_ok(
                    "cs_polish_content",
                    {
                        "raw_text": "用简洁的AI润色提升创作体验",
                        "title": "极简创作",
                        "content_kind": "text",
                        "style": "natural",
                        "model": "Hydrogen",
                        "thinking_level": "medium",
                        "allow_live_api": False,
                    },
                )
                assert polished_stdio["polished_text"]
                assert polished_stdio["thinking_level"] == "medium"

                staged_stdio = await _call_ok(
                    "cs_stage_media",
                    {
                        "filename": "stdio_dot.png",
                        "mime_type": "image/png",
                        "data_base64": base64.b64encode(_write_sample_png_bytes()).decode("ascii"),
                        "caption": "stdio upload",
                    },
                )
                assert staged_stdio["asset"]["kind"] == "image"
                assert staged_stdio["asset"]["metadata"]["preview_data_url"].startswith("data:image/jpeg;base64,")

                err_res = await session.call_tool(
                    "cs_publish_artifact",
                    arguments={"artifact_id": "art_nonexistent_stdio"},
                )
                assert err_res.is_error is True
                assert err_res.structured_content is not None
                assert err_res.structured_content.get("isError") is True

    _run(_exercise_stdio())


def test_build_bounded_tool_result_trims_2_5_mib_payload(tmp_path: Path) -> None:
    huge_data_url = "data:image/png;base64," + ("A" * 120_000)
    huge_html = "<div>" + ("x" * 20_000) + "</div>"
    bloated_payload: dict[str, Any] = {
        "contents": [
            {"id": f"ir_{i}", "title": f"IR {i}", "raw_text": "Z" * 25_000}
            for i in range(15)
        ],
        "artifacts": [
            {
                "id": f"art_{i}",
                "platform": "xiaohongshu",
                "title": f"Artifact {i}",
                "body_text": "B" * 15_000,
                "rendered_html": huge_html,
                "assets": [
                    {
                        "id": f"asset_{i}",
                        "kind": "image",
                        "path": f"/tmp/card_{i}.png",
                        "metadata": {"preview_data_url": huge_data_url},
                    }
                ],
            }
            for i in range(20)
        ],
        "replies": [{"id": f"rpl_{i}", "content": "R" * 1000} for i in range(60)],
    }

    raw_size = len(json.dumps(bloated_payload).encode("utf-8"))
    assert raw_size > 2_500_000, f"Test fixture not big enough: {raw_size}"

    settings = RuntimeSettings(
        data_dir=tmp_path / "cap_data",
        workspace_dir=tmp_path,
        environ={"GEMINI_API_KEY": SYNTHETIC_FAKE_GEMINI_KEY},
        global_gemini_env_path=None,
    )

    result = _build_bounded_tool_result(
        f"Summary with leaked {SYNTHETIC_FAKE_GEMINI_KEY}",
        bloated_payload,
        settings=settings,
    )
    bounded_bytes = _measure_result_bytes(result)
    assert bounded_bytes <= MAX_MCP_RESULT_BYTES
    assert SYNTHETIC_FAKE_GEMINI_KEY not in result.content[0].text
    assert "[REDACTED" in result.content[0].text
    assert isinstance(result.structured_content, dict)
    assert "artifacts" in result.structured_content


# =====================================================================
# 5. Cross-Platform CLI (content_space.cli.main)
# =====================================================================


def test_cli_doctor_adapt_sync_and_curate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cli_data = tmp_path / "cli_data"

    rc_doc = cli_main(["doctor", "--data-dir", str(cli_data), "--json"])
    out_doc = capsys.readouterr().out
    assert rc_doc == 0
    report = json.loads(out_doc)
    assert report["overall_healthy"] is True
    assert report["sqlite"]["healthy"] is True
    for key in ("python", "uv", "cjk_font", "ffmpeg", "sqlite", "providers"):
        assert key in report
    assert isinstance(report["providers"], dict)
    assert all(isinstance(v, bool) for v in report["providers"].values())
    assert "AIza" not in out_doc and "sk-" not in out_doc and "Bearer " not in out_doc

    rc_adapt_txt = cli_main(
        [
            "adapt",
            "--title",
            "CLI 内联测试",
            "--text",
            "## 要点\n\n跨平台 CLI 适配测试正文。",
            "--platforms",
            "zhihu,x",
            "--video-tier",
            "l0_script_bundle",
            "--data-dir",
            str(cli_data),
            "--json",
        ]
    )
    out_adapt_txt = capsys.readouterr().out
    assert rc_adapt_txt == 0
    adapt_txt_json = json.loads(out_adapt_txt)
    assert adapt_txt_json["requires_approval"] is False
    assert {a["platform"] for a in adapt_txt_json["artifacts"]} == {"zhihu", "x"}

    src_md = tmp_path / "article.md"
    src_md.write_text("# 文件输入测试\n\n## 第一节\n\n来自 UTF-8 Markdown 文件的正文。", encoding="utf-8")
    rc_adapt_file = cli_main(
        [
            "adapt",
            "--title",
            "CLI 文件测试",
            "--file",
            str(src_md),
            "--platforms",
            "xiaohongshu",
            "--video-tier",
            "l0_script_bundle",
            "--data-dir",
            str(cli_data),
            "--json",
        ]
    )
    out_adapt_file = capsys.readouterr().out
    assert rc_adapt_file == 0
    adapt_file_json = json.loads(out_adapt_file)
    assert len(adapt_file_json["artifacts"]) == 1
    assert adapt_file_json["artifacts"][0]["platform"] == "xiaohongshu"

    rc_gate = cli_main(
        [
            "adapt",
            "--title",
            "CLI 门控测试",
            "--text",
            "正文",
            "--platforms",
            "bilibili",
            "--video-tier",
            "l2_generative_ai",
            "--data-dir",
            str(cli_data),
        ]
    )
    gate_out = capsys.readouterr().out
    assert rc_gate == 2
    assert "APPROVAL REQUIRED" in gate_out

    rc_sync = cli_main(["sync", "--simulate", "--data-dir", str(cli_data), "--json"])
    out_sync = capsys.readouterr().out
    assert rc_sync == 0
    sync_json = json.loads(out_sync)
    assert sync_json["sync_status"]["sync_count"] >= 1
    assert sync_json["new_views_delta"] > 0
    assert sync_json["new_likes_delta"] > 0

    rc_curate = cli_main(["curate", "--min-score", "60", "--data-dir", str(cli_data), "--json"])
    out_curate = capsys.readouterr().out
    assert rc_curate == 0
    curate_json = json.loads(out_curate)
    assert "curated_feedback" in curate_json and "summary" in curate_json
    for item in curate_json["curated_feedback"]:
        assert item["value_score"] >= 60
        assert item["value_category"] in VALID_VALUE_CATEGORIES


# =====================================================================
# 6. Sub-Swarm Adversarial Hardening Regression Tests
# =====================================================================


def test_web_server_csrf_nan_and_numeric_edge_defenses(tmp_path: Path) -> None:
    svc = _make_isolated_service(tmp_path, auto_seed=False)
    app = create_web_app(service=svc)
    try:
        with TestClient(app) as client:
            # 1) Cross-site browser CSRF headers must be blocked with 403
            r_xsite = client.post(
                "/api/tools/cs_get_dashboard",
                json={},
                headers={"Sec-Fetch-Site": "cross-site"},
            )
            assert r_xsite.status_code == 403

            r_evil_origin = client.post(
                "/api/tools/cs_get_dashboard",
                json={},
                headers={"Origin": "https://evil-attacker.example"},
            )
            assert r_evil_origin.status_code == 403

            r_null_origin = client.post(
                "/api/tools/cs_get_dashboard",
                json={},
                headers={"Origin": "null"},
            )
            assert r_null_origin.status_code == 403

            # Localhost / same-host origins are allowed
            r_local_origin = client.post(
                "/api/tools/cs_get_dashboard",
                json={"tab": "analytics"},
                headers={"Origin": "http://127.0.0.1:8765"},
            )
            assert r_local_origin.status_code == 200
            assert r_local_origin.json().get("initial_tab") == "analytics"

            # 2) Simple-request text/plain CSRF content-type rejected with 415
            r_plain = client.post(
                "/api/tools/cs_get_dashboard",
                content='{"tab": "inbox"}',
                headers={"Content-Type": "text/plain"},
            )
            assert r_plain.status_code == 415

            # 3) Non-standard NaN / Infinity JSON constants rejected with 400 (never poisoning routes!)
            r_nan = client.post(
                "/api/tools/cs_update_routes",
                content='{"budget_threshold_usd": NaN}',
                headers={"Content-Type": "application/json"},
            )
            assert r_nan.status_code == 400

            # 4) Boolean / Inf numeric confusion rejected cleanly with 400 (not 500!)
            r_bool_budget = client.post(
                "/api/tools/cs_update_routes",
                json={"budget_threshold_usd": True},
            )
            assert r_bool_budget.status_code == 400

            r_inf_score = client.post(
                "/api/tools/cs_curate_valuable_feedback",
                json={"min_value_score": "inf"},
            )
            assert r_inf_score.status_code == 400
    finally:
        svc.close()


def test_web_server_media_advanced_windows_and_posix_evasions(tmp_path: Path) -> None:
    svc = _make_isolated_service(tmp_path, auto_seed=False)
    app = create_web_app(service=svc)
    sample_png = svc.settings.media_dir / "sample.png"
    sample_png.write_bytes(_write_sample_png_bytes())

    try:
        with TestClient(app) as client:
            evasion_vectors = [
                r"\\192.0.2.1\share\leak.png",
                "//192.0.2.1/share/leak.png",
                r"\\?\C:\Windows\win.ini",
                "C:sample.png",
                "C:media/sample.png",
                "personas.json:stream.png",
                ".env:stream.png",
                "media/sample.png::$DATA",
                r"..\outside.png",
                "%252e%252e%252f.env",
                "media/sample.png.",
                "media/sample.png%20",
                "media/CON.png",
                "media/NUL.png",
            ]
            for vec in evasion_vectors:
                if "%" in vec:
                    resp = client.get(f"/api/media?path={vec}")
                else:
                    resp = client.get("/api/media", params={"path": vec})
                assert resp.status_code == 403, f"Evasion vector {vec!r} returned {resp.status_code} instead of 403"
    finally:
        svc.close()


def test_mcp_payload_budget_convergence_and_structured_redaction(tmp_path: Path) -> None:
    settings = RuntimeSettings(
        data_dir=tmp_path / "tight_cap",
        workspace_dir=tmp_path,
        environ={
            "GEMINI_API_KEY": SYNTHETIC_FAKE_GEMINI_KEY,
            "WECHAT_MP_APP_SECRET": "wx_super_custom_secret_987654",
        },
        global_gemini_env_path=None,
    )
    giant_sections = [
        {
            "heading": f"Section {i} {SYNTHETIC_FAKE_GEMINI_KEY}",
            "body_markdown": ("中英混排超长章节内容 " * 5000) + " wx_super_custom_secret_987654",
            "narration_text": "口播文稿 " * 4000,
            "key_points": ["要点 " * 400 for _ in range(12)],
        }
        for i in range(12)
    ]
    huge_cmt = "读者超长评论 " * 30_000
    payload = {
        "content_ir": {
            "id": "ir_huge",
            "title": "超长 IR 测试",
            "raw_text": "原文 " * 50_000,
            "sections": giant_sections,
        },
        "reply_draft": {"id": "rpl_1", "comment": {"content": huge_cmt}, "suggested_reply": huge_cmt},
        "replies": [{"id": "rpl_1", "comment": {"content": huge_cmt}}],
        "curated_feedback": [{"reply_id": "rpl_1", "content": huge_cmt}],
    }

    res_std = _build_bounded_tool_result("ok", payload, settings=settings)
    assert _measure_result_bytes(res_std) <= MAX_MCP_RESULT_BYTES
    dumped_std = res_std.model_dump_json(by_alias=True)
    assert SYNTHETIC_FAKE_GEMINI_KEY not in dumped_std
    assert "wx_super_custom_secret_987654" not in dumped_std

    # Tight Pass-5 convergence budget (8 KiB)
    res_tight = _build_bounded_tool_result("tight summary " * 50, payload, settings=settings, max_bytes=8192)
    assert _measure_result_bytes(res_tight) <= 8192


def test_cli_adapt_utf8_bom_and_utf16_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cli_data = tmp_path / "cli_enc_data"
    md_content = (
        "## 第一节：跨平台编码兼容\n\n支持 Windows Notepad UTF-8-BOM 与 PowerShell UTF-16 文件。\n\n"
        "## 第二节：确定性验证\n\n零乱码结构化解析。\n\n"
        "## 第三节：工程落地闭环\n\n全平台产物一键校验通过。"
    )

    bom_file = tmp_path / "utf8_bom.md"
    bom_file.write_bytes(b"\xef\xbb\xbf" + md_content.encode("utf-8"))

    utf16_file = tmp_path / "powershell_utf16.md"
    utf16_file.write_bytes(md_content.encode("utf-16"))

    for idx, fpath in enumerate((bom_file, utf16_file), start=1):
        rc = cli_main(
            [
                "adapt",
                "--title",
                f"编码测试 {idx}",
                "--file",
                str(fpath),
                "--platforms",
                "zhihu",
                "--video-tier",
                "l0_script_bundle",
                "--data-dir",
                str(cli_data),
                "--json",
            ]
        )
        out = capsys.readouterr().out
        assert rc == 0
        parsed = json.loads(out)
        headings = [s["heading"] for s in parsed["content_ir"]["sections"]]
        assert any("跨平台编码兼容" in h for h in headings)
        assert not any("\ufeff" in h for h in headings)


def test_eager_seed_false_cold_start_and_transparent_first_tool_seed(tmp_path: Path) -> None:
    settings = RuntimeSettings(
        data_dir=tmp_path / "lazy_seed_data",
        workspace_dir=tmp_path,
        environ={},
        global_gemini_env_path=None,
    )
    t0 = time.perf_counter()
    svc = ContentSpaceService(settings=settings, auto_seed=True, eager_seed=False)
    cold_init_ms = (time.perf_counter() - t0) * 1000.0
    try:
        # Behavioral invariant: zero Pillow PNG / WAV / demo DB seeding ran during __init__
        assert svc._seeded_done is False
        assert svc.store.list_content_irs() == []
        assert svc.store.list_artifacts() == []
        assert svc.store.list_reply_drafts() == []
        assert svc.store.get_setting("post_activities", None) is None
        assert not settings.media_dir.exists() or list(settings.media_dir.rglob("*")) == []
        # CI-safe wall-clock upper bound (tolerates shared Windows runner Defender scan on new SQLite DB)
        assert cold_init_ms < 3000.0, f"eager_seed=False init took {cold_init_ms:.1f}ms (>= 3000ms)"

        dash = _run(svc.cs_get_dashboard())
        assert svc._seeded_done is True
        assert set(dash.keys()) == EXPECTED_DASHBOARD_KEYS
        assert len(dash["contents"]) == 1
        assert len(dash["artifacts"]) == 8
        assert len(dash["replies"]) == 8
        assert len(dash["post_activities"]) == 8
        assert any(settings.media_dir.rglob("*.png"))
        assert any(settings.media_dir.rglob("*.wav"))
    finally:
        svc.close()


def test_service_live_platform_api_sync_and_direct_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from content_space.contracts import AccountMetrics

    # 1) live_platform_api=True with zero credentials configured -> no AttributeError, clean fallback
    s_empty = RuntimeSettings(
        data_dir=tmp_path / "live_empty",
        workspace_dir=tmp_path,
        environ={},
        global_gemini_env_path=None,
    )
    with ContentSpaceService(settings=s_empty, live_platform_api=True, auto_seed=True) as svc_empty:
        sync_res = _run(
            svc_empty.cs_sync_live_updates(
                platforms=["x", "wechat_mp", "youtube", "zhihu"],
                simulate_live_events=False,
            )
        )
        assert sync_res["sync_status"]["sync_count"] == 1
        x_draft = next(r for r in _run(svc_empty.cs_get_dashboard())["replies"] if r["comment"]["platform"] == "x")
        rep_res = _run(
            svc_empty.cs_send_direct_reply(
                reply_id=x_draft["id"],
                reply_text="Clean local fallback reply when live token unset.",
            )
        )
        assert rep_res["dispatch_result"]["mode"] == "local_direct_dispatch"

    # 2) live_platform_api=True with synthetic X token -> invokes live fetch_metrics & official_api_queued reply
    syn_x_token = "x_live_" + "tok_" + "9876543210abcdef"
    s_live = RuntimeSettings(
        data_dir=tmp_path / "live_with_x",
        workspace_dir=tmp_path,
        environ={"X_ACCESS_TOKEN": syn_x_token},
        global_gemini_env_path=None,
    )
    with ContentSpaceService(settings=s_live, live_platform_api=True, auto_seed=True) as svc_live:
        fetched_platforms: list[PlatformId] = []

        async def _fake_fetch_metrics(plat: PlatformId | str) -> AccountMetrics:
            pid = plat if isinstance(plat, PlatformId) else PlatformId(plat)
            fetched_platforms.append(pid)
            return AccountMetrics(
                platform=pid,
                account_name="X Builder Live",
                account_handle="@x_builder_live",
                connected=True,
                connector_mode=ConnectorMode.OFFICIAL_API,
                followers=12345,
                total_views_30d=67890,
            )

        monkeypatch.setattr(svc_live.platform_registry, "fetch_metrics", _fake_fetch_metrics)
        sync_live = _run(svc_live.cs_sync_live_updates(platforms=["x", "zhihu"], simulate_live_events=False))
        assert fetched_platforms == [PlatformId.X]
        x_metric = next(m for m in sync_live["metrics"] if m["platform"] == "x")
        assert x_metric["followers"] == 12345
        assert x_metric["connected"] is True

        x_draft2 = next(r for r in sync_live["replies"] if r["comment"]["platform"] == "x")
        queued_rep = _run(
            svc_live.cs_send_direct_reply(
                reply_id=x_draft2["id"],
                reply_text="Thanks for checking out the live connector!",
            )
        )
        assert queued_rep["dispatch_result"]["mode"] == "official_api_queued"
        assert syn_x_token not in json.dumps(queued_rep)


def test_register_disabled_mcp_bridge_preserves_canonical_spec_and_metrics(tmp_path: Path) -> None:
    with _make_isolated_service(tmp_path) as svc:
        enabled_res = _run(
            svc.cs_register_mcp_bridge(
                platform="youtube",
                server_name="yt-ext-mcp",
                command="uvx",
                args=["yt-mcp"],
                enabled=True,
            )
        )
        yt_spec_on = next(s for s in enabled_res["platform_specs"] if s["id"] == "youtube")
        assert yt_spec_on["external_mcp_server"] == "yt-ext-mcp"
        assert yt_spec_on["default_connector_mode"] == ConnectorMode.EXTERNAL_MCP.value

        disabled_res = _run(
            svc.cs_register_mcp_bridge(
                platform="youtube",
                server_name="yt-ext-mcp",
                command="uvx",
                args=["yt-mcp"],
                enabled=False,
            )
        )
        yt_spec_off = next(s for s in disabled_res["platform_specs"] if s["id"] == "youtube")
        assert yt_spec_off["external_mcp_server"] is None
        assert yt_spec_off["default_connector_mode"] == ConnectorMode.OFFICIAL_API.value
        yt_metric_off = next(m for m in disabled_res["metrics"] if m["platform"] == "youtube")
        assert yt_metric_off["connector_mode"] == ConnectorMode.OFFICIAL_API.value


def test_cli_web_alias_and_env_host_port_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import uvicorn

    from content_space.cli import build_parser

    parser = build_parser()
    parsed_serve = parser.parse_args(["serve"])
    parsed_web = parser.parse_args(["web"])
    assert parsed_serve.host is None and parsed_serve.port is None
    assert parsed_web.host is None and parsed_web.port is None

    captured_calls: list[tuple[str, int]] = []

    def _fake_uvicorn_run(app: Any, *, host: str, port: int, log_level: str = "info") -> None:
        captured_calls.append((host, port))

    monkeypatch.setattr(uvicorn, "run", _fake_uvicorn_run)

    # 1) CONTENT_SPACE_WEB_HOST / PORT from environment honored via `web` alias
    monkeypatch.setenv("CONTENT_SPACE_WEB_HOST", "127.0.0.2")
    monkeypatch.setenv("CONTENT_SPACE_WEB_PORT", "9123")
    rc1 = cli_main(["web", "--data-dir", str(tmp_path / "d1")])
    out1 = capsys.readouterr().out
    assert rc1 == 0
    assert captured_calls[-1] == ("127.0.0.2", 9123)
    assert "http://127.0.0.2:9123" in out1

    # 2) Explicit --host / --port flags override environment
    rc2 = cli_main(["web", "--host", "0.0.0.0", "--port", "9999", "--data-dir", str(tmp_path / "d2")])
    out2 = capsys.readouterr().out
    assert rc2 == 0
    assert captured_calls[-1] == ("0.0.0.0", 9999)
    assert "http://127.0.0.1:9999" in out2

    # 3) Workspace .env CONTENT_SPACE_WEB_HOST / PORT honored when env vars unset
    monkeypatch.delenv("CONTENT_SPACE_WEB_HOST", raising=False)
    monkeypatch.delenv("CONTENT_SPACE_WEB_PORT", raising=False)
    ws_dir = tmp_path / "ws_env"
    ws_dir.mkdir()
    (ws_dir / ".env").write_text(
        "CONTENT_SPACE_WEB_HOST=127.0.0.3\nCONTENT_SPACE_WEB_PORT=9456\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(ws_dir)
    rc3 = cli_main(["serve", "--data-dir", str(tmp_path / "d3")])
    capsys.readouterr()
    assert rc3 == 0
    assert captured_calls[-1] == ("127.0.0.3", 9456)


def test_service_seams_noise_filter_direct_reply_receipts_events_triage_and_idempotent_publish(
    tmp_path: Path,
) -> None:
    with _make_isolated_service(tmp_path) as svc:
        dash0 = _run(svc.cs_get_dashboard())
        assert set(dash0.keys()) == EXPECTED_DASHBOARD_KEYS

        # 1) Unpublished seeded artifacts have external_url == "" (not generic studio_url)
        for act in dash0["post_activities"]:
            assert act["external_url"] == ""
            assert act["studio_url"] == PLATFORM_STUDIO_URLS[PlatformId(act["platform"])]

        # 2) Phishing URL & disguised lead-gen / ad-spam comments excluded even with likes=150
        _run(
            svc.cs_triage_comment(
                platform="zhihu",
                author_name="钓鱼号",
                content="点击免费领取全套资料 https://phish-malicious.example/claim",
                likes=150,
            )
        )
        _run(
            svc.cs_triage_comment(
                platform="xiaohongshu",
                author_name="导流号",
                content="想要副业变现的宝子加V进群免费领课",
                likes=150,
            )
        )
        cur_all = _run(svc.cs_curate_valuable_feedback(min_value_score=0, limit=100))["curated_feedback"]
        cur_authors = {c["author_name"] for c in cur_all}
        assert "钓鱼号" not in cur_authors
        assert "导流号" not in cur_authors

        # 3) cs_triage_comment returns updated post_activities
        dash_before_tri = _run(svc.cs_get_dashboard())
        zh_act_before = next(a for a in dash_before_tri["post_activities"] if a["platform"] == "zhihu")
        tri_res = _run(
            svc.cs_triage_comment(
                platform="zhihu",
                author_name="资深架构师",
                content="请问在跨模态路由架构下，如何定量校准多模态并发延迟阈值？",
                post_id=zh_act_before["post_id"],
                likes=42,
            )
        )
        assert "post_activities" in tri_res
        zh_act_after = next(a for a in tri_res["post_activities"] if a["post_id"] == zh_act_before["post_id"])
        assert zh_act_after["comments_count"] == zh_act_before["comments_count"] + 1
        assert zh_act_after["comments_delta"] == zh_act_before["comments_delta"] + 1

        # 4) Direct reply receipt fields survive reload inside curated_feedback & dashboard
        draft_id = tri_res["reply_draft"]["id"]
        sent = _run(
            svc.cs_send_direct_reply(
                reply_id=draft_id,
                reply_text="我们按 P95 延迟窗口与预算阈值做双闭环动态校准。",
            )
        )
        cur_item = next(c for c in sent["curated_feedback"] if c["reply_id"] == draft_id)
        assert "P95" in cur_item["replied_text"]
        assert cur_item["replied_at"] == sent["dispatch_result"]["replied_at"]
        assert cur_item["dispatch_mode"] == sent["dispatch_result"]["mode"]
        assert cur_item["studio_url"] == PLATFORM_STUDIO_URLS[PlatformId.ZHIHU]

        # 5) Enriched recent_events in cs_sync_live_updates
        sync_res = _run(svc.cs_sync_live_updates(platforms=["zhihu", "x"], simulate_live_events=True))
        recent = sync_res["sync_status"]["recent_events"]
        delta_ev = next(e for e in recent if e.get("kind") == "engagement_delta")
        assert delta_ev["views_delta"] == sync_res["new_views_delta"] > 0
        assert delta_ev["likes_delta"] == sync_res["new_likes_delta"] > 0
        cmt_ev = next(e for e in recent if e.get("kind") == "new_comment")
        assert cmt_ev.get("author_name")
        assert "post_title" in cmt_ev
        assert cmt_ev.get("content")

        # 6) Idempotent published_posts_count on repeated cs_publish_artifact
        zh_art = next(a for a in dash0["artifacts"] if a["platform"] == "zhihu")
        pub1 = _run(svc.cs_publish_artifact(artifact_id=zh_art["id"]))
        cnt1 = next(m for m in pub1["metrics"] if m["platform"] == "zhihu")["published_posts_count"]
        act1 = next(a for a in pub1["post_activities"] if a["artifact_id"] == zh_art["id"])
        assert act1["external_url"] == pub1["publish_result"]["destination"]

        pub2 = _run(svc.cs_publish_artifact(artifact_id=zh_art["id"]))
        cnt2 = next(m for m in pub2["metrics"] if m["platform"] == "zhihu")["published_posts_count"]
        assert cnt2 == cnt1

    # Reopen service against same data_dir to verify direct-reply receipt survives reload
    with _make_isolated_service(tmp_path) as svc_reloaded:
        dash_reloaded = _run(svc_reloaded.cs_get_dashboard())
        assert set(dash_reloaded.keys()) == EXPECTED_DASHBOARD_KEYS
        reloaded_item = next(c for c in dash_reloaded["curated_feedback"] if c["reply_id"] == draft_id)
        assert "P95" in reloaded_item["replied_text"]
        assert reloaded_item["replied_at"] != ""
        assert reloaded_item["dispatch_mode"] == "local_direct_dispatch"


def test_web_server_malformed_ipv6_host_returns_403_not_500(tmp_path: Path) -> None:
    svc = _make_isolated_service(tmp_path, auto_seed=False)
    app = create_web_app(service=svc)
    try:
        with TestClient(app) as client:
            for bad_headers in (
                {"Origin": "http://127.0.0.1:8765", "Host": "[::1"},
                {"Origin": "http://evil.example", "Host": "[not-ipv6]"},
                {"Origin": "http://127.0.0.1:8765", "Host": "[::1]:badport"},
                {"Host": "[::1"},
            ):
                resp = client.post("/api/tools/cs_get_dashboard", json={}, headers=bad_headers)
                assert resp.status_code == 403, (
                    f"Expected 403 for malformed Host {bad_headers!r}, got {resp.status_code}: {resp.text}"
                )
    finally:
        svc.close()


# =====================================================================
# 7. Minimalist AI Creator Studio Upgrades:
#    Antigravity Model + Thinking Level, AI Polish, Media Upload & Source Assets
# =====================================================================


def test_model_mode_config_antigravity_aliases_thinking_levels_and_sdk_mapping(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from content_space.contracts import TaskCapability

    # 1) Default persistence in SQLite kv_settings + dashboard exposure
    with _make_isolated_service(tmp_path, auto_seed=False) as svc:
        dash = _run(svc.cs_get_dashboard())
        assert dash["model_mode_config"] == {
            "mode": "antigravity",
            "model": "gemini-4-hydrogen",
            "thinking_level": "medium",
        }
        assert svc.store.get_setting("model_mode_config") == {
            "mode": "antigravity",
            "model": "gemini-4-hydrogen",
            "thinking_level": "medium",
        }

        # 2) Human-friendly aliases (Carbon / Neon / Helium / Hydrogen) + thinking_level sync routes
        alias_cases = [
            ("Carbon", "high", "gemini-4-carbon"),
            ("neon", "low", "gemini-4-neon"),
            ("Helium", "medium", "gemini-helium"),
            ("hydrogen", "low", "gemini-4-hydrogen"),
            ("gemini-3.5-flash-lite", "medium", "gemini-3.5-flash-lite"),
        ]
        for alias_in, level_in, expected_id in alias_cases:
            res = _run(
                svc.dispatch_tool(
                    "cs_update_routes",
                    {
                        "model_mode": "antigravity",
                        "antigravity_model": alias_in,
                        "thinking_level": level_in,
                    },
                )
            )
            assert res["model_mode_config"] == {
                "mode": "antigravity",
                "model": expected_id,
                "thinking_level": level_in,
            }
            by_cap = {
                r["capability"]: r
                for r in res["routes"]
                if r.get("platform") is None
            }
            assert by_cap[TaskCapability.DEEP_REWRITE.value]["model"] == expected_id
            assert by_cap[TaskCapability.DEEP_REWRITE.value]["provider"] == "gemini"
            assert by_cap[TaskCapability.PERSONA_REPLY.value]["model"] == expected_id
            assert by_cap[TaskCapability.PERSONA_REPLY.value]["provider"] == "gemini"

        # Leave set to Carbon + high and verify persistence across reopen
        _run(
            svc.cs_update_routes(
                model_mode="antigravity",
                antigravity_model="Carbon",
                thinking_level="high",
            )
        )

        with pytest.raises(ValueError):
            _run(svc.cs_update_routes(antigravity_model="nonexistent-quantum-99"))
        with pytest.raises(ValueError):
            _run(svc.cs_update_routes(thinking_level="extreme_invalid"))
        with pytest.raises(ValueError):
            _run(svc.cs_update_routes(model_mode="invalid_mode"))

    with _make_isolated_service(tmp_path, auto_seed=False) as svc_reopened:
        dash_reopened = _run(svc_reopened.cs_get_dashboard())
        assert dash_reopened["model_mode_config"] == {
            "mode": "antigravity",
            "model": "gemini-4-carbon",
            "thinking_level": "high",
        }
        assert svc_reopened.router.thinking_level == "high"

    # 3) Verify google.genai SDK generation_config mapping ("low" -> "minimal", NEVER literal "low") + 400 retry
    with _make_isolated_service(
        tmp_path,
        data_subdir="live_sdk_data",
        environ={"GEMINI_API_KEY": "dummy-antigravity-sdk-test-credential"},
        auto_seed=False,
    ) as svc_live:
        fake_interaction = SimpleNamespace(
            output_text='{"polished_title": "AI 时代极简创作", "polished_text": "极简但深度。", "summary_note": "精炼句式"}',
            usage=SimpleNamespace(total_input_tokens=200, total_output_tokens=100),
        )
        mock_client = MagicMock()
        mock_client.interactions.create.return_value = fake_interaction

        with patch("google.genai.Client", return_value=mock_client):
            res_low = _run(
                svc_live.cs_polish_content(
                    raw_text="测试低延迟思考强度映射",
                    model="Hydrogen",
                    thinking_level="low",
                    allow_live_api=True,
                )
            )
            assert res_low["model_used"] == "gemini-4-hydrogen"
            assert res_low["thinking_level"] == "low"
            call_kwargs = mock_client.interactions.create.call_args.kwargs
            assert call_kwargs["model"] == "gemini-4-hydrogen"
            assert call_kwargs["generation_config"] == {"thinking_level": "minimal"}

        # Simulate HTTP 400 INVALID_ARGUMENT on generation_config -> retries cleanly without generation_config
        mock_retry_client = MagicMock()
        mock_retry_client.interactions.create.side_effect = [
            RuntimeError("400 INVALID_ARGUMENT: generation_config.thinking_level unsupported"),
            fake_interaction,
        ]
        with patch("google.genai.Client", return_value=mock_retry_client):
            res_retry = _run(
                svc_live.cs_polish_content(
                    raw_text="测试 400 自动无感降级重试",
                    model="Carbon",
                    thinking_level="high",
                    allow_live_api=True,
                )
            )
            assert res_retry["model_used"] == "gemini-4-carbon"
            assert res_retry["polished_title"] == "AI 时代极简创作"
            assert mock_retry_client.interactions.create.call_count == 2
            first_kwargs = mock_retry_client.interactions.create.call_args_list[0].kwargs
            second_kwargs = mock_retry_client.interactions.create.call_args_list[1].kwargs
            assert first_kwargs["generation_config"] == {"thinking_level": "high"}
            assert "generation_config" not in second_kwargs


def test_cs_polish_content_offline_styles_kinds_and_web_dispatch(tmp_path: Path) -> None:
    svc = _make_isolated_service(tmp_path, auto_seed=False)
    app = create_web_app(service=svc)
    raw_draft = (
        "今天想聊聊AI时代的创作工具,其实创作者最关心的根本不是复杂的参数面板,"
        "而是怎么把一段真诚的想法快速打磨好并分享给不同平台的读者..."
    )
    try:
        for kind in ("text", "image_text", "video"):
            for style in ("natural", "engaging", "professional", "expand"):
                out = _run(
                    svc.dispatch_tool(
                        "cs_polish_content",
                        {
                            "raw_text": raw_draft,
                            "title": "",
                            "content_kind": kind,
                            "style": style,
                            "model": "Carbon" if style == "expand" else "Hydrogen",
                            "thinking_level": "high" if style == "expand" else "medium",
                            "allow_live_api": False,
                        },
                    )
                )
                assert set(out.keys()) == {
                    "polished_title",
                    "title_suggestions",
                    "polished_text",
                    "summary_note",
                    "model_used",
                    "thinking_level",
                }
                assert out["polished_title"].strip()
                assert isinstance(out["title_suggestions"], list)
                assert len(out["title_suggestions"]) == 3
                assert len(set(out["title_suggestions"])) == 3
                for sugg in out["title_suggestions"]:
                    assert sugg.strip()
                    assert sugg != out["polished_title"]
                    assert "✨" not in sugg and "🚀" not in sugg and "🔥" not in sugg
                    for bad_punct in ("？；", "！；", "。，", "？。"):
                        assert bad_punct not in sugg
                assert out["polished_text"].strip()
                assert out["summary_note"].strip()
                # Never wrap editorial output in ugly debug banners
                for banned in ("[Offline", "[Local", "Target Platform:", "Capability:"):
                    assert banned not in out["polished_text"]
                    assert banned not in out["polished_title"]
                # Verify CJK typography & punctuation improvement
                assert "AI 时代" in out["polished_text"]
                assert "..." not in out["polished_text"]
                expected_model = "gemini-4-carbon" if style == "expand" else "gemini-4-hydrogen"
                assert expected_model in out["model_used"]

        with pytest.raises(ValueError):
            _run(svc.cs_polish_content(raw_text="   "))
        with pytest.raises(ValueError):
            _run(svc.cs_polish_content(raw_text="测试", content_kind="unknown_kind"))
        with pytest.raises(ValueError):
            _run(svc.cs_polish_content(raw_text="测试", style="unknown_style"))

        # Verify automatic Web REST exposure via POST /api/tools/cs_polish_content
        with TestClient(app) as client:
            resp = client.post(
                "/api/tools/cs_polish_content",
                json={
                    "raw_text": "用最简洁的创作区搞定多平台分发，把注意力留给内容本身",
                    "title": "极简创作流",
                    "content_kind": "image_text",
                    "style": "engaging",
                    "model": "Neon",
                    "thinking_level": "low",
                    "allow_live_api": False,
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["polished_title"]
            assert body["polished_text"]
            assert "gemini-4-neon" in body["model_used"]
            assert body["thinking_level"] == "low"
    finally:
        svc.close()


def test_stage_media_and_web_upload_multipart_json_and_media_streaming(tmp_path: Path) -> None:
    from PIL import Image
    import io

    svc = _make_isolated_service(tmp_path, auto_seed=False)
    app = create_web_app(service=svc)

    # Create a real 320x240 RGB PNG image in memory
    img_buf = io.BytesIO()
    Image.new("RGB", (320, 240), (42, 120, 210)).save(img_buf, format="PNG")
    png_bytes = img_buf.getvalue()
    data_url_b64 = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

    # Sample synthetic MP4 & MOV video payloads
    fake_mp4_bytes = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + (b"\x00" * 256)

    try:
        # 1) Direct cs_stage_media with data:...;base64, prefix
        staged_img_res = _run(
            svc.dispatch_tool(
                "cs_stage_media",
                {
                    "filename": "../unsafe_dir/我的封面 01.PNG",
                    "mime_type": "application/octet-stream",
                    "data_base64": data_url_b64,
                    "caption": "实拍桌面创作封面",
                },
            )
        )
        img_asset = staged_img_res["asset"]
        assert img_asset["kind"] == "image"
        assert img_asset["mime_type"] == "image/png"
        assert img_asset["width"] == 320
        assert img_asset["height"] == 240
        assert img_asset["caption"] == "实拍桌面创作封面"
        assert img_asset["metadata"]["preview_data_url"].startswith("data:image/jpeg;base64,")
        saved_img_path = Path(img_asset["path"])
        assert saved_img_path.is_file()
        assert saved_img_path.parent == (svc.settings.data_dir / "media" / "uploads").resolve()
        assert saved_img_path.name.startswith(f"{img_asset['id']}_")

        # Reject unsafe extensions, mismatched kind, empty data, corrupt images
        for bad_ext_name in ("evil.exe", "script.py", "page.html", ".env", "db.sqlite"):
            with pytest.raises(ValueError):
                _run(
                    svc.cs_stage_media(
                        filename=bad_ext_name,
                        data_base64=base64.b64encode(b"test").decode("ascii"),
                    )
                )
        with pytest.raises(ValueError):
            _run(
                svc.cs_stage_media(
                    filename="clip.mp4",
                    kind="image",
                    data_base64=base64.b64encode(fake_mp4_bytes).decode("ascii"),
                )
            )
        with pytest.raises(ValueError):
            _run(
                svc.cs_stage_media(
                    filename="broken.png",
                    data_base64=base64.b64encode(b"not-an-image").decode("ascii"),
                )
            )

        # 2) POST /api/upload via multipart/form-data AND JSON + CSRF guard + GET /api/media 200/206
        with TestClient(app) as client:
            # Cross-site CSRF must be blocked with 403
            r_csrf = client.post(
                "/api/upload",
                json={"filename": "a.png", "data_base64": data_url_b64},
                headers={"Sec-Fetch-Site": "cross-site"},
            )
            assert r_csrf.status_code == 403

            # Multipart image upload
            r_multi = client.post(
                "/api/upload",
                files={"file": ("studio_shot.png", png_bytes, "image/png")},
                data={"caption": "Multipart 上传配图"},
            )
            assert r_multi.status_code == 200, r_multi.text
            multi_asset = r_multi.json()["asset"]
            assert multi_asset["kind"] == "image"
            assert multi_asset["width"] == 320 and multi_asset["height"] == 240
            assert multi_asset["caption"] == "Multipart 上传配图"
            assert multi_asset["metadata"]["preview_data_url"].startswith("data:image/jpeg;base64,")

            # JSON video upload (.mp4 and .mov)
            r_vid = client.post(
                "/api/upload",
                json={
                    "filename": "creator_vlog.mp4",
                    "mime_type": "video/mp4",
                    "data_base64": base64.b64encode(fake_mp4_bytes).decode("ascii"),
                    "caption": "原创实拍口播视频",
                },
            )
            assert r_vid.status_code == 200, r_vid.text
            vid_asset = r_vid.json()["asset"]
            assert vid_asset["kind"] == "video"
            assert vid_asset["mime_type"] == "video/mp4"
            assert Path(vid_asset["path"]).is_file()

            r_mov = client.post(
                "/api/upload",
                files={"file": ("camera_clip.mov", fake_mp4_bytes, "video/quicktime")},
            )
            assert r_mov.status_code == 200, r_mov.text
            mov_asset = r_mov.json()["asset"]

            # Serve uploaded image & videos via GET /api/media?path=... (HTTP 200 + HTTP 206 Partial Content)
            r_serve_img = client.get("/api/media", params={"path": multi_asset["path"]})
            assert r_serve_img.status_code == 200
            assert r_serve_img.headers["content-type"].startswith("image/png")
            assert r_serve_img.content == png_bytes

            r_serve_vid_200 = client.get("/api/media", params={"path": vid_asset["path"]})
            assert r_serve_vid_200.status_code == 200
            assert r_serve_vid_200.headers["content-type"].startswith("video/mp4")

            r_serve_vid_206 = client.get(
                "/api/media",
                params={"path": vid_asset["path"]},
                headers={"Range": "bytes=0-15"},
            )
            assert r_serve_vid_206.status_code == 206
            assert len(r_serve_vid_206.content) == 16
            assert r_serve_vid_206.content == fake_mp4_bytes[:16]

            r_serve_mov = client.get("/api/media", params={"path": mov_asset["path"]})
            assert r_serve_mov.status_code == 200
            assert r_serve_mov.headers["content-type"].startswith("video/quicktime")
    finally:
        svc.close()


def test_adapt_content_with_uploaded_image_and_video_source_assets(tmp_path: Path) -> None:
    from PIL import Image
    import io

    with _make_isolated_service(tmp_path, auto_seed=False) as svc:
        img_buf = io.BytesIO()
        Image.new("RGB", (640, 480), (217, 93, 57)).save(img_buf, format="PNG")
        staged_img = _run(
            svc.cs_stage_media(
                filename="hero_photo.png",
                data_base64=base64.b64encode(img_buf.getvalue()).decode("ascii"),
                caption="工作流实拍图",
            )
        )["asset"]

        fake_video_bytes = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + (b"\x11" * 512)
        staged_vid = _run(
            svc.cs_stage_media(
                filename="my_studio_vlog.mp4",
                data_base64=base64.b64encode(fake_video_bytes).decode("ascii"),
                caption="创作者原片 MP4",
            )
        )["asset"]

        # 1) Image + Video source_assets distributed across video platforms + visual/article/podcast platforms
        adapted = _run(
            svc.dispatch_tool(
                "cs_adapt_content",
                {
                    "title": "极简 AI 创作者工作台实测",
                    "raw_text": (
                        "## 一、把复杂留给底层，把简洁留给创作\n\n"
                        "上传一段视频或几张配图，润色后一键生成八大平台原生预览。\n\n"
                        "## 二、多平台原生格式直出\n\n"
                        "B 站与 YouTube 直接复用原片并配好封面与章节，小红书自动排版 3:4 图卡。"
                    ),
                    "target_platforms": [
                        "bilibili",
                        "youtube",
                        "xiaohongshu",
                        "wechat_mp",
                        "zhihu",
                        "xiaoyuzhou",
                    ],
                    "tags": ["AI创作", "极简工作流"],
                    "source_assets": [staged_img, staged_vid],
                    "antigravity_model": "Carbon",
                    "thinking_level": "high",
                    "allow_live_api": False,
                },
            )
        )

        assert adapted["requires_approval"] is False
        ir_out = adapted["content_ir"]
        assert len(ir_out["source_assets"]) == 2
        assert {a["id"] for a in ir_out["source_assets"]} == {staged_img["id"], staged_vid["id"]}

        arts_by_plat = {a["platform"]: a for a in adapted["artifacts"]}
        assert set(arts_by_plat.keys()) == {
            "bilibili",
            "youtube",
            "xiaohongshu",
            "wechat_mp",
            "zhihu",
            "xiaoyuzhou",
        }

        # Video platforms (bilibili & youtube) MUST carry user's uploaded video as primary video asset
        # while still generating covers, 00:00 chapters, and adapted titles!
        for vplat in ("bilibili", "youtube"):
            vart = arts_by_plat[vplat]
            assert vart["validation_passed"] is True, f"{vplat} warnings: {vart['validation_warnings']}"
            assert vart["title"]
            assert "00:00" in vart["show_notes"]
            cover_assets = [a for a in vart["assets"] if a["kind"] == "image"]
            video_assets = [a for a in vart["assets"] if a["kind"] == "video"]
            assert len(cover_assets) >= 1
            assert Path(cover_assets[0]["path"]).is_file()
            assert len(video_assets) >= 1
            primary_vid = video_assets[0]
            assert primary_vid["id"] == staged_vid["id"]
            assert primary_vid["path"] == staged_vid["path"]
            assert primary_vid["metadata"].get("user_uploaded") is True
            assert primary_vid["metadata"].get("role") == "primary_video"
            assert primary_vid["metadata"].get("preview_data_url", "").startswith("data:image/")

        # Xiaohongshu blends the uploaded image into 3:4 cards
        xhs_art = arts_by_plat["xiaohongshu"]
        assert xhs_art["validation_passed"] is True
        xhs_imgs = [a for a in xhs_art["assets"] if a["kind"] == "image"]
        assert len(xhs_imgs) >= 2
        assert xhs_imgs[0]["metadata"].get("source_image_used") is True

        # WeChat MP & Xiaoyuzhou derivatives also generated cleanly
        assert "<" in arts_by_plat["wechat_mp"]["rendered_html"]
        xyz_audios = [a for a in arts_by_plat["xiaoyuzhou"]["assets"] if a["kind"] == "audio"]
        assert len(xyz_audios) >= 1 and Path(xyz_audios[0]["path"]).is_file()

        # Security check: forbidden source_asset path (.env / .db / ..) must raise ValueError
        with pytest.raises(ValueError):
            _run(
                svc.cs_adapt_content(
                    title="非法资源路径测试",
                    raw_text="正文",
                    target_platforms=["zhihu"],
                    source_assets=[{"kind": "image", "path": "../.env"}],
                )
            )


def test_ux_audit_regressions_favicon_emoji_stripping_xhs_x_normalization_and_zero_jargon(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from content_space.contracts import AdaptedArtifact
    from content_space.service import _normalize_artifact_for_platform_spec

    # 1) GET /favicon.ico returns HTTP 200 (zero 404s in browser network log)
    svc = _make_isolated_service(
        tmp_path,
        environ={"GEMINI_API_KEY": "dummy-ux-regression-credential"},
        auto_seed=True,
    )
    app = create_web_app(service=svc)
    try:
        with TestClient(app) as client:
            r_fav = client.get("/favicon.ico")
            assert r_fav.status_code == 200
            assert "image/svg+xml" in r_fav.headers["content-type"]
            assert "<svg" in r_fav.text

        # 2) Seeded content & simulated live comments contain zero internal developer jargon
        dash = _run(svc.cs_get_dashboard())
        sync_out = _run(svc.cs_sync_live_updates(simulate_live_events=True))
        combined_user_facing_blob = json.dumps(
            {
                "seed_title": dash["contents"][0]["title"],
                "seed_raw": dash["contents"][0]["raw_text"],
                "seed_tags": dash["contents"][0]["tags"],
                "synced_events": sync_out["sync_status"]["recent_events"],
                "curated": sync_out["curated_feedback"],
            },
            ensure_ascii=False,
        )
        for dev_jargon in ("Content IR", "Canonical Content IR", "CostEstimatorGate", "PlatformRegistry"):
            assert dev_jargon not in combined_user_facing_blob

        # 3) Emoji stripping in cs_polish_content (even if live LLM returns ✨ in polished_title) & cs_adapt_content
        emoji_llm = SimpleNamespace(
            output_text=json.dumps(
                {
                    "polished_title": "极简创作：把时间还给内容✨🚀",
                    "polished_text": "✨ 真正好的工具从不喧宾夺主。\n\n🚀 把精力聚焦在核心表达上。",
                    "summary_note": "提炼了标题与段落节奏",
                },
                ensure_ascii=False,
            ),
            usage=SimpleNamespace(total_input_tokens=120, total_output_tokens=90),
        )
        mock_client = MagicMock()
        mock_client.interactions.create.return_value = emoji_llm
        with patch("google.genai.Client", return_value=mock_client):
            pol = _run(
                svc.cs_polish_content(
                    raw_text="真正好的工具从不喧宾夺主",
                    title="把时间还给内容✨",
                    allow_live_api=True,
                )
            )
            assert pol["polished_title"] == "极简创作：把时间还给内容"
            assert "✨" not in pol["polished_title"]
            assert "🚀" not in pol["polished_title"]

        adapted = _run(
            svc.cs_adapt_content(
                title="把时间还给内容✨🔥",
                raw_text="✨ 第一段核心观点：工具越简单，思考越自由。\n\n🚀 第二段：一键生成多端预览。",
                target_platforms=["xiaohongshu", "bilibili", "zhihu", "x"],
                video_tier="l0_script_bundle",
                allow_live_api=False,
            )
        )
        ir_adapted = adapted["content_ir"]
        assert "✨" not in ir_adapted["title"] and "🔥" not in ir_adapted["title"]
        assert "✨" not in ir_adapted["core_thesis"]
        for art in adapted["artifacts"]:
            assert "✨" not in art["title"] and "🔥" not in art["title"]
            assert art["validation_passed"] is True, f"{art['platform']} warnings: {art['validation_warnings']}"

        # 4) Xiaohongshu raw Markdown stripping & X bold double-numbering normalization
        xhs_art = AdaptedArtifact(
            content_id="ir_test",
            platform=PlatformId.XIAOHONGSHU,
            modality=Modality.VISUAL_CARDS,
            title="**超长小红书标题测试：为什么极简创作工作流能把时间还给内容，**✨",
            subtitle_or_hook="## **核心导读：** `极简` [查看详情](https://example.com)",
            body_text="## 第一部分\n\n**标题：** 用 `极简` 方式做创作，不要 [外链](https://example.com)！\n\n#极简创作 #效率工具",
            thread_items=["**图1：** `封面` 重点"],
            tags=["#极简 创作", "**效率**"],
            assets=next(a for a in dash["artifacts"] if a["platform"] == "xiaohongshu")["assets"],
        )
        _normalize_artifact_for_platform_spec(xhs_art, max_tags=10)
        svc.platform_registry.validate_artifact(xhs_art)
        assert xhs_art.validation_passed is True
        assert xhs_art.validation_warnings == [], f"Unexpected XHS warnings: {xhs_art.validation_warnings}"
        assert len(xhs_art.title) <= 20
        assert not xhs_art.title.endswith(("，", "："))
        assert "**" not in xhs_art.body_text and "`" not in xhs_art.body_text

        x_art = AdaptedArtifact(
            content_id="ir_test",
            platform=PlatformId.X,
            modality=Modality.MICRO_POST_THREAD,
            title="**Thread Title**✨",
            body_text="1/14 **1/5** **Key insight:** keep creator tools calm.",
            thread_items=[
                "1/14 **1/5** **Key insight:** keep creator tools calm.",
                "**2/5** Second point with `clean` formatting.",
                "(3/5) Third takeaway for multi-platform distribution.",
            ],
            tags=["AI", "Creator"],
        )
        _normalize_artifact_for_platform_spec(x_art, max_tags=5)
        svc.platform_registry.validate_artifact(x_art)
        assert x_art.validation_passed is True
        assert x_art.validation_warnings == [], f"Unexpected X warnings: {x_art.validation_warnings}"
        assert x_art.thread_items[0].startswith("1/3 Key insight:")
        assert "**1/5**" not in x_art.thread_items[0]
        assert all("**" not in item for item in x_art.thread_items)
    finally:
        svc.close()


# =====================================================================
# 8. v0.3.0 Extreme Engine Upgrades:
#    3-Title Suggestions, Single-Platform Refinement, One-Click ZIP Export,
#    XHigh Thinking + Model Ping, Platform Portal Launcher & Python 3.11 AST Check
# =====================================================================


def test_v03_title_suggestions_refine_artifact_export_zip_xhigh_ping_and_portal(
    tmp_path: Path,
) -> None:
    import io
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch
    from urllib.parse import unquote
    import zipfile

    from content_space.core.router import map_thinking_level_for_sdk, normalize_thinking_level

    # 1) XHigh thinking level normalization & SDK mapping
    assert normalize_thinking_level("xhigh") == "xhigh"
    assert normalize_thinking_level("X-High") == "xhigh"
    assert map_thinking_level_for_sdk("low") == "minimal"
    assert map_thinking_level_for_sdk("medium") == "medium"
    assert map_thinking_level_for_sdk("high") == "high"
    assert map_thinking_level_for_sdk("xhigh") == "high"

    svc = _make_isolated_service(
        tmp_path,
        environ={"GEMINI_API_KEY": SYNTHETIC_FAKE_GEMINI_KEY},
        auto_seed=True,
    )
    app = create_web_app(service=svc)

    try:
        # 2) Persist xhigh via cs_update_routes + verify cs_ping_model offline & mocked live
        rte = _run(
            svc.cs_update_routes(
                model_mode="antigravity",
                antigravity_model="Carbon",
                thinking_level="xhigh",
            )
        )
        assert rte["model_mode_config"]["thinking_level"] == "xhigh"

        ping_offline = _run(
            svc.dispatch_tool(
                "cs_ping_model",
                {"model": "Neon", "thinking_level": "xhigh", "allow_live_api": False},
            )
        )
        assert ping_offline["ok"] is True
        assert ping_offline["live_connected"] is False
        assert ping_offline["thinking_level"] == "xhigh"
        assert ping_offline["latency_ms"] > 0
        assert "gemini-4-neon" in ping_offline["model_used"]
        assert SYNTHETIC_FAKE_GEMINI_KEY not in json.dumps(ping_offline)

        mock_ping_client = MagicMock()
        mock_ping_client.interactions.create.side_effect = [
            RuntimeError("400 INVALID_ARGUMENT: thinking_level unsupported"),
            SimpleNamespace(
                output_text="OK",
                usage=SimpleNamespace(total_input_tokens=10, total_output_tokens=2),
            ),
        ]
        with patch("google.genai.Client", return_value=mock_ping_client):
            ping_live = _run(
                svc.cs_ping_model(model="Carbon", thinking_level="xhigh", allow_live_api=True)
            )
            assert ping_live["ok"] is True
            assert ping_live["live_connected"] is True
            assert ping_live["model_used"] == "gemini-4-carbon"
            assert ping_live["thinking_level"] == "xhigh"
            assert ping_live["latency_ms"] > 0
            assert SYNTHETIC_FAKE_GEMINI_KEY not in json.dumps(ping_live)
            assert mock_ping_client.interactions.create.call_count == 2
            assert mock_ping_client.interactions.create.call_args_list[0].kwargs["generation_config"] == {
                "thinking_level": "high"
            }

        # 3) Live LLM cs_polish_content with Emoji & partial title_suggestions -> sanitized 3 distinct titles
        mock_polish_client = MagicMock()
        mock_polish_client.interactions.create.return_value = SimpleNamespace(
            output_text=json.dumps(
                {
                    "polished_title": "极简内容系统？；✨",
                    "title_suggestions": [
                        "✨观点洞察型：把精力留给真正的思考？；",
                        "故事共鸣型：告别八端手工排版的深夜焦虑！；",
                    ],
                    "polished_text": "真正好的创作系统从不打扰思考。，",
                    "summary_note": "提炼了核心标题与备选方案",
                },
                ensure_ascii=False,
            ),
            usage=SimpleNamespace(total_input_tokens=80, total_output_tokens=60),
        )
        with patch("google.genai.Client", return_value=mock_polish_client):
            pol = _run(
                svc.cs_polish_content(
                    raw_text="真正好的创作系统从不打扰思考",
                    title="极简内容系统",
                    thinking_level="xhigh",
                    allow_live_api=True,
                )
            )
            assert pol["polished_title"] == "极简内容系统？"
            assert len(pol["title_suggestions"]) == 3
            assert len(set(pol["title_suggestions"])) == 3
            for s in pol["title_suggestions"]:
                assert "✨" not in s and "？；" not in s and "！；" not in s
                assert not s.startswith(("观点洞察型", "故事共鸣型", "干货直给型"))

        # 4) Single-platform natural-language refinement (cs_refine_artifact) across platforms
        dash = _run(svc.cs_get_dashboard())
        by_plat = {a["platform"]: a for a in dash["artifacts"]}

        for plat_key, inst in (
            ("wechat_mp", "更口语亲切，增加真实创作者温度"),
            ("x", "双语表达，更精炼有冲击力"),
            ("xiaohongshu", "更精炼，突出收藏干货感"),
            ("csdn", "更有深度，强调工程边界"),
            ("youtube", "更吸睛的开场钩子"),
        ):
            target_art = by_plat[plat_key]
            ref_res = _run(
                svc.dispatch_tool(
                    "cs_refine_artifact",
                    {
                        "artifact_id": target_art["id"],
                        "instruction": inst,
                        "allow_live_api": False,
                    },
                )
            )
            assert set(ref_res.keys()) >= {"artifact", "artifacts", "summary_note", "model_used"}
            updated_art = ref_res["artifact"]
            assert updated_art["id"] == target_art["id"]
            assert updated_art["platform"] == plat_key
            assert updated_art["validation_passed"] is True, updated_art["validation_warnings"]
            assert len(ref_res["artifacts"]) == 8
            if plat_key == "wechat_mp":
                assert "<section" in updated_art["rendered_html"]
                assert "http://" not in updated_art["body_text"]
            elif plat_key == "x":
                assert updated_art["thread_items"][0].startswith("1/")
                assert len(updated_art["body_text"]) <= 240
            elif plat_key == "xiaohongshu":
                assert len(updated_art["title"]) <= 20
            elif plat_key == "csdn":
                assert updated_art["body_text"].startswith("[TOC]")
                assert "```" in updated_art["body_text"]
            elif plat_key == "youtube":
                assert "00:00" in updated_art["show_notes"]

        with pytest.raises(ValueError):
            _run(svc.cs_refine_artifact(artifact_id="", instruction="更精炼", allow_live_api=False))
        with pytest.raises(ValueError):
            _run(svc.cs_refine_artifact(artifact_id=by_plat["zhihu"]["id"], instruction="   ", allow_live_api=False))
        with pytest.raises(ValueError):
            _run(svc.cs_refine_artifact(artifact_id="art_missing_404", instruction="更精炼", allow_live_api=False))

        # 5) Platform Studio Portal Launcher (cs_launch_platform_studio) across all 8 platforms & 4 destinations
        for pid in PlatformId:
            for dest in ("publish", "comments", "analytics", "home"):
                portal = _run(
                    svc.dispatch_tool(
                        "cs_launch_platform_studio",
                        {"platform": pid.value, "destination": dest},
                    )
                )
                assert portal["platform"] == pid.value
                assert portal["destination"] == dest
                assert portal["target_url"].startswith("https://")
                assert set(portal["all_urls"].keys()) == {"publish", "comments", "analytics", "home"}
                assert portal["target_url"] == portal["all_urls"][dest]
                assert portal["body_to_copy"] != ""
                if pid == PlatformId.X:
                    assert portal["prefilled_url"].startswith("https://x.com/intent/tweet?text=")
                    decoded_tweet = unquote(portal["prefilled_url"].split("text=", 1)[1])
                    assert decoded_tweet.startswith("1/")
                else:
                    assert portal["prefilled_url"] == ""

        with pytest.raises(ValueError):
            _run(svc.cs_launch_platform_studio(platform="zhihu", destination="invalid_dest"))

        # 6) One-Click Multi-Platform ZIP Export (cs_export_zip + GET /api/export-zip)
        # Adapt a quick L1 video + podcast + cards IR so the ZIP includes MP4 + WAV + PNGs + HTML + MD
        l1_adapted = _run(
            svc.cs_adapt_content(
                title="全模态一键打包导出测试",
                raw_text="## 核心章节\n\n验证 PNG 图卡、WAV 播客与 MP4 视频全部打包进同一 ZIP。\n\n```python\nprint('ok')\n```",
                target_platforms= [p.value for p in PlatformId],
                video_tier="l1_motion_slides",
                allow_live_api=False,
            )
        )
        l1_cid = l1_adapted["content_ir"]["id"]

        zip_meta = _run(svc.dispatch_tool("cs_export_zip", {"content_id": l1_cid}))
        assert zip_meta["content_id"] == l1_cid
        assert zip_meta["download_url"] == f"/api/export-zip?content_id={l1_cid}"
        assert zip_meta["file_count"] >= 20
        assert zip_meta["size_bytes"] > 10_000
        assert Path(zip_meta["zip_path"]).is_file()

        # Omitted content_id exports the latest Content IR cleanly
        latest_zip_meta = _run(svc.cs_export_zip())
        assert latest_zip_meta["content_id"] == l1_cid

        with TestClient(app) as client:
            r_zip = client.get("/api/export-zip", params={"content_id": l1_cid})
            assert r_zip.status_code == 200
            assert r_zip.headers["content-type"].startswith("application/zip")
            assert f"content-space-{l1_cid}.zip" in r_zip.headers.get("content-disposition", "")

            with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
                names = set(zf.namelist())
                assert "manifest.json" in names
                assert "README_发布总览.md" in names
                for pid in PlatformId:
                    assert any(n.startswith(f"{pid.value}/") for n in names), f"Missing folder for {pid.value}"
                assert any(n.endswith(".png") for n in names)
                assert any(n.endswith(".wav") for n in names)
                assert any(n.endswith(".mp4") for n in names)
                assert any(n.endswith(".html") for n in names)
                assert not any(".env" in n or n.endswith(".db") for n in names)
                manifest_data = json.loads(zf.read("manifest.json").decode("utf-8"))
                assert manifest_data["content_id"] == l1_cid
                assert manifest_data["platform_count"] == 8
                assert SYNTHETIC_FAKE_GEMINI_KEY not in zf.read("manifest.json").decode("utf-8")

            r_zip_latest = client.get("/api/export-zip")
            assert r_zip_latest.status_code == 200
            assert r_zip_latest.headers["content-type"].startswith("application/zip")

            r_zip_missing = client.get("/api/export-zip", params={"content_id": "ir_nonexistent_404"})
            assert r_zip_missing.status_code == 404

            r_zip_bad = client.get("/api/export-zip", params={"content_id": "../.env"})
            assert r_zip_bad.status_code == 400

            # Also verify Web POST endpoints for all 4 new tools
            r_web_ping = client.post(
                "/api/tools/cs_ping_model",
                json={"model": "Hydrogen", "thinking_level": "xhigh", "allow_live_api": False},
            )
            assert r_web_ping.status_code == 200 and r_web_ping.json()["ok"] is True

            r_web_portal = client.post(
                "/api/tools/cs_launch_platform_studio",
                json={"platform": "x", "destination": "publish"},
            )
            assert r_web_portal.status_code == 200
            assert r_web_portal.json()["prefilled_url"].startswith("https://x.com/intent/tweet?text=")

            r_web_refine = client.post(
                "/api/tools/cs_refine_artifact",
                json={
                    "artifact_id": l1_adapted["artifacts"][0]["id"],
                    "instruction": "更精炼",
                    "allow_live_api": False,
                },
            )
            assert r_web_refine.status_code == 200
            assert r_web_refine.json()["artifact"]["validation_passed"] is True

        # 7) Round-2 Editorial Polish Verification:
        #    xiaoyuzhou / bilibili / youtube show_notes timestamps strictly < actual audio/video duration_seconds!
        arts_l1 = {a["platform"]: a for a in l1_adapted["artifacts"]}
        for media_plat, media_kind in (
            ("xiaoyuzhou", "audio"),
            ("bilibili", "video"),
            ("youtube", "video"),
        ):
            mart = arts_l1[media_plat]
            assert mart["validation_passed"] is True, mart["validation_warnings"]
            m_asset = next(a for a in mart["assets"] if a["kind"] == media_kind)
            actual_dur = float(m_asset["duration_seconds"])
            ts_matches = [
                int(mm) * 60 + int(ss)
                for mm, ss in (
                    t.split(":")
                    for t in __import__("re").findall(r"(?m)^\s*(?:[-*•]\s*)?(\d{2}:\d{2})(?=\s)", mart["show_notes"])
                )
            ]
            assert len(ts_matches) >= 2
            assert ts_matches[0] == 0
            assert ts_matches == sorted(set(ts_matches))
            assert ts_matches[-1] < actual_dur, (
                f"{media_plat} show_notes max timestamp {ts_matches[-1]}s exceeds actual {actual_dur}s!"
            )

        for art_item in l1_adapted["artifacts"]:
            hook = art_item["subtitle_or_hook"]
            assert not hook.endswith(("；", ";", "，", ","))
            assert not hook.startswith("...")
    finally:
        svc.close()


def test_python_311_ast_and_fstring_backslash_safety() -> None:
    """Guarantee 100% Python 3.11 syntax compatibility (zero backslashes inside f-string expressions)."""
    import ast
    import io
    import tokenize

    repo_root = Path(__file__).resolve().parents[1]
    py_files: list[Path] = []
    for folder in ("src", "tests", "scripts"):
        root_dir = repo_root / folder
        if root_dir.is_dir():
            py_files.extend(p for p in root_dir.rglob("*.py") if "__pycache__" not in p.parts)

    assert len(py_files) >= 15
    fstring_Middle = getattr(tokenize, "FSTRING_MIDDLE", None)
    fstring_Start = getattr(tokenize, "FSTRING_START", None)
    fstring_End = getattr(tokenize, "FSTRING_END", None)

    violations: list[str] = []
    for py_path in py_files:
        source = py_path.read_text(encoding="utf-8")
        rel = py_path.relative_to(repo_root).as_posix()
        # 1. Valid Python AST
        ast.parse(source, filename=rel)

        # 2. Check Python 3.12+ PEP 701 f-string tokens (or Python 3.11 STRING tokens) for `\` inside `{...}`
        if fstring_Start is not None and fstring_End is not None:
            tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
            fstring_depth = 0
            brace_depth_stack: list[int] = []
            for tok in tokens:
                ttype, tstr, (lineno, _col), _, _ = tok
                if ttype == fstring_Start:
                    fstring_depth += 1
                    brace_depth_stack.append(0)
                elif ttype == fstring_End and brace_depth_stack:
                    fstring_depth -= 1
                    brace_depth_stack.pop()
                elif brace_depth_stack and ttype != fstring_Middle:
                    if ttype == tokenize.OP and tstr == "{":
                        brace_depth_stack[-1] += 1
                    elif ttype == tokenize.OP and tstr == "}":
                        brace_depth_stack[-1] = max(0, brace_depth_stack[-1] - 1)
                    elif brace_depth_stack[-1] > 0 and "\\" in tstr:
                        violations.append(f"{rel}:{lineno}: backslash inside f-string expression token {tstr!r}")

    assert not violations, "Python 3.11 incompatible f-string backslash(es):\n" + "\n".join(violations)
