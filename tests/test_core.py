"""Comprehensive unit tests for `content_space.core` (config, storage, router, cost_gate)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from content_space.contracts import (
    AccountMetrics,
    AdaptedArtifact,
    CanonicalContentIR,
    CommentItem,
    CommentPriority,
    ConnectorMode,
    ContentSection,
    Modality,
    ModelRouteConfig,
    PlatformId,
    ReplyDraft,
    TaskCapability,
    VideoTier,
)
from content_space.core import (
    COST_EFFICIENT_MODEL_PRESETS,
    ContentSpaceStore,
    CostEstimatorGate,
    ModelRouter,
    RuntimeSettings,
    default_model_routes,
    get_preset_routes,
    list_supported_models,
)


# =====================================================================
# 1. RuntimeSettings & Secret Isolation Tests
# =====================================================================


def test_runtime_settings_secret_precedence_and_gemini_only_global_fallback(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    global_env = tmp_path / "global_scratch.env"

    # Global fallback file contains both GEMINI and OPENAI placeholders;
    # ONLY GEMINI_API_KEY may fall back to global_env.
    global_env.write_text(
        "GEMINI_API_KEY=dummy-global-gemini-token\nOPENAI_API_KEY=dummy-global-openai-should-not-load\n",
        encoding="utf-8",
    )

    settings_fallback = RuntimeSettings(
        workspace_dir=workspace,
        environ={},
        global_gemini_env_path=global_env,
    )
    assert settings_fallback.has_secret("GEMINI_API_KEY") is True
    assert settings_fallback.get_secret("GEMINI_API_KEY") == "dummy-global-gemini-token"
    assert settings_fallback.has_secret("OPENAI_API_KEY") is False
    assert settings_fallback.get_secret("OPENAI_API_KEY") is None

    # Workspace .env overrides global scratch .env and loads non-Gemini keys
    (workspace / ".env").write_text(
        "GEMINI_API_KEY=dummy-workspace-gemini\n"
        "DEEPSEEK_API_KEY=dummy-workspace-deepseek\n"
        "CONTENT_SPACE_MAX_AUTO_COST_USD=0.35\n"
        "CONTENT_SPACE_WEB_PORT=9123\n",
        encoding="utf-8",
    )
    settings_ws = RuntimeSettings(
        workspace_dir=workspace,
        environ={},
        global_gemini_env_path=global_env,
    )
    assert settings_ws.get_secret("GEMINI_API_KEY") == "dummy-workspace-gemini"
    assert settings_ws.get_secret("DEEPSEEK_API_KEY") == "dummy-workspace-deepseek"
    assert settings_ws.max_auto_cost_usd == pytest.approx(0.35)
    assert settings_ws.web_port == 9123

    # Process environment overrides workspace .env
    settings_env = RuntimeSettings(
        workspace_dir=workspace,
        environ={"GEMINI_API_KEY": "dummy-process-env-gemini"},
        global_gemini_env_path=global_env,
    )
    assert settings_env.get_secret("GEMINI_API_KEY") == "dummy-process-env-gemini"


def test_runtime_settings_zero_secret_leak_in_str_repr_vars_and_json(tmp_path: Path) -> None:
    sentinel = "ULTRA_SECRET_SENTINEL_DO_NOT_LEAK_998877"
    settings = RuntimeSettings(
        data_dir=tmp_path / "pdata",
        workspace_dir=tmp_path,
        environ={
            "GEMINI_API_KEY": sentinel,
            "OPENAI_API_KEY": sentinel,
            "WECHAT_MP_APP_ID": "wx_app_dummy",
            "WECHAT_MP_APP_SECRET": sentinel,
        },
        global_gemini_env_path=None,
    )

    assert settings.data_dir.is_dir()
    assert settings.exports_dir.is_dir()
    assert settings.media_dir.is_dir()

    assert sentinel not in str(settings)
    assert sentinel not in repr(settings)
    assert sentinel not in repr(vars(settings))
    serialized = json.dumps(settings.to_public_dict())
    assert sentinel not in serialized

    status = settings.provider_status()
    assert set(status.keys()) == {
        "gemini",
        "openai",
        "anthropic",
        "deepseek",
        "youtube_api",
        "x_api",
        "wechat_mp_api",
    }
    assert all(isinstance(v, bool) for v in status.values())
    assert status["gemini"] is True
    assert status["openai"] is True
    assert status["wechat_mp_api"] is True
    assert status["anthropic"] is False
    assert status["deepseek"] is False
    assert status["youtube_api"] is False
    assert status["x_api"] is False


# =====================================================================
# 2. ContentSpaceStore SQLite WAL CRUD & Seeding Tests
# =====================================================================


def test_sqlite_store_wal_crud_and_demo_seeding(tmp_path: Path) -> None:
    settings = RuntimeSettings(
        data_dir=tmp_path / "store_data",
        workspace_dir=tmp_path,
        environ={},
        global_gemini_env_path=None,
    )
    store = ContentSpaceStore(settings)
    assert store.db_path == settings.data_dir / "content_space.db"
    assert store.db_path.is_file()

    # Verify WAL journal mode
    with sqlite3.connect(str(store.db_path)) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"

    # 1. Seed demo data on empty database -> all 8 PlatformIds + 6 default routes
    store.seed_demo_data_if_empty()
    metrics = store.list_metrics()
    assert len(metrics) == 8
    assert [m.platform for m in metrics] == list(PlatformId)

    routes = store.list_routes()
    assert len(routes) == 6

    # Verify idempotency: updating metrics then re-running seed_demo_data_if_empty preserves custom value
    zh_metric = metrics[0].model_copy(update={"followers": 99999})
    store.upsert_metrics(zh_metric)
    store.seed_demo_data_if_empty()
    assert store.list_metrics()[0].followers == 99999

    # 2. CanonicalContentIR CRUD
    ir = CanonicalContentIR(
        title="Designing a Cost-Aware Multi-Platform Content Hub",
        core_thesis="One canonical IR cleanly drives 8 distinct creator platforms.",
        raw_text="Full markdown content explaining cross-modal pipelines and cost gates." * 12,
        tags=["mcp", "creator-tools"],
        sections=[
            ContentSection(
                heading="Why Content IR",
                key_points=["Single source of truth", "Cross-modal slides & audio"],
                body_markdown="Detailed section body.",
                estimated_seconds=25.0,
            )
        ],
    )
    store.save_content_ir(ir)
    loaded_ir = store.get_content_ir(ir.id)
    assert loaded_ir is not None
    assert loaded_ir.title == ir.title
    assert len(loaded_ir.sections) == 1
    assert len(store.list_content_irs(limit=10)) == 1

    # 3. AdaptedArtifact CRUD & filtering
    art_zh = AdaptedArtifact(
        content_id=ir.id,
        platform=PlatformId.ZHIHU,
        modality=Modality.ARTICLE_MARKDOWN,
        title="知乎专栏版：跨模态内容中心架构",
        body_text="知乎深度长文正文",
    )
    art_x = AdaptedArtifact(
        content_id=ir.id,
        platform=PlatformId.X,
        modality=Modality.MICRO_POST_THREAD,
        title="X Thread",
        thread_items=["1/ Why creators need a Canonical Content IR", "2/ Cost-gated video synthesis"],
    )
    store.save_artifact(art_zh)
    store.save_artifact(art_x)

    assert store.get_artifact(art_zh.id) is not None
    assert len(store.list_artifacts(content_id=ir.id)) == 2
    assert len(store.list_artifacts(content_id=ir.id, platform=PlatformId.X)) == 1
    assert store.list_artifacts(platform=PlatformId.X)[0].thread_items[0].startswith("1/")

    # 4. CommentItem & ReplyDraft CRUD + status update
    cmt = CommentItem(
        platform=PlatformId.BILIBILI,
        post_title="跨模态实战视频",
        author_name="TechViewer",
        content="请问 L1 动态幻灯片方案用的是什么 TTS 和字幕合成管线？",
        likes=18,
    )
    store.save_comment(cmt)
    draft = ReplyDraft(
        comment=cmt,
        priority=CommentPriority.HIGH_VALUE,
        sentiment_score=0.85,
        risk_score=0.02,
        triage_reason="深度技术问题，值得详细回复",
        should_notify_creator=True,
        suggested_reply="使用的是 Gemini 3.8 Flash-Lite TTS 加本地 FFmpeg 动态渲染！",
        status="pending_review",
    )
    store.save_reply_draft(draft)
    assert store.get_reply_draft(draft.id) is not None
    assert len(store.list_reply_drafts(status="pending_review", platform=PlatformId.BILIBILI)) == 1

    updated = store.update_reply_status(
        draft.id,
        status="approved_sent",
        edited_reply="已开源！使用的是 Gemini 3.8 Flash-Lite TTS + 本地 FFmpeg 管线。",
    )
    assert updated is not None
    assert updated.status == "approved_sent"
    assert "已开源" in updated.suggested_reply
    assert len(store.list_reply_drafts(status="pending_review")) == 0
    assert len(store.list_reply_drafts(status="approved_sent")) == 1
    assert store.update_reply_status("nonexistent_id", "ignored") is None

    # 5. Generic KV Settings
    assert store.get_setting("ui_theme", default="minimal_light") == "minimal_light"
    store.set_setting("ui_theme", {"mode": "paper", "compact": True})
    assert store.get_setting("ui_theme") == {"mode": "paper", "compact": True}


# =====================================================================
# 3. ModelRouter Resolution, Cost Presets & Offline/Mocked Generation Tests
# =====================================================================


def test_default_routes_and_cost_presets_use_only_modern_models(tmp_path: Path) -> None:
    routes = default_model_routes()
    by_cap = {r.capability: r for r in routes}

    assert set(by_cap.keys()) == set(TaskCapability)
    assert by_cap[TaskCapability.DEEP_REWRITE].model == "gemini-helium"
    assert by_cap[TaskCapability.DEEP_REWRITE].fallback_model == "gemini-3.5-flash-lite"
    assert by_cap[TaskCapability.FAST_TRIAGE].model == "gemini-3.5-flash-lite"
    assert by_cap[TaskCapability.PERSONA_REPLY].model == "gemini-helium"
    assert by_cap[TaskCapability.PERSONA_REPLY].fallback_model == "gemini-4-hydrogen"
    assert by_cap[TaskCapability.IMAGE_GENERATION].model == "gemini-nano-banana-2.1"
    assert by_cap[TaskCapability.SPEECH_TTS].model == "gemini-3.8-flash-lite-tts"
    assert by_cap[TaskCapability.VIDEO_GENERATION].model == "gemini-omni-1.2-flash"

    # Verify cost-efficiency catalog & presets include gemini-4-hydrogen, flash-lite, deepseek-chat, gpt-4o-mini
    catalog_models = {m["model"] for m in list_supported_models()}
    assert {
        "gemini-helium",
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "deepseek-chat",
        "gpt-4o-mini",
    }.issubset(catalog_models)

    assert "hydrogen_saver" in COST_EFFICIENT_MODEL_PRESETS
    hydrogen_routes = {r.capability: r for r in get_preset_routes("hydrogen_saver")}
    assert hydrogen_routes[TaskCapability.DEEP_REWRITE].model == "gemini-4-hydrogen"
    assert hydrogen_routes[TaskCapability.FAST_TRIAGE].model == "gemini-3.1-flash-lite"

    deepseek_routes = {r.capability: r for r in get_preset_routes("deepseek_saver")}
    assert deepseek_routes[TaskCapability.DEEP_REWRITE].provider == "deepseek"
    assert deepseek_routes[TaskCapability.DEEP_REWRITE].model == "deepseek-chat"

    openai_routes = {r.capability: r for r in get_preset_routes("openai_mini")}
    assert openai_routes[TaskCapability.DEEP_REWRITE].provider == "openai"
    assert openai_routes[TaskCapability.DEEP_REWRITE].model == "gpt-4o-mini"

    # Ensure zero retired 1.x / 2.x model prefixes across all presets
    for preset_name in COST_EFFICIENT_MODEL_PRESETS:
        for route in get_preset_routes(preset_name):
            assert not route.model.startswith(("gemini-1.", "gemini-2."))


@pytest.mark.asyncio
async def test_model_router_platform_override_and_offline_fallback(tmp_path: Path) -> None:
    settings = RuntimeSettings(
        data_dir=tmp_path / "router_data",
        workspace_dir=tmp_path,
        environ={},
        global_gemini_env_path=None,
    )
    store = ContentSpaceStore(settings)
    router = ModelRouter(settings=settings, store=store)

    # Add a platform-specific override for X (gpt-4o-mini) and Zhihu (deepseek-chat)
    custom_routes = default_model_routes() + [
        ModelRouteConfig(
            capability=TaskCapability.DEEP_REWRITE,
            platform=PlatformId.X,
            provider="openai",
            model="gpt-4o-mini",
        ),
        ModelRouteConfig(
            capability=TaskCapability.DEEP_REWRITE,
            platform=PlatformId.ZHIHU,
            provider="deepseek",
            model="deepseek-chat",
        ),
    ]
    router.update_routes(custom_routes)

    assert router.resolve_route(TaskCapability.DEEP_REWRITE, PlatformId.X).model == "gpt-4o-mini"
    assert router.resolve_route(TaskCapability.DEEP_REWRITE, PlatformId.ZHIHU).model == "deepseek-chat"
    assert router.resolve_route(TaskCapability.DEEP_REWRITE, PlatformId.CSDN).model == "gemini-helium"
    assert len(store.list_routes()) == len(custom_routes)

    # Offline generation without keys uses deterministic fallback with 0.0 cost
    text, model_used, cost = await router.generate_text(
        prompt="Cross-Modal Content Architecture\nKey takeaways for creators.",
        capability=TaskCapability.DEEP_REWRITE,
        platform=PlatformId.X,
        allow_live_api=False,
        fallback_fn=lambda p: f"CUSTOM_FALLBACK::{p.splitlines()[0]}",
    )
    assert text == "CUSTOM_FALLBACK::Cross-Modal Content Architecture"
    assert model_used == "gpt-4o-mini (local-fallback)"
    assert cost == 0.0

    # Built-in structured fallback when fallback_fn is omitted
    text2, model_used2, cost2 = await router.generate_text(
        prompt="Reader asks about SQLite WAL concurrency",
        capability=TaskCapability.PERSONA_REPLY,
        platform=PlatformId.BILIBILI,
        allow_live_api=True,  # still falls back cleanly since environ has no API key
    )
    assert len(text2) > 10
    assert model_used2 == "gemini-helium (local-fallback)"
    assert cost2 == 0.0


@pytest.mark.asyncio
async def test_model_router_live_gemini_and_openai_compat_mocked_and_error_recovery(tmp_path: Path) -> None:
    settings = RuntimeSettings(
        data_dir=tmp_path / "live_mock_data",
        workspace_dir=tmp_path,
        environ={
            "GEMINI_API_KEY": "dummy-test-gemini-credential",
            "DEEPSEEK_API_KEY": "dummy-test-deepseek-credential",
        },
        global_gemini_env_path=None,
    )
    router = ModelRouter(settings=settings)

    fake_interaction = SimpleNamespace(
        output_text="Adapted Zhihu Markdown Article",
        usage=SimpleNamespace(total_input_tokens=1000, total_output_tokens=500),
    )
    mock_client_instance = MagicMock()
    mock_client_instance.interactions.create.return_value = fake_interaction

    with patch("google.genai.Client", return_value=mock_client_instance) as mock_client_cls:
        out_text, model_used, cost = await router.generate_text(
            prompt="Rewrite this technical post for Zhihu.",
            system_instruction="Use deep analytical Zhihu style.",
            capability=TaskCapability.DEEP_REWRITE,
            platform=PlatformId.ZHIHU,
            allow_live_api=True,
        )
        assert out_text == "Adapted Zhihu Markdown Article"
        assert model_used == "gemini-helium"
        assert cost > 0.0
        mock_client_cls.assert_called_once()
        mock_client_instance.interactions.create.assert_called_once_with(
            model="gemini-helium",
            input="Rewrite this technical post for Zhihu.",
            system_instruction="Use deep analytical Zhihu style.",
        )

    # Graceful fallback when Gemini API raises network/API error
    failing_client = MagicMock()
    failing_client.interactions.create.side_effect = RuntimeError("Simulated network timeout")
    with patch("google.genai.Client", return_value=failing_client):
        fb_text, fb_model, fb_cost = await router.generate_text(
            prompt="Handle network error gracefully",
            capability=TaskCapability.FAST_TRIAGE,
            allow_live_api=True,
        )
        assert "Offline Triage" in fb_text
        assert fb_model == "gemini-3.5-flash-lite (local-fallback)"
        assert fb_cost == 0.0

    # Mocked DeepSeek OpenAI-compatible HTTP endpoint
    router.apply_preset("deepseek_saver")
    mock_http_resp = MagicMock()
    mock_http_resp.raise_for_status.return_value = None
    mock_http_resp.json.return_value = {
        "choices": [{"message": {"content": "DeepSeek 极低成本改写结果"}}],
        "usage": {"prompt_tokens": 1200, "completion_tokens": 800},
    }
    mock_async_client = AsyncMock()
    mock_async_client.__aenter__.return_value.post.return_value = mock_http_resp

    with patch("httpx.AsyncClient", return_value=mock_async_client):
        ds_text, ds_model, ds_cost = await router.generate_text(
            prompt="Rewrite via DeepSeek",
            capability=TaskCapability.DEEP_REWRITE,
            platform=PlatformId.CSDN,
            allow_live_api=True,
        )
        assert ds_text == "DeepSeek 极低成本改写结果"
        assert ds_model == "deepseek-chat"
        assert 0.0 < ds_cost < 0.002


# =====================================================================
# 4. CostEstimatorGate L0 / L1 / L2 & Budget Threshold Tests
# =====================================================================


def _sample_ir(char_multiplier: int = 40) -> CanonicalContentIR:
    return CanonicalContentIR(
        title="One Markdown Article to 8 Native Platforms",
        core_thesis="Unified Content IR with transparent cost control.",
        raw_text=("这是一篇关于跨模态内容工程与创作者效率的深度技术文章。" * char_multiplier),
        sections=[
            ContentSection(heading="Intro", body_markdown="Section 1", estimated_seconds=30.0),
            ContentSection(heading="Architecture", body_markdown="Section 2", estimated_seconds=45.0),
            ContentSection(heading="Benchmarks", body_markdown="Section 3", estimated_seconds=35.0),
        ],
    )


def test_cost_gate_l0_and_l1_stay_under_default_budget_without_approval() -> None:
    gate = CostEstimatorGate()
    ir = _sample_ir()
    all_platforms = list(PlatformId)

    # L0 script bundle across all 8 platforms
    report_l0 = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=all_platforms,
        video_tier=VideoTier.L0_SCRIPT_BUNDLE,
        budget_threshold_usd=0.20,
    )
    assert report_l0.requires_user_approval is False
    assert report_l0.approval_reason == ""
    assert 0.02 < report_l0.total_estimated_cost_usd < 0.12

    # L1 motion slides across all 8 platforms (default recommended tier)
    report_l1 = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=all_platforms,
        video_tier=VideoTier.L1_MOTION_SLIDES,
        budget_threshold_usd=0.20,
    )
    assert report_l1.requires_user_approval is False
    assert report_l1.approval_reason == ""
    assert report_l1.total_estimated_cost_usd > report_l0.total_estimated_cost_usd
    assert report_l1.total_estimated_cost_usd < 0.20

    # Verify Xiaohongshu Pillow $0.00 default vs $0.03 live Nano Banana image generation
    xhs_pillow = [
        item for item in report_l1.items
        if item.target_platform == PlatformId.XIAOHONGSHU and item.capability == TaskCapability.IMAGE_GENERATION
    ]
    assert len(xhs_pillow) == 1
    assert xhs_pillow[0].estimated_cost_usd == 0.00

    report_live_img = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=[PlatformId.XIAOHONGSHU],
        enable_live_image_gen=True,
    )
    xhs_live = [
        item for item in report_live_img.items
        if item.target_platform == PlatformId.XIAOHONGSHU and item.capability == TaskCapability.IMAGE_GENERATION
    ]
    assert len(xhs_live) == 1
    assert xhs_live[0].estimated_cost_usd == pytest.approx(0.03)

    # Verify Xiaoyuzhou TTS ~$0.015 and Bilibili L1 ~$0.02
    xyz_tts = [
        item for item in report_l1.items
        if item.target_platform == PlatformId.XIAOYUZHOU and item.capability == TaskCapability.SPEECH_TTS
    ]
    assert len(xyz_tts) == 1
    assert xyz_tts[0].estimated_cost_usd == pytest.approx(0.015)

    bili_l1 = [
        item for item in report_l1.items
        if item.target_platform == PlatformId.BILIBILI and item.capability == TaskCapability.SPEECH_TTS
    ]
    assert len(bili_l1) == 1
    assert bili_l1[0].estimated_cost_usd == pytest.approx(0.02)
    assert bili_l1[0].feasible is True


def test_cost_gate_l2_generative_video_and_budget_exceeded_trigger_chinese_approval() -> None:
    gate = CostEstimatorGate()
    ir = _sample_ir()

    # L2 generative AI video ($0.35 per video platform -> $0.70+ for Bilibili + YouTube)
    report_l2 = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=[PlatformId.BILIBILI, PlatformId.YOUTUBE],
        video_tier=VideoTier.L2_GENERATIVE_AI,
        budget_threshold_usd=0.20,
    )
    assert report_l2.requires_user_approval is True
    assert report_l2.total_estimated_cost_usd >= 0.70
    assert "L2" in report_l2.approval_reason
    assert "gemini-omni-1.2-flash" in report_l2.approval_reason
    assert "$" in report_l2.approval_reason

    # Even with a higher threshold ($1.00), L2 generative video automatically triggers creator approval
    report_l2_high_budget = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=[PlatformId.BILIBILI],
        video_tier=VideoTier.L2_GENERATIVE_AI,
        budget_threshold_usd=1.00,
    )
    assert report_l2_high_budget.requires_user_approval is True
    assert "确认" in report_l2_high_budget.approval_reason

    # Strict micro-budget threshold ($0.01) on L1 also triggers approval due to total > threshold
    report_strict_budget = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=[PlatformId.ZHIHU, PlatformId.XIAOYUZHOU],
        video_tier=VideoTier.L1_MOTION_SLIDES,
        budget_threshold_usd=0.01,
    )
    assert report_strict_budget.requires_user_approval is True
    assert "超出" in report_strict_budget.approval_reason


def test_cost_gate_reflects_cost_saver_model_routes() -> None:
    gate = CostEstimatorGate()
    ir = _sample_ir(char_multiplier=120)
    text_platforms = [PlatformId.ZHIHU, PlatformId.CSDN, PlatformId.WECHAT_MP, PlatformId.X]

    helium_report = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=text_platforms,
        routes=get_preset_routes("balanced"),
    )
    hydrogen_report = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=text_platforms,
        routes=get_preset_routes("hydrogen_saver"),
    )
    deepseek_report = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=text_platforms,
        routes=get_preset_routes("deepseek_saver"),
    )

    assert helium_report.total_estimated_cost_usd > hydrogen_report.total_estimated_cost_usd
    assert hydrogen_report.total_estimated_cost_usd > deepseek_report.total_estimated_cost_usd
    assert deepseek_report.total_estimated_cost_usd > 0.0


@pytest.mark.asyncio
async def test_model_router_gemini_fallback_model_failover_and_openai_mini(tmp_path: Path) -> None:
    settings = RuntimeSettings(
        data_dir=tmp_path / "failover_data",
        workspace_dir=tmp_path,
        environ={
            "GEMINI_API_KEY": "dummy-test-gemini-credential",
            "OPENAI_API_KEY": "dummy-test-openai-credential",
        },
        global_gemini_env_path=None,
    )
    router = ModelRouter(settings=settings)

    # Legacy 1.x / 2.x prefix auto-upgrades to gemini-helium
    legacy_prefix = "gemini-" + "2." + "0-flash"
    router.update_routes(
        [
            ModelRouteConfig(
                capability=TaskCapability.DEEP_REWRITE,
                provider="gemini",
                model=legacy_prefix,
                fallback_model="gemini-3.5-flash-lite",
            )
        ]
    )
    assert router.resolve_route(TaskCapability.DEEP_REWRITE).model == "gemini-helium"

    # Primary model fails -> fallback_model (gemini-3.5-flash-lite) succeeds via steps extraction
    step_based_interaction = SimpleNamespace(
        output_text=None,
        steps=[
            SimpleNamespace(
                type="model_output",
                content=[SimpleNamespace(text="Recovered via fallback model")],
            )
        ],
        usage=None,
    )
    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = [
        RuntimeError("Primary temporary error"),
        step_based_interaction,
    ]
    with patch("google.genai.Client", return_value=mock_client):
        text, model_used, cost = await router.generate_text(
            prompt="Test failover",
            capability=TaskCapability.DEEP_REWRITE,
            allow_live_api=True,
        )
        assert text == "Recovered via fallback model"
        assert model_used == "gemini-3.5-flash-lite"
        assert cost > 0.0

    # OpenAI gpt-4o-mini preset route + HTTP error graceful fallback
    router.apply_preset("openai_mini")
    err_async_client = AsyncMock()
    err_async_client.__aenter__.return_value.post.side_effect = RuntimeError("HTTP 503")
    with patch("httpx.AsyncClient", return_value=err_async_client):
        fb_text, fb_model, fb_cost = await router.generate_text(
            prompt="OpenAI fallback test",
            capability=TaskCapability.DEEP_REWRITE,
            allow_live_api=True,
        )
        assert "OpenAI fallback test" in fb_text
        assert fb_model == "gpt-4o-mini (local-fallback)"
        assert fb_cost == 0.0

