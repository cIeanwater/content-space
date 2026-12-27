"""Comprehensive & adversarial unit tests for `content_space.core` (config, storage, router, cost_gate)."""

from __future__ import annotations

import copy
import json
import pickle
import shutil
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from content_space.contracts import (
    AccountMetrics,
    AdaptedArtifact,
    CanonicalContentIR,
    CommentItem,
    CommentPriority,
    ContentSection,
    CostEstimateReport,
    Modality,
    ModelRouteConfig,
    PlatformId,
    ReplyDraft,
    TaskCapability,
    VideoTier,
    utc_now_iso,
)
from content_space.core import (
    COST_EFFICIENT_MODEL_PRESETS,
    ContentSpaceStore,
    CostEstimatorGate,
    DecisionAnswer,
    ModelRouter,
    RuntimeSettings,
    default_model_routes,
    estimate_text_cost_usd,
    estimate_tokens_from_text,
    get_preset_routes,
    list_supported_models,
    polish_cjk_typography,
    redact_secrets,
)


# =====================================================================
# Shared Adversarial Test Helpers
# =====================================================================


def inject_raw_row(
    db_path: Path,
    table: str,
    columns: tuple[str, ...],
    values: tuple[Any, ...],
) -> None:
    """Directly insert malformed/schema-invalid JSON rows via sqlite3 for corruption-recovery testing."""
    placeholders = ", ".join("?" for _ in columns)
    cols_sql = ", ".join(columns)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(f"INSERT OR REPLACE INTO {table} ({cols_sql}) VALUES ({placeholders})", values)
        conn.commit()
    finally:
        conn.close()


def assert_no_secret_in(sentinel: str, *items: Any) -> None:
    """Assert placeholder secret never appears in strings, reprs, dicts, or logs."""
    for item in items:
        assert sentinel not in str(item)
        assert sentinel not in repr(item)


def assert_store_clean_teardown(store: ContentSpaceStore, root_dir: Path) -> None:
    """Ensure clean WAL checkpoint/close and immediate Windows directory removal without PermissionError."""
    store.close()
    assert root_dir.exists()
    shutil.rmtree(root_dir)
    assert not root_dir.exists()


def assert_report_totals_consistent(report: CostEstimateReport) -> None:
    """Verify itemized cost sum matches report total and no negative line costs exist."""
    assert all(item.estimated_cost_usd >= 0.0 for item in report.items)
    expected = round(sum(item.estimated_cost_usd for item in report.items), 6)
    assert report.total_estimated_cost_usd == pytest.approx(expected, abs=1e-6)
    assert report.total_estimated_cost_usd >= 0.0


def assert_modern_model_only(route: ModelRouteConfig) -> None:
    """Reject deprecated Gemini 1.x / 2.x / 4-argon identifiers case-insensitively."""
    banned_prefixes = ("gemini-1.", "gemini-2.")
    banned_exact = {"gemini-4-argon"}
    for field_val in (route.model, route.fallback_model):
        if field_val is None:
            continue
        low = field_val.strip().lower()
        assert not low.startswith(banned_prefixes), f"Deprecated model prefix: {field_val}"
        assert low not in banned_exact, f"Deprecated model: {field_val}"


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


# =====================================================================
# 1. RuntimeSettings & Zero-Leak Secret Isolation Tests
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

    # Workspace .env overrides global scratch .env and loads non-Gemini keys (including outer quotes)
    (workspace / ".env").write_text(
        'GEMINI_API_KEY="dummy-workspace-gemini"\n'
        "DEEPSEEK_API_KEY='dummy-workspace-deepseek'\n"
        "CONTENT_SPACE_MAX_AUTO_COST_USD=0.35\n"
        "CONTENT_SPACE_WEB_PORT=9123\n",
        encoding="utf-8-sig",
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
            "OPENAI_BASE_URL": f"https://user:{sentinel}@proxy.example.com/v1?api_key={sentinel}",
        },
        global_gemini_env_path=None,
    )

    assert settings.data_dir.is_dir()
    assert settings.exports_dir.is_dir()
    assert settings.media_dir.is_dir()

    assert_no_secret_in(sentinel, settings, vars(settings), json.dumps(settings.to_public_dict()))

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


@pytest.mark.asyncio
async def test_secret_zero_leak_pickle_copy_exceptions_utf16_and_blank_keys(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sentinel = "DUMMY_SENTINEL_NEVER_LEAK_XYZ_987654"

    # UTF-16LE workspace .env (common when created via Windows PowerShell `>`)
    utf16_ws = tmp_path / "utf16_ws"
    utf16_ws.mkdir()
    (utf16_ws / ".env").write_bytes("GEMINI_API_KEY=dummy-utf16-ws-key\n".encode("utf-16"))
    s_utf16 = RuntimeSettings(
        workspace_dir=utf16_ws,
        environ={"GEMINI_API_KEY": "   \t\n"},  # whitespace-only falls through to workspace .env
        global_gemini_env_path=None,
    )
    assert s_utf16.get_secret("GEMINI_API_KEY") == "dummy-utf16-ws-key"
    assert s_utf16.get_secret("") is None
    assert s_utf16.get_secret("   ") is None
    assert s_utf16.has_secret("   ") is False

    # Partial WeChat credentials (app ID without secret) -> False
    s_partial_wx = RuntimeSettings(
        data_dir=tmp_path / "wx_partial",
        workspace_dir=tmp_path,
        environ={"WECHAT_MP_APP_ID": "wx_only_id"},
        global_gemini_env_path=None,
    )
    assert s_partial_wx.provider_status()["wechat_mp_api"] is False

    settings = RuntimeSettings(
        data_dir=tmp_path / "sec_data",
        workspace_dir=tmp_path,
        environ={
            "GEMINI_API_KEY": sentinel,
            "OPENAI_API_KEY": sentinel,
        },
        global_gemini_env_path=None,
    )

    # 1. Pickle must fail safely without embedding sentinel
    with pytest.raises(TypeError) as pickle_exc:
        pickle.dumps(settings)
    assert_no_secret_in(sentinel, pickle_exc.value)

    with pytest.raises(TypeError) as resolver_exc:
        pickle.dumps(settings._secrets)
    assert_no_secret_in(sentinel, resolver_exc.value)

    # 2. copy / deepcopy preserve safe operation with zero secret leak
    shallow = copy.copy(settings)
    deep = copy.deepcopy(settings)
    for clone in (shallow, deep):
        assert_no_secret_in(sentinel, clone, vars(clone), clone.to_public_dict())
        assert clone.get_secret("GEMINI_API_KEY") == sentinel

    # 3. Synthetic token pattern redaction
    synthetic_gem = "AI" + "za" + "SyntheticTokenValue1234567890"
    synthetic_sk = "s" + "k-" + "SyntheticTokenValue1234567890"
    raw_err = f"Auth failed: key={synthetic_gem}, header=Bearer {synthetic_sk}, raw={sentinel}"
    scrubbed = settings.redact_text(raw_err)
    assert_no_secret_in(sentinel, scrubbed)
    assert_no_secret_in(synthetic_gem, scrubbed)
    assert_no_secret_in(synthetic_sk, scrubbed)
    assert redact_secrets("") == ""

    # 4. Failed SDK & HTTP exceptions embedding API key never leak via _call_* or logs
    router = ModelRouter(settings=settings)
    with caplog.at_level("DEBUG"):
        bad_gem = MagicMock()
        bad_gem.interactions.create.side_effect = RuntimeError(f"401 Unauthorized api_key={sentinel}")
        with patch("google.genai.Client", return_value=bad_gem):
            with pytest.raises(RuntimeError) as gem_err:
                router._call_gemini_sync("gemini-4-hydrogen", "hello", "")
            assert_no_secret_in(sentinel, gem_err.value)
            assert gem_err.value.__cause__ is None
            assert gem_err.value.__context__ is None
            bad_gem.close.assert_called_once()

        req = httpx.Request(
            "POST",
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {sentinel}"},
        )
        resp = httpx.Response(401, request=req)
        http_err = httpx.HTTPStatusError(f"Bearer {sentinel} rejected", request=req, response=resp)
        bad_http = AsyncMock()
        bad_http.__aenter__.return_value.post.side_effect = http_err
        with patch("httpx.AsyncClient", return_value=bad_http):
            with pytest.raises(RuntimeError) as oai_err:
                await router._call_openai_compatible("openai", "gpt-4o-mini", "hello", "", 0.5)
            assert_no_secret_in(sentinel, oai_err.value)
            assert oai_err.value.__context__ is None

        # End-to-end generate_text swallows and falls back with zero secret in output or logs
        with patch("google.genai.Client", return_value=bad_gem):
            text, model_used, cost = await router.generate_text("Safe prompt", allow_live_api=True)
            assert cost == 0.0
            assert_no_secret_in(sentinel, text, model_used, caplog.text)


def test_runtime_settings_invalid_numeric_and_path_configs(tmp_path: Path) -> None:
    ws = tmp_path / "cfg_ws"
    ws.mkdir()

    s_invalid_env = RuntimeSettings(
        workspace_dir=ws,
        environ={
            "CONTENT_SPACE_DATA_DIR": "rel_data/sub",
            "CONTENT_SPACE_MAX_AUTO_COST_USD": "not-a-float",
            "CONTENT_SPACE_WEB_PORT": "abc",
        },
        global_gemini_env_path=tmp_path / "nonexistent_global.env",
    )
    assert s_invalid_env.data_dir == (ws / "rel_data" / "sub").resolve()
    assert s_invalid_env.max_auto_cost_usd == pytest.approx(0.20)
    assert s_invalid_env.web_port == 8765
    assert s_invalid_env.has_secret("GEMINI_API_KEY") is False

    for bad_cost in ("-0.5", "nan", "inf", "-inf"):
        s_bad_cost = RuntimeSettings(
            data_dir=tmp_path / f"c_{bad_cost}",
            workspace_dir=ws,
            environ={"CONTENT_SPACE_MAX_AUTO_COST_USD": bad_cost},
            global_gemini_env_path=None,
        )
        assert s_bad_cost.max_auto_cost_usd == pytest.approx(0.20)

    for bad_port in ("0", "-1", "70000"):
        s_bad_port = RuntimeSettings(
            data_dir=tmp_path / f"p_{bad_port}",
            workspace_dir=ws,
            environ={"CONTENT_SPACE_WEB_PORT": bad_port},
            global_gemini_env_path=None,
        )
        assert s_bad_port.web_port == 8765

    with pytest.raises(ValueError):
        RuntimeSettings(data_dir=tmp_path / "err1", max_auto_cost_usd=-0.1, global_gemini_env_path=None)
    with pytest.raises(ValueError):
        RuntimeSettings(data_dir=tmp_path / "err2", max_auto_cost_usd=float("nan"), global_gemini_env_path=None)
    with pytest.raises(ValueError):
        RuntimeSettings(data_dir=tmp_path / "err3", web_port=70000, global_gemini_env_path=None)


# =====================================================================
# 2. ContentSpaceStore SQLite WAL, Corruption Recovery & Concurrency Tests
# =====================================================================


def test_sqlite_store_wal_crud_demo_seeding_and_secret_rejection(tmp_path: Path) -> None:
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
    conn = sqlite3.connect(str(store.db_path))
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    finally:
        conn.close()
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
    assert len(store.list_artifacts(content_id=ir.id, limit=1)) == 1
    assert len(store.list_artifacts(content_id=ir.id, platform=PlatformId.X)) == 1
    assert store.list_artifacts(platform=PlatformId.X)[0].thread_items[0].startswith("1/")

    # 4. CommentItem & ReplyDraft CRUD + atomic status update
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

    # 5. Generic KV Settings + secret persistence guard
    assert store.get_setting("ui_theme", default="minimal_light") == "minimal_light"
    store.set_setting("ui_theme", {"mode": "paper", "compact": True, "max_output_tokens": 2048})
    assert store.get_setting("ui_theme")["max_output_tokens"] == 2048

    with pytest.raises(ValueError):
        store.set_setting("GEMINI_API_KEY", "dummy-value")
    with pytest.raises(ValueError):
        store.set_setting("nested_cfg", {"openai_api_key": "dummy-value"})
    with pytest.raises(ValueError):
        store.set_setting("ui_note", "AI" + "za" + "SyntheticTokenValue1234567890")

    assert_store_clean_teardown(store, settings.data_dir)


def test_store_corrupted_json_and_schema_invalid_row_recovery(tmp_path: Path) -> None:
    store_dir = tmp_path / "corrupt_recovery"
    store = ContentSpaceStore(data_dir=store_dir)
    ts = utc_now_iso()

    # Save 1 valid record in every table
    valid_ir = CanonicalContentIR(title="Valid IR")
    store.save_content_ir(valid_ir)

    valid_art = AdaptedArtifact(
        content_id=valid_ir.id,
        platform=PlatformId.ZHIHU,
        modality=Modality.ARTICLE_MARKDOWN,
        title="Valid Artifact",
    )
    store.save_artifact(valid_art)

    valid_cmt = CommentItem(platform=PlatformId.ZHIHU, author_name="Alice", content="Valid comment")
    store.save_comment(valid_cmt)

    valid_draft = ReplyDraft(comment=valid_cmt, suggested_reply="Valid reply")
    store.save_reply_draft(valid_draft)

    valid_metric = AccountMetrics(platform=PlatformId.ZHIHU, account_name="Zhihu Valid")
    store.upsert_metrics(valid_metric)

    store.save_routes([default_model_routes()[0]])
    store.set_setting("healthy_key", {"ok": True})

    # Inject malformed JSON AND schema-invalid JSON into all 7 tables
    inject_raw_row(store.db_path, "kv_settings", ("key", "value_json", "updated_at"), ("corrupt_key", "{bad json", ts))
    inject_raw_row(
        store.db_path,
        "content_irs",
        ("id", "created_at", "updated_at", "payload_json"),
        ("ir_bad_json", ts, "9999-12-31T23:59:59+00:00", "{bad"),
    )
    inject_raw_row(
        store.db_path,
        "content_irs",
        ("id", "created_at", "updated_at", "payload_json"),
        ("ir_bad_schema", ts, "9999-12-31T23:59:59+00:00", '{"title": 999}'),
    )
    inject_raw_row(
        store.db_path,
        "artifacts",
        ("id", "content_id", "platform", "created_at", "payload_json"),
        ("art_bad_json", valid_ir.id, "zhihu", ts, "not-json"),
    )
    inject_raw_row(
        store.db_path,
        "artifacts",
        ("id", "content_id", "platform", "created_at", "payload_json"),
        ("art_bad_schema", valid_ir.id, "zhihu", ts, '{"content_id": "x"}'),
    )
    inject_raw_row(
        store.db_path,
        "comments",
        ("id", "platform", "created_at", "payload_json"),
        ("cmt_bad_json", "zhihu", "9999-12-31T23:59:59+00:00", "[1,2"),
    )
    inject_raw_row(
        store.db_path,
        "reply_drafts",
        ("id", "comment_id", "platform", "status", "priority", "created_at", "payload_json"),
        ("rpl_bad_json", "c1", "zhihu", "pending_review", "routine_safe", ts, "{"),
    )
    inject_raw_row(
        store.db_path,
        "account_metrics",
        ("platform", "updated_at", "payload_json"),
        ("bad_plat", ts, '{"platform": "nonexistent_platform"}'),
    )
    inject_raw_row(
        store.db_path,
        "model_routes",
        ("route_key", "capability", "platform", "sort_order", "payload_json"),
        ("bad::k", "deep_rewrite", None, 99, '{"capability": "unknown_cap"}'),
    )

    assert store.get_setting("corrupt_key", default="fallback") == "fallback"
    assert store.get_setting("healthy_key") == {"ok": True}
    assert store.get_content_ir("ir_bad_json") is None
    assert store.get_content_ir("ir_bad_schema") is None
    assert store.get_artifact("art_bad_json") is None
    assert store.get_artifact("art_bad_schema") is None
    assert store.get_comment("cmt_bad_json") is None
    assert store.get_reply_draft("rpl_bad_json") is None
    assert store.get_metrics("bad_plat") is None
    assert store.update_reply_status("rpl_bad_json", "ignored") is None

    # Valid rows remain accessible even with limit=1 when newer corrupt rows sit above them
    assert len(store.list_content_irs(limit=1)) == 1
    assert store.list_content_irs(limit=1)[0].id == valid_ir.id
    assert len(store.list_artifacts()) == 1
    assert len(store.list_comments(limit=1)) == 1
    assert len(store.list_reply_drafts()) == 1
    assert len(store.list_metrics()) == 1
    assert len(store.list_routes()) == 1

    assert_store_clean_teardown(store, store_dir)

    # Extra check: corrupt-only metrics/routes tables heal cleanly during seed_demo_data_if_empty
    heal_dir = tmp_path / "corrupt_heal"
    with ContentSpaceStore(data_dir=heal_dir) as heal_store:
        inject_raw_row(
            heal_store.db_path,
            "account_metrics",
            ("platform", "updated_at", "payload_json"),
            ("zhihu", ts, "{corrupt"),
        )
        inject_raw_row(
            heal_store.db_path,
            "model_routes",
            ("route_key", "capability", "platform", "sort_order", "payload_json"),
            ("deep_rewrite::__global__", "deep_rewrite", None, 0, "{corrupt"),
        )
        heal_store.seed_demo_data_if_empty()
        assert len(heal_store.list_metrics()) == 8
        assert len(heal_store.list_routes()) == 6
    shutil.rmtree(heal_dir)
    assert not heal_dir.exists()


def test_store_multithread_wal_concurrency_context_manager_and_windows_rmtree(tmp_path: Path) -> None:
    root_dir = tmp_path / "wal_stress"
    workers = 10
    iters_per_worker = 15

    with ContentSpaceStore(data_dir=root_dir) as store:
        shared_cmt = CommentItem(platform=PlatformId.ZHIHU, author_name="Shared", content="Contended comment")
        shared_draft = ReplyDraft(comment=shared_cmt, suggested_reply="Initial")
        store.save_reply_draft(shared_draft)

        barrier = threading.Barrier(workers)

        def _worker(tid: int) -> None:
            barrier.wait(timeout=10.0)
            for i in range(iters_per_worker):
                ir = CanonicalContentIR(title=f"IR-{tid}-{i}", raw_text=f"Body {tid}:{i}")
                store.save_content_ir(ir)
                assert store.get_content_ir(ir.id) is not None
                _ = store.list_content_irs(limit=5)

                cmt = CommentItem(platform=PlatformId.BILIBILI, author_name=f"U{tid}", content=f"Msg {i}")
                draft = ReplyDraft(comment=cmt, suggested_reply=f"Reply {tid}-{i}")
                store.save_reply_draft(draft)
                _ = store.list_reply_drafts(status="pending_review", limit=5)

                store.upsert_metrics(
                    AccountMetrics(
                        platform=PlatformId.ZHIHU,
                        account_name="Contended Zhihu",
                        followers=1000 + tid * 100 + i,
                    )
                )
                store.set_setting(f"k_{tid}_{i}", {"v": i})
                assert store.get_setting(f"k_{tid}_{i}") == {"v": i}

                new_status = "approved_sent" if (tid + i) % 2 == 0 else "pending_review"
                updated = store.update_reply_status(
                    shared_draft.id,
                    status=new_status,
                    edited_reply=f"atomic-{tid}-{i}",
                )
                assert updated is not None

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_worker, tid) for tid in range(workers)]
            for fut in futures:
                fut.result()

        assert len(store.list_content_irs(limit=500)) == workers * iters_per_worker
        # workers * iters_per_worker + 1 shared_draft
        assert len(store.list_reply_drafts()) == workers * iters_per_worker + 1
        assert store.get_setting(f"k_0_{iters_per_worker - 1}") == {"v": iters_per_worker - 1}
        final_shared = store.get_reply_draft(shared_draft.id)
        assert final_shared is not None
        assert final_shared.suggested_reply.startswith("atomic-")

    # Context manager exited -> store.close() checkpointed & released all handles on Windows
    shutil.rmtree(root_dir)
    assert not root_dir.exists()


def test_store_cjk_emoji_code_block_and_sql_injection_roundtrip(tmp_path: Path) -> None:
    root_dir = tmp_path / "cjk_sql_safe"
    tricky_title = "知乎 × 小红书 跨模态🚀👨‍👩‍👧‍👦实战：SQLite WAL 性能调优（繁體中文測試）"
    tricky_body = (
        "```python\n"
        "path = r'C:\\Users\\demo\\file.md'\n"
        "sql = \"'); DROP TABLE content_irs; --\"\n"
        "```\n"
        "Line with 'single', \"double\", tabs\tand CRLF\r\nend."
    )

    with ContentSpaceStore(data_dir=root_dir) as store:
        ir = CanonicalContentIR(
            title=tricky_title,
            raw_text=tricky_body,
            sections=[ContentSection(heading=tricky_title, body_markdown=tricky_body)],
        )
        store.save_content_ir(ir)

        art = AdaptedArtifact(
            content_id=ir.id,
            platform=PlatformId.X,
            modality=Modality.MICRO_POST_THREAD,
            title=tricky_title,
            body_text=tricky_body,
            thread_items=[tricky_title, tricky_body],
        )
        store.save_artifact(art)

        cmt = CommentItem(platform=PlatformId.WECHAT_MP, author_name="测试员');--", content=tricky_body)
        draft = ReplyDraft(comment=cmt, suggested_reply=tricky_title)
        store.save_reply_draft(draft)

        store.set_setting("cjk_note", {"title": tricky_title, "body": tricky_body})

        assert store.get_content_ir(ir.id) == ir
        assert store.get_artifact(art.id) == art
        assert store.get_reply_draft(draft.id) == draft
        assert store.get_setting("cjk_note") == {"title": tricky_title, "body": tricky_body}

        # Verify raw kv_settings column preserves readable UTF-8 Chinese (ensure_ascii=False)
        conn = sqlite3.connect(str(store.db_path))
        try:
            raw_val = conn.execute("SELECT value_json FROM kv_settings WHERE key = 'cjk_note'").fetchone()[0]
        finally:
            conn.close()
        assert "知乎" in raw_val

    shutil.rmtree(root_dir)


# =====================================================================
# 3. ModelRouter Cost-First Hydrogen Defaults, Failover & Decisions API Tests
# =====================================================================


def test_default_routes_and_cost_presets_use_hydrogen_default_and_modern_models() -> None:
    routes = default_model_routes()
    by_cap = {r.capability: r for r in routes}

    assert set(by_cap.keys()) == set(TaskCapability)
    # Cost-first out-of-the-box profile: gemini-4-hydrogen + gemini-3.5-flash-lite
    assert by_cap[TaskCapability.DEEP_REWRITE].model == "gemini-4-hydrogen"
    assert by_cap[TaskCapability.DEEP_REWRITE].fallback_model == "gemini-3.5-flash-lite"
    assert by_cap[TaskCapability.FAST_TRIAGE].model == "gemini-3.5-flash-lite"
    assert by_cap[TaskCapability.FAST_TRIAGE].fallback_model == "gemini-3.1-flash-lite"
    assert by_cap[TaskCapability.PERSONA_REPLY].model == "gemini-4-hydrogen"
    assert by_cap[TaskCapability.PERSONA_REPLY].fallback_model == "gemini-3.5-flash-lite"
    assert by_cap[TaskCapability.IMAGE_GENERATION].model == "gemini-nano-banana-2.1"
    assert by_cap[TaskCapability.SPEECH_TTS].model == "gemini-3.8-flash-lite-tts"
    assert by_cap[TaskCapability.VIDEO_GENERATION].model == "gemini-omni-1.2-flash"

    catalog_models = {m["model"] for m in list_supported_models()}
    assert {
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
        "gemini-decision-2",
        "gemini-3.1-flash-lite",
        "gemini-helium",
        "deepseek-chat",
        "gpt-4o-mini",
    }.issubset(catalog_models)

    # Default get_preset_routes() is hydrogen_saver; "balanced" / "helium_balanced" gives gemini-helium
    default_preset = {r.capability: r for r in get_preset_routes()}
    assert default_preset[TaskCapability.DEEP_REWRITE].model == "gemini-4-hydrogen"

    balanced_routes = {r.capability: r for r in get_preset_routes("balanced")}
    assert balanced_routes[TaskCapability.DEEP_REWRITE].model == "gemini-helium"
    assert get_preset_routes("helium_balanced")[0].model == "gemini-helium"

    deepseek_routes = {r.capability: r for r in get_preset_routes("deepseek_saver")}
    assert deepseek_routes[TaskCapability.DEEP_REWRITE].provider == "deepseek"
    assert deepseek_routes[TaskCapability.DEEP_REWRITE].model == "deepseek-chat"

    openai_routes = {r.capability: r for r in get_preset_routes("openai_mini")}
    assert openai_routes[TaskCapability.DEEP_REWRITE].provider == "openai"
    assert openai_routes[TaskCapability.DEEP_REWRITE].model == "gpt-4o-mini"

    offline_routes = {r.capability: r for r in get_preset_routes("offline_local")}
    assert offline_routes[TaskCapability.DEEP_REWRITE].provider == "local_deterministic"
    assert offline_routes[TaskCapability.DEEP_REWRITE].model == "local-fallback"

    for preset_name in COST_EFFICIENT_MODEL_PRESETS:
        for route in get_preset_routes(preset_name):
            assert_modern_model_only(route)

    with pytest.raises(ValueError):
        get_preset_routes("unknown_typo_preset")


def test_router_and_cost_gate_route_precedence_missing_cap_and_mutation_isolation(tmp_path: Path) -> None:
    settings = RuntimeSettings(
        data_dir=tmp_path / "prec_data",
        workspace_dir=tmp_path,
        environ={},
        global_gemini_env_path=None,
    )
    partial_routes = [
        ModelRouteConfig(capability=TaskCapability.DEEP_REWRITE, platform=None, model="gemini-helium"),
        ModelRouteConfig(capability=TaskCapability.DEEP_REWRITE, platform=PlatformId.X, provider="openai", model="gpt-4o-mini"),
        # Duplicate key -> last write wins
        ModelRouteConfig(capability=TaskCapability.DEEP_REWRITE, platform=PlatformId.X, provider="deepseek", model="deepseek-chat"),
    ]
    router = ModelRouter(settings=settings, routes=partial_routes)

    assert router.resolve_route(TaskCapability.DEEP_REWRITE, PlatformId.X).model == "deepseek-chat"
    assert router.resolve_route(TaskCapability.DEEP_REWRITE, PlatformId.CSDN).model == "gemini-helium"
    # Missing capabilities fall back to defaults
    assert router.resolve_route(TaskCapability.FAST_TRIAGE).model == "gemini-3.5-flash-lite"
    assert router.resolve_route(TaskCapability.SPEECH_TTS).model == "gemini-3.8-flash-lite-tts"

    # CostEstimatorGate matches identical last-write-wins precedence
    assert CostEstimatorGate._resolve_from_routes(partial_routes, TaskCapability.DEEP_REWRITE, PlatformId.X).model == "deepseek-chat"
    assert CostEstimatorGate._resolve_from_routes(partial_routes, TaskCapability.DEEP_REWRITE, PlatformId.CSDN).model == "gemini-helium"
    assert CostEstimatorGate._resolve_from_routes(partial_routes, TaskCapability.FAST_TRIAGE).model == "gemini-3.5-flash-lite"

    # Returned route copy cannot mutate internal state
    leaked = router.resolve_route(TaskCapability.DEEP_REWRITE)
    leaked.model = "tampered-model"
    assert router.resolve_route(TaskCapability.DEEP_REWRITE).model == "gemini-helium"

    # Empty route table still resolves all 6 capabilities cleanly to defaults
    router.update_routes([])
    for cap in TaskCapability:
        assert router.resolve_route(cap).capability == cap


@pytest.mark.parametrize(
    ("provider", "primary_model", "fallback_model", "expected_primary", "expected_fallback"),
    [
        ("gemini", "gemini-" + "1.5-pro", "gemini-3.5-flash-lite", "gemini-helium", "gemini-3.5-flash-lite"),
        ("gemini", "gemini-" + "2.0-flash", None, "gemini-helium", None),
        ("gemini", "gemini-" + "2.5-flash", "gemini-" + "2.5-pro", "gemini-helium", "gemini-helium"),
        ("gemini", "gemini-4-argon", "gemini-3.1-flash-lite", "gemini-helium", "gemini-3.1-flash-lite"),
        ("GEMINI", "GEMINI-" + "2.5-FLASH", "GEMINI-4-HYDROGEN", "gemini-helium", "gemini-4-hydrogen"),
        ("deepseek", "deepseek-chat", "gemini-" + "2.0-flash", "deepseek-chat", "gemini-helium"),
        ("openai", "gpt-4o-mini", "gemini-4-argon", "gpt-4o-mini", "gemini-helium"),
    ],
)
def test_legacy_and_argon_model_sanitization_on_primary_and_fallback(
    tmp_path: Path,
    provider: str,
    primary_model: str,
    fallback_model: str | None,
    expected_primary: str,
    expected_fallback: str | None,
) -> None:
    settings = RuntimeSettings(
        data_dir=tmp_path / "san_data",
        workspace_dir=tmp_path,
        environ={},
        global_gemini_env_path=None,
    )
    raw_route = ModelRouteConfig(
        capability=TaskCapability.DEEP_REWRITE,
        provider=provider,
        model=primary_model,
        fallback_model=fallback_model,
    )
    router = ModelRouter(settings=settings, routes=[raw_route])
    resolved = router.resolve_route(TaskCapability.DEEP_REWRITE)
    assert_modern_model_only(resolved)
    assert resolved.model == expected_primary
    assert resolved.fallback_model == expected_fallback

    # Direct CostEstimatorGate route resolution also sanitizes raw routes
    gate = CostEstimatorGate()
    report = gate.estimate_adaptation_plan(
        ir=_sample_ir(char_multiplier=5),
        target_platforms=[PlatformId.ZHIHU],
        routes=[raw_route],
    )
    assert report.items[0].model == expected_primary


@pytest.mark.asyncio
async def test_model_router_platform_override_cjk_typography_and_8platform_offline_fallback(tmp_path: Path) -> None:
    settings = RuntimeSettings(
        data_dir=tmp_path / "router_data",
        workspace_dir=tmp_path,
        environ={},
        global_gemini_env_path=None,
    )
    with ContentSpaceStore(settings) as store:
        router = ModelRouter(settings=settings, store=store)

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
        assert router.resolve_route(TaskCapability.DEEP_REWRITE, PlatformId.CSDN).model == "gemini-4-hydrogen"
        assert len(store.list_routes()) == len(custom_routes)

        # Custom fallback_fn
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

        # Built-in offline fallback across all 8 platforms + language-aware persona reply
        for plat in PlatformId:
            draft_text, _, draft_cost = await router.generate_text(
                prompt="跨模态内容架构实战\n统一中间表示驱动八大平台\n极低成本自动生成",
                capability=TaskCapability.DEEP_REWRITE,
                platform=plat,
                allow_live_api=False,
            )
            assert "跨模态内容架构实战" in draft_text
            assert draft_cost == 0.0

        en_reply, en_model, en_cost = await router.generate_text(
            prompt="Reader asks about SQLite WAL concurrency",
            capability=TaskCapability.PERSONA_REPLY,
            platform=PlatformId.X,
            allow_live_api=True,
        )
        assert "SQLite WAL concurrency" in en_reply
        assert en_model == "gemini-4-hydrogen (local-fallback)"
        assert en_cost == 0.0

        # CJK typography polisher protects fenced code blocks and URLs
        raw_cjk = "在Python3里用SQLite实现WAL模式，预算$0.02！详见 `code_var` 与 https://example.com/a_b 。"
        polished = polish_cjk_typography(raw_cjk)
        assert "在 Python3 里用 SQLite 实现 WAL 模式" in polished
        assert "预算 $0.02！" in polished
        assert "`code_var`" in polished
        assert "https://example.com/a_b" in polished

    shutil.rmtree(settings.data_dir)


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
        assert model_used == "gemini-4-hydrogen"
        assert cost > 0.0
        mock_client_cls.assert_called_once()
        mock_client_instance.interactions.create.assert_called_once_with(
            model="gemini-4-hydrogen",
            input="Rewrite this technical post for Zhihu.",
            system_instruction="Use deep analytical Zhihu style.",
        )
        mock_client_instance.close.assert_called_once()

    # Graceful fallback when Gemini primary & fallback both raise network/API error
    failing_client = MagicMock()
    failing_client.interactions.create.side_effect = RuntimeError("Simulated network timeout")
    with patch("google.genai.Client", return_value=failing_client):
        fb_text, fb_model, fb_cost = await router.generate_text(
            prompt="投诉侵权问题需要立刻处理",
            capability=TaskCapability.FAST_TRIAGE,
            allow_live_api=True,
        )
        assert "Offline Triage" in fb_text
        assert "priority=critical_alert" in fb_text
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


@pytest.mark.asyncio
async def test_openai_compat_timeout_429_500_malformed_and_cross_provider_gemini_failover(tmp_path: Path) -> None:
    # Case A: DeepSeek / OpenAI fails -> seamlessly fails over to Gemini fallback_model when GEMINI_API_KEY exists
    settings_with_gemini = RuntimeSettings(
        data_dir=tmp_path / "cross_failover_a",
        workspace_dir=tmp_path,
        environ={
            "DEEPSEEK_API_KEY": "dummy-ds-key",
            "OPENAI_API_KEY": "dummy-oai-key",
            "GEMINI_API_KEY": "dummy-gem-key",
        },
        global_gemini_env_path=None,
    )
    router_a = ModelRouter(settings=settings_with_gemini)
    router_a.apply_preset("deepseek_saver")

    req = httpx.Request("POST", "https://api.deepseek.com/v1/chat/completions")
    failures: list[Any] = [
        httpx.TimeoutException("Read timed out"),
        httpx.HTTPStatusError("429 Too Many Requests", request=req, response=httpx.Response(429, request=req)),
        httpx.HTTPStatusError("500 Internal Server Error", request=req, response=httpx.Response(500, request=req)),
    ]
    for err in failures:
        bad_http = AsyncMock()
        bad_http.__aenter__.return_value.post.side_effect = err
        gem_backup = MagicMock()
        gem_backup.interactions.create.return_value = SimpleNamespace(
            output_text="Cross-provider Gemini backup",
            usage=SimpleNamespace(total_input_tokens=400, total_output_tokens=200),
        )
        with patch("httpx.AsyncClient", return_value=bad_http), patch("google.genai.Client", return_value=gem_backup):
            txt, model_used, cost = await router_a.generate_text(
                prompt="Cross-provider resilience test",
                capability=TaskCapability.DEEP_REWRITE,
                allow_live_api=True,
            )
            assert txt == "Cross-provider Gemini backup"
            assert model_used == "gemini-3.5-flash-lite"
            assert cost > 0.0

    # Malformed HTTP 200 payloads (`{"choices": []}` or blank message content) also cleanly fail over
    for bad_payload in ({"choices": []}, {"choices": [{"message": {"content": "   "}}], "usage": None}):
        bad_resp = MagicMock()
        bad_resp.raise_for_status.return_value = None
        bad_resp.json.return_value = bad_payload
        bad_http = AsyncMock()
        bad_http.__aenter__.return_value.post.return_value = bad_resp

        gem_fail = MagicMock()
        gem_fail.interactions.create.side_effect = RuntimeError("Gemini backup also offline")
        with patch("httpx.AsyncClient", return_value=bad_http), patch("google.genai.Client", return_value=gem_fail):
            fb_txt, fb_model, fb_cost = await router_a.generate_text(
                prompt="Malformed HTTP 200 fallback check",
                capability=TaskCapability.DEEP_REWRITE,
                allow_live_api=True,
            )
            assert "Malformed HTTP 200 fallback check" in fb_txt
            assert fb_model == "deepseek-chat (local-fallback)"
            assert fb_cost == 0.0

    # Case B: openai_compat provider using OPENAI_API_KEY fallback when DEEPSEEK_API_KEY is absent
    settings_compat = RuntimeSettings(
        data_dir=tmp_path / "cross_failover_b",
        workspace_dir=tmp_path,
        environ={"OPENAI_API_KEY": "dummy-oai-compat-key"},
        global_gemini_env_path=None,
    )
    router_b = ModelRouter(
        settings=settings_compat,
        routes=[
            ModelRouteConfig(
                capability=TaskCapability.DEEP_REWRITE,
                provider="openai_compat",
                model="deepseek-chat",
                fallback_model="gemini-3.5-flash-lite",
            )
        ],
    )
    ok_resp = MagicMock()
    ok_resp.raise_for_status.return_value = None
    ok_resp.json.return_value = {
        "choices": [{"message": {"content": "Compat gateway success"}}],
        "usage": None,
    }
    ok_http = AsyncMock()
    ok_http.__aenter__.return_value.post.return_value = ok_resp
    with patch("httpx.AsyncClient", return_value=ok_http):
        c_txt, c_model, c_cost = await router_b.generate_text("Compat test", allow_live_api=True)
        assert c_txt == "Compat gateway success"
        assert c_model == "deepseek-chat"
        assert c_cost > 0.0


@pytest.mark.asyncio
async def test_gemini_empty_output_multipart_steps_and_double_failure_fallback(tmp_path: Path) -> None:
    settings = RuntimeSettings(
        data_dir=tmp_path / "steps_data",
        workspace_dir=tmp_path,
        environ={"GEMINI_API_KEY": "dummy-test-gemini-credential"},
        global_gemini_env_path=None,
    )
    router = ModelRouter(settings=settings)

    # 1. Primary returns whitespace-only output_text -> triggers fallback_model -> extracts trailing model_output parts
    blank_primary = SimpleNamespace(output_text="   \n\t  ", steps=[], usage=None)
    multipart_fallback = SimpleNamespace(
        output_text=None,
        steps=[
            SimpleNamespace(type="thought", summary="Internal reasoning"),
            SimpleNamespace(type="function_call", name="noop"),
            SimpleNamespace(
                type="model_output",
                content=[
                    SimpleNamespace(text="Part 1 from fallback"),
                    SimpleNamespace(text="Part 2 from fallback"),
                ],
            ),
        ],
        usage=None,
    )
    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = [blank_primary, multipart_fallback]
    with patch("google.genai.Client", return_value=mock_client):
        text, model_used, cost = await router.generate_text(
            prompt="Test multipart step failover",
            capability=TaskCapability.DEEP_REWRITE,
            allow_live_api=True,
        )
        assert text == "Part 1 from fallback\nPart 2 from fallback"
        assert model_used == "gemini-3.5-flash-lite"
        assert cost > 0.0

    # 2. Primary fails AND fallback returns empty string -> deterministic local fallback ($0.00)
    double_fail_client = MagicMock()
    double_fail_client.interactions.create.side_effect = [
        RuntimeError("Primary error"),
        SimpleNamespace(output_text="", steps=[], usage=None),
    ]
    with patch("google.genai.Client", return_value=double_fail_client):
        fb_text, fb_model, fb_cost = await router.generate_text(
            prompt="OpenAI fallback test",
            capability=TaskCapability.DEEP_REWRITE,
            allow_live_api=True,
        )
        assert "OpenAI fallback test" in fb_text
        assert fb_model == "gemini-4-hydrogen (local-fallback)"
        assert fb_cost == 0.0


@pytest.mark.asyncio
async def test_gemini_decision_2_v1beta_routing_pricing_validation_and_offline_fallback(tmp_path: Path) -> None:
    # Verify exact $0.10 / 1M input-only pricing ($0.00 output tokens even if non-zero output_tokens passed)
    assert estimate_text_cost_usd("gemini-decision-2", 1_000_000, 0, provider="gemini") == pytest.approx(0.10, abs=1e-6)
    assert estimate_text_cost_usd("gemini-decision-2", 1_000_000, 999_999, provider="gemini") == pytest.approx(
        0.10, abs=1e-6
    )

    settings = RuntimeSettings(
        data_dir=tmp_path / "decision_data",
        workspace_dir=tmp_path,
        environ={"GEMINI_API_KEY": "dummy-decision-credential"},
        global_gemini_env_path=None,
    )
    router = ModelRouter(settings=settings)

    questions = {
        "is_pr_crisis": {
            "type": "noul",
            "instructions": "Does this comment pose an immediate PR or legal crisis?",
        },
        "certain_zero": {
            "type": "noul",
            "instructions": "Extreme 0.0 calibration boundary check",
        },
        "certain_one": {
            "type": "noul",
            "instructions": "Extreme 1.0 calibration boundary check",
        },
        "triage_bucket": {
            "type": "choice",
            "instructions": "Classify incoming reader comment urgency.",
            "criteria": {
                "critical_alert": "Urgent PR risk or business inquiry",
                "high_value": "Deep technical question worth personal reply",
                "routine_safe": "Friendly praise or standard comment",
            },
        },
        "technical_depth": {
            "type": "score",
            "instructions": "Score technical depth of the comment.",
            "criteria": ["0: Emoji or noise", "1: Basic praise", "2: Concrete engineering question"],
        },
    }

    fake_decision_response = SimpleNamespace(
        answers={
            "is_pr_crisis": SimpleNamespace(type="noul", noul=0.12, confidence=0.88),
            "certain_zero": SimpleNamespace(type="noul", noul=0.0, confidence=1.0),
            "certain_one": SimpleNamespace(type="noul", noul=1.0, confidence=1.0),
            "triage_bucket": SimpleNamespace(
                type="choice",
                choice="high_value",
                confidence=0.81,
                probabilities={"critical_alert": 0.04, "high_value": 0.81, "routine_safe": 0.15},
            ),
            "technical_depth": SimpleNamespace(
                type="score",
                score=1.85,
                confidence=0.91,
                probabilities={"0": 0.02, "1": 0.11, "2": 0.87},
                legend={"0": "0: Emoji or noise", "1": "1: Basic praise", "2": "2: Concrete engineering question"},
            ),
        },
        usage=SimpleNamespace(total_input_tokens=10_000, total_output_tokens=50_000),
    )

    mock_client = MagicMock()
    mock_client.decisions.create.return_value = fake_decision_response

    with patch("google.genai.Client", return_value=mock_client) as mock_client_cls:
        answers, model_used, cost = await router.decide(
            input_data="请问 SQLite WAL 在高并发多线程写入下的锁粒度如何演进？",
            questions=questions,
            allow_live_api=True,
        )
        mock_client_cls.assert_called_once_with(
            api_key="dummy-decision-credential",
            http_options={"api_version": "v1beta"},
        )
        mock_client.decisions.create.assert_called_once()
        mock_client.close.assert_called_once()

        assert model_used == "gemini-decision-2"
        # 10,000 input tokens at $0.10 / 1M = $0.001 (50,000 output tokens billed at $0.00)
        assert cost == pytest.approx(0.001, abs=1e-6)

        assert isinstance(answers["is_pr_crisis"], DecisionAnswer)
        assert answers["is_pr_crisis"].noul == pytest.approx(0.12)
        assert answers["is_pr_crisis"]["confidence"] == pytest.approx(0.88)
        # Full [0, 1] noul bounds preserved without legacy [0.01, 0.99] clamping
        assert answers["certain_zero"].noul == 0.0
        assert answers["certain_one"].noul == 1.0
        assert answers["triage_bucket"].choice == "high_value"
        assert answers["technical_depth"].score == pytest.approx(1.85)
        assert answers["technical_depth"].confidence == pytest.approx(0.91)

    # Offline fallback (allow_live_api=False OR API error) returns calibrated $0.00 answers
    fb_answers, fb_model, fb_cost = await router.decide(
        input_data="Urgent architecture benchmark question on database risk",
        questions=questions,
        allow_live_api=False,
    )
    assert fb_model == "gemini-decision-2 (local-fallback)"
    assert fb_cost == 0.0
    assert 0.0 <= fb_answers["is_pr_crisis"].noul <= 1.0
    assert fb_answers["triage_bucket"].choice in ("critical_alert", "high_value", "routine_safe")
    assert sum(fb_answers["triage_bucket"].probabilities.values()) == pytest.approx(1.0, abs=1e-5)
    assert 0.0 <= fb_answers["technical_depth"].score <= 2.0

    # Schema & multimodal resolution guards
    with pytest.raises(ValueError):
        await router.decide("text", {})
    with pytest.raises(ValueError):
        await router.decide(
            [{"type": "video", "uri": "gs://demo/clip.mp4", "resolution": "ultra_high"}],
            {"q1": {"type": "noul", "instructions": "Check video"}},
            allow_live_api=False,
        )
    with pytest.raises(ValueError):
        await router.decide(
            "text",
            {"bad_choice": {"type": "choice", "instructions": "Only 1 option", "criteria": {"only_one": "desc"}}},
            allow_live_api=False,
        )


# =====================================================================
# 4. CostEstimatorGate Boundaries, Settings Wiring & Preset Comparison Tests
# =====================================================================


def test_cost_gate_l0_and_l1_stay_under_default_budget_without_approval() -> None:
    gate = CostEstimatorGate()
    ir = _sample_ir()
    all_platforms = list(PlatformId)

    report_l0 = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=all_platforms,
        video_tier=VideoTier.L0_SCRIPT_BUNDLE,
        budget_threshold_usd=0.20,
    )
    assert report_l0.requires_user_approval is False
    assert report_l0.approval_reason == ""
    assert 0.015 < report_l0.total_estimated_cost_usd < 0.12
    assert_report_totals_consistent(report_l0)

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
    assert_report_totals_consistent(report_l1)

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
    assert "立省 $" in report_l2.approval_reason

    report_l2_high_budget = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=[PlatformId.BILIBILI],
        video_tier=VideoTier.L2_GENERATIVE_AI,
        budget_threshold_usd=1.00,
    )
    assert report_l2_high_budget.requires_user_approval is True
    assert "确认" in report_l2_high_budget.approval_reason

    report_strict_budget = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=[PlatformId.ZHIHU, PlatformId.XIAOYUZHOU],
        video_tier=VideoTier.L1_MOTION_SLIDES,
        budget_threshold_usd=0.01,
    )
    assert report_strict_budget.requires_user_approval is True
    assert "超出" in report_strict_budget.approval_reason
    assert "省钱方案" in report_strict_budget.approval_reason


def test_cost_gate_exact_budget_boundary_and_micro_budget_formatting() -> None:
    gate = CostEstimatorGate()
    ir = _sample_ir(char_multiplier=20)
    platforms = [PlatformId.ZHIHU, PlatformId.X]

    exact_total = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=platforms,
        video_tier=VideoTier.L0_SCRIPT_BUNDLE,
        budget_threshold_usd=10.0,
    ).total_estimated_cost_usd
    assert exact_total > 0.0

    # 1. total == threshold -> requires_user_approval MUST be False
    rep_equal = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=platforms,
        video_tier=VideoTier.L0_SCRIPT_BUNDLE,
        budget_threshold_usd=exact_total,
    )
    assert rep_equal.requires_user_approval is False
    assert rep_equal.approval_reason == ""
    assert_report_totals_consistent(rep_equal)

    # 2. total > threshold by $0.000001 -> requires_user_approval MUST be True
    rep_over = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=platforms,
        video_tier=VideoTier.L0_SCRIPT_BUNDLE,
        budget_threshold_usd=round(exact_total - 0.000001, 6),
    )
    assert rep_over.requires_user_approval is True
    assert "超出" in rep_over.approval_reason
    assert_report_totals_consistent(rep_over)

    # 3. total < threshold by $0.000001 -> requires_user_approval MUST be False
    rep_under = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=platforms,
        video_tier=VideoTier.L0_SCRIPT_BUNDLE,
        budget_threshold_usd=round(exact_total + 0.000001, 6),
    )
    assert rep_under.requires_user_approval is False
    assert_report_totals_consistent(rep_under)

    # 4. Micro-budget ($0.005) does not format misleadingly as "$0.00"
    rep_micro = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=[PlatformId.ZHIHU, PlatformId.XIAOYUZHOU],
        budget_threshold_usd=0.005,
    )
    assert rep_micro.requires_user_approval is True
    assert "$0.0050" in rep_micro.approval_reason


def test_cost_gate_wires_settings_max_auto_cost_usd_and_deduplicates_platforms(tmp_path: Path) -> None:
    settings = RuntimeSettings(
        data_dir=tmp_path / "gate_cfg",
        workspace_dir=tmp_path,
        environ={"CONTENT_SPACE_MAX_AUTO_COST_USD": "0.02"},
        global_gemini_env_path=None,
    )
    gate = CostEstimatorGate(settings=settings)

    duplicated = [
        PlatformId.ZHIHU,
        PlatformId.X,
        PlatformId.ZHIHU,
        PlatformId.BILIBILI,
        PlatformId.X,
        PlatformId.BILIBILI,
    ]
    report = gate.estimate_adaptation_plan(
        ir=_sample_ir(),
        target_platforms=duplicated,
        video_tier=VideoTier.L1_MOTION_SLIDES,
    )
    assert report.budget_threshold_usd == pytest.approx(0.02)
    assert report.requires_user_approval is True

    rewrite_platforms = [i.target_platform for i in report.items if i.capability == TaskCapability.DEEP_REWRITE]
    assert rewrite_platforms == [PlatformId.ZHIHU, PlatformId.X, PlatformId.BILIBILI]
    assert len(report.items) == 4  # 3 rewrites + 1 Bilibili L1 item

    # Explicit budget_threshold_usd overrides settings.max_auto_cost_usd
    report_override = gate.estimate_adaptation_plan(
        ir=_sample_ir(),
        target_platforms=duplicated,
        video_tier=VideoTier.L1_MOTION_SLIDES,
        budget_threshold_usd=0.50,
    )
    assert report_override.budget_threshold_usd == pytest.approx(0.50)
    assert report_override.requires_user_approval is False

    # Empty target_platforms with L2_GENERATIVE_AI does not trigger false approval
    report_empty = gate.estimate_adaptation_plan(
        ir=_sample_ir(),
        target_platforms=[],
        video_tier=VideoTier.L2_GENERATIVE_AI,
    )
    assert report_empty.items == []
    assert report_empty.total_estimated_cost_usd == 0.0
    assert report_empty.requires_user_approval is False

    # Missing GEMINI_API_KEY in settings flags L2 generative video item as feasible=False
    report_l2_no_key = gate.estimate_adaptation_plan(
        ir=_sample_ir(),
        target_platforms=[PlatformId.BILIBILI],
        video_tier=VideoTier.L2_GENERATIVE_AI,
    )
    l2_items = [i for i in report_l2_no_key.items if i.capability == TaskCapability.VIDEO_GENERATION]
    assert len(l2_items) == 1
    assert l2_items[0].feasible is False
    assert report_l2_no_key.requires_user_approval is True


def test_cost_gate_reflects_cost_saver_routes_offline_local_and_compare_presets() -> None:
    gate = CostEstimatorGate()
    ir = _sample_ir(char_multiplier=120)
    text_platforms = [PlatformId.ZHIHU, PlatformId.CSDN, PlatformId.WECHAT_MP, PlatformId.X]

    comparison = gate.compare_presets(ir=ir, target_platforms=text_platforms)
    assert set(comparison.keys()) == set(COST_EFFICIENT_MODEL_PRESETS.keys())

    helium_cost = comparison["balanced"].total_estimated_cost_usd
    hydrogen_cost = comparison["hydrogen_saver"].total_estimated_cost_usd
    deepseek_cost = comparison["deepseek_saver"].total_estimated_cost_usd
    flash_lite_cost = comparison["ultra_flash_lite"].total_estimated_cost_usd
    offline_cost = comparison["offline_local"].total_estimated_cost_usd

    assert helium_cost > hydrogen_cost > deepseek_cost > 0.0
    assert hydrogen_cost > flash_lite_cost > 0.0
    assert offline_cost == 0.0

    # offline_local across all 8 platforms on L0 and L1 -> $0.00 everywhere (even if enable_live_image_gen=True)
    for tier in (VideoTier.L0_SCRIPT_BUNDLE, VideoTier.L1_MOTION_SLIDES):
        rep_off = gate.estimate_adaptation_plan(
            ir=ir,
            target_platforms=list(PlatformId),
            video_tier=tier,
            routes=get_preset_routes("offline_local"),
            enable_live_image_gen=True,
        )
        assert rep_off.total_estimated_cost_usd == 0.0
        assert rep_off.requires_user_approval is False
        assert all(item.estimated_cost_usd == 0.0 for item in rep_off.items)

    # offline_local on L2_GENERATIVE_AI still triggers safety gate & marks L2 infeasible offline
    rep_off_l2 = gate.estimate_adaptation_plan(
        ir=ir,
        target_platforms=[PlatformId.BILIBILI],
        video_tier=VideoTier.L2_GENERATIVE_AI,
        routes=get_preset_routes("offline_local"),
    )
    assert rep_off_l2.requires_user_approval is True
    assert rep_off_l2.items[-1].estimated_cost_usd == pytest.approx(0.35)
    assert rep_off_l2.items[-1].feasible is False


def test_token_and_cost_estimation_empty_zero_negative_boundaries(tmp_path: Path) -> None:
    assert estimate_tokens_from_text("") == 0
    assert estimate_tokens_from_text("a") == 1
    assert estimate_text_cost_usd("gemini-4-hydrogen", 0, 0) == 0.0
    assert estimate_text_cost_usd("gemini-4-hydrogen", -1000, -500) == 0.0
    assert estimate_text_cost_usd("gemini-4-hydrogen", 1_000_000, 1_000_000, provider="local_deterministic") == 0.0
    assert estimate_text_cost_usd("gemini-4-hydrogen (local-fallback)", 1_000_000, 1_000_000) == 0.0
    assert estimate_text_cost_usd("unlisted-future-model", 1_000_000, 1_000_000) == pytest.approx(2.50)

    settings = RuntimeSettings(
        data_dir=tmp_path / "tok_bounds",
        workspace_dir=tmp_path,
        environ={},
        global_gemini_env_path=None,
    )
    router = ModelRouter(settings=settings)
    assert router.estimate_cost(0, 0) == 0.0
    assert router.estimate_cost(-50, -50) == 0.0
    assert router.estimate_cost(1000, 500) > 0.0

    gate = CostEstimatorGate()
    # Empty IR (0 sections, empty raw_text)
    empty_ir = CanonicalContentIR(title="")
    rep_empty_ir = gate.estimate_adaptation_plan(
        ir=empty_ir,
        target_platforms=[PlatformId.XIAOHONGSHU, PlatformId.XIAOYUZHOU],
    )
    assert_report_totals_consistent(rep_empty_ir)
    xhs_cards = next(i for i in rep_empty_ir.items if i.capability == TaskCapability.IMAGE_GENERATION)
    xyz_audio = next(i for i in rep_empty_ir.items if i.capability == TaskCapability.SPEECH_TTS)
    assert xhs_cards.estimated_media_units == 3.0
    assert xyz_audio.estimated_media_units == 90.0

    # 20 sections with negative estimated_seconds -> clamped to 8 cards max & 45.0s duration floor
    many_neg_ir = CanonicalContentIR(
        title="Clamping IR",
        sections=[ContentSection(heading=f"S{i}", estimated_seconds=-5.0) for i in range(20)],
    )
    rep_clamped = gate.estimate_adaptation_plan(
        ir=many_neg_ir,
        target_platforms=[PlatformId.XIAOHONGSHU, PlatformId.XIAOYUZHOU],
    )
    assert_report_totals_consistent(rep_clamped)
    xhs_cards2 = next(i for i in rep_clamped.items if i.capability == TaskCapability.IMAGE_GENERATION)
    xyz_audio2 = next(i for i in rep_clamped.items if i.capability == TaskCapability.SPEECH_TTS)
    assert xhs_cards2.estimated_media_units == 8.0
    assert xyz_audio2.estimated_media_units == 45.0
