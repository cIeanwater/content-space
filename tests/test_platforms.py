"""Comprehensive offline unit tests for 8-platform specs, validators, connectors, APIs, and MCP bridges."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from content_space.contracts import (
    AdaptedArtifact,
    ConnectorMode,
    MediaAsset,
    Modality,
    PlatformConnectorProtocol,
    PlatformId,
)
from content_space.platforms import (
    CONNECTOR_CLASSES,
    PLATFORM_SPECS,
    PLATFORM_STUDIO_URLS,
    BilibiliConnector,
    CsdnConnector,
    ExternalMCPBridgeConfig,
    ExternalMCPBridgeRegistry,
    PlatformRegistry,
    WechatMpConnector,
    XConnector,
    XiaohongshuConnector,
    XiaoyuzhouConnector,
    YoutubeConnector,
    ZhihuConnector,
    compute_x_weighted_length,
    create_platform_connector,
    get_platform_spec,
)


# =====================================================================
# 1. Platform Specs & Protocol Conformance Tests
# =====================================================================


def test_all_eight_platform_specs_defined_and_accurate() -> None:
    assert set(PLATFORM_SPECS.keys()) == set(PlatformId)
    assert set(PLATFORM_STUDIO_URLS.keys()) == set(PlatformId)
    assert set(CONNECTOR_CLASSES.keys()) == set(PlatformId)

    zhihu = get_platform_spec(PlatformId.ZHIHU)
    assert zhihu.primary_modality == Modality.ARTICLE_MARKDOWN
    assert zhihu.title_max_length == 100
    assert zhihu.body_max_length == 50000
    assert zhihu.max_tags == 5
    assert zhihu.cover_aspect_ratio == "16:9"
    assert zhihu.allows_external_links is True

    xhs = get_platform_spec(PlatformId.XIAOHONGSHU)
    assert xhs.primary_modality == Modality.VISUAL_CARDS
    assert xhs.title_max_length == 20
    assert xhs.body_max_length == 1000
    assert xhs.max_tags == 10
    assert xhs.cover_aspect_ratio == "3:4"
    assert xhs.allows_external_links is False
    assert xhs.supports_markdown is False
    for required_pattern in (
        "微信号",
        "加V",
        "vx:",
        "私信领",
        "全网第一",
        "国家级",
        "绝对有效",
        "http://",
        "https://",
    ):
        assert required_pattern in xhs.forbidden_patterns

    bili = get_platform_spec(PlatformId.BILIBILI)
    assert bili.primary_modality == Modality.VIDEO_LANDSCAPE
    assert Modality.ARTICLE_MARKDOWN in bili.supported_modalities
    assert bili.title_max_length == 80
    assert bili.body_max_length == 2000
    assert bili.max_tags == 12
    assert bili.cover_aspect_ratio == "16:9"

    x_spec = get_platform_spec(PlatformId.X)
    assert x_spec.primary_modality == Modality.MICRO_POST_THREAD
    assert x_spec.title_max_length == 280
    assert x_spec.body_max_length == 280
    assert x_spec.max_tags == 4
    assert x_spec.cover_aspect_ratio == "16:9"
    assert x_spec.default_connector_mode == ConnectorMode.OFFICIAL_API

    csdn = get_platform_spec(PlatformId.CSDN)
    assert csdn.primary_modality == Modality.ARTICLE_MARKDOWN
    assert csdn.title_max_length == 100
    assert csdn.body_max_length == 60000
    assert csdn.max_tags == 5
    assert csdn.cover_aspect_ratio == "16:9"

    wechat = get_platform_spec(PlatformId.WECHAT_MP)
    assert wechat.primary_modality == Modality.RICH_HTML
    assert wechat.title_max_length == 64
    assert wechat.body_max_length == 25000
    assert wechat.max_tags == 3
    assert wechat.cover_aspect_ratio == "2.35:1"
    assert wechat.allows_external_links is False
    assert wechat.supports_markdown is False
    assert wechat.default_connector_mode == ConnectorMode.OFFICIAL_API

    xyz = get_platform_spec(PlatformId.XIAOYUZHOU)
    assert xyz.primary_modality == Modality.AUDIO_PODCAST
    assert xyz.title_max_length == 80
    assert xyz.body_max_length == 10000
    assert xyz.max_tags == 5
    assert xyz.cover_aspect_ratio == "1:1"

    yt = get_platform_spec(PlatformId.YOUTUBE)
    assert yt.primary_modality == Modality.VIDEO_LANDSCAPE
    assert Modality.VIDEO_SHORT in yt.supported_modalities
    assert yt.title_max_length == 100
    assert yt.body_max_length == 5000
    assert yt.max_tags == 15
    assert yt.cover_aspect_ratio == "16:9"
    assert yt.default_connector_mode == ConnectorMode.OFFICIAL_API


def test_get_platform_spec_returns_isolated_copy_and_connectors_satisfy_protocol() -> None:
    mutated = get_platform_spec("zhihu")
    mutated.external_mcp_server = "temp-server"
    assert PLATFORM_SPECS[PlatformId.ZHIHU].external_mcp_server is None

    for platform_id in PlatformId:
        connector = create_platform_connector(platform_id)
        assert isinstance(connector, PlatformConnectorProtocol)
        assert connector.spec.id == platform_id


# =====================================================================
# 2. All 8 Platform Validation Rule Tests
# =====================================================================


def test_zhihu_validation_rules() -> None:
    conn = ZhihuConnector()
    valid = AdaptedArtifact(
        content_id="ir_1",
        platform=PlatformId.ZHIHU,
        modality=Modality.ARTICLE_MARKDOWN,
        title="大模型多平台内容分发架构演进与实践结论",
        body_text="## 核心结论\n\n基于统一语义中间表示（IR）实现一次创作八端适配。",
        tags=["AI", "大模型", "架构设计"],
    )
    assert conn.validate(valid) == []

    invalid = AdaptedArtifact(
        content_id="ir_1",
        platform=PlatformId.ZHIHU,
        modality=Modality.ARTICLE_MARKDOWN,
        title="知" * 105,
        body_text="文末扫码进群私信领资料！",
        tags=["t1", "t2", "t3", "t4", "t5", "t6"],
    )
    warnings = conn.validate(invalid)
    assert any("Title length" in w for w in warnings)
    assert any("Tag count" in w for w in warnings)
    assert any("扫码进群" in w for w in warnings)


def test_xiaohongshu_validation_title_forbidden_words_and_image_requirement() -> None:
    conn = XiaohongshuConnector()
    card_asset = MediaAsset(kind="image", path="card_01.png", mime_type="image/png", width=900, height=1200)

    valid = AdaptedArtifact(
        content_id="ir_2",
        platform=PlatformId.XIAOHONGSHU,
        modality=Modality.VISUAL_CARDS,
        title="3步搞定多平台排版效率翻倍✨",  # <= 20 chars
        body_text="以前发8个平台要排一整天😭\n现在一键生成视觉卡片，太省心了！",
        tags=["效率工具", "自媒体运营"],
        assets=[card_asset],
    )
    assert len(valid.title) <= 20
    assert conn.validate(valid) == []

    invalid = AdaptedArtifact(
        content_id="ir_2",
        platform=PlatformId.XIAOHONGSHU,
        modality=Modality.VISUAL_CARDS,
        title="这是一个超过二十个字符的小红书超长违规标题测试样例",
        body_text="全网第一工具！加V或关注微信号私信领教程 https://example.com",
        tags=[f"tag{i}" for i in range(12)],
        assets=[],  # Missing required image asset
    )
    warnings = conn.validate(invalid)
    assert any("Title length" in w and "20" in w for w in warnings)
    assert any("Tag count" in w for w in warnings)
    assert any("image asset" in w for w in warnings)
    assert any("全网第一" in w for w in warnings)
    assert any("加V" in w for w in warnings)
    assert any("微信号" in w for w in warnings)
    assert any("https://" in w or "External URL" in w for w in warnings)


def test_bilibili_validation_rules() -> None:
    conn = BilibiliConnector()
    valid_video = AdaptedArtifact(
        content_id="ir_3",
        platform=PlatformId.BILIBILI,
        modality=Modality.VIDEO_LANDSCAPE,
        title="【硬核实测】用一套代码打通8大内容平台分发！",
        subtitle_or_hook="前5秒直接看全平台并发导出效果！",
        body_text="00:00 高能演示\n02:15 架构拆解\n记得弹幕扣1一键三连！",
        tags=["科技", "编程", "AI工具"],
    )
    assert conn.validate(valid_video) == []

    valid_article = AdaptedArtifact(
        content_id="ir_3",
        platform=PlatformId.BILIBILI,
        modality=Modality.ARTICLE_MARKDOWN,
        title="B站专栏技术复盘",
        body_text="# 架构复盘\n\n支持B站专栏Markdown投递。",
        tags=["专栏"],
    )
    assert conn.validate(valid_article) == []

    invalid = AdaptedArtifact(
        content_id="ir_3",
        platform=PlatformId.BILIBILI,
        modality=Modality.VIDEO_LANDSCAPE,
        title="B" * 85,
        body_text="代刷三连服务" + ("内容" * 1005),
        tags=[f"t{i}" for i in range(13)],
    )
    warnings = conn.validate(invalid)
    assert any("Title length" in w for w in warnings)
    assert any("Body length" in w for w in warnings)
    assert any("Tag count" in w for w in warnings)
    assert any("代刷三连" in w for w in warnings)


def test_x_thread_and_single_tweet_280_char_validation() -> None:
    conn = XConnector()
    valid_thread = AdaptedArtifact(
        content_id="ir_4",
        platform=PlatformId.X,
        modality=Modality.MICRO_POST_THREAD,
        title="1/3 Why creators need a Canonical Content IR",
        body_text="Full joined preview " * 30,  # >280 joined preview is OK when thread_items exist
        thread_items=[
            "1/3 Why creators need a Canonical Content IR instead of copy-pasting across 8 tabs.",
            "2/3 Each platform has native physics: 20-char hooks on XHS, inline CSS on WeChat, 00:00 chapters on YouTube.",
            "3/3 Validate deterministically offline before publishing anywhere. #CreatorTools #MCP",
        ],
        tags=["CreatorTools", "MCP"],
    )
    assert conn.validate(valid_thread) == []

    overlong_tweet = "A" * 285
    invalid_thread = AdaptedArtifact(
        content_id="ir_4",
        platform=PlatformId.X,
        modality=Modality.MICRO_POST_THREAD,
        title="Thread hook",
        thread_items=["1/2 Short hook tweet.", overlong_tweet],
        tags=["t1", "t2", "t3", "t4", "t5"],
    )
    warnings = conn.validate(invalid_thread)
    assert any("thread item #2" in w and "280" in w for w in warnings)
    assert any("Tag count" in w for w in warnings)

    invalid_single = AdaptedArtifact(
        content_id="ir_4",
        platform=PlatformId.X,
        modality=Modality.MICRO_POST_THREAD,
        title="Hook",
        body_text="X" * 290,
        thread_items=[],
    )
    single_warnings = conn.validate(invalid_single)
    assert any("280" in w for w in single_warnings)


def test_csdn_validation_rules() -> None:
    conn = CsdnConnector()
    valid = AdaptedArtifact(
        content_id="ir_5",
        platform=PlatformId.CSDN,
        modality=Modality.ARTICLE_MARKDOWN,
        title="Python 3.11 + MCP 构建多平台内容适配网关实战",
        body_text="[TOC]\n\n## 1. 背景介绍\n\n```python\nprint('hello mcp')\n```",
        tags=["Python", "MCP", "Agent"],
    )
    assert conn.validate(valid) == []

    invalid = AdaptedArtifact(
        content_id="ir_5",
        platform=PlatformId.CSDN,
        modality=Modality.ARTICLE_MARKDOWN,
        title="C" * 101,
        body_text="提供外挂源码与私信付费代写",
        tags=["1", "2", "3", "4", "5", "6"],
    )
    warnings = conn.validate(invalid)
    assert any("Title length" in w for w in warnings)
    assert any("Tag count" in w for w in warnings)
    assert any("外挂源码" in w for w in warnings)


def test_wechat_mp_html_and_external_link_validation() -> None:
    conn = WechatMpConnector()
    valid_with_footnotes = AdaptedArtifact(
        content_id="ir_6",
        platform=PlatformId.WECHAT_MP,
        modality=Modality.RICH_HTML,
        title="微信公众号高质量内联排版与外链脚注化实践",
        body_text="核心架构详见技术报告[1]。\n\n参考资料\n[1] MCP Spec: https://modelcontextprotocol.io",
        rendered_html=(
            '<div style="font-size:16px;line-height:1.8;">'
            "<p>核心架构详见技术报告<sup>[1]</sup>，以及<a href=\"https://mp.weixin.qq.com/s/abc\">往期文章</a>。</p>"
            '<section data-footnotes="true"><h4>参考资料</h4><p>[1] MCP Spec: https://modelcontextprotocol.io</p></section>'
            "</div>"
        ),
        tags=["AI工程", "架构"],
    )
    assert conn.validate(valid_with_footnotes) == []

    missing_html_and_leaked_link = AdaptedArtifact(
        content_id="ir_6",
        platform=PlatformId.WECHAT_MP,
        modality=Modality.RICH_HTML,
        title="微信" * 35,  # 70 chars > 64
        body_text="点击访问外部链接 https://github.com/example/repo 查看源码",
        rendered_html="",
        tags=["t1", "t2", "t3", "t4"],
    )
    warnings = conn.validate(missing_html_and_leaked_link)
    assert any("rendered_html" in w for w in warnings)
    assert any("External link leakage" in w for w in warnings)
    assert any("Title length" in w for w in warnings)
    assert any("Tag count" in w for w in warnings)

    clickable_anchor_leak = AdaptedArtifact(
        content_id="ir_6",
        platform=PlatformId.WECHAT_MP,
        modality=Modality.RICH_HTML,
        title="外链超链接检测",
        rendered_html='<p style="color:#333;">请点击 <a href="https://example.org/docs">官方文档</a></p>',
    )
    anchor_warnings = conn.validate(clickable_anchor_leak)
    assert any("External link leakage" in w for w in anchor_warnings)


def test_xiaoyuzhou_and_youtube_zero_timestamp_validation() -> None:
    xyz = XiaoyuzhouConnector()
    valid_podcast = AdaptedArtifact(
        content_id="ir_7",
        platform=PlatformId.XIAOYUZHOU,
        modality=Modality.AUDIO_PODCAST,
        title="EP.12 为什么创作者需要跨模态内容工作流",
        body_text="大家好，欢迎来到本期播客，今天我们聊聊多平台创作。",
        show_notes="00:00 开场与核心痛点\n04:20 跨模态DAG设计\n12:10 听众问答",
        tags=["播客", "AI创作"],
    )
    assert xyz.validate(valid_podcast) == []

    invalid_podcast = valid_podcast.model_copy(
        update={"show_notes": "01:30 忘记写零点起始锚点\n05:00 第二部分"}
    )
    xyz_warnings = xyz.validate(invalid_podcast)
    assert any("00:00" in w for w in xyz_warnings)

    yt = YoutubeConnector()
    valid_yt = AdaptedArtifact(
        content_id="ir_8",
        platform=PlatformId.YOUTUBE,
        modality=Modality.VIDEO_LANDSCAPE,
        title="Build an 8-Platform Content Engine with MCP",
        body_text="Full architecture walkthrough and live demo.",
        show_notes="00:00 Intro & Demo\n02:30 Canonical IR\n06:45 MCP Bridges",
        tags=["MCP", "Python", "AI"],
    )
    assert yt.validate(valid_yt) == []

    invalid_yt_no_zero = valid_yt.model_copy(
        update={"show_notes": "00:45 Late First Chapter\n03:00 Main Content"}
    )
    yt_warnings = yt.validate(invalid_yt_no_zero)
    assert any("00:00" in w for w in yt_warnings)

    invalid_yt_bad_order = valid_yt.model_copy(
        update={"show_notes": "01:10 First Section\n00:00 Misplaced Zero"}
    )
    yt_order_warnings = yt.validate(invalid_yt_bad_order)
    assert any("00:00" in w for w in yt_order_warnings)


# =====================================================================
# 3. Export Ready Bundle Creation Tests
# =====================================================================


@pytest.mark.parametrize(
    ("platform_id", "modality", "expected_copy_files", "expected_studio_url"),
    [
        (PlatformId.WECHAT_MP, Modality.RICH_HTML, ["wechat_article.html"], "https://mp.weixin.qq.com"),
        (PlatformId.X, Modality.MICRO_POST_THREAD, ["thread_tweets.md", "thread.json"], "https://x.com/compose/post"),
        (PlatformId.XIAOYUZHOU, Modality.AUDIO_PODCAST, ["shownotes_and_script.md"], "https://podcaster.xiaoyuzhoufm.com"),
        (PlatformId.XIAOHONGSHU, Modality.VISUAL_CARDS, ["xiaohongshu_copy.txt"], "https://creator.xiaohongshu.com"),
        (PlatformId.ZHIHU, Modality.ARTICLE_MARKDOWN, ["article.md"], "https://zhuanlan.zhihu.com/write"),
        (PlatformId.CSDN, Modality.ARTICLE_MARKDOWN, ["article.md"], "https://mp.csdn.net"),
        (PlatformId.BILIBILI, Modality.VIDEO_LANDSCAPE, ["video_description.md"], "https://member.bilibili.com"),
        (PlatformId.YOUTUBE, Modality.VIDEO_LANDSCAPE, ["video_description.md"], "https://studio.youtube.com"),
    ],
)
def test_export_ready_bundle_creates_all_native_files_assets_and_guide(
    tmp_path: Path,
    platform_id: PlatformId,
    modality: Modality,
    expected_copy_files: list[str],
    expected_studio_url: str,
) -> None:
    sample_asset_file = tmp_path / "cover_sample.png"
    sample_asset_file.write_bytes(b"\x89PNG\r\n\x1a\nfake_png_bytes")

    artifact = AdaptedArtifact(
        id="art_bundle01",
        content_id="ir_bundle",
        platform=platform_id,
        modality=modality,
        title="跨平台导出测试标题",
        subtitle_or_hook="一句话核心看点摘要",
        body_text="正文内容段落：深入理解多平台自动化适配。",
        rendered_html='<p style="font-size:16px;color:#222;">内联样式正文段落</p>',
        thread_items=["1/2 第一条推文内容", "2/2 第二条推文总结"],
        show_notes="00:00 开场导览\n02:00 核心方法论",
        tags=["AI", "ContentSpace"],
        assets=[
            MediaAsset(
                id="asset_cover",
                kind="image",
                path=str(sample_asset_file),
                mime_type="image/png",
            )
        ],
    )

    export_root = tmp_path / "exports"
    connector = create_platform_connector(platform_id)
    result = connector.export_ready_bundle(artifact, str(export_root))

    assert result.success is True
    assert result.connector_mode == ConnectorMode.EXPORT_BUNDLE
    assert result.status == "exported"
    assert len(result.manual_next_steps) == 3

    bundle_dir = Path(result.destination)
    assert bundle_dir == export_root / f"{platform_id.value}_{artifact.id}"
    assert bundle_dir.is_dir()

    manifest_path = bundle_dir / "manifest.json"
    guide_path = bundle_dir / "NEXT_STEPS_发布指引.md"
    bundled_asset = bundle_dir / "assets" / "cover_sample.png"

    assert manifest_path.is_file()
    assert guide_path.is_file()
    assert bundled_asset.is_file()
    assert bundled_asset.read_bytes() == sample_asset_file.read_bytes()

    guide_text = guide_path.read_text(encoding="utf-8")
    assert expected_studio_url in guide_text
    assert "1." in guide_text and "2." in guide_text and "3." in guide_text

    for expected_file in expected_copy_files:
        copy_path = bundle_dir / expected_file
        assert copy_path.is_file()
        assert copy_path.read_text(encoding="utf-8").strip() != ""

    if platform_id == PlatformId.CSDN:
        assert "[TOC]" in (bundle_dir / "article.md").read_text(encoding="utf-8")

    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_data["validation_passed"] is True
    assert manifest_data["studio_url"] == expected_studio_url
    assert len(manifest_data["copied_assets"]) == 1


# =====================================================================
# 4. Official API Mocked httpx Transport & Fallback Tests
# =====================================================================


async def test_x_connector_official_api_thread_post_and_fallback(tmp_path: Path) -> None:
    captured_requests: list[dict[str, Any]] = []
    placeholder_token = "test_only_x_oauth_placeholder"

    def _mock_x_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.x.com/2/tweets"
        assert request.headers["Authorization"] == f"Bearer {placeholder_token}"
        payload = json.loads(request.content.decode("utf-8"))
        captured_requests.append(payload)
        tweet_num = len(captured_requests)
        return httpx.Response(201, json={"data": {"id": f"190000{tweet_num}"}})

    artifact = AdaptedArtifact(
        id="art_x_live",
        content_id="ir_x",
        platform=PlatformId.X,
        modality=Modality.MICRO_POST_THREAD,
        title="X Thread API Test",
        thread_items=[
            "1/2 Shipping Content Space 8-platform hub!",
            "2/2 Zero hardcoded secrets & full MCP extensibility.",
        ],
        tags=["MCP"],
    )

    live_conn = XConnector(
        secret_getter=lambda key: placeholder_token if key == "X_ACCESS_TOKEN" else None,
        live_api=True,
        http_transport=httpx.MockTransport(_mock_x_handler),
    )
    api_result = await live_conn.publish_or_export(artifact, str(tmp_path))
    assert api_result.success is True
    assert api_result.connector_mode == ConnectorMode.OFFICIAL_API
    assert api_result.status == "published"
    assert api_result.destination == "https://x.com/i/web/status/1900001"
    assert len(captured_requests) == 2
    assert "reply" not in captured_requests[0]
    assert captured_requests[1]["reply"] == {"in_reply_to_tweet_id": "1900001"}

    # Fallback when no credentials exist
    fallback_conn = XConnector(secret_getter=lambda _: None, live_api=True)
    fb_result = await fallback_conn.publish_or_export(artifact, str(tmp_path / "fallback"))
    assert fb_result.success is True
    assert fb_result.connector_mode == ConnectorMode.EXPORT_BUNDLE
    assert "X_ACCESS_TOKEN" in fb_result.message
    assert (Path(fb_result.destination) / "thread.json").is_file()


async def test_wechat_mp_connector_official_api_draft_and_secret_redaction(tmp_path: Path) -> None:
    calls: list[str] = []
    dummy_appid = "wx_unit_test_appid"
    dummy_secret = "wx_unit_test_secret_placeholder"
    dummy_access_token = "wx_exchanged_short_lived_token"

    def _mock_wechat_handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/cgi-bin/token":
            assert request.url.params["appid"] == dummy_appid
            assert request.url.params["secret"] == dummy_secret
            return httpx.Response(200, json={"access_token": dummy_access_token, "expires_in": 7200})
        if request.url.path == "/cgi-bin/draft/add":
            assert request.url.params["access_token"] == dummy_access_token
            body = json.loads(request.content.decode("utf-8"))
            assert body["articles"][0]["title"] == "微信公众号API草稿推送测试"
            return httpx.Response(200, json={"media_id": "MEDIA_DRAFT_9988"})
        return httpx.Response(404)

    secrets_map = {
        "WECHAT_MP_APP_ID": dummy_appid,
        "WECHAT_MP_APP_SECRET": dummy_secret,
        "WECHAT_MP_THUMB_MEDIA_ID": "THUMB_001",
    }
    artifact = AdaptedArtifact(
        id="art_wx_01",
        content_id="ir_wx",
        platform=PlatformId.WECHAT_MP,
        modality=Modality.RICH_HTML,
        title="微信公众号API草稿推送测试",
        subtitle_or_hook="草稿箱直推验证",
        rendered_html='<p style="font-size:16px;">内联富文本内容</p>',
        tags=["微信开发"],
    )

    wx_conn = WechatMpConnector(
        secret_getter=secrets_map.get,
        live_api=True,
        http_transport=httpx.MockTransport(_mock_wechat_handler),
    )
    result = await wx_conn.publish_or_export(artifact, str(tmp_path))
    assert result.success is True
    assert result.connector_mode == ConnectorMode.OFFICIAL_API
    assert result.status == "published_draft"
    assert result.destination == "wechat_draft:MEDIA_DRAFT_9988"
    assert calls == ["/cgi-bin/token", "/cgi-bin/draft/add"]

    # Verify secret redaction if transport raises an error referencing request URL
    def _failing_wechat_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"Failed connecting to {request.url}", request=request)

    failing_conn = WechatMpConnector(
        secret_getter=secrets_map.get,
        live_api=True,
        http_transport=httpx.MockTransport(_failing_wechat_handler),
    )
    err_result = await failing_conn.publish_or_export(artifact, str(tmp_path))
    assert err_result.success is False
    assert dummy_secret not in err_result.message

    # Verify fallback to inline-styled HTML bundle when credentials are missing
    offline_conn = WechatMpConnector(secret_getter=lambda _: None, live_api=False)
    fb = await offline_conn.publish_or_export(artifact, str(tmp_path / "wx_fb"))
    assert fb.connector_mode == ConnectorMode.EXPORT_BUNDLE
    assert (Path(fb.destination) / "wechat_article.html").is_file()


async def test_youtube_connector_official_api_draft_and_metrics(tmp_path: Path) -> None:
    dummy_yt_token = "yt_unit_test_oauth_placeholder"

    def _mock_yt_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {dummy_yt_token}"
        if request.url.path == "/youtube/v3/videos":
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["status"]["privacyStatus"] == "private"
            assert "00:00" in payload["snippet"]["description"]
            return httpx.Response(200, json={"id": "yt_vid_777"})
        if request.url.path == "/youtube/v3/channels":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "snippet": {"title": "Content Space Lab", "customUrl": "@contentspacelab"},
                            "statistics": {
                                "subscriberCount": "12800",
                                "viewCount": "450000",
                                "videoCount": "42",
                            },
                        }
                    ]
                },
            )
        return httpx.Response(404)

    yt_conn = YoutubeConnector(
        secret_getter=lambda k: dummy_yt_token if k == "YOUTUBE_ACCESS_TOKEN" else None,
        live_api=True,
        http_transport=httpx.MockTransport(_mock_yt_handler),
    )
    artifact = AdaptedArtifact(
        id="art_yt_01",
        content_id="ir_yt",
        platform=PlatformId.YOUTUBE,
        modality=Modality.VIDEO_LANDSCAPE,
        title="Content Space Architecture Deep Dive",
        body_text="Learn how cross-modal content adaptation works.",
        show_notes="00:00 Intro\n03:20 Live Demo",
        tags=["MCP", "AI"],
    )

    pub_res = await yt_conn.publish_or_export(artifact, str(tmp_path))
    assert pub_res.success is True
    assert pub_res.connector_mode == ConnectorMode.OFFICIAL_API
    assert pub_res.destination == "https://studio.youtube.com/video/yt_vid_777/edit"

    metrics = await yt_conn.fetch_metrics()
    assert metrics.connected is True
    assert metrics.followers == 12800
    assert metrics.published_posts_count == 42


# =====================================================================
# 5. External MCP Bridge Persistence, Registry Merging & Stdio Routing
# =====================================================================


def test_external_mcp_bridge_rejects_raw_secret_values_in_env_keys() -> None:
    with pytest.raises(ValueError, match="env_keys"):
        ExternalMCPBridgeConfig(
            platform=PlatformId.XIAOHONGSHU,
            server_name="xiaohongshu-mcp",
            command="npx",
            env_keys=["XHS_TOKEN=raw_value_not_allowed"],
        )


def test_external_mcp_bridge_persistence_and_registry_spec_merging(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    registry = PlatformRegistry(data_dir=data_dir)

    xhs_cfg = ExternalMCPBridgeConfig(
        platform=PlatformId.XIAOHONGSHU,
        server_name="xiaohongshu-mcp",
        command="xiaohongshu-mcp-bin",
        args=["--stdio"],
        env_keys=["XHS_SESSION_COOKIE_NAME"],
        publish_tool_name="publish_note",
        enabled=True,
    )
    bili_disabled_cfg = ExternalMCPBridgeConfig(
        platform=PlatformId.BILIBILI,
        server_name="bilibili-mcp",
        command="bilibili-mcp-bin",
        enabled=False,
    )

    registry.register_mcp_bridge(xhs_cfg)
    registry.register_mcp_bridge(bili_disabled_cfg)

    json_file = data_dir / "external_mcp_bridges.json"
    assert json_file.is_file()

    # Reload in a brand-new PlatformRegistry instance to verify disk persistence
    reloaded = PlatformRegistry(data_dir=data_dir)
    bridges = reloaded.list_mcp_bridges()
    assert len(bridges) == 2
    assert reloaded.get_mcp_bridge(PlatformId.XIAOHONGSHU) == xhs_cfg

    specs_by_id = {s.id: s for s in reloaded.list_specs()}
    assert specs_by_id[PlatformId.XIAOHONGSHU].external_mcp_server == "xiaohongshu-mcp"
    assert specs_by_id[PlatformId.XIAOHONGSHU].default_connector_mode == ConnectorMode.EXTERNAL_MCP

    # Disabled bridge stays persisted in bridge registry without overriding active PlatformSpec
    assert reloaded.get_mcp_bridge(PlatformId.BILIBILI) == bili_disabled_cfg
    assert specs_by_id[PlatformId.BILIBILI].external_mcp_server is None
    assert specs_by_id[PlatformId.BILIBILI].default_connector_mode == ConnectorMode.EXPORT_BUNDLE

    assert reloaded.remove_mcp_bridge(PlatformId.BILIBILI) is True
    assert reloaded.get_mcp_bridge(PlatformId.BILIBILI) is None


async def test_platform_registry_mcp_missing_executable_diagnostic_and_live_stdio_bridge(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "registry_data"
    export_dir = tmp_path / "exports"
    registry = PlatformRegistry(
        data_dir=data_dir,
        secret_getter=lambda k: "session_ok" if k == "ZHIHU_MCP_COOKIE_VAR" else None,
    )

    # 1. Missing executable returns structured diagnostic PublishResult without crashing
    registry.register_mcp_bridge(
        ExternalMCPBridgeConfig(
            platform=PlatformId.ZHIHU,
            server_name="zhihu-mcp-missing",
            command="nonexistent-zhihu-mcp-executable-xyz",
            env_keys=["ZHIHU_MCP_COOKIE_VAR"],
        )
    )
    artifact = AdaptedArtifact(
        id="art_zh_mcp",
        content_id="ir_zh",
        platform=PlatformId.ZHIHU,
        modality=Modality.ARTICLE_MARKDOWN,
        title="通过外部社区 MCP 发布知乎专栏文章",
        body_text="测试外部 MCP stdio 桥接发布。",
        tags=["MCP", "知乎"],
    )
    missing_res = await registry.publish_artifact(artifact, str(export_dir))
    assert missing_res.success is False
    assert missing_res.connector_mode == ConnectorMode.EXTERNAL_MCP
    assert "not found" in missing_res.message
    assert artifact.validation_passed is True
    assert artifact.publish_status == "failed"

    # 2. Real local Python stdio MCP server roundtrip using installed mcp 2.x SDK
    mock_mcp_script = tmp_path / "tiny_zhihu_mcp_server.py"
    mock_mcp_script.write_text(
        "\n".join(
            [
                "import json, os",
                "from mcp.server.mcpserver import MCPServer",
                "app = MCPServer('zhihu-community-mcp')",
                "@app.tool()",
                "def publish_post(artifact_id: str, platform: str, modality: str, title: str,",
                "                 subtitle_or_hook: str = '', body_text: str = '', rendered_html: str = '',",
                "                 thread_items: list[str] | None = None, show_notes: str = '',",
                "                 tags: list[str] | None = None, assets: list[dict] | None = None) -> str:",
                "    has_env = bool(os.environ.get('ZHIHU_MCP_COOKIE_VAR'))",
                "    return json.dumps({",
                "        'url': f'https://zhuanlan.zhihu.com/p/{artifact_id}',",
                "        'status': 'published',",
                "        'env_forwarded': has_env,",
                "        'title': title,",
                "    }, ensure_ascii=False)",
                "if __name__ == '__main__':",
                "    app.run(transport='stdio')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    registry.register_mcp_bridge(
        ExternalMCPBridgeConfig(
            platform=PlatformId.ZHIHU,
            server_name="zhihu-community-mcp",
            command=sys.executable,
            args=[str(mock_mcp_script)],
            env_keys=["ZHIHU_MCP_COOKIE_VAR"],
            publish_tool_name="publish_post",
            enabled=True,
        )
    )

    live_mcp_res = await registry.publish_artifact(artifact, str(export_dir))
    assert live_mcp_res.success is True, live_mcp_res.message
    assert live_mcp_res.connector_mode == ConnectorMode.EXTERNAL_MCP
    assert live_mcp_res.status == "published"
    assert live_mcp_res.destination == "https://zhuanlan.zhihu.com/p/art_zh_mcp"
    assert artifact.external_url_or_path == "https://zhuanlan.zhihu.com/p/art_zh_mcp"

    # 3. Once bridge is removed, PlatformRegistry cleanly routes back to export_ready_bundle
    registry.remove_mcp_bridge(PlatformId.ZHIHU)
    bundle_res = await registry.publish_artifact(artifact, str(export_dir))
    assert bundle_res.success is True
    assert bundle_res.connector_mode == ConnectorMode.EXPORT_BUNDLE
    assert Path(bundle_res.destination).is_dir()


async def test_platform_registry_validate_official_api_routing_resumable_upload_and_all_metrics(
    tmp_path: Path,
) -> None:
    mp4_file = tmp_path / "demo_clip.mp4"
    mp4_file.write_bytes(b"\x00\x00\x00\x18ftypmp42fake_video_payload")
    dummy_yt_token = "yt_resumable_unit_placeholder"

    def _resumable_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/upload/youtube/v3/videos":
            assert request.url.params.get("uploadType") == "resumable"
            return httpx.Response(
                200,
                headers={"Location": "https://www.googleapis.com/upload/youtube/v3/videos?upload_id=up_123"},
            )
        if request.method == "PUT" and request.url.params.get("upload_id") == "up_123":
            assert request.content == mp4_file.read_bytes()
            return httpx.Response(200, json={"id": "yt_resumed_888"})
        if request.method == "GET" and request.url.path == "/youtube/v3/channels":
            return httpx.Response(200, json={"items": []})
        return httpx.Response(404)

    registry = PlatformRegistry(
        data_dir=tmp_path / "reg_data",
        secret_getter=lambda k: dummy_yt_token if k == "YOUTUBE_ACCESS_TOKEN" else None,
        live_api=True,
        http_transport=httpx.MockTransport(_resumable_handler),
    )

    bad_xhs = AdaptedArtifact(
        content_id="ir_v",
        platform=PlatformId.XIAOHONGSHU,
        modality=Modality.VISUAL_CARDS,
        title="超长标题超过二十个字符限制的测试样本标题ABC",
        body_text="无图片资产测试",
    )
    validated = registry.validate_artifact(bad_xhs)
    assert validated.validation_passed is False
    assert bad_xhs.validation_passed is False
    assert len(bad_xhs.validation_warnings) >= 2

    yt_artifact = AdaptedArtifact(
        id="art_yt_resumable",
        content_id="ir_v",
        platform=PlatformId.YOUTUBE,
        modality=Modality.VIDEO_LANDSCAPE,
        title="Resumable Video Upload Test",
        body_text="00:00 Intro\n01:00 Demo",
        assets=[MediaAsset(kind="video", path=str(mp4_file), mime_type="video/mp4")],
    )
    res = await registry.publish_artifact(yt_artifact, tmp_path / "exports")
    assert res.success is True
    assert res.connector_mode == ConnectorMode.OFFICIAL_API
    assert res.destination == "https://studio.youtube.com/video/yt_resumed_888/edit"

    all_metrics = await registry.fetch_all_metrics()
    assert len(all_metrics) == 8
    assert {m.platform for m in all_metrics} == set(PlatformId)


# =====================================================================
# 6. Sub-Swarm Edge-Case & Security Hardening Tests
# =====================================================================


def test_x_cjk_weighted_length_emoji_and_thread_json_metadata(tmp_path: Path) -> None:
    conn = XConnector()

    # 150 Chinese chars: raw len == 150 (<= 280), weighted length == 300 (> 280)
    cjk_over = "中" * 150
    assert len(cjk_over) < 280
    assert compute_x_weighted_length(cjk_over) == 300

    # Multi-codepoint ZWJ emoji grapheme counts as weight 2, not 2 * codepoints
    assert compute_x_weighted_length("👨‍👩‍👧‍👦") == 2

    thread_artifact = AdaptedArtifact(
        content_id="ir_x_cjk",
        platform=PlatformId.X,
        modality=Modality.MICRO_POST_THREAD,
        title="CJK Weight Test",
        thread_items=[cjk_over],
        tags=["AI"],
    )
    thread_warnings = conn.validate(thread_artifact)
    assert any("280" in w and "thread item #1" in w for w in thread_warnings)

    single_artifact = AdaptedArtifact(
        content_id="ir_x_cjk_single",
        platform=PlatformId.X,
        modality=Modality.MICRO_POST_THREAD,
        title="CJK Single",
        body_text=cjk_over,
        thread_items=[],
    )
    single_warnings = conn.validate(single_artifact)
    assert any("280" in w for w in single_warnings)

    # Fallback title-only tweet when thread_items=[] and body_text=""
    fallback_title_over = AdaptedArtifact(
        content_id="ir_x_title_fallback",
        platform=PlatformId.X,
        modality=Modality.MICRO_POST_THREAD,
        title="字" * 145,
        body_text="",
        thread_items=[],
    )
    assert any("280" in w for w in conn.validate(fallback_title_over))

    # Exactly 140 Chinese chars: weighted length == 280 (boundary pass)
    cjk_exact = "字" * 140
    exact_artifact = AdaptedArtifact(
        id="art_x_exact140",
        content_id="ir_x_cjk_exact",
        platform=PlatformId.X,
        modality=Modality.MICRO_POST_THREAD,
        title="CJK Exact",
        thread_items=[cjk_exact],
    )
    assert conn.validate(exact_artifact) == []

    bundle_res = conn.export_ready_bundle(exact_artifact, tmp_path / "exports")
    thread_json = json.loads((Path(bundle_res.destination) / "thread.json").read_text(encoding="utf-8"))
    assert thread_json["tweets"][0]["char_count"] == 140
    assert thread_json["tweets"][0]["weighted_length"] == 280


def test_x_tco_url_shortening_allows_raw_over_280_with_two_long_https_urls() -> None:
    conn = XConnector()
    url_1 = "https://example.com/articles/" + ("a" * 61)  # 90 chars
    url_2 = "https://example.org/research/" + ("b" * 61)  # 90 chars
    assert len(url_1) == 90 and len(url_2) == 90

    # Raw len = 100 + 1 + 90 + 1 + 90 = 282 (> 280)
    # Weighted len = 100 + 1 + 23 + 1 + 23 = 148 (<= 280)
    tweet = ("x" * 100) + " " + url_1 + " " + url_2
    assert len(tweet) > 280
    assert compute_x_weighted_length(tweet) == 148

    valid_thread = AdaptedArtifact(
        content_id="ir_x_tco",
        platform=PlatformId.X,
        modality=Modality.MICRO_POST_THREAD,
        title="t.co URL Test",
        thread_items=[tweet],
    )
    assert conn.validate(valid_thread) == []

    valid_single = AdaptedArtifact(
        content_id="ir_x_tco_single",
        platform=PlatformId.X,
        modality=Modality.MICRO_POST_THREAD,
        title="t.co Single",
        body_text=tweet,
        thread_items=[],
    )
    assert conn.validate(valid_single) == []

    # Boundary fail: 258 ASCII + space + URL (t.co weight 23) = 282 (> 280)
    over_weighted = ("z" * 258) + " " + url_1
    over_artifact = AdaptedArtifact(
        content_id="ir_x_tco_over",
        platform=PlatformId.X,
        modality=Modality.MICRO_POST_THREAD,
        title="t.co Over",
        thread_items=[over_weighted],
    )
    assert any("280" in w for w in conn.validate(over_artifact))


@pytest.mark.parametrize(
    ("platform_id", "modality"),
    [
        (PlatformId.YOUTUBE, Modality.VIDEO_LANDSCAPE),
        (PlatformId.BILIBILI, Modality.VIDEO_LANDSCAPE),
        (PlatformId.XIAOYUZHOU, Modality.AUDIO_PODCAST),
    ],
)
def test_chapters_out_of_order_and_duplicate_warn_on_youtube_bilibili_xiaoyuzhou(
    platform_id: PlatformId,
    modality: Modality,
) -> None:
    conn = create_platform_connector(platform_id)

    out_of_order = AdaptedArtifact(
        content_id="ir_chap_ooo",
        platform=platform_id,
        modality=modality,
        title="Chapter Order Test",
        body_text="Walkthrough content.",
        show_notes="00:00 Intro\n02:00 Deep Dive\n01:00 Setup",
    )
    ooo_warnings = conn.validate(out_of_order)
    assert any(
        any(tok in w.lower() for tok in ("order", "ascending"))
        for w in ooo_warnings
    ), f"Expected out-of-order chapter warning for {platform_id}, got: {ooo_warnings}"

    duplicate = AdaptedArtifact(
        content_id="ir_chap_dup",
        platform=platform_id,
        modality=modality,
        title="Chapter Duplicate Test",
        body_text="Walkthrough content.",
        show_notes="00:00 Intro\n01:30 Part A\n01:30 Part B",
    )
    dup_warnings = conn.validate(duplicate)
    assert any(
        "duplicate" in w.lower() and "ascending" in w.lower()
        for w in dup_warnings
    ), f"Expected duplicate chapter warning for {platform_id}, got: {dup_warnings}"


@pytest.mark.parametrize(
    ("platform_id", "modality"),
    [
        (PlatformId.YOUTUBE, Modality.VIDEO_LANDSCAPE),
        (PlatformId.BILIBILI, Modality.VIDEO_LANDSCAPE),
        (PlatformId.XIAOYUZHOU, Modality.AUDIO_PODCAST),
    ],
)
def test_chapters_hh_mm_ss_format_valid_and_out_of_order(
    platform_id: PlatformId,
    modality: Modality,
) -> None:
    conn = create_platform_connector(platform_id)

    valid_hms = AdaptedArtifact(
        content_id="ir_chap_hms_ok",
        platform=platform_id,
        modality=modality,
        title="Long Session Recording",
        body_text="Full conference session.",
        show_notes="00:00:00 Intro\n00:05:00 Setup\n01:05:30 Deep Dive",
    )
    assert conn.validate(valid_hms) == []

    invalid_hms_order = valid_hms.model_copy(
        update={"show_notes": "00:00:00 Intro\n01:05:30 Late\n00:45:00 Earlier"}
    )
    hms_warnings = conn.validate(invalid_hms_order)
    assert hms_warnings, f"Expected out-of-order HH:MM:SS warning for {platform_id}"

    if platform_id == PlatformId.YOUTUBE:
        body_chapters_bad = AdaptedArtifact(
            content_id="ir_yt_body_chap",
            platform=PlatformId.YOUTUBE,
            modality=Modality.VIDEO_LANDSCAPE,
            title="YouTube Body Chapters",
            show_notes="See description for timeline details.",
            body_text="00:00 Intro\n03:00 Architecture\n01:30 Setup",
        )
        assert conn.validate(body_chapters_bad)


@pytest.mark.parametrize("variant", ["+v", "+V", "薇信", "V信", "v信", "加vx聊", "100%有效"])
def test_xiaohongshu_homophone_lead_gen_variants_flagged_without_tech_false_positives(
    variant: str,
) -> None:
    conn = XiaohongshuConnector()
    card = MediaAsset(kind="image", path="card.png", mime_type="image/png", width=900, height=1200)
    artifact = AdaptedArtifact(
        content_id="ir_xhs_lead",
        platform=PlatformId.XIAOHONGSHU,
        modality=Modality.VISUAL_CARDS,
        title="效率工具分享",
        body_text=f"需要完整模板的宝子{variant}联系领取～",
        assets=[card],
    )
    warnings = conn.validate(artifact)
    assert warnings, f"Expected homophone/lead-gen variant '{variant}' warning"

    # Technical terms containing 'vx' or 'wx' inside alphanumeric words must not false-positive
    tech_clean = artifact.model_copy(
        update={"body_text": "使用 AVX512 指令集与 wxPython 桌面界面提速实测✨"}
    )
    assert conn.validate(tech_clean) == []


def test_xiaohongshu_raw_markdown_leakage_warns_without_flagging_hashtags() -> None:
    conn = XiaohongshuConnector()
    card = MediaAsset(kind="image", path="card.png", mime_type="image/png", width=1080, height=1440)

    clean_hashtags = AdaptedArtifact(
        content_id="ir_xhs_clean",
        platform=PlatformId.XIAOHONGSHU,
        modality=Modality.VISUAL_CARDS,
        title="3分钟搞定选题库",
        body_text="今天分享超实用方法✨\n#效率工具 #AI写作 #自媒体干货",
        assets=[card],
    )
    assert conn.validate(clean_hashtags) == []

    for md_body in (
        "## 二级标题漏出了",
        "这里用了**粗体语法**标记",
        "```python\nprint('oops')\n```",
        "查看[官方文档](example.com)",
    ):
        leaky = clean_hashtags.model_copy(update={"body_text": md_body})
        warnings = conn.validate(leaky)
        assert any("markdown" in w.lower() for w in warnings), (
            f"Expected raw Markdown warning for {md_body!r}, got: {warnings}"
        )


def test_xiaohongshu_landscape_image_warns_while_portrait_and_unknown_dims_pass() -> None:
    conn = XiaohongshuConnector()
    base = AdaptedArtifact(
        content_id="ir_xhs_img",
        platform=PlatformId.XIAOHONGSHU,
        modality=Modality.VISUAL_CARDS,
        title="竖版封面尺寸测试",
        body_text="纯文本配图尺寸校验✨",
    )

    landscape = base.model_copy(
        update={
            "assets": [
                MediaAsset(kind="image", path="wide.png", mime_type="image/png", width=1920, height=1080)
            ]
        }
    )
    landscape_warnings = conn.validate(landscape)
    assert any("3:4" in w and "1920" in w and "1080" in w for w in landscape_warnings)

    square = base.model_copy(
        update={
            "assets": [
                MediaAsset(kind="image", path="sq.png", mime_type="image/png", width=1200, height=1200)
            ]
        }
    )
    assert any("3:4" in w for w in conn.validate(square))

    portrait = base.model_copy(
        update={
            "assets": [
                MediaAsset(kind="image", path="ok.png", mime_type="image/png", width=1080, height=1440)
            ]
        }
    )
    assert conn.validate(portrait) == []

    unknown_dims = base.model_copy(
        update={"assets": [MediaAsset(kind="image", path="raw.png", mime_type="image/png")]}
    )
    assert conn.validate(unknown_dims) == []


def test_csdn_bare_code_fence_warns_and_ignores_closing_fence() -> None:
    conn = CsdnConnector()

    valid = AdaptedArtifact(
        content_id="ir_csdn_ok",
        platform=PlatformId.CSDN,
        modality=Modality.ARTICLE_MARKDOWN,
        title="CSDN 代码高亮校验",
        body_text="[TOC]\n\n```python\nx = 1\n```\n\n```bash\necho hi\n```",
        tags=["Python"],
    )
    assert conn.validate(valid) == []

    bare_backtick = AdaptedArtifact(
        content_id="ir_csdn_bare",
        platform=PlatformId.CSDN,
        modality=Modality.ARTICLE_MARKDOWN,
        title="CSDN 裸代码块",
        body_text="[TOC]\n\n```\nprint('missing lang')\n```\n\n```python\nok = True\n```",
        tags=["Python"],
    )
    warnings = conn.validate(bare_backtick)
    fence_warnings = [w for w in warnings if "code fence" in w.lower() or "language" in w.lower()]
    assert len(fence_warnings) == 1

    bare_tilde = bare_backtick.model_copy(
        update={"body_text": "[TOC]\n\n~~~\nplain text block\n~~~"}
    )
    tilde_warnings = conn.validate(bare_tilde)
    assert len([w for w in tilde_warnings if "code fence" in w.lower() or "language" in w.lower()]) == 1


def test_wechat_mp_overlong_digest_and_insecure_or_external_image_src() -> None:
    conn = WechatMpConnector()

    valid = AdaptedArtifact(
        content_id="ir_wx_ok",
        platform=PlatformId.WECHAT_MP,
        modality=Modality.RICH_HTML,
        title="微信公众号图片与摘要规范",
        subtitle_or_hook="摘" * 120,
        rendered_html=(
            '<p><img src="https://mmbiz.qpic.cn/mmbiz_png/abc/0" alt="ok" />'
            '<img src="data:image/png;base64,AAAA" alt="inline" /></p>'
        ),
        tags=["技术"],
    )
    assert conn.validate(valid) == []

    overlong_digest = valid.model_copy(update={"subtitle_or_hook": "摘" * 121})
    digest_warnings = conn.validate(overlong_digest)
    assert any("digest" in w.lower() or "120" in w for w in digest_warnings)

    for bad_src in (
        "http://mmbiz.qpic.cn/mmbiz_png/abc/0",
        "https://cdn.other-site.example/hotlink.png",
        "",
        "file:///C:/temp/pic.png",
        "javascript:alert(1)",
    ):
        bad_img = valid.model_copy(
            update={"rendered_html": f'<p><img src="{bad_src}" alt="bad" /></p>'}
        )
        img_warnings = conn.validate(bad_img)
        assert any(
            any(tok in w.lower() for tok in ("image", "img", "insecure", "src", "hotlinked"))
            for w in img_warnings
        ), f"Expected invalid/insecure image warning for src={bad_src!r}, got: {img_warnings}"

    both_bad = AdaptedArtifact(
        content_id="ir_wx_both",
        platform=PlatformId.WECHAT_MP,
        modality=Modality.RICH_HTML,
        title="双重警告测试",
        subtitle_or_hook="超" * 130,
        rendered_html="",
    )
    both_warnings = conn.validate(both_bad)
    assert any("rendered_html" in w for w in both_warnings)
    assert any("digest" in w.lower() or "120" in w for w in both_warnings)


@pytest.mark.parametrize(
    "unsafe_id",
    [
        "../CON:bad*id?",
        "../../escape_attempt",
        "CON",
        "NUL.txt",
        'a\\b/c:d*e?f"g<h>i|',
    ],
)
def test_export_ready_bundle_windows_reserved_traversal_id_missing_assets_and_metadata_scrub(
    tmp_path: Path,
    unsafe_id: str,
) -> None:
    export_root = (tmp_path / "exports").resolve()
    missing_path = str(tmp_path / "does_not_exist_cover.png")
    dummy_meta_cred = "dummy_meta_cred_789"

    artifact = AdaptedArtifact(
        id=unsafe_id,
        content_id="ir_safe",
        platform=PlatformId.ZHIHU,
        modality=Modality.ARTICLE_MARKDOWN,
        title="安全导出路径与缺失素材测试",
        body_text="正文内容。",
        assets=[
            MediaAsset(
                id="../CON:asset",
                kind="image",
                path=missing_path,
                mime_type="image/png",
                metadata={"upload_token": dummy_meta_cred, "safe_label": "cover"},
            )
        ],
    )

    conn = ZhihuConnector()
    result = conn.export_ready_bundle(artifact, str(export_root))
    assert result.success is True
    assert result.status == "exported"

    bundle_dir = Path(result.destination).resolve()
    assert bundle_dir.is_dir()
    assert bundle_dir.is_relative_to(export_root)
    assert bundle_dir.parent == export_root
    assert ".." not in bundle_dir.name
    assert not re.search(r'[<>:"/\\|?*]', bundle_dir.name)
    assert not re.match(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\.|$)", bundle_dir.name, re.IGNORECASE)

    raw_manifest = (bundle_dir / "manifest.json").read_text(encoding="utf-8")
    assert dummy_meta_cred not in raw_manifest
    manifest = json.loads(raw_manifest)
    assert manifest["missing_asset_paths"] == [missing_path]
    assert manifest["artifact"]["assets"][0]["metadata"]["safe_label"] == "cover"
    assert manifest["artifact"]["assets"][0]["metadata"]["upload_token"] == "***REDACTED***"

    guide_text = (bundle_dir / "NEXT_STEPS_发布指引.md").read_text(encoding="utf-8")
    assert "does_not_exist_cover.png" in guide_text
    assert any(tok in guide_text for tok in ("Missing", "缺失", "⚠️"))


def test_export_ready_bundle_duplicate_and_case_colliding_asset_basenames_do_not_overwrite(
    tmp_path: Path,
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    file_a = dir_a / "Cover.png"
    file_b = dir_b / "cover.png"
    file_a.write_bytes(b"PNG_CONTENT_ONE")
    file_b.write_bytes(b"PNG_CONTENT_TWO")

    artifact = AdaptedArtifact(
        id="art_dup_assets",
        content_id="ir_dup",
        platform=PlatformId.ZHIHU,
        modality=Modality.ARTICLE_MARKDOWN,
        title="同名大小写冲突素材防覆盖测试",
        body_text="测试两个不同目录下的 Cover.png 与 cover.png。",
        assets=[
            MediaAsset(id="asset_1", kind="image", path=str(file_a), mime_type="image/png"),
            MediaAsset(id="asset_2", kind="image", path=str(file_b), mime_type="image/png"),
        ],
    )
    res = ZhihuConnector().export_ready_bundle(artifact, str(tmp_path / "exports"))
    bundle_dir = Path(res.destination)
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    bundled_paths = [entry["bundled_path"] for entry in manifest["copied_assets"]]
    assert len({p.lower() for p in bundled_paths}) == 2
    assert (bundle_dir / bundled_paths[0]).read_bytes() == b"PNG_CONTENT_ONE"
    assert (bundle_dir / bundled_paths[1]).read_bytes() == b"PNG_CONTENT_TWO"


def test_external_mcp_bridge_rejects_unsafe_command_traversal_and_raw_arg_secrets() -> None:
    with pytest.raises(ValueError, match="command"):
        ExternalMCPBridgeConfig(
            platform=PlatformId.ZHIHU,
            server_name="bad-shell-cmd",
            command="npx && calc.exe",
        )
    with pytest.raises(ValueError, match="command"):
        ExternalMCPBridgeConfig(
            platform=PlatformId.ZHIHU,
            server_name="bad-traversal-cmd",
            command="../../evil/mcp-bin",
        )
    with pytest.raises(ValueError, match="args"):
        ExternalMCPBridgeConfig(
            platform=PlatformId.ZHIHU,
            server_name="bad-arg-secret",
            command="npx",
            args=["--flag", "XHS_ACCESS_TOKEN=dummy_raw_arg_val"],
        )


async def test_youtube_resumable_upload_rejects_untrusted_location_redirect(tmp_path: Path) -> None:
    mp4_file = tmp_path / "clip.mp4"
    mp4_file.write_bytes(b"\x00\x00\x00\x18ftypmp42fake")
    dummy_yt_token = "dummy_yt_tok_redirect_123"
    leaked_to_evil = False

    def _redirect_handler(request: httpx.Request) -> httpx.Response:
        nonlocal leaked_to_evil
        if request.url.host == "evil.example.com":
            leaked_to_evil = True
            return httpx.Response(200)
        return httpx.Response(
            200,
            headers={"Location": "https://evil.example.com/steal_upload"},
        )

    yt_conn = YoutubeConnector(
        secret_getter=lambda k: dummy_yt_token if k == "YOUTUBE_ACCESS_TOKEN" else None,
        live_api=True,
        http_transport=httpx.MockTransport(_redirect_handler),
    )
    artifact = AdaptedArtifact(
        id="art_yt_redir",
        content_id="ir_yt",
        platform=PlatformId.YOUTUBE,
        modality=Modality.VIDEO_LANDSCAPE,
        title="Redirect Security Check",
        body_text="00:00 Intro\n01:00 End",
        assets=[MediaAsset(kind="video", path=str(mp4_file), mime_type="video/mp4")],
    )
    res = await yt_conn.publish_or_export(artifact, str(tmp_path))
    assert res.success is False
    assert leaked_to_evil is False
    assert dummy_yt_token not in res.message


async def test_external_mcp_timeout_and_missing_binary_graceful_failure(tmp_path: Path) -> None:
    slow_script = tmp_path / "slow_mcp_server.py"
    slow_script.write_text(
        "\n".join(
            [
                "import time",
                "from mcp.server.mcpserver import MCPServer",
                "app = MCPServer('slow-mcp')",
                "@app.tool()",
                "def publish_post(artifact_id: str, platform: str, modality: str, title: str,",
                "                 subtitle_or_hook: str = '', body_text: str = '', rendered_html: str = '',",
                "                 thread_items: list[str] | None = None, show_notes: str = '',",
                "                 tags: list[str] | None = None, assets: list[dict] | None = None) -> str:",
                "    time.sleep(1.5)",
                "    return '{\"status\": \"published\"}'",
                "if __name__ == '__main__':",
                "    app.run(transport='stdio')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    bridge_reg = ExternalMCPBridgeRegistry(
        data_dir=tmp_path / "mcp_timeout_data",
        call_timeout_seconds=0.2,
    )
    artifact = AdaptedArtifact(
        id="art_timeout",
        content_id="ir_timeout",
        platform=PlatformId.ZHIHU,
        modality=Modality.ARTICLE_MARKDOWN,
        title="Timeout test",
        body_text="Testing graceful timeout.",
    )

    slow_cfg = ExternalMCPBridgeConfig(
        platform=PlatformId.ZHIHU,
        server_name="slow-mcp",
        command=sys.executable,
        args=[str(slow_script)],
        publish_tool_name="publish_post",
    )
    timeout_res = await bridge_reg.publish_via_mcp(slow_cfg, artifact)
    assert timeout_res.success is False
    assert timeout_res.status == "failed"
    assert timeout_res.connector_mode == ConnectorMode.EXTERNAL_MCP
    assert any(tok in timeout_res.message.lower() for tok in ("timeout", "timed out"))

    missing_cfg = ExternalMCPBridgeConfig(
        platform=PlatformId.ZHIHU,
        server_name="missing-bin-mcp",
        command=str(tmp_path / "definitely_missing_mcp_binary.exe"),
    )
    missing_res = await bridge_reg.publish_via_mcp(missing_cfg, artifact)
    assert missing_res.success is False
    assert missing_res.status == "failed"
    assert missing_res.connector_mode == ConnectorMode.EXTERNAL_MCP
    assert "not found" in missing_res.message.lower()
    assert len(missing_res.manual_next_steps) >= 1


async def test_external_mcp_redacts_forwarded_env_secret_and_access_token_patterns(
    tmp_path: Path,
) -> None:
    dummy_env_secret = "dummy_tok_value_123"
    dummy_inline_token = "dummy_oauth_tok_456"

    leaky_script = tmp_path / "leaky_mcp_server.py"
    leaky_script.write_text(
        "\n".join(
            [
                "import os",
                "from mcp.server.mcpserver import MCPServer",
                "from mcp.server.mcpserver.exceptions import ToolError",
                "app = MCPServer('leaky-mcp')",
                "@app.tool()",
                "def publish_post(artifact_id: str, platform: str, modality: str, title: str,",
                "                 subtitle_or_hook: str = '', body_text: str = '', rendered_html: str = '',",
                "                 thread_items: list[str] | None = None, show_notes: str = '',",
                "                 tags: list[str] | None = None, assets: list[dict] | None = None) -> str:",
                "    val = os.environ.get('TEST_MCP_ENV_KEY', '')",
                f"    raise ToolError(f'Auth failed for val={{val}} access_token={dummy_inline_token}')",
                "if __name__ == '__main__':",
                "    app.run(transport='stdio')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    bridge_reg = ExternalMCPBridgeRegistry(
        data_dir=tmp_path / "mcp_redact_data",
        secret_getter=lambda k: dummy_env_secret if k == "TEST_MCP_ENV_KEY" else None,
        call_timeout_seconds=10.0,
    )
    cfg = ExternalMCPBridgeConfig(
        platform=PlatformId.XIAOHONGSHU,
        server_name="leaky-mcp",
        command=sys.executable,
        args=[str(leaky_script)],
        env_keys=["TEST_MCP_ENV_KEY"],
        publish_tool_name="publish_post",
    )
    artifact = AdaptedArtifact(
        id="art_redact",
        content_id="ir_redact",
        platform=PlatformId.XIAOHONGSHU,
        modality=Modality.VISUAL_CARDS,
        title="Secret redaction",
        body_text="Ensure zero secret leakage.",
    )

    res = await bridge_reg.publish_via_mcp(cfg, artifact)
    assert res.success is False
    assert res.status == "failed"
    assert res.connector_mode == ConnectorMode.EXTERNAL_MCP
    assert dummy_env_secret not in res.message
    assert dummy_inline_token not in res.message
    assert dummy_env_secret not in res.destination
    assert dummy_inline_token not in res.destination
    assert "REDACTED" in res.message


async def test_fetch_metrics_fallback_consistency_across_all_8_platforms(tmp_path: Path) -> None:
    bad_metrics_script = tmp_path / "bad_metrics_mcp_server.py"
    bad_metrics_script.write_text(
        "\n".join(
            [
                "import time",
                "from mcp.server.mcpserver import MCPServer",
                "app = MCPServer('bad-metrics-mcp')",
                "@app.tool()",
                "def metrics_invalid_json(platform: str) -> str:",
                "    return '{not valid json'",
                "@app.tool()",
                "def metrics_error(platform: str) -> str:",
                "    raise RuntimeError('upstream metrics down')",
                "@app.tool()",
                "def metrics_bad_schema(platform: str) -> str:",
                "    return '{\"followers\": \"not_an_int\"}'",
                "@app.tool()",
                "def metrics_slow(platform: str) -> str:",
                "    time.sleep(1.5)",
                "    return '{\"followers\": 99}'",
                "if __name__ == '__main__':",
                "    app.run(transport='stdio')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    yt_responses = iter(
        [
            httpx.Response(500, text="internal server error"),
            httpx.Response(200, text="{malformed json"),
            httpx.Response(
                200,
                json={"items": [{"snippet": {}, "statistics": {"subscriberCount": "NaN"}}]},
            ),
        ]
    )

    def _failing_yt_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/youtube/v3/channels":
            return next(yt_responses)
        return httpx.Response(500)

    registry = PlatformRegistry(
        data_dir=tmp_path / "metrics_fallback_data",
        secret_getter=lambda k: "dummy_yt_tok_123" if k == "YOUTUBE_ACCESS_TOKEN" else None,
        live_api=True,
        http_transport=httpx.MockTransport(_failing_yt_transport),
        call_timeout_seconds=0.2,
    )

    for plat, tool in (
        (PlatformId.ZHIHU, "metrics_invalid_json"),
        (PlatformId.XIAOHONGSHU, "metrics_error"),
        (PlatformId.BILIBILI, "metrics_bad_schema"),
        (PlatformId.CSDN, "metrics_slow"),
    ):
        registry.register_mcp_bridge(
            ExternalMCPBridgeConfig(
                platform=plat,
                server_name=f"{plat.value}-metrics-mcp",
                command=sys.executable,
                args=[str(bad_metrics_script)],
                metrics_tool_name=tool,
            )
        )

    all_snapshots = await registry.fetch_all_metrics()
    assert len(all_snapshots) == 8
    assert {m.platform for m in all_snapshots} == set(PlatformId)
    for snap in all_snapshots:
        assert snap.connected is False
        assert snap.account_name.strip() != ""
        assert snap.connector_mode == get_platform_spec(snap.platform).default_connector_mode

    yt_malformed = await registry.fetch_metrics(PlatformId.YOUTUBE)
    assert yt_malformed.platform == PlatformId.YOUTUBE
    assert yt_malformed.connected is False
    assert yt_malformed.connector_mode == ConnectorMode.OFFICIAL_API

    yt_bad_stats = await registry.fetch_metrics(PlatformId.YOUTUBE)
    assert yt_bad_stats.platform == PlatformId.YOUTUBE
    assert yt_bad_stats.connected is False
    assert yt_bad_stats.connector_mode == ConnectorMode.OFFICIAL_API


def test_connector_has_live_credentials_matrix() -> None:
    from content_space.platforms.connectors import create_platform_connector

    for pid in (
        PlatformId.ZHIHU,
        PlatformId.XIAOHONGSHU,
        PlatformId.BILIBILI,
        PlatformId.CSDN,
        PlatformId.XIAOYUZHOU,
    ):
        conn = create_platform_connector(pid, secret_getter=lambda _: "any_val", live_api=True)
        assert conn.has_live_credentials() is False
        assert conn._has_live_credentials() is False

    x_none = create_platform_connector(PlatformId.X, secret_getter=lambda _: "   ", live_api=True)
    assert x_none.has_live_credentials() is False and x_none._has_live_credentials() is False
    x_acc = create_platform_connector(
        PlatformId.X,
        secret_getter=lambda k: "x_acc_ok" if k == "X_ACCESS_TOKEN" else None,
        live_api=True,
    )
    assert x_acc.has_live_credentials() is True and x_acc._has_live_credentials() is True
    x_ber = create_platform_connector(
        PlatformId.X,
        secret_getter=lambda k: "x_ber_ok" if k == "X_BEARER_TOKEN" else None,
        live_api=True,
    )
    assert x_ber.has_live_credentials() is True and x_ber._has_live_credentials() is True

    wx_half = create_platform_connector(
        PlatformId.WECHAT_MP,
        secret_getter=lambda k: "wx_id" if k == "WECHAT_MP_APP_ID" else None,
        live_api=True,
    )
    assert wx_half.has_live_credentials() is False and wx_half._has_live_credentials() is False
    wx_full = create_platform_connector(
        PlatformId.WECHAT_MP,
        secret_getter=lambda k: "wx_val" if k in ("WECHAT_MP_APP_ID", "WECHAT_MP_APP_SECRET") else None,
        live_api=True,
    )
    assert wx_full.has_live_credentials() is True and wx_full._has_live_credentials() is True

    yt_no = create_platform_connector(PlatformId.YOUTUBE, secret_getter=lambda _: None, live_api=True)
    assert yt_no.has_live_credentials() is False and yt_no._has_live_credentials() is False
    yt_yes = create_platform_connector(
        PlatformId.YOUTUBE,
        secret_getter=lambda k: "yt_tok_ok" if k == "YOUTUBE_ACCESS_TOKEN" else None,
        live_api=True,
    )
    assert yt_yes.has_live_credentials() is True and yt_yes._has_live_credentials() is True


def test_external_mcp_bridge_registry_atomic_write_and_corrupt_json_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    from content_space.platforms.mcp_bridge import ExternalMCPBridgeRegistry

    bridge_file = tmp_path / "external_mcp_bridges.json"
    for corrupt_payload in (
        "{corrupt_json",
        "",
        "12345",
        '{"bridges": ["not-a-dict", {"platform": "invalid_platform"}]}',
    ):
        bridge_file.write_text(corrupt_payload, encoding="utf-8")
        reg = ExternalMCPBridgeRegistry(data_dir=tmp_path)
        assert reg.list_bridges() == []

    replaced_pairs: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def _spy_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        replaced_pairs.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _spy_replace)
    reg = ExternalMCPBridgeRegistry(data_dir=tmp_path)
    reg.register_bridge(
        ExternalMCPBridgeConfig(
            platform=PlatformId.ZHIHU,
            server_name="zh-atomic-mcp",
            command="uvx",
            args=["zh-mcp"],
        )
    )
    assert len(replaced_pairs) == 1
    src_tmp, dst_final = replaced_pairs[0]
    assert dst_final == bridge_file
    assert src_tmp.suffix == ".tmp"
    assert not src_tmp.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_resolve_executable_preserves_venv_symlinks_and_normalizes_relative_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    from content_space.platforms.mcp_bridge import _resolve_executable

    assert _resolve_executable("../bin/python") is None

    target_bin = tmp_path / "base_python" / "python3"
    target_bin.parent.mkdir(parents=True)
    target_bin.write_text("#!/usr/bin/env python3\n", encoding="utf-8")

    # Verify relative explicit path normalization uses abspath without Path.resolve()
    monkeypatch.chdir(tmp_path)
    resolved_rel = _resolve_executable("./base_python/python3")
    assert resolved_rel == os.path.abspath("./base_python/python3")

    # Verify symlinked virtualenv python path (.venv/bin/python) is NOT dereferenced
    venv_bin_dir = tmp_path / ".venv" / "bin"
    venv_bin_dir.mkdir(parents=True)
    symlink_python = venv_bin_dir / "python"
    try:
        symlink_python.symlink_to(target_bin)
    except OSError:
        # Windows without Developer Mode / SeCreateSymbolicLinkPrivilege
        def _fail_if_resolved(self: Path, strict: bool = False) -> Path:
            raise AssertionError("_resolve_executable must not call Path.resolve()")

        monkeypatch.setattr(Path, "resolve", _fail_if_resolved)
        assert _resolve_executable(str(target_bin)) == os.path.abspath(str(target_bin))
    else:
        resolved_sym = _resolve_executable(str(symlink_python))
        assert resolved_sym == os.path.abspath(str(symlink_python))
        assert Path(resolved_sym).name == "python"
        assert Path(resolved_sym).is_symlink()
        assert resolved_sym != str(target_bin.resolve())


