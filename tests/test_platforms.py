"""Comprehensive offline unit tests for 8-platform specs, validators, connectors, APIs, and MCP bridges."""

from __future__ import annotations

import json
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

    # Disabled bridge records server name but preserves fallback default_connector_mode
    assert specs_by_id[PlatformId.BILIBILI].external_mcp_server == "bilibili-mcp"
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

