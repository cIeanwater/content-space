"""Comprehensive offline-deterministic unit tests for the Cross-Modal Content Pipeline."""

from __future__ import annotations

import wave
from pathlib import Path

import pytest
from PIL import Image

from content_space.contracts import Modality, PlatformId, VideoTier
from content_space.pipeline import (
    ContentIRParser,
    CrossModalOrchestrator,
    PodcastAudioSynthesizer,
    TieredVideoComposer,
    VisualCardRenderer,
    resolve_cjk_font_path,
)

SAMPLE_ARTICLE_MD = """\
# 构建跨模态多智能体内容流水线

> 核心观点：真正高效的多平台内容分发不是机械搬运，而是以统一语义中间表示（Content IR）驱动跨模态资产重构。

在创作者日常工作流中，全网最常见的痛点是把同一篇长文手动改写成图文、播客与视频脚本，耗时且容易丢失关键上下文。
更多协议背景可参考 [MCP官方文档](https://modelcontextprotocol.io/introduction) 以及 <a href="https://aistudio.google.com/docs">Google AI Studio 指南</a>。

## 统一语义中间表示设计

通过语义解析器将原始 Markdown 拆解为结构化章节块：
- 自动识别各级标题、关键论点与口播台词
- 精准估算中英文混合语速时长，支撑播客与视频时间轴对齐
- 自动提炼视觉提示词，驱动封面与分镜生成

## 跨模态媒体合成核心代码

下面是一段核心调度器的精简 Python 示例：

```python
# 注意：代码块内部的井号注释绝不能被误判为 Markdown 标题
async def run_pipeline(title: str, markdown_body: str) -> dict[str, int]:
    sections = [s for s in markdown_body.splitlines() if s.strip()]
    return {"section_count": len(sections)}
```

## 成本门禁与分级视频渲染

为了兼顾日常高频更新与精品制作，我们将视频合成划分为三级策略：
1. L0 零编码分镜包：秒级生成封面、分镜表与时间轴
2. L1 动态幻灯片 MP4：本地 Pillow 字幕帧配合 FFmpeg 极速合成 H.264 视频
3. L2 生成式 AI 视频：显式预算审批通过后按需调用生成式视频模型

## 多平台合规与读者互动闭环

不同社区具有截然不同的阅读习惯与合规红线，必须在编译阶段自动完成外链转脚注、极限词净化与线程切片。
"""


def test_ir_parser_markdown_with_headings_and_code() -> None:
    parser = ContentIRParser()
    ir = parser.parse(
        title="构建跨模态多智能体内容流水线",
        raw_text=SAMPLE_ARTICLE_MD,
        source_modality=Modality.ARTICLE_MARKDOWN,
    )

    assert ir.title == "构建跨模态多智能体内容流水线"
    assert "Content IR" in ir.core_thesis or "跨模态" in ir.core_thesis
    assert 3 <= len(ir.sections) <= 8
    assert len(ir.tags) >= 3
    assert any(t.lower() == "python" for t in ir.tags)

    # Ensure `#` comment inside python fenced block did NOT split into a bogus heading
    headings = [s.heading for s in ir.sections]
    assert not any("代码块内部的井号注释" in h for h in headings)

    code_sections = [s for s in ir.sections if s.code_snippet]
    assert len(code_sections) == 1
    assert "async def run_pipeline" in (code_sections[0].code_snippet or "")

    for sec in ir.sections:
        assert sec.heading
        assert len(sec.key_points) >= 1
        assert sec.visual_prompt
        assert sec.narration_text
        assert "```" not in sec.narration_text
        assert sec.estimated_seconds >= 4.0


def test_ir_parser_normalizes_plain_text_and_many_sections() -> None:
    parser = ContentIRParser()

    # Case A: Plain text without headings -> expands to >= 3 sections
    plain_ir = parser.parse(
        title="极简笔记拆解",
        raw_text="第一段介绍为什么创作者需要结构化知识库。第二段说明如何建立每日素材收集习惯。第三段总结复盘指标与反馈闭环。",
    )
    assert 3 <= len(plain_ir.sections) <= 8

    # Case B: 12 fine-grained sections -> merges cleanly down to <= 8 sections
    many_md = "\n\n".join(
        f"## 章节 {i}\n\n这是第 {i} 节的核心内容分析与实践要点总结。" for i in range(1, 13)
    )
    merged_ir = parser.parse(title="超长多章节文档", raw_text=many_md)
    assert 3 <= len(merged_ir.sections) <= 8


def test_visual_card_renderer_cards_covers_and_wechat_html(tmp_path: Path) -> None:
    ir = ContentIRParser().parse(title="构建跨模态多智能体内容流水线", raw_text=SAMPLE_ARTICLE_MD)
    renderer = VisualCardRenderer()

    # Verify font locator resolves a real system font on Windows/supported OS
    assert resolve_cjk_font_path(bold=False) is not None

    # 1. Xiaohongshu 3:4 (1080x1440) carousel cards
    xhs_dir = tmp_path / "xhs_cards"
    cards = renderer.render_xiaohongshu_cards(ir, xhs_dir, theme="editorial_warm")
    assert 3 <= len(cards) <= 6
    for card in cards:
        p = Path(card.path)
        assert p.exists() and p.stat().st_size > 15_000
        assert card.kind == "image"
        assert card.mime_type == "image/png"
        assert (card.width, card.height) == (1080, 1440)
        with Image.open(p) as im:
            assert im.format == "PNG"
            assert im.size == (1080, 1440)

    # 2. Platform-specific aspect ratio covers
    cover_dir = tmp_path / "covers"
    bili_cover = renderer.render_platform_cover(ir, PlatformId.BILIBILI, cover_dir)
    wechat_cover = renderer.render_platform_cover(ir, PlatformId.WECHAT_MP, cover_dir)
    xyz_cover = renderer.render_platform_cover(ir, PlatformId.XIAOYUZHOU, cover_dir)

    with Image.open(bili_cover.path) as im:
        assert im.size == (1280, 720)
    with Image.open(wechat_cover.path) as im:
        assert im.size == (1175, 500)
    with Image.open(xyz_cover.path) as im:
        assert im.size == (1080, 1080)

    # 3. WeChat inline-CSS HTML with automatic external link -> footnote conversion
    html_out = renderer.compile_wechat_html(ir)
    assert "line-height: 1.8" in html_out
    assert "border-left: 4px solid" in html_out
    assert "<pre" in html_out and "<code" in html_out
    assert "#ff5f56" in html_out  # macOS header dot
    assert "<a " not in html_out.lower()
    assert "参考资料与延伸阅读" in html_out
    assert "[1]" in html_out and "[2]" in html_out
    assert "https://modelcontextprotocol.io/introduction" in html_out
    assert "https://aistudio.google.com/docs" in html_out


@pytest.mark.asyncio
async def test_podcast_audio_synthesizer_script_shownotes_and_wav(tmp_path: Path) -> None:
    ir = ContentIRParser().parse(title="构建跨模态多智能体内容流水线", raw_text=SAMPLE_ARTICLE_MD)
    synth = PodcastAudioSynthesizer()

    script, show_notes = synth.build_podcast_script_and_shownotes(ir, dialogue_mode=True)
    assert "主播林深：" in script
    assert "搭档知秋：" in script
    assert "00:00 开场与核心洞察" in show_notes

    wav_file = tmp_path / "podcast_preview.wav"
    audio_asset, engine = await synth.synthesize_audio(
        narration_text=script,
        output_path=wav_file,
        gemini_api_key=None,
        allow_live_api=False,
    )
    assert engine == "deterministic_pcm_wav"
    assert wav_file.exists() and wav_file.stat().st_size > 100_000
    assert audio_asset.kind == "audio"
    assert audio_asset.mime_type == "audio/wav"
    assert audio_asset.duration_seconds is not None and 3.0 <= audio_asset.duration_seconds <= 15.0

    with wave.open(str(wav_file), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        frames = wf.readframes(wf.getnframes())
        assert len(frames) >= 24000 * 3 * 2
        assert any(b != 0 for b in frames[:2000])


@pytest.mark.asyncio
async def test_tiered_video_composer_l0_l1_mp4_and_l2_cost_gate(tmp_path: Path) -> None:
    ir = ContentIRParser().parse(title="构建跨模态多智能体内容流水线", raw_text=SAMPLE_ARTICLE_MD)
    composer = TieredVideoComposer()

    # 1. L0 Script Bundle (no MP4 encoding)
    l0_res = await composer.compose_video(
        ir=ir,
        platform=PlatformId.BILIBILI,
        output_dir=tmp_path / "l0",
        tier=VideoTier.L0_SCRIPT_BUNDLE,
    )
    assert l0_res.video_asset is None
    assert Path(l0_res.cover_asset.path).exists()
    assert "00:00" in l0_res.chapters_text

    # 2. L1 Motion Slides -> real H.264 + AAC playable MP4 (> 5 KB, valid ISO ftyp header!)
    l1_res = await composer.compose_video(
        ir=ir,
        platform=PlatformId.BILIBILI,
        output_dir=tmp_path / "l1",
        tier=VideoTier.L1_MOTION_SLIDES,
    )
    assert l1_res.video_asset is not None
    mp4_path = Path(l1_res.video_asset.path)
    assert mp4_path.exists()
    assert mp4_path.stat().st_size > 5 * 1024
    header_bytes = mp4_path.read_bytes()[:16]
    assert header_bytes[4:8] == b"ftyp", f"Expected ISO MP4 ftyp box header, got {header_bytes!r}"
    assert (l1_res.video_asset.width, l1_res.video_asset.height) == (1280, 720)

    # 3. YouTube 9:16 vertical Shorts L1 MP4
    shorts_res = await composer.compose_video(
        ir=ir,
        platform=PlatformId.YOUTUBE,
        output_dir=tmp_path / "shorts",
        tier=VideoTier.L1_MOTION_SLIDES,
        short_vertical=True,
    )
    assert shorts_res.video_asset is not None
    assert (shorts_res.video_asset.width, shorts_res.video_asset.height) == (720, 1280)
    assert Path(shorts_res.video_asset.path).read_bytes()[4:8] == b"ftyp"

    # 4. L2 Generative AI Cost Gate: MUST raise PermissionError when approved_high_cost=False
    with pytest.raises(PermissionError, match="approved_high_cost=True"):
        await composer.compose_video(
            ir=ir,
            platform=PlatformId.YOUTUBE,
            output_dir=tmp_path / "l2_blocked",
            tier=VideoTier.L2_GENERATIVE_AI,
            approved_high_cost=False,
        )

    # 5. L2 when approved_high_cost=True offline -> succeeds cleanly with L1 fallback metadata note
    l2_offline = await composer.compose_video(
        ir=ir,
        platform=PlatformId.YOUTUBE,
        output_dir=tmp_path / "l2_approved_offline",
        tier=VideoTier.L2_GENERATIVE_AI,
        approved_high_cost=True,
        allow_live_api=False,
    )
    assert l2_offline.video_asset is not None
    assert Path(l2_offline.video_asset.path).exists()
    assert "l2_fallback_note" in l2_offline.video_asset.metadata


@pytest.mark.asyncio
async def test_orchestrator_adapts_one_article_across_all_8_platforms(tmp_path: Path) -> None:
    parser = ContentIRParser()
    ir = parser.parse(title="构建跨模态多智能体内容流水线", raw_text=SAMPLE_ARTICLE_MD)
    orchestrator = CrossModalOrchestrator(parser=parser)

    all_platforms = list(PlatformId)
    assert len(all_platforms) == 8

    artifacts = await orchestrator.adapt_to_platforms(
        ir=ir,
        platforms=all_platforms,
        output_dir=tmp_path / "all_8_platforms",
        video_tier=VideoTier.L1_MOTION_SLIDES,
    )

    assert len(artifacts) == 8
    by_platform = {art.platform: art for art in artifacts}
    assert set(by_platform.keys()) == set(PlatformId)

    # 1. Zhihu
    zh = by_platform[PlatformId.ZHIHU]
    assert "## 核心结论" in zh.body_text
    assert "？" in zh.body_text
    assert len(zh.assets) == 1 and (zh.assets[0].width, zh.assets[0].height) == (1280, 720)

    # 2. Xiaohongshu
    xhs = by_platform[PlatformId.XIAOHONGSHU]
    assert len(xhs.title) <= 20
    assert "最" not in xhs.title and "最" not in xhs.body_text
    assert "http://" not in xhs.body_text and "https://" not in xhs.body_text
    assert 1 <= len(xhs.tags) <= 10
    assert len(xhs.assets) >= 3
    assert all((a.width, a.height) == (1080, 1440) for a in xhs.assets)

    # 3. Bilibili
    bili = by_platform[PlatformId.BILIBILI]
    assert len(bili.title) <= 80
    assert "【前5秒高能看点】" in bili.body_text
    assert "扣个1" in bili.body_text or "三连" in bili.body_text
    assert "00:00" in bili.show_notes
    bili_videos = [a for a in bili.assets if a.kind == "video"]
    assert len(bili_videos) == 1 and Path(bili_videos[0].path).stat().st_size > 5 * 1024

    # 4. X (Twitter Thread)
    x_art = by_platform[PlatformId.X]
    assert len(x_art.subtitle_or_hook) <= 240
    assert len(x_art.body_text) <= 240
    assert len(x_art.thread_items) >= 2
    assert x_art.thread_items[0].startswith("1/")
    assert all(len(item) <= 275 for item in x_art.thread_items)

    # 5. CSDN
    csdn = by_platform[PlatformId.CSDN]
    assert csdn.body_text.startswith("[TOC]")
    assert "```python" in csdn.body_text
    assert len(csdn.tags) <= 5

    # 6. WeChat MP
    wx = by_platform[PlatformId.WECHAT_MP]
    assert len(wx.title) <= 64
    assert "http://" not in wx.body_text and "https://" not in wx.body_text
    assert "参考资料与延伸阅读" in wx.rendered_html
    assert (wx.assets[0].width, wx.assets[0].height) == (1175, 500)

    # 7. Xiaoyuzhou
    xyz = by_platform[PlatformId.XIAOYUZHOU]
    assert "主播林深" in xyz.body_text
    assert "00:00" in xyz.show_notes
    xyz_audios = [a for a in xyz.assets if a.kind == "audio"]
    xyz_covers = [a for a in xyz.assets if a.kind == "image"]
    assert len(xyz_audios) == 1 and Path(xyz_audios[0].path).exists()
    assert len(xyz_covers) == 1 and (xyz_covers[0].width, xyz_covers[0].height) == (1080, 1080)

    # 8. YouTube
    yt = by_platform[PlatformId.YOUTUBE]
    assert "00:00" in yt.body_text and "00:00" in yt.show_notes
    yt_videos = [a for a in yt.assets if a.kind == "video"]
    assert len(yt_videos) == 1 and Path(yt_videos[0].path).read_bytes()[4:8] == b"ftyp"


@pytest.mark.asyncio
async def test_orchestrator_supports_custom_text_generator_callback(tmp_path: Path) -> None:
    ir = ContentIRParser().parse(
        title="无代码块文章在CSDN自动合成架构片段",
        raw_text="第一部分探讨知识沉淀。第二部分分析多平台受众差异。第三部分总结长期复利价值。",
    )
    orchestrator = CrossModalOrchestrator()

    async def fake_router_generate(
        prompt: str,
        system_instruction: str,
        platform: PlatformId,
    ) -> tuple[str, str, float]:
        assert prompt and system_instruction
        return (
            f"这是针对 {platform.value} 定制生成的全网最深度长文 https://example.com/demo ，探讨核心方法论。",
            "gemini-helium",
            0.0042,
        )

    artifacts = await orchestrator.adapt_to_platforms(
        ir=ir,
        platforms=[PlatformId.XIAOHONGSHU, PlatformId.CSDN, PlatformId.X],
        output_dir=tmp_path / "llm_callback",
        video_tier=VideoTier.L0_SCRIPT_BUNDLE,
        text_generator=fake_router_generate,
    )
    by_plat = {a.platform: a for a in artifacts}

    # Even with stochastic LLM text containing forbidden words/URLs, post-guardrails enforce compliance!
    assert "最" not in by_plat[PlatformId.XIAOHONGSHU].body_text
    assert "https://" not in by_plat[PlatformId.XIAOHONGSHU].body_text
    assert by_plat[PlatformId.XIAOHONGSHU].model_used == "gemini-helium"
    assert by_plat[PlatformId.XIAOHONGSHU].actual_cost_usd == pytest.approx(0.0042)

    assert by_plat[PlatformId.CSDN].body_text.startswith("[TOC]")
    assert "```python" in by_plat[PlatformId.CSDN].body_text
    assert all(len(t) <= 275 for t in by_plat[PlatformId.X].thread_items)
