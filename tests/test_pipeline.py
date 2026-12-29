"""Comprehensive offline-deterministic unit & adversarial stress tests for the Cross-Modal Content Pipeline."""

from __future__ import annotations

import base64
import io
import re
import wave
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageDraw

from content_space.contracts import (
    CanonicalContentIR,
    MediaAsset,
    Modality,
    PlatformId,
    VideoTier,
)
from content_space.pipeline import (
    ContentIRParser,
    CrossModalOrchestrator,
    PodcastAudioSynthesizer,
    TieredVideoComposer,
    VisualCardRenderer,
    chunk_x_thread,
    encode_preview_data_url,
    measure_text_width,
    resolve_cjk_font_path,
    sanitize_xiaohongshu_text,
    wrap_mixed_text,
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


# =====================================================================
# Sub-Swarm Deepening: Mutual Conversion, Source Assets, 9:16, MCP Previews & Hardening
# =====================================================================


@pytest.mark.asyncio
async def test_micro_post_two_sentences_and_numbered_thread_expand_to_all_8_platforms(tmp_path: Path) -> None:
    parser = ContentIRParser()

    # Sub-case A: Numbered X thread round-trip parsing
    numbered_thread = """\
1/4 真正可持续的内容系统，核心在于先沉淀结构化语义而非盲目追热点 🧵👇
2/4 【语义解耦】把核心洞察与渠道排版彻底分离 | 一次建模多端编译
3/4 【复利闭环】每次读者高价值提问都反哺下一轮选题库
4/4 TL;DR: 建立统一 Content IR 才能把个人经验变成复利资产 #ContentEngineering #Agent
"""
    thread_ir = parser.parse(
        title="多智能体内容复利线程",
        raw_text=numbered_thread,
        source_modality=Modality.MICRO_POST_THREAD,
    )
    assert 3 <= len(thread_ir.sections) <= 8
    assert any("语义解耦" in s.heading for s in thread_ir.sections)
    assert "ContentEngineering" in thread_ir.tags
    assert not any(s.heading.startswith("1/4") or s.heading.startswith("2/4") for s in thread_ir.sections)

    # Sub-case B: Ultra-short 2-sentence fleeting idea -> rich 3-section expansion across all 8 platforms
    two_sentences = (
        "AI 智能体正在重塑创作者的内容生产方式。"
        "与其在八个平台重复手工排版，不如只需输入核心想法就自动重构为图文、播客与视频。 #内容工程"
    )
    ir = parser.parse(
        title="两句话撬动八平台创作",
        raw_text=two_sentences,
        source_modality=Modality.MICRO_POST_THREAD,
    )
    assert ir.source_modality == Modality.MICRO_POST_THREAD
    assert len(ir.sections) == 3
    for sec in ir.sections:
        assert sec.heading
        assert len(sec.key_points) >= 2
        assert len(sec.body_markdown) >= 40
        assert sec.narration_text

    orchestrator = CrossModalOrchestrator(parser=parser)
    artifacts = await orchestrator.adapt_to_platforms(
        ir=ir,
        platforms=list(PlatformId),
        output_dir=tmp_path / "micro_all8",
        video_tier=VideoTier.L1_MOTION_SLIDES,
    )
    by_plat = {a.platform: a for a in artifacts}
    assert set(by_plat.keys()) == set(PlatformId)

    xhs_cards = [a for a in by_plat[PlatformId.XIAOHONGSHU].assets if a.kind == "image"]
    assert 3 <= len(xhs_cards) <= 6
    for card in xhs_cards:
        with Image.open(card.path) as im:
            assert im.format == "PNG" and im.size == (1080, 1440)

    xyz_wavs = [a for a in by_plat[PlatformId.XIAOYUZHOU].assets if a.kind == "audio"]
    assert len(xyz_wavs) == 1
    with wave.open(xyz_wavs[0].path, "rb") as wf:
        assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) == (1, 2, 24000)
        assert wf.getnframes() >= 24000 * 3

    for plat in (PlatformId.BILIBILI, PlatformId.YOUTUBE):
        vids = [a for a in by_plat[plat].assets if a.kind == "video"]
        assert len(vids) == 1
        assert Path(vids[0].path).read_bytes()[4:8] == b"ftyp"


@pytest.mark.asyncio
async def test_mutual_conversion_podcast_transcript_visual_cards_and_video_srt(tmp_path: Path) -> None:
    parser = ContentIRParser()
    orchestrator = CrossModalOrchestrator(parser=parser)

    # Part A: Audio podcast raw transcript with timestamps, speaker labels & CN/EN fillers
    podcast_raw = """\
[00:00] Host: 呃，今天我们来聊，you know，那个关于跨模态工作流的话题。
[00:12] 嘉宾：就是说，um，很多创作者其实卡在重复改稿这一步，效率很低。
[01:05] Host: 那个，能不能拆解一下具体怎么建立统一语义中间层？
[01:30] 嘉宾：呃，核心就是先做结构化提取，再按平台受众编译，you know，而不是复制粘贴。
"""
    pod_ir = parser.parse(
        title="播客转录稿转深度文章",
        raw_text=podcast_raw,
        source_modality=Modality.AUDIO_PODCAST,
    )
    combined_pod = " ".join(
        [pod_ir.core_thesis, *(s.body_markdown for s in pod_ir.sections), *(s.narration_text for s in pod_ir.sections)]
    )
    for bad in ("[00:00]", "[00:12]", "[01:05]", "[01:30]", "Host:", "嘉宾：", "呃", "就是说"):
        assert bad not in combined_pod, f"Residual podcast artifact {bad!r} leaked into ContentIR"
    assert not re.search(r"\b(?:um|you know)\b", combined_pod, flags=re.IGNORECASE)
    assert "那个，" not in combined_pod and "那个关于" not in combined_pod
    assert "跨模态工作流" in combined_pod and "统一语义中间层" in combined_pod

    # Part B: Xiaohongshu VISUAL_CARDS note with P1/P2/P3 markers & hashtag wall
    xhs_note = """\
💡 一句话划重点：把碎片笔记沉淀为可复用的视觉卡片与深度长文

✨ P1 选题捕获：每天随手记录高价值读者痛点与真实案例
📌 P2 模块拆解：提炼三个清晰递进的视觉要点并配实拍图
🚀 P3 多端分发：一键同步成公众号长文与视频分镜

👇 你平时在实践中更关注哪一步？欢迎在评论区聊聊～
#AI工作流[话题]# #知识管理 #内容工程
"""
    img_sample = tmp_path / "xhs_src.png"
    Image.new("RGB", (600, 800), (220, 120, 80)).save(img_sample, format="PNG")
    card_ir = parser.parse(
        title="图卡反向转长文",
        raw_text=xhs_note,
        source_modality=Modality.VISUAL_CARDS,
        source_assets=[MediaAsset(kind="image", path=str(img_sample), caption="工作台实拍图")],
    )
    assert "AI工作流" in card_ir.tags and "知识管理" in card_ir.tags
    assert all("#AI工作流" not in s.body_markdown for s in card_ir.sections)
    assert card_ir.source_assets[0].metadata.get("role") == "cover"
    assert any("工作台实拍图" in s.visual_prompt for s in card_ir.sections)

    # Part C: Video SRT / storyboard input (even with empty title="") -> visual_prompt + clean Zhihu/WeChat articles
    srt_raw = """\
1
00:00:00,000 --> 00:00:03,500
[画面] 极简暗色工作台上展示多屏内容流水线动画
[口播] 为什么顶尖创作者能做到日更八个平台还不累？

2
00:00:03,500 --> 00:00:08,200
[画面] Content IR 架构图发散连接到图文、播客与视频节点
[口播] 秘密在于他们只维护一份语义中间表示，再自动编译分发。

3
00:00:08,200 --> 00:00:12,000
[画面] 本地 FFmpeg 渲染进度条与成本门禁绿色对勾
[口播] 日常更新用 L1 极速渲染，重点选题才启用高阶生成。
"""
    srt_ir = parser.parse(
        title="",
        raw_text=srt_raw,
        source_modality=Modality.VIDEO_SHORT,
    )
    assert srt_ir.title != "1" and len(srt_ir.title) >= 4
    assert any("极简暗色工作台" in s.visual_prompt or "Content IR 架构图" in s.visual_prompt for s in srt_ir.sections)
    combined_srt = " ".join(s.body_markdown for s in srt_ir.sections)
    assert "-->" not in combined_srt
    assert "00:00:00,000" not in combined_srt
    assert "[画面]" not in combined_srt
    assert "[口播]" not in combined_srt

    arts = await orchestrator.adapt_to_platforms(
        ir=srt_ir,
        platforms=[PlatformId.ZHIHU, PlatformId.WECHAT_MP],
        output_dir=tmp_path / "srt_to_articles",
        video_tier=VideoTier.L0_SCRIPT_BUNDLE,
    )
    for art in arts:
        assert "-->" not in art.body_text
        assert "[画面]" not in art.body_text and "[口播]" not in art.body_text
        if art.platform == PlatformId.WECHAT_MP:
            assert "-->" not in art.rendered_html and "[画面]" not in art.rendered_html


@pytest.mark.asyncio
async def test_visual_cards_covers_and_video_slides_blend_user_source_assets(tmp_path: Path) -> None:
    # 1. Corrupt file first (must be skipped safely so valid images behind it still become cover & section photos!)
    corrupt_path = tmp_path / "corrupt_broken.png"
    corrupt_path.write_bytes(b"NOT_A_VALID_PNG_PAYLOAD")

    # 2. High-contrast landscape RGB photo
    landscape_path = tmp_path / "user_landscape.png"
    land_img = Image.new("RGB", (1200, 675), (20, 180, 220))
    ldraw = ImageDraw.Draw(land_img)
    ldraw.rectangle((0, 0, 600, 675), fill=(255, 80, 30))
    ldraw.ellipse((400, 150, 800, 525), fill=(250, 230, 40))
    land_img.save(landscape_path, format="PNG")

    # 3. Portrait RGBA image with real alpha transparency
    portrait_path = tmp_path / "user_portrait_rgba.png"
    port_img = Image.new("RGBA", (600, 1000), (0, 0, 0, 0))
    pdraw = ImageDraw.Draw(port_img)
    pdraw.rounded_rectangle((60, 100, 540, 900), radius=48, fill=(40, 220, 120, 185))
    port_img.save(portrait_path, format="PNG")

    # 4. Missing non-existent file path
    missing_path = tmp_path / "does_not_exist_missing.png"

    source_assets = [
        MediaAsset(kind="image", path=str(corrupt_path), mime_type="image/png"),
        MediaAsset(
            kind="image",
            path=str(landscape_path),
            mime_type="image/png",
            width=1200,
            height=675,
            caption="实拍架构白板",
        ),
        MediaAsset(
            kind="image",
            path=str(portrait_path),
            mime_type="image/png",
            width=600,
            height=1000,
            caption="移动端界面预览",
        ),
        MediaAsset(kind="image", path=str(missing_path), mime_type="image/png"),
    ]
    parser = ContentIRParser()
    ir_without = parser.parse(title="视觉素材融合测试", raw_text="第一段介绍构图。第二段说明色彩。第三段总结排版。")
    ir_with = parser.parse(
        title="视觉素材融合测试",
        raw_text="第一段介绍构图。第二段说明色彩。第三段总结排版。",
        source_modality=Modality.VISUAL_CARDS,
        source_assets=source_assets,
    )

    renderer = VisualCardRenderer()
    cards_no = renderer.render_xiaohongshu_cards(ir_without, tmp_path / "cards_no")
    cards_yes = renderer.render_xiaohongshu_cards(ir_with, tmp_path / "cards_yes")

    assert cards_yes[0].metadata.get("source_image_used") is True
    assert any(c.metadata.get("source_image_used") for c in cards_yes[1:])
    with Image.open(cards_no[0].path).convert("RGB") as im0, Image.open(cards_yes[0].path).convert("RGB") as im1:
        assert ImageChops.difference(im0, im1).getbbox() is not None

    # Platform covers (16:9, 2.35:1, 1:1) also blend user photo cleanly
    for plat in (PlatformId.BILIBILI, PlatformId.WECHAT_MP, PlatformId.XIAOYUZHOU):
        cov_yes = renderer.render_platform_cover(ir_with, plat, tmp_path / "cov_yes")
        assert cov_yes.metadata.get("source_image_used") is True

    # Video slides (16:9 & 9:16) and MP4 composition blend user photos cleanly
    composer = TieredVideoComposer(renderer=renderer)
    slides_no = composer.render_slide_frames(ir_without, PlatformId.BILIBILI, tmp_path / "slides_no", 1280, 720)
    slides_yes = composer.render_slide_frames(ir_with, PlatformId.BILIBILI, tmp_path / "slides_yes", 1280, 720)
    with Image.open(slides_no[0]).convert("RGB") as s0, Image.open(slides_yes[0]).convert("RGB") as s1:
        assert ImageChops.difference(s0, s1).getbbox() is not None

    vid_res = await composer.compose_video(
        ir=ir_with,
        platform=PlatformId.BILIBILI,
        output_dir=tmp_path / "vid_blend",
        tier=VideoTier.L1_MOTION_SLIDES,
    )
    assert vid_res.video_asset is not None
    assert vid_res.video_asset.metadata.get("source_image_used") is True
    assert Path(vid_res.video_asset.path).read_bytes()[4:8] == b"ftyp"


@pytest.mark.asyncio
async def test_portrait_9_16_video_orchestration_and_dimensions(tmp_path: Path) -> None:
    ir = ContentIRParser().parse(
        title="竖屏短视频跨模态编排",
        raw_text="核心钩子吸引停留。拆解三个关键步骤。结尾引导关注与互动。",
    )
    composer = TieredVideoComposer()
    for plat in (PlatformId.YOUTUBE, PlatformId.BILIBILI):
        slides = composer.render_slide_frames(ir, plat, tmp_path / f"slides_{plat.value}", width=720, height=1280)
        assert len(slides) >= 3
        for sp in slides:
            with Image.open(sp) as im:
                assert im.size == (720, 1280)

    orchestrator = CrossModalOrchestrator(video_composer=composer)
    artifacts = await orchestrator.adapt_to_platforms(
        ir=ir,
        platforms=[PlatformId.YOUTUBE, PlatformId.BILIBILI],
        output_dir=tmp_path / "orch_9_16",
        video_tier=VideoTier.L1_MOTION_SLIDES,
        short_vertical=True,
    )
    by_plat = {a.platform: a for a in artifacts}
    assert "#Shorts" in by_plat[PlatformId.YOUTUBE].title
    assert "竖屏" in by_plat[PlatformId.BILIBILI].title

    for art in artifacts:
        assert art.modality == Modality.VIDEO_SHORT
        covers = [a for a in art.assets if a.kind == "image"]
        vids = [a for a in art.assets if a.kind == "video"]
        assert len(covers) == 1 and (covers[0].width, covers[0].height) == (720, 1280)
        assert len(vids) == 1 and (vids[0].width, vids[0].height) == (720, 1280)
        assert vids[0].metadata.get("aspect_ratio") == "9:16"
        assert Path(vids[0].path).read_bytes()[4:8] == b"ftyp"


@pytest.mark.asyncio
async def test_ffmpeg_windows_path_with_spaces_quotes_and_cjk(tmp_path: Path) -> None:
    torture_dir = tmp_path / "创作空间 测试 目录 (2026)" / "Creator's Space & Media"
    ir = ContentIRParser().parse(
        title="特殊路径与中文编码测试",
        raw_text="第一节验证音频合成路径。第二节验证 ffconcat 引号转义。第三节验证 H.264 MP4 封装。",
    )

    synth = PodcastAudioSynthesizer()
    wav_path = torture_dir / "播客 音频 (ep'1 & test).wav"
    audio_asset, engine = await synth.synthesize_audio("你好，这是特殊路径测试音频。", wav_path)
    assert engine == "deterministic_pcm_wav"
    assert wav_path.exists() and wav_path.stat().st_size > 100_000
    assert audio_asset.duration_seconds is not None and audio_asset.duration_seconds >= 3.0

    composer = TieredVideoComposer(audio_synth=synth)
    res = await composer.compose_video(
        ir=ir,
        platform=PlatformId.BILIBILI,
        output_dir=torture_dir,
        tier=VideoTier.L1_MOTION_SLIDES,
    )
    assert res.video_asset is not None
    mp4 = Path(res.video_asset.path)
    assert mp4.exists() and mp4.stat().st_size > 5 * 1024
    assert mp4.read_bytes()[4:8] == b"ftyp"


@pytest.mark.asyncio
async def test_mcp_preview_data_url_bounds_and_payload_budget(tmp_path: Path) -> None:
    # Verify non-mutating RGBA high-entropy budget enforcement on public helper
    rgba_src = Image.effect_noise((1080, 1440), 90.0).convert("RGBA")
    preview_single = encode_preview_data_url(rgba_src, max_dim=360, quality=72, max_bytes=32_000)
    assert rgba_src.size == (1080, 1440)  # caller image never mutated in-place
    assert preview_single.startswith("data:image/jpeg;base64,")
    assert len(preview_single.encode("utf-8")) <= 32_000

    ir = ContentIRParser().parse(title="构建跨模态多智能体内容流水线", raw_text=SAMPLE_ARTICLE_MD)
    orchestrator = CrossModalOrchestrator()
    artifacts = await orchestrator.adapt_to_platforms(
        ir=ir,
        platforms=list(PlatformId),
        output_dir=tmp_path / "mcp_budget",
        video_tier=VideoTier.L1_MOTION_SLIDES,
    )

    total_bytes = 0
    checked_count = 0
    prefix = "data:image/jpeg;base64,"

    for art in artifacts:
        for asset in art.assets:
            if asset.kind not in {"image", "video"}:
                continue
            data_url = asset.metadata.get("preview_data_url")
            assert isinstance(data_url, str) and data_url.startswith(prefix), (
                f"Missing/invalid preview_data_url on {art.platform.value} {asset.kind}"
            )
            encoded_len = len(data_url.encode("utf-8"))
            assert encoded_len < 35 * 1024, f"preview_data_url too large: {encoded_len} bytes"
            total_bytes += encoded_len
            checked_count += 1

            raw_jpeg = base64.b64decode(data_url[len(prefix) :], validate=True)
            with Image.open(io.BytesIO(raw_jpeg)) as im:
                assert im.format == "JPEG"
                assert max(im.size) <= 360

    assert checked_count >= 13
    assert total_bytes < 180 * 1024, f"Aggregate preview_data_url budget exceeded: {total_bytes} bytes"


def test_wechat_html_xss_sanitization() -> None:
    payloads = [
        "<script>alert('xss')</script>",
        "<img src=x onerror=alert(1)>",
        "<svg onload=alert(1)>",
        "[malicious](javascript:alert(1))",
        '<a href="javascript:evil()">link_label</a>',
        '<a href="&#106;avascript:alert(1)">entity_obf</a>',
        "[data_payload](data:text/html,<script>alert(1)</script>)",
        "合法引用 [官方规范](https://modelcontextprotocol.io/spec_(v1)) 与内联代码 `const x = '<script>';`",
    ]
    joined = "\n\n".join(payloads)
    ir = CanonicalContentIR(
        title=payloads[0] + " 正常标题",
        core_thesis=f"导读 {payloads[1]} {payloads[3]}",
        raw_text=joined,
        source_modality=Modality.ARTICLE_MARKDOWN,
    )
    renderer = VisualCardRenderer()

    for adapted in (None, joined):
        html_out = renderer.compile_wechat_html(ir, adapted_body=adapted)
        low = html_out.lower()
        assert "<script" not in low
        assert "onerror=" not in low
        assert "onload=" not in low
        assert "javascript:" not in low
        assert "data:text/html" not in low
        assert "alert(1)" not in low
        assert "<img " not in low
        assert "<svg " not in low
        assert "<a " not in low
        # Legitimate plain labels, balanced-paren HTTPS footnote, and escaped inline code survive cleanly!
        assert "link_label" in html_out
        assert "https://modelcontextprotocol.io/spec_(v1)" in html_out
        assert "&lt;script&gt;" in html_out


@pytest.mark.asyncio
async def test_cjk_long_token_typography_and_empty_input_resilience(tmp_path: Path) -> None:
    renderer = VisualCardRenderer()
    canvas = Image.new("RGB", (600, 200), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)
    font = renderer.get_font(28, bold=False)

    # Ultra-long unbroken URL BOTH alone AND after leading CJK prefix must wrap within max_width
    for sample in (
        "https://example.com/" + ("supercalifragilistic" * 5),
        "前缀说明文字 https://example.com/" + ("supercalifragilistic" * 5),
    ):
        wrapped = wrap_mixed_text(draw, sample, font, max_width=400)
        assert len(wrapped) >= 3
        for line in wrapped:
            assert measure_text_width(draw, line, font) <= 405

    # CJK closing punctuation kinsoku: closing punctuation must not begin wrapped line
    kinsoku_sample = "这是用于测试中文排版行首禁则的非常长的一句话，这里刚好出现逗号。”继续补齐一些文字！）"
    k_lines = wrap_mixed_text(draw, kinsoku_sample, font, max_width=320)
    for line in k_lines[1:]:
        assert line[0] not in "，。！？；：、）》】”’", f"Line started with closing punctuation: {line!r}"

    # Multi-theme rendering + ultra-long tag #1 pill collision protection
    ir = ContentIRParser().parse(
        title="多主题视觉渲染与超长标签防溢出测试",
        raw_text="第一点。第二点。第三点。",
        tags=["这是一个超级无敌长用来测试顶部胶囊不会撞到页码的标签名称_2026_ContentSpace"],
    )
    for theme in ("tech_noir", "sage_minimal", "unknown_fallback"):
        cards = renderer.render_xiaohongshu_cards(ir, tmp_path / f"theme_{theme}", theme=theme)
        assert 3 <= len(cards) <= 6
        with Image.open(cards[0].path) as im:
            assert im.size == (1080, 1440)

    # Symbol / emoji-only and whitespace-only resilience
    emoji_ir = ContentIRParser().parse(title="🎉🔥✨", raw_text="🚀💡🎯")
    assert 3 <= len(emoji_ir.sections) <= 8
    assert len(emoji_ir.tags) >= 1

    blank_ir = ContentIRParser().parse(title="   ", raw_text="   \n\n  ")
    assert blank_ir.title == "Untitled Content"
    assert 3 <= len(blank_ir.sections) <= 8

    synth = PodcastAudioSynthesizer()
    for text_case, fname in (("", "empty.wav"), ("   ", "ws.wav"), ("🎉🔥🚀", "emoji.wav")):
        asset, engine = await synth.synthesize_audio(text_case, tmp_path / fname)
        assert engine == "deterministic_pcm_wav"
        assert Path(asset.path).exists() and asset.duration_seconds == 3.0


def test_ir_parser_decimal_numbers_rich_html_and_nested_code_fences() -> None:
    parser = ContentIRParser()
    ir = parser.parse(
        title="版本号测试",
        raw_text="Gemini 3.8 is fast. Python 3.12 improves typing.",
    )
    joined_points = " ".join(s.body_markdown for s in ir.sections)
    assert "Gemini 3.8" in joined_points
    assert "Python 3.12" in joined_points

    tilde_md = "~~~~markdown\n# 假标题\n~~~\n## 还是代码块\n~~~~\n\n## 真章节\n内容。"
    t_ir = parser.parse(title="围栏嵌套", raw_text=tilde_md)
    assert not any("假标题" in s.heading for s in t_ir.sections)
    assert not any("还是代码块" in s.heading for s in t_ir.sections)

    rich_html_ir = parser.parse(
        title="HTML逆向解析",
        raw_text="<h2>第一部分</h2><p>核心段落内容。</p><h2>第二部分</h2><ul><li>要点A</li><li>要点B</li></ul><h2>第三部分</h2><p>落地闭环。</p>",
        source_modality=Modality.RICH_HTML,
    )
    assert 3 <= len(rich_html_ir.sections) <= 8
    assert any("第一部分" in s.heading for s in rich_html_ir.sections)


def test_x_thread_limits_and_xiaohongshu_subdomain_sanitizer() -> None:
    massive = ["A" * 500, "这是一段非常长没有换行的中文内容。" * 40]
    items = chunk_x_thread("Hook " * 80, massive, tags=["Python", "!!!", "---", "AI"])
    assert items[0].startswith("1/")
    assert len(items[0]) <= 240
    assert all(len(it) <= 275 for it in items)
    assert all(" # " not in f" {it} " and not it.endswith(" #") for it in items)

    dirty = "全网最顶级100%永久免费加微信看 docs.google.com/abc 和 GITHUB.COM/foo [恶意](javascript:alert(1))"
    clean = sanitize_xiaohongshu_text(dirty)
    for forbidden in ("全网最", "顶级", "100%", "永久免费", "加微信", "google.com", "github.com", "javascript:", "最"):
        assert forbidden not in clean.lower()
    assert "docs." not in clean.lower()


@pytest.mark.asyncio
async def test_orchestrator_flaky_llm_l2_downgrade_and_empty_sections(tmp_path: Path) -> None:
    ir = ContentIRParser().parse(title="容错回退测试", raw_text="第一段。第二段。第三段。")

    async def boom_generator(prompt: str, sys_inst: str, platform: PlatformId) -> tuple[str, str, float]:
        if platform in (PlatformId.ZHIHU, PlatformId.BILIBILI):
            raise RuntimeError("429 quota exceeded")
        return ("   \n  ", "broken-model", 9.99)

    arts = await CrossModalOrchestrator().adapt_to_platforms(
        ir=ir,
        platforms=list(PlatformId) + [PlatformId.ZHIHU],  # duplicate platform ID deduplicated safely
        output_dir=tmp_path / "flaky_llm",
        video_tier=VideoTier.L0_SCRIPT_BUNDLE,
        text_generator=boom_generator,
    )
    assert len(arts) == 8
    for art in arts:
        assert art.model_used.startswith("deterministic-cross-modal-v1")
        assert art.actual_cost_usd == 0.0
        assert "429 quota exceeded" not in art.body_text

    empty_ir = CanonicalContentIR(title="空章节直传", sections=[])
    composer = TieredVideoComposer()
    res = await composer.compose_video(
        ir=empty_ir,
        platform=PlatformId.YOUTUBE,
        output_dir=tmp_path / "l2_downgrade",
        tier=VideoTier.L2_GENERATIVE_AI,
        approved_high_cost=False,
        fallback_on_unapproved=True,
    )
    assert res.tier == VideoTier.L1_MOTION_SLIDES
    assert res.video_asset is not None
    assert "downgraded" in res.video_asset.metadata.get("l2_fallback_note", "").lower()
    assert Path(res.video_asset.path).read_bytes()[4:8] == b"ftyp"


def test_mono_font_candidates_prioritize_cjk_and_verify_truetype_loadability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from content_space.pipeline import visual_renderer as vr

    mono = vr._MONO_FONT_CANDIDATES
    mac_cjk_idx = mono.index("/System/Library/Fonts/Hiragino Sans GB.ttc")
    mac_menlo_idx = mono.index("/System/Library/Fonts/Menlo.ttc")
    assert mac_cjk_idx < mac_menlo_idx

    linux_cjk_idx = mono.index("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc")
    linux_dejavu_idx = mono.index("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
    assert linux_cjk_idx < linux_dejavu_idx

    # Verify resolve_cjk_font_path skips existing but unloadable/corrupt font files
    c0, c1 = mono[0], mono[1]
    monkeypatch.setattr(vr.os.path, "exists", lambda p: p in (c0, c1))

    def _fake_truetype(font_path: str, size: int = 24) -> object:
        if font_path == c0:
            raise OSError("corrupt or unsupported font collection")
        return object()

    monkeypatch.setattr(vr.ImageFont, "truetype", _fake_truetype)
    assert vr.resolve_cjk_font_path(mono=True) == c1


def test_clean_cjk_punctuation_eliminates_double_punctuation_and_preserves_code_urls() -> None:
    from content_space.pipeline.visual_renderer import clean_cjk_punctuation

    raw = "为什么大家都卡在多平台改稿？；真是太耗时了！；其实核心就一句话。，你试过吗？。第一点，。第二点；？"
    cleaned = clean_cjk_punctuation(raw)
    assert "？；" not in cleaned
    assert "！；" not in cleaned
    assert "。，" not in cleaned
    assert "？。" not in cleaned
    assert "，。" not in cleaned
    assert "；？" not in cleaned
    assert cleaned == "为什么大家都卡在多平台改稿？真是太耗时了！其实核心就一句话。你试过吗？第一点。第二点？"

    # Preserve ellipsis, inline code, fenced code, and URLs
    with_protected = "思考未完……请看 `x?; y!,` 以及 https://example.com/path?a=1;b=2"
    assert clean_cjk_punctuation(with_protected) == with_protected

    assert clean_cjk_punctuation("极简工作流拆解？；，", strip_trailing_weak=True) == "极简工作流拆解？"
    assert clean_cjk_punctuation("核心架构指南：；", strip_trailing_weak=True) == "核心架构指南"


@pytest.mark.asyncio
async def test_art_directed_covers_distinctness_safe_zone_and_multi_image_video_slides(
    tmp_path: Path,
) -> None:
    parser = ContentIRParser()

    # Create 3 vivid distinct user photos (Red, Green, Blue) to verify multi-image slide distribution
    colors = [(235, 45, 55), (35, 205, 85), (40, 110, 240)]
    user_assets: list[MediaAsset] = []
    for idx, rgb in enumerate(colors, start=1):
        p = tmp_path / f"user_slide_{idx}.png"
        im = Image.new("RGB", (800, 600), rgb)
        im.save(p, format="PNG")
        user_assets.append(
            MediaAsset(
                kind="image",
                path=str(p),
                mime_type="image/png",
                width=800,
                height=600,
                caption=f"实拍画面 {idx}？；",
            )
        )

    ir = parser.parse(
        title="为什么跨模态工作流能释放创造力？；",
        raw_text=(
            "## 第一幕：打破重复排版瓶颈？।\n\n每天把精力留给核心思考。，\n\n"
            "## 第二幕：多图自动铺排分镜！；\n\n连续分镜自动融合多张实拍素材。\n\n"
            "## 第三幕：播放器底部安全区？。\n\n字幕与标签绝不被进度条遮挡。\n\n"
            "## 第四幕：一键打包全端分发\n\n保持极简克制的创作体验。"
        ).replace("？।", "？；"),
        tags=["极简创作", "视频工程", "多端协同"],
        source_assets=user_assets,
    )

    renderer = VisualCardRenderer()
    covers_dir = tmp_path / "art_covers"
    covers: dict[PlatformId, MediaAsset] = {
        plat: renderer.render_platform_cover(ir, plat, covers_dir)
        for plat in PlatformId
    }

    assert (covers[PlatformId.WECHAT_MP].width, covers[PlatformId.WECHAT_MP].height) == (1175, 500)
    assert (covers[PlatformId.XIAOYUZHOU].width, covers[PlatformId.XIAOYUZHOU].height) == (1080, 1080)
    assert (covers[PlatformId.XIAOHONGSHU].width, covers[PlatformId.XIAOHONGSHU].height) == (1080, 1440)

    # All 16:9 covers (bilibili, youtube, zhihu, csdn, x) must have distinct art direction (not clones!)
    landscape_plats = [
        PlatformId.BILIBILI,
        PlatformId.YOUTUBE,
        PlatformId.ZHIHU,
        PlatformId.CSDN,
        PlatformId.X,
    ]
    for i, pa in enumerate(landscape_plats):
        for pb in landscape_plats[i + 1 :]:
            with Image.open(covers[pa].path).convert("RGB") as ima, Image.open(covers[pb].path).convert("RGB") as imb:
                assert ima.size == (1280, 720) and imb.size == (1280, 720)
                diff = ImageChops.difference(ima, imb)
                assert diff.getbbox() is not None, f"{pa.value} and {pb.value} covers rendered identically!"

    # Verify 14% bottom safe zone (bottom 100px: y in [620, 720)) on Bilibili & YouTube covers has ZERO bright text/tags
    for vplat in (PlatformId.BILIBILI, PlatformId.YOUTUBE):
        assert covers[vplat].metadata.get("safe_zone_bottom_px", 0) >= 100
        with Image.open(covers[vplat].path).convert("RGB") as vim:
            bottom_strip = vim.crop((0, 720 - 100, 1280, 720))
            extrema = bottom_strip.getextrema()  # ((r_min, r_max), (g_min, g_max), (b_min, b_max))
            peak_channel = max(ch_max for _ch_min, ch_max in extrema)
            assert peak_channel < 85, (
                f"{vplat.value} cover violated 100px bottom safe zone with bright pixels (max={peak_channel})"
            )

    # Verify video slide frames also obey the 14% bottom safe zone AND distribute all 3 user images across consecutive slides
    composer = TieredVideoComposer(renderer=renderer)
    slides_dir = tmp_path / "safe_slides"
    slide_paths = composer.render_slide_frames(ir, PlatformId.BILIBILI, slides_dir, width=1280, height=720)
    assert len(slide_paths) == 4

    dominant_channels: list[int] = []
    for sp in slide_paths:
        with Image.open(sp).convert("RGB") as sim:
            assert sim.size == (1280, 720)
            bottom_strip = sim.crop((0, 720 - 100, 1280, 720))
            peak_channel = max(ch_max for _ch_min, ch_max in bottom_strip.getextrema())
            assert peak_channel < 85, f"Slide {sp.name} violated 100px bottom safe zone (max={peak_channel})"

            # Sample center of right-hand framed photo box (x=980, y=240)
            r_val, g_val, b_val = sim.getpixel((980, 240))
            dominant_channels.append(max(range(3), key=lambda c: (r_val, g_val, b_val)[c]))

    # Consecutive slides 1, 2, 3 showcase Red (0), Green (1), Blue (2), and slide 4 wraps cleanly to Red (0)
    assert dominant_channels[:3] == [0, 1, 2], f"Expected R,G,B distribution across slides 1..3, got {dominant_channels}"
    assert dominant_channels[3] == 0

    vid_res = await composer.compose_video(
        ir=ir,
        platform=PlatformId.BILIBILI,
        output_dir=tmp_path / "multi_img_mp4",
        tier=VideoTier.L1_MOTION_SLIDES,
    )
    assert vid_res.video_asset is not None
    assert vid_res.video_asset.metadata.get("distributed_image_count") == 3
    assert vid_res.video_asset.metadata.get("safe_zone_bottom_px", 0) >= 100


@pytest.mark.asyncio
async def test_round2_suppress_filename_captions_wechat_dedupe_subtitle_dedupe_and_synced_chapters(
    tmp_path: Path,
) -> None:
    from content_space.pipeline.video_pipeline import dedupe_slide_narration_subtitle
    from content_space.pipeline.visual_renderer import (
        is_raw_filename_caption,
        normalize_editorial_caption,
        normalize_editorial_hook,
    )

    # 1. Raw filename captions are suppressed while genuine human captions survive
    for raw_fn in (
        "sample_upload_2.png",
        "IMG_4829.JPG",
        "screenshot-2026.webp",
        "clip_01.mp4",
        "IMG_4829",
        "https://example.com/a.png",
    ):
        assert is_raw_filename_caption(raw_fn) is True
        assert normalize_editorial_caption(raw_fn) == ""

    assert normalize_editorial_caption("实拍桌面工作流白板？；") == "实拍桌面工作流白板？"

    renderer = VisualCardRenderer()
    c_blank = Image.new("RGB", (500, 300), (40, 60, 90))
    c_fname = c_blank.copy()
    c_human = c_blank.copy()
    box = (20, 20, 480, 280)
    renderer.draw_image_caption_pill(c_fname, box, "sample_upload_2.png")
    renderer.draw_image_caption_pill(c_human, box, "实拍桌面工作流白板")
    assert ImageChops.difference(c_blank, c_fname).getbbox() is None
    assert ImageChops.difference(c_blank, c_human).getbbox() is not None

    # 2. Hook ending normalization & WeChat HTML duplicate H1/H2 suppression
    assert normalize_editorial_hook("...把今天想聊的核心观点先记下来；") == "把今天想聊的核心观点先记下来。"
    assert normalize_editorial_hook("Focus on high-leverage thinking,") == "Focus on high-leverage thinking."

    dup_ir = CanonicalContentIR(
        title="极简创作者的无感分发工作流",
        core_thesis="...把机械排版交给系统，把注意力留给思考；",
        raw_text="## 极简创作者的无感分发工作流\n\n第一段开篇正文。\n\n## 核心拆解细节\n\n第二段正文。",
        sections=[
            CanonicalContentIR.model_fields["sections"].annotation.__args__[0](
                heading="极简创作者的无感分发工作流",
                body_markdown="第一段开篇正文。",
            ),
            CanonicalContentIR.model_fields["sections"].annotation.__args__[0](
                heading="核心拆解细节",
                body_markdown="第二段正文。",
            ),
        ],
    )
    wx_html = renderer.compile_wechat_html(dup_ir)
    assert "<span>极简创作者的无感分发工作流</span></h2>" not in wx_html
    assert "<span>核心拆解细节</span></h2>" in wx_html
    assert "第一段开篇正文。" in wx_html
    assert "...把机械排版" not in wx_html
    assert "思考；" not in wx_html

    # 3. Non-repetitive burned-in video subtitles & proportionally scaled MP4 chapters
    deduped = dedupe_slide_narration_subtitle(
        "首先，我们来看「把注意力留给思考」。把注意力留给思考：真正好的工具从不喧宾夺主。",
        "把注意力留给思考",
    )
    assert "把注意力留给思考" not in deduped or deduped.count("把注意力留给思考") <= 1
    assert "真正好的工具从不喧宾夺主" in deduped

    composer = TieredVideoComposer(renderer=renderer)
    ir_vid = ContentIRParser().parse(title="短时长章节比例对齐测试", raw_text=SAMPLE_ARTICLE_MD)
    vid_res = await composer.compose_video(
        ir=ir_vid,
        platform=PlatformId.BILIBILI,
        output_dir=tmp_path / "synced_vid",
        tier=VideoTier.L1_MOTION_SLIDES,
    )
    assert vid_res.video_asset is not None
    dur_s = float(vid_res.video_asset.duration_seconds or 15.0)
    chapter_secs: list[int] = []
    for line in vid_res.chapters_text.splitlines():
        m = re.match(r"^\s*(\d{2}):(\d{2})\s+", line)
        assert m is not None
        chapter_secs.append(int(m.group(1)) * 60 + int(m.group(2)))
    assert chapter_secs[0] == 0
    assert chapter_secs == sorted(set(chapter_secs))
    assert chapter_secs[-1] < dur_s
