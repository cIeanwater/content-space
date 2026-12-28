"""Any-to-Any Cross-Modal Content Adaptation & Media Synthesis Orchestrator.

Coordinates ``ContentIRParser``, ``VisualCardRenderer``, ``PodcastAudioSynthesizer``,
and ``TieredVideoComposer`` with platform-tailored deterministic + optional LLM
rewriters across all 8 first-class platforms:
``zhihu``, ``xiaohongshu``, ``bilibili``, ``x``, ``csdn``, ``wechat_mp``, ``xiaoyuzhou``, ``youtube``.
Supports both 16:9 landscape HD (`1280x720`) and 9:16 vertical Shorts (`720x1280`) video packages.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from pathlib import Path

from content_space.contracts import (
    AdaptedArtifact,
    CanonicalContentIR,
    ConnectorMode,
    ContentSection,
    Modality,
    PlatformId,
    VideoTier,
)
from content_space.pipeline.audio_pipeline import PodcastAudioSynthesizer
from content_space.pipeline.ir_parser import ContentIRParser, strip_markdown_to_plain
from content_space.pipeline.video_pipeline import TieredVideoComposer
from content_space.pipeline.visual_renderer import VisualCardRenderer

TextGeneratorCallback = Callable[[str, str, PlatformId], Awaitable[tuple[str, str, float]]]

# Xiaohongshu strict ad-law / anti-traffic-diversion forbidden terms
_XHS_FORBIDDEN_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("全网最", "超"),
    ("史上最", "非常"),
    ("国家级", "高标准"),
    ("世界级", "高水准"),
    ("第一名", "头部"),
    ("第一", "核心"),
    ("100%", "高比例"),
    ("绝对", "确实"),
    ("顶级", "高阶"),
    ("首选", "推荐"),
    ("唯一", "少有"),
    ("永久免费", "开源可用"),
    ("加微信", "评论区交流"),
    ("微信号", "主页简介"),
    ("私信领", "收藏备查"),
    ("点击链接", "查看图卡"),
    ("引流", "分享"),
    ("最", "很"),
)

_DANGEROUS_HTML_BLOCK_RE = re.compile(
    r"<(script|style|svg|math|iframe|object|embed|noscript|template)\b[^>]*>.*?</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_LINK_TO_TEXT_RE = re.compile(r"<a\b[^>]*>(.*?)</a>", re.IGNORECASE | re.DOTALL)
_ANY_RAW_TAG_RE = re.compile(
    r"""</?[A-Za-z][A-Za-z0-9:-]*(?:\s+(?:[^>"']|"[^"]*"|'[^']*')*)?\s*/?>""",
    re.DOTALL,
)
_MD_IMAGE_ANY_RE = re.compile(r"!\[([^\]]*)\]\(\s*(?:[^()\s]|\([^()\s]*\))*\s*\)")
_MD_LINK_ANY_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(\s*(?:[^()\s]|\([^()\s]*\))*\s*\)")
_URL_STRIP_RE = re.compile(r"https?://[^\s<>)\]]+|www\.[^\s<>)\]]+", re.IGNORECASE)
_DANGEROUS_SCHEME_RE = re.compile(
    r"(?:javascript|vbscript)\s*:[^\s<>\"')]*|data\s*:\s*text/html[^\s<>\"')]*",
    re.IGNORECASE,
)
_DOMAIN_TOKEN_RE = re.compile(
    r"\b(?:[a-zA-Z0-9-]+\.)+(?:com|cn|io|org|net|dev|ai|co|me|ly|be)(?:/[^\s]*)?",
    re.IGNORECASE,
)
_FENCED_CODE_DETECT_RE = re.compile(r"(`{3,}|~{3,})[\w.+-]*\n.*?\1", re.DOTALL)

_DEFAULT_CONNECTOR_MODES: dict[PlatformId, ConnectorMode] = {
    PlatformId.ZHIHU: ConnectorMode.EXPORT_BUNDLE,
    PlatformId.XIAOHONGSHU: ConnectorMode.EXPORT_BUNDLE,
    PlatformId.BILIBILI: ConnectorMode.EXPORT_BUNDLE,
    PlatformId.X: ConnectorMode.OFFICIAL_API,
    PlatformId.CSDN: ConnectorMode.EXPORT_BUNDLE,
    PlatformId.WECHAT_MP: ConnectorMode.OFFICIAL_API,
    PlatformId.XIAOYUZHOU: ConnectorMode.EXPORT_BUNDLE,
    PlatformId.YOUTUBE: ConnectorMode.OFFICIAL_API,
}


def strip_raw_urls(text: str) -> str:
    """Convert Markdown/HTML links to clean plain text and remove raw URLs & dangerous markup."""
    cleaned = _DANGEROUS_HTML_BLOCK_RE.sub("", text or "")
    cleaned = _HTML_LINK_TO_TEXT_RE.sub(r"\1", cleaned)
    cleaned = _ANY_RAW_TAG_RE.sub("", cleaned)
    cleaned = _MD_IMAGE_ANY_RE.sub(r"\1", cleaned)
    cleaned = _MD_LINK_ANY_RE.sub(r"\1", cleaned)
    cleaned = _URL_STRIP_RE.sub("", cleaned)
    cleaned = _DANGEROUS_SCHEME_RE.sub("", cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def sanitize_xiaohongshu_text(text: str) -> str:
    """Strip external links/domains and replace Xiaohongshu forbidden superlatives/diversion words."""
    cleaned = strip_raw_urls(text)
    for bad, good in _XHS_FORBIDDEN_REPLACEMENTS:
        cleaned = cleaned.replace(bad, good)
    cleaned = _DOMAIN_TOKEN_RE.sub("", cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def chunk_x_thread(lead_hook: str, body_segments: list[str], tags: list[str]) -> list[str]:
    """Chunk content into numbered X thread items where ``1/N`` <= 240 chars and ALL items <= 275 chars."""
    raw_chunks: list[str] = []

    lead_budget = 228
    item_budget = 262

    clean_hook = re.sub(r"\s+", " ", (lead_hook or "").strip())
    if len(clean_hook) > lead_budget:
        clean_hook = clean_hook[: lead_budget - 1].rstrip(" ,，。") + "…"
    if clean_hook:
        raw_chunks.append(clean_hook)

    for seg in body_segments:
        text = re.sub(r"\s+", " ", (seg or "").strip())
        if not text:
            continue
        while len(text) > item_budget:
            window = text[:item_budget]
            split_at = max(
                window.rfind("。"),
                window.rfind("！"),
                window.rfind("？"),
                window.rfind(". "),
                window.rfind("; "),
                window.rfind("，"),
                window.rfind(" "),
            )
            if split_at < item_budget // 2:
                split_at = item_budget - 1
            else:
                split_at += 1
            piece = text[:split_at].strip()
            if piece:
                raw_chunks.append(piece)
            text = text[split_at:].strip()
        if text:
            raw_chunks.append(text)

    if not raw_chunks:
        raw_chunks = ["Key takeaways & structured breakdown."]

    clean_tag_tokens: list[str] = []
    for t in tags:
        san = re.sub(r"[^0-9A-Za-z_\u4e00-\u9fff]", "", t or "")
        if san:
            clean_tag_tokens.append(san)
        if len(clean_tag_tokens) >= 3:
            break

    hashtag_suffix = " ".join(f"#{tok}" for tok in clean_tag_tokens)
    if hashtag_suffix:
        if len(raw_chunks[-1]) + 1 + len(hashtag_suffix) <= item_budget:
            raw_chunks[-1] = f"{raw_chunks[-1]} {hashtag_suffix}".strip()
        else:
            raw_chunks.append(f"Summary & Topics: {hashtag_suffix}"[:item_budget])

    total = len(raw_chunks)
    numbered: list[str] = []
    for idx, chunk in enumerate(raw_chunks, start=1):
        prefix = f"{idx}/{total} "
        cap = 240 if idx == 1 else 275
        allowed = cap - len(prefix)
        body = chunk if len(chunk) <= allowed else (chunk[: allowed - 1].rstrip() + "…")
        numbered.append(f"{prefix}{body}")

    return numbered


class CrossModalOrchestrator:
    """End-to-end orchestrator adapting ``CanonicalContentIR`` across all 8 target platforms."""

    def __init__(
        self,
        parser: ContentIRParser | None = None,
        visual_renderer: VisualCardRenderer | None = None,
        audio_synthesizer: PodcastAudioSynthesizer | None = None,
        video_composer: TieredVideoComposer | None = None,
    ) -> None:
        self.parser = parser or ContentIRParser()
        self.visual_renderer = visual_renderer or VisualCardRenderer()
        self.audio_synthesizer = audio_synthesizer or PodcastAudioSynthesizer()
        self.video_composer = video_composer or TieredVideoComposer(
            renderer=self.visual_renderer,
            audio_synth=self.audio_synthesizer,
        )

    @staticmethod
    def _resolve_short_vertical(
        short_vertical: bool,
        video_aspect_ratio: str,
        ir: CanonicalContentIR,
    ) -> bool:
        if short_vertical:
            return True
        ratio = (video_aspect_ratio or "16:9").strip().lower()
        if ratio in {"9:16", "vertical", "portrait", "short", "shorts"}:
            return True
        if ratio == "auto":
            return ir.source_modality == Modality.VIDEO_SHORT
        return False

    @staticmethod
    def _ensure_sections(ir: CanonicalContentIR) -> CanonicalContentIR:
        """Guarantee non-empty sections even if caller passed a raw hand-built ``CanonicalContentIR``."""
        if ir.sections:
            return ir
        seed = ir.core_thesis or ir.raw_text or ir.title
        fallback_sec = ContentSection(
            heading=ir.title,
            key_points=[seed],
            body_markdown=ir.raw_text or seed,
            narration_text=seed,
        )
        return ir.model_copy(update={"sections": [fallback_sec]})

    async def adapt_to_platforms(
        self,
        ir: CanonicalContentIR,
        platforms: list[PlatformId],
        output_dir: Path | str,
        video_tier: VideoTier = VideoTier.L1_MOTION_SLIDES,
        text_generator: TextGeneratorCallback | None = None,
        gemini_api_key: str | None = None,
        allow_live_media_api: bool = False,
        approved_high_cost: bool = False,
        short_vertical: bool = False,
        video_aspect_ratio: str = "16:9",
    ) -> list[AdaptedArtifact]:
        """Adapt a ``CanonicalContentIR`` into publish-ready ``AdaptedArtifact`` bundles for ``platforms``."""
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        target_platforms = list(dict.fromkeys(platforms)) if platforms else list(PlatformId)

        tasks = [
            self.adapt_single_platform(
                ir=ir,
                platform=platform,
                platform_dir=out_root / platform.value,
                video_tier=video_tier,
                text_generator=text_generator,
                gemini_api_key=gemini_api_key,
                allow_live_media_api=allow_live_media_api,
                approved_high_cost=approved_high_cost,
                short_vertical=short_vertical,
                video_aspect_ratio=video_aspect_ratio,
            )
            for platform in target_platforms
        ]
        return list(await asyncio.gather(*tasks))

    async def adapt_single_platform(
        self,
        ir: CanonicalContentIR,
        platform: PlatformId,
        platform_dir: Path,
        video_tier: VideoTier = VideoTier.L1_MOTION_SLIDES,
        text_generator: TextGeneratorCallback | None = None,
        gemini_api_key: str | None = None,
        allow_live_media_api: bool = False,
        approved_high_cost: bool = False,
        short_vertical: bool = False,
        video_aspect_ratio: str = "16:9",
    ) -> AdaptedArtifact:
        """Adapt ``ir`` to a single ``PlatformId`` with full cross-modal asset synthesis."""
        platform_dir.mkdir(parents=True, exist_ok=True)
        ready_ir = self._ensure_sections(ir)
        is_vertical = self._resolve_short_vertical(short_vertical, video_aspect_ratio, ready_ir)

        dispatch = {
            PlatformId.ZHIHU: self._adapt_zhihu,
            PlatformId.XIAOHONGSHU: self._adapt_xiaohongshu,
            PlatformId.BILIBILI: self._adapt_bilibili,
            PlatformId.X: self._adapt_x,
            PlatformId.CSDN: self._adapt_csdn,
            PlatformId.WECHAT_MP: self._adapt_wechat_mp,
            PlatformId.XIAOYUZHOU: self._adapt_xiaoyuzhou,
            PlatformId.YOUTUBE: self._adapt_youtube,
        }
        handler = dispatch[platform]
        return await handler(
            ir=ready_ir,
            platform_dir=platform_dir,
            video_tier=video_tier,
            text_generator=text_generator,
            gemini_api_key=gemini_api_key,
            allow_live_media_api=allow_live_media_api,
            approved_high_cost=approved_high_cost,
            short_vertical=is_vertical,
        )

    async def _maybe_generate_llm_text(
        self,
        text_generator: TextGeneratorCallback | None,
        platform: PlatformId,
        system_instruction: str,
        prompt: str,
    ) -> tuple[str | None, str, float]:
        if text_generator is None:
            return None, "deterministic-cross-modal-v1", 0.0
        try:
            generated, model_used, cost_usd = await text_generator(prompt, system_instruction, platform)
            if generated and generated.strip():
                return generated.strip(), model_used or "llm-router", float(cost_usd or 0.0)
        except Exception:
            pass
        return None, "deterministic-cross-modal-v1", 0.0

    # ------------------------------------------------------------------
    # Platform 1: Zhihu (知乎专栏 - Thesis-first intellectual deep dive)
    # ------------------------------------------------------------------

    async def _adapt_zhihu(
        self,
        ir: CanonicalContentIR,
        platform_dir: Path,
        text_generator: TextGeneratorCallback | None,
        **_kwargs: object,
    ) -> AdaptedArtifact:
        cover = await asyncio.to_thread(
            self.visual_renderer.render_platform_cover, ir, PlatformId.ZHIHU, platform_dir
        )
        llm_text, model_used, cost = await self._maybe_generate_llm_text(
            text_generator,
            PlatformId.ZHIHU,
            "你是知乎高赞深度专栏作者，擅长先抛核心结论、再做结构化严密论证，并在文末提出有思辨价值的开放问题。",
            f"标题：{ir.title}\n核心论点：{ir.core_thesis}\n原文：\n{ir.raw_text[:4000]}",
        )

        title = ir.title if len(ir.title) <= 68 else ir.title[:67] + "…"
        thesis = ir.core_thesis or ir.title
        zh_nums = ["一", "二", "三", "四", "五", "六", "七", "八"]

        if llm_text:
            body = llm_text
            if "## 核心结论" not in body:
                body = f"## 核心结论\n\n> {thesis}\n\n{body}"
            if "？" not in body[-160:] and "?" not in body[-160:]:
                body += f"\n\n## 开放讨论\n\n你在推进「{ir.title}」相关实践时，遇到过最大的阻力或认知转折点是什么？欢迎在评论区展开聊聊？"
        else:
            parts = [
                "## 核心结论",
                "",
                f"> **{thesis}**",
                "",
                f"在探讨「{ir.title}」时，我们往往容易陷入局部工具细节，而忽略了底层结构的系统性演进。下面从 {len(ir.sections)} 个核心维度展开拆解：",
                "",
            ]
            for idx, sec in enumerate(ir.sections):
                num_label = zh_nums[idx] if idx < len(zh_nums) else str(idx + 1)
                parts.append(f"## {num_label}、{sec.heading}")
                parts.append("")
                if sec.body_markdown:
                    parts.append(sec.body_markdown)
                else:
                    parts.extend(f"- {pt}" for pt in sec.key_points)
                parts.append("")

            tag_focus = "、".join(ir.tags[:2]) or ir.title
            parts.extend(
                [
                    "## 开放讨论",
                    "",
                    f"回到实际落地场景：在你所处的团队或创作工作流中，围绕 **{tag_focus}** 最值得优先重构的一环是什么？欢迎在评论区分享你的真实经验与不同视角？",
                ]
            )
            body = "\n".join(parts).strip()

        return AdaptedArtifact(
            content_id=ir.id,
            platform=PlatformId.ZHIHU,
            modality=Modality.ARTICLE_MARKDOWN,
            title=title,
            subtitle_or_hook=thesis[:120],
            body_text=body,
            tags=ir.tags[:5],
            assets=[cover],
            connector_mode=_DEFAULT_CONNECTOR_MODES[PlatformId.ZHIHU],
            publish_status="ready",
            model_used=model_used,
            actual_cost_usd=cost,
        )

    # ------------------------------------------------------------------
    # Platform 2: Xiaohongshu (小红书 - <=20-char hook + 3:4 PNG cards)
    # ------------------------------------------------------------------

    async def _adapt_xiaohongshu(
        self,
        ir: CanonicalContentIR,
        platform_dir: Path,
        text_generator: TextGeneratorCallback | None,
        **_kwargs: object,
    ) -> AdaptedArtifact:
        cards = await asyncio.to_thread(
            self.visual_renderer.render_xiaohongshu_cards, ir, platform_dir, "editorial_warm"
        )
        llm_text, model_used, cost = await self._maybe_generate_llm_text(
            text_generator,
            PlatformId.XIAOHONGSHU,
            "你是小红书知识博主。标题不超过20字，禁止极限词与任何外链，正文分段轻快带Emoji，结尾带不超过10个#话题。",
            f"标题：{ir.title}\n核心洞察：{ir.core_thesis}\n章节：{[s.heading for s in ir.sections]}",
        )

        clean_base_title = sanitize_xiaohongshu_text(ir.title)
        clean_base_title = re.sub(r"[：:｜|—\-]+", " ", clean_base_title).strip()
        if not clean_base_title:
            title = "核心干货图卡拆解"
        elif len(clean_base_title) <= 16:
            title = f"{clean_base_title}干货拆解"[:20]
        else:
            title = clean_base_title[:20]

        clean_tags = [
            re.sub(r"\s+", "", sanitize_xiaohongshu_text(t))
            for t in ir.tags
            if sanitize_xiaohongshu_text(t)
        ]
        clean_tags = [t[:14] for t in dict.fromkeys(clean_tags) if t][:10]
        if not clean_tags:
            clean_tags = ["知识分享", "干货整理", "效率提升"]
        hashtags_line = " ".join(f"#{t}" for t in clean_tags[:10])

        emojis = ["✨", "📌", "💡", "🚀", "🧩", "📝"]
        slide_captions: list[str] = [f"图1 封面：{sanitize_xiaohongshu_text(ir.core_thesis or ir.title)[:80]}"]
        for idx, sec in enumerate(ir.sections[:5], start=2):
            pt = sec.key_points[0] if sec.key_points else sec.heading
            slide_captions.append(f"图{idx} {sanitize_xiaohongshu_text(sec.heading)}：{sanitize_xiaohongshu_text(pt)[:70]}")

        if llm_text:
            body_core = sanitize_xiaohongshu_text(llm_text)
            body_core = re.sub(r"(?:#[\w\u4e00-\u9fff]+\s*){3,}$", "", body_core).strip()
            body = f"{body_core[:780]}\n\n{hashtags_line}".strip()
        else:
            thesis_clean = sanitize_xiaohongshu_text(ir.core_thesis or ir.title)
            para_lines = [
                f"✨ 把「{(clean_base_title or '本期核心干货')[:18]}」浓缩成 {len(cards)} 张高密度知识图卡，建议先收藏慢慢看！",
                "",
                f"💡 一句话划重点：{thesis_clean}",
                "",
            ]
            for idx, sec in enumerate(ir.sections[:5]):
                em = emojis[(idx + 1) % len(emojis)]
                h_clean = sanitize_xiaohongshu_text(sec.heading)
                pt_clean = sanitize_xiaohongshu_text(sec.key_points[0] if sec.key_points else sec.narration_text)
                para_lines.append(f"{em} P{idx + 2} {h_clean}：{pt_clean[:68]}")
                para_lines.append("")

            para_lines.extend(
                [
                    "👇 你平时在实践中更关注哪一步？欢迎在评论区聊聊你的经验～",
                    "",
                    hashtags_line,
                ]
            )
            body = "\n".join(para_lines).strip()
            if len(body) > 980:
                body = body[: 970 - len(hashtags_line)].rstrip() + f"\n\n{hashtags_line}"

        return AdaptedArtifact(
            content_id=ir.id,
            platform=PlatformId.XIAOHONGSHU,
            modality=Modality.VISUAL_CARDS,
            title=title[:20],
            subtitle_or_hook=sanitize_xiaohongshu_text(ir.core_thesis)[:80],
            body_text=body,
            thread_items=slide_captions,
            tags=clean_tags[:10],
            assets=cards,
            connector_mode=_DEFAULT_CONNECTOR_MODES[PlatformId.XIAOHONGSHU],
            publish_status="ready",
            model_used=model_used,
            actual_cost_usd=cost,
        )

    # ------------------------------------------------------------------
    # Platform 3: Bilibili (B站 - 16:9 HD or 9:16 竖屏 + 看点 + 弹幕互动 + MP4)
    # ------------------------------------------------------------------

    async def _adapt_bilibili(
        self,
        ir: CanonicalContentIR,
        platform_dir: Path,
        video_tier: VideoTier,
        text_generator: TextGeneratorCallback | None,
        gemini_api_key: str | None,
        allow_live_media_api: bool,
        approved_high_cost: bool,
        short_vertical: bool = False,
        **_kwargs: object,
    ) -> AdaptedArtifact:
        video_res = await self.video_composer.compose_video(
            ir=ir,
            platform=PlatformId.BILIBILI,
            output_dir=platform_dir,
            tier=video_tier,
            short_vertical=short_vertical,
            approved_high_cost=approved_high_cost,
            allow_live_api=allow_live_media_api,
            gemini_api_key=gemini_api_key,
        )

        llm_text, model_used, cost = await self._maybe_generate_llm_text(
            text_generator,
            PlatformId.BILIBILI,
            "你是B站知识区百大UP主，标题有悬念感(<=80字)，包含【前5秒高能看点】、弹幕扣1/三连互动引导和章节空降坐标。",
            f"标题：{ir.title}\n主旨：{ir.core_thesis}\n章节：\n{video_res.chapters_text}",
        )

        raw_bili_title = (
            f"【竖屏速览】{ir.title}：一分钟看懂底层逻辑与核心抓手！"
            if short_vertical
            else f"【硬核拆解】{ir.title}：一文看懂底层逻辑与实战全流程！"
        )
        title = raw_bili_title[:80]
        thesis = strip_markdown_to_plain(ir.core_thesis) or ir.title
        hook = f"【前5秒高能看点】为什么大多数人在「{ir.title[:22]}」上频频踩坑？核心答案就在这一句：{thesis[:70]}"

        if llm_text:
            body = llm_text
            if "【前5秒高能看点】" not in body:
                body = f"{hook}\n\n{body}"
            if "扣个1" not in body and "三连" not in body:
                body += "\n\n🔥 觉得有用请在弹幕扣个1，长按点赞一键三连支持UP主持续更新！"
            if "00:00" not in body:
                body += f"\n\n⏱️ 视频空降章节：\n{video_res.chapters_text}"
        else:
            highlights = "\n".join(
                f"• {sec.heading}：{strip_markdown_to_plain(sec.key_points[0] if sec.key_points else sec.narration_text)}"
                for sec in ir.sections
            )
            body = "\n".join(
                [
                    hook,
                    "",
                    "🎬 本期视频核心拆解：",
                    highlights,
                    "",
                    "💬 弹幕互动时刻：看到这里觉得有用请在弹幕扣个1！你的每次点赞、投币、收藏一键三连都是我们打磨深度内容的最大动力！",
                    "",
                    "⏱️ 空降坐标（章节时间轴）：",
                    video_res.chapters_text,
                ]
            ).strip()

        return AdaptedArtifact(
            content_id=ir.id,
            platform=PlatformId.BILIBILI,
            modality=Modality.VIDEO_SHORT if short_vertical else Modality.VIDEO_LANDSCAPE,
            title=title,
            subtitle_or_hook=hook,
            body_text=body,
            show_notes=video_res.chapters_text,
            tags=ir.tags[:10],
            assets=video_res.assets,
            connector_mode=_DEFAULT_CONNECTOR_MODES[PlatformId.BILIBILI],
            publish_status="ready",
            model_used=f"{model_used}+{video_res.engine_used}",
            actual_cost_usd=cost,
        )

    # ------------------------------------------------------------------
    # Platform 4: X (Twitter Thread - <=240 hook + numbered <=275 items)
    # ------------------------------------------------------------------

    async def _adapt_x(
        self,
        ir: CanonicalContentIR,
        platform_dir: Path,
        text_generator: TextGeneratorCallback | None,
        **_kwargs: object,
    ) -> AdaptedArtifact:
        cover = await asyncio.to_thread(
            self.visual_renderer.render_platform_cover, ir, PlatformId.X, platform_dir
        )
        llm_text, model_used, cost = await self._maybe_generate_llm_text(
            text_generator,
            PlatformId.X,
            "Write a punchy X/Twitter thread. Lead hook <= 220 chars, followed by concise high-signal insights.",
            f"Title: {ir.title}\nCore Thesis: {ir.core_thesis}\nSections: {[s.heading for s in ir.sections]}",
        )

        thesis = strip_markdown_to_plain(ir.core_thesis) or ir.title
        lead_hook = f"{ir.title} — {thesis} 🧵👇"
        if len(lead_hook) > 228:
            lead_hook = lead_hook[:227].rstrip() + "…"

        if llm_text:
            raw_segments = [ln.strip() for ln in re.split(r"\n{2,}", llm_text) if ln.strip()]
            first_seg = re.sub(r"^\d+/\d+\s*", "", raw_segments[0]) if raw_segments else lead_hook
            rest_segs = [re.sub(r"^\d+/\d+\s*", "", s) for s in raw_segments[1:]]
            if not rest_segs:
                rest_segs = [
                    f"{sec.heading}: {strip_markdown_to_plain(sec.key_points[0] if sec.key_points else sec.narration_text)}"
                    for sec in ir.sections
                ]
            thread_items = chunk_x_thread(first_seg[:228], rest_segs, ir.tags[:3])
        else:
            segments: list[str] = []
            for sec in ir.sections:
                pts = " | ".join(strip_markdown_to_plain(p) for p in sec.key_points[:2]) or strip_markdown_to_plain(
                    sec.narration_text
                )
                segments.append(f"【{sec.heading}】{pts}")
            segments.append(f"TL;DR: {thesis} — Which step are you building next? Reply below!")
            thread_items = chunk_x_thread(lead_hook, segments, ir.tags[:3])

        short_title = ir.title if len(ir.title) <= 80 else ir.title[:79] + "…"
        return AdaptedArtifact(
            content_id=ir.id,
            platform=PlatformId.X,
            modality=Modality.MICRO_POST_THREAD,
            title=short_title,
            subtitle_or_hook=thread_items[0][:240],
            body_text=thread_items[0],
            thread_items=thread_items,
            tags=ir.tags[:4],
            assets=[cover],
            connector_mode=_DEFAULT_CONNECTOR_MODES[PlatformId.X],
            publish_status="ready",
            model_used=model_used,
            actual_cost_usd=cost,
        )

    # ------------------------------------------------------------------
    # Platform 5: CSDN ([TOC] + Tech Summary + Code Blocks + <=5 Tags)
    # ------------------------------------------------------------------

    async def _adapt_csdn(
        self,
        ir: CanonicalContentIR,
        platform_dir: Path,
        text_generator: TextGeneratorCallback | None,
        **_kwargs: object,
    ) -> AdaptedArtifact:
        cover = await asyncio.to_thread(
            self.visual_renderer.render_platform_cover, ir, PlatformId.CSDN, platform_dir
        )
        llm_text, model_used, cost = await self._maybe_generate_llm_text(
            text_generator,
            PlatformId.CSDN,
            "你是CSDN技术博客专家。文章顶部必须带[TOC]目录与技术摘要，完整保留代码块，层次清晰，标签不超过5个。",
            f"标题：{ir.title}\n摘要：{ir.core_thesis}\n原文：\n{ir.raw_text[:4500]}",
        )

        title = ir.title if len(ir.title) <= 80 else ir.title[:79] + "…"
        thesis = strip_markdown_to_plain(ir.core_thesis) or ir.title

        existing_snippets = [s.code_snippet for s in ir.sections if s.code_snippet]
        synthesized_arch_block = (
            "```python\n"
            "# Architecture workflow pipeline reference\n"
            "pipeline_stages = [\n"
            + "".join(f'    "{idx + 1}. {sec.heading}",\n' for idx, sec in enumerate(ir.sections))
            + "]\n"
            "for stage in pipeline_stages:\n"
            '    print(f"[EXECUTING] {stage}")\n'
            "```"
        )

        if llm_text:
            body = llm_text
            if not body.lstrip().startswith("[TOC]"):
                body = f"[TOC]\n\n> **技术摘要**：{thesis}\n\n{body}"
            if not _FENCED_CODE_DETECT_RE.search(body):
                if existing_snippets:
                    body += f"\n\n## 核心代码实现\n\n```python\n{existing_snippets[0]}\n```"
                else:
                    body += f"\n\n## 参考架构流水线示例\n\n{synthesized_arch_block}"
        else:
            lines = [
                "[TOC]",
                "",
                f"> **技术摘要**：{thesis}",
                "",
            ]
            has_any_fenced = False
            for idx, sec in enumerate(ir.sections, start=1):
                lines.append(f"## {idx}. {sec.heading}")
                lines.append("")
                if sec.body_markdown:
                    lines.append(sec.body_markdown)
                    if _FENCED_CODE_DETECT_RE.search(sec.body_markdown):
                        has_any_fenced = True
                else:
                    lines.extend(f"- {pt}" for pt in sec.key_points)
                if sec.code_snippet and not _FENCED_CODE_DETECT_RE.search(sec.body_markdown):
                    lines.extend(["", "```python", sec.code_snippet, "```"])
                    has_any_fenced = True
                lines.append("")

            if not has_any_fenced:
                lines.extend(
                    [
                        f"## {len(ir.sections) + 1}. 核心架构流水线参考实现",
                        "",
                        synthesized_arch_block,
                        "",
                    ]
                )

            lines.extend(
                [
                    "## 总结与工程实践建议",
                    "",
                    f"- **核心原则**：{thesis}",
                    "- **落地路径**：建议先从最小闭环模块切入，配合自动化单测与指标监控逐步演进。",
                ]
            )
            body = "\n".join(lines).strip()

        tech_tags = ir.tags[:5] if ir.tags else ["架构设计", "工程实践", "Python"]
        return AdaptedArtifact(
            content_id=ir.id,
            platform=PlatformId.CSDN,
            modality=Modality.ARTICLE_MARKDOWN,
            title=title,
            subtitle_or_hook=thesis[:120],
            body_text=body,
            tags=tech_tags[:5],
            assets=[cover],
            connector_mode=_DEFAULT_CONNECTOR_MODES[PlatformId.CSDN],
            publish_status="ready",
            model_used=model_used,
            actual_cost_usd=cost,
        )

    # ------------------------------------------------------------------
    # Platform 6: WeChat Official Account (<=64 title + Rich HTML + 2.35:1)
    # ------------------------------------------------------------------

    async def _adapt_wechat_mp(
        self,
        ir: CanonicalContentIR,
        platform_dir: Path,
        text_generator: TextGeneratorCallback | None,
        **_kwargs: object,
    ) -> AdaptedArtifact:
        cover = await asyncio.to_thread(
            self.visual_renderer.render_platform_cover, ir, PlatformId.WECHAT_MP, platform_dir
        )
        llm_text, model_used, cost = await self._maybe_generate_llm_text(
            text_generator,
            PlatformId.WECHAT_MP,
            "你是微信公众号主编。标题不超过64字，文风温润有深度，段落呼吸感强，外部链接统一转为文末脚注引用。",
            f"标题：{ir.title}\n导读：{ir.core_thesis}\n原文：\n{ir.raw_text[:4500]}",
        )

        clean_title_base = strip_raw_urls(ir.title) or "精选长文导读"
        title = clean_title_base if len(clean_title_base) <= 64 else clean_title_base[:63] + "…"
        markdown_for_html = llm_text if llm_text else None
        rendered_html = self.visual_renderer.compile_wechat_html(ir, adapted_body=markdown_for_html)

        html_file = platform_dir / "wechat_article.html"
        html_file.write_text(rendered_html, encoding="utf-8")

        if llm_text:
            clean_prose = strip_raw_urls(llm_text)
        else:
            prose_parts = [f"导读：{strip_raw_urls(ir.core_thesis or ir.title)}", ""]
            for sec in ir.sections:
                prose_parts.append(f"## {strip_raw_urls(sec.heading)}")
                prose_parts.append("")
                prose_parts.append(strip_raw_urls(sec.body_markdown or "\n".join(sec.key_points)))
                prose_parts.append("")
            clean_prose = "\n".join(prose_parts).strip()

        return AdaptedArtifact(
            content_id=ir.id,
            platform=PlatformId.WECHAT_MP,
            modality=Modality.RICH_HTML,
            title=title,
            subtitle_or_hook=strip_raw_urls(ir.core_thesis)[:110],
            body_text=clean_prose,
            rendered_html=rendered_html,
            tags=ir.tags[:5],
            assets=[cover],
            connector_mode=_DEFAULT_CONNECTOR_MODES[PlatformId.WECHAT_MP],
            publish_status="ready",
            model_used=model_used,
            actual_cost_usd=cost,
        )

    # ------------------------------------------------------------------
    # Platform 7: Xiaoyuzhou Podcast (小宇宙 - Script + WAV + 00:00 Notes + 1:1)
    # ------------------------------------------------------------------

    async def _adapt_xiaoyuzhou(
        self,
        ir: CanonicalContentIR,
        platform_dir: Path,
        text_generator: TextGeneratorCallback | None,
        gemini_api_key: str | None,
        allow_live_media_api: bool,
        **_kwargs: object,
    ) -> AdaptedArtifact:
        cover = await asyncio.to_thread(
            self.visual_renderer.render_platform_cover, ir, PlatformId.XIAOYUZHOU, platform_dir
        )
        script, show_notes = self.audio_synthesizer.build_podcast_script_and_shownotes(
            ir, dialogue_mode=True
        )

        llm_script, model_used, cost = await self._maybe_generate_llm_text(
            text_generator,
            PlatformId.XIAOYUZHOU,
            "你是小宇宙热门科技人文播客制作人，请编写主播林深与搭档知秋的自然对话播客逐字稿。",
            f"主题：{ir.title}\n核心观点：{ir.core_thesis}\n参考大纲：\n{show_notes}",
        )
        final_script = llm_script if llm_script else script

        wav_path = platform_dir / "xiaoyuzhou_episode.wav"
        audio_asset, audio_engine = await self.audio_synthesizer.synthesize_audio(
            narration_text=final_script,
            output_path=wav_path,
            gemini_api_key=gemini_api_key,
            allow_live_api=allow_live_media_api,
        )

        ep_title = f"Vol.01｜聊聊{ir.title}"
        if len(ep_title) > 60:
            ep_title = ep_title[:59] + "…"

        return AdaptedArtifact(
            content_id=ir.id,
            platform=PlatformId.XIAOYUZHOU,
            modality=Modality.AUDIO_PODCAST,
            title=ep_title,
            subtitle_or_hook=strip_markdown_to_plain(ir.core_thesis)[:120],
            body_text=final_script,
            show_notes=show_notes,
            tags=ir.tags[:6],
            assets=[cover, audio_asset],
            connector_mode=_DEFAULT_CONNECTOR_MODES[PlatformId.XIAOYUZHOU],
            publish_status="ready",
            model_used=f"{model_used}+{audio_engine}",
            actual_cost_usd=cost,
        )

    # ------------------------------------------------------------------
    # Platform 8: YouTube (16:9 HD or 9:16 Shorts + 00:00 Chapters + MP4)
    # ------------------------------------------------------------------

    async def _adapt_youtube(
        self,
        ir: CanonicalContentIR,
        platform_dir: Path,
        video_tier: VideoTier,
        text_generator: TextGeneratorCallback | None,
        gemini_api_key: str | None,
        allow_live_media_api: bool,
        approved_high_cost: bool,
        short_vertical: bool = False,
        **_kwargs: object,
    ) -> AdaptedArtifact:
        video_res = await self.video_composer.compose_video(
            ir=ir,
            platform=PlatformId.YOUTUBE,
            output_dir=platform_dir,
            tier=video_tier,
            short_vertical=short_vertical,
            approved_high_cost=approved_high_cost,
            allow_live_api=allow_live_media_api,
            gemini_api_key=gemini_api_key,
        )

        llm_text, model_used, cost = await self._maybe_generate_llm_text(
            text_generator,
            PlatformId.YOUTUBE,
            "You are a YouTube tech creator. Write an SEO-optimized bilingual description with 00:00 Chapters.",
            f"Title: {ir.title}\nThesis: {ir.core_thesis}\nChapters:\n{video_res.chapters_text}",
        )

        top_en_tag = next((t for t in ir.tags if re.match(r"^[A-Za-z0-9.+-]+$", t)), "Deep Dive")
        if short_vertical:
            base_yt = f"{ir.title} | {top_en_tag}"
            if len(base_yt) > 87:
                base_yt = base_yt[:86] + "…"
            yt_title = f"{base_yt} #Shorts"
        else:
            yt_title = f"{ir.title} | {top_en_tag} Complete Guide"
            if len(yt_title) > 96:
                yt_title = yt_title[:95] + "…"

        thesis = strip_markdown_to_plain(ir.core_thesis) or ir.title
        cleaned_tags = [re.sub(r"\s+", "", t) for t in ir.tags[:5]]
        tag_tokens = [f"#{tag}" for tag in cleaned_tags if tag]
        if short_vertical and "#Shorts" not in tag_tokens:
            tag_tokens.insert(0, "#Shorts")
        hashtags = " ".join(tag_tokens)

        if llm_text:
            description = llm_text
            if "00:00" not in description:
                description = f"{description}\n\nChapters:\n{video_res.chapters_text}"
        else:
            key_bullets = "\n".join(
                f"- {sec.heading}: {strip_markdown_to_plain(sec.key_points[0] if sec.key_points else sec.narration_text)}"
                for sec in ir.sections
            )
            description = "\n".join(
                [
                    f"In this {'YouTube Short' if short_vertical else 'deep-dive video'}, we break down {ir.title}.",
                    f"Core Insight: {thesis}",
                    "",
                    "📌 Key Takeaways:",
                    key_bullets,
                    "",
                    "⏱️ Chapters:",
                    video_res.chapters_text,
                    "",
                    "🔔 Subscribe for more architectural breakdowns and creator workflows!",
                    hashtags,
                ]
            ).strip()

        return AdaptedArtifact(
            content_id=ir.id,
            platform=PlatformId.YOUTUBE,
            modality=Modality.VIDEO_SHORT if short_vertical else Modality.VIDEO_LANDSCAPE,
            title=yt_title,
            subtitle_or_hook=thesis[:140],
            body_text=description,
            show_notes=video_res.chapters_text,
            tags=ir.tags[:10],
            assets=video_res.assets,
            connector_mode=_DEFAULT_CONNECTOR_MODES[PlatformId.YOUTUBE],
            publish_status="ready",
            model_used=f"{model_used}+{video_res.engine_used}",
            actual_cost_usd=cost,
        )
