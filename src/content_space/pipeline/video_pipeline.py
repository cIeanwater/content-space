"""Three-Tier Cost-Controlled Video Synthesis Engine for Bilibili & YouTube (16:9 & 9:16).

Tiers:
- ``L0_SCRIPT_BUNDLE``: Platform cover PNG + storyboard Markdown/JSON + timestamped ``00:00`` chapters.
- ``L1_MOTION_SLIDES``: Pillow-rendered 1280x720 (16:9) or 720x1280 (9:16 Portrait/Shorts) cinematic
  slides with optional user ``source_assets`` visual panels, burned-in subtitle bar & progress bar +
  synthesized WAV voiceover -> encoded via ``imageio_ffmpeg`` into an H.264 + AAC ``.mp4`` video file.
- ``L2_GENERATIVE_AI``: Strict cost-gate enforcement (raises ``PermissionError`` unless
  ``approved_high_cost=True``), calling ``gemini-omni-1.2-flash`` via ``google.genai`` Interactions API
  when live API is enabled and falling back gracefully to L1 MP4 when offline/sandboxed.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

import imageio_ffmpeg
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from content_space.contracts import (
    CanonicalContentIR,
    ContentSection,
    MediaAsset,
    Modality,
    PlatformId,
    VideoTier,
)
from content_space.pipeline.audio_pipeline import (
    PodcastAudioSynthesizer,
    _redact_secrets,
    format_mmss,
)
from content_space.pipeline.ir_parser import strip_markdown_to_plain
from content_space.pipeline.visual_renderer import (
    ASSET_PREVIEW_MAX_BYTES,
    VIDEO_PLAYER_MIN_SAFE_PX,
    VIDEO_PLAYER_SAFE_ZONE_RATIO,
    VisualCardRenderer,
    clean_cjk_punctuation,
    encode_preview_data_url,
    measure_text_width,
    normalize_editorial_caption,
    normalize_editorial_hook,
    wrap_mixed_text,
)


def dedupe_slide_narration_subtitle(narration: str, section_heading: str = "") -> str:
    """Eliminate back-to-back section heading repetition in burned-in video slide subtitles."""
    s = clean_cjk_punctuation(strip_markdown_to_plain(narration or "")).strip()
    if not s:
        return ""

    # 1. Collapse any back-to-back quoted heading + bare heading repeat: 「X」。X：... -> 「X」：...
    s = re.sub(
        r"([「『“\"【]([^」』”\"】]{2,42})[」』”\"】])[。！？!?，,；;\s]+\2\s*[:：，,—\-]?\s*",
        r"\1：",
        s,
    )

    clean_h = clean_cjk_punctuation(
        strip_markdown_to_plain(section_heading or ""),
        strip_trailing_weak=True,
    ).strip()
    if clean_h and len(clean_h) >= 2:
        esc_h = re.escape(clean_h)
        # Collapse back-to-back repeats of section_heading even without quotes
        s = re.sub(
            rf"([「『“\"【]?{esc_h}[」』”\"】]?)[。！？!?，,；;\s]+[「『“\"【]?{esc_h}[」』”\"】]?\s*[:：，,—\-]?\s*",
            r"\1：",
            s,
        )
        # On a slide where section_heading is already prominently rendered above, strip redundant
        # boilerplate intro ("首先，我们来看「X」：...") if followed by a substantive spoken clause.
        intro_pat = re.compile(
            rf"^(?:首先|接下来|下面|然后|最后|第一|第二|第三|此外|另外)[，,\s]*"
            rf"(?:我们)?(?:先|一起)?(?:来)?(?:看看?|聊聊|聚焦|拆解|进入|探讨|总结|说说)"
            rf"\s*[「『“\"【]?{esc_h}[」』”\"】]?\s*[。：:，,；;\s]+(.{{8,}})$"
        )
        m_intro = intro_pat.match(s)
        if m_intro:
            s = m_intro.group(1).strip()

        # Also strip leading verbatim "Heading：" prefix when substantive subtitle body follows
        lead_pat = re.compile(rf"^[「『“\"【]?{esc_h}[」』”\"】]?\s*[:：—\-]+\s*(.{{8,}})$")
        m_lead = lead_pat.match(s)
        if m_lead:
            s = m_lead.group(1).strip()

    return clean_cjk_punctuation(s)


class VideoCompositionResult(BaseModel):
    """Structured output bundle returned by ``TieredVideoComposer.compose_video``."""

    tier: VideoTier
    platform: PlatformId
    width: int
    height: int
    cover_asset: MediaAsset
    video_asset: MediaAsset | None = None
    audio_asset: MediaAsset | None = None
    storyboard_asset: MediaAsset
    assets: list[MediaAsset] = Field(default_factory=list)
    chapters_text: str = ""
    storyboard_markdown: str = ""
    engine_used: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class TieredVideoComposer:
    """Cost-aware 3-tier video composer producing L0 storyboards, L1 H.264 MP4s, and L2 Omni Flash videos."""

    OMNI_VIDEO_MODEL: str = "gemini-omni-1.2-flash"

    def __init__(
        self,
        renderer: VisualCardRenderer | None = None,
        audio_synth: PodcastAudioSynthesizer | None = None,
    ) -> None:
        self.renderer = renderer or VisualCardRenderer()
        self.audio_synth = audio_synth or PodcastAudioSynthesizer()

    async def compose_video(
        self,
        ir: CanonicalContentIR,
        platform: PlatformId = PlatformId.BILIBILI,
        output_dir: Path | str = "video_out",
        tier: VideoTier = VideoTier.L1_MOTION_SLIDES,
        short_vertical: bool = False,
        approved_high_cost: bool = False,
        allow_live_api: bool = False,
        gemini_api_key: str | None = None,
        voiceover_asset: MediaAsset | None = None,
        fallback_on_unapproved: bool = False,
        video_aspect_ratio: str | None = None,
    ) -> VideoCompositionResult:
        """Compose video package according to ``VideoTier``, orientation (16:9 or 9:16), and cost gate."""
        if video_aspect_ratio:
            ratio_norm = video_aspect_ratio.strip().lower()
            if ratio_norm in {"9:16", "vertical", "portrait", "short", "shorts"}:
                short_vertical = True
            elif ratio_norm == "auto" and ir.source_modality == Modality.VIDEO_SHORT:
                short_vertical = True

        unapproved_fallback_note = ""
        effective_tier = tier
        if tier == VideoTier.L2_GENERATIVE_AI and not approved_high_cost:
            if not fallback_on_unapproved:
                raise PermissionError(
                    "L2 Generative AI Video requires explicit cost gate approval (approved_high_cost=True)."
                )
            effective_tier = VideoTier.L1_MOTION_SLIDES
            unapproved_fallback_note = "Unapproved L2 request downgraded to L1_MOTION_SLIDES."

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        width, height = (720, 1280) if short_vertical else (1280, 720)

        # 1. Cover image (16:9 thumbnail or 9:16 short cover)
        if short_vertical:
            cover_asset = self._render_vertical_short_cover(ir, platform, out_path)
        else:
            cover_asset = self.renderer.render_platform_cover(ir, platform, out_path)

        # 2. Chapters & Storyboard bundle (used across L0, L1, and L2)
        chapters_text, storyboard_md, storyboard_json = self.build_storyboard_and_chapters(ir, platform)
        sb_md_file = out_path / f"{platform.value}_storyboard.md"
        sb_json_file = out_path / f"{platform.value}_storyboard.json"
        sb_md_file.write_text(storyboard_md, encoding="utf-8")
        sb_json_file.write_text(json.dumps(storyboard_json, ensure_ascii=False, indent=2), encoding="utf-8")

        storyboard_asset = MediaAsset(
            kind="html",
            path=str(sb_md_file),
            mime_type="text/markdown",
            caption=f"{platform.value} Video Storyboard & Voiceover Script",
            metadata={"json_path": str(sb_json_file), "tier": effective_tier.value},
        )

        # L0: Return immediately without video encoding
        if effective_tier == VideoTier.L0_SCRIPT_BUNDLE:
            return VideoCompositionResult(
                tier=VideoTier.L0_SCRIPT_BUNDLE,
                platform=platform,
                width=width,
                height=height,
                cover_asset=cover_asset,
                video_asset=None,
                audio_asset=None,
                storyboard_asset=storyboard_asset,
                assets=[cover_asset, storyboard_asset],
                chapters_text=chapters_text,
                storyboard_markdown=storyboard_md,
                engine_used="l0_storyboard_generator",
            )

        # L2: Attempt Live Gemini Omni 1.2 Flash generation when approved & live API enabled
        l2_fallback_note = unapproved_fallback_note
        if effective_tier == VideoTier.L2_GENERATIVE_AI:
            if allow_live_api and gemini_api_key and gemini_api_key.strip():
                mp4_file = out_path / f"{platform.value}_omni_l2.mp4"
                try:
                    video_asset = await asyncio.to_thread(
                        self._call_live_omni_flash_video,
                        ir=ir,
                        output_mp4=mp4_file,
                        short_vertical=short_vertical,
                        api_key=gemini_api_key.strip(),
                        fallback_preview_url=cover_asset.metadata.get("preview_data_url"),
                    )
                    return VideoCompositionResult(
                        tier=VideoTier.L2_GENERATIVE_AI,
                        platform=platform,
                        width=width,
                        height=height,
                        cover_asset=cover_asset,
                        video_asset=video_asset,
                        audio_asset=None,
                        storyboard_asset=storyboard_asset,
                        assets=[cover_asset, video_asset, storyboard_asset],
                        chapters_text=chapters_text,
                        storyboard_markdown=storyboard_md,
                        engine_used=self.OMNI_VIDEO_MODEL,
                    )
                except Exception as exc:
                    l2_fallback_note = (
                        f"Live {self.OMNI_VIDEO_MODEL} unavailable ({_redact_secrets(str(exc), gemini_api_key)}); "
                        "fell back to L1 motion-slides H.264 MP4."
                    )
            else:
                l2_fallback_note = (
                    "Offline/sandbox mode (allow_live_api=False or no API key); "
                    "synthesized via L1 motion-slides H.264 MP4 fallback."
                )

        # L1 (or L2 offline fallback): Render slide PNGs + WAV voiceover + encode H.264/AAC MP4 via ffmpeg
        sections_for_narration = list(ir.sections) or [
            ContentSection(heading=ir.title, key_points=[ir.core_thesis or ir.title], narration_text=ir.title)
        ]
        narration_full = " ".join(
            strip_markdown_to_plain(sec.narration_text or sec.body_markdown or sec.heading)
            for sec in sections_for_narration
        )
        if voiceover_asset is not None and Path(voiceover_asset.path).exists():
            audio_asset = voiceover_asset
            audio_engine = str(voiceover_asset.metadata.get("engine", "provided_wav"))
        else:
            wav_path = out_path / f"{platform.value}_voiceover.wav"
            audio_asset, audio_engine = await self.audio_synth.synthesize_audio(
                narration_text=narration_full,
                output_path=wav_path,
                gemini_api_key=gemini_api_key,
                allow_live_api=allow_live_api,
            )

        slides_dir = out_path / f"{platform.value}_slides"
        valid_user_imgs = self.renderer.resolve_valid_user_images(ir)
        source_image_used = bool(valid_user_imgs)

        # Ensure enough slide scenes to showcase all uploaded images when user supplies more images than sections
        slide_ir = ir
        if len(valid_user_imgs) > len(sections_for_narration):
            expanded_sections = list(sections_for_narration)
            for extra_idx in range(len(sections_for_narration), len(valid_user_imgs)):
                extra_asset = valid_user_imgs[extra_idx]
                base_sec = sections_for_narration[extra_idx % len(sections_for_narration)]
                clean_extra_cap = normalize_editorial_caption(extra_asset.caption)
                extra_heading = clean_cjk_punctuation(
                    clean_extra_cap or f"{base_sec.heading} · 视觉画面 {extra_idx + 1}",
                    strip_trailing_weak=True,
                )
                expanded_sections.append(
                    base_sec.model_copy(update={"heading": extra_heading or base_sec.heading})
                )
            slide_ir = ir.model_copy(update={"sections": expanded_sections})
            sections_for_narration = expanded_sections

        slide_paths = await asyncio.to_thread(
            self.render_slide_frames,
            ir=slide_ir,
            platform=platform,
            slides_dir=slides_dir,
            width=width,
            height=height,
        )

        mp4_filename = (
            f"{platform.value}_l2_fallback_motion.mp4"
            if tier == VideoTier.L2_GENERATIVE_AI
            else f"{platform.value}_motion_slides.mp4"
        )
        mp4_path = out_path / mp4_filename
        total_audio_sec = float(audio_asset.duration_seconds or 5.0)
        section_weights = [max(2.0, float(sec.estimated_seconds or 5.0)) for sec in sections_for_narration]

        await asyncio.to_thread(
            self.encode_motion_slides_mp4,
            slide_paths=slide_paths,
            section_weights=section_weights,
            audio_path=Path(audio_asset.path),
            total_audio_seconds=total_audio_sec,
            output_mp4=mp4_path,
        )

        # Re-align chapter timestamps proportionally to actual encoded MP4 / voiceover duration
        chapters_text, storyboard_md, storyboard_json = self.build_storyboard_and_chapters(
            slide_ir,
            platform,
            target_total_seconds=total_audio_sec,
        )
        sb_md_file.write_text(storyboard_md, encoding="utf-8")
        sb_json_file.write_text(json.dumps(storyboard_json, ensure_ascii=False, indent=2), encoding="utf-8")

        # Build compact JPEG base64 poster preview from rendered Slide 01 for MCP App live preview
        poster_data_url = cover_asset.metadata.get("preview_data_url", "")
        if slide_paths and slide_paths[0].is_file():
            try:
                with Image.open(slide_paths[0]) as slide0_im:
                    poster_data_url = encode_preview_data_url(slide0_im, max_bytes=ASSET_PREVIEW_MAX_BYTES)
            except Exception:
                pass

        video_meta: dict[str, Any] = {
            "tier": effective_tier.value,
            "requested_tier": tier.value,
            "encoded_via": "imageio_ffmpeg_libx264_aac",
            "audio_engine": audio_engine,
            "slide_count": len(slide_paths),
            "aspect_ratio": "9:16" if short_vertical else "16:9",
            "source_image_used": source_image_used,
            "distributed_image_count": len(valid_user_imgs),
            "safe_zone_bottom_px": max(
                VIDEO_PLAYER_MIN_SAFE_PX,
                int(round(height * VIDEO_PLAYER_SAFE_ZONE_RATIO)),
            ),
            "preview_data_url": poster_data_url,
        }
        if l2_fallback_note:
            video_meta["l2_fallback_note"] = l2_fallback_note

        video_asset = MediaAsset(
            kind="video",
            path=str(mp4_path),
            mime_type="video/mp4",
            width=width,
            height=height,
            duration_seconds=round(total_audio_sec, 2),
            caption=f"{platform.value} {'9:16 Short' if short_vertical else '16:9 HD'} Video ({ir.title})",
            metadata=video_meta,
        )

        return VideoCompositionResult(
            tier=effective_tier,
            platform=platform,
            width=width,
            height=height,
            cover_asset=cover_asset,
            video_asset=video_asset,
            audio_asset=audio_asset,
            storyboard_asset=storyboard_asset,
            assets=[cover_asset, video_asset, audio_asset, storyboard_asset],
            chapters_text=chapters_text,
            storyboard_markdown=storyboard_md,
            engine_used="ffmpeg-libx264-motion-slides",
            metadata=video_meta,
        )

    def build_storyboard_and_chapters(
        self,
        ir: CanonicalContentIR,
        platform: PlatformId,
        target_total_seconds: float | None = None,
    ) -> tuple[str, str, dict[str, Any]]:
        """Generate ``00:00`` timestamped chapters plus detailed storyboard Markdown & JSON."""
        sections = list(ir.sections) or [
            ContentSection(
                heading=ir.title,
                key_points=[ir.core_thesis or ir.title],
                narration_text=ir.core_thesis or ir.title,
            )
        ]
        raw_durations = [max(2.0, float(sec.estimated_seconds or 8.0)) for sec in sections]
        raw_sum = sum(raw_durations) or float(len(sections))

        if target_total_seconds is not None and target_total_seconds > 0:
            actual_total = max(2.4, float(target_total_seconds))
            scaled_durs = [actual_total * (d / raw_sum) for d in raw_durations]
        else:
            actual_total = raw_sum
            scaled_durs = [max(4.0, d) for d in raw_durations]

        # Compute strictly ascending integer chapter start timestamps bounded inside actual_total
        count = len(sections)
        start_secs: list[int] = [0]
        cum = 0.0
        max_last_sec = max(count - 1, int(math.floor(actual_total)) - 1)
        for idx in range(1, count):
            cum += scaled_durs[idx - 1]
            cand = int(round(cum))
            prev = start_secs[-1]
            remaining_slots = count - 1 - idx
            upper_for_slot = max(prev + 1, max_last_sec - remaining_slots)
            start_secs.append(min(max(prev + 1, cand), upper_for_slot))

        clean_thesis = normalize_editorial_hook(ir.core_thesis or ir.title)
        chapters: list[str] = []
        scenes_json: list[dict[str, Any]] = []
        md_lines = [
            f"# {ir.title} —— 视频分镜脚本 ({platform.value.upper()})",
            "",
            f"> **核心主旨**：{clean_thesis}",
            "",
        ]

        for idx, (sec, ts_sec, dur) in enumerate(zip(sections, start_secs, scaled_durs), start=1):
            ts = format_mmss(float(ts_sec))
            clean_h = clean_cjk_punctuation(sec.heading, strip_trailing_weak=True) or ir.title
            chapters.append(f"{ts} {clean_h}")
            narration = dedupe_slide_narration_subtitle(
                sec.narration_text or sec.body_markdown or clean_h,
                clean_h,
            ) or clean_h

            scenes_json.append(
                {
                    "scene_index": idx,
                    "timestamp": ts,
                    "duration_seconds": round(dur, 1),
                    "heading": clean_h,
                    "key_points": sec.key_points,
                    "narration_text": narration,
                    "visual_prompt": sec.visual_prompt,
                }
            )
            md_lines.extend(
                [
                    f"## 场景 {idx:02d} [{ts}] {clean_h}（约 {max(1.0, dur):.1f}s）",
                    f"- **画面提示词 (B-Roll Prompt)**：{sec.visual_prompt}",
                    f"- **核心字幕要点**：{' / '.join(sec.key_points[:3])}",
                    f"- **口播台词**：{narration}",
                    "",
                ]
            )

        chapters_text = "\n".join(chapters)
        storyboard_payload = {
            "content_id": ir.id,
            "title": ir.title,
            "platform": platform.value,
            "total_estimated_seconds": round(actual_total, 1),
            "chapters": chapters,
            "scenes": scenes_json,
        }
        return chapters_text, "\n".join(md_lines).strip(), storyboard_payload

    def render_slide_frames(
        self,
        ir: CanonicalContentIR,
        platform: PlatformId,
        slides_dir: Path,
        width: int = 1280,
        height: int = 720,
    ) -> list[Path]:
        """Render cinematic 16:9 or 9:16 slide PNG frames respecting the 14% bottom player safe zone."""
        slides_dir.mkdir(parents=True, exist_ok=True)
        accent = "#FB7299" if platform == PlatformId.BILIBILI else "#FF3B30"
        accent_rgb = (251, 114, 153) if platform == PlatformId.BILIBILI else (255, 59, 48)
        sections = list(ir.sections) or [
            ContentSection(heading=ir.title, key_points=[ir.core_thesis or ir.title], narration_text=ir.title)
        ]
        total = len(sections)
        is_portrait = height > width

        # Distribute multiple user-uploaded images cleanly across consecutive video slides
        valid_user_images = self.renderer.resolve_valid_user_images(ir)
        cover_user_asset, section_user_images = self.renderer.resolve_user_images(ir)
        explicit_sec_map: dict[int, MediaAsset] = {}
        for asset in valid_user_images:
            sec_idx = asset.metadata.get("section_index")
            if isinstance(sec_idx, int) and sec_idx >= 0 and sec_idx not in explicit_sec_map:
                explicit_sec_map[sec_idx] = asset

        # Strict 14.5% (>=104px on 720p, >=186px on 1280p) bottom safe zone for HTML5 <video controls> scrubber
        safe_bottom_px = max(VIDEO_PLAYER_MIN_SAFE_PX, int(round(height * VIDEO_PLAYER_SAFE_ZONE_RATIO)))
        safe_y_max = height - safe_bottom_px

        clean_doc_title = clean_cjk_punctuation(ir.title, strip_trailing_weak=True)
        slide_paths: list[Path] = []

        for idx, sec in enumerate(sections, start=1):
            base = Image.new("RGBA", (width, height), (13, 17, 26, 255))
            overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            odraw = ImageDraw.Draw(overlay)

            odraw.ellipse(
                (int(width * 0.65), -int(height * 0.25), int(width * 1.15), int(height * 0.45)),
                fill=(*accent_rgb, 34),
            )
            odraw.ellipse(
                (-int(width * 0.18), int(height * 0.42), int(width * 0.35), int(height * 0.92)),
                fill=(56, 189, 248, 24),
            )

            pad_x = 56 if is_portrait else 80
            top_y = 46 if is_portrait else 36

            sub_bar_h = 148 if is_portrait else 104
            sub_bar_bottom = safe_y_max - 6
            sub_bar_top = sub_bar_bottom - sub_bar_h
            odraw.rounded_rectangle(
                (pad_x - 16, sub_bar_top, width - pad_x + 16, sub_bar_bottom),
                radius=18,
                fill=(7, 10, 17, 222),
                outline=(255, 255, 255, 38),
                width=2,
            )

            composed = Image.alpha_composite(base, overlay).convert("RGB")
            draw = ImageDraw.Draw(composed)

            # Top edge progress rail (keeps bottom 14% completely clear for <video controls>!)
            draw.rectangle((0, 0, width, 8), fill="#1E293B")
            prog_w = int(width * (idx / float(total)))
            draw.rectangle((0, 0, max(18, prog_w), 8), fill=accent)

            # Header bar: Scene badge + document title
            font_meta = self.renderer.get_font(22 if is_portrait else 20, bold=True)
            scene_badge = f"SCENE {idx:02d} / {total:02d}"
            sb_w = int(measure_text_width(draw, scene_badge, font_meta)) + 34
            draw.rounded_rectangle((pad_x, top_y, pad_x + sb_w, top_y + 38), radius=10, fill=accent)
            draw.text((pad_x + 17, top_y + 6), scene_badge, fill="#FFFFFF", font=font_meta)

            font_doc = self.renderer.get_font(19, bold=False)
            doc_short = clean_doc_title if len(clean_doc_title) <= 28 else clean_doc_title[:27] + "…"
            dw = measure_text_width(draw, doc_short, font_doc)
            if not is_portrait:
                draw.text((width - pad_x - dw, top_y + 8), doc_short, fill="#94A3B8", font=font_doc)

            if len(valid_user_images) >= 2:
                sec_asset = explicit_sec_map.get(idx - 1) or valid_user_images[(idx - 1) % len(valid_user_images)]
            else:
                sec_asset = section_user_images.get(idx - 1) or (cover_user_asset if idx == 1 else None)

            content_max_w = width - pad_x * 2

            # Landscape 16:9 optional right-hand framed visual panel (strictly above sub_bar_top)
            landscape_photo: Image.Image | None = None
            if not is_portrait and sec_asset is not None:
                py_box = top_y + 56
                pw_box = 412
                ph_box = max(240, min(376, sub_bar_top - py_box - 18))
                landscape_photo = self.renderer.load_and_frame_user_image(
                    sec_asset,
                    target_size=(pw_box, ph_box),
                    radius=20,
                    matte_hex="#1E2638",
                )
                if landscape_photo is not None:
                    px_box = width - pad_x - pw_box
                    composed.paste(landscape_photo, (px_box, py_box), landscape_photo)
                    draw.rounded_rectangle(
                        (px_box, py_box, px_box + pw_box, py_box + ph_box),
                        radius=20,
                        outline=accent,
                        width=2,
                    )
                    if sec_asset.caption:
                        self.renderer.draw_image_caption_pill(
                            composed,
                            (px_box, py_box, px_box + pw_box, py_box + ph_box),
                            clean_cjk_punctuation(sec_asset.caption),
                        )
                        draw = ImageDraw.Draw(composed)
                    content_max_w = width - pad_x * 2 - pw_box - 36

            # Section Heading
            clean_sec_heading = clean_cjk_punctuation(sec.heading, strip_trailing_weak=True) or clean_doc_title
            heading_size = (
                38
                if (is_portrait and sec_asset is not None)
                else (42 if is_portrait else (38 if landscape_photo else 42))
            )
            font_heading = self.renderer.get_font(heading_size, bold=True)
            h_lines = wrap_mixed_text(draw, clean_sec_heading, font_heading, max_width=content_max_w, max_lines=2)
            cursor_y = top_y + 56
            for hline in h_lines:
                draw.text((pad_x, cursor_y), hline, fill="#F8FAFC", font=font_heading)
                cursor_y += int(heading_size * 1.26)

            draw.rectangle((pad_x, cursor_y + 4, pad_x + 84, cursor_y + 9), fill=accent)
            cursor_y += 22

            # Portrait 9:16 optional upper-middle framed visual panel
            if is_portrait and sec_asset is not None:
                pw_p = width - pad_x * 2
                ph_p = max(200, min(286, sub_bar_top - cursor_y - 180))
                portrait_photo = self.renderer.load_and_frame_user_image(
                    sec_asset,
                    target_size=(pw_p, ph_p),
                    radius=20,
                    matte_hex="#1E2638",
                )
                if portrait_photo is not None:
                    composed.paste(portrait_photo, (pad_x, cursor_y), portrait_photo)
                    draw.rounded_rectangle(
                        (pad_x, cursor_y, pad_x + pw_p, cursor_y + ph_p),
                        radius=20,
                        outline=accent,
                        width=2,
                    )
                    if sec_asset.caption:
                        self.renderer.draw_image_caption_pill(
                            composed,
                            (pad_x, cursor_y, pad_x + pw_p, cursor_y + ph_p),
                            clean_cjk_punctuation(sec_asset.caption),
                        )
                        draw = ImageDraw.Draw(composed)
                    cursor_y += ph_p + 20

            # Key Bullets
            bullet_font_size = 24 if (sec_asset is not None) else (26 if is_portrait else 26)
            font_bullet = self.renderer.get_font(bullet_font_size, bold=False)
            font_bnum = self.renderer.get_font(20, bold=True)
            points = sec.key_points[: (4 if is_portrait else 3)] or [ir.core_thesis or clean_sec_heading]

            for b_idx, pt in enumerate(points, start=1):
                clean_pt = clean_cjk_punctuation(strip_markdown_to_plain(pt))
                if not clean_pt:
                    continue
                pt_lines = wrap_mixed_text(
                    draw,
                    clean_pt,
                    font_bullet,
                    max_width=content_max_w - 68,
                    max_lines=2,
                )
                row_h = max(48, len(pt_lines) * int(bullet_font_size * 1.34) + 12)
                if cursor_y + row_h > sub_bar_top - 12:
                    break

                draw.rounded_rectangle(
                    (pad_x, cursor_y + 3, pad_x + 40, cursor_y + 41),
                    radius=10,
                    fill="#1E2638",
                    outline=accent,
                    width=2,
                )
                b_txt = f"{b_idx}"
                bw = measure_text_width(draw, b_txt, font_bnum)
                draw.text((pad_x + (40 - bw) / 2, cursor_y + 9), b_txt, fill=accent, font=font_bnum)

                by = cursor_y + 3
                for pline in pt_lines:
                    draw.text((pad_x + 56, by), pline, fill="#E2E8F0", font=font_bullet)
                    by += int(bullet_font_size * 1.32)

                cursor_y += row_h + 8

            # Burned-in Subtitle Text inside elevated subtitle bar (non-repetitive & above bottom 14% safe zone)
            narration = dedupe_slide_narration_subtitle(
                sec.narration_text or sec.body_markdown or clean_sec_heading,
                clean_sec_heading,
            ) or clean_sec_heading
            font_sub = self.renderer.get_font(23 if is_portrait else 23, bold=False)
            sub_lines = wrap_mixed_text(
                draw,
                narration,
                font_sub,
                max_width=width - pad_x * 2,
                max_lines=3 if is_portrait else 2,
            )
            sy = sub_bar_top + 16
            for sline in sub_lines:
                if sy + 26 > sub_bar_bottom - 10:
                    break
                sw = measure_text_width(draw, sline, font_sub)
                sx = (width - sw) / 2.0
                draw.text((sx, sy), sline, fill="#FDE68A", font=font_sub)
                sy += 34

            frame_path = slides_dir / f"slide_{idx:02d}.png"
            composed.save(frame_path, format="PNG")
            slide_paths.append(frame_path)

        return slide_paths

    def encode_motion_slides_mp4(
        self,
        slide_paths: list[Path],
        section_weights: list[float],
        audio_path: Path,
        total_audio_seconds: float,
        output_mp4: Path,
    ) -> Path:
        """Encode slide PNG frames + WAV voiceover into an H.264 + AAC MP4 using ``imageio_ffmpeg``.

        Runs with ``cwd=output_mp4.resolve().parent``, relative POSIX ``ffconcat`` entries, and explicit
        UTF-8 subprocess decoding so Windows directories containing Chinese characters, spaces,
        parentheses, ampersands, and apostrophes never fail or trigger CP936 ``UnicodeDecodeError``.
        """
        if not slide_paths:
            raise ValueError("Cannot encode motion-slides MP4 without at least one rendered slide PNG.")

        resolved_mp4 = output_mp4.resolve()
        work_dir = resolved_mp4.parent
        work_dir.mkdir(parents=True, exist_ok=True)
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

        weights = list(section_weights[: len(slide_paths)])
        while len(weights) < len(slide_paths):
            weights.append(5.0)
        weight_sum = sum(weights) or float(len(slide_paths))
        target_total = max(2.4, float(total_audio_seconds))
        durations = [max(0.8, round(target_total * (w / weight_sum), 3)) for w in weights]

        def _ffconcat_file_line(frame_path: Path) -> str:
            resolved_frame = frame_path.resolve()
            try:
                rel_posix = resolved_frame.relative_to(work_dir).as_posix()
                escaped = rel_posix.replace("'", r"'\''")
            except ValueError:
                escaped = resolved_frame.as_posix().replace("'", r"'\''")
            return f"file '{escaped}'"

        def _cli_arg(target: Path) -> str:
            resolved_target = target.resolve()
            try:
                return str(resolved_target.relative_to(work_dir))
            except ValueError:
                return str(resolved_target)

        concat_lines = ["ffconcat version 1.0"]
        for frame_path, dur in zip(slide_paths, durations):
            concat_lines.append(_ffconcat_file_line(frame_path))
            concat_lines.append(f"duration {dur:.3f}")
        concat_lines.append(_ffconcat_file_line(slide_paths[-1]))

        concat_file = work_dir / f"{resolved_mp4.stem}_concat.txt"
        concat_file.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        cmd = [
            ffmpeg_exe,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            _cli_arg(concat_file),
            "-i",
            _cli_arg(audio_path),
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=12,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            "-shortest",
            _cli_arg(resolved_mp4),
        ]

        proc = subprocess.run(
            cmd,
            cwd=str(work_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0 or not resolved_mp4.exists() or resolved_mp4.stat().st_size == 0:
            stderr_tail = (proc.stderr or "")[-600:]
            raise RuntimeError(f"ffmpeg failed to encode MP4 (exit={proc.returncode}): {stderr_tail}")

        return output_mp4

    def _render_vertical_short_cover(
        self,
        ir: CanonicalContentIR,
        platform: PlatformId,
        output_dir: Path,
    ) -> MediaAsset:
        """Render a 9:16 (720x1280) vertical cover PNG respecting the 14% bottom player safe zone."""
        w, h = 720, 1280
        safe_bottom_px = max(VIDEO_PLAYER_MIN_SAFE_PX, int(round(h * VIDEO_PLAYER_SAFE_ZONE_RATIO)))
        safe_y_max = h - safe_bottom_px
        accent = "#FF3B30" if platform == PlatformId.YOUTUBE else "#FB7299"
        img = Image.new("RGB", (w, h), "#10131C")
        draw = ImageDraw.Draw(img)

        clean_title = clean_cjk_punctuation(ir.title, strip_trailing_weak=True) or "短视频精选"
        clean_thesis = normalize_editorial_hook(ir.core_thesis or clean_title)

        draw.ellipse((360, -120, 860, 380), fill="#231924")
        draw.rectangle((0, 0, w, 12), fill=accent)

        font_badge = self.renderer.get_font(26, bold=True)
        label = "BILIBILI · 竖屏短视频" if platform == PlatformId.BILIBILI else f"{platform.value.upper()} SHORTS"
        bw = int(measure_text_width(draw, label, font_badge)) + 44
        draw.rounded_rectangle((56, 96, 56 + bw, 150), radius=27, fill=accent)
        draw.text((78, 107), label, fill="#FFFFFF", font=font_badge)

        cover_user_asset, _ = self.renderer.resolve_user_images(ir)
        photo_h = 400
        hero_photo = self.renderer.load_and_frame_user_image(
            cover_user_asset,
            target_size=(w - 112, photo_h),
            radius=24,
            matte_hex="#1E2638",
        )
        used_photo = hero_photo is not None

        title_size = 46 if used_photo else 54
        font_title = self.renderer.get_font(title_size, bold=True)
        t_lines = wrap_mixed_text(
            draw,
            clean_title,
            font_title,
            max_width=w - 112,
            max_lines=4 if used_photo else 5,
        )
        cy = 196
        for tl in t_lines:
            draw.text((56, cy), tl, fill="#F8FAFC", font=font_title)
            cy += int(title_size * 1.30)

        font_sub = self.renderer.get_font(26 if used_photo else 30, bold=False)
        sub_lines = wrap_mixed_text(
            draw,
            clean_thesis,
            font_sub,
            max_width=w - 112,
            max_lines=2 if used_photo else 4,
        )
        cy += 20
        for sl in sub_lines:
            if cy + 36 > safe_y_max - (photo_h + 36 if used_photo else 16):
                break
            draw.text((56, cy), sl, fill="#94A3B8", font=font_sub)
            cy += 38

        if used_photo and hero_photo is not None:
            photo_top = max(cy + 24, 620)
            photo_top = min(photo_top, safe_y_max - photo_h - 12)
            img.paste(hero_photo, (56, photo_top), hero_photo)
            draw.rounded_rectangle(
                (56, photo_top, w - 56, photo_top + photo_h),
                radius=24,
                outline=accent,
                width=3,
            )
            if cover_user_asset and cover_user_asset.caption:
                self.renderer.draw_image_caption_pill(
                    img,
                    (56, photo_top, w - 56, photo_top + photo_h),
                    clean_cjk_punctuation(cover_user_asset.caption),
                )

        cover_file = output_dir / f"{platform.value}_shorts_cover.png"
        img.save(cover_file, format="PNG")
        return MediaAsset(
            kind="image",
            path=str(cover_file),
            mime_type="image/png",
            width=w,
            height=h,
            caption=f"{platform.value} 9:16 Shorts Cover | {clean_title}",
            metadata={
                "platform": platform.value,
                "aspect_ratio": "9:16",
                "source_image_used": used_photo,
                "safe_zone_bottom_px": safe_bottom_px,
                "preview_data_url": encode_preview_data_url(img, max_bytes=ASSET_PREVIEW_MAX_BYTES),
            },
        )

    def _call_live_omni_flash_video(
        self,
        ir: CanonicalContentIR,
        output_mp4: Path,
        short_vertical: bool,
        api_key: str,
        fallback_preview_url: str | None = None,
    ) -> MediaAsset:
        """Call ``gemini-omni-1.2-flash`` via official ``google.genai`` Interactions API."""
        from google import genai

        aspect = "9:16" if short_vertical else "16:9"
        width, height = (720, 1280) if short_vertical else (1280, 720)

        scene_prompts: list[str] = []
        for idx, sec in enumerate(ir.sections[:3]):
            start_s = idx * 3
            end_s = min(10, start_s + 3 if idx < 2 else 10)
            scene_prompts.append(f"[{start_s}-{end_s}s] {sec.visual_prompt}")
        full_prompt = (
            f"Cinematic educational explainer video for '{ir.title}'. "
            + " ".join(scene_prompts)
            + " Include calm modern ambient background music."
        )

        client = genai.Client(api_key=api_key)
        interaction = client.interactions.create(
            model=self.OMNI_VIDEO_MODEL,
            input=full_prompt,
            response_format={
                "type": "video",
                "aspect_ratio": aspect,
                "duration": "10s",
                "resolution": "720p",
            },
        )
        output_video = getattr(interaction, "output_video", None)
        if output_video is None:
            raise RuntimeError("Gemini Omni 1.2 Flash response returned no output_video.")

        if getattr(output_video, "data", None):
            raw = output_video.data
            video_bytes = base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)
            output_mp4.write_bytes(video_bytes)
        elif getattr(output_video, "uri", None):
            video_bytes = client.files.download(file=output_video.uri)
            output_mp4.write_bytes(video_bytes)
        else:
            raise RuntimeError("Gemini Omni 1.2 Flash output_video contained neither data nor uri.")

        meta: dict[str, Any] = {"engine": self.OMNI_VIDEO_MODEL, "aspect_ratio": aspect}
        if fallback_preview_url:
            meta["preview_data_url"] = fallback_preview_url

        return MediaAsset(
            kind="video",
            path=str(output_mp4),
            mime_type="video/mp4",
            width=width,
            height=height,
            duration_seconds=10.0,
            caption=f"Gemini Omni 1.2 Flash Generative Video ({ir.title})",
            metadata=meta,
        )
