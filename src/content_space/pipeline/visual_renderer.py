"""Visual Card Renderer, Platform Cover Generator, and WeChat Inline-CSS HTML Compiler.

Uses Pillow with real CJK-capable TrueType/OpenType typography (Microsoft YaHei / SimHei / DengXian /
PingFang / Noto Sans CJK fallbacks) to synthesize publication-grade 3:4 Xiaohongshu knowledge cards,
platform-specific cover images (16:9, 2.35:1, 1:1), and WeChat Official Account rich HTML with
automatic external-link-to-footnote conversion.
"""

from __future__ import annotations

import html
import os
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from content_space.contracts import (
    CanonicalContentIR,
    ContentSection,
    MediaAsset,
    PlatformId,
)

# Cross-platform CJK font search priority (Windows first, then macOS, then Linux)
_BOLD_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\Dengb.ttf",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simsun.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

_REGULAR_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\Deng.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)

_MONO_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\consola.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)

_THEMES: dict[str, dict[str, str]] = {
    "editorial_warm": {
        "bg": "#FAF6F0",
        "card_bg": "#FFFFFF",
        "callout_bg": "#F3ECE1",
        "ink": "#1E1B18",
        "muted": "#756D63",
        "accent": "#D95D39",
        "accent_soft": "#F6DFD6",
        "border": "#E5DDD0",
        "code_bg": "#1E1E2E",
        "code_fg": "#E6EDF3",
    },
    "tech_noir": {
        "bg": "#10141D",
        "card_bg": "#181E2B",
        "callout_bg": "#202838",
        "ink": "#F3F6FC",
        "muted": "#94A3B8",
        "accent": "#38BDF8",
        "accent_soft": "#17324D",
        "border": "#2A3548",
        "code_bg": "#0B0E14",
        "code_fg": "#E2E8F0",
    },
    "sage_minimal": {
        "bg": "#F3F6F3",
        "card_bg": "#FFFFFF",
        "callout_bg": "#E7EFE8",
        "ink": "#1B241E",
        "muted": "#627066",
        "accent": "#2E7D5B",
        "accent_soft": "#D5EADF",
        "border": "#D4DFD6",
        "code_bg": "#1C2421",
        "code_fg": "#E6F0EC",
    },
}

_PLATFORM_DIMENSIONS: dict[PlatformId, tuple[int, int]] = {
    PlatformId.BILIBILI: (1280, 720),
    PlatformId.YOUTUBE: (1280, 720),
    PlatformId.ZHIHU: (1280, 720),
    PlatformId.CSDN: (1280, 720),
    PlatformId.X: (1280, 720),
    PlatformId.WECHAT_MP: (1175, 500),
    PlatformId.XIAOYUZHOU: (1080, 1080),
    PlatformId.XIAOHONGSHU: (1080, 1440),
}

_PLATFORM_ACCENTS: dict[PlatformId, tuple[str, str, str]] = {
    # (bg_hex, accent_hex, badge_label)
    PlatformId.BILIBILI: ("#121622", "#FB7299", "BILIBILI · 深度视频"),
    PlatformId.YOUTUBE: ("#111318", "#FF3B30", "YOUTUBE · DEEP DIVE"),
    PlatformId.ZHIHU: ("#F5F8FC", "#056DE8", "知乎专栏 · 深度洞察"),
    PlatformId.CSDN: ("#141821", "#FC5531", "CSDN · 硬核技术实践"),
    PlatformId.X: ("#0F1419", "#1D9BF0", "X THREAD · KEY INSIGHTS"),
    PlatformId.WECHAT_MP: ("#FAF6F0", "#07C160", "微信公众号 · 精选长文"),
    PlatformId.XIAOYUZHOU: ("#1A1826", "#A78BFA", "小宇宙播客 · EPISODE"),
    PlatformId.XIAOHONGSHU: ("#FAF6F0", "#FF2442", "小红书 · 知识图卡"),
}

_CLOSING_PUNCT = set("，。！？；：、）》】,.!?;:)]}”’")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_./+-]+|\s+|.")

_HTML_ANCHOR_RE = re.compile(
    r"""<a\b[^>]*?\bhref\s*=\s*["'](https?://[^"'\s>]+)["'][^>]*>(.*?)</a>""",
    re.IGNORECASE | re.DOTALL,
)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_BARE_URL_RE = re.compile(r"(?<![\"'=(])(https?://[^\s<>)\"']+)")
_FENCED_CODE_RE = re.compile(r"(?:`{3,}|~{3,})([\w.+-]*)\n(.*?)(?:`{3,}|~{3,})", re.DOTALL)


def resolve_cjk_font_path(bold: bool = False, mono: bool = False) -> str | None:
    """Locate an installed CJK-capable TrueType/OpenType font file on disk."""
    candidates = _MONO_FONT_CANDIDATES if mono else (_BOLD_FONT_CANDIDATES if bold else _REGULAR_FONT_CANDIDATES)
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def measure_text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont | Any) -> float:
    """Measure pixel width of single-line text accurately across TrueType and bitmap fonts."""
    if not text:
        return 0.0
    if hasattr(font, "getlength"):
        try:
            return float(font.getlength(text))
        except Exception:
            pass
    bbox = draw.textbbox((0, 0), text, font=font)
    return float(bbox[2] - bbox[0])


def wrap_mixed_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont | Any,
    max_width: int,
    max_lines: int | None = None,
) -> list[str]:
    """Pixel-accurate line wrapper handling mixed Chinese & English typography cleanly."""
    cleaned = (text or "").replace("\r\n", "\n").strip()
    if not cleaned:
        return []

    wrapped_lines: list[str] = []
    for paragraph in cleaned.split("\n"):
        para = paragraph.strip()
        if not para:
            continue
        tokens = _TOKEN_RE.findall(para)
        current = ""
        for tok in tokens:
            if not current and tok.isspace():
                continue
            candidate = current + tok
            width = measure_text_width(draw, candidate, font)
            if width <= max_width or not current:
                # If a single ultra-long ASCII token overflows max_width, split character-wise
                if width > max_width and len(tok) > 1:
                    for ch in tok:
                        if measure_text_width(draw, current + ch, font) <= max_width or not current:
                            current += ch
                        else:
                            wrapped_lines.append(current.rstrip())
                            current = ch
                else:
                    current = candidate
            else:
                # Avoid starting a new line with closing punctuation
                if tok in _CLOSING_PUNCT and len(current) > 1:
                    wrapped_lines.append((current + tok).rstrip())
                    current = ""
                else:
                    wrapped_lines.append(current.rstrip())
                    current = "" if tok.isspace() else tok

        if current.strip():
            wrapped_lines.append(current.rstrip())

    if max_lines is not None and len(wrapped_lines) > max_lines:
        kept = wrapped_lines[:max_lines]
        last = kept[-1].rstrip("….,，。 ")
        while last and measure_text_width(draw, last + "…", font) > max_width:
            last = last[:-1]
        kept[-1] = (last + "…") if last else "…"
        return kept

    return wrapped_lines


class VisualCardRenderer:
    """High-aesthetic CJK visual card generator, platform cover synthesizer, and WeChat HTML compiler."""

    def __init__(self) -> None:
        self._font_cache: dict[tuple[str, int], Any] = {}
        self._bold_font_path = resolve_cjk_font_path(bold=True)
        self._regular_font_path = resolve_cjk_font_path(bold=False)
        self._mono_font_path = resolve_cjk_font_path(mono=True) or self._regular_font_path

    @property
    def active_font_paths(self) -> dict[str, str | None]:
        """Expose resolved font paths for diagnostics and tests."""
        return {
            "bold": self._bold_font_path,
            "regular": self._regular_font_path,
            "mono": self._mono_font_path,
        }

    def get_font(self, size: int, bold: bool = False, mono: bool = False) -> Any:
        """Load and cache TrueType/OpenType font at ``size``, falling back to Pillow default."""
        role = "mono" if mono else ("bold" if bold else "regular")
        cache_key = (role, size)
        if cache_key in self._font_cache:
            return self._font_cache[cache_key]

        path = (
            self._mono_font_path
            if mono
            else (self._bold_font_path if bold else self._regular_font_path)
        )
        font_obj: Any = None
        if path:
            try:
                font_obj = ImageFont.truetype(path, size=size)
            except Exception:
                font_obj = None

        if font_obj is None:
            try:
                font_obj = ImageFont.load_default(size=size)
            except TypeError:
                font_obj = ImageFont.load_default()

        self._font_cache[cache_key] = font_obj
        return font_obj

    # ------------------------------------------------------------------
    # 1. Xiaohongshu 3:4 (1080x1440) Carousel Cards
    # ------------------------------------------------------------------

    def render_xiaohongshu_cards(
        self,
        ir: CanonicalContentIR,
        output_dir: Path | str,
        theme: str = "editorial_warm",
    ) -> list[MediaAsset]:
        """Render 1 Cover Card + 2..5 Section Knowledge Cards at 1080x1440 (3:4)."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        palette = _THEMES.get(theme, _THEMES["editorial_warm"])

        sections = list(ir.sections[:5])
        if len(sections) < 2:
            # Ensure at least 2 knowledge cards follow the cover card
            fallback_points = [ir.core_thesis or ir.title, "将核心方法论融入日常创作与生产闭环"]
            while len(sections) < 2:
                sections.append(
                    ContentSection(
                        heading="核心实践要点与行动清单" if len(sections) == 1 else "背景与关键洞察",
                        key_points=fallback_points,
                        body_markdown="\n".join(f"- {p}" for p in fallback_points),
                    )
                )

        total_cards = 1 + len(sections)
        assets: list[MediaAsset] = []

        # Card 1: Cover Card
        cover_file = out_path / "xhs_card_01_cover.png"
        self._draw_xhs_cover_card(ir, cover_file, palette=palette, total_cards=total_cards)
        assets.append(
            MediaAsset(
                kind="image",
                path=str(cover_file),
                mime_type="image/png",
                width=1080,
                height=1440,
                caption=f"封面 | {ir.title}",
                metadata={"card_index": 1, "total_cards": total_cards, "role": "cover", "theme": theme},
            )
        )

        # Cards 2..N: Section Knowledge Cards
        for idx, section in enumerate(sections, start=1):
            card_num = idx + 1
            card_file = out_path / f"xhs_card_{card_num:02d}_section.png"
            self._draw_xhs_section_card(
                ir=ir,
                section=section,
                section_num=idx,
                card_num=card_num,
                total_cards=total_cards,
                output_file=card_file,
                palette=palette,
            )
            assets.append(
                MediaAsset(
                    kind="image",
                    path=str(card_file),
                    mime_type="image/png",
                    width=1080,
                    height=1440,
                    caption=f"图卡 {card_num}/{total_cards} | {section.heading}",
                    metadata={
                        "card_index": card_num,
                        "total_cards": total_cards,
                        "role": "knowledge_card",
                        "section_heading": section.heading,
                        "theme": theme,
                    },
                )
            )

        return assets

    def _draw_xhs_cover_card(
        self,
        ir: CanonicalContentIR,
        output_file: Path,
        palette: dict[str, str],
        total_cards: int,
    ) -> None:
        w, h = 1080, 1440
        img = Image.new("RGB", (w, h), palette["bg"])
        draw = ImageDraw.Draw(img)

        # Decorative editorial background geometry
        draw.ellipse((740, -140, 1240, 360), fill=palette["accent_soft"])
        draw.ellipse((-180, 1080, 300, 1560), fill=palette["callout_bg"])
        draw.rounded_rectangle((48, 48, w - 48, h - 48), radius=36, outline=palette["border"], width=3)
        draw.rectangle((96, 112, 226, 122), fill=palette["accent"])

        # Top category pill + page indicator
        font_pill = self.get_font(28, bold=True)
        font_meta = self.get_font(26, bold=False)
        primary_tag = f"# {ir.tags[0]}" if ir.tags else "# 深度精选"
        pill_w = int(measure_text_width(draw, primary_tag, font_pill)) + 56
        draw.rounded_rectangle((96, 156, 96 + pill_w, 216), radius=30, fill=palette["accent"])
        draw.text((96 + 28, 168), primary_tag, fill="#FFFFFF", font=font_pill)

        page_label = f"01 / {total_cards:02d}"
        page_w = measure_text_width(draw, page_label, font_pill)
        draw.text((w - 96 - page_w, 168), page_label, fill=palette["muted"], font=font_pill)

        # Bold multi-line wrapped headline
        title_font_size = 74 if len(ir.title) <= 22 else (64 if len(ir.title) <= 36 else 56)
        font_title = self.get_font(title_font_size, bold=True)
        title_lines = wrap_mixed_text(draw, ir.title, font_title, max_width=w - 192, max_lines=4)
        cursor_y = 285
        line_step = int(title_font_size * 1.36)
        for line in title_lines:
            draw.text((96, cursor_y), line, fill=palette["ink"], font=font_title)
            cursor_y += line_step

        # Geometric accent divider
        cursor_y += 28
        draw.rectangle((96, cursor_y, 200, cursor_y + 8), fill=palette["accent"])
        draw.ellipse((216, cursor_y - 2, 228, cursor_y + 10), fill=palette["accent"])
        cursor_y += 56

        # Thesis Callout Box
        thesis_text = ir.core_thesis or ir.title
        font_callout_label = self.get_font(26, bold=True)
        font_thesis = self.get_font(36, bold=False)
        thesis_lines = wrap_mixed_text(draw, thesis_text, font_thesis, max_width=w - 280, max_lines=5)
        box_height = 110 + len(thesis_lines) * 54 + 36
        box_top = max(cursor_y, 700)
        box_bottom = min(box_top + box_height, 1185)

        draw.rounded_rectangle(
            (96, box_top, w - 96, box_bottom),
            radius=26,
            fill=palette["callout_bg"],
            outline=palette["border"],
            width=2,
        )
        draw.rounded_rectangle((96, box_top, 112, box_bottom), radius=8, fill=palette["accent"])
        draw.text((140, box_top + 32), "CORE INSIGHT · 核心洞察", fill=palette["accent"], font=font_callout_label)

        ty = box_top + 86
        for tline in thesis_lines:
            if ty + 48 > box_bottom - 18:
                break
            draw.text((140, ty), tline, fill=palette["ink"], font=font_thesis)
            ty += 52

        # Tag chips row above footer
        chip_y = 1228
        chip_x = 96
        font_chip = self.get_font(24, bold=False)
        for tag in ir.tags[:4]:
            label = f"#{tag}"
            cw = int(measure_text_width(draw, label, font_chip)) + 36
            if chip_x + cw > w - 96:
                break
            draw.rounded_rectangle(
                (chip_x, chip_y, chip_x + cw, chip_y + 46),
                radius=23,
                fill=palette["card_bg"],
                outline=palette["border"],
                width=2,
            )
            draw.text((chip_x + 18, chip_y + 9), label, fill=palette["muted"], font=font_chip)
            chip_x += cw + 16

        # Footer & swipe cue
        draw.line((96, 1310, w - 96, 1310), fill=palette["border"], width=2)
        draw.text((96, 1334), "CONTENT SPACE · 跨模态知识图卡", fill=palette["muted"], font=font_meta)
        swipe_text = f"左滑看 {total_cards - 1} 张核心拆解 →"
        sw = measure_text_width(draw, swipe_text, font_pill)
        draw.text((w - 96 - sw, 1332), swipe_text, fill=palette["accent"], font=font_pill)

        img.save(output_file, format="PNG")

    def _draw_xhs_section_card(
        self,
        ir: CanonicalContentIR,
        section: ContentSection,
        section_num: int,
        card_num: int,
        total_cards: int,
        output_file: Path,
        palette: dict[str, str],
    ) -> None:
        w, h = 1080, 1440
        img = Image.new("RGB", (w, h), palette["bg"])
        draw = ImageDraw.Draw(img)

        # Frame
        draw.rounded_rectangle((44, 44, w - 44, h - 44), radius=34, fill=palette["bg"], outline=palette["border"], width=2)

        # Header bar
        font_meta = self.get_font(24, bold=False)
        font_badge = self.get_font(26, bold=True)
        short_doc = ir.title if len(ir.title) <= 22 else ir.title[:21] + "…"
        draw.text((88, 86), short_doc, fill=palette["muted"], font=font_meta)
        pg_text = f"{card_num:02d} / {total_cards:02d}"
        pg_w = measure_text_width(draw, pg_text, font_badge)
        draw.text((w - 88 - pg_w, 84), pg_text, fill=palette["accent"], font=font_badge)
        draw.line((88, 134, w - 88, 134), fill=palette["border"], width=2)

        # Numbered section badge + heading
        part_label = f"PART {section_num:02d}"
        pw = int(measure_text_width(draw, part_label, font_badge)) + 44
        draw.rounded_rectangle((88, 168, 88 + pw, 220), radius=14, fill=palette["accent"])
        draw.text((88 + 22, 179), part_label, fill="#FFFFFF", font=font_badge)

        font_heading = self.get_font(50, bold=True)
        heading_lines = wrap_mixed_text(draw, section.heading, font_heading, max_width=w - 176, max_lines=2)
        cursor_y = 248
        for hline in heading_lines:
            draw.text((88, cursor_y), hline, fill=palette["ink"], font=font_heading)
            cursor_y += 66

        cursor_y += 22

        # Numbered takeaway cards
        points = section.key_points[:4] if section.key_points else [section.narration_text or section.heading]
        has_code = bool(section.code_snippet)
        max_points = 3 if has_code else 4
        points = points[:max_points]

        font_num = self.get_font(28, bold=True)
        font_point = self.get_font(33, bold=False)

        for p_idx, point in enumerate(points, start=1):
            p_lines = wrap_mixed_text(draw, point, font_point, max_width=w - 300, max_lines=3)
            card_h = max(116, 48 + len(p_lines) * 46)
            if cursor_y + card_h > (980 if has_code else 1230):
                break

            draw.rounded_rectangle(
                (88, cursor_y, w - 88, cursor_y + card_h),
                radius=22,
                fill=palette["card_bg"],
                outline=palette["border"],
                width=2,
            )
            # Number badge circle/pill inside takeaway card
            badge_cx = 122
            badge_cy = cursor_y + 30
            draw.rounded_rectangle(
                (badge_cx, badge_cy, badge_cx + 56, badge_cy + 56),
                radius=16,
                fill=palette["accent_soft"],
            )
            num_txt = f"{p_idx:02d}"
            nw = measure_text_width(draw, num_txt, font_num)
            draw.text((badge_cx + (56 - nw) / 2, badge_cy + 11), num_txt, fill=palette["accent"], font=font_num)

            py = cursor_y + 26
            for pline in p_lines:
                draw.text((204, py), pline, fill=palette["ink"], font=font_point)
                py += 46

            cursor_y += card_h + 22

        # Optional sleek macOS dark code snippet preview box
        if has_code and section.code_snippet and cursor_y < 1140:
            code_top = cursor_y + 14
            raw_code_lines = [ln for ln in section.code_snippet.splitlines() if ln.strip()][:12]
            desired_code_h = max(240, 86 + len(raw_code_lines) * 38 + 28)
            code_bottom = min(1268, code_top + desired_code_h)
            if code_bottom - code_top >= 150:
                draw.rounded_rectangle(
                    (88, code_top, w - 88, code_bottom),
                    radius=22,
                    fill=palette["code_bg"],
                )
                # macOS traffic light dots
                dot_y = code_top + 22
                for dx, color in enumerate(("#FF5F56", "#FFBD2E", "#27C93F")):
                    cx = 122 + dx * 26
                    draw.ellipse((cx, dot_y, cx + 14, dot_y + 14), fill=color)

                font_code_label = self.get_font(20, mono=True)
                draw.text((w - 250, code_top + 17), "CODE SNIPPET", fill="#8992A8", font=font_code_label)

                font_code = self.get_font(24, mono=True)
                cy = code_top + 64
                for cline in raw_code_lines:
                    if cy + 36 > code_bottom - 20:
                        break
                    trimmed = cline[:50] + ("…" if len(cline) > 50 else "")
                    draw.text((122, cy), trimmed, fill=palette["code_fg"], font=font_code)
                    cy += 38
        elif cursor_y < 1060 and section.narration_text:
            note_top = max(cursor_y + 16, 1020)
            font_note_lbl = self.get_font(24, bold=True)
            font_note = self.get_font(28, bold=False)
            n_lines = wrap_mixed_text(draw, section.narration_text, font_note, max_width=w - 260, max_lines=3)
            note_bottom = min(1272, note_top + 76 + len(n_lines) * 42 + 24)
            if note_bottom - note_top >= 130:
                draw.rounded_rectangle(
                    (88, note_top, w - 88, note_bottom),
                    radius=20,
                    fill=palette["callout_bg"],
                    outline=palette["border"],
                    width=2,
                )
                draw.text((122, note_top + 22), "KEY TAKEAWAY · 本节小结", fill=palette["accent"], font=font_note_lbl)
                ny = note_top + 66
                for nl in n_lines:
                    if ny + 38 > note_bottom - 14:
                        break
                    draw.text((122, ny), nl, fill=palette["ink"], font=font_note)
                    ny += 42

        # Bottom progress bar
        bar_y = 1326
        draw.rounded_rectangle((88, bar_y, w - 88, bar_y + 10), radius=5, fill=palette["border"])
        progress_w = int((w - 176) * (card_num / total_cards))
        draw.rounded_rectangle((88, bar_y, 88 + max(24, progress_w), bar_y + 10), radius=5, fill=palette["accent"])

        footer_hint = "觉得有启发欢迎收藏 · 持续更新深度干货" if card_num == total_cards else "继续左滑查看下一章节 →"
        draw.text((88, 1352), footer_hint, fill=palette["muted"], font=font_meta)

        img.save(output_file, format="PNG")

    # ------------------------------------------------------------------
    # 2. Platform-Ratio Cover Generator (16:9, 2.35:1, 1:1)
    # ------------------------------------------------------------------

    def render_platform_cover(
        self,
        ir: CanonicalContentIR,
        platform: PlatformId,
        output_dir: Path | str,
    ) -> MediaAsset:
        """Render platform-ratio cover PNG (1280x720, 1175x500, or 1080x1080)."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        w, h = _PLATFORM_DIMENSIONS.get(platform, (1280, 720))
        bg_hex, accent_hex, badge_label = _PLATFORM_ACCENTS.get(
            platform, ("#141821", "#38BDF8", platform.value.upper())
        )
        is_light = bg_hex.upper() in {"#FAF6F0", "#F5F8FC", "#FFFFFF"}
        ink = "#181A1F" if is_light else "#F8FAFC"
        muted = "#5E6673" if is_light else "#94A3B8"
        panel_fill = "#EFE8DC" if bg_hex.upper() == "#FAF6F0" else ("#E6EEF8" if is_light else "#1E2536")

        img = Image.new("RGB", (w, h), bg_hex)
        draw = ImageDraw.Draw(img)

        # Subtle geometric backdrop accents
        draw.ellipse((int(w * 0.72), -int(h * 0.28), int(w * 1.12), int(h * 0.55)), fill=panel_fill)
        draw.rectangle((0, 0, 14, h), fill=accent_hex)

        pad_x = int(w * 0.075)
        pad_y = int(h * 0.11)

        if platform == PlatformId.XIAOYUZHOU:
            # Square 1:1 Podcast album cover motif
            draw.ellipse((w - 380, h - 380, w + 80, h + 80), outline=accent_hex, width=4)
            draw.ellipse((w - 320, h - 320, w + 20, h + 20), outline=panel_fill, width=3)

        # Platform pill badge
        badge_font_size = 22 if h <= 500 else 26
        font_badge = self.get_font(badge_font_size, bold=True)
        bw = int(measure_text_width(draw, badge_label, font_badge)) + 44
        bh = badge_font_size + 22
        draw.rounded_rectangle((pad_x, pad_y, pad_x + bw, pad_y + bh), radius=bh // 2, fill=accent_hex)
        draw.text((pad_x + 22, pad_y + 9), badge_label, fill="#FFFFFF", font=font_badge)

        # Main headline
        if h <= 500:
            title_size = 46 if len(ir.title) <= 24 else 40
            max_title_lines = 2
        elif w == h:
            title_size = 64 if len(ir.title) <= 22 else 54
            max_title_lines = 4
        else:
            title_size = 60 if len(ir.title) <= 24 else 50
            max_title_lines = 3

        font_title = self.get_font(title_size, bold=True)
        title_lines = wrap_mixed_text(
            draw,
            ir.title,
            font_title,
            max_width=int(w * 0.84),
            max_lines=max_title_lines,
        )

        cursor_y = pad_y + bh + (26 if h <= 500 else 42)
        for tline in title_lines:
            draw.text((pad_x, cursor_y), tline, fill=ink, font=font_title)
            cursor_y += int(title_size * 1.32)

        # Core thesis subtitle
        sub_size = 23 if h <= 500 else 28
        font_sub = self.get_font(sub_size, bold=False)
        thesis_preview = ir.core_thesis or " · ".join(s.heading for s in ir.sections[:3])
        sub_lines = wrap_mixed_text(
            draw,
            thesis_preview,
            font_sub,
            max_width=int(w * 0.80),
            max_lines=1 if h <= 500 else 2,
        )
        cursor_y += 12 if h <= 500 else 22
        for sline in sub_lines:
            if cursor_y + sub_size < h - pad_y - 36:
                draw.text((pad_x, cursor_y), sline, fill=muted, font=font_sub)
                cursor_y += int(sub_size * 1.4)

        # Bottom tag bar
        tag_font = self.get_font(20 if h <= 500 else 22, bold=False)
        tag_y = h - pad_y - (24 if h <= 500 else 30)
        tag_line = "  ·  ".join(f"#{t}" for t in ir.tags[:4]) or "CONTENT SPACE"
        draw.text((pad_x, tag_y), tag_line, fill=accent_hex if not is_light else muted, font=tag_font)

        cover_path = out_dir / f"{platform.value}_cover.png"
        img.save(cover_path, format="PNG")

        aspect = "2.35:1" if platform == PlatformId.WECHAT_MP else ("1:1" if platform == PlatformId.XIAOYUZHOU else "16:9")
        return MediaAsset(
            kind="image",
            path=str(cover_path),
            mime_type="image/png",
            width=w,
            height=h,
            caption=f"{platform.value} cover ({aspect}) | {ir.title}",
            metadata={"platform": platform.value, "aspect_ratio": aspect},
        )

    # ------------------------------------------------------------------
    # 3. WeChat Official Account Inline-CSS Rich HTML Compiler
    # ------------------------------------------------------------------

    def compile_wechat_html(
        self,
        ir: CanonicalContentIR,
        adapted_body: str | None = None,
    ) -> str:
        """Compile publication-grade WeChat MP inline-CSS HTML with external link footnotes."""
        footnotes: list[tuple[str, str]] = []
        url_to_index: dict[str, int] = {}

        def register_footnote(label: str, url: str) -> str:
            clean_url = url.strip().rstrip(".,;)")
            clean_label = re.sub(r"<[^>]+>", "", label or "").strip() or clean_url
            if clean_label == clean_url:
                clean_label = "延伸阅读链接"
            if clean_url not in url_to_index:
                footnotes.append((clean_label, clean_url))
                url_to_index[clean_url] = len(footnotes)
            idx = url_to_index[clean_url]
            escaped_label = html.escape(clean_label)
            return (
                f"{escaped_label}"
                f'<sup style="color: #d95d39; font-weight: 600; font-size: 12px; margin-left: 2px;">[{idx}]</sup>'
            )

        source_markdown = adapted_body.strip() if adapted_body and adapted_body.strip() else self._ir_to_markdown(ir)

        # Step 1: Extract fenced code blocks first so URLs/tags inside code stay 100% untouched
        code_placeholders: dict[str, str] = {}

        def _stash_code_block(match: re.Match[str]) -> str:
            lang = (match.group(1) or "code").strip()
            code_raw = match.group(2).rstrip("\n")
            token = f"@@WECHAT_CODE_BLOCK_{len(code_placeholders)}@@"
            code_placeholders[token] = self._render_macos_code_html(code_raw, lang)
            return f"\n\n{token}\n\n"

        working = _FENCED_CODE_RE.sub(_stash_code_block, source_markdown)

        # Also protect existing <pre>...</pre> blocks if adapted_body contained raw HTML code blocks
        def _stash_html_pre(match: re.Match[str]) -> str:
            inner = re.sub(r"</?(?:pre|code)[^>]*>", "", match.group(0), flags=re.IGNORECASE)
            unescaped = html.unescape(inner).strip("\n")
            token = f"@@WECHAT_CODE_BLOCK_{len(code_placeholders)}@@"
            code_placeholders[token] = self._render_macos_code_html(unescaped, "code")
            return f"\n\n{token}\n\n"

        working = re.sub(r"<pre\b[^>]*>.*?</pre>", _stash_html_pre, working, flags=re.IGNORECASE | re.DOTALL)

        # Step 2: Convert HTML <a href="https://...">text</a> and Markdown [text](https://...) to footnotes
        link_tokens: dict[str, str] = {}

        def _stash_link(rendered_html_fragment: str) -> str:
            tok = f"@@WECHAT_LINK_{len(link_tokens)}@@"
            link_tokens[tok] = rendered_html_fragment
            return tok

        working = _HTML_ANCHOR_RE.sub(
            lambda m: _stash_link(register_footnote(m.group(2), m.group(1))),
            working,
        )
        working = _MD_LINK_RE.sub(
            lambda m: _stash_link(register_footnote(m.group(1), m.group(2))),
            working,
        )
        working = _BARE_URL_RE.sub(
            lambda m: _stash_link(register_footnote("参考链接", m.group(1))),
            working,
        )

        # Step 3: Render structured blocks into inline-CSS WeChat HTML
        html_blocks: list[str] = []

        # Lead core thesis quote block
        if ir.core_thesis:
            thesis_clean = self._convert_inline_links_only(ir.core_thesis, register_footnote)
            html_blocks.append(
                '<blockquote style="margin: 0 0 26px 0; padding: 16px 20px; '
                "border-left: 4px solid #d95d39; background-color: #faf6f0; "
                'border-radius: 0 10px 10px 0; color: #3d352e; line-height: 1.8; font-size: 15px;">'
                '<div style="font-size: 12px; font-weight: 700; color: #d95d39; '
                'letter-spacing: 1.2px; margin-bottom: 6px;">CORE THESIS · 核心导读</div>'
                f'<div style="margin: 0; line-height: 1.8;">{thesis_clean}</div>'
                "</blockquote>"
            )

        section_counter = 0
        lines = working.replace("\r\n", "\n").split("\n")
        para_buf: list[str] = []
        list_buf: list[str] = []

        def flush_para() -> None:
            if not para_buf:
                return
            joined = " ".join(x.strip() for x in para_buf if x.strip())
            para_buf.clear()
            if not joined:
                return
            formatted = self._format_inline_markdown(joined, link_tokens)
            html_blocks.append(
                '<p style="margin: 0 0 18px 0; color: #2b2b2b; font-size: 16px; '
                'line-height: 1.8; text-align: justify; letter-spacing: 0.4px;">'
                f"{formatted}</p>"
            )

        def flush_list() -> None:
            if not list_buf:
                return
            items_html = "".join(
                '<li style="margin: 0 0 10px 0; color: #2b2b2b; font-size: 15.5px; line-height: 1.8;">'
                f"{self._format_inline_markdown(item, link_tokens)}</li>"
                for item in list_buf
            )
            list_buf.clear()
            html_blocks.append(
                '<ul style="margin: 0 0 20px 0; padding-left: 22px; line-height: 1.8;">'
                f"{items_html}</ul>"
            )

        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                flush_para()
                flush_list()
                continue

            if stripped in code_placeholders:
                flush_para()
                flush_list()
                html_blocks.append(code_placeholders[stripped])
                continue

            h_match = re.match(r"^(#{1,4})\s+(.+?)\s*#*\s*$", stripped)
            if h_match:
                flush_para()
                flush_list()
                level = len(h_match.group(1))
                h_text = h_match.group(2).strip()
                if level == 1 and h_text.lower() == ir.title.lower():
                    continue
                if level <= 2:
                    section_counter += 1
                    html_blocks.append(
                        '<h2 style="margin: 32px 0 16px 0; padding-bottom: 10px; '
                        "border-bottom: 1px solid #ece5da; font-size: 20px; font-weight: 700; "
                        'color: #1e1b18; line-height: 1.5; display: flex; align-items: center;">'
                        '<span style="display: inline-block; background-color: #d95d39; color: #ffffff; '
                        "font-size: 13px; font-weight: 700; padding: 2px 9px; border-radius: 6px; "
                        f'margin-right: 10px; vertical-align: middle;">{section_counter:02d}</span>'
                        f"<span>{self._format_inline_markdown(h_text, link_tokens)}</span></h2>"
                    )
                else:
                    html_blocks.append(
                        '<h3 style="margin: 22px 0 12px 0; padding-left: 10px; '
                        "border-left: 3px solid #d95d39; font-size: 17px; font-weight: 700; "
                        f'color: #1e1b18; line-height: 1.6;">{self._format_inline_markdown(h_text, link_tokens)}</h3>'
                    )
                continue

            b_match = re.match(r"^(?:[-*+•]|\d+[.)、])\s+(.+)$", stripped)
            if b_match:
                flush_para()
                list_buf.append(b_match.group(1).strip())
                continue

            if stripped.startswith(">"):
                flush_para()
                flush_list()
                q_text = stripped.lstrip(">").strip()
                if q_text and q_text != ir.core_thesis:
                    html_blocks.append(
                        '<blockquote style="margin: 16px 0 20px 0; padding: 12px 16px; '
                        "border-left: 3px solid #d95d39; background-color: #f8f5f0; "
                        'color: #554d44; font-size: 15px; line-height: 1.8;">'
                        f"{self._format_inline_markdown(q_text, link_tokens)}</blockquote>"
                    )
                continue

            flush_list()
            para_buf.append(stripped)

        flush_para()
        flush_list()

        # Step 4: Append numbered bottom footnotes section if any external links were converted
        if footnotes:
            fn_items = "".join(
                '<p style="margin: 0 0 8px 0; font-size: 13px; color: #6e675f; '
                'line-height: 1.7; word-break: break-all;">'
                f'<span style="color: #d95d39; font-weight: 600;">[{idx}]</span> '
                f"{html.escape(label)}: {html.escape(url)}</p>"
                for idx, (label, url) in enumerate(footnotes, start=1)
            )
            html_blocks.append(
                '<section style="margin-top: 36px; padding-top: 18px; border-top: 1px dashed #dfd7ca;">'
                '<h4 style="margin: 0 0 12px 0; font-size: 14px; font-weight: 700; '
                'color: #4a443d; letter-spacing: 0.5px;">参考资料与延伸阅读</h4>'
                f"{fn_items}</section>"
            )

        inner_html = "\n".join(html_blocks)
        return (
            '<section style="max-width: 677px; margin: 0 auto; padding: 24px 16px; '
            "font-family: -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Hiragino Sans GB', "
            "'Microsoft YaHei', sans-serif; color: #2b2b2b; background-color: #ffffff; "
            'line-height: 1.8; font-size: 16px; word-wrap: break-word;">\n'
            f"{inner_html}\n"
            "</section>"
        )

    @staticmethod
    def _render_macos_code_html(code_text: str, lang: str = "code") -> str:
        escaped_code = html.escape(code_text)
        escaped_lang = html.escape(lang or "code")
        return (
            '<section style="margin: 20px 0 24px 0; border-radius: 10px; overflow: hidden; '
            'background-color: #1e1e2e; box-shadow: 0 4px 14px rgba(0, 0, 0, 0.08);">'
            '<div style="display: flex; align-items: center; justify-content: space-between; '
            'padding: 10px 14px; background-color: #181825; border-bottom: 1px solid #2c2c3e;">'
            "<div>"
            '<span style="display: inline-block; width: 11px; height: 11px; border-radius: 50%; '
            'background-color: #ff5f56; margin-right: 7px;"></span>'
            '<span style="display: inline-block; width: 11px; height: 11px; border-radius: 50%; '
            'background-color: #ffbd2e; margin-right: 7px;"></span>'
            '<span style="display: inline-block; width: 11px; height: 11px; border-radius: 50%; '
            'background-color: #27c93f;"></span>'
            "</div>"
            f'<span style="font-size: 12px; color: #8992a8; font-family: Consolas, Monaco, monospace;">{escaped_lang}</span>'
            "</div>"
            '<pre style="margin: 0; padding: 16px; overflow-x: auto; background-color: #1e1e2e; '
            "color: #e6edf3; font-family: Consolas, Monaco, 'Courier New', monospace; "
            'font-size: 13.5px; line-height: 1.65; white-space: pre;">'
            f'<code style="font-family: inherit; color: inherit; background: transparent;">{escaped_code}</code>'
            "</pre></section>"
        )

    @staticmethod
    def _convert_inline_links_only(text: str, register_fn: Any) -> str:
        tokens: dict[str, str] = {}

        def stash(frag: str) -> str:
            k = f"@@THESIS_LNK_{len(tokens)}@@"
            tokens[k] = frag
            return k

        s = _HTML_ANCHOR_RE.sub(lambda m: stash(register_fn(m.group(2), m.group(1))), text)
        s = _MD_LINK_RE.sub(lambda m: stash(register_fn(m.group(1), m.group(2))), s)
        s = _BARE_URL_RE.sub(lambda m: stash(register_fn("参考链接", m.group(1))), s)
        s = html.escape(s)
        for k, v in tokens.items():
            s = s.replace(k, v)
        return s

    @staticmethod
    def _format_inline_markdown(text: str, link_tokens: dict[str, str]) -> str:
        escaped = html.escape(text)
        # Inline code `...`
        escaped = re.sub(
            r"`([^`]+)`",
            r'<code style="background-color: #f4efe8; color: #c24927; padding: 2px 6px; '
            r'border-radius: 4px; font-size: 14px; font-family: Consolas, Monaco, monospace;">\1</code>',
            escaped,
        )
        # Bold **...**
        escaped = re.sub(
            r"\*\*([^*]+)\*\*",
            r'<strong style="color: #1e1b18; font-weight: 700;">\1</strong>',
            escaped,
        )
        # Restore stashed footnote superscript fragments
        for tok, fragment in link_tokens.items():
            if tok in escaped:
                escaped = escaped.replace(tok, fragment)
        return escaped

    @staticmethod
    def _ir_to_markdown(ir: CanonicalContentIR) -> str:
        parts: list[str] = []
        for sec in ir.sections:
            parts.append(f"## {sec.heading}")
            if sec.body_markdown:
                parts.append(sec.body_markdown)
            elif sec.key_points:
                parts.extend(f"- {pt}" for pt in sec.key_points)
            parts.append("")
        return "\n".join(parts).strip()
