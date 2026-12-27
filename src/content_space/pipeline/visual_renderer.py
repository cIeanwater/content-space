"""Visual Card Renderer, Platform Cover Generator, MCP Live Previews, and WeChat HTML Compiler.

Uses Pillow with real CJK-capable TrueType/OpenType typography (Microsoft YaHei / SimHei / DengXian /
PingFang / Noto Sans CJK fallbacks) to synthesize publication-grade 3:4 Xiaohongshu knowledge cards,
platform-specific cover images (16:9, 2.35:1, 1:1, 3:4) with optional user ``source_assets`` photo
blending, compact ``data:image/jpeg;base64,...`` thumbnails for sandboxed MCP App live previews,
and XSS-hardened WeChat Official Account inline-CSS HTML with external-link-to-footnote conversion.
"""

from __future__ import annotations

import base64
import html
import io
import os
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont, ImageOps

from content_space.contracts import (
    CanonicalContentIR,
    ContentSection,
    MediaAsset,
    PlatformId,
)

ASSET_PREVIEW_MAX_BYTES: int = 11_500
_DATA_JPEG_PREFIX: str = "data:image/jpeg;base64,"

# Cross-platform CJK font search priority (Windows first, then macOS, then Linux)
_BOLD_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\Dengb.ttf",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simsun.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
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
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)

_MONO_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\consola.ttf",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/wenquanyi/wqy-microhei/wqy-microhei.ttc",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
    "/Library/Fonts/SF-Mono-Regular.otf",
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
        "accent_ink": "#FFFFFF",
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
        "accent_ink": "#0B1120",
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
        "accent_ink": "#FFFFFF",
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

_CLOSING_PUNCT = set("，。！？；：、）》】,.!?;:)]}”’』」")
_OPENING_PUNCT = set("（《【“‘「『([{")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_.+]+[-/]?|\s+|.")

# XSS-hardened HTML / Markdown parsing regexes for WeChat compiler
_FENCED_CODE_RE = re.compile(r"(`{3,}|~{3,})([\w.+-]*)\n(.*?)\1", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_DANGEROUS_BLOCK_RE = re.compile(
    r"<(script|style|svg|math|iframe|object|embed|applet|form|noscript|template)\b[^>]*>.*?</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_DANGEROUS_TAG_RE = re.compile(
    r"</?(?:script|style|svg|math|iframe|object|embed|applet|form|meta|link|base|input|button|textarea|select|noscript|template)\b"
    r"""(?:\s+(?:[^>"']|"[^"]*"|'[^']*')*)?\s*/?>""",
    re.IGNORECASE | re.DOTALL,
)
_HTML_ANCHOR_ANY_RE = re.compile(
    r"""<a\b((?:\s+(?:[^>"']|"[^"]*"|'[^']*')*)?)\s*>(.*?)</a>""",
    re.IGNORECASE | re.DOTALL,
)
_HREF_ATTR_RE = re.compile(
    r"""\bhref\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>"']+))""",
    re.IGNORECASE,
)
_ANY_HTML_TAG_RE = re.compile(
    r"""</?[A-Za-z][A-Za-z0-9:-]*(?:\s+(?:[^>"']|"[^"]*"|'[^']*')*)?\s*/?>|<!(?!--)[^<>]*>""",
    re.DOTALL,
)
_UNCLOSED_DANGEROUS_TAIL_RE = re.compile(
    r"<(?:script|style|svg|img|iframe|object|embed|a)\b[^>]*$",
    re.IGNORECASE,
)
_MD_IMAGE_ANY_RE = re.compile(r"!\[([^\]]*)\]\(\s*((?:[^()\s]|\([^()\s]*\))*)\s*\)")
_MD_LINK_ANY_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(\s*((?:[^()\s]|\([^()\s]*\))*)\s*\)")
_BARE_URL_RE = re.compile(r"(?<![\"'=(A-Za-z0-9])(https?://[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+)")


def resolve_cjk_font_path(bold: bool = False, mono: bool = False) -> str | None:
    """Locate an installed, loadable CJK-capable TrueType/OpenType font file on disk."""
    candidates = _MONO_FONT_CANDIDATES if mono else (_BOLD_FONT_CANDIDATES if bold else _REGULAR_FONT_CANDIDATES)
    for candidate in candidates:
        if not os.path.exists(candidate):
            continue
        try:
            ImageFont.truetype(candidate, size=24)
            return candidate
        except Exception:
            continue
    return None


def encode_preview_data_url(
    img: Image.Image,
    max_dim: int = 360,
    quality: int = 72,
    max_bytes: int = 32_000,
) -> str:
    """Downscale ``img`` non-destructively and encode as a budget-bounded JPEG base64 data URL.

    Designed for Antigravity MCP Apps (`default-src 'none'` iframe where ``data:image/jpeg;base64,...``
    renders natively and ``CallToolResult`` enforces a 1 MiB JSON envelope limit).
    """
    target_dim = max(32, int(max_dim))
    budget = max(512, int(max_bytes))
    start_q = min(95, max(18, int(quality)))

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb_img = Image.alpha_composite(bg, rgba).convert("RGB")
    elif img.mode != "RGB":
        rgb_img = img.convert("RGB")
    else:
        rgb_img = img

    src_w, src_h = rgb_img.size
    peak = max(src_w, src_h, 1)
    resample = getattr(Image, "Resampling", Image).LANCZOS
    if peak > target_dim:
        scale = target_dim / float(peak)
        work_img = rgb_img.resize(
            (max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))),
            resample,
        )
    else:
        work_img = rgb_img.copy()

    prefix_len = len(_DATA_JPEG_PREFIX)
    q_schedule = [start_q] + [q for q in (62, 52, 42, 32, 24, 18) if q < start_q]

    last_jpeg = b""
    for q in q_schedule:
        buf = io.BytesIO()
        work_img.save(buf, format="JPEG", quality=q, optimize=True, subsampling=2)
        last_jpeg = buf.getvalue()
        if prefix_len + 4 * ((len(last_jpeg) + 2) // 3) <= budget:
            return _DATA_JPEG_PREFIX + base64.b64encode(last_jpeg).decode("ascii")

    # Secondary dimension step-down for ultra-high-entropy noise images or tiny max_bytes
    cur_img = work_img
    for _ in range(6):
        cw, ch = cur_img.size
        nw, nh = max(16, int(cw * 0.76)), max(16, int(ch * 0.76))
        if (nw, nh) == (cw, ch):
            break
        cur_img = cur_img.resize((nw, nh), resample)
        buf = io.BytesIO()
        cur_img.save(buf, format="JPEG", quality=22, optimize=True, subsampling=2)
        last_jpeg = buf.getvalue()
        if prefix_len + 4 * ((len(last_jpeg) + 2) // 3) <= budget:
            return _DATA_JPEG_PREFIX + base64.b64encode(last_jpeg).decode("ascii")

    return _DATA_JPEG_PREFIX + base64.b64encode(last_jpeg).decode("ascii")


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


def _split_long_token(
    draw: ImageDraw.ImageDraw,
    tok: str,
    font: ImageFont.ImageFont | Any,
    max_width: int,
) -> tuple[list[str], str]:
    """Split a single token wider than ``max_width`` character-by-character into full lines + remainder."""
    emitted: list[str] = []
    cur = ""
    for ch in tok:
        if not cur or measure_text_width(draw, cur + ch, font) <= max_width:
            cur += ch
        else:
            emitted.append(cur.rstrip())
            cur = ch
    return emitted, cur


def _truncate_line_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont | Any,
    max_width: int,
) -> str:
    """Clamp a single line of text (e.g. code or chip label) to ``max_width`` pixels with ellipsis."""
    expanded = (text or "").expandtabs(4).rstrip()
    if measure_text_width(draw, expanded, font) <= max_width:
        return expanded
    trimmed = expanded
    while trimmed and measure_text_width(draw, trimmed + "…", font) > max_width:
        trimmed = trimmed[:-1]
    return (trimmed + "…") if trimmed else "…"


def wrap_mixed_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont | Any,
    max_width: int,
    max_lines: int | None = None,
) -> list[str]:
    """Pixel-accurate line wrapper handling mixed Chinese, URLs/long tokens, and CJK kinsoku rules."""
    cleaned = (text or "").replace("\r\n", "\n").replace("\t", "    ").strip()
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
            if width <= max_width:
                current = candidate
            elif not current:
                full_chunks, current = _split_long_token(draw, tok, font, max_width)
                wrapped_lines.extend(full_chunks)
            else:
                if tok in _CLOSING_PUNCT and len(current) > 1:
                    # Kinsoku push-out: carry trailing non-closing char(s) + closing punct to next line
                    cut = len(current) - 1
                    while cut > 1 and current[cut] in _CLOSING_PUNCT:
                        cut -= 1
                    head = current[:cut].rstrip()
                    tail = current[cut:] + tok
                    if head:
                        wrapped_lines.append(head)
                        current = tail
                    else:
                        wrapped_lines.append(current.rstrip())
                        current = tok
                elif len(current) > 1 and current[-1] in _OPENING_PUNCT and not tok.isspace():
                    # Avoid leaving a dangling opening bracket/quote at end of line
                    open_ch = current[-1]
                    head = current[:-1].rstrip()
                    if head:
                        wrapped_lines.append(head)
                    next_seed = open_ch + tok
                    if measure_text_width(draw, next_seed, font) > max_width:
                        full_chunks, current = _split_long_token(draw, next_seed, font, max_width)
                        wrapped_lines.extend(full_chunks)
                    else:
                        current = next_seed
                else:
                    wrapped_lines.append(current.rstrip())
                    if tok.isspace():
                        current = ""
                    elif measure_text_width(draw, tok, font) > max_width and len(tok) > 1:
                        full_chunks, current = _split_long_token(draw, tok, font, max_width)
                        wrapped_lines.extend(full_chunks)
                    else:
                        current = tok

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


def _normalize_safe_http_url(raw_url: str) -> str | None:
    """Allowlist strictly ``http://`` or ``https://`` URLs after HTML entity decoding."""
    candidate = html.unescape((raw_url or "").strip())
    scheme_probe = re.sub(r"[\s\x00-\x1f]+", "", candidate).lower()
    if not (scheme_probe.startswith("https://") or scheme_probe.startswith("http://")):
        return None
    cleaned = re.sub(r"[\x00-\x1f\s]+", "", candidate).rstrip(".,;:")
    while cleaned.endswith(")") and cleaned.count(")") > cleaned.count("("):
        cleaned = cleaned[:-1].rstrip(".,;:")
    if not (cleaned.lower().startswith("https://") or cleaned.lower().startswith("http://")):
        return None
    return cleaned


def _strip_all_html_tags(raw_fragment: str) -> str:
    """Convergently strip HTML comments, dangerous blocks/tags, and remaining raw HTML markup."""
    cur = raw_fragment or ""
    for _ in range(8):
        nxt = _HTML_COMMENT_RE.sub("", cur)
        nxt = _DANGEROUS_BLOCK_RE.sub("", nxt)
        nxt = _DANGEROUS_TAG_RE.sub("", nxt)
        nxt = _ANY_HTML_TAG_RE.sub("", nxt)
        if nxt == cur:
            break
        cur = nxt
    return _UNCLOSED_DANGEROUS_TAIL_RE.sub("", cur)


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
    # User-Supplied Image Asset Resolution & Safe Rounded Framing
    # ------------------------------------------------------------------

    def resolve_user_images(
        self,
        ir: CanonicalContentIR,
    ) -> tuple[MediaAsset | None, dict[int, MediaAsset]]:
        """Resolve valid, decodable local image ``MediaAsset``s into ``(cover_asset, {sec_idx: asset})``."""
        valid: list[MediaAsset] = []
        for asset in ir.source_assets:
            if asset.kind != "image" or not asset.path:
                continue
            try:
                p = Path(asset.path)
                if not p.is_file():
                    continue
                with Image.open(p) as probe:
                    probe.verify()
                valid.append(asset)
            except Exception:
                continue

        if not valid:
            return None, {}

        cover_asset: MediaAsset | None = None
        section_map: dict[int, MediaAsset] = {}

        for asset in valid:
            if asset.metadata.get("role") == "cover" and cover_asset is None:
                cover_asset = asset
            sec_idx = asset.metadata.get("section_index")
            if isinstance(sec_idx, int) and sec_idx >= 0 and sec_idx not in section_map:
                section_map[sec_idx] = asset

        if cover_asset is None:
            cover_asset = valid[0]

        if not section_map:
            sec_count = max(1, len(ir.sections))
            if len(valid) >= sec_count + 1:
                for idx in range(sec_count):
                    section_map[idx] = valid[idx + 1]
            else:
                for idx, asset in enumerate(valid[:sec_count]):
                    section_map[idx] = asset

        return cover_asset, section_map

    def load_and_frame_user_image(
        self,
        asset: MediaAsset | None,
        target_size: tuple[int, int],
        radius: int = 24,
        matte_hex: str = "#FFFFFF",
    ) -> Image.Image | None:
        """Safely load, EXIF-orient, RGBA-matte, center-fit, and round-mask a local image."""
        if asset is None or asset.kind != "image" or not asset.path:
            return None
        tw, th = target_size
        if tw <= 0 or th <= 0:
            return None
        try:
            p = Path(asset.path)
            if not p.is_file():
                return None
            with Image.open(p) as raw_im:
                transposed = ImageOps.exif_transpose(raw_im)
                rgba = transposed.convert("RGBA")
                matte = Image.new("RGBA", rgba.size, matte_hex)
                composited = Image.alpha_composite(matte, rgba).convert("RGB")
                resample = getattr(Image, "Resampling", Image).LANCZOS
                fitted = ImageOps.fit(composited, (tw, th), method=resample, centering=(0.5, 0.5))
        except Exception:
            return None

        mask = Image.new("L", (tw, th), 0)
        mdraw = ImageDraw.Draw(mask)
        mdraw.rounded_rectangle((0, 0, tw - 1, th - 1), radius=radius, fill=255)
        out = fitted.convert("RGBA")
        out.putalpha(mask)
        return out

    def draw_image_caption_pill(
        self,
        canvas: Image.Image,
        box: tuple[int, int, int, int],
        caption: str,
    ) -> None:
        """Render a compact glassmorphism caption badge at the bottom-left of a framed photo."""
        clean_cap = (caption or "").strip()
        if not clean_cap:
            return
        x0, _y0, x1, y1 = box
        box_w = x1 - x0
        if box_w < 140:
            return
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        font_cap = self.get_font(20, bold=False)
        clamped = _truncate_line_to_width(odraw, clean_cap, font_cap, max_width=box_w - 64)
        pw = int(measure_text_width(odraw, clamped, font_cap)) + 28
        ph = 34
        px = x0 + 16
        py = y1 - ph - 14
        odraw.rounded_rectangle((px, py, px + pw, py + ph), radius=12, fill=(14, 18, 26, 198))
        odraw.text((px + 14, py + 5), clamped, fill=(248, 250, 252, 255), font=font_cap)
        merged = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
        canvas.paste(merged, (0, 0))

    # ------------------------------------------------------------------
    # 1. Xiaohongshu 3:4 (1080x1440) Carousel Cards
    # ------------------------------------------------------------------

    def render_xiaohongshu_cards(
        self,
        ir: CanonicalContentIR,
        output_dir: Path | str,
        theme: str = "editorial_warm",
    ) -> list[MediaAsset]:
        """Render 1 Cover Card + 2..5 Section Knowledge Cards at 1080x1440 (3:4) with live MCP previews."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        palette = _THEMES.get(theme, _THEMES["editorial_warm"])
        cover_user_asset, section_user_images = self.resolve_user_images(ir)

        sections = list(ir.sections[:5])
        if len(sections) < 2:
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
        cover_img, cover_used_photo = self._draw_xhs_cover_card(
            ir,
            cover_file,
            palette=palette,
            total_cards=total_cards,
            user_asset=cover_user_asset,
        )
        assets.append(
            MediaAsset(
                kind="image",
                path=str(cover_file),
                mime_type="image/png",
                width=1080,
                height=1440,
                caption=f"封面 | {ir.title}",
                metadata={
                    "card_index": 1,
                    "total_cards": total_cards,
                    "role": "cover",
                    "theme": theme,
                    "source_image_used": cover_used_photo,
                    "preview_data_url": encode_preview_data_url(cover_img, max_bytes=ASSET_PREVIEW_MAX_BYTES),
                },
            )
        )

        # Cards 2..N: Section Knowledge Cards
        for idx, section in enumerate(sections, start=1):
            card_num = idx + 1
            card_file = out_path / f"xhs_card_{card_num:02d}_section.png"
            sec_img, sec_used_photo = self._draw_xhs_section_card(
                ir=ir,
                section=section,
                section_num=idx,
                card_num=card_num,
                total_cards=total_cards,
                output_file=card_file,
                palette=palette,
                user_asset=section_user_images.get(idx - 1),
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
                        "source_image_used": sec_used_photo,
                        "preview_data_url": encode_preview_data_url(sec_img, max_bytes=ASSET_PREVIEW_MAX_BYTES),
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
        user_asset: MediaAsset | None = None,
    ) -> tuple[Image.Image, bool]:
        w, h = 1080, 1440
        img = Image.new("RGB", (w, h), palette["bg"])
        draw = ImageDraw.Draw(img)

        draw.ellipse((740, -140, 1240, 360), fill=palette["accent_soft"])
        draw.ellipse((-180, 1080, 300, 1560), fill=palette["callout_bg"])
        draw.rounded_rectangle((48, 48, w - 48, h - 48), radius=36, outline=palette["border"], width=3)
        draw.rectangle((96, 112, 226, 122), fill=palette["accent"])

        # Top category pill + page indicator (clamped so long tag #1 never collides with page counter)
        font_pill = self.get_font(28, bold=True)
        font_meta = self.get_font(26, bold=False)
        page_label = f"01 / {total_cards:02d}"
        page_w = measure_text_width(draw, page_label, font_pill)
        draw.text((w - 96 - page_w, 168), page_label, fill=palette["muted"], font=font_pill)

        raw_primary_tag = f"# {ir.tags[0]}" if ir.tags else "# 深度精选"
        max_pill_text_w = max(180, int(w - 96 - page_w - 36 - 96 - 56))
        primary_tag = _truncate_line_to_width(draw, raw_primary_tag, font_pill, max_width=max_pill_text_w)
        pill_w = int(measure_text_width(draw, primary_tag, font_pill)) + 56
        draw.rounded_rectangle((96, 156, 96 + pill_w, 216), radius=30, fill=palette["accent"])
        draw.text((96 + 28, 168), primary_tag, fill=palette.get("accent_ink", "#FFFFFF"), font=font_pill)

        hero_img = self.load_and_frame_user_image(
            user_asset,
            target_size=(w - 192, 368),
            radius=26,
            matte_hex=palette["card_bg"],
        )
        used_photo = hero_img is not None

        if used_photo and hero_img is not None:
            title_font_size = 64 if len(ir.title) <= 22 else 52
            font_title = self.get_font(title_font_size, bold=True)
            title_lines = wrap_mixed_text(draw, ir.title, font_title, max_width=w - 192, max_lines=3)
            cursor_y = 250
            line_step = int(title_font_size * 1.32)
            for line in title_lines:
                draw.text((96, cursor_y), line, fill=palette["ink"], font=font_title)
                cursor_y += line_step

            cursor_y += 14
            draw.rectangle((96, cursor_y, 200, cursor_y + 8), fill=palette["accent"])
            draw.ellipse((216, cursor_y - 2, 228, cursor_y + 10), fill=palette["accent"])
            hero_top = cursor_y + 34
            img.paste(hero_img, (96, hero_top), hero_img)
            draw.rounded_rectangle(
                (96, hero_top, w - 96, hero_top + 368),
                radius=26,
                outline=palette["border"],
                width=3,
            )
            if user_asset and user_asset.caption:
                self.draw_image_caption_pill(img, (96, hero_top, w - 96, hero_top + 368), user_asset.caption)
                draw = ImageDraw.Draw(img)
            box_top = hero_top + 394
        else:
            title_font_size = 74 if len(ir.title) <= 22 else (64 if len(ir.title) <= 36 else 56)
            font_title = self.get_font(title_font_size, bold=True)
            title_lines = wrap_mixed_text(draw, ir.title, font_title, max_width=w - 192, max_lines=4)
            cursor_y = 285
            line_step = int(title_font_size * 1.36)
            for line in title_lines:
                draw.text((96, cursor_y), line, fill=palette["ink"], font=font_title)
                cursor_y += line_step

            cursor_y += 28
            draw.rectangle((96, cursor_y, 200, cursor_y + 8), fill=palette["accent"])
            draw.ellipse((216, cursor_y - 2, 228, cursor_y + 10), fill=palette["accent"])
            box_top = max(cursor_y + 56, 700)

        # Thesis Callout Box (dynamically bounded so lines never clip without ellipsis)
        thesis_text = ir.core_thesis or ir.title
        font_callout_label = self.get_font(25 if used_photo else 26, bold=True)
        thesis_font_size = 32 if used_photo else 36
        thesis_step = 46 if used_photo else 52
        font_thesis = self.get_font(thesis_font_size, bold=False)

        avail_h = max(140, 1192 - box_top)
        max_thesis_lines = max(2, min(5, (avail_h - 98) // thesis_step))
        thesis_lines = wrap_mixed_text(draw, thesis_text, font_thesis, max_width=w - 280, max_lines=max_thesis_lines)
        box_height = 94 + len(thesis_lines) * thesis_step + 26
        box_bottom = min(box_top + box_height, 1196)

        draw.rounded_rectangle(
            (96, box_top, w - 96, box_bottom),
            radius=26,
            fill=palette["callout_bg"],
            outline=palette["border"],
            width=2,
        )
        draw.rounded_rectangle((96, box_top, 112, box_bottom), radius=8, fill=palette["accent"])
        draw.text((140, box_top + 26), "CORE INSIGHT · 核心洞察", fill=palette["accent"], font=font_callout_label)

        ty = box_top + 78
        for tline in thesis_lines:
            if ty + thesis_font_size > box_bottom - 14:
                break
            draw.text((140, ty), tline, fill=palette["ink"], font=font_thesis)
            ty += thesis_step

        # Tag chips row above footer
        chip_y = 1228
        chip_x = 96
        font_chip = self.get_font(24, bold=False)
        for tag in ir.tags[:4]:
            label = _truncate_line_to_width(draw, f"#{tag}", font_chip, max_width=340)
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
        return img, used_photo

    def _draw_xhs_section_card(
        self,
        ir: CanonicalContentIR,
        section: ContentSection,
        section_num: int,
        card_num: int,
        total_cards: int,
        output_file: Path,
        palette: dict[str, str],
        user_asset: MediaAsset | None = None,
    ) -> tuple[Image.Image, bool]:
        w, h = 1080, 1440
        img = Image.new("RGB", (w, h), palette["bg"])
        draw = ImageDraw.Draw(img)

        draw.rounded_rectangle((44, 44, w - 44, h - 44), radius=34, fill=palette["bg"], outline=palette["border"], width=2)

        font_meta = self.get_font(24, bold=False)
        font_badge = self.get_font(26, bold=True)
        short_doc = ir.title if len(ir.title) <= 22 else ir.title[:21] + "…"
        draw.text((88, 86), short_doc, fill=palette["muted"], font=font_meta)
        pg_text = f"{card_num:02d} / {total_cards:02d}"
        pg_w = measure_text_width(draw, pg_text, font_badge)
        draw.text((w - 88 - pg_w, 84), pg_text, fill=palette["accent"], font=font_badge)
        draw.line((88, 134, w - 88, 134), fill=palette["border"], width=2)

        part_label = f"PART {section_num:02d}"
        pw = int(measure_text_width(draw, part_label, font_badge)) + 44
        draw.rounded_rectangle((88, 168, 88 + pw, 220), radius=14, fill=palette["accent"])
        draw.text((88 + 22, 179), part_label, fill=palette.get("accent_ink", "#FFFFFF"), font=font_badge)

        font_heading = self.get_font(50, bold=True)
        heading_lines = wrap_mixed_text(draw, section.heading, font_heading, max_width=w - 176, max_lines=2)
        cursor_y = 248
        for hline in heading_lines:
            draw.text((88, cursor_y), hline, fill=palette["ink"], font=font_heading)
            cursor_y += 66

        cursor_y += 18

        sec_photo = self.load_and_frame_user_image(
            user_asset,
            target_size=(w - 176, 276),
            radius=22,
            matte_hex=palette["card_bg"],
        )
        used_photo = sec_photo is not None
        if used_photo and sec_photo is not None:
            img.paste(sec_photo, (88, cursor_y), sec_photo)
            draw.rounded_rectangle(
                (88, cursor_y, w - 88, cursor_y + 276),
                radius=22,
                outline=palette["border"],
                width=2,
            )
            if user_asset and user_asset.caption:
                self.draw_image_caption_pill(img, (88, cursor_y, w - 88, cursor_y + 276), user_asset.caption)
                draw = ImageDraw.Draw(img)
            cursor_y += 300

        points = section.key_points[:4] if section.key_points else [section.narration_text or section.heading]
        has_code = bool(section.code_snippet)
        max_points = (2 if used_photo else 3) if has_code else (3 if used_photo else 4)
        points = points[:max_points]

        font_num = self.get_font(28, bold=True)
        font_point = self.get_font(32 if used_photo else 33, bold=False)

        for p_idx, point in enumerate(points, start=1):
            p_lines = wrap_mixed_text(
                draw,
                point,
                font_point,
                max_width=w - 300,
                max_lines=2 if used_photo else 3,
            )
            card_h = max(112, 46 + len(p_lines) * 45)
            if cursor_y + card_h > (990 if has_code else 1236):
                break

            draw.rounded_rectangle(
                (88, cursor_y, w - 88, cursor_y + card_h),
                radius=22,
                fill=palette["card_bg"],
                outline=palette["border"],
                width=2,
            )
            badge_cx = 122
            badge_cy = cursor_y + 28
            draw.rounded_rectangle(
                (badge_cx, badge_cy, badge_cx + 56, badge_cy + 56),
                radius=16,
                fill=palette["accent_soft"],
            )
            num_txt = f"{p_idx:02d}"
            nw = measure_text_width(draw, num_txt, font_num)
            draw.text((badge_cx + (56 - nw) / 2, badge_cy + 11), num_txt, fill=palette["accent"], font=font_num)

            py = cursor_y + 24
            for pline in p_lines:
                draw.text((204, py), pline, fill=palette["ink"], font=font_point)
                py += 45

            cursor_y += card_h + 20

        # Optional sleek macOS dark code snippet preview box (pixel-clamped against CJK overflow)
        if has_code and section.code_snippet and cursor_y < 1140:
            code_top = cursor_y + 12
            raw_code_lines = [ln for ln in section.code_snippet.splitlines() if ln.strip()][:12]
            desired_code_h = max(210, 84 + len(raw_code_lines) * 38 + 24)
            code_bottom = min(1272, code_top + desired_code_h)
            if code_bottom - code_top >= 150:
                draw.rounded_rectangle(
                    (88, code_top, w - 88, code_bottom),
                    radius=22,
                    fill=palette["code_bg"],
                )
                dot_y = code_top + 22
                for dx, color in enumerate(("#FF5F56", "#FFBD2E", "#27C93F")):
                    cx = 122 + dx * 26
                    draw.ellipse((cx, dot_y, cx + 14, dot_y + 14), fill=color)

                font_code_label = self.get_font(20, mono=True)
                draw.text((w - 250, code_top + 17), "CODE SNIPPET", fill="#8992A8", font=font_code_label)

                font_code = self.get_font(24, mono=True)
                max_code_px = w - 88 - 122 - 28
                cy = code_top + 64
                for cline in raw_code_lines:
                    if cy + 36 > code_bottom - 20:
                        break
                    trimmed = _truncate_line_to_width(draw, cline, font_code, max_width=max_code_px)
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

        bar_y = 1326
        draw.rounded_rectangle((88, bar_y, w - 88, bar_y + 10), radius=5, fill=palette["border"])
        progress_w = int((w - 176) * (card_num / total_cards))
        draw.rounded_rectangle((88, bar_y, 88 + max(24, progress_w), bar_y + 10), radius=5, fill=palette["accent"])

        footer_hint = "觉得有启发欢迎收藏 · 持续更新深度干货" if card_num == total_cards else "继续左滑查看下一章节 →"
        draw.text((88, 1352), footer_hint, fill=palette["muted"], font=font_meta)

        img.save(output_file, format="PNG")
        return img, used_photo

    # ------------------------------------------------------------------
    # 2. Platform-Ratio Cover Generator (16:9, 2.35:1, 1:1, 3:4)
    # ------------------------------------------------------------------

    def render_platform_cover(
        self,
        ir: CanonicalContentIR,
        platform: PlatformId,
        output_dir: Path | str,
    ) -> MediaAsset:
        """Render platform-ratio cover PNG with optional user photo blending and ``preview_data_url``."""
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

        draw.ellipse((int(w * 0.72), -int(h * 0.28), int(w * 1.12), int(h * 0.55)), fill=panel_fill)
        draw.rectangle((0, 0, 14, h), fill=accent_hex)

        pad_x = int(w * 0.075)
        pad_y = int(h * 0.11)

        if platform == PlatformId.XIAOYUZHOU:
            draw.ellipse((w - 380, h - 380, w + 80, h + 80), outline=accent_hex, width=4)
            draw.ellipse((w - 320, h - 320, w + 20, h + 20), outline=panel_fill, width=3)

        # Resolve optional user cover photo for split/album layout
        cover_user_asset, _ = self.resolve_user_images(ir)
        photo_box: tuple[int, int, int, int] | None = None
        framed_photo: Image.Image | None = None

        if cover_user_asset is not None:
            if h <= 500:  # 2.35:1 WeChat MP (1175x500)
                pw_box, ph_box = 368, 376
                px_box, py_box = w - pad_x - pw_box, 62
                framed_photo = self.load_and_frame_user_image(
                    cover_user_asset, (pw_box, ph_box), radius=20, matte_hex=panel_fill
                )
            elif w == h:  # 1:1 Xiaoyuzhou (1080x1080)
                pw_box, ph_box = w - pad_x * 2, 384
                px_box, py_box = pad_x, 548
                framed_photo = self.load_and_frame_user_image(
                    cover_user_asset, (pw_box, ph_box), radius=26, matte_hex=panel_fill
                )
            elif h > w:  # 3:4 Portrait (1080x1440)
                pw_box, ph_box = w - pad_x * 2, 460
                px_box, py_box = pad_x, 760
                framed_photo = self.load_and_frame_user_image(
                    cover_user_asset, (pw_box, ph_box), radius=26, matte_hex=panel_fill
                )
            else:  # 16:9 Landscape (1280x720)
                pw_box, ph_box = 432, 520
                px_box, py_box = w - pad_x - pw_box, 100
                framed_photo = self.load_and_frame_user_image(
                    cover_user_asset, (pw_box, ph_box), radius=24, matte_hex=panel_fill
                )
            if framed_photo is not None:
                photo_box = (px_box, py_box, px_box + pw_box, py_box + ph_box)

        used_photo = framed_photo is not None and photo_box is not None
        if used_photo and framed_photo is not None and photo_box is not None:
            img.paste(framed_photo, (photo_box[0], photo_box[1]), framed_photo)
            rad = 20 if h <= 500 else 24
            draw.rounded_rectangle(photo_box, radius=rad, outline=accent_hex, width=3)
            if cover_user_asset and cover_user_asset.caption:
                self.draw_image_caption_pill(img, photo_box, cover_user_asset.caption)
                draw = ImageDraw.Draw(img)

        text_max_w = (
            int(w * 0.50)
            if (used_photo and w > h)
            else int(w * 0.84)
        )

        # Platform pill badge
        badge_font_size = 22 if h <= 500 else 26
        font_badge = self.get_font(badge_font_size, bold=True)
        bw = int(measure_text_width(draw, badge_label, font_badge)) + 44
        bh = badge_font_size + 22
        draw.rounded_rectangle((pad_x, pad_y, pad_x + bw, pad_y + bh), radius=bh // 2, fill=accent_hex)
        draw.text((pad_x + 22, pad_y + 9), badge_label, fill="#FFFFFF", font=font_badge)

        # Main headline
        if h <= 500:
            title_size = 44 if (used_photo or len(ir.title) > 22) else 46
            max_title_lines = 2
        elif w == h:
            title_size = 52 if used_photo else (64 if len(ir.title) <= 22 else 54)
            max_title_lines = 3 if used_photo else 4
        else:
            title_size = 50 if (used_photo or len(ir.title) > 24) else 60
            max_title_lines = 3

        font_title = self.get_font(title_size, bold=True)
        title_lines = wrap_mixed_text(
            draw,
            ir.title,
            font_title,
            max_width=text_max_w,
            max_lines=max_title_lines,
        )

        cursor_y = pad_y + bh + (26 if h <= 500 else 38)
        for tline in title_lines:
            draw.text((pad_x, cursor_y), tline, fill=ink, font=font_title)
            cursor_y += int(title_size * 1.30)

        # Core thesis subtitle
        sub_size = 23 if h <= 500 else 27
        font_sub = self.get_font(sub_size, bold=False)
        thesis_preview = ir.core_thesis or " · ".join(s.heading for s in ir.sections[:3])
        sub_lines = wrap_mixed_text(
            draw,
            thesis_preview,
            font_sub,
            max_width=min(text_max_w, int(w * 0.80)),
            max_lines=1 if (h <= 500 or (used_photo and w == h)) else 2,
        )
        cursor_y += 12 if h <= 500 else 20
        sub_limit_y = photo_box[1] - 16 if (used_photo and photo_box and w <= h) else (h - pad_y - 36)
        for sline in sub_lines:
            if cursor_y + sub_size < sub_limit_y:
                draw.text((pad_x, cursor_y), sline, fill=muted, font=font_sub)
                cursor_y += int(sub_size * 1.38)

        # Bottom tag bar (pixel-clamped against overflow)
        tag_font = self.get_font(20 if h <= 500 else 22, bold=False)
        tag_y = h - pad_y - (24 if h <= 500 else 30)
        raw_tag_line = "  ·  ".join(f"#{t}" for t in ir.tags[:4]) or "CONTENT SPACE"
        tag_max_w = text_max_w if (used_photo and w > h) else (w - pad_x * 2)
        tag_line = _truncate_line_to_width(draw, raw_tag_line, tag_font, max_width=tag_max_w)
        draw.text((pad_x, tag_y), tag_line, fill=accent_hex if not is_light else muted, font=tag_font)

        cover_path = out_dir / f"{platform.value}_cover.png"
        img.save(cover_path, format="PNG")

        aspect = (
            "2.35:1"
            if platform == PlatformId.WECHAT_MP
            else ("1:1" if platform == PlatformId.XIAOYUZHOU else ("3:4" if h > w else "16:9"))
        )
        return MediaAsset(
            kind="image",
            path=str(cover_path),
            mime_type="image/png",
            width=w,
            height=h,
            caption=f"{platform.value} cover ({aspect}) | {ir.title}",
            metadata={
                "platform": platform.value,
                "aspect_ratio": aspect,
                "source_image_used": used_photo,
                "preview_data_url": encode_preview_data_url(img, max_bytes=ASSET_PREVIEW_MAX_BYTES),
            },
        )

    # ------------------------------------------------------------------
    # 3. WeChat Official Account XSS-Hardened Inline-CSS HTML Compiler
    # ------------------------------------------------------------------

    def compile_wechat_html(
        self,
        ir: CanonicalContentIR,
        adapted_body: str | None = None,
    ) -> str:
        """Compile XSS-sanitized WeChat MP inline-CSS HTML with external http(s) link footnotes."""
        nonce = uuid4().hex[:10]
        footnotes: list[tuple[str, str]] = []
        url_to_index: dict[str, int] = {}

        def register_footnote(label: str, safe_url: str) -> str:
            clean_label = _strip_all_html_tags(label or "").strip() or "延伸阅读链接"
            if clean_label == safe_url:
                clean_label = "延伸阅读链接"
            if safe_url not in url_to_index:
                footnotes.append((clean_label, safe_url))
                url_to_index[safe_url] = len(footnotes)
            idx = url_to_index[safe_url]
            escaped_label = html.escape(clean_label)
            return (
                f"{escaped_label}"
                f'<sup style="color: #d95d39; font-weight: 600; font-size: 12px; margin-left: 2px;">[{idx}]</sup>'
            )

        source_markdown = adapted_body.strip() if adapted_body and adapted_body.strip() else self._ir_to_markdown(ir)

        # Step 1: Stash fenced code blocks & <pre>...</pre> blocks (always html.escaped inside macOS frame)
        code_placeholders: dict[str, str] = {}

        def _stash_code_block(match: re.Match[str]) -> str:
            lang = (match.group(2) or "code").strip()
            code_raw = match.group(3).rstrip("\n")
            token = f"@@WX_{nonce}_CODE_{len(code_placeholders)}@@"
            code_placeholders[token] = self._render_macos_code_html(code_raw, lang)
            return f"\n\n{token}\n\n"

        working = _FENCED_CODE_RE.sub(_stash_code_block, source_markdown)

        def _stash_html_pre(match: re.Match[str]) -> str:
            inner = re.sub(r"</?(?:pre|code)\b[^>]*>", "", match.group(0), flags=re.IGNORECASE)
            unescaped = html.unescape(inner).strip("\n")
            token = f"@@WX_{nonce}_CODE_{len(code_placeholders)}@@"
            code_placeholders[token] = self._render_macos_code_html(unescaped, "code")
            return f"\n\n{token}\n\n"

        working = re.sub(r"<pre\b[^>]*>.*?</pre>", _stash_html_pre, working, flags=re.IGNORECASE | re.DOTALL)

        # Step 2: Sanitize dangerous markup/schemes and stash inline code + http(s) footnotes
        link_tokens: dict[str, str] = {}
        inline_code_tokens: dict[str, str] = {}

        working = self._sanitize_prose_and_stash_links(
            working,
            nonce=nonce,
            register_fn=register_footnote,
            link_tokens=link_tokens,
            inline_code_tokens=inline_code_tokens,
        )

        # Step 3: Render structured blocks into inline-CSS WeChat HTML
        html_blocks: list[str] = []
        clean_doc_title = _strip_all_html_tags(ir.title or "").strip()

        if ir.core_thesis:
            thesis_sanitized = self._sanitize_prose_and_stash_links(
                ir.core_thesis,
                nonce=nonce,
                register_fn=register_footnote,
                link_tokens=link_tokens,
                inline_code_tokens=inline_code_tokens,
            ).strip()
            if thesis_sanitized:
                thesis_html = self._format_inline_markdown(thesis_sanitized, link_tokens, inline_code_tokens)
                html_blocks.append(
                    '<blockquote style="margin: 0 0 26px 0; padding: 16px 20px; '
                    "border-left: 4px solid #d95d39; background-color: #faf6f0; "
                    'border-radius: 0 10px 10px 0; color: #3d352e; line-height: 1.8; font-size: 15px;">'
                    '<div style="font-size: 12px; font-weight: 700; color: #d95d39; '
                    'letter-spacing: 1.2px; margin-bottom: 6px;">CORE THESIS · 核心导读</div>'
                    f'<div style="margin: 0; line-height: 1.8;">{thesis_html}</div>'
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
            formatted = self._format_inline_markdown(joined, link_tokens, inline_code_tokens)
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
                f"{self._format_inline_markdown(item, link_tokens, inline_code_tokens)}</li>"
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
                if not h_text:
                    continue
                if level == 1 and clean_doc_title and h_text.lower() == clean_doc_title.lower():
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
                        f"<span>{self._format_inline_markdown(h_text, link_tokens, inline_code_tokens)}</span></h2>"
                    )
                else:
                    html_blocks.append(
                        '<h3 style="margin: 22px 0 12px 0; padding-left: 10px; '
                        "border-left: 3px solid #d95d39; font-size: 17px; font-weight: 700; "
                        f'color: #1e1b18; line-height: 1.6;">{self._format_inline_markdown(h_text, link_tokens, inline_code_tokens)}</h3>'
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
                if q_text and q_text != _strip_all_html_tags(ir.core_thesis or "").strip():
                    html_blocks.append(
                        '<blockquote style="margin: 16px 0 20px 0; padding: 12px 16px; '
                        "border-left: 3px solid #d95d39; background-color: #f8f5f0; "
                        'color: #554d44; font-size: 15px; line-height: 1.8;">'
                        f"{self._format_inline_markdown(q_text, link_tokens, inline_code_tokens)}</blockquote>"
                    )
                continue

            flush_list()
            para_buf.append(stripped)

        flush_para()
        flush_list()

        # Step 4: Append numbered bottom footnotes section if any external http(s) links were converted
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
    def _sanitize_prose_and_stash_links(
        text: str,
        nonce: str,
        register_fn: Any,
        link_tokens: dict[str, str],
        inline_code_tokens: dict[str, str],
    ) -> str:
        """Protect inline code, strip XSS/HTML tags & non-HTTP URI schemes, and convert HTTP(S) links to footnotes."""
        if not text:
            return ""

        def _stash_icode(match: re.Match[str]) -> str:
            tok = f"@@WX_{nonce}_ICODE_{len(inline_code_tokens)}@@"
            inline_code_tokens[tok] = (
                '<code style="background-color: #f4efe8; color: #c24927; padding: 2px 6px; '
                'border-radius: 4px; font-size: 14px; font-family: Consolas, Monaco, monospace;">'
                f"{html.escape(match.group(1))}</code>"
            )
            return tok

        def _stash_link(rendered_html_fragment: str) -> str:
            tok = f"@@WX_{nonce}_LINK_{len(link_tokens)}@@"
            link_tokens[tok] = rendered_html_fragment
            return tok

        # 1. Protect inline backtick code spans first
        s = _INLINE_CODE_RE.sub(_stash_icode, text)

        # 2. Convergently remove dangerous blocks (<script>...</script>, <svg>...</svg>, <style>...</style>, comments)
        for _ in range(8):
            nxt = _HTML_COMMENT_RE.sub("", s)
            nxt = _DANGEROUS_BLOCK_RE.sub("", nxt)
            nxt = _DANGEROUS_TAG_RE.sub("", nxt)
            if nxt == s:
                break
            s = nxt

        # 3. Handle <a ...>label</a>: footnote strictly safe http(s), strip dangerous schemes (javascript:, data:)
        def _handle_anchor(match: re.Match[str]) -> str:
            attrs, inner = match.group(1) or "", match.group(2) or ""
            clean_label = _strip_all_html_tags(inner).strip()
            href_m = _HREF_ATTR_RE.search(attrs)
            raw_href = (href_m.group(1) or href_m.group(2) or href_m.group(3) or "") if href_m else ""
            safe_url = _normalize_safe_http_url(raw_href)
            if safe_url:
                return _stash_link(register_fn(clean_label or "延伸阅读链接", safe_url))
            return clean_label

        s = _HTML_ANCHOR_ANY_RE.sub(_handle_anchor, s)

        # 4. Strip ALL remaining raw HTML tags (<img onerror=...>, <div onclick=...>, unclosed tails)
        s = _strip_all_html_tags(s)

        # 5. Handle Markdown images ![alt](target) and links [label](target) (with balanced single-level parens!)
        def _handle_md_image(match: re.Match[str]) -> str:
            alt = _strip_all_html_tags(match.group(1)).strip()
            safe_url = _normalize_safe_http_url(match.group(2))
            if safe_url:
                return _stash_link(register_fn(alt or "配图链接", safe_url))
            return alt

        def _handle_md_link(match: re.Match[str]) -> str:
            label = _strip_all_html_tags(match.group(1)).strip()
            safe_url = _normalize_safe_http_url(match.group(2))
            if safe_url:
                return _stash_link(register_fn(label or "延伸阅读链接", safe_url))
            return label

        s = _MD_IMAGE_ANY_RE.sub(_handle_md_image, s)
        s = _MD_LINK_ANY_RE.sub(_handle_md_link, s)

        # 6. Strip any residual raw dangerous URI scheme strings (e.g. bare javascript:alert(1))
        s = re.sub(
            r"(?:javascript|vbscript)\s*:[^\s<>\"')]*|data\s*:\s*text/html[^\s<>\"')]*",
            "",
            s,
            flags=re.IGNORECASE,
        )

        # 7. Convert remaining bare http(s) URLs to footnotes
        def _handle_bare_url(match: re.Match[str]) -> str:
            raw_u = match.group(1)
            safe_url = _normalize_safe_http_url(raw_u)
            if not safe_url:
                return ""
            trailing = raw_u[len(safe_url) :]
            return _stash_link(register_fn("参考链接", safe_url)) + trailing

        s = _BARE_URL_RE.sub(_handle_bare_url, s)
        return s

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
    def _format_inline_markdown(
        text: str,
        link_tokens: dict[str, str],
        inline_code_tokens: dict[str, str] | None = None,
    ) -> str:
        escaped = html.escape(text)
        # Bold **...**
        escaped = re.sub(
            r"\*\*([^*]+)\*\*",
            r'<strong style="color: #1e1b18; font-weight: 700;">\1</strong>',
            escaped,
        )
        if inline_code_tokens:
            for tok, code_frag in inline_code_tokens.items():
                if tok in escaped:
                    escaped = escaped.replace(tok, code_frag)
        for tok, fragment in link_tokens.items():
            if tok in escaped:
                escaped = escaped.replace(tok, fragment)
        return escaped

    @staticmethod
    def _ir_to_markdown(ir: CanonicalContentIR) -> str:
        if ir.sections:
            parts: list[str] = []
            for sec in ir.sections:
                parts.append(f"## {sec.heading}")
                if sec.body_markdown:
                    parts.append(sec.body_markdown)
                elif sec.key_points:
                    parts.extend(f"- {pt}" for pt in sec.key_points)
                parts.append("")
            return "\n".join(parts).strip()
        return (ir.raw_text or ir.title or "").strip()
