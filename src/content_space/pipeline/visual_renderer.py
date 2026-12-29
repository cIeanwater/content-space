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
VIDEO_PLAYER_SAFE_ZONE_RATIO: float = 0.145
VIDEO_PLAYER_MIN_SAFE_PX: int = 104
_DATA_JPEG_PREFIX: str = "data:image/jpeg;base64,"
_PUNCT_PROTECTED_SPAN_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`|https?://\S+)")
_RAW_FILENAME_EXT_RE = re.compile(
    r"(?:^|[/\\])[^/\\\n]{1,120}\."
    r"(?:png|jpe?g|webp|gif|bmp|svg|tiff?|heic|heif|avif|mp4|mov|webm|mkv|avi|m4v|wav|mp3|m4a|aac|ogg|opus|flac|pdf|md|txt|json|zip)"
    r"[?？!！。，,;；\s]*$",
    re.IGNORECASE,
)
_AUTO_CAMERA_STEM_RE = re.compile(
    r"^(?:IMG|DSC|DCIM|PXL|VID|MOV|MVI|Screenshot|CleanShot|Screen[_-]?Shot|sample[_-]?upload|upload|image|photo|asset)"
    r"[_-]?\d[0-9A-Za-z._-]*$",
    re.IGNORECASE,
)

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


def clean_cjk_punctuation(text: str, *, strip_trailing_weak: bool = False) -> str:
    """Eliminate awkward compound CJK punctuation (e.g. ``？；``, ``！；``, ``。，``, ``？。``).

    Preserves fenced/inline code spans, URLs, and standard CJK ellipses ``……``.
    """
    if not text:
        return ""
    parts = _PUNCT_PROTECTED_SPAN_RE.split(text)
    cleaned_parts: list[str] = []
    for idx, seg in enumerate(parts):
        if idx % 2 == 1 or not seg:
            cleaned_parts.append(seg)
            continue
        cur = seg
        for _ in range(3):
            nxt = cur
            # Strong terminal marks (？/！) swallow trailing redundant clause/period marks
            nxt = re.sub(r"([？！])[ \t]*[；，。、：;,.:]+", r"\1", nxt)
            nxt = re.sub(r"([?!])[ \t]*[；，。、;]+", r"\1", nxt)
            # Period 。 swallows trailing redundant commas/semicolons/duplicate periods
            nxt = re.sub(r"。[ \t]*[，；。、,;]+", "。", nxt)
            # Weak clause marks immediately before terminal marks collapse into the terminal mark
            nxt = re.sub(r"[，；、][ \t]*([。？！])", r"\1", nxt)
            # Duplicate weak CJK punctuation collapses cleanly
            nxt = re.sub(r"，[ \t]*[，；、]+", "，", nxt)
            nxt = re.sub(r"；[ \t]*[；，、]+", "；", nxt)
            nxt = re.sub(r"、[ \t]*[、，；]+", "、", nxt)
            nxt = re.sub(r"：[ \t]*[：，；。]+", "：", nxt)
            nxt = re.sub(r"？{2,}", "？", nxt)
            nxt = re.sub(r"！{2,}", "！", nxt)
            if nxt == cur:
                break
            cur = nxt
        cleaned_parts.append(cur)

    out = "".join(cleaned_parts)
    if strip_trailing_weak:
        out = out.rstrip(" ，,；;、：:")
    return out


def is_raw_filename_caption(caption: str | None) -> bool:
    """Return True when ``caption`` is a raw filename, path, URL, or camera stem rather than editorial copy."""
    raw = (caption or "").strip()
    if not raw:
        return True
    if raw.lower().startswith(("http://", "https://", "file://", "data:")):
        return True
    if re.match(r"^[A-Za-z]:[/\\]", raw):
        return True
    if _RAW_FILENAME_EXT_RE.search(raw):
        return True
    if _AUTO_CAMERA_STEM_RE.match(raw):
        return True
    return False


def normalize_editorial_caption(caption: str | None) -> str:
    """Return a clean human editorial caption, or ``""`` if ``caption`` looks like a raw filename/path."""
    raw = (caption or "").strip()
    if not raw or is_raw_filename_caption(raw):
        return ""
    return clean_cjk_punctuation(raw, strip_trailing_weak=True).strip()


def normalize_editorial_hook(text: str | None, max_len: int | None = None) -> str:
    """Normalize core thesis / subtitle hooks to clean terminal punctuation without mid-word truncation."""
    raw = clean_cjk_punctuation((text or "").strip())
    if not raw:
        return ""
    # Strip ugly leading ellipsis fragments (e.g. "...把今天想")
    s = re.sub(r"^(?:\.{2,}|…+)\s*", "", raw).strip()
    s = re.sub(r"\.{3,}", "…", s)
    if not s:
        return ""

    is_cjk = bool(re.search(r"[\u4e00-\u9fff]", s))

    if max_len is not None and max_len > 4 and len(s) > max_len:
        window = s[:max_len]
        min_pos = max(4, int(max_len * 0.52))
        best_terminal = -1
        for sep in ("。", "！", "？", ". ", "! ", "? "):
            pos = window.rfind(sep)
            if pos >= min_pos:
                best_terminal = max(best_terminal, pos + len(sep.rstrip()))
        if best_terminal > 0:
            s = window[:best_terminal].strip()
        else:
            best_clause = -1
            for sep in ("；", "，", "、", "：", "; ", ", ", " "):
                pos = window.rfind(sep)
                if pos >= min_pos:
                    best_clause = max(best_clause, pos)
            if best_clause > 0:
                s = window[:best_clause].rstrip(" ，,；;、：:—-") + "…"
            else:
                s = window[: max_len - 1].rstrip(" ，,；;、：:—-") + "…"

    # Normalize trailing weak clause punctuation (; / ； / , / ， / 、) to clean terminal punctuation
    if re.search(r"[；;，,、：:]+$", s):
        s = re.sub(r"[；;，,、：:]+$", "。" if is_cjk else ".", s)
    s = re.sub(r"\.{2,}$", "…", s)
    return clean_cjk_punctuation(s)


def _norm_heading_match_key(text: str) -> str:
    """Normalize a heading/title for duplicate-title detection in WeChat HTML compilation."""
    s = _strip_all_html_tags(text or "").strip().lower()
    s = re.sub(r"^#+\s*", "", s)
    s = re.sub(r"[\s\W_]+", "", s, flags=re.UNICODE)
    return s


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

    def resolve_valid_user_images(self, ir: CanonicalContentIR) -> list[MediaAsset]:
        """Return all valid, decodable local image ``MediaAsset``s from ``ir.source_assets`` in order."""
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
        return valid

    def resolve_user_images(
        self,
        ir: CanonicalContentIR,
    ) -> tuple[MediaAsset | None, dict[int, MediaAsset]]:
        """Resolve valid, decodable local image ``MediaAsset``s into ``(cover_asset, {sec_idx: asset})``."""
        valid = self.resolve_valid_user_images(ir)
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

        sec_count = max(1, len(ir.sections))
        if not section_map:
            if len(valid) >= sec_count + 1:
                for idx in range(sec_count):
                    section_map[idx] = valid[idx + 1]
            elif len(valid) >= 2:
                for idx in range(sec_count):
                    section_map[idx] = valid[idx % len(valid)]
            else:
                for idx, asset in enumerate(valid[:sec_count]):
                    section_map[idx] = asset
        elif len(valid) >= 2:
            for idx in range(sec_count):
                if idx not in section_map:
                    section_map[idx] = valid[idx % len(valid)]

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
        """Render a compact glassmorphism caption badge only for genuine editorial captions (never raw filenames)."""
        clean_cap = normalize_editorial_caption(caption)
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

    def _draw_slide_progress_pills(
        self,
        draw: ImageDraw.ImageDraw,
        *,
        x0: int,
        x1: int,
        y: int,
        current_card: int,
        total_cards: int,
        active_fill: str,
        inactive_fill: str,
        pill_h: int = 10,
    ) -> None:
        """Draw crisp discrete magazine slide progress pills across ``[x0, x1]``."""
        count = max(1, total_cards)
        gap = 12 if count <= 6 else 8
        avail_w = max(60, x1 - x0 - gap * (count - 1))
        seg_w = max(18, avail_w // count)
        cur_x = x0
        for idx in range(1, count + 1):
            end_x = x1 if idx == count else (cur_x + seg_w)
            is_done_or_active = idx <= current_card
            draw.rounded_rectangle(
                (cur_x, y, end_x, y + pill_h),
                radius=pill_h // 2,
                fill=active_fill if is_done_or_active else inactive_fill,
            )
            cur_x = end_x + gap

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

        clean_title = clean_cjk_punctuation(ir.title, strip_trailing_weak=True) or "精选知识图卡"
        clean_thesis = normalize_editorial_hook(ir.core_thesis or clean_title)

        # Ambient magazine aura + tactile layered card sheet with soft shadow offset
        draw.ellipse((720, -140, 1220, 360), fill=palette["accent_soft"])
        draw.ellipse((-180, 1080, 300, 1560), fill=palette["callout_bg"])
        draw.rounded_rectangle((46, 52, w - 34, h - 34), radius=40, fill=palette["border"])
        draw.rounded_rectangle(
            (40, 42, w - 40, h - 42),
            radius=40,
            fill=palette["card_bg"],
            outline=palette["border"],
            width=3,
        )

        margin_x = 96
        content_w = w - margin_x * 2

        # Top editorial masthead bar + page counter pill
        draw.rounded_rectangle((margin_x, 96, margin_x + 116, 106), radius=5, fill=palette["accent"])
        draw.line((margin_x + 132, 101, w - margin_x, 101), fill=palette["border"], width=2)

        font_pill = self.get_font(27, bold=True)
        font_meta = self.get_font(25, bold=False)
        page_label = f"01 / {total_cards:02d}"
        page_text_w = int(measure_text_width(draw, page_label, font_pill))
        page_pill_w = page_text_w + 44
        page_pill_x0 = w - margin_x - page_pill_w
        draw.rounded_rectangle(
            (page_pill_x0, 138, w - margin_x, 194),
            radius=28,
            fill=palette["callout_bg"],
            outline=palette["border"],
            width=2,
        )
        draw.text((page_pill_x0 + 22, 149), page_label, fill=palette["ink"], font=font_pill)

        raw_primary_tag = clean_cjk_punctuation(
            f"#{ir.tags[0]}" if ir.tags else "#深度精选",
            strip_trailing_weak=True,
        )
        max_pill_text_w = max(180, int(page_pill_x0 - 24 - margin_x - 52))
        primary_tag = _truncate_line_to_width(draw, raw_primary_tag, font_pill, max_width=max_pill_text_w)
        pill_w = int(measure_text_width(draw, primary_tag, font_pill)) + 52
        draw.rounded_rectangle((margin_x, 138, margin_x + pill_w, 194), radius=28, fill=palette["accent"])
        draw.text((margin_x + 26, 149), primary_tag, fill=palette.get("accent_ink", "#FFFFFF"), font=font_pill)

        hero_img = self.load_and_frame_user_image(
            user_asset,
            target_size=(content_w, 356),
            radius=26,
            matte_hex=palette["callout_bg"],
        )
        used_photo = hero_img is not None

        if used_photo and hero_img is not None:
            title_font_size = 62 if len(clean_title) <= 22 else 52
            font_title = self.get_font(title_font_size, bold=True)
            title_lines = wrap_mixed_text(draw, clean_title, font_title, max_width=content_w, max_lines=3)
            cursor_y = 236
            line_step = int(title_font_size * 1.34)
            for l_idx, line in enumerate(title_lines):
                if l_idx == 0:
                    hl_w = min(content_w, int(measure_text_width(draw, line, font_title)) + 16)
                    hl_top = cursor_y + int(title_font_size * 0.62)
                    draw.rounded_rectangle(
                        (margin_x - 6, hl_top, margin_x + hl_w, hl_top + 22),
                        radius=8,
                        fill=palette["accent_soft"],
                    )
                draw.text((margin_x, cursor_y), line, fill=palette["ink"], font=font_title)
                cursor_y += line_step

            cursor_y += 10
            draw.rounded_rectangle((margin_x, cursor_y, margin_x + 96, cursor_y + 8), radius=4, fill=palette["accent"])
            draw.ellipse((margin_x + 110, cursor_y - 2, margin_x + 122, cursor_y + 10), fill=palette["accent"])
            hero_top = cursor_y + 30
            draw.rounded_rectangle(
                (margin_x + 6, hero_top + 8, w - margin_x + 6, hero_top + 364),
                radius=26,
                fill=palette["border"],
            )
            img.paste(hero_img, (margin_x, hero_top), hero_img)
            draw.rounded_rectangle(
                (margin_x, hero_top, w - margin_x, hero_top + 356),
                radius=26,
                outline=palette["border"],
                width=3,
            )
            if user_asset and user_asset.caption:
                self.draw_image_caption_pill(
                    img,
                    (margin_x, hero_top, w - margin_x, hero_top + 356),
                    clean_cjk_punctuation(user_asset.caption),
                )
                draw = ImageDraw.Draw(img)
            box_top = hero_top + 384
        else:
            title_font_size = 72 if len(clean_title) <= 22 else (62 if len(clean_title) <= 36 else 54)
            font_title = self.get_font(title_font_size, bold=True)
            title_lines = wrap_mixed_text(draw, clean_title, font_title, max_width=content_w, max_lines=4)
            cursor_y = 268
            line_step = int(title_font_size * 1.38)
            for l_idx, line in enumerate(title_lines):
                if l_idx in (0, len(title_lines) - 1) and (l_idx == 0 or len(title_lines) >= 3):
                    hl_w = min(content_w, int(measure_text_width(draw, line, font_title)) + 16)
                    hl_top = cursor_y + int(title_font_size * 0.64)
                    draw.rounded_rectangle(
                        (margin_x - 6, hl_top, margin_x + hl_w, hl_top + 24),
                        radius=9,
                        fill=palette["accent_soft"],
                    )
                draw.text((margin_x, cursor_y), line, fill=palette["ink"], font=font_title)
                cursor_y += line_step

            cursor_y += 24
            draw.rounded_rectangle((margin_x, cursor_y, margin_x + 108, cursor_y + 8), radius=4, fill=palette["accent"])
            draw.ellipse((margin_x + 124, cursor_y - 2, margin_x + 136, cursor_y + 10), fill=palette["accent"])
            box_top = max(cursor_y + 52, 690)

        # Editorial Highlighter Callout Box
        font_callout_label = self.get_font(24 if used_photo else 25, bold=True)
        thesis_font_size = 32 if used_photo else 35
        thesis_step = 46 if used_photo else 52
        font_thesis = self.get_font(thesis_font_size, bold=False)

        avail_h = max(140, 1180 - box_top)
        max_thesis_lines = max(2, min(5, (avail_h - 102) // thesis_step))
        thesis_lines = wrap_mixed_text(draw, clean_thesis, font_thesis, max_width=w - 284, max_lines=max_thesis_lines)
        box_height = 96 + len(thesis_lines) * thesis_step + 28
        box_bottom = min(box_top + box_height, 1184)

        draw.rounded_rectangle(
            (margin_x, box_top, w - margin_x, box_bottom),
            radius=28,
            fill=palette["callout_bg"],
            outline=palette["border"],
            width=2,
        )
        draw.rounded_rectangle((margin_x, box_top + 18, margin_x + 12, box_bottom - 18), radius=6, fill=palette["accent"])

        # Highlighter badge inside callout box
        lbl_text = "CORE INSIGHT · 核心洞察"
        lbl_w = int(measure_text_width(draw, lbl_text, font_callout_label)) + 32
        draw.rounded_rectangle(
            (margin_x + 36, box_top + 22, margin_x + 36 + lbl_w, box_top + 64),
            radius=12,
            fill=palette["accent_soft"],
        )
        draw.text((margin_x + 52, box_top + 27), lbl_text, fill=palette["accent"], font=font_callout_label)

        ty = box_top + 80
        for tline in thesis_lines:
            if ty + thesis_font_size > box_bottom - 14:
                break
            draw.text((margin_x + 40, ty), tline, fill=palette["ink"], font=font_thesis)
            ty += thesis_step

        # Tag chips row
        chip_y = 1212
        chip_x = margin_x
        font_chip = self.get_font(23, bold=False)
        for tag in ir.tags[:4]:
            clean_tag = clean_cjk_punctuation(tag, strip_trailing_weak=True)
            if not clean_tag:
                continue
            label = _truncate_line_to_width(draw, f"#{clean_tag}", font_chip, max_width=320)
            cw = int(measure_text_width(draw, label, font_chip)) + 36
            if chip_x + cw > w - margin_x:
                break
            draw.rounded_rectangle(
                (chip_x, chip_y, chip_x + cw, chip_y + 44),
                radius=22,
                fill=palette["bg"],
                outline=palette["border"],
                width=2,
            )
            draw.text((chip_x + 18, chip_y + 8), label, fill=palette["muted"], font=font_chip)
            chip_x += cw + 14

        # Segmented progress pills + swipe cue footer
        self._draw_slide_progress_pills(
            draw,
            x0=margin_x,
            x1=w - margin_x,
            y=1286,
            current_card=1,
            total_cards=total_cards,
            active_fill=palette["accent"],
            inactive_fill=palette["border"],
            pill_h=10,
        )
        draw.text((margin_x, 1320), "CONTENT SPACE · 跨模态知识图卡", fill=palette["muted"], font=font_meta)
        swipe_text = f"左滑看 {total_cards - 1} 张核心拆解 →"
        sw = measure_text_width(draw, swipe_text, font_pill)
        draw.text((w - margin_x - sw, 1318), swipe_text, fill=palette["accent"], font=font_pill)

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

        clean_doc_title = clean_cjk_punctuation(ir.title, strip_trailing_weak=True)
        clean_heading = clean_cjk_punctuation(section.heading, strip_trailing_weak=True) or f"核心章节 {section_num}"

        # Layered magazine card frame
        draw.rounded_rectangle((46, 52, w - 34, h - 34), radius=38, fill=palette["border"])
        draw.rounded_rectangle(
            (40, 42, w - 40, h - 42),
            radius=38,
            fill=palette["bg"],
            outline=palette["border"],
            width=3,
        )

        margin_x = 92
        content_w = w - margin_x * 2

        font_meta = self.get_font(24, bold=False)
        font_badge = self.get_font(25, bold=True)
        short_doc = clean_doc_title if len(clean_doc_title) <= 22 else clean_doc_title[:21] + "…"
        draw.text((margin_x, 88), short_doc, fill=palette["muted"], font=font_meta)

        pg_text = f"{card_num:02d} / {total_cards:02d}"
        pg_w = int(measure_text_width(draw, pg_text, font_badge))
        pg_pill_w = pg_w + 38
        draw.rounded_rectangle(
            (w - margin_x - pg_pill_w, 78, w - margin_x, 124),
            radius=23,
            fill=palette["card_bg"],
            outline=palette["border"],
            width=2,
        )
        draw.text((w - margin_x - pg_pill_w + 19, 85), pg_text, fill=palette["accent"], font=font_badge)
        draw.line((margin_x, 142, w - margin_x, 142), fill=palette["border"], width=2)

        part_label = f"PART {section_num:02d}"
        pw = int(measure_text_width(draw, part_label, font_badge)) + 44
        draw.rounded_rectangle((margin_x, 172, margin_x + pw, 222), radius=14, fill=palette["accent"])
        draw.text((margin_x + 22, 182), part_label, fill=palette.get("accent_ink", "#FFFFFF"), font=font_badge)

        font_heading = self.get_font(48, bold=True)
        heading_lines = wrap_mixed_text(draw, clean_heading, font_heading, max_width=content_w, max_lines=2)
        cursor_y = 248
        for h_idx, hline in enumerate(heading_lines):
            if h_idx == 0:
                hl_w = min(content_w, int(measure_text_width(draw, hline, font_heading)) + 14)
                hl_top = cursor_y + 34
                draw.rounded_rectangle(
                    (margin_x - 4, hl_top, margin_x + hl_w, hl_top + 18),
                    radius=7,
                    fill=palette["accent_soft"],
                )
            draw.text((margin_x, cursor_y), hline, fill=palette["ink"], font=font_heading)
            cursor_y += 66

        cursor_y += 18

        sec_photo = self.load_and_frame_user_image(
            user_asset,
            target_size=(content_w, 272),
            radius=22,
            matte_hex=palette["card_bg"],
        )
        used_photo = sec_photo is not None
        if used_photo and sec_photo is not None:
            img.paste(sec_photo, (margin_x, cursor_y), sec_photo)
            draw.rounded_rectangle(
                (margin_x, cursor_y, w - margin_x, cursor_y + 272),
                radius=22,
                outline=palette["border"],
                width=2,
            )
            if user_asset and user_asset.caption:
                self.draw_image_caption_pill(
                    img,
                    (margin_x, cursor_y, w - margin_x, cursor_y + 272),
                    clean_cjk_punctuation(user_asset.caption),
                )
                draw = ImageDraw.Draw(img)
            cursor_y += 296

        raw_points = section.key_points[:4] if section.key_points else [section.narration_text or clean_heading]
        points = [clean_cjk_punctuation(pt) for pt in raw_points if clean_cjk_punctuation(pt)]
        if not points:
            points = [clean_heading]
        has_code = bool(section.code_snippet)
        max_points = (2 if used_photo else 3) if has_code else (3 if used_photo else 4)
        points = points[:max_points]

        font_num = self.get_font(27, bold=True)
        font_point = self.get_font(31 if used_photo else 33, bold=False)

        for p_idx, point in enumerate(points, start=1):
            p_lines = wrap_mixed_text(
                draw,
                point,
                font_point,
                max_width=w - 312,
                max_lines=2 if used_photo else 3,
            )
            card_h = max(114, 48 + len(p_lines) * 46)
            if cursor_y + card_h > (984 if has_code else 1224):
                break

            # Subtle card drop-shadow + crisp editorial card box
            draw.rounded_rectangle(
                (margin_x + 4, cursor_y + 5, w - margin_x + 4, cursor_y + card_h + 5),
                radius=22,
                fill=palette["border"],
            )
            draw.rounded_rectangle(
                (margin_x, cursor_y, w - margin_x, cursor_y + card_h),
                radius=22,
                fill=palette["card_bg"],
                outline=palette["border"],
                width=2,
            )
            draw.rounded_rectangle(
                (margin_x, cursor_y + 20, margin_x + 8, cursor_y + card_h - 20),
                radius=4,
                fill=palette["accent"],
            )
            badge_cx = margin_x + 30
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
                draw.text((margin_x + 112, py), pline, fill=palette["ink"], font=font_point)
                py += 46

            cursor_y += card_h + 20

        # Optional sleek macOS dark code snippet preview box
        if has_code and section.code_snippet and cursor_y < 1130:
            code_top = cursor_y + 10
            raw_code_lines = [ln for ln in section.code_snippet.splitlines() if ln.strip()][:12]
            desired_code_h = max(206, 84 + len(raw_code_lines) * 38 + 24)
            code_bottom = min(1258, code_top + desired_code_h)
            if code_bottom - code_top >= 150:
                draw.rounded_rectangle(
                    (margin_x, code_top, w - margin_x, code_bottom),
                    radius=22,
                    fill=palette["code_bg"],
                )
                dot_y = code_top + 22
                for dx, color in enumerate(("#FF5F56", "#FFBD2E", "#27C93F")):
                    cx = margin_x + 32 + dx * 26
                    draw.ellipse((cx, dot_y, cx + 14, dot_y + 14), fill=color)

                font_code_label = self.get_font(20, mono=True)
                draw.text((w - 254, code_top + 17), "CODE SNIPPET", fill="#8992A8", font=font_code_label)

                font_code = self.get_font(24, mono=True)
                max_code_px = w - margin_x * 2 - 60
                cy = code_top + 64
                for cline in raw_code_lines:
                    if cy + 36 > code_bottom - 20:
                        break
                    trimmed = _truncate_line_to_width(draw, cline, font_code, max_width=max_code_px)
                    draw.text((margin_x + 32, cy), trimmed, fill=palette["code_fg"], font=font_code)
                    cy += 38
        elif cursor_y < 1052 and section.narration_text:
            clean_note = clean_cjk_punctuation(section.narration_text)
            note_top = max(cursor_y + 16, 1014)
            font_note_lbl = self.get_font(23, bold=True)
            font_note = self.get_font(28, bold=False)
            n_lines = wrap_mixed_text(draw, clean_note, font_note, max_width=w - 268, max_lines=3)
            note_bottom = min(1258, note_top + 78 + len(n_lines) * 42 + 24)
            if note_bottom - note_top >= 130:
                draw.rounded_rectangle(
                    (margin_x, note_top, w - margin_x, note_bottom),
                    radius=22,
                    fill=palette["callout_bg"],
                    outline=palette["border"],
                    width=2,
                )
                draw.rounded_rectangle(
                    (margin_x, note_top + 16, margin_x + 10, note_bottom - 16),
                    radius=5,
                    fill=palette["accent"],
                )
                lbl_note = "KEY TAKEAWAY · 本节小结"
                ln_w = int(measure_text_width(draw, lbl_note, font_note_lbl)) + 28
                draw.rounded_rectangle(
                    (margin_x + 28, note_top + 18, margin_x + 28 + ln_w, note_top + 56),
                    radius=10,
                    fill=palette["accent_soft"],
                )
                draw.text((margin_x + 42, note_top + 22), lbl_note, fill=palette["accent"], font=font_note_lbl)
                ny = note_top + 68
                for nl in n_lines:
                    if ny + 38 > note_bottom - 14:
                        break
                    draw.text((margin_x + 32, ny), nl, fill=palette["ink"], font=font_note)
                    ny += 42

        # Discrete segmented slide progress pills
        self._draw_slide_progress_pills(
            draw,
            x0=margin_x,
            x1=w - margin_x,
            y=1292,
            current_card=card_num,
            total_cards=total_cards,
            active_fill=palette["accent"],
            inactive_fill=palette["border"],
            pill_h=10,
        )

        footer_hint = "觉得有启发欢迎收藏 · 持续更新深度干货" if card_num == total_cards else "继续左滑查看下一章节 →"
        draw.text((margin_x, 1326), footer_hint, fill=palette["muted"], font=font_meta)

        img.save(output_file, format="PNG")
        return img, used_photo

    # ------------------------------------------------------------------
    # 2. Art-Directed Platform-Ratio Cover Generator (16:9, 2.35:1, 1:1, 3:4)
    # ------------------------------------------------------------------

    def render_platform_cover(
        self,
        ir: CanonicalContentIR,
        platform: PlatformId,
        output_dir: Path | str,
    ) -> MediaAsset:
        """Render an ecosystem-distinct art-directed cover PNG with ``preview_data_url``."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        w, h = _PLATFORM_DIMENSIONS.get(platform, (1280, 720))
        clean_title = clean_cjk_punctuation(ir.title, strip_trailing_weak=True) or "精选内容"
        raw_thesis = ir.core_thesis or " · ".join(s.heading for s in ir.sections[:3]) or clean_title
        clean_thesis = normalize_editorial_hook(raw_thesis)
        clean_tags = [
            t
            for t in (clean_cjk_punctuation(tag, strip_trailing_weak=True) for tag in ir.tags[:4])
            if t
        ]
        cover_user_asset, _ = self.resolve_user_images(ir)

        if platform in (PlatformId.BILIBILI, PlatformId.YOUTUBE):
            img, used_photo = self._draw_cinema_video_cover(
                w=w,
                h=h,
                platform=platform,
                title=clean_title,
                thesis=clean_thesis,
                tags=clean_tags,
                user_asset=cover_user_asset,
            )
            safe_bottom_px = max(VIDEO_PLAYER_MIN_SAFE_PX, int(round(h * VIDEO_PLAYER_SAFE_ZONE_RATIO)))
        elif platform == PlatformId.XIAOYUZHOU:
            img, used_photo = self._draw_podcast_album_cover(
                w=w,
                h=h,
                title=clean_title,
                thesis=clean_thesis,
                tags=clean_tags,
                section_count=max(1, len(ir.sections)),
                user_asset=cover_user_asset,
            )
            safe_bottom_px = 0
        elif platform == PlatformId.WECHAT_MP:
            img, used_photo = self._draw_wechat_magazine_banner(
                w=w,
                h=h,
                title=clean_title,
                thesis=clean_thesis,
                tags=clean_tags,
                sections=list(ir.sections[:3]),
                user_asset=cover_user_asset,
            )
            safe_bottom_px = 0
        elif platform == PlatformId.ZHIHU:
            img, used_photo = self._draw_zhihu_column_cover(
                w=w,
                h=h,
                title=clean_title,
                thesis=clean_thesis,
                tags=clean_tags,
                user_asset=cover_user_asset,
            )
            safe_bottom_px = 0
        elif platform == PlatformId.CSDN:
            img, used_photo = self._draw_csdn_developer_cover(
                w=w,
                h=h,
                title=clean_title,
                thesis=clean_thesis,
                tags=clean_tags,
                user_asset=cover_user_asset,
            )
            safe_bottom_px = 0
        elif platform == PlatformId.X:
            img, used_photo = self._draw_x_social_cover(
                w=w,
                h=h,
                title=clean_title,
                thesis=clean_thesis,
                tags=clean_tags,
                section_count=max(2, len(ir.sections) + 1),
                user_asset=cover_user_asset,
            )
            safe_bottom_px = 0
        else:
            # 3:4 Portrait lifestyle poster (Xiaohongshu)
            cover_file = out_dir / f"{platform.value}_cover.png"
            img, used_photo = self._draw_xhs_cover_card(
                ir=ir,
                output_file=cover_file,
                palette=_THEMES["editorial_warm"],
                total_cards=max(2, len(ir.sections) + 1),
                user_asset=cover_user_asset,
            )
            safe_bottom_px = 0

        cover_path = out_dir / f"{platform.value}_cover.png"
        img.save(cover_path, format="PNG")

        aspect = (
            "2.35:1"
            if platform == PlatformId.WECHAT_MP
            else ("1:1" if platform == PlatformId.XIAOYUZHOU else ("3:4" if h > w else "16:9"))
        )
        meta: dict[str, Any] = {
            "platform": platform.value,
            "aspect_ratio": aspect,
            "art_direction": platform.value,
            "source_image_used": used_photo,
            "preview_data_url": encode_preview_data_url(img, max_bytes=ASSET_PREVIEW_MAX_BYTES),
        }
        if safe_bottom_px > 0:
            meta["safe_zone_bottom_px"] = safe_bottom_px

        return MediaAsset(
            kind="image",
            path=str(cover_path),
            mime_type="image/png",
            width=w,
            height=h,
            caption=f"{platform.value} cover ({aspect}) | {clean_title}",
            metadata=meta,
        )

    def _draw_cinema_video_cover(
        self,
        *,
        w: int,
        h: int,
        platform: PlatformId,
        title: str,
        thesis: str,
        tags: list[str],
        user_asset: MediaAsset | None,
    ) -> tuple[Image.Image, bool]:
        """High-impact 16:9 cinema cover for Bilibili & YouTube with strict 14% bottom player safe zone."""
        is_bili = platform == PlatformId.BILIBILI
        bg_rgb = (12, 16, 28, 255) if is_bili else (11, 12, 16, 255)
        accent_hex = "#FB7299" if is_bili else "#FF2E24"
        accent_rgb = (251, 114, 153) if is_bili else (255, 46, 36)
        sec_rgb = (35, 173, 229) if is_bili else (245, 158, 11)
        badge_label = "BILIBILI · 深度视频" if is_bili else "YOUTUBE · DEEP DIVE"

        # Strict 14.5% (>=104px on 720p) bottom player-controls safe zone: ZERO text/tags/boxes below safe_y_max
        safe_bottom_px = max(VIDEO_PLAYER_MIN_SAFE_PX, int(round(h * VIDEO_PLAYER_SAFE_ZONE_RATIO)))
        safe_y_max = h - safe_bottom_px  # 616 on 720p

        base = Image.new("RGBA", (w, h), bg_rgb)
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)

        if is_bili:
            odraw.ellipse((int(w * 0.56), -160, int(w * 1.12), int(h * 0.62)), fill=(*accent_rgb, 44))
            odraw.ellipse((-180, int(h * 0.18), int(w * 0.42), int(h * 0.92)), fill=(*sec_rgb, 28))
            odraw.rectangle((0, 0, w, 8), fill=(*accent_rgb, 255))
            # Cinema viewfinder L-brackets strictly inside [36..safe_y_max - 14]
            bracket_bot = safe_y_max - 14
            for bx, by, dx, dy in (
                (44, 32, 26, 26),
                (w - 44, 32, -26, 26),
                (44, bracket_bot, 26, -26),
                (w - 44, bracket_bot, -26, -26),
            ):
                odraw.line((bx, by, bx + dx, by), fill=(*accent_rgb, 140), width=3)
                odraw.line((bx, by, bx, by + dy), fill=(*accent_rgb, 140), width=3)
        else:
            odraw.polygon(
                [(int(w * 0.62), 0), (w, 0), (w, int(h * 0.78)), (int(w * 0.46), int(h * 0.78))],
                fill=(*accent_rgb, 28),
            )
            odraw.ellipse((int(w * 0.72), -120, int(w * 1.16), int(h * 0.52)), fill=(*sec_rgb, 30))
            odraw.rectangle((0, 0, 12, safe_y_max - 12), fill=(*accent_rgb, 255))

        img = Image.alpha_composite(base, overlay).convert("RGB")
        draw = ImageDraw.Draw(img)

        pad_x = 76
        top_y = 52

        # Optional right-hand framed hero photo strictly above safe_y_max
        photo_box: tuple[int, int, int, int] | None = None
        framed_photo: Image.Image | None = None
        if user_asset is not None:
            pw_box = 420
            ph_box = min(460, safe_y_max - 124)
            px_box = w - pad_x - pw_box
            py_box = 118
            framed_photo = self.load_and_frame_user_image(
                user_asset,
                (pw_box, ph_box),
                radius=22,
                matte_hex="#1A2133",
            )
            if framed_photo is not None:
                photo_box = (px_box, py_box, px_box + pw_box, py_box + ph_box)

        used_photo = framed_photo is not None and photo_box is not None
        if used_photo and framed_photo is not None and photo_box is not None:
            img.paste(framed_photo, (photo_box[0], photo_box[1]), framed_photo)
            draw.rounded_rectangle(photo_box, radius=22, outline=accent_hex, width=3)
            if user_asset and user_asset.caption:
                self.draw_image_caption_pill(img, photo_box, clean_cjk_punctuation(user_asset.caption))
                draw = ImageDraw.Draw(img)

        # Top header bar: Play emblem + Platform Badge + Top Tag Chips (kept in upper zone!)
        font_badge = self.get_font(23, bold=True)
        emblem_w = 48
        draw.rounded_rectangle((pad_x, top_y, pad_x + emblem_w, top_y + 42), radius=12, fill=accent_hex)
        # Vector play triangle inside emblem
        tri_cx = pad_x + 19
        tri_cy = top_y + 12
        draw.polygon([(tri_cx, tri_cy), (tri_cx, tri_cy + 18), (tri_cx + 15, tri_cy + 9)], fill="#FFFFFF")

        bw = int(measure_text_width(draw, badge_label, font_badge)) + 36
        bx0 = pad_x + emblem_w + 12
        draw.rounded_rectangle(
            (bx0, top_y, bx0 + bw, top_y + 42),
            radius=21,
            fill="#1A2234" if is_bili else "#1B1D24",
            outline=accent_hex,
            width=2,
        )
        draw.text((bx0 + 18, top_y + 7), badge_label, fill="#FFFFFF", font=font_badge)

        # Top-right tag pills (safe from bottom player controls)
        font_tag = self.get_font(20, bold=False)
        tag_cursor_x = bx0 + bw + 18
        for tag in tags[:3]:
            t_lbl = _truncate_line_to_width(draw, f"#{tag}", font_tag, max_width=210)
            tw = int(measure_text_width(draw, t_lbl, font_tag)) + 28
            if tag_cursor_x + tw > w - pad_x:
                break
            draw.rounded_rectangle(
                (tag_cursor_x, top_y + 3, tag_cursor_x + tw, top_y + 39),
                radius=18,
                fill="#151C2C" if is_bili else "#181A20",
                outline="#2D384F" if is_bili else "#2C303A",
                width=1,
            )
            draw.text((tag_cursor_x + 14, top_y + 8), t_lbl, fill="#CBD5E1", font=font_tag)
            tag_cursor_x += tw + 10

        text_max_w = (w - pad_x * 2 - 456) if used_photo else (w - pad_x * 2 - 40)

        # High-impact cinema headline
        title_size = 52 if (used_photo or len(title) > 22) else 64
        font_title = self.get_font(title_size, bold=True)
        title_lines = wrap_mixed_text(draw, title, font_title, max_width=text_max_w, max_lines=3)

        cursor_y = 132
        line_step = int(title_size * 1.28)
        for idx, tline in enumerate(title_lines):
            if idx == 0:
                hl_w = min(text_max_w, int(measure_text_width(draw, tline, font_title)) + 20)
                hl_y = cursor_y + int(title_size * 0.68)
                draw.rounded_rectangle(
                    (pad_x - 4, hl_y, pad_x + hl_w, hl_y + 16),
                    radius=6,
                    fill="#5C243B" if is_bili else "#5B1917",
                )
            draw.text((pad_x, cursor_y), tline, fill="#F8FAFC", font=font_title)
            cursor_y += line_step

        cursor_y += 14
        draw.rounded_rectangle((pad_x, cursor_y, pad_x + 104, cursor_y + 7), radius=3, fill=accent_hex)
        sec_hex = "#23ADE5" if is_bili else "#F59E0B"
        draw.rounded_rectangle((pad_x + 114, cursor_y, pad_x + 146, cursor_y + 7), radius=3, fill=sec_hex)
        cursor_y += 26

        # Structured cinema callout strip strictly bounded above safe_y_max (<= 606)
        font_sub = self.get_font(25 if used_photo else 27, bold=False)
        avail_sub_h = (safe_y_max - 16) - cursor_y
        if avail_sub_h >= 72:
            max_sub_lines = 2 if avail_sub_h >= 118 else 1
            sub_lines = wrap_mixed_text(
                draw,
                thesis,
                font_sub,
                max_width=text_max_w - 44,
                max_lines=max_sub_lines,
            )
            if sub_lines:
                strip_h = min(avail_sub_h, 30 + len(sub_lines) * 38)
                strip_bot = min(safe_y_max - 12, cursor_y + strip_h)
                draw.rounded_rectangle(
                    (pad_x, cursor_y, pad_x + text_max_w, strip_bot),
                    radius=16,
                    fill="#141B2B" if is_bili else "#16181F",
                    outline="#27324A" if is_bili else "#2A2E39",
                    width=2,
                )
                draw.rounded_rectangle(
                    (pad_x, cursor_y + 10, pad_x + 8, strip_bot - 10),
                    radius=4,
                    fill=accent_hex,
                )
                sy = cursor_y + 14
                for sline in sub_lines:
                    if sy + 28 > strip_bot - 6:
                        break
                    draw.text((pad_x + 24, sy), sline, fill="#CBD5E1", font=font_sub)
                    sy += 36

        return img, used_photo

    def _draw_podcast_album_cover(
        self,
        *,
        w: int,
        h: int,
        title: str,
        thesis: str,
        tags: list[str],
        section_count: int,
        user_asset: MediaAsset | None,
    ) -> tuple[Image.Image, bool]:
        """1:1 Podcast album sleeve cover for Xiaoyuzhou with concentric vinyl rings & waveform bars."""
        img = Image.new("RGB", (w, h), "#141124")
        draw = ImageDraw.Draw(img)

        # Concentric vinyl / acoustic resonance rings in upper-right album pocket
        vcx, vcy = w - 190, 210
        for rad, col, width_px in (
            (290, "#231E3D", 2),
            (240, "#2E2750", 2),
            (192, "#3E346B", 2),
            (146, "#6D5BAE", 2),
            (100, "#A78BFA", 3),
            (46, "#2A2347", 14),
            (16, "#FAF5FF", 3),
        ):
            draw.ellipse((vcx - rad, vcy - rad, vcx + rad, vcy + rad), outline=col, width=width_px)

        # Outer album sleeve frame
        draw.rounded_rectangle((36, 36, w - 36, h - 36), radius=34, outline="#312954", width=3)
        pad_x = 82

        # Top Episode Pill & Studio Stereo Badge
        font_badge = self.get_font(24, bold=True)
        ep_label = f"小宇宙播客 · EP.{section_count:02d}"
        eb_w = int(measure_text_width(draw, ep_label, font_badge)) + 42
        draw.rounded_rectangle((pad_x, 82, pad_x + eb_w, 132), radius=25, fill="#8B5CF6")
        draw.text((pad_x + 21, 91), ep_label, fill="#FFFFFF", font=font_badge)

        font_mono = self.get_font(20, mono=True)
        spec_txt = "STEREO · 24kHz"
        sw = measure_text_width(draw, spec_txt, font_mono)
        draw.text((w - pad_x - sw, 94), spec_txt, fill="#C4B5FD", font=font_mono)

        # Optional album art inset photo
        framed_photo: Image.Image | None = None
        if user_asset is not None:
            framed_photo = self.load_and_frame_user_image(
                user_asset,
                (w - pad_x * 2, 336),
                radius=24,
                matte_hex="#231D3C",
            )
        used_photo = framed_photo is not None

        title_size = 52 if used_photo else (62 if len(title) <= 20 else 54)
        font_title = self.get_font(title_size, bold=True)
        title_lines = wrap_mixed_text(
            draw,
            title,
            font_title,
            max_width=w - pad_x * 2,
            max_lines=3 if used_photo else 4,
        )
        cursor_y = 176
        for tline in title_lines:
            draw.text((pad_x, cursor_y), tline, fill="#FAF8FF", font=font_title)
            cursor_y += int(title_size * 1.32)

        # Acoustic waveform equalizer bars motif
        wave_y_mid = cursor_y + 30
        heights = (14, 26, 40, 22, 48, 34, 18, 44, 52, 28, 16, 38, 46, 24, 36, 50, 30, 18, 42, 26, 16, 32, 20, 12)
        wx = pad_x
        for b_idx, bh in enumerate(heights):
            b_col = "#A78BFA" if b_idx % 3 != 2 else "#F472B6"
            draw.rounded_rectangle(
                (wx, wave_y_mid - bh // 2, wx + 8, wave_y_mid + bh // 2),
                radius=4,
                fill=b_col,
            )
            wx += 18
        cursor_y = wave_y_mid + 44

        if used_photo and framed_photo is not None:
            photo_top = min(cursor_y + 8, 556)
            img.paste(framed_photo, (pad_x, photo_top), framed_photo)
            draw.rounded_rectangle(
                (pad_x, photo_top, w - pad_x, photo_top + 336),
                radius=24,
                outline="#A78BFA",
                width=3,
            )
            if user_asset and user_asset.caption:
                self.draw_image_caption_pill(
                    img,
                    (pad_x, photo_top, w - pad_x, photo_top + 336),
                    clean_cjk_punctuation(user_asset.caption),
                )
                draw = ImageDraw.Draw(img)
            cursor_y = photo_top + 356
        else:
            font_sub = self.get_font(29, bold=False)
            sub_lines = wrap_mixed_text(draw, thesis, font_sub, max_width=w - pad_x * 2 - 40, max_lines=4)
            box_h = 46 + len(sub_lines) * 44
            draw.rounded_rectangle(
                (pad_x, cursor_y, w - pad_x, cursor_y + box_h),
                radius=22,
                fill="#1E1936",
                outline="#382F60",
                width=2,
            )
            sy = cursor_y + 22
            for sline in sub_lines:
                draw.text((pad_x + 24, sy), sline, fill="#DDD6FE", font=font_sub)
                sy += 44

        # Bottom album liner notes & tags
        draw.line((pad_x, h - 132, w - pad_x, h - 132), fill="#2E2750", width=2)
        font_tag = self.get_font(22, bold=False)
        raw_tags = "  ·  ".join(f"#{t}" for t in tags) or "PODCAST · SHOW NOTES 00:00"
        clamped_tags = _truncate_line_to_width(draw, raw_tags, font_tag, max_width=w - pad_x * 2)
        draw.text((pad_x, h - 104), clamped_tags, fill="#A78BFA", font=font_tag)

        return img, used_photo

    def _draw_wechat_magazine_banner(
        self,
        *,
        w: int,
        h: int,
        title: str,
        thesis: str,
        tags: list[str],
        sections: list[ContentSection],
        user_asset: MediaAsset | None,
    ) -> tuple[Image.Image, bool]:
        """2.35:1 (1175x500) clean widescreen editorial magazine banner for WeChat Official Account."""
        img = Image.new("RGB", (w, h), "#FAF6EE")
        draw = ImageDraw.Draw(img)

        # Double hairline magazine border
        draw.rectangle((18, 18, w - 18, h - 18), outline="#DDD3C2", width=2)
        draw.rectangle((26, 26, w - 26, h - 26), outline="#EAE2D3", width=1)

        pad_x = 64
        # Editorial masthead header
        draw.rounded_rectangle((pad_x, 48, pad_x + 14, 76), radius=3, fill="#07C160")
        font_mast = self.get_font(21, bold=True)
        draw.text((pad_x + 24, 48), "微信公众号 · 精选深度专栏", fill="#07C160", font=font_mast)

        font_issue = self.get_font(18, mono=True)
        issue_lbl = "EDITORIAL FEATURE · 2.35:1"
        iw = measure_text_width(draw, issue_lbl, font_issue)
        draw.text((w - pad_x - iw, 51), issue_lbl, fill="#8A8175", font=font_issue)
        draw.line((pad_x, 90, w - pad_x, 90), fill="#E2D9C8", width=2)

        # Right-hand column: user editorial photo OR minimalist magazine index card
        framed_photo: Image.Image | None = None
        right_w, right_h = 348, 344
        right_x, right_y = w - pad_x - right_w, 110
        if user_asset is not None:
            framed_photo = self.load_and_frame_user_image(
                user_asset,
                (right_w, right_h),
                radius=16,
                matte_hex="#EFE8DC",
            )
        used_photo = framed_photo is not None
        if used_photo and framed_photo is not None:
            draw.rounded_rectangle(
                (right_x + 5, right_y + 5, right_x + right_w + 5, right_y + right_h + 5),
                radius=16,
                fill="#E3DAC8",
            )
            img.paste(framed_photo, (right_x, right_y), framed_photo)
            draw.rounded_rectangle(
                (right_x, right_y, right_x + right_w, right_y + right_h),
                radius=16,
                outline="#07C160",
                width=2,
            )
            if user_asset and user_asset.caption:
                self.draw_image_caption_pill(
                    img,
                    (right_x, right_y, right_x + right_w, right_y + right_h),
                    clean_cjk_punctuation(user_asset.caption),
                )
                draw = ImageDraw.Draw(img)
        else:
            # Clean magazine colophon / chapter index card
            draw.rounded_rectangle(
                (right_x, right_y, right_x + right_w, right_y + right_h),
                radius=16,
                fill="#F2ECE0",
                outline="#DFD6C5",
                width=2,
            )
            font_col_hdr = self.get_font(19, bold=True)
            draw.text((right_x + 24, right_y + 22), "IN THIS ARTICLE · 导读目录", fill="#07C160", font=font_col_hdr)
            draw.line((right_x + 24, right_y + 58, right_x + right_w - 24, right_y + 58), fill="#DFD6C5", width=1)
            font_sec_item = self.get_font(20, bold=False)
            sy_col = right_y + 78
            sec_list = sections if sections else [ContentSection(heading=title)]
            for s_idx, sec_item in enumerate(sec_list[:3], start=1):
                clean_sh = clean_cjk_punctuation(sec_item.heading, strip_trailing_weak=True)
                line_txt = _truncate_line_to_width(draw, f"0{s_idx}  {clean_sh}", font_sec_item, max_width=right_w - 48)
                draw.text((right_x + 24, sy_col), line_txt, fill="#2F2B26", font=font_sec_item)
                sy_col += 82

        left_max_w = w - pad_x * 2 - right_w - 44
        title_size = 44 if len(title) > 20 else 48
        font_title = self.get_font(title_size, bold=True)
        t_lines = wrap_mixed_text(draw, title, font_title, max_width=left_max_w, max_lines=2)
        cy = 116
        for tl in t_lines:
            draw.text((pad_x, cy), tl, fill="#191715", font=font_title)
            cy += int(title_size * 1.32)

        # Emerald left-rule editorial quote digest
        cy += 16
        font_sub = self.get_font(23, bold=False)
        sub_lines = wrap_mixed_text(draw, thesis, font_sub, max_width=left_max_w - 26, max_lines=2)
        if sub_lines and cy + 44 < h - 78:
            q_bot = min(h - 76, cy + len(sub_lines) * 34 + 8)
            draw.rounded_rectangle((pad_x, cy + 4, pad_x + 5, q_bot), radius=2, fill="#07C160")
            qy = cy + 2
            for sl in sub_lines:
                if qy + 26 > h - 72:
                    break
                draw.text((pad_x + 20, qy), sl, fill="#5C554C", font=font_sub)
                qy += 34

        # Bottom editorial tag line
        font_tag = self.get_font(19, bold=False)
        raw_tags = "  /  ".join(f"#{t}" for t in tags[:3]) or "CONTENT SPACE · 精选长文"
        tag_str = _truncate_line_to_width(draw, raw_tags, font_tag, max_width=left_max_w)
        draw.text((pad_x, h - 64), tag_str, fill="#7D7468", font=font_tag)

        return img, used_photo

    def _draw_zhihu_column_cover(
        self,
        *,
        w: int,
        h: int,
        title: str,
        thesis: str,
        tags: list[str],
        user_asset: MediaAsset | None,
    ) -> tuple[Image.Image, bool]:
        """16:9 Intellectual column cover for Zhihu with architectural blueprint accents & thesis card."""
        img = Image.new("RGB", (w, h), "#F4F8FD")
        draw = ImageDraw.Draw(img)

        # Subtle architectural grid lines
        for gx in range(160, w, 160):
            draw.line((gx, 0, gx, h), fill="#E7EFFA", width=1)
        for gy in range(144, h, 144):
            draw.line((0, gy, w, gy), fill="#E7EFFA", width=1)

        draw.rectangle((0, 0, w, 10), fill="#056DE8")
        pad_x = 84

        framed_photo: Image.Image | None = None
        if user_asset is not None:
            framed_photo = self.load_and_frame_user_image(
                user_asset,
                (408, 496),
                radius=22,
                matte_hex="#E4EDF9",
            )
        used_photo = framed_photo is not None
        if used_photo and framed_photo is not None:
            px, py = w - pad_x - 408, 112
            img.paste(framed_photo, (px, py), framed_photo)
            draw.rounded_rectangle((px, py, px + 408, py + 496), radius=22, outline="#056DE8", width=3)
            if user_asset and user_asset.caption:
                self.draw_image_caption_pill(
                    img,
                    (px, py, px + 408, py + 496),
                    clean_cjk_punctuation(user_asset.caption),
                )
                draw = ImageDraw.Draw(img)

        text_max_w = (w - pad_x * 2 - 444) if used_photo else (w - pad_x * 2 - 20)

        font_badge = self.get_font(24, bold=True)
        lbl = "知乎专栏 · 深度洞察"
        bw = int(measure_text_width(draw, lbl, font_badge)) + 40
        draw.rounded_rectangle((pad_x, 66, pad_x + bw, 114), radius=10, fill="#056DE8")
        draw.text((pad_x + 20, 74), lbl, fill="#FFFFFF", font=font_badge)

        title_size = 50 if (used_photo or len(title) > 24) else 58
        font_title = self.get_font(title_size, bold=True)
        t_lines = wrap_mixed_text(draw, title, font_title, max_width=text_max_w, max_lines=3)
        cy = 148
        for tl in t_lines:
            draw.text((pad_x, cy), tl, fill="#0F172A", font=font_title)
            cy += int(title_size * 1.30)

        cy += 22
        # Elevated white thesis card
        font_th_lbl = self.get_font(20, bold=True)
        font_sub = self.get_font(26, bold=False)
        sub_lines = wrap_mixed_text(draw, thesis, font_sub, max_width=text_max_w - 56, max_lines=2)
        card_bot = min(602, cy + 68 + len(sub_lines) * 38 + 18)
        if card_bot - cy >= 96:
            draw.rounded_rectangle(
                (pad_x, cy, pad_x + text_max_w, card_bot),
                radius=18,
                fill="#FFFFFF",
                outline="#CBD5E1",
                width=2,
            )
            draw.rounded_rectangle((pad_x, cy + 14, pad_x + 8, card_bot - 14), radius=4, fill="#056DE8")
            draw.text((pad_x + 28, cy + 18), "核心结论 · THESIS FIRST", fill="#056DE8", font=font_th_lbl)
            sy = cy + 56
            for sl in sub_lines:
                if sy + 28 > card_bot - 10:
                    break
                draw.text((pad_x + 28, sy), sl, fill="#334155", font=font_sub)
                sy += 38

        # Bottom intellectual topic pills
        font_tag = self.get_font(21, bold=False)
        tx = pad_x
        for tag in tags[:4]:
            t_lbl = _truncate_line_to_width(draw, f"#{tag}", font_tag, max_width=240)
            tw = int(measure_text_width(draw, t_lbl, font_tag)) + 30
            if tx + tw > pad_x + text_max_w:
                break
            draw.rounded_rectangle((tx, 632, tx + tw, 672), radius=20, fill="#E0ECFF")
            draw.text((tx + 15, 639), t_lbl, fill="#056DE8", font=font_tag)
            tx += tw + 12

        return img, used_photo

    def _draw_csdn_developer_cover(
        self,
        *,
        w: int,
        h: int,
        title: str,
        thesis: str,
        tags: list[str],
        user_asset: MediaAsset | None,
    ) -> tuple[Image.Image, bool]:
        """16:9 Developer IDE / architecture terminal card cover for CSDN."""
        img = Image.new("RGB", (w, h), "#0B0F17")
        draw = ImageDraw.Draw(img)

        # Elevated IDE window container
        win_x0, win_y0, win_x1, win_y1 = 44, 36, w - 44, h - 36
        draw.rounded_rectangle((win_x0, win_y0, win_x1, win_y1), radius=22, fill="#131924", outline="#2A3447", width=2)
        draw.rounded_rectangle((win_x0, win_y0, win_x1, win_y0 + 56), radius=22, fill="#0D121B")
        draw.rectangle((win_x0, win_y0 + 36, win_x1, win_y0 + 56), fill="#0D121B")
        draw.line((win_x0, win_y0 + 56, win_x1, win_y0 + 56), fill="#2A3447", width=2)

        # macOS terminal dots + tab filename + CSDN badge
        for dx, col in enumerate(("#FF5F56", "#FFBD2E", "#27C93F")):
            cx = win_x0 + 26 + dx * 24
            draw.ellipse((cx, win_y0 + 21, cx + 14, win_y0 + 35), fill=col)

        font_mono = self.get_font(20, mono=True)
        draw.text((win_x0 + 114, win_y0 + 16), "architecture_practice.md  ·  [TOC]", fill="#8B949E", font=font_mono)

        font_badge = self.get_font(21, bold=True)
        lbl = "CSDN · 硬核技术实践"
        bw = int(measure_text_width(draw, lbl, font_badge)) + 34
        draw.rounded_rectangle((win_x1 - bw - 22, win_y0 + 11, win_x1 - 22, win_y0 + 47), radius=10, fill="#FC5531")
        draw.text((win_x1 - bw - 5, win_y0 + 15), lbl, fill="#FFFFFF", font=font_badge)

        # Left IDE line-number gutter
        font_gutter = self.get_font(20, mono=True)
        for ln_idx in range(1, 11):
            gy = win_y0 + 82 + (ln_idx - 1) * 52
            if gy + 24 > win_y1 - 24:
                break
            draw.text((win_x0 + 24, gy), f"{ln_idx:02d}", fill="#3B465B", font=font_gutter)
        draw.line((win_x0 + 72, win_y0 + 58, win_x0 + 72, win_y1 - 2), fill="#1F2838", width=2)

        pad_x = win_x0 + 102
        framed_photo: Image.Image | None = None
        if user_asset is not None:
            framed_photo = self.load_and_frame_user_image(
                user_asset,
                (384, 444),
                radius=18,
                matte_hex="#1D2636",
            )
        used_photo = framed_photo is not None
        if used_photo and framed_photo is not None:
            px, py = win_x1 - 384 - 36, win_y0 + 92
            img.paste(framed_photo, (px, py), framed_photo)
            draw.rounded_rectangle((px, py, px + 384, py + 444), radius=18, outline="#FC5531", width=2)
            if user_asset and user_asset.caption:
                self.draw_image_caption_pill(
                    img,
                    (px, py, px + 384, py + 444),
                    clean_cjk_punctuation(user_asset.caption),
                )
                draw = ImageDraw.Draw(img)

        text_max_w = (win_x1 - pad_x - 448) if used_photo else (win_x1 - pad_x - 48)
        title_size = 48 if (used_photo or len(title) > 24) else 56
        font_title = self.get_font(title_size, bold=True)
        t_lines = wrap_mixed_text(draw, title, font_title, max_width=text_max_w, max_lines=3)
        cy = win_y0 + 94
        for tl in t_lines:
            draw.text((pad_x, cy), tl, fill="#F0F6FC", font=font_title)
            cy += int(title_size * 1.30)

        cy += 20
        font_sub = self.get_font(25, bold=False)
        sub_lines = wrap_mixed_text(draw, thesis, font_sub, max_width=text_max_w - 40, max_lines=2)
        box_bot = min(win_y1 - 96, cy + 28 + len(sub_lines) * 38)
        if sub_lines and box_bot - cy >= 64:
            draw.rounded_rectangle(
                (pad_x, cy, pad_x + text_max_w, box_bot),
                radius=14,
                fill="#0D121B",
                outline="#283449",
                width=2,
            )
            sy = cy + 14
            for sl in sub_lines:
                if sy + 26 > box_bot - 8:
                    break
                draw.text((pad_x + 20, sy), sl, fill="#94A3B8", font=font_sub)
                sy += 38

        tag_expr = "tags = [" + ", ".join(f'"{t}"' for t in (tags[:3] or ["架构", "工程实践"])) + "]"
        clamped_expr = _truncate_line_to_width(draw, tag_expr, font_mono, max_width=text_max_w)
        draw.text((pad_x, win_y1 - 62), clamped_expr, fill="#38BDF8", font=font_mono)

        return img, used_photo

    def _draw_x_social_cover(
        self,
        *,
        w: int,
        h: int,
        title: str,
        thesis: str,
        tags: list[str],
        section_count: int,
        user_asset: MediaAsset | None,
    ) -> tuple[Image.Image, bool]:
        """16:9 Modern social quote/thread card cover for X (Twitter)."""
        img = Image.new("RGB", (w, h), "#07090D")
        draw = ImageDraw.Draw(img)

        # Elevated dark social card
        cx0, cy0, cx1, cy1 = 56, 44, w - 56, h - 44
        draw.rounded_rectangle((cx0, cy0, cx1, cy1), radius=28, fill="#12161D", outline="#2F3336", width=2)

        pad_x = cx0 + 48
        # Social author header + thread pill
        av_x, av_y = pad_x, cy0 + 38
        draw.ellipse((av_x, av_y, av_x + 56, av_y + 56), fill="#1D9BF0")
        font_av = self.get_font(26, bold=True)
        draw.text((av_x + 19, av_y + 11), "X", fill="#FFFFFF", font=font_av)

        font_author = self.get_font(24, bold=True)
        font_handle = self.get_font(20, bold=False)
        draw.text((av_x + 74, av_y + 2), "Content Space", fill="#F7F9F9", font=font_author)
        draw.text((av_x + 74, av_y + 32), "@contentspace · KEY INSIGHTS THREAD", fill="#71767B", font=font_handle)

        thread_badge = f"1 / {section_count} THREAD"
        font_tb = self.get_font(21, bold=True)
        tb_w = int(measure_text_width(draw, thread_badge, font_tb)) + 36
        draw.rounded_rectangle((cx1 - tb_w - 44, av_y + 8, cx1 - 44, av_y + 48), radius=20, fill="#162D42", outline="#1D9BF0", width=2)
        draw.text((cx1 - tb_w - 26, av_y + 14), thread_badge, fill="#1D9BF0", font=font_tb)

        framed_photo: Image.Image | None = None
        if user_asset is not None:
            framed_photo = self.load_and_frame_user_image(
                user_asset,
                (384, 424),
                radius=20,
                matte_hex="#1D232E",
            )
        used_photo = framed_photo is not None
        if used_photo and framed_photo is not None:
            px, py = cx1 - 384 - 44, cy0 + 128
            img.paste(framed_photo, (px, py), framed_photo)
            draw.rounded_rectangle((px, py, px + 384, py + 424), radius=20, outline="#2F3336", width=2)
            if user_asset and user_asset.caption:
                self.draw_image_caption_pill(
                    img,
                    (px, py, px + 384, py + 424),
                    clean_cjk_punctuation(user_asset.caption),
                )
                draw = ImageDraw.Draw(img)

        text_max_w = (cx1 - pad_x - 452) if used_photo else (cx1 - pad_x - 48)
        title_size = 50 if (used_photo or len(title) > 24) else 58
        font_title = self.get_font(title_size, bold=True)
        t_lines = wrap_mixed_text(draw, title, font_title, max_width=text_max_w, max_lines=3)
        cy = cy0 + 132
        for tl in t_lines:
            draw.text((pad_x, cy), tl, fill="#F7F9F9", font=font_title)
            cy += int(title_size * 1.28)

        cy += 18
        font_sub = self.get_font(27, bold=False)
        sub_lines = wrap_mixed_text(draw, thesis, font_sub, max_width=text_max_w - 28, max_lines=2)
        if sub_lines and cy + 40 < cy1 - 92:
            q_bot = min(cy1 - 90, cy + len(sub_lines) * 38 + 8)
            draw.rounded_rectangle((pad_x, cy + 4, pad_x + 6, q_bot), radius=3, fill="#1D9BF0")
            sy = cy + 2
            for sl in sub_lines:
                if sy + 28 > cy1 - 88:
                    break
                draw.text((pad_x + 22, sy), sl, fill="#8B98A5", font=font_sub)
                sy += 38

        draw.line((pad_x, cy1 - 76, pad_x + text_max_w, cy1 - 76), fill="#2F3336", width=1)
        font_tag = self.get_font(22, bold=False)
        raw_tags = "   ".join(f"#{t}" for t in tags[:4]) or "#CreatorWorkflow   #Insights"
        clamped_tags = _truncate_line_to_width(draw, raw_tags, font_tag, max_width=text_max_w)
        draw.text((pad_x, cy1 - 56), clamped_tags, fill="#1D9BF0", font=font_tag)

        return img, used_photo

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
        norm_doc_title_key = _norm_heading_match_key(clean_doc_title)
        norm_thesis_text = normalize_editorial_hook(ir.core_thesis) if ir.core_thesis else ""

        if norm_thesis_text:
            thesis_sanitized = self._sanitize_prose_and_stash_links(
                norm_thesis_text,
                nonce=nonce,
                register_fn=register_footnote,
                link_tokens=link_tokens,
                inline_code_tokens=inline_code_tokens,
            ).strip()
            thesis_sanitized = normalize_editorial_hook(thesis_sanitized) or thesis_sanitized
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
                if level <= 2 and norm_doc_title_key and _norm_heading_match_key(h_text) == norm_doc_title_key:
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
                norm_q = _norm_heading_match_key(q_text)
                norm_th = _norm_heading_match_key(norm_thesis_text)
                if q_text and (not norm_th or norm_q != norm_th):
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
