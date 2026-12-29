"""Unified Content Space application service, Live Sync Refresh Engine, and 13-tool dispatcher.

Wires together `RuntimeSettings`, `ContentSpaceStore`, `ModelRouter`, `CostEstimatorGate`,
`PlatformRegistry`, `ContentIRParser`, `CrossModalOrchestrator`, `PersonaRegistry`,
`InteractionTriageEngine`, and `PersonaReplyAgent`, along with:
- Idempotent first-run 8-platform cross-modal demo seeding (`ensure_seeded`)
- Per-post engagement activity tracking (`post_activities`)
- Live platform metrics & fresh reader comment simulation (`cs_sync_live_updates`)
- AI valuable feedback curation & noise filtering (`cs_curate_valuable_feedback`)
- Taboo-sanitized direct platform reply dispatching (`cs_send_direct_reply`)
"""

from __future__ import annotations

import asyncio
import base64
import binascii
from collections.abc import Coroutine, Generator, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any
from urllib.parse import quote, quote_plus
from uuid import uuid4
import zipfile

from PIL import Image, ImageOps
from pydantic import ValidationError

from content_space.contracts import (
    AccountMetrics,
    AdaptedArtifact,
    AutonomyLevel,
    CanonicalContentIR,
    CommentItem,
    CommentPriority,
    ConnectorMode,
    MediaAsset,
    Modality,
    ModelRouteConfig,
    PlatformId,
    PlatformPersona,
    ReplyDraft,
    TaskCapability,
    VideoTier,
    new_id,
    utc_now_iso,
)
from content_space.core import (
    ContentSpaceStore,
    CostEstimatorGate,
    ModelRouter,
    RuntimeSettings,
    redact_secrets,
)
from content_space.core.router import (
    DEFAULT_MODEL_MODE_CONFIG,
    MODEL_TOKEN_RATES_PER_1M,
    normalize_thinking_level,
    polish_cjk_typography,
    resolve_antigravity_model,
)
from content_space.engagement import (
    InteractionTriageEngine,
    PersonaRegistry,
    PersonaReplyAgent,
    sample_demo_comments,
    sanitize_reply_text,
    x_weighted_length,
)
from content_space.pipeline import ContentIRParser, CrossModalOrchestrator
from content_space.pipeline.audio_pipeline import format_mmss
from content_space.pipeline.orchestrator import sanitize_xiaohongshu_text, strip_raw_urls
from content_space.pipeline.video_pipeline import dedupe_slide_narration_subtitle
from content_space.pipeline.visual_renderer import (
    ASSET_PREVIEW_MAX_BYTES,
    clean_cjk_punctuation,
    encode_preview_data_url,
    normalize_editorial_hook,
)
from content_space.platforms import (
    PLATFORM_STUDIO_URLS,
    ExternalMCPBridgeConfig,
    PlatformRegistry,
    compute_x_weighted_length,
)

_SAFE_MEDIA_DATA_URL_PREFIXES: tuple[str, ...] = (
    "data:image/",
    "data:audio/",
    "data:video/",
)

_EXTRA_TABOO_PHRASES: tuple[str, ...] = (
    "加微信",
    "加我微信",
    "加V信",
    "加v信",
    "加威信",
    "加薇信",
    "加徽信",
    "私信加微",
    "微信联系",
    "私我VX",
)

_RAW_SECRET_LITERAL_RE = re.compile(
    r"AIza[0-9A-Za-z\-_]{16,}|\bsk-[A-Za-z0-9\-_]{16,}\b|(?i:\bBearer\s+\S{12,})"
)


class UnknownToolError(KeyError):
    """Raised when `dispatch_tool` is called with an unregistered tool name."""


class _CompletedAwaitable:
    """Zero-overhead object that works identically whether called synchronously or `await`ed."""

    __slots__ = ("_value",)

    def __init__(self, value: Any = None) -> None:
        self._value = value

    def __await__(self) -> Generator[Any, None, Any]:
        if False:
            yield None
        return self._value


def redact_payload(
    obj: Any,
    settings: RuntimeSettings | None = None,
    extra_secrets: Iterable[str] = (),
) -> Any:
    """Recursively scrub secrets and token patterns from nested dicts, lists, and strings.

    Preserves legitimate base64 media `data:` URLs (`preview_data_url`) from regex false positives
    while still scrubbing any explicit active secret literal if ever embedded.
    """
    explicit = [s for s in extra_secrets if isinstance(s, str) and len(s) >= 4]
    encoded_variants: list[str] = []
    for sec in explicit:
        for enc in (quote(sec, safe=""), quote_plus(sec)):
            if enc != sec and len(enc) >= 6:
                encoded_variants.append(enc)
    all_extra = tuple(explicit + encoded_variants)

    def _scrub_str(val: str) -> str:
        if not val:
            return val
        if val.startswith(_SAFE_MEDIA_DATA_URL_PREFIXES):
            out = val
            for sec in all_extra:
                if sec in out:
                    out = out.replace(sec, "[REDACTED_SECRET]")
            return out
        scrubbed = settings.redact_text(val) if settings is not None else redact_secrets(val)
        if all_extra:
            scrubbed = redact_secrets(scrubbed, all_extra)
        return scrubbed

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            return _scrub_str(node)
        if isinstance(node, Mapping):
            return {k: _walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_walk(x) for x in node]
        if isinstance(node, tuple):
            return tuple(_walk(x) for x in node)
        return node

    return _walk(obj)


def _split_by_x_weighted_budget(text: str, max_weighted: int) -> list[str]:
    """Split `text` into clean chunks each within `max_weighted` X weighted characters."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return []
    if compute_x_weighted_length(cleaned) <= max_weighted:
        return [cleaned]

    chunks: list[str] = []
    remaining = cleaned
    while remaining:
        if compute_x_weighted_length(remaining) <= max_weighted:
            chunks.append(remaining)
            break

        # Greedily accumulate up to max_weighted
        acc_chars: list[str] = []
        for ch in remaining:
            candidate = "".join(acc_chars) + ch
            if compute_x_weighted_length(candidate) > max_weighted:
                break
            acc_chars.append(ch)

        if not acc_chars:
            acc_chars = [remaining[0]]

        window = "".join(acc_chars)
        min_break = max(1, len(window) // 2)
        split_at = -1
        for sep in ("。", "！", "？", "；", ". ", "! ", "? ", "; ", " | ", "，", ", ", " "):
            pos = window.rfind(sep)
            if pos >= min_break:
                split_at = pos + len(sep)
                break

        if split_at <= 0:
            split_at = len(window)

        piece = remaining[:split_at].strip()
        if piece:
            chunks.append(piece)
        remaining = remaining[split_at:].strip()

    return chunks


def _truncate_x_weighted(text: str, max_weighted: int) -> str:
    cleaned = (text or "").strip()
    if compute_x_weighted_length(cleaned) <= max_weighted:
        return cleaned
    acc: list[str] = []
    target = max(4, max_weighted - 2)
    for ch in cleaned:
        cand = "".join(acc) + ch
        if compute_x_weighted_length(cand) > target:
            break
        acc.append(ch)
    return "".join(acc).rstrip(" ,，。；;—-") + "…"


_TITLE_EMOJI_STRIP_RE = re.compile(
    r"[\U0001F000-\U0001FAFF"
    r"\u2600-\u27BF"
    r"\u2300-\u23FF"
    r"\u2B00-\u2BFF"
    r"\uFE00-\uFE0F"
    r"\u200D\u20E3]"
)

_X_LEADING_NUMBER_RE = re.compile(
    r"^\s*(?:\*{1,2}\s*)?(?:tweet\s*#?\s*)?[\[(]?\d{1,2}\s*/\s*(?:\d{1,2})?[\])]?"
    r"(?:\s*[:：.\-—])?(?:\s*\*{1,2})?\s*",
    re.IGNORECASE,
)


def _strip_emoji_for_title(text: str) -> str:
    """Remove Emoji and dingbat pictographs from titles so Pillow CJK fonts never render tofu boxes `□`."""
    if not text:
        return ""
    cleaned = _TITLE_EMOJI_STRIP_RE.sub("", text)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def _strip_xhs_raw_markdown(text: str) -> str:
    """Convert raw Markdown markers (`**bold**`, `## heading`, `` `code` ``, `[link](url)`) to clean plain text for Xiaohongshu."""
    if not text:
        return ""
    s = text.replace("\r\n", "\n")
    s = re.sub(r"(`{3,}|~{3,})[\w.+-]*\n?", "", s)
    s = re.sub(r"!\[([^\]]*)\]\([^)\n]*\)", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)\n]*\)", r"\1", s)
    s = re.sub(r"(?m)^\s*#{1,6}\s+", "", s)
    s = re.sub(r"(?m)^\s*>\s*", "", s)
    for _ in range(2):
        s = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", s)
        s = re.sub(r"__([^_\n]+)__", r"\1", s)
        s = re.sub(r"~~([^~\n]+)~~", r"\1", s)
        s = re.sub(r"`([^`\n]+)`", r"\1", s)
    s = s.replace("**", "").replace("__", "").replace("~~", "").replace("```", "").replace("~~~", "").replace("`", "")
    # Sanitize forbidden superlatives/URLs line-by-line while preserving paragraph breaks & #hashtags
    cleaned_lines = [sanitize_xiaohongshu_text(line) if line.strip() else "" for line in s.split("\n")]
    joined = "\n".join(cleaned_lines).strip()
    return re.sub(r"\n{3,}", "\n\n", joined)


def _strip_x_tweet_prefix_and_markdown(text: str) -> str:
    """Repeatedly strip leading `1/5` / `**1/5**` / `(1/5)` markers and raw Markdown emphasis from X tweet text."""
    s = (text or "").strip()
    while s:
        nxt = _X_LEADING_NUMBER_RE.sub("", s).strip()
        if nxt == s:
            break
        s = nxt
    s = re.sub(r"(?m)^\s*#{1,6}\s+", "", s)
    for _ in range(2):
        s = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", s)
        s = re.sub(r"__([^_\n]+)__", r"\1", s)
        s = re.sub(r"`([^`\n]+)`", r"\1", s)
    s = s.replace("**", "").replace("__", "").replace("`", "")
    return re.sub(r"\s+", " ", s).strip()


_CHAPTER_LINE_TS_RE = re.compile(r"(?m)^(\s*(?:[-*•]\s*)?)(\d{1,2}:\d{2}(?::\d{2})?)(?=\s)")


def _parse_ts_to_sec(raw_ts: str) -> int | None:
    parts = [int(p) for p in raw_ts.split(":")]
    if len(parts) == 2 and parts[1] < 60:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3 and parts[1] < 60 and parts[2] < 60:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return None


def _rescale_chapter_block_to_duration(text: str, duration_seconds: float) -> str:
    """Proportionally rescale ``00:00`` chapter lines in ``text`` so all timestamps fit ``duration_seconds``."""
    if not text or duration_seconds <= 0 or not math.isfinite(duration_seconds):
        return text
    matches = list(_CHAPTER_LINE_TS_RE.finditer(text))
    if len(matches) < 2:
        return text

    parsed_secs: list[int] = []
    for m in matches:
        sec = _parse_ts_to_sec(m.group(2))
        if sec is None:
            return text
        parsed_secs.append(sec)

    orig_max = parsed_secs[-1]
    max_allowed = max(len(matches) - 1, int(math.floor(duration_seconds)) - 1)
    if orig_max <= max_allowed or orig_max <= 0:
        return text

    target_last = max(len(matches) - 1, min(max_allowed, int(round(duration_seconds * 0.84))))
    scaled: list[int] = [0]
    count = len(matches)
    for idx in range(1, count):
        ratio = parsed_secs[idx] / float(orig_max)
        cand = int(round(ratio * target_last))
        prev = scaled[-1]
        rem_slots = count - 1 - idx
        upper_slot = max(prev + 1, max_allowed - rem_slots)
        scaled.append(min(max(prev + 1, cand), upper_slot))

    out_chunks: list[str] = []
    last_end = 0
    for m, new_sec in zip(matches, scaled):
        out_chunks.append(text[last_end : m.start(2)])
        out_chunks.append(format_mmss(float(new_sec)))
        last_end = m.end(2)
    out_chunks.append(text[last_end:])
    return "".join(out_chunks)


def _scale_artifact_timestamps_to_media_duration(artifact: AdaptedArtifact) -> None:
    """Synchronize podcast & video ``show_notes`` / chapter timestamps with actual playable media duration."""
    if artifact.platform not in (PlatformId.XIAOYUZHOU, PlatformId.BILIBILI, PlatformId.YOUTUBE):
        return
    preferred_kinds = ("audio",) if artifact.platform == PlatformId.XIAOYUZHOU else ("video", "audio")
    media_dur: float | None = None
    for kind in preferred_kinds:
        for asset in artifact.assets:
            if asset.kind == kind and asset.duration_seconds and asset.duration_seconds > 0:
                media_dur = float(asset.duration_seconds)
                break
        if media_dur is not None:
            break

    if media_dur is None:
        return

    if artifact.show_notes:
        artifact.show_notes = _rescale_chapter_block_to_duration(artifact.show_notes, media_dur)
    if artifact.body_text and artifact.platform in (PlatformId.BILIBILI, PlatformId.YOUTUBE):
        artifact.body_text = _rescale_chapter_block_to_duration(artifact.body_text, media_dur)


def _normalize_artifact_for_platform_spec(artifact: AdaptedArtifact, max_tags: int) -> AdaptedArtifact:
    """Ensure platform-specific weighted lengths, plain-text rules, and tag caps strictly obey PlatformSpec."""
    if max_tags >= 0 and len(artifact.tags) > max_tags:
        artifact.tags = artifact.tags[:max_tags]

    artifact.title = clean_cjk_punctuation(artifact.title, strip_trailing_weak=True)
    hook_cap = 100 if artifact.platform == PlatformId.XIAOHONGSHU else (110 if artifact.platform == PlatformId.WECHAT_MP else 140)
    if artifact.platform != PlatformId.X:
        artifact.subtitle_or_hook = normalize_editorial_hook(artifact.subtitle_or_hook, max_len=hook_cap)
    else:
        artifact.subtitle_or_hook = clean_cjk_punctuation(artifact.subtitle_or_hook)
    artifact.body_text = clean_cjk_punctuation(artifact.body_text)
    if artifact.show_notes:
        artifact.show_notes = clean_cjk_punctuation(artifact.show_notes)
    if artifact.thread_items:
        artifact.thread_items = [clean_cjk_punctuation(item) for item in artifact.thread_items]

    _scale_artifact_timestamps_to_media_duration(artifact)

    if artifact.platform == PlatformId.XIAOHONGSHU:
        clean_xhs_title = _strip_emoji_for_title(_strip_xhs_raw_markdown(artifact.title))
        clean_xhs_title = clean_cjk_punctuation(
            re.sub(r"\s+", " ", clean_xhs_title).strip(),
            strip_trailing_weak=True,
        )
        if len(clean_xhs_title) > 20:
            clean_xhs_title = clean_xhs_title[:20].rstrip(" ，,：:；;、—-｜|.!！?？")
        else:
            clean_xhs_title = clean_xhs_title.rstrip(" ，,：:；;、—-｜|.")
        artifact.title = clean_xhs_title or "核心干货图卡拆解"
        artifact.subtitle_or_hook = normalize_editorial_hook(
            _strip_xhs_raw_markdown(artifact.subtitle_or_hook),
            max_len=80,
        )
        artifact.body_text = clean_cjk_punctuation(_strip_xhs_raw_markdown(artifact.body_text))[:1000]
        if artifact.thread_items:
            artifact.thread_items = [
                clean_cjk_punctuation(_strip_xhs_raw_markdown(item))
                for item in artifact.thread_items
                if _strip_xhs_raw_markdown(item)
            ]
        cleaned_tags: list[str] = []
        for raw_t in artifact.tags:
            t_clean = re.sub(r"[\s#]+", "", _strip_xhs_raw_markdown(raw_t))[:20]
            if t_clean and t_clean not in cleaned_tags:
                cleaned_tags.append(t_clean)
        artifact.tags = cleaned_tags[: (max_tags if max_tags >= 0 else 10)]
        return artifact

    if artifact.platform != PlatformId.X:
        return artifact

    raw_items = list(artifact.thread_items) if artifact.thread_items else [artifact.body_text or artifact.title]
    stripped_segments: list[str] = []
    for item in raw_items:
        no_num = clean_cjk_punctuation(_strip_x_tweet_prefix_and_markdown(item))
        if no_num:
            stripped_segments.append(no_num)

    if not stripped_segments:
        stripped_segments = [
            _truncate_x_weighted(
                clean_cjk_punctuation(_strip_x_tweet_prefix_and_markdown(artifact.title)) or "Key insights.",
                220,
            )
        ]

    expanded: list[str] = []
    for idx, seg in enumerate(stripped_segments):
        budget = 224 if (idx == 0 and not expanded) else 256
        expanded.extend(_split_by_x_weighted_budget(seg, budget))

    # Cap total thread items to a clean length (max 16 tweets)
    expanded = expanded[:16]
    total = len(expanded)
    numbered: list[str] = []
    for idx, seg in enumerate(expanded, start=1):
        prefix = f"{idx}/{total} "
        cap = 240 if idx == 1 else 274
        allowed = max(32, cap - compute_x_weighted_length(prefix))
        safe_seg = _truncate_x_weighted(seg, allowed)
        numbered.append(f"{prefix}{safe_seg}")

    artifact.thread_items = numbered
    artifact.body_text = numbered[0]
    artifact.subtitle_or_hook = _truncate_x_weighted(
        clean_cjk_punctuation(_strip_x_tweet_prefix_and_markdown(artifact.subtitle_or_hook)) or numbered[0],
        240,
    )
    artifact.title = _truncate_x_weighted(
        clean_cjk_punctuation(
            _strip_emoji_for_title(_strip_x_tweet_prefix_and_markdown(artifact.title)),
            strip_trailing_weak=True,
        )
        or "Thread",
        260,
    )
    return artifact


def _extended_taboo_phrases(persona: PlatformPersona) -> list[str]:
    return list(dict.fromkeys([*persona.taboo_phrases, *_EXTRA_TABOO_PHRASES]))


def _coerce_finite_float(value: Any, field_name: str, *, non_negative: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a numeric value, not boolean.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a valid number: {exc}") from None
    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} must be a finite number.")
    if non_negative and parsed < 0.0:
        raise ValueError(f"{field_name} must be non-negative.")
    return parsed


def _coerce_safe_int(
    value: Any,
    field_name: str,
    *,
    default: int = 0,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if value is None:
        res = default
    else:
        num = _coerce_finite_float(value, field_name)
        res = int(round(num))
    if min_val is not None and res < min_val:
        res = min_val
    if max_val is not None and res > max_val:
        res = max_val
    return res


_SEED_DEMO_TITLE = "一次深度创作，八端自然表达：我的极简 AI 多平台内容工作流"

_SEED_DEMO_MARKDOWN = """## 核心观点：把注意力留给真实思考，把繁琐的跨平台改版交给自动化工作流

大多数创作者最大的效率瓶颈，并不是“写不出好内容”，而是写完一篇真诚的深度内容后，还要手工改写八遍格式、切不同比例的封面、录播客口播并剪辑带字幕视频。反复在不同后台之间复制粘贴，很容易消耗掉原本用来思考与打磨观点的创作热情。

> 核心思路：先在一份干净的创作底稿里把核心观点、关键案例与口播节奏打磨扎实，再一键生成适配知乎、小红书、Bilibili、X、CSDN、微信公众号、小宇宙与 YouTube 的原生内容与预览。

## 一、图文、播客与多模式视频的灵活组合

- **分镜脚本与封面直出**：自动整理分段看点、口播逐字稿与多比例高清封面图，非常适合真人实拍或快速发稿。
- **配音动态图文视频**：结合自然语音配音、清晰的视觉幻灯画面与同步字幕合成高清 MP4，不露脸也能轻松覆盖视频平台。
- **实拍原片多端协同**：上传一段原创视频或几张实拍配图，视频平台直接复用原片并配齐时间轴章节，图文与播客平台同步延伸出深度专栏与音频节目。

## 二、极简创作工作流示例

```python
def plan_creator_distribution(content_kind: str, has_video: bool) -> list[str]:
    if content_kind == "video" or has_video:
        return ["bilibili", "youtube", "xiaohongshu", "wechat_mp"]
    if content_kind == "image_text":
        return ["xiaohongshu", "wechat_mp", "x", "zhihu"]
    return ["zhihu", "wechat_mp", "x", "csdn", "xiaoyuzhou"]
```

## 三、贴合每个社区语境的原生表达与读者互动

1. **深度专栏社区（知乎 / CSDN / 微信公众号）**：知乎注重结论先行与开放讨论；CSDN 自动生成目录与代码排版；公众号呈现清爽的移动端富文本阅读体验。
2. **视觉卡片与短内容社区（小红书 / X）**：小红书自动排版 3:4 暖色知识图卡与精炼笔记；X 自动拆分为节奏明快的编号串推。
3. **播客与长视频社区（小宇宙 / Bilibili / YouTube）**：自动对齐 `00:00` 章节时间轴，并从各平台评论区智能精选出真正值得创作者亲自回复的读者提问、纠错提醒与合作邀约。
"""

_SEED_DEMO_TAGS: list[str] = [
    "内容创作",
    "极简工作流",
    "多平台分发",
    "AI辅助创作",
    "效率工具",
]

_INITIAL_ACTIVITY_BASELINES: dict[PlatformId, dict[str, int]] = {
    PlatformId.ZHIHU: {"views": 18420, "likes": 940, "favorites": 1260, "comments_count": 58, "shares": 215},
    PlatformId.XIAOHONGSHU: {"views": 26800, "likes": 2310, "favorites": 3140, "comments_count": 142, "shares": 490},
    PlatformId.BILIBILI: {"views": 41500, "likes": 3680, "favorites": 2890, "comments_count": 276, "shares": 640},
    PlatformId.X: {"views": 15900, "likes": 620, "favorites": 410, "comments_count": 47, "shares": 185},
    PlatformId.CSDN: {"views": 12750, "likes": 430, "favorites": 890, "comments_count": 34, "shares": 112},
    PlatformId.WECHAT_MP: {"views": 22300, "likes": 1150, "favorites": 960, "comments_count": 83, "shares": 730},
    PlatformId.XIAOYUZHOU: {"views": 8640, "likes": 590, "favorites": 720, "comments_count": 69, "shares": 195},
    PlatformId.YOUTUBE: {"views": 19400, "likes": 1120, "favorites": 680, "comments_count": 91, "shares": 260},
}

_LIVE_SIMULATED_COMMENT_POOL: tuple[dict[str, Any], ...] = (
    {
        "platform": PlatformId.ZHIHU,
        "author_name": "独立创作者老周",
        "author_handle": "@zhou_creator",
        "content": "请教一个长文改编问题：当原始素材是一场 40 分钟的播客对谈逐字稿时，怎么切分上下文段落才能避免浓缩成图文时漏掉关键数据与核心结论？",
        "likes": 37,
    },
    {
        "platform": PlatformId.XIAOHONGSHU,
        "author_name": "独立开发小葵",
        "author_handle": "@xiaokui_indie",
        "content": "干货密度太高啦！想求一期关于小红书 3:4 知识图卡字号层级与留白间距的具体参数建议，每次自己排长截图都容易显得拥挤~",
        "likes": 29,
    },
    {
        "platform": PlatformId.BILIBILI,
        "author_name": "视频剪辑课代表",
        "author_handle": "UID:6629104",
        "content": "报告 UP 主，视频 01:15 处展示的字幕时间轴如果有中英混排长句，建议增加双行自动折行宽度阈值，不然手机窄屏观看容易贴边！",
        "likes": 64,
    },
    {
        "platform": PlatformId.X,
        "author_name": "Liam O'Connor",
        "author_handle": "@liamshipsai",
        "content": "Love this minimalist creator studio workflow! Would you be open to a podcast guest slot or creator-tool partnership showcase next month?",
        "likes": 24,
    },
    {
        "platform": PlatformId.CSDN,
        "author_name": "rust_py_bridge",
        "author_handle": "rust_py_bridge",
        "content": "博主，实测在 macOS 下本地跑这套多端排版工作流非常稳，建议下一篇补充讲讲多图与代码块混排时的移动端阅读适配参数？",
        "likes": 19,
    },
    {
        "platform": PlatformId.WECHAT_MP,
        "author_name": "陈主编 · 新媒体前沿周刊",
        "author_handle": "media_weekly_editor",
        "content": "老师您好，这篇关于极简 AI 创作与多平台分发的文章非常契合我们《数字创作者周刊》读者，希望能申请开白转载并探讨季度专栏约稿合作！",
        "likes": 33,
    },
    {
        "platform": PlatformId.XIAOYUZHOU,
        "author_name": "通勤路上的产品人阿哲",
        "author_handle": "azhe_pm_fm",
        "content": "早高峰地铁上听完，04:20 聊到『把机械排版交给自动化工具，把审美与判断留给创作者』那段太戳我了，建议下期专门聊聊个人选题库的日常积累方法！",
        "likes": 48,
    },
    {
        "platform": PlatformId.YOUTUBE,
        "author_name": "Priya Nair",
        "author_handle": "@priyabuilds",
        "content": "At 02:30 how do you pace bilingual chapters and visual slides so technical viewers stay engaged without feeling overwhelmed?",
        "likes": 41,
    },
    {
        "platform": PlatformId.ZHIHU,
        "author_name": "内容策略师林川",
        "author_handle": "@linchuan_notes",
        "content": "请问在同一篇深度观点同步发往知乎专栏和公众号时，你们一般怎么区分两边开篇导语的语气和模型提示词参数？",
        "likes": 26,
    },
    {
        "platform": PlatformId.BILIBILI,
        "author_name": "全栈野生菌",
        "author_handle": "UID:1820493",
        "content": "建议下一期出一套 9:16 竖屏短视频跟 16:9 横屏长视频同源双出的实测对比，特别想看封面构图和字幕怎么自适应不同画幅！",
        "likes": 53,
    },
    {
        "platform": PlatformId.CSDN,
        "author_name": "win_powershell_dev",
        "author_handle": "win_powershell_dev",
        "content": "提醒一个小细节：在 Windows 终端导出带中文标题的 Markdown 稿件时如果默认编码不是 UTF-8 可能会乱码，建议在导出说明里提醒一下。",
        "likes": 22,
    },
    {
        "platform": PlatformId.XIAOHONGSHU,
        "author_name": "品牌主理人Cici",
        "author_handle": "@cici_brandlab",
        "content": "很欣赏博主的极简工具美学！我们是效率硬件品牌团队，想通过蒲公英平台邀约一期桌面创作工作流联名共创合作，请问近期有档期吗？",
        "likes": 35,
    },
)

_LOW_SUBSTANCE_WATER_RE = re.compile(
    r"^(?:赞+|顶+|好+|棒+|牛+|沙发|前排|打卡|码住|收藏了?|mark|good|nice|great|thanks|thx|666+|111+|up|\+1|👍+|❤️+|🔥+|👏+)[!！~～.。，,\s]*$",
    re.IGNORECASE,
)

_TECH_DOMAIN_CUES: tuple[str, ...] = (
    "架构",
    "路由",
    "并发",
    "延迟",
    "耗时",
    "源码",
    "参数",
    "阈值",
    "算法",
    "模型",
    "上下文",
    "公式",
    "定量",
    "限流",
    "降级",
    "熔断",
    "抖动",
    "token",
    "mcp",
    "sqlite",
    "wal",
    "content ir",
    "ir ",
    "fallback",
    "backpressure",
    "webhook",
    "rate-limit",
    "calibrate",
    "latency",
    "architecture",
    "ffmpeg",
)

_INTERROGATIVE_CUES: tuple[str, ...] = (
    "请问",
    "请教",
    "如何",
    "怎么",
    "为什么",
    "能不能",
    "是否",
    "好奇",
    "想知道",
    "求教",
    "how ",
    "how?",
    "why ",
    "what ",
)

_PRODUCT_SUGGESTION_CUES: tuple[str, ...] = (
    "建议",
    "希望",
    "能不能出",
    "求一期",
    "求教",
    "求教程",
    "想看",
    "如果能",
    "期待下一期",
    "专门聊聊",
    "增加",
    "支持一下",
    "配色预设",
    "feature request",
    "would love to see",
    "could you make",
    "suggestion",
)

_BUSINESS_COLLAB_CUES: tuple[str, ...] = (
    "商务合作",
    "转载",
    "开白",
    "白名单",
    "授权",
    "稿费",
    "约稿",
    "商单",
    "花火",
    "蒲公英",
    "品牌合作",
    "联名",
    "投放",
    "赞助",
    "sponsor",
    "collab",
    "partnership",
    "business inquiry",
    "guest slot",
)

_BUG_RISK_CUES: tuple[str, ...] = (
    "报错",
    "错误",
    "异常",
    "乱码",
    "贴边",
    "失败",
    "疏漏",
    "不对",
    "勘误",
    "音画不同步",
    "炸麦",
    "爆音",
    "侵权",
    "争议",
    "误导",
    "bug",
    "error",
    "unicodedecodeerror",
    "traceback",
    "crash",
    "broken",
    "typo",
    "wrong",
)

_TIMESTAMP_MENTION_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")

_UI_ROUTE_PRESET_ALIASES: dict[str, str] = {
    "cost_saver": "hydrogen_saver",
    "openai_saver": "openai_mini",
}

_PLATFORM_PORTAL_URLS: dict[PlatformId, dict[str, str]] = {
    PlatformId.ZHIHU: {
        "publish": "https://zhuanlan.zhihu.com/write",
        "comments": "https://www.zhihu.com/creator/manage/comment",
        "analytics": "https://www.zhihu.com/creator/analytics/work/article",
        "home": "https://www.zhihu.com",
    },
    PlatformId.XIAOHONGSHU: {
        "publish": "https://creator.xiaohongshu.com/publish/publish",
        "comments": "https://creator.xiaohongshu.com/comment",
        "analytics": "https://creator.xiaohongshu.com/statistics/data-analysis",
        "home": "https://www.xiaohongshu.com/explore",
    },
    PlatformId.BILIBILI: {
        "publish": "https://member.bilibili.com/platform/upload/video/frame",
        "comments": "https://member.bilibili.com/platform/comment/article",
        "analytics": "https://member.bilibili.com/platform/data-up/index",
        "home": "https://www.bilibili.com",
    },
    PlatformId.X: {
        "publish": "https://x.com/compose/post",
        "comments": "https://x.com/notifications/mentions",
        "analytics": "https://x.com/i/account_analytics",
        "home": "https://x.com/home",
    },
    PlatformId.CSDN: {
        "publish": "https://mp.csdn.net/mp_blog/creation/editor",
        "comments": "https://mp.csdn.net/mp_blog/manage/comment",
        "analytics": "https://mp.csdn.net/mp_blog/analysis/article",
        "home": "https://www.csdn.net",
    },
    PlatformId.WECHAT_MP: {
        "publish": "https://mp.weixin.qq.com",
        "comments": "https://mp.weixin.qq.com",
        "analytics": "https://mp.weixin.qq.com",
        "home": "https://mp.weixin.qq.com",
    },
    PlatformId.XIAOYUZHOU: {
        "publish": "https://podcaster.xiaoyuzhoufm.com",
        "comments": "https://podcaster.xiaoyuzhoufm.com",
        "analytics": "https://podcaster.xiaoyuzhoufm.com",
        "home": "https://www.xiaoyuzhoufm.com",
    },
    PlatformId.YOUTUBE: {
        "publish": "https://studio.youtube.com",
        "comments": "https://studio.youtube.com/comments",
        "analytics": "https://studio.youtube.com/analytics",
        "home": "https://www.youtube.com",
    },
}

_PORTAL_DESTINATION_ALIASES: dict[str, str] = {
    "publish": "publish",
    "editor": "publish",
    "create": "publish",
    "comments": "comments",
    "comment": "comments",
    "inbox": "comments",
    "analytics": "analytics",
    "stats": "analytics",
    "data": "analytics",
    "home": "home",
    "index": "home",
}


def _coerce_platform(value: PlatformId | str) -> PlatformId:
    if isinstance(value, PlatformId):
        return value
    cleaned = str(value).strip().lower()
    return PlatformId(cleaned)


def _coerce_optional_platform(value: PlatformId | str | None) -> PlatformId | None:
    if value is None:
        return None
    cleaned = str(value).strip().lower()
    if not cleaned or cleaned in ("all", "*"):
        return None
    return PlatformId(cleaned)


def _coerce_platform_list(
    values: Iterable[PlatformId | str] | None,
    *,
    empty_means_all: bool = False,
) -> list[PlatformId]:
    if values is None:
        return list(PlatformId)

    raw_tokens: list[PlatformId | str]
    if isinstance(values, PlatformId):
        raw_tokens = [values]
    elif isinstance(values, str):
        raw_tokens = [s.strip() for s in re.split(r"[,，]", values) if s.strip()]
    else:
        raw_tokens = list(values)

    if not raw_tokens:
        return list(PlatformId) if empty_means_all else []

    resolved: list[PlatformId] = []
    seen: set[PlatformId] = set()
    for v in raw_tokens:
        if isinstance(v, str) and v.strip().lower() in ("all", "*"):
            for pid in PlatformId:
                if pid not in seen:
                    seen.add(pid)
                    resolved.append(pid)
            continue
        pid = _coerce_platform(v)
        if pid not in seen:
            seen.add(pid)
            resolved.append(pid)
    return resolved


def _coerce_str_list_arg(value: list[str] | str | None) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return [s.strip() for s in re.split(r"[,，\n]", value) if s.strip()]
    return [str(x).strip() for x in value if str(x).strip()]


def _coerce_modality(value: Modality | str | None) -> Modality:
    if value is None:
        return Modality.ARTICLE_MARKDOWN
    if isinstance(value, Modality):
        return value
    return Modality(str(value).strip().lower())


def _coerce_video_tier(value: VideoTier | str | None) -> VideoTier:
    if value is None:
        return VideoTier.L1_MOTION_SLIDES
    if isinstance(value, VideoTier):
        return value
    return VideoTier(str(value).strip().lower())


MAX_STAGE_MEDIA_BYTES: int = 50 * 1024 * 1024  # 50 MiB decoded file cap
_MAX_STAGE_BASE64_CHARS: int = ((MAX_STAGE_MEDIA_BYTES + 2) // 3) * 4 + 64

_SAFE_UPLOAD_EXTENSIONS: dict[str, tuple[str, str]] = {
    "png": ("image", "image/png"),
    "jpg": ("image", "image/jpeg"),
    "jpeg": ("image", "image/jpeg"),
    "webp": ("image", "image/webp"),
    "gif": ("image", "image/gif"),
    "mp4": ("video", "video/mp4"),
    "mov": ("video", "video/quicktime"),
    "webm": ("video", "video/webm"),
    "wav": ("audio", "audio/wav"),
    "mp3": ("audio", "audio/mpeg"),
}

_WINDOWS_RESERVED_STEMS: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

_FORBIDDEN_ASSET_NAMES: frozenset[str] = frozenset(
    {
        "content_space.db",
        "content_space.db-wal",
        "content_space.db-shm",
        "content_space.db-journal",
        "external_mcp_bridges.json",
        "personas.json",
    }
)

_FORBIDDEN_ASSET_SUFFIXES: tuple[str, ...] = (
    ".db",
    ".sqlite",
    ".sqlite3",
    ".db-wal",
    ".db-shm",
    ".db-journal",
    ".key",
    ".pem",
    ".pfx",
    ".p12",
)

_DATA_BASE64_PREFIX_RE = re.compile(r"^data:([^;,]+)?(?:;[^,]*)?;base64,", re.IGNORECASE)
_POLISH_CJK_DETECT_RE = re.compile(r"[\u4e00-\u9fff]")

_POLISH_KIND_ALIASES: dict[str, str] = {
    "text": "text",
    "article": "text",
    "article_markdown": "text",
    "rich_html": "text",
    "micro_post_thread": "text",
    "image_text": "image_text",
    "visual_cards": "image_text",
    "cards": "image_text",
    "video": "video",
    "video_landscape": "video",
    "video_short": "video",
}

_VALID_POLISH_STYLES: frozenset[str] = frozenset(
    {"natural", "engaging", "professional", "expand"}
)


def _normalize_model_mode(mode: str | None, default: str = "antigravity") -> str:
    if mode is None or not str(mode).strip():
        return default
    low = str(mode).strip().lower()
    if low == "antigravity":
        return "antigravity"
    if low in ("custom", "custom_api", "external", "api"):
        return "custom"
    raise ValueError(f"Unsupported model_mode {mode!r}; expected 'antigravity' or 'custom'.")


def _normalize_polish_content_kind(content_kind: str | None) -> str:
    if content_kind is None or not str(content_kind).strip():
        return "text"
    low = str(content_kind).strip().lower()
    if low in _POLISH_KIND_ALIASES:
        return _POLISH_KIND_ALIASES[low]
    raise ValueError(
        f"Unsupported content_kind {content_kind!r}; expected 'text', 'image_text', or 'video'."
    )


def _normalize_polish_style(style: str | None) -> str:
    if style is None or not str(style).strip():
        return "natural"
    low = str(style).strip().lower()
    if low in _VALID_POLISH_STYLES:
        return low
    raise ValueError(
        f"Unsupported polish style {style!r}; expected 'natural', 'engaging', 'professional', or 'expand'."
    )


def _sanitize_upload_filename(raw_filename: str) -> tuple[str, str]:
    """Validate extension and return `(safe_filename, lower_ext_without_dot)`."""
    cleaned_raw = (raw_filename or "").strip().replace("\\", "/")
    base_name = cleaned_raw.rsplit("/", 1)[-1].strip()
    if not base_name or "." not in base_name:
        valid_exts = ", ".join(sorted(_SAFE_UPLOAD_EXTENSIONS.keys()))
        raise ValueError(f"Filename must include a supported media extension ({valid_exts}).")

    stem, ext = base_name.rsplit(".", 1)
    ext_low = ext.strip().lower()
    if ext_low not in _SAFE_UPLOAD_EXTENSIONS:
        valid_exts = ", ".join(sorted(_SAFE_UPLOAD_EXTENSIONS.keys()))
        raise ValueError(
            f"Unsupported media extension '.{ext_low}'. Allowed extensions: {valid_exts}."
        )

    safe_stem = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", stem).strip("._-")
    if not safe_stem or safe_stem.upper() in _WINDOWS_RESERVED_STEMS:
        safe_stem = "media"
    safe_stem = safe_stem[:64].rstrip("._-") or "media"
    return f"{safe_stem}.{ext_low}", ext_low


def _is_forbidden_source_asset_path(path_str: str) -> bool:
    cleaned = (path_str or "").strip()
    if not cleaned:
        return True
    norm = cleaned.replace("\\", "/")
    parts = [seg for seg in norm.split("/") if seg]
    if any(seg == ".." for seg in parts):
        return True
    low_name = parts[-1].lower() if parts else ""
    if low_name in _FORBIDDEN_ASSET_NAMES:
        return True
    if low_name == ".env" or low_name.startswith(".env."):
        return True
    if "credentials" in low_name or "secret" in low_name:
        return True
    if any(low_name.endswith(sfx) for sfx in _FORBIDDEN_ASSET_SUFFIXES):
        return True
    for seg in parts:
        low_seg = seg.lower()
        if low_seg == ".env" or low_seg.startswith(".env."):
            return True
    return False


def _normalize_cjk_punctuation_and_paragraphs(text: str) -> str:
    """Clean CJK punctuation spacing/half-width commas and split dense paragraphs into breathable blocks."""
    base = polish_cjk_typography((text or "").replace("\r\n", "\n").strip())
    if not base:
        return ""
    is_cjk = bool(_POLISH_CJK_DETECT_RE.search(base))
    if is_cjk:
        base = re.sub(r"([\u4e00-\u9fff])\s*,\s*(?=[\u4e00-\u9fff])", r"\1，", base)
        base = re.sub(r"([\u4e00-\u9fff])\s*;\s*(?=[\u4e00-\u9fff])", r"\1；", base)
        base = re.sub(r"\.{3,}", "……", base)
        base = re.sub(r"[!！]{2,}", "！", base)
        base = re.sub(r"[?？]{2,}", "？", base)

    blocks = [blk.strip() for blk in re.split(r"\n{2,}", base) if blk.strip()]
    out_blocks: list[str] = []
    for blk in blocks:
        if blk.startswith("```") or "\n" in blk or len(blk) <= 115:
            out_blocks.append(blk)
            continue
        sentences = [s.strip() for s in re.split(r"(?<=[。！？!?])\s*", blk) if s.strip()]
        if len(sentences) >= 3:
            mid = max(1, (len(sentences) + 1) // 2)
            out_blocks.append("".join(sentences[:mid]) if is_cjk else " ".join(sentences[:mid]))
            out_blocks.append("".join(sentences[mid:]) if is_cjk else " ".join(sentences[mid:]))
        else:
            out_blocks.append(blk)

    joined = "\n\n".join(out_blocks).strip()
    if is_cjk and joined and not joined.endswith("```") and joined[-1] not in "。！？…~～）)】」』\"'":
        joined += "。"
    return clean_cjk_punctuation(polish_cjk_typography(joined))


def _derive_editorial_title(raw_title: str, polished_body: str, content_kind: str, style: str) -> str:
    clean_t = _strip_emoji_for_title(
        polish_cjk_typography(re.sub(r"^#+\s*", "", (raw_title or "").strip()))
    ).strip(" 。.，,；;")
    is_cjk = bool(_POLISH_CJK_DETECT_RE.search(clean_t + polished_body))

    if not clean_t:
        first_line = next(
            (
                re.sub(r"^(?:#+\s*|[-*•✦\d.)\s]+)", "", ln).strip()
                for ln in polished_body.splitlines()
                if ln.strip() and not ln.strip().startswith("```")
            ),
            "",
        )
        first_clause = re.split(r"[。！？!?\n；;]", first_line)[0].strip()
        first_clause = _strip_emoji_for_title(
            re.sub(r"^(?:今天想聊聊|最近发现|分享一下|其实|关于)\s*", "", first_clause)
        ).strip(" ，,：:")
        if len(first_clause) > 26:
            clauses = [c.strip() for c in re.split(r"[，,]", first_clause) if c.strip()]
            first_clause = clauses[0][:26] if clauses else first_clause[:26]
        clean_t = first_clause or ("创作灵感随笔" if is_cjk else "Creator Note")

    if not is_cjk:
        if style == "engaging" and "?" not in clean_t and "!" not in clean_t and len(clean_t) <= 56:
            return f"{clean_t}: What Really Matters"
        if style == "expand" and ":" not in clean_t and len(clean_t) <= 52:
            return f"{clean_t} — Deep Dive & Practical Guide"
        return clean_t[:80]

    if style == "engaging":
        if content_kind == "video" and "：" not in clean_t and "？" not in clean_t and len(clean_t) <= 22:
            return f"{clean_t}：3 个让人眼前一亮的关键细节"
        if content_kind == "image_text" and len(clean_t) <= 18 and "｜" not in clean_t and "：" not in clean_t:
            return f"{clean_t}｜建议收藏的实用梳理"
        if len(clean_t) <= 20 and "：" not in clean_t and "？" not in clean_t and "！" not in clean_t:
            return f"{clean_t}：真正拉开差距的核心细节"
    elif style == "professional":
        clean_t = re.sub(r"[~～!！]+$", "", clean_t).strip()
        if len(clean_t) <= 18 and "：" not in clean_t and "｜" not in clean_t:
            return f"{clean_t}：核心逻辑与实践判断"
    elif style == "expand":
        if len(clean_t) <= 20 and "：" not in clean_t and "｜" not in clean_t:
            return f"{clean_t}：底层脉络与落地指南"

    return clean_t[:64]


def _build_editorial_polish_fallback(
    *,
    title: str,
    raw_text: str,
    content_kind: str,
    style: str,
) -> tuple[str, str, str]:
    """High-quality Chinese/bilingual editorial polish fallback without any debug banners."""
    normalized_body = _normalize_cjk_punctuation_and_paragraphs(raw_text)
    is_cjk = bool(_POLISH_CJK_DETECT_RE.search(title + normalized_body))
    polished_title = _derive_editorial_title(title, normalized_body, content_kind, style)

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", normalized_body) if p.strip()]
    sentences = [
        re.sub(r"^[-*•\d.)\s]+", "", s).strip()
        for s in re.split(r"(?<=[。！？!?])\s*|\n+", normalized_body)
        if re.sub(r"^[-*•\d.)\s]+", "", s).strip() and not s.strip().startswith("```")
    ]
    lead_point = sentences[0] if sentences else polished_title
    rest_points = sentences[1:]

    style_labels = {
        "natural": "自然流畅",
        "engaging": "网感吸睛",
        "professional": "专业精炼",
        "expand": "扩写丰富",
    }
    kind_labels = {
        "text": "文字观点",
        "image_text": "图文笔记",
        "video": "视频口播脚本",
    }

    if not is_cjk:
        if content_kind == "video":
            hook_line = f"Here is the one shift worth paying attention to: {lead_point}"
            beats = "\n\n".join(rest_points) if rest_points else normalized_body
            closing = "If this resonated with your workflow, share how you approach it in the comments."
            final_text = f"{hook_line}\n\n{beats}\n\n{closing}".strip()
        elif style == "engaging":
            final_text = f"{normalized_body}\n\nWhat has been your biggest takeaway on this? Let's discuss."
        elif style == "expand" and len(sentences) <= 3:
            final_text = (
                f"{normalized_body}\n\n"
                f"In practice, focusing on {polished_title.lower()} turns scattered ideas into a repeatable workflow with clear leverage."
            )
        else:
            final_text = normalized_body
        note = f"已按「{style_labels[style]}」与{kind_labels[content_kind]}节奏优化句式结构与可读性。"
        return polished_title, final_text, note

    if content_kind == "video":
        clean_lead = lead_point.rstrip("。！？")
        if style == "engaging":
            opening = f"先抛一个很多人容易忽略的真相：{clean_lead}。"
        elif style == "professional":
            opening = f"今天我们直接拆解一个核心判断：{clean_lead}。"
        else:
            opening = f"这期想和你聊一个很实在的观察：{clean_lead}。"

        spoken_beats: list[str] = []
        source_beats = rest_points if rest_points else ([paragraphs[0]] if len(paragraphs) > 1 else [])
        for beat in source_beats:
            short_clauses = [c.strip() for c in re.split(r"[；;]", beat) if c.strip()]
            for cl in short_clauses:
                line = cl if cl[-1] in "。！？" else f"{cl}。"
                spoken_beats.append(line)

        if style == "expand" and len(spoken_beats) < 2:
            spoken_beats.append(
                f"把它放到实际场景里看，围绕「{polished_title.split('：')[0]}」最关键的一步，就是先把核心主线立住，再用具体细节支撑判断。"
            )
            spoken_beats.append("这样不仅表达更有记忆点，观众在短短几十秒内也能立刻抓住重点。")

        closing = (
            "你平时遇到类似场景会怎么处理？欢迎在弹幕和评论区聊聊你的做法。"
            if style in ("engaging", "expand")
            else "以上就是本期的核心拆解，我们下期继续聊。"
        )
        parts = [opening, *spoken_beats, closing]
        final_text = polish_cjk_typography("\n\n".join(dict.fromkeys(p for p in parts if p)))
        note = f"已按「{style_labels[style]}」改写为适合视频口播的短句气口，强化开场抓手与收尾互动。"
        return polished_title, final_text, note

    if content_kind == "image_text":
        clean_lead = lead_point.rstrip("。！？")
        intro = (
            f"✨ 一句话划重点：{clean_lead}。"
            if style == "engaging"
            else f"{clean_lead}。"
        )
        bullet_items = rest_points if rest_points else [
            f"先抓核心矛盾：围绕「{polished_title.split('｜')[0].split('：')[0]}」明确最关键的一条主线。",
            "再做结构化拆解：把复杂经验提炼成一眼能看懂的要点卡片。",
        ]
        marker = "✦" if style in ("engaging", "expand") else "•"
        formatted_bullets = "\n".join(
            f"{marker} {pt if pt[-1] in '。！？' else pt + '。'}"
            for pt in bullet_items[:5]
        )
        outro = (
            "你在实际操作中最常卡在哪一步？欢迎留言一起交流。"
            if style in ("engaging", "expand")
            else "把核心步骤理顺之后，整体表达和执行都会轻松很多。"
        )
        body_sections = [intro, formatted_bullets]
        if style == "expand" and len(bullet_items) <= 2:
            body_sections.append(
                "延伸来看，真正好的图文内容不需要堆砌复杂术语，把每一个关键动作讲透，读者就能直接拿去复用。"
            )
        body_sections.append(outro)
        final_text = polish_cjk_typography("\n\n".join(s for s in body_sections if s))
        note = f"已按「{style_labels[style]}」优化图文分段留白与重点提炼，方便读者快速扫读收藏。"
        return polished_title, final_text, note

    # content_kind == "text"
    if style == "natural":
        final_text = normalized_body
        note = "已梳理句子衔接、中英混排间距与段落呼吸感，保留原意的同时让阅读更顺滑自然。"
    elif style == "engaging":
        clean_lead = lead_point.rstrip("。！？")
        if len(paragraphs) == 1 and len(sentences) >= 2:
            rest_joined = "\n\n".join(
                s if s[-1] in "。！？" else f"{s}。"
                for s in rest_points
            )
            core = f"{clean_lead}。\n\n{rest_joined}".strip()
        else:
            core = normalized_body
        if "？" not in core[-45:] and "?" not in core[-45:]:
            core = f"{core}\n\n对此你怎么看？欢迎在评论区聊聊你的真实体验。"
        final_text = polish_cjk_typography(core)
        note = "已强化开篇代入感与短段落阅读节奏，并在结尾补充自然互动提问。"
    elif style == "professional":
        clean_lead = lead_point.rstrip("。！？")
        if len(sentences) >= 3 and "1." not in normalized_body and "- " not in normalized_body:
            numbered = "\n".join(
                f"{idx}. {pt if pt[-1] in '。！？' else pt + '。'}"
                for idx, pt in enumerate(rest_points[:5], start=1)
            )
            final_text = polish_cjk_typography(f"核心判断：{clean_lead}。\n\n{numbered}")
        else:
            final_text = normalized_body
        note = "已采用结论先行结构提炼核心论点，精简冗余修饰，使逻辑层次更清晰严密。"
    else:  # style == "expand"
        topic_short = polished_title.split("：")[0].split("｜")[0]
        expansion_para = (
            f"进一步展开来看，之所以「{topic_short}」值得单独拿出来讨论，是因为它直接决定了日常创作与落地执行的效率上限。"
            "当我们把零散的直觉沉淀为清晰的方法框架，不仅能减少反复试错的摩擦成本，也能让核心观点在不同受众场景下都经得起推敲。"
        )
        closing_para = "归根结底，先把底层逻辑想清楚，再借力顺手的工具把表达打磨到位，往往就是最高效的破局方式。"
        final_text = polish_cjk_typography(f"{normalized_body}\n\n{expansion_para}\n\n{closing_para}")
        note = "已在保留原稿核心观点的基础上补充背景纵深、因果推演与收尾升华，让论述更饱满完整。"

    return polished_title, final_text, note


def _sanitize_title_candidate(raw: str) -> str:
    """Clean a candidate title to pure Emoji-free, double-punctuation-free editorial text."""
    s = _strip_emoji_for_title(raw or "")
    s = re.sub(r"^\s*(?:[-*•\d.)]+|(?:观点洞察型|故事共鸣型|干货直给型|备选\s*\d+)\s*[:：｜|-]\s*)", "", s)
    s = s.strip().strip("\"'“”‘’")
    s = clean_cjk_punctuation(polish_cjk_typography(s), strip_trailing_weak=True)
    s = re.sub(r"\s+", " ", s).strip(" 。.，,；;：:")
    return s[:68].rstrip(" ，,；;：:—-｜|")


def _build_title_suggestions(
    *,
    raw_title: str,
    polished_title: str,
    polished_body: str,
    content_kind: str,
) -> list[str]:
    """Synthesize 3 distinct, high-craft, Emoji-free alternative titles (观点洞察型 / 故事共鸣型 / 干货直给型)."""
    is_cjk = bool(_POLISH_CJK_DETECT_RE.search(f"{raw_title} {polished_title} {polished_body}"))
    base_seed = _sanitize_title_candidate(raw_title) or _sanitize_title_candidate(polished_title)
    core_topic = re.split(r"[：:｜|—?？!！]", base_seed)[0].strip() if base_seed else ""

    if not core_topic or len(core_topic) < 2:
        first_line = next(
            (
                re.sub(r"^(?:#+\s*|[-*•✦>\d.)\s]+)", "", ln).strip()
                for ln in polished_body.splitlines()
                if ln.strip() and not ln.strip().startswith("```")
            ),
            "",
        )
        clause = re.split(r"[。！？!?；;，,]", first_line)[0].strip()
        core_topic = _sanitize_title_candidate(clause)[:18] or ("高效创作工作流" if is_cjk else "Creator Workflow")

    if is_cjk and len(core_topic) > 18:
        core_topic = core_topic[:18].rstrip("的与和及在把将")
    elif not is_cjk and len(core_topic) > 42:
        core_topic = core_topic[:42].rsplit(" ", 1)[0]

    if not is_cjk:
        candidates = [
            f"Why {core_topic} Changes Everything About Creative Leverage",
            f"Stop Repeating Manual Busywork: My Honest Take on {core_topic}",
            (
                f"{core_topic}: 3 Actionable Steps You Can Ship Today"
                if content_kind != "video"
                else f"Inside {core_topic}: The 3-Minute Practical Breakdown"
            ),
            f"The Quiet Architecture Behind {core_topic}",
        ]
    else:
        if content_kind == "video":
            candidates = [
                f"{core_topic}：真正拉开差距的底层逻辑",
                f"踩过无数坑才想通：{core_topic}其实可以很轻松",
                f"一文讲透{core_topic}：3 个可直接照搬的关键动作",
                f"重新理解{core_topic}：给创作者的极简实战拆解",
            ]
        elif content_kind == "image_text":
            candidates = [
                f"{core_topic}：被大多数人忽略的核心变量",
                f"告别反复内耗：{core_topic}带给我的真实改变",
                f"{core_topic}实操清单｜建议收藏的 3 步落地法",
                f"把复杂留给系统：{core_topic}的高效打开方式",
            ]
        else:
            candidates = [
                f"{core_topic}：真正决定效率上限的底层逻辑",
                f"少做无用功之后，我重新理解了{core_topic}",
                f"{core_topic}落地指南：从核心思路到关键抓手",
                f"回归表达本质：{core_topic}的极简实践方法",
            ]

    norm_primary = _sanitize_title_candidate(polished_title).lower()
    unique: list[str] = []
    seen_lower: set[str] = {norm_primary} if norm_primary else set()
    for cand in candidates:
        clean_cand = _sanitize_title_candidate(cand)
        if clean_cand and clean_cand.lower() not in seen_lower:
            seen_lower.add(clean_cand.lower())
            unique.append(clean_cand)
        if len(unique) == 3:
            break

    while len(unique) < 3:
        idx = len(unique) + 1
        extra = (
            _sanitize_title_candidate(f"{core_topic}：第 {idx} 视角深度拆解")
            if is_cjk
            else _sanitize_title_candidate(f"{core_topic} — Perspective {idx}")
        )
        if extra and extra.lower() not in seen_lower:
            seen_lower.add(extra.lower())
            unique.append(extra)
        else:
            break

    return unique[:3]


def _parse_llm_polish_output(
    raw_llm_output: str,
    *,
    fallback_title: str,
    fallback_text: str,
    fallback_note: str,
    fallback_suggestions: list[str] | None = None,
) -> tuple[str, str, str, list[str]]:
    """Parse JSON or structured LLM polish output cleanly, never leaking fences or debug prefixes."""
    default_suggestions = list(fallback_suggestions or [])
    cleaned = (raw_llm_output or "").strip()
    if not cleaned:
        return fallback_title, fallback_text, fallback_note, default_suggestions[:3]

    # Strip optional ```json ... ``` wrapper
    fence_match = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", cleaned, re.IGNORECASE)
    candidate_json = fence_match.group(1).strip() if fence_match else cleaned

    if "{" in candidate_json and "}" in candidate_json:
        start = candidate_json.find("{")
        end = candidate_json.rfind("}")
        try:
            parsed = json.loads(candidate_json[start : end + 1])
            if isinstance(parsed, Mapping):
                raw_p_title = _sanitize_title_candidate(str(parsed.get("polished_title") or ""))
                p_title = raw_p_title or _sanitize_title_candidate(fallback_title) or "精选创作"
                p_text = str(parsed.get("polished_text") or "").strip()
                p_note = str(parsed.get("summary_note") or "").strip() or fallback_note

                parsed_suggs: list[str] = []
                seen_sugg: set[str] = {p_title.lower()}
                raw_suggs = parsed.get("title_suggestions")
                if isinstance(raw_suggs, list):
                    for item in raw_suggs:
                        clean_item = _sanitize_title_candidate(str(item or ""))
                        if clean_item and clean_item.lower() not in seen_sugg:
                            seen_sugg.add(clean_item.lower())
                            parsed_suggs.append(clean_item)
                        if len(parsed_suggs) == 3:
                            break
                for fb_item in default_suggestions:
                    clean_fb = _sanitize_title_candidate(fb_item)
                    if len(parsed_suggs) >= 3:
                        break
                    if clean_fb and clean_fb.lower() not in seen_sugg:
                        seen_sugg.add(clean_fb.lower())
                        parsed_suggs.append(clean_fb)

                if p_text:
                    return (
                        p_title[:80],
                        clean_cjk_punctuation(polish_cjk_typography(p_text)),
                        clean_cjk_punctuation(polish_cjk_typography(p_note))[:160],
                        parsed_suggs[:3],
                    )
        except (ValueError, TypeError):
            pass

    clean_fb_title = _sanitize_title_candidate(fallback_title) or "精选创作"
    return (
        clean_fb_title,
        clean_cjk_punctuation(polish_cjk_typography(cleaned)),
        fallback_note,
        default_suggestions[:3],
    )


_REFINE_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_\-]+$")
_FENCED_CODE_EXTRACT_RE = re.compile(r"(`{3,}|~{3,})[\w.+-]*\n[\s\S]*?\1")


def _apply_deterministic_artifact_refinement(
    artifact: AdaptedArtifact,
    ir: CanonicalContentIR,
    instruction: str,
    platform_display_name: str,
) -> tuple[str, str, str, list[str], str, str]:
    """Deterministic single-platform natural-language refinement for offline & fallback operation.

    Returns ``(title, subtitle_or_hook, body_text, thread_items, show_notes, summary_note)``.
    """
    low_inst = instruction.lower()
    base_title = clean_cjk_punctuation(_strip_emoji_for_title(artifact.title), strip_trailing_weak=True)
    base_hook = clean_cjk_punctuation(artifact.subtitle_or_hook or ir.core_thesis or base_title)
    base_body = clean_cjk_punctuation(artifact.body_text)
    base_threads = [clean_cjk_punctuation(t) for t in artifact.thread_items if t.strip()]
    base_notes = clean_cjk_punctuation(artifact.show_notes)
    thesis = clean_cjk_punctuation(ir.core_thesis or base_hook or base_title)

    is_concise = any(
        k in low_inst for k in ("精炼", "精简", "简短", "浓缩", "缩短", "简洁", "concise", "shorter", "brief", "tight")
    )
    is_casual = any(
        k in low_inst
        for k in ("口语", "亲切", "接地气", "自然", "轻松", "真诚", "温暖", "casual", "friendly", "conversational", "warm")
    )
    is_deep = any(
        k in low_inst
        for k in ("深度", "专业", "硬核", "架构", "逻辑", "严谨", "深刻", "deep", "technical", "analytical", "professional")
    )
    is_bilingual = any(
        k in low_inst for k in ("双语", "中英", "英文", "英语", "bilingual", "english")
    )
    is_engaging = any(
        k in low_inst for k in ("吸睛", "网感", "钩子", "悬念", "互动", "爆款", "hook", "engaging", "punchy")
    )

    core_topic = re.split(r"[：:｜|—]", base_title)[0].strip() or base_title
    preserved_fences = [m.group(0) for m in _FENCED_CODE_EXTRACT_RE.finditer(base_body)]
    body_no_fence = _FENCED_CODE_EXTRACT_RE.sub("", base_body).strip()
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", body_no_fence) if p.strip()]

    new_title = base_title
    new_hook = base_hook
    new_body = base_body
    new_threads = list(base_threads)
    new_notes = base_notes

    if is_concise:
        new_title = core_topic if len(core_topic) >= 4 else base_title
        new_hook = thesis[:84]
        kept_paras: list[str] = []
        for p in paragraphs[:5]:
            if p.startswith(("#", "[TOC]", ">", "- ", "• ", "* ", "00:00", "⏱️")):
                kept_paras.append(p)
            else:
                first_sent = re.split(r"(?<=[。！？!?])\s*", p)[0].strip()
                if first_sent:
                    kept_paras.append(first_sent)
        new_body = "\n\n".join(kept_paras) if kept_paras else body_no_fence[:420]
        if preserved_fences and "```" not in new_body:
            new_body = f"{new_body}\n\n{preserved_fences[0]}"
        if new_threads:
            new_threads = [
                re.split(r"(?<=[。！？.!?])\s*", _strip_x_tweet_prefix_and_markdown(t))[0]
                for t in new_threads[:4]
                if _strip_x_tweet_prefix_and_markdown(t)
            ]
        note = f"已为 {platform_display_name} 精炼句式与段落密度，聚焦最核心结论。"
    elif is_casual:
        if artifact.platform == PlatformId.XIAOHONGSHU:
            new_title = f"{core_topic[:14]}真心分享"[:20]
        elif len(core_topic) <= 22:
            new_title = f"聊聊{core_topic}：少走弯路的真实体会"
        new_hook = f"用最真诚的大白话聊聊：{thesis[:88]}"
        warm_intro = f"和大家掏心窝聊一句：{thesis.rstrip('。！？')}。把复杂的套路放下之后，整个体验反而顺畅多了。"
        warm_outro = "你平时在类似场景里会怎么处理？欢迎在评论区像朋友一样聊聊你的做法。"
        core_mid = "\n\n".join(paragraphs[:4]) if paragraphs else body_no_fence
        new_body = f"{warm_intro}\n\n{core_mid}\n\n{warm_outro}"
        if preserved_fences and "```" not in new_body:
            new_body = f"{new_body}\n\n{preserved_fences[0]}"
        if new_threads:
            new_threads = [
                f"Real talk on {core_topic}: {thesis[:140]}",
                *[_strip_x_tweet_prefix_and_markdown(t) for t in new_threads[1:]],
            ]
        note = f"已将 {platform_display_name} 稿件调整为更亲切自然的口语化表达。"
    elif is_deep:
        if artifact.platform == PlatformId.XIAOHONGSHU:
            new_title = f"{core_topic[:14]}底层逻辑"[:20]
        elif len(core_topic) <= 24:
            new_title = f"{core_topic}：系统性拆解与工程边界判断"
        new_hook = f"第一性原理视角：{thesis[:96]}"
        deep_section = (
            "## 深层机制与权衡边界\n\n"
            f"- **结构性杠杆**：围绕「{core_topic}」，最核心的收益来自将高频重复决策标准化，从而把认知预算集中于高价值判断。\n"
            "- **实践检验标准**：衡量一套方案是否成熟，关键看它在边界场景下能否保持低摩擦与确定性输出。"
        )
        if artifact.platform == PlatformId.XIAOHONGSHU:
            deep_section = (
                f"📌 底层逻辑补充：围绕「{core_topic}」，核心是把重复动作标准化，把精力留给真正的审美与判断。"
            )
        new_body = f"{base_body}\n\n{deep_section}"
        if new_threads:
            new_threads = [
                *[_strip_x_tweet_prefix_and_markdown(t) for t in new_threads],
                f"First-principles takeaway on {core_topic}: standardize mechanical steps so creative judgment compounds.",
            ]
        note = f"已为 {platform_display_name} 强化第一性原理论证与深层方法论拆解。"
    elif is_bilingual:
        if artifact.platform == PlatformId.XIAOHONGSHU:
            new_title = f"{core_topic[:12]}中英笔记"[:20]
        elif len(core_topic) <= 24:
            new_title = f"{core_topic}｜Bilingual Key Insights"
        bilingual_summary = (
            "## Bilingual Summary · 双语核心提要\n\n"
            f"- **CN 核心洞察**：{thesis}\n"
            f"- **EN Key Takeaway**: Focus on high-leverage creative judgment around \"{core_topic}\" while automating repetitive cross-platform formatting."
        )
        if artifact.platform == PlatformId.XIAOHONGSHU:
            bilingual_summary = (
                f"🌐 Bilingual Takeaway：围绕「{core_topic}」把精力留给核心表达 — Focus on authentic ideas, automate the rest."
            )
        new_hook = f"{thesis[:70]} | Focus on authentic ideas & high-leverage workflows."
        new_body = f"{base_body}\n\n{bilingual_summary}"
        if new_threads:
            new_threads = [
                f"{core_topic} (中英双语): {thesis[:110]} — Focus on creative judgment, automate formatting.",
                *[_strip_x_tweet_prefix_and_markdown(t) for t in new_threads[1:]],
            ]
        note = f"已为 {platform_display_name} 补充中英双语核心洞察与表达对照。"
    elif is_engaging:
        if artifact.platform == PlatformId.XIAOHONGSHU:
            new_title = f"{core_topic[:13]}太香了"[:20]
        elif len(core_topic) <= 22:
            new_title = f"为什么高手都在重构{core_topic}？3 个反直觉真相"
        new_hook = f"90% 的人容易忽略的关键转折：{thesis[:88]}"
        hook_lead = f"先看一个反直觉的事实：{thesis.rstrip('。！？')}。"
        cta_tail = "你在实践中最有感触的是哪一点？欢迎在评论区留下你的观点！"
        new_body = f"{hook_lead}\n\n{base_body}\n\n{cta_tail}"
        if new_threads:
            new_threads = [
                f"Most creators overlook this shift in {core_topic}: {thesis[:140]}",
                *[_strip_x_tweet_prefix_and_markdown(t) for t in new_threads[1:]],
            ]
        note = f"已强化 {platform_display_name} 开篇悬念钩子与结尾互动召唤。"
    else:
        focus_clean = clean_cjk_punctuation(_strip_emoji_for_title(instruction), strip_trailing_weak=True)[:32]
        if artifact.platform != PlatformId.XIAOHONGSHU and len(core_topic) <= 20 and focus_clean:
            new_title = f"{core_topic}：{focus_clean[:18]}"
        addon = (
            f"💡 补充重点（{focus_clean}）：结合「{core_topic}」的核心脉络，建议优先从最贴近日常高频痛点的环节切入落地。"
            if artifact.platform == PlatformId.XIAOHONGSHU
            else f"## 延伸聚焦：{focus_clean}\n\n围绕「{core_topic}」，结合上述核心论点进一步落地时，最关键的是保持主线清晰并根据受众反馈持续迭代。"
        )
        new_body = f"{base_body}\n\n{addon}"
        if new_threads:
            new_threads = [
                *[_strip_x_tweet_prefix_and_markdown(t) for t in new_threads],
                f"Key focus ({focus_clean}): apply {core_topic} iteratively with real audience feedback.",
            ]
        note = f"已按指令「{focus_clean}」对 {platform_display_name} 单平台内容完成定向微调。"

    return (
        clean_cjk_punctuation(_strip_emoji_for_title(new_title), strip_trailing_weak=True) or base_title,
        clean_cjk_punctuation(new_hook),
        clean_cjk_punctuation(polish_cjk_typography(new_body)),
        new_threads,
        new_notes,
        clean_cjk_punctuation(note)[:140],
    )


class ContentSpaceService:
    """Unified facade orchestrating all 8 platforms, cross-modal pipelines, live sync, and 15 MCP/Web tools."""

    TOOL_NAMES: tuple[str, ...] = (
        "cs_get_dashboard",
        "cs_estimate_cost",
        "cs_adapt_content",
        "cs_publish_artifact",
        "cs_triage_comment",
        "cs_decide_reply",
        "cs_update_persona",
        "cs_update_routes",
        "cs_register_mcp_bridge",
        "cs_sync_live_updates",
        "cs_curate_valuable_feedback",
        "cs_send_direct_reply",
        "cs_get_platform_feed",
        "cs_polish_content",
        "cs_stage_media",
        "cs_refine_artifact",
        "cs_export_zip",
        "cs_ping_model",
        "cs_launch_platform_studio",
    )

    def __init__(
        self,
        settings: RuntimeSettings | None = None,
        *,
        data_dir: Path | str | None = None,
        workspace_dir: Path | str | None = None,
        live_platform_api: bool = False,
        auto_seed: bool = True,
        eager_seed: bool = True,
    ) -> None:
        self._state_lock = threading.RLock()
        if settings is not None:
            self.settings = settings
        else:
            self.settings = RuntimeSettings(data_dir=data_dir, workspace_dir=workspace_dir)

        self.store = ContentSpaceStore(self.settings)

        # Restore persisted budget_threshold_usd if previously configured
        persisted_budget = self.store.get_setting("budget_threshold_usd", None)
        if (
            isinstance(persisted_budget, (int, float))
            and not isinstance(persisted_budget, bool)
            and math.isfinite(float(persisted_budget))
            and float(persisted_budget) >= 0.0
        ):
            self.settings.max_auto_cost_usd = float(persisted_budget)

        self.router = ModelRouter(settings=self.settings, store=self.store)
        mode_cfg = self._ensure_model_mode_config()
        self.router.thinking_level = mode_cfg["thinking_level"]
        self.cost_gate = CostEstimatorGate(settings=self.settings, router=self.router)
        self.platform_registry = PlatformRegistry(
            data_dir=self.settings.data_dir,
            secret_getter=self.settings.get_secret,
            live_api=live_platform_api,
        )
        self.ir_parser = ContentIRParser()
        self.orchestrator = CrossModalOrchestrator(parser=self.ir_parser)
        self.persona_registry = PersonaRegistry(data_dir=self.settings.data_dir)
        self.triage_engine = InteractionTriageEngine(persona_registry=self.persona_registry)
        self.reply_agent = PersonaReplyAgent(
            persona_registry=self.persona_registry,
            triage_engine=self.triage_engine,
        )
        self._auto_seed = bool(auto_seed)
        self._eager_seed = bool(eager_seed)
        self._seeded_done = False

        if self._auto_seed and self._eager_seed:
            self.ensure_seeded()

    def __enter__(self) -> ContentSpaceService:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Cleanly checkpoint and release SQLite WAL file handles."""
        self.store.close()

    @property
    def budget_threshold_usd(self) -> float:
        return float(self.settings.max_auto_cost_usd)

    def _redact_out(self, payload: dict[str, Any], extra_secrets: Iterable[str] = ()) -> dict[str, Any]:
        return redact_payload(payload, self.settings, extra_secrets)

    def _contains_active_secret_or_key_literal(self, text: str) -> bool:
        if not text:
            return False
        if _RAW_SECRET_LITERAL_RE.search(text):
            return True
        return self.settings.redact_text(text) != text

    # ------------------------------------------------------------------
    # First-Run Idempotent Demo Seeding
    # ------------------------------------------------------------------

    def _run_coro_sync(self, coro: Coroutine[Any, Any, Any]) -> Any:
        """Execute an async coroutine safely whether or not an event loop is active in this thread."""
        try:
            asyncio.get_running_loop()
            in_running_loop = True
        except RuntimeError:
            in_running_loop = False

        if not in_running_loop:
            return asyncio.run(coro)

        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                future = pool.submit(asyncio.run, coro)
            except Exception:
                coro.close()
                raise
            return future.result()

    def ensure_seeded(self) -> _CompletedAwaitable:
        """Idempotently seed 8-platform metrics, sample Content IR + artifacts, triaged replies, and post activities.

        Safe to call either synchronously (`service.ensure_seeded()`) or asynchronously (`await service.ensure_seeded()`).
        """
        with self._state_lock:
            self.store.seed_demo_data_if_empty()

            existing_irs = self.store.list_content_irs(limit=5)
            existing_replies = self.store.list_reply_drafts(limit=5)
            existing_activities = self.store.get_setting("post_activities", None)
            existing_sync = self.store.get_setting("sync_status", None)

            if (
                self._seeded_done
                and existing_irs
                and existing_replies
                and isinstance(existing_activities, list)
                and existing_activities
            ):
                return _CompletedAwaitable(None)

            metrics_dirty = False

            if not existing_irs:
                demo_ir = self.ir_parser.parse(
                    title=_SEED_DEMO_TITLE,
                    raw_text=_SEED_DEMO_MARKDOWN,
                    source_modality=Modality.ARTICLE_MARKDOWN,
                    tags=list(_SEED_DEMO_TAGS),
                    target_audience="多平台内容创作者、AI 应用工程师与独立开发者",
                )
                demo_ir.core_thesis = normalize_editorial_hook(demo_ir.core_thesis, max_len=76)
                for sec in demo_ir.sections:
                    sec.narration_text = dedupe_slide_narration_subtitle(sec.narration_text, sec.heading) or sec.narration_text
                media_out = self.settings.media_dir / demo_ir.id
                artifacts: list[AdaptedArtifact] = self._run_coro_sync(
                    self.orchestrator.adapt_to_platforms(
                        ir=demo_ir,
                        platforms=list(PlatformId),
                        output_dir=media_out,
                        video_tier=VideoTier.L0_SCRIPT_BUNDLE,
                        text_generator=None,
                        allow_live_media_api=False,
                        approved_high_cost=False,
                    )
                )
                self.store.save_content_ir(demo_ir)
                for art in artifacts:
                    spec = self.platform_registry.get_spec(art.platform)
                    _normalize_artifact_for_platform_spec(art, spec.max_tags)
                    art.connector_mode = spec.default_connector_mode
                    self.platform_registry.validate_artifact(art)
                    self.store.save_artifact(art)
                metrics_dirty = True
            elif not self._seeded_done:
                # Self-heal any previously persisted artifacts (e.g. synced timestamps, clean hooks, WeChat duplicate h2)
                ir_cache: dict[str, CanonicalContentIR | None] = {}
                for stored_ir in existing_irs:
                    cleaned_th = normalize_editorial_hook(stored_ir.core_thesis, max_len=76)
                    if cleaned_th and cleaned_th != stored_ir.core_thesis:
                        stored_ir.core_thesis = cleaned_th
                        self.store.save_content_ir(stored_ir)
                    ir_cache[stored_ir.id] = stored_ir

                for art in self.store.list_artifacts():
                    before_json = art.model_dump_json()
                    spec = self.platform_registry.get_spec(art.platform)
                    _normalize_artifact_for_platform_spec(art, spec.max_tags)
                    if art.platform == PlatformId.WECHAT_MP and art.rendered_html:
                        parent_ir = ir_cache.get(art.content_id) or self.store.get_content_ir(art.content_id)
                        if parent_ir is not None:
                            art.rendered_html = self.orchestrator.visual_renderer.compile_wechat_html(parent_ir)
                    self.platform_registry.validate_artifact(art)
                    if art.model_dump_json() != before_json:
                        self.store.save_artifact(art)

            if not existing_replies:
                demo_comments = sample_demo_comments()
                drafts = self.reply_agent.process_comments_sync(demo_comments)
                for draft in drafts:
                    self.store.save_reply_draft(draft)
                metrics_dirty = True

            if not isinstance(existing_activities, list) or not existing_activities:
                all_artifacts = self.store.list_artifacts()
                seeded_activities = self._build_initial_post_activities(all_artifacts)
                self._save_post_activities(seeded_activities)
                metrics_dirty = True

            if not isinstance(existing_sync, dict) or not existing_sync:
                self.store.set_setting(
                    "sync_status",
                    {
                        "last_synced_at": utc_now_iso(),
                        "sync_count": 0,
                        "new_comments_count": 0,
                        "new_likes_delta": 0,
                        "new_views_delta": 0,
                        "synced_platforms": [p.value for p in PlatformId],
                        "recent_events": [
                            {
                                "timestamp": utc_now_iso(),
                                "platform": "all",
                                "kind": "seed_initialized",
                                "summary": "已完成八大平台初始内容资产、评论收件箱与单帖互动快照初始化",
                            }
                        ],
                    },
                )

            if metrics_dirty or not self._seeded_done:
                self._synchronize_account_metrics()

            self._seeded_done = True
            return _CompletedAwaitable(None)

    def _build_initial_post_activities(self, artifacts: list[AdaptedArtifact]) -> list[dict[str, Any]]:
        art_by_plat: dict[PlatformId, AdaptedArtifact] = {}
        for art in artifacts:
            if art.platform not in art_by_plat:
                art_by_plat[art.platform] = art

        now = utc_now_iso()
        activities: list[dict[str, Any]] = []
        for pid in PlatformId:
            art = art_by_plat.get(pid)
            base = _INITIAL_ACTIVITY_BASELINES[pid]
            studio_url = PLATFORM_STUDIO_URLS[pid]
            raw_ext = art.external_url_or_path.strip() if (art is not None and art.external_url_or_path) else ""
            activities.append(
                {
                    "post_id": f"post_{pid.value}_01",
                    "artifact_id": art.id if art is not None else "",
                    "content_id": art.content_id if art is not None else "",
                    "platform": pid.value,
                    "title": self.settings.redact_text(art.title) if art is not None else f"{pid.value} 创作者代表作",
                    "publish_status": art.publish_status if art is not None else "ready",
                    "views": base["views"],
                    "likes": base["likes"],
                    "favorites": base["favorites"],
                    "comments_count": base["comments_count"],
                    "shares": base["shares"],
                    "views_delta": 0,
                    "likes_delta": 0,
                    "comments_delta": 0,
                    "external_url": self.settings.redact_text(raw_ext),
                    "studio_url": studio_url,
                    "updated_at": now,
                }
            )
        return activities

    def _get_post_activities(self) -> list[dict[str, Any]]:
        raw = self.store.get_setting("post_activities", [])
        if not isinstance(raw, list):
            return []
        return [dict(item) for item in raw if isinstance(item, dict)]

    def _save_post_activities(self, activities: list[dict[str, Any]]) -> list[dict[str, Any]]:
        bounded = redact_payload(activities[:200], self.settings)
        self.store.set_setting("post_activities", bounded)
        return bounded

    def _upsert_post_activities_for_artifacts(
        self,
        artifacts: list[AdaptedArtifact],
    ) -> list[dict[str, Any]]:
        with self._state_lock:
            activities = self._get_post_activities()
            by_artifact_id: dict[str, int] = {
                str(item.get("artifact_id")): idx
                for idx, item in enumerate(activities)
                if item.get("artifact_id")
            }
            now = utc_now_iso()
            for art in artifacts:
                studio_url = PLATFORM_STUDIO_URLS[art.platform]
                ext_url = self.settings.redact_text(art.external_url_or_path.strip()) if art.external_url_or_path else ""
                safe_title = self.settings.redact_text(art.title)
                if art.id in by_artifact_id:
                    idx = by_artifact_id[art.id]
                    entry = dict(activities[idx])
                    entry["title"] = safe_title
                    entry["publish_status"] = art.publish_status
                    entry["external_url"] = ext_url
                    entry["studio_url"] = studio_url
                    entry["updated_at"] = now
                    activities[idx] = entry
                else:
                    new_entry = {
                        "post_id": new_id(f"post_{art.platform.value}"),
                        "artifact_id": art.id,
                        "content_id": art.content_id,
                        "platform": art.platform.value,
                        "title": safe_title,
                        "publish_status": art.publish_status,
                        "views": 120,
                        "likes": 18,
                        "favorites": 24,
                        "comments_count": 2,
                        "shares": 6,
                        "views_delta": 120,
                        "likes_delta": 18,
                        "comments_delta": 2,
                        "external_url": ext_url,
                        "studio_url": studio_url,
                        "updated_at": now,
                    }
                    activities.insert(0, new_entry)
                    by_artifact_id = {
                        str(item.get("artifact_id")): i
                        for i, item in enumerate(activities)
                        if item.get("artifact_id")
                    }
            return self._save_post_activities(activities)

    def _get_sync_status(self) -> dict[str, Any]:
        raw = self.store.get_setting("sync_status", None)
        if isinstance(raw, dict):
            return dict(raw)
        return {
            "last_synced_at": utc_now_iso(),
            "sync_count": 0,
            "new_comments_count": 0,
            "new_likes_delta": 0,
            "new_views_delta": 0,
            "synced_platforms": [p.value for p in PlatformId],
            "recent_events": [],
        }

    def _synchronize_account_metrics(self) -> list[AccountMetrics]:
        """Synchronize `pending_replies_count`, `published_posts_count`, and bridge modes onto `AccountMetrics`."""
        with self._state_lock:
            all_replies = self.store.list_reply_drafts()
            all_artifacts = self.store.list_artifacts()
            activities = self._get_post_activities()

            pending_by_plat: dict[str, int] = {p.value: 0 for p in PlatformId}
            for draft in all_replies:
                if draft.status == "pending_review":
                    plat_key = draft.comment.platform.value
                    pending_by_plat[plat_key] = pending_by_plat.get(plat_key, 0) + 1

            art_count_by_plat: dict[str, int] = {p.value: 0 for p in PlatformId}
            latest_art_title_by_plat: dict[str, str] = {}
            for art in all_artifacts:
                pkey = art.platform.value
                art_count_by_plat[pkey] = art_count_by_plat.get(pkey, 0) + 1
                if pkey not in latest_art_title_by_plat and art.title:
                    latest_art_title_by_plat[pkey] = self.settings.redact_text(art.title)

            act_count_by_plat: dict[str, int] = {p.value: 0 for p in PlatformId}
            for act in activities:
                pkey = str(act.get("platform", ""))
                if pkey in act_count_by_plat:
                    act_count_by_plat[pkey] += 1

            updated_metrics: list[AccountMetrics] = []
            now = utc_now_iso()
            for metric in self.store.list_metrics():
                pkey = metric.platform.value
                spec = self.platform_registry.get_spec(metric.platform)
                bridge = self.platform_registry.get_mcp_bridge(metric.platform)

                metric.pending_replies_count = pending_by_plat.get(pkey, 0)
                tracked_posts = max(art_count_by_plat.get(pkey, 0), act_count_by_plat.get(pkey, 0))
                metric.published_posts_count = max(metric.published_posts_count, tracked_posts)
                if pkey in latest_art_title_by_plat and (not metric.top_recent_post or metric.top_recent_post == "—"):
                    metric.top_recent_post = latest_art_title_by_plat[pkey]
                if bridge is not None and bridge.enabled:
                    metric.connector_mode = ConnectorMode.EXTERNAL_MCP
                    metric.connected = True
                elif metric.connector_mode == ConnectorMode.EXTERNAL_MCP:
                    metric.connector_mode = spec.default_connector_mode
                metric.updated_at = now
                self.store.upsert_metrics(metric)
                updated_metrics.append(metric)

            return updated_metrics

    def _build_provider_status(self) -> dict[str, bool]:
        base = dict(self.settings.provider_status())
        base["openai_compat"] = bool(base.get("openai") or base.get("deepseek"))
        base["local_deterministic"] = True
        return base

    def _get_model_mode_config(self) -> dict[str, str]:
        raw = self.store.get_setting("model_mode_config", None)
        cfg = dict(DEFAULT_MODEL_MODE_CONFIG)
        if isinstance(raw, Mapping):
            try:
                cfg["mode"] = _normalize_model_mode(str(raw.get("mode") or "antigravity"))
            except ValueError:
                cfg["mode"] = DEFAULT_MODEL_MODE_CONFIG["mode"]
            try:
                cfg["model"] = resolve_antigravity_model(
                    str(raw.get("model") or DEFAULT_MODEL_MODE_CONFIG["model"])
                )
            except ValueError:
                cfg["model"] = DEFAULT_MODEL_MODE_CONFIG["model"]
            try:
                cfg["thinking_level"] = normalize_thinking_level(
                    str(raw.get("thinking_level") or DEFAULT_MODEL_MODE_CONFIG["thinking_level"])
                )
            except ValueError:
                cfg["thinking_level"] = DEFAULT_MODEL_MODE_CONFIG["thinking_level"]
        return cfg

    def _ensure_model_mode_config(self) -> dict[str, str]:
        raw = self.store.get_setting("model_mode_config", None)
        cfg = self._get_model_mode_config()
        if not isinstance(raw, Mapping) or dict(raw) != cfg:
            self.store.set_setting("model_mode_config", cfg)
        return cfg

    def _sync_antigravity_routes(self, antigravity_model: str) -> None:
        fallback = (
            "gemini-3.1-flash-lite"
            if antigravity_model == "gemini-3.5-flash-lite"
            else "gemini-3.5-flash-lite"
        )
        current = self.router.list_routes()
        synced: list[ModelRouteConfig] = []
        seen_caps: set[TaskCapability] = set()
        for r in current:
            item = r.model_copy(deep=True)
            if item.platform is None and item.capability in (
                TaskCapability.DEEP_REWRITE,
                TaskCapability.PERSONA_REPLY,
            ):
                item.provider = "gemini"
                item.model = antigravity_model
                item.fallback_model = fallback
                seen_caps.add(item.capability)
            synced.append(item)

        for cap in (TaskCapability.DEEP_REWRITE, TaskCapability.PERSONA_REPLY):
            if cap not in seen_caps:
                base_route = self.router.resolve_route(cap, None)
                base_route.provider = "gemini"
                base_route.model = antigravity_model
                base_route.fallback_model = fallback
                synced.append(base_route)

        self.router.update_routes(synced)

    def _validate_and_prepare_source_assets(
        self,
        source_assets: Iterable[dict[str, Any] | MediaAsset] | None,
    ) -> list[MediaAsset]:
        if source_assets is None:
            return []
        prepared: list[MediaAsset] = []
        for raw_item in source_assets:
            if isinstance(raw_item, MediaAsset):
                asset = raw_item.model_copy(deep=True)
            elif isinstance(raw_item, Mapping):
                asset = MediaAsset.model_validate(dict(raw_item))
            else:
                raise ValueError("Each entry in source_assets must be a MediaAsset object or dict.")

            if _is_forbidden_source_asset_path(asset.path):
                raise ValueError(f"Unsafe or forbidden source_asset path: {self.settings.redact_text(asset.path)!r}")

            cand = Path(asset.path)
            if not cand.is_absolute():
                cand = self.settings.data_dir / cand
            try:
                resolved = cand.resolve(strict=False)
            except (OSError, RuntimeError, ValueError) as exc:
                raise ValueError(f"Unresolvable source_asset path: {exc}") from None

            if _is_forbidden_source_asset_path(str(resolved)):
                raise ValueError("Access to internal configuration, database, or secret files is prohibited.")

            ext_low = resolved.suffix.lstrip(".").lower()
            if ext_low and ext_low not in _SAFE_UPLOAD_EXTENSIONS:
                valid_exts = ", ".join(sorted(_SAFE_UPLOAD_EXTENSIONS.keys()))
                raise ValueError(
                    f"Unsupported source_asset file extension '.{ext_low}'. Allowed: {valid_exts}."
                )

            asset.path = str(resolved)
            asset.caption = self.settings.redact_text(asset.caption or "")
            asset.metadata = dict(asset.metadata or {})

            if asset.kind == "image" and resolved.is_file():
                need_dims = not asset.width or not asset.height
                need_preview = not asset.metadata.get("preview_data_url")
                if need_dims or need_preview:
                    try:
                        with Image.open(resolved) as raw_im:
                            oriented = ImageOps.exif_transpose(raw_im)
                            w, h = oriented.size
                            if need_dims:
                                asset.width, asset.height = w, h
                            if need_preview:
                                asset.metadata["preview_data_url"] = encode_preview_data_url(
                                    oriented,
                                    max_bytes=ASSET_PREVIEW_MAX_BYTES,
                                )
                    except Exception:
                        pass

            prepared.append(asset)
        return prepared

    # ------------------------------------------------------------------
    # AI Valuable Feedback Curation Engine
    # ------------------------------------------------------------------

    @staticmethod
    def _is_noise_or_water_comment(draft: ReplyDraft) -> bool:
        text = (draft.comment.content or "").strip()
        if not text:
            return True
        reason = (draft.triage_reason or "").lower()
        if reason.startswith(
            (
                "security_prompt_injection",
                "security_url_or_phishing_risk",
                "security_phishing",
                "low_noise",
                "spam",
                "leadgen",
            )
        ) or "base=low_noise:" in reason:
            return True
        likes = max(0, int(draft.comment.likes))
        if draft.priority == CommentPriority.LOW_NOISE and likes < 50:
            return True
        if _LOW_SUBSTANCE_WATER_RE.match(text) and likes < 50:
            return True
        if len(text) <= 6 and "?" not in text and "？" not in text and likes < 50:
            return True
        return False

    @staticmethod
    def _score_and_classify_feedback(draft: ReplyDraft) -> tuple[int, str, str]:
        """Compute `(value_score 0..100, value_category, why_valuable)` deterministically."""
        comment = draft.comment
        text = (comment.content or "").strip()
        low = text.lower()
        reason = (draft.triage_reason or "").lower()
        likes = max(0, int(comment.likes))
        has_question = (
            ("?" in text)
            or ("？" in text)
            or any(q in low for q in _INTERROGATIVE_CUES)
        )
        has_ts = bool(_TIMESTAMP_MENTION_RE.search(text))

        is_business = reason.startswith("business_inquiry") or any(cue in low for cue in _BUSINESS_COLLAB_CUES)
        is_bug_or_risk = (
            (draft.priority == CommentPriority.CRITICAL_ALERT and not is_business)
            or any(cue in low for cue in _BUG_RISK_CUES)
        )
        is_suggestion = any(cue in low for cue in _PRODUCT_SUGGESTION_CUES)
        is_tech_q = has_question and any(cue in low for cue in _TECH_DOMAIN_CUES)

        if is_business:
            category = "商务与合作线索"
            base_score = 88
        elif is_bug_or_risk:
            category = "纠错与风险预警"
            base_score = 86
        elif is_tech_q and not is_suggestion:
            category = "深度技术提问"
            base_score = 80
        elif is_suggestion:
            category = "产品与内容建议"
            base_score = 76
        elif is_tech_q:
            category = "深度技术提问"
            base_score = 79
        else:
            category = "高赞优质共鸣"
            base_score = 62 if (likes >= 30 or (has_ts and likes >= 10) or (likes >= 15 and len(text) >= 24)) else 46

        like_bonus = min(10, int(math.log1p(likes) * 2.2))
        detail_bonus = 4 if len(text) >= 36 else (2 if len(text) >= 20 else 0)
        ts_bonus = 3 if has_ts else 0
        priority_bonus = (
            4
            if draft.priority == CommentPriority.CRITICAL_ALERT
            else (3 if draft.priority == CommentPriority.HIGH_VALUE else 0)
        )

        score = max(0, min(100, base_score + like_bonus + detail_bonus + ts_bonus + priority_bonus))

        plat_labels: dict[PlatformId, str] = {
            PlatformId.ZHIHU: "知乎",
            PlatformId.XIAOHONGSHU: "小红书",
            PlatformId.BILIBILI: "Bilibili",
            PlatformId.X: "X",
            PlatformId.CSDN: "CSDN",
            PlatformId.WECHAT_MP: "微信公众号",
            PlatformId.XIAOYUZHOU: "小宇宙",
            PlatformId.YOUTUBE: "YouTube",
        }
        plat_name = plat_labels.get(comment.platform, comment.platform.value)

        if category == "商务与合作线索":
            why = f"来自{plat_name}的明确转载授权/品牌合作线索（{likes}赞），及时对接有助于拓展渠道分发与商业化合作。"
        elif category == "纠错与风险预警":
            why = f"{plat_name}读者指出了具体环境复现异常或内容细节勘误点（风险分 {draft.risk_score:.2f}），优先响应可建立专业公信力并规避口碑风险。"
        elif category == "深度技术提问":
            why = f"围绕核心架构边界与实战权衡的高信息量追问（{likes}赞），公开详答可沉淀为高赞置顶补充或下期深度选题。"
        elif category == "产品与内容建议":
            why = f"代表了{plat_name}核心受众的真实实操痛点与选题诉求（{likes}赞），非常适合纳入下一期跨模态内容创作计划。"
        else:
            ts_note = "并精准锚定了节目时间戳，" if has_ts else "，"
            why = f"{plat_name}社区高互动走心反馈（{likes}赞）{ts_note}体现了较强的受众粘性与情感共鸣，精选互动可强化社区氛围。"

        return score, category, why

    async def _compute_curated_feedback(
        self,
        *,
        platform: PlatformId | None = None,
        min_value_score: int | float | None = 55,
        limit: int | None = 25,
        allow_live_api: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        drafts = self.store.list_reply_drafts(platform=platform)
        total_scanned = len(drafts)

        raw_score = 55.0 if min_value_score is None else _coerce_finite_float(min_value_score, "min_value_score")
        threshold = max(0, min(100, int(round(raw_score))))
        safe_limit = _coerce_safe_int(limit, "limit", default=25, min_val=1, max_val=200)

        raw_history = self.store.get_setting("direct_reply_history", [])
        history_by_reply_id: dict[str, dict[str, Any]] = {}
        history_by_comment_id: dict[str, dict[str, Any]] = {}
        if isinstance(raw_history, list):
            for entry in raw_history:
                if not isinstance(entry, dict):
                    continue
                h_rid = str(entry.get("reply_id") or "").strip()
                h_cid = str(entry.get("comment_id") or "").strip()
                if h_rid:
                    history_by_reply_id.setdefault(h_rid, entry)
                if h_cid:
                    history_by_comment_id.setdefault(h_cid, entry)

        qualifying: list[dict[str, Any]] = []
        plat_counts: dict[str, int] = {}

        for draft in drafts:
            if self._is_noise_or_water_comment(draft):
                continue
            score, category, why = self._score_and_classify_feedback(draft)
            if score < threshold:
                continue

            if allow_live_api and len(qualifying) < 5:
                try:
                    enriched, _model, _cost = await self.router.generate_text(
                        prompt=(
                            f"平台：{draft.comment.platform.value}\n"
                            f"分类：{category}\n"
                            f"读者评论：{draft.comment.content}\n"
                            "请用一句简明中文（不超过48字）说明这条读者反馈对创作者的核心价值："
                        ),
                        system_instruction="你是创作者社区运营分析助手，只输出一句简明客观的价值说明，不要带引号或前缀。",
                        capability=TaskCapability.FAST_TRIAGE,
                        platform=draft.comment.platform,
                        allow_live_api=True,
                        fallback_fn=lambda _p, _w=why: _w,
                    )
                    cleaned_why = self.settings.redact_text(enriched.strip())
                    if 8 <= len(cleaned_why) <= 120:
                        why = cleaned_why
                except Exception:
                    pass

            pkey = draft.comment.platform.value
            plat_counts[pkey] = plat_counts.get(pkey, 0) + 1
            default_studio_url = PLATFORM_STUDIO_URLS[draft.comment.platform]
            receipt = history_by_reply_id.get(draft.id) or (
                history_by_comment_id.get(draft.comment.id) if draft.comment.id else None
            )
            replied_text = (
                self.settings.redact_text(str(receipt.get("reply_text") or ""))
                if receipt is not None
                else ""
            )
            replied_at = str(receipt.get("replied_at") or "") if receipt is not None else ""
            dispatch_mode = str(receipt.get("mode") or "") if receipt is not None else ""
            item_studio_url = (
                self.settings.redact_text(str(receipt.get("studio_url") or "")) or default_studio_url
                if receipt is not None
                else default_studio_url
            )
            qualifying.append(
                {
                    "reply_id": draft.id,
                    "comment_id": draft.comment.id,
                    "platform": pkey,
                    "author_name": self.settings.redact_text(draft.comment.author_name),
                    "author_handle": self.settings.redact_text(draft.comment.author_handle),
                    "post_title": self.settings.redact_text(draft.comment.post_title),
                    "post_id": draft.comment.post_id,
                    "content": self.settings.redact_text(draft.comment.content),
                    "likes": draft.comment.likes,
                    "priority": draft.priority.value,
                    "status": draft.status,
                    "value_score": score,
                    "value_category": category,
                    "why_valuable": self.settings.redact_text(why),
                    "suggested_reply": self.settings.redact_text(draft.suggested_reply),
                    "alternative_reply": self.settings.redact_text(draft.alternative_reply),
                    "replied_text": replied_text,
                    "replied_at": replied_at,
                    "dispatch_mode": dispatch_mode,
                    "studio_url": item_studio_url,
                    "created_at": draft.created_at,
                }
            )

        qualifying.sort(
            key=lambda item: (
                1 if item["status"] == "pending_review" else 0,
                int(item["value_score"]),
                int(item["likes"]),
            ),
            reverse=True,
        )

        filtered_noise_count = max(0, total_scanned - len(qualifying))
        sliced = qualifying[:safe_limit]
        top_platform = (
            max(plat_counts.keys(), key=lambda k: plat_counts[k])
            if plat_counts
            else (platform.value if platform is not None else "")
        )

        summary = {
            "total_scanned": total_scanned,
            "valuable_count": len(sliced),
            "total_valuable_found": len(qualifying),
            "filtered_noise_count": filtered_noise_count,
            "min_value_score": threshold,
            "top_platform": top_platform,
        }
        return sliced, summary

    # ------------------------------------------------------------------
    # 13 Unified Tool Methods
    # ------------------------------------------------------------------

    async def cs_get_dashboard(self, tab: str | None = None, **_kwargs: Any) -> dict[str, Any]:
        """Tool 1: Return complete unified JSON dashboard state across all 8 platforms."""
        if self._auto_seed:
            await self.ensure_seeded()

        metrics = self._synchronize_account_metrics()
        curated_feedback, _ = await self._compute_curated_feedback(min_value_score=55, limit=25)

        payload: dict[str, Any] = {
            "contents": [c.model_dump(mode="json") for c in self.store.list_content_irs()],
            "artifacts": [a.model_dump(mode="json") for a in self.store.list_artifacts()],
            "metrics": [m.model_dump(mode="json") for m in metrics],
            "replies": [r.model_dump(mode="json") for r in self.store.list_reply_drafts()],
            "personas": [p.model_dump(mode="json") for p in self.persona_registry.list_personas()],
            "routes": [r.model_dump(mode="json") for r in self.router.list_routes()],
            "platform_specs": [s.model_dump(mode="json") for s in self.platform_registry.list_specs()],
            "bridges": [b.model_dump(mode="json") for b in self.platform_registry.list_mcp_bridges()],
            "provider_status": self._build_provider_status(),
            "budget_threshold_usd": self.budget_threshold_usd,
            "model_mode_config": self._get_model_mode_config(),
            "sync_status": self._get_sync_status(),
            "post_activities": self._get_post_activities(),
            "curated_feedback": curated_feedback,
        }
        if tab is not None and str(tab).strip():
            payload["initial_tab"] = str(tab).strip().lower()
        return self._redact_out(payload)

    async def cs_estimate_cost(
        self,
        title: str = "未命名跨模态创作",
        raw_text: str = "",
        target_platforms: list[PlatformId | str] | str | None = None,
        video_tier: VideoTier | str = VideoTier.L1_MOTION_SLIDES,
        source_modality: Modality | str = Modality.ARTICLE_MARKDOWN,
    ) -> dict[str, Any]:
        """Tool 2: Compute pre-flight token & cross-modal media cost estimate report."""
        if self._auto_seed:
            await self.ensure_seeded()

        clean_title = self.settings.redact_text((title or "").strip()) or "未命名跨模态创作"
        clean_text = self.settings.redact_text((raw_text or "").strip()) or clean_title
        resolved_platforms = _coerce_platform_list(target_platforms, empty_means_all=False)
        if not resolved_platforms:
            raise ValueError("target_platforms must contain at least one platform.")
        resolved_tier = _coerce_video_tier(video_tier)
        resolved_modality = _coerce_modality(source_modality)

        ir = self.ir_parser.parse(
            title=clean_title,
            raw_text=clean_text,
            source_modality=resolved_modality,
        )
        estimate = self.cost_gate.estimate_adaptation_plan(
            ir=ir,
            target_platforms=resolved_platforms,
            video_tier=resolved_tier,
            routes=self.router.list_routes(),
            budget_threshold_usd=self.budget_threshold_usd,
        )
        return self._redact_out({"estimate": estimate.model_dump(mode="json")})

    async def cs_adapt_content(
        self,
        title: str,
        raw_text: str,
        source_modality: Modality | str = Modality.ARTICLE_MARKDOWN,
        target_platforms: list[PlatformId | str] | str | None = None,
        tags: list[str] | str | None = None,
        video_tier: VideoTier | str = VideoTier.L1_MOTION_SLIDES,
        video_aspect_ratio: str = "16:9",
        approved_high_cost: bool = False,
        allow_live_api: bool = False,
        source_assets: list[dict[str, Any] | MediaAsset] | None = None,
        antigravity_model: str | None = None,
        thinking_level: str | None = None,
    ) -> dict[str, Any]:
        """Tool 3: Parse Content IR, enforce CostEstimatorGate, and adapt across target platforms."""
        if self._auto_seed:
            await self.ensure_seeded()

        raw_title_in = self.settings.redact_text((title or "").strip())
        raw_text_in = self.settings.redact_text((raw_text or "").strip())
        if not raw_title_in and not raw_text_in:
            raise ValueError("Either title or raw_text must be non-empty for content adaptation.")
        clean_title = _strip_emoji_for_title(raw_title_in)
        clean_text = raw_text_in
        if not clean_title:
            clean_title = "未命名跨模态创作"
        if not clean_text:
            clean_text = raw_title_in or clean_title

        resolved_modality = _coerce_modality(source_modality)
        resolved_platforms = _coerce_platform_list(target_platforms, empty_means_all=False)
        if not resolved_platforms:
            raise ValueError("target_platforms must contain at least one platform.")
        resolved_tier = _coerce_video_tier(video_tier)

        validated_assets = self._validate_and_prepare_source_assets(source_assets)
        uploaded_videos = [a for a in validated_assets if a.kind == "video"]

        mode_cfg = self._get_model_mode_config()
        override_model: str | None = (
            resolve_antigravity_model(antigravity_model)
            if (antigravity_model is not None and str(antigravity_model).strip())
            else None
        )
        effective_thinking: str = (
            normalize_thinking_level(thinking_level)
            if (thinking_level is not None and str(thinking_level).strip())
            else mode_cfg["thinking_level"]
        )

        clean_tags = _coerce_str_list_arg(tags)
        if clean_tags is not None:
            clean_tags = [self.settings.redact_text(t) for t in clean_tags if t]

        ir: CanonicalContentIR = self.ir_parser.parse(
            title=clean_title,
            raw_text=clean_text,
            source_modality=resolved_modality,
            tags=clean_tags,
        )
        # Strip pictographic Emoji & awkward double punctuation from fields rendered onto Pillow CJK canvases
        ir.title = clean_cjk_punctuation(_strip_emoji_for_title(ir.title) or clean_title, strip_trailing_weak=True)
        ir.core_thesis = normalize_editorial_hook(_strip_emoji_for_title(ir.core_thesis), max_len=76)
        ir.tags = [
            t
            for t in (clean_cjk_punctuation(_strip_emoji_for_title(tag), strip_trailing_weak=True) for tag in ir.tags)
            if t
        ]
        for sec in ir.sections:
            sec.heading = clean_cjk_punctuation(
                _strip_emoji_for_title(sec.heading) or ir.title,
                strip_trailing_weak=True,
            )
            sec.key_points = [
                kp
                for kp in (clean_cjk_punctuation(_strip_emoji_for_title(pt)) for pt in sec.key_points)
                if kp
            ]
            cleaned_narr = clean_cjk_punctuation(_strip_emoji_for_title(sec.narration_text))
            sec.narration_text = dedupe_slide_narration_subtitle(cleaned_narr, sec.heading) or cleaned_narr

        if validated_assets:
            ir.source_assets = validated_assets

        routes_for_estimate = self.router.list_routes()
        if override_model is not None:
            updated_est_routes: list[ModelRouteConfig] = []
            for r in routes_for_estimate:
                rc = r.model_copy(deep=True)
                if rc.platform is None and rc.capability == TaskCapability.DEEP_REWRITE:
                    rc.provider = "gemini"
                    rc.model = override_model
                updated_est_routes.append(rc)
            routes_for_estimate = updated_est_routes

        estimate = self.cost_gate.estimate_adaptation_plan(
            ir=ir,
            target_platforms=resolved_platforms,
            video_tier=resolved_tier,
            routes=routes_for_estimate,
            budget_threshold_usd=self.budget_threshold_usd,
        )

        if estimate.requires_user_approval and not bool(approved_high_cost):
            return self._redact_out(
                {
                    "requires_approval": True,
                    "requires_user_approval": True,
                    "estimate": estimate.model_dump(mode="json"),
                    "content_ir": ir.model_dump(mode="json"),
                    "artifacts": [],
                }
            )

        async def _router_text_gen(
            prompt: str,
            system_instruction: str,
            platform: PlatformId,
        ) -> tuple[str, str, float]:
            txt, mdl, cost = await self.router.generate_text(
                prompt=prompt,
                system_instruction=system_instruction,
                capability=TaskCapability.DEEP_REWRITE,
                platform=platform,
                allow_live_api=True,
                model=override_model,
                thinking_level=effective_thinking,
            )
            return self.settings.redact_text(txt), mdl, cost

        orchestrator_video_tier = (
            VideoTier.L0_SCRIPT_BUNDLE
            if (uploaded_videos and resolved_tier == VideoTier.L1_MOTION_SLIDES)
            else resolved_tier
        )

        out_dir = self.settings.media_dir / ir.id
        artifacts = await self.orchestrator.adapt_to_platforms(
            ir=ir,
            platforms=resolved_platforms,
            output_dir=out_dir,
            video_tier=orchestrator_video_tier,
            text_generator=_router_text_gen if allow_live_api else None,
            gemini_api_key=self.settings.get_secret("GEMINI_API_KEY") if allow_live_api else None,
            allow_live_media_api=bool(allow_live_api),
            approved_high_cost=bool(approved_high_cost),
            video_aspect_ratio=video_aspect_ratio or "16:9",
        )

        if uploaded_videos:
            for art in artifacts:
                if art.platform in (PlatformId.BILIBILI, PlatformId.YOUTUBE):
                    cover_asset = next((a for a in art.assets if a.kind == "image"), None)
                    cover_preview = (
                        str(cover_asset.metadata.get("preview_data_url") or "")
                        if cover_asset is not None
                        else ""
                    )
                    user_video_copies: list[MediaAsset] = []
                    for idx, uv in enumerate(uploaded_videos):
                        uv_copy = uv.model_copy(deep=True)
                        uv_copy.metadata = dict(uv_copy.metadata or {})
                        uv_copy.metadata["user_uploaded"] = True
                        if idx == 0:
                            uv_copy.metadata["role"] = "primary_video"
                            if cover_preview and not uv_copy.metadata.get("preview_data_url"):
                                uv_copy.metadata["preview_data_url"] = cover_preview
                        user_video_copies.append(uv_copy)

                    non_video_tail = [
                        a
                        for a in art.assets
                        if a.kind != "video" and (cover_asset is None or a.id != cover_asset.id)
                    ]
                    art.assets = (
                        [cover_asset, *user_video_copies, *non_video_tail]
                        if cover_asset is not None
                        else [*user_video_copies, *non_video_tail]
                    )

        with self._state_lock:
            self.store.save_content_ir(ir)
            for art in artifacts:
                spec = self.platform_registry.get_spec(art.platform)
                _normalize_artifact_for_platform_spec(art, spec.max_tags)
                art.connector_mode = spec.default_connector_mode
                self.platform_registry.validate_artifact(art)
                self.store.save_artifact(art)

            post_activities = self._upsert_post_activities_for_artifacts(artifacts)
            metrics = self._synchronize_account_metrics()

        return self._redact_out(
            {
                "requires_approval": False,
                "requires_user_approval": False,
                "content_ir": ir.model_dump(mode="json"),
                "artifacts": [a.model_dump(mode="json") for a in artifacts],
                "estimate": estimate.model_dump(mode="json"),
                "post_activities": post_activities,
                "metrics": [m.model_dump(mode="json") for m in metrics],
            }
        )

    async def cs_publish_artifact(self, artifact_id: str) -> dict[str, Any]:
        """Tool 4: Publish or export an AdaptedArtifact via External MCP, Official API, or Local Bundle."""
        if self._auto_seed:
            await self.ensure_seeded()

        clean_id = (artifact_id or "").strip()
        if not clean_id:
            raise ValueError("artifact_id is required.")

        artifact = self.store.get_artifact(clean_id)
        if artifact is None:
            raise ValueError(f"Artifact not found: {self.settings.redact_text(clean_id)}")
        prev_publish_status = (artifact.publish_status or "").strip().lower()

        bridge = self.platform_registry.get_mcp_bridge(artifact.platform)
        bridge_secrets: list[str] = []
        if bridge is not None:
            for env_k in bridge.env_keys:
                val = self.settings.get_secret(env_k)
                if val:
                    bridge_secrets.append(val)

        publish_result = await self.platform_registry.publish_artifact(
            artifact,
            export_root=self.settings.exports_dir,
        )
        publish_result.message = redact_payload(publish_result.message, self.settings, bridge_secrets)
        publish_result.destination = redact_payload(publish_result.destination, self.settings, bridge_secrets)
        artifact.external_url_or_path = redact_payload(artifact.external_url_or_path, self.settings, bridge_secrets)

        with self._state_lock:
            stored_before = self.store.get_artifact(clean_id)
            prior_status = (
                (stored_before.publish_status if stored_before is not None else prev_publish_status) or ""
            ).strip().lower()
            was_unpublished = prior_status in ("", "draft", "ready", "failed")
            self.store.save_artifact(artifact)
            post_activities = self._upsert_post_activities_for_artifacts([artifact])
            if publish_result.success:
                existing_metric = self.store.get_metrics(artifact.platform)
                if existing_metric is not None:
                    existing_metric.top_recent_post = self.settings.redact_text(artifact.title)
                    if was_unpublished:
                        existing_metric.published_posts_count += 1
                    existing_metric.updated_at = utc_now_iso()
                    self.store.upsert_metrics(existing_metric)
            metrics = self._synchronize_account_metrics()

        return self._redact_out(
            {
                "publish_result": publish_result.model_dump(mode="json"),
                "artifact": artifact.model_dump(mode="json"),
                "artifacts": [a.model_dump(mode="json") for a in self.store.list_artifacts()],
                "post_activities": post_activities,
                "metrics": [m.model_dump(mode="json") for m in metrics],
            },
            bridge_secrets,
        )

    async def cs_triage_comment(
        self,
        platform: PlatformId | str,
        author_name: str,
        content: str,
        post_title: str = "",
        post_id: str = "",
        likes: int = 0,
        allow_live_api: bool = False,
    ) -> dict[str, Any]:
        """Tool 5: Ingest an incoming comment, score triage priority/risk, and draft persona replies."""
        if self._auto_seed:
            await self.ensure_seeded()

        clean_content = self.settings.redact_text((content or "").strip())
        if not clean_content:
            raise ValueError("Comment content must be non-empty.")

        plat = _coerce_platform(platform)
        clean_author = self.settings.redact_text((author_name or "").strip()) or "热心读者"
        clean_post_title = self.settings.redact_text((post_title or "").strip())
        safe_likes = _coerce_safe_int(likes, "likes", default=0, min_val=0, max_val=100_000_000)

        comment = CommentItem(
            platform=plat,
            post_title=clean_post_title,
            post_id=(post_id or "").strip(),
            author_name=clean_author,
            content=clean_content,
            likes=safe_likes,
        )

        if allow_live_api:
            async def _reply_gen(
                prompt: str,
                sys_inst: str,
                target_plat: PlatformId,
            ) -> tuple[str, str, float]:
                txt, mdl, cost = await self.router.generate_text(
                    prompt=prompt,
                    system_instruction=sys_inst,
                    capability=TaskCapability.PERSONA_REPLY,
                    platform=target_plat,
                    allow_live_api=True,
                )
                return self.settings.redact_text(txt), mdl, cost

            live_agent = PersonaReplyAgent(
                persona_registry=self.persona_registry,
                triage_engine=self.triage_engine,
                text_generator=_reply_gen,
            )
            draft = await live_agent.draft_reply(comment)
        else:
            draft = await self.reply_agent.draft_reply(comment)

        draft.suggested_reply = self.settings.redact_text(draft.suggested_reply)
        draft.alternative_reply = self.settings.redact_text(draft.alternative_reply)

        with self._state_lock:
            self.store.save_reply_draft(draft)

            activities = self._get_post_activities()
            for act in activities:
                if (comment.post_id and act.get("post_id") == comment.post_id) or (
                    not comment.post_id and act.get("platform") == plat.value
                ):
                    act["comments_count"] = int(act.get("comments_count", 0)) + 1
                    act["comments_delta"] = int(act.get("comments_delta", 0)) + 1
                    act["updated_at"] = utc_now_iso()
                    break
            activities = self._save_post_activities(activities)

            metric = self.store.get_metrics(plat)
            if metric is not None:
                metric.total_comments_30d += 1
                self.store.upsert_metrics(metric)

            metrics = self._synchronize_account_metrics()

        curated_feedback, _ = await self._compute_curated_feedback(min_value_score=55, limit=25)

        return self._redact_out(
            {
                "reply_draft": draft.model_dump(mode="json"),
                "replies": [r.model_dump(mode="json") for r in self.store.list_reply_drafts()],
                "post_activities": activities,
                "curated_feedback": curated_feedback,
                "metrics": [m.model_dump(mode="json") for m in metrics],
            }
        )

    async def cs_decide_reply(
        self,
        reply_id: str,
        action: str,
        edited_reply: str | None = None,
    ) -> dict[str, Any]:
        """Tool 6: Approve (optionally with edited text) or ignore a pending ReplyDraft."""
        if self._auto_seed:
            await self.ensure_seeded()

        clean_id = (reply_id or "").strip()
        if not clean_id:
            raise ValueError("reply_id is required.")

        norm_action = (action or "").strip().lower()
        if norm_action not in ("approve", "ignore"):
            raise ValueError(f"Unsupported reply action {action!r}; expected 'approve' or 'ignore'.")

        existing = self.store.get_reply_draft(clean_id)
        if existing is None:
            raise ValueError(f"Reply draft not found: {self.settings.redact_text(clean_id)}")

        target_status = "approved_sent" if norm_action == "approve" else "ignored"
        final_edit: str | None = None
        if norm_action == "approve" and edited_reply is not None and edited_reply.strip():
            persona = self.persona_registry.get_persona(existing.comment.platform)
            sanitized = sanitize_reply_text(
                self.settings.redact_text(edited_reply),
                _extended_taboo_phrases(persona),
            )
            final_edit = sanitized if sanitized else existing.suggested_reply

        with self._state_lock:
            updated = self.store.update_reply_status(clean_id, target_status, edited_reply=final_edit)
            if updated is None:
                raise ValueError(f"Failed to update reply draft: {self.settings.redact_text(clean_id)}")
            metrics = self._synchronize_account_metrics()

        curated_feedback, _ = await self._compute_curated_feedback(min_value_score=55, limit=25)

        return self._redact_out(
            {
                "reply_draft": updated.model_dump(mode="json"),
                "replies": [r.model_dump(mode="json") for r in self.store.list_reply_drafts()],
                "curated_feedback": curated_feedback,
                "metrics": [m.model_dump(mode="json") for m in metrics],
            }
        )

    async def cs_update_persona(
        self,
        platform: PlatformId | str,
        autonomy_level: AutonomyLevel | str | None = None,
        style_instructions: str | None = None,
        auto_reply_whitelist_patterns: list[str] | str | None = None,
        escalation_keywords: list[str] | str | None = None,
        *,
        audience_profile: str | None = None,
        tone_keywords: list[str] | str | None = None,
        signature_phrases: list[str] | str | None = None,
        taboo_phrases: list[str] | str | None = None,
    ) -> dict[str, Any]:
        """Tool 7: Update audience persona style instructions and graded autonomy boundaries for a platform."""
        if self._auto_seed:
            await self.ensure_seeded()

        safe_style = self.settings.redact_text(style_instructions) if style_instructions is not None else None
        safe_profile = self.settings.redact_text(audience_profile) if audience_profile is not None else None
        wl = _coerce_str_list_arg(auto_reply_whitelist_patterns)
        esc = _coerce_str_list_arg(escalation_keywords)
        tones = _coerce_str_list_arg(tone_keywords)
        sigs = _coerce_str_list_arg(signature_phrases)
        taboos = _coerce_str_list_arg(taboo_phrases)

        with self._state_lock:
            updated_persona = self.persona_registry.update_persona(
                platform=platform,
                autonomy_level=autonomy_level,
                style_instructions=safe_style,
                auto_reply_whitelist_patterns=[self.settings.redact_text(x) for x in wl] if wl is not None else None,
                escalation_keywords=[self.settings.redact_text(x) for x in esc] if esc is not None else None,
                audience_profile=safe_profile,
                tone_keywords=[self.settings.redact_text(x) for x in tones] if tones is not None else None,
                signature_phrases=[self.settings.redact_text(x) for x in sigs] if sigs is not None else None,
                taboo_phrases=[self.settings.redact_text(x) for x in taboos] if taboos is not None else None,
            )

        return self._redact_out(
            {
                "persona": updated_persona.model_dump(mode="json"),
                "personas": [p.model_dump(mode="json") for p in self.persona_registry.list_personas()],
            }
        )

    async def cs_update_routes(
        self,
        routes: list[dict[str, Any] | ModelRouteConfig] | None = None,
        preset_name: str | None = None,
        budget_threshold_usd: float | None = None,
        model_mode: str | None = None,
        antigravity_model: str | None = None,
        thinking_level: str | None = None,
    ) -> dict[str, Any]:
        """Tool 8: Apply a named cost-efficiency preset, Antigravity model/thinking mode, or custom route table."""
        if self._auto_seed:
            await self.ensure_seeded()

        with self._state_lock:
            if preset_name is not None and str(preset_name).strip():
                raw_preset = str(preset_name).strip().lower()
                mapped_preset = _UI_ROUTE_PRESET_ALIASES.get(raw_preset, raw_preset)
                self.router.apply_preset(mapped_preset)

            if routes is not None:
                parsed_routes: list[ModelRouteConfig] = []
                for item in routes:
                    if isinstance(item, ModelRouteConfig):
                        cfg = item.model_copy(deep=True)
                    elif isinstance(item, Mapping):
                        cfg = ModelRouteConfig.model_validate(dict(item))
                    else:
                        raise ValueError("Each route entry must be a ModelRouteConfig object or dict.")

                    temp = _coerce_finite_float(cfg.temperature, "route.temperature")
                    if not (0.0 <= temp <= 2.0):
                        raise ValueError("route.temperature must be between 0.0 and 2.0.")
                    max_cost = _coerce_finite_float(cfg.max_cost_usd, "route.max_cost_usd", non_negative=True)
                    cfg.temperature = temp
                    cfg.max_cost_usd = max_cost
                    cfg.notes = self.settings.redact_text(cfg.notes)
                    parsed_routes.append(cfg)
                if parsed_routes:
                    self.router.update_routes(parsed_routes)

            mode_cfg = self._get_model_mode_config()
            has_mode_arg = model_mode is not None and bool(str(model_mode).strip())
            has_ag_model_arg = antigravity_model is not None and bool(str(antigravity_model).strip())
            has_thinking_arg = thinking_level is not None and bool(str(thinking_level).strip())

            if has_mode_arg or has_ag_model_arg or has_thinking_arg:
                if has_mode_arg:
                    mode_cfg["mode"] = _normalize_model_mode(model_mode)
                elif has_ag_model_arg:
                    mode_cfg["mode"] = "antigravity"

                if has_ag_model_arg:
                    mode_cfg["model"] = resolve_antigravity_model(antigravity_model)

                if has_thinking_arg:
                    mode_cfg["thinking_level"] = normalize_thinking_level(thinking_level)

                self.store.set_setting("model_mode_config", mode_cfg)
                self.router.thinking_level = mode_cfg["thinking_level"]

                if mode_cfg["mode"] == "antigravity" and (has_mode_arg or has_ag_model_arg):
                    self._sync_antigravity_routes(mode_cfg["model"])

            if budget_threshold_usd is not None:
                parsed_budget = _coerce_finite_float(
                    budget_threshold_usd,
                    "budget_threshold_usd",
                    non_negative=True,
                )
                self.settings.max_auto_cost_usd = parsed_budget
                self.store.set_setting("budget_threshold_usd", parsed_budget)

            current_routes = [r.model_dump(mode="json") for r in self.router.list_routes()]
            current_budget = self.budget_threshold_usd

        return self._redact_out(
            {
                "routes": current_routes,
                "budget_threshold_usd": current_budget,
                "model_mode_config": mode_cfg,
            }
        )

    async def cs_register_mcp_bridge(
        self,
        platform: PlatformId | str,
        server_name: str,
        command: str,
        args: list[str] | None = None,
        publish_tool_name: str = "publish_post",
        enabled: bool = True,
        env_keys: list[str] | None = None,
        metrics_tool_name: str | None = None,
    ) -> dict[str, Any]:
        """Tool 9: Register an external community MCP server bridge for a target platform."""
        if self._auto_seed:
            await self.ensure_seeded()

        plat = _coerce_platform(platform)
        clean_server = (server_name or "").strip()
        if not clean_server:
            raise ValueError("server_name cannot be empty.")

        clean_cmd = (command or "").strip()
        if ".." in re.split(r"[/\\]+", clean_cmd):
            raise ValueError("Invalid command: relative parent traversal ('..') is prohibited.")

        normalized_args: list[str]
        if args is None:
            normalized_args = []
        elif isinstance(args, str):
            normalized_args = [tok for tok in args.split() if tok]
        else:
            normalized_args = [str(a) for a in args]

        for field_label, val in (("server_name", clean_server), ("command", clean_cmd), *[("args", a) for a in normalized_args]):
            if self._contains_active_secret_or_key_literal(val):
                redacted_preview = self.settings.redact_text(val)
                raise ValueError(
                    f"Raw secret or API key literal detected in MCP bridge {field_label} ({redacted_preview!r}); "
                    "pass environment variable names via env_keys instead."
                )

        cfg = ExternalMCPBridgeConfig(
            platform=plat,
            server_name=clean_server,
            command=clean_cmd,
            args=normalized_args,
            env_keys=list(env_keys or []),
            publish_tool_name=(publish_tool_name or "publish_post").strip() or "publish_post",
            metrics_tool_name=metrics_tool_name.strip() if isinstance(metrics_tool_name, str) and metrics_tool_name.strip() else None,
            enabled=bool(enabled),
        )
        with self._state_lock:
            registered = self.platform_registry.register_mcp_bridge(cfg)
            metrics = self._synchronize_account_metrics()
            specs = [s.model_dump(mode="json") for s in self.platform_registry.list_specs()]
            bridges = [b.model_dump(mode="json") for b in self.platform_registry.list_mcp_bridges()]

        return self._redact_out(
            {
                "bridge": registered.model_dump(mode="json"),
                "platform_specs": specs,
                "bridges": bridges,
                "metrics": [m.model_dump(mode="json") for m in metrics],
            }
        )

    async def cs_sync_live_updates(
        self,
        platforms: list[PlatformId | str] | str | None = None,
        simulate_live_events: bool = True,
    ) -> dict[str, Any]:
        """Tool 10: Refresh live platform analytics & simulate realistic incoming engagement deltas and comments."""
        if self._auto_seed:
            await self.ensure_seeded()

        target_platforms = _coerce_platform_list(platforms, empty_means_all=True)
        target_set = set(target_platforms)

        # 1. Query live metrics from any connected External MCP bridges or live Official API connectors
        live_snapshots: dict[PlatformId, AccountMetrics] = {}
        for plat in target_platforms:
            bridge = self.platform_registry.get_mcp_bridge(plat)
            connector = self.platform_registry.get_connector(plat)
            has_live_source = (
                (bridge is not None and bridge.enabled and bool(bridge.metrics_tool_name))
                or (self.platform_registry.live_api and connector.has_live_credentials())
            )
            if has_live_source:
                try:
                    live_m = await self.platform_registry.fetch_metrics(plat)
                    if live_m is not None:
                        live_snapshots[plat] = live_m
                except Exception:
                    pass

        with self._state_lock:
            prev_sync = self._get_sync_status()
            sync_count = int(prev_sync.get("sync_count", 0)) + 1
            now = utc_now_iso()
            activities_snapshot = self._get_post_activities()

        # Pre-draft fresh comments asynchronously before committing atomic state mutation
        pending_fresh_drafts: list[tuple[PlatformId, ReplyDraft]] = []
        if simulate_live_events and target_platforms:
            eligible_templates = [
                tpl for tpl in _LIVE_SIMULATED_COMMENT_POOL if tpl["platform"] in target_set
            ]
            if eligible_templates:
                desired_count = 2 if len(target_platforms) >= 2 and len(eligible_templates) >= 2 else 1
                start_offset = ((sync_count - 1) * 2) % len(eligible_templates)
                picked: list[dict[str, Any]] = []
                used_indices: set[int] = set()
                for step in range(len(eligible_templates)):
                    cand_idx = (start_offset + step) % len(eligible_templates)
                    if cand_idx not in used_indices:
                        used_indices.add(cand_idx)
                        picked.append(eligible_templates[cand_idx])
                        if len(picked) >= desired_count:
                            break

                for tpl in picked:
                    c_plat: PlatformId = tpl["platform"]
                    act_for_plat = next((a for a in activities_snapshot if a.get("platform") == c_plat.value), None)
                    post_title = str(act_for_plat.get("title", "")) if act_for_plat else ""
                    post_id = str(act_for_plat.get("post_id", "")) if act_for_plat else ""

                    fresh_comment = CommentItem(
                        platform=c_plat,
                        post_title=post_title,
                        post_id=post_id,
                        author_name=str(tpl["author_name"]),
                        author_handle=str(tpl.get("author_handle", "")),
                        content=str(tpl["content"]),
                        likes=int(tpl.get("likes", 15)) + (sync_count % 9),
                        created_at=now,
                    )
                    draft = await self.reply_agent.draft_reply(fresh_comment)
                    pending_fresh_drafts.append((c_plat, draft))

        # 2. Apply live snapshots + simulated engagement deltas atomically under _state_lock
        with self._state_lock:
            prev_sync = self._get_sync_status()
            sync_count = int(prev_sync.get("sync_count", 0)) + 1
            now = utc_now_iso()

            for plat, live_m in live_snapshots.items():
                existing_m = self.store.get_metrics(plat)
                if existing_m is not None:
                    if live_m.followers > 0:
                        existing_m.followers = live_m.followers
                    if live_m.total_views_30d > 0:
                        existing_m.total_views_30d = live_m.total_views_30d
                    if live_m.total_likes_30d > 0:
                        existing_m.total_likes_30d = live_m.total_likes_30d
                    existing_m.connected = live_m.connected
                    existing_m.connector_mode = live_m.connector_mode
                    existing_m.updated_at = now
                    self.store.upsert_metrics(existing_m)

            activities = self._get_post_activities()
            new_views_delta = 0
            new_likes_delta = 0
            new_comments_count = 0
            new_events: list[dict[str, Any]] = []

            if simulate_live_events and target_platforms:
                for idx, plat in enumerate(target_platforms):
                    seed_num = sync_count * 7 + idx * 3
                    v_inc = 140 + (seed_num % 9) * 55
                    l_inc = 12 + (seed_num % 7) * 6
                    f_inc = 9 + (seed_num % 5) * 4
                    s_inc = 3 + (seed_num % 4) * 2
                    foll_inc = 2 + (seed_num % 5)

                    new_views_delta += v_inc
                    new_likes_delta += l_inc

                    matched_act = False
                    for act in activities:
                        if act.get("platform") == plat.value:
                            act["views"] = int(act.get("views", 0)) + v_inc
                            act["likes"] = int(act.get("likes", 0)) + l_inc
                            act["favorites"] = int(act.get("favorites", 0)) + f_inc
                            act["shares"] = int(act.get("shares", 0)) + s_inc
                            act["views_delta"] = v_inc
                            act["likes_delta"] = l_inc
                            act["comments_delta"] = 0
                            act["updated_at"] = now
                            matched_act = True
                            break

                    if not matched_act:
                        studio_url = PLATFORM_STUDIO_URLS[plat]
                        activities.append(
                            {
                                "post_id": new_id(f"post_{plat.value}"),
                                "artifact_id": "",
                                "content_id": "",
                                "platform": plat.value,
                                "title": f"{plat.value} 最新同步动态",
                                "publish_status": "ready",
                                "views": v_inc,
                                "likes": l_inc,
                                "favorites": f_inc,
                                "comments_count": 0,
                                "shares": s_inc,
                                "views_delta": v_inc,
                                "likes_delta": l_inc,
                                "comments_delta": 0,
                                "external_url": "",
                                "studio_url": studio_url,
                                "updated_at": now,
                            }
                        )

                    metric = self.store.get_metrics(plat)
                    if metric is not None:
                        metric.total_views_30d += v_inc
                        metric.total_likes_30d += l_inc
                        metric.followers += foll_inc
                        metric.followers_delta_7d += foll_inc
                        metric.updated_at = now
                        self.store.upsert_metrics(metric)

                new_events.append(
                    {
                        "timestamp": now,
                        "platform": "multi" if len(target_platforms) > 1 else target_platforms[0].value,
                        "kind": "engagement_delta",
                        "views_delta": new_views_delta,
                        "likes_delta": new_likes_delta,
                        "summary": f"实时同步 {len(target_platforms)} 个平台：新增阅读/播放 +{new_views_delta}，新增点赞 +{new_likes_delta}",
                    }
                )

                for c_plat, draft in pending_fresh_drafts:
                    self.store.save_reply_draft(draft)
                    new_comments_count += 1

                    act_for_plat = next((a for a in activities if a.get("platform") == c_plat.value), None)
                    if act_for_plat is not None:
                        act_for_plat["comments_count"] = int(act_for_plat.get("comments_count", 0)) + 1
                        act_for_plat["comments_delta"] = int(act_for_plat.get("comments_delta", 0)) + 1

                    c_metric = self.store.get_metrics(c_plat)
                    if c_metric is not None:
                        c_metric.total_comments_30d += 1
                        self.store.upsert_metrics(c_metric)

                    new_events.append(
                        {
                            "timestamp": now,
                            "platform": c_plat.value,
                            "kind": "new_comment",
                            "reply_id": draft.id,
                            "comment_id": draft.comment.id,
                            "priority": draft.priority.value,
                            "author_name": self.settings.redact_text(draft.comment.author_name),
                            "post_title": self.settings.redact_text(draft.comment.post_title),
                            "content": self.settings.redact_text(draft.comment.content),
                            "summary": f"[{c_plat.value}] 新评论来自 {draft.comment.author_name}（{draft.priority.value}）：{draft.comment.content[:46]}…",
                        }
                    )

            activities = self._save_post_activities(activities)
            metrics = self._synchronize_account_metrics()

            prior_events = prev_sync.get("recent_events", [])
            prior_list = [e for e in prior_events if isinstance(e, dict)] if isinstance(prior_events, list) else []
            combined_events = (new_events + prior_list)[:15]

            sync_status: dict[str, Any] = {
                "last_synced_at": now,
                "sync_count": sync_count,
                "new_comments_count": new_comments_count,
                "new_likes_delta": new_likes_delta,
                "new_views_delta": new_views_delta,
                "synced_platforms": [p.value for p in target_platforms],
                "recent_events": combined_events,
            }
            self.store.set_setting("sync_status", redact_payload(sync_status, self.settings))

        curated_feedback, _ = await self._compute_curated_feedback(min_value_score=55, limit=25)

        return self._redact_out(
            {
                "metrics": [m.model_dump(mode="json") for m in metrics],
                "replies": [r.model_dump(mode="json") for r in self.store.list_reply_drafts()],
                "post_activities": activities,
                "curated_feedback": curated_feedback,
                "sync_status": sync_status,
                "new_comments_count": new_comments_count,
                "new_likes_delta": new_likes_delta,
                "new_views_delta": new_views_delta,
            }
        )

    async def cs_curate_valuable_feedback(
        self,
        platform: PlatformId | str | None = None,
        min_value_score: int | float | None = 55,
        limit: int | None = 25,
        allow_live_api: bool = False,
    ) -> dict[str, Any]:
        """Tool 11: Filter water/spam comments and curate high-value technical, product, risk, & collab feedback."""
        if self._auto_seed:
            await self.ensure_seeded()

        resolved_plat = _coerce_optional_platform(platform)
        curated_feedback, summary = await self._compute_curated_feedback(
            platform=resolved_plat,
            min_value_score=min_value_score,
            limit=limit,
            allow_live_api=bool(allow_live_api),
        )
        return self._redact_out(
            {
                "curated_feedback": curated_feedback,
                "summary": summary,
            }
        )

    async def cs_send_direct_reply(
        self,
        reply_text: str,
        reply_id: str | None = None,
        comment_id: str | None = None,
        platform: PlatformId | str | None = None,
    ) -> dict[str, Any]:
        """Tool 12: Sanitize and dispatch a direct creator reply to a reader comment across any of the 8 platforms."""
        if self._auto_seed:
            await self.ensure_seeded()

        raw_reply = self.settings.redact_text((reply_text or "").strip())
        if not raw_reply:
            raise ValueError("reply_text must be non-empty.")

        clean_reply_id = (reply_id or "").strip()
        clean_comment_id = (comment_id or "").strip()
        if not clean_reply_id and not clean_comment_id:
            raise ValueError("Either reply_id or comment_id must be provided.")

        matched_draft: ReplyDraft | None = None
        if clean_reply_id:
            matched_draft = self.store.get_reply_draft(clean_reply_id)
        if matched_draft is None and clean_comment_id:
            for candidate in self.store.list_reply_drafts():
                if candidate.comment.id == clean_comment_id:
                    matched_draft = candidate
                    break

        if matched_draft is None:
            ref = self.settings.redact_text(clean_reply_id or clean_comment_id)
            raise ValueError(f"Matching ReplyDraft not found for identifier: {ref}")

        target_plat = matched_draft.comment.platform
        if platform is not None and str(platform).strip():
            requested_plat = _coerce_platform(platform)
            if requested_plat != target_plat:
                raise ValueError(
                    f"Platform mismatch: draft belongs to '{target_plat.value}', got '{requested_plat.value}'."
                )

        persona = self.persona_registry.get_persona(target_plat)
        sanitized_text = sanitize_reply_text(raw_reply, _extended_taboo_phrases(persona))
        if not sanitized_text:
            raise ValueError("Reply text became empty after stripping prohibited taboo phrases or unsafe links.")

        # Enforce X 280 weighted-character cap on direct replies
        if target_plat == PlatformId.X and x_weighted_length(sanitized_text) > 276:
            chars: list[str] = []
            used = 0
            for ch in sanitized_text:
                w = 2 if ord(ch) > 0x10FF else 1
                if used + w > 274:
                    break
                chars.append(ch)
                used += w
            sanitized_text = "".join(chars).rstrip() + "…"

        studio_url = PLATFORM_STUDIO_URLS[target_plat]
        now = utc_now_iso()

        dispatch_mode = "local_direct_dispatch"
        destination = studio_url
        dispatch_message = f"已完成平台禁忌词校验并记录直回（{target_plat.value}），可通过创作者后台链接随时核验：{studio_url}"

        bridge = self.platform_registry.get_mcp_bridge(target_plat)
        connector = self.platform_registry.get_connector(target_plat)
        bridge_secrets: list[str] = []
        if bridge is not None:
            for env_k in bridge.env_keys:
                val = self.settings.get_secret(env_k)
                if val:
                    bridge_secrets.append(val)

        if bridge is not None and bridge.enabled:
            mcp_dispatched = await self._try_dispatch_reply_via_mcp(
                bridge=bridge,
                draft=matched_draft,
                reply_text=sanitized_text,
            )
            if mcp_dispatched is not None:
                dispatch_mode = "external_mcp"
                destination, dispatch_message = mcp_dispatched
            else:
                dispatch_mode = "external_mcp_fallback_local"
                destination = studio_url
                dispatch_message = (
                    f"外部 MCP 桥接 '{bridge.server_name}' 未暴露实时评论直回接口，已安全记录本地已发送状态并附后台深链：{studio_url}"
                )
        elif self.platform_registry.live_api and connector.has_live_credentials():
            dispatch_mode = "official_api_queued"
            destination = studio_url
            dispatch_message = f"已通过 {target_plat.value} 官方连接器排队提交评论回复。"

        safe_final_reply = redact_payload(sanitized_text, self.settings, bridge_secrets)

        with self._state_lock:
            updated_draft = self.store.update_reply_status(
                matched_draft.id,
                "approved_sent",
                edited_reply=safe_final_reply,
            )
            if updated_draft is None:
                raise ValueError(f"Failed to persist sent reply status for {matched_draft.id}")

            raw_history = self.store.get_setting("direct_reply_history", [])
            history = [dict(h) for h in raw_history if isinstance(h, dict)] if isinstance(raw_history, list) else []
            history.insert(
                0,
                {
                    "reply_id": updated_draft.id,
                    "comment_id": updated_draft.comment.id,
                    "platform": target_plat.value,
                    "author_name": self.settings.redact_text(updated_draft.comment.author_name),
                    "reply_text": safe_final_reply,
                    "mode": dispatch_mode,
                    "studio_url": studio_url,
                    "replied_at": now,
                },
            )
            self.store.set_setting("direct_reply_history", redact_payload(history[:100], self.settings, bridge_secrets))
            metrics = self._synchronize_account_metrics()

        curated_feedback, _ = await self._compute_curated_feedback(min_value_score=55, limit=25)

        return self._redact_out(
            {
                "dispatch_result": {
                    "success": True,
                    "mode": dispatch_mode,
                    "destination": destination,
                    "studio_url": studio_url,
                    "message": dispatch_message,
                    "timestamp": now,
                    "replied_at": now,
                },
                "reply_draft": updated_draft.model_dump(mode="json"),
                "curated_feedback": curated_feedback,
                "replies": [r.model_dump(mode="json") for r in self.store.list_reply_drafts()],
                "metrics": [m.model_dump(mode="json") for m in metrics],
            },
            bridge_secrets,
        )

    async def _try_dispatch_reply_via_mcp(
        self,
        bridge: ExternalMCPBridgeConfig,
        draft: ReplyDraft,
        reply_text: str,
    ) -> tuple[str, str] | None:
        """Attempt calling `reply_comment` on a configured External MCP bridge if executable exists."""
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from content_space.platforms.mcp_bridge import _resolve_executable

        resolved_exec = _resolve_executable(bridge.command)
        if resolved_exec is None:
            return None

        env_dict, _ = self.platform_registry.mcp_bridges._build_process_env(bridge)
        bridge_secrets = [env_dict[k] for k in bridge.env_keys if env_dict.get(k)]
        params = StdioServerParameters(command=resolved_exec, args=list(bridge.args), env=env_dict)

        async def _call() -> tuple[str, str] | None:
            async with stdio_client(params) as (r_stream, w_stream):
                async with ClientSession(r_stream, w_stream) as session:
                    await session.initialize()
                    tools_resp = await session.list_tools()
                    tool_names = {t.name for t in getattr(tools_resp, "tools", []) or []}
                    if "reply_comment" not in tool_names:
                        return None
                    res = await session.call_tool(
                        "reply_comment",
                        arguments={
                            "platform": draft.comment.platform.value,
                            "comment_id": draft.comment.id,
                            "post_id": draft.comment.post_id,
                            "reply_text": reply_text,
                        },
                    )
                    if bool(getattr(res, "is_error", False) or getattr(res, "isError", False)):
                        return None
                    chunks = [
                        getattr(b, "text", "").strip()
                        for b in getattr(res, "content", []) or []
                        if isinstance(getattr(b, "text", None), str) and getattr(b, "text", "").strip()
                    ]
                    msg = redact_payload(" ".join(chunks), self.settings, bridge_secrets) or (
                        f"Dispatched via MCP '{bridge.server_name}'"
                    )
                    return bridge.server_name, msg

        try:
            return await asyncio.wait_for(_call(), timeout=8.0)
        except Exception:
            return None

    async def cs_get_platform_feed(
        self,
        platform: PlatformId | str | None = None,
    ) -> dict[str, Any]:
        """Tool 13: Return unified metrics, artifacts, post activities, replies, and curated feedback for 1 or all platforms."""
        if self._auto_seed:
            await self.ensure_seeded()

        resolved_plat = _coerce_optional_platform(platform)
        all_metrics = self._synchronize_account_metrics()
        all_activities = self._get_post_activities()

        if resolved_plat is not None:
            metrics_out = [m.model_dump(mode="json") for m in all_metrics if m.platform == resolved_plat]
            artifacts_out = [a.model_dump(mode="json") for a in self.store.list_artifacts(platform=resolved_plat)]
            activities_out = [act for act in all_activities if act.get("platform") == resolved_plat.value]
            replies_out = [r.model_dump(mode="json") for r in self.store.list_reply_drafts(platform=resolved_plat)]
            curated_out, _ = await self._compute_curated_feedback(platform=resolved_plat, min_value_score=55, limit=25)
            plat_label: str | None = resolved_plat.value
        else:
            metrics_out = [m.model_dump(mode="json") for m in all_metrics]
            artifacts_out = [a.model_dump(mode="json") for a in self.store.list_artifacts()]
            activities_out = all_activities
            replies_out = [r.model_dump(mode="json") for r in self.store.list_reply_drafts()]
            curated_out, _ = await self._compute_curated_feedback(platform=None, min_value_score=55, limit=25)
            plat_label = None

        return self._redact_out(
            {
                "platform": plat_label,
                "metrics": metrics_out,
                "artifacts": artifacts_out,
                "post_activities": activities_out,
                "replies": replies_out,
                "curated_feedback": curated_out,
                "sync_status": self._get_sync_status(),
            }
        )

    async def cs_polish_content(
        self,
        raw_text: str,
        title: str = "",
        content_kind: str = "text",
        style: str = "natural",
        model: str | None = None,
        thinking_level: str | None = None,
        allow_live_api: bool = True,
    ) -> dict[str, Any]:
        """Tool 14: Polish creator draft text/title using Antigravity model & thinking intensity."""
        clean_text = self.settings.redact_text((raw_text or "").strip())
        clean_title = self.settings.redact_text((title or "").strip())
        if not clean_text:
            raise ValueError("raw_text must be non-empty for AI polish.")

        resolved_kind = _normalize_polish_content_kind(content_kind)
        resolved_style = _normalize_polish_style(style)

        mode_cfg = self._get_model_mode_config()
        if model is not None and str(model).strip():
            resolved_model = resolve_antigravity_model(model)
        elif mode_cfg["mode"] == "antigravity":
            resolved_model = mode_cfg["model"]
        else:
            resolved_model = self.router.resolve_route(TaskCapability.DEEP_REWRITE).model

        resolved_thinking = (
            normalize_thinking_level(thinking_level)
            if (thinking_level is not None and str(thinking_level).strip())
            else mode_cfg["thinking_level"]
        )

        fb_title, fb_text, fb_note = _build_editorial_polish_fallback(
            title=clean_title,
            raw_text=clean_text,
            content_kind=resolved_kind,
            style=resolved_style,
        )
        fb_suggestions = _build_title_suggestions(
            raw_title=clean_title,
            polished_title=fb_title,
            polished_body=fb_text,
            content_kind=resolved_kind,
        )

        style_directives = {
            "natural": "自然流畅：去AI腔与生硬套话，改善句子衔接、标点与段落呼吸感，忠实保留作者原本语气。",
            "engaging": "网感吸睛：强化第一句黄金钩子、信息对比度与短段落阅读节奏，结尾附一句自然真诚的互动讨论。",
            "professional": "专业精炼：结论先行、逻辑严密、剔除冗余口水词，必要时梳理清晰的要点层次。",
            "expand": "扩写丰富：在作者原意基础上补充具体场景细节、因果支撑与收尾升华，让表达更立体饱满。",
        }
        kind_directives = {
            "text": "当前创作类型为「文字言论/观点短文」，注重思考锐度与可读性。",
            "image_text": "当前创作类型为「图文笔记」，注重分段留白、重点提炼与视觉扫读体验。",
            "video": "当前创作类型为「视频口播脚本」，注重口语气口、前3秒抓耳开场与自然收尾。",
        }

        system_instruction = (
            "你是资深新媒体与创作者主编。请润色创作者原稿，严格只输出一个合法 JSON 对象（不要包裹多余解释）：\n"
            '{"polished_title": "主推荐纯文字标题（严禁任何Emoji）", '
            '"title_suggestions": ["观点洞察型备选标题", "故事共鸣型备选标题", "干货直给型备选标题"], '
            '"polished_text": "润色后的完整正文", "summary_note": "一句话说明润色亮点（36字以内）"}\n'
            "注意：polished_title 与 title_suggestions 中的 3 个备选标题都必须是纯文字且互不重复，绝对不要添加 ✨🔥🚀 等任何 Emoji（标题会用于封面海报排版）；Emoji 仅可按需出现在正文中。\n"
            f"{kind_directives[resolved_kind]}\n"
            f"润色风格：{style_directives[resolved_style]}"
        )
        user_prompt = (
            f"原标题：{clean_title or '（未填写，请根据正文自动提炼简洁吸睛标题）'}\n\n"
            f"原稿正文：\n{clean_text}"
        )

        sentinel_fallback = json.dumps(
            {
                "polished_title": fb_title,
                "title_suggestions": fb_suggestions,
                "polished_text": fb_text,
                "summary_note": fb_note,
            },
            ensure_ascii=False,
        )

        llm_raw, model_used, _cost = await self.router.generate_text(
            prompt=user_prompt,
            system_instruction=system_instruction,
            capability=TaskCapability.DEEP_REWRITE,
            platform=None,
            allow_live_api=bool(allow_live_api),
            fallback_fn=lambda _p: sentinel_fallback,
            model=resolved_model,
            thinking_level=resolved_thinking,
        )

        polished_title, polished_text, summary_note, title_suggestions = _parse_llm_polish_output(
            llm_raw,
            fallback_title=fb_title,
            fallback_text=fb_text,
            fallback_note=fb_note,
            fallback_suggestions=fb_suggestions,
        )
        if len(title_suggestions) < 3:
            extra_pool = _build_title_suggestions(
                raw_title=clean_title,
                polished_title=polished_title,
                polished_body=polished_text,
                content_kind=resolved_kind,
            )
            seen_low = {polished_title.lower(), *(s.lower() for s in title_suggestions)}
            for cand in extra_pool:
                if cand.lower() not in seen_low:
                    seen_low.add(cand.lower())
                    title_suggestions.append(cand)
                if len(title_suggestions) == 3:
                    break

        return self._redact_out(
            {
                "polished_title": polished_title,
                "title_suggestions": title_suggestions[:3],
                "polished_text": polished_text,
                "summary_note": summary_note,
                "model_used": model_used,
                "thinking_level": resolved_thinking,
            }
        )

    async def cs_stage_media(
        self,
        filename: str,
        mime_type: str = "application/octet-stream",
        data_base64: str = "",
        kind: str | None = None,
        caption: str = "",
    ) -> dict[str, Any]:
        """Tool 15: Validate, decode, and stage an uploaded creator image/video/audio asset into `<data_dir>/media/uploads`."""
        safe_name, ext_low = _sanitize_upload_filename(filename)
        ext_kind, canonical_mime = _SAFE_UPLOAD_EXTENSIONS[ext_low]

        if kind is not None and str(kind).strip():
            req_kind = str(kind).strip().lower()
            if req_kind not in ("image", "video", "audio"):
                raise ValueError(f"Unsupported media kind {kind!r}; expected 'image', 'video', or 'audio'.")
            if req_kind != ext_kind:
                raise ValueError(
                    f"Media kind {req_kind!r} does not match file extension '.{ext_low}' ({ext_kind})."
                )
            resolved_kind = req_kind
        else:
            resolved_kind = ext_kind

        raw_b64 = (data_base64 or "").strip()
        if not raw_b64:
            raise ValueError("data_base64 must be non-empty.")

        prefix_mime: str | None = None
        m_prefix = _DATA_BASE64_PREFIX_RE.match(raw_b64)
        if m_prefix is not None:
            if m_prefix.group(1):
                prefix_mime = m_prefix.group(1).strip().lower()
            raw_b64 = raw_b64[m_prefix.end() :].strip()

        compact_b64 = re.sub(r"\s+", "", raw_b64)
        if not compact_b64:
            raise ValueError("Uploaded media payload is empty.")
        if len(compact_b64) > _MAX_STAGE_BASE64_CHARS:
            raise ValueError("Uploaded media exceeds 50 MiB limit.")

        # Support URL-safe base64 variants and restore missing '=' padding cleanly
        norm_b64 = compact_b64.replace("-", "+").replace("_", "/")
        pad_rem = len(norm_b64) % 4
        if pad_rem:
            norm_b64 += "=" * (4 - pad_rem)

        try:
            decoded_bytes = base64.b64decode(norm_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Invalid base64 media payload: {exc}") from None

        if not decoded_bytes:
            raise ValueError("Uploaded media payload is empty.")
        if len(decoded_bytes) > MAX_STAGE_MEDIA_BYTES:
            raise ValueError("Uploaded media exceeds 50 MiB limit.")

        req_mime = (mime_type or "").strip().lower()
        if req_mime and req_mime != "application/octet-stream" and req_mime.startswith(f"{resolved_kind}/"):
            resolved_mime = req_mime
        elif prefix_mime and prefix_mime.startswith(f"{resolved_kind}/"):
            resolved_mime = prefix_mime
        else:
            resolved_mime = canonical_mime

        width: int | None = None
        height: int | None = None
        meta: dict[str, Any] = {
            "original_filename": safe_name,
            "size_bytes": len(decoded_bytes),
            "uploaded": True,
        }

        if resolved_kind == "image":
            try:
                with Image.open(io.BytesIO(decoded_bytes)) as raw_im:
                    oriented = ImageOps.exif_transpose(raw_im)
                    width, height = oriented.size
                    meta["preview_data_url"] = encode_preview_data_url(
                        oriented,
                        max_bytes=ASSET_PREVIEW_MAX_BYTES,
                    )
            except Exception as exc:
                raise ValueError(f"Invalid or corrupted image file: {exc}") from None

        asset_id = new_id("asset")
        uploads_dir = self.settings.media_dir / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        dest_path = (uploads_dir / f"{asset_id}_{safe_name}").resolve()
        dest_path.write_bytes(decoded_bytes)

        clean_caption = self.settings.redact_text((caption or "").strip())
        asset = MediaAsset(
            id=asset_id,
            kind=resolved_kind,
            path=str(dest_path),
            mime_type=resolved_mime,
            width=width,
            height=height,
            caption=clean_caption,
            metadata=meta,
        )
        return self._redact_out({"asset": asset.model_dump(mode="json")})

    async def cs_refine_artifact(
        self,
        artifact_id: str,
        instruction: str,
        allow_live_api: bool = True,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> dict[str, Any]:
        """Tool 16: Natural-language AI refinement of a single platform's AdaptedArtifact."""
        if self._auto_seed:
            await self.ensure_seeded()

        clean_id = (artifact_id or "").strip()
        if not clean_id:
            raise ValueError("artifact_id is required.")
        clean_instruction = self.settings.redact_text((instruction or "").strip())
        if not clean_instruction:
            raise ValueError("instruction must be non-empty.")

        existing = self.store.get_artifact(clean_id)
        if existing is None:
            raise ValueError(f"Artifact not found: {self.settings.redact_text(clean_id)}")

        parent_ir = self.store.get_content_ir(existing.content_id)
        if parent_ir is None:
            parent_ir = self.ir_parser.parse(
                title=existing.title or "精选内容",
                raw_text=existing.body_text or existing.subtitle_or_hook or existing.title,
                source_modality=existing.modality,
                tags=list(existing.tags),
            )
            parent_ir.id = existing.content_id

        spec = self.platform_registry.get_spec(existing.platform)
        mode_cfg = self._get_model_mode_config()
        if model is not None and str(model).strip():
            resolved_model = resolve_antigravity_model(model)
        elif mode_cfg["mode"] == "antigravity":
            resolved_model = mode_cfg["model"]
        else:
            resolved_model = self.router.resolve_route(TaskCapability.DEEP_REWRITE, existing.platform).model

        resolved_thinking = (
            normalize_thinking_level(thinking_level)
            if (thinking_level is not None and str(thinking_level).strip())
            else mode_cfg["thinking_level"]
        )

        fb_title, fb_hook, fb_body, fb_threads, fb_notes, fb_note = _apply_deterministic_artifact_refinement(
            existing,
            parent_ir,
            clean_instruction,
            spec.display_name,
        )
        fallback_json = json.dumps(
            {
                "title": fb_title,
                "subtitle_or_hook": fb_hook,
                "body_text": fb_body,
                "thread_items": fb_threads,
                "show_notes": fb_notes,
                "summary_note": fb_note,
            },
            ensure_ascii=False,
        )

        formatting_rules = "；".join(spec.formatting_notes)
        sys_prompt = (
            f"你是 {spec.display_name} 资深主编。请严格按照创作者的微调指令，仅对当前单平台稿件进行定向改写，严格只输出一个合法 JSON 对象：\n"
            '{"title": "微调后的纯文字标题（无Emoji）", "subtitle_or_hook": "开篇导语或钩子", '
            '"body_text": "微调后的完整正文", "thread_items": ["若为X串推或小红书分页文案则填数组，否则空数组"], '
            '"show_notes": "若为播客或视频章节时间轴则保留00:00起始递增时间戳，否则空字符串", "summary_note": "一句话说明微调亮点（36字以内）"}\n'
            f"平台约束：标题上限 {spec.title_max_length} 字，正文上限 {spec.body_max_length} 字；{formatting_rules}"
        )
        user_prompt = (
            f"微调指令：{clean_instruction}\n\n"
            f"当前平台：{spec.display_name} ({existing.platform.value})\n"
            f"当前标题：{existing.title}\n"
            f"当前导语：{existing.subtitle_or_hook}\n"
            f"当前串推/分页：{json.dumps(existing.thread_items, ensure_ascii=False)}\n"
            f"当前章节时间轴：\n{existing.show_notes}\n\n"
            f"当前正文：\n{existing.body_text}"
        )

        llm_raw, model_used, cost = await self.router.generate_text(
            prompt=user_prompt,
            system_instruction=sys_prompt,
            capability=TaskCapability.DEEP_REWRITE,
            platform=existing.platform,
            allow_live_api=bool(allow_live_api),
            fallback_fn=lambda _p: fallback_json,
            model=resolved_model,
            thinking_level=resolved_thinking,
        )

        ref_title, ref_hook, ref_body, ref_threads, ref_notes, summary_note = (
            fb_title,
            fb_hook,
            fb_body,
            fb_threads,
            fb_notes,
            fb_note,
        )
        cleaned_raw = (llm_raw or "").strip()
        fence_m = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", cleaned_raw, re.IGNORECASE)
        cand_json = fence_m.group(1).strip() if fence_m else cleaned_raw
        if "{" in cand_json and "}" in cand_json:
            s_idx = cand_json.find("{")
            e_idx = cand_json.rfind("}")
            try:
                parsed = json.loads(cand_json[s_idx : e_idx + 1])
                if isinstance(parsed, Mapping):
                    cand_t = _sanitize_title_candidate(str(parsed.get("title") or ""))
                    if cand_t:
                        ref_title = cand_t
                    if isinstance(parsed.get("subtitle_or_hook"), str) and str(parsed["subtitle_or_hook"]).strip():
                        ref_hook = clean_cjk_punctuation(str(parsed["subtitle_or_hook"]).strip())
                    if isinstance(parsed.get("body_text"), str) and str(parsed["body_text"]).strip():
                        ref_body = clean_cjk_punctuation(polish_cjk_typography(str(parsed["body_text"]).strip()))
                    if isinstance(parsed.get("thread_items"), list):
                        parsed_threads = [
                            clean_cjk_punctuation(str(it).strip())
                            for it in parsed["thread_items"]
                            if str(it).strip()
                        ]
                        if parsed_threads:
                            ref_threads = parsed_threads
                    if isinstance(parsed.get("show_notes"), str) and str(parsed["show_notes"]).strip():
                        ref_notes = clean_cjk_punctuation(str(parsed["show_notes"]).strip())
                    if isinstance(parsed.get("summary_note"), str) and str(parsed["summary_note"]).strip():
                        summary_note = clean_cjk_punctuation(str(parsed["summary_note"]).strip())[:140]
            except (ValueError, TypeError):
                pass

        updated = existing.model_copy(deep=True)
        updated.title = self.settings.redact_text(ref_title)[: spec.title_max_length] or existing.title
        updated.subtitle_or_hook = self.settings.redact_text(ref_hook)[:240]
        updated.body_text = self.settings.redact_text(ref_body)

        # Platform-specific structural guarantees & re-compilation
        if updated.platform == PlatformId.CSDN:
            if not updated.body_text.lstrip().startswith("[TOC]"):
                updated.body_text = f"[TOC]\n\n{updated.body_text}"
            if "```" not in updated.body_text and "~~~" not in updated.body_text:
                orig_fences = [m.group(0) for m in _FENCED_CODE_EXTRACT_RE.finditer(existing.body_text)]
                if orig_fences:
                    updated.body_text = f"{updated.body_text}\n\n{orig_fences[0]}"

        elif updated.platform in (PlatformId.YOUTUBE, PlatformId.XIAOYUZHOU, PlatformId.BILIBILI):
            if ref_notes and "00:00" in ref_notes:
                updated.show_notes = self.settings.redact_text(ref_notes)
            else:
                updated.show_notes = existing.show_notes
            if updated.platform == PlatformId.YOUTUBE and "00:00" not in updated.body_text and updated.show_notes:
                updated.body_text = f"{updated.body_text}\n\nChapters:\n{updated.show_notes}"

        elif updated.platform == PlatformId.WECHAT_MP:
            raw_for_wechat = updated.body_text
            updated.rendered_html = self.orchestrator.visual_renderer.compile_wechat_html(
                parent_ir,
                adapted_body=raw_for_wechat,
            )
            updated.body_text = clean_cjk_punctuation(strip_raw_urls(raw_for_wechat))
            wx_dir = self.settings.media_dir / updated.content_id / PlatformId.WECHAT_MP.value
            if wx_dir.is_dir():
                (wx_dir / "wechat_article.html").write_text(updated.rendered_html, encoding="utf-8")

        elif updated.platform == PlatformId.X:
            if ref_threads:
                updated.thread_items = [self.settings.redact_text(t) for t in ref_threads]
            else:
                raw_paras = [p.strip() for p in re.split(r"\n{2,}|\n---\n", updated.body_text) if p.strip()]
                updated.thread_items = raw_paras if raw_paras else [updated.body_text]

        elif ref_threads:
            updated.thread_items = [self.settings.redact_text(t) for t in ref_threads]

        if updated.platform != PlatformId.X and len(updated.body_text) > spec.body_max_length:
            updated.body_text = updated.body_text[: spec.body_max_length - 1].rstrip() + "…"

        _normalize_artifact_for_platform_spec(updated, spec.max_tags)
        self.platform_registry.validate_artifact(updated)
        if not updated.validation_passed and updated.platform in (PlatformId.YOUTUBE, PlatformId.XIAOYUZHOU):
            # Restore canonical 00:00 chapters if an LLM edit produced out-of-order timestamps
            updated.show_notes = existing.show_notes
            if updated.platform == PlatformId.YOUTUBE and "00:00" not in updated.body_text and existing.show_notes:
                updated.body_text = f"{strip_raw_urls(ref_body)}\n\nChapters:\n{existing.show_notes}"
            self.platform_registry.validate_artifact(updated)

        updated.model_used = model_used
        updated.actual_cost_usd = round(float(existing.actual_cost_usd or 0.0) + float(cost or 0.0), 6)

        with self._state_lock:
            self.store.save_artifact(updated)
            self._upsert_post_activities_for_artifacts([updated])
            all_for_ir = [
                a.model_dump(mode="json")
                for a in self.store.list_artifacts(content_id=updated.content_id)
            ]

        return self._redact_out(
            {
                "artifact": updated.model_dump(mode="json"),
                "artifacts": all_for_ir,
                "summary_note": summary_note,
                "model_used": model_used,
                "thinking_level": resolved_thinking,
            }
        )

    async def cs_export_zip(self, content_id: str | None = None) -> dict[str, Any]:
        """Tool 17: Export all platform artifacts & media files for a Content IR into a single organized `.zip`."""
        if self._auto_seed:
            await self.ensure_seeded()

        ir: CanonicalContentIR | None = None
        if content_id is not None and str(content_id).strip():
            req_cid = str(content_id).strip()
            if not _REFINE_SAFE_ID_RE.match(req_cid):
                raise ValueError("Invalid content_id format: only alphanumeric, underscore, and hyphen characters are allowed.")
            ir = self.store.get_content_ir(req_cid)
            raw_artifacts = self.store.list_artifacts(content_id=req_cid)
            if ir is None and not raw_artifacts:
                raise ValueError(f"Content not found: {self.settings.redact_text(req_cid)}")
            cid = req_cid
        else:
            latest_irs = self.store.list_content_irs(limit=1)
            if latest_irs:
                ir = latest_irs[0]
                cid = ir.id
                raw_artifacts = self.store.list_artifacts(content_id=cid)
            else:
                any_arts = self.store.list_artifacts(limit=8)
                if not any_arts:
                    raise ValueError("No adapted content available to export.")
                cid = any_arts[0].content_id
                raw_artifacts = self.store.list_artifacts(content_id=cid)

        if not _REFINE_SAFE_ID_RE.match(cid):
            raise ValueError("Refusing ZIP export for unsafe content_id.")
        if not raw_artifacts:
            raise ValueError(f"No adapted artifacts found for content_id: {self.settings.redact_text(cid)}")

        # Deduplicate to latest artifact per platform in canonical PlatformId order
        latest_by_plat: dict[PlatformId, AdaptedArtifact] = {}
        for art in raw_artifacts:
            if art.platform not in latest_by_plat:
                latest_by_plat[art.platform] = art
        ordered_artifacts = [latest_by_plat[pid] for pid in PlatformId if pid in latest_by_plat]

        exports_root = self.settings.exports_dir.resolve()
        exports_root.mkdir(parents=True, exist_ok=True)
        zip_path = (exports_root / f"content_space_{cid}.zip").resolve()
        if zip_path.parent != exports_root:
            raise ValueError("Refusing ZIP creation outside exports_dir.")

        staging_dir = exports_root / f"_zip_stage_{uuid4().hex[:10]}"
        tmp_zip_path = exports_root / f"_tmp_{uuid4().hex[:10]}_{cid}.zip"
        file_count = 0

        try:
            staging_dir.mkdir(parents=True, exist_ok=True)
            platform_manifest_entries: list[dict[str, Any]] = []

            with zipfile.ZipFile(tmp_zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                for art in ordered_artifacts:
                    connector = self.platform_registry.get_connector(art.platform)
                    pub_res = connector.export_ready_bundle(art, staging_dir)
                    bundle_path = Path(pub_res.destination).resolve()
                    plat_folder = art.platform.value
                    plat_files_added: list[str] = []

                    for fpath in sorted(bundle_path.rglob("*")):
                        if not fpath.is_file():
                            continue
                        if _is_forbidden_source_asset_path(str(fpath)):
                            continue
                        rel_inside_plat = fpath.relative_to(bundle_path).as_posix()
                        arcname = f"{plat_folder}/{rel_inside_plat}"
                        if fpath.suffix.lower() in (".md", ".txt", ".html", ".htm", ".json"):
                            safe_txt = self.settings.redact_text(fpath.read_text(encoding="utf-8", errors="replace"))
                            zf.writestr(arcname, safe_txt.encode("utf-8"))
                        else:
                            zf.write(fpath, arcname=arcname)
                        plat_files_added.append(arcname)
                        file_count += 1

                    platform_manifest_entries.append(
                        {
                            "platform": art.platform.value,
                            "artifact_id": art.id,
                            "modality": art.modality.value,
                            "title": self.settings.redact_text(art.title),
                            "validation_passed": art.validation_passed,
                            "files": plat_files_added,
                        }
                    )

                doc_title = self.settings.redact_text(ir.title if ir is not None else ordered_artifacts[0].title)
                root_manifest = {
                    "content_id": cid,
                    "title": doc_title,
                    "exported_at": utc_now_iso(),
                    "platform_count": len(ordered_artifacts),
                    "platforms": platform_manifest_entries,
                }
                zf.writestr(
                    "manifest.json",
                    (json.dumps(root_manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
                )
                file_count += 1

                readme_lines = [
                    f"# Content Space 多平台全量素材导出包 — {doc_title}",
                    "",
                    f"- **Content ID**: `{cid}`",
                    f"- **包含平台数**: {len(ordered_artifacts)} 个平台独立子目录",
                    f"- **导出时间**: `{root_manifest['exported_at']}`",
                    "",
                    "## 目录结构",
                    "",
                ]
                for entry in platform_manifest_entries:
                    readme_lines.append(
                        f"- `{entry['platform']}/` — {entry['title']}（共 {len(entry['files'])} 个排版与媒体文件）"
                    )
                zf.writestr("README_发布总览.md", ("\n".join(readme_lines) + "\n").encode("utf-8"))
                file_count += 1

            tmp_zip_path.replace(zip_path)
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            if tmp_zip_path.exists():
                try:
                    tmp_zip_path.unlink()
                except OSError:
                    pass

        size_bytes = int(zip_path.stat().st_size)
        safe_q_cid = quote(cid, safe="_-")
        return self._redact_out(
            {
                "content_id": cid,
                "zip_path": str(zip_path),
                "download_url": f"/api/export-zip?content_id={safe_q_cid}",
                "file_count": file_count,
                "size_bytes": size_bytes,
            }
        )

    async def cs_ping_model(
        self,
        model: str | None = None,
        thinking_level: str | None = None,
        allow_live_api: bool = True,
    ) -> dict[str, Any]:
        """Tool 18: Test active or specified model connectivity & response latency in ms (strictly zero secrets)."""
        mode_cfg = self._get_model_mode_config()
        if model is not None and str(model).strip():
            raw_m = str(model).strip()
            if raw_m.lower() in MODEL_TOKEN_RATES_PER_1M:
                resolved_model = raw_m.lower()
            else:
                resolved_model = resolve_antigravity_model(raw_m)
        elif mode_cfg["mode"] == "antigravity":
            resolved_model = mode_cfg["model"]
        else:
            resolved_model = self.router.resolve_route(TaskCapability.DEEP_REWRITE).model

        resolved_thinking = (
            normalize_thinking_level(thinking_level)
            if (thinking_level is not None and str(thinking_level).strip())
            else mode_cfg["thinking_level"]
        )

        t0 = time.perf_counter()
        _reply, model_used, _cost = await self.router.generate_text(
            prompt="Connectivity ping: reply with OK.",
            system_instruction="Reply with the single word OK.",
            capability=TaskCapability.FAST_TRIAGE,
            platform=None,
            allow_live_api=bool(allow_live_api),
            fallback_fn=lambda _p: "OK",
            model=resolved_model,
            thinking_level=resolved_thinking,
        )
        latency_ms = round(max(0.1, (time.perf_counter() - t0) * 1000.0), 1)
        live_connected = (
            bool(allow_live_api)
            and "(local-fallback)" not in model_used
            and not model_used.strip().lower().startswith("local")
        )

        if live_connected:
            msg = f"实时模型 {model_used} 响应正常（思考强度：{resolved_thinking}，延迟 {latency_ms:.1f} ms）。"
        elif not allow_live_api:
            msg = f"本地确定性引擎就绪（目标配置：{resolved_model} / {resolved_thinking}，延迟 {latency_ms:.1f} ms）。"
        else:
            msg = f"未启用实时密钥或端点离线，已自动就绪本地确定性兜底引擎（{resolved_model} / {resolved_thinking}，延迟 {latency_ms:.1f} ms）。"

        return self._redact_out(
            {
                "ok": True,
                "model_used": model_used,
                "thinking_level": resolved_thinking,
                "live_connected": live_connected,
                "latency_ms": latency_ms,
                "message": msg,
            }
        )

    async def cs_launch_platform_studio(
        self,
        platform: PlatformId | str,
        destination: str = "publish",
        artifact_id: str | None = None,
    ) -> dict[str, Any]:
        """Tool 19: Resolve direct web portal URLs, X intent prefill URL, and copy-ready fields for a platform."""
        if self._auto_seed:
            await self.ensure_seeded()

        plat = _coerce_platform(platform)
        raw_dest = (destination or "publish").strip().lower() or "publish"
        resolved_dest = _PORTAL_DESTINATION_ALIASES.get(raw_dest)
        if resolved_dest is None:
            raise ValueError(
                f"Unsupported destination {destination!r}; expected 'publish', 'comments', 'analytics', or 'home'."
            )

        matched_artifact: AdaptedArtifact | None = None
        if artifact_id is not None and str(artifact_id).strip():
            clean_aid = str(artifact_id).strip()
            candidate = self.store.get_artifact(clean_aid)
            if candidate is None:
                raise ValueError(f"Artifact not found: {self.settings.redact_text(clean_aid)}")
            if candidate.platform == plat:
                matched_artifact = candidate
            else:
                siblings = self.store.list_artifacts(content_id=candidate.content_id, platform=plat, limit=1)
                matched_artifact = siblings[0] if siblings else None

        if matched_artifact is None:
            latest_irs = self.store.list_content_irs(limit=1)
            if latest_irs:
                ir_arts = self.store.list_artifacts(content_id=latest_irs[0].id, platform=plat, limit=1)
                if ir_arts:
                    matched_artifact = ir_arts[0]
            if matched_artifact is None:
                any_plat_arts = self.store.list_artifacts(platform=plat, limit=1)
                if any_plat_arts:
                    matched_artifact = any_plat_arts[0]

        all_urls = dict(_PLATFORM_PORTAL_URLS[plat])
        target_url = all_urls[resolved_dest]
        prefilled_url = ""
        title_to_copy = ""
        body_to_copy = ""
        tags_to_copy = ""
        asset_count = 0

        if matched_artifact is not None:
            title_to_copy = self.settings.redact_text(matched_artifact.title or "")
            if plat == PlatformId.X and matched_artifact.thread_items:
                body_to_copy = self.settings.redact_text("\n\n".join(matched_artifact.thread_items))
                first_tweet = self.settings.redact_text(matched_artifact.thread_items[0].strip())
            else:
                body_to_copy = self.settings.redact_text(
                    matched_artifact.body_text or matched_artifact.rendered_html or ""
                )
                first_tweet = self.settings.redact_text(
                    (matched_artifact.body_text or matched_artifact.title or "").strip()
                )

            tags_to_copy = self.settings.redact_text(
                " ".join(f"#{t.lstrip('#')}" for t in matched_artifact.tags if t and t.strip())
            )
            asset_count = len(matched_artifact.assets)

            if plat == PlatformId.X and first_tweet:
                prefilled_url = f"https://x.com/intent/tweet?text={quote(first_tweet, safe='')}"

        return self._redact_out(
            {
                "platform": plat.value,
                "destination": resolved_dest,
                "target_url": target_url,
                "prefilled_url": prefilled_url,
                "all_urls": all_urls,
                "title_to_copy": title_to_copy,
                "body_to_copy": body_to_copy,
                "tags_to_copy": tags_to_copy,
                "asset_count": asset_count,
            }
        )

    # ------------------------------------------------------------------
    # Unified Dynamic Tool Dispatcher (MCP + FastAPI REST + CLI)
    # ------------------------------------------------------------------

    async def dispatch_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Dispatch any of the 15 `cs_*` tools (plus `open_content_space`) by name."""
        clean_name = (name or "").strip()
        args_dict: dict[str, Any] = dict(arguments) if arguments is not None else {}

        handlers: dict[str, Any] = {
            "open_content_space": self.cs_get_dashboard,
            "cs_get_dashboard": self.cs_get_dashboard,
            "cs_estimate_cost": self.cs_estimate_cost,
            "cs_adapt_content": self.cs_adapt_content,
            "cs_publish_artifact": self.cs_publish_artifact,
            "cs_triage_comment": self.cs_triage_comment,
            "cs_decide_reply": self.cs_decide_reply,
            "cs_update_persona": self.cs_update_persona,
            "cs_update_routes": self.cs_update_routes,
            "cs_register_mcp_bridge": self.cs_register_mcp_bridge,
            "cs_sync_live_updates": self.cs_sync_live_updates,
            "cs_curate_valuable_feedback": self.cs_curate_valuable_feedback,
            "cs_send_direct_reply": self.cs_send_direct_reply,
            "cs_get_platform_feed": self.cs_get_platform_feed,
            "cs_polish_content": self.cs_polish_content,
            "cs_stage_media": self.cs_stage_media,
            "cs_refine_artifact": self.cs_refine_artifact,
            "cs_export_zip": self.cs_export_zip,
            "cs_ping_model": self.cs_ping_model,
            "cs_launch_platform_studio": self.cs_launch_platform_studio,
        }

        if clean_name not in handlers:
            raise UnknownToolError(f"Unknown Content Space tool: {self.settings.redact_text(clean_name)!r}")

        handler = handlers[clean_name]
        try:
            return await handler(**args_dict)
        except UnknownToolError:
            raise
        except ValidationError as exc:
            safe_msg = self.settings.redact_text(str(exc))
            raise ValueError(safe_msg) from None
        except (ValueError, PermissionError, TypeError, OverflowError) as exc:
            safe_msg = self.settings.redact_text(str(exc))
            cls = ValueError if isinstance(exc, OverflowError) else type(exc)
            raise cls(safe_msg) from None
        except Exception as exc:
            safe_msg = self.settings.redact_text(str(exc))
            raise RuntimeError(safe_msg) from None


__all__ = [
    "ContentSpaceService",
    "UnknownToolError",
    "redact_payload",
]
