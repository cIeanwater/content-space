"""Canonical Content Intermediate Representation (Content IR) semantic parser.

Supports true bidirectional / mutual cross-modal conversion by pre-normalizing and
structurally expanding any starting modality:
- ``ARTICLE_MARKDOWN`` / ``RICH_HTML``: Heading- & code-fence-aware semantic decomposition.
- ``MICRO_POST_THREAD``: Tweet thread splitting (``1/N``, ``---``, ``【Heading】``) and
  concept-grounded 3-section structural expansion for fleeting 1-2 sentence ideas.
- ``VISUAL_CARDS``: Xiaohongshu card marker (``P1``/``图1``/``Card 1``/emoji) parsing,
  hashtag-wall harvesting, and ``source_assets`` cover/section binding.
- ``AUDIO_PODCAST``: Timestamp & speaker-label stripping, CN/EN spoken disfluency/filler
  removal (``呃``, ``那个``, ``就是说``, ``um``, ``you know``), and thematic turn clustering.
- ``VIDEO_SHORT`` / ``VIDEO_LANDSCAPE``: SRT index/timecode stripping, ``[画面]`` visual prompt
  extraction, and ``[口播]`` narration prose synthesis.
"""

from __future__ import annotations

import html
import re
from collections import Counter
from dataclasses import dataclass, field

from content_space.contracts import (
    CanonicalContentIR,
    ContentSection,
    MediaAsset,
    Modality,
    PlatformId,
)

_HEADING_RE = re.compile(r"^\s{0,3}(#{1,4})\s+(.+?)\s*#*\s*$")
_SCENE_HEADING_RE = re.compile(
    r"^\s*(?:\[(?:Scene|场景|章节|分镜|Part)\s*\d*[^\]]*\]|【(?:场景|章节|看点|分镜|Part)\s*\d*[^】]*】)\s*(.*)$",
    re.IGNORECASE,
)
_STORYBOARD_MD_HEADING_RE = re.compile(
    r"^\s*#{1,4}\s*(?:场景|Scene)\s*\d+\s*(?:\[\d{1,2}:\d{2}\])?\s*(.+?)(?:（约\s*\d+s）|\(\s*~\d+s\s*\))?\s*$",
    re.IGNORECASE,
)
_NUMBERED_HEADING_RE = re.compile(
    r"^\s*(?:[一二三四五六七八九十]+[、.．]|(?:Part|Chapter|Section)\s+\d+[:：.\s])\s*(.{2,48})$",
    re.IGNORECASE,
)
_FENCE_START_RE = re.compile(r"^\s*(`{3,}|~{3,})([\w.+-]*)\s*$")
_FENCED_BLOCK_RE = re.compile(r"(`{3,}|~{3,})([\w.+-]*)\n(.*?)\1", re.DOTALL)
_BULLET_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)、])\s+(.+)$")
_MD_LINK_ANY_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(\s*(?:[^()\s]|\([^()\s]*\))*\s*\)")
_MD_IMAGE_ANY_RE = re.compile(r"!\[([^\]]*)\]\(\s*(?:[^()\s]|\([^()\s]*\))*\s*\)")
_RAW_URL_RE = re.compile(r"https?://[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+")
_HASHTAG_RE = re.compile(r"(?:^|\s)#([\w\u4e00-\u9fff][\w\u4e00-\u9fff-]{1,20})")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-_'][A-Za-z0-9]+)*")
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[。！？；])\s*|(?<=[!?])\s+|(?<!\d)\.(?!\d)\s+|;\s+"
)

# Micro-post / X Thread patterns
_TWEET_NUMBER_LINE_RE = re.compile(
    r"^\s*(?:🧵\s*)?(?:[\[(])?(?P<idx>\d{1,2})\s*/\s*(?P<total>\d{1,2})?(?:[\])])?(?:[\s.:：\-—]+(?P<body>.*))?$"
)
_BRACKET_LEAD_HEADING_RE = re.compile(r"^【([^】]{2,28})】\s*(.+)$")
_THREAD_DIVIDER_RE = re.compile(r"^\s*(?:-{3,}|\*{3,})\s*$")
_TRAILING_HASHTAG_CLUSTER_RE = re.compile(
    r"(?:\s+#[\w\u4e00-\u9fff][\w\u4e00-\u9fff-]{1,20}(?:\[话题\])?#?)+\s*$"
)

# Xiaohongshu / Visual Cards patterns
_XHS_TOPIC_RE = re.compile(r"#([\w\u4e00-\u9fff][\w\u4e00-\u9fff-]{1,20})(?:\[话题\])?#?")
_CARD_MARKER_RE = re.compile(
    r"^\s*(?:[^\w\s\u4e00-\u9fff#`>\[【(-]+\s*)?"
    r"(?:(?:P|p|图|卡片?|Card|Slide)\s*(?P<num>\d{1,2})|(?P<keycap>[1-9]\ufe0f?\u20e3|🔟))"
    r"\s*(?:[:：｜|\-—.、\s]+)\s*(?P<rest>.*)$",
    re.IGNORECASE,
)
_LEADING_EMOJI_LINE_RE = re.compile(r"^\s*([^\w\s\u4e00-\u9fff#`>*\-+•0-9\[【(「“\"']+)\s*(.+)$")
_XHS_THESIS_LINE_RE = re.compile(
    r"^\s*(?:[^\w\s\u4e00-\u9fff]+\s*)?(?:一句话划重点|核心重点|划重点|核心洞察)\s*[:：]\s*(.+)$"
)
_XHS_CTA_TAIL_RE = re.compile(
    r"^\s*(?:👇|💬|❤️|⭐)?\s*(?:你平时|欢迎在评论区|觉得有启发|先收藏慢慢看).{0,60}$"
)

# Podcast transcript patterns
_PODCAST_TS_RE = re.compile(
    r"^\s*(?:\[\s*|\(\s*)?(?:(?P<hh>\d{1,2}):)?(?P<mm>\d{1,2}):(?P<ss>\d{2})(?:[.,]\d{1,3})?(?:\s*\]|\s*\))?\s*(?:[-–—]\s*)?"
)
_SPEAKER_PREFIX_RE = re.compile(
    r"^(?P<speaker>(?:主播|嘉宾|搭档|主持人|听友|发言人|说话人)[\w\u4e00-\u9fff]{0,10}"
    r"|(?:Host|Co-?host|Guest|Speaker|Interviewer)\s*[A-Za-z0-9#]*"
    r"|[A-Za-z\u4e00-\u9fff][\w\u4e00-\u9fff]{0,11})\s*[:：]\s*(?P<utterance>.+)$",
    re.IGNORECASE,
)
_NON_SPEAKER_LABELS = {
    "核心观点", "核心结论", "一句话总结", "核心洞察", "技术摘要", "导读", "总结", "注意",
    "提示", "背景", "问题", "方法", "结论", "落地建议", "画面", "口播", "字幕", "镜头", "旁白",
    "tl;dr", "note", "summary", "key takeaway", "core thesis", "visual", "narration",
    "voiceover", "vo", "b-roll", "subtitle", "caption", "http", "https",
}
_PODCAST_TRANSITION_RE = re.compile(
    r"(?:进入第\s*[一二三四五六七八1-9]\s*(?:个|部分|维度|话题|问题)(?:[「“\"']?([^」”\"'。！？，,]{2,26})[」”\"']?)?"
    r"|(?:接下来|下面|第二(?:个|点|部分)|第三(?:个|点|部分)|第四(?:个|点|部分)|另外一方面|最后(?:一个|一点|我们))(?:我们)?(?:来)?(?:聊聊|看看|说说|谈谈|拆解|进入)\s*([^，,。！？?]{2,24})?)",
    re.IGNORECASE,
)

# Video SRT / Storyboard patterns
_SRT_TIMECODE_RE = re.compile(
    r"^\s*(?:(?P<h1>\d{1,2}):)?(?P<m1>\d{2}):(?P<s1>\d{2})[,.](?P<ms1>\d{1,3})\s*-->\s*"
    r"(?:(?P<h2>\d{1,2}):)?(?P<m2>\d{2}):(?P<s2>\d{2})[,.](?P<ms2>\d{1,3})(?:\s+.*)?$"
)
_VISUAL_CUE_RE = re.compile(
    r"^\s*(?:[-*+•]\s*)?(?:\*\*)?(?:\[\s*(?:画面|镜头|视觉|分镜|远景|特写|Visual|B-?Roll|Shot)\s*\]"
    r"|【\s*(?:画面|镜头|视觉|分镜)\s*】"
    r"|(?:画面提示词(?:\s*\([^)]*\))?|画面|镜头|视觉|分镜|Visual(?:\s+Prompt)?|B-?Roll|Shot)\s*[:：])"
    r"(?:\*\*)?\s*[:：]?\s*(.+)$",
    re.IGNORECASE,
)
_NARRATION_CUE_RE = re.compile(
    r"^\s*(?:[-*+•]\s*)?(?:\*\*)?(?:\[\s*(?:口播|旁白|台词|配音|解说|Narration|Voiceover|VO|Audio)\s*\]"
    r"|【\s*(?:口播|旁白|台词|配音|解说)\s*】"
    r"|(?:口播台词|口播|旁白|台词|配音|解说|Narration|Voiceover|VO)\s*[:：])"
    r"(?:\*\*)?\s*[:：]?\s*(.+)$",
    re.IGNORECASE,
)
_SUBTITLE_CUE_RE = re.compile(
    r"^\s*(?:[-*+•]\s*)?(?:\*\*)?(?:\[\s*(?:字幕|花字|要点|Subtitle|Caption|On-?screen(?:\s+Text)?)\s*\]"
    r"|【\s*(?:字幕|花字|要点)\s*】"
    r"|(?:核心字幕要点|字幕|花字|Subtitle|Caption|On-?screen(?:\s+Text)?)\s*[:：])"
    r"(?:\*\*)?\s*[:：]?\s*(.+)$",
    re.IGNORECASE,
)

_STOPWORDS_EN = {
    "the", "and", "for", "that", "with", "this", "from", "have", "will", "your",
    "into", "about", "more", "than", "when", "what", "where", "which", "while",
    "using", "used", "use", "can", "are", "was", "were", "been", "being", "also",
    "how", "why", "who", "its", "our", "their", "they", "them", "then", "there",
    "some", "such", "only", "over", "very", "just", "most", "many", "each", "other",
    "http", "https", "com", "org", "www", "html", "true", "false", "none", "self",
    "def", "return", "import", "class", "async", "await",
}

_STOPWORDS_ZH = {
    "我们", "可以", "一个", "通过", "进行", "以及", "或者", "如果", "因为", "所以",
    "这个", "那个", "这些", "那些", "不仅", "而且", "但是", "然而", "就是", "已经",
    "需要", "能够", "如何", "什么", "为什么", "怎么", "实现", "使用", "支持", "提供",
    "内容", "文章", "总结", "部分", "核心", "问题", "方法", "其中", "同时", "对于",
}

_TECH_KEYWORDS = [
    "MCP", "Agent", "Multi-Agent", "RAG", "LLM", "Gemini", "Python", "TypeScript",
    "FastAPI", "Pydantic", "Docker", "Kubernetes", "GraphQL", "WebRTC", "FFmpeg",
    "AI", "Workflow", "Prompt", "Multimodal", "API", "SDK", "架构", "大模型",
    "多模态", "智能体", "工作流", "自动化", "内容创作", "跨平台", "知识工程",
]


@dataclass
class _RawBlock:
    heading: str
    lines: list[str] = field(default_factory=list)
    is_intro: bool = False
    visual_cues: list[str] = field(default_factory=list)
    narration_cues: list[str] = field(default_factory=list)
    duration_hint: float | None = None


@dataclass
class _PreprocessedInput:
    cleaned_text: str
    prebuilt_blocks: list[_RawBlock] | None = None
    harvested_tags: list[str] = field(default_factory=list)


def estimate_speaking_seconds(text: str, min_seconds: float = 4.0) -> float:
    """Estimate natural speaking duration (~4.2 Chinese chars/sec, ~2.5 English words/sec)."""
    cleaned = _RAW_URL_RE.sub("", text or "").strip()
    if not cleaned:
        return min_seconds
    cjk_chars = len(_CJK_CHAR_RE.findall(cleaned))
    non_cjk = _CJK_CHAR_RE.sub(" ", cleaned)
    en_words = len(_LATIN_WORD_RE.findall(non_cjk))
    seconds = (cjk_chars / 4.2) + (en_words / 2.5)
    return round(max(min_seconds, seconds), 1)


def strip_markdown_to_plain(text: str) -> str:
    """Strip Markdown syntax, dangerous HTML blocks/tags, raw URLs, and code fences into readable prose."""
    if not text:
        return ""
    out = _FENCED_BLOCK_RE.sub("", text)
    out = re.sub(
        r"<(script|style|svg|iframe|object|embed)\b[^>]*>.*?</\1\s*>",
        "",
        out,
        flags=re.IGNORECASE | re.DOTALL,
    )
    out = re.sub(r"<a\b[^>]*>(.*?)</a>", r"\1", out, flags=re.IGNORECASE | re.DOTALL)
    out = re.sub(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s+[^>]*)?>", "", out)
    out = _MD_IMAGE_ANY_RE.sub(r"\1", out)
    out = _MD_LINK_ANY_RE.sub(r"\1", out)
    out = _RAW_URL_RE.sub("", out)
    out = re.sub(r"`([^`]+)`", r"\1", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"\1", out)
    out = re.sub(r"__([^_]+)__", r"\1", out)
    out = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", out)
    out = re.sub(r"^\s*>\s?", "", out, flags=re.MULTILINE)
    out = re.sub(r"^\s*#{1,6}\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"^\s*(?:[-*+•]|\d+[.)、])\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"[ \t]+", " ", out)
    out = re.sub(r"\n{2,}", "\n", out)
    return out.strip()


def _clean_spoken_fillers(text: str) -> str:
    """Strip CN/EN spoken disfluencies and filler words while preserving natural sentence grammar."""
    s = (text or "").strip()
    if not s:
        return ""
    # English spoken fillers first (so adjacent CJK commas collapse cleanly)
    s = re.sub(r"\b(?:um+|uh+|er+|ah+)\b[\s,，、]*", "", s, flags=re.IGNORECASE)
    s = re.sub(
        r"(?:^|(?<=[,.;!?，。！？；\s]))(?:you\s+know|i\s+mean|sort\s+of|kind\s+of|basically(?=[,，])|literally(?=[,，]))[\s,，、]*",
        "",
        s,
        flags=re.IGNORECASE,
    )
    # Chinese spoken vocalizations & filler phrases
    s = re.sub(r"(?:^|(?<=[，,。！？；：:\s]))(?:呃+|嗯+|啊+|哦+|诶+)+[，,、\s]*", "", s)
    s = re.sub(
        r"(?:^|(?<=[，,。！？；：:\s]))(?:就是说|其实呢|怎么说呢|然后呢|也就是说(?=[，,]))[，,、\s]*",
        "",
        s,
    )
    s = re.sub(
        r"(?:^|(?<=[，,。！？；：:\s]))那个(?:[，,、]+\s*|\s*(?=关于|怎么|如何|什么|为什么|能不能|我们|我|你|大家|今天|其实|就是|现在|这里|话题|问题))",
        "",
        s,
    )
    s = re.sub(r"^(?:对|没错|是的)[，,、]\s*(?:对[，,、]\s*)?", "", s)
    # Collapse duplicate punctuation & leading commas left behind
    s = re.sub(r"([，,]){2,}", r"\1", s)
    s = re.sub(r"^[，,、；;\s]+", "", s)
    s = re.sub(r"\s+([，。！？,.!?])", r"\1", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


class ContentIRParser:
    """Intelligent parser turning raw text/markdown/threads/cards/transcripts/SRTs into ``CanonicalContentIR``."""

    MIN_SECTIONS: int = 3
    MAX_SECTIONS: int = 8

    def parse(
        self,
        title: str,
        raw_text: str,
        source_modality: Modality = Modality.ARTICLE_MARKDOWN,
        source_platform: PlatformId | None = None,
        tags: list[str] | None = None,
        source_assets: list[MediaAsset] | None = None,
        target_audience: str = "",
    ) -> CanonicalContentIR:
        """Parse arbitrary creator content into a normalized 3-8 section ``CanonicalContentIR``."""
        normalized_text = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        prelim_title = (title or "").strip().lstrip("#").strip()

        prep = self._preprocess_by_modality(
            text=normalized_text or prelim_title,
            prelim_title=prelim_title,
            source_modality=source_modality,
        )

        resolved_title = prelim_title or self._resolve_title(
            title="",
            raw_text=prep.cleaned_text or normalized_text,
            prebuilt_blocks=prep.prebuilt_blocks,
        )
        if not normalized_text:
            normalized_text = resolved_title
        cleaned_for_parse = prep.cleaned_text or normalized_text

        if prep.prebuilt_blocks:
            raw_blocks = prep.prebuilt_blocks
        else:
            raw_blocks = self._scan_heading_blocks(cleaned_for_parse, resolved_title)

        normalized_blocks = self._normalize_block_count(
            raw_blocks,
            resolved_title,
            source_modality=source_modality,
            harvested_tags=prep.harvested_tags,
        )

        copied_assets = [a.model_copy(deep=True) for a in source_assets] if source_assets else []
        section_asset_map = self._associate_source_assets(
            copied_assets,
            section_count=len(normalized_blocks),
        )

        sections = [
            self._build_content_section(
                block,
                index=idx,
                total=len(normalized_blocks),
                doc_title=resolved_title,
                section_asset=section_asset_map.get(idx),
            )
            for idx, block in enumerate(normalized_blocks)
        ]

        core_thesis = self._synthesize_core_thesis(resolved_title, cleaned_for_parse, sections)
        resolved_tags = self._extract_tags(
            resolved_title,
            normalized_text,
            explicit_tags=tags,
            harvested_tags=prep.harvested_tags,
        )
        resolved_audience = target_audience.strip() or self._infer_target_audience(cleaned_for_parse, resolved_tags)

        return CanonicalContentIR(
            title=resolved_title,
            core_thesis=core_thesis,
            raw_text=normalized_text,
            source_modality=source_modality,
            source_platform=source_platform,
            tags=resolved_tags,
            target_audience=resolved_audience,
            sections=sections,
            source_assets=copied_assets,
        )

    # ------------------------------------------------------------------
    # Modality-Specific Pre-Normalization & Mutual Conversion
    # ------------------------------------------------------------------

    def _preprocess_by_modality(
        self,
        text: str,
        prelim_title: str,
        source_modality: Modality,
    ) -> _PreprocessedInput:
        if not text:
            return _PreprocessedInput(cleaned_text="")

        if source_modality == Modality.MICRO_POST_THREAD:
            return self._preprocess_micro_post_thread(text)
        if source_modality == Modality.VISUAL_CARDS:
            return self._preprocess_visual_cards(text)
        if source_modality == Modality.AUDIO_PODCAST:
            return self._preprocess_audio_podcast(text)
        if source_modality in (Modality.VIDEO_SHORT, Modality.VIDEO_LANDSCAPE):
            return self._preprocess_video_script(text)
        if source_modality == Modality.RICH_HTML:
            return self._preprocess_rich_html(text)

        # Auto-detect obvious SRT subtitle files even when source_modality defaulted to ARTICLE_MARKDOWN
        if any(_SRT_TIMECODE_RE.match(ln) for ln in text.splitlines()[:12]):
            return self._preprocess_video_script(text)

        return _PreprocessedInput(cleaned_text=text)

    def _preprocess_micro_post_thread(self, text: str) -> _PreprocessedInput:
        without_code = _FENCED_BLOCK_RE.sub("", text)
        harvested = [m for m in _XHS_TOPIC_RE.findall(without_code) if len(m) >= 2]

        lines = text.splitlines()
        cleaned_lines: list[str] = []
        tweet_matches: list[tuple[int, int, str]] = []  # (line_idx, tweet_num, inline_body)

        for idx, raw_ln in enumerate(lines):
            ln = _TRAILING_HASHTAG_CLUSTER_RE.sub("", raw_ln).replace("🧵👇", "").replace("🧵", "").rstrip()
            m = _TWEET_NUMBER_LINE_RE.match(ln)
            if m:
                t_num = int(m.group("idx"))
                t_total_str = m.group("total")
                t_total = int(t_total_str) if t_total_str else 0
                if 0 <= t_num <= 25 and (t_total == 0 or t_num <= t_total <= 25):
                    tweet_matches.append((idx, t_num, (m.group("body") or "").strip()))
            cleaned_lines.append(ln)

        # Check monotonic numbered tweet thread starting at 0 or 1
        is_numbered_thread = (
            len(tweet_matches) >= 2
            and tweet_matches[0][1] in (0, 1)
            and all(tweet_matches[i][1] < tweet_matches[i + 1][1] for i in range(len(tweet_matches) - 1))
        )

        posts: list[str] = []
        if is_numbered_thread:
            spans = [m[0] for m in tweet_matches] + [len(cleaned_lines)]
            for idx_m, (line_pos, _tnum, first_body) in enumerate(tweet_matches):
                chunk_lines = ([first_body] if first_body else []) + cleaned_lines[line_pos + 1 : spans[idx_m + 1]]
                joined = "\n".join(x for x in chunk_lines if x.strip()).strip()
                if joined:
                    posts.append(joined)
        elif any(_THREAD_DIVIDER_RE.match(ln) for ln in cleaned_lines) and not any(
            _HEADING_RE.match(ln) for ln in cleaned_lines
        ):
            buf: list[str] = []
            for ln in cleaned_lines:
                if _THREAD_DIVIDER_RE.match(ln):
                    if any(x.strip() for x in buf):
                        posts.append("\n".join(buf).strip())
                    buf = []
                else:
                    buf.append(ln)
            if any(x.strip() for x in buf):
                posts.append("\n".join(buf).strip())

        if len(posts) >= 2:
            blocks: list[_RawBlock] = []
            for p_idx, post in enumerate(posts):
                if (
                    p_idx == len(posts) - 1
                    and len(blocks) >= 3
                    and re.match(r"^(?:TL;DR|Summary\s*&\s*Topics)\s*[:：]", post, re.IGNORECASE)
                ):
                    continue
                b_match = _BRACKET_LEAD_HEADING_RE.match(post)
                if b_match:
                    heading = b_match.group(1).strip()
                    rest = b_match.group(2).strip()
                    segs = [s.strip() for s in rest.split("|") if s.strip()]
                    body_lines = [f"- {s}" for s in segs] if len(segs) >= 2 else [rest]
                else:
                    heading = self._derive_heading_from_text(post, fallback=f"核心观点 {p_idx + 1}")
                    body_lines = post.splitlines()
                blocks.append(_RawBlock(heading=heading, lines=body_lines, is_intro=False))

            cleaned_joined = "\n\n".join("\n".join(b.lines) for b in blocks)
            return _PreprocessedInput(cleaned_text=cleaned_joined, prebuilt_blocks=blocks, harvested_tags=harvested)

        cleaned_single = "\n".join(ln for ln in cleaned_lines if ln.strip()).strip()
        return _PreprocessedInput(cleaned_text=cleaned_single, prebuilt_blocks=None, harvested_tags=harvested)

    def _preprocess_visual_cards(self, text: str) -> _PreprocessedInput:
        without_code = _FENCED_BLOCK_RE.sub("", text)
        harvested = [m for m in _XHS_TOPIC_RE.findall(without_code) if len(m) >= 2]

        filtered_lines: list[str] = []
        thesis_quote: str | None = None
        for raw_ln in text.splitlines():
            stripped = raw_ln.strip()
            if not stripped:
                filtered_lines.append("")
                continue
            without_topics = _XHS_TOPIC_RE.sub("", stripped).strip()
            # Drop pure hashtag-wall lines
            if not re.sub(r"[\s🏷️#｜|·,，、]+", "", without_topics):
                continue
            if _XHS_CTA_TAIL_RE.match(without_topics):
                continue
            cleaned_ln = _TRAILING_HASHTAG_CLUSTER_RE.sub("", stripped).strip()
            t_match = _XHS_THESIS_LINE_RE.match(cleaned_ln)
            if t_match:
                thesis_quote = t_match.group(1).strip()
                filtered_lines.append(f"> 核心观点：{thesis_quote}")
                continue
            filtered_lines.append(cleaned_ln)

        blocks: list[_RawBlock] = []
        current_card: _RawBlock | None = None
        intro_lines: list[str] = []

        for ln in filtered_lines:
            cm = _CARD_MARKER_RE.match(ln) if ln.strip() else None
            if cm:
                rest = (cm.group("rest") or "").strip()
                heading = ""
                body_first = ""
                if "：" in rest or ":" in rest:
                    parts = re.split(r"[:：]", rest, maxsplit=1)
                    if 2 <= len(parts[0].strip()) <= 26:
                        heading = parts[0].strip()
                        body_first = parts[1].strip()
                if not heading:
                    heading = self._derive_heading_from_text(rest, fallback=f"图卡要点 {len(blocks) + 1}")
                    body_first = rest

                if heading.lower() in {"封面", "cover"} and not thesis_quote and body_first:
                    intro_lines.append(f"> 核心观点：{body_first}")
                    continue

                if current_card and any(x.strip() for x in current_card.lines):
                    blocks.append(current_card)
                current_card = _RawBlock(
                    heading=self._clean_heading(heading),
                    lines=[body_first] if body_first else [],
                )
            else:
                if current_card is not None:
                    current_card.lines.append(ln)
                else:
                    intro_lines.append(ln)

        if current_card and any(x.strip() for x in current_card.lines):
            blocks.append(current_card)

        # Fallback: emoji-led paragraphs when no P1/图1/Card 1 markers exist
        if not blocks and not any(_HEADING_RE.match(ln) for ln in filtered_lines):
            paras = [p.strip() for p in "\n".join(filtered_lines).split("\n\n") if p.strip()]
            emoji_paras = [p for p in paras if not p.startswith(">") and _LEADING_EMOJI_LINE_RE.match(p)]
            if len(emoji_paras) >= 3:
                for idx, ep in enumerate(emoji_paras):
                    em = _LEADING_EMOJI_LINE_RE.match(ep)
                    body = em.group(2).strip() if em else ep
                    heading = self._derive_heading_from_text(body, fallback=f"核心要点 {idx + 1}")
                    blocks.append(_RawBlock(heading=heading, lines=[body]))

        cleaned_text = "\n".join(intro_lines + [""] + ["\n".join(b.lines) for b in blocks]).strip() if blocks else "\n".join(filtered_lines).strip()
        return _PreprocessedInput(
            cleaned_text=cleaned_text,
            prebuilt_blocks=blocks if blocks else None,
            harvested_tags=harvested,
        )

    def _preprocess_audio_podcast(self, text: str) -> _PreprocessedInput:
        raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        # Pre-count candidate speaker prefixes to recognize recurring custom host names safely
        prefix_counts: Counter[str] = Counter()
        for ln in raw_lines:
            no_ts = _PODCAST_TS_RE.sub("", ln).strip()
            sm = _SPEAKER_PREFIX_RE.match(no_ts)
            if sm:
                cand = sm.group("speaker").strip().lower()
                if cand not in _NON_SPEAKER_LABELS:
                    prefix_counts[cand] += 1

        turns: list[tuple[float | None, str, str, bool]] = []  # (ts_sec, speaker, cleaned_utt, is_role_speaker)
        thesis_lines: list[str] = []

        for ln in raw_lines:
            ts_sec: float | None = None
            ts_m = _PODCAST_TS_RE.match(ln)
            rest = ln
            if ts_m:
                hh = int(ts_m.group("hh") or 0)
                mm = int(ts_m.group("mm") or 0)
                ss = int(ts_m.group("ss") or 0)
                ts_sec = float(hh * 3600 + mm * 60 + ss)
                rest = ln[ts_m.end() :].strip()

            speaker = ""
            utterance = rest
            sm = _SPEAKER_PREFIX_RE.match(rest)
            if sm:
                cand_raw = sm.group("speaker").strip()
                cand_low = cand_raw.lower()
                is_known_role = bool(
                    re.match(
                        r"^(?:主播|嘉宾|搭档|主持人|听友|发言人|说话人|host|co-?host|guest|speaker|interviewer)",
                        cand_raw,
                        re.IGNORECASE,
                    )
                )
                if cand_low not in _NON_SPEAKER_LABELS and (is_known_role or prefix_counts[cand_low] >= 2):
                    speaker = cand_raw
                    utterance = sm.group("utterance").strip()

            cleaned_utt = _clean_spoken_fillers(utterance)
            if not cleaned_utt:
                continue

            # Filter pure greeting / sign-off fluff turns without topical content
            if len(cleaned_utt) <= 38 and re.search(r"(?:欢迎收听|欢迎回到本期|点击订阅|我们下期.*见)", cleaned_utt):
                continue

            insight_m = re.search(r"(?:核心洞察|核心判断|一句话总结)(?:，?那就是|是|在于)[:：]?\s*(.+)", cleaned_utt)
            if insight_m and len(insight_m.group(1).strip()) >= 8:
                thesis_lines.append(f"> 核心观点：{insight_m.group(1).strip()}")

            turns.append((ts_sec, speaker, cleaned_utt, bool(speaker)))

        if not turns:
            fallback_clean = _clean_spoken_fillers(text)
            return _PreprocessedInput(cleaned_text=fallback_clean or text)

        # Cluster turns into thematic blocks
        clusters: list[tuple[str, list[str]]] = []  # (heading_hint, utterances)
        cur_heading = ""
        cur_utts: list[str] = []
        prev_ts: float | None = None

        for ts_sec, _spk, utt, _has_spk in turns:
            trans_m = _PODCAST_TRANSITION_RE.search(utt)
            ts_gap = (ts_sec - prev_ts) if (ts_sec is not None and prev_ts is not None) else 0.0
            is_question_lead = utt.endswith(("？", "?")) and len(utt) <= 68 and len(cur_utts) >= 2

            if cur_utts and (trans_m or ts_gap >= 75.0 or is_question_lead):
                clusters.append((cur_heading, cur_utts))
                cur_heading = ""
                cur_utts = []

            if trans_m and not cur_heading:
                extracted_topic = (trans_m.group(1) or trans_m.group(2) or "").strip(" 「」“”\"'：:，,。！？?")
                if 2 <= len(extracted_topic) <= 24:
                    cur_heading = extracted_topic

            cur_utts.append(utt)
            if ts_sec is not None:
                prev_ts = ts_sec

        if cur_utts:
            clusters.append((cur_heading, cur_utts))

        # Re-balance if fewer than 3 clusters but >= 3 turns exist
        all_utts = [u for _h, utts in clusters for u in utts]
        if len(clusters) < self.MIN_SECTIONS and len(all_utts) >= self.MIN_SECTIONS:
            # Pair short framing questions with their answer turn where appropriate
            merged_units: list[str] = []
            idx = 0
            while idx < len(all_utts):
                cur = all_utts[idx]
                if (
                    cur.endswith(("？", "?"))
                    and len(cur) <= 56
                    and idx + 1 < len(all_utts)
                    and len(all_utts) - 1 >= self.MIN_SECTIONS
                ):
                    merged_units.append(f"{cur}\n{all_utts[idx + 1]}")
                    idx += 2
                else:
                    merged_units.append(cur)
                    idx += 1

            target = min(5, max(self.MIN_SECTIONS, len(merged_units)))
            buckets: list[list[str]] = [[] for _ in range(target)]
            for i, unit in enumerate(merged_units):
                b_idx = min(target - 1, (i * target) // len(merged_units))
                buckets[b_idx].append(unit)
            clusters = [("", [ln for u in b for ln in u.splitlines() if ln.strip()]) for b in buckets if b]

        blocks: list[_RawBlock] = []
        for c_idx, (h_hint, utts) in enumerate(clusters):
            # Prefer declarative statement turns over framing questions when deriving section heading
            declarative = [u for u in utts if not u.endswith(("？", "?"))] or utts
            heading = h_hint or self._derive_heading_from_text(
                "\n".join(declarative),
                fallback=f"对话核心议题 {c_idx + 1}",
            )
            prose_lines: list[str] = []
            for u in utts:
                if u.endswith(("？", "?")) and len(utts) > 1:
                    prose_lines.append(f"**核心追问**：{u}")
                else:
                    prose_lines.append(u)
            blocks.append(
                _RawBlock(
                    heading=self._clean_heading(heading),
                    lines=prose_lines,
                    narration_cues=list(declarative),
                )
            )

        cleaned_doc = "\n\n".join(thesis_lines + ["\n".join(b.lines) for b in blocks]).strip()
        return _PreprocessedInput(cleaned_text=cleaned_doc, prebuilt_blocks=blocks)

    def _preprocess_video_script(self, text: str) -> _PreprocessedInput:
        raw_lines = text.splitlines()
        has_timecodes = any(_SRT_TIMECODE_RE.match(ln.strip()) for ln in raw_lines)
        has_explicit_scenes = any(
            _SCENE_HEADING_RE.match(ln) or _STORYBOARD_MD_HEADING_RE.match(ln) or _HEADING_RE.match(ln)
            for ln in raw_lines
        )

        def _parse_tc(h_s: str | None, m_s: str, s_s: str, ms_s: str) -> float:
            hh = int(h_s or 0)
            mm = int(m_s)
            ss = int(s_s)
            ms = int(ms_s.ljust(3, "0")[:3])
            return hh * 3600.0 + mm * 60.0 + ss + ms / 1000.0

        # Branch A: SRT / VTT cue blocks (with or without [画面]/[口播] tags inside cues)
        if has_timecodes and not has_explicit_scenes:
            srt_cues: list[tuple[float, float, list[str]]] = []
            cur_start = 0.0
            cur_end = 0.0
            cur_lines: list[str] = []
            in_cue = False

            for idx, raw_ln in enumerate(raw_lines):
                stripped = raw_ln.strip()
                if not stripped:
                    if in_cue and cur_lines:
                        srt_cues.append((cur_start, cur_end, cur_lines))
                        cur_lines = []
                        in_cue = False
                    continue
                if stripped.upper().startswith("WEBVTT"):
                    continue
                # Skip pure integer sequence index immediately preceding an SRT timecode
                if stripped.isdigit() and idx + 1 < len(raw_lines) and _SRT_TIMECODE_RE.match(raw_lines[idx + 1].strip()):
                    if in_cue and cur_lines:
                        srt_cues.append((cur_start, cur_end, cur_lines))
                        cur_lines = []
                    in_cue = False
                    continue
                tc_m = _SRT_TIMECODE_RE.match(stripped)
                if tc_m:
                    if in_cue and cur_lines:
                        srt_cues.append((cur_start, cur_end, cur_lines))
                        cur_lines = []
                    cur_start = _parse_tc(tc_m.group("h1"), tc_m.group("m1"), tc_m.group("s1"), tc_m.group("ms1"))
                    cur_end = _parse_tc(tc_m.group("h2"), tc_m.group("m2"), tc_m.group("s2"), tc_m.group("ms2"))
                    in_cue = True
                    continue

                # Strip ASS / WebVTT inline formatting tags
                clean_sub = re.sub(r"\{\\[^}]+\}|</?[A-Za-z][^>]*>", "", stripped).strip()
                if clean_sub:
                    cur_lines.append(clean_sub)
                    in_cue = True

            if cur_lines:
                srt_cues.append((cur_start, cur_end, cur_lines))

            # If SRT has <= 8 cues and cues carry [画面]/[口播] or distinct sentences, keep 1 block per cue
            has_cues_markup = any(
                any(_VISUAL_CUE_RE.match(x) or _NARRATION_CUE_RE.match(x) for x in clines)
                for _s, _e, clines in srt_cues
            )
            grouped_cue_sets: list[tuple[float, list[str]]] = []
            if has_cues_markup or (self.MIN_SECTIONS <= len(srt_cues) <= self.MAX_SECTIONS):
                for s_t, e_t, clines in srt_cues:
                    grouped_cue_sets.append((max(3.0, e_t - s_t), clines))
            else:
                buf_lines: list[str] = []
                seg_start = srt_cues[0][0] if srt_cues else 0.0
                prev_end = seg_start
                for s_t, e_t, clines in srt_cues:
                    buf_chars = sum(len(x) for x in buf_lines)
                    if buf_lines and ((s_t - prev_end >= 1.8 and buf_chars >= 36) or buf_chars >= 140):
                        grouped_cue_sets.append((max(4.0, prev_end - seg_start), buf_lines))
                        buf_lines = []
                        seg_start = s_t
                    buf_lines.extend(clines)
                    prev_end = e_t
                if buf_lines:
                    grouped_cue_sets.append((max(4.0, prev_end - seg_start), buf_lines))

            blocks = [
                self._extract_video_cues_into_block(
                    heading_hint="",
                    raw_block_lines=clines,
                    fallback_heading=f"核心分镜 {i + 1}",
                    duration_hint=dur,
                )
                for i, (dur, clines) in enumerate(grouped_cue_sets)
            ]
            blocks = [b for b in blocks if b.lines or b.visual_cues or b.narration_cues]
            cleaned_all = "\n\n".join("\n".join(b.lines) for b in blocks).strip()
            return _PreprocessedInput(cleaned_text=cleaned_all, prebuilt_blocks=blocks if blocks else None)

        # Branch B: Explicit Storyboard / Scene Headings with [画面] / [口播] / [字幕]
        blocks_b: list[_RawBlock] = []
        cur_heading = ""
        cur_buf: list[str] = []
        thesis_notes: list[str] = []

        for idx, raw_ln in enumerate(raw_lines):
            stripped = raw_ln.strip()
            if not stripped:
                cur_buf.append("")
                continue
            if stripped.isdigit() and idx + 1 < len(raw_lines) and _SRT_TIMECODE_RE.match(raw_lines[idx + 1].strip()):
                continue
            if _SRT_TIMECODE_RE.match(stripped):
                continue
            if stripped.startswith(">"):
                thesis_notes.append(stripped)
                continue

            sb_m = _STORYBOARD_MD_HEADING_RE.match(stripped)
            sc_m = _SCENE_HEADING_RE.match(stripped)
            hd_m = _HEADING_RE.match(stripped)

            new_heading: str | None = None
            if sb_m:
                new_heading = sb_m.group(1).strip()
            elif sc_m:
                new_heading = sc_m.group(1).strip() or stripped.strip("[]【】")
            elif hd_m:
                if len(hd_m.group(1)) == 1 and not blocks_b and not any(x.strip() for x in cur_buf):
                    continue
                new_heading = hd_m.group(2).strip()

            if new_heading is not None:
                if any(x.strip() for x in cur_buf):
                    blk = self._extract_video_cues_into_block(
                        heading_hint=cur_heading,
                        raw_block_lines=cur_buf,
                        fallback_heading=f"核心分镜 {len(blocks_b) + 1}",
                    )
                    if blk.lines or blk.visual_cues or blk.narration_cues:
                        blocks_b.append(blk)
                cur_heading = new_heading
                cur_buf = []
            else:
                cur_buf.append(stripped)

        if any(x.strip() for x in cur_buf):
            blk = self._extract_video_cues_into_block(
                heading_hint=cur_heading,
                raw_block_lines=cur_buf,
                fallback_heading=f"核心分镜 {len(blocks_b) + 1}",
            )
            if blk.lines or blk.visual_cues or blk.narration_cues:
                blocks_b.append(blk)

        cleaned_b = "\n\n".join(thesis_notes + ["\n".join(b.lines) for b in blocks_b]).strip()
        return _PreprocessedInput(
            cleaned_text=cleaned_b or text,
            prebuilt_blocks=blocks_b if blocks_b else None,
        )

    def _extract_video_cues_into_block(
        self,
        heading_hint: str,
        raw_block_lines: list[str],
        fallback_heading: str,
        duration_hint: float | None = None,
    ) -> _RawBlock:
        visual_cues: list[str] = []
        narration_cues: list[str] = []
        prose_lines: list[str] = []

        for ln in raw_block_lines:
            s = ln.strip()
            if not s:
                continue
            vm = _VISUAL_CUE_RE.match(s)
            if vm:
                vc = vm.group(1).strip()
                if vc:
                    visual_cues.append(vc)
                continue
            nm = _NARRATION_CUE_RE.match(s)
            if nm:
                nc = _clean_spoken_fillers(nm.group(1).strip())
                if nc:
                    narration_cues.append(nc)
                    prose_lines.append(nc)
                continue
            sm = _SUBTITLE_CUE_RE.match(s)
            if sm:
                raw_sub = sm.group(1).strip()
                parts = [p.strip() for p in re.split(r"\s*[/｜|]\s*", raw_sub) if p.strip()]
                for pt in parts:
                    prose_lines.append(f"- {pt}")
                continue
            cleaned_line = _clean_spoken_fillers(s)
            if cleaned_line:
                prose_lines.append(cleaned_line)
                narration_cues.append(cleaned_line)

        if not prose_lines and visual_cues:
            prose_lines.append(visual_cues[0])

        heading = self._clean_heading(heading_hint) if heading_hint else ""
        if not heading:
            heading = self._derive_heading_from_text("\n".join(prose_lines), fallback=fallback_heading)

        return _RawBlock(
            heading=heading,
            lines=prose_lines,
            visual_cues=visual_cues,
            narration_cues=narration_cues,
            duration_hint=duration_hint,
        )

    def _preprocess_rich_html(self, text: str) -> _PreprocessedInput:
        s = re.sub(r"<(script|style|svg|iframe)\b[^>]*>.*?</\1\s*>", "", text, flags=re.IGNORECASE | re.DOTALL)
        s = re.sub(r"<h([1-4])\b[^>]*>(.*?)</h\1>", lambda m: f"\n\n{'#' * int(m.group(1))} {m.group(2)}\n\n", s, flags=re.IGNORECASE | re.DOTALL)
        s = re.sub(r"<li\b[^>]*>(.*?)</li>", r"\n- \1", s, flags=re.IGNORECASE | re.DOTALL)
        s = re.sub(r"<blockquote\b[^>]*>(.*?)</blockquote>", r"\n\n> \1\n\n", s, flags=re.IGNORECASE | re.DOTALL)
        s = re.sub(r"<br\s*/?>", "\n", s, flags=re.IGNORECASE)
        s = re.sub(r"</p\s*>", "\n\n", s, flags=re.IGNORECASE)
        # Preserve safe <a href="http..."> tags for downstream footnote extraction; strip other wrapper tags
        s = re.sub(r"</?(?!a\b|pre\b|code\b)[A-Za-z][A-Za-z0-9:-]*(?:\s+[^>]*)?>", "", s)
        s = html.unescape(s)
        s = re.sub(r"\n{3,}", "\n\n", s).strip()
        return _PreprocessedInput(cleaned_text=s)

    def _associate_source_assets(
        self,
        assets: list[MediaAsset],
        section_count: int,
    ) -> dict[int, MediaAsset]:
        """Bind user-supplied image ``MediaAsset``s to cover role and ``0..section_count-1`` indices."""
        img_assets = [a for a in assets if a.kind == "image"]
        if not img_assets or section_count <= 0:
            return {}

        section_map: dict[int, MediaAsset] = {}
        has_cover = any(a.metadata.get("role") == "cover" for a in img_assets)
        if not has_cover:
            img_assets[0].metadata["role"] = "cover"

        for a in img_assets:
            sec_idx = a.metadata.get("section_index")
            if isinstance(sec_idx, int) and 0 <= sec_idx < section_count and sec_idx not in section_map:
                section_map[sec_idx] = a

        if not section_map:
            if len(img_assets) >= section_count + 1:
                for idx in range(section_count):
                    img_assets[idx + 1].metadata["section_index"] = idx
                    section_map[idx] = img_assets[idx + 1]
            else:
                for idx, asset in enumerate(img_assets[:section_count]):
                    asset.metadata["section_index"] = idx
                    section_map[idx] = asset

        return section_map

    # ------------------------------------------------------------------
    # Title Resolution & Heading Block Scanning
    # ------------------------------------------------------------------

    def _resolve_title(
        self,
        title: str,
        raw_text: str,
        prebuilt_blocks: list[_RawBlock] | None = None,
    ) -> str:
        clean_title = (title or "").strip().lstrip("#").strip()
        if clean_title:
            return clean_title
        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.isdigit() or _SRT_TIMECODE_RE.match(stripped):
                continue
            m = _HEADING_RE.match(stripped)
            if m:
                return m.group(2).strip()
            plain = strip_markdown_to_plain(stripped)
            if plain and not plain.isdigit():
                return plain[:48]
        if prebuilt_blocks and prebuilt_blocks[0].heading:
            return prebuilt_blocks[0].heading[:48]
        return "Untitled Content"

    def _scan_heading_blocks(self, text: str, doc_title: str) -> list[_RawBlock]:
        """Split markdown/script into raw blocks while strictly respecting fenced code block char & length."""
        lines = text.splitlines()
        blocks: list[_RawBlock] = []
        current = _RawBlock(heading="导语与核心背景", lines=[], is_intro=True)
        in_fence = False
        fence_char = ""
        fence_min_len = 0

        for line in lines:
            fence_match = _FENCE_START_RE.match(line)
            if fence_match:
                marker = fence_match.group(1)
                info = fence_match.group(2)
                if not in_fence:
                    in_fence = True
                    fence_char = marker[0]
                    fence_min_len = len(marker)
                elif marker[0] == fence_char and len(marker) >= fence_min_len and not info:
                    in_fence = False
                    fence_char = ""
                    fence_min_len = 0
                current.lines.append(line)
                continue

            if in_fence:
                current.lines.append(line)
                continue

            heading_text: str | None = None
            h_match = _HEADING_RE.match(line)
            if h_match:
                level = len(h_match.group(1))
                candidate = h_match.group(2).strip()
                if level == 1 and not blocks and not any(x.strip() for x in current.lines):
                    if candidate.lower() == doc_title.lower():
                        continue
                heading_text = candidate
            else:
                scene_match = _SCENE_HEADING_RE.match(line)
                if scene_match:
                    tail = scene_match.group(1).strip()
                    heading_text = tail or line.strip().strip("[]【】")
                else:
                    num_match = _NUMBERED_HEADING_RE.match(line)
                    if num_match and len(line.strip()) <= 52:
                        heading_text = num_match.group(1).strip()

            if heading_text:
                if any(x.strip() for x in current.lines):
                    blocks.append(current)
                current = _RawBlock(heading=self._clean_heading(heading_text), lines=[], is_intro=False)
            else:
                current.lines.append(line)

        if any(x.strip() for x in current.lines):
            blocks.append(current)

        # Drop trivial 1-line intro if there are already >= 3 structured sections
        if (
            len(blocks) >= 4
            and blocks[0].is_intro
            and len(strip_markdown_to_plain("\n".join(blocks[0].lines))) < 55
        ):
            intro_lines = blocks[0].lines
            blocks = blocks[1:]
            blocks[0].lines = intro_lines + [""] + blocks[0].lines

        return blocks

    def _normalize_block_count(
        self,
        blocks: list[_RawBlock],
        doc_title: str,
        source_modality: Modality = Modality.ARTICLE_MARKDOWN,
        harvested_tags: list[str] | None = None,
    ) -> list[_RawBlock]:
        """Ensure block count falls strictly within [MIN_SECTIONS (3), MAX_SECTIONS (8)]."""
        has_cjk = bool(_CJK_CHAR_RE.search(doc_title)) or any(
            bool(_CJK_CHAR_RE.search("\n".join(b.lines))) for b in blocks
        )

        if not blocks:
            blocks = [_RawBlock(heading=doc_title, lines=[doc_title])]

        if len(blocks) < self.MIN_SECTIONS:
            total_plain = strip_markdown_to_plain("\n".join("\n".join(b.lines) for b in blocks))
            if source_modality == Modality.MICRO_POST_THREAD and len(blocks) == 1 and len(total_plain) <= 260:
                blocks = self._expand_micro_idea_blocks(
                    seed_text="\n".join(blocks[0].lines),
                    doc_title=doc_title,
                    has_cjk=has_cjk,
                    harvested_tags=harvested_tags or [],
                )
            else:
                blocks = self._expand_blocks(
                    blocks,
                    doc_title,
                    has_cjk=has_cjk,
                    harvested_tags=harvested_tags or [],
                )

        while len(blocks) > self.MAX_SECTIONS:
            best_idx = 0
            best_score = float("inf")
            for idx in range(len(blocks) - 1):
                len_a = len("\n".join(blocks[idx].lines))
                len_b = len("\n".join(blocks[idx + 1].lines))
                code_penalty = (
                    600
                    if ("```" in "\n".join(blocks[idx].lines) and "```" in "\n".join(blocks[idx + 1].lines))
                    else 0
                )
                score = len_a + len_b + code_penalty
                if score < best_score:
                    best_score = score
                    best_idx = idx
            first = blocks[best_idx]
            second = blocks[best_idx + 1]
            merged_heading = first.heading if not first.is_intro else second.heading
            merged_lines = first.lines + ["", f"### {second.heading}"] + second.lines
            merged_dur = (
                (first.duration_hint or 0.0) + (second.duration_hint or 0.0)
                if (first.duration_hint or second.duration_hint)
                else None
            )
            blocks = (
                blocks[:best_idx]
                + [
                    _RawBlock(
                        heading=merged_heading,
                        lines=merged_lines,
                        is_intro=False,
                        visual_cues=first.visual_cues + second.visual_cues,
                        narration_cues=first.narration_cues + second.narration_cues,
                        duration_hint=merged_dur,
                    )
                ]
                + blocks[best_idx + 2 :]
            )

        return blocks

    def _expand_micro_idea_blocks(
        self,
        seed_text: str,
        doc_title: str,
        has_cjk: bool,
        harvested_tags: list[str],
    ) -> list[_RawBlock]:
        """Deterministically expand a fleeting 1-2 sentence micro-post into 3 rich concept-grounded sections."""
        clean_seed = strip_markdown_to_plain(seed_text) or doc_title
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(clean_seed) if s.strip()]
        s1 = sentences[0] if sentences else clean_seed
        s2 = sentences[1] if len(sentences) >= 2 else ""

        # Extract user's own anchor concepts without inventing external facts/statistics
        quoted = re.findall(r"(?:「([^」]{2,18})」|“([^”]{2,18})”|\*\*([^*]{2,18})\*\*|`([^`]{2,18})`)", seed_text)
        anchors: list[str] = [next(g for g in tup if g) for tup in quoted if any(tup)]
        anchors.extend(harvested_tags)
        anchors.extend(self._extract_tags(doc_title, clean_seed, explicit_tags=None)[:4])

        dedup_anchors: list[str] = []
        seen_a: set[str] = set()
        for a in anchors:
            ca = a.strip().lstrip("#").strip()
            if ca and ca.lower() not in seen_a:
                seen_a.add(ca.lower())
                dedup_anchors.append(ca)

        c1 = dedup_anchors[0] if dedup_anchors else doc_title[:16]
        c2 = dedup_anchors[1] if len(dedup_anchors) >= 2 else (doc_title[:16] if c1 != doc_title[:16] else "结构化复利")
        c_list = "、".join(dedup_anchors[:3]) if has_cjk else ", ".join(dedup_anchors[:3])
        if not c_list:
            c_list = doc_title

        if has_cjk:
            contrast_m = re.search(
                r"(?:不是|并非|与其|不该是)\s*([^，,。；;]{2,36})[，,；;]\s*(?:而是|不如|关键在于|核心是)\s*([^。！？!\n]{2,56})",
                clean_seed,
            )
            anti_pat = contrast_m.group(1).strip() if contrast_m else "碎片化手工搬运与重复排版"
            core_shift = contrast_m.group(2).strip() if contrast_m else (s2 or s1)

            b1_lines = [
                clean_seed,
                f"围绕「{doc_title}」，创作者最容易陷入的误区是停留在{anti_pat}，导致表达精力被低效环节稀释。",
                f"- 核心命题：{s1}",
                f"- 关键张力：告别{anti_pat}，转向围绕「{c1}」的系统化表达",
                f"- 关注焦点：打通 {c_list} 之间的上下文衔接",
            ]
            b2_lines = [
                f"要让「{c1}」真正发挥杠杆效应，核心在于将原始灵感解耦为可复用的结构化语义模块：{core_shift}。",
                f"当核心论点、关键论据与表达载体分离后，同一份思想内核即可自然适配长文、图卡、播客与视频。",
                f"- 机制支点一：先提炼围绕「{c1}」的一句话核心主旨与边界条件",
                f"- 机制支点二：拆解「{c2}」对应的关键推理链条与支撑要点",
                f"- 机制支点三：针对不同受众语境保留核心语义并重塑叙事节奏",
            ]
            b3_lines = [
                f"在日常创作实践中，围绕「{doc_title}」不需要一次性堆砌复杂流程，而应从最小闭环切入持续迭代。",
                f"每次捕获高价值想法后，依次完成结构化拆解、多模态编译与读者反馈复盘，逐步沉淀长期内容资产。",
                f"- 第一步（捕获与定调）：记录「{c1}」原始洞察并明确目标读者痛点",
                f"- 第二步（多模态编译）：将结构化章节同步映射至图文、音频与视频脚本",
                f"- 第三步（复盘与迭代）：结合各平台真实互动反馈持续打磨「{c2}」",
            ]
            return [
                _RawBlock(heading=f"核心命题：重新审视{c1}"[:32], lines=b1_lines),
                _RawBlock(heading=f"关键机制：{c1}的结构拆解"[:32], lines=b2_lines),
                _RawBlock(heading=f"落地路径：构建{c1}实践闭环"[:32], lines=b3_lines),
            ]

        b1_en = [
            clean_seed,
            f"When exploring {doc_title}, teams often lose momentum to fragmented manual rewrites instead of focusing on {c1}.",
            f"- Core premise: {s1}",
            f"- Primary shift: move from ad-hoc copy-pasting to structured {c1} workflows",
            f"- Scope anchors: align {c_list} around a single source of truth",
        ]
        b2_en = [
            f"At the structural level, {s2 or s1} works by decoupling core semantic intent from platform-specific formatting.",
            f"Once ideas are organized into modular sections, {c1} and {c2} translate cleanly across articles, visual cards, audio, and video.",
            f"- Anchor thesis and clear boundary conditions around {c1}",
            f"- Decompose {c2} into verifiable building blocks and concise takeaways",
            f"- Adapt pacing and presentation density per target medium",
        ]
        b3_en = [
            f"To operationalize {doc_title}, start with a lightweight repeatable loop rather than heavyweight tooling.",
            f"Capture the initial spark, compile structured multi-modal assets, and refine {c1} using real audience feedback.",
            f"- Step 1 (Capture): distill raw insight on {c1} into a crisp thesis",
            f"- Step 2 (Compile): map structured sections into platform-native formats",
            f"- Step 3 (Iterate): review engagement signals around {c2} and compound",
        ]
        return [
            _RawBlock(heading=f"Core Premise: Rethinking {c1}"[:42], lines=b1_en),
            _RawBlock(heading=f"Structural Mechanics of {c1}"[:42], lines=b2_en),
            _RawBlock(heading=f"Actionable Workflow for {c1}"[:42], lines=b3_en),
        ]

    def _expand_blocks(
        self,
        blocks: list[_RawBlock],
        doc_title: str,
        has_cjk: bool,
        harvested_tags: list[str] | None = None,
    ) -> list[_RawBlock]:
        """Decompose unstructured paragraphs, bullet lists, or short notes into 3-6 semantic blocks."""
        units: list[str] = []
        for b in blocks:
            units.extend(self._split_into_atomic_paragraphs("\n".join(b.lines)))

        units = [u.strip() for u in units if u.strip()]

        if len(units) < self.MIN_SECTIONS:
            fine_units: list[str] = []
            for u in units:
                if u.startswith(("```", "~~~")):
                    fine_units.append(u)
                    continue
                bullet_lines = [ln.strip() for ln in u.splitlines() if ln.strip()]
                if len(bullet_lines) >= 3 and all(_BULLET_RE.match(ln) for ln in bullet_lines):
                    fine_units.extend(bullet_lines)
                else:
                    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(u) if s.strip()]
                    fine_units.extend(sentences if len(sentences) > 1 else [u])
            units = fine_units

        default_headings = (
            ["核心背景与问题定义", "关键机制与深度拆解", "实践路径与落地建议", "延伸思考与总结"]
            if has_cjk
            else ["Context & Problem Framing", "Core Architecture & Mechanics", "Actionable Implementation", "Key Takeaways"]
        )

        # Pad ultra-short input (e.g. 1-2 sentences) with rich concept-grounded blocks
        if len(units) < self.MIN_SECTIONS:
            return self._expand_micro_idea_blocks(
                seed_text="\n".join(units) or doc_title,
                doc_title=doc_title,
                has_cjk=has_cjk,
                harvested_tags=harvested_tags or [],
            )

        target_count = min(5, max(self.MIN_SECTIONS, (len(units) + 1) // 2))
        target_count = min(target_count, len(units))

        if len(blocks) == 2 and not blocks[0].is_intro:
            idx_to_split = 0 if len("\n".join(blocks[0].lines)) >= len("\n".join(blocks[1].lines)) else 1
            target_paras = self._split_into_atomic_paragraphs("\n".join(blocks[idx_to_split].lines))
            if len(target_paras) >= 2:
                mid = max(1, len(target_paras) // 2)
                part_a = _RawBlock(
                    heading=blocks[idx_to_split].heading,
                    lines=target_paras[:mid],
                    visual_cues=blocks[idx_to_split].visual_cues,
                    narration_cues=blocks[idx_to_split].narration_cues[:mid],
                )
                part_b_heading = self._derive_heading_from_text(
                    "\n".join(target_paras[mid:]),
                    fallback=default_headings[2],
                )
                part_b = _RawBlock(
                    heading=part_b_heading,
                    lines=target_paras[mid:],
                    visual_cues=blocks[idx_to_split].visual_cues,
                    narration_cues=blocks[idx_to_split].narration_cues[mid:],
                )
                if idx_to_split == 0:
                    return [part_a, part_b, blocks[1]]
                return [blocks[0], part_a, part_b]

        buckets: list[list[str]] = [[] for _ in range(target_count)]
        for i, unit in enumerate(units):
            bucket_idx = min(target_count - 1, (i * target_count) // len(units))
            buckets[bucket_idx].append(unit)

        result: list[_RawBlock] = []
        for idx, bucket in enumerate(buckets):
            joined = "\n\n".join(bucket)
            fallback_h = default_headings[min(idx, len(default_headings) - 1)]
            heading = self._derive_heading_from_text(joined, fallback=fallback_h)
            result.append(_RawBlock(heading=heading, lines=joined.splitlines()))
        return result

    def _split_into_atomic_paragraphs(self, text: str) -> list[str]:
        """Split text on blank lines without breaking inside fenced code blocks."""
        paragraphs: list[str] = []
        buf: list[str] = []
        in_fence = False
        fence_char = ""
        fence_min_len = 0

        for line in text.splitlines():
            m = _FENCE_START_RE.match(line)
            if m:
                marker = m.group(1)
                info = m.group(2)
                if not in_fence:
                    in_fence = True
                    fence_char = marker[0]
                    fence_min_len = len(marker)
                elif marker[0] == fence_char and len(marker) >= fence_min_len and not info:
                    in_fence = False
                    fence_char = ""
                    fence_min_len = 0
                buf.append(line)
                continue

            if not in_fence and not line.strip():
                if buf:
                    paragraphs.append("\n".join(buf).strip())
                    buf = []
            else:
                buf.append(line)

        if buf:
            paragraphs.append("\n".join(buf).strip())
        return [p for p in paragraphs if p]

    def _build_content_section(
        self,
        block: _RawBlock,
        index: int,
        total: int,
        doc_title: str,
        section_asset: MediaAsset | None = None,
    ) -> ContentSection:
        body_markdown = "\n".join(block.lines).strip()
        heading = self._clean_heading(block.heading) or f"核心章节 {index + 1}"

        code_matches = _FENCED_BLOCK_RE.findall(body_markdown)
        code_snippet: str | None = None
        if code_matches:
            snippets = [code_body.strip() for _fence, _lang, code_body in code_matches if code_body.strip()]
            if snippets:
                code_snippet = "\n\n".join(snippets)

        key_points = self._extract_key_points(body_markdown, heading)
        spoken_override = (
            " ".join(strip_markdown_to_plain(c) for c in block.narration_cues if c.strip())
            if block.narration_cues
            else ""
        )
        narration_text = self._build_narration_text(
            heading=heading,
            body_markdown=spoken_override or body_markdown,
            key_points=key_points,
            has_code=code_snippet is not None,
            index=index,
            total=total,
        )
        estimated_seconds = (
            round(max(4.0, block.duration_hint), 1)
            if block.duration_hint
            else estimate_speaking_seconds(narration_text)
        )

        if block.visual_cues:
            joined_visual = "; ".join(block.visual_cues)
            visual_prompt = f"{joined_visual} — Editorial visual scene for '{doc_title}' ({heading})."
        else:
            visual_prompt = self._build_visual_prompt(
                doc_title,
                heading,
                key_points,
                has_code=code_snippet is not None,
            )

        if section_asset is not None and section_asset.caption.strip():
            visual_prompt = f"Reference visual ({section_asset.caption.strip()}): {visual_prompt}"

        return ContentSection(
            heading=heading,
            key_points=key_points,
            body_markdown=body_markdown,
            code_snippet=code_snippet,
            visual_prompt=visual_prompt,
            narration_text=narration_text,
            estimated_seconds=estimated_seconds,
        )

    def _extract_key_points(self, body_markdown: str, heading: str) -> list[str]:
        """Extract 2-4 crisp bullet takeaways from bullets, bold callouts, or salient sentences."""
        without_code = _FENCED_BLOCK_RE.sub("", body_markdown)
        points: list[str] = []

        for line in without_code.splitlines():
            m = _BULLET_RE.match(line)
            if m:
                cleaned = strip_markdown_to_plain(m.group(1))
                if len(cleaned) >= 4:
                    points.append(self._clamp_point(cleaned))

        if len(points) < 2:
            plain = strip_markdown_to_plain(without_code)
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[。！？；\n])\s*|(?<!\d)\.(?!\d)\s+|(?<=[!?])\s+", plain)
                if len(s.strip()) >= 6
            ]
            for sent in sentences:
                clamped = self._clamp_point(sent)
                if clamped not in points:
                    points.append(clamped)
                if len(points) >= 4:
                    break

        if not points:
            points.append(self._clamp_point(heading))

        return points[:4]

    def _build_narration_text(
        self,
        heading: str,
        body_markdown: str,
        key_points: list[str],
        has_code: bool,
        index: int,
        total: int,
    ) -> str:
        """Transform markdown prose into natural spoken narration suitable for TTS & subtitles."""
        plain = strip_markdown_to_plain(body_markdown)
        has_cjk = bool(_CJK_CHAR_RE.search(heading + plain))

        if not plain:
            plain = "；".join(key_points) if has_cjk else ". ".join(key_points)

        sentences = [s.strip() for s in re.split(r"\n+", plain) if s.strip()]
        spoken_core = " ".join(sentences)
        if len(spoken_core) > 260:
            clauses = re.split(r"(?<=[。！？])\s*|(?<!\d)\.(?!\d)\s+|(?<=[!?])\s+", spoken_core)
            kept: list[str] = []
            acc = 0
            for cl in clauses:
                if not cl:
                    continue
                if acc + len(cl) > 240 and kept:
                    break
                kept.append(cl)
                acc += len(cl)
            spoken_core = "".join(kept) if has_cjk else " ".join(kept)

        if has_cjk:
            prefix = "首先，" if index == 0 else ("最后，" if index == total - 1 else "接下来，")
            narration = f"{prefix}我们来看「{heading}」。{spoken_core}"
            if has_code:
                narration += " 这里我们还整理了可直接复用的核心代码实现。"
        else:
            prefix = "First, " if index == 0 else ("Finally, " if index == total - 1 else "Next, ")
            narration = f"{prefix}let's explore {heading}. {spoken_core}"
            if has_code:
                narration += " We also include a clean code implementation to illustrate this step."

        return re.sub(r"\s+", " ", narration).strip()

    def _build_visual_prompt(
        self,
        doc_title: str,
        heading: str,
        key_points: list[str],
        has_code: bool,
    ) -> str:
        focus = key_points[0] if key_points else heading
        style = (
            "modern dark architectural diagram with glowing subtle amber & cyan accents, isometric developer studio"
            if has_code
            else "minimalist editorial illustration, warm cream & terracotta palette, clean geometric lighting, depth of field"
        )
        return (
            f"Editorial visual concept for '{doc_title}' — Section '{heading}': {focus}. "
            f"Style: {style}, crisp composition, 16:9 high aesthetic."
        )

    def _synthesize_core_thesis(
        self,
        title: str,
        cleaned_text: str,
        sections: list[ContentSection],
    ) -> str:
        """Extract or synthesize a punchy 1-2 sentence core thesis from cleaned content."""
        without_code = _FENCED_BLOCK_RE.sub("", cleaned_text)

        for line in without_code.splitlines():
            stripped = line.strip()
            if stripped.startswith(">"):
                quote = strip_markdown_to_plain(stripped.lstrip(">").strip())
                quote = re.sub(
                    r"^(?:核心观点|核心结论|一句话总结|核心洞察|TL;DR|Key\s*Takeaway|Core\s*Thesis)\s*[:：]\s*",
                    "",
                    quote,
                    flags=re.IGNORECASE,
                ).strip()
                if 8 <= len(quote) <= 180:
                    return quote

        thesis_markers = re.compile(
            r"(?:核心观点|核心结论|一句话总结|核心洞察|TL;DR|Key\s*Takeaway|Core\s*Thesis)[:：]\s*(.+)",
            re.IGNORECASE,
        )
        for line in without_code.splitlines():
            m = thesis_markers.search(line)
            if m:
                candidate = strip_markdown_to_plain(m.group(1))
                if len(candidate) >= 8:
                    return candidate[:180]

        first_points = [s.key_points[0] for s in sections[:2] if s.key_points]
        if first_points:
            combined = "；".join(first_points) if _CJK_CHAR_RE.search(title) else " ".join(first_points)
            return combined[:160]

        return title

    def _extract_tags(
        self,
        title: str,
        raw_text: str,
        explicit_tags: list[str] | None,
        harvested_tags: list[str] | None = None,
    ) -> list[str]:
        if explicit_tags:
            cleaned = [t.strip().lstrip("#").strip() for t in explicit_tags if t and t.strip().lstrip("#").strip()]
            if cleaned:
                return list(dict.fromkeys(cleaned))[:8]

        candidates: list[str] = list(harvested_tags or [])

        without_code = _FENCED_BLOCK_RE.sub("", raw_text)
        for match in _HASHTAG_RE.findall(without_code):
            if len(match) >= 2:
                candidates.append(match)

        for _fence, lang, _code in _FENCED_BLOCK_RE.findall(raw_text):
            clean_lang = lang.strip().lower()
            if clean_lang and clean_lang not in {"text", "plaintext", "txt", "bash", "sh"}:
                candidates.append(clean_lang.capitalize() if len(clean_lang) > 3 else clean_lang.upper())

        full_haystack = f"{title}\n{without_code}"
        lower_haystack = full_haystack.lower()
        for kw in _TECH_KEYWORDS:
            clean_kw = kw.strip()
            if clean_kw.lower() in lower_haystack:
                candidates.append(clean_kw)

        for bold in re.findall(r"\*\*([^*]{2,16})\*\*", without_code):
            token = bold.strip(" ：:，,。.!！？?")
            if 2 <= len(token) <= 14 and token not in _STOPWORDS_ZH and token.lower() not in _STOPWORDS_EN:
                candidates.append(token)

        en_tokens = [
            w for w in _LATIN_WORD_RE.findall(full_haystack)
            if len(w) >= 3 and w.lower() not in _STOPWORDS_EN and not w.isdigit()
        ]
        for word, _cnt in Counter(en_tokens).most_common(6):
            candidates.append(word)

        cjk_phrases = [
            seg for seg in re.findall(r"[\u4e00-\u9fff]{2,6}", title)
            if seg not in _STOPWORDS_ZH
        ]
        candidates.extend(cjk_phrases[:4])

        seen: set[str] = set()
        unique_tags: list[str] = []
        for item in candidates:
            norm = item.strip().lstrip("#").strip()
            if not norm or len(norm) < 2:
                continue
            key = norm.lower()
            if key not in seen:
                seen.add(key)
                unique_tags.append(norm)
            if len(unique_tags) >= 8:
                break

        if not unique_tags:
            unique_tags = ["内容创作", "知识分享"] if _CJK_CHAR_RE.search(title) else ["ContentStrategy", "Insights"]

        return unique_tags

    def _infer_target_audience(self, raw_text: str, tags: list[str]) -> str:
        has_code = bool(_FENCED_BLOCK_RE.search(raw_text))
        has_cjk = bool(_CJK_CHAR_RE.search(raw_text))
        if has_code:
            return "技术开发者、架构师与AI工程实践者" if has_cjk else "Software engineers, architects, and AI builders"
        tag_str = "、".join(tags[:3])
        return f"关注{tag_str}的创作者与深度读者" if has_cjk else f"Creators and practitioners interested in {', '.join(tags[:3])}"

    @staticmethod
    def _clean_heading(heading: str) -> str:
        cleaned = re.sub(r"^\s*#{1,6}\s*", "", heading or "").strip()
        cleaned = re.sub(r"^\[\d{1,2}:\d{2}\]\s*", "", cleaned)
        cleaned = re.sub(r"(?:（约\s*\d+s）|\(\s*~\d+s\s*\))\s*$", "", cleaned)
        cleaned = strip_markdown_to_plain(cleaned)
        return cleaned.strip(" ：:-—")[:56]

    @staticmethod
    def _clamp_point(text: str, max_len: int = 88) -> str:
        t = re.sub(r"\s+", " ", text).strip()
        if len(t) <= max_len:
            return t
        return t[: max_len - 1].rstrip("，,、 ") + "…"

    def _derive_heading_from_text(self, text: str, fallback: str) -> str:
        plain = strip_markdown_to_plain(text)
        if not plain:
            return fallback
        first_line = plain.splitlines()[0].strip()
        first_clause = re.split(r"[。！？\n；;：:]|(?<!\d)\.(?!\d)|[!?]", first_line)[0].strip()
        if 4 <= len(first_clause) <= 28:
            return first_clause
        if len(first_clause) > 28:
            return first_clause[:26].rstrip("，,、 ") + "…"
        return fallback


def parse_content_ir(
    title: str,
    raw_text: str,
    source_modality: Modality = Modality.ARTICLE_MARKDOWN,
    source_platform: PlatformId | None = None,
    tags: list[str] | None = None,
    source_assets: list[MediaAsset] | None = None,
) -> CanonicalContentIR:
    """Functional convenience wrapper around ``ContentIRParser().parse(...)``."""
    return ContentIRParser().parse(
        title=title,
        raw_text=raw_text,
        source_modality=source_modality,
        source_platform=source_platform,
        tags=tags,
        source_assets=source_assets,
    )
