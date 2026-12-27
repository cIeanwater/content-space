"""Canonical Content Intermediate Representation (Content IR) semantic parser.

Decomposes arbitrary Markdown articles, plain text essays, bullet notes, or video scripts
into 3-8 structured semantic ``ContentSection`` blocks with extracted code snippets,
key takeaways, visual generation prompts, conversational narration, and speaking-time estimates.
"""

from __future__ import annotations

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
    r"^\s*(?:\[(?:Scene|场景|章节|Part)\s*\d+[^\]]*\]|【(?:场景|章节|看点|Part)\s*\d*[^】]*】)\s*(.*)$",
    re.IGNORECASE,
)
_NUMBERED_HEADING_RE = re.compile(
    r"^\s*(?:[一二三四五六七八九十]+[、.．]|(?:Part|Chapter|Section)\s+\d+[:：.\s])\s*(.{2,48})$",
    re.IGNORECASE,
)
_FENCE_START_RE = re.compile(r"^\s*(`{3,}|~{3,})([\w.+-]*)\s*$")
_FENCED_BLOCK_RE = re.compile(r"(?:`{3,}|~{3,})([\w.+-]*)\n(.*?)(?:`{3,}|~{3,})", re.DOTALL)
_BULLET_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)、])\s+(.+)$")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_RAW_URL_RE = re.compile(r"https?://[^\s<>)\]]+")
_HASHTAG_RE = re.compile(r"(?:^|\s)#([\w\u4e00-\u9fff][\w\u4e00-\u9fff-]{1,20})")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-_'][A-Za-z0-9]+)*")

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
    "AI", "Workflow", "Prompt", " Multimodal", "API", "SDK", "架构", "大模型",
    "多模态", "智能体", "工作流", "自动化", "内容创作", "跨平台", "知识工程",
]


@dataclass
class _RawBlock:
    heading: str
    lines: list[str] = field(default_factory=list)
    is_intro: bool = False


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
    """Strip Markdown syntax, raw URLs, and code fences into clean readable prose."""
    if not text:
        return ""
    out = _FENCED_BLOCK_RE.sub("", text)
    out = _MD_LINK_RE.sub(r"\1", out)
    out = _RAW_URL_RE.sub("", out)
    out = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", out)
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


class ContentIRParser:
    """Intelligent parser turning raw text/markdown/scripts into ``CanonicalContentIR``."""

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
        resolved_title = self._resolve_title(title, normalized_text)
        if not normalized_text:
            normalized_text = resolved_title

        raw_blocks = self._scan_heading_blocks(normalized_text, resolved_title)
        normalized_blocks = self._normalize_block_count(raw_blocks, resolved_title)

        sections = [
            self._build_content_section(block, index=idx, total=len(normalized_blocks), doc_title=resolved_title)
            for idx, block in enumerate(normalized_blocks)
        ]

        core_thesis = self._synthesize_core_thesis(resolved_title, normalized_text, sections)
        resolved_tags = self._extract_tags(resolved_title, normalized_text, tags)
        resolved_audience = target_audience.strip() or self._infer_target_audience(normalized_text, resolved_tags)

        return CanonicalContentIR(
            title=resolved_title,
            core_thesis=core_thesis,
            raw_text=normalized_text,
            source_modality=source_modality,
            source_platform=source_platform,
            tags=resolved_tags,
            target_audience=resolved_audience,
            sections=sections,
            source_assets=list(source_assets) if source_assets else [],
        )

    def _resolve_title(self, title: str, raw_text: str) -> str:
        clean_title = (title or "").strip().lstrip("#").strip()
        if clean_title:
            return clean_title
        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            m = _HEADING_RE.match(stripped)
            if m:
                return m.group(2).strip()
            plain = strip_markdown_to_plain(stripped)
            if plain:
                return plain[:48]
        return "Untitled Content"

    def _scan_heading_blocks(self, text: str, doc_title: str) -> list[_RawBlock]:
        """Split markdown/script into raw blocks while strictly respecting fenced code blocks."""
        lines = text.splitlines()
        blocks: list[_RawBlock] = []
        current = _RawBlock(heading="导语与核心背景", lines=[], is_intro=True)
        in_fence = False
        fence_marker = ""

        for line in lines:
            fence_match = _FENCE_START_RE.match(line)
            if fence_match:
                marker_char = fence_match.group(1)[0]
                if not in_fence:
                    in_fence = True
                    fence_marker = marker_char
                elif marker_char == fence_marker and line.strip().startswith(fence_marker * 3):
                    in_fence = False
                    fence_marker = ""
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
                # Skip top H1 if it merely repeats the document title at the very beginning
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

    def _normalize_block_count(self, blocks: list[_RawBlock], doc_title: str) -> list[_RawBlock]:
        """Ensure block count falls strictly within [MIN_SECTIONS (3), MAX_SECTIONS (8)]."""
        has_cjk = bool(_CJK_CHAR_RE.search(doc_title)) or any(
            bool(_CJK_CHAR_RE.search("\n".join(b.lines))) for b in blocks
        )

        if not blocks:
            blocks = [_RawBlock(heading=doc_title, lines=[doc_title])]

        # Expand if fewer than 3 sections
        if len(blocks) < self.MIN_SECTIONS:
            expanded = self._expand_blocks(blocks, doc_title, has_cjk=has_cjk)
            blocks = expanded

        # Merge smallest adjacent pairs if greater than 8 sections
        while len(blocks) > self.MAX_SECTIONS:
            best_idx = 0
            best_score = float("inf")
            for idx in range(len(blocks) - 1):
                len_a = len("\n".join(blocks[idx].lines))
                len_b = len("\n".join(blocks[idx + 1].lines))
                # Slight penalty against merging two blocks that both carry code fences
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
            blocks = (
                blocks[:best_idx]
                + [_RawBlock(heading=merged_heading, lines=merged_lines, is_intro=False)]
                + blocks[best_idx + 2 :]
            )

        return blocks

    def _expand_blocks(self, blocks: list[_RawBlock], doc_title: str, has_cjk: bool) -> list[_RawBlock]:
        """Decompose unstructured paragraphs, bullet lists, or short notes into 3-6 semantic blocks."""
        # Collect paragraph units while keeping fenced code blocks intact as atomic units
        units: list[str] = []
        for b in blocks:
            units.extend(self._split_into_atomic_paragraphs("\n".join(b.lines)))

        units = [u.strip() for u in units if u.strip()]

        # If only 1-2 paragraphs exist, split sentences/bullets to reach at least 3 units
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
                    sentences = [
                        s.strip()
                        for s in re.split(r"(?<=[。！？.!?；;])\s*", u)
                        if s.strip()
                    ]
                    fine_units.extend(sentences if len(sentences) > 1 else [u])
            units = fine_units

        default_headings = (
            ["核心背景与问题定义", "关键机制与深度拆解", "实践路径与落地建议", "延伸思考与总结"]
            if has_cjk
            else ["Context & Problem Framing", "Core Architecture & Mechanics", "Actionable Implementation", "Key Takeaways"]
        )

        # Pad if ultra-short input (e.g. single sentence)
        if len(units) < self.MIN_SECTIONS:
            seed = strip_markdown_to_plain(" ".join(units)) or doc_title
            if has_cjk:
                padded = [
                    units[0] if len(units) >= 1 else f"围绕「{doc_title}」，核心痛点在于打破信息孤岛与低效重复劳动。",
                    units[1] if len(units) >= 2 else f"深入拆解来看，{seed}",
                    f"落地建议：围绕「{doc_title}」建立标准化流程与持续反馈闭环。",
                ]
            else:
                padded = [
                    units[0] if len(units) >= 1 else f"Understanding why {doc_title} matters in modern workflows.",
                    units[1] if len(units) >= 2 else f"Core mechanism: {seed}",
                    f"Practical takeaway: apply {doc_title} incrementally with clear metrics.",
                ]
            return [
                _RawBlock(heading=default_headings[i], lines=[padded[i]])
                for i in range(self.MIN_SECTIONS)
            ]

        # Group units into target_count buckets (between 3 and 5)
        target_count = min(5, max(self.MIN_SECTIONS, (len(units) + 1) // 2))
        target_count = min(target_count, len(units))

        # If original blocks already had meaningful headings, preserve them where possible
        if len(blocks) == 2 and not blocks[0].is_intro:
            # Split the larger block into two
            idx_to_split = 0 if len("\n".join(blocks[0].lines)) >= len("\n".join(blocks[1].lines)) else 1
            target_paras = self._split_into_atomic_paragraphs("\n".join(blocks[idx_to_split].lines))
            if len(target_paras) >= 2:
                mid = max(1, len(target_paras) // 2)
                part_a = _RawBlock(heading=blocks[idx_to_split].heading, lines=target_paras[:mid])
                part_b_heading = self._derive_heading_from_text(
                    "\n".join(target_paras[mid:]),
                    fallback=default_headings[2],
                )
                part_b = _RawBlock(heading=part_b_heading, lines=target_paras[mid:])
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

        for line in text.splitlines():
            m = _FENCE_START_RE.match(line)
            if m:
                ch = m.group(1)[0]
                if not in_fence:
                    in_fence = True
                    fence_char = ch
                elif ch == fence_char:
                    in_fence = False
                    fence_char = ""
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
    ) -> ContentSection:
        body_markdown = "\n".join(block.lines).strip()
        heading = self._clean_heading(block.heading) or f"核心章节 {index + 1}"

        # Extract fenced code snippets if any
        code_matches = _FENCED_BLOCK_RE.findall(body_markdown)
        code_snippet: str | None = None
        if code_matches:
            snippets = [code_body.strip() for _lang, code_body in code_matches if code_body.strip()]
            if snippets:
                code_snippet = "\n\n".join(snippets)

        key_points = self._extract_key_points(body_markdown, heading)
        narration_text = self._build_narration_text(
            heading=heading,
            body_markdown=body_markdown,
            key_points=key_points,
            has_code=code_snippet is not None,
            index=index,
            total=total,
        )
        estimated_seconds = estimate_speaking_seconds(narration_text)
        visual_prompt = self._build_visual_prompt(doc_title, heading, key_points, has_code=code_snippet is not None)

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
            # Look for bold lead-ins or salient sentences
            plain = strip_markdown_to_plain(without_code)
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[。！？.!?；;\n])\s*", plain)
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

        # Keep spoken narration concise, fluid, and free of awkward symbols
        sentences = [s.strip() for s in re.split(r"\n+", plain) if s.strip()]
        spoken_core = " ".join(sentences)
        if len(spoken_core) > 260:
            # Summarize long prose cleanly along sentence boundaries for crisp spoken pacing
            clauses = re.split(r"(?<=[。！？.!?])\s*", spoken_core)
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
        raw_text: str,
        sections: list[ContentSection],
    ) -> str:
        """Extract or synthesize a punchy 1-2 sentence core thesis."""
        without_code = _FENCED_BLOCK_RE.sub("", raw_text)

        # 1. Explicit blockquote thesis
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
                if 10 <= len(quote) <= 180:
                    return quote

        # 2. Explicit thesis keywords
        thesis_markers = re.compile(
            r"(?:核心观点|核心结论|一句话总结|核心洞察|TL;DR|Key\s*Takeaway|Core\s*Thesis)[:：]\s*(.+)",
            re.IGNORECASE,
        )
        for line in without_code.splitlines():
            m = thesis_markers.search(line)
            if m:
                candidate = strip_markdown_to_plain(m.group(1))
                if len(candidate) >= 10:
                    return candidate[:180]

        # 3. Synthesize from opening prose + key section headings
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
    ) -> list[str]:
        if explicit_tags:
            cleaned = [t.strip().lstrip("#").strip() for t in explicit_tags if t and t.strip().lstrip("#").strip()]
            if cleaned:
                return list(dict.fromkeys(cleaned))[:8]

        candidates: list[str] = []

        # 1. Explicit inline hashtags (outside code fences)
        without_code = _FENCED_BLOCK_RE.sub("", raw_text)
        for match in _HASHTAG_RE.findall(without_code):
            if len(match) >= 2:
                candidates.append(match)

        # 2. Fenced code block languages
        for lang, _code in _FENCED_BLOCK_RE.findall(raw_text):
            clean_lang = lang.strip().lower()
            if clean_lang and clean_lang not in {"text", "plaintext", "txt", "bash", "sh"}:
                candidates.append(clean_lang.capitalize() if len(clean_lang) > 3 else clean_lang.upper())

        # 3. Known domain / technical keywords appearing in title or text
        full_haystack = f"{title}\n{without_code}"
        lower_haystack = full_haystack.lower()
        for kw in _TECH_KEYWORDS:
            clean_kw = kw.strip()
            if clean_kw.lower() in lower_haystack:
                candidates.append(clean_kw)

        # 4. Bolded short concepts (**concept**)
        for bold in re.findall(r"\*\*([^*]{2,16})\*\*", without_code):
            token = bold.strip(" ：:，,。.!！？?")
            if 2 <= len(token) <= 14 and token not in _STOPWORDS_ZH and token.lower() not in _STOPWORDS_EN:
                candidates.append(token)

        # 5. High-frequency Latin/acronym tokens or CJK phrases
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

        # Deduplicate case-insensitively while preserving display casing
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
        first_clause = re.split(r"[。！？.!?\n；;：:]", first_line)[0].strip()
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
