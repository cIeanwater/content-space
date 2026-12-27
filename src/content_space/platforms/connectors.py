"""Built-in platform connectors for validation, publish-ready bundle export, and Official API publishing."""

from __future__ import annotations

import html
import json
import os
import re
import shutil
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus, urlparse

import httpx

from content_space.contracts import (
    AccountMetrics,
    AdaptedArtifact,
    ConnectorMode,
    Modality,
    PlatformConnectorProtocol,
    PlatformId,
    PlatformSpec,
    PublishResult,
    utc_now_iso,
)
from content_space.platforms.specs import PLATFORM_STUDIO_URLS, get_platform_spec

_ANCHOR_HREF_RE = re.compile(
    r"""<a\b[^>]*\bhref=["']\s*((?:https?:)?//[^"'\s>]+|www\.[^"'\s>]+)""",
    re.IGNORECASE,
)
_IMG_TAG_RE = re.compile(r"""<img\b[^>]*>""", re.IGNORECASE)
_IMG_SRC_ATTR_RE = re.compile(r"""<img\b[^>]*\bsrc=["']([^"']*)["']""", re.IGNORECASE)
_WECHAT_FORBIDDEN_HTML_TAG_RE = re.compile(r"""<(?:script|iframe)\b""", re.IGNORECASE)
_MD_LINK_RE = re.compile(r"""\[[^\]]*\]\(\s*(https?://[^)\s]+)\s*\)""", re.IGNORECASE)
_RAW_URL_RE = re.compile(r"""(?:https?://|www\.)[^\s<>"')\]}]+""", re.IGNORECASE)
_TIMESTAMP_RE = re.compile(r"(?<![:\d])(\d{1,2}:\d{2}(?::\d{2})?)(?![:\d])")
_LINE_CHAPTER_TIMESTAMP_RE = re.compile(
    r"(?m)^\s*(?:[-*•]\s*)?(\d{1,2}:\d{2}(?::\d{2})?)(?![:\d])"
)
_FOOTNOTE_HEADING_RE = re.compile(
    r"(?:data-footnotes\b"
    r"|<h[1-6][^>]*>\s*(?:脚注|参考资料|参考链接|引用链接|延伸阅读|references|footnotes)\s*</h[1-6]>"
    r"|^\s*(?:#{1,6}\s*)?(?:脚注|参考资料|参考链接|引用链接|延伸阅读|references|footnotes)\s*[:：]?\s*$)",
    re.IGNORECASE | re.MULTILINE,
)
_FOOTNOTE_LINE_RE = re.compile(r"^\s*(?:<[^>]+>\s*)*\[\d+\]")

_X_URL_RE = re.compile(r"https?://[^\s<>\"')\]}]+", re.IGNORECASE)
_X_URL_WEIGHT = 23
_EMOJI_GRAPHEME_RE = re.compile(
    r"(?:"
    r"[0-9#*]\uFE0F?\u20E3"
    r"|[\U0001F1E6-\U0001F1FF]{2}"
    r"|(?:[\u2600-\u27BF\U0001F300-\U0001FAFF]"
    r"|[\u00A9\u00AE\u203C\u2049\u2122\u2139\u2194-\u21AA\u231A-\u23FA\u24C2\u25AA-\u25FE\u2934-\u2935\u2B05-\u2B55]\uFE0F)"
    r"(?:[\U0001F3FB-\U0001F3FF]|\uFE0F)*"
    r"(?:\u200D(?:[\u2600-\u27BF\U0001F300-\U0001FAFF])(?:[\U0001F3FB-\U0001F3FF]|\uFE0F)*)*"
    r")"
)

_XHS_LEADGEN_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])(?:vx|wx)(?![A-Za-z0-9])", re.IGNORECASE)
_XHS_RAW_MD_RE = re.compile(
    r"(?m)^\s*#{1,6}\s+\S|```|~~~|!?\[[^\]]+\]\([^)\n]+\)|\*\*[^*\n]+\*\*|__[^_\n]+__|~~[^~\n]+~~"
)
_MD_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")

_GENERIC_QUERY_SECRET_RE = re.compile(
    r"(?i)\b(access_token|refresh_token|client_secret|app_secret|secret|appid|api_key|apikey|password|passwd|token)"
    r"(\s*[=:]\s*)([^\s&\"'`,;<>]+)"
)
_GENERIC_JSON_SECRET_RE = re.compile(
    r'(?i)"(access_token|refresh_token|client_secret|app_secret|secret|api_key|apikey|password|token|authorization)"'
    r'\s*:\s*"[^"]*"'
)
_BEARER_HEADER_RE = re.compile(
    r"(?i)\b(Authorization\s*:\s*(?:Bearer|Basic)|Bearer)\s+[A-Za-z0-9._~+/=-]+"
)
_SENSITIVE_METADATA_KEY_RE = re.compile(
    r"(?i)(?:secret|token|password|passwd|api_key|apikey|authorization|cookie|credential)"
)

_WINDOWS_ILLEGAL_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
        "COM\xb9",
        "COM\xb2",
        "COM\xb3",
        "LPT\xb9",
        "LPT\xb2",
        "LPT\xb3",
    }
)


def _is_x_weight_one_codepoint(cp: int) -> bool:
    """Return True if Unicode codepoint has weight 1 under twitter-text v3."""
    return (
        0x0000 <= cp <= 0x10FF
        or 0x2000 <= cp <= 0x200D
        or 0x2010 <= cp <= 0x201F
        or 0x2032 <= cp <= 0x2037
    )


def compute_x_weighted_length(text: str) -> int:
    """Compute X (Twitter) v3 weighted character length (URLs=23, CJK/Emoji=2, Latin/ASCII=1)."""
    if not text:
        return 0
    normalized = unicodedata.normalize("NFC", text)
    weight = 0

    remaining_parts: list[str] = []
    last_idx = 0
    for match in _X_URL_RE.finditer(normalized):
        start, end = match.span()
        url_str = match.group(0)
        stripped_url = url_str.rstrip(".,!?;:")
        trailing = url_str[len(stripped_url) :]
        remaining_parts.append(normalized[last_idx:start])
        weight += _X_URL_WEIGHT
        if trailing:
            remaining_parts.append(trailing)
        last_idx = end
    remaining_parts.append(normalized[last_idx:])
    non_url_text = "".join(remaining_parts)

    non_emoji_parts: list[str] = []
    last_idx = 0
    for match in _EMOJI_GRAPHEME_RE.finditer(non_url_text):
        start, end = match.span()
        non_emoji_parts.append(non_url_text[last_idx:start])
        weight += 2
        last_idx = end
    non_emoji_parts.append(non_url_text[last_idx:])

    for ch in "".join(non_emoji_parts):
        weight += 1 if _is_x_weight_one_codepoint(ord(ch)) else 2
    return weight


def _normalize_url_for_host_check(url: str) -> str:
    lowered = url.lower()
    if lowered.startswith("//"):
        return f"https:{url}"
    if not lowered.startswith(("http://", "https://")):
        return f"https://{url}"
    return url


def _is_wechat_internal_url(url: str) -> bool:
    """Return True if a clickable link URL belongs to WeChat Official Account internal domains."""
    try:
        host = (urlparse(_normalize_url_for_host_check(url)).hostname or "").lower()
    except ValueError:
        return False
    return host == "mp.weixin.qq.com" or host.endswith(".weixin.qq.com")


def _is_wechat_cdn_image_url(url: str) -> bool:
    """Return True if an image URL belongs to WeChat MP material CDN."""
    try:
        host = (urlparse(_normalize_url_for_host_check(url)).hostname or "").lower()
    except ValueError:
        return False
    return host in ("mmbiz.qpic.cn", "mp.weixin.qq.com") or host.endswith(
        (".qpic.cn", ".qlogo.cn", ".weixin.qq.com")
    )


def _strip_wechat_footnote_sections(text: str) -> str:
    """Strip trailing footnote blocks and ``[N]`` reference lines before checking raw URL leakage."""
    if not text:
        return ""
    match = _FOOTNOTE_HEADING_RE.search(text)
    head = text[: match.start()] if match else text
    kept_lines = [line for line in head.splitlines() if not _FOOTNOTE_LINE_RE.match(line)]
    return "\n".join(kept_lines)


def _redact_values(message: str, sensitive_values: list[str | None] | None = None) -> str:
    """Redact explicit secret values (raw & URL-encoded) and generic token/auth patterns."""
    if not message:
        return message
    sanitized = message
    non_empty = sorted((v for v in (sensitive_values or []) if v), key=len, reverse=True)
    for val in non_empty:
        sanitized = sanitized.replace(val, "***REDACTED***")
        if len(val) >= 4:
            for encoded in (quote(val, safe=""), quote_plus(val)):
                if encoded != val:
                    sanitized = sanitized.replace(encoded, "***REDACTED***")
    sanitized = _GENERIC_JSON_SECRET_RE.sub(r'"\1": "***REDACTED***"', sanitized)
    sanitized = _BEARER_HEADER_RE.sub(r"\1 ***REDACTED***", sanitized)
    sanitized = _GENERIC_QUERY_SECRET_RE.sub(r"\1\2***REDACTED***", sanitized)
    return sanitized


def _sanitize_metadata_dict(data: Any) -> Any:
    """Recursively scrub sensitive keys/values from metadata dicts before writing manifests or MCP payloads."""
    if isinstance(data, dict):
        cleaned: dict[str, Any] = {}
        for k, v in data.items():
            key_str = str(k)
            if _SENSITIVE_METADATA_KEY_RE.search(key_str):
                cleaned[key_str] = "***REDACTED***"
            else:
                cleaned[key_str] = _sanitize_metadata_dict(v)
        return cleaned
    if isinstance(data, list):
        return [_sanitize_metadata_dict(item) for item in data]
    if isinstance(data, str):
        return _redact_values(data)
    return data


def _sanitize_windows_component(raw: str, fallback: str = "artifact", max_len: int = 120) -> str:
    """Sanitize a single path segment for safe cross-platform & Windows NTFS creation."""
    cleaned = _WINDOWS_ILLEGAL_CHARS_RE.sub("_", raw)
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = re.sub(r"_+", "_", cleaned)
    cleaned = cleaned.lstrip(" ").rstrip(" .")
    if not cleaned or cleaned in (".", "..") or cleaned.strip("_.") == "":
        cleaned = fallback

    stem, dot, ext = cleaned.partition(".")
    if stem.upper() in _WINDOWS_RESERVED_NAMES:
        cleaned = f"safe_{stem}{dot}{ext}"

    if len(cleaned) > max_len:
        if dot and len(ext) < 20:
            keep = max(1, max_len - len(ext) - 1)
            cleaned = f"{cleaned[:keep].rstrip(' .')}.{ext}"
        else:
            cleaned = cleaned[:max_len].rstrip(" .")
    return cleaned or fallback


def _parse_timestamp_seconds(raw_ts: str) -> int | None:
    """Convert MM:SS or HH:MM:SS into total seconds, returning None if out-of-range."""
    parts = [int(p) for p in raw_ts.split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return None if seconds >= 60 else minutes * 60 + seconds
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return None if (minutes >= 60 or seconds >= 60) else hours * 3600 + minutes * 60 + seconds
    return None


def _validate_chapter_timestamps(
    raw_timestamps: list[str],
    platform_label: str,
    *,
    require_zero_start: bool,
) -> list[str]:
    """Validate optional 00:00 starting anchor and strictly ascending timestamp progression."""
    if not raw_timestamps:
        if require_zero_start:
            return [f"{platform_label} requires chapters starting with '00:00'."]
        return []

    warnings: list[str] = []
    parsed: list[tuple[str, int]] = []
    for ts in raw_timestamps:
        sec = _parse_timestamp_seconds(ts)
        if sec is None:
            warnings.append(
                f"{platform_label} contains invalid chapter timestamp '{ts}' (minutes/seconds must be < 60)."
            )
        else:
            parsed.append((ts, sec))

    if not parsed:
        return warnings

    first_raw, first_sec = parsed[0]
    if require_zero_start and first_sec != 0:
        warnings.append(
            f"{platform_label} chapters must start at '00:00' (found first timestamp '{first_raw}')."
        )

    prev_raw, prev_sec = parsed[0]
    for curr_raw, curr_sec in parsed[1:]:
        if curr_sec == prev_sec:
            warnings.append(
                f"{platform_label} chapter timestamps must be strictly ascending: "
                f"duplicate timestamp '{curr_raw}' detected."
            )
        elif curr_sec < prev_sec:
            warnings.append(
                f"{platform_label} chapter timestamps are out of order (not in ascending order): "
                f"'{curr_raw}' appears after '{prev_raw}' (chapters must start at '00:00' and increase)."
            )
        else:
            prev_raw, prev_sec = curr_raw, curr_sec
    return warnings


def _wrap_wechat_inline_html(title: str, subtitle: str, rendered_html: str, body_text: str) -> str:
    """Produce a complete UTF-8 inline-styled HTML file ready for WeChat MP paste/preview."""
    core_html = rendered_html.strip()
    if not core_html:
        paragraphs = [
            (
                '<p style="margin: 0 0 16px 0; line-height: 1.8; font-size: 16px; '
                f'color: #2b2b2b;">{html.escape(p.strip())}</p>'
            )
            for p in body_text.splitlines()
            if p.strip()
        ]
        core_html = "\n".join(paragraphs)

    digest_block = ""
    if subtitle.strip():
        digest_block = (
            '<blockquote style="margin: 0 0 20px 0; padding: 12px 16px; '
            "background-color: #f7f8fa; border-left: 4px solid #07c160; "
            f'color: #555555; font-size: 14px; line-height: 1.7;">{html.escape(subtitle.strip())}</blockquote>\n'
        )

    return (
        "<!DOCTYPE html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n'
        f"  <title>{html.escape(title)}</title>\n"
        "</head>\n"
        '<body style="margin: 0; padding: 24px 16px; background-color: #ffffff; '
        "font-family: -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', sans-serif;\">\n"
        '  <section style="max-width: 677px; margin: 0 auto; color: #2b2b2b; font-size: 16px; line-height: 1.8;">\n'
        f'    <h1 style="font-size: 22px; font-weight: 700; margin: 0 0 16px 0; color: #111111;">{html.escape(title)}</h1>\n'
        f"    {digest_block}"
        f"    {core_html}\n"
        "  </section>\n"
        "</body>\n"
        "</html>\n"
    )


class BasePlatformConnector(PlatformConnectorProtocol):
    """Base connector implementing validation, publish-ready bundle export, and metrics defaults."""

    platform_id: PlatformId

    def __init__(
        self,
        secret_getter: Callable[[str], str | None] | None = None,
        live_api: bool = False,
        http_transport: httpx.AsyncBaseTransport | None = None,
        spec: PlatformSpec | None = None,
    ) -> None:
        self.spec: PlatformSpec = (
            spec.model_copy(deep=True) if spec is not None else get_platform_spec(self.platform_id)
        )
        self._secret_getter = secret_getter
        self.live_api = live_api
        self._http_transport = http_transport

    def _get_secret(self, env_key: str) -> str | None:
        """Look up an API credential by environment variable name without storing it."""
        if self._secret_getter is not None:
            raw = self._secret_getter(env_key)
            return raw.strip() if isinstance(raw, str) and raw.strip() else None
        if self.live_api:
            raw = os.environ.get(env_key)
            return raw.strip() if isinstance(raw, str) and raw.strip() else None
        return None

    def _make_http_client(self) -> httpx.AsyncClient:
        """Create an async HTTP client with optional injected mock transport."""
        return httpx.AsyncClient(transport=self._http_transport, timeout=20.0)

    def has_live_credentials(self) -> bool:
        """Return True when live API credentials are configured for this platform connector."""
        return False

    _has_live_credentials = has_live_credentials

    @property
    def studio_url(self) -> str:
        """Return the official creator studio URL for this platform."""
        return PLATFORM_STUDIO_URLS[self.spec.id]

    def validate(self, artifact: AdaptedArtifact) -> list[str]:
        """Validate ``artifact`` against platform length, tag, link, and compliance rules."""
        warnings: list[str] = []

        if artifact.platform != self.spec.id:
            warnings.append(
                f"Artifact platform '{artifact.platform.value}' does not match "
                f"connector platform '{self.spec.id.value}'."
            )

        if (
            self.spec.supported_modalities
            and artifact.modality not in self.spec.supported_modalities
            and artifact.modality != self.spec.primary_modality
        ):
            warnings.append(
                f"Modality '{artifact.modality.value}' is not supported by {self.spec.display_name}."
            )

        if self.spec.id != PlatformId.X and not artifact.title.strip():
            warnings.append(f"{self.spec.display_name} requires a non-empty title.")

        if len(artifact.title) > self.spec.title_max_length:
            warnings.append(
                f"Title length ({len(artifact.title)}) exceeds {self.spec.display_name} "
                f"limit of {self.spec.title_max_length} characters."
            )

        if self.spec.id == PlatformId.X:
            if artifact.thread_items:
                for idx, tweet in enumerate(artifact.thread_items, start=1):
                    if not tweet.strip():
                        warnings.append(f"X thread item #{idx} is empty.")
                    else:
                        w_len = compute_x_weighted_length(tweet)
                        if w_len > self.spec.body_max_length:
                            warnings.append(
                                f"X thread item #{idx} weighted length ({w_len}, raw {len(tweet)}) "
                                f"exceeds {self.spec.body_max_length} characters."
                            )
            else:
                if not (artifact.body_text.strip() or artifact.title.strip()):
                    warnings.append("X post has empty body_text and empty thread_items.")
                else:
                    single_source = (
                        artifact.body_text if artifact.body_text.strip() else artifact.title
                    )
                    w_len = compute_x_weighted_length(single_source)
                    if w_len > self.spec.body_max_length:
                        warnings.append(
                            f"X post body weighted length ({w_len}, raw {len(single_source)}) "
                            f"exceeds {self.spec.body_max_length} characters."
                        )
        else:
            if len(artifact.body_text) > self.spec.body_max_length:
                warnings.append(
                    f"Body length ({len(artifact.body_text)}) exceeds {self.spec.display_name} "
                    f"limit of {self.spec.body_max_length} characters."
                )
            if not (
                artifact.body_text.strip()
                or artifact.rendered_html.strip()
                or artifact.show_notes.strip()
            ):
                warnings.append(f"{self.spec.display_name} content body cannot be empty.")

        if len(artifact.tags) > self.spec.max_tags:
            warnings.append(
                f"Tag count ({len(artifact.tags)}) exceeds {self.spec.display_name} "
                f"limit of {self.spec.max_tags} tags."
            )

        combined_text = "\n".join(
            [
                artifact.title,
                artifact.subtitle_or_hook,
                artifact.body_text,
                artifact.rendered_html,
                artifact.show_notes,
                *artifact.thread_items,
                *artifact.tags,
            ]
        )
        combined_lower = combined_text.lower()
        for pattern in self.spec.forbidden_patterns:
            if pattern.lower() in combined_lower:
                warnings.append(
                    f"Forbidden pattern '{pattern}' detected for {self.spec.display_name}."
                )

        if not self.spec.allows_external_links:
            warnings.extend(self._validate_external_links(artifact))

        warnings.extend(self._validate_platform_specific(artifact))
        return warnings

    def _validate_external_links(self, artifact: AdaptedArtifact) -> list[str]:
        """Detect prohibited external links when ``allows_external_links`` is False."""
        if self.spec.id == PlatformId.WECHAT_MP:
            leaked_urls: list[str] = []
            for href in _ANCHOR_HREF_RE.findall(artifact.rendered_html):
                if not _is_wechat_internal_url(href):
                    leaked_urls.append(href)
            for md_url in _MD_LINK_RE.findall(artifact.body_text):
                if not _is_wechat_internal_url(md_url):
                    leaked_urls.append(md_url)

            body_without_footnotes = _strip_wechat_footnote_sections(artifact.body_text)
            html_without_imgs = _IMG_TAG_RE.sub("", artifact.rendered_html)
            html_without_footnotes = _strip_wechat_footnote_sections(html_without_imgs)
            scan_blob = "\n".join(
                [
                    artifact.title,
                    artifact.subtitle_or_hook,
                    body_without_footnotes,
                    html_without_footnotes,
                ]
            )
            for raw_url in _RAW_URL_RE.findall(scan_blob):
                if not _is_wechat_internal_url(raw_url):
                    leaked_urls.append(raw_url)

            if leaked_urls:
                sample = leaked_urls[0]
                return [
                    f"External link leakage detected on {self.spec.display_name} ('{sample}'): "
                    "external URLs must be converted to plain-text endnotes/footnotes."
                ]
            return []

        scan_target = "\n".join(
            [
                artifact.title,
                artifact.subtitle_or_hook,
                artifact.body_text,
                artifact.rendered_html,
                *artifact.thread_items,
            ]
        )
        matches = _RAW_URL_RE.findall(scan_target)
        if matches:
            return [
                f"External URL leakage detected on {self.spec.display_name} ('{matches[0]}'): "
                "external links are prohibited."
            ]
        return []

    def _validate_platform_specific(self, artifact: AdaptedArtifact) -> list[str]:
        """Hook overridden by platform connectors with specialized structural rules."""
        return []

    def _write_native_copy_files(self, bundle_dir: Path, artifact: AdaptedArtifact) -> list[str]:
        """Write platform-native formatted copy file(s) and return created relative filenames."""
        tags_line = " ".join(f"#{t.lstrip('#')}" for t in artifact.tags) if artifact.tags else ""
        filename = "article.md"
        lines = [f"# {artifact.title}", ""]
        if artifact.subtitle_or_hook:
            lines.extend([f"> {artifact.subtitle_or_hook}", ""])
        lines.append(artifact.body_text)
        if tags_line:
            lines.extend(["", f"Tags: {tags_line}"])
        (bundle_dir / filename).write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        return [filename]

    def _build_three_step_checklist(self, native_files: list[str]) -> list[str]:
        """Build a clear 3-step manual paste/upload checklist for the platform studio."""
        primary_copy = ", ".join(native_files)
        return [
            f"1. 打开 {self.spec.display_name} 创作后台 ({self.studio_url}) 并进入新建发布页面。",
            f"2. 从本导出包 assets/ 目录上传封面与媒体素材，并复制粘贴 {primary_copy} 中的排版内容。",
            f"3. 核对标签（≤{self.spec.max_tags}个）与封面比例 ({self.spec.cover_aspect_ratio}) 后点击保存草稿或正式发布。",
        ]

    def export_ready_bundle(self, artifact: AdaptedArtifact, export_root: str | Path) -> PublishResult:
        """Create a one-click publish-ready local bundle directory for ``artifact``."""
        warnings = self.validate(artifact)
        export_root_path = Path(export_root)
        export_root_resolved = export_root_path.resolve()
        safe_artifact_id = _sanitize_windows_component(artifact.id, fallback="artifact")
        bundle_dir_name = _sanitize_windows_component(
            f"{self.spec.id.value}_{safe_artifact_id}",
            fallback=f"{self.spec.id.value}_artifact",
        )
        bundle_dir = export_root_path / bundle_dir_name
        if bundle_dir.resolve().parent != export_root_resolved:
            raise ValueError(f"Refusing bundle export outside export_root for artifact id '{artifact.id}'.")

        assets_dir = bundle_dir / "assets"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        assets_dir.mkdir(parents=True, exist_ok=True)
        assets_dir_resolved = assets_dir.resolve()

        native_files = self._write_native_copy_files(bundle_dir, artifact)

        copied_assets: list[dict[str, str]] = []
        missing_assets: list[str] = []
        used_filenames: set[str] = set()
        for asset in artifact.assets:
            src_path = Path(asset.path)
            if src_path.is_file():
                base_name = _sanitize_windows_component(src_path.name, fallback="asset.bin")
                safe_asset_id = _sanitize_windows_component(asset.id, fallback="asset")
                target_name = base_name
                collision_idx = 1
                while target_name.lower() in used_filenames:
                    suffix_tag = safe_asset_id if collision_idx == 1 else f"{safe_asset_id}_{collision_idx}"
                    target_name = _sanitize_windows_component(
                        f"{suffix_tag}_{base_name}",
                        fallback="asset.bin",
                    )
                    collision_idx += 1
                used_filenames.add(target_name.lower())
                dest_path = assets_dir / target_name
                if dest_path.resolve().parent != assets_dir_resolved:
                    raise ValueError(f"Refusing asset copy outside bundle assets dir: '{target_name}'.")
                shutil.copy2(src_path, dest_path)
                copied_assets.append(
                    {
                        "asset_id": asset.id,
                        "kind": asset.kind,
                        "source_path": str(src_path),
                        "bundled_path": f"assets/{target_name}",
                    }
                )
            else:
                missing_assets.append(asset.path)

        checklist = self._build_three_step_checklist(native_files)

        guide_lines = [
            f"# {self.spec.display_name} 发布指引 (Publish Ready Bundle)",
            "",
            f"- **平台创作后台**: {self.studio_url}",
            f"- **内容标题**: {artifact.title}",
            f"- **模态类型**: `{artifact.modality.value}`",
            f"- **封面比例建议**: `{self.spec.cover_aspect_ratio}`",
            f"- **合规校验结果**: {'通过 (PASSED)' if not warnings else f'存在 {len(warnings)} 项提醒'}",
            "",
            "## 三步极速发布清单 (3-Step Checklist)",
            "",
            *checklist,
            "",
            "## 导出文件清单",
            "",
            "- `manifest.json` — 完整元数据与平台规则校验报告",
            *[f"- `{fname}` — {self.spec.display_name} 原生排版内容文件" for fname in native_files],
            f"- `assets/` — 已打包本地媒体素材（共 {len(copied_assets)} 个文件）",
        ]
        if warnings:
            guide_lines.extend(["", "## 发布前合规提醒", ""])
            guide_lines.extend([f"- ⚠️ {w}" for w in warnings])
        if missing_assets:
            guide_lines.extend(["", "## 缺失素材提醒 (Missing Assets)", ""])
            guide_lines.extend([f"- ⚠️ Missing asset file: {p}" for p in missing_assets])

        guide_filename = "NEXT_STEPS_发布指引.md"
        (bundle_dir / guide_filename).write_text("\n".join(guide_lines) + "\n", encoding="utf-8")

        artifact_dump = artifact.model_dump(mode="json")
        for dumped_asset in artifact_dump.get("assets", []):
            if isinstance(dumped_asset, dict) and "metadata" in dumped_asset:
                dumped_asset["metadata"] = _sanitize_metadata_dict(dumped_asset["metadata"])

        manifest_payload: dict[str, Any] = {
            "artifact_id": artifact.id,
            "content_id": artifact.content_id,
            "platform": self.spec.id.value,
            "platform_display_name": self.spec.display_name,
            "studio_url": self.studio_url,
            "modality": artifact.modality.value,
            "title": artifact.title,
            "subtitle_or_hook": artifact.subtitle_or_hook,
            "tags": list(artifact.tags),
            "validation_passed": len(warnings) == 0,
            "validation_warnings": warnings,
            "exported_files": ["manifest.json", *native_files, guide_filename],
            "copied_assets": copied_assets,
            "missing_asset_paths": missing_assets,
            "exported_at": utc_now_iso(),
            "artifact": artifact_dump,
        }
        (bundle_dir / "manifest.json").write_text(
            json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        missing_suffix = (
            f" Warning: {len(missing_assets)} missing asset file(s)." if missing_assets else ""
        )
        return PublishResult(
            artifact_id=artifact.id,
            platform=self.spec.id,
            connector_mode=ConnectorMode.EXPORT_BUNDLE,
            success=True,
            status="exported",
            destination=str(bundle_dir),
            message=(
                f"Exported publish-ready bundle for {self.spec.display_name} to '{bundle_dir}' "
                f"({', '.join(native_files)}).{missing_suffix}"
            ),
            manual_next_steps=checklist,
        )

    async def publish_or_export(
        self,
        artifact: AdaptedArtifact,
        export_root: str | Path,
    ) -> PublishResult:
        """Default connector behavior: export a publish-ready bundle."""
        return self.export_ready_bundle(artifact, str(export_root))

    async def fetch_metrics(self) -> AccountMetrics:
        """Return deterministic offline account snapshot when no live API is active."""
        canonical_mode = get_platform_spec(self.spec.id).default_connector_mode
        return AccountMetrics(
            platform=self.spec.id,
            account_name=f"{self.spec.display_name} Creator",
            account_handle=f"@{self.spec.id.value}_creator",
            connected=False,
            connector_mode=canonical_mode,
        )


class ZhihuConnector(BasePlatformConnector):
    """Connector for Zhihu (知乎专栏/文章)."""

    platform_id = PlatformId.ZHIHU

    def _build_three_step_checklist(self, native_files: list[str]) -> list[str]:
        return [
            f"1. 打开知乎专栏写作台 ({self.studio_url})，输入标题并上传 assets/ 中的 16:9 封面图。",
            f"2. 打开 `{native_files[0]}` 全选复制 Markdown 正文，粘贴至知乎编辑器自动渲染排版。",
            "3. 添加最多 5 个垂直领域话题标签，确认结论摘要后发布文章。",
        ]


class XiaohongshuConnector(BasePlatformConnector):
    """Connector for Xiaohongshu (小红书图文卡片/短视频)."""

    platform_id = PlatformId.XIAOHONGSHU

    def _validate_platform_specific(self, artifact: AdaptedArtifact) -> list[str]:
        warnings: list[str] = []
        image_assets = [
            asset
            for asset in artifact.assets
            if asset.kind.lower() == "image" or asset.mime_type.lower().startswith("image/")
        ]
        if not image_assets:
            warnings.append(
                "Xiaohongshu requires at least one 3:4 visual card image asset in artifact.assets."
            )
        else:
            for asset in image_assets:
                if (
                    asset.width is not None
                    and asset.height is not None
                    and asset.width > 0
                    and asset.height > 0
                    and asset.width >= asset.height
                ):
                    warnings.append(
                        f"Xiaohongshu image asset '{asset.id}' ({asset.width}x{asset.height}) "
                        "is not portrait; vertical 3:4 cards are recommended."
                    )

        xhs_copy = "\n".join(
            [artifact.title, artifact.subtitle_or_hook, artifact.body_text, *artifact.thread_items]
        )
        leadgen_match = _XHS_LEADGEN_TOKEN_RE.search(xhs_copy)
        if leadgen_match:
            warnings.append(
                f"Off-platform lead-gen token '{leadgen_match.group(0)}' detected for {self.spec.display_name}."
            )

        md_match = _XHS_RAW_MD_RE.search(xhs_copy)
        if md_match:
            warnings.append(
                f"Raw Markdown syntax ('{md_match.group(0).strip()}') detected on {self.spec.display_name}: "
                "use plain text with Emoji segmentation instead of raw Markdown."
            )

        for idx, raw_tag in enumerate(artifact.tags, start=1):
            cleaned_tag = raw_tag.strip().lstrip("#")
            if not cleaned_tag:
                warnings.append(f"Xiaohongshu tag #{idx} is empty.")
            elif re.search(r"[\s#]", cleaned_tag):
                warnings.append(
                    f"Xiaohongshu tag '{raw_tag}' contains whitespace or embedded '#' which breaks tag parsing."
                )
            elif len(cleaned_tag) > 20:
                warnings.append(
                    f"Xiaohongshu tag '{raw_tag}' length ({len(cleaned_tag)}) exceeds 20 characters."
                )
        return warnings

    def _write_native_copy_files(self, bundle_dir: Path, artifact: AdaptedArtifact) -> list[str]:
        filename = "xiaohongshu_copy.txt"
        tags_str = " ".join(f"#{tag.lstrip('#')}" for tag in artifact.tags)
        sections: list[str] = [artifact.title.strip(), "", artifact.body_text.strip()]
        if artifact.thread_items:
            sections.extend(["", "--- 卡片分页文案 ---"])
            for idx, slide_text in enumerate(artifact.thread_items, start=1):
                sections.append(f"[卡片 {idx}] {slide_text.strip()}")
        if tags_str:
            sections.extend(["", tags_str])
        (bundle_dir / filename).write_text("\n".join(sections).strip() + "\n", encoding="utf-8")
        return [filename]

    def _build_three_step_checklist(self, native_files: list[str]) -> list[str]:
        return [
            f"1. 打开小红书创作服务平台 ({self.studio_url}) 选择「上传图文」。",
            "2. 按顺序批量拖入 `assets/` 目录下的 3:4 竖版视觉卡片图片（确认首图高点击封面）。",
            f"3. 从 `{native_files[0]}` 粘贴 ≤20 字痛点短标题、Emoji 分段正文及底部话题标签后发布。",
        ]


class BilibiliConnector(BasePlatformConnector):
    """Connector for Bilibili (B站横屏视频/专栏)."""

    platform_id = PlatformId.BILIBILI

    def _validate_platform_specific(self, artifact: AdaptedArtifact) -> list[str]:
        if artifact.modality == Modality.ARTICLE_MARKDOWN:
            return []
        if artifact.show_notes.strip():
            notes_ts = _TIMESTAMP_RE.findall(artifact.show_notes)
            if notes_ts:
                return _validate_chapter_timestamps(
                    notes_ts,
                    "Bilibili timeline",
                    require_zero_start=False,
                )
        body_chapter_ts = _LINE_CHAPTER_TIMESTAMP_RE.findall(artifact.body_text)
        if len(body_chapter_ts) >= 2:
            return _validate_chapter_timestamps(
                body_chapter_ts,
                "Bilibili timeline",
                require_zero_start=False,
            )
        return []

    def _write_native_copy_files(self, bundle_dir: Path, artifact: AdaptedArtifact) -> list[str]:
        if artifact.modality == Modality.ARTICLE_MARKDOWN:
            return super()._write_native_copy_files(bundle_dir, artifact)

        filename = "video_description.md"
        tags_str = ", ".join(artifact.tags)
        lines = [
            f"# {artifact.title}",
            "",
            f"**前5秒高能钩子**: {artifact.subtitle_or_hook or '直击核心演示结论'}",
            "",
            "## 视频简介 (Description)",
            "",
            artifact.body_text.strip(),
        ]
        if artifact.show_notes.strip():
            lines.extend(["", "## 时间轴看点 (Timeline)", "", artifact.show_notes.strip()])
        if tags_str:
            lines.extend(["", f"## 投稿标签 (≤12): {tags_str}"])
        (bundle_dir / filename).write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        return [filename]

    def _build_three_step_checklist(self, native_files: list[str]) -> list[str]:
        return [
            f"1. 打开 Bilibili 创作中心 ({self.studio_url}) 点击「投稿」，上传 `assets/` 中的视频与 16:9 封面。",
            f"2. 从 `{native_files[0]}` 复制标题、时间轴简介与互动引导文案填入投稿表单。",
            "3. 选择对应分区并添加最多 12 个精准标签，开启章节看点后提交电磁审核。",
        ]


class XConnector(BasePlatformConnector):
    """Connector for X / Twitter supporting multi-tweet Thread API v2 and bundle fallback."""

    platform_id = PlatformId.X

    def has_live_credentials(self) -> bool:
        """Return True when X OAuth2 or Bearer credentials are configured."""
        return bool(self._get_secret("X_ACCESS_TOKEN") or self._get_secret("X_BEARER_TOKEN"))

    _has_live_credentials = has_live_credentials

    def _resolve_tweets(self, artifact: AdaptedArtifact) -> list[str]:
        if artifact.thread_items:
            return [item.strip() for item in artifact.thread_items if item.strip()]
        single = (artifact.body_text or artifact.title).strip()
        return [single] if single else []

    def _write_native_copy_files(self, bundle_dir: Path, artifact: AdaptedArtifact) -> list[str]:
        tweets = self._resolve_tweets(artifact)
        total = len(tweets)

        md_filename = "thread_tweets.md"
        md_lines = [f"# X Thread ({total} tweet{'s' if total != 1 else ''})", ""]
        for idx, tweet in enumerate(tweets, start=1):
            w_len = compute_x_weighted_length(tweet)
            md_lines.extend(
                [
                    f"## Tweet {idx}/{total} ({len(tweet)} chars, weighted {w_len}/280)",
                    "",
                    tweet,
                    "",
                ]
            )
        (bundle_dir / md_filename).write_text("\n".join(md_lines).strip() + "\n", encoding="utf-8")

        json_filename = "thread.json"
        thread_payload = {
            "platform": PlatformId.X.value,
            "title": artifact.title,
            "tweet_count": total,
            "tags": list(artifact.tags),
            "tweets": [
                {
                    "index": idx,
                    "char_count": len(tweet),
                    "weighted_length": compute_x_weighted_length(tweet),
                    "max_weighted_length": self.spec.body_max_length,
                    "text": tweet,
                }
                for idx, tweet in enumerate(tweets, start=1)
            ],
        }
        (bundle_dir / json_filename).write_text(
            json.dumps(thread_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return [md_filename, json_filename]

    def _build_three_step_checklist(self, native_files: list[str]) -> list[str]:
        return [
            f"1. 打开 X 发推窗口 ({self.studio_url})，复制 `thread_tweets.md` 第 1 条推文并附带 `assets/` 首图。",
            "2. 点击右下角「+」依次添加后续串推（Thread），逐条粘贴剩余推文（每条均已校验 ≤280 字符）。",
            "3. 检查话题标签（≤4个）无误后点击「Post all」一次性发出完整串推。",
        ]

    async def publish_or_export(self, artifact: AdaptedArtifact, export_root: str) -> PublishResult:
        """Post tweet/thread via X API v2 when live credentials exist; else export ready bundle."""
        token = self._get_secret("X_ACCESS_TOKEN") or self._get_secret("X_BEARER_TOKEN")
        if not (self.live_api and token):
            bundle_result = self.export_ready_bundle(artifact, export_root)
            bundle_result.message = (
                f"Exported publish-ready X thread bundle to '{bundle_result.destination}' "
                "(ready to post on X, or configure X_ACCESS_TOKEN in .env with live_api=True for direct post)."
            )
            return bundle_result

        tweets = self._resolve_tweets(artifact)
        if not tweets:
            return PublishResult(
                artifact_id=artifact.id,
                platform=PlatformId.X,
                connector_mode=ConnectorMode.OFFICIAL_API,
                success=False,
                status="failed",
                destination="https://api.x.com/2/tweets",
                message="Cannot publish empty X post/thread.",
            )

        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        posted_ids: list[str] = []
        try:
            async with self._make_http_client() as client:
                prev_id: str | None = None
                for idx, tweet_text in enumerate(tweets, start=1):
                    payload: dict[str, Any] = {"text": tweet_text}
                    if prev_id is not None:
                        payload["reply"] = {"in_reply_to_tweet_id": prev_id}
                    resp = await client.post(
                        "https://api.x.com/2/tweets",
                        headers=headers,
                        json=payload,
                    )
                    if resp.status_code >= 400:
                        safe_detail = _redact_values(resp.text[:300], [token])
                        return PublishResult(
                            artifact_id=artifact.id,
                            platform=PlatformId.X,
                            connector_mode=ConnectorMode.OFFICIAL_API,
                            success=False,
                            status="failed",
                            destination="https://api.x.com/2/tweets",
                            message=(
                                f"X Official API failed on tweet #{idx} "
                                f"(HTTP {resp.status_code}): {safe_detail}"
                            ),
                        )
                    body = resp.json()
                    tweet_id = str((body.get("data") or {}).get("id") or f"tweet_{idx}")
                    posted_ids.append(tweet_id)
                    prev_id = tweet_id

            first_id = posted_ids[0]
            return PublishResult(
                artifact_id=artifact.id,
                platform=PlatformId.X,
                connector_mode=ConnectorMode.OFFICIAL_API,
                success=True,
                status="published",
                destination=f"https://x.com/i/web/status/{first_id}",
                message=f"Published {len(posted_ids)} tweet(s) to X via Official API v2.",
            )
        except Exception as exc:
            safe_err = _redact_values(f"{type(exc).__name__}: {exc}", [token])
            return PublishResult(
                artifact_id=artifact.id,
                platform=PlatformId.X,
                connector_mode=ConnectorMode.OFFICIAL_API,
                success=False,
                status="failed",
                destination="https://api.x.com/2/tweets",
                message=f"X Official API request error: {safe_err}",
            )


class CsdnConnector(BasePlatformConnector):
    """Connector for CSDN technical blog articles."""

    platform_id = PlatformId.CSDN

    def _validate_platform_specific(self, artifact: AdaptedArtifact) -> list[str]:
        warnings: list[str] = []
        body = artifact.body_text

        in_fence = False
        fence_char = ""
        fence_len = 0
        for line_no, line in enumerate(body.splitlines(), start=1):
            match = _MD_FENCE_RE.match(line)
            if not match:
                continue
            marker, rest = match.group(1), match.group(2)
            if not in_fence:
                if marker[0] == "`" and "`" in rest:
                    continue
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                if not rest.strip():
                    warnings.append(
                        f"CSDN code fence at line {line_no} is missing an explicit language identifier "
                        "(e.g. '```python')."
                    )
            else:
                if marker[0] == fence_char and len(marker) >= fence_len and not rest.strip():
                    in_fence = False

        if in_fence:
            warnings.append("CSDN Markdown body contains an unclosed fenced code block.")

        if len(artifact.subtitle_or_hook) > 256:
            warnings.append(
                f"CSDN summary (subtitle_or_hook) length ({len(artifact.subtitle_or_hook)}) "
                "exceeds 256-character abstract limit."
            )

        lower_body = body.strip().lower()
        if "[toc]" not in lower_body[:200] and "[toc]" in lower_body[200:]:
            warnings.append(
                "CSDN [TOC] directive should be placed near the top of body_text (within first 200 chars)."
            )
        return warnings

    def _write_native_copy_files(self, bundle_dir: Path, artifact: AdaptedArtifact) -> list[str]:
        filename = "article.md"
        body = artifact.body_text.strip()
        has_toc = "[toc]" in body[:200].lower()
        lines: list[str] = [f"# {artifact.title}", ""]
        if artifact.subtitle_or_hook.strip():
            lines.extend([f"> **摘要**：{artifact.subtitle_or_hook.strip()}", ""])
        if not has_toc:
            lines.extend(["[TOC]", ""])
        lines.append(body)
        (bundle_dir / filename).write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        return [filename]

    def _build_three_step_checklist(self, native_files: list[str]) -> list[str]:
        return [
            f"1. 打开 CSDN 创作中心 ({self.studio_url}) 进入 Markdown 编辑器。",
            f"2. 复制 `{native_files[0]}`（已含 `[TOC]` 目录头与高亮代码块）粘贴至编辑区并上传 `assets/` 封面。",
            "3. 填写文章摘要、勾选原创声明并添加最多 5 个技术标签后发布。",
        ]


class WechatMpConnector(BasePlatformConnector):
    """Connector for WeChat Official Accounts (微信公众号) supporting Draft API and inline-CSS HTML export."""

    platform_id = PlatformId.WECHAT_MP

    def has_live_credentials(self) -> bool:
        """Return True when WeChat MP AppID and AppSecret are both configured."""
        return bool(self._get_secret("WECHAT_MP_APP_ID") and self._get_secret("WECHAT_MP_APP_SECRET"))

    _has_live_credentials = has_live_credentials

    def _validate_platform_specific(self, artifact: AdaptedArtifact) -> list[str]:
        warnings: list[str] = []
        if not artifact.rendered_html.strip():
            warnings.append("WeChat MP requires non-empty inline-CSS rendered_html.")
        else:
            for raw_src in _IMG_SRC_ATTR_RE.findall(artifact.rendered_html):
                img_src = raw_src.strip()
                lowered_src = img_src.lower()
                if not img_src:
                    warnings.append("Invalid empty image src detected in WeChat MP rendered_html.")
                elif lowered_src.startswith("http://"):
                    warnings.append(
                        f"Insecure non-HTTPS image src detected in WeChat MP rendered_html ('{img_src}'): use https://."
                    )
                elif lowered_src.startswith("data:"):
                    if not lowered_src.startswith("data:image/"):
                        warnings.append(
                            f"Unsupported non-image data URI in WeChat MP image src ('{img_src[:40]}')."
                        )
                elif lowered_src.startswith(("https://", "//")):
                    if not _is_wechat_cdn_image_url(img_src):
                        warnings.append(
                            f"External hotlinked image src detected in WeChat MP rendered_html ('{img_src}'): "
                            "upload images to WeChat MP material CDN (mmbiz.qpic.cn)."
                        )
                elif ":" in img_src:
                    warnings.append(
                        f"Unsupported or unsafe image src scheme detected in WeChat MP rendered_html ('{img_src}')."
                    )

            if _WECHAT_FORBIDDEN_HTML_TAG_RE.search(artifact.rendered_html):
                warnings.append(
                    "WeChat MP rendered_html contains <script> or <iframe> tags that WeChat editor strips."
                )

        if len(artifact.subtitle_or_hook) > 120:
            warnings.append(
                f"WeChat MP digest/subtitle length ({len(artifact.subtitle_or_hook)}) exceeds 120-character limit."
            )
        return warnings

    def _write_native_copy_files(self, bundle_dir: Path, artifact: AdaptedArtifact) -> list[str]:
        filename = "wechat_article.html"
        full_html = _wrap_wechat_inline_html(
            title=artifact.title,
            subtitle=artifact.subtitle_or_hook,
            rendered_html=artifact.rendered_html,
            body_text=artifact.body_text,
        )
        (bundle_dir / filename).write_text(full_html, encoding="utf-8")
        return [filename]

    def _build_three_step_checklist(self, native_files: list[str]) -> list[str]:
        return [
            f"1. 在浏览器中打开 `{native_files[0]}` 全选复制（保留内联 CSS 富文本样式），再打开微信公众平台 ({self.studio_url}) 新建图文。",
            "2. 将富文本直接粘贴至公众号正文区，从 `assets/` 上传 2.35:1 头图封面与配图。",
            "3. 核对文末脚注引用与原创/话题标签（≤3个），保存至草稿箱并预览群发。",
        ]

    async def publish_or_export(self, artifact: AdaptedArtifact, export_root: str) -> PublishResult:
        """Push draft via WeChat MP Official API when AppID/AppSecret exist; else export HTML bundle."""
        app_id = self._get_secret("WECHAT_MP_APP_ID")
        app_secret = self._get_secret("WECHAT_MP_APP_SECRET")
        if not (self.live_api and app_id and app_secret):
            bundle_result = self.export_ready_bundle(artifact, export_root)
            bundle_result.message = (
                f"Exported publish-ready WeChat MP inline-CSS HTML bundle to '{bundle_result.destination}' "
                "(or configure WECHAT_MP_APP_ID and WECHAT_MP_APP_SECRET in .env with live_api=True for direct draft push)."
            )
            return bundle_result

        thumb_media_id = self._get_secret("WECHAT_MP_THUMB_MEDIA_ID")
        if not thumb_media_id:
            for asset in artifact.assets:
                if asset.metadata.get("wechat_media_id"):
                    thumb_media_id = str(asset.metadata["wechat_media_id"])
                    break

        access_token: str | None = None
        try:
            async with self._make_http_client() as client:
                token_resp = await client.get(
                    "https://api.weixin.qq.com/cgi-bin/token",
                    params={
                        "grant_type": "client_credential",
                        "appid": app_id,
                        "secret": app_secret,
                    },
                )
                if token_resp.status_code >= 400:
                    return PublishResult(
                        artifact_id=artifact.id,
                        platform=PlatformId.WECHAT_MP,
                        connector_mode=ConnectorMode.OFFICIAL_API,
                        success=False,
                        status="failed",
                        destination="https://api.weixin.qq.com/cgi-bin/token",
                        message=f"WeChat MP token endpoint returned HTTP {token_resp.status_code}.",
                    )

                token_data = token_resp.json()
                access_token = token_data.get("access_token")
                if not access_token:
                    err_code = token_data.get("errcode", "unknown")
                    err_msg = _redact_values(str(token_data.get("errmsg", "missing access_token")), [app_id, app_secret])
                    return PublishResult(
                        artifact_id=artifact.id,
                        platform=PlatformId.WECHAT_MP,
                        connector_mode=ConnectorMode.OFFICIAL_API,
                        success=False,
                        status="failed",
                        destination="https://api.weixin.qq.com/cgi-bin/token",
                        message=f"WeChat MP token exchange failed (errcode={err_code}): {err_msg}",
                    )

                article_payload: dict[str, Any] = {
                    "title": artifact.title[:64],
                    "digest": (artifact.subtitle_or_hook or artifact.body_text)[:120],
                    "content": (
                        artifact.rendered_html.strip()
                        or _wrap_wechat_inline_html(
                            artifact.title,
                            artifact.subtitle_or_hook,
                            "",
                            artifact.body_text,
                        )
                    ),
                    "need_open_comment": 1,
                }
                if thumb_media_id:
                    article_payload["thumb_media_id"] = thumb_media_id

                draft_resp = await client.post(
                    "https://api.weixin.qq.com/cgi-bin/draft/add",
                    params={"access_token": access_token},
                    json={"articles": [article_payload]},
                )
                if draft_resp.status_code >= 400:
                    return PublishResult(
                        artifact_id=artifact.id,
                        platform=PlatformId.WECHAT_MP,
                        connector_mode=ConnectorMode.OFFICIAL_API,
                        success=False,
                        status="failed",
                        destination="https://api.weixin.qq.com/cgi-bin/draft/add",
                        message=f"WeChat MP draft endpoint returned HTTP {draft_resp.status_code}.",
                    )

                draft_data = draft_resp.json()
                err_code = draft_data.get("errcode", 0)
                if err_code not in (0, None):
                    err_msg = _redact_values(
                        str(draft_data.get("errmsg", "draft add error")),
                        [app_id, app_secret, access_token],
                    )
                    return PublishResult(
                        artifact_id=artifact.id,
                        platform=PlatformId.WECHAT_MP,
                        connector_mode=ConnectorMode.OFFICIAL_API,
                        success=False,
                        status="failed",
                        destination="https://api.weixin.qq.com/cgi-bin/draft/add",
                        message=f"WeChat MP draft creation failed (errcode={err_code}): {err_msg}",
                    )

                media_id = str(draft_data.get("media_id") or "draft_ok")
                return PublishResult(
                    artifact_id=artifact.id,
                    platform=PlatformId.WECHAT_MP,
                    connector_mode=ConnectorMode.OFFICIAL_API,
                    success=True,
                    status="published_draft",
                    destination=f"wechat_draft:{media_id}",
                    message=f"Pushed WeChat MP draft (media_id={media_id}) via Official API.",
                )
        except Exception as exc:
            safe_err = _redact_values(
                f"{type(exc).__name__}: {exc}",
                [app_id, app_secret, access_token],
            )
            return PublishResult(
                artifact_id=artifact.id,
                platform=PlatformId.WECHAT_MP,
                connector_mode=ConnectorMode.OFFICIAL_API,
                success=False,
                status="failed",
                destination="https://api.weixin.qq.com/cgi-bin/draft/add",
                message=f"WeChat MP Official API request error: {safe_err}",
            )


class XiaoyuzhouConnector(BasePlatformConnector):
    """Connector for Xiaoyuzhou Podcast (小宇宙播客)."""

    platform_id = PlatformId.XIAOYUZHOU

    def _validate_platform_specific(self, artifact: AdaptedArtifact) -> list[str]:
        timestamps = _TIMESTAMP_RE.findall(artifact.show_notes)
        if not timestamps:
            return [
                "Xiaoyuzhou show_notes must contain a '00:00' starting timestamp anchor."
            ]
        return _validate_chapter_timestamps(
            timestamps,
            "Xiaoyuzhou show_notes",
            require_zero_start=True,
        )

    def _write_native_copy_files(self, bundle_dir: Path, artifact: AdaptedArtifact) -> list[str]:
        filename = "shownotes_and_script.md"
        lines = [
            f"# {artifact.title}",
            "",
            "## Show Notes (含时间轴锚点)",
            "",
            artifact.show_notes.strip() or "00:00 开场导语",
            "",
            "## 播客口播逐字稿 (Podcast Script)",
            "",
            artifact.body_text.strip(),
        ]
        if artifact.tags:
            lines.extend(["", f"## 节目标签: {', '.join(artifact.tags)}"])
        (bundle_dir / filename).write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        return [filename]

    def _build_three_step_checklist(self, native_files: list[str]) -> list[str]:
        return [
            f"1. 打开小宇宙主播后台 ({self.studio_url}) 创建新单集，上传 `assets/` 中的音频文件与 1:1 方形单集封面。",
            f"2. 从 `{native_files[0]}` 复制带 `00:00` 时间轴锚点的 Show Notes 粘贴至单集简介区。",
            "3. 试听确认时间轴跳转锚点生效后设置定时或立即发布单集。",
        ]


class YoutubeConnector(BasePlatformConnector):
    """Connector for YouTube (Data API v3 video draft/metrics & publish-ready bundle fallback)."""

    platform_id = PlatformId.YOUTUBE

    def has_live_credentials(self) -> bool:
        """Return True when YouTube Data API v3 access token is configured."""
        return bool(self._get_secret("YOUTUBE_ACCESS_TOKEN"))

    _has_live_credentials = has_live_credentials

    def _validate_platform_specific(self, artifact: AdaptedArtifact) -> list[str]:
        notes_ts = _TIMESTAMP_RE.findall(artifact.show_notes) if artifact.show_notes.strip() else []
        body_ts = _TIMESTAMP_RE.findall(artifact.body_text) if artifact.body_text.strip() else []
        chosen_ts = notes_ts if notes_ts else body_ts
        if not chosen_ts:
            return [
                "YouTube requires chapters starting with '00:00' in show_notes or body_text."
            ]
        return _validate_chapter_timestamps(
            chosen_ts,
            "YouTube",
            require_zero_start=True,
        )

    def _compose_description(self, artifact: AdaptedArtifact) -> str:
        desc = artifact.body_text.strip()
        notes = artifact.show_notes.strip()
        if notes and notes not in desc:
            desc = f"{desc}\n\nChapters:\n{notes}".strip()
        return desc[: self.spec.body_max_length]

    def _write_native_copy_files(self, bundle_dir: Path, artifact: AdaptedArtifact) -> list[str]:
        filename = "video_description.md"
        description = self._compose_description(artifact)
        lines = [
            f"# {artifact.title}",
            "",
            "## YouTube Description & Chapters (00:00)",
            "",
            description,
        ]
        if artifact.tags:
            lines.extend(["", f"## Tags (≤15): {', '.join(artifact.tags)}"])
        (bundle_dir / filename).write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        return [filename]

    def _build_three_step_checklist(self, native_files: list[str]) -> list[str]:
        return [
            f"1. 打开 YouTube Studio ({self.studio_url}) 点击「Create -> Upload videos」，上传 `assets/` 视频与 16:9 缩略图。",
            f"2. 从 `{native_files[0]}` 粘贴 SEO 标题与含 `00:00` 起始章节时间戳的 Description。",
            "3. 填入最多 15 个搜索标签，将可见性设为 Private/Unlisted 草稿核验章节分段后公开。",
        ]

    async def publish_or_export(self, artifact: AdaptedArtifact, export_root: str) -> PublishResult:
        """Create private video draft via YouTube Data API v3 when token exists; else export bundle."""
        yt_token = self._get_secret("YOUTUBE_ACCESS_TOKEN")
        if not (self.live_api and yt_token):
            bundle_result = self.export_ready_bundle(artifact, export_root)
            bundle_result.message = (
                f"Exported publish-ready YouTube bundle to '{bundle_result.destination}' "
                "(or configure YOUTUBE_ACCESS_TOKEN in .env with live_api=True for YouTube Data API v3)."
            )
            return bundle_result

        metadata_payload: dict[str, Any] = {
            "snippet": {
                "title": artifact.title[:100],
                "description": self._compose_description(artifact),
                "tags": list(artifact.tags[:15]),
                "categoryId": "28",
            },
            "status": {
                "privacyStatus": "private",
            },
        }
        video_asset = next(
            (
                a
                for a in artifact.assets
                if (a.kind.lower() == "video" or a.mime_type.lower().startswith("video/"))
                and Path(a.path).is_file()
            ),
            None,
        )

        headers = {
            "Authorization": f"Bearer {yt_token}",
            "Content-Type": "application/json; charset=UTF-8",
        }
        try:
            async with self._make_http_client() as client:
                if video_asset is not None:
                    video_bytes = Path(video_asset.path).read_bytes()
                    init_headers = {
                        **headers,
                        "X-Upload-Content-Type": video_asset.mime_type or "video/mp4",
                        "X-Upload-Content-Length": str(len(video_bytes)),
                    }
                    init_resp = await client.post(
                        "https://www.googleapis.com/upload/youtube/v3/videos",
                        params={"uploadType": "resumable", "part": "snippet,status"},
                        headers=init_headers,
                        json=metadata_payload,
                    )
                    if init_resp.status_code >= 400:
                        safe_detail = _redact_values(init_resp.text[:300], [yt_token])
                        return PublishResult(
                            artifact_id=artifact.id,
                            platform=PlatformId.YOUTUBE,
                            connector_mode=ConnectorMode.OFFICIAL_API,
                            success=False,
                            status="failed",
                            destination="https://www.googleapis.com/upload/youtube/v3/videos",
                            message=(
                                f"YouTube resumable upload init failed "
                                f"(HTTP {init_resp.status_code}): {safe_detail}"
                            ),
                        )
                    upload_url = init_resp.headers.get("Location")
                    if upload_url:
                        parsed_upload = urlparse(upload_url)
                        upload_host = (parsed_upload.hostname or "").lower()
                        if parsed_upload.scheme != "https" or not (
                            upload_host == "googleapis.com" or upload_host.endswith(".googleapis.com")
                        ):
                            return PublishResult(
                                artifact_id=artifact.id,
                                platform=PlatformId.YOUTUBE,
                                connector_mode=ConnectorMode.OFFICIAL_API,
                                success=False,
                                status="failed",
                                destination="https://www.googleapis.com/upload/youtube/v3/videos",
                                message="YouTube resumable upload rejected untrusted Location redirect host.",
                            )
                        put_resp = await client.put(
                            upload_url,
                            headers={
                                "Authorization": f"Bearer {yt_token}",
                                "Content-Type": video_asset.mime_type or "video/mp4",
                            },
                            content=video_bytes,
                        )
                        if put_resp.status_code >= 400:
                            safe_detail = _redact_values(put_resp.text[:300], [yt_token])
                            return PublishResult(
                                artifact_id=artifact.id,
                                platform=PlatformId.YOUTUBE,
                                connector_mode=ConnectorMode.OFFICIAL_API,
                                success=False,
                                status="failed",
                                destination="https://www.googleapis.com/upload/youtube/v3/videos",
                                message=(
                                    f"YouTube media upload failed "
                                    f"(HTTP {put_resp.status_code}): {safe_detail}"
                                ),
                            )
                        body = put_resp.json() if put_resp.text.strip() else {}
                    else:
                        body = init_resp.json() if init_resp.text.strip() else {}
                else:
                    resp = await client.post(
                        "https://www.googleapis.com/youtube/v3/videos",
                        params={"part": "snippet,status"},
                        headers=headers,
                        json=metadata_payload,
                    )
                    if resp.status_code >= 400:
                        safe_detail = _redact_values(resp.text[:300], [yt_token])
                        return PublishResult(
                            artifact_id=artifact.id,
                            platform=PlatformId.YOUTUBE,
                            connector_mode=ConnectorMode.OFFICIAL_API,
                            success=False,
                            status="failed",
                            destination="https://www.googleapis.com/youtube/v3/videos",
                            message=(
                                f"YouTube Data API v3 draft call failed "
                                f"(HTTP {resp.status_code}): {safe_detail}"
                            ),
                        )
                    body = resp.json() if resp.text.strip() else {}

                video_id = str(body.get("id") or "yt_draft")
                return PublishResult(
                    artifact_id=artifact.id,
                    platform=PlatformId.YOUTUBE,
                    connector_mode=ConnectorMode.OFFICIAL_API,
                    success=True,
                    status="published_draft",
                    destination=f"https://studio.youtube.com/video/{video_id}/edit",
                    message=f"Uploaded YouTube private draft (video_id={video_id}) via Data API v3.",
                )
        except Exception as exc:
            safe_err = _redact_values(f"{type(exc).__name__}: {exc}", [yt_token])
            return PublishResult(
                artifact_id=artifact.id,
                platform=PlatformId.YOUTUBE,
                connector_mode=ConnectorMode.OFFICIAL_API,
                success=False,
                status="failed",
                destination="https://www.googleapis.com/youtube/v3/videos",
                message=f"YouTube Data API v3 request error: {safe_err}",
            )

    async def fetch_metrics(self) -> AccountMetrics:
        """Fetch live YouTube channel statistics when ``YOUTUBE_ACCESS_TOKEN`` is active."""
        yt_token = self._get_secret("YOUTUBE_ACCESS_TOKEN")
        if not (self.live_api and yt_token):
            return await super().fetch_metrics()

        try:
            async with self._make_http_client() as client:
                resp = await client.get(
                    "https://www.googleapis.com/youtube/v3/channels",
                    params={"part": "snippet,statistics", "mine": "true"},
                    headers={"Authorization": f"Bearer {yt_token}"},
                )
                if resp.status_code >= 400:
                    return await super().fetch_metrics()
                data = resp.json()
                items = data.get("items") or []
                if not items:
                    return await super().fetch_metrics()
                channel = items[0]
                snippet = channel.get("snippet") or {}
                stats = channel.get("statistics") or {}
                return AccountMetrics(
                    platform=PlatformId.YOUTUBE,
                    account_name=str(snippet.get("title") or "YouTube Creator"),
                    account_handle=str(snippet.get("customUrl") or "@youtube_creator"),
                    connected=True,
                    connector_mode=ConnectorMode.OFFICIAL_API,
                    followers=int(stats.get("subscriberCount") or 0),
                    total_views_30d=int(stats.get("viewCount") or 0),
                    published_posts_count=int(stats.get("videoCount") or 0),
                )
        except Exception:
            return await super().fetch_metrics()


CONNECTOR_CLASSES: dict[PlatformId, type[BasePlatformConnector]] = {
    PlatformId.ZHIHU: ZhihuConnector,
    PlatformId.XIAOHONGSHU: XiaohongshuConnector,
    PlatformId.BILIBILI: BilibiliConnector,
    PlatformId.X: XConnector,
    PlatformId.CSDN: CsdnConnector,
    PlatformId.WECHAT_MP: WechatMpConnector,
    PlatformId.XIAOYUZHOU: XiaoyuzhouConnector,
    PlatformId.YOUTUBE: YoutubeConnector,
}


def create_platform_connector(
    platform: PlatformId | str,
    secret_getter: Callable[[str], str | None] | None = None,
    live_api: bool = False,
    http_transport: httpx.AsyncBaseTransport | None = None,
    spec: PlatformSpec | None = None,
) -> BasePlatformConnector:
    """Instantiate the concrete connector for ``platform``."""
    platform_id = platform if isinstance(platform, PlatformId) else PlatformId(platform)
    cls = CONNECTOR_CLASSES[platform_id]
    return cls(
        secret_getter=secret_getter,
        live_api=live_api,
        http_transport=http_transport,
        spec=spec,
    )
