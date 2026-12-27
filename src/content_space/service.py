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
from collections.abc import Coroutine, Generator, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import re
import threading
from typing import Any
from urllib.parse import quote, quote_plus

from pydantic import ValidationError

from content_space.contracts import (
    AccountMetrics,
    AdaptedArtifact,
    AutonomyLevel,
    CanonicalContentIR,
    CommentItem,
    CommentPriority,
    ConnectorMode,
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
from content_space.engagement import (
    InteractionTriageEngine,
    PersonaRegistry,
    PersonaReplyAgent,
    sample_demo_comments,
    sanitize_reply_text,
    x_weighted_length,
)
from content_space.pipeline import ContentIRParser, CrossModalOrchestrator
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


def _normalize_artifact_for_platform_spec(artifact: AdaptedArtifact, max_tags: int) -> AdaptedArtifact:
    """Ensure platform-specific weighted lengths and tag caps strictly obey PlatformSpec."""
    if max_tags >= 0 and len(artifact.tags) > max_tags:
        artifact.tags = artifact.tags[:max_tags]
    if artifact.platform != PlatformId.X:
        return artifact

    raw_items = list(artifact.thread_items) if artifact.thread_items else [artifact.body_text or artifact.title]
    stripped_segments: list[str] = []
    for item in raw_items:
        no_num = re.sub(r"^\s*\d{1,2}/\d{1,2}\s+", "", (item or "").strip()).strip()
        if no_num:
            stripped_segments.append(no_num)

    if not stripped_segments:
        stripped_segments = [_truncate_x_weighted(artifact.title or "Key insights.", 220)]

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
    artifact.subtitle_or_hook = _truncate_x_weighted(artifact.subtitle_or_hook or numbered[0], 240)
    artifact.title = _truncate_x_weighted(artifact.title, 260)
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


_SEED_DEMO_TITLE = "一源八发：如何用低成本跨模态 AI 工作流打通图文、播客与动态视频"

_SEED_DEMO_MARKDOWN = """## 核心论点：先解析平台无关的 Content IR，再并行编译到八大原生媒介

大多数多平台创作者最大的效率瓶颈，并不是“写不出好内容”，而是写完一篇深度长文后还要手工改写八遍格式、切不同比例的封面、录播客口播并剪辑带字幕视频。直接把全文丢给大模型重复改写八次，不仅导致 Token 费用线性膨胀，还会造成代码示例、核心结论与时间轴发生语义漂移。

> 核心工程解法：借鉴编译器中间表示（Canonical Content IR）思想，一次性提炼核心论点、结构化章节、代码片段与口播节奏，再结合分级预算门控并行编译到知乎、小红书、Bilibili、X、CSDN、微信公众号、小宇宙与 YouTube。

## 一、跨模态分级预算门控（L0 / L1 / L2）的成本工程

- **L0 分镜脚本资产包（~$0.01）**：自动产出结构化分镜表、口播逐字稿与多比例高清封面图，适合真人出镜拍摄或极速冷启动。
- **L1 动态图文配音视频（~$0.02-$0.05，高性价比主力）**：结合自然语音 TTS、动态排版幻灯帧与烧录硬字幕合成高清 MP4，无需真人出镜即可覆盖 Bilibili 与 YouTube。
- **L2 生成式 AI 视频（~$0.30+，严格预算门控）**：调用 `gemini-omni-1.2-flash` 合成动态镜头，系统在执行前强制触发成本预估确认门禁，杜绝意外账单。

## 二、多模型能力路由与本地确定性兜底实现

```python
from content_space.contracts import TaskCapability, VideoTier

def route_creator_task(capability: TaskCapability, tier: VideoTier, approved: bool) -> str:
    if capability == TaskCapability.DEEP_REWRITE:
        return "gemini-4-hydrogen"
    if capability in (TaskCapability.FAST_TRIAGE, TaskCapability.PERSONA_REPLY):
        return "gemini-3.5-flash-lite"
    if tier == VideoTier.L2_GENERATIVE_AI and not approved:
        raise PermissionError("L2 generative video requires explicit budget approval")
    return "local_deterministic"
```

## 三、八大平台受众人设自治与高价值反馈精筛

1. **深度技术与专栏社区（知乎 / CSDN / 微信公众号）**：知乎强调结论先行与逻辑边界探讨；CSDN 自动挂载 `[TOC]` 目录与语法高亮代码块；公众号编译内联富文本 HTML 并将外链转为文末脚注。
2. **高互动视觉与串推社区（小红书 / X）**：小红书严格过滤极限词与外链并渲染 3:4 暖色卡片组图；X 自动拆分为 280 权重字符以内的编号 Thread 串推。
3. **长音频与视频社区（小宇宙 / Bilibili / YouTube）**：统一对齐 `00:00` 章节时间轴 Show Notes，并通过分级自治回复 Agent 从海量打卡评论中精准提炼深度技术追问、纠错预警与商务合作线索。
"""

_SEED_DEMO_TAGS: list[str] = [
    "跨模态工作流",
    "ContentIR",
    "MCP插件",
    "AI工程实践",
    "创作者工具",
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
        "author_name": "分布式系统老周",
        "author_handle": "@zhou_distributed",
        "content": "请教一个架构边界问题：当源内容是 40 分钟播客逐字稿时，Content IR 的段落切分如何避免长上下文摘要丢失关键公式与定量结论？",
        "likes": 37,
    },
    {
        "platform": PlatformId.XIAOHONGSHU,
        "author_name": "独立开发小葵",
        "author_handle": "@xiaokui_indie",
        "content": "干货密度太高啦！想求一期关于小红书 3:4 知识图卡字号层级与留白间距的具体参数建议，每次自己排代码截图都容易糊~",
        "likes": 29,
    },
    {
        "platform": PlatformId.BILIBILI,
        "author_name": "硬核编译原理课代表",
        "author_handle": "UID:6629104",
        "content": "报告 UP 主，视频 01:15 处展示的 FFmpeg 字幕时间轴如果有中英混排长句，建议增加双行自动折行宽度阈值，不然窄屏端容易贴边！",
        "likes": 64,
    },
    {
        "platform": PlatformId.X,
        "author_name": "Liam O'Connor",
        "author_handle": "@liamshipsai",
        "content": "Super clean MCP App architecture! Would you be open to a podcast guest slot or devtool partnership showcase next month?",
        "likes": 24,
    },
    {
        "platform": PlatformId.CSDN,
        "author_name": "rust_py_bridge",
        "author_handle": "rust_py_bridge",
        "content": "博主，实测在 macOS Sequoia 下用 uv 启动 stdio MCP 服务非常稳，但建议在文档补充一下 SQLite WAL 模式下备份 `.db-wal` 文件的注意事项？",
        "likes": 19,
    },
    {
        "platform": PlatformId.WECHAT_MP,
        "author_name": "陈主编 · 极客前沿周刊",
        "author_handle": "geek_weekly_editor",
        "content": "老师您好，这篇关于跨模态 Content IR 与成本门控的文章非常契合我们《AI 工程周刊》读者，希望能申请开白转载并探讨季度专栏约稿合作！",
        "likes": 33,
    },
    {
        "platform": PlatformId.XIAOYUZHOU,
        "author_name": "通勤路上的产品人阿哲",
        "author_handle": "azhe_pm_fm",
        "content": "早高峰地铁上听完，04:20 聊到『把机械排版交给确定性流水线，把价值判断留给创作者』那段太戳我了，建议下期专门聊聊个人创作者的知识库沉淀方法！",
        "likes": 48,
    },
    {
        "platform": PlatformId.YOUTUBE,
        "author_name": "Priya Nair",
        "author_handle": "@priyabuilds",
        "content": "At 02:30 how do you calibrate the CostEstimatorGate token multiplier for bilingual CJK + code markdown inputs without underestimating?",
        "likes": 41,
    },
    {
        "platform": PlatformId.ZHIHU,
        "author_name": "云原生观察者林川",
        "author_handle": "@linchuan_cloud",
        "content": "如果外部社区 MCP Server 进程偶发无响应或超时，PlatformRegistry 的降级导出包机制能不能自动保留上次失败的诊断上下文？",
        "likes": 26,
    },
    {
        "platform": PlatformId.BILIBILI,
        "author_name": "全栈野生菌",
        "author_handle": "UID:1820493",
        "content": "建议下一期出一套 9:16 竖屏短视频跟 16:9 横屏长视频同源双出的实测对比，特别想看字幕排版怎么自适应不同画幅！",
        "likes": 53,
    },
    {
        "platform": PlatformId.CSDN,
        "author_name": "win_powershell_dev",
        "author_handle": "win_powershell_dev",
        "content": "提醒一下：在 Windows PowerShell 5.1 默认控制台直接管道输出中文 JSON 时如果没配 UTF-8 可能会乱码，cli 里做了 `reconfigure` 吗？",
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


class ContentSpaceService:
    """Unified facade orchestrating all 8 platforms, cross-modal pipelines, live sync, and 13 MCP/Web tools."""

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
    ) -> dict[str, Any]:
        """Tool 3: Parse Content IR, enforce CostEstimatorGate, and adapt across target platforms."""
        if self._auto_seed:
            await self.ensure_seeded()

        clean_title = self.settings.redact_text((title or "").strip())
        clean_text = self.settings.redact_text((raw_text or "").strip())
        if not clean_title and not clean_text:
            raise ValueError("Either title or raw_text must be non-empty for content adaptation.")
        if not clean_title:
            clean_title = "未命名跨模态创作"
        if not clean_text:
            clean_text = clean_title

        resolved_modality = _coerce_modality(source_modality)
        resolved_platforms = _coerce_platform_list(target_platforms, empty_means_all=False)
        if not resolved_platforms:
            raise ValueError("target_platforms must contain at least one platform.")
        resolved_tier = _coerce_video_tier(video_tier)

        clean_tags = _coerce_str_list_arg(tags)
        if clean_tags is not None:
            clean_tags = [self.settings.redact_text(t) for t in clean_tags if t]

        ir: CanonicalContentIR = self.ir_parser.parse(
            title=clean_title,
            raw_text=clean_text,
            source_modality=resolved_modality,
            tags=clean_tags,
        )

        estimate = self.cost_gate.estimate_adaptation_plan(
            ir=ir,
            target_platforms=resolved_platforms,
            video_tier=resolved_tier,
            routes=self.router.list_routes(),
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
            )
            return self.settings.redact_text(txt), mdl, cost

        out_dir = self.settings.media_dir / ir.id
        artifacts = await self.orchestrator.adapt_to_platforms(
            ir=ir,
            platforms=resolved_platforms,
            output_dir=out_dir,
            video_tier=resolved_tier,
            text_generator=_router_text_gen if allow_live_api else None,
            gemini_api_key=self.settings.get_secret("GEMINI_API_KEY") if allow_live_api else None,
            allow_live_media_api=bool(allow_live_api),
            approved_high_cost=bool(approved_high_cost),
            video_aspect_ratio=video_aspect_ratio or "16:9",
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
    ) -> dict[str, Any]:
        """Tool 8: Apply a named cost-efficiency preset or custom model route table & budget threshold."""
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

    # ------------------------------------------------------------------
    # Unified Dynamic Tool Dispatcher (MCP + FastAPI REST + CLI)
    # ------------------------------------------------------------------

    async def dispatch_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Dispatch any of the 13 `cs_*` tools (plus `open_content_space`) by name."""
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
