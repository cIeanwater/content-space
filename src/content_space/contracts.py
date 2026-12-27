"""Shared domain contracts, schemas, enums, and protocols across all Content Space modules.

All Swarm feature branches import these canonical definitions to guarantee seamless integration.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    """Generate a compact prefixed unique identifier."""
    return f"{prefix}_{uuid4().hex[:12]}"


class PlatformId(str, Enum):
    """The 8 first-class content platforms supported out of the box (extensible via MCP)."""

    ZHIHU = "zhihu"
    XIAOHONGSHU = "xiaohongshu"
    BILIBILI = "bilibili"
    X = "x"
    CSDN = "csdn"
    WECHAT_MP = "wechat_mp"
    XIAOYUZHOU = "xiaoyuzhou"
    YOUTUBE = "youtube"


class Modality(str, Enum):
    """Content modalities supported by the Canonical Content IR and Cross-Modal DAG."""

    ARTICLE_MARKDOWN = "article_markdown"
    RICH_HTML = "rich_html"
    VISUAL_CARDS = "visual_cards"
    MICRO_POST_THREAD = "micro_post_thread"
    AUDIO_PODCAST = "audio_podcast"
    VIDEO_LANDSCAPE = "video_landscape"
    VIDEO_SHORT = "video_short"


class ConnectorMode(str, Enum):
    """How a platform adapter connects and publishes."""

    OFFICIAL_API = "official_api"          # Direct API draft/publish (e.g., YouTube, X, WeChat MP)
    EXPORT_BUNDLE = "export_bundle"        # One-click publish-ready assets & formatted copy pack
    EXTERNAL_MCP = "external_mcp"          # Delegated to an external platform MCP server
    BROWSER_ASSIST = "browser_assist"      # Semi-automated browser prefill hook (human final click)
    SANDBOX_MOCK = "sandbox_mock"          # Local dry-run simulation


class VideoTier(str, Enum):
    """Tiered cross-modal video production strategy with explicit cost control."""

    L0_SCRIPT_BUNDLE = "l0_script_bundle"  # Storyboard + voiceover script + cover image (~$0.01)
    L1_MOTION_SLIDES = "l1_motion_slides"  # TTS audio + dynamic rendered slide frames + burned subtitles MP4 (~$0.02-$0.05)
    L2_GENERATIVE_AI = "l2_generative_ai"  # Gemini Omni 1.2 Flash generative video clips + voiceover (~$0.30+, cost-gated)


class TaskCapability(str, Enum):
    """Task categories routed by the Multi-Model Router."""

    DEEP_REWRITE = "deep_rewrite"          # Long-form reasoning & platform adaptation
    FAST_TRIAGE = "fast_triage"            # Comment classification, risk scoring, short drafts
    PERSONA_REPLY = "persona_reply"        # Audience-tailored comment reply drafting
    IMAGE_GENERATION = "image_generation"  # Cover images & visual assets (Nano Banana / Pillow fallback)
    SPEECH_TTS = "speech_tts"              # Podcast & video voiceover synthesis (Gemini TTS / wave fallback)
    VIDEO_GENERATION = "video_generation"  # Generative AI B-roll / clips (Gemini Omni 1.2 Flash)


class AutonomyLevel(str, Enum):
    """Graded autonomy boundaries for the Platform Engagement / Reply Agent."""

    MANUAL_ONLY = "manual_only"            # Alert + draft only; never auto-send
    GRADED_APPROVAL = "graded_approval"    # Default: queue drafts + high-value alerts; auto-reply only safe whitelist rules
    AUTO_SAFE = "auto_safe"                # Auto-reply routine positive comments; escalate sensitive/VIP/business leads


class CommentPriority(str, Enum):
    """Triage urgency & value classification for incoming interactions."""

    CRITICAL_ALERT = "critical_alert"      # Controversial, PR risk, or urgent business inquiry -> immediate alert
    HIGH_VALUE = "high_value"              # Deep technical/reader question worth personal engagement
    ROUTINE_SAFE = "routine_safe"          # Friendly praise / simple interaction eligible for whitelist auto-reply
    LOW_NOISE = "low_noise"                # Emoji-only or spam/ignore


# =====================================================================
# 1. Canonical Content Intermediate Representation (Content IR)
# =====================================================================


class MediaAsset(BaseModel):
    """A media file or visual/audio/video asset attached to or derived from content."""

    id: str = Field(default_factory=lambda: new_id("asset"))
    kind: str = Field(description="image | audio | video | html | zip")
    path: str = Field(description="Local filesystem path or relative URI")
    mime_type: str = "application/octet-stream"
    width: int | None = None
    height: int | None = None
    duration_seconds: float | None = None
    caption: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class ContentSection(BaseModel):
    """Structured semantic block inside CanonicalContentIR (drives slides, podcast segments & video scenes)."""

    heading: str
    key_points: list[str] = Field(default_factory=list)
    body_markdown: str = ""
    code_snippet: str | None = None
    visual_prompt: str = ""
    narration_text: str = ""
    estimated_seconds: float = 8.0


class CanonicalContentIR(BaseModel):
    """Platform-agnostic source-of-truth representation of a creator's piece."""

    id: str = Field(default_factory=lambda: new_id("ir"))
    title: str
    core_thesis: str = ""
    raw_text: str = ""
    source_modality: Modality = Modality.ARTICLE_MARKDOWN
    source_platform: PlatformId | None = None
    tags: list[str] = Field(default_factory=list)
    target_audience: str = ""
    sections: list[ContentSection] = Field(default_factory=list)
    source_assets: list[MediaAsset] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


# =====================================================================
# 2. Cost Estimation Gate & Model Routing Contracts
# =====================================================================


class ModelRouteConfig(BaseModel):
    """Routing rule mapping a task capability (and optional platform override) to a provider & model."""

    capability: TaskCapability
    platform: PlatformId | None = None
    provider: str = Field(default="gemini", description="gemini | openai_compat | local_deterministic")
    model: str = Field(default="gemini-helium")
    fallback_model: str | None = "gemini-3.5-flash-lite"
    temperature: float = 0.7
    max_cost_usd: float = 0.25
    notes: str = ""


class CostLineItem(BaseModel):
    """Single step cost & latency estimate inside a cross-modal adaptation plan."""

    step_name: str
    target_platform: PlatformId | None = None
    capability: TaskCapability
    provider: str
    model: str
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0
    estimated_media_units: float = 0.0
    estimated_cost_usd: float = 0.0
    feasible: bool = True
    feasibility_note: str = ""


class CostEstimateReport(BaseModel):
    """Pre-flight feasibility & cost gate output before running expensive cross-modal tasks."""

    content_id: str
    video_tier: VideoTier = VideoTier.L1_MOTION_SLIDES
    total_estimated_cost_usd: float = 0.0
    budget_threshold_usd: float = 0.20
    requires_user_approval: bool = False
    approval_reason: str = ""
    items: list[CostLineItem] = Field(default_factory=list)


# =====================================================================
# 3. Platform Rules, Adapted Artifacts & Publishing Contracts
# =====================================================================


class PlatformSpec(BaseModel):
    """Declarative rule specification and constraints for a content platform."""

    id: PlatformId
    display_name: str
    primary_modality: Modality
    supported_modalities: list[Modality] = Field(default_factory=list)
    default_connector_mode: ConnectorMode = ConnectorMode.EXPORT_BUNDLE
    external_mcp_server: str | None = None
    title_max_length: int = 100
    body_max_length: int = 20000
    max_tags: int = 10
    cover_aspect_ratio: str = "16:9"
    allows_external_links: bool = True
    supports_markdown: bool = True
    formatting_notes: list[str] = Field(default_factory=list)
    forbidden_patterns: list[str] = Field(default_factory=list)


class AdaptedArtifact(BaseModel):
    """A platform-ready adapted content package ready for preview, export, or API/MCP publishing."""

    id: str = Field(default_factory=lambda: new_id("art"))
    content_id: str
    platform: PlatformId
    modality: Modality
    title: str
    subtitle_or_hook: str = ""
    body_text: str = ""
    rendered_html: str = ""
    thread_items: list[str] = Field(default_factory=list, description="For X threads or Xiaohongshu slide captions")
    show_notes: str = Field(default="", description="For Xiaoyuzhou / YouTube chapters & timestamps")
    tags: list[str] = Field(default_factory=list)
    assets: list[MediaAsset] = Field(default_factory=list)
    validation_passed: bool = True
    validation_warnings: list[str] = Field(default_factory=list)
    connector_mode: ConnectorMode = ConnectorMode.EXPORT_BUNDLE
    publish_status: str = Field(default="draft", description="draft | ready | exported | published_draft | published | failed")
    external_url_or_path: str = ""
    model_used: str = ""
    actual_cost_usd: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)


class PublishResult(BaseModel):
    """Outcome of publishing or exporting an AdaptedArtifact through a PlatformConnector."""

    artifact_id: str
    platform: PlatformId
    connector_mode: ConnectorMode
    success: bool
    status: str
    destination: str = Field(default="", description="Remote URL, draft ID, or local bundle directory path")
    message: str = ""
    manual_next_steps: list[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=utc_now_iso)


# =====================================================================
# 4. Audience Persona, Engagement Triage & Account Analytics Contracts
# =====================================================================


class PlatformPersona(BaseModel):
    """Audience profile, voice guidelines, and auto-reply rules for a specific platform."""

    platform: PlatformId
    audience_profile: str
    tone_keywords: list[str] = Field(default_factory=list)
    style_instructions: str
    signature_phrases: list[str] = Field(default_factory=list)
    taboo_phrases: list[str] = Field(default_factory=list)
    autonomy_level: AutonomyLevel = AutonomyLevel.GRADED_APPROVAL
    auto_reply_whitelist_patterns: list[str] = Field(default_factory=list)
    escalation_keywords: list[str] = Field(default_factory=list)


class CommentItem(BaseModel):
    """An incoming user comment, mention, or DM from one of the 8 platforms."""

    id: str = Field(default_factory=lambda: new_id("cmt"))
    platform: PlatformId
    post_title: str = ""
    post_id: str = ""
    author_name: str
    author_handle: str = ""
    content: str
    likes: int = 0
    created_at: str = Field(default_factory=utc_now_iso)


class ReplyDraft(BaseModel):
    """Triaged interaction with AI-generated persona-specific reply draft and approval status."""

    id: str = Field(default_factory=lambda: new_id("rpl"))
    comment: CommentItem
    priority: CommentPriority = CommentPriority.ROUTINE_SAFE
    sentiment_score: float = 0.5
    risk_score: float = 0.0
    triage_reason: str = ""
    should_notify_creator: bool = False
    suggested_reply: str = ""
    alternative_reply: str = ""
    status: str = Field(default="pending_review", description="pending_review | auto_sent | approved_sent | ignored")
    model_used: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class AccountMetrics(BaseModel):
    """Unified account & content performance snapshot for one platform."""

    platform: PlatformId
    account_name: str
    account_handle: str = ""
    connected: bool = False
    connector_mode: ConnectorMode = ConnectorMode.EXPORT_BUNDLE
    followers: int = 0
    followers_delta_7d: int = 0
    total_views_30d: int = 0
    total_likes_30d: int = 0
    total_comments_30d: int = 0
    pending_replies_count: int = 0
    published_posts_count: int = 0
    top_recent_post: str = ""
    updated_at: str = Field(default_factory=utc_now_iso)


# =====================================================================
# 5. Pluggable Platform Connector Protocol
# =====================================================================


@runtime_checkable
class PlatformConnectorProtocol(Protocol):
    """Standard interface every built-in or external-MCP platform connector implements."""

    spec: PlatformSpec

    def validate(self, artifact: AdaptedArtifact) -> list[str]:
        """Return validation warning strings against platform length/format/compliance rules."""
        ...

    async def publish_or_export(self, artifact: AdaptedArtifact, export_root: str) -> PublishResult:
        """Publish via API, delegate to external MCP, or emit a publish-ready local asset bundle."""
        ...

    async def fetch_metrics(self) -> AccountMetrics:
        """Fetch live or cached/simulated account analytics snapshot."""
        ...
