"""Cost-efficient Multi-Model Router & Calibrated Decisions Engine for Content Space.

Routes capabilities (`DEEP_REWRITE`, `FAST_TRIAGE`, `PERSONA_REPLY`, `IMAGE_GENERATION`,
`SPEECH_TTS`, `VIDEO_GENERATION`) with optional per-platform overrides across:
- Cost-first Gemini Interactions API models (`gemini-4-hydrogen` + `gemini-3.5-flash-lite`
  out of the box, plus `gemini-helium`, `gemini-3.1-flash-lite`, `gemini-nano-banana-2.1`,
  `gemini-3.8-flash-lite-tts`, `gemini-omni-1.2-flash`)
- Gemini Decisions API (`gemini-decision-2` on `v1beta` via `client.decisions.create`,
  `$0.10 / 1M` input tokens and `$0.00` / 0 output tokens for calibrated `noul`, `choice`, `score`)
- Low-cost OpenAI-compatible models (`deepseek-chat`, `gpt-4o-mini`) with cross-provider failover
- 100% deterministic offline fallback (`cost = $0.00`) whenever live APIs are disabled
  or credentials/network are unavailable.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import httpx

from content_space.contracts import ModelRouteConfig, PlatformId, TaskCapability
from content_space.core.config import RuntimeSettings

if TYPE_CHECKING:
    from content_space.core.storage import ContentSpaceStore


# Transparent per-1M-token USD pricing (input_usd_per_1m, output_usd_per_1m)
# Prioritizes ultra-low-cost tiers while keeping realistic transparent estimates.
MODEL_TOKEN_RATES_PER_1M: dict[str, tuple[float, float]] = {
    # Ultra-low-cost Gemini Flash-Lite & Decisions models
    "gemini-decision-2": (0.10, 0.0),
    "gemini-decision-1": (0.10, 0.0),
    "gemini-3.1-flash-lite": (0.075, 0.30),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    # Cost-efficient Gemini general-purpose & reasoning models
    "gemini-4-hydrogen": (0.35, 1.40),
    "gemini-helium": (0.50, 2.00),
    "gemini-4-neon": (1.25, 5.00),
    "gemini-4-carbon": (2.00, 8.00),
    # Multimodal Gemini models (token component; media units priced in CostEstimatorGate)
    "gemini-nano-banana-2.1": (0.30, 1.20),
    "gemini-3.1-flash-lite-image": (0.15, 0.60),
    "gemini-nano-banana-3": (1.00, 4.00),
    "gemini-3.8-flash-lite-tts": (0.15, 0.60),
    "gemini-3.8-flash-tts": (0.35, 1.40),
    "gemini-omni-1.2-flash": (0.50, 2.00),
    # Cheap OpenAI-compatible & third-party text models
    "deepseek-chat": (0.14, 0.28),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    # Offline deterministic local fallback
    "local-fallback": (0.0, 0.0),
    "local_deterministic": (0.0, 0.0),
}

SUPPORTED_MODELS_CATALOG: list[dict[str, Any]] = [
    {
        "provider": "gemini",
        "model": "gemini-4-hydrogen",
        "tier": "cost_saver",
        "input_per_1m_usd": 0.35,
        "output_per_1m_usd": 1.40,
        "recommended_for": [TaskCapability.DEEP_REWRITE.value, TaskCapability.PERSONA_REPLY.value],
        "summary": "Default cost-first Gemini 4 model for high-volume 8-platform rewrites & persona replies.",
    },
    {
        "provider": "gemini",
        "model": "gemini-3.5-flash-lite",
        "tier": "ultra_saver",
        "input_per_1m_usd": 0.10,
        "output_per_1m_usd": 0.40,
        "recommended_for": [TaskCapability.FAST_TRIAGE.value, TaskCapability.PERSONA_REPLY.value],
        "summary": "Ultra-low-cost, high-throughput model for comment triage, risk scoring, and lightweight drafts.",
    },
    {
        "provider": "gemini",
        "model": "gemini-decision-2",
        "tier": "ultra_saver",
        "api_version": "v1beta",
        "input_per_1m_usd": 0.10,
        "output_per_1m_usd": 0.0,
        "recommended_for": [TaskCapability.FAST_TRIAGE.value],
        "summary": "Calibrated multimodal decision model (v1beta Decisions API: noul [0,1], choice, score; 0 output tokens).",
    },
    {
        "provider": "gemini",
        "model": "gemini-3.1-flash-lite",
        "tier": "ultra_saver",
        "input_per_1m_usd": 0.075,
        "output_per_1m_usd": 0.30,
        "recommended_for": [TaskCapability.FAST_TRIAGE.value],
        "summary": "Lowest-latency Flash-Lite option for high-frequency triage and tag extraction.",
    },
    {
        "provider": "gemini",
        "model": "gemini-helium",
        "tier": "balanced",
        "input_per_1m_usd": 0.50,
        "output_per_1m_usd": 2.00,
        "recommended_for": [TaskCapability.DEEP_REWRITE.value, TaskCapability.PERSONA_REPLY.value],
        "summary": "Higher-depth balanced option for nuanced cross-platform rewriting and persona replies.",
    },
    {
        "provider": "gemini",
        "model": "gemini-4-neon",
        "tier": "frontier_fast",
        "input_per_1m_usd": 1.25,
        "output_per_1m_usd": 5.00,
        "recommended_for": [TaskCapability.DEEP_REWRITE.value, TaskCapability.PERSONA_REPLY.value],
        "summary": "High-speed frontier Antigravity reasoning model for polished creator storytelling.",
    },
    {
        "provider": "gemini",
        "model": "gemini-4-carbon",
        "tier": "frontier_deep",
        "input_per_1m_usd": 2.00,
        "output_per_1m_usd": 8.00,
        "recommended_for": [TaskCapability.DEEP_REWRITE.value, TaskCapability.PERSONA_REPLY.value],
        "summary": "Deepest Antigravity flagship reasoning model for complex architecture & editorial polish.",
    },
    {
        "provider": "deepseek",
        "model": "deepseek-chat",
        "tier": "ultra_saver",
        "input_per_1m_usd": 0.14,
        "output_per_1m_usd": 0.28,
        "recommended_for": [TaskCapability.DEEP_REWRITE.value, TaskCapability.PERSONA_REPLY.value],
        "summary": "Ultra-low-cost OpenAI-compatible bilingual model ideal for Chinese creator platforms.",
    },
    {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "tier": "cost_saver",
        "input_per_1m_usd": 0.15,
        "output_per_1m_usd": 0.60,
        "recommended_for": [TaskCapability.DEEP_REWRITE.value, TaskCapability.FAST_TRIAGE.value],
        "summary": "Low-cost OpenAI-compatible option for thread generation and quick triage.",
    },
    {
        "provider": "gemini",
        "model": "gemini-nano-banana-2.1",
        "tier": "balanced",
        "input_per_1m_usd": 0.30,
        "output_per_1m_usd": 1.20,
        "recommended_for": [TaskCapability.IMAGE_GENERATION.value],
        "summary": "High-efficiency cover and Xiaohongshu card image generation (optional over $0 Pillow cards).",
    },
    {
        "provider": "gemini",
        "model": "gemini-3.8-flash-lite-tts",
        "tier": "cost_saver",
        "input_per_1m_usd": 0.15,
        "output_per_1m_usd": 0.60,
        "recommended_for": [TaskCapability.SPEECH_TTS.value],
        "summary": "Cost-efficient podcast & motion-slide video voiceover synthesis.",
    },
    {
        "provider": "gemini",
        "model": "gemini-omni-1.2-flash",
        "tier": "premium_gated",
        "input_per_1m_usd": 0.50,
        "output_per_1m_usd": 2.00,
        "recommended_for": [TaskCapability.VIDEO_GENERATION.value],
        "summary": "Generative AI video synthesis (L2 tier, strictly gated by CostEstimatorGate).",
    },
]

_DEPRECATED_GEMINI_PREFIXES: tuple[str, ...] = ("gemini-1.", "gemini-2.")
_DEPRECATED_GEMINI_EXACT: frozenset[str] = frozenset({"gemini-4-argon"})

DEFAULT_MODEL_MODE_CONFIG: dict[str, str] = {
    "mode": "antigravity",
    "model": "gemini-4-hydrogen",
    "thinking_level": "medium",
}

ANTIGRAVITY_MODEL_ALIASES: dict[str, str] = {
    "carbon": "gemini-4-carbon",
    "neon": "gemini-4-neon",
    "helium": "gemini-helium",
    "gemini-4-helium": "gemini-helium",
    "hydrogen": "gemini-4-hydrogen",
    "flash-lite": "gemini-3.5-flash-lite",
    "flash_lite": "gemini-3.5-flash-lite",
}

VALID_ANTIGRAVITY_MODELS: frozenset[str] = frozenset(
    {
        "gemini-4-carbon",
        "gemini-4-neon",
        "gemini-helium",
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
    }
)

THINKING_LEVEL_UI_TO_SDK: dict[str, str] = {
    "low": "minimal",
    "minimal": "minimal",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
}

_THINKING_LEVEL_ALIASES: dict[str, str] = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "x-high": "xhigh",
    "x_high": "xhigh",
    "extra_high": "xhigh",
}


def resolve_antigravity_model(model: str | None, default: str = "gemini-4-hydrogen") -> str:
    """Resolve human-friendly Antigravity model aliases (`carbon`, `neon`, `helium`, `hydrogen`) or exact IDs."""
    if model is None or not str(model).strip():
        return default
    raw = str(model).strip().lower()
    for prefix in ("antigravity:", "antigravity/", "antigravity-", "antigravity "):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :].strip()
            break
    mapped = ANTIGRAVITY_MODEL_ALIASES.get(raw, raw)
    if mapped in VALID_ANTIGRAVITY_MODELS:
        return mapped
    valid_display = ", ".join(["carbon", "neon", "helium", "hydrogen", *sorted(VALID_ANTIGRAVITY_MODELS)])
    raise ValueError(f"Unsupported Antigravity model {model!r}. Expected one of: {valid_display}")


def normalize_thinking_level(level: str | None, default: str = "medium") -> str:
    """Normalize thinking intensity to canonical UI config level (`low`, `medium`, `high`, or `xhigh`)."""
    if level is None or not str(level).strip():
        return default
    raw = str(level).strip().lower()
    mapped = _THINKING_LEVEL_ALIASES.get(raw)
    if mapped is not None:
        return mapped
    raise ValueError(f"Unsupported thinking_level {level!r}. Expected 'low', 'medium', 'high', or 'xhigh'.")


def map_thinking_level_for_sdk(level: str | None) -> str | None:
    """Map UI thinking level to `google.genai` `generation_config.thinking_level` (`low` -> `minimal`, `xhigh` -> `high`)."""
    if level is None or not str(level).strip():
        return None
    canonical = normalize_thinking_level(level)
    return THINKING_LEVEL_UI_TO_SDK[canonical]

_RE_PROTECTED_SPANS = re.compile(r"(```[\s\S]*?```|`[^`\n]+`|https?://\S+)")
_RE_CJK_CHAR = re.compile(r"[\u4e00-\u9fff]")
_RE_CJK_TO_ASCII = re.compile(r"([\u4e00-\u9fff])([A-Za-z0-9$])")
_RE_ASCII_TO_CJK = re.compile(r"([A-Za-z0-9%])([\u4e00-\u9fff])")
_RE_CJK_SPACE_CJK = re.compile(r"([\u4e00-\u9fff])[ \t]+([\u4e00-\u9fff])")
_RE_SPACE_BEFORE_CJK_PUNCT = re.compile(r"[ \t]+([，。！？；：、）》」』】])")
_RE_SPACE_AFTER_CJK_OPEN = re.compile(r"([（《「『【])[ \t]+")
_RE_MULTI_BLANK_LINES = re.compile(r"\n{3,}")


class DecisionAnswer(dict[str, Any]):
    """Normalized calibrated answer from `gemini-decision-2` (`noul`, `choice`, or `score`).

    Supports both dictionary lookup (`ans["noul"]`, `ans["confidence"]`) and SDK-style
    attribute access (`ans.noul`, `ans.choice`, `ans.score`, `ans.confidence`, `ans.probabilities`)
    while remaining 100% `isinstance(..., dict)` and JSON-serializable.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"DecisionAnswer has no field {name!r}") from exc


def _infer_provider_for_model(model_name: str, default_provider: str = "gemini") -> str:
    """Infer execution provider from a model identifier (enables cross-provider `fallback_model`)."""
    low = model_name.strip().lower()
    if low in ("local-fallback", "local_deterministic"):
        return "local_deterministic"
    if low in ANTIGRAVITY_MODEL_ALIASES or low in VALID_ANTIGRAVITY_MODELS:
        return "gemini"
    if low.startswith(("gemini-", "gemma-", "lyria-", "models/genie-")):
        return "gemini"
    if low.startswith("deepseek"):
        return "deepseek"
    if low.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    if low.startswith("claude-"):
        return "anthropic"
    return default_provider.strip().lower() or "gemini"


def _sanitize_model_name(provider: str, model: str) -> str:
    """Guard against retired legacy Gemini 1.x / 2.x / 4-argon model identifiers case-insensitively."""
    cleaned = model.strip()
    low = cleaned.lower()
    if low in ANTIGRAVITY_MODEL_ALIASES:
        return ANTIGRAVITY_MODEL_ALIASES[low]
    effective_provider = _infer_provider_for_model(cleaned, provider)
    if effective_provider == "gemini" or low.startswith("gemini-"):
        if low.startswith(_DEPRECATED_GEMINI_PREFIXES) or low in _DEPRECATED_GEMINI_EXACT:
            return "gemini-helium"
        # Normalize uppercase GEMINI-* identifiers to canonical lowercase Gemini model strings
        if low.startswith("gemini-"):
            return low
    return cleaned


def sanitize_route_config(route: ModelRouteConfig) -> ModelRouteConfig:
    """Return a deep copy of `route` with canonical provider casing and retired models upgraded."""
    clean = route.model_copy(deep=True)
    clean.provider = clean.provider.strip().lower() or "gemini"
    clean.model = _sanitize_model_name(clean.provider, clean.model)
    if clean.fallback_model is not None:
        fb_stripped = clean.fallback_model.strip()
        if fb_stripped:
            fb_provider = _infer_provider_for_model(fb_stripped, clean.provider)
            clean.fallback_model = _sanitize_model_name(fb_provider, fb_stripped)
        else:
            clean.fallback_model = None
    return clean


def polish_cjk_typography(text: str) -> str:
    """Normalize CJK-ASCII spacing and full-width punctuation while protecting code blocks and URLs."""
    if not text:
        return text
    parts = _RE_PROTECTED_SPANS.split(text)
    polished_parts: list[str] = []
    for idx, segment in enumerate(parts):
        if idx % 2 == 1:
            # Protected code block, inline code, or URL
            polished_parts.append(segment)
            continue
        seg = _RE_CJK_SPACE_CJK.sub(r"\1\2", segment)
        # Run twice for consecutive CJK characters separated by spaces (e.g., "知 乎 专 栏")
        seg = _RE_CJK_SPACE_CJK.sub(r"\1\2", seg)
        seg = _RE_SPACE_BEFORE_CJK_PUNCT.sub(r"\1", seg)
        seg = _RE_SPACE_AFTER_CJK_OPEN.sub(r"\1", seg)
        seg = _RE_CJK_TO_ASCII.sub(r"\1 \2", seg)
        seg = _RE_ASCII_TO_CJK.sub(r"\1 \2", seg)
        polished_parts.append(seg)
    combined = "".join(polished_parts)
    return _RE_MULTI_BLANK_LINES.sub("\n\n", combined)


def _contains_cjk(text: str) -> bool:
    return bool(_RE_CJK_CHAR.search(text))


def estimate_tokens_from_text(text: str) -> int:
    """Estimate token count for mixed Chinese/English creator text."""
    if not text:
        return 0
    return max(1, int(len(text) * 0.55))


def estimate_text_cost_usd(model: str, input_tokens: int, output_tokens: int, provider: str = "gemini") -> float:
    """Calculate USD token cost using transparent per-1M model rates."""
    norm_provider = provider.strip().lower()
    norm_model = model.strip().lower()
    if norm_provider == "local_deterministic" or "(local-fallback)" in norm_model or norm_model == "local-fallback":
        return 0.0
    in_rate, out_rate = MODEL_TOKEN_RATES_PER_1M.get(norm_model, (0.50, 2.00))
    safe_in = max(0, int(input_tokens))
    safe_out = max(0, int(output_tokens))
    raw_cost = (safe_in * in_rate + safe_out * out_rate) / 1_000_000.0
    return round(raw_cost, 6)


def list_supported_models() -> list[dict[str, Any]]:
    """Return metadata for cost-efficient supported models."""
    return [dict(entry) for entry in SUPPORTED_MODELS_CATALOG]


def default_model_routes() -> list[ModelRouteConfig]:
    """Return default cost-first global model routes (`gemini-4-hydrogen` + `gemini-3.5-flash-lite`)."""
    return [
        ModelRouteConfig(
            capability=TaskCapability.DEEP_REWRITE,
            platform=None,
            provider="gemini",
            model="gemini-4-hydrogen",
            fallback_model="gemini-3.5-flash-lite",
            temperature=0.7,
            max_cost_usd=0.04,
            notes="Cost-first cross-platform deep rewrite (alternatives: gemini-helium, deepseek-chat, gpt-4o-mini)",
        ),
        ModelRouteConfig(
            capability=TaskCapability.FAST_TRIAGE,
            platform=None,
            provider="gemini",
            model="gemini-3.5-flash-lite",
            fallback_model="gemini-3.1-flash-lite",
            temperature=0.2,
            max_cost_usd=0.01,
            notes="Ultra-low-cost comment classification, sentiment & PR risk scoring (pairable with gemini-decision-2)",
        ),
        ModelRouteConfig(
            capability=TaskCapability.PERSONA_REPLY,
            platform=None,
            provider="gemini",
            model="gemini-4-hydrogen",
            fallback_model="gemini-3.5-flash-lite",
            temperature=0.65,
            max_cost_usd=0.02,
            notes="Cost-first audience-persona comment reply drafting with gemini-3.5-flash-lite fallback",
        ),
        ModelRouteConfig(
            capability=TaskCapability.IMAGE_GENERATION,
            platform=None,
            provider="gemini",
            model="gemini-nano-banana-2.1",
            fallback_model="gemini-3.1-flash-lite-image",
            temperature=0.7,
            max_cost_usd=0.05,
            notes="Cover & card visual generation (falls back to $0 local deterministic Pillow renderer)",
        ),
        ModelRouteConfig(
            capability=TaskCapability.SPEECH_TTS,
            platform=None,
            provider="gemini",
            model="gemini-3.8-flash-lite-tts",
            fallback_model=None,
            temperature=0.5,
            max_cost_usd=0.03,
            notes="Podcast & L1 motion-slide voiceover TTS (falls back to local deterministic WAV)",
        ),
        ModelRouteConfig(
            capability=TaskCapability.VIDEO_GENERATION,
            platform=None,
            provider="gemini",
            model="gemini-omni-1.2-flash",
            fallback_model=None,
            temperature=0.7,
            max_cost_usd=0.40,
            notes="L2 generative AI video clips (pre-flight gated by CostEstimatorGate)",
        ),
    ]


COST_EFFICIENT_MODEL_PRESETS: dict[str, str] = {
    "hydrogen_saver": "Gemini 4 Hydrogen + 3.5/3.1 Flash-Lite (default cost-first Gemini profile)",
    "balanced": "Gemini Helium + 4 Hydrogen / 3.5 Flash-Lite (higher reasoning depth preset)",
    "ultra_flash_lite": "Gemini 3.5/3.1 Flash-Lite across all text tasks (minimum Gemini token spend)",
    "deepseek_saver": "DeepSeek Chat for text/replies + Gemini Lite media (ultra-low-cost bilingual)",
    "openai_mini": "GPT-4o-mini for text/triage + Gemini Lite media",
    "offline_local": "100% deterministic local fallback ($0.00 zero API spend)",
}

_PRESET_ALIASES: dict[str, str] = {
    "default": "hydrogen_saver",
    "cost_first": "hydrogen_saver",
    "helium_balanced": "balanced",
}


def get_preset_routes(preset: str = "hydrogen_saver") -> list[ModelRouteConfig]:
    """Build a complete route configuration list for a named cost-efficiency preset."""
    raw_key = preset.strip().lower()
    key = _PRESET_ALIASES.get(raw_key, raw_key)
    if key not in COST_EFFICIENT_MODEL_PRESETS:
        valid = ", ".join(sorted(COST_EFFICIENT_MODEL_PRESETS.keys()))
        raise ValueError(f"Unknown model preset {preset!r}. Expected one of: {valid}")

    routes = default_model_routes()
    if key == "hydrogen_saver":
        return routes

    updated: list[ModelRouteConfig] = []
    for r in routes:
        item = r.model_copy(deep=True)
        if key == "balanced":
            if item.capability == TaskCapability.DEEP_REWRITE:
                item.model = "gemini-helium"
                item.fallback_model = "gemini-3.5-flash-lite"
                item.max_cost_usd = 0.05
            elif item.capability == TaskCapability.PERSONA_REPLY:
                item.model = "gemini-helium"
                item.fallback_model = "gemini-4-hydrogen"
        elif key == "ultra_flash_lite":
            if item.capability in (TaskCapability.DEEP_REWRITE, TaskCapability.PERSONA_REPLY):
                item.model = "gemini-3.5-flash-lite"
                item.fallback_model = "gemini-3.1-flash-lite"
            elif item.capability == TaskCapability.FAST_TRIAGE:
                item.model = "gemini-3.1-flash-lite"
                item.fallback_model = None
        elif key == "deepseek_saver":
            if item.capability in (
                TaskCapability.DEEP_REWRITE,
                TaskCapability.FAST_TRIAGE,
                TaskCapability.PERSONA_REPLY,
            ):
                item.provider = "deepseek"
                item.model = "deepseek-chat"
                item.fallback_model = "gemini-3.5-flash-lite"
        elif key == "openai_mini":
            if item.capability in (
                TaskCapability.DEEP_REWRITE,
                TaskCapability.FAST_TRIAGE,
                TaskCapability.PERSONA_REPLY,
            ):
                item.provider = "openai"
                item.model = "gpt-4o-mini"
                item.fallback_model = "gemini-3.5-flash-lite"
        elif key == "offline_local":
            item.provider = "local_deterministic"
            item.model = "local-fallback"
            item.fallback_model = None
        updated.append(item)
    return updated


def _extract_input_text_for_decisions(input_data: str | list[dict[str, Any]]) -> str:
    if isinstance(input_data, str):
        return input_data
    parts: list[str] = []
    for block in input_data:
        if isinstance(block, Mapping):
            txt = block.get("text")
            if isinstance(txt, str) and txt.strip():
                parts.append(txt.strip())
    return "\n".join(parts)


def _validate_and_normalize_decision_request(
    input_data: str | list[dict[str, Any]],
    questions: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Validate `gemini-decision-2` v1beta schema rules prior to dispatch."""
    if isinstance(input_data, list):
        for idx, block in enumerate(input_data):
            if not isinstance(block, Mapping):
                raise ValueError(f"Decision input block at index {idx} must be a dict")
            btype = str(block.get("type", "text")).strip().lower()
            resolution = block.get("resolution")
            if resolution is not None:
                res_str = str(resolution).strip().lower()
                if btype == "audio":
                    raise ValueError("Decision audio input blocks do not support 'resolution'")
                if res_str == "ultra_high" and btype != "image":
                    raise ValueError("resolution='ultra_high' is supported on image input blocks only")

    if not isinstance(questions, Mapping) or not (1 <= len(questions) <= 1000):
        raise ValueError("Decisions API requires between 1 and 1,000 questions")

    normalized: dict[str, dict[str, Any]] = {}
    for raw_qid, qspec in questions.items():
        qid = str(raw_qid).strip()
        if not qid:
            raise ValueError("Question identifier must be non-empty")
        if not isinstance(qspec, Mapping):
            raise ValueError(f"Question {qid!r} must be a mapping")

        qtype = str(qspec.get("type", "")).strip().lower()
        if qtype not in ("noul", "choice", "score"):
            raise ValueError(f"Question {qid!r} has unsupported type {qtype!r}; expected noul, choice, or score")

        instructions = qspec.get("instructions")
        if not instructions or (isinstance(instructions, str) and not instructions.strip()):
            raise ValueError(f"Question {qid!r} requires non-empty 'instructions'")

        clean_q: dict[str, Any] = {
            "type": qtype,
            "instructions": instructions.strip() if isinstance(instructions, str) else instructions,
        }

        if qtype == "noul":
            if "criteria" in qspec and qspec["criteria"] is not None:
                clean_q["criteria"] = dict(qspec["criteria"])
        elif qtype == "choice":
            criteria = qspec.get("criteria")
            if not isinstance(criteria, Mapping) or not (2 <= len(criteria) <= 255):
                raise ValueError(f"Choice question {qid!r} requires 'criteria' mapping with 2 to 255 options")
            clean_criteria: dict[str, str] = {}
            for opt_id, desc in criteria.items():
                clean_opt = str(opt_id).strip()
                if not clean_opt or clean_opt != str(opt_id):
                    raise ValueError(f"Choice option ID {opt_id!r} must be non-empty without surrounding whitespace")
                clean_criteria[clean_opt] = str(desc)
            clean_q["criteria"] = clean_criteria
        elif qtype == "score":
            criteria = qspec.get("criteria")
            if not isinstance(criteria, (list, tuple)) or not (2 <= len(criteria) <= 255):
                raise ValueError(f"Score question {qid!r} requires 'criteria' list with 2 to 255 ordered rubric levels")
            clean_levels = [str(level).strip() for level in criteria]
            if any(not lvl for lvl in clean_levels):
                raise ValueError(f"Score question {qid!r} rubric levels must be non-empty strings")
            clean_q["criteria"] = clean_levels

        normalized[qid] = clean_q
    return normalized


def _read_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _normalize_sdk_decision_answers(
    raw_answers: Any,
    clean_questions: dict[str, dict[str, Any]],
) -> dict[str, DecisionAnswer]:
    if not raw_answers:
        raise RuntimeError("Empty answers returned from Gemini Decisions API")

    normalized: dict[str, DecisionAnswer] = {}
    for qid, qspec in clean_questions.items():
        ans = raw_answers.get(qid) if isinstance(raw_answers, Mapping) else getattr(raw_answers, qid, None)
        if ans is None:
            raise RuntimeError(f"Missing answer for question {qid!r} in Gemini Decisions response")

        qtype = qspec["type"]
        if qtype == "noul":
            raw_noul = _read_field(ans, "noul")
            if raw_noul is None:
                raise RuntimeError(f"Missing 'noul' probability for question {qid!r}")
            # Gemini Decision 2 noul spans full [0.0, 1.0] (do NOT clamp to legacy [0.01, 0.99])
            noul_val = min(1.0, max(0.0, float(raw_noul)))
            raw_conf = _read_field(ans, "confidence")
            conf_val = (
                min(1.0, max(0.0, float(raw_conf)))
                if raw_conf is not None
                else round(max(noul_val, 1.0 - noul_val), 6)
            )
            normalized[qid] = DecisionAnswer(
                type="noul",
                noul=noul_val,
                confidence=conf_val,
            )
        elif qtype == "choice":
            choice_val = str(_read_field(ans, "choice", ""))
            if not choice_val:
                raise RuntimeError(f"Missing 'choice' value for question {qid!r}")
            raw_probs = _read_field(ans, "probabilities") or {}
            probs = {str(k): float(v) for k, v in dict(raw_probs).items()}
            raw_conf = _read_field(ans, "confidence")
            conf_val = (
                min(1.0, max(0.0, float(raw_conf)))
                if raw_conf is not None
                else (max(probs.values()) if probs else 1.0)
            )
            normalized[qid] = DecisionAnswer(
                type="choice",
                choice=choice_val,
                confidence=conf_val,
                probabilities=probs,
            )
        elif qtype == "score":
            raw_score = _read_field(ans, "score")
            if raw_score is None:
                raise RuntimeError(f"Missing 'score' value for question {qid!r}")
            score_val = float(raw_score)
            raw_probs = _read_field(ans, "probabilities") or {}
            probs = {str(k): float(v) for k, v in dict(raw_probs).items()}
            raw_legend = _read_field(ans, "legend")
            legend = (
                {str(k): str(v) for k, v in dict(raw_legend).items()}
                if raw_legend
                else {str(i): desc for i, desc in enumerate(qspec["criteria"])}
            )
            raw_conf = _read_field(ans, "confidence")
            conf_val = min(1.0, max(0.0, float(raw_conf))) if raw_conf is not None else 0.75
            normalized[qid] = DecisionAnswer(
                type="score",
                score=score_val,
                confidence=conf_val,
                probabilities=probs,
                legend=legend,
            )
    return normalized


class ModelRouter:
    """Multi-model capability & platform router with live API execution and deterministic offline fallback."""

    def __init__(
        self,
        settings: RuntimeSettings | None = None,
        routes: list[ModelRouteConfig] | None = None,
        store: ContentSpaceStore | None = None,
        *,
        thinking_level: str | None = None,
    ) -> None:
        self.settings: RuntimeSettings = settings if settings is not None else RuntimeSettings()
        self._store: ContentSpaceStore | None = store
        self.thinking_level: str | None = (
            normalize_thinking_level(thinking_level)
            if (thinking_level is not None and str(thinking_level).strip())
            else None
        )
        self._defaults_by_capability: dict[TaskCapability, ModelRouteConfig] = {
            r.capability: r for r in default_model_routes()
        }

        initial_routes: list[ModelRouteConfig]
        if routes is not None:
            initial_routes = routes
        elif store is not None:
            stored = store.list_routes()
            initial_routes = stored if stored else default_model_routes()
        else:
            initial_routes = default_model_routes()

        self._routes: list[ModelRouteConfig] = []
        self._route_index: dict[tuple[TaskCapability, PlatformId | None], ModelRouteConfig] = {}
        self._set_routes_internal(initial_routes)

    def _set_routes_internal(self, routes: list[ModelRouteConfig]) -> None:
        sanitized: list[ModelRouteConfig] = []
        index: dict[tuple[TaskCapability, PlatformId | None], ModelRouteConfig] = {}
        for route in routes:
            clean_route = sanitize_route_config(route)
            key = (clean_route.capability, clean_route.platform)
            index[key] = clean_route
        # Preserve clean insertion order over deduplicated keys
        for clean_route in index.values():
            sanitized.append(clean_route)
        self._routes = sanitized
        self._route_index = index

    @property
    def routes(self) -> list[ModelRouteConfig]:
        """Return a copy of active model route configurations."""
        return [r.model_copy(deep=True) for r in self._routes]

    def list_routes(self) -> list[ModelRouteConfig]:
        """Return all active model routes."""
        return self.routes

    def update_routes(self, routes: list[ModelRouteConfig]) -> None:
        """Update active routing table and persist to store if attached."""
        self._set_routes_internal(routes)
        if self._store is not None:
            self._store.save_routes(self._routes)

    def apply_preset(self, preset: str) -> list[ModelRouteConfig]:
        """Apply a named cost-efficiency preset (`hydrogen_saver`, `balanced`, `deepseek_saver`, `openai_mini`, etc.)."""
        preset_routes = get_preset_routes(preset)
        self.update_routes(preset_routes)
        return self.routes

    def resolve_route(
        self,
        capability: TaskCapability,
        platform: PlatformId | None = None,
    ) -> ModelRouteConfig:
        """Resolve platform-specific override route first, falling back to global capability route."""
        if platform is not None:
            override = self._route_index.get((capability, platform))
            if override is not None:
                return override.model_copy(deep=True)

        global_route = self._route_index.get((capability, None))
        if global_route is not None:
            return global_route.model_copy(deep=True)

        return self._defaults_by_capability[capability].model_copy(deep=True)

    def estimate_cost(
        self,
        prompt_chars: int,
        expected_output_chars: int,
        capability: TaskCapability = TaskCapability.DEEP_REWRITE,
        platform: PlatformId | None = None,
    ) -> float:
        """Estimate USD cost for a text generation request under the resolved route."""
        route = self.resolve_route(capability, platform)
        in_tok = max(1, int(prompt_chars * 0.55)) if prompt_chars > 0 else 0
        out_tok = max(1, int(expected_output_chars * 0.55)) if expected_output_chars > 0 else 0
        return estimate_text_cost_usd(route.model, in_tok, out_tok, provider=route.provider)

    def _has_credentials_for(self, provider: str, model_name: str) -> bool:
        norm = provider.strip().lower()
        low_model = model_name.strip().lower()
        if norm == "gemini":
            return self.settings.has_secret("GEMINI_API_KEY")
        if norm == "deepseek" or low_model.startswith("deepseek"):
            return self.settings.has_secret("DEEPSEEK_API_KEY") or (
                norm == "openai_compat" and self.settings.has_secret("OPENAI_API_KEY")
            )
        if norm in ("openai", "openai_compat"):
            return self.settings.has_secret("OPENAI_API_KEY")
        return False

    @staticmethod
    def _model_supports_thinking_config(model_name: str) -> bool:
        low = model_name.strip().lower()
        if any(tok in low for tok in ("nano-banana", "-image", "-tts", "decision", "omni-")):
            return False
        return True

    @staticmethod
    def _should_retry_without_generation_config(exc: Exception) -> bool:
        if isinstance(exc, TypeError):
            return True
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if code in (400, 422):
            return True
        msg = str(exc).lower()
        return any(
            cue in msg
            for cue in (
                "400",
                "422",
                "invalid_argument",
                "invalid argument",
                "thinking_level",
                "thinking",
                "generation_config",
                "unexpected keyword",
                "unsupported",
            )
        )

    def _call_gemini_sync(
        self,
        model_name: str,
        prompt: str,
        system_instruction: str,
        thinking_level: str | None = None,
    ) -> tuple[str, int, int]:
        from google import genai

        api_key = self.settings.get_secret("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")

        sdk_thinking = (
            map_thinking_level_for_sdk(thinking_level)
            if (thinking_level and self._model_supports_thinking_config(model_name))
            else None
        )

        client: Any = None
        redacted_err: str | None = None
        try:
            client = genai.Client(api_key=api_key)
            base_kwargs: dict[str, Any] = {
                "model": model_name,
                "input": prompt,
                "system_instruction": system_instruction or None,
            }
            if sdk_thinking is not None:
                try:
                    interaction = client.interactions.create(
                        **base_kwargs,
                        generation_config={"thinking_level": sdk_thinking},
                    )
                except Exception as cfg_exc:
                    if self._should_retry_without_generation_config(cfg_exc):
                        interaction = client.interactions.create(**base_kwargs)
                    else:
                        raise
            else:
                interaction = client.interactions.create(**base_kwargs)

            output_text = getattr(interaction, "output_text", None)
            if not isinstance(output_text, str) or not output_text.strip():
                output_text = None

            if not output_text:
                steps = getattr(interaction, "steps", None) or []
                collected: list[str] = []
                for step in reversed(steps):
                    if getattr(step, "type", None) == "model_output":
                        for part in getattr(step, "content", None) or []:
                            part_text = getattr(part, "text", None)
                            if isinstance(part_text, str) and part_text.strip():
                                collected.append(part_text)
                        if collected:
                            break
                output_text = "\n".join(collected)

            if not isinstance(output_text, str) or not output_text.strip():
                raise RuntimeError("Empty output_text from Gemini interaction")

            usage = getattr(interaction, "usage", None)
            in_tokens = (
                getattr(usage, "total_input_tokens", None)
                or getattr(usage, "input_tokens", None)
                or estimate_tokens_from_text(prompt + system_instruction)
            )
            out_tokens = (
                getattr(usage, "total_output_tokens", None)
                or getattr(usage, "output_tokens", None)
                or estimate_tokens_from_text(output_text)
            )
            return output_text.strip(), int(in_tokens), int(out_tokens)
        except Exception as exc:
            redacted_err = self.settings.redact_text(str(exc))
        finally:
            api_key = ""
            if client is not None:
                close_fn = getattr(client, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
        raise RuntimeError(redacted_err or "Gemini interaction failed")

    def _call_gemini_decisions_sync(
        self,
        model_name: str,
        input_data: str | list[dict[str, Any]],
        clean_questions: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, DecisionAnswer], int]:
        from google import genai

        api_key = self.settings.get_secret("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")

        client: Any = None
        redacted_err: str | None = None
        try:
            client = genai.Client(
                api_key=api_key,
                http_options={"api_version": "v1beta"},
            )
            decisions_surface = getattr(client, "decisions", None)
            if decisions_surface is None or not callable(getattr(decisions_surface, "create", None)):
                raise RuntimeError("Installed google-genai SDK does not expose v1beta client.decisions.create")

            result = decisions_surface.create(
                model=model_name,
                input=input_data,
                questions=clean_questions,
            )
            raw_answers = _read_field(result, "answers")
            normalized = _normalize_sdk_decision_answers(raw_answers, clean_questions)

            usage = _read_field(result, "usage")
            in_tokens = (
                _read_field(usage, "total_input_tokens")
                or _read_field(usage, "input_tokens")
                or estimate_tokens_from_text(
                    _extract_input_text_for_decisions(input_data) + str(clean_questions)
                )
            )
            return normalized, max(1, int(in_tokens))
        except Exception as exc:
            redacted_err = self.settings.redact_text(str(exc))
        finally:
            api_key = ""
            if client is not None:
                close_fn = getattr(client, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
        raise RuntimeError(redacted_err or "Gemini Decisions API call failed")

    async def _call_openai_compatible(
        self,
        provider: str,
        model_name: str,
        prompt: str,
        system_instruction: str,
        temperature: float,
    ) -> tuple[str, int, int]:
        is_deepseek = provider == "deepseek" or model_name.lower().startswith("deepseek")
        if is_deepseek:
            api_key = self.settings.get_secret("DEEPSEEK_API_KEY")
            if not api_key and provider == "openai_compat":
                api_key = self.settings.get_secret("OPENAI_API_KEY")
            base_url = self.settings.deepseek_base_url
        else:
            api_key = self.settings.get_secret("OPENAI_API_KEY")
            base_url = self.settings.openai_base_url

        if not api_key:
            raise RuntimeError("OpenAI-compatible API key is not configured")

        messages: list[dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        endpoint = f"{base_url.rstrip('/')}/chat/completions"
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
        }
        headers: dict[str, str] = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        redacted_err: str | None = None
        try:
            async with httpx.AsyncClient(timeout=45.0) as http_client:
                response = await http_client.post(endpoint, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()

            if not isinstance(data, Mapping):
                raise RuntimeError("Invalid JSON response from OpenAI-compatible endpoint")
            choices = data.get("choices") or []
            if not choices or not isinstance(choices[0], Mapping):
                raise RuntimeError("No choices returned from OpenAI-compatible endpoint")
            msg_obj = choices[0].get("message")
            content = msg_obj.get("content") if isinstance(msg_obj, Mapping) else ""
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("Empty content returned from OpenAI-compatible endpoint")

            usage = data.get("usage")
            usage_map = usage if isinstance(usage, Mapping) else {}
            in_tokens = usage_map.get("prompt_tokens") or estimate_tokens_from_text(prompt + system_instruction)
            out_tokens = usage_map.get("completion_tokens") or estimate_tokens_from_text(content)
            return content.strip(), int(in_tokens), int(out_tokens)
        except Exception as exc:
            redacted_err = self.settings.redact_text(str(exc))
        finally:
            headers.clear()
            api_key = ""
        raise RuntimeError(redacted_err or "OpenAI-compatible request failed")

    @staticmethod
    def _build_deterministic_fallback(
        prompt: str,
        system_instruction: str,
        capability: TaskCapability,
        platform: PlatformId | None,
    ) -> str:
        lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
        raw_first = lines[0] if lines else "Content Space Structured Draft"
        headline = re.sub(r"^(?:#+\s*|Title:\s*|标题[:：]\s*)", "", raw_first).strip()[:96] or raw_first[:96]
        points = [
            re.sub(r"^[-*•\d.)\s]+", "", ln).strip()
            for ln in lines[1:5]
            if re.sub(r"^[-*•\d.)\s]+", "", ln).strip()
        ]
        thesis = points[0][:160] if points else headline
        body_excerpt = "\n\n".join(points[:3])[:420] if points else headline
        plat_tag = platform.value if platform is not None else "universal"
        is_cjk = _contains_cjk(prompt) or _contains_cjk(system_instruction)

        if capability == TaskCapability.FAST_TRIAGE:
            low_p = prompt.lower()
            crisis_terms = (
                "投诉", "侵权", "抄袭", "骗", "垃圾", "封号", "商务合作",
                "scam", "lawsuit", "copyright", "crash", "sponsor", "urgent",
            )
            question_terms = (
                "?", "？", "请问", "如何", "怎么", "为什么", "源码", "架构", "对比",
                "how", "why", "what", "architecture", "benchmark",
            )
            if any(term in low_p for term in crisis_terms):
                prio, risk, sent = "critical_alert", 0.82, 0.20
            elif any(term in low_p for term in question_terms):
                prio, risk, sent = "high_value", 0.10, 0.72
            elif len(prompt.strip()) <= 6:
                prio, risk, sent = "low_noise", 0.01, 0.80
            else:
                prio, risk, sent = "routine_safe", 0.05, 0.78
            return (
                f"[Offline Triage | {plat_tag}] priority={prio}; risk={risk:.2f}; "
                f"sentiment={sent:.2f}; summary={headline}"
            )

        if capability == TaskCapability.PERSONA_REPLY:
            short_topic = headline[:64]
            if not is_cjk and platform in (PlatformId.X, PlatformId.YOUTUBE):
                if platform == PlatformId.X:
                    return (
                        f"Great point on \"{short_topic}\" — appreciate you sharing! "
                        "We'll publish follow-up benchmarks on this shortly."
                    )
                return (
                    f"Thanks for watching and bringing up \"{short_topic}\"! "
                    "Great observation — I'll pin a full breakdown in the chapter notes."
                )
            if not is_cjk:
                return (
                    f"Thanks for the thoughtful note on \"{short_topic}\"! "
                    "Really appreciate the feedback and will dive deeper in an upcoming post."
                )
            if platform == PlatformId.XIAOHONGSHU:
                out = f"太懂你说的「{short_topic}」啦！这点真的很关键，实操细节我也整理在置顶笔记里供参考～"
            elif platform == PlatformId.BILIBILI:
                out = f"感谢三连支持！你提到的「{short_topic}」非常到位，后续会结合实测数据继续展开。"
            elif platform in (PlatformId.ZHIHU, PlatformId.CSDN):
                out = f"感谢高质量探讨。关于「{short_topic}」，核心边界确实在工程权衡上，后续会补充实测数据与架构对照。"
            elif platform == PlatformId.XIAOYUZHOU:
                out = f"谢谢在评论区留下这段收听感受，「{short_topic}」也是我们录这期节目时最有共鸣的切面，下期继续聊。"
            else:
                out = f"感谢你的走心分享与提问！关于「{short_topic}」，这点非常关键，后续我们也会结合实测数据继续展开。"
            return polish_cjk_typography(out)

        if capability == TaskCapability.SPEECH_TTS:
            spoken = re.sub(r"[#*`>~_]+", " ", f"{headline}。{body_excerpt}")
            spoken = re.sub(r"\s+", " ", spoken).strip()
            return polish_cjk_typography(spoken) if is_cjk else spoken

        if capability in (TaskCapability.IMAGE_GENERATION, TaskCapability.VIDEO_GENERATION):
            return f"Minimalist editorial visual composition for '{headline}' ({plat_tag}): {thesis}"

        # DEEP_REWRITE: 8-platform idiomatic offline layouts preserving `headline` verbatim
        p1 = points[0] if len(points) >= 1 else headline
        p2 = points[1] if len(points) >= 2 else thesis
        if platform == PlatformId.ZHIHU:
            draft = (
                f"# {headline}\n\n"
                f"> 核心论点：{thesis}\n\n"
                f"## 一、问题背景与核心拆解\n\n{body_excerpt}\n\n"
                f"## 二、工程实践与关键结论\n\n- {p1}\n- {p2}"
            )
        elif platform == PlatformId.XIAOHONGSHU:
            draft = (
                f"{headline}\n\n"
                f"✨ 核心重点速览：\n1. {p1}\n2. {p2}\n\n"
                f"💡 实操建议：{thesis}\n\n"
                f"#内容创作 #效率工作流 #极简主义"
            )
        elif platform == PlatformId.BILIBILI:
            draft = (
                f"# 【视频分镜脚本】{headline}\n\n"
                f"- **[00:00-00:08 黄金开场]**：{thesis}\n"
                f"- **[00:08-01:15 核心拆解]**：{body_excerpt}\n"
                f"- **[01:15-01:30 互动收尾]**：觉得有启发欢迎点赞、投币、收藏三连！"
            )
        elif platform == PlatformId.X:
            draft = (
                f"1/ {headline}\n\n{thesis}\n\n---\n"
                f"2/ {p1}\n\n---\n"
                f"3/ {p2}"
            )
        elif platform == PlatformId.CSDN:
            draft = (
                f"# {headline}\n\n"
                f"> **摘要**：{thesis}\n\n"
                f"## 1. 架构背景与核心设计\n\n{body_excerpt}\n\n"
                f"## 2. 关键实现要点\n\n- {p1}\n- {p2}"
            )
        elif platform == PlatformId.WECHAT_MP:
            draft = (
                f"# {headline}\n\n"
                f"> {thesis}\n\n"
                f"{body_excerpt}\n\n---\n"
                f"*写在最后：如果你也在实践这一工作流，欢迎在留言区分享你的体验。*"
            )
        elif platform == PlatformId.XIAOYUZHOU:
            draft = (
                f"# 播客逐字稿｜{headline}\n\n"
                f"**【开场引入】**\n大家好，欢迎回到本期节目，今天我们聊聊：{thesis}\n\n"
                f"**【核心对谈】**\n{body_excerpt}\n\n"
                f"**【Shownotes 时间轴】**\n- 00:00 开场：{headline[:32]}\n- 02:15 核心脉络拆解\n- 06:30 总结与延伸"
            )
        elif platform == PlatformId.YOUTUBE:
            draft = (
                f"# {headline}\n\n"
                f"## [Hook & Intro]\n{thesis}\n\n"
                f"## [Main Breakdown]\n{body_excerpt}\n\n"
                f"## [Chapters]\n00:00 Intro - {headline[:40]}\n00:45 Core Breakdown\n02:30 Key Takeaways"
            )
        else:
            draft = (
                f"# {headline}\n\n"
                f"- Target Platform: `{plat_tag}`\n"
                f"- Capability: `{capability.value}`\n\n"
                f"{body_excerpt}"
            )
        return polish_cjk_typography(draft) if is_cjk else draft

    @staticmethod
    def _build_deterministic_decisions(
        input_data: str | list[dict[str, Any]],
        clean_questions: dict[str, dict[str, Any]],
    ) -> dict[str, DecisionAnswer]:
        """Deterministic calibrated offline fallback ($0.00) for `gemini-decision-2`."""
        text = _extract_input_text_for_decisions(input_data).lower()
        tokens = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text))

        def _lexical_weight(qid: str, label: str, rubric: str) -> float:
            rubric_tokens = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", f"{label} {rubric}".lower()))
            overlap = len(tokens & rubric_tokens)
            digest = hashlib.sha256(f"{text}::{qid}::{label}".encode("utf-8")).digest()
            jitter = (digest[0] / 255.0) * 0.15
            return 0.25 + overlap * 1.25 + jitter

        answers: dict[str, DecisionAnswer] = {}
        for qid, qspec in clean_questions.items():
            qtype = qspec["type"]
            instr = str(qspec.get("instructions", "")).lower()

            if qtype == "noul":
                pos_cues = ("damage", "cracked", "broken", "urgent", "risk", "spam", "question", "投诉", "侵权", "问题", "风险")
                neg_cues = ("safe", "normal", "clean", "praise", "thanks", "感谢", "支持", "正常")
                pos_hits = sum(1 for cue in pos_cues if cue in text and cue in instr) + sum(
                    0.35 for cue in pos_cues if cue in text
                )
                neg_hits = sum(1 for cue in neg_cues if cue in text)
                digest = hashlib.sha256(f"{text}::{qid}::{instr}".encode("utf-8")).digest()
                base = 0.50 + 0.18 * (pos_hits - neg_hits) + ((digest[0] / 255.0) - 0.5) * 0.08
                noul_val = round(min(1.0, max(0.0, base)), 6)
                conf_val = round(max(noul_val, 1.0 - noul_val), 6)
                answers[qid] = DecisionAnswer(
                    type="noul",
                    noul=noul_val,
                    confidence=conf_val,
                )

            elif qtype == "choice":
                criteria: dict[str, str] = qspec["criteria"]
                raw_weights = {
                    opt_id: _lexical_weight(qid, opt_id, desc)
                    for opt_id, desc in criteria.items()
                }
                total_w = sum(raw_weights.values()) or 1.0
                probs = {opt_id: round(w / total_w, 6) for opt_id, w in raw_weights.items()}
                # Normalize rounding drift on top option so probabilities sum cleanly to 1.0
                best_opt = max(probs, key=lambda k: probs[k])
                drift = round(1.0 - sum(probs.values()), 6)
                probs[best_opt] = round(min(1.0, max(0.0, probs[best_opt] + drift)), 6)
                answers[qid] = DecisionAnswer(
                    type="choice",
                    choice=best_opt,
                    confidence=probs[best_opt],
                    probabilities=probs,
                )

            elif qtype == "score":
                levels: list[str] = qspec["criteria"]
                raw_weights = [
                    _lexical_weight(qid, str(idx), desc)
                    for idx, desc in enumerate(levels)
                ]
                total_w = sum(raw_weights) or 1.0
                probs_list = [round(w / total_w, 6) for w in raw_weights]
                best_idx = max(range(len(probs_list)), key=lambda i: probs_list[i])
                drift = round(1.0 - sum(probs_list), 6)
                probs_list[best_idx] = round(min(1.0, max(0.0, probs_list[best_idx] + drift)), 6)

                expected_score = round(sum(idx * p for idx, p in enumerate(probs_list)), 6)
                max_span = max(1.0, float(len(levels) - 1))
                mean_abs_dev = sum(abs(idx - expected_score) * p for idx, p in enumerate(probs_list))
                clustering_conf = round(min(1.0, max(0.0, 1.0 - (mean_abs_dev / max_span))), 6)
                probs_map = {str(idx): p for idx, p in enumerate(probs_list)}
                legend_map = {str(idx): desc for idx, desc in enumerate(levels)}
                answers[qid] = DecisionAnswer(
                    type="score",
                    score=expected_score,
                    confidence=clustering_conf,
                    probabilities=probs_map,
                    legend=legend_map,
                )
        return answers

    async def decide(
        self,
        input_data: str | list[dict[str, Any]],
        questions: Mapping[str, Mapping[str, Any]],
        *,
        model: str = "gemini-decision-2",
        allow_live_api: bool = True,
        fallback_fn: Callable[
            [str | list[dict[str, Any]], dict[str, dict[str, Any]]],
            Mapping[str, Mapping[str, Any]],
        ]
        | None = None,
    ) -> tuple[dict[str, DecisionAnswer], str, float]:
        """Evaluate 1..1,000 calibrated closed-ended decisions (`noul`, `choice`, `score`) via `gemini-decision-2`.

        Uses `genai.Client(http_options={"api_version": "v1beta"}).decisions.create(...)` at `$0.10 / 1M`
        input tokens (`$0.00` / 0 output tokens), with zero-cost deterministic offline fallback.

        Returns `(answers_by_question_id, model_used, actual_cost_usd)`.
        """
        clean_questions = _validate_and_normalize_decision_request(input_data, questions)
        clean_model = _sanitize_model_name("gemini", model)
        if clean_model not in ("gemini-decision-2", "gemini-decision-1"):
            clean_model = "gemini-decision-2"

        if allow_live_api and self.settings.has_secret("GEMINI_API_KEY"):
            try:
                answers, in_tok = await asyncio.to_thread(
                    self._call_gemini_decisions_sync,
                    clean_model,
                    input_data,
                    clean_questions,
                )
                cost = estimate_text_cost_usd(clean_model, in_tok, 0, provider="gemini")
                return answers, clean_model, cost
            except Exception:
                pass

        if fallback_fn is not None:
            raw_fb = fallback_fn(input_data, clean_questions)
            fb_answers = _normalize_sdk_decision_answers(raw_fb, clean_questions)
        else:
            fb_answers = self._build_deterministic_decisions(input_data, clean_questions)
        return fb_answers, f"{clean_model} (local-fallback)", 0.0

    async def generate_text(
        self,
        prompt: str,
        system_instruction: str = "",
        capability: TaskCapability = TaskCapability.DEEP_REWRITE,
        platform: PlatformId | None = None,
        allow_live_api: bool = True,
        fallback_fn: Callable[[str], str] | None = None,
        *,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> tuple[str, str, float]:
        """Generate text via the configured model route with cross-provider failover & offline fallback.

        Returns `(output_text, model_used, actual_cost_usd)`.
        """
        route = self.resolve_route(capability, platform)
        effective_thinking = (
            normalize_thinking_level(thinking_level)
            if (thinking_level is not None and str(thinking_level).strip())
            else self.thinking_level
        )

        if model is not None and str(model).strip():
            raw_override = str(model).strip()
            low_override = raw_override.lower()
            if (
                low_override in ANTIGRAVITY_MODEL_ALIASES
                or low_override in VALID_ANTIGRAVITY_MODELS
                or low_override.startswith(("antigravity:", "antigravity/", "antigravity-", "antigravity "))
            ):
                primary_model = resolve_antigravity_model(raw_override)
                primary_provider = "gemini"
            else:
                primary_provider = _infer_provider_for_model(raw_override, route.provider)
                primary_model = _sanitize_model_name(primary_provider, raw_override)
        else:
            primary_provider = route.provider.strip().lower()
            primary_model = route.model

        if allow_live_api and primary_provider != "local_deterministic":
            candidates: list[tuple[str, str]] = [(primary_provider, primary_model)]
            if route.fallback_model:
                fb_provider = _infer_provider_for_model(route.fallback_model, primary_provider)
                fb_pair = (fb_provider, route.fallback_model)
                if fb_pair not in candidates and fb_provider != "local_deterministic":
                    candidates.append(fb_pair)

            for cand_provider, cand_model in candidates:
                if not self._has_credentials_for(cand_provider, cand_model):
                    continue
                try:
                    if cand_provider == "gemini":
                        if effective_thinking is not None:
                            text, in_tok, out_tok = await asyncio.to_thread(
                                self._call_gemini_sync,
                                cand_model,
                                prompt,
                                system_instruction,
                                effective_thinking,
                            )
                        else:
                            text, in_tok, out_tok = await asyncio.to_thread(
                                self._call_gemini_sync,
                                cand_model,
                                prompt,
                                system_instruction,
                            )
                    elif cand_provider in ("openai", "openai_compat", "deepseek"):
                        text, in_tok, out_tok = await self._call_openai_compatible(
                            provider=cand_provider,
                            model_name=cand_model,
                            prompt=prompt,
                            system_instruction=system_instruction,
                            temperature=route.temperature,
                        )
                    else:
                        continue
                    cost = estimate_text_cost_usd(cand_model, in_tok, out_tok, provider=cand_provider)
                    return text, cand_model, cost
                except Exception:
                    continue

        if fallback_fn is not None:
            output_text = str(fallback_fn(prompt))
        else:
            output_text = self._build_deterministic_fallback(
                prompt=prompt,
                system_instruction=system_instruction,
                capability=capability,
                platform=platform,
            )
        return output_text, f"{primary_model} (local-fallback)", 0.0
