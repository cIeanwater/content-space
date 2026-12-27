"""Cost-efficient Multi-Model Router for Content Space.

Routes capabilities (`DEEP_REWRITE`, `FAST_TRIAGE`, `PERSONA_REPLY`, `IMAGE_GENERATION`,
`SPEECH_TTS`, `VIDEO_GENERATION`) with optional per-platform overrides across:
- Current Gemini Interactions API models (`gemini-helium`, `gemini-4-hydrogen`,
  `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-nano-banana-2.1`,
  `gemini-3.8-flash-lite-tts`, `gemini-omni-1.2-flash`)
- Low-cost OpenAI-compatible models (`deepseek-chat`, `gpt-4o-mini`)
- 100% deterministic offline fallback (`cost = $0.00`) whenever live APIs are disabled
  or credentials/network are unavailable.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import httpx

from content_space.contracts import ModelRouteConfig, PlatformId, TaskCapability
from content_space.core.config import RuntimeSettings

if TYPE_CHECKING:
    from content_space.core.storage import ContentSpaceStore


# Transparent per-1M-token USD pricing (input_usd_per_1m, output_usd_per_1m)
# Prioritizes ultra-low-cost tiers while keeping realistic transparent estimates.
MODEL_TOKEN_RATES_PER_1M: dict[str, tuple[float, float]] = {
    # Ultra-low-cost Gemini Flash-Lite models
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
        "model": "gemini-helium",
        "tier": "balanced",
        "input_per_1m_usd": 0.50,
        "output_per_1m_usd": 2.00,
        "recommended_for": [TaskCapability.DEEP_REWRITE.value, TaskCapability.PERSONA_REPLY.value],
        "summary": "Fast, token-efficient daily driver for cross-platform rewriting and persona replies.",
    },
    {
        "provider": "gemini",
        "model": "gemini-4-hydrogen",
        "tier": "cost_saver",
        "input_per_1m_usd": 0.35,
        "output_per_1m_usd": 1.40,
        "recommended_for": [TaskCapability.DEEP_REWRITE.value, TaskCapability.PERSONA_REPLY.value],
        "summary": "Cost-efficient general-purpose Gemini 4 model for high-volume platform rewrites & replies.",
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
        "model": "gemini-3.1-flash-lite",
        "tier": "ultra_saver",
        "input_per_1m_usd": 0.075,
        "output_per_1m_usd": 0.30,
        "recommended_for": [TaskCapability.FAST_TRIAGE.value],
        "summary": "Lowest-latency Flash-Lite option for high-frequency triage and tag extraction.",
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


def _sanitize_model_name(provider: str, model: str) -> str:
    """Guard against retired legacy Gemini 1.x / 2.x model identifiers."""
    cleaned = model.strip()
    if provider == "gemini" and cleaned.startswith(("gemini-1.", "gemini-2.")):
        return "gemini-helium"
    return cleaned


def estimate_tokens_from_text(text: str) -> int:
    """Estimate token count for mixed Chinese/English creator text."""
    if not text:
        return 0
    return max(1, int(len(text) * 0.55))


def estimate_text_cost_usd(model: str, input_tokens: int, output_tokens: int, provider: str = "gemini") -> float:
    """Calculate USD token cost using transparent per-1M model rates."""
    if provider == "local_deterministic" or "(local-fallback)" in model:
        return 0.0
    in_rate, out_rate = MODEL_TOKEN_RATES_PER_1M.get(model, (0.50, 2.00))
    raw_cost = (max(0, input_tokens) * in_rate + max(0, output_tokens) * out_rate) / 1_000_000.0
    return round(raw_cost, 6)


def list_supported_models() -> list[dict[str, Any]]:
    """Return metadata for cost-efficient supported models."""
    return [dict(entry) for entry in SUPPORTED_MODELS_CATALOG]


def default_model_routes() -> list[ModelRouteConfig]:
    """Return default cost-aware global model routes using current Gemini models."""
    return [
        ModelRouteConfig(
            capability=TaskCapability.DEEP_REWRITE,
            platform=None,
            provider="gemini",
            model="gemini-helium",
            fallback_model="gemini-3.5-flash-lite",
            temperature=0.7,
            max_cost_usd=0.05,
            notes="Primary cross-platform deep rewrite (alternatives: gemini-4-hydrogen, deepseek-chat, gpt-4o-mini)",
        ),
        ModelRouteConfig(
            capability=TaskCapability.FAST_TRIAGE,
            platform=None,
            provider="gemini",
            model="gemini-3.5-flash-lite",
            fallback_model="gemini-3.1-flash-lite",
            temperature=0.2,
            max_cost_usd=0.01,
            notes="Ultra-low-cost comment classification, sentiment & PR risk scoring",
        ),
        ModelRouteConfig(
            capability=TaskCapability.PERSONA_REPLY,
            platform=None,
            provider="gemini",
            model="gemini-helium",
            fallback_model="gemini-4-hydrogen",
            temperature=0.65,
            max_cost_usd=0.02,
            notes="Audience-persona comment reply drafting with gemini-4-hydrogen cost-saver fallback",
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
    "balanced": "Gemini Helium + 3.5 Flash-Lite (recommended balance of quality & low cost)",
    "hydrogen_saver": "Gemini 4 Hydrogen + 3.1 Flash-Lite (cost-efficient Gemini preset)",
    "ultra_flash_lite": "Gemini 3.5/3.1 Flash-Lite across all text tasks (minimum Gemini token spend)",
    "deepseek_saver": "DeepSeek Chat for text/replies + Gemini Lite media (ultra-low-cost bilingual)",
    "openai_mini": "GPT-4o-mini for text/triage + Gemini Lite media",
    "offline_local": "100% deterministic local fallback ($0.00 zero API spend)",
}


def get_preset_routes(preset: str = "balanced") -> list[ModelRouteConfig]:
    """Build a complete route configuration list for a named cost-efficiency preset."""
    routes = default_model_routes()
    key = preset.strip().lower()
    if key == "balanced":
        return routes

    updated: list[ModelRouteConfig] = []
    for r in routes:
        item = r.model_copy(deep=True)
        if key == "hydrogen_saver":
            if item.capability in (TaskCapability.DEEP_REWRITE, TaskCapability.PERSONA_REPLY):
                item.model = "gemini-4-hydrogen"
                item.fallback_model = "gemini-3.5-flash-lite"
            elif item.capability == TaskCapability.FAST_TRIAGE:
                item.model = "gemini-3.1-flash-lite"
                item.fallback_model = "gemini-3.5-flash-lite"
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
            item.fallback_model = None
        updated.append(item)
    return updated


class ModelRouter:
    """Multi-model capability & platform router with live API execution and deterministic offline fallback."""

    def __init__(
        self,
        settings: RuntimeSettings | None = None,
        routes: list[ModelRouteConfig] | None = None,
        store: ContentSpaceStore | None = None,
    ) -> None:
        self.settings: RuntimeSettings = settings if settings is not None else RuntimeSettings()
        self._store: ContentSpaceStore | None = store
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
            clean_route = route.model_copy(deep=True)
            clean_route.model = _sanitize_model_name(clean_route.provider, clean_route.model)
            if clean_route.fallback_model:
                clean_route.fallback_model = _sanitize_model_name(clean_route.provider, clean_route.fallback_model)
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
        """Apply a named cost-efficiency preset (`balanced`, `hydrogen_saver`, `deepseek_saver`, `openai_mini`, etc.)."""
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
        in_tok = max(1, int(prompt_chars * 0.55))
        out_tok = max(1, int(expected_output_chars * 0.55))
        return estimate_text_cost_usd(route.model, in_tok, out_tok, provider=route.provider)

    def _call_gemini_sync(
        self,
        model_name: str,
        prompt: str,
        system_instruction: str,
    ) -> tuple[str, int, int]:
        from google import genai

        api_key = self.settings.get_secret("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")

        client = genai.Client(api_key=api_key)
        interaction = client.interactions.create(
            model=model_name,
            input=prompt,
            system_instruction=system_instruction or None,
        )

        output_text = getattr(interaction, "output_text", None)
        if not output_text:
            steps = getattr(interaction, "steps", None) or []
            collected: list[str] = []
            for step in reversed(steps):
                if getattr(step, "type", None) == "model_output":
                    for part in getattr(step, "content", None) or []:
                        part_text = getattr(part, "text", None)
                        if part_text:
                            collected.append(str(part_text))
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

    async def _call_openai_compatible(
        self,
        provider: str,
        model_name: str,
        prompt: str,
        system_instruction: str,
        temperature: float,
    ) -> tuple[str, int, int]:
        is_deepseek = provider == "deepseek" or model_name.startswith("deepseek")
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
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=45.0) as http_client:
            response = await http_client.post(endpoint, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("No choices returned from OpenAI-compatible endpoint")
        content = (choices[0].get("message") or {}).get("content") or ""
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Empty content returned from OpenAI-compatible endpoint")

        usage = data.get("usage") or {}
        in_tokens = usage.get("prompt_tokens") or estimate_tokens_from_text(prompt + system_instruction)
        out_tokens = usage.get("completion_tokens") or estimate_tokens_from_text(content)
        return content.strip(), int(in_tokens), int(out_tokens)

    @staticmethod
    def _build_deterministic_fallback(
        prompt: str,
        system_instruction: str,
        capability: TaskCapability,
        platform: PlatformId | None,
    ) -> str:
        lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
        headline = lines[0][:96] if lines else "Content Space Structured Draft"
        excerpt = " ".join(lines[1:4])[:280] if len(lines) > 1 else headline
        plat_tag = platform.value if platform is not None else "universal"

        if capability == TaskCapability.FAST_TRIAGE:
            return (
                f"[Offline Triage | {plat_tag}] priority=routine_safe; risk=0.05; "
                f"summary={headline}"
            )
        if capability == TaskCapability.PERSONA_REPLY:
            return f"感谢你的走心分享与提问！关于「{headline[:36]}」，这点非常关键，后续我们也会结合实测数据继续展开。"
        return (
            f"# {headline}\n\n"
            f"- Target Platform: `{plat_tag}`\n"
            f"- Capability: `{capability.value}`\n\n"
            f"{excerpt}"
        )

    async def generate_text(
        self,
        prompt: str,
        system_instruction: str = "",
        capability: TaskCapability = TaskCapability.DEEP_REWRITE,
        platform: PlatformId | None = None,
        allow_live_api: bool = True,
        fallback_fn: Callable[[str], str] | None = None,
    ) -> tuple[str, str, float]:
        """Generate text via the configured model route with graceful offline deterministic fallback.

        Returns `(output_text, model_used, actual_cost_usd)`.
        """
        route = self.resolve_route(capability, platform)
        provider = route.provider.strip().lower()

        if allow_live_api and provider == "gemini" and self.settings.has_secret("GEMINI_API_KEY"):
            candidates = [route.model]
            if route.fallback_model and route.fallback_model not in candidates:
                candidates.append(route.fallback_model)
            for candidate in candidates:
                try:
                    text, in_tok, out_tok = await asyncio.to_thread(
                        self._call_gemini_sync,
                        candidate,
                        prompt,
                        system_instruction,
                    )
                    cost = estimate_text_cost_usd(candidate, in_tok, out_tok, provider="gemini")
                    return text, candidate, cost
                except Exception:
                    continue

        elif allow_live_api and provider in ("openai", "openai_compat", "deepseek"):
            has_compat_key = (
                self.settings.has_secret("DEEPSEEK_API_KEY")
                if (provider == "deepseek" or route.model.startswith("deepseek"))
                else self.settings.has_secret("OPENAI_API_KEY")
            ) or (provider == "openai_compat" and self.settings.has_secret("OPENAI_API_KEY"))

            if has_compat_key:
                try:
                    text, in_tok, out_tok = await self._call_openai_compatible(
                        provider=provider,
                        model_name=route.model,
                        prompt=prompt,
                        system_instruction=system_instruction,
                        temperature=route.temperature,
                    )
                    cost = estimate_text_cost_usd(route.model, in_tok, out_tok, provider=provider)
                    return text, route.model, cost
                except Exception:
                    pass

        if fallback_fn is not None:
            output_text = str(fallback_fn(prompt))
        else:
            output_text = self._build_deterministic_fallback(
                prompt=prompt,
                system_instruction=system_instruction,
                capability=capability,
                platform=platform,
            )
        return output_text, f"{route.model} (local-fallback)", 0.0
