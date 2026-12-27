"""Pre-flight Cross-Modal Feasibility & Cost Estimator Gate (`CostEstimatorGate`).

Provides transparent per-platform token and media pricing estimates before any expensive
cross-modal synthesis runs, enforcing automatic human-in-the-loop approval whenever:
- `VideoTier.L2_GENERATIVE_AI` (`gemini-omni-1.2-flash`) is selected on a video platform, OR
- `total_estimated_cost_usd > budget_threshold_usd` (default `$0.20`).
"""

from __future__ import annotations

from content_space.contracts import (
    CanonicalContentIR,
    CostEstimateReport,
    CostLineItem,
    ModelRouteConfig,
    PlatformId,
    TaskCapability,
    VideoTier,
)
from content_space.core.config import RuntimeSettings
from content_space.core.router import (
    ModelRouter,
    default_model_routes,
    estimate_text_cost_usd,
)

_LONG_FORM_PLATFORMS = {PlatformId.ZHIHU, PlatformId.CSDN, PlatformId.WECHAT_MP}
_SCRIPT_PLATFORMS = {PlatformId.XIAOYUZHOU, PlatformId.BILIBILI, PlatformId.YOUTUBE}
_VIDEO_PLATFORMS = {PlatformId.BILIBILI, PlatformId.YOUTUBE}

_PLATFORM_LABELS_ZH: dict[PlatformId, str] = {
    PlatformId.ZHIHU: "知乎长文深度改写",
    PlatformId.XIAOHONGSHU: "小红书图文笔记文案",
    PlatformId.BILIBILI: "Bilibili 视频分镜与口播脚本",
    PlatformId.X: "X (Twitter) 观点串推改写",
    PlatformId.CSDN: "CSDN 技术博客结构化适配",
    PlatformId.WECHAT_MP: "微信公众号富文本排版改写",
    PlatformId.XIAOYUZHOU: "小宇宙播客对谈逐字稿与 Shownotes",
    PlatformId.YOUTUBE: "YouTube 视频脚本、章节与标题包装",
}


class CostEstimatorGate:
    """Transparent pre-flight cost calculator and budget gate for 8-platform cross-modal plans."""

    def __init__(
        self,
        settings: RuntimeSettings | None = None,
        router: ModelRouter | None = None,
        *,
        enable_live_image_gen: bool = False,
    ) -> None:
        self._settings = settings
        self._router = router
        self._enable_live_image_gen = enable_live_image_gen

    @staticmethod
    def _resolve_from_routes(
        routes: list[ModelRouteConfig],
        capability: TaskCapability,
        platform: PlatformId | None = None,
    ) -> ModelRouteConfig:
        if platform is not None:
            for r in routes:
                if r.capability == capability and r.platform == platform:
                    return r
        for r in routes:
            if r.capability == capability and r.platform is None:
                return r
        for r in default_model_routes():
            if r.capability == capability:
                return r
        return ModelRouteConfig(capability=capability)

    @staticmethod
    def _estimate_ir_tokens(ir: CanonicalContentIR, platform: PlatformId) -> tuple[int, int]:
        raw_len = len(ir.raw_text)
        if raw_len == 0:
            section_text = "\n".join(s.body_markdown for s in ir.sections)
            raw_len = len(section_text) or len(ir.core_thesis) or len(ir.title)

        input_tokens = max(450, int(raw_len * 0.60) + 350)
        if platform in _LONG_FORM_PLATFORMS:
            output_tokens = max(700, int(input_tokens * 0.90))
        elif platform in _SCRIPT_PLATFORMS:
            output_tokens = max(600, int(input_tokens * 0.80))
        else:
            output_tokens = max(450, int(input_tokens * 0.60))
        return input_tokens, output_tokens

    def estimate_adaptation_plan(
        self,
        ir: CanonicalContentIR,
        target_platforms: list[PlatformId],
        video_tier: VideoTier = VideoTier.L1_MOTION_SLIDES,
        routes: list[ModelRouteConfig] | None = None,
        budget_threshold_usd: float = 0.20,
        *,
        enable_live_image_gen: bool | None = None,
    ) -> CostEstimateReport:
        """Compute itemized pre-flight cost estimate and determine whether creator approval is required."""
        active_routes: list[ModelRouteConfig]
        if routes is not None:
            active_routes = routes
        elif self._router is not None:
            active_routes = self._router.list_routes()
        else:
            active_routes = default_model_routes()

        live_images = self._enable_live_image_gen if enable_live_image_gen is None else enable_live_image_gen

        unique_platforms: list[PlatformId] = []
        seen: set[PlatformId] = set()
        for plat in target_platforms:
            if plat not in seen:
                seen.add(plat)
                unique_platforms.append(plat)

        items: list[CostLineItem] = []
        estimated_duration_sec = max(
            45.0,
            sum(s.estimated_seconds for s in ir.sections) if ir.sections else 90.0,
        )

        has_l2_video = False

        for platform in unique_platforms:
            # 1. Text / HTML / Thread / Script adaptation step
            rewrite_route = self._resolve_from_routes(active_routes, TaskCapability.DEEP_REWRITE, platform)
            in_tok, out_tok = self._estimate_ir_tokens(ir, platform)
            text_cost = estimate_text_cost_usd(
                rewrite_route.model,
                in_tok,
                out_tok,
                provider=rewrite_route.provider,
            )
            step_label = _PLATFORM_LABELS_ZH.get(platform, f"{platform.value} 文本适配")
            items.append(
                CostLineItem(
                    step_name=step_label,
                    target_platform=platform,
                    capability=TaskCapability.DEEP_REWRITE,
                    provider=rewrite_route.provider,
                    model=rewrite_route.model,
                    estimated_input_tokens=in_tok,
                    estimated_output_tokens=out_tok,
                    estimated_media_units=0.0,
                    estimated_cost_usd=text_cost,
                    feasible=True,
                    feasibility_note=f"基于 {rewrite_route.model} 的原生平台语态改写（离线自动零成本回退）",
                )
            )

            # 2. Xiaohongshu visual cards & cover rendering
            if platform == PlatformId.XIAOHONGSHU:
                img_route = self._resolve_from_routes(active_routes, TaskCapability.IMAGE_GENERATION, platform)
                use_nano_banana = live_images and img_route.provider != "local_deterministic"
                card_count = float(max(3, min(8, len(ir.sections) + 1)))
                if use_nano_banana:
                    items.append(
                        CostLineItem(
                            step_name="小红书封面与图文卡片 AI 生成",
                            target_platform=platform,
                            capability=TaskCapability.IMAGE_GENERATION,
                            provider=img_route.provider,
                            model=img_route.model,
                            estimated_media_units=card_count,
                            estimated_cost_usd=0.03,
                            feasible=True,
                            feasibility_note=f"启用 {img_route.model} 实时视觉生成（约 $0.03/组）",
                        )
                    )
                else:
                    items.append(
                        CostLineItem(
                            step_name="小红书极简图文卡片本地渲染 (Pillow)",
                            target_platform=platform,
                            capability=TaskCapability.IMAGE_GENERATION,
                            provider="local_deterministic",
                            model="pillow-card-renderer",
                            estimated_media_units=card_count,
                            estimated_cost_usd=0.00,
                            feasible=True,
                            feasibility_note="本地确定性 Pillow 高清排版卡片渲染（$0.00 零 API 成本）",
                        )
                    )

            # 3. Xiaoyuzhou podcast TTS audio synthesis
            if platform == PlatformId.XIAOYUZHOU:
                tts_route = self._resolve_from_routes(active_routes, TaskCapability.SPEECH_TTS, platform)
                tts_cost = 0.00 if tts_route.provider == "local_deterministic" else 0.015
                items.append(
                    CostLineItem(
                        step_name="小宇宙播客单集语音合成 (TTS)",
                        target_platform=platform,
                        capability=TaskCapability.SPEECH_TTS,
                        provider=tts_route.provider,
                        model=tts_route.model,
                        estimated_media_units=estimated_duration_sec,
                        estimated_cost_usd=tts_cost,
                        feasible=True,
                        feasibility_note=f"使用 {tts_route.model} 合成完整播客音频（约 $0.015/期）",
                    )
                )

            # 4. Bilibili / YouTube tiered video synthesis (L0 / L1 / L2)
            if platform in _VIDEO_PLATFORMS:
                plat_title = "Bilibili" if platform == PlatformId.BILIBILI else "YouTube"
                if video_tier == VideoTier.L0_SCRIPT_BUNDLE:
                    items.append(
                        CostLineItem(
                            step_name=f"{plat_title} L0 分镜脚本 + 口播稿 + 封面资产包",
                            target_platform=platform,
                            capability=TaskCapability.IMAGE_GENERATION,
                            provider="local_deterministic",
                            model="l0-storyboard-packager",
                            estimated_media_units=1.0,
                            estimated_cost_usd=0.005,
                            feasible=True,
                            feasibility_note="L0 极简脚本与封面分镜资产包（极低成本）",
                        )
                    )
                elif video_tier == VideoTier.L1_MOTION_SLIDES:
                    tts_route = self._resolve_from_routes(active_routes, TaskCapability.SPEECH_TTS, platform)
                    l1_cost = 0.00 if tts_route.provider == "local_deterministic" else 0.02
                    items.append(
                        CostLineItem(
                            step_name=f"{plat_title} L1 动态幻灯片配音字幕 MP4 合成",
                            target_platform=platform,
                            capability=TaskCapability.SPEECH_TTS,
                            provider=tts_route.provider,
                            model=f"{tts_route.model}+ffmpeg-slides",
                            estimated_media_units=estimated_duration_sec,
                            estimated_cost_usd=l1_cost,
                            feasible=True,
                            feasibility_note="推荐档位：TTS 语音 + 本地 FFmpeg 动态幻灯片与字幕合成 MP4（高性价比 ~$0.02）",
                        )
                    )
                elif video_tier == VideoTier.L2_GENERATIVE_AI:
                    has_l2_video = True
                    vid_route = self._resolve_from_routes(active_routes, TaskCapability.VIDEO_GENERATION, platform)
                    items.append(
                        CostLineItem(
                            step_name=f"{plat_title} L2 AI 生成式视频片段合成",
                            target_platform=platform,
                            capability=TaskCapability.VIDEO_GENERATION,
                            provider=vid_route.provider,
                            model=vid_route.model,
                            estimated_media_units=10.0,
                            estimated_cost_usd=0.35,
                            feasible=True,
                            feasibility_note=f"高成本档位：调用 {vid_route.model} 生成 AI 视频画面（单平台约 $0.35，需创作者确认）",
                        )
                    )

        total_cost = round(sum(item.estimated_cost_usd for item in items), 6)
        over_budget = total_cost > budget_threshold_usd
        requires_approval = bool(has_l2_video or over_budget)

        approval_reason = ""
        if has_l2_video and over_budget:
            approval_reason = (
                f"当前包含 L2 生成式 AI 视频档位（gemini-omni-1.2-flash，单平台约 $0.35），"
                f"预估总成本 ${total_cost:.4f} 超出自动执行预算阈值 ${budget_threshold_usd:.2f}；"
                f"需您明确确认后才会执行高成本视频生成，或建议切换为高性价比 L1 动态幻灯片视频（约 $0.02/平台）。"
            )
        elif has_l2_video:
            approval_reason = (
                f"当前选择了 L2 生成式 AI 视频档位（gemini-omni-1.2-flash），预估总成本 ${total_cost:.4f}"
                f"（自动预算阈值 ${budget_threshold_usd:.2f}）；L2 生成式视频属于高单价跨模态任务，需创作者人工确认后执行。"
            )
        elif over_budget:
            approval_reason = (
                f"本次跨模态适配预估总成本 ${total_cost:.4f} 超出设定的自动预算阈值 ${budget_threshold_usd:.2f}，"
                f"请确认是否继续执行，或切换为低成本模型路由（如 gemini-4-hydrogen / gemini-3.5-flash-lite / deepseek-chat）。"
            )

        return CostEstimateReport(
            content_id=ir.id,
            video_tier=video_tier,
            total_estimated_cost_usd=total_cost,
            budget_threshold_usd=budget_threshold_usd,
            requires_user_approval=requires_approval,
            approval_reason=approval_reason,
            items=items,
        )
