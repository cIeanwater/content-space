"""Dual-engine interaction triage: optional Gemini Decision 2 (`v1beta`) + high-precision offline analyzer."""

from __future__ import annotations

import re
from typing import Any, NamedTuple

from content_space.contracts import (
    CommentItem,
    CommentPriority,
    PlatformPersona,
)
from content_space.engagement.personas import DEFAULT_PERSONAS, PersonaRegistry


class TriageAssessment(NamedTuple):
    """5-tuple triage output supporting both tuple unpacking and named attribute access."""

    priority: CommentPriority
    sentiment_score: float
    risk_score: float
    should_notify_creator: bool
    triage_reason: str


# =====================================================================
# Lexical & Structural Pattern Banks (Offline Deterministic Precision)
# =====================================================================

_BUSINESS_ZH_KEYWORDS: tuple[str, ...] = (
    "合作",
    "商务",
    "转载",
    "授权",
    "邮箱",
    "稿费",
    "开白",
    "白名单",
    "商单",
    "投放",
    "寄拍",
    "约稿",
    "品牌方",
    "媒体采访",
)

_BUSINESS_EN_REGEX = re.compile(
    r"\b(sponsor(?:ship|ed|s)?|collab(?:oration|orate|s)?|partnership(?:s)?|"
    r"business\s+inquir(?:y|ies)|media\s+inquir(?:y|ies)|paid\s+promo|licensing)\b",
    re.IGNORECASE,
)

_CONTROVERSY_ZH_KEYWORDS: tuple[str, ...] = (
    "不对",
    "报错",
    "误导",
    "胡说",
    "抄袭",
    "质疑",
    "翻车",
    "跑不通",
    "造假",
    "洗稿",
    "事实错误",
    "严重失实",
    "骗人",
    "踩雷",
    "拔草",
    "暗广",
    "恰饭不标",
    "恰烂钱",
    "融梗",
    "误人子弟",
    "侵权",
    "爆音",
    "炸麦",
    "冒犯",
)

_CONTROVERSY_EN_REGEX = re.compile(
    r"\b(bugs?|wrong|broken|misleading|plagiaris[mt]|scam|fraud|false\s+info|"
    r"traceback|unicodedecodeerror|unicodeerror|keyerror|typeerror|valueerror|"
    r"runtimeerror|syntaxerror|crashes|crashing)\b",
    re.IGNORECASE,
)

_SPAM_AD_PATTERNS: tuple[str, ...] = (
    "兼职日结",
    "刷单兼职",
    "日结300",
    "日结500",
    "免费领课",
    "买粉刷赞",
    "刷粉刷赞",
    "代开发票",
    "高仿复刻",
    "点击主页免费赚",
    "free crypto giveaway",
    "click here to win",
    "buy cheap followers",
    "guaranteed 100x",
    "sub4sub",
    "airdrop claim now",
)

_QUESTION_ZH_KEYWORDS: tuple[str, ...] = (
    "请问",
    "怎么",
    "如何",
    "为什么",
    "求教",
    "请教",
    "想问",
    "求问",
    "能否",
    "可否",
    "能不能",
    "有没有推荐",
    "什么区别",
    "哪一个更好",
)

_QUESTION_EN_REGEX = re.compile(
    r"\b(how|why|what|which|could\s+you|can\s+you|would\s+you|wondering\s+if|curious\s+how|curious\s+if)\b",
    re.IGNORECASE,
)

_DOMAIN_INQUIRY_MARKERS: tuple[str, ...] = (
    "想了解",
    "好奇",
    "探讨",
    "选型",
    "权衡",
    "瓶颈",
    "边界",
    "对比",
    "建议",
    "方案",
    "架构",
    "延迟",
    "并发",
    "场景",
    "如果",
    "假设",
    "trade-off",
    "tradeoff",
    "architecture",
    "latency",
    "backpressure",
    "throughput",
    "benchmark",
    "compared to",
    "thoughts on",
    "recommend",
    "approach",
)

_INQUIRY_INTENT_CUES: tuple[str, ...] = (
    "想了解",
    "好奇",
    "探讨",
    "选型",
    "权衡",
    "求推荐",
    "建议",
    "如果",
    "假设",
    "对比",
    "区别",
    "curious",
    "thoughts on",
    "compared to",
    "recommend",
    "advice",
    "wonder",
)

_ROUTINE_PRAISE_ZH: tuple[str, ...] = (
    "赞",
    "干货",
    "收藏了",
    "收藏",
    "码住",
    "三连",
    "下次一定",
    "课代表",
    "厉害",
    "学到了",
    "好文",
    "好活",
    "好听",
    "好视频",
    "前排",
    "沙发",
    "火钳刘明",
    "支持",
    "感谢分享",
    "感谢博主",
    "受教",
    "有共鸣",
    "写得真好",
    "写得好",
    "太实用了",
    "宝藏博主",
    "爱了",
    "陪伴感",
    "单曲循环",
    "催更",
    "亲测有效",
    "在看",
    "每期必读",
)

_ROUTINE_PRAISE_EN_REGEX = re.compile(
    r"\b(thanks|thank\s+you|great\s+post|great\s+video|awesome|helpful|"
    r"spot\s+on|banger|bookmarked|subscribed|love\s+the\s+chapters|"
    r"love\s+this|well\s+explained|nice\s+work|based|kudos)\b",
    re.IGNORECASE,
)

_ALNUM_OR_CJK_REGEX = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")


def _clamp01(value: float) -> float:
    return round(max(0.0, min(1.0, float(value))), 3)


def _matches_any_pattern(text: str, patterns: list[str] | tuple[str, ...]) -> list[str]:
    lower = text.lower()
    hits: list[str] = []
    for pat in patterns:
        token = pat.strip()
        if not token:
            continue
        try:
            if re.search(token, text, flags=re.IGNORECASE):
                hits.append(token)
                continue
        except re.error:
            pass
        if token.lower() in lower:
            hits.append(token)
    return hits


class InteractionTriageEngine:
    """Evaluates incoming platform comments into priority, sentiment, risk, and alert signals.

    Supports optional live Gemini Decision 2 (`gemini-decision-2` via `v1beta` `client.decisions.create`)
    with automatic fallback to a deterministic lexical and structural analyzer.
    """

    def __init__(
        self,
        gemini_api_key: str | None = None,
        allow_live_api: bool = False,
        decision_model: str = "gemini-decision-2",
        persona_registry: PersonaRegistry | None = None,
        decision_client: Any | None = None,
    ) -> None:
        self._gemini_api_key = gemini_api_key
        self.allow_live_api = allow_live_api
        self.decision_model = decision_model
        self._registry = persona_registry
        self._decision_client = decision_client

    def _resolve_persona(
        self,
        comment: CommentItem,
        persona: PlatformPersona | None = None,
    ) -> PlatformPersona:
        if persona is not None:
            return persona
        if self._registry is not None:
            return self._registry.get_persona(comment.platform)
        return DEFAULT_PERSONAS[comment.platform]

    def evaluate_deterministic(
        self,
        comment: CommentItem,
        persona: PlatformPersona | None = None,
    ) -> TriageAssessment:
        """Deterministic offline lexical & structural analyzer across all 8 platforms."""
        resolved_persona = self._resolve_persona(comment, persona)
        raw = comment.content or ""
        stripped = raw.strip()
        lower = stripped.lower()

        # 1. Empty or single-punctuation / pure emoji-or-punctuation noise
        if not stripped:
            return TriageAssessment(
                priority=CommentPriority.LOW_NOISE,
                sentiment_score=0.5,
                risk_score=0.0,
                should_notify_creator=False,
                triage_reason="low_noise: empty comment",
            )

        if len(stripped) <= 1 and not _ALNUM_OR_CJK_REGEX.search(stripped):
            return TriageAssessment(
                priority=CommentPriority.LOW_NOISE,
                sentiment_score=0.5,
                risk_score=0.02,
                should_notify_creator=False,
                triage_reason="low_noise: single punctuation or symbol",
            )

        if not _ALNUM_OR_CJK_REGEX.search(stripped):
            return TriageAssessment(
                priority=CommentPriority.LOW_NOISE,
                sentiment_score=0.6,
                risk_score=0.02,
                should_notify_creator=False,
                triage_reason="low_noise: emoji or punctuation only",
            )

        # 2. Explicit ad / bot spam -> LOW_NOISE
        spam_hits = [kw for kw in _SPAM_AD_PATTERNS if kw.lower() in lower]
        if spam_hits:
            return TriageAssessment(
                priority=CommentPriority.LOW_NOISE,
                sentiment_score=0.25,
                risk_score=0.35,
                should_notify_creator=False,
                triage_reason=f"low_noise: ad spam detected ({', '.join(spam_hits[:2])})",
            )

        # 3. Controversy / Bug reports / Negative feedback
        controversy_hits = [kw for kw in _CONTROVERSY_ZH_KEYWORDS if kw in stripped]
        en_controversy = [m.group(0) for m in _CONTROVERSY_EN_REGEX.finditer(stripped)]
        all_controversy = controversy_hits + en_controversy
        if all_controversy:
            risk = min(0.96, 0.78 + 0.05 * len(all_controversy))
            return TriageAssessment(
                priority=CommentPriority.CRITICAL_ALERT,
                sentiment_score=0.18,
                risk_score=_clamp01(risk),
                should_notify_creator=True,
                triage_reason=f"controversy_or_bug: matched {', '.join(all_controversy[:3])}",
            )

        # 4. Business / Collaboration / Media / Reprint inquiries
        biz_zh_hits = [kw for kw in _BUSINESS_ZH_KEYWORDS if kw in stripped]
        biz_en_hits = [m.group(0) for m in _BUSINESS_EN_REGEX.finditer(stripped)]
        all_biz = biz_zh_hits + biz_en_hits
        if all_biz:
            risk = min(0.90, 0.72 + 0.04 * len(all_biz))
            return TriageAssessment(
                priority=CommentPriority.CRITICAL_ALERT,
                sentiment_score=0.68,
                risk_score=_clamp01(risk),
                should_notify_creator=True,
                triage_reason=f"business_inquiry: matched {', '.join(all_biz[:3])}",
            )

        # 5. Custom persona escalation keywords (creator-configurable)
        persona_esc_hits = _matches_any_pattern(stripped, resolved_persona.escalation_keywords)
        if persona_esc_hits:
            return TriageAssessment(
                priority=CommentPriority.CRITICAL_ALERT,
                sentiment_score=0.25,
                risk_score=0.82,
                should_notify_creator=True,
                triage_reason=f"persona_escalation: matched {', '.join(persona_esc_hits[:3])}",
            )

        # 6. Substantive Technical / Content Questions
        has_qmark = ("?" in stripped) or ("？" in stripped)
        q_zh_hits = [kw for kw in _QUESTION_ZH_KEYWORDS if kw in stripped]
        q_en_hits = [m.group(0) for m in _QUESTION_EN_REGEX.finditer(stripped)]
        domain_hits = [kw for kw in _DOMAIN_INQUIRY_MARKERS if kw.lower() in lower]
        inquiry_cues = [kw for kw in _INQUIRY_INTENT_CUES if kw.lower() in lower]

        if has_qmark or q_zh_hits or q_en_hits or (len(stripped) >= 25 and domain_hits and inquiry_cues):
            triggers = []
            if has_qmark:
                triggers.append("question_mark")
            triggers.extend(q_zh_hits[:2])
            triggers.extend(q_en_hits[:2])
            if not triggers:
                triggers.extend(domain_hits[:2])
            return TriageAssessment(
                priority=CommentPriority.HIGH_VALUE,
                sentiment_score=0.66,
                risk_score=0.14,
                should_notify_creator=True,
                triage_reason=f"technical_or_content_question: {', '.join(triggers[:3])}",
            )

        # 7. Routine Safe Praise / Check-ins (plus persona whitelist patterns)
        praise_zh_hits = [kw for kw in _ROUTINE_PRAISE_ZH if kw in stripped]
        praise_en_hits = [m.group(0) for m in _ROUTINE_PRAISE_EN_REGEX.finditer(stripped)]
        whitelist_hits = _matches_any_pattern(stripped, resolved_persona.auto_reply_whitelist_patterns)
        all_praise = list(dict.fromkeys(praise_zh_hits + praise_en_hits + whitelist_hits))
        if all_praise:
            return TriageAssessment(
                priority=CommentPriority.ROUTINE_SAFE,
                sentiment_score=0.90,
                risk_score=0.05,
                should_notify_creator=False,
                triage_reason=f"routine_praise: matched {', '.join(all_praise[:3])}",
            )

        # 8. Long-form reader reflection (>= 25 chars with domain context or >= 32 chars sharing)
        if (len(stripped) >= 25 and domain_hits) or len(stripped) >= 32:
            return TriageAssessment(
                priority=CommentPriority.HIGH_VALUE,
                sentiment_score=0.74,
                risk_score=0.12,
                should_notify_creator=True,
                triage_reason="substantive_reflection: thoughtful long-form comment",
            )

        # 9. Default benign short comment
        return TriageAssessment(
            priority=CommentPriority.ROUTINE_SAFE,
            sentiment_score=0.65,
            risk_score=0.12,
            should_notify_creator=False,
            triage_reason="routine_interaction: short benign comment",
        )

    def _build_decision_payload(
        self,
        comment: CommentItem,
        persona: PlatformPersona,
    ) -> tuple[str, dict[str, dict[str, Any]]]:
        shared_input = (
            f"Platform: {comment.platform.value}\n"
            f"Post Title: {comment.post_title or '(untitled)'}\n"
            f"Author: {comment.author_name}\n"
            f"Persona Escalation Keywords: {', '.join(persona.escalation_keywords)}\n"
            f"Comment Content:\n{comment.content}"
        )
        questions: dict[str, dict[str, Any]] = {
            "priority": {
                "type": "choice",
                "instructions": (
                    "Classify this creator inbox comment into the single best triage priority tier."
                ),
                "criteria": {
                    CommentPriority.CRITICAL_ALERT.value: (
                        "Business/sponsorship/reprint/collaboration inquiry, bug report, factual error claim, "
                        "negative controversy, PR crisis, or persona escalation keyword."
                    ),
                    CommentPriority.HIGH_VALUE.value: (
                        "Substantive technical, domain, or content question, or thoughtful long-form reader reflection."
                    ),
                    CommentPriority.ROUTINE_SAFE.value: (
                        "Friendly praise, check-in, bookmarking, or routine positive support."
                    ),
                    CommentPriority.LOW_NOISE.value: (
                        "Empty comment, pure punctuation/emoji noise, or promotional spam."
                    ),
                },
            },
            "is_positive_sentiment": {
                "type": "noul",
                "instructions": "Does the comment express friendly, supportive, or constructive sentiment?",
            },
            "has_escalation_risk": {
                "type": "noul",
                "instructions": (
                    "Does this comment carry PR/controversy risk, report a bug/error, or involve commercial/licensing terms?"
                ),
            },
            "notify_creator": {
                "type": "noul",
                "instructions": (
                    "Should the human creator be personally notified to review or respond to this comment?"
                ),
            },
        }
        return shared_input, questions

    def _get_or_create_client(self) -> Any:
        if self._decision_client is not None:
            return self._decision_client
        from google import genai

        return genai.Client(
            api_key=self._gemini_api_key,
            http_options={"api_version": "v1beta"},
        )

    def _merge_decision_response(
        self,
        response: Any,
        deterministic: TriageAssessment,
    ) -> TriageAssessment:
        answers = getattr(response, "answers", None) or {}
        priority_ans = answers.get("priority")
        sentiment_ans = answers.get("is_positive_sentiment")
        risk_ans = answers.get("has_escalation_risk")
        notify_ans = answers.get("notify_creator")

        choice_val = getattr(priority_ans, "choice", None)
        try:
            live_priority = CommentPriority(choice_val) if choice_val else deterministic.priority
        except ValueError:
            live_priority = deterministic.priority

        # Calibrated Gemini Decision 2 noul spans [0, 1] directly
        live_sentiment = _clamp01(
            getattr(sentiment_ans, "noul", deterministic.sentiment_score)
        )
        live_risk = _clamp01(
            getattr(risk_ans, "noul", deterministic.risk_score)
        )
        notify_prob = float(
            getattr(notify_ans, "noul", 1.0 if deterministic.should_notify_creator else 0.0)
        )
        live_notify = notify_prob >= 0.5 or live_priority in (
            CommentPriority.CRITICAL_ALERT,
            CommentPriority.HIGH_VALUE,
        )

        # Enforce hard deterministic safety floor for CRITICAL_ALERT lexical hits
        if deterministic.priority == CommentPriority.CRITICAL_ALERT:
            live_priority = CommentPriority.CRITICAL_ALERT
            live_risk = max(live_risk, deterministic.risk_score, 0.7)
            live_notify = True
            reason_prefix = deterministic.triage_reason.split(":")[0]
            reason = f"{reason_prefix}: gemini-decision-2 + lexical guardrail ({deterministic.triage_reason})"
        else:
            if live_priority == CommentPriority.CRITICAL_ALERT:
                live_risk = max(live_risk, 0.72)
                live_notify = True
            elif live_priority == CommentPriority.ROUTINE_SAFE and deterministic.priority == CommentPriority.ROUTINE_SAFE:
                live_risk = min(live_risk, 0.18)
            reason = f"gemini-decision-2 ({live_priority.value}, base={deterministic.triage_reason})"

        return TriageAssessment(
            priority=live_priority,
            sentiment_score=live_sentiment,
            risk_score=_clamp01(live_risk),
            should_notify_creator=live_notify,
            triage_reason=reason,
        )

    def evaluate(
        self,
        comment: CommentItem,
        persona: PlatformPersona | None = None,
    ) -> TriageAssessment:
        """Synchronously evaluate a `CommentItem` (uses Gemini Decision 2 if enabled, else offline)."""
        resolved_persona = self._resolve_persona(comment, persona)
        deterministic = self.evaluate_deterministic(comment, resolved_persona)

        if not (self.allow_live_api and (self._gemini_api_key or self._decision_client is not None)):
            return deterministic

        try:
            client = self._get_or_create_client()
            shared_input, questions = self._build_decision_payload(comment, resolved_persona)
            response = client.decisions.create(
                model=self.decision_model,
                input=shared_input,
                questions=questions,
            )
            return self._merge_decision_response(response, deterministic)
        except Exception:
            return deterministic

    async def evaluate_async(
        self,
        comment: CommentItem,
        persona: PlatformPersona | None = None,
    ) -> TriageAssessment:
        """Asynchronously evaluate a `CommentItem` (uses `client.aio.decisions.create` if enabled)."""
        resolved_persona = self._resolve_persona(comment, persona)
        deterministic = self.evaluate_deterministic(comment, resolved_persona)

        if not (self.allow_live_api and (self._gemini_api_key or self._decision_client is not None)):
            return deterministic

        try:
            client = self._get_or_create_client()
            shared_input, questions = self._build_decision_payload(comment, resolved_persona)
            aio_surface = getattr(client, "aio", None)
            if aio_surface is not None and hasattr(aio_surface, "decisions"):
                response = await aio_surface.decisions.create(
                    model=self.decision_model,
                    input=shared_input,
                    questions=questions,
                )
            else:
                response = client.decisions.create(
                    model=self.decision_model,
                    input=shared_input,
                    questions=questions,
                )
            return self._merge_decision_response(response, deterministic)
        except Exception:
            return deterministic

    # Friendly aliases
    triage = evaluate
    triage_async = evaluate_async
