"""Comprehensive unit tests for the 8-platform Audience Persona, Triage, and Reply Agent package."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from content_space.contracts import (
    AutonomyLevel,
    CommentItem,
    CommentPriority,
    PlatformId,
)
from content_space.engagement import (
    DEFAULT_PERSONAS,
    InteractionTriageEngine,
    PersonaRegistry,
    PersonaReplyAgent,
    TriageAssessment,
    detect_comment_language,
    sample_demo_comments,
    sanitize_reply_text,
    summarize_inbox,
)


def test_all_eight_personas_exist_with_distinct_same_topic_replies() -> None:
    """All 8 platform personas exist, default to GRADED_APPROVAL, and produce distinct replies on the same topic."""
    assert set(DEFAULT_PERSONAS.keys()) == set(PlatformId)
    registry = PersonaRegistry()
    personas = registry.list_personas()
    assert len(personas) == 8

    for persona in personas:
        assert persona.autonomy_level == AutonomyLevel.GRADED_APPROVAL
        assert persona.audience_profile
        assert persona.tone_keywords
        assert persona.style_instructions
        assert persona.signature_phrases
        assert persona.taboo_phrases
        assert persona.auto_reply_whitelist_patterns
        assert persona.escalation_keywords

    agent = PersonaReplyAgent(persona_registry=registry)
    shared_question = "请问在做多平台内容自动化适配时，怎么平衡模型推理成本与响应速度？"

    drafts_by_platform = {}
    for pid in PlatformId:
        cmt = CommentItem(
            platform=pid,
            post_title="多模态内容引擎实战",
            author_name="测试读者",
            content=shared_question,
        )
        draft = agent.draft_reply_sync(cmt)
        drafts_by_platform[pid] = draft
        assert draft.priority == CommentPriority.HIGH_VALUE
        assert draft.suggested_reply
        assert draft.alternative_reply
        assert draft.suggested_reply != draft.alternative_reply

        persona = registry.get_persona(pid)
        for taboo in persona.taboo_phrases:
            assert taboo.lower() not in draft.suggested_reply.lower()
            assert taboo.lower() not in draft.alternative_reply.lower()

    # All 8 platforms must produce noticeably distinct phrasing and vocabulary
    suggested_set = {d.suggested_reply for d in drafts_by_platform.values()}
    alternative_set = {d.alternative_reply for d in drafts_by_platform.values()}
    assert len(suggested_set) == 8
    assert len(alternative_set) == 8

    # Verify platform-characteristic tone markers
    assert "知友" in drafts_by_platform[PlatformId.ZHIHU].suggested_reply
    assert any(
        w in drafts_by_platform[PlatformId.XIAOHONGSHU].suggested_reply
        for w in ("宝子", "姐妹", "小贴士")
    )
    assert any(
        w in drafts_by_platform[PlatformId.BILIBILI].suggested_reply
        for w in ("老铁", "爆肝", "下次一定")
    )
    assert any(
        w in drafts_by_platform[PlatformId.X].suggested_reply
        for w in ("一针见血", "闭环", "背压")
    )
    assert any(
        w in drafts_by_platform[PlatformId.CSDN].suggested_reply
        for w in ("排查", "Schema", "CI")
    )
    assert any(
        w in drafts_by_platform[PlatformId.WECHAT_MP].suggested_reply
        for w in ("精选上墙", "读者", "判断力")
    )
    assert any(
        w in drafts_by_platform[PlatformId.XIAOYUZHOU].suggested_reply
        for w in ("老友回信", "耳机", "麦克风")
    )
    assert any(
        w in drafts_by_platform[PlatformId.YOUTUBE].suggested_reply
        for w in ("章节", "Structured Fallback", "评论区")
    )


@pytest.mark.asyncio
async def test_english_vs_chinese_language_following_on_x_and_youtube() -> None:
    """English comments on X and YouTube receive natural English replies; Chinese comments get Chinese replies."""
    agent = PersonaReplyAgent()

    x_en = CommentItem(
        platform=PlatformId.X,
        post_title="Async MCP Connectors",
        author_name="Liam",
        content="How do you prevent webhook backpressure from stalling downstream tasks?",
    )
    x_en_draft = await agent.draft_reply(x_en)
    assert detect_comment_language(x_en.content) == "en"
    assert x_en_draft.priority == CommentPriority.HIGH_VALUE
    assert "backpressure" in x_en_draft.suggested_reply.lower()
    # Ensure pure English output without Chinese characters on English X thread
    assert detect_comment_language(x_en_draft.suggested_reply) == "en"
    assert detect_comment_language(x_en_draft.alternative_reply) == "en"

    x_zh = CommentItem(
        platform=PlatformId.X,
        post_title="Async MCP Connectors",
        author_name="阿哲",
        content="这套多模型路由在生产环境怎么控制延迟？",
    )
    x_zh_draft = await agent.draft_reply(x_zh)
    assert detect_comment_language(x_zh.content) == "zh"
    assert detect_comment_language(x_zh_draft.suggested_reply) == "zh"

    yt_en = CommentItem(
        platform=PlatformId.YOUTUBE,
        post_title="Cross-Modal Pipeline Deep Dive",
        author_name="Sophia",
        content="Why did you choose a two-stage cost gate around 08:45 instead of dynamic batching?",
    )
    yt_en_draft = await agent.draft_reply(yt_en)
    assert yt_en_draft.priority == CommentPriority.HIGH_VALUE
    assert "08:45" in yt_en_draft.suggested_reply
    assert detect_comment_language(yt_en_draft.suggested_reply) == "en"
    assert detect_comment_language(yt_en_draft.alternative_reply) == "en"


@pytest.mark.asyncio
async def test_controversial_and_business_comments_escalate_even_under_auto_safe() -> None:
    """Controversial/bug and business collab comments always escalate to CRITICAL_ALERT + pending_review + notify."""
    registry = PersonaRegistry()
    for pid in PlatformId:
        registry.update_persona(pid, autonomy_level=AutonomyLevel.AUTO_SAFE)

    agent = PersonaReplyAgent(persona_registry=registry)

    business_comments = [
        CommentItem(
            platform=PlatformId.WECHAT_MP,
            author_name="品牌商务",
            content="您好，想咨询下月公众号专栏商务合作、转载授权以及稿费标准，请留个邮箱。",
        ),
        CommentItem(
            platform=PlatformId.YOUTUBE,
            author_name="TechSponsor",
            content="Hi! Would love to discuss a paid sponsor collab for your upcoming Q3 AI series.",
        ),
    ]

    for cmt in business_comments:
        draft = await agent.draft_reply(cmt)
        assert draft.priority == CommentPriority.CRITICAL_ALERT
        assert draft.risk_score >= 0.7
        assert draft.status == "pending_review"
        assert draft.should_notify_creator is True
        assert "business_inquiry" in draft.triage_reason

    controversial_comments = [
        CommentItem(
            platform=PlatformId.CSDN,
            author_name="debug_hunter",
            content="代码第三行直接报错 KeyError，这个参数说明完全不对，误导新手！",
        ),
        CommentItem(
            platform=PlatformId.X,
            author_name="skeptic_dev",
            content="This benchmark is wrong and there is an obvious race condition bug in the worker.",
        ),
        CommentItem(
            platform=PlatformId.XIAOHONGSHU,
            author_name="拔草小分队",
            content="按这个方法试了直接大翻车，太踩雷了！",
        ),
    ]

    for cmt in controversial_comments:
        draft = await agent.draft_reply(cmt)
        assert draft.priority == CommentPriority.CRITICAL_ALERT
        assert draft.risk_score >= 0.7
        assert draft.status == "pending_review"
        assert draft.should_notify_creator is True


@pytest.mark.asyncio
async def test_graded_autonomy_whitelist_vs_manual_only_and_low_noise() -> None:
    """Whitelisted routine praise auto-sends under GRADED_APPROVAL, queues under MANUAL_ONLY, and noise is ignored."""
    registry = PersonaRegistry()
    agent = PersonaReplyAgent(persona_registry=registry)

    praise_cmt = CommentItem(
        platform=PlatformId.BILIBILI,
        post_title="MCP 全栈解析",
        author_name="弹幕课代表",
        content="一键三连！太硬核干货了，收藏了慢慢看！",
    )

    # 1. Default GRADED_APPROVAL -> whitelisted ROUTINE_SAFE auto-sends without notifying creator
    draft_graded = await agent.draft_reply(praise_cmt)
    assert draft_graded.priority == CommentPriority.ROUTINE_SAFE
    assert draft_graded.risk_score < 0.2
    assert draft_graded.status == "auto_sent"
    assert draft_graded.should_notify_creator is False

    # 2. Non-whitelisted benign short comment under GRADED_APPROVAL -> stays pending_review + notify
    unwhitelisted_cmt = CommentItem(
        platform=PlatformId.BILIBILI,
        post_title="MCP 全栈解析",
        author_name="路人甲",
        content="今天刚刷到这个频道来逛逛",
    )
    draft_unwhitelisted = await agent.draft_reply(unwhitelisted_cmt)
    assert draft_unwhitelisted.priority == CommentPriority.ROUTINE_SAFE
    assert draft_unwhitelisted.status == "pending_review"
    assert draft_unwhitelisted.should_notify_creator is True

    # 3. Under AUTO_SAFE -> even non-whitelisted ROUTINE_SAFE auto-sends
    registry.update_persona(PlatformId.BILIBILI, autonomy_level=AutonomyLevel.AUTO_SAFE)
    draft_auto_safe = await agent.draft_reply(unwhitelisted_cmt)
    assert draft_auto_safe.status == "auto_sent"
    assert draft_auto_safe.should_notify_creator is False

    # 4. Under MANUAL_ONLY -> whitelisted routine praise stays pending_review & does not trigger high-priority alert
    registry.update_persona(PlatformId.BILIBILI, autonomy_level=AutonomyLevel.MANUAL_ONLY)
    draft_manual = await agent.draft_reply(praise_cmt)
    assert draft_manual.priority == CommentPriority.ROUTINE_SAFE
    assert draft_manual.status == "pending_review"
    assert draft_manual.should_notify_creator is False

    # High-value question under MANUAL_ONLY -> pending_review + should_notify_creator=True
    question_cmt = CommentItem(
        platform=PlatformId.BILIBILI,
        author_name="求学者",
        content="请问这期视频里的字幕烧录时间轴是怎么对齐的？",
    )
    draft_manual_q = await agent.draft_reply(question_cmt)
    assert draft_manual_q.priority == CommentPriority.HIGH_VALUE
    assert draft_manual_q.status == "pending_review"
    assert draft_manual_q.should_notify_creator is True

    # 5. Spam / pure punctuation noise under GRADED_APPROVAL -> status == "ignored"
    registry.update_persona(PlatformId.BILIBILI, autonomy_level=AutonomyLevel.GRADED_APPROVAL)
    for noisy_text in ("", "。", "🔥🔥👍", "刷单兼职日结300免费领课"):
        noise_cmt = CommentItem(
            platform=PlatformId.BILIBILI,
            author_name="bot",
            content=noisy_text,
        )
        noise_draft = await agent.draft_reply(noise_cmt)
        assert noise_draft.priority == CommentPriority.LOW_NOISE
        assert noise_draft.status == "ignored"
        assert noise_draft.should_notify_creator is False


def test_persona_registry_persistence_to_disk(tmp_path: Path) -> None:
    """Persona updates persist cleanly to `<data_dir>/personas.json` and reload without mutating defaults."""
    reg1 = PersonaRegistry(data_dir=tmp_path)
    updated = reg1.update_persona(
        PlatformId.ZHIHU,
        autonomy_level=AutonomyLevel.MANUAL_ONLY,
        style_instructions="保持学术严谨，每条回复附带边界条件说明。",
        auto_reply_whitelist_patterns=["赞同", "感谢分享"],
        escalation_keywords=["撤稿", "数据异常"],
    )
    assert updated.autonomy_level == AutonomyLevel.MANUAL_ONLY
    assert updated.auto_reply_whitelist_patterns == ["赞同", "感谢分享"]
    assert updated.escalation_keywords == ["撤稿", "数据异常"]

    json_file = tmp_path / "personas.json"
    assert json_file.exists()
    persisted_raw = json.loads(json_file.read_text(encoding="utf-8"))
    assert persisted_raw["zhihu"]["autonomy_level"] == "manual_only"

    # Reload in a brand-new PersonaRegistry instance
    reg2 = PersonaRegistry(data_dir=tmp_path)
    reloaded_zhihu = reg2.get_persona(PlatformId.ZHIHU)
    assert reloaded_zhihu.autonomy_level == AutonomyLevel.MANUAL_ONLY
    assert reloaded_zhihu.style_instructions == "保持学术严谨，每条回复附带边界条件说明。"
    assert reloaded_zhihu.auto_reply_whitelist_patterns == ["赞同", "感谢分享"]
    assert reloaded_zhihu.escalation_keywords == ["撤稿", "数据异常"]

    # Untouched platform & global DEFAULT_PERSONAS remain intact
    assert reg2.get_persona(PlatformId.XIAOHONGSHU).autonomy_level == AutonomyLevel.GRADED_APPROVAL
    assert DEFAULT_PERSONAS[PlatformId.ZHIHU].autonomy_level == AutonomyLevel.GRADED_APPROVAL

    # Custom persisted escalation keyword triggers CRITICAL_ALERT immediately
    engine = InteractionTriageEngine(persona_registry=reg2)
    priority, _sent, risk, notify, reason = engine.evaluate(
        CommentItem(
            platform=PlatformId.ZHIHU,
            author_name="同行学者",
            content="表二第三组样本似乎存在数据异常，建议核查。",
        )
    )
    assert priority == CommentPriority.CRITICAL_ALERT
    assert risk >= 0.7
    assert notify is True
    assert "数据异常" in reason


@pytest.mark.asyncio
async def test_demo_comments_and_inbox_summary_and_taboo_sanitization() -> None:
    """`sample_demo_comments` covers all 8 platforms and `summarize_inbox` aggregates counts accurately."""
    demos = sample_demo_comments()
    assert len(demos) == 8
    assert {c.platform for c in demos} == set(PlatformId)

    agent = PersonaReplyAgent()
    drafts = await agent.process_comments(demos)
    summary = summarize_inbox(drafts)

    assert summary["total"] == 8
    assert summary["by_priority"][CommentPriority.CRITICAL_ALERT.value] == 2
    assert summary["by_priority"][CommentPriority.HIGH_VALUE.value] == 4
    assert summary["by_priority"][CommentPriority.ROUTINE_SAFE.value] == 2
    assert summary["by_status"]["auto_sent"] == 2
    assert summary["by_status"]["pending_review"] == 6
    assert summary["notifications_required"] == 6
    assert summary["platform_alerts"]["wechat_mp"] == 1
    assert summary["platform_alerts"]["csdn"] == 1
    assert "bilibili" not in summary["platform_alerts"]
    assert "youtube" not in summary["platform_alerts"]

    # Verify custom text_generator integration & strict taboo stripping
    async def leaky_text_generator(
        prompt: str, system_instruction: str, platform: PlatformId
    ) -> tuple[str, str, float]:
        payload = json.dumps(
            {
                "suggested_reply": "抱抱宝子！详细模板可以加微或者私我VX发你哦~",
                "alternative_reply": "姐妹请知悉，加我微信领取完整配色卡！",
            },
            ensure_ascii=False,
        )
        return payload, "gemini-helium", 0.0002

    custom_agent = PersonaReplyAgent(text_generator=leaky_text_generator)
    xhs_draft = await custom_agent.draft_reply(
        CommentItem(
            platform=PlatformId.XIAOHONGSHU,
            author_name="小甜梨",
            content="请问这套卡片配色参数怎么调呀？",
        )
    )
    assert xhs_draft.model_used == "gemini-helium"
    for forbidden in ("加微", "私我VX", "加我微信", "请知悉"):
        assert forbidden not in xhs_draft.suggested_reply
        assert forbidden not in xhs_draft.alternative_reply
    assert sanitize_reply_text("测试加微与私我VX导流", ["加微", "私我VX"]) == "测试与导流"


@pytest.mark.asyncio
async def test_gemini_decision_2_dual_engine_and_fallback() -> None:
    """`InteractionTriageEngine` integrates with `gemini-decision-2` `[0, 1]` noul scores and falls back on error."""

    class MockDecisionsSurface:
        def __init__(self, should_fail: bool = False) -> None:
            self.should_fail = should_fail
            self.calls: list[dict] = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            if self.should_fail:
                raise RuntimeError("simulated network failure")
            return SimpleNamespace(
                answers={
                    "priority": SimpleNamespace(choice="high_value", confidence=0.94),
                    "is_positive_sentiment": SimpleNamespace(noul=0.998, confidence=0.998),
                    "has_escalation_risk": SimpleNamespace(noul=0.002, confidence=0.998),
                    "notify_creator": SimpleNamespace(noul=0.92, confidence=0.92),
                }
            )

    mock_surface = MockDecisionsSurface(should_fail=False)
    mock_client = SimpleNamespace(decisions=mock_surface)

    engine = InteractionTriageEngine(
        allow_live_api=True,
        decision_client=mock_client,
    )
    cmt = CommentItem(
        platform=PlatformId.ZHIHU,
        author_name="理性读者",
        content="关于第三部分的推理延迟曲线，想听听作者对长上下文缓存命中率的看法。",
    )
    res = engine.evaluate(cmt)
    assert isinstance(res, TriageAssessment)
    assert res.priority == CommentPriority.HIGH_VALUE
    assert res.sentiment_score == 0.998
    assert res.risk_score == 0.002
    assert res.should_notify_creator is True
    assert "gemini-decision-2" in res.triage_reason
    assert mock_surface.calls[0]["model"] == "gemini-decision-2"

    # Fallback on exception preserves offline deterministic accuracy
    failing_client = SimpleNamespace(decisions=MockDecisionsSurface(should_fail=True))
    fallback_engine = InteractionTriageEngine(
        allow_live_api=True,
        decision_client=failing_client,
    )
    fb_res = await fallback_engine.evaluate_async(
        CommentItem(
            platform=PlatformId.CSDN,
            author_name="coder",
            content="运行直接报错 TypeError，是不是版本不对？",
        )
    )
    assert fb_res.priority == CommentPriority.CRITICAL_ALERT
    assert fb_res.risk_score >= 0.7
    assert fb_res.should_notify_creator is True


@pytest.mark.parametrize(
    ("text", "expected_priority", "expect_notify"),
    [
        ("希望能洽谈合作项目", CommentPriority.CRITICAL_ALERT, True),
        ("请问有商务对接方式吗", CommentPriority.CRITICAL_ALERT, True),
        ("申请文章转载白名单", CommentPriority.CRITICAL_ALERT, True),
        ("想获取视频片段授权", CommentPriority.CRITICAL_ALERT, True),
        ("Open to a sponsor slot next month", CommentPriority.CRITICAL_ALERT, True),
        ("Let's do a creator collab", CommentPriority.CRITICAL_ALERT, True),
        ("方便发一下联系邮箱吗", CommentPriority.CRITICAL_ALERT, True),
        ("专栏约稿稿费从优", CommentPriority.CRITICAL_ALERT, True),
        ("这个推导结论明显不对", CommentPriority.CRITICAL_ALERT, True),
        ("运行脚本一直报错", CommentPriority.CRITICAL_ALERT, True),
        ("这种说法很容易误导读者", CommentPriority.CRITICAL_ALERT, True),
        ("纯属胡说八道", CommentPriority.CRITICAL_ALERT, True),
        ("这段涉嫌抄袭原帖", CommentPriority.CRITICAL_ALERT, True),
        ("Found a nasty bug in step 2", CommentPriority.CRITICAL_ALERT, True),
        ("The latency formula here is wrong", CommentPriority.CRITICAL_ALERT, True),
        ("不少同行都在质疑这组基准", CommentPriority.CRITICAL_ALERT, True),
        ("线上实测彻底翻车了", CommentPriority.CRITICAL_ALERT, True),
        ("这套方案支持本地离线跑吗?", CommentPriority.HIGH_VALUE, True),
        ("多模态导出耗时大概多久？", CommentPriority.HIGH_VALUE, True),
        ("请问配音模型支持双人对话吗", CommentPriority.HIGH_VALUE, True),
        ("怎么配置自定义 MCP 连接器", CommentPriority.HIGH_VALUE, True),
        ("如何控制跨平台改写的 Token 开销", CommentPriority.HIGH_VALUE, True),
        ("为什么这里选择异步队列架构", CommentPriority.HIGH_VALUE, True),
        ("新手求教本地部署环境要求", CommentPriority.HIGH_VALUE, True),
        ("How do you structure persona prompts", CommentPriority.HIGH_VALUE, True),
        ("Why keep deterministic fallbacks in CI", CommentPriority.HIGH_VALUE, True),
        (
            "Curious about your architecture trade-off for multi-model routing latency in production",
            CommentPriority.HIGH_VALUE,
            True,
        ),
        ("", CommentPriority.LOW_NOISE, False),
        ("?", CommentPriority.LOW_NOISE, False),
        ("！", CommentPriority.LOW_NOISE, False),
        ("free crypto giveaway click here to win", CommentPriority.LOW_NOISE, False),
        ("赞", CommentPriority.ROUTINE_SAFE, False),
        ("干货满满", CommentPriority.ROUTINE_SAFE, False),
        ("收藏了", CommentPriority.ROUTINE_SAFE, False),
        ("必须三连", CommentPriority.ROUTINE_SAFE, False),
        ("太厉害了", CommentPriority.ROUTINE_SAFE, False),
        ("学到了很多", CommentPriority.ROUTINE_SAFE, False),
        ("深度好文", CommentPriority.ROUTINE_SAFE, False),
        ("前排打卡", CommentPriority.ROUTINE_SAFE, False),
        ("抢到沙发", CommentPriority.ROUTINE_SAFE, False),
        ("Thanks for sharing", CommentPriority.ROUTINE_SAFE, False),
        ("Great post as always", CommentPriority.ROUTINE_SAFE, False),
    ],
)
def test_deterministic_lexical_analyzer_exhaustive_matrix(
    text: str,
    expected_priority: CommentPriority,
    expect_notify: bool,
) -> None:
    """Every required lexical & structural trigger maps deterministically to its canonical priority."""
    engine = InteractionTriageEngine()
    cmt = CommentItem(
        platform=PlatformId.ZHIHU,
        author_name="matrix_tester",
        content=text,
    )
    priority, sentiment, risk, should_notify, reason = engine.evaluate(cmt)
    assert priority == expected_priority, f"Failed for {text!r}: got {priority} ({reason})"
    assert should_notify is expect_notify
    assert 0.0 <= sentiment <= 1.0
    assert 0.0 <= risk <= 1.0
    if expected_priority == CommentPriority.CRITICAL_ALERT:
        assert risk >= 0.7

