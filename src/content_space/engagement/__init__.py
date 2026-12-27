"""Audience Persona, Interaction Triage, and Graded-Autonomy Reply Agent package."""

from content_space.engagement.personas import DEFAULT_PERSONAS, PersonaRegistry
from content_space.engagement.reply_agent import (
    PersonaReplyAgent,
    TextGeneratorCallback,
    detect_comment_language,
    sample_demo_comments,
    sanitize_reply_text,
    summarize_inbox,
)
from content_space.engagement.triage import InteractionTriageEngine, TriageAssessment

__all__ = [
    "DEFAULT_PERSONAS",
    "PersonaRegistry",
    "TriageAssessment",
    "InteractionTriageEngine",
    "TextGeneratorCallback",
    "PersonaReplyAgent",
    "detect_comment_language",
    "sanitize_reply_text",
    "sample_demo_comments",
    "summarize_inbox",
]
