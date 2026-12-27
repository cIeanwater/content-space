---
name: content-adapt
description: >-
  Use this skill when the user wants to adapt an article, note, thread, podcast script,
  or video outline across any of the 8 supported creator platforms (Zhihu, Xiaohongshu,
  Bilibili, X, CSDN, WeChat Official Account, Xiaoyuzhou, YouTube), estimate cross-modal
  token and media costs, configure external platform MCP bridges, or export/publish
  platform-compliant artifacts. Don't use for live comment sync or audience reply
  drafting (use feedback-reply for those).
---

# Cross-Modal 1-to-8 Content Adaptation Workflow

Transform a single source piece into native, compliance-validated packages across up to eight creator ecosystems using the **Content Space** MCP server (`content-space_content-space`).

## Step 1: Clarify Source Modality, Target Platforms & Video Tier

1. Extract `title`, `raw_text` (weaving optional `> 核心论点：...` or `> 目标受众：...` header lines if supplied separately), `tags` (`list[str]`), and `source_modality` (`article_markdown`, `rich_html`, `visual_cards`, `micro_post_thread`, `audio_podcast`, `video_landscape`, or `video_short`).
2. Resolve `target_platforms` from the eight supported identifiers:
   `["zhihu", "xiaohongshu", "bilibili", "x", "csdn", "wechat_mp", "xiaoyuzhou", "youtube"]` (default to all 8 when the user asks for full-matrix adaptation).
3. Select `video_tier` for `bilibili` and `youtube`:
   - `l0_script_bundle`: Storyboard + spoken script + cover package (~`$0.00–$0.01`).
   - `l1_motion_slides` (**recommended default**): TTS voiceover + dynamic rendered slide frames + burned subtitles MP4 (~`$0.02`/platform, or `$0.00` offline deterministic fallback).
   - `l2_generative_ai`: Cloud generative video via `gemini-omni-1.2-flash` (~`$0.35`/platform; **always requires explicit creator approval**).
4. Set `source_modality: "video_short"` when the user asks for `9:16` vertical Shorts / Bilibili 竖屏; otherwise default to `"article_markdown"` or `"video_landscape"` for `16:9` HD landscape.

## Step 2: Run the Pre-Flight Cost & Feasibility Gate (`cs_estimate_cost`)

Always run `cs_estimate_cost` before invoking `cs_adapt_content`:

```json
{
  "title": "为什么多平台创作者需要统一的跨模态 Content IR",
  "raw_text": "<source markdown or transcript>",
  "target_platforms": ["zhihu", "xiaohongshu", "bilibili", "x", "csdn", "wechat_mp", "xiaoyuzhou", "youtube"],
  "video_tier": "l1_motion_slides"
}
```

- Inspect `total_estimated_cost_usd`, `budget_threshold_usd`, `requires_user_approval`, and itemized `items`.
- **Approval Gate**: If `requires_user_approval` is `true` (for example, `video_tier == "l2_generative_ai"` or total cost exceeds `budget_threshold_usd`), **stop and ask the user** whether to approve the higher spend or switch to `l1_motion_slides` / a cost-saver model route (`cs_update_routes` with `gemini-4-hydrogen`, `gemini-3.5-flash-lite`, or `deepseek-chat`). Never set `approved_high_cost: true` without explicit user consent.

## Step 3: Compile Multi-Modal Artifacts & Open Showcase (`cs_adapt_content` + `open_content_space`)

1. Call `cs_adapt_content` with its canonical payload (`title`, `raw_text`, `source_modality`, `target_platforms`, `tags`, `video_tier`, `approved_high_cost`; pass `approved_high_cost: true` **only** after explicit user approval).
2. Call `open_content_space` so the user can visually preview all generated assets—Xiaohongshu `3:4` visual cards, WeChat MP inline-CSS HTML, X numbered `1/N` thread cards, Xiaoyuzhou podcast audio + `00:00` Show Notes, and Bilibili/YouTube MP4 storyboards—inside Antigravity's side pane or inline MCP App view.

## Step 4: Validate Platform Compliance, Optional MCP Bridge & Publish (`cs_publish_artifact`)

1. Verify every returned `AdaptedArtifact` has `validation_passed: true` and empty `validation_warnings`:
   - `xiaohongshu`: Title `<= 20` chars, zero external URLs/domains, zero ad-law superlatives or WeChat diversion terms, `3:4` PNG cards attached.
   - `x`: Every `thread_items` post `<= 275` chars (lead hook `<= 240` chars), `<= 4` tags.
   - `wechat_mp`: Title `<= 64` chars, `2.35:1` cover, inline-CSS `rendered_html` with footnote-converted external links.
   - `csdn`: Starts with `[TOC]` and includes language-tagged fenced code blocks.
   - `xiaoyuzhou` / `youtube` / `bilibili`: Includes `00:00`-anchored timestamps/chapters.
2. *(Optional)* If the user wants to delegate publishing to an external community MCP server (e.g., `xiaohongshu-mcp`), register it via `cs_register_mcp_bridge` using **environment variable names only** in `env_keys` (never raw secrets in `args`).
3. Call `cs_publish_artifact` (`{"artifact_id": "<art_...>"}`) only for the platforms the user wants to export as publish-ready local bundles or push as remote API/MCP drafts, then summarize each `PublishResult.destination` and any `manual_next_steps`.
