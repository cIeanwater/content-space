# Content Space

<p align="center">
  <img src="assets/logo.svg" alt="Content Space Logo" width="112" height="112" />
</p>

<p align="center">
  <strong>One Source, Eight Ecosystems, Every Modality.</strong><br/>
  Open-Source <strong>Antigravity Plugin &amp; Dual-Mode MCP App</strong> for cross-modal content adaptation, cost-gated multi-model routing, live audience sync, and graded-autonomy persona engagement across <strong>Zhihu (知乎), Xiaohongshu (小红书), Bilibili, X, CSDN, WeChat Official Account (微信公众号), Xiaoyuzhou (小宇宙), and YouTube</strong>.
</p>

<p align="center">
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-macOS%20%7C%20Windows%20%7C%20Ubuntu-2563eb" alt="Cross-Platform CI" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-0f9d58" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Antigravity-Plugin%20%2B%20MCP%20App%20(SEP--1865)-7c3aed" alt="Antigravity Plugin & MCP App" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-f59e0b" alt="MIT License" /></a>
</p>

---

## Why Content Space?

Modern bilingual creators and engineering teams rarely publish in just one format. A single deep technical essay or product note often needs to become:

- A thesis-first **Zhihu (知乎)** column and `[TOC]`-indexed **CSDN** engineering blog,
- `3:4` visual knowledge cards with Advertising-Law-safe Emoji copy for **Xiaohongshu (小红书)**,
- Inline-CSS rich HTML with footnote-converted links for **WeChat Official Account (微信公众号)**,
- A numbered `< 280`-character builder thread for **X (Twitter)**,
- A natural conversational episode with `00:00`-anchored Show Notes for **Xiaoyuzhou (小宇宙)**, and
- `16:9` HD or `9:16` Shorts storyboard/motion-slide MP4 packages with `00:00` chapters for **Bilibili** and **YouTube**.

**Content Space** unifies that entire workflow—plus live comment sync, AI high-value feedback curation, and audience-persona reply drafting—into one **portable Antigravity Plugin** (`macOS`, `Windows`, `Linux`) that runs seamlessly both **inside Antigravity's embedded MCP App side pane** and as a **standalone local Web & CLI studio**, even with `$0.00` deterministic offline fallbacks when no API keys are configured.

---

## System Architecture

```mermaid
flowchart TB
    Source["Creator Source Input (Markdown / Notes / Transcript / Code)"]
    IR["Canonical Content IR (ContentIRParser: Thesis + Semantic Sections + Assets)"]

    subgraph Core["Cost-First Routing & Zero-Leak Storage"]
        Gate["CostEstimatorGate (Pre-Flight USD & L2 Video Approval Gate)"]
        Router["ModelRouter (gemini-4-hydrogen / 3.5-flash-lite / decision-2 / DeepSeek / Offline $0)"]
        Store["ContentSpaceStore (SQLite WAL + Zero-Secret RuntimeSettings)"]
    end

    subgraph DAG["Cross-Modal Synthesis Pipeline"]
        TextPipe["Platform Native Rewriters & CJK Typography Polish"]
        VisualPipe["VisualCardRenderer (Pillow 3:4 Cards, Covers & WeChat Inline HTML)"]
        AudioPipe["PodcastAudioSynthesizer (Gemini TTS / Deterministic WAV + 00:00 Notes)"]
        VideoPipe["TieredVideoComposer (L0 Script / L1 FFmpeg Motion Slides / L2 Omni 1.2 Flash)"]
    end

    subgraph Ecosystems["8 First-Class Platform Adapters & Connectors"]
        P1["Zhihu (知乎) & CSDN"]
        P2["Xiaohongshu (小红书) & WeChat MP (公众号)"]
        P3["X (Twitter) & Xiaoyuzhou (小宇宙)"]
        P4["Bilibili & YouTube (16:9 HD / 9:16 Shorts)"]
        Bridge["ExternalMCPBridgeRegistry (Zero-Code Stdio Community MCP Plug-ins)"]
    end

    subgraph Engagement["Live Sync & Graded-Autonomy Engagement"]
        Triage["InteractionTriageEngine (Critical Alert / High Value / Anti-Injection Shield)"]
        Reply["PersonaReplyAgent (8 Platform Personas + A/B Drafts + Whitelist Auto-Safe)"]
    end

    UI["Dual-Mode Unified Showcase (Antigravity Embedded ui:// MCP App + FastAPI Web UI)"]

    Source --> IR
    IR --> Gate
    Gate --> Router
    Router --> TextPipe
    Router --> VisualPipe
    Router --> AudioPipe
    Router --> VideoPipe
    TextPipe --> P1
    TextPipe --> P3
    VisualPipe --> P2
    AudioPipe --> P3
    VideoPipe --> P4
    P1 --> Bridge
    P2 --> Bridge
    P3 --> Bridge
    P4 --> Bridge
    Bridge --> Store
    Triage --> Reply
    Reply --> Store
    Store <--> UI
```

---

## Eight-Platform Adaptation & Compliance Matrix

Every generated `AdaptedArtifact` is validated against its declarative `PlatformSpec` before export or API/MCP publishing:

| Platform | ID | Primary Modality | Cover Ratio | Limits (Title / Body / Tags) | Default Connector | Built-in Native Formatting & Compliance Guardrails | Audience Persona Voice |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **知乎 (Zhihu)** | `zhihu` | `article_markdown` | `16:9` | `100` / `50,000` / `5` | `export_bundle` | Thesis-first (`## 核心结论`), structured arguments, open closing debate question; blocks lead-gen spam (`扫码进群`, `私信领资料`) | Rational scholar & industry practitioner |
| **小红书 (Xiaohongshu)** | `xiaohongshu` | `visual_cards` | `3:4` | `20` / `1,000` / `10` | `export_bundle` | Renders multi-slide `3:4` PNG cards; strips Markdown/URLs/domains, Advertising-Law superlatives (`全网第一`, `100%`), and WeChat diversion (`+v`, `微信号`) | Warm, high-empathy creator (official Dandelion/蒲公英 collab routing) |
| **Bilibili** | `bilibili` | `video_landscape` / `video_short` | `16:9` / `9:16` | `80` / `2,000` / `12` | `export_bundle` | 5-second opening hook (`【前5秒高能看点】`), bullet-chat (`弹幕`) cues, `00:00` jump timestamps, `1280x720` or `720x1280` MP4 | Hardcore tech-savvy UP主 (花火/public email routing) |
| **X (Twitter)** | `x` | `micro_post_thread` | `16:9` | `280` / `280` / `4` | `official_api` | Numbered `1/N` thread (`1/N <= 240` chars, all items `<= 275` chars); replies enforced `< 280` weighted chars (CJK = 2) | Crisp bilingual builder (`EN` / `ZH` auto-detected) |
| **CSDN** | `csdn` | `article_markdown` | `16:9` | `100` / `60,000` / `5` | `export_bundle` | Prepends `[TOC]` + technical abstract; ensures explicit language identifiers on all fenced code blocks | Pragmatic geek engineer (3-step reproducible debugging) |
| **微信公众号 (WeChat MP)** | `wechat_mp` | `rich_html` | `2.35:1` | `64` / `25,000` / `3` | `official_api` | Compiles sanitizer-safe inline-CSS HTML; converts external links into end-of-article footnotes; blocks induced-sharing phrases | Calm, thoughtful columnist |
| **小宇宙 (Xiaoyuzhou)** | `xiaoyuzhou` | `audio_podcast` | `1:1` | `80` / `10,000` / `5` | `export_bundle` | Conversational spoken script + synthesized WAV/MP3 audio + `00:00`-anchored clickable Show Notes | Relaxed late-night podcast host (`MM:SS` listener callbacks) |
| **YouTube** | `youtube` | `video_landscape` / `video_short` | `16:9` / `9:16` | `100` / `5,000` / `15` | `official_api` | SEO keyword-led title, `00:00`-anchored Chapters to activate player timeline segments, `16:9` HD or `9:16` Shorts MP4 | Structured global creator (`EN` / `ZH` + timestamp guidance) |

---

## Tiered Cross-Modal Video & Cost Gate (`CostEstimatorGate`)

Generative media costs can escalate quickly if left unchecked. Content Space puts creators in full control through **cost-first model routing** and a **three-tier video synthesis strategy**:

| Video Tier | Enum Value | Synthesis Pipeline | Typical Spend / Platform | Approval Policy |
| :--- | :--- | :--- | :--- | :--- |
| **L0 · Storyboard Pack** | `l0_script_bundle` | Scene-by-scene storyboard + spoken script + `00:00` chapters + rendered cover PNG | `$0.00 – $0.005` | Auto-approved within budget |
| **L1 · Motion Slides MP4** *(Default)* | `l1_motion_slides` | TTS voiceover (`gemini-3.8-flash-lite-tts` or `$0` offline WAV) + rendered HD slides + burned subtitles via FFmpeg (`imageio-ffmpeg`) | `~$0.02` (`$0.00` offline) | Auto-approved within budget (`<= $0.20`) |
| **L2 · Generative AI Video** | `l2_generative_ai` | Cloud generative video clips via `gemini-omni-1.2-flash` + voiceover composition | `~$0.35+` | **Always requires explicit human approval** (`requires_user_approval = true`) |

### Built-In Cost-Efficiency Model Presets

Switch presets live from the UI **Models & Budget** tab or via `cs_update_routes`:

- `hydrogen_saver` *(Default)*: `gemini-4-hydrogen` (`$0.35 / $1.40` per 1M tokens) for 8-platform rewrites & persona replies + `gemini-3.5-flash-lite` (`$0.10 / $0.40`) for triage + `$0` Pillow visual cards.
- `ultra_flash_lite`: `gemini-3.5-flash-lite` & `gemini-3.1-flash-lite` across all text tasks for minimum Gemini token spend.
- `deepseek_saver` / `openai_mini`: `deepseek-chat` or `gpt-4o-mini` with automatic `gemini-3.5-flash-lite` cross-provider failover.
- `balanced`: `gemini-helium` + `gemini-4-hydrogen` for higher editorial reasoning depth.
- `offline_local`: **100% deterministic local execution (`$0.00` spend, zero network calls required)**.

---

## Live Sync & AI Feedback Curation Workflow

Content Space closes the post-publication loop across all 8 platforms:

1. **Live Cross-Platform Sync (`cs_sync_live_updates`)**: Polls connected platform APIs, registered external MCP bridges, or local sandbox connectors for fresh follower/view deltas and incoming reader comments.
2. **Calibrated Triage & Anti-Injection Shield (`cs_curate_valuable_feedback` / `cs_triage_comment`)**:
   - Classifies every comment into `critical_alert` (bug reports, factual disputes, PR risks, urgent sponsorship inquiries), `high_value` (substantive technical or timestamped reader questions), `routine_safe`, or `low_noise`.
   - Optionally leverages `gemini-decision-2` (`v1beta` Decisions API, 0 output tokens) for calibrated `noul`, `choice`, and `score` triage probabilities.
   - Sandboxes untrusted reader text (`<untrusted_comment>`) and blocks prompt-injection payloads, phishing links, and off-platform lead-gen lures (`+V`, WeChat IDs) from ever triggering automated replies.
3. **Persona-Authentic A/B Drafting & Graded Autonomy (`PersonaReplyAgent`)**:
   - Drafts two distinct, culturally authentic reply variants (`suggested_reply` and `alternative_reply`) matching each platform's persona and detected comment language (`zh` / `en`).
   - Enforces three selectable autonomy modes per platform (`cs_update_persona`):
     - `manual_only`: Draft and alert only; never auto-send.
     - `graded_approval` *(Default)*: Queue `critical_alert` and `high_value` items for creator approval; auto-send only verified low-risk (`risk_score < 0.2`) whitelist praise.
     - `auto_safe`: Auto-reply routine positive interactions while escalating sensitive, technical, or business threads.
4. **Human-Confirmed Dispatch (`cs_decide_reply` / `cs_send_direct_reply`)**: Approve, edit, ignore, or send direct replies from either chat or the embedded Content Space Inbox UI.

---

## Installation & Dual-Mode Usage Guide (macOS, Windows, Linux)

### 1. Prerequisites & Bootstrap

- **Python**: `>= 3.11` (`3.11`, `3.12`, or `3.13`)
- **uv**: [Astral `uv`](https://docs.astral.sh/uv/) (`brew install uv` on macOS, `winget install --id=Astral-sh.uv -e` on Windows, or `curl -LsSf https://astral.sh/uv/install.sh | sh` on Linux/macOS)

Clone the repository, sync dependencies, and run the cross-platform health check:

```bash
git clone https://github.com/content-space/content-space.git
cd content-space
uv sync --extra dev
uv run python scripts/bootstrap.py --check
```

To initialize a local untracked `.env` from `.env.example` (atomic `0600` creation where supported; never overwrites an existing `.env`):

```bash
uv run python scripts/bootstrap.py --init-env
```

---

### 2. Mode A: Native Antigravity Plugin & Embedded MCP App (macOS / Windows / Linux)

Link the repository into Antigravity's global `plugins/` directory. Because `mcp_config.json` uses portable `${PLUGIN_ROOT}`, `${PLUGIN_DATA}`, `uv`, `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`, and `UV_NO_PROGRESS=1`, the exact same bundle works identically across **macOS, Windows, and Linux** without hardcoded paths:

#### macOS / Linux (`zsh` / `bash`)

```bash
mkdir -p ~/.gemini/config/plugins
ln -sfn "$(pwd)" ~/.gemini/config/plugins/content-space
```

> **macOS GUI `PATH` Tip**: If Antigravity is launched from Finder/Dock and `uv` was installed into `~/.local/bin/uv` or `/opt/homebrew/bin/uv` outside the macOS GUI `PATH`, symlink `uv` once into `/usr/local/bin` (`sudo mkdir -p /usr/local/bin && sudo ln -sf "$(command -v uv)" /usr/local/bin/uv`) so desktop MCP servers always locate `uv`.

#### Windows (`PowerShell`)

Directory Junctions on Windows require **no Administrator privileges** and work idempotently on PowerShell 5.1 and PowerShell 7+:

```powershell
New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.gemini\config\plugins" | Out-Null
if (Test-Path -LiteralPath "$env:USERPROFILE\.gemini\config\plugins\content-space") {
  $it = Get-Item -LiteralPath "$env:USERPROFILE\.gemini\config\plugins\content-space" -Force
  if ($it.Attributes -band [IO.FileAttributes]::ReparsePoint) { $it.Delete() }
}
New-Item -ItemType Junction -Path "$env:USERPROFILE\.gemini\config\plugins\content-space" -Target (Get-Location).Path | Out-Null
```

#### Activate & Use Inside Antigravity

1. Open **[content-space](customization://content-space)** inside Antigravity (**Customizations -> Plugins -> Content Space**) to verify the plugin is enabled.
   - Keep the linked install directory named `content-space`—Antigravity keys `customization://<dir>` on the install directory name, and namespaces the bundled MCP server as **`content-space_content-space`**.
   - Persistent SQLite WAL data, generated visual cards, audio, and exported bundles are stored cleanly under `${PLUGIN_DATA}` without polluting your git repository.
   - After pulling new code updates, restart **`content-space_content-space`** from **MCP Servers** settings so the running stdio process reloads the latest code.
2. Click any of the **3 starter prompts** on the plugin card, open **Content Space** from the side-pane **`+`** menu / global sidebar (`open_content_space`), or ask the agent naturally:
   - *"将我的深度文章一键跨模态适配到知乎、小红书图卡、B站、X、公众号等 8 大平台"* (activates `skills/content-adapt/SKILL.md`)
   - *"实时同步 8 大平台互动评论，用 AI 精选高价值提问并生成各平台人设回复草稿"* (activates `skills/feedback-reply/SKILL.md`)
   - *"打开 Content Space 全域内容空间面板，预览跨模态产物与模型成本路由"* (renders `ui://content-space/app.html` live in the side pane)

---

### 3. Mode B: Standalone Local Web Studio & CLI

You can also run Content Space outside Antigravity in any browser or terminal on macOS, Windows, or Linux:

```bash
# Run environment, provider, and database diagnostics
uv run content-space doctor

# Launch the standalone FastAPI + Unified Showcase Web Studio (default http://127.0.0.1:8765)
uv run content-space web --host 127.0.0.1 --port 8765

# Run the MCP server directly over stdio (for MCP Inspector or other MCP hosts)
uv run content-space-mcp --data-dir .plugin_data
```

---

## Bundled Plugin Customizations & MCP Tool Reference

```text
content-space/
├── plugin.json                        # Strict Antigravity plugin manifest
├── mcp_config.json                    # Cross-platform uv stdio MCP server (${PLUGIN_ROOT}, ${PLUGIN_DATA})
├── assets/logo.svg                    # High-contrast 1-to-8 hub vector icon (Light & Dark themes)
├── rules/AGENTS.md                    # Always-on secret, cost-gate, compliance & reply safety guardrails
├── skills/
│   ├── content-adapt/SKILL.md         # 1-to-8 cross-modal adaptation & publishing runbook
│   └── feedback-reply/SKILL.md        # Live sync, AI feedback curation & graded-autonomy reply runbook
├── agents/omni-chief-editor.md        # Bilingual editorial & community operations specialist agent
└── scripts/bootstrap.py               # Pure-stdlib macOS/Windows/Linux setup & health check helper
```

| MCP Tool (`content-space_content-space`) | Purpose |
| :--- | :--- |
| `open_content_space` | Opens the interactive Content Space MCP App (`ui://content-space/app.html`) inline, in `aux_pane`, or `global` view |
| `cs_get_dashboard` | Returns unified 8-platform metrics, content IRs, artifacts, triaged inbox drafts, personas, routes, and MCP bridges |
| `cs_estimate_cost` | Runs `CostEstimatorGate` pre-flight feasibility & itemized USD estimate before synthesis |
| `cs_adapt_content` | Compiles `CanonicalContentIR` into compliance-checked multi-modal packages across selected platforms |
| `cs_publish_artifact` | Exports a local publish-ready bundle or publishes via Official API / registered External MCP Bridge |
| `cs_sync_live_updates` | Syncs latest account analytics, post engagement deltas, and newly arrived comments across platforms |
| `cs_curate_valuable_feedback` | Triages and ranks `critical_alert` and `high_value` reader comments with persona A/B reply drafts |
| `cs_triage_comment` | Triages an individual comment and generates Variant A & Variant B persona replies |
| `cs_decide_reply` | Approves (with optional edit) or ignores a queued `ReplyDraft` under Graded Autonomy |
| `cs_send_direct_reply` | Dispatches a direct creator-approved reply to a comment after taboo/URL/length sanitization |
| `cs_update_persona` | Updates a platform's `AutonomyLevel` (`manual_only`, `graded_approval`, `auto_safe`) and voice style |
| `cs_update_routes` | Updates capability/platform model routes (`ModelRouteConfig`) and auto-approval `budget_threshold_usd` |
| `cs_register_mcp_bridge` | Binds any platform to an external stdio MCP server without code changes (`env_keys` variable names only) |

---

## External Community MCP Plug-In Guide (Zero Code)

Want to delegate publishing or metrics polling on **Xiaohongshu**, **Bilibili**, **Zhihu**, or any other ecosystem to a community stdio MCP server? Register a bridge via the UI **Bind External MCP** modal or `cs_register_mcp_bridge`:

```json
{
  "platform": "xiaohongshu",
  "server_name": "community-xhs-mcp",
  "command": "uvx",
  "args": ["xiaohongshu-mcp-server"],
  "env_keys": ["XHS_SESSION_TOKEN"],
  "publish_tool_name": "publish_post",
  "metrics_tool_name": "get_metrics"
}
```

- **Security Invariant**: `env_keys` accepts **only environment variable identifiers** (`^[A-Za-z_][A-Za-z0-9_]*$`). Raw `KEY=VALUE` secrets in `args` or `env_keys` and shell metacharacters / `..` path traversal in `command` are automatically rejected by `ExternalMCPBridgeConfig`.
- **Expected External Tool Payloads**:
  - `publish_post` receives `artifact_id`, `platform`, `modality`, `title`, `subtitle_or_hook`, `body_text`, `rendered_html`, `thread_items`, `show_notes`, `tags`, and sanitized `assets`, and may return JSON `{"success": true, "status": "published_draft", "url": "https://..."}`.
  - `get_metrics` (optional) receives `{"platform": "<id>"}` and returns JSON matching `AccountMetrics`.

---

## `.env` & Zero-Leak Security Design

Content Space enforces defense-in-depth credential isolation across every layer:

1. **No Hardcoded or Committed Keys**: `.gitignore` blocks `.env`, `.env.*` (except `.env.example`), `*.key`, `*.pem`, `*credentials*.json`, `*secret*.json`, `*token*.json`, and `.plugin_data/`.
2. **Opaque Runtime Resolution (`RuntimeSettings`)**: Secrets are resolved on demand via an unpickleable `_SecretResolver` closure from `os.environ` -> workspace `.env` -> runtime fallback `~/.gemini/antigravity/scratch/.env` (for `GEMINI_API_KEY` only). `repr(settings)`, `vars(settings)`, and `settings.to_public_dict()` expose boolean provider availability flags only—never secret strings.
3. **Automatic Log & Error Redaction (`redact_secrets`)**: Outbound exceptions, HTTP query strings, bearer headers, `AIza...` keys, and `sk-...` tokens are automatically scrubbed before reaching logs, SQLite, or MCP responses.
4. **Database Secret Guard**: `ContentSpaceStore.set_setting()` actively rejects secret-shaped keys (`api_key`, `token`, `secret`, `password`) and raw credential literals before SQLite writes.

---

## Contributing & License

We welcome new platform connectors, external MCP bridge recipes, persona refinements, and cross-modal renderers! See [CONTRIBUTING.md](CONTRIBUTING.md) for our multi-branch Git workflow (`main` / `develop` / `feat/*`), step-by-step guides to adding a 9th platform or external MCP bridge, and our cross-platform PR checklist.

Released under the [MIT License](LICENSE).
