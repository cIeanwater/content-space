# Contributing to Content Space

Thank you for helping make **Content Space** a cleaner, safer, and truly cross-platform open-source hub for multi-modal creators! Every contribution—whether a 9th platform adapter, an external MCP bridge integration, a persona nuance upgrade, or a macOS/Windows portability fix—follows the workflow below.

---

## 1. Git Multi-Branch & Worktree Workflow

We maintain a clean, conflict-free three-tier Git branching model:

- **`main`**: Production-ready, release-tagged snapshots (`v0.1.0`, `v0.2.0`, ...). Always passes the full macOS + Windows + Ubuntu CI matrix. Direct pushes are prohibited.
- **`develop`**: Active integration spine where feature branches merge after automated testing and security review.
- **`feat/<scope>`, `fix/<scope>`, `docs/<scope>`, `refactor/<scope>`**: Short-lived, isolated feature branches branched from `develop` (parallel contributors and agent swarms are encouraged to use `git worktree add` per module to guarantee zero file-ownership collisions).

### Standard Contribution Flow

1. Fork or branch from `develop`:
   ```bash
   git checkout develop
   git pull origin develop
   git checkout -b feat/my-enhancement
   ```
2. Provision the cross-platform dev environment with `uv` (works identically on **macOS, Windows PowerShell, and Linux**):
   ```bash
   uv sync --extra dev
   uv run python scripts/bootstrap.py --check
   ```
3. Make focused, modular changes following `src/content_space/contracts.py` shared Pydantic v2 schemas.
4. Run the full test suite locally with UTF-8 mode enabled:
   ```bash
   PYTHONUTF8=1 uv run pytest -v
   ```
   *(On Windows PowerShell: `$env:PYTHONUTF8 = "1"; uv run pytest -v`)*
5. Commit using **Conventional Commits** (`feat(platforms): ...`, `fix(pipeline): ...`, `docs(plugin): ...`) and open a Pull Request targeting `develop` using `.github/PULL_REQUEST_TEMPLATE.md`.

---

## 2. How to Add a 9th First-Class Platform

Content Space's architecture decouples canonical content representation (`CanonicalContentIR`) from per-platform specifications, rewriters, personas, and connectors:

1. **Register the Enum (`src/content_space/contracts.py`)**:
   - Add the lowercase identifier to `PlatformId` (for example, `MEDIUM = "medium"` or `DOUYIN = "douyin"`).
2. **Declare Rules & Studio URL (`src/content_space/platforms/specs.py`)**:
   - Add the creator studio URL to `PLATFORM_STUDIO_URLS`.
   - Add a `PlatformSpec` entry to `PLATFORM_SPECS` specifying `primary_modality`, `supported_modalities`, `title_max_length`, `body_max_length`, `max_tags`, `cover_aspect_ratio`, `allows_external_links`, `supports_markdown`, `formatting_notes`, and `forbidden_patterns`.
3. **Implement Cross-Modal Adaptation (`src/content_space/pipeline/orchestrator.py` & `visual_renderer.py`)**:
   - Add a platform handler in `CrossModalOrchestrator.adapt_single_platform` (both LLM prompt instructions and a `$0.00` deterministic offline fallback) plus cover aspect-ratio support in `VisualCardRenderer`.
   - Register token/media cost estimation metadata in `src/content_space/core/cost_gate.py`.
4. **Define Audience Persona (`src/content_space/engagement/personas.py` & `reply_agent.py`)**:
   - Add a `PlatformPersona` in `DEFAULT_PERSONAS` (`audience_profile`, `tone_keywords`, `style_instructions`, `taboo_phrases`, `autonomy_level=AutonomyLevel.GRADED_APPROVAL`, `auto_reply_whitelist_patterns`, `escalation_keywords`) and deterministic A/B fallback templates in `PersonaReplyAgent`.
5. **Wire Connector & Validation (`src/content_space/platforms/connectors.py` & `registry.py`)**:
   - Implement or map a `PlatformConnectorProtocol` connector (`validate`, `publish_or_export`, `fetch_metrics`) and add demo seed metrics in `src/content_space/core/storage.py`.
6. **Add Adversarial Tests (`tests/`)**:
   - Verify character caps, forbidden-pattern sanitization, cover dimensions, offline determinism, and persona reply safety.

---

## 3. How to Connect or Author an External Community MCP Bridge

You do **not** need to fork core Python code just to integrate an external platform publishing tool! Any stdio MCP server can plug into Content Space dynamically via `ExternalMCPBridgeRegistry` (`cs_register_mcp_bridge`):

1. **Expose Standard MCP Tools on Your Server**:
   - **`publish_post`** *(required, or custom `publish_tool_name`)*: Accepts `artifact_id`, `platform`, `modality`, `title`, `subtitle_or_hook`, `body_text`, `rendered_html`, `thread_items`, `show_notes`, `tags`, and `assets`. Return a JSON text block:
     ```json
     {
       "success": true,
       "status": "published_draft",
       "url": "https://creator.example.com/drafts/12345"
     }
     ```
   - **`get_metrics`** *(optional, configured via `metrics_tool_name`)*: Accepts `{"platform": "<platform_id>"}` and returns JSON matching `AccountMetrics` (`account_name`, `followers`, `total_views_30d`, `total_likes_30d`, `total_comments_30d`, `pending_replies_count`, etc.).
2. **Pass Credential Names Only (`env_keys`)**:
   - Declare required environment variable **names** (e.g., `["PLATFORM_ACCESS_TOKEN"]`) in `env_keys`. Content Space resolves them at runtime from the user's local `.env` / environment and redacts them from all logs and error messages.
   - Never pass `API_KEY=...` in `args`, shell metacharacters (`|`, `&`, `;`, `$`, `` ` ``), or `..` traversal in `command`.

---

## 4. Mandatory Security & Cross-Platform Portability Checklist

Every Pull Request is gated by `tests/test_crossplatform_plugin.py` and GitHub Actions CI across **`ubuntu-latest`**, **`macos-latest`**, and **`windows-latest`**:

- **Zero Secrets**: Never commit `.env`, API keys (`AIza...`, `sk-...`), bearer tokens, cookies, or session dumps in code, tests, fixtures, or docs. Use dynamic dummy tokens or mocks in unit tests.
- **Zero Hardcoded Machine Paths**: Always use `pathlib.Path`, `Path.home()`, `${PLUGIN_ROOT}`, and `${PLUGIN_DATA}`. Never hardcode `C:\Users\...`, `/Users/...`, or `/home/...` paths.
- **UTF-8 Everywhere**: Always pass `encoding="utf-8"` on every `Path.read_text()`, `Path.write_text()`, `open()`, and `subprocess.run()` call so CJK typography and Emoji cards behave identically on Windows (`cp936`/`cp1252` locales), macOS, and Linux.
- **Clean SQLite Teardown on Windows**: Close SQLite connections/cursors deterministically (`contextlib.closing` / `store.close()`) so Windows temporary test directories clean up without file-lock errors.
- **Strict Antigravity Plugin Schema**: Keep `plugin.json` restricted to documented Antigravity top-level fields only, and keep `rules/AGENTS.md` plain Markdown without YAML frontmatter.
