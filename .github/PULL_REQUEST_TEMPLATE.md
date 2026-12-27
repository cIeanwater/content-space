## Summary

<!-- Briefly describe what this PR adds, fixes, or refactors and why. -->

## Affected Modules

- [ ] Core (`config`, `router`, `cost_gate`, `storage`, `contracts`)
- [ ] Cross-Modal Pipeline (`ir_parser`, `orchestrator`, `visual_renderer`, `audio_pipeline`, `video_pipeline`)
- [ ] Platform Adapters & External MCP Bridge (`specs`, `connectors`, `mcp_bridge`, `registry`)
- [ ] Engagement & Persona Reply Agent (`personas`, `triage`, `reply_agent`)
- [ ] Dual-Mode UI / MCP Server / CLI (`ui/app.html`, `mcp_server`, `cli`)
- [ ] Antigravity Plugin Bundle, Docs & CI (`plugin.json`, `mcp_config.json`, `rules/`, `skills/`, `agents/`, `scripts/`)

## Cross-Platform & Plugin Compatibility

- [ ] File I/O and subprocess calls explicitly specify `encoding="utf-8"` (Windows CJK/Emoji safe).
- [ ] Uses `pathlib.Path`, `${PLUGIN_ROOT}`, and `${PLUGIN_DATA}` with **zero** hardcoded machine paths (`C:\Users\...`, `/Users/...`, `/home/...`).
- [ ] If touching `plugin.json` or `rules/AGENTS.md`, strictly preserves Antigravity manifest schema (no unknown top-level keys; no YAML frontmatter in `rules/AGENTS.md`).
- [ ] Verified on / compatible with **macOS**, **Windows (PowerShell)**, and **Linux**.

## Security & Cost-Gate Checklist

- [ ] **Zero Secrets**: Confirmed no `.env`, API keys (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `AIza...`, `sk-...`), bearer tokens, or cookies exist in code, tests, configs, or commit history.
- [ ] **Cost Control**: High-cost media tiers (`l2_generative_ai` / `gemini-omni-1.2-flash`) remain strictly gated behind `CostEstimatorGate` human approval, and `$0.00` offline fallbacks remain intact.
- [ ] **Platform & Reply Safety**: Target `PlatformSpec` compliance validations and `<untrusted_comment>` prompt-injection / anti-diversion sanitizers remain green.

## Verification & Test Output

```text
# Paste output of:
# uv run python scripts/bootstrap.py --check
# PYTHONUTF8=1 uv run pytest -v  (PowerShell: $env:PYTHONUTF8="1"; uv run pytest -v)
```
