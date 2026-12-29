"""Automated cross-platform Antigravity plugin, packaging, and secret-hygiene test suite."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
import xml.etree.ElementTree as ET

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_PLUGIN_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "description",
        "logo",
        "suggestedPrompts",
        "displayName",
        "version",
        "author",
        "homepage",
        "repository",
        "disabled",
    }
)

ALLOWED_LOGO_EXTENSIONS: frozenset[str] = frozenset({".svg", ".png", ".jpg", ".jpeg", ".webp"})

_KEBAB_CASE_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$")

# Hygiene regexes: match real leaked credentials or hardcoded user home paths
_LEAKED_API_KEY_RE = re.compile(
    r"AIza[0-9A-Za-z\-_]{16,}"
    r"|(?<![A-Za-z0-9])sk-(?:proj-|live-|test-)?[A-Za-z0-9\-_]{16,}\b"
    r"|\bya29\.[0-9A-Za-z\-_]{16,}\b"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}\b"
    r"|\bgithub_pat_[A-Za-z0-9_]{20,}\b"
    r"|\bxox[baprs]-[A-Za-z0-9\-]{16,}\b"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
_HARDCODED_USER_PATH_RE = re.compile(
    r"(?i)(?:[A-Z]:\\\\Users\\\\(?!demo\b)[A-Za-z0-9_.-]+|[A-Z]:/Users/(?!demo\b)[A-Za-z0-9_.-]+)"
    r"|(?<![A-Za-z0-9_])/Users/(?!demo\b)[A-Za-z0-9_.-]+/"
    r"|(?<![A-Za-z0-9_])/home/(?!demo\b)[A-Za-z0-9_.-]+/"
)

_SVG_PATH_TOKEN_RE = re.compile(r"[MLHVCSQTAZmlhvcsqtaz]|-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_SVG_EXTERNAL_REF_RE = re.compile(r"(?i)(?:https?://|data:|javascript:|vbscript:)")

_MERMAID_BLOCK_RE = re.compile(r"```mermaid\s*\n(.*?)```", re.DOTALL)
_MERMAID_HTML_TAG_RE = re.compile(r"(?i)</?(?:br|b|i|u|span|div|script|img|a)\b[^>]*>")
_DEAD_PLUGIN_URI_RE = re.compile(r"\bplugins?://", re.IGNORECASE)
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_HTML_IMG_SRC_RE = re.compile(r'<img\b[^>]*\bsrc="([^"]+)"', re.IGNORECASE)


def _load_bootstrap_module() -> Any:
    script_path = REPO_ROOT / "scripts" / "bootstrap.py"
    spec = importlib.util.spec_from_file_location("content_space_bootstrap", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parse_simple_frontmatter(markdown_text: str) -> tuple[dict[str, str], str]:
    """Parse simple YAML frontmatter (`name`, `description`, including `>-` folded blocks) using stdlib."""
    normalized = markdown_text.replace("\r\n", "\n")
    assert normalized.startswith("---\n"), "Expected YAML frontmatter starting with '---\\n'"
    end_idx = normalized.find("\n---\n", 4)
    assert end_idx != -1, "Missing closing '---' YAML frontmatter delimiter"

    raw_yaml = normalized[4:end_idx]
    body = normalized[end_idx + 5 :]

    fields: dict[str, str] = {}
    current_key: str | None = None
    multiline_parts: list[str] = []

    for line in raw_yaml.split("\n"):
        if current_key is not None and (line.startswith("  ") or not line.strip()):
            if line.strip():
                multiline_parts.append(line.strip())
            continue

        if current_key is not None:
            fields[current_key] = " ".join(multiline_parts).strip()
            current_key = None
            multiline_parts = []

        if not line.strip() or line.lstrip().startswith("#"):
            continue

        assert ":" in line, f"Invalid YAML frontmatter line: {line!r}"
        key, raw_val = line.split(":", 1)
        clean_key = key.strip()
        val = raw_val.strip()

        if val in (">-", ">", "|-", "|"):
            current_key = clean_key
            multiline_parts = []
        else:
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            fields[clean_key] = val

    if current_key is not None:
        fields[current_key] = " ".join(multiline_parts).strip()

    return fields, body


def _extract_svg_path_points(d_attr: str) -> list[tuple[float, float]]:
    """Extract `(x, y)` coordinates from absolute/relative M, L, H, V, C, S, Q, T, Z SVG path commands."""
    tokens = _SVG_PATH_TOKEN_RE.findall(d_attr)
    points: list[tuple[float, float]] = []
    idx = 0
    cmd = ""
    cx, cy = 0.0, 0.0
    start_x, start_y = 0.0, 0.0

    def _next_float() -> float:
        nonlocal idx
        val = float(tokens[idx])
        idx += 1
        return val

    while idx < len(tokens):
        if tokens[idx].isalpha():
            cmd = tokens[idx]
            idx += 1
        if cmd in ("M", "m"):
            x, y = _next_float(), _next_float()
            cx, cy = (x, y) if cmd == "M" else (cx + x, cy + y)
            start_x, start_y = cx, cy
            points.append((cx, cy))
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l", "T", "t"):
            x, y = _next_float(), _next_float()
            cx, cy = (x, y) if cmd.isupper() else (cx + x, cy + y)
            points.append((cx, cy))
        elif cmd in ("H", "h"):
            x = _next_float()
            cx = x if cmd == "H" else cx + x
            points.append((cx, cy))
        elif cmd in ("V", "v"):
            y = _next_float()
            cy = y if cmd == "V" else cy + y
            points.append((cx, cy))
        elif cmd in ("C", "c"):
            vals = [_next_float() for _ in range(6)]
            for ox, oy in ((vals[0], vals[1]), (vals[2], vals[3]), (vals[4], vals[5])):
                points.append((ox, oy) if cmd == "C" else (cx + ox, cy + oy))
            cx, cy = (vals[4], vals[5]) if cmd == "C" else (cx + vals[4], cy + vals[5])
        elif cmd in ("S", "s", "Q", "q"):
            vals = [_next_float() for _ in range(4)]
            for ox, oy in ((vals[0], vals[1]), (vals[2], vals[3])):
                points.append((ox, oy) if cmd.isupper() else (cx + ox, cy + oy))
            cx, cy = (vals[2], vals[3]) if cmd.isupper() else (cx + vals[2], cy + vals[3])
        elif cmd in ("Z", "z"):
            cx, cy = start_x, start_y
        else:
            raise AssertionError(f"Unsupported SVG path command {cmd!r} in {d_attr!r}")
    return points


# =====================================================================
# 1. Antigravity `plugin.json` Strict Schema Compliance
# =====================================================================


def test_plugin_json_strict_antigravity_schema() -> None:
    manifest_path = REPO_ROOT / "plugin.json"
    assert manifest_path.is_file(), "plugin.json must exist at repository root"

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)

    unknown_keys = set(data.keys()) - ALLOWED_PLUGIN_TOP_LEVEL_KEYS
    assert not unknown_keys, (
        f"plugin.json contains disallowed top-level keys {sorted(unknown_keys)}; "
        f"Antigravity loader only honors {sorted(ALLOWED_PLUGIN_TOP_LEVEL_KEYS)}"
    )

    assert data.get("name") == "content-space"
    assert _KEBAB_CASE_RE.match(data["name"]), "plugin.json 'name' must be lowercase kebab-case"
    assert data.get("displayName") == "Content Space"
    assert data.get("version") == "0.1.0"
    assert _SEMVER_RE.match(data["version"]), "plugin.json 'version' must be valid semver"

    desc = data.get("description", "")
    assert isinstance(desc, str) and len(desc.strip()) >= 30

    # Relative logo path verification (Antigravity silently drops URLs & absolute paths)
    logo = data.get("logo")
    assert logo == "assets/logo.svg"
    assert not logo.startswith(("http://", "https://", "/", "\\"))
    assert ":" not in logo
    logo_path = REPO_ROOT / logo
    assert logo_path.suffix.lower() in ALLOWED_LOGO_EXTENSIONS
    assert logo_path.is_file(), f"plugin.json logo target {logo!r} does not exist"

    # Suggested starter prompts verification (up to 3 non-empty prompts; concise for narrow plugin cards)
    prompts = data.get("suggestedPrompts")
    assert isinstance(prompts, list) and len(prompts) == 3
    assert len(set(prompts)) == 3, "suggestedPrompts must contain 3 distinct prompts"
    for p in prompts:
        assert isinstance(p, str) and 12 <= len(p.strip()) <= 55

    joined_prompts = " ".join(prompts)
    assert "适配" in joined_prompts and "跨模态" in joined_prompts
    assert "同步" in joined_prompts and ("评论" in joined_prompts or "互动" in joined_prompts)
    assert "Content Space" in joined_prompts and "面板" in joined_prompts

    # Author, homepage & repository validation
    author = data.get("author")
    assert isinstance(author, (str, dict))
    if isinstance(author, dict):
        assert isinstance(author.get("name"), str) and author["name"].strip()
        if "url" in author:
            assert str(author["url"]).startswith("https://")

    homepage = data.get("homepage")
    assert isinstance(homepage, str) and homepage.startswith("https://")

    repo = data.get("repository")
    assert isinstance(repo, (str, dict))
    if isinstance(repo, str):
        assert repo.startswith("https://")
    else:
        assert repo.get("type") == "git"
        assert str(repo.get("url", "")).startswith("https://")

    # Plugin must be enabled by default (not shipping disabled)
    assert data.get("disabled") is not True


# =====================================================================
# 2. `mcp_config.json` Cross-Platform Portability (macOS / Windows / Linux)
# =====================================================================


def test_mcp_config_crossplatform_portability() -> None:
    mcp_path = REPO_ROOT / "mcp_config.json"
    assert mcp_path.is_file(), "mcp_config.json must exist at repository root"

    raw_text = mcp_path.read_text(encoding="utf-8")
    assert "\\" not in raw_text, "mcp_config.json must not contain Windows backslashes"
    assert not _HARDCODED_USER_PATH_RE.search(raw_text)
    assert "C:" not in raw_text and "/Users/" not in raw_text and "/home/" not in raw_text

    cfg = json.loads(raw_text)
    assert set(cfg.keys()) == {"mcpServers"}
    servers = cfg.get("mcpServers")
    assert isinstance(servers, dict) and len(servers) >= 1

    # Server key must be prefixed with plugin name `content-space` to avoid global collision
    assert "content-space" in servers
    for srv_name in servers:
        assert srv_name.startswith("content-space"), (
            f"MCP server {srv_name!r} must be prefixed with 'content-space'"
        )

    server = servers["content-space"]
    assert set(server.keys()) <= {"command", "args", "env"}
    assert server.get("command") == "uv"
    args = server.get("args")
    assert args == [
        "run",
        "--quiet",
        "--directory",
        "${PLUGIN_ROOT}",
        "content-space-mcp",
        "--data-dir",
        "${PLUGIN_DATA}",
    ]

    env = server.get("env")
    assert isinstance(env, dict)
    assert env.get("PYTHONUTF8") == "1"
    assert env.get("PYTHONIOENCODING") == "utf-8"
    assert env.get("UV_NO_PROGRESS") == "1"
    assert env.get("NO_COLOR") == "1"
    forbidden_env_markers = ("KEY", "SECRET", "TOKEN", "PASSWORD", "COOKIE", "AUTH")
    for env_key, env_val in env.items():
        assert not _LEAKED_API_KEY_RE.search(str(env_val))
        upper_k = env_key.upper()
        assert not any(marker in upper_k for marker in forbidden_env_markers), (
            f"mcp_config.json env must not declare secret key {env_key!r}"
        )


# =====================================================================
# 3. `assets/logo.svg` Vector Validity, Transparency, Contrast & Margins
# =====================================================================


def test_logo_svg_xml_square_transparent_and_safe_margins() -> None:
    logo_path = REPO_ROOT / "assets" / "logo.svg"
    assert logo_path.is_file()

    raw_svg = logo_path.read_text(encoding="utf-8")
    lower_svg = raw_svg.lower()
    assert "<!doctype" not in lower_svg and "<!entity" not in lower_svg
    for forbidden_tag in ("<script", "<foreignobject", "<iframe", "<object", "<embed", "<image"):
        assert forbidden_tag not in lower_svg, f"SVG logo must not contain {forbidden_tag}"

    root = ET.fromstring(raw_svg)
    assert root.tag.endswith("svg"), f"Expected <svg> root element, got {root.tag!r}"
    assert root.attrib.get("width") == "256"
    assert root.attrib.get("height") == "256"
    assert root.attrib.get("viewBox") == "0 0 256 256"

    # Transparent root check: root fill is 'none' or unset, and no full-bleed background <rect>
    root_fill = (root.attrib.get("fill") or "none").strip().lower()
    assert root_fill in ("none", "transparent")
    assert "background" not in (root.attrib.get("style") or "").lower()

    parent_map = {child: parent for parent in root.iter() for child in parent}

    def _effective_attr(elem: ET.Element, name: str, default: str = "") -> str:
        cur: ET.Element | None = elem
        while cur is not None:
            if name in cur.attrib:
                return cur.attrib[name]
            cur = parent_map.get(cur)
        return default

    outer_node_centers: set[tuple[float, float]] = set()
    has_central_core = False
    path_count = 0
    high_contrast_prism_found = False

    for elem in root.iter():
        local_tag = elem.tag.split("}")[-1]
        for attr_name, attr_val in elem.attrib.items():
            attr_local = attr_name.split("}")[-1].lower()
            assert not attr_local.startswith("on"), f"SVG event handler forbidden: {attr_local}"
            if attr_local in ("href", "src", "style"):
                assert not _SVG_EXTERNAL_REF_RE.search(attr_val), (
                    f"SVG external/unsafe reference forbidden in {attr_name}={attr_val!r}"
                )

        if local_tag == "rect":
            raw_w = elem.attrib.get("width", "0").rstrip("px%")
            raw_h = elem.attrib.get("height", "0").rstrip("px%")
            w = float(raw_w or "0")
            h = float(raw_h or "0")
            fill_val = (elem.attrib.get("fill") or "").strip().lower()
            is_full_canvas = (w >= 240 and h >= 240) or (
                elem.attrib.get("width") == "100%" and elem.attrib.get("height") == "100%"
            )
            assert not (is_full_canvas and fill_val not in ("", "none", "transparent")), (
                "Logo SVG must have a transparent background without a full-canvas opaque <rect>"
            )

        if local_tag == "circle":
            cx = float(elem.attrib["cx"])
            cy = float(elem.attrib["cy"])
            r = float(elem.attrib["r"])
            sw = float(_effective_attr(elem, "stroke-width", "0"))
            stroke = _effective_attr(elem, "stroke", "none").strip().lower()
            assert stroke not in ("", "none", "transparent"), (
                f"Circle ({cx}, {cy}) must have contrasting stroke for dual-theme legibility"
            )
            min_x = cx - r - sw / 2.0
            max_x = cx + r + sw / 2.0
            min_y = cy - r - sw / 2.0
            max_y = cy + r + sw / 2.0
            assert 28.0 <= min_x and max_x <= 228.0, (
                f"Circle ({cx}, {cy}, r={r}, sw={sw}) exceeds 28..228 safe margin zone"
            )
            assert 28.0 <= min_y and max_y <= 228.0, (
                f"Circle ({cx}, {cy}, r={r}, sw={sw}) exceeds 28..228 safe margin zone"
            )
            if abs(cx - 128.0) < 1e-3 and abs(cy - 128.0) < 1e-3 and 20.0 <= r <= 36.0:
                has_central_core = True
            elif r <= 20.0:
                outer_node_centers.add((round(cx, 1), round(cy, 1)))

        if local_tag == "line":
            sw = float(_effective_attr(elem, "stroke-width", "0"))
            half = sw / 2.0
            for coord_attr in ("x1", "y1", "x2", "y2"):
                coord = float(elem.attrib[coord_attr])
                assert 28.0 <= coord - half and coord + half <= 228.0, (
                    f"Line coordinate {coord_attr}={coord} (sw={sw}) exceeds 28..228 safe margin zone"
                )

        if local_tag == "path":
            path_count += 1
            pts = _extract_svg_path_points(elem.attrib["d"])
            assert pts, "SVG <path> must contain valid numeric coordinates"
            has_stroke = _effective_attr(elem, "stroke", "none").strip().lower() not in ("", "none")
            sw = float(_effective_attr(elem, "stroke-width", "0")) if has_stroke else 0.0
            half = sw / 2.0
            for px, py in pts:
                assert 28.0 <= px - half and px + half <= 228.0, (
                    f"SVG <path> x={px} exceeds 28..228 safe margin zone"
                )
                assert 28.0 <= py - half and py + half <= 228.0, (
                    f"SVG <path> y={py} exceeds 28..228 safe margin zone"
                )
            if _effective_attr(elem, "fill").strip().upper() in ("#FFFFFF", "#FFF", "WHITE"):
                high_contrast_prism_found = True

    assert has_central_core, "Logo must depict 1 central luminous core hub at (128, 128)"
    assert len(outer_node_centers) == 8, (
        f"Logo must depict 8 radiating platform nodes, found {len(outer_node_centers)}"
    )
    assert path_count >= 1 and high_contrast_prism_found, (
        "Logo must contain a high-contrast #FFFFFF inner prism <path>"
    )


# =====================================================================
# 4. `rules/AGENTS.md`, `skills/*/SKILL.md` & `agents/omni-chief-editor.md`
# =====================================================================


def test_rules_agents_md_has_no_yaml_frontmatter() -> None:
    rules_path = REPO_ROOT / "rules" / "AGENTS.md"
    assert rules_path.is_file()

    content = rules_path.read_text(encoding="utf-8-sig")
    stripped = content.lstrip()
    assert stripped, "rules/AGENTS.md must not be empty"
    assert not stripped.startswith("---"), (
        "Antigravity plugin rules/AGENTS.md must be plain Markdown with NO YAML frontmatter"
    )

    # Verify required operational guardrails are covered
    assert ".env" in content and "GEMINI_API_KEY" in content
    assert "read_file" in content
    assert "gemini-4-hydrogen" in content and "gemini-3.5-flash-lite" in content
    assert "l2_generative_ai" in content
    assert "cs_publish_artifact" in content
    assert "graded_approval" in content


@pytest.mark.parametrize(
    ("rel_path", "expected_name", "required_tools"),
    [
        (
            "skills/content-adapt/SKILL.md",
            "content-adapt",
            [
                "open_content_space",
                "cs_estimate_cost",
                "cs_adapt_content",
                "cs_publish_artifact",
                "cs_register_mcp_bridge",
            ],
        ),
        (
            "skills/feedback-reply/SKILL.md",
            "feedback-reply",
            [
                "open_content_space",
                "cs_sync_live_updates",
                "cs_curate_valuable_feedback",
                "cs_send_direct_reply",
            ],
        ),
        (
            "agents/omni-chief-editor.md",
            "omni-chief-editor",
            [
                "open_content_space",
                "cs_estimate_cost",
                "cs_adapt_content",
                "cs_publish_artifact",
                "cs_sync_live_updates",
                "cs_curate_valuable_feedback",
                "cs_send_direct_reply",
                "cs_register_mcp_bridge",
            ],
        ),
    ],
)
def test_skills_and_agent_frontmatter_and_mcp_workflows(
    rel_path: str,
    expected_name: str,
    required_tools: list[str],
) -> None:
    file_path = REPO_ROOT / rel_path
    assert file_path.is_file(), f"Missing required customization file: {rel_path}"

    text = file_path.read_text(encoding="utf-8")
    frontmatter, body = _parse_simple_frontmatter(text)

    assert frontmatter.get("name") == expected_name
    assert _KEBAB_CASE_RE.match(frontmatter["name"])
    desc = frontmatter.get("description", "")
    assert len(desc) >= 40, f"{rel_path} description should clearly state what and when to use"
    assert len(body.strip()) >= 200
    assert "content-space_content-space" in body

    for tool_name in required_tools:
        assert tool_name in body, f"{rel_path} must document MCP tool {tool_name!r}"


# =====================================================================
# 5. `scripts/bootstrap.py` Stdlib, LF, Dry-Run & Adversarial Tests
# =====================================================================


def test_bootstrap_script_uses_pure_stdlib_and_lf_line_endings() -> None:
    script_path = REPO_ROOT / "scripts" / "bootstrap.py"
    assert script_path.is_file()

    raw_bytes = script_path.read_bytes()
    if sys.platform != "win32":
        assert b"\r\n" not in raw_bytes, "scripts/bootstrap.py must use LF line endings on POSIX for shebang safety"
    eol_proc = subprocess.run(
        ["git", "ls-files", "--eol", "scripts/bootstrap.py"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=10,
        check=False,
    )
    if eol_proc.returncode == 0 and eol_proc.stdout.strip():
        assert "i/lf" in eol_proc.stdout, f"Git index must store scripts/bootstrap.py as LF, got: {eol_proc.stdout!r}"

    source = raw_bytes.decode("utf-8")
    assert source.replace("\r\n", "\n").startswith("#!/usr/bin/env python3\n")
    tree = ast.parse(source, filename=str(script_path))
    stdlib_names = sys.stdlib_module_names

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_mod = alias.name.split(".")[0]
                assert top_mod in stdlib_names, (
                    f"scripts/bootstrap.py must use pure Python stdlib only, found {top_mod!r}"
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_mod = node.module.split(".")[0]
            assert top_mod in stdlib_names, (
                f"scripts/bootstrap.py must use pure Python stdlib only, found {top_mod!r}"
            )


def test_bootstrap_cli_dry_run_and_no_implicit_env_mutation() -> None:
    script_path = REPO_ROOT / "scripts" / "bootstrap.py"
    env_before = (REPO_ROOT / ".env").exists()

    # 1. `--check --json` dry-run
    proc = subprocess.run(
        [sys.executable, str(script_path), "--check", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"bootstrap.py --check failed: {proc.stderr or proc.stdout}"
    assert (REPO_ROOT / ".env").exists() == env_before

    report = json.loads(proc.stdout)
    assert report["ok"] is True
    assert report["mode"] == "check"
    assert report["python"]["ok"] is True
    assert report["bundle"]["ok"] is True
    assert report["install"]["macos"]["display_target"] == "~/.gemini/config/plugins/content-space"
    assert (
        report["install"]["windows"]["display_target"]
        == r"%USERPROFILE%\.gemini\config\plugins\content-space"
    )
    assert report["install"]["linux"]["display_target"] == "~/.gemini/config/plugins/content-space"

    # 2. Cross-OS `--platform darwin` preview without `--init-env` must also exit 0 without creating `.env`
    preview_proc = subprocess.run(
        [sys.executable, str(script_path), "--platform", "darwin", "--skip-doctor", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
        check=False,
    )
    assert preview_proc.returncode == 0
    assert (REPO_ROOT / ".env").exists() == env_before
    preview_report = json.loads(preview_proc.stdout)
    assert preview_report["platform"] == "darwin"
    assert preview_report["env_file"]["created"] is False


def test_bootstrap_simulated_darwin_win32_linux_paths_and_env_safety(tmp_path: Path) -> None:
    bootstrap = _load_bootstrap_module()

    # 1. Python version gate tests
    ok_310, msg_310 = bootstrap.check_python_version((3, 10, 14))
    assert ok_310 is False and "3.11" in msg_310
    ok_311, _ = bootstrap.check_python_version((3, 11, 0))
    assert ok_311 is True
    ok_313, _ = bootstrap.check_python_version((3, 13, 2))
    assert ok_313 is True

    # 2. Simulated macOS (`darwin`), Windows (`win32`), and Linux (`linux`) plugin install instructions
    mac_inst = bootstrap.get_antigravity_plugin_instructions(tmp_path, "darwin")
    assert mac_inst["platform"] == "darwin"
    assert mac_inst["display_target"] == "~/.gemini/config/plugins/content-space"
    assert any("ln -sfn" in cmd and "~/.gemini/config/plugins/content-space" in cmd for cmd in mac_inst["commands"])

    win_inst = bootstrap.get_antigravity_plugin_instructions(tmp_path, "win32")
    assert win_inst["platform"] == "win32"
    assert win_inst["display_target"] == r"%USERPROFILE%\.gemini\config\plugins\content-space"
    assert any("ReparsePoint" in cmd for cmd in win_inst["commands"]), (
        "Windows junction command must idempotently replace existing ReparsePoint junctions"
    )
    assert any(
        "New-Item -ItemType Junction" in cmd
        and r"$env:USERPROFILE\.gemini\config\plugins\content-space" in cmd
        for cmd in win_inst["commands"]
    )

    linux_inst = bootstrap.get_antigravity_plugin_instructions(tmp_path, "linux")
    assert linux_inst["platform"] == "linux"
    assert linux_inst["display_target"] == "~/.gemini/config/plugins/content-space"
    assert any("ln -sfn" in cmd for cmd in linux_inst["commands"])

    # 3. Safe `.env` initialization: copies `.env.example` when missing, NEVER overwrites existing `.env`,
    #    and NEVER echoes secret contents!
    (tmp_path / ".env.example").write_text("GEMINI_API_KEY=\nCONTENT_SPACE_WEB_PORT=8765\n", encoding="utf-8")

    dry_res = bootstrap.ensure_env_file(tmp_path, create_if_missing=False)
    assert dry_res["ok"] is True and dry_res["env_present"] is False and dry_res["created"] is False
    assert not (tmp_path / ".env").exists()

    init_res = bootstrap.ensure_env_file(tmp_path, create_if_missing=True)
    assert init_res["ok"] is True and init_res["env_present"] is True and init_res["created"] is True
    assert (tmp_path / ".env").is_file()

    # Write custom user content and confirm a second `--init-env` NEVER overwrites it or leaks it
    sentinel_line = "CUSTOM_LOCAL_SETTING=keep_me_intact\n"
    (tmp_path / ".env").write_text(sentinel_line, encoding="utf-8")
    second_res = bootstrap.ensure_env_file(tmp_path, create_if_missing=True)
    assert second_res["ok"] is True
    assert second_res["env_present"] is True
    assert second_res["created"] is False
    assert second_res["overwritten"] is False
    assert (tmp_path / ".env").read_text(encoding="utf-8") == sentinel_line
    assert "keep_me_intact" not in json.dumps(second_res)


def test_bootstrap_missing_uv_and_timeout_graceful(monkeypatch: pytest.MonkeyPatch) -> None:
    bootstrap = _load_bootstrap_module()

    for plat, expected_marker in (
        ("darwin", "brew install uv"),
        ("win32", "winget install"),
        ("linux", "astral.sh/uv/install.sh"),
    ):
        res = bootstrap.check_uv_installed(platform_name=plat, which_fn=lambda _: None)
        assert res["available"] is False
        assert res["version"] is None
        assert expected_marker in res["install_hint"]
        assert expected_marker in res["detail"]

    def _raise_timeout(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=8)

    monkeypatch.setattr(bootstrap.subprocess, "run", _raise_timeout)
    timed_out = bootstrap.check_uv_installed(platform_name="linux", which_fn=lambda _: "/usr/bin/uv")
    assert timed_out["available"] is True
    assert timed_out["version"] == "uv (detected)"


def test_bootstrap_doctor_invocation_scrubbing_and_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bootstrap = _load_bootstrap_module()

    bin_dir = tmp_path / ".venv" / "bin"
    bin_dir.mkdir(parents=True)
    cli_bin = bin_dir / "content-space"
    cli_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    # Dynamically constructed synthetic secrets (zero literal keys in source)
    syn_gem = "AI" + "za" + ("A" * 24)
    syn_sk = "s" + "k-" + ("B" * 24)
    syn_env_val = "ULTRA_SECRET_CUSTOM_" + "9876543210"
    monkeypatch.setenv("CUSTOM_TEST_API_TOKEN", syn_env_val)

    def _fake_ok(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        child_env = kwargs.get("env", {})
        assert child_env.get("PYTHONUTF8") == "1"
        assert child_env.get("PYTHONIOENCODING") == "utf-8"
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout=(
                f"ok gem={syn_gem} sk={syn_sk} "
                f"Authorization: Bearer tok_example_value_12345 "
                f"https://example.com/api?key=query_secret_999&access_token=abc_tok_888 "
                f"WECHAT_MP_APP_SECRET=wechat_raw_val_7777 raw={syn_env_val}"
            ),
            stderr="",
        )

    monkeypatch.setattr(bootstrap.subprocess, "run", _fake_ok)
    ok_res = bootstrap.run_doctor_if_venv_present(tmp_path, dry_run=False, platform_name="darwin")
    assert ok_res["ran"] is True and ok_res["ok"] is True and ok_res["returncode"] == 0
    for leaked in (
        syn_gem,
        syn_sk,
        "tok_example_value_12345",
        "query_secret_999",
        "abc_tok_888",
        "wechat_raw_val_7777",
        syn_env_val,
    ):
        assert leaked not in ok_res["detail"], f"Secret leaked in doctor output: {leaked}"
    assert "[REDACTED]" in ok_res["detail"]

    # Non-zero exit must mark ok=False AND preserve scrubbed stderr alongside stdout
    def _fake_fail(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=2,
            stdout="doctor partial status",
            stderr=f"fatal error token={syn_gem}",
        )

    monkeypatch.setattr(bootstrap.subprocess, "run", _fake_fail)
    fail_res = bootstrap.run_doctor_if_venv_present(tmp_path, dry_run=False, platform_name="darwin")
    assert fail_res["ran"] is True and fail_res["ok"] is False and fail_res["returncode"] == 2
    assert "doctor partial status" in fail_res["detail"]
    assert "fatal error" in fail_res["detail"]
    assert syn_gem not in fail_res["detail"]

    # Timeout handling must return ok=False and returncode=-1 cleanly
    def _fake_timeout(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=25)

    monkeypatch.setattr(bootstrap.subprocess, "run", _fake_timeout)
    to_res = bootstrap.run_doctor_if_venv_present(tmp_path, dry_run=False, platform_name="darwin")
    assert to_res["ran"] is True and to_res["ok"] is False and to_res["returncode"] == -1


@pytest.mark.parametrize("plat", ["darwin", "win32"])
def test_bootstrap_unicode_cjk_space_and_dollar_char_paths(
    tmp_path: Path, plat: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    bootstrap = _load_bootstrap_module()
    tricky_repo = tmp_path / "我的 内容空间" / "Content Space (插件 $1)"
    tricky_repo.mkdir(parents=True)

    inst = bootstrap.get_antigravity_plugin_instructions(tricky_repo, plat)
    joined = "\n".join(inst["commands"])
    assert "我的 内容空间" in joined and "Content Space (插件 $1)" in joined
    if plat == "darwin":
        assert "'" in joined  # shlex.quote protects $1 in POSIX shells
    else:
        assert "-Target '" in joined  # PowerShell single quotes protect $1 from variable interpolation

    cli_bin = (
        tricky_repo / ".venv" / "Scripts" / "content-space.exe"
        if plat == "win32"
        else tricky_repo / ".venv" / "bin" / "content-space"
    )
    cli_bin.parent.mkdir(parents=True)
    cli_bin.write_bytes(b"")

    captured: dict[str, Any] = {}

    def _capture_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["cwd"] = kwargs.get("cwd")
        captured["env"] = kwargs.get("env")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(bootstrap.subprocess, "run", _capture_run)
    res = bootstrap.run_doctor_if_venv_present(tricky_repo, dry_run=False, platform_name=plat)
    assert res["ok"] is True and res["ran"] is True
    assert captured["cwd"] == str(tricky_repo)
    assert captured["cmd"][0] == str(cli_bin)
    assert captured["env"]["PYTHONUTF8"] == "1"


def test_bootstrap_refuses_directory_and_symlink_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bootstrap = _load_bootstrap_module()
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".env.example").write_text("GEMINI_API_KEY=\n", encoding="utf-8")

    # 1. `.env` as a directory must be refused cleanly without IsADirectoryError
    (repo / ".env").mkdir()
    dir_res = bootstrap.ensure_env_file(repo, create_if_missing=True)
    assert dir_res["ok"] is False and dir_res["created"] is False and dir_res["refused"] is True
    assert dir_res["reason"] == "env_not_regular_file"
    (repo / ".env").rmdir()

    # 2. Live & dangling `.env` symlinks (use real OS symlink where permitted, else deterministic monkeypatch)
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("TOP_SECRET_VALUE=do_not_touch\n", encoding="utf-8")
    dangling_target = tmp_path / "must_not_be_created.txt"
    env_link = repo / ".env"

    real_symlinks_supported = True
    try:
        env_link.symlink_to(outside_secret)
    except (OSError, NotImplementedError):
        real_symlinks_supported = False

    if real_symlinks_supported:
        live_res = bootstrap.ensure_env_file(repo, create_if_missing=True)
        assert live_res["ok"] is False and live_res["created"] is False and live_res["refused"] is True
        assert live_res["reason"] == "env_is_symlink"
        assert "do_not_touch" not in json.dumps(live_res)
        assert outside_secret.read_text(encoding="utf-8") == "TOP_SECRET_VALUE=do_not_touch\n"

        env_link.unlink()
        env_link.symlink_to(dangling_target)
        dangling_res = bootstrap.ensure_env_file(repo, create_if_missing=True)
        assert dangling_res["ok"] is False and dangling_res["created"] is False and dangling_res["refused"] is True
        assert not dangling_target.exists(), "bootstrap.py MUST NEVER follow a dangling .env symlink"

        env_link.unlink()
        (repo / ".env.example").unlink()
        (repo / ".env.example").symlink_to(outside_secret)
        ex_res = bootstrap.ensure_env_file(repo, create_if_missing=True)
        assert ex_res["ok"] is False and ex_res["created"] is False and ex_res["refused"] is True
        assert ex_res["reason"] == "example_is_symlink"
        assert not (repo / ".env").exists()
    else:
        orig_is_symlink = Path.is_symlink

        # Simulate `.env` symlink on unprivileged Windows runner
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self == env_link else orig_is_symlink(self),
        )
        sim_env_res = bootstrap.ensure_env_file(repo, create_if_missing=True)
        assert sim_env_res["ok"] is False and sim_env_res["created"] is False and sim_env_res["refused"] is True
        assert sim_env_res["reason"] == "env_is_symlink"

        # Simulate `.env.example` symlink on unprivileged Windows runner
        example_path = repo / ".env.example"
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self == example_path else orig_is_symlink(self),
        )
        sim_ex_res = bootstrap.ensure_env_file(repo, create_if_missing=True)
        assert sim_ex_res["ok"] is False and sim_ex_res["created"] is False and sim_ex_res["refused"] is True
        assert sim_ex_res["reason"] == "example_is_symlink"
        assert not (repo / ".env").exists()


# =====================================================================
# 6. Open-Source Docs, Mermaid Syntax, Link Integrity & CI Matrix
# =====================================================================


def test_open_source_docs_mermaid_links_and_ci_yaml_structure() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "```mermaid" in readme
    for platform_slug in (
        "zhihu",
        "xiaohongshu",
        "bilibili",
        "x",
        "csdn",
        "wechat_mp",
        "xiaoyuzhou",
        "youtube",
    ):
        assert platform_slug in readme
    assert "l0_script_bundle" in readme and "l1_motion_slides" in readme and "l2_generative_ai" in readme
    assert "~/.gemini/config/plugins/content-space" in readme
    assert r"$env:USERPROFILE\.gemini\config\plugins\content-space" in readme
    assert "[content-space](customization://content-space)" in readme
    assert "content-space_content-space" in readme
    assert "cs_register_mcp_bridge" in readme
    assert ".env" in readme

    contributing = (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "main" in contributing and "develop" in contributing and "feat/" in contributing
    assert "PlatformId" in contributing and "ExternalMCPBridgeRegistry" in contributing

    pr_template = (REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md").read_text(encoding="utf-8")
    assert "Zero Secrets" in pr_template
    assert "macOS" in pr_template and "Windows" in pr_template
    assert "PYTHONUTF8" in pr_template

    # Validate Mermaid syntax, zero dead `plugin://` links, and valid local links across Markdown files
    md_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "CONTRIBUTING.md",
        REPO_ROOT / "rules" / "AGENTS.md",
        REPO_ROOT / "skills" / "content-adapt" / "SKILL.md",
        REPO_ROOT / "skills" / "feedback-reply" / "SKILL.md",
        REPO_ROOT / "agents" / "omni-chief-editor.md",
        REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md",
    ]
    for fpath in (*md_files, REPO_ROOT / "scripts" / "bootstrap.py"):
        assert not _DEAD_PLUGIN_URI_RE.search(fpath.read_text(encoding="utf-8")), (
            f"Dead plugin:// or plugins:// URI found in {fpath.relative_to(REPO_ROOT).as_posix()}"
        )

    for md_path in md_files:
        rel_md = md_path.relative_to(REPO_ROOT).as_posix()
        md_text = md_path.read_text(encoding="utf-8")

        for idx, block in enumerate(_MERMAID_BLOCK_RE.findall(md_text), start=1):
            lines = [ln.strip() for ln in block.splitlines() if ln.strip() and not ln.strip().startswith("%%")]
            assert lines, f"Empty Mermaid block #{idx} in {rel_md}"
            valid_headers = (
                "flowchart ",
                "graph ",
                "sequenceDiagram",
                "stateDiagram",
                "classDiagram",
                "erDiagram",
                "xychart-beta",
            )
            assert lines[0].startswith(valid_headers), f"Unsupported Mermaid header {lines[0]!r} in {rel_md}"
            subgraph_depth = 0
            for line_no, ln in enumerate(lines, start=1):
                assert not _MERMAID_HTML_TAG_RE.search(ln), (
                    f"HTML tag forbidden in Mermaid label at {rel_md} block #{idx}:{line_no}"
                )
                assert ln.count('"') % 2 == 0, f"Unbalanced quotes in Mermaid at {rel_md} block #{idx}:{line_no}"
                assert ln.count("[") == ln.count("]"), (
                    f"Unbalanced brackets in Mermaid at {rel_md} block #{idx}:{line_no}"
                )
                if ln.startswith("subgraph "):
                    subgraph_depth += 1
                elif ln == "end":
                    subgraph_depth -= 1
                    assert subgraph_depth >= 0
            assert subgraph_depth == 0, f"Unclosed subgraph in Mermaid block #{idx} of {rel_md}"

        for raw_target in (*_MD_LINK_RE.findall(md_text), *_HTML_IMG_SRC_RE.findall(md_text)):
            target = raw_target.strip().split("#", 1)[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "customization://")):
                continue
            resolved = (md_path.parent / target).resolve()
            assert resolved.exists(), f"Broken relative link {raw_target!r} in {rel_md}"

    # Structural YAML & matrix check on `.github/workflows/ci.yml`
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    ci_raw = ci_path.read_text(encoding="utf-8")
    assert "\t" not in ci_raw, "ci.yml must use spaces, never tabs"
    assert "fail-fast: false" in ci_raw, "CI matrix must set fail-fast: false"
    for runner_os in ("ubuntu-latest", "macos-latest", "windows-latest"):
        assert runner_os in ci_raw, f"CI matrix missing {runner_os}"
    for py_ver in ('"3.11"', '"3.12"', '"3.13"'):
        assert py_ver in ci_raw, f"CI matrix missing Python {py_ver}"
    assert "uv sync --extra dev" in ci_raw
    assert "pytest -v" in ci_raw

    top_keys: list[str] = []
    for line_no, line in enumerate(ci_raw.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        assert indent % 2 == 0, f"Odd YAML indentation at ci.yml:{line_no}"
        stripped = line.strip()
        assert stripped.count('"') % 2 == 0, f"Unbalanced double quotes at ci.yml:{line_no}"
        if stripped.startswith("- "):
            continue
        assert ":" in stripped, f"Invalid YAML mapping line at ci.yml:{line_no}"
        if indent == 0:
            key = stripped.split(":", 1)[0].strip()
            assert key not in top_keys, f"Duplicate top-level YAML key {key!r} at ci.yml:{line_no}"
            top_keys.append(key)

    for req_top in ("name", "on", "permissions", "concurrency", "jobs"):
        assert req_top in top_keys, f"ci.yml missing top-level key {req_top!r}"


# =====================================================================
# 7. Full Codebase Hygiene Scan (Zero Hardcoded Paths / `.env` / Keys)
# =====================================================================


def test_full_codebase_hygiene_zero_secrets_and_hardcoded_paths() -> None:
    # 1. Verify .gitignore strictly excludes .env & credential files via exact non-comment rule lines
    gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    gitignore_lines = {
        ln.strip()
        for ln in gitignore_text.splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    }
    for pattern in (
        ".env",
        ".env.*",
        "!.env.example",
        "*.key",
        "*.pem",
        "*credentials*.json",
        "*secret*.json",
        "*token*.json",
        ".plugin_data/",
    ):
        assert pattern in gitignore_lines, f".gitignore must contain exact rule {pattern!r}"

    # 2. Verify git tracks zero .env or secret files
    assert (REPO_ROOT / ".git").exists(), "Expected git worktree metadata (.git)"
    git_ls = subprocess.run(
        ["git", "ls-files"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=10,
        check=False,
    )
    assert git_ls.returncode == 0, f"git ls-files failed: {git_ls.stderr}"
    tracked = [ln.strip() for ln in git_ls.stdout.splitlines() if ln.strip()]
    forbidden_tracked = [
        f
        for f in tracked
        if (Path(f).name == ".env" or (Path(f).name.startswith(".env.") and Path(f).name != ".env.example"))
        or f.endswith((".key", ".pem", ".p12", ".pfx"))
    ]
    assert not forbidden_tracked, f"Sensitive files must never be tracked by git: {forbidden_tracked}"

    # 3. Scan all source, test, plugin, workflow, script, and root config files
    scan_roots = [
        REPO_ROOT / "src",
        REPO_ROOT / "tests",
        REPO_ROOT / "scripts",
        REPO_ROOT / "rules",
        REPO_ROOT / "skills",
        REPO_ROOT / "agents",
        REPO_ROOT / "assets",
        REPO_ROOT / ".github",
    ]
    root_files = [
        REPO_ROOT / "plugin.json",
        REPO_ROOT / "mcp_config.json",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / ".env.example",
        REPO_ROOT / "README.md",
        REPO_ROOT / "CONTRIBUTING.md",
    ]

    files_to_scan: list[Path] = [f for f in root_files if f.is_file()]
    for folder in scan_roots:
        if folder.is_dir():
            for path in folder.rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts:
                    files_to_scan.append(path)

    leaked_key_hits: list[str] = []
    hardcoded_path_hits: list[str] = []

    for file_path in files_to_scan:
        raw_bytes = file_path.read_bytes()
        if b"\x00" in raw_bytes[:4096]:
            continue  # Skip binary assets
        rel = file_path.relative_to(REPO_ROOT).as_posix()
        text = raw_bytes.decode("utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), start=1):
            if _LEAKED_API_KEY_RE.search(line):
                leaked_key_hits.append(f"{rel}:{line_no}")
            if _HARDCODED_USER_PATH_RE.search(line):
                hardcoded_path_hits.append(f"{rel}:{line_no}: {line.strip()[:120]}")

    assert not leaked_key_hits, f"Detected leaked API key pattern(s) at: {leaked_key_hits}"
    assert not hardcoded_path_hits, f"Detected hardcoded user home path(s) at: {hardcoded_path_hits}"


def test_gitattributes_uv_lock_and_pyproject_dependency_floors() -> None:
    gitattr_path = REPO_ROOT / ".gitattributes"
    assert gitattr_path.is_file(), ".gitattributes must exist at repository root"
    assert "* text=auto eol=lf" in gitattr_path.read_text(encoding="utf-8")

    uv_lock_path = REPO_ROOT / "uv.lock"
    assert uv_lock_path.is_file(), "uv.lock must be generated and committed"
    assert "content-space" in uv_lock_path.read_text(encoding="utf-8")

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"mcp>=2.0.0"' in pyproject_text
    assert '"google-genai>=2.0.0"' in pyproject_text


def test_bootstrap_uv_fallback_paths_macos_gui_tip_o_binary_and_race_recheck(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    bootstrap = _load_bootstrap_module()
    fake_home = tmp_path / "home"
    fake_local_app = tmp_path / "localappdata"
    mac_uv = fake_home / ".local" / "bin" / "uv"
    win_uv = fake_local_app / "Microsoft" / "WinGet" / "Links" / "uv.exe"
    mac_uv.parent.mkdir(parents=True)
    win_uv.parent.mkdir(parents=True)
    mac_uv.write_bytes(b"")
    win_uv.write_bytes(b"")

    monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("LOCALAPPDATA", str(fake_local_app))
    monkeypatch.setattr(
        bootstrap.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(args=a[0], returncode=0, stdout="uv 0.6.0\n", stderr=""),
    )

    orig_is_file = Path.is_file
    monkeypatch.setattr(
        Path,
        "is_file",
        lambda self: (self in (mac_uv, win_uv))
        if str(self) in ("/opt/homebrew/bin/uv", "/usr/local/bin/uv")
        else orig_is_file(self),
    )

    mac_res = bootstrap.check_uv_installed(
        platform_name="darwin",
        which_fn=lambda _: None,
        search_fallback_paths=True,
    )
    assert mac_res["available"] is True
    assert mac_res["path"] == str(mac_uv)
    assert mac_res["gui_path_tip"] and "/usr/local/bin" in mac_res["gui_path_tip"]
    assert "macOS GUI PATH tip" in mac_res["detail"]

    mac_std = bootstrap.check_uv_installed(
        platform_name="darwin",
        which_fn=lambda _: "/usr/local/bin/uv",
    )
    assert mac_std["available"] is True
    assert mac_std["gui_path_tip"] is None

    win_res = bootstrap.check_uv_installed(
        platform_name="win32",
        which_fn=lambda _: None,
        search_fallback_paths=True,
    )
    assert win_res["available"] is True
    assert win_res["path"] == str(win_uv)

    # Verify O_BINARY flag inclusion and FileExistsError race re-verification
    repo = tmp_path / "env_race_repo"
    repo.mkdir()
    (repo / ".env.example").write_text("CONTENT_SPACE_WEB_PORT=8765\n", encoding="utf-8")

    monkeypatch.setattr(os, "O_BINARY", 0x8000, raising=False)
    captured_flags: list[int] = []
    real_os_open = os.open

    def _spy_open(path_str: str, flags: int, mode: int = 0o777) -> int:
        captured_flags.append(flags)
        return real_os_open(path_str, flags, mode)

    monkeypatch.setattr(bootstrap.os, "open", _spy_open)
    ok_init = bootstrap.ensure_env_file(repo, create_if_missing=True)
    assert ok_init["ok"] is True and ok_init["created"] is True
    assert captured_flags and (captured_flags[0] & 0x8000) == 0x8000
    (repo / ".env").unlink()

    # Simulate concurrent directory creation race raising FileExistsError
    def _race_dir_open(path_str: str, flags: int, mode: int = 0o777) -> int:
        Path(path_str).mkdir(exist_ok=True)
        raise FileExistsError("simulated race")

    monkeypatch.setattr(bootstrap.os, "open", _race_dir_open)
    race_res = bootstrap.ensure_env_file(repo, create_if_missing=True)
    assert race_res["ok"] is False
    assert race_res["refused"] is True
    assert race_res["reason"] == "env_not_regular_file"
