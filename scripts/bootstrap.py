#!/usr/bin/env python3
"""Cross-platform setup and health-check helper for Content Space (macOS, Windows, Linux).

Pure Python 3.11+ standard-library utility (zero third-party imports required) that:
1. Verifies Python >= 3.11 runtime compatibility.
2. Checks `uv` availability on PATH and prints OS-specific install commands if missing.
3. Validates the Antigravity plugin bundle structure (`plugin.json`, `mcp_config.json`, etc.).
4. Optionally initializes `.env` from `.env.example` (`--init-env`) WITHOUT overwriting an
   existing `.env`, WITHOUT following symlinks, and WITHOUT reading or printing secret values.
5. Prints exact, idempotent Antigravity plugin symlink/junction commands for macOS, Windows, and Linux.
6. Runs `content-space doctor` automatically if a local `.venv` with the CLI is present.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any

MIN_PYTHON: tuple[int, int] = (3, 11)
PLUGIN_NAME = "content-space"

REQUIRED_BUNDLE_FILES: tuple[str, ...] = (
    "plugin.json",
    "mcp_config.json",
    "assets/logo.svg",
    "rules/AGENTS.md",
    "skills/content-adapt/SKILL.md",
    "skills/feedback-reply/SKILL.md",
    "agents/omni-chief-editor.md",
    ".env.example",
    "pyproject.toml",
)

_SENSITIVE_ENV_NAME_RE = re.compile(
    r"(?i)(?:API_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|COOKIE|PRIVATE_?KEY|AUTH)"
)

_RE_SECRET_SCRUB = re.compile(
    r"AIza[0-9A-Za-z\-_]{16,}"
    r"|(?<![A-Za-z0-9])sk-(?:proj-|live-|test-)?[A-Za-z0-9\-_]{16,}"
    r"|ya29\.[0-9A-Za-z\-_]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|xox[baprs]-[A-Za-z0-9\-]{16,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|eyJ[A-Za-z0-9\-_]{10,}\.eyJ[A-Za-z0-9\-_]{10,}\.[A-Za-z0-9\-_]{10,}"
    r"|(?i:\b(?:Bearer|Basic)\s+[^\s\"',;]+)"
    r"|(https?://[^/\s:@]+:)([^@\s/]+)(@)"
)

_RE_KV_SECRET_SCRUB = re.compile(
    r"(?i)([?&](?:api_?key|key|access_token|token|client_secret|app_?secret|secret|password|sig|signature)=)([^&#\s\"']+)"
    r"|((?:[A-Z0-9_]*(?:API_?KEY|ACCESS_TOKEN|BEARER_TOKEN|APP_SECRET|CLIENT_SECRET|SECRET|TOKEN|PASSWORD|COOKIE))[\"'`]?\s*[:=]\s*[\"'`]?)([^\s\"',;&}]{6,})"
)


def _scrub_output(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Defensively redact token-shaped, URL-query, KV, and active environment secrets."""
    if not text:
        return text

    redacted = text
    candidates: set[str] = {s for s in extra_secrets if s and len(s) >= 8}
    for env_key, env_val in os.environ.items():
        if _SENSITIVE_ENV_NAME_RE.search(env_key) and len(env_val) >= 8:
            candidates.add(env_val)
    for secret_val in sorted(candidates, key=len, reverse=True):
        if secret_val in redacted:
            redacted = redacted.replace(secret_val, "[REDACTED]")

    def _repl_main(match: re.Match[str]) -> str:
        if match.group(1) and match.group(3):
            return f"{match.group(1)}[REDACTED]{match.group(3)}"
        return "[REDACTED]"

    redacted = _RE_SECRET_SCRUB.sub(_repl_main, redacted)

    def _repl_kv(match: re.Match[str]) -> str:
        prefix = match.group(1) or match.group(3)
        return f"{prefix}[REDACTED]"

    return _RE_KV_SECRET_SCRUB.sub(_repl_kv, redacted)


def _ps_single_quote(value: str) -> str:
    """Wrap a path in PowerShell literal single quotes (preventing `$` or backtick expansion)."""
    return "'" + value.replace("'", "''") + "'"


def normalize_platform(platform_name: str | None = None) -> str:
    """Normalize OS identifier to `'darwin'`, `'win32'`, or `'linux'`."""
    raw = (platform_name or sys.platform).strip().lower()
    if raw in ("darwin", "macos", "mac", "osx"):
        return "darwin"
    if raw.startswith("win") or raw in ("windows", "nt"):
        return "win32"
    return "linux"


def check_python_version(
    version_info: tuple[int, int, int] | Any | None = None,
) -> tuple[bool, str]:
    """Verify Python runtime meets the `>= 3.11` requirement."""
    info = version_info if version_info is not None else sys.version_info
    major = int(info[0])
    minor = int(info[1])
    patch = int(info[2]) if len(info) > 2 else 0
    ok = (major, minor) >= MIN_PYTHON
    ver_str = f"{major}.{minor}.{patch}"
    if ok:
        return True, f"Python {ver_str} (>= {MIN_PYTHON[0]}.{MIN_PYTHON[1]} OK)"
    return (
        False,
        f"Python {ver_str} detected; Content Space requires Python >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}",
    )


def get_uv_install_hint(platform_name: str | None = None) -> str:
    """Return OS-appropriate one-liner to install Astral `uv`."""
    plat = normalize_platform(platform_name)
    if plat == "win32":
        return (
            'winget install --id=Astral-sh.uv -e  '
            '# or: powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
        )
    if plat == "darwin":
        return "brew install uv  # or: curl -LsSf https://astral.sh/uv/install.sh | sh"
    return "curl -LsSf https://astral.sh/uv/install.sh | sh"


_MACOS_GUI_DEFAULT_DIRS: frozenset[str] = frozenset({"/usr/bin", "/bin", "/usr/local/bin"})


def _get_uv_fallback_candidates(platform_name: str | None = None) -> list[Path]:
    """Return common per-OS user/package-manager `uv` binary paths outside minimal GUI PATH."""
    plat = normalize_platform(platform_name)
    home = Path.home()
    if plat == "win32":
        user_profile = Path(os.environ["USERPROFILE"]) if os.environ.get("USERPROFILE") else home
        local_app_data = (
            Path(os.environ["LOCALAPPDATA"])
            if os.environ.get("LOCALAPPDATA")
            else (user_profile / "AppData" / "Local")
        )
        return [
            user_profile / ".local" / "bin" / "uv.exe",
            local_app_data / "Microsoft" / "WinGet" / "Links" / "uv.exe",
            user_profile / ".cargo" / "bin" / "uv.exe",
        ]
    return [
        home / ".local" / "bin" / "uv",
        Path("/opt/homebrew/bin/uv"),
        Path("/usr/local/bin/uv"),
        home / ".cargo" / "bin" / "uv",
    ]


def check_uv_installed(
    platform_name: str | None = None,
    which_fn: Any = None,
    *,
    search_fallback_paths: bool | None = None,
) -> dict[str, Any]:
    """Check whether `uv` is available on PATH (or common install paths) without mutating state."""
    plat = normalize_platform(platform_name)
    resolved_which = shutil.which if which_fn is None else which_fn
    use_fallbacks = (which_fn is None) if search_fallback_paths is None else bool(search_fallback_paths)

    uv_path = resolved_which("uv")
    found_via_fallback = False
    if not uv_path and use_fallbacks:
        for candidate in _get_uv_fallback_candidates(plat):
            try:
                if candidate.is_file():
                    uv_path = str(candidate)
                    found_via_fallback = True
                    break
            except OSError:
                continue

    hint = get_uv_install_hint(plat)
    if not uv_path:
        return {
            "available": False,
            "path": None,
            "version": None,
            "install_hint": hint,
            "gui_path_tip": None,
            "detail": f"uv not found on PATH. Install with: {hint}",
        }

    version_text: str | None = None
    try:
        completed = subprocess.run(
            [uv_path, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            check=False,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            version_text = _scrub_output(completed.stdout.strip())
    except (OSError, subprocess.TimeoutExpired, ValueError):
        version_text = None

    gui_path_tip: str | None = None
    if plat == "darwin":
        uv_dir = Path(uv_path).parent.as_posix().rstrip("/") or "/"
        if uv_dir not in _MACOS_GUI_DEFAULT_DIRS:
            gui_path_tip = (
                "macOS GUI PATH tip: uv is outside /usr/bin:/bin:/usr/local/bin; run "
                '`sudo mkdir -p /usr/local/bin && sudo ln -sf "$(command -v uv)" /usr/local/bin/uv` '
                "so Finder/Dock-launched Antigravity locates uv."
            )

    location_note = f"at {uv_path} (fallback path)" if found_via_fallback else "on PATH"
    base_detail = f"{version_text or 'uv'} available {location_note}"
    detail = f"{base_detail} — {gui_path_tip}" if gui_path_tip else base_detail

    return {
        "available": True,
        "path": str(uv_path),
        "version": version_text or "uv (detected)",
        "install_hint": hint,
        "gui_path_tip": gui_path_tip,
        "detail": detail,
    }


def get_antigravity_plugin_instructions(
    repo_root: Path,
    platform_name: str | None = None,
) -> dict[str, Any]:
    """Generate OS-specific, idempotent Antigravity plugin target path and link commands."""
    plat = normalize_platform(platform_name)
    resolved_root = Path(repo_root).resolve()

    if plat == "win32":
        repo_win = str(resolved_root).replace("/", "\\")
        display_target = rf"%USERPROFILE%\.gemini\config\plugins\{PLUGIN_NAME}"
        ps_target = rf"$env:USERPROFILE\.gemini\config\plugins\{PLUGIN_NAME}"
        commands = [
            r'New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.gemini\config\plugins" | Out-Null',
            (
                f'if (Test-Path -LiteralPath "{ps_target}") {{ '
                f'$it = Get-Item -LiteralPath "{ps_target}" -Force; '
                'if ($it.Attributes -band [IO.FileAttributes]::ReparsePoint) { $it.Delete() } '
                f'else {{ throw "Refusing to overwrite non-junction directory: {ps_target}" }} }}'
            ),
            f'New-Item -ItemType Junction -Path "{ps_target}" -Target {_ps_single_quote(repo_win)} | Out-Null',
        ]
        return {
            "platform": "win32",
            "os_label": "Windows (PowerShell)",
            "display_target": display_target,
            "powershell_target": ps_target,
            "commands": commands,
            "customization_uri": f"customization://{PLUGIN_NAME}",
        }

    repo_posix = resolved_root.as_posix()
    os_label = "macOS (zsh / bash)" if plat == "darwin" else "Linux (bash / zsh)"
    display_target = f"~/.gemini/config/plugins/{PLUGIN_NAME}"
    commands = [
        "mkdir -p ~/.gemini/config/plugins",
        f"ln -sfn {shlex.quote(repo_posix)} {display_target}",
    ]
    return {
        "platform": plat,
        "os_label": os_label,
        "display_target": display_target,
        "commands": commands,
        "customization_uri": f"customization://{PLUGIN_NAME}",
    }


def check_plugin_bundle(repo_root: Path) -> dict[str, Any]:
    """Verify all required Antigravity plugin bundle files exist inside `repo_root`."""
    resolved_root = repo_root.resolve()
    missing: list[str] = []
    for rel_path in REQUIRED_BUNDLE_FILES:
        candidate = repo_root / rel_path
        if not candidate.is_file():
            missing.append(rel_path)
            continue
        try:
            if not candidate.resolve().is_relative_to(resolved_root):
                missing.append(f"{rel_path} (escapes repo_root)")
        except OSError:
            missing.append(rel_path)
    return {
        "ok": len(missing) == 0,
        "checked_count": len(REQUIRED_BUNDLE_FILES),
        "missing": missing,
    }


def ensure_env_file(
    repo_root: Path,
    *,
    create_if_missing: bool = False,
) -> dict[str, Any]:
    """Check `.env` status and optionally create `.env` from `.env.example` safely.

    SECURITY INVARIANT: Never reads, parses, echoes, follows symlinks for, or overwrites `.env`!
    """
    env_path = repo_root / ".env"
    example_path = repo_root / ".env.example"

    # 1. Check symlink FIRST so both live and dangling symlinks are refused without traversal
    if env_path.is_symlink():
        return {
            "ok": False,
            "env_present": False,
            "created": False,
            "overwritten": False,
            "refused": True,
            "reason": "env_is_symlink",
            "detail": "Refused: .env is a symlink (use a regular local file; never symlink .env).",
        }

    # 2. Check existing non-symlink paths (regular file vs directory / special node)
    if env_path.exists():
        if env_path.is_file():
            return {
                "ok": True,
                "env_present": True,
                "created": False,
                "overwritten": False,
                "refused": False,
                "detail": ".env already exists (preserved untouched; contents never read or echoed).",
            }
        return {
            "ok": False,
            "env_present": False,
            "created": False,
            "overwritten": False,
            "refused": True,
            "reason": "env_not_regular_file",
            "detail": "Refused: .env exists but is not a regular file (e.g., directory or special file).",
        }

    if not create_if_missing:
        return {
            "ok": True,
            "env_present": False,
            "created": False,
            "overwritten": False,
            "refused": False,
            "detail": (
                ".env not present yet (optional; pass `--init-env` to initialize from .env.example, "
                "or rely on runtime environment variables)."
            ),
        }

    if example_path.is_symlink():
        return {
            "ok": False,
            "env_present": False,
            "created": False,
            "overwritten": False,
            "refused": True,
            "reason": "example_is_symlink",
            "detail": "Refused: .env.example is a symlink.",
        }

    if not example_path.is_file():
        return {
            "ok": True,
            "env_present": False,
            "created": False,
            "overwritten": False,
            "refused": False,
            "reason": "example_missing",
            "detail": ".env.example is missing; skipped .env creation.",
        }

    # 3. Atomic exclusive creation with 0o600 permissions & O_NOFOLLOW | O_BINARY from byte zero
    try:
        template_bytes = example_path.read_bytes()
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0)
        )
        fd = os.open(str(env_path), flags, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(template_bytes)
    except FileExistsError:
        if not env_path.is_symlink() and env_path.is_file():
            return {
                "ok": True,
                "env_present": True,
                "created": False,
                "overwritten": False,
                "refused": False,
                "detail": ".env already exists (preserved untouched; contents never read or echoed).",
            }
        race_reason = "env_is_symlink" if env_path.is_symlink() else "env_not_regular_file"
        race_detail = (
            "Refused: .env is a symlink (use a regular local file; never symlink .env)."
            if race_reason == "env_is_symlink"
            else "Refused: .env exists but is not a regular file (e.g., directory or special file)."
        )
        return {
            "ok": False,
            "env_present": False,
            "created": False,
            "overwritten": False,
            "refused": True,
            "reason": race_reason,
            "detail": race_detail,
        }
    except OSError as exc:
        return {
            "ok": False,
            "env_present": False,
            "created": False,
            "overwritten": False,
            "refused": True,
            "reason": "create_failed",
            "detail": _scrub_output(f"Failed to safely initialize .env: {exc}"),
        }

    return {
        "ok": True,
        "env_present": True,
        "created": True,
        "overwritten": False,
        "refused": False,
        "detail": "Initialized local .env from .env.example (atomic 0600 permissions where supported).",
    }


def run_doctor_if_venv_present(
    repo_root: Path,
    *,
    dry_run: bool = False,
    platform_name: str | None = None,
) -> dict[str, Any]:
    """Run `content-space doctor` when a local `.venv` with the CLI entry point is present."""
    plat = normalize_platform(platform_name)
    venv_dir = repo_root / ".venv"
    if not venv_dir.is_dir():
        return {
            "venv_present": False,
            "cli_present": False,
            "ran": False,
            "ok": True,
            "returncode": None,
            "detail": "Local .venv not created yet (run `uv sync --extra dev` to provision).",
        }

    if plat == "win32":
        cli_bin = venv_dir / "Scripts" / "content-space.exe"
        py_bin = venv_dir / "Scripts" / "python.exe"
    else:
        cli_bin = venv_dir / "bin" / "content-space"
        py_bin = venv_dir / "bin" / "python"

    cli_module_file = repo_root / "src" / "content_space" / "cli.py"
    has_cli_bin = cli_bin.is_file()
    has_cli_mod = py_bin.is_file() and cli_module_file.is_file()

    if not has_cli_bin and not has_cli_mod:
        return {
            "venv_present": True,
            "cli_present": False,
            "ran": False,
            "ok": True,
            "returncode": None,
            "detail": ".venv detected, awaiting `uv sync` to install `content-space` entry point.",
        }

    if dry_run:
        return {
            "venv_present": True,
            "cli_present": True,
            "ran": False,
            "ok": True,
            "returncode": None,
            "detail": ".venv and `content-space` CLI entry point detected (dry-run `--check` skipped execution).",
        }

    cmd = [str(cli_bin), "doctor"] if has_cli_bin else [str(py_bin), "-m", "content_space.cli", "doctor"]
    child_env = dict(os.environ)
    child_env["PYTHONUTF8"] = "1"
    child_env["PYTHONIOENCODING"] = "utf-8"

    if not has_cli_bin and (repo_root / "src").is_dir():
        src_dir = str((repo_root / "src").resolve())
        existing_pp = child_env.get("PYTHONPATH", "")
        child_env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=child_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=25,
            check=False,
        )
        safe_out = _scrub_output((proc.stdout or "").strip())
        safe_err = _scrub_output((proc.stderr or "").strip())
        ok = proc.returncode == 0
        if ok:
            detail = safe_out or safe_err or "content-space doctor succeeded"
        else:
            combined = "\n".join(part for part in (safe_out, safe_err) if part)
            detail = combined or f"content-space doctor exited with {proc.returncode}"
        return {
            "venv_present": True,
            "cli_present": True,
            "ran": True,
            "ok": ok,
            "returncode": proc.returncode,
            "detail": detail,
        }
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        return {
            "venv_present": True,
            "cli_present": True,
            "ran": True,
            "ok": False,
            "returncode": -1,
            "detail": _scrub_output(f"Failed to execute content-space doctor: {exc}"),
        }


def build_bootstrap_report(
    repo_root: Path,
    *,
    check_only: bool = False,
    init_env: bool = False,
    skip_doctor: bool = False,
    platform_name: str | None = None,
    which_fn: Any = None,
) -> dict[str, Any]:
    """Assemble full cross-platform health report (zero secrets, JSON-serializable)."""
    host_plat = normalize_platform(None)
    target_plat = normalize_platform(platform_name)
    py_ok, py_detail = check_python_version()
    uv_status = check_uv_installed(target_plat, which_fn=which_fn)
    bundle_status = check_plugin_bundle(repo_root)
    should_create_env = bool(init_env and not check_only)
    env_status = ensure_env_file(repo_root, create_if_missing=should_create_env)

    if skip_doctor:
        doctor_status: dict[str, Any] = {
            "venv_present": (repo_root / ".venv").is_dir(),
            "cli_present": False,
            "ran": False,
            "ok": True,
            "returncode": None,
            "detail": "Skipped `content-space doctor` (--skip-doctor).",
        }
    else:
        # Always inspect/execute `.venv` using the actual host OS binary layout
        doctor_status = run_doctor_if_venv_present(
            repo_root,
            dry_run=check_only,
            platform_name=host_plat,
        )

    active_install = get_antigravity_plugin_instructions(repo_root, target_plat)
    macos_install = get_antigravity_plugin_instructions(repo_root, "darwin")
    windows_install = get_antigravity_plugin_instructions(repo_root, "win32")
    linux_install = get_antigravity_plugin_instructions(repo_root, "linux")

    overall_ok = bool(
        py_ok
        and bundle_status["ok"]
        and doctor_status["ok"]
        and env_status.get("ok", True)
    )
    return {
        "ok": overall_ok,
        "mode": "check" if check_only else "bootstrap",
        "platform": target_plat,
        "host_platform": host_plat,
        "python": {"ok": py_ok, "detail": py_detail},
        "uv": uv_status,
        "bundle": bundle_status,
        "env_file": env_status,
        "doctor": doctor_status,
        "install": {
            "current": active_install,
            "macos": macos_install,
            "windows": windows_install,
            "linux": linux_install,
        },
    }


def _print_human_report(report: dict[str, Any]) -> None:
    print("=" * 72)
    print(f"Content Space Bootstrap & Health Check ({report['mode'].upper()})")
    print("=" * 72)
    py_tag = "[OK]" if report["python"]["ok"] else "[FAIL]"
    print(f"{py_tag} Runtime      : {report['python']['detail']}")

    uv_tag = "[OK]" if report["uv"]["available"] else "[WARN]"
    print(f"{uv_tag} Package Tool : {report['uv']['detail']}")

    bnd = report["bundle"]
    bnd_tag = "[OK]" if bnd["ok"] else "[FAIL]"
    if bnd["ok"]:
        print(f"{bnd_tag} Plugin Files : All {bnd['checked_count']} required plugin files verified.")
    else:
        print(f"{bnd_tag} Plugin Files : Missing {', '.join(bnd['missing'])}")

    env_tag = "[OK]" if report["env_file"].get("ok", True) else "[FAIL]"
    print(f"{env_tag} Secret .env  : {report['env_file']['detail']}")

    doc = report["doctor"]
    doc_tag = "[OK]" if doc["ok"] else "[FAIL]"
    print(f"{doc_tag} CLI Doctor   : {doc['detail']}")

    print("-" * 72)
    print("Antigravity Plugin Link Commands:")
    keys_to_show = ["macos", "windows"]
    if report["platform"] == "linux":
        keys_to_show.append("linux")
    for key in keys_to_show:
        inst = report["install"][key]
        print(f"\n  {inst['os_label']} -> {inst['display_target']}")
        for cmd in inst["commands"]:
            print(f"    {cmd}")

    print("\nManage inside Antigravity UI:")
    print(f"  [{PLUGIN_NAME}](customization://{PLUGIN_NAME})")
    print("=" * 72)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cross-platform setup and health-check helper for the Content Space Antigravity plugin.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Dry-run health check without creating .env or running mutating setup steps.",
    )
    parser.add_argument(
        "--init-env",
        action="store_true",
        help="Create local .env from .env.example if .env does not already exist (never overwrites).",
    )
    parser.add_argument(
        "--platform",
        choices=("auto", "darwin", "win32", "linux"),
        default="auto",
        help="Target OS for previewing Antigravity plugin install commands (default: auto).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Override repository root directory (defaults to parent directory of scripts/).",
    )
    parser.add_argument(
        "--skip-doctor",
        action="store_true",
        help="Skip invoking `content-space doctor` even when .venv is present.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report to stdout (zero secrets).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    repo_root = (
        args.repo_root.resolve()
        if args.repo_root is not None
        else Path(__file__).resolve().parent.parent
    )
    plat_override = None if args.platform == "auto" else args.platform
    init_env = bool(args.init_env and not args.check)

    report = build_bootstrap_report(
        repo_root,
        check_only=bool(args.check),
        init_env=init_env,
        skip_doctor=bool(args.skip_doctor),
        platform_name=plat_override,
    )

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_human_report(report)

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
