"""Cross-platform CLI (`content-space`) for macOS, Windows, and Linux.

Subcommands:
- `mcp`    : Start the Antigravity MCP Server & SEP-1865 MCP App over stdio
- `serve`  : Start the standalone local FastAPI web workspace via uvicorn (alias: `web`)
- `adapt`  : Parse source text/file into Content IR and adapt across target platforms
- `sync`   : Run live platform engagement sync & fresh comment triage
- `curate` : Curate high-value reader feedback and filter out low-substance water/spam
- `doctor` : Run zero-secret cross-platform environment & health diagnostics
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import threading
import time
from typing import Any
import webbrowser

from content_space import __version__
from content_space.contracts import Modality, PlatformId, VideoTier
from content_space.core import ContentSpaceStore, RuntimeSettings, redact_secrets
from content_space.pipeline import resolve_cjk_font_path
from content_space.service import ContentSpaceService, redact_payload


def _configure_stream_utf8(*stream_names: str) -> None:
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for stream_name in stream_names:
        stream = getattr(sys, stream_name, None)
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _read_text_file_cross_platform(path: Path) -> str:
    """Read UTF-8, UTF-8-BOM, or Windows PowerShell UTF-16 source text cleanly."""
    for enc in ("utf-8-sig", "utf-16"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def _parse_platforms_arg(raw_values: Sequence[str] | None) -> list[str] | None:
    if not raw_values:
        return None
    collected: list[str] = []
    for chunk in raw_values:
        for item in str(chunk).split(","):
            tok = item.strip().lower()
            if tok and tok not in ("all", "*") and tok not in collected:
                collected.append(tok)
    return collected if collected else None


def run_doctor_diagnostics(data_dir: Path | str | None = None) -> dict[str, Any]:
    """Run cross-platform runtime health diagnostics without exposing any secret values."""
    settings = RuntimeSettings(data_dir=data_dir)

    # 1. Python & OS runtime
    python_info = {
        "healthy": sys.version_info >= (3, 11),
        "version": platform.python_version(),
        "platform": sys.platform,
        "system": platform.system(),
        "machine": platform.machine(),
        "executable": sys.executable,
    }

    # 2. uv package/tool runner detection
    uv_exe = shutil.which("uv")
    uv_info = {
        "available": uv_exe is not None,
        "path": uv_exe,
    }

    # 3. Cross-platform CJK font resolution (macOS PingFang/Hiragino, Windows YaHei/SimHei, Linux Noto CJK)
    regular_font = resolve_cjk_font_path(bold=False)
    bold_font = resolve_cjk_font_path(bold=True)
    font_info = {
        "available": regular_font is not None,
        "regular_path": regular_font,
        "bold_path": bold_font,
    }

    # 4. imageio-ffmpeg binary resolution
    ffmpeg_path: str | None = None
    ffmpeg_ok = False
    try:
        import imageio_ffmpeg

        candidate_ff = imageio_ffmpeg.get_ffmpeg_exe()
        if candidate_ff and Path(candidate_ff).is_file():
            ffmpeg_path = str(candidate_ff)
            ffmpeg_ok = True
    except Exception:
        fallback_ff = shutil.which("ffmpeg")
        if fallback_ff:
            ffmpeg_path = fallback_ff
            ffmpeg_ok = True

    ffmpeg_info = {
        "available": ffmpeg_ok,
        "path": ffmpeg_path,
    }

    # 5. SQLite WAL write/read/checkpoint probe
    sqlite_ok = False
    sqlite_err = ""
    store: ContentSpaceStore | None = None
    try:
        store = ContentSpaceStore(settings)
        probe_token = f"doctor_probe_{int(time.time() * 1000)}"
        store.set_setting("doctor_last_probe", probe_token)
        read_back = store.get_setting("doctor_last_probe")
        sqlite_ok = read_back == probe_token
    except Exception as exc:
        sqlite_err = settings.redact_text(str(exc))
    finally:
        if store is not None:
            store.close()

    sqlite_info: dict[str, Any] = {
        "healthy": sqlite_ok,
        "db_path": str(settings.db_path),
    }
    if sqlite_err:
        sqlite_info["error"] = sqlite_err

    # 6. Strict boolean-only provider credential availability (NEVER raw values)
    raw_providers = settings.provider_status()
    providers_bool: dict[str, bool] = {str(k): bool(v) for k, v in raw_providers.items()}
    providers_bool["openai_compat"] = bool(providers_bool.get("openai") or providers_bool.get("deepseek"))
    providers_bool["local_deterministic"] = True

    overall_healthy = bool(python_info["healthy"] and sqlite_info["healthy"])
    return {
        "status": "healthy" if overall_healthy else "degraded",
        "overall_healthy": overall_healthy,
        "version": __version__,
        "data_dir": str(settings.data_dir),
        "exports_dir": str(settings.exports_dir),
        "python": python_info,
        "uv": uv_info,
        "cjk_font": font_info,
        "ffmpeg": ffmpeg_info,
        "sqlite": sqlite_info,
        "providers": providers_bool,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the `content-space` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="content-space",
        description="Content Space: 8-Platform Cross-Modal Creator Hub & Antigravity MCP App CLI.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"content-space {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. mcp
    p_mcp = subparsers.add_parser(
        "mcp",
        help="Start the Antigravity MCP Server & SEP-1865 MCP App over stdio.",
    )
    p_mcp.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Local storage directory for SQLite WAL DB, media, and export bundles.",
    )

    # 2. serve (alias: web)
    p_serve = subparsers.add_parser(
        "serve",
        aliases=["web"],
        help="Start the standalone local FastAPI Web UI server (alias: web).",
    )
    p_serve.add_argument(
        "--host",
        type=str,
        default=None,
        help="Bind host (defaults to CONTENT_SPACE_WEB_HOST or 127.0.0.1).",
    )
    p_serve.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind port (defaults to CONTENT_SPACE_WEB_PORT or 8765).",
    )
    p_serve.add_argument("--data-dir", type=str, default=None, help="Local data directory.")
    p_serve.add_argument("--open", action="store_true", help="Open the local Web UI in the default browser.")

    # 3. adapt
    p_adapt = subparsers.add_parser(
        "adapt",
        help="Adapt source content into native packages across up to 8 target platforms.",
    )
    p_adapt.add_argument("--title", type=str, required=True, help="Title of the source content.")
    src_group = p_adapt.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--text", type=str, help="Inline source text / Markdown string.")
    src_group.add_argument("--file", type=str, help="Path to UTF-8/UTF-16 source Markdown/text/SRT/HTML file.")
    p_adapt.add_argument(
        "--platforms",
        nargs="*",
        default=None,
        help=f"Target platforms (comma- or space-separated from: {', '.join(p.value for p in PlatformId)}).",
    )
    p_adapt.add_argument(
        "--video-tier",
        type=str,
        default=VideoTier.L1_MOTION_SLIDES.value,
        choices=[t.value for t in VideoTier],
        help="Video synthesis tier (default: l1_motion_slides).",
    )
    p_adapt.add_argument(
        "--source-modality",
        type=str,
        default=Modality.ARTICLE_MARKDOWN.value,
        choices=[m.value for m in Modality],
        help="Source input modality (default: article_markdown).",
    )
    p_adapt.add_argument("--approve-high-cost", action="store_true", help="Approve high-cost L2 or over-budget plans.")
    p_adapt.add_argument("--data-dir", type=str, default=None, help="Local data directory.")
    p_adapt.add_argument("--json", action="store_true", help="Emit structured JSON output.")

    # 4. sync
    p_sync = subparsers.add_parser(
        "sync",
        help="Refresh live platform metrics and simulate/triage incoming reader comments.",
    )
    sim_group = p_sync.add_mutually_exclusive_group()
    sim_group.add_argument(
        "--simulate",
        dest="simulate",
        action="store_true",
        default=True,
        help="Simulate realistic live engagement deltas and fresh reader comments (default).",
    )
    sim_group.add_argument(
        "--no-simulate",
        dest="simulate",
        action="store_false",
        help="Disable simulated events and query configured live connectors/MCP bridges only.",
    )
    p_sync.add_argument(
        "--platforms",
        nargs="*",
        default=None,
        help="Optional target platform subset.",
    )
    p_sync.add_argument("--data-dir", type=str, default=None, help="Local data directory.")
    p_sync.add_argument("--json", action="store_true", help="Emit structured JSON output.")

    # 5. curate
    p_curate = subparsers.add_parser(
        "curate",
        help="Curate high-value reader feedback (technical questions, suggestions, business leads, bug alerts).",
    )
    p_curate.add_argument("--platform", type=str, default=None, help="Filter by platform ID (e.g. zhihu, xiaohongshu).")
    p_curate.add_argument("--min-score", type=int, default=60, help="Minimum value score 0..100 (default: 60).")
    p_curate.add_argument("--limit", type=int, default=25, help="Maximum curated items to return (default: 25).")
    p_curate.add_argument("--data-dir", type=str, default=None, help="Local data directory.")
    p_curate.add_argument("--json", action="store_true", help="Emit structured JSON output.")

    # 6. doctor
    p_doctor = subparsers.add_parser(
        "doctor",
        help="Run cross-platform diagnostics (Python, uv, CJK fonts, FFmpeg, SQLite WAL, boolean provider status).",
    )
    p_doctor.add_argument("--data-dir", type=str, default=None, help="Local data directory.")
    p_doctor.add_argument("--json", action="store_true", help="Emit structured JSON report.")

    return parser


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from content_space.web_server import create_web_app

    if args.port is not None and not (1 <= int(args.port) <= 65535):
        raise ValueError("Port must be between 1 and 65535.")

    app = create_web_app(data_dir=args.data_dir)
    svc = getattr(app.state, "content_space_service", None)
    try:
        raw_host = (
            args.host
            if (args.host is not None and str(args.host).strip())
            else (svc.settings.web_host if svc is not None else "127.0.0.1")
        )
        host = str(raw_host).strip() or "127.0.0.1"
        raw_port = (
            args.port
            if args.port is not None
            else (svc.settings.web_port if svc is not None else 8765)
        )
        port = int(raw_port)
        if not (1 <= port <= 65535):
            raise ValueError("Port must be between 1 and 65535.")

        browse_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
        if ":" in browse_host and not browse_host.startswith("["):
            browse_host = f"[{browse_host}]"
        url = f"http://{browse_host}:{port}"
        print(f"Content Space Web UI listening on {url}")

        if args.open:
            def _delayed_open() -> None:
                time.sleep(0.8)
                try:
                    webbrowser.open(url)
                except Exception:
                    pass

            threading.Thread(target=_delayed_open, daemon=True).start()

        uvicorn.run(app, host=host, port=port, log_level="info")
        return 0
    finally:
        if svc is not None:
            svc.close()


def _cmd_adapt(args: argparse.Namespace) -> int:
    if args.file:
        src_path = Path(args.file).expanduser().resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"Source file not found: {src_path}")
        raw_text = _read_text_file_cross_platform(src_path)
    else:
        raw_text = str(args.text or "")

    target_platforms = _parse_platforms_arg(args.platforms)
    with ContentSpaceService(data_dir=args.data_dir) as service:
        result = asyncio.run(
            service.cs_adapt_content(
                title=args.title,
                raw_text=raw_text,
                source_modality=args.source_modality,
                target_platforms=target_platforms,
                video_tier=args.video_tier,
                approved_high_cost=bool(args.approve_high_cost),
            )
        )
        safe_res = redact_payload(result, service.settings)

    if args.json:
        print(json.dumps(safe_res, ensure_ascii=False, indent=2))
        return 0

    if safe_res.get("requires_approval"):
        est = safe_res["estimate"]
        print(
            f"[APPROVAL REQUIRED] Estimated cost ${est['total_estimated_cost_usd']:.4f} "
            f"(threshold ${est['budget_threshold_usd']:.2f}). Re-run with --approve-high-cost to proceed."
        )
        print(f"Reason: {est.get('approval_reason', '')}")
        return 2

    ir = safe_res["content_ir"]
    arts = safe_res["artifacts"]
    print(f"Content IR: {ir['id']} | {ir['title']} ({len(ir.get('sections', []))} sections)")
    for art in arts:
        status_tag = "OK" if art.get("validation_passed") else "WARN"
        print(
            f"  - [{art['platform']}] ({art['modality']}) [{status_tag}] "
            f"title={art['title']!r} assets={len(art.get('assets', []))}"
        )
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    target_platforms = _parse_platforms_arg(args.platforms)
    with ContentSpaceService(data_dir=args.data_dir) as service:
        result = asyncio.run(
            service.cs_sync_live_updates(
                platforms=target_platforms,
                simulate_live_events=bool(args.simulate),
            )
        )
        safe_res = redact_payload(result, service.settings)

    if args.json:
        print(json.dumps(safe_res, ensure_ascii=False, indent=2))
        return 0

    st = safe_res["sync_status"]
    print(
        f"Live Sync #{st['sync_count']} @ {st['last_synced_at']}: "
        f"+{safe_res['new_views_delta']} views, +{safe_res['new_likes_delta']} likes, "
        f"+{safe_res['new_comments_count']} new comments"
    )
    for ev in st.get("recent_events", [])[:3]:
        print(f"  * {ev.get('summary', '')}")
    return 0


def _cmd_curate(args: argparse.Namespace) -> int:
    with ContentSpaceService(data_dir=args.data_dir) as service:
        result = asyncio.run(
            service.cs_curate_valuable_feedback(
                platform=args.platform,
                min_value_score=args.min_score,
                limit=args.limit,
            )
        )
        safe_res = redact_payload(result, service.settings)

    if args.json:
        print(json.dumps(safe_res, ensure_ascii=False, indent=2))
        return 0

    s = safe_res["summary"]
    print(
        f"Valuable Feedback Curation: {s['valuable_count']} valuable / {s['total_scanned']} scanned "
        f"(filtered {s['filtered_noise_count']} noise items; min_score={args.min_score})"
    )
    for item in safe_res["curated_feedback"]:
        print(
            f"  - [{item['value_score']:>3}] [{item['platform']}] [{item['value_category']}] "
            f"@{item['author_name']}: {item['content'][:68]}"
        )
        print(f"        价值原因: {item['why_valuable']}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = run_doctor_diagnostics(data_dir=args.data_dir)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"Content Space Doctor v{report['version']} [{report['status'].upper()}]")
        py = report["python"]
        print(f"  Python   : {py['version']} ({py['system']} / {py['machine']}) [{'OK' if py['healthy'] else 'FAIL'}]")
        uv = report["uv"]
        print(f"  uv       : {'available (' + str(uv['path']) + ')' if uv['available'] else 'not found on PATH'}")
        fnt = report["cjk_font"]
        print(f"  CJK Font : {fnt['regular_path'] or 'fallback bitmap (no system CJK font found)'}")
        ff = report["ffmpeg"]
        print(f"  FFmpeg   : {ff['path'] or 'not available'}")
        sq = report["sqlite"]
        print(f"  SQLite   : {'OK' if sq['healthy'] else 'FAIL'} ({sq['db_path']})")
        prov_str = ", ".join(f"{k}={'ready' if v else 'unset'}" for k, v in report["providers"].items())
        print(f"  Providers: {prov_str}")
    return 0 if report["overall_healthy"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Primary entrypoint for `content-space` CLI."""
    # Configure stderr UTF-8 early so non-ASCII argparse errors never hit GBK/CP1252 errors
    _configure_stream_utf8("stderr")
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "mcp":
        from content_space.mcp_server import run_stdio_server

        run_stdio_server(data_dir=args.data_dir)
        return 0

    _configure_stream_utf8("stdout", "stderr")
    try:
        if args.command in ("serve", "web"):
            return _cmd_serve(args)
        if args.command == "adapt":
            return _cmd_adapt(args)
        if args.command == "sync":
            return _cmd_sync(args)
        if args.command == "curate":
            return _cmd_curate(args)
        if args.command == "doctor":
            return _cmd_doctor(args)
        parser.error(f"Unhandled subcommand: {args.command}")
        return 2
    except Exception as exc:
        try:
            err_settings = RuntimeSettings(data_dir=getattr(args, "data_dir", None))
            safe_err = err_settings.redact_text(str(exc))
        except Exception:
            safe_err = redact_secrets(str(exc))
        print(f"Error: {safe_err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
