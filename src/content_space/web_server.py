"""Standalone Local FastAPI Web Server for Content Space.

Serves the identical self-contained Dual-Mode UI (`get_app_html()`) over HTTP alongside:
- `GET /` -> Self-contained Content Space web workspace
- `GET /api/health` -> Cross-platform runtime health check
- `GET /api/bootstrap` -> Complete 8-platform dashboard snapshot (`cs_get_dashboard`)
- `POST /api/tools/{tool_name}` -> Unified 13-tool JSON dispatcher with CSRF protection & secret-redacted responses
- `GET /api/media?path=...` -> Strict `data_dir` / `exports_dir` sandbox-confined media streamer
"""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import ipaddress
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
from urllib.parse import unquote, urlparse

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import ValidationError

from content_space import __version__
from content_space.service import (
    MAX_STAGE_MEDIA_BYTES,
    ContentSpaceService,
    UnknownToolError,
    redact_payload,
)
from content_space.ui import get_app_html

_MAX_TOOL_REQUEST_BYTES = 10 * 1024 * 1024  # 10 MiB hard cap for standard JSON tool calls
_MAX_UPLOAD_REQUEST_BYTES = 72 * 1024 * 1024  # Envelope cap for 50 MiB decoded media uploads

_SAFE_MEDIA_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".srt": "text/plain; charset=utf-8",
    ".vtt": "text/vtt; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".zip": "application/zip",
}

_FORBIDDEN_INTERNAL_FILENAMES: frozenset[str] = frozenset(
    {
        "content_space.db",
        "content_space.db-wal",
        "content_space.db-shm",
        "content_space.db-journal",
        "external_mcp_bridges.json",
        "personas.json",
    }
)

_FORBIDDEN_SUFFIXES: tuple[str, ...] = (
    ".db",
    ".sqlite",
    ".sqlite3",
    ".db-wal",
    ".db-shm",
    ".db-journal",
    ".key",
    ".pem",
    ".pfx",
    ".p12",
    ".tmp",
    ".bak",
)

_WINDOWS_RESERVED_DEVICE_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

_WIN_DRIVE_ROOT_RE = re.compile(r"^[A-Za-z]:[/\\]")

_ALLOWED_LOCAL_ORIGIN_HOSTS: frozenset[str] = frozenset(
    {"127.0.0.1", "localhost", "::1", "testserver", "test"}
)

_FAVICON_SVG: str = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="none">'
    '<rect x="6" y="6" width="52" height="52" rx="14" fill="#18181B"/>'
    '<path d="M32 16L44 32L32 48L20 32Z" fill="#FFFFFF"/>'
    "</svg>"
)


def _reject_nan_inf_constant(const: str) -> Any:
    raise ValueError(f"Non-standard JSON float constant {const!r} is not permitted.")


def _parse_host_header_hostname(host_hdr: str) -> tuple[bool, str]:
    """Safely parse an HTTP `Host` header (`host[:port]` or `[ipv6][:port]`)."""
    if not host_hdr:
        return True, ""
    try:
        parsed_host = urlparse(f"http://{host_hdr}")
        _ = parsed_host.port
        hostname = (parsed_host.hostname or "").lower()
        if not hostname:
            return False, ""
        if host_hdr.startswith("["):
            ipaddress.IPv6Address(hostname.split("%", 1)[0])
        return True, hostname
    except ValueError:
        return False, ""


def _validate_same_origin_request(request: Request) -> str | None:
    """Block cross-site browser CSRF requests against localhost `POST /api/tools/*`."""
    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site == "cross-site":
        return "Cross-site browser requests to local Content Space tools are forbidden."

    host_hdr = (request.headers.get("host") or "").strip()
    host_ok, req_host = _parse_host_header_hostname(host_hdr)
    if not host_ok:
        return "Malformed Host header."

    origin = (request.headers.get("origin") or "").strip()
    if origin:
        if origin.lower() == "null":
            return "Null-origin requests to local Content Space tools are forbidden."
        try:
            parsed_origin = urlparse(origin)
            origin_host = (parsed_origin.hostname or "").lower()
        except ValueError:
            return "Malformed Origin header."

        if origin_host not in _ALLOWED_LOCAL_ORIGIN_HOSTS and (not req_host or origin_host != req_host):
            return f"Cross-origin request from {origin_host or origin!r} is forbidden."

    return None


def _decode_and_prevalidate_media_path(raw_path: str) -> str | None:
    """Iteratively decode URL-encoding and reject UNC, drive-relative, ADS, control-char, and `..` attacks.

    Returns normalized decoded string if syntactically safe to resolve, or `None` if forbidden (403).
    """
    if len(raw_path) > 4096:
        return None

    current = raw_path
    for _ in range(4):
        if any(ord(ch) < 32 for ch in current):
            return None
        nxt = unquote(current)
        if nxt == current:
            break
        current = nxt
    else:
        # Still changing after 4 unquote passes -> multi-encoding evasion attempt
        if unquote(current) != current:
            return None

    if any(ord(ch) < 32 for ch in current):
        return None

    # Strip leading whitespace only; trailing space/dot on path segments is checked strictly below
    decoded = current.lstrip(" ")
    if not decoded:
        return None

    # 1. Block Windows UNC (`\\server\share`, `//server/share`) & Win32 device (`\\?\`, `\\.\`) paths
    if decoded.startswith(("\\\\", "//")):
        return None

    # 2. Strict colon `:` validation (blocks NTFS ADS `file.png::$DATA`, `.env:x.png`, and `C:foo.png`)
    if ":" in decoded:
        if os.name != "nt":
            return None
        if not _WIN_DRIVE_ROOT_RE.match(decoded):
            return None
        # No second colon anywhere in remainder (blocks `C:\dir\file.png:stream`)
        if ":" in decoded[2:]:
            return None

    # 3. On Windows, reject drive-less rooted paths (`/etc/passwd`, `\Windows\win.ini`)
    if os.name == "nt" and decoded.startswith(("/", "\\")):
        return None

    # 4. Cross-platform segment inspection across both `/` and `\`
    norm_slashes = decoded.replace("\\", "/")
    segments = norm_slashes.split("/")
    start_idx = 1 if (os.name == "nt" and len(segments) >= 1 and re.match(r"^[A-Za-z]:$", segments[0])) else 0

    for seg in segments[start_idx:]:
        if not seg:
            continue
        if seg == "..":
            return None
        # Trailing dots or spaces are silently stripped by Win32 NTFS APIs -> reject explicitly
        if seg != seg.rstrip(" ."):
            return None
        low_seg = seg.lower()
        if low_seg == ".env" or low_seg.startswith(".env."):
            return None
        stem = seg.partition(".")[0].upper()
        if stem in _WINDOWS_RESERVED_DEVICE_NAMES:
            return None

    return decoded


def _is_forbidden_internal_or_secret_file(resolved_path: Path) -> bool:
    """Block `.env*`, SQLite DB/WAL files, key files, and internal config JSON even inside `data_dir`."""
    low_name = resolved_path.name.lower()
    if low_name in _FORBIDDEN_INTERNAL_FILENAMES:
        return True
    if low_name == ".env" or low_name.startswith(".env."):
        return True
    if "credentials" in low_name or "secret" in low_name:
        return True
    if any(low_name.endswith(sfx) for sfx in _FORBIDDEN_SUFFIXES):
        return True
    for part in resolved_path.parts:
        p_low = part.lower()
        if p_low == ".env" or p_low.startswith(".env."):
            return True
    return False


def create_web_app(
    service: ContentSpaceService | None = None,
    data_dir: Path | str | None = None,
) -> FastAPI:
    """Create the standalone local FastAPI server application for Content Space."""
    owns_service = service is None
    svc = service if service is not None else ContentSpaceService(data_dir=data_dir)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if owns_service:
                svc.close()

    app = FastAPI(
        title="Content Space Local Web Server",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        lifespan=_lifespan,
    )
    app.state.content_space_service = svc

    def _redacted_error_json(status_code: int, message: str) -> JSONResponse:
        safe_msg = svc.settings.redact_text(message)
        return JSONResponse(
            status_code=status_code,
            content={"detail": safe_msg, "error": safe_msg},
        )

    @app.get("/", response_class=HTMLResponse)
    async def serve_ui() -> HTMLResponse:
        return HTMLResponse(
            content=get_app_html(),
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/favicon.ico", include_in_schema=False)
    async def serve_favicon() -> Response:
        return Response(
            content=_FAVICON_SVG,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/api/health")
    async def health_check() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "platform": sys.platform,
        }

    @app.get("/api/bootstrap")
    async def bootstrap_dashboard() -> JSONResponse:
        try:
            payload = await svc.cs_get_dashboard()
            return JSONResponse(content=redact_payload(payload, svc.settings))
        except Exception as exc:
            return _redacted_error_json(500, f"Failed to load dashboard: {exc}")

    @app.post("/api/upload")
    async def upload_media_endpoint(request: Request) -> JSONResponse:
        csrf_err = _validate_same_origin_request(request)
        if csrf_err is not None:
            return _redacted_error_json(403, csrf_err)

        content_length_hdr = request.headers.get("content-length")
        if (
            content_length_hdr
            and content_length_hdr.isdigit()
            and int(content_length_hdr) > _MAX_UPLOAD_REQUEST_BYTES
        ):
            return _redacted_error_json(413, "Upload request exceeds 50 MiB limit.")

        ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()

        if ctype == "multipart/form-data":
            try:
                async with request.form(
                    max_files=5,
                    max_fields=20,
                    max_part_size=MAX_STAGE_MEDIA_BYTES + 1024 * 1024,
                ) as form:
                    upload_item = form.get("file")
                    if upload_item is None or isinstance(upload_item, str) or not hasattr(upload_item, "read"):
                        return _redacted_error_json(400, "Multipart upload requires a 'file' field.")
                    raw_file_bytes = await upload_item.read(MAX_STAGE_MEDIA_BYTES + 1)
                    if len(raw_file_bytes) > MAX_STAGE_MEDIA_BYTES:
                        return _redacted_error_json(413, "Uploaded media exceeds 50 MiB limit.")
                    filename = str(getattr(upload_item, "filename", "") or "")
                    mime_type = str(getattr(upload_item, "content_type", "") or "application/octet-stream")
                    caption_val = form.get("caption")
                    caption = str(caption_val) if isinstance(caption_val, str) else ""
                    kind_val = form.get("kind")
                    kind = str(kind_val).strip() if isinstance(kind_val, str) and kind_val.strip() else None
            except ValueError as exc:
                return _redacted_error_json(400, f"Invalid multipart upload: {exc}")
            except Exception as exc:
                return _redacted_error_json(400, f"Failed to read multipart upload: {exc}")

            data_base64 = base64.b64encode(raw_file_bytes).decode("ascii")
            try:
                staged = await svc.cs_stage_media(
                    filename=filename,
                    mime_type=mime_type,
                    data_base64=data_base64,
                    kind=kind,
                    caption=caption,
                )
                return JSONResponse(content=redact_payload(staged, svc.settings))
            except (ValueError, PermissionError, TypeError, ValidationError) as exc:
                status = 413 if "50 MiB" in str(exc) else 400
                return _redacted_error_json(status, str(exc))
            except Exception as exc:
                return _redacted_error_json(500, f"Internal media upload error: {exc}")

        if not ctype or ctype == "application/json" or ctype.endswith("+json"):
            raw_bytes = await request.body()
            if len(raw_bytes) > _MAX_UPLOAD_REQUEST_BYTES:
                return _redacted_error_json(413, "Upload request exceeds 50 MiB limit.")
            if not raw_bytes or not raw_bytes.strip():
                return _redacted_error_json(400, "Upload JSON request body cannot be empty.")
            try:
                parsed = json.loads(
                    raw_bytes.decode("utf-8"),
                    parse_constant=_reject_nan_inf_constant,
                )
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                return _redacted_error_json(400, f"Invalid JSON upload body: {exc}")
            if not isinstance(parsed, dict):
                return _redacted_error_json(400, "Upload JSON body must be an object.")

            try:
                raw_kind = parsed.get("kind")
                staged = await svc.cs_stage_media(
                    filename=str(parsed.get("filename") or ""),
                    mime_type=str(parsed.get("mime_type") or "application/octet-stream"),
                    data_base64=str(parsed.get("data_base64") or ""),
                    kind=str(raw_kind).strip() if isinstance(raw_kind, str) and raw_kind.strip() else None,
                    caption=str(parsed.get("caption") or ""),
                )
                return JSONResponse(content=redact_payload(staged, svc.settings))
            except (ValueError, PermissionError, TypeError, ValidationError) as exc:
                status = 413 if "50 MiB" in str(exc) else 400
                return _redacted_error_json(status, str(exc))
            except Exception as exc:
                return _redacted_error_json(500, f"Internal media upload error: {exc}")

        return _redacted_error_json(
            415,
            f"Unsupported Content-Type {ctype!r}; expected 'multipart/form-data' or 'application/json'.",
        )

    @app.post("/api/tools/{tool_name}")
    async def invoke_tool_endpoint(tool_name: str, request: Request) -> JSONResponse:
        csrf_err = _validate_same_origin_request(request)
        if csrf_err is not None:
            return _redacted_error_json(403, csrf_err)

        max_body_cap = (
            _MAX_UPLOAD_REQUEST_BYTES if tool_name.strip() == "cs_stage_media" else _MAX_TOOL_REQUEST_BYTES
        )
        cap_label = "50 MiB" if max_body_cap == _MAX_UPLOAD_REQUEST_BYTES else "10 MiB"

        content_length_hdr = request.headers.get("content-length")
        if content_length_hdr and content_length_hdr.isdigit() and int(content_length_hdr) > max_body_cap:
            return _redacted_error_json(413, f"Request payload exceeds {cap_label} limit.")

        raw_bytes = await request.body()
        if len(raw_bytes) > max_body_cap:
            return _redacted_error_json(413, f"Request payload exceeds {cap_label} limit.")

        if not raw_bytes or not raw_bytes.strip():
            body: dict[str, Any] = {}
        else:
            ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
            if ctype and ctype != "application/json" and not ctype.endswith("+json"):
                return _redacted_error_json(
                    415,
                    f"Unsupported Content-Type {ctype!r}; expected 'application/json'.",
                )
            try:
                parsed = json.loads(
                    raw_bytes.decode("utf-8"),
                    parse_constant=_reject_nan_inf_constant,
                )
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                return _redacted_error_json(400, f"Invalid JSON request body: {exc}")
            if parsed is None:
                body = {}
            elif not isinstance(parsed, dict):
                return _redacted_error_json(400, "Tool arguments payload must be a JSON object.")
            else:
                body = parsed

        try:
            result = await svc.dispatch_tool(tool_name, body)
            return JSONResponse(content=redact_payload(result, svc.settings))
        except UnknownToolError as exc:
            return _redacted_error_json(404, str(exc))
        except (ValueError, PermissionError, TypeError, OverflowError, ValidationError) as exc:
            return _redacted_error_json(400, str(exc))
        except Exception as exc:
            return _redacted_error_json(500, f"Internal tool execution error: {exc}")

    @app.get("/api/media")
    async def serve_media_asset(path: str = Query(..., description="Path inside data_dir or exports_dir")) -> Any:
        if not path or not path.strip():
            return _redacted_error_json(400, "Query parameter 'path' must be non-empty.")

        decoded_safe = _decode_and_prevalidate_media_path(path)
        if decoded_safe is None:
            return _redacted_error_json(403, "Access denied: invalid or unsafe media path.")

        allowed_data_dir = svc.settings.data_dir.resolve()
        allowed_exports_dir = svc.settings.exports_dir.resolve()

        # On Windows, ensure explicit drive letter matches allowed root before calling .resolve()
        if os.name == "nt" and _WIN_DRIVE_ROOT_RE.match(decoded_safe):
            req_drive = decoded_safe[0].upper()
            allowed_drives = {
                d.drive[:1].upper()
                for d in (allowed_data_dir, allowed_exports_dir)
                if d.drive
            }
            if allowed_drives and req_drive not in allowed_drives:
                return _redacted_error_json(
                    403,
                    "Access denied: requested drive is outside Content Space media/exports sandbox.",
                )

        try:
            candidate = Path(decoded_safe)
            if not candidate.is_absolute():
                candidate = allowed_data_dir / candidate
            resolved = candidate.resolve(strict=False)
        except (OSError, RuntimeError, ValueError):
            return _redacted_error_json(403, "Access denied: unresolvable media path.")

        # Confinement check FIRST (before is_file()) so outside file existence is never leaked
        in_allowed_root = (
            resolved.is_relative_to(allowed_data_dir)
            or resolved.is_relative_to(allowed_exports_dir)
        )
        if not in_allowed_root:
            return _redacted_error_json(
                403,
                "Access denied: requested path is outside Content Space media/exports sandbox.",
            )

        if _is_forbidden_internal_or_secret_file(resolved):
            return _redacted_error_json(
                403,
                "Access denied: internal configuration, secret, and database files cannot be read via /api/media.",
            )

        ext = resolved.suffix.lower()
        media_type = _SAFE_MEDIA_MIME_TYPES.get(ext)
        if media_type is None:
            return _redacted_error_json(
                403,
                f"Access denied: unsupported media file extension {ext or '(none)'!r}.",
            )

        if not resolved.is_file():
            return _redacted_error_json(404, "Requested media asset was not found.")

        headers: dict[str, str] = {"X-Content-Type-Options": "nosniff"}
        if ext in (".html", ".htm"):
            headers["Content-Security-Policy"] = (
                "default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
            )

        return FileResponse(
            path=str(resolved),
            media_type=media_type,
            headers=headers,
        )

    @app.get("/api/export-zip")
    async def export_zip_endpoint(
        content_id: str | None = Query(default=None, description="Optional Content IR identifier to export"),
    ) -> Response:
        try:
            export_info = await svc.cs_export_zip(content_id=content_id)
        except ValueError as exc:
            msg = str(exc)
            status = 404 if ("not found" in msg.lower() or "no adapted" in msg.lower()) else 400
            return _redacted_error_json(status, msg)
        except Exception as exc:
            return _redacted_error_json(500, f"Failed to export ZIP archive: {exc}")

        allowed_exports_dir = svc.settings.exports_dir.resolve()
        zip_path = Path(str(export_info["zip_path"])).resolve(strict=False)
        if not zip_path.is_relative_to(allowed_exports_dir) or _is_forbidden_internal_or_secret_file(zip_path):
            return _redacted_error_json(403, "Access denied: export ZIP path outside sandbox.")
        if not zip_path.is_file():
            return _redacted_error_json(404, "Exported ZIP archive was not found.")

        cid = re.sub(r"[^A-Za-z0-9_\-]", "_", str(export_info["content_id"])) or "bundle"
        return FileResponse(
            path=str(zip_path),
            media_type="application/zip",
            filename=f"content-space-{cid}.zip",
            headers={
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "no-store",
            },
        )

    return app


__all__ = [
    "create_web_app",
]
