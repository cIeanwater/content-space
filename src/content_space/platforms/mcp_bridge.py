"""Zero-code registry and stdio client bridge for external community MCP servers."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client
from pydantic import BaseModel, Field, field_validator

from content_space.contracts import (
    AccountMetrics,
    AdaptedArtifact,
    ConnectorMode,
    PlatformId,
    PublishResult,
)
from content_space.platforms.connectors import _redact_values, _sanitize_metadata_dict

_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SHELL_META_RE = re.compile(r"[|&;$`<>!\r\n\x00]")
_RAW_ARG_SECRET_RE = re.compile(
    r"(?i)\b[A-Z0-9_]*(?:API_KEY|ACCESS_TOKEN|BEARER_TOKEN|APP_SECRET|CLIENT_SECRET|PASSWORD)\s*="
)


class ExternalMCPBridgeConfig(BaseModel):
    """Declarative configuration for delegating a platform to an external MCP server.

    Security invariant: ``env_keys`` stores ONLY environment variable names
    (e.g. ``["XHS_COOKIE_PATH"]``), never raw secret values.
    """

    platform: PlatformId
    server_name: str
    command: str
    args: list[str] = Field(default_factory=list)
    env_keys: list[str] = Field(
        default_factory=list,
        description="Environment variable names forwarded to the MCP process (never raw secret values).",
    )
    publish_tool_name: str = "publish_post"
    metrics_tool_name: str | None = None
    enabled: bool = True

    @field_validator("command")
    @classmethod
    def _validate_command_safe(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("External MCP command cannot be empty.")
        if _SHELL_META_RE.search(cleaned):
            raise ValueError(
                f"Invalid command '{cleaned}': shell metacharacters and control characters are prohibited."
            )
        if ".." in Path(cleaned).parts:
            raise ValueError(
                f"Invalid command '{cleaned}': relative parent traversal ('..') is prohibited."
            )
        return cleaned

    @field_validator("args")
    @classmethod
    def _validate_args_no_raw_secrets_or_nul(cls, values: list[str]) -> list[str]:
        for arg in values:
            if "\x00" in arg:
                raise ValueError("MCP argument cannot contain NUL bytes.")
            if _RAW_ARG_SECRET_RE.search(arg):
                raise ValueError(
                    "Raw secret/token assignment detected in MCP args; pass secret variable names via env_keys instead."
                )
        return values

    @field_validator("env_keys")
    @classmethod
    def _validate_env_keys_are_names_only(cls, keys: list[str]) -> list[str]:
        cleaned: list[str] = []
        for key in keys:
            candidate = key.strip()
            if "=" in candidate or not _ENV_VAR_NAME_RE.match(candidate):
                raise ValueError(
                    f"Invalid env_keys entry '{candidate}': must be a valid environment variable "
                    "identifier (e.g. 'PLATFORM_SESSION_KEY'), never a raw secret or KEY=VALUE pair."
                )
            cleaned.append(candidate)
        return cleaned


def _resolve_executable(command: str) -> str | None:
    """Resolve executable path safely while preserving virtualenv symlinks (e.g. .venv/bin/python)."""
    candidate = Path(command)
    if ".." in candidate.parts:
        return None
    has_dir_part = (
        candidate.is_absolute()
        or len(candidate.parts) > 1
        or "/" in command
        or "\\" in command
    )
    if has_dir_part:
        if candidate.is_file():
            return os.path.abspath(command)
        return shutil.which(command)
    return shutil.which(command)


class ExternalMCPBridgeRegistry:
    """Persistent registry and stdio invoker for external platform MCP servers."""

    def __init__(
        self,
        data_dir: Path | str,
        secret_getter: Callable[[str], str | None] | None = None,
        call_timeout_seconds: float = 30.0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.storage_path = self.data_dir / "external_mcp_bridges.json"
        self._secret_getter = secret_getter
        self._call_timeout_seconds = call_timeout_seconds
        self._bridges: dict[PlatformId, ExternalMCPBridgeConfig] = {}
        self._load()

    def _load(self) -> None:
        """Load persisted bridge definitions from JSON if the file exists (tolerating corrupt files)."""
        self._bridges = {}
        if not self.storage_path.is_file():
            return
        try:
            raw_text = self.storage_path.read_text(encoding="utf-8").strip()
            if not raw_text:
                return
            parsed = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            return

        entries = parsed.get("bridges", parsed) if isinstance(parsed, dict) else parsed
        loaded: dict[PlatformId, ExternalMCPBridgeConfig] = {}
        candidate_items: list[Any] = []
        if isinstance(entries, list):
            candidate_items = entries
        elif isinstance(entries, dict):
            candidate_items = list(entries.values())

        for item in candidate_items:
            if not isinstance(item, dict):
                continue
            try:
                cfg = ExternalMCPBridgeConfig.model_validate(item)
                loaded[cfg.platform] = cfg
            except Exception:
                continue
        self._bridges = loaded

    def _save(self) -> None:
        """Persist current bridge definitions atomically to ``external_mcp_bridges.json``."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        ordered = [cfg.model_dump(mode="json") for cfg in self.list_bridges()]
        payload = {"bridges": ordered}
        serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        tmp_path = self.storage_path.with_name(
            f".{self.storage_path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
        )
        try:
            tmp_path.write_text(serialized, encoding="utf-8")
            last_err: OSError | None = None
            for attempt in range(5):
                try:
                    os.replace(tmp_path, self.storage_path)
                    last_err = None
                    break
                except PermissionError as exc:
                    last_err = exc
                    if attempt < 4:
                        time.sleep(0.015 * (attempt + 1))
            if last_err is not None:
                raise last_err
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def register_bridge(self, cfg: ExternalMCPBridgeConfig) -> ExternalMCPBridgeConfig:
        """Register or update an external MCP server bridge for ``cfg.platform``."""
        stored = cfg.model_copy(deep=True)
        self._bridges[stored.platform] = stored
        self._save()
        return stored.model_copy(deep=True)

    def remove_bridge(self, platform: PlatformId | str) -> bool:
        """Remove a registered external MCP server bridge for ``platform``."""
        platform_id = platform if isinstance(platform, PlatformId) else PlatformId(platform)
        if platform_id not in self._bridges:
            return False
        del self._bridges[platform_id]
        self._save()
        return True

    def get_bridge(self, platform: PlatformId | str) -> ExternalMCPBridgeConfig | None:
        """Return the registered bridge configuration for ``platform``, if any."""
        platform_id = platform if isinstance(platform, PlatformId) else PlatformId(platform)
        cfg = self._bridges.get(platform_id)
        return cfg.model_copy(deep=True) if cfg is not None else None

    def list_bridges(self) -> list[ExternalMCPBridgeConfig]:
        """List all registered external MCP bridges in canonical platform order."""
        platform_order = list(PlatformId)
        sorted_items = sorted(
            self._bridges.values(),
            key=lambda item: platform_order.index(item.platform),
        )
        return [cfg.model_copy(deep=True) for cfg in sorted_items]

    def _build_process_env(self, cfg: ExternalMCPBridgeConfig) -> tuple[dict[str, str], list[str]]:
        """Build subprocess environment from requested env var names without leaking values."""
        env = dict(get_default_environment())
        missing_keys: list[str] = []
        for env_key in cfg.env_keys:
            val: str | None = None
            if self._secret_getter is not None:
                val = self._secret_getter(env_key)
            if val is None:
                val = os.environ.get(env_key)
            if val:
                env[env_key] = val
            else:
                missing_keys.append(env_key)
        return env, missing_keys

    async def publish_via_mcp(
        self,
        cfg: ExternalMCPBridgeConfig,
        artifact: AdaptedArtifact,
    ) -> PublishResult:
        """Invoke the configured external MCP server over stdio to publish an artifact."""
        if not cfg.enabled:
            return PublishResult(
                artifact_id=artifact.id,
                platform=artifact.platform,
                connector_mode=ConnectorMode.EXTERNAL_MCP,
                success=False,
                status="failed",
                destination=cfg.server_name,
                message=f"External MCP bridge '{cfg.server_name}' is disabled.",
            )

        resolved_exec = _resolve_executable(cfg.command)
        if resolved_exec is None:
            return PublishResult(
                artifact_id=artifact.id,
                platform=artifact.platform,
                connector_mode=ConnectorMode.EXTERNAL_MCP,
                success=False,
                status="failed",
                destination=cfg.server_name,
                message=(
                    f"External MCP executable '{cfg.command}' for bridge '{cfg.server_name}' "
                    "was not found on system PATH or local filesystem."
                ),
                manual_next_steps=[
                    f"Install or verify executable '{cfg.command}' for '{cfg.server_name}'.",
                    "Or disable/remove the MCP bridge to fall back to publish-ready bundle export.",
                ],
            )

        env_dict, missing_keys = self._build_process_env(cfg)
        resolved_secrets: list[str | None] = [
            env_dict[k] for k in cfg.env_keys if env_dict.get(k)
        ]
        server_params = StdioServerParameters(
            command=resolved_exec,
            args=list(cfg.args),
            env=env_dict,
        )
        tool_arguments: dict[str, Any] = {
            "artifact_id": artifact.id,
            "platform": artifact.platform.value,
            "modality": artifact.modality.value,
            "title": artifact.title,
            "subtitle_or_hook": artifact.subtitle_or_hook,
            "body_text": artifact.body_text,
            "rendered_html": artifact.rendered_html,
            "thread_items": list(artifact.thread_items),
            "show_notes": artifact.show_notes,
            "tags": list(artifact.tags),
            "assets": [
                _sanitize_metadata_dict(asset.model_dump(mode="json"))
                for asset in artifact.assets
            ],
        }

        async def _invoke() -> PublishResult:
            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    call_result = await session.call_tool(
                        cfg.publish_tool_name,
                        arguments=tool_arguments,
                    )
                    text_chunks: list[str] = []
                    for block in getattr(call_result, "content", []) or []:
                        text_val = getattr(block, "text", None)
                        if isinstance(text_val, str) and text_val.strip():
                            text_chunks.append(text_val.strip())
                    combined_text = "\n".join(text_chunks)
                    is_error = bool(
                        getattr(call_result, "is_error", False)
                        or getattr(call_result, "isError", False)
                    )

                    destination = cfg.server_name
                    status = "failed" if is_error else "published"
                    if combined_text:
                        try:
                            parsed_json = json.loads(combined_text)
                            if isinstance(parsed_json, dict):
                                if (
                                    parsed_json.get("success") is False
                                    or str(parsed_json.get("status", "")).lower() in ("failed", "error")
                                    or bool(parsed_json.get("error"))
                                ):
                                    is_error = True
                                    status = "failed"
                                destination = str(
                                    parsed_json.get("url")
                                    or parsed_json.get("destination")
                                    or parsed_json.get("draft_id")
                                    or cfg.server_name
                                )
                                if not is_error and parsed_json.get("status"):
                                    status = str(parsed_json["status"])
                        except json.JSONDecodeError:
                            pass

                    safe_combined = _redact_values(combined_text, resolved_secrets)
                    safe_destination = _redact_values(destination, resolved_secrets)

                    if is_error:
                        missing_hint = (
                            f" (unset env_keys: {', '.join(missing_keys)})" if missing_keys else ""
                        )
                        return PublishResult(
                            artifact_id=artifact.id,
                            platform=artifact.platform,
                            connector_mode=ConnectorMode.EXTERNAL_MCP,
                            success=False,
                            status="failed",
                            destination=safe_destination,
                            message=(
                                f"External MCP server '{cfg.server_name}' tool "
                                f"'{cfg.publish_tool_name}' returned an error: "
                                f"{safe_combined or 'unspecified tool error'}{missing_hint}"
                            ),
                        )

                    return PublishResult(
                        artifact_id=artifact.id,
                        platform=artifact.platform,
                        connector_mode=ConnectorMode.EXTERNAL_MCP,
                        success=True,
                        status=status,
                        destination=safe_destination,
                        message=(
                            f"Published via external MCP server '{cfg.server_name}' "
                            f"({cfg.publish_tool_name}). {safe_combined}".strip()
                        ),
                    )

        try:
            return await asyncio.wait_for(_invoke(), timeout=self._call_timeout_seconds)
        except TimeoutError:
            missing_hint = f" (unset env_keys: {', '.join(missing_keys)})" if missing_keys else ""
            return PublishResult(
                artifact_id=artifact.id,
                platform=artifact.platform,
                connector_mode=ConnectorMode.EXTERNAL_MCP,
                success=False,
                status="failed",
                destination=cfg.server_name,
                message=(
                    f"External MCP invocation timed out after {self._call_timeout_seconds}s "
                    f"for '{cfg.server_name}' (tool '{cfg.publish_tool_name}'){missing_hint}"
                ),
                manual_next_steps=[
                    f"Verify '{cfg.server_name}' MCP server startup command and tool '{cfg.publish_tool_name}'.",
                    "Check required environment variable names configured in env_keys.",
                ],
            )
        except Exception as exc:
            missing_hint = f" (unset env_keys: {', '.join(missing_keys)})" if missing_keys else ""
            safe_exc = _redact_values(f"{type(exc).__name__}: {exc}", resolved_secrets)
            return PublishResult(
                artifact_id=artifact.id,
                platform=artifact.platform,
                connector_mode=ConnectorMode.EXTERNAL_MCP,
                success=False,
                status="failed",
                destination=cfg.server_name,
                message=(
                    f"External MCP invocation failed for '{cfg.server_name}' "
                    f"(tool '{cfg.publish_tool_name}'): {safe_exc}{missing_hint}"
                ),
                manual_next_steps=[
                    f"Verify '{cfg.server_name}' MCP server startup command and tool '{cfg.publish_tool_name}'.",
                    "Check required environment variable names configured in env_keys.",
                ],
            )

    async def fetch_metrics_via_mcp(
        self,
        cfg: ExternalMCPBridgeConfig,
    ) -> AccountMetrics | None:
        """Optionally fetch platform metrics from an external MCP server if ``metrics_tool_name`` is set."""
        if not cfg.enabled or not cfg.metrics_tool_name:
            return None
        resolved_exec = _resolve_executable(cfg.command)
        if resolved_exec is None:
            return None

        env_dict, _ = self._build_process_env(cfg)
        server_params = StdioServerParameters(
            command=resolved_exec,
            args=list(cfg.args),
            env=env_dict,
        )

        async def _invoke_metrics() -> AccountMetrics | None:
            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    call_result = await session.call_tool(
                        cfg.metrics_tool_name or "get_metrics",
                        arguments={"platform": cfg.platform.value},
                    )
                    if bool(
                        getattr(call_result, "is_error", False)
                        or getattr(call_result, "isError", False)
                    ):
                        return None
                    for block in getattr(call_result, "content", []) or []:
                        text_val = getattr(block, "text", None)
                        if isinstance(text_val, str) and text_val.strip():
                            data = json.loads(text_val)
                            if isinstance(data, dict):
                                data.setdefault("platform", cfg.platform.value)
                                data.setdefault("connected", True)
                                data.setdefault("connector_mode", ConnectorMode.EXTERNAL_MCP.value)
                                return AccountMetrics.model_validate(data)
                    return None

        try:
            return await asyncio.wait_for(_invoke_metrics(), timeout=self._call_timeout_seconds)
        except Exception:
            return None
