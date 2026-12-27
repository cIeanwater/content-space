"""Unified 8-platform registry coordinating specs, validation, MCP bridges, and publishing."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import httpx

from content_space.contracts import (
    AccountMetrics,
    AdaptedArtifact,
    ConnectorMode,
    PlatformId,
    PlatformSpec,
    PublishResult,
)
from content_space.platforms.connectors import (
    BasePlatformConnector,
    create_platform_connector,
)
from content_space.platforms.mcp_bridge import (
    ExternalMCPBridgeConfig,
    ExternalMCPBridgeRegistry,
)
from content_space.platforms.specs import get_platform_spec


class PlatformRegistry:
    """Central registry and publishing router across all 8 platforms and external MCP servers."""

    def __init__(
        self,
        data_dir: Path | str = ".content_space",
        secret_getter: Callable[[str], str | None] | None = None,
        live_api: bool = False,
        http_transport: httpx.AsyncBaseTransport | None = None,
        call_timeout_seconds: float = 30.0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self._secret_getter = secret_getter
        self.live_api = live_api
        self._http_transport = http_transport
        self.mcp_bridges = ExternalMCPBridgeRegistry(
            data_dir=self.data_dir,
            secret_getter=secret_getter,
            call_timeout_seconds=call_timeout_seconds,
        )
        self._connectors: dict[PlatformId, BasePlatformConnector] = {
            platform_id: create_platform_connector(
                platform=platform_id,
                secret_getter=secret_getter,
                live_api=live_api,
                http_transport=http_transport,
            )
            for platform_id in PlatformId
        }

    @property
    def bridge_registry(self) -> ExternalMCPBridgeRegistry:
        """Alias for ``self.mcp_bridges``."""
        return self.mcp_bridges

    @property
    def bridges(self) -> ExternalMCPBridgeRegistry:
        """Alias for ``self.mcp_bridges``."""
        return self.mcp_bridges

    def get_spec(self, platform: PlatformId | str) -> PlatformSpec:
        """Return platform specification merged with any active External MCP bridge metadata."""
        platform_id = platform if isinstance(platform, PlatformId) else PlatformId(platform)
        spec = get_platform_spec(platform_id)
        bridge = self.mcp_bridges.get_bridge(platform_id)
        if bridge is not None:
            spec.external_mcp_server = bridge.server_name
            if bridge.enabled:
                spec.default_connector_mode = ConnectorMode.EXTERNAL_MCP
        return spec

    def list_specs(self) -> list[PlatformSpec]:
        """List all 8 platform specs merged with registered External MCP bridges."""
        return [self.get_spec(platform_id) for platform_id in PlatformId]

    def get_connector(self, platform: PlatformId | str) -> BasePlatformConnector:
        """Return a built-in connector instance for ``platform`` isolated with its merged spec."""
        platform_id = platform if isinstance(platform, PlatformId) else PlatformId(platform)
        return create_platform_connector(
            platform=platform_id,
            secret_getter=self._secret_getter,
            live_api=self.live_api,
            http_transport=self._http_transport,
            spec=self.get_spec(platform_id),
        )

    def register_mcp_bridge(self, cfg: ExternalMCPBridgeConfig) -> ExternalMCPBridgeConfig:
        """Register an external MCP bridge and persist it to ``external_mcp_bridges.json``."""
        return self.mcp_bridges.register_bridge(cfg)

    def remove_mcp_bridge(self, platform: PlatformId | str) -> bool:
        """Remove an external MCP bridge for ``platform``."""
        return self.mcp_bridges.remove_bridge(platform)

    def get_mcp_bridge(self, platform: PlatformId | str) -> ExternalMCPBridgeConfig | None:
        """Retrieve an external MCP bridge configuration for ``platform``, if registered."""
        return self.mcp_bridges.get_bridge(platform)

    def list_mcp_bridges(self) -> list[ExternalMCPBridgeConfig]:
        """List all registered external MCP bridges."""
        return self.mcp_bridges.list_bridges()

    register_bridge = register_mcp_bridge
    remove_bridge = remove_mcp_bridge
    get_bridge = get_mcp_bridge
    list_bridges = list_mcp_bridges

    def validate_artifact(self, artifact: AdaptedArtifact) -> AdaptedArtifact:
        """Validate ``artifact`` against its target platform rules, updating fields in-place."""
        connector = self.get_connector(artifact.platform)
        warnings = connector.validate(artifact)
        artifact.validation_warnings = warnings
        artifact.validation_passed = len(warnings) == 0
        return artifact

    async def publish_artifact(
        self,
        artifact: AdaptedArtifact,
        export_root: str | Path = "./exports",
    ) -> PublishResult:
        """Publish or export ``artifact`` via External MCP -> Official API -> Export Ready Bundle."""
        self.validate_artifact(artifact)

        bridge = self.mcp_bridges.get_bridge(artifact.platform)
        if bridge is not None and bridge.enabled:
            result = await self.mcp_bridges.publish_via_mcp(bridge, artifact)
        else:
            connector = self.get_connector(artifact.platform)
            result = await connector.publish_or_export(artifact, str(export_root))

        artifact.connector_mode = result.connector_mode
        artifact.publish_status = result.status if result.success else "failed"
        if result.destination:
            artifact.external_url_or_path = result.destination
        return result

    async def fetch_metrics(self, platform: PlatformId | str) -> AccountMetrics:
        """Fetch account metrics for ``platform`` via MCP bridge (if configured) or connector."""
        platform_id = platform if isinstance(platform, PlatformId) else PlatformId(platform)
        bridge = self.mcp_bridges.get_bridge(platform_id)
        if bridge is not None and bridge.enabled and bridge.metrics_tool_name:
            mcp_metrics = await self.mcp_bridges.fetch_metrics_via_mcp(bridge)
            if mcp_metrics is not None:
                return mcp_metrics
        connector = self.get_connector(platform_id)
        return await connector.fetch_metrics()

    async def fetch_all_metrics(self) -> list[AccountMetrics]:
        """Fetch account metrics snapshots across all 8 platforms."""
        results: list[AccountMetrics] = []
        for platform_id in PlatformId:
            results.append(await self.fetch_metrics(platform_id))
        return results
