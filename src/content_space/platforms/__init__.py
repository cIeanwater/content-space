"""8-Platform specifications, compliance validators, Official API connectors, and External MCP bridges."""

from __future__ import annotations

from content_space.platforms.connectors import (
    CONNECTOR_CLASSES,
    BasePlatformConnector,
    BilibiliConnector,
    CsdnConnector,
    WechatMpConnector,
    XiaohongshuConnector,
    XiaoyuzhouConnector,
    XConnector,
    YoutubeConnector,
    ZhihuConnector,
    compute_x_weighted_length,
    create_platform_connector,
)
from content_space.platforms.mcp_bridge import (
    ExternalMCPBridgeConfig,
    ExternalMCPBridgeRegistry,
)
from content_space.platforms.registry import PlatformRegistry
from content_space.platforms.specs import (
    PLATFORM_SPECS,
    PLATFORM_STUDIO_URLS,
    get_platform_spec,
)

__all__ = [
    "CONNECTOR_CLASSES",
    "PLATFORM_SPECS",
    "PLATFORM_STUDIO_URLS",
    "BasePlatformConnector",
    "BilibiliConnector",
    "CsdnConnector",
    "ExternalMCPBridgeConfig",
    "ExternalMCPBridgeRegistry",
    "PlatformRegistry",
    "WechatMpConnector",
    "XConnector",
    "XiaohongshuConnector",
    "XiaoyuzhouConnector",
    "YoutubeConnector",
    "ZhihuConnector",
    "compute_x_weighted_length",
    "create_platform_connector",
    "get_platform_spec",
]
