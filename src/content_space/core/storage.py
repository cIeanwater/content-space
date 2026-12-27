"""SQLite WAL storage engine for Content Space (`ContentSpaceStore`).

Persists CanonicalContentIR, AdaptedArtifact, CommentItem, ReplyDraft,
AccountMetrics, ModelRouteConfig, and arbitrary JSON settings using Pydantic v2
`.model_dump_json()` / `.model_validate_json()`.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from content_space.contracts import (
    AccountMetrics,
    AdaptedArtifact,
    CanonicalContentIR,
    CommentItem,
    ConnectorMode,
    ModelRouteConfig,
    PlatformId,
    ReplyDraft,
    utc_now_iso,
)
from content_space.core.config import RuntimeSettings
from content_space.core.router import default_model_routes

_PLATFORM_ORDER: dict[str, int] = {p.value: idx for idx, p in enumerate(PlatformId)}


def _platform_val(platform: PlatformId | str | None) -> str | None:
    if platform is None:
        return None
    if isinstance(platform, PlatformId):
        return platform.value
    return str(platform).strip()


def _demo_seed_metrics() -> list[AccountMetrics]:
    """Realistic 8-platform creator analytics snapshot for immediate first-run UI showcase."""
    now = utc_now_iso()
    return [
        AccountMetrics(
            platform=PlatformId.ZHIHU,
            account_name="知乎专栏 · 极简创造者",
            account_handle="@content-space-zh",
            connected=True,
            connector_mode=ConnectorMode.EXPORT_BUNDLE,
            followers=28450,
            followers_delta_7d=412,
            total_views_30d=362000,
            total_likes_30d=14820,
            total_comments_30d=965,
            pending_replies_count=4,
            published_posts_count=68,
            top_recent_post="为什么多平台创作者需要一套统一的跨模态中间表示（Content IR）？",
            updated_at=now,
        ),
        AccountMetrics(
            platform=PlatformId.XIAOHONGSHU,
            account_name="小红书 · 灵感工坊笔记",
            account_handle="@contentspace.xhs",
            connected=True,
            connector_mode=ConnectorMode.EXPORT_BUNDLE,
            followers=19320,
            followers_delta_7d=680,
            total_views_30d=245000,
            total_likes_30d=21400,
            total_comments_30d=1340,
            pending_replies_count=6,
            published_posts_count=94,
            top_recent_post="把一篇深度长文 3 分钟拆成 8 平台图文与播客｜我的极简工作流",
            updated_at=now,
        ),
        AccountMetrics(
            platform=PlatformId.BILIBILI,
            account_name="Bilibili · 跨模态实验室",
            account_handle="UID:39482015",
            connected=True,
            connector_mode=ConnectorMode.EXPORT_BUNDLE,
            followers=42100,
            followers_delta_7d=935,
            total_views_30d=518000,
            total_likes_30d=38900,
            total_comments_30d=2410,
            pending_replies_count=7,
            published_posts_count=41,
            top_recent_post="【硬核实测】用 $0.02 预算自动生成带字幕动态幻灯片技术视频",
            updated_at=now,
        ),
        AccountMetrics(
            platform=PlatformId.X,
            account_name="X · Content Space Studio",
            account_handle="@contentspace_ai",
            connected=False,
            connector_mode=ConnectorMode.EXPORT_BUNDLE,
            followers=12680,
            followers_delta_7d=290,
            total_views_30d=194000,
            total_likes_30d=6240,
            total_comments_30d=520,
            pending_replies_count=3,
            published_posts_count=152,
            top_recent_post="Thread: How we route 8 creator platforms with sub-cent token budgets",
            updated_at=now,
        ),
        AccountMetrics(
            platform=PlatformId.CSDN,
            account_name="CSDN · 架构与工程实践",
            account_handle="@contentspace_dev",
            connected=True,
            connector_mode=ConnectorMode.EXPORT_BUNDLE,
            followers=15740,
            followers_delta_7d=185,
            total_views_30d=219000,
            total_likes_30d=4950,
            total_comments_30d=310,
            pending_replies_count=2,
            published_posts_count=83,
            top_recent_post="基于 MCP 与 SQLite WAL 的多模型内容适配架构详解",
            updated_at=now,
        ),
        AccountMetrics(
            platform=PlatformId.WECHAT_MP,
            account_name="微信公众号 · 深度数字花园",
            account_handle="gh_contentspace",
            connected=False,
            connector_mode=ConnectorMode.EXPORT_BUNDLE,
            followers=34900,
            followers_delta_7d=540,
            total_views_30d=287000,
            total_likes_30d=11200,
            total_comments_30d=780,
            pending_replies_count=5,
            published_posts_count=59,
            top_recent_post="创作者的时间复利：一次深度写作，八端原生表达",
            updated_at=now,
        ),
        AccountMetrics(
            platform=PlatformId.XIAOYUZHOU,
            account_name="小宇宙播客 · 慢思考电台",
            account_handle="podcast_contentspace",
            connected=True,
            connector_mode=ConnectorMode.EXPORT_BUNDLE,
            followers=8960,
            followers_delta_7d=215,
            total_views_30d=76400,
            total_likes_30d=5180,
            total_comments_30d=640,
            pending_replies_count=3,
            published_posts_count=26,
            top_recent_post="EP26｜当文章自动变成深夜播客：声音媒介的亲密感从何而来",
            updated_at=now,
        ),
        AccountMetrics(
            platform=PlatformId.YOUTUBE,
            account_name="YouTube · Content Space Lab",
            account_handle="@ContentSpaceLab",
            connected=False,
            connector_mode=ConnectorMode.EXPORT_BUNDLE,
            followers=16500,
            followers_delta_7d=360,
            total_views_30d=208000,
            total_likes_30d=9840,
            total_comments_30d=715,
            pending_replies_count=4,
            published_posts_count=33,
            top_recent_post="One Markdown Article -> 8 Platforms (Podcast, Slides, Video & Threads)",
            updated_at=now,
        ),
    ]


class ContentSpaceStore:
    """Thread-safe SQLite WAL persistence store for Content Space."""

    def __init__(
        self,
        settings_or_dir: RuntimeSettings | Path | str | None = None,
        *,
        data_dir: Path | str | None = None,
        db_path: Path | str | None = None,
    ) -> None:
        if db_path is not None:
            resolved_db = Path(db_path).resolve()
        elif data_dir is not None:
            resolved_db = Path(data_dir).resolve() / "content_space.db"
        elif isinstance(settings_or_dir, RuntimeSettings):
            resolved_db = settings_or_dir.data_dir / "content_space.db"
        elif isinstance(settings_or_dir, (Path, str)):
            candidate = Path(settings_or_dir)
            if candidate.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
                resolved_db = candidate.resolve()
            else:
                resolved_db = candidate.resolve() / "content_space.db"
        else:
            resolved_db = RuntimeSettings().data_dir / "content_space.db"

        resolved_db.parent.mkdir(parents=True, exist_ok=True)
        self.db_path: Path = resolved_db
        self._lock = threading.RLock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA foreign_keys=ON;")
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS content_irs (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_content_irs_updated
                    ON content_irs(updated_at DESC);

                CREATE TABLE IF NOT EXISTS artifacts (
                    id TEXT PRIMARY KEY,
                    content_id TEXT NOT NULL,
                    platform TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_artifacts_content_platform
                    ON artifacts(content_id, platform);

                CREATE TABLE IF NOT EXISTS comments (
                    id TEXT PRIMARY KEY,
                    platform TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_comments_platform
                    ON comments(platform, created_at DESC);

                CREATE TABLE IF NOT EXISTS reply_drafts (
                    id TEXT PRIMARY KEY,
                    comment_id TEXT NOT NULL,
                    platform TEXT NOT NULL,
                    status TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_reply_drafts_status_platform
                    ON reply_drafts(status, platform);

                CREATE TABLE IF NOT EXISTS account_metrics (
                    platform TEXT PRIMARY KEY,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_routes (
                    route_key TEXT PRIMARY KEY,
                    capability TEXT NOT NULL,
                    platform TEXT,
                    sort_order INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS kv_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        """No-op hook for callers managing store lifecycles (connections close per transaction)."""
        return None

    # ------------------------------------------------------------------
    # 1. CanonicalContentIR CRUD
    # ------------------------------------------------------------------

    def save_content_ir(self, ir: CanonicalContentIR) -> CanonicalContentIR:
        payload = ir.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO content_irs (id, created_at, updated_at, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (ir.id, ir.created_at, ir.updated_at, payload),
            )
        return ir

    def get_content_ir(self, content_id: str) -> CanonicalContentIR | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM content_irs WHERE id = ?",
                (content_id,),
            ).fetchone()
        if row is None:
            return None
        return CanonicalContentIR.model_validate_json(row["payload_json"])

    def list_content_irs(self, limit: int = 50) -> list[CanonicalContentIR]:
        safe_limit = max(1, int(limit))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT payload_json FROM content_irs
                ORDER BY updated_at DESC, rowid DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [CanonicalContentIR.model_validate_json(r["payload_json"]) for r in rows]

    # ------------------------------------------------------------------
    # 2. AdaptedArtifact CRUD
    # ------------------------------------------------------------------

    def save_artifact(self, artifact: AdaptedArtifact) -> AdaptedArtifact:
        payload = artifact.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO artifacts (id, content_id, platform, created_at, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    artifact.id,
                    artifact.content_id,
                    artifact.platform.value,
                    artifact.created_at,
                    payload,
                ),
            )
        return artifact

    def get_artifact(self, artifact_id: str) -> AdaptedArtifact | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM artifacts WHERE id = ?",
                (artifact_id,),
            ).fetchone()
        if row is None:
            return None
        return AdaptedArtifact.model_validate_json(row["payload_json"])

    def list_artifacts(
        self,
        content_id: str | None = None,
        platform: PlatformId | str | None = None,
    ) -> list[AdaptedArtifact]:
        clauses: list[str] = []
        params: list[Any] = []
        if content_id is not None:
            clauses.append("content_id = ?")
            params.append(content_id)
        plat = _platform_val(platform)
        if plat is not None:
            clauses.append("platform = ?")
            params.append(plat)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT payload_json FROM artifacts
            {where_sql}
            ORDER BY created_at DESC, rowid DESC
        """
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [AdaptedArtifact.model_validate_json(r["payload_json"]) for r in rows]

    # ------------------------------------------------------------------
    # 3. Comments & ReplyDrafts CRUD
    # ------------------------------------------------------------------

    def save_comment(self, comment: CommentItem) -> CommentItem:
        payload = comment.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO comments (id, platform, created_at, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (comment.id, comment.platform.value, comment.created_at, payload),
            )
        return comment

    def get_comment(self, comment_id: str) -> CommentItem | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM comments WHERE id = ?",
                (comment_id,),
            ).fetchone()
        if row is None:
            return None
        return CommentItem.model_validate_json(row["payload_json"])

    def list_comments(
        self,
        platform: PlatformId | str | None = None,
        limit: int = 100,
    ) -> list[CommentItem]:
        plat = _platform_val(platform)
        safe_limit = max(1, int(limit))
        with self._connect() as conn:
            if plat is not None:
                rows = conn.execute(
                    """
                    SELECT payload_json FROM comments
                    WHERE platform = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (plat, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT payload_json FROM comments
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
        return [CommentItem.model_validate_json(r["payload_json"]) for r in rows]

    def save_reply_draft(self, draft: ReplyDraft) -> ReplyDraft:
        comment_payload = draft.comment.model_dump_json()
        draft_payload = draft.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO comments (id, platform, created_at, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    draft.comment.id,
                    draft.comment.platform.value,
                    draft.comment.created_at,
                    comment_payload,
                ),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO reply_drafts
                    (id, comment_id, platform, status, priority, created_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    draft.id,
                    draft.comment.id,
                    draft.comment.platform.value,
                    draft.status,
                    draft.priority.value,
                    draft.created_at,
                    draft_payload,
                ),
            )
        return draft

    def get_reply_draft(self, reply_id: str) -> ReplyDraft | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM reply_drafts WHERE id = ?",
                (reply_id,),
            ).fetchone()
        if row is None:
            return None
        return ReplyDraft.model_validate_json(row["payload_json"])

    def list_reply_drafts(
        self,
        status: str | None = None,
        platform: PlatformId | str | None = None,
    ) -> list[ReplyDraft]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        plat = _platform_val(platform)
        if plat is not None:
            clauses.append("platform = ?")
            params.append(plat)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT payload_json FROM reply_drafts
            {where_sql}
            ORDER BY created_at DESC, rowid DESC
        """
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [ReplyDraft.model_validate_json(r["payload_json"]) for r in rows]

    def update_reply_status(
        self,
        reply_id: str,
        status: str,
        edited_reply: str | None = None,
    ) -> ReplyDraft | None:
        draft = self.get_reply_draft(reply_id)
        if draft is None:
            return None
        draft.status = status
        if edited_reply is not None:
            draft.suggested_reply = edited_reply
        return self.save_reply_draft(draft)

    # ------------------------------------------------------------------
    # 4. AccountMetrics CRUD
    # ------------------------------------------------------------------

    def upsert_metrics(self, metrics: AccountMetrics) -> AccountMetrics:
        payload = metrics.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO account_metrics (platform, updated_at, payload_json)
                VALUES (?, ?, ?)
                """,
                (metrics.platform.value, metrics.updated_at, payload),
            )
        return metrics

    def get_metrics(self, platform: PlatformId | str) -> AccountMetrics | None:
        plat = _platform_val(platform)
        if plat is None:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM account_metrics WHERE platform = ?",
                (plat,),
            ).fetchone()
        if row is None:
            return None
        return AccountMetrics.model_validate_json(row["payload_json"])

    def list_metrics(self) -> list[AccountMetrics]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT platform, payload_json FROM account_metrics"
            ).fetchall()
        items = [AccountMetrics.model_validate_json(r["payload_json"]) for r in rows]
        items.sort(key=lambda m: _PLATFORM_ORDER.get(m.platform.value, 999))
        return items

    # ------------------------------------------------------------------
    # 5. ModelRouteConfig CRUD
    # ------------------------------------------------------------------

    def save_routes(self, routes: list[ModelRouteConfig]) -> list[ModelRouteConfig]:
        deduped: dict[str, ModelRouteConfig] = {}
        for route in routes:
            plat_key = route.platform.value if route.platform is not None else "__global__"
            route_key = f"{route.capability.value}::{plat_key}"
            deduped[route_key] = route

        saved_list = list(deduped.values())
        with self._connect() as conn:
            conn.execute("DELETE FROM model_routes")
            for idx, (route_key, route) in enumerate(deduped.items()):
                conn.execute(
                    """
                    INSERT INTO model_routes (route_key, capability, platform, sort_order, payload_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        route_key,
                        route.capability.value,
                        route.platform.value if route.platform is not None else None,
                        idx,
                        route.model_dump_json(),
                    ),
                )
        return saved_list

    def list_routes(self) -> list[ModelRouteConfig]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM model_routes ORDER BY sort_order ASC"
            ).fetchall()
        return [ModelRouteConfig.model_validate_json(r["payload_json"]) for r in rows]

    # ------------------------------------------------------------------
    # 6. Generic Key-Value Settings & First-Run Demo Seeding
    # ------------------------------------------------------------------

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM kv_settings WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value_json"])
        except json.JSONDecodeError:
            return default

    def set_setting(self, key: str, value: Any) -> None:
        serialized = json.dumps(value, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO kv_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                """,
                (key, serialized, utc_now_iso()),
            )

    def seed_demo_data_if_empty(
        self,
        default_routes: list[ModelRouteConfig] | None = None,
    ) -> None:
        """Seed realistic 8-platform creator metrics and default model routes on first run."""
        if not self.list_metrics():
            for metric in _demo_seed_metrics():
                self.upsert_metrics(metric)

        if not self.list_routes():
            routes_to_seed = default_routes if default_routes is not None else default_model_routes()
            self.save_routes(routes_to_seed)
