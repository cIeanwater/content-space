"""SQLite WAL storage engine for Content Space (`ContentSpaceStore`).

Persists CanonicalContentIR, AdaptedArtifact, CommentItem, ReplyDraft,
AccountMetrics, ModelRouteConfig, and arbitrary non-secret JSON settings using
Pydantic v2 `.model_dump_json()` / `.model_validate_json()` with corruption resilience,
atomic transactions, and clean Windows WAL file-handle teardown.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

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
from content_space.core.router import default_model_routes, sanitize_route_config

_logger = logging.getLogger(__name__)
_ModelT = TypeVar("_ModelT", bound=BaseModel)

_PLATFORM_ORDER: dict[str, int] = {p.value: idx for idx, p in enumerate(PlatformId)}

_RE_FORBIDDEN_SETTING_KEY = re.compile(
    r"(?i)(?:^|[_\-.\s])(?:"
    r"api_?key|secret|client_?secret|app_?secret|private_?key|password|passwd|"
    r"(?:access|bearer|refresh|auth|api|x|youtube|wechat|openai|gemini|deepseek|anthropic)_?token"
    r")(?:$|[_\-.\s])|^authorization$|^token$"
)
_RE_FORBIDDEN_SECRET_LITERAL = re.compile(
    r"AIza[0-9A-Za-z\-_]{16,}|\bsk-[A-Za-z0-9\-_]{16,}\b|(?i:^Bearer\s+\S{12,})"
)


def _platform_val(platform: PlatformId | str | None) -> str | None:
    if platform is None:
        return None
    if isinstance(platform, PlatformId):
        return platform.value
    cleaned = str(platform).strip()
    return cleaned if cleaned else None


def _reject_secret_setting(key: str, value: Any) -> None:
    """Prevent API keys, tokens, or secrets from ever being persisted into SQLite `kv_settings`."""
    clean_key = str(key).strip()
    if not clean_key:
        raise ValueError("Setting key must be non-empty")
    if _RE_FORBIDDEN_SETTING_KEY.search(clean_key):
        raise ValueError(
            f"Refusing to persist secret-like setting key {clean_key!r} to SQLite; "
            "configure credentials via environment variables or local .env instead."
        )

    def _scan_value(node: Any) -> None:
        if isinstance(node, str):
            if _RE_FORBIDDEN_SECRET_LITERAL.search(node.strip()):
                raise ValueError(
                    "Refusing to persist raw API key or bearer token literal into SQLite kv_settings."
                )
        elif isinstance(node, dict):
            for sub_k, sub_v in node.items():
                if _RE_FORBIDDEN_SETTING_KEY.search(str(sub_k)):
                    raise ValueError(
                        f"Refusing to persist nested secret field {str(sub_k)!r} into SQLite kv_settings."
                    )
                _scan_value(sub_v)
        elif isinstance(node, (list, tuple, set)):
            for item in node:
                _scan_value(item)

    _scan_value(value)


def _safe_validate_json(
    model_cls: type[_ModelT],
    raw_json: Any,
    *,
    table: str,
    row_ref: str = "?",
) -> _ModelT | None:
    """Validate a JSON column into a Pydantic model, returning None instead of crashing on corruption."""
    if not isinstance(raw_json, (str, bytes, bytearray)):
        _logger.warning("Skipping non-text JSON payload in table=%s row=%s", table, row_ref)
        return None
    try:
        return model_cls.model_validate_json(raw_json)
    except (ValidationError, ValueError, TypeError):
        # Security invariant: never echo raw_json in warning logs
        _logger.warning("Skipping corrupted or schema-invalid JSON payload in table=%s row=%s", table, row_ref)
        return None


def _execute(conn: sqlite3.Connection, sql: str, params: Sequence[Any] = ()) -> None:
    with closing(conn.execute(sql, tuple(params))):
        return None


def _fetchone(conn: sqlite3.Connection, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
    with closing(conn.execute(sql, tuple(params))) as cur:
        return cur.fetchone()


def _fetchall(conn: sqlite3.Connection, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
    with closing(conn.execute(sql, tuple(params))) as cur:
        return cur.fetchall()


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

    def __enter__(self) -> ContentSpaceStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @contextmanager
    def _connect(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        with self._lock:
            # isolation_level=None when using explicit BEGIN IMMEDIATE avoids implicit DEFERRED state
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=30.0,
                isolation_level=None if immediate else "",
            )
            conn.row_factory = sqlite3.Row
            in_tx = False
            try:
                _execute(conn, "PRAGMA busy_timeout=30000;")
                _execute(conn, "PRAGMA foreign_keys=ON;")
                _execute(conn, "PRAGMA synchronous=NORMAL;")
                if immediate:
                    _execute(conn, "BEGIN IMMEDIATE;")
                    in_tx = True
                yield conn
                if immediate:
                    if in_tx:
                        _execute(conn, "COMMIT;")
                        in_tx = False
                else:
                    conn.commit()
            except Exception:
                try:
                    if immediate and in_tx:
                        _execute(conn, "ROLLBACK;")
                    else:
                        conn.rollback()
                except sqlite3.Error:
                    pass
                raise
            finally:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass

    def _init_db(self) -> None:
        with self._connect() as conn:
            _execute(conn, "PRAGMA journal_mode=WAL;")
            _execute(conn, "PRAGMA synchronous=NORMAL;")
            with closing(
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
            ):
                pass

    def close(self) -> None:
        """Checkpoint and truncate WAL frames and cleanly release all Windows SQLite file handles."""
        with self._lock:
            if not self.db_path.is_file():
                return None
            try:
                conn = sqlite3.connect(str(self.db_path), timeout=5.0)
                try:
                    _execute(conn, "PRAGMA busy_timeout=5000;")
                    _execute(conn, "PRAGMA wal_checkpoint(TRUNCATE);")
                    conn.commit()
                finally:
                    conn.close()
            except sqlite3.Error:
                pass
        return None

    # ------------------------------------------------------------------
    # 1. CanonicalContentIR CRUD
    # ------------------------------------------------------------------

    def save_content_ir(self, ir: CanonicalContentIR) -> CanonicalContentIR:
        payload = ir.model_dump_json()
        with self._connect() as conn:
            _execute(
                conn,
                """
                INSERT OR REPLACE INTO content_irs (id, created_at, updated_at, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (ir.id, ir.created_at, ir.updated_at, payload),
            )
        return ir

    def get_content_ir(self, content_id: str) -> CanonicalContentIR | None:
        with self._connect() as conn:
            row = _fetchone(
                conn,
                "SELECT id, payload_json FROM content_irs WHERE id = ?",
                (content_id,),
            )
        if row is None:
            return None
        return _safe_validate_json(
            CanonicalContentIR,
            row["payload_json"],
            table="content_irs",
            row_ref=str(row["id"]),
        )

    def list_content_irs(self, limit: int = 50) -> list[CanonicalContentIR]:
        safe_limit = max(1, int(limit))
        fetch_cap = safe_limit + 64
        with self._connect() as conn:
            rows = _fetchall(
                conn,
                """
                SELECT id, payload_json FROM content_irs
                ORDER BY updated_at DESC, rowid DESC
                LIMIT ?
                """,
                (fetch_cap,),
            )
        results: list[CanonicalContentIR] = []
        for r in rows:
            parsed = _safe_validate_json(
                CanonicalContentIR,
                r["payload_json"],
                table="content_irs",
                row_ref=str(r["id"]),
            )
            if parsed is not None:
                results.append(parsed)
                if len(results) >= safe_limit:
                    break
        return results

    # ------------------------------------------------------------------
    # 2. AdaptedArtifact CRUD
    # ------------------------------------------------------------------

    def save_artifact(self, artifact: AdaptedArtifact) -> AdaptedArtifact:
        payload = artifact.model_dump_json()
        with self._connect() as conn:
            _execute(
                conn,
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
            row = _fetchone(
                conn,
                "SELECT id, payload_json FROM artifacts WHERE id = ?",
                (artifact_id,),
            )
        if row is None:
            return None
        return _safe_validate_json(
            AdaptedArtifact,
            row["payload_json"],
            table="artifacts",
            row_ref=str(row["id"]),
        )

    def list_artifacts(
        self,
        content_id: str | None = None,
        platform: PlatformId | str | None = None,
        *,
        limit: int | None = None,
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
            SELECT id, payload_json FROM artifacts
            {where_sql}
            ORDER BY created_at DESC, rowid DESC
        """
        with self._connect() as conn:
            rows = _fetchall(conn, query, params)

        cap = max(1, int(limit)) if limit is not None else None
        results: list[AdaptedArtifact] = []
        for r in rows:
            parsed = _safe_validate_json(
                AdaptedArtifact,
                r["payload_json"],
                table="artifacts",
                row_ref=str(r["id"]),
            )
            if parsed is not None:
                results.append(parsed)
                if cap is not None and len(results) >= cap:
                    break
        return results

    # ------------------------------------------------------------------
    # 3. Comments & ReplyDrafts CRUD
    # ------------------------------------------------------------------

    def save_comment(self, comment: CommentItem) -> CommentItem:
        payload = comment.model_dump_json()
        with self._connect() as conn:
            _execute(
                conn,
                """
                INSERT OR REPLACE INTO comments (id, platform, created_at, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (comment.id, comment.platform.value, comment.created_at, payload),
            )
        return comment

    def get_comment(self, comment_id: str) -> CommentItem | None:
        with self._connect() as conn:
            row = _fetchone(
                conn,
                "SELECT id, payload_json FROM comments WHERE id = ?",
                (comment_id,),
            )
        if row is None:
            return None
        return _safe_validate_json(
            CommentItem,
            row["payload_json"],
            table="comments",
            row_ref=str(row["id"]),
        )

    def list_comments(
        self,
        platform: PlatformId | str | None = None,
        limit: int = 100,
    ) -> list[CommentItem]:
        plat = _platform_val(platform)
        safe_limit = max(1, int(limit))
        fetch_cap = safe_limit + 64
        with self._connect() as conn:
            if plat is not None:
                rows = _fetchall(
                    conn,
                    """
                    SELECT id, payload_json FROM comments
                    WHERE platform = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (plat, fetch_cap),
                )
            else:
                rows = _fetchall(
                    conn,
                    """
                    SELECT id, payload_json FROM comments
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (fetch_cap,),
                )
        results: list[CommentItem] = []
        for r in rows:
            parsed = _safe_validate_json(
                CommentItem,
                r["payload_json"],
                table="comments",
                row_ref=str(r["id"]),
            )
            if parsed is not None:
                results.append(parsed)
                if len(results) >= safe_limit:
                    break
        return results

    def save_reply_draft(self, draft: ReplyDraft) -> ReplyDraft:
        comment_payload = draft.comment.model_dump_json()
        draft_payload = draft.model_dump_json()
        with self._connect() as conn:
            _execute(
                conn,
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
            _execute(
                conn,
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
            row = _fetchone(
                conn,
                "SELECT id, payload_json FROM reply_drafts WHERE id = ?",
                (reply_id,),
            )
        if row is None:
            return None
        return _safe_validate_json(
            ReplyDraft,
            row["payload_json"],
            table="reply_drafts",
            row_ref=str(row["id"]),
        )

    def list_reply_drafts(
        self,
        status: str | None = None,
        platform: PlatformId | str | None = None,
        *,
        limit: int | None = None,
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
            SELECT id, payload_json FROM reply_drafts
            {where_sql}
            ORDER BY created_at DESC, rowid DESC
        """
        with self._connect() as conn:
            rows = _fetchall(conn, query, params)

        cap = max(1, int(limit)) if limit is not None else None
        results: list[ReplyDraft] = []
        for r in rows:
            parsed = _safe_validate_json(
                ReplyDraft,
                r["payload_json"],
                table="reply_drafts",
                row_ref=str(r["id"]),
            )
            if parsed is not None:
                results.append(parsed)
                if cap is not None and len(results) >= cap:
                    break
        return results

    def update_reply_status(
        self,
        reply_id: str,
        status: str,
        edited_reply: str | None = None,
    ) -> ReplyDraft | None:
        """Atomically update reply draft status (and optional edited reply text) under BEGIN IMMEDIATE."""
        with self._connect(immediate=True) as conn:
            row = _fetchone(
                conn,
                "SELECT id, payload_json FROM reply_drafts WHERE id = ?",
                (reply_id,),
            )
            if row is None:
                return None
            draft = _safe_validate_json(
                ReplyDraft,
                row["payload_json"],
                table="reply_drafts",
                row_ref=str(row["id"]),
            )
            if draft is None:
                return None

            draft.status = status
            if edited_reply is not None:
                draft.suggested_reply = edited_reply

            comment_payload = draft.comment.model_dump_json()
            draft_payload = draft.model_dump_json()
            _execute(
                conn,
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
            _execute(
                conn,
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

    # ------------------------------------------------------------------
    # 4. AccountMetrics CRUD
    # ------------------------------------------------------------------

    def upsert_metrics(self, metrics: AccountMetrics) -> AccountMetrics:
        payload = metrics.model_dump_json()
        with self._connect() as conn:
            _execute(
                conn,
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
            row = _fetchone(
                conn,
                "SELECT platform, payload_json FROM account_metrics WHERE platform = ?",
                (plat,),
            )
        if row is None:
            return None
        return _safe_validate_json(
            AccountMetrics,
            row["payload_json"],
            table="account_metrics",
            row_ref=str(row["platform"]),
        )

    def list_metrics(self) -> list[AccountMetrics]:
        with self._connect() as conn:
            rows = _fetchall(conn, "SELECT platform, payload_json FROM account_metrics")
        items: list[AccountMetrics] = []
        for r in rows:
            parsed = _safe_validate_json(
                AccountMetrics,
                r["payload_json"],
                table="account_metrics",
                row_ref=str(r["platform"]),
            )
            if parsed is not None:
                items.append(parsed)
        items.sort(key=lambda m: _PLATFORM_ORDER.get(m.platform.value, 999))
        return items

    # ------------------------------------------------------------------
    # 5. ModelRouteConfig CRUD
    # ------------------------------------------------------------------

    def save_routes(self, routes: list[ModelRouteConfig]) -> list[ModelRouteConfig]:
        deduped: dict[str, ModelRouteConfig] = {}
        for route in routes:
            clean_route = sanitize_route_config(route)
            plat_key = clean_route.platform.value if clean_route.platform is not None else "__global__"
            route_key = f"{clean_route.capability.value}::{plat_key}"
            deduped[route_key] = clean_route

        saved_list = list(deduped.values())
        with self._connect(immediate=True) as conn:
            _execute(conn, "DELETE FROM model_routes")
            for idx, (route_key, route) in enumerate(deduped.items()):
                _execute(
                    conn,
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
            rows = _fetchall(
                conn,
                "SELECT route_key, payload_json FROM model_routes ORDER BY sort_order ASC",
            )
        results: list[ModelRouteConfig] = []
        for r in rows:
            parsed = _safe_validate_json(
                ModelRouteConfig,
                r["payload_json"],
                table="model_routes",
                row_ref=str(r["route_key"]),
            )
            if parsed is not None:
                results.append(sanitize_route_config(parsed))
        return results

    # ------------------------------------------------------------------
    # 6. Generic Key-Value Settings & First-Run Demo Seeding
    # ------------------------------------------------------------------

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._connect() as conn:
            row = _fetchone(
                conn,
                "SELECT value_json FROM kv_settings WHERE key = ?",
                (key,),
            )
        if row is None:
            return default
        raw_val = row["value_json"]
        if not isinstance(raw_val, (str, bytes, bytearray)):
            return default
        try:
            return json.loads(raw_val)
        except (json.JSONDecodeError, TypeError, ValueError):
            return default

    def set_setting(self, key: str, value: Any) -> None:
        _reject_secret_setting(key, value)
        serialized = json.dumps(value, ensure_ascii=False)
        with self._connect() as conn:
            _execute(
                conn,
                """
                INSERT OR REPLACE INTO kv_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                """,
                (str(key).strip(), serialized, utc_now_iso()),
            )

    def seed_demo_data_if_empty(
        self,
        default_routes: list[ModelRouteConfig] | None = None,
    ) -> None:
        """Atomically seed realistic 8-platform creator metrics and default model routes on first run."""
        with self._lock:
            if not self.list_metrics():
                with self._connect(immediate=True) as conn:
                    _execute(conn, "DELETE FROM account_metrics")
                    for metric in _demo_seed_metrics():
                        _execute(
                            conn,
                            """
                            INSERT OR REPLACE INTO account_metrics (platform, updated_at, payload_json)
                            VALUES (?, ?, ?)
                            """,
                            (metric.platform.value, metric.updated_at, metric.model_dump_json()),
                        )

            if not self.list_routes():
                routes_to_seed = default_routes if default_routes is not None else default_model_routes()
                self.save_routes(routes_to_seed)
