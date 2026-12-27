"""Runtime configuration and zero-leak secret lookup for Content Space.

Loads non-secret operational settings and resolves API credentials strictly at runtime:
1. Explicit/process environment variables first (`os.environ`)
2. Workspace `.env` file (`<workspace>/.env`) if present (loaded on-demand, never cached in public state)
3. For `GEMINI_API_KEY` ONLY, falls back at runtime to the user's local Antigravity
   scratch `.env` (`C:\\Users\\a1526\\.gemini\\antigravity\\scratch\\.env`) via `dotenv_values`.

SECURITY INVARIANT:
Raw secret values are never stored on public attributes, never retained in pickleable state,
never logged or printed, and never included in `__repr__`, `__str__`, or `to_public_dict()`.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

DEFAULT_GLOBAL_GEMINI_ENV_PATH = Path(r"C:\Users\a1526\.gemini\antigravity\scratch\.env")

_KNOWN_SECRET_ENV_NAMES: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "DEEPSEEK_API_KEY",
    "YOUTUBE_ACCESS_TOKEN",
    "YOUTUBE_API_KEY",
    "X_BEARER_TOKEN",
    "X_ACCESS_TOKEN",
    "X_API_KEY",
    "WECHAT_MP_APP_SECRET",
    "WECHAT_MP_ACCESS_TOKEN",
)

_RE_GEMINI_KEY = re.compile(r"AIza[0-9A-Za-z\-_]{16,}")
_RE_SK_KEY = re.compile(r"\bsk-[A-Za-z0-9\-_]{16,}\b")
_RE_BEARER = re.compile(r"(?i)\b(Bearer\s+)[^\s\"',;]+")
_RE_URL_QUERY_SECRET = re.compile(
    r"(?i)([?&](?:api_?key|key|access_token|token|secret|client_secret)=)[^&\s\"']+"
)
_RE_URL_USERINFO = re.compile(r"(?i)(https?://[^/\s:@]+:)[^@\s/]+(@)")


def _clean_env_value(raw: str | None) -> str | None:
    """Strip surrounding whitespace and matching outer quotes; return None if blank."""
    if raw is None:
        return None
    stripped = raw.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in ("'", '"'):
        stripped = stripped[1:-1].strip()
    return stripped if stripped else None


def _safe_dotenv_values(path: Path) -> dict[str, str | None]:
    """Read a `.env` file safely across UTF-8, UTF-8-BOM, and Windows PowerShell UTF-16 encodings."""
    if not path.is_file():
        return {}
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            return dict(dotenv_values(path, encoding=encoding))
        except UnicodeDecodeError:
            continue
        except OSError:
            return {}
    return {}


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub known API key patterns, bearer tokens, URL query secrets, and runtime secret literals."""
    if not text:
        return text
    redacted = str(text)
    # Replace longest explicit secret values first so partial prefixes don't leave tails behind
    candidates = sorted(
        {s for s in extra_secrets if isinstance(s, str) and len(s) >= 6},
        key=len,
        reverse=True,
    )
    for secret_val in candidates:
        if secret_val in redacted:
            redacted = redacted.replace(secret_val, "[REDACTED_SECRET]")

    redacted = _RE_GEMINI_KEY.sub("[REDACTED_GEMINI_KEY]", redacted)
    redacted = _RE_SK_KEY.sub("[REDACTED_API_KEY]", redacted)
    redacted = _RE_BEARER.sub(r"\1[REDACTED_TOKEN]", redacted)
    redacted = _RE_URL_QUERY_SECRET.sub(r"\1[REDACTED]", redacted)
    redacted = _RE_URL_USERINFO.sub(r"\1[REDACTED]\2", redacted)
    return redacted


class _SecretResolver:
    """Opaque callable wrapper so even `vars(settings)` never exposes secret dictionaries."""

    __slots__ = ("_fn",)

    def __init__(self, fn: Callable[[str], str | None]) -> None:
        self._fn = fn

    def get(self, name: str) -> str | None:
        return self._fn(name)

    def __repr__(self) -> str:
        return "<_SecretResolver masked=True>"

    def __str__(self) -> str:
        return "<_SecretResolver masked=True>"

    def __getstate__(self) -> Any:
        raise TypeError("_SecretResolver cannot be pickled for secret-isolation safety")

    def __reduce__(self) -> Any:
        raise TypeError("_SecretResolver cannot be pickled for secret-isolation safety")

    def __copy__(self) -> _SecretResolver:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> _SecretResolver:
        return self


class RuntimeSettings:
    """Runtime configuration with strict secret isolation and auto-created local directories."""

    def __init__(
        self,
        *,
        data_dir: Path | str | None = None,
        workspace_dir: Path | str | None = None,
        environ: Mapping[str, str] | None = None,
        global_gemini_env_path: Path | str | None = DEFAULT_GLOBAL_GEMINI_ENV_PATH,
        max_auto_cost_usd: float | None = None,
        web_host: str | None = None,
        web_port: int | None = None,
    ) -> None:
        env_source: Mapping[str, str] = environ if environ is not None else os.environ
        base_workspace = Path(workspace_dir).resolve() if workspace_dir is not None else Path.cwd().resolve()
        workspace_env_file = base_workspace / ".env"
        global_env_path = Path(global_gemini_env_path) if global_gemini_env_path is not None else None

        # Read non-secret operational keys once at startup without retaining secret values
        init_dotenv = _safe_dotenv_values(workspace_env_file)

        def _lookup_cfg(name: str, default: str) -> str:
            from_env = _clean_env_value(env_source.get(name))
            if from_env is not None:
                return from_env
            from_ws = _clean_env_value(init_dotenv.get(name))
            if from_ws is not None:
                return from_ws
            return default

        def _lookup_secret(name: str) -> str | None:
            key = name.strip()
            if not key:
                return None
            val = _clean_env_value(env_source.get(key))
            if val is not None:
                return val
            ws_vals = _safe_dotenv_values(workspace_env_file)
            val = _clean_env_value(ws_vals.get(key))
            if val is not None:
                return val
            # Fallback ONLY for GEMINI_API_KEY to local scratch .env at runtime
            if key == "GEMINI_API_KEY" and global_env_path is not None:
                global_vals = _safe_dotenv_values(global_env_path)
                return _clean_env_value(global_vals.get("GEMINI_API_KEY"))
            return None

        self._secrets = _SecretResolver(_lookup_secret)
        self.workspace_dir: Path = base_workspace

        if data_dir is not None:
            raw_data_path = Path(data_dir)
        else:
            raw_data_path = Path(_lookup_cfg("CONTENT_SPACE_DATA_DIR", ".plugin_data"))

        if not raw_data_path.is_absolute():
            resolved_data_dir = (base_workspace / raw_data_path).resolve()
        else:
            resolved_data_dir = raw_data_path.resolve()

        self.data_dir: Path = resolved_data_dir
        self.exports_dir: Path = self.data_dir / "exports"
        self.media_dir: Path = self.data_dir / "media"

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.media_dir.mkdir(parents=True, exist_ok=True)

        if max_auto_cost_usd is not None:
            parsed_cost = float(max_auto_cost_usd)
            if not math.isfinite(parsed_cost) or parsed_cost < 0.0:
                raise ValueError("max_auto_cost_usd must be a finite non-negative number")
            self.max_auto_cost_usd: float = parsed_cost
        else:
            try:
                candidate_cost = float(_lookup_cfg("CONTENT_SPACE_MAX_AUTO_COST_USD", "0.20"))
                self.max_auto_cost_usd = (
                    candidate_cost if (math.isfinite(candidate_cost) and candidate_cost >= 0.0) else 0.20
                )
            except ValueError:
                self.max_auto_cost_usd = 0.20

        self.web_host: str = web_host if web_host is not None else _lookup_cfg("CONTENT_SPACE_WEB_HOST", "127.0.0.1")

        if web_port is not None:
            parsed_port = int(web_port)
            if not (1 <= parsed_port <= 65535):
                raise ValueError("web_port must be between 1 and 65535")
            self.web_port: int = parsed_port
        else:
            try:
                candidate_port = int(_lookup_cfg("CONTENT_SPACE_WEB_PORT", "8765"))
                self.web_port = candidate_port if (1 <= candidate_port <= 65535) else 8765
            except ValueError:
                self.web_port = 8765

        self.openai_base_url: str = self.redact_text(
            _lookup_cfg("OPENAI_BASE_URL", "https://api.openai.com/v1")
        )
        self.deepseek_base_url: str = self.redact_text(
            _lookup_cfg("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        )

    @property
    def db_path(self) -> Path:
        """Default SQLite database path inside `data_dir`."""
        return self.data_dir / "content_space.db"

    def get_secret(self, name: str) -> str | None:
        """Internal runtime-only lookup for an API credential. Never log or serialize the return value."""
        if not isinstance(name, str):
            return None
        return self._secrets.get(name)

    def has_secret(self, name: str) -> bool:
        """Return True if a non-empty credential is available for `name`."""
        return self.get_secret(name) is not None

    def redact_text(self, text: str) -> str:
        """Scrub any active configured credentials and common token patterns from `text`."""
        if not text:
            return text
        active_secrets: list[str] = []
        for secret_name in _KNOWN_SECRET_ENV_NAMES:
            val = self.get_secret(secret_name)
            if val:
                active_secrets.append(val)
        return redact_secrets(text, active_secrets)

    def provider_status(self) -> dict[str, bool]:
        """Return boolean availability flags ONLY for supported AI and platform API providers."""
        return {
            "gemini": self.has_secret("GEMINI_API_KEY"),
            "openai": self.has_secret("OPENAI_API_KEY"),
            "anthropic": self.has_secret("ANTHROPIC_API_KEY"),
            "deepseek": self.has_secret("DEEPSEEK_API_KEY"),
            "youtube_api": self.has_secret("YOUTUBE_ACCESS_TOKEN") or self.has_secret("YOUTUBE_API_KEY"),
            "x_api": (
                self.has_secret("X_BEARER_TOKEN")
                or self.has_secret("X_ACCESS_TOKEN")
                or self.has_secret("X_API_KEY")
            ),
            "wechat_mp_api": (
                (self.has_secret("WECHAT_MP_APP_ID") and self.has_secret("WECHAT_MP_APP_SECRET"))
                or self.has_secret("WECHAT_MP_ACCESS_TOKEN")
            ),
        }

    def to_public_dict(self) -> dict[str, Any]:
        """Safe dictionary representation containing zero secrets."""
        return {
            "data_dir": str(self.data_dir),
            "exports_dir": str(self.exports_dir),
            "media_dir": str(self.media_dir),
            "max_auto_cost_usd": self.max_auto_cost_usd,
            "web_host": self.web_host,
            "web_port": self.web_port,
            "openai_base_url": self.redact_text(self.openai_base_url),
            "deepseek_base_url": self.redact_text(self.deepseek_base_url),
            "providers": self.provider_status(),
        }

    def __getstate__(self) -> Any:
        raise TypeError("RuntimeSettings cannot be pickled for secret-isolation safety")

    def __reduce__(self) -> Any:
        raise TypeError("RuntimeSettings cannot be pickled for secret-isolation safety")

    def __copy__(self) -> RuntimeSettings:
        cls = self.__class__
        clone = cls.__new__(cls)
        clone.__dict__.update(self.__dict__)
        return clone

    def __deepcopy__(self, memo: dict[int, Any]) -> RuntimeSettings:
        return self.__copy__()

    def __repr__(self) -> str:
        return (
            f"RuntimeSettings(data_dir={str(self.data_dir)!r}, "
            f"max_auto_cost_usd={self.max_auto_cost_usd!r}, "
            f"web_host={self.web_host!r}, web_port={self.web_port!r}, "
            f"providers={self.provider_status()!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()
