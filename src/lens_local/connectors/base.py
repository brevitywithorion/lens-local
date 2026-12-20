"""SourceConnector protocol and shared helpers for pluggable photo sources."""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Protocol, runtime_checkable

from lens_local.models import IMAGE_EXTENSIONS, PhotoItem
from lens_local.oauth import OAuthConfig, TokenStore, refresh_access_token

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "lens-local"


@runtime_checkable
class SourceConnector(Protocol):
    """A pluggable photo source that yields local PhotoItem records for indexing."""

    name: str
    requires_auth: bool

    def list_items(self) -> Iterable[PhotoItem]:
        ...


@dataclass(frozen=True)
class ConnectorInfo:
    name: str
    description: str
    requires_auth: bool
    auth_provider: str | None = None
    env_vars: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "requires_auth": self.requires_auth,
            "auth_provider": self.auth_provider,
            "env_vars": list(self.env_vars),
        }


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, reading it in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_image_name(name: str) -> bool:
    return Path(name).suffix.lower() in IMAGE_EXTENSIONS


def mtime_iso(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
    except OSError:
        return ""


def scan_images(root: Path, skip_hidden: bool = True) -> Iterator[Path]:
    """Yield image files under root recursively, skipping hidden files and directories."""
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        if skip_hidden:
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        dirnames.sort()
        for filename in sorted(filenames):
            if skip_hidden and filename.startswith("."):
                continue
            if is_image_name(filename):
                yield Path(dirpath) / filename


def safe_filename(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)
    return cleaned or "photo"


def default_cache_dir() -> Path:
    return Path(os.environ.get("LENS_LOCAL_CACHE_DIR", str(DEFAULT_CACHE_DIR))).expanduser()


class HttpError(RuntimeError):
    def __init__(self, status: int, url: str, body: str) -> None:
        super().__init__(f"HTTP {status} from {url}: {body[:300]}")
        self.status = status
        self.url = url
        self.body = body


def http_request(
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout_sec: int = 60,
) -> bytes:
    """Minimal stdlib HTTP helper; tests monkeypatch this single seam."""
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        raise HttpError(exc.code, url, body) from exc


def with_query(url: str, params: dict[str, Any]) -> str:
    clean = {k: v for k, v in params.items() if v is not None}
    return f"{url}?{urllib.parse.urlencode(clean)}" if clean else url


class OAuthTokenProvider:
    """Loads a provider token from the local TokenStore and refreshes it when expired."""

    def __init__(
        self,
        config: OAuthConfig,
        token_store: TokenStore | None = None,
        expiry_skew_sec: int = 60,
    ) -> None:
        self.config = config
        self.token_store = token_store or TokenStore()
        self.expiry_skew_sec = expiry_skew_sec
        self._tokens: dict[str, Any] | None = None

    def _load(self) -> dict[str, Any]:
        if self._tokens is None:
            tokens = self.token_store.get(self.config.provider)
            if not tokens or not tokens.get("access_token"):
                raise RuntimeError(
                    f"Not authorized for '{self.config.provider}'. "
                    f"Run `lens-local auth {self.config.provider}` first."
                )
            self._tokens = dict(tokens)
        return self._tokens

    def _is_expired(self, tokens: dict[str, Any]) -> bool:
        expires_at = tokens.get("expires_at")
        if expires_at is None:
            return False
        return time.time() >= float(expires_at) - self.expiry_skew_sec

    def refresh(self) -> str:
        tokens = self._load()
        refresh_token = tokens.get("refresh_token")
        if not refresh_token:
            raise RuntimeError(
                f"Access token for '{self.config.provider}' expired and no refresh token is stored. "
                f"Run `lens-local auth {self.config.provider}` again."
            )
        new_tokens = refresh_access_token(self.config, refresh_token)
        merged = dict(tokens)
        merged.update(new_tokens)
        if not merged.get("refresh_token"):
            merged["refresh_token"] = refresh_token
        self.token_store.save(self.config.provider, merged)
        self._tokens = merged
        return str(merged["access_token"])

    def access_token(self) -> str:
        tokens = self._load()
        if self._is_expired(tokens):
            return self.refresh()
        return str(tokens["access_token"])

    def authorized_request(
        self,
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
    ) -> bytes:
        """Perform a request with a Bearer token, refreshing once on HTTP 401."""
        hdrs = dict(headers or {})
        hdrs["Authorization"] = f"Bearer {self.access_token()}"
        try:
            return http_request(method, url, hdrs, data)
        except HttpError as exc:
            if exc.status != 401:
                raise
            hdrs["Authorization"] = f"Bearer {self.refresh()}"
            return http_request(method, url, hdrs, data)

    def authorized_json(
        self,
        method: str,
        url: str,
        payload: Any = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        hdrs = dict(headers or {})
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        raw = self.authorized_request(method, url, hdrs, data)
        return json.loads(raw.decode("utf-8")) if raw else {}
