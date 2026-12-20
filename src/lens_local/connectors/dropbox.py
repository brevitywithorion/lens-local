"""Dropbox connector: OAuth 2.0 PKCE + Dropbox API v2, caching thumbnails locally."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

from lens_local.connectors.base import (
    ConnectorInfo,
    OAuthTokenProvider,
    default_cache_dir,
    is_image_name,
    safe_filename,
    sha256_file,
)
from lens_local.models import PhotoItem
from lens_local.oauth import OAuthConfig, TokenStore

API_BASE = "https://api.dropboxapi.com/2"
CONTENT_BASE = "https://content.dropboxapi.com/2"

INFO = ConnectorInfo(
    name="dropbox",
    description="Dropbox via OAuth 2.0 PKCE and Dropbox API v2 (list_folder, thumbnails, download).",
    requires_auth=True,
    auth_provider="dropbox",
    env_vars=("DROPBOX_CLIENT_ID",),
)


def dropbox_oauth_config(client_id: str | None = None) -> OAuthConfig:
    cid = client_id or os.environ.get("DROPBOX_CLIENT_ID", "")
    if not cid:
        raise RuntimeError("Set DROPBOX_CLIENT_ID (your Dropbox app key) before authorizing Dropbox.")
    return OAuthConfig(
        provider="dropbox",
        auth_url="https://www.dropbox.com/oauth2/authorize",
        token_url="https://api.dropboxapi.com/oauth2/token",
        client_id=cid,
        scopes=["files.metadata.read", "files.content.read"],
        extra_auth_params={"token_access_type": "offline"},
    )


class DropboxConnector:
    name = "dropbox"
    requires_auth = True

    def __init__(
        self,
        path: str = "",
        cache_dir: str | Path | None = None,
        token_store: TokenStore | None = None,
        client_id: str | None = None,
        prefer_thumbnails: bool = True,
        config: OAuthConfig | None = None,
    ) -> None:
        self.path = path or ""
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else default_cache_dir() / "dropbox"
        self.prefer_thumbnails = prefer_thumbnails
        self.tokens = OAuthTokenProvider(config or dropbox_oauth_config(client_id), token_store)

    def list_entries(self) -> list[dict[str, Any]]:
        """List all files recursively, following list_folder/continue cursors."""
        entries: list[dict[str, Any]] = []
        page = self.tokens.authorized_json(
            "POST",
            f"{API_BASE}/files/list_folder",
            {"path": self.path, "recursive": True, "limit": 2000},
        )
        entries.extend(page.get("entries", []))
        while page.get("has_more"):
            page = self.tokens.authorized_json(
                "POST",
                f"{API_BASE}/files/list_folder/continue",
                {"cursor": page["cursor"]},
            )
            entries.extend(page.get("entries", []))
        return [e for e in entries if e.get(".tag", "file") == "file" and is_image_name(e.get("name", ""))]

    def _download(self, entry: dict[str, Any], dest: Path) -> None:
        target = entry.get("path_display") or entry.get("path_lower") or entry["id"]
        if self.prefer_thumbnails:
            arg = json.dumps({"resource": {".tag": "path", "path": target}, "format": "jpeg", "size": "w640h480"})
            try:
                data = self.tokens.authorized_request(
                    "POST",
                    f"{CONTENT_BASE}/files/get_thumbnail_v2",
                    {"Dropbox-API-Arg": arg},
                )
                dest.write_bytes(data)
                return
            except Exception:
                pass
        data = self.tokens.authorized_request(
            "POST",
            f"{CONTENT_BASE}/files/download",
            {"Dropbox-API-Arg": json.dumps({"path": target})},
        )
        dest.write_bytes(data)

    def list_items(self) -> Iterable[PhotoItem]:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        items: list[PhotoItem] = []
        for entry in self.list_entries():
            ext_id = str(entry.get("id") or entry.get("path_lower"))
            name = str(entry.get("name", "photo"))
            suffix = ".jpg" if self.prefer_thumbnails else Path(name).suffix.lower()
            key = hashlib.sha256(ext_id.encode("utf-8")).hexdigest()[:16]
            dest = self.cache_dir / f"{key}_{safe_filename(Path(name).stem)}{suffix}"
            rev = str(entry.get("rev", ""))
            marker = dest.with_suffix(dest.suffix + ".rev")
            cached_ok = dest.is_file() and (not rev or (marker.is_file() and marker.read_text() == rev))
            if not cached_ok:
                self._download(entry, dest)
                if rev:
                    marker.write_text(rev)
            items.append(
                PhotoItem(
                    source=self.name,
                    external_id=ext_id,
                    local_path=dest,
                    display_name=str(entry.get("path_display") or name),
                    sha256=sha256_file(dest),
                    modified_at=str(entry.get("client_modified") or entry.get("server_modified") or ""),
                )
            )
        return items
