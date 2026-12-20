"""Google Drive connector: OAuth 2.0 PKCE + Drive API v3 image listing and media download."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable

from lens_local.connectors.base import (
    ConnectorInfo,
    OAuthTokenProvider,
    default_cache_dir,
    safe_filename,
    sha256_file,
    with_query,
)
from lens_local.models import PhotoItem
from lens_local.oauth import OAuthConfig, TokenStore

API_BASE = "https://www.googleapis.com/drive/v3"

INFO = ConnectorInfo(
    name="google-drive",
    description="Google Drive via OAuth 2.0 PKCE and Drive API v3 files.list filtered to images.",
    requires_auth=True,
    auth_provider="google-drive",
    env_vars=("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET"),
)


def google_oauth_config(
    provider: str,
    scopes: list[str],
    client_id: str | None = None,
    client_secret: str | None = None,
) -> OAuthConfig:
    cid = client_id or os.environ.get("GOOGLE_CLIENT_ID", "")
    if not cid:
        raise RuntimeError("Set GOOGLE_CLIENT_ID (your Google Cloud Desktop OAuth client) before authorizing Google.")
    secret = client_secret if client_secret is not None else os.environ.get("GOOGLE_CLIENT_SECRET", "")
    return OAuthConfig(
        provider=provider,
        auth_url="https://accounts.google.com/o/oauth2/v2/auth",
        token_url="https://oauth2.googleapis.com/token",
        client_id=cid,
        scopes=scopes,
        client_secret=secret,
        extra_auth_params={"access_type": "offline", "prompt": "consent"},
    )


def google_drive_oauth_config(client_id: str | None = None, client_secret: str | None = None) -> OAuthConfig:
    return google_oauth_config(
        "google-drive",
        ["https://www.googleapis.com/auth/drive.readonly"],
        client_id,
        client_secret,
    )


class GoogleDriveConnector:
    name = "google-drive"
    requires_auth = True

    def __init__(
        self,
        folder_id: str | None = None,
        cache_dir: str | Path | None = None,
        token_store: TokenStore | None = None,
        config: OAuthConfig | None = None,
        page_size: int = 1000,
    ) -> None:
        self.folder_id = folder_id
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else default_cache_dir() / "google-drive"
        self.page_size = page_size
        self.tokens = OAuthTokenProvider(config or google_drive_oauth_config(), token_store)

    def list_files(self) -> list[dict[str, Any]]:
        query = "mimeType contains 'image/' and trashed = false"
        if self.folder_id:
            query += f" and '{self.folder_id}' in parents"
        files: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            url = with_query(
                f"{API_BASE}/files",
                {
                    "q": query,
                    "fields": "nextPageToken, files(id, name, mimeType, modifiedTime, md5Checksum, size)",
                    "pageSize": self.page_size,
                    "pageToken": page_token,
                    "spaces": "drive",
                },
            )
            page = self.tokens.authorized_json("GET", url)
            files.extend(page.get("files", []))
            page_token = page.get("nextPageToken")
            if not page_token:
                break
        return files

    def _download(self, file_id: str, dest: Path) -> None:
        url = with_query(f"{API_BASE}/files/{file_id}", {"alt": "media"})
        dest.write_bytes(self.tokens.authorized_request("GET", url))

    def list_items(self) -> Iterable[PhotoItem]:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        items: list[PhotoItem] = []
        for f in self.list_files():
            file_id = str(f["id"])
            name = str(f.get("name") or file_id)
            suffix = Path(name).suffix.lower() or ".jpg"
            dest = self.cache_dir / f"{safe_filename(file_id)}_{safe_filename(Path(name).stem)}{suffix}"
            marker = dest.with_suffix(dest.suffix + ".md5")
            md5 = str(f.get("md5Checksum") or "")
            cached_ok = dest.is_file() and (not md5 or (marker.is_file() and marker.read_text() == md5))
            if not cached_ok:
                self._download(file_id, dest)
                if md5:
                    marker.write_text(md5)
            items.append(
                PhotoItem(
                    source=self.name,
                    external_id=file_id,
                    local_path=dest,
                    display_name=name,
                    sha256=sha256_file(dest),
                    modified_at=str(f.get("modifiedTime") or ""),
                )
            )
        return items
