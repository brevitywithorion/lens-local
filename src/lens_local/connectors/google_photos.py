"""Google Photos connector: Picker API session flow plus a Google Takeout folder fallback.

Google's 2025 change: starting March 31, 2025 the Google Photos Library API no longer
allows third-party apps to read a user's full library. The photoslibrary.readonly,
photoslibrary, and photoslibrary.sharing scopes were removed for apps. Apps can now
only receive photos the user explicitly selects through the Google Photos Picker API
(scope photospicker.mediaitems.readonly). For a full-library import, export your
library with Google Takeout and point --takeout-path at the extracted folder; that
path needs no network access or OAuth at all.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Iterable

from lens_local.connectors.base import (
    ConnectorInfo,
    OAuthTokenProvider,
    default_cache_dir,
    safe_filename,
    sha256_file,
    with_query,
)
from lens_local.connectors.google_drive import google_oauth_config
from lens_local.connectors.local import LocalFolderConnector
from lens_local.models import PhotoItem
from lens_local.oauth import OAuthConfig, TokenStore

PICKER_BASE = "https://photospicker.googleapis.com/v1"
PICKER_SCOPE = "https://www.googleapis.com/auth/photospicker.mediaitems.readonly"

INFO = ConnectorInfo(
    name="google-photos",
    description="Google Photos Picker API (user-selected photos) or a Google Takeout folder fallback for full-library imports.",
    requires_auth=True,
    auth_provider="google-photos",
    env_vars=("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET"),
)


def google_photos_oauth_config(client_id: str | None = None, client_secret: str | None = None) -> OAuthConfig:
    return google_oauth_config("google-photos", [PICKER_SCOPE], client_id, client_secret)


def _parse_interval(value: Any, default: float = 3.0) -> float:
    if value is None:
        return default
    text = str(value)
    if text.endswith("s"):
        text = text[:-1]
    try:
        return max(0.0, float(text))
    except ValueError:
        return default


class GooglePhotosConnector:
    name = "google-photos"
    requires_auth = True

    def __init__(
        self,
        takeout_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        token_store: TokenStore | None = None,
        config: OAuthConfig | None = None,
        on_picker_url: Callable[[str], None] | None = None,
        max_polls: int = 200,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.takeout_path = Path(takeout_path).expanduser() if takeout_path else None
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else default_cache_dir() / "google-photos"
        self.on_picker_url = on_picker_url
        self.max_polls = max_polls
        self.sleep = sleep
        self._config = config
        self._token_store = token_store
        self._tokens: OAuthTokenProvider | None = None

    @property
    def tokens(self) -> OAuthTokenProvider:
        if self._tokens is None:
            self._tokens = OAuthTokenProvider(self._config or google_photos_oauth_config(), self._token_store)
        return self._tokens

    def create_session(self) -> dict[str, Any]:
        return self.tokens.authorized_json("POST", f"{PICKER_BASE}/sessions", {})

    def get_session(self, session_id: str) -> dict[str, Any]:
        return self.tokens.authorized_json("GET", f"{PICKER_BASE}/sessions/{session_id}")

    def wait_for_selection(self, session: dict[str, Any]) -> dict[str, Any]:
        polls = 0
        while not session.get("mediaItemsSet"):
            if polls >= self.max_polls:
                raise TimeoutError("Timed out waiting for photo selection in Google Photos Picker.")
            interval = _parse_interval((session.get("pollingConfig") or {}).get("pollInterval"))
            self.sleep(interval)
            session = self.get_session(str(session["id"]))
            polls += 1
        return session

    def list_media_items(self, session_id: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            url = with_query(
                f"{PICKER_BASE}/mediaItems",
                {"sessionId": session_id, "pageSize": 100, "pageToken": page_token},
            )
            page = self.tokens.authorized_json("GET", url)
            items.extend(page.get("mediaItems", []))
            page_token = page.get("nextPageToken")
            if not page_token:
                break
        return items

    def delete_session(self, session_id: str) -> None:
        try:
            self.tokens.authorized_request("DELETE", f"{PICKER_BASE}/sessions/{session_id}")
        except Exception:
            pass

    def _download(self, media_item: dict[str, Any], dest: Path) -> None:
        media_file = media_item.get("mediaFile") or {}
        base_url = media_file.get("baseUrl")
        if not base_url:
            raise RuntimeError(f"Picker media item {media_item.get('id')} has no baseUrl.")
        dest.write_bytes(self.tokens.authorized_request("GET", f"{base_url}=d"))

    def _list_picker_items(self) -> list[PhotoItem]:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        session = self.create_session()
        session_id = str(session["id"])
        picker_uri = str(session.get("pickerUri", ""))
        if self.on_picker_url and picker_uri:
            self.on_picker_url(picker_uri)
        try:
            self.wait_for_selection(session)
            media_items = self.list_media_items(session_id)
        finally:
            self.delete_session(session_id)

        items: list[PhotoItem] = []
        for m in media_items:
            if str(m.get("type", "PHOTO")).upper() != "PHOTO":
                continue
            media_id = str(m.get("id"))
            media_file = m.get("mediaFile") or {}
            filename = str(media_file.get("filename") or f"{media_id}.jpg")
            suffix = Path(filename).suffix.lower() or ".jpg"
            dest = self.cache_dir / f"{safe_filename(media_id)}_{safe_filename(Path(filename).stem)}{suffix}"
            if not dest.is_file():
                self._download(m, dest)
            items.append(
                PhotoItem(
                    source=self.name,
                    external_id=media_id,
                    local_path=dest,
                    display_name=filename,
                    sha256=sha256_file(dest),
                    modified_at=str(m.get("createTime") or ""),
                )
            )
        return items

    def list_items(self) -> Iterable[PhotoItem]:
        if self.takeout_path is not None:
            inner = LocalFolderConnector(self.takeout_path, source_name=self.name)
            return list(inner.list_items())
        return self._list_picker_items()
