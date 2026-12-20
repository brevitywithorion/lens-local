"""Mocked HTTP API contract tests for Dropbox, Google Drive, and Google Photos."""

from __future__ import annotations

import io
import json
import time
import urllib.parse
from pathlib import Path

import pytest
from PIL import Image

from lens_local.connectors import base
from lens_local.connectors.base import HttpError, OAuthTokenProvider
from lens_local.connectors.dropbox import DropboxConnector, dropbox_oauth_config
from lens_local.connectors.google_drive import GoogleDriveConnector, google_drive_oauth_config
from lens_local.connectors.google_photos import GooglePhotosConnector, google_photos_oauth_config
from lens_local.oauth import TokenStore

SAMPLES = Path(__file__).resolve().parent.parent / "sample_photos"


def _png_bytes(color=(200, 30, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def creds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DROPBOX_CLIENT_ID", "dbx-test-client")
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "google-test-client")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "google-test-secret")


def _store(tmp_path: Path, provider: str, expired: bool = False) -> TokenStore:
    store = TokenStore(tmp_path / "tokens.json")
    store.save(
        provider,
        {
            "access_token": "old-token" if expired else "valid-token",
            "refresh_token": "refresh-token",
            "expires_at": int(time.time()) - 10 if expired else int(time.time()) + 3600,
        },
    )
    return store


class FakeHttp:
    """Routes mocked requests by (method, url prefix) and records calls."""

    def __init__(self) -> None:
        self.routes: list[tuple[str, str, object]] = []
        self.calls: list[dict] = []

    def add(self, method: str, prefix: str, responder) -> None:
        self.routes.append((method, prefix, responder))

    def __call__(self, method, url, headers=None, data=None, timeout_sec=60):
        self.calls.append({"method": method, "url": url, "headers": dict(headers or {}), "data": data})
        for m, prefix, responder in self.routes:
            if m == method and url.startswith(prefix):
                result = responder(url, headers or {}, data) if callable(responder) else responder
                if isinstance(result, Exception):
                    raise result
                if isinstance(result, (dict, list)):
                    return json.dumps(result).encode()
                return result
        raise AssertionError(f"Unexpected request {method} {url}")


@pytest.fixture()
def http(monkeypatch: pytest.MonkeyPatch) -> FakeHttp:
    fake = FakeHttp()
    monkeypatch.setattr(base, "http_request", fake)
    return fake


def _body(call: dict) -> dict:
    return json.loads(call["data"].decode()) if call["data"] else {}


# Dropbox -----------------------------------------------------------------------


def test_dropbox_pagination_and_thumbnail_download(tmp_path: Path, http: FakeHttp) -> None:
    def list_folder(url, headers, data):
        assert _body({"data": data})["recursive"] is True
        return {
            "entries": [
                {".tag": "file", "id": "id:1", "name": "sunset_ocean.png", "path_display": "/Photos/sunset_ocean.png", "rev": "r1"},
                {".tag": "folder", "id": "id:f", "name": "Trips", "path_display": "/Photos/Trips"},
                {".tag": "file", "id": "id:doc", "name": "readme.txt", "path_display": "/readme.txt"},
            ],
            "cursor": "cursor-1",
            "has_more": True,
        }

    http.add("POST", "https://api.dropboxapi.com/2/files/list_folder/continue", {
        "entries": [{".tag": "file", "id": "id:2", "name": "yellow_school_bus.JPG", "path_display": "/Photos/Trips/yellow_school_bus.JPG", "rev": "r2"}],
        "cursor": "cursor-2",
        "has_more": False,
    })
    http.add("POST", "https://api.dropboxapi.com/2/files/list_folder", list_folder)
    http.add("POST", "https://content.dropboxapi.com/2/files/get_thumbnail_v2", _png_bytes())

    conn = DropboxConnector(cache_dir=tmp_path / "cache", token_store=_store(tmp_path, "dropbox"))
    items = list(conn.list_items())
    assert [i.external_id for i in items] == ["id:1", "id:2"]
    assert all(i.source == "dropbox" and i.local_path.is_file() for i in items)
    assert http.calls[0]["headers"]["Authorization"] == "Bearer valid-token"
    cont = [c for c in http.calls if c["url"].endswith("/continue")]
    assert _body(cont[0]) == {"cursor": "cursor-1"}
    thumbs = [c for c in http.calls if "get_thumbnail_v2" in c["url"]]
    assert len(thumbs) == 2
    assert json.loads(thumbs[0]["headers"]["Dropbox-API-Arg"])["resource"]["path"] == "/Photos/sunset_ocean.png"

    # Second listing reuses cached thumbnails (no new downloads).
    list(conn.list_items())
    assert len([c for c in http.calls if "get_thumbnail_v2" in c["url"]]) == 2


def test_dropbox_falls_back_to_download(tmp_path: Path, http: FakeHttp) -> None:
    http.add("POST", "https://api.dropboxapi.com/2/files/list_folder", {
        "entries": [{".tag": "file", "id": "id:9", "name": "a.heic.png", "path_display": "/a.png"}],
        "has_more": False,
    })
    http.add("POST", "https://content.dropboxapi.com/2/files/get_thumbnail_v2", HttpError(409, "thumb", "unsupported"))
    http.add("POST", "https://content.dropboxapi.com/2/files/download", _png_bytes())
    items = list(DropboxConnector(cache_dir=tmp_path / "c", token_store=_store(tmp_path, "dropbox")).list_items())
    assert len(items) == 1
    assert any(c["url"].endswith("/files/download") for c in http.calls)


def test_dropbox_refreshes_expired_token(tmp_path: Path, http: FakeHttp, monkeypatch: pytest.MonkeyPatch) -> None:
    refreshed: list[str] = []

    def fake_refresh(config, refresh_token, timeout_sec=30):
        refreshed.append(refresh_token)
        return {"access_token": "new-token", "expires_in": 14400, "expires_at": int(time.time()) + 14400}

    monkeypatch.setattr(base, "refresh_access_token", fake_refresh)
    http.add("POST", "https://api.dropboxapi.com/2/files/list_folder", {"entries": [], "has_more": False})
    store = _store(tmp_path, "dropbox", expired=True)
    assert list(DropboxConnector(cache_dir=tmp_path / "c", token_store=store).list_items()) == []
    assert refreshed == ["refresh-token"]
    assert http.calls[0]["headers"]["Authorization"] == "Bearer new-token"
    saved = store.get("dropbox")
    assert saved["access_token"] == "new-token"
    assert saved["refresh_token"] == "refresh-token"


def test_refresh_on_401(tmp_path: Path, http: FakeHttp, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(base, "refresh_access_token", lambda c, r, timeout_sec=30: {"access_token": "after-401", "expires_in": 99})
    state = {"n": 0}

    def flaky(url, headers, data):
        state["n"] += 1
        if state["n"] == 1:
            return HttpError(401, url, "expired_access_token")
        assert headers["Authorization"] == "Bearer after-401"
        return {"entries": [], "has_more": False}

    http.add("POST", "https://api.dropboxapi.com/2/files/list_folder", flaky)
    conn = DropboxConnector(cache_dir=tmp_path / "c", token_store=_store(tmp_path, "dropbox"))
    assert list(conn.list_items()) == []
    assert state["n"] == 2


def test_missing_token_gives_clear_error(tmp_path: Path) -> None:
    conn = DropboxConnector(cache_dir=tmp_path / "c", token_store=TokenStore(tmp_path / "empty.json"))
    with pytest.raises(RuntimeError, match="lens-local auth dropbox"):
        list(conn.list_items())


def test_dropbox_oauth_config(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = dropbox_oauth_config()
    assert cfg.client_id == "dbx-test-client"
    assert cfg.client_secret == ""
    monkeypatch.delenv("DROPBOX_CLIENT_ID")
    with pytest.raises(RuntimeError):
        dropbox_oauth_config()


# Google Drive ------------------------------------------------------------------


def test_google_drive_pagination_and_download(tmp_path: Path, http: FakeHttp) -> None:
    def files_list(url, headers, data):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        assert "mimeType contains 'image/'" in q["q"][0]
        if q.get("pageToken") == ["page-2"]:
            return {"files": [{"id": "d2", "name": "paper_receipt.png", "mimeType": "image/png", "md5Checksum": "m2"}]}
        return {
            "files": [{"id": "d1", "name": "sunset_ocean.png", "mimeType": "image/png", "md5Checksum": "m1", "modifiedTime": "2026-01-01T00:00:00Z"}],
            "nextPageToken": "page-2",
        }

    def media(url, headers, data):
        assert "alt=media" in url
        return _png_bytes((10, 20, 200))

    http.add("GET", "https://www.googleapis.com/drive/v3/files?", files_list)
    http.add("GET", "https://www.googleapis.com/drive/v3/files/d", media)
    conn = GoogleDriveConnector(cache_dir=tmp_path / "gd", token_store=_store(tmp_path, "google-drive"))
    items = list(conn.list_items())
    assert [i.external_id for i in items] == ["d1", "d2"]
    assert [i.display_name for i in items] == ["sunset_ocean.png", "paper_receipt.png"]
    assert all(i.source == "google-drive" and i.local_path.is_file() for i in items)
    list_calls = [c for c in http.calls if c["url"].startswith("https://www.googleapis.com/drive/v3/files?")]
    assert len(list_calls) == 2
    assert len([c for c in http.calls if "alt=media" in c["url"]]) == 2
    cfg = google_drive_oauth_config()
    assert cfg.scopes == ["https://www.googleapis.com/auth/drive.readonly"]
    assert cfg.client_secret == "google-test-secret"


def test_google_drive_folder_filter(tmp_path: Path, http: FakeHttp) -> None:
    seen: list[str] = []

    def files_list(url, headers, data):
        seen.append(urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["q"][0])
        return {"files": []}

    http.add("GET", "https://www.googleapis.com/drive/v3/files?", files_list)
    list(GoogleDriveConnector(folder_id="FOLDER1", cache_dir=tmp_path, token_store=_store(tmp_path, "google-drive")).list_items())
    assert "'FOLDER1' in parents" in seen[0]


# Google Photos -----------------------------------------------------------------


def test_google_photos_picker_session_flow(tmp_path: Path, http: FakeHttp) -> None:
    polls = {"n": 0}
    shown: list[str] = []

    def get_session(url, headers, data):
        polls["n"] += 1
        return {"id": "sess1", "mediaItemsSet": polls["n"] >= 2, "pollingConfig": {"pollInterval": "0s"}}

    def media_items(url, headers, data):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        assert q["sessionId"] == ["sess1"]
        if q.get("pageToken") == ["p2"]:
            return {"mediaItems": [
                {"id": "m2", "type": "PHOTO", "mediaFile": {"baseUrl": "https://lh3.googleusercontent.com/p/two", "filename": "blue_coffee_mug.png"}},
                {"id": "v1", "type": "VIDEO", "mediaFile": {"baseUrl": "https://lh3.googleusercontent.com/p/vid", "filename": "clip.mp4"}},
            ]}
        return {
            "mediaItems": [{"id": "m1", "type": "PHOTO", "createTime": "2026-05-01T10:00:00Z", "mediaFile": {"baseUrl": "https://lh3.googleusercontent.com/p/one", "filename": "sunset_ocean.png"}}],
            "nextPageToken": "p2",
        }

    http.add("POST", "https://photospicker.googleapis.com/v1/sessions", {"id": "sess1", "pickerUri": "https://photos.google.com/picker/sess1", "mediaItemsSet": False, "pollingConfig": {"pollInterval": "0s"}})
    http.add("GET", "https://photospicker.googleapis.com/v1/sessions/sess1", get_session)
    http.add("GET", "https://photospicker.googleapis.com/v1/mediaItems?", media_items)
    http.add("GET", "https://lh3.googleusercontent.com/p/", _png_bytes((5, 5, 5)))
    http.add("DELETE", "https://photospicker.googleapis.com/v1/sessions/sess1", b"")

    conn = GooglePhotosConnector(
        cache_dir=tmp_path / "gp",
        token_store=_store(tmp_path, "google-photos"),
        on_picker_url=shown.append,
        sleep=lambda s: None,
    )
    items = list(conn.list_items())
    assert shown == ["https://photos.google.com/picker/sess1"]
    assert polls["n"] == 2
    assert [i.external_id for i in items] == ["m1", "m2"]
    assert all(i.source == "google-photos" for i in items)
    downloads = [c["url"] for c in http.calls if "googleusercontent" in c["url"]]
    assert downloads == ["https://lh3.googleusercontent.com/p/one=d", "https://lh3.googleusercontent.com/p/two=d"]
    assert any(c["method"] == "DELETE" for c in http.calls)
    assert google_photos_oauth_config().scopes == ["https://www.googleapis.com/auth/photospicker.mediaitems.readonly"]


def test_google_photos_takeout_fallback(tmp_path: Path) -> None:
    takeout = tmp_path / "Takeout" / "Google Photos" / "Photos from 2026"
    takeout.mkdir(parents=True)
    for name in ("sunset_ocean.png", "red_brick_house.png"):
        (takeout / name).write_bytes((SAMPLES / name).read_bytes())
    (takeout / "sunset_ocean.png.json").write_text("{}")
    conn = GooglePhotosConnector(takeout_path=tmp_path / "Takeout", token_store=TokenStore(tmp_path / "none.json"))
    items = list(conn.list_items())
    assert sorted(i.display_name for i in items) == ["red_brick_house.png", "sunset_ocean.png"]
    assert {i.source for i in items} == {"google-photos"}


def test_token_provider_requires_refresh_token(tmp_path: Path) -> None:
    store = TokenStore(tmp_path / "t.json")
    store.save("dropbox", {"access_token": "x", "expires_at": 1})
    with pytest.raises(RuntimeError, match="refresh token"):
        OAuthTokenProvider(dropbox_oauth_config(), store).access_token()
