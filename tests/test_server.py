"""Tests for the lens-local web gallery server and its security hardening."""

from __future__ import annotations

import json
import os
import shutil
import socket
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from lens_local.cli import build_parser, main
from lens_local.embedder import create_embedder
from lens_local.index import LocalVectorIndex
from lens_local.connectors.local import LocalFolderConnector
from lens_local.server import (
    GalleryState,
    RateLimiter,
    client_ip_from,
    make_server,
    photo_id_for,
)

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "sample_photos"
DEMO = ROOT / "demo_photos"

REQUIRED_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
}


class Client:
    def __init__(self, port: int) -> None:
        self.base = f"http://127.0.0.1:{port}"

    def request(self, path: str, method: str = "GET", body: bytes | None = None, headers: dict | None = None):
        req = urllib.request.Request(self.base + path, data=body, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, dict(resp.headers), resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, dict(exc.headers), exc.read()

    def json(self, path: str, **kw):
        status, headers, body = self.request(path, **kw)
        return status, headers, json.loads(body.decode("utf-8"))


def _serve(state: GalleryState, **kw):
    httpd = make_server(state, "127.0.0.1", 0, quiet=True, **kw)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, Client(httpd.server_address[1])


@pytest.fixture()
def local_db(tmp_path: Path) -> Path:
    db = tmp_path / "local.db"
    index = LocalVectorIndex(db)
    index.index_items(LocalFolderConnector(SAMPLES).list_items(), create_embedder("mock"))
    return db


@pytest.fixture()
def local_server(local_db: Path):
    state = GalleryState(local_db)
    httpd, client = _serve(state)
    yield client, state, local_db
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture()
def demo_db(tmp_path: Path) -> Path:
    photos = tmp_path / "demo_photos"
    shutil.copytree(DEMO, photos)
    db = tmp_path / "demo.db"
    index = LocalVectorIndex(db)
    from lens_local.connectors.base import sha256_file
    from lens_local.models import PhotoItem

    embedder = create_embedder("mock")
    items = []
    for p in sorted(photos.glob("*.jpg")):
        items.append(
            PhotoItem(
                source="demo",
                external_id=p.name,
                local_path=Path("demo_photos") / p.name,
                display_name=p.name,
                sha256=sha256_file(p),
            )
        )
    real = {i.external_id: photos / i.external_id for i in items}

    class Reloc:
        profile = embedder.profile

        def embed_image(self, stored):
            return embedder.embed_image(real[Path(stored).name])

        def embed_text(self, q):
            return embedder.embed_text(q)

    index.index_items(items, Reloc())
    return db


@pytest.fixture()
def demo_server(demo_db: Path):
    state = GalleryState(demo_db, demo=True, demo_dir=demo_db.parent / "demo_photos")
    httpd, client = _serve(state)
    yield client, state, demo_db
    httpd.shutdown()
    httpd.server_close()


def assert_secure(headers: dict) -> None:
    for key, value in REQUIRED_HEADERS.items():
        assert headers.get(key) == value, key
    csp = headers.get("Content-Security-Policy", "")
    assert "frame-ancestors 'none'" in csp
    assert "default-src 'none'" in csp
    assert "script-src 'self'" in csp


# --- CLI ---------------------------------------------------------------------


def test_serve_parser_defaults() -> None:
    args = build_parser().parse_args(["serve"])
    assert args.host == "127.0.0.1"
    assert args.port is None
    assert args.demo is False
    args = build_parser().parse_args(["serve", "--demo", "--demo-dir", "x", "--port", "9000", "--host", "0.0.0.0"])
    assert args.demo and args.demo_dir == "x" and args.port == 9000 and args.host == "0.0.0.0"


def test_serve_missing_db(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["serve", "--db", str(tmp_path / "missing.db")]) == 2
    assert "no index found" in capsys.readouterr().err


def test_serve_demo_dir_requires_demo(tmp_path: Path, local_db: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["serve", "--db", str(local_db), "--demo-dir", str(tmp_path)]) == 2


def test_serve_bad_port_env(local_db: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setenv("PORT", "abc")
    assert main(["serve", "--db", str(local_db)]) == 2


# --- Pages and static assets -------------------------------------------------


def test_index_page_and_assets(local_server) -> None:
    client, _, _ = local_server
    status, headers, body = client.request("/")
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    html = body.decode()
    assert '<script src="/static/app.js" defer></script>' in html
    assert "\\/" not in html
    assert "http://" not in html and "https://" not in html and "cdn" not in html.lower()
    assert_secure(headers)
    status, headers, css = client.request("/static/app.css")
    assert status == 200 and headers["Content-Type"].startswith("text/css")
    status, headers, js = client.request("/static/app.js")
    assert status == 200 and "javascript" in headers["Content-Type"]
    assert b"innerHTML" not in js
    assert b"insertAdjacentHTML" not in js and b"document.write" not in js
    status, headers, _ = client.request("/favicon.ico")
    assert status == 200


def test_head_request(local_server) -> None:
    client, _, _ = local_server
    status, headers, body = client.request("/", method="HEAD")
    assert status == 200 and body == b""
    assert int(headers["Content-Length"]) > 0


def test_healthz(demo_server) -> None:
    client, _, _ = demo_server
    status, headers, data = client.json("/healthz")
    assert status == 200
    assert data["status"] == "ok" and data["demo"] is True and data["photos"] == 24
    assert_secure(headers)


# --- API ---------------------------------------------------------------------


def test_status_local_includes_connectors(local_server) -> None:
    client, _, db = local_server
    status, _, data = client.json("/api/status")
    assert status == 200
    assert data["demo"] is False and data["read_only"] is True
    assert data["total_photos"] == 8
    assert data["profile"] == "mock"
    names = {c["name"] for c in data["connectors"]}
    assert {"local", "dropbox", "google-drive", "google-photos", "apple-photos"} <= names
    assert data["db_path"] == str(db.resolve())


def test_status_demo_hides_paths(demo_server) -> None:
    client, _, db = demo_server
    status, _, data = client.json("/api/status")
    assert status == 200 and data["demo"] is True
    assert "db_path" not in data and "connectors" not in data
    text = json.dumps(data)
    assert str(db.parent) not in text
    assert "/tmp" not in text and "/home/" not in text


def test_photos_listing_and_pagination(local_server) -> None:
    client, _, _ = local_server
    status, _, data = client.json("/api/photos")
    assert status == 200 and data["total"] == 8 and len(data["photos"]) == 8
    status, _, page = client.json("/api/photos?limit=3&offset=6")
    assert status == 200 and len(page["photos"]) == 2
    status, _, filtered = client.json("/api/photos?source=dropbox")
    assert status == 200 and filtered["total"] == 0
    status, _, local = client.json("/api/photos?source=local")
    assert local["total"] == 8


def test_demo_photos_have_titles_and_attribution_without_paths(demo_server) -> None:
    client, _, db = demo_server
    status, _, data = client.json("/api/photos?limit=200")
    assert status == 200 and data["total"] == 24
    for photo in data["photos"]:
        assert photo["title"] and photo["license"] and photo["attribution"]
        assert photo["width"] > 0 and photo["height"] > 0
        assert "path" not in photo and "filename" not in photo
    text = json.dumps(data)
    assert "demo_photos/" not in text
    assert str(db.parent) not in text


def test_search_get_and_post(local_server) -> None:
    client, _, _ = local_server
    status, _, data = client.json("/api/search?q=snowy%20mountain&top_k=3")
    assert status == 200
    assert len(data["results"]) == 3
    assert data["results"][0]["filename"] == "snowy_mountain_peak.png"
    assert "score" in data["results"][0]
    scores = [r["score"] for r in data["results"]]
    assert scores == sorted(scores, reverse=True)
    status, _, posted = client.json(
        "/api/search",
        method="POST",
        body=json.dumps({"query": "snowy mountain", "top_k": 3}).encode(),
        headers={"Content-Type": "application/json"},
    )
    assert status == 200
    assert [r["id"] for r in posted["results"]] == [r["id"] for r in data["results"]]


def test_search_source_filter(local_server) -> None:
    client, _, _ = local_server
    status, _, data = client.json("/api/search?q=ocean&source=local")
    assert status == 200 and len(data["results"]) == 8
    status, _, none = client.json("/api/search?q=ocean&source=dropbox")
    assert status == 200 and none["results"] == []


def test_demo_search_results_hide_paths(demo_server) -> None:
    client, _, db = demo_server
    status, _, data = client.json("/api/search?q=sunset&top_k=5")
    assert status == 200 and len(data["results"]) == 5
    text = json.dumps(data)
    assert "demo_photos" not in text and str(db.parent) not in text
    assert all("path" not in r for r in data["results"])


def test_image_serving(local_server) -> None:
    client, state, _ = local_server
    rec = state.records[0]
    status, headers, body = client.request(f"/api/image/{rec.photo_id}")
    assert status == 200
    assert headers["Content-Type"] == "image/png"
    assert body[:8] == b"\x89PNG\r\n\x1a\n"
    assert_secure(headers)
    status, _, body304 = client.request(f"/api/image/{rec.photo_id}", headers={"If-None-Match": headers["ETag"]})
    assert status == 304 and body304 == b""


def test_demo_image_serving_uses_demo_dir(demo_server) -> None:
    client, state, _ = demo_server
    rec = state.records[0]
    status, headers, body = client.request(f"/api/image/{rec.photo_id}")
    assert status == 200 and headers["Content-Type"] == "image/jpeg"
    assert body[:3] == b"\xff\xd8\xff"


# --- Validation --------------------------------------------------------------


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/api/search", 400),
        ("/api/search?q=", 400),
        ("/api/search?q=%20%20", 400),
        ("/api/search?q=" + "a" * 301, 400),
        ("/api/search?q=dog&top_k=0", 400),
        ("/api/search?q=dog&top_k=101", 400),
        ("/api/search?q=dog&top_k=-1", 400),
        ("/api/search?q=dog&top_k=abc", 400),
        ("/api/search?q=dog&top_k=1.5", 400),
        ("/api/search?q=dog&source=../local", 400),
        ("/api/search?q=dog&source=LOCAL", 400),
        ("/api/search?q=dog&source=%2Fetc", 400),
        ("/api/photos?limit=0", 400),
        ("/api/photos?limit=201", 400),
        ("/api/photos?offset=-5", 400),
        ("/api/photos?offset=abc", 400),
        ("/api/photos?source=..%2F..", 400),
    ],
)
def test_invalid_parameters(local_server, path: str, expected: int) -> None:
    client, _, _ = local_server
    status, headers, data = client.json(path)
    assert status == expected
    assert "error" in data
    assert_secure(headers)


def test_query_length_boundary(local_server) -> None:
    client, _, _ = local_server
    status, _, _ = client.json("/api/search?q=" + "a" * 300)
    assert status == 200


@pytest.mark.parametrize(
    "photo_id",
    [
        "..%2F..%2Fetc%2Fpasswd",
        "%2e%2e%2f%2e%2e%2fetc%2fpasswd",
        "ABCDEF0123456789",
        "abc",
        "0123456789abcdef0",
        "0123456789abcde%00",
        "..",
        "%2Fetc%2Fpasswd",
    ],
)
def test_bad_photo_ids(local_server, photo_id: str) -> None:
    client, _, _ = local_server
    status, headers, body = client.request("/api/image/" + photo_id)
    assert status == 404
    assert b"root:" not in body
    assert_secure(headers)


def test_unknown_photo_id(local_server) -> None:
    client, _, _ = local_server
    status, _, _ = client.request("/api/image/" + "0" * 16)
    assert status == 404


def test_unknown_route(local_server) -> None:
    client, _, _ = local_server
    for path in ("/nope", "/api/", "/admin", "/api/index", "/api/auth"):
        status, headers, _ = client.request(path)
        assert status == 404
        assert_secure(headers)


@pytest.mark.parametrize("method", ["PUT", "DELETE", "PATCH", "OPTIONS"])
def test_write_methods_rejected(demo_server, method: str) -> None:
    client, _, _ = demo_server
    status, headers, _ = client.request("/api/photos", method=method)
    assert status == 405
    assert_secure(headers)


def test_post_to_other_endpoints_rejected(demo_server) -> None:
    client, _, _ = demo_server
    for path in ("/api/photos", "/api/index", "/api/auth", "/"):
        status, _, _ = client.request(path, method="POST", body=b"{}", headers={"Content-Type": "application/json"})
        assert status in (404, 405)


def test_post_body_validation(local_server) -> None:
    client, _, _ = local_server
    hdr = {"Content-Type": "application/json"}
    assert client.request("/api/search", method="POST", body=b"not json", headers=hdr)[0] == 400
    assert client.request("/api/search", method="POST", body=b"[1,2]", headers=hdr)[0] == 400
    assert client.request("/api/search", method="POST", body=b'{"query": 5}', headers=hdr)[0] == 400
    assert client.request("/api/search", method="POST", body=b'{"query": "a"}', headers={"Content-Type": "text/plain"})[0] == 415
    big = json.dumps({"query": "a" * 5000}).encode()
    assert client.request("/api/search", method="POST", body=big, headers=hdr)[0] == 413
    assert client.request("/api/search", method="POST", body=json.dumps({"query": "x" * 301}).encode(), headers=hdr)[0] == 400


def test_uri_too_long(local_server) -> None:
    client, _, _ = local_server
    status, _, _ = client.request("/api/search?q=" + "a" * 3000)
    assert status == 414


# --- Symlinks and file safety ------------------------------------------------


def _add_row(db: Path, source: str, external_id: str, path: Path) -> str:
    conn = sqlite3.connect(db)
    row = conn.execute("SELECT embedding, sha256 FROM photos LIMIT 1").fetchone()
    conn.execute(
        "INSERT INTO photos (source, external_id, display_name, local_path, sha256, modified_at, embedding, indexed_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (source, external_id, path.name, str(path), row[1], "", row[0], ""),
    )
    conn.commit()
    conn.close()
    return photo_id_for(source, external_id)


def test_symlinked_image_not_served(local_server, tmp_path: Path) -> None:
    client, state, db = local_server
    target = tmp_path / "secret.png"
    shutil.copy(SAMPLES / "sunset_ocean.png", target)
    link = tmp_path / "linked.png"
    link.symlink_to(target)
    pid = _add_row(db, "local", "linked.png", link)
    state.reload()
    status, _, _ = client.request(f"/api/image/{pid}")
    assert status == 404


def test_image_inside_symlinked_directory_not_served(local_server, tmp_path: Path) -> None:
    client, state, db = local_server
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    shutil.copy(SAMPLES / "sunset_ocean.png", real_dir / "a.png")
    link_dir = tmp_path / "linkdir"
    link_dir.symlink_to(real_dir)
    pid = _add_row(db, "local", "viadir.png", link_dir / "a.png")
    state.reload()
    status, _, _ = client.request(f"/api/image/{pid}")
    assert status == 404


def test_non_image_file_not_served(local_server, tmp_path: Path) -> None:
    client, state, db = local_server
    secret = tmp_path / "notes.txt"
    secret.write_text("private")
    pid = _add_row(db, "local", "notes.txt", secret)
    state.reload()
    status, _, body = client.request(f"/api/image/{pid}")
    assert status == 404 and b"private" not in body


def test_demo_refuses_files_outside_demo_dir(demo_server, tmp_path: Path) -> None:
    client, state, db = demo_server
    outside = tmp_path / "outside.jpg"
    shutil.copy(DEMO / "ocean-sunset-maui.jpg", outside)
    pid = _add_row(db, "demo", "outside.jpg", outside)
    state.reload()
    status, _, _ = client.request(f"/api/image/{pid}")
    assert status == 404


def test_serving_does_not_modify_database(local_server) -> None:
    client, _, db = local_server
    before = (db.stat().st_mtime_ns, db.read_bytes())
    client.json("/api/photos")
    client.json("/api/search?q=forest")
    after = (db.stat().st_mtime_ns, db.read_bytes())
    assert before == after
    assert not Path(str(db) + "-journal").exists()


def test_missing_db_is_not_created(tmp_path: Path) -> None:
    missing = tmp_path / "nope.db"
    with pytest.raises(FileNotFoundError):
        GalleryState(missing)
    assert not missing.exists()


def test_profile_mismatch_rejected(local_db: Path) -> None:
    with pytest.raises(ValueError):
        GalleryState(local_db, profile="fast")


# --- Limits ------------------------------------------------------------------


def test_rate_limiter_caps_tracked_clients() -> None:
    limiter = RateLimiter(limit=2, window=60, max_clients=5000)
    for i in range(6000):
        limiter.allow(f"10.0.{i // 256}.{i % 256}")
    assert limiter.tracked() <= 5000
    limiter2 = RateLimiter(limit=2, window=60)
    assert limiter2.allow("a", now=0)
    assert limiter2.allow("a", now=1)
    assert not limiter2.allow("a", now=2)
    assert limiter2.allow("a", now=61)


def test_client_ip_uses_rightmost_forwarded_for() -> None:
    assert client_ip_from("10.0.0.1", "1.1.1.1, 8.8.8.8, 9.9.9.9") == "9.9.9.9"
    assert client_ip_from("10.0.0.1", "1.1.1.1, garbage") == "10.0.0.1"
    assert client_ip_from("10.0.0.1", None) == "10.0.0.1"
    assert client_ip_from("10.0.0.1", "2001:db8::1") == "2001:db8::1"


def test_rate_limit_returns_429_per_ip(local_db: Path) -> None:
    state = GalleryState(local_db)
    httpd, client = _serve(state, rate_limiter=RateLimiter(limit=3, window=60))
    try:
        codes = [client.request("/api/photos", headers={"X-Forwarded-For": "1.2.3.4, 5.6.7.8"})[0] for _ in range(4)]
        assert codes == [200, 200, 200, 429]
        status, headers, _ = client.request("/api/photos", headers={"X-Forwarded-For": "9.9.9.9, 5.6.7.8"})
        assert status == 429 and headers.get("Retry-After")
        # A different rightmost IP is a different client.
        assert client.request("/api/photos", headers={"X-Forwarded-For": "5.6.7.8, 4.4.4.4"})[0] == 200
        # Spoofing the leftmost value does not escape the limit.
        assert client.request("/api/photos", headers={"X-Forwarded-For": " random, 5.6.7.8"})[0] == 429
        # Health checks are exempt.
        assert client.request("/healthz", headers={"X-Forwarded-For": "5.6.7.8"})[0] == 200
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_connection_limit_returns_503(local_db: Path) -> None:
    state = GalleryState(local_db)
    httpd, client = _serve(state, max_connections=2)
    held = []
    try:
        port = httpd.server_address[1]
        for _ in range(2):
            s = socket.create_connection(("127.0.0.1", port), timeout=5)
            s.sendall(b"GET /api/photos HTTP/1.1\r\nHost: x\r\n")  # incomplete request, held open
            held.append(s)
        time.sleep(0.3)
        s = socket.create_connection(("127.0.0.1", port), timeout=5)
        s.sendall(b"GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n")
        data = b""
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            data += chunk
        s.close()
        assert data.startswith(b"HTTP/1.1 503")
        assert b"X-Frame-Options: DENY" in data
    finally:
        for s in held:
            s.close()
        time.sleep(0.2)
        httpd.shutdown()
        httpd.server_close()
    httpd2, client2 = _serve(state, max_connections=2)
    try:
        assert client2.request("/healthz")[0] == 200
    finally:
        httpd2.shutdown()
        httpd2.server_close()


def test_request_read_timeout_is_30_seconds() -> None:
    from lens_local.server import GalleryHandler

    assert GalleryHandler.timeout == 30


# --- Error sanitization ------------------------------------------------------


def test_internal_errors_are_generic(local_server, monkeypatch: pytest.MonkeyPatch) -> None:
    client, state, _ = local_server

    def boom(*a, **k):
        raise RuntimeError("secret failure at /home/box/private/index.db /app/demo.db")

    monkeypatch.setattr(state, "search", boom)
    status, headers, body = client.request("/api/search?q=dog")
    assert status == 500
    text = body.decode()
    assert "secret failure" not in text
    assert "/home/box" not in text and "/app/" not in text and "Traceback" not in text
    assert json.loads(text) == {"error": "Internal server error."}
    assert_secure(headers)


def test_corrupt_database_error_is_generic(tmp_path: Path) -> None:
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"this is not sqlite" * 100)
    with pytest.raises(ValueError) as exc:
        GalleryState(bad)
    assert str(tmp_path) not in str(exc.value)


def test_no_path_leaks_in_demo_responses(demo_server) -> None:
    client, state, db = demo_server
    pid = state.records[0].photo_id
    paths = ["/", "/healthz", "/api/status", "/api/photos?limit=200", "/api/search?q=dog", f"/api/image/{pid}",
             "/api/search?q=dog&top_k=999", "/nope", "/api/image/..%2f"]
    for path in paths:
        _, headers, body = client.request(path)
        for needle in (b"/tmp/", b"/home/box", b"/app/", b"Traceback", str(db.parent).encode()):
            assert needle not in body, (path, needle)
        assert "lens-local" == headers.get("Server")

