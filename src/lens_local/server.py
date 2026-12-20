"""Local web gallery and JSON API for lens-local (standard library HTTP server).

Run with: lens-local serve            (local index, read-only gallery)
          lens-local serve --demo    (read-only showcase demo with bundled photos)

Security posture:
- Read-only. There are no write, index, upload, or auth endpoints.
- The SQLite index is opened with mode=ro, so serving never creates or modifies files.
- Images are served only by opaque photo id looked up in the index, never by path.
- Symlinked files and symlinked directories are never served.
- Demo mode never returns filesystem paths or internal ids.
- Strict security headers, CSP, input validation, connection and rate limits.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import mimetypes
import os
import re
import socket
import sqlite3
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np

from lens_local import __version__
from lens_local.models import IMAGE_EXTENSIONS, MODEL_PROFILES

MAX_QUERY_CHARS = 300
MAX_TOP_K = 100
DEFAULT_TOP_K = 24
MAX_LIMIT = 200
DEFAULT_LIMIT = 100
MAX_OFFSET = 100_000
MAX_BODY_BYTES = 4096
MAX_IMAGE_BYTES = 40 * 1024 * 1024
MAX_CONNECTIONS = 32
REQUEST_READ_TIMEOUT = 30
RATE_LIMIT_REQUESTS = 300
RATE_LIMIT_WINDOW = 60.0
RATE_LIMIT_MAX_CLIENTS = 5000

PHOTO_ID_RE = re.compile(r"^[0-9a-f]{16}$")
SOURCE_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")
INT_RE = re.compile(r"^[0-9]{1,7}$")

CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}

CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; font-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)

SECURITY_HEADERS = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
    ("Cross-Origin-Opener-Policy", "same-origin"),
    ("Content-Security-Policy", CSP),
    ("Permissions-Policy", "camera=(), microphone=(), geolocation=()"),
)


class HttpProblem(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def photo_id_for(source: str, external_id: str) -> str:
    return hashlib.sha256(f"{source}\x00{external_id}".encode("utf-8")).hexdigest()[:16]


def _has_symlink_component(path: Path) -> bool:
    """True if the file or any parent directory is a symlink."""
    current = path
    while True:
        try:
            if current.is_symlink():
                return True
        except OSError:
            return True
        parent = current.parent
        if parent == current:
            return False
        current = parent


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


class RateLimiter:
    """Fixed-window per-IP limiter that tracks at most max_clients IPs (LRU eviction)."""

    def __init__(
        self,
        limit: int = RATE_LIMIT_REQUESTS,
        window: float = RATE_LIMIT_WINDOW,
        max_clients: int = RATE_LIMIT_MAX_CLIENTS,
    ) -> None:
        self.limit = limit
        self.window = window
        self.max_clients = max_clients
        self._clients: OrderedDict[str, tuple[float, int]] = OrderedDict()
        self._lock = threading.Lock()

    def allow(self, client: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            entry = self._clients.get(client)
            if entry is None or now - entry[0] >= self.window:
                self._clients[client] = (now, 1)
                self._clients.move_to_end(client)
                while len(self._clients) > self.max_clients:
                    self._clients.popitem(last=False)
                return True
            start, count = entry
            self._clients.move_to_end(client)
            if count >= self.limit:
                return False
            self._clients[client] = (start, count + 1)
            return True

    def tracked(self) -> int:
        with self._lock:
            return len(self._clients)


def client_ip_from(peer: str, forwarded_for: str | None) -> str:
    """Use the rightmost X-Forwarded-For hop (added by the trusted edge proxy), else the peer IP."""
    if forwarded_for:
        candidate = forwarded_for.split(",")[-1].strip()
        if candidate.startswith("[") and "]" in candidate:
            candidate = candidate[1 : candidate.index("]")]
        elif candidate.count(":") == 1 and "." in candidate:
            candidate = candidate.split(":", 1)[0]
        try:
            return str(ipaddress.ip_address(candidate))
        except ValueError:
            pass
    return peer


# ---------------------------------------------------------------------------
# Gallery state
# ---------------------------------------------------------------------------


@dataclass
class PhotoRecord:
    photo_id: str
    source: str
    external_id: str
    display_name: str
    local_path: str
    modified_at: str
    embedding: np.ndarray
    width: int | None = None
    height: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class GalleryState:
    def __init__(
        self,
        db_path: str | Path,
        *,
        demo: bool = False,
        demo_dir: str | Path | None = None,
        profile: str | None = None,
        embedder: Any | None = None,
    ) -> None:
        self.db_path = Path(db_path).expanduser()
        self.demo = demo
        self.demo_dir = Path(demo_dir).expanduser().resolve() if demo_dir else None
        self._embedder = embedder
        self._embedder_lock = threading.Lock()
        self._records_lock = threading.Lock()
        self._manifest = self._load_manifest()
        self.records: list[PhotoRecord] = []
        self.by_id: dict[str, PhotoRecord] = {}
        self.profile: str | None = None
        self.model_id: str | None = None
        self.reload()
        if profile is not None and self.profile is not None and profile != self.profile:
            raise ValueError(
                f"Profile mismatch: the index was built with profile '{self.profile}', not '{profile}'."
            )

    # -- database -----------------------------------------------------------

    def _connect_ro(self) -> sqlite3.Connection:
        uri = self.db_path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5)
        conn.row_factory = sqlite3.Row
        return conn

    def _load_manifest(self) -> dict[str, dict[str, Any]]:
        if not self.demo or self.demo_dir is None:
            return {}
        manifest_path = self.demo_dir / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            return {}
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        out: dict[str, dict[str, Any]] = {}
        for entry in data.get("photos", []):
            name = entry.get("filename")
            if isinstance(name, str):
                out[name] = entry
        return out

    def reload(self) -> None:
        if not self.db_path.is_file() or self.db_path.is_symlink():
            raise FileNotFoundError("No index database found. Run 'lens-local index' first.")
        conn = self._connect_ro()
        try:
            meta = {str(r["key"]): str(r["value"]) for r in conn.execute("SELECT key, value FROM index_meta")}
            rows = conn.execute(
                "SELECT source, external_id, display_name, local_path, modified_at, embedding "
                "FROM photos ORDER BY source, display_name, external_id"
            ).fetchall()
        except sqlite3.DatabaseError as exc:
            raise ValueError("The index database could not be read.") from exc
        finally:
            conn.close()
        records: list[PhotoRecord] = []
        for r in rows:
            rec = PhotoRecord(
                photo_id=photo_id_for(str(r["source"]), str(r["external_id"])),
                source=str(r["source"]),
                external_id=str(r["external_id"]),
                display_name=str(r["display_name"]),
                local_path=str(r["local_path"]),
                modified_at=str(r["modified_at"]),
                embedding=np.frombuffer(r["embedding"], dtype=np.float32),
            )
            name = Path(rec.display_name).name
            if name in self._manifest:
                rec.meta = self._manifest[name]
            records.append(rec)
        with self._records_lock:
            self.records = records
            self.by_id = {r.photo_id: r for r in records}
            self.profile = meta.get("profile")
            self.model_id = meta.get("model_id")

    # -- embedder -----------------------------------------------------------

    def embedder(self) -> Any:
        with self._embedder_lock:
            if self._embedder is None:
                from lens_local.embedder import create_embedder

                self._embedder = create_embedder(self.profile or "fast")
            return self._embedder

    @property
    def model_loaded(self) -> bool:
        return self._embedder is not None

    # -- files --------------------------------------------------------------

    def resolve_image(self, rec: PhotoRecord) -> Path | None:
        """Return a safe, existing, non-symlink image path for a record, or None."""
        candidates: list[Path] = []
        if self.demo and self.demo_dir is not None:
            name = Path(rec.display_name).name
            if name and name not in (".", ".."):
                candidates.append(self.demo_dir / name)
        candidates.append(Path(rec.local_path))
        for cand in candidates:
            try:
                if cand.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                if _has_symlink_component(cand if cand.is_absolute() else Path.cwd() / cand):
                    continue
                if self.demo and self.demo_dir is not None:
                    resolved = cand.resolve()
                    if self.demo_dir not in resolved.parents:
                        continue
                if not cand.is_file():
                    continue
                if cand.stat().st_size > MAX_IMAGE_BYTES:
                    continue
                return cand
            except OSError:
                continue
        return None

    def dimensions(self, rec: PhotoRecord) -> tuple[int | None, int | None]:
        if rec.width is not None:
            return rec.width, rec.height
        path = self.resolve_image(rec)
        if path is None:
            return None, None
        try:
            from PIL import Image

            with Image.open(path) as img:
                rec.width, rec.height = img.size
        except Exception:
            return None, None
        return rec.width, rec.height

    # -- serialization ------------------------------------------------------

    def title_for(self, rec: PhotoRecord) -> str:
        title = rec.meta.get("title")
        if isinstance(title, str) and title:
            return title
        stem = Path(rec.display_name).stem.replace("_", " ").replace("-", " ").strip()
        return stem[:1].upper() + stem[1:] if stem else "Photo"

    def photo_json(self, rec: PhotoRecord, score: float | None = None) -> dict[str, Any]:
        width, height = self.dimensions(rec)
        data: dict[str, Any] = {
            "id": rec.photo_id,
            "title": self.title_for(rec),
            "source": rec.source,
            "width": width,
            "height": height,
            "image_url": f"/api/image/{rec.photo_id}",
        }
        if score is not None:
            data["score"] = round(float(score), 4)
        if self.demo:
            for key in ("category", "license", "license_url", "attribution", "source_url"):
                value = rec.meta.get(key)
                if isinstance(value, str) and value:
                    data[key] = value
        else:
            data["filename"] = Path(rec.display_name).name
            data["path"] = rec.local_path
            data["modified_at"] = rec.modified_at
        return data

    def sources(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for rec in self.records:
            counts[rec.source] = counts.get(rec.source, 0) + 1
        return dict(sorted(counts.items()))

    def status(self) -> dict[str, Any]:
        profile = self.profile
        data: dict[str, Any] = {
            "app": "lens-local",
            "version": __version__,
            "demo": self.demo,
            "read_only": True,
            "profile": profile,
            "model_id": self.model_id or (MODEL_PROFILES[profile].model_id if profile in MODEL_PROFILES else None),
            "total_photos": len(self.records),
            "by_source": self.sources(),
            "model_loaded": self.model_loaded,
            "privacy": "Local-first: search runs on this machine and photos are never uploaded.",
        }
        if not self.demo:
            data["db_path"] = str(self.db_path)
            data["connectors"] = self._connector_status()
        else:
            data["demo_note"] = (
                "Showcase demo with 24 curated Wikimedia Commons photos and real clip-ViT-B-32 search."
            )
        return data

    def _connector_status(self) -> list[dict[str, Any]]:
        from lens_local.connectors import list_connectors

        tokens: dict[str, Any] = {}
        try:
            from lens_local.oauth import TokenStore

            store = TokenStore(None)
            if store.path.is_file():
                tokens = store._load_all()
        except Exception:
            tokens = {}
        counts = self.sources()
        out = []
        for info in list_connectors():
            provider = info.auth_provider or info.name
            token = tokens.get(provider) if isinstance(tokens, dict) else None
            out.append(
                {
                    "name": info.name,
                    "description": info.description,
                    "requires_auth": info.requires_auth,
                    "authorized": (bool(token and token.get("access_token")) if info.requires_auth else None),
                    "indexed_photos": counts.get(info.name, 0),
                    "env_vars": list(info.env_vars),
                }
            )
        return out

    # -- queries ------------------------------------------------------------

    def search(self, query: str, top_k: int, source: str | None) -> list[tuple[PhotoRecord, float]]:
        records = [r for r in self.records if source is None or r.source == source]
        if not records or self.profile is None:
            return []
        q_vec = np.asarray(self.embedder().embed_text(query), dtype=np.float32)
        matrix = np.vstack([r.embedding for r in records])
        if matrix.shape[1] != q_vec.shape[0]:
            raise HttpProblem(500, "Search is unavailable for this index.")
        scores = matrix @ q_vec
        order = np.argsort(-scores)[:top_k]
        return [(records[int(i)], float(scores[int(i)])) for i in order]


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------


class GalleryServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        state: GalleryState,
        *,
        max_connections: int = MAX_CONNECTIONS,
        rate_limiter: RateLimiter | None = None,
        quiet: bool = False,
    ) -> None:
        self.state = state
        self.max_connections = max_connections
        self.slots = threading.BoundedSemaphore(max_connections)
        self.rate_limiter = rate_limiter or RateLimiter()
        self.quiet = quiet
        super().__init__(address, GalleryHandler)

    def process_request(self, request: socket.socket, client_address: Any) -> None:
        if not self.slots.acquire(blocking=False):
            try:
                body = b'{"error": "Server busy, please retry shortly."}'
                head = (
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\nRetry-After: 2\r\nConnection: close\r\n"
                    + "".join(f"{k}: {v}\r\n" for k, v in SECURITY_HEADERS)
                    + "\r\n"
                )
                request.settimeout(5)
                request.sendall(head.encode("latin-1") + body)
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not self.quiet:
            sys.stderr.write("lens-local serve: connection error\n")


class GalleryHandler(BaseHTTPRequestHandler):
    server: GalleryServer
    server_version = "lens-local"
    sys_version = ""
    timeout = REQUEST_READ_TIMEOUT
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if not self.server.quiet:
            sys.stderr.write("lens-local serve: " + (format % args).replace("\n", " ")[:300] + "\n")

    def version_string(self) -> str:
        return "lens-local"

    # -- responses ----------------------------------------------------------

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        extra: list[tuple[str, str]] | None = None,
        cache: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        for key, value in SECURITY_HEADERS:
            self.send_header(key, value)
        for key, value in extra or []:
            self.send_header(key, value)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: Any, extra: list[tuple[str, str]] | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8", extra=extra)

    def _problem(self, status: int, message: str, extra: list[tuple[str, str]] | None = None) -> None:
        if status >= 400 and status != 404:
            self.close_connection = True
        self._json(status, {"error": message}, extra=extra)

    # -- dispatch -----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch()

    def do_HEAD(self) -> None:  # noqa: N802
        self._dispatch()

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch()

    def do_PUT(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_DELETE(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_PATCH(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def _method_not_allowed(self) -> None:
        self.close_connection = True
        self._problem(405, "Method not allowed.", extra=[("Allow", "GET, HEAD, POST")])

    def _rate_limited(self) -> bool:
        ip = client_ip_from(self.client_address[0], self.headers.get("X-Forwarded-For"))
        return not self.server.rate_limiter.allow(ip)

    def _dispatch(self) -> None:
        try:
            raw_path = self.path
            if len(raw_path) > 2048:
                raise HttpProblem(414, "Request URI too long.")
            split = urlsplit(raw_path)
            path = unquote(split.path)
            if "\x00" in path or ".." in path or "\\" in path:
                raise HttpProblem(404, "Not found.")
            if path != "/healthz" and self._rate_limited():
                self.close_connection = True
                self._problem(429, "Too many requests, please slow down.", extra=[("Retry-After", "30")])
                return
            params = parse_qs(split.query, keep_blank_values=True, max_num_fields=20)
            self._route(path, params)
        except HttpProblem as problem:
            self._problem(problem.status, problem.message)
        except (TimeoutError, socket.timeout):
            self.close_connection = True
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:
            self.close_connection = True
            try:
                self._json(500, {"error": "Internal server error."})
            except Exception:
                pass

    def _route(self, path: str, params: dict[str, list[str]]) -> None:
        state = self.server.state
        if self.command == "POST":
            if path == "/api/search":
                self._handle_search_post()
                return
            if path.startswith("/api/"):
                raise HttpProblem(405, "Method not allowed.")
            raise HttpProblem(404, "Not found.")
        if self.command not in ("GET", "HEAD"):
            raise HttpProblem(405, "Method not allowed.")

        if path == "/":
            self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/static/app.css":
            self._send(200, APP_CSS.encode("utf-8"), "text/css; charset=utf-8", cache="no-cache")
        elif path == "/static/app.js":
            self._send(200, APP_JS.encode("utf-8"), "text/javascript; charset=utf-8", cache="no-cache")
        elif path == "/favicon.ico":
            self._send(200, FAVICON_SVG.encode("utf-8"), "image/svg+xml", cache="max-age=86400")
        elif path == "/healthz":
            self._json(
                200,
                {
                    "status": "ok",
                    "demo": state.demo,
                    "photos": len(state.records),
                    "profile": state.profile,
                    "model_loaded": state.model_loaded,
                },
            )
        elif path == "/api/status":
            self._json(200, state.status())
        elif path == "/api/photos":
            self._handle_photos(params)
        elif path == "/api/search":
            query = _one(params, "q")
            if query is None:
                query = _one(params, "query")
            self._handle_search(query, _one(params, "top_k"), _one(params, "source"))
        elif path.startswith("/api/image/"):
            self._handle_image(path[len("/api/image/") :])
        else:
            raise HttpProblem(404, "Not found.")

    # -- validation ---------------------------------------------------------

    def _source_param(self, value: str | None) -> str | None:
        if value is None or value == "" or value == "all":
            return None
        if not SOURCE_RE.match(value):
            raise HttpProblem(400, "Invalid source.")
        return value

    def _int_param(self, value: str | None, name: str, default: int, low: int, high: int) -> int:
        if value is None or value == "":
            return default
        if not INT_RE.match(value):
            raise HttpProblem(400, f"Invalid {name}.")
        number = int(value)
        if number < low or number > high:
            raise HttpProblem(400, f"{name} must be between {low} and {high}.")
        return number

    def _query_param(self, value: Any) -> str:
        if not isinstance(value, str):
            raise HttpProblem(400, "Query must be text.")
        query = " ".join(value.split())
        if not query:
            raise HttpProblem(400, "Query is required.")
        if len(query) > MAX_QUERY_CHARS:
            raise HttpProblem(400, f"Query is too long (max {MAX_QUERY_CHARS} characters).")
        if any(ord(ch) < 32 for ch in query):
            raise HttpProblem(400, "Query contains invalid characters.")
        return query

    # -- handlers -----------------------------------------------------------

    def _handle_photos(self, params: dict[str, list[str]]) -> None:
        state = self.server.state
        source = self._source_param(_one(params, "source"))
        limit = self._int_param(_one(params, "limit"), "limit", DEFAULT_LIMIT, 1, MAX_LIMIT)
        offset = self._int_param(_one(params, "offset"), "offset", 0, 0, MAX_OFFSET)
        records = [r for r in state.records if source is None or r.source == source]
        page = records[offset : offset + limit]
        self._json(
            200,
            {
                "total": len(records),
                "limit": limit,
                "offset": offset,
                "photos": [state.photo_json(r) for r in page],
            },
        )

    def _handle_search(self, query: Any, top_k: Any, source: Any) -> None:
        state = self.server.state
        clean_query = self._query_param(query)
        if top_k is not None and not isinstance(top_k, (str, int)):
            raise HttpProblem(400, "Invalid top_k.")
        top = self._int_param(None if top_k is None else str(top_k), "top_k", DEFAULT_TOP_K, 1, MAX_TOP_K)
        src = self._source_param(None if source is None else str(source) if isinstance(source, (str, int)) else source)
        started = time.perf_counter()
        results = state.search(clean_query, top, src)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        self._json(
            200,
            {
                "query": clean_query,
                "top_k": top,
                "source": src,
                "profile": state.profile,
                "took_ms": elapsed_ms,
                "results": [state.photo_json(r, score) for r, score in results],
            },
        )

    def _handle_search_post(self) -> None:
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        length_header = self.headers.get("Content-Length")
        if self.headers.get("Transfer-Encoding"):
            raise HttpProblem(411, "Content-Length required.")
        if length_header is None or not INT_RE.match(length_header.strip()):
            raise HttpProblem(411, "Content-Length required.")
        length = int(length_header)
        if length > MAX_BODY_BYTES:
            raise HttpProblem(413, "Request body too large.")
        body = self.rfile.read(length) if length else b""
        if ctype == "application/json":
            try:
                data = json.loads(body.decode("utf-8") or "{}")
            except (UnicodeDecodeError, ValueError):
                raise HttpProblem(400, "Invalid JSON body.")
            if not isinstance(data, dict):
                raise HttpProblem(400, "JSON body must be an object.")
        elif ctype == "application/x-www-form-urlencoded":
            form = parse_qs(body.decode("utf-8", errors="replace"), keep_blank_values=True)
            data = {k: v[0] for k, v in form.items()}
        else:
            raise HttpProblem(415, "Use Content-Type application/json.")
        self._handle_search(data.get("query", data.get("q")), data.get("top_k"), data.get("source"))

    def _handle_image(self, photo_id: str) -> None:
        state = self.server.state
        if not PHOTO_ID_RE.match(photo_id):
            raise HttpProblem(404, "Not found.")
        rec = state.by_id.get(photo_id)
        if rec is None:
            raise HttpProblem(404, "Not found.")
        path = state.resolve_image(rec)
        if path is None:
            raise HttpProblem(404, "Image not available.")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(path), flags)
            with os.fdopen(fd, "rb") as fh:
                data = fh.read(MAX_IMAGE_BYTES + 1)
        except OSError:
            raise HttpProblem(404, "Image not available.")
        if len(data) > MAX_IMAGE_BYTES:
            raise HttpProblem(404, "Image not available.")
        ctype = CONTENT_TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        etag = '"' + hashlib.sha256(data).hexdigest()[:20] + '"'
        if self.headers.get("If-None-Match") == etag:
            self._send(304, b"", ctype, extra=[("ETag", etag)], cache="private, max-age=300")
            return
        self._send(200, data, ctype, extra=[("ETag", etag)], cache="private, max-age=300")


def _one(params: dict[str, list[str]], name: str) -> str | None:
    values = params.get(name)
    if not values:
        return None
    return values[0]


def make_server(
    state: GalleryState,
    host: str = "127.0.0.1",
    port: int = 8080,
    **kwargs: Any,
) -> GalleryServer:
    return GalleryServer((host, port), state, **kwargs)


def serve(
    db_path: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    demo: bool = False,
    demo_dir: str | Path | None = None,
    profile: str | None = None,
    preload: bool | None = None,
) -> None:
    state = GalleryState(db_path, demo=demo, demo_dir=demo_dir, profile=profile)
    if preload is None:
        preload = demo
    if preload and state.profile in ("fast", "accurate"):
        try:
            state.embedder()
        except Exception:
            print("Warning: the search model could not be loaded yet; it will retry on first search.", file=sys.stderr)
    httpd = make_server(state, host, port)
    mode = "demo (read-only)" if demo else "local (read-only)"
    shown_host = f"[{host}]" if ":" in host else host
    print(f"lens-local gallery ({mode}) at http://{shown_host}:{httpd.server_address[1]}/", flush=True)
    print(f"Indexed photos: {len(state.records)} | profile: {state.profile}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


# ---------------------------------------------------------------------------
# Front end (no CDNs, no inline scripts or styles)
# ---------------------------------------------------------------------------

FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="8" fill="#1f2937"/>'
    '<circle cx="16" cy="16" r="8" fill="none" stroke="#f59e0b" stroke-width="3"/>'
    '<circle cx="16" cy="16" r="3" fill="#f59e0b"/></svg>'
)

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>lens-local gallery</title>
<link rel="icon" href="/favicon.ico" type="image/svg+xml">
<link rel="stylesheet" href="/static/app.css">
<script src="/static/app.js" defer></script>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <span class="logo" aria-hidden="true"></span>
    <div>
      <h1>lens-local</h1>
      <p class="tagline">Natural-language photo search that runs locally</p>
    </div>
  </div>
  <div class="badges" id="badges" aria-live="polite"></div>
  <button class="ghost" id="status-btn" type="button" hidden>Status and connectors</button>
</header>

<main>
  <section class="search-panel" aria-label="Search">
    <form id="search-form" role="search" autocomplete="off">
      <label class="sr-only" for="q">Describe the photo you are looking for</label>
      <input id="q" name="q" type="search" maxlength="300" placeholder="Try: a cozy campfire under the stars">
      <button type="submit" class="primary">Search</button>
      <button type="button" class="ghost" id="clear-btn" hidden>Clear</button>
    </form>
    <div class="pills" id="pills" aria-label="Example searches"></div>
    <div class="filters" id="filters" aria-label="Filter by source"></div>
    <p class="summary" id="summary" aria-live="polite"></p>
  </section>

  <section class="grid" id="grid" aria-label="Photos"></section>
  <p class="empty" id="empty" hidden>No photos to show.</p>
</main>

<footer class="footer" id="footer"></footer>

<dialog id="lightbox" class="lightbox" aria-labelledby="lb-title">
  <div class="lb-inner">
    <button class="lb-close" id="lb-close" type="button" aria-label="Close">&times;</button>
    <button class="lb-nav lb-prev" id="lb-prev" type="button" aria-label="Previous photo">&#8249;</button>
    <div class="lb-image-wrap"><img id="lb-image" alt=""></div>
    <button class="lb-nav lb-next" id="lb-next" type="button" aria-label="Next photo">&#8250;</button>
    <div class="lb-meta">
      <h2 id="lb-title"></h2>
      <dl id="lb-details"></dl>
    </div>
  </div>
</dialog>

<dialog id="status-modal" class="status-modal" aria-labelledby="status-title">
  <div class="sm-inner">
    <button class="lb-close" id="status-close" type="button" aria-label="Close">&times;</button>
    <h2 id="status-title">Status and connectors</h2>
    <div id="status-body"></div>
  </div>
</dialog>
</body>
</html>
"""

APP_CSS = r"""
:root {
  --bg: #f6f5f2;
  --card: #ffffff;
  --ink: #1d2330;
  --muted: #5f6775;
  --line: #e3e0d9;
  --accent: #d97706;
  --accent-ink: #ffffff;
  --chip: #efece6;
  --radius: 14px;
  --shadow: 0 1px 2px rgba(20, 24, 33, 0.06), 0 8px 24px rgba(20, 24, 33, 0.06);
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  background: var(--bg);
  color: var(--ink);
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
.topbar {
  display: flex; align-items: center; gap: 16px; flex-wrap: wrap;
  padding: 18px 28px; background: var(--card); border-bottom: 1px solid var(--line);
  position: sticky; top: 0; z-index: 5;
}
.brand { display: flex; align-items: center; gap: 12px; margin-right: auto; }
.logo {
  width: 38px; height: 38px; border-radius: 11px; background: #1f2937; position: relative; flex: none;
}
.logo::after {
  content: ""; position: absolute; inset: 9px; border-radius: 50%; border: 3px solid #f59e0b;
}
h1 { font-size: 20px; margin: 0; letter-spacing: -0.01em; }
.tagline { margin: 2px 0 0; color: var(--muted); font-size: 13px; }
.badges { display: flex; gap: 8px; flex-wrap: wrap; }
.badge {
  font-size: 12.5px; padding: 6px 10px; border-radius: 999px; background: var(--chip);
  color: var(--ink); border: 1px solid var(--line); white-space: nowrap;
}
.badge.privacy { background: #ecfdf5; border-color: #bbf7d0; color: #166534; }
.badge.demo { background: #fff7ed; border-color: #fed7aa; color: #9a3412; }
main { width: 100%; max-width: 1320px; margin: 0 auto; padding: 24px 28px 40px; flex: 1; }
.search-panel {
  background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
  padding: 18px; box-shadow: var(--shadow);
}
#search-form { display: flex; gap: 10px; }
#q {
  flex: 1; min-width: 0; font-size: 16px; padding: 12px 14px; border-radius: 10px;
  border: 1px solid #cfcac0; background: #fff; color: var(--ink);
}
#q:focus { outline: 3px solid rgba(217, 119, 6, 0.25); border-color: var(--accent); }
button { font: inherit; cursor: pointer; border-radius: 10px; padding: 10px 16px; border: 1px solid transparent; }
button.primary { background: var(--accent); color: var(--accent-ink); font-weight: 600; }
button.primary:hover { background: #b45309; }
button.ghost { background: #fff; border-color: var(--line); color: var(--ink); }
button.ghost:hover { background: var(--chip); }
.pills, .filters { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
.pill, .chip {
  font-size: 13px; padding: 6px 12px; border-radius: 999px; border: 1px solid var(--line);
  background: #fff; color: var(--ink);
}
.pill:hover { border-color: var(--accent); color: #92400e; }
.chip { background: var(--chip); }
.chip[aria-pressed="true"] { background: #1f2937; color: #fff; border-color: #1f2937; }
.summary { margin: 12px 2px 0; color: var(--muted); font-size: 14px; min-height: 1.2em; }
.grid {
  margin-top: 22px; display: grid; gap: 16px;
  grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
}
.card {
  position: relative; border: 1px solid var(--line); border-radius: var(--radius); overflow: hidden;
  background: var(--card); box-shadow: var(--shadow); padding: 0; text-align: left; display: block; width: 100%;
  transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.card:hover { transform: translateY(-2px); box-shadow: 0 10px 30px rgba(20, 24, 33, 0.12); }
.card:focus-visible { outline: 3px solid rgba(217, 119, 6, 0.45); }
.thumb { display: block; width: 100%; aspect-ratio: 4 / 3; object-fit: cover; background: #e9e6df; }
.card .caption { padding: 10px 12px 12px; display: flex; justify-content: space-between; gap: 8px; align-items: center; }
.card .title { font-size: 14px; font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.card .src { font-size: 12px; color: var(--muted); flex: none; }
.score {
  position: absolute; top: 10px; left: 10px; background: rgba(17, 24, 39, 0.82); color: #fff;
  font-size: 12px; font-weight: 600; padding: 4px 8px; border-radius: 999px;
}
.rank {
  position: absolute; top: 10px; right: 10px; background: rgba(255, 255, 255, 0.9); color: var(--ink);
  font-size: 12px; font-weight: 600; padding: 4px 8px; border-radius: 999px;
}
.empty { text-align: center; color: var(--muted); margin-top: 40px; }
.footer { text-align: center; color: var(--muted); font-size: 13px; padding: 18px; border-top: 1px solid var(--line); }
.footer a { color: inherit; }
dialog { border: none; padding: 0; border-radius: 16px; }
dialog::backdrop { background: rgba(10, 12, 18, 0.72); }
.lightbox { width: min(1100px, 94vw); max-height: 92vh; background: #111827; color: #f3f4f6; }
.lb-inner { display: grid; grid-template-columns: 1fr 300px; position: relative; }
.lb-image-wrap { display: flex; align-items: center; justify-content: center; background: #0b0f19; min-height: 320px; }
.lb-image-wrap img { max-width: 100%; max-height: 86vh; display: block; object-fit: contain; }
.lb-meta { padding: 52px 22px 22px; overflow: auto; }
.lb-meta h2 { margin: 0 0 14px; font-size: 19px; line-height: 1.3; }
.lb-meta dl { margin: 0; display: grid; grid-template-columns: auto 1fr; gap: 8px 12px; font-size: 14px; }
.lb-meta dt { color: #9ca3af; }
.lb-meta dd { margin: 0; overflow-wrap: anywhere; }
.lb-meta a { color: #fbbf24; }
.lb-close {
  position: absolute; top: 12px; right: 12px; z-index: 2; width: 36px; height: 36px; padding: 0;
  border-radius: 50%; background: rgba(255, 255, 255, 0.12); color: inherit; font-size: 22px; line-height: 1;
}
.lb-nav {
  position: absolute; top: 50%; transform: translateY(-50%); z-index: 2; width: 40px; height: 40px; padding: 0;
  border-radius: 50%; background: rgba(255, 255, 255, 0.16); color: #fff; font-size: 26px; line-height: 1;
}
.lb-prev { left: 12px; }
.lb-next { right: 312px; }
.status-modal { width: min(720px, 94vw); background: #fff; color: var(--ink); }
.sm-inner { padding: 26px; position: relative; }
.sm-inner h2 { margin: 0 0 14px; }
.status-modal .lb-close { background: var(--chip); color: var(--ink); }
.kv { display: grid; grid-template-columns: auto 1fr; gap: 6px 14px; font-size: 14px; margin-bottom: 16px; }
.kv dt { color: var(--muted); }
.kv dd { margin: 0; overflow-wrap: anywhere; }
table.connectors { width: 100%; border-collapse: collapse; font-size: 13.5px; margin-bottom: 16px; }
table.connectors th, table.connectors td { text-align: left; padding: 7px 6px; border-bottom: 1px solid var(--line); vertical-align: top; }
pre.cmd {
  background: #1f2937; color: #f9fafb; padding: 12px 14px; border-radius: 10px; overflow-x: auto;
  font-size: 12.5px; line-height: 1.5; margin: 6px 0 0;
}
@media (max-width: 820px) {
  .lb-inner { grid-template-columns: 1fr; }
  .lb-next { right: 12px; }
  .lb-image-wrap img { max-height: 60vh; }
  .lb-meta { padding: 18px 20px 22px; }
}
@media (max-width: 600px) {
  .topbar { padding: 14px 16px; }
  main { padding: 16px 14px 30px; }
  #search-form { flex-wrap: wrap; }
  #q { flex-basis: 100%; }
  .grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  .card .caption { padding: 8px 9px 9px; }
  .card .title { font-size: 12.5px; }
  .tagline { display: none; }
  .pills {
    flex-wrap: nowrap; overflow-x: auto; padding-bottom: 4px; scrollbar-width: none;
    -webkit-overflow-scrolling: touch;
  }
  .pills::-webkit-scrollbar { display: none; }
  .pill { flex: none; }
  .search-panel { padding: 14px; }
  .grid { margin-top: 16px; }
}
"""

APP_JS = r"""
(function () {
  "use strict";

  var EXAMPLES = [
    "sunset over the ocean",
    "snowy mountain peaks",
    "a dog resting on the grass",
    "rainy city street at night",
    "vegetables at a farmers market",
    "cozy campfire flames",
    "bridge hidden in fog",
    "shelves full of books",
    "autumn leaves",
    "a lighthouse by the sea"
  ];

  var state = {
    status: null,
    photos: [],
    shown: [],
    source: "all",
    query: "",
    searching: false,
    lbIndex: -1
  };

  function $(id) { return document.getElementById(id); }

  function el(tag, props, children) {
    var node = document.createElement(tag);
    if (props) {
      Object.keys(props).forEach(function (k) {
        if (k === "className") node.className = props[k];
        else if (k === "text") node.textContent = props[k];
        else if (k.slice(0, 5) === "data-") node.setAttribute(k, props[k]);
        else node.setAttribute(k, props[k]);
      });
    }
    (children || []).forEach(function (c) { if (c) node.appendChild(c); });
    return node;
  }

  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }

  function api(url, options) {
    return fetch(url, options).then(function (res) {
      return res.json().catch(function () { return {}; }).then(function (data) {
        if (!res.ok) {
          var err = new Error(data && data.error ? data.error : "Request failed");
          err.status = res.status;
          throw err;
        }
        return data;
      });
    });
  }

  function fmtScore(score) {
    return "match " + Number(score).toFixed(3);
  }

  function renderBadges() {
    var s = state.status;
    var box = $("badges");
    clear(box);
    if (!s) return;
    if (s.demo) box.appendChild(el("span", { className: "badge demo", text: "Live demo" }));
    var model = s.model_id || s.profile || "unknown";
    box.appendChild(el("span", { className: "badge", text: "Model: " + model + (s.profile ? " (" + s.profile + ")" : "") }));
    box.appendChild(el("span", { className: "badge", text: s.total_photos + (s.total_photos === 1 ? " photo" : " photos") + " indexed" }));
    box.appendChild(el("span", { className: "badge privacy", text: "Local-first, photos never uploaded" }));
    if (!s.demo) $("status-btn").hidden = false;
  }

  function renderPills() {
    var box = $("pills");
    clear(box);
    EXAMPLES.forEach(function (q) {
      var b = el("button", { type: "button", className: "pill", text: q });
      b.addEventListener("click", function () {
        $("q").value = q;
        runSearch(q);
      });
      box.appendChild(b);
    });
  }

  function renderFilters() {
    var box = $("filters");
    clear(box);
    var s = state.status;
    if (!s) return;
    var sources = Object.keys(s.by_source || {});
    if (sources.length === 0) return;
    var all = el("button", { type: "button", className: "chip", text: "All sources (" + s.total_photos + ")" });
    all.setAttribute("aria-pressed", state.source === "all" ? "true" : "false");
    all.addEventListener("click", function () { setSource("all"); });
    box.appendChild(all);
    sources.forEach(function (src) {
      var b = el("button", { type: "button", className: "chip", text: src + " (" + s.by_source[src] + ")" });
      b.setAttribute("aria-pressed", state.source === src ? "true" : "false");
      b.addEventListener("click", function () { setSource(src); });
      box.appendChild(b);
    });
  }

  function setSource(src) {
    state.source = src;
    renderFilters();
    if (state.query) runSearch(state.query);
    else loadPhotos();
  }

  function renderGrid(items, isSearch) {
    var grid = $("grid");
    clear(grid);
    state.shown = items;
    $("empty").hidden = items.length > 0;
    items.forEach(function (p, i) {
      var img = el("img", { className: "thumb", alt: p.title || "Photo", loading: "lazy", decoding: "async" });
      img.src = p.image_url;
      var card = el("button", { type: "button", className: "card", "aria-label": "Open " + (p.title || "photo") }, [
        img,
        el("div", { className: "caption" }, [
          el("span", { className: "title", text: p.title || "" }),
          el("span", { className: "src", text: p.source || "" })
        ])
      ]);
      if (isSearch && typeof p.score === "number") {
        card.appendChild(el("span", { className: "score", text: fmtScore(p.score) }));
        card.appendChild(el("span", { className: "rank", text: "#" + (i + 1) }));
      }
      card.addEventListener("click", function () { openLightbox(i); });
      grid.appendChild(card);
    });
  }

  function setSummary(text) { $("summary").textContent = text; }

  function loadPhotos() {
    state.query = "";
    $("clear-btn").hidden = true;
    var url = "/api/photos?limit=200" + (state.source !== "all" ? "&source=" + encodeURIComponent(state.source) : "");
    setSummary("Loading photos...");
    return api(url).then(function (data) {
      renderGrid(data.photos || [], false);
      setSummary((data.total || 0) + " photos. Type a description to search by meaning.");
    }).catch(showError);
  }

  function runSearch(q) {
    q = (q || "").trim();
    if (!q) { loadPhotos(); return; }
    state.query = q;
    $("clear-btn").hidden = false;
    setSummary("Searching for \u201c" + q + "\u201d...");
    var body = { query: q, top_k: 24 };
    if (state.source !== "all") body.source = state.source;
    api("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    }).then(function (data) {
      renderGrid(data.results || [], true);
      var n = (data.results || []).length;
      setSummary("Top " + n + " matches for \u201c" + data.query + "\u201d, ranked by CLIP similarity (" + data.took_ms + " ms).");
    }).catch(showError);
  }

  function showError(err) {
    setSummary(err && err.message ? err.message : "Something went wrong.");
  }

  function addDetail(dl, label, value, href) {
    if (value === null || value === undefined || value === "") return;
    dl.appendChild(el("dt", { text: label }));
    var dd = el("dd");
    if (href) {
      var a = el("a", { text: String(value), target: "_blank", rel: "noopener noreferrer" });
      a.href = href;
      dd.appendChild(a);
    } else {
      dd.textContent = String(value);
    }
    dl.appendChild(dd);
  }

  function openLightbox(i) {
    var items = state.shown;
    if (i < 0 || i >= items.length) return;
    state.lbIndex = i;
    var p = items[i];
    var img = $("lb-image");
    img.src = p.image_url;
    img.alt = p.title || "Photo";
    $("lb-title").textContent = p.title || "Photo";
    var dl = $("lb-details");
    clear(dl);
    if (state.query) addDetail(dl, "Rank", "#" + (i + 1) + " for \u201c" + state.query + "\u201d");
    if (typeof p.score === "number") addDetail(dl, "Similarity", Number(p.score).toFixed(4));
    addDetail(dl, "Source", p.source);
    if (p.width && p.height) addDetail(dl, "Dimensions", p.width + " x " + p.height + " px");
    addDetail(dl, "Category", p.category);
    addDetail(dl, "File", p.filename);
    addDetail(dl, "License", p.license, p.license_url);
    if (p.attribution) addDetail(dl, "Attribution", p.attribution, p.source_url);
    var dlg = $("lightbox");
    if (!dlg.open) dlg.showModal();
  }

  function stepLightbox(delta) {
    var n = state.shown.length;
    if (!n) return;
    openLightbox((state.lbIndex + delta + n) % n);
  }

  function renderStatusModal() {
    var s = state.status;
    var body = $("status-body");
    clear(body);
    if (!s) return;
    var kv = el("dl", { className: "kv" });
    addDetail(kv, "Index", s.db_path);
    addDetail(kv, "Profile", s.profile);
    addDetail(kv, "Model", s.model_id);
    addDetail(kv, "Photos", s.total_photos);
    addDetail(kv, "Mode", "Read-only gallery");
    body.appendChild(kv);
    if (s.connectors && s.connectors.length) {
      var table = el("table", { className: "connectors" });
      var head = el("tr", null, [el("th", { text: "Connector" }), el("th", { text: "Auth" }), el("th", { text: "Indexed" }), el("th", { text: "Description" })]);
      table.appendChild(el("thead", null, [head]));
      var tb = el("tbody");
      s.connectors.forEach(function (c) {
        var auth = c.requires_auth ? (c.authorized ? "authorized" : "needs auth") : "not needed";
        tb.appendChild(el("tr", null, [
          el("td", { text: c.name }),
          el("td", { text: auth }),
          el("td", { text: String(c.indexed_photos) }),
          el("td", { text: c.description })
        ]));
      });
      table.appendChild(tb);
      body.appendChild(table);
    }
    body.appendChild(el("p", { text: "Index or refresh sources from the terminal:" }));
    var pre = el("pre", { className: "cmd" });
    pre.textContent = [
      "lens-local index --source local --path ~/Pictures --profile fast",
      "lens-local auth dropbox",
      "lens-local index --source dropbox --profile fast",
      "lens-local auth google-drive",
      "lens-local index --source google-drive --profile fast",
      "lens-local search \"sunset over the ocean\" --top-k 5"
    ].join("\n");
    body.appendChild(pre);
  }

  function init() {
    renderPills();
    $("search-form").addEventListener("submit", function (e) {
      e.preventDefault();
      runSearch($("q").value);
    });
    $("clear-btn").addEventListener("click", function () {
      $("q").value = "";
      loadPhotos();
    });
    $("lb-close").addEventListener("click", function () { $("lightbox").close(); });
    $("lb-prev").addEventListener("click", function () { stepLightbox(-1); });
    $("lb-next").addEventListener("click", function () { stepLightbox(1); });
    $("lightbox").addEventListener("click", function (e) { if (e.target === $("lightbox")) $("lightbox").close(); });
    $("status-btn").addEventListener("click", function () { renderStatusModal(); $("status-modal").showModal(); });
    $("status-close").addEventListener("click", function () { $("status-modal").close(); });
    document.addEventListener("keydown", function (e) {
      if (!$("lightbox").open) return;
      if (e.key === "ArrowLeft") stepLightbox(-1);
      if (e.key === "ArrowRight") stepLightbox(1);
    });

    api("/api/status").then(function (s) {
      state.status = s;
      renderBadges();
      renderFilters();
      var footer = $("footer");
      footer.textContent = s.demo
        ? "lens-local demo. Photos are from Wikimedia Commons under the licenses shown in each photo's details."
        : "lens-local runs on this computer. Nothing is uploaded.";
      return loadPhotos();
    }).catch(showError);

    var initial = new URLSearchParams(window.location.search).get("q");
    if (initial) {
      $("q").value = initial;
      setTimeout(function () { runSearch(initial); }, 0);
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
"""
