"""OAuth 2.0 PKCE (S256) desktop loopback helper and 0600 local token store."""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import secrets
import time
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class OAuthConfig:
    provider: str
    auth_url: str
    token_url: str
    client_id: str
    scopes: list[str]
    client_secret: str = ""
    extra_auth_params: dict[str, str] | None = None


def generate_pkce_pair() -> tuple[str, str]:
    """Generate a RFC 7636 PKCE (code_verifier, S256 code_challenge) pair."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return verifier, challenge


def build_authorization_url(
    config: OAuthConfig,
    redirect_uri: str,
    code_challenge: str,
    state: str,
) -> str:
    params: dict[str, str] = {
        "response_type": "code",
        "client_id": config.client_id,
        "redirect_uri": redirect_uri,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "state": state,
    }
    if config.scopes:
        params["scope"] = " ".join(config.scopes)
    if config.extra_auth_params:
        params.update(config.extra_auth_params)
    return f"{config.auth_url}?{urllib.parse.urlencode(params)}"


def exchange_code_for_tokens(
    config: OAuthConfig,
    code: str,
    redirect_uri: str,
    code_verifier: str,
    timeout_sec: int = 30,
) -> dict[str, Any]:
    form: dict[str, str] = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": redirect_uri,
        "client_id": config.client_id,
        "code_verifier": code_verifier,
    }
    if config.client_secret:
        form["client_secret"] = config.client_secret
    return _post_form(config.token_url, form, timeout_sec=timeout_sec)


def refresh_access_token(
    config: OAuthConfig,
    refresh_token: str,
    timeout_sec: int = 30,
) -> dict[str, Any]:
    form: dict[str, str] = {
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
        "client_id": config.client_id,
    }
    if config.client_secret:
        form["client_secret"] = config.client_secret
    return _post_form(config.token_url, form, timeout_sec=timeout_sec)


def _post_form(url: str, form: dict[str, str], timeout_sec: int = 30) -> dict[str, Any]:
    body = urllib.parse.urlencode(form).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if "expires_in" in payload:
        payload["expires_at"] = int(time.time()) + int(payload["expires_in"])
    return payload


class TokenStore:
    """Stores OAuth tokens locally with strict 0600 permissions."""

    def __init__(self, path: str | Path | None = None) -> None:
        default_path = Path.home() / ".config" / "lens-local" / "tokens.json"
        self.path = Path(path).expanduser().resolve() if path else default_path

    def _load_all(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save_all(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def save(self, provider: str, token_data: dict[str, Any]) -> None:
        data = self._load_all()
        data[provider] = token_data
        self._save_all(data)

    def get(self, provider: str) -> dict[str, Any] | None:
        return self._load_all().get(provider)

    def delete(self, provider: str) -> bool:
        data = self._load_all()
        if provider not in data:
            return False
        del data[provider]
        self._save_all(data)
        return True

    def list_providers(self) -> list[str]:
        return sorted(self._load_all().keys())


def run_loopback_pkce_flow(
    config: OAuthConfig,
    token_store: TokenStore,
    port: int = 0,
    open_browser: bool = True,
    timeout_sec: int = 180,
) -> dict[str, Any]:
    """Run an interactive localhost OAuth 2.0 PKCE flow and persist the resulting token."""
    verifier, challenge = generate_pkce_pair()
    state = secrets.token_urlsafe(24)
    captured: dict[str, str] = {}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if "code" in qs:
                captured["code"] = qs["code"][0]
                captured["state"] = qs.get("state", [""])[0]
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"Authorization complete. You may close this tab and return to lens-local.")
            else:
                captured["error"] = qs.get("error", ["unknown_error"])[0]
                self.send_response(400)
                self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = http.server.HTTPServer(("127.0.0.1", port), _Handler)
    server.timeout = timeout_sec
    actual_port = server.server_address[1]
    redirect_uri = f"http://127.0.0.1:{actual_port}/callback"
    auth_url = build_authorization_url(config, redirect_uri, challenge, state)
    if open_browser:
        webbrowser.open(auth_url)

    server.handle_request()
    server.server_close()

    if "error" in captured:
        raise RuntimeError(f"OAuth authorization failed: {captured['error']}")
    if "code" not in captured:
        raise TimeoutError("Timed out waiting for OAuth callback on 127.0.0.1.")
    if captured.get("state") != state:
        raise RuntimeError("OAuth state mismatch; aborting token exchange.")

    tokens = exchange_code_for_tokens(config, captured["code"], redirect_uri, verifier)
    token_store.save(config.provider, tokens)
    return tokens
