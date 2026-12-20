"""OAuth 2.0 PKCE and local token store tests."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
import urllib.parse
from pathlib import Path

import pytest

from lens_local import oauth
from lens_local.connectors import oauth_config_for
from lens_local.oauth import OAuthConfig, TokenStore, build_authorization_url, generate_pkce_pair

CFG = OAuthConfig(
    provider="dropbox",
    auth_url="https://www.dropbox.com/oauth2/authorize",
    token_url="https://api.dropboxapi.com/oauth2/token",
    client_id="test-client-id",
    scopes=["files.metadata.read", "files.content.read"],
    extra_auth_params={"token_access_type": "offline"},
)


def test_pkce_s256_pair() -> None:
    verifier, challenge = generate_pkce_pair()
    assert 43 <= len(verifier) <= 128
    expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).decode().rstrip("=")
    assert challenge == expected
    assert "=" not in challenge
    assert generate_pkce_pair()[0] != verifier


def test_authorization_url_parameters() -> None:
    url = build_authorization_url(CFG, "http://127.0.0.1:5555/callback", "abc123", "state-xyz")
    parsed = urllib.parse.urlparse(url)
    q = urllib.parse.parse_qs(parsed.query)
    assert parsed.netloc == "www.dropbox.com"
    assert q["response_type"] == ["code"]
    assert q["client_id"] == ["test-client-id"]
    assert q["redirect_uri"] == ["http://127.0.0.1:5555/callback"]
    assert q["code_challenge"] == ["abc123"]
    assert q["code_challenge_method"] == ["S256"]
    assert q["state"] == ["state-xyz"]
    assert q["scope"] == ["files.metadata.read files.content.read"]
    assert q["token_access_type"] == ["offline"]


@pytest.mark.parametrize(
    "provider,env,host,scope",
    [
        ("dropbox", {"DROPBOX_CLIENT_ID": "dbx-id"}, "www.dropbox.com", "files.content.read"),
        ("google-drive", {"GOOGLE_CLIENT_ID": "g-id"}, "accounts.google.com", "drive.readonly"),
        ("google-photos", {"GOOGLE_CLIENT_ID": "g-id"}, "accounts.google.com", "photospicker.mediaitems.readonly"),
    ],
)
def test_provider_configs_use_pkce(monkeypatch: pytest.MonkeyPatch, provider: str, env: dict, host: str, scope: str) -> None:
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    cfg = oauth_config_for(provider)
    _, challenge = generate_pkce_pair()
    url = build_authorization_url(cfg, "http://127.0.0.1:9999/callback", challenge, "s")
    q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert urllib.parse.urlparse(url).netloc == host
    assert q["code_challenge_method"] == ["S256"]
    assert scope in q["scope"][0]
    if provider.startswith("google"):
        assert q["access_type"] == ["offline"]


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = json.dumps(payload).encode()

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


def test_token_exchange_and_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    def fake_urlopen(req, timeout=30):
        form = urllib.parse.parse_qs(req.data.decode())
        calls.append({"url": req.full_url, "form": form})
        if form["grant_type"] == ["authorization_code"]:
            return _FakeResponse({"access_token": "at-1", "refresh_token": "rt-1", "expires_in": 14400})
        return _FakeResponse({"access_token": "at-2", "expires_in": 14400})

    monkeypatch.setattr(oauth.urllib.request, "urlopen", fake_urlopen)
    tokens = oauth.exchange_code_for_tokens(CFG, "the-code", "http://127.0.0.1:1/callback", "the-verifier")
    assert tokens["access_token"] == "at-1"
    assert tokens["expires_at"] > 0
    assert calls[0]["form"]["code_verifier"] == ["the-verifier"]
    assert calls[0]["form"]["code"] == ["the-code"]
    assert "client_secret" not in calls[0]["form"]

    refreshed = oauth.refresh_access_token(CFG, "rt-1")
    assert refreshed["access_token"] == "at-2"
    assert calls[1]["form"]["refresh_token"] == ["rt-1"]


def test_google_exchange_includes_client_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}

    def fake_urlopen(req, timeout=30):
        seen.update(urllib.parse.parse_qs(req.data.decode()))
        return _FakeResponse({"access_token": "g", "expires_in": 3600})

    monkeypatch.setattr(oauth.urllib.request, "urlopen", fake_urlopen)
    cfg = OAuthConfig("google-drive", "https://a", "https://oauth2.googleapis.com/token", "gid", ["s"], client_secret="gsecret")
    oauth.exchange_code_for_tokens(cfg, "c", "http://127.0.0.1/callback", "v")
    assert seen["client_secret"] == ["gsecret"]


def test_token_store_roundtrip_and_permissions(tmp_path: Path) -> None:
    store = TokenStore(tmp_path / "cfg" / "tokens.json")
    assert store.get("dropbox") is None
    assert store.list_providers() == []
    store.save("dropbox", {"access_token": "a"})
    store.save("google-drive", {"access_token": "b"})
    assert store.get("dropbox") == {"access_token": "a"}
    assert store.list_providers() == ["dropbox", "google-drive"]
    if os.name == "posix":
        assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    assert store.delete("dropbox") is True
    assert store.delete("dropbox") is False
    assert store.list_providers() == ["google-drive"]
    if os.name == "posix":
        assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
