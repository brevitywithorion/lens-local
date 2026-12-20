"""Connector registry for lens-local photo sources."""

from __future__ import annotations

from typing import Any

from lens_local.connectors import apple_photos, dropbox, google_drive, google_photos, local
from lens_local.connectors.apple_photos import ApplePhotosConnector
from lens_local.connectors.base import ConnectorInfo, SourceConnector, sha256_file
from lens_local.connectors.dropbox import DropboxConnector, dropbox_oauth_config
from lens_local.connectors.google_drive import GoogleDriveConnector, google_drive_oauth_config
from lens_local.connectors.google_photos import GooglePhotosConnector, google_photos_oauth_config
from lens_local.connectors.local import LocalFolderConnector
from lens_local.oauth import OAuthConfig

CONNECTORS: dict[str, ConnectorInfo] = {
    info.name: info
    for info in (local.INFO, apple_photos.INFO, dropbox.INFO, google_drive.INFO, google_photos.INFO)
}

OAUTH_CONFIG_FACTORIES = {
    "dropbox": dropbox_oauth_config,
    "google-drive": google_drive_oauth_config,
    "google-photos": google_photos_oauth_config,
}


def list_connectors() -> list[ConnectorInfo]:
    return list(CONNECTORS.values())


def oauth_config_for(name: str) -> OAuthConfig:
    if name not in OAUTH_CONFIG_FACTORIES:
        raise ValueError(f"Connector '{name}' does not use OAuth.")
    return OAUTH_CONFIG_FACTORIES[name]()


def get_connector(name: str, **kwargs: Any) -> SourceConnector:
    """Build a connector by name.

    Common kwargs: path, takeout_path, cache_dir, token_store.
    """
    key = name.strip().lower()
    if key not in CONNECTORS:
        raise ValueError(f"Unknown connector '{name}'. Choose from: {', '.join(CONNECTORS)}")
    path = kwargs.get("path")
    cache_dir = kwargs.get("cache_dir")
    token_store = kwargs.get("token_store")
    if key == "local":
        if not path:
            raise ValueError("The local connector requires --path <folder>.")
        return LocalFolderConnector(path)
    if key == "apple-photos":
        return ApplePhotosConnector(path)
    if key == "dropbox":
        return DropboxConnector(path=path or "", cache_dir=cache_dir, token_store=token_store)
    if key == "google-drive":
        return GoogleDriveConnector(folder_id=path or None, cache_dir=cache_dir, token_store=token_store)
    return GooglePhotosConnector(
        takeout_path=kwargs.get("takeout_path"), cache_dir=cache_dir, token_store=token_store
    )


__all__ = [
    "CONNECTORS",
    "ApplePhotosConnector",
    "ConnectorInfo",
    "DropboxConnector",
    "GoogleDriveConnector",
    "GooglePhotosConnector",
    "LocalFolderConnector",
    "SourceConnector",
    "get_connector",
    "list_connectors",
    "oauth_config_for",
    "sha256_file",
]
