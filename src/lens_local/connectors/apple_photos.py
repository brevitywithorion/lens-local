"""Read-only Apple Photos adapter.

Supports three layouts without touching the Photos app database:
- macOS: "Photos Library.photoslibrary/originals" (read directly, never modified).
- Any OS: a folder of photos exported from Apple Photos.
- Windows: the "iCloud Photos/Photos" folder created by iCloud for Windows.

If the given path is the .photoslibrary bundle itself, the adapter descends into
originals/ automatically.
"""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Iterable

from lens_local.connectors.base import ConnectorInfo
from lens_local.connectors.local import LocalFolderConnector
from lens_local.models import PhotoItem

INFO = ConnectorInfo(
    name="apple-photos",
    description="Read-only: macOS Photos Library originals, exported Apple Photos folders, or Windows iCloud Photos folders.",
    requires_auth=False,
)


def default_apple_photos_path() -> Path:
    if platform.system() == "Windows":
        return Path.home() / "Pictures" / "iCloud Photos" / "Photos"
    return Path.home() / "Pictures" / "Photos Library.photoslibrary"


def resolve_apple_photos_root(path: str | Path | None) -> Path:
    """Return the folder that actually holds image files for the given Apple Photos location."""
    base = Path(path).expanduser() if path else default_apple_photos_path()
    if base.suffix == ".photoslibrary" or (base / "originals").is_dir():
        originals = base / "originals"
        if originals.is_dir():
            return originals
    if base.is_dir() and base.name.lower() == "icloud photos" and (base / "Photos").is_dir():
        return base / "Photos"
    return base


class ApplePhotosConnector:
    name = "apple-photos"
    requires_auth = False

    def __init__(self, path: str | Path | None = None) -> None:
        self.requested_path = Path(path).expanduser() if path else default_apple_photos_path()
        self.root = resolve_apple_photos_root(path)
        self._inner = LocalFolderConnector(self.root, source_name=self.name)

    def list_items(self) -> Iterable[PhotoItem]:
        if not self.root.is_dir():
            raise FileNotFoundError(
                f"Apple Photos location not found: {self.root}. "
                "Pass --path pointing at your Photos Library, an export folder, or the iCloud Photos folder."
            )
        return list(self._inner.list_items())
