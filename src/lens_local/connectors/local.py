"""Local folder connector: scans any local directory, including desktop-synced cloud folders."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from lens_local.connectors.base import ConnectorInfo, mtime_iso, scan_images, sha256_file
from lens_local.models import PhotoItem

INFO = ConnectorInfo(
    name="local",
    description="Any local folder, including desktop-synced Dropbox, Google Drive, OneDrive, or iCloud folders.",
    requires_auth=False,
)


class LocalFolderConnector:
    name = "local"
    requires_auth = False

    def __init__(self, path: str | Path, source_name: str | None = None) -> None:
        self.root = Path(path).expanduser()
        self.source_name = source_name or self.name

    def list_items(self) -> Iterable[PhotoItem]:
        root = self.root.resolve()
        items: list[PhotoItem] = []
        for file_path in scan_images(root):
            rel = file_path.relative_to(root).as_posix()
            items.append(
                PhotoItem(
                    source=self.source_name,
                    external_id=rel,
                    local_path=file_path,
                    display_name=file_path.name,
                    sha256=sha256_file(file_path),
                    modified_at=mtime_iso(file_path),
                )
            )
        return items
