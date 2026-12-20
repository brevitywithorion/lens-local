"""Local folder and Apple Photos connector tests on fixture directory structures."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest
from PIL import Image

from lens_local.connectors import get_connector, list_connectors
from lens_local.connectors.apple_photos import ApplePhotosConnector, resolve_apple_photos_root
from lens_local.connectors.base import SourceConnector, sha256_file
from lens_local.connectors.local import LocalFolderConnector

SAMPLES = Path(__file__).resolve().parent.parent / "sample_photos"


def _copy(name: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(SAMPLES / name, dest)


def test_local_folder_recursive_and_skips_hidden(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    _copy("sunset_ocean.png", root / "sunset_ocean.png")
    _copy("yellow_school_bus.png", root / "trip" / "yellow_school_bus.png")
    _copy("paper_receipt.png", root / ".hidden" / "paper_receipt.png")
    _copy("blue_coffee_mug.png", root / ".secret.png")
    (root / "notes.txt").write_text("not an image")
    conn = LocalFolderConnector(root)
    assert isinstance(conn, SourceConnector)
    items = list(conn.list_items())
    ids = sorted(i.external_id for i in items)
    assert ids == ["sunset_ocean.png", "trip/yellow_school_bus.png"]
    assert all(i.source == "local" for i in items)
    sunset = next(i for i in items if i.external_id == "sunset_ocean.png")
    assert sunset.sha256 == hashlib.sha256((SAMPLES / "sunset_ocean.png").read_bytes()).hexdigest()
    assert sunset.sha256 == sha256_file(SAMPLES / "sunset_ocean.png")
    assert sunset.modified_at


def test_local_missing_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list(LocalFolderConnector(tmp_path / "nope").list_items())


def test_apple_photos_macos_library_layout(tmp_path: Path) -> None:
    lib = tmp_path / "Photos Library.photoslibrary"
    _copy("red_brick_house.png", lib / "originals" / "A" / "IMG_0001.png")
    _copy("night_city_skyline.png", lib / "originals" / "B" / "IMG_0002.png")
    _copy("paper_receipt.png", lib / "resources" / "thumb.png")
    _copy("blue_coffee_mug.png", lib / "database" / "ignored.png")
    before = sorted(p.relative_to(lib).as_posix() for p in lib.rglob("*"))

    assert resolve_apple_photos_root(lib) == lib / "originals"
    for start in (lib, lib / "originals"):
        items = list(ApplePhotosConnector(start).list_items())
        assert sorted(i.external_id for i in items) == ["A/IMG_0001.png", "B/IMG_0002.png"]
        assert {i.source for i in items} == {"apple-photos"}
    after = sorted(p.relative_to(lib).as_posix() for p in lib.rglob("*"))
    assert before == after, "Apple Photos adapter must be read-only"


def test_apple_photos_windows_icloud_layout(tmp_path: Path) -> None:
    icloud = tmp_path / "Pictures" / "iCloud Photos"
    _copy("snowy_mountain_peak.png", icloud / "Photos" / "snowy_mountain_peak.png")
    _copy("green_forest_trail.png", icloud / "Photos" / "2026" / "green_forest_trail.png")
    (icloud / "Shared").mkdir(parents=True)
    assert resolve_apple_photos_root(icloud) == icloud / "Photos"
    items = list(get_connector("apple-photos", path=icloud).list_items())
    assert sorted(i.external_id for i in items) == ["2026/green_forest_trail.png", "snowy_mountain_peak.png"]

    direct = list(ApplePhotosConnector(icloud / "Photos").list_items())
    assert len(direct) == 2


def test_apple_photos_exported_folder(tmp_path: Path) -> None:
    export = tmp_path / "Apple Photos Export"
    Image.open(SAMPLES / "blue_coffee_mug.png").save(export / "mug.jpg", format="JPEG") if export.mkdir() is None else None
    items = list(ApplePhotosConnector(export).list_items())
    assert [i.display_name for i in items] == ["mug.jpg"]


def test_registry_lists_all_connectors() -> None:
    names = [c.name for c in list_connectors()]
    assert names == ["local", "apple-photos", "dropbox", "google-drive", "google-photos"]
    with pytest.raises(ValueError):
        get_connector("unknown")
    with pytest.raises(ValueError):
        get_connector("local")
