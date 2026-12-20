"""Index, incremental re-index, ranking, source filter, and profile guard tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from lens_local.connectors.local import LocalFolderConnector
from lens_local.embedder import MockEmbedder, create_embedder
from lens_local.index import LocalVectorIndex, ProfileMismatchError

SAMPLES = Path(__file__).resolve().parent.parent / "sample_photos"


@pytest.fixture()
def sample_dir(tmp_path: Path) -> Path:
    dest = tmp_path / "photos"
    shutil.copytree(SAMPLES, dest)
    return dest


def _index(db: Path, folder: Path, profile: str = "mock", rebuild: bool = False):
    index = LocalVectorIndex(db)
    items = list(LocalFolderConnector(folder).list_items())
    return index, index.index_items(items, create_embedder(profile), rebuild=rebuild)


def test_sample_pack_has_eight_synthetic_photos() -> None:
    pngs = sorted(p.name for p in SAMPLES.glob("*.png"))
    assert len(pngs) == 8
    assert (SAMPLES / "manifest.json").is_file()


def test_index_and_incremental_reindex(tmp_path: Path, sample_dir: Path) -> None:
    db = tmp_path / "index.db"
    index, first = _index(db, sample_dir)
    assert first.indexed_new == 8
    assert first.skipped_unchanged == 0
    assert first.total_photos == 8
    assert index.get_recorded_profile() == "mock"

    _, second = _index(db, sample_dir)
    assert second.indexed_new == 0
    assert second.skipped_unchanged == 8
    assert second.total_photos == 8


def test_changed_file_is_reembedded(tmp_path: Path, sample_dir: Path) -> None:
    db = tmp_path / "index.db"
    _index(db, sample_dir)
    from PIL import Image

    Image.new("RGB", (64, 64), (10, 200, 10)).save(sample_dir / "blue_coffee_mug.png")
    _, stats = _index(db, sample_dir)
    assert stats.indexed_new == 1
    assert stats.skipped_unchanged == 7


@pytest.mark.parametrize(
    "query,expected",
    [
        ("sunset ocean", "sunset_ocean.png"),
        ("yellow school bus", "yellow_school_bus.png"),
        ("paper receipt", "paper_receipt.png"),
        ("green forest trail", "green_forest_trail.png"),
        ("red brick house", "red_brick_house.png"),
        ("night city skyline", "night_city_skyline.png"),
        ("blue coffee mug", "blue_coffee_mug.png"),
        ("snowy mountain peak", "snowy_mountain_peak.png"),
    ],
)
def test_mock_search_ranking(tmp_path: Path, sample_dir: Path, query: str, expected: str) -> None:
    db = tmp_path / "index.db"
    index, _ = _index(db, sample_dir)
    results = index.search(query, MockEmbedder(), top_k=3)
    assert results, "expected ranked results"
    assert results[0].display_name == expected
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0].local_path.endswith(expected)


def test_top_k_and_source_filter(tmp_path: Path, sample_dir: Path) -> None:
    db = tmp_path / "index.db"
    index, _ = _index(db, sample_dir)
    assert len(index.search("ocean", MockEmbedder(), top_k=2)) == 2

    other = tmp_path / "other"
    other.mkdir()
    shutil.copy(sample_dir / "yellow_school_bus.png", other / "yellow_school_bus.png")
    from lens_local.connectors.apple_photos import ApplePhotosConnector

    index.index_items(list(ApplePhotosConnector(other).list_items()), MockEmbedder())
    assert index.status()["by_source"] == {"local": 8, "apple-photos": 1}
    only_apple = index.search("yellow school bus", MockEmbedder(), top_k=5, source="apple-photos")
    assert len(only_apple) == 1
    assert only_apple[0].source == "apple-photos"
    only_local = index.search("yellow school bus", MockEmbedder(), top_k=8, source="local")
    assert {r.source for r in only_local} == {"local"}


def test_profile_mismatch_guard_and_rebuild(tmp_path: Path, sample_dir: Path) -> None:
    db = tmp_path / "index.db"
    index, _ = _index(db, sample_dir, profile="mock")

    class FakeFast(MockEmbedder):
        def __init__(self) -> None:
            super().__init__()
            from lens_local.models import MODEL_PROFILES

            self.profile = MODEL_PROFILES["fast"]

    with pytest.raises(ProfileMismatchError):
        index.search("sunset", FakeFast())
    items = list(LocalFolderConnector(sample_dir).list_items())
    with pytest.raises(ProfileMismatchError):
        index.index_items(items, FakeFast())

    index.clear()
    stats = index.index_items(items, FakeFast(), rebuild=True)
    assert stats.indexed_new == 8
    assert index.get_recorded_profile() == "fast"


def test_create_embedder_unknown_profile() -> None:
    with pytest.raises(ValueError):
        create_embedder("gigantic")
