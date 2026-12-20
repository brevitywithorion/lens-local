"""Shared models and embedding profile definitions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


@dataclass(frozen=True)
class ModelProfile:
    name: str
    model_id: str
    dimension: int
    description: str


MODEL_PROFILES: dict[str, ModelProfile] = {
    "fast": ModelProfile(
        name="fast",
        model_id="clip-ViT-B-32",
        dimension=512,
        description="Fast CPU-friendly CLIP ViT-B/32 (~600MB download, works on any laptop).",
    ),
    "accurate": ModelProfile(
        name="accurate",
        model_id="clip-ViT-L-14",
        dimension=768,
        description="Higher-accuracy CLIP ViT-L/14 (larger download, best with GPU or patient CPU).",
    ),
    "mock": ModelProfile(
        name="mock",
        model_id="mock-deterministic-v1",
        dimension=64,
        description="Offline deterministic embedder for zero-download tests and CI.",
    ),
}


@dataclass(frozen=True)
class PhotoItem:
    source: str
    external_id: str
    local_path: Path
    display_name: str
    sha256: str
    modified_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["local_path"] = str(self.local_path)
        return data


@dataclass(frozen=True)
class SearchResult:
    score: float
    source: str
    external_id: str
    display_name: str
    local_path: str
    modified_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
