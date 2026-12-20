"""Local multimodal embedders built on sentence-transformers (sbert.net) plus an offline mock."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from lens_local.models import MODEL_PROFILES, ModelProfile


class Embedder(Protocol):
    profile: ModelProfile

    def embed_image(self, image_path: Path) -> np.ndarray:
        ...

    def embed_text(self, query: str) -> np.ndarray:
        ...


def _normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return arr / norm


class MockEmbedder:
    """Deterministic offline embedder combining visual color stats and token hashing.

    This enables reproducible unit tests and offline CLI demos with zero model downloads.
    """

    COLOR_VOCAB = {
        "red": (1.0, 0.1, 0.1),
        "brick": (0.8, 0.25, 0.2),
        "orange": (1.0, 0.55, 0.1),
        "sunset": (0.95, 0.45, 0.2),
        "yellow": (0.95, 0.85, 0.1),
        "bus": (0.95, 0.8, 0.1),
        "green": (0.15, 0.75, 0.25),
        "forest": (0.15, 0.65, 0.25),
        "trail": (0.2, 0.6, 0.25),
        "blue": (0.15, 0.4, 0.9),
        "ocean": (0.15, 0.45, 0.85),
        "sky": (0.3, 0.6, 0.95),
        "white": (0.95, 0.95, 0.95),
        "snow": (0.9, 0.93, 0.98),
        "snowy": (0.9, 0.93, 0.98),
        "receipt": (0.92, 0.92, 0.9),
        "paper": (0.92, 0.92, 0.9),
        "dark": (0.1, 0.1, 0.18),
        "night": (0.1, 0.12, 0.25),
        "city": (0.2, 0.2, 0.35),
    }

    def __init__(self) -> None:
        self.profile = MODEL_PROFILES["mock"]
        self._dim = self.profile.dimension

    def _hash_tokens(self, tokens: list[str]) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % (self._dim - 6)
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign * 1.5
        return vec

    def embed_image(self, image_path: Path) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        # Visual RGB mean and variance in the last 6 slots.
        with Image.open(image_path) as img:
            rgb = img.convert("RGB").resize((32, 32))
            pixels = np.asarray(rgb, dtype=np.float32) / 255.0
            means = pixels.mean(axis=(0, 1))
            stds = pixels.std(axis=(0, 1))
            vec[-6:-3] = means
            vec[-3:] = stds

        # Stem tokens for deterministic semantic matching in mock fixtures.
        stem_tokens = [t for t in re.split(r"[^a-z0-9]+", image_path.stem.lower()) if len(t) >= 2]
        vec += self._hash_tokens(stem_tokens)
        return _normalize(vec)

    def embed_text(self, query: str) -> np.ndarray:
        tokens = [t for t in re.split(r"[^a-z0-9]+", query.lower()) if len(t) >= 2]
        vec = self._hash_tokens(tokens)
        color_hits = [self.COLOR_VOCAB[t] for t in tokens if t in self.COLOR_VOCAB]
        if color_hits:
            avg_rgb = np.mean(np.asarray(color_hits, dtype=np.float32), axis=0)
            vec[-6:-3] = avg_rgb
        return _normalize(vec)


class SbertEmbedder:
    """Real local CLIP embedder powered by sentence-transformers (sbert.net)."""

    def __init__(self, profile_name: str = "fast") -> None:
        if profile_name not in ("fast", "accurate"):
            raise ValueError(f"Unsupported sbert profile '{profile_name}'. Use 'fast' or 'accurate'.")
        self.profile = MODEL_PROFILES[profile_name]
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Run `pip install -e '.[ml]'` "
                "or pass `--profile mock` for offline testing."
            ) from exc
        self._model = SentenceTransformer(self.profile.model_id)

    def embed_image(self, image_path: Path) -> np.ndarray:
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            emb = self._model.encode(rgb, normalize_embeddings=True)
        return _normalize(np.asarray(emb, dtype=np.float32))

    def embed_text(self, query: str) -> np.ndarray:
        emb = self._model.encode(query, normalize_embeddings=True)
        return _normalize(np.asarray(emb, dtype=np.float32))


def create_embedder(profile_name: str = "fast") -> Embedder:
    key = (profile_name or "fast").strip().lower()
    if key == "mock":
        return MockEmbedder()
    if key in ("fast", "accurate"):
        return SbertEmbedder(key)
    raise ValueError(f"Unknown model profile '{profile_name}'. Choose from: {', '.join(MODEL_PROFILES)}")
