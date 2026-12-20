#!/usr/bin/env python3
"""Build the pre-indexed demo database for 'lens-local serve --demo'.

Reads demo_photos/ (skipping symlinks), embeds every photo with the chosen
profile (default: fast, real clip-ViT-B-32), and writes demo.db. Stored paths
are relative (demo_photos/<file>) so the database works wherever the project
folder lives, including inside the Docker image.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lens_local.connectors.base import mtime_iso, scan_images, sha256_file  # noqa: E402
from lens_local.embedder import create_embedder  # noqa: E402
from lens_local.index import LocalVectorIndex  # noqa: E402
from lens_local.models import PhotoItem  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", default=str(ROOT / "demo_photos"))
    parser.add_argument("--db", default=str(ROOT / "demo.db"))
    parser.add_argument("--profile", default="fast", choices=("fast", "accurate", "mock"))
    args = parser.parse_args()

    photos = Path(args.photos).resolve()
    db = Path(args.db)
    if db.exists():
        db.unlink()
    items = []
    for path in scan_images(photos):
        if path.is_symlink() or any(p.is_symlink() for p in path.parents if p != p.parent):
            continue
        items.append(
            PhotoItem(
                source="demo",
                external_id=path.name,
                local_path=Path(photos.name) / path.name,
                display_name=path.name,
                sha256=sha256_file(path),
                modified_at=mtime_iso(path),
            )
        )
    if not items:
        print(f"No photos found in {photos}", file=sys.stderr)
        return 1

    # Embed from the real file location while storing a portable relative path.
    real_paths = {item.external_id: photos / item.external_id for item in items}
    embedder = create_embedder(args.profile)

    class _Relocating:
        profile = embedder.profile

        def embed_image(self, stored: Path):
            return embedder.embed_image(real_paths[Path(stored).name])

        def embed_text(self, query: str):
            return embedder.embed_text(query)

    index = LocalVectorIndex(db)
    stats = index.index_items(items, _Relocating())
    print(f"Indexed {stats.total_photos} demo photos with profile '{stats.profile}' ({stats.model_id}) into {db.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
