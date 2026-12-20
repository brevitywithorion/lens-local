"""Generate the synthetic sample photo pack for lens-local.

Every image is drawn procedurally with Pillow. No real or personal photos are used.
Run from the repo root: python scripts/generate_sample_photos.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

OUT_DIR = Path(__file__).resolve().parent.parent / "sample_photos"
W, H = 320, 240


def _gradient(img: Image.Image, top: tuple[int, int, int], bottom: tuple[int, int, int], y0: int = 0, y1: int | None = None) -> None:
    draw = ImageDraw.Draw(img)
    y1 = H if y1 is None else y1
    span = max(1, y1 - y0 - 1)
    for y in range(y0, y1):
        t = (y - y0) / span
        color = tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3))
        draw.line([(0, y), (W, y)], fill=color)


def sunset_ocean() -> Image.Image:
    img = Image.new("RGB", (W, H))
    _gradient(img, (255, 150, 70), (240, 90, 80), 0, 140)
    _gradient(img, (40, 90, 170), (15, 45, 110), 140, H)
    d = ImageDraw.Draw(img)
    d.ellipse([125, 95, 195, 165], fill=(255, 220, 90))
    for y in range(150, H, 14):
        d.line([(90, y), (230, y)], fill=(255, 190, 110), width=2)
    return img


def yellow_school_bus() -> Image.Image:
    img = Image.new("RGB", (W, H), (150, 200, 235))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 180, W, H], fill=(90, 90, 95))
    d.rounded_rectangle([30, 70, 290, 185], radius=12, fill=(245, 200, 20))
    for x in range(50, 230, 45):
        d.rectangle([x, 90, x + 32, 125], fill=(40, 60, 80))
    d.rectangle([245, 90, 280, 150], fill=(40, 60, 80))
    d.rectangle([30, 140, 290, 150], fill=(20, 20, 20))
    d.ellipse([60, 165, 105, 210], fill=(25, 25, 25))
    d.ellipse([220, 165, 265, 210], fill=(25, 25, 25))
    return img


def paper_receipt() -> Image.Image:
    img = Image.new("RGB", (W, H), (120, 85, 55))
    d = ImageDraw.Draw(img)
    d.polygon([(95, 15), (225, 15), (228, 228), (92, 228)], fill=(245, 244, 238))
    d.text((125, 28), "RECEIPT", fill=(40, 40, 40))
    rng = random.Random(7)
    y = 55
    while y < 200:
        d.line([(108, y), (108 + rng.randint(60, 95), y)], fill=(90, 90, 90), width=2)
        d.line([(195, y), (212, y)], fill=(90, 90, 90), width=2)
        y += 13
    d.line([(108, 208), (212, 208)], fill=(30, 30, 30), width=3)
    return img


def green_forest_trail() -> Image.Image:
    img = Image.new("RGB", (W, H), (120, 180, 110))
    d = ImageDraw.Draw(img)
    d.polygon([(140, 90), (180, 90), (260, H), (60, H)], fill=(150, 115, 70))
    rng = random.Random(3)
    for x in list(range(10, 130, 30)) + list(range(200, 320, 30)):
        top = rng.randint(10, 40)
        d.rectangle([x + 10, 140, x + 18, 200], fill=(90, 60, 35))
        d.polygon([(x, 150), (x + 14, top), (x + 28, 150)], fill=(25, rng.randint(100, 140), 40))
        d.polygon([(x - 4, 180), (x + 14, top + 30), (x + 32, 180)], fill=(20, rng.randint(90, 130), 35))
    return img


def red_brick_house() -> Image.Image:
    img = Image.new("RGB", (W, H), (140, 195, 235))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 200, W, H], fill=(80, 150, 70))
    d.rectangle([60, 100, 260, 205], fill=(175, 60, 45))
    for y in range(100, 205, 12):
        d.line([(60, y), (260, y)], fill=(120, 40, 30))
        offset = 0 if (y // 12) % 2 == 0 else 12
        for x in range(60 + offset, 260, 24):
            d.line([(x, y), (x, y + 12)], fill=(120, 40, 30))
    d.polygon([(45, 102), (160, 40), (275, 102)], fill=(70, 60, 60))
    d.rectangle([145, 150, 180, 205], fill=(80, 45, 25))
    d.rectangle([80, 125, 115, 160], fill=(190, 220, 240))
    d.rectangle([205, 125, 240, 160], fill=(190, 220, 240))
    return img


def night_city_skyline() -> Image.Image:
    img = Image.new("RGB", (W, H))
    _gradient(img, (8, 10, 30), (25, 28, 60))
    d = ImageDraw.Draw(img)
    d.ellipse([250, 20, 285, 55], fill=(235, 235, 210))
    rng = random.Random(11)
    x = 0
    while x < W:
        bw = rng.randint(28, 50)
        bh = rng.randint(70, 160)
        d.rectangle([x, H - bh, x + bw, H], fill=(18, 20, 38))
        for wy in range(H - bh + 8, H - 8, 14):
            for wx in range(x + 5, x + bw - 6, 11):
                if rng.random() < 0.6:
                    d.rectangle([wx, wy, wx + 5, wy + 7], fill=(255, 215, 110))
        x += bw + 3
    return img


def blue_coffee_mug() -> Image.Image:
    img = Image.new("RGB", (W, H), (225, 215, 195))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 170, W, H], fill=(170, 140, 105))
    d.ellipse([90, 150, 235, 185], fill=(200, 190, 170))
    d.rounded_rectangle([100, 60, 225, 175], radius=14, fill=(30, 90, 200))
    d.arc([205, 80, 270, 150], start=270, end=90, fill=(30, 90, 200), width=12)
    d.ellipse([108, 56, 218, 78], fill=(70, 40, 25))
    for sx in (140, 165, 190):
        d.arc([sx - 8, 20, sx + 8, 55], start=90, end=270, fill=(240, 240, 240), width=3)
    return img


def snowy_mountain_peak() -> Image.Image:
    img = Image.new("RGB", (W, H))
    _gradient(img, (120, 175, 230), (200, 220, 240))
    d = ImageDraw.Draw(img)
    d.polygon([(0, 220), (110, 70), (220, 220)], fill=(110, 120, 140))
    d.polygon([(80, 110), (110, 70), (142, 112), (125, 100), (110, 115), (95, 100)], fill=(245, 248, 252))
    d.polygon([(150, 230), (240, 40), (320, 230)], fill=(95, 105, 130))
    d.polygon([(205, 105), (240, 40), (278, 108), (262, 92), (245, 112), (228, 90)], fill=(250, 252, 255))
    d.rectangle([0, 215, W, H], fill=(238, 242, 248))
    return img


SCENES = {
    "sunset_ocean.png": (sunset_ocean, "Orange sunset over a blue ocean"),
    "yellow_school_bus.png": (yellow_school_bus, "Yellow school bus on a road"),
    "paper_receipt.png": (paper_receipt, "White paper receipt on a wooden desk"),
    "green_forest_trail.png": (green_forest_trail, "Dirt trail through a green forest"),
    "red_brick_house.png": (red_brick_house, "Red brick house with a dark roof"),
    "night_city_skyline.png": (night_city_skyline, "City skyline lit up at night"),
    "blue_coffee_mug.png": (blue_coffee_mug, "Blue coffee mug on a table"),
    "snowy_mountain_peak.png": (snowy_mountain_peak, "Snowy mountain peak under a pale sky"),
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, (fn, description) in SCENES.items():
        fn().save(OUT_DIR / name, format="PNG", optimize=True)
        manifest.append({"file": name, "description": description, "synthetic": True})
    (OUT_DIR / "manifest.json").write_text(
        json.dumps({"generator": "scripts/generate_sample_photos.py", "photos": manifest}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(manifest)} synthetic photos to {OUT_DIR}")


if __name__ == "__main__":
    main()
