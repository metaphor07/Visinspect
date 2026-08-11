from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def base_image(rng: np.random.Generator, size: int) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size]
    texture = 150 + 18 * np.sin(x / 10.0) + 12 * np.cos(y / 15.0)
    texture += rng.normal(0, 4, (size, size))
    rgb = np.stack([texture + 8, texture, texture - 6], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def make_defect(image: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    kind = rng.choice(["scratch", "spot", "chip"])
    out = image.copy()
    if kind == "scratch":
        p1 = (int(rng.integers(w//5, 2*w//5)), int(rng.integers(h//5, 4*h//5)))
        p2 = (int(rng.integers(3*w//5, 4*w//5)), int(rng.integers(h//5, 4*h//5)))
        thickness = int(rng.integers(3, 7))
        cv2.line(mask, p1, p2, 255, thickness)
    elif kind == "spot":
        center = (int(rng.integers(w//4, 3*w//4)), int(rng.integers(h//4, 3*h//4)))
        radius = int(rng.integers(8, 18))
        cv2.circle(mask, center, radius, 255, -1)
    else:
        x = int(rng.integers(w//4, 3*w//4)); y = int(rng.integers(h//4, 3*h//4))
        pts = np.array([[x-10,y-5],[x+6,y-14],[x+16,y+4],[x+2,y+15],[x-14,y+8]], np.int32)
        cv2.fillPoly(mask, [pts], 255)
    out[mask > 0] = np.clip(out[mask > 0].astype(np.int16) - np.array([80, 35, 20]), 0, 255).astype(np.uint8)
    return out, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="data/demo_mvtec")
    ap.add_argument("--category", default="widget")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--train", type=int, default=36)
    ap.add_argument("--test-good", type=int, default=12)
    ap.add_argument("--test-defect", type=int, default=18)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    root = Path(args.output) / args.category
    for p in [root/'train'/'good', root/'test'/'good', root/'test'/'defect', root/'ground_truth'/'defect']:
        p.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for i in range(args.train):
        Image.fromarray(base_image(rng, args.size)).save(root/'train'/'good'/f'{i:03d}.png')
    for i in range(args.test_good):
        Image.fromarray(base_image(rng, args.size)).save(root/'test'/'good'/f'{i:03d}.png')
    for i in range(args.test_defect):
        image, mask = make_defect(base_image(rng, args.size), rng)
        Image.fromarray(image).save(root/'test'/'defect'/f'{i:03d}.png')
        Image.fromarray(mask).save(root/'ground_truth'/'defect'/f'{i:03d}_mask.png')
    print(f"Created demo dataset at {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
