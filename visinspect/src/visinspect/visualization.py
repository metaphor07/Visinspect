from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def save_overlay(image_path: str, anomaly_map: np.ndarray, output_path: str | Path,
                 threshold: float | None = None, gt_mask: np.ndarray | None = None) -> None:
    image = np.asarray(Image.open(image_path).convert("RGB"))
    h, w = image.shape[:2]
    amap = cv2.resize(anomaly_map.astype(np.float32), (w, h))
    amin, amax = float(amap.min()), float(amap.max())
    norm = (amap - amin) / max(1e-8, amax - amin)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = (0.60 * image + 0.40 * heat).clip(0, 255).astype(np.uint8)

    if threshold is not None:
        mask = (amap >= threshold).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)
    if gt_mask is not None:
        gt = cv2.resize(gt_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) * 255
        contours, _ = cv2.findContours(gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(out)
