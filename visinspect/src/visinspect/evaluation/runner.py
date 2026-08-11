from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from .metrics import classification_metrics, quantile_threshold, segmentation_metrics


@dataclass
class Predictions:
    labels: np.ndarray
    scores: np.ndarray
    masks: np.ndarray
    maps: np.ndarray
    paths: list[str]
    latency_ms_per_image: float


def collect_predictions(model, loader: DataLoader, image_size: int) -> Predictions:
    labels, scores, masks, maps, paths = [], [], [], [], []
    total_time = 0.0
    total_images = 0
    for batch in loader:
        start = time.perf_counter()
        batch_scores, batch_maps = model.predict_batch(batch["image"], (image_size, image_size))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_time += time.perf_counter() - start
        total_images += len(batch_scores)
        labels.extend(batch["label"].cpu().numpy().tolist())
        scores.extend(batch_scores.numpy().tolist())
        masks.append(batch["mask"][:, 0].cpu().numpy())
        maps.append(batch_maps.numpy())
        paths.extend(list(batch["path"]))
    return Predictions(
        labels=np.asarray(labels, dtype=np.uint8),
        scores=np.asarray(scores, dtype=np.float32),
        masks=np.concatenate(masks, axis=0).astype(np.uint8),
        maps=np.concatenate(maps, axis=0).astype(np.float32),
        paths=paths,
        latency_ms_per_image=(1000.0 * total_time / max(1, total_images)),
    )


def calibrate_thresholds(model, val_loader: DataLoader, image_size: int, quantile: float = 0.995) -> tuple[float, float]:
    pred = collect_predictions(model, val_loader, image_size)
    image_thr = quantile_threshold(pred.scores, quantile)
    pixel_thr = quantile_threshold(pred.maps.reshape(-1), quantile)
    model.image_threshold = image_thr
    model.pixel_threshold = pixel_thr
    return image_thr, pixel_thr


def evaluate_predictions(pred: Predictions, image_threshold: float, pixel_threshold: float) -> dict:
    return {
        "image": classification_metrics(pred.labels, pred.scores, image_threshold),
        "pixel": segmentation_metrics(pred.masks, pred.maps, pixel_threshold),
        "latency_ms_per_image": pred.latency_ms_per_image,
        "num_images": int(len(pred.labels)),
    }
