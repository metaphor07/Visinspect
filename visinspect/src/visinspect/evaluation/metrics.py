from __future__ import annotations

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan")


def safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(average_precision_score(y_true, y_score)) if np.any(y_true == 1) else float("nan")


def classification_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (scores >= threshold).astype(np.uint8)
    return {
        "auroc": safe_auc(labels, scores),
        "average_precision": safe_ap(labels, scores),
        "threshold": float(threshold),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "f1": float(f1_score(labels, pred, zero_division=0)),
    }


def segmentation_metrics(masks: np.ndarray, maps: np.ndarray, threshold: float) -> dict[str, float]:
    y = masks.reshape(-1).astype(np.uint8)
    s = maps.reshape(-1)
    pred = (s >= threshold).astype(np.uint8)
    inter = float(np.logical_and(pred == 1, y == 1).sum())
    union = float(np.logical_or(pred == 1, y == 1).sum())
    denom = float((pred == 1).sum() + (y == 1).sum())
    return {
        "pixel_auroc": safe_auc(y, s),
        "pixel_average_precision": safe_ap(y, s),
        "pixel_threshold": float(threshold),
        "iou": inter / union if union else 1.0,
        "dice": (2.0 * inter) / denom if denom else 1.0,
        "aupro_0_30": aupro(masks, maps, max_fpr=0.30),
    }


def aupro(masks: np.ndarray, maps: np.ndarray, max_fpr: float = 0.30, num_thresholds: int = 80) -> float:
    masks = masks.astype(np.uint8)
    normal_pixels = masks == 0
    total_normal = int(normal_pixels.sum())
    if total_normal == 0 or masks.sum() == 0:
        return float("nan")

    thresholds = np.linspace(float(maps.max()), float(maps.min()), num_thresholds)
    fprs: list[float] = []
    pros: list[float] = []

    components: list[tuple[int, np.ndarray]] = []
    for i, mask in enumerate(masks):
        n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        for comp_id in range(1, n):
            components.append((i, labels == comp_id))
    if not components:
        return float("nan")

    for thr in thresholds:
        pred = maps >= thr
        fp = int(np.logical_and(pred, normal_pixels).sum())
        fpr = fp / total_normal
        overlaps = []
        for image_idx, region in components:
            overlaps.append(float(np.logical_and(pred[image_idx], region).sum()) / float(region.sum()))
        fprs.append(fpr)
        pros.append(float(np.mean(overlaps)))

    fprs = np.asarray(fprs)
    pros = np.asarray(pros)
    keep = fprs <= max_fpr
    if keep.sum() < 2:
        return 0.0
    x = fprs[keep]
    y = pros[keep]
    order = np.argsort(x)
    x, y = x[order], y[order]
    x = np.concatenate([[0.0], x, [max_fpr]])
    y = np.concatenate([[y[0]], y, [y[-1]]])
    return float(np.trapezoid(y, x) / max_fpr)


def quantile_threshold(scores: np.ndarray, quantile: float = 0.995) -> float:
    return float(np.quantile(scores.astype(np.float64), quantile))
