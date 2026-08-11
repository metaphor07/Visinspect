import numpy as np

from visinspect.evaluation.metrics import classification_metrics, segmentation_metrics


def test_metrics_are_bounded():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    m = classification_metrics(labels, scores, 0.5)
    assert m["auroc"] == 1.0
    masks = np.zeros((2, 16, 16), dtype=np.uint8)
    masks[1, 4:8, 4:8] = 1
    maps = masks.astype(np.float32) * 0.9 + 0.05
    p = segmentation_metrics(masks, maps, 0.5)
    assert 0.0 <= p["iou"] <= 1.0
    assert 0.0 <= p["dice"] <= 1.0
