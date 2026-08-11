from __future__ import annotations

from torch.utils.data import DataLoader

from visinspect.data import MVTecDataset
from .runner import collect_predictions, evaluate_predictions

CORRUPTIONS = ["brightness_low", "brightness_high", "contrast", "blur", "noise", "jpeg"]


def run_robustness(model, data_root, category: str, image_size: int, batch_size: int,
                   image_threshold: float, pixel_threshold: float, workers: int = 0, severity: int = 3) -> dict:
    results = {}
    for corruption in CORRUPTIONS:
        ds = MVTecDataset(data_root, category, "test", size=image_size, corruption=corruption, severity=severity)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)
        pred = collect_predictions(model, loader, image_size)
        results[corruption] = evaluate_predictions(pred, image_threshold, pixel_threshold)
    return results
