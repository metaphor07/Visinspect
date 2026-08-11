from __future__ import annotations

import io
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Sample:
    image_path: Path
    mask_path: Path | None
    label: int
    defect_type: str


def image_transform(size: int) -> Callable:
    return transforms.Compose([
        transforms.Resize((size, size), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def mask_transform(size: int) -> Callable:
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.PILToTensor(),
    ])


class MVTecDataset(Dataset):
    def __init__(self, root: str | Path, category: str, split: str, size: int = 224,
                 normal_only: bool = False, corruption: str | None = None, severity: int = 1):
        self.root = Path(root)
        self.category = category
        self.split = split
        self.size = size
        self.normal_only = normal_only
        self.corruption = corruption
        self.severity = severity
        self.samples = self._scan()
        if not self.samples:
            raise FileNotFoundError(
                f"No images found for category='{category}', split='{split}' under {self.root}. "
                "Expected MVTec AD layout: <root>/<category>/train/good and test/<defect_type>."
            )
        self.img_tf = image_transform(size)
        self.mask_tf = mask_transform(size)

    def _scan(self) -> list[Sample]:
        base = self.root / self.category / self.split
        if not base.exists():
            return []
        samples: list[Sample] = []
        for defect_dir in sorted([p for p in base.iterdir() if p.is_dir()]):
            defect = defect_dir.name
            if self.normal_only and defect != "good":
                continue
            for image_path in sorted(p for p in defect_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
                label = 0 if defect == "good" else 1
                mask_path = None
                if label == 1:
                    candidate = self.root / self.category / "ground_truth" / defect / f"{image_path.stem}_mask.png"
                    mask_path = candidate if candidate.exists() else None
                samples.append(Sample(image_path, mask_path, label, defect))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        image = Image.open(sample.image_path).convert("RGB")
        if self.corruption:
            image = apply_corruption(image, self.corruption, self.severity)
        image_t = self.img_tf(image)
        if sample.mask_path:
            mask = Image.open(sample.mask_path).convert("L")
            mask_t = (self.mask_tf(mask).float() / 255.0 > 0.5).float()
        else:
            mask_t = torch.zeros((1, self.size, self.size), dtype=torch.float32)
        return {
            "image": image_t,
            "mask": mask_t,
            "label": torch.tensor(sample.label, dtype=torch.long),
            "path": str(sample.image_path),
            "defect_type": sample.defect_type,
        }


class SubsetView(Dataset):
    def __init__(self, dataset: Dataset, indices: list[int]):
        self.dataset = dataset
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.dataset[self.indices[idx]]


def split_normal_dataset(dataset: Dataset, val_fraction: float, seed: int):
    indices = list(range(len(dataset)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    n_val = max(1, int(round(len(indices) * val_fraction))) if len(indices) > 1 else 0
    val_idx = indices[:n_val]
    train_idx = indices[n_val:] or indices
    return SubsetView(dataset, train_idx), SubsetView(dataset, val_idx or train_idx[:1])


def apply_corruption(image: Image.Image, kind: str, severity: int = 1) -> Image.Image:
    s = max(1, min(5, int(severity)))
    if kind == "brightness_low":
        return ImageEnhance.Brightness(image).enhance([0.8, 0.65, 0.5, 0.35, 0.25][s - 1])
    if kind == "brightness_high":
        return ImageEnhance.Brightness(image).enhance([1.15, 1.3, 1.5, 1.7, 2.0][s - 1])
    if kind == "contrast":
        return ImageEnhance.Contrast(image).enhance([0.85, 0.7, 0.55, 0.4, 0.25][s - 1])
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=[0.6, 1.0, 1.5, 2.2, 3.0][s - 1]))
    arr = np.asarray(image).astype(np.float32)
    if kind == "noise":
        sigma = [5, 10, 15, 22, 30][s - 1]
        arr = np.clip(arr + np.random.normal(0, sigma, arr.shape), 0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    if kind == "jpeg":
        quality = [80, 60, 45, 30, 18][s - 1]
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(f"Unsupported corruption: {kind}")


def denormalize(t: torch.Tensor) -> np.ndarray:
    x = t.detach().cpu().clone()
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    x = (x * std + mean).clamp(0, 1)
    return (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
