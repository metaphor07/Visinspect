from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .backbones import build_patch_backbone


@dataclass
class PatchCoreConfig:
    backbone: str = "resnet18"
    coreset_ratio: float = 0.1
    max_memory: int = 1500
    projection_dim: int = 128
    nn_chunk: int = 2048
    pretrained: bool = True


class PatchCoreModel:
    def __init__(self, config: PatchCoreConfig, device: torch.device):
        self.config = config
        self.device = device
        self.backbone = build_patch_backbone(config.backbone, config.pretrained).to(device).eval()
        self.memory_bank: torch.Tensor | None = None
        self.image_threshold: float | None = None
        self.pixel_threshold: float | None = None

    @torch.inference_mode()
    def _features(self, images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        feat = self.backbone.patch_features(images.to(self.device))
        b, c, h, w = feat.shape
        patches = feat.permute(0, 2, 3, 1).reshape(-1, c)
        patches = F.normalize(patches, dim=1)
        return patches, (h, w)

    def fit(self, loader: DataLoader) -> None:
        chunks = []
        for batch in loader:
            patches, _ = self._features(batch["image"])
            chunks.append(patches.cpu())
        all_patches = torch.cat(chunks, dim=0)
        target = min(self.config.max_memory, max(1, int(len(all_patches) * self.config.coreset_ratio)))
        self.memory_bank = approximate_coreset(all_patches, target, self.config.projection_dim).to(self.device)

    @torch.inference_mode()
    def predict_batch(self, images: torch.Tensor, output_size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.memory_bank is None:
            raise RuntimeError("PatchCore must be fit before prediction.")
        b = images.shape[0]
        patches, (h, w) = self._features(images)
        mins = []
        for start in range(0, len(patches), self.config.nn_chunk):
            q = patches[start:start + self.config.nn_chunk]
            distances = torch.cdist(q, self.memory_bank)
            mins.append(distances.min(dim=1).values)
        patch_scores = torch.cat(mins).view(b, h, w)
        maps = F.interpolate(patch_scores[:, None], size=output_size, mode="bilinear", align_corners=False)[:, 0]
        image_scores = maps.flatten(1).amax(dim=1)
        return image_scores.cpu(), maps.cpu()

    def save(self, path: str | Path) -> None:
        if self.memory_bank is None:
            raise RuntimeError("Nothing to save; fit the model first.")
        payload = {
            "config": self.config.__dict__,
            "memory_bank": self.memory_bank.cpu(),
            "image_threshold": self.image_threshold,
            "pixel_threshold": self.pixel_threshold,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, device: torch.device) -> "PatchCoreModel":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(PatchCoreConfig(**payload["config"]), device)
        model.memory_bank = payload["memory_bank"].to(device)
        model.image_threshold = payload.get("image_threshold")
        model.pixel_threshold = payload.get("pixel_threshold")
        return model


def approximate_coreset(features: torch.Tensor, target: int, projection_dim: int, seed: int = 42) -> torch.Tensor:
    if target >= len(features):
        return features
    g = torch.Generator().manual_seed(seed)
    candidate_count = min(len(features), max(target * 6, 6000))
    candidate_idx = torch.randperm(len(features), generator=g)[:candidate_count]
    candidates = features[candidate_idx]
    d = candidates.shape[1]
    proj_dim = min(projection_dim, d)
    projection = torch.randn(d, proj_dim, generator=g) / (proj_dim ** 0.5)
    projected = candidates @ projection
    selected = [torch.randint(candidate_count, (1,), generator=g).item()]
    min_dist = torch.full((candidate_count,), float("inf"))
    for _ in range(1, target):
        last = projected[selected[-1]][None]
        dist = torch.linalg.vector_norm(projected - last, dim=1)
        min_dist = torch.minimum(min_dist, dist)
        selected.append(int(torch.argmax(min_dist).item()))
    return candidates[selected]
