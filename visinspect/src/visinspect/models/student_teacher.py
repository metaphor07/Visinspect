from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .backbones import ResNet18FeatureExtractor


@dataclass
class StudentTeacherConfig:
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-5
    pretrained: bool = True


class StudentNet(nn.Module):
    def __init__(self, out_channels: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.SiLU(),
            nn.Conv2d(64, 96, 3, 2, 1), nn.BatchNorm2d(96), nn.SiLU(),
            nn.Conv2d(96, out_channels, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StudentTeacherModel:
    def __init__(self, config: StudentTeacherConfig, device: torch.device):
        self.config = config
        self.device = device
        self.teacher = ResNet18FeatureExtractor(pretrained=config.pretrained).to(device).eval()
        self.student = StudentNet(128).to(device)
        self.image_threshold: float | None = None
        self.pixel_threshold: float | None = None

    def _teacher_feature(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            f2, _ = self.teacher(images)
            return F.normalize(f2, dim=1)

    def fit(self, loader: DataLoader) -> list[float]:
        self.student.train()
        opt = torch.optim.AdamW(self.student.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay)
        history = []
        for _ in range(self.config.epochs):
            total = 0.0
            n = 0
            for batch in loader:
                images = batch["image"].to(self.device)
                target = self._teacher_feature(images)
                pred = F.normalize(self.student(images), dim=1)
                loss = F.mse_loss(pred, target)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += float(loss.item()) * images.size(0)
                n += images.size(0)
            history.append(total / max(1, n))
        self.student.eval()
        return history

    @torch.inference_mode()
    def predict_batch(self, images: torch.Tensor, output_size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        images = images.to(self.device)
        target = self._teacher_feature(images)
        pred = F.normalize(self.student(images), dim=1)
        discrepancy = (target - pred).pow(2).mean(dim=1)
        maps = F.interpolate(discrepancy[:, None], size=output_size, mode="bilinear", align_corners=False)[:, 0]
        image_scores = maps.flatten(1).amax(dim=1)
        return image_scores.cpu(), maps.cpu()

    def save(self, path: str | Path) -> None:
        torch.save({
            "config": self.config.__dict__,
            "student": self.student.state_dict(),
            "image_threshold": self.image_threshold,
            "pixel_threshold": self.pixel_threshold,
        }, path)

    @classmethod
    def load(cls, path: str | Path, device: torch.device) -> "StudentTeacherModel":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(StudentTeacherConfig(**payload["config"]), device)
        model.student.load_state_dict(payload["student"])
        model.student.eval()
        model.image_threshold = payload.get("image_threshold")
        model.pixel_threshold = payload.get("pixel_threshold")
        return model


class StudentTeacherExport(nn.Module):
    def __init__(self, model: StudentTeacherModel):
        super().__init__()
        self.teacher = model.teacher
        self.student = model.student

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f2, _ = self.teacher(x)
        target = F.normalize(f2, dim=1)
        pred = F.normalize(self.student(x), dim=1)
        return (target - pred).pow(2).mean(dim=1, keepdim=True)
