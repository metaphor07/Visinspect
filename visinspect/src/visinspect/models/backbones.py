from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18FeatureExtractor(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        self.stem = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool)
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.layer1(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        return f2, f3

    @torch.no_grad()
    def patch_features(self, x: torch.Tensor) -> torch.Tensor:
        f2, f3 = self(x)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        feat = torch.cat([f2, f3], dim=1)
        feat = F.avg_pool2d(feat, kernel_size=3, stride=1, padding=1)
        return feat


class DINOv2FeatureExtractor(nn.Module):
    def __init__(self, model_name: str = "dinov2_vits14"):
        super().__init__()
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def patch_features(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.model.get_intermediate_layers(x, n=1, reshape=True)[0]
        return tokens


def build_patch_backbone(name: str, pretrained: bool = True) -> nn.Module:
    if name == "resnet18":
        return ResNet18FeatureExtractor(pretrained=pretrained)
    if name == "dinov2_vits14":
        return DINOv2FeatureExtractor("dinov2_vits14")
    raise ValueError(f"Unsupported backbone: {name}")
