from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ChannelPromptDisentangler(nn.Module):
    """Learn complementary structure and appearance masks for each stem channel."""

    def __init__(self, channels: int, tau: float = 0.1):
        super().__init__()
        self.tau = tau
        self.prompt = nn.Parameter(torch.randn(2, channels, 1, 1) * 0.02)

    def forward(self, feat: torch.Tensor):
        masks = torch.softmax(self.prompt / self.tau, dim=0)
        return feat * masks[0], feat * masks[1], masks


class SharedProjector(nn.Module):
    """
    Retained for compatibility with the original training checkpoints.
    """

    def __init__(self, in_channels: int, out_dim: int = 1024):
        super().__init__()
        hidden = max(in_channels // 8, 8)
        self.conv = nn.Conv2d(in_channels, hidden, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(hidden)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((16, 16))
        self.fc = nn.Linear(hidden * 16 * 16, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x, inplace=True)
        x = self.pool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return F.normalize(x, dim=1)


class AdaptiveStyleIntegrator(nn.Module):
    """
    Dynamically inject style into structure features.
    The module predicts:
    - a sample-wise global style strength
    - a channel-wise style gate
    - a spatial gate highlighting where style can help
    """

    def __init__(
        self,
        channels: int,
        hidden_ratio: int = 4,
        max_style_scale: float = 0.35,
    ):
        super().__init__()
        hidden = max(channels // hidden_ratio, 16)

        self.style_norm = nn.InstanceNorm2d(channels, affine=False)
        self.max_style_scale = max_style_scale

        self.context_mlp = nn.Sequential(
            nn.Linear(channels * 3, channels),
            nn.LayerNorm(channels),
            nn.GELU(),
            nn.Linear(channels, hidden),
            nn.GELU(),
        )
        self.channel_gate = nn.Sequential(
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )
        self.sample_strength = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

        self.spatial_gate = nn.Sequential(
            nn.Conv2d(3, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.residual_refine = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

    def forward(self, f_struct: torch.Tensor, f_style: torch.Tensor) -> Dict[str, torch.Tensor]:
        struct_gap = F.adaptive_avg_pool2d(f_struct, 1).flatten(1)
        style_gap = F.adaptive_avg_pool2d(f_style, 1).flatten(1)
        delta_gap = torch.abs(struct_gap - style_gap)

        context = torch.cat([struct_gap, style_gap, delta_gap], dim=1)
        context = self.context_mlp(context)

        channel_gate = self.channel_gate(context).view(f_struct.size(0), f_struct.size(1), 1, 1)
        style_strength = self.sample_strength(context) * self.max_style_scale

        spatial_input = torch.cat(
            [
                f_struct.mean(dim=1, keepdim=True),
                f_style.mean(dim=1, keepdim=True),
                torch.abs(f_struct - f_style).mean(dim=1, keepdim=True),
            ],
            dim=1,
        )
        spatial_gate = self.spatial_gate(spatial_input)

        style_residual = self.style_norm(f_style)
        style_residual = channel_gate * spatial_gate * style_residual
        style_residual = self.residual_refine(style_residual)
        fused = f_struct + style_strength.view(-1, 1, 1, 1) * style_residual

        return {
            "fused": fused,
            "style_residual": style_residual,
            "style_strength": style_strength,
            "style_channel_gate": channel_gate,
            "style_spatial_gate": spatial_gate,
        }


class SGASR(nn.Module):
    """EfficientNet-B3 with channel prompts and adaptive style residual fusion."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True,
                 prompt_tau: float = 0.1, max_style_scale: float = 0.35):
        super().__init__()
        weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        base = models.efficientnet_b3(weights=weights)
        channels = base.features[0][0].out_channels
        self.stem = base.features[0]
        self.features_tail = nn.Sequential(*list(base.features.children())[1:])
        self.avgpool = base.avgpool
        self.classifier_dropout = base.classifier[0]
        self.cls_head = nn.Linear(base.classifier[1].in_features, num_classes)
        self.disentangler = ChannelPromptDisentangler(channels, prompt_tau)
        # Keep the original parameter layout and initialization order.
        self.projector = SharedProjector(channels)
        self.style_integrator = AdaptiveStyleIntegrator(channels, max_style_scale=max_style_scale)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        stem = self.stem(x)
        structure, style, masks = self.disentangler(stem)
        fusion = self.style_integrator(structure, style)
        features = self.features_tail(fusion["fused"])
        pooled = self.avgpool(features).flatten(1)
        logits = self.cls_head(self.classifier_dropout(pooled))
        return {"cls_logits": logits, "prompt_probs": masks, **fusion}


def sgasr_loss(outputs, labels, class_weights, budget_weight=0.05, target=0.18):
    """Class-weighted cross entropy and the batch-mean style budget."""
    classification = F.cross_entropy(outputs["cls_logits"], labels, weight=class_weights)
    budget = (outputs["style_strength"].mean() - target).square()
    return classification + budget_weight * budget
