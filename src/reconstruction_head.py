from typing import Iterable, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNormAct(nn.Module):
    def __init__(self, c1: int, c2: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=kernel_size, stride=1, padding=padding, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualRefineBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = ConvNormAct(channels, channels)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.conv2(x)
        return self.act(x + residual)


class PredictionBranch(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvNormAct(in_channels, hidden_channels),
            ResidualRefineBlock(hidden_channels),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MultiScaleReconstructionHead(nn.Module):
    def __init__(
        self,
        in_channels: Iterable[int],
        hidden_dim: int = 256,
        image_out_channels: int = 3,
    ):
        super().__init__()
        in_channels = list(in_channels)
        if len(in_channels) != 3:
            raise ValueError("Expected exactly 3 feature maps for reconstruction head.")

        self.lateral = nn.ModuleList([nn.Conv2d(c, hidden_dim, kernel_size=1) for c in in_channels])
        self.fuse_mid = ConvNormAct(hidden_dim * 2, hidden_dim)
        self.fuse_low = ConvNormAct(hidden_dim * 2, hidden_dim)
        self.mid_refine = ResidualRefineBlock(hidden_dim)
        self.low_refine = ResidualRefineBlock(hidden_dim)

        trunk_dim = hidden_dim // 2
        self.shared_trunk = nn.Sequential(
            ConvNormAct(hidden_dim, hidden_dim),
            ResidualRefineBlock(hidden_dim),
            ConvNormAct(hidden_dim, trunk_dim),
            ResidualRefineBlock(trunk_dim),
        )

        branch_hidden = max(64, trunk_dim)
        self.image_branch = PredictionBranch(trunk_dim, branch_hidden, image_out_channels)

    def _top_down_fuse(self, features: List[torch.Tensor]) -> torch.Tensor:
        f1, f2, f3 = [layer(feat) for layer, feat in zip(self.lateral, features)]

        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f2_fused = self.fuse_mid(torch.cat([f2, f3_up], dim=1))
        f2_fused = self.mid_refine(f2_fused)

        f2_up = F.interpolate(f2_fused, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        f1_fused = self.fuse_low(torch.cat([f1, f2_up], dim=1))
        f1_fused = self.low_refine(f1_fused)
        return self.shared_trunk(f1_fused)

    def _resize_output(self, tensor: torch.Tensor, output_size: Tuple[int, int]) -> torch.Tensor:
        if tensor.shape[-2:] != output_size:
            tensor = F.interpolate(tensor, size=output_size, mode="bilinear", align_corners=False)
        return tensor

    def forward(self, features: List[torch.Tensor], output_size: Tuple[int, int]) -> torch.Tensor:
        shared = self._top_down_fuse(features)
        image = self.image_branch(shared)
        return self._resize_output(image, output_size)
