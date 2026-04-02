from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_kernel(values, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(values, device=device, dtype=dtype).view(1, 1, 3, 3)


def _rgb_to_gray(images: torch.Tensor) -> torch.Tensor:
    if images.shape[1] == 1:
        return images
    weights = images.new_tensor([0.2989, 0.5870, 0.1140]).view(1, 3, 1, 1)
    return (images * weights).sum(dim=1, keepdim=True)


@dataclass
class StructurePriorConfig:
    patch_size: int = 16
    alpha: float = 1.0
    beta: float = 0.7
    gamma: float = 0.5
    delta: float = 0.6
    eps: float = 1e-6


class StructurePrior(nn.Module):
    def __init__(self, cfg: StructurePriorConfig):
        super().__init__()
        self.cfg = cfg

    def _sobel(self, gray: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sobel_x = _make_kernel([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], gray.device, gray.dtype)
        sobel_y = _make_kernel([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], gray.device, gray.dtype)
        grad_x = F.conv2d(gray, sobel_x, padding=1)
        grad_y = F.conv2d(gray, sobel_y, padding=1)
        grad_mag = torch.sqrt(grad_x.square() + grad_y.square() + self.cfg.eps)
        return grad_x, grad_y, grad_mag

    def _laplacian(self, gray: torch.Tensor) -> torch.Tensor:
        laplace = _make_kernel([[0, 1, 0], [1, -4, 1], [0, 1, 0]], gray.device, gray.dtype)
        return F.conv2d(gray, laplace, padding=1).abs()

    def _local_variance(self, gray: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
        padding = kernel_size // 2
        mean = F.avg_pool2d(gray, kernel_size=kernel_size, stride=1, padding=padding)
        mean_sq = F.avg_pool2d(gray.square(), kernel_size=kernel_size, stride=1, padding=padding)
        return (mean_sq - mean.square()).clamp_min(0.0)

    def _line_response(self, gray: torch.Tensor) -> torch.Tensor:
        kernels = [
            [[-1, -1, -1], [2, 2, 2], [-1, -1, -1]],
            [[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]],
            [[2, -1, -1], [-1, 2, -1], [-1, -1, 2]],
            [[-1, -1, 2], [-1, 2, -1], [2, -1, -1]],
        ]
        responses = []
        for kernel in kernels:
            weight = _make_kernel(kernel, gray.device, gray.dtype)
            responses.append(F.conv2d(gray, weight, padding=1).abs())
        return torch.stack(responses, dim=0).amax(dim=0)

    def _direction_consistency(self, grad_x: torch.Tensor, grad_y: torch.Tensor, grad_mag: torch.Tensor) -> torch.Tensor:
        cos_theta = grad_x / (grad_mag + self.cfg.eps)
        sin_theta = grad_y / (grad_mag + self.cfg.eps)
        cos_mean = F.avg_pool2d(cos_theta, kernel_size=3, stride=1, padding=1)
        sin_mean = F.avg_pool2d(sin_theta, kernel_size=3, stride=1, padding=1)
        return torch.sqrt(cos_mean.square() + sin_mean.square() + self.cfg.eps)

    def _normalize(self, tensor: torch.Tensor) -> torch.Tensor:
        flat = tensor.flatten(2)
        min_v = flat.min(dim=-1, keepdim=True)[0].unsqueeze(-1)
        max_v = flat.max(dim=-1, keepdim=True)[0].unsqueeze(-1)
        return (tensor - min_v) / (max_v - min_v + self.cfg.eps)

    def _patch_pool(self, tensor: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(tensor, kernel_size=self.cfg.patch_size, stride=self.cfg.patch_size)

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        gray = _rgb_to_gray(images)
        grad_x, grad_y, edge_map = self._sobel(gray)
        high_frequency = 0.5 * self._laplacian(gray) + 0.5 * self._local_variance(gray)
        line_response = self._line_response(gray)
        direction_consistency = self._direction_consistency(grad_x, grad_y, edge_map)

        edge_map = self._normalize(edge_map)
        high_frequency = self._normalize(high_frequency)
        direction_consistency = self._normalize(direction_consistency)
        line_response = self._normalize(line_response)

        patch_edge = self._patch_pool(edge_map)
        patch_high_frequency = self._patch_pool(high_frequency)
        patch_direction_consistency = self._patch_pool(direction_consistency)
        patch_line_response = self._patch_pool(line_response)

        patch_importance = (
            self.cfg.alpha * patch_edge
            + self.cfg.beta * patch_high_frequency
            + self.cfg.gamma * patch_direction_consistency
            + self.cfg.delta * patch_line_response
        )
        patch_importance = self._normalize(patch_importance)

        return {
            "patch_scores": patch_importance,
            "patch_importance": patch_importance,
            "patch_edge": patch_edge,
            "patch_high_frequency": patch_high_frequency,
            "patch_direction_consistency": patch_direction_consistency,
            "patch_line_response": patch_line_response,
        }
