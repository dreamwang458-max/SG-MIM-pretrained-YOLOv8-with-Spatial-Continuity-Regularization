from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PretrainLossConfig:
    lambda_img: float = 1.0
    loss_type: str = "l1"
    eps: float = 1e-6


class MaskedReconstructionLoss(nn.Module):
    def __init__(self, cfg: PretrainLossConfig):
        super().__init__()
        self.cfg = cfg

    def _safe_mean(self, loss_map: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        denom = weight.sum().clamp_min(self.cfg.eps)
        return (loss_map * weight).sum() / denom

    def _loss_map(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss_type = self.cfg.loss_type.lower()
        if loss_type == "l2":
            return F.mse_loss(prediction, target, reduction="none")
        if loss_type == "l1":
            return F.l1_loss(prediction, target, reduction="none")
        raise ValueError(f"Unsupported loss_type: {self.cfg.loss_type}")

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        pixel_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if pixel_mask is None:
            pixel_mask = torch.ones(
                target.shape[0],
                1,
                target.shape[-2],
                target.shape[-1],
                device=target.device,
                dtype=target.dtype,
            )
        else:
            pixel_mask = pixel_mask.to(device=target.device, dtype=target.dtype)

        loss_map = self._loss_map(prediction, target)
        loss_img = self._safe_mean(loss_map, pixel_mask.expand_as(loss_map))
        loss = self.cfg.lambda_img * loss_img
        return {
            "loss_img": loss_img,
            "loss": loss,
        }
