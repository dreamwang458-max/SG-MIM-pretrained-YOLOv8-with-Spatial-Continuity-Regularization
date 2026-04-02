from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn


@dataclass
class MaskGeneratorConfig:
    patch_size: int = 16
    mask_ratio: float = 0.60
    use_curriculum: bool = False
    min_keep: int = 1
    fill_mode: str = "token"
    token_fill_value: float = 0.45
    learnable_token: bool = True
    random_mask_prob: float = 0.30
    structured_mask_prob: float = 0.70


class MixedStructureMaskGenerator(nn.Module):
    REGION_MODES = ("random", "structured")

    def __init__(self, cfg: MaskGeneratorConfig):
        super().__init__()
        self.cfg = cfg
        init_token = torch.tensor([cfg.token_fill_value], dtype=torch.float32)
        if cfg.learnable_token:
            self.fill_token = nn.Parameter(init_token)
        else:
            self.register_buffer("fill_token", init_token)

    def _sample_region_mode(self, device: torch.device) -> str:
        probs = torch.tensor(
            [self.cfg.random_mask_prob, self.cfg.structured_mask_prob],
            device=device,
            dtype=torch.float32,
        ).clamp_min(0.0)
        if probs.sum() <= 0:
            probs = torch.ones_like(probs)
        probs = probs / probs.sum()
        index = torch.multinomial(probs, num_samples=1).item()
        return self.REGION_MODES[index]

    def _num_mask_tokens(self, hp: int, wp: int, mask_ratio: float) -> int:
        total = hp * wp
        num_mask = int(round(total * mask_ratio))
        num_mask = max(1, min(total - self.cfg.min_keep, num_mask))
        return max(1, num_mask)

    def _topk_mask(self, score_map: torch.Tensor, num_mask: int) -> torch.Tensor:
        flat = score_map.flatten()
        if flat.numel() <= num_mask:
            return torch.ones_like(score_map)
        noise = torch.rand_like(flat) * 1e-4
        topk = torch.topk(flat + noise, k=num_mask, largest=True).indices
        mask = torch.zeros_like(flat)
        mask.scatter_(0, topk, 1.0)
        return mask.view_as(score_map)

    def _random_patch_mask(self, hp: int, wp: int, num_mask: int, device: torch.device) -> torch.Tensor:
        return self._topk_mask(torch.rand(hp, wp, device=device), num_mask)

    def _structured_patch_mask(self, patch_scores: torch.Tensor, num_mask: int) -> torch.Tensor:
        return self._topk_mask(patch_scores, num_mask)

    def _mask_to_pixels(self, patch_mask: torch.Tensor, height: int, width: int) -> torch.Tensor:
        pixel_mask = patch_mask.repeat_interleave(self.cfg.patch_size, dim=0).repeat_interleave(self.cfg.patch_size, dim=1)
        return pixel_mask[:height, :width]

    def _fill_with_token(self, image: torch.Tensor) -> torch.Tensor:
        token = self.fill_token.to(device=image.device, dtype=image.dtype).view(1, 1, 1)
        return token.expand_as(image)

    def _apply_fill(self, image: torch.Tensor, pixel_mask: torch.Tensor) -> torch.Tensor:
        fill_mode = self.cfg.fill_mode.lower()
        if fill_mode == "zero":
            fill = torch.zeros_like(image)
        elif fill_mode == "token":
            fill = self._fill_with_token(image)
        else:
            raise ValueError(f"Unsupported fill_mode: {self.cfg.fill_mode}")
        return image * (1.0 - pixel_mask) + fill * pixel_mask

    def forward(
        self,
        images: torch.Tensor,
        patch_scores: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        batch, _, height, width = images.shape
        _, _, hp, wp = patch_scores.shape
        mask_ratio = float(self.cfg.mask_ratio)
        num_mask = self._num_mask_tokens(hp, wp, mask_ratio)

        patch_masks = []
        pixel_masks = []
        visible_masks = []
        masked_images = []
        mask_modes = []

        for batch_idx in range(batch):
            region_mode = self._sample_region_mode(images.device)
            if region_mode == "random":
                patch_mask = self._random_patch_mask(hp, wp, num_mask, images.device)
            else:
                patch_mask = self._structured_patch_mask(patch_scores[batch_idx, 0], num_mask)

            pixel_mask = self._mask_to_pixels(patch_mask, height, width).unsqueeze(0)
            visible_mask = 1.0 - pixel_mask
            masked_image = self._apply_fill(images[batch_idx], pixel_mask)

            patch_masks.append(patch_mask.unsqueeze(0))
            pixel_masks.append(pixel_mask)
            visible_masks.append(visible_mask)
            masked_images.append(masked_image.unsqueeze(0))
            mask_modes.append(region_mode)

        return {
            "patch_mask": torch.stack(patch_masks, dim=0),
            "pixel_mask": torch.stack(pixel_masks, dim=0),
            "visible_mask": torch.stack(visible_masks, dim=0),
            "masked_images": torch.cat(masked_images, dim=0),
            "mask_mode": mask_modes,
            "mask_ratio": mask_ratio,
        }
