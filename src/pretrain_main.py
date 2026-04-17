import copy
import math
import os
import random
from contextlib import contextmanager
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from tqdm import tqdm
from ultralytics import YOLO

from mask_generator import MaskGeneratorConfig, MixedStructureMaskGenerator
from pretrain_loss import MaskedReconstructionLoss, PretrainLossConfig
from reconstruction_head import MultiScaleReconstructionHead
from structure_prior import StructurePrior, StructurePriorConfig


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
OSS_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
DATA_ROOT = os.path.join(OSS_ROOT, "data")
OUTPUT_ROOT = os.path.join(OSS_ROOT, "outputs")
WEIGHTS_ROOT = os.path.join(OSS_ROOT, "weights")


def _first_existing_dir(candidates, fallback):
    for path in candidates:
        if os.path.isdir(path):
            return path
    return fallback


@dataclass
class PretrainConfig:
    unlabeled_img_dir: str
    ckpt_path: str = "./outputs/pretrain/masked_pretrain_sparse/yolov8_backbone_masked_pretrain.pth"
    yolo_source: str = "yolov8s.pt"
    imgsz_ssl: int = 640
    batch_size: int = 64
    workers: int = 4
    epochs_ssl: int = 400
    lr_ssl: float = 8e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 8
    min_lr: float = 1e-6
    patch_size: int = 16
    mask_ratio: float = 0.60
    random_mask_prob: float = 0.30
    structured_mask_prob: float = 0.70
    fill_mode: str = "token"
    learnable_token: bool = True
    token_fill_value: float = 0.45
    use_curriculum: bool = False
    save_last_ckpt: bool = True
    use_cosine_scheduler: bool = True
    grad_clip_norm: float = 5.0
    use_amp: bool = True
    save_every_n_epochs: int = 25
    lambda_img: float = 1.0
    loss_type: str = "l1"
    augment_ssl: bool = True
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
    backbone_end: int = 9
    feature_indices: tuple = (4, 6, 9)
    hidden_dim: int = 256
    image_out_channels: int = 3
    force_retrain: bool = True
    use_sparse_encoder: bool = True


def build_default_pretrain_config() -> PretrainConfig:
    unlabeled_img_dir = _first_existing_dir(
        [
            os.path.join(DATA_ROOT, "images", "train"),
            os.path.join(OSS_ROOT, "Data_YOLO", "images", "train"),
            os.path.join(os.path.dirname(OSS_ROOT), "Data_YOLO", "images", "train"),
        ],
        os.path.join(DATA_ROOT, "images", "train"),
    )
    ckpt_path = os.path.join(OUTPUT_ROOT, "pretrain", "masked_pretrain_sparse", "yolov8_backbone_masked_pretrain.pth")
    local_weight = os.path.join(WEIGHTS_ROOT, "yolov8s.pt")
    yolo_source = local_weight if os.path.exists(local_weight) else "yolov8s.pt"

    return PretrainConfig(
        unlabeled_img_dir=unlabeled_img_dir,
        ckpt_path=ckpt_path,
        yolo_source=yolo_source,
    )


def _resolve_device(device: str) -> str:
    if device is None:
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") or device == "cpu":
        return device
    if device.isdigit():
        return f"cuda:{device}" if torch.cuda.is_available() else "cpu"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


class PCBSSLTransform:
    def __init__(self, image_size: int, augment: bool = True):
        self.augment = augment
        self.resize = transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR)
        self.crop = transforms.RandomResizedCrop(
            size=image_size,
            scale=(0.90, 1.0),
            ratio=(0.92, 1.08),
            interpolation=InterpolationMode.BILINEAR,
        )
        self.color = transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.05, hue=0.01)
        self.blur = transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))
        self.to_tensor = transforms.ToTensor()

    def __call__(self, image: Image.Image) -> torch.Tensor:
        if self.augment:
            image = self.crop(image)
            if random.random() < 0.5:
                image = TF.hflip(image)
            if random.random() < 0.5:
                image = TF.vflip(image)
            image = TF.rotate(image, angle=random.choice([0, 90, 180, 270]), interpolation=InterpolationMode.BILINEAR)
            if random.random() < 0.30:
                image = self.color(image)
            image = self.resize(image)
            tensor = self.to_tensor(image)
            if random.random() < 0.10:
                tensor = self.blur(tensor)
            return tensor

        image = self.resize(image)
        return self.to_tensor(image)


class ImageFolderForMaskedPretrain(Dataset):
    def __init__(self, img_dir: str, image_size: int, augment: bool = True):
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
        self.files = [
            os.path.join(img_dir, name)
            for name in os.listdir(img_dir)
            if os.path.splitext(name.lower())[1] in exts
        ]
        if not self.files:
            raise FileNotFoundError(f"No images found in directory: {img_dir}")
        self.transform = PCBSSLTransform(image_size=image_size, augment=augment)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> torch.Tensor:
        image = Image.open(self.files[index]).convert("RGB")
        return self.transform(image)


def _resize_active_mask(mask: torch.Tensor, output_size: Tuple[int, int]) -> torch.Tensor:
    if mask.shape[-2:] == output_size:
        return mask
    if output_size[0] <= mask.shape[-2] and output_size[1] <= mask.shape[-1]:
        return F.adaptive_max_pool2d(mask, output_size=output_size)
    return F.interpolate(mask, size=output_size, mode="nearest")


class SparseActivationContext:
    def __init__(self):
        self.active_mask: Optional[torch.Tensor] = None
        self.enabled: bool = False

    @contextmanager
    def use(self, active_mask: Optional[torch.Tensor]):
        previous_mask = self.active_mask
        previous_enabled = self.enabled
        self.active_mask = active_mask
        self.enabled = active_mask is not None
        try:
            yield
        finally:
            self.active_mask = previous_mask
            self.enabled = previous_enabled

    def mask_for(self, tensor: torch.Tensor) -> Optional[torch.Tensor]:
        if (not self.enabled) or self.active_mask is None:
            return None
        return _resize_active_mask(self.active_mask.to(device=tensor.device, dtype=tensor.dtype), tensor.shape[-2:])

    def update(self, mask: Optional[torch.Tensor]) -> None:
        self.active_mask = mask


class _SparseWrapperBase(nn.Module):
    def __init__(self, base: nn.Module, context: SparseActivationContext):
        super().__init__()
        self.base = base
        self.context = context

    def _mask(self, tensor: torch.Tensor) -> Optional[torch.Tensor]:
        return self.context.mask_for(tensor)

    def dense_module(self) -> nn.Module:
        return self.base


class SparseConv2d(_SparseWrapperBase):
    def __init__(self, base: nn.Conv2d, context: SparseActivationContext):
        super().__init__(base=base, context=context)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = self._mask(x)
        if mask is None:
            return self.base(x)
        y = self.base(x * mask)
        out_mask = _resize_active_mask(mask, y.shape[-2:])
        self.context.update(out_mask)
        return y * out_mask


class SparseBatchNorm2d(_SparseWrapperBase):
    def __init__(self, base: nn.BatchNorm2d, context: SparseActivationContext):
        super().__init__(base=base, context=context)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = self._mask(x)
        if mask is None:
            return self.base(x)

        if self.base.training:
            active = mask.sum().clamp_min(1.0)
            mean = (x * mask).sum(dim=(0, 2, 3)) / active
            centered = (x - mean.view(1, -1, 1, 1)) * mask
            var = centered.square().sum(dim=(0, 2, 3)) / active

            if self.base.track_running_stats:
                self.base.num_batches_tracked.add_(1)
                if self.base.momentum is None:
                    momentum = 1.0 / float(self.base.num_batches_tracked.item())
                else:
                    momentum = float(self.base.momentum)
                self.base.running_mean.mul_(1.0 - momentum).add_(momentum * mean.detach())
                self.base.running_var.mul_(1.0 - momentum).add_(momentum * var.detach())
        else:
            mean = self.base.running_mean
            var = self.base.running_var

        y = (x - mean.view(1, -1, 1, 1)) / torch.sqrt(var.view(1, -1, 1, 1) + self.base.eps)
        if self.base.affine:
            y = y * self.base.weight.view(1, -1, 1, 1) + self.base.bias.view(1, -1, 1, 1)
        return y * mask


class SparseMaxPool2d(_SparseWrapperBase):
    def __init__(self, base: nn.MaxPool2d, context: SparseActivationContext):
        super().__init__(base=base, context=context)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = self._mask(x)
        if mask is None:
            return self.base(x)
        y = self.base(x * mask)
        out_mask = _resize_active_mask(mask, y.shape[-2:])
        self.context.update(out_mask)
        return y * out_mask


class SparseAvgPool2d(_SparseWrapperBase):
    def __init__(self, base: nn.AvgPool2d, context: SparseActivationContext):
        super().__init__(base=base, context=context)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = self._mask(x)
        if mask is None:
            return self.base(x)
        y = self.base(x * mask)
        out_mask = _resize_active_mask(mask, y.shape[-2:])
        self.context.update(out_mask)
        return y * out_mask


def _convert_dense_module_to_sparse(module: nn.Module, context: SparseActivationContext) -> nn.Module:
    for name, child in list(module.named_children()):
        sparse_child = child
        if isinstance(child, nn.Conv2d):
            sparse_child = SparseConv2d(child, context)
        elif isinstance(child, nn.BatchNorm2d):
            sparse_child = SparseBatchNorm2d(child, context)
        elif isinstance(child, nn.MaxPool2d):
            sparse_child = SparseMaxPool2d(child, context)
        elif isinstance(child, nn.AvgPool2d):
            sparse_child = SparseAvgPool2d(child, context)
        else:
            sparse_child = _convert_dense_module_to_sparse(child, context)
        setattr(module, name, sparse_child)
    return module


def _unwrap_sparse_module(module: nn.Module) -> nn.Module:
    for name, child in list(module.named_children()):
        if isinstance(child, _SparseWrapperBase):
            setattr(module, name, child.dense_module())
        else:
            _unwrap_sparse_module(child)
    return module


class YOLOv8BackboneMultiScale(nn.Module):
    def __init__(self, yolo_model: YOLO, backbone_end: int = 9, feature_indices=(4, 6, 9), use_sparse: bool = False):
        super().__init__()
        self.feature_indices = tuple(sorted(feature_indices))
        modules = [copy.deepcopy(yolo_model.model.model[i]) for i in range(backbone_end + 1)]
        self.backbone = nn.ModuleList(modules)
        self.use_sparse = bool(use_sparse)
        self.sparse_context = SparseActivationContext() if self.use_sparse else None
        if self.use_sparse:
            self.backbone = _convert_dense_module_to_sparse(self.backbone, self.sparse_context)

    def _forward_backbone(self, x: torch.Tensor) -> List[torch.Tensor]:
        outputs = []
        for idx, layer in enumerate(self.backbone):
            x = layer(x)
            if idx in self.feature_indices:
                outputs.append(x)
        if len(outputs) != len(self.feature_indices):
            raise RuntimeError(f"Expected {len(self.feature_indices)} features, got {len(outputs)}")
        return outputs

    def forward(self, x: torch.Tensor, visible_mask: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        if self.sparse_context is None or visible_mask is None:
            return self._forward_backbone(x)
        with self.sparse_context.use(visible_mask):
            return self._forward_backbone(x)

    def dense_state_dict(self) -> Dict[str, torch.Tensor]:
        if not self.use_sparse:
            return self.backbone.state_dict()
        dense_backbone = copy.deepcopy(self.backbone)
        dense_backbone = _unwrap_sparse_module(dense_backbone)
        return dense_backbone.state_dict()


class MaskedYOLOPretrainer(nn.Module):
    def __init__(self, cfg: PretrainConfig):
        super().__init__()
        yolo = YOLO(cfg.yolo_source, task="detect")
        self.encoder = YOLOv8BackboneMultiScale(
            yolo_model=yolo,
            backbone_end=cfg.backbone_end,
            feature_indices=cfg.feature_indices,
            use_sparse=cfg.use_sparse_encoder,
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 3, cfg.imgsz_ssl, cfg.imgsz_ssl)
            feature_channels = [feat.shape[1] for feat in self.encoder(dummy)]

        self.reconstruction_head = MultiScaleReconstructionHead(
            in_channels=feature_channels,
            hidden_dim=cfg.hidden_dim,
            image_out_channels=cfg.image_out_channels,
        )

    def extract_features(self, images: torch.Tensor, visible_mask: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        return self.encoder(images, visible_mask=visible_mask)

    def forward(self, masked_images: torch.Tensor, visible_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        features = self.extract_features(masked_images, visible_mask=visible_mask)
        return self.reconstruction_head(features, output_size=masked_images.shape[-2:])

    def backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        return self.encoder.dense_state_dict()


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: PretrainConfig):
    if not cfg.use_cosine_scheduler:
        return None

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < cfg.warmup_epochs:
            return float(epoch_idx + 1) / float(max(1, cfg.warmup_epochs))
        progress = (epoch_idx - cfg.warmup_epochs) / float(max(1, cfg.epochs_ssl - cfg.warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_scale = cfg.min_lr / max(cfg.lr_ssl, 1e-12)
        return min_scale + (1.0 - min_scale) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _build_loss_config(cfg: PretrainConfig) -> PretrainLossConfig:
    return PretrainLossConfig(
        lambda_img=cfg.lambda_img,
        loss_type=cfg.loss_type,
    )


def _best_ckpt_path(cfg: PretrainConfig) -> str:
    return cfg.ckpt_path


def _last_ckpt_path(cfg: PretrainConfig) -> str:
    root, ext = os.path.splitext(cfg.ckpt_path)
    return f"{root}_last{ext}"


def _periodic_ckpt_path(cfg: PretrainConfig, epoch: int) -> str:
    root, ext = os.path.splitext(cfg.ckpt_path)
    return f"{root}_epoch_{epoch:03d}{ext}"


def _save_last_checkpoint(
    cfg: PretrainConfig,
    model: MaskedYOLOPretrainer,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    best_loss: float,
):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "backbone_state_dict": model.backbone_state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "best_loss": best_loss,
            "config": asdict(cfg),
        },
        _last_ckpt_path(cfg),
    )


def pretrain_masked_yolov8_backbone(cfg: PretrainConfig) -> str:
    best_ckpt_path = _best_ckpt_path(cfg)
    if (not cfg.force_retrain) and os.path.exists(best_ckpt_path):
        print(f"[INFO] Existing checkpoint found, skip pretraining: {best_ckpt_path}")
        return best_ckpt_path

    if not os.path.isdir(cfg.unlabeled_img_dir):
        raise FileNotFoundError(f"Unlabeled image directory not found: {cfg.unlabeled_img_dir}")

    device = _resolve_device(cfg.device)
    use_cuda_amp = cfg.use_amp and device.startswith("cuda")
    ckpt_dir = os.path.dirname(best_ckpt_path)
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)

    dataset = ImageFolderForMaskedPretrain(cfg.unlabeled_img_dir, cfg.imgsz_ssl, augment=cfg.augment_ssl)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.workers,
        pin_memory=device.startswith("cuda"),
        drop_last=False,
    )

    structure_prior = StructurePrior(StructurePriorConfig(patch_size=cfg.patch_size)).to(device)
    mask_generator = MixedStructureMaskGenerator(
        MaskGeneratorConfig(
            patch_size=cfg.patch_size,
            mask_ratio=cfg.mask_ratio,
            use_curriculum=cfg.use_curriculum,
            fill_mode=cfg.fill_mode,
            token_fill_value=cfg.token_fill_value,
            learnable_token=cfg.learnable_token,
            random_mask_prob=cfg.random_mask_prob,
            structured_mask_prob=cfg.structured_mask_prob,
        )
    ).to(device)
    model = MaskedYOLOPretrainer(cfg).to(device)
    criterion = MaskedReconstructionLoss(_build_loss_config(cfg)).to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(mask_generator.parameters()),
        lr=cfg.lr_ssl,
        weight_decay=cfg.weight_decay,
    )
    scheduler = build_scheduler(optimizer, cfg)
    scaler = torch.cuda.amp.GradScaler(enabled=use_cuda_amp)
    best_loss = float("inf")

    for epoch in range(cfg.epochs_ssl):
        model.train()
        running = defaultdict(float)
        last_mask_ratio = cfg.mask_ratio
        current_lr = optimizer.param_groups[0]["lr"]
        pbar = tqdm(loader, desc=f"[MaskedPretrain] Epoch {epoch + 1}/{cfg.epochs_ssl} lr={current_lr:.2e}")

        for images in pbar:
            images = images.to(device, non_blocking=device.startswith("cuda"))

            with torch.no_grad():
                prior_outputs = structure_prior(images)
                mask_outputs = mask_generator(
                    images=images,
                    patch_scores=prior_outputs["patch_scores"],
                )
                last_mask_ratio = mask_outputs["mask_ratio"]

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_cuda_amp):
                reconstructed = model(
                    mask_outputs["masked_images"],
                    visible_mask=mask_outputs["visible_mask"],
                )
                losses = criterion(
                    prediction=reconstructed,
                    target=images,
                    pixel_mask=mask_outputs["pixel_mask"],
                )

            scaler.scale(losses["loss"]).backward()
            if cfg.grad_clip_norm is not None and cfg.grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(mask_generator.parameters()),
                    max_norm=cfg.grad_clip_norm,
                )
            scaler.step(optimizer)
            scaler.update()

            for key, value in losses.items():
                running[key] += float(value.item())

            pbar.set_postfix(
                loss=f"{losses['loss'].item():.4f}",
                img=f"{losses['loss_img'].item():.4f}",
                mask=f"{mask_outputs['mask_ratio']:.3f}",
            )

        num_batches = max(1, len(loader))
        epoch_metrics = {key: value / num_batches for key, value in running.items()}
        epoch_loss = epoch_metrics["loss"]

        print(
            "[MaskedPretrain] "
            f"epoch={epoch + 1}/{cfg.epochs_ssl} "
            f"loss={epoch_metrics['loss']:.6f} "
            f"img={epoch_metrics['loss_img']:.6f} "
            f"mask_ratio={last_mask_ratio:.3f}"
        )

        if scheduler is not None:
            scheduler.step()

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(
                {
                    "backbone_state_dict": model.backbone_state_dict(),
                    "epoch": epoch + 1,
                    "best_loss": best_loss,
                    "config": asdict(cfg),
                },
                best_ckpt_path,
            )
            print(f"[MaskedPretrain] best ckpt saved: {best_ckpt_path}")

        if cfg.save_last_ckpt:
            _save_last_checkpoint(
                cfg=cfg,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch + 1,
                best_loss=best_loss,
            )

        if cfg.save_every_n_epochs > 0 and (epoch + 1) % cfg.save_every_n_epochs == 0:
            periodic_path = _periodic_ckpt_path(cfg, epoch + 1)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone_state_dict": model.backbone_state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                    "epoch": epoch + 1,
                    "best_loss": best_loss,
                    "config": asdict(cfg),
                },
                periodic_path,
            )
            print(f"[MaskedPretrain] periodic ckpt saved: {periodic_path}")

    return best_ckpt_path


def main():
    cfg = build_default_pretrain_config()
    print("[INFO] Using built-in pretrain config:")
    for key, value in asdict(cfg).items():
        print(f"  - {key}: {value}")
    ckpt_path = pretrain_masked_yolov8_backbone(cfg)
    print(f"[DONE] Masked pretrain checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()

