import argparse
import os
import random
from typing import List, Optional

import torch
import torch.nn.functional as F
from PIL import Image

from pretrain_main import (
    MaskedYOLOPretrainer,
    PCBSSLTransform,
    build_default_pretrain_config,
    _resolve_device,
)
from structure_prior import StructurePrior, StructurePriorConfig


def _list_images(image_dir: str) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    files = []
    for root, _, names in os.walk(image_dir):
        for name in names:
            if os.path.splitext(name.lower())[1] in exts:
                files.append(os.path.join(root, name))
    if not files:
        raise FileNotFoundError(f"No images found in: {image_dir}")
    return sorted(files)


def _tensor_rgb_to_pil(image: torch.Tensor) -> Image.Image:
    image = image.detach().cpu().clamp(0.0, 1.0)
    image = (image * 255.0).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(image)


def _tensor_gray_to_pil(image: torch.Tensor) -> Image.Image:
    image = image.detach().cpu().clamp(0.0, 1.0)
    image = (image * 255.0).byte().numpy()
    return Image.fromarray(image, mode="L")


def _enhance_dark_map(image: torch.Tensor, gamma: float = 0.35, q: float = 0.90) -> torch.Tensor:
    # Robust brightening for long-tail maps: percentile clipping + gamma correction.
    image = image.detach().clamp(0.0, 1.0)
    flat = image.flatten()
    if flat.numel() == 0:
        return image
    vmax = torch.quantile(flat, q=q).clamp_min(1e-6)
    image = (image / vmax).clamp(0.0, 1.0)
    return image.pow(gamma)


def _apply_black_mask(image_tensor: torch.Tensor, pixel_mask: torch.Tensor) -> Image.Image:
    # pixel_mask: 1 means masked (set to black), 0 means keep original
    masked = image_tensor * (1.0 - pixel_mask.unsqueeze(0))
    return _tensor_rgb_to_pil(masked)


def _rgb_to_gray(images: torch.Tensor) -> torch.Tensor:
    if images.shape[1] == 1:
        return images
    weights = images.new_tensor([0.2989, 0.5870, 0.1140]).view(1, 3, 1, 1)
    return (images * weights).sum(dim=1, keepdim=True)


def _num_mask_tokens(hp: int, wp: int, mask_ratio: float, min_keep: int = 1) -> int:
    total = hp * wp
    num_mask = int(round(total * mask_ratio))
    num_mask = max(1, min(total - min_keep, num_mask))
    return max(1, num_mask)


def _topk_mask(score_map: torch.Tensor, num_mask: int) -> torch.Tensor:
    flat = score_map.flatten()
    if flat.numel() <= num_mask:
        return torch.ones_like(score_map)
    noise = torch.rand_like(flat) * 1e-4
    topk = torch.topk(flat + noise, k=num_mask, largest=True).indices
    mask = torch.zeros_like(flat)
    mask.scatter_(0, topk, 1.0)
    return mask.view_as(score_map)


def _patch_to_pixel_mask(patch_mask: torch.Tensor, patch_size: int, h: int, w: int) -> torch.Tensor:
    pixel = patch_mask.repeat_interleave(patch_size, dim=0).repeat_interleave(patch_size, dim=1)
    return pixel[:h, :w]


def _default_ckpt_path(base_ckpt_path: str) -> str:
    root, ext = os.path.splitext(base_ckpt_path)
    last_ckpt = f"{root}_last{ext}"
    if os.path.exists(last_ckpt):
        return last_ckpt
    return base_ckpt_path


def _load_reconstruction_model(cfg, device: str, ckpt_path: Optional[str]) -> MaskedYOLOPretrainer:
    model = MaskedYOLOPretrainer(cfg).to(device).eval()
    final_ckpt = ckpt_path if ckpt_path is not None else _default_ckpt_path(cfg.ckpt_path)
    if not os.path.exists(final_ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {final_ckpt}")

    ckpt = torch.load(final_ckpt, map_location=device)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    elif "backbone_state_dict" in ckpt:
        msg = model.encoder.backbone.load_state_dict(ckpt["backbone_state_dict"], strict=False)
        print(
            "[WARN] No model_state_dict in checkpoint; loaded backbone only, "
            f"reconstruction quality may be poor. missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}"
        )
    else:
        raise KeyError(f"Checkpoint missing model_state_dict/backbone_state_dict: {final_ckpt}")
    print(f"[INFO] reconstruction_ckpt={final_ckpt}")
    return model


def _save_sample_outputs(
    out_dir: str,
    sample_name: str,
    image_tensor: torch.Tensor,
    edge_response: torch.Tensor,
    high_freq_response: torch.Tensor,
    line_response: torch.Tensor,
    direction_consistency: torch.Tensor,
    patch_importance_map: torch.Tensor,
    full_mask: torch.Tensor,
    reconstructed_from_mask: torch.Tensor,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    edge_response_vis = _enhance_dark_map(edge_response)
    high_freq_response_vis = _enhance_dark_map(high_freq_response)
    line_response_vis = _enhance_dark_map(line_response)

    _tensor_rgb_to_pil(image_tensor).save(os.path.join(out_dir, f"{sample_name}_rgb_pcb_image.png"))
    _tensor_gray_to_pil(edge_response_vis).save(os.path.join(out_dir, f"{sample_name}_edge_response_map.png"))
    _tensor_gray_to_pil(high_freq_response_vis).save(os.path.join(out_dir, f"{sample_name}_high_frequency_response_map.png"))
    _tensor_gray_to_pil(line_response_vis).save(os.path.join(out_dir, f"{sample_name}_line_response_map.png"))
    _tensor_gray_to_pil(direction_consistency).save(os.path.join(out_dir, f"{sample_name}_direction_consistency_map.png"))
    _tensor_gray_to_pil(patch_importance_map).save(
        os.path.join(out_dir, f"{sample_name}_patch_level_structure_importance_map.png")
    )
    _apply_black_mask(image_tensor, full_mask).save(os.path.join(out_dir, f"{sample_name}_final_masked_image.png"))
    # Binary final mask: black=masked(1), white=visible(0)
    _tensor_gray_to_pil(1.0 - full_mask).save(os.path.join(out_dir, f"{sample_name}_final_mask_binary.png"))
    _tensor_rgb_to_pil(reconstructed_from_mask).save(os.path.join(out_dir, f"{sample_name}_reconstructed_from_mask.png"))


def run(
    image_dir: str,
    out_dir: str,
    ckpt_path: Optional[str] = None,
    num_samples: int = 3,
    seed: int = 42,
) -> None:
    random.seed(seed)
    torch.manual_seed(seed)

    cfg = build_default_pretrain_config()
    device = _resolve_device(cfg.device)
    transform = PCBSSLTransform(image_size=cfg.imgsz_ssl, augment=False)
    structure_prior = StructurePrior(StructurePriorConfig(patch_size=cfg.patch_size)).to(device).eval()
    reconstruction_model = _load_reconstruction_model(cfg, device=device, ckpt_path=ckpt_path)

    files = _list_images(image_dir)
    choose_n = min(num_samples, len(files))
    selected = random.sample(files, k=choose_n)

    print(f"[INFO] image_dir={image_dir}")
    print(f"[INFO] out_dir={out_dir}")
    print(f"[INFO] selected={choose_n}, mask_ratio={cfg.mask_ratio:.3f}, patch_size={cfg.patch_size}")

    for idx, path in enumerate(selected, start=1):
        image = Image.open(path).convert("RGB")
        image_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            prior_outputs = structure_prior(image_tensor)
            patch_scores = prior_outputs["patch_scores"][0, 0]

            gray = _rgb_to_gray(image_tensor)
            grad_x, grad_y, edge_map = structure_prior._sobel(gray)
            high_frequency = 0.5 * structure_prior._laplacian(gray) + 0.5 * structure_prior._local_variance(gray)
            line_map = structure_prior._line_response(gray)
            direction_map = structure_prior._direction_consistency(grad_x, grad_y, edge_map)

            edge_map = structure_prior._normalize(edge_map)[0, 0]
            high_frequency = structure_prior._normalize(high_frequency)[0, 0]
            line_map = structure_prior._normalize(line_map)[0, 0]
            direction_map = structure_prior._normalize(direction_map)[0, 0]
            patch_importance = prior_outputs["patch_importance"][0, 0]

        hp, wp = patch_scores.shape
        h, w = image_tensor.shape[-2:]
        num_mask = _num_mask_tokens(hp, wp, cfg.mask_ratio)

        edge_patch_mask = _topk_mask(patch_scores, num_mask)
        random_patch_mask = _topk_mask(torch.rand_like(patch_scores), num_mask)
        full_patch_mask = torch.maximum(edge_patch_mask, random_patch_mask)

        full_pixel_mask = _patch_to_pixel_mask(full_patch_mask, cfg.patch_size, h, w)
        masked_input = image_tensor * (1.0 - full_pixel_mask.unsqueeze(0).unsqueeze(0))
        with torch.no_grad():
            reconstructed_from_mask = reconstruction_model(masked_input)[0]

        patch_importance_map = F.interpolate(
            patch_importance.unsqueeze(0).unsqueeze(0),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        base = os.path.splitext(os.path.basename(path))[0]
        sample_name = f"{idx:02d}_{base}"
        _save_sample_outputs(
            out_dir=out_dir,
            sample_name=sample_name,
            image_tensor=image_tensor[0],
            edge_response=edge_map,
            high_freq_response=high_frequency,
            line_response=line_map,
            direction_consistency=direction_map,
            patch_importance_map=patch_importance_map,
            full_mask=full_pixel_mask,
            reconstructed_from_mask=reconstructed_from_mask,
        )
        print(f"[DONE] {sample_name} <- {path}")


def parse_args():
    cfg = build_default_pretrain_config()
    default_out_dir = os.path.join(os.path.dirname(cfg.ckpt_path), "mask_components")
    parser = argparse.ArgumentParser(
        description="Randomly sample PCB images and export 7 structure/mask visualization maps."
    )
    parser.add_argument("--image-dir", type=str, default=cfg.unlabeled_img_dir, help="Dataset image directory.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=default_out_dir,
        help="Output directory.",
    )
    parser.add_argument("--ckpt", type=str, default=None, help="Pretrain checkpoint path (.pth).")
    parser.add_argument("--num-samples", type=int, default=3, help="Number of random images to sample.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main():
    args = parse_args()
    run(
        image_dir=args.image_dir,
        out_dir=args.out_dir,
        ckpt_path=args.ckpt,
        num_samples=args.num_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
