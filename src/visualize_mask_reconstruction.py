import argparse
import os
import random
from typing import List, Optional, Tuple

import torch
from PIL import Image

from mask_generator import MaskGeneratorConfig, MixedStructureMaskGenerator
from pretrain_main import (
    MaskedYOLOPretrainer,
    PCBSSLTransform,
    PretrainConfig,
    _resolve_device,
    build_default_pretrain_config,
)
from structure_prior import StructurePrior, StructurePriorConfig

CLASS_NAMES = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def _find_first_image(image_dir: str) -> str:
    for name in sorted(os.listdir(image_dir)):
        if os.path.splitext(name.lower())[1] in IMAGE_EXTENSIONS:
            return os.path.join(image_dir, name)
    raise FileNotFoundError(f"No supported image found in: {image_dir}")


def _find_image_by_name(image_dir: str, image_name: str) -> str:
    target = image_name.lower()
    for root, _, files in os.walk(image_dir):
        for name in files:
            if name.lower() == target:
                return os.path.join(root, name)
    raise FileNotFoundError(f"Image '{image_name}' not found under: {image_dir}")


def _default_ckpt_path(cfg: PretrainConfig) -> str:
    root, ext = os.path.splitext(cfg.ckpt_path)
    last_ckpt = f"{root}_last{ext}"
    if os.path.exists(last_ckpt):
        return last_ckpt
    return cfg.ckpt_path


def _load_model_weights(model: MaskedYOLOPretrainer, ckpt_path: str, device: str) -> None:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        print(f"[INFO] Loaded full pretrain model from: {ckpt_path}")
        return

    if "backbone_state_dict" in ckpt:
        msg = model.encoder.backbone.load_state_dict(ckpt["backbone_state_dict"], strict=False)
        print(
            "[WARN] Checkpoint has no model_state_dict. "
            "Loaded backbone only; reconstruction head may be untrained. "
            f"missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}"
        )
        return

    raise KeyError(f"Checkpoint missing model_state_dict/backbone_state_dict: {ckpt_path}")


def _tensor_to_pil(image: torch.Tensor) -> Image.Image:
    image = image.detach().cpu().clamp(0.0, 1.0)
    image = (image * 255.0).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(image)


def _save_triptych(
    original: Image.Image,
    masked: Image.Image,
    reconstructed: Image.Image,
    output_dir: str,
    prefix: str,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    panel = Image.new("RGB", (original.width * 3, original.height))
    panel.paste(original, (0, 0))
    panel.paste(masked, (original.width, 0))
    panel.paste(reconstructed, (original.width * 2, 0))
    panel_path = os.path.join(output_dir, f"{prefix}.png")
    panel.save(panel_path)
    print(f"[DONE] Triptych saved to: {panel_path}")


def _find_matching_image_by_stem(image_dir: str, stem: str) -> str:
    for ext in IMAGE_EXTENSIONS:
        candidate = os.path.join(image_dir, stem + ext)
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"Image for label '{stem}' not found in: {image_dir}")


def _find_label_dir(image_dir: str) -> str:
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Image dir not found: {image_dir}")

    normalized_image_dir = os.path.normpath(image_dir)
    split_name = os.path.basename(normalized_image_dir)
    images_root = os.path.dirname(normalized_image_dir)

    # Preferred layout: Data_YOLO/images/train -> Data_YOLO/labels/train
    sibling_label_dir = os.path.join(os.path.dirname(images_root), "labels", split_name)
    if os.path.isdir(sibling_label_dir):
        return sibling_label_dir

    # Fallback layout: <root>/images/train -> <root>/labels/train
    fallback_label_dir = os.path.join(os.path.dirname(os.path.dirname(normalized_image_dir)), "labels", split_name)
    if os.path.isdir(fallback_label_dir):
        return fallback_label_dir

    raise FileNotFoundError(
        f"Label dir not found for image dir '{image_dir}'. "
        f"Tried: {sibling_label_dir} and {fallback_label_dir}"
    )


def _collect_images_for_class(image_dir: str, label_dir: str, class_id: int) -> List[str]:
    matched_images = []
    for label_name in sorted(os.listdir(label_dir)):
        if not label_name.lower().endswith(".txt"):
            continue

        label_path = os.path.join(label_dir, label_name)
        with open(label_path, "r", encoding="utf-8") as f:
            class_ids = {
                int(line.strip().split()[0])
                for line in f
                if line.strip()
            }

        if class_id in class_ids:
            matched_images.append(_find_matching_image_by_stem(image_dir, os.path.splitext(label_name)[0]))
    return matched_images


def _sample_images_by_class(image_dir: str, num_per_class: int, seed: int) -> List[Tuple[str, str, int]]:
    label_dir = _find_label_dir(image_dir)
    rng = random.Random(seed)
    selections: List[Tuple[str, str, int]] = []

    for class_id, class_name in enumerate(CLASS_NAMES):
        candidates = _collect_images_for_class(image_dir, label_dir, class_id)
        if len(candidates) < num_per_class:
            raise RuntimeError(
                f"Class '{class_name}' has only {len(candidates)} images in {label_dir}, "
                f"but {num_per_class} are required."
            )

        chosen = rng.sample(candidates, num_per_class)
        for sample_idx, image_path in enumerate(chosen, start=1):
            selections.append((class_name, image_path, sample_idx))

    return selections


def run_visualization(
    image_path: Optional[str],
    image_name: Optional[str],
    ckpt_path: Optional[str],
    output_dir: str,
    output_prefix: str,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)

    cfg = build_default_pretrain_config()
    device = _resolve_device(cfg.device)

    if image_path is not None and (not os.path.isabs(image_path)) and (os.path.dirname(image_path) == ""):
        image_name = image_path
        image_path = None

    if image_path is None and image_name is not None:
        if not os.path.isdir(cfg.unlabeled_img_dir):
            raise FileNotFoundError(f"Image dir not found: {cfg.unlabeled_img_dir}")
        image_path = _find_image_by_name(cfg.unlabeled_img_dir, image_name)
    if image_path is None:
        if not os.path.isdir(cfg.unlabeled_img_dir):
            raise FileNotFoundError(f"Image dir not found: {cfg.unlabeled_img_dir}")
        image_path = _find_first_image(cfg.unlabeled_img_dir)
    if ckpt_path is None:
        ckpt_path = _default_ckpt_path(cfg)

    image = Image.open(image_path).convert("RGB")
    transform = PCBSSLTransform(image_size=cfg.imgsz_ssl, augment=False)
    image_tensor = transform(image).unsqueeze(0).to(device)

    structure_prior = StructurePrior(StructurePriorConfig(patch_size=cfg.patch_size)).to(device).eval()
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
    ).to(device).eval()

    model = MaskedYOLOPretrainer(cfg).to(device).eval()
    _load_model_weights(model, ckpt_path, device)

    with torch.no_grad():
        prior_outputs = structure_prior(image_tensor)
        mask_outputs = mask_generator(
            images=image_tensor,
            patch_scores=prior_outputs["patch_scores"],
        )
        reconstructed = model(mask_outputs["masked_images"])

    print(f"[INFO] image={image_path}")
    print(f"[INFO] ckpt={ckpt_path}")
    print(f"[INFO] mask_ratio={float(mask_outputs['mask_ratio']):.3f}")

    original_pil = _tensor_to_pil(image_tensor[0])
    masked_pil = _tensor_to_pil(mask_outputs["masked_images"][0])
    reconstructed_pil = _tensor_to_pil(reconstructed[0])
    _save_triptych(original_pil, masked_pil, reconstructed_pil, output_dir, output_prefix)


def parse_args():
    parser = argparse.ArgumentParser(description="Save original, masked, and reconstructed PCB images as 1x3 triptychs.")
    parser.add_argument("--image", type=str, default=None, help="Path to input PCB image.")
    parser.add_argument("--image-name", type=str, default=None, help="Image filename to search under unlabeled_img_dir.")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to checkpoint (.pth).")
    parser.add_argument("--out-dir", type=str, default="./outputs/visualization/masked_pretrain", help="Output directory.")
    parser.add_argument("--prefix", type=str, default="visualization", help="Output filename prefix.")
    parser.add_argument("--num-per-class", type=int, default=3, help="Random samples per defect class.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for mask sampling.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.image is None and args.image_name is None:
        cfg = build_default_pretrain_config()
        selections = _sample_images_by_class(cfg.unlabeled_img_dir, args.num_per_class, args.seed)
        for class_name, image_path, sample_idx in selections:
            image_stem = os.path.splitext(os.path.basename(image_path))[0]
            run_visualization(
                image_path=image_path,
                image_name=None,
                ckpt_path=args.ckpt,
                output_dir=args.out_dir,
                output_prefix=f"{class_name}_{sample_idx}_{image_stem}",
                seed=args.seed + sample_idx,
            )
        return

    run_visualization(
        image_path=args.image,
        image_name=args.image_name,
        ckpt_path=args.ckpt,
        output_dir=args.out_dir,
        output_prefix=args.prefix,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
