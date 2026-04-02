import os
from dataclasses import asdict, dataclass
from typing import Dict

import torch
import yaml
from ultralytics import YOLO


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
OSS_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
DATA_ROOT = os.path.join(OSS_ROOT, "data")
OUTPUT_ROOT = os.path.join(OSS_ROOT, "outputs")
WEIGHTS_ROOT = os.path.join(OSS_ROOT, "weights")
CLASS_NAMES = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]


def _first_existing_dir(candidates, fallback):
    for path in candidates:
        if os.path.isdir(path):
            return path
    return fallback


@dataclass
class FinetuneConfig:
    train_img_dir: str
    val_img_dir: str
    backbone_ckpt_path: str
    model_source: str = "yolov8s.pt"
    project: str = "./outputs/finetune/pcb_defect_masked_finetune"
    exp_name: str = "exp"
    num_classes: int = 9
    imgsz: int = 640  # Roll back to baseline non-P2 + 640x640.
    epochs: int = 100
    freeze_epochs: int = 0
    batch: int = 16
    workers: int = 8
    optimizer: str = "AdamW"
    lr0: float = 5e-4
    device: str = "0"
    backbone_end: int = 9
    close_mosaic: int = 10
    cos_lr: bool = True
    warmup_epochs: int = 5
    patience: int = 40
    weight_decay: float = 5e-4

    @property
    def data_yaml(self) -> str:
        return os.path.join(self.project, "pcb_data.yaml")


def build_default_finetune_config() -> FinetuneConfig:
    train_img_dir = _first_existing_dir(
        [
            os.path.join(DATA_ROOT, "images", "train"),
            os.path.join(OSS_ROOT, "Data_YOLO", "images", "train"),
            os.path.join(os.path.dirname(OSS_ROOT), "Data_YOLO", "images", "train"),
        ],
        os.path.join(DATA_ROOT, "images", "train"),
    )
    val_img_dir = _first_existing_dir(
        [
            os.path.join(DATA_ROOT, "images", "val"),
            os.path.join(OSS_ROOT, "Data_YOLO", "images", "val"),
            os.path.join(os.path.dirname(OSS_ROOT), "Data_YOLO", "images", "val"),
        ],
        os.path.join(DATA_ROOT, "images", "val"),
    )
    backbone_ckpt_path = os.path.join(OUTPUT_ROOT, "pretrain", "masked_pretrain", "yolov8_backbone_masked_pretrain.pth")
    model_source = os.path.join(WEIGHTS_ROOT, "yolov8s.pt")
    if not os.path.exists(model_source):
        model_source = "yolov8s.pt"

    return FinetuneConfig(
        train_img_dir=train_img_dir,
        val_img_dir=val_img_dir,
        backbone_ckpt_path=backbone_ckpt_path,
        model_source=model_source,
        project=os.path.join(OUTPUT_ROOT, "finetune", "pcb_defect_masked_finetune"),
        device="0" if torch.cuda.is_available() else "cpu",
    )


def create_data_yaml(cfg: FinetuneConfig) -> None:
    os.makedirs(cfg.project, exist_ok=True)
    data = {
        "train": cfg.train_img_dir,
        "val": cfg.val_img_dir,
        "nc": cfg.num_classes,
        "names": CLASS_NAMES[:cfg.num_classes],
    }
    with open(cfg.data_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def load_pretrained_backbone(model: YOLO, ckpt_path: str, backbone_end: int = 9) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt.get("backbone_state_dict")
    if state_dict is None:
        raise KeyError(f"Missing backbone_state_dict in checkpoint: {ckpt_path}")

    backbone = torch.nn.Sequential(*[model.model.model[i] for i in range(backbone_end + 1)])
    msg = backbone.load_state_dict(state_dict, strict=False)
    print(
        f"[INFO] backbone loaded from {ckpt_path} | "
        f"missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}"
    )


def _common_train_kwargs(cfg: FinetuneConfig) -> Dict:
    return {
        "data": cfg.data_yaml,
        "batch": cfg.batch,
        # Roll back to baseline non-P2 + 640x640 for both training and validation.
        "imgsz": cfg.imgsz,
        "workers": cfg.workers,
        "optimizer": cfg.optimizer,
        "lr0": cfg.lr0,
        "weight_decay": cfg.weight_decay,
        "project": cfg.project,
        "name": cfg.exp_name,
        "exist_ok": True,
        "device": cfg.device,
        "pretrained": False,
        "save": True,
        "verbose": True,
        "cos_lr": cfg.cos_lr,
        "warmup_epochs": cfg.warmup_epochs,
        "patience": cfg.patience,
        "close_mosaic": cfg.close_mosaic,
    }


def _train_with_fallback(model: YOLO, kwargs: Dict):
    optional_keys = [
        "close_mosaic",
        "cos_lr",
        "weight_decay",
        "warmup_epochs",
        "patience",
    ]
    local_kwargs = dict(kwargs)
    while True:
        try:
            return model.train(**local_kwargs)
        except Exception as exc:
            message = str(exc).lower()
            compatibility_error = ("unexpected keyword" in message) or ("not a valid yolo argument" in message)
            if not compatibility_error or not optional_keys:
                raise
            removed_key = optional_keys.pop(0)
            if removed_key in local_kwargs:
                print(f"[INFO] Train arg '{removed_key}' is not supported in this Ultralytics version, removing it.")
                local_kwargs.pop(removed_key, None)


def train_detection(cfg: FinetuneConfig) -> None:
    if not os.path.isdir(cfg.train_img_dir):
        raise FileNotFoundError(f"Train image directory not found: {cfg.train_img_dir}")
    if not os.path.isdir(cfg.val_img_dir):
        raise FileNotFoundError(f"Val image directory not found: {cfg.val_img_dir}")
    if not os.path.exists(cfg.backbone_ckpt_path):
        raise FileNotFoundError(f"Backbone checkpoint not found: {cfg.backbone_ckpt_path}")

    create_data_yaml(cfg)

    # Roll back to the baseline non-P2 detector only.
    model = YOLO(cfg.model_source, task="detect")
    load_pretrained_backbone(model, cfg.backbone_ckpt_path, backbone_end=cfg.backbone_end)

    common_kwargs = _common_train_kwargs(cfg)
    print(f"[INFO] Detection finetune starts with baseline non-P2 model: {cfg.model_source}")

    if cfg.freeze_epochs > 0:
        freeze_kwargs = dict(common_kwargs)
        freeze_kwargs.update(
            {
                "epochs": cfg.freeze_epochs,
                "freeze": cfg.backbone_end + 1,
                "close_mosaic": 0,
            }
        )
        print(f"[INFO] Stage 1: freeze backbone for {cfg.freeze_epochs} epochs")
        _train_with_fallback(model, freeze_kwargs)

        stage1_weights = os.path.join(cfg.project, cfg.exp_name, "weights", "last.pt")
        if os.path.exists(stage1_weights):
            model = YOLO(stage1_weights, task="detect")

    remaining_epochs = max(0, cfg.epochs - cfg.freeze_epochs)
    if remaining_epochs > 0:
        stage2_kwargs = dict(common_kwargs)
        stage2_kwargs.update(
            {
                "epochs": remaining_epochs,
                "freeze": 0,
                "close_mosaic": min(cfg.close_mosaic, max(1, remaining_epochs - 1)),
            }
        )
        print(f"[INFO] Stage 2: unfreeze full model for {remaining_epochs} epochs")
        _train_with_fallback(model, stage2_kwargs)


def main():
    cfg = build_default_finetune_config()
    print("[INFO] Using built-in finetune config:")
    for key, value in asdict(cfg).items():
        print(f"  - {key}: {value}")
    train_detection(cfg)


if __name__ == "__main__":
    main()
