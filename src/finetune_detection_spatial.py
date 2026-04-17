import os
from dataclasses import asdict, dataclass
from typing import Dict, List

import torch
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors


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
    project: str = "./outputs/finetune/pcb_defect_masked_finetune_sparse_spatial_0.20"
    exp_name: str = "exp"
    num_classes: int = 9
    imgsz: int = 640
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
    lambda_spatial: float = 0.20  # recommended range: [0.01, 0.1]

    @property
    def data_yaml(self) -> str:
        return os.path.join(self.project, "pcb_data.yaml")


class SpatialRegularizedDetectionLoss(v8DetectionLoss):
    def __init__(self, model, lambda_spatial: float = 0.05):
        super().__init__(model)
        self.lambda_spatial = float(lambda_spatial)
        self.last_spatial_loss = torch.tensor(0.0, device=self.device)

    def _unwrap_training_preds(self, preds):
        if isinstance(preds, tuple):
            preds = preds[1]
        if isinstance(preds, dict) and "one2many" in preds and isinstance(preds["one2many"], dict):
            preds = preds["one2many"]
        return preds

    def _decode_from_prediction_dict(self, preds_dict):
        required_keys = {"boxes", "scores", "feats"}
        if not required_keys.issubset(preds_dict.keys()):
            missing = ", ".join(sorted(required_keys.difference(preds_dict.keys())))
            raise TypeError(f"Prediction dict missing required keys: {missing}")

        feats = preds_dict["feats"]
        if not isinstance(feats, (list, tuple)) or not feats:
            raise TypeError(f"Unsupported feats container in prediction dict: {type(feats)}")
        if not all(isinstance(x, torch.Tensor) and x.ndim == 4 for x in feats):
            raise TypeError("Prediction dict feats must be a non-empty sequence of 4D tensors.")

        pred_distri = preds_dict["boxes"].permute(0, 2, 1).contiguous()
        pred_scores = preds_dict["scores"].permute(0, 2, 1).contiguous()
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        return list(feats), pred_scores, pred_bboxes, anchor_points, stride_tensor

    def _score_sequence(self, seq):
        score = 0
        for x in seq:
            if not isinstance(x, torch.Tensor):
                continue
            if x.ndim == 4 and (x.shape[1] == self.no or x.shape[-1] == self.no):
                score += 3
            elif x.ndim == 3 and (x.shape[1] == self.no or x.shape[-1] == self.no):
                score += 2
            elif x.ndim == 4:
                score += 1
        return score

    def _is_detection_feature_sequence(self, seq) -> bool:
        if not seq:
            return False
        for x in seq:
            if not isinstance(x, torch.Tensor) or x.ndim != 4:
                return False
            if x.shape[1] != self.no and x.shape[-1] != self.no:
                return False
        return True

    def _collect_tensor_sequences(self, obj):
        sequences = []
        if isinstance(obj, (list, tuple)):
            if len(obj) > 0 and all(isinstance(x, torch.Tensor) for x in obj):
                sequences.append(list(obj))
            for value in obj:
                sequences.extend(self._collect_tensor_sequences(value))
            return sequences
        if isinstance(obj, dict):
            for value in obj.values():
                sequences.extend(self._collect_tensor_sequences(value))
            return sequences
        return sequences

    def _normalize_feats(self, preds):
        preds = self._unwrap_training_preds(preds)
        candidates = self._collect_tensor_sequences(preds)
        if not candidates:
            raise TypeError(f"Unsupported prediction format for spatial loss: {type(preds)}")

        candidates = [seq for seq in candidates if len(seq) > 0]
        exact_matches = [seq for seq in candidates if self._is_detection_feature_sequence(seq)]
        if exact_matches:
            exact_matches.sort(key=self._score_sequence, reverse=True)
            return exact_matches[0]

        candidates.sort(key=self._score_sequence, reverse=True)
        best = candidates[0]
        if self._score_sequence(best) <= 0:
            raise TypeError("No valid tensor sequence found for detection predictions.")
        raise TypeError(
            "No raw detection feature maps found in predictions. "
            f"Best candidate shapes: {[tuple(x.shape) for x in best if isinstance(x, torch.Tensor)]}"
        )

    def _decode_predictions(self, preds):
        preds = self._unwrap_training_preds(preds)
        if isinstance(preds, dict):
            return self._decode_from_prediction_dict(preds)

        feats = self._normalize_feats(preds)
        batch_size = feats[0].shape[0]

        aligned = []
        for xi in feats:
            if xi.ndim == 4:
                if xi.shape[1] == self.no:
                    aligned.append(xi.view(batch_size, self.no, -1))
                elif xi.shape[-1] == self.no:
                    aligned.append(xi.permute(0, 3, 1, 2).contiguous().view(batch_size, self.no, -1))
                else:
                    raise ValueError(f"Feature map channel mismatch: shape={tuple(xi.shape)}, expected no={self.no}")
            else:
                raise ValueError(f"Unsupported feature ndim={xi.ndim}, expected 4D feature maps.")

        pred_distri, pred_scores = torch.cat(aligned, dim=2).split((self.reg_max * 4, self.nc), dim=1)

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        return feats, pred_scores, pred_bboxes, anchor_points, stride_tensor

    def _spatial_loss_from_boxes(self, boxes_xyxy: torch.Tensor, cls_ids: torch.Tensor, batch_idx: torch.Tensor, img_hw):
        if boxes_xyxy.numel() == 0:
            return boxes_xyxy.new_zeros(())

        h, w = int(img_hw[0]), int(img_hw[1])
        scale = float(max(h, w))
        if scale <= 0:
            scale = 1.0
        scale_tensor = boxes_xyxy.new_tensor(scale)

        bsz = int(batch_idx.max().item() + 1) if batch_idx.numel() > 0 else 0
        image_losses: List[torch.Tensor] = []
        for b in range(bsz):
            mask_b = batch_idx == b
            if mask_b.sum() == 0:
                image_losses.append(boxes_xyxy.new_zeros(()))
                continue
            boxes_b = boxes_xyxy[mask_b]
            cls_b = cls_ids[mask_b]
            centers_b = 0.5 * (boxes_b[:, :2] + boxes_b[:, 2:4]) / scale_tensor

            class_losses: List[torch.Tensor] = []
            for c in range(self.nc):
                pts = centers_b[cls_b == c]
                if pts.shape[0] < 2:
                    class_losses.append(boxes_xyxy.new_zeros(()))
                    continue
                # torch.cdist does not support float16 on some CUDA/PyTorch builds.
                dist_mat = torch.cdist(pts.float(), pts.float(), p=2).to(dtype=pts.dtype)
                triu_mask = torch.triu(
                    torch.ones(dist_mat.shape[0], dist_mat.shape[1], device=dist_mat.device, dtype=torch.bool),
                    diagonal=1,
                )
                pair_dists = dist_mat[triu_mask]
                class_losses.append(pair_dists.mean() if pair_dists.numel() > 0 else boxes_xyxy.new_zeros(()))
            image_losses.append(torch.stack(class_losses).mean())
        return torch.stack(image_losses).mean() if image_losses else boxes_xyxy.new_zeros(())

    def _spatial_loss_from_batch_labels(self, batch) -> torch.Tensor:
        # Fallback path for version-specific prediction layouts: use current batch labels.
        img = batch["img"]
        device = img.device
        bboxes = batch["bboxes"].to(device=device)
        cls_ids = batch["cls"].view(-1).to(device=device).long()
        batch_idx = batch["batch_idx"].view(-1).to(device=device).long()
        if bboxes.numel() == 0:
            return img.new_zeros(())

        # Ultralytics label bboxes are normalized xywh here; convert to absolute xyxy.
        h, w = img.shape[2], img.shape[3]
        scale_xyxy = bboxes.new_tensor([w, h, w, h])
        x, y, bw, bh = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]
        x1 = x - bw / 2.0
        y1 = y - bh / 2.0
        x2 = x + bw / 2.0
        y2 = y + bh / 2.0
        boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=1) * scale_xyxy
        return self._spatial_loss_from_boxes(boxes_xyxy, cls_ids, batch_idx, (h, w))

    def _spatial_loss_from_matched_predictions(self, preds, batch) -> torch.Tensor:
        feats, pred_scores, pred_bboxes, anchor_points, stride_tensor = self._decode_predictions(preds)
        device = pred_scores.device
        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]

        cls = batch["cls"].view(-1, 1).to(device=device)
        bboxes = batch["bboxes"].to(device=device)
        batch_idx = batch["batch_idx"].view(-1, 1).to(device=device)
        if bboxes.numel() == 0:
            return pred_scores.new_zeros(())

        targets = torch.cat((batch_idx, cls, bboxes), dim=1).to(dtype=dtype)
        imgsz = torch.tensor(feats[0].shape[2:], device=device, dtype=dtype) * self.stride[0]
        targets = self.preprocess(targets, batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), dim=2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        _, _, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        pred_bboxes_px = pred_bboxes * stride_tensor
        matched_cls = target_scores.argmax(dim=-1).long()

        boxes_all = []
        cls_all = []
        batch_all = []
        for b in range(batch_size):
            pos_mask = fg_mask[b]
            if pos_mask.sum() == 0:
                continue
            boxes_all.append(pred_bboxes_px[b][pos_mask])
            cls_all.append(matched_cls[b][pos_mask])
            batch_all.append(torch.full((int(pos_mask.sum().item()),), b, device=device, dtype=torch.long))

        if not boxes_all:
            return pred_scores.new_zeros(())
        boxes_all = torch.cat(boxes_all, dim=0)
        cls_all = torch.cat(cls_all, dim=0)
        batch_all = torch.cat(batch_all, dim=0)
        _, _, h, w = batch["img"].shape
        return self._spatial_loss_from_boxes(boxes_all, cls_all, batch_all, (h, w))

    def __call__(self, preds, batch):
        det_loss, loss_items = super().__call__(preds, batch)
        try:
            spatial_loss = self._spatial_loss_from_matched_predictions(preds, batch)
        except Exception as exc:
            if not hasattr(self, "_spatial_fallback_warned"):
                print(f"[WARN] Spatial loss fallback to batch labels due to prediction-format mismatch: {exc}")
                self._spatial_fallback_warned = True
            spatial_loss = self._spatial_loss_from_batch_labels(batch)
        self.last_spatial_loss = spatial_loss.detach()
        total_loss = det_loss + self.lambda_spatial * spatial_loss

        if isinstance(loss_items, torch.Tensor):
            loss_items = torch.cat([loss_items, spatial_loss.detach().view(1)], dim=0)
        return total_loss, loss_items


class SpatialDetectionTrainer(DetectionTrainer):
    lambda_spatial_default = 0.05

    def set_model_attributes(self):
        super().set_model_attributes()
        self.loss_names = ("box_loss", "cls_loss", "dfl_loss", "spatial_loss")

        model_ref = self.model.module if hasattr(self.model, "module") else self.model
        lambda_spatial = float(getattr(self, "lambda_spatial_default", 0.05))
        # Important: do not monkey-patch model methods, otherwise checkpoints may become unpicklable.
        model_ref.criterion = SpatialRegularizedDetectionLoss(model_ref, lambda_spatial=lambda_spatial)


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
    backbone_ckpt_path = os.path.join(OUTPUT_ROOT, "pretrain", "masked_pretrain_sparse", "yolov8_backbone_masked_pretrain.pth")
    model_source = os.path.join(WEIGHTS_ROOT, "yolov8s.pt")
    if not os.path.exists(model_source):
        model_source = "yolov8s.pt"

    return FinetuneConfig(
        train_img_dir=train_img_dir,
        val_img_dir=val_img_dir,
        backbone_ckpt_path=backbone_ckpt_path,
        model_source=model_source,
        project=os.path.join(OUTPUT_ROOT, "finetune", "pcb_defect_masked_finetune_sparse_spatial_0.20"),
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
    state_dict = ckpt.get("backbone_state_dict") or ckpt.get("dense_backbone_state_dict")
    if state_dict is None:
        raise KeyError(f"Missing backbone_state_dict in checkpoint: {ckpt_path}")

    backbone = torch.nn.Sequential(*[model.model.model[i] for i in range(backbone_end + 1)])
    msg = backbone.load_state_dict(state_dict, strict=False)
    pretrain_cfg = ckpt.get("config") or {}
    sparse_flag = pretrain_cfg.get("use_sparse_encoder")
    print(
        f"[INFO] backbone loaded from {ckpt_path} | "
        f"missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}, "
        f"use_sparse_encoder={sparse_flag}"
    )


def _common_train_kwargs(cfg: FinetuneConfig) -> Dict:
    return {
        "data": cfg.data_yaml,
        "batch": cfg.batch,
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
        "trainer": SpatialDetectionTrainer,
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
    SpatialDetectionTrainer.lambda_spatial_default = float(cfg.lambda_spatial)

    model = YOLO(cfg.model_source, task="detect")
    load_pretrained_backbone(model, cfg.backbone_ckpt_path, backbone_end=cfg.backbone_end)

    common_kwargs = _common_train_kwargs(cfg)
    print(f"[INFO] Detection finetune starts with baseline model + spatial loss: {cfg.model_source}")
    print(f"[INFO] lambda_spatial={cfg.lambda_spatial:.4f}")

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
    print("[INFO] Using built-in finetune config (spatial regularization enabled):")
    for key, value in asdict(cfg).items():
        print(f"  - {key}: {value}")
    train_detection(cfg)


if __name__ == "__main__":
    main()
