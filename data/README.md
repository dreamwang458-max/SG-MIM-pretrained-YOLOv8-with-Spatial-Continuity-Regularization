# Data Layout

This project uses YOLO-style data organization for downstream PCB defect detection, while the pretraining stage reads unlabeled PCB images from the default training-image directory.

Recommended structure:

- `data/images/train/`
- `data/images/val/`
- `data/labels/train/`
- `data/labels/val/`

## Finetuning Labels

Label format:

```text
class_id x_center y_center width height
```

All coordinates follow standard YOLO normalized annotation format.

## Class Mapping Used by the Current Code

- `0`: `SH` - short
- `1`: `SP` - spur
- `2`: `SC` - spurious copper
- `3`: `OP` - open circuit
- `4`: `MB` - mouse bite
- `5`: `HB` - hole breakout / missing hole
- `6`: `CS` - conductor scratch
- `7`: `CFO` - foreign conductor object
- `8`: `BMFO` - foreign base material object

## Pretraining Note

For Stage-A SG-MIM pretraining, the current released code reads images from `data/images/train` by default. This stage is designed for unlabeled PCB images, so label files are not required for pretraining itself.

---

# 数据目录说明

本项目在下游 PCB 缺陷检测阶段采用 YOLO 风格的数据组织方式；而在预训练阶段，程序会默认从训练图像目录中读取无标注 PCB 图像。

推荐目录结构如下：

- `data/images/train/`
- `data/images/val/`
- `data/labels/train/`
- `data/labels/val/`

## 微调阶段标签格式

标签格式为：

```text
class_id x_center y_center width height
```

所有坐标都遵循标准 YOLO 归一化标注格式。

## 当前代码使用的类别映射

- `0`：`SH` - short
- `1`：`SP` - spur
- `2`：`SC` - spurious copper
- `3`：`OP` - open circuit
- `4`：`MB` - mouse bite
- `5`：`HB` - hole breakout / missing hole
- `6`：`CS` - conductor scratch
- `7`：`CFO` - foreign conductor object
- `8`：`BMFO` - foreign base material object

## 预训练说明

对于 Stage-A 的 SG-MIM 预训练，当前公开代码默认从 `data/images/train` 读取图像。这个阶段面向无标注 PCB 图像，因此预训练本身不依赖标签文件。
