# Data Layout

Place your dataset under this directory if you want to use the built-in default paths.

Expected structure:

- `data/images/train/`
- `data/images/val/`
- `data/labels/train/`
- `data/labels/val/`

Label format:

```text
class_id x_center y_center width height
```

All coordinates follow standard YOLO normalized annotation format.

---

# 数据目录说明

如果你希望直接使用代码内置的默认路径，请将数据集放在这个目录下。

推荐结构如下：

- `data/images/train/`
- `data/images/val/`
- `data/labels/train/`
- `data/labels/val/`

标签格式为：

```text
class_id x_center y_center width height
```

所有坐标都遵循标准 YOLO 归一化标注格式。
