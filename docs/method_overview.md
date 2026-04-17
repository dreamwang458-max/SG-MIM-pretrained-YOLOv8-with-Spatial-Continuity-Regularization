# Method Overview

This document summarizes how the paper `SG-MIM-pretrained YOLOv8 with Spatial Continuity Regularization` maps to the current released code in this repository.

## Research Goal

The project targets PCB defect detection in AOI scenarios, with special emphasis on:

- tiny and low-contrast defects
- heavy texture interference from dense circuit layouts
- fragmented predictions on elongated continuous defects

The method adopts a two-stage design built on YOLOv8.

## Stage-A: Structure-Guided Masked Image Modeling

### Core Idea

Instead of masking PCB images purely at random, the method first estimates where informative PCB structures are located, then uses those cues to guide masked pretraining. This encourages the backbone to learn PCB-specific structural priors from unlabeled data before any supervised detection training.

### Structure Prior Extraction

In the current code, structure priors are computed from four complementary responses:

- edge response
- high-frequency response
- direction consistency
- line response

Relevant file:

- `src/structure_prior.py`

### Mixed Masking Strategy

The masking module combines:

- random masking
- structure-guided masking

Relevant file:

- `src/mask_generator.py`

### Sparse-Convolutional Reconstruction

The masked input is passed through a YOLOv8 backbone encoder and a multi-scale reconstruction head. The current implementation uses sparse-aware processing so masked PCB structures can be reconstructed more effectively from partial observations.

Relevant files:

- `src/pretrain_main.py`
- `src/reconstruction_head.py`
- `src/pretrain_loss.py`

### Public Entry

- `scripts/run_pretrain.py`

## Stage-B: YOLOv8 Finetuning with Spatial Continuity Regularization

### Core Idea

After Stage-A, the pretrained backbone is transferred to downstream defect detection. On top of the standard YOLOv8 detection loss, the method introduces a spatial continuity regularization term during training.

The purpose of this term is to reduce overly scattered same-class predictions and encourage more compact localization for slender, continuous, or structurally coherent PCB defects.

Relevant file:

- `src/finetune_detection_spatial.py`

### Public Entry

- `scripts/run_finetune_spatial.py`

## Data Assumptions in the Current Repository

The released code uses the following default layout:

- training images: `data/images/train`
- validation images: `data/images/val`
- training labels: `data/labels/train`
- validation labels: `data/labels/val`

For pretraining, unlabeled PCB images are read from the default training image directory.

For finetuning, the code expects YOLO-format annotations.

## Defect Classes

The code currently uses nine classes:

- `SH`: short
- `SP`: spur
- `SC`: spurious copper
- `OP`: open circuit
- `MB`: mouse bite
- `HB`: hole breakout / missing hole
- `CS`: conductor scratch
- `CFO`: foreign conductor object
- `BMFO`: foreign base material object

## Reported Paper Metrics

The supplied paper manuscript reports the following results on `DsPCBSD+`:

- `85.5%` mAP@0.5
- `52.3%` mAP@0.5:0.95

These numbers are included here as manuscript context for the project description.

---

# 方法概览

本文档用于说明论文 `SG-MIM-pretrained YOLOv8 with Spatial Continuity Regularization` 与当前仓库代码之间的对应关系。

## 研究目标

项目面向 AOI 场景下的 PCB 缺陷检测，重点解决以下问题：

- 微小、低对比度缺陷难检测
- 复杂线路纹理带来的背景干扰强
- 细长连续型缺陷容易出现碎片化预测

整个方法基于 YOLOv8，并采用两阶段设计。

## Stage-A：结构引导掩码图像建模

### 核心思路

与纯随机掩码不同，方法会先估计 PCB 图像中哪些区域更具有结构信息，再利用这些线索来指导掩码预训练。这样可以让骨干网络在进入有监督检测之前，先从无标注数据中学习 PCB 特有的结构先验。

### 结构先验提取

当前代码中使用了四类互补的结构响应：

- 边缘响应
- 高频响应
- 方向一致性
- 线状响应

对应文件：

- `src/structure_prior.py`

### 混合掩码策略

掩码模块同时结合了：

- 随机掩码
- 结构引导掩码

对应文件：

- `src/mask_generator.py`

### 稀疏卷积式重建

被掩码的输入会经过 YOLOv8 骨干编码器和多尺度重建头。当前实现中加入了稀疏感知处理，使模型能够在部分结构可见的情况下，更有效地恢复 PCB 图像中的关键结构模式。

对应文件：

- `src/pretrain_main.py`
- `src/reconstruction_head.py`
- `src/pretrain_loss.py`

### 公开入口

- `scripts/run_pretrain.py`

## Stage-B：带空间连续性正则的 YOLOv8 微调

### 核心思路

完成 Stage-A 后，预训练骨干被迁移到下游缺陷检测任务中。除了标准 YOLOv8 检测损失外，训练阶段还额外加入了空间连续性正则项。

这个正则项的目标，是降低同类预测框过于分散的情况，让细长、连续或结构一致的 PCB 缺陷获得更紧凑、更连贯的定位结果。

对应文件：

- `src/finetune_detection_spatial.py`

### 公开入口

- `scripts/run_finetune_spatial.py`

## 当前仓库中的数据假设

当前公开代码默认使用如下目录：

- 训练图像：`data/images/train`
- 验证图像：`data/images/val`
- 训练标签：`data/labels/train`
- 验证标签：`data/labels/val`

其中，预训练阶段从默认训练图像目录读取无标注 PCB 图像；微调阶段则默认使用 YOLO 格式标注。

## 缺陷类别

当前代码中共使用 9 个类别：

- `SH`：short
- `SP`：spur
- `SC`：spurious copper
- `OP`：open circuit
- `MB`：mouse bite
- `HB`：hole breakout / missing hole
- `CS`：conductor scratch
- `CFO`：foreign conductor object
- `BMFO`：foreign base material object

## 论文报告指标

所提供论文稿件在 `DsPCBSD+` 数据集上报告了以下结果：

- `85.5%` mAP@0.5
- `52.3%` mAP@0.5:0.95

这里保留这些数字，是为了让项目文档与论文描述保持一致。
