# SG-MIM-pretrained YOLOv8 for PCB Defect Detection

This repository is a public-facing implementation of the two-stage PCB defect detection framework described in the paper `SG-MIM-pretrained YOLOv8 with Spatial Continuity Regularization`.

The project focuses on PCB automated optical inspection (AOI) and targets two core challenges highlighted in the paper:

- tiny and low-contrast defects under complex circuit backgrounds
- fragmented predictions on slender and spatially continuous defects

The current open-source package aligns with the code already included in this repository. It provides:

- Stage-A structure-guided masked image modeling (SG-MIM) pretraining on unlabeled PCB images
- sparse-convolutional reconstruction for masked PCB structure recovery
- Stage-B YOLOv8 finetuning with spatial continuity regularization
- public configuration templates and runnable wrapper scripts

## Project Positioning

This repository is not just a generic YOLOv8 training wrapper. It is a task-oriented research implementation for PCB defect detection, centered on a two-stage learning pipeline:

1. Pretrain the YOLOv8 backbone on unlabeled PCB images with structure-guided masking.
2. Transfer the pretrained backbone to supervised PCB defect detection and optimize it with an additional spatial continuity constraint.

Compared with the earlier generic project description, the current repository should be understood as a paper-aligned implementation of:

- structure-guided self-supervised pretraining
- YOLOv8-based downstream detection
- localization consistency enhancement for elongated PCB defects

## Method Overview

### Stage-A: SG-MIM Pretraining

The pretraining stage learns PCB-specific structural priors from unlabeled images. Instead of using purely random masking, the method first estimates structure importance from four complementary cues:

- edge response
- high-frequency response
- direction consistency
- line response

These cues are fused into a structure importance map, which is then used by a mixed masking generator that combines:

- random masking
- structure-guided masking

The masked PCB image is fed into a YOLOv8 backbone encoder and a lightweight multi-scale reconstruction head. In the current codebase, sparse convolution is used so the encoder can better process partially observed PCB structures.

### Stage-B: Spatially Regularized Finetuning

After pretraining, the YOLOv8 backbone is transferred to the downstream detection stage. During finetuning, the repository adds a spatial continuity regularization term on top of the detection loss to reduce scattered predictions of the same defect and encourage more compact localization on continuous defect regions.

## Paper-to-Code Mapping

The main paper concepts correspond to the current source files as follows:

- `src/pretrain_main.py`: Stage-A pretraining pipeline and masked reconstruction training
- `src/structure_prior.py`: extraction of PCB structure priors from edge, frequency, direction, and line cues
- `src/mask_generator.py`: mixed random/structure-guided masking strategy
- `src/reconstruction_head.py`: multi-scale reconstruction head for image recovery
- `src/pretrain_loss.py`: masked reconstruction loss
- `src/finetune_detection_spatial.py`: Stage-B finetuning with spatial continuity regularization
- `scripts/run_pretrain.py`: public pretraining entry
- `scripts/run_finetune_spatial.py`: public spatial-regularized finetuning entry

## Current Scope of the Released Code

The current public package matches the files already present in this repository and should be read with that scope in mind:

- implemented and runnable: SG-MIM pretraining
- implemented and runnable: spatial continuity regularized finetuning
- included as config reference: `configs/finetune_baseline.yaml`
- not currently exposed as public runners in this package: baseline finetune script and visualization script sources

In other words, the repository already contains the core method proposed in the paper, while some comparative or auxiliary utilities are currently retained only as configuration references or historical artifacts.

## Dataset and Defect Categories

The paper studies nine PCB defect categories, which are also reflected in the current class-name setting of the code:

- `SH`: short
- `SP`: spur
- `SC`: spurious copper
- `OP`: open circuit
- `MB`: mouse bite
- `HB`: hole breakout / missing hole
- `CS`: conductor scratch
- `CFO`: foreign conductor object
- `BMFO`: foreign base material object

The repository expects YOLO-format labeled data for detection finetuning. For pretraining, unlabeled PCB images can be placed directly under the default training image directory.

## Reported Results in the Paper

According to the paper manuscript, experiments on the `DsPCBSD+` dataset report:

- `85.5%` mAP@0.5
- `52.3%` mAP@0.5:0.95

These values come from the paper report itself and should be understood as manuscript results rather than guarantees automatically reproduced by a fresh local run.

## Directory Layout

- `src/`: released core implementation of pretraining and spatially regularized finetuning
- `scripts/`: runnable entry scripts included in the current public package
- `configs/`: experiment configuration templates
- `docs/`: supplementary project notes
- `assets/`: lightweight figures or demo assets
- `data/`: default dataset root expected by the released code
- `outputs/`: default output root for checkpoints and visualizations
- `weights/`: optional local detector weights such as `yolov8s.pt`

## Included Core Files

The main source files currently included under `src/` are:

- `pretrain_main.py`
- `pretrain_loss.py`
- `mask_generator.py`
- `reconstruction_head.py`
- `structure_prior.py`
- `finetune_detection_spatial.py`

## Default Paths

The released code uses local project-relative paths by default:

- unlabeled pretraining images: `data/images/train`
- finetuning train images: `data/images/train`
- finetuning validation images: `data/images/val`
- pretrained checkpoints: `outputs/pretrain/...`
- finetuning outputs: `outputs/finetune/...`
- optional detector initialization weights: `weights/yolov8s.pt`

For compatibility, some modules still fall back to nearby `Data_YOLO/...` directories if they exist, but the primary expected layout is within this repository.

## Config Files

Reference configuration templates are provided in `configs/`:

- `configs/pretrain_default.yaml`
- `configs/finetune_baseline.yaml`
- `configs/finetune_spatial.yaml`

Among them, the baseline configuration is currently kept mainly as an experiment reference, while the public runner in this repository is the spatial-regularized finetuning path.

## Quick Start

Run SG-MIM pretraining:

```bash
python scripts/run_pretrain.py
```

Run spatial continuity regularized finetuning:

```bash
python scripts/run_finetune_spatial.py
```

If you need to understand the paper design before running experiments, see `docs/method_overview.md`.

## Environment

The verified runtime environment is documented in `ENVIRONMENT.md`.

Reference setup:

- Python `3.8.10`
- `torch==1.11.0+cu113`
- `torchvision==0.12.0+cu113`
- `ultralytics==8.4.7`
- CUDA toolkit `11.8`

## Installation

Install the CUDA-matched PyTorch build first:

```bash
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
```

Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

If you encounter the following warning:

```text
libgomp: Invalid value for environment variable OMP_NUM_THREADS
```

run:

```bash
unset OMP_NUM_THREADS
```

or:

```bash
export OMP_NUM_THREADS=8
```

## Project Notes

- This repository description has been updated to match the currently released code and the supplied paper manuscript.
- The environment-related content remains unchanged and is still anchored to `ENVIRONMENT.md`.
- If later versions of the project release baseline runners, visualization tools, or final publication metadata, the documentation can be extended further without changing the current method description.

---

# 基于 SG-MIM 预训练与空间连续性正则的 YOLOv8 PCB 缺陷检测

本仓库是论文 `SG-MIM-pretrained YOLOv8 with Spatial Continuity Regularization` 对应方法的公开实现说明版本，面向 PCB 自动光学检测（AOI）场景下的缺陷检测任务。

论文与当前代码共同聚焦两个核心问题：

- 复杂线路背景下微小、低对比度缺陷难以被稳定表征
- 细长、连续型缺陷容易产生碎片化预测框

结合当前仓库已有代码，本项目已经公开并可直接使用的核心能力包括：

- 基于无标注 PCB 图像的 Stage-A 结构引导掩码预训练（SG-MIM）
- 面向掩码重建的稀疏卷积式结构恢复
- 基于 YOLOv8 的 Stage-B 空间连续性正则化微调
- 公开配置模板与可运行入口脚本

## 项目定位

这个仓库不是一个通用的 YOLOv8 训练壳，而是一个围绕论文方法组织的 PCB 缺陷检测研究项目实现。它的主线是一个两阶段学习流程：

1. 在无标注 PCB 图像上，通过结构引导掩码建模对 YOLOv8 骨干网络进行预训练。
2. 将预训练骨干迁移到有监督缺陷检测任务，并在训练阶段加入空间连续性约束。

因此，当前仓库应被理解为以下三部分的落地实现：

- 结构引导的自监督预训练
- 基于 YOLOv8 的下游 PCB 缺陷检测
- 面向连续缺陷定位一致性的结果约束

## 方法概述

### Stage-A：SG-MIM 预训练

预训练阶段的目标，是从无标注 PCB 图像中学习 PCB 特有的结构先验。与纯随机掩码不同，代码会先从原始图像中提取四类结构线索：

- 边缘响应
- 高频响应
- 方向一致性
- 线状响应

这些线索会融合成结构重要性图，再由混合掩码生成器共同采样两类掩码：

- 随机掩码
- 结构引导掩码

被掩码的 PCB 图像随后送入 YOLOv8 骨干编码器和轻量级多尺度重建头，完成图像重建训练。当前代码中还使用了稀疏卷积思想，使网络在面对部分可见的 PCB 结构时能更有效地进行特征提取与恢复。

### Stage-B：空间连续性正则化微调

完成预训练后，骨干网络会迁移到下游检测任务。微调阶段在常规检测损失之外，加入空间连续性正则项，用于抑制同类缺陷预测过于分散的情况，从而让细长或连续型缺陷的定位结果更紧凑、更一致。

## 论文方法与代码文件对应关系

论文中的主要设计与当前仓库文件可对应为：

- `src/pretrain_main.py`：Stage-A 预训练主流程与掩码重建训练
- `src/structure_prior.py`：PCB 结构先验提取，包含边缘、高频、方向一致性和线响应
- `src/mask_generator.py`：随机掩码与结构引导掩码的混合采样策略
- `src/reconstruction_head.py`：多尺度重建头
- `src/pretrain_loss.py`：掩码重建损失
- `src/finetune_detection_spatial.py`：带空间连续性正则的 Stage-B 检测微调
- `scripts/run_pretrain.py`：公开预训练入口
- `scripts/run_finetune_spatial.py`：公开空间连续性微调入口

## 当前开源版本的范围说明

当前公开代码包以仓库内已经存在的文件为准，建议按下面的范围理解：

- 已实现且可直接运行：SG-MIM 预训练
- 已实现且可直接运行：空间连续性正则化微调
- 已保留为配置参考：`configs/finetune_baseline.yaml`
- 当前版本未作为公开运行脚本提供：baseline 微调入口与可视化源码入口

也就是说，论文的核心方法已经在仓库中落地，但部分对比实验入口或辅助工具，目前仍主要以配置模板或历史残留形式存在。

## 数据集与缺陷类别

论文中关注 9 类 PCB 缺陷，当前代码中的类别缩写也与之对应：

- `SH`：short
- `SP`：spur
- `SC`：spurious copper
- `OP`：open circuit
- `MB`：mouse bite
- `HB`：hole breakout / missing hole
- `CS`：conductor scratch
- `CFO`：foreign conductor object
- `BMFO`：foreign base material object

下游检测阶段默认使用 YOLO 格式标注数据。对于预训练阶段，只需要将无标注 PCB 图像放到默认训练图像目录中即可启动预训练流程。

## 论文报告结果

根据论文稿件内容，在 `DsPCBSD+` 数据集上的报告结果为：

- `85.5%` mAP@0.5
- `52.3%` mAP@0.5:0.95

这里的数值属于论文稿件中的实验结果说明，应理解为论文报告结果，而不是对任意本地新训练过程的自动复现实验保证。

## 目录结构

- `src/`：当前公开的预训练与空间连续性微调核心实现
- `scripts/`：当前版本实际提供的可运行入口脚本
- `configs/`：实验配置模板
- `docs/`：补充项目文档
- `assets/`：轻量级图片或演示资源
- `data/`：代码默认使用的数据目录
- `outputs/`：默认输出目录，用于保存 checkpoint 和可视化结果
- `weights/`：可选的本地检测器初始权重，例如 `yolov8s.pt`

## 已包含的核心文件

当前 `src/` 目录下实际包含的主要源码为：

- `pretrain_main.py`
- `pretrain_loss.py`
- `mask_generator.py`
- `reconstruction_head.py`
- `structure_prior.py`
- `finetune_detection_spatial.py`

## 默认路径

当前公开代码默认使用项目内部相对路径：

- 预训练无标注图像：`data/images/train`
- 微调训练图像：`data/images/train`
- 微调验证图像：`data/images/val`
- 预训练 checkpoint：`outputs/pretrain/...`
- 微调输出：`outputs/finetune/...`
- 可选检测器初始化权重：`weights/yolov8s.pt`

为兼容历史目录，部分模块仍会在附近存在 `Data_YOLO/...` 时自动回退使用，但主推荐路径已经统一在本仓库内部。

## 配置文件

`configs/` 中当前提供了以下参考配置：

- `configs/pretrain_default.yaml`
- `configs/finetune_baseline.yaml`
- `configs/finetune_spatial.yaml`

其中 baseline 配置目前主要保留为实验参考，而当前仓库实际公开的运行入口是带空间连续性正则项的微调流程。

## 快速开始

运行 SG-MIM 预训练：

```bash
python scripts/run_pretrain.py
```

运行带空间连续性正则项的检测微调：

```bash
python scripts/run_finetune_spatial.py
```

如果你希望先从论文方法角度理解项目结构，可以查看 `docs/method_overview.md`。

## 环境

已经验证过的运行环境记录在 `ENVIRONMENT.md` 中。

参考环境如下：

- Python `3.8.10`
- `torch==1.11.0+cu113`
- `torchvision==0.12.0+cu113`
- `ultralytics==8.4.7`
- CUDA toolkit `11.8`

## 安装

先安装与 CUDA 匹配的 PyTorch 版本：

```bash
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
```

然后安装其余依赖：

```bash
pip install -r requirements.txt
```

如果遇到下面这个警告：

```text
libgomp: Invalid value for environment variable OMP_NUM_THREADS
```

可以执行：

```bash
unset OMP_NUM_THREADS
```

或者：

```bash
export OMP_NUM_THREADS=8
```

## 项目说明

- 本 README 已根据当前仓库已有代码与所提供论文内容，重新整理为“论文方法对应的项目说明”。
- 环境相关内容保持不变，仍以 `ENVIRONMENT.md` 为准。
- 如果后续补充 baseline 运行脚本、可视化工具或最终论文发表信息，可以在现有说明基础上继续扩展。
