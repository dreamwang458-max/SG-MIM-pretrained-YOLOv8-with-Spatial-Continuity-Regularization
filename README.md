# PCB Defect Pretraining and Finetuning

This repository contains the open-source code package extracted from `DCA/innovate/Pretrain` and adapted to run as a self-contained project under `pcb_pretrain_oss`.

Current contents include:

- masked pretraining code
- baseline finetuning code
- spatial-loss finetuning code
- visualization utilities
- environment and dependency notes
- runnable wrapper scripts
- public YAML config templates

## Directory Layout

- `src/`: copied and adapted core source code
- `scripts/`: direct entry scripts for common workflows
- `configs/`: public experiment config templates
- `docs/`: supplementary usage and release notes
- `assets/`: lightweight figures or demo assets
- `data/`: default dataset root expected by the copied code
- `outputs/`: default output root for checkpoints and visualizations
- `weights/`: optional local detector weights such as `yolov8s.pt`

## Included Core Files

The main source files under `src/` are:

- `pretrain_main.py`
- `pretrain_loss.py`
- `mask_generator.py`
- `reconstruction_head.py`
- `structure_prior.py`
- `finetune_detection.py`
- `finetune_detection_spatial.py`
- `visualize_mask_components.py`
- `visualize_mask_reconstruction.py`

## Default Paths

The copied code has been adjusted so that default paths point inside this package:

- training images: `data/images/train`
- validation images: `data/images/val`
- pretrained checkpoints: `outputs/pretrain/...`
- finetuning outputs: `outputs/finetune/...`
- optional detector backbone weights: `weights/yolov8s.pt`

For convenience, some scripts still fall back to nearby `Data_YOLO/...` directories if they exist, but the primary default layout is now local to `pcb_pretrain_oss`.

## Config Files

Reference config templates are provided in `configs/`:

- `configs/pretrain_default.yaml`
- `configs/finetune_baseline.yaml`
- `configs/finetune_spatial.yaml`

These files document the recommended default arguments for the released code.

## Quick Start

Run pretraining:

```bash
python scripts/run_pretrain.py
```

Run baseline finetuning:

```bash
python scripts/run_finetune.py
```

Run spatial-loss finetuning:

```bash
python scripts/run_finetune_spatial.py
```

Run structure-aware mask visualization:

```bash
python scripts/run_visualize_mask_components.py
```

Run masked reconstruction visualization:

```bash
python scripts/run_visualize_mask_reconstruction.py
```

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

## Recommended Additions

1. Add dataset preparation documentation under `docs/`.
2. Add explicit training, finetuning, and evaluation command examples.
3. Review comments, logs, and hard-coded assumptions for public readability.
4. Add citation information for the final paper or preprint.

---

# PCB 缺陷预训练与微调

这个仓库包含了从 `DCA/innovate/Pretrain` 中提取并整理出来的开源代码，并已适配为可以在 `pcb_pretrain_oss` 目录下独立运行的项目。

当前内容包括：

- 掩码预训练代码
- baseline 微调代码
- spatial loss 微调代码
- 可视化工具
- 环境与依赖说明
- 可直接运行的入口脚本
- 公开的 YAML 配置模板

## 目录结构

- `src/`：复制并改造后的核心源码
- `scripts/`：常用流程的直接入口脚本
- `configs/`：公开实验配置模板
- `docs/`：补充说明与发布文档
- `assets/`：轻量级图片或演示资源
- `data/`：代码默认使用的数据目录
- `outputs/`：默认输出目录，用于保存 checkpoint 和可视化结果
- `weights/`：可选的本地检测器初始权重，例如 `yolov8s.pt`

## 已包含的核心文件

`src/` 下的主要源码包括：

- `pretrain_main.py`
- `pretrain_loss.py`
- `mask_generator.py`
- `reconstruction_head.py`
- `structure_prior.py`
- `finetune_detection.py`
- `finetune_detection_spatial.py`
- `visualize_mask_components.py`
- `visualize_mask_reconstruction.py`

## 默认路径

复制后的代码默认路径已经统一改到当前开源目录内部：

- 训练图像：`data/images/train`
- 验证图像：`data/images/val`
- 预训练 checkpoint：`outputs/pretrain/...`
- 微调输出：`outputs/finetune/...`
- 可选的检测器初始权重：`weights/yolov8s.pt`

为了方便兼容，部分脚本仍会在附近存在 `Data_YOLO/...` 时自动回退使用，但主推荐目录结构已经切换到 `pcb_pretrain_oss` 内部。

## 配置文件

`configs/` 中已经提供了参考配置模板：

- `configs/pretrain_default.yaml`
- `configs/finetune_baseline.yaml`
- `configs/finetune_spatial.yaml`

这些文件用于说明开源版本建议使用的默认参数。

## 快速开始

运行预训练：

```bash
python scripts/run_pretrain.py
```

运行 baseline 微调：

```bash
python scripts/run_finetune.py
```

运行 spatial loss 微调：

```bash
python scripts/run_finetune_spatial.py
```

运行结构感知掩码可视化：

```bash
python scripts/run_visualize_mask_components.py
```

运行掩码重建可视化：

```bash
python scripts/run_visualize_mask_reconstruction.py
```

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

## 仍建议补充的内容

1. 在 `docs/` 中补充数据准备说明。
2. 补充训练、微调和评测命令示例。
3. 进一步检查注释、日志和硬编码假设，使其更适合公开发布。
4. 补充最终论文或预印本的引用信息。
