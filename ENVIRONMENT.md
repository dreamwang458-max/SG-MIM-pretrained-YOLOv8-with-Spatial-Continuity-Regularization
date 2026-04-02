# Environment

This project was developed and verified in the following server environment.

## Verified Runtime

- OS: Linux
- Python: `3.8.10`
- pip: `21.1.3`
- GPU: `NVIDIA GeForce RTX 4090 D`
- NVIDIA driver CUDA version: `13.0`
- `nvcc`: `11.8`

## Verified Python Package Versions

- `torch==1.11.0+cu113`
- `torchvision==0.12.0+cu113`
- `ultralytics==8.4.7`
- `numpy==1.23.5`
- `Pillow==9.5.0`
- `PyYAML==6.0`
- `tqdm==4.65.2`

## Recommended Installation

Install PyTorch first:

```bash
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
```

Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Note on `OMP_NUM_THREADS`

On the original training server, `OMP_NUM_THREADS` may be set to an invalid value, which triggers:

```text
libgomp: Invalid value for environment variable OMP_NUM_THREADS
```

If this happens, run one of the following commands before launching training or evaluation:

```bash
unset OMP_NUM_THREADS
```

or

```bash
export OMP_NUM_THREADS=8
```

---

# 环境说明

本项目在以下服务器环境中开发并验证通过。

## 已验证运行环境

- 操作系统：Linux
- Python：`3.8.10`
- pip：`21.1.3`
- GPU：`NVIDIA GeForce RTX 4090 D`
- NVIDIA 驱动对应 CUDA 版本：`13.0`
- `nvcc`：`11.8`

## 已验证 Python 包版本

- `torch==1.11.0+cu113`
- `torchvision==0.12.0+cu113`
- `ultralytics==8.4.7`
- `numpy==1.23.5`
- `Pillow==9.5.0`
- `PyYAML==6.0`
- `tqdm==4.65.2`

## 推荐安装方式

先安装与 CUDA 匹配的 PyTorch：

```bash
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
```

然后安装其余依赖：

```bash
pip install -r requirements.txt
```

## 关于 `OMP_NUM_THREADS` 的说明

在原始训练服务器上，`OMP_NUM_THREADS` 可能被设置成无效值，从而触发下面这个警告：

```text
libgomp: Invalid value for environment variable OMP_NUM_THREADS
```

如果出现这个问题，请在训练或评测前执行下面任一命令：

```bash
unset OMP_NUM_THREADS
```

或者

```bash
export OMP_NUM_THREADS=8
```
