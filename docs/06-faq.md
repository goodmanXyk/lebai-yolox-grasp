# 06 · 常见错误与已知问题

> 本篇讲什么：安装/推理/训练三个环节最常见的报错对照表，torch ≥ 2.9 的两处改法，训练流程里踩过并已修复的四个坑，以及 Windows PowerShell 5.1 的传参经验。

报错先按下面的分节查；装环境本身见 [02-install.md](02-install.md)，训练参数见 [04-train-custom-dataset.md](04-train-custom-dataset.md)。

## 6.1 安装/环境

| 现象 | 原因 | 处理 |
|---|---|---|
| `torch.cuda.is_available()` 为 False | 装了 CPU 版 torch | 卸掉重装，命令里带 `+cu128`（见 [02-install.md](02-install.md)） |
| `CUDA driver version is insufficient` | 轮子的 cu 版本高于驱动 | 换低一档（如 cu128/cu129），或升级 NVIDIA 驱动 |
| `no kernel image is available` | ① torch 太老不支持你的 GPU ② 环境里有 conda 版 cudatoolkit 抢 DLL | 升 torch；用 `conda list \| findstr cudatoolkit` 确认环境干净 |
| `python` 报 "Python was not found" | 命中应用商店假 python | 先激活环境，或用环境里 python 的绝对路径 |
| `ModuleNotFoundError: tensorboard` | 漏装 | `pip install tensorboard` |
| `ModuleNotFoundError: yolox` | 移动过项目目录，editable 绑定失效 | 在**仓库根目录**重跑 `pip install -e yolox --no-deps --no-build-isolation` |
| `OMP: Error #15: Initializing libiomp5md.dll` | conda MKL 与 pip torch 各带一份 OpenMP | 临时 `$env:KMP_DUPLICATE_LIB_OK="TRUE"`；根治 `conda install -c conda-forge --force-reinstall intel-openmp` |

## 6.2 推理

| 现象 | 原因 | 处理 |
|---|---|---|
| 很慢、GPU 占用 0% | 忘了 `--device gpu` | 显式加上 |
| 窗口一闪而过 | 按到了键 | 正常；交互窗口用 `demo.py webcam`，按 `q` 退出 |
| 摄像头打不开 | 被其他程序占用 / 索引不对 | 关掉占用程序；试 `--camid 1` |

## 6.3 训练

| 现象 | 原因 | 处理 |
|---|---|---|
| `assert sys.platform != "win32"` | 加了 `--cache` | 去掉 |
| `KeyError: 'optimizer'` | `--resume` 配了官方权重 | 微调只用 `-c`，不加 `--resume` |
| `AssertionError: length must be even` | `-o key=value` 写法错 | 改成 `-o key value` |
| `input size must be multiples of 32` | `input_size` 不合法 | 改成 416/512/640/800 |
| OOM | batch 太大 | `-b` 减半、换小模型、开 `--fp16` |
| `No such file ... instances_train2017.json` | `data_dir` / `*_ann` 不对 | `data_dir=None` 时默认找 `yolox\datasets\COCO`；自己填的路径是相对**运行命令时的当前目录**，所以要在仓库根目录执行 |
| loss 变 NaN | 学习率过大 / 标注越界 | 降 `basic_lr_per_img`，检查 bbox |
| `FutureWarning: torch.cuda.amp.autocast is deprecated` | torch 2.7 的弃用提示 | 无害，可忽略 |

## 6.4 如果你必须用 torch ≥ 2.9

训练会报 `AttributeError: module 'torch.cuda.amp' has no attribute 'GradScaler'`，改两处即可。
（YOLOX 的源码仓库在 `yolox\` 子目录，Python 包目录是里面的 `yolox\`，所以源码文件路径是 `yolox\yolox\...`。）

- `yolox\yolox\core\trainer.py`：`torch.cuda.amp.GradScaler(enabled=...)` → `torch.amp.GradScaler("cuda", enabled=...)`；
  `torch.cuda.amp.autocast(...)` → `torch.amp.autocast("cuda", ...)`
- `yolox\yolox\models\yolo_head.py`：同上（`autocast` 那一行）

## 6.5 已知问题（训练流程里踩过的坑）

这些是 `pick\` 流水线从单类做到四类时踩到、并且已经修掉的问题；换机器 / 重装工具后可能复现，遇到了对照处理：

| 现象 | 原因 / 处理 |
|---|---|
| `Ninja is required to load C++ extensions` | 已修：`yolox\yolox\evaluators\coco_evaluator.py` 里自动降级到原版 pyCOCOeval（Windows 上没装 MSVC 编译器，JIT 编译用不了） |
| `WeightsUnpickler error: ... numpy scalar` | 已修：加载 ckpt 时显式传 `weights_only=False`（本仓库 `pick\app\detect_service.py`、`pick\training\make_proposals.py` 都是这么写的）。torch ≥ 2.6 的 `torch.load` 默认 `weights_only=True`，YOLOX 的 ckpt 里带 numpy 标量会触发 |
| labelImg 滚轮闪退 | 已修：float→int 补丁。labelImg 是单独 pip 装的工具，重装 labelImg 后可能复现 |
| labelImg 第一张图只有 10% 大小 | 已修：窗口显示后重新适配缩放。同上，重装 labelImg 后可能复现 |

## 6.6 PowerShell 5.1 传参：`-c "..."` 会丢引号

Windows PowerShell **5.1** 把 `python -c "..."` 这种带引号的参数传给原生 exe 时，会把内侧双引号剥掉：
`print("a", b)` 到 python 那里变成 `print(a, b)`，代码直接报错，而且报错信息很难看出是引号的问题。

处理办法：**复杂逻辑不要用 `-c` 拼，把要跑的代码写成 .py 文件再执行**。
仓库里的 `yolox\scripts\torch_selftest.py`、`yolox\scripts\check_env.py` 就是因此存在的；`-c` 只留给 `import torch` 这类没有内侧引号的短命令。

---

← 返回 [README](../README.md)
