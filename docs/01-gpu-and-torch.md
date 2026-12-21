# 01 · 准备：先确定 torch 版本

> 本篇讲什么：动手装环境之前，先用 `nvidia-smi` 看清 GPU 与驱动，按三条规则选对 PyTorch 版本，并说明本仓库为什么锁定 torch 2.7.1 + cu128，而不是 PyPI 上的 torch 或更新的 cu130。

这一步错了后面全白费，**花 5 分钟看完 1.2 节**。

## 1.1 查看你的机器

```powershell
nvidia-smi                                                    # 看显卡型号 + 右上角 "CUDA Version"
nvidia-smi --query-gpu=name,compute_cap --format=csv          # 看计算能力（如 12.0）
python -V                                                     # 需要 3.8–3.12
```

## 1.2 版本选择规则

**规则一：先看 GPU 的计算能力（compute capability），它决定 torch 最低版本。**

| GPU 架构 | 计算能力 | 最低 torch | 说明 |
|---|---|---|---|
| Maxwell / Pascal / Volta / Turing | 5.x – 7.5 | 较老版本即可 | 老卡 |
| Ampere（RTX 30 系）/ Ada（RTX 40 系） | 8.0 – 8.9 | 2.x 均可 | 常见 |
| **Blackwell（RTX 50 系）** | **12.0** | **2.7** | 2.7.0 起才有 sm_120 内核，装老版必报错 |

**规则二：再看驱动支持的 CUDA 版本，它是上限。**

`nvidia-smi` 右上角的 `CUDA Version` 就是驱动能跑的最高 CUDA。选轮子时 **`cuXXX` 不能超过它**
（取小于等于它的最近一档）。超过会报 `CUDA driver version is insufficient`。

驱动向下兼容：驱动 12.9 可以跑 cu128 / cu129 的轮子。

**规则三：Windows 上不要 `pip install torch`。**

PyPI（以及国内 PyPI 镜像）的 Windows torch 是 **CPU 版**（约 120 MB），装完 `torch.cuda.is_available()` 恒为 `False`，
而 `nvidia-smi` 一切正常，极易误判。**必须用 PyTorch 官方索引的 CUDA 轮子**（cu128 版约 3 GB，体积差异就是最直接的判别方法）。

## 1.3 本例的选择

| 项 | 值 |
|---|---|
| GPU | RTX 5060 Laptop，8 GB，计算能力 **12.0（sm_120）** |
| 驱动 | 577.12（CUDA 12.9）→ 上限 cu129 |
| 结论 | **torch 2.7.1 + cu128**，torchvision 0.22.1 |

为什么不用更新的 torch：YOLOX 是 2022 年的代码，`yolox\yolox\core\trainer.py`（源码仓库 `yolox\` 里的 Python 包）用了 `torch.cuda.amp.GradScaler` / `autocast`，
高版本已弃用甚至移除。2.7.x 上只报 FutureWarning、功能正常，是兼容性最好的选择。若你坚持用新版，见 [06-faq.md](06-faq.md) 的 6.4 节。

## 1.4 为什么是 cu128（排除法）

把不行的选项逐个划掉，剩下的选择是唯一的：

| 候选 | 行不行 | 原因 |
|---|---|---|
| `pip install torch`（PyPI / 国内 PyPI 镜像） | ❌ | Windows 上给的是 **CPU 版**轮子，只有约 **121 MB**；cu128 的 CUDA 轮子约 **3.05 GB**，体积差 25 倍。装完 `torch.cuda.is_available()` 恒为 `False`，可 `nvidia-smi` 完全正常，最难排查 |
| 老版本 torch（2.6 及更早） | ❌ | **sm_120 内核从 torch 2.7.0 + cu128 才开始提供**；Blackwell（RTX 50 系）装老版会报 `no kernel image is available` |
| cu130 轮子 | ❌ | cu130 要求 NVIDIA 驱动 **≥ 580**；本机驱动 577.12（CUDA 12.9）不够，只能选 cu128 / cu129 |
| torch ≥ 2.9 | ❌ | `torch.cuda.amp.GradScaler` / `autocast` 已被移除，YOLOX 训练会直接 `AttributeError`（改两行可绕，见 [06-faq.md](06-faq.md) 的 6.4 节） |
| **torch 2.7.1 + cu128** | ✅ | 有 sm_120 内核、驱动满足、YOLOX 兼容，三件事同时成立 |

一句话：**sm_120 + 驱动 577.12** 这个组合下，`torch 2.7.1+cu128` 是既跑得起来、又和 YOLOX 兼容的选择。

---

**下一步**：[02-install.md](02-install.md) 创建环境并安装。

← 返回 [README](../README.md)
