# 02 · 安装：创建环境 → 装 PyTorch → 装 YOLOX

> 本篇讲什么：从零建好 conda 环境，装 cu128 版 PyTorch，从内网 GitLab 拿到本仓库并以可编辑模式安装 YOLOX；最后介绍仓库自带的一键安装脚本。

装好之后用 [03-verify-and-inference.md](03-verify-and-inference.md) 做验收。2.3 克隆下来的目录就是仓库根目录，**之后的命令都在仓库根目录执行**（已 `conda activate yolox`）。

## 2.1 创建环境

```powershell
conda create -n yolox python=3.12 -y
conda activate yolox
python -V
```

> 没有 conda 的话，venv 也可以：`python -m venv .venv` + `.venv\Scripts\activate`。

> Windows 提示：未激活环境时输 `python` 可能命中应用商店的假 python（报 "Python was not found"）。
> 激活后确认 `where.exe python` 指向你的环境。

## 2.2 安装 PyTorch

```powershell
pip install --index-url https://download.pytorch.org/whl/cu128 `
  --extra-index-url https://pypi.org/simple `
  torch==2.7.1+cu128 torchvision==0.22.1+cu128
```

三个要点：

1. **必须写 `+cu128`**。写 `torch==2.7.1` 时，`==` 会忽略本地版本号，可能命中镜像里的 CPU 版。
2. **`--extra-index-url` 是拉依赖用的**（filelock、sympy、networkx、jinja2、fsspec、pillow、numpy）。
   PyTorch 索引里没有这些包，只给 `--index-url` 会报 `Could not find a version ... filelock`。
   国内可把它换成 `https://mirrors.aliyun.com/pypi/simple`。
3. **下载约 3 GB**。国内直连 `download.pytorch.org` 很慢，可以用镜像先下轮子再本地装：

**不想用一键脚本时手敲**（2.5 的 `install_torch_cn.ps1` 做的就是这件事）：

```powershell
# 国内镜像（交大）实测 8–13 MB/s；注意它是扁平目录，不能当 --index-url 用
$base = "https://mirror.sjtu.edu.cn/pytorch-wheels/cu128"
curl.exe -L -o "torch-2.7.1+cu128-cp312-cp312-win_amd64.whl" `
  "$base/torch-2.7.1%2Bcu128-cp312-cp312-win_amd64.whl"
curl.exe -L -o "torchvision-0.22.1+cu128-cp312-cp312-win_amd64.whl" `
  "$base/torchvision-0.22.1%2Bcu128-cp312-cp312-win_amd64.whl"
pip install .\torch-2.7.1+cu128-cp312-cp312-win_amd64.whl `
            .\torchvision-0.22.1+cu128-cp312-cp312-win_amd64.whl
```

> 注意用 `-o` 显式指定文件名，不要用 `-O`：URL 里的 `+` 是 `%2B` 编码的，`-O` 会把文件存成
> `torch-2.7.1%2Bcu128-....whl`，pip 会因文件名不合法而拒绝安装。

验证：

```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# 期望：2.7.1+cu128 12.8 True
```

> 更稳妥的做法是跑仓库自带的体检脚本（会真跑一次卷积前向+反向，比只看 `is_available()` 可靠）：
> `python yolox\scripts\torch_selftest.py`，退出码 0 才算通过。

> 换卡/换驱动时按 [01-gpu-and-torch.md](01-gpu-and-torch.md) 的三条规则重选版本：换轮子档位时 `cu128` 和 `+cu128` 要一起改，torch 版本号也要换成带该档位轮子的版本。

## 2.3 从内网 GitLab 安装（推荐）

本仓库（**YOLOX 源码 + 抓取流水线的合并仓库**）在内网 GitLab：

```powershell
git clone http://gitlab.fai.xin/robot-dev/CZ_zhanting/lebai_yolox_pick.git
cd lebai_yolox_pick
```

克隆得到的目录就是**仓库根目录**。克隆后 **YOLOX 本体在 `yolox\` 子目录**，安装命令：

```powershell
pip install -e yolox --no-deps --no-build-isolation
```

为什么推荐走内网 GitLab：

- **内网直连，比从 GitHub clone 快得多**（GitHub 在国内经常卡）；
- **预训练权重 `yolox\pretrained\yolox_s.pth` 已随仓库提供**（约 68.7 MB），不用再等 GitHub Releases
  （原来实测只有 14 kB/s，基本下不动）。

> 已经拿到本仓库的话跳过 clone，在仓库根目录直接执行 `pip install -e yolox --no-deps --no-build-isolation` 即可；
> 依赖的安装见 2.4，或者用 2.5 的一键脚本一次装完。

## 2.4 安装 YOLOX

拿不到内网仓库时，把官方源码 clone 到仓库根的 `yolox\` 目录（**已经内网克隆过的跳过第一条**）：

```powershell
# 只有没有内网仓库时才需要：官方源码放进 yolox\ 子目录
git clone https://github.com/Megvii-BaseDetection/YOLOX.git yolox

# 依赖
# 用 contrib 版（opencv-python 的超集），避免两个 cv2 包互相覆盖
pip install opencv-contrib-python loguru tqdm thop tabulate psutil pycocotools onnx onnxruntime tensorboard wheel

# 可编辑安装 YOLOX（源码在 yolox\ 子目录）
pip install -e yolox --no-deps --no-build-isolation
```

| 做法 | 原因 |
|---|---|
| `tensorboard` **必须装** | `yolox\yolox\core\trainer.py` 顶层 import 它，不装的话 demo 能跑、训练入口直接 `ModuleNotFoundError` |
| 用 `-e` 可编辑安装 | 改 `yolox\exps\*.py` 立即生效，不用重装 |
| `--no-deps` | `requirements.txt` 钉了 `onnx-simplifier==0.4.10`（老包，会拉扯 onnx/protobuf 版本），且用 `>=` 会把你刚装好的 cu128 torch 顶回 CPU 版 |
| `--no-build-isolation` | 用环境里已有的 setuptools，跳过联网拉构建依赖 |

**不需要装 CUDA Toolkit，也不需要装 MSVC**：`yolox\setup.py` 里有 `if sys.platform != "win32"`，
Windows 上不编译 `yolox._C` 扩展，`pip install -e yolox` 几秒完成、零编译。
代价只是 COCO 评估走标准 `pycocotools`（`coco_evaluator.py` 有 try/except 兜底），慢一点但数值一致。

> 也**不要**在环境里再 `conda install cudatoolkit`：PyTorch 轮子自带全套 CUDA DLL，多装一套会抢 PATH，
> 这是 Windows 上 `no kernel image is available` 的常见诱因。

## 2.5 一键安装脚本

2.2 + 2.4 的步骤，仓库里都有脚本（`yolox\scripts\` 下），先 `conda activate yolox` 再跑。

### 2.5.1 `setup_yolox.ps1`

```powershell
conda activate yolox
powershell -ExecutionPolicy Bypass -File yolox\scripts\setup_yolox.ps1
# 先预览要执行什么（不实际安装）：
powershell -ExecutionPolicy Bypass -File yolox\scripts\setup_yolox.ps1 -DryRun
# torch 已经装好、只想装剩下的：
powershell -ExecutionPolicy Bypass -File yolox\scripts\setup_yolox.ps1 -SkipTorch
```

- 默认 `-EnvRoot` 取**当前激活的 conda 环境**（`$env:CONDA_PREFIX`）；没激活就显式传 `-EnvRoot <你的 conda 环境目录>`。
- 默认 `-RepoRoot` 取**脚本的上一级**，也就是 `yolox\`。
- 常用参数：`-SkipTorch`（跳过 torch 安装）、`-DryRun`（只打印将执行的命令）、`-SkipDemo`（跳过下载权重 + 单图 demo）。
- 它会依次：装 torch cu128 → 跑 `yolox\scripts\torch_selftest.py` 验 GPU → 装依赖 → 进 `yolox\` 目录执行 `pip install -e .` → 跑 `yolox\scripts\check_env.py` 体检 → 跑单图 demo。
  权重已在仓库里，脚本会检测到 `yolox\pretrained\yolox_s.pth` 存在（大于 60 MB）而跳过下载。
- 脚本是**幂等**的，可以重复跑。

### 2.5.2 `install_torch_cn.ps1`

```powershell
conda activate yolox
powershell.exe -NoProfile -ExecutionPolicy Bypass -File yolox\scripts\install_torch_cn.ps1
# 预览 / 换参数：
powershell.exe -NoProfile -ExecutionPolicy Bypass -File yolox\scripts\install_torch_cn.ps1 -DryRun
```

- 从交大镜像 `https://mirror.sjtu.edu.cn/pytorch-wheels/cu128` 把两个 cu128 轮子下到**仓库根的 `wheels\`**
  （默认 `-WheelsDir` 就是仓库根下的 `wheels\`），实测约 8–13 MB/s，3.05 GB 大约 **4~6 分钟**；
  下完自动 `pip install` 本地轮子，最后跑 `torch_selftest.py` 验证。
- 可调参数：`-DryRun`、`-EnvRoot`、`-WheelsDir`（轮子缓存位置）、`-Mirror` / `-PypiIndex`（换源）、`-Wheels`（换具体轮子文件名）。
- **离线时**：只要仓库根 `wheels\` 里已有这两个轮子，直接本地装：

```powershell
pip install .\wheels\torch-2.7.1+cu128-cp312-cp312-win_amd64.whl `
            .\wheels\torchvision-0.22.1+cu128-cp312-cp312-win_amd64.whl
```

- 典型组合：先用 `install_torch_cn.ps1` 把 3 GB 的 torch 装好，再跑 `setup_yolox.ps1 -SkipTorch` 装其余部分。

---

**下一步**：[03-verify-and-inference.md](03-verify-and-inference.md) 体检环境、跑通单图推理。

← 返回 [README](../README.md)
