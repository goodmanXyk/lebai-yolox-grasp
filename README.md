# 乐白 LM3-L1 · YOLOX 视觉抓取

一个仓库装两件事：

1. **YOLOX 完整部署**（Windows + NVIDIA GPU）——源码就在 `yolox/`，**可以从内网 GitLab 直接
   clone / `pip install -e`，不用再去 GitHub 拉**；预训练权重也随仓库提供。
2. **乐白机械臂 + RealSense D435 的 YOLOX 抓取流水线**（`pick/`）——4 类物体
   （mouse / plug / screwdriver / remote）实时检测 + 掩码分割几何 + 状态机自动抓放。

> 手眼标定（相机在基座系下的位姿）在另一个仓库：
> [lebai_calibrate/eye2hand](http://gitlab.fai.xin/robot-dev/CZ_zhanting/lebai_calibrate/eye2hand)。
> 本仓库的抓取代码里已经内置了那次的标定结果。

---

## 1. 目录

```text
.
├── yolox/                  YOLOX v0.3.0 完整源码（Apache-2.0，上游 Megvii）
│   ├── yolox/              算法包
│   ├── tools/              demo / train / eval / export_onnx
│   ├── exps/               实验配置（含 exps/mini 的冒烟测试配置）
│   ├── scripts/            本机加的 Windows 辅助脚本（体检、一键装、摄像头）
│   ├── pretrained/         yolox_s.pth（COCO 预训练权重，68.7 MB，随仓库提供）
│   └── assets/ datasets/mini/   demo 图和冒烟测试用的 3 张图
├── pick/                   乐白 YOLOX 抓取流水线
│   ├── app/                识别服务 + 抓取状态机 + 机械臂封装 + 采集脚本
│   ├── training/           训练配置 / 训练入口 / VOC→COCO / 半自动标注
│   ├── dataset/            4 类数据集（100 张图 + 100 个 VOC XML）
│   ├── models/             best_ckpt.pth（4 类训练结果，68.5 MB，随仓库提供）
│   └── requirements.txt
├── docs/                   部署与训练的详细文档（01~06）
├── wheels/                 3 GB torch 轮子离线缓存（.gitignore，不进 git）
└── YOLOX_outputs/          训练产物（.gitignore，不进 git）
```

---

## 2. 跑起来（首次装环境 20~40 分钟，之后 1 分钟）

```powershell
# 1) 环境
conda create -n yolox python=3.12 -y
conda activate yolox

# 2) PyTorch（Windows 必须用官方 CUDA 轮子，pip install torch 会装成 CPU 版）
#    国内网络：先用交大镜像把 3 GB 轮子下到 wheels\ 并安装（约 4~6 分钟）
powershell -ExecutionPolicy Bypass -File yolox\scripts\install_torch_cn.ps1

# 3) YOLOX：装依赖 + pip install -e yolox + 体检 + 单图 demo
#    （torch 已就位，用 -SkipTorch 跳过；能直连官方源的话可以省掉第 2 步）
powershell -ExecutionPolicy Bypass -File yolox\scripts\setup_yolox.ps1 -SkipTorch

# 4) 抓取流水线的额外依赖（RealSense / 乐白 SDK / Flask）
pip install -r pick\requirements.txt

# 5) 抓取流水线（只开识别 + 网页，不动机械臂；机械臂那步在网页上手动点）
python pick\app\detect_service.py
# 浏览器打开 http://127.0.0.1:5002/
```

两个脚本分工：

- `install_torch_cn.ps1`：从交大镜像下 cu128 的 torch/torchvision 到 `wheels\`，装好并验证
  GPU kernel 能跑（官方源实测 0.17 MB/s，镜像 8~13 MB/s）。
- `setup_yolox.ps1`：装依赖 + `pip install -e yolox` + 体检 + 跑单图 demo。
  它自己也会装 torch（走官方源），所以国内网络一定要带 `-SkipTorch`；
  能直连官方源的话，单跑 `setup_yolox.ps1` 也可以。

参数：`-SkipTorch` / `-SkipDemo` / `-DryRun`，环境不是当前激活的那个就加
`-EnvRoot "C:\...\envs\yolox"`。

---

## 3. 两条主线怎么走

### 主线 A：YOLOX 部署 / 训练 / 导出

| 文档 | 讲什么 |
|---|---|
| [docs/01-gpu-and-torch.md](docs/01-gpu-and-torch.md) | 选 torch 版本：GPU 算力决定下限、驱动决定上限、Windows 的坑 |
| [docs/02-install.md](docs/02-install.md) | 创建环境、装 torch、**从内网 GitLab 安装**、一键脚本、离线 wheel |
| [docs/03-verify-and-inference.md](docs/03-verify-and-inference.md) | 环境体检、单图推理、摄像头 |
| [docs/04-train-custom-dataset.md](docs/04-train-custom-dataset.md) | 数据格式、训练参数、四类物体实战、半自动标注、评估 |
| [docs/05-export-onnx.md](docs/05-export-onnx.md) | 导出 ONNX 并验证 |
| [docs/06-faq.md](docs/06-faq.md) | 常见错误排查表 |

### 主线 B：乐白机械臂抓取

| 文档 | 讲什么 |
|---|---|
| [pick/README.md](pick/README.md) | 流水线架构、状态机、所有可调参数、运行与调试、安全约定 |
| [docs/04-train-custom-dataset.md](docs/04-train-custom-dataset.md) | 数据集从哪来、怎么标、怎么训出 `pick/models/best_ckpt.pth` |

抓取链路一句话：

```text
D435 彩色+深度 → YOLOX 检出 4 类 → 框内颜色分割出掩码（中心/长边角度）
→ 像素+深度 → 相机系 3D → T_base_cam → 基座系
→ 状态机：安全 Z 平移 → 垂直下探 → 夹爪闭合 → 抬起 → 放到固定放置位 → 下一个
```

---

## 4. 实测结果（本机 RTX 5060 Laptop 8 GB）

### 四类检测模型

| 指标 | 值 |
|---|---|
| 数据集 | 100 张 1280×720，4 类，389 个框（remote 100 / mouse 99 / plug 97 / screwdriver 93） |
| 训练 | yolox_s，640×640，100 epoch，batch 8，fp16，从 COCO 预训练微调 |
| 验证集 | **AP@50 = 0.979，AP@50-95 = 0.923**（best AP 92.28） |
| 每类 AP@50-95 | remote 99.2 / mouse 95.1 / plug 92.8 / screwdriver 82.0 |

### 推理速度（yolox_s @640，batch 1）

| 场景 | 结果 |
|---|---|
| fp32 | 7.58 ms / 132 FPS |
| `--fuse` 后 | 6.17 ms / 162 FPS |
| 摄像头 1080p 端到端（`yolox\scripts\live_window.py`） | 29.9 FPS（被相机 30 fps 上限锁死，GPU 单帧 6.5 ms） |

### 抓取

| 项 | 值 |
|---|---|
| 安全 Z | 140 mm（基座系） |
| 抓取流程 | 安全 Z 平移 → 垂直下探 → 闭合 → 抬起 → 直线去放置位 → 张开 → 下一个 |
| 手眼精度 | ±2 mm 量级（见 eye2hand 仓库），抓取横向偏差主要由它决定 |

---

## 5. 硬件

| 项 | 规格 |
|---|---|
| 相机 | Intel RealSense D435（彩色 1280×720@30，深度 640×480 align 到彩色） |
| 机械臂 | 乐白 LM3-L1，IP `192.168.10.89`（可用环境变量 `LEBAI_ROBOT_IP` 覆盖） |
| 夹爪 | 乐白 LMG90，TCP = 沿法兰 Z 轴外伸 174 mm，无旋转 |
| GPU | 本机 RTX 5060 Laptop 8 GB（sm_120，必须 cu128 的 torch ≥ 2.7） |

---

## 6. 注意

- **`detect_service.py` 一启动就连相机和机械臂**（`robot.py` 在 import 时就 connect + 上使能），
  跑之前确认机器人周围没人、状态 IDLE。
- 自动抓取默认**关闭**，要在网页上点「开始自动抓取」；急停在手边。
- `grasp_controller.dry_run = True` 可以只打日志、不动机械臂，先这样验证一遍链路。
- 本仓库**不含视觉伺服**（IBVS）。伺服抓取按计划单独立项，不在这里做。
- 手眼矩阵写死在 `pick/app/detect_service.py` 顶部。**换相机 / 动了相机必须重新标定**
  （流程见 eye2hand 仓库），然后把新矩阵贴过去。

---

## 7. 命令速查（仓库根目录）

> 下面的 `train` / `eval` 用的是默认 COCO 配置，需要先把 COCO 数据放到
> `yolox\datasets\COCO\`（见 [docs/04](docs/04-train-custom-dataset.md) 4.1）；
> 没有 COCO 数据就先跑 4.1 里的 mini 冒烟测试，或直接用 `pick\` 的四类数据。

```powershell
python yolox\scripts\check_env.py                                        # 环境体检（真跑 GPU kernel）
python yolox\tools\demo.py image -f yolox\exps\default\yolox_s.py -c yolox\pretrained\yolox_s.pth --path yolox\assets\dog.jpg --device gpu --save_result
python yolox\tools\demo.py webcam -f yolox\exps\default\yolox_s.py -c yolox\pretrained\yolox_s.pth --device gpu --camid 0
python yolox\tools\train.py -f yolox\exps\default\yolox_s.py -d 1 -b 16 --fp16 -o
python yolox\tools\eval.py -f yolox\exps\default\yolox_s.py -c yolox\pretrained\yolox_s.pth -b 16 -d 1 --conf 0.001 --nms 0.65 --fp16 --fuse
python yolox\tools\export_onnx.py -f yolox\exps\default\yolox_s.py -c yolox\pretrained\yolox_s.pth --output-name yolox_s.onnx --no-onnxsim

python pick\app\capture_dataset.py                                       # 采数据（空格存图）
python pick\training\voc_to_coco.py                                      # VOC -> COCO + 划分
python pick\training\train.py -f pick\training\yolox_s_multiclass.py -d 1 -b 8 --fp16 -c yolox\pretrained\yolox_s.pth
python pick\app\detect_service.py                                        # 识别 + 网页（http://127.0.0.1:5002/）
```

## 8. 许可证

- `yolox/` 是 Megvii YOLOX 的源码（**Apache-2.0**），保留原 LICENSE；
- YOLOX 算法本身协议干净，但**不要**换成 Ultralytics 的代码/权重（AGPL-3.0），
  商用选型对比见 [docs/detector-license-options.md](docs/detector-license-options.md)。
