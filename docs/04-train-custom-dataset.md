# 04 · 训练：在自己的数据集上微调

> 本篇讲什么：YOLOX 训练的数据格式、配置字段、启动参数、临时改配置的写法、监控与评估，最后是 `pick\` 流水线四类物体（mouse / plug / screwdriver / remote）的实战过程与成绩。

以下命令都在**仓库根目录**下执行（已 `conda activate yolox`）。

## 4.1 数据准备

**COCO 格式**（用 `yolox\exps\default\*.py`）：

YOLOX 默认从 YOLOX 源码目录下的 `yolox\datasets\` 找数据，COCO 放这里：

```
yolox\datasets\COCO\
├── annotations\   instances_train2017.json  instances_val2017.json
├── train2017\     图片
└── val2017\
```

> 想放到别处，可以设环境变量 `YOLOX_DATADIR` 指向自己的数据根目录（该目录下仍是 `COCO\...` 结构）。

**自己的数据（COCO json）**：复制模板 `yolox\exps\example\custom\yolox_s.py`，改这几处：

```python
self.data_dir = "datasets/my_data"   # 相对运行命令时的工作目录
self.train_ann = "instances_train2017.json"
self.val_ann   = "instances_val2017.json"
self.num_classes = 3        # ★ 模板里是 71，必须改
```

**VOC 格式（xml）**：用 `yolox\exps\example\yolox_voc\yolox_voc_s.py`，数据放
`yolox\datasets\VOCdevkit\VOC2007\{Annotations, JPEGImages, ImageSets\Main}`，改 `num_classes` 和 `image_sets`。

**不想先准备数据**：可以先跑仓库自带的 3 图微型数据集（`yolox\datasets\mini\`），30 秒验证训练链路通不通：

```powershell
python yolox\tools\train.py -f yolox\exps\mini\yolox_smoke.py -d 1 -b 2 --fp16 -o
```

成功会看到 `start train epoch1` → `epoch: 1/1` → `Save weights` → `best AP is 0.00`（1 张验证图，AP=0 正常）。

## 4.2 配置字段

配置就是 `yolox\exps\` 下的一个 py 类，常用字段：

| 字段 | 默认 | 说明 |
|---|---|---|
| `num_classes` | 80 | 自定义数据集**必须改** |
| `data_dir` | `datasets` | 数据根目录 |
| `input_size` / `test_size` | `(640, 640)` | 必须是 32 的倍数 |
| `max_epoch` | 300 | 微调可降到 30–100 |
| `no_aug_epochs` | 15 | 最后 N 轮关闭 Mosaic/MixUp，YOLOX 关键技巧，别设 0 |
| `eval_interval` | 10 | 每 N 轮评估一次 |
| `data_num_workers` | 4 | Windows 下 0–4 稳妥 |

## 4.3 启动

```powershell
python yolox\tools\train.py -f yolox\exps\default\yolox_s.py -d 1 -b 16 --fp16 -o
```

| 参数 | 说明 |
|---|---|
| `-d 1` | 单卡。**必须写 1**：`world_size=1` 时直接执行，不走 Windows 上易崩的 `torch.distributed` |
| `-b 16` | batch size，8 GB 显存的起点，OOM 就减半 |
| `--fp16` | 混合精度，建议开 |
| `-o` | 预占显存（可选），避免训练中途被别的进程抢 |
| `-c xxx.pth` | **微调**：只载入模型参数，官方权重可直接用 |
| `--resume -c xxx_ckpt.pth` | **续训**：还要载入优化器和轮次，只能接 YOLOX 自己存的 ckpt（官方权重会 `KeyError: 'optimizer'`） |

⛔ 不要加 `--cache`：`launch.py` 里 `assert sys.platform != "win32"`，Windows 直接报错。

**8 GB 显存参考**：yolox_s @640 → `-b 16`；yolox_m → `-b 8`；yolox_l → `-b 4`；yolox_tiny @416 → `-b 32`。

## 4.4 临时改配置（注意写法）

YOLOX 用 `argparse.REMAINDER` + `exp.merge()` 解析参数覆盖，**必须成对的 `key value`**：

```powershell
python yolox\tools\train.py -f yolox\exps\default\yolox_s.py -d 1 -b 16 --fp16 -o max_epoch 2
python yolox\tools\train.py -f yolox\exps\default\yolox_s.py -d 1 -b 16 --fp16 -o max_epoch 100 eval_interval 5
```

`max_epoch=2`（等号）会报 `AssertionError: length must be even`。另外 `merge` 只更新**已存在**的字段，拼错的键被静默忽略。

## 4.5 监控与产物

产物在仓库根下的 `YOLOX_outputs\<exp_name>\`：`train_log.txt`（日志）、`tensorboard/`（曲线）、
`last_epoch_ckpt.pth`（可续训）、`best_ckpt.pth`、`epoch_N_ckpt.pth`。

```powershell
tensorboard --logdir YOLOX_outputs\yolox_s\tensorboard --port 6006
```

日志每行形如：

```
epoch: 1/300, iter: 100/..., total_loss: 12.9, iou_loss: 3.1, l1_loss: 1.2, conf_loss: 7.9, cls_loss: 0.7, lr: 3.1e-04
```

loss 从 20+ 快速降到 8–12 后缓慢下降属正常；`conf_loss` 占比最大也正常。

## 4.6 评估

```powershell
python yolox\tools\eval.py -f yolox\exps\default\yolox_s.py -c yolox\pretrained\yolox_s.pth -b 16 -d 1 `
  --conf 0.001 --nms 0.65 --fp16 --fuse
```

`--conf 0.001 --nms 0.65` 是求 mAP 的标准设置，不要用推理时的 0.3。yolox_s 官方权重在 COCO 上约 40.5 AP。

## 4.7 四类物体实战（本仓库 pick 流水线）

`pick\` 目录是乐白机械臂的 YOLOX 抓取流水线，其中四类物体检测是已经跑通的一套完整示例：数据集、配置、训练入口、部署权重都在仓库里。

### 4.7.1 数据集

- 位置：`pick\dataset\`
  - `JPEGImages\`：100 张 **1280×720** 实拍图
  - `Annotations\`：labelImg 存的 **VOC XML**
  - `classes.txt`：labelImg 用的类名文件
- 类别：`mouse` / `plug` / `screwdriver` / `remote`
- 框数：共 **389 个** —— remote 100、mouse 99、plug 97、screwdriver 93

> 上面是**列举**顺序，不是模型里的类别 id 顺序。`voc_to_coco.py` 按**字母序**给类别编号，
> 所以 `classes_names` 必须写成 `("mouse", "plug", "remote", "screwdriver")`——写错不报错，
> 但框会标错类、每类抓取高度微调也会用错。详见 [../pick/README.md](../pick/README.md) 第 6 节。

训练前先转 COCO 并划分训练/验证集（打乱用固定种子，划分可复现；默认 0.2 验证集）：

```powershell
python pick\training\voc_to_coco.py
# 改验证集比例： --val-ratio 0.3
# 换一种划分：   --seed 1
```

输出到 `pick\dataset\coco\`（`annotations\` + `train2017\` + `val2017\`）。

### 4.7.2 训练配置

`pick\training\yolox_s_multiclass.py`：

- 网络：**yolox_s**（depth 0.33 / width 0.50）
- 输入 **640×640**，**100 epoch**，**batch 8**，**fp16**
- 增强：**mosaic 0.5**、**关掉 mixup**（`mixup_prob=0.0`、`enable_mixup=False`）
- 数据路径按配置文件位置自动定位到 `pick\dataset\coco`，换机器不用改

### 4.7.3 训练命令

在仓库根目录：

```powershell
python pick\training\train.py -f pick\training\yolox_s_multiclass.py -d 1 -b 8 --fp16 -c yolox\pretrained\yolox_s.pth
```

`pick\training\train.py` 是从 YOLOX 官方训练入口复制来的（逻辑一行没改），参数含义与 4.3 完全相同。

### 4.7.4 结果

- best AP **92.28**
- 验证集 **AP@50 = 0.979**、**AP@50-95 = 0.923**
- 每类 AP（见训练日志 `YOLOX_outputs\yolox_s_multiclass\train_log.txt` 里的 `per class AP`）：
  **remote 99.2 / mouse 95.1 / plug 92.8 / screwdriver 82.0**

### 4.7.5 产物与部署

产物在仓库根 `YOLOX_outputs\yolox_s_multiclass\`（`best_ckpt.pth`、`train_log.txt`、`tensorboard\`）。

部署时把验证集 AP 最高的权重拷到 `pick\models\`：

```powershell
Copy-Item YOLOX_outputs\yolox_s_multiclass\best_ckpt.pth pick\models\best_ckpt.pth
```

识别服务 `pick\app\detect_service.py` 默认就读 `pick\models\best_ckpt.pth`，重新训练后覆盖这个文件即可生效。

### 4.7.6 半自动标注（可选）

100 张图手标很费时间：先用少量人工标注训一个**自举模型**，让它给还没标注的图生成候选框，再人工修。这样只需手工确认，不用从零画框。

```powershell
python pick\training\make_proposals.py
# 想放宽/收紧候选： --conf 0.25（默认 0.3）
```

- 需要 `YOLOX_outputs\bootstrap_16\best_ckpt.pth`：用 **16 张**人工标注图训出的自举模型，**AP@50-95 = 0.894**（历史训练产物，未入 git；没有就先用已标好的图重训一个）
- 只给**还没有 XML 的图**生成候选框，不覆盖已有标注
- 候选框是模型猜的（可能偏松、可能漏），必须在 labelImg 里逐张复查修正

### 4.7.7 分割参数评估（可选）

抓取前要在检测框内分割出物体。四类物体颜色差异大（黑鼠标 / 白插头 / 红螺丝刀 / 黑遥控器），
所以当初用这个脚本挑过阈值；**现在生产代码 `pick\app\detect_service.py` 用的是统一
`color_distance = 12.0`**（实测对四类都稳），按类阈值是当时的实验方向，没有落地。

`pick\training\check_segmentation.py` 用**人工标注框当"真值"**，扫不同的 **Lab 颜色距离阈值**，算分割结果和人工框的 IoU：

```powershell
python pick\training\check_segmentation.py
```

它试阈值 3 / 4 / 5 / 6 / 7 / 8，最后打印每类的最优阈值和对应 IoU。

---

**下一步**：[05-export-onnx.md](05-export-onnx.md) 把模型导出成 ONNX。

← 返回 [README](../README.md)
