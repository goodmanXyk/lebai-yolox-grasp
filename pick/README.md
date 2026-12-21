# pick/ —— 乐白机械臂 YOLOX 抓取流水线

四类物体（mouse / plug / screwdriver / remote）实时检测 → 掩码几何 → 基座系坐标 →
状态机自动抓取 → 放到固定放置位 → 继续抓下一个。

相机（D435）和机械臂（乐白 LM3-L1）跑在**同一个进程**里，通过网页操作。

---

## 1. 目录

```text
pick/
├── app/
│   ├── detect_service.py    识别服务主进程：相机 + YOLOX + 分割 + 锁定 + Flask 网页 + 抓取状态机
│   ├── grasp_controller.py  抓取状态机（安全 Z 高走低降、连续抓取、复位）
│   ├── robot.py             乐白 SDK 封装（非阻塞运动 / 夹爪 / 状态查询）
│   ├── capture_dataset.py   采集数据集（空格存图）
│   └── templates/index.html 调试页面
├── training/
│   ├── yolox_s_multiclass.py  训练配置（类别、超参、数据路径）
│   ├── train.py              训练入口（YOLOX 官方 tools/train.py，逻辑没改）
│   ├── voc_to_coco.py        labelImg 的 VOC XML → COCO json + 划分训练/验证
│   ├── make_proposals.py     半自动标注：用 16 张训的自举模型生成候选框
│   └── check_segmentation.py 用人工框当基准，评估框内颜色分割阈值
├── dataset/
│   ├── JPEGImages/           100 张 1280×720 采集图
│   ├── Annotations/          100 个 VOC XML
│   └── classes.txt           类名（labelImg 用）
├── models/best_ckpt.pth      部署权重（4 类，AP@50 0.979）
└── requirements.txt
```

---

## 2. 跑起来

```powershell
# 在仓库根目录，conda activate yolox
python pick\app\detect_service.py
```

启动时依次做：

1. 启动 D435（彩色 1280×720@30 + 深度 640×480，深度 align 到彩色）；
2. 加载 `pick/models/best_ckpt.pth` + `pick/training/yolox_s_multiclass.py`；
3. 连机械臂（`robot.py` 在 import 时就 connect + 上使能，所以这一步最晚发生）；
4. 起两个后台线程：采集线程、推理线程（推理线程每帧顺便推进抓取状态机）；
5. 起 Flask，端口 **5002**。

浏览器打开 **http://127.0.0.1:5002/**：

| 页面元素 | 作用 |
|---|---|
| 实时画面 | 原始视频流（`/video`） |
| 识别画面 | 框 + 掩码中心 + 长边角度 + `TARGET: 类名` |
| 目标信息 | 类别、置信度、像素坐标、yaw、深度、相机系/基座系坐标 |
| 状态机 | 当前状态、消息、已抓次数 |
| 按钮 | 开始/停止自动抓取、回初始点、**复位**（急停后恢复）、手动开夹爪、解除锁定 |

HTTP 接口：

| 接口 | 说明 |
|---|---|
| `GET /targets` | 当前目标 + 所有候选 + 标注好的图（网页每 200 ms 拉一次） |
| `POST /grasp/start` `POST /grasp/stop` | 自动抓取开关 |
| `POST /unlock` | 清掉锁定状态，重新选目标（调试用） |
| `POST /home` | 回初始点 |
| `POST /reset_robot` | 重新上电使能 + 抬到安全 Z + 回初始点 + 张开夹爪（急停/卡住后用） |
| `POST /claw/open` | 手动张开夹爪 |
| `GET /video` | MJPEG 原始视频流 |

---

## 3. 识别链路

```text
① YOLOX 推理          4 类框（conf 0.35 / nms 0.45）
② 框内颜色分割         取框外一圈的桌面颜色（Lab 中位数），框内颜色距离 > 12 的像素算物体
③ minAreaRect         得到中心点、长边角度、长短边像素
④ 像素 + 深度         中心点取深度中位数 → 相机系 3D（RealSense 光学系）
⑤ T_base_cam          相机系 → 基座系；z > 60 mm 的丢掉（那是机械臂自己）
⑥ 锁定                连续 2 帧同类才锁定；丢失 6 帧才解锁；同类多个选离上次最近的
⑦ 角度平滑            长边角度按 ±90° 环绕取中位数（窗口 5 帧），极差 < 20° 才认为 yaw 可信
```

**为什么用颜色分割而不是只用 YOLO 框**：YOLO 框是轴对齐矩形，物体斜着放时框中心会偏、
也拿不到朝向。框内分割能给出真实中心 + 长边角度，夹爪才能对准。

**为什么形状只由颜色决定、不用深度**：黑色高光物体（遥控器、鼠标）的深度要么缺失、
要么直接读到桌面深度，用「比桌面高」去抠形状会把物体切掉一半。

---

## 4. 抓取状态机

```text
IDLE ──目标静止 0.8 s──> APPROACH ──> DESCEND ──> CLOSE ──> LIFT
   ↑                                                          │
   │                                                          ▼
GO_HOME <──画面里没东西了────────────────────────────── PLACE_MOVE
   ↑                                                （直接直线去放置位）
   └──────────── PLACE_OPEN（张开）──> 还有东西就直接 APPROACH 下一个
```

| 状态 | 动作 |
|---|---|
| `IDLE` | 等目标静止（连续 0.8 s 位移 < 8 mm）才触发，别刚进画面就冲 |
| `APPROACH` | **用 movej** 在安全 Z（140 mm）上飞到目标正上方 |
| `DESCEND` | **用 movel** 垂直下探到抓取高度 |
| `CLOSE` | 闭合夹爪，等 1.0 s |
| `LIFT` | 抬回安全 Z，然后**一条直线**去放置位（放置位 z=201 mm，比安全 Z 还高，不用中转） |
| `PLACE_MOVE` | 到放置位，张开夹爪 |
| `PLACE_OPEN` | 还有目标 → 直接去抓下一个；没有 → `GO_HOME` |

### 安全约定

- **APPROACH 的 XY 平移只在安全 Z 上做**；只有目标正上方才允许垂直下探。
- 启动自动抓取前：如果机械臂在安全 Z 以下，**先垂直抬起来**（直线向上是唯一安全方向），
  再用 movej 回初始点，避免在上次急停留下的怪姿态上直接发运动指令。
- 每个**运动状态**（APPROACH / DESCEND / LIFT / PLACE_MOVE / GO_HOME）有 **20 s 超时**，
  超时就 `stop_move()` + 回 IDLE。
- 只有 `IDLE` / `MOVING` 是正常机器人状态，`ESTOP` / `COLLISION` 直接停自动抓取。
- 一旦进入 `APPROACH`，**从运动到放下（PLACE_MOVE）都不再看识别结果**——机械臂进画面会
  干扰分割，用它的结果反而把位姿算歪。直到 `PLACE_OPEN` 张开夹爪后，才重新看画面决定
  下一个目标；抓空了就回 IDLE 重来。

---

## 5. 可调参数（都在文件顶部）

### `app/detect_service.py`

| 参数 | 默认 | 说明 |
|---|---|---|
| `conf_threshold` / `nms_threshold` | 0.35 / 0.45 | 检测阈值 |
| `max_object_z_mm` | 60 | 基座系 z 超过它的丢掉（排除机械臂自己） |
| `color_distance` | 12.0 | Lab 颜色距离阈值（框内 vs 桌面），12~16 实测稳 |
| `min_mask_area_px` | 120 | 掩码太小认为不可信 |
| `table_percentile` | 75 | 框外一圈深度的分位数当桌面深度 |
| `lock_confirm_frames` / `lock_lost_grace` | 2 / 6 | 锁定确认帧数 / 解锁宽限帧数 |
| `yaw_window` | 5 | 长边角度平滑窗口 |
| `server_port` | 5002 | 网页端口 |
| `T_base_cam` / `T_base_cam_trim_mm` | 见文件 | 手眼矩阵 + 现场修正（来自 eye2hand 仓库） |

### `app/grasp_controller.py`

| 参数 | 默认 | 说明 |
|---|---|---|
| `safe_z_mm` | 140 | 安全 Z（基座系） |
| `class_grasp_offset_mm` | remote 5 / screwdriver 10 / plug 5 | 每类抓取高度微调（指尖别顶桌面） |
| `home_pose` | (-120.6, -312.8, 551.7) mm | 初始点（示教记录，换现场要改） |
| `place_pose` | (-695.4, -17.9, 201.0) mm | 放置点（示教记录，换现场要改） |
| `settle_hold_s` / `settle_tolerance_mm` | 0.8 / 8.0 | 认为「目标静止」的时长 / 位移 |
| `claw_settle_s` | 1.0 | 夹爪动作等待（实测行程 0.9~1.0 s） |
| `dry_run` | `False` | **设 True 只打日志不动机械臂**，首次联调先开这个 |

### `app/robot.py`

| 参数 | 默认 | 说明 |
|---|---|---|
| `robot_ip` | `192.168.10.89` | 可用环境变量 `LEBAI_ROBOT_IP` 覆盖 |
| `move_a` / `move_v` | 2.0 / 2.0 | 加速度/速度系数 |
| `claw_force` | 50 | 夹爪力度（0~100） |
| `claw_open_amplitude` / `claw_close_amplitude` | 100 / 0 | 开合幅度 |

> `home_pose` / `place_pose` 是**现场示教值**，换一台机器人或换工位必须重新示教。

> **TCP 长度不在代码里写死。** 抓取位姿全部是 TCP 坐标，`robot.get_tcp()` 直接读机器人
> 的 `get_kin_data()["actual_tcp_pose"]`，由机器人按自己配置的 TCP（本机实测法兰→指尖
> **174 mm**、沿 Z、无旋转）换算到法兰。所以换夹爪 / 改 TCP 只改机器人配置，代码一行不用动；
> 旧文档里的 200 mm 是旧配置，不要再按它算。

---

## 6. 数据集与训练

```powershell
# 1) 采集（空格存图，q 退出）→ pick/dataset/JPEGImages
python pick\app\capture_dataset.py

# 2) 标注（labelImg，PascalVOC 格式，类别见 pick/dataset/classes.txt）
labelImg pick\dataset\JPEGImages pick\dataset\classes.txt pick\dataset\Annotations

# 3) 转 COCO + 划分（默认 8:2，固定种子可复现）→ pick/dataset/coco/
python pick\training\voc_to_coco.py

# 4) 训练（仓库根目录，产物在 YOLOX_outputs/yolox_s_multiclass/）
python pick\training\train.py -f pick\training\yolox_s_multiclass.py ^
  -d 1 -b 8 --fp16 -c yolox\pretrained\yolox_s.pth

# 5) 部署：把 best_ckpt.pth 拷到 models/
copy YOLOX_outputs\yolox_s_multiclass\best_ckpt.pth pick\models\best_ckpt.pth
```

**类别顺序的坑**：`voc_to_coco.py` 按**字母序**生成类别 id；`yolox_s_multiclass.py` 里
`classes_names` 必须按同样的字母序写：

```python
self.classes_names = ("mouse", "plug", "remote", "screwdriver")   # 字母序！
```

顺序写错不会报错，但检测框会标错类、抓取参数（每类高度微调）也会用错。

半自动标注：先手工标 16 张 → 训一个自举模型（`--expn bootstrap_16`）→
`python pick\training\make_proposals.py` 给未标注的图生成候选框 → labelImg 里复查修正。
这是 100 张数据能在一天内标完的原因。

---

## 7. 调试顺序（第一次跑建议照这个来）

1. **只开识别**：`detect_service.py` 起来后先看网页画面和 `/targets`，确认四类都能检出、
   中心点和角度画得对（不动机械臂）。
2. **开 dry_run**：把 `grasp_controller.dry_run = True`，点「开始自动抓取」，
   看日志里的目标位姿和运动计划对不对（机械臂不动）。
3. **空抓**：`dry_run = False`，但把 `class_grasp_offset_mm` 调高、`place_pose` 设近一点，
   确认能走到目标上方再下探。
4. **真抓**：恢复参数，放一个物体，点开始；成功后再放多个。

出问题先看控制台日志（状态机每一步都有 `[抓取] ...` 打印），再看网页上的状态机状态。

---

## 8. 已知限制

- 只抓**桌面上、静止的、单层摆放**的物体；堆叠/遮挡没处理。
- 类别固定 4 类；换物体要重新采集 + 标注 + 训练。
- 近正方形物体（插头）的 yaw 不可信（`yaw_usable = false`），抓取时保持当前朝向。
- 抓取精度主要取决于手眼标定（±2 mm 量级），**不是**检测框的精度。
- 视觉伺服（IBVS）不在本仓库：按计划单独立项。
