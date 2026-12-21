# 检测模型商用选型：YOLO 的协议问题与可用平替

> 结论先行：**不是"YOLO 算法"不能商用，是 Ultralytics 那一套（`ultralytics` 包 + 官方 `.pt` 权重）默认 AGPL-3.0。**
> 要闭源卖设备，只有三条路：买授权、换协议干净的实现、换架构。本文给出可落地的清单和本项目（LM3-L1 + D435 眼在手外）的建议。

---

## 1. 先把法律边界说清楚

| 说法 | 是否成立 | 说明 |
|---|---|---|
| "YOLO 算法不能商用" | ❌ 不准确 | 算法/论文/架构思想本身不受版权保护，任何人都可以实现 YOLO 结构 |
| "Ultralytics 的代码 + 官方权重不能闭源商用" | ✅ 成立 | AGPL-3.0；从它的权重微调出来的模型，Ultralytics 也视为受 AGPL 覆盖 |
| "内部自用、不发版就没事" | ✅ 基本成立 | AGPL 的强义务在**分发**（卖设备、交付软件）和**对外提供网络服务**时触发 |
| "换一个 YOLO 分支就行" | ❌ 多半不行 | v6/v7/v9 是 GPL-3.0，v5/v8/v10/v11/v12 是 AGPL-3.0，换完义务一样 |

AGPL 的杀伤力在于：卖出去的那台设备里，只要含有 AGPL 代码，整个衍生作品（上位机、后端、甚至部分固件）都要按 AGPL 开源。对硬件产品这是不可接受的，所以行业里普遍选择"绕开"或"买授权"。

> 本节是工程视角的常识性梳理，不构成法律意见；正式量产前让法务复核一遍条款。

---

## 2. 平替路线 A：同架构、换实现（迁移成本最低）

都是"YOLO 式单阶段检测器"，接口、后处理、部署方式几乎一样，只是代码和权重换成 Apache-2.0。

| 候选 | 协议 | 规模档位 | 优点 | 缺点 |
|---|---|---|---|---|
| **YOLOX** | Apache-2.0 | nano/tiny/s/m/l/x | 最像 YOLO 的使用习惯，ONNX/TensorRT 资料多 | 2022 年后基本停更，新 torch/CUDA 要自己适配 |
| **PP-YOLOE+ / PicoDet** | Apache-2.0 | 超轻量 → x | 工业部署链最全（量化、蒸馏、裁剪文档齐全），中文资料多 | 绑 Paddle 生态，团队要学一套新 API |
| **RTMDet / RTMDet-Ins** | Apache-2.0 | t/s/m/l/x | MMDetection 系，检测+实例分割都有，MMDeploy 直出 TensorRT | 配置体系偏重，小团队上手略陡 |
| **NanoDet-Plus** | Apache-2.0 | 超轻量（<1 MB） | 极低算力也能跑，适合 ARM/嵌入式 | 精度上限低，只适合简单场景 |

**不能选的"YOLO 平替"**：YOLOv6（GPL-3.0）、YOLOv7（GPL-3.0）、YOLOv9（GPL-3.0）、YOLOv10（AGPL-3.0）、YOLOv5/v8/v11/v12/v26（AGPL-3.0）、YOLO-NAS（代码 Apache 但官方权重另有非商用条款）。

---

## 3. 平替路线 B：换架构（DETR 系，全 Apache-2.0）

端到端、无 NMS，输出直接是框集合，部署反而更简单。

| 候选 | 协议 | 特点 | 适用 |
|---|---|---|---|
| **RT-DETR / RT-DETRv2** | Apache-2.0 | 百度，实时性对标 YOLO，R18~R101 多档 | 想要"YOLO 级速度 + 干净输出" |
| **D-FINE** | Apache-2.0 | 2024，同规模精度/速度普遍优于 YOLO，代码轻 | 首选通用替代 |
| **DEIM** | Apache-2.0 | 匹配策略改进，收敛快、少 epoch | 数据少、要快速迭代 |
| **RF-DETR** | Apache-2.0 | Roboflow 出品，检测+分割，工程化好 | 要分割/要现成训练脚本 |
| DETR / Deformable-DETR / LW-DETR | Apache-2.0 | 基线/研究向 | 参考实现 |

**代价**：训练 epoch 更多、调参更敏感；`grid_sample` / deformable attention 在 TensorRT 里需要插件或换导出方式，INT8 量化比 CNN 检测器麻烦。

---

## 4. 平替路线 C：根本不用检测模型（工业上最稳）

固定 SKU 的产线，学出来的检测器往往不如几何方法稳：

- **2D**：模板匹配 / 形状匹配 / Blob / 边缘 —— OpenCV（Apache-2.0）够用；要求更高用 Halcon、Cognex VisionPro（商业授权，量产里是正常成本项）
- **3D**：点云配准（Open3D，MIT）、ICP、PPF 表面匹配（Halcon Surface Matching）
- **标记物**：ArUco / AprilTag + PnP —— license 最干净，角点级精度高于检测框；本项目规划中的视觉伺服阶段用它

---

## 5. 买授权（商业选项，别忽略）

Ultralytics Enterprise License 按年/按规模报价，覆盖官方权重与闭源分发。量不大时，**买授权的总成本常常低于一次模型迁移 + 重新调参 + 重新验证**。建议至少询一次价，把报价当作"自研迁移成本"的基准线。

---

## 6. 本项目的现状与建议

**现状（已落地）**：`pick/` 走的就是 YOLOX-S 微调这条路——4 类物体（mouse / plug /
screwdriver / remote），Apache-2.0 代码 + 自己训的权重，`ultralytics` 一行都没用。
协议风险在选型阶段就已经解决掉了。

| 阶段 | 做法 | 理由 |
|---|---|---|
| 现在（固定 4 类工件） | **YOLOX-S 微调 + 框内颜色分割**（本仓库 `pick/`） | Apache-2.0；小数据能训（100 张图 AP@50 0.979）；中心/朝向由分割给，不依赖框精度 |
| 固定 SKU、不要学习模型 | 模板匹配 / 形状匹配（OpenCV，Apache-2.0） | 单件、稳定光照下比检测器更稳、更好解释 |
| 面向客户的多 SKU | RTMDet-s / D-FINE-S；要分割用 RTMDet-Ins / RF-DETR-seg | Apache-2.0，精度与 YOLO 同档，MMDetection 生态 |
| 训练栈 | MMDetection / MMYOLO / PaddleDetection | 都是 Apache-2.0，且**不要** `import ultralytics` |
| 视觉伺服阶段（暂缓） | ArUco / AprilTag + PnP 定位被操作物 | 位姿精度高一个量级；`eye2hand` 仓库的标定结果可直接用 |

**合规红线三条**：

1. 不从 Ultralytics 的 `.pt` 初始化（那些权重本身受 AGPL 覆盖），用 COCO 上 Apache 协议的 checkpoint 或从头训
2. 数据集、标注、训练脚本留存版本记录，作为自有 IP 证据
3. 交付前扫一遍依赖与镜像：`pip list | findstr ultralytics`、模型文件来源、Dockerfile

---

## 7. 换模型时的验证成本（参考）

如果以后要把 YOLOX 换成别的 Apache-2.0 检测器，按这个顺序验证，别只看 COCO 榜单：

| 步 | 动作 | 验收 |
|---|---|---|
| 1 | 用现有 `pick/dataset/`（100 张 / 4 类 / 389 框）先训一版 | 能出权重、能跑通训练 |
| 2 | 同一批验证集比 AP@50-95、小目标召回 | 差距 < 2 mAP 可接受 |
| 3 | 导出 ONNX → 实测单帧延迟（本机 yolox_s 约 7.6 ms，fuse 后 6.2 ms） | 端到端 < 30 ms |
| 4 | 接进 `pick/app/detect_service.py` 各跑 30 次抓取 | 成功率不低于基线 |

**判断标准**：看**自有数据集 + 实际抓取成功率**，不看 COCO 榜单。

---

> 配套的检测/分割开源方案协议对比表（机器可读）：[det-seg-oss-commercial.csv](det-seg-oss-commercial.csv)
