import base64
import os
import threading
import time

import cv2
import numpy as np
import pyrealsense2 as rs
import torch
from flask import Flask, Response, jsonify, render_template

# todo 训练产物路径（四类模型）——全部相对本文件，换机器不用改代码
#      pick/app/detect_service.py -> project_root = pick/
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
exp_file = os.path.join(project_root, "training", "yolox_s_multiclass.py")
ckpt_file = os.path.join(project_root, "models", "best_ckpt.pth")

# todo 相机参数
camera_width = 1280
camera_height = 720
camera_fps = 30
stream_width = 960
stream_height = 540

# todo 检测参数
conf_threshold = 0.80        # 低于这个置信度不算检出（0.8 避免把其他物体误识别成目标）
nms_threshold = 0.45
max_object_z_mm = 60.0       # 只抓桌面上的物体：基座系 z 超过这个的是机械臂/高处干扰，直接丢掉
                             # 机械臂升到安全 Z（140mm）后会在相机里，YOLO 会把它误识别成物体

# todo 框内分割参数（形状只按"和桌面颜色差多少"判断，不用深度抠形状）
# 四类物体颜色差别很大（黑鼠标/白插头/红螺丝刀/黑遥控器），用同一套逻辑：
#   框外一圈取桌面颜色 -> 框内颜色距离超过 threshold 的像素算物体
# 深度的用途只有两个：算某点的 3D 坐标、算桌面深度；黑色高光物体的深度不可靠，
# 所以绝不能用"比桌面高"来抠形状（会把物体切掉一半，中心和角度全歪）。
color_distance = 12.0        # Lab 空间颜色距离；实测 12~16 能稳定贴住物体轮廓
min_mask_area_px = 120       # 掩码太小认为不可信
table_percentile = 75        # 取框外一圈深度的 75% 分位当桌面（避开物体边缘的深度飞点）

# todo 锁定参数
lock_confirm_frames = 2      # 候选类别连续出现几帧才锁定（防止把手的误检锁成目标）
lock_lost_grace = 6          # 锁定后连续丢几帧才真正解锁（检测偶尔丢一两帧不能算消失）
yaw_window = 5               # 长边角度平滑窗口（最近几帧取中位数）

# todo 服务参数
server_ip = "0.0.0.0"
server_port = 5002           # 新流水线独立端口，和旧的 5001 不冲突

# todo 每类的长边角度历史（做时间平滑用）
yaw_history = {}

# todo 手眼标定：相机在机器人基座系下的位姿 T_base_cam
#      来源：lebai_calibrate/eye2hand 仓库本次标定结果 calibration/handeye.json
#            （41 组样本，全量复核版：重投影 RMS 0.91px，一致误差 2.46mm，留一 4.63mm）
#      !! 换机器 / 动过相机，必须按该仓库的流程重新标定并把新矩阵贴到这里 !!
#      下面是走点验证后补的基座系平移修正（eye2hand 里叫 T_BASE_CAM_TRIM_MM）
T_base_cam_trim_mm = (5.0, 5.0, 0.0)

T_base_cam = np.array([
    [0.999361, -0.023448, -0.026965, -0.045362],
    [-0.024955, -0.998064, -0.056975, -0.494010],
    [-0.025577, 0.057611, -0.998011, 0.907599],
    [0.000000, 0.000000, 0.000000, 1.000000],
])
T_base_cam[0, 3] += T_base_cam_trim_mm[0] / 1000.0
T_base_cam[1, 3] += T_base_cam_trim_mm[1] / 1000.0
T_base_cam[2, 3] += T_base_cam_trim_mm[2] / 1000.0

# todo 相机曝光（固定值，对齐训练集场景）
# 自动曝光会把画面拉到亮度 ~116，比训练集（100 张平均 32.7）亮 3.5 倍；
# YOLOX 和框内颜色分割都是按暗图调的，太亮会让检测/分割整体变差。
# 实测扫描结果（对齐训练集 亮度32.7 / R/B 0.14 / G/B 0.99）：
#   曝光 120 + 自动白平衡 -> 亮度 33.4，但 R≈0.7、G/B=1.30（色偏不对）
#   曝光 110 + 增益 56 + 白平衡 5400 -> 亮度 32.0、G/B=0.95（最接近）
# 曝光只有 110/120 两档有值（21→43），中间靠增益补。
camera_exposure_us = 110
camera_gain = 56
camera_white_balance = 5400

# todo 相机初始化（彩色 + 深度，深度对齐到彩色）
rs_config = rs.config()
rs_config.enable_stream(rs.stream.color, camera_width, camera_height, rs.format.bgr8, camera_fps)
rs_config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, camera_fps)
pipeline = rs.pipeline()
profile = pipeline.start(rs_config)
align = rs.align(rs.stream.color)
color_intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()

# todo 固定曝光/增益/白平衡（对齐训练集场景）
# 相机设置保存在设备里：自动曝光一旦被关掉、手动曝光拉到 10000，画面会全白（亮度 252/255）。
# 启动时统一设成固定值，保证画面和训练集一致。
color_sensor = profile.get_device().first_color_sensor()
color_sensor.set_option(rs.option.enable_auto_exposure, 0)
color_sensor.set_option(rs.option.enable_auto_white_balance, 0)
color_sensor.set_option(rs.option.exposure, camera_exposure_us)
color_sensor.set_option(rs.option.gain, camera_gain)
color_sensor.set_option(rs.option.white_balance, camera_white_balance)
print(f"相机曝光: 自动曝光={color_sensor.get_option(rs.option.enable_auto_exposure):.0f}"
      f"  曝光={color_sensor.get_option(rs.option.exposure):.0f}us"
      f"  增益={color_sensor.get_option(rs.option.gain):.0f}"
      f"  白平衡={color_sensor.get_option(rs.option.white_balance):.0f}K")

for i in range(25):
    pipeline.wait_for_frames()
print(f"相机启动完成: {color_intrinsics.width}x{color_intrinsics.height}@{camera_fps} "
      f"fx={color_intrinsics.fx:.1f} fy={color_intrinsics.fy:.1f}")

# todo YOLOX 初始化
from yolox.exp import get_exp                  # noqa
from yolox.tools.demo import Predictor         # noqa
from yolox.utils import fuse_model             # noqa

exp = get_exp(exp_file, None)
exp.test_conf = conf_threshold
exp.nmsthre = nms_threshold
class_names = exp.classes_names

model = exp.get_model()
checkpoint = torch.load(ckpt_file, map_location="cpu", weights_only=False)
model.load_state_dict(checkpoint["model"])
model.eval()
model = fuse_model(model)
model = model.to("cuda")
predictor = Predictor(model, exp, cls_names=class_names, trt_file=None, decoder=None,
                      device="gpu", fp16=False, legacy=False)
print(f"YOLOX 就绪: {os.path.basename(ckpt_file)}  类别={class_names}")

# todo 机械臂 + 抓取状态机（同一进程，实时闭环）
import grasp_controller      # noqa: E402
import robot                 # noqa: E402

# todo 全局最新帧
latest_color = None
latest_depth = None
frame_id = 0
frame_lock = threading.Lock()

# todo 全局检测结果 + 锁定状态
latest_objects = []          # 本帧所有检出（带几何）
latest_target = None         # 当前锁定类别里选中的那一个
locked_class = None
last_position = None         # 锁定的目标上次的基座系位置 (x, y) mm
pending_class = None         # 正在确认的候选类别
pending_count = 0
lock_lost_count = 0          # 锁定目标连续丢失的帧数
last_good_target = None      # 最后一次有效的目标（宽限期内用它顶替）
annotated_frame = None       # 画好框的帧（给网页看）
results_lock = threading.Lock()


# todo 采集线程
def capture_loop():
    """一直抓彩色+深度，放到全局变量"""
    global latest_color, latest_depth, frame_id
    while True:
        try:
            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            color = np.asanyarray(color_frame.get_data()).copy()
            depth = np.asanyarray(depth_frame.get_data()).astype(np.float32) * depth_scale
            with frame_lock:
                latest_color = color
                latest_depth = depth
                frame_id += 1
        except Exception as e:
            print(f"采集异常: {e}")
            time.sleep(0.1)


# todo 取最新一帧
def get_latest_frame():
    """返回 (彩色图, 深度图 米, 帧号)"""
    with frame_lock:
        return latest_color, latest_depth, frame_id


# todo 像素 + 深度 -> 相机系 3D（米）
def pixel_to_camera(u, v, depth_m):
    """RealSense 光学系：X 右 / Y 下 / Z 前"""
    x = (u - color_intrinsics.ppx) * depth_m / color_intrinsics.fx
    y = (v - color_intrinsics.ppy) * depth_m / color_intrinsics.fy
    return np.array([x, y, depth_m], dtype=np.float64)


# todo 相机系 -> 基座系（毫米）
def camera_to_base(point_mm):
    """相机系 3D（mm）-> 基座系 3D（mm）"""
    point = np.array([point_mm[0] / 1000.0, point_mm[1] / 1000.0, point_mm[2] / 1000.0, 1.0])
    return (T_base_cam @ point)[:3] * 1000.0


# todo 框内分割：颜色和桌面差得多 且 比桌面高的像素，才算物体
def segment_in_box(color, depth, box):
    """返回 dict(center_px, yaw_deg, long_side_px, short_side_px, depth_m, table_depth_m) 或 None"""
    h, w = color.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 15 or y2 - y1 < 15:
        return None

    crop = color[y1:y2, x1:x2]
    crop_lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    crop_depth = depth[y1:y2, x1:x2]

    # 框外扩一圈，去掉框本身，剩下的像素当中桌面颜色参考
    pad = max(12, int(0.25 * max(x2 - x1, y2 - y1)))
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
    outer = color[cy1:cy2, cx1:cx2]
    outer_lab = cv2.cvtColor(outer, cv2.COLOR_BGR2LAB).astype(np.float32)
    keep = np.ones(outer_lab.shape[:2], bool)
    keep[y1 - cy1:y2 - cy1, x1 - cx1:x2 - cx1] = False
    ring_pixels = outer_lab[keep]
    if ring_pixels.shape[0] < 50:
        return None
    mat_color = np.median(ring_pixels, axis=0)

    # 桌面深度：框外圈 75% 分位（偏远处，避开物体边缘的深度飞点）
    ring_depths = np.concatenate([crop_depth[:12].ravel(), crop_depth[-12:].ravel(),
                                  crop_depth[:, :12].ravel(), crop_depth[:, -12:].ravel()])
    ring_depths = ring_depths[ring_depths > 0]
    if ring_depths.size < 20:
        return None
    table_depth = float(np.percentile(ring_depths, table_percentile))

    # 条件一：颜色和桌面差得多（这是形状的主体）
    distance = np.linalg.norm(crop_lab - mat_color[None, None, :], axis=2)
    color_mask = ((distance > color_distance).astype(np.uint8)) * 255
    # 先补洞：黑色高光物体（遥控器）颜色掩码内部也会有零碎空洞
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    # 条件二：深度不能用来抠形状。
    # 黑色高光表面（遥控器、鼠标）的深度要么缺失(0)、要么直接读到桌面深度，
    # 用它做"比桌面高"的判断必然把物体切掉一半 -> 中心和长边角度全歪。
    # 所以形状只由颜色决定，深度只用来算 3D 坐标。
    mask = color_mask.copy()
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < min_mask_area_px:
        return None

    # 最小外接旋转矩形
    rect = cv2.minAreaRect(contour)
    (rect_cx, rect_cy), _, _ = rect
    box_points = cv2.boxPoints(rect)

    # 用边向量自己算长边角度（不依赖 OpenCV 版本）
    edges = []
    for i in range(4):
        p0, p1 = box_points[i], box_points[(i + 1) % 4]
        edges.append((float(np.linalg.norm(p1 - p0)),
                      float(np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])))))
    edges.sort(key=lambda e: -e[0])
    long_side_px, long_angle = edges[0]
    short_side_px = edges[-1][0]
    while long_angle <= -90:
        long_angle += 180
    while long_angle > 90:
        long_angle -= 180

    # 掩码内有效深度的中位数当物体表面
    object_depths = crop_depth[(mask > 0) & (crop_depth > 0)]
    if object_depths.size == 0:
        return None
    object_depth = float(np.median(object_depths))

    return {
        "center_px": [float(rect_cx + x1), float(rect_cy + y1)],
        "yaw_deg": long_angle,
        "long_side_px": long_side_px,
        "short_side_px": short_side_px,
        "depth_m": object_depth,
        "table_depth_m": table_depth,
        "box_points": (box_points + np.array([x1, y1])).tolist(),
    }


# todo 长边角度的时间平滑
# 长边方向是"线"，-90° 和 +90° 是同一个方向，所以不能直接取平均，要先按参考角折到 ±90 内
def median_angle(angles):
    """角度中位数（处理 ±90° 环绕）"""
    reference = angles[0]
    adjusted = [reference + ((a - reference + 90) % 180) - 90 for a in angles]
    return float(np.median(adjusted))


def smooth_yaw(class_name, raw_angle):
    """返回 (平滑后的角度, 窗口内极差)；极差说明这一类的角度稳不稳定"""
    history = yaw_history.setdefault(class_name, [])
    history.append(raw_angle)
    if len(history) > yaw_window:
        history.pop(0)
    smoothed = median_angle(history)
    while smoothed <= -90:
        smoothed += 180
    while smoothed > 90:
        smoothed -= 180
    # 极差也按参考角折算
    reference = history[0]
    adjusted = [reference + ((a - reference + 90) % 180) - 90 for a in history]
    spread = float(max(adjusted) - min(adjusted))
    return smoothed, spread


# todo YOLOX 推理 + 几何，得到本帧所有物体
def detect_objects(color, depth):
    """返回 [dict(class_name, score, bbox, center_px, yaw_deg, yaw_spread, depth_mm, tvec_mm), ...]"""
    outputs, img_info = predictor.inference(color)
    output = outputs[0] if outputs else None
    if output is None:
        return []

    ratio = img_info["ratio"]
    boxes = output[:, 0:4].cpu().numpy() / ratio
    scores = (output[:, 4] * output[:, 5]).cpu().numpy()
    classes = output[:, 6].cpu().numpy().astype(int)

    objects = []
    for i in range(len(boxes)):
        geometry = segment_in_box(color, depth, boxes[i])
        if geometry is None:
            continue
        cx, cy = geometry["center_px"]
        point = pixel_to_camera(cx, cy, geometry["depth_m"])
        base_point = camera_to_base(point * 1000.0)
        # 只保留桌面高度的物体，把机械臂自己（在安全 Z 或更高处）排除掉
        if base_point[2] > max_object_z_mm:
            continue
        class_name = class_names[int(classes[i])]
        yaw, yaw_spread = smooth_yaw(class_name, geometry["yaw_deg"])
        objects.append({
            "class_name": class_name,
            "score": float(scores[i]),
            "bbox": [float(v) for v in boxes[i]],
            "center_px": [cx, cy],
            "yaw_deg": yaw,
            "yaw_spread": yaw_spread,
            # 角度波动小于 20°才认为 yaw 可信；近正方形物体（插头）会一直不可信
            "yaw_usable": bool(yaw_spread < 20.0),
            "long_side_px": geometry["long_side_px"],
            "short_side_px": geometry["short_side_px"],
            "depth_mm": geometry["depth_m"] * 1000.0,
            "tvec_mm": (point * 1000.0).tolist(),
            "base_xyz_mm": base_point.tolist(),
            "box_points": geometry["box_points"],
        })
    return objects


# todo 锁定逻辑：首次出现的最高置信度类别锁定；该类还在就继续；消失才解锁
def update_lock(objects):
    """更新 locked_class / latest_target，返回当前状态"""
    global locked_class, last_position, pending_class, pending_count
    global lock_lost_count, last_good_target

    by_class = {}
    for obj in objects:
        by_class.setdefault(obj["class_name"], []).append(obj)

    if locked_class is None:
        if not objects:
            pending_class, pending_count = None, 0
            return None

        best = max(objects, key=lambda o: o["score"])
        # 连续 lock_confirm_frames 帧看到同一个类别才锁定，防误检
        if best["class_name"] == pending_class:
            pending_count += 1
        else:
            pending_class = best["class_name"]
            pending_count = 1
        if pending_count >= lock_confirm_frames:
            locked_class = best["class_name"]
            last_position = (best["tvec_mm"][0], best["tvec_mm"][1])
            lock_lost_count = 0
            last_good_target = best
            print(f"  锁定目标类别: {locked_class}")
        return None

    candidates = by_class.get(locked_class, [])
    if not candidates:
        # 检测偶尔会丢一两帧，不能立刻解锁；宽限期用上一次的有效结果顶替
        lock_lost_count += 1
        if lock_lost_count < lock_lost_grace:
            return last_good_target
        print(f"  目标类别 {locked_class} 连续 {lock_lost_count} 帧没看到，解锁重新选")
        locked_class = None
        last_position = None
        pending_class, pending_count = None, 0
        lock_lost_count = 0
        last_good_target = None
        return None

    lock_lost_count = 0
    # 同类有多个时，选离上次已知位置最近的那个
    if last_position is None:
        best = max(candidates, key=lambda o: o["score"])
    else:
        best = min(candidates, key=lambda o: (o["tvec_mm"][0] - last_position[0]) ** 2
                   + (o["tvec_mm"][1] - last_position[1]) ** 2)
    last_position = (best["tvec_mm"][0], best["tvec_mm"][1])
    last_good_target = best
    return best


# todo 把结果画到图上
def draw_result(color, objects, target):
    """画所有检出框 + 当前目标（加粗）"""
    preview = color.copy()
    for obj in objects:
        is_target = target is not None and obj is target
        points = np.array(obj["box_points"], dtype=np.int32)
        color_box = (0, 0, 255) if is_target else (0, 255, 0)
        cv2.polylines(preview, [points], True, color_box, 3 if is_target else 1)
        cx, cy = int(obj["center_px"][0]), int(obj["center_px"][1])
        cv2.drawMarker(preview, (cx, cy), color_box, cv2.MARKER_CROSS, 14, 2)
        text = f"{obj['class_name']} {obj['score']:.2f} yaw={obj['yaw_deg']:.0f}"
        cv2.putText(preview, text, (int(obj["bbox"][0]), int(obj["bbox"][1]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_box, 2)
    if locked_class:
        cv2.putText(preview, f"TARGET: {locked_class}", (16, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    return preview


# todo 后台推理线程：一直跑，更新 latest_objects / latest_target / annotated_frame
def inference_loop():
    """连续推理，不受网页请求影响；顺便每帧推进抓取状态机"""
    global latest_objects, latest_target, annotated_frame
    while True:
        color, depth, current_frame_id = get_latest_frame()
        if color is None:
            time.sleep(0.02)
            continue
        try:
            objects = detect_objects(color, depth)
            target = update_lock(objects)
            # 推进抓取状态机（关掉自动抓取时它自己会直接返回）
            grasp_controller.update(target, T_base_cam, objects)
            preview = draw_result(color, objects, target)
            with results_lock:
                latest_objects = objects
                latest_target = target
                annotated_frame = preview
        except Exception as e:
            # 打完整堆栈，方便定位（只打消息很难查）
            import traceback
            traceback.print_exc()
            time.sleep(0.1)


# todo 图片转 base64
def image_to_base64(image, quality):
    """返回 base64 字符串"""
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return ""
    return base64.b64encode(buffer).decode()


# todo 视频流生成器
def video_stream():
    """一直产出原始 JPEG 帧"""
    while True:
        color, depth, current_frame_id = get_latest_frame()
        if color is None:
            time.sleep(0.05)
            continue
        frame = cv2.resize(color, (stream_width, stream_height))
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
        time.sleep(0.03)


# todo Flask 应用
app = Flask(__name__)


# todo 接口：调试页面
@app.route("/", methods=["GET"])
def page_index():
    """调试页面"""
    return render_template("index.html")


# todo 接口：当前检测结果（网页每 200ms 拉一次）
@app.route("/targets", methods=["GET"])
def api_targets():
    """返回当前锁定的目标 + 所有候选 + 画好框的图"""
    global annotated_frame
    with results_lock:
        objects = list(latest_objects)
        target = latest_target
        preview = annotated_frame

    def target_json(obj):
        if obj is None:
            return None
        return {
            "class_name": obj["class_name"],
            "score": obj["score"],
            "center_px": obj["center_px"],
            "yaw_deg": obj["yaw_deg"],
            "yaw_spread": obj["yaw_spread"],
            "yaw_usable": obj["yaw_usable"],
            "long_side_px": obj["long_side_px"],
            "short_side_px": obj["short_side_px"],
            "depth_mm": obj["depth_mm"],
            "tvec_mm": obj["tvec_mm"],
            "base_xyz_mm": obj["base_xyz_mm"],
        }

    return jsonify({
        "ok": True,
        "locked_class": locked_class,
        "target": target_json(target),
        "objects": [target_json(o) for o in objects],
        "count": len(objects),
        "grasp": grasp_controller.get_status(),
        "image": image_to_base64(preview, 80) if preview is not None else "",
    })


# todo 接口：手动解除锁定（调试用）
@app.route("/unlock", methods=["POST"])
def api_unlock():
    """清掉锁定状态，重新按规则选目标"""
    global locked_class, last_position, pending_class, pending_count
    locked_class = None
    last_position = None
    pending_class = None
    pending_count = 0
    print("  手动解锁")
    return jsonify({"ok": True})


# todo 接口：开启自动抓取
@app.route("/grasp/start", methods=["POST"])
def api_grasp_start():
    """打开自动抓取状态机；已经在跑就拒绝"""
    ok = grasp_controller.start(T_base_cam)
    if not ok:
        return jsonify({"ok": False, "error": "自动抓取已经在运行，别重复点",
                        "grasp": grasp_controller.get_status()}), 409
    return jsonify({"ok": True, "grasp": grasp_controller.get_status()})


# todo 接口：关闭自动抓取
@app.route("/grasp/stop", methods=["POST"])
def api_grasp_stop():
    """关闭自动抓取并停下机械臂"""
    grasp_controller.stop()
    return jsonify({"ok": True, "grasp": grasp_controller.get_status()})


# todo 接口：手动回初始点
@app.route("/home", methods=["POST"])
def api_home():
    """把机械臂送回初始点（阻塞到走完，最多 20 秒）"""
    grasp_controller.stop()
    ok = robot.go_home()
    return jsonify({"ok": bool(ok)})


# todo 接口：复位（急停/卡住后用它恢复）
@app.route("/reset_robot", methods=["POST"])
def api_reset_robot():
    """重新上电使能 + 抬离桌面 + 回初始点 + 张开夹爪"""
    grasp_controller.stop()          # 先停掉自动抓取，免得和复位抢控制权
    ok = grasp_controller.reset_robot()
    return jsonify({"ok": bool(ok), "grasp": grasp_controller.get_status()})


# todo 接口：手动打开夹爪
@app.route("/claw/open", methods=["POST"])
def api_claw_open():
    """张开夹爪"""
    robot.claw_open()
    return jsonify({"ok": True})


# todo 接口：原始视频流
@app.route("/video", methods=["GET"])
def api_video():
    """实时视频流"""
    return Response(video_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


# todo 主流程
def main():
    threading.Thread(target=capture_loop, daemon=True).start()
    time.sleep(0.5)
    threading.Thread(target=inference_loop, daemon=True).start()
    print(f"调试页面: http://127.0.0.1:{server_port}/")
    print(f"目标列表: http://127.0.0.1:{server_port}/targets")
    app.run(host=server_ip, port=server_port, threaded=True)


main()
