import json
import os
import time

import cv2
import numpy as np
import pyrealsense2 as rs

# todo 保存目录：pick/dataset/JPEGImages（相对本文件，换机器不用改）
save_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "dataset", "JPEGImages")
filename_prefix = "scene"       # 文件名前缀，例：scene_0001.jpg
params_file = os.path.join(os.path.dirname(save_dir), "capture_params.json")  # 相机参数记录

# todo 相机参数（和推理服务 detect_service.py 保持一致，保证训练/推理的成像条件不变）
camera_width = 1280
camera_height = 720
camera_fps = 30
# 训练集成像是暗画面（平均亮度约 33）。之前相机自动曝光被关、手动曝光拉到 10000，
# 画面全白（252/255），调了很久才找回来。采集时固定成同一套参数，并把实际值记到
# capture_params.json，以后复现/排查直接看这个文件，不要再靠试。
camera_exposure_us = 110
camera_gain = 56
camera_white_balance = 5400

# todo 窗口
window_name = "capture 4-class dataset"

# todo 相机初始化
rs_config = rs.config()
rs_config.enable_stream(rs.stream.color, camera_width, camera_height, rs.format.bgr8, camera_fps)
pipeline = rs.pipeline()
profile = pipeline.start(rs_config)

# todo 固定相机参数（关自动曝光/自动白平衡，写成和推理服务一致的值）
color_sensor = profile.get_device().first_color_sensor()
color_sensor.set_option(rs.option.enable_auto_exposure, 0)
color_sensor.set_option(rs.option.enable_auto_white_balance, 0)
color_sensor.set_option(rs.option.exposure, camera_exposure_us)
color_sensor.set_option(rs.option.gain, camera_gain)
color_sensor.set_option(rs.option.white_balance, camera_white_balance)
# 实际生效的值（硬件会把曝光量化到附近档位，以读回来的为准）
actual_exposure = color_sensor.get_option(rs.option.exposure)
actual_gain = color_sensor.get_option(rs.option.gain)
actual_white_balance = color_sensor.get_option(rs.option.white_balance)
actual_auto_exposure = color_sensor.get_option(rs.option.enable_auto_exposure)
actual_auto_white_balance = color_sensor.get_option(rs.option.enable_auto_white_balance)

for i in range(25):
    pipeline.wait_for_frames()
print(f"相机启动: {camera_width}x{camera_height}@{camera_fps}")
print(f"相机参数: 曝光={actual_exposure:.0f}us 增益={actual_gain:.0f} 白平衡={actual_white_balance:.0f}K "
      f"自动曝光={actual_auto_exposure:.0f} 自动白平衡={actual_auto_white_balance:.0f}")
print(f"保存目录: {save_dir}")
os.makedirs(save_dir, exist_ok=True)


# todo 找下一个可用的文件序号（避免覆盖以前的图）
def next_index():
    """看目录里已有的最大序号，从它往后继续编号"""
    existing = [name for name in os.listdir(save_dir) if name.endswith(".jpg")]
    if not existing:
        return 1
    indexes = []
    for name in existing:
        digits = name.rsplit("_", 1)[-1].replace(".jpg", "")
        if digits.isdigit():
            indexes.append(int(digits))
    return max(indexes) + 1 if indexes else len(existing) + 1


# todo 把一帧存成 jpg
def save_frame(color, index):
    """返回保存的文件名"""
    filename = f"{filename_prefix}_{index:04d}.jpg"
    cv2.imwrite(os.path.join(save_dir, filename), color)
    return filename


# todo 把当前相机参数写进 json（和采集到的图片一起留档）
def save_camera_params(color, images):
    """记录相机参数 + 本次采集的图片名 + 画面亮度"""
    data = {
        "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "camera": {"width": camera_width, "height": camera_height, "fps": camera_fps},
        "exposure_us": actual_exposure,
        "gain": actual_gain,
        "white_balance_k": actual_white_balance,
        "auto_exposure": actual_auto_exposure,
        "auto_white_balance": actual_auto_white_balance,
        "mean_brightness": round(float(color.mean()), 1),
        "images": images,
    }
    with open(params_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data


# todo 主流程：开窗显示，空格存图，q 退出
def main():
    index = next_index()
    saved = 0
    saved_images = []
    print(f"从序号 {index:04d} 开始编号")
    print("空格键 = 保存一张    q / ESC = 退出")

    while True:
        frames = pipeline.wait_for_frames()
        color = np.asanyarray(frames.get_color_frame().get_data()).copy()

        # 显示层加提示文字（存的是原始图，不带字）
        display = color.copy()
        cv2.putText(display, f"saved: {saved}", (16, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(display, f"next: {filename_prefix}_{index:04d}.jpg", (16, 76),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display, f"exp={actual_exposure:.0f} gain={actual_gain:.0f} wb={actual_white_balance:.0f}K",
                    (16, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(display, "SPACE = save    Q = quit", (16, display.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(window_name, display)

        key = cv2.waitKey(1) & 0xFF
        if key == 32:                        # 空格
            filename = save_frame(color, index)
            saved_images.append(filename)
            print(f"  已保存 {filename}  (第 {saved + 1} 张)")
            saved += 1
            index += 1
            time.sleep(0.1)                  # 防止按一下存好几张
        elif key in (ord("q"), 27):          # q 或 ESC
            break

    # 退出时把相机参数和本次采集的图片名一起写下来
    last_color = np.asanyarray(pipeline.wait_for_frames().get_color_frame().get_data()).copy()
    data = save_camera_params(last_color, saved_images)
    pipeline.stop()
    cv2.destroyAllWindows()
    print(f"\n采集结束：本次存了 {saved} 张，目录共 {len(os.listdir(save_dir))} 个文件")
    print(f"相机参数已记录到: {params_file}")
    print(f"  曝光={data['exposure_us']:.0f}us 增益={data['gain']:.0f} "
          f"白平衡={data['white_balance_k']:.0f}K 画面亮度={data['mean_brightness']}")


# todo 主流程入口
main()
