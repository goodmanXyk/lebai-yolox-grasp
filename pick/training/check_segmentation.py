#!/usr/bin/env python
# -*- coding:utf-8 -*-
r"""
check_segmentation.py -- 用人工标注框当"真值"，评估框内分割算法的质量

目的：四类物体颜色差异极大（黑鼠标 / 白插头 / 红螺丝刀 / 黑遥控器），
      不能共用一个亮度阈值。这里试多种"与桌面颜色差异"的阈值，
      看分割出来的形状和人工框重合度（IoU），给每一类挑一组参数。

用法（在本仓库根目录下）:
    python pick\training\check_segmentation.py
"""

import glob
import os
import xml.etree.ElementTree as ET

import cv2
import numpy as np

# 路径相对本文件（training/ -> pick/）
PICK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_DIR = os.path.join(PICK, "dataset", "JPEGImages")
ANNO_DIR = os.path.join(PICK, "dataset", "Annotations")

# 要试的颜色差异阈值（Lab 空间距离）
THRESHOLDS = [3, 4, 5, 6, 7, 8]


def read_boxes(xml_path):
    """读人工标注框，返回 [(类名, x1, y1, x2, y2), ...]"""
    root = ET.parse(xml_path).getroot()
    out = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        box = obj.find("bndbox")
        out.append((name,
                    float(box.find("xmin").text), float(box.find("ymin").text),
                    float(box.find("xmax").text), float(box.find("ymax").text)))
    return out


def segment_in_box(image, box, threshold):
    """框内按"与桌面颜色的差异"分割，返回掩码框 (x1,y1,x2,y2) 或 None"""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 15 or y2 - y1 < 15:
        return None

    crop = image[y1:y2, x1:x2]
    crop_lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)

    # 框外一圈当桌面颜色参考（用一整个扩大的区域，避免框太紧拿不到背景）
    pad = max(12, int(0.25 * max(x2 - x1, y2 - y1)))
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
    outer = image[cy1:cy2, cx1:cx2]
    outer_lab = cv2.cvtColor(outer, cv2.COLOR_BGR2LAB).astype(np.float32)

    # 外圈里排除掉框本身，剩下的当桌面
    mask_outer = np.ones(outer_lab.shape[:2], bool)
    mask_outer[y1 - cy1:y2 - cy1, x1 - cx1:x2 - cx1] = False
    pixels = outer_lab[mask_outer]
    if pixels.shape[0] < 50:
        return None
    mat_color = np.median(pixels, axis=0)

    # 框内每个像素和桌面颜色的距离
    distance = np.linalg.norm(crop_lab - mat_color[None, None, :], axis=2)
    mask = (distance > threshold).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 150:
        return None
    bx, by, bw, bh = cv2.boundingRect(contour)
    return (bx + x1, by + y1, bx + bw + x1, by + bh + y1)


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def main():
    xmls = sorted(glob.glob(os.path.join(ANNO_DIR, "*.xml")))
    print(f"用 {len(xmls)} 张人工标注做评估\n")

    # results[threshold][class] = [iou, ...]
    results = {t: {} for t in THRESHOLDS}
    for xml_path in xmls:
        image_path = os.path.join(IMAGE_DIR, os.path.basename(xml_path).replace(".xml", ".jpg"))
        image = cv2.imread(image_path)
        if image is None:
            continue
        for name, x1, y1, x2, y2 in read_boxes(xml_path):
            gt = (x1, y1, x2, y2)
            for t in THRESHOLDS:
                seg = segment_in_box(image, gt, t)
                score = iou(seg, gt) if seg else 0.0
                results[t].setdefault(name, []).append(score)

    classes = ["mouse", "plug", "screwdriver", "remote"]
    print("%-6s" % "阈值", end="")
    for c in classes:
        print("%-14s" % c, end="")
    print("%-10s" % "平均")
    print("-" * 76)

    best = {}
    for t in THRESHOLDS:
        row = []
        for c in classes:
            values = results[t].get(c, [])
            row.append(float(np.mean(values)) if values else 0.0)
        print("%-6d" % t, end="")
        for v in row:
            print("%-14.3f" % v, end="")
        print("%-10.3f" % float(np.mean(row)))
        for c, v in zip(classes, row):
            if c not in best or v > best[c][1]:
                best[c] = (t, v)

    print()
    print("=== 每类最优阈值 ===")
    for c in classes:
        t, v = best[c]
        print(f"  {c:<12} 阈值 {t}   IoU {v:.3f}")


if __name__ == "__main__":
    main()
