#!/usr/bin/env python
# -*- coding:utf-8 -*-
r"""
make_proposals.py -- 用自举模型给还没标注的图片生成候选框（VOC XML），供人工复查

背景：只用手工标好的 16 张训了一个临时模型（bootstrap_16），它能认出这四类物体，
      但框可能偏松、可能漏。所以它生成的 XML 只是"候选"，必须在 labelImg 里复查修正。

不覆盖已有的 XML（只给还没有标注的图生成）。

用法（在本仓库根目录下）:
    python pick\training\make_proposals.py
    python pick\training\make_proposals.py --conf 0.25
"""

import argparse
import os
import xml.etree.ElementTree as ET

import cv2
import torch

from yolox.exp import get_exp
from yolox.tools.demo import Predictor
from yolox.utils import fuse_model

# todo 路径（全部相对本文件：training/ -> pick/ -> 仓库根）
PICK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(PICK)
EXP_FILE = os.path.join(PICK, "training", "yolox_s_multiclass.py")
# 自举模型是训练产物，放在仓库根的 YOLOX_outputs/ 下（不入 git）
CKPT_FILE = os.path.join(REPO, "YOLOX_outputs", "bootstrap_16", "best_ckpt.pth")
IMAGE_DIR = os.path.join(PICK, "dataset", "JPEGImages")
ANNO_DIR = os.path.join(PICK, "dataset", "Annotations")


def write_voc(xml_path, image_name, width, height, objects):
    """写一个和 labelImg 格式一致的 VOC XML"""
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = "JPEGImages"
    ET.SubElement(root, "filename").text = image_name
    ET.SubElement(root, "path").text = os.path.join(IMAGE_DIR, image_name)
    source = ET.SubElement(root, "source")
    ET.SubElement(source, "database").text = "Unknown"
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    ET.SubElement(size, "depth").text = "3"
    ET.SubElement(root, "segmented").text = "0"

    for name, x1, y1, x2, y2, score in objects:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = name
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"
        box = ET.SubElement(obj, "bndbox")
        ET.SubElement(box, "xmin").text = str(max(0, int(round(x1))))
        ET.SubElement(box, "ymin").text = str(max(0, int(round(y1))))
        ET.SubElement(box, "xmax").text = str(min(width, int(round(x2))))
        ET.SubElement(box, "ymax").text = str(min(height, int(round(y2))))
        # 候选框的置信度写在 score 里，复查时可以看出来（labelImg 不显示，但可用脚本查）
        ET.SubElement(obj, "score").text = "%.3f" % score

    ET.ElementTree(root).write(xml_path, encoding="utf-8", xml_declaration=True)


def main():
    parser = argparse.ArgumentParser("生成候选标注")
    parser.add_argument("--conf", type=float, default=0.3, help="置信度阈值")
    args = parser.parse_args()

    exp = get_exp(EXP_FILE, None)
    exp.test_conf = args.conf
    model = exp.get_model()
    checkpoint = torch.load(CKPT_FILE, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    model = fuse_model(model).cuda()
    predictor = Predictor(model, exp, cls_names=exp.classes_names, trt_file=None, decoder=None,
                          device="gpu", fp16=False, legacy=False)
    print(f"模型: {os.path.basename(CKPT_FILE)}  类别: {exp.classes_names}  置信度阈值: {args.conf}")

    images = sorted(f for f in os.listdir(IMAGE_DIR) if f.endswith(".jpg"))
    pending = [f for f in images if not os.path.isfile(
        os.path.join(ANNO_DIR, f.replace(".jpg", ".xml")))]
    print(f"图片 {len(images)} 张，已有标注 {len(images) - len(pending)} 张，待生成 {len(pending)} 张")

    stats = {}
    count_hist = {}
    for i, image_name in enumerate(pending, start=1):
        image_path = os.path.join(IMAGE_DIR, image_name)
        image = cv2.imread(image_path)
        height, width = image.shape[:2]

        outputs, img_info = predictor.inference(image)
        output = outputs[0] if outputs else None

        objects = []
        if output is not None:
            output = output.cpu().numpy()
            output[:, :4] /= img_info["ratio"]           # 还原到原图坐标
            for row in output:
                x1, y1, x2, y2 = row[0:4]
                score = float(row[4] * row[5])
                class_name = exp.classes_names[int(row[6])]
                objects.append((class_name, x1, y1, x2, y2, score))
                stats[class_name] = stats.get(class_name, 0) + 1

        # 按类别排序，写进 XML
        objects.sort(key=lambda o: (o[0], -o[5]))
        write_voc(os.path.join(ANNO_DIR, image_name.replace(".jpg", ".xml")),
                  image_name, width, height, objects)

        count_hist[len(objects)] = count_hist.get(len(objects), 0) + 1
        if i % 20 == 0 or i == len(pending):
            print(f"  已生成 {i}/{len(pending)}")

    print()
    print("=== 生成结果 ===")
    print(f"  处理图片: {len(pending)} 张")
    print(f"  候选框总数: {sum(stats.values())}")
    print(f"  每类: {stats}")
    print(f"  每张图候选框数分布: {dict(sorted(count_hist.items()))}")
    print()
    print("注意: 这是模型猜的框，必须在 labelImg 里复查。")
    print("      每张图应该是 4 个物体；数量不对或框不对的需要手工修正。")


if __name__ == "__main__":
    main()
