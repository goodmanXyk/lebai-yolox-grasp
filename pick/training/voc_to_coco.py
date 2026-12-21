#!/usr/bin/env python
# -*- coding:utf-8 -*-
r"""
voc_to_coco.py -- 把 labelImg 标注的 VOC XML 转成 YOLOX 训练用的 COCO 格式

路径全部相对本文件（pick/training/ -> pick/dataset），换机器不用改。

输入:
    pick/dataset/JPEGImages/*.jpg
    pick/dataset/Annotations/*.xml

输出:
    pick/dataset/coco/annotations/instances_train2017.json
    pick/dataset/coco/annotations/instances_val2017.json
    pick/dataset/coco/train2017/
    pick/dataset/coco/val2017/

用法（在本仓库根目录下）:
    python pick\training\voc_to_coco.py
    python pick\training\voc_to_coco.py --val-ratio 0.2 --seed 0
"""

import argparse
import json
import os
import random
import shutil
import xml.etree.ElementTree as ET

# todo 数据集根目录（相对本文件）
DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset")


def parse_xml(xml_path):
    """解析一个 VOC XML，返回 (宽, 高, [(类名, x1, y1, x2, y2), ...])"""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)

    objects = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        box = obj.find("bndbox")
        x1 = float(box.find("xmin").text)
        y1 = float(box.find("ymin").text)
        x2 = float(box.find("xmax").text)
        y2 = float(box.find("ymax").text)
        if x2 <= x1 or y2 <= y1:
            continue
        objects.append((name, x1, y1, x2, y2))
    return width, height, objects


def main():
    parser = argparse.ArgumentParser("VOC -> COCO（多类别）")
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    args = parser.parse_args()

    image_dir = os.path.join(args.data_root, "JPEGImages")
    anno_dir = os.path.join(args.data_root, "Annotations")
    coco_root = os.path.join(args.data_root, "coco")
    os.makedirs(os.path.join(coco_root, "annotations"), exist_ok=True)

    xml_files = sorted(f for f in os.listdir(anno_dir) if f.endswith(".xml"))
    if not xml_files:
        print(f"没有找到标注文件: {anno_dir}")
        return 1
    print(f"找到 {len(xml_files)} 个标注文件")

    # ---- 1) 扫一遍，收集类别名
    class_names = set()
    records = []
    for xml_file in xml_files:
        width, height, objects = parse_xml(os.path.join(anno_dir, xml_file))
        image_name = xml_file.replace(".xml", ".jpg")
        if not os.path.isfile(os.path.join(image_dir, image_name)):
            print(f"  跳过（找不到图）: {xml_file}")
            continue
        if not objects:
            print(f"  跳过（没有框）: {xml_file}")
            continue
        for obj in objects:
            class_names.add(obj[0])
        records.append((image_name, width, height, objects))

    if not records:
        print("没有有效样本")
        return 1
    class_names = sorted(class_names)
    print(f"类别: {class_names}（共 {len(class_names)} 类）")
    category_id = {name: index for index, name in enumerate(class_names)}

    # ---- 2) 划分训练/验证集（固定种子）
    random.seed(args.seed)
    random.shuffle(records)
    val_count = max(1, int(len(records) * args.val_ratio))
    splits = {"val": records[:val_count], "train": records[val_count:]}
    print(f"训练 {len(splits['train'])} 张 / 验证 {len(splits['val'])} 张")

    # ---- 3) 拷图片 + 生成 COCO json
    for split_name, split_records in splits.items():
        target_dir = os.path.join(coco_root, split_name + "2017")
        os.makedirs(target_dir, exist_ok=True)
        for old in os.listdir(target_dir):
            os.remove(os.path.join(target_dir, old))

        coco = {"images": [], "annotations": [], "categories": []}
        for name in class_names:
            coco["categories"].append({"id": category_id[name] + 1,
                                       "name": name, "supercategory": "object"})

        annotation_id = 1
        for image_id, (image_name, width, height, objects) in enumerate(split_records, start=1):
            coco["images"].append({"id": image_id, "file_name": image_name,
                                   "width": width, "height": height})
            shutil.copy(os.path.join(image_dir, image_name),
                        os.path.join(target_dir, image_name))
            for name, x1, y1, x2, y2 in objects:
                box_w = x2 - x1
                box_h = y2 - y1
                coco["annotations"].append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": category_id[name] + 1,
                    "bbox": [x1, y1, box_w, box_h],
                    "area": box_w * box_h,
                    "iscrowd": 0,
                })
                annotation_id += 1

        json_path = os.path.join(coco_root, "annotations", f"instances_{split_name}2017.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(coco, f, ensure_ascii=False)
        print(f"  {split_name}: {len(coco['images'])} 张图, "
              f"{len(coco['annotations'])} 个框 -> {json_path}")

    print(f"\n完成。类别数 = {len(class_names)}，记得同步 pick\\training\\yolox_s_multiclass.py 里的")
    print(f"  num_classes = {len(class_names)}")
    print(f"  classes_names = {tuple(class_names)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
