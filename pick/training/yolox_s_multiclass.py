#!/usr/bin/env python3
# -*- coding:utf-8 -*-
r"""
yolox_s_multiclass.py -- 多类别（4 类）训练配置

数据集:
    pick/dataset/
        ├── JPEGImages\        采集的混合场景图
        ├── Annotations\       labelImg 标注的 VOC XML
        └── coco\              由 pick/training/voc_to_coco.py 生成
            ├── annotations\   instances_train2017.json / instances_val2017.json
            ├── train2017\
            └── val2017\

类别: mouse / plug / screwdriver / remote

用法（在本仓库根目录下，conda activate yolox）:
    python pick\training\train.py -f pick\training\yolox_s_multiclass.py ^
        -d 1 -b 8 --fp16 -c yolox\pretrained\yolox_s.pth
"""

import os

from yolox.exp import Exp as MyExp


class Exp(MyExp):
    def __init__(self):
        super(Exp, self).__init__()
        # yolox_s 的网络宽度/深度（别改）
        self.depth = 0.33
        self.width = 0.50
        self.exp_name = "yolox_s_multiclass"

        # ---------------- 数据集 ----------------
        # 路径相对本文件（pick/training/ -> pick/dataset/coco），换机器不用改
        self.data_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset", "coco")
        self.train_ann = "instances_train2017.json"
        self.val_ann = "instances_val2017.json"

        # ---------------- 类别（必须和 voc_to_coco.py 打印的一致）----------------
        self.num_classes = 4
        self.classes_names = ("mouse", "plug", "remote", "screwdriver")

        # ---------------- 训练循环（8 GB 显存）----------------
        self.max_epoch = 100
        self.batch_size = 8
        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.data_num_workers = 4
        self.basic_lr_per_img = 0.01 / 64.0
        self.warmup_epochs = 3
        self.eval_interval = 10
        self.print_interval = 20

        # ---------------- 数据增强 ----------------
        # 多类别 + 混合场景：mosaic 保留一半，mixup 关掉
        self.mosaic_prob = 0.5
        self.mixup_prob = 0.0
        self.enable_mixup = False
        self.flip_prob = 0.5
        self.hsv_prob = 1.0
