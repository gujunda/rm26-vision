#!/usr/bin/env python3
"""训练 ARMOR 四点关键点检测（YOLOv8n-pose，CPU 可跑）

为什么用关键点而不是 bbox：
  考核契约要的是 **4 个像素级角点**，关键点模型直接回归 4 个点，
  不需要"bbox + 灯条配对"，天然不会把相邻两块装甲板并成一块（灯条法的主要误检源）。

用法：
  python3 vision/train/train.py --epochs 40 --imgsz 640 --batch 8
"""
import argparse
import os

from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--imgsz', type=int, default=960)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--model', default=os.path.join(HERE, 'yolov8n-pose.pt'))
    ap.add_argument('--resume', default='')
    args = ap.parse_args()

    model = YOLO(args.resume or args.model)
    model.train(
        data=os.path.join(HERE, 'data.yaml'),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device='cpu',
        workers=args.workers,
        project=os.path.join(HERE, 'runs'),
        name='armor_pose',
        exist_ok=True,
        patience=12,
        # 仿真数据少，开强增强；左右翻转要同步翻关键点（data.yaml 里 flip_idx 已配）
        fliplr=0.5, flipud=0.0,
        degrees=8.0, translate=0.1, scale=0.5, shear=2.0, perspective=0.0005,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.4,      # 多类后颜色是判别信息：色相/饱和度都不抖
        mosaic=0.8, close_mosaic=10, erasing=0.4,   # erasing 补遮挡鲁棒性
        verbose=True,
    )
    best = os.path.join(HERE, 'runs', 'armor_pose', 'weights', 'best.pt')
    print('best weights ->', best)


if __name__ == '__main__':
    main()
