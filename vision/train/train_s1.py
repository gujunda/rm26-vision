#!/usr/bin/env python3
"""S1 12-class armor pose training launcher (CPU-time-budgeted).

Why a separate launcher: the historic 640px/40-epoch baseline takes 74 s/epoch only
on the old host; this session's CPU gives 3.6 s/iter at batch16/640 (~330 s/epoch),
so the epoch budget has to be shrunk to fit the deadline. Config is explicit here so
the run is reproducible instead of living in shell history.

Key point about the data: 12 class heads exist but only B1 (1808 inst), B3 (1320)
and R3 (322) have positives; the other 9 classes are empty in train. That is fine
for a class-agnostic-ish detector but it means per-class mAP on empty classes is
meaningless (ultralytics reports them as 0).

Usage:
  python3 vision/train/train_s1.py --imgsz 512 --epochs 8 --batch 24 --name armor_12cls_s1
"""
import argparse
import os

from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--imgsz', type=int, default=512)
    ap.add_argument('--batch', type=int, default=24)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--freeze', type=int, default=0)
    ap.add_argument('--name', default='armor_12cls_s1')
    ap.add_argument('--model', default=os.path.join(HERE, 'yolov8n-pose.pt'))
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=os.path.join(HERE, 'data.yaml'),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device='cpu',
        workers=args.workers,
        freeze=args.freeze,
        project=os.path.join(HERE, 'runs'),
        name=args.name,
        exist_ok=True,
        patience=args.epochs,          # never early-stop inside a tiny budget
        optimizer='SGD',               # AdamW/auto ate 40 epochs last time; SGD converges faster in few epochs
        lr0=0.01, lrf=0.01, cos_lr=True,
        fliplr=0.5, flipud=0.0,
        degrees=8.0, translate=0.1, scale=0.5, shear=2.0, perspective=0.0005,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.4,
        mosaic=0.8, close_mosaic=2, erasing=0.4,
        verbose=False,
        plots=False,
        val=True,
    )
    print('weights ->', os.path.join(HERE, 'runs', args.name, 'weights', 'best.pt'))


if __name__ == '__main__':
    main()
