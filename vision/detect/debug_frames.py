#!/usr/bin/env python3
"""生成识别调试图（考核 S1 硬要求："看不到中间结果的识别代码不算完成"）

输出三联图：原图+检出框 / 颜色二值化（蓝红叠加） / 候选灯条+配对。

用法:
  python3 vision/detect/debug_frames.py <bag目录> [输出目录] [每几帧取1]
例:
  python3 vision/detect/debug_frames.py ~/bags/A_static_20261017_041320 vision/data/debug_frames 5
"""
import os
import sys

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vision.detect.detector import detect, load_params  # noqa: E402


def read_frames(bag, step=5):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag.rstrip('/'), storage_id='sqlite3'),
           rosbag2_py.ConverterOptions('', ''))
    i = 0
    while r.has_next():
        topic, data, _ = r.read_next()
        if topic != '/image_raw':
            continue
        if i % step == 0:
            m = deserialize_message(data, Image)
            yield i, np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)[:, :, ::-1].copy()
        i += 1


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    bag = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else 'vision/data/debug_frames'
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    os.makedirs(outdir, exist_ok=True)
    cfg = load_params()

    n = 0
    for idx, img in read_frames(bag, step):
        armors, dbg = detect(img, cfg)
        vis = img.copy()
        for a in armors:
            q = a.corners.astype(np.int32)
            col = (255, 0, 0) if a.color == 'blue' else (0, 0, 255)
            cv2.polylines(vis, [q.reshape(-1, 1, 2)], True, col, 2)
        panel = np.zeros_like(img)
        for color, mk in dbg['masks'].items():
            if mk.shape[:2] != img.shape[:2]:
                mk = cv2.resize(mk, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            panel[mk > 0] = (255, 120, 0) if color == 'blue' else (0, 120, 255)
        bars = img.copy()
        for lb in dbg['lights']:
            c = (255, 120, 0) if lb.color == 'blue' else (0, 120, 255)
            cv2.line(bars, (int(lb.top[0]), int(lb.top[1])), (int(lb.bottom[0]), int(lb.bottom[1])), c, 2)
        for a in armors:
            cv2.polylines(bars, [a.corners.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2)
        for p, title in ((vis, f'frame {idx}: {len(armors)} armor'), (panel, 'color mask'), (bars, 'lights+pairs')):
            cv2.putText(p, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        sheet = np.hstack([cv2.resize(p, (640, 480)) for p in (vis, panel, bars)])
        cv2.imwrite(os.path.join(outdir, f'frame_{idx:05d}.jpg'), sheet)
        n += 1
    print(f'生成 {n} 张三联调试图 -> {outdir}')


if __name__ == '__main__':
    main()
