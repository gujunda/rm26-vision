#!/usr/bin/env python3
"""bag -> MP4 视频（用 OpenCV 解码 /image_raw，无需 ffmpeg）。

用法:
  python3 vision/tools/bag2video.py <bag路径> [输出.mp4] [fps]
示例:
  python3 vision/tools/bag2video.py ~/bags/M01_20261127_212033
  python3 vision/tools/bag2video.py ~/bags/M01_20261127_212033 /tmp/m01.mp4 15
"""
import sys
import os
import cv2
import numpy as np
from rclpy.serialization import deserialize_message
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from sensor_msgs.msg import Image


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    bag = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(bag.rstrip('/')) + '.mp4'
    fps = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0

    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=bag, storage_id='sqlite3'),
        ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'),
    )
    writer = None
    n = 0
    while reader.has_next():
        topic, data, t = reader.read_next()
        if topic != '/image_raw':
            continue
        m = deserialize_message(data, Image)
        arr = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, -1)[..., :3]
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if writer is None:
            writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (m.width, m.height))
        writer.write(bgr)
        n += 1
    if writer is not None:
        writer.release()
    print(f'已生成 {out}：{n} 帧 @ {fps}fps')
    print(f'打开: xdg-open {out}')


if __name__ == '__main__':
    main()
