#!/usr/bin/env python3
"""从 ROS2 bag 导出 /image_raw 帧为 PNG，并生成 meta.json（时间戳 + /tf 快照 + /camera_info）。

用法（必须先 source ROS，或用同名 .sh 包装）：
  bash vision/data/export_frames.sh --bag ~/bags/A_static_20261017_041320 --out vision/data/frames/A_static --stride 5

输出：
  <out>/000000.png ...            帧图（BGR 存盘，RGB 来自 bag）
  <out>/meta.json                 {
                                    "frames": [{"index","file","stamp_ns","tf": {child: {parent,t,q}}}],
                                    "camera_info": {K,D,width,height,frame_id},
                                    "image": {width,height,encoding},
                                    "counts": {...}
                                  }

设计要点：
  * 两遍读 bag：第一遍只读 /tf（很小），第二遍读图并写盘，避免把 208 张 4.6MB 图全塞内存。
  * 每帧配对「时间戳 <= 图像时间戳」的最近一条 /tf 快照；若没有则 tf 为空并在 counts 里计数。
  * 帧率可选：--stride N 每 N 帧取 1（默认 1=全取；1440x1080 约 1.1MB/帧，5 个 bag 全取约 1.1GB）。
  * 不改 bag，不写 /media。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import cv2
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image, CameraInfo
from tf2_msgs.msg import TFMessage


def open_reader(bag):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id="sqlite3"),
           rosbag2_py.ConverterOptions("", ""))
    return r


def stamp_ns(msg):
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def tf_snapshot(tf_msg):
    """把一条 TFMessage 压成 {child: {parent, t:[x,y,z], q:[x,y,z,w]}}。"""
    out = {}
    for tr in tf_msg.transforms:
        out[tr.child_frame_id] = {
            "parent": tr.header.frame_id,
            "t": [float(tr.transform.translation.x),
                  float(tr.transform.translation.y),
                  float(tr.transform.translation.z)],
            "q": [float(tr.transform.rotation.x),
                  float(tr.transform.rotation.y),
                  float(tr.transform.rotation.z),
                  float(tr.transform.rotation.w)],
        }
    return out


def scan_tf(bag):
    """第一遍：读出全部 /tf（含时间戳），返回按时间排序的 [(stamp_ns, snapshot)]。"""
    r = open_reader(bag)
    tf = []
    while r.has_next():
        topic, data, _ = r.read_next()
        if topic != "/tf":
            continue
        m = deserialize_message(data, TFMessage)
        if not m.transforms:
            continue
        st = m.transforms[0].header.stamp
        tf.append((int(st.sec) * 1_000_000_000 + int(st.nanosec), tf_snapshot(m)))
    tf.sort(key=lambda x: x[0])
    return tf


def scan_camera_info(bag):
    r = open_reader(bag)
    while r.has_next():
        topic, data, _ = r.read_next()
        if topic == "/camera_info":
            return deserialize_message(data, CameraInfo)
    return None


def nearest_tf(tf_list, t):
    """返回 stamp_ns <= t 的最近一条；没有则 None。"""
    lo, hi = 0, len(tf_list) - 1
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if tf_list[mid][0] <= t:
            best = tf_list[mid]
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bag", required=True, help="bag 目录（含 metadata.yaml）")
    ap.add_argument("--out", default=None, help="输出目录（默认 vision/data/frames/<bag 名>）")
    ap.add_argument("--stride", type=int, default=1, help="每 N 帧取 1（默认 1=全取）")
    ap.add_argument("--limit", type=int, default=0, help="最多导出多少帧（0=不限）")
    ap.add_argument("--start", type=int, default=0, help="从第几帧开始（按 bag 内图像出现顺序）")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已有目录里的帧")
    args = ap.parse_args()

    bag = os.path.abspath(os.path.expanduser(args.bag))
    if not os.path.isdir(bag):
        sys.exit(f"!! bag 目录不存在: {bag}")
    name = os.path.basename(bag.rstrip("/"))
    out = os.path.abspath(os.path.expanduser(
        args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "frames", name)))
    if args.stride < 1:
        sys.exit("!! --stride 必须 >= 1")

    t0 = time.time()
    print(f"[1/3] 扫描 /tf: {bag}")
    tf_list = scan_tf(bag)
    print(f"      /tf 消息 {len(tf_list)} 条")
    ci = scan_camera_info(bag)

    print(f"[2/3] 扫描 /image_raw 并导帧 (stride={args.stride}) -> {out}")
    os.makedirs(out, exist_ok=True)

    r = open_reader(bag)
    frames = []
    idx = 0          # bag 内图像序号
    saved = 0
    no_tf = 0
    t_start = time.time()
    while r.has_next():
        topic, data, bag_stamp = r.read_next()
        if topic != "/image_raw":
            continue
        if idx < args.start:
            idx += 1
            continue
        if (idx - args.start) % args.stride != 0:
            idx += 1
            continue
        if args.limit and saved >= args.limit:
            break
        m = deserialize_message(data, Image)
        st = stamp_ns(m)
        h, w = int(m.height), int(m.width)
        arr = np.frombuffer(bytes(m.data), dtype=np.uint8).reshape(h, w, -1)
        if arr.shape[2] == 3:
            # bag 是 rgb8；PNG 按 BGR 存（cv2 习惯），autolabel 也按 BGR 读
            bgr = arr[:, :, ::-1].copy()
        else:
            bgr = arr[:, :, :3].copy()
        fname = f"{saved:06d}.png"
        fpath = os.path.join(out, fname)
        if os.path.exists(fpath) and not args.overwrite:
            print(f"      已存在，跳过: {fname}（--overwrite 可覆盖）")
        else:
            cv2.imwrite(fpath, bgr)
        snap = nearest_tf(tf_list, st)
        if snap is None:
            no_tf += 1
            tf_entry, tf_stamp = {}, None
        else:
            tf_stamp, tf_entry = snap
        frames.append({
            "index": saved,
            "file": fname,
            "bag_image_index": idx,
            "stamp_ns": st,
            "tf_stamp_ns": tf_stamp,
            "tf_delta_ms": None if tf_stamp is None else round((st - tf_stamp) / 1e6, 3),
            "tf": tf_entry,
        })
        saved += 1
        idx += 1
        if saved % 20 == 0:
            print(f"      已导出 {saved} 帧（{time.time() - t_start:.1f}s）")

    if saved == 0:
        sys.exit("!! 没有导出任何帧（bag 里没有 /image_raw？）")

    meta = {
        "schema": "rm-vision-meta/1",
        "bag": bag,
        "bag_name": name,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "ros_distro": os.environ.get("ROS_DISTRO", "unknown"),
        "image": {"width": w, "height": h, "encoding": m.encoding, "saved_format": "png(bgr)"},
        "camera_info": None if ci is None else {
            "width": int(ci.width), "height": int(ci.height),
            "k": [float(v) for v in ci.k], "d": [float(v) for v in ci.d],
            "distortion_model": ci.distortion_model,
            "frame_id": ci.header.frame_id,
        },
        "tf_frames": sorted({c for _, snap in tf_list for c in snap}) if tf_list else [],
        "frames": frames,
        "counts": {
            "bag_image_count": idx,
            "exported": saved,
            "stride": args.stride,
            "no_tf": no_tf,
            "elapsed_s": round(time.time() - t0, 1),
        },
    }
    meta_path = os.path.join(out, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    size_mb = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out) if f.endswith(".png")) / 1e6
    print(f"[3/3] 完成：{saved} 帧，{size_mb:.1f} MB，耗时 {time.time() - t0:.1f}s")
    print(f"      meta: {meta_path}")
    print(f"      no_tf 帧: {no_tf}")
    if ci is not None:
        print(f"      K: fx={ci.k[0]:.3f} cx={ci.k[2]:.1f}  图像 {w}x{h}  {m.encoding}")


if __name__ == "__main__":
    main()
