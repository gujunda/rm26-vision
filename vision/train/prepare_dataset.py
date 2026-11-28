#!/usr/bin/env python3
"""把 autolabel 的 corners 标签转成 YOLO-pose（关键点）训练集。

输入：vision/data/frames/<bag>/labels.json（每帧 labels[].corners 是 4 个角点像素坐标）
输出：vision/train/dataset/{images,labels}/{train,val} + data.yaml

YOLO-pose 每行格式（归一化）：
  class cx cy w h  x1 y1 v1  x2 y2 v2  x3 y3 v3  x4 y4 v4

关键坑（实测踩出来的）：
  1. `--min-size` 默认 14 px（24 会静默丢掉 ≥6.8 m 的一切：小板高 0.125 m ⇒ 1303.675×0.125/24 = 6.79 m）。
     14 px 可放到 ~11.6 m；脚本会打印「被尺寸过滤掉多少条」和各距离档还剩多少，不再静默。
  2. 同一 bag 相邻帧只差 66 ms，按帧比例随机切 val 会严重泄漏。默认改用整包留出：
     --holdout-bags TEST_GT,M14,M20  → 命中子串的 bag 全进 val，其余进 train。
  3. 类别默认 `--cls-mode robot`：按 ARMOR_ID_TABLE + class_id 生成 12 类（B1..R7，K-Vision 对齐）。
     id 是全局出生序号（前哨站 0-5 / 红步兵 6-9=R3 / 蓝步兵 10-13=B3 / 蓝 HERO 14-17=B1），不是号码。
     R3 在 Robot 视角永远看不到 ⇒ 训练里 R3 恒空（class 8 空位保留）。
  4. 无任何标签的帧会被收为背景负样本（brief/06 §4 方案 A），限 `--max-negative-ratio`（默认 0.10）总量。

用法：
  python3 vision/train/prepare_dataset.py --holdout-bags TEST_GT,M14,M20 --min-size 14
  python3 vision/train/prepare_dataset.py --cls-mode single        # 单类（armor）基线
  python3 vision/train/prepare_dataset.py --exclude-bags A_static,E_oblique,A_d1   # 弃第三人称 bag
"""
import argparse
import glob
import json
import os
import random
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FRAMES = os.path.join(ROOT, 'vision', 'data', 'frames')
OUT = os.path.join(HERE, 'dataset')

# ---- 多类别标签（brief/06-多类别标签设计.md §3，K-Vision 对齐）----
SLOT = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 7: 5}
NUM_OF_LABEL = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 7}   # ArmorLabel 数值 -> 号码；0=Sentry/7=Base 无类
CLASS_NAMES = ['B1', 'B2', 'B3', 'B4', 'B5', 'B7', 'R1', 'R2', 'R3', 'R4', 'R5', 'R7']   # Negative=12 预留

# id -> (team, ArmorLabel数值, 大小)。id 是全局出生序号（scene.rs 生成顺序）
ARMOR_ID_TABLE = {
    6: ('R', 3, 'small'), 7: ('R', 3, 'small'),
    8: ('R', 3, 'small'), 9: ('R', 3, 'small'),
    10: ('B', 3, 'small'), 11: ('B', 3, 'small'),
    12: ('B', 3, 'small'), 13: ('B', 3, 'small'),
    14: ('B', 1, 'large'), 15: ('B', 1, 'large'),
    16: ('B', 1, 'large'), 17: ('B', 1, 'large'),
}


def class_id(team, arm_label):
    """team∈{'R','B'}，arm_label∈ArmorLabel 数值 → class id；Sentry/Base 返回 None。"""
    num = NUM_OF_LABEL.get(arm_label)
    if num is None:
        return None
    return SLOT[num] + (6 if team == 'R' else 0)


DIST_BUCKETS = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 12), (12, 999)]


def _armor_id(tf_frame):
    try:
        return int(str(tf_frame).rsplit('_', 1)[1])
    except (ValueError, IndexError):
        return None


def collect(val_ratio=0.15, min_size=14.0, seed=0, max_train=0, max_val=0,
            holdout_bags=(), cls_mode='robot', exclude_ids=range(0, 6),
            exclude_bags=(), max_negative_ratio=0.10):
    samples = []          # 正样本：(image_path, [(cls, corners, dist_m) ...])
    empty_frames = []     # 背景负样本候选：无任何标签的帧
    dropped_size = 0
    dropped_id = 0
    unknown_ids = []
    all_dists = []
    for lab_path in sorted(glob.glob(os.path.join(FRAMES, '*', 'labels.json'))):
        frame_dir = os.path.dirname(lab_path)
        bag_dir = os.path.basename(frame_dir)
        if any(x in bag_dir for x in exclude_bags if x):
            continue
        meta = json.load(open(lab_path))
        for f in meta.get('frames', []):
            img = os.path.join(frame_dir, f['file'])
            if not os.path.exists(img):
                continue
            labels = f.get('labels', [])
            if not labels:                       # 无标签帧 → 背景负样本（brief/06 §4 方案 A）
                empty_frames.append(img)
                continue
            objs = []
            for lb in labels:
                if lb.get('ignore'):
                    continue
                c = lb.get('corners')
                if not c or len(c) != 4:
                    continue
                aid = _armor_id(lb.get('tf_frame'))
                all_dists.append(lb.get('dist_m'))
                if aid is None:                   # tf_frame 非 armor_N → 表外
                    unknown_ids.append(str(lb.get('tf_frame')))
                    continue
                if aid in exclude_ids:            # 前哨站 0-5
                    dropped_id += 1
                    continue
                if cls_mode == 'single':
                    cid = 0
                else:
                    entry = ARMOR_ID_TABLE.get(aid)
                    if entry is None:             # 表外 id → 记录，最后 fail-fast
                        unknown_ids.append(f'{aid} (tf={lb.get("tf_frame")})')
                        continue
                    cid = class_id(entry[0], entry[1])
                    if cid is None:               # Sentry/Base：本仿真不出现
                        dropped_id += 1
                        continue
                xs = [p[0] for p in c]; ys = [p[1] for p in c]
                if max(xs) - min(xs) < min_size or max(ys) - min(ys) < min_size:
                    dropped_size += 1
                    continue
                objs.append((cid, c, lb.get('dist_m')))
            if objs:
                samples.append((img, objs))

    if unknown_ids:
        raise SystemExit(
            '发现表外装甲 id（请更新 ARMOR_ID_TABLE，或 scene.rs 生成顺序已变）：'
            + ', '.join(sorted(set(unknown_ids))))

    # 负样本合并，限 ≤ max_negative_ratio 总量（brief/06 §4 方案 A / brief/07 §4 #5）
    max_neg = int(round(len(samples) * max_negative_ratio / max(1e-9, 1 - max_negative_ratio)))
    rng_neg = random.Random(seed + 1)
    rng_neg.shuffle(empty_frames)
    for img in empty_frames[:max_neg]:
        samples.append((img, []))

    bags = {}
    for img, objs in samples:
        bag = os.path.basename(os.path.dirname(img))
        bags.setdefault(bag, []).append((img, objs))
    rng = random.Random(seed)
    train, val = [], []
    hold = [h for h in holdout_bags if h]
    if hold:
        for bag, items in sorted(bags.items()):
            (val if any(h in bag for h in hold) else train).extend(items)
    else:                                     # 旧行为：按 bag 随机抽比例（会泄漏）
        for bag, items in sorted(bags.items()):
            rng.shuffle(items)
            n_val = max(1, int(len(items) * val_ratio))
            val += items[:n_val]
            train += items[n_val:]

    def _limit(items, cap, rng):
        if cap <= 0 or len(items) <= cap:
            return items
        by_bag = {}
        for it in items:
            by_bag.setdefault(os.path.basename(os.path.dirname(it[0])), []).append(it)
        out = []
        for bag, group in by_bag.items():
            rng.shuffle(group)
            k = max(1, round(len(group) * cap / len(items)))
            out += group[:k]
        rng.shuffle(out)
        return out[:cap]

    stats = dict(dropped_size=dropped_size, dropped_id=dropped_id,
                 negatives=len(empty_frames[:max_neg]),
                 dists=[d for d in all_dists if d is not None])
    return _limit(train, max_train, rng), _limit(val, max_val, rng), stats


def dist_table(items):
    """每个 split 的距离分布（点数按标签的 dist_m 统计）。"""
    rows = []
    for lo, hi in DIST_BUCKETS:
        n = sum(1 for _, objs in items for o in objs if o[2] is not None and lo <= o[2] < hi)
        rows.append(f'{lo}-{hi if hi < 999 else "+"}m:{n}')
    return '  '.join(rows)


def write_split(items, split):
    img_dir = os.path.join(OUT, 'images', split)
    lbl_dir = os.path.join(OUT, 'labels', split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    n_obj = 0
    import cv2
    for img_path, objs in items:
        bag = os.path.basename(os.path.dirname(img_path))
        name = f'{bag}__{os.path.basename(img_path)}'
        shutil.copyfile(img_path, os.path.join(img_dir, name))
        stem = os.path.splitext(name)[0]
        im = cv2.imread(img_path)
        h, w = im.shape[:2]
        lines = []
        for cls, corners, _d in objs:
            xs = [p[0] for p in corners]; ys = [p[1] for p in corners]
            x1, x2 = min(xs), max(xs); y1, y2 = min(ys), max(ys)
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            kpts = []
            for (px, py) in corners:
                kpts += [px / w, py / h, 2]      # v=2 可见
            lines.append(' '.join([str(cls), f'{cx:.6f}', f'{cy:.6f}', f'{bw:.6f}', f'{bh:.6f}']
                                  + [f'{v:.6f}' if i % 3 != 2 else str(int(v))
                                     for i, v in enumerate(kpts)]))
            n_obj += 1
        with open(os.path.join(lbl_dir, stem + '.txt'), 'w') as fh:
            if lines:
                fh.write('\n'.join(lines) + '\n')
    return len(items), n_obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--val-ratio', type=float, default=0.15)
    ap.add_argument('--min-size', type=float, default=14.0,
                    help='角点包围盒最小宽/高像素（24 会丢 ≥6.8 m；14 可到 ~11.6 m）')
    ap.add_argument('--max-train', type=int, default=0, help='训练图上限（0=不限）')
    ap.add_argument('--max-val', type=int, default=0, help='验证图上限（0=不限）')
    ap.add_argument('--holdout-bags', default='', help='逗号分隔的 bag 名子串，命中的整包进 val')
    ap.add_argument('--exclude-bags', default='',
                    help='逗号分隔的 bag 名子串，整包不用（如第三人称源）')
    ap.add_argument('--cls-mode', choices=['single', 'robot'], default='robot',
                    help='single=单类 armor；robot=12 类 B1..R7（K-Vision 对齐）')
    ap.add_argument('--exclude-ids', default='0,1,2,3,4,5',
                    help='排除的装甲板全局序号（默认排除前哨站 0-5）')
    ap.add_argument('--max-negative-ratio', type=float, default=0.10,
                    help='背景负样本占总量上限（无标签帧，brief/06 §4 方案 A）')
    args = ap.parse_args()
    exclude = set()
    for part in args.exclude_ids.split(','):
        part = part.strip()
        if part:
            exclude.add(int(part))
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    hold = tuple(x.strip() for x in args.holdout_bags.split(',') if x.strip())
    drop = tuple(x.strip() for x in args.exclude_bags.split(',') if x.strip())
    train, val, stats = collect(args.val_ratio, args.min_size, max_train=args.max_train,
                                max_val=args.max_val, holdout_bags=hold,
                                cls_mode=args.cls_mode, exclude_ids=exclude,
                                exclude_bags=drop, max_negative_ratio=args.max_negative_ratio)
    nt, ot = write_split(train, 'train')
    nv, ov = write_split(val, 'val')
    names = ['armor'] if args.cls_mode == 'single' else CLASS_NAMES
    yaml_path = os.path.join(HERE, 'data.yaml')
    with open(yaml_path, 'w') as fh:
        fh.write(f"""# 自动生成：YOLO-pose 数据集（4 角点）
path: {OUT}
train: images/train
val: images/val

kpt_shape: [4, 3]
flip_idx: [1, 0, 3, 2]
names:
""")
        for i, n in enumerate(names):
            fh.write(f'  {i}: {n}\n')
    print(f'尺寸过滤丢掉 {stats["dropped_size"]} 条 | 排除前哨站/无类 {stats["dropped_id"]} 条 | '
          f'负样本帧 {stats["negatives"]} | 全部标签 {len(stats["dists"])} 条')
    print(f'train 图像={nt} 目标={ot} | val 图像={nv} 目标={ov} | 类别={names}')
    print(f'  train 距离分布 {dist_table(train)}')
    print(f'  val   距离分布 {dist_table(val)}')
    print(f'data.yaml -> {yaml_path}')


if __name__ == '__main__':
    main()
