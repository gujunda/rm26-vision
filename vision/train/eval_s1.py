#!/usr/bin/env python3
"""Per-class P/R/mAP@0.5 report for the S1 12-class armor-pose detector.

The stock ultralytics val table prints every one of the 12 heads, which makes the
three classes that actually carry positives (B1/B3/R3) hard to read. This script
prints only classes that appear in the val ground truth, plus the aggregate, and
applies the S1 gate thresholds explicitly so the verdict is machine-checkable.

Usage:
  python3 vision/train/eval_s1.py --weights vision/train/runs/armor_12cls_s1/weights/best.pt --imgsz 512
"""
import argparse
import json
import os

from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
GATES = {'B1': 0.90, 'B3': 0.85}     # S1 acceptance: B1 big armor, B3 small armor
GATE_MAP50 = 0.85


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--imgsz', type=int, default=512)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    model = YOLO(args.weights)
    m = model.val(data=os.path.join(HERE, 'data.yaml'), imgsz=args.imgsz,
                  batch=args.batch, split='val', conf=args.conf, iou=0.6,
                  plots=False, verbose=False)
    names = m.names
    idx = list(m.box.ap_class_index) if hasattr(m.box, 'ap_class_index') else []
    present = [i for i in idx if i < len(names)]

    rows = []
    for i in present:
        pos = idx.index(i)
        rows.append({
            'cls': names[i], 'id': int(i),
            'P': float(m.box.p[pos]), 'R': float(m.box.r[pos]),
            'mAP50': float(m.box.ap50[pos]), 'mAP50-95': float(m.box.ap[pos]),
        })
    report = {
        'weights': args.weights, 'imgsz': args.imgsz,
        'mAP50': float(m.box.map50), 'mAP50-95': float(m.box.map),
        'pose_mAP50': float(m.pose.map50) if getattr(m, 'pose', None) is not None else None,
        'per_class': rows,
    }
    gate = {}
    for r in rows:
        thr = GATES.get(r['cls'])
        if thr is not None:
            gate[r['cls']] = {'P>=%.2f' % thr: r['P'] >= thr,
                              'R>=%.2f' % thr: r['R'] >= thr,
                              'P': r['P'], 'R': r['R'], 'pass': r['P'] >= thr and r['R'] >= thr}
    gate['mAP50>=%.2f' % GATE_MAP50] = {'value': report['mAP50'],
                                        'pass': report['mAP50'] >= GATE_MAP50}
    report['gate'] = gate
    report['verdict'] = all(v['pass'] for v in gate.values() if isinstance(v, dict))

    print('\n=== S1 12-class armor-pose eval ===')
    print('weights=%s imgsz=%d' % (args.weights, args.imgsz))
    print('%-6s %6s %6s %7s %9s' % ('cls', 'P', 'R', 'mAP50', 'mAP50-95'))
    for r in rows:
        print('%-6s %6.3f %6.3f %7.3f %9.3f' % (r['cls'], r['P'], r['R'], r['mAP50'], r['mAP50-95']))
    print('ALL    %6s %6s %7.3f %9.3f' % ('-', '-', report['mAP50'], report['mAP50-95']))
    print('gate:', json.dumps(gate, ensure_ascii=False))
    print('S1_GATE_PASS =', report['verdict'])

    if args.out:
        with open(args.out, 'w') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print('report ->', args.out)


if __name__ == '__main__':
    main()
