# S1 交付材料（完整版 · 基于 20 epoch 最终模型）

> 用途：可直接并入最终交付包 / 答辩材料。所有数字来自独立评估脚本，可复现（见 §6）。
> 生成时间 2026-11-28 09:40 (America/New_York)。**S1_GATE_PASS = False（B1 与 mAP50 未达标，速度已达标）**

## 1. 一句话结论

12 类 YOLOv8n-pose 检测器在 512px、CPU-only 条件下训练 20 epoch 收敛：

- **速度达标且有富余**：生产链路端到端 **p50 5.04 ms / p95 6.09 ms**（INT8@512，训练结束后静默测），优于 7.60 ms 旧单类基线 34%。
- **B3（小装甲）达标**：P 0.967 / R 1.000 / mAP50 0.968（val 58 实例，单 bag M15 6m 斜视）。
- **B1（大装甲）未达标**：P 0.755 / R 0.684 / mAP50 0.633（val 297 实例）；最高召回 0.710，
  P≥0.90 的阈值下召回仅 0.465 → 不是调阈值问题，是召回不足。
- **整体 mAP50 0.801 < 0.85**（val 中仅有 B1/B3 两类标签，均值即此两类的平均）。

## 2. 门槛对照表

| 项 | 门槛 | 实测 | 判定 |
|---|---|---|---|
| B1 P | ≥0.90 | 0.755（conf0.001）/ 0.908（conf0.40，此时 R 0.465） | ✗ |
| B1 R | ≥0.90 | 0.684（conf0.001，上限 0.710） | ✗ |
| B3 P | ≥0.85 | 0.967 | ✓ |
| B3 R | ≥0.85 | 1.000 | ✓ |
| mAP@0.5 | ≥0.85 | 0.801 | ✗ |
| 端到端延迟 | ≤ 7.60 ms 基线 | p50 5.04 / p95 6.09 ms | ✓（-34%） |

## 3. 模型文件（全部已生成、已校验输入尺寸）

| 路径 | 输入 | 体积 | 延迟 p50/p95 | 用途 |
|---|---|---|---|---|
| `vision/train/reports/final20_best.pt` | — | 6.39 MB | — | 训练权重（md5 39dc1a416dccbbac346ce1b49b7acc0b） |
| `vision/train/runs/armor_pose/weights/armor_pose_512_int8.xml`(+`.bin`) | 512 | 0.50 MB | **5.04 / 6.09 ms** | **主推部署模型** |
| `.../armor_pose_512.xml`(+`.bin`) | 512 | 0.33 MB | 11.29 / 12.94 ms | 高精度 fp32 备选 |
| `.../best_512.onnx` | 512 | 12.58 MB | 20.78 / 24.74 ms | 跨平台/onnxruntime |
| `.../armor_pose_640_final_int8.xml`(+`.bin`) | 640 | 0.51 MB | 6.74 / 9.21 ms | **不改生产代码的 640 兼容版** |
| `.../armor_pose_640_final.xml`(+`.bin`) | 640 | 0.34 MB | — | 640 fp32 |
| `.../best_640_final.onnx` | 640 | 12.65 MB | — | 640 ONNX |
| `.../armor_pose_int8.xml` 等 | 640 | — | 6.30 / 7.50 ms | captain 的 ep8 生产默认件（09:31 被 512 导出覆盖过，**已恢复**；备份 `*_640_ep8.*`） |

接生产代码的两种方式（`vision/detect/yolo_detector.py`）：
1. **640 路线（零改动）**：`DEFAULT_OV` 改为 `.../armor_pose_640_final_int8.xml`，letterbox 保持 640 → 6.74 ms。
2. **512 路线（推荐，最快）**：`_letterbox` 改为 512，`DEFAULT_OV` 指向 `.../armor_pose_512_int8.xml` → 5.04 ms，且训练/部署尺寸一致。

## 4. 评估口径与明细

- val：162 图 / 355 实例（4 张背景帧）——B1 297（蓝 HERO 大板，TEST_GT/M14/M16/M20 多 bag）、B3 58（M15 6m 斜视）。
- `eval_s1.py`：ultralytics val，conf 0.001，IoU 0.5（box）/ OKS（pose）。

| 头 | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Box 全类 | 0.861 | 0.842 | 0.801 | 0.488 |
| Pose 全类 | 0.864 | 0.845 | 0.806 | 0.730 |
| Box B1 | 0.755 | 0.684 | 0.633 | 0.348 |
| Box B3 | 0.967 | 1.000 | 0.968 | 0.629 |

B1 conf 工作点（`reports/sweep_b1_final.json`）：conf0.35 最佳 F1 0.655（P0.881/R0.522）；
conf0.40 P0.908/R0.465；R≥0.90 不可达。
B3 conf 工作点（`reports/sweep_b3_final.json`）：conf0.10–0.50 恒为 P0.967/R1.000/F1 0.983。

## 5. 训练配置（可复现）

`yolov8n-pose.pt` 微调；512px / batch16 / 20 epoch / workers0 / amp；SGD lr0 0.01、lrf 0.01、momentum 0.937、
wd 0.0005、warmup 3；aug：hsv_h 0、**hsv_s 0**、hsv_v 0.4、degrees 8、translate 0.1、scale 0.5、shear 2、
perspective 0.0005、fliplr 0.5、flipud 0、mosaic 0.8、close_mosaic 2、**erasing 0.4**、mixup 0、copy_paste 0。
数据：train 1389 图 / 3238 实例（B1 1654、B3 1262、R3 322），val 162 图 / 355 实例。
收敛：Box mAP50 由 ep1 0.153 → ep8 0.803 → ep16 **0.835**（best）→ ep20 0.806；Pose mAP50 ep16 0.833。

## 6. 复现 / 校验命令

```bash
python3 vision/train/eval_s1.py --weights vision/train/reports/final20_best.pt --imgsz 512 \
  --out vision/train/reports/s1_final_val.json
python3 vision/train/eval_sweep.py --weights vision/train/reports/final20_best.pt --imgsz 512 --cls 0 \
  --out vision/train/reports/sweep_b1_final.json
python3 vision/train/eval_sweep.py --weights vision/train/reports/final20_best.pt --imgsz 512 --cls 2 \
  --out vision/train/reports/sweep_b3_final.json
python3 vision/train/bench_s1.py --backend openvino \
  --model vision/train/runs/armor_pose/weights/armor_pose_512_int8.xml --imgsz 512 \
  --json vision/train/reports/bench_final_int8_512.json
```

## 7. 交付必须携带的 caveat

1. val 只覆盖 4–12 m，**无 0–4 m 近距样本** → 1.5/3 m 精度无实测。
2. B3 达标仅 58 标签、单 bag（M15）；置信度中等偏低。
3. 红方全类无 val 数据；B2/B4/B5/B7/R1/R2/R4/R5/R7 无正样本（类名保留仅为接口兼容）。
4. 「12 类 mAP50 0.801」实为 val 中出现标签的 B1/B3 两类均值。
5. `results.csv` 因双 resume 有重复 ep10/ep11 行；最终指标以独立 eval 为准；best=ep16 非 ep20 末端。
6. INT8 相对 fp32 掉 P 0.03 / R 0.01（bench 同口径）。
7. 生产 bench 的 P/R 与 val mAP 口径不同（前者类无关、GT 用 4 关键点外接框、含默认 conf 过滤）。

## 8. 关键点（S2）关联证据

`reports/quad_ratio_final.json`：预测 4 角点四边形 / GT 关键点外接框面积比（conf0.25，216/355 匹配）：
B1 中位 1.102（p10 0.753/p90 1.317）、B3 中位 0.953；按面积分箱 <571px² 中位 **0.93**（远距约 7% 面积内缩）、
571–991px² 0.977、更大框 ≥1.0（不外缩）。→ 中近距角点无系统性内缩，S2 6m 误差需另查角点顺序/内参/斜视；
远距小目标既是 keypoint 内缩来源，也是 B1 38% 漏检的来源，是同一个短板。
