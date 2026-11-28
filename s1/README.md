# S1 —— 装甲板检测（YOLOv8n-pose，12 类）

> 本阶段的目标：把「一帧图像 → 每块装甲板的 4 个角点 + 颜色 + 大小」做出来，CPU 单帧 ≤ 8 ms。

## 结论

| 指标 | 要求 | 实测（best.pt，val 512px） | 判定 |
|---|---|---|---|
| B3（小装甲）P / R | ≥ 0.85 | **0.967 / 1.000** | ✅ |
| B1（大装甲）P / R | ≥ 0.90 | 0.908@conf0.40（R 只有 0.465）/ 召回上限 **0.710** | ❌ |
| mAP@0.5 | ≥ 0.85 | **0.801**（val 里只有 B1/B3 有标签） | ❌ |
| CPU 单帧（生产链路 INT8@512） | ≤ 8 ms | **p50 5.04 ms / p95 6.09 ms** | ✅ |

**S1 整体未过**：B3 明确达标、速度有 34% 富余；卡点是 **B1 大装甲召回天花板 0.710**——不是阈值问题
（P≥0.90 时 R 只有 0.465），是数据量/容量问题。

## 数据集

- 20 个 M 系列 bag，stride=2 抽帧 → 756 张 PNG，21 个 bag 完成 auto-label（第 22 个是重复录制，故意不标）。
- 有效标注：train 1389 图 / val 162 图；标签 B1=1808、B3=1320、R3=322，其余 9 类无正样本。
- 标签来源：`/tf` 投影（`vision/data/autolabel_tf.py`），自动生成 4 角点 + 颜色 + 大小，零人工。
- **已知 caveat**：val 只有 4–12 m（没有 0–4 m 近距），B3 的 val 只来自单个 bag，红方无 val。

## 模型

- YOLOv8n-pose 单次前向同时出 bbox（`nc=12`）与 4 个关键点（`kpt_shape [4,3]`，`flip_idx [1,0,3,2]`）。
- 训练：CPU-only（i7-13700HX，torch 线程 16），imgsz 512，batch 16，20 epoch，SGD lr0=0.01，close_mosaic=2，~3.5 min/epoch。
- 导出：ONNX → OpenVINO IR fp32 → NNCF INT8（200 张标定图）。

## 复现

```bash
# 1) 抽帧 + 自动标注（需要 bag）
python3 vision/data/export_frames.py --bag M01 --stride 2
python3 vision/data/autolabel_tf.py --frames vision/data/frames/M01 --out vision/data/frames/M01/labels.json

# 2) 生成数据集（整 bag 留出 val）
python3 vision/train/prepare_dataset.py --holdout-bags TEST_GT,M14,M20 --min-size 14

# 3) 训练 + 导出
python3 vision/train/train_s1.py --epochs 20 --imgsz 512 --batch 16
python3 vision/train/export_openvino.py --weights vision/train/runs/armor_pose/weights/best.pt
```

## 相关文件

- `vision/train/reports/S1_final_report.md` —— 完整训练/评估报告
- `vision/train/reports/S1_pkg_full.md` —— 答辩合并版（门槛表 + 模型表 + 复现命令 + caveat）
- `vision/detect/yolo_detector.py` —— 检测器（OpenVINO / ONNX / 灯条三种后端）
- `vision/S1-算法选型.md` / `vision/S1-路线B-加速报告.md` —— 为什么放弃灯条法、INT8 怎么压到 5 ms
