# S1 —— 12 类装甲板检测器（YOLOv8n-pose, 512px）最终训练/评估报告

生成时间：2026-11-28 09:35 (America/New_York)
训练机：CPU-only（24 核，torch 线程 16），ultralytics 8.x，OpenVINO + NNCF INT8
数据：`vision/train/data.yaml`（12 类 + 4 角点 keypoint，`kpt_shape [4,3]`, `flip_idx [1,0,3,2]`）

## 0. 结论（TL;DR）

| S1 门槛 | 要求 | 实测（best.pt, val 512px） | 判定 |
|---|---|---|---|
| B1（大装甲）P | ≥ 0.90 | 0.755 @conf0.001 / **0.908 @conf0.40** | ✗ 只在 R 0.465 时达到 |
| B1（大装甲）R | ≥ 0.90 | 0.684 @conf0.001 / 最高 0.710（conf0.05） | ✗ 召回天花板 0.71，不可达 |
| B3（小装甲）P | ≥ 0.85 | **0.967** | ✓ |
| B3（小装甲）R | ≥ 0.85 | **1.000** | ✓ |
| mAP@0.5 | ≥ 0.85 | **0.801**（val 中仅 B1/B3 有标签） | ✗ |
| 端到端延迟（生产 detect 链路） | 7.60 ms 基线 | **p50 5.04 ms / p95 6.09 ms**（INT8@512，训练结束后静默测） | ✓ 提速 34% |

**S1_GATE_PASS = False**。原因是 B1（大装甲）检出率不足：整帧召回上限只有 0.710，且高置信区
（P≥0.90）召回仅 0.465；B3（小装甲）在现有 val 上明确达标。速度已达标并有富余。

## 1. 交付物

| 文件 | 说明 |
|---|---|
| `vision/train/reports/final20_best.pt` | 最终权重（PyTorch fp32, 6.39 MB, md5 `39dc1a416dccbbac346ce1b49b7acc0b`） |
| `vision/train/reports/final20_last.pt` | 最后一个 epoch 权重（同尺寸） |
| `vision/train/runs/armor_pose/weights/best_512.onnx` | ONNX 512 输入（12.58 MB），tensor: input [1,3,512,512], output [1,28,5376] |
| `vision/train/runs/armor_pose/weights/armor_pose_512.xml/.bin` | OpenVINO IR fp32 512 |
| `vision/train/runs/armor_pose/weights/armor_pose_512_int8.xml/.bin` | **OpenVINO INT8 512（主推）** |
| `vision/train/runs/armor_pose/weights/best_640_final.onnx` | ONNX 640 输入（12.65 MB，兼容生产 640 letterbox） |
| `vision/train/runs/armor_pose/weights/armor_pose_640_final.xml/.bin` / `..._int8.xml/.bin` | IR / INT8 640 兼容版 |
| `vision/train/runs/armor_pose/weights/{best.onnx, armor_pose.xml/.bin, armor_pose_int8.xml/.bin}` | captain 的 ep8 640 生产三件套：09:31 曾被一次 512 导出覆盖成 512 输入，**已恢复为 ep8 640**（备份 `*_640_ep8.*`）；实测 6.30/7.50 ms |
| `vision/train/eval_s1.py` | per-class P/R/mAP50 + 门槛判定 |
| `vision/train/eval_sweep.py` | 单类 conf 扫描 → P/R 工作点 |
| `vision/train/eval_quad_area.py` | 预测 4 角点四边形 / GT 关键点外接框 面积比（keypoint 内缩诊断） |
| `vision/train/bench_s1.py` | 生产 detect 链路端到端延迟（与 7.60ms 基线同口径） |
| `vision/train/export_openvino.py` | PT → ONNX → IR → NNCF INT8（200 张 train 标定） |
| `reports/s1_final_val.json` | 最终 val 全量指标 + gate |
| `reports/sweep_b1_final.json` / `sweep_b3_final.json` | B1 / B3 conf 扫描工作点 |
| `reports/bench_final_int8_512.json` / `bench_final_fp32_512.json` / `bench_final_onnx_512.json` / `bench_final_int8_640.json` / `bench_ep8_int8_640.json` | 各后端延迟 |
| `reports/quad_ratio_final.json` | keypoint 收缩统计 |

## 2. 训练配置

```
model: yolov8n-pose.pt（COCO-pose 预训练权重）微调，12 类头
imgsz 512, batch 16, epochs 20, workers 0, amp true, seed 0
optimizer SGD: lr0 0.01, lrf 0.01(cos), momentum 0.937, weight_decay 0.0005, warmup_epochs 3
aug: hsv_h 0, hsv_s 0 (颜色不能漂移), hsv_v 0.4, degrees 8, translate 0.1, scale 0.5,
     shear 2, perspective 0.0005, fliplr 0.5, flipud 0, mosaic 0.8, close_mosaic 2,
     mixup 0, copy_paste 0, erasing 0.4
```

数据规模（当前 `vision/train/data.yaml`）：
- train 1389 图 / 3238 实例（含 151 张背景负样本帧）；**有正样本的类只有 B1（1654 实例）、B3（1262）、
  R3（322，仅 legacy A_3m/A_sweep）**，其余 9 类为空。
- val 162 图 / 355 实例（4 张背景帧）：**B1 297**（TEST_GT/M14/M16/M20 等多 bag，蓝 HERO 大板）、
  **B3 58**（单 bag M15，6m 斜视），其余 10 类 0 实例。

时间线（含事故，影响解读）：
1. 11-27 23:35 起训（20 epoch）→ ep9 后会话挂起、进程被回收（00:09）。
2. 11-28 08:43 captain 首次 resume 30s 即死；08:51 重启（`log/train_resume.log`）；08:53 我另起一个 resume
   （`reports/ep9_last.pt`）→ **两个 resume 同时写 `runs/armor_pose`**，`results.csv` 出现 ep10/ep11 重复行；
   经 captain 指示 kill 我的进程，只保留 captain 的 run（受管 job bash-54）。
3. 09:28:58 ep20 写完 → 训练结束，权重 strip 后 best.pt 6.39 MB。

`results.csv` 的重复行不影响权重，但**不要用 csv 当最终指标**——最终数字全部来自 `eval_s1.py` 独立推理。

## 3. 收敛曲线（val, 训练内监测）

Box mAP@0.5（`results.csv`，重复行已去重）：

| ep | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| mAP50 | 0.153 | 0.194 | 0.707 | 0.692 | 0.290 | 0.552 | 0.776 | 0.803 | 0.803 | 0.813 |

| ep | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| mAP50 | 0.781 | 0.783 | 0.814 | 0.818 | 0.827 | **0.835** | 0.829 | 0.821 | 0.813 | 0.806 |

Pose mAP50：ep9 0.803 → ep16 **0.833** → ep19 0.814 → ep20 0.807；ep20 的 pose mAP50-95 = 0.720。
ep19/ep20 Box P/R = 0.905/0.763、0.899/0.764。

best.pt 是 **ep16**（fitness 峰：Box 0.835 / Pose 0.833）；ep20 末端轻微过拟合回落。
注意：这些是训练时的 val 监测值；当前 data.yaml 的 val（162 图）独立评估得 0.801，二者划分不完全相同，不可直接对比。

## 4. 最终 val 指标（weights=`reports/final20_best.pt`, imgsz=512, conf=0.001）

| 头 | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Box（全类） | 0.861 | 0.842 | **0.801** | 0.488 |
| Pose（全类） | 0.864 | 0.845 | 0.806 | 0.730 |
| Box B1 | 0.755 | 0.684 | 0.633 | 0.348 |
| Box B3 | 0.967 | 1.000 | 0.968 | 0.629 |

- 「全类」= val 中出现标签的 2 个类（B1/B3）的平均值，不是 12 类平均。
- B1 的 0.633 mAP50 是 S1 唯一的实质缺口：297 个 B1 实例里约 3 成整块漏检（多为远/斜视/遮挡），
  其余 9 类无 val 数据，红方（R3 仅 train）无任何 val 证据。

## 5. S1 门槛的工作点分析（重要）

「B1 P/R ≥ 0.90」必须在某个固定置信度下解释，`eval_sweep.py`（IoU 0.5 贪心匹配，gt=297）给出：

| conf | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 | 0.50 |
|---|---|---|---|---|---|---|---|---|---|
| B1 P | 0.495 | 0.605 | 0.599 | 0.667 | 0.814 | 0.848 | 0.881 | **0.908** | 0.914 |
| B1 R | 0.710 | 0.707 | 0.549 | 0.539 | 0.532 | 0.525 | 0.522 | 0.465 | 0.394 |
| B1 F1 | 0.584 | 0.652 | 0.573 | 0.596 | 0.644 | 0.649 | **0.655** | 0.615 | 0.551 |

→ 高精度工作点 conf0.40：P 0.908 / R 0.465（tp138, fp14, fn159）；**R≥0.90 永不出现**（上限 0.710）。
→ 结论：B1 不是「调阈值就能过」，而是模型本身对 val 中大装甲的召回不足。

B3（gt=58，单 bag M15）：

| conf | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.40 | 0.50 |
|---|---|---|---|---|---|---|---|---|
| B3 P | 0.644 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 |
| B3 R | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

→ conf 0.10–0.50 全部 P 0.967 / R 1.000 / F1 0.983（58/58 命中，2 个误检），**明确达标**。

（`eval_sweep.py` 原第 99 行在 fn==0 时把 R 置 0，导致 B3 曾显示 R=0.000，已修正为 `R = tp/n_gt`。）

## 6. 端到端延迟（`bench_s1.py`，162 帧，与 7.60 ms 基线同口径）

链路：`vision/detect/yolo_detector.detect`（OpenVINO u8-NHWC 图内预处理 → 推理 → conf/可见性过滤 →
双重 NMS → 颜色/类别分类 → 坐标反解），只把 `_letterbox` monkeypatch 到目标 imgsz。

| 模型 | backend | imgsz | p50 | p95 | min/max | P | R | tp/fp/fn |
|---|---|---|---|---|---|---|---|---|
| **armor_pose_512_int8** | OpenVINO INT8 | 512 | **5.04** | **6.09** | 5.00/8.83 | 0.850 | 0.589 | 209/37/146 |
| armor_pose_512 | OpenVINO fp32 | 512 | 11.29 | 12.94 | 9.71/15.19 | 0.882 | 0.611 | 217/29/138 |
| best_512.onnx | onnxruntime CPU | 512 | 20.78 | 24.74 | 20.39/52.73 | 0.882 | 0.611 | 217/29/138 |
| armor_pose_640_final_int8 | OpenVINO INT8 | 640 | 6.74 | 9.21 | 6.95/11.05 | 0.668 | 0.679 | 241/120/114 |
| armor_pose_int8（ep8 640，captain） | OpenVINO INT8 | 640 | 6.30 | 7.50 | 6.63/10.89 | 0.756 | 0.707 | 251/81/104 |
| 旧单类模型基线 | OpenVINO INT8 | 640 | 7.60 | 8.53 | — | — | — | — |

> 上表在训练进程结束后（CPU 静默）重测；训练中测得的值偏高（512 INT8 曾 5.97/7.07、ep8 640 曾 7.83/9.29），
> 交付与答辩统一用静默值。P/R 与模型有关、与是否静默无关。

- INT8@512 比旧基线快 21%，比 INT8@640-final 快 28%；INT8 相对 fp32 只掉 P 0.03/R 0.01。
- bench 的 P/R 是**类无关**、GT 用「4 关键点外接框」、生产链路默认 conf 过滤后的口径，与 val mAP 不可混用。
- 生产代码目前 `_letterbox` 硬编码 640、`DEFAULT_OV=weights/armor_pose_int8.xml`。要用新模型二选一：
  (a) 640 路线不改代码，把 `DEFAULT_OV` 指向 `armor_pose_640_final_int8.xml`（6.74 ms）；
  (b) 512 路线改 `_letterbox(512)` + 指向 `armor_pose_512_int8.xml`（5.04 ms，推荐，训练/部署同尺寸）。

## 7. 关键点内缩诊断（S2 关联）

`eval_quad_area.py`（conf 0.25，216/355 GT 匹配到预测）：预测 4 角点四边形面积 / GT 4 关键点外接框面积。

| 组 | n | 中位 | p10 | p90 |
|---|---|---|---|---|
| B1（大板） | 158 | 1.102 | 0.753 | 1.317 |
| B3（小板） | 58 | 0.953 | 0.930 | 0.977 |

按 GT 框面积分箱（中位比）：<571 px² **0.93**(n47) / 571–991 px² 0.977(n61) / 991–1354 px² 1.317(n54) / >1354 px² 1.127(n54)

- 中近距（大框）预测角点**不外缩**（≥1.0，甚至偏大），S2 在 1.5–3m 的系统偏差主要不是内缩造成的；
- 远距小目标（<571 px²）中位 0.93，即**约 7% 面积内缩（线性约 3.5%）**，与 S2 6m 误差同方向但量级不足以单独解释
  （6m 若 PnP 报 5–8% 距离误差，还需检查角点顺序/相机内参/斜视补偿）；
- 39%（139/355）GT 未匹配（conf 0.25 下漏检），这部分多为远/难样本，其 keypoint 质量没有任何证据 ——
  **B1 低召回与 S2 6m 是同一个短板：远距小目标。**

## 8. 局限与注意事项（必须随交付一起说明）

1. val 距离只有 4–12 m，**没有 0–4 m 近距样本**：1.5 m / 3 m 精度没有 val 证据（现有数字只覆盖中远距）。
2. B3 的「达标」只有 58 个标签、**单 bag（M15 6m 斜视）**支撑，置信度中等偏低；建议补录小板 holdout 复评。
3. 红方未验证：新 M 数据全蓝方；红方仅靠 legacy `A_3m/A_sweep` 的 R3=322 实例训练，且 val 中红方 0 实例。
4. 12 类头里 9 类无正样本（B2/B4/B5/B7/R1/R2/R4/R5/R7 以及 R1 等），实际是「2 类有效 + 10 类空壳」，
   类别名保留是为了接口兼容；论文/答辩口径应写成「B1/B3 已训练，其余类待数据」。
5. 训练内监测（Box 0.835）与最终 val（0.801）划分不同；交付口径以 `reports/s1_final_val.json` 为准。
6. `results.csv` 因双 resume 有重复 ep10/ep11 行；训练中途停过两次；best = ep16 而非 ep20 末端。
7. INT8 标定用 200 张 train 图，val 上 P/R 相对 fp32 掉 0.03/0.01，可接受；若追求极限精度可换 fp32（10.98 ms）。
8. bench 的 P/R 与 val mAP 不同口径（见 §6 末尾）。

## 9. 复现命令

```bash
# 训练（从 pre-trained 起，CPU）
python3 vision/train/train_s1.py --imgsz 512 --epochs 20 --batch 16 --name armor_pose
# 最终评估（per-class + gate）
python3 vision/train/eval_s1.py --weights vision/train/reports/final20_best.pt --imgsz 512 \
  --out vision/train/reports/s1_final_val.json
# 工作点
python3 vision/train/eval_sweep.py --weights vision/train/reports/final20_best.pt --imgsz 512 --cls 0 --out .../sweep_b1_final.json
python3 vision/train/eval_sweep.py --weights vision/train/reports/final20_best.pt --imgsz 512 --cls 2 --out .../sweep_b3_final.json
# keypoint 内缩
python3 vision/train/eval_quad_area.py --weights vision/train/reports/final20_best.pt --imgsz 512 --out .../quad_ratio_final.json
# 导出 INT8（注意：ONNX 会写到 weights 旁边，IR 步骤硬读 weights/best.onnx）
python3 vision/train/export_openvino.py --weights vision/train/reports/final20_best.pt \
  --imgsz 512 --out-prefix armor_pose_512
# 延迟
python3 vision/train/bench_s1.py --backend openvino \
  --model vision/train/runs/armor_pose/weights/armor_pose_512_int8.xml --imgsz 512 \
  --json vision/train/reports/bench_final_int8_512.json
```

导出踩坑记录：`export_openvino.py` 的 ONNX 输出路径跟随 `--weights`（写到 `reports/final20_best.onnx`），
而 IR 步骤固定读 `runs/armor_pose/weights/best.onnx` —— 若不一致会读到旧 640 ONNX，NNCF 报
`Check 'shape.compatible(ov::PartialShape(tensor->get_shape()))' failed ... model input (shape=[1,3,640,640])
and the tensor (shape=(1.3.512.512))`。正确做法：先手动 `YOLO(...).export(format='onnx', imgsz=512)`，
把产物拷到 `weights/best.onnx`，再用 `--skip-onnx` 跑 IR/INT8。

## 10. 下一步建议（按性价比排序）

1. **B1 召回是唯一卡点**：加 hard-negative/远距正样本挖掘（把 139 个未匹配 GT 帧 + 更远距离 bag 加入 train），
   或 640px 训练（B3 也是 6m 小目标，512 会丢细节）；再来 20 epoch 有希望把 B1 mAP50 从 0.63 拉到 0.8+。
2. 补 val：0–4 m 近距（1.5/3 m）+ 小板独立 holdout + 至少一个红方 bag，否则 S1 结论无法覆盖完整考核。
3. 若要立刻交付：512 INT8（5.04/6.09 ms）+ 现有 mAP 0.801 如实标注「B1 未达标」，速度项已过。
4. S2：用本模型的 4 角点喂 `solve/pnp.py`，重点排查角点顺序与斜视（6m）下的内缩补偿；39% 漏检帧需检测兜底策略。
