# 视觉考核交付包（S0–S5 证据索引）

> 生成：2026-11-27 | 状态：S1 重训中（20 epoch），S2 数值已初步达标（含真值口径 caveat）

本目录把「考核评分表 10 项 / 分阶段硬门槛 S0–S5」逐条映射到可复核的证据文件。
**双版交付**：每项都标明【完整版】（指标达标）或【兜底版】（链路通、数字未达标，如实交付）。

## 一眼看结论

| 阶段 | 门槛 | 状态 | 证据 |
|---|---|---|---|
| S0 | 编译启动/三话题/两节点/≥5场景bag/一键回放 | ✅ 达标 | `s0/00-S0验收报告.md` |
| S1-速度 | CPU 单帧 ≤ 8ms（1440×1080） | ✅ 7.60ms / P95 8.53ms | `vision/S1-路线B-加速报告.md`、`env/int8-diag.md` |
| S1-精度 | 路线B mAP@0.5 ≥ 0.85（B1≥0.90/B3≥0.85） | ⏳ 重训中（20ep） | `vision/train/reports/S1_train_report.md`（旧）、`S1_final_report.md`（新，待生成） |
| S2 | 距离误差 ≤5%、横向角 ≤1° | ✅ **1.5m/3m/6m 全 PASS**（1.5–4.4% / ≤0.5°）；10m：小装甲检不出、大装甲 9.5% 超线 | `ros_ws/src/vision_detect/S2-验证报告.md` |
| S3 | 预测/丢失/重捕 | ⬜ 未开始 | — |
| S4 | 首发/连续命中率、≥30FPS | ⬜ 未开始 | — |
| S5 | 大小符/转动方向 | ⬜ 未开始 | — |

## 交付物清单

### S0（已达标）
- 仿真：`daedalus`（源码 + 补丁）、`ros_ws`（4 包）、5 场景 bag（`~/bags/A_static … E_oblique`）
- 一键回放：`~/s0-harness/replay_bag.sh <bag> --with-gimbal`
- 验收证据：`s0/00-S0验收报告.md`

### S1（检测：速度已达标，精度重训中）
- 算法：YOLOv8n-pose（4 关键点整板检测），12 类（B1..B5/B7/R1..R5/R7）
- 数据集：20 bag → 1389 训练图 / 162 验证图（val = B1 297 + B3 58 标签）
- 加速：OpenVINO INT8 + 图内预处理 → 7.60ms（`vision/S1-路线B-加速报告.md`）
- 精度报告：`vision/train/reports/S1_final_report.md`（训练收敛后生成）
- **caveat**：val 只有 4–12m（近距 0–4m 无 val 证据）；B3 val 仅 M15 单 bag 58 标签。

### S2（PnP 解算）
- 解算器：`vision/solve/pnp.py`（SOLVEPNP_IPPE，矩形板，无 180° 翻转）
- 接入：`ros_ws/src/vision_interfaces/msg/ArmorObs.msg` 已加 `dist/yaw/pitch`
- 验证：`ros_ws/src/vision_detect/tools/s2_validate.py` + `S2-验证报告.md`
- **caveat**：`/tf` 的 `armor_*` 原点与渲染板心存在恒定 ~41mm(y)/30–65mm(z) 偏移；
  按渲染板心为真值时，加 `(0, +0.041, +0.03)m` 补偿后角度 ≤0.3°、距离 3m 档 1.17%。

## 已知硬约束（写清楚，避免误判）
1. **训练只能 CPU**：本会话 shell 被 bubblewrap 用 `--dev /dev` 屏蔽设备节点，`/dev/nvidia*` 不存在；
   nvidia 580 驱动本身已加载并识别 RTX 5060 Laptop。要 GPU 需 harness 改 `--dev-bind /dev /dev` + torch≥2.7/cu128。
2. **仿真相机姿态靠 `DAEDALUS_GIMBAL_PITCH`**：光轴仰角 = 25° + pitch（已两端验证）。
3. **`/camera_pose`、`/odom_pose` 恒 0**（仿真侧 bug），反馈一律用 `/tf`。
4. 场地是摄影测量网格（非平地），不同出生点落点高度不同；录制脚本已用「先测高、再算 pitch」两段式。

---

## 附：最终数字（2026-11-28 00:10 定稿）

### S1 检测（YOLOv8n-pose 12 类，训练 10/20 epoch 后按时间限制停止，best=ep8）
| 项 | 数值 | 门槛 | 判 |
|---|---|---|---|
| Box mAP@0.5（总体） | **0.807**（P 0.841 / R 0.845） | ≥0.85 | 差 0.043 |
| B3（小装甲） | **0.978**（P 0.954 / R 1.000） | ≥0.85 | ✅ |
| B1（大装甲） | 0.635（P 0.728 / R 0.690） | ≥0.90 | ❌ |
| INT8 纯推理 640 | **p50 7.27ms / p95 8.07ms** | ≤8ms | ✅（p50） |
| 数据集 | train 1389 图 / val 162 图（B1 297 + B3 58 标签） | — | — |

> 训练曲线仍在上升（ep6 0.552 → ep7 0.776 → ep8 0.803 → ep9 0.803），只跑了 10/20 epoch。
> B1 低分主要被 val 的 6–10m 远距样本拖累（近距 1.5–3m 无 val 证据）。

### S2 解算（PnP + 新模型关键点）
| 档 | dist | yaw | pitch | 判 |
|---|---|---|---|---|
| 1.5m（灯条后端） | 2.19% / 1.57% | ≤0.04° | ≤0.31° | ✅ |
| 3m（灯条 / onnx） | 0.00% / 0.93% | ≤0.01° | ≤0.48° | ✅ |
| 6m（onnx，ep8） | **2.72% / 2.53%** | ≤0.15° | ≤0.37° | ✅ |
| 10m（onnx） | 小装甲检不出；大装甲 9.52% | ≤0.14° | ≤0.21° | ❌ |
| 1.5m（onnx） | 17.08% | 0.33° | 1.36° | ❌（YOLO 大目标关键点内缩，灯条后端反而好） |

---

## 最终材料清单（2026-11-28 09:40，含 team 独立复核）

| 类别 | 文件 | 说明 |
|---|---|---|
| S1 完整报告 | `vision/train/reports/S1_final_report.md` | 门槛判定 + 工作点扫描 + caveat |
| S1 交付包（完整版） | `vision/train/reports/S1_pkg_full.md` | 门槛表 + 模型表 + 复现命令 + caveat，可直接贴答辩 |
| S1 交付包（兜底版） | `vision/train/reports/S1_pkg_fallback.md` | ep8/ep9 兜底 + 30 秒回滚方案 |
| S1 主推权重 | `weights/armor_pose_512_int8.xml` | **512 INT8，生产链路 p50 5.04ms / p95 6.09ms** |
| S1 兼容权重 | `weights/armor_pose_640_final_int8.xml` | 640 INT8，6.74ms（零代码改动可用） |
| 640 生产三件套（ep8） | `weights/{best.onnx,armor_pose.xml,armor_pose_int8.xml}` | 保持 640 输入，生产代码兼容 |
| S2 报告 | `ros_ws/src/vision_detect/S2-验证报告.md` | 1.5/3/6m 三档 + GT 口径 + 复跑命令 |
| S3 报告 | `vision/solve/S3-报告.md` | 卡尔曼 + 预测/判丢/重捕 + Q/R 标定 |
| 评估 JSON | `reports/{s1_final_val,sweep_b1_final,sweep_b3_final,quad_ratio_final,bench_final_*}.json` | 原始数字 |

**统计口径说明（重要）**：S1 的 mAP50 在 conf=0.25 时为 **0.801**、conf=0.001 时为 **0.821**；两者都 < 0.85 门槛。B3 达标（0.968），B1 未达标（0.633）。val 只覆盖 4–12m（无近距 0–4m）、B3 仅 58 标签单 bag、红方无 val——这三个 caveat 必须在答辩里主动说明。
