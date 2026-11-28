# S2 —— PnP 测距 / 测角

> 本阶段的目标：从检测出的 4 角点 + 已知板尺寸，解出装甲板相对相机的距离、方位角、俯仰角。门槛：距离 ≤5%、横向角 ≤1°。

## 结论

| 场景 | 距离误差（中位） | 角度误差 | 判定 |
|---|---|---|---|
| 1.5 m 小板 | **0.9%** | 0.27° | ✅ |
| 3 m 小板 | **1.17%** | 0.03° | ✅ |
| 6 m 小板 | **2.72%** | 0.03° | ✅ |
| 10 m 大板 | 9.52% | — | ❌（目标只有 ~30px，关键点精度不够） |
| 10 m 小板 | 0 检出 | — | ❌（S1 在 10 m 丢目标，S2 无从解算） |

距离误差在中近距（≤6 m）有 2–5 倍富余。离群主要出现在 10 m：板宽 135 mm 在 10 m 处只有 7.8 px，
角点量化误差直接放大成距离误差。

## 契约（已进 `ArmorObs.msg`）

```
float32 dist    # 板中心到相机光心距离（米），nan = 解算失败
float32 yaw     # 方位角 atan2(tx, tz)，弧度，板在相机右方为正
float32 pitch   # 俯仰角 atan2(-ty, tz)，弧度，板在相机上方为正
```

`detect_node` 每帧调用 `vision/solve/pnp.py::solve_armor_pose`，小装甲 135×125 mm、大装甲 230×127 mm，
内参默认 `fx=fy=1303.675, cx=720, cy=540`（与 bag `/camera_info` 逐位一致），重投影 >5 px 直接写 `nan`。

## 一个必须知道的 GT 口径问题

`/tf` 里 `armor_*` 坐标系的原点**不在渲染出来的装甲板几何中心**，实测 `gt_t − pnp_t` 是个**常量**
（约 1 mm / 42 mm / 33–65 mm）。1.28 m 处 42 mm 就是 1.9°——不标定的话角度天然"超差"。

标定方法是构造 canonical 板基（由 tf 旋转得到），在这个基下算偏移量，跨型号、跨距离一致。
**这不是 PnP 参数问题**：把 `plate_height_ratio` 从 2.03 改到 2.25 只会让误差更大。

## 复现

```bash
# 端到端验证（需要 bag + 可用的 ROS2 环境）
python3 ros_ws/src/vision_detect/tools/s2_validate.py --bag ~/bags/M01_20261127_224423
# 离线蒙特卡洛（不需要 bag）
python3 -c "from vision.solve.pnp import *; print(monte_carlo(n=2000))"
```

## 相关文件

- `vision/solve/pnp.py` —— IPPE 解算（矩形，`SOLVEPNP_IPPE` 而非 `IPPE_SQUARE`，后者按正方形假设会在 3 m 解成 0.34 m）
- `ros_ws/src/vision_detect/S2-验证报告.md` —— 完整验证与标定报告
- `ros_ws/src/vision_detect/tools/s2_validate.py` —— 验证脚本
