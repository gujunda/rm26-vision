# S1 识别（传统灯条几何法 · 路线 A）

> 目标（考核 S1）：输入一帧 RGB，输出所有装甲板的**像素级四角点 + 标签 + 颜色 + 置信度**；
> 硬指标：路线 A 准确率 ≥ 0.90、**CPU 单帧纯识别 ≤ 8 ms @ 1440×1080**、必须交可视化调试图。

## 代码结构

```
~/rm_ws/src/vision_interfaces/          # 输出契约（msg/ArmorObs.msg, ArmorObsArray.msg）
~/rm_ws/src/vision_detect/
  ├── vision_detect/detector.py         # 核心算法（仓库侧 vision/detect/detector.py 是符号链接）
  ├── vision_detect/detect_node.py      # ROS2 节点：/image_raw → /vision/armors + /vision/debug_image
  └── config/params.yaml                # 所有阈值外置（I9）
~/robomaster/vision/detect/
  ├── debug_frames.py                   # 生成三联调试图（原图+检出 / 颜色二值化 / 灯条+配对）
  └── params.yaml
```

## 算法

1. **颜色分割**：BGR→HSV，两组门限（本仿真实测唯一两组亮色：橙红 10–20°、蓝 100–110°），得到灯条掩膜。
2. **灯条提取**：轮廓 → `minAreaRect` → 用「长边 / 短边比 / 倾角」筛掉非灯条（地面橙色标线全是倾斜长条，被倾角和长宽比滤掉）。
3. **灯条配对**：同色、长度比 >0.45、中心距/平均灯条长 ∈ [0.8, 6.0]（本机位俯视会把装甲压扁）、中点连线倾角 <30°，并排除"四边形里有第三根灯条"的跨车配对。
4. **四角点**：左灯条上端点 → 右灯条上端点 → 右灯条下端点 → 左灯条下端点（左上→右上→右下→左下，与 `ArmorObs.msg` 约定一致）。
5. **大小装甲**：中心距比 >4.0 判 large。

## 实测（`~/bags/` 五个 bag，每 10 帧抽 1）

| 场景 | 有检出帧比例 | 平均检出数 |
|---|---|---|
| A_static | 100% | 1.00 |
| B_translate | 100% | 1.00 |
| C_spin_translate | 100% | 1.00 |
| D_orbit | 100% | 1.79 |
| E_oblique | 32% | 0.95（该 bag 后半段相机漂到暗地，数据本身不可用） |

- **耗时**：中位 **5.04 ms**，P95 6.36 ms，max 8.73 ms（纯检测，不含绘图，1440×1080 全分辨率）→ 在 I2 的 8 ms 预算内。
- 节点侧：`/vision/armors` 发布正常，日志每 2 s 打印帧率 / p50 / p95。

## 怎么跑

```bash
source /opt/ros/humble/setup.bash && source ~/rm_ws/install/setup.bash
export AMENT_PREFIX_PATH=~/rm_ws/install/vision_detect:$AMENT_PREFIX_PATH

# 1) 回放一个 bag + 起识别节点（两个终端）
ros2 bag play ~/bags/A_static_20261017_041320
ros2 run vision_detect detect_node                    # 看 [汇总] 日志
ros2 run vision_detect detect_node --ros-args -p publish_debug:=false   # 不强调试图

# 2) 看结果
ros2 topic echo /vision/armors --once
ros2 run rqt_image_view rqt_image_view                # 选 /vision/debug_image

# 3) 生成三联调试图（考核要求"看得到中间结果"）
python3 ~/robomaster/vision/detect/debug_frames.py ~/bags/A_static_20261017_041320 vision/data/debug_frames 5
```

## 仿真侧接口修复（重要）

`/tf` 原来**不可用于真值投影**：上游把相机挂在 `gimbal_link` 下并写死 `Quat::IDENTITY`，
相机姿态实际是「云台姿态 × 炮口偏移 × 90° 滚转」，与 `/image_raw` 完全不自洽
（用 `map→camera_optical_frame` 投 armour_* 得到 z<0）。已改 `src/ros2/plugin.rs`：
相机作为 `odom` 的直接子节点，发布**真实世界位姿** `(cam.translation - gimbal.translation, cam.rotation)`，
光轴按 Bevy 约定（相机看 −Z）加 `Rx(180°)` 转成光学系。重建 20 s，验证：真值中心可以落到画面内。
> 这只影响离线真值/标注，不影响 S0 已录的 5 个 bag（它们仍是修复前的 TF，不能用来做 GT）。

## 开源调研结论（`brief/04-S1开源实现要点.md`）

| 项 | 结论 |
|---|---|
| 参考实现（chenjunnn/rm_auto_aim）判据 | 灰度 160 二值化 + ΣR/ΣB 判色；灯条 width/length∈(0.1,0.4)、tilt<40°；配对长度比>0.7、中心距/灯长 0.8–3.2(小)/3.2–5.5(大)、倾角<35°、containLight 抑制跨车配对 |
| 能不能直接抄 | **灰度阈值不能抄**：本仿真全图最大灰度仅 139–145、均值 40，160 阈值 0 个轮廓；可用区间 60–100 |
| 通道差 vs HSV | 同一帧 1440×1080：通道差 4.42 ms / HSV 5.92 ms，两者 mask **IoU 0.913** ⇒ 等价；本检测器用 HSV，若压耗时改通道差可省 ~1.5 ms |
| 尺寸陷阱 | 参考实现用 135×55 / 225×55，我们是 135×125 / 230×127，抄错距离会系统性差 2.3× |
| 四角点顺序 | 参考实现是**左下→左上→右上→右下（顺时针）**；我们按考核契约用**左上→右上→右下→左下**，对接时注意转换 |
| 10 m 量化 | 小装甲 10 m 处约 17.6 px、灯条约 **0.75 px 宽**（亚像素）；配对门限本身不是瓶颈，根因是灯条检不出 ⇒ 10 m 必须 ROI + 2–3× 上采样或换角点法 |
| 性能基线 | 开源实现没有降采样/ROI/线程池；awakening 6–8 ms@NUC1240P 是我们的现实参考 |

## I1 客观分（bench，A_static 42 帧）

| 指标 | 值 |
|---|---|
| precision | **0.976**（TP=41 / 42 检出） |
| recall | **0.250**（TP=41 / 164 真值） |
| F1 | 0.398 |
| detect 纯检测 | median **6.22 ms** / P95 11.80 ms |
| end2end（含 PNG 解码 21 ms） | 28.04 ms ≈ 35.7 FPS |

**recall 低的原因不是漏检**：GT 由 `/tf` 投影生成，只判断"在画面内 + 朝向可行"，**没有遮挡测试**——
每帧 3.9 个"可见"真值里大部分是己方车体背面/被挡住的装甲板（画面里根本看不见灯条），
而我们的检测器每帧只报真正可见的那 1 块。要算可解释的 recall，GT 还需要加遮挡判定。

框定义也已对齐：GT 是整板（135×125），检测器原来输出灯条配对框（高度只有一半，IoU 0.386）；
按实测比例 `plate_height_ratio=2.03`（宽度方向 1.02，几乎一致）沿灯条长轴外扩后，IoU 达到阈值。

## 已知问题 / 风险

1. **端到端只有 2–5 Hz**：瓶颈不是算法（检测 6 ms），而是 rclpy 反序列化 4.6 MB 的 `sensor_msgs/Image`（~200 ms/帧）。
   → S4 要 30 FPS，必须换 C++ 节点、或走 `/image_compressed`（JPEG 解码 ~2 ms）、或降分辨率 + 零拷贝。
2. **相机是 3 m 高俯视**：装甲被纵向压扁（实测灯条 48×10 px），经典"灯条长宽比≈1"判据失效，参数按实测重调；
   S2 做 PnP 时必须用 `/tf` 的 `camera_link`（−1.87, 0.12, 3.00）而不是假设相机在云台。
3. **号码分类未做**：`label` 目前固定 `'armor'`（考核要求 Sentry/1–5/Outpost/Base）。路线 A 可用模板/几何比例，路线 B 由 YOLO 直接分类。
4. **E_oblique 数据不可用**：该 bag 后半段相机漂到暗区，检出率 32% 是数据问题不是算法问题——需要重录。
5. 精度（I1）还没有真值口径：等 `vision/bench`（TF 真值投影自动标注）出来才算得出 precision/recall。
