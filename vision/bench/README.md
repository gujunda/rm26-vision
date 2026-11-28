# vision/bench —— 检测基准（怎么跑 / 输出什么 / 数值怎么看）

**怎么跑**：`bash vision/data/export_frames.sh --bag ~/bags/<bag> --stride 5` → `bash vision/data/autolabel_tf.sh --frames vision/data/frames/<bag>` → `bash vision/bench/bench_detect.sh --detector <模块:函数> --labels vision/data/frames/<bag>/labels.json`。
**输出什么**：控制台一张表（TP/FP/FN、precision/recall/F1、decode/detect/end2end 的 median+P95 与帧率）+ `vision/bench/results/<时间戳>.json`（含逐帧 gt/det/tp 数）。
**数值怎么看**：`precision=TP/(TP+FP)`（检测出的框里有多少是真的）、`recall=TP/(TP+FN)`（真值里有多少被检出）、`F1` 两者调和；IoU≥0.5 算 TP；`ignore=true` 的 GT（出画/背面/遮挡/标定低置信）不参与评分。**看性能先看 detect median/P95，再看 end2end**——两者差一个解码成本。

---

## 细节（避免误读）

### 1. 计时口径（重要）
- `decode` = `cv2.imread` 一张 1440×1080 PNG 的时间（本机 ~21ms median，p95 ~23ms）。
- `detect` = 纯检测器调用（不含读图/画图）；`end2end = decode + detect`。
- 本机实测：PNG 解码是瓶颈，end2end ≈ 48 FPS（decode 21ms + detect 0.05ms，oracle 检测器）。
- 如果数据来自 bag 直接反序列化（rclpy），解码成本与 PNG 不同（信息者实测 ~6ms/帧，端到端 2–5Hz）；两种口径不要混着比。

### 2. GT 来源与限制（必读）
- GT 由 `vision/data/autolabel_tf.py` 从 `/tf` 的 `armor_*` 投影生成，尺寸 small 135×125mm / large 230×127mm。
- **bag 里 `camera_link` 的姿态是假的**（`src/ros2/plugin.rs:199` 写死 `Quat::IDENTITY`），所以：
  - `--camera-source tf` 只对 **Robot 视角**录的数据成立；
  - 现有 5 个 bag 是第三人称跟随视角，autolabel 自动切到 `thirdperson`（用仿真器源码几何重建相机，标 `experimental=true`，标定分数过低时该帧全部标 `ignore_reason=camera_low_confidence`）。
- 颜色（红/蓝）是从板区域最亮 10% 像素的 RGB 均值判的；3–10m 时灯条只有几像素，很多帧只能是 `unknown`（宁缺毋滥，不硬判）。

### 3. 自检
```bash
bash vision/bench/bench_detect.sh --selftest           # 3 个固定用例验证 IoU/指标代码
bash vision/bench/bench_detect.sh \
  --detector vision.bench.oracle_detector:detect \
  --labels vision/data/frames/A_static/labels.json     # GT 当检测器：应得 P=R=F1=1.0
```

### 4. 接自己的检测器
在 `vision/detect/` 里实现（不要改本目录）：
```python
def detect(img_bgr, cfg):
    # 返回 [{"bbox":[x1,y1,x2,y2], "cls":"small"|"large", "color":"red"|"blue", "conf":0.9}, ...]
    ...
```
然后 `--detector vision.detect.detector:detect`。`cfg` 里会带 `frame_index / meta / gt / width / height`（检测器可忽略）。

---

## 实测记录（2026-10-18，A_static，42 帧）

| 检测器 | detect median/P95 | decode median | end2end | P/R/F1 |
|---|---|---|---|---|
| `vision.bench.oracle_detector`（GT 当检测器，自检） | 0.05 / 0.08 ms | 21.1 ms | 21.2 ms（47 FPS） | 1.00 / 1.00 / 1.00 |
| `vision.detect.detector`（Lead 的灯条几何法） | 7.63 / 11.20 ms | 21.7 ms | 29.2 ms（34 FPS） | 0 / 0 / 0（TP=0） |

**TP=0 的原因不是检测器跑不动，而是框的定义不一致**（已用单帧核对）：
- 本 bench 的 GT 是**整块装甲板外框**（small 135×125mm，来自 /tf + 尺寸参数）；
- `vision.detect.detector` 输出的是**灯条配对框**（高度 ≈ 灯条长 56mm ≈ 板高 125mm 的 45%）；
- 同一块板：GT `[694.9,601.0,745.0,633.7]` vs 检测 `[703,609,752,625.1]` → **IoU=0.386**，宽度几乎一致、高度只有一半。
- 处理方式（二选一，**不要**偷偷把 IoU 阈值降到 0.3）：
  1) 检测器把灯条框按板尺寸外扩（宽 ×135/灯条间距、高 ×125/灯条长）；
  2) 或者 bench 增加 `--gt-box plate|lightbar`，用同一套定义比较。
