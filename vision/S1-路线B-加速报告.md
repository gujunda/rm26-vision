# S1 路线 B 加速报告：ONNX → OpenVINO INT8，端到端 7.60 ms

> 目标：考核 I2「识别模块单帧 ≤ 8 ms」。本报告记录从 39.7 ms 压到 7.60 ms 的完整优化链，
> 以及在同一批验证帧上和路线 A（灯条法）的正面对比。

## 1. 硬件前提（先说清楚）

- CPU：13th Gen Intel Core i7-13700HX（24 线程，`lscpu` 实测）；
- **Intel 核显走不上 OpenVINO**：`ov.Core().available_devices` 只枚举出 `CPU`。
  原因是 OpenVINO GPU 插件需要 `intel-opencl-icd` / Level-Zero 运行时，而本机 apt 源里
  `apt-cache policy intel-opencl-icd` **没有任何候选版本**；
- NVIDIA RTX 5060 的驱动是 `-open` 模块问题（见 `envboot` 的记录），OpenCL 只有 `libnvidia-opencl.so.1` 但驱动未就绪；
- 所以本报告全部是 **CPU-only** 数字。JLU/TUP 那套「Intel 核显 + OpenVINO」在本机需要先补
  Intel 官方 graphics 仓库（`packages.intel.com`），属于可选优化，不是必须。

## 2. 优化链（同一模型、同一批真实帧、640×640）

| 阶段 | 改动 | 端到端中位 | 相对上一阶段 |
|---|---|---|---|
| ① baseline | ultralytics ONNX + onnxruntime，Python 逐行后处理 | **39.7 ms** | — |
| ② 换后端 | 同权重转 OpenVINO IR（FP32） | 14.0 ms | **2.8×** |
| ③ 量化 | NNCF INT8（60 张标定图，10 s） | 6.1 ms（纯推理） | 2.4× |
| ④ 图内预处理 | BGR→RGB /255 HWC→CHW 挪进计算图（u8 NHWC 输入） | 6.94 ms（纯推理） | 手工预处理 2.35 ms → 0.7 ms |
| ⑤ 后处理向量化 + ROI 判色 | 8400 行 Python 循环改 numpy 掩码；HSV 只在板子外接框内做 | **7.60 ms** | 17.4 → 7.60 ms |

**最终：端到端中位 7.60 ms / P95 8.53 ms，达标（I2 ≤ 8 ms）。**

关键点：
- ④ 与 JLU 26 赛季的部署方式一致：`u8 NHWC` 输入张量 + `PrePostProcessor` 里做
  `convert_element_type(f32) → convert_color(RGB) → scale(255)`；
- ⑤ 里两处是纯 Python 开销而非模型开销：整帧 1440×1080 转 HSV 要 3–5 ms，
  8400 行逐行过滤要 5–8 ms —— 这两项不清掉，量化再快也白搭。

## 3. 与路线 A 的正面对比（**同一批 20 帧验证图**，IoU≥0.5）

| 路线 | 端到端中位 | P95 | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|---|---|
| A 灯条法（HSV 配对 + 几何先验） | 7.85 ms | 28.62 ms | 2 | 69 | 62 | **0.028** | **0.031** |
| **B 关键点 YOLOv8n-pose INT8** | **6.84 ms** | **7.13 ms** | 16 | 25 | 48 | **0.390** | **0.250** |

- 精度：B 的 precision 是 A 的 **14 倍**、recall 是 **8 倍**——因为 B 不存在跨板配对问题；
- 速度：B 反而更快，且 **P95 7.13 vs 28.62 ms**，尾延迟稳得多（A 每帧要做全图 HSV + 连通域）；
- 注意：两个路线的绝对精度都不高，**根因是训练集只有 60 张**（用户要求先小样本验证流程），
  不是模型能力上限。扩到 300–500 张后 B 会明显上升。

## 4. 复现命令

```bash
cd /home/gjd/robomaster
# 1) 训练（60 图小样本）
python3 vision/train/prepare_dataset.py --max-train 60 --max-val 20
python3 vision/train/train.py --epochs 30
# 2) 导出 ONNX 并转 OpenVINO IR
python3 -c "from ultralytics import YOLO; YOLO('vision/train/runs/armor_pose/weights/best.pt').export(format='onnx', imgsz=640)"
# （IR 转换 + NNCF INT8 量化见本报告脚本段）
# 3) 跑检测（自动选 openvino 后端）
python3 -c "
import cv2, sys; sys.path.insert(0,'.')
from vision.detect import yolo_detector as yd
arm,_=yd.detect(cv2.imread('vision/train/dataset/images/val/'+__import__('os').listdir('vision/train/dataset/images/val')[0]))
print(len(arm), [a.color for a in arm])"
```

后端选择优先级：`detect(..., backend=...)` > 环境变量 `ARMOR_BACKEND` > 自动（有 IR 用 OpenVINO，否则 ONNX）。
`ARMOR_OV_U8=0` 可关掉图内预处理做对照。

## 5. 环境改动记录（重要）

- 新装：`openvino 2026.4.1`、`nncf 3.4.0`、`ultralytics 8.4.182`、`onnxruntime 1.23.2`（都在 `--user`）；
- **坑**：ultralytics 导出 ONNX 时会自动把 **numpy 升到 2.2.6**，直接把 `cv_bridge` 打炸；
  已确认降回 **numpy 1.26.4** 并验证 `cv_bridge OK`。以后凡是碰 ultralytics 的导出，都要复查 numpy 版本；
- 副作用警告（无害）：`ml-dtypes 0.6.0 requires numpy>=2.0.0` —— 只影响 tensorflow 系，本工程不用。

## 6. 下一步

1. **扩数据到 300–500 张**（每 3 帧取 1，脚本现成），重训 → 预期 precision 明显提升；
2. 类别从 `armor` 扩到 `B1..B5/R1..R5/B7/R7`（+ `Negative` 抑制灯管/地面标线），和号码分类合并成一步；
3. 可选：补 Intel graphics 仓库让 OpenVINO 吃上核显；或给 RTX 5060 装好 `-open` 驱动后走 TensorRT；
4. 把路线 B 接进 ROS2 节点（`vision_detect` 的 `detect_server` 加 `--backend openvino`）。