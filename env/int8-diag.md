# INT8 精度损失定位（60 帧 val 集，OpenVINO CPU，IoU≥0.5 同口径）

复现：`python3 vision/eval/bench_compare.py --specs B-ov-fp32 B-ov-int8` → TP/FP/FN 与 captain 数字完全一致
（FP32 164/37/33，INT8 161/56/36）；本机因 CPU 被占，时延 29.3/14.1 ms（精度数字不受影响）。

## 1) 同一目标的角点偏差（px）

| 口径 | n | 中位 | P10 | P95 | max |
|---|---|---|---|---|---|
| 两模型互相匹配的全部配对 | 192 | 1.635 | 0.997 | 4.067 | 10.72 |
| **同一 GT 的真目标配对** | 145 | **1.626** | 1.000 | **3.897** | 10.72 |

- 角点框面积比（INT8/FP32）中位 **1.007**，径向位移均值 **+0.21 px**（正值=向外）→ **没有整体内缩**。
- 结论：角点噪声 ~1–2 px，P95 <4 px；10.7 px 是远距离小目标单点离群。

## 2) raw score 分布（同一真目标配对，n=145）

| | 中位 | P10 |
|---|---|---|
| FP32 | 0.769 | 0.610 |
| INT8 | 0.770 | 0.574 |
| Δ(FP32−INT8) | **0.000** | −0.034 |

→ **score 没有被压到 0.25 阈值附近**；INT8 的 FP 中位 score 0.555、重复框 0.881，不是阈值卡边界造成。

## 3) INT8 多出的 FP 归因（56 个）

| 类别 | FP32 | INT8 |
|---|---|---|
| 重复框（与自己的 TP 角点框 IoU≥0.5） | 0 | **19** |
| near-miss（与 GT IoU 0.25–0.5） | 28 | 33 |
| spurious（<0.25） | 9 | 4 |
| 合计 | 37 | 56 |

19 个重复框分布在 19 帧（A_3m 11、A_sweep2 5、A_sweep 1、TEST_GT 2），每帧 1 个，score 中位 0.881。

**机制**（以 A_3m…000002 为例）：同一块装甲出现两个预测，score 0.882 / 0.849；
两个模型 bbox 的 IoU = **0.41 < NMS 阈值 0.45**（量化把 bbox 回归推歪），但两者**角点框 IoU = 0.74**（落在同一块板上）→
bbox-NMS 放行、角点空间重复。所以问题不在角点、不在 score，在 **bbox 回归与关键点回归在 INT8 下不一致**。

## 4) 修复验证：对角点框再做一次 NMS（IoU 0.5，5 行，不改模型）

| | TP | FP | FN | P | R |
|---|---|---|---|---|---|
| FP32 原始 | 164 | 37 | 33 | 0.816 | 0.832 |
| INT8 原始 | 161 | 56 | 36 | 0.742 | 0.817 |
| **INT8 + 角点框 NMS** | **161** | **33** | **36** | **0.830** | **0.817** |
| FP32 + 角点框 NMS | 164 | 37 | 33 | 0.816 | 0.832（无影响） |

INT8 修完后 P 比 FP32 还高 1.4pt，R 低 1.5pt；少掉的 3 个 TP 都是远距离小目标在 IoU 0.40–0.50 边界（如
A_sweep_133617__000078 的 gt3：INT8 IoU 0.405 vs FP32 0.50），属阈值边界噪声，不是系统性退化。

## 结论

**INT8 可以作为主线**（7.6 ms）：损失来自 19 个 bbox/关键点不一致造成的重复框，加一次角点框 NMS 即可回到
P=0.830 / R=0.817（FP32 为 0.816/0.832）。GPU FP32 空载 ~15.6 ms（负载下 29 ms），达不到 8 ms 预算，FP16 更慢。

建议补丁（vision/detect/yolo_detector.py，detect() 末尾、`armors.sort(...)` 之前）：

```python
# 角点框 NMS：INT8 下 bbox 回归与关键点不一致会产生重复框，bbox-NMS 拦不住
if len(armors) > 1:
    order = sorted(range(len(armors)), key=lambda i: -armors[i].score)
    keep = []
    for i in order:
        if all(iou_corner(armors[i].corners, armors[j].corners) < 0.5 for j in keep):
            keep.append(i)
    armors = [armors[i] for i in keep]
```

配套 `iou_corner` 用 min/max 外接框计算即可；FP32 路径实测不受影响。
