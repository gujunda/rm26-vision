# S1 兜底材料（训练中快照 · ep8/ep9）

> 用途：若最终 20ep 权重不可用（文件损坏/需回滚/交付时间窗关闭），用本版数字与模型顶上。
> **不是最终口径**：最终口径见 `S1_pkg_full.md` / `S1_final_report.md`。

## 1. 什么时候用这版

- 最终 INT8 部署件出问题（精度异常、加载失败）需要立刻回滚；
- 交付要求「当时能跑的最快模型」而不在乎最后 1–2 个 mAP 点；
- 需要说明「训练中就有可用产出」的答辩叙事。

## 2. 兜底模型与实测

| 项 | 数值 | 文件 |
|---|---|---|
| 权重（ep8 best） | Box P 0.841 / R 0.845 / mAP50 0.803；Pose mAP50 0.803 | `vision/train/reports/final_ep8_best.pt` |
| 权重（ep9 末尾/resume 起点） | Box P 0.937 / R 0.759 / mAP50 0.803；Pose mAP50 0.818 | `vision/train/reports/ep9_last.pt` |
| INT8@640（ep8） | **p50 6.30 ms / p95 7.50 ms**（静默测；训练中曾 7.83/9.29）；P 0.756 / R 0.707（162 帧生产链路） | `weights/armor_pose_int8.xml`(+`.bin`)，备份 `armor_pose_int8_640_ep8.xml/.bin` |
| FP32 IR@640（ep8） | — | `weights/armor_pose.xml`(+`.bin`)，备份 `armor_pose_640_ep8.xml/.bin` |
| ONNX@640（ep8） | — | `weights/best.onnx`（12675573 B），备份 `best_640_ep8.onnx` |
| 旧单类模型基线（对照） | p50 7.60 / p95 8.53 ms | `legacy_oct21_best.pt` |

bench 数据：`vision/train/reports/bench_ep8_int8_640.json`。
（ep8 的 P/R 是生产口径：类无关、GT 用 4 关键点外接框、含默认 conf 过滤；ep8 的 mAP 是训练内 val 监测值。）

## 3. 兜底版能说什么 / 不能说什么

能说：
- 检测链路已跑通 12 类头 + 4 关键点，端到端 **6.30 ms（p50）/ 7.50 ms（p95）**，优于 7.60/8.53 基线；
- B3 小装甲在中远距已可稳定检出（M15 6m 斜视 58/58）；
- 训练在 CPU-only 下 3.6 min/epoch，20 epoch 可完成。

不能说（会被追问）：
- 不能说 B1 P/R ≥ 0.90 或 mAP50 ≥ 0.85；
- 不能说 12 类全覆盖（实际只有 B1/B3 有正样本）；
- 不能把 ep8/ep9 的速度数字当「最终模型」数字（最终 INT8@512 是 5.04/6.09 ms，更好）。

## 4. 回滚操作（30 秒）

```bash
W=vision/train/runs/armor_pose/weights
cp $W/armor_pose_int8_640_ep8.xml $W/armor_pose_int8.xml
cp $W/armor_pose_int8_640_ep8.bin $W/armor_pose_int8.bin
# 生产 DEFAULT_OV=weights/armor_pose_int8.xml 即回到 ep8 640 版（6.30 ms）
```

## 5. 与最终版的差异（写进对比表）

| 指标 | 兜底 ep8 INT8@640 | 最终 INT8@512 |
|---|---|---|
| 延迟 p50 / p95 | 6.30 / 7.50 ms | **5.04 / 6.09 ms** |
| 生产口径 P / R | 0.756 / 0.707 | 0.850 / 0.589 |
| val mAP50（B1/B3 均值） | 0.803（训练内监测） | 0.801（独立 val） |
| B1 P/R | 未单独评 | 0.755 / 0.684 |
| B3 P/R | 未单独评 | 0.967 / 1.000 |

注：最终版 R 更低是生产链路默认 conf 过滤 + 模型更偏向 B3 造成，不代表最终模型更差；mAP 两者相当。
