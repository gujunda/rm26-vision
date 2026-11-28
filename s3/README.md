# S3 —— 跟踪与预测

> 本阶段的目标：把逐帧检测变成连续目标，能预测未来位置、能判断"目标丢了"、能在遮挡后快速重捕。
> 门槛：100 ms 预测误差 ≤ 0.08 m、丢失判定 ≤ 30 ms 触发、遮挡 0.5 s 后 ≤ 50 ms 重捕。

## 结论

| 指标 | 要求 | 实测（`/tf` 真值 + 0.5 s 遮挡注入） | 判定 |
|---|---|---|---|
| 100 ms 位置预测 | ≤ 80 mm | 中位 **41.0–45.5 mm**，P90 61.8–66.3 mm | ✅ |
| 丢失判定延迟 | ≤ 30 ms | **0 ms**（首帧无观测即判丢） | ✅ |
| 遮挡 0.5 s 后重捕 | ≤ 50 ms | **0 ms**（重捕门限内首帧即恢复） | ✅ |
| `distance = -1.0` 标记 | 判丢时输出 | 判丢帧 `predicted = None`、`distance = -1.0` | ✅ |

## 算法

世界系匀速卡尔曼滤波，状态 `x = [px, py, pz, vx, vy, vz]ᵀ`：

```
F(dt) = [[I, dt·I], [0, I]]                        匀速模型
Q(dt) = q · [[dt³/3·I, dt²/2·I], [dt²/2·I, dt·I]]   连续白噪声加速度（jerk）模型
R     = r²·I                                       观测噪声（PnP 世界系位置）
```

- **时间由 bag 时间戳驱动**（`stamp`），所以 `dt` 是真实的，不依赖图像帧率。
- **门限**：跟踪中 χ²(3, 0.999) = 16.27；判丢后重捕放宽到 30.0，超出即视为漏检、不更新状态。
- **判丢口径**：`max_miss = 1`，连续 1 帧无有效观测即判丢（对应 brief/02 里"滤波判丢时输出禁止虚假预测"）。
- **Q/R 标定**：R 取静止时残差 MAD（0.02 m），Q 取匀速 + 加速扫参（0.5），另有 `calibrate_q_r()` 可现场标。

## 复现

```bash
# 用 bag 里的 /tf 真值做回放验证（含 0.5 s 遮挡注入）
python3 vision/solve/s3_validate.py --source tf --dropout
# 合成轨迹自检（不需要 bag）
python3 vision/solve/tracker.py selftest
```

## 相关文件

- `vision/solve/tracker.py` —— 卡尔曼跟踪器（`update()` / `predict()` / `calibrate_q_r()` / `selftest()`）
- `vision/solve/s3_validate.py` —— 回放验证脚本（`--source tf|det`、`--dropout`、`--check`）
- `vision/solve/S3-报告.md` —— 完整报告（含每段 bag 的分组数据与 Q/R 标定过程）
