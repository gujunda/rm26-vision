# S1 12类 armor-pose 训练结果（t2，deadline 23:35 快照）

## 结论（如实）
**S1 精度门槛未达标**。deadline 时训练只跑到 epoch 3/8（快照 ep3），mAP@0.5=0.343，
B1 在工作点 P=0.944 时 R 仅 0.119。这是"算力不够 → 严重欠训"，不是数据/标签坏了：
mAP50 每 epoch 仍在陡升（0.052 → 0.169 → 0.343），曲线没有收敛迹象。

## 训练配置（实际跑的那个 run）
- 启动：`python3 vision/train/train.py --epochs 25 ...` 被我第一次尝试用掉；最终生效的是
  `log/train_s1_512.log` 的 **512/8ep/batch16/workers8**，project=`vision/train/runs/armor_pose`
- 数据：`vision/train/data.yaml` → train 1487 图 / 3450 目标；val 64 图 / 143 目标（全 B1）
- 类别：train 只有 B1=1808、B3=1320、R3=322 有正样本，其余 9 类为空

## 逐 epoch（val，conf=0.001 默认）
| ep | 累计时间s | Box P | Box R | mAP50(B) | mAP50-95(B) | mAP50(P) |
|----|-----------|-------|-------|----------|-------------|----------|
| 1 | 210 | 0.230 | 0.112 | 0.0523 | 0.0128 | 0.0013 |
| 2 | 394 | 0.375 | 0.238 | 0.1687 | 0.0453 | 0.1425 |
| 3 | 599 | 0.210 | 0.217 | 0.3427 | 0.1254 | 0.2788 |

## B1 工作点（ep3，val 143 实例，bbox IoU0.5）
`vision/train/reports/sweep_b1_ep3.json`
| conf | P | R | F1 |
|------|---|---|----|
| 0.05 | 0.130 | 0.147 | 0.138 |
| 0.25 | 0.472 | 0.119 | 0.190 |
| **0.35** | **0.944** | **0.119** | **0.211** (tp17 fp1 fn126) |
| 0.50 | 0.944 | 0.119 | 0.211 |

R≥0.90 **在任意阈值都达不到**（最高 R=0.147 @conf0.05）→ 门槛 B1 P/R≥0.90 失败（P 能到 0.944，R 不能）。

## B3（小板）
**没有 held-out B3 数据**：val = TEST_GT + M20，两者都是蓝 HERO 大板；M12 的 29 帧在 **train 里**
（train 目录清单含 M12×29）。所以 M12 探针只是记忆能力上界，不是泛化：
- ep2 权重：M12 29 帧 / 58 可见小板 / tp58 fp0 fn0 → **P=R=1.000（in-train，仅供上界参考）**
- 泛化 B3 数字：**无法测**（缺小板 holdout），需补录。

## 兜底模型 legacy_oct21_best.pt 不可用
- 只有 **1 类 'armor'**（不是 12 类）
- 在本 val 上：P=0.472 R=0.119 **mAP50=0.110**；M12 小板 tp0/fn58 → **P=R=0**
- 结论：旧 sim 域模型跨到新 M 域失效，只能当"7.60ms 延迟"测速基线，不能顶 S1 精度

## 未完成
- OpenVINO INT8 导出（新模型）：**没时间做**。`vision/train/export_openvino.py` 需 ONNX→IR→NNCF 标定，
  实测链路 3-5 min，且会和训练抢 CPU；deadline 前只够出 val 数字。
- 8 epoch 完整训练：run 仍在跑，预计 23:47 收尾（210 s/epoch × 8 ≈ 28 min）。

## 算力事实（写报告用）
- 512px/batch16/workers8：2.2–2.6 s/it × 93 it = **184–210 s/epoch**（`Using 0 dataloader workers`，tqdm 显示）
- 8 epoch ≈ 28 min；deadline 只剩 17 min → 最多 3-4 epoch
- 历史 10/21 同数据 640px/40ep 只用 2963s（74 s/epoch），本机现在慢 3-4×（torch 只拿到 16 线程）
