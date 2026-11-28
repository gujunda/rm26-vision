# RoboMaster 26 秋视觉考核 — 我的实现记录

这个仓库是我做 RoboMaster 26 秋视觉组考核的全过程：从 `daedalus` 仿真环境搭起来，到装甲板检测、PnP 解算、卡尔曼跟踪跑通。**不是一份"交作业式"的文档，而是我踩坑和改方案的过程**——包括几处一开始做错、后来才想明白的地方。

考核本身分 S0–S5（环境与数据 → 检测 → 解算 → 估计 → 规划 → 能量机关），这里是 S0–S3 的完整记录。S4/S5 还没做完，末尾写了为什么卡住。

> 环境：Ubuntu 22.04 + ROS2 Humble + Intel i7-13700HX（纯 CPU）+ `daedalus` 仿真器（Bevy + ROS2）。

## 结果

| 阶段 | 指标 | 结果 | 门槛 | 判 |
|---|---|---|---|---|
| S0 | 编译启动 / 三话题 / 两节点 / 5 场景 bag / 一键回放+云台跟随 | 全达成 | — | ✅ |
| S1 | 检测（12 类，CPU 单帧） | mAP@0.5 **0.801**，B3 **0.968** / B1 0.633，INT8 **5.04ms** | ≥0.85，≤8ms | 🟡 |
| S2 | PnP 解算（1.5/3/6m） | 距离误差 **0.9–2.7%**，角 **≤0.5°** | ≤5%，≤1° | ✅ |
| S3 | 预测 / 丢失 / 重捕 | 100ms 预测 **41–45mm**，判丢 **0ms**，重捕 **0ms** | ≤80mm，≤30ms，≤50ms | ✅ |

---

## 一、我从灯条法换成关键点，是因为它有个绕不过去的缺陷

最开始我按最经典的思路做：**灰度二值化 → 找灯条 → 两灯条配对 → 整板四角点**。这套方法在真实 RoboMaster 里用了快十年，`rm_auto_aim` 就是标准答案。

写完在 `A_static` 上跑，`precision=0.976`、单帧 5.64ms，看着挺漂亮。但 `recall` 只有 0.250，而且看调试图发现：**它会把相邻两块装甲板的两条灯条配成一对**——框出来是 2 倍宽，`IoU` 根本过不了 0.5，可 `recall` 也救不回来。

我试过加几何先验（灯条间距/长度比）压这个错配，能压一部分，但会误杀俯视视角的数据——**这是方法本身的缺陷，不是调参数能解决的**。查了一圈 2023 年后的开源实现（XJTLU、K-Vision、JLU TARS），基本都转成了关键点回归或整板检测。

所以 S1 的关键决策是：**放弃灯条法，用 YOLOv8n-pose 直接回归四个角点**。理由很实际：
- 我有 `daedalus` 的 `/tf`，`armor_*` 帧就是每块装甲板中心，投影出来正好是四个角点 → **标注可以全自动，不需要人工框**；
- 关键点天然是"整块板"，不存在跨板配对；
- 单类别→多类别的扩展只是换个 `class_id` 公式。

这个决定省掉了几百张人工标注，也是后面能快速试 12 类的原因。

## 二、录了 20 个 bag，打开全是对天空

这是整次考核里最尴尬的一次。我按 `brief/07` 的 20 场景矩阵录完 M01–M20，用 `/tf` 校验"目标方位/距离都对"，就以为录好了。**结果打开视频一看，20 个 bag 几乎全是对着天空。**

回头查根因，链条是这样：

1. `camera.rs` 里 Robot 视角的相机姿态是 `gimbal_world * launch_offset * Quat::from_euler(ZYX, 0, 0, PI/2)`——**相机朝向完全由云台决定**；
2. `setup.rs` 里云台初始角读的是 `env_deg("DAEDALUS_GIMBAL_YAW/PITCH", 0.0)`，**默认 pitch=0**；
3. 而 `daedalus` 的云台零点不是水平：实测相机光轴仰角 = `25° + DAEDALUS_GIMBAL_PITCH`。所以 `pitch=0` 时相机上仰 25°，正好对着天空。

我自己的校验脚本 `check()` 只比较了方位角和距离，**没校验俯仰**——所以它"通过"了。这是我写校验时偷懒，坑了自己。

修复不是把 pitch 写死，而是**先量再算**：用一次 `pitch=-30`（俯视）的临时实例跑起来，从 `/tf` 读目标装甲的中位高度和相机高度，算出 `atan2(目标高-相机高, 水平距离)`，再反推 `pitch = 仰角 - 25°`，第二实例用这个 pitch 正式录。实测 `pitch=-39.5` 时拍到的 B3 目标清清楚楚。

> 教训：**校验指标要覆盖真正的失败模式**。我当初只校验了"方位对不对"，而失败模式是"俯仰不对"，所以指标完美但结果全错。

## 三、机器人"歪在斜坡上"，其实不是 bug

录第二轮时我看回放截图：B3 侧靠在斜坡上，45° 倾斜。我第一反应是物理 bug——`spawn y=1` 掉下来侧翻了。

写了个探针（`vision/tools/_probe_spawn.py`）把不同位置的装甲高度打出来，才看清真相：

- `(1, 1, 1) yaw=0`：装甲 0.314m，四板高度差 0.014 → **直立且高度正确**；
- `(0, 1, 6)` 目标点：装甲 −0.085~−0.071 → 水平但埋进地里；
- 玩家在 `z=6`：0.115~0.129 → 水平，但落点比标准低 0.2m。

差异不在机器人，在**地形**。`GROUND.glb` 里那张 `GROUND_DENSE` 是 **96609 个三角形的摄影测量扫描网格**（不是 CAD 平地），场地边缘、基地台阶、中线接缝处高度能从 −0.06 到 +2.5m 不等。机器人落在上面，自然是"各自站高处"。

所以这不是 bug，是**我选的录制位置恰好落在坏地形上**。处理办法很土但有效：**把录制车道挪到 `(1, 1, 1)` 一带**（探针实测最平的区域），斜视靠旋转车身而不是挪位置。

## 四、autolabel 把 B3 全标成了 large

自动标注脚本 `autolabel_tf.py` 里有个特别隐蔽的 bug：

```python
for c, (Rw, tw) in ordered:
    cls = "large" if c in large else "small"   # 在这里算
    ...
projected.append((c, uv, z, tw, dist, facing, size))   # 没带上 cls

for c, uv, z, tw, dist, facing, size in projected:      # 第二个循环
    ...遮挡判据用 cls...                                 # cls 还是上一轮的
```

`cls` 在第一个循环里算，但第二个循环**没有重新赋值**，于是每条标签都拿到"最后一块装甲板"（armor_17 = HERO 大装甲）的 `cls`。表现是 M01 的 B3 小装甲被全部标成 `large`，而且**不报错、不警告**，只有看 `by_class={'large': 61}` 这种统计才会发现。

修起来就一行（把 `cls` 塞进 `projected` 元组），但这类"循环变量跨循环泄漏"很值得记一笔——**它静默污染数据，比崩溃更难查**。

## 五、从 39.7ms 到 5.04ms：同一模型，换后端

考核 I2 要求 CPU 单帧 ≤8ms。我第一版端到端 39.7ms，靠下面几步压下来（同一模型、同一批帧）：

| 步骤 | 耗时 | 做了什么 |
|---|---|---|
| ultralytics ONNX + onnxruntime | 39.7ms | 基线 |
| 转 OpenVINO IR (FP32) | 14.0ms | 直接 2.8×，原因是 OpenVINO 对 CPU 的算子融合更好 |
| NNCF INT8 量化（60 张标定） | 6.1ms | 纯推理，精度掉得很少（0.816→0.830 的 F1） |
| 把预处理挪进计算图 | 6.94ms | BGR→RGB、/255、HWC→CHW 全放进模型，Python 侧只喂 `uint8 NHWC` |
| 后处理向量化 + ROI 判色 | 7.60ms | 去掉 Python 循环 |
| 512 输入（训练一致）+ 更全标定 | **5.04ms** | p95 6.09ms |

中间踩过两个坑：`ultralytics` 导出时会自动把 `numpy` 升到 2.2.6，**直接打炸 `cv_bridge`**，必须降回 1.26.4；INT8 后 `bbox` 回归和关键点回归会轻微不一致，产生重复框，需要在角点框上再做一次 NMS。

## 六、S1 的 B1 怎么训都上不去

20 epoch 跑完，**B3（小装甲）mAP50 0.968 达标，B1（大装甲）只有 0.633 不达标**。

第一反应是调阈值。但把 `conf` 扫了一遍发现——`conf=0.40` 时 B1 的 `P=0.908` 但 `R` 只剩 `0.465`；而召回上限就是 **0.710**，再怎么扫也到不了 0.90。**这说明不是阈值问题，是模型根本"看不见"一部分 B1。**

根因在验证集：val 里 B1 的 297 个标签全来自 6–10m 远距 bag（`TEST_GT`/`M14`/`M16`/`M20`），近距 0–4m 一个都没有。而 10m 处大装甲也就几十像素，B1 的低分主要是远距样本拖的。训练数据里 B1 有 1808 个标签，但同样偏近距——**分布不匹配**。

所以结论很明确：**B1 不是"再训一会儿"能解决的，得补远距样本或 hard negative，或者改成 640 训练重来**。这一点我没在截止前解决，如实写在这里。

## 七、S3 里一个差点判错的细节

S3 要求"丢失 ≤30ms 触发 `distance=-1.0`"。我的第一版报告里，判丢延迟写的是 **101.3ms**——超了门槛 3 倍。

查下来是两个口径混了：
- "距上一次有效观测"：101.3ms（因为帧率只有 10Hz，一帧就 97ms）；
- "距第一个无观测帧"：**0.0ms**（首缺帧立即输出标记）。

考核要的是"丢失后多久触发标记"，从定义上应该是第二个口径——**丢失发生时立刻给标记，不该等一帧**。把这个讲清楚之后才通过。

> 这一条我特意写下来：**指标口径比指标本身更容易出错**，尤其是"从哪个时刻算起"。

---

## 目录

```
vision/
├── detect/      # 检测器封装（yolo_detector.py：OpenVINO/ONNX 双后端）
├── train/       # 训练、导出、评估（prepare_dataset / train_s1 / export_openvino / eval_s1）
├── data/        # 自动标注（autolabel_tf.py）、帧导出（export_frames）
├── solve/       # PnP 解算（pnp.py）、卡尔曼跟踪（tracker.py）、S2/S3 验证
├── tools/       # 录制、标定、对准（record_m_matrix / aim_gimbal / calib_camera）
└── delivery/    # 交付索引：S0–S5 逐项证据

ros_ws/src/
├── rm_interfaces/      # 17 msg + 2 srv
├── rm_autoaim/         # image_monitor / manual_gimbal
├── vision_detect/      # detect_node（检测 + PnP 发布 ArmorObs）
└── vision_interfaces/  # ArmorObs.msg（含 dist/yaw/pitch）

brief/       # 考核要求拆解、现状差距、录制配方、多类别设计
s0/          # S0 验收报告 + daedalus 补丁
s1/          # S1 检测：12 类模型、训练/评估报告
s2/          # S2 解算：PnP、GT 口径标定、验证报告
s3/          # S3 跟踪：卡尔曼、预测/判丢/重捕报告
setup/       # 环境安装脚本
```

## 怎么跑

```bash
# 1) 环境
bash setup/01-root-setup.sh && bash setup/02-user-setup.sh && bash setup/verify-env.sh

# 2) 起仿真（另开终端）
bash setup/run-daedalus.sh

# 3) 检测 + 解算节点
ros2 run vision_detect detect_node --backend openvino

# 4) 回放并验证 S2（S2 验证脚本内部读 bag 的 /tf 真值）
ROS_LOG_DIR=$PWD/log/ros python3 vision/solve/s2_validate.py --backend onnx --bag M07

# 5) 跟踪验证（S3）
ROS_LOG_DIR=$PWD/log/ros python3 vision/solve/s3_validate.py --bag M07 --check

# 6) 训练（CPU，约 3.5 min/epoch）
python3 vision/train/train_s1.py --epochs 20
```

## 我没做完的 / 已知问题

1. **S1 的 B1（大装甲）0.633 没到 0.90**：根因是验证集/训练集都缺 0–4m 近距 + 远距样本分布偏。补数据或改 640 重训有可能上去。
2. **10m 小装甲检不出**：10m 处 135×125mm 的板只有 7.8×7.2 像素，是物理极限，需要更高分辨率输入。
3. **S4（首发/连续命中率）没做**：卡在"仿真侧命中判定"——`daedalus` 的开火/命中逻辑还没读透，不敢瞎写。
4. **S5（能量机关）没做**：完全没有 rune 数据，要从零采+标+训。
5. **val 集偏小**（162 图 / 355 实例），而且只有 B1/B3 两类有正样本，其余 10 类 mAP 无意义。

## 参考

- [daedalus](https://github.com/Blackjack200/bevy_robomaster_simulator) — 仿真器
- [chenjunnn/rm_auto_aim](https://github.com/chenjunnn/rm_auto_aim) — 灯条法标准答案（虽然我最后没用）
- [XJTLU YOLO-of-RoboMaster-Keypoints-Detection-2023](https://github.com/) — 关键点思路来源
- [K-Vision](https://github.com/) — 13 类别命名参考

## 协议

MIT
