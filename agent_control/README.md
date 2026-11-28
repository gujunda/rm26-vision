# sim_agent.py — Daedalus 仿真「机器人+相机」控制工具

让 agent 直接操作 Bevy 原生仿真窗口里的机器人底盘与云台/相机，替代手工 xdotool。

## 核心结论（源码级确认，非猜测）

| 目标 | 控制通道 | 说明 |
|---|---|---|
| 云台 / 相机 | **ROS2 `/rm_gimbal/cmd`** | 类型 `rm_interfaces/msg/GimbalCmd`，QoS `sensor_data`。F5 必须**开**才能生效 |
| 底盘（平移） | **键盘 xdotool XTEST** | 只能 XTEST 全局键（先 `windowactivate`）；Bevy/SDL 忽略 XSendEvent，**禁用 `xdotool --window`** |
| 视觉反馈 | `/tf` + `/image_raw` | `/camera_pose`、`/odom_pose` 已坏（恒 0），**不要用**，用 `/tf` |

### `/rm_gimbal/cmd` 字段（GimbalCmd）
- `pitch`：角度制，**自竖直轴**起算，`90 = 水平`，有效域 45–135
- `yaw`：角度制（左手系，正=左转）
- `yaw_diff` / `pitch_diff`：仿真器**不读**，填 0 即可
- `distance`：**填 -1.0 时整条消息被丢弃，云台不动**（必须给有效距离）
- `fire_advice`：true 时按射速开火（受 F5 门控）

### 键位
- 己方红车：`WASD` 平移 · `↑↓←→` 云台 · `Q` 底盘自转 · `Space` 开火 · `Shift` ×2 加速
- 蓝方 HERO（唯一可遥控目标，`scene.rs` ActiveSlapper）：`I/K` 前后 · `J/L` 左右 · `U/O` 自转 · `F/V/C/B` 云台 · 右 Shift 加速
- `F3` 视角循环 · `F5` 自瞄开关（录数据时 F5 OFF，控云台时 F5 ON）

## 用法

```bash
cd /home/gjd/robomaster
source /opt/ros/humble/setup.bash
source ros_ws/install/setup.bash

# 看状态（窗口 + 画面内最近装甲板）
python3 agent_control/sim_agent.py status

# 云台对准画面里最近的装甲板（闭环，用 /tf 真值）
python3 agent_control/sim_agent.py aim

# 视觉伺服居中最近的装甲板（yaw_sign/pitch_sign 见 calibrate）
python3 agent_control/sim_agent.py center --yaw-sign 1 --pitch-sign 1

# 键盘驱底盘（×100ms 步长）
python3 agent_control/sim_agent.py drive --cmd "w:20,a:5,s:10"

# 校准伺服方向符号（+1/-1 nudge 云台，看装甲板像素移动方向）
python3 agent_control/sim_agent.py calibrate
```

`--dry-run` 可无仿真冒烟；`--help` 看全部参数。

## 已知坑 / 待办（真机活测时注意）
1. **伺服符号未校准**：`center` 前先 `calibrate` 确定 `yaw_sign`/`pitch_sign`（图像像素 vs 云台角度的符号关系）。
2. **窗口匹配**：按 WM_CLASS `daedalus` 匹配；真窗口标题未设置（`main.rs` 用 `..default()`），仿真运行时需 `window` 命令验证。
3. **`~/.ros/log` 只读**：本容器里 rclpy 写日志会崩，工具已自动把 `ROS_LOG_DIR` 重定向到工作区 `.ros_log/`。
4. **`/camera_pose` 恒零** 的根因在 `plugin.rs:222`（camera_link 朝向写死 `Quat::IDENTITY`）——这是「机器人视角没变」的真相；控镜头请用 `/rm_gimbal/cmd` 转云台。
