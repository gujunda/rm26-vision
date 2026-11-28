# rm_autoaim —— RoboMaster 自瞄（Daedalus 仿真）

ROS2 Humble 功能包。当前完成 **S0（环境与数据）** 阶段的内容：
图像链路验证节点 + 手动云台节点。S1~S5 的识别/观测器/估计器/规划器将作为新节点加入本包。

- 仿真器：**Daedalus** — `Blackjack200/bevy_robomaster_simulator`（Rust + Bevy + r2r），分支 `master`
- 目标平台：Ubuntu 22.04 + ROS2 Humble

---

## 一、前置条件（**必须先做，否则云台节点会报错**）

`manual_gimbal` 发布 `rm_interfaces/msg/GimbalCmd`，而 `rm_interfaces`
**不是 ROS2 官方发行版里的包**，它是 Daedalus 仓库自带的 ament_cmake 消息包：

```bash
# 1) ROS2 基础环境
source /opt/ros/humble/setup.bash

# 2) 把 Daedalus 仓库自带的 rm_interfaces 编译进工作空间
ln -sfn ~/work/bevy_robomaster_simulator/rm_interfaces ~/rm_ws/src/rm_interfaces
cd ~/rm_ws && colcon build --packages-select rm_interfaces
source ~/rm_ws/install/setup.bash

# 3) 自检（应打印出 header/pitch/yaw/yaw_diff/pitch_diff/distance/fire_advice）
ros2 interface show rm_interfaces/msg/GimbalCmd
```

`image_monitor` **不依赖** `rm_interfaces`，可以独立使用。

---

## 二、节点与接口契约

### 2.1 `image_monitor` —— 订阅 `/image_raw`，打印分辨率与实测帧率

| 方向 | 话题 | 类型 | QoS |
|---|---|---|---|
| 订阅 | `/image_raw` | `sensor_msgs/msg/Image` | `best_effort`/`volatile`/`keep_last`/depth 10 |
| 订阅 | `/camera_info` | `sensor_msgs/msg/CameraInfo` | 同上 |

**输出**：分辨率、`encoding`/`step`/`is_bigendian`、双口径帧率（`header` 与 `wallclock`）、
平均/瞬时 FPS、平均帧间隔、抖动、估算丢帧、超阈间隔、重复时间戳、时间戳倒退、
**header↔墙钟滞后及其漂移**、以及 `/camera_info` 的 K/D/R/P。

**设计取舍**：

1. **帧率主口径默认用 `header.stamp`，不是本地墙钟。**
   墙钟量的是"回调被调用的间隔"，把 DDS 传输、回调排队、executor 调度抖动全算成帧率损失；
   `header.stamp` 反映**发布端时间轴上的真实帧率**。两者并列输出，差值即端到端积压量。
2. **为什么额外报"漂移"（首末 lag 之差）而不只报均值**：
   固定偏移（均值稳定）多是时钟起点不同；**漂移非零说明两个时钟频率不一致**，
   误差会随录制时长线性增长。两者工程处置方式完全不同，只看均值区分不出来。
   这一项直接作为考核 S0 思考题「图像与 /tf 时间戳是否同一时刻、会引入什么误差」的实测证据。
3. **`--once` 模式**：收到一帧后打印并退出，除人类可读输出外额外打印一行
   `RM_MONITOR_ONCE {json}` 供脚本断言；出错以退出码 1 结束。
4. **QoS 默认 `best_effort` 而非 `reliable`**：见 §四 失效场景 1。
5. **`check_image_content`（默认关）**：抽帧做亮度统计。
   3D 加速没生效时仿真器照样按正常帧率发**全黑**图像，只看帧率会误判为成功。默认关是因为有成本。

### 2.2 `manual_gimbal` —— 发布 `/rm_gimbal/cmd`，让云台按指定角度转动

| 方向 | 话题 | 类型 | QoS |
|---|---|---|---|
| 发布 | **`/rm_gimbal/cmd`** | **`rm_interfaces/msg/GimbalCmd`** | `best_effort`/`volatile`/`keep_last`/**depth 5** |

`GimbalCmd` 字段与语义：

```
std_msgs/Header header
float64 pitch        # 度；自竖直轴起算 -> 水平 = 90
float64 yaw          # 度
float64 yaw_diff     # 仿真器不读（保留字段，填 0）
float64 pitch_diff   # 仿真器不读（保留字段，填 0）
float64 distance     # == -1.0 表示「无解/丢失」-> 整条消息作废
bool    fire_advice  # true 则按射速限制开火
```

**三种输入模式**：

| 模式 | 说明 |
|---|---|
| `scan`（默认） | 脚本化扫描，yaw 三角波/正弦 + pitch 可选点头。**不依赖 TTY**，SSH 下唯一可靠方式，录数据集主力 |
| `hold` | 钉在指定 `--yaw`/`--pitch` |
| `keyboard` | `w/s` pitch、`a/d` yaw、`空格` 切换发射、`r` 归位水平、`q` 退出。**stdin 非 TTY 时自动降级为 `scan`** |

> **为什么默认是 `scan` 而不是 `keyboard`**：本项目全程通过 SSH 操作，`ros2 run` 的 stdin
> 通常不是 TTY，`termios` 直接抛异常、键盘读不到字符。把"不依赖 TTY"的扫描模式做成默认，
> 才能保证 `ros2 launch` 一跑云台就动、且录出来的数据可复现。

---

## 三、⚠️ 角度约定（本项目最容易静默搞错的地方）

已从源码确认（`src/systems/gimbal_pid.rs:13-20`）：

```rust
/// Solver commands arrive in degrees with pitch measured from the vertical axis.
pub fn from_solver_degrees(yaw_deg: f32, pitch_deg: f32) -> Self {
    Self { yaw: yaw_deg.to_radians(), pitch: (pitch_deg - 90.0).to_radians() }
}
```

1. 消息里的角度单位是**度**，不是弧度。
2. `pitch` **自竖直轴起算** → **水平 = 90°**，抬头 < 90°，低头 > 90°。
3. 云台内部俯仰限位 ±45°（`config.toml` 的 `gimbal_pitch_limit = 0.785 rad`），
   换算到本约定即 **`pitch ∈ [45°, 135°]`**。

> **若按「俯仰角自水平面起算」的直觉填 `pitch = 0`，那是"竖直向上"，会被限位顶住且不报错。**

本包的处理：默认 `pitch_deg_init: 90.0`、限位 `[45, 135]`；
并把基准显式参数化为 `gimbal_pitch_reference: vertical | horizontal`，
让隐含假设变成可读、可测的配置项（两种基准在自检里都有断言）。

---

## 四、已知失效场景与原因分析

本项目**最危险的错误都是"不报错但功能全废"**。以下三条都属此类，均已定位到源码行：

### 1. QoS 不匹配 → 仿真器完全收不到指令，且不报任何错

DDS 兼容规则是「发布端能力 ≥ 订阅端要求」才匹配：

| 发布端 | 订阅端（仿真器） | 结果 |
|---|---|---|
| `best_effort` | `best_effort` | ✅ 匹配 |
| `reliable` | `best_effort` | ✅ 兼容（offered ≥ requested） |
| `reliable` 要求 | 实际 `best_effort` | ❌ **一帧都收不到** |

**对策**：默认精确镜像 r2r 的 `QosProfile::sensor_data()`
= `best_effort` + `volatile` + `keep_last` + **depth 5**。
并且 `manual_gimbal` 每次打印指令时输出**订阅者数量**，`= 0` 时直接提示
"仿真器没在听这个话题"——把静默失效变成看得见的信号。

### 2. `distance = -1.0` 不是"该字段不参与"，而是"整条消息作废"

`src/ros2/plugin.rs` `process_subscription`（第 300-317 行）：

```rust
if cmd.distance == -1.0 {
    commands.entity(gimbal_entity).remove::<GimbalAimTracker>();
    return;                                   // ← 终止整轮处理
}
if cmd.fire_advice { ...发射... }              // ← 被跳过
let target = GimbalAimTarget::from_solver_degrees(cmd.yaw as f32, cmd.pitch as f32);  // ← 被跳过
```

那个 **`return`** 让同一帧的 `yaw`/`pitch`/`fire_advice` **全部不生效**。
也就是说 `distance = -1.0` 是给 S3 估计器表达"**目标丢失、云台不要动**"的哨兵，
**不能当作手动控制时的默认值**——否则云台纹丝不动且无任何报错。

**对策**（API 分层，让误用不可能发生）：

| 场景 | 方法 | distance |
|---|---|---|
| 手动/脚本控制云台 | `adapter.publish(yaw, pitch)` | `gimbal_default_distance`（默认 **6.0**） |
| 显式演练 S3 丢失约定 | `adapter.publish_lost()` / `--lost-after SEC` | **−1.0** |

适配层在**构造期**与**发布期**两处硬性拒绝误配：

```
GimbalInterfaceError: default_distance 不能是 -1.0 —— 仿真器把该值解读为「目标丢失」，
会直接丢弃整条消息（云台不动）。
```

> **方法论**：仿真器输入契约里的**哨兵值**往往是「丢弃整条消息」的语义，
> 而不是「某字段不参与计算」。把哨兵值当默认值之前，**必须去读消费端的
> `return`/`continue` 分支**——只读 `.msg` 定义永远看不出这一点。

### 3. 仿真器编译特性选错 → 编出「没有 ROS2 的仿真器」

Daedalus 的 `Cargo.toml` 里 **`default = ["talos"]`**，ROS2 插件被
`#[cfg(feature = "ros2")]` 门控。直接 `cargo build --release` 会得到**完全没有 ROS2 话题**
的二进制，而且**编译成功、启动成功、不报错**。正确命令：

```bash
source /opt/ros/humble/setup.bash
source ~/rm_ws/install/setup.bash
cd ~/work/bevy_robomaster_simulator
cargo build --release --no-default-features --features ros2
```

验证：启动日志必须出现 **`ROS2 integration enabled`**（若是 `disabled` 则特性选错）。

### 4. 运行前的显示后端口径（虚拟机环境相关）

本虚拟机 **Vulkan 只有 llvmpipe 软件渲染**（无 VMware SVGA Vulkan ICD），
而 OpenGL 是硬件加速的 SVGA3D / GL 4.3 Core。Bevy 用 wgpu 且优先 Vulkan，
会掉进软渲染（**不报错，只是极慢**）。启动仿真器必须：

```bash
DISPLAY=:0 XAUTHORITY=$HOME/.Xauthority WGPU_BACKEND=gl ./target/release/daedalus
```

---

## 五、参数含义与整定方法

全部参数在 **`config/params.yaml`**，代码内零硬编码，每项都有中文注释。
优先级：`--ros-args -p`（最高） > `params.yaml` > 代码兜底默认值。

> **为什么参数用扁平 `gimbal_*` 而不是嵌套 `profiles:` 字典**：
> ROS2 Humble 的 `ParameterValue` **没有结构体/dict 类型**，
> `ros__parameters` 下的嵌套映射会让 `rcl_yaml_param_parser` 解析失败或静默丢参，
> 而 `ros2 launch` 正是以 `parameters=[params.yaml]` 注入的。
> 扁平化后"launch 注入"与"节点自读"两条路径都安全。

### 关键参数整定方法

| 参数 | 默认 | 含义与整定方法 |
|---|---|---|
| `image_topic` / `camera_info_topic` | `/image_raw` / `/camera_info` | 来自仿真器源码发布表。改错则收不到数据 |
| `fps_source` | `header` | 帧率口径。`header`（发布端时间轴，推荐）/ `wallclock`（含传输与排队）。**两者答案不同，可用来回答 S0 思考题** |
| `window_size` | `100` | 滑动窗口帧数。30 FPS 下取 60~120（≈2~4 s）。调小看瞬时抖动，调大看稳定均值 |
| `print_period_sec` | `2.0` | 汇总周期。录 bag 时建议 1~2 |
| `check_image_content` | `false` | 亮度自检，识别"全黑画面"假成功。有成本故默认关；**怀疑 3D 加速没生效时打开** |
| `gimbal_topic` / `gimbal_message_type` | `/rm_gimbal/cmd` / `rm_interfaces/msg/GimbalCmd` | 源码确认值，**不要改成 README 的 `/armor_solver/cmd_gimbal`** |
| `gimbal_qos_reliability`/`depth` | `best_effort` / `5` | 精确镜像 `sensor_data()`。见 §四.1 |
| `gimbal_default_distance` | `6.0` | 手动控制时的名义距离。**绝不能设 −1.0**，见 §四.2 |
| `gimbal_pitch_reference` | `vertical` | pitch 基准。`vertical`（自竖直轴，水平=90，仿真器基准）/ `horizontal`（自水平面，水平=0，节点自动 +90） |
| `pitch_deg_init` | `90.0` | 初始/保持 pitch，**90 = 水平**。写 0 会被限位顶住 |
| `pitch_min/max_limit_deg` | `45.0` / `135.0` | 来自 `config.toml` 的 `gimbal_pitch_limit=0.785 rad=45°`（内部 ±45° → 本约定 [45,135]） |
| `yaw_min/max_deg` | `-60` / `60` | 扫描范围。覆盖考核场景 E（大角度斜视 >60°）建议放到 ±70 |
| `scan_yaw_period_sec` | `8.0` | yaw 往返周期。太小会有运动模糊 |
| `scan_pitch_period_sec` | `5.0` | 建议与 yaw 周期取**互质**值，使扫过的方向组合更丰富、数据覆盖更全 |
| `publish_rate_hz` | `50.0` | 仿真器云台是**位置环**（kp=50, ki=0, kd=0.1, max_rate=100 rad/s），需**持续**收到参考值，故按固定频率发送而非"变化时才发"。建议 20~100 |
| `fire_mode` | `off` | `off`/`always`/`pulse`，对应 `fire_advice`。仿真器侧另有 `cooldown=0.05s` 限速 |
| `lost_after_sec` | `0.0` | >0 时运行到该秒数后持续发 `distance=-1.0`，用于端到端验证 S3 丢失约定 |
| `interface_error_policy` | `fail` | 接口建立失败时：`fail` 立即失败（**默认**，契约已确认，配置错误应立刻暴露）/ `fallback_dry_run` 降级为只打印 |

> **关于云台 `ki = 0`**：pitch/yaw 两个环的积分增益都是 0，意味着**没有稳态误差消除**，
> 不要指望位置环自动补掉你的常值角度偏差 —— 有恒定偏差要回来查自己的解算或标定。

---

## 六、编译与运行

```bash
# 部署到工作空间
cd ~/rm_ws/src && cp -r <本包> rm_autoaim
cd ~/rm_ws
source /opt/ros/humble/setup.bash
source ~/rm_ws/install/setup.bash        # rm_interfaces
colcon build --symlink-install --packages-select rm_autoaim
source install/setup.bash
```

```bash
# --- 图像链路验证 ---
ros2 run rm_autoaim image_monitor                    # 持续打印分辨率与帧率
ros2 run rm_autoaim image_monitor --once             # 只打一帧后退出（自动化断言）
ros2 run rm_autoaim image_monitor --ros-args -p check_image_content:=true
ros2 launch rm_autoaim monitor.launch.py

# --- 手动云台 ---
ros2 run rm_autoaim manual_gimbal                    # scan 扫描（默认，不需 TTY）
ros2 run rm_autoaim manual_gimbal --yaw 15 --pitch 85 --duration 10
ros2 run rm_autoaim manual_gimbal --mode keyboard    # 键盘（需真 TTY）
ros2 run rm_autoaim manual_gimbal --dry-run          # 只打印，不需要 rm_interfaces
ros2 run rm_autoaim manual_gimbal --lost-after 30     # 30s 后演练丢失约定
ros2 launch rm_autoaim manual_gimbal.launch.py

# --- 一键起两个节点 ---
ros2 launch rm_autoaim s0.launch.py
ros2 launch rm_autoaim s0.launch.py start_gimbal:=false   # 只看图像
```

`--dry-run` 是特意设计的**降级路径**：它在 `rm_interfaces` 尚未编译时也能跑
（用占位消息对象），因此可以在环境没搭好之前先验证扫描逻辑与角度换算。

---

## 七、自检（不需要 ROS2）

```bash
python3 test/test_gimbal_adapter.py     # 也兼容 pytest
```

38 项检查，覆盖：

- 全部 `.py` 语法编译；
- **角度约定**：`vertical` 基准下 `pitch=90` 保持 90；`horizontal` 基准下 `0→90`、`10→80`、`−10→100`；
- **符号与零点偏置**；
- **`distance = -1.0` 必须被拒绝**（`build()` 与构造期两处）；
- `build_lost()` 显式产出 `distance = -1.0`；
- **QoS 默认值 == `sensor_data()`**（`best_effort`/`volatile`/`keep_last`/**5**）；
- 话题与类型常量正确、且**不是** README 的过时值；
- `header` 与仿真器不读的保留字段；
- **`params.yaml` 无嵌套 dict**（ROS2 不支持结构体参数）；
- **`params.yaml` 无 stale key**（代码从不读取的键，抓遗留配置）；
- 关键契约值未被回退到旧值；
- launch 文件不引用已删除的参数。

> 把最重要的正确性验证放在**编译之前**：上表中的角度换算与 `−1.0` 语义都是纯计算，
> 与 ROS2 无关，没理由等 `colcon build` 完再发现。

---

## 八、当前状态与后续计划

| 阶段 | 状态 |
|---|---|
| S0 环境与数据 | 节点已完成并通过 host 自检；**实测指标待仿真器跑起来后回填**（见 `experiments.md`） |
| S1 识别 | 计划：路线 A（传统灯条几何法）+ 路线 B（YOLO）双路线对比 |
| S2 观测器 | `rm_interfaces` 的 `Armor`/`Armors`/`Target` 消息已确认可用；注意 §三 的 pitch 基准 |
| S3 估计器 | 必须对接 `distance = -1.0` 丢失约定（见 §四.2） |
| S4 规划器 | 弹丸初速 25 m/s、空气阻力关闭（`config.toml` 已确认）；云台是位置环，发的是角度参考 |

**参考**：完整证据链见项目实验日志 `experiments.md`（位于项目根，与 `rm_autoaim/` 同级）
与接口契约 `recon/lead/interface-contract.md`（每条附源码出处）。
