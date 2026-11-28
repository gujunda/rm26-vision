# setup/ —— RoboMaster 自瞄（Daedalus）环境准备 runbook

> 目标：把「刚装好的 Ubuntu 22.04 双系统」推进到「能编译 Daedalus」。  
> 原则：**每个结论都有实测证据；没跑过的步骤不写"已完成"**。  
> 最后更新：2026-10-17 03:35（America/New_York）

---

## 0. 现在只需要你做这一条

```bash
cd /home/gjd/robomaster
sudo bash setup/01-root-setup.sh
```

- `sudo` 会要密码，**必须在真实终端里手输**（agent 没有 root，无法代替）。
- 跑完如果结尾提示「需要重启」，执行 `sudo reboot`。
- 重启后自检：`bash setup/verify-env.sh`

预计耗时：ROS2 已装的情况下 **3–8 分钟**（主要是下载 NVIDIA 驱动 ~300MB）；若是全新系统从零装 ROS2，**15–30 分钟**。

---

## 1. 当前真实状态（2026-10-17 03:30 实测）

`bash setup/verify-env.sh` 结果：**PASS 20 / FAIL 1 / WARN 1**（本次 WARN = rosdep 源；GitHub 直连时通时断，通了就是 PASS）。
完整真实输出见 `setup/verify-latest.txt`。

| 项目 | 状态 | 证据（实测） |
|---|---|---|
| Ubuntu 22.04.5 / 内核 6.8.0-138 / x86_64 | PASS | `/etc/os-release`、`uname -r` |
| ROS2 Humble | PASS | `ros2 pkg list` = 275 个包，`ROS_DISTRO=humble` |
| rosbag2 + default plugins + tf2_tools + foxglove_bridge | PASS | `ros2 pkg list` 四个包都在 |
| colcon | PASS | `colcon version-check` |
| rosdep | WARN（01 会修） | 已初始化，但 `/etc/ros/rosdep/sources.list.d/20-default.list` 指向 `raw.githubusercontent.com`（本机不可达） |
| cargo / rustc | PASS | `cargo 1.99.1` / `rustc 1.99.1` |
| clang + libclang | PASS | `clang 14.0.0`；`/usr/lib/llvm-14/lib/libclang.so.1` |
| OpenCV（C++） | PASS | `pkg-config opencv4` = 4.5.4 |
| Python cv2 + numpy | PASS | pip 版 `cv2 4.11.0` / `numpy 1.26.4`（钉了 `<2`，见 §6.11） |
| cv_bridge（numpy ABI 活体检查） | PASS | `CvBridge().cv2_to_imgmsg(...)` OK |
| Vulkan | PASS | `Intel(R) Graphics (RPL-S)` 硬件设备（另有 llvmpipe 兜底 ICD，不影响） |
| **NVIDIA 驱动** | **FAIL** | `nvidia-smi: No devices found.`；内核日志要求 **open 内核模块**，见 §5 |
| D: 盘挂载 | PASS | `/media/gjd/DAB4BAC6B4BAA483`（ro，`ds/` 可见） |
| 工作位文件 | PASS | 5/5：`~/rm_ws/src/rm_autoaim`、`rm_interfaces`、`~/s0-harness`、`staged/migration`、`staged/docs` |
| daedalus 克隆 | PASS | `~/work/bevy_robomaster_simulator` @ `4368125`，131MB |
| 网络 | PASS/WARN | tuna=200、gh-proxy=200；GitHub 直连**时通时断**（本机实测 200/000 交替），所以一律走 gh-proxy |

> 说明：ROS2 / rust / clang / xdotool 等包是团队 Lead 用 sudo 在真实终端装的（`/var/log/apt/history.log` 有记录，03:19–03:29）；**我（agent）没有 root，没有执行过任何 sudo**。`01-root-setup.sh` 写成了幂等脚本：对已装的包逐个 `dpkg -s` 跳过，只补缺的 + 修 NVIDIA + 换 rosdep 源。02/verify 是我真跑过的。

---

## 2. 三个脚本：谁跑、多久、看到什么算成功

| 脚本 | 是否需要 root | 什么时候跑 | 耗时（本机） | 成功标志 |
|---|---|---|---|---|
| `02-user-setup.sh` | ❌ 普通用户 | 现在就能跑（已跑过） | 首次 14s；若从零装 rust 约 1–3 分钟 | 结尾打印「02-user-setup 结束」+ 工作位一览 5 个目录都有大小 |
| `01-root-setup.sh` | ✅ `sudo bash` | 02 之后任意时间 | 3–8 分钟（驱动下载占大头） | 每步打印 `[n/9]`、`[ OK ]`；结尾给「需要重启」或「下一步 verify」 |
| `verify-env.sh` | ❌ 只读 | 每次改完环境后 | 2–5s | 表格 + `结果: PASS x / FAIL y / WARN z`；FAIL=0 时退出码 0 |

### 02 的可选参数

```bash
bash setup/02-user-setup.sh --skip-rust        # 已装 rust
bash setup/02-user-setup.sh --skip-daedalus    # 不克隆 131MB 仓库
bash setup/02-user-setup.sh --skip-stage       # 不拷 D:\ds
bash setup/02-user-setup.sh --only-pip         # 只装 Python 分析包（需先跑 01 装 python3-pip）
bash setup/02-user-setup.sh --no-pip           # 完全不碰 pip
bash setup/02-user-setup.sh --no-pip-opencv    # 只装 numpy/scipy/matplotlib，不装 opencv-python
```

### 01 的可选参数

```bash
sudo bash setup/01-root-setup.sh --no-driver              # 不碰 NVIDIA 驱动
sudo bash setup/01-root-setup.sh --skip-ros               # 只装工具链/驱动
sudo bash setup/01-root-setup.sh --driver-mode=open       # 强制 open 内核模块分支
sudo bash setup/01-root-setup.sh --driver-mode=proprietary # 强制闭源（Pascal 及更早的卡）
```

---

## 3. 已经真做完的事（含耗时，可复核）

> 时间：2026-10-17 03:22–03:34；执行者：envboot（普通用户，无 sudo）

1. **02-user-setup.sh 首次运行：14s**（03:22）
   - `~/.cargo/config.toml`：USTC sparse + `git-fetch-with-cli` + `retry=10` + gh-proxy `insteadOf`（旧文件自动备份）
   - `~/.gitconfig`：`url."https://gh-proxy.com/https://github.com/".insteadOf = https://github.com/`
   - `~/.cargo/env` 存在 + `~/.bashrc` 追加受保护 source 行
   - `~/.bashrc` 追加（与 01 相同、幂等）：source humble / `ROSDISTRO_INDEX_URL` 清华 / source `~/rm_ws/install/setup.bash`
2. **D:\ds → 工作位**：`rsync -rlt`（不动 D 盘，只读挂载）
   - `rm_autoaim/` → `~/rm_ws/src/rm_autoaim/`
   - `s0-harness/` → `~/s0-harness/`（+ `chmod +x *.sh`；harness 自己的配置里部署位就是 `~/s0-harness`）
   - `recon/`、`migration/`、4 份文档 → `~/rm_ws/staged/`
3. **daedalus 浅克隆：65s，131MB，HEAD `4368125`**（与 `migration/daedalus-patches.txt` 的锚点一致）
   - 走 `https://gh-proxy.com/https://github.com/...`，`--depth 1 --branch master`
   - 软链：`~/daedalus` → `~/work/bevy_robomaster_simulator`；`~/rm_ws/staged/daedalus` → 同上
   - 从克隆里抽出 `rm_interfaces`（17 个 msg + 2 个 srv）→ `~/rm_ws/src/rm_interfaces/`（文档坑点 5 的前提）
4. **pip --user 分析包**（清华 pypi，很快）：`numpy 1.26.4`、`opencv-python 4.11.0`、`scipy 1.15.3`、`matplotlib 3.10.9`

   > **两套 OpenCV 的分工**：apt 的 `python3-opencv`（`/usr/lib/python3/dist-packages/cv2`）是 ROS/cv_bridge 用的系统版；pip 的 `opencv-python` 装在 `~/.local`，**优先级更高、会遮住系统版**，给 S1 算法/离线分析用。两者可以并存，但 pip 的 numpy 必须 `<2`（否则 cv_bridge 直接坏，见 6.11）。若哪天 cv_bridge 报 OpenCV/NumPy 符号错：`python3 -m pip uninstall --user opencv-python numpy` 即回到系统版。
5. **rosdep 源问题定位 + 验证解法**（解法要 root 才能落地，已写进 01）
   - 现状：`/etc/ros/rosdep/sources.list.d/20-default.list` 指向 `raw.githubusercontent.com` → 本机 12s 超时，`rosdep update` 失败
   - 我用 `ROSDEP_SOURCE_PATH=<临时 tuna 源>` + `ROSDISTRO_INDEX_URL=清华 index-v4` **实测成功**（`updated cache in ~/.ros/rosdep/sources.cache`）
   - 01 会：备份旧文件 → 改写成清华 4 个 yaml（**去掉** fuerte gbpdistro 行，它会二次拉 GitHub 超时）→ 以普通用户跑 `rosdep update`

---

## 4. 工作位布局（谁生成、干什么用）

```
~/rm_ws/
├── src/
│   ├── rm_autoaim/          ← 从 D:\ds 拷（ament_python 功能包：image_monitor / manual_gimbal / launch）
│   └── rm_interfaces/       ← 从 daedalus 克隆抽出（17 msg + 2 srv，r2r 生成绑定的前提）
├── staged/
│   ├── recon/               ← 接口契约、装甲板尺寸、调研（只读参考）
│   ├── migration/           ← daedalus-patches.txt（3 个补丁 diff）、双系统迁移清单
│   ├── docs/                ← 坑点文档、S0 验收报告、交接文档、旧 VM 自检报告
│   └── daedalus → ~/work/bevy_robomaster_simulator
├── build/ install/          ← 已存在（colcon 编译产物，Lead 跑的）
└── logs/                    ← 02 的 pip / rustup 日志
~/s0-harness/                ← 采集/回放/验收脚本（S0 用）
~/work/bevy_robomaster_simulator/   ← daedalus 131MB 克隆
~/daedalus → 上面这个
~/bags/                      ← S0 bag 输出（不要用 /tmp，重启会清）
```

> D:\ds 是 **ro 只读挂载**，全程只读，没有写过任何文件。

---

## 5. ⚠️ 关键发现：NVIDIA 驱动为什么 `No devices found`

**不是 prime-select，也不是驱动没装。** 本机实测（2026-10-17）：

```
$ nvidia-smi -L
No devices found.
$ cat /proc/driver/nvidia/version
NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.178.04
$ journalctl -k -b | grep -i nvrm
NVRM: The NVIDIA GPU 0000:02:00.0 (PCI ID: 10de:2d19)
NVRM: installed in this system requires use of the NVIDIA open kernel modules.
NVRM: GPU 0000:02:00.0: RmInitAdapter failed! (0x22:0x56:897)
$ prime-select query
on-demand
```

- 已装的是**闭源** `nvidia-driver-580`（+ `linux-modules-nvidia-580-6.8.0-138`），模块已加载，但这张新卡（`10de:2d19`，Blackwell/RTX 50 系）**必须用 open 内核模块**，闭源模块 init 直接失败。
- 所以 `prime-select` 怎么切、重登多少次都没用；`ubuntu-drivers autoinstall` 也**不要跑**（它装的是推荐分支的闭源包 = 重装 580，继续坏）。
- 正确修法（01 会自动做）：`ubuntu-drivers devices` 推荐 595 → 装 **`nvidia-driver-595-open`**。apt 会自动移除 580 全家（我已用 `apt-get -s install nvidia-driver-595-open` 验证：Remv 23 个包、装 595-open + dkms），**装完必须重启**才生效。
- 回退方案：`sudo apt install -y nvidia-driver-580-open`（同版本、只换成 open 模块，最小改动）。
- 重启前也能跑：Intel 核显 Vulkan 是好的（`vulkaninfo` 能看到 `Intel(R) Graphics (RPL-S)`，`/dev/dri/renderD128` 在），但 1440×1080@60fps 建议等 NVIDIA 修好。

---

## 6. 常见失败处理（文档 10 条坑点里与安装相关的 + 本次新踩的）

| # | 现象 | 原因 | 处理 |
|---|---|---|---|
| 6.1 | 编译出来的 daedalus 能跑，但没有 ROS2 话题 | `Cargo.toml` 里 `default = ["talos"]`，裸跑 `cargo build --release` 静默产出无 ROS2 版本 | **永远带** `--no-default-features --features ros2`（坑点 1） |
| 6.2 | 编译报 `E0599: TextureFormat::bevy_default` / 运行时 panic（装甲板无 CENTER） | 3 个上游 bug，补丁在 `staged/migration/daedalus-patches.txt` | 编译阶段手工打 3 个补丁（含 assets 软链）；**本任务不打补丁** |
| 6.3 | `找不到 libbevy_dylib-*.so` | `dynamic_linking` | `LD_LIBRARY_PATH=$PWD/target/release/deps:$(rustc --print target-libdir):$LD_LIBRARY_PATH`（坑点 3） |
| 6.4 | 脚本 `source /opt/ros/humble/setup.bash` 后整个脚本直接退出 | `set -u` 遇到 `AMENT_TRACE_SETUP_FILES` 未定义 | **本目录所有脚本都没用 `set -u`**（坑点 4）；自己写脚本也别用 |
| 6.5 | `ros2 run rm_autoaim ...` 报 Package not found | `rm_interfaces` 没先 colcon 装 / 没 source `~/rm_ws/install/setup.bash` | 先 `cd ~/rm_ws && colcon build`，再 `source install/setup.bash`（坑点 5） |
| 6.6 | 编译过了但 `ros2 pkg` 找不到 `rm_autoaim` | ament_python 包不自动进 `AMENT_PREFIX_PATH` | `export AMENT_PREFIX_PATH=~/rm_ws/install/rm_autoaim:$AMENT_PREFIX_PATH`（坑点 6） |
| 6.7 | colcon 单装一个包后 `install/local_setup.bash` 坏掉 | `--packages-select` 单装（坑点 7） | 整体 `colcon build`，别单装 |
| 6.8 | cargo/git 拉不动 | GitHub / crates.io 慢 | cargo 用 USTC sparse；git 全局 insteadOf 到 gh-proxy（02 已配，坑点 8） |
| 6.9 | 录 bag 时 `/tf` 还没数据 | llvmpipe/加载慢；自瞄订阅要按 **F5**（坑点 9） | 启动后等 `/tf` 有数再录；先 `ros2 topic hz /tf` |
| 6.10 | VM 里 Bevy 只能 llvmpipe ~1fps | VMware 的 wgpu present-mode bug（坑点 10） | 双系统真 GPU 可忽略这条 |
| 6.11 | `CvBridge` 报 `_ARRAY_API not found` / `KeyError 16` | pip 的 **numpy 2.x** 遮住系统 numpy，而 `ros-humble-cv-bridge` 是按 numpy 1.x 编译的 | `python3 -m pip install --user "numpy<2"`（02 已钉死；别 `pip install -U numpy`） |
| 6.12 | `apt install` 报 `Could not get lock /var/lib/dpkg/lock-frontend` | 图形更新器/自动更新在跑 | 01 里所有 apt 都带 `DPkg::Lock::Timeout=300`，会等；等不了就 `sudo systemctl stop unattended-upgrades` |
| 6.13 | `apt update` 报 `EXPKEYSIG F42ED6FBAB17C654` | ROS 官方签名 key 2025-06-01 已过期 | 01 用清华源 + `trusted=yes`（旧机验证过的解法） |
| 6.14 | `rosdep update` 卡死/超时 | 默认源和 index 都指向 `raw.githubusercontent.com`（本机不可达） | 01 会换成清华源；手动同款命令见 §3.5 |
| 6.15 | `rosdep update` 报 `rosdep data ... is not a YAML dictionary` | 用了返回 HTML 的坏镜像（fishros 那套） | 用清华 TUNA（01 已内置） |
| 6.16 | GitHub 直连时通时断（本机 200/000 交替） | 网络策略 | 克隆/下载一律 `https://gh-proxy.com/https://github.com/...`；verify 里这条只算 WARN |

---

## 7. 之后编译/跑仿真（不属于本任务，留给编译阶段）

```bash
# 0) 每次新终端（bashrc 已配好，一般不用手动 source）
source /opt/ros/humble/setup.bash
source ~/rm_ws/install/setup.bash

# 1) 打 3 个补丁（按 migration/daedalus-patches.txt，手工改）
# 2) 编译 rm_interfaces（r2r 前提）
cd ~/rm_ws && colcon build && source install/setup.bash

# 3) 编译 daedalus（必须带 --no-default-features --features ros2）
cd ~/work/bevy_robomaster_simulator
. "$HOME/.cargo/env"
cargo build --release -j8 --no-default-features --features ros2

# 4) assets 软链（补丁 2）
ln -s "$(pwd)/assets" target/release/assets

# 5) 跑
./target/release/daedalus
# 成功标志：日志出现 "ROS2 integration enabled"，AdapterInfo 是真 GPU，fps 60+

# 6) 验三话题
ros2 topic hz /image_raw               # 应 >30Hz
ros2 topic echo /camera_info --once    # K=1303.675, D=0
```

S0 录数据（≥5 场景 × ≥20s）：`~/s0-harness/record_scenarios.sh`；**先按 F5 开自瞄 + 等 `/tf` 有数**。

---

## 8. 哪些步骤 sudo 必须你手输密码（agent 做不了）

1. `sudo bash setup/01-root-setup.sh`（装 clang/驱动/改 rosdep 源/写 bashrc）
2. `sudo reboot`（NVIDIA open 驱动生效）
3. 以后任何 `sudo apt install ...`、`sudo prime-select ...`、`sudo mount ...`
4. 如果 Secure Boot 开着，装驱动时还会弹 **MOK 密码框**（需要你在机器前输入；本机 `mokutil --sb-state` = SecureBoot disabled，不会弹）

`setup/02-user-setup.sh` 和 `setup/verify-env.sh` **完全不需要 sudo**。

---

## 9. 回滚 / 清理

```bash
# 撤销 git 全局 gh-proxy 改写
git config --global --unset-all url."https://gh-proxy.com/https://github.com/".insteadOf

# 恢复 02 之前的 cargo 配置（备份在 ~/.cargo/config.toml.bak.<时间>）
ls ~/.cargo/config.toml.bak.*
mv ~/.cargo/config.toml.bak.<时间>   ~/.cargo/config.toml

# 撤销 bashrc 里本次加的行（4 行，grep 出来删掉即可）
grep -nE 'cargo/env|ros/humble|ROSDISTRO_INDEX_URL|rm_ws/install' ~/.bashrc
# 用编辑器删掉即可（都是 if/export 保护行，删了不影响系统）

# 驱动回退（如果 595-open 有问题）
sudo apt install -y nvidia-driver-580-open && sudo reboot
```

---

## 10. 脚本自检记录

- `bash -n setup/01-root-setup.sh`、`02-user-setup.sh`、`verify-env.sh`：全部通过
- `verify-env.sh` 真实输出已保存：`setup/verify-latest.txt`（每次跑可覆盖）
- 01 的驱动决策逻辑已用本机真实数据验证：`ubuntu-drivers devices` → `nvidia-driver-595`；内核日志命中 open 要求 → `nvidia-driver-595-open`；`apt-get -s` 会移除 580 全家；本机不是 Pascal（`PRE_TURING=0`）
- 02 幂等性：重复跑不重复备份 `~/.cargo/config.toml`、不重复追加 bashrc 行、克隆已存在则跳过（第二次运行已验证）
