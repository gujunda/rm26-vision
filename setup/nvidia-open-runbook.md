# NVIDIA 驱动疏通手册（RTX 5060 Laptop / Blackwell，2026-11-28 复核）

> 结论：**装的驱动分支错了**，不是没装、不是 prime-select、不是 Secure Boot。
> 闭源 `nvidia-driver-580` 的 `nvidia.ko` 在这张卡上 init 直接失败；
> 换成**同版本 open 分支** `nvidia-driver-580-open` 即可，只需 root 一条命令。
> 本文所有步骤都**不重启**也能完成（可选热替换）；重启会杀掉正在跑的 S1 训练。

---

## 1. 现场证据（只读采集，2026-11-28 08:55）

| 项 | 值 | 判断 |
|---|---|---|
| 系统 / 内核 | Ubuntu 22.04.5，`6.8.0-138-generic` | 正常 |
| GPU | `0000:02:00.0`，PCI `10de:2d19`，RTX 5060 Laptop（Blackwell/RTX 50） | 必须 open 模块 |
| 已装驱动 | `nvidia-driver-580 580.178.04-0ubuntu0.22.04.1` | ❌ 闭源分支 |
| 已加载模块 | `/lib/modules/6.8.0-138-generic/kernel/nvidia-580/nvidia.ko`，`modinfo -F license` = **NVIDIA** | ❌ 闭源 `.ko` |
| 内核日志 | `NVRM: installed in this system requires use of the NVIDIA open kernel modules.`<br>`NVRM: GPU 0000:02:00.0: RmInitAdapter failed! (0x22:0x56:897)`<br>`[drm:nv_drm_dev_load] Failed to allocate NvKmsKapiDevice` | 根因 |
| `/proc/driver/nvidia/gpus/0000:02:00.0` | 存在，但 `Video BIOS: ??`、`GPU Firmware: N/A`、Video Memory 未知 | 适配器没起来，只有 PCI 枚举 |
| PCI 电源 | `power_state=D3cold`、`runtime_status=suspended`（`NVreg_DynamicPowerManagement=0x02`） | 正常省电，非故障 |
| 显示 | X11 跑在 **Intel** `0000:00:02.0`（card1/eDP-1），`prime-select` = `on-demand` | 换驱动不影响桌面 |
| Secure Boot | efivar SecureBoot = 0（**关闭**） | DKMS 未签名模块可直接加载 |
| 构建前提 | `linux-headers-6.8.0-138-generic` 已装；`dkms`/`gcc-12` 未装（apt 会带上） | 可编译 |
| 设备节点 | `ModifyDeviceFiles=1` + `/lib/udev/rules.d/71-nvidia.rules`；`nvidia-modprobe` 未装 | 不阻塞（模块自建节点） |

> 说明：在 agent 的沙箱 shell 里 `nvidia-smi` 永远报 `couldn't communicate with the NVIDIA driver`，
> 因为沙箱把 `/dev` 换成了空 tmpfs（`/proc/self/mountinfo` 可见）。**验证必须在真实终端里做。**

## 2. 为什么现在还是坏的

`setup/01-root-setup.sh` 第 311 行起早就写好了「诊断 → 换 open 模块」的逻辑
（`--driver-mode=open`），`setup/README.md` §5 也记录了 2026-10-17 的同样结论；
但 S0 环境阶段是带 `--no-driver` 装的，之后没人再跑过驱动那一步 → 结论留在文档里，驱动没换。

## 3. 修法（最小改动：580 闭源 → 580 open，同版本）

`apt-get -s install nvidia-driver-580-open` 的模拟结果（2026-11-28）：

- **卸载 2 个**：`nvidia-driver-580`、`nvidia-kernel-source-580`
- **安装 10 个**：`nvidia-driver-580-open`、`nvidia-dkms-580-open`、`nvidia-kernel-source-580-open`
  + `dkms`、`gcc-12`、`cpp-12`、`libgcc-12-dev`、`libasan8`、`libtsan2`、`dctrl-tools`
- 桌面相关（`xserver-xorg-video-nvidia-580`、`nvidia-prime`、`nvidia-utils-580`）保留不动

```bash
# 1) 装 open 分支（deb 下载 ~46MB；dkms 现场编一次模块，3–8 分钟、占满 CPU）
sudo apt-get install -y nvidia-driver-580-open

# 2) 装完先确认盘上模块已经换成 open（不需要重启就能查）
modinfo -F license  nvidia    # 期望：Dual MIT/GPL   （闭源是 NVIDIA）
modinfo -F filename nvidia    # 期望：.../updates/dkms/nvidia.ko
```

若 `modinfo -F filename nvidia` 仍指向旧的 `.../kernel/nvidia-580/nvidia.ko`（说明残留的预编译闭源包
优先级更高，罕见），再清掉它并重建模块依赖：

```bash
sudo apt purge linux-modules-nvidia-580-6.8.0-138-generic linux-modules-nvidia-580-generic-hwe-22.04 \
               linux-objects-nvidia-580-6.8.0-138-generic linux-signatures-nvidia-6.8.0-138-generic
sudo depmod -a && modinfo -F filename nvidia
```

也可以直接跑仓库里幂等的总脚本（会顺带补齐缺的工具，3–8 分钟）：

```bash
sudo bash setup/01-root-setup.sh --skip-ros --driver-mode=open
```

## 4. 不重启就生效：热替换模块（当前没有进程占用 nvidia，安全）

此时 GPU 从来没初始化成功，也没有任何进程用 nvidia（`nvidia_drm` 引用计数 0，
S1 训练是 CPU 跑的，`GPU_mem 0G`），所以卸载/重载不会打断考核会话：

```bash
# 前提：第 3 步装完，且 `modinfo -F license nvidia` 已是 Dual MIT/GPL
sudo systemctl stop nvidia-persistenced
sudo rmmod nvidia_drm nvidia_modeset nvidia_uvm nvidia
sudo modprobe nvidia nvidia_uvm nvidia_drm
sudo systemctl start nvidia-persistenced

nvidia-smi -L          # 期望：GPU 0: NVIDIA GeForce RTX 5060 Laptop GPU (UUID: GPU-6de36028-...)
```

若 `rmmod` 提示 `Module nvidia is in use`（说明有进程真的在用）：
**不要强卸**，直接等训练跑完再 `sudo reboot` 即可，装好的 open 模块下次启动自动生效。

## 5. 验证 / 回退

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv   # 期望 580.178.04 + 8GB 左右
cat /proc/driver/nvidia/gpus/0000:02:00.0/information                  # Video BIOS 不再是 ??
bash setup/verify-env.sh                                               # 第 02 行应从 FAIL 变 PASS
```

回退（闭源 580 原样装回去，仍会坏，仅用于恢复软件栈一致）：

```bash
sudo apt-get install -y nvidia-driver-580 && sudo reboot
```

## 6. 与「考核会话」的冲突边界

| 动作 | 对正在跑的 S1 训练（epoch 11/20，纯 CPU）的影响 |
|---|---|
| `apt-get install nvidia-driver-580-open` | 不重启、不动 ROS/仿真/训练进程；下载 ~46MB，dkms 编译 3–8 分钟会抢 CPU 并持有 dpkg 锁 |
| 热替换 nvidia 模块 | 无影响（没有进程用 nvidia） |
| `sudo reboot` | **会杀掉训练**（有 `last.pt`，可从第 10 轮续训，但会丢当前 epoch） |
| `ubuntu-drivers autoinstall` | 会重装**闭源** 580，白折腾 —— 不要跑 |
| `prime-select nvidia` / 重登 | 与根因无关，不要试 |

---

### 附：README §5 里「推荐 595-open」的说明

2026-10 时 `ubuntu-drivers` 推荐的是 595 分支；现在 jammy-updates 里 580 的 open 变体
（`580.178.04-0ubuntu0.22.04.1`）已经可以直接装，**同版本换 open** 比跨大版本更稳
（不用重装 23 个包、不用动 `xserver-xorg-video-nvidia-580`）。
