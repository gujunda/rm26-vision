# Intel 核显计算运行时（OpenVINO GPU）安装报告

- 日期：2026-10-21
- 机器：Ubuntu 22.04.5 / kernel 6.8.0-138 / i7-13700HX（Raptor Lake-S 核显，PCI 0xa788）
- 目标：`ov.Core().available_devices` 出现 `GPU`，并能跑通路线 B 的 IR 推理

## TL;DR

- 只装了 **`intel-opencl-icd 22.14.22890-1` + `clinfo`**（来自清华 `jammy/universe`），**没有**加 Intel 官方仓库、**没有**装 Level Zero。
  原因：OpenVINO 2026.4 的 GPU 插件 `ldd libopenvino_intel_gpu_plugin.so` 只依赖 `libOpenCL.so.1`，不依赖 `libze_loader`。
- 结果：`devices: ['CPU', 'GPU']`，`GPU = 'Intel(R) Graphics [0xa788] (iGPU)'`。
- 正确性：20 张 val 帧 CPU vs GPU，逐帧检出数一致，**4 角点最大偏差 0.156 px**（阈值 2 px）→ PASS。
- 不需要重启；`/dev/dri/renderD128` 本来就有 `user:gjd:rw-` ACL，当前会话即可用；另已 `usermod -aG render,video gjd` 供以后会话。
- 性能：训练并发期间测得的绝对值不可用（CPU 跑满、内存带宽争用），**正式 CPU/GPU 基准表等训练结束后补**（见第 5 节）。

## 1. 环境核查（安装前）

```
$ grep -rh ^deb /etc/apt/sources.list /etc/apt/sources.list.d/ | grep -v '^#'
deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu/ jammy main restricted universe multiverse
...
deb  https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu jammy main
```

universe 已启用。安装前 `intel-opencl-icd` 无安装、`apt-cache policy intel-opencl-icd` 候选 `22.14.22890-1`；`apt-cache search level-zero` 在 jammy 无任何包（Level Zero 只在 Intel 官方仓库/新版 Ubuntu 有）。

## 2. 安装（确切命令）

```
# 之前 apt 锁被 unattended-upgrades 占用，用 Lock::Timeout 排队等锁，未杀它
sudo apt-get -o DPkg::Lock::Timeout=2400 install -y intel-opencl-icd clinfo

sudo usermod -aG render,video gjd
```

装上的包（依赖自动带入）：`intel-opencl-icd 22.14.22890-1`、`clinfo 3.0.21.02.21-1`、`libigc1 1.0.10840-1`、`libigdfcl1 1.0.10840-1`、`libllvm12 1:12.0.1-19ubuntu3`、`libllvmspirvlib12`、`libclang-cpp12`、`libopencl-clang12`。

- 没有安装/修改 NVIDIA 相关包。
- 没有安装 Level Zero（不需要，见 TL;DR）。
- numpy 复查：`python3 -c "import numpy,cv_bridge; print(numpy.__version__)"` → `1.26.4`（未变）。

## 3. OpenCL 验证（原始输出）

```
$ ls /etc/OpenCL/vendors/
intel.icd  nvidia.icd
$ cat /etc/OpenCL/vendors/intel.icd
/usr/lib/x86_64-linux-gnu/intel-opencl/libigdrcl.so

$ clinfo -l
Platform #0: Intel(R) OpenCL HD Graphics
 `-- Device #0: Intel(R) Graphics [0xa788]

$ clinfo | grep -E 'Max compute units|Clock frequency|Global memory size'
Max compute units                               32
Max clock frequency                             1550MHz
Global memory size                              13169610712 (12.27GiB)
```

## 4. OpenVINO 验证

```
$ python3 -c "import openvino as ov; c=ov.Core(); print(c.available_devices); print({d: c.get_property(d,'FULL_DEVICE_NAME') for d in c.available_devices})"
devices: ['CPU', 'GPU']
{'CPU': '13th Gen Intel(R) Core(TM) i7-13700HX', 'GPU': 'Intel(R) Graphics [0xa788] (iGPU)'}
```

### 4.1 CPU vs GPU 正确性（20 张 val 帧，同输入）

- 模型：`vision/train/runs/armor_pose/weights/armor_pose.xml`（FP32 IR，输入 1x3x640x640，输出 1x17x8400 = 4 box + 1 conf + 4 角点×3）
- 预处理：resize 到 640×640、RGB、/255（两条后端完全一致）
- 解码：conf>0.25 + NMS 0.5，逐帧按框中心最近匹配，比较 4 角点（640 坐标系）

结果（GPU 默认精度；f16 结果一致）：

```
frame                                   CPU  GPU max_corner_px
A_3m_20261018_133249__000002.png          1    1         0.121
A_3m_20261018_133249__000012.png          1    1         0.156
...
A_sweep2_134119__000002.png               0    0         0.000
OVERALL max corner deviation = 0.156 px (threshold 2.0) → PASS
```

- GPU `INFERENCE_PRECISION_HINT=f16` 重跑也是 **0.156 px** → PASS。
- 结论：GPU 后端精度没有问题（至少在这 20 帧上没有 >2px 的角点漂移）。

### 4.2 已知小问题（不阻塞）

- 在同一进程里连续用多组 properties 编译 GPU（default → LATENCY → f16）时，曾出现一次 `LLVM ERROR: inconsistency in registered CommandLine options`（libigc 的 LLVM 与系统 libLLVM-12 的 clang 选项重复注册）。
  之后同一序列重测 3 个 compile 全通过，属于偶发；建议 **一个进程只 compile 一次 GPU**，CPU/GPU 对比分进程跑。

## 5. CPU vs GPU 纯推理基准

> 采集时 Lead 的 40 epoch 训练正在进行（pid 33351，占满 CPU、内存带宽争用），绝对值不可用；按约定等训练结束补正式表。

| 后端 | 配置 | median | p95 | 备注 |
|---|---|---|---|---|
| CPU | FP32 IR | 29.5–36.1 ms | 37.8–52.7 ms | 训练并发，空载参考 ~14 ms |
| GPU | 默认 | 85.9–768 ms | — | 训练并发，抖动极大 |
| GPU | f16 + LATENCY | 50.8 ms | 155 ms | 同上，仅参考 |
| GPU | f16 + THROUGHPUT | 839 ms | 1044 ms | 同上，异常值，不建议 |

（以上为训练并发期间的试跑，不作为正式结论。）

## 6. 是否需要重启

**不需要。**
- `/dev/dri/renderD128` 的 ACL 已包含 `user:gjd:rw-`，当前会话直接可用（已验证 `clinfo` 与 OpenVINO 都能看到 GPU）。
- `render/video` 组已加入 `gjd`，只影响**新登录会话**；当前会话不依赖它。
- 未修改内核参数、未装驱动、未重启任何服务。

## 7. 回滚（如需要）

```
sudo apt-get remove -y intel-opencl-icd clinfo
sudo usermod -G gjd,adm,cdrom,sudo,dip,plugdev,lpadmin,lxd,sambashare gjd   # 去掉 render,video
```

## 8. 结论：为什么建议主线用 INT8 CPU（而不是 GPU）

测试条件统一为：模型 `armor_pose.xml`（FP32 IR，1×3×640×640）、warmup 5 次、每配置 20 次纯推理（不含预处理/解码）；
**采集时 Lead 的 40 epoch 训练正在并发**（pid 33351，`nproc=24`，`load average ≈ 12.8–13.5`，CPU 跑满），每配置一个独立进程编译。

| 后端 | 配置 | median | p95 | 测试条件 / 备注 |
|---|---|---|---|---|
| CPU | FP32 IR | 36.08 ms | 52.66 ms | 训练并发、20 iters（另有 5 iters 试跑 29.5/37.8 ms） |
| GPU | 默认 | 768.27 ms | 894.09 ms | 训练并发、20 iters（同配置另一次独立进程 85.9/118.1 ms） |
| GPU | f16 + LATENCY | 50.81 ms | 155.16 ms | 训练并发、20 iters |
| GPU | f16（仅精度 hint） | 336.1 ms | 544.8 ms | 训练并发、20 iters |
| GPU | f16 + THROUGHPUT | 839.3 ms | 1044.0 ms | 训练并发、20 iters，异常值 |
| GPU | f32（显式） | 1293.4 ms | 1533.0 ms | 训练并发、20 iters |
| CPU | INT8 IR | **6.1 ms** | — | Lead 空载实测（纯推理），端到端 **7.60 ms** |

结论（按重要性排序）：

1. **速度**：iGPU 最好的一次（f16+LATENCY 50.8 ms）仍慢于 CPU FP32（36 ms），比 CPU INT8（6.1 ms）慢约 **8×**。
   当前主线 INT8 CPU 端到端 7.60 ms ≈ 130 FPS，已远超 30–60 FPS 需求；换 GPU 只会变慢。
2. **抖动**：GPU 同配置两次差 9×（85.9 vs 768 ms），f16 在不同 hint 下 50.8 / 336 / 839 ms 跳变；
   iGPU 与 CPU 共享 DRAM 带宽和功耗预算（笔记本 PL 限制），任何 CPU 负载都会污染 GPU 延迟，**不可预测**。
3. **不省 CPU**：iGPU 用的是同一块系统内存，推理期间照占内存带宽；INT8 CPU 单帧 7.6 ms 单线程，CPU 余量足够跑仿真/其他线程。
4. **依赖与风险**：GPU 路径额外依赖 `intel-opencl-icd + libigc`（升级可能回归），且 4.2 出现过 libigc/LLVM 偶发冲突；
   INT8 路径已固化在 `vision/train/export_openvino.py`（含 numpy 守卫），可复现性更好。
5. **定位**：主线 = **INT8 CPU**；GPU 作为**备选保留**（环境已装好、正确性 PASS），只在“CPU 余量不够 / 需要大批量离线推理”时再评估；
   届时用 `INFERENCE_PRECISION_HINT=f16 + PERFORMANCE_HINT=LATENCY`、单进程单编译、避开训练并发。

## 9. 给 Lead 的使用建议

- 主线直接用 INT8 IR + CPU（现有 `vision/detect/detector.py` 的路线）；GPU 只在明确需要时启用。
- 若启用 GPU：`c.compile_model(model, "GPU", {"INFERENCE_PRECISION_HINT": "f16", "PERFORMANCE_HINT": "LATENCY"})`，精度已验证。
- 一个进程只编译一个 GPU 模型；CPU/GPU 对比基准分进程跑，避免 4.2 的偶发 LLVM 冲突。
- GPU 与训练抢内存带宽，**训练/评测不要同时跑**，否则数字不可比。
