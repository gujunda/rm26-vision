#!/usr/bin/env python3
"""S1 识别节点：订阅 /image_raw，发布 /vision/armors 与 /vision/debug_image。

两条路线，用 backend 参数切换：
  backend = 'lightbar'（默认，路线 A：灯条几何法）
  backend = 'openvino' | 'onnx' | 'auto'（路线 B：YOLOv8n-pose + OpenVINO INT8，输出 4 角点）

参数（全部外置，I9 要求）:
  params_file    : 灯条法参数 YAML（默认包的 config/params.yaml）
  params         : 直接覆盖配置的 JSON 字符串（可选，便于调参实验）
  backend        : 检测后端（默认 lightbar）
  model_path     : 路线 B 模型路径覆盖（默认空 → 用 yolo_detector 内置 INT8 IR / ONNX）
  classes        : 路线 B 类别名覆盖，逗号分隔（默认空 → 按模型输出通道数自动取）
  publish_debug  : 是否发布可视化调试图（默认 true）
  debug_every_n  : 每 N 帧发一次调试图（默认 1）
  solve_pnp      : 是否对每个 armor 做 S2 PnP 解算（默认 true）
  pnp_max_reproj : PnP 重投影误差上限（px），超过则视为无效解（默认 5.0）
  camera_info_topic : 内参来源（默认 /camera_info；为空则用 pnp.py 的 CAM_K）

输出契约（/vision/armors，ArmorObsArray）：
  corners[8] / label / color / size / score  ← S1
  dist(米) / yaw(rad) / pitch(rad)          ← S2 PnP（solve_armor_pose）
  dist 为 nan 表示该帧解算失败。

指标（对应考核 I2）：每帧纯检测耗时（不含绘图）的中位数/P95，每 summary_period 打印一次。
"""
import json
import os
import statistics
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CameraInfo, Image
from vision_interfaces.msg import ArmorObs, ArmorObsArray

from vision_detect.detector import detect, draw_debug, load_params


def load_pnp_solver():
    """加载 S2 解算器 vision/solve/pnp.py。

    节点安装后位于 ros_ws/install/.../vision_detect，而 pnp.py 在仓库根 vision/solve/，
    故从本文件向上逐级找 `vision/solve/pnp.py`，找到就把仓库根插进 sys.path。
    找不到时返回 (None, None)，节点退化成「只发 S1 字段」，不会崩。
    """
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        if os.path.isfile(os.path.join(d, 'vision', 'solve', 'pnp.py')):
            if d not in sys.path:
                sys.path.insert(0, d)
            try:
                from vision.solve.pnp import CAM_K, solve_armor_pose
                return solve_armor_pose, CAM_K
            except Exception as exc:                              # noqa: BLE001
                print(f'[vision_detect] import vision.solve.pnp 失败: {exc}', file=sys.stderr)
                return None, None
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None, None


_solve_armor_pose, _CAM_K = load_pnp_solver()


def imgmsg_to_bgr(msg: Image) -> np.ndarray:
    """手工转换，避免 cv_bridge 与 numpy 版本冲突（本机踩过）。"""
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    if msg.encoding in ('rgb8', 'bgr8'):
        arr = buf.reshape(msg.height, msg.width, 3)
        return arr[:, :, ::-1].copy() if msg.encoding == 'rgb8' else arr.copy()
    if msg.encoding == 'mono8':
        arr = buf.reshape(msg.height, msg.width)
        return np.repeat(arr[:, :, None], 3, axis=2).copy()
    raise ValueError(f'unsupported encoding: {msg.encoding}')


def bgr_to_imgmsg(bgr: np.ndarray, stamp, frame_id: str) -> Image:
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height, msg.width = bgr.shape[:2]
    msg.encoding = 'bgr8'
    msg.is_bigendian = False
    msg.step = msg.width * 3
    msg.data = bgr.tobytes()
    return msg


class DetectNode(Node):
    def __init__(self, backend=None, model_path=None, classes=None):
        super().__init__('vision_detect')
        default_params = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config', 'params.yaml')
        self.declare_parameter('params_file', default_params)
        self.declare_parameter('params', '')
        self.declare_parameter('backend', backend if backend else 'lightbar')
        self.declare_parameter('model_path', model_path or '')
        self.declare_parameter('classes', classes or '')
        self.declare_parameter('publish_debug', True)
        self.declare_parameter('debug_every_n', 1)
        self.declare_parameter('summary_period_sec', 2.0)
        self.declare_parameter('solve_pnp', True)
        self.declare_parameter('pnp_max_reproj', 5.0)
        self.declare_parameter('camera_info_topic', '/camera_info')

        cfg_path = self.get_parameter('params_file').value
        cfg = load_params(cfg_path) if os.path.exists(cfg_path) else {}
        override = self.get_parameter('params').value
        if override:
            cfg.update(json.loads(override))
        self.cfg = cfg
        self.backend = self.get_parameter('backend').value or 'lightbar'
        self.model_path = self.get_parameter('model_path').value or ''
        self.classes = self.get_parameter('classes').value or ''
        self.publish_debug = bool(self.get_parameter('publish_debug').value)
        self.debug_every_n = max(1, int(self.get_parameter('debug_every_n').value))
        self.summary_period = float(self.get_parameter('summary_period_sec').value)

        # ---- S2：PnP 解算器 ------------------------------------------------
        self.solve_pnp = bool(self.get_parameter('solve_pnp').value) and _solve_armor_pose is not None
        self.pnp_max_reproj = float(self.get_parameter('pnp_max_reproj').value)
        self.K = np.array(_CAM_K, dtype=np.float64) if _CAM_K is not None else None
        self._pnp_ok = 0
        self._pnp_fail = 0

        # ---- 后端选择 -----------------------------------------------------
        self._use_yolo = self.backend in ('openvino', 'onnx', 'auto')
        if self._use_yolo:
            from vision_detect import yolo_backend
            yolo_cfg = {'backend': self.backend}
            if self.model_path:
                yolo_cfg['model_path'] = self.model_path
            if self.classes:
                yolo_cfg['classes'] = [c.strip() for c in self.classes.split(',') if c.strip()]
            self._detect = yolo_backend.detect
            self._draw = yolo_backend.draw_debug
            self._detect_cfg = yolo_cfg
        else:
            self._detect = detect
            self._draw = draw_debug
            self._detect_cfg = self.cfg

        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST)
        self.sub = self.create_subscription(Image, '/image_raw', self.on_image, qos)
        self.pub_armors = self.create_publisher(ArmorObsArray, '/vision/armors', 10)
        self.pub_debug = (self.create_publisher(Image, '/vision/debug_image', 2)
                          if self.publish_debug else None)
        # 内参：默认用 pnp.py 的 CAM_K（brief 的 1440×1080 无畸变内参），
        # 收到 /camera_info 后用广播的内参覆盖（同一套参数，等价；换相机时更稳）。
        self.ci_topic = self.get_parameter('camera_info_topic').value or ''
        self.sub_ci = (self.create_subscription(CameraInfo, self.ci_topic, self.on_camera_info, qos)
                       if (self.ci_topic and self.solve_pnp) else None)

        self._n = 0
        self._times = []
        self._pnp_times = []
        self._dec = []
        self._fw = 0          # 本统计窗口帧数
        self._aw = 0          # 本统计窗口检出数
        self._last_summary = time.time()
        self.get_logger().info(
            f'vision_detect 启动: backend={self.backend} params={cfg_path} '
            f'debug={self.publish_debug} qos=best_effort depth5 '
            f'solve_pnp={self.solve_pnp} pnp1={_solve_armor_pose is not None}')

    def on_camera_info(self, msg: CameraInfo):
        K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        if K[0, 0] > 0 and K[1, 1] > 0:
            if self.K is None or not np.allclose(self.K, K):
                self.get_logger().info(
                    f'内参更新自 {self.ci_topic}: fx={K[0,0]:.3f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}')
            self.K = K
        if self.sub_ci is not None:      # 内参基本不变，取一帧就够
            self.destroy_subscription(self.sub_ci)
            self.sub_ci = None

    def solve_pose(self, a):
        """对单块装甲做 PnP，把 dist/yaw/pitch 写回 ArmorObs（失败时 dist=nan）。"""
        if not self.solve_pnp or self.K is None:
            return
        try:
            pose = _solve_armor_pose(a.corners, a.size, self.K)
        except Exception as exc:                                  # noqa: BLE001
            self.get_logger().warn(f'PnP 解算异常: {exc}')
            pose = None
        if pose is not None and pose.valid and pose.reproj_err <= self.pnp_max_reproj:
            a.dist, a.yaw, a.pitch = pose.dist, pose.yaw, pose.pitch
            self._pnp_ok += 1
        else:
            a.dist, a.yaw, a.pitch = float('nan'), float('nan'), float('nan')
            self._pnp_fail += 1

    def on_image(self, msg: Image):
        t0 = time.perf_counter()
        try:
            bgr = imgmsg_to_bgr(msg)
        except Exception as exc:                                  # noqa: BLE001
            self.get_logger().warn(f'图像解码失败: {exc}')
            return
        t_dec = time.perf_counter()

        armors, dbg = self._detect(bgr, self._detect_cfg)
        t_det = time.perf_counter()
        for a in armors:                     # S2：PnP 解算（单独计时，不污染 S1 的 I2 口径）
            self.solve_pose(a)
        t_pnp = time.perf_counter()

        out = ArmorObsArray()
        out.header = msg.header
        for a in armors:
            obs = ArmorObs()
            obs.corners = a.corners.reshape(-1).astype(np.float32).tolist()
            obs.label = a.label
            obs.color = a.color
            obs.size = a.size
            obs.score = float(a.score)
            obs.dist = float(a.dist)
            obs.yaw = float(a.yaw)
            obs.pitch = float(a.pitch)
            out.armors.append(obs)
        self.pub_armors.publish(out)

        if self.pub_debug is not None and (self._n % self.debug_every_n == 0):
            vis = self._draw(bgr, armors, dbg, show_mask=False)
            self.pub_debug.publish(bgr_to_imgmsg(vis, msg.header.stamp, msg.header.frame_id))

        # 指标：只统计 decode 之后的纯检测（I2 口径），decode 单独记
        self._times.append((t_det - t_dec) * 1000.0)
        self._pnp_times.append((t_pnp - t_det) * 1000.0)
        self._dec.append((t_dec - t0) * 1000.0)
        self._n += 1
        self._fw += 1
        self._aw += len(armors)
        now = time.time()
        if now - self._last_summary >= self.summary_period:
            dt = now - self._last_summary
            p50 = statistics.median(self._times) if self._times else 0.0
            p95 = float(np.percentile(self._times, 95)) if self._times else 0.0
            self.get_logger().info(
                f'[汇总] 帧率={self._fw / max(dt, 1e-6):.1f} Hz  '
                f'检测耗时 p50={p50:.2f} ms p95={p95:.2f} ms  '
                f'PnP p50={(statistics.median(self._pnp_times) if self._pnp_times else 0):.3f} ms  '
                f'解码 p50={(statistics.median(self._dec) if self._dec else 0):.2f} ms  '
                f'本段帧数={self._fw} 平均检出={self._aw / max(self._fw, 1):.2f}')
            self._times.clear()
            self._pnp_times.clear()
            self._dec.clear()
            self._fw = 0
            self._aw = 0
            self._last_summary = now

def main(args=None):
    # 支持 `--backend openvino` / `--model <path>` / `--classes B1,B2,...` 这类命令行开关，
    # 其余参数（含 --ros-args ...）原样交给 rclpy。
    argv = list(sys.argv[1:] if args is None else args)
    overrides = {}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ('--backend', '--model', '--classes'):
            if i + 1 >= len(argv):
                print(f'{a} 缺少参数值', file=sys.stderr)
                return 1
            overrides[a[2:]] = argv[i + 1]
            del argv[i:i + 2]
        else:
            i += 1
    rclpy.init(args=argv)
    node = DetectNode(
        backend=overrides.get('backend'),
        model_path=overrides.get('model'),
        classes=overrides.get('classes'))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
