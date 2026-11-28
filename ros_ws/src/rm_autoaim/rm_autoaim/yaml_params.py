# -*- coding: utf-8 -*-
"""YAML 参数加载 + 参数绑定。

## 为什么需要这个模块

考核硬性要求「所有参数外置到带注释的配置文件」，并且节点要能两种方式跑：

    ros2 run rm_autoaim image_monitor
    ros2 launch rm_autoaim monitor.launch.py

`ros2 launch` 会把 `parameters=[yaml文件]` 注入节点，这没问题。
但裸 `ros2 run` 时 rclpy **不会**自动读任何 YAML，于是参数就退化成代码里的默认值
——那就等于硬编码。所以这里显式加载一次 YAML，把 YAML 里的值当作
`declare_parameter` 的默认值。

## 优先级（高 → 低）

    1. 外部显式覆盖：`--ros-args -p name:=value` 或 `--ros-args --params-file x.yaml`
       —— 由 rclpy 在 declare 时自动生效，本模块完全不干预；
    2. 本模块加载的 YAML（`params_file` 参数指定，或安装目录下的默认 params.yaml）；
    3. 代码内 code_default（仅用于 YAML 缺键时的容错，正常运行不会用到）。

这样 `ros2 run ... --ros-args -p print_period_sec:=0.5` 依然能临时压过 YAML。
"""
import os

try:
    import yaml
except ImportError:  # pragma: no cover - 正常环境一定有 python3-yaml
    yaml = None

#: 包名，用于在 share/ 下定位默认参数文件
PACKAGE_NAME = 'rm_autoaim'
#: 默认参数文件名
DEFAULT_PARAMS_FILENAME = 'params.yaml'


def resolve_installed_params_file(filename=DEFAULT_PARAMS_FILENAME):
    """返回已安装的默认参数文件绝对路径；找不到则返回空串。

    依赖 ament_index_python 定位 share/rm_autoaim/config/params.yaml。
    colcon build 之后该文件一定存在（见 setup.py 的 data_files）。
    """
    try:
        from ament_index_python.packages import get_package_share_directory
    except ImportError:
        return ''
    try:
        share = get_package_share_directory(PACKAGE_NAME)
    except Exception:
        return ''
    path = os.path.join(share, 'config', filename)
    return path if os.path.isfile(path) else ''


def load_yaml_document(path):
    """读 YAML 文件为 dict；任何异常都返回空 dict 并附带原因。

    返回值: (document_dict, error_message_or_empty)
    """
    if not path:
        return {}, '未提供路径'
    if yaml is None:
        return {}, 'python3-yaml 未安装'
    if not os.path.isfile(path):
        return {}, '文件不存在: %s' % path
    try:
        with open(path, 'r', encoding='utf-8') as fh:
            doc = yaml.safe_load(fh)
    except Exception as exc:
        return {}, 'YAML 解析失败: %s' % exc
    if doc is None:
        return {}, 'YAML 为空文件'
    if not isinstance(doc, dict):
        return {}, 'YAML 顶层不是映射(dict)'
    return doc, ''


def extract_node_params(doc, node_name):
    """从 YAML 文档里取出属于某节点的参数，合并 `/**` 通配段。

    ROS2 参数文件的标准结构：

        /image_monitor:
          ros__parameters:
            image_topic: /image_raw
        /**:
          ros__parameters:
            fps_source: header

    这里同时兼容带/不带前导斜杠的节点名写法，
    并且 `/**` 通配段先铺底、具体节点段再覆盖。
    """
    merged = {}

    def _take(key):
        section = doc.get(key)
        if isinstance(section, dict):
            params = section.get('ros__parameters')
            if isinstance(params, dict):
                merged.update(params)

    # 先通配，后具体，保证具体节点优先
    _take('/**')
    for candidate in ('/' + node_name, node_name):
        _take(candidate)
    return merged


class ParamBinder:
    """把前述三级优先级封装成一个 `get()` 调用。

    用法::

        binder = ParamBinder(node, yaml_params)
        self.topic = binder.get('image_topic', '/image_raw')
    """

    def __init__(self, node, yaml_params, logger=None):
        self._node = node
        self._yaml = dict(yaml_params or {})
        self._logger = logger
        #: 记录哪些参数最终值来自 YAML（用于启动时自检打印）
        self.from_yaml = set()
        #: 记录哪些参数走了代码兜底
        self.used_code_default = set()

    def get(self, name, code_default):
        """声明参数并返回最终生效值。"""
        if self._node.has_parameter(name):
            return self._node.get_parameter(name).value

        if name in self._yaml:
            try:
                self._node.declare_parameter(name, self._yaml[name])
                self.from_yaml.add(name)
                return self._node.get_parameter(name).value
            except Exception as exc:
                # YAML 里的类型与代码兜底类型冲突时退化为兜底值，不让节点崩
                if self._logger is not None:
                    self._logger.warn(
                        '参数 %s 的 YAML 值 %r 声明失败(%s)，改用代码默认值 %r'
                        % (name, self._yaml[name], exc, code_default))

        self._node.declare_parameter(name, code_default)
        self.used_code_default.add(name)
        return self._node.get_parameter(name).value

    def report(self):
        """一行式自检摘要，便于确认「参数到底从哪来的」。"""
        return ('来自YAML=%d项 %s | 代码兜底=%d项 %s'
                % (len(self.from_yaml), sorted(self.from_yaml),
                   len(self.used_code_default), sorted(self.used_code_default)))
