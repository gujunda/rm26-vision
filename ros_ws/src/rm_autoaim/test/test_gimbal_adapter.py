#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""rm_autoaim 的 host 侧自检（**不需要 ROS2 / rm_interfaces**）。

为什么这个测试有存在价值
------------------------
`gimbal_adapter.py` 里最容易出错的逻辑是**纯计算**的，与 ROS2 无关：

  * pitch 的「自竖直轴起算」换算（水平 = 90）
  * `distance == -1.0` 的硬性拒绝（否则云台静默不动）
  * 符号 / 零点偏置
  * 「丢失」消息的构造

这些都能在没有 rclpy、没有 rm_interfaces 的 host 上直接跑，
所以把最重要的正确性验证放在**编译之前**，而不是等 colcon build 完再发现。

同时做两件静态检查：
  1. 全部 .py 语法编译；
  2. `config/params.yaml` 与代码的一致性：
     - params.yaml 里**不能有嵌套 dict**（ROS2 ParameterValue 无结构体类型）；
     - params.yaml 里**不能有代码从不读取的键**（抓 stale key，例如契约确认前
       遗留的 `active_profile` / `cli_angle_unit` / `profiles`）。

用法
----
    python3 test/test_gimbal_adapter.py        # 独立运行
    pytest test/test_gimbal_adapter.py         # 也兼容 pytest
"""
import io
import os
import py_compile
import re
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE)                 # .../rm_autoaim
CODE_DIR = os.path.join(PKG_ROOT, 'rm_autoaim')
PARAMS_YAML = os.path.join(PKG_ROOT, 'config', 'params.yaml')
LAUNCH_DIR = os.path.join(PKG_ROOT, 'launch')

# 让 `import rm_autoaim.*` 可用（host 上未 colcon build 也能测）
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from rm_autoaim.gimbal_adapter import (          # noqa: E402
    DISTANCE_LOST,
    GIMBAL_CMD_TOPIC,
    GIMBAL_CMD_TYPE,
    GimbalCommandAdapter,
    GimbalInterfaceError,
)

_FAILURES = []
_CHECKS = [0]


def check(cond, label, detail=''):
    """记录一条断言结果。"""
    _CHECKS[0] += 1
    if cond:
        print('  [PASS] %s' % label)
    else:
        print('  [FAIL] %s  %s' % (label, detail))
        _FAILURES.append('%s %s' % (label, detail))


def approx(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


# ---------------------------------------------------------------------------
# 测试替身：一个只实现适配层所需接口的假节点
# ---------------------------------------------------------------------------


class _FakeTime(object):
    def to_msg(self):
        return types.SimpleNamespace(sec=1, nanosec=2)


class _FakeClock(object):
    def now(self):
        return _FakeTime()


class _FakeLogger(object):
    def __init__(self):
        self.warnings = []

    def info(self, *a, **k):
        pass

    def warn(self, *a, **k):
        self.warnings.append(' '.join(str(x) for x in a))

    def error(self, *a, **k):
        pass


class _FakeNode(object):
    """dry-run 场景下不会调用 create_publisher，所以这里故意让它报错。"""

    def __init__(self):
        self.logger = _FakeLogger()

    def get_logger(self):
        return self.logger

    def get_clock(self):
        return _FakeClock()

    def create_publisher(self, *a, **k):
        raise AssertionError('dry_run 下不应创建 publisher')


def make_adapter(**profile_overrides):
    profile = {
        'topic': GIMBAL_CMD_TOPIC,
        'message_type': GIMBAL_CMD_TYPE,
        'header_stamp': True,
    }
    profile.update(profile_overrides)
    node = _FakeNode()
    ad = GimbalCommandAdapter(node, profile, dry_run=True, logger=node.get_logger())
    ad.setup()          # host 上没有 rm_interfaces -> 自动用占位对象
    return ad


# ---------------------------------------------------------------------------
# 1. 语法编译
# ---------------------------------------------------------------------------


def test_py_compile():
    print('\n[1] 语法编译（py_compile）')
    targets = []
    for d in (CODE_DIR, HERE, LAUNCH_DIR):
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.endswith('.py'):
                targets.append(os.path.join(d, fn))
    check(bool(targets), '找到待编译的 .py 文件', '数量=0')
    bad = []
    for path in targets:
        try:
            py_compile.compile(path, cfile=os.path.join(
                os.environ.get('TEMP', '/tmp'), 'rm_autoaim_pyc'), doraise=True)
        except py_compile.PyCompileError as exc:
            bad.append('%s: %s' % (os.path.basename(path), exc))
    check(not bad, '全部 %d 个 .py 编译通过' % len(targets), '; '.join(bad))


# ---------------------------------------------------------------------------
# 2. 角度约定（本项目最容易静默搞错的地方）
# ---------------------------------------------------------------------------


def test_pitch_vertical_reference():
    print('\n[2] pitch 基准 = 自竖直轴（水平 = 90）')
    ad = make_adapter(pitch_reference='vertical')
    m = ad.build(10.0, 90.0)
    check(approx(m.yaw, 10.0), 'yaw 原样透传（度）', 'got %r' % m.yaw)
    check(approx(m.pitch, 90.0), 'pitch=90 保持 90（即水平）', 'got %r' % m.pitch)
    m2 = ad.build(0.0, 45.0)
    check(approx(m2.pitch, 45.0), 'pitch=45 透传为 45（抬头到限位）', 'got %r' % m2.pitch)


def test_pitch_horizontal_reference():
    print('\n[3] pitch 基准 = 自水平面（水平 = 0）时自动 +90')
    ad = make_adapter(pitch_reference='horizontal')
    check(approx(ad.build(0.0, 0.0).pitch, 90.0),
          '水平(0) -> 发 90', 'got %r' % ad.build(0.0, 0.0).pitch)
    check(approx(ad.build(0.0, 10.0).pitch, 80.0),
          '抬头 10° -> 发 80', 'got %r' % ad.build(0.0, 10.0).pitch)
    check(approx(ad.build(0.0, -10.0).pitch, 100.0),
          '低头 10° -> 发 100', 'got %r' % ad.build(0.0, -10.0).pitch)


def test_signs_and_offsets():
    print('\n[4] 符号与零点偏置')
    ad = make_adapter(yaw_sign=-1.0, pitch_sign=1.0,
                      yaw_offset_deg=5.0, pitch_offset_deg=-2.0)
    m = ad.build(10.0, 90.0)
    check(approx(m.yaw, -10.0 + 5.0), 'yaw: -1*10+5 = -5', 'got %r' % m.yaw)
    check(approx(m.pitch, 90.0 - 2.0), 'pitch: 90-2 = 88', 'got %r' % m.pitch)


# ---------------------------------------------------------------------------
# 5. distance / -1.0 语义（决定性正确性）
# ---------------------------------------------------------------------------


def test_distance_rejects_lost_sentinel():
    print('\n[5] distance 语义：-1.0 必须被拒绝')
    ad = make_adapter()
    try:
        ad.build(0.0, 90.0, distance=-1.0)
        check(False, 'build(distance=-1.0) 应当抛错', '没有抛错')
    except GimbalInterfaceError as exc:
        check('distance' in str(exc) and '-1.0' in str(exc),
              'build(distance=-1.0) 抛出 GimbalInterfaceError', str(exc)[:80])

    try:
        make_adapter(default_distance=-1.0)
        check(False, 'default_distance=-1.0 应当构造失败', '没有抛错')
    except GimbalInterfaceError:
        check(True, 'default_distance=-1.0 在构造期即被拒绝')

    ok = ad.build(0.0, 90.0)
    check(not approx(ok.distance, -1.0), '正常指令的 distance 不是 -1.0',
          'got %r' % ok.distance)


def test_build_lost_is_explicit():
    print('\n[6] 「丢失」必须显式构造')
    ad = make_adapter()
    lost = ad.build_lost()
    check(approx(lost.distance, DISTANCE_LOST),
          'build_lost().distance == -1.0', 'got %r' % lost.distance)
    check(lost.fire_advice is False, 'build_lost().fire_advice == False',
          'got %r' % lost.fire_advice)


# ---------------------------------------------------------------------------
# 7. QoS 默认值必须等于 sensor_data()
# ---------------------------------------------------------------------------


def test_qos_defaults_match_sensor_data():
    print('\n[7] QoS 默认值 == r2r QosProfile::sensor_data()')
    ad = make_adapter()
    q = ad.qos_cfg
    check(q['reliability'] == 'best_effort',
          "reliability == 'best_effort'", 'got %r' % q['reliability'])
    check(q['durability'] == 'volatile',
          "durability == 'volatile'", 'got %r' % q['durability'])
    check(q['history'] == 'keep_last',
          "history == 'keep_last'", 'got %r' % q['history'])
    check(q['depth'] == 5, 'depth == 5', 'got %r' % q['depth'])


def test_topic_and_type_constants():
    print('\n[8] 话题与消息类型常量')
    check(GIMBAL_CMD_TOPIC == '/rm_gimbal/cmd',
          "话题 == '/rm_gimbal/cmd'", GIMBAL_CMD_TOPIC)
    check(GIMBAL_CMD_TYPE == 'rm_interfaces/msg/GimbalCmd',
          "类型 == 'rm_interfaces/msg/GimbalCmd'", GIMBAL_CMD_TYPE)
    check(GIMBAL_CMD_TOPIC != '/armor_solver/cmd_gimbal',
          '话题不是 README 的过时值 /armor_solver/cmd_gimbal')


# ---------------------------------------------------------------------------
# 9. header / 保留字段
# ---------------------------------------------------------------------------


def test_header_and_reserved_fields():
    print('\n[9] header 与仿真器不读的保留字段')
    ad = make_adapter(header_stamp=True, header_frame_id='gimbal_link')
    m = ad.build(1.0, 90.0)
    check(m.header.frame_id == 'gimbal_link', 'frame_id 被写入',
          'got %r' % m.header.frame_id)
    check(m.header.stamp.sec == 1, 'stamp 来自节点时钟', 'got %r' % m.header.stamp.sec)
    check(approx(m.yaw_diff, 0.0) and approx(m.pitch_diff, 0.0),
          'yaw_diff/pitch_diff 默认 0（仿真器不读）')


# ---------------------------------------------------------------------------
# 10. params.yaml 与代码一致性（静态检查）
# ---------------------------------------------------------------------------


def _load_yaml():
    try:
        import yaml
    except ImportError:
        return None, 'python3-yaml 不可用'
    with io.open(PARAMS_YAML, 'r', encoding='utf-8') as fh:
        return yaml.safe_load(fh), ''


def _read_param_names_from_code(py_path):
    """抓取代码里 `b.get('name'` / `binder.get('name'` 的参数名。"""
    with io.open(py_path, 'r', encoding='utf-8') as fh:
        src = fh.read()
    return set(re.findall(r"\bb\.get\(\s*'([A-Za-z0-9_]+)'", src))


def test_params_yaml_structure():
    print('\n[10] params.yaml 结构与一致性')
    doc, err = _load_yaml()
    if err:
        check(False, 'params.yaml 可解析', err)
        return
    check(isinstance(doc, dict), 'params.yaml 顶层是映射')

    node_sections = {k: v for k, v in doc.items() if isinstance(v, dict)}
    check(set(node_sections) == {'/image_monitor', '/manual_gimbal'},
          '恰好包含两个节点段',
          'got %s' % sorted(node_sections))

    # 10a. 不能有嵌套 dict（ROS2 ParameterValue 无结构体类型）
    nested = []
    for node, section in node_sections.items():
        params = (section or {}).get('ros__parameters') or {}
        for key, value in params.items():
            if isinstance(value, dict):
                nested.append('%s.%s' % (node, key))
    check(not nested,
          'ros__parameters 下无嵌套 dict（ROS2 不支持结构体参数）',
          '嵌套键: %s' % nested)

    # 10b. YAML 里的键必须真的被代码读取（抓 stale key）
    pairs = [('/image_monitor', 'image_monitor.py'),
             ('/manual_gimbal', 'manual_gimbal.py')]
    for node, fname in pairs:
        params = (node_sections.get(node) or {}).get('ros__parameters') or {}
        code_names = _read_param_names_from_code(os.path.join(CODE_DIR, fname))
        # params_file 是节点自己 declare 的（不走 binder）
        yaml_names = set(params) - {'params_file'}
        stale = sorted(yaml_names - code_names)
        check(not stale,
              '%s 的 YAML 键都被代码读取（无 stale key）' % node,
              '代码从不读取: %s' % stale)

    # 10c. 关键契约值必须是正确的（防止回退到旧值）
    mg = (node_sections.get('/manual_gimbal') or {}).get('ros__parameters') or {}
    check(mg.get('gimbal_topic') == '/rm_gimbal/cmd',
          'YAML gimbal_topic == /rm_gimbal/cmd',
          'got %r' % mg.get('gimbal_topic'))
    check(mg.get('gimbal_message_type') == 'rm_interfaces/msg/GimbalCmd',
          'YAML gimbal_message_type 正确',
          'got %r' % mg.get('gimbal_message_type'))
    check(mg.get('gimbal_qos_reliability') == 'best_effort',
          'YAML gimbal_qos_reliability == best_effort',
          'got %r' % mg.get('gimbal_qos_reliability'))
    check(mg.get('gimbal_qos_depth') == 5,
          'YAML gimbal_qos_depth == 5', 'got %r' % mg.get('gimbal_qos_depth'))
    check(not approx(mg.get('gimbal_default_distance', 0), DISTANCE_LOST),
          'YAML gimbal_default_distance != -1.0',
          'got %r' % mg.get('gimbal_default_distance'))
    check(approx(mg.get('pitch_deg_init', 0), 90.0),
          'YAML pitch_deg_init == 90（水平）',
          'got %r' % mg.get('pitch_deg_init'))
    check('active_profile' not in mg and 'profiles' not in mg,
          'YAML 已清除契约确认前的 active_profile/profiles 遗留键')


def test_launch_files_reference_valid_params():
    print('\n[11] launch 文件不引用已删除的参数')
    if not os.path.isdir(LAUNCH_DIR):
        check(False, 'launch 目录存在')
        return
    removed = ('active_profile', 'cli_angle_unit', 'profiles_key', 'angle_units')
    bad = []
    for fn in sorted(os.listdir(LAUNCH_DIR)):
        if not fn.endswith('.py'):
            continue
        with io.open(os.path.join(LAUNCH_DIR, fn), 'r', encoding='utf-8') as fh:
            src = fh.read()
        for name in removed:
            # 只看当作参数名用的写法：'name':
            if ("'%s'" % name) in src and (':%s' % name) not in src:
                pass
        # 严格检查：launch_arguments= / parameters= 里的键
        for m in re.finditer(r"'(active_profile|cli_angle_unit|profiles_key)'\s*:", src):
            bad.append('%s: %s' % (fn, m.group(1)))
    check(not bad, 'launch 文件没有引用已删除的参数', '; '.join(bad))


# ---------------------------------------------------------------------------
# 运行器
# ---------------------------------------------------------------------------


def main():
    print('=' * 74)
    print('rm_autoaim host 侧自检（无 ROS2 / 无 rm_interfaces）')
    print('=' * 74)
    for fn in (test_py_compile,
               test_pitch_vertical_reference,
               test_pitch_horizontal_reference,
               test_signs_and_offsets,
               test_distance_rejects_lost_sentinel,
               test_build_lost_is_explicit,
               test_qos_defaults_match_sensor_data,
               test_topic_and_type_constants,
               test_header_and_reserved_fields,
               test_params_yaml_structure,
               test_launch_files_reference_valid_params):
        try:
            fn()
        except Exception as exc:            # noqa: BLE001 - 测试替身应报错而非中断
            _CHECKS[0] += 1
            _FAILURES.append('%s 抛异常: %r' % (fn.__name__, exc))
            print('  [FAIL] %s 抛异常: %r' % (fn.__name__, exc))

    print('\n' + '=' * 74)
    if _FAILURES:
        print('结果：%d 项检查，%d 项失败' % (_CHECKS[0], len(_FAILURES)))
        for f in _FAILURES:
            print('  - %s' % f)
        return 1
    print('结果：%d 项检查全部通过 ✅' % _CHECKS[0])
    return 0


if __name__ == '__main__':
    sys.exit(main())
