# -*- coding: utf-8 -*-
"""帧率 / 间隔统计（滑动窗口）。

设计取舍说明（写进 README 与答辩材料用）：

* **为什么用消息自带的 header.stamp 而不是本地墙钟？**
  本地墙钟测量的是「回调被调用的时刻间隔」，它把 DDS 传输延迟、回调排队、
  executor 调度抖动全都算进去了。如果订阅端因绘图卡了 200 ms，墙钟 FPS 会
  显示一次骤降，但**仿真器实际发布的帧率并没有变**。
  用 header.stamp 得到的是「发布端时间轴上的真实帧率」，这才是考核要的
  「确认 /image_raw 有数据、帧率是否达标」。两者同时报告，差值恰好反映
  端到端积压，信息量最大。

* **抖动为什么用标准差而不是最大最小值？**
  最大最小值对单个异常点极其敏感（一次 GC 就爆表）。标准差反映整体离散度，
  但为了不丢掉「偶发大间隔」这个关键线索，本模块额外报告
  估算丢帧数 与 超阈间隔数，两者互补。

* **丢帧怎么估算？**
  没有序号字段可用（sensor_msgs/Image 没有 seq），因此在同一窗口内
  取间隔中位数作为「标称周期」，凡是间隔 > 1.5×标称周期，就认为中间
  少了 `round(间隔/标称) - 1` 帧。这是一个估计值，日志里明确标成「估算」。
"""
import statistics
from collections import deque


class StreamStats:
    """单一时间源的滑动窗口统计。

    时间戳单位统一用纳秒（ROS2 的 builtin_interfaces/Time 便于转成 ns）。
    """

    def __init__(self, window_size=100):
        self._window = max(2, int(window_size))
        self._t = deque(maxlen=self._window)   # 窗口内时间戳（按到达顺序，ns）
        self.count_total = 0                   # 累计帧数（不限窗口）
        self.count_window = 0                  # 窗口内帧数
        self.duplicates = 0                    # 与上一帧时间戳完全相同的次数
        self.regressions = 0                   # 时间戳倒退（仿真重置/时钟跳变）
        self.gaps_over_threshold = 0           # 超过 1.5x 标称周期的间隔数
        self.first_t_ns = None
        self.last_t_ns = None

    # -- 写入 ---------------------------------------------------------------
    def add(self, t_ns):
        """记录一帧的时间戳（ns）。"""
        self.count_total += 1

        if self.last_t_ns is not None:
            if t_ns == self.last_t_ns:
                self.duplicates += 1
            elif t_ns < self.last_t_ns:
                # 时间戳倒退：仿真重启、或用了 sim time 后被重置。
                # 此时旧窗口失去意义，整体清零重新统计，否则会算出负间隔。
                self.regressions += 1
                self._t.clear()
                self.gaps_over_threshold = 0

        self._t.append(int(t_ns))
        self.count_window = len(self._t)
        if self.first_t_ns is None:
            self.first_t_ns = int(t_ns)
        self.last_t_ns = int(t_ns)

    def reset(self):
        self._t.clear()
        self.count_window = 0
        self.gaps_over_threshold = 0

    # -- 读取 ---------------------------------------------------------------
    def intervals_ns(self):
        """窗口内相邻帧间隔（ns），保持时间顺序。"""
        t = list(self._t)
        return [t[i + 1] - t[i] for i in range(len(t) - 1)]

    def report(self):
        """返回统计字典；样本不足时字段为 None 而非 0，避免误读。"""
        ivs = self.intervals_ns()
        out = {
            'count_window': self.count_window,
            'count_total': self.count_total,
            'span_sec': None,
            'fps_avg': None,
            'fps_inst': None,
            'interval_mean_ms': None,
            'interval_std_ms': None,
            'interval_min_ms': None,
            'interval_max_ms': None,
            'jitter_ms': None,
            'dropped_est': 0,
            'gaps_over_threshold': self.gaps_over_threshold,
            'duplicates': self.duplicates,
            'regressions': self.regressions,
        }
        if len(self._t) >= 2:
            out['span_sec'] = (self._t[-1] - self._t[0]) / 1e9

        # 只用正间隔参与统计（完全重合的时间戳单独计入 duplicates）
        pos = [iv for iv in ivs if iv > 0]
        if not pos:
            return out

        mean_ns = statistics.fmean(pos)
        out['interval_mean_ms'] = mean_ns / 1e6
        out['interval_min_ms'] = min(pos) / 1e6
        out['interval_max_ms'] = max(pos) / 1e6
        if len(pos) >= 2:
            out['interval_std_ms'] = statistics.pstdev(pos) / 1e6
            out['jitter_ms'] = out['interval_std_ms']
        else:
            out['interval_std_ms'] = 0.0
            out['jitter_ms'] = 0.0

        if mean_ns > 0:
            out['fps_avg'] = 1e9 / mean_ns
        # 瞬时 FPS：用最后一段间隔（按时间顺序的最后一个正间隔）
        last_pos = [iv for iv in ivs if iv > 0][-1]
        if last_pos > 0:
            out['fps_inst'] = 1e9 / last_pos

        # 估算丢帧
        med = statistics.median(pos)
        if med > 0:
            dropped = 0
            gaps = 0
            for iv in pos:
                if iv > 1.5 * med:
                    gaps += 1
                    n = int(round(iv / float(med))) - 1
                    if n > 0:
                        dropped += n
            out['dropped_est'] = dropped
            out['gaps_over_threshold'] = gaps
        return out


class FrameRateTracker:
    """同时跟踪两个时间源，并指定其中之一为主口径。

    * 主口径由 `fps_source` 参数决定：'header'（默认，推荐）或 'wallclock'。
    * 另一个口径始终并列输出，用于定位「发布端降帧」还是「订阅端积压」。

    另外跟踪 **header.stamp 与本地墙钟的差值（lag）**。
    这个量直接回答考核 S0 的思考题「图像和 /tf 的时间戳是同一时刻吗？
    如果不是，会引入什么误差？」——因为 lag 就是"图像帧到达时，
    按发布端时间轴看它已经晚了多久"，也就是端到端延迟的下界。

    注意区分两类偏差：
      * **固定偏移**（mean 稳定）—— 多半是时钟起点不同 / 仿真未用 sim time；
      * **漂移**（首末 lag 之差不为零）—— 说明两个时钟**频率不一致**，
        这更严重：它会随运行时间线性增长，长时间录制必然导致
        图像与 /tf 对齐错位。光看平均值看不出这一点，故单独报告 drift。
    """

    def __init__(self, window_size=100, primary='header'):
        self.header = StreamStats(window_size)
        self.wallclock = StreamStats(window_size)
        self.primary = 'wallclock' if str(primary).lower() == 'wallclock' else 'header'
        #: (wallclock_ns - header_ns) 的滑动窗口，单位 ns
        self._lags = deque(maxlen=max(2, int(window_size)))
        self.lag_count = 0

    def add(self, header_ns, wallclock_ns, header_raw_ns=None):
        """记录一帧。

        `header_raw_ns` 用于 lag 统计：当 header.stamp 为 0 且启用了
        墙钟回退时，`header_ns` 已被替换成本地时间，此时的 lag 恒为 0、
        没有意义，所以 lag 要用**原始**时间戳算，并在为 0 时跳过。
        """
        self.header.add(header_ns)
        self.wallclock.add(wallclock_ns)
        raw = header_ns if header_raw_ns is None else header_raw_ns
        if raw and int(raw) > 0:
            self._lags.append(int(wallclock_ns) - int(raw))
            self.lag_count += 1

    def reset(self):
        self.header.reset()
        self.wallclock.reset()
        self._lags.clear()
        self.lag_count = 0

    def lag_report(self):
        """header.stamp 相对本地墙钟的滞后统计（单位 ms）。样本不足时为 None。"""
        out = {
            'count': len(self._lags),
            'mean_ms': None,
            'min_ms': None,
            'max_ms': None,
            'std_ms': None,
            'drift_ms': None,
        }
        if not self._lags:
            return out
        lags = list(self._lags)
        out['mean_ms'] = statistics.fmean(lags) / 1e6
        out['min_ms'] = min(lags) / 1e6
        out['max_ms'] = max(lags) / 1e6
        if len(lags) >= 2:
            out['std_ms'] = statistics.pstdev(lags) / 1e6
            # 首末差 = 窗口内的漂移量；显著非零说明两个时钟频率不一致
            out['drift_ms'] = (lags[-1] - lags[0]) / 1e6
        else:
            out['std_ms'] = 0.0
            out['drift_ms'] = 0.0
        return out

    @property
    def primary_stats(self):
        return self.header if self.primary == 'header' else self.wallclock

    @property
    def secondary_stats(self):
        return self.wallclock if self.primary == 'header' else self.header

    @property
    def secondary_name(self):
        return 'wallclock' if self.primary == 'header' else 'header'

    def report(self):
        return {
            'primary': self.primary_stats.report(),
            'secondary': self.secondary_stats.report(),
            'secondary_name': self.secondary_name,
            'lag': self.lag_report(),
        }
