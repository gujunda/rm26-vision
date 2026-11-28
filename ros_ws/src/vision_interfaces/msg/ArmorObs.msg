# 一块装甲板的像素级观测（S1 输出契约，后续 S2/S3 都吃它）
# corners 顺序固定：左上 -> 右上 -> 右下 -> 左下（扁平存放）
float32[8] corners
# 'Sentry'|'1'|'2'|'3'|'4'|'5'|'Outpost'|'Base'|'armor'（未做号码分类时用 'armor'）
string label
# 'red' | 'blue'
string color
# 'small' | 'large'
string size
# 置信度 0-1
float32 score

# ---- S2 PnP 解算结果（detect_node 用 vision/solve/pnp.py 的 solve_armor_pose 填充）----
# 装甲板中心到相机光心的距离（米）；nan 或 0 表示解算失败/未解算
float32 dist
# 方位角 atan2(tx, tz)，弧度，板在相机右方为正
float32 yaw
# 俯仰角 atan2(-ty, tz)，弧度，板在相机上方为正（图像 y 轴向下）
float32 pitch
