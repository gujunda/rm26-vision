"""vision.solve —— S2 位姿解算（PnP）模块。"""
from .pnp import (  # noqa: F401
    SMALL_ARMOR_WH,
    LARGE_ARMOR_WH,
    CAM_K,
    ArmorPose,
    armor_model_points,
    canonicalize_corners,
    solve_armor_pose,
    from_armor_obs,
    self_test,
)
