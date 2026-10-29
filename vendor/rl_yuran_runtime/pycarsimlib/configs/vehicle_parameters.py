from typing import Callable, Dict, Iterable, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class VehicleParams:
    """整车静态参数（可扩展）"""
    mass: float = 1500.0  # 车辆总质量 [kg]
    wheel_radius: float = 0.3  # 轮半径 [m]
    track_width: float = 1.6  # 全轨距 (左右轮中心线间距) [m]
    wheelbase: float = 2.8  # 轴距 [m]
    cg_height: float = 0.54  # 质心高度 [m]
    frontal_area: float = 2.2  # 正面面积 [m^2] (若需要空气阻力模型)
    drag_coeff: float = 0.32  # 空气阻力系数
    rolling_resistance_coeff: float = 0.015
    t_max_per_motor: float = 300.0  # 电机最大扭矩 [Nm] (默认)
    omega_nom: float = 400.0  # 电机额定角速 [rad/s]
    gear_ratio: float = 1.0  # 总传动比（电机->轮边）
    steer_ratio: float = 16.0  # 转向传动比 （方向盘 ->前轮转角）
    num_motors: int = 4
    torque_limits: Tuple[float, float] = (-4000.0, 4000.0)
    motor_distribution: Optional[Dict[str, float]] = field(default=None)
    lf: float = 1.015  # 质心到前轴距离 [m]
    br: float = 1.675  # 后轴轮距 [m]
    bf: float = 1.675  # 前轴轮距 [m]

    def __post_init__(self):
        # half_track 方便访问
        self.half_track = self.track_width / 2.0
        # default motor distribution if not specified (1 per wheel when 4 motors)
        if self.motor_distribution is None:
            if self.num_motors == 4:
                self.motor_distribution = {"LF": 1.0, "RF": 1.0, "LR": 1.0, "RR": 1.0}
            elif self.num_motors == 2:
                # e.g., front and rear motors split evenly to axle wheels
                self.motor_distribution = {"LF": 0.5, "RF": 0.5, "LR": 0.5, "RR": 0.5}
            else:
                self.motor_distribution = {"LF": 0.25, "RF": 0.25, "LR": 0.25, "RR": 0.25}

    @property
    def lr(self) -> float:
        return self.wheelbase - self.lf

    # 动态计算前轴垂直载荷
    @property
    def Fz_f(self) -> float:
        return self.mass * 9.8 * self.lr / self.wheelbase

    # 动态计算后轴垂直载荷
    @property
    def Fz_r(self) -> float:
        return self.mass * 9.8 * self.lf / self.wheelbase
