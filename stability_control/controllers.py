"""Deterministic baseline controllers, independent of SAC and the predictor."""
import math

import numpy as np


def _finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


class LongitudinalPI:
    """PI in total final wheel torque Nm; integral is its torque contribution.

    Conditional integration prevents windup at both actuator and slew limits.
    Four equal base torques preserve a separate longitudinal driver request.
    """
    def __init__(self, cfg, torque_limit_nm, dt):
        self.kp = _finite(cfg["kp"], "kp")
        self.ki = _finite(cfg["ki"], "ki")
        self.feedforward = _finite(cfg["feedforward_nm"], "feedforward_nm")
        self.rate = _finite(cfg["torque_rate_nm_s"], "torque_rate_nm_s")
        self.total_limit = 4*_finite(torque_limit_nm, "torque_limit_nm")
        self.dt = _finite(dt, "dt")
        if min(self.kp, self.ki) < 0 or min(self.total_limit, self.rate, self.dt) <= 0:
            raise ValueError("PI gains must be nonnegative; limits, rate and dt must be positive")
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.last_total = 0.0
        self.last_error = 0.0
        self.saturated = False

    def step(self, target_mps, actual_mps, total_bounds=None):
        target = _finite(target_mps, "target_mps")
        actual = _finite(actual_mps, "actual_mps")
        if target < 0:
            raise ValueError("Longitudinal target speed must be nonnegative")
        low, high = -self.total_limit, self.total_limit
        if total_bounds is not None:
            bounds = np.asarray(total_bounds, dtype=np.float64)
            if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
                raise ValueError("total_bounds must be a finite ordered (lower, upper) pair")
            low, high = max(low, float(bounds[0])), min(high, float(bounds[1]))
        low = max(low, self.last_total-self.rate*self.dt)
        high = min(high, self.last_total+self.rate*self.dt)
        if low > high+1e-9:
            raise ValueError("Longitudinal torque bounds conflict with its slew limit")
        low = min(low, high)
        error = target-actual
        candidate_integral = self.integral+self.ki*error*self.dt
        raw = self.kp*error+candidate_integral+self.feedforward
        if not math.isfinite(raw):
            raise FloatingPointError("Nonfinite longitudinal torque demand")
        total = float(np.clip(raw, low, high))
        winding_up = (raw > high and error > 0) or (raw < low and error < 0)
        if not winding_up:
            self.integral = candidate_integral
        self.last_error = error
        self.saturated = abs(raw-total) > 1e-9
        self.last_total = total
        return np.full(4, total/4, dtype=np.float64)


class YawReference:
    """Driver-only yaw target: kinematic reference, friction cap, first-order lag.

    Steering is the driver's steering-wheel angle in degrees; the result is rad/s.
    Neither the SAC correction nor the actual combined steering defines this target.
    """
    def __init__(self, vehicle_cfg, ref_cfg, dt):
        self.wheelbase = _finite(vehicle_cfg["wheelbase_m"], "wheelbase_m")
        self.steer_ratio = _finite(vehicle_cfg["steer_ratio"], "steer_ratio")
        self.default_mu = _finite(vehicle_cfg["mu"], "mu")
        self.time_constant = _finite(ref_cfg["time_constant_s"], "time_constant_s")
        self.dt = _finite(dt, "dt")
        if min(self.wheelbase, self.steer_ratio, self.default_mu, self.dt) <= 0 or self.time_constant < 0:
            raise ValueError("Invalid yaw reference parameters")
        self.reset()

    def reset(self):
        self.last_rate = 0.0

    def step(self, driver_steering_deg, vx_mps, mu=None):
        driver = _finite(driver_steering_deg, "driver_steering_deg")
        vx = max(0.0, _finite(vx_mps, "vx_mps"))
        friction = self.default_mu if mu is None else _finite(mu, "mu")
        if friction <= 0:
            raise ValueError("Reference friction must be positive")
        wheel_angle = math.radians(driver/self.steer_ratio)
        if abs(wheel_angle) >= math.pi/2:
            raise ValueError("Driver road-wheel steering is outside the kinematic reference domain")
        target = vx*math.tan(wheel_angle)/self.wheelbase
        limit = friction*9.80665/max(vx, 0.1)
        target = float(np.clip(target, -limit, limit))
        coefficient = 1.0 if self.time_constant == 0 else -math.expm1(-self.dt/self.time_constant)
        self.last_rate = float(np.clip(self.last_rate+coefficient*(target-self.last_rate), -limit, limit))
        return self.last_rate
