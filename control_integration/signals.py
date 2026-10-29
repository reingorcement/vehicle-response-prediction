"""One explicit conversion boundary: rl_yuran physical observations -> predictor SI."""
import numpy as np

ACTION_ORDER = ("IMP_MY_OUT_D1_L", "IMP_MY_OUT_D1_R", "IMP_MY_OUT_D2_L",
                "IMP_MY_OUT_D2_R", "IMP_STEER_SW")
STATE_ORDER = ("vx", "vy", "beta", "ax", "ay", "avz", "omega_fl", "omega_fr",
               "omega_rl", "omega_rr")
DT = 0.02


def finite_vector(value, size, name):
    result = np.asarray(value, dtype=np.float32)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite vector of shape ({size},)")
    return result


def observed_to_si(observed, acceleration_g=9.8):
    # CircularEnv has already multiplied raw Ax/Ay by its self.g.
    if not np.isfinite(acceleration_g) or acceleration_g <= 0:
        raise ValueError("acceleration_g must be positive")
    d = np.pi / 180.0
    result = [observed["Vx"] / 3.6, observed["Vy"] / 3.6, observed["Beta"] * d,
              observed["Ax"] * 9.80665 / acceleration_g,
              observed["Ay"] * 9.80665 / acceleration_g, observed["AVz"] * d]
    result.extend(observed[k] * 2 * np.pi / 60 for k in ("AVy_L1", "AVy_R1", "AVy_L2", "AVy_R2"))
    return finite_vector(result, 10, "measured state")


def command_to_si(command):
    result = np.array([command[k] for k in ACTION_ORDER], dtype=np.float32)
    result[-1] *= np.pi / 180.0
    return finite_vector(result, 5, "final command")


class ActionMap:
    def __init__(self, ranges):
        self.low = finite_vector([ranges[k][0] for k in ACTION_ORDER], 5, "action low")
        self.high = finite_vector([ranges[k][1] for k in ACTION_ORDER], 5, "action high")
        if np.any(self.high <= self.low):
            raise ValueError("Each action upper limit must exceed its lower limit")

    def command(self, action):
        a = finite_vector(action, 5, "normalized actor action")
        if np.any(np.abs(a) > 1.000001):
            raise ValueError("Actor action outside [-1,1]")
        physical = self.low + (np.clip(a, -1, 1) + 1) * 0.5 * (self.high - self.low)
        return dict(zip(ACTION_ORDER, map(float, physical)))

    def normalized(self, command):
        physical = finite_vector([command[k] for k in ACTION_ORDER], 5, "command")
        return 2 * (physical - self.low) / (self.high - self.low) - 1
