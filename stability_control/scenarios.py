"""Driver commands are a pure function of scenario time, independent of SAC RNG."""
from copy import deepcopy
import math

import numpy as np


class DriverScenario:
    """Straight, smooth step, continuous sine, or a two-cycle sine burst.

    These are explicit test inputs, not a claim to implement a standardized maneuver.
    The seed owns a private generator for future scenario sampling; it never changes
    Python/NumPy global randomness or the deterministic waveform defined here.
    """
    def __init__(self, cfg):
        self.config = deepcopy(cfg)
        self.kind = cfg["kind"]
        self.amplitude = float(cfg["steering_amplitude_deg"])
        self.frequency = float(cfg["frequency_hz"])
        self.start = float(cfg["start_s"])
        self.ramp = float(cfg["ramp_s"])
        self.target_speed = float(cfg["target_speed_kph"])
        values = (self.amplitude, self.frequency, self.start, self.ramp, self.target_speed)
        if not all(math.isfinite(v) for v in values) or min(values) < 0 or self.ramp <= 0:
            raise ValueError("Invalid driver scenario parameters")
        if self.kind not in ("straight", "step", "sine", "double_sine"):
            raise ValueError(f"Unsupported driver scenario: {self.kind}")
        if self.kind in ("sine", "double_sine") and self.frequency <= 0:
            raise ValueError("Sine scenarios require a positive frequency")
        self.reset()

    def reset(self, seed=None):
        self.seed = int(self.config["seed"] if seed is None else seed)
        if not 0 <= self.seed <= 2**32-1:
            raise ValueError("Scenario seed must be in [0, 2**32-1]")
        self.rng = np.random.default_rng(self.seed)

    @staticmethod
    def _envelope(elapsed, ramp):
        if elapsed <= 0:
            return 0.0, 0.0
        if elapsed >= ramp:
            return 1.0, 0.0
        phase = math.pi*elapsed/ramp
        return (1-math.cos(phase))/2, math.pi*math.sin(phase)/(2*ramp)

    def command(self, time):
        time = float(time)
        if not math.isfinite(time) or time < 0:
            raise ValueError("Driver scenario time must be finite and nonnegative")
        elapsed = time-self.start
        angle, rate = 0.0, 0.0
        if self.kind != "straight" and elapsed > 0:
            envelope, derivative = self._envelope(elapsed, self.ramp)
            if self.kind == "step":
                angle, rate = self.amplitude*envelope, self.amplitude*derivative
            else:
                if self.kind == "double_sine":
                    duration = 2/self.frequency
                    down, down_derivative = self._envelope(duration-elapsed, min(self.ramp, duration/2))
                    derivative = derivative*down-envelope*down_derivative
                    envelope *= down
                phase = 2*math.pi*self.frequency*elapsed
                angle = self.amplitude*envelope*math.sin(phase)
                rate = self.amplitude*(derivative*math.sin(phase)+envelope*2*math.pi*self.frequency*math.cos(phase))
        return {"steering_deg": angle, "steering_rate_deg_s": rate, "target_speed_kph": self.target_speed}
