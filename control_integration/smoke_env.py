"""Synthetic plumbing fixture only. This is NOT a CarSim/vehicle model or training result."""
from types import SimpleNamespace
import numpy as np
from .signals import ACTION_ORDER


class SmokeEnv:
    def __init__(self, initial_y):
        self.initial_y = np.asarray(initial_y, dtype=np.float64).copy()
        self.g = 9.8
        self.config = {"policy_frequency": 50}
        self.state_dim = 23
        self.selected_features = [f"synthetic_{i}" for i in range(23)]
        self.action_range = {k: (-280.0, 280.0) for k in ACTION_ORDER[:-1]}
        self.action_range[ACTION_ORDER[-1]] = (-81.0, 81.0)
        self.carsim_manager = SimpleNamespace(t_current=0.0, close=lambda: None,
            vehicle=SimpleNamespace(get_import_labels=lambda: list(ACTION_ORDER)))

    def _observe(self):
        y = self.y
        physical = dict(Vx=y[0]*3.6, Vy=y[1]*3.6, Beta=np.rad2deg(y[2]),
                        Ax=y[3]*9.8/9.80665, Ay=y[4]*9.8/9.80665, AVz=np.rad2deg(y[5]))
        physical.update(zip(("AVy_L1", "AVy_R1", "AVy_L2", "AVy_R2"), y[6:]*60/(2*np.pi)))
        return np.concatenate([(y-self.initial_y)/10, np.zeros(13)]).astype(np.float32), physical

    def reset(self):
        self.y = self.initial_y.copy()
        self.carsim_manager.t_current = 0.02
        obs, physical = self._observe()
        return obs, physical, {"action": dict.fromkeys(ACTION_ORDER, 0.0)}

    def step(self, command):
        torques = np.array([command[k] for k in ACTION_ORDER[:-1]])
        steer = np.deg2rad(command[ACTION_ORDER[-1]])
        self.y[0] += 0.02*(torques.mean()/500 - 0.05*(self.y[0]-self.initial_y[0]))
        self.y[5] = 0.95*self.y[5] + 0.02*steer
        self.y[2] = 0.95*self.y[2] + 0.001*steer
        self.y[6:] += torques*0.0001
        self.carsim_manager.t_current += 0.02
        obs, physical = self._observe()
        return obs, physical, float(1 - np.square(torques/280).mean() - steer**2), False, {}
