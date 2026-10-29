"""Causal predicted-state augmentation of the existing CircularEnv interface."""
import numpy as np
from predictor import HistoryBuffer
from .signals import ACTION_ORDER, DT, ActionMap, command_to_si, finite_vector, observed_to_si


class PredictiveEnv:
    """Features condition on holding the last applied command for the next 25 steps.

    This plan is available before the new actor action. It is a conditional forecast,
    not a forecast of the actor's unknown future commands. No imagined sample enters history.
    """
    def __init__(self, base, predictor):
        if base.config["policy_frequency"] != 50:
            raise ValueError("The pretrained predictor requires a 50 Hz policy")
        if tuple(base.carsim_manager.vehicle.get_import_labels()) != ACTION_ORDER:
            raise ValueError("CarSim action labels/order do not match the predictor")
        self.base, self.predictor = base, predictor
        self.action_map = ActionMap(base.action_range)
        self.history = HistoryBuffer()
        self.state_dim = base.state_dim + 7
        self.action_dim = 5
        self.feature_indices = np.array([5, 2, 5, 2, 5, 2])
        self.feature_mean = predictor.model.norm.ymean.detach().cpu().numpy()[self.feature_indices]
        self.feature_std = predictor.model.norm.ystd.detach().cpu().numpy()[self.feature_indices]
        if np.any(self.feature_std <= 0):
            raise ValueError("Invalid predictor feature normalization")
        self.active = False

    @property
    def contract(self):
        return {"base_state_dim": self.base.state_dim, "state_dim": self.state_dim,
                "base_features": list(self.base.selected_features),
                "features": ["avz_t5", "beta_t5", "avz_t15", "beta_t15", "avz_t25", "beta_t25", "ready"],
                "feature_normalization": "pretrained ymean/ystd; zero features when not ready",
                "plan": "hold_last_applied_final_command_25_steps", "dt": DT,
                "action_low": self.action_map.low.tolist(), "action_high": self.action_map.high.tolist()}

    def _augment(self, observation):
        observation = finite_vector(observation, self.base.state_dim, "base observation")
        self.prediction = None
        features = np.zeros(6, dtype=np.float32)
        if self.history.ready:
            y, u = self.history.arrays()
            plan = np.repeat(self.previous_u[None, None, :], 25, axis=1)
            self.prediction = self.predictor.predict(y, u, plan).cpu().numpy()[0]
            raw = self.predictor.extract_state_features(self.prediction[None])[0]
            features = (raw - self.feature_mean) / self.feature_std
        return finite_vector(np.concatenate([observation, features, [float(self.history.ready)]]),
                             self.state_dim, "augmented observation")

    def reset(self):
        self.history.reset()
        self.active = False
        self.base.last_action = np.zeros(5, dtype=np.float32)
        obs, physical, info = self.base.reset()
        self.time = float(self.base.carsim_manager.t_current)
        self.measured_y = observed_to_si(physical, self.base.g)
        self.previous_u = command_to_si(info["action"])
        self.raw_current = self._raw_exports()
        augmented = self._augment(obs)
        self.active = True
        return augmented, info

    def _raw_exports(self):
        manager = self.base.carsim_manager
        if not hasattr(manager, "export_array"):
            return None  # The synthetic fixture has no native solver measurements.
        names = list(manager.export_label_array)
        values = np.asarray(manager.export_array, dtype=np.float64)
        if values.shape != (len(names),) or not np.isfinite(values).all():
            raise ValueError("Invalid native CarSim exports")
        return values.copy()

    def step(self, action):
        if not self.active:
            raise RuntimeError("reset() is required before step() and after termination/fault")
        command = self.action_map.command(action)
        y_t, t = self.measured_y.copy(), self.time
        raw_t = None if self.raw_current is None else self.raw_current.copy()
        u_t = command_to_si(command)
        predicted = None
        try:
            if self.history.ready:
                hy, hu = self.history.arrays()
                _, estimate = self.predictor.step(self.predictor.encode(hy, hu), u_t[None])
                predicted = estimate.cpu().numpy()[0].copy()
            obs, physical, reward, terminated, info = self.base.step(command)
            next_time = float(self.base.carsim_manager.t_current)
            valid_transition = bool(np.isclose(next_time - t, DT, rtol=0, atol=1e-7))
            partial_terminal = (not valid_transition and 0 < next_time-t < DT and
                                getattr(self.base.carsim_manager, "last_status", 0) != 0)
            if not valid_transition and not partial_terminal:
                raise ValueError(f"Invalid CarSim macro interval: {next_time - t}; need {DT}")
            terminated = terminated or partial_terminal
            self.measured_y = observed_to_si(physical, self.base.g)
            self.raw_current = self._raw_exports()
            if not np.isfinite(reward):
                raise FloatingPointError("Nonfinite reward")
            # Commit only the real state at t and the command actually applied at t.
            if valid_transition:
                self.history.append(t, y_t, u_t)
            else:
                self.history.reset()
            self.previous_u = u_t
            self.time = next_time
            self.base.last_action = self.action_map.normalized(command)
            augmented = self._augment(obs)
            info = dict(info, time=t, y_si=y_t, u_si=u_t, next_y_si=self.measured_y.copy(),
                        next_time=next_time, valid_transition=valid_transition,
                        predicted_next_y=predicted if valid_transition else None,
                        prediction_ready=self.history.ready)
            info.update(normalized_action=finite_vector(action, 5, "actor action").copy(),
                        action_native=np.array([command[k] for k in ACTION_ORDER], dtype=np.float64),
                        reference_speed_kph=float(getattr(self.base, "ref_speed", 0.0)),
                        reference_error=np.array([physical.get(k, 0.0) for k in
                            ("curr_lat_error", "curr_Yaw_error", "curr_V_error")], dtype=np.float64))
            if raw_t is not None:
                manager = self.base.carsim_manager
                info.update(raw_export_t=raw_t, raw_export_next=self.raw_current.copy(),
                            raw_export_names=list(manager.export_label_array),
                            native_status=int(getattr(manager, "last_status", 0)),
                            solver_substeps=int(getattr(manager, "last_substeps", 40)))
            if terminated:
                self.active = False
                self.history.reset()
            return augmented, float(reward), bool(terminated), info
        except BaseException:
            self.active = False
            self.history.reset()
            raise

    def close(self):
        self.active = False
        self.history.reset()
        self.base.carsim_manager.close()
