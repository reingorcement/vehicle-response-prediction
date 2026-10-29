"""Driver-respecting stability control around the native CarSim manager."""
from copy import deepcopy
from datetime import timedelta

import numpy as np

from predictor import HistoryBuffer
from control_integration.signals import ACTION_ORDER, DT, STATE_ORDER, command_to_si, observed_to_si
from .allocation import ResidualAllocator
from .config import validate_config
from .controllers import LongitudinalPI, YawReference
from .scenarios import DriverScenario


STATE_SCALES = (40., 10., .2, 10., 10., 1., 150., 150., 150., 150.)
WHEELS = ("fl", "fr", "rl", "rr")
FORECAST_FEATURES = ("avz_t5", "beta_t5", "avz_t15", "beta_t15", "avz_t25", "beta_t25")


def observation_contract(cfg):
    """Describe policy dimensions without loading a predictor or a native DLL."""
    validate_config(cfg)
    torque = float(cfg["vehicle"]["torque_limit_nm"])
    steer = np.deg2rad(cfg["vehicle"]["steering_limit_deg"])
    names = list(STATE_ORDER) + ["roll_rad", "driver_steering_rad", "driver_steering_rate_rad_s",
        "target_speed_mps", "yaw_rate_reference_rad_s"]
    scales = list(STATE_SCALES) + [.35, steer, 3., 40., 1.]
    names += [f"base_torque_{wheel}_nm" for wheel in WHEELS]
    scales += [torque]*4
    names += [f"previous_residual_{wheel}_nm" for wheel in WHEELS] + ["previous_steering_correction_rad"]
    scales += [cfg["residual"]["torque_limit_nm"]]*4 + [np.deg2rad(cfg["residual"]["steering_limit_deg"])]
    names += ["pi_integral_nm", "pi_last_total_nm"]
    scales += [4*torque]*2
    names += [f"last_final_torque_{wheel}_nm" for wheel in WHEELS] + ["last_final_steering_rad"]
    scales += [torque]*4 + [steer]
    base_count = len(names)
    if cfg["observation"]["mode"] == "predictive":
        names += list(FORECAST_FEATURES) + ["prediction_ready"]
    return dict(schema="stability_observation_v1", mode=cfg["observation"]["mode"],
                state_dim=len(names), action_dim=4, base_state_dim=base_count,
                feature_names=names, base_feature_scales=[float(v) for v in scales],
                base_normalization="divide by fixed physical scale, no clipping",
                forecast_normalization="frozen predictor ymean/ystd; zero features until 20 real samples",
                action_semantics="three independent zero-sum wheel-torque coordinates and one steering correction")


def _array(value, shape, name):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"Invalid {name}: expected finite shape {shape}")
    return result.copy()


class StabilityEnv:
    action_dim = 4

    def __init__(self, manager, predictor, cfg):
        validate_config(cfg)
        self.cfg = deepcopy(cfg)
        self.manager = self.carsim_manager = manager
        self.predictor = predictor
        self.mode = cfg["observation"]["mode"]
        if self.mode == "predictive" and predictor is None:
            raise ValueError("Predictive observations require a frozen predictor")
        if predictor is not None:
            predictor.model.eval()
            predictor.model.requires_grad_(False)
            indices = np.array([5, 2, 5, 2, 5, 2])
            self.forecast_mean = predictor.model.norm.ymean.detach().cpu().numpy()[indices]
            self.forecast_std = predictor.model.norm.ystd.detach().cpu().numpy()[indices]
            if not np.isfinite(self.forecast_std).all() or np.any(self.forecast_std <= 0):
                raise ValueError("Invalid frozen predictor normalization")
        if tuple(manager.vehicle.get_import_labels()) != ACTION_ORDER:
            raise ValueError("CarSim input order does not match the frozen predictor")
        if not np.isclose(manager.t_step, 0.0005, rtol=0, atol=1e-12):
            raise ValueError("Native CarSim step must be 0.0005 seconds")
        self.dt = float(cfg["control"]["dt"])
        self.max_steps = int(cfg["control"]["max_steps"])
        self.observation_spec = observation_contract(cfg)
        self.state_dim = self.observation_spec["state_dim"]
        self.scenario = DriverScenario(cfg["scenario"])
        self.longitudinal = LongitudinalPI(cfg["longitudinal"], cfg["vehicle"]["torque_limit_nm"], self.dt)
        self.reference = YawReference(cfg["vehicle"], cfg["reference"], self.dt)
        self.allocator = ResidualAllocator(cfg["vehicle"], cfg["residual"], self.dt)
        self.history = HistoryBuffer()
        self.active = False
        self.closed = False
        self.steps = 0

    @property
    def contract(self):
        return dict(schema="stability_env_v1", observation=self.observation_spec, action_dim=4,
            actual_action_order=list(ACTION_ORDER), control_dt_s=self.dt,
            prediction_plan="hold current driver/base with previous applied residual after constraint preview for 25 steps",
            history_end="t-1; only complete real 20ms transitions", forecast_first_state="t+1",
            reward=deepcopy(self.cfg["reward"]), termination=deepcopy(self.cfg["termination"]),
            native_partial_termination="no replay/history sample; separately recorded fragment")

    def _read_state(self):
        self.raw_names = list(self.manager.export_label_array)
        self.raw = _array(self.manager.export_array, (len(self.raw_names),), "raw CarSim outputs")
        measured = dict(zip(self.raw_names, self.raw))
        self.measured_y = observed_to_si(measured, acceleration_g=1.0)
        self.roll_rad = float(np.deg2rad(measured["Roll"]))

    def _previous_residual(self):
        return np.r_[self.allocator.previous_torque_correction,
                     self.allocator.previous_steering_correction_deg].astype(np.float64)

    def _prepare_decision(self):
        """Advance each upstream controller once, then cache an immutable decision context."""
        driver = self.scenario.command(self.steps*self.dt)
        base = self.longitudinal.step(driver["target_speed_kph"]/3.6, float(self.measured_y[0]),
                                     total_bounds=self.allocator.base_total_bounds())
        yaw_reference = self.reference.step(driver["steering_deg"], float(self.measured_y[0]),
                                            mu=self.cfg["vehicle"]["mu"])
        preview = self.allocator.preview(base, driver["steering_deg"])
        plan_native = _array(preview["action_native"], (5,), "prediction input preview")
        plan_si = command_to_si(dict(zip(ACTION_ORDER, plan_native)))
        plan = np.repeat(plan_si[None], 25, axis=0)
        forecast = np.zeros((25, 10), dtype=np.float32)
        ready = self.mode == "predictive" and self.history.ready
        if ready:
            past_y, past_u = self.history.arrays()
            forecast = self.predictor.predict(past_y, past_u, plan[None]).detach().cpu().numpy()[0].copy()
            _array(forecast, (25, 10), "predicted future response")
        self.decision = dict(driver_steering_deg=float(driver["steering_deg"]),
            driver_steering_rate_deg_s=float(driver["steering_rate_deg_s"]),
            target_speed_mps=float(driver["target_speed_kph"])/3.6,
            base_torques_nm=_array(base, (4,), "base torques"),
            yaw_rate_reference_rad_s=float(yaw_reference),
            prediction_ready=bool(ready), forecast_y_si=forecast, forecast_plan_u_si=plan,
            pi_integral_nm=float(self.longitudinal.integral),
            pi_last_total_nm=float(self.longitudinal.last_total))
        self.current_observation = self._observation(self.decision)

    def _observation(self, decision, *, terminal=False):
        residual = self._previous_residual()
        last_command = self.last_action_native.copy()
        residual[-1] *= np.pi/180
        last_command[-1] *= np.pi/180
        values = np.r_[self.measured_y, self.roll_rad,
            np.deg2rad(decision["driver_steering_deg"]), np.deg2rad(decision["driver_steering_rate_deg_s"]),
            decision["target_speed_mps"], decision["yaw_rate_reference_rad_s"], decision["base_torques_nm"],
            residual, decision["pi_integral_nm"], decision["pi_last_total_nm"], last_command]
        values = values/np.asarray(self.observation_spec["base_feature_scales"])
        if self.mode == "predictive":
            features = np.zeros(6)
            ready = decision["prediction_ready"] and not terminal
            if ready:
                raw = self.predictor.extract_state_features(decision["forecast_y_si"][None])[0]
                features = (raw-self.forecast_mean)/self.forecast_std
            values = np.r_[values, features, float(ready)]
        return _array(values, (self.state_dim,), "policy observation").astype(np.float32)

    def observation(self):
        """Read cached observation; never advance the PI, reference, or predictor history."""
        return self.current_observation.copy()

    def reset(self, *, seed=None):
        if self.closed:
            raise RuntimeError("Cannot reset a closed environment")
        self.active = False
        self.history.reset()
        self.scenario.reset(seed=seed)
        self.longitudinal.reset()
        self.reference.reset()
        self.allocator.reset()
        self.manager.reset()
        zero = dict.fromkeys(ACTION_ORDER, 0.0)
        before = float(self.manager.t_current)
        _, status, _ = self.manager.step(zero, timedelta(seconds=self.dt))
        if status or not np.isclose(float(self.manager.t_current)-before, self.dt, rtol=0, atol=1e-7):
            raise RuntimeError("CarSim could not produce a complete initial observation")
        self.time = float(self.manager.t_current)
        self.steps = 0
        self.last_action_native = np.zeros(5, dtype=np.float64)
        self._read_state()
        self._prepare_decision()
        self.active = True
        return self.observation(), dict(time=self.time, scenario_seed=seed, **deepcopy(self.decision))

    def _termination(self, native_status):
        limits = self.cfg["termination"]
        if native_status:
            return "native_termination"
        if self.measured_y[0] < limits["reverse_speed_mps"]:
            return "reverse_speed"
        if abs(self.measured_y[2]) > np.deg2rad(limits["beta_limit_deg"]):
            return "beta_limit"
        if abs(self.roll_rad) > np.deg2rad(limits["roll_limit_deg"]):
            return "roll_limit"
        if abs(self.measured_y[5]) > limits["yaw_rate_limit_rad_s"]:
            return "yaw_rate_limit"
        return "running"

    def _reward(self, decision, residual, previous, failure):
        reward, limits = self.cfg["reward"], self.cfg["residual"]
        yaw_error = (float(self.measured_y[5])-decision["yaw_rate_reference_rad_s"])/reward["yaw_scale_rad_s"]
        beta_band = np.deg2rad(reward["beta_scale_deg"])
        beta_excess = max(0., abs(float(self.measured_y[2]))-beta_band)/beta_band
        speed_error = (float(self.measured_y[0])-decision["target_speed_mps"])/reward["speed_scale_mps"]
        magnitude = .5*(np.square(residual[:4]/limits["torque_limit_nm"]).mean()
                         +(residual[-1]/limits["steering_limit_deg"])**2)
        change = residual-previous
        variation = .5*(np.square(change[:4]/(limits["torque_rate_nm_s"]*self.dt)).mean()
                         +(change[-1]/(limits["steering_rate_deg_s"]*self.dt))**2)
        terms = dict(alive=1., yaw_tracking=-reward["yaw_weight"]*yaw_error**2,
            beta_risk=-reward["beta_weight"]*beta_excess**2,
            speed_tracking=-reward["speed_weight"]*speed_error**2,
            control_effort=-reward["effort_weight"]*float(magnitude),
            control_rate=-reward["rate_weight"]*float(variation),
            failure=-reward["failure_penalty"] if failure else 0.)
        result = float(sum(terms.values()))
        if not np.isfinite(result):
            raise FloatingPointError("Nonfinite stability reward")
        return result, terms

    def step(self, raw_action):
        if not self.active:
            raise RuntimeError("reset() is required before stepping or after termination")
        action = _array(raw_action, (4,), "normalized policy action")
        if np.any(np.abs(action) > 1.000001):
            raise ValueError("Policy action must be within [-1, 1]")
        decision = deepcopy(self.decision)
        before_y, before_raw, before_time = self.measured_y.copy(), self.raw.copy(), self.time
        previous = self._previous_residual()
        try:
            allocation = self.allocator.allocate(action, decision["base_torques_nm"], decision["driver_steering_deg"])
            native = _array(allocation["action_native"], (5,), "actual final command")
            command = dict(zip(ACTION_ORDER, native))
            u_si = command_to_si(command)
            _, status, _ = self.manager.step(command, timedelta(seconds=self.dt))
            self.time = float(self.manager.t_current)
            interval = self.time-before_time
            complete = bool(np.isclose(interval, self.dt, rtol=0, atol=1e-7))
            partial_terminal = bool(status and 0 < interval < self.dt and not complete)
            if not complete and not partial_terminal:
                raise ValueError(f"Invalid CarSim control interval: {interval}")
            self.last_action_native = native
            self._read_state()
            residual = np.r_[allocation["torque_correction"], allocation["steering_correction_deg"]]
            proposed = np.r_[allocation["torque_proposed"], allocation["steering_proposed_deg"]]
            reason = "native_partial_termination" if partial_terminal else self._termination(status)
            terminated = reason != "running"
            reward, terms = self._reward(decision, residual, previous, terminated)
            if complete:
                self.history.append(before_time, before_y, u_si)
                self.steps += 1
            truncated = bool(complete and self.steps >= self.max_steps and not terminated)
            if truncated:
                reason = "time_limit"
            info = dict(decision, time=before_time, transition_dt_s=interval, valid_transition=complete,
                y_si=before_y, next_y_si=self.measured_y.copy(), u_si=u_si,
                raw_export_t=before_raw, raw_export_next=self.raw.copy(), raw_export_names=self.raw_names.copy(),
                normalized_action=action.copy(), action_native=native.copy(),
                proposed_residual=proposed.copy(), executed_residual=residual.copy(), previous_residual=previous,
                sum_delta_torque_nm=float(residual[:4].sum()), reward_terms=terms,
                termination_reason=reason, native_status=int(status),
                solver_substeps=int(self.manager.last_substeps), allocation_constraints=deepcopy(allocation["constraints"]))
            if terminated:
                self.current_observation = self._observation(decision, terminal=True)
            else:
                # Time-limit states still bootstrap with the real next decision context.
                self._prepare_decision()
            if terminated or truncated:
                self.active = False
                self.history.reset()
            return self.observation(), reward, terminated, truncated, info
        except BaseException:
            self.active = False
            self.history.reset()
            raise

    def close(self):
        if not self.closed:
            self.active = False
            self.history.reset()
            self.closed = True
            self.manager.close()
