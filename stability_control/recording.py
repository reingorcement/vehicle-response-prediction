"""Atomic, inspectable stability episodes with incomplete native steps kept separate."""
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

from control_integration.native import RAW_UNITS
from control_integration.signals import ACTION_ORDER, DT, STATE_ORDER, observed_to_si


SCHEMA = "stability_episode_v1"
VECTOR_FIELDS = {
    "normalized_action": (4,), "action_native": (5,), "base_torques_nm": (4,),
    "proposed_residual": (5,), "executed_residual": (5,), "previous_residual": (5,),
    "forecast_y_si": (25, 10), "forecast_plan_u_si": (25, 5),
}
SCALAR_FIELDS = (
    "driver_steering_deg", "driver_steering_rate_deg_s", "target_speed_mps",
    "yaw_rate_reference_rad_s", "sum_delta_torque_nm", "pi_integral_nm",
)


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


def _replace(temporary, destination):
    deadline = time.monotonic() + 5.0
    while True:
        try:
            temporary.replace(destination)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or time.monotonic() >= deadline:
                raise
            time.sleep(0.1)


class EpisodeRecorder:
    def __init__(self, synthetic=False):
        self.synthetic = bool(synthetic)
        self.rows = []
        self.terminal_fragment = None

    def __len__(self):
        return len(self.rows)

    @property
    def full_steps(self):
        return len(self.rows)

    def append(self, info, reward, terminated, truncated):
        if self.terminal_fragment is not None or (self.rows and any(self.rows[-1][2:])):
            raise ValueError("Episode recording cannot continue after termination/truncation")
        if not np.isfinite(reward):
            raise ValueError("Cannot record a nonfinite reward")
        copied = deepcopy(info)
        if not copied.get("valid_transition", True):
            if not terminated:
                raise ValueError("An incomplete native transition must terminate the episode")
            self.terminal_fragment = dict(info=copied, reward=float(reward),
                                          terminated=bool(terminated), truncated=bool(truncated))
            if self.rows:
                previous, r, _, _ = self.rows[-1]
                previous["termination_reason"] = "before_native_partial_termination"
                self.rows[-1] = (previous, r, False, True)
            return
        self.rows.append((copied, float(reward), bool(terminated), bool(truncated)))

    def mark_interrupted(self, reason="interrupted"):
        """Close a diagnostic fragment without inventing an extra physical sample."""
        if self.terminal_fragment is not None or not self.rows or any(self.rows[-1][2:]):
            return
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("An interruption reason must be a nonempty string")
        previous, reward, _, _ = self.rows[-1]
        previous["termination_reason"] = reason
        self.rows[-1] = (previous, reward, False, True)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        count = len(self.rows)
        infos = [row[0] for row in self.rows]
        names = infos[0]["raw_export_names"] if count else (
            self.terminal_fragment["info"]["raw_export_names"] if self.terminal_fragment else [])
        arrays = dict(
            schema=np.array(SCHEMA), synthetic=np.array(self.synthetic), control_dt_s=np.array(DT),
            state_order=np.array(STATE_ORDER), action_order=np.array(ACTION_ORDER),
            raw_export_names=np.array(names), raw_export_units=np.array(RAW_UNITS if names else []),
            valid_transition=np.ones(count, dtype=bool),
            y_si=np.stack([i["y_si"] for i in infos] + [infos[-1]["next_y_si"]]) if count else np.empty((0, 10)),
            u_si=np.stack([i["u_si"] for i in infos]) if count else np.empty((0, 5)),
            time=np.array([i["time"] for i in infos] + [infos[-1]["time"]+DT]) if count else np.empty(0),
            raw_exports=np.stack([i["raw_export_t"] for i in infos] + [infos[-1]["raw_export_next"]]) if count else np.empty((0, len(names))),
            rewards=np.array([row[1] for row in self.rows], dtype=np.float64),
            terminated=np.array([row[2] for row in self.rows], dtype=bool),
            truncated=np.array([row[3] for row in self.rows], dtype=bool),
            prediction_ready=np.array([i["prediction_ready"] for i in infos], dtype=bool),
            native_status=np.array([i["native_status"] for i in infos], dtype=np.int32),
            solver_substeps=np.array([i["solver_substeps"] for i in infos], dtype=np.int32),
            termination_reason=np.array([i["termination_reason"] for i in infos], dtype=str),
            terminal_fragment_json=np.array(json.dumps(_json_value(self.terminal_fragment), allow_nan=False)),
        )
        for field, shape in VECTOR_FIELDS.items():
            arrays[field] = np.stack([i[field] for i in infos]) if count else np.empty((0,)+shape)
        for field in SCALAR_FIELDS:
            arrays[field] = np.array([i[field] for i in infos], dtype=np.float64)
        reward_names = list(infos[0]["reward_terms"]) if count else []
        if any(list(i["reward_terms"]) != reward_names for i in infos):
            raise ValueError("Reward component names changed within an episode")
        arrays["reward_term_names"] = np.array(reward_names, dtype=str)
        arrays["reward_terms"] = np.array([[i["reward_terms"][name] for name in reward_names]
                                           for i in infos], dtype=np.float64).reshape(count, len(reward_names))
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        _replace(temporary, path)
        return path


def load_episode(path, *, allow_synthetic=False, allow_empty=False):
    """Validate and return all arrays; incomplete native fragments never become samples."""
    with np.load(path, allow_pickle=False) as data:
        result = {name: data[name].copy() for name in data.files}
    if str(result["schema"]) != SCHEMA:
        raise ValueError("Unsupported stability episode schema")
    if bool(result["synthetic"]) and not allow_synthetic:
        raise ValueError("Synthetic episodes are excluded from production data")
    if tuple(result["state_order"]) != STATE_ORDER or tuple(result["action_order"]) != ACTION_ORDER:
        raise ValueError("State/action ordering mismatch")
    if not np.isclose(float(result["control_dt_s"]), DT, rtol=0, atol=1e-12):
        raise ValueError("Unexpected control interval")
    u, y, times = result["u_si"], result["y_si"], result["time"]
    count = len(u)
    if not count and not allow_empty:
        raise ValueError("Episode has no complete transitions")
    states = count+1 if count else 0
    if u.shape != (count, 5) or y.shape != (states, 10) or times.shape != (states,):
        raise ValueError("State/action/time shape mismatch")
    if not np.allclose(np.diff(times), DT, rtol=0, atol=1e-7):
        raise ValueError("Episode sampling is not contiguous")
    for field, shape in VECTOR_FIELDS.items():
        if result[field].shape != (count,)+shape:
            raise ValueError(f"Invalid {field} shape")
    for field in SCALAR_FIELDS + ("rewards", "terminated", "truncated", "prediction_ready",
                                  "native_status", "solver_substeps", "valid_transition", "termination_reason"):
        if result[field].shape != (count,):
            raise ValueError(f"Invalid {field} shape")
    for name, value in result.items():
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise ValueError(f"Nonfinite {name}")
    if result["terminated"][:-1].any() or result["truncated"][:-1].any():
        raise ValueError("Episode crosses a reset")
    if np.any(result["terminated"] & result["truncated"]):
        raise ValueError("Transition cannot be both terminated and truncated")
    if not result["valid_transition"].all() or not np.all(result["solver_substeps"] == 40):
        raise ValueError("Incomplete native transitions entered the regular sample arrays")
    if result["native_status"][:-1].any():
        raise ValueError("Episode continued after native solver termination")
    if result["reward_terms"].shape != (count, len(result["reward_term_names"])):
        raise ValueError("Invalid reward component shape")
    np.testing.assert_allclose(result["reward_terms"].sum(axis=1), result["rewards"], rtol=1e-6, atol=1e-6)
    names, raw = result["raw_export_names"].tolist(), result["raw_exports"]
    if raw.shape != (states, len(names)):
        raise ValueError("Invalid raw export shape")
    if names and tuple(result["raw_export_units"]) != RAW_UNITS:
        raise ValueError("Unexpected native export units")
    if count:
        converted = np.stack([observed_to_si(dict(zip(names, row)), acceleration_g=1.0) for row in raw])
        np.testing.assert_allclose(converted, y, rtol=2e-6, atol=2e-6)
        converted_u = result["action_native"].astype(np.float64, copy=True)
        converted_u[:, -1] *= np.pi/180
        np.testing.assert_allclose(converted_u, u, rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(result["base_torques_nm"]+result["executed_residual"][:, :4],
                                   result["action_native"][:, :4], rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(result["driver_steering_deg"]+result["executed_residual"][:, -1],
                                   result["action_native"][:, -1], rtol=2e-6, atol=2e-6)
        if np.any(np.abs(result["normalized_action"]) > 1.000001):
            raise ValueError("Policy command is outside [-1, 1]")
        if np.any(np.abs(result["action_native"][:, -1]) > 81.00001):
            raise ValueError("Steering exceeds the frozen predictor stage limit")
    fragment = json.loads(str(result["terminal_fragment_json"]))
    if fragment is not None:
        if fragment["info"].get("valid_transition", True) or not fragment["terminated"]:
            raise ValueError("Invalid incomplete-transition fragment")
        if count and not result["truncated"][-1]:
            raise ValueError("Last complete sample before an incomplete fragment must be truncated")
    return result
