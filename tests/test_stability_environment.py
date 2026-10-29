"""Native-free regression checks: no DLL, optimizer, or predictor parameter update."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from predictor import Predictor
from control_integration.signals import ACTION_ORDER, observed_to_si
from stability_control.config import DEFAULT_CONFIG
from stability_control.environment import StabilityEnv, observation_contract
from stability_control.recording import EpisodeRecorder, load_episode


RAW_NAMES = ["Throttle", "XCG_TM", "YCG_TM", "Yaw", "Pitch", "Roll", "Vx", "Vy",
             "Beta", "Ax", "Ay", "Steer_SW", "AVz", "AVy_L1", "AVy_R1", "AVy_L2", "AVy_R2"]


class FakeManager:
    """Only models the integration clock and an independently specified feedback state."""
    def __init__(self):
        self.vehicle = SimpleNamespace(get_import_labels=lambda: list(ACTION_ORDER))
        self.export_label_array = RAW_NAMES.copy()
        self.t_step = .0005
        self.closed = False
        self.reset()

    def reset(self):
        self.t_current = 0.
        self.export_array = np.zeros(17)
        self.export_array[6] = 30.
        self.export_array[13:] = 200.
        self.commands = []
        self.last_status = 0
        self.last_substeps = 0
        self.next_interval = .02
        self.next_status = 0
        self.next_overrides = {}

    def step(self, command, interval):
        assert interval.total_seconds() == .02
        self.commands.append(np.array([command[name] for name in ACTION_ORDER]))
        self.t_current += self.next_interval
        self.last_substeps = int(round(self.next_interval/self.t_step))
        self.last_status = self.next_status
        self.export_array[1] += .2
        self.export_array[11] = command[ACTION_ORDER[-1]]
        for name, value in self.next_overrides.items():
            self.export_array[self.export_label_array.index(name)] = value
        self.next_interval, self.next_status, self.next_overrides = .02, 0, {}
        return dict(zip(self.export_label_array, self.export_array)), self.last_status, self.t_current

    def close(self):
        self.closed = True


class FakePredictor:
    def __init__(self):
        self.model = torch.nn.Module()
        self.model.parameter = torch.nn.Parameter(torch.ones(1))
        self.model.norm = torch.nn.Module()
        self.model.norm.register_buffer("ymean", torch.zeros(10))
        self.model.norm.register_buffer("ystd", torch.ones(10))
        self.calls = []

    def predict(self, history_y, history_u, plan):
        self.calls.append((history_y.copy(), history_u.copy(), plan.copy()))
        result = np.repeat(history_y[:, -1:, :], 25, axis=1)
        result[:, :, 5] = np.arange(1, 26)*.01
        result[:, :, 2] = np.arange(1, 26)*.001
        return torch.tensor(result, dtype=torch.float32)

    extract_state_features = staticmethod(Predictor.extract_state_features)


def make_env(mode="predictive", max_steps=100, **sections):
    cfg = deepcopy(DEFAULT_CONFIG)
    cfg["observation"]["mode"] = mode
    cfg["control"]["max_steps"] = max_steps
    for name, values in sections.items():
        cfg[name].update(values)
    manager = FakeManager()
    predictor = FakePredictor() if mode == "predictive" else None
    return StabilityEnv(manager, predictor, cfg)


def transition(env, action=None):
    return env.step(np.zeros(4) if action is None else action)


def test_contract_and_frozen_predictor():
    env = make_env()
    assert env.state_dim == 38
    assert observation_contract(env.cfg)["feature_names"][-1] == "prediction_ready"
    assert env.action_dim == 4
    assert not env.predictor.model.training
    assert all(not p.requires_grad for p in env.predictor.model.parameters())
    obs, info = env.reset(seed=123)
    assert obs.shape == (38,)
    assert info["time"] == .02
    assert not info["prediction_ready"]
    assert len(env.history.y) == 0
    assert len(env.manager.commands) == 1
    np.testing.assert_array_equal(env.manager.commands[0], np.zeros(5))
    np.testing.assert_array_equal(obs[-7:], np.zeros(7))
    env.close()
    env.close()
    assert env.manager.closed


def test_cached_observation_advances_upstream_controllers_only_once():
    # Stay below the slew limiter; otherwise anti-windup correctly freezes the integral.
    env = make_env(scenario={"target_speed_kph": 30.05})
    calls = []
    original = env.longitudinal.step

    def count_calls(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    env.longitudinal.step = count_calls
    obs, _ = env.reset()
    integral = env.longitudinal.integral
    for _ in range(5):
        np.testing.assert_array_equal(env.observation(), obs)
    assert env.longitudinal.integral == integral
    assert len(calls) == 1
    transition(env)
    assert len(calls) == 2
    assert env.longitudinal.integral != integral


def test_zero_residual_preserves_driver_and_baseline_and_actual_si():
    env = make_env(scenario={"kind": "step", "start_s": 0., "ramp_s": .02,
                            "target_speed_kph": 40.})
    env.reset()
    transition(env)
    _, reward, terminated, truncated, info = transition(env)
    assert not terminated and not truncated
    assert info["driver_steering_deg"] == 35.
    assert np.all(info["base_torques_nm"] > 0)
    np.testing.assert_array_equal(info["executed_residual"], np.zeros(5))
    np.testing.assert_array_equal(info["action_native"][:4], info["base_torques_nm"])
    assert info["action_native"][-1] == info["driver_steering_deg"]
    assert info["u_si"][-1] == pytest.approx(np.deg2rad(35.))
    assert info["reward_terms"]["control_effort"] == 0.
    assert info["reward_terms"]["control_rate"] == 0.
    assert reward == pytest.approx(sum(info["reward_terms"].values()))
    np.testing.assert_array_equal(env.history.u[-1], info["u_si"])


def test_prediction_uses_twenty_real_past_commands_and_held_current_context():
    env = make_env(scenario={"kind": "sine", "start_s": 0., "ramp_s": .02,
                            "target_speed_kph": 40.})
    command_times = []
    original = env.scenario.command

    def command(time):
        command_times.append(time)
        return original(time)

    env.scenario.command = command
    env.reset()
    infos = []
    for index in range(20):
        _, _, _, _, info = transition(env, np.array([.4, -.3, .2, .25]))
        infos.append(info)
        assert not info["prediction_ready"]
        assert len(env.predictor.calls) == int(index == 19)
    past_y, past_u, plan = env.predictor.calls[0]
    np.testing.assert_array_equal(past_y[0], np.stack([row["y_si"] for row in infos]))
    np.testing.assert_array_equal(past_u[0], np.stack([row["u_si"] for row in infos]))
    assert env.history.last_time == pytest.approx(env.time-.02)
    np.testing.assert_allclose(command_times, np.arange(21)*.02)
    expected = env.allocator.preview(env.decision["base_torques_nm"], env.decision["driver_steering_deg"])["action_native"]
    expected[-1] *= np.pi/180
    np.testing.assert_allclose(plan[0], np.repeat(expected[None], 25, axis=0), atol=1e-6)
    np.testing.assert_allclose(env.observation()[-7:], [.05, .005, .15, .015, .25, .025, 1.])
    assert env.decision["driver_steering_deg"] != infos[-1]["driver_steering_deg"]
    # The next policy command changes only actual inputs, never the already supplied forecast plan.
    _, _, _, _, next_info = transition(env, np.array([-1., 1., 0., -1.]))
    np.testing.assert_array_equal(next_info["forecast_plan_u_si"], plan[0])
    assert not np.allclose(next_info["u_si"], plan[0, 0])


def test_feedback_mode_omits_all_prediction_features_and_calls():
    env = make_env("feedback")
    obs, _ = env.reset()
    assert obs.shape == (31,)
    assert not any("t5" in name or "prediction_ready" in name for name in env.observation_spec["feature_names"])
    for _ in range(22):
        obs, _, _, _, info = transition(env)
    assert not info["prediction_ready"]
    np.testing.assert_array_equal(info["forecast_y_si"], np.zeros((25, 10)))


def test_reference_ignores_sac_steering_and_xy_not_a_termination_target():
    envs = [make_env("feedback", scenario={"kind": "step", "start_s": 0., "ramp_s": .02}) for _ in range(2)]
    for env in envs:
        env.reset()
    for _ in range(4):
        first = transition(envs[0])
        envs[1].manager.next_overrides = {"XCG_TM": 10000., "YCG_TM": -10000.}
        second = transition(envs[1], [0., 0., 0., 1.])
        assert not second[2]
        assert first[4]["yaw_rate_reference_rad_s"] == second[4]["yaw_rate_reference_rad_s"]
    assert first[4]["action_native"][-1] != second[4]["action_native"][-1]


@pytest.mark.parametrize("field,value,reason", [
    ("Beta", 12.1, "beta_limit"), ("Roll", -20.1, "roll_limit"),
    ("AVz", np.rad2deg(2.1), "yaw_rate_limit"), ("Vx", -7.3, "reverse_speed"),
])
def test_real_feedback_failure_has_penalty_and_no_next_controller_advance(field, value, reason):
    env = make_env("feedback", scenario={"target_speed_kph": 40.})
    env.reset()
    previous_pi = env.longitudinal.last_total
    env.manager.next_overrides = {field: value}
    _, reward, terminated, truncated, info = transition(env)
    assert terminated and not truncated
    assert info["termination_reason"] == reason
    assert info["reward_terms"]["failure"] == -25.
    assert reward < 0.
    assert env.longitudinal.last_total == previous_pi
    assert not env.history.ready and len(env.history.y) == 0
    with pytest.raises(RuntimeError, match="reset"):
        transition(env)


def test_normal_straight_driving_scores_positive_and_time_limit_bootstraps():
    env = make_env("feedback", max_steps=2)
    env.reset()
    _, reward, terminated, truncated, _ = transition(env)
    assert reward == pytest.approx(1.)
    assert not terminated and not truncated
    obs, reward, terminated, truncated, info = transition(env)
    assert not terminated and truncated
    assert info["termination_reason"] == "time_limit"
    assert np.isfinite(obs).all()


def record_episode(env, recorder, count):
    env.reset()
    for _ in range(count):
        _, reward, terminated, truncated, info = transition(env, [.1, -.1, 0., .1])
        recorder.append(info, reward, terminated, truncated)
    return info


def test_episode_roundtrip_includes_raw_si_plan_and_rewards(tmp_path):
    env, recorder = make_env(max_steps=22), EpisodeRecorder(synthetic=True)
    record_episode(env, recorder, 22)
    path = recorder.save(tmp_path/"episode.npz")
    assert len(recorder) == recorder.full_steps == 22
    assert not path.with_name(path.name+".tmp").exists()
    with pytest.raises(ValueError, match="Synthetic"):
        load_episode(path)
    saved = load_episode(path, allow_synthetic=True)
    assert saved["y_si"].shape == (23, 10)
    assert saved["raw_exports"].shape == (23, 17)
    assert saved["forecast_y_si"].shape == (22, 25, 10)
    assert saved["prediction_ready"].sum() == 2
    np.testing.assert_allclose(saved["sum_delta_torque_nm"], 0., atol=1e-8)
    assert saved["truncated"][-1]
    assert json.loads(str(saved["terminal_fragment_json"])) is None
    with pytest.raises(ValueError, match="continue"):
        recorder.append(recorder.rows[-1][0], 1., False, False)


@pytest.mark.parametrize("full_steps", [0, 3])
def test_partial_native_end_preserves_only_full_samples_and_separate_fragment(tmp_path, full_steps):
    env, recorder = make_env(), EpisodeRecorder(synthetic=True)
    record_episode(env, recorder, full_steps) if full_steps else env.reset()
    env.manager.next_interval, env.manager.next_status = .01, 1
    _, reward, terminated, truncated, info = transition(env)
    assert terminated and not truncated
    assert not info["valid_transition"]
    assert info["termination_reason"] == "native_partial_termination"
    assert info["solver_substeps"] == 20
    recorder.append(info, reward, terminated, truncated)
    assert len(recorder) == full_steps
    assert len(env.history.y) == 0
    path = recorder.save(tmp_path/f"partial_{full_steps}.npz")
    saved = load_episode(path, allow_synthetic=True, allow_empty=True)
    assert len(saved["u_si"]) == full_steps
    fragment = json.loads(str(saved["terminal_fragment_json"]))
    assert fragment["info"]["transition_dt_s"] == pytest.approx(.01)
    if full_steps:
        assert saved["truncated"][-1] and not saved["terminated"][-1]
        assert saved["termination_reason"][-1] == "before_native_partial_termination"
        assert saved["time"][-1] == pytest.approx(info["time"])
    else:
        with pytest.raises(ValueError, match="no complete"):
            load_episode(path, allow_synthetic=True)


def test_nonterminal_clock_fault_is_rejected_and_history_cleared():
    env = make_env()
    env.reset()
    transition(env)
    env.manager.next_interval = .01
    with pytest.raises(ValueError, match="control interval"):
        transition(env)
    assert len(env.history.y) == 0
    assert not env.active


def test_interrupted_recording_closes_last_full_sample_without_extra_transition(tmp_path):
    env, recorder = make_env("feedback"), EpisodeRecorder(synthetic=True)
    record_episode(env, recorder, 3)
    recorder.mark_interrupted("solver_exception")
    recorder.mark_interrupted("second_request")
    saved = load_episode(recorder.save(tmp_path/"interrupted.npz"), allow_synthetic=True)
    assert len(saved["u_si"]) == 3
    assert saved["truncated"][-1] and not saved["terminated"][-1]
    assert saved["termination_reason"][-1] == "solver_exception"
    assert json.loads(str(saved["terminal_fragment_json"])) is None
    with pytest.raises(ValueError, match="continue"):
        recorder.append(recorder.rows[-1][0], 1., False, False)
    empty = EpisodeRecorder(synthetic=True)
    empty.mark_interrupted()
    assert empty.full_steps == 0


@pytest.mark.parametrize("corruption", ["time", "raw_si", "command_si", "short_step"])
def test_recording_validation_rejects_unit_and_clock_corruption(tmp_path, corruption):
    env, recorder = make_env("feedback", max_steps=2), EpisodeRecorder(synthetic=True)
    record_episode(env, recorder, 2)
    path = recorder.save(tmp_path/"valid.npz")
    saved = load_episode(path, allow_synthetic=True)
    if corruption == "time":
        saved["time"][1] += .01
    elif corruption == "raw_si":
        saved["raw_exports"][0, 6] += 10.
    elif corruption == "command_si":
        saved["u_si"][0, -1] += 1.
    else:
        saved["solver_substeps"][0] = 20
    with path.open("wb") as handle:
        np.savez_compressed(handle, **saved)
    with pytest.raises((ValueError, AssertionError)):
        load_episode(path, allow_synthetic=True)
