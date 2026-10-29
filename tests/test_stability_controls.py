"""Physical control contracts, without CarSim, learning, or optimizer updates."""
from copy import deepcopy
import math
import random

import numpy as np
import pytest

from stability_control.allocation import ResidualAllocator, project_zero_sum_box
from stability_control.config import DEFAULT_CONFIG, load_config, validate_config
from stability_control.controllers import LongitudinalPI, YawReference
from stability_control.scenarios import DriverScenario


def allocation(cfg=None):
    cfg = deepcopy(DEFAULT_CONFIG) if cfg is None else cfg
    return ResidualAllocator(cfg["vehicle"], cfg["residual"], cfg["control"]["dt"])


def pi(cfg=None):
    cfg = deepcopy(DEFAULT_CONFIG) if cfg is None else cfg
    return LongitudinalPI(cfg["longitudinal"], cfg["vehicle"]["torque_limit_nm"], cfg["control"]["dt"])


def test_configuration_is_portable_strict_and_does_not_mutate_defaults(tmp_path):
    source = tmp_path / "config" / "run.yaml"
    source.parent.mkdir()
    source.write_text("runtime:\n  rl_root: ../rl\n  predictor_package: ../package\nscenario:\n  kind: straight\n", encoding="utf-8")
    original = deepcopy(DEFAULT_CONFIG)
    cfg = load_config(source, {"training": {"episodes": 12}})
    assert cfg["runtime"]["rl_root"] == str((tmp_path / "rl").resolve())
    assert cfg["runtime"]["predictor_package"] == str((tmp_path / "package").resolve())
    assert cfg["training"]["episodes"] == 12
    assert cfg["scenario"]["kind"] == "straight"
    assert DEFAULT_CONFIG == original
    with pytest.raises(ValueError, match="Unknown configuration key"):
        load_config(source, {"predictor_training": True})
    with pytest.raises(ValueError, match="Unknown configuration key"):
        load_config(source, {"training": {"episoeds": 3}})
    source.write_text("training:\n  episodes: 12\n  episodes: 18\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate configuration key"):
        load_config(source)


def test_configuration_requires_an_ascii_native_work_directory(tmp_path):
    source = tmp_path / "run.yaml"
    source.write_text("runtime:\n  native_work_root: ./\u4e2d\u6587\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ASCII-only"):
        load_config(source)


@pytest.mark.parametrize("section,key,value", [
    ("control", "dt", 0.01),
    ("vehicle", "steering_limit_deg", 82),
    ("scenario", "steering_amplitude_deg", 80),
    ("scenario", "kind", "unknown"),
    ("scenario", "frequency_hz", 0),
    ("runtime", "device", "cuda:-1"),
    ("training", "capacity", 16),
    ("training", "episodes", True),
    ("training", "episodes", 1.5),
    ("longitudinal", "kp", float("nan")),
    ("reward", "yaw_scale_rad_s", 0),
    ("termination", "reverse_speed_mps", 0),
])
def test_configuration_rejects_invalid_physical_or_training_contract(section, key, value):
    cfg = deepcopy(DEFAULT_CONFIG)
    cfg[section][key] = value
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_longitudinal_controller_brakes_and_recovers_from_saturation_without_windup():
    controller = pi()
    for _ in range(200):
        baseline = controller.step(100, 0, total_bounds=(-80, 80))
        assert baseline.sum() <= 80+1e-9
    assert controller.integral == 0  # Persistent unreachable demand must not accumulate.
    for _ in range(2):
        baseline = controller.step(0, 0, total_bounds=(-80, 80))
    np.testing.assert_allclose(baseline, 0, atol=1e-9)
    controller.reset()
    braking = controller.step(2, 10)
    assert np.all(braking < 0)
    assert braking.sum() == pytest.approx(-40)
    for _ in range(100):
        braking = controller.step(2, 10)
        assert np.all(np.abs(braking) <= 280)
    with pytest.raises(ValueError, match="finite"):
        controller.step(10, float("nan"))


def test_baseline_pi_can_track_a_simple_longitudinal_load_without_sac():
    controller = pi()
    speed = 2.0
    target = 8.0
    last_total = 0.0
    # This independent force-balance fixture verifies steady-state PI behavior.
    # Use a long enough window to assess the final constant-load balance;
    # this fixture does not replace the separate CarSim gain calibration.
    for _ in range(4500):
        torque = controller.step(target, speed).sum()
        assert abs(torque-last_total) <= 40+1e-9
        speed += 0.02*(torque-30.0)/(1600*0.325)
        last_total = torque
    assert speed == pytest.approx(target, abs=0.15)
    assert controller.last_total == pytest.approx(30, abs=15)


def test_zero_residual_preserves_base_and_driver_and_reset_restores_zero_state():
    allocator = allocation()
    base = np.array([40., 40., 40., 40.])
    command = allocator.allocate(np.zeros(4), base, 35)
    np.testing.assert_allclose(command["action_native"], [40, 40, 40, 40, 35], atol=1e-12)
    for _ in range(20):
        allocator.allocate([1, -1, .5, 1], base, 35)
    assert np.any(allocator.previous_torque_correction != 0)
    allocator.reset()
    np.testing.assert_array_equal(allocator.previous_torque_correction, 0)
    assert allocator.previous_steering_correction_deg == 0


def test_joint_projection_preserves_longitudinal_torque_under_asymmetric_saturation():
    allocator = allocation()
    base = np.array([279., 270., -279., -270.])
    result = allocator.allocate([-1, -1, 1, 0], base, 0)
    assert abs(result["torque_correction"].sum()) < 1e-9
    assert np.all(np.abs(result["action_native"][:4]) <= 280+1e-9)
    assert result["action_native"][:4].sum() == pytest.approx(base.sum(), abs=1e-9)
    assert result["constraints"]["torque_limited"]
    assert result["constraints"]["motor_saturated"]


def test_zero_sum_projection_rejects_infeasible_bounds_instead_of_changing_total_demand():
    with pytest.raises(ValueError, match="No zero-sum"):
        project_zero_sum_box(np.zeros(4), np.ones(4), np.ones(4)*2)
    with pytest.raises(ValueError, match="finite vector"):
        project_zero_sum_box([0, 0, 0, float("nan")], -np.ones(4), np.ones(4))


def test_full_controller_sequence_satisfies_rates_limits_and_total_torque():
    allocator = allocation()
    controller = pi()
    rng = np.random.default_rng(251)
    last_correction = np.zeros(4)
    last_steer = 0.0
    for index in range(600):
        # Alternate high acceleration/braking requests to exercise changing headroom.
        target = 40 if index % 120 < 60 else 0
        base = controller.step(target, 10, total_bounds=allocator.base_total_bounds())
        result = allocator.allocate(rng.uniform(-1, 1, 4), base, 60*math.sin(index*.07))
        correction = result["torque_correction"]
        steering = result["steering_correction_deg"]
        actual = result["action_native"]
        assert abs(correction.sum()) < 1e-8
        assert np.all(np.abs(correction) <= 80+1e-9)
        assert np.all(np.abs(correction-last_correction) <= 16+1e-9)
        assert abs(steering-last_steer) <= 1.2+1e-9
        assert abs(steering) <= 10+1e-9
        assert np.all(np.abs(actual[:4]) <= 280+1e-9)
        assert abs(actual[-1]) <= 81+1e-9
        assert actual[:4].sum() == pytest.approx(base.sum(), abs=1e-8)
        last_correction, last_steer = correction, steering


def test_prediction_preview_never_advances_allocator_state():
    allocator = allocation()
    base = np.full(4, 100.)
    allocator.allocate([1, -.5, .25, 1], base, 40)
    old_torque = allocator.previous_torque_correction.copy()
    old_steering = allocator.previous_steering_correction_deg
    first = allocator.preview(base, 50)
    second = allocator.preview(base, 50)
    np.testing.assert_array_equal(first["action_native"], second["action_native"])
    np.testing.assert_array_equal(allocator.previous_torque_correction, old_torque)
    assert allocator.previous_steering_correction_deg == old_steering
    allocator.allocate([-1, 1, -1, -1], base, 50, commit=False)
    np.testing.assert_array_equal(allocator.previous_torque_correction, old_torque)
    assert allocator.previous_steering_correction_deg == old_steering


def test_saturated_opposite_wheels_tolerate_roundoff_at_singleton_base_bounds():
    cfg = deepcopy(DEFAULT_CONFIG)
    rng = np.random.default_rng(294)
    cfg["residual"]["torque_limit_nm"] = rng.uniform(1, 550)
    cfg["residual"]["torque_rate_nm_s"] = rng.uniform(1, 100000)
    cfg["longitudinal"]["torque_rate_nm_s"] = rng.uniform(1, 100000)
    cfg["longitudinal"]["kp"] = rng.uniform(0, 10000)
    cfg["longitudinal"]["ki"] = rng.uniform(0, 10000)
    allocator, controller = allocation(cfg), pi(cfg)
    for _ in range(150):
        bounds = allocator.base_total_bounds()
        base = controller.step(float(rng.uniform(0, 33)), float(rng.uniform(-1, 34)), bounds)
        result = allocator.allocate(rng.uniform(-1, 1, 4), base, float(rng.uniform(-71, 71)))
        assert abs(result["torque_correction"].sum()) < 1e-8
        assert np.max(np.abs(result["action_native"][:4])) <= 280+1e-8
        assert result["action_native"][:4].sum() == pytest.approx(base.sum(), abs=1e-8)


def test_allocator_rejects_invalid_actions_and_driver_headroom():
    allocator = allocation()
    with pytest.raises(ValueError, match="residual steering margin"):
        allocator.allocate([0, 0, 0, 0], np.zeros(4), 80)
    with pytest.raises(ValueError, match="Normalized residual action"):
        allocator.allocate([2, 0, 0, 0], np.zeros(4), 0)
    with pytest.raises(ValueError, match="finite vector"):
        allocator.allocate([float("nan"), 0, 0, 0], np.zeros(4), 0)


def test_yaw_reference_depends_on_driver_and_respects_friction():
    cfg = deepcopy(DEFAULT_CONFIG)
    first = YawReference(cfg["vehicle"], cfg["reference"], .02)
    second = YawReference(cfg["vehicle"], cfg["reference"], .02)
    allocator = allocation()
    for _ in range(100):
        # Different SAC corrections must not be an argument of the reference model.
        allocator.allocate([1, -1, 0, -1], np.zeros(4), 50)
        assert first.step(50, 15) == second.step(50, 15)
    assert 0 < first.last_rate <= .9*9.80665/15
    limited = first.step(70, 50, mu=.1)
    assert abs(limited) <= .1*9.80665/50+1e-12
    first.reset()
    assert first.step(0, 30) == 0


@pytest.mark.parametrize("kind", ["straight", "step", "sine", "double_sine"])
def test_driver_waveforms_are_deterministic_bounded_and_rng_independent(kind):
    cfg = deepcopy(DEFAULT_CONFIG["scenario"])
    cfg["kind"] = kind
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    scenario = DriverScenario(cfg)
    times = np.linspace(0, 12, 701)
    values = [scenario.command(t) for t in times]
    assert max(abs(v["steering_deg"]) for v in values) <= cfg["steering_amplitude_deg"]+1e-9
    assert all(v["target_speed_kph"] == cfg["target_speed_kph"] for v in values)
    assert scenario.command(0)["steering_deg"] == 0
    scenario.reset(seed=13)
    assert values == [scenario.command(t) for t in times]
    assert random.getstate() == python_state
    after = np.random.get_state()
    assert after[0] == numpy_state[0] and np.array_equal(after[1], numpy_state[1]) and after[2:] == numpy_state[2:]
    if kind == "double_sine":
        assert scenario.command(12)["steering_deg"] == 0


def test_driver_reported_rate_matches_the_steering_signal():
    scenario = DriverScenario(DEFAULT_CONFIG["scenario"])
    for time in (1.1, 1.3, 2.1, 3.7):
        h = 1e-5
        derivative = (scenario.command(time+h)["steering_deg"]-scenario.command(time-h)["steering_deg"])/(2*h)
        assert scenario.command(time)["steering_rate_deg_s"] == pytest.approx(derivative, abs=1e-5)
