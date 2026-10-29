"""Runner/checkpoint checks use fake learners and solvers; no optimizer step or DLL."""
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from stability_control.config import DEFAULT_CONFIG
from stability_control import runner
from stability_control.reporting import aggregate_metrics, episode_metrics


class FakeBuffer:
    def __init__(self):
        self.buffer = deque(maxlen=100)

    def size(self):
        return len(self.buffer)

    def add(self, *transition):
        self.buffer.append(transition)


class FakeAgent:
    def __init__(self):
        self.actor = torch.nn.Linear(3, 4)
        self.buffer = FakeBuffer()
        self.updates = 17
        self.loaded_state = None

    def state_dict(self):
        return dict(actor=self.actor.state_dict(), updates=self.updates,
                    critic=torch.tensor([1.25]), targets=torch.tensor([2.5]),
                    optimizers={"step": 17, "exp_avg": torch.tensor([.7])},
                    log_alpha=torch.tensor(-4.5))

    def load_state_dict(self, value):
        self.loaded_state = value
        self.actor.load_state_dict(value["actor"])
        self.updates = value["updates"]

    def action(self, state, deterministic=False):
        assert deterministic
        return np.full(4, .125, dtype=np.float32)

    def update(self, *_):
        raise AssertionError("Tests must never invoke learner updates")


def metadata(cfg=None):
    return runner.make_metadata(cfg or deepcopy(DEFAULT_CONFIG), {"state_dim": 3},
        {"solver_sha256": "same-solver", "source_sha256": "same-source"},
        {"network.py": "same-code"}, {"sha256": "same-package"})


def test_resume_restores_all_state_replay_counters_and_rng(tmp_path):
    agent = FakeAgent()
    agent.buffer.add(np.ones(3, np.float32), np.zeros(4, np.float32), 1.5,
                     np.full(3, 2, np.float32), True)
    random.seed(191)
    np.random.seed(281)
    torch.manual_seed(373)
    runner.save_checkpoint(tmp_path / "last.pt", agent, metadata(), total_steps=1234, completed_episodes=19)
    expected = (random.random(), np.random.rand(), torch.rand(3))
    random.seed(1)
    np.random.seed(2)
    torch.manual_seed(3)
    restored = FakeAgent()
    state = runner.load_checkpoint(tmp_path / "last.pt", restored, metadata(), resume=True)
    assert state["total_steps"] == 1234 and state["completed_episodes"] == 19
    assert state["inherited_updates"] == 17 and restored.updates == 17
    assert restored.loaded_state["optimizers"]["step"] == 17
    assert torch.equal(restored.loaded_state["critic"], torch.tensor([1.25]))
    assert torch.equal(restored.loaded_state["targets"], torch.tensor([2.5]))
    assert restored.buffer.size() == 1
    actual_transition = restored.buffer.buffer[0]
    for expected_column, actual_column in zip(agent.buffer.buffer[0], actual_transition):
        np.testing.assert_array_equal(expected_column, actual_column)
    assert random.random() == expected[0]
    assert np.random.rand() == expected[1]
    assert torch.equal(torch.rand(3), expected[2])


def test_evaluation_loads_actor_only_and_does_not_restore_training_rng(tmp_path):
    agent = FakeAgent()
    runner.save_checkpoint(tmp_path / "last.pt", agent, metadata(), total_steps=500, completed_episodes=50)
    evaluating = FakeAgent()
    random.seed(991)
    before = random.getstate()
    restored = runner.load_checkpoint(tmp_path / "last.pt", evaluating, metadata(), resume=False)
    assert evaluating.loaded_state is None and evaluating.buffer.size() == 0
    assert restored["inherited_updates"] == evaluating.updates == 17
    assert before == random.getstate()
    assert all(torch.equal(v, evaluating.actor.state_dict()[k]) for k, v in agent.actor.state_dict().items())


def test_resume_identity_moves_by_content_and_allows_only_run_length_changes():
    cfg = deepcopy(DEFAULT_CONFIG)
    original = metadata(cfg)
    cfg["runtime"].update(rl_root="Z:/server/control", predictor_package="Z:/server/predictor",
                          carsim_database="Z:/db", device="cuda:0", native_work_root="Z:/runtime")
    cfg["training"].update(episodes=7, save_every=2)
    runner.assert_compatible(original, metadata(cfg), resume=True)
    cfg["reward"]["yaw_weight"] += .1
    with pytest.raises(ValueError, match="task"):
        runner.assert_compatible(original, metadata(cfg), resume=True)
    with pytest.raises(ValueError, match="task"):
        runner.assert_compatible(original, metadata(cfg), resume=False)


def test_evaluation_scenario_override_is_explicit_but_resume_rejects_it():
    cfg = deepcopy(DEFAULT_CONFIG)
    original = metadata(cfg)
    cfg["scenario"]["target_speed_kph"] = 60
    cfg["control"].update(initial_speed_kph=60, max_steps=200)
    cfg["vehicle"]["mu"] = .5
    changes = runner.assert_compatible(original, metadata(cfg), resume=False)
    assert changes["vehicle.mu"] == dict(training=.9, evaluation=.5)
    assert changes["scenario"]["evaluation"]["target_speed_kph"] == 60
    with pytest.raises(ValueError, match="task"):
        runner.assert_compatible(original, metadata(cfg), resume=True)
    cfg["vehicle"]["steer_ratio"] += 1
    with pytest.raises(ValueError):
        runner.assert_compatible(original, metadata(cfg), resume=False)


def test_changed_learning_settings_and_old_checkpoint_are_rejected(tmp_path):
    cfg = deepcopy(DEFAULT_CONFIG)
    cfg["training"]["batch_size"] = 128
    with pytest.raises(ValueError, match="resume_settings"):
        runner.assert_compatible(metadata(), metadata(cfg), resume=True)
    runner.assert_compatible(metadata(), metadata(cfg), resume=False)
    torch.save(dict(schema="predictive_sac_v1", episode_boundary=True), tmp_path / "old.pt")
    with pytest.raises(ValueError, match="legacy"):
        runner.load_checkpoint(tmp_path / "old.pt", FakeAgent(), metadata(), resume=True)


def test_training_is_explicit_and_baseline_or_partial_never_updates():
    assert runner.parser().parse_args(["--config", "settings.yaml"]).mode == "check"
    agent = FakeAgent()
    for mode in ("baseline", "evaluate", "check"):
        runner.record_training_transition(agent, DEFAULT_CONFIG, mode, np.ones(3), np.zeros(4), 1.,
                                           np.ones(3), False, {"valid_transition": True})
    runner.record_training_transition(agent, DEFAULT_CONFIG, "train", np.ones(3), np.zeros(4), 1.,
                                       np.ones(3), True, {"valid_transition": False})
    assert agent.buffer.size() == 0 and agent.updates == 17
    runner.record_training_transition(agent, DEFAULT_CONFIG, "train", np.ones(3), np.zeros(4), 1.,
                                       np.ones(3), False, {"valid_transition": True})
    assert agent.buffer.size() == 1 and agent.updates == 17
    np.testing.assert_array_equal(runner.policy_step(None, None, mode="baseline", total_steps=0,
                                                   random_steps=100, action_dim=4), np.zeros(4))
    np.testing.assert_array_equal(runner.policy_step(agent, None, mode="evaluate", total_steps=0,
                                                   random_steps=100, action_dim=4), np.full(4, .125))


def test_scenario_seed_does_not_depend_on_replay_or_policy_rng():
    expected = [runner.scenario_seed(42, i) for i in range(5)]
    for _ in range(37):
        random.random()
        np.random.rand()
        torch.rand(1)
    assert [runner.scenario_seed(42, i) for i in range(5)] == expected
    assert len(set(expected)) == 5


def _fake_run(monkeypatch, tmp_path, *, close_failure=False, step_failure=False, stop_at_first_step=False):
    import predictor
    import control_integration.native
    import stability_control.environment
    import stability_control.recording
    import stability_control.reporting
    from stability_control import config
    cfg = deepcopy(DEFAULT_CONFIG)
    cfg["control"]["max_steps"] = 3
    cfg["training"]["episodes"] = 2
    cfg["runtime"]["predictor_package"] = str(tmp_path)
    cfg["runtime"]["carsim_database"] = str(tmp_path / "fake-db")
    model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(config, "load_config", lambda _: deepcopy(cfg))
    monkeypatch.setattr(runner, "connect_rl", lambda _: tmp_path)
    monkeypatch.setattr(runner, "verify_package", lambda _: "predictor-hash")
    monkeypatch.setattr(runner, "implementation_hashes", lambda _: {"runtime.py": "hash"})
    monkeypatch.setattr(runner, "content_manifest", lambda _: {"sha256": "package"})
    monkeypatch.setattr(predictor.Predictor, "load", lambda *a, **k: SimpleNamespace(model=model))
    def forbidden_agent(*a, **k):
        raise AssertionError("A baseline must not construct a SAC agent")
    monkeypatch.setattr(runner, "create_agent", forbidden_agent)
    solver = tmp_path / "fake.dll"
    solver.write_bytes(b"identity only; never loaded")
    instances = []
    class Native:
        def __init__(self, *a, **k):
            self.contract, self.source_hash, self.config = {}, "source", {"solver": solver}
            self.closed = False
            instances.append(self)
        def close(self):
            self.closed = True
            if close_failure:
                raise OSError("fake close failure")
    class Env:
        state_dim, action_dim, contract = 3, 4, {}
        def __init__(self, manager, predictor, cfg):
            self.manager, self.steps = manager, 0
        def reset(self, seed=None):
            self.steps = 0
            return np.zeros(3), {"seed": seed}
        def step(self, action):
            np.testing.assert_array_equal(action, np.zeros(4))
            self.steps += 1
            if self.steps == 1 and stop_at_first_step:
                (tmp_path / "run" / "STOP").write_text("stop after complete episode", encoding="utf-8")
            if self.steps == 2 and step_failure:
                raise ArithmeticError("fake native step failure")
            return np.zeros(3), 1., False, self.steps == 3, {"valid_transition": True, "termination_reason": "time_limit"}
        def close(self):
            self.manager.close()
    class Recorder:
        def append(self, *args):
            pass
        def mark_interrupted(self, reason):
            assert reason == "runner_exception"
        def save(self, path):
            Path(path).write_bytes(b"fake diagnostic")
    monkeypatch.setattr(control_integration.native, "IsolatedCarsimManager", Native)
    monkeypatch.setattr(stability_control.environment, "StabilityEnv", Env)
    monkeypatch.setattr(stability_control.recording, "EpisodeRecorder", Recorder)
    monkeypatch.setattr(stability_control.reporting, "summarize_run", lambda _: {"fake": True})
    return instances


def test_baseline_main_uses_local_counters_and_closes_without_any_learner(monkeypatch, tmp_path):
    instances = _fake_run(monkeypatch, tmp_path)
    run = tmp_path / "run"
    summary = runner.main(["--config", "unused.yaml", "--run-dir", str(run), "--mode", "baseline", "--episodes", "2"])
    assert summary["new_sac_updates"] == summary["sac_updates"] == summary["inherited_sac_updates"] == 0
    assert summary["episodes"] == 2 and summary["total_steps"] == summary["invocation_steps"] == 6
    assert instances[0].closed and summary["native_closed"]
    assert not (run / "last.pt").exists()


def test_close_failure_never_publishes_completed_summary(monkeypatch, tmp_path):
    _fake_run(monkeypatch, tmp_path, close_failure=True)
    run = tmp_path / "run"
    with pytest.raises(RuntimeError, match="failure.json"):
        runner.main(["--config", "unused.yaml", "--run-dir", str(run), "--mode", "baseline", "--episodes", "1"])
    assert not (run / "summary.json").exists()
    failure = json.loads((run / "failure.json").read_text(encoding="utf-8"))
    assert failure["error"] is None and failure["close_error"]["message"] == "fake close failure"


def test_step_and_close_failures_both_survive_with_episode_diagnostics(monkeypatch, tmp_path):
    instances = _fake_run(monkeypatch, tmp_path, close_failure=True, step_failure=True)
    run = tmp_path / "run"
    with pytest.raises(RuntimeError, match="failure.json"):
        runner.main(["--config", "unused.yaml", "--run-dir", str(run), "--mode", "baseline", "--episodes", "1"])
    failure = json.loads((run / "failure.json").read_text(encoding="utf-8"))
    assert failure["error"]["message"] == "fake native step failure"
    assert failure["close_error"]["message"] == "fake close failure" and instances[0].closed
    assert failure["invocation_steps"] == 1 and failure["completed_episodes"] == 0
    assert (run / "episodes" / "episode_000001_interrupted.npz").is_file()
    assert not (run / "summary.json").exists()


def test_stop_file_finishes_current_episode_then_closes(monkeypatch, tmp_path):
    instances = _fake_run(monkeypatch, tmp_path, stop_at_first_step=True)
    summary = runner.main(["--config", "unused.yaml", "--run-dir", str(tmp_path / "run"),
                           "--mode", "baseline", "--episodes", "2"])
    assert summary["status"] == "stopped" and summary["episodes"] == 1
    assert summary["total_steps"] == 3 and instances[0].closed
    assert summary["new_sac_updates"] == 0


def test_physical_report_uses_next_response_and_step_weighted_rms():
    y = np.zeros((3, 10))
    y[1:, 0], y[1:, 2], y[1:, 5] = [12, 14], np.deg2rad([2, 4]), [.3, .5]
    data = dict(u_si=np.zeros((2, 5)), y_si=y, executed_residual=np.zeros((2, 5)),
                proposed_residual=np.zeros((2, 5)), action_native=np.zeros((2, 5)),
                terminal_fragment_json=np.array("null"), termination_reason=np.array(["running", "time_limit"]),
                control_dt_s=np.array(.02), rewards=np.array([1., 1.]), terminated=np.array([False, False]),
                yaw_rate_reference_rad_s=np.array([.1, .1]), target_speed_mps=np.array([10., 10.]),
                sum_delta_torque_nm=np.zeros(2), prediction_ready=np.array([False, True]))
    row = episode_metrics(data, DEFAULT_CONFIG)
    assert row["yaw_tracking_rms_rad_s"] == pytest.approx(np.sqrt(.1))
    assert row["speed_error_rms_mps"] == pytest.approx(np.sqrt(10))
    assert row["beta_peak_deg"] == pytest.approx(4)
    assert row["beta_risk_steps"] == 1 and row["beta_limit_exceed_steps"] == 0
    assert row["intervention_steps"] == 0 and not row["failed"]
    aggregate = aggregate_metrics([row, row])
    assert aggregate["full_steps"] == 4 and aggregate["beta_risk_fraction"] == .5
    assert aggregate["yaw_tracking_rms_rad_s"] == pytest.approx(np.sqrt(.1))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"))])
def test_real_forward_check_never_opens_native_or_updates_parameters(monkeypatch, device):
    from control_integration.runtime import DEFAULT_PACKAGE, DEFAULT_RL_ROOT
    from stability_control import config
    import control_integration.native
    cfg = deepcopy(DEFAULT_CONFIG)
    cfg["runtime"].update(predictor_package=str(DEFAULT_PACKAGE), rl_root=str(DEFAULT_RL_ROOT),
                          device=device, predictor_device=device, carsim_database=None)
    monkeypatch.setattr(config, "load_config", lambda _: deepcopy(cfg))
    def forbidden(*a, **k):
        raise AssertionError("Check must not start CarSim or update any parameters")
    monkeypatch.setattr(control_integration.native, "IsolatedCarsimManager", forbidden)
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    result = runner.main(["--config", "unused.yaml"])
    assert result["status"] == "check_passed" and result["action_finite"]
    assert result["sac_updates"] == result["predictor_updates"] == 0
    assert not result["carsim_executed"]
    assert result["prediction_shape"] == [1, 25, 10] and result["action_dim"] == 4


def test_native_execution_requires_database_before_loading_any_solver(monkeypatch):
    from stability_control import config
    monkeypatch.setattr(config, "load_config", lambda _: deepcopy(DEFAULT_CONFIG))
    with pytest.raises(ValueError, match="runtime.carsim_database"):
        runner.main(["--config", "unused.yaml", "--run-dir", "unused-run", "--mode", "baseline"])


def test_paired_reports_allow_distinct_observations_but_reject_different_scenario_seeds(monkeypatch, tmp_path):
    from stability_control import reporting
    paths = [tmp_path / "feedback", tmp_path / "predictive"]
    for path, mode in zip(paths, ("feedback", "predictive")):
        path.mkdir()
        cfg = deepcopy(DEFAULT_CONFIG)
        cfg["observation"]["mode"] = mode
        runner.atomic_json(path / "config.json", {"config": cfg, "mode": "evaluate"})
        runner.atomic_json(path / "summary.json", {"status": "completed", "native_closed": True, "new_sac_updates": 0})
        runner.atomic_json(path / "integration.json", {"native": {}, "source_hashes": {}, "predictor_package": {}})
        (path / "metrics.jsonl").write_text('{"scenario_seed": 123}\n', encoding="utf-8")
    monkeypatch.setattr(reporting, "summarize_run", lambda _: {"episodes": [{}], "aggregate": {"failed_episodes": 0}})
    assert reporting.compare_runs(*paths)["paired_scenario_seeds"] == [123]
    (paths[1] / "metrics.jsonl").write_text('{"scenario_seed": 124}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="scenario-seed"):
        reporting.compare_runs(*paths)
