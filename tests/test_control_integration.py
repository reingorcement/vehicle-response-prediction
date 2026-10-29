from datetime import timedelta
from pathlib import Path
import random
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from control_integration.runtime import DEFAULT_PACKAGE, connect_rl
connect_rl()
from control_integration.signals import ACTION_ORDER, ActionMap, command_to_si, observed_to_si
from control_integration.environment import PredictiveEnv
from control_integration.smoke_env import SmokeEnv
from control_integration.episodes import EpisodeRecorder, load_episode
from control_integration.finetune import EpisodeWindows, differentiable_rollout
from control_integration.sac import PredictiveSAC
from control_integration.train import save_checkpoint, restore_checkpoint
from predictor import Predictor


@pytest.fixture
def predictor():
    torch.set_num_threads(1)
    return Predictor.load(DEFAULT_PACKAGE)


@pytest.fixture
def env(predictor):
    return PredictiveEnv(SmokeEnv(predictor.model.norm.ymean.numpy()), predictor)


def test_unit_conversion_and_named_action_order():
    raw = dict(Vx=36, Vy=-3.6, Beta=180, Ax=9.8, Ay=-19.6, AVz=180,
               AVy_L1=60, AVy_R1=120, AVy_L2=-60, AVy_R2=0)
    np.testing.assert_allclose(observed_to_si(raw), [10, -1, np.pi, 9.80665, -19.6133,
        np.pi, 2*np.pi, 4*np.pi, -2*np.pi, 0], rtol=1e-6)
    ranges = dict(reversed([(k, (-280, 280)) for k in ACTION_ORDER[:-1]]))
    ranges[ACTION_ORDER[-1]] = (-180, 180)
    mapper = ActionMap(ranges)
    action = np.array([1, -1, 0.5, -0.5, 1])
    command = mapper.command(action)
    np.testing.assert_allclose(command_to_si(command), [280, -280, 140, -140, np.pi])
    np.testing.assert_allclose(mapper.normalized(command), action)
    with pytest.raises(ValueError):
        mapper.command([0, 0, 0, 0, 2])
    with pytest.raises(KeyError):
        observed_to_si({})


def test_real_history_warmup_and_pre_state_alignment(env):
    state, _ = env.reset()
    np.testing.assert_array_equal(state[-7:], 0)
    first = env.measured_y.copy()
    for i in range(20):
        state, _, done, info = env.step(np.full(5, 0.1, dtype=np.float32))
        assert not done
        assert bool(state[-1]) == (i == 19)
        if i == 0:
            np.testing.assert_array_equal(info["y_si"], first)
            np.testing.assert_array_equal(env.history.y[0], first)
    assert np.isclose(env.history.last_time, env.time - 0.02)
    hy, hu = env.history.arrays()
    plan = np.repeat(env.previous_u[None, None], 25, axis=1)
    predicted = env.predictor.predict(hy, hu, plan).numpy()
    expected = (env.predictor.extract_state_features(predicted)[0] - env.feature_mean) / env.feature_std
    np.testing.assert_allclose(state[-7:-1], expected, rtol=1e-6)
    # Reset does not replicate the initial sample to manufacture a ready history.
    state, _ = env.reset()
    assert not env.history.ready
    np.testing.assert_array_equal(state[-7:], 0)


def test_fault_and_terminal_clear_history(env):
    env.reset()
    env.step(np.zeros(5))
    env.base.carsim_manager.t_current += 0.001
    with pytest.raises(ValueError, match="macro interval"):
        env.step(np.zeros(5))
    assert not env.history.ready and not env.active and len(env.history.y) == 0
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros(5))
    env.reset()
    original_step = env.base.step
    def terminal(action):
        o, p, r, _, i = original_step(action)
        return o, p, r, True, i
    env.base.step = terminal
    _, _, terminated, _ = env.step(np.zeros(5))
    assert terminated and not env.active and len(env.history.y) == 0


def test_episode_windows_terminal_alignment_and_synthetic_guard(env, tmp_path):
    env.reset()
    recorder = EpisodeRecorder(synthetic=True)
    for i in range(51):
        _, reward, terminated, info = env.step(np.zeros(5))
        recorder.append(info, reward, terminated, i == 50)
    path = tmp_path / "episode.npz"
    recorder.save(path)
    with pytest.raises(ValueError, match="Synthetic"):
        load_episode(path)
    y, u = load_episode(path, allow_synthetic=True)
    windows = EpisodeWindows([path], stride=5, allow_synthetic=True)
    assert windows.windows == [(0, 20), (0, 25), (0, 26)]
    up, yp, uf, targets = windows[-1]
    np.testing.assert_array_equal(yp[-1], y[25])
    np.testing.assert_array_equal(up[-1], u[25])
    np.testing.assert_array_equal(uf, u[26:51])
    np.testing.assert_array_equal(targets[0], y[26])
    np.testing.assert_array_equal(targets[-1], y[51])


def test_gradient_rollout_matches_public_api(predictor):
    with np.load(DEFAULT_PACKAGE / "golden_io.npz") as golden:
        up = torch.from_numpy(golden["history_u_si"][:2])
        yp = torch.from_numpy(golden["history_y_si"][:2])
        uf = torch.from_numpy(golden["future_u_si"][:2])
    prediction = differentiable_rollout(predictor.model, up, yp, uf)
    torch.testing.assert_close(prediction[:, 1:], predictor.predict(yp, up, uf))
    prediction.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in predictor.model.parameters())


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_sac_checkpoint_restores_next_update_and_rejects_changed_predictor(device, tmp_path):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("No CUDA")
    torch.set_num_threads(1)
    random.seed(7)
    torch.manual_seed(7)
    a = PredictiveSAC(30, device=device, hidden_dim=16, capacity=32)
    rng = np.random.default_rng(7)
    for i in range(20):
        a.buffer.add(rng.normal(size=30).astype(np.float32), rng.uniform(-1, 1, 5).astype(np.float32),
                     float(i/20), rng.normal(size=30).astype(np.float32), i % 5 == 0)
    a.update(8)
    path = tmp_path / "checkpoint.pt"
    metadata = {"predictor_sha256": "expected"}
    save_checkpoint(path, a, metadata, 20, 1)
    a.update(8)
    expected = {k: v.detach().cpu().clone() for k, v in a.actor.state_dict().items()}
    b = PredictiveSAC(30, device=device, hidden_dim=16, capacity=32)
    assert restore_checkpoint(path, b, metadata, resume=True) == (20, 1)
    assert b.buffer.size() == 20
    b.update(8)
    assert b.updates == a.updates
    for k, v in b.actor.state_dict().items():
        torch.testing.assert_close(v.cpu(), expected[k], atol=0, rtol=0)
    with pytest.raises(ValueError, match="Checkpoint"):
        restore_checkpoint(path, b, {"predictor_sha256": "changed"}, resume=True)


def test_solver_stops_immediately_and_validates_before_stepping():
    from pycarsimlib.core import CarsimManager
    manager = CarsimManager.__new__(CarsimManager)
    manager.t_step, manager.t_current = 0.0005, 0.0
    manager.import_label_array = list(ACTION_ORDER)
    manager.export_label_array, manager.export_array = ["Vx"], [0.0]
    calls = []
    def integrate(t, actions, exports):
        calls.append(t)
        return (1 if len(calls) == 3 else 0), [t]
    manager.solver_api = SimpleNamespace(integrate_io=integrate)
    commands = dict.fromkeys(ACTION_ORDER, 0.0)
    _, status, current = manager.step(commands, timedelta(seconds=0.02))
    assert status == 1 and len(calls) == 3 and current == pytest.approx(0.0015)
    with pytest.raises(ValueError, match="integer multiple"):
        manager.step(commands, timedelta(seconds=0.0006))
    commands[ACTION_ORDER[0]] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        manager.step(commands, timedelta(seconds=0.02))
    assert manager.t_current == current


def test_explicit_solver_path_without_vehicle_code(tmp_path):
    from pycarsimlib.api.vs_solver import vs_solver
    sim = tmp_path / "simfile.sim"
    sim.write_text('DLLFILE "Programs/carsim_64.dll"\n', encoding="utf-8")
    assert Path(vs_solver().get_dll_path(str(sim))) == tmp_path / "Programs/carsim_64.dll"
