"""Channel masking, real-history propagation, and incomplete-native-step audits."""
import json

import numpy as np
import pytest

from scripts.evaluate_stability_interventions import MODES, InterventionRecorder, intervene, intervention_step
from stability_control.recording import load_episode
from test_stability_environment import make_env


@pytest.mark.parametrize('mode', MODES)
def test_mask_before_allocator_and_history_tracks_executed_inputs(mode, tmp_path):
    env = make_env(max_steps=100)
    env.reset(seed=42)
    original = np.array([.4, -.3, .2, .5], dtype=np.float32)
    recorder = InterventionRecorder(synthetic=True)
    executed = []
    for _ in range(25):
        _, reward, terminal, truncated, info = intervention_step(env, original, mode)
        recorder.append(info, reward, terminal, truncated)
        executed.append(info['u_si'])
        np.testing.assert_array_equal(info['normalized_action'], intervene(original, mode))
        if mode in ('zero_residual', 'steering_only'):
            np.testing.assert_allclose(info['executed_residual'][:4], 0, atol=1e-12)
        if mode in ('zero_residual', 'torque_only'):
            assert info['executed_residual'][4] == 0
    np.testing.assert_array_equal(original, np.array([.4, -.3, .2, .5], dtype=np.float32))
    np.testing.assert_allclose(env.predictor.calls[-1][1][0], np.array(executed[-20:]))
    preview = env.allocator.preview(env.decision['base_torques_nm'], env.decision['driver_steering_deg'])['action_native']
    preview[-1] *= np.pi / 180
    np.testing.assert_allclose(env.decision['forecast_plan_u_si'], np.repeat(preview[None], 25, axis=0))
    recorder.mark_interrupted('test_boundary')
    path = recorder.save(tmp_path / 'episode.npz')
    data = load_episode(path, allow_synthetic=True)
    np.testing.assert_array_equal(data['actor_request'], np.repeat(original[None], 25, axis=0))
    np.testing.assert_array_equal(data['intervened_request'], data['normalized_action'])
    assert set(data['intervention_mode']) == {mode}
    env.reset(seed=42)
    assert not env.history.ready
    np.testing.assert_array_equal(env._previous_residual(), np.zeros(5))
    env.close()


def test_partial_terminal_keeps_request_and_duration_without_inventing_sample(tmp_path):
    env = make_env()
    env.reset(seed=42)
    recorder = InterventionRecorder(synthetic=True)
    _, reward, done, truncated, info = intervention_step(env, np.ones(4)*.2, 'torque_only')
    recorder.append(info, reward, done, truncated)
    env.manager.next_interval = .007
    env.manager.next_status = 1
    _, reward, done, truncated, info = intervention_step(env, np.ones(4)*.3, 'torque_only')
    recorder.append(info, reward, done, truncated)
    data = load_episode(recorder.save(tmp_path / 'partial.npz'), allow_synthetic=True)
    assert len(data['u_si']) == 1
    assert len(data['actor_request']) == 1
    assert data['truncated'][-1]
    fragment = json.loads(str(data['terminal_fragment_json']))
    assert fragment['info']['transition_dt_s'] == pytest.approx(.007)
    assert fragment['info']['native_status'] == 1
    assert fragment['info']['intervention_mode'] == 'torque_only'
    assert fragment['info']['intervened_request'][-1] == 0
    assert fragment['info']['reward_terms']['failure'] == -25
    env.close()


def test_nonfinite_and_out_of_range_requests_are_rejected():
    with pytest.raises(ValueError):
        intervene([0, 0, np.nan, 0], 'zero_residual')
    with pytest.raises(ValueError):
        intervene([0, 0, 0, 2], 'zero_residual')
