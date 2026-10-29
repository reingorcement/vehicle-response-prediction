import json
from pathlib import Path
import numpy as np
import pytest

from control_integration.native import resolve_database
from control_integration.data_report import summarize
from control_integration.episodes import EpisodeRecorder
from control_integration.signals import ACTION_ORDER, observed_to_si, command_to_si


def test_frozen_stage_limits_actual_command_to_81_degrees():
    from types import SimpleNamespace
    from control_integration.carsim import configure_steering_limit
    from control_integration.signals import ActionMap
    from control_integration.train import parser
    ranges = {key: (-280, 280) for key in ACTION_ORDER}
    ranges[ACTION_ORDER[-1]] = (-539.066, 539.066)
    env = SimpleNamespace(action_range=ranges)
    configure_steering_limit(env, parser().parse_args([]).steering_limit_deg)
    mapper = ActionMap(env.action_range)
    for sign in (-1, 1):
        command = mapper.command(np.full(5, sign))
        assert command["IMP_STEER_SW"] == sign*81
        assert command[ACTION_ORDER[0]] == sign*280
        assert command_to_si(command)[-1] == pytest.approx(np.deg2rad(sign*81))
    with pytest.raises(ValueError, match="81"):
        configure_steering_limit(env, 82)
    assert env.action_range["IMP_STEER_SW"] == (-81, 81)


def test_native_database_macros_resolve_without_mutation(tmp_path):
    source = tmp_path / "Run_all.par"
    source.write_text("PARSFILE\n\n! an expanded source\n", encoding="utf-8")
    dll = tmp_path / "carsim_64.dll"
    dll.write_bytes(b"not-loaded-in-this-test")
    sim = tmp_path / "uesimfile.sim"
    sim.write_text("SIMFILE\nSET_MACRO $(DB)$ " + str(tmp_path) + "\n"
                   "SET_MACRO $(PARS)$ $(DB)$/Run_all.par\nINPUT $(PARS)$\n"
                   "DLLFILE carsim_64.dll\nPROGDIR .\nEND\n", encoding="utf-8")
    before = {p: p.read_bytes() for p in (source, dll, sim)}
    result = resolve_database(tmp_path)
    assert Path(result["expanded_run_file"]) == source
    assert Path(result["solver"]) == dll
    assert before == {p: p.read_bytes() for p in before}


def make_real_episode(path, steps=46):
    names = ["Throttle", "XCG_TM", "YCG_TM", "Yaw", "Pitch", "Roll", "Vx", "Vy", "Beta",
             "Ax", "Ay", "Steer_SW", "AVz", "AVy_L1", "AVy_R1", "AVy_L2", "AVy_R2"]
    recorder = EpisodeRecorder(synthetic=False)
    command = dict(zip(ACTION_ORDER, [10, 20, 30, 40, 50]))
    for i in range(steps):
        raw = np.array([10, i*.1, 0, 1, 0, 0, 30, 1, 2, .1, .2, 3, 4, 50, 50, 50, 50], dtype=np.float64)
        nxt = raw.copy()
        nxt[1] += .1
        y = observed_to_si(dict(zip(names, raw)), acceleration_g=1.0)
        ny = observed_to_si(dict(zip(names, nxt)), acceleration_g=1.0)
        info = dict(y_si=y, u_si=command_to_si(command), next_y_si=ny, time=.02*(i+1),
                    raw_export_t=raw, raw_export_next=nxt, raw_export_names=names,
                    action_native=np.array(list(command.values())), normalized_action=np.zeros(5),
                    native_status=0, solver_substeps=40)
        recorder.append(info, .5, False, i == steps-1)
    recorder.save(path)


def test_native_archive_and_inventory_are_training_free(tmp_path):
    path = tmp_path / "episode.npz"
    make_real_episode(path)
    with np.load(path) as data:
        assert data["raw_exports"].dtype == np.float64
        assert data["raw_exports"].shape == (47, 17)
        assert data["action_native"].shape == (46, 5)
    result = summarize(tmp_path)
    assert result["real_episodes"] == 1 and result["transitions"] == 46
    assert result["predictor_windows_stride1"] == 2
    assert result["episodes"][0]["native_io_verified"]
    assert result["predictor_updates"] == 0 and not result["predictor_update_authorized"]
    assert not result["rejected"]


def test_inventory_rejects_native_to_si_mismatch(tmp_path):
    path = tmp_path / "episode.npz"
    make_real_episode(path)
    with np.load(path) as source:
        data = {key: source[key].copy() for key in source.files}
    data["raw_exports"][4, 6] += 1
    np.savez_compressed(path, **data)
    result = summarize(tmp_path)
    assert result["rejected"] and result["real_episodes"] == 0


def test_inventory_does_not_mix_synthetic_into_real_coverage(tmp_path):
    path = tmp_path / "episode.npz"
    make_real_episode(path)
    with np.load(path) as source:
        data = {key: source[key].copy() for key in source.files}
    data["synthetic"] = np.array(True)
    np.savez_compressed(path, **data)
    result = summarize(tmp_path)
    assert result["synthetic_episodes"] == 1 and result["real_episodes"] == 0
    assert result["predictor_windows_stride1"] == 0 and result["transitions"] == 0
