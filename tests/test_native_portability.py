import os
import base64
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from control_integration.native import ascii_directory, native_work_root, resolve_database


def test_server_overrides_replace_stale_solver_installation(tmp_path):
    source = tmp_path / "Run_all.par"
    source.write_text("PARSFILE\nEND\n", encoding="ascii")
    dll = tmp_path / "solver.dll"
    dll.write_bytes(b"not a real DLL; never loaded")
    (tmp_path / "uesimfile.sim").write_text(
        "INPUT Run_all.par\nDLLFILE missing/old.dll\nPROGDIR missing/program\n", encoding="ascii")
    result = resolve_database(tmp_path, solver_path=dll, program_directory=tmp_path)
    assert Path(result["solver"]) == dll
    assert Path(result["program_directory"]) == tmp_path
    with pytest.raises(FileNotFoundError):
        resolve_database(tmp_path)


def test_unicode_temp_fallback_is_explicit_and_ascii(tmp_path, monkeypatch):
    monkeypatch.setattr("control_integration.native.tempfile.gettempdir", lambda: str(tmp_path / "用户名"))
    monkeypatch.setenv("PUBLIC", str(tmp_path / "Public"))
    assert str(native_work_root()).isascii()
    with pytest.raises(ValueError, match="ASCII"):
        native_work_root(tmp_path / "显式中文工作目录")


@pytest.mark.skipif(os.name != "nt", reason="CarSim Windows directory junction")
def test_unicode_database_is_readable_via_separate_alias(tmp_path):
    database = tmp_path / "数据库"
    database.mkdir()
    (database / "source.par").write_text("unchanged", encoding="ascii")
    alias = ascii_directory(database, tmp_path / "aliases")
    assert str(alias).isascii()
    assert os.path.samefile(alias, database)
    assert (alias / "source.par").read_text(encoding="ascii") == "unchanged"
    assert ascii_directory(database, tmp_path / "aliases") == alias


def test_legacy_partial_terminal_keeps_only_complete_samples(tmp_path):
    from types import SimpleNamespace
    from control_integration.environment import PredictiveEnv
    from control_integration.episodes import EpisodeRecorder, load_episode
    from control_integration.smoke_env import SmokeEnv
    from control_integration.runtime import DEFAULT_PACKAGE
    from predictor import Predictor
    predictor = Predictor.load(DEFAULT_PACKAGE)
    base = SmokeEnv(predictor.model.norm.ymean.numpy())
    env = PredictiveEnv(base, predictor)
    env.reset()
    recorder = EpisodeRecorder(synthetic=True)
    _, reward, done, info = env.step(np.zeros(5))
    recorder.append(info, reward, done, False)
    original = base.step
    def partial(action):
        result = original(action)
        base.carsim_manager.t_current -= 0.01
        base.carsim_manager.last_status = 1
        return result
    base.step = partial
    _, reward, done, info = env.step(np.zeros(5))
    assert done and not info["valid_transition"] and not env.history.ready
    recorder.append(info, reward, done, False)
    output = tmp_path / "episode.npz"
    recorder.save(output)
    y, u = load_episode(output, allow_synthetic=True)
    assert len(u) == 1 and len(y) == 2
    with np.load(output) as archive:
        assert archive["truncated"][-1] and not archive["terminated"][-1]
    assert output.with_suffix(".terminal_fragment.json").is_file()


def test_legacy_preview_heading_uses_preview_reference():
    from types import SimpleNamespace
    from control_integration.runtime import connect_rl
    connect_rl()
    from pycarsimlib.envs.circular_test0 import CircularEnv
    env = CircularEnv.__new__(CircularEnv)
    env.preview_distance = 3
    env.reference_line = SimpleNamespace(total_length=100,
        find_nearest_point_by_s=lambda s: SimpleNamespace(x=3, y=0, heading=np.pi/2, ref_speed=30))
    observed = dict(XCG_TM=0, YCG_TM=0, Yaw=0, Vx=30, Vy=0)
    projection = SimpleNamespace(s=0, heading=0)
    # This method is pure geometry and does not construct a native solver.
    result = env.get_preview_point_state(observed, projection)
    assert result["preview_Yaw_error"] == pytest.approx(np.pi/2)


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell launcher")
@pytest.mark.parametrize("mode,entry", [("check", "train_stability.py"), ("train", "train_stability.py"),
                                      ("baseline", "evaluate_stability.py"), ("evaluate", "evaluate_stability.py")])
def test_powershell_dispatches_without_running_python(mode, entry):
    root = Path(__file__).resolve().parents[1]
    quote = lambda s: "'" + str(s).replace("'", "''") + "'"
    # Replace Conda with an argument-capturing function. No environment or run is created.
    command = ("function conda { $global:LASTEXITCODE=0; ConvertTo-Json -InputObject @($args) -Compress }; & "
               + quote(root / "scripts/run_stability.ps1") + " -Mode " + mode
               + " -Config " + quote(root / "configs/stability_server.yaml") + " -RunName dispatch_test")
    encoded = base64.b64encode(command.encode("utf-16le")).decode("ascii")
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                            capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    if b"PSSecurityException" in result.stderr:
        pytest.skip("Windows PowerShell script execution is disabled; use the Python entrypoints")
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    # Script path may contain Unicode; the basename itself is stable ASCII.
    args = json.loads(result.stdout.decode("utf-8", errors="replace"))
    assert any(str(arg).endswith(entry) for arg in args)
    assert args[args.index("--mode")+1] == mode
