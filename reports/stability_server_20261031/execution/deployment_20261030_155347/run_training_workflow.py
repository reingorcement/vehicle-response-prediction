"""Run the authorized SAC experiment and evaluation serially, without retries."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

DEPLOY = Path(__file__).resolve().parent
MANIFEST = json.loads((DEPLOY / "deployment.json").read_text(encoding="utf-8"))
ROOT = Path(MANIFEST["repository"])
RUNS = {key: ROOT / "runs" / name for key, name in MANIFEST["run_names"].items()}
CONFIG = Path(MANIFEST["config"])


def now():
    return datetime.now().astimezone().isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for attempt in range(50):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(.1)


def status(state, **fields):
    origin = fields.pop("supervisor_pid", None)
    if origin is not None:
        fields["launch_supervisor_pid"] = origin
    write(DEPLOY / "workflow_status.json", dict(status=state, checked_at=now(),
          supervisor_pid=os.getpid(), **fields))


def check_inputs():
    assert hashlib.sha256(CONFIG.read_bytes()).hexdigest() == MANIFEST["config_sha256"], "Configuration changed"
    assert hashlib.sha256(Path(MANIFEST["solver"]).read_bytes()).hexdigest() == MANIFEST["solver_sha256"], "Solver changed"
    for item in MANIFEST["original_files"].values():
        assert hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() == item["sha256"], "Original deployment input changed"


def completed(run, mode, episodes, expected_steps=None):
    summary = read(run / "summary.json")
    assert summary["status"] == "completed" and summary["mode"] == mode, summary
    assert summary["episodes"] == episodes and summary["completed_episodes"] == episodes, summary
    assert summary["native_closed"] and summary["predictor_unchanged"], summary
    assert summary["predictor_updates"] == 0, summary
    if expected_steps is not None:
        assert summary["total_steps"] == expected_steps, summary
    if mode != "train":
        assert summary["new_sac_updates"] == 0, summary
    return summary


def run_stage(stage, arguments):
    check_inputs()
    stdout = DEPLOY / (stage + ".stdout.log")
    stderr = DEPLOY / (stage + ".stderr.log")
    assert not stdout.exists() and not stderr.exists(), "Refusing to overwrite stage logs"
    command = [sys.executable, "-u", *arguments]
    with stdout.open("w", encoding="utf-8") as out, stderr.open("w", encoding="utf-8") as err:
        child = subprocess.Popen(command, cwd=ROOT, stdout=out, stderr=err,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
        launch = dict(stage=stage, pid=child.pid, supervisor_pid=os.getpid(), started_at=now(),
                      command=command, stdout=str(stdout), stderr=str(stderr))
        write(DEPLOY / (stage + ".launch.json"), launch)
        status("running", **launch)
        print(json.dumps(launch), flush=True)
        returncode = child.wait()
    if returncode:
        raise RuntimeError(f"{stage} exited with code {returncode}; see {stderr}")


def wait_existing_training():
    """Adopt only the recorded, still-running process; never relaunch training."""
    import ctypes as ct
    from ctypes import wintypes as wt
    check_inputs()
    launch = read(DEPLOY / "train.launch.json")
    assert launch["stage"] == "train" and str(RUNS["sac_predictive"]) in launch["command"]
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    kernel.OpenProcess.restype = wt.HANDLE
    kernel.GetProcessTimes.argtypes = [wt.HANDLE] + [ct.POINTER(wt.FILETIME)] * 4
    kernel.GetProcessTimes.restype = wt.BOOL
    kernel.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ct.POINTER(wt.DWORD)]
    kernel.QueryFullProcessImageNameW.restype = wt.BOOL
    kernel.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    kernel.WaitForSingleObject.restype = wt.DWORD
    kernel.GetExitCodeProcess.argtypes = [wt.HANDLE, ct.POINTER(wt.DWORD)]
    kernel.GetExitCodeProcess.restype = wt.BOOL
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    handle = kernel.OpenProcess(0x100000 | 0x1000, False, launch["pid"])
    if not handle:
        raise RuntimeError("Recorded training process is no longer available; will not restart it")
    try:
        times = [wt.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ct.byref(t) for t in times)):
            raise ct.WinError(ct.get_last_error())
        created = ((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime) / 1e7 - 11644473600
        assert abs(created - datetime.fromisoformat(launch["started_at"]).timestamp()) < 3, "PID was reused"
        name, size = ct.create_unicode_buffer(32768), wt.DWORD(32768)
        if not kernel.QueryFullProcessImageNameW(handle, 0, name, ct.byref(size)):
            raise ct.WinError(ct.get_last_error())
        assert Path(name.value).resolve() == Path(MANIFEST["python"]).resolve(), "Wrong process executable"
        status("running", **launch, adopted_at=now(), adopted_existing_training=True)
        result = kernel.WaitForSingleObject(handle, 0xFFFFFFFF)
        if result != 0:
            raise RuntimeError(f"Waiting for training failed: {result}")
        code = wt.DWORD()
        if not kernel.GetExitCodeProcess(handle, ct.byref(code)):
            raise ct.WinError(ct.get_last_error())
        if code.value:
            raise RuntimeError(f"Training exited with code {code.value}; original logs retained")
    finally:
        kernel.CloseHandle(handle)


def main():
    import msvcrt
    lock = (DEPLOY / "workflow.lock").open("a+b")
    if lock.tell() == 0:
        lock.write(b"0")
        lock.flush()
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    try:
        assert MANIFEST["session_concurrency_confirmation"] != "pending"
        assert Path(sys.executable).resolve() == Path(MANIFEST["python"]).resolve()
        completed(RUNS["native_check"], "baseline", 1, 80)
        if not (RUNS["baseline"] / "summary.json").is_file():
            import ctypes
            launch = read(DEPLOY / "baseline_retry01.launch.json")
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            kernel.OpenProcess.restype = ctypes.c_void_p
            kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            kernel.WaitForSingleObject.restype = ctypes.c_uint32
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            handle = kernel.OpenProcess(0x100000, False, launch["pid"])
            if not handle:
                raise RuntimeError("Baseline is not running and has no completed summary")
            try:
                status("waiting_for_baseline", baseline_pid=launch["pid"], baseline_run=str(RUNS["baseline"]))
                result = kernel.WaitForSingleObject(handle, 0xFFFFFFFF)
                if result != 0:
                    raise RuntimeError(f"Waiting for baseline failed: {result}")
            finally:
                kernel.CloseHandle(handle)
        completed(RUNS["baseline"], "baseline", 20, 20000)
        baseline = read(RUNS["baseline"] / "results.json")["aggregate"]
        assert baseline["failed_episodes"] == 0 and baseline["native_partial_episodes"] == 0, baseline
        assert baseline["intervention_steps"] == 0, baseline
        assert not RUNS["eval_predictive"].exists()
        if "--adopt-training" in sys.argv:
            wait_existing_training()
        else:
            assert not RUNS["sac_predictive"].exists()
            run_stage("train", ["scripts/train_stability.py", "--config", str(CONFIG), "--mode", "train",
                                "--run-dir", str(RUNS["sac_predictive"]), "--episodes", "1000"])
        trained = completed(RUNS["sac_predictive"], "train", 1000)
        assert trained["new_sac_updates"] > 0 and trained["inherited_sac_updates"] == 0
        checkpoint = RUNS["sac_predictive"] / "last.pt"
        assert checkpoint.is_file()
        checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        run_stage("evaluate", ["scripts/evaluate_stability.py", "--config", str(CONFIG),
                               "--checkpoint", str(checkpoint), "--run-dir", str(RUNS["eval_predictive"]),
                               "--episodes", "20"])
        evaluated = completed(RUNS["eval_predictive"], "evaluate", 20)
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == checkpoint_sha
        comparison = DEPLOY / "baseline_vs_predictive.json"
        run_stage("compare", ["scripts/evaluate_stability.py", "--compare-runs", str(RUNS["baseline"]),
                              str(RUNS["eval_predictive"]), "--output", str(comparison)])
        status("completed", training_run=str(RUNS["sac_predictive"]), evaluation_run=str(RUNS["eval_predictive"]),
               comparison=str(comparison), training_summary=trained, evaluation_summary=evaluated,
               checkpoint_sha256=checkpoint_sha)
    except BaseException as error:
        status("failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    # These log files are owned by the supervisor, not a short-lived PowerShell pipe.
    label = "supervisor_adopted" if "--adopt-training" in sys.argv else "supervisor"
    sys.stdout = (DEPLOY / (label + ".stdout.log")).open("x", encoding="utf-8", buffering=1)
    sys.stderr = (DEPLOY / (label + ".stderr.log")).open("x", encoding="utf-8", buffering=1)
    main()
