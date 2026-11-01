"""Serial, immutable-checkpoint CarSim pressure evaluation; never trains or retries."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import Counter
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

DEP = Path(__file__).resolve().parent
ROOT = DEP.parents[1]
sys.path.insert(0, str(ROOT))


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    for i in range(50):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if i == 49:
                raise
            time.sleep(.1)


def prepare():
    import yaml
    import torch
    from stability_control.config import load_config
    from stability_control.environment import observation_contract
    from stability_control.runner import assert_compatible, implementation_hashes, content_manifest
    old = read(ROOT / "artifacts_local/deployment_20261030_155347/deployment.json")
    checkpoint = ROOT / "runs" / old["run_names"]["sac_predictive"] / "last.pt"
    cp_sha = sha(checkpoint)
    assert cp_sha == read(ROOT / "artifacts_local/deployment_20261030_155347/workflow_status.json")["checkpoint_sha256"]
    base = load_config(ROOT / "configs/stability_server.yaml")
    assert base["vehicle"]["mu"] == .9
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["completed_episodes"] == 1000 and saved["episode_boundary"]
    assert implementation_hashes(base["runtime"]["rl_root"]) == saved["metadata"]["source_hashes"]
    assert content_manifest(base["runtime"]["predictor_package"]) == saved["metadata"]["predictor_package"]
    cases = [("anchor_v30_a35_f03", "anchor", 30, 35, .3, "sine")]
    cases += [(f"speed_v{v}_a35_f03", "speed", v, 35, .3, "sine") for v in (40,50,60,70,80)]
    cases += [(f"amplitude_v60_a{a}_f03", "amplitude", 60, a, .3, "sine") for a in (50,65)]
    cases += [(f"frequency_v60_a50_f0{int(f*10)}", "frequency", 60, 50, f, "sine") for f in (.5,.7)]
    cases += [(f"recovery_v{v}_a50_f05", "recovery", v, 50, .5, "double_sine") for v in (50,60)]
    cfgdir = DEP / "configs"
    cfgdir.mkdir(exist_ok=False)
    manifest = dict(schema="pressure_eval_v1", created_at=now(), repository=str(ROOT), python=sys.executable,
        commit=old["commit"], checkpoint=str(checkpoint), checkpoint_sha256=cp_sha,
        base_config=str(ROOT / "configs/stability_server.yaml"), base_config_sha256=sha(ROOT / "configs/stability_server.yaml"),
        source_deployment=str(ROOT / "artifacts_local/deployment_20261030_155347"),
        solver=old["solver"], solver_sha256=old["solver_sha256"], friction_mu=.9, episodes_per_mode=1,
        predictor_package=base["runtime"]["predictor_package"], predictor_files=saved["metadata"]["predictor_package"]["files"],
        invariants="No training, fixed mu=0.9, no source/reward/controller/action/termination changes; one 2024.1 solver; preserve all results.",
        cases=[])
    for label, group, speed, angle, frequency, kind in cases:
        cfg = copy.deepcopy(base)
        cfg["control"]["initial_speed_kph"] = float(speed)
        cfg["scenario"].update(target_speed_kph=float(speed), steering_amplitude_deg=float(angle), frequency_hz=frequency, kind=kind)
        cfg["training"]["episodes"] = 1
        path = cfgdir / (label + ".yaml")
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        actual = load_config(path)
        assert actual == cfg
        assert observation_contract(cfg) == saved["metadata"]["environment"]["observation"]
        expected = copy.deepcopy(saved["metadata"])
        expected["task"] = {k:copy.deepcopy(v) for k,v in cfg.items() if k not in ("runtime","training")}
        overrides = assert_compatible(saved["metadata"], expected, resume=False)
        assert "vehicle.mu" not in overrides
        runs = {mode:str(ROOT / "runs" / f"pressure_20261031_180025_{label}_{mode}") for mode in ("baseline","evaluate")}
        assert not any(Path(r).exists() for r in runs.values())
        manifest["cases"].append(dict(id=label, group=group, speed_kph=speed, steering_deg=angle, frequency_hz=frequency,
            kind=kind, config=str(path), config_sha256=sha(path), runs=runs, evaluation_overrides=overrides))
    write(DEP / "manifest.json", manifest)
    write(DEP / "preflight.json", dict(status="passed", checked_at=now(), cases=len(cases), checkpoint_sha256=cp_sha,
        implementation_unchanged=True, predictor_package_unchanged=True, all_configurations_compatible=True, mu=.9))
    print(json.dumps(dict(status="prepared", manifest=str(DEP / "manifest.json"), cases=len(cases))))


def check_inputs(m, case):
    assert sha(m["checkpoint"]) == m["checkpoint_sha256"], "Checkpoint changed"
    assert sha(m["base_config"]) == m["base_config_sha256"], "Original configuration changed"
    assert sha(m["solver"]) == m["solver_sha256"], "Solver changed"
    assert sha(case["config"]) == case["config_sha256"], "Case configuration changed"
    from stability_control.config import load_config
    cfg = load_config(case["config"])
    assert cfg["vehicle"]["mu"] == .9 and cfg["runtime"]["product_version"] == "2024.1"
    assert Path(cfg["runtime"]["solver_path"]).resolve() == Path(m["solver"]).resolve()


def status(state, **fields):
    write(DEP / "workflow_status.json", dict(status=state, checked_at=now(), supervisor_pid=os.getpid(), **fields))


def run_stage(m, case, mode, completed_pairs):
    check_inputs(m, case)
    run = Path(case["runs"][mode])
    assert not run.exists(), f"Refusing existing run: {run}"
    label = case["id"] + "_" + mode
    outpath, errpath = DEP / (label + ".stdout.log"), DEP / (label + ".stderr.log")
    cmd = [sys.executable, "-u", "scripts/evaluate_stability.py", "--config", case["config"],
           "--mode", mode, "--run-dir", str(run), "--episodes", "1"]
    if mode == "evaluate":
        cmd += ["--checkpoint", m["checkpoint"]]
    with outpath.open("x", encoding="utf-8") as out, errpath.open("x", encoding="utf-8") as err:
        child = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
        launch = dict(case=case["id"], stage=mode, pid=child.pid, started_at=now(), command=cmd,
                      run_dir=str(run), stdout=str(outpath), stderr=str(errpath))
        write(DEP / (label + ".launch.json"), dict(launch, supervisor_pid=os.getpid()))
        status("running", **launch, completed_pairs=completed_pairs, planned_pairs=len(m["cases"]))
        print(json.dumps(launch), flush=True)
        while child.poll() is None:
            time.sleep(10)
            status("running", **launch, completed_pairs=completed_pairs, planned_pairs=len(m["cases"]))
        if child.returncode:
            raise RuntimeError(f"{label} exit={child.returncode}; preserved logs: {errpath}")
    check_inputs(m, case)
    summary = read(run / "summary.json")
    assert summary["status"] == "completed" and summary["completed_episodes"] == 1 and summary["native_closed"], summary
    assert summary["new_sac_updates"] == 0 and summary["predictor_updates"] == 0 and summary["predictor_unchanged"]
    assert not (run / "failure.json").exists()
    if mode == "evaluate":
        evaluation = read(run / "evaluation.json")
        assert "vehicle.mu" not in evaluation["evaluation_overrides"]
    native = read(run / "native/source.json")
    assert native["mu"] == .9 and native["solver_sha256"] == m["solver_sha256"]
    import numpy as np
    for file in (run / "episodes").glob("episode_*.npz"):
        with np.load(file, allow_pickle=False) as d:
            assert not d["synthetic"].item()
            assert np.isfinite(d["raw_exports"]).all() and np.isfinite(d["action_native"]).all()
            if len(d["action_native"]):
                assert np.max(np.abs(d["action_native"][:,:4])) <= 280.000001
                assert np.max(np.abs(d["action_native"][:,4])) <= 81.000001
                assert np.max(np.abs(d["executed_residual"][:,:4].sum(axis=1))) < 1e-8
                assert np.allclose(np.diff(d["time"]), .02, atol=1e-7)
    write(DEP / (label + ".validation.json"), dict(checked_at=now(), summary=summary, checkpoint_unchanged=True,
        predictor_unchanged=True, friction_mu=.9, finite_raw_io=True, actuator_constraints_pass=True))
    return read(run / "results.json")


def main():
    import msvcrt
    lock = (DEP / "workflow.lock").open("a+b")
    if lock.tell() == 0:
        lock.write(b"0"); lock.flush()
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    m = read(DEP / "manifest.json")
    pairs, skipped, blocked_groups, bad_speeds = [], [], set(), set()
    try:
        from stability_control.reporting import compare_runs
        for case in m["cases"]:
            if (DEP / "STOP").exists():
                status("stopped_at_pair_boundary", completed_pairs=len(pairs), skipped=skipped)
                return
            if case["group"] in blocked_groups or (case["group"] not in ("anchor","speed") and any(case["speed_kph"] >= v for v in bad_speeds)):
                skipped.append(dict(case=case["id"], reason="No escalation after a physical failure in this sweep family or base speed"))
                continue
            baseline = run_stage(m, case, "baseline", len(pairs))
            policy = run_stage(m, case, "evaluate", len(pairs))
            comparison = compare_runs(case["runs"]["baseline"], case["runs"]["evaluate"])
            write(DEP / (case["id"] + ".comparison.json"), comparison)
            pair = dict(case=case, baseline=baseline["aggregate"], policy=policy["aggregate"],
                baseline_termination=[x["terminal_reason"] for x in baseline["episodes"]],
                policy_termination=[x["terminal_reason"] for x in policy["episodes"]],
                comparison_file=str(DEP / (case["id"] + ".comparison.json")))
            pairs.append(pair)
            failed = baseline["aggregate"]["failed_episodes"] or policy["aggregate"]["failed_episodes"]
            if failed:
                blocked_groups.add(case["group"])
                if case["group"] in ("anchor","speed"):
                    bad_speeds.add(case["speed_kph"])
            write(DEP / "sweep_results.json", dict(status="running", checked_at=now(), mu=.9, pairs=pairs, skipped=skipped))
            print(json.dumps(dict(pair_completed=case["id"], completed_pairs=len(pairs), physical_failure=bool(failed))), flush=True)
            if failed and case["group"] == "anchor":
                raise RuntimeError("Original mild anchor unexpectedly failed; retain diagnostics and stop escalation")
        assert sha(m["checkpoint"]) == m["checkpoint_sha256"]
        assert all(sha(Path(m["predictor_package"]) / k) == v for k,v in m["predictor_files"].items())
        final = dict(status="screen_completed", checked_at=now(), mu=.9, pairs=pairs, skipped=skipped,
                     checkpoint_sha256=m["checkpoint_sha256"], checkpoint_unchanged=True, predictor_unchanged=True,
                     all_network_updates_zero=True, next_step="Review physical metrics and refine only indicated critical intervals, still at mu=0.9.")
        write(DEP / "sweep_results.json", final)
        status("screen_completed", completed_pairs=len(pairs), planned_pairs=len(m["cases"]), skipped=skipped,
               results=str(DEP / "sweep_results.json"), checkpoint_unchanged=True, predictor_unchanged=True)
    except BaseException as exc:
        status("failed", error=repr(exc), traceback=traceback.format_exc(), completed_pairs=len(pairs), skipped=skipped)
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        prepare()
    else:
        sys.stdout = (DEP / "supervisor.stdout.log").open("x", encoding="utf-8", buffering=1)
        sys.stderr = (DEP / "supervisor.stderr.log").open("x", encoding="utf-8", buffering=1)
        main()
