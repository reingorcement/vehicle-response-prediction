"""Physical stability metrics from measured CarSim responses, with paired evaluation."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .recording import load_episode


def _rms(values):
    return float(np.sqrt(np.mean(np.square(values)))) if np.size(values) else None


def _peak(values):
    return float(np.max(np.abs(values))) if np.size(values) else None


def episode_metrics(data, cfg):
    """Use y[t+1] versus the reference applied during [t,t+1]."""
    count = len(data["u_si"])
    response = data["y_si"][1:]
    beta = np.rad2deg(response[:, 2])
    residual = data["executed_residual"]
    proposed = data["proposed_residual"]
    action = data["action_native"]
    fragment = json.loads(str(data["terminal_fragment_json"]))
    reason = str(data["termination_reason"][-1]) if count else "empty_episode"
    if fragment is not None:
        reason = fragment["info"].get("termination_reason", "native_partial_termination")
    result = dict(steps=count, duration_s=count*float(data["control_dt_s"]),
        reward_sum=float(np.sum(data["rewards"])), terminal_reason=reason,
        failed=bool(fragment is not None or (count and data["terminated"][-1])),
        native_partial_termination=fragment is not None,
        yaw_tracking_rms_rad_s=_rms(response[:, 5]-data["yaw_rate_reference_rad_s"]),
        beta_peak_deg=_peak(beta),
        beta_risk_steps=int(np.sum(np.abs(beta) > cfg["reward"]["beta_scale_deg"])),
        beta_limit_exceed_steps=int(np.sum(np.abs(beta) > cfg["termination"]["beta_limit_deg"])),
        speed_error_rms_mps=_rms(response[:, 0]-data["target_speed_mps"]),
        speed_error_rms_kph=_rms((response[:, 0]-data["target_speed_mps"])*3.6),
        sum_delta_torque_rms_nm=_rms(data["sum_delta_torque_nm"]),
        sum_delta_torque_peak_nm=_peak(data["sum_delta_torque_nm"]),
        residual_torque_rms_nm=_rms(residual[:, :4]),
        steering_correction_rms_deg=_rms(residual[:, 4]),
        steering_correction_peak_deg=_peak(residual[:, 4]),
        intervention_steps=int(np.sum(np.any(np.abs(residual) > 1e-8, axis=1))),
        torque_constrained_steps=int(np.sum(np.any(np.abs(proposed[:, :4]-residual[:, :4]) > 1e-8, axis=1))),
        steering_constrained_steps=int(np.sum(np.abs(proposed[:, 4]-residual[:, 4]) > 1e-8)),
        final_torque_limit_steps=int(np.sum(np.any(np.abs(action[:, :4]) >= cfg["vehicle"]["torque_limit_nm"]-1e-8, axis=1))),
        final_steering_limit_steps=int(np.sum(np.abs(action[:, 4]) >= cfg["vehicle"]["steering_limit_deg"]-1e-8)),
        prediction_ready_steps=int(np.sum(data["prediction_ready"])))
    return result


def aggregate_metrics(episodes):
    steps = sum(row["steps"] for row in episodes)
    failures = Counter(row["terminal_reason"] for row in episodes if row["failed"])
    result = dict(episodes=len(episodes), full_steps=steps,
        duration_s=sum(row["duration_s"] for row in episodes),
        failed_episodes=sum(row["failed"] for row in episodes), failure_reasons=dict(failures),
        native_partial_episodes=sum(row["native_partial_termination"] for row in episodes),
        reward_sum=sum(row["reward_sum"] for row in episodes))
    if not episodes:
        return result
    for key in episodes[0]:
        if "_rms_" in key:
            result[key] = (float(np.sqrt(sum(row["steps"]*row[key]**2 for row in episodes if row["steps"])/steps))
                           if steps else None)
        elif "_peak_" in key:
            observed = [row[key] for row in episodes if row[key] is not None]
            result[key] = max(observed) if observed else None
        elif key.endswith("_steps") and key != "steps":
            total = sum(row[key] for row in episodes)
            result[key] = total
            result[key.removesuffix("_steps")+"_fraction"] = total/steps if steps else None
    return result


def summarize_run(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    cfg = manifest["config"]
    rows = []
    for path in sorted((directory / "episodes").glob("episode_*.npz")):
        if path.stem.endswith("_interrupted"):
            continue
        row = episode_metrics(load_episode(path, allow_empty=True), cfg)
        row["file"] = path.name
        rows.append(row)
    return dict(schema="stability_report_v1", mode=manifest["mode"],
        observation_mode=cfg["observation"]["mode"],
        beta_risk_threshold_deg=cfg["reward"]["beta_scale_deg"],
        beta_failure_threshold_deg=cfg["termination"]["beta_limit_deg"],
        aggregate=aggregate_metrics(rows), episodes=rows,
        interrupted_diagnostics=[p.name for p in sorted((directory / "episodes").glob("*_interrupted.npz"))])


def compare_runs(first, second):
    """Only compare closed evaluation/baseline runs with identical scenario seeds."""
    paths = [Path(first), Path(second)]
    manifests = [json.loads((p / "config.json").read_text(encoding="utf-8")) for p in paths]
    summaries = [json.loads((p / "summary.json").read_text(encoding="utf-8")) for p in paths]
    for manifest, summary in zip(manifests, summaries):
        if manifest["mode"] not in ("evaluate", "baseline") or summary["new_sac_updates"] != 0:
            raise ValueError("Paired comparison requires evaluation/baseline runs without learning")
        if summary["status"] != "completed" or not summary["native_closed"]:
            raise ValueError("Paired comparison requires complete, successfully closed runs")
    identities = [{key: value for key, value in m["config"].items()
                   if key not in ("runtime", "training", "observation")} for m in manifests]
    if identities[0] != identities[1]:
        raise ValueError("Paired runs differ in vehicle, controller, reward or scenario configuration")
    integrations = [json.loads((p / "integration.json").read_text(encoding="utf-8")) for p in paths]
    for key in ("native", "source_hashes", "predictor_package"):
        if integrations[0][key] != integrations[1][key]:
            raise ValueError(f"Paired runs differ in {key}")
    metrics = [[json.loads(line) for line in (p / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line]
               for p in paths]
    seeds = [[row["scenario_seed"] for row in rows] for rows in metrics]
    if not seeds[0] or seeds[0] != seeds[1]:
        raise ValueError("Paired runs must contain the same nonempty scenario-seed sequence")
    reports = [summarize_run(p) for p in paths]
    if any(len(report["episodes"]) != len(seeds[0]) for report in reports):
        raise ValueError("Recorded episodes do not match the paired scenario schedule")
    selected = ("yaw_tracking_rms_rad_s", "beta_peak_deg", "speed_error_rms_mps",
                "sum_delta_torque_peak_nm", "steering_correction_rms_deg", "failed_episodes")
    differences = {key: reports[1]["aggregate"][key]-reports[0]["aggregate"][key]
                   for key in selected if all(report["aggregate"].get(key) is not None for report in reports)}
    return dict(schema="stability_comparison_v1", first=str(paths[0].resolve()), second=str(paths[1].resolve()),
        paired_scenario_seeds=seeds[0], first_report=reports[0], second_report=reports[1],
        second_minus_first=differences,
        interpretation="Metrics use complete measured 20 ms transitions; shorter failed episodes must be judged with failure counts.")
