"""Audit completed training/evaluation artifacts; never update or run a policy."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from control_integration.episodes import load_episode
from control_integration.runtime import sha256, verify_package, write_json


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_metrics(run):
    return [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]


def inspect_episode(run, metric):
    path = run / "episodes" / f"episode_{metric['episode']:06d}.npz"
    y, u = load_episode(path)
    with np.load(path, allow_pickle=False) as data:
        raw, errors, commands = data["raw_exports"], data["reference_error"], data["action_native"]
        names = {name: i for i, name in enumerate(data["raw_export_names"].tolist())}
        assert len(u) == metric["length"]
        assert np.isfinite(raw).all() and np.isfinite(errors).all()
        assert np.isfinite(commands).all() and np.isfinite(data["rewards"]).all()
        assert np.all(data["solver_substeps"] == 40)
        assert np.all(np.abs(commands[:, :4]) <= 280.00001)
        assert np.all(np.abs(commands[:, -1]) <= 81.00001)
        np.testing.assert_allclose(data["rewards"].sum(), metric["reward"], rtol=1e-6, atol=1e-6)
        assert bool(data["terminated"][-1]) == metric["terminated"]
        assert bool(data["truncated"][-1]) == metric["truncated"]
        final = raw[-1]
        # Respect the adapter's termination ordering. Stability flags were not logged.
        if final[names["Vx"]] / 3.6 < -2:
            reason = "reverse_speed_below_minus_2mps"
        elif abs(errors[-1, 0]) > 10:
            reason = "lateral_error_over_10m"
        elif data["native_status"][-1]:
            reason = "native_solver_termination"
        elif metric["truncated"]:
            reason = "time_limit"
        elif abs(final[names["Roll"]]) > 20:
            reason = "roll_or_unrecorded_stability_flag"
        else:
            reason = "unrecorded_stability_flag_or_other"
        stats = dict(episode=metric["episode"], steps=len(u), duration_s=len(u)*0.02,
            reward=metric["reward"], reference_speed_kph=float(data["reference_speed_kph"][0]),
            lateral_square_sum=float(np.square(errors[:, 0]).sum()),
            lateral_rmse_m=float(np.sqrt(np.square(errors[:, 0]).mean())),
            final_lateral_error_m=float(errors[-1, 0]),
            speed_absolute_error_sum=float(np.abs(errors[:, 2]).sum()),
            speed_mae_kph=float(np.abs(errors[:, 2]).mean()),
            mean_steering_deg=float(commands[:, -1].mean()),
            max_abs_steering_deg=float(np.abs(commands[:, -1]).max()),
            final_speed_kph=float(final[names["Vx"]]),
            native_nonzero_status_count=int(np.count_nonzero(data["native_status"])),
            terminal_reason=reason, full_horizon=bool(metric["truncated"]), path=str(path))
    return stats


def aggregate(rows):
    n = sum(r["steps"] for r in rows)
    return dict(episodes=len(rows), transitions=n, simulation_seconds=n*0.02,
        mean_reward=float(np.mean([r["reward"] for r in rows])),
        mean_duration_s=float(np.mean([r["duration_s"] for r in rows])),
        min_duration_s=min(r["duration_s"] for r in rows),
        max_duration_s=max(r["duration_s"] for r in rows),
        full_30s_episodes=sum(r["full_horizon"] for r in rows),
        lateral_rmse_pooled_m=float(np.sqrt(sum(r["lateral_square_sum"] for r in rows)/n)),
        speed_mae_pooled_kph=sum(r["speed_absolute_error_sum"] for r in rows)/n,
        max_abs_steering_deg=max(r["max_abs_steering_deg"] for r in rows),
        terminal_reasons=dict(Counter(r["terminal_reason"] for r in rows)),
        native_nonzero_status_count=sum(r["native_nonzero_status_count"] for r in rows))


def steering_geometry(source, reference):
    xy = np.loadtxt(reference, delimiter=",", skiprows=1)
    coefficients = np.linalg.lstsq(np.column_stack((2*xy[:, 0], 2*xy[:, 1], np.ones(len(xy)))),
        np.square(xy).sum(axis=1), rcond=None)[0]
    center = coefficients[:2]
    radius = float(np.sqrt(coefficients[2]+np.square(center).sum()))
    text = Path(source).read_text(encoding="utf-8", errors="replace")
    tables = re.findall(r"RACK_KIN_TABLE SPLINE\s*\n(.*?)ENDTABLE", text, re.S)
    assert len(tables) == 2
    arrays = [np.array([[float(v) for v in line.split(",")] for line in table.strip().splitlines()]) for table in tables]
    coefficient = re.search(r"SET_UNITS_TABLE_ROW RACK_TRAVEL_TABLE rev\s*\nRACK_TRAVEL_COEFFICIENT ([\d.]+)", text)
    rack_mm_per_rev = float(coefficient.group(1))
    wheelbase = float(re.search(r"^LX_AXLE ([\d.]+)", text, re.M).group(1))/1000
    def road_angles(sw_deg):
        rack_mm = sw_deg/360*rack_mm_per_rev
        return [float(np.interp(rack_mm, table[:, 0], table[:, 1])) for table in arrays]
    def approximate_radius(sw_deg):
        # Static bicycle approximation from mean front angle; not a dynamic feasibility proof.
        return wheelbase/np.tan(np.deg2rad(np.mean(road_angles(sw_deg))))
    low, high = 1., 200.
    for _ in range(60):
        middle = (low+high)/2
        if approximate_radius(middle) > radius:
            low = middle
        else:
            high = middle
    return dict(reference_circle_center_m=center.tolist(), reference_radius_m=radius,
        circle_fit_max_radial_residual_m=float(np.abs(np.linalg.norm(xy-center, axis=1)-radius).max()),
        rack_mm_per_steering_wheel_revolution=rack_mm_per_rev, wheelbase_m=wheelbase,
        road_wheel_angles_at_81deg=road_angles(81), static_radius_at_81deg_m=float(approximate_radius(81)),
        estimated_steering_for_reference_radius_deg=(low+high)/2,
        method="Linear interpolation of native rack tables, mean front steer angle, bicycle geometry",
        limitation="Estimate only; excludes compliance, tire slip, transient dynamics and differential torque yaw control")


def moving(values, window=50):
    return np.convolve(values, np.ones(window)/window, mode="valid")


def plots(output, train_metrics, training, evaluation, reference):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"})
    episode = np.array([r["episode"] for r in train_metrics])
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for ax, key, title, ylabel in ((axes[0, 0], "reward", "Training return", "Return per episode"),
                                  (axes[0, 1], "duration_s", "Episode duration", "Seconds")):
        values = np.array([r[key] for r in training])
        ax.plot(episode, values, color="#9eaab8", alpha=.55, linewidth=.6, label="Episode")
        ax.plot(episode[49:], moving(values), color="#087f8c", linewidth=2, label="50-episode mean")
        ax.set(title=title, ylabel=ylabel, xlabel="Training episode")
        ax.grid(alpha=.18)
        ax.legend(loc="upper right", fontsize=9)
    axes[0, 1].axhline(30, color="#c43c39", linestyle="--", label="30 s target")
    axes[0, 1].text(20, 28, "30 s horizon; none reached", color="#c43c39")
    ax = axes[1, 0]
    ax.scatter([r["reference_speed_kph"] for r in training[-100:]], [r["duration_s"] for r in training[-100:]],
               s=20, alpha=.45, color="#087f8c", label="Last 100 training episodes")
    ax.scatter([r["reference_speed_kph"] for r in evaluation], [r["duration_s"] for r in evaluation],
               marker="x", s=50, color="#d36d22", label="Final deterministic policy")
    ax.set(xlabel="Target speed (km/h)", ylabel="Seconds until termination", title="Performance across target speeds")
    ax.legend(fontsize=9); ax.grid(alpha=.18)
    ax = axes[1, 1]
    updated = [r for r in train_metrics if "critic1_loss" in r]
    x = [r["episode"] for r in updated][49:]
    for key, label, color in (("critic1_loss", "Critic 1", "#087f8c"), ("critic2_loss", "Critic 2", "#d36d22")):
        ax.semilogy(x, moving([r[key] for r in updated]), label=label, color=color)
    ax.set(xlabel="Training episode", ylabel="Loss, 50-episode mean", title="Small critic loss does not establish tracking success")
    ax.legend(); ax.grid(alpha=.18)
    fig.suptitle("SAC training audit | 1000 episodes | 0 episodes reached 30 s", fontsize=16)
    fig.savefig(output / "training_results.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    reference_xy = np.loadtxt(reference, delimiter=",", skiprows=1)
    axes[0, 0].plot(reference_xy[:, 0], reference_xy[:, 1], "k--", linewidth=2, label="Reference: R=30 m")
    unique = {r["reference_speed_kph"]: r for r in evaluation}
    norm = matplotlib.colors.Normalize(20, 60)
    cmap = plt.get_cmap("viridis")
    selected = {21., 30., 38., 55.} & unique.keys()
    for speed, row in sorted(unique.items()):
        with np.load(row["path"], allow_pickle=False) as data:
            names = {name: i for i, name in enumerate(data["raw_export_names"].tolist())}
            raw = data["raw_exports"]
            time = data["time"]-data["time"][0]
            color = cmap(norm(speed))
            axes[0, 0].plot(raw[:, names["XCG_TM"]], raw[:, names["YCG_TM"]], color=color, alpha=.85)
            axes[0, 0].scatter(raw[-1, names["XCG_TM"]], raw[-1, names["YCG_TM"]], marker="x", color=color)
            axes[0, 1].plot(time[1:], data["reference_error"][:, 0], color=color, alpha=.85)
            if speed in selected:
                axes[1, 0].plot(time, raw[:, names["Vx"]], color=color, label=f"Target {speed:g} km/h")
                axes[1, 0].hlines(speed, 0, time[-1], color=color, linestyle="--", alpha=.5)
                axes[1, 1].plot(time[:-1], data["action_native"][:, -1], color=color, label=f"Target {speed:g} km/h")
    axes[0, 0].set(xlim=(-2, 43), ylim=(-3, 32), xlabel="X (m)", ylabel="Y (m)", title="Actual trajectories; x marks termination")
    axes[0, 0].set_aspect("equal", adjustable="box"); axes[0, 0].legend(fontsize=9)
    axes[0, 1].axhline(10, color="#c43c39", linestyle="--", label="Termination threshold")
    axes[0, 1].set(xlabel="Time (s)", ylabel="Lateral error (m)", title="Every evaluation reached the 10 m limit")
    axes[0, 1].legend(fontsize=9)
    axes[1, 0].set(xlabel="Time (s)", ylabel="Vehicle speed (km/h)", title="Speed tracking: representative target speeds")
    axes[1, 0].legend(fontsize=9)
    axes[1, 1].axhline(81, color="#c43c39", linestyle="--", label="+81 deg command limit")
    axes[1, 1].set(xlabel="Time (s)", ylabel="Steering wheel command (deg)", title="Steering commands of the final policy")
    axes[1, 1].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=.18)
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=list(axes[0, :]), label="Target speed (km/h)", shrink=.85)
    fig.suptitle("Deterministic evaluation | 20 episodes, 15 unique target speeds | no parameter updates", fontsize=15)
    fig.savefig(output / "evaluation_results.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-launch", type=Path, default=Path("reports/latest_evaluation_launch.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    launch = read_json(args.evaluation_launch)
    run, parent, evaluation_run = map(Path, (launch["training_run"], launch["parent_training_run"], launch["evaluation_directory"]))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(launch["checkpoint"], map_location="cpu", weights_only=True)
    assert sha256(launch["checkpoint"]) == launch["checkpoint_sha256_before"]
    train_metrics, training = [], []
    for directory in (parent, run):
        rows = read_metrics(directory)
        train_metrics.extend(rows)
        training.extend(inspect_episode(directory, row) for row in rows)
    assert [r["episode"] for r in train_metrics] == list(range(1, 1001))
    assert sum(r["steps"] for r in training) == checkpoint["total_steps"] == train_metrics[-1]["total_steps"]
    assert checkpoint["episodes"] == 1000
    assert checkpoint["agent"]["updates"] == train_metrics[-1]["updates"]
    assert all(torch.isfinite(value).all() for name in ("actor", "q1", "q2", "target1", "target2") for value in checkpoint["agent"][name].values())
    evaluation_metrics = read_metrics(evaluation_run)
    evaluation = [inspect_episode(evaluation_run, row) for row in evaluation_metrics]
    assert len(evaluation) == launch["episodes"]
    assert all(r["updates"] == checkpoint["agent"]["updates"] for r in evaluation_metrics)
    assert sum(r["steps"] for r in evaluation) == evaluation_metrics[-1]["total_steps"]-checkpoint["total_steps"]
    summary, eval_summary = read_json(run/"summary.json"), read_json(evaluation_run/"summary.json")
    assert summary["status"] == eval_summary["status"] == "completed"
    assert summary["predictor_unchanged"] and eval_summary["predictor_unchanged"]
    config = read_json(run/"config.json")
    assert verify_package(config["package"]) == checkpoint["metadata"]["predictor_sha256"]
    source = read_json(run/"native/source.json")
    assert sha256(source["expanded_run_file"]) == source["source_sha256"]
    reference = Path(config["reference_csv"]) if config["reference_csv"] else Path(config["rl_root"])/"pycarsimlib/configs/scenario_datas/Circular_v0.csv"
    inventory = [read_json(p/"collected_data_summary.json") for p in (parent, run)]
    assert not any(r["rejected"] for r in inventory)
    assert sum(r["transitions"] for r in inventory) == checkpoint["total_steps"]
    assert all(ep["native_io_verified"] for report in inventory for ep in report["episodes"])
    report = dict(checked_at=datetime.now().astimezone().isoformat(),
        training_runs=[str(parent), str(run)], evaluation_run=str(evaluation_run),
        training_finished_at=datetime.fromtimestamp((run/"summary.json").stat().st_mtime).astimezone().isoformat(),
        checkpoint=launch["checkpoint"], checkpoint_sha256=sha256(launch["checkpoint"]),
        checkpoint_finite=True, checkpoint_unchanged_during_evaluation=True,
        sac_updates=checkpoint["agent"]["updates"], evaluation_sac_updates=0, predictor_updates=0,
        predictor_unchanged=True, original_carsim_parameters_unchanged=True,
        training=aggregate(training), first_100=aggregate(training[:100]), last_100=aggregate(training[-100:]),
        random_warmup=aggregate([s for s, m in zip(training, train_metrics) if m["updates"] == 0]),
        training_blocks=[dict(first_episode=i+1, last_episode=i+100, **aggregate(training[i:i+100])) for i in range(0,1000,100)],
        evaluation=aggregate(evaluation), evaluation_seed=launch["seed"],
        evaluation_unique_target_speeds_kph=sorted({r["reference_speed_kph"] for r in evaluation}),
        evaluation_scope="Single radius-30m reference, fixed 30 km/h initial speed; repeated target speeds yield identical deterministic episodes",
        evaluation_by_target_speed=[dict(target_kph=s, **aggregate([r for r in evaluation if r["reference_speed_kph"]==s])) for s in sorted({r["reference_speed_kph"] for r in evaluation})],
        data_inventory=dict(real_training_episodes=sum(r["real_episodes"] for r in inventory),
            rejected_episodes=0, native_io_verified=True,
            overlapping_predictor_windows=sum(r["predictor_windows_stride1"] for r in inventory),
            commands_outside_81deg=sum(r["commands_outside_parent_steering_81deg"] for r in inventory)),
        geometry_estimate=steering_geometry(source["expanded_run_file"], reference),
        evaluation_episodes=evaluation,
        verdict="Training completed; final policy does not achieve sustained tracking. All training and evaluation episodes terminated before the 30-second horizon.")
    write_json(output/"results.json", report)
    plots(output, train_metrics, training, evaluation, reference)
    print(json.dumps({k: report[k] for k in ("training_finished_at", "sac_updates", "training", "first_100", "last_100", "evaluation", "data_inventory", "geometry_estimate")}, indent=2))


if __name__ == "__main__":
    main()
