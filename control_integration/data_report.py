"""Inventory recorded episodes without updating any model or choosing a training split."""
import argparse
from pathlib import Path
import numpy as np
from .episodes import load_episode
from .runtime import sha256, write_json
from .signals import ACTION_ORDER, STATE_ORDER, observed_to_si


def summarize(directory):
    paths = sorted(Path(directory).resolve().glob("*.npz"))
    report = dict(predictor_update_authorized=False, predictor_updates=0,
                  note="Data inventory only. No count threshold automatically authorizes predictor training.",
                  real_episodes=0, synthetic_episodes=0, transitions=0,
                  predictor_windows_stride1=0, continuous_seconds=0.0, episodes=[], rejected=[])
    states, actions, changes = [], [], []
    for path in paths:
        try:
            y, u = load_episode(path, allow_synthetic=True)
            with np.load(path, allow_pickle=False) as data:
                synthetic = bool(data["synthetic"])
                record = dict(path=str(path), sha256=sha256(path), transitions=len(u), synthetic=synthetic,
                              terminated=bool(data["terminated"][-1]), truncated=bool(data["truncated"][-1]),
                              predictor_windows_stride1=max(0, len(u)-44), native_io_verified=False)
                if synthetic:
                    report["synthetic_episodes"] += 1
                    report["episodes"].append(record)
                    continue  # Never mix test fixtures into real-data coverage statistics.
                required = ("raw_exports", "raw_export_names", "raw_export_units", "action_native",
                            "normalized_action", "native_status", "solver_substeps")
                if all(key in data for key in required):
                    names = data["raw_export_names"].tolist()
                    raw = data["raw_exports"]
                    if raw.shape != (len(y), len(names)) or not np.isfinite(raw).all():
                        raise ValueError("Invalid raw export shape/finiteness")
                    si = np.stack([observed_to_si(dict(zip(names, row)), acceleration_g=1.0) for row in raw])
                    np.testing.assert_allclose(si, y, rtol=2e-6, atol=2e-6)
                    native = data["action_native"].astype(np.float64, copy=True)
                    if native.shape != u.shape or not np.isfinite(native).all():
                        raise ValueError("Invalid native command shape/finiteness")
                    native[:, -1] *= np.pi/180
                    np.testing.assert_allclose(native, u, rtol=2e-6, atol=2e-6)
                    if not np.all(data["solver_substeps"] == 40):
                        raise ValueError("Recorded interval did not have 40 native solver steps")
                    if data["native_status"][:-1].any():
                        raise ValueError("Episode continued after native termination")
                    record.update(native_io_verified=True, max_raw_to_si_difference=float(np.abs(si-y).max()))
                report["real_episodes"] += 1
                report["transitions"] += len(u)
                report["predictor_windows_stride1"] += record["predictor_windows_stride1"]
                report["episodes"].append(record)
                states.append(y)
                actions.append(u)
                if len(u) > 1:
                    changes.append(np.abs(np.diff(u, axis=0)))
        except (ValueError, KeyError, AssertionError) as error:
            report["rejected"].append(dict(path=str(path), reason=str(error)))
    report["continuous_seconds"] = report["transitions"] * 0.02
    if states:
        y, u = np.concatenate(states), np.concatenate(actions)
        report["state_ranges_si"] = dict(zip(STATE_ORDER, np.stack([y.min(0), y.max(0)], axis=1).tolist()))
        report["action_ranges_si"] = dict(zip(ACTION_ORDER, np.stack([u.min(0), u.max(0)], axis=1).tolist()))
        report["max_abs_steering_deg"] = float(np.rad2deg(np.abs(u[:, -1]).max()))
        report["commands_outside_parent_steering_81deg"] = int((np.abs(u[:, -1]) > np.deg2rad(81)).sum())
    if changes:
        maxima = np.concatenate(changes).max(0)
        report["max_action_change_per_20ms_si"] = dict(zip(ACTION_ORDER, maxima.tolist()))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = summarize(args.data_dir)
    if args.output:
        write_json(args.output, report)
    import json
    print(json.dumps({k: v for k, v in report.items() if k not in ("episodes", "state_ranges_si", "action_ranges_si")},
                     indent=2, ensure_ascii=False))
    if report["rejected"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
