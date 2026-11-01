"""Read completed pairs only; compare shared durations and recovery without updating models."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import numpy as np

DEP = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rms(a):
    return float(np.sqrt(np.mean(np.square(a)))) if len(a) else None


def load(run):
    with np.load(Path(run) / "episodes/episode_000001.npz", allow_pickle=False) as d:
        return {k:d[k].copy() for k in ("time", "y_si", "yaw_rate_reference_rad_s", "target_speed_mps",
                                       "executed_residual", "action_native")}


def shared_metrics(d, count):
    y = d["y_si"][1:count+1]
    return dict(duration_s=count*.02, yaw_rms_rad_s=rms(y[:,5]-d["yaw_rate_reference_rad_s"][:count]),
                beta_peak_deg=float(np.max(np.abs(np.rad2deg(y[:,2])))) if count else None,
                speed_rms_kph=rms((y[:,0]-d["target_speed_mps"][:count])*3.6),
                min_speed_kph=float(np.min(y[:,0])*3.6) if count else None,
                max_speed_kph=float(np.max(y[:,0])*3.6) if count else None)


def recovery(d, end):
    t, y = d["time"][1:], d["y_si"][1:]
    result = {}
    for delay in (.5,1.,1.75,2.):
        indices = np.where(t >= end+delay-1e-7)[0]
        if indices.size:
            i = int(indices[0])
            result[str(delay)] = dict(time_s=float(t[i]), yaw_rate_rad_s=float(y[i,5]), beta_deg=float(np.rad2deg(y[i,2])))
    return result


def main():
    sweep = read(DEP / "sweep_results.json")
    rows = []
    for pair in sweep["pairs"]:
        case = pair["case"]
        b, p = pair["baseline"], pair["policy"]
        raw_b, raw_p = load(case["runs"]["baseline"]), load(case["runs"]["evaluate"])
        count = min(len(raw_b["action_native"]), len(raw_p["action_native"]))
        row = dict(case=case["id"], group=case["group"], speed_kph=case["speed_kph"], steering_deg=case["steering_deg"],
            frequency_hz=case["frequency_hz"], kind=case["kind"], baseline=b, policy=p,
            baseline_termination=pair["baseline_termination"], policy_termination=pair["policy_termination"],
            common_interval_baseline=shared_metrics(raw_b,count), common_interval_policy=shared_metrics(raw_p,count),
            yaw_rms_change_percent=100*(p["yaw_tracking_rms_rad_s"]/b["yaw_tracking_rms_rad_s"]-1) if b["yaw_tracking_rms_rad_s"] else None,
            comparable_full_duration=(b["duration_s"]==p["duration_s"] and not b["failed_episodes"] and not p["failed_episodes"]))
        if case["kind"] == "double_sine":
            cfg=read(Path(case["runs"]["baseline"]) / "config.json")["config"]
            end=cfg["scenario"]["start_s"]+2/case["frequency_hz"]
            row["steering_ends_at_s"]=end
            row["recovery_baseline"]=recovery(raw_b,end)
            row["recovery_policy"]=recovery(raw_p,end)
        rows.append(row)
    report=dict(checked_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),status=sweep["status"],mu=.9,
                rows=rows,skipped=sweep["skipped"],note="One deterministic episode per configuration; repeated seeds are not independent scenario samples. Positive yaw RMS change means worse tracking.")
    (DEP / "sweep_analysis.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps([dict(case=r["case"],yaw_change_pct=round(r["yaw_rms_change_percent"],2),
        beta_b=round(r["baseline"]["beta_peak_deg"],4),beta_p=round(r["policy"]["beta_peak_deg"],4),
        risk_b=r["baseline"]["beta_risk_fraction"],risk_p=r["policy"]["beta_risk_fraction"],
        speed_b=round(r["baseline"]["speed_error_rms_kph"],4),speed_p=round(r["policy"]["speed_error_rms_kph"],4),
        fail_b=r["baseline"]["failed_episodes"],fail_p=r["policy"]["failed_episodes"]) for r in rows]))


if __name__ == "__main__":
    main()
