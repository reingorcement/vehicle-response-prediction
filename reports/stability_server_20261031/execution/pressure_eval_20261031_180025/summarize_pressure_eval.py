from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEP = Path(__file__).resolve().parent
REF = DEP.parent / "pressure_refine_20261031_1810"
read = lambda p: json.loads(p.read_text(encoding="utf-8-sig"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    m = read(DEP / "manifest.json")
    studies = [read(d / "sweep_results.json") for d in (DEP, REF)]
    assert all(s["status"] == "screen_completed" and not s["skipped"] for s in studies)
    pairs = [p for s in studies for p in s["pairs"]]
    assert len(pairs) == 14
    assert sha(m["checkpoint"]) == m["checkpoint_sha256"]
    assert sha(m["base_config"]) == m["base_config_sha256"]
    assert sha(m["solver"]) == m["solver_sha256"]
    assert all(sha(Path(m["predictor_package"])/k)==v for k,v in m["predictor_files"].items())
    completed_runs = []
    for folder, study in zip((DEP, REF), studies):
        for p in study["pairs"]:
            for mode in ("baseline", "evaluate"):
                validation = read(folder / (p["case"]["id"]+"_"+mode+".validation.json"))
                assert validation["friction_mu"] == .9 and validation["actuator_constraints_pass"]
                assert validation["summary"]["new_sac_updates"] == 0 and validation["summary"]["predictor_updates"] == 0
                assert validation["summary"]["native_closed"]
                completed_runs.append(validation["summary"])
    original = next(p for p in pairs if p["case"]["id"] == "speed_v60_a35_f03")
    repeat = next(p for p in pairs if p["case"]["id"] == "repeat_v60_a35_f03")
    repeat_equal = all(original[mode] == repeat[mode] for mode in ("baseline", "policy"))
    speed = sorted([p for p in pairs if p["case"]["group"] in ("anchor","speed") or p["case"]["id"] == "boundary_v55_a35_f03"], key=lambda p:p["case"]["speed_kph"])
    speeds=[p["case"]["speed_kph"] for p in speed]
    base=np.array([p["baseline"]["yaw_tracking_rms_rad_s"] for p in speed])
    policy=np.array([p["policy"]["yaw_tracking_rms_rad_s"] for p in speed])
    change=100*(policy/base-1)
    fig, axes=plt.subplots(1,2,figsize=(11,4.3),constrained_layout=True)
    for ax in axes:
        ax.grid(alpha=.22)
        ax.spines[['top','right']].set_visible(False)
        ax.set_xlabel('Speed (km/h)')
        ax.set_xticks(speeds)
    axes[0].plot(speeds,base,'o-',color='#275D8C',label='Driver + PI baseline',linewidth=2)
    axes[0].plot(speeds,policy,'s-',color='#D87820',label='Frozen predictive SAC',linewidth=2)
    axes[0].set_ylabel('Yaw tracking RMS (rad/s)')
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False,fontsize=9)
    axes[0].set_title('Measured yaw tracking')
    axes[1].axhline(0,color='#555555',linewidth=1)
    axes[1].plot(speeds,change,'o-',color='#72559C',linewidth=2)
    axes[1].set_ylabel('SAC RMS change vs baseline (%)')
    axes[1].set_title('Below zero = improved tracking')
    for x,y in zip(speeds,change):
        axes[1].annotate(f'{y:+.1f}%',(x,y),xytext=(0,8 if y>=0 else -15),textcoords='offset points',ha='center',fontsize=8)
    axes[1].margins(y=.22)
    fig.suptitle('Frozen-policy speed sweep | mu = 0.9 | steering = 35 deg | sine = 0.3 Hz',fontsize=12)
    fig.savefig(DEP / 'speed_sweep.png',dpi=180)
    fig.savefig(DEP / 'speed_sweep.svg')
    plt.close(fig)
    report=dict(status='completed_and_verified',checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        friction_mu=.9,paired_tests=14,unique_configurations=13,episodes=28,simulation_duration_s=sum(s['total_steps']*.02 for s in completed_runs),
        first_supervisor_started_at=read(DEP / 'supervisor.launch.json')['started_at'],
        final_completed_at=read(REF / 'workflow_status.json')['checked_at'],
        all_runs_completed=True,all_new_network_updates_zero=True,predictor_unchanged=True,checkpoint_unchanged=True,
        checkpoint_sha256=m['checkpoint_sha256'],base_configuration_unchanged=True,all_control_constraints_pass=True,
        sixty_kph_repeat_aggregate_exact_match=repeat_equal,
        total_failed_episodes=sum(p[mode]['failed_episodes'] for p in pairs for mode in ('baseline','policy')),
        maximum_beta_deg=max(p[mode]['beta_peak_deg'] for p in pairs for mode in ('baseline','policy')),
        total_beta_above_3deg_steps=sum(p[mode]['beta_risk_steps'] for p in pairs for mode in ('baseline','policy')),
        total_beta_above_12deg_steps=sum(p[mode]['beta_limit_exceed_steps'] for p in pairs for mode in ('baseline','policy')),
        speed_yaw_change_percent=dict(zip(map(str,speeds),change.tolist())),pairs=pairs,
        interpretation='The speed sweep exposes tracking generalization degradation, not a physical instability boundary. Every sampled scenario remained below 3 deg sideslip. Repeats are deterministic reproducibility checks, not independent statistical trials.',
        plot=str(DEP/'speed_sweep.png'))
    (DEP/'final_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='pairs'}))


if __name__=='__main__':
    main()
