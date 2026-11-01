"""Offline diagnostics for a frozen SAC experiment. No CarSim or optimizers run.

Retrospective actual-input prediction uses future commands only to diagnose the
predictor. It is not an online observation and must not be used to score a policy.
"""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def wrap_deg(x):
    return float((x + 180) % 360 - 180)


def harmonic(t, signal, frequency):
    basis = np.column_stack((np.sin(2*np.pi*frequency*t), np.cos(2*np.pi*frequency*t), np.ones(len(t))))
    sine, cosine, offset = np.linalg.lstsq(basis, signal, rcond=None)[0]
    fitted = basis @ np.array([sine, cosine, offset])
    return dict(amplitude=float(np.hypot(sine, cosine)), phase_deg=float(np.rad2deg(np.arctan2(cosine, sine))),
                offset=float(offset), residual_rms=rms(signal-fitted))


def control_diagnostics(run, case):
    with np.load(run / "episodes/episode_000001.npz", allow_pickle=False) as d:
        t = d["time"][1:]
        keep = (t >= 5.02) & (t <= 20.02+1e-6)
        y = d["y_si"][1:]
        terms = dict(zip(d["reward_term_names"].tolist(), d["reward_terms"].sum(axis=0).tolist()))
        out = dict(reward_terms=terms, actual_speed_min_kph=float(y[:,0].min()*3.6),
            actual_speed_max_kph=float(y[:,0].max()*3.6), lateral_acceleration_peak_g=float(np.abs(y[:,4]).max()/9.80665),
            correction_steering_rms_deg=rms(d["executed_residual"][:,4]),
            correction_steering_peak_deg=float(np.abs(d["executed_residual"][:,4]).max()),
            residual_torque_rms_nm=rms(d["executed_residual"][:,:4]),
            torque_rate_or_amplitude_constrained_fraction=float(np.any(np.abs(d['proposed_residual'][:,:4]-d['executed_residual'][:,:4])>1e-8,axis=1).mean()),
            steering_rate_or_amplitude_constrained_fraction=float((np.abs(d['proposed_residual'][:,4]-d['executed_residual'][:,4])>1e-8).mean()))
        if case["kind"] == "sine":
            freq=case["frequency_hz"]
            yaw=harmonic(t[keep], y[keep,5], freq)
            ref=harmonic(t[keep], d['yaw_rate_reference_rad_s'][keep], freq)
            driver=harmonic(t[keep], d['driver_steering_deg'][keep], freq)
            steer=harmonic(t[keep], d['action_native'][keep,4], freq)
            residual=harmonic(t[keep], d['executed_residual'][keep,4], freq)
            out['steady_harmonic']=dict(window_s=[5.02,20.02],yaw=yaw,reference=ref,driver_steering=driver,
                final_steering=steer,correction_steering=residual,
                yaw_gain_relative_reference=yaw['amplitude']/ref['amplitude'],
                yaw_lag_behind_reference_deg=wrap_deg(ref['phase_deg']-yaw['phase_deg']),
                final_steering_gain_relative_driver=steer['amplitude']/driver['amplitude'],
                final_steering_phase_lead_driver_deg=wrap_deg(steer['phase_deg']-driver['phase_deg']))
        return out


def prediction_diagnostics(run, predictor, stride):
    with np.load(run / 'episodes/episode_000001.npz',allow_pickle=False) as d:
        y,u=d['y_si'],d['u_si']
        idx=np.arange(20,len(u)-25+1,stride)
        idx=idx[d['prediction_ready'][idx]]
        assert len(idx)>0
        hy=np.stack([y[i-20:i] for i in idx])
        hu=np.stack([u[i-20:i] for i in idx])
        fu=np.stack([u[i:i+25] for i in idx])
        actual=np.stack([y[i+1:i+26] for i in idx])
        recorded=d['forecast_y_si'][idx]
        plans=d['forecast_plan_u_si'][idx]
        hold=np.concatenate([predictor.predict(hy[j:j+64],hu[j:j+64],plans[j:j+64]).cpu().numpy() for j in range(0,len(idx),64)])
        assert np.allclose(hold,recorded,atol=2e-4,rtol=2e-4), 'History or forecast alignment differs from live recording'
        actual_input=np.concatenate([predictor.predict(hy[j:j+64],hu[j:j+64],fu[j:j+64]).cpu().numpy() for j in range(0,len(idx),64)])
        result=dict(windows=len(idx),stride_steps=stride,recorded_hold_prediction_reproduced=True,horizons={})
        for step in (5,15,25):
            h=step-1
            result['horizons'][str(step*.02)]=dict(
                online_hold_yaw_rmse_rad_s=rms(recorded[:,h,5]-actual[:,h,5]),
                retrospective_actual_input_yaw_rmse_rad_s=rms(actual_input[:,h,5]-actual[:,h,5]),
                online_hold_beta_rmse_deg=rms(np.rad2deg(recorded[:,h,2]-actual[:,h,2])),
                retrospective_actual_input_beta_rmse_deg=rms(np.rad2deg(actual_input[:,h,2]-actual[:,h,2])),
                plan_vs_executed_steering_rms_deg=rms(np.rad2deg(plans[:,:step,4]-fu[:,:step,4])),
                plan_vs_executed_wheel_torque_rms_nm=rms(plans[:,:step,:4]-fu[:,:step,:4]),
                actual_yaw_rms_rad_s=rms(actual[:,h,5]))
        return result


def plot_diagnostics(report, output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=sorted([r for r in report['cases'] if r['case']['group'] in ('anchor','speed') or r['case']['id']=='boundary_v55_a35_f03'],
                key=lambda r:r['case']['speed_kph'])
    speed=[r['case']['speed_kph'] for r in rows]
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),constrained_layout=True)
    for mode,color,label in [('baseline','#275D8C','Driver + PI baseline'),('evaluate','#D87820','Frozen predictive SAC')]:
        fits=[r['control'][mode]['steady_harmonic'] for r in rows]
        axes[0].plot(speed,[x['yaw_gain_relative_reference'] for x in fits],'o-',color=color,label=label)
        axes[1].plot(speed,[-x['yaw_lag_behind_reference_deg'] for x in fits],'o-',color=color,label=label)
    axes[0].axhline(1,color='#555555',linestyle='--',linewidth=1)
    axes[0].set_ylabel('Yaw amplitude / reference amplitude')
    axes[0].set_title('SAC further reduces the high-speed gain')
    axes[0].set_ylim(.65,1.04)
    axes[1].set_ylabel('Yaw phase lead over reference (deg)')
    axes[1].set_title('SAC reduces phase lead, especially at low speed')
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xlabel('Speed (km/h)');ax.set_xticks(speed);ax.grid(alpha=.22)
        ax.spines[['top','right']].set_visible(False)
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle('Fundamental harmonic fit, t = 5.02 to 20.02 s | mu = 0.9 | 35 deg | 0.3 Hz',fontsize=11)
    fig.savefig(output_dir/'control_mechanism.png',dpi=180)
    fig.savefig(output_dir/'control_mechanism.svg')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index',type=Path,default=ROOT/'reports/stability_server_20261031/run_index.json')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/stability_server_20261031/diagnostics.json')
    parser.add_argument('--stride',type=int,default=5)
    parser.add_argument('--plots',action='store_true')
    args=parser.parse_args()
    assert args.stride>0
    torch.set_num_threads(1)
    from predictor import Predictor
    index=read(args.index)
    predictor=Predictor.load(ROOT/index['predictor_package'],device='cpu')
    before={k:v.clone() for k,v in predictor.model.state_dict().items()}
    predictor.model.requires_grad_(False)
    train=ROOT/index['training_run']
    reward_totals={};beta_penalty_steps=0;steps=0
    for path in sorted((train/'episodes').glob('episode_*.npz')):
        with np.load(path,allow_pickle=False) as d:
            names=d['reward_term_names'].tolist();terms=d['reward_terms'];steps+=len(terms)
            beta_penalty_steps+=int(np.count_nonzero(terms[:,names.index('beta_risk')]))
            for name,total in zip(names,terms.sum(axis=0)):
                reward_totals[name]=reward_totals.get(name,0.)+float(total)
    selected={'anchor_v30_a35_f03','speed_v50_a35_f03','boundary_v55_a35_f03','speed_v60_a35_f03',
              'speed_v70_a35_f03','speed_v80_a35_f03','frequency_v60_a50_f07'}
    rows=[]
    for case in index['cases']:
        row=dict(case=case,control={})
        for mode,path in case['runs'].items():
            row['control'][mode]=control_diagnostics(ROOT/path,case)
        if case['id'] in selected:
            row['prediction']={}
            for mode,path in case['runs'].items():
                if mode=='baseline':
                    # Focus predictor accuracy on deployed-policy rollouts; baseline control metrics remain included.
                    continue
                row['prediction'][mode]=prediction_diagnostics(ROOT/path,predictor,args.stride)
        rows.append(row)
        print(json.dumps({'case_done':case['id']}),flush=True)
    assert all(torch.equal(before[k],v) for k,v in predictor.model.state_dict().items())
    out=dict(schema='stability_generalization_diagnostics_v1',created_at=datetime.now(timezone.utc).isoformat(),
        training=dict(steps=steps,nonzero_beta_risk_penalty_steps=beta_penalty_steps,reward_term_totals=reward_totals,
                      config=read(train/'config.json')['config']),cases=rows,predictor_unchanged=True,
        interpretation='Matched actual-future-input rollouts diagnose model error offline; online held-input errors also include differences between assumed and executed actions. Neither isolates the causal effect of prediction on policy performance.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    if args.plots:
        plot_diagnostics(out,args.output.parent)
    print(args.output)


if __name__=='__main__':
    main()
