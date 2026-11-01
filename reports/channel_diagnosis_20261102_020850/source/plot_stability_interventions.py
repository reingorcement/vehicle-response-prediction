"""Export scientific figures and complete metric tables for channel diagnosis."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from control_integration.runtime import sha256
from stability_control.recording import load_episode
from stability_control.runner import atomic_json

MODES=('zero_residual','full_policy','steering_only','torque_only')
LABELS=('Zero residual','Full policy','Steering only','Torque only')
COLORS=('#6B7280','#2463A6','#D57720','#8A4EA1')


def flatten(value,prefix=''):
    out={}
    for key,item in value.items():
        name=prefix+key
        if isinstance(item,dict):
            out.update(flatten(item,name+'.'))
        elif isinstance(item,list):
            for i,v in enumerate(item):
                out[f'{name}.{i}']=v if not isinstance(v,(dict,list)) else json.dumps(v)
        else:
            out[name]=item
    return out


def csv_write(path,rows):
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader();writer.writerows(rows)


def style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.2)


def save(fig,folder,name):
    fig.savefig(folder/(name+'.png'),dpi=170)
    fig.savefig(folder/(name+'.svg'))
    plt.close(fig)


def generate(manifest_path):
    manifest=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    folder=Path(manifest['report_dir'])
    report=json.loads((folder/'analysis.json').read_text(encoding='utf-8'))
    table=[];effects=[]
    for case in report['cases']:
        for mode in MODES:
            row=case['modes'][mode]
            table.append(flatten(dict(case=case['case'],**{k:v for k,v in row.items() if k not in ('config','freeze','terminal_fragment')})))
        for window,values in case['mse_effects'].items():
            effects.append(dict(case=case['case'],window=window,**values))
    csv_write(folder/'physical_metrics.csv',table)
    csv_write(folder/'mse_effects.csv',effects)
    trajectories={c['code']:{m:load_episode(Path(c['runs'][m])/'episodes/episode_000001.npz') for m in MODES} for c in manifest['cases']}
    fig,axes=plt.subplots(4,2,figsize=(13,11),constrained_layout=True)
    for row,case in enumerate(report['cases']):
        code=case['case'];cfg=case['modes']['zero_residual']['config']['scenario']
        title=f"{code}: {cfg['target_speed_kph']:g} km/h, {cfg['steering_amplitude_deg']:g} deg, {cfg['frequency_hz']:g} Hz"
        d=trajectories[code]['zero_residual']
        axes[row,0].plot(d['time'][1:],d['yaw_rate_reference_rad_s'],color='#111111',linestyle='--',linewidth=1,label='Driver reference')
        for mode,label,color in zip(MODES,LABELS,COLORS):
            d=trajectories[code][mode];t=d['time'][1:];yaw=d['y_si'][1:,5]
            axes[row,0].plot(t,yaw,color=color,label=label,linewidth=1)
            axes[row,1].plot(t,yaw-d['yaw_rate_reference_rad_s'],color=color,label=label,linewidth=1)
        axes[row,0].set_title(title,loc='left',fontsize=10)
        axes[row,0].set_ylabel('Yaw rate (rad/s)');axes[row,1].set_ylabel('Tracking error (rad/s)')
        for ax in axes[row]:style(ax);ax.set_xlim(0,20.02);ax.set_xlabel('Native response time (s)')
    axes[0,0].legend(fontsize=7,ncol=2,loc='upper right')
    fig.suptitle('Frozen-policy channel interventions | mu = 0.9 | 20 s per independent reset',fontsize=12)
    save(fig,folder,'yaw_timeseries')
    fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
    for ax,case in zip(axes.ravel(),report['cases']):
        for mode,label,color in zip(MODES,LABELS,COLORS):
            d=trajectories[case['case']][mode]
            ax.plot(d['time'][1:],np.rad2deg(d['y_si'][1:,2]),color=color,label=label,linewidth=1)
        ax.set_title('Case '+case['case']);ax.set_xlabel('Native response time (s)');ax.set_ylabel('Sideslip beta (deg)');style(ax)
    axes[0,0].legend(fontsize=8,ncol=2)
    save(fig,folder,'sideslip_timeseries')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    x=np.arange(4)
    for i,(mode,label,color) in enumerate(zip(MODES,LABELS,COLORS)):
        steady=[c['modes'][mode]['windows']['steady'] for c in report['cases']]
        axes[0].bar(x+(i-1.5)*.18,[v['yaw_amplitude_ratio'] for v in steady],width=.18,color=color,label=label)
        axes[1].bar(x+(i-1.5)*.18,[v['yaw_phase_lead_deg'] for v in steady],width=.18,color=color,label=label)
    axes[0].axhline(1,color='black',linestyle='--',linewidth=.8)
    axes[0].set_ylabel('Yaw amplitude / reference amplitude')
    axes[1].set_ylabel('Yaw phase lead over reference (deg)')
    for ax in axes:ax.set_xticks(x,['A: 30/.3','B: 55/.3','C: 70/.3','D: 60/.7']);ax.set_xlabel('Case: speed (km/h) / frequency (Hz)');style(ax)
    axes[0].legend(fontsize=8,ncol=2)
    fig.suptitle('Steady fundamental fit: native time 5.02 to 20.02 s')
    save(fig,folder,'amplitude_phase')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    for ax,window in zip(axes,('full','steady')):
        for i,(name,color) in enumerate(zip(('steering','torque','interaction'),(COLORS[2],COLORS[3],'#48A090'))):
            ax.bar(x+(i-1)*.24,[c['mse_effects'][window][name] for c in report['cases']],width=.24,color=color,label=name)
        ax.axhline(0,color='black',linewidth=.8);ax.set_xticks(x,['A','B','C','D']);ax.set_title(window+' window')
        ax.set_ylabel('Tracking MSE change ((rad/s)^2)');ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0));style(ax)
    axes[0].legend(fontsize=8)
    fig.suptitle('Closed-loop MSE effects: negative improves tracking; interaction is not a physical additive model')
    save(fig,folder,'mse_effects')
    for case in report['cases']:
        code=case['case']
        fig,axes=plt.subplots(3,2,figsize=(12,9),constrained_layout=True)
        for channel,ax in enumerate(axes.ravel()[:5]):
            for mode,label,color in zip(MODES,LABELS,COLORS):
                d=trajectories[code][mode]
                ax.plot(d['time'][:-1],d['executed_residual'][:,channel],color=color,label=label,linewidth=1)
            ax.set_ylabel(['FL correction (Nm)','FR correction (Nm)','RL correction (Nm)','RR correction (Nm)','Steering correction (deg)'][channel])
            ax.set_xlabel('Native command time (s)');style(ax)
        ax=axes.ravel()[5]
        for mode,label,color in zip(MODES,LABELS,COLORS):
            d=trajectories[code][mode]
            ax.plot(d['time'][:-1],d['action_native'][:,4],color=color,label=label,linewidth=1)
        ax.plot(d['time'][:-1],d['driver_steering_deg'],'k--',label='Driver steering',linewidth=.8)
        ax.set_ylabel('Final steering wheel angle (deg)');ax.set_xlabel('Native command time (s)');style(ax)
        axes[0,0].legend(fontsize=8,ncol=2)
        fig.suptitle('Case '+code+': executed channel corrections and final steering')
        save(fig,folder,code+'_actions')
    shutil.copy2(__file__,folder/'source'/Path(__file__).name)
    atomic_json(folder/'figures.json',dict(plot_source_sha256=sha256(__file__),files=[p.name for p in sorted(folder.glob('*.png'))],
        residual_columns=['FL Nm','FR Nm','RL Nm','RR Nm','steering deg'],phase_convention='positive means actual yaw leads applied driver reference'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    generate(parser.parse_args().manifest)
