"""Run the authorized 4x4 diagnostic serially, gating all zero/full reproductions."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from control_integration.runtime import sha256
from stability_control.runner import atomic_json, timestamp
from scripts.analyze_stability_interventions import analyze_run, matrix_analysis, read, reproduction_gate
from scripts.evaluate_stability_interventions import CHECKPOINT_SHA, MODES

CASE_IDS = dict(A='anchor_v30_a35_f03', B='boundary_v55_a35_f03',
                C='speed_v70_a35_f03', D='frequency_v60_a50_f07')


def prepare():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_root = ROOT/'runs'/f'channel_diagnosis_{stamp}'
    report = ROOT/'reports'/f'channel_diagnosis_{stamp}'
    run_root.mkdir(parents=True, exist_ok=False)
    report.mkdir(parents=True, exist_ok=False)
    (report/'configs').mkdir()
    (report/'logs').mkdir()
    (report/'source').mkdir()
    index_path = ROOT/'reports/stability_server_20261031/run_index.json'
    index = read(index_path)
    checkpoint = ROOT/index['checkpoint']
    if sha256(checkpoint) != CHECKPOINT_SHA:
        raise ValueError('Authorized checkpoint identity mismatch')
    cases = []
    for code, case_id in CASE_IDS.items():
        source = next(c for c in index['cases'] if c['id']==case_id)
        old_run = ROOT/source['runs']['evaluate']
        cfg = read(old_run/'config.json')['config']
        cfg['training']['episodes'] = 1
        config = report/'configs'/f'{code}.yaml'
        config.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
        cases.append(dict(code=code,source_case=case_id,config=str(config),
            source_runs={k:str(ROOT/v) for k,v in source['runs'].items()},
            source_config_sha256=sha256(old_run/'config.json'),
            config_sha256=sha256(config),
            original_npz_sha256={k:sha256(ROOT/v/'episodes/episode_000001.npz') for k,v in source['runs'].items()},
            runs={mode:str(run_root/f'{code}_{mode}') for mode in MODES}))
    files = ['scripts/evaluate_stability_interventions.py','scripts/analyze_stability_interventions.py',
             'scripts/run_stability_intervention_matrix.py','tests/test_stability_interventions.py']
    sources = {}
    for relative in files:
        p = ROOT/relative
        shutil.copy2(p,report/'source'/p.name)
        sources[relative] = sha256(p)
    manifest = dict(schema='channel_diagnosis_matrix_v1',created_at=timestamp(),run_root=str(run_root),
        report_dir=str(report),python=sys.executable,checkpoint=str(checkpoint),checkpoint_sha256=CHECKPOINT_SHA,
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_index=str(index_path),source_index_sha256=sha256(index_path),new_source_hashes=sources,
        cases=cases,execution_order='A zero/full, B zero/full, C zero/full, D zero/full; then each case steering/torque',
        constraint='mu=0.9; unchanged original implementation; frozen networks; native lock is never bypassed')
    path = report/'manifest.json'
    atomic_json(path,manifest)
    atomic_json(run_root/'manifest.json',manifest)
    print(path,flush=True)
    return path


def launch(command, report, name):
    start = timestamp()
    stdout, stderr = report/'logs'/f'{name}.stdout.log', report/'logs'/f'{name}.stderr.log'
    with stdout.open('w',encoding='utf-8') as out, stderr.open('w',encoding='utf-8') as err:
        child = subprocess.Popen(command,cwd=ROOT,stdout=out,stderr=err,
                                 creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        info = dict(pid=child.pid,started_at=start,command=command,stdout=str(stdout),stderr=str(stderr))
        atomic_json(report/'logs'/f'{name}.launch.json',info)
        print(json.dumps(dict(stage=name,pid=child.pid,started_at=start)),flush=True)
        while child.poll() is None:
            time.sleep(2)
        info.update(exit_code=child.returncode,ended_at=timestamp())
        atomic_json(report/'logs'/f'{name}.launch.json',info)
    if child.returncode:
        raise RuntimeError(f'{name} failed with exit {child.returncode}; see {stderr}')


def run_matrix(path):
    manifest = read(path)
    report = Path(manifest['report_dir'])
    status_path = report/'workflow_status.json'
    if status_path.exists():
        raise ValueError('Matrix already attempted; do not duplicate or overwrite stages')
    status = dict(status='preflight',started_at=timestamp(),completed=[],failures=[],reproduction_gates=[])
    atomic_json(status_path,status)
    try:
        for relative, expected in manifest['new_source_hashes'].items():
            if sha256(ROOT/relative)!=expected:
                raise ValueError(f'New diagnostic source changed after preparation: {relative}')
        for case in manifest['cases']:
            command = [manifest['python'],'-u',str(ROOT/'scripts/evaluate_stability_interventions.py'),
                '--config',case['config'],'--checkpoint',manifest['checkpoint'],'--intervention','full_policy','--episodes','1','--check']
            launch(command,report,case['code']+'_check')
            result = read(report/'logs'/f'{case["code"]}_check.stdout.log')
            assert result['status']=='static_check_passed' and not result['carsim_executed']
        status['status']='running'
        ordered = [(c,m) for c in manifest['cases'] for m in ('zero_residual','full_policy')]
        ordered += [(c,m) for c in manifest['cases'] for m in ('steering_only','torque_only')]
        for case, mode in ordered:
            stage = case['code']+'_'+mode
            status.update(current=stage,checked_at=timestamp())
            atomic_json(status_path,status)
            command = [manifest['python'],'-u',str(ROOT/'scripts/evaluate_stability_interventions.py'),
                '--config',case['config'],'--checkpoint',manifest['checkpoint'],'--intervention',mode,
                '--episodes','1','--run-dir',case['runs'][mode]]
            launch(command,report,stage)
            row, _ = analyze_run(case['runs'][mode])
            if row['failed'] or row['terminal_reason']!='time_limit' or row['native_status'] or any(row['constraint_violations'].values()):
                raise RuntimeError(f'{stage}: termination or hard-constraint failure; preserve record and stop')
            if mode in ('zero_residual','full_policy'):
                source_mode = 'baseline' if mode=='zero_residual' else 'evaluate'
                gate = reproduction_gate(case['runs'][mode],case['source_runs'][source_mode])
                status['reproduction_gates'].append(dict(stage=stage,**gate))
                atomic_json(status_path,status)
                if not gate['passed']:
                    raise RuntimeError(f'{stage}: original trajectory reproduction failed; no channel attribution permitted')
            status['completed'].append(dict(stage=stage,yaw_rms=row['windows']['full']['rms']))
            atomic_json(status_path,status)
            print(json.dumps(status['completed'][-1]),flush=True)
        matrix_analysis(path)
        status.update(status='completed',ended_at=timestamp(),checkpoint_after=sha256(manifest['checkpoint']))
        assert status['checkpoint_after']==manifest['checkpoint_sha256']
    except BaseException as exc:
        status.update(status='failed',ended_at=timestamp())
        status['failures'].append(dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        atomic_json(status_path,status)
        raise
    atomic_json(status_path,status)
    print(json.dumps(dict(status='completed',episodes=len(status['completed']),report=str(report))),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path)
    ap.add_argument('--prepare-only',action='store_true')
    args=ap.parse_args()
    selected=args.manifest or prepare()
    if not args.prepare_only:
        run_matrix(selected)
