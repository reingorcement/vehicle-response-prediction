"""Offline replay of requests, allocations and frozen prediction histories; no DLL."""
import argparse
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from control_integration.runtime import sha256
from control_integration.signals import ACTION_ORDER, command_to_si
from stability_control.allocation import ResidualAllocator
from stability_control.config import load_config
from stability_control.recording import load_episode
from stability_control.runner import atomic_json
from scripts.analyze_stability_interventions import read
from scripts.evaluate_stability_interventions import MODES, network_hash, prepare


def audit(manifest_path):
    manifest = read(manifest_path)
    cfg = load_config(manifest['cases'][0]['config'])
    policy, predictor, _, _, preflight = prepare(cfg, Path(manifest['checkpoint']))
    rows = []
    for case in manifest['cases']:
        cfg = load_config(case['config'])
        for mode in MODES:
            run = Path(case['runs'][mode])
            d = load_episode(run/'episodes/episode_000001.npz')
            allocator = ResidualAllocator(cfg['vehicle'],cfg['residual'],cfg['control']['dt'])
            max_actor = max_plan = max_allocation = 0.
            with torch.inference_mode():
                for i in range(len(d['u_si'])):
                    expected = policy.action(d['policy_observation'][i],deterministic=True)
                    max_actor = max(max_actor,float(np.max(np.abs(expected-d['actor_request'][i]))))
                    native_preview = allocator.preview(d['base_torques_nm'][i],d['driver_steering_deg'][i])['action_native']
                    preview = command_to_si(dict(zip(ACTION_ORDER, native_preview)))
                    max_plan = max(max_plan,float(np.max(np.abs(d['forecast_plan_u_si'][i]-preview[None]))))
                    allocated = allocator.allocate(d['intervened_request'][i],d['base_torques_nm'][i],d['driver_steering_deg'][i])
                    max_allocation = max(max_allocation,float(np.max(np.abs(allocated['action_native']-d['action_native'][i]))))
                idx = np.arange(20,len(d['u_si']),50)
                hy = np.stack([d['y_si'][i-20:i] for i in idx])
                hu = np.stack([d['u_si'][i-20:i] for i in idx])
                forecast = predictor.predict(hy,hu,d['forecast_plan_u_si'][idx]).cpu().numpy()
            np.testing.assert_allclose(forecast,d['forecast_y_si'][idx],rtol=2e-4,atol=2e-4)
            assert max_actor<=1e-6 and max_plan<=1e-8 and max_allocation<=1e-8, dict(case=case['code'],mode=mode,actor=max_actor,plan=max_plan,allocation=max_allocation)
            ready = d['prediction_ready']
            features = predictor.extract_state_features(d['forecast_y_si'])
            indices = [5,2,5,2,5,2]
            mean = predictor.model.norm.ymean.detach().cpu().numpy()[indices]
            std = predictor.model.norm.ystd.detach().cpu().numpy()[indices]
            expected_features = (features-mean)/std
            expected_features[~ready] = 0
            np.testing.assert_allclose(d['policy_observation'][:,31:37],expected_features,rtol=2e-5,atol=2e-6)
            np.testing.assert_array_equal(d['policy_observation'][:,37],ready.astype(float))
            logs = sorted((run/'native/runtime').glob('episode_*_log.txt'))
            banners = [p.read_text(encoding='utf-8',errors='replace').splitlines()[0] for p in logs]
            assert banners and all(re.search(r'Run made by CarSim 2024\.1\b',x) for x in banners)
            row = dict(case=case['code'],mode=mode,steps=len(d['u_si']),
                actor_max_abs_error=max_actor,allocation_max_abs_error=max_allocation,
                actual_residual_preview_max_abs_error=max_plan,predictor_history_windows=len(idx),
                forecast_max_abs_error=float(np.max(np.abs(forecast-d['forecast_y_si'][idx]))),
                actor_prediction_features_verified=True,solver_banners=banners,passed=True)
            rows.append(row)
            print(json.dumps({k:v for k,v in row.items() if k!='solver_banners'}),flush=True)
    assert network_hash(policy.actor)==preflight['network_hashes']['actor']
    assert network_hash(predictor.model)==preflight['network_hashes']['predictor']
    assert sha256(manifest['checkpoint'])==manifest['checkpoint_sha256']
    report = Path(manifest['report_dir'])
    result = dict(schema='channel_offline_audit_v1',carsim_executed=False,passed=True,rows=rows,
        new_updates=0,checkpoint_unchanged=True,actor_unchanged=True,predictor_unchanged=True,
        actor_requests_recomputed=sum(r['steps'] for r in rows),
        predictor_history_windows=sum(r['predictor_history_windows'] for r in rows),
        original_source_files_unchanged=all(sha256(ROOT/p)==h for p,h in read(Path(manifest['cases'][0]['runs']['full_policy'])/'integration.json')['source_hashes'].items() if not p.startswith('rl_yuran/')),
        audit_source_sha256=sha256(__file__))
    atomic_json(report/'offline_audit.json',result)
    shutil.copy2(__file__,report/'source'/Path(__file__).name)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    audit(parser.parse_args().manifest)
