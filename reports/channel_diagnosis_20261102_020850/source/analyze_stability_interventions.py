"""Audit frozen channel interventions and compute closed-loop MSE interactions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from control_integration.runtime import sha256
from stability_control.recording import load_episode
from stability_control.runner import atomic_json
from scripts.analyze_stability_generalization import harmonic, wrap_deg
from scripts.evaluate_stability_interventions import MODES, intervene


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def stats(x):
    x = np.asarray(x)
    if not len(x):
        return dict(rms=None, peak=None)
    return dict(rms=np.sqrt(np.mean(x*x, axis=0)).tolist(), peak=np.max(np.abs(x), axis=0).tolist())


def analyze_run(run):
    run = Path(run)
    cfg = read(run/'config.json')['config']
    paths = sorted((run/'episodes').glob('episode_*.npz'))
    if len(paths) != 1 or paths[0].stem.endswith('interrupted'):
        raise ValueError('Matrix analysis expects exactly one non-interrupted episode per mode')
    d = load_episode(paths[0], allow_empty=True)
    n = len(d['u_si'])
    mode = read(run/'intervention.json')['mode']
    if n:
        np.testing.assert_array_equal(d['intervened_request'], np.stack([intervene(a, mode) for a in d['actor_request']]))
        np.testing.assert_array_equal(d['intervened_request'], d['normalized_action'])
        assert set(d['intervention_mode']) == {mode}
        np.testing.assert_allclose(d['previous_residual'], np.vstack((np.zeros(5), d['executed_residual'][:-1])), atol=1e-10, rtol=0)
        np.testing.assert_allclose(d['policy_observation'][:, :10], d['y_si'][:-1] / np.array([40,10,.2,10,10,1,150,150,150,150]), atol=2e-6)
    response, times = d['y_si'][1:], d['time'][1:]
    yaw_error = response[:,5] - d['yaw_rate_reference_rad_s']
    beta = np.rad2deg(response[:,2])
    speed_error = (response[:,0] - d['target_speed_mps'])*3.6
    residual, action = d['executed_residual'], d['action_native']
    rates = (residual-d['previous_residual'])/cfg['control']['dt']
    tolerance = 1e-6
    counts = dict(
        total_steering=int(np.count_nonzero(np.abs(action[:,4]) > cfg['vehicle']['steering_limit_deg']+tolerance)),
        final_wheel_torque=int(np.count_nonzero(np.abs(action[:,:4]) > cfg['vehicle']['torque_limit_nm']+tolerance)),
        residual_torque=int(np.count_nonzero(np.abs(residual[:,:4]) > cfg['residual']['torque_limit_nm']+tolerance)),
        residual_steering=int(np.count_nonzero(np.abs(residual[:,4]) > cfg['residual']['steering_limit_deg']+tolerance)),
        torque_slew=int(np.count_nonzero(np.abs(rates[:,:4]) > cfg['residual']['torque_rate_nm_s']+tolerance)),
        steering_slew=int(np.count_nonzero(np.abs(rates[:,4]) > cfg['residual']['steering_rate_deg_s']+tolerance)),
        zero_sum=int(np.count_nonzero(np.abs(residual[:,:4].sum(axis=1)) > 1e-6)))
    fragment = json.loads(str(d['terminal_fragment_json']))
    metrics = [json.loads(s) for s in (run/'metrics.jsonl').read_text().splitlines() if s]
    windows = {}
    for label, mask in [('full', np.ones(n, dtype=bool)), ('steady', (times>=5.02-1e-9)&(times<=20.02+1e-9))]:
        if not mask.any():
            windows[label] = None
            continue
        err = yaw_error[mask]
        fit_yaw = harmonic(times[mask], response[mask,5], cfg['scenario']['frequency_hz'])
        fit_ref = harmonic(times[mask], d['yaw_rate_reference_rad_s'][mask], cfg['scenario']['frequency_hz'])
        windows[label] = dict(samples=int(mask.sum()), first_response_time_s=float(times[mask][0]),
            last_response_time_s=float(times[mask][-1]), mse=float(np.mean(err*err)), rms=float(np.sqrt(np.mean(err*err))),
            yaw_amplitude_ratio=fit_yaw['amplitude']/fit_ref['amplitude'],
            yaw_phase_lead_deg=wrap_deg(fit_yaw['phase_deg']-fit_ref['phase_deg']),
            yaw_offset_rad_s=fit_yaw['offset'], reference_offset_rad_s=fit_ref['offset'],
            tracking_bias_rad_s=float(np.mean(err)), harmonic_yaw=fit_yaw, harmonic_reference=fit_ref)
    row = dict(run=str(run.resolve()), intervention=mode, config=cfg, windows=windows,
        beta_peak_deg=float(np.max(np.abs(beta))) if n else None,
        beta_over_3_deg_fraction=float(np.mean(np.abs(beta)>3)) if n else None,
        beta_over_12_deg_fraction=float(np.mean(np.abs(beta)>12)) if n else None,
        speed_error_kph=stats(speed_error), residual=stats(residual), residual_rate=stats(rates),
        physical_request_execution_difference=stats(d['proposed_residual']-residual),
        actor_intervention_difference=stats(d['actor_request']-d['intervened_request']),
        torque_projection_fraction=float(np.mean(d['torque_limited'])) if n else None,
        steering_projection_fraction=float(np.mean(d['steering_limited'])) if n else None,
        final_action=stats(action), zero_sum_max_abs_nm=float(np.max(np.abs(residual[:,:4].sum(axis=1)))) if n else None,
        constraint_violations=counts, constraint_numeric_tolerance=tolerance,
        valid_duration_s=n*cfg['control']['dt'], actual_duration_s=metrics[0]['actual_duration_s'],
        terminal_reason=metrics[0]['termination_reason'], failed=bool(metrics[0]['terminated']),
        native_status=metrics[0]['native_status'], terminal_fragment=fragment,
        reward_terms=dict(zip(d['reward_term_names'].tolist(),d['reward_terms'].sum(axis=0).tolist())),
        freeze=read(run/'freeze.json'), npz_sha256=sha256(paths[0]),
        metric_convention='y[t+1] minus reference used over [t,t+1]; phase positive means yaw leads reference; full-window harmonic includes startup; constraint counts count scalar violations')
    return row, d


def reproduction_gate(run, original_run):
    row, actual = analyze_run(run)
    original_run = Path(original_run)
    old = load_episode(original_run/'episodes/episode_000001.npz')
    expected = float(np.sqrt(np.mean((old['y_si'][1:,5]-old['yaw_rate_reference_rad_s'])**2)))
    measured = row['windows']['full']['rms']
    tolerance = max(expected*.005, 1e-4)
    identical_shapes = actual['time'].shape == old['time'].shape
    details = {}
    if identical_shapes:
        for field, limit in [('time',1e-8),('driver_steering_deg',1e-8),('target_speed_mps',1e-8),
                             ('yaw_rate_reference_rad_s',1e-4)]:
            difference = float(np.max(np.abs(actual[field]-old[field])))
            details[field] = dict(max_abs_difference=difference,tolerance=limit,passed=difference<=limit)
        delta = float(np.max(np.abs(actual['y_si'][0]-old['y_si'][0])))
        details['initial_state'] = dict(max_abs_difference=delta,tolerance=1e-6,passed=delta<=1e-6)
    before_cfg = read(original_run/'config.json')['config']
    same_config = all(row['config'][k] == before_cfg[k] for k in before_cfg if k not in ('runtime','training'))
    before_identity = read(original_run/'integration.json')
    now_identity = read(Path(run)/'integration.json')
    same_identity = all(before_identity[k]==now_identity[k] for k in ('native','source_hashes','predictor_package','environment'))
    freeze = row['freeze']
    passed = bool(identical_shapes and same_config and same_identity and abs(measured-expected)<=tolerance
        and all(v['passed'] for v in details.values()) and row['terminal_reason']=='time_limit'
        and not row['failed'] and row['native_status']==0 and abs(row['actual_duration_s']-20)<1e-8
        and not any(row['constraint_violations'].values()) and freeze['checkpoint_unchanged']
        and freeze['actor_unchanged'] and freeze['predictor_unchanged'] and freeze['new_sac_updates']==0)
    result = dict(passed=passed, original_run=str(original_run), original_npz_sha256=sha256(original_run/'episodes/episode_000001.npz'),
        original_yaw_rms=expected, observed_yaw_rms=measured, absolute_difference=abs(measured-expected),
        rms_tolerance=tolerance, matching_shape=identical_shapes, same_configuration=same_config,
        same_original_implementation_and_native_identity=same_identity, trace_checks=details)
    atomic_json(Path(run)/'reproduction.json',result)
    return result


def matrix_analysis(manifest_path):
    manifest = read(manifest_path)
    report = Path(manifest['report_dir'])
    cases = []
    for case in manifest['cases']:
        rows = {mode:analyze_run(case['runs'][mode])[0] for mode in MODES}
        all_full = all(not r['failed'] and abs(r['actual_duration_s']-20)<1e-8 for r in rows.values())
        effects = {}
        if all_full:
            for window in ('full','steady'):
                j = {mode:row['windows'][window]['mse'] for mode,row in rows.items()}
                effects[window] = dict(J0=j['zero_residual'], JS=j['steering_only'], JT=j['torque_only'], JST=j['full_policy'],
                    steering=j['steering_only']-j['zero_residual'], torque=j['torque_only']-j['zero_residual'],
                    interaction=j['full_policy']-j['steering_only']-j['torque_only']+j['zero_residual'],
                    combined=j['full_policy']-j['zero_residual'])
        cases.append(dict(case=case['code'], source_case=case['source_case'], modes=rows,
                          comparable_full_duration=all_full, mse_effects=effects))
    output = dict(schema='channel_diagnosis_v1',manifest=str(Path(manifest_path).resolve()),cases=cases,
        analyzer_sha256=sha256(__file__),effect_units='(rad/s)^2; negative improves tracking',
        scope='Frozen-policy closed-loop interventions, not independently trained policies or an additive vehicle model')
    atomic_json(report/'analysis.json', output)
    return output


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,required=True)
    args = ap.parse_args()
    matrix_analysis(args.manifest)
