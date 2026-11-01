"""Frozen actor channel interventions before the unchanged residual allocator.

This entrypoint has no optimizer or replay object. Original checkpoint identity
is checked separately from this new evaluation entrypoint's identity.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control_integration.native import IsolatedCarsimManager, resolve_database
from control_integration.runtime import connect_rl, sha256, verify_package
from control_integration.sac import PredictiveSAC
from stability_control.config import load_config
from stability_control.environment import StabilityEnv, observation_contract
from stability_control.recording import EpisodeRecorder, _replace
from stability_control.runner import (SCHEMA, assert_compatible, atomic_json, canonical,
    content_manifest, implementation_hashes, load_checkpoint, make_metadata,
    scenario_seed, select_device, timestamp)

MODES = ('zero_residual', 'full_policy', 'steering_only', 'torque_only')
CHECKPOINT_SHA = '902fc49aae60b9be6da2e69482f1365c31dc5b82facc2a20cc28b40bc9c3fac7'
SOLVER_SHA = '5f85c18b0e081b733682ba0a27710394d8bc6a76ff074331749de67d44994184'
SOLVER_PATH = Path('D:/Apps/Carsim_Trucksim_Prog/CarSim2024.1_Prog/Programs/solvers/carsim_64.dll')


def intervene(request, mode):
    action = np.asarray(request).copy()
    if mode not in MODES or action.shape != (4,) or not np.isfinite(action).all():
        raise ValueError('Expected a valid intervention mode and finite four-dimensional request')
    if np.any(np.abs(action) > 1.000001):
        raise ValueError('Actor request outside [-1, 1]')
    if mode == 'zero_residual':
        action[:] = 0
    elif mode == 'steering_only':
        action[:3] = 0
    elif mode == 'torque_only':
        action[3] = 0
    return action


def intervention_step(env, actor_request, mode):
    observation = env.observation().copy()
    request = intervene(actor_request, mode)
    next_state, reward, terminated, truncated, info = env.step(request)
    info.update(actor_request=np.asarray(actor_request).copy(),
                intervened_request=request.copy(), intervention_mode=mode,
                policy_observation=observation)
    return next_state, reward, terminated, truncated, info


class InterventionRecorder(EpisodeRecorder):
    """Keep the original schema and partial-fragment semantics; add audit arrays."""
    def save(self, path):
        path = super().save(path)
        with np.load(path, allow_pickle=False) as data:
            arrays = {name: data[name].copy() for name in data.files}
        infos = [row[0] for row in self.rows]
        for field in ('actor_request', 'intervened_request'):
            arrays[field] = np.array([i[field] for i in infos], dtype=np.float64).reshape(-1, 4)
        state_dim = len(infos[0]['policy_observation']) if infos else (
            len(self.terminal_fragment['info']['policy_observation']) if self.terminal_fragment else 38)
        arrays['policy_observation'] = np.array([i['policy_observation'] for i in infos], dtype=np.float32).reshape(-1, state_dim)
        arrays['intervention_mode'] = np.array([i['intervention_mode'] for i in infos], dtype=str)
        arrays['transition_dt_s'] = np.array([i['transition_dt_s'] for i in infos])
        for field in ('torque_limited', 'steering_limited', 'motor_saturated'):
            arrays[field] = np.array([i['allocation_constraints'][field] for i in infos], dtype=bool)
        temporary = path.with_name(path.name + '.intervention.tmp')
        with temporary.open('wb') as handle:
            np.savez_compressed(handle, **arrays)
        _replace(temporary, path)
        return path


class FrozenPolicy:
    """Use exactly the original deterministic action method, with actor only."""
    action = PredictiveSAC.action

    def __init__(self, cfg, device):
        from pycarsimlib.agent.network.mlp_policy_net import SACPolicyNet
        contract = observation_contract(cfg)
        self.device = torch.device(device)
        self.actor = SACPolicyNet(contract['state_dim'], cfg['training']['hidden_dim'],
                                  contract['action_dim'], 1.0, 'gelu').to(self.device)
        self.actor.eval().requires_grad_(False)
        self.updates = 0


def network_hash(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(canonical([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def native_identity(native, cfg):
    return dict(contract=native.contract, source_sha256=native.source_hash,
                solver_sha256=sha256(native.config['solver']),
                product_version=cfg['runtime']['product_version'])


def prepare(cfg, checkpoint):
    if sha256(checkpoint) != CHECKPOINT_SHA:
        raise ValueError('Checkpoint differs from the authorized frozen experiment')
    if Path(cfg['runtime']['solver_path']).resolve() != SOLVER_PATH.resolve():
        raise ValueError('Only the specified CarSim 2024.1 DLL is authorized')
    if cfg['runtime']['product_version'] != '2024.1' or sha256(SOLVER_PATH) != SOLVER_SHA:
        raise ValueError('CarSim solver identity differs from the original experiment')
    if cfg['vehicle']['mu'] != .9 or cfg['observation']['mode'] != 'predictive':
        raise ValueError('This diagnostic requires mu=0.9 and the original predictive actor')
    torch.set_num_threads(cfg['training']['threads'])
    random.seed(cfg['training']['seed'])
    np.random.seed(cfg['training']['seed'])
    torch.manual_seed(cfg['training']['seed'])
    device = select_device(cfg['runtime']['device'])
    predictor_device = select_device(cfg['runtime']['predictor_device'])
    rl_root = connect_rl(cfg['runtime']['rl_root'])
    package = Path(cfg['runtime']['predictor_package'])
    verify_package(package)
    synthetic = package / 'evaluation/local_finetune.json'
    if synthetic.exists() and json.loads(synthetic.read_text(encoding='utf-8')).get('synthetic'):
        raise ValueError('Synthetic predictor not permitted')
    from predictor import Predictor
    predictor = Predictor.load(package, device=predictor_device)
    predictor.model.eval().requires_grad_(False)
    sources = implementation_hashes(rl_root)
    package_identity = content_manifest(package)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved.get('schema') != SCHEMA or not saved.get('episode_boundary'):
        raise ValueError('Not an original complete stability checkpoint')
    resolved = resolve_database(cfg['runtime']['carsim_database'], cfg['runtime']['solver_path'],
                                cfg['runtime']['program_directory'])
    # Before opening the DLL, validate actual files, config, source and package.
    # Runtime I/O and environment contracts remain explicitly pending until native execution.
    provisional_native = copy.deepcopy(saved['metadata']['native'])
    provisional_native.update(source_sha256=sha256(resolved['expanded_run_file']),
                              solver_sha256=sha256(resolved['solver']), product_version='2024.1')
    provisional = make_metadata(cfg, saved['metadata']['environment'], provisional_native, sources, package_identity)
    overrides = assert_compatible(saved['metadata'], provisional, resume=False)
    policy = FrozenPolicy(cfg, device)
    policy.actor.load_state_dict(saved['agent']['actor'])
    policy.updates = int(saved['agent']['updates'])
    del saved
    before = dict(actor=network_hash(policy.actor), predictor=network_hash(predictor.model))
    with torch.inference_mode():
        action = policy.action(np.zeros(observation_contract(cfg)['state_dim'], dtype=np.float32), deterministic=True)
        with np.load(package / 'golden_io.npz', allow_pickle=False) as golden:
            prediction = predictor.predict(golden['history_y_si'][:1], golden['history_u_si'][:1], golden['future_u_si'][:1])
    if not np.isfinite(action).all() or not torch.isfinite(prediction).all():
        raise ValueError('Nonfinite frozen forward check')
    check = dict(status='static_check_passed', carsim_executed=False, device=device,
        predictor_device=predictor_device, checkpoint_sha256=CHECKPOINT_SHA,
        solver_sha256=SOLVER_SHA, resolved_native_files=resolved,
        original_source_hashes=sources, predictor_package=package_identity,
        evaluation_overrides=overrides, runtime_contract_verification='pending_native_session',
        new_sac_updates=0, predictor_updates=0, replay_object_created=False, optimizer_objects_created=False,
        entrypoint_sha256=sha256(__file__), network_hashes=before)
    return policy, predictor, sources, package_identity, check


def execute(args):
    cfg = load_config(args.config.resolve())
    if args.episodes < 1:
        raise ValueError('episodes must be positive')
    cfg['training']['episodes'] = args.episodes
    checkpoint = args.checkpoint.resolve()
    policy, predictor, sources, package_identity, preflight = prepare(cfg, checkpoint)
    if args.check:
        print(json.dumps(preflight, ensure_ascii=False), flush=True)
        return preflight
    if args.run_dir is None:
        raise ValueError('Native evaluation needs a new --run-dir')
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    (run / 'episodes').mkdir()
    (run / 'entrypoint').mkdir()
    shutil.copy2(__file__, run / 'entrypoint' / Path(__file__).name)
    shutil.copy2(args.config, run / 'entrypoint/config.yaml')
    atomic_json(run / 'preflight.json', preflight)
    atomic_json(run / 'config.json', dict(config=cfg, mode='evaluate', intervention=args.intervention,
        checkpoint=str(checkpoint), started_at=timestamp(), python=sys.version, torch=str(torch.__version__),
        device=preflight['device'], predictor_device=preflight['predictor_device']))
    atomic_json(run / 'intervention.json', dict(schema='stability_channel_intervention_v1',
        mode=args.intervention, insertion='normalized actor request -> mask -> original env.step -> original allocator',
        entrypoint=str(Path(__file__).resolve()), entrypoint_sha256=sha256(__file__),
        original_implementation_identity='integration.json/source_hashes; strict checkpoint comparison retained'))
    native = env = recorder = None
    error = close_error = None
    rows = []
    episode_number = 0
    start = time.monotonic()
    try:
        atomic_json(run / 'status.json', dict(status='initializing_native', checked_at=timestamp()))
        native = IsolatedCarsimManager(cfg['runtime']['carsim_database'], run / 'native', cfg['control']['max_steps'],
            initial_speed=cfg['control']['initial_speed_kph'], mu=cfg['vehicle']['mu'],
            work_root=cfg['runtime']['native_work_root'], solver_path=cfg['runtime']['solver_path'],
            program_directory=cfg['runtime']['program_directory'], product_version=cfg['runtime']['product_version'])
        env = StabilityEnv(native, predictor, cfg)
        metadata = make_metadata(cfg, env.contract, native_identity(native, cfg), sources, package_identity)
        # Full original compatibility check now uses the actual native I/O contract.
        restored = load_checkpoint(checkpoint, policy, metadata, resume=False)
        atomic_json(run / 'integration.json', metadata)
        atomic_json(run / 'evaluation.json', dict(**restored, new_sac_updates=0,
            original_checkpoint_compatibility_passed=True, runtime_contract_verification='passed'))
        for episode_number in range(1, args.episodes + 1):
            seed = scenario_seed(cfg['scenario']['seed'], episode_number - 1)
            state, reset_info = env.reset(seed=seed)
            recorder = InterventionRecorder()
            atomic_json(run / 'status.json', dict(status='running', episode=episode_number, episode_steps=0,
                intervention=args.intervention, checked_at=timestamp()))
            last_info = {}
            with torch.inference_mode():
                for attempt in range(cfg['control']['max_steps']):
                    request = policy.action(state, deterministic=True)
                    state, reward, terminated, truncated, info = intervention_step(env, request, args.intervention)
                    recorder.append(info, reward, terminated, truncated)
                    last_info = info
                    if (attempt + 1) % 100 == 0:
                        atomic_json(run / 'status.json', dict(status='running', episode=episode_number,
                            episode_steps=recorder.full_steps, intervention=args.intervention,
                            new_sac_updates=0, predictor_updates=0, checked_at=timestamp()))
                    if terminated or truncated:
                        break
            path = recorder.save(run / 'episodes' / f'episode_{episode_number:06d}.npz')
            row = dict(episode=episode_number, scenario_seed=seed, length=recorder.full_steps,
                intervention=args.intervention, termination_reason=last_info['termination_reason'],
                terminated=bool(terminated), truncated=bool(truncated), native_status=last_info['native_status'],
                valid_duration_s=recorder.full_steps * cfg['control']['dt'],
                actual_duration_s=float(native.t_current-reset_info['time']),
                initial_time_s=reset_info['time'], final_native_time_s=float(native.t_current),
                invalid_final_transition=not last_info['valid_transition'],
                recorded_reward_sum=float(sum(r[1] for r in recorder.rows)),
                terminal_fragment_reward=(recorder.terminal_fragment['reward'] if recorder.terminal_fragment else None),
                new_updates=0, predictor_updates=0, npz_sha256=sha256(path))
            rows.append(row)
            with (run / 'metrics.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(canonical(row) + '\n')
            print(json.dumps(row), flush=True)
            recorder = None
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        if recorder is not None:
            try:
                recorder.mark_interrupted('evaluation_exception')
                recorder.save(run / 'episodes' / f'episode_{episode_number:06d}_interrupted.npz')
            except BaseException as save_error:
                error['diagnostic_save_error'] = repr(save_error)
    finally:
        try:
            if env is not None:
                env.close()
            elif native is not None:
                native.close()
        except BaseException as exc:
            close_error = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
    after = dict(actor=network_hash(policy.actor), predictor=network_hash(predictor.model))
    freeze = dict(before=preflight['network_hashes'], after=after,
        actor_unchanged=after['actor'] == preflight['network_hashes']['actor'],
        predictor_unchanged=after['predictor'] == preflight['network_hashes']['predictor'],
        all_networks_eval=not policy.actor.training and not predictor.model.training,
        all_parameters_frozen=all(not p.requires_grad for m in (policy.actor, predictor.model) for p in m.parameters()),
        checkpoint_before=CHECKPOINT_SHA, checkpoint_after=sha256(checkpoint),
        checkpoint_unchanged=sha256(checkpoint) == CHECKPOINT_SHA,
        inherited_sac_updates=policy.updates, new_sac_updates=0, predictor_updates=0,
        optimizer_objects_created=False, replay_object_created=False,
        original_sources_unchanged=implementation_hashes(Path(cfg['runtime']['rl_root'])) == sources,
        predictor_package_unchanged=content_manifest(Path(cfg['runtime']['predictor_package'])) == package_identity,
        entrypoint_unchanged=sha256(__file__) == preflight['entrypoint_sha256'])
    atomic_json(run / 'freeze.json', freeze)
    required = ('actor_unchanged', 'predictor_unchanged', 'all_networks_eval', 'all_parameters_frozen',
                'checkpoint_unchanged', 'original_sources_unchanged', 'predictor_package_unchanged', 'entrypoint_unchanged')
    if not all(freeze[key] for key in required):
        error = dict(type='FreezeViolation', message='Frozen identity changed', previous_error=error)
    summary = dict(status='failed' if error or close_error else 'completed', mode='evaluate',
        intervention=args.intervention, episodes=len(rows), invocation_steps=sum(r['length'] for r in rows),
        new_sac_updates=0, predictor_updates=0, predictor_unchanged=freeze['predictor_unchanged'],
        native_closed=close_error is None, elapsed_seconds=time.monotonic()-start, checked_at=timestamp())
    if error or close_error:
        atomic_json(run / 'failure.json', dict(**summary, error=error, close_error=close_error))
    else:
        from stability_control.reporting import summarize_run
        atomic_json(run / 'results.json', summarize_run(run))
    atomic_json(run / 'summary.json', summary)
    atomic_json(run / 'status.json', summary)
    if error or close_error:
        raise RuntimeError(f'Evaluation failed; see {run / "failure.json"}')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--intervention', choices=MODES, required=True)
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--check', action='store_true', help='Static compatibility and frozen forward checks; no DLL session')
    return execute(parser.parse_args())


if __name__ == '__main__':
    main()
