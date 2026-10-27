"""Continue the frozen v5.1 best checkpoint with native deepSI fit.

The parent run is read-only. Selection uses the same validation windows only.
The epoch-boundary sampler adapter restores the original permutation stream.
"""
from pathlib import Path
import argparse
import functools
import json
import os
import random
import shutil
import subprocess
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import cloudpickle
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predictor.data import ROOT, load, native_data, validation_data, stats, write_json, sha256_file
from predictor.model import VehicleSUBNET, configuration
import deepSI.fitting as fitting


def resumed_batcher(*arrays, batch_size=256, seed=42, device=None, indices=None, completed_epochs=0):
    """Native shuffle/drop-last semantics, advanced to an epoch boundary."""
    rng = np.random.default_rng(seed)
    if indices is None:
        indices = np.arange(arrays[0].shape[0])
    assert all(a.shape[0] == arrays[0].shape[0] for a in arrays)
    assert 0 < batch_size <= len(indices)
    for _ in range(completed_epochs):
        rng.permutation(indices)
    while True:
        perm = rng.permutation(indices)
        for start in range(0, len(indices) - batch_size + 1, batch_size):
            ids = perm[start:start + batch_size]
            yield tuple(a[ids].to(device) for a in arrays)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parent', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    parent = ROOT / 'runs' / args.parent
    run = ROOT / 'runs' / args.run
    run.mkdir(parents=True, exist_ok=False)
    pc = json.loads((parent / 'model_config.json').read_text())
    ps = json.loads((parent / 'training_summary.json').read_text())
    provenance = json.loads((parent / 'provenance.json').read_text())
    norm = json.loads((parent / 'normalization.json').read_text())
    parent_row = next(r for r in map(json.loads, (parent / 'validation.jsonl').read_text().splitlines())
                      if r['step'] == ps['best_step'])
    assert sha256_file(parent / 'best.pt') == ps['best_sha256']
    assert sha256_file(Path(provenance['manifest'])) == provenance['manifest_sha256']
    assert sha256_file(parent / 'data_selection.json') == provenance['selection_sha256']
    for name, expected in provenance['source_sha256'].items():
        # The released API gained input-contract checks after the parent training;
        # training depends on these two unchanged numerical/data modules.
        if name in ('predictor/model.py', 'predictor/data.py'):
            assert sha256_file(ROOT / name) == expected, f'Changed model/data source: {name}'
    assert ps['best_step'] % pc['updates_per_epoch'] == 0
    epoch_offset = ps['best_step'] // pc['updates_per_epoch']
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print('Verifying unchanged manifest, normalization and validation anchors', flush=True)
    episodes, parts = load(provenance['manifest'], verify=True, selection=parent / 'data_selection.json')
    assert stats(parts) == norm, 'Training normalization changed'
    train = native_data(parts, 'train')
    val, positions = validation_data(parts, stride=pc['validation_stride'])
    assert positions == json.loads((parent / 'validation_windows.json').read_text())
    assert [p['id'] for p in parts if p['split'] == 'train'] == provenance['training_index_ids']
    windows = sum(len(range(0, len(d.u) - 45, pc['train_stride'])) for d in train)
    assert windows == pc['train_windows']
    for name in ['normalization.json', 'data_selection.json', 'validation_windows.json']:
        shutil.copy2(parent / name, run / name)
    model = VehicleSUBNET(norm).to(args.device)
    assert configuration(model)['deepSI_commit'] == pc['deepSI_commit']
    state = torch.load(parent / 'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    # Only trusted, locally generated native checkpoints are deserialized here.
    matches = []
    for path in sorted((parent / 'native_checkpoints').glob('*.pth')):
        with path.open('rb') as f:
            checkpoint = cloudpickle.load(f)
        saved = checkpoint['best_model'].state_dict()
        if saved.keys() == state.keys() and all(torch.equal(saved[k].cpu(), state[k]) for k in state):
            matches.append((path, checkpoint))
    if len(matches) != 1:
        raise ValueError('Expected one native checkpoint matching the exact parent best weights')
    checkpoint_path, checkpoint = matches[0]
    optimizer_state = checkpoint['best_optimizer_state']
    assert {int(v['step']) for v in optimizer_state['state'].values()} == {ps['best_step']}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    optimizer.load_state_dict(optimizer_state)
    for group in optimizer.param_groups:
        group['lr'] = 1e-4
    frequency = 5 if args.smoke else pc['updates_per_epoch']
    nits = 5 if args.smoke else 50 * pc['updates_per_epoch']
    config = dict(pc, learning_rate=1e-4, max_epochs=50, patience_epochs=10, max_updates=nits,
                  device=args.device, smoke=args.smoke, parent_run=args.parent,
                  parent_best_step=ps['best_step'], parent_best_epoch=epoch_offset,
                  optimizer_resume='Exact parent best Adam moments; learning rate changed after load',
                  sampler_resume=f'Seed 42 native permutations advanced by {epoch_offset} complete epochs',
                  promotion_rule='Select minimum validation future25 NMSE; promote only if strictly better '
                                 'than parent and both beta/AVz future25 NMSE are no greater than parent')
    write_json(run / 'model_config.json', config)
    write_json(run / 'continuation_protocol.json', {
        'parent_run': str(parent), 'parent_best_sha256': ps['best_sha256'],
        'native_resume_sha256': sha256_file(checkpoint_path), 'parent_validation': parent_row,
        'learning_rate': 1e-4, 'max_epochs': 50, 'patience_epochs': 10,
        'promotion_rule': config['promotion_rule'], 'test_used_for_selection': False,
        'normalization_recomputed_for_invariance_check_only': True,
        'frozen_normalization_sha256': sha256_file(run / 'normalization.json')})
    write_json(run / 'provenance.json', dict(provenance, parent_run=str(parent),
        parent_best_sha256=ps['best_sha256'], native_resume_sha256=sha256_file(checkpoint_path),
        source_sha256={str(p.relative_to(ROOT)): sha256_file(p)
                       for sub in ['predictor', 'scripts'] for p in (ROOT / sub).glob('*.py')}))
    (run / 'requirements-lock.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    fitting.data_batcher = functools.partial(resumed_batcher, completed_epochs=epoch_offset)
    native_dir = run / 'native_checkpoints'
    native_dir.mkdir()
    fitting.get_checkpoint_dir = lambda: str(native_dir)
    fitting.tqdm = functools.partial(fitting.tqdm, disable=True)
    history = []
    best = float('inf')
    best_step = 0
    start = time.monotonic()

    def validation(m, *arrays):
        nonlocal best, best_step
        total = torch.zeros(10, device=args.device, dtype=torch.float64)
        current = torch.zeros_like(total)
        count = 0
        for i in range(0, len(arrays[0]), 512):
            up, yp, uf, yf = [a[i:i + 512] for a in arrays]
            errors = ((m(up, yp, uf) - yf) / m.norm.ystd) ** 2
            total += errors[:, 1:].double().sum((0, 1))
            current += errors[:, 0].double().sum(0)
            count += len(up)
        per_state = (total / (count * 25)).cpu().numpy()
        value = float(per_state.mean())
        step = len(history) * frequency
        if not np.isfinite(per_state).all():
            raise FloatingPointError('Nonfinite validation')
        if step == 0:
            np.testing.assert_allclose(per_state, parent_row['per_state_nmse'], rtol=1e-6, atol=1e-10)
            write_json(run / 'preflight.json', {'passed': True, 'training_stats_match': True,
                'validation_anchors_match': True, 'weights_and_adam_step_match': ps['best_step'],
                'starting_validation_matches_parent': True, 'initial_per_state_nmse': per_state})
        improved = value < best
        row = {'step': step, 'epoch': step / pc['updates_per_epoch'],
               'cumulative_step': ps['best_step'] + step,
               'cumulative_epoch': epoch_offset + step / pc['updates_per_epoch'],
               'future_nmse': value, 'current_nmse': float((current / count).mean()),
               'per_state_nmse': per_state.tolist(), 'beta_nmse': float(per_state[2]),
               'avz_nmse': float(per_state[5]), 'seconds': time.monotonic() - start, 'improved': improved}
        history.append(row)
        with (run / 'validation.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
        torch.save(m.state_dict(), run / 'last.pt')
        if improved:
            best, best_step = value, step
            torch.save(m.state_dict(), run / 'best.pt')
            torch.save({'model': m.state_dict(), 'optimizer': optimizer.state_dict(),
                        'step': ps['best_step'] + step}, run / 'resume_best.pt')
        print(json.dumps(row), flush=True)
        if step - best_step >= 10 * pc['updates_per_epoch'] and not args.smoke:
            raise KeyboardInterrupt('validation patience exhausted')
        return torch.tensor(value, device=args.device)

    result = fitting.fit(model, train, val, n_its=nits, T=26, batch_size=pc['batch_size'],
                         stride=pc['train_stride'], val_freq=frequency, optimizer=optimizer,
                         device=args.device, val_fun=validation)
    torch.save(result['last_model'].state_dict(), run / 'last.pt')
    torch.save({'model': result['last_model'].state_dict(), 'optimizer': result['last_optimizer_state'],
                'step': history[-1]['cumulative_step']}, run / 'resume_last.pt')
    winner = next(r for r in history if r['step'] == best_step)
    promote = (not args.smoke and best < parent_row['future_nmse']
               and winner['beta_nmse'] <= parent_row['beta_nmse']
               and winner['avz_nmse'] <= parent_row['avz_nmse'])
    write_json(run / 'promotion_decision.json', {'promote': promote, 'test_used_for_selection': False,
        'rule': config['promotion_rule'], 'parent': parent_row, 'candidate': winner,
        'candidate_sha256': sha256_file(run / 'best.pt'),
        'decision_stage': 'After validation selection and before any continued-model test evaluation'})
    write_json(run / 'training_summary.json', {'best_future_nmse': best, 'best_step': best_step,
        'best_cumulative_epoch': winner['cumulative_epoch'], 'best_cumulative_step': winner['cumulative_step'],
        'last_step': history[-1]['step'], 'epochs_completed': history[-1]['epoch'],
        'elapsed_seconds': time.monotonic() - start, 'parent_best_epoch': epoch_offset,
        'stop_reason': 'smoke_complete' if args.smoke else ('patience_10' if history[-1]['step'] < nits else 'budget_50_epochs'),
        'best_sha256': sha256_file(run / 'best.pt'), 'promote': promote})
    np.savez(run / 'learning_curve.npz', train_nrms=result['NRMS_train'],
             val_nrms=result['NRMS_val'], steps=result['it_counter'])
    print('FINISHED', run, 'promote=', promote, flush=True)


if __name__ == '__main__':
    main()
