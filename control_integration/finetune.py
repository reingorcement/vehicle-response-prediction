"""Supervised predictor fine-tuning on recorded real episodes, separated by episode."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from predictor import Predictor
from .episodes import load_episode
from .runtime import DEFAULT_PACKAGE, sha256, verify_package, write_json


class EpisodeWindows(Dataset):
    """Each target has y_t plus y_{t+1:t+25}; each history ends at t-1."""
    def __init__(self, paths, stride=5, allow_synthetic=False):
        if stride < 1:
            raise ValueError("stride must be positive")
        self.episodes, self.windows = [], []
        for path in paths:
            y, u = load_episode(path, allow_synthetic)
            episode = len(self.episodes)
            self.episodes.append((y, u))
            # len(u) is the final state index. Include the last legal terminal window.
            last = len(u) - 25
            if last < 20:
                continue
            times = sorted(set(range(20, last + 1, stride)) | {last})
            self.windows.extend((episode, t) for t in times)
        if not self.windows:
            raise ValueError("Each split needs at least one episode with >=45 transitions")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        episode, t = self.windows[index]
        y, u = self.episodes[episode]
        return u[t-20:t].copy(), y[t-20:t].copy(), u[t:t+25].copy(), y[t:t+26].copy()


def differentiable_rollout(model, past_u, past_y, future_u):
    z = model.encoder(past_u.contiguous(), past_y.contiguous())
    states = [z]
    for u in future_u.unbind(1):
        z = model.f(z, u)
        states.append(z)
    states = torch.stack(states, dim=1)
    b, t, _ = states.shape
    return model.h(states.reshape(b*t, -1)).reshape(b, t, 10)


def epoch_loss(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    context = torch.enable_grad() if optimizer is not None else torch.no_grad()
    with context:
        for up, yp, uf, target in loader:
            up, yp, uf, target = (x.to(device) for x in (up, yp, uf, target))
            prediction = differentiable_rollout(model, up, yp, uf)
            errors = ((prediction - target) / model.norm.ystd).square()
            # Match upstream training labels; choose best using future-only validation.
            loss = errors.mean() if optimizer is not None else errors[:, 1:].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite predictor loss")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            total += float(loss.detach()) * len(up)
            count += len(up)
    return total/count


def export_package(parent, destination, model, report):
    """New weights get new golden cases and metadata; upstream quality metrics are not reused."""
    def ignore(directory, names):
        return set(names) & {"weights.pt", "golden_io.npz", "SHA256SUMS.json", "evaluation", "__pycache__", "DEPLOYMENT.md",
                             "README.md", "DELIVERY_REPORT.md", "training_summary.json", "provenance.json",
                             "export_provenance.json", "package_environment.json", "requirements-server-full.txt",
                             "reproduce_metrics.py"}
    shutil.copytree(parent, destination, ignore=ignore)
    model = copy.deepcopy(model).cpu().eval()
    torch.save(model.state_dict(), destination / "weights.pt")
    predictor = Predictor(model)
    with np.load(parent / "golden_io.npz", allow_pickle=False) as source:
        golden = {k: source[k].copy() for k in source.files}
    golden["prediction"] = predictor.predict(golden["history_y_si"], golden["history_u_si"], golden["future_u_si"]).numpy()
    golden["prediction_50"] = predictor.predict(golden["history_y_si_50"], golden["history_u_si_50"], golden["future_u_si_50"]).numpy()
    golden["current"] = predictor.predict_current(predictor.encode(golden["history_y_si"], golden["history_u_si"])).numpy()
    np.savez_compressed(destination / "golden_io.npz", **golden)
    (destination / "evaluation").mkdir()
    write_json(destination / "evaluation/local_finetune.json", report)
    write_json(destination / "training_summary.json", report)
    write_json(destination / "export_provenance.json", {
        "kind": "local_episode_finetune", "parent_weights_sha256": report["parent_weights_sha256"],
        "synthetic": report["synthetic"], "torch": str(torch.__version__), "numpy": np.__version__})
    write_json(destination / "evaluation/limitations.json", {
        "closed_loop_validated": False, "synthetic": report["synthetic"],
        "note": "Parent model test metrics do not describe these weights. Golden IO is a serialization check, not a held-out quality test."})
    (destination / "DEPLOYMENT.md").write_text(
        "Local supervised fine-tune. See evaluation/local_finetune.json and evaluation/limitations.json.\n"
        "Uses the unchanged v5.1 SI, timing, history and final-action contract in signal_contract.json.\n"
        "Do not reuse a SAC checkpoint trained with another predictor hash. Retrain that policy.\n",
        encoding="utf-8")
    checks = {p.relative_to(destination).as_posix(): sha256(p) for p in sorted(destination.rglob("*")) if p.is_file()}
    write_json(destination / "SHA256SUMS.json", checks)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow-synthetic", action="store_true", help="ONLY for pipeline smoke tests")
    args = p.parse_args(argv)
    if min(args.epochs, args.patience, args.batch_size, args.stride) < 1 or args.lr <= 0:
        raise ValueError("Training parameters must be positive")
    if not 0 < args.val_fraction < 1:
        raise ValueError("val-fraction must be between zero and one")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    parent_hash = verify_package(args.package)
    paths = sorted(args.data_dir.resolve().glob("*.npz"))
    if len(paths) < 2:
        raise ValueError("At least two complete episodes required for disjoint train/validation sets")
    # Deduplicate by signal contents, not compressed-file bytes/metadata.
    fingerprints = {}
    import hashlib
    for path in paths:
        y, u = load_episode(path, args.allow_synthetic)
        fingerprint = hashlib.sha256(y.tobytes()+u.tobytes()).hexdigest()
        if fingerprint in fingerprints:
            raise ValueError(f"Duplicate episodes: {fingerprints[fingerprint]} and {path}")
        fingerprints[fingerprint] = path
    rng = np.random.default_rng(args.seed)
    rng.shuffle(paths)
    nval = min(len(paths)-1, max(1, round(len(paths)*args.val_fraction)))
    val_paths, train_paths = paths[:nval], paths[nval:]
    train_data = EpisodeWindows(train_paths, args.stride, args.allow_synthetic)
    val_data = EpisodeWindows(val_paths, 25, args.allow_synthetic)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    manifest = {"parent_weights_sha256": parent_hash, "train": [str(x) for x in train_paths],
        "validation": [str(x) for x in val_paths], "files": {str(x): sha256(x) for x in paths},
        "train_windows": len(train_data), "validation_windows": len(val_data),
        "normalization": "frozen parent training statistics", "synthetic": args.allow_synthetic,
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    write_json(run / "manifest.json", manifest)
    model = Predictor.load(args.package, args.device).model
    model.requires_grad_(True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    initial = epoch_loss(model, val_loader, args.device)
    best, best_epoch, stale = initial, 0, 0
    def snapshot(epoch):
        return {"model": copy.deepcopy(model.state_dict()), "optimizer": copy.deepcopy(optimizer.state_dict()),
                "epoch": epoch, "validation_nmse": best}
    best_state = snapshot(0)
    with (run / "metrics.jsonl").open("w", encoding="utf-8") as handle:
        for epoch in range(1, args.epochs+1):
            training = epoch_loss(model, train_loader, args.device, optimizer)
            validation = epoch_loss(model, val_loader, args.device)
            row = {"epoch": epoch, "train_nmse_26": training, "validation_nmse_25": validation}
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
            print(row, flush=True)
            if validation < best:
                best, best_epoch, stale = validation, epoch, 0
                best_state = snapshot(epoch)
            else:
                stale += 1
            if stale >= args.patience:
                break
    torch.save(best_state, run / "best.pt")
    model.load_state_dict(best_state["model"])
    report = dict(manifest, initial_validation_nmse=initial, best_validation_nmse=best,
                  best_epoch=best_epoch, completed_epochs=epoch, improved=best < initial,
                  parent_metrics_applicable=False, normalization_changed=False)
    export_package(args.package.resolve(), run / "package", model, report)
    write_json(run / "summary.json", report)


if __name__ == "__main__":
    main()
