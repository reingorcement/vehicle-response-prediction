"""Train/evaluate prediction-augmented SAC with the local rl_yuran project."""
import argparse
import json
from pathlib import Path
import random
import sys
import time
import traceback
import numpy as np
import torch
from predictor import Predictor
from .runtime import DEFAULT_PACKAGE, DEFAULT_RL_ROOT, ROOT, connect_rl, sha256, verify_package, write_json
from .environment import PredictiveEnv
from .episodes import EpisodeRecorder
from .sac import PredictiveSAC


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rl-root", type=Path, default=DEFAULT_RL_ROOT)
    p.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--carsim-db", type=Path)
    p.add_argument("--reference-csv", type=Path)
    p.add_argument("--initial-speed", type=float, default=30.0, help="Initial CarSim speed, km/h, in isolated run files")
    p.add_argument("--steering-limit-deg", type=float, default=81.0,
                   help="Steering wheel limit in degrees; current frozen-predictor stage permits at most 81")
    p.add_argument("--device", default="cpu")
    p.add_argument("--predictor-device", default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--max-steps", type=int, default=1500)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-starts", type=int, default=10000)
    p.add_argument("--random-steps", type=int, default=10000)
    p.add_argument("--capacity", type=int, default=300000)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--resume", type=Path, help="Restore actor/critics/optimizers/replay/RNG at an episode boundary")
    p.add_argument("--evaluate", type=Path, help="Deterministic evaluation checkpoint; no updates")
    p.add_argument("--smoke", action="store_true", help="Synthetic 2x80-step plumbing check; NOT a CarSim run")
    p.add_argument("--check", action="store_true", help="Verify local imports, package integrity and dimensions without CarSim")
    return p


def replay_state(buffer):
    if buffer.size() == 0:
        return None
    columns = zip(*buffer.buffer)
    return [torch.as_tensor(np.asarray(c), dtype=torch.float32) for c in columns]


def replace_checkpoint(temporary, path, *, timeout_s=5.0):
    """Keep both files intact while a Windows reader briefly prevents replacement."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            temporary.replace(path)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or time.monotonic() >= deadline:
                raise
            time.sleep(0.1)


def save_checkpoint(path, agent, metadata, total_steps, episodes):
    numpy_rng = np.random.get_state()
    state = {"schema": "predictive_sac_v1", "agent": agent.state_dict(), "metadata": metadata,
        "total_steps": total_steps, "episodes": episodes, "replay": replay_state(agent.buffer),
        "random_state": random.getstate(),
        "numpy_rng": (numpy_rng[0], numpy_rng[1].tolist(), numpy_rng[2], numpy_rng[3], numpy_rng[4]),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    replace_checkpoint(temporary, path)


def restore_checkpoint(path, agent, metadata, resume):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("schema") != "predictive_sac_v1" or state["metadata"] != metadata:
        raise ValueError("Checkpoint predictor, environment, action ranges, or local network sources differ")
    agent.load_state_dict(state["agent"])
    if resume:
        if state["replay"] is not None:
            for s, a, r, ns, done in zip(*(x.numpy() for x in state["replay"])):
                agent.buffer.add(s.copy(), a.copy(), float(r), ns.copy(), bool(done))
        random.setstate(state["random_state"])
        r = state["numpy_rng"]
        np.random.set_state((r[0], np.array(r[1], dtype=np.uint32), r[2], r[3], r[4]))
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["total_steps"], state["episodes"]


def main(argv=None):
    args = parser().parse_args(argv)
    # The native solver uses an isolated ASCII working directory; resolve CLI paths first.
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    if args.resume and args.evaluate:
        raise ValueError("Choose either --resume or --evaluate")
    if args.smoke:
        args.episodes, args.max_steps, args.hidden_dim = 2, 80, 32
        args.batch_size, args.learning_starts, args.random_steps = 16, 32, 24
        args.capacity, args.save_every = 512, 1
    for name in ("episodes", "max_steps", "hidden_dim", "batch_size", "capacity", "save_every", "threads"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if args.learning_starts < 0 or args.random_steps < 0:
        raise ValueError("Warmup counts cannot be negative")
    if not np.isfinite(args.steering_limit_deg) or not 0 < args.steering_limit_deg <= 81:
        raise ValueError("Current frozen-predictor configuration requires steering-limit-deg in (0, 81]")
    if args.capacity < max(args.batch_size, args.learning_starts):
        raise ValueError("capacity must cover batch-size and learning-starts")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    root = connect_rl(args.rl_root)
    package_hash = verify_package(args.package)
    predictor = Predictor.load(args.package, device=args.predictor_device)
    predictor.model.requires_grad_(False)
    network_files = ["pycarsimlib/agent/network/mlp_policy_net.py", "pycarsimlib/agent/network/mlp_value_net.py",
                     "pycarsimlib/agent/network/pytorch_utils.py", "pycarsimlib/agent/memory/replay_buffer.py"]
    source_hashes = {f: sha256(root / f) for f in network_files}
    source_hashes.update({f"integration/{p.name}": sha256(p)
                         for p in sorted((ROOT / "control_integration").glob("*.py"))})
    source_hashes["pycarsimlib/envs/circular_test0.py"] = sha256(root / "pycarsimlib/envs/circular_test0.py")
    if args.check:
        from pycarsimlib.envs.circular_test0 import CircularEnv
        agent = PredictiveSAC(30, device=args.device, hidden_dim=args.hidden_dim)
        action = agent.action(np.zeros(30, dtype=np.float32))
        with np.load(args.package / "golden_io.npz", allow_pickle=False) as g:
            prediction = predictor.predict(g["history_y_si"][:1], g["history_u_si"][:1], g["future_u_si"][:1])
        print({"rl_root": str(root), "weights_sha256": package_hash,
               "prediction_shape": list(prediction.shape), "actor_shape": list(action.shape),
               "carsim_executed": False, "environment_import": CircularEnv.__module__})
        return
    local_report = args.package / "evaluation/local_finetune.json"
    if local_report.is_file() and not args.smoke:
        if json.loads(local_report.read_text(encoding="utf-8")).get("synthetic"):
            raise ValueError("A predictor fine-tuned on synthetic smoke data cannot control CarSim")
    if args.run_dir is None:
        raise ValueError("Provide a new --run-dir; existing runs are never overwritten")
    if not args.smoke and not args.carsim_db:
        raise ValueError("Provide --carsim-db, or use --smoke for synthetic verification")
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    (run / "episodes").mkdir()
    config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(backend="synthetic_smoke" if args.smoke else "carsim",
                  predictor_mode="frozen", python=sys.version, torch=str(torch.__version__),
                  numpy=np.__version__, rl_root_resolved=str(root), source_hashes=source_hashes)
    write_json(run / "config.json", config)
    env = None
    try:
        if args.smoke:
            from .smoke_env import SmokeEnv
            base = SmokeEnv(predictor.model.norm.ymean.detach().cpu().numpy())
        else:
            from .carsim import create_carsim_env
            base = create_carsim_env(root, args.carsim_db, args.reference_csv, args.max_steps,
                                     runtime_dir=run / "native", initial_speed=args.initial_speed,
                                     steering_limit_deg=args.steering_limit_deg)
        try:
            env = PredictiveEnv(base, predictor)
        except BaseException:
            base.carsim_manager.close()
            raise
        metadata = {"task": "legacy_circle_v2", "contract": env.contract, "predictor_sha256": package_hash,
                    "source_hashes": source_hashes, "synthetic": args.smoke}
        if not args.smoke:
            metadata["native"] = dict(base.carsim_manager.contract,
                source_sha256=base.carsim_manager.source_hash, initial_speed=args.initial_speed,
                solver_sha256=sha256(base.carsim_manager.config["solver"]),
                reference_sha256=sha256(base.REF_PATH_PARAMS_FILE))
        write_json(run / "integration.json", metadata)
        agent = PredictiveSAC(env.state_dim, args.device, args.hidden_dim, capacity=args.capacity)
        total_steps, completed = 0, 0
        if args.resume or args.evaluate:
            total_steps, completed = restore_checkpoint(args.resume or args.evaluate, agent, metadata, bool(args.resume))
        inherited_updates = agent.updates
        if args.evaluate:
            total_steps, completed = 0, 0
        training = args.evaluate is None
        frozen_before = {k: v.detach().clone() for k, v in predictor.model.state_dict().items()}
        for index in range(args.episodes):
            state, _ = env.reset()
            recorder = EpisodeRecorder(synthetic=args.smoke)
            reward_sum, predicted_count, nmse_sum, valid_steps = 0.0, 0, 0.0, 0
            losses = {}
            for step in range(args.max_steps):
                if training and total_steps < args.random_steps:
                    action = np.random.uniform(-1, 1, 5).astype(np.float32)
                else:
                    action = agent.action(state, deterministic=not training)
                next_state, reward, terminated, info = env.step(action)
                truncated = step + 1 == args.max_steps and not terminated
                recorder.append(info, reward, terminated, truncated)
                if training and info.get("valid_transition", True):
                    # Time-limit truncation bootstraps from the real final observation.
                    agent.buffer.add(state.copy(), action.copy(), reward, next_state.copy(), terminated)
                    if agent.buffer.size() >= max(args.learning_starts, args.batch_size):
                        losses = agent.update(args.batch_size)
                if info["predicted_next_y"] is not None:
                    scale = predictor.model.norm.ystd.detach().cpu().numpy()
                    nmse_sum += float(np.square((info["predicted_next_y"] - info["next_y_si"]) / scale).mean())
                    predicted_count += 1
                if info.get("valid_transition", True):
                    reward_sum += reward
                    total_steps += 1
                    valid_steps += 1
                state = next_state
                if terminated or truncated:
                    break
            episode_number = completed + index + 1
            recorder.save(run / "episodes" / f"episode_{episode_number:06d}.npz")
            row = dict(episode=episode_number, total_steps=total_steps, length=valid_steps, reward=reward_sum,
                terminated=terminated, truncated=truncated, updates=agent.updates, predicted_steps=predicted_count,
                one_step_nmse=nmse_sum/predicted_count if predicted_count else None, **losses)
            with (run / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
            print(row, flush=True)
            if training and ((index+1) % args.save_every == 0 or index+1 == args.episodes):
                save_checkpoint(run / "last.pt", agent, metadata, total_steps, episode_number)
        unchanged = all(torch.equal(frozen_before[k], v) for k, v in predictor.model.state_dict().items())
        if not unchanged:
            raise RuntimeError("Frozen predictor weights unexpectedly changed")
        env.close()
        env = None
        write_json(run / "summary.json", dict(status="completed", backend=config["backend"],
            episodes=args.episodes, total_steps=total_steps, sac_updates=agent.updates-inherited_updates,
            inherited_sac_updates=inherited_updates,
            predictor_unchanged=unchanged, evaluation=not training, carsim_executed=not args.smoke,
            predictor_update_authorized=False, predictor_updates=0))
    except BaseException as error:
        write_json(run / "failure.json", {"type": type(error).__name__, "message": str(error),
                                          "traceback": traceback.format_exc()})
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
