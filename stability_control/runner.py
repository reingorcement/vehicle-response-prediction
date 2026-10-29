"""Explicit train/evaluate/baseline entrypoints for Python + native CarSim.

The default mode is an import/forward check. Only ``--mode train`` can call an
optimizer. Training checkpoints are resumable only at complete episode boundaries.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import signal
import sys
import time
import traceback

import numpy as np
import torch

from control_integration.runtime import ROOT, connect_rl, sha256, verify_package
from control_integration.sac import PredictiveSAC
from control_integration.train import replace_checkpoint


SCHEMA = "stability_sac_v1"


def timestamp():
    return datetime.now().astimezone().isoformat()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    replace_checkpoint(temporary, path)


def content_manifest(directory):
    """Content identity survives moving a deployment to another Windows directory."""
    directory = Path(directory)
    entries = {p.relative_to(directory).as_posix(): sha256(p) for p in sorted(directory.rglob("*"))
               if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    if not entries:
        raise ValueError(f"No package files in {directory}")
    return dict(sha256=hashlib.sha256(canonical(entries).encode("utf-8")).hexdigest(), files=entries)


def implementation_hashes(rl_root, project_root=ROOT):
    project_root, rl_root = Path(project_root), Path(rl_root)
    files = {p.relative_to(project_root).as_posix(): sha256(p)
             for p in sorted((project_root / "stability_control").glob("*.py"))}
    for relative in ("control_integration/native.py", "control_integration/signals.py",
                     "control_integration/sac.py", "control_integration/train.py",
                     "control_integration/runtime.py", "predictor/api.py", "predictor/model.py"):
        files[relative] = sha256(project_root / relative)
    for source in sorted((project_root / "vendor/deepSI/deepSI").rglob("*.py")):
        files[source.relative_to(project_root).as_posix()] = sha256(source)
    required = ("pycarsimlib/agent/network/mlp_policy_net.py", "pycarsimlib/agent/network/mlp_value_net.py",
                "pycarsimlib/agent/network/pytorch_utils.py", "pycarsimlib/agent/memory/replay_buffer.py",
                "pycarsimlib/models/normal_vehicle.py", "pycarsimlib/logger.py",
                "pycarsimlib/__init__.py", "pycarsimlib/agent/__init__.py",
                "pycarsimlib/agent/network/__init__.py", "pycarsimlib/agent/network/latent_decoder.py",
                "pycarsimlib/agent/memory/__init__.py", "pycarsimlib/models/__init__.py")
    for relative in required:
        files["rl_yuran/" + relative] = sha256(rl_root / relative)
    return files


def make_metadata(cfg, env_contract, native_identity, source_hashes, predictor_identity):
    """Policy identity excludes deployment paths, devices and the requested run length."""
    task = {key: copy.deepcopy(value) for key, value in cfg.items()
            if key not in ("runtime", "training") and not key.startswith("_")}
    resume_settings = {key: value for key, value in cfg["training"].items()
                       if key not in ("episodes", "save_every")}
    return dict(schema=SCHEMA, task=task, environment=copy.deepcopy(env_contract),
                native=copy.deepcopy(native_identity), source_hashes=dict(source_hashes),
                predictor_package=copy.deepcopy(predictor_identity), resume_settings=resume_settings)


def assert_compatible(saved, expected, *, resume):
    left, right = copy.deepcopy(saved), copy.deepcopy(expected)
    overrides = {}
    if not resume:
        left.pop("resume_settings", None)
        right.pop("resume_settings", None)
        # Evaluation may deliberately change the maneuver, start speed or road friction.
        # Policy semantics, controllers, rewards, termination and physical geometry remain fixed.
        experiment_paths = (("scenario",), ("control", "max_steps"),
                            ("control", "initial_speed_kph"), ("vehicle", "mu"))
        for path in experiment_paths:
            old, new = left["task"], right["task"]
            for key in path[:-1]:
                old, new = old[key], new[key]
            previous, current = old.pop(path[-1]), new.pop(path[-1])
            if previous != current:
                overrides[".".join(path)] = dict(training=previous, evaluation=current)
    if left != right:
        different = sorted(key for key in set(left) | set(right) if left.get(key) != right.get(key))
        raise ValueError("Stability checkpoint is incompatible: " + ", ".join(different))
    return overrides


def scenario_seed(base_seed, episode_index):
    """Scenario draws are independent of replay sampling and policy RNG consumption."""
    return int(np.random.SeedSequence([int(base_seed), int(episode_index)]).generate_state(1)[0])


def replay_snapshot(buffer):
    if buffer.size() == 0:
        return None
    return [torch.as_tensor(np.asarray(column), dtype=torch.float32)
            for column in zip(*buffer.buffer)]


def save_checkpoint(path, agent, metadata, *, total_steps, completed_episodes):
    rng = np.random.get_state()
    state = dict(schema=SCHEMA, metadata=metadata, agent=agent.state_dict(),
                 replay=replay_snapshot(agent.buffer), total_steps=int(total_steps),
                 completed_episodes=int(completed_episodes), scenario_episode_index=int(completed_episodes),
                 random_state=random.getstate(),
                 numpy_rng=(rng[0], rng[1].tolist(), rng[2], rng[3], rng[4]),
                 torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                 saved_at=timestamp(), episode_boundary=True)
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    replace_checkpoint(temporary, path)


def load_checkpoint(path, agent, metadata, *, resume):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("schema") != SCHEMA or not state.get("episode_boundary"):
        raise ValueError("Use a complete stability_sac_v1 episode-boundary checkpoint; legacy circular checkpoints are incompatible")
    overrides = assert_compatible(state["metadata"], metadata, resume=resume)
    if resume:
        agent.load_state_dict(state["agent"])
        if agent.buffer.size():
            raise ValueError("Restore requires an empty replay buffer")
        if state["replay"] is not None:
            for s, a, r, ns, terminal in zip(*(column.numpy() for column in state["replay"])):
                agent.buffer.add(s.copy(), a.copy(), float(r), ns.copy(), bool(terminal))
        random.setstate(state["random_state"])
        rng = state["numpy_rng"]
        np.random.set_state((rng[0], np.array(rng[1], dtype=np.uint32), rng[2], rng[3], rng[4]))
        torch.set_rng_state(state["torch_rng"])
        # Device count can change when a checkpoint moves from a workstation to a server.
        if torch.cuda.is_available():
            for index, value in enumerate(state["cuda_rng"][:torch.cuda.device_count()]):
                torch.cuda.set_rng_state(value, device=index)
    else:
        # Evaluation imports policy weights only, with local episode/step counters starting at zero.
        agent.actor.load_state_dict(state["agent"]["actor"])
        agent.updates = int(state["agent"]["updates"])
    return dict(total_steps=int(state["total_steps"]),
                completed_episodes=int(state["completed_episodes"]),
                inherited_updates=int(state["agent"]["updates"]),
                evaluation_overrides=overrides,
                policy_training_context=copy.deepcopy(state["metadata"]["task"]))


def select_device(requested):
    resolved = ("cuda:0" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    device = torch.device(resolved)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {resolved}, but CUDA is unavailable")
    torch.zeros(1, device=device)  # Also checks an invalid CUDA ordinal / incompatible runtime.
    return str(device)


def create_agent(state_dim, action_dim, cfg, device):
    training = cfg["training"]
    return PredictiveSAC(state_dim, device=device, action_dim=action_dim,
        **{key: training[key] for key in ("hidden_dim", "actor_lr", "critic_lr", "alpha_lr", "gamma", "tau", "capacity")})


def policy_step(agent, state, *, mode, total_steps, random_steps, action_dim):
    if mode == "baseline":
        return np.zeros(action_dim, dtype=np.float32)
    if mode == "train" and total_steps < random_steps:
        return np.random.uniform(-1, 1, action_dim).astype(np.float32)
    return agent.action(state, deterministic=mode != "train")


def record_training_transition(agent, cfg, mode, state, action, reward, next_state, terminated, info):
    if mode != "train" or not info.get("valid_transition", True):
        return {}
    agent.buffer.add(state.copy(), action.copy(), float(reward), next_state.copy(), bool(terminated))
    train = cfg["training"]
    if agent.buffer.size() >= max(train["batch_size"], train["learning_starts"]):
        return agent.update(train["batch_size"])
    return {}


class BoundaryStop:
    def __init__(self):
        self.requested = False
        self.previous = {}

    def _request(self, *_):
        self.requested = True
        print("Stop requested; finishing this episode and saving at its boundary.", flush=True)

    def install(self):
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            sig = getattr(signal, name, None)
            if sig is not None:
                try:
                    self.previous[sig] = signal.signal(sig, self._request)
                except ValueError:  # A programmatic caller may run outside the main thread.
                    pass

    def restore(self):
        for sig, previous in self.previous.items():
            signal.signal(sig, previous)


def parser(default_mode="check"):
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", type=Path, required=True)
    result.add_argument("--run-dir", type=Path)
    result.add_argument("--mode", choices=("check", "baseline", "train", "evaluate"), default=default_mode)
    result.add_argument("--checkpoint", type=Path, help="Train: resume all state; evaluate: load policy only")
    result.add_argument("--episodes", type=int, help="Number of additional episodes for this invocation")
    result.add_argument("--max-steps", type=int)
    result.add_argument("--device")
    result.add_argument("--native-check", action="store_true", help="Explicitly run baseline CarSim episodes without an actor or parameter updates")
    return result


def main(argv=None, *, default_mode="check", allowed_modes=None):
    args = parser(default_mode).parse_args(argv)
    if allowed_modes is not None and args.mode not in allowed_modes:
        raise ValueError(f"This entrypoint does not permit mode={args.mode}")
    if args.native_check:
        if args.mode not in ("check", "baseline") or args.checkpoint:
            raise ValueError("--native-check is a baseline check, not training or checkpoint evaluation")
        args.mode = "baseline"
        args.episodes = 1 if args.episodes is None else args.episodes
        args.max_steps = 80 if args.max_steps is None else args.max_steps
    if args.mode != "check" and args.run_dir is None:
        raise ValueError("Provide a new --run-dir for CarSim execution")
    if args.mode == "evaluate" and args.checkpoint is None:
        raise ValueError("Evaluation requires --checkpoint")
    if args.checkpoint and args.mode not in ("train", "evaluate"):
        raise ValueError("A checkpoint is only valid with explicit train or evaluate mode")
    from .config import load_config, validate_config
    cfg = load_config(args.config.resolve())
    if args.mode in ("evaluate", "baseline") and args.episodes is None:
        args.episodes = 20
    if args.episodes is not None:
        cfg["training"]["episodes"] = args.episodes
    if args.max_steps is not None:
        cfg["control"]["max_steps"] = args.max_steps
    if args.device is not None:
        cfg["runtime"]["device"] = args.device
    validate_config(cfg)
    if args.mode != "check" and cfg["runtime"]["carsim_database"] is None:
        raise ValueError("Set runtime.carsim_database in the configuration before native CarSim execution")
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    run = args.run_dir.resolve() if args.run_dir else None
    training = cfg["training"]
    torch.set_num_threads(training["threads"])
    random.seed(training["seed"])
    np.random.seed(training["seed"])
    torch.manual_seed(training["seed"])
    device = select_device(cfg["runtime"]["device"])
    predictor_device = select_device(cfg["runtime"]["predictor_device"])
    rl_root = connect_rl(cfg["runtime"]["rl_root"])
    package = Path(cfg["runtime"]["predictor_package"])
    weights_sha = verify_package(package)
    synthetic_report = package / "evaluation/local_finetune.json"
    if synthetic_report.is_file() and json.loads(synthetic_report.read_text(encoding="utf-8")).get("synthetic"):
        raise ValueError("A synthetic-data predictor cannot be used in the stability controller")
    from predictor import Predictor
    from .environment import StabilityEnv, observation_contract
    predictor = Predictor.load(package, device=predictor_device)
    predictor.model.requires_grad_(False)
    predictor.model.eval()
    before = {key: value.detach().clone() for key, value in predictor.model.state_dict().items()}
    if args.mode == "check":
        contract = observation_contract(cfg)
        agent = create_agent(contract["state_dim"], contract["action_dim"], cfg, device)
        action = agent.action(np.zeros(contract["state_dim"], dtype=np.float32), deterministic=True)
        with np.load(package / "golden_io.npz", allow_pickle=False) as golden:
            prediction = predictor.predict(golden["history_y_si"][:1], golden["history_u_si"][:1], golden["future_u_si"][:1])
        if not np.isfinite(action).all() or not bool(torch.isfinite(prediction).all().item()):
            raise FloatingPointError("Nonfinite policy/predictor output during check")
        if not all(torch.equal(before[key], value) for key, value in predictor.model.state_dict().items()):
            raise RuntimeError("Frozen predictor parameters changed during check")
        result = dict(status="check_passed", carsim_executed=False, sac_updates=0, predictor_updates=0,
            device=device, predictor_device=predictor_device, state_dim=contract["state_dim"],
            action_dim=contract["action_dim"], action_finite=bool(np.isfinite(action).all()),
            prediction_shape=list(prediction.shape), predictor_weights_sha256=weights_sha)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return result

    run.mkdir(parents=True, exist_ok=False)
    (run / "episodes").mkdir()
    atomic_json(run / "config.json", dict(config=cfg, mode=args.mode, checkpoint=str(checkpoint) if checkpoint else None,
        device=device, predictor_device=predictor_device, python=sys.version, torch=str(torch.__version__),
        numpy=np.__version__, started_at=timestamp()))
    native = env = agent = recorder = None
    stop = BoundaryStop()
    stop.install()
    error = close_error = None
    total_steps = completed = inherited_updates = local_steps = local_episodes = 0
    episode_number = 1
    stop_seen = False
    start = time.monotonic()
    metadata = None
    metrics = []
    try:
        from control_integration.native import IsolatedCarsimManager
        from .recording import EpisodeRecorder
        native_options = {target: cfg["runtime"].get(source) for target, source in
            (("work_root", "native_work_root"), ("solver_path", "solver_path"),
             ("program_directory", "program_directory"), ("product_version", "product_version"))
            if cfg["runtime"].get(source) is not None}
        native = IsolatedCarsimManager(cfg["runtime"]["carsim_database"], run / "native", cfg["control"]["max_steps"],
            initial_speed=cfg["control"]["initial_speed_kph"], mu=cfg["vehicle"].get("mu", 0.9), **native_options)
        env = StabilityEnv(native, predictor, cfg)
        identity = dict(contract=native.contract, source_sha256=native.source_hash,
                        solver_sha256=sha256(native.config["solver"]),
                        product_version=cfg["runtime"]["product_version"])
        metadata = make_metadata(cfg, env.contract, identity, implementation_hashes(rl_root), content_manifest(package))
        atomic_json(run / "integration.json", metadata)
        if args.mode != "baseline":
            agent = create_agent(env.state_dim, env.action_dim, cfg, device)
            if checkpoint:
                restored = load_checkpoint(checkpoint, agent, metadata, resume=args.mode == "train")
                inherited_updates = restored["inherited_updates"]
                if args.mode == "train":
                    total_steps, completed = restored["total_steps"], restored["completed_episodes"]
                else:
                    atomic_json(run / "evaluation.json", dict(
                        inherited_sac_updates=inherited_updates, new_sac_updates=0,
                        training_context=restored["policy_training_context"],
                        evaluation_overrides=restored["evaluation_overrides"]))
        for index in range(training["episodes"]):
            if stop.requested or (run / "STOP").exists():
                stop_seen = True
                break
            episode_number = completed + 1
            seed_index = completed if args.mode == "train" else local_episodes
            seed = scenario_seed(cfg["scenario"]["seed"], seed_index)
            state, reset_info = env.reset(seed=seed)
            recorder = EpisodeRecorder()
            reward_sum, episode_steps = 0.0, 0
            losses = {}
            terminated = truncated = False
            last_info = {}
            last_heartbeat = 0.0
            for attempt in range(cfg["control"]["max_steps"]):
                action = policy_step(agent, state, mode=args.mode, total_steps=total_steps,
                    random_steps=training["random_steps"], action_dim=env.action_dim)
                next_state, reward, terminated, truncated, info = env.step(action)
                if attempt + 1 == cfg["control"]["max_steps"] and not terminated:
                    truncated = True
                recorder.append(info, reward, terminated, truncated)
                losses = record_training_transition(agent, cfg, args.mode, state, action, reward, next_state, terminated, info) or losses
                if info.get("valid_transition", True):
                    reward_sum += float(reward)
                    total_steps += 1
                    local_steps += 1
                    episode_steps += 1
                state, last_info = next_state, info
                now = time.monotonic()
                if now - last_heartbeat >= 10 or attempt % 100 == 0:
                    atomic_json(run / "status.json", dict(status="running", checked_at=timestamp(), mode=args.mode,
                        episode=episode_number, completed_episodes=completed, episode_steps=episode_steps,
                        total_steps=total_steps, invocation_steps=local_steps,
                        sac_updates=0 if agent is None else agent.updates,
                        new_sac_updates=0 if agent is None else agent.updates-inherited_updates,
                        predictor_updates=0, stop_requested=stop.requested or (run / "STOP").exists()))
                    last_heartbeat = now
                if terminated or truncated:
                    break
            recorder.save(run / "episodes" / f"episode_{episode_number:06d}.npz")
            row = dict(episode=episode_number, scenario_seed=seed, length=episode_steps, total_steps=total_steps,
                invocation_steps=local_steps, reward=reward_sum, terminated=bool(terminated), truncated=bool(truncated),
                termination_reason=str(last_info.get("termination_reason", "unknown")),
                updates=0 if agent is None else agent.updates,
                new_updates=0 if agent is None else agent.updates-inherited_updates,
                invalid_final_transition=not last_info.get("valid_transition", True), **losses)
            with (run / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(canonical(row) + "\n")
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
            metrics.append(row)
            completed += 1
            local_episodes += 1
            recorder = None
            stop_seen = stop.requested or (run / "STOP").exists()
            if args.mode == "train" and (local_episodes % training["save_every"] == 0 or stop_seen or index+1 == training["episodes"]):
                save_checkpoint(run / "last.pt", agent, metadata, total_steps=total_steps, completed_episodes=completed)
            if stop_seen:
                break
        if args.mode == "train" and local_episodes == 0:
            save_checkpoint(run / "last.pt", agent, metadata, total_steps=total_steps, completed_episodes=completed)
        if not all(torch.equal(before[key], value) for key, value in predictor.model.state_dict().items()):
            raise RuntimeError("Frozen predictor parameters changed")
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        if recorder is not None:
            try:
                recorder.mark_interrupted("runner_exception")
                recorder.save(run / "episodes" / f"episode_{episode_number:06d}_interrupted.npz")
            except BaseException as save_error:
                error["diagnostic_save_error"] = repr(save_error)
    finally:
        try:
            if env is not None:
                env.close()
            elif native is not None:
                native.close()
        except BaseException as exc:
            close_error = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        stop.restore()
    if error or close_error:
        failure = dict(status="failed", checked_at=timestamp(), error=error, close_error=close_error,
                       completed_episodes=completed, total_steps=total_steps,
                       invocation_episodes=local_episodes, invocation_steps=local_steps)
        atomic_json(run / "failure.json", failure)
        atomic_json(run / "status.json", failure)
        raise RuntimeError(f"Stability run failed; see {run / 'failure.json'}")
    summary = dict(status="stopped" if stop_seen else "completed", mode=args.mode, checked_at=timestamp(),
        episodes=local_episodes, completed_episodes=completed, total_steps=total_steps,
        invocation_steps=local_steps, sac_updates=0 if agent is None else agent.updates,
        inherited_sac_updates=inherited_updates,
        new_sac_updates=0 if agent is None else agent.updates-inherited_updates,
        predictor_unchanged=True, predictor_updates=0, predictor_update_authorized=False,
        carsim_executed=True, native_closed=True, elapsed_seconds=time.monotonic()-start)
    from .reporting import summarize_run
    try:
        atomic_json(run / "results.json", summarize_run(run))
    except BaseException as exc:
        failure = dict(status="failed", native_closed=True, checked_at=timestamp(),
            error=dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc()),
            close_error=None, completed_episodes=completed, total_steps=total_steps)
        atomic_json(run / "failure.json", failure)
        atomic_json(run / "status.json", failure)
        raise
    # Completion is published only after the solver closes, artifacts archive, and reporting succeeds.
    atomic_json(run / "summary.json", summary)
    atomic_json(run / "status.json", summary)
    return summary


if __name__ == "__main__":
    main()
