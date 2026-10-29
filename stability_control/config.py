"""Strict, portable configuration for Python/CarSim stability control."""
from copy import deepcopy
import math
import os
from pathlib import Path
import re

import yaml


DEFAULT_CONFIG = {
    "runtime": {
        "rl_root": "../vendor/rl_yuran_runtime",
        "predictor_package": "../exports/subnet_v51_20261027_seed42_release",
        "carsim_database": None,
        "native_work_root": "C:/carsim_python_runtime",
        "solver_path": None,
        "program_directory": None,
        "product_version": "2024.1",
        "device": "auto",
        "predictor_device": "cpu",
    },
    "vehicle": {
        "wheelbase_m": 2.91,
        "wheel_radius_m": 0.325,
        "steer_ratio": 18.46,
        "torque_limit_nm": 280.0,
        "steering_limit_deg": 81.0,
        "mu": 0.9,
    },
    "control": {"dt": 0.02, "max_steps": 1000, "initial_speed_kph": 30.0},
    "longitudinal": {"kp": 400.0, "ki": 40.0, "torque_rate_nm_s": 2000.0, "feedforward_nm": 0.0},
    "residual": {
        "torque_limit_nm": 80.0,
        "torque_rate_nm_s": 800.0,
        "steering_limit_deg": 10.0,
        "steering_rate_deg_s": 60.0,
    },
    "reference": {"time_constant_s": 0.15},
    "scenario": {
        "kind": "sine",
        "target_speed_kph": 30.0,
        "steering_amplitude_deg": 35.0,
        "frequency_hz": 0.3,
        "start_s": 1.0,
        "ramp_s": 0.5,
        "seed": 42,
    },
    "observation": {"mode": "predictive"},
    "reward": {
        "yaw_weight": 1.0,
        "beta_weight": 2.0,
        "speed_weight": 0.1,
        "effort_weight": 0.02,
        "rate_weight": 0.01,
        "yaw_scale_rad_s": 0.3,
        "beta_scale_deg": 3.0,
        "speed_scale_mps": 5.0,
        "failure_penalty": 25.0,
    },
    "termination": {
        "beta_limit_deg": 12.0,
        "roll_limit_deg": 20.0,
        "yaw_rate_limit_rad_s": 2.0,
        "reverse_speed_mps": -2.0,
    },
    "training": {
        "episodes": 1000,
        "seed": 42,
        "hidden_dim": 256,
        "batch_size": 256,
        "learning_starts": 10000,
        "random_steps": 10000,
        "capacity": 300000,
        "save_every": 10,
        "threads": 1,
        "gamma": 0.99,
        "tau": 0.005,
        "actor_lr": 0.0003,
        "critic_lr": 0.001,
        "alpha_lr": 0.0003,
    },
}

PATH_KEYS = ("rl_root", "predictor_package", "carsim_database", "native_work_root", "solver_path", "program_directory")


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise ValueError("Configuration keys must be strings")
        if key in mapping:
            raise ValueError(f"Duplicate configuration key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def _merge(target, values, prefix=""):
    if not isinstance(values, dict):
        raise ValueError(f"{prefix or 'configuration'} must be a mapping")
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if key not in target:
            raise ValueError(f"Unknown configuration key: {name}")
        if isinstance(target[key], dict):
            _merge(target[key], value, name)
        else:
            target[key] = deepcopy(value)


def _number(cfg, section, name, *, lower=None, upper=None, strict_lower=False, integer=False):
    value = cfg[section][name]
    key = f"{section}.{name}"
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number")
    if integer and not isinstance(value, int):
        raise ValueError(f"{key} must be an integer")
    if lower is not None and (value <= lower if strict_lower else value < lower):
        raise ValueError(f"{key} must be {'greater than' if strict_lower else 'at least'} {lower}")
    if upper is not None and value > upper:
        raise ValueError(f"{key} must be at most {upper}")
    return value


def validate_config(cfg):
    """Validate a complete configuration; never inspect or create external paths."""
    if not isinstance(cfg, dict):
        raise ValueError("configuration must be a mapping")
    for section, defaults in DEFAULT_CONFIG.items():
        if section not in cfg or not isinstance(cfg[section], dict):
            raise ValueError(f"Missing configuration section: {section}")
        missing = set(defaults) - set(cfg[section])
        unknown = set(cfg[section]) - set(defaults)
        if missing or unknown:
            raise ValueError(f"Invalid keys in {section}: missing={sorted(missing)}, unknown={sorted(unknown)}")
    if set(cfg) != set(DEFAULT_CONFIG):
        raise ValueError(f"Unknown configuration sections: {sorted(set(cfg)-set(DEFAULT_CONFIG))}")
    for name in PATH_KEYS:
        value = cfg["runtime"][name]
        if value is None and name in ("carsim_database", "solver_path", "program_directory"):
            continue
        if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
            raise ValueError(f"runtime.{name} must be a nonempty path")
    for name in ("device", "predictor_device"):
        if not isinstance(cfg["runtime"][name], str) or not re.fullmatch(r"auto|cpu|cuda(?::\d+)?", cfg["runtime"][name]):
            raise ValueError(f"runtime.{name} must be auto, cpu, or cuda[:index]")
    if not isinstance(cfg["runtime"]["product_version"], str) or not re.fullmatch(r"\d{4}(?:\.\d+)?", cfg["runtime"]["product_version"]):
        raise ValueError("runtime.product_version must be a CarSim version string, such as '2024.1'")
    for name in ("wheelbase_m", "wheel_radius_m", "steer_ratio", "torque_limit_nm"):
        _number(cfg, "vehicle", name, lower=0, strict_lower=True)
    _number(cfg, "vehicle", "mu", lower=0, upper=2, strict_lower=True)
    _number(cfg, "vehicle", "steering_limit_deg", lower=0, upper=81, strict_lower=True)
    dt = _number(cfg, "control", "dt", lower=0, strict_lower=True)
    if not math.isclose(dt, 0.02, rel_tol=0, abs_tol=1e-12):
        raise ValueError("control.dt must remain 0.02 s for the frozen predictor (native solver 0.0005 s)")
    _number(cfg, "control", "max_steps", lower=1, integer=True)
    _number(cfg, "control", "initial_speed_kph", lower=0, upper=120, strict_lower=True)
    for name in ("kp", "ki"):
        _number(cfg, "longitudinal", name, lower=0)
    _number(cfg, "longitudinal", "torque_rate_nm_s", lower=0, strict_lower=True)
    _number(cfg, "longitudinal", "feedforward_nm")
    for name in cfg["residual"]:
        _number(cfg, "residual", name, lower=0, strict_lower=True)
    if cfg["residual"]["torque_limit_nm"] > 2*cfg["vehicle"]["torque_limit_nm"]:
        raise ValueError("residual.torque_limit_nm exceeds the full motor torque span")
    if cfg["residual"]["steering_limit_deg"] > cfg["vehicle"]["steering_limit_deg"]:
        raise ValueError("Residual steering range exceeds total steering range")
    _number(cfg, "reference", "time_constant_s", lower=0)
    if cfg["scenario"]["kind"] not in ("straight", "sine", "step", "double_sine"):
        raise ValueError("scenario.kind must be straight, sine, step, or double_sine")
    _number(cfg, "scenario", "target_speed_kph", lower=0, upper=120)
    _number(cfg, "scenario", "steering_amplitude_deg", lower=0)
    _number(cfg, "scenario", "frequency_hz", lower=0)
    _number(cfg, "scenario", "start_s", lower=0)
    _number(cfg, "scenario", "ramp_s", lower=0, strict_lower=True)
    _number(cfg, "scenario", "seed", lower=0, upper=2**32-1, integer=True)
    if cfg["scenario"]["kind"] in ("sine", "double_sine") and cfg["scenario"]["frequency_hz"] <= 0:
        raise ValueError("Oscillating steering requires a positive scenario.frequency_hz")
    if cfg["scenario"]["steering_amplitude_deg"]+cfg["residual"]["steering_limit_deg"] > cfg["vehicle"]["steering_limit_deg"]+1e-10:
        raise ValueError("Driver steering amplitude must leave room for the full residual steering range")
    if cfg["observation"]["mode"] not in ("feedback", "predictive"):
        raise ValueError("observation.mode must be feedback or predictive")
    for name in cfg["reward"]:
        _number(cfg, "reward", name, lower=0, strict_lower=("scale" in name or name == "failure_penalty"))
    for name in ("beta_limit_deg", "roll_limit_deg", "yaw_rate_limit_rad_s"):
        _number(cfg, "termination", name, lower=0, strict_lower=True)
    if _number(cfg, "termination", "reverse_speed_mps") >= 0:
        raise ValueError("termination.reverse_speed_mps must be negative")
    for name in ("episodes", "hidden_dim", "batch_size", "capacity", "save_every", "threads"):
        _number(cfg, "training", name, lower=1, integer=True)
    for name in ("learning_starts", "random_steps", "seed"):
        _number(cfg, "training", name, lower=0, integer=True)
    _number(cfg, "training", "seed", upper=2**32-1, integer=True)
    for name in ("gamma", "tau"):
        _number(cfg, "training", name, lower=0, upper=1, strict_lower=True)
    for name in ("actor_lr", "critic_lr", "alpha_lr"):
        _number(cfg, "training", name, lower=0, strict_lower=True)
    if cfg["training"]["capacity"] < max(cfg["training"]["batch_size"], cfg["training"]["learning_starts"]):
        raise ValueError("training.capacity must cover batch_size and learning_starts")
    return cfg


def load_config(path, overrides=None):
    """Load YAML and strict nested overrides; resolve runtime paths beside that YAML."""
    cfg = deepcopy(DEFAULT_CONFIG)
    if path is None:
        directory = Path(__file__).resolve().parents[1] / "configs"
    else:
        path = Path(path).resolve()
        directory = path.parent
        with path.open("r", encoding="utf-8-sig") as handle:
            content = yaml.load(handle, Loader=_UniqueKeyLoader)
        _merge(cfg, {} if content is None else content)
    if overrides is not None:
        _merge(cfg, overrides)
    validate_config(cfg)
    for name in PATH_KEYS:
        value = cfg["runtime"][name]
        if value is not None:
            selected = Path(os.path.expandvars(str(value))).expanduser()
            cfg["runtime"][name] = str((selected if selected.is_absolute() else directory / selected).resolve())
    if not cfg["runtime"]["native_work_root"].isascii():
        raise ValueError("runtime.native_work_root must resolve to an ASCII-only path for CarSim")
    return cfg
