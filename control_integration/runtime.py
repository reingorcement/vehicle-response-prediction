"""Resolve the selected control sources; the portable bundle is the default."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RL_ROOT = ROOT / "vendor/rl_yuran_runtime"
if not DEFAULT_RL_ROOT.is_dir():
    DEFAULT_RL_ROOT = ROOT.parent / "rl_yuran"
DEFAULT_PACKAGE = ROOT / "exports/subnet_v51_20261027_seed42_release"


def connect_rl(root=DEFAULT_RL_ROOT):
    root = Path(root).resolve()
    if not (root / "pycarsimlib/agent/network/mlp_policy_net.py").is_file():
        raise FileNotFoundError(f"Not an rl_yuran checkout: {root}")
    loaded = sys.modules.get("pycarsimlib")
    if loaded is not None and Path(loaded.__file__).resolve().parent != root / "pycarsimlib":
        raise RuntimeError("Another pycarsimlib is already imported; start a fresh process")
    sys.path.insert(0, str(root))
    return root


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_package(folder):
    folder = Path(folder).resolve()
    checks = json.loads((folder / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for name, expected in checks.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder) or sha256(path) != expected:
            raise ValueError(f"Predictor integrity mismatch: {name}")
    return sha256(folder / "weights.pt")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8")
