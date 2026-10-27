"""Read-only import of immutable collector v1 and extended v2 episodes.

No directory, manifest, normalization file, simulator or dataset is created by
this module. Pending episodes are ignored. Malformed committed data is rejected.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PureWindowsPath
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from .signals import ACTION_NAMES, EXPORT_NAMES, EXPORT_UNITS, STATE_NAMES, STATE_UNITS, state_from_raw

SPLITS = frozenset(("train", "validation", "test"))
BASE_ARRAYS = frozenset(("t", "state_si", "raw_export", "action_si", "applied_action_native", "terminated", "truncated", "valid_interval", "proposal_action", "proposal_present"))
TORQUE_UNITS = frozenset(("N-m", "Nm", "N*m", "N m", "N·m"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _same_units(actual: Sequence[str], expected: Sequence[str]) -> bool:
    return len(actual) == len(expected) and all(a == e or (a in TORQUE_UNITS and e in TORQUE_UNITS) for a, e in zip(actual, expected))


def validate_contract(contract: Mapping[str, Any]) -> float:
    for key, expected in (("state_names", STATE_NAMES), ("export_names", EXPORT_NAMES), ("action_names", ACTION_NAMES)):
        if tuple(contract.get(key, ())) != expected:
            raise ValueError(f"{key}: channel order differs from the audited 24/57/5 contract")
    for key, expected in (("state_units", STATE_UNITS), ("export_units", EXPORT_UNITS), ("action_units", ("N-m",) * 4 + ("rad",)), ("action_native_units", ("N-m",) * 4 + ("deg",))):
        if not _same_units(contract.get(key, ()), expected):
            raise ValueError(f"{key}: units differ from the audited native/SI contract")
    dt = float(contract["control_dt_s"])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("control_dt_s must be finite and positive")
    return dt


def _verify_receipt(folder: Path, metadata: dict, verify_hashes: bool) -> dict:
    receipt = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
    if receipt.get("schema_version") != metadata.get("schema_version") or receipt.get("episode_id") != folder.name:
        raise ValueError("commit receipt does not match episode schema/id")
    hashes = receipt.get("sha256", {})
    if not {"trajectory.npz", "metadata.json"}.issubset(hashes):
        raise ValueError("commit receipt must hash trajectory.npz and metadata.json")
    for name, expected in hashes.items():
        relative = Path(name)
        windows = PureWindowsPath(name)
        target = (folder / relative).resolve()
        if relative.is_absolute() or windows.is_absolute() or windows.drive or ".." in relative.parts or ".." in windows.parts or not target.is_relative_to(folder):
            raise ValueError("unsafe path in commit receipt")
        if verify_hashes and sha256_file(target) != expected:
            raise ValueError(f"SHA256 mismatch: {name}")
    return receipt


def _initial_command(folder: Path, metadata: dict, receipt: dict) -> np.ndarray | None:
    declarations: list[np.ndarray] = []
    for owner in (metadata, metadata["contract"]):
        for key in ("initial_command_si", "initial_action_si"):
            if key in owner:
                declarations.append(np.asarray(owner[key], dtype=np.float64))
        for key in ("initial_command_native", "initial_action_native"):
            if key in owner:
                a = np.asarray(owner[key], dtype=np.float64).copy()
                if a.shape != (5,):
                    raise ValueError(f"{key} must have shape (5,)")
                a[4] = np.deg2rad(a[4])
                declarations.append(a)
    # Existing NativeSession explicitly archives its initial held input. Trust
    # it only when the immutable receipt covers that provenance file.
    provenance = folder / "runtime" / "provenance.json"
    if "runtime/provenance.json" in receipt["sha256"] and provenance.is_file():
        record = json.loads(provenance.read_text(encoding="utf-8"))
        if "initial_commands" in record:
            a = np.asarray(record["initial_commands"], dtype=np.float64).copy()
            if a.shape != (5,):
                raise ValueError("provenance initial_commands must have shape (5,)")
            a[4] = np.deg2rad(a[4])
            declarations.append(a)
    if not declarations:
        return None
    if any(a.shape != (5,) or not np.isfinite(a).all() for a in declarations):
        raise ValueError("initial command must be finite and five-dimensional")
    if any(not np.allclose(a, declarations[0], rtol=1e-10, atol=1e-12) for a in declarations[1:]):
        raise ValueError("initial command declarations disagree")
    result = declarations[0].copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class Episode:
    path: Path
    metadata: Mapping[str, Any]
    arrays: Mapping[str, np.ndarray]
    effective_valid: np.ndarray
    initial_command_si: np.ndarray | None
    source_hashes: Mapping[str, str]

    @property
    def episode_id(self) -> str:
        return str(self.metadata["episode_id"])

    @property
    def split(self) -> str:
        return str(self.metadata["split"])

    @property
    def n_transitions(self) -> int:
        return len(self.arrays["action_si"])

    @property
    def control_dt_s(self) -> float:
        return float(self.metadata["contract"]["control_dt_s"])

    @property
    def policy_observations_available(self) -> bool:
        return self.initial_command_si is not None and "driver_si" in self.arrays

    @property
    def policy_eligible(self) -> bool:
        """Real transitions need genuine driver observations and saved rewards."""
        return self.policy_observations_available and "reward_real" in self.arrays

    @classmethod
    def load(cls, path: str | Path, *, verify_hashes: bool = True) -> "Episode":
        folder = Path(path).resolve()
        if folder.name.startswith("."):
            raise ValueError("pending/hidden episode is not committed data")
        metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("schema_version") not in (1, 2):
            raise ValueError("unsupported episode schema_version")
        if metadata.get("episode_id") != folder.name:
            raise ValueError("metadata episode_id does not match directory")
        if metadata.get("split") not in SPLITS or not isinstance(metadata.get("family_id"), str) or not metadata["family_id"]:
            raise ValueError("episode requires a valid split and family_id")
        if metadata["schema_version"] == 2 and not metadata.get("repeat_group_id"):
            raise ValueError("v2 requires an explicit repeat_group_id")
        dt = validate_contract(metadata["contract"])
        receipt = _verify_receipt(folder, metadata, verify_hashes)
        with np.load(folder / "trajectory.npz", allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        if not BASE_ARRAYS.issubset(arrays):
            raise ValueError(f"missing arrays: {sorted(BASE_ARRAYS - arrays.keys())}")
        n = len(arrays["action_si"])
        shapes = {"t": (n + 1,), "state_si": (n + 1, 24), "raw_export": (n + 1, 57), "action_si": (n, 5), "applied_action_native": (n, 5), "terminated": (n,), "truncated": (n,), "valid_interval": (n,), "proposal_present": (n,)}
        shapes.update({name: shape for name, shape in {"driver_si": (n + 1, 3), "reward_real": (n,), "risk_real": (n,), "reference_yaw_rate": (n + 1,), "task_error": (n + 1, 2), "selected_residual": (n, 5), "correction": (n, 5), "command_pre_projection": (n, 5)}.items() if name in arrays})
        for name, shape in shapes.items():
            if arrays[name].shape != shape:
                raise ValueError(f"{name}: expected {shape}, got {arrays[name].shape}")
        for name in ("terminated", "truncated", "valid_interval", "proposal_present"):
            if arrays[name].dtype != np.bool_:
                raise ValueError(f"{name} must have boolean dtype")
        proposal = arrays["proposal_action"]
        if proposal.ndim != 2 or proposal.shape[0] != n or proposal.shape[1] not in (0, 5):
            raise ValueError("proposal_action must have shape (N, 0) or (N, 5)")
        present = arrays["proposal_present"]
        if np.any(present):
            if proposal.shape[1] != 5 or not np.isfinite(proposal[present]).all():
                raise ValueError("present proposals must contain five finite values")
            encoding = metadata.get("proposal_action_encoding")
            if encoding not in ("normalized", "physical"):
                raise ValueError("proposal encoding must be declared")
            if encoding == "normalized" and np.any(np.abs(proposal[present]) > 1 + 1e-7):
                raise ValueError("normalized proposal outside [-1, 1]")
            if encoding == "physical" and len(metadata.get("proposal_action_units", ())) != 5:
                raise ValueError("physical proposal units must be declared")
        t = arrays["t"]
        if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError("timestamps must be finite and strictly increasing")
        term, trunc = arrays["terminated"], arrays["truncated"]
        if np.any(term & trunc) or np.any((term | trunc)[:-1]):
            raise ValueError("invalid episode boundary: overlap or continuation after done")
        finite_state = np.isfinite(arrays["state_si"]).all(axis=1)
        finite_raw = np.isfinite(arrays["raw_export"]).all(axis=1)
        finite_action = np.isfinite(arrays["action_si"]).all(axis=1) & np.isfinite(arrays["applied_action_native"]).all(axis=1)
        physical = finite_state[:-1] & finite_state[1:] & finite_raw[:-1] & finite_raw[1:] & finite_action
        full = np.isclose(np.diff(t), dt, rtol=1e-7, atol=1e-9)
        valid = arrays["valid_interval"]
        if np.any(valid & (~physical | ~full)):
            raise ValueError("an interval marked valid is nonfinite or has a partial/nonstandard dt")
        if metadata.get("n_states") != n + 1 or metadata.get("n_transitions") != n or metadata.get("n_valid_intervals") != int(valid.sum()):
            raise ValueError("metadata sample counts disagree with arrays")
        native_as_si = arrays["applied_action_native"].astype(np.float64).copy()
        native_as_si[:, 4] = np.deg2rad(native_as_si[:, 4])
        finite_pairs = np.isfinite(native_as_si) & np.isfinite(arrays["action_si"])
        if np.any(finite_pairs & ~np.isclose(native_as_si, arrays["action_si"], rtol=1e-7, atol=1e-10, equal_nan=True)):
            raise ValueError("applied native action and action_si disagree (total SW deg/rad)")
        state_use = np.zeros(n + 1, dtype=bool)
        state_use[:-1] |= valid
        state_use[1:] |= valid
        if state_use.any():
            if not np.allclose(arrays["raw_export"][state_use, 0], t[state_use], rtol=0, atol=1e-9):
                raise ValueError("raw export timestamp differs from boundary timestamp")
            converted_state = state_from_raw(arrays["raw_export"][state_use])
            if not np.allclose(converted_state, arrays["state_si"][state_use], rtol=1e-7, atol=1e-9):
                raise ValueError("state_si disagrees with native export conversion")
        initial = _initial_command(folder, metadata, receipt)
        effective = (valid & physical & full).copy()
        for array in arrays.values():
            array.setflags(write=False)
        effective.setflags(write=False)
        return cls(folder, MappingProxyType(metadata), MappingProxyType(arrays), effective, initial, MappingProxyType(dict(receipt["sha256"])))


def validate_split_isolation(episodes: Sequence[Episode]) -> None:
    """Check BOTH family and repeat identifiers before selecting one split."""
    owners: dict[tuple[str, str], str] = {}
    ids: set[str] = set()
    dts: set[float] = set()
    for episode in episodes:
        if episode.episode_id in ids:
            raise ValueError(f"duplicate episode_id: {episode.episode_id}")
        ids.add(episode.episode_id)
        dts.add(episode.control_dt_s)
        for field in ("family_id", "repeat_group_id"):
            value = episode.metadata.get(field)
            if value is None:
                continue  # v1's existing family remains its leakage boundary.
            key = (field, str(value))
            if key in owners and owners[key] != episode.split:
                raise ValueError(f"{field} {value!r} leaks across {owners[key]} and {episode.split}")
            owners[key] = episode.split
    if len(dts) > 1:
        raise ValueError("mixing different control intervals requires a separately trained model")


def load_episodes(root: str | Path, *, split: str | None = None, verify_hashes: bool = True) -> list[Episode]:
    """Snapshot committed episode names; concurrent staging commits wait until next call."""
    root = Path(root).resolve()
    if split is not None and split not in SPLITS:
        raise ValueError(f"unknown split: {split}")
    manifest = root / "manifests" / "world_model_unique.jsonl"
    if root.is_file() or manifest.is_file():
        return load_episode_index(root if root.is_file() else manifest, split=split, verify_hashes=verify_hashes)
    if (root / "trajectory.npz").is_file():
        folders = [root]
    else:
        parent = root / "episodes" if (root / "episodes").is_dir() else root
        folders = sorted(p for p in parent.iterdir() if p.is_dir() and not p.name.startswith(".") and (p / "complete.json").is_file())
    episodes = [Episode.load(p, verify_hashes=verify_hashes) for p in folders]
    validate_split_isolation(episodes)
    return [e for e in episodes if split is None or e.split == split]


def load_episode_index(index: str | Path, *, split: str | None = None, verify_hashes: bool = True) -> list[Episode]:
    """Read the dataset/manifests index; paths are relative to dataset/, not CWD.

    Validate every split before filtering, and bind index claims to the original
    immutable receipts. Nothing in the raw dataset is modified or regenerated.
    """
    index = Path(index).resolve()
    if index.suffix != ".jsonl" or index.parent.name != "manifests":
        raise ValueError("episode index must be a JSONL file in dataset/manifests")
    if split is not None and split not in SPLITS:
        raise ValueError(f"unknown split: {split}")
    dataset = index.parent.parent
    rows = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("empty episode index")
    episodes, paths, payloads = [], set(), set()
    for row in rows:
        relative = Path(row["path"])
        folder = (dataset / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not folder.is_relative_to(dataset):
            raise ValueError("unsafe path in episode index")
        if folder in paths:
            raise ValueError("duplicate path in episode index")
        paths.add(folder)
        payload = row.get("payload_sha256")
        if payload is not None:
            if payload in payloads:
                raise ValueError("duplicate physical payload in episode index")
            payloads.add(payload)
        if row.get("recommended_unique") is False or row.get("world_model_window_eligible") is False:
            raise ValueError("episode index contains an excluded candidate")
        episode = Episode.load(folder, verify_hashes=verify_hashes)
        for field in ("episode_id", "split", "family_id"):
            if row[field] != episode.metadata[field]:
                raise ValueError(f"episode index disagrees with metadata: {field}")
        for field, name in (("trajectory_sha256", "trajectory.npz"), ("metadata_sha256", "metadata.json")):
            if field in row and row[field] != episode.source_hashes[name]:
                raise ValueError(f"episode index hash mismatch: {field}")
        if verify_hashes and "receipt_sha256" in row and sha256_file(folder / "complete.json") != row["receipt_sha256"]:
            raise ValueError("episode index receipt hash mismatch")
        if "valid_transitions" in row and row["valid_transitions"] != int(episode.effective_valid.sum()):
            raise ValueError("episode index valid transition count mismatch")
        episodes.append(episode)
    validate_split_isolation(episodes)
    return [e for e in episodes if split is None or e.split == split]
