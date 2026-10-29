"""Portable episode files with unambiguous pre-state/action/post-state alignment."""
import numpy as np
from pathlib import Path
from .runtime import write_json
from .signals import DT, STATE_ORDER, ACTION_ORDER


class EpisodeRecorder:
    def __init__(self, synthetic=False):
        self.rows = []
        self.synthetic = synthetic
        self.fragments = []

    def append(self, info, reward, terminated, truncated):
        if not info.get("valid_transition", True):
            if self.rows:
                previous, r, _, _ = self.rows[-1]
                self.rows[-1] = (previous, r, False, True)
            self.fragments.append({key: value.tolist() if isinstance(value, np.ndarray) else value
                                   for key, value in info.items()
                                   if key in ("time", "next_time", "y_si", "u_si", "next_y_si",
                                              "raw_export_t", "raw_export_next", "native_status", "solver_substeps")})
            return
        self.rows.append((info, reward, terminated, truncated))

    def save(self, path):
        path = Path(path)
        if self.fragments:
            write_json(path.with_suffix(".terminal_fragment.json"),
                       {"schema": "native_partial_terminal_v1", "fragments": self.fragments})
        if not self.rows:
            return
        infos, rewards, terminated, truncated = zip(*self.rows)
        y = np.stack([i["y_si"] for i in infos] + [infos[-1]["next_y_si"]])
        u = np.stack([i["u_si"] for i in infos])
        time = np.array([i["time"] for i in infos] + [infos[-1]["time"] + DT], dtype=np.float64)
        extras = {}
        for key in ("normalized_action", "action_native", "reference_speed_kph", "reference_error",
                    "native_status", "solver_substeps"):
            if all(key in i for i in infos):
                extras[key] = np.asarray([i[key] for i in infos])
        if all("raw_export_t" in i for i in infos):
            from .native import RAW_UNITS
            extras.update(raw_exports=np.stack([i["raw_export_t"] for i in infos] + [infos[-1]["raw_export_next"]]),
                          raw_export_names=np.array(infos[0]["raw_export_names"]), raw_export_units=np.array(RAW_UNITS))
        temporary = path.with_suffix(".npz.tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, y_si=y, u_si=u, time=time, rewards=np.array(rewards),
                terminated=np.array(terminated), truncated=np.array(truncated),
                state_order=np.array(STATE_ORDER), action_order=np.array(ACTION_ORDER),
                synthetic=np.array(self.synthetic), schema=np.array("rl_yuran_si_episode_v1"), **extras)
        temporary.replace(path)


def load_episode(path, allow_synthetic=False):
    with np.load(path, allow_pickle=False) as data:
        if str(data["schema"]) != "rl_yuran_si_episode_v1":
            raise ValueError(f"Unsupported episode schema: {path}")
        if bool(data["synthetic"]) and not allow_synthetic:
            raise ValueError("Synthetic smoke data cannot be used for production fine-tuning")
        if tuple(data["state_order"]) != STATE_ORDER or tuple(data["action_order"]) != ACTION_ORDER:
            raise ValueError(f"Signal ordering mismatch: {path}")
        y, u, time = data["y_si"].copy(), data["u_si"].copy(), data["time"].copy()
        if u.ndim != 2 or u.shape[1] != 5 or y.shape != (len(u)+1, 10) or time.shape != (len(y),):
            raise ValueError(f"State/action/time alignment mismatch: {path}")
        if not all(np.isfinite(x).all() for x in (y, u, time)):
            raise ValueError(f"Nonfinite episode: {path}")
        if not np.allclose(np.diff(time), DT, rtol=0, atol=1e-7):
            raise ValueError(f"Non-contiguous episode: {path}")
        for name in ("terminated", "truncated"):
            if data[name].shape != (len(u),) or data[name][:-1].any():
                raise ValueError(f"Episode crosses a reset/termination: {path}")
        return y.astype(np.float32), u.astype(np.float32)
