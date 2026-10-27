"""Versioned, SI-only learning boundary. No native library is imported here.

The export order follows the audited collector's ``signals.py``. Road friction,
tire forces and world position remain diagnostics, never model observations.
"""
from __future__ import annotations

import numpy as np

WHEELS = ("L1", "R1", "L2", "R2")
ACTION_NAMES = ("IMP_MY_OUT_D1_L", "IMP_MY_OUT_D1_R", "IMP_MY_OUT_D2_L", "IMP_MY_OUT_D2_R", "IMP_STEER_SW")
STATE_EXPORTS = ("Vx", "Vy", "Vz", "Beta", "AVx", "AVy", "AVz", "Roll_E", "Pitch", "Ax", "Ay", "Az") + tuple("AVy_" + w for w in WHEELS) + ("Steer_SW", "Steer_L1", "Steer_R1") + tuple("My_Dr_" + w for w in WHEELS)
STATE_NAMES = tuple(n.lower() for n in STATE_EXPORTS) + ("yaw_rate_horizontal",)
EXPORT_NAMES = ("T_Stamp", "Throttle", "XCG_TM", "YCG_TM", "Yaw", "Pitch", "Roll", "Vx", "Vy", "Beta", "Ax", "Ay", "Steer_SW", "AVz") + tuple("AVy_" + w for w in WHEELS) + ("Vz", "Az", "AVx", "AVy", "Roll_E", "Steer_L1", "Steer_R1") + tuple("My_Dr_" + w for w in WHEELS) + tuple(p + w for p in ("Fx_", "Fy_", "Fz_", "Alpha_", "Kappa_", "MuX_", "MuY_") for w in WHEELS)
SI_GAIN = {"s": 1., "m": 1., "km/h": 1 / 3.6, "g": 9.80665, "deg/s": np.pi / 180, "rpm": 2 * np.pi / 60, "N-m": 1., "N": 1., "1": 1., "deg": np.pi / 180}


def native_unit(name: str) -> str:
    n = name.upper()
    if n == "T_STAMP": return "s"
    if n in ("XCG_TM", "YCG_TM"): return "m"
    if n in ("VX", "VY", "VZ"): return "km/h"
    if n in ("AX", "AY", "AZ"): return "g"
    if n in ("AVX", "AVY", "AVZ"): return "deg/s"
    if n.startswith("AVY_"): return "rpm"
    if n.startswith("MY_DR_"): return "N-m"
    if n.startswith(("FX_", "FY_", "FZ_")): return "N"
    if n.startswith(("KAPPA_", "MUX_", "MUY_")) or n == "THROTTLE": return "1"
    return "deg"


EXPORT_UNITS = tuple(native_unit(n) for n in EXPORT_NAMES)
STATE_UNITS = tuple({"km/h": "m/s", "g": "m/s2", "deg/s": "rad/s", "rpm": "rad/s", "deg": "rad"}.get(native_unit(n), native_unit(n)) for n in STATE_EXPORTS) + ("rad/s",)


def state_from_raw(raw: np.ndarray) -> np.ndarray:
    """Convert one or more native export rows; reject the Euler singular domain."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim < 1 or raw.shape[-1] != 57 or not np.isfinite(raw).all():
        raise ValueError("raw export must be finite with trailing dimension 57")
    y = {n: raw[..., i] for i, n in enumerate(EXPORT_NAMES)}
    phi, theta = np.deg2rad(y["Roll_E"]), np.deg2rad(y["Pitch"])
    if np.any(np.abs(theta) >= np.deg2rad(80)):
        raise ValueError("pitch outside the supported Euler observation domain")
    horizontal = np.deg2rad(y["AVy"] * np.sin(phi) + y["AVz"] * np.cos(phi)) / np.cos(theta)
    return np.stack([y[n] * SI_GAIN[native_unit(n)] for n in STATE_EXPORTS] + [horizontal], axis=-1)


def action_si_to_native(action: np.ndarray) -> np.ndarray:
    """Four differential-output torques in Nm and TOTAL steering-wheel rad -> deg."""
    a = np.asarray(action, dtype=np.float64).copy()
    if a.shape != (5,) or not np.isfinite(a).all():
        raise ValueError("action_si must be a finite (5,) command")
    a[4] = np.rad2deg(a[4])
    return a


def action_native_to_si(action: np.ndarray) -> np.ndarray:
    a = np.asarray(action, dtype=np.float64).copy()
    if a.shape != (5,) or not np.isfinite(a).all():
        raise ValueError("native action must be a finite (5,) command")
    a[4] = np.deg2rad(a[4])
    return a
