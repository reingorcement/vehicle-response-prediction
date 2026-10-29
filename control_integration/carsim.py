"""Configure the local CarSim environment with explicit paths and solver checks."""
from pathlib import Path
import numpy as np
from .runtime import connect_rl


def configure_steering_limit(env, limit_deg=81.0):
    original_limit = env.action_range["IMP_STEER_SW"][1]
    if not np.isfinite(limit_deg) or not 0 < limit_deg <= min(81.0, original_limit):
        raise ValueError("The frozen-predictor stage requires a steering limit in (0, 81] degrees")
    env.action_range["IMP_STEER_SW"] = (-float(limit_deg), float(limit_deg))


def create_carsim_env(rl_root, database, reference, max_steps, *, runtime_dir=None, initial_speed=30.0,
                      steering_limit_deg=81.0):
    rl_root = connect_rl(rl_root)
    if not database:
        raise ValueError("CarSim requires --carsim-db DIRECTORY containing simfile.sim")
    database = Path(database).resolve()
    reference = Path(reference).resolve() if reference else rl_root / "pycarsimlib/configs/scenario_datas/Circular_v0.csv"
    if not any((database / name).is_file() for name in ("simfile.sim", "uesimfile.sim")):
        raise FileNotFoundError(f"No simfile.sim or uesimfile.sim in {database}")
    if not reference.is_file():
        raise FileNotFoundError(reference)
    from pycarsimlib.envs.circular_test0 import CircularEnv

    class ConfiguredCircularEnv(CircularEnv):
        # Keep these paths local to this instance's class; no process-wide class mutation.
        CARSIM_DB_DIR = str(database)
        REF_PATH_PARAMS_FILE = str(reference)

        def reset(self):
            self.last_action = np.zeros(5, dtype=np.float32)
            self.FLAG_is_stable = True
            return super().reset()

        def stable_reward(self, observed):
            # Original stable_reward divides by speed even when stationary.
            safe = dict(observed)
            if abs(safe["Vx"]) < 0.36:
                safe["Vx"] = 0.36
            return super().stable_reward(safe)

        def _is_terminated(self, origin_terminated, observed):
            # Original code used abs(Vx)<-2 and a one-sided lateral-error bound.
            if observed["Vx"] / 3.6 < -2 or abs(observed["curr_lat_error"]) > 10:
                return True
            return super()._is_terminated(origin_terminated, observed)

    manager = None
    if runtime_dir is not None:
        from .native import IsolatedCarsimManager
        manager = IsolatedCarsimManager(database, runtime_dir, max_steps, initial_speed=initial_speed)
    try:
        env = ConfiguredCircularEnv(set_obs_noise=False, carsim_manager=manager)
    except BaseException:
        if manager is not None:
            manager.close()
        raise
    try:
        manager = env.carsim_manager
        if env.reference_line.total_length <= 0 or env.reference_line.num_points < 2:
            raise ValueError("Reference path has insufficient valid points or zero length")
        if not np.isclose(manager.t_step, 0.0005, rtol=0, atol=1e-10):
            raise ValueError(f"Predictor timing requires a 0.0005 s solver step; got {manager.t_step}")
        if manager.num_of_import_values != 5:
            raise ValueError("CarSim must import exactly five configured input channels")
        if manager.num_of_export_values != len(manager.export_label_array):
            raise ValueError("CarSim export channel count differs from NormalVehicle labels")
        env.config["max_steps_per_episode"] = max_steps
        env.total_sim_step = max_steps
        configure_steering_limit(env, steering_limit_deg)
        return env
    except BaseException:
        env.carsim_manager.close()
        raise
