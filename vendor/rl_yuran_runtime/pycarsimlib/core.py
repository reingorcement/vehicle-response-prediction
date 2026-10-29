""" core functions of pycarsimlib """

import os
import sys
import struct
import platform
import shutil
import re
import math
from pycarsimlib.api import vs_solver
from datetime import timedelta
from ctypes import cdll
from typing import Union, List, Dict, Any
from pycarsimlib.logger import initialize_logging
from pycarsimlib.models.normal_vehicle import NormalVehicle
from pycarsimlib.models.in_wheel_motored_vehicle import InWheelMotoredVehicle
logger = initialize_logging(__name__)


class CarsimManager:
    """ carsim manager """
    def __init__(
        self,
        carsim_db_dir: str,
        vehicle_type: str,
        mode: str = "normal",
        **kwargs
    ) -> None:

        # set simfile path
        self.carsimdb_dir = carsim_db_dir
        self.simfile_path = os.path.join(self.carsimdb_dir, "simfile.sim")
        logger.info(f"simfile path : {self.simfile_path}")

        # select vehicle models
        if vehicle_type == "normal_vehicle":
            self.vehicle = NormalVehicle(mode=mode, **kwargs)
        elif vehicle_type == "in_wheel_motored_vehicle":
            self.vehicle = InWheelMotoredVehicle(**kwargs)
        else:
            logger.error(f"Invalid vehicle type '{vehicle_type}' is specified. ")
            raise AttributeError

        # initialize carsim solver
        self._init_carsim()

        # announce
        logger.info("Carsim solver has been initialized successfully.")

    def _init_carsim(self):
        """ init carsim """
        # get solver instance
        self.solver_api = vs_solver.vs_solver()
        self.path_to_vs_dll = self.solver_api.get_dll_path(self.simfile_path)

        if not self._is_system_available():
            logger.error("Carsim library is invalid.")
            raise RuntimeError

        if not self._is_solver_available():
            logger.error("Carsim solver is invalid.")
            raise RuntimeError

        # now, carsim solver is ready to use. loading params from simfile.
        self.configuration = self.solver_api.read_configuration(self.simfile_path)
        self.t_current = self.configuration.get('t_start')
        self.t_step = self.configuration.get('t_step')

        # prepare importation and exportation of variables
        self.num_of_import_values = self.configuration.get('n_import')
        self.num_of_export_values = self.configuration.get('n_export')
        self.import_label_array = self.vehicle.get_import_labels()
        self.export_label_array = self.vehicle.get_export_labels()
        self.export_array = self.solver_api.copy_export_vars(self.num_of_export_values)

    def _is_system_available(self):
        """ check if the carsim library is available in the system. """
        if not self.path_to_vs_dll or not os.path.isfile(self.path_to_vs_dll):
            raise FileNotFoundError(f"CarSim solver library not found: {self.path_to_vs_dll}")
        # dealing with different os
        current_os = platform.system()
        if self.path_to_vs_dll is not None \
                and os.path.exists(self.path_to_vs_dll):

            if current_os == "Linux":
                mc_type = platform.machine()
                if mc_type == 'x86_64':
                    dll_size = 64
                else:
                    dll_size = 32
            else:
                if "_64" in self.path_to_vs_dll:
                    dll_size = 64
                else:
                    dll_size = 32

        # check availability
        _system_word_size = (8 * struct.calcsize("P"))  # 32 or 64
        if _system_word_size != dll_size:
            print("Python size (32/64) must match size of .dlls being loaded.")
            print("Python size:", _system_word_size, "DLL size:", dll_size)
            return False
        else:
            return True

    def _is_solver_available(self):
        """ is solver available """
        try:
            self.vs_dll = cdll.LoadLibrary(self.path_to_vs_dll)
            if self.vs_dll is not None:
                if self.solver_api.get_api(self.vs_dll):
                    return True
        except Exception as err_msg:
            logger.error(err_msg)
            return False

    def reset(self):
        """ reset """
        self.solver_api.terminate_run(self.t_current)
        # initialize carsim solver
        self._init_carsim()

    def _get_run_all_par_path(self) -> str:
        """Resolve the Run_all.par path from simfile INPUT declaration."""
        with open(self.simfile_path, "r", encoding="utf-8") as simfile:
            lines = simfile.readlines()

        macros = {}
        input_line = None
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("!"):
                continue
            if line.upper().startswith("SET_MACRO "):
                parts = line.split(None, 2)
                if len(parts) >= 3:
                    macro_name = parts[1].strip()
                    macro_value = parts[2].strip().strip('"')
                    macros[macro_name] = macro_value
                continue
            if line.upper().startswith("INPUT "):
                input_line = line
                break

        if input_line is None:
            raise RuntimeError(f"Cannot find INPUT line in simfile: {self.simfile_path}")

        rel_path = input_line.split(None, 1)[1].strip().strip('"')

        # Expand CarSim macros in INPUT, e.g. $(ROOT_FILE_NAME)$
        for macro_name, macro_value in macros.items():
            rel_path = rel_path.replace(macro_name, macro_value)

        # Extra safeguard for any unresolved $(...)$ patterns
        unresolved = re.findall(r"\$\([^)]+\)\$", rel_path)
        if unresolved:
            for token in unresolved:
                rel_path = rel_path.replace(token, "")

        rel_path = rel_path.replace("/", os.sep).replace("\\", os.sep)
        if os.path.isabs(rel_path):
            par_path = rel_path
        else:
            par_path = os.path.normpath(os.path.join(self.carsimdb_dir, rel_path))

        if not os.path.exists(par_path):
            # Fallback: search latest Results/Run_*/Run_all.par when simfile points via unresolved templates
            results_dir = os.path.join(self.carsimdb_dir, "Results")
            candidates = []
            if os.path.isdir(results_dir):
                for run_dir in os.listdir(results_dir):
                    candidate = os.path.join(results_dir, run_dir, "Run_all.par")
                    if os.path.isfile(candidate):
                        candidates.append(candidate)
            if candidates:
                par_path = max(candidates, key=os.path.getmtime)
            else:
                raise FileNotFoundError(f"Run_all.par not found: {par_path}")
        return par_path

    def apply_par_overrides(self, overrides: Dict[str, float], strict: bool = True) -> Dict[str, float]:
        """
        Apply keyword-value overrides to Run_all.par.

        Supports two formats:
        - KEY value
        - KEY = value
        """
        if not overrides:
            return {}

        par_path = self._get_run_all_par_path()
        with open(par_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        applied = {}
        for key, value in overrides.items():
            replaced = False
            for i, original in enumerate(lines):
                stripped = original.strip()
                if not stripped or stripped.startswith("!"):
                    continue
                if stripped.startswith(key + " ") or stripped.startswith(key + "="):
                    if "=" in stripped:
                        lines[i] = re.sub(
                            rf"^(\s*{re.escape(key)}\s*=\s*).*$",
                            rf"\g<1>{value}",
                            original,
                        )
                    else:
                        leading_ws = original[: len(original) - len(original.lstrip(" \t"))]
                        lines[i] = f"{leading_ws}{key} {value}\n"
                    applied[key] = value
                    replaced = True
                    break

            if strict and not replaced:
                raise KeyError(f"Keyword '{key}' not found in {par_path}")

        with open(par_path, "w", encoding="utf-8") as f:
            f.writelines(lines)

        if strict and len(applied) != len(overrides):
            missing = sorted(set(overrides.keys()) - set(applied.keys()))
            raise RuntimeError(f"Overrides partially applied, missing keys: {missing}")

        return applied

    def step(self, action, delta_time):
        """ step run of carsim for delta_time with given action """
        if not self.t_step or not math.isfinite(self.t_step) or self.t_step <= 0:
            raise ValueError(f"Invalid CarSim solver step: {self.t_step}")
        steps = delta_time.total_seconds() / self.t_step
        _loop_num = round(steps)
        if _loop_num < 1 or not math.isclose(steps, _loop_num, rel_tol=0, abs_tol=1e-7):
            raise ValueError("delta_time must be a positive integer multiple of the solver step")
        # Validate before changing simulation time, and retain the exact applied command.
        import_array = [float(action[key]) for key in self.import_label_array]
        if not all(math.isfinite(value) for value in import_array):
            raise ValueError("CarSim command contains NaN/Inf")
        status = 0

        for _ in range(_loop_num):

            # Run the integration loop
            self.t_current += self.t_step  # increment the time

            # call vs_api function
            status, self.export_array = self.solver_api.integrate_io(self.t_current, import_array, self.export_array)
            if status:
                break  # Never call the solver again after it reports completion/failure.

        return dict(zip(self.export_label_array, self.export_array)), status, self.t_current

    def run_all(self):
        """ run all simulation steps at once """
        error_occurred = 1
        logger.info("##### Run all simulation steps #####")
        error_occurred = self.solver_api.run(
            self.simfile_path.replace('\\\\', '\\')
        )
        if error_occurred != 0:
            print("ERROR OCCURRED:  ")
            self.solver_api.print_error()
            sys.exit(error_occurred)
        logger.info("##### End of simulation #####")

    def close(self):
        """ close carsim solver normally"""
        self.solver_api.terminate_run(self.t_current)
        logger.info("Carsim solver terminated normally.")

    def save_results_into_carsimdb(self, results_source_dir="", results_target_dir=""):
        """ copy latest results dir into carsimdb location """

        # keep arguments
        _source_dir = results_source_dir
        _target_dir = results_target_dir

        # set paths
        if not _source_dir:
            _source_dir = os.path.join(os.getcwd(), "Results")
        if not _target_dir:
            _target_dir = os.path.join(self.carsimdb_dir, "Results")

        # copy results dir
        logger.info(f"Saving results into {_target_dir}")
        shutil.copytree(_source_dir, _target_dir, dirs_exist_ok=True)
        logger.info("Successfully saved results.")
