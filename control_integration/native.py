"""Isolated CarSim 2024.1 runtime with a verified native I/O contract.

The user's database is read only. The expanded PAR snapshot, overrides, solver
outputs and per-episode logs belong to this run. ABI checks follow the installed
VehicleSim API and the existing locally validated data_collection/native.py bridge.
"""
import ctypes as ct
import base64
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import numpy as np
from .runtime import sha256, write_json
from .signals import ACTION_ORDER

RAW_UNITS = ("%", "m", "m", "deg", "deg", "deg", "km/h", "km/h", "deg",
             "g", "g", "deg", "deg/s", "rpm", "rpm", "rpm", "rpm")
GAINS = {"%": 1.0, "m": 1.0, "deg": 180/np.pi, "km/h": 3.6,
         "g": 1/9.80665, "deg/s": 180/np.pi, "rpm": 60/(2*np.pi)}


def resolve_database(database, solver_path=None, program_directory=None):
    database = Path(database).resolve()
    sim = next((database / name for name in ("simfile.sim", "uesimfile.sim")
                if (database / name).is_file()), None)
    if sim is None:
        raise FileNotFoundError(f"No simfile.sim or uesimfile.sim in {database}")
    text = sim.read_text(encoding="utf-8-sig")
    macros = dict(re.findall(r"^SET_MACRO\s+(\S+)\s+(.+)$", text, re.M))
    def value(key):
        match = re.search(r"^" + key + r"\s+(.+)$", text, re.M | re.I)
        if match is None:
            raise ValueError(f"{sim} is missing {key}")
        result = match[1].strip()
        for _ in range(10):
            previous = result
            for token, replacement in macros.items():
                result = result.replace(token, replacement.strip())
            if result == previous:
                break
        if "$(" in result:
            raise ValueError(f"Unresolved macro: {result}")
        path = Path(result.strip('"'))
        return path.resolve() if path.is_absolute() else (database / path).resolve()
    result = dict(database=str(database), source_simfile=str(sim), expanded_run_file=str(value("INPUT")),
                  solver=str(Path(solver_path).resolve() if solver_path else value("DLLFILE")),
                  program_directory=str(Path(program_directory).resolve() if program_directory else value("PROGDIR")))
    for key in ("expanded_run_file", "solver"):
        if not Path(result[key]).is_file():
            raise FileNotFoundError(result[key])
    return result


def native_work_root(requested=None):
    """The C solver accepts narrow paths; never rely on the user's Temp name."""
    root = Path(requested or tempfile.gettempdir()).resolve()
    if not str(root).isascii():
        if requested:
            raise ValueError("runtime.native_work_root must be an ASCII path, e.g. C:/carsim_python_runtime")
        root = Path(os.environ.get("PUBLIC", "C:/Users/Public")) / "carsim_python_runtime"
    if not str(root).isascii():
        raise ValueError("Set an ASCII native_work_root for the CarSim solver")
    root.mkdir(parents=True, exist_ok=True)
    return root


def ascii_directory(path, alias_root):
    """Expose a Unicode directory through an ASCII junction without copying it.

    Junctions live outside the per-run solver folder so archiving never traverses
    a complete CarSim installation/database. No existing link is overwritten.
    """
    path = Path(path).resolve()
    if not path.is_dir():
        raise FileNotFoundError(path)
    if str(path).isascii():
        return path
    alias_root = Path(alias_root).resolve()
    if not str(alias_root).isascii():
        raise ValueError("CarSim alias root must be ASCII")
    import hashlib
    alias_root.mkdir(parents=True, exist_ok=True)
    alias = alias_root / hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:24]
    if not alias.exists():
        quote = lambda s: "'" + str(s).replace("'", "''") + "'"
        command = ("$ErrorActionPreference='Stop'; New-Item -ItemType Junction -Path "
                   + quote(alias) + " -Target " + quote(path) + " | Out-Null")
        encoded = base64.b64encode(command.encode("utf-16le")).decode("ascii")
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                       check=True, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if not os.path.samefile(alias, path):
        raise ValueError(f"CarSim directory alias points to a different location: {alias}")
    # Do not resolve: that would turn this back into the Unicode target path.
    return alias


class IsolatedCarsimManager:
    _live = False

    def __init__(self, database, archive, max_steps, initial_speed=30.0, mu=0.9,
                 work_root=None, solver_path=None, program_directory=None, product_version="2024.1"):
        from pycarsimlib.models.normal_vehicle import NormalVehicle
        if self._live:
            raise RuntimeError("Only one CarSim DLL session may be active in this process")
        self.vehicle = NormalVehicle()
        self.import_label_array = self.vehicle.get_import_labels()
        self.export_label_array = self.vehicle.get_export_labels()
        self.num_of_import_values, self.num_of_export_values = 5, len(self.export_label_array)
        self.config = resolve_database(database, solver_path, program_directory)
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", str(product_version)):
            raise ValueError("Invalid CarSim product_version")
        self.product_version = str(product_version)
        self.carsimdb_dir = str(Path(database).resolve())
        self.archive = Path(archive).resolve()
        self.duration = max_steps*0.02 + 0.1
        self.initial_speed, self.mu = float(initial_speed), float(mu)
        if not 0 < self.initial_speed <= 120 or not 0 < self.mu <= 2:
            raise ValueError("Invalid initial speed/friction")
        self.active = False
        self.closed = False
        self.lock_file = None
        self.old_cwd = None
        self.work = None
        self.episode = -1
        self.last_status, self.last_substeps = 0, 0
        self.t_current = 0.0
        type(self)._live = True
        try:
            import msvcrt
            # Same OS-owned lock as the existing local CarSim data collector.
            self.lock_file = open(Path(tempfile.gettempdir()) / "astra_carsim_collection.lock", "a+b")
            self.lock_file.seek(0)
            if not self.lock_file.read(1):
                self.lock_file.write(b"0")
                self.lock_file.flush()
            self.lock_file.seek(0)
            msvcrt.locking(self.lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            root = native_work_root(work_root)
            self.work = Path(tempfile.mkdtemp(prefix="vrp_carsim_", dir=root))
            aliases = root / "vrp_directory_aliases"
            self.native_paths = {key: str(ascii_directory(self.config[key], aliases))
                                 for key in ("database", "program_directory")}
            solver = Path(self.config["solver"])
            if not solver.name.isascii():
                raise ValueError("The CarSim solver DLL basename must be ASCII")
            self.native_paths["solver"] = str(ascii_directory(solver.parent, aliases) / solver.name)
            self.archive.mkdir(parents=True, exist_ok=False)
            source = Path(self.config["expanded_run_file"])
            source_text = source.read_text(encoding="utf-8-sig")
            if re.search(r"^[ \t]*(IMPORT|EXPORT|PARSFILE)[ \t]+\S", source_text, re.M | re.I):
                raise ValueError("Expanded source must have no existing I/O or nested PARSFILE dependencies")
            shutil.copy2(source, self.work / "source_expanded.par")
            self.source_hash = sha256(source)
            self.lib = ct.CDLL(self.config["solver"])
            self._bind_api()
            self.old_cwd = Path.cwd()
            os.chdir(self.work)
            write_json(self.archive / "source.json", dict(self.config, source_sha256=self.source_hash,
                solver_sha256=sha256(self.config["solver"]), runtime_workdir=str(self.work),
                initial_speed_kph=self.initial_speed, mu=self.mu, database_modified=False))
            self.reset()
        except BaseException:
            self.close()
            raise

    def _bind_api(self):
        dp, ip = ct.POINTER(ct.c_double), ct.POINTER(ct.c_int)
        signatures = {
            "vs_read_configuration": (None, [ct.c_char_p, ip, ip, dp, dp, dp]),
            "vs_integrate_io": (ct.c_int, [ct.c_double, dp, dp]),
            "vs_copy_export_vars": (None, [dp]), "vs_terminate_run": (None, [ct.c_double]),
            "vs_error_occurred": (ct.c_int, []), "vs_get_error_message": (ct.c_char_p, []),
            "vs_set_opt_error_dialog": (None, [ct.c_int]),
            "vs_get_export_names": (ct.c_int, [ct.POINTER(ct.c_char_p)]),
            "vs_get_active_import_count": (ct.c_int, []),
            "vs_get_active_import_keyword": (ct.c_char_p, [ct.c_int]),
            "vs_get_active_import_units": (ct.c_char_p, [ct.c_int]),
            "vs_get_active_import_mode": (ct.c_int, [ct.c_int]),
            "vs_get_var_output_gain": (ct.c_double, [ct.c_char_p]),
            "vs_get_time": (ct.c_double, []),
        }
        for name, (result, arguments) in signatures.items():
            function = getattr(self.lib, name)
            function.restype, function.argtypes = result, arguments
        self.lib.vs_set_opt_error_dialog(0)

    def _check_error(self):
        if self.lib.vs_error_occurred():
            message = self.lib.vs_get_error_message() or b"Unknown CarSim solver error"
            raise RuntimeError(message.decode("utf-8", errors="replace"))

    def _prepare(self):
        prefix = self.work / f"episode_{self.episode:06d}"
        control = prefix.with_suffix(".par")
        lines = ["PARSFILE", "PRODUCT_NAME CarSim", "MODEL_LAYOUT i_i",
            "PARSFILE " + str(self.work / "source_expanded.par"), "OPT_ERROR_DIALOG 0",
            "TSTEP 0.0005", "IPRINT 40", "OPT_ALL_WRITE 0", "OPT_STOP 0",
            "OPT_INT_METHOD 0", "OPT_IO_SYNC_FM 0", "OPT_DM 0", "OPT_DRIVER_ACTION 0",
            "OPT_SC 0", "OPT_STR_BY_TRQ 0", "PBK_CON_CONSTANT 0", "TSTART 0",
            f"TSTOP {self.duration}", "OPT_INIT_SPEED 1", f"SV_VXS {self.initial_speed}",
            f"SPEED_TARGET_CONSTANT(1) {self.initial_speed}", f"MU_ROAD_CONSTANT(1) {self.mu}",
            "MU_ROAD_L_CONSTANT(1) 0", "MU_ROAD_GAIN(1) 1", "MU_ROAD_OFFSET(1) 0",
            "MU_ROAD_COMBINE(1) ADD"]
        lines += [f"IMPORT {name} REPLACE 0" for name in ACTION_ORDER]
        lines += [f"EXPORT {name}" for name in self.export_label_array] + ["END", ""]
        control.write_text("\n".join(lines), encoding="ascii")
        lines = ["SIMFILE", "INPUT " + str(control), "FILEBASE " + str(prefix),
            "INPUTARCHIVE " + str(prefix) + "_all.par", "ECHO " + str(prefix) + "_echo.par",
            "FINAL " + str(prefix) + "_end.par", "LOGFILE " + str(prefix) + "_log.txt",
            "ERDFILE " + str(prefix) + ".vs", "PROGDIR " + self.native_paths["program_directory"],
            "DATADIR " + self.native_paths["database"], "PRODUCT_ID CarSim", "PRODUCT_VER " + self.product_version,
            "VEHICLE_CODE i_i", "DLLFILE " + self.native_paths["solver"], "END", ""]
        sim = prefix.with_suffix(".sim")
        sim.write_text("\n".join(lines), encoding="ascii")
        self.simfile_path = str(sim)
        return sim

    def _verify_contract(self):
        if self.lib.vs_get_active_import_count() != 5:
            raise RuntimeError("Unexpected active CarSim input count")
        inputs = [dict(name=self.lib.vs_get_active_import_keyword(i).decode("ascii"),
                       unit=self.lib.vs_get_active_import_units(i).decode("ascii"),
                       mode=self.lib.vs_get_active_import_mode(i)) for i in range(5)]
        if ([x["name"] for x in inputs] != list(ACTION_ORDER)
                or [x["unit"].upper() for x in inputs] != ["N-M"]*4 + ["DEG"]
                or [x["mode"] for x in inputs] != [1]*5):
            raise ValueError(f"CarSim import contract mismatch: {inputs}")
        buffers = [ct.create_string_buffer(1024) for _ in self.export_label_array]
        pointers = (ct.c_char_p*len(buffers))(*[ct.cast(b, ct.c_char_p) for b in buffers])
        count = self.lib.vs_get_export_names(pointers)
        names = [b.value.decode("ascii") for b in buffers]
        if count != len(buffers) or names != [x.upper() for x in self.export_label_array]:
            raise ValueError(f"CarSim export order mismatch: {names}")
        gains = {name: self.lib.vs_get_var_output_gain(name.upper().encode("ascii")) for name in self.export_label_array}
        for name, unit in zip(self.export_label_array, RAW_UNITS):
            if not np.isclose(gains[name], GAINS[unit], rtol=1e-8, atol=1e-10):
                raise ValueError(f"Unexpected native unit gain for {name}: {gains[name]}")
        self.contract = dict(imports=inputs, export_names=self.export_label_array,
            export_units=list(RAW_UNITS), output_gains=gains, solver_dt_s=self.t_step,
            control_dt_s=0.02, input_latency_s=0.0005, initial_tstart_evaluation=True)
        write_json(self.archive / "native_contract.json", self.contract)

    def reset(self):
        if self.closed:
            raise RuntimeError("Cannot reset a closed CarSim manager")
        if self.active:
            self.lib.vs_terminate_run(self.t_current)
            self.active = False
            self._check_error()
        self.episode += 1
        sim = self._prepare()
        ni, no = ct.c_int(), ct.c_int()
        ts, te, dt = ct.c_double(), ct.c_double(), ct.c_double()
        self.lib.vs_read_configuration(str(sim).encode("ascii"), ct.byref(ni), ct.byref(no),
            ct.byref(ts), ct.byref(te), ct.byref(dt))
        self._check_error()
        self.active = True
        self.t_current, self.t_step, self.t_start = ts.value, dt.value, ts.value
        self.step_index, self.last_status, self.last_substeps = 0, 0, 0
        if (ni.value, no.value) != (5, len(self.export_label_array)) or not np.isclose(dt.value, .0005, rtol=0, atol=1e-12):
            raise ValueError(f"Unexpected native dimensions/step: {ni.value}, {no.value}, {dt.value}")
        self.configuration = dict(n_import=ni.value, n_export=no.value, t_start=ts.value, t_stop=te.value, t_step=dt.value)
        self._inputs, self._outputs = (ct.c_double*ni.value)(), (ct.c_double*no.value)()
        self._verify_contract()
        self.lib.vs_copy_export_vars(self._outputs)
        status = self.lib.vs_integrate_io(ts.value, self._inputs, self._outputs)
        self._check_error()
        if status:
            raise RuntimeError("CarSim terminated at initial TSTART evaluation")
        self._read()

    def _read(self):
        self.export_array = list(self._outputs)
        if not np.isfinite(self.export_array).all():
            raise FloatingPointError("Nonfinite raw CarSim exports")
        if not np.isclose(self.lib.vs_get_time(), self.t_current, rtol=0, atol=1e-8):
            raise RuntimeError("CarSim solver time differs from recorded time")
        return dict(zip(self.export_label_array, self.export_array))

    def step(self, action, delta_time):
        if not self.active or self.last_status:
            raise RuntimeError("CarSim requires reset before further stepping")
        values = np.array([action[k] for k in ACTION_ORDER], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite final CarSim input")
        count = delta_time.total_seconds()/self.t_step
        if round(count) < 1 or not np.isclose(count, round(count), rtol=0, atol=1e-8):
            raise ValueError("Invalid CarSim control interval")
        self._inputs[:] = values
        self.last_substeps = 0
        for _ in range(round(count)):
            self.step_index += 1
            self.t_current = self.t_start + self.step_index*self.t_step
            self.last_status = self.lib.vs_integrate_io(self.t_current, self._inputs, self._outputs)
            self._check_error()
            self.last_substeps += 1
            if self.last_status:
                break
        return self._read(), self.last_status, self.t_current

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.active:
                self.lib.vs_terminate_run(self.t_current)
                self.active = False
                self._check_error()
        finally:
            if self.old_cwd is not None:
                os.chdir(self.old_cwd)
            if self.lock_file is not None:
                self.lock_file.close()
            type(self)._live = False
            if self.work is not None and self.archive.is_dir():
                shutil.copytree(self.work, self.archive / "runtime", dirs_exist_ok=True)
