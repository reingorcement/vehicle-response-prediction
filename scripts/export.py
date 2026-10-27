"""Build a source + state_dict package with no dataset/CarSim dependency."""
from pathlib import Path
import sys,json,shutil,hashlib,platform,importlib.metadata
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from predictor.data import ROOT,write_json,NAMES,UNITS,ACTIONS,sha256_file
run=ROOT/'runs'/sys.argv[1];dest=ROOT/'exports'/(sys.argv[2] if len(sys.argv)>2 else sys.argv[1]);dest.mkdir(parents=True,exist_ok=False)
(dest/'predictor').mkdir();(dest/'LICENSES').mkdir();(dest/'examples').mkdir()
for f in ['__init__.py','api.py','model.py']:shutil.copy2(ROOT/'predictor'/f,dest/'predictor'/f)
shutil.copytree(ROOT/'vendor/deepSI',dest/'vendor/deepSI',ignore=shutil.ignore_patterns('__pycache__'))
shutil.copy2(ROOT/'vendor/deepSI/LICENSE',dest/'LICENSES/deepSI-BSD-3-Clause.txt')
for f in ['model_config.json','normalization.json','provenance.json','training_summary.json'] :shutil.copy2(run/f,dest/f)
shutil.copy2(run/'best.pt',dest/'weights.pt');shutil.copy2(run/'evaluation/golden_io.npz',dest/'golden_io.npz')
shutil.copytree(run/'evaluation',dest/'evaluation');shutil.copy2(run/'data_selection.json',dest/'evaluation/data_selection.json')
shutil.copy2(ROOT/'reports/selected_data.json',dest/'evaluation/selected_data.json')
shutil.copy2(ROOT/'reports/audit_final/summary.json',dest/'evaluation/data_audit_summary.json')
contract={'version':'v5.1','state_order':NAMES,'state_units':UNITS,'action_order':ACTIONS,'action_units':['Nm']*4+['rad'],'dt_s':.02,'history':20,'history_end':'t-1','encoder_does_not_read_y_t':True,'first_rollout_output':'t+1','trained_future_steps':25,'stress_test_steps':50,'training_labels':26,'native_last_action_unscored':True,'steering':'final TOTAL steering-wheel angle, not road-wheel or compensation','torque':'differential-output torque replacement, not measured wheel/motor torque','AVz':'raw AVz converted deg/s to rad/s; not yaw_rate_horizontal','acceleration':'native g * 9.80665; if taking existing actor physical Ax/Ay produced via *9.8, multiply by 9.80665/9.8 exactly once','native_solver_dt_s':.0005,'native_input_latency_s':.0005,'timing':'recorded macro command first supplied at t+solver_dt; history includes previous final commands','feature_order':['avz_t5','beta_t5','avz_t15','beta_t15','avz_t25','beta_t25'],'unit_validation':'API checks dimensions/finiteness; caller must enforce SI semantics'}
write_json(dest/'signal_contract.json',contract)
# Portable top-level runtime pins; full server environment is separate provenance.
packages=['torch','numpy','nonlinear-benchmarks','cloudpickle','tqdm','scipy','requests','progressbar','rarfile','matplotlib']
(dest/'requirements-lock.txt').write_text('\n'.join(p+'=='+importlib.metadata.version(p).split('+')[0] for p in packages)+'\n')
shutil.copy2(run/'requirements-lock.txt',dest/'requirements-server-full.txt')
shutil.copy2(ROOT/'scripts/verify_export.py',dest/'examples/verify_export.py')
shutil.copy2(ROOT/'scripts/offline_example.py',dest/'examples/offline_example.py')
shutil.copy2(ROOT/'scripts/reproduce_metrics.py',dest/'examples/reproduce_metrics.py')
shutil.copy2(ROOT/'DEPLOYMENT.md',dest/'README.md')
if (run/'DELIVERY_REPORT.md').exists():shutil.copy2(run/'DELIVERY_REPORT.md',dest/'DELIVERY_REPORT.md')
verified=False;cpu_record=ROOT/'reports/reproduction/cpu.json'
if cpu_record.exists():
    verified_package=Path(json.loads(cpu_record.read_text())['package_source'])
    verified=verified_package.exists() and all((verified_package/f).read_bytes()==(dest/f).read_bytes() for f in ['weights.pt','normalization.json','model_config.json','signal_contract.json','golden_io.npz','predictor/api.py','predictor/model.py'])
if verified:shutil.copytree(ROOT/'reports/reproduction',dest/'evaluation/reproduction')
write_json(dest/'export_provenance.json',{'frozen_weights_sha256':sha256_file(dest/'weights.pt'),'inference_sources_sha256':{p.name:sha256_file(p) for p in (dest/'predictor').glob('*.py')},'verification':'See matching independent verification records in evaluation/reproduction' if verified else 'Pending: run examples/verify_export.py on this package'})
write_json(dest/'package_environment.json',{'python':platform.python_version(),'platform':platform.platform(),'torch':torch.__version__,'tested_host':'this Linux server only; target OS/hardware unverified'})
files={str(p.relative_to(dest)):sha256_file(p) for p in sorted(dest.rglob('*')) if p.is_file()}
write_json(dest/'SHA256SUMS.json',files)
print(dest)
