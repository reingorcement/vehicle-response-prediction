"""Run from any CWD, preferably python -I. Only package-local source is added."""
from pathlib import Path
import sys,argparse,json,time,platform,hashlib
import numpy as np
import torch
ap=argparse.ArgumentParser();ap.add_argument('package');ap.add_argument('--device',default='cpu');ap.add_argument('--output');args=ap.parse_args()
root=Path(args.package).resolve();sys.path.insert(0,str(root))
from predictor import Predictor
hashes=json.loads((root/'SHA256SUMS.json').read_text())
for name,expected in hashes.items():
 if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:raise ValueError('Corrupt package '+name)
torch.set_num_threads(1);model=Predictor.load(root,args.device);g=np.load(root/'golden_io.npz')
actual=model.predict(g['history_y_si'],g['history_u_si'],g['future_u_si']).cpu().numpy()
np.testing.assert_allclose(actual,g['prediction'],rtol=2e-4,atol=2e-5)
actual50=model.predict(g['history_y_si_50'],g['history_u_si_50'],g['future_u_si_50']).cpu().numpy()
np.testing.assert_allclose(actual50,g['prediction_50'],rtol=2e-4,atol=2e-5)
z=model.encode(g['history_y_si'],g['history_u_si']);current=model.predict_current(z).cpu().numpy()
np.testing.assert_allclose(current,g['current'],rtol=2e-4,atol=2e-5)
features=model.extract_state_features(torch.as_tensor(actual));np.testing.assert_allclose(features[:,0],actual[:,4,5])
y=torch.as_tensor(g['history_y_si'][:1],device=args.device);u=torch.as_tensor(g['history_u_si'][:1],device=args.device);future=torch.as_tensor(g['future_u_si'][:1],device=args.device);z=model.encode(y,u)
def synchronize():
 if args.device.startswith('cuda'):torch.cuda.synchronize()
latency={}
for name,fn in [('encode',lambda:model.encode(y,u)),('step',lambda:model.step(z,future[:,0])),('rollout25',lambda:model.rollout(z,future)),('predict25',lambda:model.predict(y,u,future))]:
 for _ in range(30):fn()
 times=[]
 for _ in range(300):
  synchronize();start=time.perf_counter_ns();fn();synchronize();times.append((time.perf_counter_ns()-start)/1e6)
 latency[name]={'p50_ms':float(np.percentile(times,50)),'p95_ms':float(np.percentile(times,95)),'p99_ms':float(np.percentile(times,99))}
report={'device':args.device,'max_abs_golden_difference':float(abs(actual-g['prediction']).max()),'rtol':2e-4,'atol':2e-5,'latency':latency,'torch':torch.__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':torch.get_num_threads(),'batch':1,'dtype':'float32','samples':300,'warmup':30,'package_source':str(root),'passed':True}
if args.device.startswith('cuda'):report['gpu']=torch.cuda.get_device_name(torch.device(args.device))
text=json.dumps(report,indent=2);print(text)
if args.output:Path(args.output).write_text(text+'\n')
