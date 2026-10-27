"""Independent exported-API metric reconstruction from recorded test anchors.
No training/data-adapter import. Raw data path is an explicit offline-only argument.
"""
from pathlib import Path
import sys,argparse,json
import numpy as np
import torch
ap=argparse.ArgumentParser();ap.add_argument('package');ap.add_argument('dataset');ap.add_argument('--device',default='cpu');ap.add_argument('--output');args=ap.parse_args()
package=Path(args.package).resolve();dataset=Path(args.dataset).resolve();sys.path.insert(0,str(package))
from predictor import Predictor
torch.set_num_threads(1);model=Predictor.load(package,args.device)
rows=[json.loads(s) for s in (dataset/'manifests/prediction_stage1_joint.jsonl').read_text().splitlines()];byid={r['episode_id']:r for r in rows}
positions=json.loads((package/'evaluation/windows_25.json').read_text());groups={}
for episode,t in positions:groups.setdefault(episode,[]).append(t)
scale=np.array(json.loads((package/'normalization.json').read_text())['ystd'])
names=['vx','vy','beta','ax','ay','avz','avy_l1','avy_r1','avy_l2','avy_r2'];sse=np.zeros(10);sse_end=np.zeros(10);baseline=np.zeros(10);n=0
for episode,ts in groups.items():
 row=byid[episode]
 if row['split']!='test':raise ValueError('Non-test anchor')
 folder=dataset/row['path'];meta=json.loads((folder/'metadata.json').read_text());cols=[meta['contract']['state_names'].index(k) for k in names]
 with np.load(folder/'trajectory.npz',allow_pickle=False) as f:y=f['state_si'][:,cols].astype('float32');u=f['action_si'].astype('float32')
 for i in range(0,len(ts),256):
  batch=ts[i:i+256];hy=np.stack([y[t-20:t] for t in batch]);hu=np.stack([u[t-20:t] for t in batch]);fu=np.stack([u[t:t+25] for t in batch]);true=np.stack([y[t+1:t+26] for t in batch])
  pred=model.predict(hy,hu,fu).cpu().numpy();error=pred.astype('float64')-true
  sse+=(error**2).sum((0,1));sse_end+=(error[:,-1]**2).sum(0);baseline+=((np.stack([y[t] for t in batch])[:,None].astype('float64')-true)**2).sum((0,1));n+=len(batch)
actual={'windows':n,'future_nmse':float(np.mean(sse/(n*25)/scale**2)),'rmse_at_0_5s':np.sqrt(sse_end/n).tolist(),'persistence_future_nmse':float(np.mean(baseline/(n*25)/scale**2))}
expected=json.loads((package/'evaluation/metrics.json').read_text())['25']
np.testing.assert_allclose(actual['future_nmse'],expected['models']['SUBNET']['all_future']['nmse_mean_states'],rtol=1e-4,atol=1e-7)
np.testing.assert_allclose(actual['rmse_at_0_5s'],expected['models']['SUBNET']['timepoints']['0.5']['rmse'],rtol=1e-4,atol=1e-6)
np.testing.assert_allclose(actual['persistence_future_nmse'],expected['models']['persistence']['all_future']['nmse_mean_states'],rtol=1e-6)
actual['passed']=True;actual['device']=args.device
text=json.dumps(actual,indent=2);print(text)
if args.output:Path(args.output).write_text(text+'\n')
