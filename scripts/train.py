"""Native deepSI fit, fixed validation callback, artifacts and epoch early stopping."""
from pathlib import Path
import sys,json,math,random,time,argparse,functools,platform,subprocess,shutil
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from predictor.data import *
from predictor.model import VehicleSUBNET,configuration
import deepSI.fitting as fitting

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--index',required=True);ap.add_argument('--run',required=True);ap.add_argument('--smoke',action='store_true');ap.add_argument('--device',default='cuda:0');args=ap.parse_args()
 run=ROOT/'runs'/args.run;run.mkdir(parents=True,exist_ok=False)
 random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.set_num_threads(1)
 torch.use_deterministic_algorithms(True)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 print('Loading verified manifest',flush=True)
 episodes,parts=load(args.index,verify=True,selection=ROOT/'configs'/'data_selection.json')
 shutil.copy2(ROOT/'configs/data_selection.json',run/'data_selection.json')
 normalization=stats(parts);write_json(run/'normalization.json',normalization)
 train=native_data(parts,'train'); val,positions=validation_data(parts,stride=25)
 if args.smoke: train=train[:12];val=val[:8];positions=positions[:8]
 model=VehicleSUBNET(normalization).to(args.device)
 stride=5;windows=sum(len(range(0,len(d.u)-45,stride)) for d in train);batch=1024
 updates_per_epoch=windows//batch
 if updates_per_epoch<1:raise ValueError('Not enough windows')
 nits=5 if args.smoke else updates_per_epoch*200;freq=5 if args.smoke else updates_per_epoch
 config=configuration(model);config.update(seed=42,optimizer='Adam',learning_rate=.001,batch_size=batch,train_stride=stride,validation_stride=25,
  train_windows=windows,epoch_definition='one shuffled pass over stride=5 valid windows; native data_batcher drops final incomplete batch each pass',
  updates_per_epoch=updates_per_epoch,dropped_per_epoch=windows%batch,max_epochs=200,patience_epochs=20,max_updates=nits,validation_windows=len(val),
  selection='future-only 25-step normalized MSE; current reconstruction excluded',device=args.device,smoke=args.smoke,
  control_admission='pending control tolerance and target-host verification',alerts='not evaluable: no pre-agreed control thresholds',
  peak_rule='earliest maximum absolute value; weak if true peak < 0.05 training std, or range < 0.05 training std',
  evaluation_stride=10,torch_version=torch.__version__,python_version=platform.python_version(),hardware=torch.cuda.get_device_name(0) if 'cuda' in args.device else platform.processor())
 write_json(run/'model_config.json',config);write_json(run/'validation_windows.json',positions)
 write_json(run/'provenance.json',{'manifest':str(Path(args.index).resolve()),'manifest_sha256':sha256_file(Path(args.index)),'selection_sha256':sha256_file(run/'data_selection.json'),'deepSI_commit':config['deepSI_commit'],'source_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for sub in ['predictor','scripts'] for p in (ROOT/sub).glob('*.py')},'training_index_ids':[p['id'] for p in parts if p['split']=='train'],'test_used_for_selection':False})
 (run/'requirements-lock.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
 optimizer=torch.optim.Adam(model.parameters(),lr=.001)
 native_batcher=fitting.data_batcher
 fitting.data_batcher=functools.partial(native_batcher,seed=42)
 checkpoint=run/'native_checkpoints';checkpoint.mkdir();fitting.get_checkpoint_dir=lambda:str(checkpoint)
 fitting.tqdm=functools.partial(fitting.tqdm,disable=True)
 start=time.monotonic();history=[];best=float('inf');best_step=0
 def validation(m,*arrays):
  nonlocal best,best_step
  total=torch.zeros(10,device=args.device,dtype=torch.float64);current=torch.zeros_like(total);count=0
  for i in range(0,len(arrays[0]),512):
   up,yp,uf,yf=[a[i:i+512] for a in arrays];pred=m(up,yp,uf)
   errors=((pred-yf)/m.norm.ystd)**2
   total+=errors[:,1:].double().sum((0,1));current+=errors[:,0].double().sum(0);count+=len(up)
  per_state=total/(count*25);value=float(per_state.mean().item());step=len(history)*freq
  if not np.isfinite(value):raise FloatingPointError('Nonfinite validation')
  improved=value<best
  row={'step':step,'epoch':step/freq,'future_nmse':value,'current_nmse':float((current/count).mean()),'per_state_nmse':per_state.cpu().tolist(),'beta_nmse':float(per_state[2]),'avz_nmse':float(per_state[5]),'seconds':time.monotonic()-start,'improved':improved}
  history.append(row)
  with (run/'validation.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  torch.save(m.state_dict(),run/'last.pt')
  if improved:best=value;best_step=step;torch.save(m.state_dict(),run/'best.pt')
  print(json.dumps(row),flush=True)
  if step-best_step>=20*freq and not args.smoke:raise KeyboardInterrupt('validation patience exhausted')
  return torch.tensor(value,device=args.device)
 result=fitting.fit(model,train,val,n_its=nits,T=26,batch_size=batch,stride=stride,val_freq=freq,optimizer=optimizer,device=args.device,val_fun=validation)
 torch.save(result['last_model'].state_dict(),run/'last.pt')
 torch.save({'model':result['last_model'].state_dict(),'optimizer':result['last_optimizer_state'],'step':history[-1]['step']},run/'resume_last.pt')
 write_json(run/'training_summary.json',{'best_future_nmse':best,'best_step':best_step,'last_step':history[-1]['step'],'epochs_completed':history[-1]['epoch'],'elapsed_seconds':time.monotonic()-start,'stop_reason':'smoke_complete' if args.smoke else ('patience_20' if history[-1]['step']<nits else 'budget_200_epochs'),'best_sha256':sha256_file(run/'best.pt')})
 np.savez(run/'learning_curve.npz',train_nrms=result['NRMS_train'],val_nrms=result['NRMS_val'],steps=result['it_counter'])
 print('FINISHED',run,flush=True)
if __name__=='__main__':main()
