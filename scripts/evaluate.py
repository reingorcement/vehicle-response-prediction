"""Frozen independent fixed-benchmark evaluation with matched persistence."""
from pathlib import Path
import sys,json,argparse,collections,time,warnings
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from predictor.data import *
from predictor.model import VehicleSUBNET
from predictor.api import Predictor

def metric(pred,true,scale):
 e=(pred-true).astype('float64');mse=np.mean(e*e,axis=tuple(range(e.ndim-1)));mae=np.mean(abs(e),axis=tuple(range(e.ndim-1)))
 return {'rmse':np.sqrt(mse).tolist(),'mae':mae.tolist(),'nrmse_train_std':(np.sqrt(mse)/scale).tolist(),'nmse_mean_states':float(np.mean(mse/scale**2))}

def peaks(pred,true,scale):
 out={}
 for j,name in [(2,'beta'),(5,'avz')]:
  t=true[:,:,j];p=pred[:,:,j];ti=np.argmax(abs(t),axis=1);pi=np.argmax(abs(p),axis=1);ids=np.arange(len(t));tv=t[ids,ti];pv=p[ids,pi]
  valid=(abs(tv)>=.05*scale[j])&(np.ptp(t,axis=1)>=.05*scale[j])
  out[name]={'count':len(t),'meaningful_peak_count':int(valid.sum()),'amplitude_mae_all':float(np.mean(abs(abs(pv)-abs(tv)))),
   'amplitude_mae_meaningful':float(np.mean(abs(abs(pv[valid])-abs(tv[valid])))) if valid.any() else None,
   'sign_accuracy_meaningful':float(np.mean(np.sign(pv[valid])==np.sign(tv[valid]))) if valid.any() else None,
   'peak_time_mae_seconds_meaningful':float(np.mean(abs(pi[valid]-ti[valid]))*.02) if valid.any() else None,
   'tie_rule':'first maximum absolute value','weak_rule':'exclude from sign/time when truth peak or range < 0.05 training std'}
 return out

def run(args):
 torch.set_num_threads(1);warnings.filterwarnings('ignore',message='Beyond 0.5')
 folder=ROOT/'runs'/args.run;out=folder/'evaluation';out.mkdir(exist_ok=False)
 norm=json.loads((folder/'normalization.json').read_text());scale=np.array(norm['ystd']);m=VehicleSUBNET(norm)
 m.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True));m.to(args.device).eval();api=Predictor(m)
 summary=json.loads((folder/'training_summary.json').read_text())
 if sha256_file(folder/'best.pt')!=summary['best_sha256']:raise ValueError('Frozen best changed')
 episodes,parts=load(args.index,verify=True,selection=folder/'data_selection.json')
 write_json(out/'protocol.json',{'frozen_best_sha256':summary['best_sha256'],'evaluation_stride':10,'terminal_anchor_included':True,'test_role':'previously used fixed benchmark','alerts_F1':None,'alerts_reason':'No pre-agreed control thresholds; not evaluable','difficulty':'failed if status != completed; otherwise difficult if max |beta|>.05 rad or max |ay|>4 m/s2 or max |kappa|>.1; else normal','speed_bins_m_s':[10,20],'action_delta_bins_fraction_of_range':[.01,.05]})
 results={};group_rows=[];curves=[];golden=None;golden50=None
 for H in [25,50]:
  predicted=[];truth=[];persist=[];currents=[];measured=[];labels=[];positions=[]
  for p in parts:
   if p['split']!='test' or len(p['u'])<20+H:continue
   end=len(p['u'])-H;anchors=list(range(20,end+1,10))
   if anchors[-1]!=end:anchors.append(end)
   y=p['y'];u=p['u'];meta=p['episode'].metadata
   py=[];cy=[]
   for begin in range(0,len(anchors),512):
    ts=anchors[begin:begin+512];hy=np.stack([y[t-20:t] for t in ts]);hu=np.stack([u[t-20:t] for t in ts]);fu=np.stack([u[t:t+H] for t in ts])
    z=api.encode(hy,hu);pred=api.rollout(z,fu).cpu().numpy();py.extend(pred);cy.extend(api.predict_current(z).cpu().numpy())
    if golden is None and H==25:
     golden=dict(history_y_si=hy[:2],history_u_si=hu[:2],future_u_si=fu[:2],prediction=pred[:2],current=api.predict_current(z).cpu().numpy()[:2],z=z.cpu().numpy()[:2])
    if golden50 is None and H==50:
     golden50=dict(history_y_si_50=hy[:2],history_u_si_50=hu[:2],future_u_si_50=fu[:2],prediction_50=pred[:2])
   py=np.array(py);cy=np.array(cy);yy=np.stack([y[t+1:t+H+1] for t in anchors]);current=np.stack([y[t] for t in anchors]);pp=np.repeat(current[:,None],H,axis=1)
   predicted.append(py);truth.append(yy);persist.append(pp);currents.append(cy);measured.append(current)
   road=meta['scenario'].get('road',{}).get('type','unknown');status=meta['status'];grp=meta.get('repeat_group_id') or meta['family_id']
   raw=p['episode'].arrays['raw_export'];ex=meta['contract']['export_names'];ks=[ex.index('Kappa_'+w) for w in ['L1','R1','L2','R2']]
   for i,t in enumerate(anchors):
    du=np.max(abs(np.diff(u[t-1:t+H],axis=0))/np.array([280.]*4+[np.deg2rad(539.0661818181818)]))
    difficulty='failed' if status!='completed' else ('difficult' if np.max(abs(yy[i,:,2]))>.05 or np.max(abs(yy[i,:,4]))>4 or np.max(abs(raw[p['start']+t:p['start']+t+H+1,ks]))>.1 else 'normal')
    mu_cols=[ex.index('MuX_'+w) for w in ['L1','R1','L2','R2']]
    mu=raw[p['start']+t:p['start']+t+H+1,mu_cols]
    mu_bin='low_<0.4' if np.min(mu)<.4 else ('medium_0.4-0.7' if np.min(mu)<.7 else 'high_>=0.7')
    crossing=bool(np.max(np.ptp(mu,axis=0))>.02)
    labels.append({'road':road,'friction':mu_bin,'friction_change':'changing' if crossing else 'constant','status':status,'difficulty':difficulty,'speed':'<10' if current[i,0]<10 else ('10-20' if current[i,0]<20 else '>=20'),'action_delta':'<1%' if du<.01 else ('1-5%' if du<.05 else '>=5%'),'group':grp,'episode':p['id']})
    positions.append([p['id'],p['start']+t])
   for name,pr in [('SUBNET',py),('persistence',pp)]:
    group_rows.append({'horizon':H,'id':p['id'],'group':grp,'model':name,'windows':len(py),'squared_error_sum':np.sum(((pr-yy)/scale)**2,axis=(0,1)).tolist(),'physical_squared_error_sum':np.sum((pr.astype('float64')-yy)**2,axis=(0,1)).tolist()})
   if H==25 and road not in [c['road'] for c in curves]:curves.append({'road':road,'id':p['id'],'true':yy[len(yy)//2].tolist(),'prediction':py[len(py)//2].tolist(),'persistence':pp[len(pp)//2].tolist()})
  pred=np.concatenate(predicted);true=np.concatenate(truth);base=np.concatenate(persist);curr=np.concatenate(currents);meas=np.concatenate(measured)
  res={'windows':len(pred),'episodes':len(set(l['episode'] for l in labels)),'groups':len(set(l['group'] for l in labels)),'models':{}}
  for name,pr in [('SUBNET',pred),('persistence',base)]:
   result={'all_future':metric(pr,true,scale),'timepoints':{},'windows':{},'peak_0_5s':peaks(pr[:,:25],true[:,:25],scale)}
   for k in ([5,15,25] if H==25 else [50]):result['timepoints'][str(k*.02)]=metric(pr[:,k-1],true[:,k-1],scale)
   for k in ([15,25] if H==25 else [50]):result['windows'][str(k*.02)]=metric(pr[:,:k],true[:,:k],scale)
   result['strata']={}
   for field in ['road','friction','friction_change','status','difficulty','speed','action_delta']:
    result['strata'][field]={}
    for v in sorted(set(l[field] for l in labels)):
     ix=np.array([l[field]==v for l in labels]);result['strata'][field][v]={'windows':int(ix.sum()),**metric(pr[ix],true[ix],scale)}
   res['models'][name]=result
  res['current_reconstruction']=metric(curr,meas,scale)
  results[str(H)]=res
  write_json(out/f'windows_{H}.json',positions)
  np.savez_compressed(out/f'error_curves_{H}.npz',subnet_rmse=np.sqrt(np.mean((pred.astype('float64')-true)**2,axis=0)),persistence_rmse=np.sqrt(np.mean((base.astype('float64')-true)**2,axis=0)))
  print('Evaluated',H,'windows',len(pred),'NMSE',res['models']['SUBNET']['all_future']['nmse_mean_states'],flush=True)
 write_json(out/'metrics.json',results);write_json(out/'episode_sums.json',group_rows);write_json(out/'typical_curves.json',curves)
 np.savez(out/'golden_io.npz',**golden,**golden50)
 # Group bootstrap of difference in natural-window weighted mean NMSE, no window independence claim.
 bootstrap={};rng=np.random.default_rng(42)
 for H in [25,50]:
  sums=collections.defaultdict(lambda:np.zeros(3))
  for row in group_rows:
   if row['horizon']!=H:continue
   v=sums[row['group']];v[0 if row['model']=='SUBNET' else 1]+=sum(row['squared_error_sum'])
   if row['model']=='SUBNET':v[2]+=row['windows']*H*10
  a=np.array(list(sums.values()));ix=rng.integers(0,len(a),(2000,len(a)));b=a[ix].sum(1);difference=(b[:,0]-b[:,1])/b[:,2]
  bootstrap[str(H)]={'groups':len(a),'replicates':2000,'nmse_subnet_minus_persistence_ci95':np.percentile(difference,[2.5,97.5]).tolist(),'scope':'fixed benchmark group resampling, not unseen scenario guarantee'}
 write_json(out/'group_bootstrap.json',bootstrap)
 # Sensitivity only, NOT counterfactual accuracy.
 fu=golden['future_u_si'].copy();z=api.encode(golden['history_y_si'],golden['history_u_si']);ref=api.rollout(z,fu).cpu().numpy();sensitivity={}
 for name,delta in [('common_torque',[10,10,10,10,0]),('differential_torque',[-10,10,-10,10,0]),('steering',[0,0,0,0,.01])]:
  changed=api.rollout(z,fu+np.array(delta,dtype='float32')).cpu().numpy();sensitivity[name]={'delta_si':delta,'mean_change_at_0_5s':np.mean(changed[:,-1]-ref[:,-1],axis=0).tolist(),'interpretation':'model sensitivity only; no paired counterfactual ground truth'}
 write_json(out/'action_sensitivity.json',sensitivity)
 # Diagnostic consistency, not replacement of measured beta labels.
 write_json(out/'limitations.json',{'unknown_future_friction':True,'no_roll_output_or_rollover_claim':True,'closed_loop_validated':False,'target_host_validated':False,'control_tolerances_defined':False,'one_seed_only':True,'one_second_outside_training':True,'action_domain':'scripted and rate-limited commands; fast ordinary SAC/DSAC commands not validated','vehicle_match_to_deployment':'not established; source/solver hashes in audit'})
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,2,figsize=(10,7))
 for row,H in enumerate([25,50]):
  a=np.load(out/f'error_curves_{H}.npz')
  for col,(j,name) in enumerate([(2,'beta (rad)'),(5,'AVz (rad/s)')]):
   ax=axes[row,col];t=np.arange(1,H+1)*.02
   ax.plot(t,a['subnet_rmse'][:,j],label='SUBNET');ax.plot(t,a['persistence_rmse'][:,j],label='Persistence');ax.set(xlabel='Future seconds',ylabel='RMSE '+name);ax.legend();ax.grid()
 fig.tight_layout();fig.savefig(out/'key_response_rmse.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(len(curves),2,figsize=(10,3*len(curves)),squeeze=False)
 for row,c in enumerate(curves):
  for col,(j,name) in enumerate([(2,'beta'),(5,'AVz')]):
   ax=axes[row,col]
   for key in ['true','prediction','persistence']:ax.plot(np.arange(1,26)*.02,np.array(c[key])[:,j],label=key)
   ax.set_title(c['road']+' '+name);ax.legend()
 fig.tight_layout();fig.savefig(out/'typical_curves.png',dpi=140);plt.close(fig)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--index',required=True);ap.add_argument('--run',required=True);ap.add_argument('--device',default='cuda:0');run(ap.parse_args())
