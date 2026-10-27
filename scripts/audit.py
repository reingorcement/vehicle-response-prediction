from pathlib import Path
import sys,json,collections,hashlib,argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from predictor.data import *
ap=argparse.ArgumentParser();ap.add_argument('index');ap.add_argument('--out',default='reports/audit_final');args=ap.parse_args()
index=Path(args.index); out=ROOT/args.out;out.mkdir(parents=True,exist_ok=False)
rows=[json.loads(s) for s in index.read_text().splitlines()]
write_json(out/'candidate_manifest.json',{'source':str(index.resolve()),'sha256':sha256_file(index),'count':len(rows),'selection':'explicit prediction_stage1_joint manifest only; archives/diagnostics/legacy_pending excluded'})
print('Verifying receipts and all arrays for',len(rows),'episodes',flush=True)
episodes,parts=load(index)
records=[]; signatures=collections.defaultdict(list); payloads={}; blocks={}; overlaps=[]; duplicates=[]
for e in episodes:
 a=e.arrays;m=e.metadata;c=m['contract']; y=a['state_si'][:,[c['state_names'].index(n) for n in SOURCE_NAMES]];u=a['action_si'];v=e.effective_valid
 p=json.loads((e.path/'runtime/provenance.json').read_text()); n=len(u)
 # Recompute physical payload and exact overlapping 100-frame blocks, at 20-frame stride.
 physical=np.c_[y[:-1],u]; digest=hashlib.sha256(physical.tobytes()).hexdigest()
 if digest in payloads: duplicates.append([payloads[digest],[e.episode_id,e.split]])
 else: payloads[digest]=[e.episode_id,e.split]
 for s in range(0,n-99,20):
  key=hashlib.sha256(physical[s:s+100].tobytes()).hexdigest()
  if key in blocks and blocks[key][0]!=e.split: overlaps.append([blocks[key],e.split,e.episode_id,s])
  blocks[key]=(e.split,e.episode_id,s)
 scenario=dict(m['scenario']); scenario.pop('seed',None)
 signatures[json.dumps(scenario,sort_keys=True)].append([e.episode_id,e.split])
 raw=a['raw_export']; ex=c['export_names']; kappa=raw[:,[ex.index('Kappa_'+w) for w in ['L1','R1','L2','R2']]]
 record=dict(id=e.episode_id,split=e.split,group=m.get('repeat_group_id') or m['family_id'],family=m['scenario']['family'],status=m['status'],reason=m['reason'],road=m['scenario'].get('road',{}),n=n,valid=int(v.sum()),invalid=int((~v).sum()),
  dt_min=float(np.diff(a['t']).min()),dt_max=float(np.diff(a['t']).max()),initial_command_si=None if e.initial_command_si is None else e.initial_command_si.tolist(),
  duplicate_adjacent_states=int(np.all(np.diff(y,axis=0)==0,axis=1).sum()),nonfinite_states=int((~np.isfinite(y)).sum()),
  solver_sha256=p.get('solver_sha256'),vehicle_source_sha256=p.get('source_sha256'),collection_code=m.get('collection_code_sha256'),
  max_abs_kappa=float(np.nanmax(abs(kappa))),max_abs_beta=float(np.nanmax(abs(y[:,2]))),max_abs_avz_horizontal_difference=float(np.nanmax(abs(y[:,5]-a['state_si'][:,-1]))),
  strong_braking_states=int((y[:,3]<-3).sum()),high_beta_states=int((abs(y[:,2])>.05).sum()),
  native_windows_stride1=sum(max(0,b-a-45) for a,b in segments(v)),eval25_windows_stride1=sum(max(0,b-a-44) for a,b in segments(v)),
  training_tail_windows_excluded=sum(b-a>=45 for a,b in segments(v)),y_min=np.nanmin(y,axis=0).tolist(),y_max=np.nanmax(y,axis=0).tolist(),u_min=np.nanmin(u,axis=0).tolist(),u_max=np.nanmax(u,axis=0).tolist(),max_abs_du=np.nanmax(abs(np.diff(u,axis=0)),axis=0).tolist())
 records.append(record)
exact_scenarios=[v for v in signatures.values() if len(set(r[1] for r in v))>1]
write_json(out/'overlap_checks.json',{'selected_signal_duplicates':duplicates,'cross_split_exact_100_frame_blocks':overlaps,'cross_split_same_scenario_ignoring_seed':exact_scenarios,'limitation':'Exact block scan does not prove absence of approximate or arbitrarily cropped duplicates; immutable family/repeat group isolation independently verified.'})
print('Overlaps',len(overlaps),'same scenarios',len(exact_scenarios),'duplicates',len(duplicates),flush=True)
write_json(out/'episodes.json',records)
write_json(out/'normalization.json',stats(parts))
summary={'episodes':len(episodes),'splits':dict(collections.Counter(e.split for e in episodes)),'groups':{s:len(set(r['group'] for r in records if r['split']==s)) for s in ['train','validation','test']},'status':dict(collections.Counter(e.metadata['status'] for e in episodes)), 'native_input_latency_s':.0005,'solver_dt_s':.0005,'raw_state_conversion':'full 24-state reconstruction verified incl AVz; no double acceleration conversion', 'hash_verification':'all receipt members + manifest checked','unseen_test':False,'test_designation':'previously used fixed benchmark, not a newly untouched generalization test','counts':{s:{k:sum(r[k] for r in records if r['split']==s) for k in ['n','valid','invalid','native_windows_stride1','eval25_windows_stride1','training_tail_windows_excluded','nonfinite_states','duplicate_adjacent_states','strong_braking_states','high_beta_states']} for s in ['train','validation','test']}}
for s in ['train','validation','test']:
 ps=[p for p in parts if p['split']==s]
 coverage={}
 for name,values in [('state',np.concatenate([p['y'] for p in ps])),('action',np.concatenate([p['u'] for p in ps])),('action_delta',np.concatenate([np.diff(p['u'],axis=0) for p in ps]))]:
  coverage[name]={'percentiles':[0,1,5,50,95,99,100],'values':np.percentile(values,[0,1,5,50,95,99,100],axis=0).tolist()}
 write_json(out/f'coverage_{s}.json',coverage)
write_json(out/'summary.json',summary)
(out/'selected_manifest.jsonl').write_text(index.read_text())
print((out/'summary.json').read_text(),flush=True)
