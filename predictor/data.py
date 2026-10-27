"""Read-only v5.1 adaptation of audited CarSim records."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'vendor'))
from legacy_reader.episodes import load_episode_index, sha256_file
NAMES = ['vx','vy','beta','ax','ay','avz','omega_fl','omega_fr','omega_rl','omega_rr']
SOURCE_NAMES = ['vx','vy','beta','ax','ay','avz','avy_l1','avy_r1','avy_l2','avy_r2']
UNITS = ['m/s','m/s','rad','m/s2','m/s2']+['rad/s']*5
ACTIONS = ['IMP_MY_OUT_D1_L','IMP_MY_OUT_D1_R','IMP_MY_OUT_D2_L','IMP_MY_OUT_D2_R','IMP_STEER_SW']
FLOOR_Y = np.array([1e-3,1e-3,1e-5,1e-3,1e-3,1e-5,1e-3,1e-3,1e-3,1e-3])
FLOOR_U = np.array([1e-2]*4+[1e-5])

def write_json(path, value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())+'\n')

def segments(valid):
    edges = np.diff(np.r_[False,valid,False].astype(int))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))

def load(index, verify=True, selection=None):
    episodes = load_episode_index(index,verify_hashes=verify)
    selection={} if selection is None else json.loads(Path(selection).read_text())
    if selection and selection['manifest_sha256']!=sha256_file(Path(index)):
        raise ValueError('Selection belongs to a different manifest')
    result=[]
    for e in episodes:
        if e.episode_id in selection.get('excluded_episodes',{}): continue
        c=e.metadata['contract']
        if c['schema_version']!='carsim_worldmodel_v1' or c['control_dt_s']!=.02:
            raise ValueError('Unsupported schema or dt')
        cols=[c['state_names'].index(n) for n in SOURCE_NAMES]
        if [c['state_units'][i] for i in cols]!=UNITS: raise ValueError('Unit mismatch')
        if c.get('solver_dt_s')!=.0005 or c.get('native_input_latency_s')!=.0005:
            raise ValueError('Unexpected solver timing; audit before training')
        if [v['mode'] for v in c['native_imports']]!=[1]*5: raise ValueError('Not REPLACE commands')
        valid=e.effective_valid.copy()
        for a,b in selection.get('excluded_intervals',{}).get(e.episode_id,[]): valid[a:b]=False
        for start,end in segments(valid):
            result.append(dict(id=e.episode_id,split=e.split,start=int(start),end=int(end),
                y=e.arrays['state_si'][start:end+1,cols].astype('float32'),
                u=e.arrays['action_si'][start:end].astype('float32'),episode=e))
    return episodes,result

def native_data(parts, split):
    from nonlinear_benchmarks import Input_output_data
    return [Input_output_data(p['u'],p['y'][:-1],sampling_time=.02,name=p['id'])
            for p in parts if p['split']==split and len(p['u'])>=46]

def validation_data(parts, stride=25):
    from nonlinear_benchmarks import Input_output_data
    out=[]; positions=[]
    for p in parts:
        if p['split']!='validation': continue
        for s in range(0,len(p['u'])-45,stride):
            out.append(Input_output_data(p['u'][s:s+46],p['y'][s:s+46],sampling_time=.02))
            positions.append([p['id'],p['start']+s+20])
    return out,positions

def stats(parts):
    us=np.concatenate([p['u'] for p in parts if p['split']=='train']).astype('float64')
    ys=np.concatenate([p['y'] for p in parts if p['split']=='train']).astype('float64')
    out={'sampling_time':.02,'population':'unique valid training samples, states include terminal y[T]; ddof=0'}
    for k,x,floor in [('u',us,FLOOR_U),('y',ys,FLOOR_Y)]:
        std=x.std(0)
        out.update({k+'mean':x.mean(0).tolist(),k+'std':np.maximum(std,floor).tolist(),k+'std_raw':std.tolist(),k+'std_floor':floor.tolist(),k+'floor_triggered':np.flatnonzero(std<floor).tolist(),k+'count':len(x)})
    return out
