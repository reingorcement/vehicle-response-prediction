from pathlib import Path
import sys,hashlib,collections
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from predictor.data import *
index=sys.argv[1];episodes,parts=load(index,verify=False,selection=ROOT/'configs/data_selection.json')
seen={};counts={};windows=[]
for p in parts:
 for s in range(len(p['u'])-44):
  # Float32 is the actual model input precision: repeat check after conversion.
  key=hashlib.sha256(p['y'][s:s+46].tobytes()+p['u'][s:s+45].tobytes()).digest()
  if key in seen and seen[key]!=p['split']:raise ValueError('Shared float32 windows remain')
  seen[key]=p['split']
 windows.append(dict(id=p['id'],split=p['split'],start=p['start'],end=p['end'],native_stride5=len(range(0,len(p['u'])-45,5)),eval25_stride1=max(0,len(p['u'])-44),eval50_stride1=max(0,len(p['u'])-69),too_short_native=len(p['u'])<46))
for split in ['train','validation','test']:
 ps=[p for p in parts if p['split']==split];rs=[r for r in windows if r['split']==split]
 counts[split]={'episodes':len(set(p['id'] for p in ps)),'segments':len(ps),'transitions':sum(len(p['u']) for p in ps),'groups':len(set(p['episode'].metadata.get('repeat_group_id') or p['episode'].metadata['family_id'] for p in ps)),'short_segments':sum(r['too_short_native'] for r in rs),'native_windows_stride5':sum(r['native_stride5'] for r in rs),'eval25_stride1':sum(r['eval25_stride1'] for r in rs),'eval50_stride1':sum(r['eval50_stride1'] for r in rs)}
write_json(ROOT/'reports/selected_data.json',{'counts':counts,'cross_split_full_window_duplicates_float32':0,'selection_sha256':sha256_file(ROOT/'configs/data_selection.json')})
write_json(ROOT/'reports/selected_segments.json',windows)
print(counts)
