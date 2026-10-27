"""Freeze signal-specific deduplication before smoke/training; never edit raw data."""
from pathlib import Path
import sys,hashlib,json,collections,argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from predictor.data import *
ap=argparse.ArgumentParser();ap.add_argument('index');ap.add_argument('--out',default='configs/data_selection.json');args=ap.parse_args()
target=ROOT/args.out
if target.exists():raise FileExistsError('Selection is immutable; choose a new --out path')
index=Path(args.index);episodes,_=load(index)
seen={};excluded={};mask={};fingerprints={};pairs=0
for e in episodes:
 c=e.metadata['contract'];y=e.arrays['state_si'][:,[c['state_names'].index(n) for n in SOURCE_NAMES]];u=e.arrays['action_si'].astype('float32');y=y.astype('float32')
 key=hashlib.sha256(y.tobytes()+u.tobytes()).hexdigest()
 if key in seen:
  representative=seen[key]
  if representative.split!=e.split:raise ValueError('Full duplicate across frozen splits requires regrouping')
  excluded[e.episode_id]={'reason':'exact selected 10-state/5-action duplicate within same split','representative':representative.episode_id};continue
 seen[key]=e;mask[e.episode_id]=np.zeros(len(u),bool)
 # All consecutive legal 0.5s eval windows, including terminal y[T].
 for a,b in segments(e.effective_valid):
  for s in range(a,b-44):
   key=hashlib.sha256(y[s:s+46].tobytes()+u[s:s+45].tobytes()).digest()
   entry=fingerprints.get(key)
   if entry is None:fingerprints[key]=[e.split,[(e.episode_id,s)],False]
   else:
    entry[1].append((e.episode_id,s))
    if entry[0]!=e.split:entry[2]=True
for split,occurrences,cross in fingerprints.values():
 if not cross:continue
 pairs+=1
 for id,s in occurrences:mask[id][s:s+45]=True
selection={'source_manifest':str(index.resolve()),'manifest_sha256':sha256_file(index),'rule':'Retain reviewed original split; retain first full exact selected-signal duplicate within split. Exclude intervals participating in exact float32 cross-split 20-history + 25-future windows, all splits symmetrically. Applied before model fitting; independent of errors/outcomes. Raw records untouched.',
'excluded_episodes':excluded,'excluded_intervals':{k:[[int(a),int(b)] for a,b in segments(v)] for k,v in mask.items() if v.any()},'cross_split_window_hashes':pairs,'excluded_intervals_count':sum(int(v.sum()) for v in mask.values()),'approximate_duplicate_limit':'No exhaustive approximate/time-warp duplicate proof; scenario, repeat, physical exact windows checked.'}
write_json(target,selection)
print('Excluded episodes',len(excluded),'shared interval count',selection['excluded_intervals_count'],'affected episodes',len(selection['excluded_intervals']),flush=True)
