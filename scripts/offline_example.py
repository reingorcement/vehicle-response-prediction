"""python examples/offline_example.py [package_directory]"""
from pathlib import Path
import sys
import numpy as np
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from predictor import Predictor
p=Predictor.load(root,'cpu');g=np.load(root/'golden_io.npz')
yhat=p.predict(g['history_y_si'],g['history_u_si'],g['future_u_si'])
print('future SI states [B,25,10]:',tuple(yhat.shape))
print('[AVz_0.1,beta_0.1,AVz_0.3,beta_0.3,AVz_0.5,beta_0.5]:')
print(p.extract_state_features(yhat).cpu().numpy())
