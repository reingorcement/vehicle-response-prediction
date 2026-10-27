"""Public local inference API. All arguments are SI; outputs remain SI."""
from pathlib import Path
from collections import deque
import json,warnings
import numpy as np
import torch
from .model import VehicleSUBNET,COMMIT

class Predictor:
    def __init__(self,model):
        self.model=model.eval()
    @classmethod
    def load(cls,folder,device='cpu'):
        folder=Path(folder); cfg=json.loads((folder/'model_config.json').read_text())
        expected={'deepSI_commit':COMMIT,'nu':5,'ny':10,'nz':16,'history':20,'dt':.02,'future':25,'supervision_labels':26,'feedthrough':False}
        if any(cfg.get(k)!=v for k,v in expected.items()): raise ValueError('Unsupported model contract')
        contract=json.loads((folder/'signal_contract.json').read_text())
        if contract.get('state_order')!=['vx','vy','beta','ax','ay','avz','omega_fl','omega_fr','omega_rl','omega_rr'] or contract.get('action_order')!=['IMP_MY_OUT_D1_L','IMP_MY_OUT_D1_R','IMP_MY_OUT_D2_L','IMP_MY_OUT_D2_R','IMP_STEER_SW']:
            raise ValueError('Signal order mismatch')
        if contract.get('state_units')!=['m/s','m/s','rad','m/s2','m/s2']+['rad/s']*5 or contract.get('action_units')!=['Nm']*4+['rad']:
            raise ValueError('SI unit contract mismatch')
        norm=json.loads((folder/'normalization.json').read_text())
        m=VehicleSUBNET(norm)
        m.load_state_dict(torch.load(folder/'weights.pt',map_location='cpu',weights_only=True))
        for k in ('umean','ustd','ymean','ystd','sampling_time'):
            if not torch.equal(getattr(m.norm,k),torch.tensor(norm[k],dtype=torch.float32)): raise ValueError('Normalization metadata/weights mismatch')
        for mod in (m.encoder,m.f,m.h):
            for k in ('umean','ustd','ymean','ystd'):
                if hasattr(mod,k) and not torch.equal(getattr(mod,k),getattr(m.norm,k)): raise ValueError('Inconsistent native normalization')
        return cls(m.to(device))
    @property
    def device(self): return next(self.model.parameters()).device
    def _input(self,x,shape,name):
        x=torch.as_tensor(x,dtype=torch.float32,device=self.device)
        if x.ndim!=len(shape) or any(s is not None and x.shape[i]!=s for i,s in enumerate(shape)) or x.shape[0]<1:
            raise ValueError(f'{name}: expected {shape}, got {tuple(x.shape)}')
        if not torch.isfinite(x).all(): raise ValueError(name+' contains NaN/Inf')
        return x.contiguous()
    @torch.inference_mode()
    def encode(self,history_y_si,history_u_si,*,history_valid=True):
        if not bool(np.all(history_valid)): raise ValueError('20 real consecutive history samples required')
        y=self._input(history_y_si,(None,20,10),'history_y_si');u=self._input(history_u_si,(y.shape[0],20,5),'history_u_si')
        return self.model.encoder(u,y)
    @torch.inference_mode()
    def predict_current(self,z_t):
        return self.model.h(self._input(z_t,(None,16),'z_t'))
    @torch.inference_mode()
    def step(self,z_t,u_t_si):
        z=self._input(z_t,(None,16),'z_t');u=self._input(u_t_si,(z.shape[0],5),'u_t_si')
        z=self.model.f(z,u);return z,self.model.h(z)
    @torch.inference_mode()
    def rollout(self,z_t,future_u_si):
        z=self._input(z_t,(None,16),'z_t');u=self._input(future_u_si,(z.shape[0],None,5),'future_u_si')
        if u.shape[1]<1: raise ValueError('H must be positive')
        if u.shape[1]>25: warnings.warn('Beyond 0.5 s training horizon: extrapolation stress test',stacklevel=2)
        zs=[]
        for uk in u.unbind(1): z=self.model.f(z,uk);zs.append(z)
        states=torch.stack(zs,1);b,h,_=states.shape
        result=self.model.h(states.reshape(b*h,16)).reshape(b,h,10)
        if not torch.isfinite(result).all(): raise FloatingPointError('Nonfinite model prediction')
        return result
    def predict(self,history_y_si,history_u_si,future_u_si,*,history_valid=True):
        return self.rollout(self.encode(history_y_si,history_u_si,history_valid=history_valid),future_u_si)
    @staticmethod
    def extract_state_features(prediction):
        if prediction.ndim!=3 or prediction.shape[1]<25 or prediction.shape[2]!=10: raise ValueError('At least [B,25,10] required')
        finite=torch.isfinite(prediction).all() if torch.is_tensor(prediction) else np.isfinite(prediction).all()
        if not finite: raise ValueError('Nonfinite predicted features')
        return prediction[:,[4,14,24]][:,:,[5,2]].reshape(prediction.shape[0],6)

class HistoryBuffer:
    """Append (measured y_t, actually applied u_t) AFTER predicting at t.
    At cycle t the buffer must end at t-1. Reset at every episode/reset/fault.
    """
    def __init__(self): self.reset()
    def reset(self): self.y=deque(maxlen=20);self.u=deque(maxlen=20);self.last_time=None
    @property
    def ready(self): return len(self.y)==20
    def append(self,t,y_si,u_si):
        y=np.asarray(y_si);u=np.asarray(u_si)
        if y.shape!=(10,) or u.shape!=(5,) or not np.isfinite(y).all() or not np.isfinite(u).all() or not np.isfinite(t): raise ValueError('Invalid real history sample')
        if self.last_time is not None and not np.isclose(t-self.last_time,.02,rtol=0,atol=1e-7):
            self.reset();raise ValueError('History discontinuity: buffer cleared; rewarm required')
        self.y.append(y.copy());self.u.append(u.copy());self.last_time=float(t)
    def arrays(self):
        if not self.ready: raise ValueError('History not ready')
        return np.stack(self.y)[None],np.stack(self.u)[None]
