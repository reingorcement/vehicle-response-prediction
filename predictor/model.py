"""Unchanged deepSI MLP-SUBNET with registered normalization buffers."""
from pathlib import Path
import sys
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vendor'/'deepSI'))
from deepSI import SUBNET, Norm
COMMIT='3851ebda19144c658e0efc9beed25d3c916ed8d5'

class BufferNorm(Norm, nn.Module):
    def __init__(self, statistics):
        nn.Module.__init__(self)
        for key in ('umean','ustd','ymean','ystd','sampling_time'):
            self.register_buffer(key,torch.tensor(statistics[key],dtype=torch.float32))

class VehicleSUBNET(SUBNET):
    def __init__(self, statistics):
        super().__init__(nu=5,ny=10,norm=BufferNorm(statistics),nx=16,nb=20,na=20,feedthrough=False)
        # Upstream's E/F/G normalizers keep ordinary tensors. Register every one.
        for mod in (self.f,self.h,self.encoder):
            for name in ('umean','ustd','ymean','ystd'):
                if hasattr(mod,name):
                    value=getattr(mod,name).detach().clone();delattr(mod,name)
                    mod.register_buffer(name,value)

    def forward(self, upast, ypast, ufuture, yfuture=None):
        # Native sliding-window gathers may retain noncontiguous strides;
        # upstream MLP flattens via view(). Layout adaptation only.
        return super().forward(upast.contiguous(),ypast.contiguous(),ufuture.contiguous(),yfuture)

def configuration(model):
    return dict(version='v5.1',deepSI_commit=COMMIT,nu=5,ny=10,nz=16,history=20,dt=.02,future=25,supervision_labels=26,feedthrough=False,
        networks={name:str(getattr(model,name)) for name in ['encoder','f','h']},
        parameter_count=sum(p.numel() for p in model.parameters()),n_hidden_layers=2,n_hidden_nodes=64,activation='Tanh',linear_skip=True,
        dtype='float32',history_end='t-1',first_future='t+1',stress_horizon=50)
