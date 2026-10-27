import copy
import numpy as np
import pytest,torch
from predictor.model import VehicleSUBNET
from predictor.api import Predictor,HistoryBuffer
from deepSI.models import past_future_arrays
from nonlinear_benchmarks import Input_output_data

def norm(): return dict(umean=[2.]*5,ustd=[3.]*5,ymean=list(range(10)),ystd=[.3]*10,sampling_time=.02)

def test_native_indices_and_terminal_window():
    u=np.repeat(np.arange(51)[:,None],5,axis=1);y=np.repeat(np.arange(52)[:,None],10,axis=1)
    arrays,ids=past_future_arrays(Input_output_data(u,y[:-1]),20,20,T=26)
    up,yp,uf,yf=arrays
    assert len(ids)==6
    assert torch.equal(up[0,:,0],torch.arange(20.))
    assert torch.equal(yf[0,:,0],torch.arange(20.,46.))
    assert uf[ids[-1],-1,0]==50 # real extra command, last scored label y50
    assert len(range(20,len(u)-25+1))==7 # public evaluation also scores final y51
    m=VehicleSUBNET(norm())
    gathered=[a[ids] for a in arrays]
    assert m(*gathered).shape==(6,26,10)

def test_native_future_and_unused_last_action():
    torch.manual_seed(42);m=VehicleSUBNET(norm());p=Predictor(m)
    up=torch.randn(2,20,5);yp=torch.randn(2,20,10);uf=torch.randn(2,26,5)
    with torch.no_grad(): out=m(up,yp,uf)
    torch.testing.assert_close(m(up,yp,uf,torch.randn(2,26,10)*1e6),out,rtol=0,atol=0)
    torch.testing.assert_close(out[:,1:],p.predict(yp,up,uf[:,:25]))
    changed=uf.clone();changed[:,-1]+=1e6
    torch.testing.assert_close(m(up,yp,changed),out,rtol=0,atol=0)
    z=p.encode(yp,up);zn,yn=p.step(z,uf[:,0]);torch.testing.assert_close(yn,out[:,1])
    feat=p.extract_state_features(out[:,1:]);torch.testing.assert_close(feat[:,0],out[:,5,5])
    with pytest.raises(ValueError):p.encode(yp,up,history_valid=False)
    with pytest.raises(ValueError):p.encode(yp[:,:19],up)
    with pytest.raises(ValueError):p.step(z,torch.full((2,5),float('nan')))

@pytest.mark.parametrize('device',['cpu','cuda'])
def test_buffers_and_gradients(device,tmp_path):
    if device=='cuda' and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    m=VehicleSUBNET(norm()).to(device)
    up=torch.randn(3,20,5,device=device);yp=torch.randn(3,20,10,device=device);u=torch.randn(3,26,5,device=device)
    loss=((m(up,yp,u)/m.norm.ystd)**2).mean();loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    state=copy.deepcopy(m.cpu().state_dict());torch.save(state,tmp_path/'weights.pt')
    m2=VehicleSUBNET(norm());m2.load_state_dict(torch.load(tmp_path/'weights.pt',weights_only=True,map_location='cpu'))
    assert 'encoder.umean' in state and 'norm.ystd' in state
    torch.testing.assert_close(m(up.cpu(),yp.cpu(),u.cpu()),m2(up.cpu(),yp.cpu(),u.cpu()),rtol=0,atol=0)

def test_real_history_warmup():
    b=HistoryBuffer()
    for i in range(20):
        assert not b.ready;b.append(i*.02,np.ones(10)*i,np.ones(5)*i)
    assert b.ready and b.arrays()[0][0,-1,0]==19
    with pytest.raises(ValueError):b.append(2.,np.zeros(10),np.zeros(5))
    assert not b.ready
