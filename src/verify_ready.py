"""End-to-end checks of the full method, independent of external benchmarks."""
import argparse
from pathlib import Path
import numpy as np
import torch

from calibrate import source
from deep_okhs import DeepOKHS
from run import ROOT,json_file


def oscillator():
    t = np.linspace(0,4,81)
    x,v = np.random.default_rng(617).uniform(-1,1,(2,96,1))
    y = np.stack([x*np.cos(t)+v*np.sin(t),v*np.cos(t)-x*np.sin(t)],axis=-1)
    return t,y


def verify(out):
    out.mkdir(parents=True,exist_ok=False)
    t,y = oscillator()
    train,val,test = np.split(y,[48,64])
    np.savez_compressed(out/'oscillator.npz',time=t,train=train,validation=val)
    np.save(out/'observed.npy',test[:,:21])
    DeepOKHS.fit(train,val,t,21,out/'ode',q=1.)
    model = DeepOKHS.load(out/'ode'/'model.pt')
    future = model.predict(test[:,:21])
    mse = np.mean((future-test[:,21:])**2)
    persistence = np.mean((test[:,20:21]-test[:,21:])**2)
    if not mse < 1e-6:
        raise AssertionError('Failed ordinary oscillator check')
    np.save(out/'forecast.npy',future)
    with np.load(source('lotka',41)/'data.npz') as f:
        DeepOKHS.fit(f['train'],f['validation'],f['time'],41,out/'fractional',q=.8)
    with np.load(ROOT/'results'/'joint'/'lotka'/'41'/'fresh.npz') as f:
        target,old = f['truth'][:,41:],f['joint'][:,41:]
        new = DeepOKHS.load(out/'fractional'/'model.pt').predict(f['truth'][:,:41])
        earlier,now = np.mean((old-target)**2),np.mean((new-target)**2)
        np.testing.assert_allclose(now,earlier,rtol=1e-3)
    json_file(out/'checks.json',dict(oscillator_mse=mse,oscillator_persistence=persistence,
              lotka_mse=now,lotka_archive_mse=earlier,lotka_max_absolute_difference=float(abs(new-old).max())))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    torch.set_num_threads(1)
    verify(p.parse_args().out)
