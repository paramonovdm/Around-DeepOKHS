"""Full Deep OKHS, calibration and joint fine-tuning on external trajectories."""
import argparse
import csv
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from calibrate import Q, search
from joint_okhs import JointModel, calibrated_model
from joint_trial import JOBS, fit_joint
from operators import quadrature
from polynomial_trial import refine
from run import Model, ROOT, json_file, train_encoder


def array(x):
    if np.iscomplexobj(x):
        raise ValueError('Real data required')
    a = np.asarray(x,dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError('Non-finite data')
    return np.ascontiguousarray(a)


def grid(time,known):
    t = array(time)
    if (t.ndim!=1 or not isinstance(known,(int,np.integer)) or not 0<known<len(t)
            or t[0]!=0 or not np.all(np.diff(t)>0)):
        raise ValueError('Expected an increasing time grid from zero and a nonempty prefix and future')
    return t


class DeepOKHS:
    """The state, feature scaling, time grid and observation window travel together."""
    def __init__(self,model,time,known):
        self.time = grid(time,known).copy()
        self.known = int(known)
        self.model = model.eval()

    @torch.no_grad()
    def predict(self,observed,*,time=None):
        x = array(observed)
        t = self.time if time is None else grid(time,self.known)
        if (x.ndim!=3 or not len(x) or x.shape[1:]!=(self.known,self.model.readout.shape[1])
                or not np.array_equal(t[:self.known],self.time[:self.known])):
            raise ValueError('Pass only [batch, known, dimension] on the trained prefix grid')
        y = self.model.predict(torch.from_numpy(x),torch.from_numpy(t))[:,self.known:]
        if not torch.isfinite(y).all():
            raise ArithmeticError('Non-finite forecast')
        return y.numpy()

    def save(self,path):
        m = self.model
        features = {k:torch.as_tensor(m.spec[k]) for k in ('center','scale') if k in m.spec}
        state = dict(version=1,weights=m.state_dict(),degree=int(m.spec['degree']),
                     features=features,anchor=m.anchor,q=float(m.q),time=torch.from_numpy(self.time),
                     known=self.known)
        with Path(path).open('xb') as f:
            torch.save(state,f)

    @classmethod
    def load(cls,path):
        obj = torch.load(path,weights_only=True,map_location='cpu')
        if obj['version']!=1 or not 0<obj['q']<=1:
            raise ValueError('Unsupported checkpoint')
        w = obj['weights']
        spec = {k:v.numpy() for k,v in obj['features'].items()}
        spec.update(degree=obj['degree'],basis=w['basis'].numpy(),readout=w['decoder'].numpy(),
                    matrix=w['matrix'].numpy())
        params = dict(anchor=obj['anchor'],readout=w['readout'].numpy(),
                      initial_map=w['initial_map'].numpy())
        with torch.random.fork_rng(devices=[]):
            net = Model(w['readout'].shape[1],6,24).double()
        model = JointModel(net,spec,params,q=obj['q'])
        model.load_state_dict(w)
        return cls(model,obj['time'].numpy(),obj['known'])

    @classmethod
    def fit(cls,train,validation,time,known,out,*,q=Q,seed=41,epochs=80,steps=80,degree=5,save_stages=False):
        """Training accepts no test observations or targets. Output directory must be new."""
        t = grid(time,known)
        x,v = array(train),array(validation)
        if (x.ndim!=3 or not len(x) or x.shape[1]!=len(t) or not 1<=x.shape[2]<=6
                or v.ndim!=3 or not len(v) or x.shape[1:]!=v.shape[1:]):
            raise ValueError('Expected train and validation [batch, time, 1..6] on a common grid')
        if not (0<q<=1 and epochs>=1 and steps>=0 and steps%5==0 and 0<=degree<=5):
            raise ValueError('Check q, epochs, joint steps (multiple of 5) and polynomial degree')
        if not np.any(np.ptp(x,axis=1)):
            raise ValueError('No dynamics in training trajectories')
        out = Path(out)
        out.mkdir(parents=True,exist_ok=False)
        enc,joint = out/'encoder',out/'joint'
        enc.mkdir()
        joint.mkdir()
        config = dict(q=float(q),seed=int(seed),epochs=epochs,steps=steps,degree=degree,
                      known=int(known),train=list(x.shape),validation=list(v.shape))
        json_file(out/'config.json',config)
        args = SimpleNamespace(device='cpu',latent=6,width=24,lr=.002,ends=16,order=12,
                               report=5,refit_w=False,batch=16,epochs=epochs,q=q)
        start = monotonic()
        past = np.arange(len(t))<known
        dtype = torch.get_default_dtype()
        with torch.random.fork_rng(devices=[]):
            try:
                torch.set_default_dtype(torch.float64)
                torch.random.default_generator.manual_seed(seed)
                net,deep,_,epoch,score = train_encoder(x,v,t,past,args,enc,'external',seed,start)
                _,_,readout = deep(v)
            finally:
                torch.set_default_dtype(dtype)
        spec = dict(degree=0,basis=np.eye(6),matrix=net.W.detach().T.numpy().copy(),
                    readout=np.ascontiguousarray(readout),label='original')
        if save_stages:
            initial = dict(initial_map=np.eye(6),readout=spec['readout'],anchor=1e-6)
            cls(JointModel(net,spec,initial,q=q),t,known).save(out/'original.pt')
        ends = np.unique(np.linspace(1,len(t)-1,32).round().astype(int))
        nodes,w = quadrature(x,t,t[ends],q,20,'cpu')
        d = dict(model=net,x=x,val=v,t=t,p=past,q=q,nodes=nodes.numpy(),w=w.numpy(),
                 ends=ends,best=spec,score=score)
        with (out/'search.csv').open('w',buffering=1) as f,torch.no_grad():
            log = csv.writer(f)
            log.writerow(['candidate','validation_mse'])
            log.writerow(['original',score])
            begin = monotonic()
            for i in range(degree+1):
                log.writerows(search(d,i))
                elapsed = monotonic()-begin
                print(f'dictionary {i+1}/{degree+1} ETA~{elapsed*(degree-i)/(i+1):.1f}s '
                      f'best={d["best"]["label"]} val={d["score"]:.5g}',flush=True)
        spec = d['best']
        params,trace = refine(d,spec)
        np.savetxt(out/'calibration.csv',trace,delimiter=',',header='iteration,anchor,mse',comments='')
        model = JointModel(net,spec,params,q=q)
        if save_stages:
            cls(model,t,known).save(out/'calibrated.pt')
        stopped = None
        try:
            fit_joint(model,x,v,t,'external',seed,'joint',joint,steps,known=known,progress=True)
        except (ArithmeticError,np.linalg.LinAlgError,torch.linalg.LinAlgError) as exc:
            if not (joint/'weights.pt').exists():
                raise
            stopped = str(exc)
            print(f'Numerical stop, restoring best finite validation checkpoint: {exc}',flush=True)
        model.load_state_dict(torch.load(joint/'weights.pt',weights_only=True,map_location='cpu'))
        result = cls(model,t,known)
        mse = float(np.mean((result.predict(v[:,:known])-v[:,known:])**2))
        with (joint/'history.csv').open() as f:
            best = min((r for r in csv.DictReader(f) if np.isfinite(float(r['validation_mse']))),
                       key=lambda r:float(r['validation_mse']))
        np.testing.assert_allclose(mse,float(best['validation_mse']),rtol=1e-7,atol=1e-16)
        result.save(out/'model.pt')
        json_file(out/'fit.json',dict(encoder_epoch=epoch,dictionary=spec['label'],
                  rank=len(model.matrix),joint_step=int(best['iteration']),stopped=stopped,
                  validation_mse=mse,seconds=monotonic()-start))
        return result


def export_archive(out):
    """Freeze all 21 original joint fits. No seed or model selected using test errors."""
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    with (out/'verification.csv').open('w',buffering=1) as log:
        writer = csv.writer(log)
        writer.writerow(['case','seed','known','rank','degree','trajectories','mse','max_abs_difference'])
        for i,(case,seed) in enumerate(JOBS,1):
            path = ROOT/'results'/'joint'/case/str(seed)
            m = calibrated_model(case,seed)
            m.load_state_dict(torch.load(path/'joint'/'weights.pt',weights_only=True,map_location='cpu'))
            with np.load(path/'fresh.npz') as f:
                t,n = f['time'],int(f['prefix'].sum())
                np.testing.assert_array_equal(f['prefix'],np.arange(len(t))<n)
                file = out/f'{case}-{seed}.pt'
                DeepOKHS(m,t,n).save(file)
                y = DeepOKHS.load(file).predict(f['truth'][:,:n].copy())
                target,expected = f['truth'][:,n:],f['joint'][:,n:]
                np.testing.assert_allclose(y,expected,rtol=1e-8,atol=1e-10)
                delta = float(np.max(abs(y-expected)))
                writer.writerow([case,seed,n,len(m.matrix),int(m.spec['degree']),len(y),
                                 np.mean((y-target)**2),delta])
                print(f'{i}/{len(JOBS)} {file.name} max_abs_difference={delta:.3g}',flush=True)


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd',required=True)
    exp = sub.add_parser('export')
    exp.add_argument('out',type=Path)
    fit = sub.add_parser('fit')
    fit.add_argument('data',type=Path)
    fit.add_argument('out',type=Path)
    fit.add_argument('--known',required=True,type=int)
    fit.add_argument('--q',required=True,type=float)
    for name,default in [('seed',41),('epochs',80),('steps',80),('degree',5)]:
        fit.add_argument('--'+name,type=int,default=default)
    pred = sub.add_parser('predict')
    pred.add_argument('model',type=Path)
    pred.add_argument('observed',type=Path,help='NPY with measured prefix only')
    pred.add_argument('output',type=Path,help='NPY with forecast only')
    a = parser.parse_args()
    if a.cmd=='export':
        export_archive(a.out)
    elif a.cmd=='fit':
        with np.load(a.data,allow_pickle=False) as f:
            DeepOKHS.fit(f['train'],f['validation'],f['time'],a.known,a.out,
                         q=a.q,seed=a.seed,epochs=a.epochs,steps=a.steps,degree=a.degree)
    else:
        y = DeepOKHS.load(a.model).predict(np.load(a.observed,allow_pickle=False))
        with a.output.open('xb') as f:
            np.save(f,y)
        print(f'{a.output} {y.shape}')


if __name__=='__main__':
    main()
