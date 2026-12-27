"""Recreate inputs from the pinned upstream checkouts listed in REPORT.md."""
from pathlib import Path
import sys
import numpy as np
from scipy.integrate import solve_ivp


def ode(folder, checkout):
    sys.path.insert(0, str(checkout/'ODEBench'))
    from generate_trajectories import config, equations, process_equations
    import sympy as sp
    process_equations(equations)
    for e in equations:
        assert len(e['substituted']) == 1 and len(e['init']) == 2
        # Same LSODA options as upstream. Compile each expression only once.
        variables = sp.symbols([f'x_{i}' for i in range(e['dim'])])
        funcs = [sp.lambdify(variables, eq, 'numpy') for eq in e['substituted'][0]]
        sol = [solve_ivp(lambda t, x: np.array([f(*x) for f in funcs]), **config, y0=p)
               for p in e['init']]
        assert all(s.success and len(s.t) == 150 for s in sol)
        np.savez_compressed(folder/f"ode{e['id']:02d}.npz", train=sol[0].y.T[None],
                            test=sol[1].y.T[None], time=sol[0].t, title=e['eq_description'])


def dojo(folder):
    from dynadojo.systems.lds import LDSystem
    from dynadojo.systems.lorenz import LorenzSystem
    from dynadojo.systems.lv.competitive import CompetitiveLVSystem
    for name,cls in [('lds',LDSystem),('lv',CompetitiveLVSystem),('lorenz',LorenzSystem)]:
        for seed in (41,53,67):
            obj = cls(3,3,seed=seed)
            arrays = {}
            for split,count in [('id',32),('ood',32),('train',256)]:
                x = obj.make_init_conds(count,in_dist=split!='ood')
                y = obj.make_data(x,np.zeros((count,40,3)),timesteps=40,noisy=False)
                assert y.shape==(count,40,3) and np.isfinite(y).all()
                arrays[split] = y
            np.savez_compressed(folder/f'{name}_{seed}.npz',**arrays)
            print(name,seed,flush=True)


def energy(name,z):
    if name=='spring':
        return np.sum(z**2,axis=-1)
    if name=='pendulum':
        return z[...,1]**2+1.5*(1-np.cos(z[...,0]))
    q,r,p,u = np.moveaxis(z,-1,0)
    c = np.cos(q-r)
    return (p*p+2*u*u-2*c*p*u)/(2-c*c)-3*np.cos(q)-1.5*np.cos(r)+4.5


def field(name,z):
    if name!='double':
        q,p = z.T
        return np.stack([2*p, -2*q if name=='spring' else -1.5*np.sin(q)],axis=1)
    q,r,p,u = z.T
    c = np.cos(q-r)
    a,b = 2*(p-c*u)/(2-c*c), 2*(2*u-c*p)/(2-c*c)
    h = .5*a*b*np.sin(q-r)
    return np.stack([a,b,-h-3*np.sin(q),h-1.5*np.sin(r)],axis=1)


def ham(folder):
    rng = np.random.default_rng(2026)
    for name in ('spring','pendulum','double'):
        shape = (128,2 if name=='double' else 1)
        radius = rng.uniform(*((.1,1.) if name=='spring' else (1.3,2.3)),size=shape)
        phi = rng.uniform(0,2*np.pi,size=shape)
        initial = np.hstack([radius*np.cos(phi),radius*np.sin(phi)])
        splits = {}
        for split,x,steps in [('train',initial[:96],50),('test',initial[96:],200)]:
            t = .05*np.arange(steps+1)
            sol = solve_ivp(lambda _,y: field(name,y.reshape(x.shape)).ravel(),
                            (0,t[-1]),x.ravel(),t_eval=t,method='DOP853',rtol=1e-10,atol=1e-12)
            assert sol.success
            z = sol.y.T.reshape(len(t),*x.shape).swapaxes(0,1)
            drift = np.max(np.abs(energy(name,z)-energy(name,z[:,:1])))
            print(name,split,drift,flush=True)
            assert drift < 1e-6
            splits[split] = z
        np.savez_compressed(folder/f'{name}.npz',**splits)


def continuous_lv(folder):
    """Additional test only. Reuse K, R, A and change only the initial distribution."""
    from dynadojo.systems.lv.competitive import CompetitiveLVSystem
    for seed in (41,53,67):
        obj = CompetitiveLVSystem(3,3,seed=seed)
        rng = np.random.default_rng(7300+seed)
        x = rng.uniform(.1,.5,size=(32,3))*obj.K
        z = obj.make_data(x,np.zeros((32,40,3)),timesteps=40,noisy=False)
        np.save(folder/f'continuous_{seed}.npy',z)


if __name__=='__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('group',choices=['ode','dojo','ham'])
    p.add_argument('--checkout',type=Path,default=Path.cwd())
    args = p.parse_args()
    args.folder.mkdir(parents=True,exist_ok=True)
    if args.group=='ode':
        ode(args.folder,args.checkout)
    elif args.group=='dojo':
        dojo(args.folder)
        continuous_lv(args.folder)
    else:
        ham(args.folder)
