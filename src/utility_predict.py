"""Select one rank-two subspace from a physical initial state and print its forecast."""
import argparse
from pathlib import Path
import numpy as np
from individual_modes import IndividualForecast
from individual_predict import physical_encoder
from mode_utility import Utility


def load(path):
    with np.load(path,allow_pickle=False) as f:
        enc = physical_encoder(str(f['case']),int(f['seed']),f['initial'],None)
        pairs = [tuple(int(i) for i in row if i>=0) for row in f['pairs']]
        model = IndividualForecast(enc,f['eig'],f['vectors'],f['flow'],pairs,
                                   list(f['readouts']),int(f['common']),f['full_readout'])
        return Utility.from_projections(model,f['initial'],f['targets'],f['defect']),f['times']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('x0',nargs='+',type=float)
    a = p.parse_args()
    utility,times = load(a.model)
    pairs,y = utility.forecast(a.x0)
    k = utility.model.pairs.index(pairs[0])
    pieces = utility.components(a.x0)[0,k]
    print('indices',pairs[0],'eigenvalues',utility.model.eig[list(pairs[0])])
    print('utility',pieces.sum(),'block contributions',pieces.tolist() if len(pairs[0])==2 else [float(pieces.sum())])
    print('time',*[f'x{j}' for j in range(y.shape[-1])],sep=',')
    for t,row in zip(times,y[0]):
        print(t,*row,sep=',')
