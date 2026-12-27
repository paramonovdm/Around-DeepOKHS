"""Check primary DeepKoopman numbers against the pinned authors' notebooks, without executing them."""
import argparse
import csv
import json
from pathlib import Path
import re
from papers_dk import DEFAULT, CASES


def extract(source,dest):
    rows = []
    for name,(files,n,dt,dim,count,weight,expected) in CASES.items():
        notebook = 'BestModel-'+name+'.ipynb'
        cells = json.loads((source/'postprocessing'/notebook).read_text())['cells']
        outputs = [(i,''.join(o.get('text',[]))) for i,cell in enumerate(cells) for o in cell.get('outputs',[])]
        matches = [(i,float(match.group(1))) for i,text in outputs if
                   (match:=re.search(r'Prediction loss \(on test set\): ([\d.+Ee-]+)',text))]
        if len(matches)!=1 or matches[0][1]!=expected:
            raise ValueError((notebook,matches))
        config = (source/(name+'ExperimentBestParams.py')).read_text()
        def get(key):
            return float(re.search(r"params\['"+key+r"'\]\s*=\s*([\d.]+)",config).group(1))
        if (get('recon_lam'),get('num_shifts'),get('data_train_len'),get('delta_t'),get('len_time'))!=(weight,30,files,dt,n):
            raise ValueError(name)
        states = int(get('num_real')+2*get('num_complex_pairs'))
        rows.append([name,notebook,matches[0][0],count,states,expected,weight,expected/weight])
    with dest.open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['dataset','notebook','cell_zero_based','test_size','dimension','loss2','recon_lam','mse'])
        writer.writerows(rows)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('repository',type=Path)
    p.add_argument('--root',type=Path,default=DEFAULT)
    args = p.parse_args()
    extract(args.repository,args.root/'authors_dk.csv')
