"""Reduce the public M4 zip files to the 414 hourly rows without extracting other files."""
import argparse
import csv
from hashlib import sha256
from io import TextIOWrapper
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import numpy as np

REV = 'e3dce409604c55f1f588f02db439b4cbe9a482a3'
LABELS = ('Naive','sNaive','Naive2','ETS','ARIMA','Theta','MLP','RNN','118')


def reduce_zip(path):
    with ZipFile(path) as archive:
        with archive.open('submission-'+path.stem+'.csv') as raw:
            reader = csv.reader(TextIOWrapper(raw,encoding='utf-8-sig'))
            next(reader)
            d = {}
            for row in reader:
                if row and row[0].startswith('H'):
                    if row[0] in d:
                        raise ValueError('Duplicate ID')
                    d[row[0]] = row[1:49]
    if set(d)!={f'H{i}' for i in range(1,415)}:
        raise ValueError('Missing M4 IDs')
    a = np.asarray([d[f'H{i}'] for i in range(1,415)],dtype=float)
    if a.shape!=(414,48) or not np.isfinite(a).all():
        raise ValueError(path)
    return a


def main(cache,folder):
    cache.mkdir(exist_ok=True,parents=True)
    data = {}
    hashes = []
    for label in LABELS:
        path = cache/(label+'.zip')
        if not path.exists():
            urlretrieve(f'https://raw.githubusercontent.com/Nixtla/m4-forecasts/{REV}/forecasts/submission-{label}.zip',path)
        hashes.append(sha256(path.read_bytes()).hexdigest()+'  '+path.name)
        data[label] = reduce_zip(path)
        print(label,data[label].shape,flush=True)
    np.savez_compressed(folder/'hourly_refs.npz',**data)
    (folder/'archives.sha256').write_text('\n'.join(hashes)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    p.add_argument('folder',type=Path)
    args = p.parse_args()
    main(args.cache,args.folder)
