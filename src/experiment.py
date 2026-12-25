import os
import sys
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

sys.path.insert(0, str(Path(__file__).parent/'vendor'))
import json
import numpy as np
from records import DATA, RESULTS, REAL, SMOKE, load, path_for, save_npz


def catalog():
    return json.loads((DATA/'manifest.json').read_text('utf8'))['groups']


def config(group):
    patch,basis,rounds = group.split('/')
    return patch, int(patch[1]), int(basis == 'Z'), int(rounds[1:])


def split(group):
    patch,_,_,rounds = config(group)
    if rounds == 50:
        return 'duration'
    return 'familiar' if patch in REAL else 'unseen'


def sample_groups(stage):
    if stage == 'smoke':
        return [REAL[0]+'/Z/r10',SMOKE,REAL[-1]+'/X/r30']
    groups = [group for group in catalog() if config(group)[3] in (10,30) or (config(group)[3]==50 and config(group)[0] in REAL)]
    return sorted([group for group in groups if split(group)==stage or (stage=='all' and path_for(group,'detectors').exists())], key=lambda group: (-config(group)[1],-config(group)[3],group))


def cached(folder,group):
    return RESULTS/folder/(group.replace('/','-')+'.npz')


def read_cache(folder,group):
    with np.load(cached(folder,group),allow_pickle=False) as contents:
        return {key: contents[key] for key in contents.files}


def selection(group,part):
    if part in ('unseen','duration'):
        return slice(None) if split(group)==part else slice(0,0)
    if split(group)!='familiar':
        return slice(0,0)
    return {'train':slice(0,30000),'validation':slice(30000,40000),'test':slice(40000,None)}[part]


def expand(stage,worker,workers):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    groups = sample_groups(stage)
    if not groups:
        raise ValueError(stage)
    count=min(workers,max(1,(os.cpu_count() or 2)//2),len(groups))
    with ProcessPoolExecutor(count) as pool:
        jobs=[pool.submit(worker,group,stage=='smoke') for group in groups]
        for index,job in enumerate(as_completed(jobs),1):
            print(index,job.result(),flush=True)


def run(worker):
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',default='smoke',choices=('smoke','familiar','unseen','duration','all'))
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    expand(args.stage,worker,args.workers)
