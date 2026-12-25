from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd
from numba import njit
from feedback_policy import HOME
from feedback_thresholds import optimize


@njit(cache=True)
def loss(ends, errors, classes, workers, deadline, limits):
    failed = 0
    busy = 0
    for block in range(len(ends)):
        for slot in range(workers):
            free = 0
            for index in range(slot,len(ends[block]),workers):
                release = index * 110
                wait = max(0,free-release)
                if wait >= deadline*10:
                    failed += 1
                    continue
                group = classes[block,index]
                depth = 0
                if (wait+ends[block,index,0]+5)//10 < limits[group]:
                    depth = 1
                    second = 4 + 2*group + int(errors[block,index,0]!=errors[block,index,1])
                    if (wait+ends[block,index,1]+5)//10 < limits[second]:
                        depth = 2
                busy += ends[block,index,depth]
                free = release+wait+ends[block,index,depth]
                while depth>=0 and wait+ends[block,index,depth]>deadline*10:
                    depth -= 1
                if depth<0 or errors[block,index,depth]:
                    failed += 1
    return failed,busy


def fit(training,workers,deadline):
    ends,errors,classes = training
    best,first,second = optimize(ends,errors,workers,deadline)
    base = np.array([first]*4+[second]*8)
    limits = base.copy()
    objective = loss(*training,workers,deadline,limits)
    assert objective[0]==best
    for sweep in range(2):
        for group in range(12):
            current = limits[group]
            upper = min(deadline,(workers+int(group<4))*11)
            for candidate in range(upper+1):
                limits[group] = candidate
                score = loss(*training,workers,deadline,limits)
                if score<objective:
                    objective = score
                    current = candidate
            limits[group] = current
    assert loss(*training,workers,deadline,limits)==objective and objective[0]<=best
    return dict(fixed=base.tolist(),conditional=limits.tolist(),fixed_loss=best,conditional_loss=objective[0])


def calibration(smoke):
    with np.load(HOME/'calibrate'/'observations.npz') as data:
        records = data['observations'].reshape(-1,10000,7)
    if smoke:
        records = records[:1]
    ends = np.ascontiguousarray(np.rint(10*np.cumsum(records[:,:,:3],axis=2)),dtype=np.int32)
    errors = np.ascontiguousarray(records[:,:,3:6],dtype=bool)
    classes = np.searchsorted([12,18,24],records[:,:,6],side='right').astype(np.uint8)
    return ends,errors,classes


def fit_suite(stage):
    smoke = stage=='smoke'
    training = calibration(smoke)
    source = HOME/'common'/stage
    paths = sorted(source.glob('*.npz'))
    assert len(paths)==(2 if smoke else 32)
    result = {}
    rows = []
    for workers in (2,1):
        for deadline in ((11,22,63,8,19,60) if workers==2 else (11,22,63)):
            chosen = fit(training,workers,deadline)
            result[f'{workers}:{deadline}'] = chosen
            print(workers,deadline,chosen,flush=True)
            if deadline not in (11,22,63):
                continue
            for path in paths:
                with np.load(path) as profile:
                    times = np.ascontiguousarray(profile['end'])
                    labels,groups = [np.ascontiguousarray(np.stack([profile[key]]*len(times)))
                                     for key in ('errors','classes')]
                sample,basis = path.stem.split('-')[::2]
                for name in ('fixed','conditional'):
                    score,busy = loss(times,labels,groups,workers,deadline,np.array(chosen[name]))
                    rows.append(dict(group=sample,basis=basis,workers=workers,budget=deadline,
                                     method=name,failed=score,busy_us=busy/10,shots=times.shape[0]*times.shape[1]))
    frame = pd.DataFrame(rows)
    if not smoke:
        keys = ['group','basis','workers','budget']
        reference = pd.read_csv(HOME/'common'/'thresholds.csv').set_index(keys).sort_index()
        assert frame[frame.method=='fixed'].set_index(keys).sort_index().failed.equals(reference.failed)
    print(frame.groupby(['workers','budget','method']).failed.sum().unstack().to_string())
    folder = HOME/('fit_'+stage)
    folder.mkdir(parents=True,exist_ok=True)
    frame.to_csv(folder/'common.csv',index=False)
    (folder/'limits.json').write_text(json.dumps(result,indent=2),encoding='utf8')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=['smoke','series'])
    fit_suite(parser.parse_args().stage)
