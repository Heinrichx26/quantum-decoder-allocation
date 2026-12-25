from argparse import ArgumentParser
from functools import lru_cache

import numpy as np
import pandas as pd
from numba import njit
from feedback_policy import HOME, profile, solve


@njit(cache=True)
def simulate(ends, errors, workers, deadline, stop_first, stop_second):
    total = 0
    for block in range(len(ends)):
        for slot in range(workers):
            free = 0
            for index in range(slot,len(ends[block]),workers):
                release = index * 110
                wait = max(0,free-release)
                if wait >= deadline*10:
                    total += 1
                    continue
                depth = 0
                if (wait+ends[block,index,0]+5)//10 < stop_first:
                    depth = 1
                    if (wait+ends[block,index,1]+5)//10 < stop_second:
                        depth = 2
                free = release+wait+ends[block,index,depth]
                while depth>=0 and wait+ends[block,index,depth]>deadline*10:
                    depth -= 1
                if depth < 0:
                    total += 1
                else:
                    total += int(errors[block,index,depth])
    return total


@njit(cache=True)
def optimize(ends, errors, workers, deadline):
    best = ends.size
    limits = (0,0)
    for first in range(min((workers+1)*11,deadline)+1):
        for second in range(min(workers*11,deadline)+1):
            failures = simulate(ends,errors,workers,deadline,first,second)
            if failures<best:
                best = failures
                limits = first,second
    return best,limits[0],limits[1]


def scalar_check(model, deadline, workers, horizon):
    first, middle, last = model
    def average(law, evaluate):
        return sum(mass*evaluate(int(duration),int(group),float(gain))
                   for duration,group,mass,gain in zip(*law))
    @lru_cache(None)
    def start(left,age):
        if left==0:
            return 0.
        if age>=deadline:
            return start(left-1,max(0,age-11*workers))
        return average(first,lambda cost,group,gain: release(left,age+cost,workers)+(
            gain+advantage(left,age+cost,workers,group) if age+cost<=deadline else 0.))
    def release(left,age,gap):
        return start(left-1,max(0,age-gap*11))
    @lru_cache(None)
    def advantage(left,age,gap,group):
        if age>=deadline:
            return 0.
        law = middle[group] if group<4 else last[group-4]
        def evaluate(cost,target,gain):
            end = age+cost
            response = release(left,end,gap)
            if end<=deadline:
                response += gain
                if group<4:
                    response += advantage(left,end,gap,4+target)
            return response
        return max(0.,average(law,evaluate)-release(left,age,gap))
    actual, score = solve(model,deadline,11,workers,horizon)
    assert abs(score*horizon-start(horizon,0)) < 1e-10
    for gap in range(workers):
        for group in range(12):
            for age in range(deadline+1):
                gain = advantage(horizon,age,gap+1,group)
                assert actual[gap,group,age] == (gain>1.e-12)
    return actual.size


def compare(smoke):
    with np.load(HOME/'calibrate'/'observations.npz') as data:
        observations = data['observations']
    model = profile(observations)
    trials = [(2,11)] if smoke else [(workers,point) for workers in (1,2) for point in (11,22,63)]
    checked = sum(scalar_check(model,point,workers,depth) for workers,point in trials
                  for depth in (1,2,8))
    print('Verified policy entries:',checked,flush=True)
    records = observations.reshape(-1,10000,7)
    ends = np.ascontiguousarray(np.rint(10*np.cumsum(records[:,:,:3],axis=2)),dtype=np.int32)
    errors = np.ascontiguousarray(records[:,:,3:6],dtype=bool)
    stage = 'smoke' if smoke else 'series'
    if smoke:
        ends,errors = ends[:1],errors[:1]
    paths = sorted((HOME/'common'/stage).glob('*.npz'))
    assert len(paths)==(2 if smoke else 32)
    table = pd.read_csv(HOME/'common'/(stage+'.csv'))
    rows = []
    for workers,deadline in trials:
        best,first,second = optimize(ends,errors,workers,deadline)
        assert best==simulate(ends,errors,workers,deadline,first,second)
        for path in paths:
            with np.load(path) as archive:
                times = np.ascontiguousarray(archive['end'])
                labels = np.ascontiguousarray(np.stack([archive['errors']]*len(times)))
            failed = simulate(times,labels,workers,deadline,first,second)
            plain = simulate(times,labels,workers,deadline,0,0)
            sample,basis = path.stem.split('-')[::2]
            pair = table[(table.group==sample)&(table.basis==basis)&(table.workers==workers)&(table.budget==deadline)]
            assert plain==pair[pair.method=='plain'].failed.sum()
            rows.append(dict(workers=workers,budget=deadline,group=sample,basis=basis,calibration=best,
                             first=first,second=second,failed=failed,shots=times.shape[0]*times.shape[1]))
    result = pd.DataFrame(rows)
    print(result.groupby(['workers','budget','calibration','first','second'])[['failed','shots']].sum())
    if not smoke:
        result.to_csv(HOME/'common'/'thresholds.csv',index=False)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=['smoke','series'])
    compare(parser.parse_args().stage=='smoke')
