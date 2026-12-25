from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from feedback_policy import HOME, METHODS, compile_policy


POINTS = (11, 22, 33, 46, 63, 80)
POLICIES = {**METHODS, 26:'fixed63', 27:'plain', 28:'guard'}


def extract(stage):
    root = HOME.parent / 'capacity' / stage / 'workers2'
    target = HOME / 'common' / stage
    target.mkdir(parents=True, exist_ok=True)
    from series_data import location
    for path in sorted(root.glob('sample*.npz')):
        group = path.stem.replace('-', '/')
        with np.load(path) as source, np.load(location(group)) as record:
            part = source['trace'][source['order']==5]
            assert len(part) == 2 and (part[:,:,8:] >= 0).all()
            events = np.unpackbits(record['detection_events'][source['shots']], axis=1).sum(axis=1)
            assert np.array_equal(record['truth'][source['shots']], source['truth'])
            errors = part[:,:,8:] != source['truth'][None,:,None]
            assert np.array_equal(errors[0], errors[1])
            entry = part[:,:,[0]]
            finish = part[:,:,[1]]
            stages = np.minimum(part[:,:,[5,6,1]], finish)
            end = np.rint((stages-entry)*10).astype(np.int32)
            assert (end>=0).all() and (np.diff(end,axis=2)>=0).all()
            assert np.max(end)<2**31-1
            classes = np.searchsorted([12,18,24], events, side='right').astype(np.uint8)
            disagreement = part[0,:,8] != part[0,:,9]
            np.savez_compressed(target/path.name, end=end, errors=errors[0], classes=classes,
                                disagreement=disagreement)
    print(stage, len(list(target.glob('*.npz'))), 'common profiles')


@njit(cache=True)
def lanes(end, errors, classes, disagreement, spacing, budget, mode, table):
    free = 0
    misses = 0
    wrong = 0
    busy = 0
    attempts = 0
    direct = 0
    for job in range(len(end)):
        release = job * spacing
        start = max(release, free)
        if start >= release+budget:
            misses += 1
            continue
        level = 0
        for depth in range(2):
            age = start - release + end[job, depth]
            differs = depth == 1 and disagreement[job]
            if mode == 27:
                break
            if mode in (1,2,9):
                if depth == 0 and age >= spacing+110:
                    break
                if depth == 1 and (mode==1 or age>=spacing or (mode==9 and not differs)):
                    break
            if mode >= 20:
                group = classes[job] if depth == 0 else 4+2*classes[job]+int(differs)
                tick = (age+5)//10
                if age>=table.shape[1]*10-10 or not table[group, tick]:
                    break
            level += 1
        if level==2:
            attempts += 1
        busy += end[job, level]
        free = start + end[job, level]
        while level>=0 and start+end[job, level] > release+budget:
            level -= 1
        if level < 0:
            misses += 1
        else:
            wrong += int(errors[job,level])
            if level==2:
                direct += int(errors[job,1])-int(errors[job,2])
    return wrong, misses, busy, attempts, direct


def evaluate(stage):
    source = HOME / 'common' / stage
    records = []
    calibration = HOME / 'calibrate' / 'observations.npz'
    for path in sorted(source.glob('*.npz')):
        with np.load(path) as profile:
            times, errors, groups = profile['end'], profile['errors'], profile['classes']
            disagreement = profile['disagreement']
        for workers in (1,2):
            fixed = compile_policy(calibration,63,11,workers)[0][0,-1]
            for point in POINTS:
                tables, _ = compile_policy(calibration,point,11,workers)
                guard = tables[0,-1].copy()
                guard[:4,11*(workers+1):] = 0
                guard[4:,11*workers:] = 0
                for mode in (1,2,5,9,20,21,22,24,25,26,27,28):
                    table = tables[mode-20,-1] if 20<=mode<26 else fixed
                    if mode == 28:
                        table = guard
                    for repeat, end in enumerate(times):
                        sums = np.zeros(5, dtype=np.int64)
                        for slot in range(workers):
                            values = lanes(end[slot::workers],errors[slot::workers],groups[slot::workers],
                                           disagreement[slot::workers],110*workers,10*point,mode,table)
                            sums += values
                        wrong, miss, busy, attempts, direct = sums
                        assert wrong+miss<=len(groups) and busy<=end[:,2].sum()
                        if mode == 27:
                            assert attempts==0 and direct==0
                        records.append(dict(group=path.stem.split('-')[0],basis=path.stem.split('-')[2],
                            workers=workers, budget=point, repeat=repeat, method=POLICIES[mode],
                            shots=len(groups), wrong=wrong, miss=miss, failed=wrong+miss,
                            busy_us=busy/10, local=attempts, direct=direct))
    frame = pd.DataFrame(records)
    paired = frame.groupby(['workers','budget','method']).failed.sum().unstack()
    assert np.array_equal(paired.loc[(slice(None),63),'lookahead'],paired.loc[(slice(None),63),'fixed63'])
    print(paired.to_string())
    frame.to_csv(source.parent/(stage+'.csv'), index=False)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=['smoke','pilot','series'])
    parser.add_argument('--extract', action='store_true')
    options = parser.parse_args()
    if options.extract:
        extract(options.stage)
    evaluate(options.stage)
