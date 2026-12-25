from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import zlib

import numpy as np
import pandas as pd
from feedback_other import groups, other, location, prepare
from feedback_run import BINARY, HOME, replay, summary, compile_policy


COST = 3.0340032
NAMES = {1:'prefix', 2:'queue', 9:'disagree', 20:'lookahead', 21:'self',
         22:'median', 24:'guard', 25:'plain'}
POINTS = (11, 22, 63)


def score(part, truth, deadline):
    raw = summary(part, truth, deadline)
    usable = deadline - COST
    time = part[:, 9:12]
    bits = part[:, 12:15]
    selected = np.full(len(truth), -1.)
    serial = selected.copy()
    finish = np.zeros(len(truth))
    for depth in range(3):
        present = time[:,depth]>=0
        selected = np.where(present & (time[:,depth]<=usable), bits[:,depth], selected)
        finish = np.where(present, np.maximum(finish,time[:,depth])+COST,finish)
        serial = np.where(present & (finish<=deadline), bits[:,depth],serial)
    missed = (selected<0).sum()
    wrong = ((selected>=0)&(selected!=truth)).sum()
    assert wrong+missed==raw['delay_fail'] and raw['serial_fail']==(serial!=truth).sum()
    first = bits[:,0]
    final = np.where(bits[:,2]>=0,bits[:,2],np.where(bits[:,1]>=0,bits[:,1],first))
    return dict(shots=len(truth),wrong=wrong,miss=missed,failed=wrong+missed, busy_us=raw['busy_us'],
                expired=raw['expired'],serial=raw['serial_fail'], local=raw['local'],corrected=raw['correlated'],
                first_only=((time[:,0]>usable)|(first!=truth)).sum(),
                last_only=((time.max(axis=1)>usable)|(final!=truth)).sum())


def trials(group, size, path):
    warm_group = 'sample_00/'+group.split('/',1)[1]
    with np.load(location(warm_group)) as base, np.load(other(group)) as test:
        shape, arrays, owners = prepare(base)
        index = np.arange(size)
        raw = np.ascontiguousarray(np.vstack([base['detection_events'][:64],test['detection_events'][index]]))
        truth = test['truth'][index]
    batch = (shape, arrays, owners, raw, truth, index)
    reference = replay(batch,[5])[0,:,12:15]
    generator = np.random.default_rng(100181 + zlib.crc32(group.encode()))
    rows = []
    for deadline in generator.permutation(POINTS):
        budget = round(deadline-COST)
        tables = compile_policy(path, budget, 11, 2)[0].copy()
        tick = np.arange(budget+1)
        for slot in range(2):
            tables[4,slot,:4] = tables[0,slot,:4] & (tick < (slot+2)*11)
            tables[4,slot,4:] = tables[0,slot,4:] & (tick < (slot+1)*11)
        tables[5] = 0
        first = generator.permutation(list(NAMES))
        order = np.r_[first,first[::-1]]
        trace = replay(batch,order,budget,11,2,tables)
        bits = trace[:,:,12:15]
        assert ((bits<0)|(bits==reference)).all()
        for position,(mode,part) in enumerate(zip(order,trace)):
            outcome = score(part,truth,deadline)
            if mode==25:
                assert outcome['failed']==outcome['first_only']==outcome['last_only']
            rows.append(dict(group=group, deadline=deadline, budget=budget, position=position,
                repeat=position//len(first), method=NAMES[mode],
                events=np.unpackbits(raw[64:],axis=1).sum(), **outcome))
    return rows


def validate(stage):
    path = HOME/'calibrate'/'observations.npz'
    folder = HOME / ('external_'+stage)
    folder.mkdir(exist_ok=True,parents=True)
    jobs = groups(stage)
    np.random.default_rng(85310).shuffle(jobs)
    count = 1000 if stage=='smoke' else 5000
    descriptor = dict(methods=NAMES, samples=jobs, deadlines=POINTS, link=COST, workers=2,
        period=11, shots=count, source='10.5281/zenodo.13273331', prior='set 1 sample 00',
        hashes={part.name:sha256(part.read_bytes()).hexdigest() for part in
                (Path(__file__), Path(__file__).with_name('feedback_policy.py'), BINARY, path)})
    (folder/'protocol.json').write_text(json.dumps(descriptor,indent=2),encoding='utf8')
    rows = []
    for group in jobs:
        rows.extend(trials(group,count,path))
        frame = pd.DataFrame(rows)
        frame.to_csv(folder/'outcomes.csv',index=False)
        print(group,len(rows),flush=True)
    print(frame.groupby(['deadline','method']).failed.sum().unstack().to_string())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=['smoke','series'])
    validate(parser.parse_args().stage)
