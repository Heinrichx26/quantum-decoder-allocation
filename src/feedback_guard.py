from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import zlib

import numpy as np
import pandas as pd
from feedback_run import HOME, BINARY, replay, inputs, cases, summary, compile_policy


NAMES = {1:'prefix', 2:'queue', 20:'lookahead', 24:'guard', 25:'plain'}


def augmented(path, budget, period, workers):
    tables = compile_policy(path, budget, period, workers)[0].copy()
    tick = np.arange(budget+1)
    for slot in range(workers):
        tables[4,slot,:4] = tables[0,slot,:4] & (tick < (slot+2)*period)
        tables[4,slot,4:] = tables[0,slot,4:] & (tick < (slot+1)*period)
    tables[5] = 0
    assert (tables[4] <= tables[0]).all()
    return tables


def run(stage):
    path = HOME/'calibrate'/'observations.npz'
    jobs = list(cases(stage))
    np.random.default_rng(39114).shuffle(jobs)
    settings = [(workers, budget) for workers in (1,2) for budget in (11,22,63)]
    folder = HOME / ('guard_'+stage)
    folder.mkdir(exist_ok=True,parents=True)
    descriptor = dict(methods=NAMES, samples=jobs, settings=settings, period=11,
        source='10.5281/zenodo.13273331', hashes={part.name:sha256(part.read_bytes()).hexdigest()
        for part in (Path(__file__), Path(__file__).with_name('feedback_policy.py'), BINARY, path)})
    (folder/'protocol.json').write_text(json.dumps(descriptor,indent=2),encoding='utf8')
    rows = []
    for group in jobs:
        batch = inputs(group,stage)
        truth = batch[4]
        reference = replay(batch,[5])[0,:,12:15]
        generator = np.random.default_rng(271303 + zlib.crc32(group.encode()))
        for trial in generator.permutation(len(settings)):
            workers,budget = settings[trial]
            tables = augmented(path,budget,11,workers)
            first = generator.permutation(list(NAMES))
            order = np.r_[first,first[::-1]]
            trace = replay(batch,order,budget,11,workers,tables)
            bits = trace[:,:,12:15]
            assert ((bits<0)|(bits==reference)).all()
            for position,(mode,part) in enumerate(zip(order,trace)):
                outcome = summary(part,truth,budget)
                if mode==25:
                    assert outcome['correlated']==0 and outcome['local']==0
                    assert outcome['failed']==outcome['latch_fail']==outcome['final_fail']
                rows.append(dict(group=group,workers=workers,budget=budget,position=position,
                    repeat=position//len(first),method=NAMES[mode],**outcome))
        frame = pd.DataFrame(rows)
        frame.to_csv(folder/'outcomes.csv',index=False)
        print(group,len(rows),flush=True)
    print(frame.groupby(['workers','budget','method']).failed.sum().unstack().to_string())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=['smoke','series'])
    run(parser.parse_args().stage)
