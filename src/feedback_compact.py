from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import zlib

import numpy as np
import pandas as pd
from feedback_guard import augmented
from feedback_run import HOME, BINARY, inputs, cases, replay, summary
from feedback_validation import groups, other, location, prepare, score, COST


NAMES = {2:'queue',20:'guard',21:'fixed',22:'conditional',25:'plain'}


def external(group,size):
    warm_group = 'sample_00/'+group.split('/',1)[1]
    with np.load(location(warm_group)) as base, np.load(other(group)) as test:
        shape,arrays,owners = prepare(base)
        index = np.arange(size)
        raw = np.ascontiguousarray(np.vstack([base['detection_events'][:64],test['detection_events'][index]]))
        truth = test['truth'][index]
    return shape,arrays,owners,raw,truth,index


def run(stage):
    calibration = HOME/'calibrate'/'observations.npz'
    limits = HOME/('fit_'+stage)/'limits.json'
    actions = json.loads(limits.read_text(encoding='utf8'))
    folder = HOME/('compact_'+stage)
    folder.mkdir(parents=True,exist_ok=True)
    jobs = [(1,group) for group in cases(stage)]+[(2,group) for group in groups(stage)]
    np.random.default_rng(88321).shuffle(jobs)
    descriptor = dict(methods=NAMES,workloads=jobs,deadlines=[11,22,63],workers=2,period=11,
        link=COST,source='10.5281/zenodo.13273331',hashes={path.name:sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__),Path(__file__).with_name('feedback_fit.py'),BINARY,calibration,limits)})
    (folder/'protocol.json').write_text(json.dumps(descriptor,indent=2),encoding='utf8')
    rows = []
    for collection,group in jobs:
        batch = inputs(group,stage) if collection==1 else external(group,1000 if stage=='smoke' else 5000)
        truth = batch[4]
        reference = replay(batch,[5])[0,:,12:15]
        generator = np.random.default_rng(7150+collection+zlib.crc32(group.encode()))
        for deadline in generator.permutation([11,22,63]):
            budget = int(deadline if collection==1 else round(deadline-COST))
            tables = augmented(calibration,budget,11,2)
            tables[0] = tables[4]
            for mode in (21,22):
                limits_by_state = np.array(actions[f'2:{budget}'][NAMES[mode]])
                tables[mode-20] = np.arange(budget+1)[None,:]<limits_by_state[:,None]
            first = generator.permutation(list(NAMES))
            order = np.r_[first,first[::-1]]
            trace = replay(batch,order,budget,11,2,tables)
            bits = trace[:,:,12:15]
            assert ((bits<0)|(bits==reference)).all()
            for position,(mode,part) in enumerate(zip(order,trace)):
                measured = summary(part,truth,budget) if collection==1 else score(part,truth,deadline)
                retained = {key:measured[key] for key in ('shots','wrong','miss','failed','busy_us','local','expired')}
                assert mode!=25 or not retained['local']
                rows.append(dict(collection=collection,group=group,budget=budget,deadline=deadline,
                    method=NAMES[mode],position=position,repeat=position//len(first),**retained))
        frame = pd.DataFrame(rows)
        frame.to_csv(folder/'outcomes.csv',index=False)
        print(len(rows),collection,group,flush=True)
    print(frame.groupby(['collection','deadline','method']).failed.sum().unstack().to_string())


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=['smoke','series'])
    run(parser.parse_args().stage)
