"""Reconstruct the revision loss experiment on the measured queue-admission logs."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_policy import HOME
from feedback_loss import weights, validate


def count_log(part, truth, budget):
    delivery = part[:,5:8]
    sent = delivery >= 0
    eligible = sent & (delivery <= budget)
    assert sent[:,0].all() and np.all(np.diff(eligible.astype(int),axis=1) <= 0)
    depth = eligible.sum(axis=1) - 1
    versions = part[:,8:11]
    assert np.isin(versions[sent],[0,1]).all()
    errors = versions != truth[:,None]
    changed = (depth >= 1) & (versions[:,1] != versions[:,0])
    last = (depth == 2) & (versions[:,2] != versions[:,1])
    keep = np.stack([depth >= 0, changed, last | (changed & (depth == 2))],axis=1)
    assert (keep <= eligible).all()
    normal = (depth < 0) | errors[np.arange(len(depth)),depth]
    worst = [0,0]
    for mask in range(4):
        alive = np.array([True,not mask & 1,not mask & 2])
        full = (eligible & alive) @ np.array([1,2,4])
        sparse = (keep & alive) @ np.array([1,2,4])
        lookup = np.array([-1,0,1,1,2,2,2,2])
        reference = versions[np.arange(len(depth)),lookup[full]]
        compact = versions[np.arange(len(depth)),lookup[sparse]]
        assert np.array_equal(reference,compact) and np.array_equal(full == 0,sparse == 0)
        if mask == 1:
            simple = np.where(last,versions[:,2],versions[:,0])
            worst = [((reference != truth) & (depth >= 0)).sum(), ((simple != truth) & (depth >= 0)).sum()]
    single, double = weights(errors,depth)
    return dict(requests=len(depth),missing=(depth<0).sum(),failures=normal.sum(),
                updates=eligible[:,1:].sum(),kept=keep[:,1:].sum(),changes=changed.sum()+last.sum(),
                single=single.sum(),double=double.sum(),delta_loss=worst[1]-worst[0])


def run(smoke):
    validate()
    folder = HOME / ('reservation_smoke' if smoke else 'reservation_series')
    source = HOME.parent / 'capacity' / 'series' / 'workers2'
    paths = sorted(source.glob('sample*.npz'))
    name = folder / 'receipt_profiles.csv'
    if not paths and name.is_file():
        frame = pd.read_csv(name)
    else:
        assert len(paths)==32
        rows = []
        for path in paths[:2] if smoke else paths:
            with np.load(path,allow_pickle=False) as data:
                trace = data['trace'][data['order']==2]
                truth = data['truth']
            assert len(trace) == 2
            for repeat, part in enumerate(trace):
                for budget in (11,22,33,46,63,80):
                    rows.append(dict(profile=path.stem,repeat=repeat,budget=budget,**count_log(part,truth,budget)))
        frame = pd.DataFrame(rows)
        frame.to_csv(name,index=False)
    assert len(frame) == (24 if smoke else 384)
    totals = frame.drop(columns=['profile','repeat']).groupby('budget').sum()
    if not smoke:
        prior = pd.read_csv(HOME/'attribution'/'series.csv').groupby('deadline').sum()
        for budget, row in totals.iterrows():
            match = prior.loc[budget]
            assert row.missing == match.region_miss and row.failures == match.region_miss+match.region_wrong
    totals['saving'] = 100*(1-totals.kept/totals.updates)
    assert (totals.single+totals.double <= totals.changes).all()
    assert (totals.changes <= totals.kept).all()
    totals.to_csv(folder/'receipts.csv')
    print(totals.round(3).to_string())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['smoke','series'])
    run(parser.parse_args().phase == 'smoke')
