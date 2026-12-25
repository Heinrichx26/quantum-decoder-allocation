from argparse import ArgumentParser
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from feedback_stats import HOME, weights

CONTROL = ['prefix','queue','plain','conditional','fixed','guard','one','native','correlated','progressive',
           'adaptive','expanded','reduced','single','managed','weighted']
KEY = ['collection','distance','budget']


def contrasts(block, replications):
    groups = block.unit.nunique()
    draws = weights(groups,4,replications) if groups>=8 and block.collection.iloc[0]<3 else None
    metrics = ['failed','half','delay_fail','serial_fail','busy_us']
    for metric in metrics:
        table = block.pivot_table(index='unit',columns='method',values=metric,aggfunc='sum')
        assert table.notna().all().all()
        methods = list(table.columns)
        candidates = [name for name in CONTROL if name in methods]
        if block.distance.iloc[0]==3:
            candidates += ['routes','individual','eight','direct']
        else:
            candidates += ['direct','eight','two']
        candidates += [name for name in ['gated','two-stage'] if name in methods]
        assert set(methods)==set(candidates+['compiled'])
        total = table.sum()
        observed = total.compiled
        boot = draws @ table.to_numpy() if draws is not None else None
        denominator = int(block[block.method=='compiled'].shots.sum())
        rivals = dict(controls=[name for name in candidates if name in CONTROL],all=candidates,
                      matching=[name for name in candidates if name in CONTROL[:7]])
        for name in candidates:
            rivals[name] = [name]
        for test,rival in rivals.items():
            champion = total[rival].idxmin()
            ref = total[champion]
            lower,upper = np.nan,np.nan
            if boot is not None:
                delta = boot[:,table.columns.get_indexer(rival)].min(axis=1)-boot[:,methods.index('compiled')]
                lower,upper = np.quantile(delta/denominator,[.025,.975])
            yield dict(metric=metric,comparison=test,champion=champion,requested=denominator,
                       reference=ref,compiled=observed,relative=100*(ref-observed)/ref if ref>0 else np.nan,
                       gain=(ref-observed)/denominator,low=lower,high=upper,units=groups)


def verify(smoke):
    source = HOME / 'compiled_series'
    fingerprints = json.loads((source / 'checksums.json').read_text())
    for name in ('outcomes.csv', 'protocol.json', 'aggregate.csv', 'contrasts.csv'):
        assert sha256((source / name).read_bytes()).hexdigest() == fingerprints[name], name
    frame = pd.read_csv(source / 'outcomes.csv')
    protocol = json.loads((source / 'protocol.json').read_text())
    assert set(zip(frame.collection, frame.group)) == set(map(tuple, protocol['jobs']))
    assert (frame.failed == frame.wrong + frame.miss).all()
    assert not frame.duplicated(['collection', 'group', 'budget', 'repeat', 'method']).any()
    assert frame.shots.eq(5000).all() and frame.start.eq(45000).all()
    assert frame.groupby('collection').group.nunique().tolist() == [32, 68, 28]
    frame['unit'] = frame.group.str.split('/').str[0]
    frame['half'] = frame.wrong + .5 * frame.miss
    columns = ['shots', 'wrong', 'miss', 'failed', 'busy_us', 'delay_fail', 'serial_fail',
               'latch_fail', 'half', 'review', 'reviewed', 'limits']
    totals = frame.groupby(KEY + ['method'])[columns].sum()
    totals['mean_us'] = totals.busy_us / totals.shots
    stored = pd.read_csv(source / 'aggregate.csv')
    pd.testing.assert_frame_equal(totals.reset_index(), stored, rtol=1e-12, atol=1e-12)
    rows = []
    for key, block in frame.groupby(KEY):
        for result in contrasts(block, 50 if smoke else 20000):
            rows.append({**dict(zip(KEY, key)), **result})
        if smoke:
            break
    estimates = pd.DataFrame(rows)
    target = pd.read_csv(source / 'contrasts.csv')
    if smoke:
        subset = ['low', 'high']
        estimates = estimates.drop(columns=subset)
        target = target.iloc[:len(estimates)].drop(columns=subset)
    pd.testing.assert_frame_equal(estimates, target, rtol=1e-12, atol=1e-12)
    print(f'Later timing window: {len(stored)} totals and {len(estimates)} contrasts agree.')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    if not __debug__:
        raise RuntimeError('Run Python with assertions enabled.')
    verify(parser.parse_args().phase == 'smoke')
