"""Paired comparisons for finite dependencies using the archived service profiles."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_policy import HOME
from feedback_stats import weights


def measures(data):
    requests, wrong, late, late_wrong, elapsed, delay, total = data.T
    return {
        'timely_per_ms': 10000 * (requests - wrong - late) / elapsed,
        'failures_per_1000': 1000 * (wrong + late) / requests,
        'eventual_errors_per_1000': 1000 * (wrong + late_wrong) / requests,
        'release_delay_ms': delay / 10000,
        'overruns_ms': total / 10000,
    }


def contrasts(smoke):
    folder = HOME / ('branch_smoke' if smoke else 'branch_series')
    data = pd.read_csv(folder / 'paired.csv')
    keys = ['collection', 'budget', 'slots', 'acquisition', 'basis', 'repeat', 'method']
    policies = {'self', 'one', 'fixed', 'conditional', 'guard', 'blind', 'plain', 'lookahead'}
    if set(data.method) != policies or data.duplicated(keys).any():
        raise ValueError('Missing rules or duplicate rows')
    if not data.groupby(keys[:-1]).size().eq(len(policies)).all():
        raise ValueError('Unpaired policies')
    counts = ['requests', 'wrong', 'late', 'late_wrong', 'elapsed', 'delay', 'sum_overruns']
    if (data[counts] < 0).any().any() or (data.late_wrong > data.late).any():
        raise ValueError('Invalid service counts')
    if not data.groupby(['collection', 'acquisition', 'basis', 'repeat']).requests.nunique().eq(1).all():
        raise ValueError('Unpaired exposures')
    if not (data.elapsed >= 110 * (data.requests - 1) + data.delay + 10 * data.budget).all():
        raise ValueError('Incomplete observation window')
    if not (data.query('slots==0').delay == 0).all():
        raise ValueError('Nonzero delay at periodic release')
    if not (data.query('slots==1').delay == data.query('slots==1').sum_overruns).all():
        raise ValueError('One-slot identity failed')
    plain = data.query('method=="plain"').copy()
    plain['errors'] = plain.wrong + plain.late_wrong
    if not plain.groupby(['collection','acquisition','basis']).errors.nunique().eq(1).all():
        raise ValueError('The first prediction changed')
    output = []
    for collection, block in data.groupby('collection'):
        n = block.acquisition.nunique()
        if n != (2 if smoke else {1:16, 2:34}[collection]):
            raise ValueError('Incorrect acquisition count')
        design = weights(n, length=1 if smoke else 4, trials=200 if smoke else 20000,
                         seed=19027 + int(collection))
        design = np.vstack([np.ones(n), design])
        for (budget, slots), cell in block.groupby(['budget','slots']):
            panel = cell.groupby(['method','acquisition'])[counts].sum()
            stats = {key: measures(design @ panel.loc[key].to_numpy()) for key in policies}
            for ref in sorted(policies - {'one'}):
                for name, values in stats['one'].items():
                    baseline = stats[ref][name]
                    diff = values - baseline
                    if name != 'timely_per_ms':
                        diff = -diff
                    lower, upper = np.quantile(diff[1:], [.025, .975])
                    row = dict(collection=collection, budget=budget, slots=slots, reference=ref,
                               measure=name, baseline=baseline[0], one=values[0], gain=diff[0],
                               lower=lower, upper=upper)
                    if name == 'release_delay_ms' and slots and baseline.min() > 0:
                        relative = 100 * diff / baseline
                        row['percent'] = relative[0]
                        row['pct_low'], row['pct_high'] = np.quantile(relative[1:], [.025, .975])
                    output.append(row)
    frame = pd.DataFrame(output)
    saved = pd.read_csv(folder / 'summary.csv').query('method=="one"')
    check = frame.query('measure=="timely_per_ms" and reference=="self"')
    join = check.merge(saved, on=['collection','budget','slots'], how='inner', validate='1:1')
    if len(join) != 24:
        raise ValueError('Unexpected number of controller settings')
    for metric in ['gain', 'lower', 'upper']:
        np.testing.assert_allclose(join[metric], join[metric+'_self'], atol=1e-10)
    frame.to_csv(folder / 'contrasts.csv', index=False)
    selected = frame.query('budget==63 and slots==6 and reference in ["self", "conditional"]')
    print(selected.round(5).to_string(index=False))
    print('Throughput gains on dependent releases', frame.query(
        'slots>0 and measure=="timely_per_ms" and reference=="self"').lower.gt(0).sum())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    contrasts(parser.parse_args().phase == 'smoke')
