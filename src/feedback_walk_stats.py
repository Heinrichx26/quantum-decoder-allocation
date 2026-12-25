from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd

from feedback_stats import HOME, weights


def checked(folder):
    protocol = json.loads((folder / 'protocol.json').read_text())
    frame = pd.read_csv(folder / 'outcomes.csv')
    method_ids = protocol['methods']
    expected = set(method_ids.values())
    assert set(frame.method) == expected
    assert set(frame.budget) == set(protocol['budgets'])
    assert set(frame.workers) == set(protocol['workers'])
    assert set(zip(frame.collection, frame.group)) == set(map(tuple, protocol['jobs']))
    keys = ['collection','group','workers','budget']
    assert len(frame) == len(protocol['jobs'])*len(protocol['workers'])*len(protocol['budgets'])*len(expected)*2
    assert (frame.shots == protocol['size']).all()
    assert (frame.failed == frame.wrong+frame.miss).all()
    assert (frame.expired <= frame.miss).all()
    assert (frame.capped + frame.extended <= frame.correction).all()
    assert (frame.correction <= frame.local).all()
    for _, block in frame.groupby(keys):
        order = block.sort_values('position')
        assert order.position.tolist() == list(range(2*len(expected)))
        assert set(order.method.iloc[:len(expected)]) == expected
        assert order.method.tolist() == order.method.tolist()[::-1]
        assert np.array_equal(order.repeat, order.position // len(expected))
    frame['sample'] = frame.group.str.split('/').str[0]
    frame['basis'] = frame.group.str.split('/').str[2]
    control = [name for code, name in method_ids.items() if int(code) < 30]
    return frame, control


def analyze(folder, trials):
    frame, controls = checked(folder)
    results = []
    contrasts = []
    keys = ['collection', 'workers', 'budget']
    metrics = ['shots','wrong','miss','failed','busy_us','delay_fail','serial_fail','limits','local',
               'latch_fail','correction','extended','capped','correlated','resolved','visits']
    for key, group in frame.groupby(keys):
        collection, workers, budget = key
        info = dict(zip(keys, key))
        totals = group.groupby('method')[metrics].sum()
        totals['mean_us'] = totals.busy_us/totals.shots
        totals['per_thousand'] = 1000*totals.failed/totals.shots
        best = totals.loc[controls, 'failed'].idxmin()
        results.append(totals.reset_index().assign(**info, best_control=best))
        sample = group.groupby(['sample','method'])[metrics].sum()
        blocks = sample.shots.unstack()
        assert blocks.nunique().max() == 1 and blocks.iloc[0].nunique() == 1
        assert len(group) == len(blocks)*4*len(totals)
        design = weights(len(blocks), length=4, trials=trials, seed=83405+collection)
        for metric in ['failed','miss','wrong','busy_us','delay_fail','serial_fail']:
            values = sample[metric].unstack()
            proposal = values.expanded.to_numpy()
            differences = values.to_numpy() - proposal[:,None]
            distribution = design @ differences
            reference = values.columns.get_indexer(controls)
            for index, label in enumerate(list(values.columns)+['best_control']):
                if label == 'expanded':
                    continue
                if label == 'best_control':
                    if metric != 'failed':
                        continue
                    delta = differences.sum(axis=0)[reference].min()
                    bootstrap = distribution[:,reference].min(axis=1)
                else:
                    delta = differences[:,index].sum()
                    bootstrap = distribution[:,index]
                low, high = np.quantile(bootstrap, [.025, .975])
                contrasts.append(dict(**info,metric=metric,control=label,delta=delta,low=low,high=high,
                                      samples=len(blocks),trials=trials))
    summary = pd.concat(results, ignore_index=True)
    paired = pd.DataFrame(contrasts)
    summary.to_csv(folder/'summary.csv',index=False)
    paired.to_csv(folder/'paired.csv',index=False)
    frame.groupby(keys+['basis','repeat','method'])[metrics].sum().to_csv(folder/'strata.csv')
    print(paired.loc[(paired.metric=='failed') & (paired.control=='best_control')].to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['smoke','pilot','series'])
    options = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions for analysis')
    analyze(HOME / ('walk_'+options.phase), 20000 if options.phase=='series' else 100)
