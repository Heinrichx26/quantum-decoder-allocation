from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_policy import HOME
from feedback_stats import weights


def compare(phase):
    cyclic = pd.read_csv(HOME / 'coupling.csv')
    primary = cyclic[(cyclic.source == 'evaluation') & (cyclic.direction == 'forward') &
                     (cyclic.workers == 2) & (cyclic.stage == 2) & (cyclic.deeper == 0)].copy()
    primary['profile'] = primary.group + '-d5_at_q5_5-' + primary.basis + '-r10'
    primary['collection'] = 1
    secondary = pd.read_csv(HOME / 'holdout_series' / 'effects.csv')
    secondary = secondary[secondary.baseline == 'fixed'].copy()
    secondary['profile'] = secondary.group.str.replace('/', '-')
    secondary['collection'] = 2
    secondary.rename(columns={'reference': 'fixed', 'actual': 'guard'}, inplace=True)
    fields = ['collection', 'budget', 'profile', 'repeat', 'shots']
    combined = pd.concat([primary[fields + ['fixed', 'guard']], secondary[fields + ['fixed', 'guard']]])
    shared = pd.read_csv(HOME / 'dispatch.csv')
    shared = shared[(shared.baseline == 'fixed') & (shared.policy == 'guard')]
    full = combined.merge(shared, on=fields, validate='one_to_one', how='outer', indicator=True)
    assert full._merge.eq('both').all()
    smoke = phase == 'smoke'
    rows = []
    trials = 200 if smoke else 20000
    minimum = np.full(trials + 1, np.inf)
    for source, part in full.groupby('collection'):
        acquisitions = sorted(part.acquisition.unique())
        assert len(acquisitions) == (16 if source == 1 else 34)
        design = weights(len(acquisitions), trials=trials, seed=83405 + source - 1)
        design = np.vstack((np.ones(len(acquisitions)), design))
        for budget, subset in part.groupby('budget'):
            paired = subset.groupby('acquisition')[['fixed', 'guard', 'reference', 'actual', 'shots']].sum()
            assert list(paired.index) == acquisitions and paired.shots.nunique() == 1
            fixed, guard, first, second, size = (design @ paired.to_numpy()).T
            gain = fixed - first
            alternate = guard - second
            switch = fixed - guard
            live = first - second
            difference = np.minimum(gain, alternate) - np.maximum(abs(switch), abs(live))
            if smoke:
                for index, sample in enumerate(design[:5]):
                    counts = paired.iloc[np.repeat(np.arange(len(paired)), sample.astype(int))].sum()
                    assert difference[index] == min(counts.fixed - counts.reference, counts.guard - counts.actual) - max(
                        abs(counts.fixed - counts.guard), abs(counts.reference - counts.actual))
            minimum = np.minimum(minimum, difference * 1000 / size)
            row = dict(collection=source, budget=budget, shots=int(size[0]), cyclic_fixed=int(fixed[0]),
                       cyclic_guard=int(guard[0]), shared_fixed=int(first[0]), shared_guard=int(second[0]))
            for key, value in [('pool_fixed', gain), ('pool_guard', alternate), ('switch_cyclic', switch),
                               ('switch_shared', live), ('difference', difference)]:
                row[key] = int(value[0])
                row[key + '_low'], row[key + '_high'] = np.quantile(value[1:], [.025, .975])
            rows.append(row)
    report = pd.DataFrame(rows)
    print(report[['collection', 'budget', 'pool_fixed', 'pool_guard', 'switch_cyclic', 'switch_shared',
                  'difference', 'difference_low', 'difference_high']].to_string(index=False))
    print('Smallest margin per 1,000 and central interval:', minimum[0], np.quantile(minimum[1:], [.025, .975]))
    if not smoke:
        report.to_csv(HOME / 'pooling.csv', index=False)
        pd.DataFrame({'minimum_per_1000': minimum}).to_csv(HOME / 'pooling_minimum.csv', index=False)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    compare(parser.parse_args().phase)
