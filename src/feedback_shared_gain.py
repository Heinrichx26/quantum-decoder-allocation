from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_policy import HOME
from feedback_stats import weights


PAIRS = [('cyclic_fixed', 'shared_fixed'), ('cyclic_guard', 'shared_blind'), ('cyclic_guard', 'shared_guard')]


def analyze(phase):
    directory = HOME / ('assignment_' + phase)
    frame = pd.read_csv(directory / 'outcomes.csv')
    frame['sample'] = frame.group.str.split('/').str[0]
    recorded = pd.read_csv(directory / 'comparisons.csv').set_index(['collection', 'budget', 'baseline', 'policy'])
    trials = 200 if phase == 'smoke' else 20000
    minima = np.full((trials + 1, 2), np.inf)
    rows = []
    for source, data in frame.groupby('collection'):
        count = data['sample'].nunique()
        samples = weights(count, trials=trials, seed=83405 + source - 1)
        samples = np.vstack((np.ones(count), samples))
        for budget, part in data.groupby('budget'):
            by_group = part.groupby(['sample', 'method'])[['wrong', 'miss', 'shots']].sum().unstack()
            assert by_group.shots.nunique(axis=1).eq(1).all() and by_group.shots.iloc[:, 0].nunique() == 1
            for base, target in PAIRS:
                key = (source, budget, base, target)
                wrong = (by_group.wrong[base] - by_group.wrong[target]).to_numpy()
                missing = (by_group.miss[base] - by_group.miss[target]).to_numpy()
                size = by_group.shots[base].sum()
                exact = samples @ (wrong + missing)
                half = samples @ (wrong + .5 * missing)
                assert exact[0] == recorded.loc[key, 'net'] and size == recorded.loc[key, 'shots']
                gains = 1000 * np.column_stack((exact, half)) / size
                minima = np.minimum(minima, gains)
                for column, cost in enumerate([1., .5]):
                    low, high = np.quantile(gains[1:, column], [.025, .975])
                    rows.append(dict(collection=source, budget=budget, baseline=base, policy=target, cost=cost,
                                     per_1000=gains[0, column], low=low, high=high))
    summary = pd.DataFrame(rows)
    assert len(summary) == 36 and summary.per_1000.min() == minima[0].min()
    for name, minimum in [('unit', minima[:, 0]), ('both', minima.min(axis=1))]:
        print(name, 'observed minimum per 1,000 and paired range', minimum[0], np.quantile(minimum[1:], [.025, .975]))
    if phase == 'series':
        summary.to_csv(directory / 'assignment_gain.csv', index=False)
        pd.DataFrame({'unit': minima[:, 0], 'half': minima[:, 1]}).to_csv(directory / 'assignment_minima.csv', index=False)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    analyze(parser.parse_args().phase)
