"""Paired comparison of frozen decoding policies under a change in offered load."""
from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd
from numba import njit

from feedback_dispatch import advance, events, rules
from feedback_policy import HOME, profile, solve


@njit(cache=True)
def score(times, errors, classes, budget, table, period):
    low = high = correct = 0
    for index in range(len(times)):
        low, high, credit = advance(index, low, high, times, errors, classes,
                                    budget * 10, table, period * 10)
        correct += credit
    return len(times) - correct


def policies(budget, period, fits, model):
    nominal = rules(budget, fits)
    ages = np.arange(budget + 1)
    conditional = np.array(fits[f'2:{budget}']['conditional'])
    by_class = (ages < conditional[:, None]).astype(np.uint8)
    nominal['conditional'] = np.stack([by_class, by_class])
    nominal['updated'] = solve(model, budget, period, 2, 2)[0]
    if period == 11:
        np.testing.assert_array_equal(nominal['one'], nominal['updated'])
    return nominal


def run(smoke):
    fits = json.loads((HOME / 'fit_series' / 'limits.json').read_text())
    with np.load(HOME / 'calibrate' / 'observations.npz') as sample:
        model = profile(sample['observations'])
        training = {name.split('/')[0] for name in sample['groups']}
    periods = (8, 11, 14) if smoke else range(8, 15)
    tables = {(budget, period): policies(budget, period, fits, model)
              for budget in (11, 22, 63) for period in periods}
    rows = []
    for collection, folder in [(1, HOME / 'common' / 'series'), (2, HOME / 'holdout_series')]:
        paths = sorted(folder.glob('sample*.npz'))
        if len(paths) != {1: 32, 2: 68}[collection]:
            raise ValueError(f'Incomplete profiles in set {collection}')
        for path in (paths[:4] if smoke else paths):
            unit, _, basis, _ = path.stem.split('-')
            if collection == 1 and unit in training:
                raise ValueError(f'Calibration overlap in {unit}')
            with np.load(path) as data:
                ends, errors, classes = data['end'], data['errors'], data['classes']
            if ends.shape != (2, len(classes), 3) or (np.diff(ends, axis=2) < 0).any():
                raise ValueError(f'Invalid end times in {path.name}')
            for repeat, times in enumerate(ends):
                for (budget, period), options in tables.items():
                    losses = {}
                    for name, table in options.items():
                        losses[name] = score(times, errors, classes, budget, table, period)
                        if smoke:
                            n = 200
                            expected = events(times[:n], errors[:n], classes[:n], budget * 10,
                                              table, table, 0, period * 10)
                            observed = score(times[:n], errors[:n], classes[:n], budget, table, period)
                            if n - expected.sum() != observed:
                                raise ValueError(f'Event replay mismatch for {name}')
                    rows.append(dict(collection=collection, profile=path.stem, acquisition=unit,
                                     basis=basis, repeat=repeat, budget=budget, period=period,
                                     shots=len(times), **losses))
    results = pd.DataFrame(rows)
    match = ['collection', 'profile', 'repeat', 'budget', 'period']
    old = pd.read_csv(HOME / 'pressure_series' / 'outcomes.csv').query('rule=="updated_period"')
    joint = results.merge(old[match + ['reference', 'actual']], on=match, how='left', validate='1:1')
    np.testing.assert_array_equal(joint['self'], joint['reference'])
    np.testing.assert_array_equal(joint['updated'], joint['actual'])
    prior = pd.read_csv(HOME / 'dispatch.csv')
    nominal = results[results.period == 11].set_index(match[:-1])
    for (control, rule), group in prior.groupby(['baseline', 'policy']):
        matched = group.set_index(match[:-1]).loc[nominal.index]
        np.testing.assert_array_equal(nominal[control], matched.reference)
        np.testing.assert_array_equal(nominal[rule], matched.actual)
    print('Validated historical paired profiles', len(joint))
    print(results.groupby(['budget','collection','period'])[['shots','self','fixed','conditional','one','updated','lookahead','guard']].sum().to_string())
    folder = HOME / ('load_comparison_smoke' if smoke else 'load_comparison')
    folder.mkdir(exist_ok=True)
    results.to_csv(folder / 'paired.csv', index=False)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    run(parser.parse_args().phase == 'smoke')
