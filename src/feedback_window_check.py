"""Compare the same ranked rule on two disjoint windows with the same thirteen timed controls."""
from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd

from feedback_stats import HOME, weights
from feedback_weighted_stats import MATCHING, NATIVE, PREVIOUS


CONTROLS = MATCHING + NATIVE + PREVIOUS
VARIANTS = ['weighted', 'single', 'managed']
WINDOWS = [('weighted_series', 25000, 2500), ('compiled_series', 45000, 5000)]


def read_window(folder, start, size, smoke):
    source = HOME / folder
    protocol = json.loads((source / 'protocol.json').read_text())
    data = pd.read_csv(source / 'outcomes.csv')
    data = data[data.collection.isin([1, 2])].copy()
    if protocol['period'] != 11 or not data.workers.eq(2).all():
        raise ValueError('Mismatched worker count or release period')
    if not data.start.eq(start).all() or not data.shots.eq(size).all():
        raise ValueError('Unexpected shot interval')
    if not (data.wrong + data.miss).eq(data.failed).all():
        raise ValueError('Failure accounting')
    data['unit'] = data.group.str.split('/').str[0]
    data['basis'] = data.group.str.split('/').str[2]
    if smoke:
        data = data[data.unit.isin(['sample_05', 'sample_06'])].copy()
    if set(data.basis) != {'X', 'Z'} or set(data.budget) != {11, 22, 63}:
        raise ValueError('Incomplete coverage')
    identity = ['collection', 'group', 'budget']
    for _, group in data.groupby(identity):
        labels = list(group.sort_values('position').method)
        if labels != labels[::-1] or len(labels) != 2 * len(set(labels)):
            raise ValueError('Policy order differs from the reverse repetition')
    methods = CONTROLS + VARIANTS
    same = data[data.method.isin(methods)].copy()
    keys = ['collection', 'unit', 'budget', 'basis', 'repeat', 'method']
    if same.duplicated(keys).any() or not same.groupby(keys[:3]).size().eq(4 * len(methods)).all():
        raise ValueError('Incomplete or duplicate common methods')
    return same.set_index(keys).sort_index()[['shots', 'failed', 'wrong', 'miss']]


def main(smoke):
    if WINDOWS[0][1] + WINDOWS[0][2] > WINDOWS[1][1]:
        raise ValueError('Overlapping windows')
    early, late = [read_window(*entry, smoke) for entry in WINDOWS]
    pd.testing.assert_index_equal(early.index, late.index)
    rows = []
    deviations = []
    for collection in [1, 2]:
        n = early.loc[collection].index.get_level_values('unit').nunique()
        if n != (2 if smoke else {1: 16, 2: 34}[collection]):
            raise ValueError('Missing acquisitions')
        design = weights(n, length=1 if smoke else 4, trials=200 if smoke else 20000)
        simultaneous = weights(n, length=1 if smoke else 4, trials=len(design), seed=45509 + collection)
        for budget in (11, 22, 63):
            for window, sample in [('early', early), ('late', late)]:
                block = sample.loc[collection].xs(budget, level='budget')
                by_unit = block.groupby(['unit', 'method']).sum()
                matrix = by_unit.failed.unstack()
                totals = by_unit.groupby('method').sum()
                denom = totals.loc['weighted', 'shots']
                if totals.shots.nunique() != 1:
                    raise ValueError('Unequal sample size')
                # Bound all 13 paired differences before selecting a reference in any cell.
                effects = matrix[CONTROLS].sub(matrix.weighted, axis=0).to_numpy() * (1000 / denom)
                observed = effects.sum(axis=0)
                differences = simultaneous @ effects - observed
                scale = differences.std(axis=0, ddof=1)
                if np.any((scale == 0) & (np.max(np.abs(differences), axis=0) > 1e-10)):
                    raise ArithmeticError('Degenerate standard error')
                scaled = np.zeros_like(differences)
                np.divide(differences, scale, out=scaled, where=scale > 1e-12)
                deviations.append((np.abs(scaled).max(axis=1), observed, scale))
                for name, rivals in [('controls', CONTROLS), ('single', ['single']), ('managed', ['managed'])]:
                    best = totals.loc[rivals, 'failed'].idxmin()
                    ref = totals.loc[best]
                    ranked = totals.loc['weighted']
                    draws = (design @ matrix[rivals].to_numpy()).min(axis=1) - design @ matrix.weighted.to_numpy()
                    lower, upper = np.quantile(draws * 1000 / denom, [.025, .975])
                    rows.append(dict(collection=collection, budget=budget, window=window,
                                     comparison=name, best=best, requests=denom, baseline=ref.failed,
                                     ranked=ranked.failed, wrong_saved=ref.wrong-ranked.wrong,
                                     misses_saved=ref.miss-ranked.miss, gain=1000*(ref.failed-ranked.failed)/denom,
                                     lower=lower, upper=upper, relative=100*(ref.failed-ranked.failed)/ref.failed))
    results = pd.DataFrame(rows)
    if not smoke:
        ref = pd.read_csv(HOME / 'weighted_series' / 'contrasts.csv')
        ref = ref.query('collection < 3 and length==4 and metric=="failed" and comparison=="combined"')
        check = results.query('window=="early" and comparison=="controls"').merge(
            ref, on=['collection','budget'], validate='1:1', suffixes=('', '_saved'))
        for metric in ['gain', 'lower', 'upper']:
            np.testing.assert_allclose(check[metric], check[metric+'_saved'], atol=1e-10)
    radius = np.quantile(np.max([item[0] for item in deviations], axis=0), 0.95)
    family = results.query('comparison == "controls"').copy()
    if len(family) != 12 or len(CONTROLS) != 13:
        raise ValueError('Incomplete comparison family')
    np.testing.assert_allclose(family.gain, [values.min() for _, values, _ in deviations], atol=1e-10)
    family['radius'] = radius
    family['sim_lower'] = [(values - radius * se).min() for _, values, se in deviations]
    family['sim_upper'] = [(values + radius * se).min() for _, values, se in deviations]
    if (family.sim_lower > family.gain).any() or (family.sim_upper < family.gain).any():
        raise ValueError('Invalid simultaneous band')
    destination = HOME / ('window_smoke' if smoke else 'window_series')
    destination.mkdir(exist_ok=True)
    results.to_csv(destination / 'contrasts.csv', index=False)
    family.to_csv(destination / 'simultaneous.csv', index=False)
    print(family[['collection', 'budget', 'window', 'gain', 'radius', 'sim_lower', 'sim_upper']]
          .round(5).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    main(parser.parse_args().phase == 'smoke')
