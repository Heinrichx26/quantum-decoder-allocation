"""Compare completed predictions with equal weight for each tested code distance."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_stats import HOME


def compare(smoke):
    source = HOME / 'weighted_series' / 'fallback_bounds.csv'
    records = pd.read_csv(source, dtype={'distance': str})
    counts = ['shots', 'unresolved', 'reference', 'proposed', 'repairs', 'reversals',
              'gain', 'resolved_gain', 'lower', 'upper']
    full = records.query('distance == "all"').set_index('method')
    rows = records.query('distance != "all"').copy()
    if smoke:
        rows = rows[rows.method.isin(['corr', 'hamld', 'gari'])]
    if rows.duplicated(['method', 'distance']).any():
        raise ValueError('Repeated decoder and distance')
    if not (rows.gain == rows.repairs - rows.reversals).all():
        raise ValueError('Paired accuracy counts differ')
    if not (rows.gain == rows.reference - rows.proposed).all():
        raise ValueError('Incorrect net saving')
    if not (rows.upper - rows.lower == rows.unresolved).all():
        raise ValueError('Invalid fallback range')
    results = []
    for name, group in rows.groupby('method'):
        if set(group.distance) != {'3', '5', '7'}:
            raise ValueError(f'Missing distances for {name}')
        np.testing.assert_array_equal(group[counts].sum(), full.loc[name, counts])
        rates = group.set_index('distance')[['gain', 'lower', 'upper']].mul(1000).div(
            group.set_index('distance').shots, axis=0)
        pooled = group.gain.sum() * 1000 / group.shots.sum()
        resolved = 1000 * group.resolved_gain / (group.shots - group.unresolved)
        results.append(dict(method=name, pooled=pooled, equal=rates.gain.mean(),
                            distance3=rates.gain.loc['3'], distance5=rates.gain.loc['5'],
                            distance7=rates.gain.loc['7'], resolved_equal=resolved.mean(),
                            lower=rates.lower.mean(), upper=rates.upper.mean()))
    result = pd.DataFrame(results)
    if len(result) != (3 if smoke else 8):
        raise ValueError('Unexpected decoder panel')
    if not (result.lower <= result.equal + 1e-12).all() or not (result.upper >= result.equal - 1e-12).all():
        raise ValueError('Imputed comparison falls outside fallback limits')
    output = HOME / ('distance_smoke' if smoke else 'distance_series')
    output.mkdir(exist_ok=True, parents=True)
    result.to_csv(output / 'equal_weight.csv', index=False)
    print(result.round(4).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    compare(parser.parse_args().phase == 'smoke')
