from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_stats import HOME, weights
from feedback_weighted_stats import MATCHING, NATIVE, PREVIOUS, validate


CONTROLS = MATCHING + NATIVE + PREVIOUS


def order_effects(group, repetitions):
    ordered = group.sort_values(['unit', 'group', 'repeat', 'position'])
    units = ordered.unit.nunique()
    columns = CONTROLS + ['weighted']
    index = ['unit', 'repeat']
    totals = ordered.groupby(index + ['method'])[['wrong', 'miss', 'shots']].sum()
    totals = totals.unstack('method')
    counts = totals['shots'][columns].to_numpy()
    assert counts.shape == (units * 2, 14) and (counts == 5000).all()
    assert set(ordered.repeat) == {0, 1}
    draws = weights(units, length=4, trials=repetitions)
    observed = []
    resampled = []
    for cost in (0.5, 1.0):
        loss = totals['wrong'][columns] + cost * totals['miss'][columns]
        scores = loss.to_numpy().reshape(units, 2, len(columns))
        differences = scores[:, :, :-1] - scores[:, :, -1:]
        paired = differences.reshape(units, -1)
        observed.append(paired.sum(axis=0))
        resampled.append(draws @ paired)
    contrasts = np.stack(observed).reshape(2, 2, len(CONTROLS))
    cost_index, order, control_index = np.unravel_index(contrasts.argmin(), contrasts.shape)
    scale = 1000 / (units * 5000)
    worst = np.minimum.reduce([values.min(axis=1) for values in resampled]) * scale
    lower, upper = np.quantile(worst, [0.025, 0.975])
    forward, reverse = contrasts[1].min(axis=1)
    return dict(acquisitions=units, requests_per_order=units * 5000,
                forward=forward, reverse=reverse, combined=contrasts[1].sum(axis=0).min(),
                minimum=contrasts.min() * scale, lower=lower, upper=upper,
                cost=(0.5, 1.0)[cost_index], order=order, control=CONTROLS[control_index])


def analyze(smoke):
    folder = HOME / 'weighted_series'
    data = validate(folder, 'series')
    data = data.loc[data.collection.isin([1, 2])]
    reference = pd.read_csv(folder / 'contrasts.csv')
    reference = reference.query('comparison=="combined" and metric=="failed" and length==4')
    records = []
    for (collection, deadline), block in data.groupby(['collection', 'budget']):
        if smoke:
            block = block[block.unit.isin(sorted(block.unit.unique())[:8])]
        result = order_effects(block, 100 if smoke else 20000)
        if not smoke:
            row = reference.query('collection==@collection and budget==@deadline').iloc[0]
            assert result['combined'] == row.delta
            assert result['requests_per_order'] * 2 == row.requests
        records.append(dict(collection=collection, deadline=deadline, **result))
    summary = pd.DataFrame(records)
    print(summary.round(4).to_string(index=False))
    if not smoke:
        summary.to_csv(folder / 'order_sensitivity.csv', index=False)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    analyze(parser.parse_args().phase == 'smoke')
