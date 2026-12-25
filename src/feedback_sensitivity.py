from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_stats import HOME, SEED, weights


def samples(phase, name):
    frame = pd.read_csv(HOME / f'{name}_{phase}' / 'outcomes.csv')
    if name == 'external':
        frame['collection'] = 2
    frame['unit'] = frame.group.str.split('/').str[0]
    assert (frame.wrong + frame.miss == frame.failed).all()
    group = ['collection', 'unit', 'deadline', 'method']
    assert frame.groupby(group).size().eq(4).all()
    data = frame.groupby(group)[['shots', 'wrong', 'miss', 'failed']].sum().unstack('method')
    assert not data.isna().any().any() and data.shots.nunique(axis=1).eq(1).all()
    return data


def compare(phase):
    smoke = phase == 'smoke'
    compact = samples(phase, 'compact')
    external = samples(phase, 'external').loc[2]
    assert external.shots.plain.equals(compact.loc[2].shots.plain)
    observed, sampled, draws = [], [], {}
    for collection in (1, 2):
        group = compact.loc[collection]
        assert group.shots.fixed.nunique() == 1
        delta = (group.failed.fixed - group.failed.guard).unstack('deadline')
        assert delta.columns.tolist() == [11, 22, 63]
        assert len(delta) == (1 if smoke else {1: 16, 2: 34}[collection])
        design = weights(len(delta), 4, 100 if smoke else 20000, SEED + collection)
        draws[collection] = design
        scale = 1000 / (len(delta) * group.shots.fixed.iloc[0])
        observed.extend(delta.sum().abs().to_numpy() * scale)
        sampled.append(np.abs(design @ delta.to_numpy()) * scale)
    resampled = np.hstack(sampled).max(axis=1)
    rows = []

    def summarize(metric, deadline, estimate, replicates):
        low, median, high = np.quantile(replicates, [.025, .5, .975])
        rows.append(dict(metric=metric, deadline=deadline, observed=estimate,
                         low=low, median=median, high=high, samples=len(replicates)))

    summarize('max_abs_per_1000', 'all', max(observed), resampled)
    for deadline in (11, 22, 63):
        contrasts = []
        for run in (external, compact.loc[2]):
            block = run.xs(deadline, level='deadline')
            for baseline in ('plain', 'queue'):
                wrong = block.wrong[baseline] - block.wrong.guard
                miss = block.miss[baseline] - block.miss.guard
                assert (wrong + miss).equals(block.failed[baseline] - block.failed.guard)
                contrasts.extend([wrong + miss / 2, wrong + miss])
        values = pd.concat(contrasts, axis=1)
        assert not values.isna().any().any() and values.shape == (draws[2].shape[1], 8)
        worst = values.sum().min()
        bootstrap = (draws[2] @ values.to_numpy()).min(axis=1)
        summarize('min_weighted_gain', deadline, worst, bootstrap)
    results = pd.DataFrame(rows)
    print(results.to_string(index=False))
    if not smoke:
        results.to_csv(HOME / 'sensitivity.csv', index=False)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    compare(parser.parse_args().phase)
