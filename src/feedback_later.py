"""Recompute the later, within-run decoder comparisons from grouped counts."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from feedback_stats import HOME, weights
from feedback_weighted_stats import RIVALS


METRICS = ['shots', 'failed', 'wrong', 'miss', 'busy_us']
KEYS = ['collection', 'distance', 'unit', 'budget', 'method']


def read(source, methods, collections):
    frame = pd.read_csv(source)
    frame = frame[frame.collection.isin(collections) & frame.method.isin(methods)].copy()
    frame['unit'] = frame.group.str.split('/').str[0]
    frame['basis'] = frame.group.str.split('/').str[-2]
    assert set(frame.budget) == {11, 22, 63} and frame.shots.eq(5000).all()
    assert set(frame.basis) == {'X', 'Z'} and set(frame.repeat) == {0, 1}
    assert (frame.failed == frame.wrong + frame.miss).all() and (frame.failed <= frame.shots).all()
    assert not frame.duplicated(KEYS + ['basis', 'repeat']).any()
    assert frame.groupby(KEYS[:3]).size().eq(12 * len(methods)).all()
    assert frame.groupby(['collection', 'unit']).distance.nunique().eq(1).all()
    assert frame.groupby(['collection', 'group']).start.nunique().eq(1).all()
    for _, block in frame.groupby(['collection', 'group', 'budget']):
        order = block.sort_values('position').method.tolist()
        assert order == order[::-1]
    return frame


def later(source, trials):
    methods = RIVALS['combined'] + ['weighted', 'single', 'compiled']
    frame = read(source, methods, [1, 2])
    assert frame.start.eq(45000).all() and frame.workers.eq(2).all()
    records = []
    for (collection, budget), group in frame.groupby(['collection', 'budget']):
        data = group.groupby(['unit', 'method'])[METRICS].sum().unstack('method')
        assert len(data) == {1: 16, 2: 34}[collection]
        draws = weights(len(data), trials=trials)
        for cost in (1., .5):
            loss = data.wrong + cost * data.miss
            totals = loss.sum()
            for family, names in [('controls', RIVALS['combined']), ('single', ['single']), ('compiled', ['compiled'])]:
                best = totals[names].idxmin()
                factor = 1000 / data.shots.weighted.sum()
                paired = (loss[names].to_numpy() - loss.weighted.to_numpy()[:,None]) * factor
                lower, upper = np.quantile((draws @ paired).min(axis=1), [.025, .975])
                records.append(dict(collection=collection, budget=budget, cost=cost, family=family, best=best,
                                    requests=data.shots.weighted.sum(), baseline=totals[best], proposed=totals.weighted,
                                    wrong_saved=(data.wrong[best] - data.wrong.weighted).sum(),
                                    miss_saved=(data.miss[best] - data.miss.weighted).sum(),
                                    gain=(totals[best]-totals.weighted)*factor, lower=lower, upper=upper))
    return pd.DataFrame(records)


def evaluate(phase):
    directory = HOME / ('later_' + phase)
    directory.mkdir(exist_ok=True)
    source = HOME / 'compiled_series' / 'outcomes.csv'
    fingerprint = sha256(source.read_bytes()).hexdigest()
    expected = json.loads((source.parent / 'checksums.json').read_text())
    if fingerprint not in expected.values():
        raise ValueError('Archived outcomes differ from the measured run')
    trials = 100 if phase == 'smoke' else 20000
    comparisons = later(source, trials)
    comparisons.to_csv(directory / 'later.csv', index=False)
    protocol = dict(replications=trials, source_sha256=fingerprint, block_length=4,
                    analysis_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (directory / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf8')
    print(comparisons.query('cost == 1 and family == "controls"').round(4).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    if not __debug__:
        raise RuntimeError('Enable assertions')
    evaluate(parser.parse_args().phase)
