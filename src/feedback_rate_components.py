"""Attribute timely throughput differences to correct decisions and stream duration."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_stats import HOME, weights


TICKS_PER_MS = 10_000
REFERENCES = ('self', 'conditional')


def components(timely, duration, reference):
    """Average the two orders for replacing the success count and inverse duration."""
    old_count, new_count = timely[reference], timely['one']
    old_time, new_time = duration[reference], duration['one']
    if np.any(old_count <= 0) or np.any(old_time <= 0) or np.any(new_time <= 0):
        raise ValueError('A positive baseline rate and positive durations are required')
    old_rate = old_count / old_time
    new_rate = new_count / new_time
    count_term = (new_count - old_count) * (1 / old_time + 1 / new_time) / 2
    time_term = (old_count + new_count) * (old_time - new_time) / (2 * old_time * new_time)
    np.testing.assert_allclose(count_term + time_term, new_rate - old_rate, atol=1e-12)
    return {
        'timely_count': 100 * count_term / old_rate,
        'duration': 100 * time_term / old_rate,
        'total': 100 * (new_rate - old_rate) / old_rate,
    }


def analyze(smoke):
    folder = HOME / ('branch_smoke' if smoke else 'branch_series')
    data = pd.read_csv(folder / 'paired.csv')
    keep = data.method.isin(['one', *REFERENCES]) & (data.slots > 0)
    data = data.loc[keep].copy()
    keys = ['collection', 'acquisition', 'budget', 'slots', 'basis', 'repeat']
    if data.duplicated(keys + ['method']).any() or not data.groupby(keys).size().eq(3).all():
        raise ValueError('Every stream must have all three policies exactly once')
    if not data.groupby(keys).requests.nunique().eq(1).all():
        raise ValueError('The policies must serve identical request counts')
    data['timely'] = data.requests - data.wrong - data.late
    trials = 200 if smoke else 20_000
    maximum = np.zeros(trials)
    rows = []
    for collection, subset in data.groupby('collection'):
        units = sorted(subset.acquisition.unique())
        samples = weights(len(units), length=1 if smoke else 4, trials=trials,
                          seed=19027 + int(collection))
        design = np.vstack([np.ones(len(units)), samples])
        for (budget, slots), group in subset.groupby(['budget', 'slots']):
            by_unit = group.groupby(['acquisition', 'method'])
            if not by_unit.size().eq(4).all():
                raise ValueError('Expected two bases in each of two execution orders')
            totals = by_unit[['timely', 'elapsed']].sum().unstack().reindex(units)
            if totals.isna().any().any():
                raise ValueError('Missing collection member')
            timely = design @ totals.timely
            duration = (design @ totals.elapsed) / TICKS_PER_MS
            for reference in REFERENCES:
                for term, estimates in components(timely, duration, reference).items():
                    observed = estimates.iloc[0]
                    changes = estimates.iloc[1:].to_numpy() - observed
                    error = changes.std(ddof=1)
                    if error > 1e-12:
                        maximum = np.maximum(maximum, np.abs(changes) / error)
                    elif np.max(np.abs(changes)) > 1e-10:
                        raise ArithmeticError('Degenerate resampling distribution')
                    rows.append(dict(collection=collection, budget=budget, slots=slots,
                                     reference=reference, component=term, pct=observed, se=error))
    frame = pd.DataFrame(rows)
    if len(frame) != 108:
        raise ValueError('Expected 36 paired comparisons with three terms each')
    critical = np.quantile(maximum, 0.95)
    frame['critical'] = critical
    frame['lower'] = frame.pct - critical * frame.se
    frame['upper'] = frame.pct + critical * frame.se
    saved = pd.read_csv(folder / 'contrasts.csv')
    measured = saved.query('slots > 0 and measure == "timely_per_ms" and reference in @REFERENCES')
    check = frame.query('component == "total"').merge(
        measured, on=['collection', 'budget', 'slots', 'reference'], validate='1:1')
    if len(check) != 36:
        raise ValueError('Missing published throughput comparison')
    np.testing.assert_allclose(check.pct, 100 * check.gain / check.baseline, atol=1e-10)
    frame.to_csv(folder / 'rate_components.csv', index=False)
    print(frame.query('budget == 63 and slots == 6').round(6).to_string(index=False))
    print('All 36 observed rate changes match the paired throughput table.')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    analyze(parser.parse_args().phase == 'smoke')
