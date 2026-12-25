"""Paired block intervals for the full range of missing-response costs."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from feedback_stats import weights


ROOT = Path(__file__).resolve().parents[1] / 'results' / 'feedback'
REFERENCES = ('one', 'conditional', 'expiry', 'abort')


def evaluate(smoke):
    folder = ROOT / ('reservation_smoke' if smoke else 'reservation_series')
    records = pd.concat([pd.read_csv(folder / f'{name}.csv') for name in ('paired', 'resume')])
    records = records[records.method.isin((*REFERENCES, 'resume'))]
    keys = ['collection', 'period', 'budget', 'acquisition', 'basis', 'repeat']
    assert not records.duplicated(keys + ['method']).any()
    assert records.groupby(keys).size().eq(len(REFERENCES) + 1).all()
    assert records.groupby(keys).requests.nunique().eq(1).all()
    assert (records.wrong + records.missing == records.failures).all()
    original = pd.read_csv(folder / 'contrasts.csv').set_index(keys[:3] + ['reference'])
    data = records.groupby(keys[:4] + ['method'])[['wrong', 'missing', 'requests']].sum().unstack()
    summaries = []
    errors = []
    for collection, group in data.groupby(level='collection'):
        units = group.index.get_level_values('acquisition').unique()
        draws = weights(len(units), length=1 if smoke else 4, trials=500 if smoke else 20000,
                        seed=42199 + collection)
        for (period, budget), subset in group.groupby(level=['period', 'budget']):
            assert subset.index.get_level_values('acquisition').equals(units)
            sizes = subset.requests.resume.to_numpy()
            assert np.ptp(sizes) == 0
            scale = 1000 / sizes.sum()
            for reference in REFERENCES:
                wrong = (subset.wrong[reference] - subset.wrong.resume).to_numpy()
                missing = (subset.missing[reference] - subset.missing.resume).to_numpy()
                assert (wrong + missing).sum() == original.loc[(collection, period, budget, reference), 'saved']
                for cost in (0.5, 1.0):
                    difference = wrong + cost * missing
                    gain = scale * difference.sum()
                    deviations = scale * (draws @ difference) - gain
                    spread = deviations.std(ddof=1)
                    errors.append(deviations / spread if spread > 1.e-12 else np.zeros_like(deviations))
                    summaries.append(dict(collection=collection, period=period, budget=budget,
                                          reference=reference, cost=cost, wrong_saved=wrong.sum(),
                                          misses_saved=missing.sum(), gain=gain, se=spread))
    result = pd.DataFrame(summaries)
    critical = np.quantile(np.max(np.abs(np.column_stack(errors)), axis=1), .95)
    result['lower'] = result.gain - critical * result.se
    result['upper'] = result.gain + critical * result.se
    if not smoke:
        assert len(result) == 144
    result.to_csv(folder / 'response_cost.csv', index=False)
    print('Endpoint contrasts', len(result), 'critical', round(critical, 5))
    print(result.groupby('reference').agg(minimum=('gain', 'min'), maximum=('gain', 'max'),
                                         min_lower=('lower', 'min')).round(6))
    uniform = result.groupby(keys[:3] + ['reference']).lower.min().unstack()
    print('Both endpoints positive', (uniform > 0).sum().to_dict())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=('smoke', 'series'))
    evaluate(parser.parse_args().phase == 'smoke')
