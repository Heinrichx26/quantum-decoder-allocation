"""Clustered simultaneous uncertainty and independent count checks for protected service."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_policy import HOME
from feedback_stats import weights


def run(smoke):
    folder = HOME / ('reservation_smoke' if smoke else 'reservation_series')
    frame = pd.concat([pd.read_csv(folder / (stem+'.csv')) for stem in ('paired','resume')],ignore_index=True)
    keys = ['collection','period','budget','acquisition','basis','repeat']
    assert not frame.duplicated(keys+['method']).any()
    assert (frame.wrong+frame.missing == frame.failures).all()
    assert frame.groupby(keys).size().eq(22).all()
    counts = frame.groupby(keys[:3]+['method'])[['requests','failures','wrong','missing']].sum()
    counts.to_csv(folder / 'counts.csv')
    missing = counts.missing.unstack()
    for method in ['resume','tick','overhead','prefix','abort','reserved']:
        np.testing.assert_array_equal(missing[method],missing.plain)
    data = frame.groupby(['collection','acquisition','period','budget','method']).failures.sum().unstack()
    size = 500 if smoke else 20000
    rows = []
    deviations = []
    for collection, group in data.groupby(level=0):
        units = group.index.get_level_values('acquisition').unique()
        blocks = 1 if smoke else 4
        draws = weights(len(units),length=blocks,trials=size,seed=42199+collection)
        assert len(units) == (2 if smoke else {1:16,2:34}[collection])
        for (period,budget), subset in group.groupby(level=['period','budget']):
            denom = counts.loc[(collection,period,budget,'resume'),'requests'] / 1000
            assert (subset.index.get_level_values('acquisition') == units).all()
            for method in ('one','conditional','expiry','expiry_one','abort','prefix','overhead','reserved','plain'):
                diff = subset[method].to_numpy()-subset.resume.to_numpy()
                change = diff.sum()/denom
                sampled = draws @ diff / denom
                se = sampled.std(ddof=1)
                deviations.append((sampled-change)/se if se > 1.e-12 else np.zeros_like(sampled))
                omit = min(diff.sum()-np.roll(diff,shift)[:blocks].sum() for shift in range(len(diff)))
                rows.append(dict(collection=collection,period=period,budget=budget,reference=method,
                                 saved=diff.sum(),gain=change,se=se,omission_min=omit))
    result = pd.DataFrame(rows)
    critical = np.quantile(np.max(np.abs(np.column_stack(deviations)),axis=1),.95)
    result['lower'] = result.gain-critical*result.se
    result['upper'] = result.gain+critical*result.se
    result.to_csv(folder / 'contrasts.csv',index=False)
    print('Family',len(result),'critical',round(critical,4))
    print(result.query('period==11 and reference in ["one","conditional","expiry","abort"]')
          .round(4).to_string(index=False))
    print(result.assign(positive=result.lower>0,negative=result.upper<0).groupby('reference')[['positive','negative']].sum().to_string())
    if not smoke:
        prior = pd.read_csv(HOME / 'branch_series' / 'summary.csv').query('slots==0')
        for row in prior.itertuples():
            point = counts.loc[(row.collection,11,row.budget,row.method)]
            assert (point.failures,point.missing)==(row.failures,row.late)
        print('All 48 periodic controls match the mandatory replay.')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['smoke','series'])
    run(parser.parse_args().phase == 'smoke')
