from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_stats import HOME, weights


def compare(phase):
    folder = HOME / ('link_' + phase)
    rows = pd.read_csv(folder / 'sensitivity_pairs.csv').query('experiment == "guard"')
    columns = ['position', 'repeat']
    records = []
    for collection, group in rows.groupby('collection'):
        baseline = group[group.allowance == group.allowance.min()].set_index(columns).sort_index()
        assert baseline.changed_coverage.eq(0).all()
        wrong = baseline.wrong + baseline.saved
        missed = baseline.miss
        totals = []
        for allowance, sample in group.groupby('allowance'):
            sample = sample.set_index(columns).sort_index()
            assert sample.index.is_unique and sample.index.equals(baseline.index)
            assert sample.requests.equals(baseline.requests) and sample.miss.ge(missed).all()
            fewer_wrong, extra_missing = wrong - sample.wrong, sample.miss - missed
            net = (fewer_wrong - extra_missing).groupby(level='position').sum()
            if allowance == group.allowance.min():
                assert net.sum() == baseline.saved.sum()
            totals.append(net)
            records.append(dict(collection=collection, allowance=allowance, requests=sample.requests.sum(),
                                immediate=(wrong + missed).sum(), slots=(sample.wrong+sample.miss).sum(),
                                wrong_saved=fewer_wrong.sum(), extra_miss=extra_missing.sum(), net=net.sum()))
        matrix = pd.concat(totals, axis=1).to_numpy()
        draws = weights(len(matrix), length=2, trials=100 if phase=='smoke' else 20000, seed=87001+collection)
        resampled = draws @ matrix
        radius = np.quantile(np.abs(resampled - matrix.sum(axis=0)).max(axis=1), .95)
        for record, samples in zip(records[-len(totals):], resampled.T):
            assert record['net'] == record['immediate'] - record['slots']
            record['lower'], record['upper'] = np.quantile(samples,[.025,.975])
            record['joint_lower'] = record['net'] - radius
            record['joint_upper'] = record['net'] + radius
    output = pd.DataFrame(records)
    assert len(output)==10
    output.to_csv(folder / 'fixed_reference.csv', index=False)
    print(output.to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke','series'])
    if not __debug__:
        raise RuntimeError('Enable assertions')
    compare(parser.parse_args().phase)
