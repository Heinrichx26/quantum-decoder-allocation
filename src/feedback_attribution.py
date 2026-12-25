from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1] / 'results'
POINTS = np.arange(110, 801) / 10


def counts(trace, truth, stages):
    series = np.zeros((len(POINTS)+1, 2), dtype=int)
    series[0, 0] = len(truth)
    previous = np.full(len(truth), -1, dtype=int)
    for depth in range(stages):
        issued = trace[:, 5+depth] >= 0
        indices = np.searchsorted(POINTS, trace[issued, 5+depth], side='left')
        bit = trace[issued, 8+depth]
        change = (bit != truth[issued]).astype(int) - ((previous[issued] >= 0) & (previous[issued] != truth[issued]))
        np.add.at(series[:, 0], indices, -(previous[issued]<0).astype(int))
        np.add.at(series[:, 1], indices, change)
        previous[issued] = bit
    assert (previous >= 0).all()
    results = np.cumsum(series, axis=0)
    assert results[-1].tolist() == [0, (previous != truth).sum()]
    return results[:-1]


def reconstruct(stage):
    folder = ROOT / 'capacity' / stage / 'workers2'
    rows = []
    for path in sorted(folder.glob('sample*.npz')):
        with np.load(path, allow_pickle=False) as archive:
            truth, order, trace = archive['truth'], archive['order'], archive['trace']
        sample = int(path.name.split('-')[0].split('_')[1])
        def total(mode, stages):
            assert (order==mode).sum() == 2
            return sum(counts(part, truth, stages) for part in trace[order==mode])
        baseline = total(1, 2)
        regional = total(2, 3)
        withheld = total(2, 2)
        assert (withheld[:, 0] == regional[:, 0]).all()
        rows.append(pd.DataFrame(dict(sample=sample, deadline=POINTS, shots=len(truth)*2,
            prefix_miss=baseline[:,0], prefix_wrong=baseline[:,1], region_miss=regional[:,0],
            region_wrong=regional[:,1], withheld_wrong=withheld[:,1])))
    frame = pd.concat(rows).groupby(['sample','deadline'], as_index=False).sum()
    frame['direct'] = frame.withheld_wrong - frame.region_wrong
    frame['timing'] = frame.withheld_wrong + frame.region_miss - frame.prefix_wrong - frame.prefix_miss
    frame['gain'] = frame.direct - frame.timing
    assert (frame.gain == frame.prefix_wrong + frame.prefix_miss - frame.region_wrong - frame.region_miss).all()
    if stage == 'series':
        previous = pd.read_csv(folder.parent/'totals.csv').query('workers==2 and 11<=deadline<=80')
        for method in ['prefix', 'region']:
            reported = previous[previous.method==method].set_index('deadline').sort_index()
            measured = frame.groupby('deadline')[[method+'_wrong',method+'_miss']].sum()
            assert np.array_equal(measured.loc[reported.index].values, reported[['wrong','miss']].values)
    output = ROOT / 'feedback' / 'attribution'
    output.mkdir(exist_ok=True, parents=True)
    frame.to_csv(output/(stage+'.csv'), index=False)
    combined = frame.groupby('deadline').sum(numeric_only=True)
    print(stage, combined.loc[[11,22,33,46,63,80], ['direct','timing','gain']].to_string())
    print('First positive / last nonpositive:',combined.index[combined.gain>0].min(),combined.index[combined.gain<=0].max())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=['smoke','pilot','series'])
    reconstruct(parser.parse_args().stage)
