from argparse import ArgumentParser
from hashlib import sha256
import json
from itertools import product

import numpy as np
import pandas as pd

from feedback_link import DEADLINE, HOME, SCALE, weights
from feedback_stagger import GUARDED, LIMIT, SERVICE, stagger


METHODS = ('single', 'weighted', 'compiled', 'direct', 'eight')


def batches(folder, collection, method, confirm):
    metadata = json.loads((folder / 'protocol.json').read_text(encoding='utf-8'))
    assert sha256((folder / 'streams.npz').read_bytes()).hexdigest() == metadata['trace_hash']
    units = sorted({name.split('/')[0] for group, name in metadata['jobs'] if group == collection})
    prefix = method + '_' if confirm else ''
    with np.load(folder / 'streams.npz') as archive:
        for offset in range(0, len(units), 2):
            for repeat in (0, 1):
                streams = [archive[f'{prefix}{collection}_{unit}_{basis}_{repeat}']
                           for unit in units[offset:offset + 2] for basis in ('X', 'Z')]
                data = np.stack(streams, axis=1)
                assert data.shape == (metadata['count'], 4, 5)
                yield offset // 2, repeat, data


def latest(data, limit):
    times, bits = data[:, :, :2], data[:, :, 2:4]
    ready = (times >= 0) & (times <= limit)
    assert not (ready[:, :, 1] & ~ready[:, :, 0]).any()
    return np.where(ready[:, :, 1], bits[:, :, 1], np.where(ready[:, :, 0], bits[:, :, 0], -1))


def calendar(data, service, guard=0):
    period, streams = data.shape[:2]
    phases = np.arange(streams, dtype=np.int64) * DEADLINE // streams
    origin = np.arange(period, dtype=np.int64)[:, None] * DEADLINE + phases
    starts = origin + LIMIT - guard
    assert guard >= 0 and service <= GUARDED and np.all(starts >= origin)
    assert (np.diff(starts.ravel()) >= service).all()
    assert starts[0, 0] + period * DEADLINE - starts[-1, -1] >= service
    assert (starts + GUARDED <= origin + DEADLINE).all()
    delivered = np.full((period, streams), -1, dtype=np.int64)
    for version in (0, 1):
        ages = data[:, :, version]
        mask = (ages >= 0) & (origin + ages <= starts)
        delivered[mask] = data[:, :, version + 2][mask]
    assert np.array_equal(delivered, latest(data, LIMIT - guard))
    return delivered


def check():
    for separation, packet in product(range(1, 5), range(1, 6)):
        choices = range(5)
        for ready in product(choices, repeat=2):
            final = (4, 4 + separation)
            arrivals = (ready[0], ready[1] + separation)
            possible = any(first + packet <= second or second + packet <= first
                           for first in range(arrivals[0], final[0] + 1)
                           for second in range(arrivals[1], final[1] + 1))
            if separation >= packet:
                assert possible
            if ready == (4, 4):
                assert possible == (separation >= packet)


def simultaneous(frame, trials):
    frame = frame.copy()
    frame['fallback'] = frame.fewer_wrong + 0.5 * frame.fewer_miss
    records = []
    for length in (1, 2, 4):
        samples, estimates = [], []
        for collection, group in frame.groupby('collection'):
            columns = ['method', 'guard', 'window']
            denominators = group.groupby(columns).requests.sum()
            assert denominators.nunique() == 1
            by_pair = group.pivot_table(index='pair', columns=columns, values=['net', 'fallback'], aggfunc='sum')
            assert by_pair.notna().all().all()
            matrix = by_pair.to_numpy()
            scale = 1000 / denominators.iloc[0]
            draws = weights(len(matrix), length=length, trials=trials, seed=172901 + collection)
            estimates.extend(matrix.sum(axis=0) * scale)
            samples.append((draws @ matrix) * scale)
        assert len(estimates) == 96
        radius = np.quantile(np.abs(np.column_stack(samples) - np.asarray(estimates)).max(axis=1), .95)
        records.append(dict(length=length, draws=trials, contrasts=len(estimates), minimum=min(estimates),
                            radius=radius, lower=min(estimates) - radius))
    return pd.DataFrame(records)


def analyze(phase):
    check()
    folder = HOME / ('link_' + phase)
    confirmation = HOME / ('link_confirm_' + phase)
    saved = pd.read_csv(folder / 'stagger_pairs.csv')
    rows = []
    for window, inputs, methods in [('primary', folder, ('weighted',)), ('later', confirmation, METHODS)]:
        for collection, method in product((1, 2), methods):
            for pair, repeat, data in batches(inputs, collection, method, window == 'later'):
                truth = data[:, :, 4]
                now = stagger(data, 3 * DEADLINE // 4)
                if window == 'primary':
                    reference = saved[(saved.collection == collection) & (saved.pair == pair)
                                      & (saved.repeat == repeat) & (saved.step == 2.75)].iloc[0]
                    assert all(reference[key] == now[key] for key in ('original', 'miss', 'packets'))
                delivered = calendar(data, SERVICE)
                assert np.array_equal(delivered, calendar(data, DEADLINE // 4))
                assert (delivered < 0).sum() <= now['miss']
                for extra in (0, SCALE // 10, SCALE // 4, SCALE // 2):
                    scheduled = calendar(data, SERVICE, extra)
                    missing = int((scheduled < 0).sum())
                    failed = int((scheduled != truth).sum())
                    rows.append(dict(window=window, collection=collection, method=method, pair=pair,
                                     repeat=repeat, guard=extra / SCALE, requests=truth.size,
                                     original=now['original'], original_miss=now['miss'], original_packets=now['packets'],
                                     failed=failed, miss=missing, packets=truth.size - missing,
                                     fewer_miss=now['miss'] - missing, fewer_wrong=now['original'] - now['miss'] - failed + missing,
                                     net=now['original'] - failed))
    frame = pd.DataFrame(rows)
    assert (frame.fewer_miss + frame.fewer_wrong == frame.net).all()
    keys = ['window', 'collection', 'method', 'guard']
    summaries = []
    for index, group in frame.groupby(keys):
        totals = group.drop(columns=keys + ['pair', 'repeat']).sum()
        pairs = group.groupby('pair').net.sum().to_numpy()
        samples = weights(len(pairs), length=2, trials=100 if phase == 'smoke' else 20000,
                          seed=172901 + index[1]) @ pairs * 1000 / totals.requests
        bounds = np.quantile(samples, [.025, .975])
        summaries.append(dict(**dict(zip(keys, index)), **totals.to_dict(), gain=1000 * totals.net / totals.requests,
                              lower=bounds[0], upper=bounds[1], positive_pairs=(pairs > 0).sum(), pairs=len(pairs)))
    summary = pd.DataFrame(summaries)
    reference = pd.read_csv(folder / 'summary.csv').query('streams == 4 and service == 0 and rule == "slots"')
    followup = pd.read_csv(confirmation / 'summary.csv').query('service == 0')
    for row in summary[summary.guard == 0].itertuples():
        if row.window == 'primary':
            base = reference[reference.collection == row.collection].iloc[0]
            assert row.failed == base.failed and row.miss == base.miss
        else:
            base = followup[(followup.collection == row.collection) & (followup.method == row.method)].iloc[0]
            assert row.failed == base.slots and row.miss == base.miss
    bands = simultaneous(frame, 100 if phase == 'smoke' else 20000)
    print(bands.round(6).to_string(index=False))
    bands.to_csv(folder / 'calendar_bands.csv', index=False)
    frame.to_csv(folder / 'calendar_pairs.csv', index=False)
    summary.to_csv(folder / 'calendar.csv', index=False)
    print(summary[(summary.guard == 0) | (summary.window == 'primary')].round(4).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    if not __debug__:
        raise RuntimeError('Enable assertions')
    analyze(parser.parse_args().phase)
