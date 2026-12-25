"""Bounds on controller failures when only optional packet replacements can stall."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from feedback_link import HOME, SCALE, serve
from feedback_spacing import LIMIT, archive, pairs
from feedback_stats import weights


SERVICE = 2 * SCALE
DELAYS = (0, 0.05, 0.10, 0.25, 0.50, 1.0, 1.5, 2.0)


def opportunities(data):
    times, bits, truth = data[:, :, :2], data[:, :, 2:4], data[:, :, 4]
    log = np.full_like(times, -1)
    baseline, packets = serve(times, bits, SERVICE, 5, LIMIT, log)[:2]
    last = log.max(axis=2)
    mapped = LIMIT - (LIMIT - last) // SERVICE * SERVICE
    ready = times[:, :, 1]
    possible = (last >= 0) & (log[:, :, 1] < 0) & (ready >= 0) & (ready <= mapped)
    changed = possible & (baseline != bits[:, :, 1])
    assert np.all(ready[changed] > last[changed])
    assert np.array_equal(last < 0, baseline < 0)
    assert packets == (log >= 0).sum()
    room = mapped - ready
    correct = baseline == truth
    return baseline, log, room, changed & ~correct, changed & correct


def bounds(data, delay_ticks):
    baseline, log, room, repairs, reversals = opportunities(data)
    certain_repairs = int(np.count_nonzero(repairs & (room >= delay_ticks)))
    certain_reversals = int(np.count_nonzero(reversals & (room >= delay_ticks)))
    total_repairs = int(repairs.sum())
    total_reversals = int(reversals.sum())
    return dict(requests=baseline.size, missing=int((baseline < 0).sum()),
                packets=int((log >= 0).sum()), original=int((baseline != data[:, :, 4]).sum()),
                repairs=total_repairs, reversals=total_reversals, guaranteed_repairs=certain_repairs,
                unavoidable_reversals=certain_reversals, worst=certain_repairs - total_reversals,
                guarded=certain_repairs - certain_reversals, best=total_repairs - certain_reversals)


def validate_small():
    # Exhaustively replay both endpoints of every request's replacement delay.
    rng = np.random.default_rng(14363)
    data = np.empty((128, 4, 5), dtype=np.int64)
    data[:, :, 0] = rng.integers(0, 90, size=(128, 4)) * (SCALE // 10)
    data[:, :, 1] = data[:, :, 0] + rng.integers(0, 30, size=(128, 4)) * (SCALE // 10)
    data[:, :, 2:] = rng.integers(0, 2, size=(128, 4, 3))
    data[::3, 2, [1, 3]] = -1
    data[::5, 3, :4] = -1
    data[0, 0, :2] = [0, LIMIT - 3 * SERVICE - SCALE // 4]
    data[0, 0, 2:] = [0, 1, 1]
    for delay in DELAYS:
        ticks = round(delay * SCALE)
        summary = bounds(data, ticks)
        worst = best = guarded = 0
        for frame in data:
            log = np.full((1, 4, 2), -1, dtype=np.int64)
            baseline = serve(frame[None, :, :2], frame[None, :, 2:4], SERVICE, 5, LIMIT, log)[0][0]
            values = []
            for lags in product((0, ticks), repeat=4):
                actual = np.full(4, -1, dtype=int)
                for request, stage in zip(*np.where(log[0] >= 0)):
                    virtual = int(log[0, request, stage])
                    start = LIMIT
                    while start - SERVICE >= virtual:
                        start -= SERVICE
                    arrival = frame[request, 1]
                    if stage == 0 and arrival >= 0 and arrival + lags[request] <= start:
                        stage = 1
                    actual[request] = frame[request, stage + 2]
                assert np.array_equal(actual < 0, baseline < 0)
                values.append(int((actual == frame[:, 4]).sum() - (baseline == frame[:, 4]).sum()))
            worst += min(values)
            best += max(values)
            guarded += values[-1]
        assert (worst, guarded, best) == (summary['worst'], summary['guarded'], summary['best'])
    print('All 16 delay patterns agree for 128 batches at each of eight bounds.')


def evaluate(phase):
    smoke = phase == 'smoke'
    if smoke:
        validate_small()
    trials = 100 if smoke else 20000
    rows = []
    fingerprints = {}
    for window, folder in enumerate(('link', 'link_confirm'), 1):
        protocol, traces = archive(folder, phase)
        fingerprints[folder] = protocol['trace_hash']
        methods = ['weighted'] if window == 1 else list(protocol['methods'].values())
        for collection in (1, 2):
            for method in methods:
                prefix = '' if window == 1 else method + '_'
                for pair, order, data in pairs(protocol, traces, collection, prefix):
                    for delay in DELAYS:
                        row = bounds(data, round(delay * SCALE))
                        assert row['worst'] <= row['guarded'] <= row['best']
                        rows.append(dict(window=window, collection=collection, method=method, pair=pair,
                                         repeat=order, delay=delay, **row))
    frame = pd.DataFrame(rows)
    keys = ['window', 'collection', 'method']
    assert not frame.duplicated(keys + ['pair', 'repeat', 'delay']).any()
    measures = list(row)
    totals = frame.groupby(keys + ['delay'])[measures].sum().reset_index()
    assert totals.groupby(keys)[['requests','packets','missing','original']].nunique().eq(1).all().all()
    control = pd.read_csv(HOME / ('link_confirm_' + phase) / 'alignment.csv').query('service == 2').copy()
    control['window'] = control['confirm'].astype(int) + 1
    check = totals.query('delay == 0').merge(control, on=keys, validate='one_to_one', suffixes=('', '_ref'))
    assert len(check) == len(control)
    assert (check.worst == check.original_ref - check.aligned).all()
    for col in ['requests', 'original', 'packets', 'missing']:
        assert check[col].equals(check[col + '_ref'])
    uncertainty = []
    for (window, collection), block in frame.groupby(['window', 'collection']):
        by_pair = block.pivot_table(index='pair', columns=['method','delay'], values='worst', aggfunc='sum')
        assert by_pair.notna().all().all()
        draws = weights(len(by_pair), length=2, trials=trials, seed=86110 + 10 * window + collection)
        estimates = by_pair.sum().to_numpy()
        sampled = draws @ by_pair.to_numpy()
        radius = np.quantile(np.abs(sampled - estimates).max(axis=1), .95)
        for column, (method, delay) in enumerate(by_pair.columns):
            lower, upper = np.quantile(sampled[:, column], [.025, .975])
            uncertainty.append(dict(window=window, collection=collection, method=method, delay=delay,
                                    lower=lower, upper=upper, joint_lower=estimates[column] - radius,
                                    joint_upper=estimates[column] + radius))
    result = totals.merge(pd.DataFrame(uncertainty), on=keys + ['delay'], validate='one_to_one')
    target = HOME / ('replacement_' + phase)
    target.mkdir(exist_ok=True)
    frame.to_csv(target / 'pairs.csv', index=False)
    result.to_csv(target / 'summary.csv', index=False)
    metadata = dict(traces=fingerprints, service=SERVICE / SCALE, latest_start=LIMIT / SCALE,
                    delays=DELAYS, repetitions=trials, pairs_per_block=2,
                    scope='simultaneous over all methods and delays in each window and collection',
                    analysis=sha256(Path(__file__).read_bytes()).hexdigest())
    (target / 'protocol.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
    selected = result.query('window == 1 or delay == 0.25')
    print(selected[['window','collection','method','delay','worst','guarded','best','lower','upper','joint_lower']].round(2).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    if not __debug__:
        raise RuntimeError('Enable validation assertions')
    evaluate(parser.parse_args().phase)
