from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
HOME = RESULTS / 'feedback'
METHODS = {1: 'prefix', 2: 'queue'}
DEADLINES = (33, 63)


def hardware(stage):
    from ankaa_records import recover, acquire, h5py
    summary = pd.read_csv(acquire('fig4b_decoding_response_time.csv')).set_index('rounds')
    rows = []
    with h5py.File(acquire('fast_feedback_raw_data.h5'), 'r') as archive:
        for rounds in ([2, 9] if stage == 'smoke' else range(2, 10)):
            record = recover(archive, rounds, summary)
            full = np.rint(record['elapsed_ns'] * 10).astype(int)
            decoder = np.rint(record['decode_ns'] * 10).astype(int)
            assert (full >= decoder).all() and len(full) == 1000
            extra = (full - decoder) / 10000
            rows.append(dict(rounds=rounds, shots=len(full),
                decoder_mean=decoder.mean()/10000, response_mean=full.mean()/10000,
                overhead_min=extra.min(), overhead_mean=extra.mean(), overhead_max=extra.max(),
                decoder_late_11=(decoder > 110000).sum(), response_late_11=(full > 110000).sum()))
    data = pd.DataFrame(rows)
    assert np.isclose(data.overhead_mean.iloc[-1], 3.0340032)
    print(data.to_string(index=False))
    if stage == 'series':
        data.to_csv(HOME / 'hardware.csv', index=False)


def boundaries(times, bits, truth, deadline, audit, shared=False):
    available = (times >= 0) & (times <= deadline)
    assert np.all(available[:, 1:] <= available[:, :-1])
    correct = (bits == truth[:, None]) & available
    count = len(truth)
    result = np.zeros(count, dtype=bool)
    margin = np.full(count, np.inf)
    for depth in range(3):
        active = available[:, depth]
        if shared and depth < 2:
            active = active & (times[:, depth] != times[:, depth + 1])
        changed = active & (result != correct[:, depth])
        result[changed] = correct[changed, depth]
        margin[changed] = deadline - times[changed, depth]
    if audit:
        for bound in (0., 10., 30.504, 78., 110., deadline + 1.):
            changed = np.zeros(count, dtype=bool)
            if shared:
                corners = [np.clip(deadline - times[:, stage:stage+1] + .5, 0, bound)
                           for stage in range(3)]
            else:
                corners = product([0., bound], repeat=3)
            for offsets in corners:
                delivered = available & (times + offsets <= deadline)
                answer = np.zeros(count, dtype=bool)
                for stage in range(3):
                    answer = np.where(delivered[:, stage], correct[:, stage], answer)
                changed |= answer != result
            assert np.array_equal(changed, margin < bound)
    return result, margin


def extract(stage):
    audit = stage == 'smoke'
    source = RESULTS / 'capacity' / stage / 'workers2'
    paths = sorted(source.glob('sample*.npz'))
    assert len(paths) == (2 if audit else 32)
    rows = {False: [], True: []}
    for path in paths:
        with np.load(path, allow_pickle=False) as record:
            truth, order, traces = record['truth'], record['order'], record['trace']
        for code, method in METHODS.items():
            assert (order == code).sum() == 2
            for part in traces[order == code]:
                times, bits = part[:, 5:8], part[:, 8:11]
                assert np.allclose(times, np.round(times, 1), atol=1.e-7, rtol=0)
                ticks = np.rint(times * 10).astype(np.int64)
                for deadline in DEADLINES:
                    result, individual = boundaries(ticks, bits, truth, deadline * 10, audit)
                    final, common = boundaries(ticks, bits, truth, deadline * 10, audit, shared=True)
                    assert np.array_equal(final, result) and (individual <= common).all()
                    for shared, margin in [(False, individual), (True, common)]:
                        for correct in (0, 1):
                            values, counts = np.unique(margin[result == correct] / 10, return_counts=True)
                            rows[shared].append(pd.DataFrame(dict(deadline=deadline, method=method,
                                correct=correct, margin=values, count=counts)))
    keys = ['deadline', 'method', 'correct', 'margin']
    return {shared: pd.concat(parts).groupby(keys, as_index=False)['count'].sum()
            for shared, parts in rows.items()}


def envelope(histograms, deadline, bound):
    records = histograms[histograms.deadline == deadline]
    correct = records[records.correct == 1].groupby('method')['count'].sum()
    initial = correct.queue - correct.prefix
    drop = (records.method == 'queue') == (records.correct == 1)

    def possible(part):
        ordered = part.sort_values('margin')
        counts = np.r_[0, ordered['count'].cumsum().to_numpy()]
        return counts[np.searchsorted(ordered.margin.to_numpy(), bound, side='left')]

    return initial - possible(records[drop]), initial + possible(records[~drop])


def summarize(histograms, stage):
    reference = pd.read_csv(RESULTS / 'capacity' / stage / 'totals.csv').query('workers == 2')
    rows = []
    for deadline in DEADLINES:
        selected = reference[reference.deadline == deadline].set_index('method')
        for method, key in [('prefix', 'prefix'), ('queue', 'region')]:
            sample = histograms[(histograms.method == method) & (histograms.deadline == deadline)]
            assert sample['count'].sum() == selected.loc[key, 'shots']
            assert sample[sample.correct == 0]['count'].sum() == selected.loc[key, 'failed']
        margins = histograms.loc[histograms.deadline == deadline, 'margin']
        events = np.unique(margins[np.isfinite(margins)].to_numpy())
        lower, upper = envelope(histograms, deadline, np.nextafter(events, np.inf))
        nominal = selected.loc['prefix', 'failed'] - selected.loc['region', 'failed']
        critical = events[(lower <= 0) & (upper >= 0)][0] if nominal else 0
        bounds = np.unique([0., 3.0504, 11., critical])
        lower, upper = envelope(histograms, deadline, bounds)
        assert lower[0] == upper[0] == nominal
        for delay, low, high in zip(bounds, lower, upper):
            rows.append(dict(deadline=deadline, delay=delay, lower=low, upper=high, radius=critical))
    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False))
    return frame


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=['smoke', 'series', 'verify'])
    phase = parser.parse_args().stage
    if phase != 'verify':
        hardware(phase)
        distributions = extract(phase)
    for shared, prefix in [(False, ''), (True, 'shared_')]:
        print('Common delay per request' if shared else 'Separate delay per publication')
        source = HOME / f'{prefix}margins.csv'
        output = HOME / f'{prefix}robustness.csv'
        if phase == 'verify':
            summary = pd.read_csv(source, float_precision='round_trip')
            computed = summarize(summary, 'series')
            pd.testing.assert_frame_equal(computed, pd.read_csv(output), check_exact=True)
        else:
            computed = summarize(distributions[shared], phase)
            if phase == 'series':
                distributions[shared].to_csv(source, index=False)
                computed.to_csv(output, index=False)
