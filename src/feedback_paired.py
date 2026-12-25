from argparse import ArgumentParser
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

from feedback_release import HOME, PERIOD, policies
from feedback_stats import weights


SOURCE = Path(__file__).parent
DEADLINE = 11
METHODS = ['self', 'fixed', 'one', 'phase']


def timed(phase, folder):
    from feedback_walk_run import inputs
    from series_data import cases
    from feedback_other import groups
    from feedback_run import DISPATCH, replay, summary
    binary = SOURCE / 'vendor' / 'feedback_paired.dll'
    driver = ctypes.CDLL(str(binary)).paired
    driver.argtypes = DISPATCH.argtypes
    start, count = (500, 500) if phase == 'smoke' else (35000, 5000)
    jobs = [(1, name) for name in cases(phase)] + [(2, name) for name in groups(phase)]
    np.random.default_rng(46117).shuffle(jobs)
    base, table = policies(DEADLINE)
    paths = [Path(__file__), SOURCE / 'feedback_paired.cpp', SOURCE / 'feedback_release.py',
             SOURCE / 'feedback.cpp', SOURCE / 'ticket.h', binary]
    protocol = dict(deadline=DEADLINE, period=PERIOD, workers=2, offsets=[0, 11],
                    start=start, count=count, jobs=jobs, seed=46117, methods=METHODS,
                    hashes={path.name: sha256(path.read_bytes()).hexdigest() for path in paths})
    (folder / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    results = []
    for number, (collection, group) in enumerate(jobs, 1):
        batch = inputs(collection, group, start, count)
        shape, arrays, owners, raw, truth, samples = batch
        assert len(truth) == count and raw.shape[0] == count + 64
        bits = replay(batch, [5])[0, :, 12:15]
        assert (bits >= 0).all()
        random = np.random.default_rng(46117 + collection + zlib.crc32(group.encode()))
        for offset in random.permutation([0, 11]):
            lookup = np.stack([table[[offset, PERIOD - offset, PERIOD]] if name == 'phase'
                               else base[name][[0, 0, 1]] for name in METHODS])
            lookup = np.ascontiguousarray(lookup, dtype=np.uint8)
            assert lookup.shape == (len(METHODS), 3, 12, DEADLINE + 1)
            assert np.array_equal(lookup[2], lookup[3]) == (offset == 11)
            first = random.permutation(len(METHODS))
            order = np.ascontiguousarray(np.r_[first, first[::-1]], dtype=np.int32)
            trace = np.full((len(order), count, 16), -1., np.float64)
            status = driver(*shape, count, raw.shape[1], 2, len(order), float(offset), DEADLINE,
                            *[item.ctypes.data for item in [*arrays, raw, order, lookup, trace]])
            if status:
                raise RuntimeError(status)
            index = np.arange(count)
            release = PERIOD * (index // 2) + offset * (index % 2)
            for position, (method, part) in enumerate(zip(order, trace, strict=True)):
                receipt = part[:, 9:12]
                sent, answers = part[:, 5:8], part[:, 12:15]
                assert np.array_equal(receipt >= 0, answers >= 0)
                receipt[:] = np.where(receipt >= 0, receipt - release[:, None], -1.)
                assert np.all((answers < 0) | (answers == bits))
                assert np.array_equal(answers >= 0, sent >= 0) and (receipt >= sent).all()
                assert ((receipt[:, 1:] < 0) | (np.diff(receipt, axis=1) >= 0)).all()
                assert np.array_equal(part[:, 0] >= DEADLINE, answers[:, 0] < 0)
                assert (part[:, 0] >= 0).all() and (part[:, 1] >= sent.max(axis=1)).all()
                for slot in range(2):
                    owned = np.flatnonzero(part[:, 2] == slot)
                    assert np.all(np.diff(release[owned]) + part[owned[1:], 0] + 1.e-5 >= part[owned[:-1], 1])
                counts = summary(part, truth, DEADLINE)
                results.append(dict(collection=collection, group=group, unit=group.split('/')[0],
                                    offset=offset, method=METHODS[method], position=position,
                                    repeat=position // len(first), **counts))
        if number % 20 == 0 or number == len(jobs):
            print('Completed', number, 'of', len(jobs), flush=True)
    pd.DataFrame(results).to_csv(folder / 'outcomes.csv', index=False)


def analyze(phase, folder):
    data = pd.read_csv(folder / 'outcomes.csv')
    protocol = json.loads((folder / 'protocol.json').read_text())
    assert set(map(tuple, protocol['jobs'])) == set(zip(data.collection, data.group))
    assert not data.duplicated(['collection', 'group', 'offset', 'method', 'repeat']).any()
    assert (data.wrong + data.miss == data.failed).all() and data.shots.eq(protocol['count']).all()
    for _, batch in data.groupby(['collection', 'group', 'offset']):
        entries = batch.sort_values('position').method.tolist()
        assert len(entries) == 8 and set(entries) == set(METHODS) and entries == entries[::-1]
    rows = []
    for collection, block in data.groupby('collection'):
        grouped = block.groupby(['unit', 'offset', 'method'])[['shots', 'wrong', 'miss', 'failed']].sum()
        values = grouped.unstack(['offset', 'method'])
        assert values.shots.nunique().eq(1).all() and values.shots.iloc[0].nunique() == 1
        shots = values.shots.iloc[:, 0].sum()
        draws = weights(len(values), trials=100 if phase == 'smoke' else 20000)
        for control in ('self', 'fixed', 'one'):
            difference = {}
            for offset in (0, 11):
                gain = values.failed[offset][control] - values.failed[offset].phase
                wrong = (values.wrong[offset][control] - values.wrong[offset].phase).sum()
                difference[offset] = gain
                lower, upper = np.quantile(draws @ gain, [.025, .975])
                rows.append(dict(collection=collection, control=control, offset=offset, shots=shots,
                                 saved=gain.sum(), wrong_saved=wrong, misses_saved=gain.sum()-wrong,
                                 low=lower, high=upper))
            interaction = difference[0] - difference[11]
            lower, upper = np.quantile(draws @ interaction, [.025, .975])
            rows.append(dict(collection=collection, control=control, offset='difference', shots=shots,
                             saved=interaction.sum(), low=lower, high=upper))
    result = pd.DataFrame(rows)
    result.to_csv(folder / 'contrasts.csv', index=False)
    print(result.round(2).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable validation assertions')
    target = HOME / ('paired_' + args.phase)
    target.mkdir(exist_ok=True, parents=True)
    if not args.offline:
        timed(args.phase, target)
    analyze(args.phase, target)
