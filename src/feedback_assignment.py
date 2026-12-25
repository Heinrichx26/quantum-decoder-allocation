from argparse import ArgumentParser
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

from feedback_policy import HOME
from feedback_stats import weights


NAMES = {20: 'shared_guard', 21: 'shared_fixed', 22: 'shared_blind', 24: 'cyclic_guard', 25: 'cyclic_fixed'}
BUDGETS = (11, 22, 63)


def collect(phase):
    import feedback_run as native
    from feedback_dispatch import rules
    from feedback_other import groups, location, other, prepare
    source = Path(__file__).parent
    binary = source / 'vendor' / 'assignment.dll'
    engine = ctypes.CDLL(str(binary)).feedback
    engine.argtypes = native.DISPATCH.argtypes
    native.DISPATCH = engine
    directory = HOME / ('assignment_' + phase)
    directory.mkdir(parents=True, exist_ok=True)
    inputs = [(1, group) for group in native.cases(phase)] + [(2, group) for group in groups(phase)]
    np.random.default_rng(203051).shuffle(inputs)
    calibration = HOME / 'calibrate' / 'observations.npz'
    limits = HOME / 'fit_series' / 'limits.json'
    settings = {}
    for budget in BUDGETS:
        options = rules(budget, json.loads(limits.read_text()))
        settings[budget] = np.stack([options[key] for key in ('guard', 'fixed', 'blind', 'guard', 'guard', 'fixed')])
        assert np.array_equal(settings[budget][0, 1], settings[budget][2, 0])
        assert np.array_equal(settings[budget][1, 1], settings[budget][5, 0])
        assert settings[budget].flags.c_contiguous and settings[budget].dtype == np.uint8
    paths = [Path(__file__), source / 'feedback.cpp', source / 'feedback_dispatch.py', source / 'feedback_run.py',
             source / 'feedback_policy.py', source / 'build.py', binary, calibration, limits]
    protocol = dict(groups=inputs, methods=NAMES, workers=2, period=11, budgets=BUDGETS,
                    ranges=[[64, 2064], [5000, 6000]] if phase == 'smoke' else [[0, 10000], [5000, 10000]],
                    hashes={item.name: sha256(item.read_bytes()).hexdigest() for item in paths})
    (directory / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf8')
    records = []
    for count, (collection, group) in enumerate(inputs, 1):
        if collection == 1:
            batch = native.inputs(group, phase)
        else:
            warm = 'sample_00/' + group.split('/', 1)[1]
            index = np.arange(*protocol['ranges'][1])
            with np.load(location(warm)) as base, np.load(other(group)) as held:
                shape, arrays, owners = prepare(base)
                raw = np.ascontiguousarray(np.vstack((base['detection_events'][:64], held['detection_events'][index])))
                batch = shape, arrays, owners, raw, held['truth'][index], index
        assert np.array_equal(batch[-1], np.arange(*protocol['ranges'][collection - 1]))
        full = native.replay(batch, [5])[0, :, 12:15]
        assert (full >= 0).all()
        random = np.random.default_rng(738001 + collection + zlib.crc32(group.encode()))
        same_worker = np.arange(len(full)) % 2
        for budget in random.permutation(BUDGETS):
            first = random.permutation(list(NAMES))
            order = np.r_[first, first[::-1]]
            traces = native.replay(batch, order, int(budget), 11, 2, settings[budget])
            for position, (mode, part) in enumerate(zip(order, traces)):
                bits = part[:, 12:15]
                assert ((bits < 0) | (bits == full)).all()
                deviation = int(np.count_nonzero(part[:, 2] != same_worker))
                if mode in (24, 25):
                    assert deviation == 0
                result = native.summary(part, batch[4], budget)
                records.append(dict(collection=collection, group=group, budget=budget, method=NAMES[mode],
                                    repeat=position // len(first), position=position, deviation=deviation, **result))
        if count % 10 == 0 or count == len(inputs):
            pd.DataFrame(records).to_csv(directory / 'outcomes.csv', index=False)
            print('Collected', count, 'of', len(inputs), flush=True)


def summarize(phase):
    directory = HOME / ('assignment_' + phase)
    frame = pd.read_csv(directory / 'outcomes.csv')
    protocol = json.loads((directory / 'protocol.json').read_text())
    assert set(zip(frame.collection, frame.group)) == set(map(tuple, protocol['groups']))
    assert set(frame.method) == set(NAMES.values()) and set(frame.budget) == set(BUDGETS)
    assert (frame.failed == frame.miss + frame.wrong).all()
    assert frame[frame.method.str.startswith('cyclic')].deviation.eq(0).all()
    assert frame[frame.method.str.startswith('shared')].deviation.sum() > 0
    assert len(frame) == len(protocol['groups']) * len(BUDGETS) * len(NAMES) * 2
    keys = ['collection', 'group', 'budget', 'method']
    assert not frame.duplicated(keys + ['repeat']).any() and frame.groupby(keys).position.sum().eq(9).all()
    frame['acquisition'] = frame.group.str.split('/').str[0]
    pairs = [('cyclic_fixed', 'shared_fixed'), ('cyclic_guard', 'shared_guard'),
             ('cyclic_fixed', 'cyclic_guard'), ('shared_fixed', 'shared_guard'), ('shared_blind', 'shared_guard'),
             ('cyclic_guard', 'shared_blind')]
    records = []
    trials = 20000 if phase == 'series' else 200
    smallest = np.full(trials + 1, np.inf)
    for (collection, budget), part in frame.groupby(['collection', 'budget']):
        data = part.groupby(['acquisition', 'method'])[['failed', 'shots', 'miss', 'wrong', 'busy_us']].sum().unstack()
        assert data.shots.nunique(axis=1).eq(1).all()
        if phase == 'series':
            assert len(data) == (16 if collection == 1 else 34)
            assert data.shots.iloc[:, 0].sum() == (640000 if collection == 1 else 680000)
        design = weights(len(data), trials=trials, seed=83405 + collection - 1)
        differences = []
        for baseline, policy in pairs:
            gain = data.failed[baseline] - data.failed[policy]
            replicate = design @ gain.to_numpy()
            differences.append(np.r_[gain.sum(), replicate])
            low, high = np.quantile(replicate, [.025, .975])
            size = data.shots[baseline].sum()
            records.append(dict(collection=collection, budget=budget, baseline=baseline, policy=policy,
                                shots=size, reference=data.failed[baseline].sum(), actual=data.failed[policy].sum(),
                                net=gain.sum(), low=low, high=high, wins=(gain > 0).sum(),
                                wrong=(data.wrong[baseline] - data.wrong[policy]).sum(),
                                missing=(data.miss[baseline] - data.miss[policy]).sum(),
                                saved_us=(data.busy_us[baseline] - data.busy_us[policy]).sum() / size))
        pool = np.minimum(*differences[:2])
        switch = np.maximum(abs(differences[2]), abs(differences[3]))
        smallest = np.minimum(smallest, 1000 * (pool - switch) / size)
    report = pd.DataFrame(records)
    assert (report.net == report.missing + report.wrong).all()
    print(report[['collection', 'budget', 'baseline', 'policy', 'net', 'low', 'high']].round().to_string(index=False))
    print('Minimum difference per 1,000:', smallest[0], np.quantile(smallest[1:], [.025, .975]))
    report.to_csv(directory / 'comparisons.csv', index=False)
    pd.DataFrame({'minimum_per_1000': smallest}).to_csv(directory / 'minimum.csv', index=False)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    parser.add_argument('--collect', action='store_true')
    options = parser.parse_args()
    if options.collect:
        collect(options.phase)
    summarize(options.phase)
