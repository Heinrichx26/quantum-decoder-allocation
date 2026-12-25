from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import zlib

import numpy as np
import pandas as pd

from feedback_policy import HOME, compile_policy, profile, solve
from feedback_stats import weights


POLICIES = {1: 'prefix', 2: 'queue', 20: 'guard', 21: 'self', 22: 'fixed', 24: 'lookahead', 25: 'one'}
BUDGETS = (11, 22, 63)


def collect(phase):
    from feedback_other import groups, location, other, prepare
    from feedback_run import BINARY, replay, summary
    smoke = phase == 'smoke'
    directory = HOME / ('holdout_' + phase)
    directory.mkdir(exist_ok=True, parents=True)
    sample = np.arange(5000, 6000 if smoke else 10000)
    training = HOME / 'calibrate' / 'observations.npz'
    fit = HOME / 'fit_series' / 'limits.json'
    limits = json.loads(fit.read_text())
    designs = {}
    with np.load(training) as data:
        model = profile(data['observations'])
    for budget in BUDGETS:
        tables = compile_policy(training, budget, 11, 2)[0].copy()
        tables[4] = tables[0]
        for slot in range(2):
            tables[0, slot, :4, (slot + 2) * 11:] = 0
            tables[0, slot, 4:, (slot + 1) * 11:] = 0
        fixed = np.asarray(limits[f'2:{budget}']['fixed'])
        tables[2] = np.arange(budget + 1)[None, :] < fixed[:, None]
        for mode, horizon in [(21, 1), (25, 2), (24, 8)]:
            assert np.array_equal(tables[mode - 20], solve(model, budget, 11, 2, horizon)[0])
        assert np.array_equal(tables[2].sum(axis=2), np.tile(fixed, (2, 1)))
        assert (tables[0] <= tables[4]).all() and all(tables[mode - 20].any() for mode in POLICIES if mode >= 20)
        designs[budget] = np.ascontiguousarray(tables)
    jobs = groups(phase)
    np.random.default_rng(769417).shuffle(jobs)
    paths = [Path(__file__), Path(__file__).with_name('feedback_policy.py'),
             Path(__file__).with_name('feedback_run.py'), BINARY, training, fit]
    protocol = dict(first=int(sample[0]), last=int(sample[-1]), methods=POLICIES, budgets=BUDGETS,
                    workers=2, period=11, samples=jobs, prior='set 1 sample 00', source='10.5281/zenodo.13273331',
                    hashes={path.name:sha256(path.read_bytes()).hexdigest() for path in paths})
    (directory / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf8')
    rows = []
    for counter, group in enumerate(jobs):
        warm = 'sample_00/' + group.split('/', 1)[1]
        with np.load(location(warm)) as base, np.load(other(group)) as test:
            size, arrays, owners = prepare(base)
            raw = np.ascontiguousarray(np.vstack([base['detection_events'][:64], test['detection_events'][sample]]))
            truth = test['truth'][sample]
        batch = (size, arrays, owners, raw, truth, sample)
        full = replay(batch, [5, 5])
        assert (full[:, :, 12:15] >= 0).all() and np.array_equal(full[0, :, 12:15], full[1, :, 12:15])
        ends = np.minimum(full[:, :, [9, 10, 1]], full[:, :, [1]]) - full[:, :, [0]]
        end = np.rint(ends * 10).astype(np.int32)
        assert (end >= 0).all() and (np.diff(end, axis=2) >= 0).all()
        errors = full[0, :, 12:15] != truth[:, None]
        classes = np.searchsorted([12, 18, 24], np.unpackbits(raw[64:], axis=1).sum(axis=1), side='right').astype(np.uint8)
        np.savez_compressed(directory / (group.replace('/', '-') + '.npz'), end=end, errors=errors, classes=classes)
        random = np.random.default_rng(93220 + zlib.crc32(group.encode()))
        for budget in random.permutation(BUDGETS):
            first = random.permutation(list(POLICIES))
            order = np.r_[first, first[::-1]]
            traces = replay(batch, order, int(budget), 11, 2, designs[budget])
            for position, (mode, part) in enumerate(zip(order, traces)):
                bits = part[:, 12:15]
                assert ((bits < 0) | (bits == full[0, :, 12:15])).all()
                score = summary(part, truth, budget)
                assert score['correlated'] > 0 and (mode != 1 or score['local'] == 0)
                rows.append(dict(group=group, budget=budget, repeat=position // len(first), position=position,
                                 method=POLICIES[mode], **score))
        if counter % 8 == 0 or counter + 1 == len(jobs):
            print('Collected', counter + 1, 'of', len(jobs), flush=True)
            pd.DataFrame(rows).to_csv(directory / 'outcomes.csv', index=False)
    print(pd.DataFrame(rows).groupby(['budget', 'method']).failed.sum().unstack().to_string())


def statistics(phase):
    directory = HOME / ('holdout_' + phase)
    frame = pd.read_csv(directory / 'outcomes.csv')
    protocol = json.loads((directory / 'protocol.json').read_text())
    assert set(protocol['samples']) == set(frame.group)
    assert (frame.failed == frame.miss + frame.wrong).all()
    assert (frame.shots == protocol['last'] - protocol['first'] + 1).all()
    assert set(POLICIES.values()) == set(frame.method)
    assert (frame.correlated > 0).all()
    assert len(frame) == len(protocol['samples']) * len(BUDGETS) * len(POLICIES) * 2
    assert not frame.duplicated(['group', 'budget', 'method', 'repeat']).any()
    assert frame.groupby(['group', 'method', 'budget']).position.sum().eq(2 * len(POLICIES) - 1).all()
    frame['acquisition'] = frame.group.str.split('/').str[0]
    records = []
    for budget, group in frame.groupby('budget'):
        data = group.groupby(['acquisition', 'method'])[['failed', 'wrong', 'miss', 'busy_us', 'shots']].sum().unstack()
        assert len(data) == (1 if phase == 'smoke' else 34) and data.shots.nunique(axis=1).eq(1).all()
        design = weights(len(data), trials=100 if phase == 'smoke' else 20000)
        for target, base in [('guard', 'fixed'), ('one', 'self'), ('lookahead', 'one'), ('guard', 'lookahead'),
                             ('guard', 'prefix'), ('guard', 'queue'), ('lookahead', 'self')]:
            gain = data.failed[base] - data.failed[target]
            low, high = np.quantile(design @ gain.to_numpy(), [.025, .975])
            records.append(dict(budget=budget, policy=target, baseline=base, shots=data.shots[base].sum(),
                                avoided=gain.sum(), low=low, high=high, wins=(gain > 0).sum(),
                                wrong=(data.wrong[base] - data.wrong[target]).sum(),
                                missing=(data.miss[base] - data.miss[target]).sum(),
                                saved_us=(data.busy_us[base] - data.busy_us[target]).sum() / data.shots[base].sum()))
    report = pd.DataFrame(records)
    assert (report.avoided == report.wrong + report.missing).all()
    print(report[['budget', 'policy', 'baseline', 'avoided', 'low', 'high', 'wins']].round(1).to_string(index=False))
    report.to_csv(directory / 'comparisons.csv', index=False)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    parser.add_argument('--collect', action='store_true')
    options = parser.parse_args()
    if options.collect:
        collect(options.phase)
    statistics(options.phase)
