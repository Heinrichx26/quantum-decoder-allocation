from argparse import ArgumentParser
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from numba import njit

from feedback_dispatch import rules
from feedback_policy import HOME, profile
from feedback_stats import weights


PERIOD = 22
BUDGETS = (11, 22, 63)
METHODS = ('self', 'fixed', 'one', 'guard', 'phase')


def next_release_table(budget):
    with np.load(HOME / 'calibrate' / 'observations.npz') as data:
        first, middle, last = profile(data['observations'])
    ages = np.arange(budget + 1)

    def values(law, continuation, future, gap):
        duration, state, mass, gain = law
        finish = ages[:, None] + duration
        reward = gain + continuation[state, np.minimum(finish, budget)]
        successor = future[np.clip(finish - gap, 0, budget)]
        return (successor + (finish <= budget) * reward) @ mass

    def actions(future, gap):
        table = np.zeros((12, budget + 1))
        stop = future[np.maximum(ages - gap, 0)]
        for laws, offset, later in ((last, 4, np.zeros_like(table)), (middle, 0, table[4:])):
            for index, law in enumerate(laws):
                gains = values(law, later, future, gap) - stop
                table[offset + index, :-1] = np.maximum(0., gains[:-1])
        return table

    empty = np.zeros_like(ages, dtype=float)
    terminal = actions(empty, 0)
    successor = values(first, terminal, empty, 0)
    successor[-1] = 0.
    return np.stack([actions(successor, gap) > 1.e-12 for gap in range(PERIOD + 1)])


def policies(budget):
    limits = json.loads((HOME / 'fit_series' / 'limits.json').read_text())
    settings = rules(budget, limits)
    table = next_release_table(budget)
    assert np.array_equal(table[[11, 22]], settings['one'])
    return settings, table


@njit(cache=True)
def replay(times, errors, classes, budget, offset, lookup):
    first = other = wrong = missing = extra = delayed = 0
    for index in range(len(times)):
        spacing = offset if index % 2 == 0 else PERIOD - offset
        finish = first
        delayed += int(first > 0)
        if first >= budget * 10:
            missing += 1
        else:
            answer = -1
            for stage in range(3):
                finish = first + times[index, stage]
                if finish <= budget * 10:
                    answer = int(errors[index, stage])
                if stage == 2 or finish >= budget * 10:
                    break
                group = int(classes[index])
                if stage:
                    group = 4 + 2 * group + int(errors[index, 0] != errors[index, 1])
                gap = index % 2 if finish < other and index + 1 < len(times) else 2
                if not lookup[gap, group, (finish + 5) // 10]:
                    break
                extra += 1
            wrong += int(answer == 1)
            missing += int(answer < 0)
        first, other = max(0, min(finish, other) - 10 * spacing), max(0, max(finish, other) - 10 * spacing)
    return wrong, missing, extra, delayed


def collect(phase):
    smoke = phase == 'smoke'
    settings = {budget: policies(budget) for budget in BUDGETS}
    rows = []
    for collection, folder in [(1, HOME / 'common' / phase), (2, HOME / ('holdout_' + phase))]:
        paths = sorted(folder.glob('sample*.npz'))
        assert len(paths) == (2 if smoke else (32 if collection == 1 else 68))
        for path in paths:
            with np.load(path) as archive:
                ends, errors, classes = archive['end'], archive['errors'], archive['classes']
            assert len(ends) == 2 and len(errors) % 2 == 0
            for order, times in enumerate(ends):
                for budget, (base, table) in settings.items():
                    for method in METHODS:
                        for offset in ((0, 5, 11) if smoke else range(12)):
                            lookup = table[[offset, PERIOD - offset, PERIOD]] if method == 'phase' else base[method][[0, 0, 1]]
                            wrong, miss, revisions, delayed = replay(times, errors, classes, budget, offset, lookup)
                            rows.append(dict(collection=collection, unit=path.stem.split('-')[0],
                                group=path.stem, repeat=order, method=method, budget=budget, offset=offset,
                                shots=len(times), wrong=wrong, miss=miss, failed=wrong + miss,
                                revisions=revisions, delayed=delayed))
    return pd.DataFrame(rows)


def compare(data, phase):
    keys = ['collection', 'budget', 'method', 'offset']
    assert not data.duplicated(keys + ['group', 'repeat']).any()
    assert (data.failed == data.miss + data.wrong).all()
    totals = data.groupby(keys)[['shots', 'failed', 'wrong', 'miss', 'delayed', 'revisions']].sum()
    print(totals.failed.unstack('method').query('offset in [0, 11]').to_string())
    regular = totals.xs(11, level='offset').failed.unstack('method')
    assert (regular.phase == regular.one).all()
    if phase == 'series':
        historical = pd.read_csv(HOME / 'dispatch_gain.csv').set_index(['collection', 'budget'])
        for method, field in [('one', 'actual'), ('self', 'reference'), ('guard', 'actual'), ('fixed', 'reference')]:
            prior = historical[historical.policy == ('one' if method in ('self', 'one') else 'guard')]
            prior = prior[prior.baseline == ('self' if method in ('self', 'one') else 'fixed')]
            assert np.array_equal(prior[field].reindex(regular.index), regular[method])
    rows = []
    for (collection, budget), group in data.groupby(['collection', 'budget']):
        shots = group[(group.method == 'phase') & (group.offset == 0)].shots.sum()
        table = group.groupby(['unit', 'offset', 'method']).failed.sum().unstack(['offset', 'method'])
        draws = weights(len(table), trials=100 if phase == 'smoke' else 20000)
        for base, revised in [('self', 'one'), ('one', 'phase'), ('self', 'phase'), ('fixed', 'phase'),
                              ('guard', 'phase'), ('fixed', 'guard')]:
            changes = table.xs(base, axis=1, level=1) - table.xs(revised, axis=1, level=1)
            resampled = draws @ changes.to_numpy()
            for index, offset in enumerate(changes.columns):
                low, high = np.quantile(resampled[:, index], [.025, .975])
                rows.append(dict(collection=collection, budget=budget, offset=offset,
                    baseline=base, revised=revised, shots=shots, saved=changes[offset].sum(),
                    low=low, high=high, wins=(changes[offset] > 0).sum()))
            low, high = np.quantile(resampled.min(axis=1), [.025, .975])
            rows.append(dict(collection=collection, budget=budget, offset='minimum',
                baseline=base, revised=revised, shots=shots, saved=changes.sum().min(),
                low=low, high=high, wins=(changes.min(axis=1) > 0).sum()))
    output = HOME / ('release_' + phase)
    output.mkdir(exist_ok=True, parents=True)
    data.to_csv(output / 'profiles.csv', index=False)
    totals.to_csv(output / 'totals.csv')
    pd.DataFrame(rows).to_csv(output / 'contrasts.csv', index=False)
    sources = [output / name for name in ('profiles.csv', 'totals.csv', 'contrasts.csv')]
    sources.extend([HOME / 'calibrate' / 'observations.npz', HOME / 'fit_series' / 'limits.json'])
    hashes = {item.name: sha256(item.read_bytes()).hexdigest() for item in sources}
    (output / 'checksums.json').write_text(json.dumps(hashes, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable validation assertions')
    compare(collect(args.phase), args.phase)
