from argparse import ArgumentParser
import heapq
import json

import numpy as np
import pandas as pd
from numba import njit

from feedback_policy import HOME, compile_policy
from feedback_stats import weights


@njit(cache=True)
def advance(index, first, other, times, errors, classes, limit, rule, period_ticks=110):
    finish = first
    credit = 0
    if first < limit:
        for depth in range(3):
            finish = first + times[index, depth]
            if finish <= limit:
                credit = int(not errors[index, depth])
            if depth == 2 or finish >= limit:
                break
            group = int(classes[index])
            if depth == 1:
                group = 4 + 2 * group + int(errors[index, 0] != errors[index, 1])
            gap = 1 if finish < other and index + 1 < len(times) else 2
            if not rule[gap - 1, group, (finish + 5) // 10]:
                break
    low = max(0, min(finish, other) - period_ticks)
    high = max(0, max(finish, other) - period_ticks)
    return low, high, credit


@njit(cache=True)
def replace(times, errors, classes, budget, base, target, period_ticks=110):
    limit = budget * 10
    first = other = initial = extra = 0
    present = future = original = alternate = visits = longest = changes = 0
    for index in range(len(times)):
        initial, extra, credit = advance(index, initial, extra, times, errors, classes, limit, base, period_ticks)
        original += credit
        low, high, fallback = advance(index, first, other, times, errors, classes, limit, base, period_ticks)
        first, other, earned = advance(index, first, other, times, errors, classes, limit, target, period_ticks)
        alternate += earned
        present += earned - fallback
        left, right = first, other
        cursor = index + 1
        while cursor < len(times) and (left != low or right != high):
            left, right, after = advance(cursor, left, right, times, errors, classes, limit, base, period_ticks)
            low, high, before = advance(cursor, low, high, times, errors, classes, limit, base, period_ticks)
            future += after - before
            cursor += 1
        length = cursor - index - 1
        changes += int(length > 0)
        visits += length
        longest = max(longest, length)
    assert alternate - original == present + future
    return len(times) - original, len(times) - alternate, present, future, changes, visits, longest


def events(times, errors, classes, limit, base, target, boundary, period_ticks=110):
    pending = []
    count = len(times)
    credit = np.zeros(count, dtype=np.int32)

    def claim(index, now):
        if index < count:
            wait = max(0, now - index * period_ticks)
            depth = -1 if wait >= limit else 0
            start = index * period_ticks + wait
            due = start if depth < 0 else start + times[index, 0]
            heapq.heappush(pending, (due, index, start, depth))

    claim(0, 0)
    claim(1, 0)
    ticket = 2
    while pending:
        now, index, start, depth = heapq.heappop(pending)
        age = now - index * period_ticks
        if depth >= 0 and age <= limit:
            credit[index] = int(not errors[index, depth])
        if depth in (0, 1) and age < limit:
            rule = target if index < boundary else base
            gap = 2 if ticket >= count else min(2, ticket - index)
            group = classes[index] if depth == 0 else 4 + 2 * classes[index] + int(errors[index, 0] != errors[index, 1])
            if rule[gap - 1, group, (age + 5) // 10]:
                heapq.heappush(pending, (start + times[index, depth + 1], index, start, depth + 1))
                continue
        claim(ticket, now)
        ticket += 1
    return credit


def check_small():
    rng = np.random.default_rng(42361)
    count = 25
    for trial in range(120):
        budget = (11, 22, 63)[trial % 3]
        times = np.cumsum(rng.integers(0, 24, (count, 3)) * 10, axis=1).astype(np.int32)
        errors = rng.integers(0, 2, times.shape, dtype=np.uint8).astype(bool)
        classes = rng.integers(0, 4, count, dtype=np.uint8)
        rules = rng.integers(0, 2, (2, 2, 12, budget + 1), dtype=np.uint8)
        rules[:, :, :, -1] = 0
        reference, actual, current, later = replace(times, errors, classes, budget, *rules)[:4]
        results = np.array([events(times, errors, classes, budget * 10, *rules, boundary)
                            for boundary in range(count + 1)])
        change = np.diff(results, axis=0)
        assert (change[np.tril_indices(count, -1)] == 0).all()
        assert np.trace(change) == current and np.triu(change, 1).sum() == later
        assert reference == count - results[0].sum() and actual == count - results[-1].sum()
    print('Independent event simulation agrees on 120 paths with 25 policy replacements each')


def rules(budget, fits):
    compiled = compile_policy(HOME / 'calibrate' / 'observations.npz', budget, 11, 2)[0]
    limited = compiled[0].copy()
    for slot in range(2):
        limited[slot, :4, (slot + 2) * 11:] = 0
        limited[slot, 4:, (slot + 1) * 11:] = 0
    fixed = np.asarray(fits[f'2:{budget}']['fixed'])
    threshold = (np.arange(budget + 1)[None, :] < fixed[:, None]).astype(np.uint8)
    return dict(fixed=np.stack((threshold, threshold)), blind=np.stack((limited[1], limited[1])),
                guard=limited, self=compiled[1], one=compiled[5], lookahead=compiled[0])


def compare(phase):
    fits = json.loads((HOME / 'fit_series' / 'limits.json').read_text())
    settings = {budget: rules(budget, fits) for budget in (11, 22, 63)}
    contrasts = [('fixed', 'guard'), ('fixed', 'blind'), ('blind', 'guard'),
                 ('self', 'one'), ('one', 'lookahead'), ('self', 'lookahead')]
    rows = []
    for collection, source in [(1, HOME / 'common' / phase), (2, HOME / ('holdout_' + phase))]:
        profiles = sorted(source.glob('sample*.npz'))
        assert profiles
        if phase == 'series':
            assert len(profiles) == (32 if collection == 1 else 68)
        for path in profiles:
            with np.load(path) as archive:
                ends, errors, classes = archive['end'], archive['errors'], archive['classes']
            for repeat, times in enumerate(ends):
                for budget, options in settings.items():
                    failures = {}
                    for base, target in contrasts:
                        totals = replace(times, errors, classes, budget, options[base], options[target])
                        reference, actual, current, later, changed, visits, longest = totals
                        assert failures.setdefault(base, reference) == reference
                        assert failures.setdefault(target, actual) == actual
                        rows.append(dict(collection=collection, profile=path.stem, acquisition=path.stem.split('-')[0],
                                         repeat=repeat, budget=budget, baseline=base, policy=target, shots=len(times),
                                         reference=reference, actual=actual, current=current, later=later,
                                         net=reference - actual, changed=changed, visits=visits, longest=longest))
    frame = pd.DataFrame(rows)
    report = []
    for keys, data in frame.groupby(['collection', 'budget', 'baseline', 'policy']):
        paired = data.groupby('acquisition')[['net', 'current', 'later']].sum()
        assert (paired.current + paired.later == paired.net).all()
        counts = weights(len(paired), trials=20000 if phase == 'series' else 100)
        low, high = np.quantile(counts @ paired.net.to_numpy(), [.025, .975])
        report.append(dict(collection=keys[0], budget=keys[1], baseline=keys[2], policy=keys[3],
                           shots=data.shots.sum(), reference=data.reference.sum(), actual=data.actual.sum(),
                           current=paired.current.sum(), later=paired.later.sum(), net=paired.net.sum(),
                           low=low, high=high, wins=(paired.net > 0).sum(), longest=data.longest.max()))
    summary = pd.DataFrame(report)
    print(summary[['collection', 'budget', 'baseline', 'policy', 'current', 'later', 'net', 'low', 'high']].round().to_string(index=False))
    if phase == 'series':
        frame.to_csv(HOME / 'dispatch.csv', index=False)
        summary.to_csv(HOME / 'dispatch_gain.csv', index=False)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=['smoke', 'series'])
    choice = parser.parse_args().stage
    if choice == 'smoke':
        check_small()
    compare(choice)
