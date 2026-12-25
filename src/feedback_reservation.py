"""Replay mandatory first estimates and interruptible revisions on two workers."""
from argparse import ArgumentParser
import heapq
import json

import numpy as np
import pandas as pd
from numba import njit

from feedback_branch import frozen_rules, replay
from feedback_policy import HOME


@njit(cache=True)
def step(low, high, duration, bucket, changed, deadline, period, actions, mode, slack, cost, last):
    first = low + duration[0]
    finish = first
    stage = 0
    cancellations = 0
    for depth in range(2):
        if finish >= deadline:
            break
        gap = 1 if finish < high and not last else 2
        state = bucket if depth == 0 else 4 + 2 * bucket + int(changed)
        if not actions[gap - 1, state, (finish + 5) // 10]:
            break
        limit = deadline
        if mode == 2:
            limit = min(limit, period + slack)
        if mode == 3:
            limit = min(limit, gap * period + slack)
        if mode == 4:
            limit = min(limit, 2 * period + slack)
        if mode and finish >= limit - cost:
            break
        end = low + duration[depth + 1]
        if mode and end > limit - cost:
            finish = limit
            cancellations = 1
            break
        finish = end
        if finish <= deadline:
            stage += 1
    return max(0, min(finish, high) - period), max(0, max(finish, high) - period), first, stage, cancellations, finish - low


@njit(cache=True)
def run_trace(times, classes, changed, deadline, period, actions, mode, slack, cost):
    count = len(times)
    records = np.empty((count, 4), dtype=np.int64)
    low = high = 0
    for index in range(count):
        low, high, first, stage, cancelled, busy = step(
            low, high, times[index], int(classes[index]), changed[index], deadline, period,
            actions, mode, slack, cost, index == count - 1)
        records[index, 0] = first
        records[index, 1] = stage
        records[index, 2] = cancelled
        records[index, 3] = busy
    return records


def calendar(times, classes, changed, deadline, period, actions, mode, slack, cost):
    events = []
    count = len(times)
    records = np.zeros((count, 4), dtype=np.int64)

    def claim(index, now):
        start = max(index * period, now)
        heapq.heappush(events, (start + int(times[index, 0]), index, start, 0))

    ticket = min(count, 2)
    for index in range(ticket):
        claim(index, 0)
    while events:
        now, index, start, stage = heapq.heappop(events)
        release = index * period
        age = now - release
        if stage == 0:
            records[index, 0] = age
        if stage == -1:
            records[index, 2] = 1
        elif age <= deadline:
            records[index, 1] = stage
        if stage in (0, 1) and age < deadline:
            gap = min(2, ticket - index) if ticket < count else 2
            state = int(classes[index])
            if stage == 1:
                state = 4 + 2 * state + int(changed[index])
            stop = release + deadline
            if mode >= 2:
                offset = {2: 1, 3: gap, 4: 2}[mode]
                stop = min(stop, (index + offset) * period + slack)
            if actions[gap - 1, state, (age + 5) // 10] and (not mode or now + cost < stop):
                due = start + int(times[index, stage + 1])
                event = (stop, index, start, -1) if mode and due + cost > stop else (due, index, start, stage + 1)
                heapq.heappush(events, event)
                continue
        records[index, 3] = now - start
        if ticket < count:
            claim(ticket, now)
            ticket += 1
    return records


def controls(budget, fits, period):
    tables = frozen_rules(budget, fits)
    all_stages = np.ones_like(tables['plain'])
    options = {key: (table, 0, 0, 0) for key, table in tables.items()}
    options.update(expiry=(all_stages, 1, 0, 0), expiry_one=(tables['one'], 1, 0, 0),
                   expiry_fit=(tables['conditional'], 1, 0, 0), single=(all_stages, 2, 0, 0),
                   double=(all_stages, 4, 0, 0), reserved=(all_stages, 3, 0, 0),
                   reserved_one=(tables['one'], 3, 0, 0), reserved_cost=(all_stages, 3, 0, 10),
                   relaxed=(all_stages, 3, period, 0))
    return options


def randomized_check():
    random = np.random.default_rng(40121)
    for test in range(480):
        count = int(random.integers(1, 80))
        period = int(random.integers(1, 25))
        budget = int(random.integers(1, 18))
        durations = random.integers(0, 35, (count, 3))
        durations[random.random(count) < .2, 1:] += 10**6
        times = durations.cumsum(axis=1)
        args = times, random.integers(0, 4, count), random.integers(0, 2, count), budget * 10, period
        table = random.integers(0, 2, (2, 12, budget + 1), dtype=np.uint8)
        baseline = run_trace(*args, np.zeros_like(table), 0, 0, 0)
        mode = test % 5
        slack = int(random.integers(0, 20)) if test % 2 else 0
        config = table, mode, slack, int(random.integers(0, 10))
        actual = run_trace(*args, *config)
        np.testing.assert_array_equal(actual, calendar(*args, *config))
        delay = actual[:, 0] - baseline[:, 0]
        assert delay.min() >= 0
        if mode in (2, 3):
            assert delay.max() <= slack


def profiles(smoke):
    for collection, folder in [(1, HOME / 'common' / 'series'), (2, HOME / 'holdout_series')]:
        paths = sorted(folder.glob('sample*.npz'))
        assert len(paths) == {1: 32, 2: 68}[collection]
        for path in paths[:4] if smoke else paths:
            unit, _, basis, _ = path.stem.split('-')
            with np.load(path) as data:
                times, errors, classes = data['end'], data['errors'], data['classes']
            count = min(2000, len(classes)) if smoke else len(classes)
            assert times.shape == (2, len(classes), 3) and errors.shape == times.shape[1:]
            assert (times >= 0).all() and (np.diff(times, axis=2) >= 0).all()
            changes = errors[:count, 0] != errors[:count, 1]
            for repeat, ends in enumerate(times):
                meta = dict(collection=collection, acquisition=unit, basis=basis, repeat=repeat, requests=count)
                yield meta, ends[:count], classes[:count], changes, errors[:count]


def run(smoke):
    randomized_check()
    fits = json.loads((HOME / 'fit_series' / 'limits.json').read_text())
    settings = {(budget, period): controls(budget, fits, period * 10)
                for budget in [11, 22, 63] for period in [8, 11, 14]}
    rows = []
    for meta, times, classes, changed, errors in profiles(smoke):
        for (budget, period), rules in settings.items():
            args = times, classes, changed, budget * 10, period * 10
            first_only = run_trace(*args, *rules['plain'])[:, 0]
            for method, config in rules.items():
                records = run_trace(*args, *config)
                if smoke:
                    test_args = times[:75], classes[:75], changed[:75], budget * 10, period * 10
                    np.testing.assert_array_equal(run_trace(*test_args, *config), calendar(*test_args, *config))
                first, stage, cancelled, busy = records.T
                late = first > budget * 10
                wrong = errors[np.arange(len(first)), stage] & ~late
                delay = first - first_only
                assert delay.min() >= 0
                if config[1] in (2, 3):
                    assert delay.max() <= config[2]
                if period == 11 and config[1] == 0:
                    old = replay(times, errors, classes, budget * 10, 0, config[0])
                    assert (wrong.sum(), late.sum()) == old[:2]
                rows.append(dict(**meta, budget=budget, period=period, method=method,
                                 wrong=wrong.sum(), missing=late.sum(), failures=wrong.sum()+late.sum(),
                                 delayed=(delay > 0).sum(), maximum=delay.max(), cancelled=cancelled.sum(),
                                 busy_ticks=busy.sum(), revisions=stage.sum(),
                                 lost=(late & (first_only <= budget * 10)).sum()))
    output = HOME / ('reservation_smoke' if smoke else 'reservation_series')
    output.mkdir(exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'paired.csv', index=False)
    nominal = frame.query('period == 11').groupby(['collection', 'budget', 'method'])
    print(nominal.failures.sum().unstack().to_string())
    print(nominal.lost.sum().unstack().to_string())
    print('Rows checked', len(frame))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    run(parser.parse_args().phase == 'smoke')
