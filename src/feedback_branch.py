"""Replay a controller that needs the oldest branch decision before it can issue more work."""
from argparse import ArgumentParser
import heapq
import json

import numpy as np
import pandas as pd
from numba import njit

from feedback_dispatch import rules
from feedback_policy import HOME
from feedback_stats import weights


PERIOD = 110  # Units of 0.1 microseconds
BUDGETS = (11, 22, 63)


def frozen_rules(budget, fits):
    tables = rules(budget, fits)
    limits = np.asarray(fits[f'2:{budget}']['conditional'])
    actions = (np.arange(budget + 1) < limits[:, None]).astype(np.uint8)
    tables['conditional'] = np.stack((actions, actions))
    tables['plain'] = np.zeros_like(tables['one'])
    return tables


@njit(cache=True)
def replay(times, errors, classes, deadline, slots, table):
    count = len(times)
    first = np.empty(count, dtype=np.int64)
    release = np.empty(count, dtype=np.int64)
    low = high = 0
    wrong = late = late_wrong = 0
    pauses = 0
    for i in range(count):
        now = 0 if i == 0 else release[i - 1] + PERIOD
        if slots and i >= slots:
            oldest = i - slots
            gate = max(release[oldest] + deadline, first[oldest])
            if gate > now:
                pauses += 1
                now = gate
        release[i] = now
        start = max(now, low)
        first[i] = start + times[i, 0]
        finish = first[i]
        if finish > now + deadline:
            late += 1
            late_wrong += int(errors[i, 0])
        else:
            selected = 0
            for stage in range(2):
                age = finish - now
                if age >= deadline:
                    break
                state = int(classes[i])
                if stage == 1:
                    state = 4 + 2 * state + int(errors[i, 0] != errors[i, 1])
                slot = 0 if finish < high and i + 1 < count else 1
                if not table[slot, state, (age + 5) // 10]:
                    break
                finish = start + times[i, stage + 1]
                if finish <= now + deadline:
                    selected = stage + 1
            wrong += int(errors[i, selected])
        low, high = min(high, finish), max(high, finish)
    elapsed = max(high, release[-1] + deadline)
    return wrong, late, late_wrong, elapsed, pauses, release, first


@njit(cache=True)
def delay_bound(release, first, slots):
    # Maximal sum of first-response overruns at indices at least slots apart.
    optimum = np.zeros(len(release), dtype=np.int64)
    total = 0
    if slots:
        for i in range(slots, len(release)):
            j = i - slots
            overrun = max(0, first[j] - release[j] - slots * PERIOD)
            total += overrun
            optimum[i] = max(optimum[i - 1], optimum[j] + overrun)
    for i in range(len(release)):
        if release[i] != i * PERIOD + optimum[i]:
            raise ValueError('Incorrect dependency delay')
    return optimum[-1], total


def event_check(times, errors, classes, deadline, slots, table, result):
    # Independent event calendar. The worker reserves the next index on completion.
    n = len(times)
    releases = []
    arrivals = []
    published = np.full(n, -1, dtype=int)
    calendar = []

    def assign(clock):
        i = len(releases)
        if i == n:
            return
        next_release = releases[-1] + PERIOD if i else 0
        if slots and i >= slots:
            next_release = max(next_release, releases[i-slots] + deadline, arrivals[i-slots])
        releases.append(next_release)
        start = max(clock, next_release)
        arrivals.append(start + int(times[i, 0]))
        heapq.heappush(calendar, (arrivals[-1], i, 0, start))

    assign(0)
    assign(0)
    while calendar:
        clock, i, stage, start = heapq.heappop(calendar)
        age = clock - releases[i]
        if age <= deadline:
            published[i] = stage
        if age < deadline and stage < 2:
            state = int(classes[i])
            if stage:
                state = 4 + 2 * state + int(errors[i, 0] != errors[i, 1])
            gap = min(2, len(releases) - i) if len(releases) < n else 2
            if table[gap-1, state, (age+5)//10]:
                heapq.heappush(calendar, (start + int(times[i, stage+1]), i, stage+1, start))
                continue
        assign(clock)
    live = published >= 0
    expected = (errors[live, published[live]].sum(), (~live).sum(), errors[~live, 0].sum(),
                max(clock, releases[-1] + deadline), (np.diff(releases) > PERIOD).sum())
    np.testing.assert_array_equal(expected, result[:5])
    np.testing.assert_array_equal(releases, result[-2])
    np.testing.assert_array_equal(arrivals, result[-1])


def summarize(frame, smoke):
    summaries = []
    for collection, subset in frame.groupby('collection'):
        units = sorted(subset.acquisition.unique())
        design = weights(len(units), length=1 if smoke else 4,
                         trials=200 if smoke else 20000, seed=19027 + collection)
        for (budget, slots), group in subset.groupby(['budget', 'slots']):
            columns = ['requests', 'wrong', 'late', 'late_wrong', 'elapsed', 'delay', 'sum_overruns', 'pauses']
            grouped = group.groupby(['acquisition', 'method'])
            if not grouped.size().eq(4).all():
                raise ValueError('Incomplete basis or order')
            blocks = grouped[columns].sum()
            rates = {}
            for method in sorted(group.method.unique()):
                method_block = blocks.xs(method, level='method').loc[units]
                failures = method_block.wrong + method_block.late
                correct = method_block.requests - failures
                rate = correct.sum() * 10000 / method_block.elapsed.sum()
                sampled = (design @ correct.to_numpy()) * 10000 / (design @ method_block.elapsed.to_numpy())
                rates[method] = (rate, sampled)
            for method, (rate, sampled) in rates.items():
                total = blocks.xs(method, level='method').sum().to_dict()
                failed = total['wrong'] + total['late']
                record = dict(collection=collection, budget=budget, slots=slots, method=method,
                              **total, failures=failed, timely_per_ms=rate,
                              final_errors=total['late_wrong'] + total['wrong'])
                for ref in ('self', 'conditional', 'plain', 'fixed'):
                    record['gain_' + ref] = rate - rates[ref][0]
                    lower, upper = np.quantile(sampled - rates[ref][1], [.025, .975])
                    record['lower_' + ref], record['upper_' + ref] = lower, upper
                summaries.append(record)
    return pd.DataFrame(summaries)


def run(smoke):
    fits = json.loads((HOME / 'fit_series' / 'limits.json').read_text())
    options = {b: frozen_rules(b, fits) for b in BUDGETS}
    rows = []
    for collection, source in [(1, HOME / 'common' / 'series'), (2, HOME / 'holdout_series')]:
        profiles = sorted(source.glob('sample*.npz'))
        if len(profiles) != {1: 32, 2: 68}[collection]:
            raise ValueError('Missing profiles')
        for path in profiles[:4] if smoke else profiles:
            unit, _, basis, _ = path.stem.split('-')
            with np.load(path) as data:
                times, errors, classes = data['end'], data['errors'], data['classes']
            n = 1000 if smoke else len(classes)
            if times.shape != (2, len(classes), 3) or errors.shape != (len(classes), 3):
                raise ValueError('Unmatched stage profiles')
            for repeat, ends in enumerate(times):
                for budget, policies in options.items():
                    minimum = (budget * 10 + PERIOD - 1) // PERIOD
                    for slots in (0, minimum, 2 * minimum, 4 * minimum):
                        for method, table in policies.items():
                            args = (ends[:n], errors[:n], classes[:n], budget * 10, slots, table)
                            result = replay(*args)
                            if smoke:
                                event_check(*args, result)
                            wrong, late, late_wrong, elapsed, pauses, release, first = result
                            delay, total = delay_bound(release, first, slots)
                            if not (pauses <= late <= n - wrong and late_wrong <= late and delay <= total):
                                raise ValueError('Inconsistent counts')
                            rows.append(dict(collection=collection, acquisition=unit, basis=basis,
                                             repeat=repeat, budget=budget, slots=slots, method=method,
                                             requests=n, wrong=wrong, late=late, late_wrong=late_wrong,
                                             elapsed=elapsed, pauses=pauses, delay=delay, sum_overruns=total))
    frame = pd.DataFrame(rows)
    summary = summarize(frame, smoke)
    if len(frame) != (16 if smoke else 200) * 3 * 4 * 8 or len(summary) != 192:
        raise ValueError('Incomplete comparison')
    output = HOME / ('branch_smoke' if smoke else 'branch_series')
    output.mkdir(exist_ok=True)
    frame.to_csv(output / 'paired.csv', index=False)
    summary.to_csv(output / 'summary.csv', index=False)
    print('Validated rows', len(frame), 'settings by policy', len(summary))
    fields = ['collection', 'budget', 'slots', 'method', 'failures', 'delay', 'timely_per_ms',
              'gain_self', 'lower_self', 'upper_self', 'gain_conditional']
    print(summary.query('method=="one"')[fields].round(4).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    run(parser.parse_args().phase == 'smoke')
