"""Protected first passes and preemptive, earliest-deadline revisions."""
from argparse import ArgumentParser
import heapq

import numpy as np
import pandas as pd
from numba import njit

from feedback_policy import HOME
from feedback_reservation import profiles


@njit(cache=True)
def capacity(times, period, deadline, workers, guard):
    count = len(times)
    horizon = (count - 1) * period + deadline
    slots = np.full(horizon, workers, dtype=np.int8)
    free = np.zeros(workers, dtype=np.int64)
    first = np.empty(count, dtype=np.int64)
    for index in range(count):
        release = index * period
        worker = np.argmin(free)
        start = max(release, free[worker])
        end = start + times[index, 0]
        free[worker] = end
        first[index] = end
        for tick in range(start, min(end, horizon)):
            slots[tick] -= 1
        if index > 0:
            for tick in range(release - guard, release):
                slots[tick] -= 1
    if guard:
        slots = np.maximum(slots, np.int8(0))
    return first, slots


@njit(cache=True)
def revisions(times, first, slots, period, deadline, resume, charge, stage_limit):
    depth = np.full(len(first), -1, dtype=np.int8)
    interruptions = work = restored = 0
    for index in range(len(first)):
        tick = first[index]
        cutoff = index * period + deadline
        if tick > cutoff:
            continue
        depth[index] = 0
        for stage in range(1, stage_limit + 1):
            if tick == cutoff:
                break
            left = times[index, stage] - times[index, stage-1]
            running = False
            while left > 0 and tick < cutoff:
                if slots[tick] > 0:
                    left -= 1
                    slots[tick] -= 1
                    work += 1
                    running = True
                elif running:
                    interruptions += 1
                    if not resume:
                        break
                    running = False
                    left += charge
                    restored += charge
                tick += 1
            if left:
                break
            depth[index] = stage
    return depth, interruptions, work, restored


def online(times, period, deadline, workers, guard, resume, charge, stage_limit):
    free = [0] * workers
    first = []
    busy = np.zeros((len(times)-1)*period + deadline, dtype=np.int64)
    for index, service in enumerate(times[:, 0]):
        start = max(index * period, heapq.heappop(free))
        end = start + int(service)
        busy[start:end] += 1
        heapq.heappush(free, end)
        first.append(end)
    depth = np.full(len(times), -1, dtype=np.int8)
    left = np.zeros(len(times), dtype=int)
    waiting = set()
    active = set()
    finished = {}
    for index, tick in enumerate(first):
        finished.setdefault(tick, []).append(index)
    for tick in range(len(busy)+1):
        for index in finished.get(tick, []):
            if tick <= index * period + deadline:
                depth[index] = 0
                waiting.add(index)
        for index in list(waiting):
            cutoff = index * period + deadline
            if tick >= cutoff:
                waiting.remove(index)
                continue
            while left[index] == 0 and depth[index] < stage_limit:
                stage = depth[index]
                left[index] = times[index, stage+1] - times[index, stage]
                if left[index] == 0:
                    depth[index] += 1
            if depth[index] == stage_limit:
                waiting.remove(index)
        if tick == len(busy):
            break
        available = workers - busy[tick]
        if tick < (len(times)-1)*period and tick % period >= period - guard:
            available = max(0, available - 1)
        served = set(sorted(waiting)[:available])
        for index in active - served:
            if index in waiting:
                if resume:
                    left[index] += charge
                else:
                    waiting.remove(index)
        active = set()
        for index in served:
            left[index] -= 1
            if left[index] == 0:
                depth[index] += 1
            else:
                active.add(index)
    return np.asarray(first), depth


def checks():
    random = np.random.default_rng(12749)
    for test in range(360):
        count = int(random.integers(1, 45))
        period = int(random.integers(3, 22))
        deadline = int(random.integers(1, 120))
        workers = int(random.integers(1, 5))
        guard = int(random.integers(0, period))
        service = random.integers(0, 35, (count, 3))
        service[random.random(count) < .2, 1:] += 1000000
        times = service.cumsum(axis=1)
        first, slots = capacity(times, period, deadline, workers, guard)
        assert slots.min() >= 0
        config = bool(test % 2), test % 7, 1 + test % 3 // 2
        depth = revisions(times, first, slots.copy(), period, deadline, *config)[0]
        ref_first, ref_depth = online(times, period, deadline, workers, guard, *config)
        np.testing.assert_array_equal(ref_first, first)
        np.testing.assert_array_equal(ref_depth, depth)


def run(smoke):
    checks()
    rows = []
    for meta, times, classes, changed, errors in profiles(smoke):
        for period in (80, 110, 140):
            for deadline in (110, 220, 630):
                first, slots = capacity(times, period, deadline, 2, 0)
                assert slots.min() >= 0
                late = first - np.arange(len(times)) * period > deadline
                configs = {'resume': (True, 0, 2, 0), 'abort': (False, 0, 2, 0),
                           'prefix': (True, 0, 1, 0), 'overhead': (True, 10, 2, 10),
                           'tick': (True, 1, 2, 1)}
                for name, (resume, charge, level, guard) in configs.items():
                    if guard:
                        guarded, available = capacity(times, period, deadline, 2, guard)
                        np.testing.assert_array_equal(first, guarded)
                    else:
                        available = slots.copy()
                    depth, stops, work, restored = revisions(times, first, available, period, deadline, resume, charge, level)
                    np.testing.assert_array_equal(depth < 0, late)
                    assert available.min() >= 0
                    if smoke and period == 110 and deadline == 630:
                        short = times[:60]
                        initial, space = capacity(short, period, deadline, 2, guard)
                        actual = revisions(short, initial, space, period, deadline, resume, charge, level)[0]
                        expected = online(short, period, deadline, 2, guard, resume, charge, level)[1]
                        np.testing.assert_array_equal(actual, expected)
                    wrong = errors[np.arange(len(depth)), depth] & ~late
                    repairs = (errors[:, 0] & ~late & ~wrong).sum()
                    reversals = (~errors[:, 0] & wrong).sum()
                    assert repairs - reversals == (errors[:, 0] & ~late).sum() - wrong.sum()
                    rows.append(dict(**meta, period=period//10, budget=deadline//10, method=name,
                                     wrong=wrong.sum(), missing=late.sum(), failures=wrong.sum()+late.sum(),
                                     repairs=repairs, reversals=reversals, interrupted=stops, work=work,
                                     second=(depth >= 1).sum(), third=(depth >= 2).sum()))
    folder = HOME / ('reservation_smoke' if smoke else 'reservation_series')
    results = pd.DataFrame(rows)
    prior = pd.read_csv(folder / 'paired.csv')
    keys = ['collection','acquisition','basis','repeat','period','budget']
    baseline = prior.query('method=="plain"').set_index(keys).missing
    np.testing.assert_array_equal(results.missing, baseline.loc[results.set_index(keys).index])
    results.to_csv(folder / 'resume.csv', index=False)
    joined = pd.concat([prior, results]).groupby(['collection','period','budget','method']).failures.sum().unstack()
    print(joined[['plain','conditional','one','expiry','expiry_one','reserved','abort','prefix','tick','overhead','resume']].to_string())
    print('Rows checked', len(results))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke','series'])
    run(parser.parse_args().phase == 'smoke')
