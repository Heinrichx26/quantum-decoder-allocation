"""Schedule suspended revisions by conditional correction yield on calibration shots."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from numba import njit

from feedback_policy import HOME
from feedback_reservation import profiles
from feedback_resume import capacity, revisions


def indices():
    with np.load(HOME / 'calibrate' / 'observations.npz') as sample:
        rows = sample['observations']
    category = np.searchsorted([12,18,24], rows[:,6], side='right')
    second = 4 + 2 * category + (rows[:,3] != rows[:,4])
    table = np.zeros((12,64,64))
    for state in range(12):
        stage = 1 if state < 4 else 2
        group = rows[(category if stage == 1 else second) == state]
        service = np.maximum(1, np.ceil(group[:,stage]).astype(int))
        gain = group[:,stage+2] - group[:,stage+3]
        durations = np.minimum(service, 127)
        mass = np.bincount(durations, minlength=128)
        rewards = np.bincount(durations, weights=gain, minlength=128)
        for spent in range(64):
            additional = np.maximum(0, np.arange(128) - spent)
            for remaining in range(1,64):
                eligible = (additional > 0) & (additional <= remaining)
                cost = mass @ np.minimum(additional, remaining)
                if cost:
                    table[state,spent,remaining] = rewards[eligible].sum()/cost
    return table


@njit(cache=True)
def schedule(times, first, slots, classes, changed, period, deadline, table, mode, charge):
    count = len(times)
    depth = np.zeros(count, dtype=np.int8)
    spent = np.zeros(count, dtype=np.int64)
    overhead = np.zeros(count, dtype=np.int64)
    active = np.zeros(count, dtype=np.bool_)
    stops = work = 0
    for tick in range(len(slots)):
        begin = max(0, (tick-deadline)//period + 1)
        end = min(count, tick//period+1)
        best = other = -1
        highest = runner = -np.inf
        for index in range(begin, end):
            if first[index] > tick:
                continue
            stage = depth[index]
            while stage < 2 and times[index,stage+1] == times[index,stage]:
                stage += 1
                depth[index] = stage
            if stage == 2:
                continue
            score = 0.
            if mode == 1:
                score = -float(stage)
            if mode >= 2:
                state = int(classes[index])
                if stage == 1:
                    state = 4 + 2 * state + int(changed[index])
                remaining = (index * period + deadline - tick + 9)//10
                progress = spent[index]//10 if mode == 2 else 0
                score = table[state, progress, remaining]
            if score > highest:
                other, runner = best, highest
                best, highest = index, score
            elif score > runner:
                other, runner = index, score
        for index in range(begin, end):
            if not ((slots[tick] >= 1 and index == best) or (slots[tick] >= 2 and index == other)):
                if active[index]:
                    overhead[index] = charge
                    stops += 1
                    active[index] = False
                continue
            active[index] = True
            work += 1
            if overhead[index] > 0:
                overhead[index] -= 1
                continue
            spent[index] += 1
            stage = depth[index]
            if spent[index] == times[index,stage+1] - times[index,stage]:
                depth[index] += 1
                spent[index] = 0
                active[index] = False
    depth[first > np.arange(count)*period + deadline] = -1
    return depth, stops, work


def run(smoke):
    table = indices()
    rows = []
    for meta, times, classes, changed, errors in profiles(smoke):
        for period in (80,110,140):
            for deadline in (110,220,630):
                first, slots = capacity(times, period, deadline, 2, 0)
                late = first - np.arange(len(times))*period > deadline
                if smoke:
                    expected = revisions(times, first, slots.copy(), period, deadline, True, 0, 2)
                    actual = schedule(times, first, slots, classes, changed, period, deadline, table, 0, 0)
                    np.testing.assert_array_equal(actual[0], expected[0])
                    assert actual[1:] == expected[1:3]
                configs = [('second',1,0), ('rate',2,0), ('fresh',3,0), ('rate_tick',2,1), ('rate_cost',2,10)]
                for name, mode, charge in configs:
                    available = slots
                    if charge:
                        check, available = capacity(times, period, deadline, 2, charge)
                        np.testing.assert_array_equal(check, first)
                    depth, stops, work = schedule(times, first, available, classes, changed, period, deadline, table, mode, charge)
                    np.testing.assert_array_equal(depth < 0, late)
                    wrong = errors[np.arange(len(depth)),depth] & ~late
                    rows.append(dict(**meta, period=period//10, budget=deadline//10, method=name,
                                     wrong=wrong.sum(), missing=late.sum(), failures=wrong.sum()+late.sum(),
                                     repairs=(errors[:,0] & ~late & ~wrong).sum(), reversals=(~errors[:,0] & wrong).sum(),
                                     interrupted=stops, work=work, second=(depth >= 1).sum(), third=(depth >= 2).sum()))
    folder = HOME / ('reservation_smoke' if smoke else 'reservation_series')
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / 'priority.csv', index=False)
    prior = pd.read_csv(folder / 'resume.csv')
    joined = pd.concat([prior,frame]).groupby(['collection','period','budget','method']).failures.sum().unstack()
    print(joined[['resume','second','fresh','rate','rate_tick','rate_cost','overhead']].to_string())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke','series'])
    run(parser.parse_args().phase == 'smoke')
