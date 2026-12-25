from argparse import ArgumentParser

import numpy as np
import pandas as pd
from numba import njit

from feedback_policy import HOME
from feedback_stats import weights


@njit(cache=True)
def best_count(service, workers, limit):
    period = workers * 110
    width = (limit + period - 1) // period
    infinity = np.iinfo(np.int64).max
    finish = np.full(width, infinity, dtype=np.int64)
    updated = np.empty_like(finish)
    score = 0
    for lane in range(workers):
        finish[:] = infinity
        finish[0] = 0
        release = 0
        for index in range(lane, len(service), workers):
            duration = service[index]
            deadline = release + limit
            if 0 <= duration <= limit:
                advance = int(finish[0] < deadline and max(release, finish[0]) + duration <= deadline)
                updated[:] = infinity
                for deficit in range(width):
                    ready = finish[deficit]
                    if ready == infinity:
                        continue
                    drop = deficit + advance
                    if drop < width:
                        updated[drop] = min(updated[drop], ready)
                    if ready < deadline:
                        completed = max(ready, release) + duration
                        if completed <= deadline:
                            updated[drop - 1] = min(updated[drop - 1], completed)
                score += advance
                finish, updated = updated, finish
            release += period
    return score


@njit(cache=True)
def mandatory_count(times, errors, workers, limit):
    period = 110 * workers
    length = limit + times[:, 2].max() + 1
    active = np.empty(length, dtype=np.int64)
    pending = np.empty_like(active)
    value = np.full(length, -1, dtype=np.int64)
    updated = np.full_like(value, -1)
    score = 0
    peak = 0
    for lane in range(workers):
        active[0] = 0
        value[0] = 0
        count = 1
        for index in range(lane, len(times), workers):
            size = 0
            for position in range(count):
                age = active[position]
                credit = value[age]
                value[age] = -1
                timely = 0
                for stage in range(3 if age < limit else 1):
                    end = age
                    if age < limit:
                        end += times[index, stage]
                        if end <= limit:
                            timely = int(not errors[index, stage])
                    following = max(0, end - period)
                    if updated[following] < 0:
                        pending[size] = following
                        size += 1
                    updated[following] = max(updated[following], credit + timely)
            value, updated = updated, value
            active, pending = pending, active
            count = size
            peak = max(peak, size)
        final = 0
        for position in range(count):
            age = active[position]
            final = max(final, value[age])
            value[age] = -1
        score += final
    return score, peak


def exhaustive(times, errors, period, limit, allow_drop=True):
    def visit(index, free):
        if index == len(times):
            return 0
        release = index * period
        start = max(free, release)
        deadline = release + limit
        score = visit(index + 1, free) if allow_drop or start >= deadline else 0
        if start < deadline:
            correct = False
            for duration, error in zip(times[index], errors[index]):
                finish = start + int(duration)
                if finish <= deadline:
                    correct = not error
                score = max(score, int(correct) + visit(index + 1, finish))
        return score
    return visit(0, 0)


def earliest(times, errors):
    assert (times >= 0).all() and (np.diff(times, axis=1) >= 0).all()
    first = np.argmax(~errors, axis=1)
    service = times[np.arange(len(times)), first].astype(np.int64)
    service[errors.all(axis=1)] = -1
    return service


def check_small():
    random = np.random.default_rng(64238)
    for trial in range(120):
        workers = 1 + trial % 2
        limit = (110, 220, 331, 630, 791)[trial % 5]
        count = 6 * workers
        times = np.cumsum(random.integers(0, 215, size=(count, 3)), axis=1)
        times[0, :] = limit
        errors = random.integers(0, 2, size=times.shape).astype(bool)
        errors[0, 0] = False
        best = sum(exhaustive(times[lane::workers], errors[lane::workers], workers * 110, limit)
                   for lane in range(workers))
        assert best_count(earliest(times, errors), workers, limit) == best
        mandatory = sum(exhaustive(times[lane::workers], errors[lane::workers], workers * 110, limit, False)
                        for lane in range(workers))
        assert mandatory_count(times, errors, workers, limit)[0] == mandatory <= best
    print('Both dispatch rules agreed with exhaustive enumeration for 120 workloads')


def compare(stage):
    smoke = stage == 'smoke'
    source = HOME / 'common'
    paths = sorted((source / stage).glob('*.npz'))
    assert len(paths) == (2 if smoke else 32)
    frame = pd.read_csv(source / (stage + '.csv'))
    keys = ['group', 'basis', 'workers', 'budget', 'repeat']
    observed = frame.pivot(index=keys, columns='method', values='failed')
    rows = []
    for path in paths:
        sample, basis = path.stem.split('-')[::2]
        with np.load(path) as records:
            errors = records['errors']
            for repeat, times in enumerate(records['end']):
                service = earliest(times, errors)
                intrinsic = np.count_nonzero(service < 0)
                for workers in (1, 2):
                    for budget in (11, 22, 63):
                        limit = budget * 10
                        if smoke:
                            expected = sum(exhaustive(times[lane:7:workers], errors[lane:7:workers],
                                                      workers * 110, limit) for lane in range(workers))
                            assert best_count(service[:7], workers, limit) == expected
                        isolated = intrinsic + np.count_nonzero(service > limit)
                        floor = len(times) - best_count(service, workers, limit)
                        successes, peak = mandatory_count(times, errors, workers, limit)
                        mandatory = len(times) - successes
                        policy = observed.loc[(sample, basis, workers, budget, repeat)]
                        assert intrinsic <= isolated <= floor <= mandatory <= policy.min()
                        rows.append(dict(group=sample, basis=basis, workers=workers, budget=budget,
                                         repeat=repeat, shots=len(times), intrinsic=intrinsic,
                                         isolated=isolated, floor=floor, mandatory=mandatory, peak=peak,
                                         guard=policy.guard, queue=policy.queue,
                                         plain=policy.plain, prefix=policy.prefix))
    result = pd.DataFrame(rows)
    assert not result.duplicated(keys).any()
    output = result.groupby(['workers', 'budget'])
    print(output[['shots', 'intrinsic', 'isolated', 'floor', 'mandatory', 'guard', 'queue']].sum().to_string())
    print('Peak distinct non-idling ages:', result.peak.max())
    if not smoke:
        result.to_csv(HOME / 'frontier.csv', index=False)
    summarize(result, smoke)


def summarize(frame, smoke):
    rows = []
    if not smoke:
        keys = ['workers', 'budget', 'group', 'basis']
        fitted = pd.read_csv(HOME / 'common' / 'thresholds.csv').set_index(keys).sort_index()
        paired = frame.groupby(keys)[['mandatory', 'shots']].sum()
        assert paired.shots.equals(fitted.shots) and (paired.mandatory <= fitted.failed).all()
    for (workers, budget), group in frame.groupby(['workers', 'budget']):
        counts = group.groupby('group')[['plain', 'prefix', 'queue', 'guard', 'mandatory', 'floor']].sum()
        if not smoke:
            counts['fixed'] = fitted.loc[(workers, budget)].failed.groupby('group').sum()
            assert counts['fixed'].notna().all()
        assert len(counts) == (1 if smoke else 16)
        design = weights(len(counts), trials=100 if smoke else 20000)
        totals = np.vstack([counts.sum().to_numpy(), design @ counts.to_numpy()])
        base = totals[:, :3].min(axis=1)
        gain = base - totals[:, 3]
        mandatory_room = base - totals[:, 4]
        floor_room = base - totals[:, 5]
        assert (mandatory_room > 0).all() and (floor_room > 0).all()
        assert (gain <= mandatory_room).all() and (gain <= floor_room).all()
        mandatory_share = 100 * gain / mandatory_room
        floor_share = 100 * gain / floor_room
        low, high = np.quantile(mandatory_share[1:], [.025, .975])
        floor_low, floor_high = np.quantile(floor_share[1:], [.025, .975])
        rows.append(dict(workers=workers, budget=budget, best=counts.sum().iloc[:3].idxmin(),
                         failures=base[0], reduction=gain[0], gap=mandatory_room[0],
                         percent=mandatory_share[0],
                         low=low, high=high, floor_gap=floor_room[0],
                         floor_percent=floor_share[0], floor_low=floor_low,
                         floor_high=floor_high))
        if not smoke:
            fixed_gain = base - totals[:, 6]
            rows[-1]['fixed_reduction'] = fixed_gain[0]
            for prefix, room in [('fixed', mandatory_room), ('fixed_floor', floor_room)]:
                share = 100 * fixed_gain / room
                assert (share <= 100).all()
                rows[-1][prefix + '_percent'] = share[0]
                rows[-1][prefix + '_low'], rows[-1][prefix + '_high'] = np.quantile(share[1:], [.025, .975])
            difference = totals[:, 3] - totals[:, 6]
            rows[-1]['guard_minus_fixed'] = difference[0]
            rows[-1]['diff_low'], rows[-1]['diff_high'] = np.quantile(difference[1:], [.025, .975])
            rows[-1]['fixed_wins'] = int((counts['fixed'] < counts['guard']).sum())
    report = pd.DataFrame(rows)
    print(report.to_string(index=False))
    if not smoke:
        report.to_csv(HOME / 'frontier_gain.csv', index=False)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=['smoke', 'series', 'verify'])
    phase = parser.parse_args().stage
    if phase == 'verify':
        summarize(pd.read_csv(HOME / 'frontier.csv'), False)
    else:
        if phase == 'smoke':
            check_small()
        compare(phase)
