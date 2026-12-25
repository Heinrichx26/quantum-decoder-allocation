from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd
from numba import njit

from feedback_average import controllers
from feedback_policy import HOME
from feedback_stats import weights


@njit(cache=True)
def serve(times, errors, group, age, budget, table):
    if age >= budget:
        return age, 0, -1
    depth = 0
    if table[group, min((age + times[0] + 5) // 10, budget // 10)]:
        depth = 1
        category = 4 + 2 * group + int(errors[0] != errors[1])
        if table[category, min((age + times[1] + 5) // 10, budget // 10)]:
            depth = 2
    finish = age + times[depth]
    last = depth
    while last >= 0 and age + times[last] > budget:
        last -= 1
    credit = int(last >= 0 and not errors[last])
    return finish, credit, depth


@njit(cache=True)
def decompose(times, errors, groups, workers, budget, base, alternate):
    spacing = workers * 110
    limit = budget * 10
    out = np.zeros((2, 2, 8), dtype=np.int64)
    actual = 0
    reference = 0
    for lane in range(workers):
        age = 0
        original = 0
        for index in range(lane, len(times), workers):
            old, credit, _ = serve(times[index], errors[index], groups[index], original, limit, base)
            original = max(0, old - spacing)
            reference += credit
            finish, success, depth = serve(times[index], errors[index], groups[index], age, limit, alternate)
            other, fallback, old_depth = serve(times[index], errors[index], groups[index], age, limit, base)
            age = max(0, finish - spacing)
            actual += success
            if depth == old_depth:
                continue
            stats = out[min(depth, old_depth), int(depth > old_depth)]
            stats[0] += 1
            stats[1] += int(success > fallback)
            stats[2] += int(success < fallback)
            left = age
            right = max(0, other - spacing)
            future = index + workers
            length = 0
            while left != right and future < len(times):
                left_end, left_credit, _ = serve(times[future], errors[future], groups[future], left, limit, base)
                right_end, right_credit, _ = serve(times[future], errors[future], groups[future], right, limit, base)
                stats[3] += int(left_credit > right_credit)
                stats[4] += int(left_credit < right_credit)
                left = max(0, left_end - spacing)
                right = max(0, right_end - spacing)
                future += workers
                length += 1
            stats[5] += int(length > 0)
            stats[6] += length
            stats[7] = max(stats[7], length)
    return out, len(times) - reference, len(times) - actual


def brute(times, errors, groups, workers, budget, base, alternate):
    values = []
    for boundary in range(len(times) + 1):
        ready = [0] * workers
        total = 0
        for index, durations in enumerate(times):
            release = index * 110
            start = max(release, ready[index % workers])
            if start >= release + 10 * budget:
                continue
            rule = alternate if index < boundary else base
            success = 0
            for level, duration in enumerate(durations):
                done = start + duration
                if done <= release + budget * 10:
                    success = int(not errors[index, level])
                ready[index % workers] = done
                group = groups[index] if level == 0 else 4 + 2 * groups[index] + int(errors[index, 0] != errors[index, 1])
                if level == 2 or not rule[group, min((done - release + 5) // 10, budget)]:
                    break
            total += success
        values.append(total)
    return np.array(values)


def check_small():
    random = np.random.default_rng(732924)
    for trial in range(100):
        count = 27
        workers = 1 + trial % 2
        budget = (11, 22, 63)[trial % 3]
        times = np.cumsum(random.integers(0, 160, (count, 3)), axis=1).astype(np.int32)
        errors = random.integers(0, 2, times.shape).astype(bool)
        groups = random.integers(0, 4, count, dtype=np.uint8)
        rules = random.integers(0, 2, (2, 12, budget + 1), dtype=np.uint8)
        rules[:, :, budget] = 0
        score = brute(times, errors, groups, workers, budget, *rules)
        for boundary in range(1, count + 1):
            prefix = times[:boundary]
            stats, reference, actual = decompose(prefix, errors[:boundary], groups[:boundary], workers, budget, *rules)
            totals = stats.sum(axis=(0, 1))
            assert reference - actual == totals[1] - totals[2] + totals[3] - totals[4]
        assert (count - reference, count - actual) == (score[0], score[-1])
        for boundary in range(count):
            age = 0
            for index in range(boundary % workers, boundary, workers):
                finish = serve(times[index], errors[index], groups[index], age, budget*10, rules[1])[0]
                age = max(0, finish - workers*110)
            totals = []
            for first in rules:
                local = age
                total = 0
                for index in range(boundary, count, workers):
                    table = first if index == boundary else rules[0]
                    finish, credit, _ = serve(times[index], errors[index], groups[index], local, budget*10, table)
                    total += credit
                    local = max(0, finish - workers*110)
                totals.append(total)
            assert totals[1] - totals[0] == score[boundary + 1] - score[boundary]
    print('All 2,700 individual replacements agree with direct hybrid evaluation')


def workloads(stage, training):
    for block, start in enumerate(range(0, len(training), 10000)):
        record = training[start:start + 10000]
        times = np.rint(10 * np.cumsum(record[:, :3], axis=1)).astype(np.int32)
        classes = np.searchsorted([12, 18, 24], record[:, 6], side='right').astype(np.uint8)
        yield 'calibration', f'block_{block:02d}', 'both', 0, times, record[:, 3:6].astype(bool), classes
    for path in sorted((HOME / 'common' / stage).glob('*.npz')):
        sample, basis = path.stem.split('-')[::2]
        with np.load(path) as archive:
            for repeat, cumulative in enumerate(archive['end']):
                yield 'evaluation', sample, basis, repeat, cumulative, archive['errors'], archive['classes']


def compare(stage):
    smoke = stage == 'smoke'
    with np.load(HOME / 'calibrate' / 'observations.npz') as data:
        training = data['observations'][:10000 if smoke else 160000]
    fits = json.loads((HOME / ('fit_' + stage) / 'limits.json').read_text())
    settings = [(2, 22)] if smoke else [(workers, budget) for workers in (1, 2) for budget in (11, 22, 63)]
    tables = {(workers, budget): controllers(training, workers, budget, fits[f'{workers}:{budget}'])
              for workers, budget in settings}
    rows = []
    metrics = ['changes', 'saved', 'lost', 'later_saved', 'later_lost', 'propagated', 'steps', 'longest']
    for source, group, basis, repeat, times, errors, classes in workloads(stage, training):
        for (workers, budget), options in tables.items():
            info = dict(source=source, group=group, basis=basis, repeat=repeat, workers=workers, budget=budget)
            for direction in ('forward', 'reverse'):
                sign = 1 if direction == 'forward' else -1
                pair = (options['fixed'], options['guard'])[::sign]
                result, reference, actual = decompose(times, errors, classes, workers, budget, *pair)
                totals = result.sum(axis=(0, 1))
                assert reference - actual == totals[1] - totals[2] + totals[3] - totals[4]
                if direction == 'forward':
                    fixed, guard = reference, actual
                else:
                    assert (fixed, guard) == (actual, reference)
                for position in range(2):
                    for deeper in range(2):
                        detail = dict(zip(metrics, result[position, deeper]))
                        rows.append(dict(**info, direction=direction, stage=position + 2, deeper=deeper,
                                         shots=len(times), fixed=fixed, guard=guard, **detail))
    frame = pd.DataFrame(rows)
    summarize(frame, fits, smoke)
    if not smoke:
        frame.to_csv(HOME / 'coupling.csv', index=False)


def summarize(frame, fits, smoke):
    selected = frame[(frame.direction == 'forward') & (frame.stage == 2) & (frame.deeper == 0)]
    keys = ['workers', 'budget', 'group', 'basis']
    held = selected[selected.source == 'evaluation'].groupby(keys)[['fixed', 'guard', 'shots']].sum().sort_index()
    fitted = selected[selected.source == 'calibration'].groupby(['workers', 'budget']).fixed.sum()
    for (workers, budget), value in fitted.items():
        assert value == fits[f'{workers}:{budget}']['fixed_loss']
    if not smoke:
        assert held.fixed.equals(pd.read_csv(HOME / 'common' / 'thresholds.csv').set_index(keys).sort_index().failed)
        assert held.guard.equals(pd.read_csv(HOME / 'frontier.csv').groupby(keys).guard.sum().sort_index())
    rows = []
    for (source, workers, budget, direction), group in frame.groupby(['source', 'workers', 'budget', 'direction']):
        sign = 1 if direction == 'forward' else -1
        counts = group.groupby('group')[['changes', 'saved', 'lost', 'later_saved', 'later_lost', 'propagated', 'steps']].sum()
        present = sign * (counts.saved - counts.lost)
        later = sign * (counts.later_saved - counts.later_lost)
        observed = group[(group.stage == 2) & (group.deeper == 0)].groupby('group')[['fixed', 'guard', 'shots']].sum()
        assert (present + later).equals(observed.fixed - observed.guard)
        row = dict(source=source, workers=workers, budget=budget, direction=direction,
                   shots=observed.shots.sum(), fixed=observed.fixed.sum(), guard=observed.guard.sum(),
                   changes=counts.changes.sum(), propagated=counts.propagated.sum(), steps=counts.steps.sum(),
                   longest=group.longest.max(), current=present.sum(), later=later.sum(), net=(present+later).sum())
        if source == 'evaluation':
            design = weights(len(counts), trials=100 if smoke else 20000)
            for key, series in [('current', present), ('later', later), ('net', present + later)]:
                row[key + '_low'], row[key + '_high'] = np.quantile(design @ series.to_numpy(), [.025, .975])
        rows.append(row)
    report = pd.DataFrame(rows)
    print(report[['source', 'workers', 'budget', 'direction', 'changes', 'propagated', 'steps', 'longest',
                  'current', 'later', 'net']].to_string(index=False))
    if not smoke:
        report.to_csv(HOME / 'coupling_gain.csv', index=False)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=['smoke', 'series', 'verify'])
    phase = parser.parse_args().stage
    if phase == 'verify':
        summarize(pd.read_csv(HOME / 'coupling.csv'), json.loads((HOME / 'fit_series' / 'limits.json').read_text()), False)
    else:
        if phase == 'smoke':
            check_small()
        compare(phase)
