"""Replay pending feedback with finite timeouts and an independent logical target."""
from argparse import ArgumentParser
import json

from numba import njit
import numpy as np
import pandas as pd

from feedback_branch import PERIOD, frozen_rules, replay
from feedback_policy import HOME
from feedback_stall_simulation import BASE_ROUNDS, MAX_WAIT, RESULTS


SLOTS = 6
DEADLINE = 10 * BASE_ROUNDS  # The decoder profiles have 0.1 microsecond resolution.
LIMITS = (0, 1, 2, 4, 8, 16, 32, MAX_WAIT)


@njit(cache=True)
def issue(ends, errors, classes, actions, allowance, grace):
    # Poll on integral microseconds. All channel delays in (3.0, 3.1] us
    # have the same effect as 31 ticks at this clock resolution.
    ready = np.zeros(SLOTS, dtype=np.int64)
    outcomes = np.zeros((MAX_WAIT + 1, 2), dtype=np.int64)
    low = high = release = missing = timed_out = 0
    for i in range(len(ends)):
        if i:
            release = max(release + PERIOD, ready[i % SLOTS])
        start = max(release, low)
        due = release + DEADLINE
        cutoff = due - allowance
        finish = start + ends[i, 0]
        wait = max(0, (finish - cutoff + 9) // 10)
        ready[i % SLOTS] = due + 10 * min(wait, grace)
        selected = 0
        if wait:
            missing += 1
        else:
            for stage in range(2):
                if finish >= cutoff:
                    break
                age = (finish - release + 5) // 10
                state = int(classes[i])
                if stage == 1:
                    state = 4 + 2 * state + int(errors[i, 0] != errors[i, 1])
                gap = 0 if finish < high and i + 1 < len(ends) else 1
                if not actions[gap, state, age]:
                    break
                finish = start + ends[i, stage + 1]
                if finish <= cutoff:
                    selected = stage + 1
        if wait > grace:
            timed_out += 1
        else:
            outcomes[wait, int(errors[i, selected])] += 1
        low, high = min(high, finish), max(high, finish)
    elapsed = max(high, ready.max())
    return outcomes, missing, timed_out, release - (len(ends) - 1) * PERIOD, elapsed


def check_schedule(ends, errors, classes, actions, grace):
    # Track workers separately, compute arrival in nanoseconds, then poll.
    free = [0, 0]
    commits = []
    counts = np.zeros((MAX_WAIT + 1, 2), dtype=np.int64)
    late = erased = release = 0
    for i, durations in enumerate(ends):
        if i:
            release += 11_000
        if i >= SLOTS:
            release = max(release, commits[i - SLOTS])
        worker = int(free[1] < free[0])
        start = max(free[worker], release)
        arrivals = []
        for stage, duration in enumerate(durations):
            free[worker] = start + int(duration) * 100
            arrivals.append(free[worker] + 3034)
            if stage == 2 or arrivals[-1] >= release + 63000:
                break
            state = int(classes[i])
            if stage:
                state = 4 + 2 * state + int(errors[i, 1] != errors[i, 0])
            age = (free[worker] - release + 500) // 1000
            gap = 0 if free[worker] < free[1 - worker] and i + 1 < len(ends) else 1
            if not actions[gap, state, age]:
                break
        timely = [k for k, t in enumerate(arrivals) if t <= release + 63000]
        late += int(not timely)
        for wait in range(grace + 1):
            poll = release + 63000 + 1000 * wait
            if arrivals[0] <= poll:
                chosen = timely[-1] if timely else 0
                counts[wait, int(errors[i, chosen])] += 1
                break
        else:
            erased += 1
        commits.append(poll)
    actual, *totals = issue(ends, errors, classes, actions, 31, grace)
    np.testing.assert_array_equal(actual, counts)
    expected = [late, erased, release // 100 - (len(ends) - 1) * PERIOD, max(free + commits) // 100]
    np.testing.assert_array_equal(totals, expected)


def validate(ends, errors, classes, controls):
    # With no grace or channel delay, releases match the periodic reference.
    for actions in controls.values():
        wrong, late, _, elapsed, _, released, first = replay(
            ends, errors, classes, DEADLINE, 0, actions)
        counts, missing, erased, delay, last = issue(ends, errors, classes, actions, 0, 0)
        np.testing.assert_array_equal([counts[0, 1], missing, erased, delay, last],
                                      [wrong, late, late, 0, elapsed])
        if not np.all(released == np.arange(len(first)) * PERIOD):
            raise ValueError('Periodic reference changed')
    # Exercise receipt immediately before and after a polling boundary.
    first_pass = np.array([599, 600, 609, 610, 620, 640] + [1] * 6)
    checks = np.zeros((len(first_pass), 3), dtype=np.bool_)
    quiet = np.zeros(len(first_pass), dtype=np.uint8)
    for duration, expected in zip(first_pass[:6], (0, 1, 1, 2, 3, 5)):
        timing = np.full((1, 3), duration, dtype=ends.dtype)
        counts, _, _, _, _ = issue(timing, checks[:1], quiet[:1], controls['plain'], 31, 5)
        assert counts[expected, 0] == 1
    durations = np.repeat(first_pass[:, None], 3, axis=1)
    check_schedule(durations, checks, quiet, controls['plain'], 8)


def run(phase):
    smoke = phase == 'smoke'
    fits = json.loads((HOME / 'fit_series' / 'limits.json').read_text())
    controls = frozen_rules(60, fits)
    clocks = pd.read_csv(HOME / 'load_comparison' / 'clocks.csv')
    row = clocks.query('rounds == 9 and cutoff == 11').iloc[0]
    assert 3.0 < row.overhead_min_us <= row.overhead_max_us <= 3.1
    detail, histograms = [], []
    for collection, folder in [(1, HOME / 'common' / 'series'), (2, HOME / 'holdout_series')]:
        files = sorted(folder.glob('sample*.npz'))
        assert len(files) == {1: 32, 2: 68}[collection]
        for index, path in enumerate(files[:4] if smoke else files):
            acquisition, _, basis, _ = path.stem.split('-')
            with np.load(path) as data:
                times, errors, classes = data['end'], data['errors'], data['classes']
            if smoke:
                times, errors, classes = times[:, :2500], errors[:2500], classes[:2500]
            if index == 0:
                validate(times[0], errors, classes, frozen_rules(63, fits))
                for table in controls.values():
                    check_schedule(times[0, :1000], errors[:1000], classes[:1000], table, 16)
            for repeat, ends in enumerate(times):
                for method, table in controls.items():
                    for grace in LIMITS:
                        counts, missing, lost, delay, elapsed = issue(ends, errors, classes, table, 31, grace)
                        wrong = counts[:, 1].sum()
                        assert counts.sum() + lost == len(ends) and counts[0].sum() + missing == len(ends)
                        assert lost <= missing and delay >= 0
                        assert counts[grace + 1:].sum() == 0
                        detail.append(dict(collection=collection, acquisition=acquisition, basis=basis,
                                           repeat=repeat, method=method, grace=grace, requests=len(ends),
                                           misses=missing, erasures=lost, wrong=wrong, delay_ticks=delay,
                                           elapsed_ticks=elapsed))
                        histograms.append(counts)
    frame = pd.DataFrame(detail)
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS / f'branches_{phase}.csv', index=False)
    np.savez_compressed(RESULTS / f'outcomes_{phase}.npz', counts=np.stack(histograms))
    grouped = frame.groupby(['collection', 'grace', 'method'])[['wrong', 'erasures']].sum()
    print(grouped.sum(axis=1).unstack().to_string())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    run(parser.parse_args().phase)
