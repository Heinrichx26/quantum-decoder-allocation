from functools import lru_cache
from pathlib import Path
import numpy as np


HOME = Path(__file__).resolve().parents[1] / 'results' / 'feedback'
METHODS = {1: 'prefix', 2: 'queue', 5: 'full', 9: 'disagree', 10: 'last',
           20: 'lookahead', 21: 'self', 22: 'median', 23: 'unfiltered', 24: 'pooled', 25: 'one'}
HORIZON = 8


def distribution(duration, category, reward, count):
    keys = duration.astype(int) * count + category
    frequency = np.bincount(keys)
    unique = np.flatnonzero(frequency)
    credit = np.bincount(keys, weights=reward)[unique] / frequency[unique]
    return unique // count, unique % count, frequency[unique] / len(keys), credit


def profile(calibration, pooled=False):
    times = np.rint(calibration[:, :3]).astype(int)
    errors = calibration[:, 3:6].astype(int)
    assert (times >= 0).all() and np.isin(errors, [0, 1]).all()
    bucket = np.searchsorted([12, 18, 24], calibration[:, 6], side='right')
    groups = 2 * bucket + (errors[:, 0] != errors[:, 1])
    first = distribution(times[:, 0], bucket, 1-errors[:, 0], 4)
    def conditional(level, use):
        if pooled or not use.any():
            use = np.ones(len(use), dtype=bool)
        destination = groups if level == 1 else np.zeros_like(groups)
        return distribution(times[use, level], destination[use],
                            errors[use, level-1] - errors[use, level], 8)
    return first, [conditional(1, bucket == key) for key in range(4)], [
        conditional(2, groups == key) for key in range(8)]


def solve(model, budget, period, workers, horizon):
    first, middle, last = model
    tick = np.arange(budget+1)
    lane = period * workers
    limit = budget + lane * horizon
    future = np.zeros(limit+1)
    actions = np.zeros((workers, 12, budget+1), dtype=np.uint8)
    for depth in range(horizon):
        for gap in (range(1, workers+1) if depth == horizon-1 else [workers]):
            def release(end):
                return future[np.clip(end-gap*period, 0, limit)]
            stop = release(tick)
            def expected(law, continuation):
                duration, group, probability, gain = law
                end = tick[:, None] + duration
                ontime = end <= budget
                value = release(end) + ontime * gain
                if continuation is not None:
                    value += ontime * continuation[group, np.minimum(end, budget)]
                return value @ probability
            def stage(laws, continuation, offset):
                gains = np.array([expected(law, continuation) - stop for law in laws])
                gains[:, -1] = 0
                actions[gap-1, offset:offset+len(laws)] = gains > 1.e-12
                return np.maximum(0., gains)
            local = stage(last, None, 4)
            correlated = stage(middle, local, 0)
        start = expected(first, correlated)
        expired = future[np.maximum(0, np.arange(budget, limit+1) - lane)]
        future = np.concatenate([start[:-1], expired])
    return actions, future[0] / horizon


@lru_cache(maxsize=64)
def compile_policy(path, budget, period, workers):
    with np.load(path, allow_pickle=False) as archive:
        calibration = archive['observations']
    model = profile(calibration)
    full, estimate = solve(model, budget, period, workers, HORIZON)
    myopic = solve(model, budget, period, workers, 1)[0]
    short = solve(model, budget, period, workers, 2)[0]
    pooled = solve(profile(calibration, True), budget, period, workers, HORIZON)[0]
    median = np.zeros_like(full)
    for group, (duration, _, mass, _) in enumerate(model[1]+model[2]):
        required = max(1, duration[np.searchsorted(np.cumsum(mass), .5)])
        median[:, group] = np.arange(budget+1) + required <= budget
    tables = np.ascontiguousarray(np.stack([full, myopic, median, full, pooled, short]))
    assert tables.shape == (6, workers, 12, budget+1) and not tables[..., -1].any()
    return tables, estimate
