from argparse import ArgumentParser
import json
from time import perf_counter_ns

import numpy as np
import pandas as pd

from feedback_policy import HOME, HORIZON, compile_policy, profile, solve
from feedback_thresholds import optimize


PERIOD = 11
WORKERS = 2
BUDGETS = (8, 11, 19, 22, 60, 63)
OUTPUT = HOME / 'retarget.csv'


def empirical_inputs(observations):
    records = observations.reshape(-1, 10000, 7)
    ends = np.ascontiguousarray(np.rint(10 * np.cumsum(records[:, :, :3], axis=2)), dtype=np.int32)
    errors = np.ascontiguousarray(records[:, :, 3:6], dtype=bool)
    return ends, errors


def limited_table(model, budget):
    table, _ = solve(model, budget, PERIOD, WORKERS, HORIZON)
    for slot in range(WORKERS):
        table[slot, :4, (slot + 2) * PERIOD:] = 0
        table[slot, 4:, (slot + 1) * PERIOD:] = 0
    return table


def measure(stage):
    smoke = stage == 'smoke'
    source = HOME / 'calibrate' / 'observations.npz'
    with np.load(source) as data:
        observations = data['observations'][:10000 if smoke else 160000]
    assert observations.shape == (10000 if smoke else 160000, 7)
    fitted = json.loads((HOME / ('fit_' + stage) / 'limits.json').read_text())
    model = profile(observations)
    training = empirical_inputs(observations)
    budgets = (11, 63) if smoke else BUDGETS
    expected = {}
    for budget in budgets:
        control = compile_policy(source, budget, PERIOD, WORKERS)[0][0].copy()
        for slot in range(WORKERS):
            cutoffs = np.array([(slot + 2) * PERIOD] * 4 + [(slot + 1) * PERIOD] * 8)
            control[slot] &= np.arange(budget + 1)[None, :] < cutoffs[:, None]
        expected[budget] = limited_table(model, budget)
        if not smoke:
            assert np.array_equal(expected[budget], control)
        optimize(*training, WORKERS, budget)
    random = np.random.default_rng(73041)
    rows = []
    for repeat in range(2 if smoke else 7):
        for position, point in enumerate(random.permutation(budgets)):
            budget = int(point)
            search_first = (repeat + position) % 2 == 0
            elapsed = {}
            for search in (search_first, not search_first):
                if search:
                    start = perf_counter_ns()
                    loss, first, second = optimize(*training, WORKERS, budget)
                    elapsed['search_ms'] = (perf_counter_ns() - start) / 1e6
                else:
                    start = perf_counter_ns()
                    table = limited_table(model, budget)
                    elapsed['table_ms'] = (perf_counter_ns() - start) / 1e6
            record = fitted[f'{WORKERS}:{budget}']
            assert loss == record['fixed_loss'] and record['fixed'] == [first] * 4 + [second] * 8
            assert np.array_equal(table, expected[budget])
            pairs = (min(33, budget) + 1) * (min(22, budget) + 1)
            rows.append(dict(repeat=repeat, position=position, search_first=search_first,
                             budget=budget, shots=len(observations), pairs=pairs, size=table.nbytes,
                             first=first, second=second, loss=loss, **elapsed))
    frame = pd.DataFrame(rows)
    summarize(frame, smoke)
    if not smoke:
        frame.to_csv(OUTPUT, index=False)


def summarize(frame, smoke=False):
    assert (frame[['table_ms', 'search_ms']] > 0).all().all()
    assert frame['size'].eq(12 * WORKERS * (frame.budget + 1)).all()
    assert not frame.duplicated(['budget', 'repeat']).any()
    if not smoke:
        assert set(frame.budget) == set(BUDGETS) and frame.groupby('budget').size().eq(7).all()
        assert frame.shots.eq(160000).all()
        fitted = json.loads((HOME / 'fit_series' / 'limits.json').read_text())
        for row in frame.itertuples():
            record = fitted[f'{WORKERS}:{row.budget}']
            assert record['fixed'] == [row.first] * 4 + [row.second] * 8
            assert record['fixed_loss'] == row.loss
    print(frame.groupby('budget')[['size', 'pairs', 'table_ms', 'search_ms']].median().to_string())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=['smoke', 'series', 'verify'])
    phase = parser.parse_args().stage
    if phase == 'verify':
        summarize(pd.read_csv(OUTPUT))
    else:
        measure(phase)
