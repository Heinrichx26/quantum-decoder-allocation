from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd
from numba import njit

from feedback_policy import HOME, profile, solve


def observations(records):
    times = np.rint(10 * np.cumsum(records[:, :3], axis=1)).astype(np.int64)
    times = (times + 5) // 10
    correct = 1 - records[:, 3:6].astype(np.int64)
    bucket = np.searchsorted([12, 18, 24], records[:, 6], side='right')
    second = 4 + 2 * bucket + (correct[:, 0] != correct[:, 1])
    assert (np.diff(times, axis=1) >= 0).all() and (times >= 0).all()
    return np.column_stack((times[:, 0], bucket, times[:, 1], second, times[:, 2], correct))


def aggregate(raw):
    keys, inverse, weights = np.unique(raw[:, :5], axis=0, return_inverse=True, return_counts=True)
    outcomes = np.zeros((len(keys), 3), dtype=np.int64)
    np.add.at(outcomes, inverse.reshape(-1), raw[:, 5:])
    cells = np.ascontiguousarray(np.column_stack((keys, weights, outcomes)))
    assert cells[:, 5].sum() == len(raw)
    assert np.array_equal(cells[:, 6:].sum(axis=0), raw[:, 5:].sum(axis=0))
    return cells


@njit(cache=True)
def backups(cells, bias, period, budget, table, optimize):
    result = np.empty_like(bias)
    count = cells[:, 5].sum()
    for age in range(budget):
        sum_best = 0.
        first = 0.
        second = 0.
        third = 0.
        after_first = 0.
        for index in range(len(cells)):
            record = cells[index]
            end1, end2, end3 = age + record[0], age + record[2], age + record[4]
            credit1 = record[6] if end1 <= budget else 0
            credit2 = record[7] if end2 <= budget else credit1
            credit3 = record[8] if end3 <= budget else credit2
            first += credit1 + record[5] * bias[max(0, end1 - period)]
            second += credit2 + record[5] * bias[max(0, end2 - period)]
            third += credit3 + record[5] * bias[max(0, end3 - period)]
            close_first = index + 1 == len(cells)
            if not close_first:
                following = cells[index + 1]
                close_first = following[0] != record[0] or following[1] != record[1]
            if close_first or following[2] != record[2] or following[3] != record[3]:
                take3 = end2 < budget and (third > second if optimize else table[record[3], end2] != 0)
                after_first += third if take3 else second
                second = 0.
                third = 0.
            if close_first:
                take2 = end1 < budget and (after_first > first if optimize else table[record[1], end1] != 0)
                sum_best += after_first if take2 else first
                first = 0.
                after_first = 0.
        result[age] = sum_best / count
    for age in range(budget, len(bias)):
        result[age] = bias[max(0, age - period)]
    return result


def long_run(cells, period, budget):
    size = int(budget + cells[:, 4].max())
    bias = np.zeros(size)
    empty = np.zeros((1, 1), dtype=np.uint8)
    for iteration in range(1, 2001):
        updated = backups(cells, bias, period, budget, empty, True)
        residual = updated - bias
        if np.ptp(residual) < 1.e-10:
            return bias, residual.min(), residual.max(), iteration
        bias = updated - updated[0]
    raise ArithmeticError('Residual interval failed to close')


def transition(raw, period, budget, table):
    size = int(budget + raw[:, 4].max())
    ages = np.arange(size)
    matrix = np.zeros((size, size))
    credit = np.zeros(size)
    matrix[ages[budget:], np.maximum(0, ages[budget:] - period)] = 1
    endpoints = raw[:, [0, 2, 4]]
    index = np.arange(len(raw))
    for age in range(budget):
        times = age + endpoints
        second = table[raw[:, 1], np.minimum(times[:, 0], budget)]
        third = table[raw[:, 3], np.minimum(times[:, 1], budget)]
        depth = second * (1 + third)
        next_age = np.maximum(0, times[index, depth] - period)
        matrix[age] = np.bincount(next_age, minlength=size) / len(raw)
        eligible = np.minimum(depth, (times <= budget).sum(axis=1) - 1)
        credit[age] = np.mean((eligible >= 0) * raw[index, 5 + np.maximum(0, eligible)])
    assert np.max(np.abs(matrix.sum(axis=1) - 1)) < 1.e-12
    equation = matrix.T - np.eye(size)
    equation[-1] = 1
    target = np.zeros(size)
    target[-1] = 1.
    stationary = np.linalg.solve(equation, target)
    assert stationary.min() > -1.e-11 and abs(stationary.sum() - 1) < 1.e-11
    assert np.max(abs(stationary @ matrix - stationary)) < 1.e-11
    return matrix, credit, stationary


def controllers(records, workers, budget, fixed):
    model = profile(records)
    tick = np.arange(budget + 1)
    tables = {'plain': np.zeros((12, budget + 1), dtype=np.uint8)}
    for horizon, label in [(1, 'self'), (2, 'one'), (8, 'lookahead')]:
        tables[label] = solve(model, budget, 11, workers, horizon)[0][-1]
    guard = tables['lookahead'].copy()
    guard[:4, (workers + 1) * 11:] = 0
    guard[4:, workers * 11:] = 0
    tables['guard'] = guard
    tables['fixed'] = (tick < np.array(fixed['fixed'])[:, None]).astype(np.uint8)
    tables['conditional'] = (tick < np.array(fixed['conditional'])[:, None]).astype(np.uint8)
    assert all(not table[:, -1].any() for table in tables.values())
    return tables


def check_small():
    random = np.random.default_rng(86402)
    for trial in range(24):
        budget = 1 + trial % 6
        period = 2 + trial % 5
        records = np.column_stack((random.integers(0, 6, (96, 3)), random.integers(0, 2, (96, 3)),
                                   random.integers(0, 30, 96)))
        raw = observations(records)
        cells = aggregate(raw)
        bias = random.normal(size=budget + raw[:, 4].max())
        table = random.integers(0, 2, (12, budget + 1), dtype=np.uint8)
        table[:, -1] = 0
        greedy = backups(cells, bias, period, budget, table, True)
        for age in range(budget):
            first_nodes = {}
            for record in raw:
                pay = []
                recent = 0
                for stage in range(3):
                    end = age + record[stage * 2]
                    if end <= budget:
                        recent = record[5 + stage]
                    pay.append(recent + bias[max(0, end - period)])
                first, children = first_nodes.setdefault(tuple(record[:2]), [[], {}])
                first.append(pay[0])
                child = children.setdefault(tuple(record[2:4]), np.zeros(2))
                child += pay[1:]
            value = 0.
            for key, (first, children) in first_nodes.items():
                continuation = sum(max(node) if age + target[0] < budget else node[0]
                                   for target, node in children.items())
                value += max(sum(first), continuation) if age + key[0] < budget else sum(first)
            assert abs(value / len(raw) - greedy[age]) < 1.e-11
        matrix, credit, _ = transition(raw, period, budget, table)
        assert np.allclose(backups(cells, bias, period, budget, table, False),
                           matrix @ bias + credit, atol=1.e-11, rtol=0)
    print('Independent prefix trees and policy matrices agree on 24 small profiles')


def compare(stage):
    smoke = stage == 'smoke'
    with np.load(HOME / 'calibrate' / 'observations.npz') as data:
        records = data['observations'][:10000 if smoke else 160000]
    settings = [(2, 11)] if smoke else [(workers, budget) for workers in (1, 2) for budget in (11, 22, 63)]
    fits = json.loads((HOME / ('fit_' + stage) / 'limits.json').read_text())
    raw = observations(records)
    cells = aggregate(raw)
    rows = []
    for workers, budget in settings:
        period = 11 * workers
        bias, lower, upper, iterations = long_run(cells, period, budget)
        tables = controllers(records, workers, budget, fits[f'{workers}:{budget}'])
        for method, table in tables.items():
            matrix, credit, stationary = transition(raw, period, budget, table)
            evaluated = backups(cells, bias, period, budget, table, False)
            assert abs(matrix @ bias + credit - evaluated).max() < 1.e-10
            rate = stationary @ credit
            assert rate <= upper + 1.e-11
            loss = stationary @ (backups(cells, bias, period, budget, table, True) - evaluated)
            assert lower - 1.e-11 <= rate + loss <= upper + 1.e-11
            rows.append(dict(workers=workers, budget=budget, method=method, shots=len(raw),
                             cells=len(cells), iterations=iterations, lower=lower, upper=upper,
                             reward=rate, gap_per_1000=1000 * (upper - rate)))
    frame = pd.DataFrame(rows)
    print(frame.groupby(['workers', 'budget'])[['lower', 'upper', 'cells', 'iterations']].first().to_string())
    print(frame.pivot(index=['workers', 'budget'], columns='method', values='gap_per_1000').round(5).to_string())
    if not smoke:
        frame.to_csv(HOME / 'average.csv', index=False)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=['smoke', 'series'])
    phase = parser.parse_args().stage
    if phase == 'smoke':
        check_small()
    compare(phase)
