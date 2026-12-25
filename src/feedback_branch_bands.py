"""Simultaneous paired uncertainty for release rates and error/waiting costs."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_branch import BUDGETS, PERIOD
from feedback_stats import HOME, weights


def paired_blocks(block, column):
    matrix = block.pivot(index='acquisition', columns='method', values=column)
    if matrix.isna().any().any() or matrix.shape[1] != 8:
        raise ValueError('Missing paired samples')
    return matrix


def whitened_norm(draws, covariance):
    # Project onto the support of the bootstrap covariance, including tied policies.
    values, axes = np.linalg.eigh(covariance)
    keep = values > max(0, values.max() * 1e-13)
    scaled = (draws @ axes[:, keep]) / np.sqrt(values[keep])
    return np.linalg.norm(scaled, axis=1)


def analyze(smoke):
    folder = HOME / ('branch_smoke' if smoke else 'branch_series')
    data = pd.read_csv(folder / 'paired.csv').query('slots > 0').copy()
    data['correct'] = data.requests - data.wrong - data.late
    data['effective_errors'] = data.wrong + data.late_wrong
    data['periods'] = data.delay / PERIOD
    reps = 200 if smoke else 20000
    max_rate = np.zeros(reps)
    max_cost = np.zeros(reps)
    rates, costs = [], []
    for collection, subset in data.groupby('collection'):
        units = subset.acquisition.nunique()
        sample = weights(units, length=1 if smoke else 4, trials=reps, seed=19027 + int(collection))
        if set(subset.budget) != set(BUDGETS):
            raise ValueError('Unexpected deadlines')
        for (budget, slots), group in subset.groupby(['budget', 'slots']):
            by_unit = group.groupby(['acquisition', 'method'])
            if not by_unit.size().eq(4).all():
                raise ValueError('Expected two execution orders and two bases')
            block = by_unit.sum(numeric_only=True).reset_index()
            correct = paired_blocks(block, 'correct')
            elapsed = paired_blocks(block, 'elapsed')
            draws = np.vstack((np.ones(units), sample))
            throughput = {}
            for policy in ('one', 'self', 'conditional'):
                successful = draws @ correct[policy].to_numpy()
                ticks = draws @ elapsed[policy].to_numpy()
                throughput[policy] = 10000 * successful / ticks
            for policy in ('self', 'conditional'):
                diff = throughput['one'] - throughput[policy]
                se = diff[1:].std(ddof=1)
                if se > 0:
                    max_rate = np.maximum(max_rate, np.abs(diff[1:] - diff[0]) / se)
                rates.append(dict(collection=collection, budget=budget, slots=slots,
                                  reference=policy, gain=diff[0], se=se))
            if (budget, slots) != (63, 6):
                continue
            exposure = paired_blocks(block, 'requests')
            if np.ptp(exposure.to_numpy()) != 0:
                raise ValueError('Unequal sample sizes')
            size = exposure.one.sum() / 1000
            errors = paired_blocks(block, 'effective_errors')
            periods = paired_blocks(block, 'periods')
            for policy in errors.columns.drop('one'):
                differences = np.column_stack((errors[policy] - errors.one,
                                               periods[policy] - periods.one)) / size
                gain = differences.sum(axis=0)
                centered = sample @ differences - gain
                covariance = np.cov(centered.T)
                radius = whitened_norm(centered, covariance)
                max_cost = np.maximum(max_cost, radius)
                costs.append(dict(collection=collection, reference=policy, errors=gain[0],
                                  periods=gain[1], var_errors=covariance[0, 0],
                                  cov=covariance[0, 1], var_periods=covariance[1, 1]))
    if len(rates) != 36 or len(costs) != 14:
        raise ValueError('Incomplete comparison family')
    result = pd.DataFrame(rates)
    result['radius'] = np.quantile(max_rate, .95)
    result['lower'] = result.gain - result.se * result.radius
    result['upper'] = result.gain + result.se * result.radius
    result.to_csv(folder / 'rate_bands.csv', index=False)
    estimates = pd.DataFrame(costs)
    estimates['radius'] = np.quantile(max_cost, .95)
    estimates.to_csv(folder / 'cost_bands.csv', index=False)
    print(result.groupby('reference').agg({'lower': 'min', 'upper': 'max', 'radius': 'first'}))
    print(result.query('budget==63 and slots==6').to_string(index=False))
    print(estimates.round(6).to_string(index=False))
    for price in [0, 0.1, 0.5, 1, 2, 3]:
        predicted = estimates.errors + price * estimates.periods
        variance = estimates.var_errors + 2 * price * estimates['cov'] + price ** 2 * estimates.var_periods
        margin = predicted - estimates.radius * np.sqrt(variance.clip(lower=0))
        print('Price', price, 'worst lower bound by set', margin.groupby(estimates.collection).min().to_dict())
    stored = pd.read_csv(folder / 'contrasts.csv').query('measure == "timely_per_ms"')
    check = result.merge(stored, on=['collection', 'budget', 'slots', 'reference'], validate='1:1')
    if len(check) != len(result):
        raise ValueError('Missing point estimates')
    np.testing.assert_allclose(check.gain_x, check.gain_y, atol=1e-10)
    frontier = pd.read_csv(folder / 'selection.csv').query('budget==63 and slots==6')
    for (collection, price), table in frontier.groupby(['collection', 'price']):
        count = data.query('collection==@collection and budget==63 and slots==6 and method=="one"').requests.sum()
        values = table.set_index('method').cost
        rows = estimates.query('collection==@collection').set_index('reference')
        actual = (values.loc[rows.index] - values.one) * 1000 / count
        np.testing.assert_allclose(rows.errors + price * rows.periods, actual, atol=1e-10)
    print('Verified 36 throughput contrasts and 14 cost functions')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    analyze(parser.parse_args().phase == 'smoke')
