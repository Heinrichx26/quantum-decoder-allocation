"""Find all nondominated waiting costs for each of the eight fixed policies."""
from argparse import ArgumentParser
from itertools import combinations

import numpy as np
import pandas as pd

from feedback_policy import HOME
from feedback_stats import weights


PERIOD_TICKS = 110


def active_ranges(errors, delay_ticks):
    # Minimize E + price * J / period, subject to price >= 0.
    prices = []
    for i in range(len(errors)):
        lower = 0.0
        upper = np.inf
        for j in range(len(errors)):
            excess = int(errors[i]) - int(errors[j])
            saved = int(delay_ticks[j]) - int(delay_ticks[i])
            if saved > 0:
                lower = max(lower, PERIOD_TICKS * excess / saved)
            elif saved < 0:
                upper = min(upper, PERIOD_TICKS * excess / saved)
            elif excess > 0:
                upper = -1.0
                break
        if upper >= lower:
            prices.append((i, lower, upper))
    return prices


def verify_ranges(errors, delay_ticks, ranges):
    crossings = {0.0}
    for i, j in combinations(range(len(errors)), 2):
        if delay_ticks[i] != delay_ticks[j]:
            price = PERIOD_TICKS * (errors[i] - errors[j]) / (delay_ticks[j] - delay_ticks[i])
            if price > 0:
                crossings.add(price)
    endpoints = sorted(crossings)
    test = [*endpoints, endpoints[-1] + 1.0]
    test.extend((x + y) / 2 for x, y in zip(endpoints, endpoints[1:]))
    for price in test:
        cost = errors + price * delay_ticks / PERIOD_TICKS
        actual = set(np.flatnonzero(np.isclose(cost, cost.min(), rtol=1e-13, atol=1e-9)))
        predicted = {i for i, low, high in ranges if low <= price <= high}
        if predicted != actual:
            raise ValueError(f'Incorrect envelope at {price}: {predicted}, {actual}')


def main(smoke):
    folder = HOME / ('branch_smoke' if smoke else 'branch_series')
    paired = pd.read_csv(folder / 'paired.csv')
    paired['errors'] = paired.wrong + paired.late_wrong
    aggregate = paired.query('slots>0').groupby(['collection', 'budget', 'slots', 'acquisition', 'method'])
    if not aggregate.size().eq(4).all():
        raise ValueError('Incomplete paired blocks')
    data = aggregate[['errors', 'delay', 'requests']].sum()
    output, selections = [], []
    if smoke:
        for errors, delays in [([3, 1, 2], [0, 4, 1]), ([1, 1, 2], [7, 7, 7]),
                               ([3, 1, 2], [1, 3, 2]), ([2, 2, 2], [4, 1, 3])]:
            errors, delays = np.array(errors), np.array(delays)
            verify_ranges(errors, delays, active_ranges(errors, delays))
    for (collection, budget, slots), group in data.groupby(level=[0, 1, 2]):
        panel = group.unstack('method')
        if panel.isna().any().any() or panel.requests.shape[1] != 8 or panel.requests.to_numpy().std() != 0:
            raise ValueError('Missing observations or unequal exposure')
        methods = panel.errors.columns.to_list()
        errors = panel.errors.to_numpy().sum(axis=0)
        delays = panel.delay.to_numpy().sum(axis=0)
        ranges = active_ranges(errors, delays)
        verify_ranges(errors, delays, ranges)
        key = dict(collection=collection, budget=budget, slots=slots)
        for i, low, high in ranges:
            output.append(dict(**key, method=methods[i], errors=errors[i], delay_ticks=delays[i],
                               min_price=low, max_price=high))
        draws = weights(len(panel), length=1 if smoke else 4,
                        trials=200 if smoke else 20000, seed=19027 + int(collection))
        e_draws = draws @ panel.errors.to_numpy()
        j_draws = draws @ panel.delay.to_numpy()
        for price in [0.0, 0.1, 0.5, 1.0]:
            sampled = e_draws + price / PERIOD_TICKS * j_draws
            best = sampled.min(axis=1)
            values = errors + price / PERIOD_TICKS * delays
            for i, method in enumerate(methods):
                selections.append(dict(**key, method=method, price=price, cost=values[i],
                                       excess=values[i]-values.min(),
                                       fraction_best=np.mean(np.isclose(sampled[:, i], best, rtol=1e-13))))
    frontier = pd.DataFrame(output).sort_values(['collection','budget','slots','min_price'])
    frontier.to_csv(folder / 'frontier.csv', index=False)
    choices = pd.DataFrame(selections)
    choices.to_csv(folder / 'selection.csv', index=False)
    print(frontier.query('slots in [1, 6] or (budget==22 and slots==2)').round(6).to_string(index=False))
    print(choices.query('budget==63 and slots==6 and excess==0').round(6).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    main(parser.parse_args().phase == 'smoke')
