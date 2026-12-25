"""Compare fixed policies on shared traces and certify the effect of truncating lookahead."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_policy import HOME, profile, solve
from feedback_stats import weights


POLICIES = ['self', 'fixed', 'conditional', 'one', 'lookahead', 'guard', 'blind']


def horizon_test(model, budget):
    # Bound changes in optional-stage advantages when the continuation value changes.
    first, middle, last = model
    limit = budget + 8 * 22
    future = np.zeros(limit + 1)
    ages = np.arange(budget + 1)
    records = []
    for depth in range(1, 9):
        if depth == 2:
            short_future = future.copy()
        for gap in ([1, 2] if depth in (2, 8) else [2]):
            def release(age):
                return np.clip(age - gap * 11, 0, limit)

            def evaluate(law, next_value, next_bound):
                cost, state, mass, reward = law
                end = ages[:, None] + cost
                complete = end <= budget
                arrival = release(end)
                stop = release(ages)
                change = future[arrival] - future[stop, None]
                error = np.zeros_like(change)
                if depth == 8:
                    perturbation = future - short_future
                    error = np.abs(perturbation[arrival] - perturbation[stop, None])
                value = change + complete * reward
                if next_value is not None:
                    at = (state, np.minimum(end, budget))
                    value += complete * next_value[at]
                    error += complete * next_bound[at]
                return value @ mass, error @ mass

            def stage(laws, continuation, bound):
                values, errors = zip(*(evaluate(law, continuation, bound) for law in laws))
                values, errors = np.stack(values), np.stack(errors)
                values[:, -1] = errors[:, -1] = 0
                return values, errors

            local, tail_error = stage(last, None, None)
            second, head_error = stage(middle, np.maximum(local, 0), tail_error)
            if depth == 2:
                if gap == 1:
                    short = {}
                short[gap] = np.vstack((second, local))
            if depth == 8:
                long = np.vstack((second, local))
                bound = np.vstack((head_error, tail_error))
                if np.max(np.abs(short[gap] - long) - bound) > 1e-11:
                    raise ValueError('Horizon bound violated')
                a = short[gap] > 1e-12
                b = long > 1e-12
                np.testing.assert_array_equal(a, solve(model, budget, 11, 2, 2)[0][gap - 1])
                np.testing.assert_array_equal(b, solve(model, budget, 11, 2, 8)[0][gap - 1])
                stable = np.abs(short[gap] - 1e-12) > bound + 1e-11
                if (stable & (a != b)).any():
                    raise ValueError('Inconsistent action certificate')
                records.append(dict(budget=budget, gap=gap, active=12*budget,
                                    certified=int(stable[:, :-1].sum()), same=int((a[:, :-1]==b[:, :-1]).sum())))
        cost, state, mass, reward = first
        end = ages[:, None] + cost
        option = np.maximum(0, second[state, np.minimum(end, budget)])
        active = (future[release(end)] + (end <= budget) * (reward + option)) @ mass
        expired = future[release(np.arange(budget, limit + 1))]
        future = np.concatenate((active[:-1], expired))
    return records


def summarize(folder, smoke):
    pairs = pd.read_csv(folder / 'paired.csv')
    periods = [8, 11, 14] if smoke else list(range(8, 15))
    trials = 200 if smoke else 20000
    rows, worst = [], []
    for collection, frame in pairs.groupby('collection'):
        units = sorted(frame.acquisition.unique())
        count = len(units)
        expected = 2 if smoke else {1: 16, 2: 34}[collection]
        if count != expected or frame.duplicated(['profile','repeat','period','budget']).any():
            raise ValueError('Invalid units or duplicate requests')
        grouped = frame.groupby(['acquisition','budget','period'])
        keys = pd.MultiIndex.from_product([units, [11,22,63], periods])
        block = grouped[POLICIES + ['shots']].sum().reindex(keys)
        if block.isna().any().any() or not grouped.size().eq(4).all() or block.shots.nunique() != 1:
            raise ValueError('Unbalanced paired profiles')
        rates = block[POLICIES].to_numpy().reshape(count,3,len(periods),-1) * (1000 / block.shots.iloc[0])
        # For either threshold rule, a positive difference favors one successor.
        gains = rates[:, :, :, 1:3] - rates[:, :, :, 3:4]
        estimate = gains.mean(axis=0)
        resample = weights(count, length=1 if smoke else 4, trials=trials, seed=83405+int(collection))
        draws = (resample @ gains.reshape(count, -1) / count).reshape(trials, *estimate.shape)
        width = np.quantile(np.max(np.abs(draws - estimate), axis=(1,2,3)), .95)
        means = rates.mean(axis=0)
        for j, budget in enumerate([11,22,63]):
            regret = (means[j] - means[j].min(axis=1, keepdims=True)).max(axis=0)
            worst.append(dict(collection=collection,budget=budget,**dict(zip(POLICIES,regret))))
            for k, period in enumerate(periods):
                gain = estimate[j, k].min()
                rows.append(dict(collection=collection, budget=budget, period=period,
                                 vs_fixed=estimate[j,k,0], vs_conditional=estimate[j,k,1],
                                 gain=gain, lower=gain-width, upper=gain+width,
                                 **dict(zip(POLICIES,means[j,k]))))
    summary = pd.DataFrame(rows)
    summary.to_csv(folder / 'thresholds.csv',index=False)
    regret = pd.DataFrame(worst)
    regret.to_csv(folder / 'regret.csv',index=False)
    print('Maximum excess per thousand over all periods')
    print(regret.round(3).to_string(index=False))
    print('Three operating points by deadline')
    print(summary.query('period in [8,11,14]')[['collection','budget','period','gain','lower','upper']].round(3).to_string(index=False))
    with np.load(HOME / 'calibrate' / 'observations.npz') as data:
        model = profile(data['observations'])
    checks = pd.DataFrame([row for b in ([11] if smoke else [11,22,63]) for row in horizon_test(model,b)])
    checks.to_csv(folder / 'horizon.csv',index=False)
    print(checks.to_string(index=False))
    peer = pd.read_csv(HOME / 'weighted_series' / 'peer_checks.csv')
    if peer.duplicated(['method','group']).any() or not (peer.reference-peer.proposed == peer.repairs-peer.reversals).all():
        raise ValueError('Invalid paired decoder counts')
    totals = peer.groupby('method').sum(numeric_only=True)
    if totals.loc['hamld','shots'] != 10328 or not totals.drop('hamld').shots.eq(56000).all():
        raise ValueError('Decoder overlap differs from design')
    totals.to_csv(folder / 'peers.csv')
    contrast = pd.read_csv(HOME / 'weighted_series' / 'outcomes.csv')
    if not (contrast.wrong+contrast.miss==contrast.failed).all():
        raise ValueError('Inconsistent timed failure counts')
    subset = contrast[contrast.collection.isin([1,2])]
    groups = subset.groupby(['collection','budget','method'])[['shots','failed','wrong','miss']].sum()
    controls = ['plain','prefix','queue','fixed','conditional','one','guard','native','correlated','progressive','adaptive','expanded','reduced']
    counts = groups.failed.unstack()
    counts['best_control'] = counts[controls].min(axis=1)
    counts['net'] = counts.best_control - counts.weighted
    counts.to_csv(folder / 'timed.csv')
    print(counts[['best_control','weighted','net','raw','single']].to_string())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke','series'])
    smoke = parser.parse_args().phase == 'smoke'
    summarize(HOME / ('load_comparison_smoke' if smoke else 'load_comparison'), smoke)
