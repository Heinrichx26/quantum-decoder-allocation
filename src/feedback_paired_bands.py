"""Validate the comparisons used in the text from the saved paired observations."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_stats import HOME, weights


def paired_load(smoke):
    folder = HOME / ('load_comparison_smoke' if smoke else 'load_comparison')
    df = pd.read_csv(folder / 'paired.csv')
    out = []
    comparisons = []
    for collection, group in df.groupby('collection'):
        index = ['acquisition', 'budget', 'period']
        methods = ['fixed', 'conditional', 'one', 'updated', 'self', 'lookahead', 'guard', 'blind']
        grouped = group.groupby(index)
        if not grouped.size().eq(4).all() or group.duplicated(index + ['repeat', 'basis']).any():
            raise ValueError('Each acquisition needs both orders and bases')
        units = sorted(group.acquisition.unique())
        periods = [8,11,14] if smoke else list(range(8,15))
        budgets = [11,22,63]
        cells = pd.MultiIndex.from_product([units,budgets,periods])
        raw = grouped[methods + ['shots']].sum().reindex(cells)
        if raw.isna().any().any() or raw.shots.nunique() != 1:
            raise ValueError('Unbalanced acquisition sizes')
        n = len(units)
        if not smoke and n != {1:16,2:34}[collection]:
            raise ValueError('Incomplete collection')
        draws = weights(n, length=1 if smoke else 4, trials=200 if smoke else 20000,
                        seed=83405 + int(collection))
        shape = (n, len(budgets), len(periods))
        losses = {key: raw[key].to_numpy().reshape(shape) * (1000/raw.shots.iloc[0]) for key in methods}
        for policy in ['one', 'updated']:
            gain = np.stack([losses[ref]-losses[policy] for ref in ['fixed','conditional']], axis=-1)
            means = gain.mean(axis=0)
            boot = (draws @ gain.reshape(n,-1)/n).reshape(-1,*means.shape)
            width = np.quantile(np.abs(boot-means).max(axis=(1,2,3)),.95)
            for j,budget in enumerate(budgets):
                for k,period in enumerate(periods):
                    delta = means[j,k].min()
                    comparisons.append(dict(collection=int(collection), budget=budget, period=period,
                                            policy=policy, gain=delta, lower=delta-width, upper=delta+width))
        nominal = raw.xs((22,11),level=(1,2)).sum()
        out.append(dict(collection=int(collection), n=int(nominal.shots),
                        horizon_gain=int(nominal['self']-nominal.lookahead),
                        short_gain=int(nominal['self']-nominal.one),
                        threshold_gain=int(min(nominal.fixed,nominal.conditional)-nominal.one)))
    bands = pd.DataFrame(comparisons)
    one = bands[bands.policy=='one'].reset_index(drop=True)
    saved = pd.read_csv(folder/'thresholds.csv')
    if len(one)!=len(saved):
        raise ValueError('Mismatched period grid')
    for col in ['collection','budget','period','gain','lower','upper']:
        np.testing.assert_allclose(one[col], saved[col], atol=1e-9)
    print('Reproduced paired bands',len(one), 'observations',len(df))
    return folder, out, bands


def check_counts():
    stage = HOME/'weighted_series'
    data = pd.read_csv(stage/'outcomes.csv')
    if not (data.wrong+data.miss==data.failed).all():
        raise ValueError('Failure decomposition')
    selected = data[data.collection.isin([1,2])]
    methods = ['plain','prefix','queue','fixed','conditional','one','guard',
               'native','correlated','progressive','adaptive','expanded','reduced']
    totals = selected.groupby(['collection','budget','method'])[['failed','wrong','miss','shots']].sum()
    failures = totals.failed.unstack()
    np.testing.assert_array_equal(failures[methods].min(axis=1), [7276,5954,4938,25830,22675,18732])
    np.testing.assert_array_equal(failures.weighted,[6684,5742,4856,22812,19762,17957])
    for c,delta in [(1,[653,-61]),(2,[3346,-328])]:
        block = totals.loc[(c,11)]
        if block.shots.nunique()!=1:
            raise ValueError('Unmatched exposure across policies')
        np.testing.assert_array_equal((block.loc['adaptive']-block.loc['weighted'])[['wrong','miss']],delta)
    peer = pd.read_csv(stage/'peer_checks.csv')
    if peer.duplicated(['group','method']).any() or not (peer.reference-peer.proposed==peer.repairs-peer.reversals).all():
        raise ValueError('Invalid peer records')
    common = peer.groupby('method').sum(numeric_only=True)
    if common.loc['hamld','shots']!=10328 or not common.drop('hamld').shots.eq(56000).all():
        raise ValueError('Invalid prediction count')
    source = pd.read_csv(HOME.parent/'tickets'/'held'/'outcomes.csv')
    held = source.query('deadline==63 and method in ["prefix","region"]')
    keys = ['distance','workers','group','first','repeat']
    paired = held.pivot(index=keys,columns='method',values=['shots','failed','wrong','miss'])
    np.testing.assert_array_equal(paired.shots.prefix,paired.shots.region)
    diff = (paired.failed.prefix-paired.failed.region).groupby(level=0).sum()
    np.testing.assert_array_equal(diff,[2992,408,1])
    if paired.shots.prefix.sum()!=1680000:
        raise ValueError('Incorrect cross-distance exposure')
    print('Controls, paired decoder predictions and transfer counts agree')
    print(held.query('method=="prefix" and repeat==0').groupby(['distance','first','shots']).size())
    print(failures[['weighted','raw','single','managed','dense']].to_string())


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke','series'])
    smoke = parser.parse_args().phase=='smoke'
    folder, summary, bands = paired_load(smoke)
    check_counts()
    print(summary)
    bands.to_csv(folder/'paired_bands.csv',index=False)
