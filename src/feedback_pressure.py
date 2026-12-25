"""Two-worker release-period sensitivity on recorded stage profiles."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd
from numba import njit

from feedback_dispatch import advance, events, replace, rules
from feedback_policy import HOME, profile, solve
from feedback_stats import weights

PERIODS = range(8, 15)
BUDGETS = (11, 22, 63)


@njit(cache=True)
def paired(times, errors, classes, budget, original, revised, tick):
    base_low = base_high = low = high = 0
    before = after = current = 0
    for i in range(len(times)):
        base_low, base_high, credit = advance(i, base_low, base_high, times, errors, classes, budget*10, original, tick)
        _, _, same_start = advance(i, low, high, times, errors, classes, budget*10, original, tick)
        low, high, actual = advance(i, low, high, times, errors, classes, budget*10, revised, tick)
        before += credit
        after += actual
        current += actual - same_start
    return len(times)-before, len(times)-after, current, after-before-current


def check():
    rng = np.random.default_rng(92443)
    for trial in range(126):
        count = 24
        budget = BUDGETS[trial % 3]
        tick = 10 * PERIODS[trial % len(PERIODS)]
        times = np.cumsum(rng.integers(0, 26, (count, 3))*10, axis=1).astype(np.int32)
        errors = rng.integers(0, 2, times.shape).astype(bool)
        groups = rng.integers(0, 4, count, dtype=np.uint8)
        tables = rng.integers(0, 2, (2, 2, 12, budget+1), dtype=np.uint8)
        tables[..., -1] = 0
        args = times, errors, groups, budget, *tables, tick
        observed = paired(*args)
        assert observed == replace(*args)[:4]
        scores = np.array([events(times, errors, groups, budget*10, *tables, i, tick) for i in range(count+1)])
        change = np.diff(scores, axis=0)
        assert observed == (count-scores[0].sum(), count-scores[-1].sum(), np.trace(change), np.triu(change, 1).sum())
    print('126 event paths, 3024 individual changes agree')


def evaluate(phase):
    smoke = phase == 'smoke'
    if smoke:
        check()
    folder = HOME / ('pressure_' + phase)
    folder.mkdir(exist_ok=True)
    fits = json.loads((HOME/'fit_series'/'limits.json').read_text())
    calibration = HOME/'calibrate'/'observations.npz'
    with np.load(calibration) as archive:
        model = profile(archive['observations'])
        train = {key.split('/')[0] for key in archive['groups']}
    reference = pd.read_csv(HOME/'dispatch.csv').query('baseline=="self" and policy=="one"')
    original = {budget: rules(budget, fits) for budget in BUDGETS}
    revised = {(b, gap): solve(model, b, gap, 2, 2)[0] for b in BUDGETS for gap in PERIODS}
    rows = []
    for collection, source in [(1, HOME/'common'/'series'), (2, HOME/'holdout_series')]:
        paths = sorted(source.glob('sample*.npz'))
        assert len(paths) == {1:32, 2:68}[collection]
        for path in paths[:4] if smoke else paths:
            unit, _, basis, _ = path.stem.split('-')
            assert collection == 2 or unit not in train
            with np.load(path) as f:
                ends, errors, groups = f['end'], f['errors'], f['classes']
            assert ends.shape == (2,len(groups),3) and (np.diff(ends,axis=2)>=0).all()
            assert len(groups) == {1:50000, 2:5000}[collection]
            for repeat, times in enumerate(ends):
                for budget, tables in original.items():
                    assert np.array_equal(tables['one'], revised[budget,11])
                    for gap in PERIODS:
                        for name, table in [('fixed_period',tables['one']), ('updated_period',revised[budget,gap])]:
                            args = times, errors, groups, budget, tables['self'], table, gap*10
                            base, actual, now, later = paired(*args)
                            assert base-actual == now+later
                            if smoke:
                                assert (base, actual, now, later) == replace(*args)[:4]
                            rows.append(dict(collection=collection, profile=path.stem, unit=unit, basis=basis,
                                             repeat=repeat, budget=budget, period=gap, rule=name, shots=len(times),
                                             reference=base, actual=actual, current=now, later=later, net=base-actual))
    frame = pd.DataFrame(rows)
    key = ['collection','profile','repeat','budget']
    assert not frame.duplicated(key+['period','rule']).any()
    nominal = frame.query('period==11 and rule=="updated_period"')
    prior = nominal.merge(reference, on=key, validate='one_to_one', suffixes=('', '_prior'))
    assert len(prior)==len(nominal) and (smoke or len(prior)==len(reference))
    for field in ['reference','actual','current','later','shots']:
        assert prior[field].eq(prior[field+'_prior']).all()
    records = []
    for (collection, budget, name), block in frame.groupby(['collection','budget','rule']):
        values = block.pivot_table(index='unit',columns='period',values='net',aggfunc='sum')
        draws = weights(len(values), length=1 if smoke else 4, trials=100 if smoke else 20000)
        denom = block.query('period==11').shots.sum()
        totals = block.groupby('period')[['shots','current','later','net','reference','actual']].sum()
        assert totals.shots.eq(denom).all() and values.notna().all().all()
        boot = (draws @ values.to_numpy()) * (1000/denom)
        minimum = np.quantile(boot.min(axis=1), [.025,.975])
        for index, period in enumerate(values.columns):
            lower,upper = np.quantile(boot[:,index], [.025,.975])
            records.append(dict(collection=collection,budget=budget,rule=name,period=period,
                                **totals.loc[period].to_dict(), gain=1000*totals.net[period]/denom,
                                lower=lower,upper=upper,min_lower=minimum[0],min_upper=minimum[1]))
    summary = pd.DataFrame(records)
    frame.to_csv(folder/'outcomes.csv',index=False)
    summary.to_csv(folder/'summary.csv',index=False)
    protocol = dict(periods=list(PERIODS), budgets=BUDGETS, baseline='current request only', horizon=2,
                    bootstrap_trials=len(draws), block_length=1 if smoke else 4, seed=83405,
                    calibration=sha256(calibration.read_bytes()).hexdigest(),
                    implementation=sha256(Path(__file__).read_bytes()).hexdigest())
    (folder/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print('Matched original rows',len(prior))
    print(summary.query('budget==22').pivot(index=['collection','rule'],columns='period',values='gain').round(3).to_string())
    print(summary.groupby(['collection','budget','rule'])[['gain','min_lower','min_upper']].min().round(3).to_string())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['smoke','series'])
    if not __debug__:
        raise RuntimeError('Enable validation assertions')
    evaluate(parser.parse_args().phase)
