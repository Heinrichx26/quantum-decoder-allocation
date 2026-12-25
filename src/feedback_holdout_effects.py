from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd

from feedback_average import controllers
from feedback_coupling import decompose
from feedback_policy import HOME
from feedback_stats import weights


PAIRS = [('fixed', 'guard'), ('self', 'one'), ('one', 'lookahead'),
         ('lookahead', 'guard'), ('self', 'lookahead')]


def compare(phase):
    directory = HOME / ('holdout_' + phase)
    protocol = json.loads((directory / 'protocol.json').read_text())
    assert (protocol['period'], protocol['workers']) == (11, 2)
    with np.load(HOME / 'calibrate' / 'observations.npz') as archive:
        training = archive['observations']
    fits = json.loads((HOME / 'fit_series' / 'limits.json').read_text())
    settings = {budget: controllers(training, 2, budget, fits[f'2:{budget}'])
                for budget in protocol['budgets']}
    records = []
    for group in protocol['samples']:
        path = directory / (group.replace('/', '-') + '.npz')
        with np.load(path) as archive:
            errors, classes, ends = archive['errors'], archive['classes'], archive['end']
        assert ends.shape == (2, protocol['last'] - protocol['first'] + 1, 3)
        for repeat, durations in enumerate(ends):
            for budget, tables in settings.items():
                failed = {}
                for base, target in PAIRS:
                    effects, reference, actual = decompose(durations, errors, classes, 2, budget,
                                                            tables[base], tables[target])
                    assert failed.setdefault(base, reference) == reference
                    assert failed.setdefault(target, actual) == actual
                    totals = effects.sum(axis=(0, 1))
                    current, later = totals[1] - totals[2], totals[3] - totals[4]
                    assert current + later == reference - actual
                    records.append(dict(group=group, acquisition=group.split('/')[0], repeat=repeat,
                                        budget=budget, baseline=base, policy=target, shots=len(durations),
                                        reference=reference, actual=actual, current=current, later=later,
                                        net=reference - actual, changes=totals[0], propagated=totals[5]))
    frame = pd.DataFrame(records)
    series = phase == 'series'
    live = pd.read_csv(directory / 'comparisons.csv').set_index(['budget', 'baseline', 'policy'])
    rows = []
    for design, subset in frame.groupby(['budget', 'baseline', 'policy']):
        paired = subset.groupby('acquisition')[['current', 'later', 'net', 'shots']].sum()
        assert len(paired) == (34 if series else 1) and (paired.current + paired.later == paired.net).all()
        assert paired.shots.sum() == live.loc[design, 'shots']
        counts = weights(len(paired), trials=20000 if series else 100)
        low, high = np.quantile(counts @ paired.net.to_numpy(), [.025, .975])
        rows.append(dict(budget=design[0], baseline=design[1], policy=design[2], shots=paired.shots.sum(),
                         current=paired.current.sum(), later=paired.later.sum(), net=paired.net.sum(),
                         low=low, high=high, wins=(paired.net > 0).sum(), timed_gain=live.loc[design, 'avoided']))
    report = pd.DataFrame(rows)
    print(report.round(1).to_string(index=False))
    if series:
        frame.to_csv(directory / 'effects.csv', index=False)
        report.to_csv(directory / 'effects_gain.csv', index=False)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    compare(parser.parse_args().phase)
