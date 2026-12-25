from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_policy import HOME


PREDICTIONS = ('base', 'second', 'harmony', 'si_harmony')


def margins(phase):
    folder = HOME.parent / 'capacity' / phase
    records = pd.read_csv(folder / 'records.csv').query('workers == 2').set_index('group')
    results = pd.read_csv(folder / 'outcomes.csv').query("workers == 2 and method == 'region'")
    assert records.index.is_unique and records.shots.eq(records['last'] - records['first'] + 1).all()
    assert set(records.index) == set(results.group)
    assert (results.failed == results.wrong + results.miss).all()
    rows = []
    for deadline, part in results.groupby('deadline'):
        if not np.isfinite(deadline):
            continue
        grouped = part.groupby('group')[['shots', 'failed']].sum().reindex(records.index)
        assert (grouped.shots == 2 * records.shots).all()
        target = int(grouped.failed.sum())
        for method in PREDICTIONS:
            errors = 2 * records[method]
            difference = grouped.failed - errors
            limit = int(difference.sum())
            assert limit == target - errors.sum()
            assert (errors <= grouped.shots).all()
            rows.append(dict(deadline=deadline, archived=method, shots=records.shots.sum(),
                             errors=records[method].sum(), requests=grouped.shots.sum(),
                             timed_failures=target, final_errors=errors.sum(),
                             margin=limit, share=limit / grouped.shots.sum(),
                             nonnegative_groups=(difference >= 0).sum(), groups=len(difference)))
    table = pd.DataFrame(rows)
    print(table[table.deadline == 63].to_string(index=False))
    if phase == 'series':
        assert table.requests.eq(3200000).all() and table.groups.eq(32).all()
        table.to_csv(HOME / 'delivery.csv', index=False)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    margins(parser.parse_args().phase)
