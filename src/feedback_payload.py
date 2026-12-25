"""Compare payload choices at identical per-stream reservations and release offsets."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from feedback_calendar import calendar, batches, METHODS, LIMIT, SERVICE, SCALE, HOME, weights


def compare(data, guard):
    truth = data[:, :, 4]
    first_age, next_age = data[:, :, 0], data[:, :, 1]
    first_bit, next_bit = data[:, :, 2], data[:, :, 3]
    cutoff = LIMIT - guard
    first = np.where((first_age >= 0) & (first_age <= cutoff), first_bit, -1)
    revised = calendar(data, SERVICE, guard)
    assert np.array_equal(first < 0, revised < 0)
    changes = (first != revised)
    assert np.array_equal(changes, (next_age >= 0) & (next_age <= cutoff) & (next_bit != first_bit))
    healed = np.count_nonzero(changes & (revised == truth))
    harmed = np.count_nonzero(changes & (first == truth))
    assert healed + harmed == changes.sum()
    return dict(requests=truth.size, miss=int((first < 0).sum()),
                first_fail=int((first != truth).sum()), latest_fail=int((revised != truth).sum()),
                corrected=healed, reversed=harmed, net=healed - harmed)


def evaluate(phase):
    primary = HOME / ('link_' + phase)
    timed = pd.read_csv(primary / 'calendar_pairs.csv')
    entries = []
    for window in ('primary', 'later'):
        later = window == 'later'
        folder = HOME / ('link_confirm_' + phase) if later else primary
        for collection in (1, 2):
            for method in METHODS if later else ('weighted',):
                for pair_index, repeat, data in batches(folder, collection, method, later):
                    for guard in (0, SCALE // 10, SCALE // 4, SCALE // 2):
                        entries.append(dict(window=window, collection=collection, method=method,
                                            guard=guard / SCALE, pair=pair_index, repeat=repeat,
                                            **compare(data, guard)))
    keys = ['window', 'collection', 'method', 'guard']
    unit = keys + ['pair', 'repeat']
    observed = pd.DataFrame(entries)
    samples = observed.merge(timed, on=unit, suffixes=('', '_ref'), validate='one_to_one')
    assert len(samples) == len(timed) == len(observed)
    assert samples.requests.equals(samples.requests_ref) and samples.miss.equals(samples.miss_ref)
    assert samples.latest_fail.equals(samples.failed) and samples.net.equals(samples.first_fail - samples.latest_fail)
    assert (samples.requests - samples.miss == samples.packets).all()
    summaries = []
    trials = 100 if phase == 'smoke' else 20000
    for (window, collection), block in samples.groupby(['window', 'collection']):
        matrix = block.pivot_table(index='pair', columns=['method', 'guard'], values='net', aggfunc='sum')
        assert matrix.notna().all().all()
        design = weights(len(matrix), length=2, trials=trials, seed=92084 + collection)
        gains = matrix.sum().to_numpy()
        boot = design @ matrix.to_numpy()
        radius = np.quantile(np.abs(boot - gains).max(axis=1), 0.95)
        for index, (method, guard) in enumerate(matrix.columns):
            subset = block[(block.method == method) & (block.guard == guard)]
            totals = subset[['requests','packets','miss','first_fail','latest_fail','corrected','reversed','net']].sum()
            assert totals.net == gains[index]
            low, high = np.quantile(boot[:,index], [.025, .975])
            summaries.append(dict(window=window, collection=collection, method=method, guard=guard,
                                  **totals.to_dict(), lower=low, upper=high, joint_lower=gains[index]-radius,
                                  joint_upper=gains[index]+radius, positive_pairs=(matrix.iloc[:,index] > 0).sum()))
    report = pd.DataFrame(summaries)
    observed.to_csv(primary / 'payload_pairs.csv', index=False)
    report.to_csv(primary / 'payload.csv', index=False)
    protocol = dict(replicates=trials, block_pairs=2, seed_base=92084,
                    analysis_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    controls='first and latest at equal reservations, arrivals and cutoff',
                    simultaneous='all decoder and guard combinations within a window and collection')
    (primary / 'payload_protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf8')
    print(report.query('guard == 0 or window == "primary"').round(2).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    if not __debug__:
        raise RuntimeError('Enable validation assertions')
    evaluate(parser.parse_args().phase)
