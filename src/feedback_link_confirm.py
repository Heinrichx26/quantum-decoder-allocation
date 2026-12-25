from argparse import ArgumentParser
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from feedback_link import HOME, SCALE, DEADLINE, capture, serve, weights
from feedback_link_check import maximum


def score(folder, phase):
    protocol = json.loads((folder/'protocol.json').read_text())
    assert sha256((folder/'streams.npz').read_bytes()).hexdigest() == protocol['trace_hash']
    cutoff = DEADLINE - round(pd.read_csv(HOME/'hardware.csv').set_index('rounds').loc[9,'overhead_max'] * SCALE)
    with np.load(folder/'streams.npz') as source:
        traces = {key:source[key] for key in source.files}
    rows = []
    for collection in (1, 2):
        units = sorted({name.split('/')[0] for group, name in protocol['jobs'] if group == collection})
        for pos in range(0, len(units), 2):
            for repeat in (0, 1):
                for method in protocol['methods'].values():
                    data = np.stack([traces[f'{method}_{collection}_{unit}_{basis}_{repeat}'] for unit in units[pos:pos+2]
                                     for basis in ('X', 'Z')], axis=1)
                    times, bits, truth = data[:,:,:2], data[:,:,2:4], data[:,:,4]
                    if method == 'single':
                        reference = truth.copy()
                    assert np.array_equal(reference, truth)
                    for service in (0, 15000000, 20000000, 25000000):
                        bound = maximum(times[:,:,0], cutoff, service)
                        for rule, label in [(5, 'immediate'), (8, 'slots')]:
                            chosen, sent, _, _, _ = serve(times, bits, service, rule, cutoff)
                            assert np.array_equal((chosen >= 0).sum(axis=1), bound)
                            if rule == 5:
                                original = chosen
                            elif not service:
                                assert np.array_equal(original, chosen)
                            assert np.array_equal(original >= 0, chosen >= 0)
                            missed = int((chosen < 0).sum())
                            failed = int((chosen != truth).sum())
                            rows.append(dict(collection=collection, pair=pos//2, repeat=repeat, method=method,
                                             service=service/SCALE, rule=label, requests=truth.size, sent=sent,
                                             wrong=failed-missed, miss=missed, failed=failed))
    data = pd.DataFrame(rows)
    data.to_csv(folder/'outcomes.csv', index=False)
    records = []
    for (collection, service), block in data.groupby(['collection', 'service']):
        matrix = block.groupby(['pair', 'rule', 'method'])[['requests','failed','wrong','miss','sent']].sum().unstack(['rule','method'])
        assert matrix.requests.eq(8*protocol['count']).all().all()
        draws = weights(len(matrix), length=2, trials=100 if phase=='smoke' else 20000)
        for method in protocol['methods'].values():
            first = matrix.failed['immediate'][method]
            last = matrix.failed.slots[method]
            denom = matrix.requests.slots[method].sum()
            gain = 1000*(first - last).to_numpy()/denom
            lower, upper = np.quantile(draws @ gain, [.025, .975])
            rival = matrix.failed.immediate
            contrast = (rival.to_numpy()-last.to_numpy()[:,None]) * 1000/denom
            other_low, other_high = np.quantile((draws @ contrast).min(axis=1), [.025, .975])
            records.append(dict(collection=collection, service=service, method=method, requests=denom,
                                immediate=first.sum(), slots=last.sum(), miss=matrix.miss.slots[method].sum(),
                                sent=matrix.sent.slots[method].sum(), gain=gain.sum(), lower=lower, upper=upper,
                                best=rival.sum().idxmin(), vs_best=contrast.sum(axis=0).min(),
                                best_low=other_low, best_high=other_high, wins=int((gain>0).sum()), pairs=len(matrix)))
    summary = pd.DataFrame(records)
    summary.to_csv(folder/'summary.csv', index=False)
    print(summary.query('service==2').round(3).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions')
    destination = HOME / ('link_confirm_' + args.phase)
    destination.mkdir(exist_ok=True)
    if not args.offline:
        capture(args.phase, destination, confirm=True)
    score(destination, args.phase)
