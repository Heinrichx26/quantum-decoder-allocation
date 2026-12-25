from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json

import numpy as np
import pandas as pd

from feedback_link import HOME, SCALE, DEADLINE, serve, weights


def exhaustive(phase):
    horizon = 6
    alphabet = (-1, 0, 1, 2, 3, 4, 5, 6, 7)
    width = 2 if phase == 'smoke' else 4
    release = np.array(list(product(alphabet, repeat=width)), dtype=np.int64)
    for service in (1, 2, 3, 4):
        times = np.stack([release, np.where(release < 0, -1, release + 1)], axis=2)
        bits = np.where(times >= 0, np.array([0, 1]), -1)
        first = np.where(release < 0, horizon + 1, release)
        feasible = np.zeros(len(first), dtype=int)
        for mask in product((False, True), repeat=width):
            size = sum(mask)
            if size:
                starts = horizon - np.arange(size-1, -1, -1) * service
                allowed = (np.sort(first[:, mask], axis=1) <= starts).all(axis=1)
                feasible[allowed] = np.maximum(feasible[allowed], size)
        scheduled = serve(times, bits, service, 8, horizon)[0]
        expected = np.argsort(np.argsort(first, axis=1, kind='stable'), axis=1) < feasible[:, None]
        assert np.array_equal(scheduled >= 0, expected)
        immediate = serve(times, bits, service, 5, horizon)[0]
        assert np.array_equal(immediate >= 0, expected)
    print('Exhaustive release patterns x service times:', len(first)*4)


def replay_independent(data, service, limit):
    periods, width = data.shape[:2]
    ready, revised, early, late, truth = data.transpose(2, 0, 1)
    assert np.all((revised < 0) | ((ready >= 0) & (ready <= revised)))
    assert np.array_equal(data[:,:,:2] >= 0, data[:,:,2:4] >= 0)
    assert np.isin(truth, [0, 1]).all()
    assert np.isin(data[:,:,2:4], [-1, 0, 1]).all()
    sentinel = DEADLINE+1
    releases = np.where(ready >= 0, ready, sentinel)
    answer = np.full_like(early, -1)
    sent = 0
    rows = np.arange(periods)
    for stamp in range(limit - (limit//service)*service, limit+1, service):
        updates = (revised >= 0) & (revised <= stamp)
        unseen = np.where((answer < 0) & (releases <= stamp), releases, sentinel)
        changes = (answer >= 0) & updates & (late != answer)
        priorities = np.where(changes, revised+sentinel, np.where(unseen == sentinel, 2*sentinel, unseen))
        chosen = priorities.argmin(axis=1)
        use = priorities[rows, chosen] < 2*sentinel
        answer[rows[use], chosen[use]] = np.where(updates, late, early)[rows[use], chosen[use]]
        sent += int(use.sum())
    return answer, sent


def audit(phase):
    overhead = pd.read_csv(HOME / 'hardware.csv').set_index('rounds').loc[9, 'overhead_max']
    limit = DEADLINE - round(overhead*SCALE)
    service = 2 * SCALE
    frames = []
    for confirm in (False, True):
        folder = HOME / (('link_confirm_' if confirm else 'link_') + phase)
        protocol = json.loads((folder / 'protocol.json').read_text())
        assert sha256((folder/'streams.npz').read_bytes()).hexdigest() == protocol['trace_hash']
        with np.load(folder/'streams.npz') as archive:
            traces = {key:archive[key] for key in archive.files}
        methods = list(protocol['methods'].values()) if confirm else ['weighted']
        for collection in (1, 2):
            units = sorted({name.split('/')[0] for group,name in protocol['jobs'] if group==collection})
            for pos in range(0, len(units), 2):
                for repeat in (0, 1):
                    for method in methods:
                        prefix = method+'_' if confirm else ''
                        data = np.stack([traces[f'{prefix}{collection}_{unit}_{basis}_{repeat}'] for unit in units[pos:pos+2]
                                         for basis in ('X', 'Z')], axis=1)
                        truth = data[:,:,4]
                        delayed, packets = replay_independent(data, service, limit)
                        chosen, sent = serve(data[:,:,:2], data[:,:,2:4], service, 8, limit)[:2]
                        assert np.array_equal(chosen, delayed) and packets == sent
                        immediate, original = serve(data[:,:,:2], data[:,:,2:4], service, 5, limit)[:2]
                        assert np.array_equal(chosen < 0, immediate < 0)
                        wrong = int(((chosen >= 0) & (chosen != truth)).sum())
                        corrections = int(((chosen == truth) & (immediate != truth)).sum())
                        reversals = int(((chosen != truth) & (immediate == truth)).sum())
                        frames.append(dict(confirm=confirm, collection=collection, pair=pos//2, repeat=repeat, method=method,
                                           requests=truth.size, wrong=wrong, miss=int((chosen<0).sum()), saved=corrections-reversals,
                                           corrected=corrections, reversed=reversals, sent=sent, packets_saved=original-sent))
    data = pd.DataFrame(frames)
    totals = data.groupby(['confirm', 'collection', 'method']).sum(numeric_only=True).drop(columns=['pair','repeat'])
    check = pd.read_csv(folder/'summary.csv').query('service==2').set_index(['collection','method']).sort_index()
    estimates = totals.loc[True]
    assert estimates.index.equals(check.index)
    assert np.array_equal(estimates.wrong+estimates.miss, check.slots)
    assert np.array_equal(estimates.saved, check.immediate-check.slots)
    for column in ('miss','sent','requests'):
        assert np.array_equal(estimates[column], check[column])
    original = pd.read_csv(HOME/('link_'+phase)/'sensitivity.csv').query('experiment=="sweep" and service==2').set_index('collection')
    for column in ('miss','sent','requests','saved','corrected','reversed','wrong'):
        assert np.array_equal(original[column], totals.loc[False][column])
    print(totals.to_string())
    data.to_csv(folder/'paired_checks.csv', index=False)
    records = []
    for length in (1, 2, 4):
        replicates, effects = [], []
        for collection, group in data[data.confirm].groupby('collection'):
            paired = group.pivot_table(index='pair',columns='method',values='saved',aggfunc='sum')
            denom = group.groupby('method').requests.sum()
            assert denom.nunique()==1 and paired.notna().all().all()
            rates = paired.to_numpy() * (1000/denom.iloc[0])
            draws = weights(len(paired),length=length,trials=100 if phase=='smoke' else 20000,seed=85160+collection)
            replicates.append(draws@rates)
            effects.extend(rates.sum(axis=0))
        errors = np.hstack(replicates)-np.asarray(effects)
        critical = np.quantile(np.max(np.abs(errors),axis=1),.95)
        records.append(dict(length=length, comparisons=len(effects), replicates=len(errors), minimum=min(effects),
                            radius=critical, lower=min(effects)-critical, upper=min(effects)+critical,
                            one_sided_lower=min(effects)-np.quantile(errors.max(axis=1),.95)))
    summary = pd.DataFrame(records)
    summary.to_csv(folder/'joint.csv', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions')
    exhaustive(args.phase)
    audit(args.phase)
