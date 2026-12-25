from argparse import ArgumentParser
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from feedback_link import SCALE, CUTOFF, DEADLINE, LATENCY, serve
from feedback_stats import HOME, weights


GUARDS = [0, 500000, 1000000, 2500000, 5000000]
SERVICE = 2 * SCALE


def maximum(ages, cutoff, service):
    ordered = np.sort(np.where(ages < 0, DEADLINE, ages), axis=1)
    accepted = np.zeros(len(ordered), dtype=int)
    latest = np.full(len(ordered), cutoff)
    for batch in ordered.T[::-1]:
        usable = batch <= latest
        accepted += usable
        latest -= usable * service
    return accepted


def estimate(data, service, cutoff, observed):
    times, bits, truth = data[:,:,:2], data[:,:,2:4], data[:,:,4]
    assert np.array_equal(times >= 0, bits >= 0) and np.isin(bits, [-1, 0, 1]).all()
    assert np.all((times[:,:,1] < 0) | ((times[:,:,0] >= 0) & (times[:,:,1] >= times[:,:,0])))
    first = maximum(times[:,:,0], cutoff, service)
    best = maximum(np.where(bits == truth[:,:,None], times, DEADLINE).min(axis=2), cutoff, service)
    answers = {}
    for name, rule in [('reserve', 5), ('changed', 7), ('slots', 8)]:
        chosen, sent, _, _, _ = serve(times, bits, service, rule, cutoff)
        assert ((chosen == truth).sum(axis=1) <= best).all()
        if rule in (5, 8):
            assert np.array_equal((chosen >= 0).sum(axis=1), first)
        answers[name] = chosen, sent
    chosen, sent = answers['slots']
    baseline, count = answers['reserve']
    immediate = answers['changed'][0]
    hits = chosen == truth
    previous = baseline == truth
    miss = int((chosen < 0).sum())
    result = dict(requests=hits.size, miss=miss, wrong=int((~hits).sum())-miss, sent=sent,
                  saved=int(hits.sum()-previous.sum()), vs_immediate=int(hits.sum()-(immediate == truth).sum()),
                  sent_saved=count-sent, corrected=int((hits & ~previous).sum()), reversed=int((~hits & previous).sum()),
                  changed_coverage=int(((chosen < 0) != (baseline < 0)).sum()), best_fail=hits.size-best.sum())
    assert result['saved'] == result['corrected'] - result['reversed']
    if cutoff == observed and service == SERVICE:
        nominal = np.full_like(truth, -1)
        nominal_start = CUTOFF - (CUTOFF//service)*service
        if nominal_start < service and observed < CUTOFF:
            nominal = serve(times, bits, service, 8, CUTOFF-service)[0]
            result['unguarded_miss'] = int((nominal < 0).sum())
    return result


def run(phase):
    folder = HOME / ('link_' + phase)
    protocol = json.loads((folder/'protocol.json').read_text())
    assert sha256((folder/'streams.npz').read_bytes()).hexdigest() == protocol['trace_hash']
    observed = DEADLINE - round(pd.read_csv(HOME/'hardware.csv').set_index('rounds').loc[9,'overhead_max'] * SCALE)
    assert 0 < CUTOFF - observed < 10000 * 100
    with np.load(folder/'streams.npz') as source:
        traces = {key:source[key] for key in source.files}
    trials = 100 if phase == 'smoke' else 20000
    sweep = [15000000, SERVICE, 25000000] if phase == 'smoke' else list(range(15000000, 25000001, 250000))
    cases = [('sweep', service, observed, 0, 0) for service in sweep]
    cases += [('guard', SERVICE, observed - guard, 0, 0) for guard in GUARDS]
    cases += [('nominal', SERVICE, CUTOFF, 0, 0)]
    cases += [('rotation', SERVICE, observed, shift, roll) for shift in range(2) for roll in range(4)]
    output = []
    for collection in (1, 2):
        units = sorted({name.split('/')[0] for group, name in protocol['jobs'] if group == collection})
        assert len(units) % 2 == 0 and len(units) >= 2
        for shift in (0, 1):
            order = units[shift:] + units[:shift]
            for pos in range(0, len(order), 2):
                for repeat in (0, 1):
                    pairs = np.stack([traces[f'{collection}_{unit}_{basis}_{repeat}'] for unit in order[pos:pos+2]
                                      for basis in ('X', 'Z')], axis=1)
                    for experiment, service, cutoff, offset, roll in cases:
                        if shift != offset:
                            continue
                        data = np.ascontiguousarray(np.roll(pairs, roll, axis=1)) if roll else pairs
                        result = estimate(data, service, cutoff, observed)
                        output.append(dict(collection=collection, position=pos, repeat=repeat, experiment=experiment,
                                           service=service/SCALE, allowance=(DEADLINE-cutoff)/SCALE, shift=shift, roll=roll, **result))
    outcomes = pd.DataFrame(output)
    outcomes.to_csv(folder/'sensitivity_pairs.csv', index=False)
    keys = ['collection', 'experiment', 'service', 'allowance', 'shift', 'roll']
    records = []
    for key, group in outcomes.groupby(keys):
        blocks = group.drop(columns=keys + ['repeat']).groupby('position').sum(min_count=1)
        draws = weights(len(blocks), length=2, trials=trials)
        totals = blocks.sum(min_count=1)
        factor = 1000/totals.requests
        gain = blocks.saved.to_numpy() * factor
        lower, upper = np.quantile(draws @ gain, [.025, .975])
        records.append(dict(zip(keys, key), **totals.to_dict(), gain=gain.sum(), lower=lower, upper=upper,
                            wins=int((gain > 0).sum()), pairs=len(blocks)))
    summary = pd.DataFrame(records)
    nominal = pd.read_csv(folder/'summary.csv').query('streams == 4 and service == 2 and rule == "slots"')
    for column in ['wrong', 'miss', 'sent']:
        assert np.array_equal(nominal[column], summary.query('experiment=="nominal"')[column])
    summary.to_csv(folder/'sensitivity.csv', index=False)
    print(summary.query('experiment!="sweep" or service in [1.5, 1.75, 2, 2.25, 2.5]').round(5).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run(parser.parse_args().phase)
