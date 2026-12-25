from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

from feedback_stats import weights
from feedback_weighted_stats import MATCHING, NATIVE, PREVIOUS


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'feedback'
DEADLINE = 11
WORKER_BUDGET = 8
CONTROLS = MATCHING + NATIVE + PREVIOUS


def jobs(phase):
    from feedback_other import groups
    from series_data import cases
    from ticket_run import design
    if phase == 'smoke':
        return ([(1, cases('smoke')[0]), (2, groups('series')[0])]
                + [(3, next(name for name in design('smoke') if name.startswith(prefix)))
                   for prefix in ('d3_', 'd5_', 'd7_')])
    selected = ([(1, name) for name in cases('series')]
                + [(2, name) for name in groups('series')]
                + [(3, name) for name in design('held')])
    np.random.default_rng(90271).shuffle(selected)
    return selected


def policy_tables():
    from feedback_fit import calibration, fit
    from feedback_policy import compile_policy
    from feedback_walk_run import FIT, policies
    samples = calibration(False)
    fitted = {}
    tables = {}
    for workers in (2, 4, 8):
        limits = fit(samples, workers, WORKER_BUDGET)
        fitted[workers] = limits
        table = compile_policy(OUTPUT / 'calibrate' / 'observations.npz', WORKER_BUDGET, 11, workers)[0].copy()
        table[4] = table[5]
        table[5] = 0
        for index, key in enumerate(('fixed', 'conditional'), 1):
            table[index] = np.arange(WORKER_BUDGET + 1) < np.asarray(limits[key])[:, None]
        if workers == 2:
            assert limits == json.loads(FIT.read_text())['2:8']
            assert np.array_equal(table, policies(WORKER_BUDGET, workers))
        tables[workers] = table
    return tables, fitted


def receiver(trace, truth, bounds, audit):
    low, mean, high = bounds
    times, bits = trace[:, 9:12], trace[:, 12:15]

    def decide(delay):
        on_time = (times >= 0) & (times + delay <= DEADLINE)
        answer = np.full(len(truth), -1.)
        for stage in range(3):
            answer = np.where(on_time[:, stage], bits[:, stage], answer)
        return answer

    nominal = decide(mean)
    wrong = int(((nominal >= 0) & (nominal != truth)).sum())
    missing = int((nominal < 0).sum())
    result = dict(wrong=wrong, miss=missing, failed=wrong + missing)
    possible = (times >= 0) & (times + low <= DEADLINE)
    mandatory = (times >= 0) & (times + high <= DEADLINE)
    absent = ~mandatory.any(axis=1)
    last_required = np.where(mandatory, np.arange(3), -1).max(axis=1)
    visible = possible & (np.arange(3) >= last_required[:, None])
    correct = (visible & (bits == truth[:, None])).any(axis=1)
    error = (visible & (bits != truth[:, None])).any(axis=1)
    for cost, label in ((0.5, 'half'), (1., 'full')):
        best = np.where(correct, 0., np.where(absent, cost, 1.))
        worst = np.where(error, 1., np.where(absent, cost, 0.))
        assert best.sum() <= wrong + cost * missing <= worst.sum()
        if audit:
            answers = np.stack([decide(delays) for delays in product((low, high), repeat=3)])
            losses = np.where(answers < 0, cost, answers != truth)
            assert np.array_equal(best, losses.min(axis=0)) and np.array_equal(worst, losses.max(axis=0))
        result[label + '_best'] = best.sum()
        result[label + '_worst'] = worst.sum()
    return result


def collect(phase, folder):
    if (ROOT / 'src' / 'communication' / 'feedback_weighted_run.py').exists():
        from communication.feedback_weighted_run import BINARY, BASELINES, REFERENCE, record, run_batch
    else:
        from feedback_weighted_run import BINARY, BASELINES, REFERENCE, record, run_batch
    methods = {**BASELINES, **REFERENCE, 57: 'weighted'}
    assert set(methods.values()) == set(CONTROLS + ['weighted'])
    timings = pd.read_csv(OUTPUT / 'hardware.csv').set_index('rounds')
    bounds = (float(timings.overhead_min.min()), float(timings.loc[9, 'overhead_mean']),
              float(timings.overhead_max.max()))
    assert round(DEADLINE - bounds[1]) == WORKER_BUDGET
    tables, fitted = policy_tables()
    selected = jobs(phase)
    folder.mkdir(exist_ok=True, parents=True)
    protocol = dict(deadline_us=DEADLINE, period_us=11, worker_budget_us=WORKER_BUDGET,
                    overhead_us_low_nominal_high=bounds, methods=methods, fits=fitted,
                    calibration='160000 profiles from set 1 samples 01--04', jobs=selected,
                    group_seed=90271, seed='90271 + collection ID + CRC32 of group',
                    binary_sha256=sha256(BINARY.read_bytes()).hexdigest())
    (folder / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    results = []
    for number, (collection, group) in enumerate(selected, 1):
        batch, model, distance, workers = record(collection, group, phase)
        random = np.random.default_rng(90271 + collection + zlib.crc32(group.encode()))
        first = random.permutation(list(methods))
        order = np.ascontiguousarray(np.r_[first, first[::-1]], dtype=np.int32)
        traces = []
        rows = list(run_batch(batch, model, methods, order, WORKER_BUDGET, workers,
                              tables[workers], phase == 'smoke', collect=traces))
        for row, (mode, trace) in zip(rows, traces, strict=True):
            assert row['method'] == methods[mode]
            counts = receiver(trace, batch[4], bounds, phase == 'smoke')
            results.append(dict(collection=collection, group=group, unit=group.split('/')[0],
                                distance=distance, workers=workers, start=batch[-1][0],
                                method=row['method'], repeat=row['repeat'], position=row['position'],
                                shots=row['shots'], expired=row['expired'], busy_us=row['busy_us'],
                                failed_at_worker_budget=row['failed'], **counts))
        if number % 8 == 0 or number == len(selected):
            print(f'Completed {number} of {len(selected)} groups', flush=True)
    pd.DataFrame(results).to_csv(folder / 'outcomes.csv', index=False)


def analyze(phase, folder):
    data = pd.read_csv(folder / 'outcomes.csv')
    protocol = json.loads((folder / 'protocol.json').read_text())
    assert set(map(tuple, protocol['jobs'])) == set(zip(data.collection, data.group))
    assert (data.failed == data.wrong + data.miss).all()
    assert (data.shots >= data.failed).all() and (data.expired <= data.miss).all()
    assert set(data.method) == set(CONTROLS + ['weighted'])
    assert set(data.repeat) == {0, 1}
    assert not data.duplicated(['collection', 'group', 'repeat', 'method']).any()
    for (collection, group), batch in data.groupby(['collection', 'group']):
        methods = batch.sort_values('position').method.tolist()
        assert len(methods) == 28 and methods == methods[::-1]
        assert batch.shots.eq(500 if phase == 'smoke' else (2500 if collection < 3 else 5000)).all()
        assert batch.start.nunique() == 1
    contrasts = []
    summary = []
    for (collection, distance), group in data.groupby(['collection', 'distance']):
        paired = group.groupby(['unit', 'repeat', 'method']).sum(numeric_only=True)
        counts = paired.shots.unique()
        assert len(counts) == 1
        units = group.unit.nunique()
        requests = counts[0] * units
        scale = 1000 / requests
        totals = group.groupby('method')[['wrong', 'miss', 'failed']].sum()
        reference = totals.loc[CONTROLS, 'failed'].idxmin()
        block = dict(collection=collection, distance=distance, units=units,
                     requests_per_order=requests, control=reference,
                     control_failed=totals.loc[reference, 'failed'],
                     ranked_failed=totals.loc['weighted', 'failed'],
                     wrong_saved=totals.loc[reference, 'wrong'] - totals.loc['weighted', 'wrong'],
                     misses_saved=totals.loc[reference, 'miss'] - totals.loc['weighted', 'miss'])
        trials = 100 if phase == 'smoke' else 20000
        draws = weights(units, length=4, trials=trials) if collection < 3 and units >= 8 else None
        losses = []
        for scenario in ('nominal', 'bounded'):
            differences = []
            for repeat in (0, 1):
                part = paired.xs(repeat, level='repeat')
                if scenario == 'nominal':
                    losses.append(part.failed.unstack('method'))
                for cost, label in ((0.5, 'half'), (1., 'full')):
                    if scenario == 'nominal':
                        best = worst = (part.wrong + cost * part.miss).unstack('method')
                    else:
                        best = part[label + '_best'].unstack('method')
                        worst = part[label + '_worst'].unstack('method')
                    for control in CONTROLS:
                        delta = (best[control] - worst['weighted']).to_numpy()
                        differences.append(delta)
                        contrasts.append(dict(collection=collection, distance=distance,
                            scenario=scenario, repeat=repeat, cost=cost, control=control,
                            requests=requests, saved=delta.sum(), per_1000=scale * delta.sum()))
            matrix = np.stack(differences, axis=1)
            block[scenario] = scale * matrix.sum(axis=0).min()
            if draws is not None:
                sampled = scale * (draws @ matrix).min(axis=1)
                block[scenario + '_low'], block[scenario + '_high'] = np.quantile(sampled, [.025, .975])
        assert block['bounded'] <= block['nominal']
        pooled = sum(losses)
        full = pooled[CONTROLS].sub(pooled.weighted, axis=0).to_numpy()
        assert full.sum(axis=0).min() == block['control_failed'] - block['ranked_failed']
        block['pooled'] = scale * full.sum(axis=0).min() / 2
        if draws is not None:
            sampled = scale * (draws @ full).min(axis=1) / 2
            block['pooled_low'], block['pooled_high'] = np.quantile(sampled, [.025, .975])
        summary.append(block)
    pd.DataFrame(contrasts).to_csv(folder / 'contrasts.csv', index=False)
    table = pd.DataFrame(summary)
    table.to_csv(folder / 'minimum_gain.csv', index=False)
    paths = [folder / name for name in ('protocol.json', 'outcomes.csv', 'contrasts.csv', 'minimum_gain.csv')]
    paths.extend([Path(__file__), OUTPUT / 'hardware.csv', ROOT / 'src' / 'feedback_stats.py'])
    digests = {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}
    (folder / 'checksums.json').write_text(json.dumps(digests, indent=2), encoding='utf-8')
    print(table.round(4).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable measurement assertions')
    destination = OUTPUT / ('communication_' + args.phase)
    if not args.offline:
        collect(args.phase, destination)
    analyze(args.phase, destination)
